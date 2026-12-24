"""CPU checks for release 34 allocation, physical views and scheduler deltas."""

import ast
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from vllm_ascend.quantization.methods.kv_cache.turboquant.capacity import (
    CacheCapacityPlan,
    DeferredPrefillGeometry,
    E8MambaPool,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant.layout import BlockGeometry
from vllm_ascend.quantization.methods.kv_cache.turboquant.runtime import (
    TurboQuantRuntime,
    allocate_pages,
    preserve_prompt_rows,
    state_views,
)


class Packed(NS):
    @property
    def physical_page_size_bytes(self):
        return BlockGeometry.from_spec(self).physical_bytes

    @property
    def page_size_bytes(self):
        return BlockGeometry.from_spec(self).scheduler_bytes


def make_runtime(e8=False, window=0, legacy=False, block=128, hybrid=False, deferred_pages=0):
    packed = Packed(
        uses_e8=e8,
        uses_swa_sink=bool(window or legacy),
        precision_window=window,
        block_size=block,
        num_kv_heads=4,
        head_size=256,
        dtype=torch.bfloat16,
        page_size_padded=524288 if hybrid else None,
        swa_sink_checkpoint_pages=2 if legacy else 0,
    )
    groups = [NS(layer_names=["attention"], kv_cache_spec=packed)]
    if hybrid:
        state = NS(
            page_size_bytes=524288, real_page_size_bytes=30, shapes=((3,), (6,)), dtypes=(torch.bfloat16, torch.float32)
        )
        for name in ("state1", "state2"):
            groups.append(NS(layer_names=[name], kv_cache_spec=NS(kv_cache_specs={name: state})))
    config = NS(
        kv_cache_groups=groups,
        num_blocks=4,
        kv_transfer_config=None,
        cache_config=NS(get_resolved_kv_cache_layout=lambda: NS(is_layer_compact=True, is_block_compact=True)),
    )
    pool = E8MambaPool.from_groups(config, groups, NS, Packed)
    budget = DeferredPrefillGeometry(("attention",), deferred_pages, packed.num_kv_heads, packed.head_size).nbytes
    capacity = CacheCapacityPlan.from_groups(groups, 2, pool, deferred_prefill_bytes=budget)
    runtime = TurboQuantRuntime(config, capacity, 2, Packed)
    raw = allocate_pages(capacity, 4, lambda n: torch.zeros(n, dtype=torch.int8))
    return runtime, packed, raw, groups


@pytest.mark.parametrize("e8", [False, True])
@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize("window,legacy", [(0, False), (37, False), (128, False), (0, True)])
def test_v2_storage(e8, hybrid, window, legacy):
    runtime, spec, raw, groups = make_runtime(e8, window, legacy, hybrid=hybrid)
    views = runtime.views("attention", raw["attention"], spec, 0, 128)
    assert len(views) == (2 if e8 else 3) + 2 * bool(window or legacy)
    storage = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in raw.values()}
    assert sum(storage.values()) == runtime.capacity.allocation_bytes(4)
    assert (
        runtime.capacity.scheduler_budget(sum(storage.values()) - 1) // runtime.capacity.scheduler_bytes_per_block == 3
    )
    assert views[0].numel() == 4 * (34816 if e8 else 65536)
    if not e8:
        assert views[2].shape == (2, 4, 4, 128)
    if window or legacy:
        assert views[-1].shape == (2 if window else 6, window or 128, 4, 256)
    if hybrid:
        compact = bool(e8 and window)
        assert len(storage) == (2 if compact else 3)
        conv, ssm = state_views(raw["state1"], groups[1].kv_cache_spec.kv_cache_specs["state1"], 4, compact)
        assert ssm.data_ptr() - conv.data_ptr() == 8
        conv.fill_(2)
        ssm.fill_(3)
        assert conv.eq(2).all() and ssm.eq(3).all()
        assert views[0].eq(0).all()


def schedule(new=(), cached=(), finished=(), preempted=()):
    return NS(
        scheduled_new_reqs=[
            NS(req_id=name, block_ids=(pages,), num_computed_tokens=start) for name, pages, start in new
        ],
        scheduled_cached_reqs=NS(
            req_ids=[r[0] for r in cached],
            new_block_ids=[(r[1],) for r in cached],
            num_computed_tokens=[r[2] for r in cached],
        ),
        finished_req_ids=finished,
        preempted_req_ids=preempted,
        num_scheduled_tokens={name: 128 for name, _, _ in new},
    )


def test_manager_block_expansion_and_batch_order():
    runtime, spec, raw, _ = make_runtime(block=256)
    assert runtime.views("attention", raw["attention"], spec, 0, 128)[0].shape[0] == 8
    runtime.begin(schedule(new=[("a", [3], 0), ("b", [1], 0)]))
    runtime.begin(schedule(cached=[("a", [2], 256)]))
    common = NS(num_reqs=3, offload_dummy=False)
    runtime.populate(common, 0, ["b", "a"], 128)
    assert common.turboquant_block_table_cpu[1].tolist() == [6, 7, 4, 5]
    assert common.turboquant_block_table_cpu[0, :2].tolist() == [2, 3]
    assert common.turboquant_num_blocks == 8
    runtime.begin(schedule(preempted=["b"], finished=["a"]))
    assert not runtime.pages


def deferred_rows(runtime, batch, request_ids):
    runtime.begin(batch)
    common = NS(num_reqs=len(request_ids), offload_dummy=False, turboquant_deferred=None)
    runtime.populate(common, 0, request_ids, 128)
    return common.turboquant_deferred


@pytest.mark.parametrize("e8", [False, True])
@pytest.mark.parametrize("window", [0, 37])
def test_deferred_prefill_reserves_whole_prompt_and_preserves_fallback(e8, window):
    runtime, *_ = make_runtime(e8=e8, window=window, deferred_pages=2)
    assert (runtime.slots is not None) == bool(window)
    batch = schedule(new=[("a", [0], 0), ("b", [2], 0)])
    for req in batch.scheduled_new_reqs:
        req.prompt_token_ids = range(129)
    fallback, first = deferred_rows(runtime, batch, ["b", "a"])
    assert fallback is None and not first.final
    key, value = first.consume("attention")
    key.fill_(7)
    value.fill_(11)
    runtime.finish()

    batch = schedule(cached=[("a", [1], 128)])
    batch.num_scheduled_tokens = {"a": 1}
    (tail,) = deferred_rows(runtime, batch, ["a"])
    assert tail.final
    key, value = tail.consume("attention")
    assert key[:128].eq(7).all() and value[:128].eq(11).all()
    runtime.finish()

    # A has entered decode. B cannot switch representations even though
    # releasing A made enough space available.
    batch = schedule(cached=[("a", [], 129), ("b", [3], 128)])
    batch.num_scheduled_tokens = {"a": 1, "b": 1}
    assert deferred_rows(runtime, batch, ["a", "b"]) is None
    runtime.finish()


def test_deferred_prefill_concurrent_cancel_and_mixed_decode():
    runtime, *_ = make_runtime(deferred_pages=3)
    batch = schedule(new=[("a", [0], 0), ("b", [2], 0)])
    batch.scheduled_new_reqs[0].prompt_token_ids = range(160)
    batch.scheduled_new_reqs[1].prompt_token_ids = range(127)
    batch.num_scheduled_tokens["b"] = 64
    first, second = deferred_rows(runtime, batch, ["a", "b"])
    first_key, _ = first.consume("attention")
    second_key, _ = second.consume("attention")
    assert first_key.data_ptr() != second_key.data_ptr()
    second_key.fill_(13)
    runtime.finish()

    batch = schedule(finished=["a"], cached=[("b", [], 64)])
    batch.num_scheduled_tokens = {"b": 63}
    (tail,) = deferred_rows(runtime, batch, ["b"])
    assert tail.final
    assert tail.consume("attention")[0][:64].eq(13).all()
    runtime.finish()

    batch = schedule(new=[("c", [0], 0)], cached=[("b", [], 127)])
    batch.scheduled_new_reqs[0].prompt_token_ids = range(300)
    batch.num_scheduled_tokens["b"] = 1
    decode, reused = deferred_rows(runtime, batch, ["b", "c"])
    assert decode is None and reused.consume("attention")[0].data_ptr() == first_key.data_ptr()
    runtime.finish()


@pytest.mark.parametrize("interruption", ["preemption", "failure"])
def test_deferred_requires_recompute_after_interruption(interruption):
    runtime, *_ = make_runtime(deferred_pages=2)
    batch = schedule(new=[("a", [1], 0)])
    batch.scheduled_new_reqs[0].prompt_token_ids = range(200)
    (step,) = deferred_rows(runtime, batch, ["a"])
    step.consume("attention")
    if interruption == "preemption":
        runtime.finish()
        runtime.begin(schedule(preempted=["a"]))
        runtime.finish()
    else:
        runtime.abort(batch)

    partial = schedule(new=[("a", [1, 2], 128)])
    with pytest.raises(RuntimeError, match="recompute"):
        runtime.begin(partial)
    runtime.abort(partial)
    # V2 resubmits new requests with both original and recomputed lengths.
    batch = schedule(new=[("a", [0], 0)])
    req = batch.scheduled_new_reqs[0]
    req.prompt_token_ids = range(80)
    req.prefill_token_ids = range(128)
    (retry,) = deferred_rows(runtime, batch, ["a"])
    assert retry.final
    retry.consume("attention")
    runtime.finish()


def test_deferred_unknown_prompt_and_prefix_are_ineligible():
    runtime, *_ = make_runtime(deferred_pages=4)
    batch = schedule(new=[("unknown", [0], 0), ("prefix", [1, 2], 128)])
    batch.scheduled_new_reqs[1].prompt_token_ids = range(256)
    assert deferred_rows(runtime, batch, ["unknown", "prefix"]) is None
    runtime.finish()


def test_deferred_incomplete_layer_submission_never_allows_decode():
    runtime, *_ = make_runtime(window=37, deferred_pages=1)
    batch = schedule(new=[("lost", [0], 0)])
    batch.scheduled_new_reqs[0].prefill_token_ids = range(128)
    (stale,) = deferred_rows(runtime, batch, ["lost"])
    with pytest.raises(RuntimeError, match="every attention layer"):
        runtime.finish()
    runtime.abort(batch)
    with pytest.raises(RuntimeError, match="recompute"):
        runtime.begin(schedule(cached=[("lost", [1], 128)]))

    batch = schedule(new=[("replacement", [0], 0)], finished=["lost"])
    batch.scheduled_new_reqs[0].prefill_token_ids = range(128)
    (retry,) = deferred_rows(runtime, batch, ["replacement"])
    with pytest.raises(RuntimeError, match="Stale"):
        stale.consume("attention")
    retry.consume("attention")
    runtime.finish()


def test_checkpoint_restore_and_private_slot_reuse():
    runtime, spec, raw, _ = make_runtime(legacy=True)
    views = runtime.views("attention", raw["attention"], spec, 0, 128)
    runtime.begin(schedule(new=[("a", [1], 0)]))
    views[-1][0].fill_(9)
    runtime.finish()
    views[-1][0].zero_()
    runtime.begin(schedule(new=[("b", [1], 128)], finished=["a"]))
    assert views[-1][0].eq(9).all()
    common = NS(num_reqs=2, offload_dummy=False)
    runtime.populate(common, 0, ["b"], 128)
    assert common.turboquant_bf16_slots_cpu.tolist() == [0, -1]
    with pytest.raises(RuntimeError, match="missing"):
        runtime.begin(schedule(new=[("c", [2], 128)]))


def test_prompt_extensions_are_not_decode_replays():
    batch_type = namedtuple("Batch", "is_prefilling_np prefill_runs_as_decode_np decode_graph_eligible")
    batch = batch_type(np.array([True, False]), np.array([True, False]), True)
    result, count = preserve_prompt_rows(batch, 1)
    assert not result.decode_graph_eligible and result.prefill_runs_as_decode_np is None and count is None
    batch.is_prefilling_np[:] = False
    assert preserve_prompt_rows(batch, 1) == (batch, 1)


@pytest.mark.parametrize("model_state", ["default", "mamba_hybrid"])
def test_v2_metadata_forwards_turboquant_batch_identity(model_state):
    states = Path(__file__).resolve().parents[3] / "vllm_ascend/worker/v2/model_states"
    tree = ast.parse((states / f"{model_state}.py").read_text(encoding="utf-8"))
    calls = [
        {kw.arg: kw.value for kw in node.keywords}
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"build_metadata", "build_attn_metadata"}
        and any(kw.arg == "attn_groups" for kw in node.keywords)
    ]
    assert calls
    for arguments in calls:
        live_ids = arguments["turboquant_request_ids"]
        assert isinstance(live_ids, ast.IfExp)
        assert isinstance(live_ids.body, ast.Subscript)
        assert ast.unparse(live_ids.body.slice.upper) == ast.unparse(arguments["num_actual_reqs"])
        assert "is_dummy" in ast.unparse(arguments["offload_dummy"])


@pytest.mark.parametrize("e8", [False, True])
def test_v2_hybrid_dummy_skips_request_lookup(e8):
    runtime, _, _, _ = make_runtime(e8=e8, hybrid=True)
    common = NS(num_reqs=4, offload_dummy=True)
    runtime.populate(common, 0, None, 128)
    assert common.turboquant_num_blocks == 4
    assert not hasattr(common, "turboquant_block_table_cpu")
    common.offload_dummy = False
    with pytest.raises(RuntimeError, match="V2 request IDs"):
        runtime.populate(common, 0, None, 128)


@pytest.mark.parametrize("compact", [False, True])
def test_state_views_respect_mamba_component_alignment(compact):
    spec = NS(
        page_size_bytes=128,
        real_page_size_bytes=64,
        state_alignment=32,
        shapes=((3,), (5,)),
        dtypes=(torch.bfloat16, torch.float32),
    )
    stride = 64 if compact else 128
    raw = torch.zeros(2 * stride, dtype=torch.int8)
    conv, recurrent = state_views(raw, spec, 2, compact)
    assert recurrent.data_ptr() - conv.data_ptr() == 32
    assert recurrent[1].data_ptr() - recurrent[0].data_ptr() == stride
    recurrent.fill_(1)
    assert conv.eq(0).all()
    assert raw.view(2, stride)[:, 6:32].eq(0).all()
