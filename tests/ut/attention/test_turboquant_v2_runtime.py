"""CPU checks for release 34 allocation, physical views and scheduler deltas."""

from collections import namedtuple
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from vllm_ascend.quantization.methods.kv_cache.turboquant.capacity import CacheCapacityPlan, E8MambaPool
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


def make_runtime(e8=False, window=0, legacy=False, block=128, hybrid=False):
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
    capacity = CacheCapacityPlan.from_groups(groups, 2, pool)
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
