# SPDX-License-Identifier: Apache-2.0
"""Planner and physical extents for request-indexed GDN storage."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import AttentionConfig
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from tests.ut.ops.test_gdn_attn_builder import BatchSpec, _make_builder, create_common_attn_metadata
from tests.ut.worker.test_model_runner_v2 import _make_runner
from tests.ut.worker.test_turboquant_state_lifecycle import _HostBuffer
from vllm_ascend.attention.turboquant_v1 import AscendTurboQuantBackend
from vllm_ascend.core import kv_cache_interface as core
from vllm_ascend.quantization.methods.kv_cache.turboquant.runtime import TurboQuantRuntime, allocate_pages
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.worker.v2 import attn_utils, model_runner
from vllm_ascend.worker.v2.block_table import AscendBlockTables

PAGE = 1 << 22
MAX_LENGTH = 131072
STATE_BYTES = 16 * 2 + 4 * 4 * 4


@pytest.fixture
def hybrid(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TURBOQUANT", "1")
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "LM4")
    monkeypatch.setattr(core, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: True))
    config = SimpleNamespace(
        additional_config={},
        kv_transfer_config=None,
        speculative_config=None,
        model_config=SimpleNamespace(max_model_len=MAX_LENGTH),
        scheduler_config=SimpleNamespace(max_num_seqs=8),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1, ubatch_size=0),
        cache_config=SimpleNamespace(
            cache_dtype="auto",
            mamba_cache_mode="none",
            enable_prefix_caching=False,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBNHC,
        ),
    )
    dense = FullAttentionSpec(block_size=1024, num_kv_heads=4, head_size=256, dtype=torch.bfloat16)
    state = MambaSpec(
        block_size=MAX_LENGTH,
        shapes=((16,), (4, 4)),
        dtypes=(torch.bfloat16, torch.float32),
        page_size_padded=PAGE,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    groups = [
        KVCacheGroupSpec(["state_a", "state_b"], state),
        KVCacheGroupSpec(["attn"], core.turboquant_cache_spec(dense, page_size_padded=PAGE)),
        KVCacheGroupSpec(["state_c"], state),
    ]
    return config, groups


@pytest.mark.parametrize("requests", [1, 2, 8, 32])
@pytest.mark.parametrize("codec,window", [("LM4", 0), ("E8", 0), ("E8", 128)])
def test_request_pool_budget_and_extent(hybrid, monkeypatch, requests, codec, window):
    config, groups = hybrid
    config.scheduler_config.max_num_seqs = requests
    config.additional_config["turboquant_deferred_prefill_tokens"] = 129
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", codec)
    groups[1].kv_cache_spec = core.turboquant_cache_spec(
        groups[1].kv_cache_spec,
        codec=QuantType.TURBOQUANT_E8 if codec == "E8" else QuantType.TURBOQUANT_LM4,
        uses_swa_sink=bool(window),
        precision_window=window,
    )
    plan = core.get_turboquant_cache_plan(config, groups)
    pool = plan.state_pool
    assert pool.group_ids == (0, 2)
    assert pool.request_capacity == requests
    assert pool.layer_indices == {"state_a": 0, "state_b": 1, "state_c": 2}
    assert pool.bytes_per_block == 0
    region_bytes = (requests + 1) * STATE_BYTES
    assert pool.fixed_bytes == 3 * region_bytes
    assert plan.ring_bytes == requests * window * 4096
    assert plan.fixed_bytes == pool.fixed_bytes + plan.ring_bytes + plan.deferred.reserved_bytes
    assert plan.physical_bytes_per_block == (557056 if codec == "E8" else 1081344)
    assert plan.scheduler_bytes_per_block == 2 * PAGE
    for blocks in (5, 1049):
        pages = allocate_pages(plan, blocks, lambda size: torch.empty(size, dtype=torch.int8, device="meta"))
        for name, ordinal in pool.layer_indices.items():
            assert pages[name].nbytes == region_bytes
            assert pages[name].storage_offset() == ordinal * region_bytes
        size = sum(page.nbytes for page in pages.values()) + plan.deferred.reserved_bytes
        assert plan.allocation_bytes(blocks) == size
        assert plan.scheduler_budget(size) == blocks * 2 * PAGE
        assert plan.scheduler_budget(size - 1) // (2 * PAGE) == blocks - 1


def test_request_pool_rejects_insufficient_budget(hybrid):
    plan = core.get_turboquant_cache_plan(*hybrid)
    with pytest.raises(ValueError, match="available KV cache budget"):
        plan.scheduler_budget(plan.fixed_bytes - 1)
    with pytest.raises(ValueError, match="one persistent KV block"):
        plan.scheduler_budget(plan.allocation_bytes(1) - 1)


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("cache_config", "enable_prefix_caching", True),
        ("cache_config", "mamba_cache_mode", "align"),
        ("cache_config", "mamba_cache_mode", "all"),
        ("cache_config", "use_replayssm", True),
        ("cache_config", "num_gpu_blocks_override", 100),
        ("parallel_config", "prefill_context_parallel_size", 2),
        ("parallel_config", "decode_context_parallel_size", 2),
        ("parallel_config", "enable_dbo", True),
        ("parallel_config", "ubatch_size", 2),
        ("model_config", "max_model_len", MAX_LENGTH + 1),
        ("model_config", "max_model_len", None),
        ("state", "num_speculative_blocks", 1),
        ("state", "num_prefill_checkpoint_blocks", 1),
        ("state", "mamba_cache_mode", "align"),
        ("state", "mamba_type", MambaAttentionBackendEnum.MAMBA2),
        ("engine", "speculative_config", object()),
        ("engine", "attention_config", SimpleNamespace(hisparse_config=object())),
    ],
)
def test_incompatible_state_retains_global_ordinals(hybrid, section, field, value):
    config, groups = hybrid
    if section == "state":
        state = replace(groups[0].kv_cache_spec, **{field: value})
        groups[0].kv_cache_spec = groups[2].kv_cache_spec = state
    else:
        setattr(config if section == "engine" else getattr(config, section), field, value)
    plan = core.get_turboquant_cache_plan(config, groups)
    assert plan.state_pool.request_capacity is None
    assert plan.state_pool.group_ids == ()
    assert plan.state_pool.layer_indices == {"state_a": 0, "state_b": 1, "state_c": 0}
    assert plan.fixed_bytes == 0
    assert plan.physical_bytes_per_block == 1081344 + 2 * STATE_BYTES


def test_nonstandard_worker_uses_global_tables(hybrid, monkeypatch):
    monkeypatch.setattr(core, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: False))
    assert core.get_turboquant_cache_plan(*hybrid).state_pool.request_capacity is None


@pytest.fixture
def runtime(hybrid):
    config, groups = hybrid
    plan = core.get_turboquant_cache_plan(config, groups)
    cache = SimpleNamespace(kv_cache_groups=groups, num_blocks=100)
    return TurboQuantRuntime(cache, plan, config.scheduler_config.max_num_seqs, core.AscendTurboQuantAttentionSpec)


def _admit(rid, first_id, start=0):
    return SimpleNamespace(
        req_id=rid, block_ids=([first_id], [first_id + 1], [first_id + 2]), num_computed_tokens=start
    )


def test_abort_invalidates_only_interrupted_owners(runtime):
    first = SchedulerOutput.make_empty()
    first.scheduled_new_reqs = [_admit("a", 97), _admit("b", 42)]
    first.num_scheduled_tokens = {"a": 1024, "b": 16}
    runtime.begin(first)
    runtime.finish()
    step = SchedulerOutput.make_empty()
    step.num_scheduled_tokens = {"a": 1}
    cached = step.scheduled_cached_reqs
    cached.req_ids = ["a"]
    cached.num_computed_tokens = [1024]
    cached.new_block_ids = [([], [14], [])]
    runtime.begin(step)
    assert runtime.pages["a"] == ([97], [98, 14], [99])
    assert first.scheduled_new_reqs[0].block_ids == ([97], [98], [99])
    runtime.abort(step)
    assert runtime.pages == {"b": ([42], [43], [44])}
    with pytest.raises(RuntimeError, match="recompute"):
        runtime.begin(step)
    replacement = SchedulerOutput.make_empty()
    replacement.num_scheduled_tokens = {"a": 1024, "b": 1}
    replacement.scheduled_new_reqs = [_admit("a", 97, 1024)]
    with pytest.raises(RuntimeError, match="recompute"):
        runtime.begin(replacement)
    replacement.scheduled_new_reqs = [_admit("a", 97), _admit("b", 42, 16)]
    runtime.begin(replacement)
    runtime.finish()
    assert set(runtime.pages) == {"a", "b"}


def test_stale_replacement_and_global_copy_fail_closed(runtime):
    step = SchedulerOutput.make_empty()
    step.scheduled_new_reqs = [_admit("a", 91)]
    step.num_scheduled_tokens = {"a": 12}
    runtime.begin(step)
    runtime.finish()
    step.scheduled_new_reqs = [_admit("a", 41, 12)]
    with pytest.raises(RuntimeError, match="recompute"):
        runtime.begin(step)
    step.preempted_req_ids = {"a"}
    step.scheduled_new_reqs = [_admit("a", 91, 12)]
    with pytest.raises(RuntimeError, match="recompute"):
        runtime.begin(step)
    step.kv_cache_block_copies = [object()]
    with pytest.raises(RuntimeError, match="Global block copies"):
        runtime.begin(step)


def test_streaming_requires_exact_submitted_length_and_retains_precision_slots(hybrid, monkeypatch):
    config, groups = hybrid
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "E8")
    groups[1].kv_cache_spec = core.turboquant_cache_spec(
        groups[1].kv_cache_spec, codec=QuantType.TURBOQUANT_E8, uses_swa_sink=True, precision_window=128
    )
    plan = core.get_turboquant_cache_plan(config, groups)
    cache = SimpleNamespace(kv_cache_groups=groups, num_blocks=100)
    runtime = TurboQuantRuntime(cache, plan, config.scheduler_config.max_num_seqs, core.AscendTurboQuantAttentionSpec)
    step = SchedulerOutput.make_empty()
    step.scheduled_new_reqs = [_admit("a", 91), _admit("b", 30)]
    step.num_scheduled_tokens = {"a": 12, "b": 11}
    runtime.begin(step)
    runtime.finish()
    old = runtime.slots.for_batch(["a", "b"], 2)
    step.scheduled_new_reqs = [_admit("b", 30, 11), _admit("_warmup_0_", 50), _admit("a", 91, 12)]
    step.num_scheduled_tokens = {"a": 1, "b": 1, "_warmup_0_": 1}
    runtime.begin(step)
    runtime.finish()
    assert torch.equal(old, runtime.slots.for_batch(["a", "b"], 2))
    finished = {"_warmup_0_"}
    runtime.release_requests(finished, finished)
    assert set(runtime.pages) == {"a", "b"}
    assert set(runtime._state_ends) == {"a", "b"}
    assert runtime.slots.acquire("replacement") == 2
    # An early stop drops a previously submitted token. The logical IDs
    # still match but the physical state now includes that discarded token.
    step.scheduled_new_reqs = [_admit("a", 91, 12)]
    step.num_scheduled_tokens = {"a": 1}
    with pytest.raises(RuntimeError, match="recompute"):
        runtime.begin(step)
    runtime.abort(step)
    step.scheduled_new_reqs = [_admit("a", 91)]
    runtime.begin(step)
    runtime.finish()
    assert torch.equal(old, runtime.slots.for_batch(["a", "b"], 2))


def test_stream_handoff_orders_reuse_even_after_abort(runtime, monkeypatch):
    first, second = Mock(), Mock()
    runtime._state_device = SimpleNamespace(type="npu")
    current = Mock(side_effect=[first, first, second, first])
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=current), raising=False)
    runtime.order_state_access()
    runtime.order_state_access()
    first.wait_stream.assert_not_called()
    runtime.abort(SchedulerOutput.make_empty())
    runtime.order_state_access()
    second.wait_stream.assert_called_once_with(first)
    runtime.order_state_access()
    first.wait_stream.assert_called_once_with(second)


@pytest.mark.parametrize("kwargs", [{"context_len": 16}, {"valid_dummy_state_slots": True}])
def test_dummy_writes_cannot_overlap_live_rows(runtime, monkeypatch, kwargs):
    runner = _make_runner()
    runner.kv_cache_config.turboquant_runtime = runtime
    runner.req_states = SimpleNamespace(num_reqs=1)
    monkeypatch.setattr("vllm_ascend.worker.v2.model_runner.has_kv_transfer_group", lambda: False)
    with pytest.raises(RuntimeError, match="requests are live"):
        runner.execute_model(SchedulerOutput.make_empty(), dummy_run=True, **kwargs)


def test_runner_rebinds_recycled_row_for_fresh_one_token_prefill(hybrid, monkeypatch):
    config, groups = hybrid
    device = torch.device("cpu")
    runner = _make_runner()
    runner.max_num_reqs = config.scheduler_config.max_num_seqs
    config.attention_config = AttentionConfig()
    runner.vllm_config = config
    runner.compilation_config.static_forward_context = {}
    config.compilation_config = runner.compilation_config
    runner.model_config.architecture = "OtherModel"
    layers = {
        name: SimpleNamespace(get_attn_backend=lambda: AscendTurboQuantBackend)
        for group in groups
        for name in group.layer_names
    }
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: layers)
    monkeypatch.setattr(model_runner.KVPPRuntime, "create_from_kv_cache", Mock())
    monkeypatch.setattr(model_runner, "has_kv_transfer_group", lambda: False)
    monkeypatch.setattr(model_runner, "should_skip_allreduce_across_dp_group", lambda _: False)
    monkeypatch.setattr(model_runner, "lmhead_tp_enable", lambda: False)
    monkeypatch.setattr(runner, "_maybe_send_draft_kv", Mock())
    caches = {}

    def initialize(self, cache, **kwargs):
        self.kv_cache_config = cache
        tables = self.block_tables = AscendBlockTables.__new__(AscendBlockTables)
        tables.max_num_reqs = self.max_num_reqs
        tables.num_kv_cache_groups = len(groups)
        tables.num_blocks = _HostBuffer((len(groups), self.max_num_reqs))
        tables.block_tables = [_HostBuffer((self.max_num_reqs, 1)) for _ in groups]
        caches.update(
            attn_utils.allocate_kv_cache_main(cache, device, KVCacheLayout.LBNHC, [MAX_LENGTH, 128, MAX_LENGTH])
        )

    row = runner.max_num_reqs - 1
    builder = _make_builder(device=device, num_heads=32, num_speculative_tokens=0)

    def forward(self, output, **kwargs):
        req = output.scheduled_new_reqs[0]
        tables = self.block_tables
        tables.append_block_ids(row, req.block_ids, overwrite=True)
        common = create_common_attn_metadata(BatchSpec([1], [1]), 16, device)
        common.is_prefilling.fill_(True)
        common.block_table_tensor = torch.from_numpy(tables.block_tables[0].np[row : row + 1])
        return builder.build(0, common)

    monkeypatch.setattr(GPUModelRunner, "initialize_kv_cache", initialize)
    monkeypatch.setattr(GPUModelRunner, "execute_model", forward)
    runner.initialize_kv_cache(KVCacheConfig(num_blocks=16, kv_cache_tensors=[], kv_cache_groups=groups))
    for rid, block in (("old", 13), ("new", 10)):
        step = SchedulerOutput.make_empty()
        if rid == "new":
            step.finished_req_ids = {"old"}
        step.scheduled_new_reqs = [_admit(rid, block)]
        step.num_scheduled_tokens = {rid: 1}
        step.total_num_scheduled_tokens = 1
        metadata = runner.execute_model(step)
        assert metadata.prefill_state_indices.tolist() == [row + 1]
        assert metadata.prefill_has_initial_state.tolist() == [False]
        assert metadata.non_spec_prefill_metadata.causal_conv1d.initial_state_mode.tolist() == [False]
        assert runner.block_tables.block_tables[1].np[row, 0] == block + 1
        assert set(runner.kv_cache_config.turboquant_runtime.pages) == {rid}
        for tensor in caches["state_a"]:
            tensor[row + 1].fill_(float("nan"))
