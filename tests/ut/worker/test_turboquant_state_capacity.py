# SPDX-License-Identifier: Apache-2.0
"""Planner and physical extents for request-indexed GDN storage."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheGroupSpec, MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.core import kv_cache_interface as core
from vllm_ascend.quantization.methods.kv_cache.turboquant.runtime import allocate_pages
from vllm_ascend.quantization.quant_type import QuantType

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
