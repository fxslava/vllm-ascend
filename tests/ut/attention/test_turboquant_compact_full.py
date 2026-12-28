# SPDX-License-Identifier: Apache-2.0
"""Full-retention V2 backing and ownership with Qwen3.5-27B page geometry."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.core import kv_cache_planning
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheGroupRole, KVCacheGroupSpec, MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from tests.ut.attention.test_turboquant_hybrid_config import _engine_config
from vllm_ascend.attention.turboquant_v1 import AscendTurboQuantBackend
from vllm_ascend.core.kv_cache_interface import (
    get_turboquant_cache_plan,
    register_ascend_kv_cache_specs,
    turboquant_cache_spec,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant.plan import validate_gqa
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.worker.v2 import attn_utils

BLOCK = 1024
PAGE_BYTES = BLOCK * 4 * 256 * 2 * 2
CONV_BYTES = 3 * 10240 * 2
STATE_BYTES = CONV_BYTES + 48 * 128 * 128 * 4
# Reduce the number of layers per group while retaining three independent state groups.
WIDTH = 2
BLOCKS = 1 + 2 * 4  # Null ID plus four IDs for each concurrent request.


@pytest.fixture(scope="module", autouse=True)
def register_specs():
    register_all_kvcache_specs(None)
    register_ascend_kv_cache_specs()


@pytest.fixture(params=[QuantType.TURBOQUANT_LM4, QuantType.TURBOQUANT_E8])
def full_cache(request, monkeypatch):
    codec = request.param
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TURBOQUANT", "1")
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "E8" if codec is QuantType.TURBOQUANT_E8 else "LM4")
    dense = FullAttentionSpec(block_size=BLOCK, num_kv_heads=4, head_size=256, dtype=torch.bfloat16)
    attn = turboquant_cache_spec(dense, page_size_padded=PAGE_BYTES, codec=codec)
    state = MambaSpec(
        block_size=131072,
        shapes=((3, 10240), (48, 128, 128)),
        dtypes=(torch.bfloat16, torch.float32),
        page_size_padded=PAGE_BYTES,
        mamba_cache_mode="none",
    )
    specs = {**{f"a{i}": attn for i in range(WIDTH)}, **{f"m{i}": state for i in range(3 * WIDTH)}}
    groups = kv_cache_planning._get_kv_cache_groups_uniform_page_size(specs)
    config = SimpleNamespace(
        num_blocks=BLOCKS,
        kv_cache_groups=groups,
        kv_transfer_config=None,
        model_config=SimpleNamespace(),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        scheduler_config=SimpleNamespace(max_num_seqs=2),
        additional_config={},
        cache_config=SimpleNamespace(cache_dtype="auto", get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBNHC),
    )
    layers = {name: SimpleNamespace(get_attn_backend=lambda: AscendTurboQuantBackend) for name in specs}
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: layers)
    kernel = BLOCK if attn.uses_e8 else 128
    views = attn_utils.allocate_kv_cache_main(
        config, torch.device("cpu"), KVCacheLayout.LBNHC, [kernel] + [state.block_size] * 3
    )
    return config.turboquant_runtime, views, groups, kernel


def test_compact_full_storage_and_budget(full_cache):
    runtime, views, groups, kernel = full_cache
    assert runtime.slots is None and runtime.capacity.fixed_bytes == 0
    assert runtime.groups == {0: BLOCK}
    # Compute byte counts directly from labels, nibbles and FP32 scales.
    if kernel == 128:
        planes = (BLOCK * 4 * 128, BLOCK * 4 * 128, BLOCK * 2 * 4 * 4)
    else:
        planes = (16 * 4 * (64 * 32 * 2 + 64 * 4),) * 2
    storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for layer in views.values() for t in layer}
    assert sorted(storages.values()) == [BLOCKS * sum(planes)] * WIDTH + [BLOCKS * WIDTH * STATE_BYTES]
    for name in groups[0].layer_names:
        offset = 0
        for tensor, size in zip(views[name], planes, strict=True):
            assert tensor.data_ptr() == tensor.untyped_storage().data_ptr() + offset
            assert tensor.nbytes == BLOCKS * size
            offset += BLOCKS * size
        assert views[name][0].shape[0] == BLOCKS * (BLOCK // kernel)
    for group in groups[1:]:
        for ordinal, name in enumerate(group.layer_names):
            conv, state = views[name]
            assert conv.data_ptr() == conv.untyped_storage().data_ptr() + ordinal * BLOCKS * STATE_BYTES
            assert state.data_ptr() == conv.data_ptr() + CONV_BYTES
            assert conv.stride(0) * 2 == state.stride(0) * 4 == STATE_BYTES
    available = sum(storages.values())
    assert runtime.capacity.allocation_bytes(BLOCKS) == available
    scheduler_page = WIDTH * PAGE_BYTES
    assert runtime.capacity.scheduler_budget(available) == BLOCKS * scheduler_page
    assert runtime.capacity.scheduler_budget(available - 1) // scheduler_page == BLOCKS - 1


def test_recycle_full_retention_ids_across_groups(full_cache):
    runtime, views, groups, kernel = full_cache
    addresses = [t.data_ptr() for layer in views.values() for t in layer]
    pool = BlockPool(num_gpu_blocks=BLOCKS, enable_caching=False, hash_block_size=BLOCK)

    def admit(rid, blocks):
        return SimpleNamespace(req_id=rid, block_ids=tuple([b.block_id] for b in blocks), num_computed_tokens=0)

    def step(*new, preempted=(), finished=()):
        runtime.begin(
            SimpleNamespace(
                finished_req_ids=finished,
                preempted_req_ids=preempted,
                scheduled_new_reqs=new,
                scheduled_cached_reqs=SimpleNamespace(req_ids=[], new_block_ids=[], num_computed_tokens=[]),
            )
        )
        runtime.finish()

    def records(rid):
        for group, (block,) in zip(groups[1:], runtime.pages[rid][1:], strict=True):
            for name in group.layer_names:
                for component in views[name]:
                    yield component[block]

    first, live = pool.get_new_blocks(4), pool.get_new_blocks(4)
    step(admit("a", first), admit("b", live))
    for marker, record in enumerate(records("b"), 1):
        record.fill_(marker)
    for record in records("a"):
        record.fill_(-1)
    step(preempted={"a"})
    assert set(runtime.pages) == {"b"}
    pool.free_blocks(first)
    # Recompute from zero with the same IDs reassigned to different groups.
    reused = sorted(pool.get_new_blocks(4), key=lambda block: block.block_id)
    assert reused == first
    step(admit("a", reused[1:] + reused[:1]))
    for marker, record in enumerate(records("a"), 42):
        record.fill_(marker)
    for marker, record in enumerate(records("a"), 42):
        assert record.eq(marker).all()
    common = SimpleNamespace(offload_dummy=False, num_reqs=2)
    runtime.populate(common, 0, ["b", "a"], kernel)
    ratio = BLOCK // kernel
    ordered = torch.tensor([live[0].block_id, first[1].block_id])
    assert torch.equal(common.turboquant_block_table_cpu, ordered[:, None] * ratio + torch.arange(ratio))
    step(finished={"a"})
    pool.free_blocks(reused)
    assert set(runtime.pages) == {"b"}
    for marker, record in enumerate(records("b"), 1):
        assert record.eq(marker).all()
    assert addresses == [t.data_ptr() for layer in views.values() for t in layer]


@pytest.mark.parametrize("layout", list(KVCacheLayout))
@pytest.mark.parametrize("codec", [QuantType.TURBOQUANT_LM4, QuantType.TURBOQUANT_E8])
def test_full_allocation_contracts(monkeypatch, layout, codec):
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TURBOQUANT", "1")
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "E8" if codec is QuantType.TURBOQUANT_E8 else "LM4")
    config = _engine_config()
    config.additional_config = {}
    config.parallel_config.pipeline_parallel_size = 1
    config.scheduler_config = SimpleNamespace(max_num_seqs=2)
    config.cache_config.block_size = BLOCK
    config.cache_config.get_resolved_kv_cache_layout = lambda: layout
    dense = FullAttentionSpec(block_size=BLOCK, num_kv_heads=4, head_size=256, dtype=torch.bfloat16)
    attn = turboquant_cache_spec(dense, page_size_padded=PAGE_BYTES, codec=codec)
    state = MambaSpec(block_size=131072, shapes=((17,),), dtypes=(torch.bfloat16,), page_size_padded=PAGE_BYTES)
    groups = [KVCacheGroupSpec([name], spec) for name, spec in (("a", attn), ("m", state), ("n", state))]

    def check(compact):
        plan = get_turboquant_cache_plan(config, groups)
        assert plan.scheduler_bytes_per_block == PAGE_BYTES
        assert (plan.state_pool is not None) == compact
        assert plan.physical_bytes_per_block == (attn.real_page_size_bytes + 64 if compact else 3 * PAGE_BYTES)

    # Layout eligibility here is only for the allocator. BNSD remains unsupported by attention.
    eligible = layout in (KVCacheLayout.LBNHC, KVCacheLayout.LBHNC)
    check(eligible)
    groups[-1].kv_cache_spec = replace(state, shapes=((23,),))
    mixed = get_turboquant_cache_plan(config, groups)
    assert mixed.state_pool is None
    assert mixed.physical_bytes_per_block == 2 * PAGE_BYTES + (attn.real_page_size_bytes if eligible else PAGE_BYTES)
    groups[-1].kv_cache_spec = state
    config.parallel_config.pipeline_parallel_size = 2
    check(False)
    config.parallel_config.pipeline_parallel_size = 1
    groups[-1].host_resident = True
    check(False)
    groups[-1].host_resident = False
    groups[-1].role = KVCacheGroupRole.HISPARSE_INDEXER
    check(False)
    groups[-1].role = KVCacheGroupRole.DEFAULT
    config.kv_transfer_config = object()
    check(False)
    with pytest.raises(ValueError, match="does not support KV transfer"):
        validate_gqa(config)
