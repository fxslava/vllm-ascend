"""Exercise the worker and scheduler cache ownership on CPU."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.core.kv_cache_interface import AscendTurboQuantAttentionSpec
from vllm_ascend.quantization.methods.kv_cache.turboquant import layout as turboquant_layout
from vllm_ascend.quantization.methods.kv_cache.turboquant.capacity import CacheCapacityPlan, E8MambaPool
from vllm_ascend.quantization.methods.kv_cache.turboquant.hybrid_cache import (
    SWA_SINK_BF16_BLOCKS,
    SWA_SINK_BLOCK_SIZE,
    TurboQuantSwaSinkSlots,
)
from vllm_ascend.quantization.quant_type import QuantType


def _native_swa_sink_spec(codec):
    num_kv_heads = 4
    head_size = 256
    return AscendTurboQuantAttentionSpec(
        block_size=SWA_SINK_BLOCK_SIZE,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        head_size_v=head_size,
        dtype=torch.bfloat16,
        uses_swa_sink=True,
        swa_sink_checkpoint_pages=2,
        codec=codec,
        pack_factor=turboquant_layout.E8_PACK_FACTOR
        if codec is QuantType.TURBOQUANT_E8
        else turboquant_layout.TURBOQUANT_PACK_FACTOR,
    )


def test_retired_mode_rejected_before_cache_allocation():
    with pytest.raises(ValueError, match="Invalid TurboQuant codec"):
        _native_swa_sink_spec(0)


@pytest.mark.parametrize("codec", [QuantType.TURBOQUANT_LM4, QuantType.TURBOQUANT_E8])
def test_native_cache_spec_separates_exact_reserve_from_scheduler_page_size(codec):
    spec = _native_swa_sink_spec(codec)
    dense_page = 2 * SWA_SINK_BLOCK_SIZE * spec.num_kv_heads * spec.head_size * torch.bfloat16.itemsize
    exact_pages = SWA_SINK_BF16_BLOCKS * 5 + spec.swa_sink_checkpoint_pages
    assert spec.swa_sink_reserve_bytes(max_num_reqs=5) == dense_page * exact_pages
    assert spec.page_size_bytes == spec.payload_bytes + spec.scale_plane_bytes < dense_page
    padded = replace(spec, page_size_padded=dense_page * 2)
    with pytest.raises(ValueError, match="GM bursts"):
        replace(padded, page_size_padded=dense_page + 1)
    with pytest.raises(ValueError, match="smaller than"):
        replace(padded, page_size_padded=32)
    assert padded.page_size_bytes == dense_page * 2
    assert padded.swa_sink_reserve_bytes(max_num_reqs=5) == spec.swa_sink_reserve_bytes(max_num_reqs=5)
    with pytest.raises(ValueError, match="requires 128-token blocks"):
        replace(padded, block_size=SWA_SINK_BLOCK_SIZE * 2)


def test_exact_request_pages_are_bounded_and_survive_reorder():
    slots = TurboQuantSwaSinkSlots(max_requests=2)
    assert slots.acquire("first") == 0
    assert slots.acquire("second") == 1
    assert slots.for_batch(["second", "first"], 3).tolist() == [1, 0, -1]
    with pytest.raises(RuntimeError, match="capacity exhausted"):
        slots.acquire("third")
    slots.release(["first"])
    assert slots.acquire("third") == 0
    assert slots.acquire("second") == 1


def test_heterogeneous_group_with_private_reserves_and_overlaid_states():
    class State(SimpleNamespace):
        pass

    packed = replace(
        _native_swa_sink_spec(QuantType.TURBOQUANT_E8),
        precision_window=128,
        swa_sink_checkpoint_pages=0,
        page_size_padded=524288,
    )
    larger = replace(packed, block_size=256, page_size_padded=1048576)
    state = State(
        page_size_bytes=524288,
        real_page_size_bytes=32,
        shapes=((1,), (7,), (1,)),
        dtypes=(torch.bfloat16, torch.float32, torch.bfloat16),
    )

    def group(**specs):
        return SimpleNamespace(layer_names=list(specs), kv_cache_spec=SimpleNamespace(kv_cache_specs=specs))

    groups = [group(a=packed, b=larger), group(c=state, d=state), group(e=state)]
    config = SimpleNamespace(
        kv_transfer_config=None,
        cache_config=SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: SimpleNamespace(is_layer_compact=True, is_block_compact=True)
        ),
    )
    pool = E8MambaPool.from_groups(config, groups, State, type(packed))
    assert pool.layer_indices == {"c": 0, "d": 1, "e": 0}
    assert pool.page_size_bytes == 64
    plan = CacheCapacityPlan.from_groups(groups, 8, pool)
    assert plan.fixed_bytes == 2 * 4194304
    assert plan.scheduler_bytes_per_block == 1572864
    assert plan.physical_bytes_per_block == 69632 * 3 + 128
    budget = plan.allocation_bytes(11)
    assert plan.scheduler_budget(budget) == 11 * 1572864
    assert plan.scheduler_budget(budget - 1) // 1572864 == 10
    with pytest.raises(ValueError, match="Duplicate"):
        CacheCapacityPlan.from_groups(groups + [groups[0]], 8, pool)
    groups[-1] = group(e=State(page_size_bytes=128, real_page_size_bytes=128))
    assert E8MambaPool.from_groups(config, groups, State, type(packed)) is None
