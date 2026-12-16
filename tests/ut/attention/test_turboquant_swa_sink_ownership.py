# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Exercise the worker and scheduler cache ownership on CPU."""

import ast
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.attention import turboquant_layout
from vllm_ascend.attention.turboquant_hybrid_cache import (
    SWA_SINK_BF16_BLOCKS,
    SWA_SINK_BLOCK_SIZE,
    TurboQuantSwaSinkSlots,
    swa_sink_history_blocks,
)
from vllm_ascend.turboquant.capacity import CacheCapacityPlan, E8MambaPool
from vllm_ascend.turboquant.layout import BlockGeometry, FixedReserve

REPO = Path(__file__).resolve().parents[3]


def _load_class(filename, name, namespace, method_names=None):
    source = REPO / filename
    tree = ast.parse(source.read_text(encoding="utf-8"))
    node = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)
    if method_names is not None:
        node.bases = []
        node.body = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name in method_names]
    future_annotations = ast.parse("from __future__ import annotations").body[0]
    module = ast.Module(body=[future_annotations, node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
    return namespace[name]


@dataclass(frozen=True, kw_only=True)
class _FullAttentionSpec:
    block_size: int
    num_kv_heads: int
    head_size: int
    head_size_v: int
    dtype: torch.dtype
    page_size_padded: int | None = None

    def __post_init__(self):
        pass

    @property
    def page_size_bytes(self):
        return self.page_size_padded or self.unpadded_page_size_bytes


def _native_swa_sink_spec(quant_mode):
    spec_cls = _load_class(
        "vllm_ascend/core/kv_cache_interface.py",
        "AscendTurboQuantAttentionSpec",
        {
            **vars(turboquant_layout),
            "BlockGeometry": BlockGeometry,
            "FixedReserve": FixedReserve,
            "__name__": __name__,
            "dataclass": dataclass,
            "FullAttentionSpec": _FullAttentionSpec,
            "SWA_SINK_BF16_BLOCKS": SWA_SINK_BF16_BLOCKS,
            "SWA_SINK_BLOCK_SIZE": SWA_SINK_BLOCK_SIZE,
            "get_dtype_size": lambda dtype: dtype.itemsize,
        },
    )
    num_kv_heads = 4
    head_size = 256
    return spec_cls(
        block_size=SWA_SINK_BLOCK_SIZE,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        head_size_v=head_size,
        dtype=torch.bfloat16,
        uses_swa_sink=True,
        swa_sink_checkpoint_pages=2,
        quant_mode=quant_mode,
        pack_factor=turboquant_layout.E8_PACK_FACTOR if quant_mode == 2 else turboquant_layout.TURBOQUANT_PACK_FACTOR,
    )


@pytest.mark.parametrize("quant_mode", [0, turboquant_layout.TURBOQUANT_E8_QUANT_MODE])
def test_native_cache_spec_separates_exact_reserve_from_scheduler_page_size(quant_mode):
    spec = _native_swa_sink_spec(quant_mode)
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


class _BlockPool:
    hash_block_size = SWA_SINK_BLOCK_SIZE

    def __init__(self):
        self.hash_to_page = {}

    def cache_full_blocks(self, *, request, blocks, num_cached_blocks, num_full_blocks, block_mask, **kwargs):
        for position, eligible in enumerate(block_mask, start=num_cached_blocks):
            if eligible:
                self.hash_to_page[request.block_hashes[position]] = blocks[position]
        assert num_full_blocks - num_cached_blocks == len(block_mask)


class _FullAttentionManager:
    def __init__(self, spec, *, block_pool):
        self.kv_cache_spec = spec
        self.block_size = spec.block_size
        self.kv_cache_group_id = 0
        self.block_pool = block_pool
        self.req_to_blocks = {}
        self.num_cached_block = {}

    @classmethod
    def find_longest_cache_hit(cls, hashes, max_length, group_ids, block_pool, spec, *args):
        blocks = []
        for block_hash in hashes[: max_length // spec.block_size]:
            block = block_pool.hash_to_page.get(block_hash)
            if block is None:
                break
            blocks.append(block)
        return tuple(list(blocks) for _ in group_ids), len(blocks) * spec.block_size

    def pop_blocks_for_free(self, request_id):
        self.num_cached_block.pop(request_id, None)
        return self.req_to_blocks.pop(request_id, [])


@pytest.fixture
def scheduler_cache():
    manager_cls = _load_class(
        "vllm_ascend/core/single_type_kv_cache_manager.py",
        "AscendTurboQuantAttentionManager",
        {"FullAttentionManager": _FullAttentionManager, "swa_sink_history_blocks": swa_sink_history_blocks},
    )
    spec = SimpleNamespace(block_size=SWA_SINK_BLOCK_SIZE, uses_swa_sink=True, swa_sink_checkpoint_pages=1)
    manager = manager_cls(spec, block_pool=_BlockPool())
    blocks = [SimpleNamespace(block_id=i) for i in (1, 4, 6, 2)]
    manager.req_to_blocks["producer"] = blocks
    return manager, blocks


def test_precision_ring_is_never_published_or_reused(scheduler_cache):
    manager, blocks = scheduler_cache
    manager.kv_cache_spec.precision_window = 128
    request = SimpleNamespace(request_id="producer", num_computed_tokens=385, block_hashes=[0, 1, 2, 3])
    manager.cache_blocks(request, 385, replay_boundaries=())
    assert not manager.block_pool.hash_to_page
    manager.block_pool.hash_to_page[0] = blocks[0]
    assert manager.find_longest_cache_hit(
        request.block_hashes, 384, [0], manager.block_pool, manager.kv_cache_spec, False, SWA_SINK_BLOCK_SIZE
    ) == (([],), 0)


def test_scheduler_publishes_only_retired_history_and_caps_prefix_at_exact_sink(scheduler_cache):
    manager, blocks = scheduler_cache
    request = SimpleNamespace(
        request_id="producer", num_computed_tokens=385, num_in_flight_tokens=257, block_hashes=[0, 1, 2, 3]
    )
    manager.cache_blocks(request, 385, replay_boundaries=())
    assert manager.block_pool.hash_to_page == {0: blocks[0]}

    request.num_in_flight_tokens = 1
    manager.cache_blocks(request, 385, replay_boundaries=())
    assert manager.block_pool.hash_to_page == {0: blocks[0]}
    request.num_in_flight_tokens = 0
    manager.cache_blocks(request, 385, replay_boundaries=())
    assert manager.block_pool.hash_to_page == {0: blocks[0], 1: blocks[1]}

    hit = manager.find_longest_cache_hit(
        request.block_hashes, 255, [0], manager.block_pool, manager.kv_cache_spec, False, SWA_SINK_BLOCK_SIZE
    )
    assert hit == (([blocks[0]],), SWA_SINK_BLOCK_SIZE)
    manager.block_pool.hash_to_page[0] = blocks[1]
    miss = manager.find_longest_cache_hit(
        request.block_hashes, 384, [0], manager.block_pool, manager.kv_cache_spec, False, SWA_SINK_BLOCK_SIZE
    )
    assert miss == (([],), 0)


@pytest.mark.parametrize("still_in_flight", [False, True])
def test_scheduler_flushes_only_retired_blocks_when_request_releases_first_step(scheduler_cache, still_in_flight):
    manager, blocks = scheduler_cache
    request = SimpleNamespace(
        request_id="producer", num_computed_tokens=0, num_in_flight_tokens=0, block_hashes=range(4)
    )
    manager.cache_blocks(request, 385, replay_boundaries=())
    assert manager.block_pool.hash_to_page == {}

    # A one-output request may release its cache without another allocation.
    # Preemption can also release the table before the forward has retired.
    request.num_computed_tokens = 385
    request.num_in_flight_tokens = 385 if still_in_flight else 0
    assert manager.pop_blocks_for_free(request.request_id) == blocks
    expected = {} if still_in_flight else {0: blocks[0], 1: blocks[1]}
    assert manager.block_pool.hash_to_page == expected
    assert manager.pop_blocks_for_free(request.request_id) == []
    assert manager._pending_publications == {}


def test_heterogeneous_group_with_private_reserves_and_overlaid_states():
    class State(SimpleNamespace):
        pass

    packed = replace(
        _native_swa_sink_spec(2), precision_window=128, swa_sink_checkpoint_pages=0, page_size_padded=524288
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
