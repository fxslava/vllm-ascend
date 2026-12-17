# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Exercise the worker and scheduler cache ownership on CPU."""

import ast
import logging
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
    swa_sink_bf16_plane_views,
    swa_sink_history_blocks,
)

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


def _planes(num_pages):
    num_heads = 1
    head_size = 2
    size = 2 * num_pages * SWA_SINK_BLOCK_SIZE * num_heads * head_size * torch.bfloat16.itemsize
    raw = torch.empty(size, dtype=torch.int8)
    return swa_sink_bf16_plane_views(raw, num_pages, num_heads, head_size)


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
        pack_factor=turboquant_layout.E8_PACK_FACTOR if quant_mode else turboquant_layout.TURBOQUANT_PACK_FACTOR,
    )


@pytest.mark.parametrize("quant_mode", [0, turboquant_layout.TURBOQUANT_E8_QUANT_MODE])
def test_native_cache_spec_separates_exact_reserve_from_scheduler_page_size(quant_mode):
    spec = _native_swa_sink_spec(quant_mode)
    dense_page = 2 * SWA_SINK_BLOCK_SIZE * spec.num_kv_heads * spec.head_size * torch.bfloat16.itemsize
    exact_pages = SWA_SINK_BF16_BLOCKS * 5 + spec.swa_sink_checkpoint_pages
    assert spec.swa_sink_reserve_bytes(max_num_reqs=5) == dense_page * exact_pages
    assert spec.page_size_bytes == spec.payload_bytes + spec.scale_plane_bytes < dense_page
    padded = replace(spec, page_size_padded=dense_page * 2)
    assert padded.page_size_bytes == dense_page * 2
    assert padded.swa_sink_reserve_bytes(max_num_reqs=5) == spec.swa_sink_reserve_bytes(max_num_reqs=5)
    with pytest.raises(ValueError, match="requires 128-token blocks"):
        replace(padded, block_size=SWA_SINK_BLOCK_SIZE * 2)


@pytest.mark.parametrize("quant_mode", [0, turboquant_layout.TURBOQUANT_E8_QUANT_MODE])
@pytest.mark.parametrize("window", [0, 37, 128])
def test_private_qwen_layers_fit_worker_budget_and_bind_only_live_bf16_pages(quant_mode, window):
    spec = _native_swa_sink_spec(quant_mode)
    max_requests = spec.swa_sink_checkpoint_pages
    reserve = spec.swa_sink_reserve_bytes(max_requests)
    common_page_size = reserve // (SWA_SINK_BF16_BLOCKS * max_requests + spec.swa_sink_checkpoint_pages)
    if window:
        spec = replace(spec, precision_window=window, swa_sink_checkpoint_pages=0)
        reserve = spec.swa_sink_reserve_bytes(max_requests)
    spec = replace(spec, page_size_padded=common_page_size)
    num_blocks = 4

    class _MambaSpec(SimpleNamespace):
        pass

    attn = "model.layers.3.self_attn.attn"
    mamba = "model.layers.2.linear_attn"
    specs = {attn: spec, mamba: _MambaSpec(page_size_bytes=common_page_size)}
    groups = [
        SimpleNamespace(layer_names=[name], kv_cache_spec=layer_spec, kv_cache_group_id=i, backend=None)
        for i, (name, layer_spec) in enumerate(specs.items())
    ]
    config = SimpleNamespace(
        num_blocks=num_blocks,
        kv_cache_groups=groups,
        kv_cache_tensors=[
            SimpleNamespace(
                size=num_blocks * spec.page_size_bytes, layers=[name], layer_stride=num_blocks * spec.page_size_bytes
            )
            for name in specs
        ],
    )
    namespace = {
        "torch": torch,
        "logger": logging.getLogger(__name__),
        "AttentionSpec": _FullAttentionSpec,
        "FullAttentionSpec": _FullAttentionSpec,
        "MambaSpec": _MambaSpec,
        "AscendTurboQuantAttentionSpec": type(spec),
        "UniformTypeKVCacheSpecs": type("UniformSpec", (), {}),
        "AttentionLayerBase": object,
        "TurboQuantSwaSinkSlots": TurboQuantSwaSinkSlots,
        "SWA_SINK_BF16_BLOCKS": SWA_SINK_BF16_BLOCKS,
        "SWA_SINK_BLOCK_SIZE": SWA_SINK_BLOCK_SIZE,
        "swa_sink_bf16_plane_views": swa_sink_bf16_plane_views,
        "turboquant_carve_planes": turboquant_layout.turboquant_carve_planes,
        "turboquant_plane_views": turboquant_layout.turboquant_plane_views,
        "requires_padded_page_layout": lambda _: False,
        "get_e8_mamba_pool": lambda *_: None,
        "is_deepseek_v41_cache": lambda _: False,
        "is_glm5_next_cache_spec": lambda _: False,
        "get_layers_from_vllm_config": lambda *_: {},
        "get_layerwise_reuse_config": lambda _: None,
        "get_kv_cache_tensor_layers": lambda tensor: tensor.layers,
        "get_kv_cache_groups": lambda *_: groups,
    }
    runner_cls = _load_class(
        "vllm_ascend/worker/model_runner_v1.py",
        "NPUModelRunner",
        namespace,
        {
            "_allocate_kv_cache_tensors",
            "_carve_turboquant_planes",
            "_reshape_kv_cache_tensors",
            "_block_major_kv_caches",
        },
    )
    runner = runner_cls()
    runner.device = torch.device("cpu")
    runner.max_num_reqs = max_requests
    runner.ascend_config = SimpleNamespace(
        kvpp_config=SimpleNamespace(size=1), xlite_graph_config=SimpleNamespace(enabled=False)
    )
    runner.vllm_config = SimpleNamespace(
        kv_transfer_config=None,
        cache_config=SimpleNamespace(get_resolved_kv_cache_layout=lambda: SimpleNamespace()),
        scheduler_config=SimpleNamespace(max_num_seqs=max_requests),
    )
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    runner.model_config = SimpleNamespace(hf_text_config=SimpleNamespace(model_type="qwen3_5"))
    runner.use_dcp = runner.use_sparse = runner.use_compress = runner.sparse_kv_offload_enabled = False
    runner.runner_only_attn_layers = set()
    runner._kv_cache_spec_attn_group_iterator = lambda: iter(groups[:1])
    runner._get_layer_kv_cache_specs = lambda _: specs
    runner._is_c8_mxfp_kv_cache = lambda _: False
    runner._uses_page_strided_kv_layout = lambda _: False
    worker_cls = _load_class(
        "vllm_ascend/worker/worker.py", "NPUWorker", namespace, {"_scale_kv_cache_memory_for_multi_group"}
    )
    worker = worker_cls()
    worker.model_config = runner.model_config
    worker.vllm_config = runner.vllm_config
    worker.model_runner = runner
    worker.get_kv_cache_spec = lambda: specs

    attention_bytes = spec.real_page_size_bytes if quant_mode and window else common_page_size
    available_bytes = num_blocks * (common_page_size + attention_bytes) + reserve
    assert worker._scale_kv_cache_memory_for_multi_group(available_bytes) == num_blocks * common_page_size
    with pytest.raises(ValueError, match="available KV cache budget"):
        worker._scale_kv_cache_memory_for_multi_group(reserve - 1)
    raw = runner._allocate_kv_cache_tensors(config)
    storages = [plane.untyped_storage() for plane in (*raw[attn], raw[mamba])]
    memory = {storage.data_ptr(): storage.nbytes() for storage in storages}
    assert sum(memory.values()) == available_bytes

    cache = runner._reshape_kv_cache_tensors(config, raw, [SWA_SINK_BLOCK_SIZE])[attn]
    assert len(cache) == (4 if spec.uses_e8 else 5)
    assert cache[0].shape[0] == num_blocks
    assert (
        cache[-2].shape
        == cache[-1].shape
        == (
            max_requests if window else SWA_SINK_BF16_BLOCKS * max_requests,
            window or SWA_SINK_BLOCK_SIZE,
            spec.num_kv_heads,
            spec.head_size,
        )
    )
    assert runner._turboquant_swa_sink_slots.has_checkpoints == (window == 0)
    runner.kv_caches = [cache]
    assert all(plane.dtype != torch.bfloat16 for plane in runner._block_major_kv_caches()[0])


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


def test_worker_reuses_immutable_bf16_sink_after_producer_releases_its_slot():
    runner_cls = _load_class(
        "vllm_ascend/worker/model_runner_v1.py",
        "NPUModelRunner",
        {"SWA_SINK_BLOCK_SIZE": SWA_SINK_BLOCK_SIZE},
        {"_update_turboquant_swa_sink_slots", "_publish_turboquant_swa_sink_checkpoints"},
    )
    runner = runner_cls()
    pool = runner._turboquant_swa_sink_slots = TurboQuantSwaSinkSlots(max_requests=1)
    hot = _planes(SWA_SINK_BF16_BLOCKS)
    checkpoints = _planes(1)
    pool.register_checkpoints(0, hot, checkpoints)
    runner.requests = {"producer": SimpleNamespace(num_computed_tokens=0, block_ids=([1, 2, 3, 4],))}

    def step(request_id, num_tokens, *, newly_admitted=True, finished=(), preempted=(), resumed=()):
        return SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id=request_id)] if newly_admitted else [],
            scheduled_cached_reqs=SimpleNamespace(resumed_req_ids=set(resumed)),
            finished_req_ids=set(finished),
            preempted_req_ids=set(preempted),
            num_scheduled_tokens={request_id: num_tokens},
        )

    producer = step("producer", 385)
    runner._update_turboquant_swa_sink_slots(producer)
    exact_key = torch.linspace(-2, 2, hot[0][0].numel(), dtype=torch.bfloat16).view_as(hot[0][0])
    exact_val = -exact_key
    hot[0][0].copy_(exact_key)
    hot[1][0].copy_(exact_val)
    runner._publish_turboquant_swa_sink_checkpoints(producer)

    # Racing ownership changes can reuse the worker slot, while scheduler
    # block one still owns the immutable BF16 checkpoint.
    hot[0].zero_()
    hot[1].zero_()
    runner._publish_turboquant_swa_sink_checkpoints(producer)
    runner.requests["reader"] = SimpleNamespace(num_computed_tokens=128, block_ids=([1, 5],))
    runner._update_turboquant_swa_sink_slots(step("reader", 128, finished=("producer",)))
    assert pool.for_batch(["reader"], 1).tolist() == [0]
    torch.testing.assert_close(hot[0][0], exact_key, rtol=0, atol=0)
    torch.testing.assert_close(hot[1][0], exact_val, rtol=0, atol=0)
    assert not torch.count_nonzero(hot[0][1:])

    # Once the scheduler evicts and reassigns block one, its prior
    # checkpoint is invalid even before the new producer reaches 128.
    runner.requests["next"] = SimpleNamespace(num_computed_tokens=0, block_ids=([1],))
    runner._update_turboquant_swa_sink_slots(step("next", 64, preempted=("reader",)))
    with pytest.raises(RuntimeError, match="checkpoint .* is missing"):
        pool.restore_checkpoints("next", ([1],))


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
