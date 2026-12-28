from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.attention.turboquant.metadata import AscendTurboQuantMetadataBuilder
from vllm_ascend.attention.turboquant.ops import TurboQuantOpsAdapter
from vllm_ascend.attention.turboquant_v1 import AscendTurboQuantBackend, AscendTurboQuantBackendImpl
from vllm_ascend.quantization.methods.kv_cache.turboquant.codec import TurboQuantEmulator
from vllm_ascend.quantization.methods.kv_cache.turboquant.gqa import TurboQuantValueLayout, turboquant_decode_plan
from vllm_ascend.quantization.methods.kv_cache.turboquant.layout import turboquant_scale_block_views

NUM_BLOCKS = 4
BLOCK_SIZE = 128
NUM_KV_HEADS = 4
HEAD_SIZE = 64


def _cache():
    packed_shape = (NUM_BLOCKS, BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE // 2)
    key = torch.arange(NUM_BLOCKS, dtype=torch.int8).view(-1, 1, 1, 1).expand(packed_shape).clone()
    value = key + 17
    scales = torch.arange(2 * NUM_BLOCKS * NUM_KV_HEADS * BLOCK_SIZE, dtype=torch.float32)
    return key, value, scales.view(2, NUM_BLOCKS, NUM_KV_HEADS, BLOCK_SIZE)


@pytest.mark.parametrize("layout", list(TurboQuantValueLayout))
@pytest.mark.parametrize("operation", ["copy", "swap"])
def test_block_moves_preserve_the_physical_scale_records(monkeypatch, layout, operation):
    monkeypatch.setattr(TurboQuantOpsAdapter, "value_layout", lambda self: layout)
    source = _cache()
    destination = source if operation == "copy" else tuple(torch.full_like(plane, -7) for plane in source)
    before = tuple(plane.clone() for plane in destination)
    source_before = tuple(plane.clone() for plane in source)
    mapping = torch.tensor([[0, 2], [2, 0]], dtype=torch.int64)
    src, dst = mapping.unbind(1)

    if operation == "copy":
        AscendTurboQuantBackend.copy_blocks([destination], mapping)
    else:
        AscendTurboQuantBackend.swap_blocks(list(source), list(destination), mapping)

    for index in (0, 1):
        before[index][dst] = source_before[index][src]
        assert torch.equal(destination[index], before[index])
    if layout is TurboQuantValueLayout.NZ_TILED:
        before[2].view(NUM_BLOCKS, -1)[dst] = source_before[2].view(NUM_BLOCKS, -1)[src]
    else:
        before[2][:, dst] = source_before[2][:, src]
    assert torch.equal(destination[2], before[2]), "scale records were copied using the wrong page axis"
    if operation == "swap":
        for original, unchanged in zip(source, source_before):
            assert torch.equal(original, unchanged)


@pytest.mark.parametrize("layout", list(TurboQuantValueLayout))
def test_impl_block_views_zero_only_the_selected_scale_page(layout):
    cache = _cache()
    original = cache[2].clone()
    impl = object.__new__(AscendTurboQuantBackendImpl)
    impl.adapter = TurboQuantOpsAdapter()
    impl.adapter.value_layout = lambda: layout
    views = impl.get_kv_cache_block_views(cache)
    for view in views[2:]:
        assert view.shape[0] == NUM_BLOCKS
        view[2].zero_()
    if layout is TurboQuantValueLayout.NZ_TILED:
        original.view(NUM_BLOCKS, -1)[2].zero_()
    else:
        original[:, 2].zero_()
    assert torch.equal(cache[2], original)


def test_nz_scale_views_refuse_records_without_the_required_padding():
    scales = torch.zeros((2, NUM_BLOCKS, 2, BLOCK_SIZE), dtype=torch.float32)
    with pytest.raises(ValueError, match="aligned bursts"):
        turboquant_scale_block_views(scales, slot_major=True)


def test_prefill_slots_follow_live_pages_across_boundaries_and_host_buffer_reuse():
    builder, metadata, table, queries, contexts = _slot_validation_inputs()
    live_tokens = metadata.num_actual_tokens
    assert builder._prefill_slots_from_host(table, queries, contexts, live_tokens) == [383, 1152, 641, 642, 643]

    # Reuse the host table for a remapped second request. Ignore trailing FIA padding.
    table[1, 0] = 6
    assert builder._prefill_slots_from_host(table, queries, contexts, live_tokens) == [383, 1152, 769, 770, 771]


def test_prefill_slot_planning_rejects_missing_live_rows():
    builder, metadata, table, queries, contexts = _slot_validation_inputs()
    with pytest.raises(ValueError, match="does not cover the prefill slots"):
        builder._prefill_slots_from_host(table, queries[:1], contexts[:1], metadata.num_actual_tokens)


def _slot_validation_inputs():
    builder = object.__new__(AscendTurboQuantMetadataBuilder)
    builder._decode_plans = tuple(turboquant_decode_plan(tokens, NUM_KV_HEADS, 32) for tokens in range(4))
    builder._block_size = BLOCK_SIZE
    metadata = SimpleNamespace(
        num_reqs=2,
        num_actual_tokens=5,
        slot_mapping=torch.tensor([383, 1152, 641, 642, 643, -1], dtype=torch.int32),
    )
    table = torch.tensor([[2, 9, -1], [5, -1, -1]], dtype=torch.int32)
    queries = torch.tensor([2, 3, 7], dtype=torch.int32)
    contexts = torch.tensor([129, 4, 1], dtype=torch.int32)
    return builder, metadata, table, queries, contexts


def test_dummy_metadata_invalidates_previous_request_slots_before_upload():
    builder, metadata, table, queries, contexts = _slot_validation_inputs()
    metadata.offload_dummy = True
    previous_slots = metadata.slot_mapping
    builder._prefill_kernel_enabled = False

    def upload(*args):
        assert previous_slots.tolist() == [-1] * previous_slots.numel()
        return contexts, contexts

    builder._refresh_context_lens = upload
    builder._refresh_tiling = upload
    builder._tiling = builder._workspace = builder._query_rot = object()
    extra = builder._build_backend_metadata(
        metadata,
        block_table=table,
        query_lens=queries,
        seq_lens=contexts,
        num_decodes=0,
        num_prefills=2,
    )
    assert metadata.slot_mapping is previous_slots
    assert extra["turboquant_ingestion_slot_mapping"].tolist() == [-1] * metadata.num_actual_tokens
    assert extra["turboquant_strip_plan"] is None

    cache = _cache()
    before = tuple(plane.clone() for plane in cache)
    emulator = TurboQuantEmulator(HEAD_SIZE, torch.device("cpu"))
    activations = torch.ones(metadata.num_actual_tokens, NUM_KV_HEADS, HEAD_SIZE)
    TurboQuantOpsAdapter()._write_slots(
        activations, activations, *cache, previous_slots[: metadata.num_actual_tokens], emulator
    )
    for actual, original in zip(cache, before):
        assert torch.equal(actual, original), "dummy execution overwrote the previous request's cache"
