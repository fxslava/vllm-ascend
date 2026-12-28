"""CPU coverage for the sink/tail TurboQuant metadata builder."""

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.attention.backend import AttentionCGSupport

from vllm_ascend.attention.attention_v1 import AscendAttentionMetadataBuilder
from vllm_ascend.attention.turboquant import metadata as turboquant_metadata
from vllm_ascend.attention.turboquant.metadata import AscendTurboQuantMetadataBuilder

BLOCK_SIZE = 128
MAX_CONTEXT = 4096
NUM_BLOCKS = 128
CPU = torch.device("cpu")
HISTORY_TABLE = "tq_history_block_table"
HISTORY_LENS = "tq_history_lens"
WINDOW_TABLE = "bf16_window_block_table"
WINDOW_LENS = "bf16_window_lens"
QUERY_ROWS = "turboquant_hybrid_query_descriptors"
DEMOTION_ROWS = "turboquant_hybrid_demotion_descriptors"
CHUNKS = "turboquant_hybrid_chunks"
E8_READER_BUFFERS = "turboquant_hybrid_e8_reader_buffers"


@pytest.fixture
def make_builder(monkeypatch):
    def init_base(self, *_args):
        self.speculative_config = None

    monkeypatch.setattr(AscendAttentionMetadataBuilder, "__init__", init_base)

    def create(*, e8=False):
        spec = SimpleNamespace(num_kv_heads=1, head_size=256, block_size=BLOCK_SIZE, uses_e8=e8, uses_swa_sink=True)
        config = SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=MAX_CONTEXT),
            model_config=SimpleNamespace(max_model_len=MAX_CONTEXT, get_num_attention_heads=lambda _: 6),
            parallel_config=SimpleNamespace(tensor_parallel_size=1),
        )
        return AscendTurboQuantMetadataBuilder(spec, ["attention"], config, CPU)

    return create


def _scheduler_table():
    pages = torch.arange(32, dtype=torch.int32).flip(0)
    return torch.stack([pages + 32 * request for request in range(4)])


def _build(builder, contexts, query_lens, slots, *, num_tokens=None, padded_tokens=None, block_table=None, dummy=False):
    if num_tokens is None:
        num_tokens = sum(query_lens)
    if block_table is None and not dummy:
        block_table = _scheduler_table()
    common = SimpleNamespace(
        num_actual_tokens=num_tokens,
        num_input_tokens=padded_tokens if padded_tokens is not None else num_tokens,
        num_reqs=len(query_lens),
        turboquant_bf16_slots_cpu=None if slots is None else torch.tensor(slots, dtype=torch.int32),
        turboquant_block_table_cpu=block_table,
        turboquant_num_blocks=NUM_BLOCKS,
        offload_dummy=dummy,
    )
    return builder._build_backend_metadata(
        common,
        block_table=torch.empty((len(query_lens), 32), dtype=torch.int32, device="meta"),
        query_lens=torch.tensor(query_lens, dtype=torch.int32),
        seq_lens=torch.tensor(contexts, dtype=torch.int32),
        num_decodes=0,
        num_prefills=len(query_lens),
    )


def test_full_prefill_partitions_each_causal_prefix_through_4096(make_builder):
    builder = make_builder()
    plan = _build(builder, [MAX_CONTEXT], [MAX_CONTEXT], [2])
    pages = _scheduler_table()[0].tolist()
    queries = plan[QUERY_ROWS].tolist()
    sink = 6
    assert len(plan[CHUNKS]) == MAX_CONTEXT // BLOCK_SIZE
    assert plan[HISTORY_LENS].tolist() == [29 * BLOCK_SIZE]
    assert plan[HISTORY_TABLE][0, :29].tolist() == pages[1:30]
    assert plan[WINDOW_LENS].tolist() == [3 * BLOCK_SIZE]
    assert plan[WINDOW_TABLE].tolist() == [[sink, sink + 2, sink + 1]]

    hot_pages = {}
    history_pages = {}
    for chunk in plan[CHUNKS]:
        if chunk.demotion is not None:
            demotion = chunk.demotion
            assert demotion.source_page == chunk.write_page
            history_pages[demotion.destination_page] = hot_pages.pop(demotion.source_page)
            assert demotion.slots.tolist() == list(
                range(demotion.destination_page * BLOCK_SIZE, (demotion.destination_page + 1) * BLOCK_SIZE)
            )
        assert chunk.query_end - chunk.query_start == BLOCK_SIZE
        assert chunk.write_offset == 0
        assert chunk.history_end == BLOCK_SIZE + chunk.history_length
        history_ids = chunk.tq_history_block_table[0, : chunk.history_length // BLOCK_SIZE].tolist()
        assert sorted(history_pages) == sorted(history_ids)
        for row in range(chunk.query_start, chunk.query_end):
            sink_page, tail_first, tail_last, request, length, hist_len, window_len, write_slot = queries[row]
            assert request == 0 and length == row + 1
            assert write_slot == chunk.write_page * BLOCK_SIZE + row % BLOCK_SIZE
            hot_pages.setdefault(chunk.write_page, []).append(row)
            actual = [*hot_pages[sink_page]]
            for page in history_ids:
                actual.extend(history_pages[page])
            for page in (tail_first, tail_last):
                if page >= 0:
                    actual.extend(hot_pages[page])
            assert actual == list(range(length))
            assert hist_len == chunk.history_length
            assert window_len == length - hist_len

    expected_demotions = [
        [(logical + 2) * BLOCK_SIZE, sink + 1 + (logical - 1) % 2, pages[logical]] for logical in range(1, 30)
    ]
    assert plan[DEMOTION_ROWS][:29, :3].tolist() == expected_demotions
    assert torch.all(plan[DEMOTION_ROWS][29:] == -1)
    assert plan[DEMOTION_ROWS].stride(0) * plan[DEMOTION_ROWS].element_size() == 32
    assert plan[QUERY_ROWS].stride(0) * plan[QUERY_ROWS].element_size() == 32


@pytest.mark.parametrize(
    "length,history_blocks,bf16_pages,demoted_block",
    [
        (1, 0, [0, -1, -1], None),
        (128, 0, [0, -1, -1], None),
        (129, 0, [0, 1, -1], None),
        (256, 0, [0, 1, -1], None),
        (257, 0, [0, 1, 2], None),
        (384, 0, [0, 1, 2], None),
        (385, 1, [0, 2, 1], 1),
        (386, 1, [0, 2, 1], None),
        (512, 1, [0, 2, 1], None),
        (513, 2, [0, 1, 2], 2),
        (4096, 29, [0, 2, 1], None),
    ],
)
def test_incremental_decode_demotes_only_when_a_page_leaves_tail(
    make_builder, length, history_blocks, bf16_pages, demoted_block
):
    plan = _build(make_builder(), [length], [1], [0])
    (chunk,) = plan[CHUNKS]
    assert chunk.history_length == history_blocks * BLOCK_SIZE
    assert chunk.window_length == length - history_blocks * BLOCK_SIZE
    assert chunk.bf16_window_block_table.tolist() == [bf16_pages]
    assert chunk.write_offset == (length - 1) % BLOCK_SIZE
    if demoted_block is None:
        assert chunk.demotion is None
    else:
        assert chunk.demotion.source_page == chunk.write_page
        assert chunk.demotion.destination_page == int(_scheduler_table()[0, demoted_block])


def test_padded_mixed_batch_rebuild_preserves_storage_and_zeros_stale_lengths(make_builder):
    builder = make_builder()
    old = _build(builder, [385, 517, 385], [1, 150, 1], [2, 1, 0], padded_tokens=155)
    old_addresses = {
        name: old[name].data_ptr()
        for name in (HISTORY_TABLE, HISTORY_LENS, WINDOW_TABLE, WINDOW_LENS, QUERY_ROWS, DEMOTION_ROWS)
    }
    assert [(chunk.query_start, chunk.query_end) for chunk in old[CHUNKS]] == [
        (0, 1),
        (1, 18),
        (18, 146),
        (146, 151),
        (151, 152),
    ]

    fresh = _build(
        builder,
        [518, 386, 1],
        [1, 1, 153],
        [1, 2, -1],
        num_tokens=2,
        padded_tokens=155,
        block_table=_scheduler_table()[[1, 0]],
    )
    assert fresh[HISTORY_LENS].tolist() == [2 * BLOCK_SIZE, BLOCK_SIZE, 0]
    assert fresh[WINDOW_LENS].tolist() == [518 - 2 * BLOCK_SIZE, 386 - BLOCK_SIZE, 0]
    assert fresh[WINDOW_TABLE].tolist() == [[3, 4, 5], [6, 8, 7], [-1, -1, -1]]
    assert torch.all(fresh[HISTORY_TABLE][2] == -1)
    assert torch.all(fresh[QUERY_ROWS][2:, :4] == -1)
    assert torch.all(fresh[QUERY_ROWS][2:, 4:7] == 0)
    assert torch.all(fresh[QUERY_ROWS][2:, 7] == -1)
    assert torch.all(fresh[DEMOTION_ROWS] == -1)
    assert all(fresh[name].data_ptr() == address for name, address in old_addresses.items())


def test_e8_chunks_reuse_reader_scratch_and_compact_history_addresses(make_builder, monkeypatch):
    monkeypatch.setattr(turboquant_metadata, "load_turboquant_extension", lambda: True)
    builder = make_builder(e8=True)
    builder._e8_reader_enabled = True
    plan = _build(builder, [520], [520], [0])
    _, _, _, first, second = plan[CHUNKS]
    assert first.e8_request.packet_ids.flatten().tolist() == [60, 61]
    assert first.e8_request.reader_offsets is None
    assert second.e8_request.packet_ids.flatten().tolist() == [60, 61, 58, 59]
    assert (second.e8_request.query_start, second.e8_request.query_end) == (512, 520)
    assert second.e8_request.reader_offsets.tolist() == [[packet * 4352 for packet in (60, 61, 58, 59)]]
    assert plan[E8_READER_BUFFERS] is not None


def test_busy_upload_keeps_its_host_snapshot_until_event_completion(make_builder, monkeypatch):
    class DelayedEvent:
        def __init__(self):
            self.completed = False

        def record(self):
            pass

        def query(self):
            return self.completed

    builder = make_builder()
    buffers = builder._hybrid_metadata
    original = buffers._allocate_host

    def allocate_unpinned():
        buffers._pinned = False
        try:
            return original()
        finally:
            buffers._pinned = True

    monkeypatch.setattr(torch.cpu, "Event", DelayedEvent, raising=False)
    monkeypatch.setattr(buffers, "_allocate_host", allocate_unpinned)
    buffers._pinned = True

    _build(builder, [385], [1], [0])
    first_event, first_host = buffers._pending_uploads[0]
    _build(builder, [386], [1], [0])
    _build(builder, [513], [1], [0])
    assert first_host.history_lens[0] == BLOCK_SIZE
    assert all(staging is not first_host for staging in buffers._host)
    assert buffers._pending_uploads[0] == (first_event, first_host)

    first_event.completed = True
    _build(builder, [514], [1], [0])
    assert all(staging is not first_host for _, staging in buffers._pending_uploads)


def test_dummy_and_graph_capture_are_distinct(make_builder):
    builder = make_builder()
    dummy = _build(builder, [385], [1], None, dummy=True, padded_tokens=2)
    assert dummy[CHUNKS] == ()
    assert dummy[HISTORY_LENS].tolist() == [0]
    assert dummy[WINDOW_LENS].tolist() == [0]
    assert torch.all(dummy[DEMOTION_ROWS] == -1)
    assert builder.get_cudagraph_support(None, SimpleNamespace(uses_swa_sink=True)) == AttentionCGSupport.NEVER
    with pytest.raises(RuntimeError, match="requires eager execution"):
        builder.build_for_graph_capture(None)
    with pytest.raises(RuntimeError, match="requires eager execution"):
        builder.build_for_cudagraph_capture(None)


def test_hybrid_requires_authoritative_nonoverlapping_scheduler_rows(make_builder):
    builder = make_builder()
    with pytest.raises(RuntimeError, match="authoritative CPU sequence lengths"):
        builder.build(0, SimpleNamespace(_seq_lens_cpu=None, seq_lens_cpu=None))
    with pytest.raises(RuntimeError, match="CPU block-table and BF16 request-slot mirrors"):
        _build(builder, [1], [1], None)
    with pytest.raises(ValueError, match="aliased TurboQuant hybrid BF16 slot"):
        _build(builder, [1, 1], [1, 1], [0, 0])
    table = _scheduler_table()
    table[1, 1] = table[0, 1]
    with pytest.raises(ValueError, match="aliases a live history block"):
        _build(builder, [385, 385], [1, 1], [0, 1], block_table=table)


def test_poisoned_hybrid_descriptors_cover_all_live_and_padded_fields(make_builder):
    builder = make_builder()
    for pattern in (0x35353535, 0x52525252):
        for host in builder._hybrid_metadata._host:
            for tensor in host.tensors():
                tensor.fill_(pattern)
        fields = _build(builder, [1, 385], [1, 1], [1, 0], padded_tokens=4)
        for name in (HISTORY_TABLE, HISTORY_LENS, WINDOW_TABLE, WINDOW_LENS, QUERY_ROWS, DEMOTION_ROWS):
            assert not (fields[name] == pattern).any()
        assert fields[QUERY_ROWS][0].tolist() == [3, -1, -1, 0, 1, 0, 1, 384]
        assert fields[QUERY_ROWS][-1].tolist() == [-1, -1, -1, -1, 0, 0, 0, -1]
