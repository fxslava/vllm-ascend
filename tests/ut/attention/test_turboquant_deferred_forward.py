"""Exercise deferred attention with real CPU cache codecs and a dense FIA oracle."""

from dataclasses import replace
from inspect import signature
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from tests.helpers.turboquant import OpRecorder, make_decode_buffers
from tests.helpers.turboquant_attention import _attention, make_turboquant_backend, make_turboquant_cache
from tests.ut.attention.test_turboquant_continuation import _mock_fia
from vllm_ascend.attention import turboquant_v1
from vllm_ascend.attention.attention_v1 import AscendAttentionMetadataBuilder, AscendAttentionState
from vllm_ascend.attention.turboquant import metadata as turboquant_metadata
from vllm_ascend.attention.turboquant import ops as turboquant_ops
from vllm_ascend.attention.turboquant.precision import E8_EVICTION_BATCH_ROWS
from vllm_ascend.quantization.methods.kv_cache.turboquant import e8, reference_cache
from vllm_ascend.quantization.methods.kv_cache.turboquant.capacity import DeferredPrefillGeometry
from vllm_ascend.quantization.methods.kv_cache.turboquant.deferred import DeferredPrefillPool
from vllm_ascend.quantization.methods.kv_cache.turboquant.gqa import (
    TURBOQUANT_KERNEL_KV_HEADS,
    TURBOQUANT_OP_RESHAPE_AND_CACHE,
    TURBOQUANT_STRIP_TOKENS,
    turboquant_decode_plan,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant.plan import Retention

CPU = torch.device("cpu")
BLOCK = 128
HEAD_SIZE = 256
LAYER = "attention"
NUM_BLOCKS = 3


def _setup(monkeypatch, codec, window, kv_heads=1):
    monkeypatch.delenv("ENABLE_TURBOQUANT", raising=False)
    monkeypatch.delenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", raising=False)
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", codec)
    monkeypatch.setenv("TURBOQUANT_KERNEL_STAGES", "none")
    monkeypatch.setattr(turboquant_v1, "_stream_is_capturing", lambda: False)
    monkeypatch.setattr(turboquant_ops, "_stream_is_capturing", lambda: False)
    monkeypatch.setattr(turboquant_metadata, "_stream_is_capturing", lambda: False)
    monkeypatch.setattr(turboquant_v1, "notify_kv_cache_written", lambda: None)
    backend = make_turboquant_backend(2 * kv_heads, kv_heads, HEAD_SIZE)
    policy = replace(
        backend.plan.gqa,
        enabled=True,
        precision_window=window,
        retention=Retention.PRECISION if window else Retention.FULL,
    )
    geometry = DeferredPrefillGeometry((LAYER,), 512, backend.num_kv_heads, HEAD_SIZE)
    backend.plan = replace(backend.plan, gqa=policy, deferred_prefill_tokens=geometry.requested_tokens)
    backend.adapter.plan = backend.plan
    backend.attn_type = "decoder"
    backend.key_cache = backend.value_cache = None
    layer = SimpleNamespace(layer_name=LAYER, _k_scale_float=1.0, _v_scale_float=1.0)
    backend._bind_codec_constants(layer, CPU)
    packed = make_turboquant_cache(backend, NUM_BLOCKS, 2, CPU)[:-2]
    for plane in packed:
        plane.zero_()
    pool = DeferredPrefillPool(geometry, CPU)
    mask = torch.ones(2048, 2048, dtype=torch.int8).triu(1)
    _mock_fia(monkeypatch, backend, mask)
    return backend, layer, packed, pool, mask


def _builder(backend):
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=3),
        model_config=SimpleNamespace(max_model_len=2 * BLOCK, get_num_attention_heads=lambda _: backend.num_heads),
        parallel_config=SimpleNamespace(),
    )
    spec = SimpleNamespace(num_kv_heads=backend.num_kv_heads, head_size=HEAD_SIZE, block_size=BLOCK)
    with patch.object(AscendAttentionMetadataBuilder, "__init__", return_value=None):
        return turboquant_metadata.AscendTurboQuantMetadataBuilder(spec, [LAYER], config, CPU, plan=backend.plan)


def _prepare(builder, meta, counts, lengths):
    decodes = int((~meta.is_prefilling).sum())
    fields = builder._build_backend_metadata(
        meta,
        block_table=meta.block_tables,
        query_lens=counts,
        seq_lens=lengths,
        num_decodes=decodes,
        num_prefills=len(counts) - decodes,
    )
    vars(meta).update(fields)


def _watch_writes(monkeypatch, adapter):
    """Snapshot destination IDs before pool reuse, without retaining activation references."""
    writes = []

    def spy(writer):
        def record(*args, **kwargs):
            slots = signature(writer).bind(*args, **kwargs).arguments["slot_mapping"]
            writes.extend(slots.tolist())
            return writer(*args, **kwargs)

        return record

    for name in ("write_e8_slots", "reshape_and_cache_prefill", "reshape_scatter_decode"):
        monkeypatch.setattr(adapter, name, spy(getattr(adapter, name)))
    return writes


@pytest.mark.parametrize("codec,window", [("LM4", 0), ("LM4", 3), ("E8", 0), ("E8", 3), ("E8", 8)])
@pytest.mark.parametrize("chunked", [False, True], ids=["single", "chunked"])
def test_deferred_original_kv(monkeypatch, codec, window, chunked):
    backend, layer, packed, pool, mask = _setup(monkeypatch, codec, window)
    # Cross a noncontiguous page boundary for LM4. Bound the exhaustive CPU E8 search.
    length = BLOCK + 5 if codec == "LM4" else 7
    ends = (length - 4, length - 1, length) if chunked else (length,)
    assert pool.reserve("prompt", length)
    pages = torch.tensor([[2, 0]], dtype=torch.int32)
    rng = torch.Generator().manual_seed(578)
    q, k, v = (torch.randn(length, h, HEAD_SIZE, generator=rng).bfloat16() for h in (2, 1, 1))
    expected_cache = tuple(plane.clone() for plane in packed)
    prefix = max(0, length - window)
    positions = torch.arange(prefix)
    slots = pages[0, positions // BLOCK] * BLOCK + positions % BLOCK
    if backend._uses_e8 and prefix:
        reference_cache.write_e8_slots(k[:prefix], v[:prefix], *expected_cache, slots.long(), backend.emulator)
    elif prefix:
        reference_cache.write_slots(
            k[:prefix],
            v[:prefix],
            *expected_cache,
            slots,
            backend.emulator,
            rotate=backend.adapter.rotate,
            layout=backend.adapter.value_layout(),
            lloyd_max_folds=("key", "key" if window else "value"),
        )
    rings = tuple(torch.zeros(2, window, 1, HEAD_SIZE, dtype=torch.bfloat16) for _ in range(2)) if window else ()
    builder = _builder(backend)
    writes = _watch_writes(monkeypatch, backend.adapter)

    def forbidden(*args, **kwargs):
        pytest.fail("Admitted prefill attempted to reconstruct compressed history")

    for name in ("gather", "read_e8_packets", "dequantize_cache"):
        monkeypatch.setattr(backend.adapter, name, forbidden)
    monkeypatch.setattr(reference_cache, "reconstruct_live_nz", forbidden)

    start = 0
    for end in ends:
        count = end - start
        step = pool.step("prompt", start, end)
        meta = SimpleNamespace(
            turboquant_deferred=(step,),
            attn_state=AscendAttentionState.ChunkedPrefill if start else AscendAttentionState.PrefillNoCache,
            causal=True,
            num_actual_tokens=count,
            actual_seq_lengths_q=[count],
            seq_lens_list=[end],
            block_tables=pages,
            attn_mask=mask,
            turboquant_block_table_cpu=pages,
            turboquant_bf16_slots_cpu=torch.tensor([1]),
            turboquant_num_blocks=NUM_BLOCKS,
            is_prefilling=torch.tensor([True]),
        )
        _prepare(builder, meta, torch.tensor([count]), torch.tensor([end]))
        key, value = k[start:end].clone(), v[start:end].clone()
        output = torch.full_like(q[start:end], torch.nan)
        backend.forward(layer, q[start:end], key, value, packed + rings, meta, output=output)
        pool.commit(step)
        # A later chunk must never read through a retained view of these projections.
        key.fill_(torch.nan)
        value.fill_(torch.nan)
        causal = torch.arange(end)[None, :] > torch.arange(start, end)[:, None]
        expected = _attention(q[start:end], k[:end], v[:end], causal, backend.scale)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        if end < length:
            assert not writes
            assert all(not torch.count_nonzero(plane) for plane in packed)
        start = end

    assert writes == slots.tolist()
    for actual, expected in zip(packed, expected_cache):
        assert torch.equal(actual, expected)
    for ring, original in zip(rings, (k, v)):
        live = min(length, window)
        assert torch.equal(ring[1, :live], original[-live:].roll(prefix % window, dims=0))
        assert not torch.count_nonzero(ring[0])


@pytest.mark.parametrize("codec", ["LM4", "E8"])
@pytest.mark.parametrize("window", [0, 4], ids=["compressed", "ring"])
def test_deferred_in_mixed_batch(monkeypatch, codec, window):
    """A decode, an admitted prompt, and a fallback continuation have distinct ownership."""
    backend, layer, packed, pool, mask = _setup(monkeypatch, codec, window)
    pages = torch.tensor([[2], [0], [1]], dtype=torch.int32)
    counts = torch.tensor([1, 2, 2])
    lengths = torch.tensor([2, 2, 3])
    assert pool.reserve("admitted", 5)
    step = pool.step("admitted", 0, 2)
    meta = SimpleNamespace(
        turboquant_deferred=(None, step, None),
        attn_state=AscendAttentionState.ChunkedPrefill,
        causal=True,
        num_actual_tokens=5,
        actual_seq_lengths_q=counts.cumsum(0).tolist(),
        seq_lens_list=lengths.tolist(),
        block_tables=pages,
        slot_mapping=torch.tensor([2 * BLOCK + 1, 0, 1, BLOCK + 1, BLOCK + 2], dtype=torch.int32),
        attn_mask=mask,
        turboquant_block_table_cpu=pages,
        turboquant_bf16_slots_cpu=torch.tensor([1, 2, 0]),
        turboquant_num_blocks=NUM_BLOCKS,
        is_prefilling=torch.tensor([False, True, True]),
    )
    rings = ()
    if window:
        rings = tuple(torch.zeros(3, window, 1, HEAD_SIZE, dtype=torch.bfloat16) for _ in range(2))
    _prepare(_builder(backend), meta, counts, lengths)
    writes = _watch_writes(monkeypatch, backend.adapter)
    rng = torch.Generator().manual_seed(578)
    q, k, v = (torch.randn(5, h, HEAD_SIZE, generator=rng).bfloat16() for h in (2, 1, 1))
    output = torch.full_like(q, torch.nan)
    backend.forward(layer, q, k, v, packed + rings, meta, output=output)
    pool.commit(step)

    # Zero scales (or zero ring contents) give each ongoing request a single zero KV row.
    for rows, prefix in ((slice(0, 1), 1), (slice(1, 3), 0), (slice(3, 5), 1)):
        key, value = (torch.cat((torch.zeros_like(x[:prefix]), x[rows])) for x in (k, v))
        causal = torch.ones(len(q[rows]), len(key), dtype=torch.bool).triu(prefix + 1)
        expected = _attention(q[rows], key, value, causal, backend.scale)
        torch.testing.assert_close(output[rows], expected, rtol=0, atol=0)
    if window:
        assert not writes
        for ring, original in zip(rings, (k, v)):
            assert torch.equal(ring[1, 1], original[0])
            assert torch.equal(ring[0, 1:3], original[3:])
    else:
        assert sorted(writes) == [BLOCK + 1, BLOCK + 2, 2 * BLOCK + 1]


def test_deferred_native_lm4_final_strip(monkeypatch):
    """Run the real planner and adapter up to the native writer ABI."""
    backend, layer, packed, pool, mask = _setup(monkeypatch, "LM4", 0, kv_heads=TURBOQUANT_KERNEL_KV_HEADS)
    writer = OpRecorder()
    monkeypatch.setattr(backend.adapter, "_resolve_kernel", {TURBOQUANT_OP_RESHAPE_AND_CACHE: writer}.get)
    builder = _builder(backend)
    tail = 3
    length = BLOCK + tail
    pages = torch.tensor([[2, 0]], dtype=torch.int32)
    assert pool.reserve("prompt", length)
    rng = torch.Generator().manual_seed(578)
    q, k, v = (
        torch.randn(length, h, HEAD_SIZE, generator=rng).bfloat16()
        for h in (backend.num_heads, backend.num_kv_heads, backend.num_kv_heads)
    )
    start = 0
    for end in (BLOCK - 2, length):
        count = end - start
        step = pool.step("prompt", start, end)
        meta = SimpleNamespace(
            turboquant_deferred=(step,),
            attn_state=AscendAttentionState.ChunkedPrefill,
            causal=True,
            num_actual_tokens=count,
            actual_seq_lengths_q=[count],
            seq_lens_list=[end],
            attn_mask=mask,
            block_tables=pages,
            turboquant_block_table_cpu=pages,
            turboquant_num_blocks=NUM_BLOCKS,
            is_prefilling=torch.tensor([True]),
        )
        _prepare(builder, meta, torch.tensor([count]), torch.tensor([end]))
        rows = slice(start, end)
        backend.forward(layer, q[rows], k[rows], v[rows], packed, meta, output=torch.empty_like(q[rows]))
        if not step.final:
            assert step.strip_plan is None and not writer.calls
        else:
            assert step.strip_plan.num_launches == 2
            assert step.strip_plan.runs[-1].pad == TURBOQUANT_STRIP_TOKENS - tail
        pool.commit(step)
        start = end

    assert len(writer.calls) == 2
    keys, values, slots = (torch.cat([args[index] for args, _ in writer.calls]) for index in (0, 1, 5))
    assert slots.dtype == torch.int32
    live = torch.cat((2 * BLOCK + torch.arange(BLOCK), torch.arange(tail)))
    assert torch.equal(slots[:length], live)
    # Native strips repeat the final row only into unused slots of the same private page.
    assert torch.equal(slots[length:], torch.arange(tail, TURBOQUANT_STRIP_TOKENS))
    for submitted, original in ((keys, k), (values, v)):
        assert torch.equal(submitted[:length], original)
        assert torch.equal(submitted[length:], original[-1:].expand_as(submitted[length:]))


@pytest.mark.parametrize("window", [0, 7])
def test_native_e8_finalization_keeps_scatter_slices_aligned(monkeypatch, window):
    backend, _, packed, pool, _ = _setup(monkeypatch, "E8", window)
    prefix = E8_EVICTION_BATCH_ROWS + 1
    length = prefix + window
    assert pool.reserve("other", 1) and pool.reserve("prompt", length)
    step = pool.step("prompt", 0, length)
    step.prepare(torch.tensor([2, 0, 1]), NUM_BLOCKS, BLOCK, window, True)
    key, value = step.consume(LAYER)
    key.fill_(1)
    value.fill_(2)
    rings = tuple(torch.zeros(1, window, 1, HEAD_SIZE, dtype=torch.bfloat16) for _ in range(2)) if window else ()
    backend.adapter.standalone_e8 = True
    backend.adapter._aic_capacity = 8
    scatter = OpRecorder()
    monkeypatch.setattr(e8, "scatter", scatter)

    def encode(rotated, codebook, workspace):
        shape = rotated.shape[:-1]
        return torch.zeros(*shape, e8.E8_LABELS_PER_ROW, dtype=torch.int16), torch.ones(shape)

    monkeypatch.setattr(reference_cache, "encode_e8_rotated_device", encode)
    backend._finalize_deferred(step, key, value, packed + rings, SimpleNamespace(), 0 if window else None)
    assert len(scatter.calls) == 2
    submitted = [args[2] for args, _ in scatter.calls]
    assert all(t.dtype == torch.int64 and t.data_ptr() % 32 == 0 for t in submitted)
    assert torch.cat(submitted).tolist() == [*range(2 * BLOCK, 3 * BLOCK), *range(BLOCK + 1)]
    pool.commit(step)


@pytest.mark.parametrize("codec", ["LM4", "E8"])
def test_deferred_enabled_capture_uses_existing_decode_buffers(monkeypatch, codec):
    """Simulate capture with a different prompt still occupying the BF16 pool."""
    backend, layer, packed, pool, _ = _setup(monkeypatch, codec, 0)
    assert pool.reserve("other", BLOCK)
    pool.storage.fill_(7)
    buffers = make_decode_buffers(1, backend.num_heads, HEAD_SIZE)
    meta = SimpleNamespace(
        attn_state=AscendAttentionState.DecodeOnly,
        turboquant_deferred=None,
        turboquant_num_tokens=1,
        turboquant_decode_plan=turboquant_decode_plan(1, backend.num_kv_heads, 1),
        turboquant_slot_mapping=torch.tensor([2], dtype=torch.int64 if backend._uses_e8 else torch.int32),
        turboquant_context_lens=torch.tensor([3], dtype=torch.int32),
        block_tables=torch.tensor([[0]], dtype=torch.int32),
        model_runner_type="generate",
        uses_pcp_sharded_layout=False,
        **{f"turboquant_{name}": tensor for name, tensor in buffers.items()},
    )
    q, k, v = (torch.zeros(1, h, HEAD_SIZE, dtype=torch.bfloat16) for h in (2, 1, 1))
    output = torch.zeros_like(q)
    write, decode = Mock(), Mock(return_value=output)
    if backend._uses_e8:
        backend._standalone_e8 = True
        backend.adapter.prepare_e8_encoder(CPU)
        monkeypatch.setattr(backend.adapter, "write_e8_slots", write)
        monkeypatch.setattr(e8, "decode", decode)
    else:
        monkeypatch.setattr(backend.adapter, "has_kernel", lambda op: True)
        monkeypatch.setattr(backend.adapter, "reshape_scatter_decode", write)
        monkeypatch.setattr(backend.adapter, "fused_decode", decode)
    monkeypatch.setattr(turboquant_v1, "_stream_is_capturing", lambda: True)
    monkeypatch.setattr(turboquant_ops, "_stream_is_capturing", lambda: True)
    backend.forward(layer, q, k, v, packed, meta, output=output)
    write.assert_called_once()
    decode.assert_called_once()
    if backend._uses_e8:
        slots = write.call_args.args[4]
        key_cache, _, _, lengths, workspace = decode.call_args.args[1:6]
    else:
        slots = write.call_args.kwargs["slot_mapping"]
        args = decode.call_args.kwargs
        key_cache, lengths, workspace = args["key_cache"], args["context_lens"], args["workspace"]
    assert slots.data_ptr() == meta.turboquant_slot_mapping.data_ptr()
    assert key_cache.data_ptr() == packed[0].data_ptr()
    assert lengths.data_ptr() == meta.turboquant_context_lens.data_ptr()
    assert workspace.data_ptr() == buffers["workspace"].data_ptr()
    assert torch.all(pool.storage == 7)


@pytest.mark.parametrize("capture", [False, True])
def test_last_prompt_row_cannot_enter_decode_graph(monkeypatch, capture):
    backend, _, _, pool, _ = _setup(monkeypatch, "LM4", 0)
    assert pool.reserve("prompt", 2)
    first = pool.step("prompt", 0, 1)
    first.consume(LAYER)
    pool.commit(first)
    last = pool.step("prompt", 1, 2)
    meta = SimpleNamespace(
        turboquant_deferred=(last,),
        attn_state=AscendAttentionState.ChunkedPrefill if capture else AscendAttentionState.DecodeOnly,
        block_tables=torch.tensor([[0]], dtype=torch.int32),
        is_prefilling=torch.tensor([True]),
    )
    monkeypatch.setattr(turboquant_metadata, "_stream_is_capturing", lambda: capture)
    with pytest.raises(RuntimeError, match="eager prefill"):
        _prepare(_builder(backend), meta, torch.tensor([1]), torch.tensor([2]))
    assert last.slots is None and not last.consumed
