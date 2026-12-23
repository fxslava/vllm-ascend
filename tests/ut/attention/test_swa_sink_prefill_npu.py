"""Hardware acceptance gate for mask arithmetic and tiled FIA prefill.

BF16 must match the dense FP64 oracle at 0 ULP. Quantized caches use their
decoded K/V oracle with BF16 attention tolerance (rtol=atol=0.02).
"""

from types import SimpleNamespace

import pytest
import torch
import torch_npu

from tests.helpers.turboquant_attention import (
    _attention,
    _oracle,
    _recover_history,
    _visible_positions,
    check_precision_serving,
    make_turboquant_backend,
    make_turboquant_cache,
    make_turboquant_metadata_builder,
)
from vllm_ascend.attention.attention_mask import AttentionMaskBuilder
from vllm_ascend.attention.swa_sink_prefill import SwaSinkPrefillBuffers, SwaSinkPrefillConfig, prefill_tiles
from vllm_ascend.quantization.methods.kv_cache.turboquant.codec import TurboQuantEmulator
from vllm_ascend.quantization.methods.kv_cache.turboquant.reference_cache import decode_e8_labels


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an Ascend NPU")
@pytest.mark.parametrize("mode", ["off", "only", "LM4", "E8"])
@pytest.mark.parametrize("context,queries", [(7, 7), (129, 129), (513, 513), (513, 129), (513, 1)])
def test_swa_sink_prefill_fia_accuracy(monkeypatch, mode, context, queries):
    monkeypatch.delenv("ENABLE_TURBOQUANT", raising=False)
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", "LM4" if mode == "LM4" else "0")
    monkeypatch.delenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", raising=False)
    generator = torch.Generator().manual_seed(context + queries)
    heads, kv_heads, width = 4, 2, 256
    query = torch.randn(queries, heads, width, generator=generator).to(torch.bfloat16)
    key, value = (torch.randn(context, kv_heads, width, generator=generator).to(torch.bfloat16) for _ in range(2))
    if mode == "LM4":
        emulator = TurboQuantEmulator(width, torch.device("cpu"))
        key, value = (emulator.decode(*emulator.encode(plane)).to(torch.bfloat16) for plane in (key, value))
    elif mode == "E8":
        key, value = (
            decode_e8_labels(
                torch.randint(0, 65536, (context, kv_heads, 32), generator=generator).to(torch.uint16),
                torch.linspace(0.25, 1.25, context * kv_heads).view(context, kv_heads),
            )
            for _ in range(2)
        )
    visible = torch.zeros(queries, context, dtype=torch.bool)
    for row, position in enumerate(range(context - queries, context)):
        positions = list(range(position + 1)) if mode == "off" else _visible_positions(position, 3, 33)
        visible[row, positions] = True
    expected = _attention(query, key, value, ~visible, width**-0.5)
    query, key, value = (plane.npu() for plane in (query, key, value))
    buffers = SwaSinkPrefillBuffers(SwaSinkPrefillConfig(True, 3, 33), context, query.device)
    plan = buffers.build([queries], [context], int(queries == 1), queries, True, is_prefilling=[mode != "off"])
    output = torch.empty_like(query)
    for rows, mask in prefill_tiles(plan, plan.requests[0]):
        assert torch.equal((~mask[..., :context]).cpu().view(rows.stop - rows.start, context), visible[rows])
        context_out, _ = torch_npu.npu_fused_infer_attention_score(
            query=query[rows],
            key=key,
            value=value,
            input_layout="TND",
            actual_seq_lengths=[rows.stop - rows.start],
            actual_seq_lengths_kv=[context],
            num_heads=heads,
            num_key_value_heads=kv_heads,
            scale=width**-0.5,
            atten_mask=mask,
            sparse_mode=0,
        )
        output[rows].copy_(context_out)
    tolerance = 0.02 if mode in ("LM4", "E8") else 0
    torch.testing.assert_close(output.cpu(), expected, rtol=tolerance, atol=tolerance)


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an Ascend NPU")
@pytest.mark.parametrize("codec", [1, 2])
def test_precision_window_fia_on_device(monkeypatch, codec):
    """Use real FIA and device cache operations, with only the engine configuration stubbed."""
    monkeypatch.delenv("ENABLE_TURBOQUANT", raising=False)
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", str(codec))
    monkeypatch.delenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", raising=False)
    monkeypatch.setenv("TURBOQUANT_KERNEL_STAGES", "scatter,decode" if codec == 2 else "none")
    window, length, heads, kv_heads, width = 128, 135, 4, 1, 256
    generator = torch.Generator().manual_seed(7)
    query, key, value = (
        torch.randn(length, h, width, generator=generator).bfloat16() for h in (heads, kv_heads, kv_heads)
    )
    device = torch.device("npu")
    backend = make_turboquant_backend(heads, kv_heads, width)
    builder = make_turboquant_metadata_builder(backend, device, max_reqs=1, max_len=length, precision_window=window)
    if codec == 2:
        assert builder._standalone_e8 and backend.adapter.standalone_e8
    cache = make_turboquant_cache(backend, 3, 1, device)[:-2] + tuple(
        torch.empty((1, window, kv_heads, width), device=device, dtype=query.dtype) for _ in range(2)
    )
    pages = torch.tensor([[2, 1]], dtype=torch.int32)
    table = pages.to(device)
    common = SimpleNamespace(
        num_reqs=1,
        turboquant_block_table_cpu=pages,
        turboquant_bf16_slots_cpu=torch.tensor([0]),
        turboquant_num_blocks=3,
    )
    output = torch.empty_like(query, device=device)
    layer = SimpleNamespace()
    start = 0
    for end in (127, 134, 135):
        count = end - start
        common.num_actual_tokens = count
        fields = builder._build_backend_metadata(
            common,
            block_table=table,
            query_lens=torch.tensor([count]),
            seq_lens=torch.tensor([end]),
            num_decodes=int(count == 1),
            num_prefills=int(count > 1),
        )
        meta = SimpleNamespace(
            num_actual_tokens=count,
            causal=True,
            attn_mask=AttentionMaskBuilder(device).get_splitfuse_attn_mask(),
            **fields,
        )
        inputs = (plane[start:end].to(device) for plane in (query, key, value))
        backend.forward(layer, *inputs, cache, meta, output=output[start:end])
        start = end
    cold = _recover_history(backend, cache, pages[0, :1], length - window, device)
    expected = _oracle(query, key, value, tuple(plane.cpu() for plane in cold), window, (127, 134, 135))
    torch.testing.assert_close(output.cpu().float(), expected, rtol=0.02, atol=0.02)


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an Ascend NPU")
@pytest.mark.parametrize("prefix,count", [(131, 768), (4095, 1024), (61440, 4096)])
def test_wide_continuation_right_alignment(monkeypatch, prefix, count):
    """Verify first, interior and last causal horizons on device, including a 64k context."""
    monkeypatch.setenv("TURBOQUANT_KERNEL_STAGES", "none")
    backend = make_turboquant_backend(4, 2, 256)
    generator = torch.Generator().manual_seed(prefix)
    query = torch.randn(count, 4, 256, generator=generator).bfloat16()
    key, value = (torch.randn(prefix + count, 2, 256, generator=generator).bfloat16() for _ in range(2))
    # Each sampled query should choose its own key even though the next (masked)
    # key has a larger score. Opposite signs expose even a one-row offset.
    rows = [0, 127, 128, count // 2, count - 1]
    for axis, i in enumerate(rows):
        query[i].zero_()
        query[i, :, axis] = 16
        key[prefix + i, :, axis] = 32
        value[prefix + i, :, 0] = (-1) ** i
        if i + 1 < count:
            key[prefix + i + 1, :, axis] = 64
            value[prefix + i + 1, :, 0] = (-1) ** (i + 1)
    device = torch.device("npu")
    output = torch.empty_like(query, device=device)
    mask = AttentionMaskBuilder(device).get_splitfuse_attn_mask()
    backend._prefill_rows(query.to(device), key.to(device), value.to(device), output, attn_mask=mask)
    actual = output.cpu()[rows]
    # Truncate each oracle independently of FIA's sparse mask convention.
    expected = torch.cat(
        [
            _attention(
                query[i : i + 1, :, axis : axis + 1],
                key[: prefix + i + 1, :, axis : axis + 1],
                value[: prefix + i + 1, :, :1],
                None,
                backend.scale,
            )
            for axis, i in enumerate(rows)
        ]
    )
    torch.testing.assert_close(actual[..., :1].float(), expected.float(), rtol=0.02, atol=0.02)


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an Ascend NPU")
@pytest.mark.parametrize(
    "histories,splits,block,window",
    [([0, 1, 65, 129], 1, 128, 3), ([0, 63, 128, 257], 3, 128, 3), ([63, 65, 1024, 1025], 3, 1024, 73)],
)
def test_native_precision_e8(monkeypatch, histories, splits, block, window):
    monkeypatch.delenv("ENABLE_TURBOQUANT", raising=False)
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", "2")
    monkeypatch.delenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", raising=False)
    monkeypatch.setenv("TURBOQUANT_KERNEL_STAGES", "scatter,decode")
    check_precision_serving(monkeypatch, torch.device("npu"), histories, splits, block, window)
