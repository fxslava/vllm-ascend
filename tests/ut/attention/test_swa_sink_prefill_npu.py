# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hardware acceptance gate for mask arithmetic and tiled FIA prefill.

BF16 must match the dense FP64 oracle at 0 ULP. Quantized caches use their
decoded K/V oracle with BF16 attention tolerance (rtol=atol=0.02).
"""

import pytest
import torch
import torch_npu

from tests.ut.attention.test_swa_sink_prefill import _attention, _visible_positions
from vllm_ascend.attention.swa_sink_prefill import SwaSinkPrefillBuffers, SwaSinkPrefillConfig, prefill_tiles
from vllm_ascend.attention.turboquant_codec import TurboQuantEmulator
from vllm_ascend.attention.turboquant_reference_cache import decode_e8_labels


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an Ascend NPU")
@pytest.mark.parametrize("mode", ["off", "only", "LM4", "E8"])
@pytest.mark.parametrize("context,queries", [(7, 7), (129, 129), (513, 513), (513, 129), (513, 1)])
def test_swa_sink_prefill_fia_accuracy(monkeypatch, mode, context, queries):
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
        # Check the NPU out= mask operations themselves at exact precision.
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
