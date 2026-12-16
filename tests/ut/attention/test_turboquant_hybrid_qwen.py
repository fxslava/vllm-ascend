# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the production Qwen3.5 wrapper around the hybrid softmax merge."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tests.attention.turboquant_digital_twin import (
    make_digital_twin_backend,
    make_digital_twin_cache,
    make_digital_twin_metadata_builder,
    run_attention_step,
    turboquant_digital_twin,
)
from vllm_ascend.attention.turboquant_hybrid_attention import dense_attention_with_lse, merge_attention


def _qwen_forward():
    """Load the real method without importing distributed NPU initialization."""
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/patch/worker/patch_qwen3_5.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AscendQwen3NextAttention")
    forward = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "forward")
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), forward],
        type_ignores=[],
    )
    namespace = {"torch": torch, "_uses_multimodal_rope": lambda _: False}
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace["forward"]


@pytest.mark.parametrize("history_tokens", [0, 128, 256])
@pytest.mark.parametrize("use_output_buffer", [False, True])
def test_qwen_applies_sigmoid_once_after_partition_merge(history_tokens, use_output_buffer):
    generator = torch.Generator().manual_seed(385 + history_tokens)
    queries, heads, kv_heads, width = 3, 4, 2, 32
    query = torch.randn(queries, heads, width, generator=generator).to(torch.bfloat16)
    key = torch.randn(history_tokens + 257, kv_heads, width, generator=generator).to(torch.bfloat16)
    value = torch.randn(key.shape, generator=generator).to(torch.bfloat16)
    gate = torch.linspace(-8, 8, query.numel()).reshape_as(query)
    projected = torch.cat(
        (
            torch.cat((query.float(), gate), dim=-1).flatten(1),
            torch.zeros(queries, kv_heads * width),
            torch.zeros(queries, kv_heads * width),
        ),
        dim=-1,
    )
    observed = []

    def attention(q, _k, _v):
        q = q.view(queries, heads, width)
        history = dense_attention_with_lse(q, key[:history_tokens], value[:history_tokens], width**-0.5)
        retained = dense_attention_with_lse(q, key[history_tokens:], value[history_tokens:], width**-0.5)
        merged, _ = merge_attention(history, retained)
        observed.append(merged.clone())
        return merged.flatten(1)

    layer = SimpleNamespace(
        num_heads=heads,
        num_kv_heads=kv_heads,
        head_dim=width,
        q_size=heads * width,
        kv_size=kv_heads * width,
        attn_output_gate=True,
        qkv_proj=lambda _: (projected, None),
        q_norm=lambda tensor: tensor,
        k_norm=lambda tensor: tensor,
        rotary_emb=lambda _positions, q, k: (q, k),
        attn=attention,
        o_proj=lambda tensor: (tensor, None),
    )
    full_output, _ = dense_attention_with_lse(query, key, value, width**-0.5)
    expected = (full_output * gate.sigmoid()).flatten(1)
    output_buffer = torch.empty_like(expected) if use_output_buffer else None
    actual = _qwen_forward()(layer, torch.arange(queries), torch.empty(queries, 1), output=output_buffer)
    assert len(observed) == 1
    torch.testing.assert_close(observed[0], full_output, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    if output_buffer is not None:
        torch.testing.assert_close(output_buffer, expected, atol=2e-6, rtol=2e-5)


def test_qwen_forward_runs_real_metadata_demotion_and_backend_before_gate(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "1")
    heads, kv_heads, width, length = 8, 4, 256, 385
    generator = torch.Generator().manual_seed(length)
    query, key, value = (
        torch.randn(length, count, width, generator=generator).to(torch.bfloat16)
        for count in (heads, kv_heads, kv_heads)
    )
    pages = torch.tensor([[4, 2, 3, 1]], dtype=torch.int32)
    request_slots = torch.tensor([0], dtype=torch.int32)
    gate = torch.linspace(-8, 8, heads * width).reshape(1, heads, width)
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with turboquant_digital_twin() as launches:
            backend = make_digital_twin_backend(heads, kv_heads, width)
            builder = make_digital_twin_metadata_builder(backend, torch.device("cpu"), max_reqs=1, max_len=length)
            cache = make_digital_twin_cache(backend, 5, 1, torch.device("cpu"))
            run_attention_step(
                backend, builder, cache, query[:-1], key[:-1], value[:-1], pages, request_slots, [384], [384]
            )
            projected = torch.cat(
                (
                    torch.cat((query[-1:].float(), gate), dim=-1).flatten(1),
                    key[-1:].float().flatten(1),
                    value[-1:].float().flatten(1),
                ),
                dim=-1,
            )
            observed = []

            def attention(q, k, v):
                context, metadata = run_attention_step(
                    backend,
                    builder,
                    cache,
                    q.view(1, heads, width).to(torch.bfloat16),
                    k.view(1, kv_heads, width).to(torch.bfloat16),
                    v.view(1, kv_heads, width).to(torch.bfloat16),
                    pages,
                    request_slots,
                    [length],
                    [1],
                )
                assert metadata.tq_history_lens.tolist() == [128]
                assert metadata.bf16_window_lens.tolist() == [257]
                observed.append(context.float())
                return context.float().flatten(1)

            layer = SimpleNamespace(
                num_heads=heads,
                num_kv_heads=kv_heads,
                head_dim=width,
                q_size=heads * width,
                kv_size=kv_heads * width,
                attn_output_gate=True,
                qkv_proj=lambda _: (projected, None),
                q_norm=lambda tensor: tensor,
                k_norm=lambda tensor: tensor,
                rotary_emb=lambda _positions, q, k: (q, k),
                attn=attention,
                o_proj=lambda tensor: (tensor, None),
            )
            result = _qwen_forward()(layer, torch.tensor([384]), torch.empty(1, 1))
            assert launches["npu_turboquant_reshape_scatter_aiv"] == 1
            assert launches["npu_turboquant_fused_decode"] == 1
            assert len(observed) == 1
            torch.testing.assert_close(result, (observed[0] * gate.sigmoid()).flatten(1), rtol=0, atol=0)
            reference, _ = dense_attention_with_lse(query[-1:], key, value, width**-0.5)
            error = (observed[0] - reference).square().mean().sqrt()
            assert error < 0.02
    finally:
        torch.set_num_threads(old_threads)
