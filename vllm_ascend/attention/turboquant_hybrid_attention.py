# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Softmax statistics shared by the hybrid TurboQuant attention partitions."""

from __future__ import annotations

import torch

TURBOQUANT_PARTIAL_SUM_LANE = 8


def empty_attention(query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.zeros_like(query, dtype=torch.float32), torch.full_like(query[..., 0], -torch.inf, dtype=torch.float32)


def merge_attention(
    first: tuple[torch.Tensor, torch.Tensor], second: tuple[torch.Tensor, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge normalized outputs in the original value basis using their FP32 log denominators."""
    first_out, first_lse = first
    second_out, second_lse = second
    first_lse, second_lse = first_lse.float(), second_lse.float()
    lse = torch.logaddexp(first_lse, second_lse)
    maximum = torch.maximum(first_lse, second_lse)
    # Weights are relative to the maximum so adding log(2) to a large
    # FP32 LSE cannot round away the denominator for equally weighted inputs.
    offset = torch.where(maximum == -torch.inf, 0.0, maximum)
    first_weight = (first_lse - offset).exp().unsqueeze(-1)
    second_weight = (second_lse - offset).exp().unsqueeze(-1)
    denominator = (first_weight + second_weight).clamp_min(1.0)
    out = (first_out.float() * first_weight + second_out.float() * second_weight) / denominator
    return out, lse


def split_k_lse(workspace: torch.Tensor, tokens: int, heads: int, splits: int, head_size: int) -> torch.Tensor:
    """Read LM4's per-split maxima and sums after the native decode launch."""
    records = workspace.view(tokens, heads, splits, -1)
    maximum = records[..., head_size]
    sums = records[..., head_size + TURBOQUANT_PARTIAL_SUM_LANE]
    split_lse = torch.where(sums > 0, maximum + sums.log(), -torch.inf)
    return torch.logsumexp(split_lse, dim=-1)


def dense_attention_with_lse(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attend to unmasked history in FP32, with shared K/V heads kept grouped."""
    if key.shape[0] == 0:
        return empty_attention(query)
    tokens, heads, head_size = query.shape
    kv_heads = key.shape[1]
    grouped_query = query.float().transpose(0, 1).reshape(kv_heads, heads // kv_heads * tokens, head_size)
    scores = torch.bmm(grouped_query, key.float().permute(1, 2, 0)) * scale
    lse = scores.logsumexp(dim=-1).view(heads, tokens).transpose(0, 1)
    context = torch.bmm(scores.softmax(dim=-1), value.float().transpose(0, 1))
    return context.reshape(heads, tokens, head_size).transpose(0, 1), lse
