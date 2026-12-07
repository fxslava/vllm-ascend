# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Codec-independent causal sink + sliding-window prefill metadata.

Window length includes the current token. This changes prefill visibility,
not the cache representation or single-token decode policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

SWA_SINK_PREFILL_CONFIG_KEY = "swa_sink_prefill"
SWA_SINK_PREFILL_TILE_ROWS = 128
# FIA ignores this argument for dense K/V; retain the backend's ABI default.
SWA_SINK_PREFILL_DENSE_BLOCK_SIZE = 128
SWA_SINK_MASK_ALIGNMENT = 32
SWA_SINK_MAX_POSITION = (1 << 31) - 1


@dataclass(frozen=True)
class SwaSinkPrefillConfig:
    enabled: bool = False
    sink_tokens: int = 128
    swa_window: int = 256

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise TypeError("swa_sink_prefill.enabled must be a boolean")
        for name, minimum in (("sink_tokens", 0), ("swa_window", 1)):
            value = getattr(self, name)
            if type(value) is not int or not minimum <= value <= SWA_SINK_MAX_POSITION:
                raise ValueError(f"swa_sink_prefill.{name} must be an integer in [{minimum}, {SWA_SINK_MAX_POSITION}]")

    @classmethod
    def from_vllm_config(cls, config: Any) -> SwaSinkPrefillConfig:
        additional = getattr(config, "additional_config", None)
        if additional is None:
            return cls()
        if not isinstance(additional, dict):
            raise TypeError("additional_config must be a dictionary")
        raw = additional.get(SWA_SINK_PREFILL_CONFIG_KEY, {})
        if not isinstance(raw, dict):
            raise TypeError("additional_config.swa_sink_prefill must be a dictionary")
        unknown = raw.keys() - {"enabled", "sink_tokens", "swa_window"}
        if unknown:
            raise ValueError(f"Unknown swa_sink_prefill parameters: {sorted(unknown)}")
        result = cls(**raw)
        if result.enabled:
            if additional.get("turboquant_hybrid", False):
                raise ValueError(
                    "swa_sink_prefill cannot be combined with the legacy turboquant_hybrid sink/tail cache"
                )
            parallel = config.parallel_config
            if any(
                getattr(parallel, name, 1) != 1
                for name in ("prefill_context_parallel_size", "decode_context_parallel_size")
            ):
                raise ValueError("swa_sink_prefill requires an unsharded context")
            if getattr(config, "use_v2_model_runner", False):
                raise ValueError("swa_sink_prefill requires the v1 model runner")
            if getattr(config, "speculative_config", None) is not None:
                raise ValueError("swa_sink_prefill does not support speculative decoding or MTP")
        return result


@dataclass(frozen=True)
class SwaSinkPrefillRequest:
    query_start: int
    query_end: int
    context_length: int
    apply_window: bool


@dataclass(frozen=True)
class SwaSinkPrefillPlan:
    buffers: SwaSinkPrefillBuffers
    requests: tuple[SwaSinkPrefillRequest, ...]


class SwaSinkPrefillBuffers:
    """One fixed, 32-byte row-aligned mask workspace shared across layers.

    Only scheduler metadata is traversed on the host. Mask arithmetic is vectorized
    into persistent storage on the attention stream, before the FIA consumer.
    No device scalar reads or mask allocations occur during a forward.
    """

    def __init__(self, config: SwaSinkPrefillConfig, max_model_len: int, device: torch.device):
        if not 0 < max_model_len <= SWA_SINK_MAX_POSITION:
            raise ValueError("swa_sink_prefill requires a positive INT32 max_model_len")
        self.config = config
        self.max_model_len = max_model_len
        self.max_keys = self.aligned_keys(max_model_len)
        self.key_positions = torch.arange(self.max_keys, dtype=torch.int32, device=device)
        self.query_offsets = torch.arange(SWA_SINK_PREFILL_TILE_ROWS, dtype=torch.int32, device=device)
        self.query_positions = torch.empty_like(self.query_offsets)
        self.window_starts = torch.empty_like(self.query_offsets)
        capacity = SWA_SINK_PREFILL_TILE_ROWS * self.max_keys
        self.mask_storage = torch.empty(capacity, dtype=torch.bool, device=device)
        self.history_storage = torch.empty_like(self.mask_storage)
        self.before_window_storage = torch.empty_like(self.mask_storage)

    @staticmethod
    def aligned_keys(length: int) -> int:
        return (length + SWA_SINK_MASK_ALIGNMENT - 1) // SWA_SINK_MASK_ALIGNMENT * SWA_SINK_MASK_ALIGNMENT

    def build(
        self,
        cumulative_queries: list[int],
        contexts: list[int],
        num_decodes: int,
        num_actual_tokens: int,
        causal: bool,
        *,
        is_prefilling: list[bool] | None = None,
    ) -> SwaSinkPrefillPlan:
        if not causal:
            raise ValueError("swa_sink_prefill requires causal decoder attention")
        requests = []
        start = 0
        for index, (end, context) in enumerate(zip(cumulative_queries, contexts)):
            # Ignore the runner's synthetic padding request.
            end = min(end, num_actual_tokens)
            if end > start:
                if not end - start <= context <= self.max_model_len:
                    raise ValueError("swa_sink_prefill query/context lengths exceed the initialized bounds")
                apply_window = is_prefilling[index] if is_prefilling is not None else index >= num_decodes
                requests.append(SwaSinkPrefillRequest(start, end, context, apply_window))
            start = end
        if start != num_actual_tokens:
            raise ValueError("swa_sink_prefill metadata does not cover all live queries")
        return SwaSinkPrefillPlan(self, tuple(requests))

    def mask(self, first_position: int, rows: int, context_length: int, apply_window: bool = True) -> torch.Tensor:
        if not (
            0 < rows <= SWA_SINK_PREFILL_TILE_ROWS
            and first_position >= 0
            and first_position + rows <= context_length <= self.max_model_len
        ):
            raise ValueError("swa_sink_prefill mask tile exceeds the initialized bounds")
        width = self.aligned_keys(context_length)
        shape = (rows, width)
        count = rows * width
        mask = self.mask_storage[:count].view(shape)
        keys = self.key_positions[:width].view(1, width)
        positions = self.query_positions[:rows]
        torch.add(self.query_offsets[:rows], first_position, out=positions)
        torch.gt(keys, positions.view(rows, 1), out=mask)
        if apply_window:
            history = self.history_storage[:count].view(shape)
            before_window = self.before_window_storage[:count].view(shape)
            torch.sub(positions, self.config.swa_window - 1, out=self.window_starts[:rows])
            torch.ge(keys.expand(rows, width), self.config.sink_tokens, out=history)
            torch.lt(keys, self.window_starts[:rows].view(rows, 1), out=before_window)
            history.logical_and_(before_window)
            mask.logical_or_(history)
        return mask.view(1, 1, rows, width)


def prefill_tiles(plan: SwaSinkPrefillPlan, request: SwaSinkPrefillRequest):
    """Yield metadata slices and disallow masks, including unaligned last tiles."""
    prefix = request.context_length - (request.query_end - request.query_start)
    for start in range(request.query_start, request.query_end, SWA_SINK_PREFILL_TILE_ROWS):
        end = min(start + SWA_SINK_PREFILL_TILE_ROWS, request.query_end)
        mask = plan.buffers.mask(
            prefix + start - request.query_start, end - start, request.context_length, request.apply_window
        )
        yield slice(start, end), mask
