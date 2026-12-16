# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resolve experimental SWA policy and build masks for explicit restricted visibility."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from vllm_ascend.attention.turboquant_layout import TURBOQUANT_E8_QUANT_MODE, turboquant_enabled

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
    swa_window: int = 128
    mode: str = "auto"
    _gqa: bool = field(default_factory=turboquant_enabled, repr=False)

    @property
    def precision(self) -> bool:
        return self.enabled and (self.mode == "precision" or (self.mode == "auto" and self._gqa))

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise TypeError("swa_sink_prefill.enabled must be a boolean")
        if self.mode not in ("auto", "precision", "visibility"):
            raise ValueError("swa_sink_prefill.mode must be auto, precision or visibility")
        for name, minimum in (("sink_tokens", 0), ("swa_window", 1)):
            value = getattr(self, name)
            if type(value) is not int or not minimum <= value <= SWA_SINK_MAX_POSITION:
                raise ValueError(f"swa_sink_prefill.{name} must be an integer in [{minimum}, {SWA_SINK_MAX_POSITION}]")

    @classmethod
    def from_vllm_config(cls, config: Any) -> SwaSinkPrefillConfig:
        # The base attention backend and runner share the GQA engine snapshot.
        prefill = getattr(getattr(config, "_ascend_turboquant_plan", None), "prefill", None)
        if isinstance(prefill, cls):
            return prefill
        additional = getattr(config, "additional_config", None)
        if additional is None:
            return cls(_gqa=turboquant_enabled(config))
        if not isinstance(additional, dict):
            raise TypeError("additional_config must be a dictionary")
        raw = additional.get(SWA_SINK_PREFILL_CONFIG_KEY, {})
        if not isinstance(raw, dict):
            raise TypeError("additional_config.swa_sink_prefill must be a dictionary")
        unknown = raw.keys() - {"enabled", "sink_tokens", "swa_window", "mode"}
        if unknown:
            raise ValueError(f"Unknown swa_sink_prefill parameters: {sorted(unknown)}")
        result = cls(**raw, _gqa=turboquant_enabled(config))
        # Keep the original default for floating and explicitly masked prefill.
        if "swa_window" not in raw and not result.precision:
            result = cls(**raw, swa_window=256, _gqa=result._gqa)
        if result.enabled:
            if additional.get("turboquant_hybrid", False) or additional.get("turboquant_legacy_sink_tail", False):
                raise ValueError(
                    "swa_sink_prefill cannot be combined with turboquant_hybrid or turboquant_legacy_sink_tail"
                )
            parallel = config.parallel_config
            if any(
                getattr(parallel, name, 1) != 1
                for name in ("prefill_context_parallel_size", "decode_context_parallel_size")
            ):
                raise ValueError("swa_sink_prefill requires an unsharded context")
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
    log_context_length: int = 0

    def log_execution(self, block_size: int | None = None) -> None:
        if self.log_context_length:
            self.buffers.log_execution(self.log_context_length, block_size)


class SwaSinkPrefillBuffers:
    """One fixed, 32-byte row-aligned mask workspace shared across layers.

    Only scheduler metadata is traversed on the host. Mask arithmetic is vectorized
    into persistent storage on the attention stream, before the FIA consumer.
    No device scalar reads or mask allocations occur during a forward.
    """

    def __init__(
        self,
        config: SwaSinkPrefillConfig,
        max_model_len: int,
        device: torch.device,
        *,
        backend: str = "BF16",
        block_size: int | None = None,
    ):
        if not 0 < max_model_len <= SWA_SINK_MAX_POSITION:
            raise ValueError("swa_sink_prefill requires a positive INT32 max_model_len")
        self.config = config
        self.backend = backend
        self.block_size = block_size
        self._logged_causal_equivalent = False
        self._logged_window_exclusion = False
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

    @classmethod
    def for_attention(cls, vllm_config: Any, kv_cache_spec: Any, device: torch.device) -> SwaSinkPrefillBuffers | None:
        """Allocate and describe the workspace for a full-attention builder."""
        config = SwaSinkPrefillConfig.from_vllm_config(vllm_config)
        if config.precision or getattr(kv_cache_spec, "precision_window", 0):
            return None
        quant_mode = getattr(kv_cache_spec, "quant_mode", None)
        floating_backend = "FP16" if getattr(kv_cache_spec, "dtype", None) == torch.float16 else "BF16"
        backend = {0: "INT4", 1: "LM4", TURBOQUANT_E8_QUANT_MODE: "E8"}.get(quant_mode, floating_backend)
        block_size = kv_cache_spec.block_size
        if not config.enabled:
            explicit = SWA_SINK_PREFILL_CONFIG_KEY in (getattr(vllm_config, "additional_config", None) or {})
            from vllm.logger import logger

            logger.info_once(
                "SWA+sink prefill builder: enabled=false backend=%s sink_tokens=%d swa_window=%d "
                "block_size=%d mask_workspace_bytes=0 reason=%s",
                backend,
                config.sink_tokens,
                config.swa_window,
                block_size,
                "enabled=false" if explicit else "swa_sink_prefill absent (default off)",
            )
            return None

        buffers = cls(config, vllm_config.model_config.max_model_len, device, backend=backend, block_size=block_size)
        mask_bytes = sum(
            tensor.nbytes for tensor in (buffers.mask_storage, buffers.history_storage, buffers.before_window_storage)
        )
        position_bytes = sum(
            tensor.nbytes
            for tensor in (buffers.key_positions, buffers.query_offsets, buffers.query_positions, buffers.window_starts)
        )
        from vllm.logger import logger

        logger.info_once(
            "SWA+sink prefill builder: enabled=true backend=%s sink_tokens=%d swa_window=%d block_size=%d "
            "mask_workspace_bytes=%d position_workspace_bytes=%d max_model_len=%d",
            backend,
            config.sink_tokens,
            config.swa_window,
            block_size,
            mask_bytes,
            position_bytes,
            buffers.max_model_len,
        )
        return buffers

    def log_execution(self, max_prefill_context: int, block_size: int | None) -> None:
        if self._logged_causal_equivalent and self._logged_window_exclusion:
            return
        # A contiguous causal prefix first loses a key at context S+W+1.
        threshold = self.config.sink_tokens + self.config.swa_window
        causal_equivalent = max_prefill_context <= threshold
        if causal_equivalent:
            if self._logged_causal_equivalent:
                return
            self._logged_causal_equivalent = True
            visibility = "causal-equivalent (max_prefill_context <= sink_tokens+swa_window)"
        else:
            if self._logged_window_exclusion:
                return
            self._logged_window_exclusion = True
            visibility = "window excludes older keys"
        from vllm.logger import logger

        logger.info_once(
            "SWA+sink prefill mask dispatched: backend=%s sink_tokens=%d swa_window=%d block_size=%s "
            "max_prefill_context=%d visibility=%s",
            self.backend,
            self.config.sink_tokens,
            self.config.swa_window,
            self.block_size if block_size is None else block_size,
            max_prefill_context,
            visibility,
        )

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
        is_dummy: bool = False,
    ) -> SwaSinkPrefillPlan:
        if not causal:
            raise ValueError("swa_sink_prefill requires causal decoder attention")
        requests = []
        start = 0
        max_prefill_context = 0
        for index, (end, context) in enumerate(zip(cumulative_queries, contexts)):
            # Ignore the runner's synthetic padding request.
            end = min(end, num_actual_tokens)
            if end > start:
                if not end - start <= context <= self.max_model_len:
                    raise ValueError("swa_sink_prefill query/context lengths exceed the initialized bounds")
                apply_window = is_prefilling[index] if is_prefilling is not None else index >= num_decodes
                requests.append(SwaSinkPrefillRequest(start, end, context, apply_window))
                if apply_window and not is_dummy:
                    max_prefill_context = max(max_prefill_context, context)
            start = end
        if start != num_actual_tokens:
            raise ValueError("swa_sink_prefill metadata does not cover all live queries")
        return SwaSinkPrefillPlan(self, tuple(requests), max_prefill_context)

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
