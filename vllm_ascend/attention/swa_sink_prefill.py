# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resolve experimental SWA policy."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from vllm_ascend.attention.turboquant_layout import turboquant_enabled

SWA_SINK_PREFILL_CONFIG_KEY = "swa_sink_prefill"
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
            if getattr(config, "use_v2_model_runner", False):
                raise ValueError("swa_sink_prefill requires the v1 model runner")
            if getattr(config, "speculative_config", None) is not None:
                raise ValueError("swa_sink_prefill does not support speculative decoding or MTP")
        return result
