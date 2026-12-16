# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration and launch geometry for TurboQuant attention."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Final

import torch

from vllm_ascend.attention.swa_sink_prefill import SwaSinkPrefillConfig
from vllm_ascend.attention.turboquant_layout import TURBOQUANT_E8_QUANT_MODE as TURBOQUANT_E8_QUANT_MODE
from vllm_ascend.turboquant.config import LaunchConfig, resolve_launch, turboquant_quant_mode

TURBOQUANT_PI_SEED: Final[int] = 0x5F3759DF

_LCG_MULTIPLIER: Final[int] = 1664525

_LCG_INCREMENT: Final[int] = 1013904223

_LCG_MODULUS_MASK: Final[int] = 0xFFFFFFFF

_LCG_SIGN_BIT: Final[int] = 16

TURBOQUANT_NIBBLE_MIN: Final[int] = -8

TURBOQUANT_NIBBLE_MAX: Final[int] = 7

TURBOQUANT_NIBBLE_MASK: Final[int] = 0xF

TURBOQUANT_NIBBLE_LEVELS: Final[int] = 16

TURBOQUANT_STRIP_TOKENS: Final[int] = 16

TURBOQUANT_NZ_TILE_ROWS: Final[int] = 64

# Must match the C++ decode schema default. Explicit overrides must be passed
# to both the descriptor builder and launch; a descriptor alone cannot change it.
TURBOQUANT_FUSED_CONTEXT_LIMIT: Final[int] = 4096

TURBOQUANT_NZ_OPERAND_C0: Final[int] = 32

TURBOQUANT_NZ_FP32_PER_BLOCK: Final[int] = 8

TURBOQUANT_HEADROOM_BITS: Final[int] = 2

TURBOQUANT_LM_CENTROIDS: Final[tuple[float, ...]] = (
    -2.75,
    -2.0,
    -1.625,
    -1.25,
    -0.9375,
    -0.6875,
    -0.375,
    -0.125,
    +0.125,
    +0.375,
    +0.6875,
    +0.9375,
    +1.25,
    +1.625,
    +2.0,
    +2.75,
)

TURBOQUANT_LM_THRESHOLDS: Final[tuple[float, ...]] = (
    -2.375,
    -1.8125,
    -1.4375,
    -1.09375,
    -0.8125,
    -0.53125,
    -0.25,
    0.0,
    +0.25,
    +0.53125,
    +0.8125,
    +1.09375,
    +1.4375,
    +1.8125,
    +2.375,
)

TURBOQUANT_LM_EPS: Final[float] = 1e-20

TURBOQUANT_LM_REDUCTION_LANES: Final[int] = 64

LM4_DECODE_UNPACK: Final[int] = 3

_FP32_MANTISSA_BITS: Final[int] = 23

_FP32_EXPONENT_MASK: Final[int] = 0xFF

_FP32_EXPONENT_BIAS: Final[int] = 127

_FP32_MAX_BIASED_EXPONENT: Final[int] = 254

TURBOQUANT_STAGES_ENV: Final[str] = "TURBOQUANT_KERNEL_STAGES"

TURBOQUANT_NAMESPACE_ENV: Final[str] = "TURBOQUANT_OPS_NAMESPACE"

TURBOQUANT_DEFAULT_NAMESPACE: Final[str] = "turboquant_ops"

TURBOQUANT_HYBRID_CONFIG_KEY: Final[str] = "turboquant_hybrid"


def turboquant_hybrid_enabled(vllm_config: Any) -> bool:
    """Whether the worker needs request-private exact KV storage."""
    policy = getattr(getattr(vllm_config, "_ascend_turboquant_plan", None), "gqa", None)
    if isinstance(getattr(policy, "uses_exact_cache", None), bool):
        return policy.uses_exact_cache
    additional_config = getattr(vllm_config, "additional_config", None)
    if additional_config is None:
        return False
    if not isinstance(additional_config, dict):
        raise TypeError("additional_config must be a dictionary")
    enabled = additional_config.get(TURBOQUANT_HYBRID_CONFIG_KEY, False)
    if not isinstance(enabled, bool):
        raise TypeError("additional_config.turboquant_hybrid must be a boolean")
    legacy = additional_config.get("turboquant_legacy_sink_tail", False)
    if type(legacy) is not bool or (legacy and enabled):
        raise ValueError("turboquant_legacy_sink_tail must be boolean and cannot accompany turboquant_hybrid")
    return enabled or legacy or SwaSinkPrefillConfig.from_vllm_config(vllm_config).precision


def turboquant_precision_window(vllm_config: Any) -> int:
    """Resolve the live ring size, clipping the allocation to the context limit."""
    policy = getattr(getattr(vllm_config, "_ascend_turboquant_plan", None), "gqa", None)
    if isinstance(getattr(policy, "precision_window", None), int):
        return policy.precision_window
    if not turboquant_hybrid_enabled(vllm_config) or vllm_config.additional_config.get("turboquant_legacy_sink_tail"):
        return 0
    policy = SwaSinkPrefillConfig.from_vllm_config(vllm_config)
    window = policy.swa_window if policy.enabled else SwaSinkPrefillConfig.swa_window
    return min(window, getattr(vllm_config.model_config, "max_model_len", window))


def turboquant_e8_precision_enabled(vllm_config: Any) -> bool:
    """Only packet-based precision windows can use the native E8 block geometry."""
    return (
        turboquant_quant_mode(vllm_config) == TURBOQUANT_E8_QUANT_MODE and turboquant_precision_window(vllm_config) > 0
    )


class TurboQuantKernelStage(str, Enum):  # noqa: UP042 - Python 3.10 compatibility
    ROTATE = "rotate"
    QUANTIZE = "quantize"
    SCATTER = "scatter"
    GATHER = "gather"
    DEQUANTIZE = "dequantize"
    RESHAPE_AND_CACHE = "reshape_and_cache"
    DECODE = "decode"


class TurboQuantValueLayout(str, Enum):  # noqa: UP042 - Python 3.10 compatibility
    TOKEN_MAJOR = "token_major"
    CHANNEL_MAJOR = "channel_major"
    NZ_TILED = "nz_tiled"


class TurboQuantIngestionPhase(str, Enum):  # noqa: UP042 - Python 3.10 compatibility
    PREFILL = "prefill"
    DECODE = "decode"


@dataclass(frozen=True)
class TurboQuantOpsConfig:
    ops_namespace: str = TURBOQUANT_DEFAULT_NAMESPACE
    kernel_stages: frozenset[TurboQuantKernelStage] = frozenset()
    value_layout: TurboQuantValueLayout = TurboQuantValueLayout.TOKEN_MAJOR
    quant_mode: int = field(default_factory=turboquant_quant_mode)

    @property
    def decode_unpack(self) -> int:
        return LM4_DECODE_UNPACK if self.quant_mode == 1 else 0

    @property
    def uses_e8(self) -> bool:
        return self.quant_mode == TURBOQUANT_E8_QUANT_MODE

    @classmethod
    def from_env(cls, vllm_config: Any = None) -> TurboQuantOpsConfig:
        return cls.from_launch(resolve_launch(vllm_config))

    @classmethod
    def from_launch(cls, launch: LaunchConfig) -> TurboQuantOpsConfig:
        stage_selection = launch.kernel_stages.strip().lower()
        if stage_selection in ("", "none", "0", "off"):
            kernel_stages: frozenset[TurboQuantKernelStage] = frozenset()
        elif stage_selection in ("all", "1", "on"):
            kernel_stages = frozenset(TurboQuantKernelStage)
        else:
            kernel_stages = cls._parse_stages(stage_selection)
        return cls(
            ops_namespace=launch.ops_namespace,
            kernel_stages=kernel_stages,
            quant_mode=launch.quant_mode,
        )

    @staticmethod
    def _parse_stages(raw: str) -> frozenset[TurboQuantKernelStage]:
        known = {stage.value: stage for stage in TurboQuantKernelStage}
        selected: set[TurboQuantKernelStage] = set()
        for name in (part.strip() for part in raw.split(",")):
            if not name:
                continue
            stage = known.get(name)
            if stage is None:
                raise ValueError(
                    f"{TURBOQUANT_STAGES_ENV} names an unknown stage {name!r}; "
                    f"known stages are {sorted(known)} plus 'all' and 'none'"
                )
            selected.add(stage)
        return frozenset(selected)

    def enables(self, stage: TurboQuantKernelStage) -> bool:
        return stage in self.kernel_stages


def __getattr__(name: str) -> int:
    """Legacy diagnostic attributes. Serving uses the adapter's bound config."""
    if name == "TURBOQUANT_QUANT_MODE":
        return turboquant_quant_mode()
    if name == "TURBOQUANT_DECODE_UNPACK":
        return TurboQuantOpsConfig().decode_unpack
    raise AttributeError(name)


def turboquant_mode_name(mode: int) -> str:
    """Name the actual cache codebook in startup diagnostics."""
    return {0: "INT4 (uniform)", 1: "INT4 (LM4/Lloyd-Max)", TURBOQUANT_E8_QUANT_MODE: "E8 packets"}[mode]


TURBOQUANT_STAGE_ROTATED_BASIS: Final[int] = 0

TURBOQUANT_STAGE_UNROTATED: Final[int] = 1

TURBOQUANT_STAGE_GATED: Final[int] = 2

TURBOQUANT_H16_ORDER: Final[int] = 16

TURBOQUANT_TABLE_DTYPE: Final[torch.dtype] = torch.bfloat16

TURBOQUANT_KERNEL_HEAD_SIZE: Final[int] = 256

TURBOQUANT_KERNEL_BLOCK_SIZE: Final[int] = 128

TURBOQUANT_KERNEL_KV_HEADS: Final[int] = 4

TURBOQUANT_DECODE_MAX_KV_HEADS: Final[int] = 8

TURBOQUANT_KERNEL_DTYPE: Final[torch.dtype] = torch.bfloat16

TURBOQUANT_OP_ROTATE: Final[str] = "npu_turboquant_rotate"

TURBOQUANT_OP_QUANTIZE_PACK: Final[str] = "npu_turboquant_quantize_pack"

TURBOQUANT_OP_UNPACK_DEQUANT: Final[str] = "npu_turboquant_unpack_dequant"

TURBOQUANT_OP_RESHAPE_AND_CACHE: Final[str] = "npu_turboquant_reshape_and_cache_a8"

TURBOQUANT_OP_RESHAPE_SCATTER: Final[str] = "npu_turboquant_reshape_scatter_aiv"

TURBOQUANT_OP_GATHER_PAGES: Final[str] = "npu_turboquant_gather_pages"

TURBOQUANT_OP_FUSED_DECODE: Final[str] = "npu_turboquant_fused_decode"

TURBOQUANT_OP_BUILD_DECODE_TILING: Final[str] = "npu_turboquant_build_decode_tiling"

TURBOQUANT_OP_AIC_CAPACITY: Final[str] = "npu_turboquant_aic_capacity"

TURBOQUANT_KERNEL_OPS: Final[dict[str, TurboQuantKernelStage]] = {
    TURBOQUANT_OP_ROTATE: TurboQuantKernelStage.ROTATE,
    TURBOQUANT_OP_QUANTIZE_PACK: TurboQuantKernelStage.QUANTIZE,
    TURBOQUANT_OP_UNPACK_DEQUANT: TurboQuantKernelStage.DEQUANTIZE,
    TURBOQUANT_OP_RESHAPE_AND_CACHE: TurboQuantKernelStage.RESHAPE_AND_CACHE,
    TURBOQUANT_OP_RESHAPE_SCATTER: TurboQuantKernelStage.SCATTER,
    TURBOQUANT_OP_GATHER_PAGES: TurboQuantKernelStage.GATHER,
    TURBOQUANT_OP_FUSED_DECODE: TurboQuantKernelStage.DECODE,
}

# Compatibility default for explicit diagnostics; serving uses a capacity plan.
TURBOQUANT_DECODE_SPLITS: Final[int] = 8

TURBOQUANT_DECODE_MAX_HEADS_PER_TASK: Final[int] = 16

TURBOQUANT_DECODE_TILING_WORDS: Final[int] = 16

TURBOQUANT_DECODE_DISPATCH_WORDS: Final[int] = 8

# Legacy diagnostic sizing only; available runtime capacity may exceed 32.
TURBOQUANT_DECODE_MAX_GRID: Final[int] = 32

TURBOQUANT_DECODE_MAX_SPLITS: Final[int] = 64

TURBOQUANT_PARTIAL_TAIL: Final[int] = 16

TURBOQUANT_STAGING_SLOTS: Final[int] = 2

TURBOQUANT_FIA_DUMMY_KV_LEN: Final[int] = 1


def turboquant_decode_heads_per_task(num_heads: int, num_kv_heads: int) -> int:
    group_heads = num_heads // num_kv_heads if num_kv_heads else num_heads
    return min(TURBOQUANT_DECODE_MAX_HEADS_PER_TASK, max(group_heads, 1))


@dataclass(frozen=True)
class TurboQuantDecodePlan:
    num_tokens: int
    aic_capacity: int
    num_splits: int
    grid: int


def turboquant_decode_plan(num_tokens: int, num_kv_heads: int, aic_capacity: int) -> TurboQuantDecodePlan:
    """Plan one padded graph extent without reading live sequence lengths."""
    if num_tokens < 0 or num_kv_heads <= 0 or aic_capacity <= 0:
        raise ValueError("TurboQuant decode needs nonnegative tokens and positive KV heads/AIC capacity")
    if num_tokens == 0:
        return TurboQuantDecodePlan(0, aic_capacity, 1, 0)
    work = num_tokens * num_kv_heads
    splits = max(1, aic_capacity // work)
    if splits > TURBOQUANT_DECODE_MAX_SPLITS:
        raise ValueError(
            f"TurboQuant capacity plan requires {splits} splits, exceeding native limit {TURBOQUANT_DECODE_MAX_SPLITS}"
        )
    return TurboQuantDecodePlan(num_tokens, aic_capacity, splits, min(aic_capacity, work * splits))


def turboquant_decode_buffer_bounds(
    max_num_tokens: int, num_heads: int, num_kv_heads: int, head_size: int, aic_capacity: int
) -> tuple[int, int, int]:
    """Cover every padded width, including small widths with more splits."""
    if max_num_tokens <= 0:
        raise ValueError("TurboQuant decode buffers need a positive maximum padded width")
    plans = (turboquant_decode_plan(tokens, num_kv_heads, aic_capacity) for tokens in range(1, max_num_tokens + 1))
    words = workspace = 0
    for plan in plans:
        words = max(words, turboquant_decode_tiling_words(plan.num_tokens, plan.num_splits, plan.grid))
        workspace = max(
            workspace, turboquant_decode_workspace_floats(plan.num_tokens, num_heads, head_size, plan.num_splits)
        )
    return words, workspace, turboquant_decode_query_rot_floats(max_num_tokens, num_heads, head_size)


def turboquant_decode_tiling_words(tokens: int, num_splits: int, grid: int) -> int:
    return tokens * num_splits * TURBOQUANT_DECODE_TILING_WORDS + grid * TURBOQUANT_DECODE_DISPATCH_WORDS


def turboquant_tiling_upper_bound_words(max_num_reqs: int, max_splits: int) -> int:
    """Legacy 32-block diagnostic bound; serving uses capacity-aware bounds."""
    return turboquant_decode_tiling_words(max_num_reqs, max_splits, TURBOQUANT_DECODE_MAX_GRID)


def turboquant_decode_workspace_floats(tokens: int, num_heads: int, head_size: int, num_splits: int) -> int:
    return tokens * num_heads * num_splits * (head_size + TURBOQUANT_PARTIAL_TAIL)


def turboquant_decode_query_rot_floats(tokens: int, num_heads: int, head_size: int) -> int:
    return tokens * num_heads * head_size


TURBOQUANT_REGISTERED_OPS: Final[tuple[str, ...]] = (
    TURBOQUANT_OP_RESHAPE_AND_CACHE,
    TURBOQUANT_OP_RESHAPE_SCATTER,
    TURBOQUANT_OP_FUSED_DECODE,
    TURBOQUANT_OP_BUILD_DECODE_TILING,
)

TURBOQUANT_FIA_VERSION_ENV: Final[str] = "TURBOQUANT_FIA_VERSION"
