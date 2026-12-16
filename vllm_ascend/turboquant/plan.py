# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Immutable engine and layer policy snapshots. No device registrations or tensors."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum, IntEnum
from typing import Any

from vllm_ascend.attention.swa_sink_prefill import SwaSinkPrefillConfig
from vllm_ascend.attention.turboquant_config import (
    TURBOQUANT_E8_QUANT_MODE,
    TURBOQUANT_KERNEL_BLOCK_SIZE,
    TurboQuantOpsConfig,
    turboquant_hybrid_enabled,
    turboquant_precision_window,
    turboquant_quant_mode,
)
from vllm_ascend.attention.turboquant_layout import turboquant_enabled
from vllm_ascend.turboquant.config import LaunchConfig, current_engine, freeze_launch, is_turboquant, resolve_launch


@dataclass(frozen=True)
class _LaunchView:
    """Expose one launch to legacy readers without copying or mutating the engine."""

    engine: Any
    _ascend_turboquant_launch: LaunchConfig

    def __getattr__(self, name: str) -> Any:
        return getattr(self.engine, name)


class GQACodec(IntEnum):
    UNIFORM = 0
    LM4 = 1
    E8 = TURBOQUANT_E8_QUANT_MODE


class Retention(str, Enum):  # noqa: UP042 - Python 3.10 compatibility
    FULL = "full"
    PRECISION = "precision"
    SINK_TAIL = "sink_tail"
    VISIBILITY = "visibility"


@dataclass(frozen=True)
class GQAPolicy:
    enabled: bool
    codec: GQACodec
    retention: Retention
    precision_window: int
    visibility_sink: int
    visibility_window: int

    @property
    def requires_exact_block_size(self) -> bool:
        return self.uses_exact_cache and not (self.codec is GQACodec.E8 and self.precision_window)

    @property
    def uses_exact_cache(self) -> bool:
        return self.retention in (Retention.PRECISION, Retention.SINK_TAIL)


def resolve_gqa(config: Any) -> GQAPolicy:
    """Preserve startup validation order, including disabled and invalid requests."""
    bound = getattr(config, "_ascend_turboquant_plan", None)
    if isinstance(bound, TurboQuantPlan):
        return bound.gqa
    prefill = SwaSinkPrefillConfig.from_vllm_config(config)
    exact = turboquant_hybrid_enabled(config)
    codec = GQACodec(turboquant_quant_mode(config))
    enabled = turboquant_enabled(config)
    window = turboquant_precision_window(config) if enabled else 0
    if exact:
        retention = (
            Retention.SINK_TAIL if config.additional_config.get("turboquant_legacy_sink_tail") else Retention.PRECISION
        )
    else:
        retention = Retention.VISIBILITY if prefill.enabled else Retention.FULL
    visibility = retention is Retention.VISIBILITY
    return GQAPolicy(
        enabled,
        codec,
        retention,
        window,
        prefill.sink_tokens if visibility else 0,
        prefill.swa_window if visibility else 0,
    )


@dataclass(frozen=True)
class TurboQuantPlan:
    """Serializable engine policy. Native registrations are probed in each process."""

    gqa: GQAPolicy
    latent_cache: bool
    ops: TurboQuantOpsConfig
    validate_slots: bool
    fia_version: str
    prefill: SwaSinkPrefillConfig
    block_size: int = TURBOQUANT_KERNEL_BLOCK_SIZE

    def __post_init__(self) -> None:
        if self.ops.quant_mode != self.gqa.codec:
            raise ValueError("TurboQuant operations codec disagrees with engine policy")

    @classmethod
    def from_ops(cls, ops: TurboQuantOpsConfig) -> "TurboQuantPlan":
        policy = GQAPolicy(True, GQACodec(ops.quant_mode), Retention.FULL, 0, 0, 0)
        return cls(policy, False, ops, False, "auto", SwaSinkPrefillConfig(_gqa=True))

    def for_spec(self, spec: Any) -> "TurboQuantPlan":
        """Specialize execution geometry to the actual packed cache."""
        exact = getattr(spec, "uses_swa_sink", self.gqa.uses_exact_cache)
        window = getattr(spec, "precision_window", self.gqa.precision_window) if exact else 0
        if window < 0 or (not exact and getattr(spec, "precision_window", 0)):
            raise ValueError("TurboQuant precision window requires exact retention")
        codec = GQACodec(getattr(spec, "quant_mode", self.ops.quant_mode))
        if getattr(spec, "uses_e8", codec is GQACodec.E8):
            if hasattr(spec, "quant_mode") and codec is not GQACodec.E8:
                raise ValueError("TurboQuant E8 mode disagrees with cache spec")
            codec = GQACodec.E8
        elif codec is GQACodec.E8:
            raise ValueError("TurboQuant E8 mode disagrees with cache spec")
        retention = self.gqa.retention
        if exact:
            retention = Retention.PRECISION if window else Retention.SINK_TAIL
        elif self.gqa.uses_exact_cache:
            retention = Retention.FULL
        policy = replace(self.gqa, codec=codec, retention=retention, precision_window=window)
        if self.gqa.enabled and policy != self.gqa:
            raise ValueError("TurboQuant cache spec disagrees with resolved engine policy")
        block = getattr(spec, "block_size", self.block_size)
        if policy == self.gqa and block == self.block_size:
            return self
        ops = self.ops if codec == self.gqa.codec else replace(self.ops, quant_mode=codec.value)
        return replace(self, gqa=policy, ops=ops, block_size=block)

    def validate_dispatch(self, *, precision: bool, sink_tail: bool) -> None:
        """Reject incompatible metadata before any cache write, including empty batches."""
        if precision != (self.gqa.retention is Retention.PRECISION) or sink_tail != (
            self.gqa.retention is Retention.SINK_TAIL
        ):
            raise ValueError("TurboQuant metadata disagrees with the resolved retention policy")

    def native_e8(self, probe: Callable[[TurboQuantOpsConfig], bool]) -> bool:
        return self.ops.uses_e8 and probe(self.ops)

    @property
    def align_blocks(self) -> bool:
        return self.gqa.enabled


def resolve_plan(config: Any) -> TurboQuantPlan:
    """Inspect one engine without changing its config or probing native operators."""
    config = current_engine(config)
    bound = getattr(config, "_ascend_turboquant_plan", None)
    if isinstance(bound, TurboQuantPlan):
        return bound
    launch = resolve_launch(config)
    snapshot = _LaunchView(config, launch)
    return TurboQuantPlan(
        gqa=resolve_gqa(snapshot),
        latent_cache=is_turboquant(config),
        ops=TurboQuantOpsConfig.from_launch(launch),
        validate_slots=launch.validate_slots,
        fia_version=launch.fia_version,
        prefill=SwaSinkPrefillConfig.from_vllm_config(snapshot),
    )


def runtime_plan(config: Any, explicit: TurboQuantPlan | None = None) -> TurboQuantPlan:
    """Respect explicit standalone injection while protecting bound engines."""
    engine = current_engine(config)
    bound = getattr(engine, "_ascend_turboquant_plan", None)
    if explicit is None:
        return resolve_plan(engine)
    if isinstance(bound, TurboQuantPlan) and bound != explicit:
        raise ValueError("TurboQuant runtime plan disagrees with bound engine")
    return explicit


def bind_plan(config: Any) -> TurboQuantPlan:
    """Freeze a validated engine before graph policy and worker construction."""
    freeze_launch(config)
    plan = resolve_plan(config)
    config._ascend_turboquant_plan = plan
    return plan
