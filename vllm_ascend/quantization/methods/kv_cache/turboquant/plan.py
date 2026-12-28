"""Immutable engine and layer policy snapshots. No device registrations or tensors."""

import logging
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any

import torch

from vllm_ascend.attention.swa_sink_prefill import SwaSinkPrefillConfig
from vllm_ascend.quantization.methods.kv_cache.turboquant.gqa import (
    TURBOQUANT_KERNEL_BLOCK_SIZE,
    TURBOQUANT_KERNEL_HEAD_SIZE,
    TurboQuantKernelStage,
    TurboQuantOpsConfig,
    precision_window,
    turboquant_hybrid_enabled,
    turboquant_mode_name,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant.layout import (
    E8_BLOCK_SIZES,
    E8_HEAD_SIZE,
    TURBOQUANT_GROUP,
    TURBOQUANT_PACK_FACTOR,
)
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.quantization.turboquant_launch import (
    LaunchConfig,
    bound_plan,
    current_engine,
    freeze_launch,
    is_turboquant,
    resolve_launch,
    store_plan,
    validate_speculation,
)


class Retention(str, Enum):
    FULL = "full"
    PRECISION = "precision"
    SINK_TAIL = "sink_tail"
    VISIBILITY = "visibility"


@dataclass(frozen=True)
class GQAPolicy:
    enabled: bool
    codec: QuantType
    retention: Retention
    precision_window: int
    visibility_sink: int
    visibility_window: int

    @property
    def requires_exact_block_size(self) -> bool:
        return self.uses_exact_cache and not (self.codec is QuantType.TURBOQUANT_E8 and self.precision_window)

    @property
    def uses_exact_cache(self) -> bool:
        return self.retention in (Retention.PRECISION, Retention.SINK_TAIL)


def resolve_gqa(config: Any) -> GQAPolicy:
    """Preserve startup validation order, including disabled and invalid requests."""
    bound = bound_plan(config)
    if isinstance(bound, TurboQuantPlan):
        return bound.gqa
    launch = resolve_launch(config)
    return _gqa_policy(config, launch, SwaSinkPrefillConfig.from_vllm_config(config, gqa_enabled=launch.enabled))


def _gqa_policy(config: Any, launch: LaunchConfig, prefill: SwaSinkPrefillConfig) -> GQAPolicy:
    window = 0
    if turboquant_hybrid_enabled(config, prefill):
        legacy = config.additional_config.get("turboquant_legacy_sink_tail")
        retention = Retention.SINK_TAIL if legacy else Retention.PRECISION
        if launch.enabled and not legacy:
            window = precision_window(config, prefill)
    else:
        retention = Retention.VISIBILITY if prefill.enabled else Retention.FULL
    visibility = retention is Retention.VISIBILITY
    return GQAPolicy(
        launch.enabled,
        launch.codec or QuantType.TURBOQUANT_LM4,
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
    fia_version: str
    prefill: SwaSinkPrefillConfig
    block_size: int = TURBOQUANT_KERNEL_BLOCK_SIZE
    continuation_mode: str = "tnd"
    deferred_prefill_tokens: int = 0

    def __post_init__(self) -> None:
        if self.ops.codec != self.gqa.codec:
            raise ValueError("TurboQuant operations codec disagrees with engine policy")
        if self.continuation_mode not in ("tnd", "bsnd1024", "bsnd128"):
            raise ValueError("additional_config.turboquant_continuation must be tnd, bsnd1024 or bsnd128")
        # Plans are bound before AscendConfig validates the additional configuration.
        if type(self.deferred_prefill_tokens) is not int or self.deferred_prefill_tokens < 0:
            raise ValueError("additional_config.turboquant_deferred_prefill_tokens must be a nonnegative integer")
        if self.deferred_prefill_tokens:
            if not self.gqa.enabled:
                raise ValueError("Deferred prefill requires VLLM_ASCEND_TURBOQUANT_QUANT_MODE=LM4 or E8")
            if self.gqa.retention not in (Retention.FULL, Retention.PRECISION):
                raise ValueError("Deferred prefill supports full attention or a sliding precision window only")

    @classmethod
    def from_ops(cls, ops: TurboQuantOpsConfig) -> "TurboQuantPlan":
        policy = GQAPolicy(True, ops.codec, Retention.FULL, 0, 0, 0)
        return cls(policy, False, ops, "auto", SwaSinkPrefillConfig(_gqa=True))

    def for_spec(self, spec: Any) -> "TurboQuantPlan":
        """Specialize execution geometry to the actual packed cache."""
        exact = getattr(spec, "uses_swa_sink", self.gqa.uses_exact_cache)
        window = getattr(spec, "precision_window", self.gqa.precision_window) if exact else 0
        if window < 0 or (not exact and getattr(spec, "precision_window", 0)):
            raise ValueError("TurboQuant precision window requires exact retention")
        codec = getattr(spec, "codec", self.ops.codec)
        if getattr(spec, "uses_e8", codec is QuantType.TURBOQUANT_E8):
            if hasattr(spec, "codec") and codec is not QuantType.TURBOQUANT_E8:
                raise ValueError("TurboQuant E8 mode disagrees with cache spec")
            codec = QuantType.TURBOQUANT_E8
        elif codec is QuantType.TURBOQUANT_E8:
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
        ops = self.ops if codec == self.gqa.codec else replace(self.ops, codec=codec)
        return replace(self, gqa=policy, ops=ops, block_size=block)

    def validate_dispatch(self, *, precision: bool, sink_tail: bool) -> None:
        """Reject incompatible metadata before any cache write, including empty batches."""
        if precision != (self.gqa.retention is Retention.PRECISION) or sink_tail != (
            self.gqa.retention is Retention.SINK_TAIL
        ):
            raise ValueError("TurboQuant metadata disagrees with the resolved retention policy")

    @property
    def align_blocks(self) -> bool:
        return self.gqa.enabled


def resolve_plan(config: Any) -> TurboQuantPlan:
    """Inspect one engine without changing its config or probing native operators."""
    config = current_engine(config)
    bound = bound_plan(config)
    if isinstance(bound, TurboQuantPlan):
        return bound
    launch = resolve_launch(config)
    prefill = SwaSinkPrefillConfig.from_vllm_config(config, gqa_enabled=launch.enabled)
    additional = getattr(config, "additional_config", None) or {}
    return TurboQuantPlan(
        gqa=_gqa_policy(config, launch, prefill),
        latent_cache=is_turboquant(config),
        ops=TurboQuantOpsConfig.from_launch(launch),
        fia_version=launch.fia_version,
        prefill=prefill,
        continuation_mode=additional.get("turboquant_continuation", "tnd"),
        deferred_prefill_tokens=additional.get("turboquant_deferred_prefill_tokens", 0),
    )


def runtime_plan(config: Any, explicit: TurboQuantPlan | None = None) -> TurboQuantPlan:
    """Respect explicit standalone injection while protecting bound engines."""
    engine = current_engine(config)
    bound = bound_plan(engine)
    if explicit is None:
        return resolve_plan(engine)
    if isinstance(bound, TurboQuantPlan) and bound != explicit:
        raise ValueError("TurboQuant runtime plan disagrees with bound engine")
    return explicit


def bind_plan(config: Any) -> TurboQuantPlan:
    """Freeze a validated engine before graph policy and worker construction."""
    freeze_launch(config)
    plan = resolve_plan(config)
    return store_plan(config, plan)


def _validate_deferred_prefill(config: Any) -> None:
    if getattr(config.cache_config, "num_gpu_blocks_override", None) is not None:
        raise ValueError("Deferred prefill requires the memory planner without a GPU block count override")
    if getattr(getattr(config, "attention_config", None), "hisparse_config", None) is not None:
        raise ValueError("Deferred prefill cannot use the HiSparse memory planner")
    if config.model_config.dtype != torch.bfloat16:
        raise ValueError("Deferred prefill requires --dtype bfloat16")
    if config.cache_config.enable_prefix_caching is not False:
        raise ValueError("Deferred prefill requires --no-enable-prefix-caching until all KV has been finalized")
    parallel = config.parallel_config
    if getattr(parallel, "enable_dbo", False):
        raise ValueError("Deferred prefill requires dual batch overlap (DBO) to be disabled")
    if any(
        getattr(parallel, name, 1) != 1 for name in ("prefill_context_parallel_size", "decode_context_parallel_size")
    ):
        raise ValueError("Deferred prefill requires an unsharded context")


def _validate_native(plan: TurboQuantPlan, dtype: torch.dtype, head_size: int) -> None:
    # Defer device and extension imports until the driver has selected its hardware profile.
    from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

    if not get_current_hardware_profile().supports(HardwareCapability.TURBOQUANT_GQA_NATIVE):
        raise ValueError(
            "Native TurboQuant GQA requires Ascend 950. Set VLLM_ASCEND_TURBOQUANT_FALLBACK_STAGES=all "
            "to request the PyTorch implementation."
        )
    if dtype != torch.bfloat16 or head_size != TURBOQUANT_KERNEL_HEAD_SIZE:
        raise ValueError(
            f"Native TurboQuant requires BF16 and D={TURBOQUANT_KERNEL_HEAD_SIZE}. "
            "For reference LM4 set VLLM_ASCEND_TURBOQUANT_FALLBACK_STAGES=all."
        )
    from vllm_ascend.attention.turboquant.ops import validate_native_ops

    validate_native_ops(plan)


def validate_gqa(vllm_config: Any) -> None:
    """Validate packed GQA geometry and execution constraints."""
    policy = resolve_gqa(vllm_config)
    hybrid = policy.uses_exact_cache
    mode = policy.codec
    if "turboquant_deferred_prefill_tokens" in (getattr(vllm_config, "additional_config", None) or {}):
        if resolve_plan(vllm_config).deferred_prefill_tokens:
            _validate_deferred_prefill(vllm_config)
    if not policy.enabled:
        if hybrid:
            raise ValueError("additional_config.turboquant_hybrid requires TurboQuant attention to be enabled")
        return

    validate_speculation(vllm_config)
    window = policy.precision_window
    if hybrid:
        configured_block_size = vllm_config.cache_config.block_size
        if (
            policy.requires_exact_block_size
            and configured_block_size is not None
            and configured_block_size != TURBOQUANT_KERNEL_BLOCK_SIZE
        ):
            raise ValueError(f"TurboQuant exact KV cache requires block_size={TURBOQUANT_KERNEL_BLOCK_SIZE}")
        parallel = vllm_config.parallel_config
        if (
            getattr(parallel, "decode_context_parallel_size", 1) != 1
            or getattr(parallel, "prefill_context_parallel_size", 1) != 1
        ):
            raise ValueError("TurboQuant exact KV cache requires an unsharded context")

    uses_e8 = mode is QuantType.TURBOQUANT_E8
    cache_dtype = getattr(vllm_config.cache_config, "cache_dtype", "auto")
    if cache_dtype != "auto":
        raise ValueError(
            f"TurboQuant selects its own {turboquant_mode_name(mode)} cache representation; "
            "pass --kv-cache-dtype auto and select the codebook with VLLM_ASCEND_TURBOQUANT_QUANT_MODE. "
            f"Got --kv-cache-dtype {cache_dtype}."
        )

    model_config = vllm_config.model_config
    head_size = model_config.get_head_size()
    if hybrid and model_config.dtype != torch.bfloat16 and not (window and model_config.dtype == torch.float16):
        raise ValueError("TurboQuant exact KV cache requires a BF16 model; pass --dtype bfloat16")
    if uses_e8 and (head_size != E8_HEAD_SIZE or model_config.dtype != torch.bfloat16):
        raise ValueError(f"TurboQuant E8 requires D={E8_HEAD_SIZE} and a BF16 model")
    if uses_e8 and (
        vllm_config.parallel_config.decode_context_parallel_size != 1
        or getattr(vllm_config.parallel_config, "prefill_context_parallel_size", 1) != 1
    ):
        raise ValueError("TurboQuant E8 requires an unsharded context")
    if head_size <= 0 or head_size % TURBOQUANT_GROUP:
        raise ValueError(
            f"TurboQuant GQA needs head_size to be a positive multiple of {TURBOQUANT_GROUP} "
            f"(the INT8 K0 of one Hadamard factor), but this model has head_size={head_size}."
        )

    groups = head_size // TURBOQUANT_GROUP
    if groups & (groups - 1):
        raise ValueError(f"TurboQuant needs a power of two Hadamard groups, got {groups} for head_size={head_size}")

    plan = resolve_plan(vllm_config)
    ops = plan.ops
    if not uses_e8:
        writers = (TurboQuantKernelStage.RESHAPE_AND_CACHE, TurboQuantKernelStage.SCATTER)
        if ops.enables(TurboQuantKernelStage.DECODE) and not any(ops.enables(stage) for stage in writers):
            raise ValueError(
                "TurboQuant fused decode requires an NZ cache writer. Enable scatter or reshape_and_cache "
                "with decode, or set VLLM_ASCEND_TURBOQUANT_FALLBACK_STAGES=all for reference execution."
            )

    block_size = vllm_config.cache_config.block_size
    if uses_e8 and block_size is not None and block_size not in E8_BLOCK_SIZES:
        raise ValueError(f"TurboQuant E8 requires a block size in {E8_BLOCK_SIZES}, got {block_size}.")
    if block_size is not None and block_size % TURBOQUANT_PACK_FACTOR:
        raise ValueError(
            f"TurboQuant GQA packs {TURBOQUANT_PACK_FACTOR} INT4 codes per byte, so block_size "
            f"must be even, got {block_size}."
        )

    if vllm_config.kv_transfer_config is not None:
        raise ValueError(
            "TurboQuant GQA does not support KV transfer / disaggregated prefill: the "
            "connectors assume the dense (or hybrid conv/ssm + K/V) page layout, not the packed "
            "three-plane one."
        )

    from vllm_ascend.quantization.methods.kv_cache.turboquant.capabilities import validate_weight_config

    validate_weight_config(vllm_config)
    if ops.kernel_stages:
        _validate_native(plan, model_config.dtype, head_size)

    logger = logging.getLogger(__name__)
    logger.info("TurboQuant backend selected: %s; kv-cache-dtype=auto", turboquant_mode_name(mode))
    if window:
        logger.info(
            "TurboQuant sliding precision window active: full causal attention, latest %d tokens in %s, "
            "older KV in %s, eager attention, prefix reuse disabled",
            window,
            model_config.dtype,
            turboquant_mode_name(mode),
        )
    elif hybrid:
        logger.info(
            "TurboQuant BF16 sink-tail SWA backend active: 128-token sink + two 128-token tail blocks; "
            "%s compressed history; eager attention, V2 runner, speculative decoding/MTP disabled",
            turboquant_mode_name(mode),
        )
        if uses_e8:
            logger.info("TurboQuant E8 history ingress uses the device-resident PyTorch codebook search")
    if getattr(model_config, "is_hybrid", False):
        logger.info(
            "TurboQuant on a hybrid model: full-attention layers are allocated as their own "
            "%s and are kept out of the Mamba "
            "pages. Pages stay padded to the hybrid common page size. Private layer buffers "
            "require a reduced block-pool capacity to stay within the KV memory budget.",
            "two E8 packet planes" if uses_e8 else "three planes (packed K, packed V, fp32 scales)",
        )
