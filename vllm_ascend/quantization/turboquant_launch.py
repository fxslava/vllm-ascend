"""Cache dtype predicates shared by early config and engine resolution."""

import sys
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from typing import Any

import msgspec

from vllm_ascend import envs
from vllm_ascend.quantization.quant_type import QuantType

TURBOQUANT_STAGES_ENV = "VLLM_ASCEND_TURBOQUANT_FALLBACK_STAGES"
TURBOQUANT_CACHE_DTYPE = "turboquant_4bit_nc"
TURBOQUANT_KV_CACHE_DTYPE = "int4_per_token_head"


def cache_dtype(config: Any) -> str | None:
    return getattr(getattr(config, "cache_config", None), "cache_dtype", None)


def is_turboquant(vllm_config: Any) -> bool:
    """Upstream latent cache request, independent of the GQA environment."""
    return cache_dtype(vllm_config) == TURBOQUANT_CACHE_DTYPE


class TurboQuantKernelStage(str, Enum):
    ROTATE = "rotate"
    QUANTIZE = "quantize"
    SCATTER = "scatter"
    GATHER = "gather"
    DEQUANTIZE = "dequantize"
    RESHAPE_AND_CACHE = "reshape_and_cache"
    DECODE = "decode"


_LM4_STAGES = frozenset(
    (TurboQuantKernelStage.RESHAPE_AND_CACHE, TurboQuantKernelStage.SCATTER, TurboQuantKernelStage.DECODE)
)
_E8_STAGES = frozenset((TurboQuantKernelStage.DEQUANTIZE, TurboQuantKernelStage.SCATTER, TurboQuantKernelStage.DECODE))


def _selected_codec() -> QuantType | None:
    enabled = envs.VLLM_ASCEND_ENABLE_TURBOQUANT
    raw = envs.VLLM_ASCEND_TURBOQUANT_QUANT_MODE
    if raw is None:
        return QuantType.TURBOQUANT_LM4 if enabled else None
    if enabled is False:
        raise ValueError("VLLM_ASCEND_ENABLE_TURBOQUANT=0 conflicts with VLLM_ASCEND_TURBOQUANT_QUANT_MODE")
    match raw.strip().upper():
        case "1" | "LM4":
            return QuantType.TURBOQUANT_LM4
        case "2" | "E8":
            return QuantType.TURBOQUANT_E8
        case _:
            raise ValueError(f"VLLM_ASCEND_TURBOQUANT_QUANT_MODE must be LM4 or E8 (1 or 2), got {raw!r}")


def _native_stages(codec: QuantType, fallback: str) -> frozenset[TurboQuantKernelStage]:
    supported = _E8_STAGES if codec is QuantType.TURBOQUANT_E8 else _LM4_STAGES
    raw = fallback.strip().lower()
    if not raw:
        return supported
    if raw == "all":
        return frozenset()
    stages = set()
    for item in raw.split(","):
        name = item.strip()
        if name not in supported:
            choices = ", ".join(sorted(stage.value for stage in supported))
            raise ValueError(
                f"{TURBOQUANT_STAGES_ENV} names an unknown stage {name!r} for {codec.name}. Choose {choices} or all."
            )
        stages.add(TurboQuantKernelStage(name))
    return supported.difference(stages)


@dataclass(frozen=True)
class LaunchConfig:
    """Normalized before model selection and serialized with the engine."""

    codec: QuantType | None
    kernel_stages: frozenset[TurboQuantKernelStage]
    fia_version: str

    @property
    def enabled(self) -> bool:
        return self.codec is not None

    @classmethod
    def from_env(cls) -> "LaunchConfig":
        codec = _selected_codec()
        if codec is None:
            return cls(None, frozenset(), "auto")
        fia = envs.VLLM_ASCEND_TURBOQUANT_FIA_VERSION.strip().lower()
        if fia not in ("auto", "v1", "v2"):
            raise ValueError("VLLM_ASCEND_TURBOQUANT_FIA_VERSION must be auto, v1 or v2")
        return cls(codec, _native_stages(codec, envs.VLLM_ASCEND_TURBOQUANT_FALLBACK_STAGES), fia)


_LAUNCH_KEY = "_ascend_turboquant_launch"
_PLAN_KEY = "_ascend_turboquant_plan"
TURBOQUANT_SNAPSHOT_KEYS = (_LAUNCH_KEY, _PLAN_KEY)


@lru_cache(maxsize=128)
def _decode_snapshot(payload: str, snapshot_type: type):
    """Only immutable values are shared. Never cache an engine or its mutable config."""
    return msgspec.json.decode(payload, type=snapshot_type)


def _snapshot(config: Any, key: str) -> str | None:
    additional = getattr(config, "additional_config", None)
    return additional.get(key) if isinstance(additional, dict) else None


def _store_snapshot(config: Any, key: str, value: Any) -> None:
    additional = getattr(config, "additional_config", None)
    if additional is None:
        additional = {}
    if not isinstance(additional, dict):
        raise TypeError("TurboQuant requires additional_config to be a dictionary")
    payload = msgspec.json.encode(value, order="deterministic").decode()
    config.additional_config = {**additional, key: payload}


def bound_plan(config: Any):
    payload = _snapshot(config, _PLAN_KEY)
    if payload is None:
        return None
    from vllm_ascend.quantization.methods.kv_cache.turboquant.plan import TurboQuantPlan

    return _decode_snapshot(payload, TurboQuantPlan)


def store_plan(config: Any, plan: Any):
    _store_snapshot(config, _PLAN_KEY, plan)
    return bound_plan(config)


def validate_speculation(config: Any) -> None:
    if getattr(config, "speculative_config", None) is not None:
        raise ValueError(
            "TurboQuant does not support speculative decoding or MTP (including target_dependent_ar). "
            "Remove --speculative-config, set speculative_config=None or unset the TurboQuant codec and enable switch."
        )


def freeze_launch(config: Any) -> LaunchConfig:
    """Bind launcher flags once before selection. Workers inherit the config by value."""
    frozen = _launch(config)
    launch = frozen or LaunchConfig.from_env()
    if launch.enabled:
        validate_speculation(config)
        if frozen is None and cache_dtype(config) in (TURBOQUANT_CACHE_DTYPE, TURBOQUANT_KV_CACHE_DTYPE):
            raise ValueError("TurboQuant GQA requires --kv-cache-dtype auto")
    if frozen is None and (
        launch.enabled
        or getattr(config, "additional_config", None) is None
        or isinstance(config.additional_config, dict)
    ):
        _store_snapshot(config, _LAUNCH_KEY, launch)
    return launch


def current_engine(config: Any = None) -> Any:
    if config is not None:
        return config
    current = getattr(sys.modules.get("vllm.config"), "get_current_vllm_config_or_none", None)
    return current() if current is not None else None


def _launch(config: Any) -> LaunchConfig | None:
    config = current_engine(config)
    payload = _snapshot(config, _LAUNCH_KEY)
    return _decode_snapshot(payload, LaunchConfig) if payload is not None else None


def resolve_launch(config: Any = None) -> LaunchConfig:
    return _launch(config) or LaunchConfig.from_env()


def turboquant_enabled(vllm_config: Any = None) -> bool:
    """Follow the engine snapshot even if a worker inherited a different environment."""
    launch = _launch(vllm_config)
    return launch.enabled if launch is not None else _selected_codec() is not None
