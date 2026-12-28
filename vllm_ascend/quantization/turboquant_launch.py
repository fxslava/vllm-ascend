"""Cache dtype predicates shared by early config and engine resolution."""

import sys
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import msgspec

from vllm_ascend import envs

TURBOQUANT_LM4_QUANT_MODE = 1
TURBOQUANT_CACHE_DTYPE = "turboquant_4bit_nc"
TURBOQUANT_KV_CACHE_DTYPE = "int4_per_token_head"


def cache_dtype(config: Any) -> str | None:
    return getattr(getattr(config, "cache_config", None), "cache_dtype", None)


def is_turboquant(vllm_config: Any) -> bool:
    """Upstream latent cache request, independent of the GQA environment."""
    return cache_dtype(vllm_config) == TURBOQUANT_CACHE_DTYPE


@dataclass(frozen=True)
class LaunchConfig:
    enabled: bool
    requested_mode: int | None
    kernel_stages: str
    ops_namespace: str
    validate_slots: bool
    fia_version: str

    @property
    def quant_mode(self) -> int:
        return self.requested_mode if self.requested_mode is not None else TURBOQUANT_LM4_QUANT_MODE

    @classmethod
    def from_env(cls) -> "LaunchConfig":
        return cls(
            envs.ENABLE_TURBOQUANT,
            envs.VLLM_ASCEND_TURBOQUANT_QUANT_MODE,
            envs.TURBOQUANT_KERNEL_STAGES,
            envs.TURBOQUANT_OPS_NAMESPACE,
            envs.VLLM_ASCEND_TURBOQUANT_VALIDATE_SLOTS,
            envs.TURBOQUANT_FIA_VERSION.strip().lower(),
        )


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
            "Remove --speculative-config, set speculative_config=None or set ENABLE_TURBOQUANT=0."
        )


def freeze_launch(config: Any) -> LaunchConfig:
    """Bind launcher flags once before selection. Workers inherit the config by value."""
    frozen = _launch(config)
    launch = frozen or LaunchConfig.from_env()
    if launch.enabled:
        validate_speculation(config)
        if frozen is None and cache_dtype(config) in (TURBOQUANT_CACHE_DTYPE, TURBOQUANT_KV_CACHE_DTYPE):
            raise ValueError("ENABLE_TURBOQUANT=1 requires --kv-cache-dtype auto")
    if frozen is None and (launch.enabled or isinstance(getattr(config, "additional_config", None), dict)):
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
    """Only the explicit GQA switch selects packed attention and Mamba alignment."""
    launch = _launch(vllm_config)
    return launch.enabled if launch is not None else envs.ENABLE_TURBOQUANT


def turboquant_quant_mode(config: Any = None) -> int:
    return resolve_launch(config).quant_mode
