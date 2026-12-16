# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cache dtype predicates shared by early config and engine resolution."""

import sys
from dataclasses import dataclass
from typing import Any

from vllm_ascend import envs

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
    quant_mode: int
    kernel_stages: str
    ops_namespace: str
    validate_slots: bool
    fia_version: str

    @classmethod
    def from_env(cls) -> "LaunchConfig":
        return cls(
            envs.ENABLE_TURBOQUANT,
            envs.TURBOQUANT_QUANT_MODE,
            envs.TURBOQUANT_KERNEL_STAGES,
            envs.TURBOQUANT_OPS_NAMESPACE,
            envs.VLLM_ASCEND_TURBOQUANT_VALIDATE_SLOTS,
            envs.TURBOQUANT_FIA_VERSION.strip().lower(),
        )


def freeze_launch(config: Any) -> LaunchConfig:
    """Bind launcher flags once before selection. Workers inherit the config by value."""
    launch = getattr(config, "_ascend_turboquant_launch", None)
    if not isinstance(launch, LaunchConfig):
        launch = LaunchConfig.from_env()
        if launch.enabled and cache_dtype(config) in (TURBOQUANT_CACHE_DTYPE, TURBOQUANT_KV_CACHE_DTYPE):
            raise ValueError("ENABLE_TURBOQUANT=1 requires --kv-cache-dtype auto")
        config._ascend_turboquant_launch = launch
    return launch


def current_engine(config: Any = None) -> Any:
    if config is not None:
        return config
    # Selector and backend class methods may have no config argument.
    current = getattr(sys.modules.get("vllm.config"), "get_current_vllm_config_or_none", None)
    return current() if current is not None else None


def _launch(config: Any) -> LaunchConfig | None:
    config = current_engine(config)
    launch = getattr(config, "_ascend_turboquant_launch", None)
    return launch if isinstance(launch, LaunchConfig) else None


def resolve_launch(config: Any = None) -> LaunchConfig:
    return _launch(config) or LaunchConfig.from_env()


def turboquant_enabled(vllm_config: Any = None) -> bool:
    """Only the explicit GQA switch selects packed attention and Mamba alignment."""
    launch = _launch(vllm_config)
    return launch.enabled if launch is not None else envs.ENABLE_TURBOQUANT


def turboquant_quant_mode(config: Any = None) -> int:
    launch = _launch(config)
    return launch.quant_mode if launch is not None else envs.TURBOQUANT_QUANT_MODE
