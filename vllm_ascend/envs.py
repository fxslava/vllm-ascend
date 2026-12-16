import os
from collections.abc import Callable
from typing import Any


def _bool_env(name: str, default: bool) -> bool:
    """Parse a boolean environment variable as ``1`` or ``0``.

    Only ``1`` and ``0`` are accepted (surrounding whitespace is ignored).
    Unset or empty values fall back to ``default``, which keeps
    ``export VAR=`` from crashing. Any other value raises ValueError naming the
    variable, instead of failing inside ``int()`` with an opaque message.
    """
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    value = raw.strip()
    if value == "1":
        return True
    if value == "0":
        return False
    raise ValueError(f"Invalid value for environment variable {name}: {raw!r}. Expected '0' or '1'.")


def _strict_binary_env(name: str, default: str = "0") -> bool:
    value = os.getenv(name, default)
    if value not in {"0", "1"}:
        raise ValueError(f"{name} must be either '0' or '1', got {value!r}")
    return value == "1"


def _turboquant_quant_mode() -> int:
    """Resolve the serving spelling and its legacy alias without hiding conflicts."""
    modes = {"0": 0, "UNIFORM": 0, "1": 1, "INT4": 1, "LM4": 1, "2": 2, "E8": 2}
    selected = None
    for name in ("TURBOQUANT_QUANT_MODE", "VLLM_ASCEND_TURBOQUANT_QUANT_MODE"):
        raw = os.getenv(name)
        if raw is None:
            continue
        mode = modes.get(raw.strip().upper())
        if mode is None:
            raise ValueError(f"{name} must be 0/UNIFORM, 1/INT4/LM4, or 2/E8, got {raw!r}")
        if selected is not None and mode != selected:
            raise ValueError(
                "TURBOQUANT_QUANT_MODE conflicts with VLLM_ASCEND_TURBOQUANT_QUANT_MODE; "
                "unset the legacy variable and select one codebook"
            )
        selected = mode
    return 0 if selected is None else selected


env_variables: dict[str, Callable[[], Any]] = {
    "MAX_JOBS": lambda: os.getenv("MAX_JOBS", None),
    "CMAKE_BUILD_TYPE": lambda: os.getenv("CMAKE_BUILD_TYPE"),
    "COMPILE_CUSTOM_KERNELS": lambda: _bool_env("COMPILE_CUSTOM_KERNELS", True),
    "CXX_COMPILER": lambda: os.getenv("CXX_COMPILER", None),
    "C_COMPILER": lambda: os.getenv("C_COMPILER", None),
    "SOC_VERSION": lambda: os.getenv("SOC_VERSION", None),
    "VERBOSE": lambda: _bool_env("VERBOSE", False),
    "ASCEND_HOME_PATH": lambda: os.getenv("ASCEND_HOME_PATH", None),
    "HCCL_SO_PATH": lambda: os.getenv("HCCL_SO_PATH", None),
    "VLLM_VERSION": lambda: os.getenv("VLLM_VERSION", None),
    "VLLM_ASCEND_ENABLE_BATCH_MEMCPY": lambda: os.getenv("VLLM_ASCEND_ENABLE_BATCH_MEMCPY", None),
    "ENABLE_TURBOQUANT": lambda: os.getenv("ENABLE_TURBOQUANT", "0") == "1",
    "VLLM_ASCEND_TURBOQUANT_VALIDATE_SLOTS": lambda: bool(int(os.getenv("VLLM_ASCEND_TURBOQUANT_VALIDATE_SLOTS", "0"))),
    "TURBOQUANT_QUANT_MODE": _turboquant_quant_mode,
    "VLLM_ASCEND_TURBOQUANT_QUANT_MODE": _turboquant_quant_mode,
    "VLLM_ASCEND_TURBOQUANT_TRACE": lambda: _strict_binary_env("VLLM_ASCEND_TURBOQUANT_TRACE"),
    "TURBOQUANT_KERNEL_STAGES": lambda: os.getenv("TURBOQUANT_KERNEL_STAGES", "none"),
    "TURBOQUANT_OPS_NAMESPACE": lambda: os.getenv("TURBOQUANT_OPS_NAMESPACE", "turboquant_ops"),
    "TURBOQUANT_PROFILE": lambda: os.getenv("TURBOQUANT_PROFILE", "0").strip().lower() in {"1", "true", "yes", "on"},
    "TURBOQUANT_FIA_VERSION": lambda: os.getenv("TURBOQUANT_FIA_VERSION", "auto"),
}


def register_turboquant_envs(environment_variables: dict[str, Callable[[], Any]]) -> None:
    """Let core vLLM recognize the legacy mode alias when the plugin loads.

    Register only our known alias, preserving unknown-variable diagnostics for
    misspelled options. New launchers should use TURBOQUANT_QUANT_MODE instead.
    """
    name = "VLLM_ASCEND_TURBOQUANT_QUANT_MODE"
    environment_variables.setdefault(name, env_variables[name])


def __getattr__(name: str):
    if name in env_variables:
        return env_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(env_variables.keys())
