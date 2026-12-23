#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# This file is mainly Adapted from vllm-project/vllm/vllm/envs.py
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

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


# The begin-* and end* here are used by the documentation generator
# to extract the used env vars.

# begin-env-vars-definition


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
    # max compile thread number for package building. Usually, it is set to
    # the number of CPU cores. If not set, the default value is None, which
    # means all number of CPU cores will be used.
    "MAX_JOBS": lambda: os.getenv("MAX_JOBS", None),
    # The build type of the package. It can be one of the following values:
    # Release, Debug, RelWithDebugInfo. If not set, the default value is Release.
    "CMAKE_BUILD_TYPE": lambda: os.getenv("CMAKE_BUILD_TYPE"),
    # Whether to compile custom kernels. If not set, the default value is True.
    # If set to False, the custom kernels will not be compiled.
    # This configuration option should only be set to False when running UT
    # scenarios in an environment without an NPU. Do not set it to False in
    # other scenarios.
    "COMPILE_CUSTOM_KERNELS": lambda: _bool_env("COMPILE_CUSTOM_KERNELS", True),
    # The CXX compiler used for compiling the package. If not set, the default
    # value is None, which means the system default CXX compiler will be used.
    "CXX_COMPILER": lambda: os.getenv("CXX_COMPILER", None),
    # The C compiler used for compiling the package. If not set, the default
    # value is None, which means the system default C compiler will be used.
    "C_COMPILER": lambda: os.getenv("C_COMPILER", None),
    # The version of the Ascend chip. It's used for package building.
    # If not set, we will query chip info through `npu-smi`.
    # Please make sure that the version is correct.
    "SOC_VERSION": lambda: os.getenv("SOC_VERSION", None),
    # If set, vllm-ascend will print verbose logs during compilation
    "VERBOSE": lambda: _bool_env("VERBOSE", False),
    # The home path for CANN toolkit. If not set, the default value is
    # /usr/local/Ascend/ascend-toolkit/latest
    "ASCEND_HOME_PATH": lambda: os.getenv("ASCEND_HOME_PATH", None),
    # The path for HCCL library, it's used by pyhccl communicator backend. If
    # not set, the default value is libhccl.so.
    "HCCL_SO_PATH": lambda: os.getenv("HCCL_SO_PATH", None),
    # The version of vllm is installed. This value is used for developers who
    # installed vllm from source locally. In this case, the version of vllm is
    # usually changed. For example, if the version of vllm is "0.9.0", but when
    # it's installed from source, the version of vllm is usually set to "0.9.1".
    # In this case, developers need to set this value to "0.9.0" to make sure
    # that the correct package is installed.
    "VLLM_VERSION": lambda: os.getenv("VLLM_VERSION", None),
    # Control the aclrtMemcpyBatchAsync compile path for KV cache offloading.
    # "1": force enable, "0": force disable, None: auto-detect from CANN headers.
    "VLLM_ASCEND_ENABLE_BATCH_MEMCPY": lambda: os.getenv("VLLM_ASCEND_ENABLE_BATCH_MEMCPY", None),
    # TurboQuant settings are non-sensitive. Set 1 to enable GQA compression (default 0).
    "ENABLE_TURBOQUANT": lambda: os.getenv("ENABLE_TURBOQUANT", "0") == "1",
    # Set 1 to check cache slot bounds during debugging (default 0).
    "VLLM_ASCEND_TURBOQUANT_VALIDATE_SLOTS": lambda: bool(int(os.getenv("VLLM_ASCEND_TURBOQUANT_VALIDATE_SLOTS", "0"))),
    # Select 0/UNIFORM (default), 1/INT4/LM4 or 2/E8. The legacy alias must agree if set.
    "TURBOQUANT_QUANT_MODE": _turboquant_quant_mode,
    "VLLM_ASCEND_TURBOQUANT_QUANT_MODE": _turboquant_quant_mode,
    # Enable diagnostic tracing with 1 (default 0).
    "VLLM_ASCEND_TURBOQUANT_TRACE": lambda: _strict_binary_env("VLLM_ASCEND_TURBOQUANT_TRACE"),
    # Choose native stages as a comma-separated list or none (default) for reference execution.
    "TURBOQUANT_KERNEL_STAGES": lambda: os.getenv("TURBOQUANT_KERNEL_STAGES", "none"),
    # Registered torch.ops namespace for native kernels (default turboquant_ops).
    "TURBOQUANT_OPS_NAMESPACE": lambda: os.getenv("TURBOQUANT_OPS_NAMESPACE", "turboquant_ops"),
    # Enable profiling with 1, true, yes or on (default 0).
    "TURBOQUANT_PROFILE": lambda: os.getenv("TURBOQUANT_PROFILE", "0").strip().lower() in {"1", "true", "yes", "on"},
    # Non-sensitive worker diagnostics. Enable bounded prefill profiling with or without TurboQuant with 1 (default 0).
    "VLLM_ASCEND_TURBOQUANT_PROFILE_PREFILL": lambda: _strict_binary_env("VLLM_ASCEND_TURBOQUANT_PROFILE_PREFILL"),
    # Writable local directory (default ./turboquant_traces). Traces can contain model metadata.
    "VLLM_ASCEND_TURBOQUANT_PROFILE_DIR": lambda: os.getenv(
        "VLLM_ASCEND_TURBOQUANT_PROFILE_DIR", "./turboquant_traces"
    ),
    # Maximum captured scheduler steps per worker (positive integer, default 1).
    "VLLM_ASCEND_TURBOQUANT_PROFILE_MAX_CAPTURES": lambda: int(
        os.getenv("VLLM_ASCEND_TURBOQUANT_PROFILE_MAX_CAPTURES", "1")
    ),
    # Minimum scheduled tokens in a single-request prefill chunk (integer >= 2, default 2).
    "VLLM_ASCEND_TURBOQUANT_PROFILE_MIN_TOKENS": lambda: int(
        os.getenv("VLLM_ASCEND_TURBOQUANT_PROFILE_MIN_TOKENS", "2")
    ),
    # Select fused attention API v1 or v2, or auto (default) for runtime detection.
    "TURBOQUANT_FIA_VERSION": lambda: os.getenv("TURBOQUANT_FIA_VERSION", "auto"),
}

# end-env-vars-definition


def register_turboquant_envs(environment_variables: dict[str, Callable[[], Any]]) -> None:
    """Register the legacy mode alias and bounded worker profiling controls."""
    for name, handler in env_variables.items():
        if name == "VLLM_ASCEND_TURBOQUANT_QUANT_MODE" or name.startswith("VLLM_ASCEND_TURBOQUANT_PROFILE_"):
            environment_variables.setdefault(name, handler)


def __getattr__(name: str):
    # lazy evaluation of environment variables
    if name in env_variables:
        return env_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(env_variables.keys())
