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
    "COMPILE_CUSTOM_KERNELS": lambda: bool(int(os.getenv("COMPILE_CUSTOM_KERNELS", "1"))),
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
    "VERBOSE": lambda: bool(int(os.getenv("VERBOSE", "0"))),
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
    # Whether to anbale dynamic EPLB
    "DYNAMIC_EPLB": lambda: os.getenv("DYNAMIC_EPLB", "false").lower(),
    # Control the aclrtMemcpyBatchAsync compile path for KV cache offloading.
    # "1": force enable, "0": force disable, None: auto-detect from CANN headers.
    "VLLM_ASCEND_ENABLE_BATCH_MEMCPY": lambda: os.getenv("VLLM_ASCEND_ENABLE_BATCH_MEMCPY", None),
    # Emit per-layer KVPool ranged transfer audit events. Default: 0 (disabled).
    # Valid values: 0 or 1. This configuration is not sensitive.
    "VLLM_ASCEND_KVPOOL_RANGE_DEBUG": lambda: _strict_binary_env("VLLM_ASCEND_KVPOOL_RANGE_DEBUG"),
    # Override the Unified Buffer (UB) size in KB for Triton kernel tile sizing.
    # 0 (default): auto-detect from device properties, falling back to 192 KB
    # (safe for Ascend 910B/A3). Set to a positive value to override when
    # auto-detection is unavailable or for debugging UB overflow issues.
    "VLLM_ASCEND_ROPE_UB_SIZE_KB": lambda: int(os.getenv("VLLM_ASCEND_ROPE_UB_SIZE_KB") or 0),
    # Size the full-attention KV cache for the TurboQuant 4-bit layout: three
    # planes out of one page budget (packed keys, packed values, burst-aligned
    # fp32 scales) instead of two unpacked activation-dtype planes. 0 (default):
    # off. 1: on. On a hybrid model this also keeps the full-attention layers
    # out of the Mamba shared KVCacheTensor -- see
    # vllm_ascend/patch/platform/patch_mamba_config.py. The ingestion operators
    # (torch.ops.turboquant_ops.npu_turboquant_reshape_and_cache_a8 and
    # ..._reshape_scatter_aiv) exist only in an Ascend 950 build; this flag does
    # not conjure them on other hardware, and the backend falls back to
    # its PyTorch golden model when they are absent.
    "ENABLE_TURBOQUANT": lambda: bool(int(os.getenv("ENABLE_TURBOQUANT", "0"))),
    # Check every slot the TurboQuant writer is handed before the launch: that
    # each 16-token strip starts on a 16-aligned slot and is consecutive, which
    # is what lets the kernel derive a strip's page and in-page offset from its
    # first slot alone. 0 (default): off. 1: on. The values live on the device,
    # so the check costs a device-to-host copy and a synchronisation on every
    # cache write of every layer -- diagnostic only, never a serving default.
    # Also checks live write slots against request positions and block tables
    # in the TurboQuant metadata builder, before length/tiling uploads. A
    # mismatch reports its request, position and expected/actual physical slot.
    # C++ validate_slots() additionally checks the batch writer's strip layout.
    "VLLM_ASCEND_TURBOQUANT_VALIDATE_SLOTS": lambda: bool(int(os.getenv("VLLM_ASCEND_TURBOQUANT_VALIDATE_SLOTS", "0"))),
    # The codebook the TurboQuant writers quantise on and the fused decode
    # reconstructs with. 0 (default): the uniform mid-rise grid. 1: the
    # 16-level Lloyd-Max codebook of a unit Gaussian (each centroid rounded to
    # fp8 e4m3), quantised at each row's own RMS -- the writers' quant_mode 1
    # and the fused decode's DecodeUnpack::kLloydMaxLut. The two sides must
    # agree: a cache written at one quant_mode and decoded at the other
    # produces plausible-looking wrong numbers. 2: E8 with 64-row packets
    # containing UINT16 labels and embedded FP32 scales. E8 device writes use
    # the warmed device codebook search followed by native packet scatter;
    # E8 readers also accept host-packed packets.
    # TURBOQUANT_QUANT_MODE avoids core vLLM's VLLM_* environment namespace.
    # Valid values (case insensitive): 0/UNIFORM (default), 1/INT4/LM4, 2/E8.
    # Not sensitive. Keep the legacy alias for existing launchers; conflicting
    # settings are errors. Use --kv-cache-dtype auto and ENABLE_TURBOQUANT=1;
    # standalone live E8 requires registered packet scatter/decode operators
    # and TURBOQUANT_KERNEL_STAGES=scatter,decode. The optional
    # additional_config.turboquant_hybrid enables full attention with a sliding precision window.
    "TURBOQUANT_QUANT_MODE": _turboquant_quant_mode,
    "VLLM_ASCEND_TURBOQUANT_QUANT_MODE": _turboquant_quant_mode,
    # Log each TurboQuant dispatch with tensor shape, stride, dtype, device and
    # contiguity, plus phase begin/end host timing and profiler ranges outside
    # graph capture. No device synchronization. 0 (default): off. 1: on;
    # diagnostic only, not for serving. Not sensitive.
    "VLLM_ASCEND_TURBOQUANT_TRACE": lambda: _strict_binary_env("VLLM_ASCEND_TURBOQUANT_TRACE"),
    # Legacy TurboQuant settings: preserve the existing names for callers.
    # Kernel stages: none (default), all, on/off, 1/0, or comma-separated
    # rotate, quantize, scatter, gather, dequantize, reshape_and_cache, decode.
    # Not sensitive; selects custom operators in the attention dispatch path.
    "TURBOQUANT_KERNEL_STAGES": lambda: os.getenv("TURBOQUANT_KERNEL_STAGES", "none"),
    # Custom operator namespace. Default: turboquant_ops; any registered torch
    # operator namespace is valid. Not sensitive.
    "TURBOQUANT_OPS_NAMESPACE": lambda: os.getenv("TURBOQUANT_OPS_NAMESPACE", "turboquant_ops"),
    # Inference trace export. Default: 0 (disabled). 1/true/yes/on enable it
    # (case insensitive); other values disable it. Not sensitive. Diagnostic
    # only: selects the profiler for the execution device, outside capture.
    "TURBOQUANT_PROFILE": lambda: os.getenv("TURBOQUANT_PROFILE", "0").strip().lower() in {"1", "true", "yes", "on"},
    # Dense NPU attention API: auto (default), v1 or v2. Other values retain
    # automatic detection for compatibility. Not sensitive.
    "TURBOQUANT_FIA_VERSION": lambda: os.getenv("TURBOQUANT_FIA_VERSION", "auto"),
}

# end-env-vars-definition


def register_turboquant_envs(environment_variables: dict[str, Callable[[], Any]]) -> None:
    """Let core vLLM recognize the legacy mode alias when the plugin loads.

    Register only our known alias, preserving unknown-variable diagnostics for
    misspelled options. New launchers should use TURBOQUANT_QUANT_MODE instead.
    """
    name = "VLLM_ASCEND_TURBOQUANT_QUANT_MODE"
    environment_variables.setdefault(name, env_variables[name])


def __getattr__(name: str):
    # lazy evaluation of environment variables
    if name in env_variables:
        return env_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(env_variables.keys())
