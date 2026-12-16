# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load only device-independent policy modules without initializing the vLLM plugin."""

import sys
from pathlib import Path
from types import ModuleType

root = Path(__file__).resolve().parents[2]
previous = set(sys.modules)
standalone = "vllm_ascend" not in previous
if standalone:
    for name in ("vllm_ascend", "vllm_ascend.quantization.methods", "vllm_ascend.quantization.methods.kv_cache"):
        package = ModuleType(name)
        package.__path__ = [str(root.joinpath(*name.split(".")))]
        sys.modules[name] = package
try:
    from vllm_ascend.quantization.methods.kv_cache.turboquant import e8, reference_cache
    from vllm_ascend.quantization.methods.kv_cache.turboquant import gqa as turboquant_config
    from vllm_ascend.quantization.methods.kv_cache.turboquant import layout as turboquant_layout
    from vllm_ascend.quantization.methods.kv_cache.turboquant.codec import TurboQuantEmulator
    from vllm_ascend.quantization.methods.kv_cache.turboquant.layout import turboquant_page_size_bytes
    from vllm_ascend.quantization.methods.kv_cache.turboquant.plan import (
        GQACodec,
        Retention,
        bind_plan,
        resolve_plan,
        runtime_plan,
    )
finally:
    if standalone:
        for name in set(sys.modules) - previous:
            if name == "vllm_ascend" or name.startswith("vllm_ascend."):
                del sys.modules[name]

del previous

__all__ = [
    "GQACodec",
    "Retention",
    "TurboQuantEmulator",
    "bind_plan",
    "e8",
    "reference_cache",
    "resolve_plan",
    "runtime_plan",
    "turboquant_config",
    "turboquant_layout",
    "turboquant_page_size_bytes",
]
