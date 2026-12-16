# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load only device-independent policy modules without initializing the vLLM plugin."""

import sys
from pathlib import Path
from types import ModuleType

package = ModuleType("vllm_ascend")
package.__path__ = [str(Path(__file__).resolve().parents[2] / "vllm_ascend")]
previous = set(sys.modules)
standalone = "vllm_ascend" not in previous
if standalone:
    sys.modules["vllm_ascend"] = package
try:
    from vllm_ascend.attention import turboquant_config, turboquant_layout
    from vllm_ascend.attention.turboquant_codec import TurboQuantEmulator
    from vllm_ascend.attention.turboquant_layout import turboquant_page_size_bytes
    from vllm_ascend.turboquant.plan import GQACodec, Retention, bind_plan, resolve_plan, runtime_plan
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
    "resolve_plan",
    "runtime_plan",
    "turboquant_config",
    "turboquant_layout",
    "turboquant_page_size_bytes",
]
