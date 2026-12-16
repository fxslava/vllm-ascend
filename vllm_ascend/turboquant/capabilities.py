# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Selector and capture gates. Operator availability remains a live probe."""

from collections.abc import Callable
from functools import wraps
from typing import Any

from vllm_ascend.turboquant.config import turboquant_enabled


def selects_gqa(backend_key: tuple[bool, bool, bool], selector: Any) -> bool:
    """Apply the strict GQA switch before normal platform dispatch."""
    if not turboquant_enabled():
        return False
    if backend_key != (False, False, False):
        raise NotImplementedError(
            "ENABLE_TURBOQUANT=1 selects the TurboQuant GQA backend, which has no MLA, "
            f"sparse or compressed variant (use_mla, use_sparse, use_compress) = {backend_key}."
        )
    if selector.use_pcp:
        raise NotImplementedError("ENABLE_TURBOQUANT=1 is incompatible with prefill context parallel.")
    return True


def supports_decode_capture(uses_exact_cache: bool, probe: Callable[[], bool]) -> bool:
    """Exact rings require eager attention. Avoid loading extensions for those specs."""
    return not uses_exact_cache and probe()


def engine_aware_selector(cached: Any) -> Any:
    """Bypass only GQA calls, without evicting other engines' cached backends."""
    if getattr(cached, "_ascend_engine_aware", False):
        return cached
    uncached = cached.__wrapped__

    @wraps(uncached)
    def select(*args, **kwargs):
        return (uncached if turboquant_enabled() else cached)(*args, **kwargs)

    select.cache_clear = cached.cache_clear
    select.cache_info = cached.cache_info
    select.cache_parameters = cached.cache_parameters
    select._ascend_engine_aware = True
    return select
