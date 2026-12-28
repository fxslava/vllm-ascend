"""Compatibility checks for TurboQuant backend selection and graph capture."""

from collections.abc import Callable
from functools import wraps
from typing import Any

from vllm_ascend.quantization.turboquant_launch import turboquant_enabled


def validate_weight_config(vllm_config: Any) -> None:
    """Reject attention recipes that would replace the selected GQA cache implementation."""
    quant_config = getattr(vllm_config, "quant_config", None)
    if quant_config is None:
        return

    # ModelSlim resolves these recipes from the checkpoint even with --kv-cache-dtype auto.
    # Projection and MoE quantization remain independent of the attention cache.
    for flag, recipe in (
        ("enable_c8_quant", "C8"),
        ("enable_qfa_int8_quant", "QFA INT8"),
        ("enable_fa_quant", "FA quantization"),
        ("enable_indexer_quant", "indexer quantization"),
        ("enable_hif8_c8_quant", "HIF8"),
    ):
        if getattr(quant_config, flag, False) is True:
            raise ValueError(
                f"TurboQuant GQA cannot use a checkpoint with an active {recipe} attention recipe. "
                "Use a checkpoint without attention quantization or disable TurboQuant."
            )


def selects_gqa(backend_key: tuple[bool, bool, bool], selector: Any) -> bool:
    """Apply the strict GQA switch before normal platform dispatch."""
    if not turboquant_enabled():
        return False
    if backend_key != (False, False, False):
        raise NotImplementedError(
            "VLLM_ASCEND_ENABLE_TURBOQUANT=1 selects the TurboQuant GQA backend, which has no MLA, "
            f"sparse or compressed variant (use_mla, use_sparse, use_compress) = {backend_key}."
        )
    if selector.use_pcp:
        raise NotImplementedError("VLLM_ASCEND_ENABLE_TURBOQUANT=1 is incompatible with prefill context parallel.")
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
