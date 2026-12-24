"""Verify that deferred BF16 storage is a bounded per-worker fixed allocation."""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.quantization.methods.kv_cache.turboquant.capacity import CacheCapacityPlan, DeferredPrefillGeometry
from vllm_ascend.quantization.methods.kv_cache.turboquant.plan import bind_plan, resolve_plan, validate_gqa


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setenv("ENABLE_TURBOQUANT", "1")
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", "LM4")
    monkeypatch.delenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", raising=False)
    monkeypatch.setenv("TURBOQUANT_KERNEL_STAGES", "none")
    return SimpleNamespace(
        additional_config={},
        model_config=SimpleNamespace(dtype=torch.bfloat16, get_head_size=lambda: 256),
        cache_config=SimpleNamespace(cache_dtype="auto", block_size=128, enable_prefix_caching=False),
        parallel_config=SimpleNamespace(),
        attention_config=SimpleNamespace(),
        kv_transfer_config=None,
    )


@pytest.mark.parametrize("budget", [True, -1, 0.5, "4096", None])
def test_deferred_budget_is_strict(engine, budget):
    engine.additional_config["turboquant_deferred_prefill_bytes"] = budget
    with pytest.raises(ValueError, match="nonnegative integer"):
        validate_gqa(engine)


@pytest.mark.parametrize("window", [False, True])
def test_deferred_budget_is_bound_per_engine(engine, window):
    assert resolve_plan(engine).deferred_prefill_bytes == 0
    engine.additional_config.update(turboquant_deferred_prefill_bytes=2**24, turboquant_hybrid=window)
    validate_gqa(engine)
    bind_plan(engine)
    engine.additional_config["turboquant_deferred_prefill_bytes"] = 0
    assert resolve_plan(engine).deferred_prefill_bytes == 2**24


@pytest.mark.parametrize(
    "section,key,value,error",
    [
        ("cache_config", "enable_prefix_caching", True, "prefix-caching"),
        ("cache_config", "num_gpu_blocks_override", 42, "block count override"),
        ("attention_config", "hisparse_config", {}, "HiSparse"),
        ("parallel_config", "enable_dbo", True, "DBO"),
        ("parallel_config", "decode_context_parallel_size", 2, "unsharded"),
        ("parallel_config", "prefill_context_parallel_size", 2, "unsharded"),
        ("model_config", "dtype", torch.float16, "bfloat16"),
    ],
)
def test_deferred_rejects_incompatible_engines(engine, section, key, value, error):
    engine.additional_config["turboquant_deferred_prefill_bytes"] = 2**24
    setattr(getattr(engine, section), key, value)
    with pytest.raises(ValueError, match=error):
        validate_gqa(engine)


def test_deferred_requires_supported_policy(engine, monkeypatch):
    engine.additional_config["turboquant_deferred_prefill_bytes"] = 2**24
    engine.additional_config["turboquant_legacy_sink_tail"] = True
    with pytest.raises(ValueError, match="sliding precision"):
        validate_gqa(engine)
    engine.additional_config.pop("turboquant_legacy_sink_tail")
    engine.additional_config["swa_sink_prefill"] = {"enabled": True, "mode": "visibility"}
    with pytest.raises(ValueError, match="sliding precision"):
        validate_gqa(engine)
    engine.additional_config.pop("swa_sink_prefill")
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", "UNIFORM")
    with pytest.raises(ValueError, match="LM4 or E8"):
        validate_gqa(engine)


def packed(heads=4, head_size=256):
    return SimpleNamespace(
        page_size_bytes=2**22,
        physical_page_size_bytes=2**17,
        dtype=torch.bfloat16,
        head_size=head_size,
        num_kv_heads=heads,
    )


@pytest.mark.parametrize("layers,heads,size,raw_bytes", [(16, 4, 256, 65536), (3, 2, 128, 3072)])
def test_budget_uses_rank_local_attention_geometry(layers, heads, size, raw_bytes):
    specs = {f"layer_{index}": packed(heads, size) for index in range(layers)}
    attention = SimpleNamespace(layer_names=list(specs), kv_cache_spec=SimpleNamespace(kv_cache_specs=specs))
    state = SimpleNamespace(page_size_bytes=2**22, shapes=((4,),), dtypes=(torch.float32,))
    groups = [attention, SimpleNamespace(layer_names=["recurrent"], kv_cache_spec=state)]
    page_bytes = 128 * (raw_bytes + 8)
    baseline = CacheCapacityPlan.from_groups(groups, 3, None)
    plan = CacheCapacityPlan.from_groups(groups, 3, None, deferred_prefill_bytes=4 * page_bytes - 1)
    assert baseline.deferred is None and plan.deferred.layer_names == tuple(specs)
    assert plan.deferred.bytes_per_token == raw_bytes
    assert plan.deferred.num_pages == 3
    assert plan.fixed_bytes == plan.deferred.nbytes == 3 * page_bytes
    assert plan.private == baseline.private
    assert plan.scheduler_bytes_per_block == baseline.scheduler_bytes_per_block
    assert plan.physical_bytes_per_block == baseline.physical_bytes_per_block
    available = plan.allocation_bytes(11)
    assert plan.scheduler_budget(available) == 11 * baseline.scheduler_bytes_per_block
    with pytest.raises(ValueError, match="one page"):
        CacheCapacityPlan.from_groups(groups, 3, None, deferred_prefill_bytes=page_bytes - 1)


def test_deferred_rejects_inconsistent_groups():
    groups = [SimpleNamespace(layer_names=[name], kv_cache_spec=packed()) for name in ("a", "b")]
    with pytest.raises(ValueError, match="single TurboQuant"):
        DeferredPrefillGeometry.from_groups(groups, 2**24)
    mixed = SimpleNamespace(kv_cache_specs={"a": packed(), "b": packed(heads=2)})
    with pytest.raises(ValueError, match="homogeneous"):
        DeferredPrefillGeometry.from_groups([SimpleNamespace(layer_names=["a", "b"], kv_cache_spec=mixed)], 2**24)
