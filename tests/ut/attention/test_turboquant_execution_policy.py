# SPDX-License-Identifier: Apache-2.0
"""Driver policy and graph eligibility using CPU-only registration probes."""

from types import SimpleNamespace

import pytest
import torch
from vllm.config import CompilationMode
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.attention.turboquant import ops
from vllm_ascend.device import hardware_profile
from vllm_ascend.platform import _apply_turboquant_graph_mode
from vllm_ascend.quantization.methods.kv_cache.turboquant.plan import bind_plan, validate_gqa
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.quantization.turboquant_launch import LaunchConfig


@pytest.fixture
def engine(monkeypatch):
    for name in (
        "VLLM_ASCEND_ENABLE_TURBOQUANT",
        "VLLM_ASCEND_TURBOQUANT_QUANT_MODE",
        "VLLM_ASCEND_TURBOQUANT_FALLBACK_STAGES",
        "VLLM_ASCEND_TURBOQUANT_FIA_VERSION",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(ops, "load_turboquant_extension", lambda **kwargs: True)
    monkeypatch.setattr(ops, "_is_op_registered", lambda ns, name: True)
    monkeypatch.setattr(
        hardware_profile, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda cap: True)
    )
    return SimpleNamespace(
        additional_config={},
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            get_head_size=lambda: 256,
            max_model_len=4096,
            enforce_eager=False,
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, prefill_context_parallel_size=1),
        cache_config=SimpleNamespace(cache_dtype="auto", block_size=128, enable_prefix_caching=False),
        kv_transfer_config=None,
        compilation_config=SimpleNamespace(mode=CompilationMode.VLLM_COMPILE, cudagraph_mode=CUDAGraphMode.FULL),
    )


def test_enable_only_selects_native_lm4(engine, monkeypatch):
    assert not LaunchConfig.from_env().enabled
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TURBOQUANT", "1")
    plan = bind_plan(engine)
    assert plan.gqa.codec is QuantType.TURBOQUANT_LM4
    assert {stage.value for stage in plan.ops.kernel_stages} == {"reshape_and_cache", "scatter", "decode"}


@pytest.mark.parametrize("codec", ["LM4", "E8"])
@pytest.mark.parametrize("fallback", ["", "scatter", "decode", "scatter,decode", "all", "prefill_only"])
@pytest.mark.parametrize("policy", ["full", "eager", "precision", "deferred", "sink_tail"])
def test_execution_policy(engine, monkeypatch, codec, fallback, policy):
    extra = "dequantize" if codec == "E8" else "reshape_and_cache"
    if fallback == "prefill_only":
        fallback = extra
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", codec)
    if fallback:
        monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_FALLBACK_STAGES", fallback)

    if policy == "precision":
        engine.additional_config["turboquant_hybrid"] = True
    elif policy == "sink_tail":
        engine.additional_config["turboquant_legacy_sink_tail"] = True
    elif policy == "deferred":
        engine.additional_config["turboquant_deferred_prefill_tokens"] = 1024
    elif policy == "eager":
        engine.model_config.enforce_eager = True
    validate_gqa(engine)
    plan = bind_plan(engine)
    assert plan.gqa.enabled
    expected = set() if fallback == "all" else {"scatter", "decode", extra}.difference(fallback.split(","))
    assert {stage.value for stage in plan.ops.kernel_stages} == expected
    # Worker environment changes cannot re-enable a disabled stage or change the codec.
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "invalid")
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_FALLBACK_STAGES", "invalid")
    _apply_turboquant_graph_mode(engine)
    mode = CUDAGraphMode.PIECEWISE
    if policy == "eager":
        mode = CUDAGraphMode.NONE
    elif policy in ("full", "deferred") and {"scatter", "decode"} <= expected:
        mode = CUDAGraphMode.FULL_AND_PIECEWISE
    assert engine.compilation_config.cudagraph_mode == mode


@pytest.mark.parametrize(
    "codec,missing",
    [
        ("LM4", "npu_turboquant_reshape_and_cache_a8"),
        ("LM4", "npu_turboquant_reshape_scatter_aiv"),
        ("LM4", "npu_turboquant_fused_decode"),
        ("LM4", "npu_turboquant_build_decode_tiling"),
        ("LM4", "npu_turboquant_aic_capacity"),
        ("E8", "scatter"),
        ("E8", "decode"),
        ("E8", "scratch_bytes"),
        ("E8", "dequant_packet"),
        ("E8", "decode_with_stats"),
        ("E8", "reader"),
    ],
)
def test_native_registration_required(engine, monkeypatch, codec, missing):
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", codec)
    monkeypatch.setattr(ops, "_is_op_registered", lambda ns, name: name != missing)
    if missing == "decode_with_stats":
        engine.additional_config["turboquant_hybrid"] = True
    if missing == "reader":
        engine.additional_config["turboquant_legacy_sink_tail"] = True
    with pytest.raises(ValueError, match=missing):
        validate_gqa(engine)


@pytest.mark.parametrize(
    "codec,stage",
    [
        ("LM4", "unknown"),
        ("LM4", "dequantize"),
        ("E8", "reshape_and_cache"),
        ("E8", "scatter,,decode"),
        ("LM4", "all,scatter"),
    ],
)
def test_invalid_stage(engine, monkeypatch, codec, stage):
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", codec)
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_FALLBACK_STAGES", stage)
    with pytest.raises(ValueError, match="FALLBACK_STAGES"):
        bind_plan(engine)


@pytest.mark.parametrize("flag", ["2", "01", "yes"])
def test_invalid_enable(engine, monkeypatch, flag):
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TURBOQUANT", flag)
    with pytest.raises(ValueError, match="VLLM_ASCEND_ENABLE_TURBOQUANT"):
        bind_plan(engine)


def test_platform_rejects_unavailable_native_execution(engine, monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "LM4")
    monkeypatch.setattr(
        hardware_profile, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda cap: False)
    )
    with pytest.raises(ValueError, match="Ascend 950"):
        validate_gqa(engine)
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_FALLBACK_STAGES", "all")
    validate_gqa(engine)


def test_invalid_fia_version_rejected_before_forward(engine, monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "LM4")
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_FIA_VERSION", "unsupported")
    with pytest.raises(ValueError, match="FIA_VERSION"):
        bind_plan(engine)


@pytest.mark.parametrize("codec", ["LM4", "E8"])
@pytest.mark.parametrize("fallback", ["", "scatter", "decode"])
@pytest.mark.parametrize("compiled,breakable", [(True, False), (False, True), (False, False)])
@pytest.mark.parametrize("requested", [CUDAGraphMode.FULL_DECODE_ONLY, CUDAGraphMode.FULL])
def test_decode_graph_restriction_preserves_available_splits(
    engine, monkeypatch, codec, fallback, compiled, breakable, requested
):
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", codec)
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_FALLBACK_STAGES", fallback)
    config = engine.compilation_config
    config.mode = CompilationMode.VLLM_COMPILE if compiled else CompilationMode.NONE
    config.use_breakable_cudagraph = breakable
    config.cudagraph_mode = requested
    config.pass_config = SimpleNamespace(fuse_attn_quant=True)
    bind_plan(engine)
    _apply_turboquant_graph_mode(engine)
    piecewise = compiled or breakable
    if fallback:
        expected = CUDAGraphMode.PIECEWISE if piecewise else CUDAGraphMode.NONE
    elif piecewise and requested == CUDAGraphMode.FULL:
        expected = CUDAGraphMode.FULL_AND_PIECEWISE
    else:
        expected = CUDAGraphMode.FULL_DECODE_ONLY
    assert config.cudagraph_mode == expected
    if expected.has_piecewise_cudagraphs():
        assert not config.pass_config.fuse_attn_quant
