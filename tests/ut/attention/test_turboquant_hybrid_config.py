"""Engine-local hybrid cache configuration validation."""

import logging
import sys
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend import envs
from vllm_ascend.attention.turboquant import ops as turboquant_ops
from vllm_ascend.quantization.methods.kv_cache.turboquant.gqa import (
    TurboQuantOpsConfig,
    turboquant_hybrid_enabled,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant.plan import validate_gqa
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.quantization.turboquant_launch import turboquant_enabled


@pytest.fixture
def clean_mode_env(monkeypatch):
    monkeypatch.delenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", raising=False)


@pytest.mark.parametrize(
    "value,expected",
    [
        ("1", QuantType.TURBOQUANT_LM4),
        (" lm4 ", QuantType.TURBOQUANT_LM4),
        ("2", QuantType.TURBOQUANT_E8),
        ("e8", QuantType.TURBOQUANT_E8),
    ],
)
def test_quant_mode_aliases(monkeypatch, value, expected):
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", value)
    assert turboquant_enabled()
    assert TurboQuantOpsConfig.from_env().codec == expected


@pytest.mark.usefixtures("clean_mode_env")
def test_default_lm4_does_not_enable_turboquant(monkeypatch):
    monkeypatch.delenv("VLLM_ASCEND_ENABLE_TURBOQUANT", raising=False)
    assert not turboquant_enabled()
    assert TurboQuantOpsConfig.from_env().codec is QuantType.TURBOQUANT_LM4
    assert envs.VLLM_ASCEND_TURBOQUANT_QUANT_MODE is None
    config = _engine_config()
    config.additional_config = {}
    validate_gqa(config)


@pytest.mark.parametrize("value", ["", "INT8", "3", "-1", "false", "0", "uniform", "INT4"])
def test_invalid_or_retired_codec_is_rejected(monkeypatch, value):
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", value)
    with pytest.raises(ValueError, match="VLLM_ASCEND_TURBOQUANT_QUANT_MODE must be"):
        TurboQuantOpsConfig.from_env()


@pytest.mark.usefixtures("clean_mode_env")
def test_plugin_registration_recognizes_prefixed_mode(monkeypatch):
    registry = {}
    envs.register_turboquant_envs(registry)
    envs.register_turboquant_envs(registry)
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "E8")
    assert set(registry) == {name for name in envs.env_variables if "TURBOQUANT" in name}
    assert registry["VLLM_ASCEND_TURBOQUANT_QUANT_MODE"]() == "E8"
    assert "VLLM_ASCEND_TURBOQUANT_QUANT_MOD" not in registry


@pytest.mark.usefixtures("clean_mode_env")
@pytest.mark.parametrize("mode", ["LM4", "E8"])
def test_mode_selection_cannot_silently_leave_backend_disabled(monkeypatch, mode):
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TURBOQUANT", "0")
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", mode)
    config = _engine_config()
    config.additional_config = {}
    with pytest.raises(ValueError, match="VLLM_ASCEND_ENABLE_TURBOQUANT=0 conflicts"):
        validate_gqa(config)


@pytest.mark.usefixtures("clean_mode_env")
@pytest.mark.parametrize("mode,hybrid", [("LM4", False), ("LM4", True), ("E8", True)])
def test_startup_logs_codebook_and_precision_activation(monkeypatch, caplog, mode, hybrid):
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TURBOQUANT", "1")
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", mode)
    config = _engine_config()
    config.additional_config["turboquant_hybrid"] = hybrid
    config.model_config.is_hybrid = True
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_FALLBACK_STAGES", "all")
    with caplog.at_level(logging.INFO):
        validate_gqa(config)
    assert mode in caplog.text
    assert ("sliding precision window active" in caplog.text) == hybrid
    assert ("two E8 packet planes" in caplog.text) == (mode == "E8")
    assert not any(record.levelno >= logging.WARNING for record in caplog.records)


@pytest.mark.usefixtures("clean_mode_env")
def test_e8_scatter_fallback_still_requires_native_decode(monkeypatch, standalone_e8):
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_FALLBACK_STAGES", "scatter")
    monkeypatch.setattr(turboquant_ops, "_TURBOQUANT_EXTENSION_LOADED", True)
    monkeypatch.setattr(turboquant_ops, "_is_op_registered", lambda namespace, name: name != "decode")
    with pytest.raises(ValueError, match="turboquant_e8_ops::decode"):
        validate_gqa(standalone_e8)


@pytest.fixture
def standalone_e8(monkeypatch, clean_mode_env):
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TURBOQUANT", "1")
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "E8")
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_FALLBACK_STAGES", "")
    monkeypatch.setattr(
        "vllm_ascend.device.hardware_profile.get_current_hardware_profile",
        lambda: SimpleNamespace(supports=lambda cap: True),
    )
    monkeypatch.setattr(turboquant_ops, "_TURBOQUANT_EXTENSION_LOADED", None)
    config = _engine_config()
    config.additional_config = {}
    return config


def test_e8_standalone_accepts_graph_mode_without_sink_tail(monkeypatch, standalone_e8):
    monkeypatch.setattr(turboquant_ops, "_TURBOQUANT_EXTENSION_LOADED", True)
    monkeypatch.setattr(turboquant_ops, "_is_op_registered", lambda namespace, name: True)
    standalone_e8.model_config.enforce_eager = False
    validate_gqa(standalone_e8)
    assert not standalone_e8.model_config.enforce_eager
    assert standalone_e8.additional_config == {}


@pytest.mark.parametrize(
    "failure,message",
    [
        (ModuleNotFoundError("missing", name="vllm_ascend.vllm_ascend_C"), "native extension is missing"),
        (ImportError("libvllm_ascend_turboquant_e8.so: cannot open shared object file"), "shared library is missing"),
        (ImportError("undefined symbol: bad_abi"), "native extension import failed"),
    ],
)
def test_required_import_explains_failure_and_retries_negative_probe(monkeypatch, standalone_e8, failure, message):
    def fail(name):
        raise failure

    monkeypatch.setattr(turboquant_ops, "importlib", SimpleNamespace(import_module=fail))
    assert not turboquant_ops.load_turboquant_extension()
    with pytest.raises(ValueError, match=message) as exc:
        validate_gqa(standalone_e8)
    assert exc.value.__cause__ is failure
    assert str(failure) in str(exc.value)


def test_e8_reports_all_missing_registrations_and_extension_origin(monkeypatch, standalone_e8):
    monkeypatch.setattr(turboquant_ops, "_TURBOQUANT_EXTENSION_LOADED", True)
    monkeypatch.setitem(sys.modules, "vllm_ascend.vllm_ascend_C", SimpleNamespace(__file__="/old/baseline.so"))
    monkeypatch.setattr(turboquant_ops, "_is_op_registered", lambda ns, name: name == "scatter")
    with pytest.raises(ValueError, match="missing operators in /old/baseline.so") as exc:
        validate_gqa(standalone_e8)
    assert "turboquant_e8_ops::decode" in str(exc.value)
    assert "turboquant_e8_ops::scratch_bytes" in str(exc.value)
    assert "turboquant_ops::npu_turboquant_aic_capacity" in str(exc.value)
    assert "turboquant_e8_ops::scatter" not in str(exc.value)


def test_e8_requires_capacity_from_lm4_namespace(monkeypatch, standalone_e8):
    monkeypatch.setattr(turboquant_ops, "_TURBOQUANT_EXTENSION_LOADED", True)
    monkeypatch.setattr(turboquant_ops, "_is_op_registered", lambda ns, name: name != "npu_turboquant_aic_capacity")
    with pytest.raises(ValueError, match="turboquant_ops::npu_turboquant_aic_capacity"):
        validate_gqa(standalone_e8)


@pytest.mark.usefixtures("clean_mode_env")
@pytest.mark.parametrize(
    "field,value,match",
    [
        ("dtype", torch.float16, "BF16 model"),
        ("head_size", 128, "D=256"),
        ("speculative_config", SimpleNamespace(method="mtp"), "speculative decoding or MTP"),
        ("cache_dtype", "fp8", "kv-cache-dtype auto"),
    ],
)
def test_e8_rejects_incompatible_serving_flags(monkeypatch, field, value, match):
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TURBOQUANT", "1")
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "E8")
    config = _engine_config()
    if field == "head_size":
        config.model_config.get_head_size = lambda: value
    else:
        target = config.model_config if field == "dtype" else config.cache_config if field == "cache_dtype" else config
        setattr(target, field, value)
    with pytest.raises(ValueError, match=match):
        validate_gqa(config)


@pytest.mark.parametrize("additional_config", [None, {}, {"turboquant_hybrid": False}])
def test_hybrid_is_opt_in(additional_config):
    assert not turboquant_hybrid_enabled(SimpleNamespace(additional_config=additional_config))


def test_hybrid_configuration_is_engine_local():
    enabled = SimpleNamespace(additional_config={"turboquant_hybrid": True})
    disabled = SimpleNamespace(additional_config={})
    assert turboquant_hybrid_enabled(enabled)
    assert not turboquant_hybrid_enabled(disabled)
    assert disabled.additional_config == {}


@pytest.mark.parametrize("value", ["true", "false", 0, 1, {}, None])
def test_hybrid_rejects_ambiguous_configuration(value):
    with pytest.raises(TypeError, match="must be a boolean"):
        turboquant_hybrid_enabled(SimpleNamespace(additional_config={"turboquant_hybrid": value}))


def test_hybrid_rejects_non_mapping_additional_config():
    with pytest.raises(TypeError, match="must be a dictionary"):
        turboquant_hybrid_enabled(SimpleNamespace(additional_config=[]))


def _engine_config():
    return SimpleNamespace(
        additional_config={"turboquant_hybrid": True},
        use_v2_model_runner=False,
        model_config=SimpleNamespace(
            get_head_size=lambda: 256, dtype=torch.bfloat16, use_mla=False, max_model_len=4096
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, prefill_context_parallel_size=1),
        cache_config=SimpleNamespace(block_size=128),
        kv_transfer_config=None,
    )


@pytest.mark.parametrize("enabled", [False, True])
def test_platform_validates_hybrid_backend_selection(monkeypatch, enabled):
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TURBOQUANT", str(int(enabled)))
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_FALLBACK_STAGES", "all")
    validate = validate_gqa
    if enabled:
        validate(_engine_config())
    else:
        with pytest.raises(ValueError, match="requires TurboQuant attention"):
            validate(_engine_config())


@pytest.mark.parametrize("field,value", [("block_size", 256)])
def test_platform_rejects_incompatible_hybrid_layout(monkeypatch, field, value):
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TURBOQUANT", "1")
    config = _engine_config()
    setattr(config.cache_config if field == "block_size" else config, field, value)
    with pytest.raises(ValueError, match="requires"):
        validate_gqa(config)


@pytest.mark.parametrize("field", ["decode_context_parallel_size", "prefill_context_parallel_size"])
def test_platform_rejects_sharded_hybrid_context(monkeypatch, field):
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TURBOQUANT", "1")
    config = _engine_config()
    setattr(config.parallel_config, field, 2)
    with pytest.raises(ValueError, match="unsharded context"):
        validate_gqa(config)


def test_platform_rejects_speculation_before_metadata_build(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TURBOQUANT", "1")
    config = _engine_config()
    config.speculative_config = SimpleNamespace(method="mtp", num_speculative_tokens=1)
    with pytest.raises(ValueError, match="speculative decoding or MTP"):
        validate_gqa(config)
