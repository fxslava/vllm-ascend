"""Engine-local hybrid cache configuration validation."""

import logging
import sys
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend import envs
from vllm_ascend.quantization.methods.kv_cache.turboquant.gqa import (
    TurboQuantOpsConfig,
    turboquant_hybrid_enabled,
    turboquant_quant_mode,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant.plan import validate_gqa


@pytest.fixture
def clean_mode_env(monkeypatch):
    monkeypatch.delenv("TURBOQUANT_QUANT_MODE", raising=False)
    monkeypatch.delenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", raising=False)


@pytest.mark.usefixtures("clean_mode_env")
@pytest.mark.parametrize("name", ["TURBOQUANT_QUANT_MODE", "VLLM_ASCEND_TURBOQUANT_QUANT_MODE"])
@pytest.mark.parametrize(
    "value,expected", [("0", 0), ("uniform", 0), ("1", 1), ("INT4", 1), (" lm4 ", 1), ("2", 2), ("e8", 2)]
)
def test_quant_mode_aliases(monkeypatch, name, value, expected):
    monkeypatch.setenv(name, value)
    assert turboquant_quant_mode() == expected
    assert TurboQuantOpsConfig.from_env().quant_mode == expected


@pytest.mark.usefixtures("clean_mode_env")
def test_quant_mode_default_and_conflicts(monkeypatch):
    assert turboquant_quant_mode() == 0
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", "LM4")
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "1")
    assert turboquant_quant_mode() == 1
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "E8")
    with pytest.raises(ValueError, match="conflicts.*unset the legacy"):
        turboquant_quant_mode()


@pytest.mark.usefixtures("clean_mode_env")
@pytest.mark.parametrize("value", ["", "INT8", "3", "-1", "false"])
def test_quant_mode_typos_fail_instead_of_using_int4(monkeypatch, value):
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", value)
    with pytest.raises(ValueError, match="TURBOQUANT_QUANT_MODE must be"):
        TurboQuantOpsConfig.from_env()


@pytest.mark.usefixtures("clean_mode_env")
def test_plugin_registration_recognizes_only_known_legacy_mode(monkeypatch):
    registry = {}
    envs.register_turboquant_envs(registry)
    envs.register_turboquant_envs(registry)
    assert set(registry) == {"VLLM_ASCEND_TURBOQUANT_QUANT_MODE"}
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "E8")
    assert registry["VLLM_ASCEND_TURBOQUANT_QUANT_MODE"]() == 2
    assert "VLLM_ASCEND_TURBOQUANT_QUANT_MOD" not in registry
    assert not "TURBOQUANT_QUANT_MODE".startswith("VLLM_")


@pytest.mark.usefixtures("clean_mode_env")
@pytest.mark.parametrize("mode", ["LM4", "E8"])
def test_mode_selection_cannot_silently_leave_backend_disabled(monkeypatch, mode):
    monkeypatch.setenv("ENABLE_TURBOQUANT", "0")
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", mode)
    config = _engine_config()
    config.additional_config = {}
    with pytest.raises(ValueError, match="also export ENABLE_TURBOQUANT=1"):
        validate_gqa(config)


@pytest.mark.usefixtures("clean_mode_env")
@pytest.mark.parametrize("mode,hybrid", [("LM4", False), ("LM4", True), ("E8", True)])
def test_startup_logs_codebook_and_precision_activation(monkeypatch, caplog, mode, hybrid):
    monkeypatch.setenv("ENABLE_TURBOQUANT", "1")
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", mode)
    config = _engine_config()
    config.additional_config["turboquant_hybrid"] = hybrid
    config.model_config.is_hybrid = True
    with caplog.at_level(logging.INFO):
        validate_gqa(config)
    assert mode in caplog.text
    assert ("sliding precision window active" in caplog.text) == hybrid
    assert ("two E8 packet planes" in caplog.text) == (mode == "E8")
    assert not any(record.levelno >= logging.WARNING for record in caplog.records)


@pytest.mark.usefixtures("clean_mode_env")
def test_e8_live_serving_requires_packet_native_stages(monkeypatch):
    monkeypatch.setenv("ENABLE_TURBOQUANT", "1")
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", "E8")
    config = _engine_config()
    config.additional_config = {}
    with pytest.raises(ValueError, match="Standalone TurboQuant E8 requires.*scatter,decode"):
        validate_gqa(config)


@pytest.mark.usefixtures("clean_mode_env")
def test_e8_standalone_accepts_graph_mode_without_sink_tail(monkeypatch):
    monkeypatch.setenv("ENABLE_TURBOQUANT", "1")
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", "E8")
    monkeypatch.setattr(
        sys.modules["vllm_ascend.attention.turboquant_ops"],
        "turboquant_e8_standalone_supported",
        lambda config=None: True,
    )
    config = _engine_config()
    config.additional_config = {}
    config.model_config.enforce_eager = False
    validate_gqa(config)
    assert not config.model_config.enforce_eager
    assert config.additional_config == {}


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
    monkeypatch.setenv("ENABLE_TURBOQUANT", "1")
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", "E8")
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
    monkeypatch.setenv("ENABLE_TURBOQUANT", str(int(enabled)))
    validate = validate_gqa
    if enabled:
        validate(_engine_config())
    else:
        with pytest.raises(ValueError, match="requires TurboQuant attention"):
            validate(_engine_config())


@pytest.mark.parametrize("field,value", [("block_size", 256)])
def test_platform_rejects_incompatible_hybrid_layout(monkeypatch, field, value):
    monkeypatch.setenv("ENABLE_TURBOQUANT", "1")
    config = _engine_config()
    setattr(config.cache_config if field == "block_size" else config, field, value)
    with pytest.raises(ValueError, match="requires"):
        validate_gqa(config)


@pytest.mark.parametrize("field", ["decode_context_parallel_size", "prefill_context_parallel_size"])
def test_platform_rejects_sharded_hybrid_context(monkeypatch, field):
    monkeypatch.setenv("ENABLE_TURBOQUANT", "1")
    config = _engine_config()
    setattr(config.parallel_config, field, 2)
    with pytest.raises(ValueError, match="unsharded context"):
        validate_gqa(config)


def test_platform_rejects_speculation_before_metadata_build(monkeypatch):
    monkeypatch.setenv("ENABLE_TURBOQUANT", "1")
    config = _engine_config()
    config.speculative_config = SimpleNamespace(method="mtp", num_speculative_tokens=1)
    with pytest.raises(ValueError, match="speculative decoding or MTP"):
        validate_gqa(config)
