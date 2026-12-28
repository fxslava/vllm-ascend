"""Engine startup and upstream dataclass copying with Ascend TurboQuant."""

import json
from dataclasses import fields
from types import SimpleNamespace

import pytest
from vllm.config import DeviceConfig, ModelConfig, VllmConfig
from vllm.config.utils import replace

from vllm_ascend.quantization.methods.kv_cache.turboquant.plan import bind_plan, resolve_plan
from vllm_ascend.quantization.turboquant_launch import freeze_launch, resolve_launch


@pytest.fixture(autouse=True)
def clean_launch(monkeypatch):
    monkeypatch.delenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", raising=False)
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_FALLBACK_STAGES", "all")


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("method", [None, "mtp", "target_dependent_ar", "ngram"])
def test_launch_compatibility(monkeypatch, enabled, method):
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TURBOQUANT", str(int(enabled)))
    spec = None if method is None else SimpleNamespace(method=method, num_speculative_tokens=2)
    config = SimpleNamespace(additional_config={}, speculative_config=spec)
    if enabled and spec is not None:
        with pytest.raises(ValueError, match="TurboQuant.*speculative decoding.*--speculative-config"):
            freeze_launch(config)
        assert not config.additional_config
    else:
        assert freeze_launch(config).enabled is enabled
    assert config.speculative_config is spec


def test_replace_and_round_trip(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TURBOQUANT", "1")
    model = {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "num_hidden_layers": 1,
        "hidden_size": 256,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "intermediate_size": 512,
        "max_position_embeddings": 1024,
    }
    (tmp_path / "config.json").write_text(json.dumps(model))
    original = VllmConfig(
        device_config=DeviceConfig("cpu"),
        model_config=ModelConfig(model=str(tmp_path), dtype="bfloat16", enforce_eager=True),
        additional_config={"other": 1},
    )
    launch = freeze_launch(original)
    plan = bind_plan(original)
    assert set(vars(original)) <= {field.name for field in fields(VllmConfig)}
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TURBOQUANT", "0")
    copied = replace(original)
    copied.additional_config["other"] = 2
    assert original.additional_config["other"] == 1
    assert resolve_launch(copied) == launch
    assert resolve_plan(copied) == plan
    restored = replace(original, additional_config=json.loads(json.dumps(original.additional_config)))
    assert resolve_launch(restored) == launch
    assert resolve_plan(restored) == plan
    assert not freeze_launch(VllmConfig(device_config=DeviceConfig("cpu"))).enabled


def test_shared_input_and_changed_speculator(monkeypatch):
    shared = {"other": 1}
    first = SimpleNamespace(additional_config=shared)
    second = SimpleNamespace(additional_config=shared)
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TURBOQUANT", "1")
    freeze_launch(first)
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TURBOQUANT", "0")
    assert not freeze_launch(second).enabled
    assert shared == {"other": 1}
    first.speculative_config = SimpleNamespace(method="mtp")
    with pytest.raises(ValueError, match="--speculative-config"):
        freeze_launch(first)


def test_disabled_launch_survives_worker_environment(monkeypatch):
    monkeypatch.delenv("VLLM_ASCEND_ENABLE_TURBOQUANT", raising=False)
    driver = SimpleNamespace(additional_config=None)
    assert not freeze_launch(driver).enabled
    worker = SimpleNamespace(additional_config=json.loads(json.dumps(driver.additional_config)))
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "E8")
    assert not resolve_launch(worker).enabled
    assert not resolve_plan(worker).gqa.enabled
