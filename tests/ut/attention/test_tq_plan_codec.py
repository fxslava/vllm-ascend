import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.quantization.methods.kv_cache.turboquant.codec import TurboQuantEmulator
from vllm_ascend.quantization.methods.kv_cache.turboquant.plan import bind_plan, resolve_plan
from vllm_ascend.quantization.quant_type import QuantType


def test_frozen_plan_codec():
    config = SimpleNamespace(additional_config={})
    with patch.dict(
        os.environ, {"VLLM_ASCEND_ENABLE_TURBOQUANT": "1", "VLLM_ASCEND_TURBOQUANT_QUANT_MODE": "LM4"}, clear=True
    ):
        plan = bind_plan(config)
    assert resolve_plan(config) is plan
    assert plan.gqa.enabled and plan.gqa.codec is QuantType.TURBOQUANT_LM4
    codec = TurboQuantEmulator(256, torch.device("cpu"), plan=plan)
    assert codec.plan is plan
    x = torch.randn(2, 256, generator=torch.Generator().manual_seed(1))
    packed, scales = codec.encode(x)
    assert packed.shape == (2, 128)
    assert (codec.decode(packed, scales) - x).square().mean() < 0.1


@pytest.mark.parametrize("legacy", [False, True])
def test_engine_retention_controls_metadata(legacy):
    config = SimpleNamespace(additional_config={"turboquant_legacy_sink_tail": legacy})
    with patch.dict(
        os.environ, {"VLLM_ASCEND_ENABLE_TURBOQUANT": "1", "VLLM_ASCEND_TURBOQUANT_QUANT_MODE": "LM4"}, clear=True
    ):
        plan = bind_plan(config)
    config.additional_config.pop("turboquant_legacy_sink_tail")
    with patch.dict(os.environ, {"VLLM_ASCEND_TURBOQUANT_QUANT_MODE": "invalid"}, clear=True):
        assert resolve_plan(config) is plan
        plan.validate_dispatch(precision=False, sink_tail=legacy)
        with pytest.raises(ValueError, match="retention policy"):
            plan.validate_dispatch(precision=True, sink_tail=legacy)
        assert TurboQuantEmulator(256, torch.device("cpu"), plan=plan).codec is QuantType.TURBOQUANT_LM4


def test_conflicting_cache_modes():
    config = SimpleNamespace(cache_config=SimpleNamespace(cache_dtype="turboquant_4bit_nc"))
    with (
        patch.dict(os.environ, {"VLLM_ASCEND_ENABLE_TURBOQUANT": "1"}, clear=True),
        pytest.raises(ValueError, match="cache-dtype auto"),
    ):
        bind_plan(config)
