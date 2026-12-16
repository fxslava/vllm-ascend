# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.attention.turboquant_codec import TurboQuantEmulator
from vllm_ascend.turboquant.plan import GQACodec, bind_plan, resolve_plan


@pytest.mark.parametrize("mode", ["UNIFORM", "LM4"])
def test_frozen_plan_codec(mode):
    config = SimpleNamespace(additional_config={})
    with patch.dict(os.environ, {"ENABLE_TURBOQUANT": "1", "TURBOQUANT_QUANT_MODE": mode}, clear=True):
        plan = bind_plan(config)
    assert resolve_plan(config) is plan
    assert plan.gqa.enabled and plan.gqa.codec == GQACodec[mode]
    codec = TurboQuantEmulator(256, torch.device("cpu"), plan=plan)
    x = torch.randn(2, 256, generator=torch.Generator().manual_seed(1))
    packed, scales = codec.encode(x)
    assert packed.shape == (2, 128)
    assert (codec.decode(packed, scales) - x).square().mean() < 0.1


def test_conflicting_cache_modes():
    config = SimpleNamespace(cache_config=SimpleNamespace(cache_dtype="turboquant_4bit_nc"))
    with patch.dict(os.environ, {"ENABLE_TURBOQUANT": "1"}, clear=True):
        with pytest.raises(ValueError, match="cache-dtype auto"):
            bind_plan(config)
