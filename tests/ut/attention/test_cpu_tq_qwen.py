# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from tests.cpu_tq.policy import TurboQuantEmulator
from tests.cpu_tq.qwen import RamAttentionLayer, cpu_plan


@pytest.fixture
def launch(monkeypatch):
    monkeypatch.setenv("ENABLE_TURBOQUANT", "1")
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", "LM4")
    monkeypatch.delenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", raising=False)
    monkeypatch.setenv("TURBOQUANT_KERNEL_STAGES", "none")
    return monkeypatch


def test_decode_after_full_page(launch):
    plan = cpu_plan(256)
    codec = TurboQuantEmulator(256, torch.device("cpu"), plan=plan)
    layer = RamAttentionLayer(plan, plan.block_size + 1, codec)
    x = torch.randn(1, 2, plan.block_size + 1, 256)
    layer.update(x[:, :, :-1], -x[:, :, :-1])
    key, value = layer.update(x[:, :, -1:], -x[:, :, -1:])
    assert layer.get_seq_length() == x.shape[2]
    assert layer.keys is None and layer.values is None
    torch.testing.assert_close(key, codec.decode(*codec.encode(x)))
    torch.testing.assert_close(value, codec.decode(*codec.encode(-x, fold="value")))


def test_refuse_unsupported_dispatch(launch):
    launch.setenv("TURBOQUANT_KERNEL_STAGES", "decode")
    with pytest.raises(ValueError, match="native"):
        cpu_plan(128)
    launch.setenv("TURBOQUANT_KERNEL_STAGES", "none")
    launch.setenv("TURBOQUANT_QUANT_MODE", "E8")
    with pytest.raises(ValueError, match="LM4"):
        cpu_plan(128)
