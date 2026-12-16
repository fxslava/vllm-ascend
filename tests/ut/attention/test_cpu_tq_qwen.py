# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from tests.cpu_tq.policy import TurboQuantEmulator, reference_cache, turboquant_layout
from tests.cpu_tq.qwen import RamAttentionLayer, cpu_plan, generate
from tests.cpu_tq.runtime import cpu_runtime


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
    launch.setenv("ENABLE_TURBOQUANT", "0")
    with pytest.raises(ValueError, match="ENABLE_TURBOQUANT"):
        cpu_plan(128)


@pytest.mark.parametrize("enabled,codec,bytes_per_row", [("0", "dense", 256), ("1", "LM4", 36)])
def test_hybrid_cached_generation(launch, enabled, codec, bytes_per_row):
    """Run real linear and full layers without checkpoint downloads or a vLLM engine."""
    launch.setenv("ENABLE_TURBOQUANT", enabled)
    launch.setenv("TURBOQUANT_QUANT_MODE", "UNIFORM" if codec == "dense" else codec)
    config = Qwen3_5TextConfig(
        vocab_size=32,
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        layer_types=["linear_attention", "full_attention"],
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [4, 2, 2]},
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        model = Qwen3_5ForCausalLM(config).eval()
    prefix = torch.tensor([[1, 2, 3]])
    tokenizer = Mock(eos_token_id=-1, return_value=SimpleNamespace(input_ids=prefix))
    with cpu_runtime() as runtime:
        result = generate(model, tokenizer, "test", 3, runtime.device)
    assert (result["linear_layers"], result["full_layers"]) == (1, 1)
    assert result["state_bytes"] > 0 and result["cached_tokens"] == 5
    assert result["codec"] == codec and result["kv_bytes"] == 2 * 128 * bytes_per_row
    assert len(result["tokens"]) == 3 and result["logits_shape"] == [1, 32]
    if codec == "dense":
        # Independent full-prefix replay detects stale linear state and incorrect positions.
        with torch.inference_mode():
            for token in result["tokens"]:
                logits = model(input_ids=prefix, use_cache=False).logits
                assert int(logits[0, -1].argmax()) == token
                prefix = torch.cat((prefix, torch.tensor([[token]])), dim=1)


def test_e8_packet_append_and_reference(launch):
    launch.setenv("TURBOQUANT_QUANT_MODE", "E8")
    plan = cpu_plan(129)
    device = torch.device("cpu")
    codec = TurboQuantEmulator(256, device, plan=plan)
    with pytest.raises(ValueError, match="codebook"):
        RamAttentionLayer(plan, 129, codec)
    layer = RamAttentionLayer(plan, 129, codec, reference_cache.e8_encoder_codebook(device))
    generator = torch.Generator().manual_seed(17)
    key, value = torch.randn(2, 1, 2, 129, 256, generator=generator)
    key[:, :, 0] = 0
    layer.update(key[:, :, :128], value[:, :, :128])
    actual = layer.update(key[:, :, 128:], value[:, :, 128:])
    assert layer.nbytes == 4 * turboquant_layout.e8_packed_plane_bytes(128, 2, 256)
    for result, source in zip(actual, (key, value)):
        selected = source[:, :, [0, 63, 64, 127, 128]]
        labels, scales = reference_cache.encode_e8_rotated(codec.rotate(selected))
        expected = codec.inverse_rotate(reference_cache.decode_e8_labels(labels, scales))
        torch.testing.assert_close(result[:, :, [0, 63, 64, 127, 128]], expected)
    with pytest.raises(ValueError, match="length"):
        layer.update(key, value)
