# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import torch
from vllm import SamplingParams

from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from vllm_ascend.attention.kv_importance_telemetry import load_kv_importance

_MODEL = "Qwen/Qwen3.5-0.8B"
_PROMPTS = ["The capital of France is", "An example of a prime number is"]
_MAX_TOKENS = 4


@wait_until_npu_memory_free()
def test_kv_importance_preserves_hybrid_model_outputs(monkeypatch, tmp_path):
    output = tmp_path / "test_kv_importance.pt"
    monkeypatch.delenv("VLLM_ASCEND_KV_TELEMETRY_OUT", raising=False)
    monkeypatch.delenv("KV_TELEMETRY_OUT", raising=False)
    sampling = SamplingParams(temperature=0, max_tokens=_MAX_TOKENS, ignore_eos=True, logprobs=1, prompt_logprobs=1)
    kwargs = {
        "dtype": "bfloat16",
        "kv_cache_dtype": "auto",
        "enforce_eager": True,
        "enable_prefix_caching": False,
        "async_scheduling": False,
        "max_model_len": 256,
        "limit_mm_per_prompt": {"image": 0, "video": 0},
    }

    with VllmRunner(_MODEL, **kwargs) as runner:
        baseline = runner.model.generate(_PROMPTS, sampling)
    assert not output.exists()

    monkeypatch.setenv("KV_TELEMETRY_OUT", str(output))
    with VllmRunner(_MODEL, **kwargs) as runner:
        observed = runner.model.generate(_PROMPTS, sampling)
        config = runner.model.llm_engine.model_config.hf_text_config
        expected_indices = [index for index, kind in enumerate(config.layer_types) if kind == "full_attention"]
        assert 0 < len(expected_indices) < len(config.layer_types)
        [result] = runner.model.collective_rpc("finalize_kv_importance")
        assert Path(result) == output

    assert len(baseline) == len(observed) == len(_PROMPTS)
    for before, after in zip(baseline, observed):
        assert before.prompt_logprobs == after.prompt_logprobs
        assert before.outputs[0].token_ids == after.outputs[0].token_ids
        assert before.outputs[0].logprobs == after.outputs[0].logprobs

    artifact = load_kv_importance(output)
    assert 0 < output.stat().st_size < 100_000_000
    assert artifact["metadata"]["full_attention_layer_indices"] == expected_indices
    count = sum(len(response.prompt_token_ids) + _MAX_TOKENS - 1 for response in observed)
    assert all(value == count for value in artifact["metadata"]["token_counts"].values())
    for layer in artifact["layers"].values():
        for basis, values in ((layer["U_Q"], layer["eigvals_Q"]), (layer["U_sym"], layer["eigvals_sym"])):
            eye = torch.eye(basis.size(-1), dtype=basis.dtype)
            assert torch.linalg.matrix_norm(basis.mT @ basis - eye).max() < 1e-5
            assert torch.all(values[..., :-1] >= values[..., 1:])
