"""Exercise the standalone benchmark without device claims or native compilation."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from benchmarks.scripts import benchmark_turboquant_continuation as bench
from benchmarks.scripts.summarize_turboquant_fia import fia_tasks
from tests.helpers.turboquant_attention import _attention
from vllm_ascend.attention.turboquant_continuation import run_continuation


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_benchmark_identical_inputs_and_counts(monkeypatch, capsys, version):
    args, shapes = bench.parse_args(
        [
            "--device",
            "cpu",
            "--heads",
            "4",
            "--kv-heads",
            "2",
            "--head-size",
            "8",
            "--fia-version",
            version,
            "--warmup",
            "0",
            "--iterations",
            "1",
            "--queries",
            "129",
            "--context-lengths",
            "260",
        ]
    )
    assert shapes == [(129, 131)]
    accelerator = Mock()
    accelerator.Event.return_value.elapsed_time.return_value = 2.0
    accelerator.memory_allocated.return_value = 128
    accelerator.max_memory_allocated.return_value = 640
    monkeypatch.setattr(torch, "npu", accelerator, raising=False)

    def attention(query, key, value, **kw):
        scale = kw["scale" if version == "v1" else "softmax_scale"]
        if kw["input_layout"] == "TND":
            mask = torch.ones(len(query), len(key), dtype=torch.bool).triu(len(key) - len(query) + 1)
            return (_attention(query, key, value, mask, scale),)
        return (_attention(query[0], key[0], value[0], kw["atten_mask"], scale).unsqueeze(0),)

    api = SimpleNamespace(npu_fused_infer_attention_score=attention, npu_fused_infer_attention_score_v2=attention)
    mask = torch.ones(2048, 2048, dtype=torch.int8).triu(1)
    bench.benchmark_shape(args, api, run_continuation, *shapes[0], mask)
    results = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["mode"] for r in results] == list(bench.MODES)
    assert [r["fia_calls_per_iteration"] for r in results] == [2, 1, 1]
    assert [r["reusable_mask_bytes"] for r in results] == [0, 0, mask.nbytes]
    for row in results:
        assert row["peak_temporary_bytes"] == 512
        assert row["query_tokens_per_s"] == 64500
        assert row["max_abs_error"] == 0 and row["cosine"] > 0.99999


def test_isolated_profiler_shape_and_missing_counters():
    with pytest.raises(SystemExit):
        bench.parse_args(["--profile-dir", "unused"])
    rows = [
        {"Name": "aten::copy_"},
        {"Name": "aclnnFusedInferAttentionScoreV5", "Stream ID": "7", "Block Dim": "64"},
        {"OP Type": "FusedInferAttentionScore", "aic_mac_ratio": "0.53", "aiv_vec_ratio": "0.22"},
    ]
    first, second = fia_tasks(rows)
    assert first["stream_id"] == "7" and first["block_dim"] == "64" and first["pipeline_counters"] is None
    assert second["pipeline_counters"] == {"aic_mac_ratio": "0.53", "aiv_vec_ratio": "0.22"}
