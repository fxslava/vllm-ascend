# SPDX-License-Identifier: Apache-2.0
"""Offline diagnostics run without CANN or a model."""

import csv
import json
import subprocess
from pathlib import Path

import pytest

from benchmarks.scripts import attention_diagnostics as diag

TASKS = """Name,Stream ID,Start Time(us),Duration(us)
aclnnFusedInferAttentionScoreV5,1,100,20
turboquant_reshape_and_cache_bf16,2,102,3
turboquant_reshape_and_cache_bf16,2,121,300
aclnnFusedInferAttentionScoreV5,1,423,10
"""


def raw_step(root, enabled, step=1):
    raw = root / f"worker_123_step_{step}_abcd"
    dump = raw / "worker_ascend_pt" / "PROF_1"
    dump.mkdir(parents=True)
    metadata = {
        "step": step,
        "completed": True,
        "phase": "prefill",
        "prefix_tokens": 0,
        "scheduled_tokens": 8192,
        "prompt_hash": "same",
        "turboquant": enabled,
        "quant_mode": 1 if enabled else None,
        "fia": [{"layout": "TND", "query": [8192, 24, 256]}] * 2,
    }
    diag.write_json(raw / "capture.json", metadata)
    return dump


def test_pair_converts_both_and_falls_back(tmp_path, monkeypatch):
    left, right, out = (tmp_path / name for name in ("left", "right", "out"))
    base = raw_step(left, False)
    tq = raw_step(right, True)
    (base / "mode").write_text("baseline")
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        if command[0] == "msprof":
            path = Path(command[-1].split("=", 1)[1])
            assert path != tq and path.name == "PROF_1"
            (path / "task_time_1.csv").write_text(TASKS)
        else:
            stage = Path(command[-1])
            if not list(stage.rglob("mode")):
                raise subprocess.CalledProcessError(1, command)
            (stage / "kernel_details.csv").write_text(
                TASKS.replace("turboquant_reshape_and_cache_bf16", "ReshapeAndCache")
            )
            (stage / "op_summary_1.csv").write_text(TASKS)
            diag.write_json(
                stage / "trace_view.json",
                {
                    "traceEvents": [
                        {"ph": "X", "name": "aclrtSynchronizeStream", "dur": 7},
                    ]
                },
            )

    monkeypatch.setattr(diag.subprocess, "run", run)
    diag.main(["pair", str(left), str(right), str(out)])
    assert len(commands) == 3
    assert commands[-1][1:4] == ["--parse=on", "--export=on", "--type=all"]
    assert not list(left.rglob("*.csv")) and not list(right.rglob("*.csv"))
    report = json.loads((out / "comparison.json").read_text())
    assert "Logical FIA calls | 2 | 2" in (out / "comparison.md").read_text()
    assert "prompt_hash" not in report["baseline"]["capture"]
    with (out / "comparison.csv").open() as stream:
        assert all(float(row["lm4_minus_baseline_us"]) == 0 for row in csv.DictReader(stream))
    assert (out / "baseline/step_1/trace_view.json").is_file()
    assert report["baseline"]["host_sync"]["total_us"] == 7
    assert report["lm4"]["host_sync"] is None
    for name in ("baseline", "lm4"):
        step = out / name / "step_1"
        assert all((step / f).is_file() for f in ("categories.csv", "top_kernels.csv", "summary.json"))
        with (step / "task_time.csv").open() as stream:
            assert len(list(csv.DictReader(stream))) == 4
        stats = report[name]
        assert stats["timeline"]["gaps"]["total_us"] == 3
        assert stats["timeline"]["busy_us"] == 330
        assert stats["categories"]["fia"] == {
            "min_us": 10,
            "median_us": 15,
            "p90_us": 20,
            "max_us": 20,
            "count": 2,
            "total_us": 30,
        }
        assert stats["cache_write_buckets_us"] == {"<=10": 1, "<=400": 1}


@pytest.mark.parametrize(
    "name,group",
    [
        ("QuantBatchMatmulV3", "quant_batch_matmul_v3"),
        ("MatMulV3", "matmul_v3"),
        ("fused_gdn_prepare_kernel", "gdn_prepare"),
        ("ChunkGatedDeltaRuleFwd", "chunk_gated_delta_rule"),
        ("CausalConv1d", "causal_conv1d"),
        ("turboquant_reshape_scatter_aiv", "cache_write"),
        ("aclnnUnpack", "unpack"),
        ("turboquant_pack", "pack"),
    ],
)
def test_category(name, group):
    assert diag.category(name) == group


def test_msprof_units_and_no_timestamps(tmp_path):
    path = tmp_path / "op_summary_1.csv"
    path.write_text("Op Name,OP Type,Task Duration(ns),Input Shapes\nop_0,FusedInferAttentionScore,12500,4x256\n")
    tasks, family, _ = diag.convert(tmp_path)
    assert family == "op_summary" and diag.timeline(tasks) is None
    assert tasks[0]["duration_us"] == 12.5 and tasks[0]["category"] == "fia"


def test_reject_failed_export_and_input_overlap(tmp_path, monkeypatch):
    raw = tmp_path / "PROF_1"
    raw.mkdir()
    monkeypatch.setattr(diag.subprocess, "run", lambda *a, **kw: None)
    with pytest.raises(ValueError, match="Export failed"):
        diag.convert(raw)
    with pytest.raises(ValueError, match="separate"):
        diag.export(raw, raw / "reports")


def test_match_guard(tmp_path):
    for name in ("baseline", "lm4"):
        root = tmp_path / name
        raw = raw_step(root, name == "lm4")
        (raw / "op_summary.csv").write_text(TASKS)
        if name == "lm4":
            meta = raw.parent.parent / "capture.json"
            meta.write_text(meta.read_text().replace("same", "different"))
        diag.export(root, tmp_path / "reports" / name)
    reports = tmp_path / "reports"
    with pytest.raises(ValueError, match="prompt_hash"):
        diag.compare(reports / "baseline", reports / "lm4", reports, 1)
    assert not (reports / "comparison.md").exists()


def test_trace_only(tmp_path):
    diag.write_json(
        tmp_path / "trace_view.json",
        {
            "traceEvents": [
                {"cat": "kernel", "ph": "X", "name": "MatMulV3", "dur": 2, "ts": 35},
                {"cat": "cpu_op", "ph": "X", "name": "MatMulV3", "dur": 4, "ts": 32},
            ]
        },
    )
    tasks, source, _ = diag.convert(tmp_path)
    assert source == "trace_view" and len(tasks) == 1 and tasks[0]["start_us"] == 35


def test_standalone_msprof_retry_ignores_partial_outputs(tmp_path, monkeypatch):
    raw = tmp_path / "PROF_device"
    raw.mkdir()
    original = raw / "raw.bin"
    original.write_bytes(b"untouched")
    seen = []

    def run(command, **kwargs):
        stage = Path(command[-1].split("=", 1)[1])
        assert stage.is_absolute() and stage != raw and not stage.is_symlink()
        assert (stage / "raw.bin").read_bytes() == b"untouched"
        seen.append(command)
        if "--type=all" in command:
            (stage / "raw.bin").write_bytes(b"partial")
            (stage / "kernel_details.csv").write_text(TASKS)
            raise subprocess.TimeoutExpired(command, timeout=1)
        (stage / "op_summary_1.csv").write_text(TASKS)

    monkeypatch.setattr(diag.subprocess, "run", run)
    tasks, family, _ = diag.convert(raw)
    assert family == "op_summary" and len(tasks) == 4
    assert len(seen) == 2 and "--type=text" in seen[-1]
    assert original.read_bytes() == b"untouched"


def test_reject_duplicate_worker_step(tmp_path):
    root = tmp_path / "raw"
    raw_step(root, True)
    (root / "worker_456_step_1_efgh").mkdir()
    with pytest.raises(ValueError, match="Multiple workers"):
        diag.export(root, tmp_path / "output")


def test_no_nested_link_traversal(tmp_path, monkeypatch):
    raw = tmp_path / "PROF_step"
    raw.mkdir()
    nested = raw / "outside"
    nested.mkdir()
    real = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda path: path == nested or real(path))
    with pytest.raises(ValueError, match="symbolic link"):
        diag.convert(raw)
