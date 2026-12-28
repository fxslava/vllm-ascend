# SPDX-License-Identifier: Apache-2.0
"""Offline diagnostics run without CANN or a model."""

import csv
import hashlib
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


@pytest.fixture
def msprof(monkeypatch):
    monkeypatch.setattr(diag.shutil, "which", lambda tool: tool)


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


def test_pair_converts_both_and_falls_back(tmp_path, monkeypatch, msprof):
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
            if (path / "mode").exists():
                raise subprocess.CalledProcessError(1, command)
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
    monkeypatch.setattr(diag, "has_analyser", lambda: True)
    diag.main(["pair", str(left), str(right), str(out)])
    assert len(commands) == 4
    assert commands[0][1:3] == commands[-1][1:3] == ["--export=on", "--type=text"]
    assert all("--parse=on" not in cmd for cmd in commands)
    assert not Path(commands[2][-1]).exists()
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


def test_standalone_msprof_retry_ignores_partial_outputs(tmp_path, monkeypatch, msprof):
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
        if "--type=text" in command:
            (stage / "raw.bin").write_bytes(b"partial")
            (stage / "kernel_details.csv").write_text(TASKS)
            raise subprocess.TimeoutExpired(command, timeout=1)
        (stage / "op_summary_1.csv").write_text(TASKS)

    monkeypatch.setattr(diag.subprocess, "run", run)
    tasks, family, _ = diag.convert(raw)
    assert family == "op_summary" and len(tasks) == 4
    assert len(seen) == 2 and "--type=all" in seen[-1]
    assert all(not Path(cmd[-1].split("=", 1)[1]).exists() for cmd in seen)
    assert original.read_bytes() == b"untouched"


def test_reject_duplicate_worker_step(tmp_path):
    root = tmp_path / "raw"
    raw_step(root, True)
    (root / "worker_456_step_1_efgh").mkdir()
    with pytest.raises(ValueError, match="Multiple workers"):
        diag.export(root, tmp_path / "output")


def test_gap_boundaries_and_nested_syncs(tmp_path):
    (tmp_path / "task_time.csv").write_text(TASKS)
    events = [
        {"ph": "X", "name": "aclrtSynchronizeStream", "ts": 95, "dur": 30, "tid": 1},
        {"ph": "X", "name": "aclrtSynchronizeDevice", "ts": 103, "dur": 18, "tid": 2},
        {"ph": "X", "name": "EngineCore::schedule", "ts": 421, "dur": 1},
        {"ph": "X", "name": "MEMCPY_ASYNC", "ts": 422, "dur": 2},
        {"ph": "X", "name": "profiler_flush", "ts": 500, "dur": 20},
    ]
    diag.write_json(tmp_path / "trace_view.json", events)
    tasks, source, waits = diag.convert(tmp_path)
    result = diag.summarize(tasks, {}, source, tmp_path / "output", waits)
    assert result["host_sync"]["total_us"] == 48
    assert result["timeline"]["sync_coverage"] == {
        "union_us": 30,
        "during_tasks_us": 24,
        "during_gaps_us": 1,
        "outside_span_us": 5,
    }
    longest, other = result["timeline"]["top_gaps"]
    assert longest["offset_us"] == 321 and longest["before_stream_id"] == "2" and longest["after_stream_id"] == "1"
    assert result["timeline"]["p90_gap"] == longest
    assert result["timeline"]["gaps_by_stream"]["different"]["count"] == 2
    assert len(longest["overlapping_events"]) == 2 and "MEMCPY_ASYNC" in longest["overlapping_events"][0]
    assert other["before_name"] == "aclnnFusedInferAttentionScoreV5"
    assert (tmp_path / "output/top_gaps.csv").is_file()
    assert list(diag.read_tasks(tmp_path / "output/task_time.csv")) == tasks
    assert diag.sync_coverage(waits, [(0, 10)])["overlap"] == "no common time range"


def test_p90_boundary_is_inclusive_nearest_rank():
    tasks = [{"start_us": 0, "duration_us": 1, "stream_id": "1"}]
    for gap in range(1, 11):
        tasks.append({"start_us": tasks[-1]["start_us"] + 1 + gap, "duration_us": 1, "stream_id": "1"})
    timing = diag.timeline(tasks)
    assert timing["p90_gap"]["duration_us"] == timing["gaps_by_stream"]["same"]["p90_us"] == 9
    assert timing["top_gaps"][0]["duration_us"] == 10


def test_null_hash_recovery_is_explicit_and_checks_requests(tmp_path):
    left, right, out = (tmp_path / name for name in ("left", "right", "out"))
    requests = [tmp_path / "a.json", tmp_path / "b.json"]
    ids = list(range(8192))
    for enabled, root, request in zip((False, True), (left, right), requests):
        dump = raw_step(root, enabled)
        sidecar = dump.parent.parent / "capture.json"
        sidecar.write_text(sidecar.read_text().replace('"same"', "null"))
        (dump / "task_time.csv").write_text(TASKS)
        diag.export(root, out / root.name)
        diag.write_json(request, {"prompt": ids})
    a, b = out / "left", out / "right"
    with pytest.raises(ValueError, match="prompt_hash"):
        diag.compare(a, b, out, 1)
    diag.compare(a, b, out, 1, allow_unhashed=True)
    assert "UNVERIFIED" in (out / "comparison.md").read_text()
    summary = b / "step_1/summary.json"
    old = json.loads(summary.read_text())
    old["capture"]["prompt_hash"] = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    diag.write_json(summary, old)
    with pytest.raises(ValueError, match="prompt_hash"):
        diag.compare(a, b, out, 1, allow_unhashed=True)
    diag.compare(a, b, out, 1, requests)
    assert "identical saved probe" in (out / "comparison.md").read_text()
    diag.write_json(requests[0], {"prompt": ids[::-1]})
    with pytest.raises(ValueError, match="identical"):
        diag.compare(a, b, out, 1, requests)
    diag.write_json(requests[1], {"prompt": ids[::-1]})
    with pytest.raises(ValueError, match="conflicts"):
        diag.compare(a, b, out, 1, requests)
    old["capture"].update(prompt_hash=None, prefix_tokens=42)
    diag.write_json(summary, old)
    with pytest.raises(ValueError, match="prefix_tokens"):
        diag.compare(a, b, out, 1, allow_unhashed=True)


def test_analyse_unavailable_skips_staging(tmp_path, monkeypatch):
    dump = raw_step(tmp_path, True)
    calls = []

    def fail(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(diag.shutil, "which", lambda tool: None)
    monkeypatch.setattr(diag.subprocess, "run", fail)
    with pytest.raises(ValueError, match="Export failed"):
        diag.convert(dump.parent)
    assert len(calls) == 1 and "callable" in calls[-1][-1]


def test_no_nested_link_traversal(tmp_path, monkeypatch):
    raw = tmp_path / "PROF_step"
    raw.mkdir()
    nested = raw / "outside"
    nested.mkdir()
    real = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda path: path == nested or real(path))
    with pytest.raises(ValueError, match="symbolic link"):
        diag.convert(raw)
