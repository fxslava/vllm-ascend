# SPDX-License-Identifier: Apache-2.0
"""Convert isolated attention captures after serving and compare matched prefill steps."""

import argparse
import csv
import hashlib
import json
import logging
import math
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

LOG = logging.getLogger("attention_diagnostics")
CSV_FAMILIES = ("kernel_details", "op_summary", "task_time")
CACHE_BUCKETS_US = (10, 25, 50, 100, 200, 400, 800, 1600)
TOP_N = 20
EXPORT_TIMEOUT = 600


def normalized(value):
    return "".join(c for c in value.lower() if c.isalnum()).replace("µs", "us").replace("μs", "us")


def category(name):
    key = normalized(name)
    for pattern, group in (
        ("fusedinferattention", "fia"),
        ("quantbatchmatmulv3", "quant_batch_matmul_v3"),
        ("matmulv3", "matmul_v3"),
        ("fusedgdnprepare", "gdn_prepare"),
        ("chunkgateddeltarule", "chunk_gated_delta_rule"),
        ("causalconv1d", "causal_conv1d"),
        ("reshapeandcache", "cache_write"),
        ("reshapescatter", "cache_write"),
        ("scatterupdate", "cache_write"),
        ("unpack", "unpack"),
        ("pack", "pack"),
        ("kvcache", "cache_other"),
        ("gatherpages", "cache_read"),
        ("memcpy", "memcpy"),
        ("synchronize", "sync"),
    ):
        if pattern in key:
            return group
    return "other"


def time_us(fields, *names):
    for name in names:
        for unit, scale in (("us", 1), ("ns", 0.001), ("ms", 1000)):
            text = fields.get(name + unit)
            if text:
                try:
                    value = float(text) * scale
                except ValueError:
                    continue
                if math.isfinite(value) and value >= 0:
                    return value
    return None


def read_tasks(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            fields = {normalized(k): v.strip() for k, v in row.items() if k and v}
            duration = time_us(fields, "taskduration", "duration", "tasktime")
            start = time_us(fields, "taskstarttime", "starttime", "taskstart", "start")
            names = [fields.get(k) for k in ("name", "opname", "kernelname", "taskname", "optype", "type", "tasktype")]
            names = [name for name in names if name and name.upper() != "N/A"]
            if not names or duration is None:
                continue
            group = next((group for group in map(category, names) if group != "other"), "other")
            if "start_us" in row and row.get("category"):
                group = row["category"]
            yield {
                "name": names[0],
                "category": group,
                "start_us": start,
                "duration_us": duration,
                "stream_id": fields.get("streamid"),
                "device_id": fields.get("deviceid"),
                "task_id": fields.get("taskid"),
                "input_shapes": fields.get("inputshapes") or fields.get("inputshape"),
            }


def distribution(values):
    ordered = sorted(values)
    if not ordered:
        return {"count": 0, "total_us": 0}
    return {
        "count": len(ordered),
        "total_us": round(math.fsum(ordered), 4),
        "min_us": ordered[0],
        "median_us": statistics.median(ordered),
        "p90_us": ordered[math.ceil(0.9 * len(ordered)) - 1],
        "max_us": ordered[-1],
    }


def merged_intervals(intervals):
    merged = []
    for start, stop in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(stop, merged[-1][1])
        else:
            merged.append([start, stop])
    return merged


def sync_coverage(events, busy):
    """Deduplicate nested and concurrent waits before intersecting device intervals."""
    waits = [event for event in events if event["kind"] == "sync"]
    if not waits or any(event["start_us"] is None for event in waits):
        return None
    union = merged_intervals((e["start_us"], e["start_us"] + e["duration_us"]) for e in waits)
    first, last = busy[0][0], busy[-1][1]
    total = sum(b - a for a, b in union)
    inside = sum(max(0, min(b, last) - max(a, first)) for a, b in union)
    if not inside:
        # Clock origins can differ between CANN CSV and Chrome events.
        return {"union_us": round(total, 4), "overlap": "no common time range"}
    overlap = 0
    index = 0
    for start, stop in union:
        while index < len(busy) and busy[index][0] < stop:
            a, b = busy[index]
            overlap += max(0, min(stop, b) - max(start, a))
            if b > stop:
                break
            index += 1
    return {
        "union_us": round(total, 4),
        "during_tasks_us": round(overlap, 4),
        "during_gaps_us": round(inside - overlap, 4),
        "outside_span_us": round(total - inside, 4),
    }


def timeline(tasks, events=None):
    """Use the task extending the busy frontier, even with nested work on other streams."""
    if not tasks or any(t["start_us"] is None for t in tasks):
        return None
    ordered = sorted(tasks, key=lambda task: task["start_us"])
    first = end = ordered[0]["start_us"]
    previous = ordered[0]
    gaps = []
    busy = []
    begin = first
    for task in ordered:
        start = task["start_us"]
        stop = start + task["duration_us"]
        if start > end:
            gaps.append((start - end, end, previous, task))
            busy.append((begin, end))
            begin = start
        if stop > end:
            end, previous = stop, task
    busy.append((begin, end))

    def describe_gap(gap):
        duration, start, before, after = gap
        row = {"start_us": start, "offset_us": round(start - first, 4), "duration_us": round(duration, 4)}
        for side, task in (("before", before), ("after", after)):
            for field in ("name", "stream_id", "task_id"):
                row[f"{side}_{field}"] = task.get(field)
        row["overlapping_events"] = sorted(
            {
                f"{e['kind']} {e['name']} pid={e['pid']} tid={e['tid']}"
                for e in events or ()
                if e["start_us"] is not None
                and e["start_us"] < after["start_us"]
                and e["start_us"] + e["duration_us"] > start
            }
        )[:TOP_N]
        return row

    by_stream = defaultdict(list)
    for duration, _, before, after in gaps:
        a, b = before.get("stream_id"), after.get("stream_id")
        key = "unknown" if None in (a, b) else "same" if a == b else "different"
        by_stream[key].append(round(duration, 4))
    ranked = sorted(gaps, key=lambda gap: -gap[0])
    return {
        "span_us": round(end - first, 4),
        "busy_us": round(sum(b - a for a, b in busy), 4),
        "gaps": distribution(round(gap[0], 4) for gap in gaps),
        "top_gaps": [describe_gap(gap) for gap in ranked[:TOP_N]],
        "p90_gap": describe_gap(ranked[-math.ceil(0.9 * len(ranked))]) if ranked else None,
        "gaps_by_stream": {key: distribution(values) for key, values in by_stream.items()},
        "sync_coverage": sync_coverage(events or (), busy),
    }


def rollup(tasks, field):
    groups = defaultdict(list)
    for task in tasks:
        groups[task[field]].append(task["duration_us"])
    return {key: distribution(values) for key, values in sorted(groups.items())}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def summarize(tasks, metadata, source, output, waits):
    if len({t["device_id"] for t in tasks if t["device_id"] is not None}) > 1:
        raise ValueError("Select one device per capture")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "task_time.csv", tasks)
    categories = rollup(tasks, "category")
    kernels = rollup(tasks, "name")
    top = sorted(kernels, key=lambda k: -kernels[k]["total_us"])[:TOP_N]
    write_csv(output / "categories.csv", [{"category": k, **v} for k, v in categories.items()])
    write_csv(output / "top_kernels.csv", [{"name": k, **kernels[k]} for k in top])
    details = {}
    for task in tasks:
        group, name = task["category"], task["name"]
        if group in ("fia", "cache_write", "cache_read", "cache_other", "pack", "unpack"):
            details[name] = kernels[name]
    shape_counts = Counter(json.dumps(call, sort_keys=True) for call in metadata.get("fia", []))
    buckets = Counter()
    by_kernel = defaultdict(Counter)
    cache_tasks = []
    for task in tasks:
        if task["category"] in ("cache_write", "cache_other", "cache_read"):
            upper = next((x for x in CACHE_BUCKETS_US if task["duration_us"] <= x), None)
            bucket = f"<={upper}" if upper else f">{CACHE_BUCKETS_US[-1]}"
            by_kernel[task["name"]][bucket] += 1
            cache_tasks.append(task["duration_us"])
            if task["category"] == "cache_write":
                buckets[bucket] += 1
    timing = timeline(tasks, waits)
    if timing and timing["top_gaps"]:
        write_csv(output / "top_gaps.csv", timing["top_gaps"])
    syncs = [e for e in waits or () if e["kind"] == "sync"]
    summary = {
        "capture": {k: v for k, v in metadata.items() if k != "fia"},
        "source": source,
        "tasks": distribution(t["duration_us"] for t in tasks),
        "timeline": timing,
        "host_sync": distribution(e["duration_us"] for e in syncs) if waits is not None else None,
        "longest_syncs": sorted(syncs, key=lambda e: -e["duration_us"])[:TOP_N],
        "categories": categories,
        "attention_and_cache": details,
        "cache_write_buckets_us": dict(buckets),
        "cache_kernel_buckets_us": dict(by_kernel),
        "cache_tasks": distribution(cache_tasks),
        "fia_calls": [{**json.loads(shape), "count": count} for shape, count in sorted(shape_counts.items())],
        "top_kernels": {k: kernels[k] for k in top},
    }
    write_json(output / "summary.json", summary)
    LOG.info("Exported %d tasks from %s to %s", len(tasks), source, output)
    return summary


def read_trace(path, need_tasks):
    """Chrome host sync events are separate from device task time."""
    with path.open(encoding="utf-8-sig") as stream:
        data = json.load(stream)
    events = data["traceEvents"] if isinstance(data, dict) else data
    waits, tasks = [], []
    for event in events:
        if event.get("ph") != "X" or "dur" not in event:
            continue
        name = event.get("name", "")
        name_key = normalized(name)
        kind = next(
            (
                label
                for key, label in (
                    ("synchronize", "sync"),
                    ("memcpy", "copy"),
                    ("enginecore", "engine"),
                    ("schedule", "scheduler"),
                    ("scheduling", "scheduler"),
                    ("profiler", "profiler"),
                    ("flush", "flush"),
                    ("stoptrace", "profiler"),
                )
                if key in name_key
            ),
            "range" if name.startswith("tq::") else None,
        )
        if kind:
            waits.append(
                {
                    "name": name,
                    "kind": kind,
                    "pid": event.get("pid"),
                    "tid": event.get("tid"),
                    "start_us": float(event["ts"]) if "ts" in event else None,
                    "duration_us": float(event["dur"]),
                }
            )
        if need_tasks and event.get("cat", "").lower() in ("kernel", "aicore", "aivector", "mix_aic", "memcpy"):
            tasks.append(
                {
                    "name": name,
                    "category": category(name),
                    "start_us": float(event["ts"]),
                    "duration_us": float(event["dur"]),
                    "stream_id": event.get("tid"),
                    "device_id": event.get("pid"),
                    "task_id": None,
                    "input_shapes": None,
                }
            )
    return tasks, waits


def converted(root, output=None):
    # A single export may describe the same tasks in several formats.
    tasks, waits, source = [], None, None
    for family in CSV_FAMILIES:
        paths = sorted(root.rglob(f"{family}*.csv"))
        if any(path.is_symlink() for path in paths):
            raise ValueError("Refusing symlinked CSV")
        tasks = [task for path in paths for task in read_tasks(path)]
        if tasks:
            source = family
            break
    traces = sorted(root.rglob("trace_view.json"))
    if not traces:
        traces = sorted(root.rglob("msprof*.json"))
    if len(traces) > 1:
        LOG.warning("Multiple trace files under %s. Skipping ambiguous host timing.", root)
    if len(traces) == 1 and not traces[0].is_symlink():
        try:
            events, waits = read_trace(traces[0], not tasks)
            if events:
                tasks, source = events, "trace_view"
            if tasks and output:
                output.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(traces[0], output / "trace_view.json")
        except (ValueError, KeyError, TypeError, OSError):
            LOG.warning("Could not read trace_view.json under %s", root, exc_info=True)
    if tasks:
        return tasks, source, waits
    return None


def run_export(command, cwd):
    LOG.info("Running %s", "torch_npu.profiler.analyse" if command[0] == sys.executable else command)
    try:
        subprocess.run(command, cwd=cwd, check=True, timeout=EXPORT_TIMEOUT)
    except (OSError, subprocess.SubprocessError) as exc:
        LOG.warning("Exporter failed: %s", exc)
        return False
    return True


def has_analyser():
    # Keep torch_npu out of the parent process. Some wheels only expose an analysis module.
    probe = "import torch_npu; raise SystemExit(0 if callable(getattr(torch_npu.profiler, 'analyse', None)) else 1)"
    try:
        return subprocess.run([sys.executable, "-c", probe], stderr=subprocess.DEVNULL, timeout=60).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def convert(raw, output=None):
    """External tools write only to a disposable, physical copy of one worker step."""
    dumps = [raw] if raw.name.startswith("PROF_") else sorted(raw.rglob("PROF_*"))
    dumps = [path for path in dumps if path.is_dir()]
    if len(dumps) <= 1:
        existing = converted(raw, output)
        if existing:
            return existing
    if len(dumps) != 1:
        raise ValueError(f"Expected one PROF_* directory under {raw}, found {len(dumps)}")
    dump = dumps[0]
    if dump.is_symlink():
        raise ValueError("Select the physical PROF_* directory")
    parent = dump.parent
    torch_dump = parent.name.endswith("_ascend_pt") or any(parent.glob("profiler_info*.json"))
    original = parent if torch_dump else dump
    # Resolve explicitly selected roots. Never follow links embedded in the dump.
    original = original.resolve(strict=True)
    if any(path.is_symlink() for path in original.rglob("*")):
        raise ValueError(f"Nested symbolic link in {original}, refusing to copy unrelated files")
    methods = ["text", "all"] if shutil.which("msprof") else []
    if not methods:
        LOG.info("Skipping msprof, executable unavailable")
    if torch_dump:
        methods.append("analyse")
    for method in methods:
        if method == "analyse" and not has_analyser():
            LOG.info("Skipping unavailable torch_npu.profiler.analyse")
            continue
        # A failed converter can leave a partial CSV or move a dump. Isolate attempts.
        with tempfile.TemporaryDirectory(prefix="attention-export-") as directory:
            stage = Path(directory).resolve()
            source = original if method == "analyse" else dump.resolve(strict=True)
            if stage.is_relative_to(source):
                raise ValueError("Choose a temporary directory outside the raw dump")
            target = stage / (parent.name if method == "analyse" else dump.name)
            LOG.info("Staging %s under %s", source, stage)
            shutil.copytree(source, target)
            if method == "analyse":
                command = [
                    sys.executable,
                    "-c",
                    "import sys, torch_npu; torch_npu.profiler.analyse(sys.argv[1], max_process_number=1)",
                    str(stage),
                ]
            else:
                command = ["msprof", "--export=on", f"--type={method}", f"--output={target}"]
            if run_export(command, stage):
                result = converted(stage, output)
                if result:
                    return result
                LOG.warning("No usable device tasks for %s", method)
    raise ValueError(f"Export failed for {raw}. Raw data retained. Check CANN tools and temporary disk space.")


def export(root, output):
    root, output = root.resolve(strict=True), output.resolve()
    if output.is_relative_to(root) or root.is_relative_to(output):
        raise ValueError("Keep the export directory separate from the input tree")
    captures = sorted(root.glob("worker_*_step_*"))
    steps = {}
    for path in captures or [root]:
        if path.is_symlink() or not path.is_dir():
            raise ValueError(f"Select the physical capture directory for {path}")
        sidecar = path / "capture.json"
        if sidecar.is_symlink():
            raise ValueError("Refusing symlinked capture metadata")
        metadata = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
        step = int(metadata.get("step") or (path.name.split("_step_")[1].split("_")[0] if "_step_" in path.name else 1))
        if metadata.get("completed") is False:
            raise ValueError(f"Forward failed for {path}")
        if step in steps:
            raise ValueError(f"Multiple workers/runs for step {step}. Select one worker directory.")
        steps[step] = path, metadata
    for step, (path, metadata) in sorted(steps.items()):
        destination = output / f"step_{step}"
        if destination.exists() or destination.is_symlink():
            raise ValueError(f"Choose a fresh output directory to avoid mixing runs in {destination}")
        tasks, source, waits = convert(path, destination)
        summarize(tasks, metadata, source, destination, waits)


def gap_boundary(timing, *, p90=False):
    if not timing or not timing.get("top_gaps"):
        return None
    gap = timing.get("p90_gap") if p90 else timing["top_gaps"][0]
    if not gap:
        return None
    return (
        f"{gap['before_name']} ({gap['before_stream_id']}) → "
        f"{gap['after_name']} ({gap['after_stream_id']}) at +{gap['offset_us']} us"
    )


def matched_ids(requests):
    a, b = [json.loads(path.read_text(encoding="utf-8")) for path in requests]
    ids = a.get("prompt")
    if a != b or not isinstance(ids, list) or not ids or not all(type(token) is int for token in ids):
        raise ValueError("Expected identical saved probe requests with integer prompt IDs")
    return ids


def compare_ttft(requests, output):
    ids = matched_ids(requests)
    results = {}
    for mode, request in zip(("baseline", "lm4"), requests):
        path = request.with_name(request.name.removesuffix(".request.json") + ".ttft.json")
        data = json.loads(path.read_text(encoding="utf-8"))
        results[mode] = {
            "tokens": len(ids),
            "warmup": data["warmup"],
            "concurrency": data["concurrency"],
            "server_mean_us": data["server_mean_us"],
            **{
                metric: distribution(sample[metric] for sample in data["trials"])
                for metric in ("ttft_us", "request_us")
            },
        }
    base, lm4 = results["baseline"]["ttft_us"], results["lm4"]["ttft_us"]
    if results["baseline"]["concurrency"] != results["lm4"]["concurrency"]:
        raise ValueError("Mismatched client concurrency")
    if not base["count"] or base["count"] != lm4["count"]:
        raise ValueError("Expected the same positive number of TTFT trials")
    results["median_lm4_over_baseline"] = round(lm4["median_us"] / base["median_us"], 4)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "ttft.json", results)
    print(json.dumps(results, indent=2))


def compare(baseline, lm4, output, step, probe_requests=None, allow_unhashed=False):
    summaries = [
        json.loads((root / f"step_{step}" / "summary.json").read_text(encoding="utf-8")) for root in (baseline, lm4)
    ]
    left, right = (s["capture"] for s in summaries)
    if left.get("turboquant") is not False or right.get("quant_mode") != 1 or not right.get("turboquant"):
        raise ValueError("Expected baseline and LM4 capture metadata in that order")
    for field in ("step", "phase", "prefix_tokens", "scheduled_tokens"):
        if left.get(field) is None or left[field] != right.get(field):
            raise ValueError(f"Missing or mismatched {field}. Use the same single-request prompt and chunk.")
    hashes = [capture.get("prompt_hash") for capture in (left, right)]
    if probe_requests:
        ids = matched_ids(probe_requests)
        digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        if any(value is not None and value != digest for value in hashes):
            raise ValueError("Worker prompt_hash conflicts with probe request")
        if left["scheduled_tokens"] + left["prefix_tokens"] > len(ids):
            raise ValueError("Captured chunk exceeds probe length")
        match = "identical saved probe requests"
    elif hashes == [None, None] and allow_unhashed:
        match = "UNVERIFIED prompt identity (chunk metadata only)"
        LOG.warning(match)
    elif not hashes[0] or hashes[0] != hashes[1]:
        raise ValueError("Missing or mismatched prompt_hash. Supply identical probe requests for missing IDs.")
    else:
        match = "worker prompt hashes"
    if not all(s["tasks"]["count"] for s in summaries):
        raise ValueError("Both runs need nonempty task exports")
    if left["step"] != step:
        raise ValueError("Unexpected capture step")
    output.mkdir(parents=True, exist_ok=True)
    report = [f"# Attention comparison for step {step}", "", "| Metric | Baseline | LM4 |", "| --- | ---: | ---: |"]

    def row(label, values):
        cells = ["unknown" if x is None else str(x).replace("|", "/") for x in values]
        report.append(f"| {label} | {cells[0]} | {cells[1]} |")

    row("Prompt match", [match, match])
    for key in (
        "phase",
        "worker_submit_us",
        "profiler_stop_us",
        "host_prepare_us",
        "scheduled_tokens",
        "prefix_tokens",
        "backends",
        "graph_policy",
        "graph_step",
        "attention_blocks",
        "group_blocks",
        "lcm_block_size",
        "num_blocks",
        "scheduler_kv_bytes",
        "token_capacity",
    ):
        row(key, [s.get(key) for s in (left, right)])
    row("FIA layouts", [sorted({str(c["layout"]) for c in s["fia_calls"]}) or None for s in summaries])
    row("Logical FIA calls", [sum(c["count"] for c in s["fia_calls"]) or None for s in summaries])
    row(
        "FIA Q/K shapes (first call)",
        [[s["fia_calls"][0].get("query"), s["fia_calls"][0].get("key")] if s["fia_calls"] else None for s in summaries],
    )
    row("Device task source", [s["source"] for s in summaries])
    row("Task sum (us)", [s["tasks"]["total_us"] for s in summaries])
    for key in ("span_us", "busy_us"):
        row(key, [(s["timeline"] or {}).get(key) for s in summaries])
    for metric in ("count", "p90_us", "max_us"):
        row(f"Gap {metric}", [s["timeline"]["gaps"].get(metric) if s["timeline"] else None for s in summaries])
    row("Uncovered gaps (us)", [s["timeline"]["gaps"]["total_us"] if s["timeline"] else None for s in summaries])
    row("Host sync sum (us)", [s["host_sync"]["total_us"] if s["host_sync"] else None for s in summaries])
    for key in ("union_us", "during_tasks_us", "during_gaps_us", "outside_span_us"):
        row(f"Sync {key}", [((s["timeline"] or {}).get("sync_coverage") or {}).get(key) for s in summaries])
    row("P90 gap boundaries", [gap_boundary(s["timeline"], p90=True) for s in summaries])
    row("Largest gap boundaries", [gap_boundary(s["timeline"]) for s in summaries])
    row("Cache read/write/other (us)", [s.get("cache_tasks", {}).get("total_us") for s in summaries])
    row(
        "Remaining task sum (us)",
        [
            round(s["tasks"]["total_us"] - s["cache_tasks"]["total_us"], 4) if "cache_tasks" in s else None
            for s in summaries
        ],
    )
    row("Cache write buckets (us)", [s["cache_write_buckets_us"] for s in summaries])
    report.extend(
        [
            "",
            "Task durations in microseconds. Each cell gives count / sum / min / median / p90 / max.",
            "",
            "| Category | Baseline | LM4 |",
            "| --- | ---: | ---: |",
        ]
    )
    deltas = []
    for key in sorted(set(summaries[0]["categories"]) | set(summaries[1]["categories"])):
        base_us, lm4_us = (s["categories"].get(key, {}).get("total_us") for s in summaries)
        deltas.append(
            {
                "category": key,
                "baseline_us": base_us,
                "lm4_us": lm4_us,
                "lm4_minus_baseline_us": round(lm4_us - base_us, 4) if None not in (base_us, lm4_us) else None,
                "lm4_over_baseline": round(lm4_us / base_us, 4) if base_us and lm4_us is not None else None,
            }
        )
        cells = []
        for summary in summaries:
            stats = summary["categories"].get(key)
            cells.append(
                " / ".join(str(stats[k]) for k in ("count", "total_us", "min_us", "median_us", "p90_us", "max_us"))
                if stats
                else "absent"
            )
        row(key, cells)
    report.extend(
        [
            "",
            "Tasks can overlap. Gaps cover all recorded streams. Host waits can include profiler stop.",
            "See comparison.json for per-kernel distributions and FIA input shapes.",
            "",
        ]
    )
    # The digest is only needed to validate the match locally.
    for capture in (left, right):
        capture.pop("prompt_hash", None)
        capture["prompt_match"] = match
    write_csv(output / "comparison.csv", deltas)
    write_json(output / "comparison.json", {"baseline": summaries[0], "lm4": summaries[1]})
    (output / "comparison.md").write_text("\n".join(report), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    single = commands.add_parser("export", help="Convert one raw run")
    single.add_argument("raw", type=Path)
    single.add_argument("output", type=Path)
    ttft = commands.add_parser("ttft", help="Compare profiler-off streaming trials")
    ttft.add_argument("requests", nargs=2, type=Path)
    ttft.add_argument("output", type=Path)
    for action, help_text in (("compare", "Compare two exported runs"), ("pair", "Convert and compare two raw runs")):
        command = commands.add_parser(action, help=help_text)
        command.add_argument("baseline", type=Path)
        command.add_argument("lm4", type=Path)
        command.add_argument("output", type=Path)
        command.add_argument("--step", type=int, default=1)
        pairing = command.add_mutually_exclusive_group()
        pairing.add_argument("--probe-requests", nargs=2, type=Path, help="Saved baseline and LM4 request JSON")
        pairing.add_argument(
            "--allow-unhashed", action="store_true", help="Accept two missing hashes with matched chunk metadata"
        )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        if args.action == "ttft":
            compare_ttft(args.requests, args.output)
        elif args.action == "export":
            export(args.raw, args.output)
        else:
            left, right = args.baseline, args.lm4
            if args.action == "pair":
                left, right = args.output / "baseline", args.output / "lm4"
                export(args.baseline, left)
                export(args.lm4, right)
            compare(left, right, args.output, args.step, args.probe_requests, args.allow_unhashed)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


def terminate(signum, frame):
    # Unwind TemporaryDirectory even when the container stops the exporter.
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminate)
    main()
