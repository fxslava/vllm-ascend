# SPDX-License-Identifier: Apache-2.0
"""Print per-task FIA counters from one isolated kernel_details or op_summary CSV."""

import argparse
import csv
import json
from pathlib import Path

import regex as re


def fia_tasks(rows):
    for row in rows:
        fields = {re.sub(r"[^a-z0-9]", "", k.lower()): v.strip() for k, v in row.items() if k and v}
        names = [fields.get(k, "") for k in ("opname", "name", "optype", "kernelname", "type")]
        name = next((s for s in names if "fusedinferattention" in re.sub(r"[^a-z]", "", s.lower())), None)
        if name is None:
            continue
        # Keep raw labels and units. CANN versions expose different counter names.
        counters = {
            k: v.strip()
            for k, v in row.items()
            if k and v and re.search(r"(?:mac|cube|vec).*(?:ratio|util|%)", k, re.IGNORECASE)
        }
        yield {
            "name": name,
            "task_id": fields.get("taskid"),
            "stream_id": fields.get("streamid"),
            "block_dim": fields.get("blockdim"),
            "duration_us": fields.get("durationus") or fields.get("taskdurationus"),
            "pipeline_counters": counters or None,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", type=Path)
    args = parser.parse_args()
    count = 0
    with args.csv_file.open(encoding="utf-8-sig", newline="") as stream:
        for count, task in enumerate(fia_tasks(csv.DictReader(stream)), start=1):
            print(json.dumps(task))
    if not count:
        parser.error("No FusedInferAttention task names found. Inspect kernel names and profiler export settings.")


if __name__ == "__main__":
    main()
