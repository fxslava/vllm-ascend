# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure reference LM4 prefill submission and completion without model weights.

Run on the serving host with its vLLM/torch_npu environment:
    python benchmarks/scripts/benchmark_turboquant_lm4.py --device npu:0 --rows 4 128 512 8192
Add --compare-rowwise to reproduce the previous encoder's launch overhead.
Rows = scheduled tokens * local KV heads, separately for each K/V plane/layer.
Explicit synchronization is confined to this diagnostic microbenchmark.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import torch

from vllm_ascend.attention.turboquant_codec import TurboQuantEmulator


def measure(encode, panel, synchronize, iterations):
    submission, completion = [], []
    for _ in range(iterations):
        synchronize()
        started = time.perf_counter()
        result = encode(panel)
        submitted = time.perf_counter()
        synchronize()
        completed = time.perf_counter()
        submission.append((submitted - started) * 1000)
        completion.append((completed - started) * 1000)
        del result
    return {
        "host_submission_ms": statistics.median(submission),
        "completion_ms": statistics.median(completion),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rows", type=int, nargs="+", default=[4, 128, 512])
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--compare-rowwise", action="store_true")
    args = parser.parse_args(argv)
    if min(args.rows) < 1 or args.iterations < 1:
        parser.error("rows and iterations must be positive")
    if args.device.startswith("npu"):
        import torch_npu  # noqa: F401  # Register the optional device only when requested.

        torch.npu.set_device(args.device)
        synchronize = torch.npu.synchronize
    elif args.device == "cpu":
        torch.set_num_threads(1)
        synchronize = lambda: None
    else:
        parser.error("device must be cpu or npu[:index]")
    emulator = TurboQuantEmulator(256, torch.device(args.device))
    for fold in ("key", "value"):

        def batched(panel, fold=fold):
            return emulator.quantize_lloyd_max(panel, fold)

        def rowwise(panel, encode=batched):
            # One row per call reproduces the former launch scaling without
            # maintaining a second implementation of the FP32 codec.
            codes, scales = zip(*(encode(row.unsqueeze(0)) for row in panel))
            return torch.cat(codes), torch.cat(scales)

        batched(torch.ones(4, 256, device=args.device))
        synchronize()
        for rows in args.rows:
            panel = torch.randn(rows, 256, device=args.device)
            print(
                json.dumps(
                    {
                        "device": args.device,
                        "rows": rows,
                        "fold": fold,
                        "mode": "batched",
                        **measure(batched, panel, synchronize, args.iterations),
                    }
                ),
                flush=True,
            )
            if args.compare_rowwise:
                print(
                    json.dumps(
                        {
                            "device": args.device,
                            "rows": rows,
                            "fold": fold,
                            "mode": "rowwise",
                            **measure(rowwise, panel, synchronize, args.iterations),
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
