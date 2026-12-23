# SPDX-License-Identifier: Apache-2.0
r"""Benchmark one reconstructed BF16 continuation on a physical NPU.

Run from the checkout with torch and torch_npu installed. No model or TurboQuant
extension is needed. The default matrix includes total context length 65536.

    python benchmarks/scripts/benchmark_turboquant_continuation.py --queries 768 4096 --prefixes 1025
    python benchmarks/scripts/benchmark_turboquant_continuation.py --queries 4096 --context-lengths 65536 \
        --modes tnd --profile-dir ./traces/tnd

Each JSON line reports one shape and mode. Timing includes attention, mask
construction and output writes. Peak temporary allocation excludes resident
inputs, output and the separately reported reusable TND mask. Profiling captures
one extra call after timing, with no reference, warmup or error calculations.
"""

import argparse
import importlib
import json
import math
import runpy
import statistics
import time
from functools import partial
from pathlib import Path

import torch

HELPER = Path(__file__).resolve().parents[2] / "vllm_ascend/attention/turboquant_continuation.py"
MODES = ("bsnd128", "bsnd1024", "tnd")
QUERIES = (1, 127, 128, 129, 256, 512, 768, 1024, 2048, 4096, 16384)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--queries", type=int, nargs="+", default=QUERIES)
    lengths = parser.add_mutually_exclusive_group()
    lengths.add_argument("--prefixes", type=int, nargs="+", help="History lengths before the query")
    lengths.add_argument("--context-lengths", type=int, nargs="+", help="Total KV lengths including the query")
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    parser.add_argument("--heads", type=int, default=24)
    parser.add_argument("--kv-heads", type=int, default=4)
    parser.add_argument("--head-size", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--fia-version", choices=("v1", "v2"), default="v1", help="Use one API without fallback")
    parser.add_argument("--profile-dir", type=Path, help="Capture a single shape and mode with PipeUtilization")
    args = parser.parse_args(argv)
    if min(*args.queries, args.heads, args.kv_heads, args.head_size, args.iterations) < 1 or args.warmup < 0:
        parser.error("Queries, dimensions and iterations must be positive and warmup nonnegative")
    if args.heads % args.kv_heads:
        parser.error("--heads must be divisible by --kv-heads")
    shapes = []
    for q in args.queries:
        if args.prefixes:
            prefixes = args.prefixes
        elif args.context_lengths:
            prefixes = [length - q for length in args.context_lengths]
        else:
            prefixes = [0, 127, 1025, 65536 - q]
        if min(prefixes) < 0:
            parser.error("Prefixes must be nonnegative and total context must cover each query")
        shapes.extend((q, p) for p in dict.fromkeys(prefixes))
    if args.profile_dir and (len(shapes) != 1 or len(args.modes) != 1):
        parser.error("--profile-dir requires one query, one prefix or context length, and one mode")
    return args, shapes


class DenseFIA:
    """Same two torch_npu signatures as _run_dense_attention, counting API submissions."""

    def __init__(self, torch_npu, args):
        self.api = torch_npu
        self.version = args.fia_version
        self.heads = args.heads
        self.kv_heads = args.kv_heads
        self.scale = args.head_size**-0.5
        self.calls = 0

    def __call__(
        self, query, key, value, input_layout, actual_seq_lengths, actual_seq_lengths_kv, atten_mask, sparse_mode
    ):
        self.calls += 1
        common = dict(
            input_layout=input_layout, num_key_value_heads=self.kv_heads, atten_mask=atten_mask, sparse_mode=sparse_mode
        )
        if self.version == "v1":
            return self.api.npu_fused_infer_attention_score(
                query=query,
                key=key,
                value=value,
                num_heads=self.heads,
                scale=self.scale,
                actual_seq_lengths=actual_seq_lengths,
                actual_seq_lengths_kv=actual_seq_lengths_kv,
                **common,
            )[0]
        return self.api.npu_fused_infer_attention_score_v2(
            query,
            key,
            value,
            num_query_heads=self.heads,
            softmax_scale=self.scale,
            actual_seq_qlen=actual_seq_lengths,
            actual_seq_kvlen=actual_seq_lengths_kv,
            **common,
        )[0]


def compare(reference, result):
    """Accumulate global cosine and errors on CPU with bounded FP32 scratch."""
    maximum = total = dot = ref_sq = out_sq = 0.0
    for ref, out in zip(reference.split(512), result.split(512), strict=True):
        ref, out = ref.float(), out.float()
        delta = (ref - out).abs()
        total += delta.sum().item()
        maximum = max(maximum, delta.max().item())
        dot += (ref * out).sum().item()
        ref_sq += ref.square().sum().item()
        out_sq += out.square().sum().item()
    if not math.isfinite(total) or not ref_sq or not out_sq:
        raise ValueError("Non-finite or zero attention output")
    return {
        "max_abs_error": maximum,
        "mean_abs_error": total / result.numel(),
        "cosine": dot / math.sqrt(ref_sq * out_sq),
    }


def measure(run, fia, args, q):
    for _ in range(args.warmup):
        run()
    torch.npu.synchronize()
    begin, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    device_ms, wall_ms = [], []
    baseline = torch.npu.memory_allocated()
    torch.npu.reset_peak_memory_stats()
    fia.calls = 0
    for _ in range(args.iterations):
        started = time.perf_counter()
        begin.record()
        run()
        end.record()
        end.synchronize()
        wall_ms.append((time.perf_counter() - started) * 1000)
        device_ms.append(begin.elapsed_time(end))
    peak = torch.npu.max_memory_allocated() - baseline
    median_ms = statistics.median(device_ms)
    return {
        "fia_calls_per_iteration": fia.calls / args.iterations,
        "device_median_ms": median_ms,
        "device_p95_ms": sorted(device_ms)[math.ceil(0.95 * len(device_ms)) - 1],
        "wall_median_ms": statistics.median(wall_ms),
        "query_tokens_per_s": 1000 * q / median_ms,
        "peak_temporary_bytes": peak,
    }


def profile_once(profiler, run, label, directory):
    config = profiler._ExperimentalConfig(
        export_type=profiler.ExportType.Text,
        profiler_level=profiler.ProfilerLevel.Level1,
        aic_metrics=profiler.AiCMetrics.PipeUtilization,
    )
    torch.npu.synchronize()
    with profiler.profile(
        activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
        experimental_config=config,
        on_trace_ready=profiler.tensorboard_trace_handler(str(directory)),
    ):
        with torch.profiler.record_function(label):
            run()
        torch.npu.synchronize()


def benchmark_shape(args, torch_npu, run_continuation, q, p, mask):
    generator = torch.Generator().manual_seed(args.seed)

    def sample(rows, heads):
        return torch.randn(rows, heads, args.head_size, generator=generator, dtype=torch.bfloat16).to(args.device)

    query = sample(q, args.heads)
    key, value = sample(q + p, args.kv_heads), sample(q + p, args.kv_heads)
    output = torch.empty_like(query)
    fia = DenseFIA(torch_npu, args)

    def run(mode):
        run_continuation(fia, query, key, value, output, mode=mode, attn_mask=mask if mode == "tnd" else None)

    run("bsnd128")
    reference = output.to("cpu", copy=True)
    for mode in args.modes:
        output.fill_(float("nan"))
        execute = partial(run, mode)
        timings = measure(execute, fia, args, q)
        errors = compare(reference, output.cpu())
        label = f"tq::continuation_{mode}_q{q}_p{p}"
        if args.profile_dir:
            profile_once(torch_npu.profiler, execute, label, args.profile_dir)
        print(
            json.dumps(
                {
                    "mode": mode,
                    "query": q,
                    "prefix": p,
                    "context": q + p,
                    "heads": args.heads,
                    "kv_heads": args.kv_heads,
                    "head_size": args.head_size,
                    "device": args.device,
                    "fia_version": args.fia_version,
                    "seed": args.seed,
                    "iterations": args.iterations,
                    "warmup": args.warmup,
                    "reusable_mask_bytes": mask.nbytes if mode == "tnd" else 0,
                    "profile_label": label if args.profile_dir else None,
                    **timings,
                    **errors,
                },
                allow_nan=False,
            ),
            flush=True,
        )


@torch.inference_mode()
def main(argv=None):
    args, shapes = parse_args(argv)
    torch_npu = importlib.import_module("torch_npu")
    torch.npu.set_device(args.device)
    # Load the production loop alone, without importing the plugin or vLLM.
    helper = runpy.run_path(str(HELPER))
    mask = None
    if "tnd" in args.modes:
        size = helper["CAUSAL_TEMPLATE_SIZE"]
        mask = torch.triu(torch.ones(size, size), diagonal=1).to(torch.int8).to(args.device)
    for q, p in shapes:
        benchmark_shape(args, torch_npu, helper["run_continuation"], q, p, mask)


if __name__ == "__main__":
    main()
