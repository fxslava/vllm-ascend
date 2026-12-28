# SPDX-License-Identifier: Apache-2.0
"""Time one synthetic TurboQuant attention layer on an Ascend 950 with prebuilt native operators.

Select LM4 or E8 using the normal serving environment. Run baseline and deferred
in separate processes. See docs/source/developer_guide/turboquant_deferred_benchmark.md.
"""

import argparse
import json
import time
from collections import Counter
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch_npu import npu
from vllm.v1.kv_cache_interface import FullAttentionSpec

from vllm_ascend.attention.attention_v1 import (
    AscendAttentionBackendImpl,
    AscendAttentionMetadataBuilder,
    AscendAttentionState,
)
from vllm_ascend.attention.turboquant.continuation import CAUSAL_TEMPLATE_SIZE
from vllm_ascend.attention.turboquant.metadata import AscendTurboQuantMetadata, AscendTurboQuantMetadataBuilder
from vllm_ascend.attention.turboquant_v1 import AscendTurboQuantBackend
from vllm_ascend.core.kv_cache_interface import turboquant_cache_spec
from vllm_ascend.quantization.methods.kv_cache.turboquant.capacity import CacheCapacityPlan
from vllm_ascend.quantization.methods.kv_cache.turboquant.gqa import (
    TURBOQUANT_KERNEL_BLOCK_SIZE,
    TURBOQUANT_KERNEL_HEAD_SIZE,
    TURBOQUANT_KERNEL_KV_HEADS,
    TURBOQUANT_OP_FUSED_DECODE,
    TURBOQUANT_OP_RESHAPE_AND_CACHE,
    TURBOQUANT_OP_RESHAPE_SCATTER,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant.plan import resolve_plan
from vllm_ascend.quantization.methods.kv_cache.turboquant.runtime import TurboQuantRuntime

LAYER = "attention"
REQUEST = "prompt"
BLOCK = TURBOQUANT_KERNEL_BLOCK_SIZE
HEAD_SIZE = TURBOQUANT_KERNEL_HEAD_SIZE
KV_HEADS = TURBOQUANT_KERNEL_KV_HEADS


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("baseline", "deferred"), required=True)
    parser.add_argument("--window", type=int, default=0, help="Sliding precision window, zero for full compression")
    parser.add_argument("--lengths", type=int, nargs="+", default=[8192, 16384, 32768, 65536, 131072])
    parser.add_argument("--chunk", type=int, default=8192)
    parser.add_argument("--decode", type=int, default=16)
    parser.add_argument("--heads", type=int, default=24)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if min(*args.lengths, args.chunk, args.heads, args.iterations) < 1 or args.heads % KV_HEADS:
        parser.error("Use positive lengths, chunks and iterations, and a positive multiple of four heads")
    if min(args.window, args.decode, args.warmup) < 0:
        parser.error("Window, decode and warmup must be nonnegative")
    return args


def init_base(backend, **kwargs):
    """Supply the engine-owned attributes used by the real attention forward."""
    for name in ("num_heads", "num_kv_heads", "head_size", "scale", "kv_sharing_target_layer_name", "attn_type"):
        setattr(backend, name, kwargs[name])
    backend.kv_cache_dtype = torch.bfloat16
    backend.use_bnsd_kv_cache = backend.is_kv_producer = False
    backend.key_cache = backend.value_cache = None


def make_layer(args, length, device):
    max_length = length + args.decode
    blocks = -(-max_length // BLOCK)
    additional = {"turboquant_deferred_prefill_tokens": length if args.mode == "deferred" else 0}
    if args.window:
        additional["swa_sink_prefill"] = {"enabled": True, "mode": "precision", "swa_window": args.window}
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=args.chunk),
        parallel_config=SimpleNamespace(),
        model_config=SimpleNamespace(max_model_len=max_length, get_num_attention_heads=lambda _: args.heads),
        additional_config=additional,
    )
    plan = resolve_plan(config)
    if not plan.gqa.enabled:
        raise ValueError("Set VLLM_ASCEND_TURBOQUANT_QUANT_MODE=LM4 or E8")
    spec = turboquant_cache_spec(
        FullAttentionSpec(block_size=BLOCK, num_kv_heads=KV_HEADS, head_size=HEAD_SIZE, dtype=torch.bfloat16),
        codec=plan.ops.codec,
        uses_swa_sink=bool(args.window),
        precision_window=plan.gqa.precision_window,
    )
    groups = [SimpleNamespace(layer_names=[LAYER], kv_cache_spec=spec)]
    capacity = CacheCapacityPlan.from_groups(groups, 1, None, deferred_prefill_tokens=plan.deferred_prefill_tokens)
    runtime = TurboQuantRuntime(
        SimpleNamespace(kv_cache_groups=groups, num_blocks=blocks), capacity, 1, type(spec), device=device
    )
    raw = torch.zeros(capacity.private[LAYER].allocation_bytes(blocks), device=device, dtype=torch.int8)
    cache = runtime.views(LAYER, raw, spec, 0, BLOCK)

    def init_builder(builder, *_):
        builder.max_num_blocks_per_req = blocks

    # Only the two generic base constructors depend on a loaded model. No operators are stubbed.
    with patch.object(AscendAttentionBackendImpl, "__init__", init_base):
        backend = AscendTurboQuantBackend.get_impl_cls(plan=plan)(
            args.heads, HEAD_SIZE, HEAD_SIZE**-0.5, KV_HEADS, None, None, "auto", None, "decoder", None, plan=plan
        )
    required = (TURBOQUANT_OP_RESHAPE_AND_CACHE, TURBOQUANT_OP_RESHAPE_SCATTER, TURBOQUANT_OP_FUSED_DECODE)
    native = (
        backend.adapter.standalone_e8 and backend.adapter.native_e8_scatter
        if plan.ops.uses_e8
        else all(backend.adapter.has_kernel(op) for op in required)
    )
    if not native:
        raise RuntimeError("Unset VLLM_ASCEND_TURBOQUANT_FALLBACK_STAGES for the native benchmark")
    with patch.object(AscendAttentionMetadataBuilder, "__init__", init_builder):
        builder = AscendTurboQuantMetadataBuilder(spec, [LAYER], config, device, plan=plan)
    return backend, builder, cache, runtime.deferred


def instrument(stack, owner, names, counts, events):
    """Count actual calls without retaining tensor arguments in mock histories."""
    for name in names:
        method = getattr(owner, name)

        def measured(*args, original=method, label=name, **kwargs):
            counts[label] += 1
            if label == "_finalize_deferred":
                events[0].record()
            result = original(*args, **kwargs)
            if label == "_finalize_deferred":
                events[1].record()
            return result

        stack.enter_context(patch.object(owner, name, measured))


def benchmark(args, length):
    device = torch.device(args.device)
    backend, builder, cache, pool = make_layer(args, length, device)
    layer = SimpleNamespace(layer_name=LAYER, _k_scale_float=1.0, _v_scale_float=1.0)
    generator = torch.Generator().manual_seed(args.seed)
    total = length + args.decode

    def sample(heads):
        return torch.randn(total, heads, HEAD_SIZE, dtype=torch.bfloat16, generator=generator).to(device)

    query, key, value = sample(args.heads), sample(KV_HEADS), sample(KV_HEADS)
    output = torch.empty_like(query[: args.chunk])
    mask = torch.ones(CAUSAL_TEMPLATE_SIZE, CAUSAL_TEMPLATE_SIZE, dtype=torch.int8).triu_(1).to(device)
    pages = torch.arange(cache[0].shape[0], dtype=torch.int32).unsqueeze(0)
    table = pages.to(device)
    slots = torch.arange(total, dtype=torch.int64, device=device)
    counts = Counter()
    events = [npu.Event(enable_timing=True) for _ in range(2)]
    details = dict(
        codec=backend.plan.gqa.codec.name,
        mode=args.mode,
        window=backend.plan.gqa.precision_window,
        length=length,
        heads=args.heads,
        chunk=args.chunk,
        seed=args.seed,
        persistent_cache_bytes=sum(t.nbytes for t in cache),
        pool_requested_tokens=backend.plan.deferred_prefill_tokens,
        pool_aligned_tokens=pool.geometry.capacity_tokens if pool else 0,
        pool_pages=pool.geometry.num_pages if pool else 0,
        pool_bytes=pool.geometry.nbytes if pool else 0,
        pool_reserved_bytes=pool.geometry.reserved_bytes if pool else 0,
    )

    def run_step(start, end):
        prefill = start < length
        count = end - start
        state = AscendAttentionState.PrefillNoCache if start == 0 else AscendAttentionState.ChunkedPrefill
        if not prefill:
            state = AscendAttentionState.DecodeOnly
        step = pool.step(REQUEST, start, end) if pool and prefill else None
        common = SimpleNamespace(
            num_reqs=1,
            num_actual_tokens=count,
            attn_state=state,
            slot_mapping=slots[start:end],
            is_prefilling=torch.tensor([prefill]),
            turboquant_deferred=(step,) if step else None,
            turboquant_block_table_cpu=pages,
            turboquant_num_blocks=pages.shape[1],
            turboquant_bf16_slots_cpu=torch.tensor([0]),
        )
        fields = builder._build_backend_metadata(
            common,
            block_table=table,
            query_lens=torch.tensor([count]),
            seq_lens=torch.tensor([end]),
            num_decodes=int(not prefill),
            num_prefills=int(prefill),
        )
        metadata = AscendTurboQuantMetadata(
            attn_state=state,
            num_actual_tokens=count,
            slot_mapping=common.slot_mapping,
            block_tables=table,
            seq_lens_list=[end],
            actual_seq_lengths_q=[count],
            attn_mask=mask,
            turboquant_plan=builder.plan,
            turboquant_native_e8=backend.adapter.standalone_e8,
            turboquant_deferred=common.turboquant_deferred,
            **fields,
        )
        rows = slice(start, end)
        backend.forward(layer, query[rows], key[rows], value[rows], cache, metadata, output[:count])
        if step:
            pool.commit(step)

    with ExitStack() as stack:
        probes = ("_finalize_deferred",) if backend.plan.ops.uses_e8 else ("_gather_dense_kv", "_finalize_deferred")
        instrument(stack, backend, probes, counts, events)
        instrument(
            stack,
            backend.adapter,
            ("gather", "read_e8_packets", "write_e8_slots", "_kernel_cache_prefill", "_kernel_cache_decode"),
            counts,
            events,
        )
        for iteration in range(-args.warmup, args.iterations):
            if pool and not pool.reserve(REQUEST, length):
                raise RuntimeError("Synthetic request did not fit the deferred pool")
            prefill_ms = decode_ms = 0.0
            start = 0
            while start < total:
                prefill = start < length
                end = min(start + args.chunk, length) if prefill else start + 1
                counts.clear()
                npu.synchronize()
                resident = npu.memory_allocated()
                npu.reset_peak_memory_stats()
                started = time.perf_counter()
                run_step(start, end)
                npu.synchronize()
                elapsed = (time.perf_counter() - started) * 1000
                peak = npu.max_memory_allocated()
                if prefill and pool:
                    if counts["_finalize_deferred"] != int(end == length):
                        raise RuntimeError(f"Unexpected deferred finalization at {end}: {counts}")
                    if any(counts[name] for name in ("_gather_dense_kv", "gather", "read_e8_packets")):
                        raise RuntimeError(f"Deferred prefill reconstructed history at {end}: {counts}")
                    if end < length and any(
                        counts[name] for name in ("write_e8_slots", "_kernel_cache_prefill", "_kernel_cache_decode")
                    ):
                        raise RuntimeError(f"Premature compressed write at {end}: {counts}")
                if prefill:
                    prefill_ms += elapsed
                else:
                    decode_ms += elapsed
                if iteration >= 0:
                    result = dict(
                        **details,
                        iteration=iteration,
                        phase="prefill" if prefill else "decode",
                        start=start,
                        end=end,
                        wall_ms=elapsed,
                        peak_allocated_bytes=peak,
                        temporary_peak_bytes=peak - resident,
                        calls=dict(counts),
                        finalization_ms=events[0].elapsed_time(events[1]) if counts["_finalize_deferred"] else None,
                    )
                    if prefill and iteration == 0:
                        reference = backend._run_dense_attention(
                            query[start:end], key[:end], value[:end], "TND", [end - start], [end], mask, 3
                        )
                        result["bf16_cosine"] = torch.nn.functional.cosine_similarity(
                            reference.flatten().float(), output[: end - start].flatten().float(), dim=0
                        ).item()
                        del reference
                    print(json.dumps(result, allow_nan=False), flush=True)
                start = end
            if iteration >= 0:
                summary = dict(
                    **details,
                    iteration=iteration,
                    phase="summary",
                    prefill_ms=prefill_ms,
                    layer_prefill_tokens_per_s=1000 * length / prefill_ms,
                    layer_decode_tokens_per_s=1000 * args.decode / decode_ms if args.decode else None,
                )
                print(json.dumps(summary, allow_nan=False), flush=True)


@torch.inference_mode()
def main():
    args = parse_args()
    npu.set_device(args.device)
    for length in args.lengths:
        benchmark(args, length)


if __name__ == "__main__":
    main()
