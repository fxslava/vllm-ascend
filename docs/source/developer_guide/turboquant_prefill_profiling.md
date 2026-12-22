# Profile TurboQuant prefill on v0.34.0

Use an idle single-NPU server built from `codex/tq-compact-e8-34` with its native
TurboQuant extension. The example uses Qwen3.5-27B, BF16 activations, four KV
heads per rank and head dimension 256. Use the same model and weights for both
runs. This compares LM4 writers. Keep scatter and decode enabled for the same
NZ cache layout.

## Capture limits

Set these non-secret controls **before** starting the server. They are read
when the worker and range decorators load. Restart with the switch unset or
zero to restore the original functions. Normal runs incur no extra per-call
wrapper, timer, synchronization or filesystem access.

| Variable | Default | Meaning |
| --- | --- | --- |
| `VLLM_ASCEND_TURBOQUANT_PROFILE_PREFILL` | `0` | Set to `1` for worker CPU and NPU profiling. |
| `VLLM_ASCEND_TURBOQUANT_PROFILE_DIR` | `./turboquant_traces` | Writable local directory in the worker container. |
| `VLLM_ASCEND_TURBOQUANT_PROFILE_MAX_CAPTURES` | `1` | Positive limit on distinct scheduler steps per worker PID. |
| `VLLM_ASCEND_TURBOQUANT_PROFILE_MIN_TOKENS` | `2` | Minimum unpadded scheduled tokens per chunk, at least 2. |

Only single-request new or cached context steps qualify. Mixed batches,
one-token steps and decode are excluded. The limit counts **chunks**. Any
qualifying traffic can consume the budget. The worker wraps `execute_model`,
including metadata preparation, GDN and full attention. Startup profile runs
and graph warmup run separately. Use eager mode below to exclude lazy
compilation and graph replay. Leave vLLM profiling, msMonitor, the legacy
per-layer profiler and external recording off. Avoid simultaneous collectors.

## Run A and B separately

Run in Bash from the checkout inside the NPU container. Make sure the plugin
and its extension come from this build. Adjust `MODEL` to the local checkpoint.
The following commands keep the server in the foreground.

```bash
export MODEL=/models/Qwen3.5-27B
export ENABLE_TURBOQUANT=1 TURBOQUANT_QUANT_MODE=LM4
unset VLLM_ASCEND_TURBOQUANT_QUANT_MODE TURBOQUANT_PROFILE VLLM_ASCEND_TURBOQUANT_TRACE
export VLLM_ASCEND_TURBOQUANT_PROFILE_PREFILL=1
export VLLM_ASCEND_TURBOQUANT_PROFILE_MIN_TOKENS=256
export VLLM_ASCEND_TURBOQUANT_PROFILE_MAX_CAPTURES=3
command -v msprof
python -c 'import torch_npu as n; assert n.npu.is_available(); print(n.__version__)'

serve_probe() {
    export TURBOQUANT_KERNEL_STAGES="$1"
    local root
    root=$(mktemp -d "/tmp/tq-$2-XXXXXXXX") || return 1
    export VLLM_ASCEND_TURBOQUANT_PROFILE_DIR="$root"
    test -w "$root" && test -d "$root" || return 1
    echo "$root"
    df -h "$root"
    find /dev/shm -maxdepth 1 -name 'sem.*' | sort > "$root/before"
    vllm serve "$MODEL" --served-model-name tq --host 127.0.0.1 --port 8000 \
        --tensor-parallel-size 1 --dtype bfloat16 --kv-cache-dtype auto \
        --max-model-len 32768 --max-num-batched-tokens 16384 --max-num-seqs 1 \
        --enable-chunked-prefill --no-enable-prefix-caching --enforce-eager
}

serve_probe reshape_and_cache,scatter,decode A
# After the two probes, stop A with Ctrl-C, inspect it below, then run
# serve_probe decode,scatter B
```

After the server reports ready, run once per server in a second shell in the same container. Set `run=B`
for the second run. The existing probe sends integer IDs to
`/v1/completions`. Its tokenizer calls do not execute the model.

```bash
run=A
curl -fsS http://127.0.0.1:8000/health &&
python benchmarks/scripts/probe_turboquant_completion.py \
    --base-url http://127.0.0.1:8000 --model tq --lengths 8192 20480 \
    --max-tokens 1 --timeout 600 --output-dir "tq-probe-$run"
```

Check `usage.prompt_tokens` for 8192 and 20480. Expect three captures of
8192, 16384 and 4096 tokens. Confirm those counts in the ingestion ranges.
The last chunk has 16384 **history** rows. Reducing the threshold or changing
the chunk budget can change which steps are saved. The profiler flushes each
step even on a forward error. The inspected torch_npu 2.13 build synchronizes
once in `stop_trace`. Analysis runs offline to avoid a parser pool in the worker.

## Verify shutdown and export

After Ctrl-C returns, use the first shell before starting the other run.
Check that the server and worker PIDs have exited and the server log has no
resource tracker warnings. The semaphore comparison assumes an idle container.

```bash
root="$VLLM_ASCEND_TURBOQUANT_PROFILE_DIR"
diff -u "$root/before" <(find /dev/shm -maxdepth 1 -name 'sem.*' | sort)
ps -eo pid,ppid,stat,args | grep -E '[E]ngineCore|[V]LLM::Worker|[v]llm serve'
find "$root" -name 'profiler_info*.json' -o -name 'PROF_*'
(
    set -e
    shopt -s nullglob
    steps=("$root"/worker_*_step_*)
    test "${#steps[@]}" -eq 3
    for step in "${steps[@]}"; do
        timeout 300s python -c 'import sys, torch_npu; torch_npu.profiler.analyse(sys.argv[1], max_process_number=1)' "$step"
        traces=("$step"/*/ASCEND_PROFILER_OUTPUT/trace_view.json)
        test "${#traces[@]}" -eq 1 && test -s "${traces[0]}" || exit 1
        grep -q 'tq::prefill_step' "${traces[0]}"
    done
)
find "$root" \( -name trace_view.json -o -name 'op_summary*.csv' -o -name kernel_details.csv \)
```

If CANN CSVs are missing, export the retained raw data separately with
`find "$root" -type d -name 'PROF_*' -exec msprof --export --type=text --output={} \;`.
Keep the raw directories until both CPU ranges and device kernels are visible.
Check free space before each run. Trace size still depends on the work in each step.

## Attribute prefill time

Open each merged `trace_view.json` in Perfetto or Chrome tracing. Use the
framework-to-device flow links and the matching CANN task timestamps in
`op_summary*.csv`. Python ranges appear in the merged trace. CANN task spelling
varies by build. Compare the same step and layer across A and B.

| What to check | Range or operator |
| --- | --- |
| Eligibility | Under `tq::prefill_step`, inspect `tq::reshape_and_cache` and `tq::ingestion` for `kernel_stages`, `quant_mode=1`, `phase=PREFILL`, `num_actual_tokens`, `num_requests=1`, `trusted_prefill_slots`. Separate decode steps are excluded. |
| Actual dispatch | `tq::reshape_and_cache_prefill` and `tq::dispatch stage=npu_turboquant_reshape_and_cache_a8 impl=custom_op` (A) or `impl=pytorch` (B). Dispatch tags identify the selection only. Reject an A run that falls back. |
| Native write | `tq::_ingest_prefill_with_kernels`, `tq::_kernel_cache_prefill`, `turboquant_ops::npu_turboquant_reshape_and_cache_a8`, `turboquant_reshape_and_cache_bf16` or `turboquant_reshape_and_cache_bf16_wide`. Tail waves may use `tq::reshape_scatter_decode` and `turboquant_reshape_scatter_aiv`. |
| Reference LM4 | `tq::_reference_reshape_and_cache_prefill` → `tq::write_slots` → `tq::quantize_lloyd_max` and `tq::pack`. Compare K and V encoding, reductions and indexed stores. |
| First chunk | `tq::_forward_prefill_no_cache` → `tq::_run_dense_attention`. Look for `npu_fused_infer_attention_score` or `npu_fused_infer_attention_score_v2`. |
| History | `tq::_gather_dense_kv rows=16384 workspace_rows=4096 overflow=True` → `tq::gather` → `tq::gather_pages_nz` → `tq::unpack` and `tq::pack` (repack). Then `tq::dequantize_cache`, `tq::unpack_and_dequantize`, `tq::dequantize`, `tq::inverse_rotate`. Eligible smaller prefixes use `tq::reconstruct_live_nz`. Zero workspace rows indicate missing scratch. |
| Continuation | Count `tq::_run_dense_attention` under `tq::_prefill_rows`. Expect 32 calls per full-attention layer for 4096 queries at 128 per tile. Check mask preparation and gaps between calls. |
| GDN | Separate `tq::gdn.causal_conv1d_fn`, `tq::gdn.fla.chunk_gated_delta_rule_fwd` and `tq::gdn.npu_chunk_gated_delta_rule` from `tq::gdn.triton.chunk_gated_delta_rule` or `tq::gdn.checkpoint`. |
| Waits | Inspect `aten::item`, `aten::_local_scalar_dense`, `aclrtMemcpy`, `aclrtSynchronizeStream`, `aclrtSynchronizeDevice` and D2H copies. Separate the profiler's terminal synchronization from waits inside a range. |

Use the device critical path across both long-prompt steps. Avoid adding
nested host times or overlapping kernel times. For absolute TTFT repeat the
same requests with profiling off. These traces omit API queueing, tokenization
and the separate sampling call.
