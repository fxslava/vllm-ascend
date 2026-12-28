# Profile baseline and TurboQuant prefill on v0.34.0

Keep diagnostics on `codex/tq-compact-e8-34-debug`. Rebase its commits onto
`codex/tq-compact-e8-34` when the serving backend changes. Build the native
extension and install the Python package from the same debug revision.
The LM4 build enables `ASCEND_TQ_DECODE_TELEMETRY` by default. Host tiling
probes use `probe_page` and `probe_tile` to isolate a tile. Leave the page
unset for ordinary decode. Optional slot checks can synchronize the device
and bypass fast gathers. Disable them for timing runs.

Use one profiler per worker process. Set environment variables before startup.

| Variable | Default | Scope |
| --- | --- | --- |
| `TURBOQUANT_PROFILE` | `0` | Profile eager LM4 attention forwards. Traces are written to `./turboquant_traces`. |
| `VLLM_ASCEND_TURBOQUANT_TRACE` | `0` | Trace dispatch choices, tensor metadata and host phase timings. |
| `VLLM_ASCEND_TURBOQUANT_VALIDATE_SLOTS` | `0` | Compare live slots with the block table and inspect native batch strip alignment. This copies device metadata to the host. |

## Compare the same prompt on Ascend 950PR

Run inside `vllm_ascend_v034_test` with CANN 9.3.0.P031, this checkout installed,
the native LM4 extension built and one idle visible device. Use a fresh output
directory. From the repository root run

```bash
bash benchmarks/scripts/verify_attention_diagnostics.sh /models/Qwen3.5-27B-w8a8-mtp /tmp/attention-ab
```

The check starts and stops two single-rank servers sequentially. Both receive
the same synthetic 8192-token prompt, BF16 activations, one output token,
prefix caching off, no speculative decoding and no SWA. The checkpoint name
can include MTP. The harness leaves graph selection and block sizing to the
engine. It requires exported FIA tasks on both sides and LM4 geometry of
1024/128 without a precision ring. EngineDeadError is fatal. A resource tracker
leak after abort is a warning. The harness stops its own session and detached
workers, checks the port before and after each mode and refuses to kill
unrelated servers. Keep logs, probe data and traces inside the profiling zone.

If baseline finished before an interrupted profile, use the same command with
`REUSE_BASELINE=1`. The harness requires the baseline log, capture and probe
request, checks the saved model path when available and prints the new
`retry-*` directory. Verify the same weights and settings for legacy runs.
The default rejects an existing output directory.

### Measure user-visible latency separately

Arguments after the directory are port, input tokens, streaming trials and
concurrency. Zero trials selects profiling. A positive trial count disables
profiling in both servers, warms up once and writes `export/ttft.json`.
Both sides use identical prompt token IDs. The client measures
from HTTP submission through the first generated token and through stream
completion. Separate synthetic prompt construction and tokenization are
excluded. The optional server histogram means cover only counters whose
count advanced by exactly the trial count. Missing metrics are unknown.
Concurrency sets both the client limit and maximum server sequences.

```bash
check=benchmarks/scripts/verify_attention_diagnostics.sh
model=/models/Qwen3.5-27B-w8a8-mtp
bash "$check" "$model" /tmp/time-8k 8000 8192 5
bash "$check" "$model" /tmp/time-17k 8000 17408 5
bash "$check" "$model" /tmp/time-17k-c4 8000 17408 8 4
bash "$check" "$model" /tmp/profile-17k 8000 17408
run=/tmp/profile-17k
python benchmarks/scripts/attention_diagnostics.py compare "$run/export/baseline" "$run/export/lm4" \
    "$run/continuation" --step 2 --probe-requests "$run"/probe-{baseline,lm4}/tokens-17408.request.json
```

With a 16384-token chunk budget the last run targets a 1024-token continuation.
Check the recorded prefix and scheduled lengths. Chunks below the 256-token
capture minimum, mixed batches and separate decode steps are excluded.
Compare per-kernel buckets and host block-table and slot preparation across
isolated lengths. Concurrent trials measure request latency and queue effects.
They cannot isolate mixed-batch kernel time.

To collect just the comparison on the host when permitted, run

```bash
docker cp vllm_ascend_v034_test:/tmp/attention-ab/export/comparison.md .
docker cp vllm_ascend_v034_test:/tmp/attention-ab/export/comparison.json .
docker cp vllm_ascend_v034_test:/tmp/attention-ab/export/comparison.csv .
```

## Convert existing captures

For ais_bench use the same bounded worker controls below in **both** servers.
Use separate roots, one worker per root. Set `ENABLE_TURBOQUANT=0` and unset
the codec selector for baseline. Use `ENABLE_TURBOQUANT=1`,
`VLLM_ASCEND_TURBOQUANT_QUANT_MODE=LM4` and
`TURBOQUANT_KERNEL_STAGES=reshape_and_cache,scatter,decode` for LM4.
Do not start msprof recording concurrently. Send the same single-request
prompt after startup. Only qualifying chunks advance the capture index.
Shut down the servers before running the helper.

```bash
tool=benchmarks/scripts/attention_diagnostics.py
python "$tool" pair /tmp/base-raw /tmp/lm4-raw /tmp/ab-report --step 1
# Compare another captured step without converting again.
python "$tool" compare /tmp/ab-report/baseline /tmp/ab-report/lm4 /tmp/ab-step2 --step 2
# Standalone conversion also accepts one PROF_* or *_ascend_pt folder.
python "$tool" export /tmp/old-run/PROF_example /tmp/converted
```

Use new output directories outside the input trees. Each worker writes
`capture.json` next to its raw step after profiler stop. It carries a digest of
host prompt IDs when available. `prompt_ids_source` records their representation.
Comparison checks step, phase, prefix and scheduled lengths and requires equal
digests by default. The script passes `--probe-requests BASE_JSON LM4_JSON`
to compare complete saved requests and verify any available worker digests.
For legacy dumps without either digest or saved requests, `--allow-unhashed`
explicitly accepts two absent hashes and labels prompt identity unverified.
One missing or two conflicting hashes fail this override. No sidecar is edited.
Capture the initial chunk for continuation comparisons.

The helper reuses existing exports or stages one dump in a physical temporary
directory. Allow disk space for the copy and converted files. Select a linked
run by its root path. Links inside the payload are rejected to avoid copying
unrelated files. Each attempt uses a fresh temporary copy, removed on
success, failure or handled termination. CANN 9.3 tries
`msprof --export=on --type=text` first and then `--type=all` without simultaneous
parse. PyTorch dumps can fall back to a callable `torch_npu.profiler.analyse`
in a separate process. An `analysis` module alone does not qualify. A failed
conversion exits nonzero and preserves the input.

Each `{baseline,lm4}/step_N/` contains normalized `task_time.csv`,
`categories.csv`, `top_kernels.csv`, `summary.json` and a local
`trace_view.json` when available. `comparison.md` and `comparison.json`
compare the selected step. The CSV gives LM4 minus baseline time and
LM4/baseline ratios for matched categories. Missing values stay blank.
Use one device task source per step in priority
order of kernel_details, op_summary, task_time, then device trace events.
Times are microseconds. The p90 uses nearest rank. Cache write histogram
bins are disjoint, labeled by inclusive upper bound. Inspect the per-kernel
breakdown before attributing a second peak to one writer.

Logical FIA submissions include shapes and host-provided sequence lengths.
FULL graph replay can bypass Python calls. Device task counts and durations
are separate. The graph policy can include FULL while an individual prefill
step executes PIECEWISE. The KV budget is the worker's scheduler-facing value.
Capacity uses the upstream concurrency estimate and can be unavailable.
Uncovered gaps use the union of recorded tasks on one device. For nonempty
gaps, `top_gaps.csv` lists bounding tasks, streams, times and selected overlapping
events. Inspect `timeline.p90_gap` and `timeline.gaps_by_stream` for the
nearest-rank boundary and same-stream versus cross-stream distributions.
Missing timestamps yield unknown gaps. Unrecorded work may fill gaps.
Compare sync event sum with `timeline.sync_coverage`, which merges overlapping
waits before intersecting device work and gaps. Check that clocks agree.
Coincidence cannot prove a stall. Worker-only traces can omit EngineCore,
queueing and flush events. `profiler_stop_us` includes terminal synchronization
and flush. Host preparation timers can nest within `worker_submit_us`.
Keep these measurements separate from TTFT.

## Isolate LM4 writers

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
export ENABLE_TURBOQUANT=1 VLLM_ASCEND_TURBOQUANT_QUANT_MODE=LM4
unset TURBOQUANT_PROFILE VLLM_ASCEND_TURBOQUANT_TRACE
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
# After the probe, stop A with Ctrl-C, inspect it below, then run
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

## Optional manual inspection of worker ranges

For automatic conversion use the helper above. To inspect the original profiler
outputs manually after Ctrl-C, check that server and worker PIDs have exited.
Inspect resource tracker warnings separately. The semaphore comparison
assumes an idle container.

```bash
root="$VLLM_ASCEND_TURBOQUANT_PROFILE_DIR"
diff -u "$root/before" <(find /dev/shm -maxdepth 1 -name 'sem.*' | sort)
ps -eo pid,ppid,stat,args | grep -E '[E]ngineCore|[V]LLM::Worker|[v]llm serve'
find "$root" -name 'profiler_info*.json' -o -name 'PROF_*'
python benchmarks/scripts/attention_diagnostics.py export "$root" "$root-export"
find "$root-export" -name trace_view.json -o -name task_time.csv
```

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
| Reference LM4 | `tq::_write_slots` → `tq::write_slots` → `tq::quantize_lloyd_max` and `tq::pack`. Compare K and V encoding, reductions and indexed stores. |
| First chunk | `tq::_forward_prefill_no_cache` → `tq::_run_dense_attention`. Look for `npu_fused_infer_attention_score` or `npu_fused_infer_attention_score_v2`. |
| History | `tq::_gather_dense_kv rows=16384 workspace_rows=4096 overflow=True` → `tq::gather` → `tq::gather_pages_nz` → `tq::unpack` and `tq::pack` (repack). Then `tq::dequantize_cache`, `tq::unpack_and_dequantize`, `tq::dequantize`, `tq::inverse_rotate`. Eligible smaller prefixes use `tq::reconstruct_live_nz`. Zero workspace rows indicate missing scratch. |
| Continuation | Count `tq::_run_dense_attention` under `tq::_prefill_rows`. For 4096 queries in one continuation, expect 1 TND, 4 BSND-1024 or 32 BSND-128 calls per full-attention layer. |
| GDN | Separate `tq::gdn.causal_conv1d_fn`, `tq::gdn.fla.chunk_gated_delta_rule_fwd` and `tq::gdn.npu_chunk_gated_delta_rule` from `tq::gdn.triton.chunk_gated_delta_rule` or `tq::gdn.checkpoint`. |
| Waits | Inspect `aten::item`, `aten::_local_scalar_dense`, `aclrtMemcpy`, `aclrtSynchronizeStream`, `aclrtSynchronizeDevice` and D2H copies. Separate the profiler's terminal synchronization from waits inside a range. |

Use the device critical path across both long-prompt steps. Avoid adding
nested host times or overlapping kernel times. For absolute TTFT repeat the
same requests with profiling off. These traces omit API queueing, tokenization
and the separate sampling call.

## Wide continuation prefill

The default `--additional-config '{"turboquant_continuation":"tnd"}'` processes
each causal continuation with more than one live query in one dense TND FIA
call. The sequence lengths are `[Q]` and `[P+Q]` for P historical tokens.
Mode 3 uses the upstream 2048 × 2048 causal template and aligns the last
query with the last key. Query i can attend through key P+i. The backend
reconstructs the prefix once and appends the original BF16 K/V. A precision
window still evicts after attention. This choice leaves fresh prompts, single
rows, decode, visibility masks and legacy sink/tail execution unchanged.

| Value | Selection | FIA calls at Q = 768 / 1024 / 4096 |
| --- | --- | --- |
| `tnd` | Default, compact causal template | 1 / 1 / 1 |
| `bsnd1024` | Bounded explicit mask | 1 / 1 / 4 |
| `bsnd128` | Original explicit mask for comparisons | 6 / 8 / 32 |

The worker logs the selection once. Noncausal attention and absent or
incompatible causal templates select `bsnd1024` with a warning. A failed
continuation call propagates the error. To test another API, restart with
`TURBOQUANT_FIA_VERSION=v2`. To test another layout, change the additional
configuration before startup. Neither BSND span depends on cache pages.

### Standalone attention benchmark on Ascend950

Use the existing nightly v0.34.0-a5 environment. Run on an idle device
without the server. Check the local head counts against the checkpoint.
The benchmark runs the production attention helper directly, including
Q=1 and P=0 as isolated controls. All modes share the same synthetic BF16
inputs. This isolates attention after reconstruction from both codecs.

```bash
python -m pytest -q tests/ut/attention/test_swa_sink_prefill_npu.py
probe=benchmarks/scripts/benchmark_turboquant_continuation.py
python "$probe" --heads 24 --kv-heads 4 --head-size 256 --iterations 10 > attention.jsonl
python "$probe" --prefixes 16384 --queries 768 1024 4096 --iterations 20 > continuation.jsonl
```

By default the sweep covers Q = 1, 127, 128, 129, 256, 512, 768, 1024,
2048, 4096 and 16384 with P = 0, 127, 1025 and 65536−Q. Each row reports
device median and p95 latency, synchronized wall median, query tokens/s,
calls per iteration, max/mean absolute error and cosine against BSND-128.
Peak temporary bytes measure the allocator high-water mark above resident
inputs, output and mask. The 4 MiB compact template is reported separately.
External runtime allocations can escape the torch allocator. A BSND-1024
mask at 65536 keys takes up to 64 MiB per live tile. Recheck accuracy with
the on-device boundary test before interpreting timing.

The worker's bounded offline profiler disables AI Core counters. Collect
the isolated benchmark's Level1 PipeUtilization pass separately. One extra
forward per process is captured after timing. Use one CSV from each capture
to avoid counting the same tasks twice.

```bash
root=$(mktemp -d /tmp/tq-fia-XXXXXXXX)
for mode in bsnd128 bsnd1024 tnd; do
    python "$probe" --queries 4096 --prefixes 16384 --modes "$mode" \
        --profile-dir "$root/$mode" > "$root/$mode.jsonl"
    find "$root/$mode" \( -name kernel_details.csv -o -name 'op_summary*.csv' \)
done
# Set CSV to one of the exported files above.
python benchmarks/scripts/summarize_turboquant_fia.py "$CSV"
```

Inspect the matching `tq::continuation_*` range and task timestamps in
`trace_view.json`. Compare Stream ID, Block Dim, Cube/MAC and Vector pipeline
ratios, idle gaps and the critical path. The reader preserves per-task
counter labels and units. Missing metrics are unknown. Check op_summary
or repeat the counter pass if kernel_details omits them. A zero from a
capture without counters cannot establish idle cores. FIA submissions and
device task counts can differ.

### End-to-end throughput and time to first token

Start a fresh server for each codec, precision setting and attention mode
with profiling off. Run the following in Bash with MODEL set to the local
checkpoint. Set CODEC to LM4 or E8, SPW to 0 or 1, and MODE to each table
value. Use the same prebuilt extensions throughout.

```bash
export CODEC=LM4 SPW=0 MODE=tnd
export ENABLE_TURBOQUANT=1 VLLM_ASCEND_TURBOQUANT_QUANT_MODE="$CODEC"
unset TURBOQUANT_OPS_NAMESPACE
unset VLLM_ASCEND_TURBOQUANT_PROFILE_PREFILL TURBOQUANT_PROFILE VLLM_ASCEND_TURBOQUANT_TRACE
export TURBOQUANT_KERNEL_STAGES=reshape_and_cache,scatter,decode
if [ "$CODEC" = E8 ]; then export TURBOQUANT_KERNEL_STAGES=scatter,decode; fi
extra=$(python -c 'import json, os; print(json.dumps(dict(turboquant_continuation=os.environ["MODE"], turboquant_hybrid=os.environ["SPW"]=="1")))')
vllm serve "$MODEL" --served-model-name tq --host 127.0.0.1 --port 8000 \
    --quantization ascend --dtype bfloat16 --tensor-parallel-size 1 --kv-cache-dtype auto \
    --max-model-len 65536 --max-num-batched-tokens 16384 --max-num-seqs 1 \
    --enable-chunked-prefill --no-enable-prefix-caching --enforce-eager --additional-config "$extra"
```

In the client shell set MODEL, CODEC, SPW and MODE to the same values.
With a 16384-token first step these prompt lengths target continuations
of 768, 1024 and 4096. Verify actual token counts and the chosen route
with a separate worker capture. Use the matching server log to check
for fallbacks.

```bash
for length in 17152 17408 20480; do
    result="tq-$CODEC-$SPW-$MODE-$length.json"
    vllm bench serve --backend openai --base-url http://127.0.0.1:8000 \
        --model "$MODEL" --served-model-name tq --dataset-name random --seed 1234 \
        --random-input-len "$length" --random-output-len 1 --max-concurrency 1 \
        --num-warmups 3 --num-prompts 20 --percentile-metrics ttft \
        --save-result --result-dir . --result-filename "$result"
    python -c 'import json, sys; r=json.load(open(sys.argv[1])); print("input tok/s", r["total_input_tokens"]/r["duration"], "median TTFT ms", r["median_ttft_ms"])' "$result"
done
```

Check successful request counts. The measured prompt throughput includes
server and client overhead. Compare warm runs at fixed scheduler settings.
Use longer generations separately to check decode latency.
