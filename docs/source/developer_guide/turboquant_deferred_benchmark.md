# Benchmark deferred TurboQuant prefill on Ascend 950

Use the existing nightly A5 container, the matching editable plugin checkout and its prebuilt Ascend 950 extension.
Run on an idle NPU. Record the Git revision, CANN and torch_npu versions, model revision and device.
Use separate processes for each configuration. The commands below run in Bash from the checkout root.

## One attention layer

The synthetic probe runs production TurboQuant metadata preparation and attention with deterministic BF16 projections,
one request and sequential physical blocks. The two generic base constructors receive synthetic engine attributes.
It uses the actual cache views, BF16 pool, native writers and decode operators. It excludes projection computation,
Mamba, scheduling, tokenization and sampling. The default local geometry is 24 query heads, four KV heads and
head dimension 256. Check the checkpoint and adjust `--heads` if needed.

Run this setup in the shell that will launch the probe or server.

```bash
set -eo pipefail
export ENABLE_TURBOQUANT=1
unset VLLM_ASCEND_TURBOQUANT_QUANT_MODE TURBOQUANT_OPS_NAMESPACE
unset VLLM_ASCEND_TURBOQUANT_TRACE TURBOQUANT_PROFILE VLLM_ASCEND_TURBOQUANT_PROFILE_PREFILL
unset VLLM_ASCEND_TURBOQUANT_VALIDATE_SLOTS
select_codec() {
    export TURBOQUANT_QUANT_MODE="$1"
    case "$1" in
        LM4) export TURBOQUANT_KERNEL_STAGES=reshape_and_cache,scatter,decode ;;
        E8) export TURBOQUANT_KERNEL_STAGES=scatter,decode ;;
        *) return 1 ;;
    esac
}
```

The complete matrix includes 8K, 16K, 32K, 64K and 128K prompts in 8192-token chunks.
The probe requests a shared pool equal to each prompt length in deferred mode and zero tokens in baseline mode.
An extra run with `--lengths 16391` exercises a seven-token tail and rounding to 16,512 pool tokens.

```bash
mkdir -p tq-results
for codec in LM4 E8; do
    select_codec "$codec"
    for window in 0 128; do
        for mode in baseline deferred; do
            result="tq-results/layer-$codec-$window-$mode"
            python benchmarks/scripts/benchmark_turboquant_deferred.py \
                --mode "$mode" --window "$window" --chunk 8192 --device npu:0 \
                --lengths 8192 16384 32768 65536 131072 --decode 16 \
                --warmup 1 --iterations 3 --seed 1234 | tee "$result.log" | grep '^{' > "$result.jsonl"
        done
    done
done
```

Compare medians across measured iterations for each prompt length and chunk index. The probe synchronizes before
and after each step. This intentionally serializes steps, so use the serving run below to assess real throughput.

| JSON field | Interpretation |
|---|---|
| `wall_ms` | Host wall time through NPU completion, including metadata preparation, attention and any writes. |
| `finalization_ms` | NPU event interval around the final compressed writer and any precision-ring commit. Destination planning contributes to wall time separately. Null outside deferred finalization. |
| `bf16_cosine` | Cosine of the chunk output against causal TND mode 3 FIA over original BF16 K/V. Measured outside the timer on iteration zero. |
| `pool_requested_tokens`, `pool_aligned_tokens`, `pool_pages` | Requested capacity, usable capacity after rounding up and number of 128-token pages. |
| `persistent_cache_bytes`, `pool_bytes`, `pool_reserved_bytes` | Per-layer cache planes including any precision ring, BF16 storage including its slot map, and planner reservation including allocator overhead. |
| `peak_allocated_bytes`, `temporary_peak_bytes` | Peak NPU tensor allocation during the step and increase above the resident allocation at entry. Resident memory includes synthetic inputs and reusable workspaces. |
| `calls` | Invocation counts. Missing keys mean zero. `_gather_dense_kv` includes optimized NZ reconstruction. `gather` can be nested inside it. `read_e8_packets` counts packet-plane reads. Keep these counters separate. |
| `layer_prefill_tokens_per_s`, `layer_decode_tokens_per_s` | Serial eager rates over one complete prompt and its decode steps, respectively. |

For admitted requests, expect zero compressed history reads during prefill, no early writers and exactly one
`_finalize_deferred` per prompt per layer. Multiple `write_e8_slots`, `_kernel_cache_prefill` or
`_kernel_cache_decode` calls can implement a single finalization in bounded batches. The probe fails on early
writes, history reads or a missing or repeated finalization. Retain the last chunk in all total latency calculations.

## Full model serving

Start a fresh server for each codec, window and mode. Use the same model and scheduler options throughout.
For 16 full-attention layers with four local KV heads of dimension 256, one worker needs 65536 BF16 KV bytes
plus eight slot bytes per token. The example requests 131072 shared tokens for the longest prompt.
This needs 8590983168 bytes of backing storage plus allocator headroom on that worker.
Check the logged pool size and available compressed cache capacity before submitting the longest request.
Use a checkpoint supporting the requested context. Add the checkpoint's weight quantization options if needed.

```bash
export MODEL=/path/to/Qwen3.5-27B
export CODEC=LM4 WINDOW=128 MODE=deferred
select_codec "$CODEC"
extra=$(python - <<'PY'
import json
import os

tokens = {"baseline": 0, "deferred": 131072}[os.environ["MODE"]]
config = {"turboquant_deferred_prefill_tokens": tokens}
window = int(os.environ["WINDOW"])
if window:
    config["swa_sink_prefill"] = {"enabled": True, "mode": "precision", "swa_window": window}
print(json.dumps(config))
PY
)
vllm serve "$MODEL" --served-model-name tq --host 127.0.0.1 --port 8000 \
    --tensor-parallel-size 1 --dtype bfloat16 --kv-cache-dtype auto \
    --max-model-len 132096 --max-num-batched-tokens 8192 --max-num-seqs 1 \
    --enable-chunked-prefill --no-enable-prefix-caching --additional-config "$extra"
```

After startup, set the same `MODEL`, `CODEC`, `WINDOW` and `MODE` in a second shell.
Run the one-output-token pass to measure TTFT and input throughput. Run the 128-output-token pass for
inter-token latency and output throughput. Use the same graph policy for each baseline/deferred pair.
Capture the server's selected graph mode and any capacity errors.

```bash
mkdir -p tq-results
for length in 8192 16384 32768 65536 131072; do
    for output in 1 128; do
        metrics=ttft
        if [ "$output" -gt 1 ]; then metrics=ttft,tpot,itl; fi
        vllm bench serve --backend openai --base-url http://127.0.0.1:8000 \
            --model "$MODEL" --served-model-name tq --dataset-name random --seed 1234 \
            --random-input-len "$length" --random-output-len "$output" --random-range-ratio 1 \
            --ignore-eos --max-concurrency 1 --num-warmups 2 --num-prompts 10 \
            --percentile-metrics "$metrics" --save-result --result-dir tq-results \
            --result-filename "serve-$CODEC-$WINDOW-$MODE-$length-$output.json"
    done
done
```

Verify completed request counts and actual token lengths before comparing results. Report TTFT and time per
output token separately. Output throughput includes prefill. At concurrency one, use 1000 divided by mean
time per output token in milliseconds for the decode rate. Record whole-worker peak memory using the same
external NPU monitor for both runs. The synthetic layer's allocator peak excludes model weights and recurrent state.
