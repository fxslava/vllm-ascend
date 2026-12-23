#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run from the checkout in an idle single-NPU container.
set -euo pipefail

model=${1:?Usage: bash verify_attention_diagnostics.sh MODEL NEW_DIRECTORY [PORT]}
out=${2:?Choose a new directory outside the checkout}
port=${3:-8000}
url="http://127.0.0.1:$port"
mkdir -m 700 -- "$out"
if curl -s --max-time 2 "$url/health" >/dev/null; then
    echo "Port $port already in use" >&2
    exit 1
fi

export VLLM_ASCEND_TURBOQUANT_PROFILE_PREFILL=1
export VLLM_ASCEND_TURBOQUANT_PROFILE_MIN_TOKENS=256
export VLLM_ASCEND_TURBOQUANT_PROFILE_MAX_CAPTURES=1
unset TURBOQUANT_PROFILE VLLM_ASCEND_TURBOQUANT_TRACE VLLM_ASCEND_TURBOQUANT_QUANT_MODE TURBOQUANT_OPS_NAMESPACE
unset TURBOQUANT_QUANT_MODE TURBOQUANT_KERNEL_STAGES
pid=
stop_server() {
    if [[ -n "$pid" ]]; then
        kill -TERM "$pid" 2>/dev/null || true
        local status=0
        wait "$pid" || status=$?
        pid=
        if (( status == 143 )) && grep -q 'Application shutdown complete' "$log"; then
            return 0
        fi
        return "$status"
    fi
}
trap 'stop_server || true' EXIT

for mode in baseline lm4; do
    export VLLM_ASCEND_TURBOQUANT_PROFILE_DIR="$out/$mode"
    export ENABLE_TURBOQUANT=0
    if [[ "$mode" == lm4 ]]; then
        export ENABLE_TURBOQUANT=1 TURBOQUANT_QUANT_MODE=LM4 TURBOQUANT_KERNEL_STAGES=reshape_and_cache,scatter,decode
    fi
    log="$out/$mode.log"
    echo "Starting $mode, see $log"
    vllm serve "$model" --served-model-name diagnostics --host 127.0.0.1 --port "$port" \
        --quantization ascend --tensor-parallel-size 1 --dtype bfloat16 --kv-cache-dtype auto \
        --max-model-len 32768 --max-num-batched-tokens 16384 --max-num-seqs 1 \
        --enable-chunked-prefill --no-enable-prefix-caching \
        --additional-config '{"swa_sink_prefill":{"enabled":false},"turboquant_hybrid":false}' >"$log" 2>&1 &
    pid=$!
    deadline=$((SECONDS + 900))
    until curl -fs --max-time 3 "$url/health" >/dev/null; do
        if ! kill -0 "$pid" 2>/dev/null || (( SECONDS >= deadline )); then
            tail -40 "$log" >&2
            exit 1
        fi
        sleep 2
    done
    python benchmarks/scripts/probe_turboquant_completion.py --base-url "$url" --model diagnostics \
        --lengths 8192 --max-tokens 1 --timeout 600 --output-dir "$out/probe-$mode" >"$out/probe-$mode.log"
    stop_server
    if grep -Eq 'EngineDeadError|resource_tracker:.*leaked' "$log"; then
        echo "Unclean shutdown in $log" >&2
        exit 1
    fi
done

python benchmarks/scripts/attention_diagnostics.py pair "$out/baseline" "$out/lm4" "$out/export"
python - "$out/export/comparison.json" <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text())
for name, step in report.items():
    if step["capture"]["scheduled_tokens"] != 8192 or not step["categories"].get("fia"):
        sys.exit(f"Check prompt and FIA events for {name}")
blocks = report["lm4"]["capture"]["attention_blocks"]
if not any(b["manager"] == 1024 and b["kernel"] == 128 and b["precision_window"] == 0
           and "TurboQuant" in b["backend"] for b in blocks):
    sys.exit(f"Expected LM4 1024/128 without precision window, observed {blocks}")
PY
cat "$out/export/comparison.md"
