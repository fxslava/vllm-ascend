#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run from the checkout in an idle single-NPU Linux container.
set -euo pipefail
umask 077

model=${1:?Usage: bash verify_attention_diagnostics.sh MODEL NEW_DIRECTORY [PORT] [TOKENS] [TTFT_TRIALS] [CONCURRENCY]}
out=${2:?Choose a new directory outside the checkout}
port=${3:-8000}
tokens=${4:-8192}
trials=${5:-0}
concurrency=${6:-1}
url="http://127.0.0.1:$port"
reuse=${REUSE_BASELINE:-0}
if [[ ! $tokens =~ ^[1-9][0-9]{2,4}$ || ! $trials =~ ^(0|[1-9][0-9]*)$ || ! $reuse =~ ^[01]$ ||
    ! $concurrency =~ ^[1-9][0-9]*$ ]] ||
    (( tokens < 256 || tokens >= 32768 || (concurrency > 1 && concurrency > trials) )); then
    echo "Invalid tokens, trials, concurrency or reuse setting" >&2
    exit 2
fi
probe="tokens-$tokens.request.json"

check_log() {
    [[ -s "$1" ]] || { echo "Missing server log $1" >&2; return 1; }
    if grep -q 'EngineDeadError' "$1"; then
        echo "EngineDeadError in $1" >&2
        return 1
    fi
    if grep -Eq 'resource_tracker:.*leaked' "$1"; then
        echo "WARNING: resource_tracker reported leaked resources in $1" >&2
    fi
}

if (( reuse )); then
    if [[ ! -d "$out" || -L "$out" || -L "$out/baseline" || ! -s "$out/probe-baseline/$probe" ]] ||
        (( trials )) || ! compgen -G "$out/baseline/worker_*_step_1_*/capture.json" >/dev/null; then
        echo "REUSE_BASELINE needs a prior profile, capture and matching probe" >&2
        exit 1
    fi
    check_log "$out/baseline.log"
    if [[ -f "$out/model" && $(<"$out/model") != "$model" ]]; then
        echo "Baseline model mismatch" >&2
        exit 1
    fi
else
    mkdir -m 700 -- "$out"
fi
base=$(realpath -- "$out")
out=$base
if (( reuse )); then
    out=$(mktemp -d "$base/retry-XXXXXXXX")
    echo "Reusing $base/baseline, writing to $out"
fi
printf '%s\n' "$model" >"$out/model"

export VLLM_ASCEND_TURBOQUANT_PROFILE_PREFILL=$((trials == 0))
export VLLM_ASCEND_TURBOQUANT_PROFILE_MIN_TOKENS=256
export VLLM_ASCEND_TURBOQUANT_PROFILE_MAX_CAPTURES=$(((tokens + 16383) / 16384))
unset TURBOQUANT_PROFILE VLLM_ASCEND_TURBOQUANT_TRACE VLLM_ASCEND_TURBOQUANT_QUANT_MODE TURBOQUANT_OPS_NAMESPACE
unset TURBOQUANT_QUANT_MODE TURBOQUANT_KERNEL_STAGES

check_port() {
    python - "$port" <<'PY'
import socket
import sys
with socket.socket() as sock:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", int(sys.argv[1])))
    sock.listen()
PY
}

# Some workers make their own process groups. Limit cleanup to our session
# or detached children inheriting this mode's unique physical capture path.
owned_pids() {
    python - "$pid" "$VLLM_ASCEND_TURBOQUANT_PROFILE_DIR" <<'PY'
import os
import sys
from pathlib import Path
session = int(sys.argv[1])
marker = os.fsencode("VLLM_ASCEND_TURBOQUANT_PROFILE_DIR=" + sys.argv[2])
for proc in Path("/proc").glob("[0-9]*"):
    pid = int(proc.name)
    if pid in (os.getpid(), os.getppid()):
        continue
    try:
        if (proc / "stat").read_bytes().rsplit(b") ", 1)[1].startswith(b"Z "):
            continue
        if os.getsid(pid) == session or marker in (proc / "environ").read_bytes().split(b"\0"):
            print(pid)
    except OSError:
        continue
PY
}

pid=
stop_server() {
    [[ -n "$pid" ]] || return 0
    local status=0 deadline children signal child signal_wait=60
    kill -TERM "$pid" 2>/dev/null || true
    for signal in TERM KILL FAIL; do
        deadline=$((SECONDS + signal_wait))
        while true; do
            children=$(owned_pids) || return 1
            if [[ -z "$children" ]] || (( SECONDS >= deadline )); then break; fi
            if [[ "$signal" == TERM ]] && ! kill -0 "$pid" 2>/dev/null; then break; fi
            sleep 1
        done
        [[ -n "$children" ]] || break
        if [[ "$signal" == FAIL ]]; then
            echo "Server processes still alive: $children" >&2
            return 1
        fi
        echo "WARNING: sending $signal to remaining server processes $children" >&2
        while read -r child; do kill "-$signal" "$child" 2>/dev/null || true; done <<<"$children"
        signal_wait=10
    done
    wait "$pid" || status=$?
    pid=
    check_port
    check_log "$log"
    if (( status != 0 && status != 143 )); then
        echo "Server exited with status $status, see $log" >&2
        return 1
    fi
}
trap 'stop_server || true' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for mode in baseline lm4; do
    if [[ "$mode" == baseline && "$reuse" == 1 ]]; then continue; fi
    check_port
    if ps -eo stat=,comm= | awk '$1 !~ /^Z/ && $2 ~ /^VLLM::(EngineCor|Worker)/ {print; found=1} END {exit !found}' >&2; then
        echo "Unowned vLLM process detected. Use an idle container." >&2
        exit 1
    fi
    export VLLM_ASCEND_TURBOQUANT_PROFILE_DIR="$out/$mode"
    export ENABLE_TURBOQUANT=0
    if [[ "$mode" == lm4 ]]; then
        export ENABLE_TURBOQUANT=1 TURBOQUANT_QUANT_MODE=LM4 TURBOQUANT_KERNEL_STAGES=reshape_and_cache,scatter,decode
    fi
    log="$out/$mode.log"
    echo "Starting $mode, see $log"
    setsid vllm serve "$model" --served-model-name diagnostics --host 127.0.0.1 --port "$port" \
        --quantization ascend --tensor-parallel-size 1 --dtype bfloat16 --kv-cache-dtype auto \
        --max-model-len 32768 --max-num-batched-tokens 16384 --max-num-seqs "$concurrency" \
        --enable-chunked-prefill --no-enable-prefix-caching \
        --additional-config '{"swa_sink_prefill":{"enabled":false},"turboquant_hybrid":false}' >"$log" 2>&1 &
    pid=$!
    deadline=$((SECONDS + 900))
    until curl -fs --max-time 3 "$url/health" >/dev/null; do
        if ! kill -0 "$pid" 2>/dev/null || (( SECONDS >= deadline )); then
            tail -40 "$log" >&2
            exit 1
        fi
        sleep 1
    done
    python benchmarks/scripts/probe_turboquant_completion.py --base-url "$url" --model diagnostics \
        --lengths "$tokens" --max-tokens 1 --timeout 600 --output-dir "$out/probe-$mode" \
        --ttft-trials "$trials" --concurrency "$concurrency" >"$out/probe-$mode.log"
    stop_server
done

tool=benchmarks/scripts/attention_diagnostics.py
if (( trials )); then
    python "$tool" ttft "$base/probe-baseline/$probe" "$out/probe-lm4/$probe" "$out/export"
    exit
fi
python "$tool" pair "$base/baseline" "$out/lm4" "$out/export" \
    --probe-requests "$base/probe-baseline/$probe" "$out/probe-lm4/$probe"
python - "$out/export/comparison.json" "$tokens" <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text())
for name, step in report.items():
    if step["capture"]["scheduled_tokens"] != min(16384, int(sys.argv[2])) or not step["categories"].get("fia"):
        sys.exit(f"Check prompt and FIA events for {name}")
blocks = report["lm4"]["capture"]["attention_blocks"]
if not any(b["manager"] == 1024 and b["kernel"] == 128 and b["precision_window"] == 0
           and "TurboQuant" in b["backend"] for b in blocks):
    sys.exit(f"Expected LM4 1024/128 without precision window, observed {blocks}")
PY
cat "$out/export/comparison.md"
