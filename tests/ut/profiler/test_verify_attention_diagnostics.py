# SPDX-License-Identifier: Apache-2.0
"""Run the real shell/probe/export pipeline against a local test server."""

import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux") or not all(shutil.which(x) for x in ("curl", "setsid", "bash")),
    reason="Linux serving harness",
)

SERVER = r"""#!/usr/bin/env python
import json
import os
import signal
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

mode = bool(int(os.environ["ENABLE_TURBOQUANT"]))
profile = bool(int(os.environ["VLLM_ASCEND_TURBOQUANT_PROFILE_PREFILL"]))
root = Path(os.environ["VLLM_ASCEND_TURBOQUANT_PROFILE_DIR"])
port = int(sys.argv[sys.argv.index("--port") + 1])
print("starting", flush=True)

class Handler(BaseHTTPRequestHandler):
    count = 0

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        if self.path == "/metrics":
            self.wfile.write(f'vllm:request_queue_time_seconds_count {Handler.count}\n'.encode())
            self.wfile.write(f'vllm:request_queue_time_seconds_sum {Handler.count * 0.125}\n'.encode())

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        self.end_headers()
        if self.path == "/tokenize":
            self.wfile.write(json.dumps({"tokens": [5] * len(request["prompt"])}).encode())
            return
        assert request["stream"] != profile
        if not profile:
            Handler.count += 1
            self.wfile.write(b'data: {"choices":[{"text":""}]}\n\n')
            self.wfile.write(b'data: {"choices":[{"token_ids":[0]}]}\n\ndata: [DONE]\n')
            return
        step = root / "worker_7_step_1_abc"
        (step / "worker_ascend_pt" / "PROF_1").mkdir(parents=True)
        meta = dict(step=1, phase="prefill", scheduled_tokens=len(request["prompt"]), prefix_tokens=0,
                    turboquant=mode, quant_mode=int(mode), prompt_hash=None, completed=True,
                    attention_blocks=[dict(backend="TurboQuant", manager=1024, kernel=128, precision_window=0)]
                    if mode else [])
        (step / "capture.json").write_text(json.dumps(meta))
        self.wfile.write(b'{"choices": []}')

def stop(*args):
    print("mode=abort")
    print("multiprocessing.resource_tracker: leaked semaphores")
    if sys.argv[2] == "broken":
        print("EngineDeadError")
    sys.exit(0)

signal.signal(signal.SIGTERM, stop)
if not mode and profile:
    child = subprocess.Popen(["sleep", "120"], start_new_session=True)
    (root.parent / "detached").write_text(str(child.pid))
HTTPServer(("127.0.0.1", port), Handler).serve_forever()
"""

MSPROF = """#!/usr/bin/env bash
set -eu
[[ "$1" == --export=on && "$2" == --type=text ]]
cd "${3#--output=}"
printf 'Name,Stream ID,Start Time(us),Duration(us)\\nFusedInferAttentionScore,1,100,20\\n' >task_time.csv
"""


def test_run_and_retry(tmp_path, monkeypatch):
    (tmp_path / "python").symlink_to(sys.executable)
    for name, body in (("vllm", SERVER), ("msprof", MSPROF)):
        exe = tmp_path / name
        exe.write_text(body)
        exe.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    out = tmp_path / "run"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])

        def run(directory, *args, reuse=False, model="test", ok=True):
            result = subprocess.run(
                ["bash", "benchmarks/scripts/verify_attention_diagnostics.sh", model, directory, port, *args],
                env={**os.environ, "REUSE_BASELINE": str(int(reuse))},
                capture_output=True,
                text=True,
                timeout=45,
                cwd=Path(__file__).resolve().parents[3],
            )
            assert (result.returncode == 0) == ok, (result.stdout, result.stderr)
            return result.stderr

        sock.listen()
        assert "Address already in use" in run(tmp_path / "busy", ok=False)
    assert "WARNING: resource_tracker" in run(out)
    status = Path("/proc") / (out / "detached").read_text() / "stat"
    assert not status.exists() or ") Z " in status.read_text()
    run(out, ok=False)
    run(out, reuse=True)
    for root in (out, next(out.glob("retry-*"))):
        for suffix in ("md", "json", "csv"):
            assert (root / f"export/comparison.{suffix}").stat().st_size
    assert not list(tmp_path.glob("attention-export-*"))
    assert "EngineDeadError" in run(tmp_path / "fail", model="broken", ok=False)
    assert not (tmp_path / "fail/lm4.log").exists()
    run(tmp_path / "stream", "8192", "2", "2")
    result = json.loads((tmp_path / "stream/export/ttft.json").read_text())
    assert result["baseline"]["server_mean_us"] == {"request_queue_time": 125000}
    assert result["lm4"]["concurrency"] == 2
    assert result["lm4"]["ttft_us"]["count"] == result["baseline"]["ttft_us"]["count"] == 2
