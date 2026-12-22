"""Worker profiling contracts without an Ascend device."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention import turboquant_telemetry as telemetry
from vllm_ascend.attention.turboquant_v1 import _history_label, _ingestion_label
from vllm_ascend.profiler import turboquant_prefill as profile
from vllm_ascend.quantization.methods.kv_cache.turboquant.gqa import TurboQuantIngestionPhase, TurboQuantKernelStage


def batch(tokens, *, cached=False, decoding=False):
    return SimpleNamespace(
        num_scheduled_tokens={"req": tokens},
        scheduled_new_reqs=[] if cached else [SimpleNamespace(req_id="req")],
        scheduled_cached_reqs=SimpleNamespace(is_context_phase=lambda req: not decoding),
    )


@pytest.fixture
def capture(monkeypatch, tmp_path):
    monkeypatch.setenv("ENABLE_TURBOQUANT", "1")
    monkeypatch.setenv("TURBOQUANT_PROFILE", "0")
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_PROFILE_PREFILL", "1")
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_PROFILE_DIR", str(tmp_path))
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_PROFILE_MIN_TOKENS", "256")
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_PROFILE_MAX_CAPTURES", "3")
    backend = Mock()
    backend.is_capturing.return_value = False
    monkeypatch.setattr(profile, "NpuProfilerBackend", lambda: backend)
    worker = SimpleNamespace(profiler=None, vllm_config=SimpleNamespace(additional_config={}))
    return worker, backend


def test_disabled_identity(monkeypatch):
    monkeypatch.delenv("VLLM_ASCEND_TURBOQUANT_PROFILE_PREFILL", raising=False)
    assert profile.profile_prefill(batch) is batch
    assert telemetry.prefill_range()(batch) is batch


def test_offline_npu_export(monkeypatch):
    profiler = Mock()
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(profiler=profiler))
    telemetry.NpuProfilerBackend().open_session("traces", offline=True)
    profiler.tensorboard_trace_handler.assert_called_once_with("traces", analyse_flag=False)
    assert profiler.profile.call_args.kwargs["activities"] == [
        profiler.ProfilerActivity.CPU,
        profiler.ProfilerActivity.NPU,
    ]
    assert profiler.profile.call_args.kwargs["experimental_config"] is profiler._ExperimentalConfig.return_value


@pytest.mark.parametrize(("key", "invalid"), [("MIN_TOKENS", "1"), ("MAX_CAPTURES", "0"), ("DIR", "")])
def test_bad_limits(capture, monkeypatch, key, invalid):
    monkeypatch.setenv(f"VLLM_ASCEND_TURBOQUANT_PROFILE_{key}", invalid)
    with pytest.raises(ValueError, match="TurboQuant profiling"):
        profile.profile_prefill(batch)


def test_worker_filters_steps_and_exports_readable_ranges(capture, tmp_path):
    worker, backend = capture
    sessions = []

    def open_session(directory, *, offline):
        assert offline
        path = Path(directory) / "raw"
        (path / "PROF_test").mkdir(parents=True)
        (path / "profiler_info.json").write_text("{}")
        sessions.append(path)
        return torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU],
            on_trace_ready=lambda prof: prof.export_chrome_trace(str(path / "trace.json")),
        )

    backend.open_session.side_effect = open_session

    @telemetry.prefill_range("sample")
    def stage(output):
        return output

    step = profile.profile_prefill(lambda worker, scheduler_output: stage(scheduler_output))
    mixed = batch(4096)
    mixed.num_scheduled_tokens["decode"] = 1
    for output in (batch(1), batch(255), batch(512, cached=True, decoding=True), mixed):
        assert step(worker, output) is output
    backend.is_capturing.assert_not_called()
    backend.is_capturing.return_value = True
    step(worker, batch(512))
    backend.is_capturing.return_value = False
    backend.open_session.assert_not_called()
    for output in (batch(8192), batch(16384), batch(4096, cached=True), batch(4096)):
        assert step(worker, output) is output
        assert not telemetry.PREFILL_CAPTURE.get()
    assert len(set(sessions)) == len(sessions) == 3
    for index, path in enumerate(sessions, 1):
        assert path.parent.parent == tmp_path.resolve()
        trace = json.loads((path / "trace.json").read_text())
        names = {event.get("name") for event in trace["traceEvents"]}
        assert {"tq::sample", f"tq::prefill_step {index}"} <= names


@pytest.mark.parametrize("failure", ["open", "exit", "missing_export", "capture"])
def test_profile_failure_never_replays_or_masks_forward(capture, failure):
    worker, backend = capture
    session = Mock(__enter__=Mock(), __exit__=Mock())
    backend.open_session.return_value = session
    if failure == "capture":
        backend.is_capturing.return_value = True
    elif failure == "open":
        backend.open_session.side_effect = OSError("read only")
    elif failure == "exit":
        session.__exit__.side_effect = RuntimeError("export")
    execute = Mock(side_effect=ValueError("inference"))
    step = profile.profile_prefill(execute)
    with pytest.raises(ValueError, match="inference"):
        step(worker, batch(512))
    execute.assert_called_once()
    assert not telemetry.PREFILL_CAPTURE.get()
    if failure in ("exit", "missing_export"):
        session.__exit__.assert_called_once()
        assert session.__exit__.call_args.args[0] is ValueError
    if failure != "capture":
        assert worker._tq_prefill_captures == 3


def test_metadata_and_history_threshold():
    backend = SimpleNamespace(
        adapter=SimpleNamespace(
            config=SimpleNamespace(
                quant_mode=1, kernel_stages={TurboQuantKernelStage.SCATTER, TurboQuantKernelStage.DECODE}
            )
        )
    )
    metadata = SimpleNamespace(
        seq_lens_list=[20480],
        turboquant_trusted_prefill_slots=True,
        turboquant_prefill_workspace=SimpleNamespace(dense=SimpleNamespace(shape=(2, 4096))),
    )
    assert _ingestion_label(backend, metadata, 4096, TurboQuantIngestionPhase.PREFILL) == (
        "ingestion kernel_stages=decode,scatter quant_mode=1 phase=PREFILL "
        "num_actual_tokens=4096 num_requests=1 trusted_prefill_slots=True"
    )
    assert "phase=DECODE" in _ingestion_label(backend, metadata, 1, TurboQuantIngestionPhase.DECODE)
    for rows, overflow in [(4096, False), (4097, True)]:
        assert _history_label(backend, metadata, 1, torch.bfloat16, prefix=rows).endswith(f"overflow={overflow}")
