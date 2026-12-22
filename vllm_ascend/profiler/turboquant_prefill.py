"""Bounded NPU traces for isolated, scheduled TurboQuant prefill chunks."""

import logging
import os
import sys
import tempfile
from functools import wraps
from pathlib import Path

import torch

from vllm_ascend import envs
from vllm_ascend.attention.turboquant_telemetry import PREFILL_CAPTURE, NpuProfilerBackend
from vllm_ascend.quantization.turboquant_launch import turboquant_enabled

logger = logging.getLogger(__name__)


def _is_prefill(batch, minimum):
    scheduled = batch.num_scheduled_tokens
    if len(scheduled) != 1:
        return False
    request, tokens = next(iter(scheduled.items()))
    if tokens < minimum:
        return False
    new_request = any(req.req_id == request for req in batch.scheduled_new_reqs)
    return new_request or batch.scheduled_cached_reqs.is_context_phase(request)


def profile_prefill(execute):
    """Wrap real worker calls only. Never hold a session across scheduler steps."""
    if not envs.VLLM_ASCEND_TURBOQUANT_PROFILE_PREFILL:
        return execute

    limit = envs.VLLM_ASCEND_TURBOQUANT_PROFILE_MAX_CAPTURES
    minimum = envs.VLLM_ASCEND_TURBOQUANT_PROFILE_MIN_TOKENS
    directory = envs.VLLM_ASCEND_TURBOQUANT_PROFILE_DIR
    if limit < 1 or minimum < 2 or not directory.strip():
        raise ValueError("TurboQuant profiling requires max_captures >= 1, min_tokens >= 2 and a nonempty directory")
    if envs.TURBOQUANT_PROFILE:
        raise ValueError("Disable TURBOQUANT_PROFILE before using worker prefill profiling")

    @wraps(execute)
    def profiled(worker, scheduler_output):
        captures = getattr(worker, "_tq_prefill_captures", 0)
        if (
            captures >= limit
            or not _is_prefill(scheduler_output, minimum)
            or not turboquant_enabled(worker.vllm_config)
            or worker.profiler is not None
            or worker.vllm_config.additional_config.get("msmonitor_use_daemon", False)
            or torch.compiler.is_compiling()
        ):
            return execute(worker, scheduler_output)

        backend = NpuProfilerBackend()
        try:
            capturing = backend.is_capturing()
        except RuntimeError:
            capturing = True
        if capturing:
            return execute(worker, scheduler_output)

        try:
            root = Path(directory).expanduser().resolve()
            root.mkdir(parents=True, exist_ok=True)
            path = Path(tempfile.mkdtemp(prefix=f"worker_{os.getpid()}_step_{captures + 1}_", dir=root))
            # Defer analysis to a separate process after serving. No analysis pool in EngineCore.
            session = backend.open_session(str(path), offline=True)
            session.__enter__()
        except Exception:
            worker._tq_prefill_captures = limit
            logger.exception("Disabling TurboQuant prefill profiling after setup failure")
            return execute(worker, scheduler_output)

        worker._tq_prefill_captures = captures + 1
        token = PREFILL_CAPTURE.set(True)
        try:
            with torch.profiler.record_function(f"tq::prefill_step {captures + 1}"):
                return execute(worker, scheduler_output)
        finally:
            PREFILL_CAPTURE.reset(token)
            try:
                # torch_npu stop_trace synchronizes the NPU once before flushing.
                session.__exit__(*sys.exc_info())
                if not any(path.glob("*/profiler_info*.json")) or not any(path.glob("*/PROF_*")):
                    raise RuntimeError(f"Missing profiler metadata or CANN trace under {path}")
                logger.info("Saved TurboQuant prefill step %d under %s", captures + 1, path)
            except Exception:
                worker._tq_prefill_captures = limit
                logger.exception("Disabling TurboQuant prefill profiling after export failure")

    return profiled
