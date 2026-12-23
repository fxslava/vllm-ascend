"""Bounded NPU traces for isolated, scheduled attention prefill chunks."""

import hashlib
import json
import logging
import math
import os
import sys
import tempfile
import time
from array import array
from functools import wraps
from pathlib import Path

import numpy as np
import torch

from vllm_ascend import envs
from vllm_ascend.attention.turboquant_telemetry import PREFILL_CAPTURE, NpuProfilerBackend
from vllm_ascend.quantization.turboquant_launch import turboquant_enabled, turboquant_quant_mode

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


def _prompt_info(worker, batch):
    """Fingerprint host-only IDs before the runner can consume the new request."""
    request = next(iter(batch.num_scheduled_tokens))
    new = next((req for req in batch.scheduled_new_reqs if req.req_id == request), None)
    if new is None:
        previous, digest = getattr(worker, "_profile_prompt", (None, None))
        if previous == request:
            return digest, "previous_chunk"
        return None, "no_matching_previous_chunk"
    ids = getattr(new, "prompt_token_ids", None)
    source = type(ids).__name__ if ids is not None else "unavailable"
    if isinstance(ids, (array, np.ndarray)) or (isinstance(ids, torch.Tensor) and ids.device.type == "cpu"):
        ids = ids.tolist()
    digest = None
    if isinstance(ids, (list, tuple)) and ids and all(isinstance(token, int) for token in ids):
        digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    worker._profile_prompt = (request, digest)
    return digest, source


def _describe_step(worker, batch, capture):
    """Use host metadata after stopping the profiler. Keep prompt contents out of the sidecar."""
    config = worker.vllm_config
    runner = getattr(worker, "model_runner", None)
    cache = getattr(runner, "kv_cache_config", None)
    groups = getattr(cache, "kv_cache_groups", ())
    blocks = [g.kv_cache_spec.block_size for g in groups]
    request, count = next(iter(batch.num_scheduled_tokens.items()))
    new = next((req for req in batch.scheduled_new_reqs if req.req_id == request), None)
    if new is not None:
        prefix = getattr(new, "num_computed_tokens", 0)
    else:
        cached = batch.scheduled_cached_reqs
        prefix = cached.num_computed_tokens[cached.req_ids.index(request)] if hasattr(cached, "req_ids") else None
    enabled = turboquant_enabled(config)
    attention = [group for row in getattr(runner, "attn_groups", ()) for group in row]
    policy = getattr(getattr(config, "compilation_config", None), "cudagraph_mode", None)
    capture.update(
        phase="prefill" if prefix == 0 else "continuation" if prefix else "cached_prefill",
        prefix_tokens=prefix,
        scheduled_tokens=count,
        turboquant=enabled,
        quant_mode=turboquant_quant_mode(config) if enabled else None,
        graph_policy=getattr(policy, "name", None),
        backends=sorted({group.backend.__name__ for group in attention if getattr(group, "backend", None)}),
        attention_blocks=[
            {
                "backend": group.backend.__name__,
                "manager": group.kv_cache_spec.block_size,
                "kernel": getattr(group, "kernel_block_size", None) or group.kv_cache_spec.block_size,
                "layers": len(group.layer_names),
                "precision_window": getattr(group.kv_cache_spec, "precision_window", 0),
            }
            for group in attention
            if getattr(group, "backend", None) and getattr(group, "kv_cache_spec", None)
        ],
        group_blocks=blocks,
        lcm_block_size=math.lcm(*blocks) if blocks else None,
        num_blocks=getattr(cache, "num_blocks", None),
        scheduler_kv_bytes=getattr(worker, "available_kv_cache_memory_bytes", None),
    )
    if groups:
        try:
            # Load the upstream planner only in the worker after a successful capture.
            from vllm.v1.core.kv_cache_utils import get_max_concurrency_for_kv_cache_config

            concurrency = get_max_concurrency_for_kv_cache_config(config, cache)
            capture["token_capacity"] = int(concurrency * config.model_config.max_model_len)
        except Exception:
            logger.warning("Cannot estimate scheduler token capacity", exc_info=True)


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
            or worker.profiler is not None
            or (worker.vllm_config.additional_config or {}).get("msmonitor_use_daemon", False)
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
            digest, source = _prompt_info(worker, scheduler_output)
            root = Path(directory).expanduser().resolve()
            root.mkdir(parents=True, exist_ok=True)
            path = Path(tempfile.mkdtemp(prefix=f"worker_{os.getpid()}_step_{captures + 1}_", dir=root))
            # Defer analysis to a separate process after serving. No analysis pool in EngineCore.
            session = backend.open_session(str(path), offline=True)
            session.__enter__()
        except Exception:
            worker._tq_prefill_captures = limit
            logger.exception("Disabling attention prefill profiling after setup failure")
            return execute(worker, scheduler_output)

        worker._tq_prefill_captures = captures + 1
        capture = {"step": captures + 1, "fia": [], "prompt_hash": digest, "prompt_ids_source": source}
        started = time.perf_counter_ns()
        token = PREFILL_CAPTURE.set(capture)
        try:
            with torch.profiler.record_function(f"tq::prefill_step {captures + 1}"):
                return execute(worker, scheduler_output)
        finally:
            PREFILL_CAPTURE.reset(token)
            try:
                # torch_npu stop_trace synchronizes the NPU once before flushing.
                stopping = time.perf_counter_ns()
                session.__exit__(*sys.exc_info())
                capture["profiler_stop_us"] = (time.perf_counter_ns() - stopping) / 1000
                capture["worker_submit_us"] = (stopping - started) / 1000
                if not any(path.glob("*/PROF_*")) and not any(path.glob("PROF_*")):
                    raise RuntimeError(f"Missing CANN trace under {path}")
                capture["completed"] = sys.exc_info()[0] is None
                _describe_step(worker, scheduler_output, capture)
                (path / "capture.json").write_text(json.dumps(capture, sort_keys=True), encoding="utf-8")
                logger.info(
                    "Saved attention step %d phase=%s tokens=%d graph=%s backends=%s FIA calls=%d under %s",
                    captures + 1,
                    capture["phase"],
                    capture["scheduled_tokens"],
                    capture.get("graph_step"),
                    capture["backends"],
                    len(capture["fia"]),
                    path,
                )
            except Exception:
                worker._tq_prefill_captures = limit
                logger.exception("Disabling attention prefill profiling after export failure")

    return profiled
