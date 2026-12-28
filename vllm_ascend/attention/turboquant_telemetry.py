"""Optional dispatch logging and inference profiling, independent of attention.

Execution implementation (PyTorch or a custom operator) and tensor device are
separate facts. Profilers are selected by device, so PyTorch operations on an
NPU use the NPU profiler while CPU execution uses torch.profiler. Additional
devices can supply a ProfilerBackend without changing the inference wrapper.
"""

from __future__ import annotations

import importlib
import logging
import time
from collections.abc import Callable
from contextvars import ContextVar
from enum import StrEnum
from functools import wraps
from types import TracebackType
from typing import Any, Final, ParamSpec, Protocol, TypeVar

import torch

from vllm_ascend import envs

try:
    from vllm.logger import logger
except ModuleNotFoundError as exc:
    if exc.name != "vllm":
        raise
    logger = logging.getLogger(__name__)

TURBOQUANT_PROFILE_ENV: Final[str] = "TURBOQUANT_PROFILE"
TURBOQUANT_PROFILE_TRACE_DIR: Final[str] = "./turboquant_traces"
TURBOQUANT_PROFILE_NOTICE: Final[str] = (
    "TurboQuant profiling active on %s. Traces are written to %s for offline analysis."
)

_Result = TypeVar("_Result")
_Parameters = ParamSpec("_Parameters")


# Scoped to one worker forward. No shared counter or process-wide profiler.
PREFILL_CAPTURE: Final[ContextVar[dict[str, Any] | None]] = ContextVar("prefill_capture", default=None)


def prefill_host_time(fn):
    """Measure host work and implicit waits without forcing device completion."""
    if not envs.VLLM_ASCEND_TURBOQUANT_PROFILE_PREFILL:
        return fn

    @wraps(fn)
    def measured(*args, **kwargs):
        capture = None if torch.compiler.is_compiling() else PREFILL_CAPTURE.get()
        if not capture:
            return fn(*args, **kwargs)
        start = time.perf_counter_ns()
        result = fn(*args, **kwargs)
        elapsed = (time.perf_counter_ns() - start) / 1000
        timings = capture.setdefault("host_prepare_us", {})
        timings[fn.__qualname__] = timings.get(fn.__qualname__, 0) + elapsed
        return result

    return measured


def record_prefill_graph(prepare):
    """Record the selected execution mode, which can differ from the engine policy."""
    if not envs.VLLM_ASCEND_TURBOQUANT_PROFILE_PREFILL:
        return prepare

    @prefill_host_time
    @wraps(prepare)
    def marked(self, scheduler_output, batch_req_state, batch_desc, *args, **kwargs):
        capture = PREFILL_CAPTURE.get()
        if capture:
            capture["graph_step"] = getattr(batch_desc.cg_mode, "name", None)
        return prepare(self, scheduler_output, batch_req_state, batch_desc, *args, **kwargs)

    return marked


def record_prefill_fia(forward):
    """Count logical submissions without transferring any device lengths to the host."""
    if not envs.VLLM_ASCEND_TURBOQUANT_PROFILE_PREFILL:
        return forward

    @wraps(forward)
    def marked(owner, query, key, value, *args, **kwargs):
        capture = None if torch.compiler.is_compiling() else PREFILL_CAPTURE.get()
        if capture:
            layout = kwargs.get("input_layout", args[0] if args else None)
            entry = {
                "layout": layout if isinstance(layout, str) else None,
                "query": list(query.shape),
                "key": list(key.shape),
                "value": list(value.shape),
                "paged": kwargs.get("block_table") is not None,
            }
            for index, name in enumerate(("actual_seq_lengths", "actual_seq_lengths_kv"), 1):
                lengths = kwargs.get(name, args[index] if len(args) > index else None)
                if isinstance(lengths, (list, tuple)) and all(isinstance(x, int) for x in lengths):
                    entry[name] = list(lengths)
            capture["fia"].append(entry)
        return forward(owner, query, key, value, *args, **kwargs)

    return marked


def prefill_range(label=None):
    """Install ranges only at opt-in startup. Evaluate dynamic labels only during capture."""

    def decorate(fn):
        if not envs.VLLM_ASCEND_TURBOQUANT_PROFILE_PREFILL:
            return fn

        @wraps(fn)
        def marked(*args, **kwargs):
            if torch.compiler.is_compiling() or not PREFILL_CAPTURE.get():
                return fn(*args, **kwargs)
            name = label(*args, **kwargs) if callable(label) else label or fn.__name__
            with torch.profiler.record_function(f"tq::{name}"):
                return fn(*args, **kwargs)

        return marked

    return decorate


def trace_turboquant_phase(forward: Callable[_Parameters, _Result]) -> Callable[_Parameters, _Result]:
    """Opt-in host timing and profiler ranges using the existing dispatch trace flag.

    These durations measure submission and any implicit host waits, not device
    completion. Never synchronize here: CPU/NPU timelines must distinguish
    queued work from the call that eventually waits for it. No tensor contents
    are read, and graph capture runs bypass the instrumentation.
    """

    @wraps(forward)
    def traced(*args: _Parameters.args, **kwargs: _Parameters.kwargs) -> _Result:
        if not envs.VLLM_ASCEND_TURBOQUANT_TRACE:
            return forward(*args, **kwargs)
        capture_query = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
        try:
            capturing = capture_query is not None and capture_query()
        except RuntimeError:
            return forward(*args, **kwargs)
        if capturing:
            return forward(*args, **kwargs)
        phase = forward.__qualname__
        logger.info("TurboQuant phase begin: %s", phase)
        started = time.perf_counter()
        try:
            with torch.profiler.record_function(f"turboquant::{phase}"):
                return forward(*args, **kwargs)
        finally:
            logger.info("TurboQuant phase end: %s host_ms=%.3f", phase, (time.perf_counter() - started) * 1000)

    return traced


def turboquant_profile_enabled() -> bool:
    return envs.TURBOQUANT_PROFILE


class DispatchImplementation(StrEnum):
    PYTORCH = "pytorch"
    CUSTOM_OP = "custom_op"


class DispatchObserver(Protocol):
    def record(
        self, operation: str, implementation: DispatchImplementation, **tensors: torch.Tensor | None
    ) -> None: ...


def _dispatch_label(observer, operation, implementation, **tensors):
    return f"dispatch stage={operation} impl={implementation.value}"


class NullDispatchObserver:
    @prefill_range(_dispatch_label)
    def record(self, operation: str, implementation: DispatchImplementation, **tensors: torch.Tensor | None) -> None:
        pass


class LoggingDispatchObserver:
    """Read tensor metadata only; never copy or synchronise tensor contents."""

    @prefill_range(_dispatch_label)
    def record(self, operation: str, implementation: DispatchImplementation, **tensors: torch.Tensor | None) -> None:
        tensor_items = [(name, tensor) for name, tensor in tensors.items() if isinstance(tensor, torch.Tensor)]
        devices = sorted({str(tensor.device) for _, tensor in tensor_items})
        layouts = "; ".join(
            f"{name}(shape={tuple(tensor.shape)}, stride={tensor.stride()}, dtype={tensor.dtype}, "
            f"device={tensor.device}, storage_offset={tensor.storage_offset()}, "
            f"contiguous={tensor.is_contiguous()})"
            for name, tensor in tensor_items
        )
        logger.info(
            "TurboQuant dispatch: op=%s implementation=%s devices=%s tensors=[%s]",
            operation,
            implementation.value,
            devices or "none",
            layouts,
        )


def create_dispatch_observer() -> DispatchObserver:
    return LoggingDispatchObserver() if envs.VLLM_ASCEND_TURBOQUANT_TRACE else NullDispatchObserver()


class ProfilerSession(Protocol):
    def __enter__(self) -> ProfilerSession: ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> object: ...

    def step(self) -> None: ...


class ProfilerBackend(Protocol):
    def is_capturing(self) -> bool: ...

    def open_session(self, trace_directory: str) -> ProfilerSession: ...


class TorchProfilerBackend:
    """CPU trace export through the standard PyTorch profiler."""

    def is_capturing(self) -> bool:
        return False

    def open_session(self, trace_directory: str) -> ProfilerSession:
        return torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU],
            on_trace_ready=torch.profiler.tensorboard_trace_handler(trace_directory),
            record_shapes=False,
            with_stack=False,
        )


class NpuProfilerBackend:
    """Keep torch_npu optional until an NPU trace is explicitly requested."""

    def is_capturing(self) -> bool:
        capture_query = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
        return bool(capture_query()) if capture_query is not None else False

    def open_session(self, trace_directory: str, *, offline: bool = False) -> ProfilerSession:
        profiler = importlib.import_module("torch_npu").profiler
        options = {}
        if offline:
            # One context per chunk. Exit from RECORD_AND_SAVE without starting a second step.
            if callable(getattr(profiler, "schedule", None)):
                options["schedule"] = profiler.schedule(wait=0, warmup=0, active=1, repeat=1)
            else:
                logger.warning("Profiler has no schedule API. Using continuous recording for one chunk.")
            options["experimental_config"] = profiler._ExperimentalConfig(
                profiler_level=profiler.ProfilerLevel.Level1,
                aic_metrics=profiler.AiCMetrics.AiCoreNone,
                data_simplification=False,
            )
            handler = profiler.tensorboard_trace_handler(trace_directory, analyse_flag=False)
        else:
            handler = profiler.tensorboard_trace_handler(trace_directory)
        return profiler.profile(
            activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
            on_trace_ready=handler,
            record_shapes=False,
            with_stack=False,
            **options,
        )


def create_profiler_backend(device_type: str) -> ProfilerBackend:
    if device_type == "cpu":
        return TorchProfilerBackend()
    if device_type == "npu":
        return NpuProfilerBackend()
    raise ValueError(f"TurboQuant profiling does not support device {device_type!r}")


class InferenceTelemetry:
    """Measure a call exactly once, isolating profiler failures from inference.

    A backend factory can be injected for another device or a test. Disabled
    telemetry does not construct a backend, inspect a stream, or create files.
    A profiler failure disables this layer's telemetry for subsequent calls.
    """

    def __init__(
        self,
        enabled: bool,
        *,
        backend_factory: Callable[[str], ProfilerBackend] = create_profiler_backend,
        trace_directory: str = TURBOQUANT_PROFILE_TRACE_DIR,
    ) -> None:
        self.enabled = enabled
        self._backend_factory = backend_factory
        self._trace_directory = trace_directory
        self._backends: dict[str, ProfilerBackend] = {}

    def run(self, forward: Callable[..., _Result], device_type: str, **arguments: Any) -> _Result:
        if not self.enabled:
            return forward(**arguments)
        try:
            backend = self._backends.get(device_type)
            if backend is None:
                backend = self._backend_factory(device_type)
                self._backends[device_type] = backend
            capturing = backend.is_capturing()
        except Exception as error:
            self._disable(error)
            return forward(**arguments)
        if capturing:
            return forward(**arguments)
        try:
            session = backend.open_session(self._trace_directory)
            active_session = session.__enter__()
        except Exception as error:
            self._disable(error)
            return forward(**arguments)

        getattr(logger, "info_once", logger.info)(TURBOQUANT_PROFILE_NOTICE, device_type, self._trace_directory)
        try:
            result = forward(**arguments)
        except BaseException as error:
            self._close_session(session, type(error), error, error.__traceback__)
            raise
        else:
            try:
                active_session.step()
            except Exception as error:
                self._disable(error)
            self._close_session(session, None, None, None)
            return result

    def _close_session(
        self,
        session: ProfilerSession,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            session.__exit__(exc_type, exc_value, traceback)
        except Exception as error:
            self._disable(error)

    def _disable(self, reason: object) -> None:
        self.enabled = False
        logger.warning("TurboQuant profiling disabled for this layer; inference continues: %s", reason)
