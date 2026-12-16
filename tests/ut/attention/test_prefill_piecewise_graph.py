# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Device-free checks for ACLGraph boundaries used by eager prefill attention."""

import ast
import sys
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.ut.attention.test_swa_sink_prefill import _check_prefill_outputs


@pytest.fixture
def graph_wrapper(monkeypatch):
    class Graph:
        def replay(self):
            self.operation()

    context = SimpleNamespace(cudagraph_runtime_mode="piecewise", capturing=False)
    graph_options = SimpleNamespace(gc_disable=False, debug_log_enable=False, weak_ref_output=False)
    npu = SimpleNamespace(current_stream=Mock(side_effect=AssertionError("PIECEWISE must not synchronize")))

    @contextmanager
    def capture(graph, *, pool):
        context.graph = graph
        yield

    npu.graph = capture
    offloader = ModuleType("vllm.model_executor.offloader.base")
    offloader.get_offloader = lambda: SimpleNamespace(sync_prev_onload=lambda: None, join_after_forward=lambda: None)
    monkeypatch.setitem(sys.modules, offloader.__name__, offloader)
    namespace = {
        "is_forward_context_available": lambda: True,
        "get_forward_context": lambda: context,
        "CUDAGraphMode": SimpleNamespace(NONE="eager", PIECEWISE="piecewise", FULL="full"),
        "ACLGraphEntry": lambda **kwargs: SimpleNamespace(aclgraph=None, **kwargs),
        "validate_cudagraph_capturing_enabled": lambda: None,
        "UpdatableGraph": Graph,
        "ExitStack": ExitStack,
        "torch": SimpleNamespace(Tensor=torch.Tensor, npu=npu),
        "super_kernel_scope": lambda *args: nullcontext(),
        "_is_old_hdk_capture_error": lambda exc: False,
        "_is_stream_resource_capture_error": lambda exc: False,
        "weak_ref_tensors": lambda tensors: tensors,
        "weak_ref_workspaces": lambda workspaces: None,
        "_graph_params": None,
        "_draft_graph_params": None,
        "_draft_graph_prefill_params": None,
        "_EXTRA_CTX": SimpleNamespace(is_draft_model=False),
        "compilation_counter": SimpleNamespace(num_cudagraph_captured=0),
        "logger": Mock(),
    }
    source = Path(__file__).resolve().parents[3] / "vllm_ascend/compilation/acl_graph.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ACLGraphWrapper")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "__call__")
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    wrapper_cls = type("GraphWrapper", (), {"__call__": namespace["__call__"]})

    def wrap(runnable):
        wrapper = wrapper_cls()
        wrapper.runnable = runnable
        wrapper.runtime_mode = "piecewise"
        wrapper.concrete_aclgraph_entries = {}
        wrapper.aclgraph_options = graph_options
        wrapper.graph_pool = None
        wrapper.is_debugging_mode = True
        wrapper.enable_super_kernel = False
        wrapper.enable_enpu = False
        wrapper.use_eagle = False
        return wrapper

    return wrap, context


def test_piecewise_prefill_reuses_model_buckets_and_leaves_attention_eager(graph_wrapper):
    wrap, context = graph_wrapper
    capture_calls = []
    left = torch.empty(8)
    intermediate = torch.empty_like(left)
    attention_output = torch.empty_like(left)
    final = torch.empty_like(left)

    def capture_piece(name, op):
        def run(inputs, outputs):
            assert context.capturing
            capture_calls.append((name, inputs.numel()))
            context.graph.operation = lambda: op(inputs, outputs)
            context.graph.operation()
            return outputs

        return wrap(run)

    before_attention = capture_piece("before", lambda x, y: torch.add(x, 1, out=y))
    after_attention = capture_piece("after", lambda x, y: torch.mul(x, 2, out=y))
    views = {size: tuple(tensor[:size] for tensor in (left, intermediate, attention_output, final)) for size in (4, 8)}
    for step, (live, bucket) in enumerate(((1, 4), (3, 4), (5, 8), (2, 4), (7, 8))):
        context.batch_descriptor = (bucket, False)
        input_view, intermediate_view, attention_view, output_view = views[bucket]
        input_view.fill_(step)
        projected = before_attention(input_view, intermediate_view)
        # This is the eager split: metadata may change within a replay bucket.
        assert not context.capturing
        attention_view.zero_()
        torch.add(projected[:live], live, out=attention_view[:live])
        result = after_attention(attention_view, output_view)
        assert not context.capturing
        assert result.data_ptr() == output_view.data_ptr()
        assert torch.equal(result[:live], torch.full((live,), 2 * (step + 1 + live), dtype=result.dtype))
        assert not torch.count_nonzero(result[live:])

    assert capture_calls == [("before", 4), ("after", 4), ("before", 8), ("after", 8)]


def test_failed_piecewise_capture_restores_the_eager_boundary(graph_wrapper):
    wrap, context = graph_wrapper
    context.batch_descriptor = (4, False)

    def fail():
        assert context.capturing
        raise RuntimeError("capture failed")

    with pytest.raises(RuntimeError, match="capture failed"):
        wrap(fail)()
    assert not context.capturing


@pytest.mark.parametrize("mode", ["off", "only", "E8", "LM4"])
def test_prefill_backend_parity_between_replayed_partitions(graph_wrapper, monkeypatch, mode):
    wrap, context = graph_wrapper
    captures = []
    boundary_buffers = {}
    bucket = 0

    def capture_copy(src, dst):
        assert context.capturing
        captures.append(context.batch_descriptor)
        context.graph.operation = lambda: dst.copy_(src)
        context.graph.operation()
        return dst

    before_attention = wrap(capture_copy)
    after_attention = wrap(capture_copy)

    def make_output(heads, width):
        if bucket not in boundary_buffers:
            boundary_buffers[bucket] = tuple(
                torch.zeros((bucket, heads, width), dtype=torch.bfloat16) for _ in range(3)
            )
        return boundary_buffers[bucket][1]

    def run_attention(operation, output):
        inputs, attention_output, downstream = boundary_buffers[bucket]
        assert before_attention(inputs, attention_output).data_ptr() == output.data_ptr()
        assert not context.capturing
        operation()
        result = after_attention(attention_output, downstream)
        assert result.data_ptr() == downstream.data_ptr()
        assert torch.equal(result, output)

    for length, queries, bucket in ((17, 1, 4), (129, 129, 256), (513, 1, 4), (513, 127, 256)):
        context.batch_descriptor = (bucket, False)
        _check_prefill_outputs(monkeypatch, mode, length, queries, make_output=make_output, run_attention=run_attention)
    assert captures == [(4, False), (4, False), (256, False), (256, False)]
