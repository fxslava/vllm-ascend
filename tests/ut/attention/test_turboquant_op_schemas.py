"""The TurboQuant op schemas, and that the Python stubs match them.

A ``TORCH_LIBRARY_FRAGMENT`` schema string is only checked when the library
registers, which needs the compiled extension and an Ascend 950 build. Nothing
on a development host would otherwise notice a malformed schema, a missing
``Tensor!`` on a cache plane, or -- the one that actually happens -- a
``_kernel_*`` stub in ``turboquant/ops.py`` passing its arguments in an
order the C++ schema no longer declares.

``torch._C.parse_schema`` is the same parser the registration uses, so these
tests read the schemas straight out of
``csrc/attention/turboquant/bindings/torch_bindings.cpp`` and check all of that with no
extension, no vllm and no device.
"""

import inspect
import pathlib
from typing import Any

import pytest
import regex as re
import torch

from vllm_ascend.attention import turboquant_v1
from vllm_ascend.attention.turboquant.metadata import AscendTurboQuantMetadataBuilder
from vllm_ascend.attention.turboquant.ops import TurboQuantOpsAdapter
from vllm_ascend.quantization.methods.kv_cache.turboquant.gqa import (
    TURBOQUANT_OP_AIC_CAPACITY,
    TURBOQUANT_OP_BUILD_DECODE_TILING,
    TURBOQUANT_OP_FUSED_DECODE,
    TURBOQUANT_OP_RESHAPE_AND_CACHE,
    TURBOQUANT_OP_RESHAPE_SCATTER,
)

_REPO = pathlib.Path(turboquant_v1.__file__).parents[2]
BINDINGS = _REPO / "csrc" / "attention" / "turboquant" / "bindings" / "torch_bindings.cpp"

OP_STUBS = {
    TURBOQUANT_OP_RESHAPE_AND_CACHE: "_kernel_cache_prefill",
    TURBOQUANT_OP_RESHAPE_SCATTER: "_kernel_cache_decode",
    TURBOQUANT_OP_FUSED_DECODE: "_kernel_fused_decode",
}

BINDING_OPS = frozenset(OP_STUBS) | {TURBOQUANT_OP_BUILD_DECODE_TILING}

_LITERAL = r'"(?:[^"\\]|\\.)*"'


def _source(namespace: str = "turboquant_ops") -> str:
    source = BINDINGS.read_text(encoding="utf-8")
    fragment = re.search(
        rf"TORCH_LIBRARY_FRAGMENT\(\s*{re.escape(namespace)}\s*,\s*ops\s*\)\s*\{{(.*?)^\}}",
        source,
        flags=re.DOTALL | re.MULTILINE,
    )
    assert fragment is not None, f"{namespace} registration missing in {BINDINGS}"
    return fragment[1]


def _schema_strings(namespace: str = "turboquant_ops") -> dict[str, str]:
    """Every raw ``ops.def`` schema in the fragment, keyed by op name."""
    schemas = {}
    for match in re.finditer(r"ops\.def\(\s*((?:" + _LITERAL + r"\s*)+)\)\s*;", _source(namespace)):
        text = "".join(part[1:-1] for part in re.findall(_LITERAL, match.group(1)))
        schemas[text.partition("(")[0]] = text
    return schemas


def _schemas(namespace: str = "turboquant_ops") -> dict[str, Any]:
    return {name: torch._C.parse_schema(schema) for name, schema in _schema_strings(namespace).items()}


def _impl_keys() -> dict[str, set[str]]:
    """The dispatch keys each op name is registered for."""
    keys: dict[str, set[str]] = {}
    for match in re.finditer(r'ops\.impl\(\s*"([^"]+)"\s*,\s*([A-Za-z0-9_:]+)\s*,', _source()):
        keys.setdefault(match.group(1), set()).add(match.group(2))
    return keys


def test_the_bindings_declare_exactly_the_ops_python_calls() -> None:
    assert set(_schemas()) == set(BINDING_OPS) | {TURBOQUANT_OP_AIC_CAPACITY}


def test_capacity_query_is_a_host_integer_operator():
    schema = _schemas()[TURBOQUANT_OP_AIC_CAPACITY]
    assert [(arg.name, str(arg.type)) for arg in schema.arguments] == [("device_index", "int")]
    assert [str(result.type) for result in schema.returns] == ["int"]
    assert re.search(r'ops\.impl\("npu_turboquant_aic_capacity",\s*&', _source())


@pytest.mark.parametrize("op_name", sorted(BINDING_OPS))
def test_every_op_returns_nothing_and_writes_through_its_arguments(op_name: str) -> None:
    """Every one writes in place, so a schema that returned a Tensor would lie."""
    schema = _schemas()[op_name]
    assert len(schema.returns) == 0, f"{op_name} declares a return value"
    mutated = [a.name for a in schema.arguments if a.alias_info is not None and a.alias_info.is_write]
    assert mutated, f"{op_name} mutates nothing, so it cannot have an effect"


def test_the_writers_mutate_all_three_cache_planes() -> None:
    """A plane without `Tensor!` is one the functionaliser may copy, silently."""
    for op_name in (TURBOQUANT_OP_RESHAPE_AND_CACHE, TURBOQUANT_OP_RESHAPE_SCATTER):
        mutated = {a.name for a in _schemas()[op_name].arguments if a.alias_info is not None and a.alias_info.is_write}
        assert mutated == {"key_cache", "value_cache", "scale_cache"}, op_name


def test_the_fused_decode_mutates_its_output_and_its_scratch() -> None:
    """`output`, and the two scratch buffers the kernel writes through.

    `tiling` is deliberately NOT in this set: the decode reads the descriptors
    and never writes them, and declaring it `Tensor!` would let the
    functionaliser believe the op produces a new tiling buffer. `workspace` and
    `query_rot` are written -- the Split-K partials and the rotated query image
    -- so a plain `Tensor` on either would let it copy them silently.
    """
    mutated = {
        a.name
        for a in _schemas()[TURBOQUANT_OP_FUSED_DECODE].arguments
        if a.alias_info is not None and a.alias_info.is_write
    }
    assert mutated == {"output", "workspace", "query_rot"}


def test_the_tiling_builder_mutates_only_the_tiling_buffer() -> None:
    mutated = {
        a.name
        for a in _schemas()[TURBOQUANT_OP_BUILD_DECODE_TILING].arguments
        if a.alias_info is not None and a.alias_info.is_write
    }
    assert mutated == {"tiling"}


def test_the_tiling_builder_is_called_with_the_schema_in_order() -> None:
    """The builder's call site is the stub for this op, so pin it the same way.

    `_refresh_tiling` calls the op positionally out of its own state, so there
    is no signature to compare: the check is on the call it writes.
    """
    source = inspect.getsource(AscendTurboQuantMetadataBuilder._refresh_tiling)
    call = source.split("build_tiling(", 1)[1]
    passed = [line.strip().rstrip(",") for line in call.splitlines() if line.strip() not in ("", ")")]
    passed = [arg for arg in passed if not arg.startswith(")")]
    schema_args = [a.name for a in _schemas()[TURBOQUANT_OP_BUILD_DECODE_TILING].arguments]
    required = [a for a in _schemas()[TURBOQUANT_OP_BUILD_DECODE_TILING].arguments if not a.has_default_value()]
    assert len(required) <= len(passed) <= len(schema_args), (
        f"_refresh_tiling passes {len(passed)} arguments, the schema declares {len(schema_args)}: "
        f"{passed} vs {schema_args}"
    )

    sources = {
        "context_lens": "host_context_lens[:tokens]",
        "tiling": "self._tiling",
        "num_heads": "self._num_heads",
        "num_kv_heads": "self._num_kv_heads",
        "head_size": "self._head_size",
        "block_size": "self._block_size",
        "max_blocks": "self.max_num_blocks_per_req",
        "num_splits": "self._decode_plans[tokens].num_splits",
        "heads_per_task": "self._heads_per_task",
        "fused_context_limit": "TURBOQUANT_FUSED_CONTEXT_LIMIT",
        "aic_core_count": "self._aic_core_count",
    }
    assert passed == [sources[name] for name in schema_args]


@pytest.mark.parametrize("op_name", [TURBOQUANT_OP_BUILD_DECODE_TILING, TURBOQUANT_OP_FUSED_DECODE])
def test_decode_threshold_defaults_match_production(op_name):
    from vllm_ascend.quantization.methods.kv_cache.turboquant.gqa import TURBOQUANT_FUSED_CONTEXT_LIMIT

    threshold = next(arg for arg in _schemas()[op_name].arguments if arg.name == "fused_context_limit")
    assert threshold.default_value == TURBOQUANT_FUSED_CONTEXT_LIMIT == 4096


def test_the_fused_decode_takes_an_optional_gate() -> None:
    """`gate` is read only at output_stage 2, so stage 0 and 1 must pass None."""
    gate = next(a for a in _schemas()[TURBOQUANT_OP_FUSED_DECODE].arguments if a.name == "gate")
    assert "?" in str(gate.type) or "Optional" in str(gate.type), str(gate.type)


@pytest.mark.parametrize("op_name", sorted(BINDING_OPS))
def test_every_op_has_an_npu_and_a_meta_registration(op_name: str) -> None:
    """Without a Meta kernel a FakeTensor trace dies on the op rather than on the tracer."""
    keys = _impl_keys().get(op_name, set())
    assert any("PrivateUse1" in key for key in keys), f"{op_name} has no NPU implementation: {keys}"
    assert any("Meta" in key for key in keys), f"{op_name} has no meta kernel: {keys}"


def test_no_impl_is_registered_without_a_schema() -> None:
    assert set(_impl_keys()) <= set(_schemas())


@pytest.mark.parametrize("op_name", sorted(OP_STUBS))
def test_the_python_stub_passes_the_schema_in_order(op_name: str) -> None:
    """The cross-language contract: the stub's parameters ARE the schema's arguments.

    The `_kernel_*` stubs call their op positionally, so a schema argument
    renamed, reordered, added or dropped on either side has to be done on both.
    This is the only check that notices when it was not.
    """
    schema = _schemas()[op_name]
    stub = getattr(TurboQuantOpsAdapter, OP_STUBS[op_name])
    parameters = [name for name in inspect.signature(stub).parameters if name != "self"]
    assert parameters == [a.name for a in schema.arguments], f"{OP_STUBS[op_name]} and the {op_name} schema disagree"


def test_bundled_build_includes_registered_bindings_and_kernel_sources():
    _source()
    build = (_REPO / "cmake" / "turboquant.cmake").read_text(encoding="utf-8")
    sources = re.findall(r"\$\{VLLM_ASCEND_TURBOQUANT_SOURCE_DIR\}/([^\s)]+\.cpp)", build)
    root = BINDINGS.parent.parent
    assert "bindings/torch_bindings.cpp" in sources
    assert len(set(sources)) == len(sources)
    assert all((root / source).is_file() for source in sources)
    assert {source.relative_to(root).as_posix() for source in root.glob("bindings/*.cpp")} <= set(sources)
