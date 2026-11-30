# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Execute the NPU update's pointer arithmetic on CPU; no Triton/NPU import.

This checks arithmetic and the Python launch contract, not Ascend compilation
or device ordering. The small interpreter implements only the TL operations
used by this kernel and runs its actual function body, without rewriting it.
"""

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

SOURCE = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton/mamba/causal_conv1d.py"


class _Pointer:
    def __init__(self, storage, offsets):
        self.storage, self.offsets = storage, torch.as_tensor(offsets)

    @classmethod
    def tensor(cls, tensor):
        storage = tensor.as_strided((tensor.untyped_storage().nbytes() // tensor.element_size(),), (1,), 0)
        return cls(storage, tensor.storage_offset())

    def __add__(self, offsets):
        return _Pointer(self.storage, self.offsets + offsets)

    def __getitem__(self, item):
        return _Pointer(self.storage, self.offsets[item])


class _Language:
    int64 = torch.int64
    float32 = torch.float32
    arange = staticmethod(torch.arange)
    zeros = staticmethod(torch.zeros)
    exp = staticmethod(torch.exp)
    where = staticmethod(torch.where)
    range = staticmethod(range)
    static_range = staticmethod(range)

    def program_id(self, axis):
        return self.program[axis]

    @staticmethod
    def debug_barrier():
        pass

    @staticmethod
    def load(pointer, mask=True, other=0.0):
        indices, mask = torch.broadcast_tensors(pointer.offsets.long(), torch.as_tensor(mask))
        # Assert real loads are in bounds before masking inactive SIMD lanes.
        assert ((indices[mask] >= 0) & (indices[mask] < pointer.storage.numel())).all()
        loaded = pointer.storage[torch.where(mask, indices, 0)]
        return torch.where(mask, loaded, other)

    @staticmethod
    def store(pointer, values, mask=True):
        indices, values, mask = torch.broadcast_tensors(pointer.offsets.long(), values, torch.as_tensor(mask))
        assert ((indices[mask] >= 0) & (indices[mask] < pointer.storage.numel())).all()
        pointer.storage[indices[mask]] = values[mask].to(pointer.storage.dtype)


class _Kernel:
    def __init__(self, function, language):
        self.function, self.language = function, language

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            kwargs.pop("enable_fp_fusion")
            bound = inspect.signature(self.function).bind(*args, **kwargs)
            for name, value in bound.arguments.items():
                if name.endswith("_ptr") and value is not None:
                    bound.arguments[name] = _Pointer.tensor(value)
            for sequence in range(grid[0]):
                for channels in range(grid[1]):
                    self.language.program = (sequence, channels)
                    self.function(*bound.args, **bound.kwargs)

        return launch


@pytest.fixture
def update():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    body = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            node.decorator_list = []
            body.append(node)
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *body],
        type_ignores=[],
    )
    language = _Language()
    namespace = {
        "torch": torch,
        "PAD_SLOT_ID": -1,
        "NULL_BLOCK_ID": 0,
        "tl": language,
        "_UPDATE_BLOCK_CHANNELS": 128,
        "triton": SimpleNamespace(
            cdiv=lambda a, b: (a + b - 1) // b, next_power_of_2=lambda n: 1 << (n - 1).bit_length()
        ),
    }
    exec(compile(ast.fix_missing_locations(module), str(SOURCE), "exec"), namespace)
    namespace["_causal_conv1d_update_kernel"] = _Kernel(namespace["_causal_conv1d_update_kernel"], language)
    return namespace["causal_conv1d_update_npu"]


@pytest.mark.parametrize("width", range(2, 8))
@pytest.mark.parametrize("varlen,speculation", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("inplace", [False, True])
def test_update_arithmetic_and_state_rollover(update, width, varlen, speculation, inplace):
    generator = torch.Generator().manual_seed(293)
    dim, max_length = 139, 3
    lengths = [3, 1, 0, 2] if varlen else [3] * 4
    offsets = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
    # Include a real null block zero and permuted live cache indices.
    indices = torch.tensor([3, 0, 2, 1], dtype=torch.int32)
    accepted = torch.tensor([2, 1, 1, 3], dtype=torch.int32) if speculation else None
    state = torch.randn(4, dim, width - 1 + max_length - 1, generator=generator)
    original_state = state.clone()
    weight = torch.randn(dim, width, generator=generator)
    bias = torch.randn(dim, generator=generator)
    x = torch.randn((sum(lengths), dim) if varlen else (4, dim, max_length), generator=generator)
    original_x = x.clone()
    out = None if inplace else torch.full_like(x, 733)
    expected = x.clone() if inplace else out.clone()
    expected_state = state.clone()
    for row, length in enumerate(lengths):
        slot = int(indices[row])
        if slot == 0 or length == 0:
            continue
        tokens = original_x[offsets[row] : offsets[row + 1]].T if varlen else original_x[row]
        offset = int(accepted[row]) - 1 if speculation else 0
        history = original_state[slot, :, offset : offset + width - 1]
        combined = torch.cat((history, tokens), dim=1)
        reference = F.silu(F.conv1d(combined[None], weight[:, None], bias, groups=dim))[0]
        if varlen:
            expected[offsets[row] : offsets[row + 1]] = reference.T
        else:
            expected[row] = reference
        if speculation:
            # Speculative cache retains width-2 prior rows plus *all* drafts.
            expected_state[slot, :, : width - 2 + length] = combined[:, 1:]
        else:
            expected_state[slot, :, : width - 1] = combined[:, -(width - 1) :]
    with patch.object(torch.Tensor, "item", side_effect=AssertionError("host sync")):
        result = update(
            x,
            state,
            weight,
            bias,
            "silu",
            indices,
            accepted,
            query_start_loc=offsets if varlen else None,
            max_query_len=max_length,
            null_block_id=0,
            out=out,
        )
    torch.testing.assert_close(result, expected, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(state, expected_state)
    if not inplace:
        assert result is out
        assert torch.equal(x, original_x)


def test_single_token_implicit_indices_and_strided_state(update):
    state = torch.arange(24, dtype=torch.float32).view(2, 3, 4).transpose(1, 2)
    before = state.clone()
    x = torch.ones(2, 4)
    result = update(x, state, torch.ones(4, 4), null_block_id=0)
    torch.testing.assert_close(result, before.sum(-1) + 1)
    torch.testing.assert_close(state[..., -1], torch.ones(2, 4))


def test_default_null_slot_preserves_padding(update):
    state = torch.ones(2, 4, 3)
    x = torch.ones(2, 4)
    result = update(x, state, torch.ones(4, 4), conv_state_indices=torch.tensor([0, 1]))
    torch.testing.assert_close(result[0], torch.ones(4))
    torch.testing.assert_close(result[1], torch.full((4,), 4.0))


@pytest.mark.parametrize("bad", ["width", "state", "out", "varlen", "activation"])
def test_invalid_launch_contract_fails_before_kernel(update, bad):
    x, state, weight = torch.zeros(2, 4), torch.zeros(2, 4, 3), torch.ones(4, 4)
    kwargs = {}
    if bad == "width":
        weight = torch.ones(4, 8)
    elif bad == "state":
        state = state[..., :1]
    elif bad == "out":
        kwargs["out"] = torch.empty(1, 4)
    elif bad == "varlen":
        kwargs["query_start_loc"] = torch.tensor([0, 1, 2])
    else:
        kwargs["activation"] = "relu"
    with pytest.raises(ValueError):
        update(x, state, weight, **kwargs)


def test_patch_binds_real_triton_update_without_warning_fallback():
    path = SOURCE.parents[3] / "patch/worker/patch_triton.py"
    source = path.read_text(encoding="utf-8")
    assert "_bind_causal_conv1d_update(_cc1d, sys.modules)" in source
    assert "from vllm_ascend.ops.triton.mamba.causal_conv1d import causal_conv1d_update_npu" in source
    assert "falling back to the" not in source
    kernel = SOURCE.read_text(encoding="utf-8")
    assert "tl.extra.cuda" not in kernel
    assert ".item(" not in kernel and ".cpu(" not in kernel


def test_patch_rebinds_previously_imported_qwen_and_kda_callers():
    path = SOURCE.parents[3] / "patch/worker/patch_triton.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_bind_causal_conv1d_update")
    replacement, original, other = object(), object(), object()
    namespace = {"causal_conv1d_update_npu": replacement}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    conv_module = SimpleNamespace(causal_conv1d_update=original)
    qwen = SimpleNamespace(causal_conv1d_update=original)
    kda = SimpleNamespace(causal_conv1d_update=original)
    custom = SimpleNamespace(causal_conv1d_update=other)
    unrelated = SimpleNamespace(causal_conv1d_update=original)
    namespace["_bind_causal_conv1d_update"](
        conv_module,
        {
            "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn": qwen,
            "vllm.models.glm5next.common.kda": kda,
            "vllm.models.custom": custom,
            "unrelated.module": unrelated,
        },
    )
    assert conv_module.causal_conv1d_update is replacement
    assert qwen.causal_conv1d_update is replacement
    assert kda.causal_conv1d_update is replacement
    assert custom.causal_conv1d_update is other
    assert unrelated.causal_conv1d_update is original


@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("varlen,speculation", [(False, False), (False, True), (True, False), (True, True)])
def test_apc_reads_initial_slot_writes_last_slot_and_supports_metadata_strides(update, inplace, varlen, speculation):
    gen = torch.Generator().manual_seed(112)
    batch, dim, width, max_len = 3, 7, 4, 3
    lengths = [3, 1, 0] if varlen else [3, 3, 3]
    raw_offsets = torch.zeros(8, dtype=torch.int32)
    offsets = raw_offsets[::2]
    offsets[1:] = torch.tensor(lengths).cumsum(0)
    table = torch.full((batch, 5), -1, dtype=torch.int32)
    table[:, 0] = torch.tensor([1, 2, 3])
    table[:, 2] = torch.tensor([4, 5, 6])
    table = table[:, :3]
    initial = torch.tensor([0, 99, 0, 99, 0, 99], dtype=torch.int32)[::2]
    last = torch.tensor([2, 99, 2, 99, 2, 99], dtype=torch.int32)[::2]
    accepted = torch.tensor([2, 99, 1, 99, 2, 99], dtype=torch.int32)[::2] if speculation else None
    state = torch.randn(7, dim, width - 1 + max_len - 1 + 3, generator=gen)
    old_state = state.clone()
    expected_state = state.clone()
    x = torch.randn((sum(lengths), dim) if varlen else (batch, dim, max_len), generator=gen)
    old_x = x.clone()
    out = None if inplace else torch.full_like(x, 755)
    expected = x.clone() if inplace else out.clone()
    weight = torch.randn(dim, width, generator=gen)
    bias = torch.randn(dim, generator=gen)
    for row, length in enumerate(lengths):
        if not length:
            continue
        src = int(table[row, initial[row]])
        dst = int(table[row, last[row]])
        offset = int(accepted[row]) - 1 if speculation else 0
        tokens = old_x[offsets[row] : offsets[row + 1]].T if varlen else old_x[row]
        history = old_state[src, :, offset : offset + width - 1]
        full = torch.cat((history, tokens), dim=1)
        answer = F.silu(F.conv1d(full[None], weight[:, None], bias, groups=dim))[0]
        if varlen:
            expected[offsets[row] : offsets[row + 1]] = answer.T
        else:
            expected[row] = answer
        if speculation:
            expected_state[dst, :, : width - 2 + length] = full[:, 1:]
        else:
            expected_state[dst, :, : width - 1] = full[:, -(width - 1) :]
    result = update(
        x,
        state,
        weight,
        bias,
        "silu",
        table,
        accepted,
        query_start_loc=offsets if varlen else None,
        max_query_len=max_len,
        block_idx_last_scheduled_token=last,
        initial_state_idx=initial,
        out=out,
    )
    torch.testing.assert_close(result, expected, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(state, expected_state)


@pytest.mark.parametrize("inplace", [False, True])
def test_mixed_dtype_matches_upstream_conversion_contract(update, inplace):
    gen = torch.Generator().manual_seed(15)
    x = torch.randn(2, 5, 3, generator=gen).to(torch.bfloat16)
    before = x.clone()
    state = torch.randn(3, 5, 5, generator=gen)
    old = state.clone()
    weight = torch.randn(5, 3, generator=gen)
    bias = torch.randn(5, generator=gen)
    out = None if inplace else torch.empty_like(x)
    expected = F.conv1d(torch.cat((old[1:, :, -5:-3], x.float()), dim=2), weight[:, None], bias, groups=5).to(x.dtype)
    result = update(x, state, weight, bias, conv_state_indices=torch.tensor([1, 2], dtype=torch.int32), out=out)
    torch.testing.assert_close(result, expected)
    assert torch.equal(x, before)
    if out is not None:
        assert result is out


@pytest.mark.parametrize("invalid", ["missing_initial", "missing_last", "one_dimensional_table", "wrong_apc_shape"])
def test_apc_contract_rejects_ambiguous_metadata(update, invalid):
    kwargs = {"block_idx_last_scheduled_token": torch.tensor([1, 1]), "initial_state_idx": torch.tensor([0, 0])}
    table = torch.tensor([[1, 3], [2, 4]])
    if invalid == "missing_initial":
        kwargs.pop("initial_state_idx")
    if invalid == "missing_last":
        kwargs.pop("block_idx_last_scheduled_token")
    if invalid == "one_dimensional_table":
        table = table[:, 0]
    if invalid == "wrong_apc_shape":
        kwargs["initial_state_idx"] = torch.tensor([0])
    with pytest.raises(ValueError, match="APC"):
        update(torch.zeros(2, 4), torch.zeros(5, 4, 3), torch.ones(4, 4), conv_state_indices=table, **kwargs)
