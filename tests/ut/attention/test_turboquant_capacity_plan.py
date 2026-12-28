"""CPU contracts for static graph plans sized to available Cube cores."""

from types import SimpleNamespace

import pytest
import torch

from tests.helpers.turboquant import OpRecorder, make_activations, make_cache, make_metadata_builder, register_ops
from tests.ut.attention.test_turboquant_capture_contract import (
    _ALLOWED,
    _ARG,
    _HOST_FIELDS,
    _arg_shape,
    _HostFieldPoison,
    _LaunchWatcher,
    _layer,
)
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.turboquant.ops import TurboQuantOpsAdapter
from vllm_ascend.attention.turboquant_v1 import LM4AttentionImpl
from vllm_ascend.quantization.methods.kv_cache.turboquant.codec import TurboQuantEmulator
from vllm_ascend.quantization.methods.kv_cache.turboquant.gqa import (
    TurboQuantKernelStage,
    TurboQuantOpsConfig,
    TurboQuantValueLayout,
    turboquant_decode_buffer_bounds,
    turboquant_decode_plan,
    turboquant_decode_query_rot_floats,
    turboquant_decode_tiling_words,
    turboquant_decode_workspace_floats,
)
from vllm_ascend.quantization.quant_type import QuantType


@pytest.mark.parametrize(
    "capacity,tokens,kv_heads,splits,grid",
    [
        (28, 1, 4, 7, 28),
        (28, 4, 4, 1, 16),
        (28, 1, 8, 3, 24),
        (28, 4, 8, 1, 28),
        (32, 1, 4, 8, 32),
        (32, 4, 4, 2, 32),
        (32, 1, 8, 4, 32),
        (32, 4, 8, 1, 32),
        (36, 1, 4, 9, 36),
        (36, 4, 4, 2, 32),
        (36, 1, 8, 4, 32),
        (36, 4, 8, 1, 32),
        (36, 1, 1, 36, 36),
        (64, 1, 1, 64, 64),
        (28, 28, 1, 1, 28),
        (28, 29, 1, 1, 28),
    ],
)
def test_capacity_plan_expected_launches(capacity, tokens, kv_heads, splits, grid):
    plan = turboquant_decode_plan(tokens, kv_heads, capacity)
    assert (plan.num_tokens, plan.aic_capacity, plan.num_splits, plan.grid) == (tokens, capacity, splits, grid)


@pytest.mark.parametrize("capacity", [28, 32, 36])
@pytest.mark.parametrize("kv_heads", [4, 8])
@pytest.mark.parametrize("max_tokens", [1, 4, 32])
def test_buffer_bounds_cover_every_graph_bucket(capacity, kv_heads, max_tokens):
    heads, head_size = 6 * kv_heads, 256
    words, workspace, rotated = turboquant_decode_buffer_bounds(max_tokens, heads, kv_heads, head_size, capacity)
    assert rotated == turboquant_decode_query_rot_floats(max_tokens, heads, head_size)
    for tokens in range(1, max_tokens + 1):
        plan = turboquant_decode_plan(tokens, kv_heads, capacity)
        assert words >= turboquant_decode_tiling_words(tokens, plan.num_splits, plan.grid)
        assert workspace >= turboquant_decode_workspace_floats(tokens, heads, head_size, plan.num_splits)
    if max_tokens == 4 and kv_heads == 4 and capacity in (28, 36):
        widest = turboquant_decode_plan(max_tokens, kv_heads, capacity)
        assert workspace > turboquant_decode_workspace_floats(max_tokens, heads, head_size, widest.num_splits)


@pytest.mark.parametrize("tokens,kv_heads,capacity", [(-1, 4, 28), (1, 0, 28), (1, 4, 0)])
def test_capacity_plan_rejects_invalid_geometry(tokens, kv_heads, capacity):
    with pytest.raises(ValueError, match="positive"):
        turboquant_decode_plan(tokens, kv_heads, capacity)


def test_zero_token_plan_has_no_launch():
    plan = turboquant_decode_plan(0, 4, 28)
    assert (plan.num_splits, plan.grid) == (1, 0)


def test_capacity_plan_rejects_split_overflow_without_capping():
    with pytest.raises(ValueError, match="requires 65 splits.*native limit 64"):
        turboquant_decode_plan(1, 1, 65)
    with pytest.raises(ValueError, match="requires 65 splits"):
        turboquant_decode_buffer_bounds(4, 6, 1, 256, 65)


def test_capacity_query_uses_host_operator_and_refuses_capture(monkeypatch):
    from vllm_ascend.attention.turboquant import ops as turboquant_ops

    calls = []
    register_ops(monkeypatch, npu_turboquant_aic_capacity=lambda device: calls.append(device) or 28)
    monkeypatch.setattr(turboquant_ops, "load_turboquant_extension", lambda: True)
    monkeypatch.setattr(turboquant_ops, "_stream_is_capturing", lambda: False)
    assert turboquant_ops.turboquant_aic_capacity(torch.device("cpu:0"), "turboquant_ops") == 28
    assert calls == [0]
    monkeypatch.setattr(turboquant_ops, "_stream_is_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="before graph capture"):
        turboquant_ops.turboquant_aic_capacity(torch.device("cpu:0"), "turboquant_ops")
    assert calls == [0]


def test_single_split_hybrid_history_uses_existing_dense_lse_path(monkeypatch):
    from vllm_ascend.attention import turboquant_v1 as tq

    tiling, decode = OpRecorder(), OpRecorder()
    register_ops(
        monkeypatch,
        **{
            tq.TURBOQUANT_OP_FUSED_DECODE: decode,
            tq.TURBOQUANT_OP_BUILD_DECODE_TILING: tiling,
        },
    )
    adapter = TurboQuantOpsAdapter(
        TurboQuantOpsConfig(
            kernel_stages=frozenset((TurboQuantKernelStage.DECODE,)),
            value_layout=TurboQuantValueLayout.NZ_TILED,
            codec=QuantType.TURBOQUANT_LM4,
        )
    )
    adapter._aic_capacity = 28
    cache = make_cache(4, 128, 8, 256, decode=True)
    result = adapter.fused_decode_with_lse(
        torch.zeros(4, 48, 256), *cache, torch.zeros(1, 2, dtype=torch.int32), 128, None, 8, 0.125
    )
    assert result is None
    assert not decode.calls and not tiling.calls


@pytest.mark.parametrize("fallbacks", ["all", "scatter,decode", "decode"])
@pytest.mark.parametrize("heads,kv_heads", [(24, 4), (8, 2)])
def test_non_native_metadata_needs_no_capacity_operator(monkeypatch, fallbacks, heads, kv_heads):
    from vllm_ascend.attention.attention_v1 import AscendAttentionMetadataBuilder
    from vllm_ascend.attention.turboquant import metadata as turboquant_metadata

    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_FALLBACK_STAGES", fallbacks)
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "LM4")
    monkeypatch.setattr(
        AscendAttentionMetadataBuilder, "__init__", lambda self, *args: setattr(self, "max_num_blocks_per_req", 2)
    )
    monkeypatch.setattr(turboquant_metadata, "load_turboquant_extension", lambda: False)
    monkeypatch.setattr(
        turboquant_metadata, "turboquant_aic_capacity", lambda *args: pytest.fail("non-native capacity query")
    )
    register_ops(monkeypatch, npu_turboquant_build_decode_tiling=lambda *args: pytest.fail("non-native tiling"))
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=1),
        model_config=SimpleNamespace(get_num_attention_heads=lambda _: heads),
        parallel_config=SimpleNamespace(),
    )
    spec = SimpleNamespace(num_kv_heads=kv_heads, head_size=256, block_size=128)
    builder = turboquant_metadata.AscendTurboQuantMetadataBuilder(spec, ["attention"], config, torch.device("cpu"))
    assert builder._aic_core_count == 0
    assert (builder._decode_plans[1].num_splits, builder._decode_plans[1].grid) == (1, 0)
    assert builder._tiling.numel() == 0
    builder._refresh_tiling(torch.tensor([16], dtype=torch.int32), 1)


def test_lm4_reference_qwen_prefill_and_decode_cross_noncontiguous_pages():
    adapter = TurboQuantOpsAdapter(TurboQuantOpsConfig(codec=QuantType.TURBOQUANT_LM4))
    emulator = adapter.get_or_create_emulator(256, torch.device("cpu"))
    cache = make_cache(3, 128, 2, 256, poison=True)
    key, value = make_activations(129, 2, 256, seed=13, dtype=torch.bfloat16)
    adapter.reshape_and_cache_prefill(key[:-1], value[:-1], *cache, torch.arange(256, 384), emulator)
    adapter.reshape_scatter_decode(key[-1:], value[-1:], *cache, torch.tensor([0]), emulator)
    table = torch.tensor([[2, 0]], dtype=torch.int32)
    packed_key, key_scales, packed_value, value_scales = adapter.gather(*cache, table)
    for source, packed, scales, fold in (
        (key, packed_key, key_scales, "key"),
        (value, packed_value, value_scales, "value"),
    ):
        prefill = emulator.encode(source[:-1], fold=fold)
        decode = emulator.encode(source[-1:])
        assert torch.equal(packed[0, :129], torch.cat([prefill[0], decode[0]]))
        assert torch.equal(scales[0, :129], torch.cat([prefill[1], decode[1]]))
        restored = adapter.dequantize_cache(packed[0, :129], scales[0, :129], emulator, source.dtype)
        assert torch.isfinite(restored).all()
        assert (restored.float() - source.float()).square().mean() < 0.1


def test_native_decode_rejects_missing_hardware_plan():
    impl = object.__new__(LM4AttentionImpl)
    impl.emulator = object()
    impl.adapter = SimpleNamespace(has_kernel=lambda name: True)
    metadata = SimpleNamespace(turboquant_num_tokens=1)
    with pytest.raises(RuntimeError, match="hardware capacity plan"):
        impl._forward_decode(torch.zeros(1, 24, 256), metadata, torch.empty(1, 24, 256))


def test_decode_rejects_a_plan_for_another_padded_width():
    impl = object.__new__(LM4AttentionImpl)
    metadata = SimpleNamespace(turboquant_decode_plan=turboquant_decode_plan(1, 4, 28))
    with pytest.raises(RuntimeError, match="padded launch extent"):
        impl._get_decode_launch_buffers(metadata, 4)


def test_missing_capacity_operator_requests_extension_rebuild(monkeypatch):
    from vllm_ascend.attention.turboquant import ops as turboquant_ops

    register_ops(monkeypatch)
    monkeypatch.setattr(turboquant_ops, "load_turboquant_extension", lambda: True)
    monkeypatch.setattr(turboquant_ops, "_stream_is_capturing", lambda: False)
    with pytest.raises(RuntimeError, match="rebuilt extension"):
        turboquant_ops.turboquant_aic_capacity(torch.device("cpu:0"), "turboquant_ops")


@pytest.mark.parametrize("capacity", [28, 32, 36])
@pytest.mark.parametrize("padded_tokens", [1, 4])
@pytest.mark.parametrize("kv_heads", [4, 8])
@pytest.mark.parametrize("block_size", [128, 1024])
def test_padded_capture_plan_matches_tiling_and_decode_across_replays(
    monkeypatch, capacity, padded_tokens, kv_heads, block_size
):
    from vllm_ascend.attention import turboquant_v1 as tq

    scatter, decode, tiling = OpRecorder(), OpRecorder(), OpRecorder()
    register_ops(
        monkeypatch,
        **{
            tq.TURBOQUANT_OP_RESHAPE_SCATTER: scatter,
            tq.TURBOQUANT_OP_RESHAPE_AND_CACHE: OpRecorder(),
            tq.TURBOQUANT_OP_FUSED_DECODE: decode,
            tq.TURBOQUANT_OP_BUILD_DECODE_TILING: tiling,
        },
    )
    heads, head_size = 6 * kv_heads, 256
    builder = make_metadata_builder(4, heads, kv_heads, head_size, block_size, 2, aic_capacity=capacity)
    from vllm_ascend.attention.turboquant import metadata as turboquant_metadata

    monkeypatch.setattr(
        turboquant_metadata, "turboquant_aic_capacity", lambda *args: pytest.fail("capacity queried after init")
    )
    impl = object.__new__(LM4AttentionImpl)
    impl.adapter = TurboQuantOpsAdapter(
        TurboQuantOpsConfig(
            kernel_stages=frozenset((TurboQuantKernelStage.SCATTER, TurboQuantKernelStage.DECODE)),
            codec=QuantType.TURBOQUANT_LM4,
        )
    )
    impl.emulator = TurboQuantEmulator(head_size=head_size, device=torch.device("cpu"))
    _layer(impl.emulator)
    impl.num_heads, impl.num_kv_heads, impl.head_size = heads, kv_heads, head_size
    impl.scale = head_size**-0.5
    impl.key_cache, impl.value_cache, impl.scale_cache = make_cache(
        2 * padded_tokens, block_size, kv_heads, head_size, decode=True
    )
    query = torch.zeros(padded_tokens, heads, head_size, dtype=torch.bfloat16)
    output = torch.empty_like(query)
    tables = torch.arange(2 * padded_tokens, dtype=torch.int32).reshape(padded_tokens, 2)
    slots = torch.full((padded_tokens,), 15, dtype=torch.int32)
    profiles = []
    for step, live in enumerate((padded_tokens, 1, padded_tokens)):
        lengths = [16 + step] * live + [0] * (padded_tokens - live)
        extra = builder._build_backend_metadata(
            SimpleNamespace(
                num_reqs=live, num_actual_tokens=live, slot_mapping=slots, attn_state=AscendAttentionState.DecodeOnly
            ),
            block_table=tables,
            query_lens=torch.ones(padded_tokens, dtype=torch.int32),
            seq_lens=torch.tensor(lengths, dtype=torch.int32),
            num_decodes=live,
            num_prefills=0,
        )
        metadata = SimpleNamespace(**extra, block_tables=tables)
        plan = metadata.turboquant_decode_plan
        assert plan.num_tokens == padded_tokens
        assert tiling.calls[-1][0][7] == plan.num_splits
        assert len(tiling.calls) == step + 1
        log = []
        for field in _HOST_FIELDS:
            setattr(metadata, field, _HostFieldPoison(field, log))
        monkeypatch.setattr("vllm_ascend.attention.turboquant.ops._stream_is_capturing", lambda: True)
        watcher = _LaunchWatcher()
        with watcher:
            impl._forward_decode(query, metadata, output)
        assert not log and not set(watcher.names) - _ALLOWED
        assert len(tiling.calls) == step + 1
        args = decode.calls[-1][0]
        assert args[_ARG["num_splits"]] == plan.num_splits
        assert args[_ARG["decode_unpack"]] == 3
        assert args[_ARG["workspace"]].numel() == turboquant_decode_workspace_floats(
            padded_tokens, heads, head_size, plan.num_splits
        )
        profiles.append(tuple(_arg_shape(arg) for arg in args))
    assert profiles[0] == profiles[1] == profiles[2]
