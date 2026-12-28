"""Independent E8 execution stages under an explicit PyTorch fallback policy."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.turboquant import ops
from vllm_ascend.attention.turboquant.e8 import E8AttentionImpl
from vllm_ascend.quantization.methods.kv_cache.turboquant import e8, reference_cache
from vllm_ascend.quantization.methods.kv_cache.turboquant.gqa import (
    TURBOQUANT_OP_AIC_CAPACITY,
    TURBOQUANT_STAGES_ENV,
    TurboQuantOpsConfig,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant.layout import e8_cache_shape
from vllm_ascend.quantization.methods.kv_cache.turboquant.plan import Retention, TurboQuantPlan


def _e8_plan(monkeypatch, fallback=""):
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "E8")
    if fallback:
        monkeypatch.setenv(TURBOQUANT_STAGES_ENV, fallback)
    else:
        monkeypatch.delenv(TURBOQUANT_STAGES_ENV, raising=False)
    monkeypatch.setattr(ops, "load_turboquant_extension", lambda **kwargs: True)
    monkeypatch.setattr(ops, "_stream_is_capturing", lambda: False)
    return TurboQuantPlan.from_ops(TurboQuantOpsConfig.from_env())


@pytest.mark.parametrize(
    "fallback,scatter,decode,dequantize",
    [
        ("", True, True, True),
        ("scatter", False, True, True),
        ("decode", True, False, True),
        ("scatter,decode", False, False, True),
        ("dequantize", True, True, False),
        ("all", False, False, False),
    ],
)
def test_independent_e8_dispatch(monkeypatch, fallback, scatter, decode, dequantize):
    plan = _e8_plan(monkeypatch, fallback)
    required = set()
    if scatter:
        required.update(("scatter", TURBOQUANT_OP_AIC_CAPACITY))
    if decode:
        required.update(("decode", "reader", "scratch_bytes", TURBOQUANT_OP_AIC_CAPACITY))
    if dequantize:
        required.add("dequant_packet")
    registered = Mock(side_effect=lambda namespace, name: name in required)
    monkeypatch.setattr(ops, "_is_op_registered", registered)
    ops.validate_native_ops(plan)
    assert {call.args[1] for call in registered.call_args_list} == required
    assert ops.turboquant_decode_graph_supported(plan=plan) == (scatter and decode)

    adapter = ops.TurboQuantOpsAdapter(plan=plan)
    adapter._e8_encoder_codebook = (torch.empty(0), torch.empty(0))
    monkeypatch.setattr(reference_cache, "encode_e8_rotated_device", Mock(return_value=(None, None)))
    monkeypatch.setattr(reference_cache, "write_e8_slots", Mock())
    monkeypatch.setattr(e8, "scatter", Mock())
    row = torch.zeros(1, 1, 256)
    emulator = SimpleNamespace(rotate=lambda x: x)
    adapter.write_e8_slots(row, row, row, row, torch.zeros(1, dtype=torch.int64), emulator, aic_capacity=8)
    assert e8.scatter.called == scatter
    assert reference_cache.write_e8_slots.called != scatter

    backend = object.__new__(E8AttentionImpl)
    backend.adapter = adapter
    backend._standalone_e8 = adapter.standalone_e8
    backend._bind_codec_constants = Mock()
    backend._forward_e8_decode = Mock()
    backend._forward_e8 = Mock()
    metadata = SimpleNamespace(attn_state=AscendAttentionState.DecodeOnly)
    backend._forward_compressed(None, row, row, row, (), metadata, output=row)
    assert backend._forward_e8_decode.called == decode
    assert backend._forward_e8.called != decode
    if not (scatter and decode):
        monkeypatch.setattr(ops, "_stream_is_capturing", lambda: True)
        with pytest.raises(RuntimeError, match="warmed standalone scatter and decode"):
            backend._forward_compressed(None, row, row, row, (), metadata, output=row)


@pytest.mark.parametrize(
    "retention,window,missing", [(Retention.PRECISION, 128, "decode_with_stats"), (Retention.SINK_TAIL, 0, "reader")]
)
def test_e8_exact_cache_requires_its_decode_operator(monkeypatch, retention, window, missing):
    plan = _e8_plan(monkeypatch)
    plan = replace(plan, gqa=replace(plan.gqa, retention=retention, precision_window=window))
    monkeypatch.setattr(ops, "_is_op_registered", lambda namespace, name: name != missing)
    assert not ops.turboquant_decode_graph_supported(plan=plan)
    with pytest.raises(ValueError, match=missing):
        ops.validate_native_ops(plan)


@pytest.mark.parametrize("slots", [[0, -1, 65], [-1, -1, -1]])
def test_e8_reference_device_scatter_masks_padding(slots):
    # Compare every byte, including the last row that a negative slot could overwrite.
    generator = torch.Generator().manual_seed(7)
    key, value = torch.randn(2, 3, 1, 256, generator=generator).unbind()
    planes = tuple(torch.full(e8_cache_shape(1, 128, 1, 256), 123, dtype=torch.uint8) for _ in range(2))
    expected = tuple(plane.clone() for plane in planes)
    emulator = SimpleNamespace(rotate=lambda x: x)
    mapping = torch.tensor(slots, dtype=torch.long)
    reference_cache.write_e8_slots(key, value, *expected, mapping, emulator)
    reference_cache.write_e8_device_slots(
        key, value, *planes, mapping, emulator, reference_cache.e8_encoder_codebook(key.device)
    )
    for actual, golden in zip(planes, expected):
        assert torch.equal(actual, golden)
