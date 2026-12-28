"""Standalone packet-native E8 metadata and graph launch contracts."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tests.helpers.turboquant import make_metadata_builder
from vllm_ascend.attention import turboquant_v1
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.turboquant import metadata as turboquant_metadata
from vllm_ascend.attention.turboquant import ops as turboquant_ops
from vllm_ascend.quantization.methods.kv_cache.turboquant import e8 as e8
from vllm_ascend.quantization.methods.kv_cache.turboquant import reference_cache as turboquant_reference_cache
from vllm_ascend.quantization.methods.kv_cache.turboquant.codec import TurboQuantEmulator
from vllm_ascend.quantization.methods.kv_cache.turboquant.gqa import turboquant_decode_plan
from vllm_ascend.quantization.methods.kv_cache.turboquant.layout import e8_cache_shape


@pytest.mark.parametrize("stages", ["none", "scatter", "decode", "scatter,decode"])
@pytest.mark.parametrize("missing", [None, "scatter", "decode", "scratch_bytes", "npu_turboquant_aic_capacity"])
def test_standalone_graph_requires_registered_packet_ops(monkeypatch, stages, missing):
    monkeypatch.delenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", raising=False)
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", "E8")
    monkeypatch.setenv("TURBOQUANT_KERNEL_STAGES", stages)
    monkeypatch.setattr(turboquant_ops, "load_turboquant_extension", lambda: True)
    monkeypatch.setattr(turboquant_ops, "_is_op_registered", lambda namespace, name: name != missing)
    assert turboquant_ops.turboquant_decode_graph_supported() == (stages == "scatter,decode" and missing is None)


def test_persistent_scratch_bounds_every_padded_split_plan_and_masks_dummy(monkeypatch):
    monkeypatch.delenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", raising=False)
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", "E8")
    monkeypatch.setenv("TURBOQUANT_KERNEL_STAGES", "scatter,decode")
    monkeypatch.setattr(turboquant_metadata, "turboquant_e8_standalone_supported", lambda config: True)
    queried = []

    def scratch(tokens, heads, kv_heads, block_size, max_blocks, splits, capacity):
        queried.append((tokens, splits, capacity))
        return tokens * splits * 1024

    monkeypatch.setattr(e8, "scratch_bytes", scratch)
    builder = make_metadata_builder(4, 24, 4, 256, 128, 2, aic_capacity=28)
    assert queried == [(1, 7, 28), (2, 3, 28), (3, 2, 28), (4, 1, 28)]
    assert builder._workspace.numel() == 7 * 1024
    assert builder._workspace.dtype == torch.uint8
    scratch_pointer = builder._workspace.data_ptr()
    slots_pointer = builder._decode_slot_mapping.data_ptr()
    common = SimpleNamespace(
        attn_state=AscendAttentionState.DecodeOnly,
        num_reqs=1,
        num_actual_tokens=1,
        slot_mapping=torch.tensor([64, 777, 777, 777]),
    )

    def build(dummy=False):
        common.offload_dummy = dummy
        return builder._build_backend_metadata(
            common,
            block_table=torch.zeros((4, 2), dtype=torch.int32),
            query_lens=torch.ones(4, dtype=torch.int32),
            seq_lens=torch.tensor([65, 1, 1, 1]),
            num_decodes=1,
            num_prefills=0,
        )

    first = build()
    assert first["turboquant_slot_mapping"].dtype == torch.int64
    assert first["turboquant_slot_mapping"].tolist() == [64, -1, -1, -1]
    assert first["turboquant_context_lens"].tolist() == [65, 0, 0, 0]
    assert first["turboquant_decode_plan"].num_splits == 1
    second = build(dummy=True)
    assert second["turboquant_workspace"].data_ptr() == scratch_pointer
    assert second["turboquant_slot_mapping"].data_ptr() == slots_pointer
    assert second["turboquant_slot_mapping"].tolist() == [-1] * 4
    assert second["turboquant_context_lens"].tolist() == [0] * 4


@pytest.mark.parametrize("batch,splits", [(1, 7), (4, 1)])
def test_decode_launch_uses_device_metadata_without_host_tensor_reads(monkeypatch, batch, splits):
    backend = object.__new__(turboquant_v1.AscendTurboQuantBackendImpl)
    backend._uses_e8 = backend._standalone_e8 = True
    backend.head_size, backend.num_heads, backend.num_kv_heads = 256, 24, 4
    backend.scale = 1 / 16
    backend.kv_sharing_target_layer_name = None
    backend.emulator = TurboQuantEmulator(256, torch.device("cpu"))
    backend.adapter = SimpleNamespace()
    planes = tuple(torch.zeros(e8_cache_shape(2, 128, 4, 256), dtype=torch.uint8) for _ in range(2))
    metadata = SimpleNamespace(
        turboquant_decode_plan=turboquant_decode_plan(batch, 4, 28),
        turboquant_slot_mapping=torch.full((batch,), -1, dtype=torch.int64),
        turboquant_workspace=torch.empty(4096, dtype=torch.uint8),
        turboquant_context_lens=torch.zeros(batch, dtype=torch.int32),
        block_tables=torch.zeros((batch, 2), dtype=torch.int32),
    )
    query = torch.randn((batch, 24, 256), generator=torch.Generator().manual_seed(7)).to(torch.bfloat16)
    output = torch.full_like(query, 99)
    launches = []

    def decode(*args):
        launches.append(args)
        args[6].zero_()

    monkeypatch.setattr(e8, "decode", decode)
    with (
        patch.object(torch.Tensor, "cpu", side_effect=AssertionError("host copy")),
        patch.object(torch.Tensor, "item", side_effect=AssertionError("host scalar read")),
        patch.object(torch.Tensor, "tolist", side_effect=AssertionError("host list read")),
    ):
        backend._forward_e8_decode(query, None, None, planes, metadata, output)
    assert launches[0][-4:] == (128, splits, 28, 1 / 16)
    assert launches[0][4].data_ptr() == metadata.turboquant_context_lens.data_ptr()
    assert launches[0][5].data_ptr() == metadata.turboquant_workspace.data_ptr()
    assert torch.count_nonzero(output) == 0


def test_encoder_initialization_is_rejected_during_capture(monkeypatch):
    monkeypatch.setattr(turboquant_ops, "_stream_is_capturing", lambda: True)
    adapter = turboquant_ops.TurboQuantOpsAdapter()
    with pytest.raises(RuntimeError, match="must be warmed"):
        adapter.prepare_e8_encoder(torch.device("cpu"))


@pytest.mark.parametrize("warmup_device", ["cpu", "cpu:0"])
def test_encoder_warmup_reuses_actual_tensor_device_during_capture(monkeypatch, warmup_device):
    monkeypatch.setattr(turboquant_ops, "_stream_is_capturing", lambda: False)
    values = torch.empty((2, 256), device=warmup_device)
    adapter = turboquant_ops.TurboQuantOpsAdapter()
    with patch.object(
        turboquant_reference_cache, "e8_encoder_codebook", wraps=turboquant_reference_cache.e8_encoder_codebook
    ) as prepare:
        adapter.prepare_e8_encoder(values.device)
        codebook = adapter._e8_encoder_codebook
        pointers = tuple(operand.data_ptr() for operand in codebook)
        monkeypatch.setattr(turboquant_ops, "_stream_is_capturing", lambda: True)
        for _ in range(2):
            adapter.prepare_e8_encoder(values.device)
        assert prepare.call_count == 1
        assert adapter._e8_encoder_codebook is codebook
        assert tuple(operand.data_ptr() for operand in adapter._e8_encoder_codebook) == pointers
        assert all(operand.device == values.device for operand in codebook)


def test_warmed_raw_encoder_cpu_fullgraph_has_no_host_tensor_reads(monkeypatch):
    monkeypatch.setattr(turboquant_ops, "_stream_is_capturing", lambda: False)
    channels = torch.arange(256)
    values = torch.stack((torch.zeros(256), ((channels * 29 + 3) % 227 - 113).float() / 8)).to(torch.bfloat16)
    codec = TurboQuantEmulator(256, values.device)
    adapter = turboquant_ops.TurboQuantOpsAdapter()
    adapter.prepare_e8_encoder(values.device)
    codebook = adapter._e8_encoder_codebook
    expected_labels, expected_scales = turboquant_reference_cache.encode_e8_rotated(codec.rotate(values))
    changed_values = values.flip(0).clone()
    changed_labels, changed_scales = turboquant_reference_cache.encode_e8_rotated(codec.rotate(changed_values))

    def encode(inputs):
        adapter.prepare_e8_encoder(inputs.device)
        return turboquant_reference_cache.encode_e8_rotated_device(codec.rotate(inputs), adapter._e8_encoder_codebook)

    compiled = torch.compile(encode, backend="eager", fullgraph=True)
    monkeypatch.setattr(turboquant_ops, "_stream_is_capturing", lambda: True)

    def forbid_host_read(*args, **kwargs):
        raise AssertionError("host tensor extraction during E8 encoder execution")

    with (
        patch.object(torch.Tensor, "cpu", new=forbid_host_read),
        patch.object(torch.Tensor, "item", new=forbid_host_read),
        patch.object(torch.Tensor, "tolist", new=forbid_host_read),
    ):
        labels, scales = compiled(values)
        values.copy_(changed_values)
        replay_labels, replay_scales = compiled(values)
    assert adapter._e8_encoder_codebook is codebook
    assert torch.equal(labels.view(torch.uint16), expected_labels)
    assert torch.equal(scales, expected_scales)
    assert torch.equal(replay_labels.view(torch.uint16), changed_labels)
    assert torch.equal(replay_scales, changed_scales)


@pytest.mark.parametrize("block_size", [64, 128, 256, 512, 1024])
def test_standalone_e8_bounds_padded_table_by_packet_block_size(monkeypatch, block_size):
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", "E8")
    monkeypatch.delenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", raising=False)
    monkeypatch.setenv("TURBOQUANT_KERNEL_STAGES", "scatter,decode")
    monkeypatch.setattr(turboquant_metadata, "turboquant_e8_standalone_supported", lambda config: True)
    monkeypatch.setattr(turboquant_metadata, "turboquant_aic_capacity", lambda *args: 28)
    widths = []

    def scratch(tokens, heads, kv_heads, block, max_blocks, splits, capacity):
        widths.append((block, max_blocks))
        return 1024

    monkeypatch.setattr(e8, "scratch_bytes", scratch)
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=2),
        model_config=SimpleNamespace(max_model_len=1025, get_num_attention_heads=lambda _: 8),
        parallel_config=SimpleNamespace(),
    )
    spec = SimpleNamespace(num_kv_heads=2, head_size=256, block_size=block_size)
    base = turboquant_metadata.AscendAttentionMetadataBuilder
    monkeypatch.setattr(base, "__init__", lambda self, *args: setattr(self, "speculative_config", None))
    builder = turboquant_metadata.AscendTurboQuantMetadataBuilder(spec, ["attention"], config, torch.device("cpu"))
    width = -(-1025 // block_size)
    assert widths == [(block_size, width)] * 2
    table = torch.arange(2 * (width + 3), dtype=torch.int32).reshape(2, -1)
    common = SimpleNamespace(_seq_lens_cpu=torch.ones(2), attn_state=AscendAttentionState.DecodeOnly)
    monkeypatch.setattr(base, "build", lambda *args: SimpleNamespace(block_tables=table), raising=False)
    for step in range(2):
        table.add_(step)
        result = builder.build(0, common).block_tables
        assert result.is_contiguous()
        assert result.data_ptr() == builder._e8_decode_table.data_ptr()
        torch.testing.assert_close(result, table[:, :width])

    padded_width = table.size(1)
    assert builder.requires_block_table_width
    padded = turboquant_metadata.AscendTurboQuantMetadataBuilder(
        spec, ["attention"], config, torch.device("cpu"), block_table_width=padded_width
    )
    assert widths[-2:] == [(block_size, padded_width)] * 2
    assert padded.build(0, common).block_tables is table
