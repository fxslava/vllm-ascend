"""CPU tests for the TurboQuant codec and its backend descriptor."""

import struct
from unittest.mock import patch

import pytest
import torch
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from vllm_ascend.attention.turboquant_v1 import AscendTurboQuantBackend
from vllm_ascend.quantization.methods.kv_cache.turboquant import codec as turboquant_codec
from vllm_ascend.quantization.methods.kv_cache.turboquant.codec import TurboQuantEmulator
from vllm_ascend.quantization.quant_type import QuantType

HEAD_SIZE = 64
CPU = torch.device("cpu")


def test_e8_uses_rotation_without_int4_fallback():
    emulator = TurboQuantEmulator(head_size=256, device=CPU, codec=QuantType.TURBOQUANT_E8)
    rows = torch.randn(4, 256)
    torch.testing.assert_close(emulator.inverse_rotate(emulator.rotate(rows) * emulator.inv_sqrt_len), rows)
    with pytest.raises(ValueError, match="E8 requires the packet encoder"):
        emulator.encode(rows)
    with pytest.raises(ValueError, match="E8 requires the packet decoder"):
        emulator.decode(torch.zeros(4, 128, dtype=torch.int8), torch.ones(4))


def test_rotation_operands_are_cached_on_the_codec_instance():
    emulator = TurboQuantEmulator(head_size=64, device=CPU)
    assert emulator.h16 is emulator.h16
    assert emulator.codec_tables is emulator.codec_tables
    assert emulator.rotation is emulator.rotation
    other = TurboQuantEmulator(head_size=64, device=CPU)
    assert emulator.h16 is not other.h16
    assert torch.equal(emulator.h16, other.h16)


@pytest.fixture
def emulator() -> TurboQuantEmulator:
    return TurboQuantEmulator(head_size=HEAD_SIZE, device=CPU)


def test_quantize_calls_neither_frexp_nor_ldexp(emulator):
    """The capture-safety property, not a style preference."""

    def refuse(*_args, **_kwargs):
        raise AssertionError("the quantiser must not use an op that falls back to the host")

    rotated = emulator.rotate(torch.randn(32, HEAD_SIZE))
    with patch.object(torch, "frexp", refuse), patch.object(torch, "ldexp", refuse):
        codes, scales = emulator.quantize(rotated)
    assert codes.dtype == torch.int8
    assert scales.dtype == torch.float32


def test_round_trip_reconstructs_the_activation():
    """The 4-bit grid's own error, not a bug: ~0.99 cosine at D=256."""
    emulator = TurboQuantEmulator(head_size=256, device=CPU)
    torch.manual_seed(0)
    x = torch.randn(256, 256)
    x_hat = emulator.decode(*emulator.encode(x))
    cosine = torch.nn.functional.cosine_similarity(x.reshape(1, -1), x_hat.reshape(1, -1))
    assert float(cosine) > 0.98


@pytest.mark.parametrize("head_size", [32, 64, 128, 256, 512])
@pytest.mark.parametrize("fold", ["key", "butterfly", "value"])
def test_lloyd_max_preserves_all_leading_scale_dimensions(head_size, fold):
    emulator = TurboQuantEmulator(head_size=head_size, device=CPU)
    rotated = torch.ones(2, 3, 4, head_size)
    codes, scales = emulator.quantize_lloyd_max(rotated, fold)
    assert codes.shape == rotated.shape
    assert scales.shape == rotated.shape[:-1]
    assert codes.dtype == torch.int8
    assert scales.dtype == torch.float32
    expected = torch.sqrt(torch.tensor(float(head_size)) + turboquant_codec.TURBOQUANT_LM_EPS)
    expected = (expected * emulator.inv_sqrt_len) * emulator.inv_sqrt_len
    assert torch.equal(scales, expected.expand_as(scales))


@pytest.mark.parametrize("fold", ["key", "butterfly", "value"])
def test_lloyd_max_keeps_the_production_256_channel_fp32_reduction_order(fold):
    """Scalar FP32 oracle for the two kernels' distinct reduction trees."""
    row = torch.randn(256, generator=torch.Generator().manual_seed(17))
    row *= torch.logspace(-3, 3, 256)

    def fp32(value):
        return struct.unpack("f", struct.pack("f", value))[0]

    squares = [fp32(float(value) ** 2) for value in row]
    if fold == "value":
        while len(squares) > 1:
            half = len(squares) // 2
            squares = [fp32(squares[i] + squares[i + half]) for i in range(half)]
    else:
        squares = [
            fp32(fp32(fp32(squares[i] + squares[i + 64]) + squares[i + 128]) + squares[i + 192]) for i in range(64)
        ]
        for stride in (1, 2, 4, 8, 16, 32):
            squares = [fp32(squares[i] + squares[i ^ stride]) for i in range(64)]
    assert float(TurboQuantEmulator._lloyd_max_sumsq(row, fold)) == squares[0]


@pytest.mark.parametrize("width", [0, 3, 63, 192])
def test_lloyd_max_refuses_invalid_reduction_widths(width):
    with pytest.raises(ValueError, match="nonempty power-of-two"):
        TurboQuantEmulator._lloyd_max_sumsq(torch.ones(width), "key")


@pytest.mark.parametrize("fold", ["key", "butterfly", "value"])
@pytest.mark.parametrize("head_size", [32, 256, 512])
def test_lloyd_max_batched_prefill_is_bit_identical_to_row_encoding(fold, head_size):
    """Chunk boundaries, strided input, zeros and dynamic range keep writer bytes."""
    rows = turboquant_codec.TURBOQUANT_LM_ROWS_PER_CHUNK + 3
    emulator = TurboQuantEmulator(head_size=head_size, device=CPU)
    panel = torch.randn(2, rows, head_size, generator=torch.Generator().manual_seed(29))
    panel *= torch.logspace(-3, 3, head_size)
    panel[:, 0] = 0
    panel = panel.transpose(0, 1)
    codes, scales = emulator.quantize_lloyd_max(panel, fold)
    thresholds = torch.tensor(turboquant_codec.TURBOQUANT_LM_THRESHOLDS)
    expected_codes, expected_scales = [], []
    for row in panel.reshape(-1, head_size):
        rms = torch.sqrt(emulator._lloyd_max_sumsq(row, fold) + turboquant_codec.TURBOQUANT_LM_EPS)
        rms = rms * emulator.inv_sqrt_len
        margins = thresholds.unsqueeze(0) + (row * (-1.0 / rms)).unsqueeze(-1)
        expected_codes.append(((margins < 0).sum(-1).to(torch.int32) - 8).to(torch.int8))
        expected_scales.append(rms * emulator.inv_sqrt_len)
    assert torch.equal(codes, torch.stack(expected_codes).reshape_as(codes))
    assert torch.equal(scales, torch.stack(expected_scales).reshape_as(scales))


def test_lloyd_max_prefill_reductions_are_batched_and_scratch_is_bounded(monkeypatch):
    chunk_rows = turboquant_codec.TURBOQUANT_LM_ROWS_PER_CHUNK
    emulator = TurboQuantEmulator(head_size=256, device=CPU)
    reduce_rows = emulator._lloyd_max_sumsq
    batches = []

    def observed(rows, fold):
        batches.append(rows.shape)
        return reduce_rows(rows, fold)

    monkeypatch.setattr(emulator, "_lloyd_max_sumsq", observed)
    emulator.quantize_lloyd_max(torch.ones(2 * chunk_rows + 1, 256))
    assert batches == [(chunk_rows, 256), (chunk_rows, 256), (1, 256)]


def test_lloyd_max_empty_prefill_keeps_output_shapes():
    emulator = TurboQuantEmulator(head_size=256, device=CPU)
    codes, scales = emulator.quantize_lloyd_max(torch.empty(0, 4, 256))
    assert codes.shape == (0, 4, 256)
    assert scales.shape == (0, 4)


@pytest.mark.parametrize("fold", ["key", "value"])
def test_codec_helpers_select_the_lm4_writer_codebook(fold):
    emulator = TurboQuantEmulator(head_size=256, device=CPU, codec=QuantType.TURBOQUANT_LM4)
    x = torch.randn(3, 4, 256, generator=torch.Generator().manual_seed(18))
    rotated = emulator.rotate(x)
    codes, scales = emulator.quantize_lloyd_max(rotated, fold)
    reconstructed = emulator.dequantize_lloyd_max(codes, scales)
    packed, actual_scales = emulator.encode(x, fold=fold)
    assert torch.equal(packed, emulator.pack(codes))
    assert torch.equal(actual_scales, scales)
    assert torch.equal(emulator.dequantize(codes, scales), reconstructed)
    assert torch.equal(emulator.decode(packed, actual_scales), emulator.inverse_rotate(reconstructed))


@pytest.mark.parametrize("head_size", [32, 64, 128, 256, 512])
def test_rotation_matches_its_matrix_and_is_independent_of_ingestion_batch(head_size):
    emulator = TurboQuantEmulator(head_size=head_size, device=CPU)
    x = torch.randn(17, 4, head_size, generator=torch.Generator().manual_seed(19))
    rotated = emulator.rotate(x)
    torch.testing.assert_close(rotated, x @ emulator.rotation.T, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(
        emulator.inverse_rotate(rotated),
        rotated @ emulator.rotation * emulator.inv_sqrt_len,
        atol=1e-4,
        rtol=1e-4,
    )
    split = torch.cat([emulator.rotate(x[:1]), emulator.rotate(x[1:16]), emulator.rotate(x[16:])])
    padded = emulator.rotate(torch.cat([x, x[-1:].expand(15, -1, -1)]))
    assert torch.equal(rotated, split)
    assert torch.equal(rotated, padded[: len(x)])


def test_backend_name_is_the_enum_member_it_registers_as():
    name = AscendTurboQuantBackend.get_name()
    assert name == "TURBOQUANT"
    assert AttentionBackendEnum[name] is AttentionBackendEnum.TURBOQUANT
    assert AttentionBackendEnum.TURBOQUANT.get_class() is AscendTurboQuantBackend
