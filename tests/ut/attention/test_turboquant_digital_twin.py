# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

import pytest
import torch
import torch_npu

from tests.attention.turboquant_digital_twin import (
    make_digital_twin_backend,
    make_digital_twin_cache,
    make_digital_twin_metadata_builder,
    run_attention_step,
    turboquant_digital_twin,
)
from vllm_ascend.attention import turboquant_e8, turboquant_reference_cache
from vllm_ascend.attention.turboquant_config import (
    TURBOQUANT_FIA_VERSION_ENV,
    TURBOQUANT_NAMESPACE_ENV,
    TURBOQUANT_STAGES_ENV,
)
from vllm_ascend.attention.turboquant_hybrid_attention import dense_attention_with_lse, empty_attention, merge_attention


@pytest.fixture(
    params=[
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")),
    ]
)
def device(request):
    # Keep Torch's small-tensor reference kernels economical on large CPU hosts.
    threads = torch.get_num_threads()
    torch.set_num_threads(min(threads, 4))
    try:
        yield torch.device(request.param)
    finally:
        torch.set_num_threads(threads)


def _recover_history(backend, cache, pages, history_rows, device):
    emulator = backend.emulator
    if backend._uses_e8:
        plan = turboquant_e8.prepare_batch(
            pages[None],
            torch.tensor([history_rows]),
            torch.ones(1, dtype=torch.int32),
            num_tokens=1,
            num_blocks=cache[0].shape[0],
            block_size=128,
            num_kv_heads=backend.num_kv_heads,
            device=device,
            use_reader=False,
        ).requests[0]
        return tuple(emulator.inverse_rotate(backend.adapter.read_e8_packets(plane, plan)) for plane in cache[:2])
    key, key_scales, value, value_scales = backend.adapter.gather(*cache[:3], pages[None].to(device))
    return emulator.decode(key[0], key_scales[0]), emulator.decode(value[0], value_scales[0])


def _assert_all_causal_prefixes(output, query, key, value, cold_key, cold_value, scale):
    """Use an independently masked dense oracle for every row, with bounded score scratch."""
    block_size = 128
    group_size = query.shape[1] // key.shape[1]
    for start in range(0, query.shape[0], block_size):
        end = min(start + block_size, query.shape[0])
        history = max(0, start // block_size - 2) * block_size
        tail_start = block_size + history
        full_key = torch.cat((key[:block_size], cold_key[:history], key[tail_start:end]))[:end]
        full_value = torch.cat((value[:block_size], cold_value[:history], value[tail_start:end]))[:end]
        q = query[start:end].float().transpose(0, 1)
        k = full_key.float().repeat_interleave(group_size, dim=1).permute(1, 2, 0)
        v = full_value.float().repeat_interleave(group_size, dim=1).transpose(0, 1)
        scores = torch.bmm(q, k) * scale
        rows = torch.arange(start, end, device=query.device)
        columns = torch.arange(end, device=query.device)
        scores.masked_fill_(columns[None, :] > rows[:, None], -torch.inf)
        expected = torch.bmm(scores.softmax(dim=-1), v).transpose(0, 1)
        torch.testing.assert_close(output[start:end].float(), expected, rtol=0.012, atol=0.005)


@pytest.mark.parametrize(("codec", "fia_version", "length"), [(1, "v1", 4097), (2, "v2", 513)])
def test_hybrid_prefill_decode_and_attention_reference(device, monkeypatch, codec, fia_version, length):
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", str(codec))
    monkeypatch.setenv(TURBOQUANT_FIA_VERSION_ENV, fia_version)
    block_size = 128
    head_size = 256
    kv_heads, num_heads = (4, 8) if codec == 1 else (1, 8)
    generator = torch.Generator().manual_seed(34)
    q, k, v = (
        torch.randn(length, heads, head_size, generator=generator, dtype=torch.bfloat16).to(device)
        for heads in (num_heads, kv_heads, kv_heads)
    )
    # Q, K and V are normally views of one fused projection output.
    q = torch.stack((q, torch.full_like(q, torch.nan)), dim=1)[:, 0]
    pages = (length + block_size - 1) // block_size
    block_table = (1 + 2 * torch.randperm(pages, generator=generator)).to(torch.int32)[None]
    request_slots = torch.tensor([1], dtype=torch.int32)

    with turboquant_digital_twin() as launches:
        backend = make_digital_twin_backend(num_heads, kv_heads, head_size)
        builder = make_digital_twin_metadata_builder(backend, device, max_reqs=2, max_len=length)
        cache = make_digital_twin_cache(backend, 2 * pages + 1, 2, device)
        prefill, _ = run_attention_step(
            backend, builder, cache, q, k, v, block_table, request_slots, [length], [length]
        )
        assert launches[f"fia_{fia_version}"] > 0
        if codec == 1:
            # Whole 128-row chunks select S1 and use FIA for history LSE;
            # the final single-row chunk alone selects native split-K.
            assert launches["npu_turboquant_fused_decode"] == launches["npu_turboquant_build_decode_tiling"] == 1
            assert launches["npu_turboquant_reshape_scatter_aiv"] == pages - 3
        else:
            assert launches["reader"] == 2

        # Replay the same sequence with incremental prefill, one-token decode
        # across the demotion boundary, and a padded final attention input.
        replay_cache = make_digital_twin_cache(backend, 2 * pages + 1, 2, device)
        outputs = []
        cutoffs = [1, 128, 129, 256, 257, 383, 384, 385, 512, 513]
        cutoffs = sorted(set(cutoffs + [length - 1, length]))
        start = 0
        for end in cutoffs:
            padded_query = q[start:end]
            if end == length:
                padded_query = torch.cat((padded_query, torch.full_like(q[:1], torch.nan)))
            actual, metadata = run_attention_step(
                backend,
                builder,
                replay_cache,
                padded_query,
                k[start:end],
                v[start:end],
                block_table,
                request_slots,
                [end],
                [end - start],
            )
            if end == length:
                assert not torch.count_nonzero(actual[-1])
            outputs.append(actual[: end - start])
            start = end

        # Different GEMM shapes can round partition outputs to adjacent BF16
        # values. Their FP32 merge can also amplify relative error near zero.
        torch.testing.assert_close(torch.cat(outputs), prefill, rtol=0.008, atol=0.001)
        for full, stepwise in zip(cache, replay_cache):
            torch.testing.assert_close(full, stepwise, rtol=0, atol=0, equal_nan=True)
        for plane, original in zip(cache[-2:], (k, v)):
            assert torch.equal(plane[3], original[:block_size])
            assert torch.isnan(plane[:3]).all(), "another request's BF16 slot was overwritten"

        history = (pages - 3) * block_size
        start, end = 1, 1 + history // block_size
        assert metadata.tq_history_block_table[0, : end - start].equal(block_table[0, start:end].to(device))
        dequant_k, dequant_v = _recover_history(backend, cache, block_table[0, start:end], history, device)
        _assert_all_causal_prefixes(prefill, q, k, v, dequant_k, dequant_v, backend.scale)
        rows = [1, 127, 128, 129, 256, 257, 383, 384, 385, 512, 513, length - 1, length]
        errors = []
        for live in sorted(set(rows)):
            count = max(0, (live - 1) // block_size - 2) * block_size
            max_history = block_size + count
            expected_k = torch.cat((k[:block_size], dequant_k[:count], k[max_history:live]))[:live]
            expected_v = torch.cat((v[:block_size], dequant_v[:count], v[max_history:live]))[:live]
            expected, _ = dense_attention_with_lse(q[live - 1 : live], expected_k, expected_v, backend.scale)
            torch.testing.assert_close(prefill[live - 1].float(), expected[0], rtol=0.012, atol=0.005)
            original, _ = dense_attention_with_lse(q[live - 1 : live], k[:live], v[:live], backend.scale)
            errors.append((prefill[live - 1].float() - original[0]).square().mean().sqrt())
        assert max(errors) < (0.025 if codec == 1 else 0.035)


def test_lm4_fia_fallback_uses_compacted_history_for_each_request(device, monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "1")
    generator = torch.Generator().manual_seed(42)
    lengths = [385, 17]
    q, k, v = (
        torch.randn(sum(lengths), heads, 256, dtype=torch.bfloat16, generator=generator).to(device)
        for heads in (8, 4, 4)
    )
    block_table = torch.tensor([[5, 1, 6, 0], [2, -1, -1, -1]], dtype=torch.int32)
    with turboquant_digital_twin() as launches:
        monkeypatch.setenv(TURBOQUANT_STAGES_ENV, "none")
        backend = make_digital_twin_backend(8, 4, 256)
        builder = make_digital_twin_metadata_builder(backend, device, max_reqs=2, max_len=max(lengths))
        cache = make_digital_twin_cache(backend, 7, 2, device)
        out, metadata = run_attention_step(
            backend, builder, cache, q, k, v, block_table, torch.tensor([1, 0]), lengths, lengths
        )
        assert not launches["npu_turboquant_fused_decode"]
        assert launches["score"] == 6  # Four hot chunks, one hot short request, one compressed history.
        assert metadata.tq_history_lens.tolist() == [128, 0]
        history = _recover_history(backend, cache, block_table[0, 1:2], 128, device)
        key, value = (torch.cat((source[:128], part, source[256:385])) for source, part in zip((k, v), history))
        expected, _ = dense_attention_with_lse(q[384:385], key, value, backend.scale)
        torch.testing.assert_close(out[384:385].float(), expected, atol=0.005, rtol=0.012)
        expected, _ = dense_attention_with_lse(q[-1:], k[385:], v[385:], backend.scale)
        torch.testing.assert_close(out[-1:].float(), expected, atol=0.005, rtol=0.012)


def test_e8_full_block_encoder_matches_cpu_golden_labels_scales_and_ties(device):
    channels = torch.arange(256)
    inputs = torch.stack(
        (
            torch.zeros(256),
            ((channels * 29 + 3) % 227 - 113).float() / 8,
            torch.where(channels % 2 == 0, 16.0, -16.0),
            *torch.randn(5, 256, generator=torch.Generator().manual_seed(28)),
        )
    )
    labels, scales = turboquant_reference_cache.encode_e8_rotated(inputs)
    actual_labels, actual_scales = turboquant_reference_cache.encode_e8_rotated_device(
        inputs.to(device), turboquant_reference_cache.e8_encoder_codebook(device)
    )
    torch.testing.assert_close(actual_labels.cpu(), labels.view(torch.int16), rtol=0, atol=0)
    torch.testing.assert_close(actual_scales.cpu(), scales, rtol=0, atol=0)


def test_twin_restores_fia_and_operator_registration():
    previous = getattr(torch_npu, "npu_fused_infer_attention_score_v2", None)
    with turboquant_digital_twin():
        namespace = os.environ[TURBOQUANT_NAMESPACE_ENV]
        assert hasattr(getattr(torch.ops, namespace), "npu_turboquant_fused_decode")
        assert torch_npu.npu_fused_infer_attention_score_v2 is not previous
    assert getattr(torch_npu, "npu_fused_infer_attention_score_v2", None) is previous
    assert os.environ.get(TURBOQUANT_NAMESPACE_ENV) != namespace
    assert not hasattr(getattr(torch.ops, namespace), "npu_turboquant_fused_decode")


def test_empty_and_imbalanced_partitions_keep_fp32_log_denominators():
    query = torch.empty((1, 2, 4), dtype=torch.bfloat16)
    empty = empty_attention(query)
    both = merge_attention(empty, empty)
    assert not torch.count_nonzero(both[0])
    assert torch.isneginf(both[1]).all()
    dominant = (torch.full_like(query, 300), torch.tensor([[2000.0, -2000.0]]))
    small = (torch.full_like(query, 10), torch.tensor([[-2000.0, 2000.0]]))
    out, lse = merge_attention(dominant, small)
    assert out.dtype == lse.dtype == torch.float32
    torch.testing.assert_close(out[0, :, 0], torch.tensor([300.0, 10.0]))
    torch.testing.assert_close(lse, torch.tensor([[2000.0, 2000.0]]))
    huge = torch.full((1, 2), 1e20)
    midpoint, _ = merge_attention((dominant[0], huge), (small[0], huge))
    torch.testing.assert_close(midpoint, torch.full_like(midpoint, 155.0))
