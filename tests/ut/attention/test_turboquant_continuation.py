"""Continuation prefill through real CPU cache codecs with FIA emulated in PyTorch."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.helpers.turboquant_attention import (
    _attention,
    _recover_history,
    make_turboquant_backend,
    make_turboquant_cache,
)
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.turboquant_precision import PrecisionPlanner
from vllm_ascend.quantization.methods.kv_cache.turboquant import e8, reference_cache

CPU = torch.device("cpu")
BLOCK = 128


def _mock_fia(monkeypatch, backend, mask):
    launches = []

    def attend(
        query,
        key,
        value,
        input_layout,
        actual_seq_lengths,
        actual_seq_lengths_kv,
        atten_mask,
        sparse_mode,
        *,
        allow_api_retry=True,
    ):
        if input_layout == "TND":
            assert sparse_mode == 3 and atten_mask is mask
            # Mode 3 aligns the last query with the final key of this request.
            atten_mask = torch.ones(len(query), len(key), dtype=torch.bool).triu(1 + len(key) - len(query))
        else:
            assert input_layout == "BSND" and sparse_mode == 0
            query, key, value = query[0], key[0], value[0]
        assert actual_seq_lengths == [len(query)] and actual_seq_lengths_kv == [len(key)]
        assert query.dtype == key.dtype == value.dtype == torch.bfloat16
        launches.append((input_layout, len(query), len(key)))
        result = _attention(query, key, value, atten_mask, backend.scale)
        return result if input_layout == "TND" else result.unsqueeze(0)

    monkeypatch.setattr(backend, "_run_dense_attention", attend)
    return launches


def _seed_cache(backend, rng):
    cache = make_turboquant_cache(backend, 6, 3, CPU)[:-2]
    if backend._uses_e8:
        for plane in cache:
            labels = torch.randint(65536, (12, 64, 32), generator=rng).to(torch.uint16)
            plane.copy_(e8.pack_packets(labels, torch.full((12, 64), 0.25)).view_as(plane))
    else:
        for plane in cache[:2]:
            plane.random_(-128, 128, generator=rng)
        cache[2].fill_(0.25)
    return cache


@pytest.mark.parametrize("window", [0, 7], ids=["plain", "precision"])
@pytest.mark.parametrize("mode", ["tnd", "bsnd128", "bsnd1024"])
# The CPU E8 writer searches the full codebook. Three rows still cross a packet and a page.
@pytest.mark.parametrize("codec,count", [("LM4", 129), ("E8", 3)])
def test_mixed_continuation_cache_and_attention(monkeypatch, window, codec, count, mode):
    monkeypatch.delenv("ENABLE_TURBOQUANT", raising=False)
    monkeypatch.delenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", raising=False)
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", codec)
    monkeypatch.setenv("TURBOQUANT_KERNEL_STAGES", "none")
    monkeypatch.setattr("vllm_ascend.attention.turboquant_v1._stream_is_capturing", lambda: False)
    notify = Mock()
    monkeypatch.setattr("vllm_ascend.attention.turboquant_v1.notify_kv_cache_written", notify)
    backend = make_turboquant_backend(2, 1, 256)
    backend.plan = replace(backend.plan, continuation_mode=mode)
    backend.key_cache = backend.value_cache = None
    backend.attn_type = "decoder"
    layer = SimpleNamespace(layer_name="attention", _k_scale_float=1.0, _v_scale_float=1.0)
    emulator = backend._bind_codec_constants(layer, CPU)
    rng = torch.Generator().manual_seed(578)
    packed = _seed_cache(backend, rng)
    expected_cache = tuple(plane.clone() for plane in packed)

    # A decode row precedes the continuation. In precision mode a fresh prompt follows it.
    pages = torch.tensor([[2, 5], [3, 0], [1, 4]], dtype=torch.int32)
    counts = [1, count, 2] if window else [1, count]
    prefixes = [3, 127 + window, 0] if window else [3, 127]
    lengths = torch.tensor(prefixes) + torch.tensor(counts)
    total = sum(counts)
    q, k, v = (torch.randn(total + 1, h, 256, generator=rng).bfloat16() for h in (2, 1, 1))
    meta = SimpleNamespace(
        attn_state=AscendAttentionState.ChunkedPrefill,
        causal=True,
        num_actual_tokens=total,
        actual_seq_lengths_q=torch.tensor(counts).cumsum(0).tolist(),
        seq_lens_list=lengths.tolist(),
        attn_mask=torch.ones(2048, 2048, dtype=torch.int8).triu(1),
        block_tables=pages[: len(counts)],
        uses_pcp_sharded_layout=False,
        model_runner_type="generate",
    )
    launches = _mock_fia(monkeypatch, backend, meta.attn_mask)
    old = _recover_history(backend, packed, pages[1], 127, CPU)
    recent = tuple(torch.randn(window, 1, 256, generator=rng).bfloat16() for _ in range(2))
    offset = torch.arange(127, 127 + count)
    destinations = pages[1, offset // BLOCK] * BLOCK + offset % BLOCK
    if window:
        rings = tuple(torch.randn(3, window, 1, 256, generator=rng).bfloat16() for _ in range(2))
        for ring, suffix in zip(rings, recent):
            ring[0] = suffix.roll(127 % window, dims=0)
        cache = packed + rings
        first = tuple(ring[2, :3].clone() for ring in rings)
        meta.turboquant_block_table_cpu = pages
        meta.turboquant_bf16_slots_cpu = torch.tensor([2, 0, 1])
        meta.turboquant_num_blocks = len(packed[0])
        meta.is_prefilling = torch.tensor([False, True, True])
        planner = PrecisionPlanner(window, 3, int(lengths.max()), CPU)
        fields = planner.build(meta, pages, lengths, torch.tensor(counts), 1, backend._uses_e8, False)
        vars(meta).update(fields)
        assert torch.equal(meta.precision_requests[1].destinations, destinations)
        outgoing = tuple(torch.cat((suffix, new[1 : count + 1]))[:count] for suffix, new in zip(recent, (k, v)))
    else:
        cache = packed
        first = _recover_history(backend, packed, pages[0], 3, CPU)
        meta.slot_mapping = torch.cat((pages[0, :1] * BLOCK + 3, destinations))
        destinations = meta.slot_mapping
        outgoing = k[:total], v[:total]
        if backend._uses_e8:
            meta.turboquant_e8_batch = e8.prepare_batch(
                meta.block_tables,
                lengths,
                torch.tensor(counts),
                num_tokens=total,
                num_blocks=len(packed[0]),
                block_size=BLOCK,
                num_kv_heads=1,
                device=CPU,
                use_reader=False,
            )

    if backend._uses_e8:
        reference_cache.write_e8_slots(*outgoing, *expected_cache, destinations, emulator)
    else:
        reference_cache.write_slots(
            *outgoing,
            *expected_cache,
            destinations,
            emulator,
            rotate=backend.adapter.rotate,
            layout=backend.adapter.value_layout(),
            lloyd_max_folds=("key", "key" if window else "value"),
        )
    output = torch.full_like(q, torch.nan)
    backend.forward(layer, q, k, v, cache, meta, output=output)
    notify.assert_called_once()
    expected_launches = [("BSND", 1, 4)]
    if mode == "bsnd128" and count > 128:
        expected_launches.extend([("BSND", 128, prefixes[1] + 128), ("BSND", 1, prefixes[1] + count)])
    else:
        expected_launches.append(("TND" if mode == "tnd" else "BSND", count, prefixes[1] + count))
    if window:
        expected_launches.append(("BSND", 2, 2))
        for ring, suffix, new in zip(rings, recent, (k, v)):
            live = torch.cat((suffix, new[1 : count + 1]))[-window:]
            assert torch.equal(ring[0], live.roll((prefixes[1] + count) % window, dims=0))
            assert torch.equal(ring[2, 3], new[0])
            assert torch.equal(ring[1, :2], new[count + 1 : total])
    assert launches == expected_launches
    for actual, expected in zip(packed, expected_cache):
        assert torch.equal(actual, expected)

    # Each query normalizes once over old compressed history, exact suffix, and visible original projections.
    history = tuple(torch.cat((plane[:127].bfloat16(), suffix)) for plane, suffix in zip(old, recent))
    start = 0
    for end, prefix, context in zip(meta.actual_seq_lengths_q, prefixes, (first, history, (k[:0], v[:0]))):
        keys, values = (torch.cat((plane[:prefix].bfloat16(), new[start:end])) for plane, new in zip(context, (k, v)))
        mask = torch.arange(len(keys))[None, :] > torch.arange(prefix, len(keys))[:, None]
        expected = _attention(q[start:end], keys, values, mask, backend.scale)
        torch.testing.assert_close(output[start:end], expected, atol=0, rtol=0)
        start = end
    assert torch.equal(output[total:], torch.zeros_like(output[total:]))
