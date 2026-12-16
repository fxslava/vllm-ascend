"""Compare every causal prefix with a single softmax over independently reconstructed KV."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.attention.turboquant_digital_twin import (
    run_attention_step,
    turboquant_digital_twin,
)
from tests.helpers.turboquant import make_cache
from tests.helpers.turboquant_attention import (
    _cached_rows,
    _oracle,
    _recover_history,
    check_precision_serving,
    make_turboquant_backend,
    make_turboquant_cache,
    make_turboquant_metadata_builder,
)
from tests.ut.attention.test_swa_sink_prefill import _base_method, _fia
from tests.ut.attention.test_turboquant_hybrid_config import _engine_config
from tests.ut.attention.test_turboquant_swa_sink_ownership import _native_swa_sink_spec
from vllm_ascend.attention import turboquant_metadata, turboquant_ops, turboquant_precision, turboquant_v1
from vllm_ascend.attention.swa_sink_prefill import SwaSinkPrefillBuffers
from vllm_ascend.attention.turboquant_ops import TurboQuantOpsAdapter
from vllm_ascend.attention.turboquant_precision import PrecisionPlanner
from vllm_ascend.quantization.methods.kv_cache.turboquant import e8 as turboquant_e8
from vllm_ascend.quantization.methods.kv_cache.turboquant import reference_cache as turboquant_reference_cache
from vllm_ascend.quantization.methods.kv_cache.turboquant.gqa import TurboQuantOpsConfig, turboquant_precision_window
from vllm_ascend.quantization.methods.kv_cache.turboquant.plan import validate_gqa

CPU = torch.device("cpu")


@pytest.mark.parametrize("window", [1, 37, 128, 257])
def test_config_and_reserve(monkeypatch, window, caplog):
    monkeypatch.setenv("ENABLE_TURBOQUANT", "1")
    cfg = _engine_config()
    assert turboquant_precision_window(cfg) == 128
    settings = {"enabled": True}
    cfg.additional_config = {"swa_sink_prefill": settings}
    assert turboquant_precision_window(cfg) == 128
    settings["swa_window"] = window
    cfg.model_config.dtype = torch.float16
    with caplog.at_level("INFO"):
        validate_gqa(cfg)
    assert f"latest {window} tokens" in caplog.text
    assert turboquant_precision_window(cfg) == window
    spec = replace(_native_swa_sink_spec(0), dtype=torch.float16, precision_window=window, swa_sink_checkpoint_pages=0)
    assert spec.swa_sink_reserve_bytes(3) == 2 * 3 * window * spec.num_kv_heads * spec.head_size * 2
    assert SwaSinkPrefillBuffers.for_attention(cfg, spec, CPU) is None
    settings["mode"] = "visibility"
    assert turboquant_precision_window(cfg) == 0
    settings["mode"] = "bad"
    with pytest.raises(ValueError, match="mode"):
        turboquant_precision_window(cfg)


@pytest.mark.parametrize("codec,window,length", [(1, 128, 263), (1, 1, 9), (1, 7, 23), (2, 5, 9)])
def test_every_prefix_and_chunk_boundary(monkeypatch, codec, window, length):
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", str(codec))
    monkeypatch.delenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", raising=False)
    heads, kv_heads, width = 4, 4 if codec == 1 else 1, 256
    generator = torch.Generator().manual_seed(7)
    query, key, value = (
        torch.randn(length, h, width, generator=generator).bfloat16() for h in (heads, kv_heads, kv_heads)
    )
    pages = torch.tensor([[3, 1, 2]], dtype=torch.int32)
    slots = torch.tensor([0], dtype=torch.int32)
    log = Mock()
    monkeypatch.setattr(turboquant_precision, "logger", log)
    with turboquant_digital_twin():
        backend = make_turboquant_backend(heads, kv_heads, width)
        builder = make_turboquant_metadata_builder(backend, CPU, max_reqs=1, max_len=length, precision_window=window)
        for boundaries in (
            [length],
            sorted({window - 1, window, window + 1, length - 1, length}),
            [2, length - 2, length],
        ):
            cache = make_turboquant_cache(backend, 4, 1, CPU)[:-2] + tuple(
                torch.full((1, window, kv_heads, width), torch.nan, dtype=query.dtype) for _ in range(2)
            )
            outputs, destinations = [], []
            start = 0
            for end in boundaries:
                if end == start:
                    continue
                out, meta = run_attention_step(
                    backend,
                    builder,
                    cache,
                    query[start:end],
                    key[start:end],
                    value[start:end],
                    pages,
                    slots,
                    [end],
                    [end - start],
                )
                outputs.append(out)
                destinations.extend(meta.precision_requests[0].destinations.tolist())
                live = torch.arange(max(0, end - window), end)
                for plane, original in zip(cache[-2:], (key, value)):
                    assert torch.equal(plane[0, live % window], original[live])
                start = end
            assert destinations == [int(pages[0, p // 128]) * 128 + p % 128 for p in range(length - window)]
            cold = _recover_history(backend, cache, pages[0, : (length - window + 127) // 128], length - window, CPU)
            if codec == 1:
                for original, decoded in zip((key, value), cold):
                    expected_cold = backend.emulator.decode(*backend.emulator.encode(original[:-window]))
                    torch.testing.assert_close(decoded[: length - window], expected_cold)
            else:
                golden = tuple(torch.full_like(plane, 127) for plane in cache[:2])
                turboquant_reference_cache.write_e8_slots(
                    key[:-window], value[:-window], *golden, torch.tensor(destinations), backend.emulator
                )
                assert all(torch.equal(actual, expected) for actual, expected in zip(cache, golden))
            expected = _oracle(query, key, value, cold, window, boundaries)
            torch.testing.assert_close(torch.cat(outputs).float(), expected, rtol=0.015, atol=0.008)
    assert [call.args[1:] for call in log.info_once.call_args_list] == [
        (window, False, 0),
        (window, True, 1),
    ]


@pytest.mark.parametrize("window", [1, 63, 64, 65, 257, 1023, 1024, 1025])
def test_e8_chunk_evictions_and_packet_ids_after_page_reuse(window):
    planner = PrecisionPlanner(window, 1, 4096, CPU, block_size=1024)
    pages = torch.tensor([[5, 1, 4]], dtype=torch.int32)
    common = SimpleNamespace(
        num_actual_tokens=130,
        turboquant_block_table_cpu=pages,
        turboquant_bf16_slots_cpu=torch.tensor([0]),
        turboquant_num_blocks=6,
    )

    def build(start):
        length = torch.tensor([start + common.num_actual_tokens])
        queries = torch.tensor([common.num_actual_tokens])
        return planner.build(common, pages, length, queries, 2, True, True)["precision_requests"][0]

    for physical in ([5, 1, 4], [4, 2, 5]):
        pages[0] = torch.tensor(physical)
        chunk = build(window + 959)
        assert chunk.destinations.tolist() == [physical[i // 1024] * 1024 + i % 1024 for i in range(959, 1089)]
        next_chunk = build(window + 1089)
        assert next_chunk.history_length == 1089
        ids = next_chunk.e8_request.packet_ids
        assert ids.tolist() == [[(physical[t // 16] * 16 + t % 16) * 2 + h for h in range(2)] for t in range(18)]
    pages[0, 1] = pages[0, 0]
    with pytest.raises(ValueError, match="aliased"):
        build(window + 959)


def test_mixed_requests_and_padding():
    planner = PrecisionPlanner(3, 2, 32, CPU)
    pages = torch.tensor([[4], [2]], dtype=torch.int32)
    common = SimpleNamespace(
        num_actual_tokens=6,
        turboquant_block_table_cpu=pages,
        turboquant_bf16_slots_cpu=torch.tensor([1, 0]),
        turboquant_num_blocks=5,
    )

    def plan():
        return planner.build(common, pages, torch.tensor([9, 5, 1]), torch.tensor([1, 5, 2]), 1, False, False)

    first, second = plan()["precision_requests"]
    assert first.destinations.tolist() == [4 * 128 + 5]
    assert second.destinations.tolist() == [2 * 128, 2 * 128 + 1]
    common.turboquant_bf16_slots_cpu.zero_()
    with pytest.raises(ValueError, match="aliased"):
        plan()
    common.turboquant_bf16_slots_cpu[0] = 1
    pages[1] = pages[0]
    with pytest.raises(ValueError, match="history block"):
        plan()
    common.offload_dummy = True
    assert plan()["precision_requests"] == ()


def test_fp16_reordered_mixed_batch_and_old_token_visibility(monkeypatch):
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", "0")
    monkeypatch.delenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", raising=False)
    window = 3
    with turboquant_digital_twin():
        backend = make_turboquant_backend(4, 4, 256)
        backend.adapter = TurboQuantOpsAdapter(TurboQuantOpsConfig(quant_mode=0))
        builder = make_turboquant_metadata_builder(backend, CPU, max_reqs=2, max_len=9, precision_window=window)
        cache = make_turboquant_cache(backend, 3, 2, CPU)[:-2] + tuple(
            torch.full((2, window, 4, 256), torch.nan, dtype=torch.float16) for _ in range(2)
        )
        pages = torch.tensor([[2], [1]], dtype=torch.int32)
        slots = torch.tensor([0, 1], dtype=torch.int32)
        q = torch.zeros(9, 4, 256, dtype=torch.float16)
        v = torch.zeros_like(q)
        v[0] = 4
        v[3] = -4
        run_attention_step(backend, builder, cache, q[:5], q[:5], v[:5], pages, slots, [3, 2], [3, 2])
        out, _ = run_attention_step(
            backend, builder, cache, q[:6], q[:6], torch.zeros_like(q[:6]), pages.flip(0), slots.flip(0), [3, 7], [1, 4]
        )
        assert out.dtype == torch.float16
        torch.testing.assert_close(out[0], torch.full_like(q[0], -4 / 3))
        assert not out[-1].count_nonzero()
        _, cold = _recover_history(backend, cache, pages[0], 4, CPU)
        assert cold[0].mean() > 1
        for index in range(1, 5):
            torch.testing.assert_close(out[index].float(), v[0].float() / (index + 3), rtol=0.005, atol=0.002)


@pytest.mark.parametrize("codec", [1, 2])
@pytest.mark.parametrize("prior,state", [(0, "PrefillNoCache"), (65, "PrefillCacheHit"), (127, "ChunkedPrefill")])
@pytest.mark.parametrize("window", [0, 3])
def test_prefill_writer_independence(monkeypatch, codec, prior, state, window):
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", str(codec))
    monkeypatch.setenv("TURBOQUANT_KERNEL_STAGES", "none")
    monkeypatch.delenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", raising=False)
    monkeypatch.setattr(turboquant_v1.AscendAttentionBackendImpl, "forward", _base_method("forward"), raising=False)
    monkeypatch.setattr(turboquant_v1, "notify_kv_cache_written", lambda: None)
    monkeypatch.setattr(turboquant_v1, "_stream_is_capturing", lambda: False)
    monkeypatch.setattr(turboquant_ops, "_stream_is_capturing", lambda: False)
    backend = make_turboquant_backend(2, 1, 256)
    backend.adapter = TurboQuantOpsAdapter(TurboQuantOpsConfig(quant_mode=codec))
    backend._uses_e8 = codec == 2
    backend._standalone_e8 = backend.pcp_enabled = False
    backend.attn_type = "decoder"
    backend.key_cache = backend.value_cache = None
    backend._run_dense_attention = lambda **kwargs: _fia(scale=backend.scale, **kwargs)
    pages = torch.tensor([[1, 0]], dtype=torch.int32)
    cache = make_turboquant_cache(backend, 2, 1, CPU)[:-2] if codec == 2 else make_cache(2, 128, 1, 256)
    if window:
        cache += tuple(torch.empty(1, window, 1, 256, dtype=torch.bfloat16) for _ in range(2))
        planner = PrecisionPlanner(window, 1, 256, CPU)
    layer = SimpleNamespace(layer_name="test", _k_scale_float=1.0, _v_scale_float=1.0)

    def step(start, count, phase):
        end = start + count
        pos = torch.arange(start, end)
        meta = SimpleNamespace(
            attn_state=getattr(turboquant_v1.AscendAttentionState, phase),
            uses_pcp_sharded_layout=False,
            model_runner_type="generate",
            causal=True,
            num_actual_tokens=count,
            actual_seq_lengths_q=[count],
            seq_lens_list=[end],
            seq_lens=torch.tensor([end]),
            block_tables=pages,
            slot_mapping=pages[0, pos // 128] * 128 + pos % 128,
            attn_mask=None,
            turboquant_trusted_prefill_slots=True,
            turboquant_block_table_cpu=pages,
            turboquant_bf16_slots_cpu=torch.tensor([0]),
            turboquant_num_blocks=2,
        )
        if window:
            vars(meta).update(planner.build(meta, pages, meta.seq_lens, torch.tensor([count]), 1, codec == 2, False))
        elif codec == 2:
            meta.turboquant_e8_batch = turboquant_e8.prepare_batch(
                pages,
                meta.seq_lens,
                torch.tensor([count]),
                num_tokens=count,
                num_blocks=2,
                block_size=128,
                num_kv_heads=1,
                device=CPU,
                use_reader=False,
            )
        q = torch.zeros(count, 2, 256, dtype=torch.bfloat16)
        k = torch.ones_like(q[:, :1])
        return backend.forward(layer, q, k, k * (2 if start else 1), cache, meta, output=torch.empty_like(q))

    if prior and codec == 2:
        for plane in cache[:2]:
            plane.zero_()
            plane[..., turboquant_e8.E8_SCALE_OFFSET :].view(torch.float32).fill_(0.5)
        for ring in cache[2:]:
            ring.fill_(1)
    elif prior:
        step(0, prior, "PrefillNoCache")
    snapshot = tuple(t.clone() for t in cache)
    expected = step(prior, 6, state)
    for plane, original in zip(cache, snapshot):
        plane.copy_(original)
    name = "write_e8_slots" if codec == 2 else ("reshape_scatter_decode" if window else "reshape_and_cache_prefill")
    writer = getattr(backend.adapter, name)

    def corrupt_writer(key, value, *args, **kwargs):
        return writer(key, -value, *args, **kwargs)

    spy = Mock(side_effect=corrupt_writer)
    monkeypatch.setattr(backend.adapter, name, spy)
    actual = step(prior, 6, state)
    spy.assert_called_once()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    if not prior:
        assert torch.equal(actual, torch.ones_like(actual))
    else:
        length = prior - window
        if codec == 2:
            old_value = backend.emulator.inverse_rotate(_cached_rows(snapshot[:2], pages[0], length)[1])
        else:
            _, old_value = _recover_history(backend, snapshot, pages[0, :1], length, CPU)
        prefix_sum = old_value[:length].bfloat16().float().sum(0) + window
        for n, result in enumerate(actual, 1):
            mean = (prefix_sum + 2 * n) / (prior + n)
            torch.testing.assert_close(result, mean.expand_as(result).bfloat16(), rtol=0, atol=0)


def test_large_e8_prefill_bounds_encoder_workspace(monkeypatch):
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", "2")
    monkeypatch.delenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", raising=False)
    window, block, count = 73, 1024, 1102
    with turboquant_digital_twin():
        backend = make_turboquant_backend(2, 1, 256)
        builder = make_turboquant_metadata_builder(
            backend, CPU, max_reqs=1, max_len=65536, precision_window=window, block_size=block
        )
        packed = make_turboquant_cache(backend, 3, 1, CPU, block_size=block)[:-2]
        rings = tuple(torch.empty(1, window, 1, 256, dtype=torch.bfloat16) for _ in range(2))
        q, k, v = (torch.randn(count, h, 256).bfloat16() for h in (2, 1, 1))
        pages = torch.tensor([[2, 0]], dtype=torch.int32)
        prefill = Mock()
        writer = Mock()
        monkeypatch.setattr(backend, "_prefill_rows", prefill)
        monkeypatch.setattr(backend.adapter, "write_e8_slots", writer)
        run_attention_step(backend, builder, packed + rings, q, k, v, pages, torch.tensor([0]), [count], [count])
        prefill.assert_called_once()
        writes = [call.args for call in writer.call_args_list]
        assert [len(call[0]) for call in writes] == [256, 256, 256, 256, 5]
        assert all(call[4].data_ptr() % 32 == 0 for call in writes)
        assert torch.cat([call[4] for call in writes]).tolist() == [*range(2048, 3072), *range(5)]
        for i, original in enumerate((k, v)):
            assert torch.equal(torch.cat([call[i] for call in writes]), original[:-window])
            assert torch.equal(rings[i][0, torch.arange(count - window, count) % window], original[-window:])


def test_e8_prefill_crosses_scheduler_page_and_reuses_ring(monkeypatch):
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", "2")
    monkeypatch.delenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", raising=False)
    window, block, old, count = 67, 1024, 1023, 5
    pages = torch.tensor([[2, 0]], dtype=torch.int32)
    slots = torch.tensor([0])
    rng = torch.Generator().manual_seed(327)
    with turboquant_digital_twin():
        backend = make_turboquant_backend(2, 1, 256)
        builder = make_turboquant_metadata_builder(
            backend, CPU, max_reqs=1, max_len=2048, precision_window=window, block_size=block
        )
        packed = make_turboquant_cache(backend, 3, 1, CPU, block_size=block)[:-2]
        for plane in packed:
            labels = torch.randint(65536, (48, 64, 32), generator=rng).to(torch.uint16)
            plane.copy_(turboquant_e8.pack_packets(labels, torch.full((48, 64), 0.25)).view_as(plane))
        exact = tuple(torch.randn(window, 1, 256, generator=rng).bfloat16() for _ in range(2))
        rings = tuple(t.roll(old % window, dims=0).unsqueeze(0) for t in exact)
        q, k, v = (torch.randn(count, h, 256, generator=rng).bfloat16() for h in (2, 1, 1))
        backend._bind_codec_constants(SimpleNamespace(), CPU)
        prefix = [backend.emulator.inverse_rotate(t).bfloat16() for t in _cached_rows(packed, pages[0], old)]
        expected_cache = tuple(t.clone() for t in packed)
        destinations = torch.tensor([3071, 0, 1, 2, 3])
        turboquant_reference_cache.write_e8_slots(
            exact[0][:count], exact[1][:count], *expected_cache, destinations, backend.emulator
        )
        for start in (old + window, 0):
            output, meta = run_attention_step(
                backend, builder, packed + rings, q, k, v, pages, slots, [start + count], [count]
            )
            for i in range(count):
                keys, values = (
                    (torch.cat((p, e, new[: i + 1])) if start else new[: i + 1]).double().squeeze(1)
                    for p, e, new in zip(prefix, exact, (k, v))
                )
                expected = ((q[i].double() @ keys.T) * backend.scale).softmax(-1) @ values
                torch.testing.assert_close(output[i].float(), expected.float(), atol=0.01, rtol=0.02)
            assert meta.precision_requests[0].destinations.tolist() == (destinations.tolist() if start else [])
            assert all(torch.equal(a, b) for a, b in zip(packed, expected_cache))


def _stats_reference(query, key, value, tables, lengths, scratch, output, stats, block, splits, capacity, scale):
    for i, length in enumerate(lengths.tolist()):
        if not length:
            output[i].zero_()
            stats[i, :, 0].fill_(torch.finfo(torch.float32).min)
            stats[i, :, 1].zero_()
            continue
        k, v = (
            p.repeat_interleave(query.shape[1] // key.shape[2], dim=1).float()
            for p in _cached_rows((key, value), tables[i], length)
        )
        scores = torch.einsum("hd,thd->ht", query[i], k) * scale
        maximum = scores.amax(-1)
        stats[i, :, 0] = maximum
        stats[i, :, 1] = (scores - maximum[:, None]).exp().sum(-1)
        output[i].copy_(torch.einsum("ht,thd->hd", scores.softmax(-1), v))


@pytest.mark.parametrize(
    "histories,splits,block,window",
    [
        ([0, 1, 63, 64], 1, 128, 3),
        ([65, 127, 128, 129], 3, 128, 3),
        ([193, 255, 256, 257], 4, 128, 3),
        ([63, 64, 65, 129], 1, 64, 7),
        ([0, 959, 1024, 1025], 3, 1024, 73),
        ([63, 65, 1023, 1025], 1, 1024, 1031),
    ],
)
def test_batched_precision_contract(monkeypatch, histories, splits, block, window):
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", "2")
    monkeypatch.delenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", raising=False)
    with turboquant_digital_twin():
        monkeypatch.setattr(turboquant_metadata, "turboquant_e8_standalone_supported", lambda config: True)
        monkeypatch.setattr(turboquant_metadata, "_is_op_registered", lambda *args: True)
        monkeypatch.setattr(turboquant_metadata, "turboquant_aic_capacity", lambda *args: 32)
        monkeypatch.setattr(turboquant_e8, "scratch_bytes", lambda *args: 4096)
        monkeypatch.setattr(turboquant_e8, "decode_with_stats", _stats_reference)
        check_precision_serving(monkeypatch, CPU, histories, splits, block, window)


def test_native_mixed_prompt_decode_metadata(monkeypatch):
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", "2")
    monkeypatch.delenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", raising=False)
    with turboquant_digital_twin():
        backend = make_turboquant_backend(8, 2, 256)
        monkeypatch.setattr(turboquant_metadata, "turboquant_e8_standalone_supported", lambda config: True)
        monkeypatch.setattr(turboquant_metadata, "_is_op_registered", lambda *args: False)
        with pytest.raises(RuntimeError, match="decode_with_stats"):
            make_turboquant_metadata_builder(backend, CPU, max_reqs=4, max_len=256, precision_window=7)
        monkeypatch.setattr(turboquant_metadata, "_is_op_registered", lambda *args: True)
        monkeypatch.setattr(turboquant_metadata, "turboquant_aic_capacity", lambda *args: 28)
        monkeypatch.setattr(turboquant_e8, "scratch_bytes", lambda *args: 4096)
        builder = make_turboquant_metadata_builder(backend, CPU, max_reqs=4, max_len=256, precision_window=7)
        table = torch.tensor([[5, 2], [4, 1], [0, 6], [3, 7]], dtype=torch.int32)
        common = SimpleNamespace(
            num_reqs=4,
            num_actual_tokens=6,
            turboquant_block_table_cpu=table,
            turboquant_bf16_slots_cpu=torch.arange(4),
            turboquant_num_blocks=8,
            is_prefilling=torch.tensor([True, False, True, False]),
        )
        fields = builder._build_backend_metadata(
            common,
            block_table=table,
            query_lens=torch.tensor([1, 1, 3, 1]),
            seq_lens=torch.tensor([136, 136, 8, 7]),
            num_decodes=2,
            num_prefills=2,
        )
        assert fields["precision_decode_rows"].tolist() == [1, 5]
        assert fields["turboquant_context_lens"].tolist() == [129, 0]
        assert torch.equal(fields["tq_history_block_table"], table[[1, 3]])
        prompt, decode, chunk, empty = fields["precision_requests"]
        assert prompt.e8_request.context_length == 128
        assert chunk.history_length == 0
        assert decode.e8_request is empty.e8_request is None
