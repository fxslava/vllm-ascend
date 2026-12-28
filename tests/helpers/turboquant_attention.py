"""Shared attention fixtures and numerical oracles for TurboQuant tests."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl, AscendAttentionMetadataBuilder
from vllm_ascend.attention.turboquant.metadata import AscendTurboQuantMetadataBuilder
from vllm_ascend.attention.turboquant_v1 import AscendTurboQuantBackend, AscendTurboQuantBackendImpl
from vllm_ascend.quantization.methods.kv_cache.turboquant import e8 as turboquant_e8
from vllm_ascend.quantization.methods.kv_cache.turboquant import reference_cache as turboquant_reference_cache
from vllm_ascend.quantization.methods.kv_cache.turboquant.gqa import (
    TURBOQUANT_KERNEL_BLOCK_SIZE,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant.layout import (
    e8_cache_shape,
    turboquant_packed_cache_shape,
    turboquant_scale_cache_shape,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant.plan import resolve_plan


def make_turboquant_backend(
    num_heads: int, num_kv_heads: int, head_size: int, *, precision_window: int = 0
) -> AscendTurboQuantBackendImpl:
    """Supply model configuration normally obtained from the running vLLM engine."""

    def init_base(backend, **kwargs):
        for name in ("num_heads", "num_kv_heads", "head_size", "scale", "kv_sharing_target_layer_name"):
            setattr(backend, name, kwargs[name])
        backend.kv_cache_dtype = torch.bfloat16
        backend.use_bnsd_kv_cache = False

    plan = None
    if precision_window:
        config = SimpleNamespace(
            additional_config={"swa_sink_prefill": {"enabled": True, "swa_window": precision_window}},
            model_config=SimpleNamespace(),
            parallel_config=SimpleNamespace(),
        )
        plan = resolve_plan(config)
    with patch.object(AscendAttentionBackendImpl, "__init__", init_base):
        return AscendTurboQuantBackend.get_impl_cls()(
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            scale=head_size**-0.5,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="auto",
            logits_soft_cap=None,
            attn_type="decoder",
            kv_sharing_target_layer_name=None,
            plan=plan,
        )


def make_turboquant_metadata_builder(
    backend: AscendTurboQuantBackendImpl,
    device: torch.device,
    *,
    max_reqs: int,
    max_len: int,
    precision_window: int = 0,
    block_size: int = TURBOQUANT_KERNEL_BLOCK_SIZE,
) -> AscendTurboQuantMetadataBuilder:
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=max_reqs, max_num_batched_tokens=max_reqs * max_len),
        model_config=SimpleNamespace(max_model_len=max_len, get_num_attention_heads=lambda _: backend.num_heads),
        parallel_config=SimpleNamespace(),
    )
    spec = SimpleNamespace(
        num_kv_heads=backend.num_kv_heads,
        head_size=backend.head_size,
        block_size=block_size,
        precision_window=precision_window,
        uses_swa_sink=True,
        codec=backend.plan.ops.codec,
    )

    def init_builder(self, *args):
        self.max_num_blocks_per_req = -(-max_len // TURBOQUANT_KERNEL_BLOCK_SIZE)

    with patch.object(AscendAttentionMetadataBuilder, "__init__", init_builder):
        return AscendTurboQuantMetadataBuilder(spec, ["attention"], config, device, plan=backend.plan)


def make_turboquant_cache(
    backend, num_blocks: int, max_reqs: int, device: torch.device, *, block_size: int = TURBOQUANT_KERNEL_BLOCK_SIZE
):
    """Create the backend's compressed planes and three BF16 pages per slot."""
    heads, head_size = backend.num_kv_heads, backend.head_size
    if backend._uses_e8:
        packed = e8_cache_shape(num_blocks, block_size, heads, head_size)
        compressed = tuple(torch.full(packed, 127, dtype=torch.uint8, device=device) for _ in range(2))
    else:
        _, *packed = turboquant_packed_cache_shape(num_blocks, block_size, heads, head_size)
        compressed = tuple(torch.full(packed, 127, dtype=torch.int8, device=device) for _ in range(2))
        scales = turboquant_scale_cache_shape(num_blocks, block_size, heads)
        compressed += (torch.full(scales, torch.nan, dtype=torch.float32, device=device),)
    hot = tuple(
        torch.full((max_reqs * 3, block_size, heads, head_size), torch.nan, dtype=torch.bfloat16, device=device)
        for _ in range(2)
    )
    return (*compressed, *hot)


def _visible_positions(position, sink, window):
    return sorted(set(range(min(sink, position + 1))) | set(range(max(0, position + 1 - window), position + 1)))


def _attention(query, key, value, mask, scale):
    key = key.repeat_interleave(query.shape[1] // key.shape[1], dim=1)
    value = value.repeat_interleave(query.shape[1] // value.shape[1], dim=1)
    scores = torch.einsum("qhd,khd->hqk", query.double(), key.double()) * scale
    if mask is not None:
        scores.masked_fill_(mask[..., : key.shape[0]].reshape(query.shape[0], key.shape[0]), -torch.inf)
    return torch.einsum("hqk,khd->qhd", scores.softmax(-1), value.double()).to(query.dtype)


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


def _oracle(query, key, value, cold, window, boundaries):
    expected = []
    repeats = query.size(1) // key.size(1)
    start = 0
    splits = []
    for stop in boundaries:
        count = stop - start
        split = max(0, (stop if count == 1 else start) - window)
        splits.extend([split] * count)
        start = stop
    for end, q in enumerate(query, 1):
        split = splits[end - 1]
        k, v = (
            torch.cat((packed[:split], dense[split:end])).double().repeat_interleave(repeats, dim=1)
            for packed, dense in zip(cold, (key, value))
        )
        scores = torch.einsum("hd,thd->ht", q.double(), k) * q.size(-1) ** -0.5
        expected.append(torch.einsum("ht,thd->hd", scores.softmax(-1), v))
    return torch.stack(expected).float()


def _cached_rows(cache, pages, length):
    result = []
    for plane in cache:
        packets = plane.cpu()[pages.long()].flatten(0, 2)
        decoded = turboquant_reference_cache.decode_e8_labels(*turboquant_e8.unpack_packets(packets))
        result.append(decoded.view(-1, plane.shape[2], 64, 256).transpose(1, 2).flatten(0, 1)[:length])
    return result


def check_precision_serving(monkeypatch, device, histories, splits, block=128, window=3):
    heads, kv_heads = 16, 2
    batch = len(histories)
    generator = torch.Generator().manual_seed(127)
    pages = torch.randperm(batch * 3, generator=generator, dtype=torch.int32).view(batch, 3)
    table = pages.to(device)
    backend = make_turboquant_backend(heads, kv_heads, 256, precision_window=window)
    builder = make_turboquant_metadata_builder(
        backend, device, max_reqs=batch, max_len=3 * block, precision_window=window, block_size=block
    )
    assert builder.max_num_blocks_per_req == 3
    assert builder._standalone_e8
    if device.type == "npu":
        assert backend.adapter.standalone_e8
    compressed = make_turboquant_cache(backend, batch * 3, batch, device, block_size=block)[:-2]
    tiles = block // 64
    for plane in compressed:
        labels = torch.randint(65536, (batch * 3 * tiles * kv_heads, 64, 32), generator=generator).to(torch.uint16)
        scales = torch.full(labels.shape[:2], torch.nan)
        for i, h in enumerate(histories):
            for pos in range(h - 1):
                packet = (int(pages[i, pos // block]) * tiles + pos % block // 64) * kv_heads
                scales[packet : packet + kv_heads, pos % 64] = 0.5
        plane.copy_(turboquant_e8.pack_packets(labels, scales).view_as(plane))
    rings = tuple(
        torch.randn(batch, window, kv_heads, 256, generator=generator).bfloat16().to(device) for _ in range(2)
    )
    q, k, v = (
        torch.randn(batch, n, 256, generator=generator).bfloat16().to(device) for n in (heads, kv_heads, kv_heads)
    )
    common = SimpleNamespace(
        num_reqs=batch,
        num_actual_tokens=batch,
        turboquant_block_table_cpu=pages,
        turboquant_bf16_slots_cpu=torch.arange(batch),
        turboquant_num_blocks=batch * 3,
    )
    fields = builder._build_backend_metadata(
        common,
        block_table=table,
        query_lens=torch.ones(batch, dtype=torch.int32),
        seq_lens=torch.tensor(histories, dtype=torch.int32) + window,
        num_decodes=batch,
        num_prefills=0,
    )
    assert fields["turboquant_context_lens"].tolist() == histories
    assert fields["tq_history_block_table"].data_ptr() == table.data_ptr()
    assert fields["turboquant_workspace"] is builder._workspace
    assert all(r.e8_request is None for r in fields["precision_requests"])
    for i, (h, request) in enumerate(zip(histories, fields["precision_requests"])):
        expected = [int(pages[i, (h - 1) // block]) * block + (h - 1) % block] if h else []
        assert request.destinations.tolist() == expected
    plan = fields["turboquant_decode_plan"]
    assert splits <= plan.num_splits
    fields["turboquant_decode_plan"] = replace(plan, num_splits=splits)
    meta = SimpleNamespace(num_actual_tokens=batch, causal=True, **fields)
    decode = Mock(wraps=turboquant_e8.decode_with_stats)
    monkeypatch.setattr(turboquant_e8, "decode_with_stats", decode)
    monkeypatch.setattr(turboquant_e8, "reader", Mock(side_effect=AssertionError))
    monkeypatch.setattr(backend.adapter, "read_e8_packets", Mock(side_effect=AssertionError))
    out = backend.forward(SimpleNamespace(), q, k, v, compressed + rings, meta, output=torch.empty_like(q))
    decode.assert_called_once()
    assert decode.call_args.args[8] == block
    stats = meta.precision_decode_stats.cpu()
    for i, h in enumerate(histories):
        cold = _cached_rows(compressed, pages[i], h)
        key, value = (
            torch.cat((backend.emulator.inverse_rotate(old.to(device)).cpu() if h else old, ring[i].cpu().float()))
            .repeat_interleave(heads // kv_heads, dim=1)
            .double()
            for old, ring in zip(cold, rings)
        )
        scores = torch.einsum("hd,thd->ht", q[i].cpu().double(), key) * backend.scale
        expected = torch.einsum("ht,thd->hd", scores.softmax(-1), value)
        torch.testing.assert_close(out[i].cpu().float(), expected.float(), atol=0.012, rtol=0.02)
        actual_lse = stats[i, :, 0] + stats[i, :, 1].log()
        torch.testing.assert_close(actual_lse, scores[:, :h].logsumexp(-1).float(), atol=0.002, rtol=0.002)
