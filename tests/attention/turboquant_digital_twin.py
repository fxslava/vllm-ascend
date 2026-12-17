# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scoped Torch implementations of the operators used by hybrid attention."""

from __future__ import annotations

import argparse
import os
from collections import Counter
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import torch
import torch_npu

from vllm_ascend.attention import (
    turboquant_codec,
    turboquant_e8,
    turboquant_metadata,
    turboquant_ops,
    turboquant_reference_cache,
    turboquant_v1,
)
from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl, AscendAttentionMetadataBuilder
from vllm_ascend.attention.turboquant_codec import TurboQuantEmulator
from vllm_ascend.attention.turboquant_config import (
    TURBOQUANT_FIA_VERSION_ENV,
    TURBOQUANT_KERNEL_BLOCK_SIZE,
    TURBOQUANT_NAMESPACE_ENV,
    TURBOQUANT_STAGE_UNROTATED,
    TURBOQUANT_STAGES_ENV,
    TurboQuantValueLayout,
    turboquant_quant_mode,
)
from vllm_ascend.attention.turboquant_hybrid_attention import TURBOQUANT_PARTIAL_SUM_LANE, dense_attention_with_lse
from vllm_ascend.attention.turboquant_layout import (
    E8_PACKET_BYTES,
    E8_PACKET_ROWS,
    e8_cache_shape,
    turboquant_packed_cache_shape,
    turboquant_scale_cache_shape,
)
from vllm_ascend.attention.turboquant_metadata import AscendTurboQuantMetadataBuilder
from vllm_ascend.attention.turboquant_v1 import AscendTurboQuantBackendImpl


def _fia(query, key, value, mask, scale):
    """Match BSND output and BNSD LSE layouts of both FIA wrappers."""
    group_size = query.shape[2] // key.shape[2]
    query = query.transpose(1, 2)
    key = key.repeat_interleave(group_size, dim=2).transpose(1, 2)
    value = value.repeat_interleave(group_size, dim=2).transpose(1, 2)
    scores = (query.float() @ key.float().transpose(-1, -2)) * scale
    if mask is not None:
        scores.masked_fill_(mask, -torch.inf)
    lse = scores.logsumexp(dim=-1, keepdim=True)
    output = scores.softmax(dim=-1) @ value.float()
    return output.transpose(1, 2).to(query.dtype), lse


def _build_tiling(
    lengths, tiling, heads, kv_heads, head_size, block_size, max_blocks, splits, heads_per_task, limit, capacity
):
    assert lengths.device.type == "cpu"
    assert capacity == 32
    assert splits > 1 and limit == 0
    tiling[:2].copy_(torch.tensor([splits, limit], dtype=tiling.dtype))


def _write_lm4(key, value, key_cache, value_cache, scale_cache, slots, signs, value_fold):
    emulator = TurboQuantEmulator(key.shape[-1], key.device)
    torch.testing.assert_close(signs, emulator.pi_signs)
    turboquant_reference_cache.write_slots(
        key,
        value,
        key_cache,
        value_cache,
        scale_cache,
        slots,
        emulator,
        rotate=lambda rows, codec: codec.rotate(rows),
        layout=TurboQuantValueLayout.NZ_TILED,
        lloyd_max_folds=("key", value_fold),
    )


def _scatter(key, value, key_cache, value_cache, scale_cache, slots, signs, inv_sqrt_len, quant_mode):
    assert quant_mode == 1
    _write_lm4(key, value, key_cache, value_cache, scale_cache, slots, signs, "key")


def _prefill_write(key, value, key_cache, value_cache, scale_cache, slots, signs, tables, inv_sqrt_len, quant_mode):
    assert quant_mode == 1
    _write_lm4(key, value, key_cache, value_cache, scale_cache, slots, signs, "value")


def _decode(
    query,
    signs,
    rot_tables,
    h16,
    gate,
    key_cache,
    value_cache,
    scale_cache,
    block_tables,
    context_lens,
    tiling,
    workspace,
    query_rot,
    output,
    heads,
    kv_heads,
    splits,
    heads_per_task,
    stage,
    scale,
    inv_sqrt_len,
    decode_unpack,
    limit,
):
    assert splits > 1 and limit == 0 and gate is None and stage == TURBOQUANT_STAGE_UNROTATED
    assert decode_unpack == 3 and query.is_contiguous()
    assert torch.equal(tiling[:2], tiling.new_tensor([splits, limit]))
    tokens, _, head_size = query.shape
    block_size = key_cache.shape[1]
    emulator = TurboQuantEmulator(head_size, query.device)
    rotated = emulator.rotate(query) * inv_sqrt_len
    query_rot.copy_(rotated.flatten())
    assert torch.equal(block_tables, block_tables[:1].expand_as(block_tables))
    assert torch.equal(context_lens, context_lens[:1].expand_as(context_lens))
    codes_k, scales_k, codes_v, scales_v = turboquant_reference_cache.gather_pages_nz(
        key_cache, value_cache, scale_cache, block_tables[:1]
    )
    key = emulator.dequantize(emulator.unpack(codes_k[0]), scales_k[0]).repeat_interleave(heads // kv_heads, dim=1)
    value = emulator.dequantize(emulator.unpack(codes_v[0]), scales_v[0]).repeat_interleave(heads // kv_heads, dim=1)
    scores = torch.einsum("thd,khd->thk", rotated, key) * scale

    # Emulate the native page split, including kernels that write no rows for
    # inactive splits. NaNs in empty maxima detect accidental use of those lanes.
    records = workspace.view(tokens, heads, splits, -1)
    records.zero_()
    records[..., head_size].fill_(torch.nan)
    length = int(context_lens[0])
    pages = (length + block_size - 1) // block_size
    rows_per_split = (pages + splits - 1) // splits * block_size
    for split, start in enumerate(range(0, length, rows_per_split)):
        end = min(start + rows_per_split, length)
        logits = scores[..., start:end]
        maximum = logits.amax(dim=-1)
        weights = (logits - maximum.unsqueeze(-1)).exp()
        records[..., split, :head_size] = torch.einsum("thk,khd->thd", weights, value[start:end])
        records[..., split, head_size] = maximum
        records[..., split, head_size + TURBOQUANT_PARTIAL_SUM_LANE] = weights.sum(dim=-1)
    # Match the native tail descriptor even when the last page is only partly written.
    output.copy_(
        emulator.inverse_rotate(torch.einsum("thk,khd->thd", scores[..., :length].softmax(dim=-1), value[:length]))
    )


def _e8_reader(query, key, value, offsets, output, key_witness, value_witness, score_witness, tiles, last_rows, scale):
    ids = offsets[:tiles] // E8_PACKET_BYTES
    k, v = (
        turboquant_reference_cache.decode_e8_labels(*turboquant_e8.unpack_packets(plane[ids])) for plane in (key, value)
    )
    key_witness.copy_(k)
    value_witness.copy_(v)
    scores = query[: turboquant_e8.E8_READER_HEADS] @ k.flatten(0, 1).float().T
    score_witness.copy_(scores.reshape(scores.shape[0], tiles, E8_PACKET_ROWS).transpose(0, 1))
    length = (tiles - 1) * E8_PACKET_ROWS + last_rows
    output.copy_((scores[:, :length] * scale).softmax(dim=-1) @ v.flatten(0, 1)[:length].float())


def _e8_dequant(labels, scales, bf16, int8):
    bf16.copy_(turboquant_reference_cache.decode_e8_labels(labels, scales))
    int8.copy_(turboquant_reference_cache.decode_e8_labels(labels, scales, dtype=torch.int8))


def _e8_dequant_packet(packets, bf16, int8):
    _e8_dequant(*turboquant_e8.unpack_packets(packets), bf16, int8)


@contextmanager
def turboquant_digital_twin() -> Iterator[Counter[str]]:
    """Install CPU/CUDA reference ops and return launch counts for assertions."""
    token = uuid4().hex
    lm4_ns = f"tq_twin_lm4_{token}"
    e8_ns = f"tq_twin_e8_{token}"
    fia_ns = f"tq_twin_fia_{token}"
    calls: Counter[str] = Counter()

    def register(library, schema, implementation):
        name = schema.split("(", 1)[0]

        def record(*args):
            calls[name] += 1
            return implementation(*args)

        library.define(schema)
        library.impl(name, record, "CPU")
        library.impl(name, record, "CUDA")

    with ExitStack() as stack:
        stack.enter_context(
            patch.dict(os.environ, {TURBOQUANT_NAMESPACE_ENV: lm4_ns, TURBOQUANT_STAGES_ENV: "scatter,decode"})
        )
        stack.enter_context(patch.object(turboquant_codec, "TURBOQUANT_QUANT_MODE", turboquant_quant_mode()))
        # The CPU UT fixture installs a truthy MagicMock for unknown NPU calls.
        stack.enter_context(patch.object(turboquant_v1, "_stream_is_capturing", return_value=False))
        stack.enter_context(patch.object(turboquant_ops, "_stream_is_capturing", return_value=False))
        stack.enter_context(patch.object(turboquant_ops, "_TURBOQUANT_EXTENSION_LOADED", True))
        stack.enter_context(patch.object(turboquant_ops, "turboquant_aic_capacity", lambda device, namespace: 32))
        libraries = [torch.library.Library(ns, "FRAGMENT") for ns in (lm4_ns, e8_ns, fia_ns)]
        for library in libraries:
            stack.callback(library._destroy)
        lm4, e8, fia = libraries
        register(
            lm4,
            "npu_turboquant_build_decode_tiling(Tensor lengths, Tensor! tiling, int heads, int kv_heads, "
            "int head_size, int block_size, int max_blocks, int splits, int heads_per_task, int limit, "
            "int capacity) -> ()",
            _build_tiling,
        )
        register(
            lm4,
            "npu_turboquant_reshape_and_cache_a8(Tensor key, Tensor value, Tensor! key_cache, Tensor! value_cache, "
            "Tensor! scale_cache, Tensor slots, Tensor signs, Tensor tables, float inv_sqrt_len, int quant_mode) -> ()",
            _prefill_write,
        )
        register(
            lm4,
            "npu_turboquant_reshape_scatter_aiv(Tensor key, Tensor value, Tensor! key_cache, Tensor! value_cache, "
            "Tensor! scale_cache, Tensor slots, Tensor signs, float inv_sqrt_len, int quant_mode) -> ()",
            _scatter,
        )
        register(
            lm4,
            "npu_turboquant_fused_decode(Tensor query, Tensor signs, Tensor rot_tables, Tensor h16, Tensor? gate, "
            "Tensor key, Tensor value, Tensor scales, Tensor tables, Tensor lengths, Tensor tiling, Tensor! workspace, "
            "Tensor! query_rot, Tensor! output, int heads, int kv_heads, int splits, int heads_per_task, int stage, "
            "float scale, float inv_sqrt_len, int decode_unpack, int limit) -> ()",
            _decode,
        )
        register(
            e8,
            "reader(Tensor query, Tensor key, Tensor value, Tensor offsets, Tensor! output, Tensor! key_witness, "
            "Tensor! value_witness, Tensor! score_witness, int tiles, int last_rows, float scale) -> ()",
            _e8_reader,
        )
        register(e8, "dequant(Tensor labels, Tensor scales, Tensor! bf16, Tensor! int8) -> ()", _e8_dequant)
        register(e8, "dequant_packet(Tensor packets, Tensor! bf16, Tensor! int8) -> ()", _e8_dequant_packet)
        register(
            fia, "score(Tensor query, Tensor key, Tensor value, Tensor? mask, float scale) -> (Tensor, Tensor)", _fia
        )
        stack.enter_context(patch.object(torch.ops, "turboquant_e8_ops", getattr(torch.ops, e8_ns)))
        is_registered = turboquant_ops._is_op_registered

        def check_operator(namespace, name):
            return is_registered(e8_ns if namespace == turboquant_e8.E8_OPS_NAMESPACE else namespace, name)

        for module in (turboquant_ops, turboquant_metadata):
            stack.enter_context(patch.object(module, "_is_op_registered", check_operator))

        def fia_v1(query, key, value, *, atten_mask, input_layout, scale, softmax_lse_flag=False, **kwargs):
            assert input_layout == "BSND"
            calls["fia_v1"] += 1
            return getattr(torch.ops, fia_ns).score(query, key, value, atten_mask, scale)

        def fia_v2(query, key, value, *, atten_mask, input_layout, softmax_scale, return_softmax_lse=False, **kwargs):
            assert input_layout == "BSND"
            calls["fia_v2"] += 1
            return getattr(torch.ops, fia_ns).score(query, key, value, atten_mask, softmax_scale)

        stack.enter_context(patch.object(torch_npu, "npu_fused_infer_attention_score", fia_v1, create=True))
        stack.enter_context(patch.object(torch_npu, "npu_fused_infer_attention_score_v2", fia_v2, create=True))
        stack.enter_context(patch.object(turboquant_v1, "notify_kv_cache_written", lambda: None))
        if not hasattr(turboquant_v1.logger, "info_once"):
            stack.enter_context(patch.object(turboquant_v1.logger, "info_once", turboquant_v1.logger.info, create=True))
        yield calls


def make_digital_twin_backend(num_heads: int, num_kv_heads: int, head_size: int) -> AscendTurboQuantBackendImpl:
    """Supply model configuration normally obtained from the running vLLM engine."""

    def init_base(backend, **kwargs):
        for name in ("num_heads", "num_kv_heads", "head_size", "scale", "kv_sharing_target_layer_name"):
            setattr(backend, name, kwargs[name])
        backend.kv_cache_dtype = torch.bfloat16
        backend.use_bnsd_kv_cache = False

    with patch.object(AscendAttentionBackendImpl, "__init__", init_base):
        return AscendTurboQuantBackendImpl(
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
        )


def make_digital_twin_metadata_builder(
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
        uses_e8=backend._uses_e8,
    )

    def init_builder(self, *args):
        self.max_num_blocks_per_req = -(-max_len // TURBOQUANT_KERNEL_BLOCK_SIZE)

    with patch.object(AscendAttentionMetadataBuilder, "__init__", init_builder):
        return AscendTurboQuantMetadataBuilder(spec, ["attention"], config, device)


def make_digital_twin_cache(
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


def run_attention_step(backend, builder, cache, query, key, value, block_table, request_slots, contexts, query_lengths):
    """Exercise the backend's actual metadata hook and pre-gate forward path."""
    common = SimpleNamespace(
        num_actual_tokens=sum(query_lengths),
        num_input_tokens=query.shape[0],
        turboquant_block_table_cpu=block_table,
        turboquant_bf16_slots_cpu=request_slots,
        turboquant_num_blocks=cache[0].shape[0],
    )
    fields = builder._build_backend_metadata(
        common,
        block_table=block_table,
        query_lens=torch.tensor(query_lengths, dtype=torch.int32),
        seq_lens=torch.tensor(contexts, dtype=torch.int32),
        num_decodes=sum(length == 1 for length in query_lengths),
        num_prefills=sum(length > 1 for length in query_lengths),
    )
    metadata = SimpleNamespace(num_actual_tokens=common.num_actual_tokens, causal=True, **fields)
    output = backend.forward(SimpleNamespace(), query, key, value, cache, metadata, output=torch.empty_like(query))
    return output, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--codec", choices=("lm4", "e8"), default="lm4")
    parser.add_argument("--length", type=int, default=513)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prefill", action="store_true", help="Process the full prompt in one step.")
    mode.add_argument("--decode", action="store_true", help="Prefill all rows except the final single-token decode.")
    args = parser.parse_args()
    if args.length < 1:
        parser.error("--length must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    device = torch.device(args.device)
    nheads, kv_heads, head_size = 8, 4 if args.codec == "lm4" else 1, 256
    codec = "1" if args.codec == "lm4" else "2"
    settings = {"VLLM_ASCEND_TURBOQUANT_QUANT_MODE": codec, TURBOQUANT_FIA_VERSION_ENV: "v2"}
    length = args.length
    block_size = TURBOQUANT_KERNEL_BLOCK_SIZE
    page_count = (length + block_size - 1) // block_size
    generator = torch.Generator().manual_seed(34)
    query, key, value = (
        torch.randn(length, heads, head_size, generator=generator, dtype=torch.bfloat16).to(device)
        for heads in (nheads, kv_heads, kv_heads)
    )
    block_table = torch.randperm(page_count, generator=generator, dtype=torch.int32)[None]
    request_slots = torch.zeros(1, dtype=torch.int32)
    with patch.dict(os.environ, settings), torch.inference_mode(), turboquant_digital_twin() as launches:
        backend = make_digital_twin_backend(nheads, kv_heads, head_size)
        builder = make_digital_twin_metadata_builder(backend, device, max_reqs=1, max_len=length)
        cache = make_digital_twin_cache(backend, page_count, 1, device)
        if args.decode and length > 1:
            run_attention_step(
                backend,
                builder,
                cache,
                query[:-1],
                key[:-1],
                value[:-1],
                block_table,
                request_slots,
                [length - 1],
                [length - 1],
            )
            query, key_input, value_input = query[-1:], key[-1:], value[-1:]
        else:
            key_input, value_input = key, value
        output, metadata = run_attention_step(
            backend,
            builder,
            cache,
            query,
            key_input,
            value_input,
            block_table,
            request_slots,
            [length],
            [query.shape[0]],
        )
        reference, _ = dense_attention_with_lse(query[-1:], key, value, backend.scale)
        rms = (output[-1].float() - reference[0]).square().mean().sqrt().item()
        print(f"{args.codec.upper()} on {device}. {length} tokens, {int(metadata.tq_history_lens[0])} compressed.")
        print(f"Final-row RMS error against BF16 K/V: {rms:.6g}")
        print(dict(launches))
