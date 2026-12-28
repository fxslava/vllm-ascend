"""Shared engine, prefill, hybrid and precision-window lifecycle."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
import torch_npu
from vllm.logger import logger
from vllm.v1.attention.backend import AttentionLayer

from vllm_ascend.attention import utils as attention_utils
from vllm_ascend.attention.attention_v1 import (
    AscendAttentionBackendImpl,
    AscendAttentionState,
    AscendMetadata,
)
from vllm_ascend.attention.swa_sink_prefill import SwaSinkPrefillPlan, SwaSinkPrefillRequest, prefill_tiles
from vllm_ascend.attention.turboquant import ops
from vllm_ascend.attention.turboquant.continuation import run_continuation, select_continuation
from vllm_ascend.attention.turboquant.hybrid import (
    empty_attention,
    merge_attention,
)
from vllm_ascend.attention.turboquant.metadata import AscendTurboQuantMetadata
from vllm_ascend.attention.turboquant.ops import TurboQuantOpsAdapter
from vllm_ascend.attention.turboquant.precision import (
    PrecisionRequest,
    chronological,
    commit_ring,
)
from vllm_ascend.attention.turboquant_telemetry import (
    InferenceTelemetry,
    prefill_range,
    record_prefill_fia,
    trace_turboquant_phase,
    turboquant_profile_enabled,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant import e8 as turboquant_e8
from vllm_ascend.quantization.methods.kv_cache.turboquant.codec import TurboQuantEmulator
from vllm_ascend.quantization.methods.kv_cache.turboquant.gqa import (
    TURBOQUANT_KERNEL_BLOCK_SIZE,
    turboquant_mode_name,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant.layout import TURBOQUANT_GROUP
from vllm_ascend.quantization.methods.kv_cache.turboquant.plan import TurboQuantPlan, runtime_plan

if TYPE_CHECKING:
    from vllm_ascend.attention.turboquant.hybrid import TurboQuantHybridChunk


class AscendTurboQuantBackendImpl(AscendAttentionBackendImpl):
    """Common steps run in scheduler order. Concrete codecs own compressed KV access."""

    _uses_e8: bool
    _compressed_planes: int

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None,
        attn_type: str,
        kv_sharing_target_layer_name: str | None,
        sinks: torch.Tensor = None,
        adapter: TurboQuantOpsAdapter | None = None,
        telemetry: InferenceTelemetry | None = None,
        plan: TurboQuantPlan | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            num_heads=num_heads,
            head_size=head_size,
            scale=scale,
            num_kv_heads=num_kv_heads,
            alibi_slopes=alibi_slopes,
            sliding_window=sliding_window,
            kv_cache_dtype="auto",
            logits_soft_cap=logits_soft_cap,
            attn_type=attn_type,
            kv_sharing_target_layer_name=kv_sharing_target_layer_name,
            sinks=sinks,
            **kwargs,
        )
        self.plan = runtime_plan(
            getattr(self, "vllm_config", None), plan or (adapter.plan if adapter is not None else None)
        )
        if adapter is not None and adapter.plan != self.plan:
            raise ValueError("TurboQuant backend and adapter plans disagree")
        if logits_soft_cap and self.plan.gqa.precision_window:
            raise ValueError("Precision window does not support logits soft caps")
        self.requested_kv_cache_dtype: str = kv_cache_dtype
        self.model_dtype: torch.dtype = self.kv_cache_dtype
        self.kv_cache_dtype = torch.int8
        self.enable_c8_quant = False

        if head_size % TURBOQUANT_GROUP:
            raise ValueError(f"TurboQuant needs head_size to be a multiple of {TURBOQUANT_GROUP}, got {head_size}")
        if alibi_slopes is not None:
            raise NotImplementedError("TurboQuant has no ALiBi path: the decode kernel takes no slope operand.")
        if sliding_window is not None:
            raise NotImplementedError(
                "TurboQuant has no sliding-window path: the fused decode reads whole pages from the block table."
            )
        if sinks is not None:
            raise NotImplementedError(
                "learnable attention sinks need the kernel's softmax denominator as an out-tensor; "
                "the dequantising golden path does not expose one."
            )
        if self.use_bnsd_kv_cache:
            raise NotImplementedError(
                "the TurboQuant packed cache is token-major ND; VLLM_KV_CACHE_LAYOUT must not be HND or LBHNC."
            )

        if self._uses_e8 != self.plan.ops.uses_e8:
            raise ValueError("TurboQuant implementation disagrees with engine codec")
        self.adapter = adapter if adapter is not None else TurboQuantOpsAdapter(plan=self.plan)
        self._standalone_e8 = self.adapter.standalone_e8
        if self._uses_e8:
            self.kv_cache_dtype = torch.uint8
        self._validate_kernel_geometry()
        self.emulator: TurboQuantEmulator | None = None
        self.scale_cache: torch.Tensor | None = None
        self._use_fia_v2: bool | None = None
        self._warned_scale_carve = False
        self.telemetry = (
            telemetry if telemetry is not None else InferenceTelemetry(enabled=turboquant_profile_enabled())
        )
        staged = ", ".join(sorted(stage.value for stage in self.adapter.config.kernel_stages))
        logger.info_once(
            "TurboQuant backend active: %s KV cache, kernel stages=%s, ops namespace=%s",
            turboquant_mode_name(self.adapter.config.quant_mode),
            staged or "none (all golden)",
            turboquant_e8.E8_OPS_NAMESPACE if self._uses_e8 else self.adapter.config.ops_namespace,
        )

    def _bind_codec_constants(self, layer: AttentionLayer, device: torch.device) -> TurboQuantEmulator:
        emulator = self.adapter.get_or_create_emulator(self.head_size, device)
        if self.emulator is not emulator:
            self.emulator = emulator
            layer._turboquant_pi_signs = emulator.pi_signs
            layer._turboquant_inv_sqrt_len = emulator.inv_sqrt_len
            if not self._uses_e8:
                layer._turboquant_rotation = emulator.rotation
                layer._turboquant_codec_tables = emulator.codec_tables
                layer._turboquant_h16 = emulator.h16
        if getattr(self, "_standalone_e8", False):
            self.adapter.prepare_e8_encoder(device)
        return emulator

    def get_kv_cache_block_views(self, kv_cache: Sequence[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        """Physical page views for the runner's cache copy and zeroing paths."""
        return self.adapter.block_major_cache_views(kv_cache)

    @prefill_range()
    def _finalize_deferred(self, step, key, value, cache, metadata, ring_slot):
        """Publish the compressed prefix and exact suffix on the attention stream."""
        slots = step.slots
        if slots is None:
            raise RuntimeError("Deferred finalization requires a prepared destination map")
        if ring_slot is not None:
            for plane, source in zip(cache[-2:], (key, value)):
                commit_ring(plane[ring_slot], 0, source)
            cache = cache[:-2]
        if not len(slots):
            return
        self._write_prefix(key, value, cache, slots, step, metadata, ring_slot is not None)

    def _forward_deferred(self, layer_name, query, key, value, kv_cache, metadata, output):
        """Attend over contiguous BF16 page views, then finalize each completing layer."""
        if (
            not metadata.causal
            or key is None
            or value is None
            or self.kv_sharing_target_layer_name is not None
            or any(x.dtype != torch.bfloat16 for x in (query, key, value))
        ):
            raise ValueError("Deferred prefill requires causal per-layer BF16 Q/K/V")
        steps = metadata.turboquant_deferred
        precision = getattr(metadata, "precision_requests", None)
        if precision is not None:
            # Preserve batched E8 decode_with_stats and the existing SPW eviction protocol.
            fallback = tuple(r for r in precision if steps[r.table_index] is None)
            if fallback:
                self._forward_precision(query, key, value, kv_cache, metadata, output, fallback, notify=False)
        start = 0
        for index, step in enumerate(steps):
            end = min(metadata.actual_seq_lengths_q[index], metadata.num_actual_tokens)
            rows = slice(start, end)
            start = end
            if step is None:
                if precision is not None:
                    continue
                context = self._mixed_compressed_row(index, rows, key[rows], value[rows], kv_cache, metadata)
            else:
                if step.end != metadata.seq_lens_list[index] or step.end - step.start != rows.stop - rows.start:
                    raise RuntimeError("Deferred prompt does not match scheduler rows")
                buffers = step.consume(layer_name)
                context = (key[rows], value[rows])
                if step.start or not step.final:
                    for plane, incoming in zip(buffers, context):
                        plane[step.start : step.end].copy_(incoming)
                    context = buffers
                else:
                    # Single-chunk prompts need no pool write. Reuse any required
                    # contiguous projection copy for both FIA and the final writer.
                    context = tuple(x.contiguous() for x in context)
            if len(context[0]) == len(query[rows]) and metadata.attn_mask is not None:
                # A fresh prompt has no prefix. Retain the single TND submission.
                result = self._run_dense_attention(
                    query=query[rows],
                    key=context[0].contiguous(),
                    value=context[1].contiguous(),
                    input_layout="TND",
                    actual_seq_lengths=[len(context[0])],
                    actual_seq_lengths_kv=[len(context[0])],
                    atten_mask=metadata.attn_mask,
                    sparse_mode=3,
                )
                output[rows].copy_(result.view_as(query[rows]))
            else:
                self._prefill_rows(query[rows], *context, output[rows], attn_mask=metadata.attn_mask)
            if step is not None and step.final:
                ring_slot = precision[index].slot if precision is not None else None
                self._finalize_deferred(step, *context, kv_cache, metadata, ring_slot)
        output[start:].zero_()
        attention_utils.notify_kv_cache_written()
        return output

    def _forward_precision(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        cache: tuple[torch.Tensor, ...],
        metadata: AscendTurboQuantMetadata,
        output: torch.Tensor,
        requests: tuple[PrecisionRequest, ...],
        *,
        notify: bool = True,
    ) -> torch.Tensor:
        if not requests:
            return output.zero_()
        if not metadata.causal or key is None or value is None or self.kv_sharing_target_layer_name is not None:
            raise ValueError("Precision window requires causal attention with per-layer KV")
        if len(cache) != self._compressed_planes + 2:
            raise ValueError("Missing precision window cache planes")
        compressed, rings = cache[:-2], cache[-2:]
        if rings[0].shape != rings[1].shape or any(r.dtype != query.dtype for r in rings):
            raise ValueError("Precision window requires matching original-precision KV rings")
        emulator = self.emulator
        assert emulator is not None
        size = rings[0].shape[1]
        native = getattr(metadata, "precision_decode_stats", None) is not None
        recent_batch = []
        for request in requests:
            rows, start = request.rows, request.start
            q = query[rows]
            incoming = (key[rows], value[rows])
            ring = (rings[0][request.slot], rings[1][request.slot])
            count = request.destinations.numel()
            if request.prefill:
                source = tuple(chronological(plane, start, new) for plane, new in zip(ring, incoming))
                history = request.history_length
                context = source
                if history:
                    prefix = self._precision_prefix(compressed, request, q.dtype)
                    context = tuple(torch.cat(pair) for pair in zip(prefix, source))
                    del prefix
                self._prefill_rows(
                    q,
                    *context,
                    output[rows],
                    metadata.precision_positions,
                    attn_mask=getattr(metadata, "attn_mask", None),
                )
                del context
            if count:
                if not request.prefill:
                    pivot = start % size
                    source = tuple(plane[pivot : pivot + 1] for plane in ring)
                self._evict(source[0][:count], source[1][:count], compressed, request.destinations)
            for plane, new in zip(ring, incoming):
                commit_ring(plane, start, new)

            if request.prefill:
                continue
            source = tuple(plane[: min(start + 1, size)] for plane in ring)
            if native:
                recent_batch.append(self._hybrid_fia_with_lse(q, *source))
            elif not count:
                self._prefill_rows(q, *source, output[rows], metadata.precision_positions)
            else:
                if self._standalone_e8:
                    raise RuntimeError("Missing native E8 precision decode metadata")
                history = self._hybrid_history_attention(q, compressed, request, metadata, emulator)
                recent = self._hybrid_fia_with_lse(q, *source)
                output[rows].copy_(self._merge_precision(history, recent))
        if native:
            self._precision_decode(query, compressed, metadata, recent_batch, output)
        if notify:
            attention_utils.notify_kv_cache_written()
        output[metadata.num_actual_tokens :].zero_()
        return output

    @staticmethod
    def _merge_precision(history, recent):
        weight = torch.sigmoid(history[1].float() - recent[1].float()).unsqueeze(-1)
        return torch.lerp(recent[0].float(), history[0].float(), weight)

    @prefill_range()
    def _prefill_rows(self, query, key, value, output, positions=None, causal=True, *, attn_mask=None):
        """Only widen continuations. Preserve fresh SPW, mixed decode and ring-only decode."""
        mode = "bsnd128"
        run_fia = self._run_dense_attention
        if len(key) > len(query) > 1:
            requested = self.plan.continuation_mode
            mode, reason = select_continuation(requested, query, attn_mask, causal)
            if mode != requested:
                logger.warning_once("TurboQuant continuation fallback to %s (%s)", mode, reason)
            else:
                logger.info_once("TurboQuant continuation using %s (%s)", mode, reason)
            run_fia = partial(run_fia, allow_api_retry=False)
        run_continuation(
            run_fia, query, key, value, output, mode=mode, attn_mask=attn_mask, positions=positions, causal=causal
        )

    def _forward_hybrid(
        self,
        query: torch.Tensor,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: AscendTurboQuantMetadata,
        output: torch.Tensor,
        chunks: tuple[TurboQuantHybridChunk, ...],
    ) -> torch.Tensor:
        if not chunks:
            return output.zero_()
        if not attn_metadata.causal or key is None or value is None or self.kv_sharing_target_layer_name is not None:
            raise ValueError("TurboQuant hybrid requires causal attention with per-layer K/V inputs")
        if len(kv_cache) != self._compressed_planes + 2:
            raise ValueError("TurboQuant hybrid needs compressed K/V planes and two BF16 ring planes")
        emulator = self.emulator
        assert emulator is not None
        compressed, (hot_key, hot_value) = kv_cache[:-2], kv_cache[-2:]
        block_size = TURBOQUANT_KERNEL_BLOCK_SIZE
        if (
            hot_key.shape != hot_value.shape
            or hot_key.shape[1:] != (block_size, self.num_kv_heads, self.head_size)
            or hot_key.dtype != torch.bfloat16
            or hot_value.dtype != torch.bfloat16
        ):
            raise ValueError("TurboQuant hybrid requires aligned 128-row BF16 K/V ring planes")
        for chunk in chunks:
            if chunk.demotion is not None:
                demotion = chunk.demotion
                source_key, source_value = hot_key[demotion.source_page], hot_value[demotion.source_page]
                self._demote(source_key, source_value, compressed, demotion)
            rows = slice(chunk.query_start, chunk.query_end)
            write_rows = slice(chunk.write_offset, chunk.write_offset + chunk.query_end - chunk.query_start)
            hot_key[chunk.write_page, write_rows].copy_(key[rows])
            hot_value[chunk.write_page, write_rows].copy_(value[rows])

            chunk_query = query[rows]
            window = self._hybrid_window_attention(chunk_query, hot_key, hot_value, chunk)
            history = self._hybrid_history_attention(chunk_query, compressed, chunk, attn_metadata, emulator)
            context, _ = merge_attention(history, window)
            output[rows].copy_(context)

        attention_utils.notify_kv_cache_written()
        output[attn_metadata.num_actual_tokens :].zero_()
        return output

    def _hybrid_window_attention(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, chunk: TurboQuantHybridChunk
    ) -> tuple[torch.Tensor, torch.Tensor]:
        block_size = TURBOQUANT_KERNEL_BLOCK_SIZE
        length = chunk.window_length
        num_blocks = (length + block_size - 1) // block_size
        pages = chunk.bf16_window_block_table[0, :num_blocks]
        key, value = (plane.index_select(0, pages).flatten(0, 1)[:length] for plane in (key, value))
        rows = query.shape[0]
        mask = None
        if rows > 1:
            positions = torch.arange(length, dtype=torch.int32, device=query.device)
            mask = (positions[-rows:, None] < positions[None, :])[None, None]
        return self._hybrid_fia_with_lse(query, key, value, mask)

    def _hybrid_fia_with_lse(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows = query.shape[0]
        dtype = torch.float16 if query.dtype == torch.float16 else torch.bfloat16
        context, lse = self._run_dense_attention(
            query=query.to(dtype).unsqueeze(0).contiguous(),
            key=key.to(dtype).unsqueeze(0).contiguous(),
            value=value.to(dtype).unsqueeze(0).contiguous(),
            input_layout="BSND",
            actual_seq_lengths=[rows],
            actual_seq_lengths_kv=[key.shape[0]],
            atten_mask=mask,
            sparse_mode=0,
            return_lse=True,
        )
        return context.squeeze(0), lse.view(self.num_heads, rows).transpose(0, 1)

    def _hybrid_history_attention(
        self,
        query: torch.Tensor,
        compressed: tuple[torch.Tensor, ...],
        chunk: TurboQuantHybridChunk | PrecisionRequest,
        attn_metadata: AscendTurboQuantMetadata,
        emulator: TurboQuantEmulator,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        history_length = chunk.history_length
        if history_length == 0:
            return empty_attention(query)

        return self._history_attention(query, compressed, chunk, attn_metadata, emulator)

    def _attend_history(self, query, chunk, rotated, key, value):
        if isinstance(chunk, PrecisionRequest):
            rotated = rotated.to(query.dtype)
        length = chunk.history_length
        return self._hybrid_fia_with_lse(rotated, key[:length], value[:length])

    def _projected_prefill_row(self, query, context, output, rows, metadata, plan, index):
        """Apply the request's sink mask or continue over its reconstructed prefix and live K/V."""
        if plan is not None:
            self._run_swa_sink_dense_prefill(query, *context, output, plan, plan.requests[index])
        else:
            self._prefill_rows(
                query[rows],
                *context,
                output[rows],
                causal=metadata.causal,
                attn_mask=getattr(metadata, "attn_mask", None),
            )

    def _run_swa_sink_dense_prefill(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        plan: SwaSinkPrefillPlan,
        request: SwaSinkPrefillRequest,
    ) -> None:
        for rows, mask in prefill_tiles(plan, request):
            tile_query = query[rows]
            context = self._run_dense_attention(
                query=tile_query.to(key.dtype),
                key=key,
                value=value,
                input_layout="TND",
                actual_seq_lengths=[rows.stop - rows.start],
                actual_seq_lengths_kv=[request.context_length],
                atten_mask=mask,
                sparse_mode=0,
            )
            output[rows].copy_(context.view(-1, self.num_heads, self.head_size))

    @trace_turboquant_phase
    @prefill_range()
    @record_prefill_fia
    def _run_dense_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        input_layout: str,
        actual_seq_lengths: Any,
        actual_seq_lengths_kv: Any,
        atten_mask: torch.Tensor | None,
        sparse_mode: int,
        *,
        return_lse: bool = False,
        allow_api_retry: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self._use_fia_v2 is None:
            requested = self.plan.fia_version
            if requested == "v2":
                self._use_fia_v2 = True
            elif requested == "v1":
                self._use_fia_v2 = False
            else:
                self._use_fia_v2 = not hasattr(torch_npu, "npu_fused_infer_attention_score")

        if not self._use_fia_v2:
            try:
                lse_flag = {"softmax_lse_flag": True} if return_lse else {}
                result = torch_npu.npu_fused_infer_attention_score(
                    query=query,
                    key=key,
                    value=value,
                    atten_mask=atten_mask,
                    input_layout=input_layout,
                    actual_seq_lengths=actual_seq_lengths,
                    actual_seq_lengths_kv=actual_seq_lengths_kv,
                    num_key_value_heads=self.num_kv_heads,
                    num_heads=self.num_heads,
                    scale=self.scale,
                    sparse_mode=sparse_mode,
                    **lse_flag,
                )
                return result if return_lse else result[0]
            except RuntimeError as refusal:
                if not allow_api_retry:
                    raise
                logger.warning(
                    "npu_fused_infer_attention_score was refused (%s); retrying on _v2 for the rest of this run.",
                    refusal,
                )
                self._use_fia_v2 = True

        lse_flag = {"return_softmax_lse": True} if return_lse else {}
        result = torch_npu.npu_fused_infer_attention_score_v2(
            query,
            key,
            value,
            atten_mask=atten_mask,
            input_layout=input_layout,
            actual_seq_qlen=actual_seq_lengths,
            actual_seq_kvlen=actual_seq_lengths_kv,
            num_query_heads=self.num_heads,
            num_key_value_heads=self.num_kv_heads,
            softmax_scale=self.scale,
            sparse_mode=sparse_mode,
            **lse_flag,
        )
        return result if return_lse else result[0]

    @staticmethod
    def _decode_context_lens(attn_metadata: AscendMetadata, batch_size: int) -> torch.Tensor:
        context_lens = getattr(attn_metadata, "turboquant_context_lens", None)
        if context_lens is None:
            context_lens = attn_metadata.seq_lens_gpu
        if context_lens is None:
            raise RuntimeError(
                "the TurboQuant decode has no device-side context lengths. "
                "AscendTurboQuantMetadataBuilder publishes turboquant_context_lens; "
                "a metadata object without it and without seq_lens_gpu cannot be decoded "
                "without a host-to-device copy inside the launch."
            )
        return context_lens[:batch_size]

    @prefill_range()
    def _forward_prefill_no_cache(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AscendMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens = attn_metadata.actual_seq_lengths_q[-1]
        attn_output = self._run_dense_attention(
            query=query[:num_tokens],
            key=key[:num_tokens].contiguous(),
            value=value[:num_tokens].contiguous(),
            input_layout="TND",
            actual_seq_lengths=attn_metadata.actual_seq_lengths_q,
            actual_seq_lengths_kv=attn_metadata.actual_seq_lengths_q,
            atten_mask=attn_metadata.attn_mask,
            sparse_mode=3 if attn_metadata.causal else 0,
        )
        output[:num_tokens] = attn_output.view(num_tokens, self.num_heads, self.head_size)
        return output

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: AscendMetadata,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        chunks = getattr(attn_metadata, "turboquant_hybrid_chunks", None)
        requests = getattr(attn_metadata, "precision_requests", None)
        plan = getattr(self, "plan", None)
        if attn_metadata is not None and plan is not None and plan.gqa.enabled:
            layer_plan = getattr(attn_metadata, "turboquant_plan", None)
            if layer_plan is not None and (
                (layer_plan is not plan and (layer_plan.ops != plan.ops or layer_plan.gqa != plan.gqa))
                or attn_metadata.turboquant_native_e8 != self._standalone_e8
            ):
                raise ValueError("TurboQuant metadata disagrees with backend execution plan")
            plan.validate_dispatch(precision=requests is not None, sink_tail=chunks is not None)
        if getattr(attn_metadata, "turboquant_deferred", None) is not None:
            if output is None or output_scale is not None or output_block_scale is not None:
                raise ValueError("Deferred prefill requires an unquantized output buffer")
            if ops._stream_is_capturing() or attn_metadata.attn_state == AscendAttentionState.DecodeOnly:
                raise RuntimeError("Deferred prompts require eager prefill attention")
            self._bind_codec_constants(layer, query.device)
            return self._forward_deferred(layer.layer_name, query, key, value, kv_cache, attn_metadata, output)
        if chunks is not None or requests is not None:
            assert output is not None
            if output_scale is not None or output_block_scale is not None:
                raise NotImplementedError("TurboQuant hybrid does not support fused output quantization")
            if ops._stream_is_capturing():
                raise RuntimeError("TurboQuant hybrid launch planning requires eager attention")
            self._bind_codec_constants(layer, query.device)
            if requests is not None:
                return self._forward_precision(query, key, value, kv_cache, attn_metadata, output, requests)
            return self._forward_hybrid(query, key, value, kv_cache, attn_metadata, output, chunks)
        return self._forward_compressed(
            layer, query, key, value, kv_cache, attn_metadata, output, output_scale, output_block_scale
        )

    def _precision_decode(self, query, compressed, metadata, recent_batch, output):
        raise RuntimeError("Only native E8 supports batched precision decode")

    @abstractmethod
    def _validate_kernel_geometry(self) -> None: ...

    @abstractmethod
    def _forward_compressed(
        self, layer, query, key, value, kv_cache, attn_metadata, output, output_scale, output_block_scale
    ): ...

    @abstractmethod
    def _write_prefix(self, key, value, cache, slots, step, metadata, has_ring): ...

    @abstractmethod
    def _evict(self, key, value, cache, slots): ...

    @abstractmethod
    def _demote(self, key, value, cache, demotion): ...

    @abstractmethod
    def _precision_prefix(self, cache, request, dtype): ...

    @abstractmethod
    def _mixed_compressed_row(self, index, rows, key, value, cache, metadata): ...

    @abstractmethod
    def _history_attention(self, query, compressed, chunk, attn_metadata, emulator): ...
