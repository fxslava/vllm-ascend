"""Compact packet ingestion, reconstruction, reader and batched E8 decode."""

from __future__ import annotations

import torch
from torch.nn import functional as F
from vllm.v1.attention.backend import AttentionLayer

from vllm_ascend.attention import utils as attention_utils
from vllm_ascend.attention.attention_v1 import (
    AscendAttentionState,
    AscendMetadata,
)
from vllm_ascend.attention.turboquant import ops
from vllm_ascend.attention.turboquant.backend import AscendTurboQuantBackendImpl
from vllm_ascend.attention.turboquant.metadata import AscendTurboQuantMetadata
from vllm_ascend.attention.turboquant.precision import E8_EVICTION_BATCH_ROWS
from vllm_ascend.quantization.methods.kv_cache.turboquant import e8 as turboquant_e8
from vllm_ascend.quantization.methods.kv_cache.turboquant.gqa import TURBOQUANT_KERNEL_DTYPE
from vllm_ascend.quantization.methods.kv_cache.turboquant.layout import (
    E8_HEAD_SIZE,
    E8_PACKET_BYTES,
    E8_PACKET_ROWS,
    e8_cache_shape,
)


class E8AttentionImpl(AscendTurboQuantBackendImpl):
    _uses_e8 = True
    _compressed_planes = 2

    def _validate_kernel_geometry(self) -> None:
        if self.head_size != E8_HEAD_SIZE or self.model_dtype != TURBOQUANT_KERNEL_DTYPE:
            raise ValueError(f"TurboQuant E8 requires D={E8_HEAD_SIZE} and a BF16 model")

    def _write_prefix(self, key, value, cache, slots, step, metadata, has_ring):
        self._evict(
            key,
            value,
            cache,
            slots,
            workspace=getattr(metadata, "turboquant_prefill_workspace", None),
            trusted=key.device.type != "cpu",
        )

    def _evict(self, key, value, cache, slots, *, workspace=None, trusted=True):
        # Bound codebook search scratch, including when a whole prompt completes at once.
        for start in range(0, len(slots), E8_EVICTION_BATCH_ROWS):
            rows = slice(start, min(start + E8_EVICTION_BATCH_ROWS, len(slots)))
            self.adapter.write_e8_slots(
                key[rows],
                value[rows],
                *cache,
                slots[rows],
                self.emulator,
                workspace=workspace,
                trusted_evictions=trusted,
            )

    def _demote(self, key, value, cache, demotion):
        self.adapter.write_e8_block(key, value, *cache, demotion.destination_page, self.emulator)

    def _precision_prefix(self, cache, request, dtype):
        return self._e8_prefix(cache, request.e8_request, request.history_length, dtype)

    def _mixed_compressed_row(self, index, rows, key, value, cache, metadata):
        """Keep non-admitted rows on their original compressed representation."""
        prefix = metadata.seq_lens_list[index] - len(key)
        workspace = getattr(metadata, "turboquant_prefill_workspace", None)
        if prefix:
            request = metadata.turboquant_e8_batch.requests[index]
            old = self._e8_prefix(cache, request, prefix, key.dtype, workspace)
        self.adapter.write_e8_slots(
            key,
            value,
            *cache,
            metadata.fallback_e8_slots[index],
            self.emulator,
            workspace=workspace,
            trusted_evictions=key.device.type != "cpu",
        )
        if not prefix:
            return key, value
        return tuple(torch.cat(pair) for pair in zip(old, (key, value)))

    def _precision_decode(self, query, compressed, metadata, recent_batch, output):
        """One serving launch for all decode rows after their evictions are visible."""
        plan = metadata.turboquant_decode_plan
        rows = metadata.precision_decode_rows
        stats = metadata.precision_decode_stats
        emulator = self.emulator
        rotated = emulator.rotate(query[rows]) * emulator.inv_sqrt_len
        context = (
            output[rows]
            if isinstance(rows, slice) and output.is_contiguous()
            else torch.empty(rotated.shape, dtype=torch.bfloat16, device=query.device)
        )
        turboquant_e8.decode_with_stats(
            rotated,
            *compressed,
            metadata.tq_history_block_table,
            metadata.turboquant_context_lens,
            metadata.turboquant_workspace,
            context,
            stats,
            compressed[0].shape[1] * E8_PACKET_ROWS,
            plan.num_splits,
            plan.aic_capacity,
            self.scale,
        )
        history_lse = stats[..., 0] + stats[..., 1].log()
        recent, recent_lse = (
            recent_batch[0] if len(recent_batch) == 1 else (torch.cat(values) for values in zip(*recent_batch))
        )
        result = self._merge_precision((emulator.inverse_rotate(context), history_lse), (recent, recent_lse))
        output[rows] = result.to(output.dtype)

    def _e8_prefix(self, cache, request, length, dtype, workspace=None):
        tiles = -(-length // E8_PACKET_ROWS)
        prefix = turboquant_e8.E8RequestPlan(0, 1, length, request.packet_ids[:tiles], None)
        return tuple(
            self.emulator.inverse_rotate(
                self.adapter.read_e8_packets(plane, prefix, workspace=workspace, plane=i)[:length]
            ).to(dtype)
            for i, plane in enumerate(cache)
        )

    def _history_attention(self, query, compressed, chunk, attn_metadata, emulator):
        request = chunk.e8_request
        if request is None:
            raise RuntimeError("TurboQuant hybrid E8 history has no packet metadata")
        rotated = emulator.rotate(query) * emulator.inv_sqrt_len
        buffers = getattr(attn_metadata, "turboquant_hybrid_e8_reader_buffers", None)
        if request.reader_offsets is not None and buffers is not None:
            context = torch.empty_like(query)
            lse = torch.empty_like(query[..., 0], dtype=torch.float32)
            for row in range(query.shape[0]):
                self._e8_fused_attention(
                    rotated[row : row + 1], compressed, request, buffers, context[row : row + 1], lse[row : row + 1]
                )
        else:
            key, value = (self.adapter.read_e8_packets(plane, request) for plane in compressed)
            context, lse = self._attend_history(query, chunk, rotated, key, value)
        return emulator.inverse_rotate(context), lse

    def _forward_e8(
        self,
        query: torch.Tensor,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: AscendTurboQuantMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        plan = attn_metadata.turboquant_e8_batch
        if plan is None:
            raise RuntimeError("TurboQuant E8 needs batch metadata prepared before attention")
        if not plan.requests:
            return output.zero_()
        expected = e8_cache_shape(plan.num_blocks, plan.block_size, self.num_kv_heads, self.head_size)
        if len(kv_cache) != 2 or any(
            plane.shape != expected or plane.dtype != torch.uint8 or plane.device != query.device for plane in kv_cache
        ):
            raise ValueError("TurboQuant E8 needs two UINT8 packet planes with the prepared layout")
        if (key is None) != (value is None):
            raise ValueError("TurboQuant E8 needs both K/V inputs or both prepacked cache planes")
        live_queries = plan.requests[-1].query_end
        if query.shape[0] < live_queries or output.shape[0] < live_queries:
            raise ValueError("TurboQuant E8 query and output must cover the prepared batch")
        emulator = self.emulator
        assert emulator is not None
        workspace = getattr(attn_metadata, "turboquant_prefill_workspace", None)
        ingest = key is not None and self.kv_sharing_target_layer_name is None
        state = getattr(attn_metadata, "attn_state", None)
        direct = ingest and state != AscendAttentionState.DecodeOnly
        swa_plan = getattr(attn_metadata, "swa_sink_prefill", None)
        if direct:
            self._e8_projected_prefill(query, key, value, kv_cache, attn_metadata, output, plan, swa_plan, workspace)
            output[live_queries:].zero_()
        if ingest:
            num_tokens = attn_metadata.num_actual_tokens
            self.adapter.write_e8_slots(
                key[:num_tokens],
                value[:num_tokens],
                *kv_cache,
                attn_metadata.slot_mapping[:num_tokens],
                emulator,
                workspace=workspace,
                trusted_evictions=key.device.type != "cpu",
            )
            attention_utils.notify_kv_cache_written()
        if direct:
            return output
        rotated_query = emulator.rotate(query[:live_queries]) * emulator.inv_sqrt_len
        for index, request in enumerate(plan.requests):
            rows = slice(request.query_start, request.query_end)
            request_query = rotated_query[rows]
            if swa_plan is not None and swa_plan.requests[index].apply_window:
                if workspace is None:
                    dense_key, dense_value = (self.adapter.read_e8_packets(plane, request) for plane in kv_cache)
                else:
                    dense_key, dense_value = (
                        self.adapter.read_e8_packets(cache, request, workspace=workspace, plane=plane)
                        for plane, cache in enumerate(kv_cache)
                    )
                self._run_swa_sink_dense_prefill(
                    rotated_query, dense_key, dense_value, output, swa_plan, swa_plan.requests[index]
                )
            elif request.reader_offsets is not None and plan.reader_buffers is not None:
                self._e8_fused_attention(request_query, kv_cache, request, plan.reader_buffers, output[rows])
            else:
                output[rows].copy_(self._e8_dense_attention(request_query, kv_cache, request, attn_metadata.causal))
        output[:live_queries].copy_(emulator.inverse_rotate(output[:live_queries]))
        output[live_queries:].zero_()
        if swa_plan is not None:
            swa_plan.log_execution(block_size=plan.block_size)
        return output

    def _e8_projected_prefill(self, query, key, value, cache, metadata, output, plan, swa_plan, workspace):
        if swa_plan is None and getattr(metadata, "attn_state", None) == AscendAttentionState.PrefillNoCache:
            self._forward_prefill_no_cache(query, key, value, metadata, output)
            return
        for index, request in enumerate(plan.requests):
            rows = slice(request.query_start, request.query_end)
            length = request.context_length - (rows.stop - rows.start)
            context = key[rows], value[rows]
            if length:
                prefix = self._e8_prefix(cache, request, length, query.dtype, workspace)
                context = tuple(torch.cat(pair) for pair in zip(prefix, context))
            window = swa_plan if swa_plan is not None and swa_plan.requests[index].apply_window else None
            self._projected_prefill_row(query, context, output, rows, metadata, window, index)
        if swa_plan is not None:
            swa_plan.log_execution(block_size=plan.block_size)

    def _e8_fused_attention(
        self,
        query: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        request: turboquant_e8.E8RequestPlan,
        buffers: turboquant_e8.E8ReaderBuffers,
        output: torch.Tensor,
        lse: torch.Tensor | None = None,
    ) -> None:
        key, value = (plane.view(-1, E8_PACKET_BYTES) for plane in kv_cache)
        tiles, heads = request.packet_ids.shape
        last_rows = request.context_length - (tiles - 1) * E8_PACKET_ROWS
        group_size = self.num_heads // heads
        group_step = turboquant_e8.E8_READER_HEADS
        for head in range(heads):
            for group_start in range(0, group_size, group_step):
                count = min(group_step, group_size - group_start)
                start = head * group_size + group_start
                buffers.query[count:].zero_()
                buffers.query[:count].copy_(query[0, start : start + count])
                turboquant_e8.reader(
                    buffers.query,
                    key,
                    value,
                    request.reader_offsets[head],
                    buffers.output,
                    buffers.key_witness[:tiles],
                    buffers.value_witness[:tiles],
                    buffers.score_witness[:tiles],
                    tiles,
                    last_rows,
                    self.scale,
                )
                output[0, start : start + count].copy_(buffers.output[:count])
                if lse is not None:
                    scores = buffers.score_witness[:tiles, :count].transpose(0, 1).reshape(count, -1)
                    scores = scores[:, : request.context_length] * self.scale
                    lse[0, start : start + count].copy_(scores.logsumexp(dim=-1))

    def _forward_e8_decode(
        self,
        query: torch.Tensor,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: AscendTurboQuantMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        """Use persistent padded metadata for the packet-native decode launch."""
        plan = attn_metadata.turboquant_decode_plan
        slots = attn_metadata.turboquant_slot_mapping
        scratch = attn_metadata.turboquant_workspace
        if plan is None or plan.aic_capacity <= 0 or slots is None or scratch is None:
            raise RuntimeError("Standalone E8 decode requires builder-prepared capacity, slots and scratch")
        tokens = plan.num_tokens
        if tokens == 0:
            return output.zero_()
        if query.shape[0] < tokens or output.shape[0] < tokens:
            raise ValueError("Standalone E8 query and output must cover the padded decode extent")
        emulator = self.emulator
        if emulator is None:
            raise RuntimeError("Standalone E8 codec constants must be warmed before decode")
        if (key is None) != (value is None):
            raise ValueError("Standalone E8 needs both K/V inputs or both prepacked cache planes")
        if key is not None and self.kv_sharing_target_layer_name is None:
            writes = slots.numel()
            if writes:
                self.adapter.write_e8_slots(
                    key[:writes],
                    value[:writes],
                    *kv_cache,
                    slots,
                    emulator,
                    plan.aic_capacity,
                    trusted_evictions=True,
                )
            attention_utils.notify_kv_cache_written()
        rotated_query = emulator.rotate(query[:tokens]) * emulator.inv_sqrt_len
        turboquant_e8.decode(
            rotated_query,
            *kv_cache,
            attn_metadata.block_tables[:tokens],
            self._decode_context_lens(attn_metadata, tokens),
            scratch,
            output[:tokens],
            kv_cache[0].shape[1] * E8_PACKET_ROWS,
            plan.num_splits,
            plan.aic_capacity,
            self.scale,
        )
        output[:tokens].copy_(emulator.inverse_rotate(output[:tokens]))
        return output

    def _e8_dense_attention(
        self,
        query: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        request: turboquant_e8.E8RequestPlan,
        causal: bool,
    ) -> torch.Tensor:
        key, value = (self.adapter.read_e8_packets(plane, request) for plane in kv_cache)
        queries = query.shape[0]
        keys = request.context_length
        causal_mask = None
        if causal and queries > 1:
            key_positions = torch.arange(keys, dtype=torch.int32, device=query.device)
            query_positions = torch.arange(keys - queries, keys, dtype=torch.int32, device=query.device)
            causal_mask = key_positions[None, :] <= query_positions[:, None]
        if query.device.type == "cpu":
            result = F.scaled_dot_product_attention(
                query.transpose(0, 1),
                key.transpose(0, 1).float(),
                value.transpose(0, 1).float(),
                attn_mask=causal_mask,
                enable_gqa=True,
                scale=self.scale,
            ).transpose(0, 1)
        else:
            result = self._run_dense_attention(
                query.to(torch.bfloat16).unsqueeze(0),
                key.unsqueeze(0),
                value.unsqueeze(0),
                input_layout="BSND",
                actual_seq_lengths=[queries],
                actual_seq_lengths_kv=[keys],
                atten_mask=None if causal_mask is None else (~causal_mask)[None, None],
                sparse_mode=0,
            ).squeeze(0)
        return result

    def _forward_compressed(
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
        assert output is not None
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("TurboQuant E8 does not support fused output quantization")
        if attn_metadata is None:
            return output.zero_()
        standalone_decode = (
            getattr(self, "_standalone_e8", False) and attn_metadata.attn_state == AscendAttentionState.DecodeOnly
        )
        if ops._stream_is_capturing() and (
            not standalone_decode
            or not self.adapter.native_e8_scatter
            or self.emulator is None
            or self.adapter._e8_encoder_codebook is None
        ):
            raise RuntimeError("TurboQuant E8 capture requires warmed standalone scatter and decode")
        self._bind_codec_constants(layer, query.device)
        if standalone_decode:
            return self._forward_e8_decode(query, key, value, kv_cache, attn_metadata, output)
        return self._forward_e8(query, key, value, kv_cache, attn_metadata, output)
