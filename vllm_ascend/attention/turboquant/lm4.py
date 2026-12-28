"""LM4 strip ingestion, NZ reconstruction and fused decode."""

from __future__ import annotations

from functools import partial

import torch
from vllm.logger import logger
from vllm.v1.attention.backend import AttentionLayer, AttentionType

from vllm_ascend.attention import utils as attention_utils
from vllm_ascend.attention.attention_v1 import (
    AscendAttentionBackendImpl,
    AscendAttentionState,
    AscendMetadata,
)
from vllm_ascend.attention.turboquant import ops
from vllm_ascend.attention.turboquant.backend import AscendTurboQuantBackendImpl
from vllm_ascend.attention.turboquant.metadata import TurboQuantQueryLayout
from vllm_ascend.attention.turboquant_telemetry import prefill_range
from vllm_ascend.quantization.methods.kv_cache.turboquant import reference_cache as turboquant_reference_cache
from vllm_ascend.quantization.methods.kv_cache.turboquant.gqa import (
    TURBOQUANT_DECODE_MAX_KV_HEADS,
    TURBOQUANT_KERNEL_BLOCK_SIZE,
    TURBOQUANT_KERNEL_DTYPE,
    TURBOQUANT_KERNEL_HEAD_SIZE,
    TURBOQUANT_KERNEL_KV_HEADS,
    TURBOQUANT_NZ_FP32_PER_BLOCK,
    TURBOQUANT_OP_FUSED_DECODE,
    TURBOQUANT_OP_GATHER_PAGES,
    TURBOQUANT_OP_RESHAPE_AND_CACHE,
    TURBOQUANT_OP_RESHAPE_SCATTER,
    TURBOQUANT_OP_ROTATE,
    TURBOQUANT_OP_UNPACK_DEQUANT,
    TURBOQUANT_STAGES_ENV,
    TurboQuantIngestionPhase,
    TurboQuantKernelStage,
    TurboQuantValueLayout,
    turboquant_decode_query_rot_floats,
    turboquant_decode_workspace_floats,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant.ingestion import TurboQuantStripPlan
from vllm_ascend.quantization.methods.kv_cache.turboquant.layout import (
    TURBOQUANT_PLANES,
    turboquant_scale_cache_shape,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant.workspace import PREFILL_STAGING_MAX_ROWS


def _ingestion_label(backend, attn_metadata, num_actual_tokens, phase):
    config = backend.adapter.config
    stages = ",".join(sorted(stage.value for stage in config.kernel_stages)) or "none"
    lengths = getattr(attn_metadata, "seq_lens_list", None)
    requests = len(lengths) if lengths is not None else 0
    return (
        f"ingestion kernel_stages={stages} quant_mode={int(config.quant_mode)} phase={phase.name} "
        f"num_actual_tokens={num_actual_tokens} num_requests={requests} "
        f"trusted_prefill_slots={getattr(attn_metadata, 'turboquant_trusted_prefill_slots', False)}"
    )


def _history_label(backend, attn_metadata, batch_size, dtype, *, row=0, prefix=None):
    rows = prefix if prefix is not None else max(attn_metadata.seq_lens_list[:batch_size])
    workspace = getattr(attn_metadata, "turboquant_prefill_workspace", None)
    capacity = workspace.dense.shape[1] if workspace is not None else 0
    overflow = workspace is not None and rows > capacity
    return f"_gather_dense_kv rows={rows} workspace_rows={capacity} overflow={overflow}"


class LM4AttentionImpl(AscendTurboQuantBackendImpl):
    _uses_e8 = False
    _compressed_planes = 3

    def _validate_kernel_geometry(self) -> None:
        config = self.adapter.config
        writers = (
            TurboQuantKernelStage.RESHAPE_AND_CACHE,
            TurboQuantKernelStage.SCATTER,
        )
        enabled_writers = [stage for stage in writers if config.enables(stage)]
        decode_enabled = config.enables(TurboQuantKernelStage.DECODE)
        if not enabled_writers and not decode_enabled:
            return

        enabled_stages = list(enabled_writers)
        if decode_enabled:
            enabled_stages.append(TurboQuantKernelStage.DECODE)
        stage_names = ", ".join(sorted(stage.value for stage in enabled_stages))

        if self.head_size != TURBOQUANT_KERNEL_HEAD_SIZE:
            raise ValueError(
                f"TurboQuant kernel stages {stage_names} are switched on, but all three kernels are "
                f"specialised to head_size {TURBOQUANT_KERNEL_HEAD_SIZE} and this model's is "
                f"{self.head_size}. The golden model has no such constraint: unset "
                f"{TURBOQUANT_STAGES_ENV} to run this shape."
            )

        if enabled_writers and self.num_kv_heads != TURBOQUANT_KERNEL_KV_HEADS:
            raise ValueError(
                f"TurboQuant ingestion stages {stage_names} are switched on, but both cache writers are "
                f"specialised to exactly {TURBOQUANT_KERNEL_KV_HEADS} KV heads and this model has "
                f"{self.num_kv_heads}. The kernel does not check this: outside it the writer reads "
                f"one head's rows and writes another head's page."
            )

        if decode_enabled and not 0 < self.num_kv_heads <= TURBOQUANT_DECODE_MAX_KV_HEADS:
            raise ValueError(
                f"the TurboQuant fused decode refuses num_kv_heads outside 1.."
                f"{TURBOQUANT_DECODE_MAX_KV_HEADS} (valid_launch), and this model has "
                f"{self.num_kv_heads}. This is the constraint a GQA model is most likely to hit; "
                f"unset {TURBOQUANT_STAGES_ENV} or drop the 'decode' stage to run golden."
            )
        if decode_enabled and self.num_heads % max(self.num_kv_heads, 1):
            raise ValueError(
                f"the TurboQuant fused decode needs num_heads ({self.num_heads}) to be a multiple "
                f"of num_kv_heads ({self.num_kv_heads})."
            )

        if self.model_dtype != TURBOQUANT_KERNEL_DTYPE:
            raise ValueError(
                f"TurboQuant kernel stages {stage_names} are switched on, but every kernel is "
                f"{TURBOQUANT_KERNEL_DTYPE} only and this model runs in {self.model_dtype}. The "
                f"fused decode's dispatch returns WITHOUT LAUNCHING for any other element type, "
                f"which would leave the attention output unwritten and report success, so this is "
                f"refused rather than attempted."
            )

        if decode_enabled and TURBOQUANT_PLANES * self.num_kv_heads % TURBOQUANT_NZ_FP32_PER_BLOCK:
            raise ValueError("TurboQuant fused decode requires aligned NZ scale slots. Use four KV heads per rank.")

        if (
            decode_enabled
            and self.adapter.has_kernel(TURBOQUANT_OP_FUSED_DECODE)
            and self.adapter.value_layout() is not TurboQuantValueLayout.NZ_TILED
        ):
            raise RuntimeError("TurboQuant fused decode requires a registered NZ writer for the packed cache")

    def _ensure_scale_cache(self, kv_cache: tuple[torch.Tensor, ...] | list[torch.Tensor]) -> torch.Tensor:
        if self.scale_cache is not None:
            return self.scale_cache
        if len(kv_cache) >= 3 and isinstance(kv_cache[2], torch.Tensor):
            scale_cache = kv_cache[2]
            expected = turboquant_scale_cache_shape(
                self.key_cache.shape[0], self.key_cache.shape[1], self.key_cache.shape[2]
            )
            if tuple(scale_cache.shape) != expected:
                raise ValueError(
                    f"the allocator's scale plane has shape {tuple(scale_cache.shape)}, expected {expected}"
                )
            if scale_cache.dtype is not torch.float32:
                raise ValueError(f"the scale plane must be fp32, got {scale_cache.dtype}")
            self.scale_cache = scale_cache
            return scale_cache

        num_blocks, block_size, num_kv_heads = self.key_cache.shape[:3]
        if not self._warned_scale_carve:
            self._warned_scale_carve = True
            logger.warning(
                "TurboQuant backend is allocating its own fp32 scale plane %s (%.1f MiB per layer): the "
                "KV cache spec carved only two planes. The production path carves three.",
                turboquant_scale_cache_shape(num_blocks, block_size, num_kv_heads),
                TURBOQUANT_PLANES * num_blocks * num_kv_heads * block_size * 4 / 2**20,
            )
        self.scale_cache = torch.zeros(
            turboquant_scale_cache_shape(num_blocks, block_size, num_kv_heads),
            dtype=torch.float32,
            device=self.key_cache.device,
        )
        return self.scale_cache

    def _write_prefix(self, key, value, cache, slots, step, metadata, has_ring):
        if not has_ring and self.adapter.has_kernel(TURBOQUANT_OP_RESHAPE_AND_CACHE):
            self.adapter.reshape_and_cache_prefill(
                key.contiguous(),
                value.contiguous(),
                *cache,
                slots,
                self.emulator,
                plan=step.strip_plan,
                validate_slots=False,
            )
            return
        for start in range(0, len(slots), PREFILL_STAGING_MAX_ROWS):
            rows = slice(start, min(start + PREFILL_STAGING_MAX_ROWS, len(slots)))
            if has_ring:
                self._evict(key[rows], value[rows], cache, slots[rows])
            else:
                self.adapter.reshape_and_cache_prefill(
                    key[rows], value[rows], *cache, slots[rows], self.emulator, validate_slots=False
                )

    def _evict(self, key, value, cache, slots):
        self.adapter.reshape_scatter_decode(
            key.contiguous(), value.contiguous(), *cache, slots, self.emulator, validate_slots=False
        )

    def _demote(self, key, value, cache, demotion):
        self.adapter.reshape_scatter_decode(key, value, *cache, demotion.slots, self.emulator, validate_slots=False)

    def _precision_prefix(self, cache, request, dtype):
        history = request.history_length
        pages = -(-history // TURBOQUANT_KERNEL_BLOCK_SIZE)
        packed = self.adapter.gather(*cache, request.tq_history_block_table[:, :pages], validate=False)
        return tuple(
            self.adapter.dequantize_cache(data[:, :history], scales[:, :history], self.emulator, dtype)[0]
            for data, scales in (packed[:2], packed[2:])
        )

    def _mixed_compressed_row(self, index, rows, key, value, cache, metadata):
        """Keep non-admitted rows on their original compressed representation."""
        prefix = metadata.seq_lens_list[index] - len(key)
        self.key_cache, self.value_cache, self.scale_cache = cache
        slots = getattr(metadata, "turboquant_ingestion_slot_mapping", None)
        if slots is None:
            slots = metadata.slot_mapping
        inputs = (key.contiguous(), value.contiguous(), *cache, slots[rows].to(torch.int32), self.emulator)
        if self._ingestion_phase(metadata, metadata.num_actual_tokens) is TurboQuantIngestionPhase.DECODE:
            self.adapter.reshape_scatter_decode(*inputs, validate_slots=False)
        else:
            plans = getattr(metadata, "fallback_strip_plans", None)
            self.adapter.reshape_and_cache_prefill(
                *inputs, plan=plans.get(index) if plans else None, validate_slots=False
            )
        if not prefix:
            return key, value
        old = tuple(x[0] for x in self._gather_dense_kv(metadata, 1, key.dtype, row=index, prefix=prefix))
        return tuple(torch.cat(pair) for pair in zip(old, (key, value)))

    def _history_attention(self, query, compressed, chunk, attn_metadata, emulator):
        history_length = chunk.history_length
        pages = -(-history_length // TURBOQUANT_KERNEL_BLOCK_SIZE)
        block_table = chunk.tq_history_block_table[:, :pages]
        fused = self.adapter.fused_decode_with_lse(
            query, *compressed, block_table, history_length, emulator, self.num_kv_heads, self.scale
        )
        if fused is not None:
            return fused
        key, key_scales, value, value_scales = self.adapter.gather(*compressed, block_table, validate=False)
        rotated = self.adapter.rotate(query, emulator) * emulator.inv_sqrt_len
        dense_key = self.adapter.unpack_and_dequantize(key[0], key_scales[0], emulator)
        dense_value = self.adapter.unpack_and_dequantize(value[0], value_scales[0], emulator)
        context, lse = self._attend_history(query, chunk, rotated, dense_key, dense_value)
        return self.adapter.inverse_rotate(context, emulator), lse

    def _forward_turboquant_swa_sink_prefill(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AscendMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        plan = attn_metadata.swa_sink_prefill
        no_cache = attn_metadata.attn_state == AscendAttentionState.PrefillNoCache
        if not no_cache:
            key, value = self._gather_dense_kv(attn_metadata, len(plan.requests), query.dtype)
        for index, request in enumerate(plan.requests):
            rows = slice(request.query_start, request.query_end)
            request_key = key[rows] if no_cache else key[index, : request.context_length]
            request_value = value[rows] if no_cache else value[index, : request.context_length]
            self._run_swa_sink_dense_prefill(query, request_key, request_value, output, plan, request)
        output[attn_metadata.num_actual_tokens :].zero_()
        key_cache = getattr(self, "key_cache", None)
        plan.log_execution(block_size=key_cache.shape[1] if key_cache is not None else None)
        return output

    @prefill_range()
    def reshape_and_cache(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: AscendMetadata,
        output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.attn_type == AttentionType.ENCODER_ONLY:
            return query, key, value, output
        if kv_cache is None or len(kv_cache) < 2:
            return query, key, value, output

        if self.key_cache is None:
            self.key_cache, self.value_cache = kv_cache[0], kv_cache[1]
        if self.kv_sharing_target_layer_name is not None:
            if self.is_kv_producer and attn_metadata.reshape_cache_event is not None:
                attn_metadata.reshape_cache_event.record()
            return query, key, value, output

        prepared_slots = getattr(attn_metadata, "turboquant_slot_mapping", None)
        if getattr(attn_metadata, "attn_state", None) == AscendAttentionState.DecodeOnly and prepared_slots is not None:
            num_actual_tokens = self._decode_num_tokens(attn_metadata)
        else:
            num_actual_tokens = attn_metadata.num_actual_tokens
        if num_actual_tokens == 0:
            return query, key, value, output

        emulator = self.emulator
        if emulator is None:
            raise RuntimeError("TurboQuant constants were never bound; forward() must run _bind_codec_constants first.")
        scale_cache = self._ensure_scale_cache(kv_cache)

        phase = self._ingestion_phase(attn_metadata, num_actual_tokens)
        slot_mapping, strip_plan = self._ingestion_inputs(attn_metadata, num_actual_tokens, phase)
        validate_slots = not getattr(attn_metadata, "turboquant_trusted_prefill_slots", False)
        if phase is TurboQuantIngestionPhase.PREFILL:
            self.adapter.reshape_and_cache_prefill(
                key=key[:num_actual_tokens].contiguous(),
                value=value[:num_actual_tokens].contiguous(),
                key_cache=self.key_cache,
                value_cache=self.value_cache,
                scale_cache=scale_cache,
                slot_mapping=slot_mapping,
                emulator=emulator,
                plan=strip_plan,
                validate_slots=validate_slots,
            )
        else:
            self.adapter.reshape_scatter_decode(
                key=key[:num_actual_tokens].contiguous(),
                value=value[:num_actual_tokens].contiguous(),
                key_cache=self.key_cache,
                value_cache=self.value_cache,
                scale_cache=scale_cache,
                slot_mapping=slot_mapping,
                emulator=emulator,
                validate_slots=validate_slots,
            )
        attention_utils.notify_kv_cache_written()
        return query, key, value, output

    @prefill_range(_ingestion_label)
    def _ingestion_inputs(
        self,
        attn_metadata: AscendMetadata,
        num_actual_tokens: int,
        phase: TurboQuantIngestionPhase,
    ) -> tuple[torch.Tensor, TurboQuantStripPlan | None]:
        if phase is TurboQuantIngestionPhase.DECODE:
            decode_slots = getattr(attn_metadata, "turboquant_slot_mapping", None)
            if decode_slots is not None:
                return decode_slots[:num_actual_tokens], None
        slot_mapping = getattr(attn_metadata, "turboquant_ingestion_slot_mapping", None)
        if slot_mapping is None:
            return attn_metadata.slot_mapping[:num_actual_tokens].to(torch.int32), None
        return slot_mapping, getattr(attn_metadata, "turboquant_strip_plan", None)

    @staticmethod
    def _ingestion_phase(attn_metadata: AscendMetadata, num_actual_tokens: int) -> TurboQuantIngestionPhase:
        if getattr(attn_metadata, "attn_state", None) == AscendAttentionState.DecodeOnly:
            return TurboQuantIngestionPhase.DECODE
        seq_lens_list = getattr(attn_metadata, "seq_lens_list", None)
        num_requests = len(seq_lens_list) if seq_lens_list is not None else 0
        if num_actual_tokens > num_requests:
            return TurboQuantIngestionPhase.PREFILL
        return TurboQuantIngestionPhase.DECODE

    @prefill_range(_history_label)
    def _gather_dense_kv(
        self,
        attn_metadata: AscendMetadata,
        batch_size: int,
        dtype: torch.dtype,
        *,
        row: int = 0,
        prefix: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.scale_cache is None:
            raise RuntimeError(
                "the TurboQuant decode found no scale plane: nothing has been ingested into this layer yet."
            )
        emulator = self.emulator
        assert emulator is not None

        block_size = self.key_cache.shape[1]
        contexts = [prefix] if prefix is not None else attn_metadata.seq_lens_list[:batch_size]
        live_context = max(contexts)
        live_pages = (live_context + block_size - 1) // block_size
        block_tables = attn_metadata.block_tables[row : row + batch_size, :live_pages]
        if block_tables.shape != (batch_size, live_pages):
            raise ValueError("TurboQuant block table does not cover the cached context")
        trusted = (
            getattr(attn_metadata, "turboquant_trusted_prefill_slots", False) and not self.adapter.plan.validate_slots
        )
        workspace = getattr(attn_metadata, "turboquant_prefill_workspace", None)
        if (
            batch_size == 1
            and live_pages > 0
            and workspace is not None
            and trusted
            and live_context <= workspace.dense.shape[1]
            and dtype == workspace.dense.dtype
            and self.adapter.value_layout() is TurboQuantValueLayout.NZ_TILED
            and 2 * self.num_kv_heads % TURBOQUANT_NZ_FP32_PER_BLOCK == 0
            and not self.adapter.has_kernel(TURBOQUANT_OP_GATHER_PAGES)
            and not self.adapter.has_kernel(TURBOQUANT_OP_UNPACK_DEQUANT)
            and not self.adapter.has_kernel(TURBOQUANT_OP_ROTATE)
        ):
            return turboquant_reference_cache.reconstruct_live_nz(
                self.key_cache, self.value_cache, self.scale_cache, block_tables[0], live_context, emulator, workspace
            )
        packed_key, key_scales, packed_value, value_scales = self.adapter.gather(
            key_cache=self.key_cache,
            value_cache=self.value_cache,
            scale_cache=self.scale_cache,
            block_tables=block_tables,
            validate=not trusted,
        )
        if batch_size == 1:
            return (
                self.adapter.dequantize_cache(
                    packed_key[:, :live_context], key_scales[:, :live_context], emulator, dtype
                ),
                self.adapter.dequantize_cache(
                    packed_value[:, :live_context], value_scales[:, :live_context], emulator, dtype
                ),
            )
        dense_key = self.adapter.dequantize_cache(packed_key, key_scales, emulator, dtype)
        dense_value = self.adapter.dequantize_cache(packed_value, value_scales, emulator, dtype)

        padded_context_length = dense_key.shape[1]
        positions = torch.arange(padded_context_length, device=dense_key.device, dtype=torch.int32)
        seq_lens = getattr(attn_metadata, "turboquant_context_lens", None)
        if seq_lens is None:
            seq_lens = attn_metadata.seq_lens[:batch_size].to(device=dense_key.device, dtype=torch.int32)
        else:
            seq_lens = seq_lens[:batch_size]
        live_token_mask = (positions.unsqueeze(0) < seq_lens.unsqueeze(1)).unsqueeze(-1).unsqueeze(-1)
        zero = torch.zeros((), dtype=dtype, device=dense_key.device)
        return torch.where(live_token_mask, dense_key, zero), torch.where(live_token_mask, dense_value, zero)

    def _forward_decode(
        self,
        query: torch.Tensor,
        attn_metadata: AscendMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        emulator = self.emulator
        assert emulator is not None
        batch_size = self._decode_num_tokens(attn_metadata)
        plan = getattr(attn_metadata, "turboquant_decode_plan", None)
        if (plan is None or plan.aic_capacity <= 0) and self.adapter.has_kernel(TURBOQUANT_OP_FUSED_DECODE):
            raise RuntimeError("TurboQuant native decode requires a builder-prepared hardware capacity plan")
        if self.scale_cache is None:
            raise RuntimeError(
                "the TurboQuant decode found no scale plane: nothing has been ingested into this layer yet."
            )

        tiling, workspace, query_rot = self._get_decode_launch_buffers(attn_metadata, batch_size)
        fused_output = self.adapter.fused_decode(
            query=query[:batch_size],
            key_cache=self.key_cache,
            value_cache=self.value_cache,
            scale_cache=self.scale_cache,
            block_tables=attn_metadata.block_tables[:batch_size],
            context_lens=self._decode_context_lens(attn_metadata, batch_size),
            emulator=emulator,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            scale=self.scale,
            output=output[:batch_size],
            tiling=tiling,
            workspace=workspace,
            query_rot=query_rot,
            num_splits=plan.num_splits if plan is not None else 1,
        )
        if fused_output is not None:
            return output

        dense_key, dense_value = self._gather_dense_kv(attn_metadata, batch_size, query.dtype)
        attn_output = self._run_dense_attention(
            query=query[:batch_size].unsqueeze(1),
            key=dense_key,
            value=dense_value,
            input_layout="BSND",
            actual_seq_lengths=None,
            actual_seq_lengths_kv=attn_metadata.seq_lens_list,
            atten_mask=None,
            sparse_mode=0,
        )
        output[:batch_size] = attn_output.view(batch_size, self.num_heads, self.head_size)
        return output

    @staticmethod
    def _decode_num_tokens(attn_metadata: AscendMetadata) -> int:
        tokens = int(getattr(attn_metadata, "turboquant_num_tokens", 0) or 0)
        if tokens:
            return tokens
        return len(attn_metadata.seq_lens_list)

    def _get_decode_launch_buffers(
        self, attn_metadata: AscendMetadata, batch_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        plan = getattr(attn_metadata, "turboquant_decode_plan", None)
        if plan is not None and plan.num_tokens != batch_size:
            raise RuntimeError("TurboQuant decode plan does not match the padded launch extent")
        splits = plan.num_splits if plan is not None else 1
        tiling = getattr(attn_metadata, "turboquant_tiling", None)
        workspace = getattr(attn_metadata, "turboquant_workspace", None)
        query_rot = getattr(attn_metadata, "turboquant_query_rot", None)
        if tiling is None or workspace is None or query_rot is None:
            raise RuntimeError(
                "the TurboQuant decode found no builder-owned launch buffers on its metadata "
                "(turboquant_tiling / turboquant_workspace / turboquant_query_rot). They are "
                "published by AscendTurboQuantMetadataBuilder; the operator cannot allocate them "
                "itself without giving every step a fresh address, which a captured graph cannot "
                "follow."
            )
        required_workspace_floats = turboquant_decode_workspace_floats(
            batch_size, self.num_heads, self.head_size, splits
        )
        required_rotated_query_floats = turboquant_decode_query_rot_floats(batch_size, self.num_heads, self.head_size)
        if workspace.numel() < required_workspace_floats or query_rot.numel() < required_rotated_query_floats:
            raise RuntimeError(
                f"the TurboQuant launch buffers are too small for {batch_size} tokens: workspace holds "
                f"{workspace.numel()} floats (needs {required_workspace_floats}) and query_rot {query_rot.numel()} "
                f"(needs {required_rotated_query_floats}). The builder sizes them from max_num_reqs."
            )
        return (
            tiling,
            workspace.narrow(0, 0, required_workspace_floats),
            query_rot.narrow(0, 0, required_rotated_query_floats),
        )

    def _forward_mixed(
        self,
        query: torch.Tensor,
        attn_metadata: AscendMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        emulator = self.emulator
        assert emulator is not None

        layout = self._mixed_query_layout(attn_metadata, query.device)
        batch_size = len(layout.query_lengths_list)
        total_tokens = layout.num_tokens
        max_query_len = layout.max_query_len
        request_indices = layout.request_indices
        positions_in_request = layout.positions_in_request

        padded_query = torch.zeros(
            (batch_size, max_query_len, self.num_heads, self.head_size),
            dtype=query.dtype,
            device=query.device,
        )
        padded_query[request_indices, positions_in_request] = query[:total_tokens]

        dense_key, dense_value = self._gather_dense_kv(attn_metadata, batch_size, query.dtype)
        padded_kv_length = dense_key.shape[1]

        seq_lens_device = getattr(attn_metadata, "turboquant_context_lens", None)
        if seq_lens_device is None:
            seq_lens = attn_metadata.seq_lens[:batch_size].to(device=query.device, dtype=torch.int64)
        else:
            seq_lens = seq_lens_device[:batch_size]
        query_lengths = layout.query_lengths
        key_positions = torch.arange(padded_kv_length, device=query.device, dtype=torch.int64)
        query_positions = torch.arange(max_query_len, device=query.device, dtype=torch.int64)
        horizon = (seq_lens - query_lengths).unsqueeze(1) + query_positions.unsqueeze(0)
        atten_mask = (key_positions.view(1, 1, -1) > horizon.unsqueeze(-1)).unsqueeze(1)

        attn_output = self._run_dense_attention(
            query=padded_query,
            key=dense_key,
            value=dense_value,
            input_layout="BSND",
            actual_seq_lengths=layout.query_lengths_list,
            actual_seq_lengths_kv=attn_metadata.seq_lens_list,
            atten_mask=atten_mask,
            sparse_mode=0,
        )
        attn_output = attn_output.view(batch_size, max_query_len, self.num_heads, self.head_size)
        output[:total_tokens] = attn_output[request_indices, positions_in_request]
        return output

    @staticmethod
    def _mixed_query_layout(attn_metadata: AscendMetadata, device: torch.device) -> TurboQuantQueryLayout:
        cumulative_lengths = tuple(attn_metadata.actual_seq_lengths_q)
        cached = getattr(attn_metadata, "_turboquant_query_layout_cache", None)
        if cached is not None and cached[:2] == (cumulative_lengths, device):
            return cached[2]

        query_lengths = torch.diff(torch.tensor((0, *cumulative_lengths), dtype=torch.int64))
        query_lengths_list = query_lengths.tolist()
        num_tokens = cumulative_lengths[-1]
        request_indices = torch.repeat_interleave(torch.arange(len(query_lengths_list)), query_lengths)
        row_starts = torch.cumsum(query_lengths, dim=0) - query_lengths
        positions_in_request = torch.arange(num_tokens) - row_starts[request_indices]
        host_layout = torch.cat((request_indices, positions_in_request, query_lengths))
        if device.type != "cpu":
            host_layout = host_layout.pin_memory()
        device_layout = host_layout.to(device, non_blocking=host_layout.is_pinned())
        layout = TurboQuantQueryLayout(
            request_indices=device_layout[:num_tokens],
            positions_in_request=device_layout[num_tokens : 2 * num_tokens],
            query_lengths=device_layout[2 * num_tokens :],
            query_lengths_list=query_lengths_list,
            max_query_len=max(query_lengths_list),
            num_tokens=num_tokens,
        )
        attn_metadata._turboquant_query_layout_cache = (cumulative_lengths, device, layout)
        return layout

    def forward_impl(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: AscendMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        if (
            attn_metadata.attn_state not in (AscendAttentionState.DecodeOnly, AscendAttentionState.PrefillNoCache)
            and key is not None
            and value is not None
            and self.kv_sharing_target_layer_name is None
        ):
            plan = getattr(attn_metadata, "swa_sink_prefill", None)
            start = 0
            for index, end in enumerate(attn_metadata.actual_seq_lengths_q):
                end = min(end, attn_metadata.num_actual_tokens)
                if start == end:
                    continue
                rows = slice(start, end)
                length = attn_metadata.seq_lens_list[index] - (end - start)
                context = key[rows], value[rows]
                if length:
                    prefix = self._gather_dense_kv(attn_metadata, 1, query.dtype, row=index, prefix=length)
                    context = tuple(torch.cat((old[0], new)) for old, new in zip(prefix, context))
                self._projected_prefill_row(query, context, output, rows, attn_metadata, plan, index)
                start = end
            if plan is not None:
                plan.log_execution(block_size=self.key_cache.shape[1])
            output[start:].zero_()
            return output
        if getattr(attn_metadata, "swa_sink_prefill", None) is not None:
            return self._forward_turboquant_swa_sink_prefill(query, key, value, attn_metadata, output)
        if attn_metadata.attn_state == AscendAttentionState.PrefillNoCache:
            return self._forward_prefill_no_cache(query, key, value, attn_metadata, output)
        if attn_metadata.attn_state == AscendAttentionState.DecodeOnly:
            return self._forward_decode(query, attn_metadata, output)
        return self._forward_mixed(query, attn_metadata, output)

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
        if attn_metadata is not None:
            if ops._stream_is_capturing():
                if (
                    attn_metadata.attn_state != AscendAttentionState.DecodeOnly
                    or not self.adapter.has_kernel(TURBOQUANT_OP_RESHAPE_SCATTER)
                    or not self.adapter.has_kernel(TURBOQUANT_OP_FUSED_DECODE)
                ):
                    raise RuntimeError("TurboQuant full graph capture requires kernel-only single-token decode")
                if self.emulator is None:
                    raise RuntimeError("TurboQuant constants must be warmed up before graph capture")
                if getattr(attn_metadata, "turboquant_slot_mapping", None) is None:
                    raise RuntimeError("TurboQuant decode slot mapping must be prepared before graph capture")
            self._bind_codec_constants(layer, query.device)
        arguments = dict(
            layer=layer,
            query=query,
            key=key,
            value=value,
            kv_cache=kv_cache,
            attn_metadata=attn_metadata,
            output=output,
            output_scale=output_scale,
            output_block_scale=output_block_scale,
        )
        forward = partial(AscendAttentionBackendImpl.forward, self)
        if attn_metadata is None or ops._stream_is_capturing():
            return forward(**arguments)
        return self.telemetry.run(forward, query.device.type, **arguments)
