"""Build persistent TurboQuant launch buffers and scheduler metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from vllm.logger import logger
from vllm.v1.attention.backend import AttentionCGSupport

from vllm_ascend.attention.attention_v1 import (
    AscendAttentionMetadataBuilder,
    AscendAttentionState,
    AscendMetadata,
)
from vllm_ascend.attention.turboquant_hybrid_metadata import TurboQuantHybridChunk, TurboQuantHybridMetadataBuffers
from vllm_ascend.attention.turboquant_ingestion import TurboQuantStripPlan, turboquant_plan_strip_ingestion
from vllm_ascend.attention.turboquant_ops import (
    _is_op_registered,
    _stream_is_capturing,
    load_turboquant_extension,
    turboquant_aic_capacity,
    turboquant_decode_graph_supported,
    turboquant_e8_standalone_supported,
)
from vllm_ascend.attention.turboquant_precision import PrecisionPlanner, PrecisionRequest
from vllm_ascend.attention.turboquant_prefill_workspace import TurboQuantPrefillWorkspace
from vllm_ascend.attention.turboquant_telemetry import (
    DispatchImplementation,
    DispatchObserver,
    create_dispatch_observer,
    prefill_host_time,
    trace_turboquant_phase,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant import e8 as turboquant_e8
from vllm_ascend.quantization.methods.kv_cache.turboquant.capabilities import supports_decode_capture
from vllm_ascend.quantization.methods.kv_cache.turboquant.deferred import DeferredStep
from vllm_ascend.quantization.methods.kv_cache.turboquant.e8 import (
    E8_OPS_NAMESPACE,
    E8BatchPlan,
    E8ReaderBuffers,
    prepare_batch,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant.gqa import (
    TURBOQUANT_FIA_DUMMY_KV_LEN,
    TURBOQUANT_FUSED_CONTEXT_LIMIT,
    TURBOQUANT_KERNEL_BLOCK_SIZE,
    TURBOQUANT_OP_BUILD_DECODE_TILING,
    TURBOQUANT_OP_FUSED_DECODE,
    TURBOQUANT_OP_RESHAPE_AND_CACHE,
    TURBOQUANT_STAGING_SLOTS,
    TurboQuantDecodePlan,
    TurboQuantKernelStage,
    turboquant_decode_buffer_bounds,
    turboquant_decode_heads_per_task,
    turboquant_decode_plan,
    turboquant_decode_query_rot_floats,
    turboquant_decode_workspace_floats,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant.plan import TurboQuantPlan, resolve_plan, runtime_plan


@dataclass
class AscendTurboQuantMetadata(AscendMetadata):
    turboquant_deferred: tuple[DeferredStep | None, ...] | None = None
    fallback_strip_plans: dict[int, TurboQuantStripPlan] | None = None
    fallback_e8_slots: dict[int, torch.Tensor] | None = None
    turboquant_context_lens: torch.Tensor = None
    turboquant_tiling: torch.Tensor = None
    turboquant_workspace: torch.Tensor = None
    turboquant_query_rot: torch.Tensor = None
    turboquant_num_tokens: int = 0
    turboquant_decode_plan: TurboQuantDecodePlan | None = None
    turboquant_slot_mapping: torch.Tensor | None = None
    turboquant_ingestion_slot_mapping: torch.Tensor | None = None
    turboquant_strip_plan: TurboQuantStripPlan | None = None
    turboquant_trusted_prefill_slots: bool = False
    turboquant_prefill_workspace: TurboQuantPrefillWorkspace | None = None
    turboquant_e8_batch: E8BatchPlan | None = None
    tq_history_block_table: torch.Tensor | None = None
    tq_history_lens: torch.Tensor | None = None
    bf16_window_block_table: torch.Tensor | None = None
    bf16_window_lens: torch.Tensor | None = None
    turboquant_hybrid_query_descriptors: torch.Tensor | None = None
    turboquant_hybrid_demotion_descriptors: torch.Tensor | None = None
    precision_requests: tuple[PrecisionRequest, ...] | None = None
    precision_positions: torch.Tensor | None = None
    precision_decode_rows: slice | torch.Tensor | None = None
    precision_decode_stats: torch.Tensor | None = None
    turboquant_hybrid_chunks: tuple[TurboQuantHybridChunk, ...] | None = None
    turboquant_hybrid_e8_reader_buffers: E8ReaderBuffers | None = None
    turboquant_plan: TurboQuantPlan | None = None
    turboquant_native_e8: bool = False


@dataclass(frozen=True)
class TurboQuantQueryLayout:
    request_indices: torch.Tensor
    positions_in_request: torch.Tensor
    query_lengths: torch.Tensor
    query_lengths_list: list[int]
    max_query_len: int
    num_tokens: int


class AscendTurboQuantMetadataBuilder(AscendAttentionMetadataBuilder):
    requires_block_table_width = True
    metadata_cls: type[AscendMetadata] = AscendTurboQuantMetadata

    @classmethod
    def get_cudagraph_support(cls, vllm_config: Any, kv_cache_spec: Any) -> AttentionCGSupport:
        if supports_decode_capture(
            getattr(kv_cache_spec, "uses_swa_sink", False),
            lambda: turboquant_decode_graph_supported(plan=resolve_plan(vllm_config).for_spec(kv_cache_spec)),
        ):
            return AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
        return AttentionCGSupport.NEVER

    def __init__(
        self,
        kv_cache_spec: Any,
        layer_names: list[str],
        vllm_config: Any,
        device: torch.device,
        *,
        block_table_width: int | None = None,
        dispatch_observer: DispatchObserver | None = None,
        plan: TurboQuantPlan | None = None,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.dispatch_observer = dispatch_observer if dispatch_observer is not None else create_dispatch_observer()
        self._max_num_reqs = int(vllm_config.scheduler_config.max_num_seqs)
        self._num_kv_heads = int(kv_cache_spec.num_kv_heads)
        self._head_size = int(kv_cache_spec.head_size)

        self.plan = runtime_plan(vllm_config, plan).for_spec(kv_cache_spec)
        self._validate_slots = self.plan.validate_slots
        self._block_size = self.plan.block_size if self.plan.ops.uses_e8 else TURBOQUANT_KERNEL_BLOCK_SIZE
        self._num_heads = int(vllm_config.model_config.get_num_attention_heads(vllm_config.parallel_config))
        self._heads_per_task = turboquant_decode_heads_per_task(self._num_heads, self._num_kv_heads)
        ops_config = self.plan.ops
        self._ops_namespace = ops_config.ops_namespace
        self._prefill_kernel_enabled = ops_config.enables(TurboQuantKernelStage.RESHAPE_AND_CACHE)
        self._uses_e8 = ops_config.uses_e8
        self._standalone_e8 = self.plan.native_e8(turboquant_e8_standalone_supported)
        self._uses_swa_sink = self.plan.gqa.uses_exact_cache
        max_model_len = getattr(vllm_config.model_config, "max_model_len", 0)
        if self._uses_e8 or self.plan.gqa.precision_window:
            if max_model_len:
                self.max_num_blocks_per_req = -(-max_model_len // self._block_size)
            if block_table_width and not self._uses_swa_sink:
                self.max_num_blocks_per_req = max(block_table_width, self.max_num_blocks_per_req)
        self._e8_reader_enabled = self._uses_e8 and ops_config.enables(TurboQuantKernelStage.DECODE)
        if self._uses_swa_sink:
            window = self.plan.gqa.precision_window
            if self.plan.gqa.requires_exact_block_size and self.plan.block_size != TURBOQUANT_KERNEL_BLOCK_SIZE:
                raise ValueError(f"TurboQuant hybrid attention requires block size {TURBOQUANT_KERNEL_BLOCK_SIZE}")
            if window:
                self._precision = PrecisionPlanner(
                    window, self._max_num_reqs, max_model_len, device, plan=self.plan, native_decode=self._standalone_e8
                )
                if not self._standalone_e8:
                    if self._uses_e8:
                        logger.warning(
                            "TurboQuant precision E8 reference decode selected. "
                            "Native scatter/decode unavailable or disabled."
                        )
                    return
                if not _is_op_registered(E8_OPS_NAMESPACE, "decode_with_stats"):
                    raise RuntimeError("TurboQuant precision E8 needs decode_with_stats. Rebuild the native extension.")
                logger.info_once("TurboQuant precision E8 uses batched native decode_with_stats")
            else:
                self._hybrid_metadata = TurboQuantHybridMetadataBuffers(
                    max_num_reqs=self._max_num_reqs,
                    max_num_tokens=(
                        vllm_config.scheduler_config.max_num_batched_tokens
                        + getattr(vllm_config.parallel_config, "tensor_parallel_size", 1)
                        - 1
                    ),
                    max_model_len=vllm_config.model_config.max_model_len,
                    device=device,
                )
                return
        if self._uses_e8:
            self._e8_device = device
        self._prefill_workspace = None
        if (
            max_model_len
            and not self._uses_swa_sink
            and (not self._uses_e8 or self._standalone_e8)
            and not getattr(vllm_config.parallel_config, "enable_dbo", False)
        ):
            self._prefill_workspace = TurboQuantPrefillWorkspace.allocate(
                max_model_len, self._block_size, self._num_kv_heads, self._head_size, device, e8=self._standalone_e8
            )
        if self._uses_e8 and not self._standalone_e8:
            return

        if ops_config.enables(TurboQuantKernelStage.DECODE):
            load_turboquant_extension()
        self._native_decode_enabled = self._standalone_e8 or (
            ops_config.enables(TurboQuantKernelStage.DECODE)
            and _is_op_registered(self._ops_namespace, TURBOQUANT_OP_FUSED_DECODE)
        )
        self._aic_core_count = (
            turboquant_aic_capacity(device, self._ops_namespace) if self._native_decode_enabled else 0
        )
        if self._native_decode_enabled:
            self._decode_plans = tuple(
                turboquant_decode_plan(tokens, self._num_kv_heads, self._aic_core_count)
                for tokens in range(self._max_num_reqs + 1)
            )
            tiling_words, workspace_floats, query_rot_floats = turboquant_decode_buffer_bounds(
                self._max_num_reqs, self._num_heads, self._num_kv_heads, self._head_size, self._aic_core_count
            )
        else:
            self._decode_plans = tuple(
                TurboQuantDecodePlan(tokens, 0, 1, 0) for tokens in range(self._max_num_reqs + 1)
            )
            tiling_words = 0
            workspace_floats = turboquant_decode_workspace_floats(
                self._max_num_reqs, self._num_heads, self._head_size, 1
            )
            query_rot_floats = turboquant_decode_query_rot_floats(self._max_num_reqs, self._num_heads, self._head_size)
        self._context_lens = torch.zeros(self._max_num_reqs, dtype=torch.int32, device=device)
        slot_dtype = torch.int64 if self._standalone_e8 else torch.int32
        self._decode_slot_mapping = torch.full((self._max_num_reqs,), -1, dtype=slot_dtype, device=device)
        if self._standalone_e8:
            if not self._uses_swa_sink:
                self._e8_decode_table = torch.empty(
                    (self._max_num_reqs, self.max_num_blocks_per_req), dtype=torch.int32, device=device
                )
            tiling_words = query_rot_floats = 0
            workspace_floats = max(
                turboquant_e8.scratch_bytes(
                    plan.num_tokens,
                    self._num_heads,
                    self._num_kv_heads,
                    self._block_size,
                    self.max_num_blocks_per_req,
                    plan.num_splits,
                    self._aic_core_count,
                )
                for plan in self._decode_plans[1:]
            )
        if self._uses_swa_sink:
            workspace_floats += turboquant_e8.stats_bytes(self._max_num_reqs, self._num_heads, self._num_kv_heads)
            self._precision_stats = torch.empty(
                (self._max_num_reqs, self._num_heads, 2), dtype=torch.float32, device=device
            )
        self._tiling = torch.zeros(
            tiling_words,
            dtype=torch.int32,
            device=device,
        )
        self._workspace = torch.zeros(
            workspace_floats,
            dtype=torch.uint8 if self._standalone_e8 else torch.float32,
            device=device,
        )
        self._query_rot = torch.zeros(
            query_rot_floats,
            dtype=torch.float32,
            device=device,
        )
        self._staging_slots = TURBOQUANT_STAGING_SLOTS
        self._staging_step = 0
        staging = [torch.zeros(self._max_num_reqs, dtype=torch.int32, device="cpu") for _ in range(self._staging_slots)]
        try:
            staging = [slot.pin_memory() for slot in staging]
            self._staging_pinned = True
        except (RuntimeError, NotImplementedError):
            self._staging_pinned = False
        self._context_lens_host_ring = staging
        self._context_lens_upload_events: list[Any | None] = [None] * self._staging_slots

    def build(self, common_prefix_len: int, common_attn_metadata: Any, fast_build: bool = False) -> AscendMetadata:
        uses_swa_sink = getattr(self, "_uses_swa_sink", False)
        if self._uses_e8 or uses_swa_sink:
            host_lengths = common_attn_metadata._seq_lens_cpu
            if host_lengths is None:
                host_lengths = common_attn_metadata.seq_lens_cpu
            if (
                host_lengths is None
                or host_lengths.device.type != "cpu"
                or getattr(self.speculative_config, "parallel_drafting", False)
            ):
                mode = "hybrid attention" if uses_swa_sink else "E8"
                raise RuntimeError(f"TurboQuant {mode} requires authoritative CPU sequence lengths")
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        if (
            self._standalone_e8
            and not uses_swa_sink
            and common_attn_metadata.attn_state == AscendAttentionState.DecodeOnly
        ):
            table = metadata.block_tables
            if table.size(1) > self.max_num_blocks_per_req or not table.is_contiguous():
                columns = min(table.size(1), self.max_num_blocks_per_req)
                view = self._e8_decode_table.flatten()[: table.size(0) * columns].view(table.size(0), columns)
                metadata.block_tables = view.copy_(table[:, :columns])
        metadata.turboquant_plan = self.plan
        metadata.turboquant_native_e8 = self._standalone_e8
        metadata.turboquant_deferred = getattr(common_attn_metadata, "turboquant_deferred", None)
        return metadata

    def _prepare_deferred(self, common, queries, lengths, steps):
        """Build one final mapping per request, shared by every full-attention layer."""
        pages = common.turboquant_block_table_cpu
        if any(t.device.type != "cpu" for t in (queries, lengths, pages)):
            raise ValueError("Deferred prefill requires CPU scheduler mirrors")
        window = self.plan.gqa.precision_window
        plans = {}
        e8_slots = {}
        used_blocks = set()
        offset = 0
        for index, step in enumerate(steps):
            count, end = int(queries[index]), int(lengths[index])
            if count <= 0 or count > end:
                raise ValueError("Invalid deferred prefill row")
            if not window:
                width = -(-end // self._block_size)
                blocks = pages[index, :width].tolist()
                if len(set(blocks)) != width or any(
                    b in used_blocks or not 0 <= b < common.turboquant_num_blocks for b in blocks
                ):
                    raise ValueError("Invalid or shared deferred prefill block")
                used_blocks.update(blocks)
            if step is not None:
                if step.start != end - count or step.end != end:
                    raise ValueError("Deferred prompt interval disagrees with attention metadata")
                step.prepare(pages[index], common.turboquant_num_blocks, self._block_size, window, self._uses_e8)
            elif not window and self._uses_e8:
                # The native scatter ABI requires aligned slots. Materialize once per
                # fallback row across layers instead of copying each layer's slice.
                e8_slots[index] = common.slot_mapping[offset : offset + count].to(torch.int64, copy=True)
            elif not window and not self._uses_e8 and self._prefill_kernel_enabled:
                slots = self._prefill_slots_from_host(
                    pages[index : index + 1], queries[index : index + 1], lengths[index : index + 1], count
                )
                plans[index] = turboquant_plan_strip_ingestion(slots, self._block_size)
            offset += count
        if offset != common.num_actual_tokens:
            raise ValueError("Deferred prefill must cover the entire live batch")
        if window:
            return None  # The precision planner still owns ring slots and mixed decode rows.
        fields = {"turboquant_prefill_workspace": self._prefill_workspace, "turboquant_trusted_prefill_slots": True}
        if self._uses_e8:
            if e8_slots:
                fields["fallback_e8_slots"] = e8_slots
                fields["turboquant_e8_batch"] = self._build_e8_batch(common, lengths, queries)
        elif None in steps:
            fields["fallback_strip_plans"] = plans
            fields["turboquant_ingestion_slot_mapping"] = common.slot_mapping[:offset].to(torch.int32)
        return fields

    def build_for_cudagraph_capture(self, common_attn_metadata: Any) -> AscendMetadata:
        if getattr(self, "_uses_swa_sink", False):
            raise RuntimeError("TurboQuant hybrid attention requires eager execution")
        return super().build_for_cudagraph_capture(common_attn_metadata)

    def build_for_graph_capture(
        self,
        common_attn_metadata: Any,
        attn_state: AscendAttentionState = AscendAttentionState.DecodeOnly,
    ) -> AscendMetadata:
        if getattr(self, "_uses_swa_sink", False):
            raise RuntimeError("TurboQuant hybrid attention requires eager execution")
        return super().build_for_graph_capture(common_attn_metadata, attn_state)

    @trace_turboquant_phase
    def _build_backend_metadata(
        self,
        common_attn_metadata: Any,
        *,
        block_table: torch.Tensor,
        query_lens: torch.Tensor,
        seq_lens: torch.Tensor,
        num_decodes: int,
        num_prefills: int,
    ) -> dict[str, Any]:
        steps = getattr(common_attn_metadata, "turboquant_deferred", None)
        if steps is not None:
            if common_attn_metadata.attn_state == AscendAttentionState.DecodeOnly or _stream_is_capturing():
                raise RuntimeError("Deferred prompts require eager prefill attention")
            fields = self._prepare_deferred(common_attn_metadata, query_lens, seq_lens, steps)
            if fields is not None:
                return fields
        if getattr(self, "_uses_swa_sink", False):
            self._reject_multi_token_steps(common_attn_metadata, seq_lens.numel())
            padded_tokens = int(
                getattr(common_attn_metadata, "num_input_tokens", 0) or common_attn_metadata.num_actual_tokens
            )
            dummy = getattr(common_attn_metadata, "offload_dummy", False)
            if hasattr(self, "_precision"):
                fields = self._precision.build(
                    common_attn_metadata,
                    block_table,
                    seq_lens,
                    query_lens,
                    self._num_kv_heads,
                )
                if self._standalone_e8:
                    self._prepare_precision_decode(fields, common_attn_metadata, block_table, seq_lens)
                return fields
            use_e8_reader = (
                self._e8_reader_enabled
                and not dummy
                and load_turboquant_extension()
                and _is_op_registered(E8_OPS_NAMESPACE, "reader")
            )
            return self._hybrid_metadata.build(
                block_table=common_attn_metadata.turboquant_block_table_cpu,
                request_slots=common_attn_metadata.turboquant_bf16_slots_cpu,
                seq_lens=seq_lens,
                query_lens=query_lens,
                num_tokens=0 if dummy else int(common_attn_metadata.num_actual_tokens),
                num_padded_tokens=padded_tokens,
                num_blocks=common_attn_metadata.turboquant_num_blocks,
                num_kv_heads=self._num_kv_heads,
                uses_e8=self._uses_e8,
                use_e8_reader=use_e8_reader,
            )
        if getattr(self, "_uses_e8", False) and not (
            getattr(self, "_standalone_e8", False)
            and getattr(common_attn_metadata, "attn_state", None) == AscendAttentionState.DecodeOnly
        ):
            return {
                "turboquant_e8_batch": self._build_e8_batch(common_attn_metadata, seq_lens, query_lens),
                "turboquant_prefill_workspace": getattr(self, "_prefill_workspace", None),
            }
        if getattr(common_attn_metadata, "offload_dummy", False):
            common_attn_metadata.slot_mapping.fill_(-1)
            if getattr(self, "_standalone_e8", False):
                seq_lens = torch.zeros_like(seq_lens)
        elif self._validate_slots:
            self._validate_slot_mapping(common_attn_metadata, block_table, query_lens, seq_lens)
        context_lens, host_context_lens = self._refresh_context_lens(common_attn_metadata, seq_lens)
        tokens = int(context_lens.numel())
        self._reject_multi_token_steps(common_attn_metadata, tokens)
        self._refresh_tiling(host_context_lens, tokens)
        slot_mapping = None
        ingestion_slot_mapping = None
        strip_plan = None
        trusted_prefill_slots = False
        if getattr(common_attn_metadata, "attn_state", None) == AscendAttentionState.DecodeOnly:
            source = common_attn_metadata.slot_mapping
            if source.numel() < tokens:
                raise RuntimeError("TurboQuant decode slot mapping does not cover the padded capture extent")
            live_tokens = int(common_attn_metadata.num_actual_tokens)
            if not 0 <= live_tokens <= tokens:
                raise RuntimeError("TurboQuant live decode token count exceeds the padded capture extent")
            slot_mapping = self._decode_slot_mapping[:tokens]
            slot_mapping.copy_(source[:tokens])
            slot_mapping[live_tokens:].fill_(-1)
        elif (live_tokens := getattr(common_attn_metadata, "num_actual_tokens", 0)) > 0:
            prepare_strip_plan = False
            if live_tokens > tokens and self._prefill_kernel_enabled:
                load_turboquant_extension()
                prepare_strip_plan = _is_op_registered(self._ops_namespace, TURBOQUANT_OP_RESHAPE_AND_CACHE)
            if prepare_strip_plan and _stream_is_capturing():
                raise RuntimeError("TurboQuant prefill ingestion planning requires metadata outside graph capture")
            source = common_attn_metadata.slot_mapping[:live_tokens]
            host_blocks = getattr(common_attn_metadata, "turboquant_block_table_cpu", None)
            dummy = getattr(common_attn_metadata, "offload_dummy", False)
            trusted_prefill_slots = host_blocks is not None and not dummy
            ingestion_slot_mapping = source.to(torch.int32, copy=prepare_strip_plan)
            if prepare_strip_plan:
                if dummy:
                    host_slots = [-1] * live_tokens
                elif host_blocks is not None:
                    host_slots = self._prefill_slots_from_host(host_blocks, query_lens, seq_lens, live_tokens)
                elif source.device.type == "cpu":
                    host_slots = ingestion_slot_mapping.tolist()
                else:
                    raise RuntimeError("TurboQuant native prefill planning requires a CPU block-table mirror")
                strip_plan = turboquant_plan_strip_ingestion(host_slots, self._block_size)
        return {
            "turboquant_context_lens": context_lens,
            "turboquant_tiling": self._tiling,
            "turboquant_workspace": self._workspace,
            "turboquant_query_rot": self._query_rot,
            "turboquant_num_tokens": tokens,
            "turboquant_decode_plan": self._decode_plans[tokens],
            "turboquant_slot_mapping": slot_mapping,
            "turboquant_ingestion_slot_mapping": ingestion_slot_mapping,
            "turboquant_strip_plan": strip_plan,
            "turboquant_trusted_prefill_slots": trusted_prefill_slots,
            "turboquant_prefill_workspace": getattr(self, "_prefill_workspace", None)
            if trusted_prefill_slots
            else None,
        }

    def _prepare_precision_decode(self, fields, common, table, lengths):
        decode = [r for r in fields["precision_requests"] if not r.prefill]
        if not any(r.history_length for r in decode):
            return
        tokens = len(decode)
        rows = [r.rows.start for r in decode]
        indices = [r.table_index for r in decode]
        if indices == list(range(tokens)):
            tables = table[:tokens]
            history = lengths[:tokens]
        else:
            tables = table.index_select(0, torch.tensor(indices, device=table.device))
            history = lengths[indices]
        tables = tables[:, : self.max_num_blocks_per_req].contiguous()
        context, _ = self._refresh_context_lens(common, (history - self._precision.window).clamp_min(0))
        fields.update(
            precision_decode_rows=slice(0, tokens)
            if rows == list(range(tokens))
            else torch.tensor(rows, device=table.device),
            precision_decode_stats=self._precision_stats[:tokens],
            tq_history_block_table=tables,
            turboquant_context_lens=context,
            turboquant_workspace=self._workspace,
            turboquant_decode_plan=self._decode_plans[tokens],
        )

    @prefill_host_time
    def _prefill_slots_from_host(
        self, pages: torch.Tensor, query_lens: torch.Tensor, seq_lens: torch.Tensor, live_tokens: int
    ) -> list[int]:
        if any(tensor.device.type != "cpu" for tensor in (pages, query_lens, seq_lens)):
            raise ValueError("TurboQuant prefill slot planning requires host metadata")
        slots = []
        block_size = self._block_size
        for request, (queries, context) in enumerate(zip(query_lens.tolist(), seq_lens.tolist())):
            if len(slots) == live_tokens:
                break
            queries = min(queries, live_tokens - len(slots))
            if queries == 0:
                continue
            positions = range(context - queries, context)
            first = positions.start // block_size
            page_ids = pages[request, first : (context + block_size - 1) // block_size].tolist()
            slots.extend(page_ids[pos // block_size - first] * block_size + pos % block_size for pos in positions)
        if len(slots) != live_tokens:
            raise ValueError("TurboQuant host metadata does not cover the prefill slots")
        return slots

    def _build_e8_batch(self, common: Any, seq_lens: torch.Tensor, query_lens: torch.Tensor) -> E8BatchPlan:
        if getattr(common, "offload_dummy", False):
            return E8BatchPlan((), 0, self._block_size, None)
        host_blocks = common.turboquant_block_table_cpu
        if host_blocks is None:
            raise RuntimeError("TurboQuant E8 requires the scheduler's CPU block-table mirror")
        use_reader = (
            self._e8_reader_enabled and load_turboquant_extension() and _is_op_registered(E8_OPS_NAMESPACE, "reader")
        )
        is_prefilling = getattr(common, "is_prefilling", None)
        return prepare_batch(
            host_blocks,
            seq_lens,
            query_lens,
            num_tokens=common.num_actual_tokens,
            num_blocks=common.turboquant_num_blocks,
            block_size=self._block_size,
            num_kv_heads=self._num_kv_heads,
            device=self._e8_device,
            use_reader=use_reader,
            is_prefilling=is_prefilling.tolist() if is_prefilling is not None else None,
        )

    def _validate_slot_mapping(
        self,
        common_attn_metadata: Any,
        block_table: torch.Tensor,
        query_lens: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> None:
        """Diagnostic only: check live writes before uploading lengths or tiling."""
        if _stream_is_capturing():
            raise RuntimeError("TurboQuant slot validation requires metadata construction outside graph capture")
        num_reqs = int(common_attn_metadata.num_reqs)
        num_tokens = int(common_attn_metadata.num_actual_tokens)
        lengths = []
        remaining = num_tokens
        for length in query_lens[:num_reqs].tolist():
            if remaining == 0:
                break
            if length < 0 or length > remaining:
                raise ValueError("TurboQuant live query lengths do not cover the current request/token count")
            lengths.append(length)
            remaining -= length
        num_live_reqs = len(lengths)
        contexts = seq_lens[:num_live_reqs].tolist()
        if remaining or len(contexts) != num_live_reqs:
            raise ValueError("TurboQuant live query lengths do not cover the current request/token count")
        if block_table.shape[0] < num_live_reqs or common_attn_metadata.slot_mapping.numel() < num_tokens:
            raise ValueError("TurboQuant block table or slot mapping is shorter than the current batch")
        slots = common_attn_metadata.slot_mapping[:num_tokens].to(device="cpu", dtype=torch.int64)
        pages = block_table[:num_live_reqs].to(device="cpu", dtype=torch.int64)
        start = 0
        for request, (length, context) in enumerate(zip(lengths, contexts)):
            if length < 0 or context < length:
                raise ValueError(f"TurboQuant request {request} has query_len={length}, context_len={context}")
            positions = torch.arange(context - length, context, dtype=torch.int64)
            logical_pages = positions // self._block_size
            if length and int(logical_pages[-1]) >= pages.shape[1]:
                raise ValueError(f"TurboQuant request {request} exceeds its block-table row")
            physical_pages = pages[request, logical_pages]
            if bool((physical_pages < 0).any()):
                raise ValueError(f"TurboQuant request {request} has an unmapped live block-table entry")
            expected = physical_pages * self._block_size + positions % self._block_size
            actual = slots[start : start + length]
            mismatch = torch.nonzero(actual != expected, as_tuple=False).flatten()
            if mismatch.numel():
                row = int(mismatch[0])
                raise ValueError(
                    f"TurboQuant slot_mapping mismatch: request={request}, token_row={start + row}, "
                    f"position={int(positions[row])}, actual_slot={int(actual[row])}, "
                    f"expected_slot={int(expected[row])}, physical_page={int(physical_pages[row])}, "
                    f"kernel_block_size={self._block_size}"
                )
            start += length
        unique_slots, counts = torch.unique(slots, return_counts=True)
        duplicate_slots = unique_slots[counts > 1]
        if duplicate_slots.numel():
            slot = int(duplicate_slots[0])
            rows = torch.nonzero(slots == slot, as_tuple=False).flatten().tolist()
            raise ValueError(f"TurboQuant live writes alias physical slot {slot} at token rows {rows}")

    def _reject_multi_token_steps(self, common_attn_metadata: Any, tokens: int) -> None:
        per_req = int(getattr(common_attn_metadata, "decode_token_per_req", 1) or 1)
        if per_req > 1:
            raise RuntimeError(
                "the TurboQuant fused decode cannot tile a multi-token decode step: this step "
                f"carries {per_req} query rows per request over {tokens} descriptor rows, and the "
                "tiling descriptors are indexed by token while this builder fills one row per "
                "request. Speculative decoding and MTP need the per-request context lengths "
                "expanded per accepted token first."
            )

    def _refresh_context_lens(
        self, common_attn_metadata: Any, seq_lens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert seq_lens.device.type == "cpu", (
            f"_refresh_context_lens stages `seq_lens` into a host ring, but seq_lens is on "
            f"device {seq_lens.device!r} (device type {seq_lens.device.type!r}). A device "
            "tensor would force a per-step device-to-host synchronisation here and break "
            "ACL graph capture; the CPU mirror is what this method exists to upload."
        )
        num_reqs = int(common_attn_metadata.num_reqs)
        padded_num_requests = int(seq_lens.shape[0])
        if padded_num_requests > self._max_num_reqs:
            raise RuntimeError(
                f"the TurboQuant builder was sized for {self._max_num_reqs} requests but this step "
                f"carries {padded_num_requests}. max_num_seqs is what sizes the launch buffers."
            )
        num_live_requests = min(num_reqs, padded_num_requests)
        host_context_lens = self._staging_slot()
        self._staging_step += 1
        host_context_lens[:num_live_requests] = seq_lens[:num_live_requests].to(torch.int32)
        if padded_num_requests > num_live_requests:
            tail = seq_lens[num_reqs:]
            if tail.numel():
                invalid_padding = (tail != 0) & (tail != TURBOQUANT_FIA_DUMMY_KV_LEN)
                if bool(invalid_padding.any()):
                    invalid_request_indices = (
                        num_reqs + torch.nonzero(invalid_padding, as_tuple=False).flatten()
                    ).tolist()
                    raise RuntimeError(
                        f"seq_lens[{num_reqs}:] carries a dirty padded tail: expected all 0 "
                        f"(cudagraph padding) or all {TURBOQUANT_FIA_DUMMY_KV_LEN} (the FIA dummy "
                        f"build() appends), but seq_lens has max={int(tail.max())}, "
                        f"min={int(tail.min())} at indices {invalid_request_indices} (shape "
                        f"{tuple(seq_lens.shape)}, num_reqs={num_reqs}). Refusing rather than "
                        "masking a stale length."
                    )
            host_context_lens[num_live_requests:padded_num_requests] = 0
        self._context_lens[:padded_num_requests].copy_(
            host_context_lens[:padded_num_requests], non_blocking=self._staging_pinned
        )
        if self._staging_pinned and self._context_lens.device.type != "cpu":
            index = (self._staging_step - 1) % self._staging_slots
            event = self._context_lens_upload_events[index]
            if event is None:
                event = torch.npu.Event()
                self._context_lens_upload_events[index] = event
            event.record()
        return self._context_lens[:padded_num_requests], host_context_lens

    def _staging_slot(self) -> torch.Tensor:
        slots = self._staging_slots
        ring = self._context_lens_host_ring
        assert slots == TURBOQUANT_STAGING_SLOTS, (
            f"the TurboQuant host staging ring has {slots} slots, but the asynchronous upload "
            f"contract needs exactly {TURBOQUANT_STAGING_SLOTS} slots."
        )
        assert len(ring) == slots, (
            f"`_context_lens_host_ring` has {len(ring)} buffers but `_staging_slots` says "
            f"{slots}; the ring and the modulo that indexes it must agree."
        )
        assert isinstance(self._staging_step, int) and self._staging_step >= 0, (
            f"`_staging_step` must be a non-negative int, got {self._staging_step!r}; a negative "
            "step would wrap the modulo onto an arbitrary slot."
        )
        index = self._staging_step % slots
        assert 0 <= index < slots, f"staging index {index} is outside the {slots}-slot ring"
        for position, slot in enumerate(ring):
            assert slot.shape == (self._max_num_reqs,), (
                f"staging slot {position} has shape {tuple(slot.shape)}, expected "
                f"({self._max_num_reqs},): every slot must cover the whole device buffer."
            )
            assert slot.dtype == torch.int32, (
                f"staging slot {position} has dtype {slot.dtype}, expected torch.int32: it is "
                "uploaded into the int32 context-lens buffer."
            )
            assert slot.device.type == "cpu", (
                f"staging slot {position} is on device {slot.device!r}, expected a CPU tensor: "
                "a device staging slot defeats the single host-to-device upload."
            )
        events = getattr(self, "_context_lens_upload_events", None)
        event = events[index] if events is not None else None
        if event is not None and not event.query():
            ring[index] = torch.empty_like(ring[index], pin_memory=self._staging_pinned)
        return ring[index]

    def _refresh_tiling(self, host_context_lens: torch.Tensor, tokens: int) -> None:
        if not self._native_decode_enabled or getattr(self, "_standalone_e8", False):
            return
        namespace = getattr(torch.ops, self._ops_namespace, None)
        build_tiling = getattr(namespace, TURBOQUANT_OP_BUILD_DECODE_TILING, None) if namespace else None
        if build_tiling is None:
            return
        if self._block_size % 64 or self._block_size & (self._block_size - 1):
            raise RuntimeError(
                f"the TurboQuant fused decode's closed-form tile cursor needs block_size to be a "
                f"power-of-two multiple of 64, but this engine's KV cache spec carries "
                f"block_size={self._block_size}. On a hybrid model that value comes from the "
                f"Mamba/kpool page alignment in vllm_ascend.patch.platform.patch_mamba_config; "
                f"otherwise it is the --block-size the engine was started with."
            )
        self.dispatch_observer.record(
            TURBOQUANT_OP_BUILD_DECODE_TILING,
            DispatchImplementation.CUSTOM_OP,
            context_lens=host_context_lens[:tokens],
            tiling=self._tiling,
        )
        build_tiling(
            host_context_lens[:tokens],
            self._tiling,
            self._num_heads,
            self._num_kv_heads,
            self._head_size,
            self._block_size,
            self.max_num_blocks_per_req,
            self._decode_plans[tokens].num_splits,
            self._heads_per_task,
            TURBOQUANT_FUSED_CONTEXT_LIMIT,
            self._aic_core_count,
        )
