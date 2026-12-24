"""TurboQuant attention integration and public backend entry point.

Codec, dispatch, planning, metadata and telemetry live in dedicated modules.
Existing public imports from this entry point remain supported."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
import torch_npu
from torch.nn import functional as F
from vllm.logger import logger
from vllm.v1.attention.backend import AttentionLayer, AttentionType
from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

from vllm_ascend.attention.attention_v1 import (
    AscendAttentionBackend,
    AscendAttentionBackendImpl,
    AscendAttentionMetadataBuilder,
    AscendAttentionState,
    AscendMetadata,
)
from vllm_ascend.attention.swa_sink_prefill import SwaSinkPrefillPlan, SwaSinkPrefillRequest, prefill_tiles
from vllm_ascend.attention.turboquant_continuation import run_continuation, select_continuation
from vllm_ascend.attention.turboquant_hybrid_attention import (
    empty_attention,
    merge_attention,
)
from vllm_ascend.attention.turboquant_ingestion import (
    TurboQuantStripPlan,
    TurboQuantStripRun,
    turboquant_plan_strip_ingestion,
)
from vllm_ascend.attention.turboquant_metadata import (
    AscendTurboQuantMetadata,
    AscendTurboQuantMetadataBuilder,
    TurboQuantQueryLayout,
)
from vllm_ascend.attention.turboquant_ops import (
    TurboQuantOpsAdapter,
    _stream_is_capturing,
    load_turboquant_extension,
    turboquant_decode_graph_supported,
)
from vllm_ascend.attention.turboquant_precision import (
    E8_EVICTION_BATCH_ROWS,
    PrecisionRequest,
    chronological,
    commit_ring,
)
from vllm_ascend.attention.turboquant_prefill_workspace import PREFILL_STAGING_MAX_ROWS
from vllm_ascend.attention.turboquant_telemetry import (
    TURBOQUANT_PROFILE_ENV,
    TURBOQUANT_PROFILE_NOTICE,
    TURBOQUANT_PROFILE_TRACE_DIR,
    InferenceTelemetry,
    prefill_range,
    record_prefill_fia,
    trace_turboquant_phase,
    turboquant_profile_enabled,
)
from vllm_ascend.attention.utils import notify_kv_cache_written
from vllm_ascend.quantization.methods.kv_cache.turboquant import e8 as turboquant_e8
from vllm_ascend.quantization.methods.kv_cache.turboquant import gqa as turboquant_config
from vllm_ascend.quantization.methods.kv_cache.turboquant import reference_cache as turboquant_reference_cache
from vllm_ascend.quantization.methods.kv_cache.turboquant.codec import (
    TurboQuantEmulator,
    turboquant_pi_signs,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant.gqa import (
    TURBOQUANT_DECODE_DISPATCH_WORDS,
    TURBOQUANT_DECODE_MAX_GRID,
    TURBOQUANT_DECODE_MAX_HEADS_PER_TASK,
    TURBOQUANT_DECODE_MAX_KV_HEADS,
    TURBOQUANT_DECODE_MAX_SPLITS,
    TURBOQUANT_DECODE_SPLITS,
    TURBOQUANT_DECODE_TILING_WORDS,
    TURBOQUANT_DEFAULT_NAMESPACE,
    TURBOQUANT_FIA_DUMMY_KV_LEN,
    TURBOQUANT_FIA_VERSION_ENV,
    TURBOQUANT_H16_ORDER,
    TURBOQUANT_HEADROOM_BITS,
    TURBOQUANT_KERNEL_BLOCK_SIZE,
    TURBOQUANT_KERNEL_DTYPE,
    TURBOQUANT_KERNEL_HEAD_SIZE,
    TURBOQUANT_KERNEL_KV_HEADS,
    TURBOQUANT_KERNEL_OPS,
    TURBOQUANT_LM_CENTROIDS,
    TURBOQUANT_LM_EPS,
    TURBOQUANT_LM_REDUCTION_LANES,
    TURBOQUANT_LM_THRESHOLDS,
    TURBOQUANT_NAMESPACE_ENV,
    TURBOQUANT_NIBBLE_LEVELS,
    TURBOQUANT_NIBBLE_MASK,
    TURBOQUANT_NIBBLE_MAX,
    TURBOQUANT_NIBBLE_MIN,
    TURBOQUANT_NZ_FP32_PER_BLOCK,
    TURBOQUANT_NZ_OPERAND_C0,
    TURBOQUANT_NZ_TILE_ROWS,
    TURBOQUANT_OP_BUILD_DECODE_TILING,
    TURBOQUANT_OP_FUSED_DECODE,
    TURBOQUANT_OP_GATHER_PAGES,
    TURBOQUANT_OP_QUANTIZE_PACK,
    TURBOQUANT_OP_RESHAPE_AND_CACHE,
    TURBOQUANT_OP_RESHAPE_SCATTER,
    TURBOQUANT_OP_ROTATE,
    TURBOQUANT_OP_UNPACK_DEQUANT,
    TURBOQUANT_PARTIAL_TAIL,
    TURBOQUANT_PI_SEED,
    TURBOQUANT_REGISTERED_OPS,
    TURBOQUANT_STAGE_GATED,
    TURBOQUANT_STAGE_ROTATED_BASIS,
    TURBOQUANT_STAGE_UNROTATED,
    TURBOQUANT_STAGES_ENV,
    TURBOQUANT_STAGING_SLOTS,
    TURBOQUANT_STRIP_TOKENS,
    TURBOQUANT_TABLE_DTYPE,
    TurboQuantIngestionPhase,
    TurboQuantKernelStage,
    TurboQuantOpsConfig,
    TurboQuantValueLayout,
    turboquant_decode_heads_per_task,
    turboquant_decode_query_rot_floats,
    turboquant_decode_tiling_words,
    turboquant_decode_workspace_floats,
    turboquant_mode_name,
    turboquant_tiling_upper_bound_words,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant.layout import (
    E8_BLOCK_SIZES,
    E8_HEAD_SIZE,
    E8_PACKET_BYTES,
    E8_PACKET_ROWS,
    TURBOQUANT_GROUP,
    TURBOQUANT_KEY_PLANE,
    TURBOQUANT_PACK_FACTOR,
    TURBOQUANT_PLANES,
    TURBOQUANT_VALUE_PLANE,
    e8_cache_shape,
    turboquant_packed_cache_shape,
    turboquant_scale_cache_shape,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant.plan import TurboQuantPlan, resolve_plan, runtime_plan

if TYPE_CHECKING:
    TURBOQUANT_QUANT_MODE: int
    TURBOQUANT_DECODE_UNPACK: int
    from vllm_ascend.attention.turboquant_hybrid_metadata import TurboQuantHybridChunk

__all__ = [
    "AscendTurboQuantBackend",
    "AscendTurboQuantBackendImpl",
    "AscendTurboQuantMetadata",
    "AscendTurboQuantMetadataBuilder",
    "TURBOQUANT_DECODE_DISPATCH_WORDS",
    "TURBOQUANT_DECODE_MAX_GRID",
    "TURBOQUANT_DECODE_MAX_HEADS_PER_TASK",
    "TURBOQUANT_DECODE_MAX_KV_HEADS",
    "TURBOQUANT_DECODE_MAX_SPLITS",
    "TURBOQUANT_DECODE_SPLITS",
    "TURBOQUANT_DECODE_TILING_WORDS",
    "TURBOQUANT_DECODE_UNPACK",
    "TURBOQUANT_DEFAULT_NAMESPACE",
    "TURBOQUANT_FIA_DUMMY_KV_LEN",
    "TURBOQUANT_FIA_VERSION_ENV",
    "TURBOQUANT_H16_ORDER",
    "TURBOQUANT_HEADROOM_BITS",
    "TURBOQUANT_KERNEL_BLOCK_SIZE",
    "TURBOQUANT_KERNEL_DTYPE",
    "TURBOQUANT_KERNEL_HEAD_SIZE",
    "TURBOQUANT_KERNEL_KV_HEADS",
    "TURBOQUANT_KERNEL_OPS",
    "TURBOQUANT_LM_CENTROIDS",
    "TURBOQUANT_LM_EPS",
    "TURBOQUANT_LM_REDUCTION_LANES",
    "TURBOQUANT_LM_THRESHOLDS",
    "TURBOQUANT_NAMESPACE_ENV",
    "TURBOQUANT_NIBBLE_LEVELS",
    "TURBOQUANT_NIBBLE_MASK",
    "TURBOQUANT_NIBBLE_MAX",
    "TURBOQUANT_NIBBLE_MIN",
    "TURBOQUANT_NZ_FP32_PER_BLOCK",
    "TURBOQUANT_NZ_OPERAND_C0",
    "TURBOQUANT_NZ_TILE_ROWS",
    "TURBOQUANT_OP_BUILD_DECODE_TILING",
    "TURBOQUANT_OP_FUSED_DECODE",
    "TURBOQUANT_OP_GATHER_PAGES",
    "TURBOQUANT_OP_QUANTIZE_PACK",
    "TURBOQUANT_OP_RESHAPE_AND_CACHE",
    "TURBOQUANT_OP_RESHAPE_SCATTER",
    "TURBOQUANT_OP_ROTATE",
    "TURBOQUANT_OP_UNPACK_DEQUANT",
    "TURBOQUANT_PARTIAL_TAIL",
    "TURBOQUANT_PACK_FACTOR",
    "TURBOQUANT_KEY_PLANE",
    "TURBOQUANT_VALUE_PLANE",
    "TURBOQUANT_PI_SEED",
    "TURBOQUANT_PROFILE_ENV",
    "TURBOQUANT_PROFILE_TRACE_DIR",
    "TURBOQUANT_PROFILE_NOTICE",
    "turboquant_profile_enabled",
    "TURBOQUANT_QUANT_MODE",
    "TURBOQUANT_REGISTERED_OPS",
    "TURBOQUANT_STAGES_ENV",
    "TURBOQUANT_STAGE_GATED",
    "TURBOQUANT_STAGE_ROTATED_BASIS",
    "TURBOQUANT_STAGE_UNROTATED",
    "TURBOQUANT_STAGING_SLOTS",
    "TURBOQUANT_STRIP_TOKENS",
    "TURBOQUANT_TABLE_DTYPE",
    "TurboQuantEmulator",
    "TurboQuantIngestionPhase",
    "TurboQuantKernelStage",
    "TurboQuantOpsAdapter",
    "TurboQuantOpsConfig",
    "TurboQuantQueryLayout",
    "TurboQuantStripPlan",
    "TurboQuantStripRun",
    "TurboQuantValueLayout",
    "load_turboquant_extension",
    "turboquant_decode_graph_supported",
    "turboquant_decode_heads_per_task",
    "turboquant_decode_query_rot_floats",
    "turboquant_decode_tiling_words",
    "turboquant_decode_workspace_floats",
    "turboquant_pi_signs",
    "turboquant_plan_strip_ingestion",
    "turboquant_tiling_upper_bound_words",
]


def __getattr__(name: str) -> int:
    if name in ("TURBOQUANT_QUANT_MODE", "TURBOQUANT_DECODE_UNPACK"):
        return getattr(turboquant_config, name)
    raise AttributeError(name)


@register_backend(AttentionBackendEnum.TURBOQUANT)
class AscendTurboQuantBackend(AscendAttentionBackend):
    accept_output_buffer: bool = True

    @staticmethod
    def get_name() -> str:
        return "TURBOQUANT"

    @staticmethod
    def get_impl_cls() -> type[AscendTurboQuantBackendImpl]:
        return AscendTurboQuantBackendImpl

    @staticmethod
    def get_builder_cls() -> type[AscendAttentionMetadataBuilder]:
        return AscendTurboQuantMetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None, *, plan: TurboQuantPlan | None = None) -> list[int]:
        if getattr(kv_cache_spec, "uses_e8", None) is True or (plan or resolve_plan(None)).ops.uses_e8:
            return list(E8_BLOCK_SIZES)
        return [TURBOQUANT_KERNEL_BLOCK_SIZE]

    @classmethod
    def supports_pcp(cls) -> bool:
        return False

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "",
        *,
        plan: TurboQuantPlan | None = None,
    ) -> tuple[int, ...]:
        if (plan or resolve_plan(None)).ops.uses_e8:
            if block_size not in E8_BLOCK_SIZES:
                raise ValueError(f"TurboQuant E8 requires a block size in {E8_BLOCK_SIZES}")
            return (TURBOQUANT_PLANES, *e8_cache_shape(num_blocks, block_size, num_kv_heads, head_size))
        return turboquant_packed_cache_shape(num_blocks, block_size, num_kv_heads, head_size)

    @staticmethod
    def get_scale_cache_shape(num_blocks: int, block_size: int, num_kv_heads: int) -> tuple[int, ...]:
        return turboquant_scale_cache_shape(num_blocks, block_size, num_kv_heads)

    @classmethod
    def swap_blocks(
        cls,
        src_kv_cache: list[torch.Tensor],
        dst_kv_cache: list[torch.Tensor],
        src_to_dst: torch.Tensor,
        *,
        plan: TurboQuantPlan | None = None,
    ) -> None:
        src_indices = src_to_dst[:, 0]
        dst_indices = src_to_dst[:, 1]
        adapter = TurboQuantOpsAdapter(plan=plan)
        src_views = adapter.block_major_cache_views(src_kv_cache)
        dst_views = adapter.block_major_cache_views(dst_kv_cache)
        for src_cache, dst_cache in zip(src_views, dst_views):
            dst_cache[dst_indices] = src_cache[src_indices].to(dst_cache.device)

    @classmethod
    def copy_blocks(
        cls,
        kv_caches: list[torch.Tensor],
        src_to_dists: torch.Tensor,
        *,
        plan: TurboQuantPlan | None = None,
    ) -> None:
        src_indices = src_to_dists[:, 0]
        dst_indices = src_to_dists[:, 1]
        adapter = TurboQuantOpsAdapter(plan=plan)
        for kv_cache in kv_caches:
            for cache in adapter.block_major_cache_views(kv_cache):
                cache[dst_indices] = cache[src_indices]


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


class AscendTurboQuantBackendImpl(AscendAttentionBackendImpl):
    _uses_e8: bool = False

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

        self.adapter = adapter if adapter is not None else TurboQuantOpsAdapter(plan=self.plan)
        self._uses_e8 = self.plan.ops.uses_e8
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

    def _validate_kernel_geometry(self) -> None:
        config = self.adapter.config
        if config.uses_e8:
            if self.head_size != E8_HEAD_SIZE or self.model_dtype != TURBOQUANT_KERNEL_DTYPE:
                raise ValueError(f"TurboQuant E8 requires D={E8_HEAD_SIZE} and a BF16 model")
            return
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
                f"one head's rows and writes another head's page, with every canary intact."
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
                "KV cache spec carved only two planes. The production path carves three. "
                "TODO: extend the Ascend KV cache spec so the allocator owns this plane.",
                turboquant_scale_cache_shape(num_blocks, block_size, num_kv_heads),
                TURBOQUANT_PLANES * num_blocks * num_kv_heads * block_size * 4 / 2**20,
            )
        self.scale_cache = torch.zeros(
            turboquant_scale_cache_shape(num_blocks, block_size, num_kv_heads),
            dtype=torch.float32,
            device=self.key_cache.device,
        )
        return self.scale_cache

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
        if not self._uses_e8 and ring_slot is None and self.adapter.has_kernel(TURBOQUANT_OP_RESHAPE_AND_CACHE):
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

        # Bound reference codec intermediates and E8 codebook search regardless of prompt length.
        span = E8_EVICTION_BATCH_ROWS if self._uses_e8 else PREFILL_STAGING_MAX_ROWS
        for start in range(0, len(slots), span):
            rows = slice(start, min(start + span, len(slots)))
            if self._uses_e8:
                self.adapter.write_e8_slots(
                    key[rows],
                    value[rows],
                    *cache,
                    slots[rows],
                    self.emulator,
                    workspace=getattr(metadata, "turboquant_prefill_workspace", None),
                    trusted_evictions=ring_slot is not None and key.device.type != "cpu",
                )
            elif ring_slot is not None:
                self.adapter.reshape_scatter_decode(
                    key[rows].contiguous(),
                    value[rows].contiguous(),
                    *cache,
                    slots[rows],
                    self.emulator,
                    validate_slots=False,
                )
            else:
                self.adapter.reshape_and_cache_prefill(
                    key[rows], value[rows], *cache, slots[rows], self.emulator, validate_slots=False
                )

    def _mixed_compressed_row(self, index, rows, key, value, cache, metadata):
        """Keep non-admitted rows on their original compressed representation."""
        prefix = metadata.seq_lens_list[index] - len(key)
        if self._uses_e8:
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
            )
        else:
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
            if prefix:
                old = tuple(x[0] for x in self._gather_dense_kv(metadata, 1, key.dtype, row=index, prefix=prefix))
        if not prefix:
            return key, value
        return tuple(torch.cat(pair) for pair in zip(old, (key, value)))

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
        notify_kv_cache_written()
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
        if len(cache) != (4 if self._uses_e8 else 5):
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
                    if self._uses_e8:
                        prefix = self._e8_prefix(compressed, request.e8_request, history, q.dtype)
                    else:
                        pages = -(-history // TURBOQUANT_KERNEL_BLOCK_SIZE)
                        packed = self.adapter.gather(
                            *compressed, request.tq_history_block_table[:, :pages], validate=False
                        )
                        prefix = tuple(
                            self.adapter.dequantize_cache(data[:, :history], scales[:, :history], emulator, q.dtype)[0]
                            for data, scales in (packed[:2], packed[2:])
                        )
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
                outgoing = (source[0][:count], source[1][:count])
                if self._uses_e8:
                    for begin in range(0, count, E8_EVICTION_BATCH_ROWS):
                        span = slice(begin, begin + E8_EVICTION_BATCH_ROWS)
                        self.adapter.write_e8_slots(
                            outgoing[0][span],
                            outgoing[1][span],
                            *compressed,
                            request.destinations[span],
                            emulator,
                            trusted_evictions=True,
                        )
                else:
                    self.adapter.reshape_scatter_decode(
                        outgoing[0].contiguous(),
                        outgoing[1].contiguous(),
                        *compressed,
                        request.destinations,
                        emulator,
                        validate_slots=False,
                    )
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
                if self._uses_e8 and self._standalone_e8:
                    raise RuntimeError("Missing native E8 precision decode metadata")
                history = self._hybrid_history_attention(q, compressed, request, metadata, emulator)
                recent = self._hybrid_fia_with_lse(q, *source)
                output[rows].copy_(self._merge_precision(history, recent))
        if native:
            self._precision_e8_decode(query, compressed, metadata, recent_batch, output)
        if notify:
            notify_kv_cache_written()
        output[metadata.num_actual_tokens :].zero_()
        return output

    @staticmethod
    def _merge_precision(history, recent):
        weight = torch.sigmoid(history[1].float() - recent[1].float()).unsqueeze(-1)
        return torch.lerp(recent[0].float(), history[0].float(), weight)

    def _precision_e8_decode(self, query, compressed, metadata, recent_batch, output):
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

    def _e8_prefix(self, cache, request, length, dtype, workspace=None):
        tiles = -(-length // E8_PACKET_ROWS)
        prefix = turboquant_e8.E8RequestPlan(0, 1, length, request.packet_ids[:tiles], None)
        return tuple(
            self.emulator.inverse_rotate(
                self.adapter.read_e8_packets(plane, prefix, workspace=workspace, plane=i)[:length]
            ).to(dtype)
            for i, plane in enumerate(cache)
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
        if len(kv_cache) != (4 if self._uses_e8 else 5):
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
                if self._uses_e8:
                    self.adapter.write_e8_block(
                        source_key, source_value, *compressed, demotion.destination_page, emulator
                    )
                else:
                    self.adapter.reshape_scatter_decode(
                        source_key, source_value, *compressed, demotion.slots, emulator, validate_slots=False
                    )
            rows = slice(chunk.query_start, chunk.query_end)
            write_rows = slice(chunk.write_offset, chunk.write_offset + chunk.query_end - chunk.query_start)
            hot_key[chunk.write_page, write_rows].copy_(key[rows])
            hot_value[chunk.write_page, write_rows].copy_(value[rows])

            chunk_query = query[rows]
            window = self._hybrid_window_attention(chunk_query, hot_key, hot_value, chunk)
            history = self._hybrid_history_attention(chunk_query, compressed, chunk, attn_metadata, emulator)
            context, _ = merge_attention(history, window)
            output[rows].copy_(context)

        notify_kv_cache_written()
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

        def attend(rotated, key, value):
            if isinstance(chunk, PrecisionRequest):
                rotated = rotated.to(query.dtype)
            return self._hybrid_fia_with_lse(rotated, key[:history_length], value[:history_length])

        if self._uses_e8:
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
                context, lse = attend(rotated, key, value)
            return emulator.inverse_rotate(context), lse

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
        context, lse = attend(rotated, dense_key, dense_value)
        return self.adapter.inverse_rotate(context, emulator), lse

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
            )
            notify_kv_cache_written()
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
            if swa_plan is not None and swa_plan.requests[index].apply_window:
                self._run_swa_sink_dense_prefill(query, *context, output, swa_plan, swa_plan.requests[index])
            else:
                self._prefill_rows(
                    query[rows],
                    *context,
                    output[rows],
                    causal=metadata.causal,
                    attn_mask=getattr(metadata, "attn_mask", None),
                )
        if swa_plan is not None:
            swa_plan.log_execution(block_size=plan.block_size)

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
                buffers.query.zero_()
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
            self.adapter.write_e8_slots(
                key[:tokens], value[:tokens], *kv_cache, slots[:tokens], emulator, plan.aic_capacity
            )
            notify_kv_cache_written()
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
        notify_kv_cache_written()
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
                if plan is not None:
                    self._run_swa_sink_dense_prefill(query, *context, output, plan, plan.requests[index])
                else:
                    self._prefill_rows(
                        query[rows],
                        *context,
                        output[rows],
                        causal=attn_metadata.causal,
                        attn_mask=getattr(attn_metadata, "attn_mask", None),
                    )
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
            if _stream_is_capturing() or attn_metadata.attn_state == AscendAttentionState.DecodeOnly:
                raise RuntimeError("Deferred prompts require eager prefill attention")
            self._bind_codec_constants(layer, query.device)
            return self._forward_deferred(layer.layer_name, query, key, value, kv_cache, attn_metadata, output)
        if chunks is not None or requests is not None:
            assert output is not None
            if output_scale is not None or output_block_scale is not None:
                raise NotImplementedError("TurboQuant hybrid does not support fused output quantization")
            if _stream_is_capturing():
                raise RuntimeError("TurboQuant hybrid launch planning requires eager attention")
            self._bind_codec_constants(layer, query.device)
            if requests is not None:
                return self._forward_precision(query, key, value, kv_cache, attn_metadata, output, requests)
            return self._forward_hybrid(query, key, value, kv_cache, attn_metadata, output, chunks)
        if self._uses_e8:
            assert output is not None
            if output_scale is not None or output_block_scale is not None:
                raise NotImplementedError("TurboQuant E8 does not support fused output quantization")
            if attn_metadata is None:
                return output.zero_()
            standalone_decode = (
                getattr(self, "_standalone_e8", False) and attn_metadata.attn_state == AscendAttentionState.DecodeOnly
            )
            if _stream_is_capturing() and (
                not standalone_decode or self.emulator is None or self.adapter._e8_encoder_codebook is None
            ):
                raise RuntimeError("TurboQuant E8 capture requires warmed standalone scatter and decode")
            self._bind_codec_constants(layer, query.device)
            if standalone_decode:
                return self._forward_e8_decode(query, key, value, kv_cache, attn_metadata, output)
            return self._forward_e8(query, key, value, kv_cache, attn_metadata, output)
        if attn_metadata is not None:
            if _stream_is_capturing():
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
        forward_arguments: dict[str, Any] = {
            "layer": layer,
            "query": query,
            "key": key,
            "value": value,
            "kv_cache": kv_cache,
            "attn_metadata": attn_metadata,
            "output": output,
            "output_scale": output_scale,
            "output_block_scale": output_block_scale,
        }
        if attn_metadata is None or _stream_is_capturing():
            return super().forward(**forward_arguments)
        return self.telemetry.run(super().forward, query.device.type, **forward_arguments)
