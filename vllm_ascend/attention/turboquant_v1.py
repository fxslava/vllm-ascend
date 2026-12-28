"""TurboQuant attention integration and public backend entry point.

Use AscendTurboQuantBackend.get_impl_cls() to select a concrete implementation."""

from __future__ import annotations

import torch
from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

from vllm_ascend.attention.attention_v1 import (
    AscendAttentionBackend,
    AscendAttentionMetadataBuilder,
)
from vllm_ascend.attention.turboquant.backend import AscendTurboQuantBackendImpl
from vllm_ascend.attention.turboquant.e8 import E8AttentionImpl
from vllm_ascend.attention.turboquant.lm4 import LM4AttentionImpl
from vllm_ascend.attention.turboquant.metadata import (
    AscendTurboQuantMetadata,
    AscendTurboQuantMetadataBuilder,
    TurboQuantQueryLayout,
)
from vllm_ascend.attention.turboquant.ops import (
    TurboQuantOpsAdapter,
    load_turboquant_extension,
    turboquant_decode_graph_supported,
)
from vllm_ascend.attention.turboquant_telemetry import (
    TURBOQUANT_PROFILE_ENV,
    TURBOQUANT_PROFILE_NOTICE,
    TURBOQUANT_PROFILE_TRACE_DIR,
    turboquant_profile_enabled,
)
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
    TURBOQUANT_H16_ORDER,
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
    turboquant_tiling_upper_bound_words,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant.ingestion import (
    TurboQuantStripPlan,
    TurboQuantStripRun,
    turboquant_plan_strip_ingestion,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant.layout import (
    E8_BLOCK_SIZES,
    TURBOQUANT_KEY_PLANE,
    TURBOQUANT_PACK_FACTOR,
    TURBOQUANT_PLANES,
    TURBOQUANT_VALUE_PLANE,
    e8_cache_shape,
    turboquant_packed_cache_shape,
    turboquant_scale_cache_shape,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant.plan import TurboQuantPlan, resolve_plan

__all__ = [
    "TURBOQUANT_PROFILE_ENV",
    "TURBOQUANT_PROFILE_TRACE_DIR",
    "TURBOQUANT_PROFILE_NOTICE",
    "turboquant_profile_enabled",
    "E8AttentionImpl",
    "LM4AttentionImpl",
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
    "TURBOQUANT_DEFAULT_NAMESPACE",
    "TURBOQUANT_FIA_DUMMY_KV_LEN",
    "TURBOQUANT_H16_ORDER",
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


@register_backend(AttentionBackendEnum.TURBOQUANT)
class AscendTurboQuantBackend(AscendAttentionBackend):
    accept_output_buffer: bool = True

    @staticmethod
    def get_name() -> str:
        return "TURBOQUANT"

    @staticmethod
    def get_impl_cls(*, plan: TurboQuantPlan | None = None) -> type[AscendTurboQuantBackendImpl]:
        """Resolve the implementation from the same engine snapshot as the cache spec."""
        return E8AttentionImpl if (plan or resolve_plan(None)).ops.uses_e8 else LM4AttentionImpl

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
