# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable
from dataclasses import dataclass, fields, replace

import torch
from typing_extensions import Self
from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheGroupSpec,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry

from vllm_ascend.attention.turboquant_hybrid_cache import SWA_SINK_BF16_BLOCKS, SWA_SINK_BLOCK_SIZE
from vllm_ascend.attention.turboquant_layout import (
    E8_LABEL_ROW_BYTES,
    E8_MAX_BLOCK_SIZE,
    E8_PACK_FACTOR,
    E8_PACKET_ROWS,
    TURBOQUANT_E8_QUANT_MODE,
    TURBOQUANT_GM_BURST_BYTES,
    TURBOQUANT_PACK_FACTOR,
    TURBOQUANT_PLANES,
    TURBOQUANT_SCALE_DTYPE,
    e8_packed_plane_bytes,
    turboquant_packed_bytes,
    turboquant_packed_plane_bytes,
    turboquant_scale_plane_bytes,
)


def get_kv_cache_compression_ratio(kv_cache_spec: KVCacheSpec) -> int:
    """Return the MLA compression ratio across vLLM cache-spec APIs."""
    return kv_cache_spec.tokens_per_state


def get_storage_block_size(kv_cache_spec: KVCacheSpec) -> int:
    """Return the physical token rows represented by one scheduler block."""
    if isinstance(kv_cache_spec, UniformTypeKVCacheSpecs):
        storage_block_sizes = {get_storage_block_size(spec) for spec in kv_cache_spec.kv_cache_specs.values()}
        assert len(storage_block_sizes) == 1, "All specs in one KV cache group must use the same storage block size."
        return storage_block_sizes.pop()
    # vLLM #53906 added an optional MLA storage-view override. It is not
    # Ascend's derived number of physical rows per logical block.
    if isinstance(kv_cache_spec, AscendMLAAttentionSpec):
        return kv_cache_spec.block_size // kv_cache_spec.tokens_per_state
    if isinstance(kv_cache_spec, MLAAttentionSpec):
        storage_block_size = kv_cache_spec.storage_block_size
        return kv_cache_spec.block_size if storage_block_size is None else storage_block_size
    return getattr(kv_cache_spec, "storage_block_size", kv_cache_spec.block_size)


def is_circular_kv_cache_spec(kv_cache_spec: KVCacheSpec) -> bool:
    """Resolve the fixed-block addressing capability through grouped specs."""
    if isinstance(kv_cache_spec, UniformTypeKVCacheSpecs):
        specs = tuple(kv_cache_spec.kv_cache_specs.values())
        return bool(specs) and all(is_circular_kv_cache_spec(spec) for spec in specs)
    return isinstance(kv_cache_spec, CircularBufferSpec) or getattr(kv_cache_spec, "is_circular", False)


def is_prefix_cacheable(kv_cache_spec: KVCacheSpec) -> bool:
    """Resolve cacheability through uniform wrappers.

    ``prefix_cacheable`` is the upstream API on the lanes that define it; the
    release lane predates it, so an unset attribute means cacheable.
    """
    if isinstance(kv_cache_spec, UniformTypeKVCacheSpecs):
        return all(is_prefix_cacheable(spec) for spec in kv_cache_spec.kv_cache_specs.values())
    return bool(getattr(kv_cache_spec, "prefix_cacheable", True)) and bool(
        getattr(kv_cache_spec, "participates_in_prefix_caching", True)
    )


def requires_padded_page_layout(kv_cache_specs: Iterable[KVCacheSpec]) -> bool:
    """Whether state caches advance by a padded page size shared with attention.

    Ascend mixed pools can bind one physical page to both an attention cache and a
    recurrent state cache. The attention side of such a pool is addressed by an explicit
    physical block stride (``indexes_kv_by_block_stride``) and the state caches are
    padded to that same page size, so every view over the shared page has to advance by
    the padded page size: otherwise a state update for one scheduler block ID would land
    in the pages owned by another block ID.

    The capability belongs to the pool rather than to a single spec, because hybrid
    models also pad Mamba pages through ``cache_config.mamba_page_size_padded`` while
    keeping the packed contiguous state layout, so padding alone does not require this
    layout.
    """
    specs = list(kv_cache_specs)
    state_specs = [spec for spec in specs if isinstance(spec, MambaSpec)]
    if not state_specs:
        return False
    if not any(getattr(spec, "page_size_padded", None) is not None for spec in state_specs):
        return False
    return any(getattr(spec, "indexes_kv_by_block_stride", False) for spec in specs)


def supports_component_major_mla_pd(vllm_config: VllmConfig) -> bool:
    """Whether PD transfer can preserve a component-major MLA cache layout.

    A component-major MLA page packs NoPE and RoPE into one physical slot:
    ``[all NoPE][all RoPE][padding]``.  MooncakeV2 pull connectors transfer
    that page as one raw block when the published base address, block length,
    and block stride describe the complete slot.  Other connectors still use
    the legacy separate NoPE/RoPE protocol.

    Without PD, local layout selection is unrestricted. With supported PD,
    both endpoints must agree on the page layout: raw transfers carry no
    metadata distinguishing component-major from token-fused FlashMLA pages.
    This helper identifies connector support, not cross-endpoint agreement.
    """
    kv_transfer_config = vllm_config.kv_transfer_config
    if kv_transfer_config is None:
        return True

    # Connectors loaded through a custom module path are not identified by the
    # registry name, so conservatively fall back to the legacy layout.
    if getattr(kv_transfer_config, "kv_connector_module_path", None) is not None:
        return False

    return getattr(kv_transfer_config, "kv_connector", None) in {
        "MooncakeConnectorV2",
        "MooncakePullConnector",
    }


@dataclass(frozen=True, kw_only=True)
class AscendMLAAttentionSpec(MLAAttentionSpec):
    """MLA cache spec with Ascend-specific layout metadata.

    For SFA, this spec describes only the main MLA cache. The indexer K
    tensor, its quantization scale, and DCP replication are described by a
    separate :class:`AscendSFAIndexerCacheSpec`.
    """

    # Per-rank query heads used by FlashMLA layout selection. Auxiliary MLA
    # caches without query heads use the one-latent-head cache contract.
    num_heads: int = 1
    scale_dim: int = 0
    scale_dtype: torch.dtype = torch.int8
    # Sparse C8 changes the main cache into one packed byte tensor. Keep that
    # main-cache property here; indexer-specific C8 properties belong to the
    # indexer spec.
    cache_sparse_sfa_c8: bool = False
    cache_sparse_sfa_turboquant: bool = False
    store_on_host: bool = False
    # Ascend kernels consume padded pages through an explicit physical block
    # stride. vLLM main removed this field from AttentionSpec, but it remains
    # part of the Ascend runner/backend contract.
    indexes_kv_by_block_stride: bool = False

    @property
    def uses_packed_sfa_main_cache(self) -> bool:
        """Whether the SFA main cache is stored in one packed tensor."""
        return self.cache_sparse_sfa_c8 or self.cache_sparse_sfa_turboquant

    @property
    def supports_single_raw_backing(self) -> bool:
        """Whether this geometry can be exposed from one raw MLA backing."""
        return (
            get_kv_cache_compression_ratio(self) == 1
            and self.model_version is None
            and not self.indexes_kv_by_block_stride
            and not self.cache_sparse_sfa_c8
        )

    @property
    def real_page_size_bytes(self) -> int:
        return (
            get_storage_block_size(self)
            * self.num_kv_heads
            * (self.head_size * get_dtype_size(self.dtype) + self.scale_dim * get_dtype_size(self.scale_dtype))
        )

    @property
    def unpadded_page_size_bytes(self) -> int:
        return self.real_page_size_bytes

    @classmethod
    def merge(cls, specs: list[Self]) -> Self:
        # Uniformity probes may include indexer specs, which share the upstream
        # MLA base class but do not have the main cache's layout metadata.
        assert all(isinstance(spec, AscendMLAAttentionSpec) for spec in specs), (
            "All attention layers in the same KV cache group must be AscendMLAAttentionSpec."
        )
        ascend_layouts = {
            (
                spec.scale_dim,
                spec.num_heads,
                spec.scale_dtype,
                spec.cache_sparse_sfa_c8,
                spec.cache_sparse_sfa_turboquant,
                spec.store_on_host,
                spec.alignment,
                get_kv_cache_compression_ratio(spec),
                spec.indexes_kv_by_block_stride,
            )
            for spec in specs
        }
        assert len(ascend_layouts) == 1, (
            "All attention layers in the same KV cache group must use the same Ascend KV cache layout."
        )
        non_causal_multi_token_decode_set = set(spec.non_causal_multi_token_decode for spec in specs)
        assert len(non_causal_multi_token_decode_set) == 1, (
            "Causal target layers and non-causal multi-token draft layers must use separate KV cache groups."
        )
        first_spec = specs[0]
        merged = super().merge(specs)
        return replace(
            merged,
            scale_dim=first_spec.scale_dim,
            num_heads=first_spec.num_heads,
            scale_dtype=first_spec.scale_dtype,
            alignment=first_spec.alignment,
            cache_sparse_sfa_c8=first_spec.cache_sparse_sfa_c8,
            cache_sparse_sfa_turboquant=first_spec.cache_sparse_sfa_turboquant,
            store_on_host=first_spec.store_on_host,
            indexes_kv_by_block_stride=first_spec.indexes_kv_by_block_stride,
        )

    def max_memory_usage_bytes(self, vllm_config: VllmConfig) -> int:
        max_model_len = vllm_config.model_config.max_model_len
        dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size
        # Note(hc): each dcp rank only need save
        # (max_model_len//dcp_world_size) tokens locally.
        if dcp_world_size > 1:
            max_model_len = cdiv(max_model_len, dcp_world_size)
        return cdiv(max_model_len, self.block_size) * self.page_size_bytes


@dataclass(frozen=True, kw_only=True)
class AscendSFAIndexerCacheSpec(MLAAttentionSpec):
    """KV cache spec for SFA indexer K/scale cache.

    The scheduler should treat this as a full-attention-compatible cache so it
    can share block ids with the MLA cache in the same UniformType group. The
    model runner still allocates it as an independent physical cache tensor.
    """

    scale_dim: int = 0
    scale_dtype: torch.dtype = torch.int8
    cache_sparse_li_c8: bool = False
    cache_sparse_li_c4: bool = False
    cache_dtype_str: str | None = None
    sfa_dcp_replicated_indexer_size: int = 1

    @property
    def page_size_bytes(self) -> int:
        return self.real_page_size_bytes

    @property
    def real_page_size_bytes(self) -> int:
        num_heads_per_page = self.block_size * self.num_kv_heads
        return (
            self.sfa_dcp_replicated_indexer_size
            * num_heads_per_page
            * (self.head_size * get_dtype_size(self.dtype) + self.scale_dim * get_dtype_size(self.scale_dtype))
        )

    @classmethod
    def merge(cls, specs: list[Self]) -> Self:
        assert all(isinstance(spec, AscendSFAIndexerCacheSpec) for spec in specs), (
            "All attention layers in the same KV cache group must be AscendSFAIndexerCacheSpec."
        )
        cache_dtype_str_set = set(spec.cache_dtype_str for spec in specs)
        dtype_set = set(spec.dtype for spec in specs)
        scale_dim_set = set(spec.scale_dim for spec in specs)
        scale_dtype_set = set(spec.scale_dtype for spec in specs)
        cache_sparse_li_c8_set = set(spec.cache_sparse_li_c8 for spec in specs)
        cache_sparse_li_c4_set = set(spec.cache_sparse_li_c4 for spec in specs)
        sfa_dcp_replicated_indexer_size_set = set(spec.sfa_dcp_replicated_indexer_size for spec in specs)
        assert (
            len(cache_dtype_str_set) == 1
            and len(dtype_set) == 1
            and len(scale_dim_set) == 1
            and len(scale_dtype_set) == 1
            and len(cache_sparse_li_c8_set) == 1
            and len(cache_sparse_li_c4_set) == 1
            and len(sfa_dcp_replicated_indexer_size_set) == 1
        ), (
            "All SFA indexer cache layers in the same KV cache group must use "
            "the same dtype, scale layout, quantization method, LI quant flags "
            "and DCP replication size."
        )
        return cls(
            block_size=specs[0].block_size,
            num_kv_heads=specs[0].num_kv_heads,
            head_size=specs[0].head_size,
            dtype=dtype_set.pop(),
            cache_dtype_str=cache_dtype_str_set.pop(),
            scale_dim=scale_dim_set.pop(),
            scale_dtype=scale_dtype_set.pop(),
            cache_sparse_li_c8=cache_sparse_li_c8_set.pop(),
            cache_sparse_li_c4=cache_sparse_li_c4_set.pop(),
            sfa_dcp_replicated_indexer_size=sfa_dcp_replicated_indexer_size_set.pop(),
        )


@dataclass(frozen=True, kw_only=True)
class AscendSlidingWindowMLASpec(SlidingWindowMLASpec):
    """Sliding window attention with MLA cache format."""

    cache_dtype_str: str | None = None
    # DeepseekV4-only: see MLAAttentionSpec.model_version.
    alignment: int | None = None  # Default to None for no padding.
    compress_ratio: int = 1
    model_version: str | None = None
    indexes_kv_by_block_stride: bool = False

    def __post_init__(self):
        pass

    @property
    def storage_block_size(self) -> int:
        return self.block_size // self.compress_ratio

    @property
    def real_page_size_bytes(self) -> int:
        return self.storage_block_size * self.num_kv_heads * self.head_size * get_dtype_size(self.dtype)

    @classmethod
    def merge(cls, specs: list[Self]) -> Self:
        assert all(isinstance(spec, AscendSlidingWindowMLASpec) for spec in specs), (
            "All attention layers in the same KV cache group must be AscendSlidingWindowMLASpec."
        )
        cache_dtype_str_set = set(spec.cache_dtype_str for spec in specs)
        compress_ratio_set = set(spec.compress_ratio for spec in specs)
        model_version_set = set(spec.model_version for spec in specs)
        sliding_window_set = set(spec.sliding_window for spec in specs)
        assert (
            len(cache_dtype_str_set) == 1
            and len(compress_ratio_set) == 1
            and len(model_version_set) == 1
            and len(sliding_window_set) == 1
        ), (
            "All attention layers in the same KV cache group must use the same "
            "quantization method, compress ratio, model version and sliding "
            "window size."
        )
        return cls(
            block_size=specs[0].block_size,
            num_kv_heads=specs[0].num_kv_heads,
            head_size=specs[0].head_size,
            dtype=specs[0].dtype,
            page_size_padded=specs[0].page_size_padded,
            sliding_window=sliding_window_set.pop(),
            cache_dtype_str=cache_dtype_str_set.pop(),
            compress_ratio=compress_ratio_set.pop(),
            model_version=model_version_set.pop(),
        )


@dataclass(frozen=True, kw_only=True)
class AscendIndexerKPoolTailSpec(SlidingWindowSpec):
    """One fixed FP32 ``[ring_capacity, 2 * head_size]`` page per request.

    ``block_size`` is the physical ring capacity; ``compress_ratio`` defines
    pool boundaries independently. The dedicated manager never slides or grows.
    """

    compress_ratio: int
    model_version: str = "glm5_next"
    cache_role: str = "indexer_tail"
    indexes_kv_by_block_stride: bool = True

    @property
    def is_circular(self) -> bool:
        return True

    @property
    def prefix_cacheable(self) -> bool:
        return False

    @property
    def unpadded_page_size_bytes(self) -> int:
        # The tail stores a fixed K/gate pair; the parent handles page padding.
        return 2 * self.block_size * self.head_size * get_dtype_size(self.dtype)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.dtype != torch.float32:
            raise ValueError(f"Indexer K-pool tail must use FP32, got {self.dtype}.")
        if self.num_kv_heads != 1 or self.head_size <= 0:
            raise ValueError("Indexer K-pool tail requires one K/gate pair with positive head size.")
        if self.compress_ratio <= 1 or self.block_size < self.compress_ratio:
            raise ValueError("Tail ring capacity must be at least the compression ratio, which must exceed one.")
        if self.sliding_window != self.compress_ratio:
            raise ValueError("Tail sliding_window describes the logical pool size and must equal compress_ratio.")

    @classmethod
    def merge(cls, specs: list[Self]) -> Self:
        assert all(isinstance(spec, cls) for spec in specs)
        return super().merge(specs)

    def max_memory_usage_bytes(self, vllm_config: VllmConfig) -> int:
        del vllm_config
        return self.page_size_bytes

    def max_admission_blocks_per_request(self, max_in_flight_tokens: int, max_model_len: int) -> int:
        return 1

    def max_num_blocks_per_req(self, vllm_config: VllmConfig, max_len: int) -> int:
        return 1

    def is_uniform_with_collection(self, kv_cache_specs: dict[str, KVCacheSpec]) -> bool:
        return all(
            isinstance(spec, AscendIndexerKPoolTailSpec)
            and spec.block_size == self.block_size
            and spec.compress_ratio == self.compress_ratio
            for spec in kv_cache_specs.values()
        )


@dataclass(frozen=True, kw_only=True)
class AscendTurboQuantAttentionSpec(FullAttentionSpec):
    """Full-attention cache spec for the TurboQuant KV cache.

    The stock :class:`FullAttentionSpec` sizes a page from the *unpacked* head
    size and the model dtype, which over-allocates this layout roughly fourfold
    and leaves the 4-bit cache with no capacity gain at all. It also has no
    concept of the fp32 scale plane, so the scales ended up in a side allocation
    that the block allocator could not see (the backend's own fallback, see
    ``AscendTurboQuantBackendImpl._ensure_scale_cache``).

    A native INT4 page holds three things:

    * the packed key plane, ``block_size * num_kv_heads * head_size/2`` INT8,
    * the packed value plane, the same again,
    * the fp32 scale plane, ``2 * num_kv_heads * block_size`` floats.

    An E8 page holds two planes of 4,352-byte packets per KV head and 64-token
    tile. Each packet contains its own FP32 row scales.

    The arithmetic itself lives in
    :mod:`vllm_ascend.attention.turboquant_layout` so the page this spec asks
    the allocator for and the bytes the backend writes into it are the same
    numbers. The type is what the runner recognizes: a layer described by this
    spec gets the packet or three-plane carve
    (:meth:`NPUModelRunner._carve_turboquant_planes`) rather than the dense
    K/V split or the hybrid flat buffer, which is how a TurboQuant layer stays
    out of a Gated DeltaNet model's shared layout.

    Sink/tail mode charges fixed BF16 storage separately from scheduler pages.
    For attention/Mamba models the scheduler can still require padding each
    compressed history page to the common recurrent page size.
    """

    # Declared defaults of the shared layout contract, so a group merge can
    # assert that two layers pack alike; pinned against turboquant_layout by
    # tests/ut/worker/test_turboquant_hybrid_alloc.py.
    pack_factor: int = TURBOQUANT_PACK_FACTOR
    num_planes: int = TURBOQUANT_PLANES
    scale_dtype: torch.dtype = TURBOQUANT_SCALE_DTYPE
    quant_mode: int = 0
    uses_swa_sink: bool = False
    swa_sink_checkpoint_pages: int = 0
    precision_window: int = 0

    @property
    def uses_e8(self) -> bool:
        return self.quant_mode == TURBOQUANT_E8_QUANT_MODE

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.quant_mode not in (0, 1, TURBOQUANT_E8_QUANT_MODE):
            raise ValueError(f"Invalid TurboQuant quant_mode={self.quant_mode!r}")
        pack_factor = E8_PACK_FACTOR if self.uses_e8 else TURBOQUANT_PACK_FACTOR
        if not isinstance(self.pack_factor, int) or self.pack_factor != pack_factor:
            raise ValueError(f"TurboQuant requires pack_factor={pack_factor}, got {self.pack_factor!r}")
        if not isinstance(self.num_planes, int) or self.num_planes != TURBOQUANT_PLANES:
            raise ValueError(f"TurboQuant requires num_planes={TURBOQUANT_PLANES}, got {self.num_planes!r}")
        if self.scale_dtype is not TURBOQUANT_SCALE_DTYPE:
            raise ValueError(f"TurboQuant requires scale_dtype={TURBOQUANT_SCALE_DTYPE}, got {self.scale_dtype!r}")
        if self.precision_window and (
            self.precision_window < 0 or not self.uses_swa_sink or self.swa_sink_checkpoint_pages
        ):
            raise ValueError("Precision windows require private exact slots without sink checkpoints")
        allowed_dtypes = (
            (torch.bfloat16, torch.float16) if self.precision_window and not self.uses_e8 else (torch.bfloat16,)
        )
        if self.uses_swa_sink:
            if self.dtype not in allowed_dtypes or self.head_size_v != self.head_size:
                raise ValueError("TurboQuant exact caching requires compatible floating K/V sizes")
            if self.uses_e8 and self.precision_window:
                block = self.block_size
                if not E8_PACKET_ROWS <= block <= E8_MAX_BLOCK_SIZE or block & (block - 1):
                    raise ValueError("E8 precision requires a power-of-two block size from 64 to 1024")
            elif self.block_size != SWA_SINK_BLOCK_SIZE:
                raise ValueError("TurboQuant exact caching requires 128-token blocks")
        if self.swa_sink_checkpoint_pages < 0 or (self.swa_sink_checkpoint_pages and not self.uses_swa_sink):
            raise ValueError("TurboQuant sink checkpoints require a sink/tail cache")
        if self.uses_e8:
            e8_packed_plane_bytes(self.block_size, self.num_kv_heads, self.head_size)
            if self.head_size_v != self.head_size:
                raise ValueError("TurboQuant E8 needs matching K/V head sizes")

    @property
    def packed_bytes(self) -> int:
        """Bytes one (token, head) of one packed plane occupies."""
        return E8_LABEL_ROW_BYTES if self.uses_e8 else turboquant_packed_bytes(self.head_size)

    @property
    def packed_plane_bytes(self) -> int:
        """Bytes one page of one packed plane occupies."""
        if self.uses_e8:
            return e8_packed_plane_bytes(self.block_size, self.num_kv_heads, self.head_size)
        return turboquant_packed_plane_bytes(self.block_size, self.num_kv_heads, self.head_size)

    @property
    def payload_bytes(self) -> int:
        """Bytes of packed key and value in one page."""
        return self.num_planes * self.packed_plane_bytes

    @property
    def scale_plane_bytes(self) -> int:
        """Bytes of fp32 scale plane in one page."""
        return 0 if self.uses_e8 else turboquant_scale_plane_bytes(self.block_size, self.num_kv_heads)

    @property
    def scale_plane_floats(self) -> int:
        """FP32 scale values in one page, including both K and V."""
        return self.scale_plane_bytes // get_dtype_size(TURBOQUANT_SCALE_DTYPE)

    def swa_sink_reserve_bytes(self, max_num_reqs: int) -> int:
        """Worker KV budget reserved before sizing the scheduler's compressed pages."""
        if not self.uses_swa_sink:
            return 0
        if self.precision_window:
            return (
                2
                * max_num_reqs
                * self.precision_window
                * self.num_kv_heads
                * self.head_size
                * get_dtype_size(self.dtype)
            )
        num_pages = SWA_SINK_BF16_BLOCKS * max_num_reqs + self.swa_sink_checkpoint_pages
        return 2 * num_pages * self.block_size * self.num_kv_heads * self.head_size * get_dtype_size(torch.bfloat16)

    @property
    def real_page_size_bytes(self) -> int:
        return self.payload_bytes + self.scale_plane_bytes

    @property
    def physical_page_size_bytes(self) -> int:
        """A private E8 packet allocation does not need the planner's hybrid padding."""
        return self.real_page_size_bytes if self.uses_e8 and self.precision_window else self.page_size_bytes

    @property
    def unpadded_page_size_bytes(self) -> int:
        # FullAttentionSpec would size the page from the unpacked head size and
        # add a second scale budget for a per-token-head quant mode. Both planes
        # and the scales are already counted here, and ``page_size_bytes``
        # applies ``page_size_padded`` on top of this number.
        return self.real_page_size_bytes

    @classmethod
    def merge(cls, specs: list[Self]) -> Self:
        assert all(isinstance(spec, AscendTurboQuantAttentionSpec) for spec in specs), (
            "All attention layers in the same KV cache group must be AscendTurboQuantAttentionSpec."
        )
        first = specs[0]
        assert all(
            (
                spec.pack_factor,
                spec.num_planes,
                spec.scale_dtype,
                spec.quant_mode,
                spec.uses_swa_sink,
                spec.swa_sink_checkpoint_pages,
                spec.precision_window,
            )
            == (
                first.pack_factor,
                first.num_planes,
                first.scale_dtype,
                first.quant_mode,
                first.uses_swa_sink,
                first.swa_sink_checkpoint_pages,
                first.precision_window,
            )
            for spec in specs
        ), "All TurboQuant layers in the same KV cache group must use the same packing."
        merged = super().merge(specs)
        return replace(
            merged,
            pack_factor=first.pack_factor,
            num_planes=first.num_planes,
            scale_dtype=first.scale_dtype,
            quant_mode=first.quant_mode,
            uses_swa_sink=first.uses_swa_sink,
            swa_sink_checkpoint_pages=first.swa_sink_checkpoint_pages,
            precision_window=first.precision_window,
        )


@dataclass(frozen=True)
class E8MambaPool:
    """Recurrent portion of a compact, group-overlaid hybrid block pool."""

    layer_indices: dict[str, int]
    page_size_bytes: int

    @property
    def bytes_per_block(self) -> int:
        return (max(self.layer_indices.values()) + 1) * self.page_size_bytes


def get_e8_mamba_pool(config: VllmConfig, groups: list[KVCacheGroupSpec]) -> E8MambaPool | None:
    """Use the same physical page geometry in budget calculation and allocation.

    The scheduler owns a single ID space. Mamba groups can overlay the same
    layer ordinal because each ID belongs to one group at a time. E8 planes
    must remain private since their storage order does not preserve that stride.
    """
    indices = {}
    state = None
    has_e8 = False
    for group in groups:
        spec = group.kv_cache_spec
        if type(spec) is MambaSpec:
            if state is not None and spec != state:
                return None
            state = spec
            indices.update((name, i) for i, name in enumerate(group.layer_names))
        elif isinstance(spec, AscendTurboQuantAttentionSpec) and spec.uses_e8 and spec.precision_window:
            has_e8 = True
        else:
            return None
    if not has_e8 or not indices or state is None or config.kv_transfer_config is not None:
        return None
    layout = config.cache_config.get_resolved_kv_cache_layout()
    if not (layout.is_layer_compact and layout.is_block_compact):
        return None
    # State views use byte strides. Keep every page burst-aligned even when
    # the last state component is shorter than a burst.
    stride = cdiv(state.real_page_size_bytes, TURBOQUANT_GM_BURST_BYTES) * TURBOQUANT_GM_BURST_BYTES
    return E8MambaPool(indices, stride)


def turboquant_cache_spec(
    spec: FullAttentionSpec,
    *,
    page_size_padded: int | None = None,
    quant_mode: int = 0,
    uses_swa_sink: bool = False,
    swa_sink_checkpoint_pages: int = 0,
    precision_window: int = 0,
) -> AscendTurboQuantAttentionSpec:
    """Re-describe a dense full-attention layer for the configured TurboQuant cache.

    Every field of the source spec is carried over, so the layer keeps its block
    size, head counts, dtype and scheduler-visible attributes and only its page
    budget changes. ``page_size_padded`` pads the page back up to a larger common
    size, which a hybrid model needs: see
    :meth:`NPUModelRunner._as_turboquant_spec` for why.
    """
    spec_fields = {field.name: getattr(spec, field.name) for field in fields(spec) if field.init}
    spec_fields["quant_mode"] = quant_mode
    spec_fields["pack_factor"] = E8_PACK_FACTOR if quant_mode == TURBOQUANT_E8_QUANT_MODE else TURBOQUANT_PACK_FACTOR
    spec_fields["precision_window"] = precision_window
    spec_fields["uses_swa_sink"] = uses_swa_sink
    spec_fields["swa_sink_checkpoint_pages"] = swa_sink_checkpoint_pages
    converted = AscendTurboQuantAttentionSpec(**spec_fields)
    if page_size_padded is not None:
        if page_size_padded < converted.real_page_size_bytes:
            raise ValueError(
                f"a TurboQuant page padded to {page_size_padded} bytes is smaller than its "
                f"{converted.real_page_size_bytes}-byte payload"
            )
        if page_size_padded % TURBOQUANT_GM_BURST_BYTES:
            raise ValueError(
                f"a TurboQuant page padded to {page_size_padded} bytes is not a whole number of "
                f"{TURBOQUANT_GM_BURST_BYTES}-byte GM bursts"
            )
        converted = replace(converted, page_size_padded=page_size_padded)
    return converted


@dataclass(frozen=True, kw_only=True)
class AscendCircularBufferSpec(CircularBufferSpec):
    """Circular state whose physical pages participate in Ascend KV zeroing."""

    def is_uniform_with_collection(self, kv_cache_specs: dict[str, KVCacheSpec]) -> bool:
        return all(isinstance(spec, AscendCircularBufferSpec) for spec in kv_cache_specs.values())


def register_ascend_kv_cache_specs() -> None:
    from vllm_ascend.core.single_type_kv_cache_manager import (
        AscendCircularBufferManager,
        AscendTurboQuantAttentionManager,
    )
    from vllm_ascend.models.glm5next.kv_cache import KpoolTailManager

    KVCacheSpecRegistry.register(
        kvcache_spec_cls=AscendCircularBufferSpec,
        manager_class=AscendCircularBufferManager,
        uniform_type_base_spec=AscendCircularBufferSpec,
    )

    KVCacheSpecRegistry.register(
        kvcache_spec_cls=AscendMLAAttentionSpec,
        manager_class=FullAttentionManager,
        uniform_type_base_spec=FullAttentionSpec,
    )
    KVCacheSpecRegistry.register(
        kvcache_spec_cls=AscendSFAIndexerCacheSpec,
        manager_class=FullAttentionManager,
        uniform_type_base_spec=FullAttentionSpec,
    )
    KVCacheSpecRegistry.register(
        kvcache_spec_cls=AscendSlidingWindowMLASpec,
        manager_class=SlidingWindowManager,
        uniform_type_base_spec=SlidingWindowMLASpec,
    )

    KVCacheSpecRegistry.register(
        kvcache_spec_cls=AscendIndexerKPoolTailSpec,
        manager_class=KpoolTailManager,
        uniform_type_base_spec=AscendIndexerKPoolTailSpec,
    )

    KVCacheSpecRegistry.register(
        kvcache_spec_cls=AscendTurboQuantAttentionSpec,
        manager_class=AscendTurboQuantAttentionManager,
        uniform_type_base_spec=FullAttentionSpec,
    )
