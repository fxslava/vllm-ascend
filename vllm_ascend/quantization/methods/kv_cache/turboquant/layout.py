"""Byte layout of the TurboQuant three-plane KV cache page.

One page of the TurboQuant cache holds three things, and exactly one module
describes all three so they cannot drift apart:

* the packed key plane, ``block_size * num_kv_heads * head_size/2`` INT8,
* the packed value plane, the same again,
* the fp32 scale plane, ``2 * num_kv_heads * block_size`` floats --- one scale
  per (plane, head, token). The reference layout is plane-major; NZ ingress
  stores slot-major K/V head records in the same nominal allocation shape.

Three consumers share it: the KV cache spec
(:class:`vllm_ascend.core.kv_cache_interface.AscendTurboQuantAttentionSpec`)
budgets a page from it, the model runner carves and views the planes with it,
and the backend (:mod:`vllm_ascend.attention.turboquant_v1`) writes the
bytes it describes. A page budget that disagreed with the bytes written is
silent corruption rather than an error, which is why the arithmetic lives here
once.

No backend or vLLM imports are required for page sizing.
"""

import math
from dataclasses import dataclass
from typing import Any, Final

import torch

from vllm_ascend.quantization.methods.kv_cache.turboquant.hybrid_cache import SWA_SINK_BF16_BLOCKS, SWA_SINK_BLOCK_SIZE

TURBOQUANT_PACK_FACTOR: Final[int] = 2

TURBOQUANT_PLANES: Final[int] = 2
TURBOQUANT_KEY_PLANE: Final[int] = 0
TURBOQUANT_VALUE_PLANE: Final[int] = 1

TURBOQUANT_GROUP: Final[int] = 32

TURBOQUANT_GM_BURST_BYTES: Final[int] = 32

TURBOQUANT_ENABLE_ENV: Final[str] = "ENABLE_TURBOQUANT"

TURBOQUANT_SCALE_DTYPE: Final[torch.dtype] = torch.float32
TURBOQUANT_SCALE_DTYPE_SIZE: Final[int] = 4
TURBOQUANT_E8_QUANT_MODE: Final[int] = 2
E8_HEAD_SIZE: Final[int] = 256
E8_PACKET_ROWS: Final[int] = 64
E8_MAX_BLOCK_SIZE: Final[int] = 1024
E8_BLOCK_SIZES: Final = tuple(1 << n for n in range(E8_PACKET_ROWS.bit_length() - 1, E8_MAX_BLOCK_SIZE.bit_length()))
E8_PACK_FACTOR: Final[int] = 4
E8_LABELS_PER_ROW: Final[int] = E8_HEAD_SIZE // 8
E8_LABEL_ROW_BYTES: Final[int] = E8_LABELS_PER_ROW * 2
E8_SCALE_OFFSET: Final[int] = E8_PACKET_ROWS * E8_LABEL_ROW_BYTES
E8_PACKET_BYTES: Final[int] = E8_SCALE_OFFSET + E8_PACKET_ROWS * TURBOQUANT_SCALE_DTYPE_SIZE


def e8_cache_shape(num_blocks: int, block_size: int, num_kv_heads: int, head_size: int) -> tuple[int, ...]:
    """One E8 plane in physical block, 64-token tile, KV head, byte order."""
    if block_size not in E8_BLOCK_SIZES:
        raise ValueError(f"TurboQuant E8 requires a block size in {E8_BLOCK_SIZES}")
    if head_size != E8_HEAD_SIZE or num_kv_heads <= 0:
        raise ValueError(f"TurboQuant E8 requires D={E8_HEAD_SIZE} and positive KV heads")
    return (num_blocks, block_size // E8_PACKET_ROWS, num_kv_heads, E8_PACKET_BYTES)


def e8_packed_plane_bytes(block_size: int, num_kv_heads: int, head_size: int) -> int:
    _, tiles, heads, packet_bytes = e8_cache_shape(1, block_size, num_kv_heads, head_size)
    return tiles * heads * packet_bytes


def turboquant_packed_bytes(head_size: int) -> int:
    """Bytes one (token, head) of one packed plane occupies."""
    if head_size <= 0 or head_size % TURBOQUANT_GROUP:
        raise ValueError(f"TurboQuant needs head_size to be a positive multiple of {TURBOQUANT_GROUP}, got {head_size}")
    return head_size // TURBOQUANT_PACK_FACTOR


def turboquant_packed_plane_bytes(block_size: int, num_kv_heads: int, head_size: int) -> int:
    """Bytes one page of one packed plane occupies."""
    return block_size * num_kv_heads * turboquant_packed_bytes(head_size)


def turboquant_scale_plane_bytes(block_size: int, num_kv_heads: int) -> int:
    """Bytes one page of the fp32 scale plane occupies (both K and V scales)."""
    return TURBOQUANT_PLANES * num_kv_heads * block_size * TURBOQUANT_SCALE_DTYPE_SIZE


def turboquant_page_size_bytes(block_size: int, num_kv_heads: int, head_size: int) -> int:
    """Bytes one TurboQuant page occupies: both packed planes and the scales."""
    return TURBOQUANT_PLANES * turboquant_packed_plane_bytes(
        block_size, num_kv_heads, head_size
    ) + turboquant_scale_plane_bytes(block_size, num_kv_heads)


def turboquant_packed_cache_shape(
    num_blocks: int,
    block_size: int,
    num_kv_heads: int,
    head_size: int,
) -> tuple[int, ...]:
    """``(2, num_blocks, block_size, num_kv_heads, head_size // 2)`` INT8.

    Token-major inside a ``(page, head)`` panel. The fp32 scale plane is not
    part of this shape: it is the third plane, shaped by
    :func:`turboquant_scale_cache_shape`.
    """
    return (
        TURBOQUANT_PLANES,
        num_blocks,
        block_size,
        num_kv_heads,
        turboquant_packed_bytes(head_size),
    )


def turboquant_scale_cache_shape(num_blocks: int, block_size: int, num_kv_heads: int) -> tuple[int, ...]:
    """Shape of the fp32 scale plane: ``(2, num_blocks, num_kv_heads, block_size)``.

    This is the allocation shape and the reference's plane-major layout
    (``tq_oracle::Reference::scale_offset``). NZ ingress instead addresses its
    flat storage as per-token K/V head records. Block movers must use
    :func:`turboquant_scale_block_views` with the adapter's physical layout.
    """
    return (TURBOQUANT_PLANES, num_blocks, num_kv_heads, block_size)


def turboquant_scale_block_views(scale_cache: torch.Tensor, *, slot_major: bool) -> tuple[torch.Tensor, ...]:
    """Expose physical scale pages to block copy and zeroing operations.

    The allocated shape is nominal for NZ ingress: its flat storage holds
    [page, token, K/V head lane] records, rather than two separate K/V planes.
    Reinterpreting those bytes as plane-major pages can overwrite another
    request's scales while leaving stale records in the destination page.
    """
    if slot_major:
        _, num_blocks, num_kv_heads, block_size = scale_cache.shape
        lanes = TURBOQUANT_PLANES * num_kv_heads
        lanes_per_burst = TURBOQUANT_GM_BURST_BYTES // TURBOQUANT_SCALE_DTYPE_SIZE
        if lanes % lanes_per_burst:
            raise ValueError("NZ scale records need a whole number of aligned bursts per token")
        return (scale_cache.view(num_blocks, block_size, lanes),)
    return scale_cache.unbind(0)


def turboquant_carve_planes(
    buffer: torch.Tensor,
    num_blocks: int,
    block_size: int,
    num_kv_heads: int,
    head_size: int,
    *,
    uses_e8: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Carve one layer's raw INT8 allocation into the three planes.

    ``buffer`` is the layer's own contiguous byte region, as the allocator hands
    it over: a page budget, not a shape. The planes are taken from its head in
    physical order (packed keys, packed values, scales) so a page padded to a
    larger common size -- which is what a hybrid model does, see
    :meth:`NPUModelRunner._as_turboquant_spec` -- simply leaves its tail unused.

    Each plane starts on an aligned GM burst, which the kernels require of every
    operand base address, and is a whole number of pages, which the views
    require.
    """
    if buffer.dtype is not torch.int8:
        raise ValueError(f"the TurboQuant page budget must be raw int8 bytes, got {buffer.dtype}")
    if buffer.ndim != 1 or buffer.stride(0) != 1:
        raise ValueError("the TurboQuant page budget must be a contiguous 1-D int8 view")
    if num_blocks <= 0:
        raise ValueError(f"the TurboQuant cache needs at least one block, got {num_blocks}")

    if uses_e8:
        packed_bytes = num_blocks * e8_packed_plane_bytes(block_size, num_kv_heads, head_size)
        scale_bytes = 0
    else:
        packed_bytes = num_blocks * turboquant_packed_plane_bytes(block_size, num_kv_heads, head_size)
        scale_bytes = num_blocks * turboquant_scale_plane_bytes(block_size, num_kv_heads)
    needed = TURBOQUANT_PLANES * packed_bytes + scale_bytes
    if buffer.numel() < needed:
        layout = "E8 packet" if uses_e8 else "three-plane"
        raise ValueError(
            f"the TurboQuant {layout} carve needs {needed} bytes for {num_blocks} blocks, "
            f"but the allocation is {buffer.numel()} bytes"
        )

    planes = (buffer[:packed_bytes], buffer[packed_bytes : 2 * packed_bytes])
    if not uses_e8:
        planes = (*planes, buffer[2 * packed_bytes : needed])
    for name, plane in zip(("key", "value", "scale"), planes):
        if plane.data_ptr() % TURBOQUANT_GM_BURST_BYTES:
            raise ValueError(
                f"the TurboQuant {name} plane starts at {plane.data_ptr()}, which is not an "
                f"aligned {TURBOQUANT_GM_BURST_BYTES}-byte burst"
            )
    return planes


def turboquant_plane_views(
    planes: tuple[torch.Tensor, ...] | list[torch.Tensor],
    block_size: int,
    num_kv_heads: int,
    head_size: int,
    *,
    uses_e8: bool = False,
) -> tuple[torch.Tensor, ...]:
    """View the three carved planes as the backend reads them.

    ``(key, value)`` are ``(num_blocks, block_size, num_kv_heads, head_size/2)``
    INT8 and the scale plane is ``(2, num_blocks, num_kv_heads, block_size)``
    fp32. The block count is derived from the planes themselves rather than
    passed in, so a padded page budget cannot silently produce a view over the
    padding.
    """
    if uses_e8:
        page_bytes = e8_packed_plane_bytes(block_size, num_kv_heads, head_size)
        if len(planes) != TURBOQUANT_PLANES or planes[0].numel() != planes[1].numel() or planes[0].numel() % page_bytes:
            raise ValueError("E8 needs two equal packet planes with a whole number of blocks")
        shape = e8_cache_shape(planes[0].numel() // page_bytes, block_size, num_kv_heads, head_size)
        return tuple(plane.view(torch.uint8).view(shape) for plane in planes)
    if len(planes) != TURBOQUANT_PLANES + 1:
        raise ValueError(f"TurboQuant expects three planes, got {len(planes)}")
    raw_k, raw_v, raw_scale = planes
    page_bytes = turboquant_packed_plane_bytes(block_size, num_kv_heads, head_size)
    scale_page_bytes = turboquant_scale_plane_bytes(block_size, num_kv_heads)
    if raw_k.numel() != raw_v.numel():
        raise ValueError(f"the TurboQuant packed planes differ in size: {raw_k.numel()} and {raw_v.numel()}")
    if raw_k.numel() % page_bytes or raw_scale.numel() % scale_page_bytes:
        raise ValueError(
            f"the TurboQuant planes are not a whole number of pages: {raw_k.numel()} packed bytes "
            f"and {raw_scale.numel()} scale bytes for a {page_bytes}+{scale_page_bytes}-byte page"
        )
    num_blocks = raw_k.numel() // page_bytes
    if raw_scale.numel() // scale_page_bytes != num_blocks:
        raise ValueError(
            f"the TurboQuant scale plane covers {raw_scale.numel() // scale_page_bytes} pages, "
            f"but the packed planes cover {num_blocks}"
        )
    packed_shape = turboquant_packed_cache_shape(num_blocks, block_size, num_kv_heads, head_size)[1:]
    return (
        raw_k.view(torch.int8).view(packed_shape),
        raw_v.view(torch.int8).view(packed_shape),
        raw_scale.view(TURBOQUANT_SCALE_DTYPE).view(turboquant_scale_cache_shape(num_blocks, block_size, num_kv_heads)),
    )


def aligned_bytes(value: int, alignment: int = TURBOQUANT_GM_BURST_BYTES) -> int:
    return -(-value // alignment) * alignment


def hybrid_page_bytes(config: Any, block_size: int, element_bytes: int) -> int:
    model = config.model_config
    heads = model.get_num_kv_heads(config.parallel_config)
    dense = TURBOQUANT_PLANES * heads * model.get_head_size() * element_bytes * block_size
    return aligned_bytes(max(dense, config.cache_config.mamba_page_size_padded or 0))


@dataclass(frozen=True)
class StateGeometry:
    offsets: tuple[int, ...]
    stride: int

    @classmethod
    def from_spec(cls, spec: Any, *, compact: bool) -> "StateGeometry":
        offsets = []
        end = 0
        state_alignment = getattr(spec, "state_alignment", 1)
        alignment = math.lcm(state_alignment, TURBOQUANT_GM_BURST_BYTES) if compact else state_alignment
        for shape, dtype in zip(getattr(spec, "shapes", ()), getattr(spec, "dtypes", ()), strict=True):
            alignment = math.lcm(alignment, dtype.itemsize)
            start = aligned_bytes(end, math.lcm(state_alignment, dtype.itemsize))
            offsets.append(start)
            end = start + math.prod(shape) * dtype.itemsize
        minimum = spec.real_page_size_bytes if compact else spec.page_size_bytes
        return cls(tuple(offsets), aligned_bytes(max(end, minimum), alignment))


def validate_kpool_alignment(block_size: int, index_kpool: int | None) -> None:
    if index_kpool is None:
        return
    index_tile = 16
    alignment = math.lcm(SWA_SINK_BLOCK_SIZE, index_kpool * index_tile)
    if block_size % alignment:
        raise ValueError(
            f"TurboQuant decode block size {block_size} conflicts with sparse index-kpool geometry "
            f"(index_kpool={index_kpool}), which requires a multiple of {alignment}"
        )


def decode_block_size_for(requested: int, *, uses_e8: bool) -> int:
    """Round post-load scheduler geometry while retaining separate Mamba padding."""
    rounded = max(E8_PACKET_ROWS, 1 << (requested - 1).bit_length())
    return min(rounded, E8_MAX_BLOCK_SIZE) if uses_e8 else rounded


@dataclass(frozen=True)
class BlockGeometry:
    """One scheduler page and its private physical allocation, in bytes."""

    plane_bytes: int
    scale_bytes: int
    scheduler_bytes: int
    physical_bytes: int

    @property
    def payload_bytes(self) -> int:
        return TURBOQUANT_PLANES * self.plane_bytes + self.scale_bytes

    @classmethod
    def from_spec(cls, spec: Any) -> "BlockGeometry":
        shape = spec.block_size, spec.num_kv_heads, spec.head_size
        if spec.uses_e8:
            plane = e8_packed_plane_bytes(*shape)
            scales = 0
        else:
            plane = turboquant_packed_plane_bytes(*shape)
            scales = turboquant_scale_plane_bytes(spec.block_size, spec.num_kv_heads)
        real = TURBOQUANT_PLANES * plane + scales
        scheduler = spec.page_size_padded if spec.page_size_padded is not None else real
        if scheduler < real:
            raise ValueError(f"TurboQuant padded page {scheduler} is smaller than its payload {real}")
        if spec.page_size_padded is not None and scheduler % TURBOQUANT_GM_BURST_BYTES:
            raise ValueError(f"TurboQuant page must contain whole {TURBOQUANT_GM_BURST_BYTES}-byte GM bursts")
        physical = real if spec.uses_e8 and spec.precision_window else scheduler
        return cls(plane, scales, scheduler, physical)


@dataclass(frozen=True)
class FixedReserve:
    precision: int = 0
    sink_tail: int = 0
    checkpoints: int = 0

    @property
    def total(self) -> int:
        return self.precision + self.sink_tail + self.checkpoints

    @classmethod
    def from_spec(cls, spec: Any, requests: int) -> "FixedReserve":
        if not getattr(spec, "uses_swa_sink", False):
            return cls()
        if requests < 0:
            raise ValueError("TurboQuant request count must be nonnegative")
        token = TURBOQUANT_PLANES * spec.num_kv_heads * spec.head_size * spec.dtype.itemsize
        if spec.precision_window:
            return cls(precision=requests * spec.precision_window * token)
        page = SWA_SINK_BLOCK_SIZE * token
        return cls(sink_tail=requests * SWA_SINK_BF16_BLOCKS * page, checkpoints=spec.swa_sink_checkpoint_pages * page)
