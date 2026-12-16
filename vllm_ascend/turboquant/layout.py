# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Physical KV geometry for one GQA layer. No device or vLLM imports."""

import math
from dataclasses import dataclass
from typing import Any

from vllm_ascend.attention.turboquant_hybrid_cache import SWA_SINK_BF16_BLOCKS, SWA_SINK_BLOCK_SIZE
from vllm_ascend.attention.turboquant_layout import (
    E8_BLOCK_SIZES,
    E8_MAX_BLOCK_SIZE,
    E8_PACKET_ROWS,
    TURBOQUANT_GM_BURST_BYTES,
    TURBOQUANT_PLANES,
    e8_packed_plane_bytes,
    turboquant_packed_plane_bytes,
    turboquant_scale_plane_bytes,
)


def aligned_bytes(size: int, alignment: int = TURBOQUANT_GM_BURST_BYTES) -> int:
    return -(-size // alignment) * alignment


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
        alignment = TURBOQUANT_GM_BURST_BYTES if compact else 1
        for shape, dtype in zip(getattr(spec, "shapes", ()), getattr(spec, "dtypes", ()), strict=True):
            alignment = math.lcm(alignment, dtype.itemsize)
            start = aligned_bytes(end, dtype.itemsize)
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
            if spec.block_size not in E8_BLOCK_SIZES:
                raise ValueError(f"TurboQuant E8 requires a block size in {E8_BLOCK_SIZES}")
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
