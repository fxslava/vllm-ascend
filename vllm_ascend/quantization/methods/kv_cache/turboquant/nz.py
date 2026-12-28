"""Reference conversion between strip storage and the LM4 NZ cache.

NZ tiles store [tile, head, column group, row, byte]. Each byte pairs
channels from opposite halves of a head. K and V share this layout and
use separate lanes in each aligned FP32 scale record.
"""

from __future__ import annotations

import torch

from vllm_ascend.quantization.methods.kv_cache.turboquant.codec import TurboQuantEmulator
from vllm_ascend.quantization.methods.kv_cache.turboquant.gqa import (
    TURBOQUANT_NZ_FP32_PER_BLOCK,
    TURBOQUANT_NZ_OPERAND_C0,
    TURBOQUANT_NZ_TILE_ROWS,
    TURBOQUANT_STRIP_TOKENS,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant.layout import TURBOQUANT_PACK_FACTOR


def turboquant_nz_packed_byte(slot: int, kv_head: int, column: int, num_kv_heads: int, packed_bytes: int) -> int:
    """Flat byte offset for a physical slot, head and packed column."""
    tile_row = slot % TURBOQUANT_NZ_TILE_ROWS
    return (
        (slot - tile_row) * num_kv_heads * packed_bytes
        + kv_head * TURBOQUANT_NZ_TILE_ROWS * packed_bytes
        + ((column // TURBOQUANT_NZ_OPERAND_C0) * TURBOQUANT_NZ_TILE_ROWS + tile_row) * TURBOQUANT_NZ_OPERAND_C0
        + column % TURBOQUANT_NZ_OPERAND_C0
    )


def turboquant_nz_channel_nibble(channel: int, head_size: int) -> tuple[int, int]:
    """Return the packed column and nibble index (low 0, high 1)."""
    packed_bytes = head_size // TURBOQUANT_PACK_FACTOR
    return channel % packed_bytes, 0 if channel < packed_bytes else 1


def turboquant_nz_scale_slot_floats(num_kv_heads: int) -> int:
    """Number of FP32 lanes per slot including alignment padding."""
    lanes = TURBOQUANT_PACK_FACTOR * num_kv_heads
    return -(-lanes // TURBOQUANT_NZ_FP32_PER_BLOCK) * TURBOQUANT_NZ_FP32_PER_BLOCK


def turboquant_nz_scale_index(slot: int, kv_head: int, kv: int, num_kv_heads: int) -> int:
    """Flat scale offset for K (0) or V (1)."""
    return slot * turboquant_nz_scale_slot_floats(num_kv_heads) + kv * num_kv_heads + kv_head


def _check_geometry(block_size: int, head_size: int) -> None:
    if block_size <= 0 or block_size % TURBOQUANT_NZ_TILE_ROWS or block_size & (block_size - 1):
        raise ValueError(f"block_size {block_size} must be a power-of-two multiple of {TURBOQUANT_NZ_TILE_ROWS}")
    alignment = TURBOQUANT_PACK_FACTOR * TURBOQUANT_NZ_OPERAND_C0
    if head_size <= 0 or head_size % alignment:
        raise ValueError(f"head_size {head_size} must be a multiple of {alignment}")


def turboquant_strip_cache_to_codes(
    key_cache: torch.Tensor, value_cache: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack strips to [page, head, row, channel], undoing the V strip transpose."""
    if key_cache.shape != value_cache.shape:
        raise ValueError(
            f"the two planes must be identically shaped, got {tuple(key_cache.shape)} and {tuple(value_cache.shape)}"
        )
    num_blocks, block_size, num_kv_heads, packed_bytes = key_cache.shape
    head_size = packed_bytes * TURBOQUANT_PACK_FACTOR
    if block_size % TURBOQUANT_STRIP_TOKENS:
        raise ValueError(
            f"the strip cache is written {TURBOQUANT_STRIP_TOKENS} tokens at a time, so block_size "
            f"{block_size} must be a multiple of {TURBOQUANT_STRIP_TOKENS}"
        )
    strips_per_page = block_size // TURBOQUANT_STRIP_TOKENS

    panel = (num_blocks, num_kv_heads, block_size, packed_bytes)
    codes_key = TurboQuantEmulator.unpack(key_cache.reshape(panel))

    strip_bytes = TURBOQUANT_STRIP_TOKENS // TURBOQUANT_PACK_FACTOR
    value_strips = value_cache.reshape(num_blocks, num_kv_heads, strips_per_page, head_size, strip_bytes)
    codes_value = (
        TurboQuantEmulator.unpack(value_strips)
        .permute(0, 1, 2, 4, 3)
        .reshape(num_blocks, num_kv_heads, block_size, head_size)
    )
    return codes_key.contiguous(), codes_value.contiguous()


def turboquant_codes_to_nz_tiled(codes: torch.Tensor) -> torch.Tensor:
    """Pack [page, head, row, channel] codes into a flat NZ byte buffer."""
    num_blocks, num_kv_heads, block_size, head_size = codes.shape
    _check_geometry(block_size, head_size)
    packed_bytes = head_size // TURBOQUANT_PACK_FACTOR
    tiles_per_page = block_size // TURBOQUANT_NZ_TILE_ROWS
    groups = packed_bytes // TURBOQUANT_NZ_OPERAND_C0

    tiled = (
        codes.reshape(num_blocks, num_kv_heads, tiles_per_page, TURBOQUANT_NZ_TILE_ROWS, head_size)
        .permute(0, 2, 1, 3, 4)
        .reshape(num_blocks * tiles_per_page, num_kv_heads, TURBOQUANT_NZ_TILE_ROWS, head_size)
    )

    low, high = tiled[..., :packed_bytes], tiled[..., packed_bytes:]
    woven = TurboQuantEmulator.pack(torch.stack((low, high), dim=-1).reshape(*tiled.shape[:-1], head_size))

    return (
        woven.reshape(woven.shape[0], num_kv_heads, TURBOQUANT_NZ_TILE_ROWS, groups, TURBOQUANT_NZ_OPERAND_C0)
        .permute(0, 1, 3, 2, 4)
        .reshape(-1)
        .contiguous()
    )


def turboquant_scales_to_nz_tiled(scale_cache: torch.Tensor) -> torch.Tensor:
    """Convert [plane, page, head, row] scales to zero-padded slot records."""
    if scale_cache.dim() != 4 or scale_cache.shape[0] != TURBOQUANT_PACK_FACTOR:
        raise ValueError(
            f"the strip scale plane is (2, num_blocks, num_kv_heads, block_size), got {tuple(scale_cache.shape)}"
        )
    _, num_blocks, num_kv_heads, block_size = scale_cache.shape
    slot_floats = turboquant_nz_scale_slot_floats(num_kv_heads)
    lanes = TURBOQUANT_PACK_FACTOR * num_kv_heads

    records = scale_cache.permute(1, 3, 0, 2).reshape(num_blocks * block_size, lanes)
    out = scale_cache.new_empty((num_blocks * block_size, slot_floats))
    out[:, :lanes] = records
    if lanes < slot_floats:
        out[:, lanes:].zero_()
    return out


def turboquant_repack_strip_to_nz_tiled(
    key_cache: torch.Tensor, value_cache: torch.Tensor, scale_cache: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return NZ K/V in their original allocation shapes and aligned scale records."""
    codes_key, codes_value = turboquant_strip_cache_to_codes(key_cache, value_cache)
    allocated = tuple(key_cache.shape)
    return (
        turboquant_codes_to_nz_tiled(codes_key).reshape(allocated),
        turboquant_codes_to_nz_tiled(codes_value).reshape(allocated),
        turboquant_scales_to_nz_tiled(scale_cache),
    )
