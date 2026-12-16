# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Token-granular ownership of a compressed prefix and a private floating KV ring."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import torch
from vllm.logger import logger

from vllm_ascend.attention.turboquant_config import TURBOQUANT_KERNEL_BLOCK_SIZE
from vllm_ascend.attention.turboquant_e8 import E8RequestPlan, prepare_batch
from vllm_ascend.turboquant.plan import TurboQuantPlan

_E8_SLOT_ALIGNMENT = 4  # Native scatter requires 32-byte alignment for int64 mappings.
# At four D256 KV heads this bounds each FP32 K/V rotation buffer to 2 MiB.
# Every subspan of the eviction map must start on a DMA boundary.
E8_EVICTION_BATCH_ROWS = 256


@dataclass(frozen=True, slots=True)
class PrecisionRequest:
    rows: slice
    slot: int
    start: int
    history_length: int
    tq_history_block_table: torch.Tensor
    table_index: int
    destinations: torch.Tensor
    prefill: bool
    e8_request: E8RequestPlan | None = None


class PrecisionPlanner:
    """Share one eviction map and position vector across all layers of the group."""

    def __init__(
        self,
        window: int,
        max_requests: int,
        max_length: int,
        device: torch.device,
        block_size: int | None = None,
        *,
        plan: TurboQuantPlan | None = None,
        native_decode: bool = False,
    ):
        self.plan = plan
        self.native_decode = native_decode
        if plan is not None and plan.gqa.precision_window != window:
            raise ValueError("Precision window disagrees with TurboQuant plan")
        self.window = window
        if plan is not None:
            if block_size is not None and block_size != plan.block_size:
                raise ValueError("Precision block size disagrees with TurboQuant plan")
            if native_decode and not plan.ops.uses_e8:
                raise ValueError("Native precision decode requires E8")
            block_size = plan.block_size
        self.block_size = TURBOQUANT_KERNEL_BLOCK_SIZE if block_size is None else block_size
        self.max_requests = max_requests
        self.positions = torch.arange(max_length, dtype=torch.int32, device=device)
        self.logged = set()

    def build(
        self,
        common: Any,
        table: torch.Tensor,
        lengths: torch.Tensor,
        queries: torch.Tensor,
        heads: int,
        e8: bool | None = None,
        native_decode: bool | None = None,
    ) -> dict[str, Any]:
        if self.plan is not None:
            if (e8 is not None and e8 != self.plan.ops.uses_e8) or (
                native_decode is not None and native_decode != self.native_decode
            ):
                raise ValueError("Precision dispatch disagrees with TurboQuant plan")
            e8 = self.plan.ops.uses_e8
            native_decode = self.native_decode
        if getattr(common, "offload_dummy", False) or not common.num_actual_tokens:
            return {"precision_requests": ()}
        pages = common.turboquant_block_table_cpu
        slots = common.turboquant_bf16_slots_cpu
        if any(t is None or t.device.type != "cpu" for t in (pages, slots, lengths, queries)):
            raise ValueError("Precision window needs CPU scheduler mirrors")
        block = self.block_size
        capacity = common.turboquant_num_blocks
        max_ids = torch.iinfo(torch.int32).max + 1
        # E8 has int32 page IDs and int64 physical token offsets.
        if not 0 < capacity <= (max_ids if e8 else max_ids // block):
            raise ValueError("Precision window cache exceeds its addressable slot range")
        spans = []
        # Construct one compact map from the host mirror, shared by every
        # layer. Avoid launching index arithmetic for each decode request.
        destinations = []
        used_slots, used_pages = set(), set()
        offset = 0
        e8_rows = []
        e8_lengths = []
        flags = getattr(common, "is_prefilling", None)
        if flags is not None:
            if flags.device.type != "cpu":
                raise ValueError("Precision window needs CPU prompt flags")
            flags = flags.tolist()
        for i, count in enumerate(queries.tolist()):
            if offset == common.num_actual_tokens:
                break
            if count == 0:
                continue
            if i >= min(len(pages), len(slots), len(lengths)):
                raise ValueError("Missing scheduler row for precision window")
            slot, length = int(slots[i]), int(lengths[i])
            if not 0 < count <= length <= self.positions.numel() or offset + count > common.num_actual_tokens:
                raise ValueError("Invalid precision window sequence or query length")
            if not 0 <= slot < self.max_requests or slot in used_slots:
                raise ValueError("Invalid or aliased precision window slot")
            used_slots.add(slot)
            start = length - count
            old = max(0, start - self.window)
            history = max(0, length - self.window)
            prefill = count > 1 or (flags is not None and bool(flags[i]))
            read_length = old if prefill else history
            width = (history + block - 1) // block
            physical = pages[i, :width].tolist()
            if (
                i >= table.shape[0]
                or width > table.shape[1]
                or len(set(physical)) != width
                or any(p in used_pages or not 0 <= p < capacity for p in physical)
            ):
                raise ValueError("Invalid or aliased precision history block")
            used_pages.update(physical)
            # Reuse the runner's device block table. Only [old, history) changes owner.
            row = table[i : i + 1, :width]
            if e8 and history > old:
                destinations.extend([-1] * (-len(destinations) % _E8_SLOT_ALIGNMENT))
            first = len(destinations)
            if history > old:
                destinations.extend(physical[p // block] * block + p % block for p in range(old, history))
            if e8 and read_length and (prefill or not native_decode):
                e8_rows.append(i)
                e8_lengths.append(read_length)
            spans.append(
                (
                    slice(offset, offset + count),
                    slot,
                    start,
                    read_length,
                    row,
                    i,
                    prefill,
                    slice(first, len(destinations)),
                )
            )
            offset += count
        if offset != common.num_actual_tokens:
            raise ValueError("Precision window query lengths do not cover the live tokens")
        device = self.positions.device
        pinned = device.type != "cpu" and bool(destinations)
        mapping = torch.tensor(destinations, dtype=torch.int64 if e8 else torch.int32, device="cpu", pin_memory=pinned)
        if destinations:
            mapping = mapping.to(device, non_blocking=pinned)
        requests = [PrecisionRequest(*fields, mapping[span], prefill) for *fields, prefill, span in spans]
        if e8_rows:
            lens = torch.tensor(e8_lengths, dtype=torch.int32, device="cpu")
            plan = prepare_batch(
                pages[e8_rows],
                lens,
                torch.ones_like(lens),
                num_tokens=len(e8_rows),
                num_blocks=capacity,
                block_size=block,
                num_kv_heads=heads,
                device=self.positions.device,
                use_reader=False,
            )
            plans = dict(zip(e8_rows, plan.requests))
            requests = [replace(r, e8_request=plans.get(r.table_index)) for r in requests]
        mixed = any(r.history_length for r in requests)
        if mixed not in self.logged:
            logger.info_once(
                "TurboQuant sliding precision window dispatched: full causal attention, window=%d, "
                "compressed history=%s, max history tokens=%d",
                self.window,
                mixed,
                max(r.history_length for r in requests),
            )
            self.logged.add(mixed)
        return {
            "precision_requests": tuple(requests),
            "precision_positions": self.positions,
        }


def chronological(ring: torch.Tensor, start: int, incoming: torch.Tensor) -> torch.Tensor:
    """Assemble only the previous exact suffix and the incoming chunk."""
    if not start:
        return incoming
    size = len(ring)
    if start <= size:
        return torch.cat((ring[:start], incoming))
    pivot = start % size
    return torch.cat((ring[pivot:], ring[:pivot], incoming))


def commit_ring(ring: torch.Tensor, start: int, incoming: torch.Tensor) -> None:
    """Skip incoming rows that already left the window during this chunk."""
    size = len(ring)
    live = incoming[-size:]
    pivot = (start + len(incoming) - len(live)) % size
    first = min(size - pivot, len(live))
    ring[pivot : pivot + first].copy_(live[:first])
    if first < len(live):
        ring[: len(live) - first].copy_(live[first:])
