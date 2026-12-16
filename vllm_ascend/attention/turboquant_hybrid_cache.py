# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Storage and ownership for TurboQuant's exact BF16 sink and tail."""

from collections.abc import Iterable

import torch

SWA_SINK_BLOCK_SIZE = 128
SWA_SINK_TAIL_BLOCKS = 2
SWA_SINK_BF16_BLOCKS = 1 + SWA_SINK_TAIL_BLOCKS

KVPlanes = tuple[torch.Tensor, torch.Tensor]


def swa_sink_history_blocks(context_length: int, block_size: int) -> int:
    """Count complete non-sink blocks that have left the exact tail."""
    return max(0, (context_length - 1) // block_size - SWA_SINK_TAIL_BLOCKS)


def swa_sink_bf16_plane_views(buffer: torch.Tensor, num_pages: int, num_kv_heads: int, head_size: int) -> KVPlanes:
    """Carve contiguous K and V page planes from a budgeted allocation."""
    planes = buffer.view(torch.bfloat16).view(2, num_pages, SWA_SINK_BLOCK_SIZE, num_kv_heads, head_size)
    return planes[0], planes[1]


class TurboQuantSwaSinkSlots:
    """Own exact KV slots independently of batch order. Only legacy sinks use checkpoints."""

    def __init__(self, max_requests: int) -> None:
        self._free_slots = list(reversed(range(max_requests)))
        self._request_slots: dict[str, int] = {}
        self._checkpoints: dict[int, list[tuple[KVPlanes, KVPlanes]]] = {}
        self._valid_checkpoints: set[tuple[int, int]] = set()

    def register_checkpoints(self, group_id: int, exact: KVPlanes, reserved: KVPlanes) -> None:
        if reserved[0].shape[0]:
            self._checkpoints.setdefault(group_id, []).append((exact, reserved))

    @property
    def has_checkpoints(self) -> bool:
        return bool(self._checkpoints)

    def acquire(self, request_id: str) -> int:
        slot = self._request_slots.get(request_id)
        if slot is None:
            if not self._free_slots:
                raise RuntimeError("TurboQuant exact KV request slot capacity exhausted")
            slot = self._free_slots.pop()
            self._request_slots[request_id] = slot
        return slot

    def release(self, request_ids: Iterable[str]) -> None:
        for request_id in request_ids:
            slot = self._request_slots.pop(request_id, None)
            if slot is not None:
                self._free_slots.append(slot)

    def for_batch(self, request_ids: Iterable[str], num_reqs_padded: int) -> torch.Tensor:
        batch_slots = [self._request_slots[request_id] for request_id in request_ids]
        return torch.tensor(batch_slots + [-1] * (num_reqs_padded - len(batch_slots)), dtype=torch.int32, device="cpu")

    def invalidate_checkpoints(self, block_ids: tuple[list[int], ...]) -> None:
        for group_id in self._checkpoints:
            self._valid_checkpoints.discard((group_id, block_ids[group_id][0]))

    def publish_checkpoints(self, request_id: str, block_ids: tuple[list[int], ...]) -> None:
        sink_page_id = self._request_slots[request_id] * SWA_SINK_BF16_BLOCKS
        for group_id, caches in self._checkpoints.items():
            block_id = block_ids[group_id][0]
            key = group_id, block_id
            if not 0 < block_id <= caches[0][1][0].shape[0] or key in self._valid_checkpoints:
                continue
            for exact, reserved in caches:
                for source, target in zip(exact, reserved):
                    target[block_id - 1].copy_(source[sink_page_id])
            self._valid_checkpoints.add(key)

    def restore_checkpoints(self, request_id: str, block_ids: tuple[list[int], ...]) -> None:
        sink_page_id = self._request_slots[request_id] * SWA_SINK_BF16_BLOCKS
        for group_id, caches in self._checkpoints.items():
            block_id = block_ids[group_id][0]
            if (group_id, block_id) not in self._valid_checkpoints:
                raise RuntimeError(f"TurboQuant BF16 sink checkpoint for group {group_id}, page {block_id} is missing")
            for exact, reserved in caches:
                for target, source in zip(exact, reserved):
                    target[sink_page_id].copy_(source[block_id - 1])
