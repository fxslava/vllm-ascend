"""Private, fixed-address BF16 staging for unfinished prompts on a single V2 worker."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from vllm_ascend.quantization.methods.kv_cache.turboquant.ingestion import (
    TurboQuantStripPlan,
    turboquant_plan_strip_ingestion,
)

if TYPE_CHECKING:
    from vllm_ascend.quantization.methods.kv_cache.turboquant.capacity import DeferredPrefillGeometry


@dataclass(eq=False)
class _Reservation:
    first_page: int
    pages: int
    length: int
    committed: int = 0
    pending: DeferredStep | None = None


@dataclass(eq=False)
class DeferredStep:
    """One immutable scheduler interval, consumed once by each local attention layer."""

    pool: DeferredPrefillPool
    request_id: str
    reservation: _Reservation
    start: int
    end: int
    slots: torch.Tensor | None = None
    strip_plan: TurboQuantStripPlan | None = None
    consumed: set[str] = field(default_factory=set)

    @property
    def final(self) -> bool:
        return self.end == self.reservation.length

    def prepare(self, pages: torch.Tensor, num_blocks: int, block_size: int, window: int, uses_e8: bool) -> None:
        """Map the *entire* final compressed prefix using the worker's CPU block table."""
        if self.reservation.pending is not self:
            raise RuntimeError("Stale deferred preparation")
        if not self.final:
            return
        if pages.device.type != "cpu" or pages.ndim != 1 or block_size <= 0 or window < 0:
            raise ValueError("Deferred finalization requires a CPU block table and valid cache geometry")
        count = max(0, self.end - window)
        width = -(-count // block_size)
        blocks = pages[:width].tolist()
        if len(set(blocks)) != width or any(b < 0 or b >= num_blocks for b in blocks):
            raise ValueError("Deferred finalization requires private, mapped persistent blocks")
        dtype = torch.int64 if uses_e8 else torch.int32
        if num_blocks * block_size - 1 > torch.iinfo(dtype).max:
            raise ValueError("Deferred cache slot address exceeds writer range")
        self.pool.order_stream()
        offset = self.reservation.first_page * self.pool.page_size
        self.slots = self.pool.mapping[offset : offset + count].view(dtype)[:count]
        if count:
            # Fresh pinned sources are retired by the allocator after the asynchronous copy.
            pinned = self.slots.device.type != "cpu"
            host = torch.empty((width, block_size), device="cpu", dtype=dtype, pin_memory=pinned)
            bases = pages[:width].to(dtype) * block_size
            torch.add(bases[:, None], torch.arange(block_size, device="cpu", dtype=dtype), out=host)
            live = host.flatten()[:count]
            if not uses_e8 and not window:
                self.strip_plan = turboquant_plan_strip_ingestion(live.tolist(), block_size)
            self.slots.copy_(live, non_blocking=pinned)

    def consume(self, layer_name: str) -> tuple[torch.Tensor, torch.Tensor]:
        if self.reservation.pending is not self or layer_name in self.consumed:
            raise RuntimeError("Stale or repeated deferred attention layer")
        views = self.pool.views(self.request_id, layer_name, self.end)
        self.consumed.add(layer_name)
        return views


class DeferredPrefillPool:
    """First-fit contiguous page runs let TND consume a view without gathering or concatenating."""

    def __init__(self, geometry: DeferredPrefillGeometry, device: torch.device):
        self.geometry = geometry
        self.page_size = geometry.page_size
        self.layers = {name: index for index, name in enumerate(geometry.layer_names)}
        shape = (len(self.layers), 2, geometry.capacity_tokens, geometry.num_kv_heads, geometry.head_size)
        # Whole pages align both views. Charge allocator overhead once for the shared backing.
        backing = torch.empty(geometry.nbytes, dtype=torch.uint8, device=device)
        self.storage = backing[: geometry.kv_bytes].view(geometry.dtype).view(shape)
        self.mapping = backing[geometry.kv_bytes :].view(torch.int64)
        if self.storage.nbytes + self.mapping.nbytes != geometry.nbytes:
            raise ValueError("Deferred allocation disagrees with the worker memory plan")
        self._free = [(0, geometry.num_pages)]
        self._active: dict[str, _Reservation] = {}
        self._stream = None
        self.order_stream()

    def order_stream(self) -> None:
        # Ownership is serialized on the runner thread. A change of stream must order
        # writes after all previous reads, including those from cancelled requests.
        if self.storage.device.type == "npu":
            stream = torch.npu.current_stream(self.storage.device)
            if self._stream is not None and stream != self._stream:
                stream.wait_stream(self._stream)
            self._stream = stream

    def reserve(self, request_id: str, length: int) -> bool:
        if request_id in self._active:
            raise RuntimeError("Duplicate deferred reservation")
        if length <= 0:
            return False
        pages = -(-length // self.page_size)
        for index, (first, stop) in enumerate(self._free):
            if stop - first >= pages:
                self._active[request_id] = _Reservation(first, pages, length)
                if first + pages == stop:
                    self._free.pop(index)
                else:
                    self._free[index] = (first + pages, stop)
                return True
        return False

    def views(self, request_id: str, layer_name: str, length: int) -> tuple[torch.Tensor, torch.Tensor]:
        reservation = self._active[request_id]
        if not 0 < length <= reservation.length:
            raise ValueError("Deferred page view exceeds reservation")
        self.order_stream()
        start = reservation.first_page * self.page_size
        key, value = self.storage[self.layers[layer_name], :, start : start + length].unbind(0)
        return key, value

    def step(self, request_id: str, start: int, end: int) -> DeferredStep | None:
        reservation = self._active.get(request_id)
        if reservation is None:
            return None
        if reservation.pending is not None or not reservation.committed == start < end <= reservation.length:
            raise RuntimeError("Deferred prompt cannot skip, replay or overrun its reserved interval")
        reservation.pending = DeferredStep(self, request_id, reservation, start, end)
        return reservation.pending

    def commit(self, step: DeferredStep) -> None:
        reservation = self._active.get(step.request_id)
        if reservation is None or reservation.pending is not step or step.consumed != self.layers.keys():
            raise RuntimeError("Deferred prompt did not complete every attention layer exactly once")
        reservation.pending = None
        reservation.committed = step.end
        if step.final:
            self.release(step.request_id)

    def release(self, request_id: str) -> None:
        reservation = self._active.pop(request_id, None)
        if reservation is None:
            return
        reservation.pending = None
        first = reservation.first_page
        runs = sorted([*self._free, (first, first + reservation.pages)])
        self._free = []
        for start, stop in runs:
            if self._free and self._free[-1][1] == start:
                self._free[-1] = (self._free[-1][0], stop)
            else:
                self._free.append((start, stop))
