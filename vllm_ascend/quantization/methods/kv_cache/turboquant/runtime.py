"""Worker-local V2 cache views and scheduler mirrors for packed GQA."""

import math
from collections.abc import Callable
from typing import Any

import torch

from vllm_ascend.quantization.methods.kv_cache.turboquant.capacity import CacheCapacityPlan, group_layers
from vllm_ascend.quantization.methods.kv_cache.turboquant.deferred import DeferredPrefillPool, DeferredStep
from vllm_ascend.quantization.methods.kv_cache.turboquant.hybrid_cache import (
    SWA_SINK_BF16_BLOCKS,
    SWA_SINK_BLOCK_SIZE,
    TurboQuantSwaSinkSlots,
    swa_sink_bf16_plane_views,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant.layout import (
    StateGeometry,
    turboquant_carve_planes,
    turboquant_plane_views,
)


def allocate_pages(capacity: CacheCapacityPlan, blocks: int, allocate: Callable[[int], torch.Tensor]):
    # A scheduler ID can be recycled into any group. Keep packed planes private
    # because their offsets can overlap a different ID in a page-strided state buffer.
    pages = {name: allocate(layer.allocation_bytes(blocks)) for name, layer in capacity.private.items()}
    pool = capacity.state_pool
    if pool is not None:
        rows = pool.row_count(blocks)
        backing = allocate(rows * pool.bytes_per_row)
        stride = rows * pool.page_size_bytes
        for name, index in pool.layer_indices.items():
            pages[name] = backing[index * stride : (index + 1) * stride]
    return pages


def state_views(raw, spec, blocks, compact):
    geometry = StateGeometry.from_spec(spec, compact=compact)
    if raw.numel() != blocks * geometry.stride:
        raise ValueError("TurboQuant state allocation differs from planned stride")
    views = []
    for shape, dtype, offset in zip(spec.shapes, spec.dtypes, geometry.offsets, strict=True):
        page = raw.view(dtype).view(blocks, geometry.stride // dtype.itemsize)
        views.append(page[:, offset // dtype.itemsize :][:, : math.prod(shape)].view(blocks, *shape))
    return views


class TurboQuantRuntime:
    """Bound to the worker's private KVCacheConfig, never the serialized engine."""

    def __init__(self, config, capacity, requests, packed_type, *, device="cpu"):
        self.capacity = capacity
        self.blocks = config.num_blocks
        self.requests = requests
        pool = capacity.state_pool
        self.state_groups = pool.group_ids if pool is not None else ()
        if self.state_groups and pool.request_capacity != requests:
            raise ValueError("Recurrent pool and runtime request limits disagree")
        self._state_device = torch.device(device) if self.state_groups else None
        self._state_stream = None
        self.order_state_access()
        self.groups = {
            i: spec.block_size
            for i, group in enumerate(config.kv_cache_groups)
            for _, spec in group_layers(group)
            if isinstance(spec, packed_type)
        }
        self.slots = TurboQuantSwaSinkSlots(requests) if capacity.ring_bytes else None
        self.deferred = DeferredPrefillPool(capacity.deferred, device) if capacity.deferred is not None else None
        self._active: set[str] = set()
        self._needs_recompute: set[str] = set()
        self._steps: dict[str, DeferredStep] = {}
        self.pages: dict[str, tuple[list[int], ...]] = {}
        self._state_ends: dict[str, int] = {}
        self.pending: list[str] = []

    def views(self, name, raw, spec, group_id, kernel_size):
        allocation = self.capacity.private[name]
        if raw.numel() != allocation.allocation_bytes(self.blocks):
            raise ValueError("TurboQuant allocation differs from capacity plan")
        if spec.block_size % kernel_size or (spec.uses_e8 and kernel_size != spec.block_size):
            raise ValueError("TurboQuant kernel and scheduler blocks disagree")
        end = self.blocks * allocation.physical_bytes_per_block
        dims = spec.num_kv_heads, spec.head_size
        planes = turboquant_carve_planes(raw[:end], self.blocks, spec.block_size, *dims, uses_e8=spec.uses_e8)
        views = turboquant_plane_views(planes, kernel_size, *dims, uses_e8=spec.uses_e8)
        if not spec.uses_swa_sink:
            return views
        if spec.precision_window:
            exact = raw[end:].view(spec.dtype).view(2, self.requests, spec.precision_window, *dims)
            return (*views, exact[0], exact[1])
        live = self.requests * SWA_SINK_BF16_BLOCKS
        key, value = swa_sink_bf16_plane_views(raw[end:], live + spec.swa_sink_checkpoint_pages, *dims)
        self.slots.register_checkpoints(group_id, (key[:live], value[:live]), (key[live:], value[live:]))
        return (*views, key[:live], value[:live])

    def order_state_access(self) -> None:
        """Serialize submissions across stream changes, including after failed forwards."""
        if self._state_device is not None and self._state_device.type == "npu":
            stream = torch.npu.current_stream(self._state_device)
            if self._state_stream is not None and stream != self._state_stream:
                stream.wait_stream(self._state_stream)
            self._state_stream = stream

    def release_requests(self, removed: set[str], finished: set[str]) -> None:
        """Retire worker mirrors and private reservations, including interrupted warmups."""
        for rid in removed:
            if rid in self._active:
                self._invalidate(rid)
            self.pages.pop(rid, None)
            self._state_ends.pop(rid, None)
        self._needs_recompute.difference_update(finished)
        if self.slots:
            self.slots.release(removed)

    def begin(self, output):
        """Apply V2 overwrite/append deltas before attention, without reading device tables."""
        self.pending.clear()
        removed = set(output.finished_req_ids)
        removed.update(output.preempted_req_ids or ())
        if self.state_groups and output.kv_cache_block_copies:
            raise RuntimeError("Global block copies cannot target request-local recurrent storage")
        for req in output.scheduled_new_reqs:
            rid = req.req_id
            if not self.state_groups or not req.num_computed_tokens:
                removed.add(rid)
                continue
            # A streaming update immediately re-adds the same V2 row. An
            # asynchronous stop can rewind the token count without changing
            # block IDs. Neither the GDN state nor a precision ring can rewind.
            if (
                rid in removed
                or self._state_ends.get(rid) != req.num_computed_tokens
                or rid in self._active
                or any(self.pages[rid][i] != req.block_ids[i] for i in self.state_groups)
            ):
                raise RuntimeError("Stale recurrent state must recompute from token zero")
        if removed:
            self.release_requests(removed, output.finished_req_ids)
        for req in output.scheduled_new_reqs:
            rid = req.req_id
            pages = tuple(list(ids) for ids in req.block_ids)
            self.pages[rid] = pages
            if self.state_groups:
                self._state_ends[rid] = req.num_computed_tokens + output.num_scheduled_tokens[rid]
            if self.slots and not (self.state_groups and req.num_computed_tokens):
                self.slots.acquire(rid)
                if not req.num_computed_tokens:
                    self.slots.invalidate_checkpoints(pages)
                elif self.slots.has_checkpoints and req.num_computed_tokens == SWA_SINK_BLOCK_SIZE:
                    self.slots.restore_checkpoints(rid, pages)
                else:
                    raise RuntimeError("TurboQuant cannot resume a prefix without its exact KV state")
            self._schedule_checkpoint(output, rid, req.num_computed_tokens)
            if self.deferred is not None:
                # V2 sends a preempted request as new. Its recomputation range
                # may include previously sampled tokens beyond the prompt.
                ids = getattr(req, "prefill_token_ids", None)
                if ids is None:
                    ids = getattr(req, "prompt_token_ids", None)
                if req.num_computed_tokens == 0:
                    self._needs_recompute.discard(rid)
                    if ids is not None and self.deferred.reserve(rid, len(ids)):
                        self._active.add(rid)
                self._schedule_deferred(output, rid, req.num_computed_tokens)
        cached = output.scheduled_cached_reqs
        if self._active or self._needs_recompute:
            for rid, start in zip(cached.req_ids, cached.num_computed_tokens, strict=True):
                self._schedule_deferred(output, rid, start)
        for rid, delta, start in zip(cached.req_ids, cached.new_block_ids, cached.num_computed_tokens, strict=True):
            if self.state_groups:
                if self._state_ends.get(rid) != start:
                    raise RuntimeError("Stale recurrent state must recompute from token zero")
                self._state_ends[rid] = start + output.num_scheduled_tokens[rid]
            if delta is not None:
                for group_id in self.groups:
                    self.pages[rid][group_id].extend(delta[group_id])
            self._schedule_checkpoint(output, rid, start)

    def _schedule_deferred(self, output, rid, start):
        if rid in self._needs_recompute:
            raise RuntimeError("Interrupted TurboQuant prefill must recompute from token zero")
        count = output.num_scheduled_tokens.get(rid, 0)
        if rid in self._active and count:
            step = self.deferred.step(rid, start, start + count)
            if step is None:
                raise RuntimeError("TurboQuant deferred prefill lost its reservation")
            self._steps[rid] = step

    def _invalidate(self, rid):
        self.deferred.release(rid)
        self._active.remove(rid)
        self._needs_recompute.add(rid)

    def abort(self, output):
        """A failed step may have submitted only some layer writes."""
        interrupted = self._active.intersection(output.num_scheduled_tokens)
        for rid in interrupted:
            self._invalidate(rid)
        invalid = output.num_scheduled_tokens if self.state_groups else interrupted
        if self.slots:
            self.slots.release(invalid)
        for rid in invalid:
            self.pages.pop(rid, None)
            self._state_ends.pop(rid, None)
        self._steps.clear()
        self.pending.clear()

    def _schedule_checkpoint(self, output, rid, start):
        if (
            self.slots
            and self.slots.has_checkpoints
            and start < SWA_SINK_BLOCK_SIZE <= start + output.num_scheduled_tokens.get(rid, 0)
        ):
            self.pending.append(rid)

    def finish(self):
        for rid in self.pending:
            self.slots.publish_checkpoints(rid, self.pages[rid])
        self.pending.clear()
        if self._steps:
            for step in self._steps.values():
                self.deferred.commit(step)
            for rid, step in self._steps.items():
                if step.final:
                    self._active.remove(rid)
            self._steps.clear()

    def populate(self, common: Any, group_id: int, request_ids, kernel_size: int):
        """Match AttentionGroup's manager-to-kernel expansion in actual batch order."""
        common.turboquant_num_blocks = self.blocks
        if common.offload_dummy:
            return
        if request_ids is None:
            raise RuntimeError("TurboQuant needs V2 request IDs for the CPU block table")
        # Match AttentionGroup.map_to_kernel_block_table. LM4 splits a 1024-token
        # block b into pages 8*b + [0..7] while preserving the original token slots.
        # E8 keeps b and indexes its sixteen 64-row tiles inside the block.
        ratio, remainder = divmod(self.groups[group_id], kernel_size)
        if remainder or ratio == 0:
            raise ValueError("TurboQuant invalid scheduler to kernel block ratio")
        rows = [self.pages[rid][group_id] for rid in request_ids]
        width = max(map(len, rows), default=0)
        table = torch.full((common.num_reqs, width), -1, dtype=torch.int32, device="cpu")
        for i, row in enumerate(rows):
            table[i, : len(row)] = torch.tensor(row, dtype=torch.int32, device="cpu")
        if ratio > 1:
            offsets = torch.arange(ratio, dtype=torch.int32, device="cpu")
            table = (table.unsqueeze(-1) * ratio + offsets).flatten(1)
        common.turboquant_block_table_cpu = table
        common.turboquant_num_blocks *= ratio
        if self.slots:
            common.turboquant_bf16_slots_cpu = self.slots.for_batch(request_ids, common.num_reqs)
        if self._steps:
            common.turboquant_deferred = tuple(self._steps.get(rid) for rid in request_ids)


def preserve_prompt_rows(batch, uniform_tokens):
    """Keep single-token prompt extensions out of full decode replay."""
    if batch is not None and batch.is_prefilling_np.any():
        return batch._replace(prefill_runs_as_decode_np=None, decode_graph_eligible=False), None
    return batch, uniform_tokens
