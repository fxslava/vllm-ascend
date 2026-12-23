"""Worker-local V2 cache views and scheduler mirrors for packed GQA."""

import math
from collections.abc import Callable
from typing import Any

import torch

from vllm_ascend.attention.turboquant_telemetry import prefill_host_time
from vllm_ascend.quantization.methods.kv_cache.turboquant.capacity import CacheCapacityPlan, group_layers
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
    pages = {name: allocate(layer.allocation_bytes(blocks)) for name, layer in capacity.private.items()}
    pool = capacity.state_pool
    if pool is not None:
        backing = allocate(blocks * pool.bytes_per_block)
        stride = blocks * pool.page_size_bytes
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

    def __init__(self, config, capacity, requests, packed_type):
        self.capacity = capacity
        self.blocks = config.num_blocks
        self.requests = requests
        self.groups = {
            i: spec.block_size
            for i, group in enumerate(config.kv_cache_groups)
            for _, spec in group_layers(group)
            if isinstance(spec, packed_type)
        }
        self.slots = TurboQuantSwaSinkSlots(requests) if capacity.fixed_bytes else None
        self.pages: dict[str, tuple[list[int], ...]] = {}
        self.pending: list[str] = []

    def views(self, name, raw, spec, group_id, kernel_size):
        if raw.numel() != self.capacity.private[name].allocation_bytes(self.blocks):
            raise ValueError("TurboQuant allocation differs from capacity plan")
        if spec.block_size % kernel_size or (spec.uses_e8 and kernel_size != spec.block_size):
            raise ValueError("TurboQuant kernel and scheduler blocks disagree")
        end = self.blocks * spec.physical_page_size_bytes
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

    def begin(self, output):
        """Apply V2 overwrite/append deltas before attention, without reading device tables."""
        self.pending.clear()
        removed = set(output.finished_req_ids)
        removed.update(output.preempted_req_ids or ())
        removed.update(req.req_id for req in output.scheduled_new_reqs)
        for rid in removed:
            self.pages.pop(rid, None)
        if self.slots:
            self.slots.release(removed)
        for req in output.scheduled_new_reqs:
            rid = req.req_id
            pages = tuple(list(ids) for ids in req.block_ids)
            self.pages[rid] = pages
            if self.slots:
                self.slots.acquire(rid)
                if not req.num_computed_tokens:
                    self.slots.invalidate_checkpoints(pages)
                elif self.slots.has_checkpoints and req.num_computed_tokens == SWA_SINK_BLOCK_SIZE:
                    self.slots.restore_checkpoints(rid, pages)
                else:
                    raise RuntimeError("TurboQuant cannot resume a prefix without its exact KV state")
            self._schedule_checkpoint(output, rid, req.num_computed_tokens)
        cached = output.scheduled_cached_reqs
        for rid, delta, start in zip(cached.req_ids, cached.new_block_ids, cached.num_computed_tokens, strict=True):
            if delta is not None:
                for group_id in self.groups:
                    self.pages[rid][group_id].extend(delta[group_id])
            self._schedule_checkpoint(output, rid, start)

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

    @prefill_host_time
    def populate(self, common: Any, group_id: int, request_ids, kernel_size: int):
        """Match AttentionGroup's manager-to-kernel expansion in actual batch order."""
        common.turboquant_num_blocks = self.blocks
        if common.offload_dummy:
            return
        if request_ids is None:
            raise RuntimeError("TurboQuant needs V2 request IDs for the CPU block table")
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


def preserve_prompt_rows(batch, uniform_tokens):
    """Keep single-token prompt extensions out of full decode replay."""
    if batch is not None and batch.is_prefilling_np.any():
        return batch._replace(prefill_runs_as_decode_np=None, decode_graph_eligible=False), None
    return batch, uniform_tokens
