"""Partition the scheduler's live TurboQuant requests for sink/tail attention."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch

from vllm_ascend.quantization.methods.kv_cache.turboquant.e8 import E8ReaderBuffers, E8RequestPlan, prepare_batch
from vllm_ascend.quantization.methods.kv_cache.turboquant.gqa import TURBOQUANT_STAGING_SLOTS
from vllm_ascend.quantization.methods.kv_cache.turboquant.hybrid_cache import (
    SWA_SINK_BF16_BLOCKS,
    SWA_SINK_BLOCK_SIZE,
    SWA_SINK_TAIL_BLOCKS,
    swa_sink_history_blocks,
)

_BLOCK_SIZE = SWA_SINK_BLOCK_SIZE
_WINDOW_PAGES = SWA_SINK_BF16_BLOCKS
_DESCRIPTOR_WORDS = 8
_REQUEST, _CONTEXT_LEN, _HISTORY_LEN, _WINDOW_LEN, _WRITE_SLOT = range(_WINDOW_PAGES, _DESCRIPTOR_WORDS)
_INT32_MAX = torch.iinfo(torch.int32).max


@dataclass(frozen=True, slots=True)
class TurboQuantDemotion:
    source_page: int
    destination_page: int
    slots: torch.Tensor


@dataclass(frozen=True, slots=True)
class TurboQuantHybridChunk:
    """Consecutive queries sharing the same history and BF16 page order."""

    query_start: int
    query_end: int
    tq_history_block_table: torch.Tensor
    history_length: int
    bf16_window_block_table: torch.Tensor
    window_length: int
    write_page: int
    write_offset: int
    demotion: TurboQuantDemotion | None
    e8_request: E8RequestPlan | None

    @property
    def history_end(self) -> int:
        """Exclusive logical position of the compressed history span."""
        return _BLOCK_SIZE + self.history_length


@dataclass(frozen=True, slots=True)
class _Chunk:
    request: int
    start: int
    end: int
    history_length: int
    window_length: int
    write_page: int
    write_offset: int
    demotion_index: int | None
    destination_page: int


@dataclass(frozen=True, slots=True)
class _Buffers:
    history_table: torch.Tensor
    history_lens: torch.Tensor
    window_table: torch.Tensor
    window_lens: torch.Tensor
    queries: torch.Tensor
    demotions: torch.Tensor
    demotion_slots: torch.Tensor

    def prefix(self, requests: int, queries: int, demotions: int) -> _Buffers:
        return _Buffers(
            self.history_table[:requests],
            self.history_lens[:requests],
            self.window_table[:requests],
            self.window_lens[:requests],
            self.queries[:queries],
            self.demotions[:demotions],
            self.demotion_slots[:demotions],
        )

    def tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            self.history_table,
            self.history_lens,
            self.window_table,
            self.window_lens,
            self.queries,
            self.demotions,
            self.demotion_slots,
        )


class TurboQuantHybridMetadataBuffers:
    """Prepare one set of launch metadata shared by all layers in a cache group."""

    def __init__(
        self,
        *,
        max_num_reqs: int,
        max_num_tokens: int,
        max_model_len: int,
        device: torch.device,
    ) -> None:
        self._max_num_reqs = max_num_reqs
        self._max_model_len = max_model_len
        self._device = torch.device(device)
        self._step = 0
        self._upload_events: list[Any | None] = [None] * TURBOQUANT_STAGING_SLOTS
        self._pending_uploads: deque[tuple[Any, _Buffers]] = deque()

        history_pages = swa_sink_history_blocks(max_model_len, _BLOCK_SIZE)
        history_width = max(_DESCRIPTOR_WORDS, -(-history_pages // _DESCRIPTOR_WORDS) * _DESCRIPTOR_WORDS)
        num_rows = max_num_reqs + 1
        demotion_rows = max_num_reqs + max_num_tokens // _BLOCK_SIZE
        shapes = (
            (num_rows, history_width),
            (num_rows,),
            (num_rows, _WINDOW_PAGES),
            (num_rows,),
            (max_num_tokens, _DESCRIPTOR_WORDS),
            (demotion_rows, _DESCRIPTOR_WORDS),
            (demotion_rows, _BLOCK_SIZE),
        )
        self._shapes = shapes
        self._launch = _Buffers(*(torch.empty(shape, dtype=torch.int32, device=device) for shape in shapes))
        self._pinned = self._device.type != "cpu"
        self._host = [self._allocate_host() for _ in range(TURBOQUANT_STAGING_SLOTS)]

    def _allocate_host(self) -> _Buffers:
        return _Buffers(
            *(torch.empty(shape, dtype=torch.int32, device="cpu", pin_memory=self._pinned) for shape in self._shapes)
        )

    def build(
        self,
        *,
        block_table: torch.Tensor | None,
        request_slots: torch.Tensor | None,
        seq_lens: torch.Tensor,
        query_lens: torch.Tensor,
        num_tokens: int,
        num_padded_tokens: int,
        num_blocks: int,
        num_kv_heads: int,
        uses_e8: bool,
        use_e8_reader: bool,
    ) -> dict[str, Any]:
        """Build once per batch from the scheduler's authoritative host mirrors."""
        if seq_lens.device.type != "cpu" or query_lens.device.type != "cpu":
            raise ValueError("TurboQuant hybrid attention requires CPU sequence and query lengths")
        if not 0 <= num_tokens <= num_padded_tokens <= self._launch.queries.size(0):
            raise ValueError("TurboQuant hybrid token count exceeds the metadata buffer extent")
        num_reqs = query_lens.numel()
        if num_reqs > self._launch.history_lens.numel():
            raise ValueError("TurboQuant hybrid request count exceeds the metadata buffer extent")
        if num_tokens:
            self._validate_scheduler_mirrors(block_table, request_slots, num_blocks)

        num_demotions = min(num_reqs, self._max_num_reqs) + num_padded_tokens // _BLOCK_SIZE
        staging_slot = self._step % TURBOQUANT_STAGING_SLOTS
        self._step += 1
        while self._pending_uploads and self._pending_uploads[0][0].query():
            self._pending_uploads.popleft()
        pending = self._upload_events[staging_slot]
        if pending is not None and not pending.query():
            self._host[staging_slot] = self._allocate_host()
        staging = self._host[staging_slot]
        host = staging.prefix(num_reqs, num_padded_tokens, num_demotions)
        launch = self._launch.prefix(num_reqs, num_padded_tokens, num_demotions)

        host.history_table.fill_(-1)
        host.history_lens.zero_()
        host.window_table.fill_(-1)
        host.window_lens.zero_()
        # Live rows receive all scalar fields in _plan_chunks. Unused page columns remain invalid.
        host.queries[:num_tokens, :_WINDOW_PAGES].fill_(-1)
        padding = host.queries[num_tokens:]
        padding[:, :_CONTEXT_LEN].fill_(-1)
        padding[:, _CONTEXT_LEN:_WRITE_SLOT].zero_()
        padding[:, _WRITE_SLOT].fill_(-1)
        host.demotions.fill_(-1)
        host.demotion_slots.fill_(-1)

        chunks = self._plan_chunks(host, block_table, request_slots, seq_lens, query_lens, num_tokens, num_blocks)
        e8_requests, e8_buffers = (
            self._build_e8_chunks(chunks, host.history_table, num_blocks, num_kv_heads, use_e8_reader)
            if uses_e8
            else ({}, None)
        )

        try:
            for dst, src in zip(launch.tensors(), host.tensors()):
                dst.copy_(src, non_blocking=self._pinned)
        finally:
            if self._pinned:
                event = getattr(torch, self._device.type).Event()
                event.record()
                self._upload_events[staging_slot] = event
                self._pending_uploads.append((event, staging))

        return {
            "tq_history_block_table": launch.history_table,
            "tq_history_lens": launch.history_lens,
            "bf16_window_block_table": launch.window_table,
            "bf16_window_lens": launch.window_lens,
            "turboquant_hybrid_query_descriptors": launch.queries,
            "turboquant_hybrid_demotion_descriptors": launch.demotions,
            "turboquant_hybrid_chunks": tuple(
                TurboQuantHybridChunk(
                    query_start=chunk.start,
                    query_end=chunk.end,
                    tq_history_block_table=launch.history_table[chunk.request : chunk.request + 1],
                    history_length=chunk.history_length,
                    bf16_window_block_table=launch.queries[chunk.start : chunk.start + 1, :_WINDOW_PAGES],
                    window_length=chunk.window_length,
                    write_page=chunk.write_page,
                    write_offset=chunk.write_offset,
                    demotion=None
                    if chunk.demotion_index is None
                    else TurboQuantDemotion(
                        source_page=chunk.write_page,
                        destination_page=chunk.destination_page,
                        slots=launch.demotion_slots[chunk.demotion_index],
                    ),
                    e8_request=e8_requests.get(index),
                )
                for index, chunk in enumerate(chunks)
            ),
            "turboquant_hybrid_e8_reader_buffers": e8_buffers,
        }

    def _validate_scheduler_mirrors(
        self, block_table: torch.Tensor | None, request_slots: torch.Tensor | None, num_blocks: int
    ) -> None:
        if block_table is None or request_slots is None:
            raise RuntimeError("TurboQuant hybrid attention requires CPU block-table and BF16 request-slot mirrors")
        if block_table.device.type != "cpu" or request_slots.device.type != "cpu":
            raise ValueError("TurboQuant hybrid block tables and request slots must be on CPU")
        if block_table.ndim != 2 or request_slots.ndim != 1:
            raise ValueError("Invalid TurboQuant hybrid CPU block-table or request-slot shape")
        if any(t.dtype not in (torch.int32, torch.int64) for t in (block_table, request_slots)):
            raise ValueError("TurboQuant hybrid block IDs and request slots must be integers")
        if not 0 < num_blocks <= (_INT32_MAX + 1) // _BLOCK_SIZE:
            raise ValueError("TurboQuant hybrid cache slots exceed the int32 descriptor range")

    def _plan_chunks(
        self,
        host: _Buffers,
        block_table: torch.Tensor | None,
        request_slots: torch.Tensor | None,
        seq_lens: torch.Tensor,
        query_lens: torch.Tensor,
        num_tokens: int,
        num_blocks: int,
    ) -> list[_Chunk]:
        if not num_tokens:
            return []
        assert block_table is not None and request_slots is not None
        contexts = seq_lens.tolist()
        blocks = block_table.numpy()
        slots = request_slots.tolist()
        history_table, history_lens, window_table, window_lens, queries, demotions, demotion_slots = (
            tensor.numpy() for tensor in host.tensors()
        )
        block_offsets = np.arange(_BLOCK_SIZE, dtype=np.int32)
        chunks = []
        query_start = 0
        demotion_index = 0
        live_slots: set[int] = set()
        live_blocks: set[int] = set()
        for request, query_length in enumerate(query_lens.tolist()):
            if query_start == num_tokens:
                break
            if not query_length:
                continue
            if not 0 < query_length <= num_tokens - query_start:
                raise ValueError(f"Invalid TurboQuant hybrid query length for request {request}")
            if request >= min(len(contexts), len(slots), len(blocks)):
                raise ValueError(f"TurboQuant hybrid request {request} is missing CPU scheduler rows")
            context, request_slot = contexts[request], slots[request]
            if not query_length <= context <= self._max_model_len:
                raise ValueError(f"Invalid TurboQuant hybrid context length for request {request}")
            if not 0 <= request_slot < self._max_num_reqs or request_slot in live_slots:
                raise ValueError(f"Invalid or aliased TurboQuant hybrid BF16 slot for request {request}")
            live_slots.add(request_slot)
            sink = request_slot * _WINDOW_PAGES
            history_count = swa_sink_history_blocks(context, _BLOCK_SIZE)
            if history_count >= blocks.shape[1]:
                raise ValueError(f"TurboQuant hybrid request {request} history exceeds its scheduler block table")
            physical_history = blocks[request, 1 : history_count + 1]
            physical_blocks = physical_history.tolist()
            if any(not 0 <= block < num_blocks for block in physical_blocks):
                raise ValueError(f"TurboQuant hybrid request {request} uses a history block outside the cache")
            owned_blocks = set(physical_blocks)
            if len(owned_blocks) != history_count or not owned_blocks.isdisjoint(live_blocks):
                raise ValueError(f"TurboQuant hybrid request {request} aliases a live history block")
            live_blocks.update(owned_blocks)
            history_table[request, :history_count] = physical_history
            history_lens[request] = history_count * _BLOCK_SIZE

            position = context - query_length
            while position < context:
                block, offset = divmod(position, _BLOCK_SIZE)
                end_position = min(context, (block + 1) * _BLOCK_SIZE)
                query_end = query_start + end_position - position
                chunk_history_count = swa_sink_history_blocks(position + 1, _BLOCK_SIZE)
                history_length = chunk_history_count * _BLOCK_SIZE
                window_length = end_position - history_length
                tail_start = max(1, block - SWA_SINK_TAIL_BLOCKS + 1)
                tail_pages = [sink + 1 + (p - 1) % SWA_SINK_TAIL_BLOCKS for p in range(tail_start, block + 1)]
                pages = [sink, *tail_pages]
                write_page = pages[-1]

                row_contexts = np.arange(position + 1, end_position + 1, dtype=np.int32)
                rows = queries[query_start:query_end]
                rows[:, : len(pages)] = pages
                rows[:, _REQUEST] = request
                rows[:, _CONTEXT_LEN] = row_contexts
                rows[:, _HISTORY_LEN] = history_length
                rows[:, _WINDOW_LEN] = row_contexts - history_length
                rows[:, _WRITE_SLOT] = write_page * _BLOCK_SIZE + block_offsets[offset : offset + len(rows)]

                demote = chunk_history_count > 0 and offset == 0
                destination_page = int(physical_history[chunk_history_count - 1]) if demote else -1
                if demote:
                    demotions[demotion_index, :3] = (query_start, write_page, destination_page)
                    demotion_slots[demotion_index] = destination_page * _BLOCK_SIZE + block_offsets
                chunks.append(
                    _Chunk(
                        request,
                        query_start,
                        query_end,
                        history_length,
                        window_length,
                        write_page,
                        offset,
                        demotion_index if demote else None,
                        destination_page,
                    )
                )
                demotion_index += demote
                query_start, position = query_end, end_position

            window_table[request] = queries[query_start - 1, :_WINDOW_PAGES]
            window_lens[request] = context - history_lens[request]
        if query_start != num_tokens:
            raise ValueError("TurboQuant hybrid query lengths do not cover the live token count")
        return chunks

    def _build_e8_chunks(
        self,
        chunks: list[_Chunk],
        host_history_table: torch.Tensor,
        num_blocks: int,
        num_kv_heads: int,
        use_reader: bool,
    ) -> tuple[dict[int, E8RequestPlan], E8ReaderBuffers | None]:
        indices = [index for index, chunk in enumerate(chunks) if chunk.history_length]
        if not indices:
            return {}, None
        request_rows = [chunks[index].request for index in indices]
        history_lens = torch.tensor([chunks[index].history_length for index in indices], dtype=torch.int32)
        plan = prepare_batch(
            host_history_table[request_rows],
            history_lens,
            torch.ones_like(history_lens),
            num_tokens=len(indices),
            num_blocks=num_blocks,
            block_size=_BLOCK_SIZE,
            num_kv_heads=num_kv_heads,
            device=self._device,
            use_reader=use_reader,
        )
        requests = {
            index: replace(request, query_start=chunks[index].start, query_end=chunks[index].end)
            for index, request in zip(indices, plan.requests)
        }
        return requests, plan.reader_buffers


def empty_attention(query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.zeros_like(query, dtype=torch.float32), torch.full_like(query[..., 0], -torch.inf, dtype=torch.float32)


def merge_attention(
    first: tuple[torch.Tensor, torch.Tensor], second: tuple[torch.Tensor, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge normalized outputs in the original value basis using their FP32 log denominators."""
    first_out, first_lse = first
    second_out, second_lse = second
    first_lse, second_lse = first_lse.float(), second_lse.float()
    lse = torch.logaddexp(first_lse, second_lse)
    maximum = torch.maximum(first_lse, second_lse)
    offset = torch.where(maximum == -torch.inf, 0.0, maximum)
    first_weight = (first_lse - offset).exp().unsqueeze(-1)
    second_weight = (second_lse - offset).exp().unsqueeze(-1)
    denominator = (first_weight + second_weight).clamp_min(1.0)
    out = (first_out.float() * first_weight + second_out.float() * second_weight) / denominator
    return out, lse
