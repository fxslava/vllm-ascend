# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend allocation notifications for circular state sharing physical pages."""

from collections.abc import Sequence

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHashList, KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager, FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheSpec
from vllm.v1.request import Request

from vllm_ascend.attention.turboquant_hybrid_cache import swa_sink_history_blocks
from vllm_ascend.core.kv_cache_interface import AscendTurboQuantAttentionSpec


class AscendCircularBufferManager(CircularBufferManager):
    def __init__(
        self,
        kv_cache_spec: KVCacheSpec,
        block_pool: BlockPool,
        enable_caching: bool,
        kv_cache_group_id: int,
        scheduler_block_size: int,
        dcp_world_size: int = 1,
        pcp_world_size: int = 1,
        needs_kv_cache_zeroing: bool = False,
        max_admission_blocks_per_request: int | None = None,
    ) -> None:
        super().__init__(
            kv_cache_spec,
            block_pool,
            enable_caching,
            kv_cache_group_id,
            scheduler_block_size,
            dcp_world_size,
            pcp_world_size,
            needs_kv_cache_zeroing,
            max_admission_blocks_per_request,
        )
        # Ascend zeroes every physical backing of a recycled block ID. Ring
        # allocations must report IDs too, even when the last owner was an
        # attention group. The upstream ring manager excludes these IDs.
        self._record_new_block_ids = needs_kv_cache_zeroing


class AscendTurboQuantAttentionManager(FullAttentionManager):
    """Publish complete sink checkpoints and immutable compressed history."""

    kv_cache_spec: AscendTurboQuantAttentionSpec

    def __init__(self, kv_cache_spec: AscendTurboQuantAttentionSpec, **kwargs) -> None:
        super().__init__(kv_cache_spec, **kwargs)
        self._pending_publications: dict[str, tuple[Request, int]] = {}

    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int],
    ) -> None:
        if not self.kv_cache_spec.uses_swa_sink:
            super().cache_blocks(request, num_tokens, retention_interval, replay_boundaries=replay_boundaries)
            return
        if getattr(self.kv_cache_spec, "precision_window", 0):
            # The exact suffix belongs to a live request, never a shared prefix.
            return
        self._pending_publications[request.request_id] = (request, num_tokens)
        self._publish_retired_blocks(request, num_tokens)

    def _publish_retired_blocks(self, request: Request, num_tokens: int) -> None:
        # The scheduler may call this while allocating a future step. Publish
        # only after the producing forward has succeeded and retired.
        computed_tokens = min(num_tokens, request.num_computed_tokens - getattr(request, "num_in_flight_tokens", 0))
        if computed_tokens < self.block_size:
            return
        request_id = request.request_id
        blocks = self.req_to_blocks[request_id]
        num_cached_blocks = self.num_cached_block.get(request_id, 0)
        num_full_blocks = min(
            1 + swa_sink_history_blocks(computed_tokens, self.block_size),
            len(request.block_hashes) * self.block_pool.hash_block_size // self.block_size,
        )
        if num_cached_blocks >= num_full_blocks:
            return
        block_mask = [True] * (num_full_blocks - num_cached_blocks)
        if num_cached_blocks == 0:
            block_mask[0] = 0 < blocks[0].block_id <= self.kv_cache_spec.swa_sink_checkpoint_pages
        self.block_pool.cache_full_blocks(
            request=request,
            blocks=blocks,
            num_cached_blocks=num_cached_blocks,
            num_full_blocks=num_full_blocks,
            block_size=self.block_size,
            kv_cache_group_id=self.kv_cache_group_id,
            block_mask=block_mask,
        )
        self.num_cached_block[request_id] = num_full_blocks

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        # A request that finishes on its first output will never allocate
        # another step to publish the checkpoint produced by that forward.
        pending = self._pending_publications.pop(request_id, None)
        if pending is not None:
            self._publish_retired_blocks(*pending)
        return super().pop_blocks_for_free(request_id)

    @classmethod
    def find_longest_cache_hit(
        cls,
        block_hashes: BlockHashList,
        max_length: int,
        kv_cache_group_ids: list[int],
        block_pool: BlockPool,
        kv_cache_spec: AscendTurboQuantAttentionSpec,
        drop_eagle_block: bool,
        alignment_tokens: int,
        dcp_world_size: int = 1,
        pcp_world_size: int = 1,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        if getattr(kv_cache_spec, "precision_window", 0):
            return tuple([] for _ in kv_cache_group_ids), 0
        if kv_cache_spec.uses_swa_sink:
            # A fresh request can restore the full exact sink. A longer hit
            # would also need exact tail pages at its own restart position,
            # which the producer's private rotating slots cannot guarantee.
            max_length = min(max_length, kv_cache_spec.block_size)
        blocks, length = super().find_longest_cache_hit(
            block_hashes,
            max_length,
            kv_cache_group_ids,
            block_pool,
            kv_cache_spec,
            drop_eagle_block,
            alignment_tokens,
            dcp_world_size,
            pcp_world_size,
        )
        if kv_cache_spec.uses_swa_sink and (
            length != kv_cache_spec.block_size
            or any(
                not group_blocks or not 0 < group_blocks[0].block_id <= kv_cache_spec.swa_sink_checkpoint_pages
                for group_blocks in blocks
            )
        ):
            return tuple([] for _ in kv_cache_group_ids), 0
        return blocks, length

    def get_num_common_prefix_blocks(self, running_request_id: str) -> int:
        if self.kv_cache_spec.uses_swa_sink:
            return 0
        return super().get_num_common_prefix_blocks(running_request_id)
