"""Private V2 allocation accounting. Shared dense and DSA planners stay outside this path."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import torch
from vllm.utils.math_utils import round_up
from vllm.utils.mem_constants import MiB_bytes

from vllm_ascend.quantization.methods.kv_cache.turboquant.gqa import TURBOQUANT_KERNEL_BLOCK_SIZE
from vllm_ascend.quantization.methods.kv_cache.turboquant.layout import (
    TURBOQUANT_PLANES,
    FixedReserve,
    StateGeometry,
    uses_compact_pages,
)

# Budget a fresh allocation under torch_npu's default expandable segments.
# Include one allocator block for alignment and bookkeeping before segment rounding.
_ALLOCATOR_BLOCK = 512
_SMALL_SEGMENT = 2 * MiB_bytes
_LARGE_SEGMENT = 20 * MiB_bytes


def group_layers(group: Any) -> Iterator[tuple[str, Any]]:
    """Follow scheduler order even for heterogeneous per-layer wrappers."""
    spec = group.kv_cache_spec
    layers = getattr(spec, "kv_cache_specs", None)
    for name in group.layer_names:
        yield name, layers[name] if isinstance(layers, Mapping) else spec


@dataclass(frozen=True)
class MambaPool:
    """Recurrent regions indexed by global block or by a persistent V2 request row."""

    layer_indices: dict[str, int]
    page_size_bytes: int
    request_capacity: int | None = None
    group_ids: tuple[int, ...] = ()

    def row_count(self, blocks: int) -> int:
        # Row zero is reserved for padding and dummy writes in every layer.
        return blocks if self.request_capacity is None else self.request_capacity + 1

    @property
    def bytes_per_row(self) -> int:
        return (max(self.layer_indices.values()) + 1) * self.page_size_bytes

    @property
    def bytes_per_block(self) -> int:
        return self.bytes_per_row if self.request_capacity is None else 0

    @property
    def fixed_bytes(self) -> int:
        return self.row_count(0) * self.bytes_per_row

    @classmethod
    def from_groups(
        cls, groups: list, state_type: type, packed_type: type, *, compact_full: bool
    ) -> "MambaPool | None":
        indices = {}
        state = None
        has_attention = False
        for group in groups:
            index = 0
            for name, spec in group_layers(group):
                if type(spec) is state_type:
                    if state is not None and spec != state:
                        return None
                    state = spec
                    indices[name] = index
                    index += 1
                elif isinstance(spec, packed_type) and uses_compact_pages(spec, compact_full=compact_full):
                    has_attention = True
                else:
                    return None
        if not has_attention or not indices:
            return None
        return cls(indices, StateGeometry.from_spec(state, compact=True).stride)


@dataclass(frozen=True)
class AllocationGroup:
    """A private layer or a shared recurrent backing allocated exactly once."""

    physical_bytes_per_block: int
    reserve: FixedReserve = FixedReserve()

    def allocation_bytes(self, blocks: int) -> int:
        if blocks < 0:
            raise ValueError("KV block count must be nonnegative")
        return blocks * self.physical_bytes_per_block + self.reserve.total

    @classmethod
    def from_spec(cls, spec: Any, requests: int, *, compact_full: bool) -> "AllocationGroup":
        size = getattr(spec, "physical_page_size_bytes", None)
        if size is None:
            size = spec.page_size_bytes
        elif compact_full and uses_compact_pages(spec, compact_full=compact_full):
            # Includes the LM4 scale plane or the scales inside each E8 packet.
            size = spec.real_page_size_bytes
        return cls(size, FixedReserve.from_spec(spec, requests))


@dataclass(frozen=True)
class DeferredPrefillGeometry:
    """Worker-local BF16 pages, independent of scheduler and recurrent page padding."""

    layer_names: tuple[str, ...]
    requested_tokens: int
    num_kv_heads: int
    head_size: int
    dtype: torch.dtype = torch.bfloat16
    page_size: int = TURBOQUANT_KERNEL_BLOCK_SIZE

    def __post_init__(self):
        if type(self.requested_tokens) is not int or self.requested_tokens <= 0:
            raise ValueError("A deferred prefill pool requires a positive integer token count")
        if self.reserved_bytes > torch.iinfo(torch.int64).max:
            raise ValueError("Deferred prefill token capacity exceeds addressable device memory")

    @property
    def capacity_tokens(self) -> int:
        return round_up(self.requested_tokens, self.page_size)

    @property
    def num_pages(self) -> int:
        return self.capacity_tokens // self.page_size

    @property
    def bytes_per_token(self) -> int:
        return len(self.layer_names) * TURBOQUANT_PLANES * self.num_kv_heads * self.head_size * self.dtype.itemsize

    @property
    def kv_bytes(self) -> int:
        return self.capacity_tokens * self.bytes_per_token

    @property
    def nbytes(self) -> int:
        # One destination map shared by all layers. LM4 uses an int32 view of the same allocation.
        return self.kv_bytes + self.capacity_tokens * torch.int64.itemsize

    @property
    def reserved_bytes(self) -> int:
        size = self.nbytes + _ALLOCATOR_BLOCK
        return round_up(size, _SMALL_SEGMENT if size <= MiB_bytes else _LARGE_SEGMENT)

    @classmethod
    def from_groups(cls, groups: list, tokens: int) -> "DeferredPrefillGeometry":
        # Worker specs already reflect pipeline ownership and TP sharding or replication of KV heads.
        layers = [
            (index, name, spec)
            for index, group in enumerate(groups)
            for name, spec in group_layers(group)
            if hasattr(spec, "physical_page_size_bytes")
        ]
        if len({index for index, _, _ in layers}) != 1:
            raise ValueError("Deferred prefill requires a single TurboQuant attention group")
        first = layers[0][2]
        heads, size = first.num_kv_heads, first.head_size
        if (
            heads <= 0
            or size <= 0
            or any(
                spec.dtype != torch.bfloat16
                or spec.num_kv_heads != heads
                or spec.head_size != size
                or getattr(spec, "head_size_v", size) != size
                for _, _, spec in layers
            )
        ):
            raise ValueError("Deferred prefill requires homogeneous BF16 attention layers with matching K/V geometry")
        names = tuple(name for _, name, _ in layers)
        return cls(names, tokens, heads, size, first.dtype)


@dataclass(frozen=True)
class CacheCapacityPlan:
    """Translate a physical byte budget to the scheduler's overlaid block IDs."""

    scheduler_bytes_per_block: int
    private: dict[str, AllocationGroup]
    state_pool: MambaPool | None
    deferred: DeferredPrefillGeometry | None = None

    @staticmethod
    def layer_specs(groups: list) -> list:
        return [spec for group in groups for _, spec in group_layers(group)]

    @classmethod
    def from_groups(
        cls,
        groups: list,
        requests: int,
        state_pool: MambaPool | None,
        *,
        compact_full: bool = False,
        deferred_prefill_tokens: int = 0,
    ) -> "CacheCapacityPlan":
        private = {}
        scheduler = 0
        seen = set()
        packed = any(hasattr(layer, "physical_page_size_bytes") for layer in cls.layer_specs(groups))
        for group in groups:
            group_bytes = 0
            for name, layer in group_layers(group):
                if name in seen:
                    raise ValueError(f"Duplicate KV layer {name}")
                seen.add(name)
                group_bytes += layer.page_size_bytes
                if state_pool is None or name not in state_pool.layer_indices:
                    if packed and hasattr(layer, "shapes") and hasattr(layer, "dtypes"):
                        private[name] = AllocationGroup(StateGeometry.from_spec(layer, compact=False).stride)
                    else:
                        private[name] = AllocationGroup.from_spec(layer, requests, compact_full=compact_full)
            scheduler = max(scheduler, group_bytes)
        deferred = (
            DeferredPrefillGeometry.from_groups(groups, deferred_prefill_tokens) if deferred_prefill_tokens else None
        )
        return cls(scheduler, private, state_pool, deferred)

    @property
    def physical_bytes_per_block(self) -> int:
        pooled = self.state_pool.bytes_per_block if self.state_pool else 0
        return pooled + sum(layer.physical_bytes_per_block for layer in self.private.values())

    @property
    def ring_bytes(self) -> int:
        return sum(layer.reserve.total for layer in self.private.values())

    @property
    def fixed_bytes(self) -> int:
        state = self.state_pool.fixed_bytes if self.state_pool else 0
        return state + self.ring_bytes + (self.deferred.reserved_bytes if self.deferred else 0)

    def allocation_bytes(self, blocks: int) -> int:
        if blocks < 0:
            raise ValueError("KV block count must be nonnegative")
        return self.fixed_bytes + blocks * self.physical_bytes_per_block

    def scheduler_budget(self, available: int) -> int:
        if available < self.fixed_bytes:
            raise ValueError(
                f"TurboQuant needs {self.fixed_bytes} bytes for exact KV rings, checkpoints, state and prefill, "
                f"but the available KV cache budget is {available} bytes"
            )
        remaining = available - self.fixed_bytes
        physical = self.physical_bytes_per_block
        if self.deferred and remaining < physical:
            raise ValueError(
                f"Deferred prefill for {self.deferred.requested_tokens} tokens leaves {remaining} bytes, "
                f"less than one persistent KV block ({physical} bytes). Reduce turboquant_deferred_prefill_tokens."
            )
        if self.state_pool and self.state_pool.request_capacity is not None and remaining < physical:
            raise ValueError(
                f"TurboQuant state reserve leaves {remaining} bytes, less than one persistent KV block "
                f"({physical} bytes). Reduce max_num_seqs or increase the KV cache budget."
            )
        scheduler = self.scheduler_bytes_per_block
        if scheduler and physical and physical != scheduler:
            return remaining * scheduler // physical
        return remaining
