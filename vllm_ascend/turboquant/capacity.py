# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Private V2 allocation accounting. Shared dense and DSA planners stay outside this path."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from vllm_ascend.turboquant.layout import FixedReserve, StateGeometry


def group_layers(group: Any) -> Iterator[tuple[str, Any]]:
    """Follow scheduler order even for heterogeneous per-layer wrappers."""
    spec = group.kv_cache_spec
    layers = getattr(spec, "kv_cache_specs", None)
    for name in group.layer_names:
        yield name, layers[name] if isinstance(layers, Mapping) else spec


@dataclass(frozen=True)
class E8MambaPool:
    """Recurrent groups overlay by layer ordinal. Packet planes stay private."""

    layer_indices: dict[str, int]
    page_size_bytes: int

    @property
    def bytes_per_block(self) -> int:
        return (max(self.layer_indices.values()) + 1) * self.page_size_bytes

    @classmethod
    def from_groups(cls, config: Any, groups: list, state_type: type, packed_type: type) -> "E8MambaPool | None":
        indices = {}
        state = None
        has_e8 = False
        for group in groups:
            index = 0
            for name, spec in group_layers(group):
                if type(spec) is state_type:
                    if state is not None and spec != state:
                        return None
                    state = spec
                    indices[name] = index
                    index += 1
                elif isinstance(spec, packed_type) and spec.uses_e8 and spec.precision_window:
                    has_e8 = True
                else:
                    return None
        if not has_e8 or not indices or config.kv_transfer_config is not None:
            return None
        layout = config.cache_config.get_resolved_kv_cache_layout()
        if not (layout.is_layer_compact and layout.is_block_compact):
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
    def from_spec(cls, spec: Any, requests: int) -> "AllocationGroup":
        return cls(
            getattr(spec, "physical_page_size_bytes", spec.page_size_bytes), FixedReserve.from_spec(spec, requests)
        )


@dataclass(frozen=True)
class CacheCapacityPlan:
    """Translate a physical byte budget to the scheduler's overlaid block IDs."""

    scheduler_bytes_per_block: int
    private: dict[str, AllocationGroup]
    state_pool: E8MambaPool | None

    @staticmethod
    def layer_specs(groups: list) -> list:
        return [spec for group in groups for _, spec in group_layers(group)]

    @classmethod
    def from_groups(cls, groups: list, requests: int, state_pool: E8MambaPool | None) -> "CacheCapacityPlan":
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
                        private[name] = AllocationGroup.from_spec(layer, requests)
            scheduler = max(scheduler, group_bytes)
        return cls(scheduler, private, state_pool)

    @property
    def physical_bytes_per_block(self) -> int:
        pooled = self.state_pool.bytes_per_block if self.state_pool else 0
        return pooled + sum(layer.physical_bytes_per_block for layer in self.private.values())

    @property
    def fixed_bytes(self) -> int:
        return sum(layer.reserve.total for layer in self.private.values())

    def allocation_bytes(self, blocks: int) -> int:
        if blocks < 0:
            raise ValueError("KV block count must be nonnegative")
        return self.fixed_bytes + blocks * self.physical_bytes_per_block

    def scheduler_budget(self, available: int) -> int:
        if available < self.fixed_bytes:
            raise ValueError(
                f"TurboQuant needs {self.fixed_bytes} bytes for exact KV rings and checkpoints, "
                f"but the available KV cache budget is {available} bytes"
            )
        remaining = available - self.fixed_bytes
        physical = self.physical_bytes_per_block
        scheduler = self.scheduler_bytes_per_block
        if scheduler and physical and physical != scheduler:
            return remaining * scheduler // physical
        return remaining
