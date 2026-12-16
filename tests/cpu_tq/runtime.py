# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in CPU test runtime. No import-time device registration or patching."""

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.machinery import ModuleSpec
from types import ModuleType
from unittest.mock import patch

import torch
import torch.nn.functional as F


class _CpuNpu(ModuleType):
    """Synchronous CPU substitutes for the stream operations used by the harness."""

    Stream = torch.cpu.Stream
    current_stream = staticmethod(torch.cpu.current_stream)
    stream = staticmethod(torch.cpu.stream)
    synchronize = staticmethod(torch.cpu.synchronize)

    @staticmethod
    def is_available() -> bool:
        return False


class _CpuRuntime(ModuleType):
    device = torch.device("cpu")

    def __init__(self) -> None:
        super().__init__("torch_npu")
        self.__spec__ = ModuleSpec("torch_npu", loader=None, is_package=True)
        self.npu = _CpuNpu("torch_npu.npu")
        self.npu.__spec__ = ModuleSpec("torch_npu.npu", loader=None)

    @staticmethod
    def attention(query, key, value, *, attn_mask=None, is_causal=False, scale=None, enable_gqa=False):
        """Reference attention for [batch, heads, tokens, dim] CPU tensors."""
        for tensor in (query, key, value, attn_mask):
            if tensor is not None and tensor.device.type != "cpu":
                raise ValueError("attention requires CPU tensors")
        return F.scaled_dot_product_attention(
            query, key, value, attn_mask=attn_mask, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa
        )


@contextmanager
def cpu_runtime() -> Iterator[_CpuRuntime]:
    """Install only in an isolated test process. Restore even after an exception."""
    runtime = _CpuRuntime()
    modules = {"torch_npu": runtime, "torch_npu.npu": runtime.npu}
    previous = {name: sys.modules[name] for name in modules if name in sys.modules}
    with patch.object(torch, "npu", runtime.npu, create=True):
        sys.modules.update(modules)
        try:
            yield runtime
        finally:
            # Leave unrelated imports made during model loading intact.
            for name in modules:
                sys.modules.pop(name, None)
            sys.modules.update(previous)


class RamPages:
    """Append-only full-attention cache for one fixed batch, allocated on first use per layer."""

    def __init__(self, block_size: int, max_length: int) -> None:
        if block_size <= 0 or max_length <= 0:
            raise ValueError("block_size and max_length must be positive")
        self.block_size = block_size
        self.max_length = max_length
        self.num_blocks = (max_length + block_size - 1) // block_size
        self._pages: dict[int, torch.Tensor] = {}
        self._lengths: dict[int, int] = {}

    @property
    def nbytes(self) -> int:
        """Allocated K and V bytes, including unused page capacity."""
        return sum(pages.nbytes for pages in self._pages.values())

    @torch.no_grad()
    def update(self, layer_idx: int, key: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Append [batch, heads, tokens, dim] K/V and return views of the populated prefix."""
        if key.device.type != "cpu" or value.device.type != "cpu":
            raise ValueError("RAM cache requires CPU tensors")
        if key.ndim != 4 or key.shape != value.shape or key.dtype != value.dtype or not key.numel():
            raise ValueError("expected matching nonempty rank-4 K/V tensors of the same dtype")
        batch, heads, tokens, dim = key.shape
        start = self._lengths.get(layer_idx, 0)
        end = start + tokens
        if end > self.max_length:
            raise ValueError(f"layer {layer_idx} exceeds cache limit {self.max_length}")
        shape = (2, batch, heads, self.num_blocks, self.block_size, dim)
        if layer_idx not in self._pages:
            self._pages[layer_idx] = torch.empty(shape, dtype=key.dtype, device="cpu")
        pages = self._pages[layer_idx]
        if pages.shape != shape or pages.dtype != key.dtype:
            raise ValueError("cache geometry or dtype changed within a layer")

        # Adjacent page and slot axes allow zero-copy reads across block boundaries.
        keys, values = pages.flatten(3, 4).unbind(0)
        keys[:, :, start:end].copy_(key)
        values[:, :, start:end].copy_(value)
        self._lengths[layer_idx] = end
        return keys[:, :, :end], values[:, :, :end]
