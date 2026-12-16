# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib
import sys
import unittest

import torch

from tests.cpu_tq.runtime import RamPages, cpu_runtime


class TestCpuRuntime(unittest.TestCase):
    def test_scoped_shim(self):
        previous = sys.modules.get("torch_npu")
        previous_npu = getattr(torch, "npu", None)
        with self.assertRaisesRegex(RuntimeError, "cleanup"), cpu_runtime() as runtime:
            self.assertIs(importlib.import_module("torch_npu"), runtime)
            self.assertIs(importlib.import_module("torch_npu.npu"), torch.npu)
            self.assertEqual(runtime.device, torch.device("cpu"))
            self.assertFalse(torch.npu.is_available())
            stream = torch.npu.Stream()
            with torch.npu.stream(stream):
                self.assertIs(torch.npu.current_stream(), stream)
                torch.npu.synchronize()
            raise RuntimeError("cleanup")
        self.assertIs(sys.modules.get("torch_npu"), previous)
        self.assertIs(getattr(torch, "npu", None), previous_npu)

    def test_causal_attention(self):
        query = torch.zeros(1, 2, 2, 1)
        key = torch.zeros(1, 1, 2, 1)
        value = torch.tensor([[[[2.0], [4.0]]]])
        with cpu_runtime() as runtime:
            actual = runtime.attention(query, key, value, is_causal=True, enable_gqa=True)
            expected = torch.tensor([[[[2.0], [3.0]]]]).expand_as(query)
            torch.testing.assert_close(actual, expected)
            with self.assertRaisesRegex(ValueError, "CPU"):
                runtime.attention(query.to("meta"), key, value)

    def test_cache_pages(self):
        cache = RamPages(block_size=2, max_length=5)
        self.assertEqual(cache.nbytes, 0)
        key = torch.arange(60).reshape(2, 5, 3, 2).transpose(1, 2)
        value = -key
        first, _ = cache.update(3, key[:, :, :1], value[:, :, :1])
        self.assertEqual(cache.nbytes, 2 * 2 * 3 * 6 * 2 * key.element_size())
        cache.update(7, value, key)
        keys, values = cache.update(3, key[:, :, 1:], value[:, :, 1:])
        self.assertEqual(first.data_ptr(), keys.data_ptr())
        torch.testing.assert_close(keys, key)
        torch.testing.assert_close(values, value)
        with self.assertRaisesRegex(ValueError, "limit"):
            cache.update(3, first, first)

    def test_cache_validation(self):
        for size, limit in ((0, 4), (2, -1)):
            with self.assertRaises(ValueError):
                RamPages(size, limit)
        cache = RamPages(2, 2)
        key = torch.ones(1, 1, 1, 2)
        cache.update(0, key, key)
        for invalid in (key.squeeze(), key.double(), key.to("meta"), key.expand(2, -1, -1, -1)):
            with self.assertRaises(ValueError):
                cache.update(0, invalid, invalid)
        with self.assertRaises(ValueError):
            cache.update(0, key, key.double())
        keys, _ = cache.update(0, -key, key)
        torch.testing.assert_close(keys, torch.cat([key, -key], dim=2))

    def test_masked_mixed_rows(self):
        # One decode query and two prefill queries with different visible prefixes.
        # Masks are supplied explicitly. This tests attention, not metadata construction.
        query = torch.zeros(1, 2, 3, 1)
        key = torch.zeros(1, 1, 4, 1)
        value = torch.tensor([[[[2.0], [4.0], [10.0], [20.0]]]])
        mask = torch.tensor([[True, True, False, False], [False, False, True, False], [False, False, True, True]])
        with cpu_runtime() as outer:
            with cpu_runtime() as inner:
                actual = inner.attention(query, key, value, attn_mask=mask, enable_gqa=True)
            self.assertIs(sys.modules["torch_npu"], outer)
            self.assertIs(sys.modules["torch_npu.npu"], torch.npu)
            torch.testing.assert_close(actual, torch.tensor([3.0, 10.0, 15.0]).view(1, 1, 3, 1).expand_as(query))
            with self.assertRaisesRegex(ValueError, "CPU"):
                outer.attention(query, key, value, attn_mask=mask.to("meta"))
