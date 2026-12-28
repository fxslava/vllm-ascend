# SPDX-License-Identifier: Apache-2.0
"""Exercise the upstream request staging ring with mocked NPU and pinned storage."""

import sys
import weakref
from types import ModuleType

import numpy as np
import pytest
import torch
from vllm.v1.worker.gpu import buffer_utils
from vllm.v1.worker.gpu.states import RequestState

from vllm_ascend.patch.worker import patch_uva

_POISON = 0x5A


class PinnedAllocator:
    """Track logical host allocations separately from simulated device tensors."""

    def __init__(self):
        self.fail_next = False
        self.sizes = []
        self.empty_bytes = 0
        self.peak = 0
        self._hosts = []

    @property
    def live_bytes(self):
        return sum(size for ref, size in self._hosts if ref() is not None)

    def wrap(self, allocate, *, empty=False):
        def cpu_allocate(*args, **kwargs):
            pinned = kwargs.pop("pin_memory", False)
            if pinned and self.fail_next:
                self.fail_next = False
                raise torch.OutOfMemoryError("pinned host allocation failed")
            if str(kwargs.get("device", "")).startswith("npu"):
                kwargs["device"] = "cpu"
            tensor = allocate(*args, **kwargs)
            if empty:
                tensor.fill_(_POISON)
            if pinned:
                self._hosts.append((weakref.ref(tensor), tensor.nbytes))
                self.sizes.append(tensor.nbytes)
                self.peak = max(self.peak, self.live_bytes)
                if empty:
                    self.empty_bytes += tensor.nbytes
            return tensor

        return cpu_allocate


@pytest.fixture
def allocator(monkeypatch):
    allocator = PinnedAllocator()
    for name in ("zeros", "zeros_like", "empty", "empty_like"):
        monkeypatch.setattr(torch, name, allocator.wrap(getattr(torch, name), empty=name.startswith("empty")))
    monkeypatch.setattr(buffer_utils, "is_uva_available", lambda: True)
    monkeypatch.setattr(patch_uva, "is_uva_available", lambda: False)
    return allocator


def map_host(monkeypatch, *, mapped=True):
    monkeypatch.setattr(patch_uva, "is_uva_available", lambda: True)
    monkeypatch.setitem(sys.modules, "vllm_ascend.vllm_ascend_C", ModuleType("vllm_ascend.vllm_ascend_C"))
    monkeypatch.setattr(
        torch.ops._C_ascend, "get_npu_view_from_cpu_tensor", lambda cpu: cpu if mapped else None, raising=False
    )


@pytest.mark.parametrize("mapped", [False, True])
def test_chunk_capacity_plateaus_and_unused_tail_is_never_read(allocator, monkeypatch, mapped):
    if mapped:
        map_host(monkeypatch)
    pool = buffer_utils.UvaBufferPool(1, torch.int32, max_concurrency=2)

    def submit(pool, n):
        tokens = np.arange(n, dtype=np.int32)
        result = pool.copy_chunks_to_uva([tokens[:2], tokens[2:]], n)
        assert result.tolist() == tokens.tolist()
        return result.data_ptr()

    for n in (3, 5, 9, 2, 17):
        submit(pool, n)
        buf = pool._uva_bufs[pool._curr]
        assert buf._use_real_uva == mapped
        if n == 17:
            assert buf._cpu[n:].tolist() == [_POISON] * 15
            assert buf._uva[n:].tolist() == [_POISON] * 15
    pointers = (submit(pool, 8), submit(pool, 32))
    for step in range(1000):
        assert (submit(pool, 1 + step % 8), submit(pool, 1 + step % 32)) == pointers
    assert allocator.sizes == [4, 4, 16, 32, 64, 128]
    assert sum(allocator.sizes) == 248
    assert allocator.peak == 224
    assert allocator.live_bytes == 160
    assert allocator.empty_bytes == 240
    del buf, pool
    assert allocator.live_bytes == 0


def test_ring_keeps_inflight_prefixes_until_retirement(allocator, monkeypatch):
    pending = []
    original = torch.Tensor.copy_

    def defer(self, source, *, non_blocking=False):
        assert non_blocking
        pending.append((self, source))
        return self

    def retire():
        dst, src = pending.pop(0)
        return original(dst, src).tolist()

    monkeypatch.setattr(torch.Tensor, "copy_", defer)
    pool = buffer_utils.UvaBufferPool(1, torch.int32, max_concurrency=3)
    for value in (11, 12, 13):
        pool.copy_chunks_to_uva([np.full(5, value)], 5)
    assert retire() == [11] * 5
    allocator.fail_next = True
    with pytest.raises(torch.OutOfMemoryError, match="pinned host"):
        pool.copy_chunks_to_uva([np.full(9, 14)], 9)
    assert pool._curr == 0
    assert allocator.live_bytes == 3 * 8 * 4
    pool.copy_chunks_to_uva([np.full(9, 14)], 9)
    assert retire() == [12] * 5
    assert retire() == [13] * 5
    assert retire() == [14] * 9
    assert not pending


def test_device_failure_releases_replacement_and_keeps_old_slot(allocator, monkeypatch):
    pool = buffer_utils.UvaBufferPool(1, torch.int32, max_concurrency=2)

    def reject(*args, **kwargs):
        raise torch.OutOfMemoryError("mirror failed")

    with monkeypatch.context() as context:
        context.setattr(torch, "empty_like", reject)
        with pytest.raises(torch.OutOfMemoryError, match="mirror failed"):
            pool.copy_chunks_to_uva([np.arange(5)], 5)
    assert pool._curr == 0
    assert allocator.live_bytes == 8
    assert pool.copy_chunks_to_uva([np.arange(5)], 5).tolist() == list(range(5))


@pytest.mark.parametrize("placement", ["device", "mapped", "mapping_failed", "cpu"])
def test_staged_destination_uses_only_required_storage(allocator, monkeypatch, placement):
    if placement in ("mapped", "mapping_failed"):
        map_host(monkeypatch, mapped=placement == "mapped")
    rows, length = 8, 1024
    device = torch.device("cpu" if placement == "cpu" else "npu")
    table = buffer_utils.StagedWriteTensor((rows, length), torch.int32, device, 2, True)
    pooled = 2 * (3 * rows + 1) * 4
    expected_mirror = 0 if placement == "device" else rows * length * 4
    assert allocator.live_bytes == pooled + expected_mirror
    assert torch.count_nonzero(table.gpu) == 0
    if placement != "device":
        assert table._uva_buf._use_real_uva == (placement == "mapped")
    assert table.gpu.device.type == "cpu"  # simulated device


def test_request_admission_consumes_only_the_written_prefix(allocator, monkeypatch):
    class ApplyWrites:
        def __getitem__(self, grid):
            def apply(output, stride, indices, starts, values, ends, groups, **kwargs):
                assert ends[-1] == len(values)
                start = 0
                for index, col, end in zip(indices, starts, ends):
                    output.view(-1, stride)[index, col : col + end - start] = values[start:end]
                    start = end

            return apply

    monkeypatch.setattr(buffer_utils, "_apply_write_kernel", ApplyWrites())
    monkeypatch.setattr(buffer_utils, "_DEFAULT_MAX_CONCURRENCY", 2)
    state = RequestState(4, 32, 8, 0, 256, torch.device("npu"))
    pointer = state.all_token_ids.gpu.data_ptr()
    expected = torch.zeros_like(state.all_token_ids.gpu)
    for step in range(40):
        # Admit entire prompts even when their sum exceeds the scheduled chunk budget.
        for req_id, count in (("a", 9 - step % 8), ("b", 2)):
            tokens = [step + i for i in range(count)]
            state.add_request(req_id, count, tokens, 0, 1)
            index = state.req_id_to_index[req_id]
            expected[index, :count] = torch.tensor(tokens)
        state.apply_staged_writes()
        assert state.all_token_ids._staged_write_len == 0
        assert torch.equal(state.all_token_ids.gpu, expected)
        assert state.all_token_ids.gpu.data_ptr() == pointer
        for req_id in ("a", "b"):
            index = state.remove_request(req_id)
            assert index is not None
        assert state.num_reqs == 0

    # Three staged tables and two length mirrors. Only six slots need growth.
    assert len(allocator.sizes) == 34
    assert sum(allocator.sizes) == 536
    assert allocator.peak == 516
    assert allocator.live_bytes == 512
    assert allocator.empty_bytes == 160


def test_direct_sparse_storage_still_starts_at_zero(allocator):
    buf = patch_uva.UvaBufferWrapper((3, 4), torch.int32)
    buf.np[1, 2] = 77
    expected = torch.zeros(3, 4, dtype=torch.int32)
    expected[1, 2] = 77
    assert torch.equal(buf._cpu, expected)
    assert torch.equal(buf.uva(), expected)


def test_multi_group_writer_concatenates_only_live_rows(allocator, monkeypatch):
    device = torch.device("npu")
    writer = buffer_utils.FusedStagedWriter(device, max_writes=4, max_concurrency=2)
    tables = [buffer_utils.StagedWriteTensor((2, 8), torch.int32, device) for _ in range(2)]
    tables[0].stage_write(0, 0, np.array([3, 5, 7]))
    tables[1].stage_write(1, 2, [11, 13])

    def check(ptrs, strides, indices, starts, values, ends, groups, **kwargs):
        assert groups.tolist() == [0, 1]
        assert starts.tolist() == [0, 2]
        assert ends.tolist() == [3, 5]
        assert values.tolist() == [3, 5, 7, 11, 13]

    monkeypatch.setattr(buffer_utils, "_apply_write_kernel", {(2, 1): check})
    writer.apply(tables, torch.empty(2), torch.empty(2))
    assert all(table._staged_write_len == 0 for table in tables)
    buf = writer.contents._uva_bufs[writer.contents._curr]
    assert buf._cpu[5:].tolist() == [_POISON] * 3
