"""Exercise physical ownership independently of scheduler ordering and codec choice."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.quantization.methods.kv_cache.turboquant.capacity import DeferredPrefillGeometry
from vllm_ascend.quantization.methods.kv_cache.turboquant.deferred import DeferredPrefillPool


def test_contiguous_reservation_and_layer_ownership():
    geometry = DeferredPrefillGeometry(("first", "last"), 257, 2, 128)
    pool = DeferredPrefillPool(geometry, torch.device("cpu"))
    addresses = pool.storage.data_ptr(), pool.mapping.data_ptr()
    assert pool.storage.nbytes + pool.mapping.nbytes == geometry.nbytes
    assert pool.storage.untyped_storage().nbytes() == geometry.nbytes
    assert pool.mapping.data_ptr() == pool.storage.data_ptr() + geometry.kv_bytes
    assert geometry.capacity_tokens == 384
    for rid in ("a", "b", "c"):
        assert pool.reserve(rid, geometry.page_size)
    pool.release("a")
    pool.release("c")
    assert not pool.reserve("d", geometry.page_size + 1)
    pool.release("b")
    assert pool.reserve("d", 3 * geometry.page_size)
    step = pool.step("d", 0, 7)
    key, value = step.consume("first")
    key.fill_(1)
    value.fill_(2)
    with pytest.raises(RuntimeError, match="repeated"):
        step.consume("first")
    with pytest.raises(RuntimeError, match="every attention layer"):
        pool.commit(step)
    step.consume("last")[0].fill_(3)
    pool.commit(step)
    with pytest.raises(RuntimeError, match="skip"):
        pool.step("d", 8, 10)
    step = pool.step("d", 7, 10)
    assert step.consume("last")[0][:7].eq(3).all()
    key, value = step.consume("first")
    assert key[:7].eq(1).all() and value[:7].eq(2).all()
    pool.commit(step)
    pool.release("d")
    assert addresses == (pool.storage.data_ptr(), pool.mapping.data_ptr())


@pytest.mark.parametrize("e8", [True, False])
def test_final_map_is_private_and_rejects_stale_ownership(e8):
    pool = DeferredPrefillPool(DeferredPrefillGeometry(("a",), 512, 1, 128), torch.device("cpu"))
    assert pool.reserve("x", 129) and pool.reserve("y", 129)
    x = pool.step("x", 0, 129)
    y = pool.step("y", 0, 129)
    for invalid in ([0], [1, 1], [1, -1], [1, 4]):
        with pytest.raises(ValueError, match="mapped"):
            x.prepare(torch.tensor(invalid), 4, 128, 0, e8)
    x.prepare(torch.tensor([3, 0]), 4, 128, 0, e8)
    y.prepare(torch.tensor([1, 2]), 4, 128, 2, e8)
    assert x.slots.dtype == (torch.int64 if e8 else torch.int32)
    assert x.slots.tolist() == [*range(384, 512), 0]
    assert y.slots.tolist() == list(range(128, 255))
    pool.release("x")
    assert pool.reserve("z", 129)
    with pytest.raises(RuntimeError, match="Stale"):
        x.prepare(torch.tensor([3, 0]), 4, 128, 0, e8)


def test_pool_orders_cross_stream_reuse_without_host_wait(monkeypatch):
    pool = DeferredPrefillPool(DeferredPrefillGeometry(("a",), 1, 1, 128), torch.device("cpu"))
    previous, current = Mock(), Mock()
    pool.storage = SimpleNamespace(device=SimpleNamespace(type="npu"))
    npu = SimpleNamespace(current_stream=Mock(side_effect=[previous, previous, current]))
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    pool.order_stream()
    pool.order_stream()
    previous.wait_stream.assert_not_called()
    pool.order_stream()
    current.wait_stream.assert_called_once_with(previous)
    previous.synchronize.assert_not_called()
    current.synchronize.assert_not_called()
