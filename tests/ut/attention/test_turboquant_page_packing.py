# SPDX-License-Identifier: Apache-2.0
"""Protect the mapping from padded scheduler blocks to packed V2 cache planes."""

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheGroupSpec

from vllm_ascend.core.kv_cache_interface import AscendTurboQuantAttentionSpec, turboquant_cache_spec
from vllm_ascend.quantization.methods.kv_cache.turboquant import e8, reference_cache
from vllm_ascend.quantization.methods.kv_cache.turboquant.capacity import CacheCapacityPlan
from vllm_ascend.quantization.methods.kv_cache.turboquant.runtime import TurboQuantRuntime, allocate_pages
from vllm_ascend.quantization.quant_type import QuantType

BLOCK = 1024
PADDED_BYTES = 4 * 1024**2
HEADS = 4
POISON = -91


@pytest.mark.parametrize(
    "codec,window",
    [(QuantType.TURBOQUANT_LM4, 0), (QuantType.TURBOQUANT_E8, 0), (QuantType.TURBOQUANT_E8, 128)],
)
def test_reordered_scheduler_blocks_cover_all_kernel_pages(codec, window):
    dense = FullAttentionSpec(block_size=BLOCK, num_kv_heads=HEADS, head_size=256, dtype=torch.bfloat16)
    spec = turboquant_cache_spec(
        dense, page_size_padded=PADDED_BYTES, codec=codec, uses_swa_sink=bool(window), precision_window=window
    )
    groups = [KVCacheGroupSpec(layer_names=["a"], kv_cache_spec=spec)]
    capacity = CacheCapacityPlan.from_groups(groups, requests=1, state_pool=None)
    config = SimpleNamespace(num_blocks=3, kv_cache_groups=groups)
    runtime = TurboQuantRuntime(config, capacity, 1, AscendTurboQuantAttentionSpec)
    raw = allocate_pages(capacity, config.num_blocks, lambda n: torch.full((n,), POISON, dtype=torch.int8))["a"]
    kernel = BLOCK if spec.uses_e8 else 128
    views = runtime.views("a", raw, spec, 0, kernel)
    runtime.pages["r"] = ([2, 1],)
    if runtime.slots:
        runtime.slots.acquire("r")
    common = SimpleNamespace(offload_dummy=False, num_reqs=1)
    runtime.populate(common, 0, ["r"], kernel)
    table = common.turboquant_block_table_cpu
    slots = (table.flatten()[:, None] * kernel + torch.arange(kernel)).flatten()
    assert torch.equal(slots, torch.arange(3 * BLOCK).view(3, BLOCK)[[2, 1]].flatten())

    plane_bytes = 3 * BLOCK * (272 if spec.uses_e8 else 512)
    for index, plane in enumerate(views[:2]):
        assert plane.data_ptr() == raw.data_ptr() + index * plane_bytes
        assert plane.nbytes == plane_bytes

    if spec.uses_e8:
        _check_e8_packets(views[:2], table)
        end = 2 * plane_bytes
    else:
        assert views[2].data_ptr() == raw.data_ptr() + 2 * plane_bytes
        _check_lm4_pages(views, table, slots)
        end = 2 * plane_bytes + 3 * BLOCK * 32

    # ID zero is untouched in every plane, including the slot-major LM4 scale records.
    for plane in views[: 2 if spec.uses_e8 else 3]:
        assert plane.view(torch.int8).flatten()[: plane.nbytes // 3].eq(POISON).all()
    if window:
        assert views[2].data_ptr() == raw.data_ptr() + end
        assert raw.numel() == end + 2 * window * HEADS * 256 * 2
    else:
        assert raw.numel() == 3 * PADDED_BYTES
    assert raw[end:].eq(POISON).all()


def _check_lm4_pages(views, table, slots):
    rows = torch.arange(2 * BLOCK)
    # One marker per kernel page. Equal nibbles survive NZ unpack/repack unchanged.
    markers = ((rows // 128) * 17).to(torch.uint8)
    for plane, pattern in zip(views[:2], (markers, ~markers)):
        plane.view(torch.uint8)[slots[::128] // 128] = pattern[::128, None, None, None]
    expected = rows[:, None].float() + torch.arange(2 * HEADS) / 8
    views[2].view(-1, 2 * HEADS)[slots] = expected
    key, ks, value, vs = reference_cache.gather_pages_nz(*views, table)
    for packed, pattern in ((key, markers), (value, ~markers)):
        assert packed.view(torch.uint8).eq(pattern[None, :, None, None]).all()
    assert torch.equal(torch.cat((ks, vs), dim=-1)[0], expected)


def _check_e8_packets(planes, table):
    plan = e8.prepare_batch(
        table,
        torch.tensor([2 * BLOCK]),
        torch.ones(1, dtype=torch.int32),
        num_tokens=1,
        num_blocks=3,
        block_size=BLOCK,
        num_kv_heads=HEADS,
        device=table.device,
        use_reader=True,
    ).requests[0]
    ids = torch.arange(3 * 16 * HEADS).view(3, 16, HEADS)[[2, 1]].flatten(0, 1)
    assert torch.equal(plan.packet_ids, ids)
    assert torch.equal(plan.reader_offsets, ids.T * 4352)
    for index, plane in enumerate(planes):
        scales = torch.arange(ids.numel() * 64).view(-1, 64).float() + index
        labels = scales.unsqueeze(-1).expand(-1, -1, 32).to(torch.uint16)
        plane[1:] = e8.pack_packets(labels, scales).view_as(plane[1:])
        packed = plane.view(-1, 4352)[plan.packet_ids.flatten()]
        actual_labels, actual_scales = e8.unpack_packets(packed)
        order = ids.flatten() - 16 * HEADS
        assert torch.equal(actual_labels.view(torch.int16), labels.view(torch.int16)[order])
        assert torch.equal(actual_scales, scales[order])
