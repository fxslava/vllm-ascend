# SPDX-License-Identifier: Apache-2.0
"""Exercise V2 request ownership and upstream row staging on CPU."""

import random
from copy import deepcopy

import numpy as np
import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.worker.gpu import states

from tests.ut.ops.test_gdn_attn_builder import BatchSpec, _make_builder, create_common_attn_metadata
from vllm_ascend.quantization.methods.kv_cache.turboquant.layout import StateGeometry
from vllm_ascend.quantization.methods.kv_cache.turboquant.runtime import state_views
from vllm_ascend.worker.v2.block_table import AscendBlockTables
from vllm_ascend.worker.v2.states import AscendRequestState

_REQUESTS = 8
_STATE_GROUPS = (0, 2, 3)
_ATTENTION = 1
_STEPS = 128
_RETIRE_INTERVAL = 5


class _HostBuffer:
    """Replace pinned buffers and DMA only. Keep upstream append and row ownership."""

    def __init__(self, shape, **kwargs):
        self.np = self.gpu = np.zeros(shape, dtype=np.int32)

    def stage_write(self, row, start, values):
        self.np[row, start : start + len(values)] = values

    def stage_write_elem(self, row, value):
        self.np[row] = value


@pytest.fixture
def tables():
    tables = AscendBlockTables.__new__(AscendBlockTables)
    tables.max_num_reqs = _REQUESTS
    tables.num_kv_cache_groups = len(_STATE_GROUPS) + 1
    tables.num_blocks = _HostBuffer((tables.num_kv_cache_groups, _REQUESTS))
    tables.block_tables = [_HostBuffer((_REQUESTS, width)) for width in (1, 2, 1, 1)]
    tables.bind_recurrent_rows(_STATE_GROUPS, _REQUESTS)
    return tables


def _reference(tokens, group):
    # Recompute the entire causal convolution and gated state by request.
    history = [0, 0, *tokens]
    result = 0.0
    for i, token in enumerate(tokens):
        result = result / 2 + group + token + history[i] - history[i + 1]
    return result


def _retire(pending, layers):
    # Model stream order even after several host-side row reassignments.
    for group, slot, fresh, tokens, expected in pending:
        conv, state = layers[group]
        if fresh:
            conv[slot].zero_()
            state[slot].zero_()
        for token in tokens:
            state[slot].mul_(0.5).add_(group + token + float(conv[slot, 0]) - float(conv[slot, 1]))
            conv[slot, 0] = conv[slot, 1]
            conv[slot, 1] = token
        assert float(state[slot, 0]) == pytest.approx(expected, abs=1e-5)
    pending.clear()


def test_recycled_request_rows_match_recomputation(monkeypatch, tables):
    monkeypatch.setattr(states, "UvaBackedTensor", _HostBuffer)
    monkeypatch.setattr(states, "StagedWriteTensor", _HostBuffer)
    owners = AscendRequestState(_REQUESTS, _STEPS, _REQUESTS, 0, 32, torch.device("cpu"))
    spec = MambaSpec(block_size=_STEPS, shapes=((2,), (1,)), dtypes=(torch.bfloat16, torch.float32))
    stride = StateGeometry.from_spec(spec, compact=True).stride
    backing = torch.full((len(_STATE_GROUPS), (_REQUESTS + 1) * stride), -1, dtype=torch.int8)
    layers = {g: state_views(raw, spec, _REQUESTS + 1, True) for g, raw in zip(_STATE_GROUPS, backing, strict=True)}
    addresses = [t.data_ptr() for pair in layers.values() for t in pair]

    rng = random.Random(48016)
    sparse_ids = iter(rng.sample(range(1, 1 << 24), _STEPS * _REQUESTS * (tables.num_kv_cache_groups + 1)))
    histories = {}
    blocks = {}
    pending = []
    for step in range(_STEPS):
        # Cancel one request, preempt another and stream one continuation.
        fresh = []
        if step:
            cancelled, preempted, streaming = rng.sample(list(histories), 3)
            for rid in sorted((cancelled, preempted)):
                owners.remove_request(rid)
            del histories[cancelled], blocks[cancelled]
            fresh.append(preempted)
        while len(histories) < _REQUESTS:
            rid = f"request-{step}-{len(histories)}"
            histories[rid] = []
            fresh.append(rid)
        for rid in fresh:
            blocks[rid] = tuple([next(sparse_ids)] for _ in range(tables.num_kv_cache_groups))
        next_tokens = {rid: rng.randrange(1, 32) for rid in histories}
        admissions = fresh.copy()
        if step:
            admissions.append(streaming)
        rng.shuffle(admissions)
        for rid in admissions:
            previous = owners.remove_request(rid)
            prior = histories[rid]
            owners.add_request(rid, len(prior) + 1, [*prior, next_tokens[rid]], 0 if rid in fresh else len(prior), 1)
            row = owners.req_id_to_index[rid]
            if previous is not None:
                assert row == previous
            logical = deepcopy(blocks[rid])
            tables.append_block_ids(row, blocks[rid], overwrite=True)
            assert blocks[rid] == logical
            extra = next(sparse_ids)
            tables.append_block_ids(row, ([], [extra], [], []), overwrite=False)
            assert tables.block_tables[_ATTENTION].np[row].tolist() == [*logical[_ATTENTION], extra]

        if not step:
            with pytest.raises(AssertionError, match="No free indices"):
                owners.add_request("overflow", 1, [1], 0, 1)
        for rid in rng.sample(list(histories), _REQUESTS):
            history = histories[rid]
            history.append(next_tokens[rid])
            row = owners.req_id_to_index[rid]
            for group in _STATE_GROUPS:
                slot = int(tables.block_tables[group].np[row, 0])
                assert slot == row + 1
                tokens = history.copy() if rid in fresh else history[-1:]
                pending.append((group, slot, rid in fresh, tokens, _reference(history, group)))
        if (step + 1) % _RETIRE_INTERVAL == 0:
            _retire(pending, layers)
    _retire(pending, layers)
    assert backing[:, :stride].eq(-1).all()
    assert addresses == [t.data_ptr() for pair in layers.values() for t in pair]


@pytest.mark.parametrize("ids", [[], [0], [-1], [3, 5]])
def test_invalid_recurrent_row_is_rejected_before_staging(tables, ids):
    with pytest.raises(ValueError):
        tables.append_block_ids(0, ([7], [9], [11], ids), overwrite=True)
    assert not tables.num_blocks.np.any()


def test_projection_guards_and_null_redirect(tables):
    logical = ([100], [200], [300], [400])
    with pytest.raises(ValueError):
        tables.bind_recurrent_rows(_STATE_GROUPS, _REQUESTS + 1)
    for row in (-1, _REQUESTS):
        with pytest.raises(ValueError):
            tables.append_block_ids(row, logical, overwrite=True)
    with pytest.raises(ValueError):
        tables.append_block_ids(0, logical[:-1], overwrite=True)
    with pytest.raises(ValueError):
        tables.append_block_ids(0, ([], [13], [], [99]), overwrite=False)
    assert not tables.num_blocks.np.any()
    tables.redirect_writes_to_null_block = True
    tables.append_block_ids(0, logical, overwrite=True)
    assert all(not table.np.any() for table in tables.block_tables)
    assert tables.num_blocks.np[:, 0].tolist() == [1, 1, 1, 1]


def test_gdn_decode_reuses_graph_inputs_after_reorder(tables):
    device = torch.device("cpu")
    builder = _make_builder(
        device=device, num_heads=32, num_speculative_tokens=0, cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY
    )
    for row in (0, 7):
        tables.append_block_ids(row, ([100 + row], [52 + row], [410 + row], [902 + row]), overwrite=True)
    common = create_common_attn_metadata(BatchSpec([12, 14], [1, 1]), 16, device)
    addresses = set()
    for order in ([7, 0], [0, 7], [7, 0]):
        common.block_table_tensor.copy_(torch.from_numpy(tables.block_tables[2].np[order]))
        metadata = builder.build(0, common)
        indices = metadata.non_spec_state_indices_tensor
        assert indices.tolist() == [row + 1 for row in order]
        addresses.add(indices.data_ptr())
    assert len(addresses) == 1
