# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill visibility and production dispatch against independent dense oracles."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.helpers.turboquant import make_cache
from tests.ut.attention.test_turboquant_hybrid_config import _engine_config, _platform_function
from vllm_ascend.attention import turboquant_e8 as e8
from vllm_ascend.attention import turboquant_ops, turboquant_v1
from vllm_ascend.attention.swa_sink_prefill import (
    SWA_SINK_PREFILL_DENSE_BLOCK_SIZE,
    SwaSinkPrefillBuffers,
    SwaSinkPrefillConfig,
    prefill_tiles,
)
from vllm_ascend.attention.turboquant_codec import TurboQuantEmulator
from vllm_ascend.attention.turboquant_config import TurboQuantOpsConfig
from vllm_ascend.attention.turboquant_ops import TurboQuantOpsAdapter
from vllm_ascend.attention.turboquant_reference_cache import decode_e8_labels


def _config(**values):
    return SimpleNamespace(additional_config={"swa_sink_prefill": values}, parallel_config=SimpleNamespace())


@pytest.mark.parametrize("mode", ["none", "LM4", "E8"])
@pytest.mark.parametrize("enabled", [False, True])
def test_configuration_is_independent_of_quantizer(monkeypatch, mode, enabled):
    monkeypatch.setenv("ENABLE_TURBOQUANT", "0" if mode == "none" else "1")
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", "0" if mode == "none" else mode)
    config = SwaSinkPrefillConfig.from_vllm_config(_config(enabled=enabled, sink_tokens=3, swa_window=7))
    assert config == SwaSinkPrefillConfig(enabled, 3, 7)


@pytest.mark.parametrize("mode", ["off", "only", "LM4", "E8"])
def test_engine_validation_accepts_all_four_modes(monkeypatch, mode):
    monkeypatch.setenv("ENABLE_TURBOQUANT", "1" if mode in ("LM4", "E8") else "0")
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", mode if mode in ("LM4", "E8") else "0")
    monkeypatch.delenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", raising=False)
    monkeypatch.setattr(turboquant_ops, "turboquant_e8_standalone_supported", lambda: True)
    config = _engine_config()
    config.additional_config = {"swa_sink_prefill": {"enabled": mode != "off", "sink_tokens": 3, "swa_window": 7}}
    _platform_function("_validate_turboquant_config")(config)


def test_metadata_builder_attaches_mask_plan_independently_of_backend():
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/attention/attention_v1.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AscendAttentionMetadataBuilder"
    )
    build = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "build")
    namespace = {
        "torch": torch,
        "AscendAttentionState": turboquant_v1.AscendAttentionState,
        "CrossAttentionSpec": type("CrossAttentionSpec", (), {}),
        "_select_seq_lens": lambda common, **kwargs: common.seq_lens,
    }
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), build],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    buffers = SwaSinkPrefillBuffers(SwaSinkPrefillConfig(True, 3, 7), 513, torch.device("cpu"))
    builder = SimpleNamespace(
        pcp_enabled=False,
        kv_cache_spec=object(),
        speculative_config=None,
        vllm_config=object(),
        attn_mask_builder=SimpleNamespace(get_attention_mask=lambda *args: None),
        model_config=SimpleNamespace(runner_type="generate"),
        device=torch.device("cpu"),
        metadata_cls=SimpleNamespace,
        _swa_sink_prefill_buffers=buffers,
        _split_decodes_and_prefills=lambda common: (0, 1, 0, 129),
        _build_backend_metadata=lambda *args, **kwargs: {"codec_sentinel": "E8 or LM4"},
    )
    common = SimpleNamespace(
        num_reqs=1,
        num_actual_tokens=129,
        query_start_loc_cpu=torch.tensor([0, 129]),
        query_start_loc=torch.tensor([0, 129]),
        seq_lens=torch.tensor([513]),
        slot_mapping=torch.arange(129),
        block_table_tensor=torch.zeros(1, 5),
        max_query_len=129,
        causal=True,
        attn_state=turboquant_v1.AscendAttentionState.PrefillCacheHit,
    )
    # This gate tests metadata wiring without an accelerator pinned allocator.
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
        metadata = namespace["build"](builder, 0, common)
        assert metadata.swa_sink_prefill.buffers is buffers
        assert metadata.swa_sink_prefill.requests[0].context_length == 513
        assert metadata.codec_sentinel == "E8 or LM4"
        common.attn_state = turboquant_v1.AscendAttentionState.DecodeOnly
        assert namespace["build"](builder, 0, common).swa_sink_prefill is None
        common.attn_state = turboquant_v1.AscendAttentionState.PrefillCacheHit
        builder._swa_sink_prefill_buffers = None
        assert namespace["build"](builder, 0, common).swa_sink_prefill is None


@pytest.mark.parametrize(
    "values,match",
    [
        ({"enabled": 1}, "boolean"),
        ({"enabled": "true"}, "boolean"),
        ({"sink_tokens": -1}, "sink_tokens"),
        ({"sink_tokens": True}, "sink_tokens"),
        ({"swa_window": 0}, "swa_window"),
        ({"swa_window": -1}, "swa_window"),
        ({"swa_window": 1.5}, "swa_window"),
        ({"sink_tokens": 1 << 31}, "sink_tokens"),
        ({"window": 7}, "Unknown"),
    ],
)
def test_invalid_parameters_fail_at_initialization(values, match):
    with pytest.raises((ValueError, TypeError), match=match):
        SwaSinkPrefillConfig.from_vllm_config(_config(**values))


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("use_v2_model_runner", True, "v1 model runner"),
        ("speculative_config", object(), "speculative decoding"),
        ("parallel_config", SimpleNamespace(prefill_context_parallel_size=2), "unsharded"),
        ("parallel_config", SimpleNamespace(decode_context_parallel_size=2), "unsharded"),
    ],
)
def test_incompatible_engines_fail(field, value, match):
    config = _config(enabled=True)
    setattr(config, field, value)
    with pytest.raises(ValueError, match=match):
        SwaSinkPrefillConfig.from_vllm_config(config)


def test_legacy_cache_policy_is_not_silently_reinterpreted():
    config = _config(enabled=True)
    config.additional_config["turboquant_hybrid"] = True
    with pytest.raises(ValueError, match="legacy turboquant_hybrid"):
        SwaSinkPrefillConfig.from_vllm_config(config)
    assert not SwaSinkPrefillConfig.from_vllm_config(SimpleNamespace(additional_config=None)).enabled


def _visible_positions(position, sink, window):
    # Independent interval-union oracle, deliberately using host metadata only.
    return sorted(set(range(min(sink, position + 1))) | set(range(max(0, position + 1 - window), position + 1)))


@pytest.mark.parametrize("sink,window", [(0, 1), (3, 7), (17, 33), (128, 256)])
@pytest.mark.parametrize("length", [1, 3, 7, 31, 127, 128, 129, 257, 513, 1025])
def test_exact_masks_overlap_causality_and_tail(length, sink, window):
    buffers = SwaSinkPrefillBuffers(SwaSinkPrefillConfig(True, sink, window), 1031, torch.device("cpu"))
    pointers = tuple(
        t.data_ptr() for t in (buffers.mask_storage, buffers.history_storage, buffers.before_window_storage)
    )
    plan = buffers.build([length], [length], 0, length, True)
    for rows, mask in prefill_tiles(plan, plan.requests[0]):
        assert mask.is_contiguous() and mask.stride(-2) % 32 == 0 and mask.data_ptr() % 32 == 0
        assert mask.shape[-1] % 32 == 0
        for offset, position in enumerate(range(rows.start, rows.stop)):
            assert (~mask[0, 0, offset]).nonzero().flatten().tolist() == _visible_positions(position, sink, window)
    assert pointers == tuple(
        t.data_ptr() for t in (buffers.mask_storage, buffers.history_storage, buffers.before_window_storage)
    )


def test_chunk_positions_mixed_decode_and_padding():
    buffers = SwaSinkPrefillBuffers(SwaSinkPrefillConfig(True, 3, 7), 513, torch.device("cpu"))
    plan = buffers.build([1, 130, 134], [513, 513, 1], 1, 130, True)
    assert len(plan.requests) == 2
    for request in plan.requests:
        for rows, mask in prefill_tiles(plan, request):
            prefix = request.context_length - (request.query_end - request.query_start)
            for offset, row in enumerate(range(rows.start, rows.stop)):
                position = prefix + row - request.query_start
                expected = _visible_positions(position, 3, 7) if request.apply_window else list(range(position + 1))
                assert (~mask[0, 0, offset]).nonzero().flatten().tolist() == expected
    with pytest.raises(ValueError, match="causal"):
        buffers.build([1], [1], 0, 1, False)
    with pytest.raises(ValueError, match="bounds"):
        buffers.build([2], [1], 0, 2, True)


def _attention(query, key, value, mask, scale):
    key = key.repeat_interleave(query.shape[1] // key.shape[1], dim=1)
    value = value.repeat_interleave(query.shape[1] // value.shape[1], dim=1)
    scores = torch.einsum("qhd,khd->hqk", query.double(), key.double()) * scale
    if mask is not None:
        scores.masked_fill_(mask[..., : key.shape[0]].reshape(query.shape[0], key.shape[0]), -torch.inf)
    return torch.einsum("hqk,khd->qhd", scores.softmax(-1), value.double()).to(query.dtype)


def _fia(**kwargs):
    query, key, value = (kwargs[name] for name in ("query", "key", "value"))
    length = kwargs["actual_seq_lengths_kv"][0]
    if kwargs["input_layout"] == "BSND":
        return _attention(
            query[0], key[0, :length], value[0, :length], kwargs["atten_mask"], kwargs["scale"]
        ).unsqueeze(0)
    table = kwargs.get("block_table")
    if table is not None:
        key, value = (
            plane[table[0].long()].flatten(0, 1)[:length].view(length, -1, query.shape[-1]) for plane in (key, value)
        )
    mask = kwargs["atten_mask"]
    if kwargs["sparse_mode"] == 3:
        mask = torch.arange(length)[None, :] > torch.arange(query.shape[0])[:, None]
    result = _attention(query, key[:length], value[:length], mask, kwargs["scale"])
    return result


def _base_method(name):
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/attention/attention_v1.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AscendAttentionBackendImpl"
    )
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name)
    namespace = {
        "torch": torch,
        "prefill_tiles": prefill_tiles,
        "SWA_SINK_PREFILL_DENSE_BLOCK_SIZE": SWA_SINK_PREFILL_DENSE_BLOCK_SIZE,
        "AscendAttentionState": turboquant_v1.AscendAttentionState,
        "_EXTRA_CTX": SimpleNamespace(capturing=False),
        "torch_npu": SimpleNamespace(npu_fused_infer_attention_score=lambda **kw: (_fia(**kw), None)),
    }
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), method],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace[name]


@pytest.mark.parametrize("mode", ["off", "only", "LM4", "E8"])
@pytest.mark.parametrize("context,queries", [(3, 3), (129, 129), (513, 513), (513, 129)])
def test_prefill_outputs_all_modes_with_real_cache_codecs(monkeypatch, mode, context, queries):
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", "LM4" if mode == "LM4" else "0")
    monkeypatch.delenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", raising=False)
    generator = torch.Generator().manual_seed(context + queries)
    heads, kv_heads, width = 4, 2, 256
    query = torch.randn(queries, heads, width, generator=generator).to(torch.bfloat16)
    key, value = (torch.randn(context, kv_heads, width, generator=generator).to(torch.bfloat16) for _ in range(2))
    buffers = SwaSinkPrefillBuffers(SwaSinkPrefillConfig(True, 3, 33), context, torch.device("cpu"))
    plan = buffers.build([queries], [context], 0, queries, True)
    no_cache = context == queries
    metadata = SimpleNamespace(
        swa_sink_prefill=None if mode == "off" else plan,
        num_actual_tokens=queries,
        actual_seq_lengths_q=[queries],
        causal=True,
        attn_mask=None,
        seq_lens_list=[context],
        attn_state=turboquant_v1.AscendAttentionState.PrefillNoCache
        if no_cache
        else turboquant_v1.AscendAttentionState.PrefillCacheHit,
    )
    backend = turboquant_v1.AscendTurboQuantBackendImpl.__new__(turboquant_v1.AscendTurboQuantBackendImpl)
    backend.num_heads, backend.num_kv_heads, backend.head_size, backend.scale = heads, kv_heads, width, width**-0.5
    backend._run_dense_attention = lambda **kwargs: _fia(scale=backend.scale, **kwargs)
    output = torch.full((queries + 3, heads, width), float("nan"), dtype=torch.bfloat16)
    expected_query, expected_key, expected_value = query, key, value
    if mode == "E8":
        packets = (context + 63) // 64
        planes, decoded = [], []
        for _ in range(2):
            labels = torch.randint(0, 65536, (packets * kv_heads, 64, 32), generator=generator).to(torch.uint16)
            scales = torch.linspace(0.25, 1.25, packets * kv_heads * 64).view(-1, 64)
            planes.append(e8.pack_packets(labels, scales).view(1, packets, kv_heads, -1))
            decoded.append(
                decode_e8_labels(labels, scales)
                .view(packets, kv_heads, 64, width)
                .transpose(1, 2)
                .flatten(0, 1)[:context]
            )
        ids = torch.arange(packets * kv_heads).view(packets, kv_heads)
        request = e8.E8RequestPlan(0, queries, context, ids, None)
        metadata.turboquant_e8_batch = e8.E8BatchPlan((request,), 1, packets * 64, None)
        backend.adapter = TurboQuantOpsAdapter(TurboQuantOpsConfig(quant_mode=2))
        backend.emulator = TurboQuantEmulator(width, torch.device("cpu"))
        expected_query = (backend.emulator.rotate(query) * backend.emulator.inv_sqrt_len).to(torch.bfloat16)
        expected_key, expected_value = decoded
        backend._forward_e8(query, None, None, tuple(planes), metadata, output)
    elif mode == "only":
        if not no_cache:
            block_size = 128
            blocks = (context + block_size - 1) // block_size
            padded = tuple(torch.zeros(blocks * block_size, kv_heads, width, dtype=torch.bfloat16) for _ in range(2))
            for plane, source in zip(padded, (key, value)):
                plane[:context].copy_(source)
            paged = tuple(plane.view(blocks, block_size, -1) for plane in padded)
            backend._get_fia_params = lambda *args: (*paged, block_size, torch.arange(blocks).view(1, -1), [context])
        _base_method("_forward_swa_sink_prefill")(backend, query, key, value, (), metadata, output)
    else:
        if not no_cache:
            backend.adapter = TurboQuantOpsAdapter(TurboQuantOpsConfig(quant_mode=1 if mode == "LM4" else 0))
            backend.emulator = TurboQuantEmulator(width, torch.device("cpu"))
            cache = make_cache((context + 127) // 128, 128, kv_heads, width)
            backend.key_cache, backend.value_cache, backend.scale_cache = cache
            backend.adapter.reshape_and_cache_prefill(
                key, value, *cache, torch.arange(context, dtype=torch.int32), backend.emulator
            )
            metadata.block_tables = torch.arange(cache[0].shape[0]).view(1, -1)
            metadata.seq_lens = torch.tensor([context])
            expected_key, expected_value = (
                plane[0, :context] for plane in backend._gather_dense_kv(metadata, 1, query.dtype)
            )
        backend.forward_impl(query, key, value, (), metadata, output)
    visible = torch.zeros(queries, context, dtype=torch.bool)
    for row, position in enumerate(range(context - queries, context)):
        positions = list(range(position + 1)) if mode == "off" else _visible_positions(position, 3, 33)
        visible[row, positions] = True
    expected = _attention(expected_query, expected_key, expected_value, ~visible, backend.scale)
    if mode == "E8":
        expected = backend.emulator.inverse_rotate(expected).to(output.dtype)
    torch.testing.assert_close(output[:queries], expected, rtol=0, atol=0)
    if mode != "off":
        assert not output[queries:].count_nonzero()


def test_off_and_decode_keep_existing_dispatch():
    backend = turboquant_v1.AscendTurboQuantBackendImpl.__new__(turboquant_v1.AscendTurboQuantBackendImpl)
    backend._forward_prefill_no_cache = Mock(return_value="baseline")
    backend._forward_decode = Mock(return_value="decode")
    for state, expected in (
        (turboquant_v1.AscendAttentionState.PrefillNoCache, "baseline"),
        (turboquant_v1.AscendAttentionState.DecodeOnly, "decode"),
    ):
        metadata = SimpleNamespace(swa_sink_prefill=None, attn_state=state)
        assert backend.forward_impl(None, None, None, (), metadata, None) == expected


def test_e8_mixed_batch_preserves_decode_reader():
    backend = turboquant_v1.AscendTurboQuantBackendImpl.__new__(turboquant_v1.AscendTurboQuantBackendImpl)
    backend.num_heads, backend.num_kv_heads, backend.head_size, backend.scale = 4, 2, 256, 1.0
    backend.emulator = SimpleNamespace(rotate=lambda rows: rows, inv_sqrt_len=1.0, inverse_rotate=lambda rows: rows)
    backend.adapter = SimpleNamespace(read_e8_packets=Mock(return_value=torch.ones(3, 2, 256, dtype=torch.bfloat16)))
    backend._run_dense_attention = lambda **kwargs: _fia(scale=backend.scale, **kwargs)
    backend._e8_fused_attention = Mock(side_effect=lambda q, cache, req, buffers, out: out.fill_(2))
    buffers = SwaSinkPrefillBuffers(SwaSinkPrefillConfig(True, 3, 7), 129, torch.device("cpu"))
    plan = buffers.build([1, 4], [129, 3], 1, 4, True)
    ids = torch.zeros(1, 2, dtype=torch.int64)
    decode = e8.E8RequestPlan(0, 1, 129, ids, torch.zeros(1))
    prefill = e8.E8RequestPlan(1, 4, 3, ids, None)
    metadata = SimpleNamespace(
        turboquant_e8_batch=e8.E8BatchPlan((decode, prefill), 1, 192, object()),
        swa_sink_prefill=plan,
        num_actual_tokens=4,
        causal=True,
    )
    cache = tuple(torch.zeros(1, 3, 2, 4352, dtype=torch.uint8) for _ in range(2))
    query = torch.zeros(4, 4, 256, dtype=torch.bfloat16)
    output = torch.empty_like(query)
    backend._forward_e8(query, None, None, cache, metadata, output)
    backend._e8_fused_attention.assert_called_once()
    assert backend.adapter.read_e8_packets.call_count == 2
    assert torch.equal(output[0], torch.full_like(output[0], 2))
    assert torch.equal(output[1:], torch.ones_like(output[1:]))
