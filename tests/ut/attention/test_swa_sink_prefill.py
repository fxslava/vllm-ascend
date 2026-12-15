# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill visibility and production dispatch against independent dense oracles."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from tests.helpers.turboquant import make_cache
from tests.ut.attention.test_turboquant_hybrid_config import _engine_config, _platform_function
from vllm_ascend.attention import turboquant_codec, turboquant_ops, turboquant_reference_cache, turboquant_v1
from vllm_ascend.attention import turboquant_e8 as e8
from vllm_ascend.attention.swa_sink_prefill import (
    SWA_SINK_PREFILL_DENSE_BLOCK_SIZE,
    SwaSinkPrefillBuffers,
    SwaSinkPrefillConfig,
    prefill_tiles,
)
from vllm_ascend.attention.turboquant_codec import TurboQuantEmulator
from vllm_ascend.attention.turboquant_config import TurboQuantOpsConfig, TurboQuantValueLayout
from vllm_ascend.attention.turboquant_ops import TurboQuantOpsAdapter
from vllm_ascend.attention.turboquant_prefill_workspace import TurboQuantPrefillWorkspace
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
        common.query_start_loc_cpu = common.query_start_loc = torch.tensor([0, 1])
        common.num_actual_tokens = common.max_query_len = 1
        common.is_prefilling = torch.tensor([True])
        common.attn_state = turboquant_v1.AscendAttentionState.ChunkedPrefill
        builder._split_decodes_and_prefills = lambda common: (1, 0, 1, 0)
        metadata = namespace["build"](builder, 0, common)
        assert metadata.swa_sink_prefill.requests[0].apply_window
        common.attn_state = turboquant_v1.AscendAttentionState.DecodeOnly
        common.is_prefilling = torch.tensor([False])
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


def test_swa_and_hybrid_selectors_are_mutually_exclusive():
    config = _config(enabled=True)
    config.additional_config["turboquant_hybrid"] = True
    with pytest.raises(ValueError, match="cannot be combined with turboquant_hybrid"):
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

    plan = buffers.build([1, 2, 3], [513, 513, 1], 3, 2, True, is_prefilling=[True, False, False])
    assert [request.apply_window for request in plan.requests] == [True, False]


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
        mask = torch.arange(length)[None, :] > torch.arange(length - query.shape[0], length)[:, None]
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
        "DeviceOperator": SimpleNamespace(npu_fused_infer_attention_score=lambda **kw: (_fia(**kw), None)),
        "AttentionType": SimpleNamespace(ENCODER_DECODER="encoder_decoder"),
        "envs_vllm": SimpleNamespace(VLLM_BATCH_INVARIANT=False),
        "HardwareCapability": SimpleNamespace(CHUNKED_PREFILL_PHASE_SPLIT=None),
        "get_current_hardware_profile": lambda: SimpleNamespace(supports=lambda _: False),
    }
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), method],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace[name]


@pytest.mark.parametrize("mode", ["off", "only", "LM4", "E8"])
@pytest.mark.parametrize("context,queries", [(2, 1), (17, 1), (513, 1), (3, 3), (129, 129), (513, 513), (513, 129)])
def test_prefill_outputs_all_modes_with_real_cache_codecs(monkeypatch, mode, context, queries):
    _check_prefill_outputs(monkeypatch, mode, context, queries)


def _check_prefill_outputs(monkeypatch, mode, context, queries, *, make_output=None, run_attention=None, buffers=None):
    if mode == "LM4":
        monkeypatch.setattr(turboquant_codec, "TURBOQUANT_QUANT_MODE", 1)
    generator = torch.Generator().manual_seed(context + queries)
    heads, kv_heads, width = 4, 2, 256
    query = torch.randn(queries, heads, width, generator=generator).to(torch.bfloat16)
    key, value = (torch.randn(context, kv_heads, width, generator=generator).to(torch.bfloat16) for _ in range(2))
    if buffers is None:
        buffers = SwaSinkPrefillBuffers(SwaSinkPrefillConfig(True, 3, 33), context, torch.device("cpu"))
    plan = buffers.build([queries], [context], int(queries == 1), queries, True, is_prefilling=[True])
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
    if make_output is None:
        output = torch.full((queries + 3, heads, width), float("nan"), dtype=torch.bfloat16)
    else:
        output = make_output(heads, width)

    def run(operation):
        if run_attention is None:
            operation()
        else:
            run_attention(operation, output)

    expected_query, expected_key, expected_value = query, key, value
    if mode == "E8":
        block_size = buffers.block_size or 128
        blocks = (context + block_size - 1) // block_size
        packets_per_block = block_size // 64
        packets = blocks * packets_per_block
        planes, decoded = [], []
        for _ in range(2):
            labels = torch.randint(0, 65536, (packets * kv_heads, 64, 32), generator=generator).to(torch.uint16)
            scales = torch.linspace(0.25, 1.25, packets * kv_heads * 64).view(-1, 64)
            planes.append(e8.pack_packets(labels, scales).view(blocks, packets_per_block, kv_heads, -1))
            decoded.append(
                decode_e8_labels(labels, scales)
                .view(packets, kv_heads, 64, width)
                .transpose(1, 2)
                .flatten(0, 1)[:context]
            )
        metadata.turboquant_e8_batch = e8.prepare_batch(
            torch.arange(blocks).view(1, -1),
            torch.tensor([context]),
            torch.tensor([queries]),
            num_tokens=queries,
            num_blocks=blocks,
            block_size=block_size,
            num_kv_heads=kv_heads,
            device=query.device,
            use_reader=False,
        )
        backend.adapter = TurboQuantOpsAdapter(TurboQuantOpsConfig(quant_mode=2))
        backend.emulator = TurboQuantEmulator(width, torch.device("cpu"))
        expected_query = (backend.emulator.rotate(query) * backend.emulator.inv_sqrt_len).to(torch.bfloat16)
        expected_key, expected_value = decoded
        run(lambda: backend._forward_e8(query, None, None, tuple(planes), metadata, output))
    elif mode in ("off", "only"):
        backend.sinks = backend.sliding_window = None
        backend.attn_type = "decoder"
        backend.key_cache = backend.value_cache = None
        backend._get_fia_params = lambda *args: (key, value, 128, None, [context])
        if not no_cache:
            block_size = 128
            blocks = (context + block_size - 1) // block_size
            padded = tuple(torch.zeros(blocks * block_size, kv_heads, width, dtype=torch.bfloat16) for _ in range(2))
            for plane, source in zip(padded, (key, value)):
                plane[:context].copy_(source)
            paged = tuple(plane.view(blocks, block_size, -1) for plane in padded)
            backend._get_fia_params = lambda *args: (*paged, block_size, torch.arange(blocks).view(1, -1), [context])
        if mode == "off":
            run(lambda: _base_method("forward_fused_infer_attention")(backend, query, key, value, metadata, output))
        else:
            run(lambda: _base_method("_forward_swa_sink_prefill")(backend, query, key, value, (), metadata, output))
    else:
        if not no_cache:
            backend.adapter = TurboQuantOpsAdapter(TurboQuantOpsConfig(quant_mode=1))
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
            expected_key[-queries:] = key[-queries:]
            expected_value[-queries:] = value[-queries:]
        backend.kv_sharing_target_layer_name = None
        run(lambda: backend.forward_impl(query, key[-queries:], value[-queries:], (), metadata, output))
    visible = torch.zeros(queries, context, dtype=torch.bool)
    for row, position in enumerate(range(context - queries, context)):
        positions = (
            list(range(position + 1))
            if mode == "off"
            else _visible_positions(position, buffers.config.sink_tokens, buffers.config.swa_window)
        )
        visible[row, positions] = True
    expected = _attention(expected_query, expected_key, expected_value, ~visible, backend.scale)
    if mode == "E8":
        expected = backend.emulator.inverse_rotate(expected).to(output.dtype)
    torch.testing.assert_close(output[:queries], expected, rtol=0, atol=0)
    if mode != "off":
        assert not output[queries:].count_nonzero()
    if mode != "off" and context == 513 and queries == 1 and buffers.config == SwaSinkPrefillConfig(True, 3, 33):
        assert visible.sum() == 36


@pytest.mark.parametrize("configured", [False, True])
def test_swa_sink_startup_logs_disabled_reason(caplog, configured):
    config = _engine_config()
    config.additional_config = {"swa_sink_prefill": {"enabled": False}} if configured else {}
    with caplog.at_level("INFO"):
        assert SwaSinkPrefillBuffers.for_attention(config, config.cache_config, torch.device("cpu")) is None
    assert "enabled=false backend=BF16 sink_tokens=128 swa_window=256" in caplog.text
    assert "mask_workspace_bytes=0" in caplog.text
    assert ("reason=enabled=false" if configured else "reason=swa_sink_prefill absent") in caplog.text


def test_qwen35_hybrid_e8_startup_and_prefill_logs(monkeypatch, caplog):
    monkeypatch.setenv("ENABLE_TURBOQUANT", "1")
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", "E8")
    monkeypatch.delenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", raising=False)
    monkeypatch.setattr(turboquant_ops, "turboquant_e8_standalone_supported", lambda config=None: True)
    config = _engine_config()
    config.model_config.hf_config = SimpleNamespace(architectures=["Qwen3_5ForConditionalGeneration"])
    config.model_config.is_hybrid = True
    config.model_config.max_model_len = 65536
    config.cache_config.block_size = 1024
    config.additional_config = {
        "swa_sink_prefill": {"enabled": True, "mode": "visibility", "sink_tokens": 128, "swa_window": 256}
    }
    _platform_function("_validate_turboquant_config")(config)
    spec = SimpleNamespace(block_size=1024, quant_mode=2)
    with caplog.at_level("INFO"):
        buffers = SwaSinkPrefillBuffers.for_attention(config, spec, torch.device("cpu"))
        assert buffers is not None
        assert "enabled=true backend=E8 sink_tokens=128 swa_window=256 block_size=1024" in caplog.text
        assert "mask_workspace_bytes=25165824 position_workspace_bytes=263680" in caplog.text
        # Neither startup profiling nor generation rows count as a prefill.
        buffers.build([1], [385], 0, 1, True, is_dummy=True).log_execution()
        buffers.build([1], [385], 1, 1, True).log_execution()
        assert "prefill mask dispatched" not in caplog.text
        for context, queries in ((384, 384), (32, 32), (385, 1), (1025, 1)):
            _check_prefill_outputs(monkeypatch, "E8", context, queries, buffers=buffers)
    dispatch = [record.getMessage() for record in caplog.records if "prefill mask dispatched" in record.message]
    assert len(dispatch) == 2
    assert all("backend=E8 sink_tokens=128 swa_window=256 block_size=1024" in line for line in dispatch)
    assert "max_prefill_context=384 visibility=causal-equivalent" in dispatch[0]
    assert "max_prefill_context=385 visibility=window excludes older keys" in dispatch[1]


@pytest.mark.parametrize(("mode", "quant_mode", "label"), [("only", None, "BF16"), ("LM4", 1, "LM4")])
def test_swa_sink_logs_floating_and_lm4_prefill_dispatch(monkeypatch, caplog, mode, quant_mode, label):
    config = _engine_config()
    config.additional_config = {
        "swa_sink_prefill": {"enabled": True, "mode": "visibility", "sink_tokens": 3, "swa_window": 33}
    }
    spec = SimpleNamespace(block_size=128, quant_mode=quant_mode)
    with caplog.at_level("INFO"):
        buffers = SwaSinkPrefillBuffers.for_attention(config, spec, torch.device("cpu"))
        for _ in range(2):
            _check_prefill_outputs(monkeypatch, mode, 37, 1, buffers=buffers)
    assert f"prefill builder: enabled=true backend={label}" in caplog.text
    assert caplog.text.count("prefill mask dispatched") == 1
    assert f"backend={label} sink_tokens=3 swa_window=33 block_size=128" in caplog.text


@pytest.mark.parametrize("context", [16, 17, 127, 128, 129, 257])
def test_lm4_live_nz_reconstruction_matches_full_table(monkeypatch, context):
    monkeypatch.setattr(turboquant_codec, "TURBOQUANT_QUANT_MODE", 1)
    block_size, heads, width = 128, 4, 256
    table = torch.tensor([[2, 0, 3, 1]], dtype=torch.int32)
    logical = torch.arange(context)
    slots = table[0, logical // block_size] * block_size + logical % block_size
    cache = make_cache(4, block_size, heads, width)
    codec = TurboQuantEmulator(width, torch.device("cpu"))
    adapter = TurboQuantOpsAdapter(TurboQuantOpsConfig(quant_mode=1, value_layout=TurboQuantValueLayout.NZ_TILED))
    generator = torch.Generator().manual_seed(context)
    key, value = (torch.randn(context, heads, width, generator=generator).to(torch.bfloat16) for _ in range(2))
    adapter.reshape_and_cache_prefill(key, value, *cache, slots, codec)
    packed_k, scale_k, packed_v, scale_v = adapter.gather(*cache, table)
    expected = [
        adapter.dequantize_cache(packed, scales, codec, torch.bfloat16)[:, :context]
        for packed, scales in ((packed_k, scale_k), (packed_v, scale_v))
    ]
    backend = turboquant_v1.AscendTurboQuantBackendImpl.__new__(turboquant_v1.AscendTurboQuantBackendImpl)
    backend.key_cache, backend.value_cache, backend.scale_cache = cache
    backend.emulator, backend.adapter, backend.num_kv_heads = codec, adapter, heads
    workspace = TurboQuantPrefillWorkspace.allocate(context, block_size, heads, width, key.device, e8=False)
    metadata = SimpleNamespace(
        seq_lens_list=[context],
        block_tables=table,
        turboquant_trusted_prefill_slots=True,
        turboquant_prefill_workspace=workspace,
    )
    for scratch in (None, workspace):
        metadata.turboquant_prefill_workspace = scratch
        actual = backend._gather_dense_kv(metadata, 1, torch.bfloat16)
        for index, (observed, reference) in enumerate(zip(actual, expected)):
            assert torch.equal(observed.view(torch.int16), reference.view(torch.int16))
            if scratch is not None:
                assert observed.data_ptr() == scratch.dense[index].data_ptr()


def test_e8_prefill_workspace_matches_labels_scales_and_packet_reads():
    context, block_size, width = 129, 128, 256
    workspace = TurboQuantPrefillWorkspace.allocate(context, block_size, 1, width, torch.device("cpu"), e8=True)
    codec = TurboQuantEmulator(width, torch.device("cpu"))
    codebook = tuple(x.float() for x in turboquant_reference_cache.e8_encoder_codebook(torch.device("cpu")))
    rotated = codec.rotate(torch.randn(5, 1, width, generator=torch.Generator().manual_seed(7)))
    expected = turboquant_reference_cache.encode_e8_rotated_device(rotated, codebook)
    actual = turboquant_reference_cache.encode_e8_rotated_device(rotated, codebook, workspace)
    for a, b in zip(actual, expected):
        assert torch.equal(
            a.view(torch.int32) if a.dtype == torch.float32 else a,
            b.view(torch.int32) if b.dtype == torch.float32 else b,
        )

    adapter = TurboQuantOpsAdapter(TurboQuantOpsConfig(quant_mode=2))
    generator = torch.Generator().manual_seed(9)
    ids = torch.tensor([[2], [3], [0]])
    request = e8.E8RequestPlan(0, 1, context, ids, None)
    refs = []
    outputs = []
    for plane in range(2):
        labels = torch.randint(0, 65536, (4, 64, 32), generator=generator).to(torch.uint16)
        scales = torch.rand(4, 64, generator=generator)
        cache = e8.pack_packets(labels, scales).view(2, 2, 1, -1)
        refs.append(adapter.read_e8_packets(cache, request))
        outputs.append(adapter.read_e8_packets(cache, request, workspace=workspace, plane=plane))
    for plane, (observed, reference) in enumerate(zip(outputs, refs)):
        assert observed.data_ptr() == workspace.dense[plane].data_ptr()
        assert torch.equal(observed.view(torch.int16), reference.view(torch.int16))


def test_e8_q1_prompt_does_not_prepare_an_unmasked_reader():
    plan = e8.prepare_batch(
        torch.tensor([[1], [0]]),
        torch.tensor([255, 255]),
        torch.ones(2, dtype=torch.int32),
        num_tokens=2,
        num_blocks=2,
        block_size=256,
        num_kv_heads=1,
        device=torch.device("cpu"),
        use_reader=True,
        is_prefilling=[True, False],
    )
    assert plan.requests[0].reader_offsets is None
    assert plan.requests[1].reader_offsets is not None


@pytest.mark.parametrize("swa_sink", [False, True, "turboquant"])
@pytest.mark.parametrize("piecewise", [False, True])
def test_q1_prompt_dispatch_and_next_graph_decode(swa_sink, piecewise):
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/worker/model_runner_v1.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "NPUModelRunner")
    methods = {
        "_has_prompt_tokens",
        "_has_swa_sink_prefill",
        "_build_attn_state",
        "_determine_batch_execution_and_padding",
    }
    state = turboquant_v1.AscendAttentionState
    modes = SimpleNamespace(NONE="eager", PIECEWISE="piecewise", FULL="full")
    namespace = {
        "np": np,
        "AscendAttentionState": state,
        "CUDAGraphMode": modes,
        "BatchDescriptor": lambda count: SimpleNamespace(num_tokens=count),
        "enable_sp": lambda config: False,
    }
    module = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            ast.ClassDef(
                name="Runner",
                bases=[],
                keywords=[],
                decorator_list=[],
                body=[m for m in node.body if isinstance(m, ast.FunctionDef) and m.name in methods],
            ),
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    runner = namespace["Runner"]()
    runner._swa_sink_prefill_enabled = swa_sink is True
    runner._turboquant_prefill_enabled = swa_sink == "turboquant"
    runner.input_batch = SimpleNamespace(
        num_computed_tokens_cpu=np.array([512, 700]),
        num_prompt_tokens=np.array([513, 600]),
        lora_id_to_lora_request={},
    )
    runner.speculative_config = None
    runner.use_dcp = False
    runner.model_config = SimpleNamespace(is_hybrid=False, is_encoder_decoder=False)
    runner.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=1),
        observability_config=SimpleNamespace(cudagraph_metrics=False),
    )
    runner.uniform_decode_query_len = 1
    runner._pad_for_sequence_parallelism = lambda count: count

    def select_graph(*, num_tokens, uniform_decode, invalid_modes, **kwargs):
        if num_tokens > 4:
            return modes.NONE, SimpleNamespace(num_tokens=num_tokens)
        if uniform_decode and not invalid_modes:
            return modes.FULL, SimpleNamespace(num_tokens=4, uniform=True)
        if piecewise:
            return modes.PIECEWISE, SimpleNamespace(num_tokens=4, uniform=False)
        return modes.NONE, SimpleNamespace(num_tokens=num_tokens)

    dispatch = Mock(side_effect=select_graph)
    runner.cudagraph_dispatcher = SimpleNamespace(dispatch=dispatch)
    for num_reqs in (1, 2):
        scheduled = np.ones(num_reqs, dtype=np.int32)
        if swa_sink:
            assert runner._build_attn_state(num_reqs, scheduled, scheduled) == state.ChunkedPrefill
        mode, desc, *_ = runner._determine_batch_execution_and_padding(num_reqs, num_reqs, scheduled, 1, False)
        assert mode == (modes.PIECEWISE if piecewise else modes.NONE)
        assert not dispatch.call_args.kwargs["uniform_decode"]
        assert dispatch.call_args.kwargs["invalid_modes"] == ({modes.FULL} if swa_sink else None)
        assert desc.num_tokens == (4 if piecewise else num_reqs)
    assert runner._determine_batch_execution_and_padding(5, 1, np.array([5]), 5, False)[0] == modes.NONE
    assert (
        runner._determine_batch_execution_and_padding(2, 2, scheduled, 1, False, force_uniform_decode=True)[0]
        == modes.FULL
    )
    runner.input_batch.num_computed_tokens_cpu[0] += 1
    assert runner._build_attn_state(2, scheduled, scheduled) == state.DecodeOnly
    assert runner._determine_batch_execution_and_padding(2, 2, scheduled, 1, False)[0] == modes.FULL
    assert dispatch.call_args.kwargs["uniform_decode"]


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
