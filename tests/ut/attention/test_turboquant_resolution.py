"""Policy parity against legacy readers and fresh interpreter defaults."""

import json
import os
import subprocess
import sys
from functools import cache
from multiprocessing import Pipe
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.attention import turboquant_v1
from vllm_ascend.attention.swa_sink_prefill import SwaSinkPrefillConfig
from vllm_ascend.attention.turboquant import metadata as turboquant_metadata
from vllm_ascend.attention.turboquant import ops as turboquant_ops
from vllm_ascend.attention.turboquant.ops import TurboQuantOpsAdapter
from vllm_ascend.attention.turboquant.precision import PrecisionPlanner
from vllm_ascend.attention.turboquant_v1 import AscendTurboQuantBackend
from vllm_ascend.quantization.methods.kv_cache.turboquant.capabilities import (
    engine_aware_selector,
    selects_gqa,
    supports_decode_capture,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant.codec import TurboQuantEmulator
from vllm_ascend.quantization.methods.kv_cache.turboquant.gqa import (
    TurboQuantOpsConfig,
    turboquant_hybrid_enabled,
    turboquant_precision_window,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant.layout import (
    e8_packed_plane_bytes,
    turboquant_page_size_bytes,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant.plan import (
    Retention,
    bind_plan,
    resolve_plan,
    validate_gqa,
)
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.quantization.turboquant_launch import freeze_launch, turboquant_enabled


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in ("VLLM_ASCEND_ENABLE_TURBOQUANT", "VLLM_ASCEND_TURBOQUANT_QUANT_MODE"):
        monkeypatch.delenv(name, raising=False)


def engine(dtype="auto", **additional):
    return SimpleNamespace(
        additional_config=additional,
        cache_config=SimpleNamespace(cache_dtype=dtype),
        model_config=SimpleNamespace(max_model_len=96),
        parallel_config=SimpleNamespace(),
    )


@pytest.mark.parametrize(
    "flag,dtype,gqa,latent,align",
    [
        ("0", "auto", False, False, False),
        ("0", "turboquant_4bit_nc", False, True, False),
        ("0", "int4_per_token_head", False, False, False),
        ("1", "auto", True, False, True),
        ("1", "turboquant_4bit_nc", True, True, True),
    ],
)
def test_independent_predicates(monkeypatch, flag, dtype, gqa, latent, align):
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TURBOQUANT", flag)
    plan = resolve_plan(engine(dtype))
    assert (plan.gqa.enabled, plan.latent_cache, plan.align_blocks) == (gqa, latent, align)
    assert selects_gqa((False, False, False), SimpleNamespace(use_pcp=False)) is gqa


@pytest.mark.parametrize("key", [(True, False, False), (True, True, False), (True, False, True), (False, False, False)])
def test_selector_rejections(monkeypatch, key):
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TURBOQUANT", "1")
    with pytest.raises(NotImplementedError, match="parallel" if not any(key) else "variant"):
        selects_gqa(key, SimpleNamespace(use_pcp=True))


def test_cross_config_retention_and_graph(monkeypatch):
    config = engine(swa_sink_prefill={"enabled": True})
    dense = resolve_plan(config)
    assert dense.gqa.retention is Retention.VISIBILITY
    assert (dense.gqa.visibility_sink, dense.gqa.visibility_window) == (128, 256)
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TURBOQUANT", "1")
    for request, policy, window in [
        (config, Retention.PRECISION, 96),
        (engine(turboquant_hybrid=True), Retention.PRECISION, 96),
        (engine(turboquant_legacy_sink_tail=True), Retention.SINK_TAIL, 0),
        (engine(swa_sink_prefill={"enabled": True, "mode": "visibility"}), Retention.VISIBILITY, 0),
        (engine(), Retention.FULL, 0),
    ]:
        gqa = resolve_plan(request).gqa
        assert gqa.retention is policy
        assert gqa.precision_window == turboquant_precision_window(request) == window
        assert gqa.uses_exact_cache == turboquant_hybrid_enabled(request)
        if gqa.uses_exact_cache:
            assert not supports_decode_capture(True, lambda: pytest.fail("unexpected operator probe"))
        else:
            assert supports_decode_capture(False, lambda: True)
            assert not supports_decode_capture(False, lambda: False)
    monkeypatch.delenv("VLLM_ASCEND_ENABLE_TURBOQUANT")
    assert resolve_plan(config) == dense


@pytest.mark.parametrize("mode", ["LM4", "1"])
def test_lm4_geometry_and_native_decode_requirements(monkeypatch, mode):
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TURBOQUANT", "1")
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", mode)
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_FALLBACK_STAGES", "all")
    config = engine()
    config.kv_transfer_config = None
    config.cache_config.block_size = 128
    config.model_config.get_head_size = lambda: 96
    with pytest.raises(ValueError, match="power of two"):
        validate_gqa(config)
    config.model_config.get_head_size = lambda: 64
    validate_gqa(config)
    config.model_config.get_head_size = lambda: 256
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_FALLBACK_STAGES", "scatter,reshape_and_cache")
    with pytest.raises(ValueError, match="NZ cache writer"):
        validate_gqa(config)
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_FALLBACK_STAGES", "")
    config.model_config.dtype = torch.bfloat16
    monkeypatch.setattr(
        "vllm_ascend.quantization.methods.kv_cache.turboquant.plan._validate_native", lambda *args: None
    )
    bind_plan(config)
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_FALLBACK_STAGES", "scatter,reshape_and_cache")
    validate_gqa(config)


def test_conflicting_policies():
    with pytest.raises(ValueError, match="cannot be combined"):
        resolve_plan(engine(turboquant_hybrid=True, swa_sink_prefill={"enabled": True}))


@pytest.mark.parametrize(
    "mode,codec,page", [("LM4", QuantType.TURBOQUANT_LM4, 135168), ("E8", QuantType.TURBOQUANT_E8, 69632)]
)
def test_fresh_engine_parity(monkeypatch, mode, codec, page):
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TURBOQUANT", "1")
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", mode)
    plan = resolve_plan(engine(turboquant_hybrid=True))
    assert plan.gqa.codec == TurboQuantOpsConfig.from_env().codec == codec
    if plan.gqa.codec is QuantType.TURBOQUANT_E8:
        size = 2 * e8_packed_plane_bytes(128, 4, 256)
    else:
        size = turboquant_page_size_bytes(128, 4, 256)
    assert size == page

    script = """
import json, sys
from types import SimpleNamespace
from vllm_ascend.quantization.methods.kv_cache.turboquant.plan import resolve_plan
from vllm_ascend.quantization.methods.kv_cache.turboquant.gqa import TurboQuantOpsConfig
config = SimpleNamespace(additional_config={"turboquant_hybrid": True},
                         model_config=SimpleNamespace(max_model_len=96),
                         cache_config=SimpleNamespace(cache_dtype="auto"))
plan = resolve_plan(config)
print(json.dumps([TurboQuantOpsConfig.from_env().codec.name, plan.gqa.codec.name,
                  plan.gqa.precision_window, plan.gqa.retention]))
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[3],
        check=True,
        capture_output=True,
        text=True,
        env=os.environ.copy(),
        timeout=90,
    )
    assert json.loads(result.stdout.splitlines()[-1]) == [
        codec.name,
        codec.name,
        plan.gqa.precision_window,
        plan.gqa.retention,
    ]


def test_engine_snapshot_survives_environment_and_selector_reuse(monkeypatch):
    dense = engine("int4_per_token_head")
    freeze_launch(dense)
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TURBOQUANT", "1")
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "LM4")
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_FALLBACK_STAGES", "all")
    lm4 = engine(swa_sink_prefill={"enabled": True})
    freeze_launch(lm4)
    monkeypatch.delenv("VLLM_ASCEND_TURBOQUANT_FALLBACK_STAGES")
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "E8")
    e8 = engine()
    freeze_launch(e8)
    monkeypatch.delenv("VLLM_ASCEND_ENABLE_TURBOQUANT")
    monkeypatch.delenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE")

    @cache
    def select(key):
        return "gqa" if selects_gqa(key, SimpleNamespace(use_pcp=False)) else "dense"

    shared = engine_aware_selector(select)
    assert engine_aware_selector(shared) is shared
    key = (False, False, False)
    current = SimpleNamespace(get_current_vllm_config_or_none=lambda: dense)
    monkeypatch.setitem(sys.modules, "vllm.config", current)
    for config, expected, codec in [
        (dense, "dense", None),
        (lm4, "gqa", QuantType.TURBOQUANT_LM4),
        (e8, "gqa", QuantType.TURBOQUANT_E8),
        (dense, "dense", None),
    ]:
        current.get_current_vllm_config_or_none = lambda config=config: config
        assert shared(key) == expected
        impl = turboquant_v1.E8AttentionImpl if codec is QuantType.TURBOQUANT_E8 else turboquant_v1.LM4AttentionImpl
        assert AscendTurboQuantBackend.get_impl_cls() is impl
        assert resolve_plan(config).align_blocks == turboquant_enabled() == (expected == "gqa")
        assert freeze_launch(config).codec is codec
        assert TurboQuantOpsConfig.from_env().codec is (codec or QuantType.TURBOQUANT_LM4)
        assert AscendTurboQuantBackend.get_supported_kernel_block_sizes() == (
            [64, 128, 256, 512, 1024] if codec is QuantType.TURBOQUANT_E8 else [128]
        )
    assert shared.cache_info().hits == 1
    assert resolve_plan(lm4).gqa.precision_window == 96
    adapter = TurboQuantOpsAdapter(TurboQuantOpsConfig.from_env(lm4))
    assert not adapter.config.kernel_stages
    assert adapter.config.decode_unpack == 3
    assert adapter.get_or_create_emulator(256, torch.device("cpu")).codec is QuantType.TURBOQUANT_LM4
    assert TurboQuantOpsConfig.from_env(e8).uses_e8
    with pytest.raises(ValueError, match="packet decode"):
        _ = TurboQuantOpsConfig.from_env(e8).decode_unpack


@pytest.mark.parametrize("block", [0, 32, 192, 896, 2048])
def test_e8_native_block_rejections(monkeypatch, block):
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "E8")
    with pytest.raises(ValueError, match="block size"):
        AscendTurboQuantBackend.get_kv_cache_shape(1, block, 4, 256)


@pytest.mark.parametrize("dtype", ["int4_per_token_head", "turboquant_4bit_nc"])
def test_conflicting_switch_and_dtype_are_rejected(monkeypatch, dtype):
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TURBOQUANT", "1")
    with pytest.raises(ValueError, match="kv-cache-dtype auto"):
        freeze_launch(engine(dtype))


@pytest.mark.parametrize("codec,block", [("LM4", 128), ("E8", 256)])
def test_bound_runtime_survives_engine_switch(monkeypatch, codec, block):
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TURBOQUANT", "1")
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", codec)
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_FALLBACK_STAGES", "all")
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_FIA_VERSION", "V2")
    config = engine(swa_sink_prefill={"enabled": True})
    config.model_config.get_num_attention_heads = lambda _: 8
    config.scheduler_config = SimpleNamespace(max_num_seqs=2)
    plan = bind_plan(config)
    monkeypatch.delenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE")
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_FIA_VERSION", "auto")
    config.additional_config.pop("swa_sink_prefill")
    other = QuantType.TURBOQUANT_LM4 if codec == "E8" else QuantType.TURBOQUANT_E8
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", other.name.removeprefix("TURBOQUANT_"))
    assert bind_plan(engine()).gqa.codec is other
    assert resolve_plan(config) is plan
    assert SwaSinkPrefillConfig.from_vllm_config(config) is plan.prefill
    assert plan.prefill.precision
    assert turboquant_hybrid_enabled(config)
    assert turboquant_precision_window(config) == 96

    def init_backend(self, **kwargs):
        self.vllm_config = config
        self.head_size = kwargs["head_size"]
        self.kv_cache_dtype = torch.bfloat16
        self.use_bnsd_kv_cache = False

    monkeypatch.setattr("vllm_ascend.attention.attention_v1.AscendAttentionBackendImpl.__init__", init_backend)
    monkeypatch.setattr(turboquant_metadata.AscendAttentionMetadataBuilder, "__init__", lambda *args: None)
    impl = AscendTurboQuantBackend.get_impl_cls(plan=plan)
    assert impl is (turboquant_v1.E8AttentionImpl if codec == "E8" else turboquant_v1.LM4AttentionImpl)
    wrong_impl = AscendTurboQuantBackend.get_impl_cls()
    with pytest.raises(ValueError, match="implementation disagrees"):
        wrong_impl(8, 256, 1 / 16, 4, None, None, "auto", None, "decoder", None)
    backend = impl(8, 256, 1 / 16, 4, None, None, "auto", None, "decoder", None)
    assert backend.plan is backend.adapter.plan is plan
    assert plan.fia_version == "v2"
    assert backend._uses_e8 == (codec == "E8")
    device = torch.device("cpu")
    if codec == "LM4":
        emulator = backend.adapter.get_or_create_emulator(256, device)
        assert emulator.plan is plan and emulator.codec is QuantType.TURBOQUANT_LM4
    spec = SimpleNamespace(
        block_size=block,
        uses_e8=backend._uses_e8,
        num_kv_heads=4,
        head_size=256,
        uses_swa_sink=True,
        precision_window=plan.gqa.precision_window,
    )
    builder = turboquant_metadata.AscendTurboQuantMetadataBuilder(spec, ["attn"], config, device)
    assert builder.plan is builder._precision.plan
    assert builder.plan.gqa == plan.gqa and builder._precision.block_size == block
    assert builder._precision.window == 96
    monkeypatch.setattr(
        turboquant_metadata.AscendAttentionMetadataBuilder,
        "build",
        lambda *args: SimpleNamespace(precision_requests=()),
        raising=False,
    )
    builder.speculative_config = None
    metadata = builder.build(0, SimpleNamespace(_seq_lens_cpu=torch.tensor([1])))
    assert metadata.turboquant_plan is builder.plan
    metadata.turboquant_native_e8 = not backend._standalone_e8
    with pytest.raises(ValueError, match="execution plan"):
        backend.forward(None, None, None, None, (), metadata)
    metadata.turboquant_native_e8 = backend._standalone_e8
    metadata.turboquant_plan = bind_plan(engine(turboquant_hybrid=True))
    with pytest.raises(ValueError, match="execution plan"):
        backend.forward(None, None, None, None, (), metadata)
    with pytest.raises(ValueError, match="dispatch disagrees"):
        builder._precision.build(None, None, None, None, 4, e8=not backend._uses_e8)
    with pytest.raises(ValueError, match="block size disagrees"):
        PrecisionPlanner(96, 2, 96, device, block_size=block * 2, plan=builder.plan)
    with pytest.raises(ValueError, match="bound engine"):
        turboquant_metadata.AscendTurboQuantMetadataBuilder(spec, ["attn"], config, device, plan=bind_plan(engine()))
    with pytest.raises(ValueError, match="retention policy"):
        backend.forward(None, None, None, None, (), SimpleNamespace(turboquant_hybrid_chunks=()))
    assert not turboquant_ops.turboquant_decode_graph_supported(plan=plan)
    assert builder.get_cudagraph_support(config, spec) == turboquant_metadata.AttentionCGSupport.NEVER
    with pytest.raises(ValueError, match="disagrees"):
        TurboQuantOpsAdapter(TurboQuantOpsConfig(codec=other), plan=plan)
    spec.precision_window += 1
    with pytest.raises(ValueError, match="disagrees"):
        plan.for_spec(spec)


def test_graph_probes_use_bound_engine_ops(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TURBOQUANT", "1")
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "E8")
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_FALLBACK_STAGES", "")
    config = engine()
    plan = bind_plan(config)
    monkeypatch.delenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE")
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_FALLBACK_STAGES", "all")
    monkeypatch.setattr(turboquant_ops, "turboquant_e8_standalone_supported", lambda ops: ops is plan.ops)
    assert turboquant_ops.turboquant_decode_graph_supported(config)
    assert not turboquant_ops.turboquant_decode_graph_supported(engine())


@pytest.mark.parametrize("legacy", [False, True])
def test_explicit_plan_never_reads_another_launch(monkeypatch, legacy):
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TURBOQUANT", "1")
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "LM4")
    engine_config = engine(turboquant_legacy_sink_tail=legacy)
    plan = bind_plan(engine_config)
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "invalid")
    engine_config.additional_config.pop("turboquant_legacy_sink_tail")
    plan.validate_dispatch(precision=False, sink_tail=legacy)
    with pytest.raises(ValueError, match="retention policy"):
        plan.validate_dispatch(precision=True, sink_tail=legacy)
    assert turboquant_hybrid_enabled(engine_config) is legacy
    assert AscendTurboQuantBackend.get_supported_kernel_block_sizes(plan=plan) == [128]
    assert AscendTurboQuantBackend.get_kv_cache_shape(1, 128, 4, 256, plan=plan)[0] == 2
    adapter = TurboQuantOpsAdapter(plan=plan)
    codec = adapter.get_or_create_emulator(256, torch.device("cpu"))
    assert codec.plan is plan
    with pytest.raises(ValueError, match="emulator codec"):
        TurboQuantEmulator(256, torch.device("cpu"), codec=QuantType.TURBOQUANT_E8, plan=plan)
    current = SimpleNamespace(get_current_vllm_config_or_none=lambda: engine_config)
    monkeypatch.setitem(sys.modules, "vllm.config", current)
    assert TurboQuantEmulator(256, torch.device("cpu")).plan is plan
    assert TurboQuantOpsAdapter().plan is plan


def test_serialized_engine_snapshot_preserves_plan(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TURBOQUANT", "1")
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "E8")
    config = engine(turboquant_hybrid=True)
    plan = bind_plan(config)
    receiver, sender = Pipe(duplex=False)
    with receiver, sender:
        sender.send(config)
        monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "LM4")
        restored = receiver.recv()
    assert restored is not config
    assert resolve_plan(restored) == plan
    assert resolve_plan(restored) is resolve_plan(restored)
    assert resolve_plan(restored).ops.uses_e8
    assert turboquant_precision_window(restored) == 96


@pytest.mark.parametrize("uses_e8", [True, False])
def test_worker_block_sizes_follow_serialized_spec(monkeypatch, uses_e8):
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "invalid-worker-environment")
    sizes = AscendTurboQuantBackend.get_supported_kernel_block_sizes(SimpleNamespace(uses_e8=uses_e8))
    assert 128 in sizes
    assert (1024 in sizes) is uses_e8
