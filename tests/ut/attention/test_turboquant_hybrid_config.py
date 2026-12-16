# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engine-local hybrid cache configuration validation."""

import ast
import logging
import sys
from enum import Enum
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm_ascend import envs
from vllm_ascend.attention.turboquant_config import (
    TurboQuantOpsConfig,
    turboquant_hybrid_enabled,
    turboquant_quant_mode,
)


@pytest.fixture
def clean_mode_env(monkeypatch):
    monkeypatch.delenv("TURBOQUANT_QUANT_MODE", raising=False)
    monkeypatch.delenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", raising=False)


@pytest.mark.usefixtures("clean_mode_env")
@pytest.mark.parametrize("name", ["TURBOQUANT_QUANT_MODE", "VLLM_ASCEND_TURBOQUANT_QUANT_MODE"])
@pytest.mark.parametrize(
    "value,expected", [("0", 0), ("uniform", 0), ("1", 1), ("INT4", 1), (" lm4 ", 1), ("2", 2), ("e8", 2)]
)
def test_quant_mode_aliases(monkeypatch, name, value, expected):
    monkeypatch.setenv(name, value)
    assert turboquant_quant_mode() == expected
    assert TurboQuantOpsConfig.from_env().quant_mode == expected


@pytest.mark.usefixtures("clean_mode_env")
def test_quant_mode_default_and_conflicts(monkeypatch):
    assert turboquant_quant_mode() == 0
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", "LM4")
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "1")
    assert turboquant_quant_mode() == 1
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "E8")
    with pytest.raises(ValueError, match="conflicts.*unset the legacy"):
        turboquant_quant_mode()


@pytest.mark.usefixtures("clean_mode_env")
@pytest.mark.parametrize("value", ["", "INT8", "3", "-1", "false"])
def test_quant_mode_typos_fail_instead_of_using_int4(monkeypatch, value):
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", value)
    with pytest.raises(ValueError, match="TURBOQUANT_QUANT_MODE must be"):
        TurboQuantOpsConfig.from_env()


@pytest.mark.usefixtures("clean_mode_env")
def test_plugin_registration_recognizes_only_known_legacy_mode(monkeypatch):
    registry = {}
    envs.register_turboquant_envs(registry)
    envs.register_turboquant_envs(registry)
    assert set(registry) == {"VLLM_ASCEND_TURBOQUANT_QUANT_MODE"}
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "E8")
    assert registry["VLLM_ASCEND_TURBOQUANT_QUANT_MODE"]() == 2
    # Core's VLLM_* scan will recognize the alias while retaining typo checks.
    assert "VLLM_ASCEND_TURBOQUANT_QUANT_MOD" not in registry
    assert not "TURBOQUANT_QUANT_MODE".startswith("VLLM_")


def test_platform_entrypoint_registers_alias_before_validation(monkeypatch):
    core_envs = ModuleType("vllm.envs")
    core_envs.environment_variables = {}
    monkeypatch.setitem(sys.modules, "vllm.envs", core_envs)
    monkeypatch.setattr(sys.modules["vllm"], "envs", core_envs, raising=False)
    register = _platform_function("register", filename="vllm_ascend/__init__.py")
    assert register() == "vllm_ascend.platform.NPUPlatform"
    assert "VLLM_ASCEND_TURBOQUANT_QUANT_MODE" in core_envs.environment_variables


@pytest.mark.usefixtures("clean_mode_env")
@pytest.mark.parametrize("mode", ["LM4", "E8"])
def test_mode_selection_cannot_silently_leave_backend_disabled(monkeypatch, mode):
    monkeypatch.setenv("ENABLE_TURBOQUANT", "0")
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", mode)
    config = _engine_config()
    config.additional_config = {}
    with pytest.raises(ValueError, match="also export ENABLE_TURBOQUANT=1"):
        _platform_function("_validate_turboquant_config")(config)


@pytest.mark.usefixtures("clean_mode_env")
@pytest.mark.parametrize("mode,hybrid", [("LM4", False), ("LM4", True), ("E8", True)])
def test_startup_logs_codebook_and_precision_activation(monkeypatch, caplog, mode, hybrid):
    monkeypatch.setenv("ENABLE_TURBOQUANT", "1")
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", mode)
    config = _engine_config()
    config.additional_config["turboquant_hybrid"] = hybrid
    config.model_config.is_hybrid = True
    with caplog.at_level(logging.INFO):
        _platform_function("_validate_turboquant_config")(config)
    assert mode in caplog.text
    assert ("sliding precision window active" in caplog.text) == hybrid
    assert ("two E8 packet planes" in caplog.text) == (mode == "E8")
    assert not any(record.levelno >= logging.WARNING for record in caplog.records)


@pytest.mark.usefixtures("clean_mode_env")
def test_e8_live_serving_requires_packet_native_stages(monkeypatch):
    monkeypatch.setenv("ENABLE_TURBOQUANT", "1")
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", "E8")
    config = _engine_config()
    config.additional_config = {}
    with pytest.raises(ValueError, match="Standalone TurboQuant E8 requires.*scatter,decode"):
        _platform_function("_validate_turboquant_config")(config)


@pytest.mark.usefixtures("clean_mode_env")
def test_e8_standalone_accepts_graph_mode_without_sink_tail(monkeypatch):
    monkeypatch.setenv("ENABLE_TURBOQUANT", "1")
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", "E8")
    monkeypatch.setattr(
        sys.modules["vllm_ascend.attention.turboquant_ops"],
        "turboquant_e8_standalone_supported",
        lambda config=None: True,
    )
    config = _engine_config()
    config.additional_config = {}
    config.model_config.enforce_eager = False
    _platform_function("_validate_turboquant_config")(config)
    assert not config.model_config.enforce_eager
    assert config.additional_config == {}


@pytest.mark.usefixtures("clean_mode_env")
@pytest.mark.parametrize(
    "field,value,match",
    [
        ("dtype", torch.float16, "BF16 model"),
        ("head_size", 128, "D=256"),
        ("speculative_config", SimpleNamespace(method="mtp"), "speculative decoding or MTP"),
        ("cache_dtype", "fp8", "kv-cache-dtype auto"),
    ],
)
def test_e8_rejects_incompatible_serving_flags(monkeypatch, field, value, match):
    monkeypatch.setenv("ENABLE_TURBOQUANT", "1")
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", "E8")
    config = _engine_config()
    if field == "head_size":
        config.model_config.get_head_size = lambda: value
    else:
        target = config.model_config if field == "dtype" else config.cache_config if field == "cache_dtype" else config
        setattr(target, field, value)
    with pytest.raises(ValueError, match=match):
        _platform_function("_validate_turboquant_config")(config)


@pytest.mark.parametrize("additional_config", [None, {}, {"turboquant_hybrid": False}])
def test_hybrid_is_opt_in(additional_config):
    assert not turboquant_hybrid_enabled(SimpleNamespace(additional_config=additional_config))


def test_hybrid_configuration_is_engine_local():
    enabled = SimpleNamespace(additional_config={"turboquant_hybrid": True})
    disabled = SimpleNamespace(additional_config={})
    assert turboquant_hybrid_enabled(enabled)
    assert not turboquant_hybrid_enabled(disabled)
    assert disabled.additional_config == {}


@pytest.mark.parametrize("value", ["true", "false", 0, 1, {}, None])
def test_hybrid_rejects_ambiguous_configuration(value):
    with pytest.raises(TypeError, match="must be a boolean"):
        turboquant_hybrid_enabled(SimpleNamespace(additional_config={"turboquant_hybrid": value}))


def test_hybrid_rejects_non_mapping_additional_config():
    with pytest.raises(TypeError, match="must be a dictionary"):
        turboquant_hybrid_enabled(SimpleNamespace(additional_config=[]))


def _platform_function(name, *, filename="vllm_ascend/platform.py", **dependencies):
    path = Path(__file__).resolve().parents[3] / filename
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    function.decorator_list = []
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), function],
        type_ignores=[],
    )
    namespace = {"torch": torch, "logger": logging.getLogger(__name__), **dependencies}
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace[name]


def _engine_config():
    return SimpleNamespace(
        additional_config={"turboquant_hybrid": True},
        use_v2_model_runner=False,
        model_config=SimpleNamespace(
            get_head_size=lambda: 256, dtype=torch.bfloat16, use_mla=False, max_model_len=4096
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, prefill_context_parallel_size=1),
        cache_config=SimpleNamespace(block_size=128),
        kv_transfer_config=None,
    )


@pytest.mark.parametrize("enabled", [False, True])
def test_platform_validates_hybrid_backend_selection(monkeypatch, enabled):
    monkeypatch.setenv("ENABLE_TURBOQUANT", str(int(enabled)))
    validate = _platform_function("_validate_turboquant_config")
    if enabled:
        validate(_engine_config())
    else:
        with pytest.raises(ValueError, match="requires TurboQuant attention"):
            validate(_engine_config())


@pytest.mark.parametrize("field,value", [("block_size", 256)])
def test_platform_rejects_incompatible_hybrid_layout(monkeypatch, field, value):
    monkeypatch.setenv("ENABLE_TURBOQUANT", "1")
    config = _engine_config()
    setattr(config.cache_config if field == "block_size" else config, field, value)
    with pytest.raises(ValueError, match="requires"):
        _platform_function("_validate_turboquant_config")(config)


@pytest.mark.parametrize("field", ["decode_context_parallel_size", "prefill_context_parallel_size"])
def test_platform_rejects_sharded_hybrid_context(monkeypatch, field):
    monkeypatch.setenv("ENABLE_TURBOQUANT", "1")
    config = _engine_config()
    setattr(config.parallel_config, field, 2)
    with pytest.raises(ValueError, match="unsharded context"):
        _platform_function("_validate_turboquant_config")(config)


def test_platform_rejects_speculation_before_metadata_build(monkeypatch):
    monkeypatch.setenv("ENABLE_TURBOQUANT", "1")
    config = _engine_config()
    config.speculative_config = SimpleNamespace(method="mtp", num_speculative_tokens=1)
    with pytest.raises(ValueError, match="speculative decoding or MTP"):
        _platform_function("_validate_turboquant_config")(config)


class _GraphMode(Enum):
    NONE = 0
    PIECEWISE = 1
    FULL = 2
    FULL_DECODE_ONLY = 3
    FULL_AND_PIECEWISE = 4

    def has_full_cudagraphs(self):
        return self not in (self.NONE, self.PIECEWISE)


@pytest.mark.parametrize("swa_sink", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
def test_bf16_full_graph_config_keeps_swa_prefill_outside_full_capture(monkeypatch, swa_sink, compiled):
    config_module = sys.modules.get("vllm.config", ModuleType("vllm.config"))
    monkeypatch.setitem(sys.modules, "vllm.config", config_module)
    monkeypatch.setattr(config_module, "CompilationMode", SimpleNamespace(VLLM_COMPILE=1), raising=False)
    compilation_module = ModuleType("vllm.config.compilation")
    compilation_module.CUDAGraphMode = _GraphMode
    monkeypatch.setitem(sys.modules, "vllm.config.compilation", compilation_module)
    monkeypatch.setenv("ENABLE_TURBOQUANT", "0")
    config = _engine_config()
    config.additional_config = {"swa_sink_prefill": {"enabled": swa_sink}}
    config.compilation_config = SimpleNamespace(
        cudagraph_mode=_GraphMode.FULL, mode=int(compiled), pass_config=SimpleNamespace(fuse_attn_quant=True)
    )
    _platform_function("_apply_turboquant_graph_mode")(config)
    expected = _GraphMode.FULL_AND_PIECEWISE if compiled else _GraphMode.FULL_DECODE_ONLY
    assert config.compilation_config.cudagraph_mode is (expected if swa_sink else _GraphMode.FULL)
    assert config.compilation_config.pass_config.fuse_attn_quant is not swa_sink


@pytest.mark.parametrize("mode", ["LM4", "E8"])
def test_standalone_full_and_piecewise_preserves_async_block_1024(monkeypatch, mode):
    from vllm_ascend.attention import turboquant_ops

    config_module = sys.modules.get("vllm.config", ModuleType("vllm.config"))
    monkeypatch.setitem(sys.modules, "vllm.config", config_module)
    compilation_mode = SimpleNamespace(NONE=0, VLLM_COMPILE=1)
    monkeypatch.setattr(config_module, "CompilationMode", compilation_mode, raising=False)
    compilation_module = ModuleType("vllm.config.compilation")
    compilation_module.CUDAGraphMode = _GraphMode
    monkeypatch.setitem(sys.modules, "vllm.config.compilation", compilation_module)
    monkeypatch.setattr(turboquant_ops, "load_turboquant_extension", lambda: True)
    monkeypatch.setattr(turboquant_ops, "_is_op_registered", lambda namespace, name: True)
    monkeypatch.delenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", raising=False)
    monkeypatch.setenv("ENABLE_TURBOQUANT", "1")
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", mode)
    monkeypatch.setenv("TURBOQUANT_KERNEL_STAGES", "scatter,decode")
    config = _engine_config()
    config.additional_config = {}
    config.cache_config.block_size = 1024
    config.model_config.enforce_eager = False
    config.scheduler_config = SimpleNamespace(async_scheduling=True)
    config.compilation_config = SimpleNamespace(
        cudagraph_mode=_GraphMode.FULL_AND_PIECEWISE, mode=compilation_mode.VLLM_COMPILE
    )
    assert turboquant_ops.turboquant_decode_graph_supported()
    _platform_function("_apply_turboquant_graph_mode")(config)
    assert config.compilation_config.cudagraph_mode is _GraphMode.FULL_AND_PIECEWISE
    assert config.scheduler_config.async_scheduling
    assert config.cache_config.block_size == 1024
    assert not config.model_config.enforce_eager


@pytest.mark.parametrize("compiled", [False, True])
def test_hybrid_never_uses_full_capture_even_when_native_decode_is_registered(monkeypatch, compiled):
    from vllm_ascend.attention import turboquant_v1

    config_module = sys.modules.get("vllm.config", ModuleType("vllm.config"))
    monkeypatch.setitem(sys.modules, "vllm.config", config_module)
    compilation_mode = SimpleNamespace(NONE=0, VLLM_COMPILE=1)
    monkeypatch.setattr(config_module, "CompilationMode", compilation_mode, raising=False)
    compilation_module = ModuleType("vllm.config.compilation")
    compilation_module.CUDAGraphMode = _GraphMode
    monkeypatch.setitem(sys.modules, "vllm.config.compilation", compilation_module)
    monkeypatch.setattr(turboquant_v1, "turboquant_decode_graph_supported", lambda config=None: True)
    monkeypatch.setenv("ENABLE_TURBOQUANT", "1")
    config = _engine_config()
    config.compilation_config = SimpleNamespace(cudagraph_mode=_GraphMode.FULL, mode=int(compiled))
    _platform_function("_apply_turboquant_graph_mode")(config)
    assert config.compilation_config.cudagraph_mode == (_GraphMode.PIECEWISE if compiled else _GraphMode.NONE)


@pytest.mark.parametrize("initial,expected", [(64, 64), (128, 128), (896, 1024), (1024, 1024), (1664, 1024)])
def test_e8_precision_preserves_scheduler_geometry(monkeypatch, initial, expected):
    monkeypatch.setenv("ENABLE_TURBOQUANT", "1")
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", "2")
    monkeypatch.delenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", raising=False)
    if "vllm.utils.torch_utils" not in sys.modules:
        utils = ModuleType("vllm.utils.torch_utils")
        utils.STR_DTYPE_TO_TORCH_DTYPE = {}
        utils.get_dtype_size = lambda dtype: dtype.itemsize
        monkeypatch.setitem(sys.modules, "vllm.utils.torch_utils", utils)
    config = _engine_config()
    config.model_config.get_num_kv_heads = lambda _: 4
    config.additional_config = {"swa_sink_prefill": {"enabled": True, "swa_window": 73}}
    config.cache_config = SimpleNamespace(
        block_size=initial,
        mamba_block_size=initial,
        mamba_page_size_padded=initial * 4096,
        mamba_cache_mode="align",
        cache_dtype="auto",
    )
    _platform_function(
        "_round_block_size_for_turboquant_decode",
        turboquant_enabled=lambda _: True,
        get_sparse_index_kpool=lambda _: None,
    )(config)
    assert config.cache_config.block_size == config.cache_config.mamba_block_size == expected
    assert config.cache_config.mamba_page_size_padded == max(initial, expected) * 4096
    _platform_function("_validate_turboquant_config")(config)


def test_late_mamba_page_alignment_keeps_128_token_attention_blocks():
    config = _engine_config()
    config.cache_config.block_size = 896
    config.cache_config.mamba_page_size_padded = 896 * 4096
    config.cache_config.mamba_cache_mode = "align"
    config.cache_config.mamba_block_size = 896
    _platform_function("_round_block_size_for_turboquant_decode", turboquant_enabled=lambda _: True)(config)
    assert config.cache_config.block_size == config.cache_config.mamba_block_size == 128
    assert config.cache_config.mamba_page_size_padded == 896 * 4096


@pytest.mark.parametrize("mode,block", [(0, 128), (2, 1024)])
def test_qwen_hybrid_preserves_aligned_recurrent_prefix_checkpoints(monkeypatch, mode, block):
    monkeypatch.setenv("TURBOQUANT_QUANT_MODE", str(mode))
    monkeypatch.delenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", raising=False)
    config = _engine_config()
    config.cache_config.block_size = block
    config.scheduler_config = SimpleNamespace(disable_hybrid_kv_cache_manager=False)
    config.speculative_config = None
    config.cache_config.enable_prefix_caching = True
    config.cache_config.mamba_cache_mode = "align"
    config.cache_config.mamba_block_size = 128
    monkeypatch.setenv("ENABLE_TURBOQUANT", "1")
    update = _platform_function(
        "verify_and_update_config",
        filename="vllm_ascend/patch/platform/patch_mamba_config.py",
        MambaModelConfig=SimpleNamespace(verify_and_update_config=lambda _: None),
        _using_kv_store=lambda _: False,
        _get_sparse_index_kpool=lambda _: None,
    )
    update(None, config)
    assert config.cache_config.enable_prefix_caching
    assert config.cache_config.mamba_cache_mode == "align"
    assert config.cache_config.mamba_block_size == config.cache_config.block_size == block


@pytest.mark.parametrize("dtype", ["int4_per_token_head", "turboquant_4bit_nc", "auto"])
def test_non_gqa_mamba_preserves_alignment_and_prefix(monkeypatch, dtype):
    monkeypatch.setenv("ENABLE_TURBOQUANT", "0")
    config = _engine_config()
    config.additional_config = {}
    config.cache_config = SimpleNamespace(
        cache_dtype=dtype, block_size=896, mamba_block_size=896, mamba_cache_mode="align", enable_prefix_caching=True
    )
    config.scheduler_config = SimpleNamespace(disable_hybrid_kv_cache_manager=False)
    config.speculative_config = None
    update = _platform_function(
        "verify_and_update_config",
        filename="vllm_ascend/patch/platform/patch_mamba_config.py",
        MambaModelConfig=SimpleNamespace(verify_and_update_config=lambda _: None),
        _using_kv_store=lambda _: False,
        _get_sparse_index_kpool=lambda _: None,
    )
    update(None, config)
    assert config.cache_config.enable_prefix_caching
    assert config.cache_config.mamba_cache_mode == "align"
    assert config.cache_config.mamba_block_size == config.cache_config.block_size == 896
