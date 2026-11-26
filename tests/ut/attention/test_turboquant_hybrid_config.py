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

from vllm_ascend.attention.turboquant_config import turboquant_hybrid_enabled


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


@pytest.mark.parametrize("field,value", [("block_size", 256), ("use_v2_model_runner", True)])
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
    monkeypatch.setattr(turboquant_v1, "turboquant_decode_graph_supported", lambda: True)
    monkeypatch.setenv("ENABLE_TURBOQUANT", "1")
    config = _engine_config()
    config.compilation_config = SimpleNamespace(cudagraph_mode=_GraphMode.FULL, mode=int(compiled))
    _platform_function("_apply_turboquant_graph_mode")(config)
    assert config.compilation_config.cudagraph_mode == (_GraphMode.PIECEWISE if compiled else _GraphMode.NONE)


def test_late_mamba_page_alignment_keeps_128_token_attention_blocks():
    config = _engine_config()
    config.cache_config.block_size = 896
    config.cache_config.mamba_page_size_padded = 896 * 4096
    config.cache_config.mamba_cache_mode = "align"
    config.cache_config.mamba_block_size = 896
    _platform_function("_round_block_size_for_turboquant_decode", turboquant_enabled=lambda _: True)(config)
    assert config.cache_config.block_size == config.cache_config.mamba_block_size == 128
    assert config.cache_config.mamba_page_size_padded == 896 * 4096


def test_qwen_hybrid_preserves_aligned_recurrent_prefix_checkpoints(monkeypatch):
    config = _engine_config()
    config.scheduler_config = SimpleNamespace(disable_hybrid_kv_cache_manager=False)
    config.speculative_config = None
    config.cache_config.enable_prefix_caching = True
    config.cache_config.mamba_cache_mode = "align"
    config.cache_config.mamba_block_size = 128
    utils = ModuleType("vllm_ascend.utils")
    utils.turboquant_enabled = lambda _: True
    monkeypatch.setitem(sys.modules, "vllm_ascend.utils", utils)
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
    assert config.cache_config.mamba_block_size == config.cache_config.block_size == 128
