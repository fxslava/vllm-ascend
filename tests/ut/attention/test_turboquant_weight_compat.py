# SPDX-License-Identifier: Apache-2.0
"""TurboQuant owns the GQA cache while weight quantization stays independent."""

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVQuantMode

from vllm_ascend.core.kv_cache_interface import turboquant_cache_spec
from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig
from vllm_ascend.quantization.methods.kv_cache.turboquant.capabilities import validate_weight_config
from vllm_ascend.quantization.quant_type import QuantType


@pytest.mark.parametrize("codec", [QuantType.TURBOQUANT_LM4, QuantType.TURBOQUANT_E8])
@pytest.mark.parametrize("weight", [None, "W8A8_DYNAMIC", "W4A8_DYNAMIC", "W8A8_MXFP8"])
def test_cache_codec_preserves_weight_selection(codec, weight):
    projection = "model.layers.0.self_attn.k_proj.weight"
    quant_config = AscendModelSlimConfig({projection: weight}) if weight else None
    engine = SimpleNamespace(quant_config=quant_config)
    validate_weight_config(engine)
    spec = FullAttentionSpec(block_size=128, num_kv_heads=4, head_size=256, dtype=torch.bfloat16)
    packed = turboquant_cache_spec(spec, codec=codec)
    assert packed.codec is codec
    assert packed.uses_e8 is (codec is QuantType.TURBOQUANT_E8)
    assert engine.quant_config is quant_config
    if weight:
        assert quant_config.quant_description[projection] == weight


@pytest.mark.parametrize(
    "recipe, reason",
    [
        ({"kv_cache_type": "C8", "model.layers.0.self_attn.k_proj.kv_cache_scale": "C8"}, "C8"),
        ({"model.layers.0.self_attn.quant_type": "QK_INT8_DYNAMIC_V_INT8"}, "QFA INT8"),
        ({"fa_quant_type": "FAKQuant", "model.layers.0.fa_k.scale": "C8"}, "FA quantization"),
        ({"indexer_quant_type": "INT8_DYNAMIC", "model.layers.0.indexer.quant_type": "INT8_DYNAMIC"}, "indexer"),
    ],
)
def test_checkpoint_attention_quantization_conflicts_even_with_auto_dtype(recipe, reason):
    engine = SimpleNamespace(
        quant_config=AscendModelSlimConfig(recipe), cache_config=SimpleNamespace(cache_dtype="auto")
    )
    with pytest.raises(ValueError, match=f"TurboQuant GQA.*{reason}"):
        validate_weight_config(engine)


def test_weight_quant_type_cannot_select_a_cache_codec():
    spec = FullAttentionSpec(block_size=128, num_kv_heads=4, head_size=256, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="Invalid TurboQuant codec"):
        turboquant_cache_spec(spec, codec=QuantType.W8A8)


def test_per_layer_kv_dtype_cannot_be_repacked():
    spec = FullAttentionSpec(
        block_size=128, num_kv_heads=4, head_size=256, dtype=torch.int8, kv_quant_mode=KVQuantMode.INT8_PER_TOKEN_HEAD
    )
    with pytest.raises(ValueError, match="per-layer KV quantization"):
        turboquant_cache_spec(spec)
