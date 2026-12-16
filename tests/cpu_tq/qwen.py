# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline single-request Qwen3.5 text inference with RAM-backed attention."""

import argparse
import inspect
import json
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer, DynamicCache, Qwen3_5ForCausalLM
from transformers.cache_utils import DynamicLayer

from tests.cpu_tq.policy import (
    GQACodec,
    Retention,
    TurboQuantEmulator,
    bind_plan,
    e8,
    reference_cache,
    turboquant_layout,
    turboquant_page_size_bytes,
)
from tests.cpu_tq.runtime import RamPages, cpu_runtime


def cpu_plan(limit):
    config = SimpleNamespace(
        additional_config={},
        cache_config=SimpleNamespace(cache_dtype="auto"),
        model_config=SimpleNamespace(max_model_len=limit),
        parallel_config=SimpleNamespace(),
    )
    plan = bind_plan(config)
    if plan.ops.kernel_stages or plan.gqa.retention != Retention.FULL:
        raise ValueError("CPU harness requires full retention and no native kernel stages")
    if not plan.gqa.enabled and plan.gqa.codec != GQACodec.UNIFORM:
        raise ValueError("A packed codec requires ENABLE_TURBOQUANT=1")
    return plan


class E8Pages:
    """Single-request packet storage in physical block, tile, head, byte order."""

    def __init__(self, plan, limit, codec, codebook):
        self.codec = codec
        self.codebook = codebook
        self.limit = limit
        self.block_size = plan.block_size
        self.num_blocks = -(-limit // self.block_size)
        self.length = 0
        self.planes = None

    @property
    def nbytes(self):
        return 0 if self.planes is None else self.planes.nbytes

    def _read(self, plane, length, dtype):
        labels, scales = e8.unpack_packets(plane.flatten(0, 2))
        heads = plane.size(2)

        def rows(data):
            return data.unflatten(0, (-1, heads)).transpose(1, 2).flatten(0, 1)[:length]

        rotated = reference_cache.decode_e8_labels(rows(labels), rows(scales))
        return self.codec.inverse_rotate(rotated).transpose(0, 1).unsqueeze(0).to(dtype)

    def update(self, key, value):
        if key.ndim != 4 or key.shape != value.shape or key.size(0) != 1 or key.dtype != value.dtype:
            raise ValueError("E8 RAM pages require matching single-request K/V")
        if key.device.type != "cpu" or value.device.type != "cpu":
            raise ValueError("E8 RAM pages require CPU tensors")
        _, heads, count, dim = key.shape
        end = self.length + count
        if not count or end > self.limit:
            raise ValueError("Invalid E8 cache length")
        shape = turboquant_layout.e8_cache_shape(self.num_blocks, self.block_size, heads, dim)
        if self.planes is None:
            self.planes = torch.zeros((2, *shape), dtype=torch.uint8)
        elif self.planes.shape[1:] != shape:
            raise ValueError("E8 cache geometry changed")
        slots = torch.arange(self.length, end)
        reference_cache.write_e8_device_slots(
            key[0].transpose(0, 1), value[0].transpose(0, 1), *self.planes, slots, self.codec, self.codebook
        )
        self.length = end
        return tuple(self._read(plane, end, key.dtype) for plane in self.planes)


class RamAttentionLayer(DynamicLayer):
    """Keep only packed bytes and scales between steps when the plan enables GQA."""

    def __init__(self, plan, limit, codec, codebook=None):
        super().__init__()
        self.codec = codec
        if plan.gqa.enabled and plan.ops.uses_e8:
            if codec is None or codebook is None:
                raise ValueError("E8 requires rotation and a codebook")
            self.data = E8Pages(plan, limit, codec, codebook)
            self.scales = None
        else:
            self.data = RamPages(plan.block_size, limit)
            self.scales = RamPages(plan.block_size, limit)
        self.length = 0

    def get_seq_length(self):
        return self.length

    def update(self, key_states, value_states, *args, **kwargs):
        if isinstance(self.data, E8Pages):
            key, value = self.data.update(key_states, value_states)
        elif self.codec is None:
            key, value = self.data.update(0, key_states, value_states)
        else:
            k, ks = self.codec.encode(key_states)
            v, vs = self.codec.encode(value_states, fold="value")
            k, v = self.data.update(0, k, v)
            ks, vs = self.scales.update(0, ks.unsqueeze(-1), vs.unsqueeze(-1))
            key = self.codec.decode(k, ks.squeeze(-1)).to(key_states.dtype)
            value = self.codec.decode(v, vs.squeeze(-1)).to(value_states.dtype)
        self.length = key.shape[-2]
        self.is_initialized = True
        return key, value

    @property
    def nbytes(self):
        return self.data.nbytes + (self.scales.nbytes if self.scales else 0)


@torch.inference_mode()
def generate(model, tokenizer, prompt, steps, device):
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    prefix = ids.shape[1]
    limit = prefix + steps
    config = model.config
    if steps < 1 or limit > config.max_position_embeddings:
        raise ValueError("Invalid generation length")
    plan = cpu_plan(limit)
    codec = TurboQuantEmulator(config.head_dim, device, plan=plan) if plan.gqa.enabled else None
    codebook = reference_cache.e8_encoder_codebook(device) if plan.ops.uses_e8 else None
    cache = DynamicCache(config=config)
    full = []
    for index, kind in enumerate(config.layer_types):
        if kind == "full_attention":
            layer = RamAttentionLayer(plan, limit, codec, codebook)
            cache.layers[index] = layer
            full.append(layer)

    # Transformers renamed the forward argument between 5.16 and 5.27.
    cache_arg = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
    output = []
    for _ in range(steps):
        result = model(input_ids=ids, use_cache=True, logits_to_keep=1, **{cache_arg: cache})
        logits = result.logits[:, -1]
        if logits.device != device or not torch.isfinite(logits).all():
            raise RuntimeError("Expected finite CPU logits")
        ids = logits.argmax(dim=-1, keepdim=True)
        output.append(int(ids[0, 0]))
        if output[-1] == tokenizer.eos_token_id:
            break

    length = prefix + len(output) - 1
    if not full or any(layer.length != length for layer in full):
        raise RuntimeError("Full attention cache length mismatch")
    if codec:
        geometry = plan.block_size, config.num_key_value_heads, config.head_dim
        page_size = (
            2 * turboquant_layout.e8_packed_plane_bytes(*geometry)
            if plan.ops.uses_e8
            else turboquant_page_size_bytes(*geometry)
        )
        if any(layer.nbytes != layer.data.num_blocks * page_size for layer in full):
            raise RuntimeError("Unexpected packed cache size")
    states = []
    for layer in cache.layers:
        if isinstance(layer, RamAttentionLayer):
            continue
        for group in (layer.conv_states, layer.recurrent_states):
            tensors = list(group.values()) if isinstance(group, dict) else [group]
            if not tensors or any(t is None or t.device != device for t in tensors):
                raise RuntimeError("Missing CPU linear attention state")
            states.extend(tensors)
    return dict(
        device=str(device),
        dtype=str(model.dtype),
        codec=plan.gqa.codec.name if codec else "dense",
        block_size=plan.block_size,
        full_layers=len(full),
        kv_bytes=sum(layer.nbytes for layer in full),
        linear_layers=len(cache.layers) - len(full),
        state_bytes=sum(t.nbytes for t in states),
        prompt_tokens=prefix,
        cached_tokens=length,
        logits_shape=list(logits.shape),
        tokens=output,
        text=tokenizer.decode(output, skip_special_tokens=True),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--prompt", default="What is the capital of France? Answer in one word.")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model, info = Qwen3_5ForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa", output_loading_info=True
    )
    if info["missing_keys"] or info["mismatched_keys"] or any(p.device.type != "cpu" for p in model.parameters()):
        raise RuntimeError("Incomplete CPU checkpoint load")
    with cpu_runtime() as runtime, runtime.npu.stream(runtime.npu.Stream()):
        print(json.dumps(generate(model.eval(), tokenizer, args.prompt, args.steps, runtime.device)))


if __name__ == "__main__":
    main()
