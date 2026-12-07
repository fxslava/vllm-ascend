# SPDX-License-Identifier: Apache-2.0
"""Worker-owned hooks for the optional KV importance collector."""

import subprocess
from functools import wraps
from pathlib import Path

import torch
from vllm.distributed.parallel_state import get_tp_group, get_world_group
from vllm.logger import logger
from vllm.model_executor.models.utils import extract_layer_index
from vllm.v1.attention.backend import AttentionType
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec

from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl
from vllm_ascend.attention.kv_importance_telemetry import LayerMoments, _build_artifact, _write_artifact
from vllm_ascend.attention.mla_v1 import AscendMLAImpl
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, LegacyMLAAttentionSpec, get_group_layer_layouts


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        from vllm_ascend._version import __version__  # noqa: PLC0415

        # setuptools-scm appends the abbreviated commit to source builds.
        return __version__.partition("+g")[2].split(".")[0] or "unknown"


def _is_full_precision_full_attention(spec, impl, manager) -> bool:
    return (
        (
            isinstance(spec, (FullAttentionSpec, LegacyMLAAttentionSpec))
            or (type(spec) is AttentionSpec and manager is FullAttentionManager)
        )
        and not getattr(spec, "is_draft", False)
        and spec.dtype in (torch.float16, torch.bfloat16)
        and not getattr(spec, "kv_quant_mode", 0)
        and not any(getattr(spec, field, None) for field in ("sliding_window", "attention_chunk_size", "rswa_window"))
        and getattr(impl, "sliding_window", None) is None
        and not getattr(impl, "fa_quant_layer", False)
        and not getattr(impl, "enable_c8_quant", False)
    )


class KVImportanceHooks:
    def __init__(self, worker, cache_config, output: str):
        config = worker.vllm_config
        parallel = config.parallel_config
        if not config.model_config.enforce_eager:
            raise ValueError("KV telemetry requires --enforce-eager so every evaluated forward is recorded")
        if (
            parallel.data_parallel_size > 1
            or max(parallel.prefill_context_parallel_size, parallel.decode_context_parallel_size) > 1
        ):
            raise ValueError("KV telemetry requires data and context parallel sizes of 1")
        if config.speculative_config is not None:
            raise ValueError("KV telemetry requires speculative decoding to be disabled")
        if config.kv_transfer_config is not None:
            raise ValueError("KV telemetry requires a colocated KV cache")

        self.output = Path(output).expanduser().resolve()
        self.model = str(config.model_config.model)
        self.git_commit = _git_commit()
        self.total_kv_heads = config.model_config.get_total_num_kv_heads()
        self.world = get_world_group()
        self.tp_rank = get_tp_group().rank_in_group
        self.recording = False
        self.finalized = False
        self.layers: dict[str, LayerMoments] = {}
        self._attach_attention(config.compilation_config.static_forward_context, cache_config)
        if not self.layers and self.world.world_size == 1:
            raise ValueError("KV telemetry found no supported full-attention layers with BF16/FP16 caches")

        execute = worker.execute_model

        @wraps(execute)
        def execute_with_telemetry(*args, **kwargs):
            self.recording = not self.finalized
            try:
                return execute(*args, **kwargs)
            finally:
                self.recording = False

        worker.execute_model = execute_with_telemetry

    def _attach_attention(self, context, cache_config) -> None:
        specs = {
            name: (spec, getattr(group, "manager_cls", None))
            for group in cache_config.kv_cache_groups
            for name, spec in get_group_layer_layouts(group).items()
        }
        for name, module in context.items():
            impl = getattr(module, "impl", None)
            source = getattr(impl, "kv_sharing_target_layer_name", None) or name
            spec, manager = specs.get(source, (None, None))
            if not _is_full_precision_full_attention(spec, impl, manager):
                continue
            if type(impl) is AscendMLAImpl:
                if impl.enable_kv_nz or impl.num_kv_heads != 1:
                    raise ValueError(f"KV telemetry requires a single-head ND content cache for MLA layer {name}")
                layer = LayerMoments(extract_layer_index(name), 1, impl.kv_lora_rank, impl.scale, name, "mla_content")
                self._attach_mla(impl, layer)
            elif isinstance(impl, AscendAttentionBackendImpl) and impl.attn_type == AttentionType.DECODER:
                layer = LayerMoments(
                    extract_layer_index(name), impl.num_kv_heads, impl.head_size, impl.scale, source, "post_rope"
                )
                self._attach_gqa(name, impl, layer)
            else:
                # Sparse/indexer, recurrent and custom attention use different logit metrics.
                continue
            self.layers[name] = layer

    def _attach_gqa(self, name, impl, moments: LayerMoments) -> None:
        forward = impl.forward

        @wraps(forward)
        def forward_with_telemetry(layer, query, key, value, kv_cache, attn_metadata, *args, **kwargs):
            if self.recording and attn_metadata is not None:
                count = attn_metadata.num_actual_tokens
                own_key = moments.key_source == name
                if own_key and key is None:
                    raise RuntimeError(f"KV telemetry did not receive current keys for {name}")
                moments.update(query[:count], key[:count] if own_key else None)
            return forward(layer, query, key, value, kv_cache, attn_metadata, *args, **kwargs)

        impl.forward = forward_with_telemetry

    def _attach_mla(self, impl, moments: LayerMoments) -> None:
        preprocess = impl._mla_preprocess

        @wraps(preprocess)
        def preprocess_with_telemetry(layer_name, hidden_states, kv_cache, attn_metadata):
            result = preprocess(layer_name, hidden_states, kv_cache, attn_metadata)
            if self.recording:
                self._record_mla(impl, moments, result, kv_cache, attn_metadata)
            return result

        impl._mla_preprocess = preprocess_with_telemetry
        impl.mla_preprocess_only_decode = self._wrap_mla_preprocessing(impl.mla_preprocess_only_decode, impl, moments)
        impl.mla_preprocess_prolog_v3 = self._wrap_mla_preprocessing(impl.mla_preprocess_prolog_v3, impl, moments)

    def _wrap_mla_preprocessing(self, preprocess, impl, moments: LayerMoments):
        @wraps(preprocess)
        def preprocess_with_telemetry(hidden_states, kv_cache, attn_metadata):
            result = preprocess(hidden_states, kv_cache, attn_metadata)
            if self.recording:
                self._record_mla(impl, moments, result, kv_cache, attn_metadata)
            return result

        return preprocess_with_telemetry

    @staticmethod
    def _record_mla(impl, moments: LayerMoments, result, kv_cache, metadata) -> None:
        decode, prefill = result[:2]
        decode_tokens, total_tokens = metadata.num_decode_tokens, metadata.num_actual_tokens
        if decode is not None:
            # The decode prolog already absorbed the content projection.
            flash = metadata.external_flashmla
            slots = flash.slots if flash is not None else metadata.slot_mapping
            moments.update(decode.ql_nope[:decode_tokens], kv_cache[0], key_slots=slots[:decode_tokens])
        if prefill is not None:
            # Prefill consumes the unabsorbed content queries. Pull them back
            # to the latent space with the same per-head key projection.
            moments.update(
                prefill.q_nope[: total_tokens - decode_tokens],
                kv_cache[0],
                key_slots=metadata.slot_mapping[decode_tokens:total_tokens],
                absorption=impl.W_UK_T,
            )

    def finalize(self) -> str | None:
        if self.finalized:
            return str(self.output) if self.world.rank_in_group == 0 else None
        local = self.tp_rank, {name: layer.snapshot() for name, layer in self.layers.items() if layer.token_count}
        snapshots = [local]
        writer = self.world.rank_in_group == 0
        if self.world.world_size > 1:
            snapshots = [None] * self.world.world_size if writer else None
            torch.distributed.gather_object(local, snapshots, dst=self.world.ranks[0], group=self.world.cpu_group)
        error = [None]
        try:
            if writer:
                assert snapshots is not None
                artifact = _build_artifact(snapshots, self.model, self.git_commit, self.total_kv_heads)
                _write_artifact(artifact, self.output)
                logger.info("Wrote KV importance telemetry to %s", self.output)
        except Exception as exc:
            if self.world.world_size == 1:
                raise
            error[0] = str(exc)
        if self.world.world_size > 1:
            torch.distributed.broadcast_object_list(error, src=self.world.ranks[0], group=self.world.cpu_group)
        if error[0] is not None:
            raise RuntimeError(f"Could not export KV importance telemetry: {error[0]}")
        self.finalized = True
        return str(self.output) if writer else None
