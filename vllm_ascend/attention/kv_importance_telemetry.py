# SPDX-License-Identifier: Apache-2.0
"""Streaming attention-logit second moments and their spectral decomposition."""

import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

_ARTIFACT_SIZE_LIMIT = 100_000_000
_FP32_TILE_ELEMENTS = 4 * 1024 * 1024
_ENERGY_FRACTIONS = (0.95, 0.99)


@dataclass
class LayerMoments:
    layer_index: int
    kv_heads: int
    head_dim: int
    scale: float
    key_source: str
    representation: str
    token_count: int = 0
    s_q: torch.Tensor | None = None
    s_k: torch.Tensor | None = None

    @torch.no_grad()
    def update(
        self,
        query: torch.Tensor,
        key: torch.Tensor | None,
        *,
        key_slots: torch.Tensor | None = None,
        absorption: torch.Tensor | None = None,
    ) -> None:
        num_tokens, query_heads, _ = query.shape
        if not num_tokens:
            return
        tile_tokens = max(1, _FP32_TILE_ELEMENTS // (query_heads * self.head_dim))
        if absorption is not None:
            absorption = absorption.float()
        with torch.autocast(query.device.type, enabled=False):
            for start in range(0, num_tokens, tile_tokens):
                end = min(start + tile_tokens, num_tokens)
                q = query[start:end].float()
                if absorption is not None:
                    q = torch.bmm(q.transpose(0, 1), absorption).transpose(0, 1)
                q = q.mul(self.scale).reshape(end - start, self.kv_heads, -1, self.head_dim)
                q = q.transpose(0, 1).flatten(1, 2).contiguous()
                query_gram = torch.bmm(q.transpose(1, 2), q)
                if self.s_q is None:
                    self.s_q = query_gram
                else:
                    self.s_q.add_(query_gram)

                if key is not None:
                    if key_slots is None:
                        k = key[start:end]
                    else:
                        # MLA stores the post-RMSNorm content vector in the KV cache.
                        # Read only pages/offsets written by this forward.
                        slots = key_slots[start:end].to(torch.int64)
                        block_size = key.size(1)
                        k = key[slots // block_size, slots % block_size]
                    k = k.reshape(end - start, self.kv_heads, self.head_dim).float().transpose(0, 1).contiguous()
                    key_gram = torch.bmm(k.transpose(1, 2), k)
                    if self.s_k is None:
                        self.s_k = key_gram
                    else:
                        self.s_k.add_(key_gram)
        self.token_count += num_tokens

    def snapshot(self) -> dict:
        assert self.s_q is not None
        return {
            "layer_index": self.layer_index,
            "head_dim": self.head_dim,
            "scale": self.scale,
            "key_source": self.key_source,
            "representation": self.representation,
            "token_count": self.token_count,
            "S_Q": self.s_q.cpu(),
            "S_K": self.s_k.cpu() if self.s_k is not None else None,
        }


def _symmetric(matrix: torch.Tensor) -> torch.Tensor:
    return (matrix + matrix.mT) * 0.5


def _descending_eigh(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    values, vectors = torch.linalg.eigh(matrix)
    return values.flip(-1), vectors.flip(-1).contiguous()


def _spectrum(c_q: torch.Tensor, c_k: torch.Tensor) -> dict:
    values_q, basis_q = _descending_eigh(c_q.double())
    sqrt_q = (basis_q * values_q.clamp_min(0).sqrt().unsqueeze(-2)) @ basis_q.mT
    m_sym = _symmetric(sqrt_q @ c_k.double() @ sqrt_q)
    values_sym, basis_sym = _descending_eigh(m_sym)
    return {
        "M_sym": m_sym,
        "eigvals_Q": values_q,
        "U_Q": basis_q,
        "eigvals_sym": values_sym,
        "U_sym": basis_sym,
    }


def _energy_summary(matrix: torch.Tensor, eigenvalues: torch.Tensor) -> dict:
    cumulative = eigenvalues.clamp_min(0).cumsum(-1)
    total = cumulative[..., -1]
    diagonal = matrix.diagonal(dim1=-2, dim2=-1)
    diagonal_mean = diagonal.mean(-1)
    result = {
        f"rank_{fraction:.0%}": ((cumulative < total.unsqueeze(-1) * fraction).sum(-1) + (total > 0))
        for fraction in _ENERGY_FRACTIONS
    }
    result["max_mean_diagonal"] = torch.where(diagonal_mean > 0, diagonal.max(-1).values / diagonal_mean, 0.0)
    return result


def _merge_tensor_parallel(shards: list[dict], num_kv_heads: int) -> tuple[torch.Tensor, torch.Tensor | None]:
    first = shards[0]
    local_heads, width, _ = first["S_Q"].shape
    if any(
        shard["S_Q"].shape != first["S_Q"].shape or shard["token_count"] != first["token_count"] for shard in shards
    ):
        raise ValueError("KV telemetry tensor-parallel shards disagree on shape or token count")
    if local_heads * len(shards) <= num_kv_heads:
        s_q = torch.cat([shard["S_Q"] for shard in shards])
        s_k = torch.cat([shard["S_K"] for shard in shards]) if first["S_K"] is not None else None
    elif local_heads == 1 and len(shards) % num_kv_heads == 0:
        # Q shards are distinct. Each replicated KV head contributes keys only once.
        replicas = len(shards) // num_kv_heads
        s_q = torch.stack([shard["S_Q"][0] for shard in shards]).reshape(num_kv_heads, replicas, width, width).sum(1)
        s_k = torch.cat([shard["S_K"] for shard in shards[::replicas]]) if first["S_K"] is not None else None
    else:
        raise ValueError("KV telemetry could not resolve the tensor-parallel KV head layout")
    return s_q, s_k


def _build_artifact(snapshots: list[tuple[int, dict]], model: str, git_commit: str, num_kv_heads: int) -> dict:
    tp_ranks = sorted({rank for rank, _ in snapshots})
    layers_by_name: dict[str, list[tuple[int, dict]]] = {}
    for rank, layers in snapshots:
        for name, layer in layers.items():
            layers_by_name.setdefault(name, []).append((rank, layer))
    if not layers_by_name:
        raise ValueError("KV telemetry observed no unquantized full-attention tokens")

    metadata = {
        "format_version": 1,
        "model": model,
        "git_commit": git_commit,
        "full_attention_layer_indices": [],
        "layer_indices": {},
        "n_kv_heads": {},
        "head_dim": {},
        "token_counts": {},
        "attention_scale": {},
        "representation": {},
        "key_source": {},
        "matrix_storage": "dense",
    }
    layers: dict[str, dict] = {}
    for name, ranked_shards in sorted(layers_by_name.items()):
        ranked_shards.sort(key=lambda shard: shard[0])
        if [rank for rank, _ in ranked_shards] != tp_ranks:
            raise ValueError(f"KV telemetry has an incomplete set of tensor-parallel moments for {name}")
        shards = [layer for _, layer in ranked_shards]
        first = shards[0]
        heads = 1 if first["representation"] == "mla_content" else num_kv_heads
        s_q, s_k = _merge_tensor_parallel(shards, heads)
        count = first["token_count"]
        layers[name] = {"C_Q": _symmetric(s_q / count)}
        if s_k is not None:
            layers[name]["C_K"] = _symmetric(s_k / count)
        metadata["layer_indices"][name] = first["layer_index"]
        metadata["n_kv_heads"][name] = s_q.size(0)
        metadata["head_dim"][name] = first["head_dim"]
        metadata["token_counts"][name] = torch.tensor(count, dtype=torch.int64)
        metadata["attention_scale"][name] = first["scale"]
        metadata["representation"][name] = first["representation"]
        metadata["key_source"][name] = first["key_source"]
    metadata["full_attention_layer_indices"] = sorted(set(metadata["layer_indices"].values()))

    # Two FP32 moments and three FP64 derived matrices, plus two FP64 spectra.
    dense_bytes = sum(
        32 * layer["C_Q"].numel() + 16 * layer["C_Q"].size(0) * layer["C_Q"].size(1) for layer in layers.values()
    )
    packed = dense_bytes >= _ARTIFACT_SIZE_LIMIT
    if packed:
        metadata["matrix_storage"] = "packed_fp32_moments"
    for name, layer in layers.items():
        source = metadata["key_source"][name]
        if source != name:
            if metadata["token_counts"][name] != metadata["token_counts"][source]:
                raise ValueError(f"KV telemetry token counts differ for {name} and its shared key source {source}")
            layer["C_K"] = layers[source]["C_K"]
        spectral = _spectrum(layer["C_Q"], layer["C_K"])
        layer["summary"] = {
            "query": _energy_summary(layer["C_Q"], spectral["eigvals_Q"]),
            "logit": _energy_summary(spectral["M_sym"], spectral["eigvals_sym"]),
        }
        if packed:
            layer["eigvals_Q"] = spectral["eigvals_Q"]
            layer["eigvals_sym"] = spectral["eigvals_sym"]
        else:
            layer.update(spectral)
    artifact = {"metadata": metadata, "layers": layers}
    if packed:
        _pack_artifact(artifact)
    return artifact


def _pack_artifact(artifact: dict) -> None:
    artifact["metadata"]["matrix_storage"] = "packed_fp32_moments"
    for name, layer in artifact["layers"].items():
        width = layer["C_Q"].size(-1)
        rows, cols = torch.tril_indices(width, width)
        layer["C_Q"] = layer["C_Q"][..., rows, cols]
        if artifact["metadata"]["key_source"][name] == name:
            layer["C_K"] = layer["C_K"][..., rows, cols]
        else:
            del layer["C_K"]
        for field in ("M_sym", "U_Q", "U_sym"):
            layer.pop(field, None)


def _write_artifact(artifact: dict, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".pt", delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(artifact, temporary)
        if temporary.stat().st_size >= _ARTIFACT_SIZE_LIMIT and artifact["metadata"]["matrix_storage"] == "dense":
            _pack_artifact(artifact)
            torch.save(artifact, temporary)
        if temporary.stat().st_size >= _ARTIFACT_SIZE_LIMIT:
            raise ValueError("KV telemetry's packed FP32 moments exceed the 100 MB artifact limit")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def load_kv_importance(path: str | Path) -> dict:
    """Load a versioned telemetry artifact with all seven dense spectral fields."""
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    metadata, layers = artifact["metadata"], artifact["layers"]
    if metadata["format_version"] != 1:
        raise ValueError("Unsupported KV telemetry artifact version")
    if metadata["matrix_storage"] == "packed_fp32_moments":
        for name, layer in layers.items():
            width = metadata["head_dim"][name]
            rows, cols = torch.tril_indices(width, width)
            for field in ("C_Q", "C_K"):
                if field in layer:
                    packed = layer[field]
                    dense = packed.new_empty(packed.size(0), width, width)
                    dense[..., rows, cols] = packed
                    dense[..., cols, rows] = packed
                    layer[field] = dense
        for name, layer in layers.items():
            layer["C_K"] = layers[metadata["key_source"][name]]["C_K"]
            layer.update(_spectrum(layer["C_Q"], layer["C_K"]))
    elif metadata["matrix_storage"] != "dense":
        raise ValueError("Unsupported KV telemetry matrix storage")
    return artifact
