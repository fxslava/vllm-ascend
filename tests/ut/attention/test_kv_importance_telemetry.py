# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from vllm_ascend import envs
from vllm_ascend.attention import kv_importance_telemetry as telemetry


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_streaming_gqa_accumulates_fp32_by_kv_head(dtype, monkeypatch):
    monkeypatch.setattr(telemetry, "_FP32_TILE_ELEMENTS", 32)
    rng = torch.Generator().manual_seed(7)
    q = torch.randn(13, 6, 4, generator=rng).to(dtype)
    k = torch.randn(13, 2, 4, generator=rng).to(dtype)
    layer = telemetry.LayerMoments(3, 2, 4, 0.3, "layer.3", "post_rope")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        layer.update(q[:5], k[:5])
        layer.update(q[5:], k[5:])
    assert layer.token_count == len(q)
    assert layer.s_q.dtype == layer.s_k.dtype == torch.float32
    for head in range(2):
        group = q[:, head * 3 : (head + 1) * 3].reshape(-1, 4).float() * layer.scale
        torch.testing.assert_close(layer.s_q[head], group.T @ group)
        key = k[:, head].float()
        torch.testing.assert_close(layer.s_k[head], key.T @ key)


def test_mla_uses_absorbed_content_queries_and_current_latent_rows():
    rng = torch.Generator().manual_seed(8)
    q = torch.randn(7, 3, 2, generator=rng)
    w_uk = torch.randn(3, 2, 4, generator=rng)
    cache = torch.randn(4, 3, 1, 4, generator=rng, dtype=torch.bfloat16)
    slots = torch.tensor([10, 0, 3, 2, 6, 9, 7])
    latent_q = torch.einsum("thd,hdl->thl", q, w_uk)
    layer = telemetry.LayerMoments(1, 1, 4, 0.2, "layer.1", "mla_content")
    layer.update(q[:5], cache, key_slots=slots[:5], absorption=w_uk)
    layer.update(latent_q[5:], cache, key_slots=slots[5:])
    assert layer.token_count == 7
    queries = latent_q.reshape(-1, 4) * layer.scale
    keys = cache.reshape(-1, 4)[slots].float()
    torch.testing.assert_close(layer.s_q[0], queries.T @ queries)
    torch.testing.assert_close(layer.s_k[0], keys.T @ keys)


@pytest.mark.parametrize("packed", [False, True])
def test_artifact_round_trip_with_replicated_and_shared_kv(tmp_path, monkeypatch, packed):
    if packed:
        monkeypatch.setattr(telemetry, "_ARTIFACT_SIZE_LIMIT", 15_000)
    rng = torch.Generator().manual_seed(10)
    num_tokens, width = 8, 24
    key = torch.randn(num_tokens, 1, width, generator=rng, dtype=torch.float16)
    shards = []
    for rank in range(2):
        moments = telemetry.LayerMoments(3, 1, width, 0.5, "layer.3", "post_rope")
        shared = telemetry.LayerMoments(7, 1, width, 0.5, "layer.3", "post_rope")
        q = torch.randn(num_tokens, 3, width, generator=rng, dtype=torch.float16)
        moments.update(q, key)
        shared.update(q * 0.25, None)
        shards.append((rank, {"layer.3": moments.snapshot(), "layer.7": shared.snapshot()}))

    artifact = telemetry._build_artifact(shards, "tiny-model", "abc", 1)
    output = tmp_path / "kv_importance.pt"
    telemetry._write_artifact(artifact, output)
    assert output.stat().st_size < telemetry._ARTIFACT_SIZE_LIMIT
    raw = torch.load(output, weights_only=True)
    assert raw["metadata"]["matrix_storage"] == ("packed_fp32_moments" if packed else "dense")
    restored = telemetry.load_kv_importance(output)
    assert restored["metadata"]["full_attention_layer_indices"] == [3, 7]
    assert restored["metadata"]["token_counts"]["layer.3"].dtype == torch.int64
    assert int(restored["metadata"]["token_counts"]["layer.3"]) == num_tokens
    key_flat = key.reshape(num_tokens, width).float()
    expected_k = key_flat.T @ key_flat / num_tokens
    expected_q = sum(layers["layer.3"]["S_Q"] for _, layers in shards) / num_tokens
    for name in ("layer.3", "layer.7"):
        layer = restored["layers"][name]
        torch.testing.assert_close(layer["C_K"][0], expected_k)
        torch.testing.assert_close(layer["C_Q"], expected_q * (1 if name == "layer.3" else 0.25**2))
        for matrix, eigenvalues, basis in (
            (layer["C_Q"], layer["eigvals_Q"], layer["U_Q"]),
            (layer["M_sym"], layer["eigvals_sym"], layer["U_sym"]),
        ):
            assert torch.all(eigenvalues[..., :-1] >= eigenvalues[..., 1:])
            assert torch.linalg.matrix_norm(basis.mT @ basis - torch.eye(width, dtype=torch.float64)).max() < 1e-5
            torch.testing.assert_close(basis @ torch.diag_embed(eigenvalues) @ basis.mT, matrix.double())
        expected_energy = (layer["C_Q"].double() @ layer["C_K"].double()).diagonal(dim1=-2, dim2=-1).sum(-1)
        torch.testing.assert_close(layer["eigvals_sym"].sum(-1), expected_energy)


def test_oversize_export_preserves_previous_artifact(tmp_path, monkeypatch):
    layer = telemetry.LayerMoments(0, 1, 2, 1, "layer.0", "post_rope")
    layer.update(torch.ones(2, 1, 2), torch.ones(2, 1, 2))
    artifact = telemetry._build_artifact([(0, {"layer.0": layer.snapshot()})], "tiny-model", "abc", 1)
    output = tmp_path / "kv_importance.pt"
    output.write_bytes(b"previous artifact")
    monkeypatch.setattr(telemetry, "_ARTIFACT_SIZE_LIMIT", 1)
    with pytest.raises(ValueError, match="100 MB"):
        telemetry._write_artifact(artifact, output)
    assert output.read_bytes() == b"previous artifact"
    assert list(tmp_path.iterdir()) == [output]


def test_telemetry_output_is_opt_in(monkeypatch):
    monkeypatch.delenv("VLLM_ASCEND_KV_TELEMETRY_OUT", raising=False)
    monkeypatch.delenv("KV_TELEMETRY_OUT", raising=False)
    assert envs.VLLM_ASCEND_KV_TELEMETRY_OUT is None
    monkeypatch.setenv("KV_TELEMETRY_OUT", "/tmp/test_kv_importance.pt")
    assert envs.VLLM_ASCEND_KV_TELEMETRY_OUT == "/tmp/test_kv_importance.pt"
    monkeypatch.setenv("VLLM_ASCEND_KV_TELEMETRY_OUT", "/tmp/canonical.pt")
    assert envs.VLLM_ASCEND_KV_TELEMETRY_OUT == "/tmp/canonical.pt"
