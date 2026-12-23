"""Shape, allocation and refusal contracts for wide continuation FIA."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.helpers.turboquant_attention import make_turboquant_backend
from vllm_ascend.attention import turboquant_v1
from vllm_ascend.attention.turboquant_continuation import run_continuation
from vllm_ascend.quantization.methods.kv_cache.turboquant.plan import bind_plan, resolve_plan


@pytest.mark.parametrize("queries", [1, 127, 128, 129, 256, 512, 768, 1024, 2048, 4096, 16384])
@pytest.mark.parametrize("prefix", [127, 1025, 16384, None], ids=["partial", "unaligned", "aligned", "64k_total"])
@pytest.mark.parametrize("mode,span", [("bsnd128", 128), ("bsnd1024", 1024), ("tnd", None)])
def test_fia_shapes_and_mask_bytes(queries, prefix, mode, span):
    # Meta tensors cover long contexts without materializing GB of scores.
    prefix = 65536 - queries if prefix is None else prefix
    query = torch.empty(queries, 24, 256, dtype=torch.bfloat16, device="meta")
    key = query.new_empty(prefix + queries, 4, 256)
    value = torch.empty_like(key)
    template = query.new_empty(2048, 2048, dtype=torch.int8)
    calls = []

    def attend(**kwargs):
        begin = sum(calls)
        count = min(span or queries, queries - begin)
        end = begin + count
        right = prefix + end
        assert kwargs["actual_seq_lengths"] == [count]
        assert kwargs["actual_seq_lengths_kv"] == [right]
        q, k, v = (kwargs[name] for name in ("query", "key", "value"))
        mask = kwargs["atten_mask"]
        if mode == "tnd":
            assert kwargs["input_layout"] == "TND" and kwargs["sparse_mode"] == 3
            assert q is query and k is key and v is value
            assert mask is template and mask.nbytes == 4 * 1024**2
        else:
            assert kwargs["input_layout"] == "BSND" and kwargs["sparse_mode"] == 0
            assert q.shape == (1, count, 24, 256)
            assert k.shape == v.shape == (1, right, 4, 256)
            if count > 1:
                assert mask.shape == (1, 1, count, right) and mask.nbytes == count * right
            else:
                assert mask is None
        calls.append(count)
        return q

    run_continuation(attend, query, key, value, torch.empty_like(query), mode=mode, attn_mask=template)
    assert sum(calls) == queries
    assert len(calls) == (1 if span is None else -(-queries // span))


@pytest.mark.parametrize("mode", ["bsnd128", "bsnd1024", "tnd"])
def test_wide_continuation_numerics(mode):
    # With zero logits and V[j] = j, the visible mean at i must be (prefix+i)/2.
    # An unaligned tail exercises the single-row mask omission in both BSND paths.
    prefix, count = 131, 2049
    q = torch.zeros(count, 2, 1)
    k = torch.zeros(prefix + count, 1, 1)
    v = torch.arange(len(k), dtype=torch.float32).view_as(k)
    output = torch.full_like(q, torch.nan)
    template = torch.ones(2048, 2048, dtype=torch.int8).triu(1)

    def attend(query, key, value, atten_mask, input_layout, **kwargs):
        if input_layout == "TND":
            assert atten_mask is template
            mask = torch.ones(len(query), len(key), dtype=torch.bool).triu(len(key) - len(query) + 1)
        elif atten_mask is None:
            return value.mean(dim=1, keepdim=True).expand_as(query)
        else:
            mask = atten_mask[0, 0]
        weights = torch.zeros_like(mask, dtype=torch.float32).masked_fill_(mask, -torch.inf).softmax(-1)
        return (weights @ value.reshape(-1, 1)).reshape(-1, 1, 1).expand_as(query)

    run_continuation(attend, q, k, v, output, mode=mode, attn_mask=template)
    expected = torch.arange(prefix, prefix + count, dtype=torch.float32) / 2
    torch.testing.assert_close(output, expected[:, None, None].expand_as(output), atol=0.002, rtol=0)


@pytest.mark.parametrize(
    "causal,mask_size,reason",
    [(False, 0, "noncausal"), (True, 0, "missing"), (True, 8, "incompatible")],
)
def test_compatibility_fallback(monkeypatch, causal, mask_size, reason):
    backend = make_turboquant_backend(4, 1, 256)
    warning = Mock()
    monkeypatch.setattr(turboquant_v1.logger, "warning_once", warning)
    query = torch.zeros(1025, 4, 2)
    key = torch.zeros(1090, 1, 2)
    mask = torch.ones(mask_size, mask_size, dtype=torch.int8) if mask_size else None
    fia = Mock(side_effect=lambda **kw: kw["query"])
    monkeypatch.setattr(backend, "_run_dense_attention", fia)
    backend._prefill_rows(query, key, key, torch.empty_like(query), causal=causal, attn_mask=mask)
    assert warning.call_args.args[1] == "bsnd1024" and reason in warning.call_args.args[2]
    first, last = fia.call_args_list
    assert first.kwargs["actual_seq_lengths"] == [1024] and last.kwargs["actual_seq_lengths"] == [1]
    assert first.kwargs["actual_seq_lengths_kv"] == [1089 if causal else 1090]
    assert (first.kwargs["atten_mask"] is not None) == causal


def test_continuation_failure_is_not_replayed(monkeypatch):
    backend = make_turboquant_backend(4, 1, 256)
    backend._use_fia_v2 = False
    query = torch.zeros(129, 4, 2)
    key = torch.zeros(191, 1, 2)
    template = torch.ones(2048, 2048, dtype=torch.int8).triu(1)
    v1 = Mock(side_effect=RuntimeError("unexpected device failure"))
    v2 = Mock()
    monkeypatch.setattr(turboquant_v1.torch_npu, "npu_fused_infer_attention_score", v1, raising=False)
    monkeypatch.setattr(turboquant_v1.torch_npu, "npu_fused_infer_attention_score_v2", v2, raising=False)
    with pytest.raises(RuntimeError, match="unexpected device failure"):
        backend._prefill_rows(query, key, key, torch.empty_like(query), attn_mask=template)
    v1.assert_called_once()
    assert v1.call_args.kwargs["input_layout"] == "TND"
    v2.assert_not_called()
    assert backend._use_fia_v2 is False


def test_engine_continuation_selection(monkeypatch):
    monkeypatch.setenv("ENABLE_TURBOQUANT", "1")
    config = SimpleNamespace(additional_config={}, cache_config=SimpleNamespace(cache_dtype="auto"))
    assert resolve_plan(config).continuation_mode == "tnd"
    config.additional_config["turboquant_continuation"] = "typo"
    with pytest.raises(ValueError, match="turboquant_continuation"):
        resolve_plan(config)
    config.additional_config["turboquant_continuation"] = "bsnd128"
    plan = bind_plan(config)
    config.additional_config["turboquant_continuation"] = "tnd"
    assert resolve_plan(config).continuation_mode == plan.continuation_mode == "bsnd128"
