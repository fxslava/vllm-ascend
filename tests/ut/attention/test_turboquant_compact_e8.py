"""Regression coverage for compact E8 allocation on the V2 runner."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.v1.core import kv_cache_planning
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from tests.helpers.turboquant_attention import _attention, make_turboquant_backend, make_turboquant_cache
from tests.ut.attention.test_turboquant_hybrid_config import _engine_config
from vllm_ascend.attention.turboquant.precision import PrecisionPlanner
from vllm_ascend.attention.turboquant_v1 import AscendTurboQuantBackend, E8AttentionImpl
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.core.kv_cache_interface import get_e8_mamba_pool, register_ascend_kv_cache_specs, turboquant_cache_spec
from vllm_ascend.platform import _round_block_size_for_turboquant_decode
from vllm_ascend.quantization.methods.kv_cache.turboquant import e8, reference_cache
from vllm_ascend.quantization.methods.kv_cache.turboquant.capacity import CacheCapacityPlan
from vllm_ascend.quantization.methods.kv_cache.turboquant.plan import validate_gqa
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.worker.v2 import attn_utils

CPU = torch.device("cpu")


@pytest.fixture(scope="module", autouse=True)
def register_specs():
    register_all_kvcache_specs(None)
    register_ascend_kv_cache_specs()


@pytest.mark.parametrize("initial,expected", [(64, 64), (128, 128), (896, 1024), (1024, 1024), (1664, 1024)])
def test_e8_scheduler_geometry(monkeypatch, initial, expected):
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TURBOQUANT", "1")
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "E8")
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_FALLBACK_STAGES", "all")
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
    _round_block_size_for_turboquant_decode(config)
    assert config.cache_config.block_size == config.cache_config.mamba_block_size == expected
    assert config.cache_config.mamba_page_size_padded == max(initial, expected) * 4096
    validate_gqa(config)


@pytest.mark.parametrize("block,window,requests", [(64, 1, 2), (1024, 73, 3), (1024, 1031, 1)])
@pytest.mark.parametrize("tokens", [0, 257])
def test_e8_compact_hybrid_allocation_and_recycling(monkeypatch, block, window, requests, tokens):
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_TURBOQUANT", "1")
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "E8")
    budget = 20 * 2**20 if tokens else 0
    page = 4 * 2**20
    dense = FullAttentionSpec(block_size=block, num_kv_heads=4, head_size=256, dtype=torch.bfloat16)
    attn = turboquant_cache_spec(
        dense, page_size_padded=page, codec=QuantType.TURBOQUANT_E8, uses_swa_sink=True, precision_window=window
    )
    state = MambaSpec(
        block_size=block, shapes=((4,), (5,)), dtypes=(torch.bfloat16, torch.float32), page_size_padded=page
    )
    specs = {"a": attn, "b": attn, **{f"m{i}": state for i in range(6)}}
    groups = kv_cache_planning._get_kv_cache_groups_uniform_page_size(specs)
    config = SimpleNamespace(
        additional_config={
            "turboquant_deferred_prefill_tokens": tokens,
            "swa_sink_prefill": {"enabled": True, "swa_window": window},
        },
        parallel_config=SimpleNamespace(),
        num_blocks=4,
        kv_cache_groups=groups,
        kv_transfer_config=None,
        model_config=SimpleNamespace(),
        scheduler_config=SimpleNamespace(max_num_seqs=requests),
        cache_config=SimpleNamespace(cache_dtype="auto", get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBNHC),
    )
    pool = get_e8_mamba_pool(config, groups)
    assert pool is not None
    capacity = CacheCapacityPlan.from_groups(groups, requests, pool, deferred_prefill_tokens=tokens)
    available = 4 * 2 * (block * 544 + 32) + 2 * requests * window * 4096 + budget
    assert capacity.scheduler_budget(available) == 4 * 2 * page
    assert capacity.scheduler_budget(available - 1) // (2 * page) == 3
    backend = AscendTurboQuantBackend
    layers = {name: SimpleNamespace(get_attn_backend=lambda: backend) for name in specs}
    with (
        patch.object(attn_utils, "get_current_vllm_config", return_value=config),
        patch.object(attn_utils, "get_layers_from_vllm_config", return_value=layers),
        patch.object(attn_utils.logger, "info") as info,
    ):
        if tokens:
            npu = SimpleNamespace(
                mem_get_info=lambda _: (available - 101, available),
                memory_reserved=lambda _: 120,
                memory_allocated=lambda _: 20,
            )
            with patch.object(torch, "npu", npu, create=True), pytest.raises(ValueError, match="Insufficient device"):
                attn_utils.allocate_kv_cache_main(config, SimpleNamespace(type="npu"), KVCacheLayout.LBNHC, [])
        views = attn_utils.allocate_kv_cache_main(config, CPU, KVCacheLayout.LBNHC, [block] * len(groups))
    logs = [call.args[0] % call.args[1:] for call in info.call_args_list if "BF16 prefill pool" in call.args[0]]
    storage = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for layer in views.values() for t in layer}
    assert len(storage) == 3 and sum(storage.values()) == available - budget
    staging = config.turboquant_runtime.deferred
    if budget:
        assert staging.storage.nbytes + staging.mapping.nbytes == 384 * (2 * 4096 + 8)
        assert staging.geometry.reserved_bytes == budget
        assert len(logs) == 1 and "requested=257 tokens, aligned=384 tokens, pages=3" in logs[0]
        assert f"allocated={staging.geometry.nbytes / 2**30:.6f} GiB" in logs[0]
        assert staging.storage.data_ptr() not in storage and staging.mapping.data_ptr() not in storage
    else:
        assert staging is None and not logs
    key, value, exact_k, exact_v = views["a"]
    assert key.shape == value.shape == (4, block // 64, 4, 4352)
    assert exact_k.shape == exact_v.shape == (requests, window, 4, 256)
    states = [views[g.layer_names[0]] for g in groups[1:]]
    first, second, third = states
    first[1][1].fill_(7)
    second[0][2].fill_(9)
    third[1][1].fill_(11)
    assert first[1][1].eq(11).all() and second[0][2].eq(9).all()
    assert all(x.eq(0).all() for x in views[groups[1].layer_names[1]])
    key[2, -1].fill_(5)
    assert second[0][2].eq(9).all() and value.eq(0).all() and exact_k.eq(0).all()
    config.kv_transfer_config = object()
    assert get_e8_mamba_pool(config, groups) is None


def test_large_e8_prefill_bounds_encoder_workspace():
    window, block, count = 73, 1024, 1102
    pages = torch.tensor([[2, 0]], dtype=torch.int32)
    common = SimpleNamespace(
        num_actual_tokens=count,
        causal=True,
        turboquant_block_table_cpu=pages,
        turboquant_bf16_slots_cpu=torch.tensor([0]),
        turboquant_num_blocks=3,
    )
    planner = PrecisionPlanner(window, 1, 65536, CPU, block_size=block)
    lengths = torch.tensor([count])
    fields = planner.build(common, pages, lengths, lengths, 1, True, True)
    backend = object.__new__(E8AttentionImpl)
    backend.kv_sharing_target_layer_name = None
    backend.emulator = Mock()
    backend.adapter = Mock()
    backend._prefill_rows = Mock()
    rings = tuple(torch.empty(1, window, 1, 256, dtype=torch.bfloat16) for _ in range(2))
    q, k, v = (torch.randn(count, h, 256).bfloat16() for h in (2, 1, 1))
    metadata = SimpleNamespace(**vars(common), **fields)
    with patch("vllm_ascend.attention.utils.notify_kv_cache_written"):
        E8AttentionImpl._forward_precision(
            backend, q, k, v, (None, None, *rings), metadata, torch.empty_like(q), fields["precision_requests"]
        )
    backend._prefill_rows.assert_called_once()
    writes = [call.args for call in backend.adapter.write_e8_slots.call_args_list]
    assert [len(call[0]) for call in writes] == [256, 256, 256, 256, 5]
    assert all(call[4].data_ptr() % 32 == 0 for call in writes)
    assert torch.cat([call[4] for call in writes]).tolist() == [*range(2048, 3072), *range(5)]
    for i, original in enumerate((k, v)):
        assert torch.equal(torch.cat([call[i] for call in writes]), original[:-window])
        assert torch.equal(rings[i][0, torch.arange(count - window, count) % window], original[-window:])


@pytest.mark.parametrize("window", [1, 63, 64, 65, 257, 1023, 1024, 1025])
def test_e8_chunk_evictions_and_packet_ids_after_page_reuse(window):
    planner = PrecisionPlanner(window, 1, 4096, CPU, block_size=1024)
    pages = torch.tensor([[5, 1, 4]], dtype=torch.int32)
    common = SimpleNamespace(
        num_actual_tokens=130,
        turboquant_block_table_cpu=pages,
        turboquant_bf16_slots_cpu=torch.tensor([0]),
        turboquant_num_blocks=6,
    )

    def build(start):
        length = torch.tensor([start + common.num_actual_tokens])
        queries = torch.tensor([common.num_actual_tokens])
        return planner.build(common, pages, length, queries, 2, True, True)["precision_requests"][0]

    for physical in ([5, 1, 4], [4, 2, 5]):
        pages[0] = torch.tensor(physical)
        chunk = build(window + 959)
        assert chunk.destinations.tolist() == [physical[i // 1024] * 1024 + i % 1024 for i in range(959, 1089)]
        next_chunk = build(window + 1089)
        assert next_chunk.history_length == 1089
        ids = next_chunk.e8_request.packet_ids
        assert ids.tolist() == [[(physical[t // 16] * 16 + t % 16) * 2 + h for h in range(2)] for t in range(18)]
    pages[0, 1] = pages[0, 0]
    with pytest.raises(ValueError, match="aliased"):
        build(window + 959)


@pytest.mark.parametrize("block,pad,required_mib,capacity", [(128, 896, 29008, 26368), (1024, 1024, 4480, 65536)])
def test_qwen_e8_hybrid_planner_bytes(block, pad, required_mib, capacity):
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=65536, supports_kv_cache_grouping=False, hf_config=SimpleNamespace(model_type="qwen3_5")
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        cache_config=SimpleNamespace(
            mamba_cache_mode="align",
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=None,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBNHC,
        ),
        attention_config=SimpleNamespace(hisparse_config=None),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, prefill_context_parallel_size=1),
    )
    dense = FullAttentionSpec(block_size=block, num_kv_heads=4, head_size=256, dtype=torch.bfloat16)
    attn = turboquant_cache_spec(
        dense, page_size_padded=pad * 4096, codec=QuantType.TURBOQUANT_E8, uses_swa_sink=True, precision_window=128
    )
    state = MambaSpec(
        block_size=block,
        shapes=((3, 10240), (48, 128, 128)),
        dtypes=(torch.bfloat16, torch.float32),
        page_size_padded=pad * 4096,
        mamba_cache_mode="align",
    )
    specs = {**{"a" + str(i): attn for i in range(16)}, **{"m" + str(i): state for i in range(48)}}
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(config, specs, resolve_dcp_interleave=False)
    assert kv_cache_planning._max_memory_usage_bytes_from_groups(builder, config, groups) == required_mib * 2**20
    assert (
        kv_cache_planning._estimate_max_model_len_from_groups(builder, config, groups, int(11.61 * 2**30)) == capacity
    )
    assert attn.physical_page_size_bytes * (65536 // block) == 35_651_584
    assert attn.swa_sink_reserve_bytes(8) == 4_194_304


def test_e8_prefill_crosses_scheduler_page_and_reuses_ring(monkeypatch):
    monkeypatch.delenv("VLLM_ASCEND_ENABLE_TURBOQUANT", raising=False)
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "E8")
    monkeypatch.setenv("VLLM_ASCEND_TURBOQUANT_FALLBACK_STAGES", "all")
    window, block, history, count = 67, 1024, 1023, 5
    pages = torch.tensor([[2, 0]], dtype=torch.int32)
    common = SimpleNamespace(
        num_actual_tokens=count,
        causal=True,
        turboquant_block_table_cpu=pages,
        turboquant_bf16_slots_cpu=torch.tensor([0]),
        turboquant_num_blocks=3,
    )
    rng = torch.Generator().manual_seed(327)
    backend = make_turboquant_backend(2, 1, 256, precision_window=window)
    codec = backend._bind_codec_constants(SimpleNamespace(), CPU)
    planner = PrecisionPlanner(window, 1, 2048, CPU, block_size=block)
    packed = make_turboquant_cache(backend, 3, 1, CPU, block_size=block)[:-2]
    prefix = []
    for plane in packed:
        labels = torch.randint(65536, (48, 64, 32), generator=rng).to(torch.uint16)
        plane.copy_(e8.pack_packets(labels, torch.full((48, 64), 0.25)).view_as(plane))
        packets = plane[pages[0].long()].flatten(0, 2)
        decoded = reference_cache.decode_e8_labels(*e8.unpack_packets(packets))
        prefix.append(codec.inverse_rotate(decoded.view(-1, 1, 256)[:history]).bfloat16())
    exact = tuple(torch.randn(window, 1, 256, generator=rng).bfloat16() for _ in range(2))
    rings = tuple(t.roll(history % window, dims=0).unsqueeze(0) for t in exact)
    q, k, v = (torch.randn(count, h, 256, generator=rng).bfloat16() for h in (2, 1, 1))
    expected_cache = tuple(t.clone() for t in packed)
    destinations = torch.tensor([3071, 0, 1, 2, 3])
    reference_cache.write_e8_slots(exact[0][:count], exact[1][:count], *expected_cache, destinations, codec)

    def dense(query, key, value, atten_mask, **kwargs):
        return _attention(query[0], key[0], value[0], atten_mask, backend.scale).unsqueeze(0)

    monkeypatch.setattr(backend, "_run_dense_attention", dense)
    monkeypatch.setattr("vllm_ascend.attention.utils.notify_kv_cache_written", lambda: None)
    for start in (history + window, 0):
        fields = planner.build(common, pages, torch.tensor([start + count]), torch.tensor([count]), 1, True, False)
        metadata = SimpleNamespace(**vars(common), **fields)
        output = backend._forward_precision(
            q, k, v, packed + rings, metadata, torch.empty_like(q), metadata.precision_requests
        )
        for i in range(count):
            keys, values = (
                (torch.cat((p, recent, new[: i + 1])) if start else new[: i + 1]).double().squeeze(1)
                for p, recent, new in zip(prefix, exact, (k, v))
            )
            expected = ((q[i].double() @ keys.T) * backend.scale).softmax(-1) @ values
            torch.testing.assert_close(output[i].float(), expected.float(), atol=0.01, rtol=0.02)
        assert metadata.precision_requests[0].destinations.tolist() == (destinations.tolist() if start else [])
        assert all(torch.equal(a, b) for a, b in zip(packed, expected_cache))
