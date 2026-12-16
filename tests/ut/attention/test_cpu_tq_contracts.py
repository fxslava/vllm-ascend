# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the release-34 port, independent of engine fixtures."""

from types import SimpleNamespace

import pytest
import torch

from tests.cpu_tq.policy import (
    GQACodec,
    Retention,
    TurboQuantEmulator,
    bind_plan,
    resolve_plan,
    runtime_plan,
)
from tests.cpu_tq.policy import (
    turboquant_config as config,
)
from tests.cpu_tq.policy import (
    turboquant_layout as layout,
)


@pytest.fixture
def launch(monkeypatch):
    for name in (
        "ENABLE_TURBOQUANT",
        "TURBOQUANT_QUANT_MODE",
        "VLLM_ASCEND_TURBOQUANT_QUANT_MODE",
        "TURBOQUANT_KERNEL_STAGES",
        "TURBOQUANT_OPS_NAMESPACE",
        "VLLM_ASCEND_TURBOQUANT_VALIDATE_SLOTS",
        "TURBOQUANT_FIA_VERSION",
    ):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def engine(dtype="auto", **options):
    return SimpleNamespace(
        additional_config=options,
        cache_config=SimpleNamespace(cache_dtype=dtype),
        model_config=SimpleNamespace(max_model_len=96),
        parallel_config=SimpleNamespace(),
    )


@pytest.mark.parametrize(
    "dtype,latent", [("auto", False), ("turboquant_4bit_nc", True), ("int4_per_token_head", False)]
)
def test_cache_predicates(launch, dtype, latent):
    launch.setenv("ENABLE_TURBOQUANT", "01")
    request = engine(dtype)
    plan = resolve_plan(request)
    assert plan.latent_cache is latent
    assert not plan.gqa.enabled and not plan.align_blocks
    launch.setenv("ENABLE_TURBOQUANT", "1")
    if dtype == "auto":
        assert bind_plan(request).align_blocks
    else:
        with pytest.raises(ValueError, match="cache-dtype auto"):
            bind_plan(request)


def test_launch_snapshot(launch):
    launch.setenv("TURBOQUANT_QUANT_MODE", " int4 ")
    launch.setenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE", "1")
    launch.setenv("TURBOQUANT_KERNEL_STAGES", "scatter, decode,scatter")
    launch.setenv("VLLM_ASCEND_TURBOQUANT_VALIDATE_SLOTS", "1")
    launch.setenv("TURBOQUANT_FIA_VERSION", " V2 ")
    request = engine()
    plan = bind_plan(request)
    assert plan.gqa.codec is GQACodec.LM4 and plan.ops.decode_unpack == 3
    assert plan.ops.kernel_stages == {"scatter", "decode"}
    assert plan.validate_slots and plan.fia_version == "v2"
    assert not plan.native_e8(lambda _: pytest.fail("unexpected native probe"))
    launch.setenv("TURBOQUANT_QUANT_MODE", "uniform")
    assert resolve_plan(request) is plan
    with pytest.raises(ValueError, match="conflicts"):
        bind_plan(engine())
    launch.delenv("VLLM_ASCEND_TURBOQUANT_QUANT_MODE")
    assert bind_plan(engine()).gqa.codec is GQACodec.UNIFORM
    launch.setenv("TURBOQUANT_KERNEL_STAGES", "decdoe")
    with pytest.raises(ValueError, match="unknown stage"):
        bind_plan(engine())


@pytest.mark.parametrize(
    "options,retention,window",
    [
        ({}, Retention.FULL, 0),
        ({"turboquant_hybrid": True}, Retention.PRECISION, 96),
        ({"turboquant_legacy_sink_tail": True}, Retention.SINK_TAIL, 0),
        ({"swa_sink_prefill": {"enabled": True, "swa_window": 17}}, Retention.PRECISION, 17),
        ({"swa_sink_prefill": {"enabled": True, "mode": "visibility"}}, Retention.VISIBILITY, 0),
    ],
)
def test_retention_and_spec(launch, options, retention, window):
    launch.setenv("ENABLE_TURBOQUANT", "1")
    plan = bind_plan(engine(**options))
    gqa = plan.gqa
    assert (gqa.retention, gqa.precision_window) == (retention, window)
    assert gqa.requires_exact_block_size == (retention in (Retention.PRECISION, Retention.SINK_TAIL))
    assert (gqa.visibility_sink, gqa.visibility_window) == ((128, 256) if retention == Retention.VISIBILITY else (0, 0))
    assert plan.for_spec(SimpleNamespace(block_size=64)).block_size == 64
    with pytest.raises(ValueError, match="disagrees"):
        plan.for_spec(SimpleNamespace(uses_swa_sink=not gqa.uses_exact_cache))


def test_e8_precision_and_spec(launch):
    launch.setenv("ENABLE_TURBOQUANT", "1")
    launch.setenv("TURBOQUANT_QUANT_MODE", "E8")
    plan = bind_plan(engine(turboquant_hybrid=True))
    assert plan.ops.uses_e8 and plan.gqa.uses_exact_cache and not plan.gqa.requires_exact_block_size
    for spec in ({"uses_e8": False}, {"quant_mode": 1}, {"precision_window": 95}):
        with pytest.raises(ValueError, match="disagrees"):
            plan.for_spec(SimpleNamespace(**spec))


@pytest.mark.parametrize(
    "options,error",
    [
        ({"turboquant_hybrid": True, "turboquant_legacy_sink_tail": True}, "cannot accompany"),
        ({"turboquant_hybrid": True, "swa_sink_prefill": {"enabled": True}}, "cannot be combined"),
        ({"swa_sink_prefill": {"swa_window": 0}}, "swa_window"),
        ({"swa_sink_prefill": {"sink_tokens": True}}, "sink_tokens"),
    ],
)
def test_invalid_retention(launch, options, error):
    with pytest.raises(ValueError, match=error):
        bind_plan(engine(**options))


def test_signed_nibble_order():
    codes = torch.arange(-8, 8, dtype=torch.int8)
    expected = torch.tensor([0x98, 0xBA, 0xDC, 0xFE, 0x10, 0x32, 0x54, 0x76], dtype=torch.uint8)
    assert torch.equal(TurboQuantEmulator.pack(codes).view(torch.uint8), expected)
    assert torch.equal(TurboQuantEmulator.unpack(expected), codes)
    with pytest.raises(ValueError, match="odd"):
        TurboQuantEmulator.pack(codes[:-1])


@pytest.mark.parametrize("mode,expected,scale", [(0, [-4, 4], 1 / 64), (1, [-4, 3], 1 / 16)])
def test_codebook_vectors(mode, expected, scale):
    codec = TurboQuantEmulator(256, torch.device("cpu"), quant_mode=mode)
    # Four LM4 thresholds below -1 and eleven below +1 give signed bins -4 and 3.
    rows = torch.tensor([[-1.0, 1.0]]).repeat(1, 128)
    for fold in ("key", "value"):
        codes, scales = codec.quantize(rows, fold)
        assert codes.tolist() == [expected * 128]
        torch.testing.assert_close(scales, torch.tensor([scale]))
    zero = torch.zeros_like(rows)
    torch.testing.assert_close(codec.decode(*codec.encode(zero)), zero, atol=1e-9, rtol=0)


@pytest.mark.parametrize("e8", [False, True])
def test_padded_budget(e8):
    # Two pages, 128 tokens/page, two KV heads. E8 has 32 uint16 labels per row.
    row_bytes = 32 * 2 if e8 else 256 // 2
    needed = 2 * 128 * 2 * 2 * (row_bytes + 4)
    raw = torch.full((needed + 64,), 7, dtype=torch.int8)
    planes = layout.turboquant_carve_planes(raw, 2, 128, 2, 256, uses_e8=e8)
    views = layout.turboquant_plane_views(planes, 128, 2, 256, uses_e8=e8)
    assert sum(t.nbytes for t in views) == needed
    if e8:
        assert len(views) == 2 and views[0].shape == (2, 2, 2, 4352)
        assert views[0].dtype == torch.uint8
    else:
        assert layout.turboquant_page_size_bytes(128, 2, 256) * 2 == needed
        assert views[0].shape == (2, 128, 2, 128)
        assert views[2].shape == (2, 2, 2, 128) and views[2].dtype == torch.float32
    for view in views:
        view.zero_()
    assert not raw[:needed].any() and (raw[needed:] == 7).all()
    with pytest.raises(ValueError, match="needs"):
        layout.turboquant_carve_planes(raw[: needed - 1], 2, 128, 2, 256, uses_e8=e8)
    with pytest.raises(ValueError, match="aligned"):
        layout.turboquant_carve_planes(raw[1:], 2, 128, 2, 256, uses_e8=e8)


def test_scale_page_isolation():
    scales = torch.ones(2, 3, 4, 128)
    for slot_major in (False, True):
        scales.fill_(1)
        for view in layout.turboquant_scale_block_views(scales, slot_major=slot_major):
            view[1].zero_()
        physical = scales.view(1, 3, -1) if slot_major else scales.view(2, 3, -1)
        assert physical[:, 0].all() and physical[:, 2].all() and not physical[:, 1].any()
    with pytest.raises(ValueError, match="aligned"):
        layout.turboquant_scale_block_views(torch.ones(2, 3, 2, 128), slot_major=True)


def test_decode_capacity():
    # Width one requires 16 splits, width nine only one. Provision for both.
    assert config.turboquant_decode_plan(0, 2, 32).grid == 0
    assert config.turboquant_decode_buffer_bounds(9, 8, 2, 256, 32) == (
        16 * 16 + 32 * 8,
        8 * 16 * (256 + 16),
        9 * 8 * 256,
    )
    with pytest.raises(ValueError, match="exceeding"):
        config.turboquant_decode_plan(1, 1, 65)


@pytest.mark.parametrize("block,heads,dim", [(32, 2, 256), (64, 0, 256), (64, 2, 128)])
def test_invalid_e8_geometry(block, heads, dim):
    with pytest.raises(ValueError, match="E8 requires"):
        layout.e8_cache_shape(1, block, heads, dim)


def test_inconsistent_plane_counts():
    raw = torch.empty(2 * 128 * 2 * 2 * (128 + 4), dtype=torch.int8)
    key, value, scales = layout.turboquant_carve_planes(raw, 2, 128, 2, 256)
    with pytest.raises(ValueError, match="differ in size"):
        layout.turboquant_plane_views((key, value[:-1], scales), 128, 2, 256)
    with pytest.raises(ValueError, match="scale plane covers"):
        layout.turboquant_plane_views((key, value, scales[: scales.numel() // 2]), 128, 2, 256)


def test_visibility_defaults_and_runner_guards(launch):
    request = engine(swa_sink_prefill={"enabled": True})
    dense = resolve_plan(request)
    assert (dense.gqa.retention, dense.gqa.visibility_window) == (Retention.VISIBILITY, 256)
    launch.setenv("ENABLE_TURBOQUANT", "1")
    assert resolve_plan(request).gqa.retention is Retention.PRECISION
    request.use_v2_model_runner = True
    # Release 34 uses V2 exclusively. A legacy flag must not change retention.
    assert resolve_plan(request).gqa.retention is Retention.PRECISION
    request.use_v2_model_runner = False
    request.parallel_config.decode_context_parallel_size = 2
    with pytest.raises(ValueError, match="unsharded"):
        resolve_plan(request)
    request.parallel_config.decode_context_parallel_size = 1
    request.speculative_config = object()
    with pytest.raises(ValueError, match="speculative"):
        resolve_plan(request)


def test_bound_precision_dispatch(launch):
    launch.setenv("ENABLE_TURBOQUANT", "1")
    request = engine(turboquant_hybrid=True)
    plan = bind_plan(request)
    request.additional_config.clear()
    request.model_config.max_model_len = 8
    launch.setenv("ENABLE_TURBOQUANT", "0")
    assert runtime_plan(request) is plan
    assert runtime_plan(request, plan) is plan
    assert config.turboquant_hybrid_enabled(request)
    assert config.turboquant_precision_window(request) == 96
    plan.validate_dispatch(precision=True, sink_tail=False)
    for precision, sink_tail in ((False, False), (False, True), (True, True)):
        with pytest.raises(ValueError, match="retention policy"):
            plan.validate_dispatch(precision=precision, sink_tail=sink_tail)
    with pytest.raises(ValueError, match="bound engine"):
        runtime_plan(request, resolve_plan(engine()))
    with pytest.raises(ValueError, match="exact retention"):
        plan.for_spec(SimpleNamespace(uses_swa_sink=False, precision_window=1))
    with pytest.raises(ValueError, match="exact retention"):
        plan.for_spec(SimpleNamespace(precision_window=-1))
