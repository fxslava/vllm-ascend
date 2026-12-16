# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device-free checks for TurboQuant decode capture safety.

Cover stable pointers, padded extents, host staging, kernel eligibility, and
launches without host reads or allocations. Hardware capture/replay is tested
in tests/e2e/pull_request/one_card/aclgraph/test_turboquant_aclgraph.py.
"""

from __future__ import annotations

import ast
import types
from typing import Any

import pytest
import torch
from torch.overrides import TorchFunctionMode

from tests.helpers.turboquant import (
    OpRecorder,
    make_adapter,
    make_cache,
    make_decode_buffers,
    make_metadata_builder,
    register_ops,
)
from vllm_ascend.attention.turboquant_codec import TurboQuantEmulator
from vllm_ascend.attention.turboquant_config import (
    TURBOQUANT_DECODE_SPLITS,
    TURBOQUANT_DECODE_UNPACK,
    TURBOQUANT_FUSED_CONTEXT_LIMIT,
    TURBOQUANT_OP_AIC_CAPACITY,
    TURBOQUANT_STAGE_UNROTATED,
    TURBOQUANT_STAGING_SLOTS,
    TurboQuantKernelStage,
    TurboQuantOpsConfig,
    TurboQuantValueLayout,
    turboquant_decode_plan,
    turboquant_decode_tiling_words,
    turboquant_tiling_upper_bound_words,
)
from vllm_ascend.attention.turboquant_ops import TurboQuantOpsAdapter
from vllm_ascend.attention.turboquant_v1 import AscendTurboQuantBackendImpl

NAMESPACE = "turboquant_ops"
CPU = torch.device("cpu")

HEAD_SIZE = 256
NUM_KV_HEADS = 2
NUM_HEADS = 8
BLOCK_SIZE = 128
NUM_BLOCKS = 4
BATCH = 2
MAX_BLOCKS = 2


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# The torch-function recorder
# ---------------------------------------------------------------------------

# Every torch function the clean decode launch path may call. All of them are
# views, metadata reads or pure Python-visible shape arithmetic: none allocates
# device memory and none reads device memory on the host.
_ALLOWED = frozenset(
    {
        "__get__",  # Tensor.device / .dtype / .shape property access
        "__getitem__",
        "__len__",
        "contiguous",  # a no-op on an already-contiguous tensor
        "data_ptr",  # an address comparison, not a read of device memory
        "detach",
        "dim",
        "is_contiguous",
        "narrow",
        "numel",
        "reshape",
        "size",
        "stride",
        "unsqueeze",
        "view",
    }
)

# Host synchronisations: a device-to-host read. Illegal on a capturing stream
# (107030) and, where it feeds a Python branch, baked into the capture.
_SYNC = frozenset({"cpu", "item", "tolist", "numpy", "__bool__", "__float__", "__int__", "__index__"})


class _LaunchWatcher(TorchFunctionMode):
    """Record every torch function the wrapped region calls."""

    def __init__(self) -> None:
        super().__init__()
        self.names: list[str] = []

    def __torch_function__(self, func, types_, args=(), kwargs=None):  # noqa: ANN001
        kwargs = kwargs or {}
        name = getattr(func, "__name__", repr(func))
        self.names.append(name)
        if name == "to":
            # `.to()` is only a sync when it crosses to the host; `.to(dtype)`
            # on a device tensor is an ordinary (allocating) device op, which
            # the allowlist already refuses.
            target = kwargs.get("device", args[1] if len(args) > 1 else None)
            if isinstance(target, (str, torch.device)) and torch.device(target).type == "cpu":
                self.names.append("to(cpu)")
        return func(*args, **kwargs)

    @property
    def syncs(self) -> list[str]:
        return [n for n in self.names if n in _SYNC or n == "to(cpu)"]

    @property
    def disallowed(self) -> list[str]:
        return sorted({n for n in self.names if n not in _ALLOWED})


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _tier1(tokens: int) -> dict[str, torch.Tensor]:
    return {f"turboquant_{name}": tensor for name, tensor in make_decode_buffers(tokens, NUM_HEADS, HEAD_SIZE).items()}


def _metadata(tokens: int = BATCH) -> Any:
    """Decode metadata as the TurboQuant builder produces it.

    ``seq_lens`` is the CPU mirror, as the shared builder leaves it;
    ``seq_lens_gpu`` is the persistent device buffer; ``turboquant_context_lens``
    is the TurboQuant branch's own device view, padded with zeros rather than
    with the ones FIA needs.
    """
    seq_lens_cpu = torch.full((tokens,), 64, dtype=torch.int32)
    fields: dict[str, Any] = {
        "num_actual_tokens": tokens,
        "seq_lens": seq_lens_cpu,
        "seq_lens_cpu": seq_lens_cpu,
        "seq_lens_gpu": seq_lens_cpu.clone(),
        "seq_lens_list": [64] * tokens,
        "block_tables": torch.zeros(tokens, MAX_BLOCKS, dtype=torch.int32),
        "turboquant_context_lens": seq_lens_cpu.clone(),
        "turboquant_num_tokens": tokens,
        "turboquant_decode_plan": turboquant_decode_plan(
            tokens, NUM_KV_HEADS, tokens * NUM_KV_HEADS * TURBOQUANT_DECODE_SPLITS
        ),
        "slot_mapping": torch.arange(tokens, dtype=torch.int32),
    }
    fields.update(_tier1(tokens))
    return types.SimpleNamespace(**fields)


def _impl(adapter: TurboQuantOpsAdapter, emulator: TurboQuantEmulator, layer: Any) -> Any:
    impl = object.__new__(AscendTurboQuantBackendImpl)
    impl.key_cache, impl.value_cache, impl.scale_cache = make_cache(
        NUM_BLOCKS, BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE, decode=True
    )
    impl.emulator = emulator
    impl.adapter = adapter
    impl.num_heads = NUM_HEADS
    impl.num_kv_heads = NUM_KV_HEADS
    impl.head_size = HEAD_SIZE
    impl.scale = 0.125
    impl.layer = layer
    return impl


def _layer(emulator: TurboQuantEmulator) -> Any:
    """A layer carrying the Tier-0 constants ``_bind_codec_constants`` binds."""

    return types.SimpleNamespace(
        _turboquant_pi_signs=emulator.pi_signs,
        _turboquant_rotation=emulator.rotation,
        _turboquant_codec_tables=emulator.codec_tables,
        _turboquant_h16=emulator.h16,
        _turboquant_inv_sqrt_len=emulator.inv_sqrt_len,
    )


@pytest.fixture
def emulator() -> TurboQuantEmulator:
    return TurboQuantEmulator(head_size=HEAD_SIZE, device=CPU)


@pytest.fixture
def decode(monkeypatch: pytest.MonkeyPatch, emulator: TurboQuantEmulator) -> dict[str, Any]:
    """A decode launch with the fused op registered, ready to run under capture."""
    entry = OpRecorder(result=None)
    register_ops(monkeypatch, npu_turboquant_fused_decode=entry)
    adapter = make_adapter(TurboQuantKernelStage.DECODE, value_layout=TurboQuantValueLayout.CHANNEL_MAJOR)
    layer = _layer(emulator)
    impl = _impl(adapter, emulator, layer)
    metadata = _metadata()
    output = torch.zeros(BATCH, NUM_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    query = torch.zeros(BATCH, NUM_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    return {"impl": impl, "entry": entry, "metadata": metadata, "query": query, "output": output}


def _run_decode(decode: dict[str, Any]) -> _LaunchWatcher:
    watcher = _LaunchWatcher()
    with watcher:
        decode["impl"]._forward_decode(decode["query"], decode["metadata"], decode["output"])
    return watcher


# ---------------------------------------------------------------------------
# G10
# ---------------------------------------------------------------------------


def test_g10_the_decode_launch_performs_no_host_sync(decode: dict[str, Any]) -> None:
    """No device-to-host read anywhere in the Python half of the launch."""
    watcher = _run_decode(decode)
    assert watcher.syncs == [], (
        f"the decode launch synchronised with the host: {watcher.syncs}. "
        "Every one of these is illegal on a capturing stream (107030)."
    )


def test_g10_the_decode_launch_allocates_nothing(decode: dict[str, Any]) -> None:
    """Only views and metadata reads between entering the decode and the op call.

    The allowlist is the point: a new entry in the failure message is the name of
    the operation that reappeared in the launch path.
    """
    watcher = _run_decode(decode)
    assert watcher.disallowed == [], (
        f"the decode launch called {watcher.disallowed}, none of which is a view "
        "or a metadata read. Every tensor the launch needs is either a Tier-0 "
        "constant on the layer or a Tier-1 buffer on the metadata."
    )


def test_g10_the_second_step_rebuilds_no_rotation_constant(
    monkeypatch: pytest.MonkeyPatch, decode: dict[str, Any]
) -> None:
    """``_sylvester_hadamard`` is not called by a decode step, ever.

    It is how the codec builds its ``codec_tables`` and ``h16`` operands,
    and those are pure functions of the head size. A call here is B7 of the RFC.
    """
    from vllm_ascend.attention import turboquant_codec as module

    calls: list[int] = []
    real = module._sylvester_hadamard

    def counting(order: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        calls.append(order)
        return real(order, device, dtype)

    monkeypatch.setattr(module, "_sylvester_hadamard", counting)
    _run_decode(decode)
    _run_decode(decode)
    assert calls == [], f"the decode rebuilt a rotation constant {len(calls)} times (orders {calls})"


# ---------------------------------------------------------------------------
# G5
# ---------------------------------------------------------------------------

# The schema's argument order, as `ops.def` declares it. Pinned against the
# bindings by test_turboquant_op_schemas.py; named here so a positional
# assertion reads as the argument rather than as an index.
_ARG = {
    name: index
    for index, name in enumerate(
        (
            "query",
            "pi_signs",
            "rot_tables",
            "h16",
            "gate",
            "key_cache",
            "value_cache",
            "scale_cache",
            "block_tables",
            "context_lens",
            "tiling",
            "workspace",
            "query_rot",
            "output",
            "num_heads",
            "num_kv_heads",
            "num_splits",
            "heads_per_task",
            "output_stage",
            "scale",
            "inv_sqrt_len",
            "decode_unpack",
            "fused_context_limit",
        )
    )
}


def test_g5_the_op_is_handed_a_device_context_lens(decode: dict[str, Any]) -> None:
    """The op must not receive ``AscendMetadata.seq_lens``, the CPU mirror.

    On this host every tensor is on the CPU, so the assertion is on *identity*:
    the argument has to be the metadata's device-side context lengths and not
    the host mirror the FIA path reads.
    """
    _run_decode(decode)
    metadata = decode["metadata"]
    passed = decode["entry"].args[_ARG["context_lens"]]
    assert passed is not metadata.seq_lens, (
        "the fused decode was handed AscendMetadata.seq_lens, which is the CPU "
        "mirror (_select_seq_lens prefers _seq_lens_cpu); the binding would copy "
        "it to the device on every launch."
    )
    assert passed.data_ptr() == metadata.turboquant_context_lens.data_ptr()


def test_g5_the_op_is_handed_the_builder_owned_tier1_buffers(decode: dict[str, Any]) -> None:
    """``tiling``, ``workspace`` and ``query_rot`` come off the metadata.

    A buffer allocated inside the launch has a fresh address every step, which a
    captured graph cannot follow.
    """
    _run_decode(decode)
    metadata = decode["metadata"]
    args = decode["entry"].args
    for name, field in (
        ("tiling", "turboquant_tiling"),
        ("workspace", "turboquant_workspace"),
        ("query_rot", "turboquant_query_rot"),
    ):
        assert args[_ARG[name]].data_ptr() == getattr(metadata, field).data_ptr(), (
            f"{name} is not the builder-owned buffer on the metadata"
        )


# ---------------------------------------------------------------------------
# G4
# ---------------------------------------------------------------------------


def test_g4_no_scalar_argument_depends_on_the_metadata(decode: dict[str, Any]) -> None:
    """Every ``int``/``float`` argument is config or tensor geometry.

    A captured launch replays its scalar arguments verbatim, so one taken from
    ``attn_metadata`` would be the first captured step's value forever. The
    assertion is that each scalar equals the value derived from the impl's
    configuration, and that running a *different* batch leaves all of them
    unchanged.
    """
    _run_decode(decode)
    first = decode["entry"].args
    impl = decode["impl"]
    group_heads = NUM_HEADS // NUM_KV_HEADS

    expected = {
        "num_heads": NUM_HEADS,
        "num_kv_heads": NUM_KV_HEADS,
        "num_splits": TURBOQUANT_DECODE_SPLITS,
        "heads_per_task": group_heads,
        "output_stage": 1,
        "scale": impl.scale,
        "inv_sqrt_len": impl.emulator.inv_sqrt_len,
    }
    for name, value in expected.items():
        assert first[_ARG[name]] == value, f"{name} is {first[_ARG[name]]!r}, expected {value!r}"

    # A second step with different context lengths and a different request
    # count must not move any of them.
    decode["entry"].calls.clear()
    other = _metadata(tokens=1)
    other.seq_lens_gpu = torch.tensor([4096], dtype=torch.int32)
    other.turboquant_context_lens = torch.tensor([4096], dtype=torch.int32)
    impl._forward_decode(
        torch.zeros(1, NUM_HEADS, HEAD_SIZE, dtype=torch.bfloat16),
        other,
        torch.zeros(1, NUM_HEADS, HEAD_SIZE, dtype=torch.bfloat16),
    )
    second = decode["entry"].args
    for name in expected:
        assert second[_ARG[name]] == first[_ARG[name]], f"{name} changed between steps"


# ---------------------------------------------------------------------------
# G6
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tokens", [1, 2, 7, 16, 31, 64, 128, 256])
@pytest.mark.parametrize("splits", [1, 2, 4, 8])
def test_g6_the_upper_bound_covers_every_derivable_geometry(tokens: int, splits: int) -> None:
    """``turboquant_tiling_upper_bound_words`` is never smaller than the need.

    The bound is sized from ``max_num_reqs`` and the maximum split count, so a
    step with fewer requests or fewer splits must fit inside it. ``grid`` is the
    op's own derivation and is capped at ``kDecodeMaxGrid``.
    """
    from vllm_ascend.attention.turboquant_config import TURBOQUANT_DECODE_MAX_GRID, TURBOQUANT_DECODE_MAX_SPLITS

    bound = turboquant_tiling_upper_bound_words(tokens, TURBOQUANT_DECODE_MAX_SPLITS)
    for grid in range(1, TURBOQUANT_DECODE_MAX_GRID + 1):
        need = turboquant_decode_tiling_words(tokens, splits, grid)
        assert bound >= need, f"bound {bound} < need {need} at tokens={tokens} splits={splits} grid={grid}"


def test_g6_the_bound_is_monotone_in_the_request_count() -> None:
    from vllm_ascend.attention.turboquant_config import TURBOQUANT_DECODE_MAX_SPLITS

    bounds = [turboquant_tiling_upper_bound_words(n, TURBOQUANT_DECODE_MAX_SPLITS) for n in range(1, 33)]
    assert bounds == sorted(bounds)
    assert len(set(bounds)) > 1


# ---------------------------------------------------------------------------
# The builder: the padded-row contract and the once-per-step fill
# ---------------------------------------------------------------------------

MAX_NUM_REQS = 8


@pytest.mark.parametrize("allocator_block_size", [128, 1024, 2048])
def test_hybrid_tiling_uses_kernel_pages_instead_of_allocator_pages(
    monkeypatch: pytest.MonkeyPatch, allocator_block_size: int
) -> None:
    from vllm_ascend.attention import turboquant_metadata
    from vllm_ascend.attention.attention_v1 import AscendAttentionMetadataBuilder
    from vllm_ascend.attention.turboquant_config import TURBOQUANT_OP_BUILD_DECODE_TILING
    from vllm_ascend.attention.turboquant_metadata import AscendTurboQuantMetadataBuilder

    # The shared builder needs an engine config. Replace only its setup so the
    # real TurboQuant constructor and per-step tiling arguments run on the CPU.
    def init_base(self, *args, **kwargs):
        self.max_num_blocks_per_req = 32

    monkeypatch.setattr(AscendAttentionMetadataBuilder, "__init__", init_base)
    monkeypatch.setattr(turboquant_metadata, "turboquant_aic_capacity", lambda device, namespace: 32)
    monkeypatch.setenv("TURBOQUANT_KERNEL_STAGES", "decode")
    monkeypatch.setattr(turboquant_metadata, "_is_op_registered", lambda namespace, name: True)
    spec = types.SimpleNamespace(block_size=allocator_block_size, num_kv_heads=4, head_size=HEAD_SIZE)
    config = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(max_num_seqs=1),
        model_config=types.SimpleNamespace(get_num_attention_heads=lambda _: 24),
        parallel_config=types.SimpleNamespace(),
    )
    builder = AscendTurboQuantMetadataBuilder(spec, ["attention"], config, CPU)
    entry = OpRecorder()
    register_ops(monkeypatch, **{TURBOQUANT_OP_BUILD_DECODE_TILING: entry})

    # Allocator pages 2 and 5 expand into 128-token kernel pages. At allocator
    # size 1024, a descriptor using the allocator stride reads table[1] at
    # context position 1024 instead of the required table[8].
    kernel_block_size = 128
    pages_per_allocation = spec.block_size // kernel_block_size
    block_table = torch.tensor(
        [[page * pages_per_allocation + subpage for page in (2, 5) for subpage in range(pages_per_allocation)]],
        dtype=torch.int32,
    )
    builder._build_backend_metadata(
        types.SimpleNamespace(num_reqs=1),
        block_table=block_table,
        query_lens=torch.ones(1, dtype=torch.int32),
        seq_lens=torch.tensor([spec.block_size + 8], dtype=torch.int32),
        num_decodes=1,
        num_prefills=0,
    )
    descriptor_block_size = entry.args[5]
    assert descriptor_block_size == kernel_block_size
    position = spec.block_size
    physical_slot = int(block_table[0, position // descriptor_block_size]) * kernel_block_size
    physical_slot += position % descriptor_block_size
    assert physical_slot == 5 * spec.block_size


def _builder() -> Any:
    return make_metadata_builder(MAX_NUM_REQS, NUM_HEADS, NUM_KV_HEADS, HEAD_SIZE, BLOCK_SIZE, MAX_BLOCKS)


def test_the_padded_rows_get_a_zero_context_not_a_one() -> None:
    """The contract that makes a padded extent safe for this decode.

    The shared builder pads ``seq_lens`` with **1** and a zero block-table row
    when cudagraph or sequence-parallel padding adds a dummy request
    (``attention_v1.py:387-390``), because FIA validates ``actualSeqLengthsKv``
    and refuses a zero. ``build_decode_tiling`` reads a 1 as a *live* worker --
    one tile over page 0 -- so that row would attend over whatever block 0 holds
    and write a nonzero result. Zero is the all-zero descriptor, which is what
    ``num_tiles == 0`` means and the single predicate both kernel roles branch
    on to skip a worker.
    """
    builder = _builder()
    # Two real requests, two FIA dummies: seq_lens arrives length 4 with ones
    # in the tail, exactly as the shared builder leaves it.
    seq_lens = torch.tensor([64, 128, 1, 1], dtype=torch.int32)
    common = types.SimpleNamespace(num_reqs=2)

    context_lens, host = builder._refresh_context_lens(common, seq_lens)

    assert context_lens.tolist() == [64, 128, 0, 0]
    assert context_lens.numel() == 4, "the view covers the padded extent, not just the live requests"
    assert host[:4].tolist() == [64, 128, 0, 0], "the host staging is what build_decode_tiling reads"


def test_the_context_lens_view_is_always_the_same_buffer() -> None:
    """One address for the engine's life, which is what a captured graph needs."""
    builder = _builder()
    common = types.SimpleNamespace(num_reqs=2)
    first, _ = builder._refresh_context_lens(common, torch.tensor([64, 128], dtype=torch.int32))
    second, _ = builder._refresh_context_lens(common, torch.tensor([65, 129], dtype=torch.int32))
    assert first.data_ptr() == second.data_ptr()
    assert first.data_ptr() == builder._context_lens.data_ptr()
    assert second.tolist() == [65, 129], "the refresh is in place, so the view reads the new step"


def test_a_step_wider_than_the_builder_was_sized_for_is_refused() -> None:
    builder = _builder()
    common = types.SimpleNamespace(num_reqs=MAX_NUM_REQS + 1)
    with pytest.raises(RuntimeError, match="sized for"):
        builder._refresh_context_lens(common, torch.ones(MAX_NUM_REQS + 1, dtype=torch.int32))


def test_the_tiling_fill_is_one_call_for_every_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Once per step, with the schema's nine arguments, into the owned buffer.

    The point of the change: this used to happen inside the decode launch, so a
    sixty-layer model did it sixty times per step.
    """
    from vllm_ascend.attention.turboquant_config import TURBOQUANT_OP_BUILD_DECODE_TILING

    entry = OpRecorder()
    register_ops(monkeypatch, **{TURBOQUANT_OP_BUILD_DECODE_TILING: entry})
    builder = _builder()
    host = builder._context_lens_host_ring[0]
    builder._refresh_tiling(host, 4)

    assert len(entry.calls) == 1
    args = entry.args
    assert len(args) == 11
    assert args[0].data_ptr() == host.data_ptr()
    assert args[0].numel() == 4, "the host view is the step's extent"
    assert args[1] is builder._tiling
    assert args[2:] == (
        NUM_HEADS,
        NUM_KV_HEADS,
        HEAD_SIZE,
        BLOCK_SIZE,
        MAX_BLOCKS,
        builder._decode_plans[4].num_splits,
        NUM_HEADS // NUM_KV_HEADS,
        TURBOQUANT_FUSED_CONTEXT_LIMIT,
        32,
    )


def test_the_tiling_fill_is_skipped_when_the_operator_is_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every build that is not an ascend950 one. The decode runs golden there.

    Filling a buffer nothing reads would only be a way to fail on the hosts the
    kernels do not exist on.
    """
    monkeypatch.setattr(torch, "ops", types.SimpleNamespace())
    builder = _builder()
    builder._refresh_tiling(builder._context_lens_host_ring[0], 4)  # must not raise


def test_a_non_power_of_two_block_size_is_refused_before_the_fill(monkeypatch: pytest.MonkeyPatch) -> None:
    """896 = 7x128: the value the hybrid Mamba/kpool page alignment used to hand over.

    The binding checks the same predicate one call deeper, but from inside
    serving and naming the check rather than the cause. The builder refuses
    first, naming the KV cache spec's block size, and the entry must not be
    called: a refused fill leaves the tiling buffer as it was.
    """
    from vllm_ascend.attention.turboquant_config import TURBOQUANT_OP_BUILD_DECODE_TILING

    entry = OpRecorder()
    register_ops(monkeypatch, **{TURBOQUANT_OP_BUILD_DECODE_TILING: entry})
    builder = _builder()
    builder._block_size = 896
    with pytest.raises(RuntimeError, match="power-of-two multiple of 64"):
        builder._refresh_tiling(builder._context_lens_host_ring[0], 4)
    assert entry.calls == []


def test_the_builder_publishes_every_field_the_launch_reads() -> None:
    """``_build_backend_metadata`` is the shared builder's extension point.

    Using it is what keeps ``AscendAttentionMetadataBuilder`` untouched, so no
    other backend can be perturbed by any of this (G7).
    """
    from vllm_ascend.attention.attention_v1 import AscendAttentionMetadataBuilder
    from vllm_ascend.attention.turboquant_metadata import AscendTurboQuantMetadataBuilder

    builder = _builder()
    extra = builder._build_backend_metadata(
        types.SimpleNamespace(num_reqs=2),
        block_table=torch.zeros(2, MAX_BLOCKS, dtype=torch.int32),
        query_lens=torch.ones(2, dtype=torch.int32),
        seq_lens=torch.tensor([64, 128], dtype=torch.int32),
        num_decodes=2,
        num_prefills=0,
    )
    assert set(extra) == {
        "turboquant_context_lens",
        "turboquant_tiling",
        "turboquant_workspace",
        "turboquant_query_rot",
        "turboquant_num_tokens",
        "turboquant_decode_plan",
        "turboquant_slot_mapping",
        "turboquant_ingestion_slot_mapping",
        "turboquant_strip_plan",
        "turboquant_trusted_prefill_slots",
        "turboquant_prefill_workspace",
    }
    assert extra["turboquant_num_tokens"] == 2, "the extent the descriptors were filled for"
    # All of the new work is in the subclass, reached only through the hook, so
    # a non-TurboQuant backend cannot execute any of it.
    assert issubclass(AscendTurboQuantMetadataBuilder, AscendAttentionMetadataBuilder)
    assert "_build_backend_metadata" in vars(AscendTurboQuantMetadataBuilder)
    assert "_refresh_context_lens" in vars(AscendTurboQuantMetadataBuilder)
    assert "_refresh_tiling" in vars(AscendTurboQuantMetadataBuilder)


# ---------------------------------------------------------------------------
# C1-C5 -- the capture contract for the static buffer
#
# G10 proves the launch path is clean. These prove the thing it launches over is
# correct: that the buffer the host fills before a replay and the buffer the
# replayed kernel reads are the same buffer, at the same address, filled for the
# same extent.
# ---------------------------------------------------------------------------


class _CopyWatcher(TorchFunctionMode):
    """Records every ``copy_`` and whether it was asked to be asynchronous."""

    def __init__(self) -> None:
        self.copies: list[bool] = []

    def __torch_function__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
        kwargs = kwargs or {}
        if getattr(func, "__name__", "") == "copy_":
            non_blocking = kwargs.get("non_blocking")
            if non_blocking is None and len(args) > 2:
                non_blocking = args[2]
            self.copies.append(bool(non_blocking))
        return func(*args, **kwargs)


def test_c1_the_launch_extent_is_the_one_the_host_filled(
    monkeypatch: pytest.MonkeyPatch, emulator: TurboQuantEmulator
) -> None:
    """The op's extent follows ``turboquant_num_tokens``, not ``seq_lens_list``.

    This is the gate for the hazard the field exists to close. The descriptor
    array is indexed by token and the dispatch records sit at
    ``decode_dispatch_word_base(tokens, splits)`` -- an offset that moves with
    the token count -- so a launch whose ``tokens`` exceeds the extent the host
    filled reads descriptors out of the dispatch array and dispatch records out
    of words nobody wrote, and the buffer is large enough that no size check
    fires. Here the two quantities are deliberately pulled apart: the builder
    published 2 and a stale list says 5.
    """
    entry = OpRecorder(result=None)
    register_ops(monkeypatch, npu_turboquant_fused_decode=entry)
    adapter = make_adapter(TurboQuantKernelStage.DECODE, value_layout=TurboQuantValueLayout.CHANNEL_MAJOR)
    impl = _impl(adapter, emulator, _layer(emulator))
    metadata = _metadata(5)
    metadata.turboquant_num_tokens = 2
    metadata.turboquant_decode_plan = _metadata(2).turboquant_decode_plan

    impl._forward_decode(
        torch.zeros(5, NUM_HEADS, HEAD_SIZE, dtype=torch.bfloat16),
        metadata,
        torch.zeros(5, NUM_HEADS, HEAD_SIZE, dtype=torch.bfloat16),
    )

    args = entry.args
    assert len(metadata.seq_lens_list) == 5, "the stale quantity is still on the metadata"
    for name in ("query", "block_tables", "context_lens", "output"):
        rows = args[_ARG[name]].shape[0]
        assert rows == 2, (
            f"{name} was launched over {rows} rows, but the host filled descriptors for 2. "
            "The two have to be the same number."
        )


def test_c1_the_extent_falls_back_only_when_it_was_not_published(
    monkeypatch: pytest.MonkeyPatch, emulator: TurboQuantEmulator
) -> None:
    """A metadata object from the base builder still launches, over the list."""
    entry = OpRecorder(result=None)
    register_ops(monkeypatch, npu_turboquant_fused_decode=entry)
    adapter = make_adapter(TurboQuantKernelStage.DECODE, value_layout=TurboQuantValueLayout.CHANNEL_MAJOR)
    impl = _impl(adapter, emulator, _layer(emulator))
    metadata = _metadata(BATCH)
    del metadata.turboquant_num_tokens

    impl._forward_decode(
        torch.zeros(BATCH, NUM_HEADS, HEAD_SIZE, dtype=torch.bfloat16),
        metadata,
        torch.zeros(BATCH, NUM_HEADS, HEAD_SIZE, dtype=torch.bfloat16),
    )
    assert entry.args[_ARG["query"]].shape[0] == BATCH


def test_c2_every_builder_owned_buffer_keeps_one_address(monkeypatch: pytest.MonkeyPatch) -> None:
    """Three steps of different widths and lengths, one address each.

    This is the property that makes a captured graph replayable at all: the
    replay re-executes device work against the pointers it recorded, so a buffer
    that moved between steps would be read at its old address. The prefix views
    must also start at word zero, because the op's extent checks are ``>=`` or
    exact against ``numel`` and would not notice a shifted base.
    """
    from vllm_ascend.attention.turboquant_config import TURBOQUANT_OP_BUILD_DECODE_TILING

    register_ops(monkeypatch, **{TURBOQUANT_OP_BUILD_DECODE_TILING: OpRecorder()})
    builder = _builder()
    base = {
        "turboquant_context_lens": builder._context_lens.data_ptr(),
        "turboquant_tiling": builder._tiling.data_ptr(),
        "turboquant_workspace": builder._workspace.data_ptr(),
        "turboquant_query_rot": builder._query_rot.data_ptr(),
    }

    for width, length in ((2, 64), (5, 4096), (1, 128)):
        extra = builder._build_backend_metadata(
            types.SimpleNamespace(num_reqs=width),
            block_table=torch.zeros(width, MAX_BLOCKS, dtype=torch.int32),
            query_lens=torch.ones(width, dtype=torch.int32),
            seq_lens=torch.full((width,), length, dtype=torch.int32),
            num_decodes=width,
            num_prefills=0,
        )
        assert extra["turboquant_num_tokens"] == width
        for name, address in base.items():
            view = extra[name]
            assert view.data_ptr() == address, (
                f"{name} moved on the step of width {width}. A captured replay reads the "
                "address it recorded, so a buffer that moves is read at its old one."
            )
            assert view.storage_offset() == 0, f"{name} is not a prefix of its buffer"


def test_c3_the_launch_path_never_fills_the_tiling_buffer(
    decode: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fill stays in the builder, which runs outside any captured region.

    The builder op takes a **CPU** ``context_lens``, does host arithmetic and
    ends in a host-to-device copy. All three are legal where it runs -- the
    metadata build, ahead of the graph -- and none is legal inside a capture. So
    the one thing that must never happen is a launch that "helpfully" fills its
    own descriptors when it finds them stale, which is why both ops are
    registered here and only one of them may be called.
    """
    from vllm_ascend.attention.turboquant_config import (
        TURBOQUANT_KERNEL_OPS,
        TURBOQUANT_OP_BUILD_DECODE_TILING,
        TURBOQUANT_OP_FUSED_DECODE,
    )

    builder_entry = OpRecorder()
    register_ops(
        monkeypatch,
        **{
            TURBOQUANT_OP_FUSED_DECODE: decode["entry"],
            TURBOQUANT_OP_BUILD_DECODE_TILING: builder_entry,
        },
    )
    decode["impl"]._forward_decode(decode["query"], decode["metadata"], decode["output"])

    assert decode["entry"].calls, "the decode did not launch at all"
    assert builder_entry.calls == [], (
        "the decode launch called the tiling builder. That op takes a CPU tensor, does host "
        "arithmetic and ends in an H2D copy -- it belongs in the metadata build, not in a "
        "launch that has to be legal on a capturing stream."
    )
    assert TURBOQUANT_OP_BUILD_DECODE_TILING not in TURBOQUANT_KERNEL_OPS, (
        "the tiling builder is not a kernel stage; listing it as one would put it behind the "
        "same gate the launch is behind and invite exactly that call."
    )


def test_c4_a_multi_token_decode_step_is_refused() -> None:
    """Speculative and MTP steps, which this builder cannot tile.

    The runner pads tokens to ``num_reqs_padded * uniform_decode_query_len``
    (``model_runner_v1.py:1095``), so such a step carries several query rows per
    request while ``seq_lens`` still carries one length per request. Tiling it
    needs the lengths expanded per accepted token. Refusing is the point: the
    alternative is a launch whose extra rows read descriptors nobody wrote.
    """
    builder = _builder()
    with pytest.raises(RuntimeError, match="multi-token decode step"):
        builder._build_backend_metadata(
            types.SimpleNamespace(num_reqs=2, decode_token_per_req=2),
            block_table=torch.zeros(2, MAX_BLOCKS, dtype=torch.int32),
            query_lens=torch.full((2,), 2, dtype=torch.int32),
            seq_lens=torch.tensor([64, 128], dtype=torch.int32),
            num_decodes=2,
            num_prefills=0,
        )


@pytest.mark.parametrize("per_req", [None, 1])
def test_c4_an_ordinary_decode_step_is_not_refused(per_req: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """One token per request, however the field is spelled."""
    from vllm_ascend.attention.turboquant_config import TURBOQUANT_OP_BUILD_DECODE_TILING

    register_ops(monkeypatch, **{TURBOQUANT_OP_BUILD_DECODE_TILING: OpRecorder()})
    common = types.SimpleNamespace(num_reqs=2)
    if per_req is not None:
        common.decode_token_per_req = per_req
    extra = _builder()._build_backend_metadata(
        common,
        block_table=torch.zeros(2, MAX_BLOCKS, dtype=torch.int32),
        query_lens=torch.ones(2, dtype=torch.int32),
        seq_lens=torch.tensor([64, 128], dtype=torch.int32),
        num_decodes=2,
        num_prefills=0,
    )
    assert extra["turboquant_num_tokens"] == 2


def test_context_staging_cycles_completed_slots() -> None:
    """Completed CPU copies permit reuse when the staging ring wraps.

    Live NPU uploads additionally require the slot's completion event. A busy
    source is replaced rather than overwritten or waited on.
    """
    builder = _builder()
    common = types.SimpleNamespace(num_reqs=2)
    assert TURBOQUANT_STAGING_SLOTS >= 2, (
        "a single staging buffer is rewritten by the next step while its own asynchronous "
        "upload is still in flight, which is a torn upload rather than a stale one."
    )
    slots = [
        builder._refresh_context_lens(common, torch.tensor([64, 128], dtype=torch.int32))[1]
        for _ in range(TURBOQUANT_STAGING_SLOTS + 1)
    ]
    assert len({slot.data_ptr() for slot in slots[:-1]}) == TURBOQUANT_STAGING_SLOTS, (
        "two consecutive steps shared one staging buffer"
    )
    assert slots[0].data_ptr() == slots[-1].data_ptr(), "the ring is deeper than it claims to be"


def test_c5_the_upload_is_asynchronous_only_out_of_pinned_staging() -> None:
    """A non-blocking copy out of pageable memory is neither fast nor safe.

    The runtime bounces it through a staging buffer of its own while the caller
    believes the source is free to reuse, which is the one combination that
    gives up both properties. So the flag follows the pinning, and a host with
    no pinned allocator gets a blocking copy -- correct, just slower.
    """
    common = types.SimpleNamespace(num_reqs=2)
    seq_lens = torch.tensor([64, 128], dtype=torch.int32)

    for pinned in (True, False):
        builder = _builder()
        builder._staging_pinned = pinned
        watcher = _CopyWatcher()
        with watcher:
            builder._refresh_context_lens(common, seq_lens)
        assert watcher.copies, "no host-to-device copy was issued at all"
        assert all(flag is pinned for flag in watcher.copies), (
            f"staging pinned={pinned} but the copies were issued non_blocking={watcher.copies}"
        )


def test_c5_the_real_staging_is_pinned_when_the_host_can_pin() -> None:
    """The allocation itself, which no device-free fixture can run.

    ``__init__`` needs a ``VllmConfig`` and a device, so this reads the source
    instead: it must pin, and it must record whether pinning succeeded, because
    the copy's blocking-ness is derived from that rather than assumed.
    """
    import inspect

    from vllm_ascend.attention.turboquant_metadata import AscendTurboQuantMetadataBuilder

    source = inspect.getsource(AscendTurboQuantMetadataBuilder.__init__)
    assert "pin_memory()" in source
    assert "_staging_pinned = True" in source
    assert "_staging_pinned = False" in source, "a host with no pinned allocator must still work"


# ---------------------------------------------------------------------------
# P0 -- the debug decode/golden replay and its disk dumps are gone
# ---------------------------------------------------------------------------


def test_p0_the_validate_env_cannot_reintroduce_a_reference_replay_or_a_dump(
    monkeypatch: pytest.MonkeyPatch, decode: dict[str, Any], tmp_path: Any
) -> None:
    """The old switch must be inert: one launch, no second golden pass, no files.

    If the removed hook were restored, this call would replay the decode on the
    golden path (and fail here, because the dense gather needs the canonical
    scale plane), or write ``tq_gh6_crash_dump``. Both are refused by the test.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TURBOQUANT_DECODE_VALIDATE", "1")

    _run_decode(decode)

    assert len(decode["entry"].calls) == 1, "the decode must launch exactly once"
    assert not (tmp_path / "tq_gh6_crash_dump").exists()
    assert not (tmp_path / "tq_camodel_dump").exists()


# ---------------------------------------------------------------------------
# P1-P3 -- the metadata builder's input invariants
# ---------------------------------------------------------------------------


def test_p1_context_lens_must_arrive_on_the_host() -> None:
    """A device ``seq_lens`` is a per-step D2H sync and a capture hazard.

    A meta tensor is a real torch tensor on a non-CPU device and needs no NPU,
    so the refusal can run here: the assertion has to fire before any slice or
    copy touches the tensor.
    """
    builder = _builder()
    device_tensor = torch.empty(2, dtype=torch.int32, device="meta")

    with pytest.raises(AssertionError, match=r"seq_lens.*device type 'meta'"):
        builder._refresh_context_lens(types.SimpleNamespace(num_reqs=2), device_tensor)


def test_p1_a_cpu_context_lens_still_passes() -> None:
    builder = _builder()
    context_lens, host = builder._refresh_context_lens(
        types.SimpleNamespace(num_reqs=2), torch.tensor([64, 128], dtype=torch.int32)
    )
    assert context_lens.tolist() == [64, 128]
    assert host[:2].tolist() == [64, 128]


def test_p2_the_staging_ring_invariants_are_enforced() -> None:
    """Every way the two-slot ring can stop meaning what it claims.

    Each mutation is applied to a fresh builder and must be refused by the
    per-step check, which is the one the capture-contract fixtures (built with
    ``object.__new__``) cannot get from ``__init__``.
    """
    common = types.SimpleNamespace(num_reqs=2)
    seq_lens = torch.tensor([64, 128], dtype=torch.int32)

    def refuse(mutate: Any, match: str) -> None:
        builder = _builder()
        mutate(builder)
        with pytest.raises(AssertionError, match=match):
            builder._refresh_context_lens(common, seq_lens)

    refuse(lambda builder: setattr(builder, "_staging_slots", 1), "1 slots")
    refuse(
        lambda builder: setattr(builder, "_context_lens_host_ring", builder._context_lens_host_ring[:1]),
        "1 buffers",
    )
    refuse(lambda builder: setattr(builder, "_staging_step", -1), "_staging_step")
    refuse(
        lambda builder: builder._context_lens_host_ring.__setitem__(
            0, torch.zeros(MAX_NUM_REQS + 1, dtype=torch.int32)
        ),
        "slot 0 has shape",
    )
    refuse(
        lambda builder: builder._context_lens_host_ring.__setitem__(0, torch.zeros(MAX_NUM_REQS, dtype=torch.int64)),
        "slot 0 has dtype",
    )
    refuse(
        lambda builder: builder._context_lens_host_ring.__setitem__(
            0, torch.zeros(MAX_NUM_REQS, dtype=torch.int32, device="meta")
        ),
        "slot 0 is on device",
    )


def test_p2_a_clean_ring_passes_and_rotates_one_step_at_a_time() -> None:
    builder = _builder()
    common = types.SimpleNamespace(num_reqs=2)
    first, host = builder._refresh_context_lens(common, torch.tensor([64, 128], dtype=torch.int32))
    assert first.tolist() == [64, 128]
    assert host.shape == (MAX_NUM_REQS,)
    assert host.dtype == torch.int32
    assert host.device.type == "cpu"
    assert builder._staging_step == 1

    second, next_host = builder._refresh_context_lens(common, torch.tensor([65, 129], dtype=torch.int32))
    assert second.tolist() == [65, 129]
    assert next_host.data_ptr() != host.data_ptr()
    assert builder._staging_step == 2


def test_p3_a_dirty_padded_tail_is_refused_with_its_indices() -> None:
    """A stale length past ``num_reqs`` must not be silently masked to zero.

    The documented FIA dummy is the only non-zero value that tail may carry
    (``attention_v1.py:387-390``), so 7 is a stale length from a longer batch:
    masking it hides an upstream bug that would otherwise make a padding row
    live if this builder stopped zeroing it.
    """
    builder = _builder()
    seq_lens = torch.tensor([64, 128, 7, 1], dtype=torch.int32)

    with pytest.raises(RuntimeError, match=r"seq_lens\[2:\].*max=7.*indices \[2\]"):
        builder._refresh_context_lens(types.SimpleNamespace(num_reqs=2), seq_lens)


def test_p3_the_zero_padding_and_the_documented_fia_dummy_both_pass() -> None:
    """Both legitimate tails are accepted, and both are staged as zeros."""
    builder = _builder()
    common = types.SimpleNamespace(num_reqs=2)
    zeros, host_zeros = builder._refresh_context_lens(common, torch.tensor([64, 128, 0, 0], dtype=torch.int32))
    assert zeros.tolist() == [64, 128, 0, 0]
    assert host_zeros[:4].tolist() == [64, 128, 0, 0]

    ones, host_ones = builder._refresh_context_lens(common, torch.tensor([64, 128, 1, 1], dtype=torch.int32))
    assert ones.tolist() == [64, 128, 0, 0]
    assert host_ones[:4].tolist() == [64, 128, 0, 0]


# ---------------------------------------------------------------------------
# C6 -- the TorchFunctionMode blind spot
#
# G10 is a ``TorchFunctionMode`` allowlist, so it sees torch functions and
# Tensor methods and nothing else. A Python builtin on a non-tensor container is
# invisible to it *by construction*: ``len(attn_metadata.seq_lens_list)`` reads
# host-side state the engine builds every step, and G10 recorded nothing,
# because a list is not a tensor. C1 found that one by reasoning about the
# descriptor layout rather than by any gate going red.
#
# So this is the gate for the whole class rather than for that instance. Every
# host-side field of ``AscendMetadata`` is replaced with an object that records
# any Python-level access to itself -- ``len``, subscript, iteration, truth,
# attribute -- and the fused launch is run. The field names in the failure
# message are the leak.
#
# Why these four fields. ``seq_lens`` and ``seq_lens_cpu`` are the CPU mirror
# (``_select_seq_lens`` prefers ``_seq_lens_cpu``), ``seq_lens_list`` and
# ``actual_seq_lengths_q`` are Python lists built per step with ``.tolist()``.
# Reading any of them inside a launch means the launch depends on host state a
# captured graph will not re-read. The device fields (``seq_lens_gpu``,
# ``block_tables``, ``turboquant_*``) are deliberately NOT poisoned: reading
# those is the whole point.
# ---------------------------------------------------------------------------


class _HostFieldPoison:
    """An ``AscendMetadata`` field that records every Python-level access."""

    def __init__(self, name: str, log: list[str]) -> None:
        # Bypass __setattr__-free design: plain attributes are fine, but they
        # must not be routed through __getattr__, so they are set directly.
        object.__setattr__(self, "_poison_name", name)
        object.__setattr__(self, "_poison_log", log)

    def _hit(self, how: str) -> None:
        object.__getattribute__(self, "_poison_log").append(f"{object.__getattribute__(self, '_poison_name')}.{how}")

    def __len__(self) -> int:
        self._hit("__len__")
        return 2

    def __getitem__(self, item: Any) -> int:
        self._hit("__getitem__")
        return 64

    def __iter__(self) -> Any:
        self._hit("__iter__")
        return iter([64, 64])

    def __bool__(self) -> bool:
        self._hit("__bool__")
        return True

    def __getattr__(self, attr: str) -> Any:
        # Everything real is reached through object.__getattribute__ above, so
        # anything arriving here is the launch asking this field for something.
        self._hit(attr)
        raise AttributeError(attr)


# The host-side fields of AscendMetadata, by name
# (``attention_v1.py:189-192``). None of these may be read inside a launch.
_HOST_FIELDS = ("seq_lens", "seq_lens_cpu", "seq_lens_list", "actual_seq_lengths_q")


def test_c6_the_launch_reads_no_host_side_metadata_field(decode: dict[str, Any]) -> None:
    """The class of leak ``TorchFunctionMode`` cannot see.

    A revert of C1 -- ``batch_size = len(attn_metadata.seq_lens_list)`` -- turns
    this red with ``seq_lens_list.__len__``, which is the name of the field and
    the operation. G10 stays green through that same revert, which is why this
    gate exists separately.
    """
    log: list[str] = []
    metadata = decode["metadata"]
    for field in _HOST_FIELDS:
        setattr(metadata, field, _HostFieldPoison(field, log))

    decode["impl"]._forward_decode(decode["query"], metadata, decode["output"])

    assert decode["entry"].calls, "the decode did not launch, so this gate proved nothing"
    assert log == [], (
        f"the decode launch read host-side metadata: {log}. Every one of these is state the "
        "engine rebuilds per step and a captured graph never re-reads, and none of them is "
        "visible to the G10 allowlist because none is a tensor."
    )


def test_c6_the_poison_is_live(decode: dict[str, Any]) -> None:
    """The gate's own instrument, so a silent no-op cannot pass for a clean run.

    Without this, a poison that stopped recording -- or a fixture that stopped
    installing it -- would read exactly like a clean launch path.
    """
    log: list[str] = []
    poison = _HostFieldPoison("seq_lens_list", log)
    assert len(poison) == 2
    assert poison[0] == 64
    # ``iter`` rather than ``list``, which also probes ``__len__`` as a size hint
    # and would make the expected log depend on that implementation detail.
    assert next(iter(poison)) == 64
    probed = "tolist"  # via a name, so ruff does not rewrite it to attribute access
    with pytest.raises(AttributeError):
        getattr(poison, probed)
    assert log == [
        "seq_lens_list.__len__",
        "seq_lens_list.__getitem__",
        "seq_lens_list.__iter__",
        "seq_lens_list.tolist",
    ]


def test_c6_the_launch_path_uses_no_stream_api() -> None:
    """The other blind spot: ``torch.npu`` module functions are not dispatched.

    ``torch.npu.synchronize()``, ``current_stream()`` and
    ``is_current_stream_capturing()`` do not go through ``__torch_function__``,
    so G10 would not see one either. The launch path must name none of them;
    the profiler and the FIA fallback may, and do.
    """
    import inspect

    from vllm_ascend.attention.turboquant_ops import TurboQuantOpsAdapter
    from vllm_ascend.attention.turboquant_v1 import AscendTurboQuantBackendImpl

    launch_path = (
        AscendTurboQuantBackendImpl._forward_decode,
        AscendTurboQuantBackendImpl._decode_num_tokens,
        AscendTurboQuantBackendImpl._decode_context_lens,
        AscendTurboQuantBackendImpl._get_decode_launch_buffers,
        TurboQuantOpsAdapter.fused_decode,
        TurboQuantOpsAdapter._kernel_fused_decode,
        TurboQuantOpsAdapter._resolve_kernel,
        TurboQuantOpsAdapter.has_kernel,
    )
    forbidden = ("torch.npu.", "torch_npu.", "synchronize(", "current_stream(", "record_stream(")
    for function in launch_path:
        source = inspect.getsource(function)
        # The docstrings explain why these are absent, so only code lines count.
        code = "\n".join(line for line in source.splitlines() if not line.lstrip().startswith(("#", '"', "'")))
        for name in forbidden:
            assert name not in code, (
                f"{function.__qualname__} names {name!r}. Stream and device-module calls are "
                "not dispatched through __torch_function__, so G10 cannot see them."
            )


# ---------------------------------------------------------------------------
# G9 and G11, device-free halves
#
# Both gates in the RFC need hardware: G9 runs the fused-decode goldens on the
# CAModel, G11 compares FULL_DECODE_ONLY against PIECEWISE token-for-token on a
# 950PR. Neither can run here. What *can* run here is the invariant each one
# protects, checked one level down from the kernel:
#
#   G9  protects "this refactor did not change what the kernel computes". The
#       kernel sees exactly one thing -- the operator's argument tuple -- so if
#       every argument's provenance, type and value is what it was, the goldens
#       cannot have moved for any reason inside this change set. G9a freezes
#       that tuple as a literal table.
#   G11 protects "a replay produces what an eager step would". A replay
#       re-executes device work against the pointers, shapes and scalars
#       recorded at capture, and re-reads nothing else. So the device-free half
#       is: at a fixed capture extent, two steps that differ in their live
#       content must agree on every one of those, and differ only in buffer
#       *contents*. G11a checks exactly that.
#
# Neither replaces its hardware gate; each removes a class of reason for the
# hardware gate to fail.
# ---------------------------------------------------------------------------


def _arg_shape(value: Any) -> Any:
    """Everything an ACL graph bakes in about one argument, and nothing else.

    For a tensor that is the address, the element type, the extent and the base
    offset -- a replay re-executes against all four. Deliberately *not* the
    contents: those are what the host refreshes between replays.
    """
    if isinstance(value, torch.Tensor):
        return (
            "tensor",
            value.data_ptr(),
            value.dtype,
            tuple(value.shape),
            value.stride(),
            value.storage_offset(),
            str(value.device),
        )
    return (type(value).__name__, value)


def _launch_profile(entry: OpRecorder) -> dict[str, Any]:
    args = entry.calls[-1][0]
    assert len(args) == len(_ARG), f"the op was called with {len(args)} arguments, not {len(_ARG)}"
    return {name: _arg_shape(args[index]) for name, index in _ARG.items()}


def _built_metadata(builder: Any, width: int, lengths: list[int], block_table: Any = None) -> Any:
    """Metadata for one step, with the TurboQuant fields from the real builder.

    The point of going through ``_build_backend_metadata`` rather than the
    hand-rolled ``_metadata`` double is that the buffers, the extent and the
    tiling fill then come from the code under test.

    ``block_table`` is a parameter because the runner's is a *persistent* device
    buffer -- ``self.input_batch.block_table[gid].get_device_tensor()`` sliced to
    ``num_reqs_padded`` (``model_runner_v1.py:3590``) -- so its address does not
    move between steps either, and a fixture that allocated a fresh one per step
    would be testing the fixture.
    """
    assert len(lengths) == width
    metadata = _metadata(width)
    if block_table is None:
        block_table = torch.zeros(width, MAX_BLOCKS, dtype=torch.int32)
    extra = builder._build_backend_metadata(
        types.SimpleNamespace(num_reqs=width),
        block_table=block_table,
        query_lens=torch.ones(width, dtype=torch.int32),
        seq_lens=torch.tensor(lengths, dtype=torch.int32),
        num_decodes=width,
        num_prefills=0,
    )
    for name, value in extra.items():
        setattr(metadata, name, value)
    metadata.block_tables = block_table
    # The quantity that genuinely varies between replays of one captured graph:
    # the padded extent is fixed by the capture size while the live request
    # count is whatever the scheduler sent. A launch that sliced by this instead
    # of by the padded extent is the capture bug class G11a exists to catch, so
    # the fixture has to carry it truthfully or the gate's scalar and shape arms
    # are vacuous.
    metadata.num_actual_tokens = sum(1 for length in lengths if length)
    return metadata


def test_g11a_a_replay_sees_one_address_one_shape_and_one_scalar_set(
    monkeypatch: pytest.MonkeyPatch, emulator: TurboQuantEmulator
) -> None:
    """The device-free half of G11, at a fixed capture extent.

    A captured graph records addresses, element types, extents, strides and the
    scalar arguments, then replays them. Anything in that set which varies per
    step is read stale on every replay after the first. Anything *outside* that
    set may vary freely, and must: the tiling descriptors and the context
    lengths are exactly the per-step state the host refreshes in place.

    The extent is held fixed on purpose. Shapes do follow the batch width in
    this decode -- ``query[:batch_size]`` -- and that is sound, because under
    capture the width *is* the padded capture size and does not move between
    replays of one graph. Asserting shape constancy across widths would be
    asserting something false and unnecessary; asserting it across steps at one
    width is the real invariant.
    """
    from vllm_ascend.attention.turboquant_config import TURBOQUANT_OP_BUILD_DECODE_TILING, TURBOQUANT_OP_FUSED_DECODE

    entry = OpRecorder(result=None)
    register_ops(
        monkeypatch,
        **{TURBOQUANT_OP_FUSED_DECODE: entry, TURBOQUANT_OP_BUILD_DECODE_TILING: OpRecorder()},
    )
    adapter = make_adapter(TurboQuantKernelStage.DECODE, value_layout=TurboQuantValueLayout.CHANNEL_MAJOR)
    impl = _impl(adapter, emulator, _layer(emulator))
    builder = _builder()
    width = 4
    query = torch.zeros(width, NUM_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    output = torch.zeros(width, NUM_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    # Persistent, like the runner's own three.
    block_table = torch.zeros(width, MAX_BLOCKS, dtype=torch.int32)

    profiles = []
    contents = []
    # Three steps at one capture extent: a short batch, a long one that crosses
    # nothing, and one with a dead row -- the shapes a single captured graph
    # would be replayed over.
    for lengths in ([64, 64, 64, 64], [4096, 2048, 192, 1], [128, 0, 0, 7]):
        metadata = _built_metadata(builder, width, lengths, block_table)
        impl._forward_decode(query, metadata, output)
        profiles.append(_launch_profile(entry))
        contents.append(metadata.turboquant_context_lens.clone())

    first = profiles[0]
    for step, profile in enumerate(profiles[1:], start=1):
        for name in _ARG:
            assert profile[name] == first[name], (
                f"step {step} changed {name!r} from {first[name]} to {profile[name]}. A replay "
                "re-executes against what capture recorded, so anything in this set that moves "
                "per step is read stale from the second replay onwards."
            )

    # And the gate must not be vacuously green: the live content really differed.
    assert not torch.equal(contents[0], contents[1]), "the three steps were not actually different"
    assert not torch.equal(contents[1], contents[2]), "the three steps were not actually different"


def test_g11a_the_per_step_state_lives_only_in_buffer_contents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The other side of G11a: the refresh is in place, so a replay sees it.

    If the builder published a *new* tensor per step instead of refreshing the
    one it owns, G11a above would still pass every address comparison on the
    arguments the decode happens to narrow -- so this asserts the mechanism
    directly: the published context-lens view is the same storage each step and
    its contents change.
    """
    from vllm_ascend.attention.turboquant_config import TURBOQUANT_OP_BUILD_DECODE_TILING

    register_ops(monkeypatch, **{TURBOQUANT_OP_BUILD_DECODE_TILING: OpRecorder()})
    builder = _builder()
    first = _built_metadata(builder, 2, [64, 128]).turboquant_context_lens
    before = first.clone()
    second = _built_metadata(builder, 2, [4096, 7]).turboquant_context_lens

    assert first.data_ptr() == second.data_ptr(), "the builder published a new tensor, not a refresh"
    assert second.tolist() == [4096, 7]
    assert not torch.equal(before, second), "the refresh did not reach the buffer"


# The complete launch ABI, frozen. Each entry is (kind, provenance) where
# provenance names where the value must come from -- a Tier-0 constant on the
# layer, a cache plane, a builder-owned buffer, or a configuration scalar with
# its value. The kernel sees nothing but this tuple, so if it is unchanged the
# CAModel goldens cannot have moved for any reason inside this change set.
_LAUNCH_ABI: tuple[tuple[str, str, Any], ...] = (
    ("query", "tensor", "step"),
    ("pi_signs", "tensor", "tier0"),
    ("rot_tables", "tensor", "tier0"),
    ("h16", "tensor", "tier0"),
    ("gate", "none", None),
    ("key_cache", "tensor", "cache"),
    ("value_cache", "tensor", "cache"),
    ("scale_cache", "tensor", "cache"),
    ("block_tables", "tensor", "step"),
    ("context_lens", "tensor", "tier1"),
    ("tiling", "tensor", "tier1"),
    ("workspace", "tensor", "tier1"),
    ("query_rot", "tensor", "tier1"),
    ("output", "tensor", "step"),
    ("num_heads", "int", NUM_HEADS),
    ("num_kv_heads", "int", NUM_KV_HEADS),
    ("num_splits", "int", TURBOQUANT_DECODE_SPLITS),
    ("heads_per_task", "int", NUM_HEADS // NUM_KV_HEADS),
    ("output_stage", "int", TURBOQUANT_STAGE_UNROTATED),
    ("scale", "float", 0.125),
    ("inv_sqrt_len", "float", None),
    ("decode_unpack", "int", TURBOQUANT_DECODE_UNPACK),
    ("fused_context_limit", "int", TURBOQUANT_FUSED_CONTEXT_LIMIT),
)


def test_g9a_the_launch_abi_is_frozen(decode: dict[str, Any]) -> None:
    """The device-free half of G9: nothing the kernel sees has moved.

    G9 proper reruns the fused-decode goldens -- cases (a), (e), (k), (l) under
    ``kv4fp8`` -- on the CAModel, and that is the only way to know the kernel
    still computes the same thing. This gate removes the one class of reason it
    could fail inside a pure-Python change set: an argument that silently
    changed position, type or provenance.

    It is not the dispatch-seam test. That one checks the *order* against the
    C++ schema; this one checks each argument's **provenance** -- that
    ``rot_tables`` is the layer's cached codec pool and not a freshly built one,
    that the three scratch buffers come from the builder and not from the
    launch, that every scalar is a configuration constant with the value the
    kernel was tuned against.
    """
    _run_decode(decode)
    args = decode["entry"].calls[-1][0]
    metadata, impl, layer = decode["metadata"], decode["impl"], decode["impl"].layer
    emulator = impl.emulator

    tier0 = {
        "pi_signs": emulator.pi_signs,
        "rot_tables": layer._turboquant_codec_tables,
        "h16": layer._turboquant_h16,
    }
    tier1 = {
        "context_lens": metadata.turboquant_context_lens,
        "tiling": metadata.turboquant_tiling,
        "workspace": metadata.turboquant_workspace,
        "query_rot": metadata.turboquant_query_rot,
    }
    cache = {
        "key_cache": impl.key_cache,
        "value_cache": impl.value_cache,
        "scale_cache": impl.scale_cache,
    }

    assert len(args) == len(_LAUNCH_ABI)
    for index, (name, kind, provenance) in enumerate(_LAUNCH_ABI):
        assert _ARG[name] == index, f"{name} moved from position {index} to {_ARG[name]}"
        value = args[index]
        if kind == "none":
            assert value is None, f"{name} is no longer unused"
            continue
        if kind == "int":
            assert isinstance(value, int) and not isinstance(value, bool), f"{name} is not an int"
            assert value == provenance, f"{name} is {value}, not the configured {provenance}"
            continue
        if kind == "float":
            assert isinstance(value, float), f"{name} is not a float"
            if provenance is not None:
                assert value == provenance, f"{name} is {value}, not {provenance}"
            continue
        assert isinstance(value, torch.Tensor), f"{name} is not a tensor"
        if provenance == "tier0":
            assert value.data_ptr() == tier0[name].data_ptr(), (
                f"{name} is not the Tier-0 constant on the layer. A launch that rebuilds it "
                "allocates and recomputes once per layer per step."
            )
        elif provenance == "tier1":
            assert value.data_ptr() == tier1[name].data_ptr(), (
                f"{name} is not the builder-owned buffer the metadata published."
            )
        elif provenance == "cache":
            assert value.data_ptr() == cache[name].data_ptr(), f"{name} is not the layer's cache plane"
        else:
            assert value.shape[0] == len(metadata.seq_lens_list), f"{name} is not the step's extent"


def test_g9a_the_abi_table_covers_the_schema_exactly() -> None:
    """The table and the schema parse cannot drift apart silently."""
    assert tuple(name for name, _, _ in _LAUNCH_ABI) == tuple(_ARG), (
        "the frozen ABI table and the schema argument order disagree"
    )


# ---------------------------------------------------------------------------
# G8, restated
#
# G8 in the RFC compared the AIV tiling builder's output against
# ``build_decode_tiling`` word for word. Rung 5 is withdrawn, so there is no
# second producer to compare against -- which means G8's invariant is now the
# stronger one it was always standing in for: **``build_decode_tiling`` is the
# only thing that writes a descriptor.** Nothing else may reproduce any part of
# its arithmetic, because a second implementation that agreed on the cases
# anyone tested and disagreed elsewhere is exactly the failure G8 was built to
# catch, and now there is no oracle to catch it with.
#
# The arithmetic itself is gated in C++, device-free, by
# ``tests/ut/ops/turboquant/common/decode_tiling_gate.hpp`` -- the dispatch
# odometer and the descriptors against an explicit page walk, over a uniform
# grid and a ragged one including zero-length rows. This file holds the Python
# half: that Python contributes nothing to it.
# ---------------------------------------------------------------------------

# Every field of TurboQuantDecodeTilingData whose value is a function of a
# context length. If one of these names is computed in Python, there are two
# producers.
_DESCRIPTOR_FIELDS = (
    "num_tiles",
    "tail_rows",
    "regular_tiles",
    "block_start_idx",
    "blocks_in_split",
    "tile_origin",
)


def test_g8_python_reproduces_none_of_the_tiling_arithmetic() -> None:
    """One producer of the descriptors, and it is not this module.

    The Python side sizes the buffer and hands the operator a host view of the
    context lengths. It must not compute a tile count, a tail, a page span or a
    fuse decision: ``build_decode_tiling`` is the authority and a second
    implementation of it could only ever drift.

    Sizing is the deliberate exception and is kept honest a different way: the
    Python upper bound is gated against the C++ ``decode_tiling_words`` by G6,
    and the operator re-derives the exact extent itself and checks the buffer
    with ``>=``.
    """
    import tokenize

    from vllm_ascend.attention import turboquant_metadata, turboquant_ops, turboquant_v1

    # Identifiers only. Dropping STRING and COMMENT tokens is the whole point:
    # this module *documents* these field names extensively and must keep doing
    # so, while naming one in code is the defect.
    identifiers = set()
    for module in (turboquant_v1, turboquant_ops, turboquant_metadata):
        with open(module.__file__, encoding="utf-8") as handle:
            identifiers.update(
                token.string for token in tokenize.generate_tokens(handle.readline) if token.type == tokenize.NAME
            )
    for field in _DESCRIPTOR_FIELDS:
        assert field not in identifiers, (
            f"turboquant_v1.py names {field!r} in code. That is a descriptor field "
            "build_decode_tiling owns; computing it here makes two producers of the tiling and "
            "removes the only oracle there is."
        )
    # The explicit threshold may be forwarded to the builder/launch. Python
    # must still leave every per-token fuse decision to C++ and the device.
    for module in (turboquant_v1, turboquant_ops, turboquant_metadata):
        with open(module.__file__, encoding="utf-8") as handle:
            tree = ast.parse(handle.read())
        parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id == "fused_context_limit":
                parent = parents[node]
                assert isinstance(parent, (ast.Call, ast.keyword)), (
                    "Python may only forward fused_context_limit; the per-token fuse decision belongs to C++"
                )


def test_g8_the_tiling_buffer_is_filled_by_the_operator_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """The buffer the builder owns is written by exactly one call.

    Not ``zero_``, not ``copy_``, not a scatter from Python: one call to
    ``npu_turboquant_build_decode_tiling``, whose body is
    ``build_decode_tiling`` plus a host-to-device copy. Anything else writing
    the buffer is a second producer by another name.
    """
    from vllm_ascend.attention.turboquant_config import TURBOQUANT_OP_BUILD_DECODE_TILING

    entry = OpRecorder()
    register_ops(monkeypatch, **{TURBOQUANT_OP_BUILD_DECODE_TILING: entry})
    builder = _builder()
    tiling = builder._tiling
    # Dirtied first, and with a value the buffer never holds naturally. A fresh
    # buffer is all zeros, so against a zero baseline a Python ``zero_()`` of it
    # is invisible -- the first run of this gate let exactly that probe through.
    tiling.fill_(0x5A5A)
    before = tiling.clone()

    builder._build_backend_metadata(
        types.SimpleNamespace(num_reqs=2),
        block_table=torch.zeros(2, MAX_BLOCKS, dtype=torch.int32),
        query_lens=torch.ones(2, dtype=torch.int32),
        seq_lens=torch.tensor([64, 4096], dtype=torch.int32),
        num_decodes=2,
        num_prefills=0,
    )

    assert len(entry.calls) == 1, f"the tiling was filled {len(entry.calls)} times, not once"
    assert entry.args[1] is tiling, "the operator was handed something other than the owned buffer"
    # The recorder does not write, so the buffer being untouched after a full
    # metadata build is the proof: Python wrote nothing into it, and the only
    # code that ever will is the operator body, which is build_decode_tiling
    # plus one host-to-device copy. The context-lens buffer, by contrast, *is*
    # written here -- the builder stages the zero-padded lengths and uploads
    # them -- so a blanket "no in-place writes" assertion would be false.
    assert torch.equal(tiling, before), (
        "something other than the operator wrote the tiling buffer: "
        "the only writer may be build_decode_tiling, through the op."
    )


# ---------------------------------------------------------------------------
# C5 as a class, not a one-off
#
# The defect C5 fixed -- a persistent, *unpinned* host buffer copied
# ``non_blocking=True`` and rewritten on the next step -- is a shape, and the
# shape is everywhere. An AST sweep of ``vllm_ascend`` finds 179 explicit
# ``non_blocking`` sites, 61 of which are a host buffer reached through an
# attribute with no pinning anywhere in the source expression. Almost all are
# the engine's own staging (``self.positions_cpu``, ``self.temperature_cpu``,
# ``self.optimistic_seq_lens_cpu``, ...), so this is the house pattern rather
# than a TurboQuant defect, and changing 61 of them is not something that can
# be justified or verified from here.
#
# What this gate does is narrow and keepable: the TurboQuant surface may not
# regress to a literal. Every ``non_blocking`` it passes must be derived from
# whether the staging is actually pinned, so the two can never disagree.
# ---------------------------------------------------------------------------


def test_c5_the_turboquant_surface_passes_no_literal_non_blocking() -> None:
    """``non_blocking`` follows the pinning, by construction, in this module.

    A literal ``True`` is the defect: out of pageable memory the runtime bounces
    the copy through a staging buffer of its own and returns before the source
    is free, so the caller that rewrites it next step tears the upload. A
    literal ``False`` is merely slow, but it is also a claim about the staging
    that nothing checks. Both are refused here; the flag must be an expression.
    """
    import ast
    import pathlib

    from vllm_ascend.attention import turboquant_metadata, turboquant_ops, turboquant_v1

    tree = ast.parse(
        "\n".join(
            pathlib.Path(module.__file__).read_text(encoding="utf-8")
            for module in (turboquant_v1, turboquant_ops, turboquant_metadata)
        )
    )
    literals = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        for keyword in node.keywords:
            if keyword.arg == "non_blocking" and isinstance(keyword.value, ast.Constant):
                literals.append((node.lineno, keyword.value.value))

    assert literals == [], (
        f"turboquant_v1.py passes a literal non_blocking at {literals}. The flag has to be "
        "derived from whether the staging is pinned -- a non-blocking copy out of pageable "
        "memory is neither fast nor safe, and a blocking copy out of pinned memory is a claim "
        "nothing checks."
    )


def test_c5_the_staging_ring_has_a_device_slot_per_host_slot() -> None:
    """Each host slot covers one persistent, stream-ordered device buffer.

    Ring depth alone does not protect host writes. Completion events separately
    govern whether a host slot can be reused for another asynchronous upload.
    """
    builder = _builder()
    assert len(builder._context_lens_host_ring) == TURBOQUANT_STAGING_SLOTS
    assert isinstance(builder._context_lens, torch.Tensor), "the device side is one buffer, not a ring"
    assert all(slot.shape == builder._context_lens.shape for slot in builder._context_lens_host_ring), (
        "every staging slot must cover the whole device buffer"
    )


@pytest.mark.parametrize(
    "stages", ["none", "decode", "scatter", "decode,scatter", "reshape_and_cache,scatter,decode", "all"]
)
@pytest.mark.parametrize("missing", [None, "scatter", "decode", "tiling", "capacity"])
def test_full_decode_capture_requires_enabled_and_registered_kernels(monkeypatch, stages, missing):
    from vllm.v1.attention.backend import AttentionCGSupport

    from vllm_ascend.attention import turboquant_ops
    from vllm_ascend.attention import turboquant_v1 as tq

    operators = {
        "scatter": tq.TURBOQUANT_OP_RESHAPE_SCATTER,
        "decode": tq.TURBOQUANT_OP_FUSED_DECODE,
        "tiling": tq.TURBOQUANT_OP_BUILD_DECODE_TILING,
        "capacity": TURBOQUANT_OP_AIC_CAPACITY,
    }
    monkeypatch.setenv(tq.TURBOQUANT_STAGES_ENV, stages)
    monkeypatch.setenv(tq.TURBOQUANT_NAMESPACE_ENV, "capture_test_ops")
    monkeypatch.setattr(turboquant_ops, "load_turboquant_extension", lambda: True)
    checked = []

    def registered(namespace, name):
        checked.append(namespace)
        return name != operators.get(missing)

    monkeypatch.setattr(turboquant_ops, "_is_op_registered", registered)
    supported = stages in ("decode,scatter", "reshape_and_cache,scatter,decode", "all") and missing is None
    assert tq.turboquant_decode_graph_supported() is supported
    expected = AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE if supported else AttentionCGSupport.NEVER
    assert tq.AscendTurboQuantBackend.get_builder_cls().get_cudagraph_support(None, None) == expected
    assert all(namespace == "capture_test_ops" for namespace in checked)


def test_tiling_uses_the_selected_operator_namespace(monkeypatch):
    from vllm_ascend.attention import turboquant_v1 as tq

    builder = _builder()
    builder._ops_namespace = "capture_test_ops"
    tiling = OpRecorder()
    monkeypatch.setattr(
        torch,
        "ops",
        types.SimpleNamespace(capture_test_ops=types.SimpleNamespace(**{tq.TURBOQUANT_OP_BUILD_DECODE_TILING: tiling})),
    )
    builder._refresh_tiling(torch.tensor([64, 128], dtype=torch.int32), BATCH)
    assert tiling.args[1] is builder._tiling


@pytest.mark.parametrize("slots,live", [(BATCH - 1, BATCH), (BATCH, BATCH + 1), (BATCH, -1)])
def test_decode_metadata_rejects_incomplete_slot_extents(slots, live):
    from vllm_ascend.attention import turboquant_v1 as tq

    with pytest.raises(RuntimeError, match="capture extent"):
        _builder()._build_backend_metadata(
            types.SimpleNamespace(
                num_reqs=BATCH,
                num_actual_tokens=live,
                slot_mapping=torch.zeros(slots, dtype=torch.int64),
                attn_state=tq.AscendAttentionState.DecodeOnly,
            ),
            block_table=torch.zeros(BATCH, MAX_BLOCKS, dtype=torch.int32),
            query_lens=torch.ones(BATCH, dtype=torch.int32),
            seq_lens=torch.tensor([64, 128], dtype=torch.int32),
            num_decodes=BATCH,
            num_prefills=0,
        )


@pytest.mark.parametrize("block_size,num_heads,num_kv_heads", [(128, NUM_HEADS, NUM_KV_HEADS), (1024, 24, 4)])
def test_capture_ingress_and_decode_reuse_prepared_padded_buffers(
    monkeypatch, emulator, block_size, num_heads, num_kv_heads
):
    """Direct native-page launch contract; allocator expansion is checked above."""
    from vllm.v1.attention.backend import AttentionType

    from vllm_ascend.attention import turboquant_v1 as tq

    scatter, decode, tiling, prefill = OpRecorder(), OpRecorder(), OpRecorder(), OpRecorder()
    register_ops(
        monkeypatch,
        **{
            tq.TURBOQUANT_OP_RESHAPE_SCATTER: scatter,
            tq.TURBOQUANT_OP_FUSED_DECODE: decode,
            tq.TURBOQUANT_OP_BUILD_DECODE_TILING: tiling,
            tq.TURBOQUANT_OP_RESHAPE_AND_CACHE: prefill,
        },
    )
    monkeypatch.setattr(tq, "_stream_is_capturing", lambda: False)
    adapter = TurboQuantOpsAdapter(
        TurboQuantOpsConfig(
            kernel_stages=frozenset(
                (TurboQuantKernelStage.RESHAPE_AND_CACHE, TurboQuantKernelStage.SCATTER, TurboQuantKernelStage.DECODE)
            ),
            quant_mode=1,
        )
    )
    impl = _impl(adapter, emulator, _layer(emulator))
    impl.num_heads = num_heads
    impl.num_kv_heads = num_kv_heads
    impl.key_cache, impl.value_cache, impl.scale_cache = make_cache(
        NUM_BLOCKS, block_size, num_kv_heads, HEAD_SIZE, decode=True
    )
    impl.attn_type = AttentionType.DECODER
    impl.kv_sharing_target_layer_name = None
    builder = make_metadata_builder(BATCH, num_heads, num_kv_heads, HEAD_SIZE, block_size, MAX_BLOCKS)
    query = torch.zeros(BATCH, num_heads, HEAD_SIZE, dtype=torch.bfloat16)
    key = torch.zeros(BATCH, num_kv_heads, HEAD_SIZE, dtype=torch.bfloat16)
    value = torch.zeros_like(key)
    output = torch.zeros_like(query)
    caches = (impl.key_cache, impl.value_cache, impl.scale_cache)
    source_slots = torch.zeros(BATCH, dtype=torch.int64)
    block_table = torch.tensor([[0, 2], [1, 3]], dtype=torch.int32)
    profiles = []
    for live, lengths, slots in (
        (BATCH, [16, 16], [15, block_size + 15]),
        (1, [17, 0], [16, 7]),
        (BATCH, [block_size + 1, 18], [2 * block_size, block_size + 17]),
    ):
        source_slots.copy_(torch.tensor(slots))
        metadata = _metadata()
        metadata.attn_state = tq.AscendAttentionState.DecodeOnly
        metadata.num_actual_tokens = live
        extra = builder._build_backend_metadata(
            types.SimpleNamespace(
                num_reqs=live,
                num_actual_tokens=live,
                slot_mapping=source_slots,
                attn_state=metadata.attn_state,
            ),
            block_table=block_table,
            query_lens=torch.ones(BATCH, dtype=torch.int32),
            seq_lens=torch.tensor(lengths, dtype=torch.int32),
            num_decodes=live,
            num_prefills=0,
        )
        metadata.__dict__.update(extra)
        metadata.block_tables = block_table
        assert len(tiling.calls) == len(profiles) + 1
        assert tiling.calls[-1][0][5] == block_size
        assert metadata.turboquant_slot_mapping.tolist() == slots[:live] + [-1] * (BATCH - live)
        # Poison all host mirrors, including the one the old ingress phase
        # selector read. Neither launch may rebuild metadata during capture.
        log = []
        for field in _HOST_FIELDS:
            setattr(metadata, field, _HostFieldPoison(field, log))
        watcher = _LaunchWatcher()
        monkeypatch.setattr(tq, "_stream_is_capturing", lambda: True)
        with watcher:
            impl.reshape_and_cache(query, key, value, caches, metadata, output)
            impl._forward_decode(query, metadata, output)
        monkeypatch.setattr(tq, "_stream_is_capturing", lambda: False)
        assert not log
        assert not set(watcher.names) - _ALLOWED
        assert len(tiling.calls) == len(profiles) + 1
        assert scatter.calls[-1][0][0].shape[0] == BATCH
        assert not prefill.calls
        assert decode.calls[-1][0][_ARG["heads_per_task"]] == num_heads // num_kv_heads
        assert decode.calls[-1][0][_ARG["decode_unpack"]] == 3
        profiles.append((_launch_profile(decode), _arg_shape(scatter.calls[-1][0][5])))
    assert profiles[0] == profiles[1] == profiles[2]


@pytest.mark.parametrize(
    "state,kernels,warmed,prepared",
    [
        ("ChunkedPrefill", True, True, True),
        ("DecodeOnly", False, True, True),
        ("DecodeOnly", True, False, True),
        ("DecodeOnly", True, True, False),
    ],
)
def test_full_capture_rejects_uncapturable_forward_before_launch(monkeypatch, state, kernels, warmed, prepared):
    from vllm_ascend.attention import turboquant_v1 as tq

    impl = object.__new__(AscendTurboQuantBackendImpl)
    impl.adapter = types.SimpleNamespace(has_kernel=lambda name: kernels)
    impl.emulator = object() if warmed else None
    metadata = types.SimpleNamespace(
        attn_state=getattr(tq.AscendAttentionState, state), turboquant_slot_mapping=object() if prepared else None
    )
    monkeypatch.setattr(tq, "_stream_is_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="TurboQuant"):
        impl.forward(None, None, None, None, (), metadata)
