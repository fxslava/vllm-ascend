# SPDX-License-Identifier: Apache-2.0
"""Compile and exercise CPU/Meta bindings with throwing device dependencies."""

from __future__ import annotations

import ctypes
import importlib.abc
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import regex as re

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
TQ = ROOT / "csrc/attention/turboquant"


class BlockDeviceImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        forbidden = ("torch_npu", "vllm_ascend.vllm_ascend_C")
        if any(fullname == name or fullname.startswith(name + ".") for name in forbidden):
            raise ImportError(f"Host binding checks block importing {fullname}")
        return None


def write_traps(path: Path) -> None:
    headers = ("turboquant_launch.h", "e8_decode.hpp", "e8_component.hpp", "e8_serving.hpp")
    stubs = [
        "#include <stdexcept>",
        "#include <cstdint>",
        "#include <acl/acl.h>",
        "#include <torch_npu/csrc/core/npu/NPUStream.h>",
        *(f'#include "csrc/attention/turboquant/common/{header}"' for header in headers),
        "namespace { struct ResourceFixture { std::uint32_t thread_cube = 30, thread_vector = 60; "
        "std::uintptr_t stream = 1; std::uint32_t stream_cube = 28, stream_vector = 56; }; "
        "ResourceFixture& resources() { static thread_local ResourceFixture value; return value; } }",
        'extern "C" void tq_set_resource_fixture(std::uint32_t thread_cube, std::uint32_t thread_vector, '
        "std::uintptr_t stream, std::uint32_t stream_cube, std::uint32_t stream_vector) "
        "{ resources() = {thread_cube, thread_vector, stream, stream_cube, stream_vector}; }",
        "void* c10_npu::HostSyntaxStream::stream() const { return reinterpret_cast<void*>(resources().stream); }",
        "c10_npu::HostSyntaxStream c10_npu::getCurrentNPUStream(std::int8_t) { return {}; }",
        'int aclGetDeviceCapability(int, int, std::int64_t*) { throw std::runtime_error("NPU trap"); }',
        "aclError aclrtGetDeviceInfo(std::uint32_t, aclrtDevAttr kind, std::int64_t* value) "
        "{ *value = kind == ACL_DEV_ATTR_AICORE_CORE_NUM ? 32 : 64; return ACL_SUCCESS; }",
        "aclError aclrtGetDeviceResLimit(std::int32_t, aclrtDevResLimitType kind, std::uint32_t* value) "
        "{ *value = kind == ACL_RT_DEV_RES_CUBE_CORE ? 32 : 64; return ACL_SUCCESS; }",
        "aclError aclrtGetResInCurrentThread(aclrtDevResLimitType kind, std::uint32_t* value) "
        "{ *value = kind == ACL_RT_DEV_RES_CUBE_CORE ? resources().thread_cube : resources().thread_vector; "
        "return ACL_SUCCESS; }",
        "aclError aclrtGetStreamResLimit(aclrtStream stream, aclrtDevResLimitType kind, std::uint32_t* value) "
        "{ if (reinterpret_cast<std::uintptr_t>(stream) != resources().stream) "
        'throw std::runtime_error("wrong resource stream"); '
        "*value = kind == ACL_RT_DEV_RES_CUBE_CORE ? resources().stream_cube : resources().stream_vector; "
        "return ACL_SUCCESS; }",
    ]
    for header in headers:
        declarations = (TQ / "common" / header).read_text()
        for name, args in re.findall(r"\bvoid\s+((?:launch_|turboquant_mm_)\w+)\s*\(([^;]+)\)\s*;", declarations):
            params = ", ".join(re.sub(r"\b\w+\s*$", "", part.strip()) for part in args.split(","))
            symbol = f"vllm_ascend::{name}" if name.startswith("turboquant_mm_") else f'extern "C" void {name}'
            if name.startswith("turboquant_mm_"):
                symbol = f"void {symbol}"
            stubs.append(f'{symbol}({params}) {{ throw std::runtime_error("NPU trap"); }}')
    path.write_text("\n".join(stubs) + "\n")


def check_capacity_dispatch(torch) -> None:
    native = torch.ops.turboquant_ops
    assert native.npu_turboquant_aic_capacity(0) == 28
    assert native.npu_turboquant_aic_capacity(0) == 28
    try:
        native.npu_turboquant_aic_capacity(-1)
    except RuntimeError as error:
        assert "invalid device index" in str(error)
    else:
        raise AssertionError("negative device index reached the runtime query")
    for capacity in (28, 32, 36):
        for batch in (1, 4):
            for kv_heads in (4, 8):
                for block_size in (128, 1024):
                    splits = max(1, capacity // (batch * kv_heads))
                    grid = min(capacity, batch * kv_heads * splits)
                    words = batch * splits * 16 + grid * 8
                    lengths = torch.full((batch,), 16, dtype=torch.int32)
                    lengths[-1] = 0
                    tiling = torch.full((words + 8,), -1515870811, dtype=torch.int32)
                    native.npu_turboquant_build_decode_tiling(
                        lengths, tiling[:words], kv_heads * 6, kv_heads, 256, block_size, 1, splits, 6, 4096, capacity
                    )
                    assert (tiling[words:] == -1515870811).all()
                    descriptors = tiling[: batch * splits * 16].view(batch, splits, 16)
                    assert (descriptors[:, :, 7] == splits).all()
                    assert ((descriptors[:, :, 10] & 4) == 4).all()
                    assert ((descriptors[-1, :, 10] & 1) == 0).all()
                    dispatch = tiling[batch * splits * 16 : words].view(grid, 8)
                    starts = (dispatch[:, 0] * kv_heads + dispatch[:, 1]) * splits + dispatch[:, 2]
                    tasks = batch * kv_heads * splits
                    expected = torch.arange(grid) * (tasks // grid) + torch.arange(grid).clamp(max=tasks % grid)
                    assert torch.equal(starts, expected)
    try:
        native.npu_turboquant_build_decode_tiling(
            torch.tensor([16], dtype=torch.int32), torch.zeros(512, dtype=torch.int32), 24, 4, 256, 1024, 1, 7, 6
        )
    except RuntimeError as error:
        assert "explicit aic_core_count" in str(error)
    else:
        raise AssertionError("CPU tiling silently assumed a device capacity")


def check_public_capacity_transitions(torch, library: Path) -> None:
    fixture = ctypes.CDLL(str(library)).tq_set_resource_fixture
    fixture.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
    fixture.restype = None
    query = torch.ops.turboquant_ops.npu_turboquant_aic_capacity
    transitions = (
        ((32, 64, 1, 28, 56), 28),
        ((32, 64, 2, 32, 64), 32),
        ((32, 64, 1, 16, 32), 16),
        ((20, 40, 2, 32, 64), 20),
        ((32, 64, 2, 32, 55), 27),
        ((32, 64, 1, 32, 64), 32),
        ((32, 64, 2, 28, 56), 28),
    )
    for settings, expected in transitions:
        fixture(*settings)
        assert [query(0) for _ in range(3)] == [expected] * 3

    def sequential_thread():
        for settings, expected in reversed(transitions):
            fixture(*settings)
            assert query(0) == expected

    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(sequential_thread).result()
    fixture(32, 64, 1, 32, 64)
    assert query(0) == 32

    barrier = Barrier(4)

    def concurrent_thread(settings, expected):
        fixture(*settings)
        barrier.wait(timeout=10)
        assert [query(0) for _ in range(8)] == [expected] * 8

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(concurrent_thread, settings, expected) for settings, expected in transitions[:4]]
        for future in futures:
            future.result()
    assert query(0) == 32
    fixture(30, 60, 1, 28, 56)
    assert query(0) == 28


def check_packet_dispatch(torch) -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    schema_name = "turboquant_e8_ops::dequant_packet"
    schema = torch._C._get_schema(schema_name, "")
    assert [arg.name for arg in schema.arguments] == ["packets", "bf16", "int8"]
    assert schema.arguments[0].alias_info is None and not schema.returns
    bf16_alias, int8_alias = (arg.alias_info for arg in schema.arguments[1:])
    assert bf16_alias.is_write and int8_alias.is_write and bf16_alias.before_set.isdisjoint(int8_alias.before_set)
    for dispatch in ("Meta", "PrivateUse1"):
        assert torch._C._dispatch_has_kernel_for_dispatch_key(schema_name, dispatch)

    def operands(device):
        return (
            torch.empty((2, 4352), dtype=torch.uint8, device=device),
            torch.empty((2, 64, 256), dtype=torch.bfloat16, device=device),
            torch.empty((2, 64, 256), dtype=torch.int8, device=device),
        )

    op = torch.ops.turboquant_e8_ops.dequant_packet
    packets, bf16, int8 = operands("meta")
    assert op(packets, bf16, int8) is None
    for bad_packets, bad_bf16 in ((packets[:, :-1], bf16), (packets, bf16.transpose(1, 2))):
        try:
            op(bad_packets, bad_bf16, int8)
        except RuntimeError as error:
            assert "E8 packet" in str(error)
        else:
            raise AssertionError("malformed E8 packet dequantization reached dispatch")
    with FakeTensorMode():
        assert op(*operands("cpu")) is None

        def packet_decode(packets, bf16, int8):
            op(packets, bf16, int8)
            return bf16, int8

        compiled = torch.compile(packet_decode, backend="eager", fullgraph=True)
        fake_packets, fake_bf16, fake_int8 = operands("cpu")
        actual_bf16, actual_int8 = compiled(fake_packets, fake_bf16, fake_int8)
        assert actual_bf16 is fake_bf16 and actual_int8 is fake_int8
        placeholder = torch.empty(1)
        native = torch.ops.turboquant_ops
        for write, tensor_count in (
            (native.npu_turboquant_reshape_and_cache_a8, 8),
            (native.npu_turboquant_reshape_scatter_aiv, 7),
        ):
            try:
                write(*([placeholder] * tensor_count), 1.0, 2)
            except RuntimeError as error:
                assert "device E8 encoding is gated" in str(error)
            else:
                raise AssertionError("accepted an unverified device encoder")


def check_serving_dispatch(torch) -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    native = torch.ops.turboquant_e8_ops
    for name, outputs in (
        ("scatter", {"key_packets", "value_packets"}),
        ("decode", {"scratch", "output"}),
        ("decode_with_stats", {"scratch", "output", "stats"}),
    ):
        schema_name = f"turboquant_e8_ops::{name}"
        schema = torch._C._get_schema(schema_name, "")
        assert not schema.returns
        assert {arg.name for arg in schema.arguments if arg.alias_info and arg.alias_info.is_write} == outputs
        for dispatch in ("Meta", "PrivateUse1"):
            assert torch._C._dispatch_has_kernel_for_dispatch_key(schema_name, dispatch)

    for batch, heads, splits, cores in ((1, 24, 4, 28), (4, 16, 1, 28), (4, 32, 2, 32)):
        lanes = batch * 4
        groups = ((heads // 4) + 5) // 6
        tiles = (4 + splits - 1) // splits
        offsets = lanes * splits * 64
        query_start = offsets + lanes * splits * ((tiles + 3) // 4 * 4) * 8
        padded_output = query_start + lanes * groups * 16 * 256 * 4
        workspace = padded_output + lanes * groups * 6 * 256 * 2
        partial_bytes = 0 if splits == 1 else lanes * groups * 6 * splits * 272 * 4
        scratch_bytes = native.scratch_bytes(batch, heads, 4, 64, 4, splits, cores)
        assert scratch_bytes == workspace + partial_bytes

        def operands(device, *, batch=batch, heads=heads, scratch_bytes=scratch_bytes):
            return (
                torch.empty((batch, heads, 256), device=device),
                torch.empty((batch * 4 + 1, 1, 4, 4352), dtype=torch.uint8, device=device),
                torch.empty((batch * 4 + 1, 1, 4, 4352), dtype=torch.uint8, device=device),
                torch.empty((batch, 4), dtype=torch.int32, device=device),
                torch.empty(batch, dtype=torch.int32, device=device),
                torch.empty(scratch_bytes, dtype=torch.uint8, device=device),
                torch.empty((batch, heads, 256), dtype=torch.bfloat16, device=device),
            )

        meta = operands("meta")
        assert native.decode(*meta, 64, splits, cores, 0.0625) is None
        stats = torch.empty((batch, heads, 2), device="meta")
        extended = operands("meta", scratch_bytes=scratch_bytes + lanes * groups * 6 * 64)
        assert native.decode_with_stats(*extended, stats, 64, splits, cores, 0.0625) is None
        for inputs, invalid in ((meta, stats), (extended, stats.bfloat16()), (extended, stats[..., :1])):
            try:
                native.decode_with_stats(*inputs, invalid, 64, splits, cores, 0.0625)
            except RuntimeError:
                pass
            else:
                raise AssertionError("invalid stats or short scratch accepted")
        for index, replacement in ((4, meta[4][:-1]), (5, meta[5][:-1]), (6, meta[6].float())):
            malformed = list(meta)
            malformed[index] = replacement
            try:
                native.decode(*malformed, 64, splits, cores, 0.0625)
            except RuntimeError:
                pass
            else:
                raise AssertionError("malformed E8 serving operands reached dispatch")

        with FakeTensorMode():
            fake = operands("cpu")
            encoded = (
                torch.empty((2, batch, 4, 32), dtype=torch.uint16),
                torch.empty((2, batch, 4)),
                torch.empty(batch, dtype=torch.int64),
            )

            def decode(
                query,
                key,
                value,
                tables,
                lengths,
                scratch,
                output,
                labels,
                scales,
                slots,
                *,
                cores=cores,
                splits=splits,
            ):
                native.scatter(labels, scales, slots, key, value, 64, cores)
                native.decode(query, key, value, tables, lengths, scratch, output, 64, splits, cores, 0.0625)
                return output

            for dynamic in (False, None, True):
                with torch._dynamo.config.patch(recompile_limit=16):
                    assert (
                        torch.compile(decode, backend="eager", fullgraph=True, dynamic=dynamic)(*fake, *encoded)
                        is fake[-1]
                    )

    scatter = (
        torch.empty((2, 4, 4, 32), dtype=torch.uint16, device="meta"),
        torch.empty((2, 4, 4), device="meta"),
        torch.empty(4, dtype=torch.int64, device="meta"),
        torch.empty((5, 1, 4, 4352), dtype=torch.uint8, device="meta"),
        torch.empty((5, 1, 4, 4352), dtype=torch.uint8, device="meta"),
    )
    assert native.scatter(*scatter, 64, 28) is None
    try:
        native.scratch_bytes(4, 24, 4, 64, 4, 2, 28)
    except RuntimeError:
        pass
    else:
        raise AssertionError("E8 scratch query accepted split workers beyond C28")


def check_symbolic_serving_guards(torch) -> None:
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    native = torch.ops.turboquant_e8_ops
    symbolic = ShapeEnv().create_unbacked_symint()
    scratch_bytes = native.scratch_bytes(1, 24, 4, 64, 4, 1, 28)
    operands = [
        torch.empty((symbolic, 24, 256), device="meta"),
        torch.empty((5, 1, 4, 4352), dtype=torch.uint8, device="meta"),
        torch.empty((5, 1, 4, 4352), dtype=torch.uint8, device="meta"),
        torch.empty((symbolic, 4), dtype=torch.int32, device="meta"),
        torch.empty(symbolic, dtype=torch.int32, device="meta"),
        torch.empty(scratch_bytes, dtype=torch.uint8, device="meta"),
        torch.empty((symbolic, 24, 256), dtype=torch.bfloat16, device="meta"),
    ]
    assert native.decode(*operands, 64, 1, 28, 0.0625) is None
    for index, replacement in (
        (2, torch.empty((6, 1, 4, 4352), dtype=torch.uint8, device="meta")),
        (6, torch.empty((symbolic, 20, 256), dtype=torch.bfloat16, device="meta")),
        (1, torch.empty((5, 1, 5, 4352), dtype=torch.uint8, device="meta")),
    ):
        malformed = list(operands)
        malformed[index] = replacement
        try:
            native.decode(*malformed, 64, 1, 28, 0.0625)
        except RuntimeError:
            pass
        else:
            raise AssertionError("symbolic E8 decode accepted a definitely-invalid concrete extent")
    known_geometry = [
        torch.empty((4, 24, 256), device="meta"),
        operands[1],
        operands[2],
        torch.empty((4, 4), dtype=torch.int32, device="meta"),
        torch.empty(3, dtype=torch.int32, device="meta"),
        torch.empty(symbolic, dtype=torch.uint8, device="meta"),
        torch.empty((4, 24, 256), dtype=torch.bfloat16, device="meta"),
    ]
    for splits in (1, 2):
        try:
            native.decode(*known_geometry, 64, splits, 28, 0.0625)
        except RuntimeError:
            pass
        else:
            raise AssertionError("symbolic scratch bypassed concrete E8 token-count validation")
    known_geometry[4] = torch.empty(4, dtype=torch.int32, device="meta")
    try:
        native.decode(*known_geometry, 64, 2, 28, 0.0625)
    except RuntimeError:
        pass
    else:
        raise AssertionError("symbolic scratch bypassed concrete E8 split capacity validation")

    scatter = [
        torch.empty((2, 4, 4, 32), dtype=torch.uint16, device="meta"),
        torch.empty((2, 4, 4), device="meta"),
        torch.empty(4, dtype=torch.int64, device="meta"),
        torch.empty((symbolic, 1, 4, 4352), dtype=torch.uint8, device="meta"),
        torch.empty((symbolic, 1, 4, 4352), dtype=torch.uint8, device="meta"),
    ]
    assert native.scatter(*scatter, 64, 28) is None
    for index, replacement in (
        (1, torch.empty((2, 3, 4), device="meta")),
        (2, torch.empty(3, dtype=torch.int64, device="meta")),
        (0, torch.empty((2, 4, 3, 32), dtype=torch.uint16, device="meta")),
    ):
        malformed = list(scatter)
        malformed[index] = replacement
        try:
            native.scatter(*malformed, 64, 28)
        except RuntimeError:
            pass
        else:
            raise AssertionError("symbolic E8 scatter accepted a definitely-invalid concrete extent")


def run() -> None:
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    assert not any(name == "torch_npu" or name.startswith("torch_npu.") for name in sys.modules)
    sys.meta_path.insert(0, BlockDeviceImports())
    import torch

    torch_root = Path(torch.__file__).resolve().parent
    flags = [
        "g++",
        "-std=c++17",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-I",
        str(ROOT),
        "-I",
        str(HERE / "stubs"),
        "-isystem",
        str(torch_root / "include"),
        "-isystem",
        str(torch_root / "include/torch/csrc/api/include"),
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
    ]
    sources = [
        TQ / "bindings/torch_bindings.cpp",
        TQ / "bindings/torch_ingress.cpp",
        TQ / "bindings/torch_decode.cpp",
        TQ / "common/turboquant_tiling.cpp",
    ]
    for source in [*sources, HERE / "abi.cpp"]:
        subprocess.run([*flags, "-fsyntax-only", str(source)], check=True)
    with tempfile.TemporaryDirectory(prefix="tq-host-bindings-") as directory:
        capacity_test = Path(directory) / "capacity"
        subprocess.run([*flags, str(HERE / "capacity.cpp"), "-o", str(capacity_test)], check=True)
        subprocess.run([str(capacity_test)], check=True)
        traps = Path(directory) / "traps.cpp"
        write_traps(traps)
        library = Path(directory) / "bindings.so"
        subprocess.run(
            [
                *flags,
                "-fPIC",
                "-shared",
                *map(str, sources),
                str(traps),
                "-L",
                str(torch_root / "lib"),
                "-ltorch_cpu",
                "-ltorch",
                "-lc10",
                f"-Wl,-rpath,{torch_root / 'lib'}",
                "-Wl,--no-undefined",
                "-o",
                str(library),
            ],
            check=True,
        )
        torch.ops.load_library(str(library))
        check_capacity_dispatch(torch)
        check_public_capacity_transitions(torch, library)
        check_packet_dispatch(torch)
        check_serving_dispatch(torch)
        check_symbolic_serving_guards(torch)
    assert not any(name == "torch_npu" or name.startswith("torch_npu.") for name in sys.modules)
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "syntax_translation_units": len(sources) + 1,
                "packet_meta_fake_fullgraph": "PASS",
                "capacity_quotas_and_tiling": "PASS",
                "public_capacity_stream_thread_transitions": "PASS",
                "serving_meta_fake_fullgraph": "PASS",
                "symbolic_known_shape_guards": "PASS",
                "compiler_flags": flags,
                "soc_version": os.environ.get("SOC_VERSION"),
                "device_launches": 0,
            }
        )
    )


if __name__ == "__main__":
    run()
