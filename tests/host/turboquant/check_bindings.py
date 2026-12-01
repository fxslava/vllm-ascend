# SPDX-License-Identifier: Apache-2.0
"""Compile and exercise CPU/Meta bindings with throwing device dependencies."""

from __future__ import annotations

import importlib.abc
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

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
    headers = ("turboquant_launch.h", "e8_decode.hpp", "e8_component.hpp")
    stubs = [
        "#include <stdexcept>",
        "#include <acl/acl.h>",
        "#include <torch_npu/csrc/core/npu/NPUStream.h>",
        *(f'#include "csrc/attention/turboquant/common/{header}"' for header in headers),
        "void* c10_npu::HostSyntaxStream::stream() const { return reinterpret_cast<void*>(1); }",
        "c10_npu::HostSyntaxStream c10_npu::getCurrentNPUStream(std::int8_t) { return {}; }",
        'int aclGetDeviceCapability(int, int, std::int64_t*) { throw std::runtime_error("NPU trap"); }',
        "aclError aclrtGetDeviceInfo(std::uint32_t, aclrtDevAttr kind, std::int64_t* value) "
        "{ *value = kind == ACL_DEV_ATTR_AICORE_CORE_NUM ? 32 : 64; return ACL_SUCCESS; }",
        "aclError aclrtGetDeviceResLimit(std::int32_t, aclrtDevResLimitType kind, std::uint32_t* value) "
        "{ *value = kind == ACL_RT_DEV_RES_CUBE_CORE ? 32 : 64; return ACL_SUCCESS; }",
        "aclError aclrtGetResInCurrentThread(aclrtDevResLimitType kind, std::uint32_t* value) "
        "{ *value = kind == ACL_RT_DEV_RES_CUBE_CORE ? 30 : 60; return ACL_SUCCESS; }",
        "aclError aclrtGetStreamResLimit(aclrtStream, aclrtDevResLimitType kind, std::uint32_t* value) "
        "{ *value = kind == ACL_RT_DEV_RES_CUBE_CORE ? 28 : 56; return ACL_SUCCESS; }",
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
        check_packet_dispatch(torch)
    assert not any(name == "torch_npu" or name.startswith("torch_npu.") for name in sys.modules)
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "syntax_translation_units": len(sources) + 1,
                "packet_meta_fake_fullgraph": "PASS",
                "capacity_quotas_and_tiling": "PASS",
                "device_launches": 0,
            }
        )
    )


if __name__ == "__main__":
    run()
