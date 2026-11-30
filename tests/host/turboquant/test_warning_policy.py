# SPDX-License-Identifier: Apache-2.0
"""Exercise warning boundaries using the production CMake compiler commands."""

import importlib.util
import json
import shlex
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

ROOT = next(path for path in Path(__file__).resolve().parents if (path / "CMakeLists.txt").is_file())
SDK = Path("/usr/local/Ascend/cann-9.2.1")
CORE = (ROOT / "cmake/CannToolchain.cmake").is_file()
ASC_TARGETS = (
    ("tq_e8_reader", "tq_e8_dequant", "tq_decode_npu")
    if CORE
    else ("vllm_ascend_turboquant", "vllm_ascend_turboquant_e8")
)
pytestmark = pytest.mark.skipif(not SDK.is_dir() or not shutil.which("cmake"), reason="requires CANN 9.2.1 and CMake")


@pytest.fixture(scope="module")
def compiler_commands(tmp_path_factory):
    build = tmp_path_factory.mktemp("warning-policy-cmake")
    command = [
        "cmake",
        "-S",
        str(ROOT),
        "-B",
        str(build),
        "-G",
        "Unix Makefiles",
        f"-DASCEND_HOME_PATH={SDK}",
        "-DSOC_VERSION=dav-3510",
        "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
    ]
    if CORE:
        command += ["-DTQ_BUILD_KERNELS=ON", "-DTQ_BUILD_E8_KERNELS=ON", "-DRUN_MODE=npu"]
    else:
        npu = importlib.util.find_spec("torch_npu")
        assert npu and npu.submodule_search_locations
        pybind = subprocess.check_output([sys.executable, "-m", "pybind11", "--cmakedir"], text=True).strip()
        command += [
            f"-DPYTHON_EXECUTABLE={sys.executable}",
            f"-DPYTHON_INCLUDE_PATH={sysconfig.get_path('include')}",
            f"-DTORCH_NPU_PATH={next(iter(npu.submodule_search_locations))}",
            f"-DCMAKE_PREFIX_PATH={pybind}",
        ]
    configured = subprocess.run(command, capture_output=True, text=True)
    assert configured.returncode == 0, configured.stdout + configured.stderr
    commands = {}
    for target in ASC_TARGETS:
        (flags_file,) = build.glob(f"**/CMakeFiles/{target}.dir/flags.make")
        values = dict(line.split(" = ", 1) for line in flags_file.read_text().splitlines() if " = " in line)
        common = [
            str(SDK / "bin/bisheng"),
            "-x",
            "asc",
            *shlex.split(values["ASC_DEFINES"]),
            *shlex.split(values["ASC_INCLUDES"]),
        ]
        base, host, device = [], [], []
        selected = base
        for flag in shlex.split(values["ASC_FLAGS"]):
            if flag == "-Xaicore-start":
                selected = device
            elif flag == "-Xhost-start":
                selected = host
            elif flag in ("-Xaicore-end", "-Xhost-end"):
                selected = base
            else:
                selected.append(flag)
        commands[target] = {"host": [*common, *base, *host], "device": [*common, *base, *device]}
    if not CORE:
        for entry in json.loads((build / "compile_commands.json").read_text()):
            source = Path(entry["file"])
            if "turboquant" in source.parts and source.name in {
                "torch_bindings.cpp",
                "torch_ingress.cpp",
                "torch_decode.cpp",
                "turboquant_tiling.cpp",
            }:
                flags = shlex.split(entry["command"])
                output = flags.index("-o")
                del flags[output : output + 2]
                flags.remove("-c")
                flags.remove(entry["file"])
                commands[source.name] = {"cxx": flags}
    return commands


CASES = tuple((target, role) for target in ASC_TARGETS for role in ("host", "device")) + (
    ()
    if CORE
    else tuple(
        (name, "cxx")
        for name in ("torch_bindings.cpp", "torch_ingress.cpp", "torch_decode.cpp", "turboquant_tiling.cpp")
    )
)


@pytest.mark.parametrize(("target", "role"), CASES)
@pytest.mark.parametrize("unused", (False, True), ids=("sdk-is-system", "owned-header-is-strict"))
def test_warning_boundary(compiler_commands, tmp_path, target, role, unused):
    header = tmp_path / "owned_warning.hpp"
    annotation = "__aicore__ " if role == "device" else ""
    body = "" if unused else "(void)value;"
    header.write_text(f"{annotation}inline void owned_warning(int value) {{ {body} }}\n")
    source = tmp_path / "warning_probe.cpp"
    sdk_header = "acl/acl.h" if role == "cxx" else "kernel_operator.h"
    source.write_text(f'#include <{sdk_header}>\n#include "owned_warning.hpp"\n')
    command = [*compiler_commands[target][role], "-fsyntax-only"]
    if role != "cxx":
        command.append("--cce-host-only" if role == "host" else "--cce-aicore-only")
    checked = subprocess.run([*command, str(source)], capture_output=True, text=True)
    diagnostics = checked.stdout + checked.stderr
    if unused:
        assert checked.returncode != 0, f"{target}/{role}: owned warning did not fail the compiler"
        assert "owned_warning.hpp" in diagnostics and "-Werror" in diagnostics, diagnostics
    else:
        assert checked.returncode == 0, diagnostics
        assert "warning:" not in diagnostics, diagnostics
