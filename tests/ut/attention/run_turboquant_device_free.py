# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the device-free TurboQuant tests on a host with no NPU and no vllm.

    python tests/ut/attention/run_turboquant_device_free.py

Pass extra pytest arguments after the script name. This release suite covers
the Python reference and V2 contracts. Native source-schema tests live with
the kernel sources in the original checkout.

Where vllm is installed this script refuses to run and tells you to use pytest
directly, so it can never shadow a real run.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent

# Device-free by construction: no torch_npu call, no CANN, no NPU. Anything
# added here must hold to that, or it will fail only on the hosts this script
# exists for. test_turboquant_live_write_npu.py is deliberately absent: it is
# the live writer gate and needs real hardware.
DEVICE_FREE_TESTS = (
    "test_turboquant_op_schemas.py",
    "test_turboquant_swa_sink_ownership.py",
    "test_turboquant_v2_runtime.py",
    "test_swa_sink_prefill.py",
    "test_turboquant_resolution.py",
    "test_turboquant_precision.py",
    "test_prefill_piecewise_graph.py",
    "test_turboquant_capacity_plan.py",
    "test_turboquant_hybrid_config.py",
    "test_turboquant_hybrid_metadata.py",
    "test_turboquant_hybrid_qwen.py",
    "test_turboquant_e8.py",
    "test_turboquant_e8_standalone.py",
    "test_turboquant_capture_contract.py",
    "test_turboquant_host_graph.py",
    "test_turboquant_dispatch_seam.py",
    "test_turboquant_strip_cache.py",
    "test_turboquant_codec.py",
    "test_turboquant_completion_probe.py",
    "test_turboquant_kernel_cache_layout.py",
    "test_turboquant_layout.py",
    "test_turboquant_nz_cache.py",
    "test_turboquant_profile.py",
    "test_turboquant_host_staging.py",
    "test_turboquant_digital_twin.py",
    "test_turboquant_block_moves.py",
    "test_turboquant_live_write_contract.py",
)


def main(argv: list[str]) -> int:
    sys.path.insert(0, str(HERE.parents[2]))
    sys.path.insert(0, str(HERE))

    import stub_vllm

    if stub_vllm.vllm_is_importable():
        print(
            "vllm is importable here, so this script is not what you want. Run the "
            "tests directly:\n\n"
            f"    pytest {' '.join(f'tests/ut/attention/{name}' for name in DEVICE_FREE_TESTS)}\n",
            file=sys.stderr,
        )
        return 2

    stub_vllm.install()
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--tq-bindings", type=pathlib.Path, help="Read schemas from an external torch_bindings.cpp")
    options, argv = parser.parse_known_args(argv)
    if options.tq_bindings is not None:
        from tests.ut.attention import test_turboquant_op_schemas

        test_turboquant_op_schemas.BINDINGS = options.tq_bindings.resolve(strict=True)

    class SchemaSource:
        def pytest_collection_modifyitems(self, items):
            # Importlib collection can load the same file under a second module name.
            if options.tq_bindings is not None:
                for item in items:
                    if item.path.name == "test_turboquant_op_schemas.py":
                        item.module.BINDINGS = test_turboquant_op_schemas.BINDINGS

    import pytest

    # --noconftest: tests/ut/conftest.py calls adapt_patch(), which imports the
    # vllm_ascend patch tree and from there vllm itself. None of these six files
    # uses a fixture from it. --import-mode=importlib keeps the test modules out
    # of the way of the stubbed `vllm_ascend` package tree in sys.modules.
    return pytest.main(
        [
            "--noconftest",
            "--import-mode=importlib",
            "-p",
            "no:cacheprovider",
            *(str(HERE / name) for name in DEVICE_FREE_TESTS),
            *argv,
        ],
        plugins=[SchemaSource()],
    )


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
