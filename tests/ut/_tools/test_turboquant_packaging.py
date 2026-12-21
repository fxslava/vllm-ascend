"""Exercise editable native output selection without compiling device code."""

import runpy
import sys
from pathlib import Path
from unittest.mock import patch

from setuptools import Distribution

ROOT = Path(__file__).resolve().parents[3]


def test_editable_native_outputs_follow_install_manifest(tmp_path, monkeypatch):
    monkeypatch.setenv("SOC_VERSION", "Ascend950PR_9599")
    monkeypatch.delenv("COMPILE_CUSTOM_KERNELS", raising=False)
    monkeypatch.chdir(ROOT)
    with (
        patch.dict(sys.modules),
        patch("setuptools.setup") as setup,
        patch("setuptools_scm.get_version", return_value="0.0.0"),
    ):
        module = runpy.run_path(str(ROOT / "setup.py"))
    kwargs = setup.call_args.kwargs
    assert module["envs"].SOC_VERSION == "ascend950pr_9599"
    assert [ext.name for ext in kwargs["ext_modules"]] == ["vllm_ascend.vllm_ascend_C"]
    dist = Distribution({"ext_modules": kwargs["ext_modules"], "cmdclass": kwargs["cmdclass"]})
    command = dist.get_command_obj("build_ext")
    command.editable_mode = True
    command.ensure_finalized()
    assert command.inplace
    command.build_temp = str(tmp_path / "build")
    command.build_lib = str(tmp_path / "lib")
    build = Path(command.build_temp)
    build.mkdir()
    (build / "obsolete.so").touch()
    package = tmp_path / "checkout" / "vllm_ascend"
    names = ("vllm_ascend_C.so", "libvllm_ascend_turboquant.so", "libvllm_ascend_turboquant_e8.so")
    installs = []

    def record_install(args, cwd):
        assert cwd == command.build_temp
        assert args[:4] == ["cmake", "--install", ".", "--prefix"]
        assert args[5:] == ["--component", "vllm_ascend_native"]
        prefix = Path(args[4])
        installs.append(prefix)
        manifest = build / "install_manifest_vllm_ascend_native.txt"
        manifest.write_text("".join(f"{prefix / name}\n" for name in names), encoding="utf-8")

    build_py = command.get_finalized_command("build_py")
    with (
        patch.object(build_py, "get_package_dir", return_value=str(package)),
        patch("subprocess.check_call", side_effect=record_install),
    ):
        command.copy_extensions_to_source()
    assert installs == [package]
    assert command.get_output_mapping() == {
        str(tmp_path / "lib" / "vllm_ascend" / name): str(package / name) for name in names
    }
