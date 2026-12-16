import importlib.util
import sys
from types import ModuleType

_triton_available = importlib.util.find_spec("triton") is not None

try:
    importlib.import_module("triton.experimental.gluon")
except (ImportError, ModuleNotFoundError):
    if "triton.experimental" not in sys.modules:
        _experimental = ModuleType("triton.experimental")
        _experimental.__path__ = []
        sys.modules["triton.experimental"] = _experimental
    for _gluon_stub in (
        "triton.experimental.gluon",
        "triton.experimental.gluon.language",
    ):
        if _gluon_stub not in sys.modules:
            sys.modules[_gluon_stub] = ModuleType(_gluon_stub)

if _triton_available:
    try:
        import triton.language.core as _tl_core
    except Exception:
        pass
    else:
        if not hasattr(_tl_core, "_aggregate"):
            _tl_core._aggregate = lambda *a, **kw: None

_GLOBAL_PATCH_APPLIED = False


def _ensure_global_patch():
    """Apply process-wide vLLM patches before engine-core initialization.

    vLLM loads general plugins in engine-core subprocesses. E2E test
    conftest hooks do not run there, so global patches that affect scheduler
    and engine code must also be applied through these plugin entry points.
    """
    global _GLOBAL_PATCH_APPLIED
    if _GLOBAL_PATCH_APPLIED:
        return

    from vllm_ascend.utils import adapt_patch

    adapt_patch(is_global_patch=True)
    _GLOBAL_PATCH_APPLIED = True


def register():
    """Register the NPU platform."""
    from vllm import envs as vllm_envs

    from vllm_ascend import envs

    envs.register_turboquant_envs(vllm_envs.environment_variables)

    return "vllm_ascend.platform.NPUPlatform"


def register_connector():
    _ensure_global_patch()

    from vllm_ascend.distributed.ec_transfer import (
        register_connector as register_ec_connector,
    )
    from vllm_ascend.distributed.kv_transfer import (
        register_connector as register_kv_connector,
    )
    from vllm_ascend.distributed.weight_transfer import register_engine

    register_kv_connector()
    register_ec_connector()
    register_engine()


def register_model_loader():
    _ensure_global_patch()

    from .model_loader.bigtensorloader import register_bigtensor_loader
    from .model_loader.netloader import register_netloader
    from .model_loader.rfork import register_rforkloader

    register_bigtensor_loader()
    register_netloader()
    register_rforkloader()


def register_service_profiling():
    _ensure_global_patch()

    from .profiling_config import generate_service_profiling_config

    generate_service_profiling_config()


def register_model():
    from .models import register_model

    register_model()


importlib.import_module("vllm_ascend.logger")
