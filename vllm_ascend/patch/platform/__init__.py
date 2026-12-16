from importlib import import_module

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

import_module("vllm_ascend.patch.platform.patch_distributed")
import_module("vllm_ascend.patch.platform.patch_dp_supervisor")
import_module("vllm_ascend.patch.platform.patch_kimi_k31_config")
import_module("vllm_ascend.patch.platform.patch_kv_cache_admission")
import_module("vllm_ascend.patch.platform.patch_mamba_block_aligned_split")
import_module("vllm_ascend.patch.platform.patch_parallel_config")
import_module("vllm_ascend.patch.platform.patch_pp_mtp")


if get_current_hardware_profile().supports(HardwareCapability.STANDARD_MAMBA_PATCH):
    import_module("vllm_ascend.patch.platform.patch_mamba_config")
else:
    import_module("vllm_ascend.patch.platform.patch_mamba_config_310")
import_module("vllm_ascend.patch.platform.patch_structured_output")
import_module("vllm_ascend.patch.platform.patch_torch_accelerator")
import_module("vllm_ascend.patch.platform.patch_torch_utils")
import_module("vllm_ascend.patch.platform.patch_mamba_manager")

import_module("vllm_ascend.patch.platform.patch_balance_schedule")
import_module("vllm_ascend.patch.platform.patch_engine_core")
import_module("vllm_ascend.patch.platform.patch_metrics_level")

import_module("vllm_ascend.patch.platform.patch_kv_cache_coordinator")
import_module("vllm_ascend.patch.platform.patch_speculative_config")
import_module("vllm_ascend.patch.platform.patch_replayssm_config")

import_module("vllm_ascend.patch.platform.patch_eplb")
import_module("vllm_ascend.patch.platform.patch_fused_moe")

import_module("vllm_ascend.patch.platform.patch_engram_config")

import_module("vllm_ascend.patch.platform.patch_turboquant_selector")
import_module("vllm_ascend.patch.platform.patch_example_connector")
