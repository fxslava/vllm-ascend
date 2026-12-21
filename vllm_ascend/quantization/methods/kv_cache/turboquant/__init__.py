# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm_ascend.quantization.turboquant_launch import TURBOQUANT_CACHE_DTYPE as TURBOQUANT_CACHE_DTYPE
from vllm_ascend.quantization.turboquant_launch import is_turboquant as is_turboquant

HEAD_DIM = 512
SLOT_BYTES = HEAD_DIM // 2 + 2
COMPRESS_RATIO = 4
