# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Keep packed GQA selections outside upstream's environment-blind cache.

Remove when vLLM keys backend selection on the platform's engine policy.
The cached path remains unchanged for dense and latent attention.
"""

from vllm.v1.attention import selector

from vllm_ascend.turboquant.capabilities import engine_aware_selector

selector._cached_get_attn_backend = engine_aware_selector(selector._cached_get_attn_backend)
