# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2024, Tri Dao.

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, PAD_SLOT_ID  # type: ignore

__all__ = ["PAD_SLOT_ID", "extract_last_width", "causal_conv1d_update_npu"]

_UPDATE_BLOCK_CHANNELS = 128


def extract_last_width(x, start_loc, width):
    end_loc = start_loc[1:]
    offsets = torch.arange(width, device=x.device)
    indices = end_loc.unsqueeze(1) - width + offsets.unsqueeze(0)  # (num_seqs, width)

    return x[:, indices].permute(1, 0, 2)


def causal_conv1d_update_npu(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: bool | str | None = None,
    conv_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    max_query_len: int = -1,
    null_block_id: int = NULL_BLOCK_ID,
    block_idx_last_scheduled_token: torch.Tensor | None = None,
    initial_state_idx: torch.Tensor | None = None,
    validate_data: bool = False,
    out: torch.Tensor | None = None,
):
    """NPU Triton decode, with vLLM's varlen and speculative state semantics.

    Inputs are [batch, dim], [batch, dim, seqlen], or varlen [tokens, dim].
    State indices, accepted lengths and sequence boundaries stay on device.
    As in vLLM, omitted ``out`` overwrites ``x`` when its dtype matches state;
    otherwise it returns converted output. Null/padded rows are untouched.
    Only tensor metadata is validated here, including under graph capture.
    """
    if activation not in (None, False, True, "silu", "swish"):
        raise ValueError("causal_conv1d_update_npu activation must be None, silu, or swish")
    if weight.ndim != 2 or not 2 <= weight.shape[1] <= 7:
        raise ValueError("causal_conv1d_update_npu supports weights [dim, width] with width 2..7")
    dim, width = weight.shape
    if conv_state.ndim != 3 or conv_state.shape[1] != dim:
        raise ValueError("causal_conv1d_update_npu requires conv_state [slots, dim, state_len]")
    if query_start_loc is None:
        if x.ndim not in (2, 3) or x.shape[1] != dim:
            raise ValueError("causal_conv1d_update_npu requires x [batch, dim] or [batch, dim, seqlen]")
        batch = x.shape[0]
        seqlen = 1 if x.ndim == 2 else x.shape[2]
    else:
        if x.ndim != 2 or x.shape[1] != dim or max_query_len <= 0:
            raise ValueError("varlen causal_conv1d_update_npu needs x [tokens, dim] and max_query_len > 0")
        batch = query_start_loc.numel() - 1
    apc = block_idx_last_scheduled_token is not None
    if apc != (initial_state_idx is not None):
        raise ValueError("APC needs both block_idx_last_scheduled_token and initial_state_idx")
    if conv_state_indices is not None:
        if conv_state_indices.ndim not in (1, 2) or conv_state_indices.shape[0] != batch:
            raise ValueError("conv_state_indices must have one row per sequence")
        if conv_state_indices.ndim == 2 and (not conv_state_indices.shape[1] or conv_state_indices.stride(1) != 1):
            raise ValueError("conv_state_indices columns must be nonempty and contiguous")
    if apc:
        if conv_state_indices is None or conv_state_indices.ndim != 2:
            raise ValueError("APC requires a two-dimensional conv_state_indices table")
        if block_idx_last_scheduled_token.shape != (batch,) or initial_state_idx.shape != (batch,):
            raise ValueError("APC pointers must have one entry per sequence")
    if num_accepted_tokens is not None and num_accepted_tokens.shape != (batch,):
        raise ValueError("num_accepted_tokens must have one entry per sequence")
    if query_start_loc is not None:
        seqlen = max_query_len
    state_len = width - 1 + (seqlen - 1 if num_accepted_tokens is not None else 0)
    if conv_state.shape[2] < state_len:
        raise ValueError(f"causal_conv1d_update_npu needs state_len >= {state_len}")
    if bias is not None and bias.shape != (dim,):
        raise ValueError("causal_conv1d_update_npu bias must have shape [dim]")
    if out is not None and (out.shape != x.shape or out.dtype != x.dtype or out.device != x.device):
        raise ValueError("causal_conv1d_update_npu out must match x shape, dtype and device")
    if batch == 0 or x.numel() == 0:
        return x if out is None else out
    if conv_state_indices is None:
        if conv_state.shape[0] < batch:
            raise ValueError("conv_state must have at least one slot per sequence")
        conv_state_indices = torch.arange(batch, dtype=torch.int32, device=x.device)
        # An implicit slot zero is a real slot, even when the caller's explicit
        # index tables use zero as their null block.
        null_block_id = None
    if validate_data:
        tensors = (
            conv_state,
            weight,
            bias,
            conv_state_indices,
            num_accepted_tokens,
            query_start_loc,
            block_idx_last_scheduled_token,
            initial_state_idx,
            out,
        )
        if any(t is not None and t.device != x.device for t in tensors):
            raise ValueError("causal_conv1d_update_npu operands must be on the input device")

    original_dtype = x.dtype
    x = x.to(conv_state.dtype)
    result = x if out is None else out
    unsqueeze = query_start_loc is None and x.ndim == 2
    if unsqueeze:
        x, result = x.unsqueeze(-1), result.unsqueeze(-1)
    if query_start_loc is None:
        stride_x_seq, stride_x_dim, stride_x_token = x.stride()
        stride_o_seq, stride_o_dim, stride_o_token = result.stride()
    else:
        stride_x_token, stride_x_dim = x.stride()
        stride_o_token, stride_o_dim = result.stride()
        stride_x_seq = stride_o_seq = 0
    _causal_conv1d_update_kernel[(batch, triton.cdiv(dim, _UPDATE_BLOCK_CHANNELS))](
        x,
        weight,
        bias,
        conv_state,
        conv_state_indices,
        num_accepted_tokens,
        query_start_loc,
        block_idx_last_scheduled_token,
        initial_state_idx,
        result,
        batch,
        dim,
        seqlen,
        state_len,
        conv_state.shape[0],
        stride_x_seq,
        stride_x_dim,
        stride_x_token,
        *weight.stride(),
        *conv_state.stride(),
        conv_state_indices.stride(0),
        query_start_loc.stride(0) if query_start_loc is not None else 0,
        num_accepted_tokens.stride(0) if num_accepted_tokens is not None else 0,
        block_idx_last_scheduled_token.stride(0) if apc else 0,
        initial_state_idx.stride(0) if apc else 0,
        conv_state_indices.shape[1] if conv_state_indices.ndim == 2 else 1,
        stride_o_seq,
        stride_o_dim,
        stride_o_token,
        null_block_id,
        HAS_BIAS=bias is not None,
        KERNEL_WIDTH=width,
        SILU_ACTIVATION=activation in (True, "silu", "swish"),
        IS_VARLEN=query_start_loc is not None,
        IS_APC_ENABLED=apc,
        IS_SPEC_DECODING=num_accepted_tokens is not None,
        NP2_STATELEN=triton.next_power_of_2(state_len),
        HAS_NULL_BLOCK=null_block_id is not None,
        BLOCK_N=_UPDATE_BLOCK_CHANNELS,
        enable_fp_fusion=False,
    )
    return (result.squeeze(-1) if unsqueeze else result).to(original_dtype)


# Adapted from vLLM causal_conv1d: retain device-side varlen/speculative state
# updates, without CUDA programmatic dependent launch intrinsics.
@triton.jit(do_not_specialize_on_alignment=["num_cache_lines"])
def _causal_conv1d_update_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    conv_state_ptr,
    conv_state_indices_ptr,
    num_accepted_tokens_ptr,
    query_start_loc_ptr,
    block_idx_last_scheduled_token_ptr,
    initial_state_idx_ptr,
    o_ptr,
    batch: int,
    dim: tl.constexpr,
    seqlen: tl.constexpr,
    state_len: tl.constexpr,
    num_cache_lines,
    stride_x_seq: tl.constexpr,
    stride_x_dim: tl.constexpr,
    stride_x_token: tl.int64,
    stride_w_dim: tl.constexpr,
    stride_w_width: tl.constexpr,
    stride_conv_state_seq: tl.constexpr,
    stride_conv_state_dim: tl.constexpr,
    stride_conv_state_tok: tl.constexpr,
    stride_state_indices: tl.constexpr,
    stride_query_start_loc: tl.constexpr,
    stride_accepted: tl.constexpr,
    stride_last: tl.constexpr,
    stride_initial: tl.constexpr,
    state_index_columns: tl.constexpr,
    stride_o_seq: tl.constexpr,
    stride_o_dim: tl.constexpr,
    stride_o_token: tl.int64,
    null_block_id: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    KERNEL_WIDTH: tl.constexpr,
    SILU_ACTIVATION: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_APC_ENABLED: tl.constexpr,
    IS_SPEC_DECODING: tl.constexpr,
    NP2_STATELEN: tl.constexpr,
    HAS_NULL_BLOCK: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Read the initial state before updating the scheduled destination slot.
    idx_seq = tl.program_id(0)
    if idx_seq >= batch:
        return
    idx_feats = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    initial_column = 0
    last_column = 0
    if IS_APC_ENABLED:
        initial_column = tl.load(initial_state_idx_ptr + idx_seq * stride_initial).to(tl.int64)
        last_column = tl.load(block_idx_last_scheduled_token_ptr + idx_seq * stride_last).to(tl.int64)
        if initial_column < 0 or initial_column >= state_index_columns:
            return
        if last_column < 0 or last_column >= state_index_columns:
            return
    state_indices_base = conv_state_indices_ptr + idx_seq * stride_state_indices
    conv_states_input_coord = tl.load(state_indices_base + initial_column).to(tl.int64)
    conv_states_output_coord = tl.load(state_indices_base + last_column).to(tl.int64)
    if conv_states_output_coord < 0 or conv_states_output_coord >= num_cache_lines:
        return
    if HAS_NULL_BLOCK:
        if conv_states_output_coord == null_block_id:
            return
    if HAS_NULL_BLOCK:
        if conv_states_input_coord == null_block_id:
            return
    if conv_states_input_coord < 0 or conv_states_input_coord >= num_cache_lines:
        return
    if IS_VARLEN:
        query_start_index = tl.load(query_start_loc_ptr + idx_seq * stride_query_start_loc).to(tl.int64)
        query_end_index = tl.load(query_start_loc_ptr + (idx_seq + 1) * stride_query_start_loc).to(tl.int64)
        if IS_SPEC_DECODING:
            state_len = state_len - (seqlen - (query_end_index - query_start_index))
        seqlen = query_end_index - query_start_index
        x_offset = query_start_index * stride_x_token
        o_offset = query_start_index * stride_o_token
    else:
        query_start_index = idx_seq * seqlen
        query_end_index = query_start_index + seqlen
        x_offset = idx_seq * stride_x_seq
        o_offset = idx_seq * stride_o_seq
    if query_start_index == query_end_index:
        return
    if IS_SPEC_DECODING:
        conv_state_token_offset = tl.load(num_accepted_tokens_ptr + idx_seq * stride_accepted).to(tl.int64) - 1
        if conv_state_token_offset < 0:
            return
    else:
        conv_state_token_offset = 0
    conv_states_base = (
        conv_state_ptr + conv_states_input_coord * stride_conv_state_seq + idx_feats * stride_conv_state_dim
    )
    mask_w = idx_feats < dim
    prior_tokens = conv_states_base + conv_state_token_offset * stride_conv_state_tok
    if KERNEL_WIDTH >= 2:
        conv_states_ptrs = prior_tokens
        col0 = tl.load(conv_states_ptrs, mask_w, 0.0)
    if KERNEL_WIDTH >= 3:
        conv_states_ptrs = prior_tokens + 1 * stride_conv_state_tok
        col1 = tl.load(conv_states_ptrs, mask_w, 0.0)
    if KERNEL_WIDTH >= 4:
        conv_states_ptrs = prior_tokens + 2 * stride_conv_state_tok
        col2 = tl.load(conv_states_ptrs, mask_w, 0.0)
    if KERNEL_WIDTH >= 5:
        conv_states_ptrs = prior_tokens + 3 * stride_conv_state_tok
        col3 = tl.load(conv_states_ptrs, mask_w, 0.0)
    if KERNEL_WIDTH >= 6:
        conv_states_ptrs = prior_tokens + 4 * stride_conv_state_tok
        col4 = tl.load(conv_states_ptrs, mask_w, 0.0)
    if KERNEL_WIDTH >= 7:
        conv_states_ptrs = prior_tokens + 5 * stride_conv_state_tok
        col5 = tl.load(conv_states_ptrs, mask_w, 0.0)
    idx_tokens = tl.arange(0, NP2_STATELEN)
    conv_state_ptrs_source = (
        conv_state_ptr
        + conv_states_input_coord * stride_conv_state_seq
        + conv_state_token_offset * stride_conv_state_tok
        + (idx_feats * stride_conv_state_dim)[None, :]
        + ((idx_tokens + (1 if IS_SPEC_DECODING else seqlen)) * stride_conv_state_tok)[:, None]
    )
    mask = (
        (conv_states_input_coord < num_cache_lines)
        & (idx_tokens + seqlen < state_len)[:, None]
        & (idx_feats < dim)[None, :]
    )
    conv_state = tl.load(conv_state_ptrs_source, mask, other=0.0)
    VAL = state_len - seqlen
    x_base = x_ptr + x_offset + idx_feats * stride_x_dim
    x_ptrs = x_base[None, :] + ((idx_tokens - VAL) * stride_x_token)[:, None]
    mask_x = (idx_tokens - VAL >= 0)[:, None] & (idx_tokens - VAL < seqlen)[:, None] & (idx_feats < dim)[None, :]
    loaded_x = tl.load(x_ptrs, mask_x, 0.0)
    tl.debug_barrier()
    new_conv_state = tl.where(mask, conv_state, loaded_x)
    conv_state_ptrs_target = (
        conv_state_ptr + conv_states_output_coord * stride_conv_state_seq + idx_feats * stride_conv_state_dim
    )[None, :] + (idx_tokens * stride_conv_state_tok)[:, None]
    mask = (idx_tokens < state_len)[:, None] & (idx_feats < dim)[None, :]
    tl.store(conv_state_ptrs_target, new_conv_state, mask)
    if HAS_BIAS:
        bias = bias_ptr + idx_feats
        mask_bias = idx_feats < dim
        acc_preload = tl.load(bias, mask=mask_bias, other=0.0).to(tl.float32)
    else:
        acc_preload = tl.zeros((BLOCK_N,), dtype=tl.float32)
    w_base = w_ptr + idx_feats * stride_w_dim
    mask_w = idx_feats < dim
    if KERNEL_WIDTH >= 2:
        w_ptrs = w_base + 0 * stride_w_width
        w_col0 = tl.load(w_ptrs, mask_w, other=0.0)
        w_ptrs = w_base + 1 * stride_w_width
        w_col1 = tl.load(w_ptrs, mask_w, other=0.0)
    if KERNEL_WIDTH >= 3:
        w_ptrs = w_base + 2 * stride_w_width
        w_col2 = tl.load(w_ptrs, mask_w, other=0.0)
    if KERNEL_WIDTH >= 4:
        w_ptrs = w_base + 3 * stride_w_width
        w_col3 = tl.load(w_ptrs, mask_w, other=0.0)
    if KERNEL_WIDTH >= 5:
        w_ptrs = w_base + 4 * stride_w_width
        w_col4 = tl.load(w_ptrs, mask_w, other=0.0)
    if KERNEL_WIDTH >= 6:
        w_ptrs = w_base + 5 * stride_w_width
        w_col5 = tl.load(w_ptrs, mask_w, other=0.0)
    if KERNEL_WIDTH >= 7:
        w_ptrs = w_base + 6 * stride_w_width
        w_col6 = tl.load(w_ptrs, mask_w, other=0.0)
    x_base_1d = x_base
    mask_x_1d = idx_feats < dim
    for idx_token in tl.range(seqlen):
        acc = acc_preload
        matrix_w = w_col0
        matrix_x = col0
        for j in tl.static_range(KERNEL_WIDTH):
            if KERNEL_WIDTH == 2:
                if j == 1:
                    matrix_w = w_col1
                    x_ptrs_1d = x_base_1d + idx_token * stride_x_token
                    matrix_x = tl.load(x_ptrs_1d, mask=mask_x_1d)
            elif KERNEL_WIDTH == 3:
                if j == 1:
                    matrix_w = w_col1
                    matrix_x = col1
                elif j == 2:
                    matrix_w = w_col2
                    x_ptrs_1d = x_base_1d + idx_token * stride_x_token
                    matrix_x = tl.load(x_ptrs_1d, mask=mask_x_1d)
            elif KERNEL_WIDTH == 4:
                if j == 1:
                    matrix_w = w_col1
                    matrix_x = col1
                elif j == 2:
                    matrix_w = w_col2
                    matrix_x = col2
                elif j == 3:
                    matrix_w = w_col3
                    x_ptrs_1d = x_base_1d + idx_token * stride_x_token
                    matrix_x = tl.load(x_ptrs_1d, mask=mask_x_1d)
            elif KERNEL_WIDTH == 5:
                if j == 1:
                    matrix_w = w_col1
                    matrix_x = col1
                elif j == 2:
                    matrix_w = w_col2
                    matrix_x = col2
                elif j == 3:
                    matrix_w = w_col3
                    matrix_x = col3
                elif j == 4:
                    matrix_w = w_col4
                    x_ptrs_1d = x_base_1d + idx_token * stride_x_token
                    matrix_x = tl.load(x_ptrs_1d, mask=mask_x_1d)
            elif KERNEL_WIDTH == 6:
                if j == 1:
                    matrix_w = w_col1
                    matrix_x = col1
                elif j == 2:
                    matrix_w = w_col2
                    matrix_x = col2
                elif j == 3:
                    matrix_w = w_col3
                    matrix_x = col3
                elif j == 4:
                    matrix_w = w_col4
                    matrix_x = col4
                elif j == 5:
                    matrix_w = w_col5
                    x_ptrs_1d = x_base_1d + idx_token * stride_x_token
                    matrix_x = tl.load(x_ptrs_1d, mask=mask_x_1d)
            elif KERNEL_WIDTH == 7:
                if j == 1:
                    matrix_w = w_col1
                    matrix_x = col1
                elif j == 2:
                    matrix_w = w_col2
                    matrix_x = col2
                elif j == 3:
                    matrix_w = w_col3
                    matrix_x = col3
                elif j == 4:
                    matrix_w = w_col4
                    matrix_x = col4
                elif j == 5:
                    matrix_w = w_col5
                    matrix_x = col5
                elif j == 6:
                    matrix_w = w_col6
                    x_ptrs_1d = x_base_1d + idx_token * stride_x_token
                    matrix_x = tl.load(x_ptrs_1d, mask=mask_x_1d)
            acc = acc + matrix_x * matrix_w
        if KERNEL_WIDTH == 2:
            col0 = matrix_x
        elif KERNEL_WIDTH == 3:
            col0 = col1
            col1 = matrix_x
        elif KERNEL_WIDTH == 4:
            col0 = col1
            col1 = col2
            col2 = matrix_x
        elif KERNEL_WIDTH == 5:
            col0 = col1
            col1 = col2
            col2 = col3
            col3 = matrix_x
        elif KERNEL_WIDTH == 6:
            col0 = col1
            col1 = col2
            col2 = col3
            col3 = col4
            col4 = matrix_x
        elif KERNEL_WIDTH == 7:
            col0 = col1
            col1 = col2
            col2 = col3
            col3 = col4
            col4 = col5
            col5 = matrix_x
        if SILU_ACTIVATION:
            acc = acc / (1 + tl.exp(-acc))
        mask_1d = (idx_token < seqlen) & (idx_feats < dim)
        o_ptrs = o_ptr + o_offset + idx_token * stride_o_token + idx_feats * stride_o_dim
        tl.store(o_ptrs, acc, mask=mask_1d)
