# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass

import torch

from vllm_ascend.attention.turboquant_layout import E8_PACKET_BYTES, E8_PACKET_ROWS

# Reserve bounded dense staging per builder, independent of max_model_len.
# Larger contexts still use the same live-page bound with temporary staging.
PREFILL_STAGING_MAX_ROWS = 4096
E8_PACKET_BATCH = 32
E8_SCORE_ROWS = 128
E8_CODEBOOK_SIZE = 1 << 16


@dataclass(frozen=True)
class TurboQuantPrefillWorkspace:
    """Eager scratch shared by a builder's layers on their attention stream.

    Both K/V outputs remain live until FIA has consumed them. The encoded
    packet, score and NZ page staging can be overwritten after each operation
    consumes it on the same stream. Never pass this scratch to decode capture.
    """

    dense: torch.Tensor
    packed: torch.Tensor | None = None
    scales: torch.Tensor | None = None
    packets: torch.Tensor | None = None
    decoded: torch.Tensor | None = None
    int8: torch.Tensor | None = None
    scores: torch.Tensor | None = None
    winners: torch.Tensor | None = None

    @classmethod
    def allocate(
        cls, max_model_len: int, block_size: int, heads: int, head_size: int, device: torch.device, *, e8: bool
    ) -> "TurboQuantPrefillWorkspace":
        rows = min(max_model_len, PREFILL_STAGING_MAX_ROWS)
        alignment = E8_PACKET_ROWS if e8 else block_size
        rows = (rows + alignment - 1) // alignment * alignment
        dense = torch.empty((2, rows, heads, head_size), dtype=torch.bfloat16, device=device)
        if e8:
            packet_shape = (E8_PACKET_BATCH, E8_PACKET_ROWS, head_size)
            return cls(
                dense,
                packets=torch.empty((E8_PACKET_BATCH, E8_PACKET_BYTES), dtype=torch.uint8, device=device),
                decoded=torch.empty(packet_shape, dtype=torch.bfloat16, device=device),
                int8=torch.empty(packet_shape, dtype=torch.int8, device=device),
                scores=torch.empty((E8_SCORE_ROWS, E8_CODEBOOK_SIZE), dtype=torch.float32, device=device),
                winners=torch.empty(E8_SCORE_ROWS, dtype=torch.int64, device=device),
            )
        return cls(
            dense,
            packed=torch.empty(
                (rows // block_size, block_size * heads * head_size // 2), dtype=torch.int8, device=device
            ),
            scales=torch.empty((rows // block_size, block_size * 2 * heads), dtype=torch.float32, device=device),
        )
