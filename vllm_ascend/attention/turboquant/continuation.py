"""Dense attention over a chronological prefix followed by live BF16 projections."""

import torch

REFERENCE_SPAN = 128
COMPATIBILITY_SPAN = 1024
CAUSAL_TEMPLATE_SIZE = 2048


def select_continuation(mode: str, query: torch.Tensor, attn_mask: torch.Tensor | None, causal: bool):
    """Choose before launch using only host metadata. Never retry a failed attention kernel."""
    if mode in ("bsnd128", "bsnd1024"):
        return mode, "configured"
    if mode != "tnd":
        raise ValueError(f"Unknown TurboQuant continuation mode: {mode!r}")
    if not causal:
        return "bsnd1024", "noncausal attention"
    if attn_mask is None:
        return "bsnd1024", "missing causal template"
    if (
        attn_mask.shape != (CAUSAL_TEMPLATE_SIZE, CAUSAL_TEMPLATE_SIZE)
        or attn_mask.dtype not in (torch.int8, torch.bool)
        or attn_mask.device != query.device
        or not attn_mask.is_contiguous()
    ):
        return "bsnd1024", "incompatible causal template"
    return "tnd", "right-aligned causal attention"


def run_continuation(run_fia, query, key, value, output, *, mode, attn_mask, positions=None, causal=True):
    """Run the selected route once per request, keeping a single softmax per query."""
    prefix = len(key) - len(query)
    if prefix < 0 or len(key) != len(value):
        raise ValueError("Invalid TurboQuant continuation lengths")
    key, value = key.contiguous(), value.contiguous()
    if mode == "tnd":
        # Mode 3 aligns the last Q with the last K. Row i sees keys 0..prefix+i.
        # As in Ascend's dense TND path both lengths are cumulative, here for one request.
        result = run_fia(
            query=query.contiguous(),
            key=key,
            value=value,
            input_layout="TND",
            actual_seq_lengths=[len(query)],
            actual_seq_lengths_kv=[len(key)],
            atten_mask=attn_mask,
            sparse_mode=3,
        )
        output.copy_(result.view_as(query))
        return

    if mode not in ("bsnd128", "bsnd1024"):
        raise ValueError(f"Unknown TurboQuant continuation mode: {mode!r}")
    span = REFERENCE_SPAN if mode == "bsnd128" else COMPATIBILITY_SPAN
    if positions is None and causal and len(query) > 1:
        positions = torch.arange(len(key), dtype=torch.int32, device=query.device)
    for begin in range(0, len(query), span):
        end = min(begin + span, len(query))
        right = prefix + end if causal else len(key)
        mask = None
        if causal and end - begin > 1:
            mask = (positions[:right] > positions[prefix + begin : right, None])[None, None]
        output[begin:end].copy_(
            run_fia(
                query=query[begin:end].unsqueeze(0).contiguous(),
                key=key[:right].unsqueeze(0),
                value=value[:right].unsqueeze(0),
                input_layout="BSND",
                actual_seq_lengths=[end - begin],
                actual_seq_lengths_kv=[right],
                atten_mask=mask,
                sparse_mode=0,
            ).squeeze(0)
        )
