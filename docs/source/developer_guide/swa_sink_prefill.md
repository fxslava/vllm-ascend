# Compact E8 precision windows on hybrid models

Use this experimental mode for BF16 grouped-query attention with a head size of
256. Each full-attention layer keeps recent keys and values in a private BF16
ring. Older tokens remain visible to causal attention through E8 packets.
The window controls how long a token stays in BF16. It does not truncate
the attention context.

## Configuration

For a compatible hybrid model, select E8 and leave the cache dtype at its
default of `auto`. Start with the reference implementation.

```bash
export ENABLE_TURBOQUANT=1
export TURBOQUANT_QUANT_MODE=E8
export TURBOQUANT_KERNEL_STAGES=none
vllm serve "$MODEL" --dtype bfloat16 --kv-cache-dtype auto \
    --enforce-eager --no-enable-prefix-caching \
    --additional-config '{"swa_sink_prefill":{"enabled":true,"mode":"precision","swa_window":128}}'
```

For the default 128-token precision window, `{"turboquant_hybrid":true}` is an
alternative additional configuration. Choose one form. The legacy sink/tail
policy and explicit visibility masks have different semantics. Precision mode
requires unsharded attention context, eager attention, and no KV transfer,
speculative decoding or prefix reuse.

On Ascend 950, native execution requires an external TurboQuant source tree.
Pass `-DVLLM_ASCEND_TURBOQUANT_SOURCE_DIR=/path/to/turboquant` when configuring
the extension with CMake. The directory must contain `bindings`, `common`,
`ingress` and `decode`. Build and install the extension with the matching
CANN and Torch toolchain. Verify the E8 scatter, decode and decode_with_stats
operators are registered before selecting `TURBOQUANT_KERNEL_STAGES=scatter,decode`.
Confirm the metadata builder reports native decode with statistics at startup.

## Memory accounting

The V2 runner uses a common logical page size to group attention and Mamba
layers. After backend alignment, E8 precision accepts 64, 128, 256, 512 or
1,024 tokens per scheduler block. For example, 896 rounds to 1,024. The
kernel limit is 1,024 even if the recurrent state needs a larger padded page.
Legacy exact caches retain their 128-token block constraint.

Each E8 plane uses 4,352 bytes per 64 rows per KV head, including scales.
The worker charges the actual packet bytes and reserves the BF16 rings once
per request slot. With four KV heads, D256 and a window of 128, one layer
uses 544 bytes per history token and 524,288 bytes per request slot for
both rings. The encoder processes evictions in batches of at most 256 rows.

With compatible recurrent specs and a layer- and block-compact layout, Mamba
groups can reuse storage at the same layer ordinal for different block IDs.
The worker keeps attention planes private and aligns recurrent components
and page strides. Incompatible layouts use separate state allocations.

The planner regression uses 16 attention layers, 48 recurrent layers, a
65,536-token limit and two aligned state blocks per recurrent group. It
requires 70 logical block IDs at 64 MiB each, or 4.375 GiB, compared with
28.328125 GiB when the block size was forced to 128. These are scheduler
estimates. Device memory also depends on request slots and workspace.

## Verification

```bash
python -m pytest -q tests/ut/attention/test_turboquant_compact_e8.py \
    tests/ut/attention/test_turboquant_v2_runtime.py tests/ut/worker/test_turboquant_v2.py
```

On hardware, run `tests/ut/attention/test_swa_sink_prefill_npu.py` with
the registered operators. Compare decoded attention across page boundaries
and verify page recycling before measuring device memory or throughput.
