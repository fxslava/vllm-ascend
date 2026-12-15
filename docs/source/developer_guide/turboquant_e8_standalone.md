# Standalone TurboQuant E8 packet cache

Standalone E8 uses two packet planes without BF16 sink or tail storage.
Enable both `scatter` and `decode` stages for live serving and full decode graph
capture. The supported geometry uses head size 256, integer GQA groups and
power-of-two block sizes from 64 through 1,024. Full graph capture applies to
single-token decode. Fresh prefill consumes original BF16 Q/K/V. Chunked
prefill and prefix hits restore cached K/V in the original basis and append
the current projections before causal attention. Changing chunk size may
change results as earlier chunks can already be compressed. Cache ingestion
runs on the attention stream. See [precision-window decode](swa_sink_prefill.md#e8-precision-decode)
for the optional mixed-precision policy.

Use the v1 model runner, BF16 model dtype and an unsharded attention context.
Speculative decoding/MTP and KV transfer are unsupported. Startup checks that
the rebuilt extension provides the packet scatter, decode and scratch operators.

On an Ascend950PR_9599 host with vLLM and CANN 9.2.1 installed, build the plugin:

```bash
cd /workspace/vllm-ascend
source /usr/local/Ascend/cann-9.2.1/set_env.sh
SOC_VERSION=ascend950pr_9599 MAX_JOBS=4 python -m pip install -e . --no-build-isolation
```

Use the model's normal serving arguments alongside this short smoke setup:

```bash
VLLM_USE_V2_MODEL_RUNNER=0 ENABLE_TURBOQUANT=1 TURBOQUANT_QUANT_MODE=E8 \
TURBOQUANT_KERNEL_STAGES=scatter,decode \
vllm serve MODEL --dtype bfloat16 --kv-cache-dtype auto --block-size 64 \
  --max-model-len 256 --max-num-seqs 4 --max-num-batched-tokens 256 \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}'
```

This configuration uses standalone E8 directly. Keep the optional
`turboquant_hybrid` setting absent. The legacy numeric mode spelling
`VLLM_ASCEND_TURBOQUANT_QUANT_MODE=2` selects the same E8 codec.
Unset a conflicting legacy value before using the command above. `MODEL` must
name a model with the supported head geometry.

The inspected local CANN 9.2.1 simulator passes the bounded native eager checks.
Its first `aclmdlRIExecuteAsync` graph replay fails with `507000` before E8
dispatch: both matching packaged simulator driver families return success from
`halTsdrvCtl` without filling the STARS register-base query output. Native graph
replay remains unvalidated on this local stack. The graph launch configuration
above requires a runtime that implements that query. Physical NPU serving was
outside the local simulator validation scope.

The live writer rotates BF16 activations and performs the existing device
codebook search, then launches native packet scatter. The search prioritizes
correctness and has substantial cost; it is separate from the native packet
scatter and fused packet reader. Each packet retains 64 rows of 32 UINT16 labels
followed by 64 FP32 scales: 4,352 bytes in total, with scales at byte 4,096.
Negative slots preserve cache bytes, including graph-padding slots.

Decode uses persistent scratch sized for tasks, aligned packet offsets, padded
queries, padded output and split partials. Device metadata preparation reads
block tables and sequence lengths on replay. The caller normalizes query
rotation before the reader and inverse-rotates its BF16 output afterward.
Codec constants and codebook operands are prepared before capture.

Captured graphs keep their tensor addresses and effective Cube/Vector quotas
fixed for the graph's lifetime. Replay may update labels, scales, query,
slot mappings, context lengths and block-table contents at those addresses.
Distinct-address rebinding is unsupported. Rebuild metadata and scratch and
recapture after changing resource quotas. Native launch validation re-queries
effective stream/thread limits and rejects a capacity different from its plan;
this does not make an already captured graph adapt to changed quotas.

Physical grids are capped by effective AIC capacity. The split budget is
`max(1, floor(C / (batch * kv_heads)))`; at `C=28`, four KV heads allow seven
splits for batch one and one split for batch four. Unsplit padded capture
batches stride over tasks with the physical grid capped. The E8 reader does
not use the LM4 `SyncAll` barrier.

The standalone core's `test_e8_serving_sim` and `check_e8_serving_short.sh`
provide bounded native checks with no more than four tiles per sequence.
They compare exact packet/scales bytes and frozen-reference attention, check
canaries and drain, and cover split partials, zero-length capture shapes,
logical workers above the physical grid, changed-input graph replay, and
malformed live block-table entries. C++ Meta kernels accept symbolic tensor
extents during compilation and retain complete validation in real dispatch.
The native replay canary changes scales, context lengths and page mappings;
its query, slot mapping and label contents remain fixed.
Run the encoder's Python oracle tests separately. Build success and CPU oracle
results do not establish physical NPU graph replay or serving performance.
