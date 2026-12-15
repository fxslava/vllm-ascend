# Legacy TurboQuant BF16 sink and tail

The `turboquant_hybrid:true` shorthand now selects
[full attention with a sliding precision window](swa_sink_prefill.md).
To retain the original fixed sink and page-based tail use the separate
`turboquant_legacy_sink_tail` switch described below.

For E8 without BF16 sink/tail storage, use the
[standalone E8 packet path](turboquant_e8_standalone.md).

The optional hybrid backend retains the first 128 tokens and two trailing
128-token blocks in BF16. Completed older blocks use the existing TurboQuant
Lloyd-Max 4-bit or E8 packet layout. All changes are Python; the native operator
schemas and shared kernel sources are unchanged.

## Enable the backend

Use the v1 runner, BF16 model dtype, 128-token blocks, and
`--additional-config '{"turboquant_legacy_sink_tail": true}'` with the existing TurboQuant
configuration. For example, on a configured Ascend host:

```bash
ENABLE_TURBOQUANT=1 VLLM_ASCEND_TURBOQUANT_QUANT_MODE=1 \
vllm serve MODEL --dtype bfloat16 --block-size 128 --enforce-eager \
  --additional-config '{"turboquant_legacy_sink_tail": true}'
```

Mode `1` selects Lloyd-Max and mode `2` selects E8. Existing native LM4 stages
can be enabled with `TURBOQUANT_KERNEL_STAGES=scatter,decode` when the local
head geometry satisfies their existing constraints. The native writer requires
four local KV heads and head size 256. E8 demotion uses a bounded, device-resident
PyTorch codebook search because the native E8 ingress remains gated. This
portable encoder prioritizes correctness and has substantial search cost.

Hybrid attention currently runs eagerly. Full attention graph capture,
speculative decoding/MTP, context parallelism, KV transfer, and the v2 runner
are unsupported. Stable metadata addresses alone do not establish graph replay
support. No physical NPU or CUDA validation is implied by CPU twin results.

## Cache and prefix lifecycle

For length `L`, let `k = (L - 1) // 128` and `n = max(0, k - 2)`.
History consists of `B1..Bn`; BF16 consists of `B0` and the remaining tail.
Opening `Bk` demotes `B{k-2}` before that request's private BF16 slot is reused.
Prefill is split at the same block boundaries as decode, with per-query causal
masking. Both retained tail blocks participate in attention; applying a strict
128-token window would leave a gap between the two representations.

| Length | BF16 blocks | Compressed blocks |
| --- | --- | --- |
| 1–128 | B0 | None |
| 129–256 | B0, B1 | None |
| 257–384 | B0, B1, B2 | None |
| 385–512 | B0, B2, B3 | B1 |
| 513–640 | B0, B3, B4 | B1, B2 |

The worker subtracts the three-page-per-request BF16 reserve, plus bounded
immutable sink checkpoints, before calculating compressed-pool capacity.
Recurrent models can still need substantial per-page padding to preserve the
scheduler's common page geometry; compressed payload size does not imply an
equivalent reduction in the complete Qwen3.5 pool allocation.

Prefix reuse is conservatively capped at the exact 128-token sink checkpoint.
Longer suffixes are recomputed, preserving exact BF16 tails for shorter requests.
Only eligible low-numbered allocator pages have checkpoint storage; other sink
pages intentionally miss. Publication uses retired work, including final
retirement before releasing a request. Shared history pages are immutable, and
BF16 rotating slots are private to each live request.

## Attention statistics

LM4 launches split decode with `num_splits > 1` and `fused_context_limit=0`
in both descriptor construction and launch. Python reads each split's FP32
maximum and sum from workspace tail offsets `0` and `8` after `head_size`.
Zero-sum splits contribute `-inf` LSE. This depends on the existing native
workspace layout and must be rechecked when synchronizing new native sources.

E8 derives LSE from scaled score witnesses before scratch reuse. Unsupported
reader sizes, including the initial 128-token history, use gathered/dequantized
history with FIA. BF16 sink/tail attention also requests FIA's FP32 LSE. Branch
outputs are restored to the original value basis and merged in FP32 before the
Qwen3.5 wrapper applies its output sigmoid gate.

## Run the local Digital Twin

From the repository root, with PyTorch, NumPy, and pytest installed:

```bash
python -m tests.attention --device cpu --codec lm4 --length 513 --decode
python -m tests.attention --device cpu --codec e8 --length 513 --prefill
python tests/ut/attention/run_turboquant_device_free.py -q
python scripts/check_turboquant_sync.py --core C:/Ascend/turboquant-core
```

Use `--device cuda` on a CUDA-enabled PyTorch installation. E8 tests run more
slowly because they search the full reference codebook.

The twin installs scoped CPU/CUDA implementations of FIA and the existing TQ
operator contracts in private Torch namespaces. It executes the production
metadata hook, backend, demotion/merge paths, and worker/scheduler lifecycle
methods with minimal engine descriptors. Tests also invoke the actual Qwen3.5
wrapper around the backend. It does not load model weights or replace a full
vLLM server, distributed runtime, CANN, or hardware performance validation.

Tests compare against reconstructed compressed-cache attention and measure
error against unquantized BF16 K/V. Lossy history is not expected to reproduce
unquantized attention bit for bit. The suite covers all prefix lengths through
4096, mixed batches, block transitions, prefill/decode cache equivalence,
checkpoint isolation, invalid configuration, and operator cleanup.
