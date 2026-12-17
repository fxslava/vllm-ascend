# Full attention with a sliding precision window

With TurboQuant enabled, the experimental `swa_sink_prefill` option now keeps
**all causal keys visible** during prefill, chunked prefill and generation.
The most recent 128 positions, including the current position, retain the
model's KV dtype. Earlier positions use the selected TurboQuant codec.
The feature remains opt-in. Omitting both SWA and hybrid options leaves the
ordinary TurboQuant backend unchanged.

## Enable and configure

```bash
ENABLE_TURBOQUANT=1 TURBOQUANT_QUANT_MODE=LM4 \
vllm serve MODEL --dtype bfloat16 --kv-cache-dtype auto --block-size 128 \
  --additional-config '{"swa_sink_prefill":{"enabled":true,"swa_window":128}}'
```

| Field in `swa_sink_prefill` | Default | Effect |
| --- | --- | --- |
| `enabled` | `false` | Boolean, enables this policy |
| `mode` | `"auto"` | Selects `precision` with TurboQuant and `visibility` with floating-only KV |
| `swa_window` | 128 for precision, 256 for visibility | Positive integer through INT32_MAX, includes the query token |
| `sink_tokens` | 128 | Integer from zero through INT32_MAX, used only in visibility mode |

Use `"mode":"precision"` to require TurboQuant explicitly. The shorthand
`--additional-config '{"turboquant_hybrid":true}'` selects the default
128-token precision window. Use one selector at a time. Existing TurboQuant
commands with explicit `swa_window` keep their chosen length. The old
`sink_tokens` argument is accepted for migration and reserves no exact prefix.
For the earlier page-based policy see [legacy sink and tail](turboquant_hybrid.md).

## Causal boundaries and storage

For persistent cache ownership after a query at zero-based position `p`, let `L = p + 1` and
`H = max(0, L - N)`. Compressed positions are `[0, H)` and original-precision
positions are `[H, L)`. At N = 128 the first transition is as follows.

| L | Quantized positions | Original precision positions |
| --- | --- | --- |
| 127 | None | 0–126 |
| 128 | None | 0–127 |
| 129 | 0 | 1–128 |
| 130 | 0–1 | 2–129 |

Each live request owns a circular buffer indexed by position modulo N.
At a step from length A to B, only positions in
`[max(0, A-N), max(0, B-N))` are encoded. The scheduler's block table maps
these absolute positions to packed slots. The writer consumes outgoing KV
before ring reuse on the same stream. A long chunk can supply rows directly
from its input. Only its surviving suffix needs a ring write.

LM4 and E8 prefill use the original Q/K/V throughout the current operation.
For a chunk starting at A, ordinary attention reconstructs only positions
before A. With a precision window it reconstructs only the already compressed
prefix before max(0, A-N), retaining the original ring suffix and new rows.
E8 cached K/V return to the original basis before concatenation. A single
causal softmax covers these disjoint ranges. Cache ingestion runs on the
same stream and supplies future steps. **Chunk size can change numerical
results** because a later chunk can see compressed versions of rows that a
single fresh prefill would see in original precision.

During decode, eviction precedes attention. For each head
the two attention results are combined in the original value basis using
FP32 log-sum-exp statistics. The compressed weight is
`sigmoid(log Z_history - log Z_recent)`, equivalent to normalizing all scores
together. Rows without history use a single causal attention result.

The worker reserves `2 * max_num_seqs * min(N, max_model_len) * local_kv_heads * head_size * sizeof(dtype)`
bytes per layer for the exact rings. The scheduler still reserves packed page
capacity for the full context. Recent rows have no live packed copy. The
implementation shares eviction metadata across layers, uses the resident
block table, and tiles prefill masks in groups of up to 128 queries. Dense
fallbacks reconstruct the live history once per request and layer. This
can require substantial temporary memory. Full attention retains quadratic
prefill compute.

## Compatibility and diagnostics

Use causal decoder full-attention layers with the v1 runner and unsharded
contexts. INT4 and LM4 use 128-token cache blocks. E8 precision supports
64, 128, 256, 512 and 1024 tokens per scheduler block. A 1024-token block
contains 16 packets of 64 rows per head in each plane. The window can end
anywhere in a packet and can be larger than a block.

On hybrid models the planner retains a common logical page size. The worker
charges E8 packet bytes separately from the recurrent state. With a compact
layer and block layout, identical GDN groups share a pool indexed by physical
block ID and layer ordinal. The worker logs both bytes per ID and the fixed
ring reserve. The reported planner budget includes this conversion.

Model-native sliding-window layers
are outside this policy. Speculative decoding, MTP, KV transfer, ALiBi,
learnable sinks and soft caps are unsupported. E8 requires BF16 and head
size 256. FP16 uses the portable INT4/LM4 path with native stages disabled.
Native stages retain their existing dtype and geometry requirements.
E8 uses packet scatter when available and device codebook search with
row writes otherwise. Both regions run eagerly, with optional PIECEWISE
compilation around attention. Full graph capture is unsupported.

Prefix reuse misses deliberately for these layers. A compressed prefix alone
cannot reconstruct its original-precision suffix. Preempted requests recompute
on readmission and slot ownership survives batch reordering.

Look for `TurboQuant sliding precision window active` at startup for the
effective size, dtype and codec. `TurboQuant sliding precision window dispatched`
reports live batch planning, including the first batch with compressed
history. Dummy steps produce no activation message.

## E8 precision decode

Enable `TURBOQUANT_KERNEL_STAGES=scatter,decode` with the rebuilt extension.
The builder logs `batched native decode_with_stats` when selected. The
ordinary `decode` operator and its scratch contract remain available.
An older serving extension missing `decode_with_stats` raises an error.
When standalone scatter/decode is disabled or unavailable, the builder
warns that it selected reference decode, which reconstructs the prefix.

The native path reuses the device block table and passes H as an unrounded
token count. A single batch can include empty histories and partial packets.
An all-empty batch skips compressed attention. The serving kernel writes
FP32 maxima and denominators from online softmax or the final Split-K merge.
The output gather removes padded heads for both context and statistics.
For each head, `log Z = maximum + log(denominator)`. Zero denominator gives
negative infinity and zero history weight. Only the history context needs
inverse rotation before merging with the exact window. No score witnesses
are needed. The builder reserves 64 additional scratch bytes per padded
head plus two FP32 values per logical head. Eviction and exact-window FIA
still run per request on the current stream.

## Verification

```bash
python tests/ut/attention/run_turboquant_device_free.py -q
pytest -sv tests/ut/attention/test_swa_sink_prefill_npu.py -k precision
```

The host suite compares every causal prefix to a dense single-softmax oracle
using the decoded history and original suffix. It also checks noncontiguous
pages, ring reuse, FP16, E8 packets, LM4 scales and scheduler ownership.
The native NPU tests require E8 scatter and decode with statistics, and
check FIA, poisoned packet tails, padded GQA heads and both split modes. Host results alone cannot establish
device accuracy or throughput.

## Explicit restricted visibility

The remaining sections describe the optional prompt mask. Select it with
TurboQuant using the following argument.

```bash
--additional-config '{"swa_sink_prefill":{"enabled":true,"mode":"visibility","sink_tokens":128,"swa_window":256}}'
```

This preserves the original SWA plus sink prefill mask, including one-token
prompt continuations. Generation retains full visibility. Without TurboQuant,
`auto` retains this floating-only behavior. Do not combine this option with
either private ring selector.

### ACLGraph on the v1 runner

Use `PIECEWISE` with `VLLM_COMPILE` for prefill model graphs, or
`FULL_AND_PIECEWISE` to also use FULL graphs for supported uniform
single-token decode. Both use the opaque attention split. The model
partitions replay on padded token buckets, and the attention split reads
current request metadata and writes the caller-provided output in place.
Cache ingestion, mask construction and cache reads run eagerly at this
split. The eager staging cap does not limit the graph's query-token buckets.
A step above the capture sizes runs eagerly.

| KV and attention mode | PIECEWISE prefill | FULL prefill attention |
| --- | --- | --- |
| Standard BF16, SWA + sink off | Model partitions | Existing FIA graph path on supported backends |
| Standalone SWA + sink | Model partitions | Requires static mask and attention launch support |
| SWA + sink with E8 | Model partitions | Also requires graph-safe encoding, packet staging and a multi-query masked reader |
| SWA + sink with LM4 | Model partitions | Also requires static strip/scatter and workspace contracts for reconstruction |

With SWA + sink or TurboQuant, a compiled `FULL` request resolves to
`FULL_AND_PIECEWISE` when FULL decode is supported. Without piecewise
compilation it resolves to `FULL_DECODE_ONLY` in that case. TurboQuant
without supported native decode uses PIECEWISE or eager execution.
The attention/quantization fusion pass is disabled for these
configurations when it could remove the attention split.

A one-token prompt continuation uses the non-uniform dispatch key even
when its padded size matches a decode bucket. PIECEWISE keys omit request
count. Native FULL decode uses separate uniform keys. Explicit eager
execution and unsupported graph sizes still use the same prefill visibility.

### Activation logs

Look for `SWA+sink prefill builder` at startup. This line reports the resolved
setting, KV backend, cache-spec block size, and mask and position workspace
bytes per attention metadata builder. When disabled, it indicates whether the
setting was omitted or explicitly off. Unsupported configurations fail
validation with the specific reason.

`SWA+sink prefill mask dispatched` confirms that a real batch took the mask
path. It reports the maximum context length among masked prompt rows. At or
below `sink_tokens + swa_window`, the mask is causal-equivalent. The first
batch that excludes older keys gets its own line. Startup profiling and decode
rows do not count toward either message.

### Boundaries and storage

For absolute request position `pos`, visible keys are the union of:

* `[0, min(sink_tokens, pos + 1))`;
* `[max(0, pos + 1 - swa_window), pos + 1)`.

One Boolean disallow mask implements this union, so intersecting intervals
never duplicate a key or softmax contribution. For cached prefill, the first
query position is `context_length - query_length`. Each query tile advances
from that absolute position. Future keys and physical padding remain masked.

The metadata builder allocates three fixed mask buffers and position buffers
once, outside forward. Mask rows have a 32-byte-aligned stride. Query tiles
have at most 128 rows; the final tile uses its live row count and rounds mask
columns up to 32 bytes. Mask arithmetic uses vector operations with `out=` and
no device scalar reads. Producer arithmetic and FIA consumers are separate
operations ordered on the attention stream. Mask storage costs approximately
`3 * 128 * round_up(max_model_len, 32)` bytes per metadata builder.

BF16 cache hits use the existing paged FIA view without reconstructing the
cache. LM4 and E8 reconstruct previously cached rows and consume fresh
projections directly. With only prepacked E8 packets available, masked
attention uses the rotated query and inverse-rotates the output.
For single-requestFor single-request
NZ reconstruction, a builder-owned workspace reuses packed pages, scales and
dense BF16 staging up to 4096 context tokens. E8 reuses packet and search staging,
with the same dense context cap. Both paths still use temporary codec and FIA
tensors, and longer contexts use temporary dense staging. The mask remains
dense, so this path makes no sparse-compute speedup claim.

### Visibility tests

```bash
python tests/ut/attention/run_turboquant_device_free.py -q -k swa_sink_prefill
pytest -sv tests/ut/attention/test_swa_sink_prefill_npu.py
```

Host tests check exact visibility at lengths 1 through 1025, overlap, zero
sinks, window length one, cached offsets, mixed decode requests and padding.
They compare all four modes against a dense FP64 oracle rounded to BF16 at
0 ULP, using production dispatch and real LM4/E8 cache decoding with a host
FIA implementation. These tests do not establish device accuracy.

The separate hardware gate checks actual NPU mask arithmetic and FIA outputs:
0 BF16 ULP for floating attention, and `rtol=atol=0.02` against decoded K/V for
quantized attention. Run it on the target hardware before review/merging.
Kernel sources, tiling and synchronization are unchanged by this option.
When running compiler/simulator checks, serialize bisheng and CAModel jobs.
