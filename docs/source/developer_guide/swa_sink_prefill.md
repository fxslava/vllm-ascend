# Independent SWA + sink prefill (v0.30.0)

`swa_sink_prefill` selects prefill visibility independently of the KV cache
codec. It defaults to off and does not change single-token decode visibility,
cache allocation, packet/scaling formats, or cache ingestion. The v0.34.0 port
is deferred.

```bash
--additional-config '{"swa_sink_prefill":{"enabled":true,"sink_tokens":128,"swa_window":256}}'
```

| Mode | TurboQuant selection | Prefill selection |
| --- | --- | --- |
| Off | Existing BF16, E8, or LM4 configuration | Omit `swa_sink_prefill`, or set `enabled:false` |
| SWA + sink only | Leave `ENABLE_TURBOQUANT` unset/disabled and the quantizer selectors unset | `enabled:true` |
| SWA + sink + E8 | Keep the existing standalone E8 flags: `ENABLE_TURBOQUANT=1`, `TURBOQUANT_QUANT_MODE=E8`, `TURBOQUANT_KERNEL_STAGES=scatter,decode` | `enabled:true` |
| SWA + sink + LM4 | `ENABLE_TURBOQUANT=1`, `TURBOQUANT_QUANT_MODE=LM4`, with the existing LM4 stage selection | `enabled:true` |

E8 retains its existing Ascend950 extension, BF16/D=256 and packet-alignment
requirements. `TURBOQUANT_QUANT_MODE=0` means uniform INT4, not unquantized KV.
Do not set a quantizer selector to `none` to request BF16; disable TurboQuant
instead. No environment variable is introduced by this option.

## Parameters and supported combinations

The engine-local dictionary accepts exactly these fields:

| Field | Default | Valid values |
| --- | --- | --- |
| `enabled` | `false` | Boolean |
| `sink_tokens` | `128` | Integer from 0 to INT32_MAX |
| `swa_window` | `256` | Integer from 1 to INT32_MAX; includes the current token |

Types, ranges and unknown keys are checked even when disabled. Zero sink
tokens selects ordinary causal SWA. Sink/window lengths may exceed a short
request; they are naturally clipped by causality.

The initial implementation supports causal GQA/MHA prefill using the v1 model
runner and an unsharded context, including prefix-cache hits and chunked/mixed
prefill. It rejects speculative decoding/MTP, ALiBi, model-provided sliding
windows, learnable softmax sinks and logits soft caps. The legacy
`turboquant_hybrid:true` cache policy is rejected together with this option:
that policy retains exact BF16 sink/tail pages and still attends to compressed
history. Its name does not describe the visibility mask implemented here.

Prompt continuations, including one-token remainders after a cache hit, use
SWA + sink visibility. Generation decodes retain full causal history, including
in a mixed batch.

## ACLGraph on the v1 runner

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

## Activation logs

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

## Boundaries and storage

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
cache. LM4 cache hits retain the existing gather/dequantization path; fresh
LM4 prefill retains the original floating K/V inputs. E8 retains its packet
dequantization, scales, query basis and inverse output rotation. Masked E8
prefill uses dense FIA because the single-query E8 reader has no per-row mask
operand. LM4 reads only pages covering the live contexts. For single-request
NZ reconstruction, a builder-owned workspace reuses packed pages, scales and
dense BF16 staging up to 4096 context tokens. E8 reuses packet and search staging,
with the same dense context cap. Both paths still use temporary codec and FIA
tensors, and longer contexts use temporary dense staging. The mask remains
dense, so this path makes no sparse-compute speedup claim.

## Validation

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

### Local verification on 2026-12-04

| Check | Result |
| --- | --- |
| Full device-free suite in the v0.30.0-a5 image | 1002 passed, 4 skipped |
| Affected suite after preserving the mixed-batch E8 decode reader | 257 passed |
| All four visibility modes against the host oracle | Passed; 0 BF16 ULP on decoded-cache references |
| CANN 9.2.1 strict host/device syntax gates | 12 passed |
| Additional host build/source-policy tests | 14 passed, 16 SDK-path-dependent tests skipped |
| Ruff, formatting and Markdown checks | Passed |
| Physical NPU / CAModel accuracy | Not executed; hardware acceptance remains pending |

The system-default CANN 9.2.0-beta.2 SDK fails existing strict syntax checks;
the checks above use `/home/dmin/Ascend-9.2.1/cann-9.2.1` instead. No C++ kernel
source differs from the starting commit after normalizing checkout line endings.
Raw AKA analysis still reports pre-existing fatal findings (33 in batch ingress,
173 in scatter, 2978 in native decode, 39 in E8 decode). Native decode also has
macro-related parse gaps. These are not a zero-fatal analyzer sign-off and do
not verify the new Python/FIA mask path. No diagnostic suppression or kernel
tiling/pipeline optimization was introduced.
