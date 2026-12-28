# Deferred TurboQuant prefill

Deferred prefill keeps the original BF16 K/V for an admitted prompt through its final chunk.
Each layer attends over the whole visible BF16 context before publishing the persistent LM4 or E8 cache.
This changes continuation numerics relative to attention over reconstructed history.
The feature is experimental and disabled by default.

## Selection and capacity

For a shared pool of 65,536 tokens, add these options to the existing TurboQuant launch settings.

```bash
--dtype bfloat16 --enable-chunked-prefill --max-num-batched-tokens 8192 \
--no-enable-prefix-caching --additional-config '{"turboquant_deferred_prefill_tokens":65536}'
```

Omit `turboquant_deferred_prefill_tokens` or set it to zero for the compressed baseline.
Positive integers specify the total number of tokens shared by concurrent requests on a worker.
The pool rounds up to whole 128-token pages. Each admitted prompt also occupies whole pages.
For example, 65,536 tokens can hold one 64K prompt or two 32K prompts at once. A request for 65,537 tokens
creates 513 pages with 65,664 usable slots. The scheduler's maximum sequence count does not multiply this capacity.

Use full attention or the existing sliding precision window (SPW).
The implementation requires homogeneous, private full-attention KV in one TurboQuant group, unsharded context,
the normal KV memory planner and no dual batch overlap. Shared prefixes, visibility masking, legacy sink-tail
retention and KV sharing across layers are unsupported. Keep speculative decoding and KV transfer disabled
as required by TurboQuant. The feature adds no external operators.

`DeferredPrefillGeometry.from_groups` reads each worker's attention specs after pipeline partitioning
and tensor parallel sharding or replication. Only local full-attention layers contribute.
The backing allocation holds the following data for each aligned token.

- Two planes × dtype size in bytes × local attention layers × local KV heads × head dimension
- Eight bytes per token for a destination map shared across those layers

For 16 local full-attention layers, four local KV heads and head dimension 256, BF16 K/V needs 65,536 bytes
per token. The 65,536-token example allocates 4 GiB of K/V and 512 KiB for the map in one tensor.
The planner allows one extra 512-byte allocator block and rounds up to a 2 MiB segment for requests up to
1 MiB or a 20 MiB segment for larger allocations, following the default expandable-segment configuration.
Startup logs report requested and aligned tokens, pages, allocated GiB and planned GiB including this allowance.
Actual allocator usage can vary with allocator settings, reuse and fragmentation.

`NPUWorker._scale_kv_cache_memory_for_multi_group` deducts the reservation together with SPW rings
before translating the profiled or explicitly configured KV budget to scheduler blocks.
`allocate_kv_cache_main` constructs the same capacity plan and creates the pool during worker cache initialization.
The temporary backing has a fixed address and never contributes to a scheduler block's stride.
For full-retention LM4 and E8 on a single pipeline stage, local layer- and block-compact layouts can store
only the compressed planes, including scales. Scheduler padding and kernel page numbering stay unchanged.
Eligible GDN layers have a private state row per configured request and a null row.
Other compatible recurrent groups with identical specs share storage by layer ordinal and global block ID.
See [TurboQuant recurrent storage](turboquant_recurrent_storage.md) for sizing and limitations.
Recurrent storage stays separate from attention. This policy also applies when deferred prefill is disabled.
It preserves the existing E8 precision rings and does not enable KV transfer or BNSD attention.

A larger prefill pool reduces available persistent
capacity. If the pool and persistent KV cannot fit, startup fails. Reduce the token setting to free memory.
Allow additional headroom for activations, FIA workspace and the existing codec temporaries.

## Ownership and integration audit

- `AscendQwen3NextAttention.forward` in `patch/worker/patch_qwen3_5.py` projects QKV and applies the
  fused split or normalization and RoPE before attention. V can alias the wider QKV projection.
  The backend copies only post-projection K/V rows into worker storage. No activation view survives the call.
- The dense backend's `_get_fia_params` normally consumes a paged block table from the scheduler.
  Those block IDs describe persistent compressed pages here. Reusing them for BF16 would couple temporary
  capacity to the compressed cache. Private consecutive page runs instead expose chronological TND views.
  This reuses the existing FIA path and avoids gathering, copying the prefix or constructing a new dense context.
- `TurboQuantRuntime.begin` reads the scheduler's host request IDs, prompt lengths and computed-token counts.
  V2 supplies `prefill_token_ids` including delivered tokens during recomputation. Unknown lengths and
  nonzero starts cannot acquire a reservation. The CPU block table in `populate` follows the actual batch
  order, including expansion from scheduler blocks to kernel blocks.
- `preserve_prompt_rows` already excludes prompt rows, including a one-token tail, from FULL decode replay.
  Profile and capture dummies never acquire pages. The pool is separate from captured decode inputs and buffers.

## Request transitions

| Event | Ownership and work |
|---|---|
| New prompt at token zero | First-fit reserve the entire rounded prompt across all local layers. Insufficient contiguous space selects compressed execution for this request, even if pages free up later. |
| First chunk | Copy each layer's live BF16 rows once and run causal attention. A single-chunk prompt can consume projections directly. |
| Continuation | Append just the new interval. Use right-aligned mode 3 TND when the template is compatible, or the existing BSND route. Each query normalizes over its complete visible context. |
| Final chunk | Verify the scheduler interval and prepare the final slot map on the CPU once. After each layer's FIA, issue its existing compressed writes. Commit any SPW suffix in original precision. |
| Successful forward | Verify every reserved layer consumed the interval once. Advance the committed offset or return the whole run after the final layer. |
| Decode | Consume the original persistent cache and existing decode buffers. Other unfinished prompts may retain independent runs. |
| Cancellation, replacement or preemption | Drop the private reservation. A preempted prompt must recompute from zero before it can acquire a new run. |
| Failed forward | Invalidate interrupted ownership. Reject a partial resume that might read incomplete persistent writes. |

The full prompt is reserved because mode 3 FIA requires one chronological K/V view. A multi-chunk final append
is necessary for that view. It is also the writer input, so finalization needs no second full-history copy.
Single-chunk prompts do not write their reserved pages. The allocation unit spans all local layers.
Quantization is issued per layer, but a page run is reusable only after all layers have submitted successfully.
The attention stream orders appends, reads and writes. A stream change adds a device-side stream dependency
before reusing storage. No device completion wait is added to the host path.

## Persistent writer contracts

Full LM4 maps the complete prompt through the existing strip planner. Whole and safely padded strips use the
native batch writer when available. Any padded lanes target unused private slots. SPW uses the scatter contract
for the compressed prefix and commits the last window to the ring at its absolute positions.
E8 uses bounded batches of the existing packet encoder and scatter with int64 destinations.
The compressed prefix length is `max(0, prompt_length - window)`. The ordinary per-chunk SPW eviction map
would miss earlier chunks, so finalization computes its own complete mapping from the CPU mirror.

Non-admitted rows in mixed batches retain compressed ingress and reconstruction. SPW decode rows continue to
use the precision planner and the existing history/recent merge. Pure decode never stages BF16 prompt pages.

The pool separates page reservation, layer views and release from codec selection. Future reconstructed-page
caching would require independent residency, validity and eviction rules. No reconstruction cache is active here.

## Validation

See [Ascend 950 benchmark commands and measurements](turboquant_deferred_benchmark.md).
CPU regression tests use the real codecs and compare each chunk with a causal full-precision attention oracle.
A simulated capture checks buffer identity. Physical FIA accuracy, native writer equivalence, graph replay,
memory peaks and the tradeoff between cheaper continuations and a heavier last chunk require an NPU run.
