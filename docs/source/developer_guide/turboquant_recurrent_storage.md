# TurboQuant recurrent storage

On eligible V2 workers, LM4 and E8 reserve recurrent storage according to `--max-num-seqs`.
Increasing retained context adds compressed attention capacity without adding GDN rows.
The worker selects this layout automatically. It requires no additional configuration.

## Physical ownership

The scheduler continues to allocate, release and account for global IDs in every group.
The worker uses the existing persistent request index only for recurrent addresses.
The batch position can change between submissions.

```text
Scheduler output                  Worker block tables                    Storage
attention global ID b  ---------> b -----------------------> LM4 pages 8b through 8b+7
                                    \----------------------> E8 block b, 16 tiles per head and plane
GDN global IDs         ---------> keep in logical CPU mirror
V2 request index r     ---------> r+1 in each GDN group ---> private layer regions in one slab
padding or null redirect -------> 0 -----------------------> each layer's reserved null row
```

The diagram uses a 1,024-token attention block. Only admission or replacement changes the
recurrent entries. The existing staged writer and gather handle the projected rows.
GDN convolution and recurrence receive their usual indices. Graph buffers and kernel signatures
stay unchanged. A group offset would require special handling for profiling inputs that directly
write the same indices to all groups. Private layer regions also isolate their null rows.

```text
free V2 index -> admit from token zero -> active <-> paused or unscheduled
                                             |
                      finish or preempt -----+--> release index -> fresh prefill
                      failed submission -----+--> invalidate -> require recomputation
```

V2 releases finished and preempted requests before admitting replacements. Its LIFO free list
immediately returns the same row for a streaming update. The runtime checks the retained state IDs
and submitted token count before accepting a continuation. A valid continuation keeps its precision
ring. Fresh prefill masks ignore old row contents, including on one-token prompts.
The worker orders reuse on its execution stream and inserts a device-side dependency when streams change.
Exhaustion follows the existing request limit. No second free list or device translation table is needed.

**Streaming limitation.** An early stop with asynchronous input streaming can discard an already
submitted token. A single GDN row cannot rewind. A continuation at the discarded position raises a
worker error. Recovery requires recomputation from token zero. The worker does not automatically
reschedule that request. Avoid asynchronous resumable input that can rewind on this experimental path.
Ordinary output streaming does not replace the input request.

## Eligibility and budget

The bounded layout requires local, layer- and block-compact groups on a single pipeline stage,
standard Ascend worker tables, homogeneous GDN states and a single state block spanning the model
length. Both the resolved configuration and the state spec must use Mamba mode `none`.
Prefix caching, speculative blocks, prefill checkpoints, ReplaySSM, context parallelism, KV transfer,
microbatch overlap, HiSparse and explicit block-count overrides exclude this path.
Existing compatibility rules for attention, precision windows, legacy sink/tail and deferred prefill
still apply. E8 precision windows can use bounded state. LM4 precision windows and legacy sink/tail
keep their existing storage policies.

| Mode | Lifetime and allocation |
| --- | --- |
| `none` | With the checks above, each request retains one state per layer, including while paused. No extra decode or asynchronous row is needed. |
| `align` | A working set of two blocks plus speculative and checkpoint blocks does not bound cached prefixes or copies. Keep global addressing. |
| `all` | Upstream v0.34.0rc1 does not expose this mode. A history of checkpoints can scale with context. The planner retains its prior layout if given such a spec. |

For `M` global IDs including null, `R` configured requests, `L` GDN layers and aligned state stride `S`,
the fixed slab uses `L × (R + 1) × S` bytes. Each layer starts at its ordinal times
`(R + 1) × S` bytes. The worker subtracts this cost once with the exact rings and any deferred reserve,
then divides the remaining budget by the per-ID attention cost. Scheduler group width and logical
page charge stay unchanged. Both budgeting and allocation call `get_turboquant_cache_plan`.

For Qwen3.5-27B at TP1, BF16 convolution and FP32 recurrent state, `S = 3,207,168` bytes.
With 48 GDN layers and eight configured requests, 384 live records plus 48 null records
cost 1.290344 GiB. Each additional configured request costs 153,944,064 bytes.
For 16 attention layers, the old shared ordinal pool costs `16 × M × S`.
The fixed slab is larger when `M < 3 × (R + 1)`. Size the sequence limit for the intended concurrency.
These are raw allocation requirements. Actual HBM use, device accuracy and replay performance
require hardware qualification.
