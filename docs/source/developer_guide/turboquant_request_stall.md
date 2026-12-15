# Investigating TurboQuant request stalls

## Finding and scope

On `codex/swa-sink` (starting at `2e79a5fc0`), the strongest explanation for a
TurboQuant-only pause on a new request is **reference LM4 prefill encoding**.
`TURBOQUANT_KERNEL_STAGES=scatter,decode` does not enable the native prefill
writer. Every multi-token prefill still quantizes K and V through a Python loop
over token/head rows, followed by device scalar checks. Capturing decode graphs
does not warm away this repeated work. The patch accompanying this note batches
that reference encoder in bounded chunks while preserving its FP32 reduction
trees. It also adds optional host timing scopes.

This is a static attribution with CPU regression evidence, not a measured
attribution of the reported 30 seconds. No Ascend hardware was available.
The host run below distinguishes submission backlog, allocation, compilation,
and native-kernel execution before declaring the hardware issue resolved.

Target configuration: Ascend950PR_9599 with 28 AICs, vLLM 0.30.0,
`/models/Qwen3.5-27B-w8a8-mtp`, TP=1, LM4, `scatter,decode`, and
`FULL_AND_PIECEWISE` or `PIECEWISE`. Scheduler blocks may be padded from
128 to 1024 tokens; kernel views use 128-token blocks. Source line references
below refer to the checkout with this patch, and will drift with subsequent edits.

## Differential request path

| Phase | TurboQuant disabled | TurboQuant enabled with scatter and decode |
| --- | --- | --- |
| Admission and scheduling | EngineCore schedules requests and allocates logical KV blocks | Same scheduler entry; hybrid config can change block geometry, prefix reuse and usable pool capacity |
| KV backing allocation | Dense K/V and recurrent state allocated at initialization; eligible hybrid layouts share backing | Private packed K, packed V and FP32 scale planes carved at initialization; padded hybrid page budget retained |
| Input preparation | Runner builds slots, positions, query lengths and block tables | Same runner plus TQ context lengths, int32 slots, decode plan and tiling upload |
| Qwen attention wrapper | QKV projection, RMSNorm/RoPE, attention, sigmoid output gate, projection | Same wrapper; the selected attention backend changes |
| First uncached prefill | Native reshape/cache and dense TND FIA | Reference LM4 K/V write with this stage selection, then dense TND FIA on original K/V |
| Chunked/cached/mixed prefill | Native paged FIA reads cache with block tables | Reference LM4 write, query padding, packed-page gather, dequantization, inverse rotation, dense mask and BSND FIA |
| Single-token decode | Native reshape/cache and PA/FIA, or captured attention | Native TQ scatter and fused decode if registered; otherwise reference fallback |
| Mamba/GDN layers | Conv/recurrent kernels and state-index metadata | Same GDN implementation, but unaligned cache mode and prefix disabling can change work scheduled |
| Graph dispatch | Captured regions selected by batch descriptor | Uniform single-token TQ decode can be FULL; prefill/mixed attention remains outside full capture |
| Completion | Sampling/output transfer may wait for device work | Same wait can expose an earlier TQ work backlog; the waiting call need not be its origin |

The selection is in `vllm_ascend/platform.py:349`
(`NPUPlatform.get_attn_backend_cls`). The shared wrapper is
`vllm_ascend/patch/worker/patch_qwen3_5.py:52`
(`AscendQwen3NextAttention.forward`). The requested
`patch/worker/patch_mamba_config.py` does not exist: the active file is
`vllm_ascend/patch/platform/patch_mamba_config.py:61`
(`verify_and_update_config`).

The runner chooses `PrefillNoCache` when all computed-token counts are zero,
`DecodeOnly` for single-token steps, and otherwise chunked/cache-hit/speculative
states in `worker/model_runner_v1.py:1755` (`_build_attn_state`). TQ dispatch is
`attention/turboquant_v1.py:1127` (`forward_impl`). Thus a fresh isolated request
can stall in encoding **without ever taking the dense cache gather path**.

## Root cause ranking

All paths in this section are relative to `vllm_ascend/` unless specified otherwise.

1. **Highest: reference prefill encoder launch amplification, followed by waits.**
   `attention/turboquant_ops.py:413` (`reshape_and_cache_prefill`) only takes the
   native batch writer when `reshape_and_cache` is enabled and registered.
   `scatter,decode` reaches `_reference_reshape_and_cache_prefill` at line 542,
   `attention/turboquant_reference_cache.py:218` (`write_slots`), then
   `attention/turboquant_codec.py:205` (`quantize_lloyd_max`). Before this patch,
   the latter looped once per flattened token/head row. Each row submitted its
   reduction, normalization, 15 threshold comparisons, casts and assignments.
   A 2048-token, four-KV-head prefill has 8192 rows for **each** K/V plane,
   repeated for every full-attention layer. `bool(valid.all())` and
   `int(slots.max())` at `turboquant_reference_cache.py:239,251` wait for NPU
   results after encoding has already been submitted. Baseline does neither
   LM4 encoding nor these checks. This fits an idle-to-prefill pause and smooth
   subsequent native decode; it does not by itself prove a fixed 30-second delay.

2. **High for mixed or chunked requests: dense reconstruction of the padded table.**
   `attention/turboquant_v1.py:1048` (`_forward_mixed`) calls
   `_gather_dense_kv` at line 823. It passes every block-table column, not just
   the active context. `attention/turboquant_reference_cache.py:448`
   (`gather_pages_nz`) constructs int64 byte offsets and gathers both packed
   planes for that extent. Dequantization/inverse rotations materialize FP32
   and model-dtype tensors, followed by masked dense K/V; mixed attention also
   allocates padded queries and a `[B,1,Qmax,KVpadded]` boolean mask.
   `attention/turboquant_ops.py:746` (`_validate_block_tables`) performs device
   reductions and Python `bool` checks per layer. For illustration, B=1,
   KVpadded=131072, Hkv=4, D=256 gives 512 MiB for **one** int64 byte-offset
   tensor alone, before gathered values and dense operands. Baseline uses
   paged FIA and does not reconstruct the cache. Distinguish this case by
   `gather`/FIA scopes and allocator events. A follow-up should bound gathers
   using existing CPU sequence lengths and validate scheduler mirrors once,
   while keeping FULL decode metadata addresses stable.

3. **Medium, requires runtime evidence: first-use compilation or allocation of
   eager TQ-only tensor operations.** New prefill shapes exercise the encoder,
   indexing, reconstruction and BSND FIA outside FULL attention capture.
   `compilation/acl_graph.py:156` (`ACLGraphWrapper.__call__`) captures an entry
   if its descriptor has no graph; it does not recapture every sequence-length
   or block-ID change. `compilation/compiler_interface.py:290`
   (`AscendCompiler.compile`) uses the fusion-pass compiler by default;
   npugraph_ex compilation is a separate opt-in branch. A successful startup
   capture therefore neither proves nor disproves first-use compilation of
   later eager operator shapes. TQ native ops are prebuilt direct launches in
   `csrc/attention/turboquant/bindings/torch_ingress.cpp:229` and
   `torch_decode.cpp:319`; there is no Python JIT compiler in those launch paths.
   Attribute 30 seconds to compilation only with recompile/capture logs or a
   matching compiler/runtime timeline. A repeatable cost on identical requests
   points more strongly to repeated work or waits than a one-time cache miss.

4. **Medium as an amplifier, lower as a fixed timer: hybrid capacity and prefix loss.**
   `patch/platform/patch_mamba_config.py:225` leaves ordinary TQ hybrid caches
   unaligned, disables prefix caching at line 240, and sets the Mamba block
   length from max model length at the end of the function. Identical repeated
   prompts can therefore require more prefill than a prefix-enabled baseline.
   `worker/model_runner_v1.py:4765` (`_as_turboquant_spec`) pads packed pages to
   the dense hybrid page budget. `_allocate_kv_cache_tensors` at line 5209
   excludes TQ from shared Mamba backing; `worker/worker.py:671`
   (`_scale_kv_cache_memory_for_multi_group`) accounts for private per-layer
   allocations. Less effective capacity can cause chunking, preemption and
   recomputation under load. These are configuration/startup changes, not a
   new multi-gigabyte KV allocation at each request. Check scheduler token
   counts and preemption logs before treating this as a scheduler deadlock.

5. **Lower for the reported ordinary path: metadata staging and native decode.**
   `attention/turboquant_metadata.py:100` preallocates decode device buffers and
   plans up to max requests. `_get_decode_launch_buffers` at
   `attention/turboquant_v1.py:992` returns views; it does not grow workspaces
   when context/block counts change. `_refresh_context_lens` at metadata line
   407 requires CPU lengths, uploads them, and records an event. `_staging_slot`
   at line 456 allocates fresh **host** pinned storage if its previous upload
   is pending; it does not synchronize the event. `_refresh_tiling` at line
   492 calls `npu_turboquant_build_decode_tiling`, whose binding at
   `csrc/attention/turboquant/bindings/torch_decode.cpp:338` allocates a pinned
   CPU descriptor and copies it asynchronously at line 403 on each step.
   These can show allocator pressure, but the code contains no 30-second timer.
   Native decode constants use cached, initially blocking H2D transfers
   (`torch_decode.cpp:283,305`), normally warmed by startup decode capture.
   The binding caches the available AIC capacity per device at line 95; the
   current hardware-aware plan must be present in the deployed extension for
   the 28-AIC device. If a long native kernel appears, inspect its device trace
   and CANN errors rather than calling it host compilation.

Two conditional causes can dominate this ranking:

- `TURBOQUANT_PROFILE=1`: `InferenceTelemetry.run` in
  `attention/turboquant_telemetry.py:196` creates, steps, closes and exports a
  profiler session per eager attention-layer invocation. This adds repeated
  profiling/export work; keep it off for latency measurement and use the
  worker-wide profiler instead.
- `VLLM_ASCEND_TURBOQUANT_VALIDATE_SLOTS=1` adds
  diagnostic readbacks. Slot validation explicitly transfers device slots and
  tables to CPU in `attention/turboquant_metadata.py:337`. Keep these off for
  the latency control. The reference gather's block-table scalar checks are
  unconditional by default and have no corresponding environment switch.
  TRACE adds logging overhead too; first reproduce without
  instrumentation, then collect one short trace.

## Allocation and synchronization audit

| Location and function | Allocation or host interaction | When it occurs |
| --- | --- | --- |
| `worker/model_runner_v1.py:4868`, `_carve_turboquant_planes` | Views of allocator-owned K/V/scales and optional BF16 reserve | Cache initialization; no extra per-request planes |
| `attention/turboquant_v1.py:442`, `_ensure_scale_cache` | Fallback `torch.zeros` scale plane only if caller provides two planes | Once per impl; production allocator provides three; look for its warning |
| `attention/turboquant_v1.py:430`, `_bind_codec_constants` | Emulator signs, Hadamard, rotation matrix and codec tables | Once per layer/device; lazy initial use can miss dummy forwards with no metadata |
| `attention/turboquant_codec.py:205`, `quantize_lloyd_max` | Threshold upload, codes/scales, bounded comparison scratch | Every reference prefill K/V encoding; formerly thousands of per-row temporaries |
| `attention/turboquant_reference_cache.py:218`, `write_slots` | Slot dtype conversion, min/max/validity checks, NZ offset tensors and advanced-index writes | Every reference write; implicit scalar synchronization even without `.item()` spelling |
| `attention/turboquant_v1.py:1100`, `_mixed_query_layout` | CPU tensor/cat/repeat_interleave, pinned upload | Once per metadata object, shared across its layers; repeated on later steps |
| `attention/turboquant_v1.py:823,1048`, gather/mixed paths | Dense reconstruction, casts/where, padding and masks | Every affected attention layer/step; sequence and batch dependent |
| `attention/turboquant_metadata.py:227`, `_build_backend_metadata` | Int32 prefill slot cast; optional `.tolist()` planning readback | Strip planning readback only when native `reshape_and_cache` is selected; not with just `scatter,decode` |
| `compilation/acl_graph.py:296`, `ACLGraphWrapper.__call__` | Current-stream synchronization before applicable FULL replay | Shared baseline/TQ ordering barrier; can expose previously queued TQ work; retain it |
| `ops/gdn_attn_builder.py:724,770`, metadata build | `.item()` calls on explicitly CPU draft/query metadata | Shared GDN path; CPU scalars are not NPU readbacks |
| `ops/gdn.py:231`, `_probe_fused_chunk` | One-time capability probe includes NPU synchronization | Shared path, not unique to TQ; warmup hooks at lines 361/364 are no-ops in this checkout |

`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True` does not remove any of these
tensor allocations or scalar waits. A slow allocation might be acquiring new
backing or waiting for earlier work; correlate allocator activity and the NPU
timeline. An OFF/ON allocator comparison is useful only after matching the
scheduled work and keeping memory limits constant.

The scheduler's 1024-token page and attention's 128-token kernel view must not
be conflated. `_reshape_kv_cache_tensors` at runner line 5694 uses
`turboquant_plane_views` and the runner's kernel block-table geometry. Expanding
one scheduler page into eight kernel pages changes indexing and padded extents;
it does not allocate those eight pages afresh on each request. There is no
serving-time call to `turboquant_repack_strip_to_nz_tiled`: native ingress writes
NZ directly, and the reference writer uses NZ offsets when scatter/decode are
selected. This audit found no whole-cache repack in the ordinary serving path.

## Separate check for BF16 sink and tail

The model being hybrid does **not** enable private exact KV storage.
The sink/tail analysis below applies to `turboquant_legacy_sink_tail:true`.
For `turboquant_hybrid:true` see the [sliding precision window](swa_sink_prefill.md).
With either policy enabled, the platform
rejects MTP/speculation, metadata reports no full attention graph support, and
the backend requires eager attention. The MTP suffix in a model directory name
alone does not enable speculative decoding. Ordinary TQ also rejects a
multi-query-per-request decode descriptor in metadata `_reject_multi_token_steps`.

If the option is explicitly on, the runtime allocation story is different:

- `attention/turboquant_hybrid_metadata.py:148`, `TurboQuantHybridMetadataBuffers.build`:
  persistent device buffers, host planning/clearing/uploads each batch, fresh
  pinned host buffers if prior DMA is pending, and per-build event objects.
  Its `.tolist()` operations read validated CPU scheduler mirrors.
- `attention/turboquant_hybrid_cache.py:31`, `TurboQuantSwaSinkSlots`: bounded
  request slots, CPU batch-slot tensor, checkpoint copies on publication/restore;
  BF16 sink/tail backing is reserved at initialization.
- `attention/turboquant_v1.py:480`, `_forward_hybrid`: loop over request/block
  chunks, demote a completed page before ring reuse, copy current K/V, gather
  BF16 window pages, compute window/history attention and merge in FP32.
- `attention/turboquant_ops.py:868`, `fused_decode_with_lse`: **per-chunk device
  allocations** of context lengths, tiling, workspace, rotated query, output
  and contiguous expanded block tables. Split counts of one fall back to
  gathered dense history. These are real optimization targets if this option
  is active; they are not the ordinary decode buffers audited above.
- E8 codebook searches and E8 packet workspaces are irrelevant to LM4.

## Host diagnostics

### Controlled runs

Keep weights, TP, tokenizer/prompt, generation length, scheduler limits,
speculation settings, allocator configuration and graph mode fixed. Run:

1. Baseline: `ENABLE_TURBOQUANT=0`, with both quant-mode aliases unset and
   `additional_config.turboquant_hybrid` absent/false. Leaving LM4 explicitly
   selected while disabling TQ can be rejected by configuration validation.
2. TQ: `ENABLE_TURBOQUANT=1 TURBOQUANT_QUANT_MODE=LM4
   TURBOQUANT_KERNEL_STAGES=scatter,decode`.
3. Repeat with prefix caching disabled on both. Also match the resolved
   scheduler block size (1024 if the reported TQ startup resolves to that),
   token budget and usable KV capacity where possible. Record both original
   and matched controls, since configuration changes are part of the observed
   difference. Record resolved startup settings, not just CLI arguments.

First repeat an identical isolated prompt after idle, then change prompt
lengths around 127/128/129 and 1023/1024/1025. Test a new prefill arriving during
decode separately; this selects mixed work. The existing completion probe can
produce exact token-length prompts:

```bash
cd /workspace/vllm-ascend
python benchmarks/scripts/probe_turboquant_completion.py \
  --lengths 127 128 129 1023 1024 1025 --max-tokens 16 \
  --output-dir /tmp/tq-control
```

It records complete responses, not TTFT. Use the same saved `.request.json`
files for ON/OFF requests. Measure first **nonempty streamed token**, not
HTTP headers, when collecting TTFT. Keep profiler export outside the measured
request interval.

### Lightweight phase timing

Restart the server with the patch and the existing diagnostic flag:

```bash
TURBOQUANT_PROFILE=0 \
VLLM_ASCEND_TURBOQUANT_TRACE=1 \
VLLM_ASCEND_TURBOQUANT_VALIDATE_SLOTS=0 \
vllm serve /models/Qwen3.5-27B-w8a8-mtp YOUR_EXISTING_ARGUMENTS \
  2>&1 | tee /tmp/tq-phases.log
```

`YOUR_EXISTING_ARGUMENTS` means the actual working command's arguments, not a
literal argument to pass. Retain the ON or OFF environment from the selected
control; the tracing flag also works when TQ is disabled. The new
`TurboQuant phase begin/end` messages bracket runner state update, input
preparation, metadata build, model forward, reference LM4 encoding, prefill
write, scatter, gather and FIA/native decode submission. `host_ms` includes
implicit blocking but does **not** await device completion. Nested durations
overlap; do not sum them. Captured graph bodies bypass these Python hooks on
replay, so a missing per-op span during FULL decode is expected.

Interpret the last BEGIN and its matching END for the stalled request:

- Encoder/prefill write is slow: launch backlog and its scalar checks lead.
- Gather is slow: examine validation readbacks, padded extent and memory use.
- FIA is slow only at new shapes: examine its host workspace/tiling/operator
  initialization before assuming Dynamo recompilation.
- Metadata is slow: examine pinned allocation, tiling upload and diagnostic
  readbacks; context-length buffers themselves are persistent.
- Model forward is slow while inner submissions are short: inspect the NPU
  timeline and FULL replay's ordering barrier.
- No runner BEGIN during the pause: instrument EngineCore/scheduler admission
  or executor transport; the pause precedes worker execution.

For the last case, add `time.perf_counter()` begin/end logs around
`scheduler.schedule()`, `model_executor.execute_model()` and the existing
future-result retrieval in the deployed upstream EngineCore (`step` or
`step_with_batch_queue`), and around scheduler `kv_cache_manager.allocate_slots`.
Preserve `non_block=True`; time submission and the existing wait separately.
Do not introduce a new future wait or device synchronization. The local upstream
checkout has those EngineCore entry points in `vllm/v1/engine/core.py:703,750`
and allocation in `vllm/v1/core/kv_cache_manager.py:400`; confirm locations
against the host's v0.30.0 source rather than copying these line numbers blindly.

### One worker wide CPU and NPU profile

Add the existing worker profiler configuration to the working server command:

```bash
--profiler-config '{"profiler":"torch","torch_profiler_dir":"/tmp/tq-profile","torch_profiler_with_stack":false,"torch_profiler_with_memory":true}'
```

Then profile one request after the server is ready:

```bash
curl -fsS -X POST http://localhost:8000/start_profile
curl -fsS http://localhost:8000/v1/completions \
  -H 'Content-Type: application/json' \
  --data-binary @/tmp/tq-control/tokens-1025.request.json \
  -o /tmp/tq-control/profiled-response.json
curl -fsS -X POST http://localhost:8000/stop_profile
```

Use the server's authentication headers if configured. This is the
`TorchNPUProfilerWrapper` in `vllm_ascend/profiler/torch_npu_profiler.py:34`,
with a single session spanning the request rather than one session per layer.
TRACE also adds `turboquant::...` CPU ranges. Compare ON/OFF CPU operator counts,
allocation events, H2D/D2H and synchronization calls, long device tasks and
gaps between host launches. A long host wait can be draining a large queue of
small encoder kernels. If memory profiling perturbs reproduction, repeat the
short capture with `torch_profiler_with_memory=false`.

For compilation evidence, set existing `TORCH_LOGS=recompiles,graph_breaks`
and `VLLM_LOGGING_LEVEL=DEBUG` in a separate run. Mark request start with
`touch /tmp/tq-request-start` and inspect new files without deleting caches:

```bash
find /root/.cache/vllm/torch_compile_cache/ -type f -newer /tmp/tq-request-start
find /root/ascend/log/ -type f -newer /tmp/tq-request-start
```

Look for capture/compile messages and CANN task errors at the same timestamps.
Cache file modification alone is supporting evidence, not proof of compilation
on the critical path. The default compiler's fusion-pass branch does not imply
that every TQ tensor operation is compiled by AscendCompiler.

### Isolate reference encoder cost

```bash
python benchmarks/scripts/benchmark_turboquant_lm4.py \
  --device npu:0 --rows 4 128 512 8192 --iterations 3 --compare-rowwise
pytest -sv tests/ut/attention/test_turboquant_live_write_npu.py \
  -k lm4_batched_prefill
```

The benchmark prints separate host submission and synchronized completion
medians without loading model weights. Rowwise mode intentionally recreates
the former row-count scaling and can be slow. It does not time the complete
model, rotation, cache writes or request scheduling. Synchronization belongs
only in this isolated benchmark, not between production attention layers.

## Fix and validation

The implemented fix changes only reference LM4 encoding: process up to 128
rows per chunk, keep the exact per-channel butterfly/half-fold additions, and
bound `[rows, channels, 15]` FP32 threshold scratch (about 1.875 MiB at D=256).
It preserves stage selection, NZ packing, scales, graph addresses, Mamba page
accounting and the native launch ABI. No environment variable or mutable global
state was added. Optional timing uses the existing TRACE flag and adds no
explicit device synchronization or tensor readback.

Device-free verification: **889 passed, 4 skipped**. Tests compare strided,
zero and wide-dynamic-range panels across chunk boundaries against scalar row
encoding; the reduction itself has an independent scalar FP32 oracle. Timing
tests cover disabled mode, capture bypass, results and exceptions. For 512
rows of D=256 key encoding, CPU dispatch counting fell from **23,558 to 194**
tensor operations. A separate CPU microbenchmark measured approximately
11.5 ms batched versus 195.3 ms rowwise for K, and 11.9 versus 173.8 ms for V.
These are local CPU observations, not Ascend latency claims.

Native source inventory hashes match
`C:/Ascend/turboquant-core/src/turboquant` using `scripts/check_turboquant_sync.py`.
The shared native implementation corresponds to
`src/turboquant/ingress/native/turboquant_reshape_scatter.cpp`,
`src/turboquant/decode/native/turboquant_fused_decode.cpp` and
`src/turboquant/common/turboquant_capacity.h` in turboquant-core; Python reference
prefill and Torch bindings belong to the plugin, not core. No core source was
changed. This audit does not certify kernel event scheduling or device liveness.

Ruff lint and formatting checks pass for all 11 changed Python files, as do
Markdown lint and `git diff --check`. The required `bash format.sh ci` could
not complete here: the Windows checkout has CRLF in that script, and an
in-memory LF-normalized attempt found no `pre-commit` in the Bash environment.
The full repository/NPU checks remain for the configured Linux environment.

On hardware, require device parity plus matched request TTFT/inter-token
measurements with TRACE off before declaring the stall fixed. If the remaining
delay lands in mixed reconstruction, bound that path next; if it lands in
native decode, investigate its kernel timeline/resource plan. Adding
`reshape_and_cache` is a useful diagnostic native-prefill alternative, but its
current strip planner reads device slot mappings back to the host, so enabling
it is not equivalent to eliminating all prefill synchronization.
