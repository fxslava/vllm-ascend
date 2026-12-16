# TurboQuant CPU coverage audit

## E8 and LM4 update

Qwen CPU generation now covers E8 packet storage across 64-token packet and
128-token page boundaries. The nibble codec rejects E8. The historical findings
below describe earlier revisions. A two-KV-head Qwen run cannot validate the
four-head native LM4 writer. Use a matching model on hardware for that test.

## Release 34 V2 update

Feature a97eb1937 adds the packed backend, selector, V2 cache allocation,
metadata, retention and graph policy. The legacy runner flag no longer
rejects precision mode. The CPU Qwen harness still runs the Transformers
reference path. It does not exercise engine scheduling or NPU operators.
Run the device-free suite separately to check the V2 helpers and read
operator schemas from the original checkout without building kernels.

```powershell
& C:\Ascend\r34-env\Scripts\python.exe tests/ut/attention/run_turboquant_device_free.py -q --tq-bindings C:\vllm-ascend\csrc\attention\turboquant\bindings\torch_bindings.cpp
```

## Historical coverage before the V2 port

Compared release 5e7e865d9 with feature c7df0c12c, shim a999ca057 and
integration d95c2a44a. [Run the focused suite](README.md) with the isolated
interpreter. The suite grew from 9 to 41 cases, including two cases from the concurrent feature merge. It uses no checkpoint, engine,
accelerator runtime or remote services. The tiny hybrid test uses randomly
initialized Qwen3.5 layers and a tokenizer stub. It tests cache behavior,
not language quality.

## Scope and evidence

The feature branch adds the shared package marker, config and plan, four
attention modules, environment readers and a test. The additional modules
in the reference working copy under C:/vllm-ascend are outside that commit.
The matrix distinguishes tested functions from missing ports. Test names
refer to functions under tests/ut/attention. Proposed tests are marked Next.

| Component | Scenario | Covered on CPU? | Gap or risk | Target test |
| --- | --- | --- | --- | --- |
| envs.py, turboquant/config.py | Explicit enable, latent dtype, legacy INT4 dtype, canonical and legacy codec flags | Yes | The INT4 string maps to LM4. Uniform uses 0 or UNIFORM. | test_cache_predicates, test_launch_snapshot, test_conflicting_cache_modes |
| turboquant/plan.py | Bound snapshot, spec mismatch, block specialization, E8 precision exception | Yes | Real selector and registration probes remain outside the harness | test_retention_and_spec, test_launch_snapshot, test_e8_precision_and_spec |
| Runtime plan and dispatch | Frozen precision window, injected plan conflict, invalid spec windows and retention flags | Yes for validation | No slot builder or cache write ordering | test_bound_precision_dispatch, test_engine_retention_controls_metadata |
| attention/turboquant_config.py | Kernel stages, FIA version, slot validation flag, split and scratch bounds | Partial | Flag parsing does not validate live slot IDs or native tiling | test_launch_snapshot, test_decode_capacity |
| attention/swa_sink_prefill.py | Auto visibility versus precision, invalid options, incompatible runner, parallelism and speculation | Yes for policy | No production mask builder in this port | test_visibility_defaults_and_runner_guards, test_invalid_retention |
| attention/turboquant_layout.py | Three-plane INT4, E8 packet geometry, raw bytes, alignment, padding and page counts | Yes for geometry | Head-major RAM pages are a different physical layout from native views | test_padded_budget, test_invalid_e8_geometry, test_inconsistent_plane_counts |
| Scale views and NZ ingress | Slot-major and plane-major zeroing preserves adjacent pages | Partial | No native scatter, copy or NZ conversion | test_scale_page_isolation |
| attention/turboquant_codec.py | Signed nibble order, zero rows, uniform and LM4 scales, K/V folds, round trip | Yes for reference | Native rounding and threshold parity remain open | test_signed_nibble_order, test_codebook_vectors, test_frozen_plan_codec |
| E8 codec and reader | Plan, packet dimensions, rejection of E8 generation | Partial | No label encoder, packet reader or dequantization in this port | test_refuse_unsupported_dispatch. Next test_packet_roundtrip |
| RAM page pool | Lazy allocation, page crossing, layer separation, dtype, device and overflow | Yes | Fixed batch and append-only. No block eviction or request reuse | test_cache_pages, test_cache_validation, test_decode_after_full_page |
| Qwen3.5 hybrid layers | Dense and LM4 prefill plus two decode calls, linear state, dense full-prefix replay | Yes | Transformers state is independent of the vLLM Mamba allocator | test_hybrid_cached_generation |
| Scoped torch_npu shim | Module and stream restoration, synchronization, CPU GQA, causal and supplied masks | Yes for shim | Qwen uses PyTorch SDPA directly. No FIA, events or graph capture | test_scoped_shim, test_causal_attention, test_masked_mixed_rows |
| turboquant/capabilities.py, selector patch | Backend routing and capture eligibility | No, absent | Unsupported parallel variants could select the wrong backend | Next test_selector_rejections |
| turboquant/layout.py, capacity.py, worker allocation | Fixed reserve, alignment, shared Mamba pool and scheduler inversion | No, absent | Page arithmetic alone misses double charging and overcommit | Next test_budget_boundary |
| turboquant_precision.py | Window clipping and exact block policy | Policy only | Ring wrap, overwritten history and request ownership untested | Next test_precision_wrap |
| turboquant_hybrid_cache.py, hybrid_metadata.py, hybrid_attention.py | BF16 sink-tail policy and conflicts | Policy only | Exact BF16 data, history boundaries, page release and reuse untested | Next test_sink_tail_reuse |
| turboquant_metadata.py, ingestion.py, prefill_workspace.py | Prefill, decode and mixed rows | Partial | Mask supplied by test. No builder for token partitions, padding, offsets or stale slots | Next test_mixed_metadata |
| turboquant_v1.py, ops.py, reference_cache.py, nz_ingress.py, telemetry.py | Backend dispatch, fallback, block moves and tracing | No, absent | Shim cannot establish backend dispatch order or operator parity | Next test_dispatch_order |
| Release latent KV package, V2 worker and Triton finalize | Existing release functionality | Separate suite | Pre-existing tests under tests/ut/quantization/methods/kv_cache/turboquant and tests/ut/worker/test_turboquant_v2.py were outside this run | Run release fixtures in a compatible engine environment |

## Historical risks and next CPU cases

1. **E8 fallback.** Directly encoding a 256-element arange row with
   TurboQuantEmulator in modes 2 and 0 produced identical bytes and scales.
   The quantizer branches only on mode 1. Keep the CPU guard until an E8 path
   exists. Reject unsupported modes at the codec boundary or implement a
   separate codec. Test label and FP32 scale offsets across rows 63, 64 and 65.
2. **Retention.** With GQA disabled and turboquant_hybrid enabled, the planner
   reports precision with a zero window. Check the intended disabled policy
   before enabling any allocator based solely on uses_exact_cache. Once the
   reference helpers land, test window minus one, window and window plus one,
   multi-wrap writes, two interleaved requests and release/reuse with sentinels.
3. **Capacity.** Verify that a budget one byte below the cost of N blocks
   cannot admit N, including BF16 reserves, padding and shared linear state.
   The harness reserves prompt length plus requested tokens even though the
   last sampled token is never appended. At an exact page boundary this can
   reserve an extra page. Report allocated and populated counts separately.
4. **Metadata.** Exercise decode-only, chunked prefill and mixed batches with
   reordered requests, padded rows, invalid slots and empty partitions.
   Compare offsets and history lengths to explicit per-request expectations.
   Use call recorders for ordering once the host dispatch logic is available.

Keep CANN registration, real stream events, capture/replay, native E8 and FIA
numerics, device memory peaks and throughput on simulator or hardware.
The shim exposes synchronous CPU stream substitutes and a reference attention
function. Adding no-op native kernels would hide dispatch and layout errors.
