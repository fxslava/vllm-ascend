# TurboQuant Python migration to v0.34.0

## Sources and scope

The reference checkout at C:/vllm-ascend stays on codex/swa-sink at 5b3d3a54d655cc33805f7b833e2eb746ed573251 with its local edits. Its base was v0.30.0 (c09d3e20b9c45c80b34ae3781440d90904a44023), with core ced6857afa0ea7b2e3f0846a62e1394e90f15607. Earlier commits supplied the GQA implementation, native dispatch seams, exact retention, E8, SWA masking and piecewise graph support. The working tree supplied the Phase 0–3 changes including selector isolation, plans, capacity and runtime wiring. The inventories below separate those sources.

The target checkout at C:/Ascend/vllm-ascend uses plugin 5e7e865d904ea52aacca8216be03f8da8f70c4e2 with core c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15. The previous feature tip e31347801 included nine files for policy, environment, visibility and the reference codec. The previous integration tip db645d98c already contained that work and the isolated CPU shim. This port uses the commit hash as the release anchor.

## Release API mapping

| Earlier path or contract | Release 34 migration |
| --- | --- |
| worker/model_runner_v1.py allocation and reshape | worker/v2/attn_utils.py converts eligible full specs after customization, allocates packed pages, and binds views through the V2 cache initialization path. worker/v2/turboquant.py owns request slots, checkpoint pages and state views. |
| worker/worker.py budget and homogeneous pages | CacheCapacityPlan uses each layer spec, largest scheduler group, private physically allocated pages, separate fixed reserves and eligible compact E8/Mamba storage. The existing model-specific latent planners keep their precedence. |
| worker/utils.py block operations | V2 zeroing in worker/v2/utils.py and copy views in patch/worker/patch_model_runner.py expose packed planes and scales while excluding private exact rings. |
| V1 request lifecycle and resumed IDs | worker/v2/model_runner.py tracks new requests, preemptions, finished IDs and cached block deltas. V2 model_states/default.py passes batch order for CPU metadata. Scheduler blocks expand to kernel blocks. Prompt extensions stay out of decode-only replay. |
| Legacy runner toggle and selector caching | Release 34 uses V2. The old flag no longer rejects the plan. The selector wrapper bypasses upstream caching for enabled packed GQA. The latent dtype and dense paths retain release dispatch. Engine config carries codec and retention. |
| Attention and graph APIs | Kernel sizes accept a cache spec. Metadata incorporates release PCP layout and encoder-only handling, SWA mask buffers and backend metadata. The graph path retains release context guards and the packed capture restrictions. |
| Recurrent and hybrid handling | Ported Mamba padding, mixed state strides, compact pooling and scheduler checkpoint logic. Retained the release causal_conv1d_update_varlen and Triton patch in place of the old causal_conv1d_update_npu ABI. |

## Verification and limits

The release interpreter was C:/Ascend/r34-env/Scripts/python.exe. The CPU/RAM suite passed 41 tests across test_cpu_tq_contracts, test_tq_plan_codec, test_cpu_tq_runtime and test_cpu_tq_qwen using pytest --noconftest. The device-free runner passed 1,005 tests in 72.96 seconds with --tq-bindings pointing to C:/vllm-ascend/csrc/attention/turboquant/bindings/torch_bindings.cpp. The four CUDA-only tests skipped. The first integration run caught a missing imported fixture. Feature ebfe3aa37 added it and eight scheduler and ownership tests. Ruff check, Ruff format --check and compileall passed on all 81 changed Python files. Git whitespace checks passed for both deltas.

Offline tests.cpu_tq.qwen used C:/models/Qwen3.5-2B and CPU float32, six full layers and 18 recurrent layers. KV block size was 128 and recurrent state was 20,643,840 bytes in every run. Exact outputs follow below. This exercises the Transformers CPU harness and reference codecs only.

- Full engine verification remains open. The interpreter lacks vLLM. Exercise the pinned scheduler, real config validation and backend import, multi-process plan serialization, engine restart, cache sharing and prefix lifecycle with the complete runtime. Check that worker-only state stays local.
- 950PR and GQA V2 need live allocation and memory-budget measurements, prefill/decode, preemption, mixed batches, E8 packet and scale parity, precision rings, BF16 checkpoint reuse, block operations and graph capture/replay. The release tree lacks the original native GQA binding sources. Real operators must be supplied by a compatible build. Parsing schemas does not prove registration or device execution.
- 910B needs MLA, DSA C4 and SFA regression coverage on hardware. The CPU tests do not validate native latent execution, device performance or numerical parity.
- No native source, build integration or shim was copied to the feature branch. Retired V1-only tests, older host build checks and general test infrastructure were excluded. The listed source-only files are an audit inventory, including replaced implementations and device tests. Device benchmarks and full repository tests were not run.

## Branch direction

All new commits are local and signed off. Both feature and shim descend from the pinned release with zero intervening merge commits. Both are ancestors of the integration tip. The production Python trees of integration and feature match. There is no release-to-integration diff under csrc/attention/turboquant. The reference checkout has no working changes there.

- codex/tq-plan-codec-r34 at ebfe3aa3787966c6faf9ee5636090239a11a253d
- shim/cpu-torch-npu-r34 at a999ca0571526f9856acafd86bf5784a657a6423
- test/cpu-tq-r34 at 50cd9fa9e1e7b8849c1140f27292d7a095a393ab

## New commits with parents

```text
50cd9fa9e d35ced0f9 test(cpu): verify release 34 retention with the V2 runner and document coverage
d35ced0f9 59b8293f3 ebfe3aa37 test(cpu): merge release 34 cache ownership tests
ebfe3aa37 a97eb1937 test(turboquant): include the cache spec fixture and scheduler ownership checks
59b8293f3 db645d98c a97eb1937 test(cpu): integrate release 34 TurboQuant V2 migration
a97eb1937 e31347801 feat(turboquant): migrate packed GQA orchestration and cache ownership to release 34 V2
```

## Offline Qwen outputs

```text
{"device": "cpu", "dtype": "torch.float32", "codec": "LM4", "block_size": 128, "full_layers": 6, "kv_bytes": 405504, "linear_layers": 18, "state_bytes": 20643840, "prompt_tokens": 24, "cached_tokens": 25, "logits_shape": [1, 248320], "tokens": [57590, 248046], "text": "Paris"}
{"device": "cpu", "dtype": "torch.float32", "codec": "UNIFORM", "block_size": 128, "full_layers": 6, "kv_bytes": 405504, "linear_layers": 18, "state_bytes": 20643840, "prompt_tokens": 24, "cached_tokens": 25, "logits_shape": [1, 248320], "tokens": [57590, 248046], "text": "Paris"}
{"device": "cpu", "dtype": "torch.float32", "codec": "dense", "block_size": 128, "full_layers": 6, "kv_bytes": 3145728, "linear_layers": 18, "state_bytes": 20643840, "prompt_tokens": 24, "cached_tokens": 25, "logits_shape": [1, 248320], "tokens": [57590, 248046], "text": "Paris"}
{"device": "cpu", "dtype": "torch.float32", "codec": "LM4", "block_size": 128, "full_layers": 6, "kv_bytes": 811008, "linear_layers": 18, "state_bytes": 20643840, "prompt_tokens": 155, "cached_tokens": 168, "logits_shape": [1, 248320], "tokens": [16, 11, 220, 17, 11, 220, 18, 11, 220, 19, 11, 220, 20, 248046], "text": "1, 2, 3, 4, 5"}
```

## Earlier committed runtime delta from v0.30.0

```text
M	vllm_ascend/__init__.py
M	vllm_ascend/ascend_config.py
M	vllm_ascend/attention/attention_v1.py
A	vllm_ascend/attention/swa_sink_prefill.py
A	vllm_ascend/attention/turboquant_codec.py
A	vllm_ascend/attention/turboquant_config.py
A	vllm_ascend/attention/turboquant_e8.py
A	vllm_ascend/attention/turboquant_hybrid_attention.py
A	vllm_ascend/attention/turboquant_hybrid_cache.py
A	vllm_ascend/attention/turboquant_hybrid_metadata.py
A	vllm_ascend/attention/turboquant_ingestion.py
A	vllm_ascend/attention/turboquant_layout.py
A	vllm_ascend/attention/turboquant_metadata.py
A	vllm_ascend/attention/turboquant_nz_ingress.py
A	vllm_ascend/attention/turboquant_ops.py
A	vllm_ascend/attention/turboquant_precision.py
A	vllm_ascend/attention/turboquant_prefill_workspace.py
A	vllm_ascend/attention/turboquant_reference_cache.py
A	vllm_ascend/attention/turboquant_telemetry.py
A	vllm_ascend/attention/turboquant_v1.py
M	vllm_ascend/attention/utils.py
M	vllm_ascend/compilation/acl_graph.py
M	vllm_ascend/core/kv_cache_interface.py
M	vllm_ascend/core/single_type_kv_cache_manager.py
M	vllm_ascend/envs.py
M	vllm_ascend/ops/triton/mamba/causal_conv1d.py
M	vllm_ascend/patch/platform/patch_mamba_config.py
M	vllm_ascend/patch/worker/patch_triton.py
M	vllm_ascend/platform.py
M	vllm_ascend/utils.py
M	vllm_ascend/worker/model_runner_v1.py
M	vllm_ascend/worker/utils.py
M	vllm_ascend/worker/worker.py
```

## Reference working tree runtime delta

```text
M vllm_ascend/ascend_config.py
 M vllm_ascend/attention/swa_sink_prefill.py
 M vllm_ascend/attention/turboquant_codec.py
 M vllm_ascend/attention/turboquant_config.py
 M vllm_ascend/attention/turboquant_layout.py
 M vllm_ascend/attention/turboquant_metadata.py
 M vllm_ascend/attention/turboquant_ops.py
 M vllm_ascend/attention/turboquant_precision.py
 M vllm_ascend/attention/turboquant_v1.py
 M vllm_ascend/core/kv_cache_interface.py
 M vllm_ascend/envs.py
 M vllm_ascend/patch/platform/__init__.py
 M vllm_ascend/patch/platform/patch_mamba_config.py
 M vllm_ascend/platform.py
 M vllm_ascend/quantization/methods/kv_cache/turboquant/__init__.py
 M vllm_ascend/utils.py
 M vllm_ascend/worker/model_runner_v1.py
 M vllm_ascend/worker/v2/attn_utils.py
 M vllm_ascend/worker/worker.py
?? vllm_ascend/patch/platform/patch_turboquant_selector.py
?? vllm_ascend/turboquant/__init__.py
?? vllm_ascend/turboquant/capabilities.py
?? vllm_ascend/turboquant/capacity.py
?? vllm_ascend/turboquant/config.py
?? vllm_ascend/turboquant/layout.py
?? vllm_ascend/turboquant/plan.py
```

## Already on the feature branch before migration

```text
A	tests/ut/attention/test_tq_plan_codec.py
A	vllm_ascend/attention/swa_sink_prefill.py
A	vllm_ascend/attention/turboquant_codec.py
A	vllm_ascend/attention/turboquant_config.py
A	vllm_ascend/attention/turboquant_layout.py
M	vllm_ascend/envs.py
A	vllm_ascend/turboquant/__init__.py
A	vllm_ascend/turboquant/config.py
A	vllm_ascend/turboquant/plan.py
```

## Exact migration delta on the feature branch

```text
A	benchmarks/scripts/benchmark_turboquant_lm4.py
A	benchmarks/scripts/benchmark_turboquant_production.py
A	benchmarks/scripts/benchmark_turboquant_tiling.py
A	benchmarks/scripts/probe_turboquant_completion.py
A	tests/attention/__init__.py
A	tests/attention/__main__.py
A	tests/attention/turboquant_digital_twin.py
A	tests/helpers/__init__.py
A	tests/helpers/turboquant.py
A	tests/ut/attention/run_turboquant_device_free.py
A	tests/ut/attention/stub_vllm.py
A	tests/ut/attention/test_prefill_piecewise_graph.py
A	tests/ut/attention/test_swa_sink_prefill.py
A	tests/ut/attention/test_swa_sink_prefill_npu.py
A	tests/ut/attention/test_turboquant_block_moves.py
A	tests/ut/attention/test_turboquant_capacity_plan.py
A	tests/ut/attention/test_turboquant_capture_contract.py
A	tests/ut/attention/test_turboquant_codec.py
A	tests/ut/attention/test_turboquant_completion_probe.py
A	tests/ut/attention/test_turboquant_digital_twin.py
A	tests/ut/attention/test_turboquant_dispatch_seam.py
A	tests/ut/attention/test_turboquant_e8.py
A	tests/ut/attention/test_turboquant_e8_standalone.py
A	tests/ut/attention/test_turboquant_host_graph.py
A	tests/ut/attention/test_turboquant_host_staging.py
A	tests/ut/attention/test_turboquant_hybrid_config.py
A	tests/ut/attention/test_turboquant_hybrid_metadata.py
A	tests/ut/attention/test_turboquant_hybrid_qwen.py
A	tests/ut/attention/test_turboquant_kernel_cache_layout.py
A	tests/ut/attention/test_turboquant_layout.py
A	tests/ut/attention/test_turboquant_live_write_contract.py
A	tests/ut/attention/test_turboquant_live_write_npu.py
A	tests/ut/attention/test_turboquant_nz_cache.py
A	tests/ut/attention/test_turboquant_op_schemas.py
A	tests/ut/attention/test_turboquant_precision.py
A	tests/ut/attention/test_turboquant_profile.py
A	tests/ut/attention/test_turboquant_resolution.py
A	tests/ut/attention/test_turboquant_strip_cache.py
A	tests/ut/attention/test_turboquant_swa_sink_ownership.py
A	tests/ut/attention/test_turboquant_tiling_npu.py
A	tests/ut/attention/test_turboquant_v2_runtime.py
M	vllm_ascend/__init__.py
M	vllm_ascend/ascend_config.py
M	vllm_ascend/attention/attention_v1.py
M	vllm_ascend/attention/swa_sink_prefill.py
M	vllm_ascend/attention/turboquant_codec.py
A	vllm_ascend/attention/turboquant_e8.py
A	vllm_ascend/attention/turboquant_hybrid_attention.py
A	vllm_ascend/attention/turboquant_hybrid_cache.py
A	vllm_ascend/attention/turboquant_hybrid_metadata.py
A	vllm_ascend/attention/turboquant_ingestion.py
A	vllm_ascend/attention/turboquant_metadata.py
A	vllm_ascend/attention/turboquant_nz_ingress.py
A	vllm_ascend/attention/turboquant_ops.py
A	vllm_ascend/attention/turboquant_precision.py
A	vllm_ascend/attention/turboquant_prefill_workspace.py
A	vllm_ascend/attention/turboquant_reference_cache.py
A	vllm_ascend/attention/turboquant_telemetry.py
A	vllm_ascend/attention/turboquant_v1.py
M	vllm_ascend/attention/utils.py
M	vllm_ascend/compilation/acl_graph.py
M	vllm_ascend/core/kv_cache_interface.py
M	vllm_ascend/core/single_type_kv_cache_manager.py
M	vllm_ascend/envs.py
M	vllm_ascend/patch/platform/__init__.py
M	vllm_ascend/patch/platform/patch_mamba_config.py
A	vllm_ascend/patch/platform/patch_turboquant_selector.py
M	vllm_ascend/patch/worker/patch_model_runner.py
M	vllm_ascend/platform.py
M	vllm_ascend/quantization/methods/kv_cache/turboquant/__init__.py
A	vllm_ascend/turboquant/capabilities.py
A	vllm_ascend/turboquant/capacity.py
A	vllm_ascend/turboquant/layout.py
M	vllm_ascend/utils.py
M	vllm_ascend/worker/v2/attn_utils.py
M	vllm_ascend/worker/v2/model_runner.py
M	vllm_ascend/worker/v2/model_states/default.py
A	vllm_ascend/worker/v2/turboquant.py
M	vllm_ascend/worker/v2/utils.py
M	vllm_ascend/worker/worker.py
```

## Integration-only follow-up

```text
M	tests/cpu_tq/AUDIT.md
M	tests/ut/attention/test_cpu_tq_contracts.py
```

## Earlier Python deltas without a same-path feature delta

```text
tests/e2e/pull_request/one_card/aclgraph/test_turboquant_aclgraph.py
tests/force_npu.py
tests/host/turboquant/check_analyzer.py
tests/host/turboquant/check_bindings.py
tests/host/turboquant/check_kernels.py
tests/host/turboquant/test_build_selection.py
tests/host/turboquant/test_source_sync.py
tests/host/turboquant/test_warning_policy.py
tests/ut/attention/test_causal_conv1d_update_device_free.py
tests/ut/attention/test_turboquant_hybrid_ownership.py
tests/ut/attention/test_turboquant_nz_ingress.py
tests/ut/conftest.py
tests/ut/ops/test_turboquant_contract_gates.py
tests/ut/patch/platform/test_patch_mamba_config.py
tests/ut/test_envs.py
tests/ut/test_platform_turboquant.py
tests/ut/worker/test_kv_block_zeroer.py
tests/ut/worker/test_turboquant_baseline.py
tests/ut/worker/test_turboquant_hybrid_alloc.py
tests/ut/worker/test_worker_v1.py
vllm_ascend/ops/triton/mamba/causal_conv1d.py
vllm_ascend/patch/worker/patch_triton.py
vllm_ascend/worker/model_runner_v1.py
vllm_ascend/worker/utils.py
```
