# TurboQuant kernels and Torch bindings

The plugin bundles the native decoder, E8 operators and Torch bindings.
`SOURCE_SYNC.json` identifies the original plugin and core revisions.

| Path | Contents |
| --- | --- |
| `common/` | Launch and packet ABIs, tiling, workspace contracts, cache addressing and codec constants |
| `ingress/native/` | BF16 prefill batch and per-token scatter writers for the native packed cache |
| `decode/native/` | LM4 BF16 pre-rotated and raw-query decode, with Cube, Vector and reduction routines |
| `decode/e8/` | Compact E8 serving, prepared-packet reader and parallel BF16/INT8 dequantization |
| `bindings/` | Direct ASC E8 entry adapters and Torch ingress, decode and registration translation units |

The standalone build declares legacy launcher prototypes by
defining `TURBOQUANT_LEGACY_CANN_LAUNCH`. The plugin's ASC build uses
host-visible entry definitions. Both keep the same public launcher signatures.

## Dispatch and ownership

`vllm_ascend/attention/turboquant_v1.py` registers the backend and selects
`LM4AttentionImpl` or `E8AttentionImpl` from the engine plan. Call
`AscendTurboQuantBackend.get_impl_cls()` for the concrete class.
In `attention/turboquant/`, `backend.py` shares cache lifecycle, precision
windows, deferred writes and dense attention. `metadata.py` plans the step
outside the layer loop. `hybrid.py` owns hybrid metadata and attention
merging. `lm4.py` and `e8.py` determine when compressed data is read and
written. The E8 continuation must read the prefix before appending new rows.

The cache spec, runner and attention backend share byte accounting in
`vllm_ascend/quantization/methods/kv_cache/turboquant/layout.py`. In the
same package, `nz.py` maps LM4 bytes and scales, `ingestion.py` plans strip
and scatter work, and `workspace.py` manages deferred BF16 storage.
Rebuild the extension and start with fresh caches after changing codecs.

## LM4

`bindings/torch_bindings.cpp` registers the following operators under
`torch.ops.turboquant_ops` with the prefix `npu_turboquant_`.

| Operator | Contract |
| --- | --- |
| `aic_capacity` | Query the available Cube cores for the device. |
| `reshape_and_cache_a8` | Write aligned BF16 strips of 16 tokens, with a wide path for multiples of 96. |
| `reshape_scatter_aiv` | Write individual slots, including decode and unaligned prefill tails. |
| `build_decode_tiling` | Build descriptors using CPU context lengths before the per-layer launches. |
| `fused_decode` | Decode BF16 queries using the staged descriptors and Split-K workspace. |

Native LM4 ingress uses four KV heads of dimension 256 and quantization
mode 1. The fused reader's `decode_unpack` value is 3. Both writers use
NZ tiles with 64 rows and 32-byte groups. A byte pairs channels `i` and
`i + 128` of the same token. FP32 scale records are slot-major with K
followed by V, padded to a multiple of eight floats. The reference reader
must use this layout whenever the native writers own the cache.
Use power-of-two block sizes starting at 64 for fused decode.

The tiling builder and decode launch must agree on `fused_context_limit`
(default 4096, range 0 through INT32_MAX). Split-K partials reserve a
16-float tail for the maximum and sum at offsets 0 and 8. Keep the CPU
length mirror and reusable staging buffers outside per-layer launches.

## Compact E8

Mode 2 uses separate UINT8 key and value planes, each with shape
`[blocks, block_size / 64, kv_heads, 4352]`. Each 64-row packet has
4096 bytes of UINT16 labels followed by 64 FP32 scales. Supported block
sizes are 64, 128, 256, 512 and 1024, with head dimension 256.

`torch.ops.turboquant_e8_ops` exposes `scratch_bytes`, `scatter`, `decode`,
`decode_with_stats`, `reader`, `dequant` and `dequant_packet`. The reader
requires key, value and score witness buffers. Hybrid attention uses the
scores to compute FP32 log-sum-exp when combining partitions. Preserve
these outputs when changing the reader ABI.

## Build and verification

`cmake/turboquant.cmake` targets Ascend 950 (`dav-3510`) with CANN 9.2 or
newer. `vllm_ascend_turboquant` uses `TURBOQUANT_INGRESS_NZ=1` and
`ASCEND_TQ_FUSED_DECODE_GEMM_REDUCE=1`. `vllm_ascend_turboquant_e8` uses
`ENABLE_CV_COMM_VIA_SSBUF=1`, `-fno-fast-math` and `-ffp-contract=off`.

Define `ASCEND_MICRO_CANN_LAUNCH` in the ASC host pass so the host launchers
are emitted. Keep `__global__` entry definitions visible to that pass.
Guard device bodies with `__CCE_AICORE__`. A prototype alone leaves the
kernel symbol unresolved even when the device link succeeds. Check the
dynamic symbols before loading the extension. This command should print
nothing.

```bash
nm -DC libvllm_ascend_turboquant.so | grep -E "^ *U +(turboquant|launch)"
```

Run the CPU attention tests from the repository root in a configured test
environment.

```bash
PYTHONPATH="tests/ut/attention:$PYTHONPATH" python -m pytest -q \
    --noconftest --import-mode=importlib \
    $(find tests/ut/attention -name 'test_turboquant_*.py' ! -name '*_npu.py' | sort)
```

On Ascend 950, run `test_turboquant_tiling_npu.py`,
`test_turboquant_live_write_npu.py` and `test_swa_sink_prefill_npu.py`
under `tests/ut/attention/`. Check warmed single-token graph replay
separately from eager hybrid and deferred prefill execution.
