# E8 sliding precision on hybrid Qwen3.5

## Result at 65,536 tokens

The same vLLM planner that returned 28.328125 GiB now returns **4.375 GiB**.
At 11.61 GiB of planner budget its estimated maximum length rose from
26,368 to the configured 65,536 tokens. Context, concurrency and utilization
limits were unchanged. A CPU allocation of the 70 IDs in that calculation
used **4,283,039,744 bytes** including the precision rings. Provisioning one
additional ID for the scheduler's null block used **4,343,267,328 bytes**.

The supplied failure log establishes the context and planner budget. The
following reproduction uses explicit model assumptions. It is a host
measurement of vLLM cache storage. A physical NPU run is still required.

* One rank, 16 full-attention layers with 24 query heads, 4 KV heads and
  head size 256. Three recurrent groups each have 16 layers.
* Each recurrent layer has a BF16 convolution state of shape (3, 10240)
  and an FP32 temporal state of shape (48, 128, 128). Together they occupy
  3,207,168 bytes. Aligned Mamba caching requires two IDs per group in the
  planner. There are no speculative or extra prefill checkpoints.
* Eight request slots, 128 recent BF16 tokens each, 28 AICs for scratch
  sizing. Occupancy can be lower than eight. The worker preallocates each
  slot once for stable device addresses and releases ownership on completion
  or preemption. No per-request context-length BF16 cache is allocated.

## Planner and physical bytes

The earlier post-load override discarded a block size of 896 and imposed
128 tokens while retaining the 3,670,016-byte logical page. The corrected
path rounds 896 to 1,024 and uses a 4,194,304-byte logical page. Legacy
sink/tail and INT4/LM4 paths retain their existing block constraints.

| Planner quantity | Before | After |
| --- | ---: | ---: |
| Tokens per scheduler block | 128 | 1,024 |
| 64-row packets per plane and KV head in one block | 2 | 16 |
| Attention IDs at the length limit | 512 | 64 |
| Additional recurrent IDs | 6 | 6 |
| Logical bytes per ID, widest group | 58,720,256 | 67,108,864 |
| Logical bytes required | 30,417,092,608 | 4,697,620,480 |
| IDs at 11.61 GiB of logical budget | 212 | 185 |

The planner charges the widest group. The old runner privately allocated
all four groups at that padded size. The worker compensated by advertising
one quarter of its remaining device budget. Thus the 28.33 GiB error
describes a planner requirement, and the logged 11.61 GiB cannot be used
as a measurement of free physical HBM.

| Physical bytes for the planner's IDs | Before, 518 IDs, projected | After, 70 IDs, measured |
| --- | ---: | ---: |
| K and V labels | 543,162,368 | 587,202,560 |
| FP32 row scales inside packets | 33,947,648 | 36,700,160 |
| Padding on E8 planes | 29,839,982,592 | 0 |
| Recurrent state backing | 79,743,025,152 | 3,592,028,160 |
| Recurrent page padding | 11,508,252,672 | 0 |
| BF16 rings | 67,108,864 | 67,108,864 |
| **Total** | **121,735,479,296** | **4,283,039,744** |

The failed startup never allocated 518 IDs. Running the original allocator
from `5b3d3a54d` on CPU for four IDs measured 1,006,632,960 bytes in 64
distinct storages, or 234,881,024 bytes per ID after subtracting the rings.
The before column extrapolates that stride. The new allocation has 17
storages, one per E8 layer and one shared recurrent allocation. Counts use
unique PyTorch storage pointers and `untyped_storage().nbytes()` after the
runner's allocation and reshape. They exclude allocator rounding, weights,
other engine buffers and temporary tensors.

Each packet contains 4,096 label bytes and 256 scale bytes. K and V with
four KV heads cost 544 bytes per token per layer. At 1,024 tokens each
layer needs 557,056 bytes per ID. The six recurrent IDs also have addressable
E8 slots because the scheduler can recycle any ID into any group. This
explains the larger allocated label and scale totals. Exactly 65,408 rows
of a full request are live in compressed storage, or 569,311,232 bytes
across 16 layers. The remaining 128 rows use 8,388,608 bytes in one request's
rings across all layers.

On compact layouts with identical recurrent specs, each physical ID has
16 recurrent slots at a stride rounded up to 32 bytes. Groups reuse the
same layer ordinal under vLLM's exclusive block ownership. The E8 K and V
planes have separate storage from GDN and retain the original table IDs.
Other layouts retain private recurrent allocations. The worker subtracts
the fixed ring cost first, then converts physical bytes to logical budget
using integer division. In this example the denominator is
`16 * (557056 + 3207168) = 60227584` bytes per ID. If 11.61 GiB were a
physical budget before rings, 205 IDs would fit. The engine normally uses
the available pool, so 70 IDs is a sizing example, not a cap on allocation.

Further savings would require a separate state ID mapping. Just six active
recurrent IDs would use 307,888,128 state bytes for one request in this
model. Allocating that amount directly would make valid high scheduler
IDs unsafe and would omit other requests and retained checkpoints.

## Temporary and auxiliary storage

| Allocation or bound | Before, bytes | After, bytes |
| --- | ---: | ---: |
| Native decode scratch per builder, maximum over batches 1 through 8 | 886,784 | 886,784 |
| Native padded FP32 statistics | 12,288 | 12,288 |
| Logical FP32 statistics | 1,536 | 1,536 |
| Context lengths and decode slots | 96 | 96 |
| Shared INT32 positions | 262,144 | 262,144 |
| Eight INT32 attention table rows, logical width | 16,384 | 2,048 |
| Encoder K/V BF16 stack for one fresh 65,536-token prefill | 267,911,168 | 1,048,576 |
| Each corresponding full-size FP32 rotation or normalized operand | 535,822,336 | 2,097,152 |
| Maximum FP32 codebook search score tile | 33,554,432 | 33,554,432 |
| Boolean causal mask tile of 128 by 65,536 | 8,388,608 | 8,388,608 |

The native sizes come from the unchanged C++ `e8_serving::scratch_layout`
and `stats_scratch_bytes` with 512 and 64 table entries respectively.
The builder's first five rows total 1,162,848 bytes. The cached FP32
encoder search operands on device cost 2,359,296 bytes per adapter. An
eight-row FP32 query or merged context costs 196,608 bytes. The eviction
map uses eight bytes per outgoing row with up to three alignment entries
between requests. A single fresh full prompt uses 523,264 map bytes.
The encoder now processes at most 256 evictions per call after prefill
attention finishes. Decode still issues one batched native statistics call.

These are individual tensor sizes, not a sum of simultaneous peaks. The
existing cached-chunk prefill path still restores the compressed prefix and
joins it to the original suffix and incoming projections. The joined BF16
K/V pair can reach 268,435,456 bytes per layer at this length. Prefix
restoration also has transient rotation buffers. Fresh prefill attends
directly to the original projections. Native decode does not restore a
dense history. Peak HBM and vendor attention scratch must be measured on
the target device.

## Reproduction and device acceptance

The host run used the vLLM installation in
`quay.io/ascend/vllm-ascend:v0.30.0-a5` with the original plugin checkout
mounted read-only. The allocation probe exercised post-load rounding,
kernel block selection, spec conversion, `get_kv_cache_groups`, worker
scaling, `get_kv_cache_config_from_groups`, allocation and reshape. The
small regression fixtures exercise the same accounting without requiring
multi-GiB CI allocations.

The wider CPU run passed 1,110 tests. It skipped 61 NPU and four CUDA
checks and deselected 73 unrelated worker tests. This run disabled vLLM
logging configuration so pytest could capture logs and set the CPU mock's
`torch.npu.is_current_stream_capturing` result to false. The targeted
tests below also run with the normal plugin unit test setup. Ruff, the
Git whitespace check and the shared TurboQuant source hash comparison passed.

```bash
python -m pytest -q tests/ut/worker/test_turboquant_hybrid_alloc.py \
  tests/ut/attention/test_turboquant_hybrid_config.py \
  tests/ut/attention/test_turboquant_precision.py
```

For Ascend950PR_9599 with CANN 9.2.1, run from the updated plugin checkout.
An editable installation already providing the verified statistics operator
only needs a fresh Python process. To rebuild and run the hardware checks,
use the following commands.

```bash
source /usr/local/Ascend/cann-9.2.1/set_env.sh
SOC_VERSION=ascend950pr_9599 MAX_JOBS=4 python -m pip install -e . --no-build-isolation
export VLLM_USE_V2_MODEL_RUNNER=0 ENABLE_TURBOQUANT=1 TURBOQUANT_QUANT_MODE=E8
export TURBOQUANT_KERNEL_STAGES=scatter,decode
python -m pytest -sv tests/ut/attention/test_swa_sink_prefill_npu.py -k precision
```

Repeat the original server invocation with unchanged concurrency, memory
utilization, prefill chunking and 65,536-token limit. Verify the chosen block
size, physical bytes per ID, ring reserve, successful full-length admission
and native `decode_with_stats` log. Measure allocated and reserved HBM at
warmup, fresh and chunked prefill, mixed decode and page reuse. Exercise
request reordering and preemption, check GDN state copies across recycled
IDs, and compare outputs with the original-precision suffix plus decoded
history oracle. Record throughput for the bounded eviction batches.
