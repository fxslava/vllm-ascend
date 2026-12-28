# Compact E8 precision windows on hybrid models

Use this experimental mode for BF16 grouped-query attention with a head size of
256. Each full-attention layer keeps recent keys and values in a private BF16
ring. Older tokens remain visible to causal attention through E8 packets.
The window controls how long a token stays in BF16. It does not truncate
the attention context.

## Configuration

Select packed GQA with one environment variable. Run one of these commands
for a compatible BF16 model with head dimension 256 on Ascend 950. Native
LM4 ingestion requires four KV heads per rank. Keep the KV dtype at `auto`
and start with a fresh cache when changing codecs.

```bash
VLLM_ASCEND_TURBOQUANT_QUANT_MODE=LM4 vllm serve "$MODEL" --dtype bfloat16
VLLM_ASCEND_TURBOQUANT_QUANT_MODE=E8 vllm serve "$MODEL" --dtype bfloat16
```

With both settings unset, packed GQA is off. The selector accepts `LM4`
(or `1`) and `E8` (or `2`). The optional `VLLM_ASCEND_ENABLE_TURBOQUANT=1`
selects LM4 when the selector is absent. An explicit disable (`0`) conflicts
with a selector. Weight-only quantization remains independent. Checkpoint
attention quantization, another KV dtype, speculative decoding and KV transfer
are incompatible with packed GQA.

Native kernels are selected by default. Remove old native stage lists from
launchers. To request PyTorch implementations set
`VLLM_ASCEND_TURBOQUANT_FALLBACK_STAGES` to a comma-separated list or `all`.
Both codecs accept `scatter` and `decode`. LM4 also accepts `reshape_and_cache`
for strip ingestion and E8 accepts `dequantize` for packet reconstruction.
LM4 native decode needs at least one native cache writer for NZ layout.
Missing required kernels fail initialization. Reinstall the matching
extension or explicitly request a supported fallback.

Standalone native scatter and decode allow full single-token decode graphs
after warmup. Falling back for prefill or packet reconstruction preserves
this eligibility. Exact windows, sink/tail attention and fallback scatter
or decode require eager attention. The rest of the model can still use
piecewise capture where supported. Use `--enforce-eager` to disable graphs.

Dense attention uses `VLLM_ASCEND_TURBOQUANT_FIA_VERSION=auto` by default. It tries
the original fused inference attention API when available and switches to
v2 after a runtime refusal when retry is permitted. Select `v2` explicitly
when the runtime exposes the original API but rejects it on Ascend 950,
especially on paths that cannot retry. Select `v1` to try the original API
first on a runtime that supports it.

For a compatible hybrid model, select E8 and leave the cache dtype at its
default of `auto`. Start with the reference implementation.

```bash
export VLLM_ASCEND_TURBOQUANT_QUANT_MODE=E8
export VLLM_ASCEND_TURBOQUANT_FALLBACK_STAGES=all
vllm serve "$MODEL" --dtype bfloat16 --kv-cache-dtype auto \
    --enforce-eager --no-enable-prefix-caching \
    --additional-config '{"swa_sink_prefill":{"enabled":true,"mode":"precision","swa_window":128}}'
```

For the default 128-token precision window, `{"turboquant_hybrid":true}` is an
alternative additional configuration. Choose one form. The legacy sink/tail
policy and explicit visibility masks have different semantics. Precision mode
requires unsharded attention context, eager attention, and no KV transfer,
speculative decoding or prefix reuse.

## Native installation on Ascend 950

The plugin bundles LM4 and compact E8 kernels in `csrc/attention/turboquant`.
That directory contains the operator contracts in `README.md` and source
provenance in `SOURCE_SYNC.json`.

Use a provisioned Ascend build environment with the normal plugin dependencies,
including the existing CATLASS checkout and offline ACLNN build inputs.
TurboQuant adds no downloads or submodules. Leave `COMPILE_CUSTOM_KERNELS`
enabled (the default). From the repository root, run

```bash
pip install --no-build-isolation --no-deps -e .
```

With a detected Ascend950 target, the build selects the bundled LM4 and E8
kernels for `dav-3510` and installs both libraries beside the Python extension.
If automatic chip detection is unavailable on a 950PR build host, set
`SOC_VERSION=ascend950pr_9599` before installation. Other architectures skip
these targets. CMake packagers can opt out with
`-DVLLM_ASCEND_BUILD_TURBOQUANT=OFF`. The old external source path is ignored.

Restart the serving process after installation. Check the editable project
location and the extension from outside the checkout, since a local import
can hide an older installed plugin. Run the following from the repository root.

```bash
checkout="$(pwd -P)"
(
  cd /tmp
  python -m pip show vllm-ascend
  python - "$checkout" <<'PY'
import sys
from pathlib import Path
import torch
import torch_npu
import vllm_ascend
import vllm_ascend.vllm_ascend_C as ext

package = Path(sys.argv[1]) / "vllm_ascend"
for module in (vllm_ascend, ext):
    path = Path(module.__file__).resolve()
    print(path)
    assert path.parent == package, "Wrong editable checkout or extension"
maps = Path("/proc/self/maps").read_text()
for suffix in ("", "_e8"):
    lib = package / f"libvllm_ascend_turboquant{suffix}.so"
    assert lib.is_file() and str(lib.resolve()) in maps, lib
ops = {
    "turboquant_ops": [
        "npu_turboquant_aic_capacity", "npu_turboquant_reshape_and_cache_a8",
        "npu_turboquant_reshape_scatter_aiv", "npu_turboquant_fused_decode",
        "npu_turboquant_build_decode_tiling",
    ],
    "turboquant_e8_ops": [
        "scatter", "scratch_bytes", "decode", "decode_with_stats",
        "reader", "dequant", "dequant_packet",
    ],
}
for namespace, names in ops.items():
    for name in names:
        op = f"{namespace}::{name}"
        assert torch._C._dispatch_has_kernel(op), op
        print(op)
for name in ("scatter", "decode", "decode_with_stats"):
    op = f"turboquant_e8_ops::{name}"
    assert torch._C._dispatch_has_kernel_for_dispatch_key(op, "PrivateUse1"), op
PY
)
```

If paths point to a previous checkout, check the active interpreter, its
editable project location and `PYTHONPATH` before reinstalling. Restart
workers to unload previously imported extensions. For standalone E8, omit
the hybrid additional configuration and unset
`VLLM_ASCEND_TURBOQUANT_FALLBACK_STAGES`. E8 uses `turboquant_e8_ops`
for packet operations and `turboquant_ops` for AIC capacity. For native
precision mode, also confirm the builder reports `decode_with_stats`.

## Memory accounting

The V2 runner uses a common logical page size to group attention and Mamba
layers. After backend alignment, E8 precision accepts 64, 128, 256, 512 or
1,024 tokens per scheduler block. For example, 896 rounds to 1,024. The
kernel limit is 1,024 even if the recurrent state needs a larger padded page.
Legacy exact caches retain their 128-token block constraint.

Each E8 plane uses 4,352 bytes per 64 rows per KV head, including scales.
The worker charges the actual packet bytes and reserves the BF16 rings once
per request slot. With four KV heads, D256 and a window of 128, one layer
uses 544 bytes per history token and 524,288 bytes per request slot for
both rings. The encoder processes evictions in batches of at most 256 rows.

With compatible recurrent specs and a layer- and block-compact layout, Mamba
groups can reuse storage at the same layer ordinal for different block IDs.
The worker keeps attention planes private and aligns recurrent components
and page strides. Incompatible layouts use separate state allocations.

The planner regression uses 16 attention layers, 48 recurrent layers, a
65,536-token limit and two aligned state blocks per recurrent group. It
requires 70 logical block IDs at 64 MiB each, or 4.375 GiB, compared with
28.328125 GiB when the block size was forced to 128. These are scheduler
estimates. Device memory also depends on request slots and workspace.

## Verification

```bash
python -m pytest -q tests/ut/attention/test_turboquant_compact_e8.py \
    tests/ut/attention/test_turboquant_v2_runtime.py tests/ut/worker/test_turboquant_v2.py
```

On hardware, run `tests/ut/attention/test_swa_sink_prefill_npu.py` with
the registered operators. Compare decoded attention across page boundaries
and verify page recycling before measuring device memory or throughput.
