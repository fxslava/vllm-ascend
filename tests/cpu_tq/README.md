# Qwen3.5 CPU reference run

Run from the repository root in an isolated Python process. The tested Python
3.12 environment uses torch 2.15.0, transformers 5.27.1 and pytest 9.2.0.
The [CPU coverage audit](AUDIT.md) lists the offline tests and gaps.
Only the inference commands need a local Hugging Face snapshot of Qwen/Qwen3.5-2B. The verified revision
was 15852e8c16360a2fea060d615a32b45270f8a8fc.

```powershell
$python = 'C:\Ascend\r34-env\Scripts\python.exe'
$model = 'C:\models\Qwen3.5-2B'
& $python -m pytest --noconftest -q tests/ut/attention/test_cpu_tq_contracts.py tests/ut/attention/test_tq_plan_codec.py tests/ut/attention/test_cpu_tq_runtime.py tests/ut/attention/test_cpu_tq_qwen.py
$env:ENABLE_TURBOQUANT = '1'
$env:TURBOQUANT_QUANT_MODE = 'LM4'
& $python -m tests.cpu_tq.qwen $model
$prompt = ('This sentence is only padding. ' * 22) + 'List the first five positive integers, separated by commas.'
& $python -m tests.cpu_tq.qwen $model --prompt $prompt --steps 20
$env:TURBOQUANT_QUANT_MODE = 'E8'
& $python -m tests.cpu_tq.qwen $model
$env:TURBOQUANT_QUANT_MODE = 'UNIFORM'
& $python -m tests.cpu_tq.qwen $model
$env:ENABLE_TURBOQUANT = '0'
& $python -m tests.cpu_tq.qwen $model
```

The test process skips the plugin entry point and the repository fixtures
that import vLLM. The runtime temporarily installs CPU stream substitutes.
Transformers runs the text model in FP32 with PyTorch SDPA and linear
attention reference operations. The six full-attention layers append to
128-token RAM pages. In LM4 and Uniform modes, the reference codec stores
two signed four-bit codes per byte plus FP32 scales and reconstructs the
prefix for each attention call. E8 uses 64-token packets with 16-bit labels and FP32 scales. The CPU reference
encodes and unpacks packets and applies inverse rotation before SDPA.
The other 18 layers use Transformers convolution and recurrent states.

The JSON output counts allocated KV capacity including padding and reports
linear state bytes separately. It excludes weights, temporary decoded tensors
and other process memory. The final sampled token has not been fed back into
the model, so cached length equals prompt length plus generated length minus one.

This is single-request greedy decoding. It does not exercise vLLM scheduling,
native NZ writes, native dispatch, beam reordering or graph capture.
The policy and codec were ported selectively from the local codex/swa-sink
working copy, including uncommitted planner sources. The original source
branches remain independent of this integration.
