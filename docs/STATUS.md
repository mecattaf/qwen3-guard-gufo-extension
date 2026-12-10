# Status

Work in progress (2026-12-10). Labels: **written** (code or text exists, not
compiled), **compiled**, **cpu-tested** (ran on CPU and passed),
**reference-captured** (transformers output recorded), **measured**,
**assumed**. Nothing here ran on a GPU or an NPU.

| Item | State | Evidence |
| --- | --- | --- |
| Backbone interface (cpu now; hip and npu planned) | compiled, cpu-tested | `qwen3_guard.backbone` passed on compute-host (synthetic 2-layer model vs a double-precision reference: max abs diff 1.68e-06; split prefill, token-by-token decode, prefix cache, 1/4/7 threads and a 300-row sequence give identical bits) |
| Answer parser, request format, OpenAI mapping | compiled, cpu-tested | `qwen3_guard.answer` passed |
| Probes (Gen marker, Stream architecture) | compiled, cpu-tested | `qwen3_guard.probe` passed |
| Gen prompt builder | compiled | render fixture not yet captured |
| Gen runner on CPU | compiled | parity not yet run |
