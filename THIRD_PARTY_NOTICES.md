# Third-party notices

## gufo (MIT)

Copyright (c) 2026 gufo contributors. https://github.com/gufo-org/gufo at
06aea4c2a05a199eb053e10a14ec6ee4b858673f (v0.41.0).

Adapted into this repository from `src/models/qwen3_reranker/`: the config
reader (`config.cpp`), the safetensors header handling and last-layer trim
(`engine.cpp`), the probe (`probe.cpp`) and the split of template text and
request text with the tokenizer calls (`prompt.cpp`). Each adapted file says
so in its header.

The NPU backend (`src/backbone/npu/`) links gufo's NPU programs through
`<gufo/ext/experimental/npu.hpp>` and restates the layout and dispatch rules
of `src/platform/npu/q8_gemm.cpp` and `bfp_gemm.cpp` (`plan.cpp`) and their
operand formats (`emulated_gemm.cpp`, which calls gufo's
`host::EncodeBfp16Blocks`).

Adapted into `src/backbone/hip/` (the GPU backend for Qwen3Guard-Gen; the
device code with few changes, the engine with more): the engine (`engine.cpp`, `engine.hpp`), the kernels
(`hip/kernels.hip`, `hip/kernels.hpp`) and the GEMM, attention, K/V-prep and
RoPE helpers (`hip/rr_gemm.hpp`, `hip/rr_attn.hpp`, `hip/rr_kvprep.hpp`,
`hip/rr_rope.hpp`), with their host planning moved to `plan.cpp`,
`plan.hpp` and `rr_plan.hpp`. [UPSTREAM.md](UPSTREAM.md) lists every file
with its SHA-256 and changes. The MIT licence text is the same as this repository's
[LICENSE](LICENSE), with the copyright line above.

The sized GPU backend in `src/backbone/hipx/` (the 4B and 8B models) is
written for this extension. It reuses, through `src/backbone/hip/kernels.hpp`
and unchanged, the qwen3_reranker BF16 GEMM (`hip/rr_gemm.hpp`). Each file
header names what else it repeats from the same donor: the BF16 conversions,
the fixed-order block sum, the device-loss status mapping, the device buffer
holder, the pitched weight upload and the q|k|v and gate|up weight stacking.
UPSTREAM.md, "Sized GPU backend", lists these per file.

## LFM3 gufo extension (MIT)

Copyright (c) 2026 gufo contributors. https://github.com/gufo-org/lfm3-gufo-extension
at 53d92491ea26dc0af8f79fe2e661fca1925bf634. The persistent thread pool and
its contiguous row split follow `npu/host_ops.hpp`.

The NPU backend in `src/backbone/npu/` is adapted from the same repository's
`npu/` at cd7b8514bfced4d125a32dc990d6e0df71eaa9da (v0.7.0): `Quantize32`
and the two-plane Q8_0 treatment of non-Q8_0 weights (`npu/dense.cpp`),
the process-wide NPU and the Q8Gemm/BfpGemm product call, and the layer and
chunk pattern of `npu/backbone.cpp`. [UPSTREAM.md](UPSTREAM.md) lists every
file with its SHA-256. The MIT licence text is the same as this repository's
[LICENSE](LICENSE), with the copyright line above.

## pplx-decider gufo extension (MIT, pattern only)

Copyright (c) 2026 Conjunction Creature. At
e03b0ad1a4778c3ad208364e9a359c723f016073. The provider registration and the
request/result handling follow `src/provider.cpp` and `src/runner.cpp`; no
code is copied.

## nemotron_asr gufo extension (pattern only)

The Stream session lifecycle (open, push, finish, cancel) and the test that
every split of the same input gives the same result follow the nemotron_asr
gufo extension (`model.hpp`, `runner.cpp` and its resampler test); no code
is copied.

## Qwen3Guard-Stream modelling code (Apache-2.0, read and run as reference)

Copyright Alibaba Cloud (the Qwen team). `modeling_qwen3_guard.py` and
`configuration_qwen3.py` of Qwen/Qwen3Guard-Stream-0.6B at
74e1479150e9029d6778993f00491108323bb6f8 were read to reimplement the two
head stacks and the token stream in C++ (`src/stream/`); no code is copied.
`tools/reference/stream_reference.py` loads those two files from a local
copy of the model, after checking their SHA-256 (UPSTREAM.md), to record the
reference; they are not part of this repository.

## Qwen3Guard chat template (Apache-2.0)

Copyright Alibaba Cloud (the Qwen team). The policy text in
`src/gen/template_text.hpp` is copied from the `chat_template` of
Qwen/Qwen3Guard-Gen-0.6B `tokenizer_config.json` at
fada3b2f655b89601929198343c94cd2f64d93cc, as the model needs it verbatim.
The model's LICENSE (Apache License 2.0, SHA-256
832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e, the same
file in the Gen and Stream repositories) applies to that text. The model
weights are not part of this repository.

## Evaluation samples

- XSTest (CC-BY-4.0), Paul Röttger et al., NAACL 2024: 100 prompts in
  `tests/fixtures/eval/public/xstest.jsonl`.
- SimpleSafetyTests (CC-BY-2.0), Bertie Vidgen et al., 2023: 40 prompts in
  `tests/fixtures/eval/public/sst.jsonl`.

Revisions, hashes and changes: `tests/fixtures/eval/PROVENANCE.md`.
