# Third-party notices

## gufo (MIT)

Copyright (c) 2026 gufo contributors. https://github.com/gufo-org/gufo at
06aea4c2a05a199eb053e10a14ec6ee4b858673f (v0.41.0).

Adapted into this repository from `src/models/qwen3_reranker/`: the config
reader (`config.cpp`), the safetensors header handling and last-layer trim
(`engine.cpp`), the probe (`probe.cpp`) and the split of template text and
request text with the tokenizer calls (`prompt.cpp`). Each adapted file says
so in its header. The MIT licence text is the same as this repository's
[LICENSE](LICENSE), with the copyright line above.

## LFM3 gufo extension (MIT)

Copyright (c) 2026 gufo contributors. https://github.com/gufo-org/lfm3-gufo-extension
at 53d92491ea26dc0af8f79fe2e661fca1925bf634. The persistent thread pool and
its contiguous row split follow `npu/host_ops.hpp`.

## pplx-decider gufo extension (MIT, pattern only)

Copyright (c) 2026 Conjunction Creature. At
e03b0ad1a4778c3ad208364e9a359c723f016073. The provider registration and the
request/result handling follow `src/provider.cpp` and `src/runner.cpp`; no
code is copied.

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
