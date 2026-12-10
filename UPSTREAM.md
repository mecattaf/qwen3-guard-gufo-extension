# Upstream

| What | Upstream | Revision | Files used | How |
|---|---|---|---|---|
| gufo | gufo-org/gufo | 06aea4c2a05a199eb053e10a14ec6ee4b858673f (v0.41.0) | `src/models/qwen3_reranker/{config,engine,probe,prompt}.cpp` | adapted (see file headers) |
| gufo extension API | gufo-org/gufo | 06aea4c2 | `<gufo/ext/...>` public headers; experimental `gufo::qwen_family` tokenizer | linked |
| LFM3 extension | gufo-org/lfm3-gufo-extension | 53d92491ea26dc0af8f79fe2e661fca1925bf634 | `npu/host_ops.hpp` | pattern |
| pplx-decider extension | pplx-decider-gufo-extension | e03b0ad1a4778c3ad208364e9a359c723f016073 | `src/provider.cpp`, `src/runner.cpp` | pattern |
| Qwen3Guard-Gen-0.6B | Qwen/Qwen3Guard-Gen-0.6B | fada3b2f655b89601929198343c94cd2f64d93cc | `tokenizer_config.json` chat template | copied text (`tools/reference/extract_template.py`) |
| Qwen3Guard-Stream-0.6B | Qwen/Qwen3Guard-Stream-0.6B | 74e1479150e9029d6778993f00491108323bb6f8 | `config.json` head sizes, `modeling_qwen3_guard.py` (read, not run) | design reference for wave 2 |
| transformers | huggingface/transformers | 5.17.0 | Qwen3 modelling code | reference implementation for the parity tests |

Model file hashes: [models.lock.json](models.lock.json).

To refresh the template after a model update: rerun
`tools/reference/extract_template.py`, then `tools/reference/gen_reference.py`
on the new weights, and update the revisions here and in `extension.json`.
