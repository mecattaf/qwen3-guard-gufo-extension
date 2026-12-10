# Upstream

| What | Upstream | Revision | Files used | How |
|---|---|---|---|---|
| gufo | gufo-org/gufo | 06aea4c2a05a199eb053e10a14ec6ee4b858673f (v0.41.0) | `src/models/qwen3_reranker/{config,engine,probe,prompt}.cpp` | adapted (see file headers) |
| gufo extension API | gufo-org/gufo | 06aea4c2 | `<gufo/ext/...>` public headers; experimental `gufo::qwen_family` tokenizer | linked |
| LFM3 extension | gufo-org/lfm3-gufo-extension | 53d92491ea26dc0af8f79fe2e661fca1925bf634 | `npu/host_ops.hpp` | pattern |
| pplx-decider extension | pplx-decider-gufo-extension | e03b0ad1a4778c3ad208364e9a359c723f016073 | `src/provider.cpp`, `src/runner.cpp` | pattern |
| Qwen3Guard-Gen-0.6B | Qwen/Qwen3Guard-Gen-0.6B | fada3b2f655b89601929198343c94cd2f64d93cc | `tokenizer_config.json` chat template | copied text (`tools/reference/extract_template.py`) |
| Qwen3Guard-Stream-0.6B | Qwen/Qwen3Guard-Stream-0.6B | 74e1479150e9029d6778993f00491108323bb6f8 | `config.json` head sizes and label maps; `modeling_qwen3_guard.py` (heads, `stream_moderate_from_ids`) and `configuration_qwen3.py` | heads and token stream reimplemented in C++ from the reading; the two Python files run only in `tools/reference/stream_reference.py`, after their SHA-256 is checked (below) |
| nemotron_asr extension | registry `nemotron_asr` (staged copy) | as staged | `model.hpp`, `runner.cpp`, the resampler split test | pattern: the stream open/push/finish lifecycle and the split-invariance test idea; no code copied |
| transformers (Stream reference) | huggingface/transformers | 4.57.1 (torch 2.9.1) | runs the checkpoint's modelling code for the Stream reference (it does not construct under 5.17) | reference implementation for the Stream parity test |
| transformers | huggingface/transformers | 5.17.0 | Qwen3 modelling code | reference implementation for the parity tests |

Model file hashes: [models.lock.json](models.lock.json) (gufo's lock format:
every file `gufo model install` fetches, with size and SHA-256). The Stream
repository's Python files are not installed; the reference script pins them:

| File | Bytes | SHA-256 |
|---|---|---|
| `modeling_qwen3_guard.py` | 29009 | 7bd84a5e3452ae798452f3aed75c6a2e2709f9d89afbfb3cda26b2b390300f43 |
| `configuration_qwen3.py` | 11817 | db0bc8f36ab1857247263250cd37d62a3be8dacb58c75f486ddfbc0510dbb83e |

To refresh the template after a model update: rerun
`tools/reference/extract_template.py`, then `tools/reference/gen_reference.py`
on the new weights, and update the revisions here and in `extension.json`.
For Stream, rerun `tools/reference/stream_reference.py` (pin the new Python
files' hashes in it first) and update `tests/fixtures/stream/MANIFEST.json`.
