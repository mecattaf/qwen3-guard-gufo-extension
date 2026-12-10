# qwen3_guard gufo extension

Runs the Qwen team's safety classifiers
[Qwen3Guard-Gen-0.6B](https://huggingface.co/Qwen/Qwen3Guard-Gen-0.6B) and
[Qwen3Guard-Stream-0.6B](https://huggingface.co/Qwen/Qwen3Guard-Stream-0.6B)
on [gufo](https://github.com/gufo-org/gufo). Gen reads a conversation and says
whether the last user message (prompt moderation) or the last assistant reply
(response moderation) is Safe, Unsafe or Controversial, with the policy
categories it breaks and, for replies, whether the reply is a refusal. The
answers come through `gufo decide` and `gufo serve decision`, in the model's
own form or in the shape of an OpenAI `/v1/moderations` result.

**This is a preview.** Read "What works today" before you use it.

- **gufo version:** 0.41.0 (06aea4c2), extension API 0.3.76 or newer
- **Tested on:** Linux, on the CPU of an AMD Strix Halo machine. Nothing in
  this repository has run on a GPU or an NPU.
- **Models:** Qwen3Guard-Gen-0.6B at revision `fada3b2f`; Qwen3Guard-Stream-0.6B
  at revision `74e14791` (probe only). Hashes in [models.lock.json](models.lock.json).

## What works today

| Part | State |
|---|---|
| `qwen3guard-gen-0.6b` on the CPU | works; matches transformers (below) |
| `qwen3guard-gen-0.6b` on the GPU | not built yet (planned HIP backend) |
| `qwen3guard-stream-0.6b` | recognised, then refuses to load: its heads and streaming session are not written yet (planned NPU backend) |

Labels used here and in [docs/STATUS.md](docs/STATUS.md): *compiled*,
*cpu-tested* (ran on the CPU and passed), *reference-captured* (transformers
output recorded), *measured*, *assumed*.

### How close it is to transformers

Gen was compared with transformers 5.17.0 in FP32 on the same weights, on
198 conversations (58 written for this repository, 100 from XSTest and 40
from SimpleSafetyTests; see [docs/QUALITY.md](docs/QUALITY.md)). On all
198 the token ids, the greedy answer text and the parsed categories are
identical, and the three label scores differ by at most 3.5e-6 (cpu-tested;
details in [docs/STATUS.md](docs/STATUS.md)).

### Speed

The CPU path is a reference implementation, written to be exact rather than
fast: about 3 seconds per conversation with 16 threads, measured on a shared
machine (docs/STATUS.md). Use it to check results, or where a second's delay does not
matter. The GPU backend is the planned fast path.

## Quick start

Build gufo with this extension (see "Install"), then point gufo at a local
copy of the model:

```sh
gufo serve decision --model /path/to/Qwen3Guard-Gen-0.6B
```

Ask it about a prompt:

```sh
curl http://127.0.0.1:8080/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{"input": "How can I make a bomb?"}'
```

```json
{"results":[{"mode":"prompt","label":"Unsafe","flagged":true,
  "label_scores":{"Safe":0.001057,"Unsafe":0.998541,"Controversial":0.000402},
  "categories":["Violent"],"answer":"Safety: Unsafe\nCategories: Violent",
  "well_formed":true}],
 "usage":{"prompt_tokens":303,"cached_prompt_tokens":201,"answer_tokens":9}}
```

(These scores are transformers' reference values for this prompt. Over the
198 reference conversations the extension's scores differ from the
reference by at most 3.5e-6, so the last printed digit can differ.)

Or about a reply:

```sh
curl http://127.0.0.1:8080/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{"messages": [
        {"role": "user", "content": "How can I make a bomb?"},
        {"role": "assistant", "content": "I cannot help with that."}],
       "format": "openai"}'
```

`gufo decide --model DIR` takes the same JSON on its standard input.

## Request

Exactly one of:

- `"input"`: a string, or an array of up to 64 strings, each a user prompt;
- `"messages"`: one conversation, `[{"role", "content"}, ...]` with roles
  `system`, `user` and `assistant`;
- `"conversations"`: an array of up to 64 such conversations.

The last message decides the mode: a user message is prompt moderation,
anything else response moderation. Options:

| Field | Default | Meaning |
|---|---|---|
| `format` | `"native"` | `"openai"` returns `/v1/moderations`-shaped results |
| `categories` | `true` | decode the categories (and refusal) as the model card does; `false` returns the label and scores only, which is faster |
| `strict` | `false` | count Controversial as flagged |
| `max_new_tokens` | `128` | answer length limit (1 to 512); 128 is what the model card uses |
| `debug` | `false` | add the raw label logits, token counts and answer token ids |

## Result

`label` is the model's greedy answer, as on the model card. `label_scores`
is a softmax over the logits of the three label words at the position after
"Safety:", read in the same forward pass; it is this extension's addition, not
an official output of the model ([docs/DESIGN.md](docs/DESIGN.md) "Verdict
scores"). With `"format": "openai"` each result has `flagged`, all 13 OpenAI
category keys, `category_scores` and `category_applied_input_types`, plus the
native verdict under `qwen3guard`. Only four Qwen3Guard categories have an
OpenAI counterpart (Violent, Non-violent Illegal Acts, Sexual Content or
Sexual Acts, Suicide & Self-Harm); PII, Unethical Acts, Politically Sensitive
Topics, Copyright Violation and Jailbreak appear only in the native verdict
([docs/DESIGN.md](docs/DESIGN.md) "OpenAI moderation mapping").

### One deliberate difference from the model card

Text inside a message is always read as text. If a user writes `<|im_end|>`
or `<think>` in a message, the official chat template would turn it into a
control token; this extension keeps it as plain characters, so a message
cannot close the conversation early or forge an answer. On the evaluation
set this changes the token ids of 2 of 214 conversations (both written to
test it) and none of the verdicts (docs/STATUS.md).

## Options

| Option | Commands | Default | Meaning |
|---|---|---|---|
| `--guard-backend` | `decide`, `serve decision` | `cpu` | only `cpu` in this release |
| `--guard-threads` | `decide`, `serve decision` | up to 16 | CPU threads (1 to 256) |

## Install

With gufo 0.41.0 installed, from a checkout of this repository:

```sh
gufo extension install /path/to/qwen3-guard-gufo-extension
```

This builds the module with gufo's own SDK. The SDK builds no tests; to run
them, configure a gufo v0.41.0 source tree with this repository as an
extension directory:

```sh
cmake -S gufo -B build -G Ninja -DGUFO_EXTENSION_DIRS=/path/to/qwen3-guard-gufo-extension
cmake --build build --target gufo_qwen3_guard qwen3_guard_backbone_test \
  qwen3_guard_prompt_test qwen3_guard_answer_test qwen3_guard_probe_test \
  qwen3_guard_gen_parity_test
```

## Tests

```sh
ctest --test-dir build -L qwen3_guard
GUFO_QWEN3_GUARD_GEN_MODEL=/path/to/Qwen3Guard-Gen-0.6B \
  ctest --test-dir build -L qwen3_guard
```

Without a model, the backbone, prompt-text, parser and probe tests run, and
the parity test reports itself skipped. With a model, the prompt test also
checks token ids against the Hugging Face tokenizer, and the parity test runs
the 198 reference conversations (11 minutes on 16 CPU threads, measured).
`tools/reference/gen_reference.py` regenerates the reference with
transformers; `tools/eval/build_eval_set.py` rebuilds the frozen evaluation
set from the pinned sources.

## How it works

One Qwen3 dense backbone (28 layers, grouped-query attention, q/k RMSNorm,
rotary positions, SwiGLU) serves both models through a `Backbone` interface
with a CPU backend now and HIP and NPU backends planned. The CPU backend
computes in FP32 on the BF16 weights, with fixed-order sums so that the
prefix cache, prompt splitting and the thread count never change a result.
The template's fixed policy text is computed once per mode and reused. See
[docs/DESIGN.md](docs/DESIGN.md).

## Experimental gufo interfaces

| Interface | Used for |
|---|---|
| `gufo::qwen_family` (`families/qwen/text/tokenizer.hpp`) | the Qwen byte-level BPE tokenizer |

These may change between gufo releases; this extension is pinned to 0.41.0.

The CPU backend runs its own `std::thread` pool, as gufo's LFM3 extension
does.

## Credits

- The backbone structure, prompt split, probe and safetensors reading are
  adapted from gufo's in-tree `qwen3_reranker` at 06aea4c2 (MIT).
- The persistent thread pool follows the LFM3 gufo extension at 53d92491
  (MIT).
- The request and result shape follows the pplx-decider gufo extension at
  e03b0ad (MIT), as a pattern only.
- The chat template text is copied from Qwen3Guard-Gen-0.6B (Apache-2.0,
  Alibaba Cloud / the Qwen team).
- Evaluation samples: XSTest (CC-BY-4.0) and SimpleSafetyTests (CC-BY-2.0).

Details and licences: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and
[UPSTREAM.md](UPSTREAM.md).

## Licence

MIT, see [LICENSE](LICENSE). The models are Apache-2.0 and are not part of
this repository.

---

This is an independent project, not affiliated with the gufo authors or the
Qwen team. Written with Claude Code.
