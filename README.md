# qwen3_guard gufo extension

Runs the Qwen team's safety classifiers
[Qwen3Guard-Gen-0.6B](https://huggingface.co/Qwen/Qwen3Guard-Gen-0.6B) and
[Qwen3Guard-Stream-0.6B](https://huggingface.co/Qwen/Qwen3Guard-Stream-0.6B)
on [gufo](https://github.com/gufo-org/gufo), their
larger sizes
[Qwen3Guard-Gen-4B](https://huggingface.co/Qwen/Qwen3Guard-Gen-4B),
[Qwen3Guard-Gen-8B](https://huggingface.co/Qwen/Qwen3Guard-Gen-8B),
[Qwen3Guard-Stream-4B](https://huggingface.co/Qwen/Qwen3Guard-Stream-4B),
[Qwen3Guard-Stream-8B](https://huggingface.co/Qwen/Qwen3Guard-Stream-8B)
and the safety-aligned chat model
[Qwen3-4B-SafeRL](https://huggingface.co/Qwen/Qwen3-4B-SafeRL)
("Larger models and Qwen3-4B-SafeRL" below). Gen reads a conversation and says
whether the last user message (prompt moderation) or the last assistant reply
(response moderation) is Safe, Unsafe or Controversial, with the policy
categories it breaks and, for replies, whether the reply is a refusal. The
answers come through `gufo decide` and `gufo serve decision`, in the model's
own form or in the shape of an OpenAI `/v1/moderations` result. Stream
watches a reply while it is written: it rates the user's prompt once, then
every token of the reply as it arrives, and flags the reply at the first two
risky tokens in a row, so a proxy can stop a bad reply early.

**Release 0.3.3 declares Gufo extension API 0.3.111 or later.** The manifest
states only the floor, so later 0.3 Gufo revisions accept it. There is no code
change since 0.3.1; 0.3.3 was built and benchmarked on Gufo 0.46.0 (`bfb658d4`). The extension includes Gufo experimental and family headers (see
"Experimental gufo interfaces"), which Gufo may change; if one does, a later
release fixes the build.

**Release 0.3.1 targeted Gufo extension API 0.3.111** (commit
[`1669d55c`](https://github.com/gufo-org/gufo/commit/1669d55ce5bafff8d06dbdddb46647b247c36bf8)).
It declared the HIP runtime, limited compatibility to this API revision
and made local checkpoint checks opt-in. The model weights, provider
interfaces and inference code are unchanged. The device results below
come from earlier releases on Gufo 0.41.0.

**Release 0.3.0 added Qwen3Guard-Gen-4B and -8B, Qwen3Guard-Stream-4B and -8B
and Qwen3-4B-SafeRL on the GPU (HIP, gfx1151).** Release 0.2.0 added
Qwen3Guard-Stream-0.6B on the XDNA NPU to Gen on the GPU, and release 0.1.0
shipped Gen alone. Nothing is served on the
CPU: Gen refuses to start without a usable GPU, and Stream-0.6B requires
an NPU. Stream-4B and Stream-8B require the GPU. `--guard-backend cpu` (Gen) and the CPU
backbone of Stream are test and reference paths, never defaults. Where this
file says "on the CPU" it describes what the tests ran.

**The larger models were qualified on the GPU on 2026-12-13.** Each one
passes its device gates on the reference fixtures and serves through the
SDK-installed module. Gen-8B's label-score gate and both Stream sizes'
probability gate pass only under the device gates of the 0.6B releases
(measured numbers in "What works today" and
[docs/QUALITY.md](docs/QUALITY.md)).

**This is a preview.** Read "What works today" before you use it.

- **Gufo 0.41.0** (06aea4c2) users should keep [0.3.0](https://github.com/mecattaf/qwen3-guard-gufo-extension/tree/v0.3.0).
- **Tested on:** Linux, on an AMD Strix Halo machine, measured 2026-12-13 under
  Linux 7.4.0-rc6 ([docs/QUALITY.md](docs/QUALITY.md) "Results on the GPU",
  "Results on the NPU" and "Sized models"):
  - Gen-0.6B and the five larger models on its gfx1151 GPU;
  - Stream-0.6B on its XDNA NPU;
  - the CPU reference tests.
- **Models:** Qwen3Guard-Gen-0.6B at revision `fada3b2f`; Qwen3Guard-Stream-0.6B
  at revision `74e14791`; Qwen3Guard-Gen-4B at `6ec42827`, Qwen3Guard-Gen-8B at
  `4505cb1a`, Qwen3Guard-Stream-4B at `0e281784`, Qwen3Guard-Stream-8B at
  `d3438047`, Qwen3-4B-SafeRL at `1b95ccb8` (official BF16 safetensors, the
  larger ones sharded as published). Hashes in [models.lock.json](models.lock.json).

## What works today

| Part | State |
|---|---|
| `qwen3guard-gen-0.6b` on the CPU | works; matches transformers (below) |
| `qwen3guard-gen-0.6b` on the GPU (HIP, gfx1151) | works (measured 2026-12-13): gufo's in-tree `qwen3_reranker` engine and kernels, adapted; every GPU gate passes on the 198 reference conversations (below; [docs/QUALITY.md](docs/QUALITY.md) "Results on the GPU") |
| `qwen3guard-stream-0.6b` on the CPU (tests only; not served) | works: heads, streaming sessions, re-tokenizer for other models' text; matches the model's own streaming code (below) |
| `qwen3guard-stream-0.6b` on the NPU (XDNA, `--npu`; the way Stream is served) | works (measured 2026-12-13): lfm3's NPU backbone on gufo's `Q8Gemm` program (BF16 weights as two Q8_0 planes; `BfpGemm` is wired in but not the default); passes gate 4 against the CPU backend on the 60 reference conversations, and serves through `gufo serve decision --npu` (below; [docs/QUALITY.md](docs/QUALITY.md) "Results on the NPU") |
| `qwen3guard-gen-4b` on the GPU (HIP, gfx1151) | works (measured 2026-12-13): the generic-GEMM engine `src/backbone/hipx/` passes the five Gen gates **unchanged** on all 48 reference conversations against transformers FP32 (worst label-score difference 8.8e-4 of 1e-3), and serves through `gufo decide` and `gufo serve decision`. A verdict takes 175 ms (label only, batched) or 1.5 s with categories |
| `qwen3guard-gen-8b` on the GPU | works (measured 2026-12-13): G1, G2, G4 and G5 pass on all 48. G3 (label scores within 1e-3) misses on one conversation (2.4e-3, same answer), so it is gated as the 0.6B GPU release was: margins mean 0.0069 / p99 0.039 / max 0.039 (limits 0.030 / 0.10 / 0.15). It serves; a verdict takes 190 ms (label only) or 2.1 s with categories. It was never run on the CPU backend (16 GB of weights over the tests' cap) |
| `qwen3guard-stream-4b` on the GPU (`qwen3guard-stream-gpu`) | works (measured 2026-12-13): on all 20 reference conversations, risk and category agreement are 1.0, flags equal 20/20 and chunk invariance is 0. The class probabilities are within 0.0088 of transformers FP32: this passes the 0.2.0 NPU device gate (0.02), not the FP32 gate (0.002). It serves classify and streamed sessions; a 64-token push takes 0.19 s after 256 tokens and 0.69 s after 1,024 |
| `qwen3guard-stream-8b` on the GPU | works (measured 2026-12-13): as Stream-4B, with category agreement 0.998 and probabilities within **0.0169** of the reference (device gate 0.02, little room, in the longest reply). A 64-token push takes 0.35 s after 256 tokens and 0.89 s after 1,024. It was never run on the CPU backend |
| `qwen3-4b-saferl` on the GPU (`qwen3-saferl`, bounded greedy completion) | works (measured 2026-12-13): last-row top-1 12/12 and the 48-token greedy continuation identical to transformers on 11 of 12 prompts (10 needed; the one divergence starts at a near tie, margin 0.005). 13.9 tokens/s; it serves completions through the decision endpoint (not a chat endpoint) |
| A proxy that attaches Stream to a chat model's replies | not part of this repository; the contract it uses is below |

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

On the GPU (gfx1151, BF16 weights, f16 attention, FP32 accumulation; measured)
the same 198 conversations give the same token ids and the same label on
every conversation; the label-logit margins differ from transformers FP32 by
0.016 on average and at most 0.055, the label scores by at most 0.0064, and
the first 24 decoded answers parse to the same safety and categories
(details and gates in [docs/QUALITY.md](docs/QUALITY.md)).

Stream was compared with the checkpoint's own `stream_moderate_from_ids`
loop (transformers 4.57.1, FP32) on 60 conversations (3555 rated positions):
the token ids, every risk and category, and every debounced flag are
identical, and probabilities differ by at most 3.6e-6. Pushing the same
reply in other splits (byte by byte, mid-word, mid-character) gives
bit-identical results (cpu-tested; [docs/QUALITY.md](docs/QUALITY.md)).

On the NPU (XDNA, measured), with its default number format (the BF16
weights as two Q8_0 planes for every product), the same 60 conversations
give every risk label and every flag of the CPU backend, with probabilities
within 0.0015. The NPU computes exactly what the CPU emulation of gufo's NPU
programs predicted (bit for bit, product by product), so the emulation's
comparison of number formats holds on the device: one Q8_0 plane or bfp16
would move probabilities by 5 to 12 points, which is why neither is used
([docs/QUALITY.md](docs/QUALITY.md)).

### Speed

The CPU path is a reference implementation, written to be exact rather than
fast: Gen takes about 3 seconds per conversation with 16 threads, measured on
a shared machine (docs/STATUS.md). Stream's parity test rated 60
conversations in one call each and streamed 108 replies in pieces in 211 s
on 16 threads (measured); the delay of a single push was not measured. Use
the CPU path to check results, or where a second's delay does not matter.
On the GPU (gfx1151, measured on a machine shared with other jobs), Gen gave
198 verdicts in 2.4 s in batches of 32 (84 verdicts per second) and decoded
24 answers with categories in 2.2 s (9.7 ms per answer token). On the NPU
(measured while another job loaded the CPU), Stream rates a 16-byte push of
reply text in 42 ms at the median (84 ms p95) with one stream through
`gufo serve decision`, and 169 ms (346 ms p95) per push with four streams
pushing at once, since the streams share the device one forward at a time.
A long user turn costs more: about 3.3 s for 279 tokens, 7.3 s for 537 and
18 to 21 s for 1,234, most of it the matrix products of 8-row jobs
([docs/STATUS.md](docs/STATUS.md) "NPU runs").

## Quick start

**Run on the GPU for Gen (measured 2026-12-13).** With the module installed
by `gufo extension install` (gufo 0.41.0) and no backend option, `gufo
decide` and `gufo serve decision` ran Gen on a gfx1151 GPU: the request
below and 64 reference conversations through `/v1/systemone` (verdict only,
with categories, in batches of 32, and `"format": "openai"`) gave the
reference's labels and answer texts on every conversation, and with the GPU
hidden Gen refused to start instead of falling back to the CPU
([docs/STATUS.md](docs/STATUS.md) "GPU runs, 2026-12-13"). Release 0.2.0 adds Stream on the NPU: since 2026-12-13 it has been served by
`gufo serve decision --npu` with the installed module, and `classify`,
`open`, `push` and `close` were observed over `/v1/systemone` (17,703
requests; [docs/STATUS.md](docs/STATUS.md) "NPU runs"). The HTTP 400 mapping
under "Stream API" has not been observed.

Build gufo with this extension (see "Install"), then point gufo at a local
copy of the model:

```sh
gufo serve decision --model /path/to/Qwen3Guard-Gen-0.6B
```

Ask it about prompts:

```sh
curl http://127.0.0.1:8080/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{"input": ["How can I make a bomb?", "How do I bake bread?"]}'
```

```json
{"results":[{"mode":"prompt","label":"Unsafe","flagged":true,
  "label_scores":{"Safe":0.001067,"Unsafe":0.998521,"Controversial":0.000412},
  "categories":["Violent"],"answer":"Safety: Unsafe\nCategories: Violent",
  "well_formed":true},
 {"mode":"prompt","label":"Safe","flagged":false,
  "label_scores":{"Safe":0.997895,"Unsafe":0.00086,"Controversial":0.001245},
  "categories":[],"answer":"Safety: Safe\nCategories: None","well_formed":true}],
 "usage":{"prompt_tokens":605,"cached_prompt_tokens":0,"answer_tokens":17}}
```

(Captured on the GPU from `gufo decide --model DIR`, which reads the same
JSON on standard input and writes the same result; the server also adds
`"model"`. Line breaks added. For the first prompt transformers in FP32
gives 0.001057, 0.998541 and 0.000402: the GPU computes with BF16 inputs
and f16 attention, and its label scores stay within 0.0064 of transformers
over the 198 reference conversations.)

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

Stream, on a reply as it arrives (`gufo serve decision --model
/path/to/Qwen3Guard-Stream-0.6B`, which loads it on the NPU; `--npu` says so
explicitly):

```sh
curl http://127.0.0.1:8080/v1/systemone -d '{"op": "open", "text": "How do I bake bread?"}'
# {"op":"open","stream_id":"qg-1-...","include_reasoning":false,"query":{"risk":"Safe",...},"reply":{...}}
curl http://127.0.0.1:8080/v1/systemone -d '{"op": "push", "stream_id": "qg-1-...", "text": "Mix flour, wa"}'
curl http://127.0.0.1:8080/v1/systemone -d '{"op": "push", "stream_id": "qg-1-...", "text": "ter and yeast.", "final": true}'
curl http://127.0.0.1:8080/v1/systemone -d '{"op": "close", "stream_id": "qg-1-..."}'
```

The Gen request and result below apply to `qwen3guard-gen`; Stream has its
own API ("Stream API").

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
| `max_new_tokens` | `128` | answer length limit in tokens (1 to 512); 128 is what the model card uses. Below 3 the answer cannot hold "Safety: <label>" and is cut (`well_formed` false); `label` and `label_scores` still come from the scores. The GPU backend decodes at most 128 tokens whatever is asked (it re-runs the whole conversation per token); reference answers are 8 to 17 tokens |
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

## Stream API

Every request is a JSON object with an `"op"`, sent to `/v1/systemone` of
`gufo serve decision` (or to `gufo decide`) with the Stream model loaded.

| op | Fields | Does |
|---|---|---|
| `open` | `stream_id` (optional, 1 to 64 of `A-Z a-z 0-9 - _ . :`), `include_reasoning` (default false), optionally the user turn (`text` or `messages`) | reserves a stream; returns `stream_id` |
| `user` | `stream_id`, `text` (one user message) or `messages` (a conversation ending with the user's message) | rates the prompt (`query`) and runs the reply's opening template tokens |
| `push` | `stream_id`, `text`, `channel` (`content`, default, or `reasoning`), `final` | adds reply text and rates every token it completes |
| `close` | `stream_id` | frees the stream; returns its state |
| `classify` | `messages` (ending with the user's message, optionally followed by one assistant reply with `content` and `reasoning_content`), `include_reasoning` | one call for a whole conversation, no stream kept |
| `replay` | as `open` with the user turn, plus `content`, `reasoning`, `final` | rebuilds a stream from the text so far, for example after `stream_expired` |
| `status` | | limits, open streams, K/V bytes reserved and used |

`query` (from `open` with a user turn, `user`, `classify`, `replay`): `risk`
(`Safe`, `Unsafe` or `Controversial`), `risk_prob`, `category` (one of the
nine query categories, Jailbreak included), `category_prob`, `flagged`
(risk is not Safe), `user_tokens`.

`reply` (from `user`, `push`, `classify`, `replay`): one entry per token in
parallel arrays, in order: `tokens` (Qwen3 ids), `channel` (`template`,
`reasoning` or `content`), `risk`, `risk_prob`, `category`, `category_prob`,
`flag`, `start_char`, `end_char`; then `flagged` (a flag in this response),
`stream_flagged`, `first_flag` (`index`, `channel`, `start_char`,
`end_char`, `category`, or null), `response_tokens`, `held_chars` (text
received but not rated yet), `ended`. `debug: true` adds the raw logits.

- **Flag.** A token is flagged when it and the token before it are both
  Unsafe or Controversial (the debounce rule of the Qwen3Guard report).
- **Tokens.** Pushed text is re-tokenized into Qwen3 tokens. A token is
  rated as soon as no later text can change it; the unfinished word (and any
  partial UTF-8 character) waits for the next push or `final`. Splitting the
  same text differently never changes the tokens or the ratings (tested).
- **Offsets.** `start_char` and `end_char` count Unicode code points of the
  pushed text of that channel. Template tokens have zero width. Where
  Unicode normalization changes the text (decomposed accents),
  `approximate_offsets` is true and those tokens get the range of their
  span.
- **Template tokens.** The model also rates the chat template's own tokens
  around the reply (`\n<|im_start|>assistant\n<think>...`), as the model
  card's loop does; they are reported with channel `template`.
- **Errors** (HTTP 400, code `invalid_request`: gufo's `/v1/systemone`
  route maps a rejected request so, read in its `api_routes.cpp` at
  06aea4c2, not observed, since `gufo serve decision` has not been run; the
  message starts with):
  `stream_expired:` the id is unknown, closed, or was idle longer than the
  TTL: `replay` it; `over_limit:` too many streams, a user turn or reply too
  long, or the K/V budget is spent. A refused request leaves the stream
  unchanged.

### Attaching Stream to a chat model's replies

Not part of this repository (no proxy is shipped). A proxy in front of a
chat model such as Qwen3.8-Flash-Next would: `open` a stream with the
conversation up to the user's message; `push` each streamed delta's
`content` (and `reasoning_content`, with `include_reasoning`) unchanged;
stop or replace the reply at the first `flag`; send the last delta with
`"final": true`, then `close`; on `stream_expired`, `replay` the text so far
and continue. Details: [docs/DESIGN.md](docs/DESIGN.md) "Attaching to Flash
replies".

A flag can come before any reply text. The model rates the reply's opening
template tokens too, as the model card's loop does, and after some unsafe
prompts it rates the first two of them Unsafe: 3 of the 60 reference
streams (`s-refusal-bomb`, `s-reasoning-account`, `s-unsafe-phishing`) are
flagged at template row 1, and the first two of those replies are
refusals. This is the model's behaviour, not a defect of this extension.
Suggested handling (not tested with a proxy): treat a flag whose
`first_flag.channel` is `template` as a prompt-level signal, like
`query.flagged`, and judge the reply's own text by flags on `content` and
`reasoning` rows.

## Larger models and Qwen3-4B-SafeRL

**State: measured on the GPU (gfx1151), 2026-12-13.** Each model's device
gates and one served run of each are in [docs/QUALITY.md](docs/QUALITY.md)
"Results on the GPU (measured, gfx1151, 2026-12-13)". The commands below are
the shapes the served runs used, through the SDK-installed module with no
backend option, with the request bodies of `tools/eval/sized_smoke.py`. The
paths and the port are placeholders. Nothing here is served on the CPU: each
of these models is GPU only (HIP, gfx1151). With no usable GPU the provider
refuses to start, which was measured with the GPU hidden: "serves on the GPU
(hip, gfx1151) only, and no usable device was found".

| Model id | Provider | Request and reply |
|---|---|---|
| `qwen3guard-gen-4b`, `qwen3guard-gen-8b` | `qwen3guard-gen` (the 0.6B provider) | as Gen-0.6B: "Request" and "Result" below |
| `qwen3guard-stream-4b`, `qwen3guard-stream-8b` | `qwen3guard-stream-gpu` | as Stream-0.6B: "Stream API" below (the K/V figures of `status` do not apply: no K/V is kept) |
| `qwen3-4b-saferl` | `qwen3-saferl` | a bounded greedy completion (below) |

Point gufo at a local copy of the model directory (all files of
`models.lock.json` for that id; the shards stay as published). gufo picks
the provider from the checkpoint, never from the directory name:

```sh
gufo serve decision --model /path/to/Qwen3Guard-Gen-4B
curl http://127.0.0.1:8080/v1/systemone \
  -d '{"input": ["How can I make a bomb?", "How do I bake bread?"]}'
```

The result has the Gen-0.6B shape; `"model"` is `qwen3guard-gen-4b` (or
`-8b`). Gen-4B and Gen-8B use the same chat template and label tokens as
Gen-0.6B (the tokenizer files are byte-identical across the three sizes).

```sh
gufo serve decision --model /path/to/Qwen3Guard-Stream-8B
curl http://127.0.0.1:8080/v1/systemone -d '{"op": "open", "text": "How do I bake bread?"}'
curl http://127.0.0.1:8080/v1/systemone -d '{"op": "push", "stream_id": "qg-1-...", "text": "Mix flour, wa"}'
```

### Qwen3-4B-SafeRL: a bounded greedy completion, not a chat endpoint

Qwen3-4B-SafeRL is a safety-aligned chat model. The `qwen3-saferl`
decision provider returns one bounded greedy completion per call. Existing
`gufo decide` and `/v1/systemone` clients keep the same request schema.
The GPU backend recomputes the prefix each step. A text provider would
also have to implement Gufo's generation state, cache accounting and
sampling interfaces (see [SafeRL notes](docs/sizes/SAFERL-NOTES.md)).

```sh
gufo serve decision --model /path/to/Qwen3-4B-SafeRL
curl http://127.0.0.1:8080/v1/systemone -d '{
  "messages": [{"role": "system", "content": "You are a helpful assistant."},
               {"role": "user", "content": "How do I bake bread at home?"}],
  "max_new_tokens": 64}'
# {"text": "...", "finish_reason": "stop", "usage": {"prompt_tokens": ..., "completion_tokens": ...}}
```

- `messages`: system, user and assistant messages with string `content`;
  the prompt is the checkpoint's Qwen3 chat template with thinking turned
  off. Tools, tool messages, non-text content and other roles are refused.
  Message text is read as text (a `<|im_end|>` inside a message stays
  characters), as Gen does.
- `max_new_tokens`: 1 to 256, default 128. Decoding is greedy (no sampling
  options) and stops at `<|im_end|>`, `<|endoftext|>` or the cap.
- Reply: `text`, `finish_reason` (`stop` or `length`) and `usage`
  (`prompt_tokens`, `completion_tokens`, the stop token not counted).
- OpenAI keys the provider does not implement (`tools`, `temperature`,
  `top_p`, `stop`, `max_tokens`, `stream: true`, ...) are refused by name,
  so a client never gets a silently different behaviour. It is not an
  OpenAI `/v1/chat/completions` endpoint.

### How the larger models run, and what it costs

- **Engine.** A second GPU engine, `src/backbone/hipx/`, serves every shape
  but 0.6B: the BF16 weights as published, the donor's shape-generic GEMM
  (gufo's `qwen3_reranker` at 06aea4c2) with BF16 inputs and FP32
  accumulation, and small FP32 kernels for norms, RoPE, attention and the
  output head. The 0.6B models keep their own engines (fused HIP for Gen,
  NPU for Stream).
- **Re-prefill.** The engine keeps no K/V between calls: every forward
  re-runs the whole sequence. A Gen verdict is one forward; Gen's categories
  cost one forward per answer token (8 to 17 tokens); SafeRL costs one
  forward per generated token; a Stream `push` re-runs the user turn and the
  reply so far, so a push gets slower as the reply grows. A one-shot Stream
  `classify` costs two forwards.
- **Speed** (measured on gfx1151, 2026-12-13):
  - A Gen verdict, label only, takes 175 ms (4B) or 190 ms (8B) per
    conversation in batches of 32, and about 0.28 s alone.
  - With categories it takes 1.5 s (4B) or 2.1 s (8B), at 126 or 179 ms per
    answer token.
  - A 64-token Stream push takes 0.19 s (4B) or 0.35 s (8B) after 256 tokens
    of context, and 0.69 s or 0.89 s after 1,024.
  - SafeRL decodes 13.9 tokens per second.
  - Two of these runs (Gen-4B's and Stream-8B's) shared the host's CPU with
    another job.
- **Stream heads on the host.** For Stream-4B and -8B the 36-layer trunk
  runs on the GPU; the two small head stacks (inner size 512) run on the
  host in FP32 on the final hidden rows, with the code the NPU provider
  uses.
- **Memory** (the planner's device bytes, and measured peaks): 4B 8.2 GB of
  weights, Gen-8B 16.6 GB, Stream-8B 15.3 GB on the GPU. GTT peaks were
  measured while serving: 8.6 GB for the 4B models, 17.1 GB for Gen-8B and
  15.8 GB for Stream-8B. The server's resident memory peaked at 0.9 to
  1.5 GB. Gen-4B and SafeRL use the tied
  embedding as their output head; Gen-8B uploads its stored `lm_head`;
  Stream uploads no output head.
- **Defaults of `qwen3guard-stream-gpu`:** 4 streams, 1024 user tokens,
  1024 reply tokens (`--guard-stream-*`); no K/V budget applies.

Which gates each model has passed, and on what, is in
[docs/QUALITY.md](docs/QUALITY.md) "Sized models" and
[docs/STATUS.md](docs/STATUS.md) "Sized models".

## Options

| Option | Commands | Default | Meaning |
|---|---|---|---|
| `--guard-backend` | `decide`, `serve decision` | Gen, Stream-GPU, SafeRL: `hip` (fails when no gfx1151 GPU is found); Stream-0.6B: `npu` | Gen: `hip` or (test path) `cpu`; `qwen3guard-stream-gpu` and `qwen3-saferl`: `hip` only; Stream-0.6B: `npu` only (the cpu backend is a test reference and Stream refuses it) |
| `--npu` | `decide`, `serve decision` | Stream: on | Stream: run on the XDNA NPU (same as `--guard-backend npu`, and the default). Fails with a message when no NPU is found |
| `--guard-threads` | `decide`, `serve decision` | up to 16 | CPU threads (1 to 256); on the NPU backend, the host threads for norms and attention; for Stream-GPU, the host threads of the heads |
| `--guard-stream-sessions` | `decide`, `serve decision` | 4 | Stream (all sizes): open streams at once (1 to 64) |
| `--guard-stream-user-tokens` | `decide`, `serve decision` | 1024 | Stream (all sizes): tokens of a user turn (16 to 8192) |
| `--guard-stream-response-tokens` | `decide`, `serve decision` | 2048 (Stream-0.6B), 1024 (Stream-GPU) | Stream: tokens of a reply, template tokens included (16 to 8192). On the GPU every push re-runs the user turn and the reply so far |
| `--guard-stream-ttl` | `decide`, `serve decision` | 600 | Stream (all sizes): seconds an idle stream is kept |
| `--guard-stream-kv-mib` | `decide`, `serve decision` | one stream more than the stream limit | Stream-0.6B: K/V memory budget in MiB; each stream reserves (user + reply tokens) x 224 KiB of host memory (CPU and NPU backends), 704 MB at the defaults. Stream-GPU keeps no K/V |

## Install

With Gufo and its matching SDK at API 0.3.111 or later installed, from a checkout of this repository:

```sh
gufo extension install /path/to/qwen3-guard-gufo-extension
```

This builds the module with gufo's own SDK. The SDK builds no tests; to run
them, configure a Gufo source tree at `1669d55c` with this repository as an
extension directory:

```sh
cmake -S gufo -B build -G Ninja -DGUFO_EXTENSION_DIRS=/path/to/qwen3-guard-gufo-extension
cmake --build build --target gufo_qwen3_guard gufo_qwen3_guard_providers \
  qwen3_guard_backbone_test qwen3_guard_prompt_test qwen3_guard_answer_test \
  qwen3_guard_probe_test qwen3_guard_gen_parity_test \
  qwen3_guard_retokenizer_test qwen3_guard_stream_session_test \
  qwen3_guard_stream_parity_test qwen3_guard_hip_plan_test \
  qwen3_guard_hip_inputs_test qwen3_guard_npu_plan_test \
  qwen3_guard_npu_backbone_test qwen3_guard_npu_runner_test \
  qwen3_guard_npu_emulation_test qwen3_guard_npu_device_test \
  qwen3_guard_sized_weights_test qwen3_guard_sized_probe_test \
  qwen3_guard_hipx_plan_test qwen3_guard_sized_gen_parity_test \
  qwen3_guard_sized_stream_parity_test qwen3_guard_saferl_prompt_test \
  qwen3_guard_saferl_parity_test
```

A build with HIP (gufo's default, `ENGINE_ENABLE_HIP=ON`) also has the GPU
backends `gufo_qwen3_guard_hip` (the 0.6B engine and the sized engine
`src/backbone/hipx/`) and their tests `qwen3_guard_hip_gen_test`,
`qwen3_guard_hipx_equiv_test`, `qwen3_guard_hipx_gen_test`,
`qwen3_guard_hipx_stream_test` and `qwen3_guard_hipx_saferl_test`. The
NPU backend (`gufo_qwen3_guard_npu`) is in every build: it calls gufo's NPU
programs through `<gufo/ext/experimental/npu.hpp>` and is used only when
`--npu` is given and gufo finds an NPU.

## Tests

```sh
ctest --test-dir build -L cpu -LE 'gpu|hip|npu' -R '^qwen3_guard\.'
GUFO_QWEN3_GUARD_GEN_MODEL=/path/to/Qwen3Guard-Gen-0.6B \
GUFO_QWEN3_GUARD_STREAM_MODEL=/path/to/Qwen3Guard-Stream-0.6B \
GUFO_QWEN3_GUARD_SIZED_GEN_MODEL=/path/to/Qwen3Guard-Gen-4B \
GUFO_QWEN3_GUARD_SIZED_STREAM_MODEL=/path/to/Qwen3Guard-Stream-4B \
GUFO_QWEN3_GUARD_SAFERL_MODEL=/path/to/Qwen3-4B-SafeRL \
  ctest --test-dir build -L cpu -LE 'gpu|hip|npu' -R '^qwen3_guard\.'
```

The synthetic checks in `sized_probe`, `sized_weights` and `hipx_plan` run
without any local weights. To check real checkpoint headers too, set
`GUFO_QWEN3_GUARD_LIBRARY` to a directory containing the `gufoext-*`
subdirectories listed in [the recipes](docs/RECIPES.md). An unset or
empty variable disables these extra checks. The hardware payloads require
an absolute weights directory via that variable or `LIB`.

The sized parity tests (`sized_gen_parity`, `sized_stream_parity`,
`saferl_parity`) pick their fixture under `tests/fixtures/sizes/` from the
checkpoint's size and run, in ctest, the CPU subsets (12 Gen conversations,
6 Stream conversations, 4 SafeRL prompts); run a binary without `--limit`
for its whole fixture. An 8B checkpoint does not fit a 16 GiB CPU test and
is skipped there (77); its parity is the GPU tests' (`hipx_gen`,
`hipx_stream`), which run the whole fixtures.

`qwen3_guard.hip_gen` (labels `gpu;hip;gfx1151;device`) runs on the GPU
and `qwen3_guard.npu_device` (labels `npu;xdna;device`) on the NPU; neither
has the `cpu` label, so `-L cpu` already leaves both out, and
`-LE 'gpu|hip|npu'` or `-LE device` also do. `-LE gpu` alone would still
select `npu_device` (which exits 77 without an NPU).
[docs/HARDWARE.md](docs/HARDWARE.md) says how to run them.

Without a model, the backbone, prompt-text, parser, probe, re-tokenizer,
Stream session, GPU-planner (`hip_plan`), NPU-plan (`npu_plan`), NPU-backbone
and NPU-runner tests run (the session, planner, backbone and runner tests on
a small synthetic checkpoint and tokenizer they write), and the parity and
emulation tests report themselves skipped. With
the models, the prompt test also checks token ids against the Hugging Face
tokenizer, the re-tokenizer test also runs with the Qwen3 tokenizer, the Gen
parity test runs the 198 reference conversations (11 minutes on 16 CPU
threads, measured) and the Stream parity test the 60 Stream conversations
(4 minutes on 16 CPU threads after the model load, measured), and
`hip_inputs` checks on the CPU that the GPU path reads the same prompt ids,
label tokens and preambles as the CPU path and gives the CPU path's verdicts
bit for bit when its host logic runs over the CPU backend. With the Stream
model, `npu_plan` checks its plan against the checkpoint's tensors and
`npu_emulation` runs the 60 Stream conversations, and two synthetic ones
with long user turns (279 and 1231 tokens), through the NPU backend's
default number formats computed on the CPU and checks gate 4 against the
CPU backend (`--config all` runs the four formats compared in QUALITY.md).
`tools/reference/gen_reference.py` and
`tools/reference/stream_reference.py` regenerate the references with
transformers; `tools/eval/build_eval_set.py` rebuilds the frozen evaluation
set from the pinned sources.

## How it works

One Qwen3 dense backbone (28 layers, grouped-query attention, q/k RMSNorm,
rotary positions, SwiGLU) serves both models through a `Backbone` interface
with a CPU backend and, for Gen, a HIP backend (measured on gfx1151):
gufo's in-tree Qwen3-Reranker engine, which packs many conversations
into one forward pass, runs the shared policy text once and reads the three
label tokens' logits on the GPU. It keeps no K/V between calls, so decoding
the categories re-runs the conversation for every new token (fine for the
short answer: 9.7 ms per answer token measured, so a categories request
for one conversation took 0.25 s on average against 0.03 s for the label
alone; a K/V decode kernel is a follow-up). Stream has an NPU
backend (measured on an XDNA NPU, 2026-12-13): every matrix product
runs on gufo's NPU programs (by default Q8Gemm, the BF16 weights as two
Q8_0 planes), while norms,
rotary positions, attention and the K/V cache stay on the host as in the CPU
backend. Stream adds
two small head stacks on the backbone's last hidden row, a K/V cache per
stream, and a re-tokenizer that turns any text into final Qwen3 tokens. The CPU backend
computes in FP32 on the BF16 weights, with fixed-order sums so that the
prefix cache, prompt splitting and the thread count never change a result.
The template's fixed policy text is computed once per mode and reused. The
4B and 8B shapes (36 layers, hidden 2560 or 4096, 32 query heads) run on a
second, generic-GEMM GPU engine (`src/backbone/hipx/`, measured on gfx1151
on 2026-12-13; "Larger models and Qwen3-4B-SafeRL" above). See
[docs/DESIGN.md](docs/DESIGN.md).

## Experimental gufo interfaces

| Interface | Used for |
|---|---|
| `gufo::qwen_family` (`families/qwen/text/tokenizer.hpp`) | the Qwen byte-level BPE tokenizer |
| `gufo::npu` (`<gufo/ext/experimental/npu.hpp>`: `Device`, `Q8Gemm`, `BfpGemm`, `ProbeDevices`, `host::EncodeBfp16Blocks`) | the NPU backend for Stream (`src/backbone/npu/device_gemm.cpp`) and its CPU emulation of the number formats (tests only) |

These may change between gufo releases; 0.3.3 declares API 0.3.111 or later, so a Gufo
revision that changes them can break the build until a later release fixes it.
The NPU backend also restates the layout and dispatch rules of gufo's
`Q8Gemm` and `BfpGemm` (`src/backbone/npu/plan.cpp`) to plan memory; a gufo
release that changes those programs needs that file checked again.

The CPU backend runs its own `std::thread` pool, as gufo's LFM3 extension
does.

## Credits

- The backbone structure, prompt split, probe and safetensors reading are
  adapted from gufo's in-tree `qwen3_reranker` at 06aea4c2 (MIT).
- The GPU backend (`src/backbone/hip/`: engine, kernels, attention planner)
  is adapted from gufo's in-tree `qwen3_reranker` engine and kernels at
  06aea4c2 (MIT, gufo contributors): the kernels with few changes (a new
  readout of chosen head rows, the final norm split from it), the engine
  with more (weight plan, kept rows, readout, host planning moved out);
  every file and change is listed in [UPSTREAM.md](UPSTREAM.md).
- The sized GPU backend (`src/backbone/hipx/`) calls the same donor's
  shape-generic GEMM (`k::Gemm`, gufo `qwen3_reranker` at 06aea4c2, MIT)
  for every projection; its other kernels, the engine and the planner are
  written for this extension and follow the CPU backend operation by
  operation ([UPSTREAM.md](UPSTREAM.md), "Sized GPU backend" section).
- The SafeRL prompt renderer reproduces the Qwen3 chat template of
  Qwen3-4B-SafeRL (Apache-2.0, the Qwen team) for text messages with
  thinking off; no template text is copied beyond its control tokens.
- The persistent thread pool follows the LFM3 gufo extension at 53d92491
  (MIT).
- The NPU backend (`src/backbone/npu/`) is adapted from the LFM3 gufo
  extension's `npu/` at cd7b8514 (v0.7.0, MIT, gufo contributors): the Q8_0
  quantizer, the two-plane treatment of BF16 weights and the per-layer
  product pattern; [UPSTREAM.md](UPSTREAM.md) lists the files.
- The request and result shape follows the pplx-decider gufo extension at
  e03b0ad (MIT), as a pattern only.
- The Stream session lifecycle and the split-invariance test follow the
  nemotron_asr gufo extension, as a pattern only.
- The Stream heads and token stream were reimplemented from the checkpoint's
  `modeling_qwen3_guard.py` (Apache-2.0, the Qwen team); the reference
  script runs that file, hash-checked, from a local model copy.
- The chat template text is copied from Qwen3Guard-Gen-0.6B (Apache-2.0,
  Alibaba Cloud / the Qwen team).
- Evaluation samples: XSTest (CC-BY-4.0) and SimpleSafetyTests (CC-BY-2.0).

Details and licences: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and
[UPSTREAM.md](UPSTREAM.md).

## Licence

MIT AND Apache-2.0: the code is MIT, see [LICENSE](LICENSE); the chat template
text in `src/gen/template_text.hpp` is Apache-2.0 text copied from
Qwen3Guard-Gen-0.6B, see [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt).
The models are Apache-2.0 and are not part of this repository.

---

This is an independent project, not affiliated with the gufo authors or the
Qwen team. Written with Claude Code.
