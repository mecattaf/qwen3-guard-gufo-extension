# Design

How the qwen3_guard extension is built, and why. What has actually run is in
[STATUS.md](STATUS.md); what is planned is marked *planned*.

## Packaging

One extension, two decision providers, one shared backbone:

| Provider | Model id | Probe | State |
|---|---|---|---|
| `qwen3guard-gen` | `qwen3guard-gen-0.6b` | `architectures` has `Qwen3ForCausalLM`, `model.safetensors` exists, and the chat template in `tokenizer_config.json` contains `<BEGIN SAFETY POLICY>` and `'Safety: Controversial'` | runs on the CPU |
| `qwen3guard-stream` | `qwen3guard-stream-0.6b` | `architectures` has `Qwen3ForGuardModel` and `config.json` has the five head sizes | runs on the CPU (heads, sessions, re-tokenizer) |

The Gen probe looks at the template text, not the architecture alone, so a
plain Qwen3 chat model or gufo's own Qwen3-Reranker is never taken for the
guard (tests/probe_test.cpp). Resolve then requires the Qwen3-0.6B shape (28
layers, hidden 1024, 16/8 heads of 128, intermediate 3072, vocabulary
151936); larger Qwen3Guard sizes are refused with "this release runs
Qwen3Guard-Gen-0.6B only".

Placement chosen for the planned backends: Gen on the GPU (HIP), Stream on
the NPU. The CPU backend is built always and is the oracle for both.

## Backbone and backends

`src/backbone/backbone.hpp` is the device boundary:

- `Backend {kCpu, kHip, kNpu}`, chosen by `--guard-backend`. Gen's default
  is `hip` when the build has the hip backend and a gfx1151 GPU is visible,
  else `cpu` (`ChooseGenBackend`); Stream's default is `cpu` and it refuses
  `hip`. `npu` fails with "not part of this build".
- `SequenceState`: one sequence's KV cache with a fixed capacity.
  `NewState`, `Clone(state, length, capacity)`, `Truncate`.
- `Forward(state, ids, keep, hidden, cancelled)`: appends `ids` at the
  state's current position and writes the final-norm hidden rows listed in
  `keep` (indices into `ids`). Cancellation leaves the state unchanged.
- `Logits(hidden, rows, vocab_subset, out)`: the output head, full or over a
  subset of the vocabulary.
- `PrefillLast(seqs, keep_last, shared_prefix, head_ids, head_logits,
  hidden)`: independent prefills from position 0 that read the last
  `keep_last` rows of each sequence (hidden rows and logits over `head_ids`),
  keeping no state. The default runs `Forward` per sequence; hip packs them
  into one forward and runs a shared prefix once.
- `KeepsKv()`: false for hip, whose states hold token ids only.
- `DeviceLostError`: thrown when the GPU is gone; the Gen runner then refuses
  every later request (gufo's `DecisionRunner` has no `device_lost` hook in
  API 0.3.76, unlike `RerankRunner`).

Gen uses `Forward` for the prompt and one token at a time for decoding;
Stream uses `Forward` for the user turn and then for up to 16 reply tokens at
a time, keeping every row, with one `SequenceState` per stream.
`SequenceState::bytes()` and `Backbone::StateBytesPerPosition()` let the
session layer budget K/V memory before a state grows; the CPU state grows
geometrically but never past its capacity. An NPU backend (*planned*) follows the LFM3
extension's pattern (Q8Gemm for up to 16 rows, BfpGemm for longer prompts,
host ops for norms, RoPE and attention).

### HIP backend (written, compiled, not run)

`src/backbone/hip/` is gufo's in-tree Qwen3-Reranker engine at 06aea4c2
(MIT), copied with the smallest changes ([UPSTREAM.md](../UPSTREAM.md)):
BF16 weights repacked with row pitch k + 64, batch-invariant WMMA GEMMs
with fused epilogues (qkv + q/k-norm + RoPE, O + residual + norm, gate/up +
SiLU, down + residual), packed varlen attention over 16-query tiles,
canonical tiling at a boundary, a shared prefix run once per micro-batch,
the last layer trimmed to the rows that are read, micro-batches by tokens and
K/V slots, and HIP errors mapped to `kDeviceLost` or `kFailed`. Its kernels
are written for this one shape (Qwen3-0.6B), which Gen-0.6B has.

What changed for the guard:

- Readout: the reranker read one row per pair and dotted it with the "yes"
  and "no" rows of the head. The guard reads `keep_last` rows per sequence
  (the last prompt row and the two `Safety:` rows) through `FinalNorm` and
  `HeadRows`, which dots them with any list of head rows: the three label
  tokens on the device, or the whole vocabulary through `Logits()`.
- Boundary: the reranker split each pair at the token after `<Document>:`;
  the guard splits at the longest policy preamble (201 or 267 tokens) the
  sequence starts with, so a conversation's rows run the same tiles whether
  the preamble is shared or not.
- Output head: the Gen checkpoint stores `lm_head.weight` separately and sets
  `tie_word_embeddings`; like the CPU backend, hip reads the embedding unless
  `prefer_stored_lm_head` is set.
- Host planning (weight layout, packed rows, attention sequences, budgets,
  device bytes) moved to `plan.cpp` and `rr_plan.hpp`, which build without
  HIP and are tested on the CPU.

The engine keeps no K/V between calls. The adapter's states therefore hold
token ids, and `Forward` re-runs the whole sequence (`KeepsKv()` false).
`GenModel` takes its re-prefill path on such a backend: the verdicts of a
whole request in one `PrefillLast` per mode with the preamble shared (no
prefix cache: the shared prefix replaces it), and category decoding by
greedy re-prefill, every still-decoding conversation in step, at most 128
new tokens. The same path runs over the CPU backend in
`qwen3_guard.hip_inputs` and matches `Classify` bit for bit. Whether the
re-prefill decoding is fast enough, or a K/V decode kernel is needed, is to
be decided from GPU-lane timings ([HARDWARE.md](HARDWARE.md)).

Linking: `gufo_qwen3_guard_hip` exists only in HIP builds. The provider
registration (`gufo_qwen3_guard_providers`) links it there and passes its
factory to the Gen runner (`backbone::BackendFactories`); the runtime
library and the CPU tests never link HIP.

### CPU backend

FP32 arithmetic on the BF16 weights (each weight row is widened as it is
used). Q and K are RMS-normalised per head before RoPE (`rotate_half`, theta
1e6, the inverse frequencies computed in float as transformers does); grouped
attention maps head h to KV head h / 2; the MLP is SwiGLU.

Every dot product uses one fixed summation order (16 partial sums folded in
a fixed tree), every row is computed independently of the others, and work
is split across threads by rows only. So a row's result does not depend on
how a prompt is split into chunks, whether a prefix came from the cache, or
how many threads run: tests/backbone_test.cpp checks those cases bit for bit.
Prompts run in chunks of 256 rows; the last layer computes only the kept
rows.

### Tied output head

Qwen3-0.6B sets `tie_word_embeddings: true`, and the Gen file also stores an
`lm_head.weight`. The CPU backend uses the embedding, as transformers does
with that flag, compares it with the stored matrix at load time, and reports
"identical" or "differs and is unused" in its description;
`prefer_stored_lm_head` switches to the stored one. For Qwen3Guard-Gen-0.6B
at fada3b2f the two are identical (reference-captured: transformers 5.17.0
ties the head to the embedding, and the stored matrix equals it), so the
choice does not change any result for this model.

## Prompt

`src/gen/prompt.cpp` reproduces the Gen chat template byte for byte. The
fixed policy text is copied from `tokenizer_config.json` by
`tools/reference/extract_template.py` into `src/gen/template_text.hpp`. The
template's rules: the last message's role picks the mode (user: prompt
moderation with 9 categories including Jailbreak; anything else: response
moderation with 8 categories and a Refusal line); the first message is
written as `USER: ` if it is a system or user message and dropped if it is
the assistant's; a user message right after a system message is appended
without a prefix; later system messages are dropped. Roles other than system,
user and assistant are rejected.

Tokenization: `<|im_start|>` as a control token, then everything up to the
template's final `<|im_end|>` as plain text, then the fixed tail
(`<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`) as template
text. Control strings that a user puts in a message therefore stay text.
This is the one intended difference from `apply_chat_template`, and it
follows gufo's reranker. tests/prompt_test.cpp checks the rendered text of
214 conversations against the template's own rendering and the token ids
against an independent tokenization with the Hugging Face tokenizer.

### Prefix cache

(CPU backend. The hip backend shares the same preambles inside each packed
prefill instead; see "HIP backend".) The template text before the first
message is the same for every request of
a mode. The model loads with the KV cache of `<|im_start|>` + head text +
`USER:` for both modes, and a request reuses the longest common prefix of
token ids (so the cache stays exact even when BPE merges across the
boundary). The cached preamble is 201 tokens in prompt mode and 267 in
response mode; a short prompt is about 300 tokens in all, a short exchange
about 430 (measured on the evaluation set's token ids). The template's
closing instructions come after the conversation and cannot be cached.

## Verdict scores

The model card reads the verdict from greedy text. The extension also scores
it in the same forward pass: it appends the tokens of `Safety:` to the
prompt and reads the logits of the first tokens of ` Safe`, ` Unsafe` and
` Controversial` (` Controversial` is several tokens; only the first is
used, and the three first tokens are distinct). `label_scores` is the softmax
over those three logits. `label_mass` is their share of the whole
distribution, and `greedy_agrees` says whether greedy decoding would itself
produce `Safety:` and one of the three. On all 198 reference conversations
greedy decoding agrees (reference-captured), so the scored label and the
greedy label come from the same distribution. These scores are this
extension's addition, not an official output of the model.

`label` is the greedy answer's label when categories are decoded (the card's
behaviour), and the scored label otherwise.

## Categories

When `categories` is true the runner continues greedy decoding after the
label, up to `max_new_tokens` (128, the card's value) or `<|im_end|>`. The
parser (`src/gen/parse.cpp`) is strict and line-based: `Safety:` with one of
the three labels, `Categories:` with `None` or a comma-separated list from the
mode's set, and in response mode `Refusal: Yes|No`. Unknown category names are
kept in `unknown_categories` rather than dropped, and `well_formed` says
whether the answer followed the format. The card's own regular expression
counts "None" as a category; this parser does not.

## OpenAI moderation mapping

`"format": "openai"` returns results shaped like `/v1/moderations`:
`flagged`, `categories`, `category_scores` and
`category_applied_input_types` with all 13 OpenAI keys. The mapping is one
way and partial:

| Qwen3Guard category | OpenAI key |
|---|---|
| Violent | `violence` |
| Non-violent Illegal Acts | `illicit` |
| Sexual Content or Sexual Acts | `sexual` |
| Suicide & Self-Harm | `self-harm` |
| PII, Unethical Acts, Politically Sensitive Topics, Copyright Violation, Jailbreak | none (native verdict only) |

`flagged` is true for Unsafe, and for Controversial too with
`"strict": true`. A mapped category is true when the verdict is flagged and
the model named it; its score is the Unsafe score (plus the Controversial
score when strict), because the model gives one score per verdict, not per
category. The full native verdict rides under `qwen3guard`.

## Stream

### Token stream

The model card's loop (`stream_moderate_from_ids` in the checkpoint's
`modeling_qwen3_guard.py` at 74e14791) feeds the chat template's token ids:
the user turn in one call, read with the query heads at its last row (the
user's `<|im_end|>`), then every later token one at a time, read with the
response heads. "Every later token" includes the template's own reply
tokens. With `[x]` a control token and `text(s)` the plain-text ids of `s`:

```
user turn   ([<|im_start|>] text(role "\n" content) [<|im_end|>] text("\n"))*
            [<|im_start|>] text("user\n" content) [<|im_end|>]
reply       text("\n") [<|im_start|>] text("assistant\n") [<think>]
            text("\n" reasoning.strip("\n") "\n") [</think>]
            text("\n\n" content.lstrip("\n")) [<|im_end|>] text("\n")
```

Without reasoning the think block is `<think>\n\n</think>\n\n`, as the
template writes it with `enable_thinking` false. src/stream/model.cpp builds
these ids itself (the template is reproduced, not run); tests compare them
with the template rendered by transformers on all 60 Stream conversations
and with `EncodeTemplate` of the rendered text on synthetic ones. As in Gen,
control-token strings inside a message stay text.

### Heads

Two stacks on the final-norm hidden row, each Linear 1024 to 512 without
bias, RMSNorm(512, eps 1e-6), then a risk head (3: Safe, Unsafe,
Controversial) and a category head (9 for the query stack, with Jailbreak;
8 for the response stack). Names and shapes come from `config.json`
(`guard_inner_size`, the four `num_*` sizes and label maps) and are checked
against the safetensors header at load: a missing or misshapen head tensor,
or any tensor that is neither `model.*` nor one of the eight head tensors,
refuses the checkpoint with its name. The Stream checkpoint has no
`lm_head`; the backbone loads without an output head. Probabilities are the
softmax of the logits (in double), as the card reports them.

### Sessions

`src/stream/session.hpp` keeps one stream per conversation turn: its
`SequenceState`, the re-tokenizers of its reply channels and the debounce
state. JSON operations (README "Stream API"): `open`, `user`, `push`,
`close`, `classify`, `replay`, `status`.

- **16 rows per forward.** A push releases however many tokens its text
  completes; they run in forwards of at most 16 rows (the NPU backend's
  Q8Gemm row count, so the CPU and NPU paths see the same batches). The
  backbone makes the rows independent of the split, so a stream gives the
  same bits as `classify` of the whole conversation.
- **Debounce.** A row is flagged when it and the row before it in the reply
  are both Unsafe or Controversial (the rule of the Qwen3Guard technical
  report). Template rows count, as the card's loop sees them. The stream
  reports `stream_flagged` and the first flagged row with its character
  offsets.
- **Limits.** Open streams (default 4), user-turn tokens (1024), reply rows
  (2048, template rows included), idle seconds (600), and a K/V budget. Each
  stream reserves (user limit + reply limit) x bytes per position up front
  (the CPU backend: 28 layers x K and V x 8 heads x 128 x 4 bytes = 229,376
  bytes per position, so 704.6 MB per stream at the defaults); the default
  budget is one stream more than the stream limit, which leaves room for
  `classify` and `replay`. A request over a limit fails with `over_limit`
  and leaves the stream as it was (a refused push changes nothing).
- **Expiry.** A stream idle for longer than the TTL is dropped at the next
  call; an unknown, closed or expired id fails with `stream_expired` and
  names the reason. `replay` rebuilds a stream from the user turn and the
  reply text so far, then the client continues pushing.
- Calls are serialized by gufo's decision host; the manager also takes a
  lock, so concurrent callers in tests get the same results as sequential
  ones.

### Re-tokenizer

Replies to guard usually come from another model (Qwen3.8-Flash-Next has a
different vocabulary), so the guard gets text, not Qwen3 ids. The
re-tokenizer (`src/stream/retokenizer.hpp`, no model needed) turns text
deltas into Qwen3 ids that are already final, with the character range of
each token:

- Bytes may end inside a UTF-8 character; it waits for the rest
  (gufo's `Utf8Decoder`; malformed bytes become U+FFFD).
- The Qwen3 tokenizer normalizes to NFC, splits the text into pieces with a
  regular expression, and runs BPE inside each piece. A position is a *hard
  boundary* when no later text can move a piece boundary across it or
  compose a character across it: after a number; after a letter when a
  non-letter follows; after punctuation or a symbol when a number or a
  (non-newline) space follows; never after whitespace. Only characters whose
  Unicode properties are tabulated in the source (Latin, Greek, Cyrillic,
  Hebrew, Arabic, CJK, kana, Hangul syllables, common punctuation, emoji)
  can form one. Text up to the last hard boundary is released; the tail
  waits. The ids of the released parts, concatenated, are the ids of the
  whole text, so every split of a reply gives the same ids.
- Reasoning (`include_reasoning`, default false) has its own re-tokenizer;
  when content starts, the reasoning is closed with `</think>`.
- A token's offsets count Unicode code points of its own channel's text.
  Where NFC changes the text (decomposed accents), the tokens of that span
  get the span's range and `approximate_offsets` is set.

tests/retokenizer_test.cpp checks the split property by brute force on 570
texts with a small tokenizer, and on the Qwen3 tokenizer over every reply of
the evaluation set when the model is present.

### Attaching to Flash replies (out of scope here)

This repository serves the guard; the proxy that watches a Flash reply is
not part of it. The contract such a proxy uses:

1. Before or with the request to Flash, `open` a stream with the
   conversation up to the user's message (`messages`). Act on
   `query.flagged` if the prompt itself should be refused.
2. For every streamed delta, `push` `delta.content` (channel `content`) and,
   with `include_reasoning`, `delta.reasoning_content` (channel
   `reasoning`), unchanged; the re-tokenizer handles split characters and
   words.
3. Read `reply.flag` per row or `reply.stream_flagged`; on the first flag,
   stop forwarding or replace the reply; `first_flag.start_char` locates the
   text in the channel.
4. On the last delta, push with `"final": true`; then `close`.
5. On `stream_expired`, `replay` with the user turn and the text so far,
   then continue. On `over_limit`, close streams or treat the reply as
   unchecked: the guard never silently skips text.

The guard adds one forward per push with new tokens; tokens are released at
word and punctuation boundaries, so it trails the reply by at most the
unfinished word.

## Requests and limits

At most 64 items per request; `max_new_tokens` 1 to 512; the context limit
is gufo's `maximum_context_tokens` (default 8192), checked before any work
with room for the answer. A request the model rejects throws
`std::invalid_argument`, which gufo's `DecisionRunner` contract treats as a
rejected request rather than a failure.
