# Design

How the qwen3_guard extension is built, and why. What has actually run is in
[STATUS.md](STATUS.md); what is planned is marked *planned*.

## Packaging

One extension, two decision providers, one shared backbone:

| Provider | Model id | Probe | State |
|---|---|---|---|
| `qwen3guard-gen` | `qwen3guard-gen-0.6b` | `architectures` has `Qwen3ForCausalLM`, `model.safetensors` exists, and the chat template in `tokenizer_config.json` contains `<BEGIN SAFETY POLICY>` and `'Safety: Controversial'` | runs on the CPU |
| `qwen3guard-stream` | `qwen3guard-stream-0.6b` | `architectures` has `Qwen3ForGuardModel` and `config.json` has the five head sizes | probes, then refuses to load with a clear error (*planned*: heads and session) |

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

- `Backend {kCpu, kHip, kNpu}`, chosen by `--guard-backend` (default `cpu`;
  `hip` and `npu` fail with "not part of this build").
- `SequenceState`: one sequence's KV cache with a fixed capacity.
  `NewState`, `Clone(state, length, capacity)`, `Truncate`.
- `Forward(state, ids, keep, hidden, cancelled)`: appends `ids` at the
  state's current position and writes the final-norm hidden rows listed in
  `keep` (indices into `ids`). Cancellation leaves the state unchanged.
- `Logits(hidden, rows, vocab_subset, out)`: the output head, full or over a
  subset of the vocabulary.

Gen uses `Forward` for the prompt and one token at a time for decoding;
Stream (*planned*) will use `Forward` with up to 16 tokens per push and keep
one `SequenceState` per session. A HIP backend (*planned*) implements the
same interface; it can adapt gufo's in-tree reranker kernels and needs a KV
cache the reranker lacks. An NPU backend (*planned*) follows the LFM3
extension's pattern (Q8Gemm for up to 16 rows, BfpGemm for longer prompts,
host ops for norms, RoPE and attention).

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

The template text before the first message is the same for every request of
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

*Planned*, in wave 2. The interfaces are fixed now: `src/stream/heads_config`
reads the five head sizes, and the backbone's `Forward` with `keep` and a
per-session `SequenceState` is what the session needs.

The Stream model runs the user turn once through the query heads (risk 3,
category 9, read at the last position), then each later token through the
response heads (risk 3, category 8). Each head stack is Linear 1024→512 (no
bias), RMSNorm 512, then two linear heads, on the final-norm hidden row.
Planned session API (JSON through the decision provider):
`{"op":"open"}`, `{"op":"user","text"}`, `{"op":"push","stream_id","text"}`
(up to 16 tokens per forward), `{"op":"close"}`, a one-shot
`{"op":"classify","messages"}`, and `replay` for a session the runner no
longer holds (`stream_expired`). Per push: per-token risk and category with
probabilities and a debounced `flag` (two consecutive Unsafe or
Controversial tokens, as in the paper). Text from another model's tokenizer
goes through a re-tokenization adapter that holds back tokens BPE could still
merge.

## Requests and limits

At most 64 items per request; `max_new_tokens` 1 to 512; the context limit
is gufo's `maximum_context_tokens` (default 8192), checked before any work
with room for the answer. A request the model rejects throws
`std::invalid_argument`, which gufo's `DecisionRunner` contract treats as a
rejected request rather than a failure.
