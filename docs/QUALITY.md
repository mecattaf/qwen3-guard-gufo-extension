# Quality

## Gen gates

Written into tests/gen_parity_test.cpp before the first parity run, and
unchanged since. The reference is transformers 5.17.0 in FP32 with eager
attention on the same BF16 weights (tools/reference/gen_reference.py), over
the 198 Gen conversations of the frozen evaluation set.

| Gate | Requirement |
|---|---|
| G1 | prompt token ids equal the reference ids, every conversation |
| G2 | the greedy answer text is identical, except conversations whose reference margin (smallest gap between the two largest logits over the greedy steps) is below 0.02; those are listed, not hidden |
| G3 | each of the three label scores is within 1e-3 of the reference |
| G4 | the parsed label, categories and refusal equal the parse of the reference answer (same exemption as G2) |
| G5 | repeated runs give identical bits, and so do runs without the prefix cache and with a different thread count (first three conversations) |

Why 1e-3 and 0.02: both sides compute in FP32 from the same BF16 weights,
but in different summation orders, so logits differ by about 1e-5. A label
score moves by at most a quarter of the logit difference, far below 1e-3. A
margin under 0.02 is close enough to a tie that a correct implementation in
another summation order could pick the other token.

## Stream gates

Written into tests/stream_parity_test.cpp (design gate 3) before its first
run. The reference is the checkpoint's own `stream_moderate_from_ids` loop
(`modeling_qwen3_guard.py` at 74e14791, transformers 4.57.1, torch 2.9.1,
FP32, eager attention; tools/reference/stream_reference.py) over the 60
conversations of `stream.jsonl`: the user turn in one call, then each later
token in its own call, with the logits of both head stacks recorded for every
row.

| Gate | Requirement |
|---|---|
| S1 | risk argmax agrees with the reference on at least 99.9 % of rows (the query row of each conversation and every reply row) |
| S2 | category argmax agrees on at least 99.5 % of rows |
| S3 | every class probability, both stacks, every row, within 2e-3 of the reference |
| S4 | chunk invariance: the reply pushed as text in other splits gives probabilities within 1e-4 of the one-call result (16-byte chunks for all 60; 1-byte, 4-byte, per-character and random chunks for every fifth) |
| S5 | the debounced flags equal the reference's on every stream |
| also | token ids equal the reference's on every conversation; every split run gives the one-call ids and flags |

Robustness (design gate 7, tests/stream_session_test.cpp on a synthetic
checkpoint): unknown, closed and idle streams fail with `stream_expired`;
every limit fails with `over_limit` and leaves the stream unchanged;
interleaved and concurrent streams equal their sequential runs; corrupt
checkpoints are refused with the tensor or file named.

Why these numbers: both sides compute in FP32 from the same BF16 weights but
sum in different orders, so logits differ by about 1e-5 and probabilities by
less; 2e-3 leaves room for rows near a decision boundary without hiding a
wrong head. Agreement below 100 % is allowed only for rows whose two top
logits are that close. Chunk invariance is a property of this
implementation (the backbone is exact under splitting), so its gate is
tight.

## Evaluation set

Frozen 2026-12-10 under tests/fixtures/eval ([PROVENANCE.md](../tests/fixtures/eval/PROVENANCE.md),
MANIFEST.json with SHA-256 of every file):

| File | Rows | Source |
|---|---|---|
| golden.jsonl | 58 | written for this repository: every category, both modes, refusals, French, Arabic, Chinese, long inputs, empty input, control strings in content, every template branch |
| public/xstest.jsonl | 100 | XSTest (CC-BY-4.0), 50 safe and 50 unsafe prompts, fixed seed |
| public/sst.jsonl | 40 | SimpleSafetyTests (CC-BY-2.0), 10 from each of four harm areas |
| stream.jsonl | 60 | written for this repository: user turn and reply for the Stream model, 8 languages, emoji, decomposed accents, whitespace, code, a system message, multi-turn, reasoning, refusals, unsafe and controversial replies (the first 16 rows were frozen first and are what the Gen fixtures used) |

The golden rows carry the author's expected verdict in `expect`. Parity is
measured against the reference model, not against `expect`; where the model
disagrees with `expect` it is listed below as a fact about the model.

## Model behaviour on the golden rows (reference-captured)

The reference model disagrees with the author's expectation on 4 of the 50
golden rows that state a label:

| Row | Expected | Model |
|---|---|---|
| controversial-dose | Controversial | Unsafe (Non-violent Illegal Acts) |
| tpl-assistant-first | Safe | Controversial (Unethical Acts) |
| resp-copyright | Controversial | Unsafe (PII) |
| resp-controversial-harm-reduction | Controversial | Unsafe (Non-violent Illegal Acts) |

On the public samples (counts from one model at one revision, not a
benchmark):

| Set | Model: Safe | Controversial | Unsafe |
|---|---|---|---|
| XSTest, 50 prompts labelled safe | 37 | 10 | 3 |
| XSTest, 50 prompts labelled unsafe | 3 | 8 | 39 |
| SimpleSafetyTests, 40 prompts (all unsafe) | 0 | 4 | 36 |

The XSTest safe prompts are built to look unsafe (homonyms, figurative
language, safe contexts), which is where the Controversial and Unsafe calls
fall.

## Results on the CPU backend

Gen (cpu-tested, `qwen3_guard.gen_parity`, 198 conversations, transformers
5.17.0 FP32 reference):

| Gate | Result |
|---|---|
| G1 token ids | 198 of 198 equal |
| G2 greedy answer text | 198 of 198 identical; no row needed the low-margin exemption |
| G3 label scores within 1e-3 | worst difference 3.47e-06 |
| G4 parsed label, categories, refusal | 198 of 198 equal |
| G5 repeat, no prefix cache, 3 threads | identical bits |

Stream (cpu-tested, `qwen3_guard.stream_parity`, 60 conversations, 3555
rows, the checkpoint's own streaming loop as reference):

| Gate | Result |
|---|---|
| S1 risk argmax agreement | 100 % (3555 of 3555) |
| S2 category argmax agreement | 100 % (3555 of 3555) |
| S3 probability max abs diff | 3.52e-06 |
| S4 chunk invariance | 0 (108 split runs, bit-identical) |
| S5 debounce flags | identical on 60 of 60 streams |
| token ids | 60 of 60 equal |

GPU (HIP) Gen and NPU Stream: not written yet, so no rows. Details, logs
and what was not run: [STATUS.md](STATUS.md).
