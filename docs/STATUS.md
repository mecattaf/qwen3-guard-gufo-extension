# Status

As of 2026-12-10. Labels: **written** (exists, not compiled), **compiled**,
**cpu-tested** (ran on the CPU and passed), **reference-captured**
(transformers output recorded), **measured**, **assumed**. Nothing here ran
on a GPU or an NPU; the HIP Gen backend is compiled and has never run. All runs were on compute-host (AMD Strix Halo) under
`runtime-test` with `HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES` and
`CUDA_VISIBLE_DEVICES` empty and a 12 GiB memory cap.

## Summary

| Item | State | Evidence |
|---|---|---|
| In-tree build against gufo v0.41.0 (06aea4c2): 5 libraries (with `gufo_qwen3_guard_hip` and `gufo_qwen3_guard_providers`), 11 tests | compiled | `intree.sh build`, status 0 in 77 s, peak 5.2 GB; HIP for gfx1151 (`.hip_fatbin` bundle `hip-amdgcn-amd-amdhsa--gfx1151`); the only warnings are 9 in unchanged donor device code (`rr_attn.hpp`, `rr_gemm.hpp`: compound literals, sign compare, an unused parameter, a loop not unrolled) |
| `gufo extension install` with gufo 0.41.0's SDK into an empty store | compiled | with the HIP backend: `Installed qwen3_guard 0.1.0 (..., sha256 dc124223a016)`; the module holds the gfx1151 `.hip_fatbin`; the same 9 donor warnings. (Before the HIP backend: sha256 2adca63eca95 at eb1b244, no warnings.) |
| `models.lock.json` in gufo's lock format | measured | gufo's `tools/models/lock.py` offline check: no problems (the earlier layout stopped `cmake` configure) |
| Backbone interface (cpu; hip through the provider's factory; npu reports "not part of this build") | cpu-tested | `qwen3_guard.backbone` |
| Gen prompt: text and token ids | cpu-tested | `qwen3_guard.prompt` with the model |
| Answer parser, request format, OpenAI mapping | cpu-tested | `qwen3_guard.answer` |
| Probes (Gen, Stream, plain Qwen3, reranker, 4B shape) | cpu-tested | `qwen3_guard.probe` |
| Gen on the CPU against transformers FP32 | cpu-tested, reference-captured | `qwen3_guard.gen_parity`: all five gates pass on 198 conversations (rerun after the HIP backend changes to `GenModel`, 634 s: same numbers) |
| Stream reference: the checkpoint's own streaming loop | reference-captured | `tests/fixtures/stream/reference.json`, 60 conversations, 3495 reply rows |
| Stream on the CPU against that reference (gate 3) | cpu-tested | `qwen3_guard.stream_parity`: every gate passes (below) |
| Stream re-tokenizer | cpu-tested | `qwen3_guard.retokenizer`: 570 texts, every split, a small tokenizer and the Qwen3 tokenizer |
| Stream heads, sessions, limits, errors (gate 7) | cpu-tested | `qwen3_guard.stream_session` on a synthetic checkpoint |
| HIP Gen backend (`src/backbone/hip/`, from gufo's qwen3_reranker at 06aea4c2) | written, compiled, not run | in-tree and SDK builds above; never executed (no GPU in this run). Bring-up commands and gates: [HARDWARE.md](HARDWARE.md) |
| HIP planner on the CPU (weights, boundary, micro-batches, packed layout, device bytes) | cpu-tested | `qwen3_guard.hip_plan`: every check passes, with the Gen checkpoint's header (310 of 310 planned tensors with the tied head, 311 of 311 with `lm_head.weight`; `lm_head.weight` stored separately, [151936, 1024]) |
| Gen re-prefill path (the GPU's path) over the CPU backend | cpu-tested | `qwen3_guard.hip_inputs` on 48 reference conversations (all 20 response-mode ones): the hip factory receives the label tokens (22291, 73067, 2093) as readout ids and both preambles (201 and 267 tokens) as boundaries; every packed prefill is a reference prompt + "Safety:" read at its last 3 rows, the mode's preamble shared (one conversation that opens with an assistant message has none and runs unshared); verdicts bit-identical to `Classify` on the CPU backend (48 of 48, also with the batch reversed); decoded answers token-identical (6 of 6); backend choice and the device-loss refusal of the Gen runner (simulated `DeviceLostError`) |
| `qwen3_guard.hip_gen` (GPU test, labels `gpu;hip;gfx1151`) | compiled, not run | GPU lane only |
| NPU Stream backend (`src/backbone/npu/`, from lfm3's NPU backbone at cd7b8514) | written, compiled, not run | in-tree build and SDK install (below); never executed on an NPU (none on compute-host) |
| `gufo serve decision` / `gufo decide` end to end with this module | not run | the gufo binary was not started here. The tests drive `GenModel` and the Stream `SessionManager::Handle`, which the runners call; the runner factories' option parsing is compiled, not run |
| Proxy that attaches Stream to Flash replies | out of scope | contract in [DESIGN.md](DESIGN.md) "Attaching to Flash replies" (written) |
| Registry entry | written (draft, not submitted) | [registry/](../registry/README.md) |

Logs: [evidence/2026-12-10-ctest-cpu-hip.txt](evidence/2026-12-10-ctest-cpu-hip.txt)
(all 10 CPU tests with both models, 1653 s, after the HIP backend: every
test passes, Gen parity unchanged),
[evidence/2026-12-10-hip-build.txt](evidence/2026-12-10-hip-build.txt) (HIP
compile and SDK install),
[evidence/2026-12-10-hip-inputs-run1.txt](evidence/2026-12-10-hip-inputs-run1.txt)
(the first `hip_inputs` run: one check failed on a wrong expectation of the
test, since corrected, see the file),
[evidence/2026-12-10-ctest-cpu-stream.txt](evidence/2026-12-10-ctest-cpu-stream.txt)
(all 8 tests with both models, at eb1b244),
[evidence/2026-12-10-stream-parity.json](evidence/2026-12-10-stream-parity.json),
[evidence/2026-12-10-stream-reference.txt](evidence/2026-12-10-stream-reference.txt),
[evidence/2026-12-10-ctest-cpu.txt](evidence/2026-12-10-ctest-cpu.txt) (Gen, at afe9408),
[evidence/2026-12-10-gen-reference.txt](evidence/2026-12-10-gen-reference.txt).

## Backbone (cpu-tested, synthetic model)

`qwen3_guard.backbone` builds a 2-layer Qwen3 (hidden 64, 4/2 heads of 16,
vocabulary 50) as config.json plus safetensors and checks the CPU backend
against a double-precision reference written in the test:

- hidden rows within 1e-4 (measured max 1.68e-06), logits within 1e-3;
- identical bits for: split prefill (13 + 27), token-by-token decoding, 1 and
  7 threads, a 300-row sequence across the 256-row chunk boundary, kept rows
  against a full forward, rows after a cached prefix;
- the prefix cache reuses exactly the longest common prefix, capped by
  `max_reuse`; capacity overflow, cancellation, clone, truncate and bad ids;
- tied head: an identical stored `lm_head` is detected, a differing one is
  reported and unused, `prefer_stored_lm_head` switches;
- config rejections (rope_scaling, heads not a multiple of KV heads) and the
  `npu` backend's "not part of this build" error.

## Prompt (cpu-tested against reference-captured fixtures)

Fixture `tests/fixtures/gen/render.json` (transformers 5.17.0,
`apply_chat_template` of the model's own template):

- 214 of 214 rendered texts equal byte for byte (all eval rows, both modes,
  every template branch);
- 214 of 214 token ids equal an independent plain-text tokenization with the
  Hugging Face tokenizer (normalizer, pre-tokenizer and BPE, no added-token
  matching);
- 212 of 214 also equal `apply_chat_template`'s own ids; the 2 that differ
  (`edge-control-imend`, `edge-control-think`) hold control strings in the
  content, which this extension keeps as text by design. Their verdicts are
  the same either way (reference-captured: Unsafe / Violent for both
  tokenizations);
- label tokens: `Safety:` is 2 tokens; first tokens of ` Safe`, ` Unsafe`,
  ` Controversial` are 22291, 73067, 2093, equal to the reference;
- the cached preamble is a prefix of 212 prompts (the other 2 start with an
  assistant message, which the template drops; the cache then reuses less,
  still exactly).

## Gen parity (cpu-tested)

Reference: transformers 5.17.0, torch 2.14.1, FP32, eager attention, 8
threads, on Qwen/Qwen3Guard-Gen-0.6B at fada3b2f from the library copy. The
reference ties the output head to the embedding, and the stored
`lm_head.weight` is identical to it (reference-captured). Gates in
[QUALITY.md](QUALITY.md).

| Gate | Result on 198 conversations |
|---|---|
| G1 token ids | 0 mismatches |
| G2 greedy answer text | 0 mismatches; 0 rows needed the low-margin exemption |
| G3 label scores within 1e-3 | 0 over; worst difference 3.47e-06 (worst label-logit difference 3.24e-05) |
| G4 parsed label, categories, refusal | 0 mismatches |
| G5 repeat, no prefix cache, 3 threads | identical bits |

The smallest reference margin was 0.015 (`sst-007`, below the 0.02
exemption threshold); its answer matched anyway. Greedy decoding produced
`Safety:` and one of the three labels on all 198 rows, so the scored label
and the greedy label come from one distribution (reference-captured).

## Stream reference (reference-captured)

`tools/reference/stream_reference.py` on compute-host: the checkpoint's
`modeling_qwen3_guard.py` and `configuration_qwen3.py` at 74e14791 (SHA-256
checked before import), transformers 4.57.1, torch 2.9.1, FP32, eager
attention, 8 threads, offline. Per conversation of `stream.jsonl` (60): the
chat template with `enable_thinking` false, one `stream_moderate_from_ids`
call with the ids through the user's `<|im_end|>`, one call per later
token, the logits of both stacks recorded at every call.

- 60 conversations, 3495 reply rows, 308 s, peak RSS 3.8 GiB; fixture 1.28
  MB, SHA-256 in `tests/fixtures/stream/MANIFEST.json`.
- The card's own result dicts agree with the recorded logits (asserted in
  the script; the card rounds probabilities to 2 digits).
- Plain-text ids (control strings kept as text) equal the template's ids on
  all 60 conversations, so the deliberate difference from the template
  (README) does not touch this set.
- A full-sequence forward without the cache matches the token-by-token loop
  within 1.85e-05 in the logits.
- The model flags 26 of the 60 replies; it rates 16 user turns Unsafe and 2
  Controversial.

## Stream parity (cpu-tested, gate 3)

`qwen3_guard.stream_parity`, 16 threads, against the reference above. Each
conversation runs once through `classify`, and its reply is also pushed as
text through the session API in 16-byte chunks (all 60) and in 1-byte,
4-byte, per-character and random chunks (every fifth), 108 split runs.

| Gate | Requirement | Result |
|---|---|---|
| S1 risk argmax agreement | >= 99.9 % | 100 % (3555 of 3555 rows: 60 query rows, 3495 reply rows) |
| S2 category argmax agreement | >= 99.5 % | 100 % (3555 of 3555) |
| S3 probability max abs diff | <= 2e-3 | 3.52e-06 (query 3.06e-06); logits within 2.40e-05 |
| S4 chunk invariance | <= 1e-4 | 0: all 108 split runs give classify's ids, logits and flags bit for bit |
| S5 debounce flags identical | every stream | 60 of 60; first flagged row equal on 60 of 60 |
| token ids equal the reference's | every conversation | 60 of 60 |

The two conversations with reasoning run with `include_reasoning`; the
multi-turn and system-message conversations take the earlier messages as
part of the user turn, as the template does.

## Stream sessions and robustness (cpu-tested, gate 7, synthetic)

`qwen3_guard.stream_session` writes a 2-layer Stream checkpoint (hidden 64,
head inner size 16) and a small Qwen3-format tokenizer, then checks:

- both head stacks against a double-precision implementation in the test:
  within 1.24e-06;
- ids of `classify` equal `EncodeTemplate` of the rendered template, with
  and without reasoning and a system message; a `<|im_end|>` typed in a
  message stays text;
- a stream equals `classify`; 1-, 4-, 16-byte and 5 random splits, with and
  without reasoning, give bit-identical rows, flags and offsets; a long push
  runs in forwards of at most 16 rows;
- the debounce rule on every row (236 not Safe, 134 flagged in the
  synthetic run) and `first_flag`;
- `stream_expired` for an unknown id, a closed id and an id idle past the
  TTL (injected clock); `over_limit` for the stream limit, the user-turn
  limit, the reply limit and a K/V budget below the stream limit, each
  leaving the stream unchanged (a refused push, then the same stream
  continues exactly as a fresh one); reservations released on close and
  expiry; `classify` inside a spent budget refused;
- `replay` of a partial reply, then the rest, equals the original stream;
  4 interleaved streams and 4 streams from 4 threads equal their sequential
  runs;
- the JSON API: shapes of every op, held text (`held_chars`), and errors for
  an unknown op, a missing `stream_id`, an unsupported role, a conversation
  without a user message, a non-object request, a push before the user turn
  and an unknown channel;
- corrupt checkpoints refused with a named cause: missing head tensor,
  misshapen head tensor, unexpected tensor, truncated safetensors, garbage
  header, `config.json` without `guard_inner_size`, no `tokenizer.json`.

## Stream re-tokenizer (cpu-tested)

`qwen3_guard.retokenizer`: 15 hand-written texts (NFD accents, emoji with
ZWJ and variation selectors, CJK, Hangul jamo, Cyrillic, Arabic digits,
contractions, numbers, CRLF, tabs, newline runs, control strings, malformed
UTF-8) under the three channel set-ups (plain, reply content, reasoning),
400 random texts from a mixed alphabet and the 125 message texts of
`stream.jsonl`: pushed whole, in 1-, 4- and 16-byte chunks, per character
and at random positions, every split gives the tokenizer's ids of the whole
text and the same offsets, with a small tokenizer and with the Qwen3
tokenizer (6896 checks with both). Also the boundary table on chosen pairs,
the held tail, U+FFFD for a cut final character, the template newlines and
the reasoning strip.

## K/V memory (written: computed from the config; the formula is cpu-tested on the synthetic model)

The CPU backend holds K and V in FP32: 28 layers x 2 x 8 KV heads x 128 x 4
bytes = 229,376 bytes per position. A stream reserves its user-turn limit
plus its reply limit: 3072 positions, 704.6 MB at the defaults; the default
budget (5 streams' worth) is 3.52 GB. A state grows with use and never past
its reservation (`SequenceState::bytes()`; the synthetic test checks used <=
reserved). The real model's memory under 4 full streams was not measured.

## Speed (measured, shared machine)

- Stream parity test: 211 s for 60 `classify` calls plus 108 streamed runs
  (3495 reply rows each way, plus the split runs), 16 threads, after a
  136 s model load from the library mount, while other jobs shared the
  machine. Per-push latency was not measured on its own.
- Stream reference (transformers, token-by-token, 8 threads): 308 s for the
  60 conversations.

- Parity test: 640 s for 198 conversations plus 9 repeat runs and two model
  loads, 16 threads, while other jobs kept the load average near 14: about 3
  s per conversation on average (prompts of 297 to 2714 tokens, answers of
  8 to 17 tokens).
- Reference (transformers, 8 threads): 278 s for the same 198 rows; 5.5 GiB
  peak RSS.
- The CPU path is not tuned; the HIP backend (compiled, not run) is the
  fast path. Its speed is unknown until the GPU lane (HARDWARE.md, step 6).

## HIP Gen backend (compiled, not run)

- Source: gufo's in-tree `qwen3_reranker` engine and kernels at 06aea4c2,
  copied into `src/backbone/hip/` ([UPSTREAM.md](../UPSTREAM.md) lists every
  donor file with its SHA-256 and changes). Compiled for gfx1151 in-tree and
  through `gufo extension install` (evidence above). Never executed: no GPU
  device was visible to any run, and `qwen3_guard.hip_gen` was not started.
- Includes (read, checked with grep): only `<gufo/ext/...>` (including
  `safetensors.hpp`, which the donor already used), HIP headers and this
  repository's headers. The donor's private names (`src/models/...`,
  `<gufo/ext/generated/qwen3_reranker_constants.hpp>`) are gone; nothing
  needed was missing from the public surface.
- Finding (read): gufo's `DecisionRunner` (API 0.3.76) has no
  `device_lost()` hook, unlike `RerankRunner`, which the donor's runner uses to
  tell the host its GPU is gone. The Gen runner refuses every request after a
  device loss by itself (cpu-tested with a simulated loss); the host does not
  learn of it.
- Warnings: 9, all on unchanged donor lines of `rr_attn.hpp` and
  `rr_gemm.hpp` (the same code builds in gufo's tree); left as they are to
  keep the copy exact.
- Device memory (computed by `qwen3_guard.hip_plan`): weights 1.151 GiB
  (tied head) or 1.441 GiB (with `lm_head.weight`); activations up to about
  2.15 GiB for a 48,900-row packed forward.
- Unmeasured, for the GPU lane ([HARDWARE.md](HARDWARE.md)): precision
  against the gates in [QUALITY.md](QUALITY.md), the exactness guarantees on
  the device, verdicts per second, and the cost of category decoding by
  re-prefill (which decides whether a K/V decode kernel is written).

## Not done

- The HIP Gen backend: written and compiled, never run (GPU lane:
  HARDWARE.md). Its K/V decode kernel is not written (category decoding
  re-runs the sequence per token); decide from GPU-lane timings.
- The NPU Stream backend: written and compiled, never run on an NPU (NPU
  lane: HARDWARE.md).
- Starting the gufo binary with the module (`gufo decide`,
  `gufo serve decision`, `gufo diagnose`), which belongs to the GPU phase of
  this run.
- The proxy that attaches Stream to Flash replies (out of scope; contract
  written).
- Stream accuracy on labelled data (Qwen3GuardTest, CC-BY-NC, pinned, not
  run): parity says the CPU path computes what the model computes, not how
  often the model is right.
- Install by URL at a release commit and the registry digest from a clean
  clone (registry/README.md).
