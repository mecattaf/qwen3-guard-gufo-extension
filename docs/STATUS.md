# Status

As of 2026-12-10. Labels: **written** (exists, not compiled), **compiled**,
**cpu-tested** (ran on the CPU and passed), **reference-captured**
(transformers output recorded), **measured**, **assumed**. Nothing here ran
on a GPU or an NPU. All runs were on compute-host (AMD Strix Halo) under
`runtime-test` with `HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES` and
`CUDA_VISIBLE_DEVICES` empty and a 12 GiB memory cap.

## Summary

| Item | State | Evidence |
|---|---|---|
| In-tree build against gufo v0.41.0 (06aea4c2): 3 libraries, 5 tests | compiled | `intree.sh build`, status 0 |
| `gufo extension install` with gufo 0.41.0's SDK into an empty store | compiled | `Installed qwen3_guard 0.1.0 (..., sha256 53a4d6dba8da)` |
| Backbone interface (cpu; hip and npu report "not part of this build") | cpu-tested | `qwen3_guard.backbone` |
| Gen prompt: text and token ids | cpu-tested | `qwen3_guard.prompt` with the model |
| Answer parser, request format, OpenAI mapping | cpu-tested | `qwen3_guard.answer` |
| Probes (Gen, Stream, plain Qwen3, reranker, 4B shape) | cpu-tested | `qwen3_guard.probe` |
| Gen on the CPU against transformers FP32 | cpu-tested, reference-captured | `qwen3_guard.gen_parity`: all five gates pass on 198 conversations |
| Stream provider | compiled | probes; loading reports that the runner is not in this release |
| HIP Gen backend, NPU Stream backend, Stream heads and session | not started (wave 2) | interfaces in `src/backbone/backbone.hpp`, `src/stream/` |
| `gufo serve decision` / `gufo decide` end to end with this module | not run | the gufo binary was not started here; the runner is exercised through the same `GenModel` the provider creates |

Logs: [evidence/2026-12-10-ctest-cpu.txt](evidence/2026-12-10-ctest-cpu.txt),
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

## Speed (measured, shared machine)

- Parity test: 640 s for 198 conversations plus 9 repeat runs and two model
  loads, 16 threads, while other jobs kept the load average near 14: about 3
  s per conversation on average (prompts of 297 to 2714 tokens, answers of
  8 to 17 tokens).
- Reference (transformers, 8 threads): 278 s for the same 198 rows; 5.5 GiB
  peak RSS.
- The CPU path is not tuned; the planned HIP backend is the fast path.

## Not done

- The Stream model: heads, per-session state, the session API and its
  reference (wave 2, NPU backend).
- The HIP Gen backend (wave 2, GPU).
- Starting the gufo binary with the module (`gufo decide`,
  `gufo serve decision`, `gufo diagnose`), which belongs to the GPU phase of
  this run.
