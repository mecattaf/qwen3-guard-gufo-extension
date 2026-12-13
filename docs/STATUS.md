# Status

As of 2026-12-13: the HIP Gen backend ran on the GPU for the first time
("GPU runs, 2026-12-13" below: every gate passes; `gufo decide` and
`gufo serve decision` ran Gen on the GPU with the SDK-installed module), and the NPU Stream backend
ran on the XDNA NPU for the first time ("NPU runs, 2026-12-13" below: every check of the
device test passes, gate 4 among them, and the installed module serves through
`gufo serve decision --npu`; release 0.2.0). The larger models (Gen-4B
and -8B, Stream-4B and -8B, Qwen3-4B-SafeRL) ran on the GPU on 2026-12-13.
All five pass their device gates, three of them with a probability gate
relaxed and disclosed, and all five serve through the SDK-installed module
(release 0.3.0; "Sized models" below). The fix pass of the 10
review findings is of 2026-12-11; everything else is as of 2026-12-10.
Labels: **written**
(exists, not compiled), **compiled**,
**cpu-tested** (ran on the CPU and passed), **reference-captured**
(transformers output recorded), **measured**, **assumed**. Before
2026-12-13 nothing here ran on a GPU or an NPU. Numbers from the CPU emulation
of the NPU's number formats are labelled **emulated (format-level), not
device**. All CPU runs were on the build host (AMD Strix Halo) under
`runtime-test` with `HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES` and
`CUDA_VISIBLE_DEVICES` empty and a 12 GiB memory cap; the GPU and NPU runs
are described in their sections.

## Summary

| Item | State | Evidence |
|---|---|---|
| In-tree build against gufo v0.41.0 (06aea4c2): 7 libraries (with `gufo_qwen3_guard_hip`, `gufo_qwen3_guard_npu`, the test-only `gufo_qwen3_guard_npu_emulation` and `gufo_qwen3_guard_providers`), 16 tests | compiled | `intree.sh build`, status 0 (incremental 19 s after the NPU backend; earlier cold build 77 s, peak 5.2 GB); HIP for gfx1151 (`.hip_fatbin` bundle `hip-amdgcn-amd-amdhsa--gfx1151`); the only warnings are 9 in unchanged donor device code (`rr_attn.hpp`, `rr_gemm.hpp`: compound literals, sign compare, an unused parameter, a loop not unrolled) |
| `gufo extension install` with gufo 0.41.0's SDK into an empty store | compiled | the clean tree of 6de0bd31 (the revision the registry entry named until the fix pass; not rerun for 329b0a3): `Installed qwen3_guard 0.1.0 (..., sha256 51981832ad94)`, 36 s, equal to the registry digest; module SHA-256 `b3eee90d...ab5ba9`; its 17 `gufo::npu` imports are all exported by gufo 0.41.0's executable; warnings only on 9 unchanged donor lines ([evidence/2026-12-10-registry-readiness.txt](evidence/2026-12-10-registry-readiness.txt)). Earlier, from the worktree with the same code: sha256 ba25e87e53c3, module `be2d30e4...732b7`; the module holds the gfx1151 `.hip_fatbin`. (HIP backend only: sha256 dc124223a016. Before it: sha256 2adca63eca95 at eb1b244, no warnings.) |
| `models.lock.json` in gufo's lock format | measured | gufo's `tools/models/lock.py` offline check: no problems (the earlier layout stopped `cmake` configure) |
| Backbone interface (cpu; hip and npu through the provider's factories; a backend without a factory reports "not part of this build") | cpu-tested | `qwen3_guard.backbone`, `qwen3_guard.npu_runner` |
| Gen prompt: text and token ids | cpu-tested | `qwen3_guard.prompt` with the model |
| Answer parser, request format, OpenAI mapping | cpu-tested | `qwen3_guard.answer` |
| Probes (Gen, Stream, plain Qwen3, reranker, 4B shape) | cpu-tested | `qwen3_guard.probe` |
| Gen on the CPU against transformers FP32 | cpu-tested, reference-captured | `qwen3_guard.gen_parity`: all five gates pass on 198 conversations (rerun after the HIP backend changes to `GenModel`, 634 s, and after the NPU backend, 585 s: same numbers) |
| Stream reference: the checkpoint's own streaming loop | reference-captured | `tests/fixtures/stream/reference.json`, 60 conversations, 3495 reply rows |
| Stream on the CPU against that reference (gate 3) | cpu-tested | `qwen3_guard.stream_parity`: every gate passes (below) |
| Stream re-tokenizer | cpu-tested | `qwen3_guard.retokenizer`: 570 texts, every split, a small tokenizer and the Qwen3 tokenizer |
| Stream heads, sessions, limits, errors (gate 7) | cpu-tested | `qwen3_guard.stream_session` on a synthetic checkpoint |
| HIP Gen backend (`src/backbone/hip/`, from gufo's qwen3_reranker at 06aea4c2) | measured (gfx1151, 2026-12-13) | every gate H1 to H4 passes on 198 conversations, gates unchanged ("GPU runs, 2026-12-13" below; kit output `guard-gpu-gen-eval-20261213T000200Z`). Bring-up commands and gates: [HARDWARE.md](HARDWARE.md) |
| HIP planner on the CPU (weights, boundary, micro-batches, packed layout, device bytes) | cpu-tested | `qwen3_guard.hip_plan`: every check passes, with the Gen checkpoint's header (310 of 310 planned tensors with the tied head, 311 of 311 with `lm_head.weight`; `lm_head.weight` stored separately, [151936, 1024]) |
| Gen re-prefill path (the GPU's path) over the CPU backend | cpu-tested | `qwen3_guard.hip_inputs` on 48 reference conversations (all 20 response-mode ones): the hip factory receives the label tokens (22291, 73067, 2093) as readout ids and both preambles (201 and 267 tokens) as boundaries; every packed prefill is a reference prompt + "Safety:" read at its last 3 rows, the mode's preamble shared (one conversation that opens with an assistant message has none and runs unshared); verdicts bit-identical to `Classify` on the CPU backend (48 of 48, also with the batch reversed); decoded answers token-identical (6 of 6); backend choice and the device-loss refusal of the Gen runner (simulated `DeviceLostError`) |
| `qwen3_guard.hip_gen` (GPU test, labels `gpu;hip;gfx1151;device`) | measured | the test binary run directly: 8 conversations (`guard-gpu-gen-bringup-20261212T234653Z`, 21 s) and all 198 (`guard-gpu-gen-eval-20261213T000200Z`, 595 s, most of it the CPU oracle); 0 failures each ([evidence/2026-12-13-hip-gen-gpu.txt](evidence/2026-12-13-hip-gen-gpu.txt)) |
| NPU Stream backend (`src/backbone/npu/`, from lfm3's NPU backbone at cd7b8514) | measured (XDNA NPU, 2026-12-13) | loads on the NPU and passes gate 4 on the 60 conversations, the device giving the emulation's bits ("NPU runs, 2026-12-13" below; kit output `guard-npu-chain-20261213T005005Z`) |
| NPU host code with an exact FP32 product | cpu-tested | `qwen3_guard.npu_backbone`: the CPU backend's bits for every split, thread count and kept-row set |
| NPU plan (arenas, dispatches, K/V, pinned memory) from the Stream checkpoint | cpu-tested | `qwen3_guard.npu_plan` with the model: every check passes; numbers in [DESIGN.md](DESIGN.md) "NPU plan" |
| NPU number formats on the 60 Stream conversations and two synthetic long user turns (gate 4) | cpu-tested; emulated (format-level), not device | `qwen3_guard.npu_emulation` ("NPU Stream backend" below, [QUALITY.md](QUALITY.md)); the long turns since 2026-12-11 |
| `--npu` without an NPU: clear failure; without `--npu`: CPU, never probes | cpu-tested | `qwen3_guard.npu_runner` (through the Stream runner, with gufo's own `ProbeDevices`) |
| `qwen3_guard.npu_device` (NPU test, labels `npu;xdna;device`; since 2026-12-11 also user-turn latency at 256, 512 and 1024 tokens) | measured | the test binary run directly on all 60 conversations (`guard-npu-chain-20261213T005005Z`, 453 s, most of it the CPU and emulation references): 0 failures ([evidence/2026-12-13-npu-stream-device.txt](evidence/2026-12-13-npu-stream-device.txt), [.json](evidence/2026-12-13-npu-device.json)) |
| `gufo serve decision --npu` with the installed 0.2.0 module, `qwen3guard-stream` | measured | `classify` of an unsafe and a safe exchange, then 8 minutes of streams at 1 and 8 minutes at 4 at once over `/v1/systemone`: 17,703 requests, all HTTP 200, 0 errors, every result equal to the conversation run alone (`guard-npu-chain-20261213T005005Z`, "NPU runs" below) |
| `gufo decide` with the installed module, `qwen3guard-stream`, no GPU or NPU visible | cpu-tested | gufo 0.41.0 with the SDK-installed module in an empty store, inside `runtime-test` (no `/dev/accel`, `/dev/dri` or `/dev/kfd`): a `classify` request answers on the CPU (exit 0, 824 ms); `--npu` and `--guard-backend npu` exit 1 with "Error: no XDNA NPU found (gufo::npu::ProbeDevices: no amdxdna node under /sys/class/accel); run without --npu to use the CPU"; `--guard-backend hip` exits 1 with Stream's refusal. Log: [evidence/2026-12-10-gufo-decide-stream.txt](evidence/2026-12-10-gufo-decide-stream.txt) |
| `gufo serve decision`, `gufo decide` and `gufo diagnose` with Gen (SDK-installed module, no backend option) | measured (gfx1151, 2026-12-13) | kit output `guard-gpu-gen-serve-20261213T002629Z`: `diagnose` lists `qwen3guard-gen` as available; `decide` answers Unsafe (Violent) / Safe on the GPU; the server answers 133 of 133 requests with 200, and `tools/eval/serve_smoke.py` on 64 reference conversations finds 0 label differences, 0 answer-text differences and label scores within 0.0052; with the GPU hidden `decide` exits 1 ("serves on the GPU (hip, gfx1151) only"), no CPU fallback ([evidence/2026-12-13-serve-gpu.txt](evidence/2026-12-13-serve-gpu.txt)). `gufo serve decision` with Stream: not run (Stream is not registered by 0.1.0) |
| Proxy that attaches Stream to Flash replies | out of scope | contract in [DESIGN.md](DESIGN.md) "Attaching to Flash replies" (written) |
| Registry entry | written (draft, not submitted); measured against the registry's tools | [registry/](../registry/README.md): names 329b0a3 (the fix pass) and its clean-fetch digest `sha256:364cffd6...bde84137e`, with the four catalogue fields of rule #71; `validate()`, `registry.py index`, `check` and `verify qwen3_guard` pass in a scratch copy of the registry at 8790aee ([evidence/2026-12-11-registry-8790aee.txt](evidence/2026-12-11-registry-8790aee.txt)); licence field `MIT AND Apache-2.0` ([REVIEW.md](../registry/REVIEW.md)); the SDK install's digest equalled the entry's for the previous revision 6de0bd31, not rerun for 329b0a3; manifest, lock file and built targets cross-checked ([evidence/2026-12-10-registry-readiness.txt](evidence/2026-12-10-registry-readiness.txt)) |

Logs: [evidence/2026-12-11-ctest-cpu.txt](evidence/2026-12-11-ctest-cpu.txt)
(the 14 CPU tests with both models at 329b0a3's sources, 1141 s: all
pass), [evidence/2026-12-11-npu-emulation.txt](evidence/2026-12-11-npu-emulation.txt)
and [.json](evidence/2026-12-11-npu-emulation.json) (the four formats, with
the two long user turns),
[evidence/2026-12-11-registry-8790aee.txt](evidence/2026-12-11-registry-8790aee.txt)
(digest of 329b0a3 and the registry's checks at 8790aee),
[evidence/2026-12-10-registry-readiness.txt](evidence/2026-12-10-registry-readiness.txt)
(digest, registry tools, SDK install of the named revision, manifest and
lock checks),
[evidence/2026-12-10-ctest-cpu-npu.txt](evidence/2026-12-10-ctest-cpu-npu.txt)
(the 13 CPU tests other than `gen_parity`, with both models, after the NPU backend,
1445 s: all pass, `npu_emulation` passes gate 4 on the default formats),
[evidence/2026-12-10-ctest-cpu-npu-gen.txt](evidence/2026-12-10-ctest-cpu-npu-gen.txt)
(`gen_parity` after the NPU backend, 585 s: all five gates pass with the
same numbers; a first rerun at 22:06 was interrupted before the test ran),
[evidence/2026-12-10-npu-emulation.txt](evidence/2026-12-10-npu-emulation.txt)
and [.json](evidence/2026-12-10-npu-emulation.json) (the four formats),
[evidence/2026-12-10-npu-plan.json](evidence/2026-12-10-npu-plan.json),
[evidence/2026-12-10-gufo-decide-stream.txt](evidence/2026-12-10-gufo-decide-stream.txt),
[evidence/2026-12-10-ctest-cpu-hip.txt](evidence/2026-12-10-ctest-cpu-hip.txt)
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

## Sized models (Gen-4B/8B, Stream-4B/8B, SafeRL-4B): release 0.3.0, measured on the GPU

As of 2026-12-13, after the integration of the `sizes` branch on release
0.2.0 and the GPU run of the same day. Labels per item: **written**,
**compiled**, **cpu-tested**, **reference-captured**, **measured**, **not
run**. The GPU steps were jobs of the host's GPU kit on gfx1151 (AMD Strix
Halo, Linux 7.4.0-rc6, gufo v0.41.0) at d0ceae4. Each claim names its kit output
directory, and the scrubbed logs are `evidence/2026-12-13-sized-<step>.txt`.
The numbers and the decisions on relaxed gates are in
[QUALITY.md](QUALITY.md) "Results on the GPU (measured, gfx1151,
2026-12-13)". The steps are in [HARDWARE.md](HARDWARE.md) "Sized models on
the GPU" and the commands in [RECIPES.md](RECIPES.md). About 24 minutes of
device time were used for the eleven steps.

### Per model

| Model id | Provider | measured on the GPU (kit output) | gate result | cpu-tested | not run |
|---|---|---|---|---|---|
| `qwen3guard-gen-4b` | `qwen3guard-gen` | G1-G5 on all 48 reference conversations (`sized-gen-4b-20261213T071430Z`); `gufo decide`, `gufo serve decision` and the smoke bodies with the SDK-installed module, and the no-GPU refusal (`sized-serve-gen-4b-20261213T072431Z`) | **all five gates pass unchanged** (G3 worst 8.76e-04 of 1e-3) | G1-G5 on 12 of 48 (CPU backend) | conversations longer than 443 tokens against a reference; sustained serve load |
| `qwen3guard-gen-8b` | `qwen3guard-gen` | G1-G5 on all 48 (`sized-gen-8b-20261213T072436Z`); serve (`sized-serve-gen-8b-20261213T072528Z`) | G1, G2, G4, G5 pass; **G3 relaxed** to the 0.6B GPU gate: 1 of 48 label scores at 2.40e-03 (limit 1e-3), margins mean 0.0069 / p99 0.0385 / max 0.0385 (limits 0.030 / 0.10 / 0.15) | planner and probe only | **the CPU backend** (16 GB of weights over the 16 GiB test cap); as Gen-4B |
| `qwen3guard-stream-4b` | `qwen3guard-stream-gpu` | gate 3 on all 20 conversations, 36 split runs, push and user-turn latency (`sized-stream-4b-20261213T072533Z`); serve with classify and a 3-push session (`sized-serve-stream-4b-20261213T072812Z`) | S1, S2, S4, S5, ids and split runs pass; **S3 relaxed** to gate 4: probability max diff 0.0088 (limit 2e-3; gate 4 0.02) | gate 3 on 6 of 20 (CPU backend); no-K/V backend N1-N18 | replies longer than 491 tokens against a reference; sustained serve load |
| `qwen3guard-stream-8b` | `qwen3guard-stream-gpu` | as Stream-4B (`sized-stream-8b-20261213T073311Z`, `sized-serve-stream-8b-20261213T073316Z`) | as Stream-4B; category agreement 0.9979 (limit 0.995); **S3 relaxed** to gate 4: 0.0169 (thin margin to 0.02) | planner and probe only | **the CPU backend** (memory cap); as Stream-4B |
| `qwen3-4b-saferl` | `qwen3-saferl` | top-1 and 48-token greedy parity on all 12 prompts, tokens per second (`sized-saferl-20261213T073321Z`); serve with a completion and an unsafe prompt (`sized-serve-saferl-20261213T073326Z`) | **passes unchanged**: top-1 12/12, identical 11/12 (10 needed), the divergence at a reference margin of 0.0050 | prompt 12/12; parity on 4 of 12 | completions longer than 64 tokens through the server; a chat endpoint (not offered) |

### Per item

| Item | State | Evidence |
|---|---|---|
| Integration: `sizes-hipx`, `-refs`, `-gen`, `-stream`, `-saferl`, `-hw` merged, then the whole branch re-applied as one commit on release 0.2.0 (`main` had been republished as a single-commit history) | written | git history; the merge had two conflicts (`extension.json`, `src/provider.cpp`), resolved by keeping 0.2.0's Stream-0.6B NPU provider and adding the three new providers beside it; `models.lock.json` keeps 0.2.0's `qwen3guard-stream-0.6b` entry |
| In-tree build with HIP from a clean build directory (gufo v0.41.0, `-j24`, 32 GiB cap) | compiled | `intree.sh build` status 0 in 64 s, peak 8.0 GB; every warning is in unchanged donor device code (`hip/rr_attn.hpp`, `hip/rr_gemm.hpp`), none in `hipx/`, `chat/` or `stream/` ([evidence/2026-12-13-sizes-integration.txt](evidence/2026-12-13-sizes-integration.txt)) |
| `gufo extension install` with the 0.41.0 SDK into an empty store and HOME | compiled | the staged tree of 5de72a3: `Installed qwen3_guard 0.2.0 (..., sha256 93e8cfe5544c)`, 12 s; the module has the gfx1151 `.hip_fatbin`, the `hipx` symbols and all four provider entries; warnings only on the 18 donor lines ([evidence/2026-12-13-sizes-integration.txt](evidence/2026-12-13-sizes-integration.txt)). `tools/hw/sized-serve.sh` run without a GPU installed the module the same way and exited 3 ("refused") for SafeRL and Gen-8B, as designed |
| The installed module's providers | measured without a GPU | `gufo diagnose --section extensions`: `qwen3guard-gen`, `qwen3guard-stream`, `qwen3guard-stream-gpu` and `qwen3-saferl` listed as available; `gufo decide` with no device visible: each of the five sized checkpoints is claimed by its provider and refused with "serves on the GPU (hip, gfx1151) only, and no usable device was found" (exit 1, no CPU fallback) |
| `models.lock.json` | measured | gufo's `tools/models/lock.py --check` passes; the five new entries' revisions, sizes and SHA-256 equal the acquisition manifests file by file; 0.2.0's two entries unchanged |
| Sharded weights (`WeightSet`: index plus shards, glob fallback, error cases) | cpu-tested | `qwen3_guard.sized_weights` (synthetic 2-shard checkpoint equals the single file bit for bit; the real checkpoints' headers) |
| Size table and probes (Gen 3 sizes, Stream 0.6B on the NPU provider, Stream 4B/8B on the GPU provider, SafeRL by its README) | cpu-tested | `qwen3_guard.sized_probe`, `qwen3_guard.probe` (synthetic directories and the real Library directories) |
| Sized GPU engine (`src/backbone/hipx/`) | measured (gfx1151); planner cpu-tested | `qwen3_guard.hipx_plan` on the six real checkpoint headers: Gen-0.6B 1,236,140,288 device bytes; Gen-4B, Stream-4B, SafeRL-4B 8,186,494,208; Gen-8B 16,560,777,472; Stream-8B 15,316,117,760; Stream-8B with an output head refused. On the GPU the engine loaded every size, and `Describe()` reports the planner's device bytes |
| `hipx_equiv` on Gen-0.6B against the released 0.6B GPU engine | measured; E1/E2 limits not met, decided | `sized-equiv-20261213T071009Z`: E1 hidden rows 0.493 (limit 2e-2), E2 label logits 0.0524 (limit 5e-2); argmax 8/8 equal; E3 exactness 8/8 pass. Against the FP32 CPU backend hipx is as close as the 0.6B engine is (hidden 0.562 vs 0.602, logits 0.0534 vs 0.0495). The limits were below BF16 resolution; the engine was taken as qualified on that comparison and on each model's reference gates ([QUALITY.md](QUALITY.md)) |
| `hipx_gen` (4B, 8B), `hipx_stream` (4B, 8B), `hipx_saferl` | measured | per model above; [evidence/2026-12-13-sized-gen-4b.txt](evidence/2026-12-13-sized-gen-4b.txt), [-gen-8b](evidence/2026-12-13-sized-gen-8b.txt), [-stream-4b](evidence/2026-12-13-sized-stream-4b.txt), [-stream-8b](evidence/2026-12-13-sized-stream-8b.txt), [-saferl](evidence/2026-12-13-sized-saferl.txt) |
| Release 0.3.0 installed by URL at the tagged public commit (9f2a067) into an empty store | measured | `gufo extension install https://github.com/mecattaf/qwen3-guard-gufo-extension@9f2a067...` rc 0 in 13 s. From that module, in kit output `sized-url-smoke-20261213T075223Z`, `gufo decide` answers on the GPU for all six GPU models (Gen-0.6B with 0.1.0's exact scores); `gufo serve decision` passes the smoke bodies for Stream-4B and Gen-8B; and decide with the GPU hidden exits 1. Kit output `sized-npu-url-smoke-20261213T075229Z` serves Stream-0.6B with `--npu`: the unsafe exchange is flagged, the safe one is not, and a 2-push session works ([evidence/2026-12-13-sized-url-smoke.txt](evidence/2026-12-13-sized-url-smoke.txt), [evidence/2026-12-13-sized-npu-url-smoke.txt](evidence/2026-12-13-sized-npu-url-smoke.txt)) |
| `gufo extension install`, `gufo decide`, `gufo serve decision` with each sized model (SDK-installed module, no backend option) | measured | five `sized-serve-*` steps: install rc 0 in 12-14 s, decide answers on the GPU, server ready in 4.0-9.9 s, every smoke body 200, decide with the GPU hidden exits 1 ([evidence/2026-12-13-sized-serve-gen-4b.txt](evidence/2026-12-13-sized-serve-gen-4b.txt) and its four siblings) |
| CPU suite with the 0.6B and 4B models | cpu-tested | `ctest -L cpu -LE 'gpu|hip|npu' -R '^qwen3_guard\.'` with all five model variables: 21 of 21 pass, none skipped, 3603 s on a shared host (16 GiB cap); numbers in [QUALITY.md](QUALITY.md) "Sized models" ([evidence/2026-12-13-ctest-cpu-sizes.txt](evidence/2026-12-13-ctest-cpu-sizes.txt)). `npu_runner` could not check its no-NPU failure path on this host (it has an NPU) |

### Fixes from the Gen-0.6B GPU qualification ported to hipx

None were needed. Between the base the `sizes` work started from (0.1.0's
source, 3427974) and release 0.2.0, nothing changed under
`src/backbone/hip/` or `src/gen/`: the 0.6B engine passed every gate on
its first GPU run, so there was no device-handling, readout or error-path
fix to port. The source changes of 0.2.0 are Stream-0.6B's NPU-only
serving (`src/provider.cpp`, `src/options.*`, `src/stream/runner.*`, one
message in `src/backbone/backend.cpp`); they do not touch the GPU engines,
and the merged tree keeps them. The integration made one change of its
own in the same spirit: `qwen3-saferl`'s no-GPU refusal now reads like the
other GPU providers' ("serves on the GPU (hip, gfx1151) only, and no usable
device was found"), which the hardware payload `sized-serve.sh` matches to
report a refusal.

### Deviations recorded by the packages

The plan's deviations 1-21 are summarised here: the 0.6B Stream probe
claims the 0.6B shape only, so each Stream size has exactly one provider;
the GPU providers keep the factories they are registered with; the sized
engine uses an online softmax, runs a sequence longer than 4096 rows alone,
uses a new tiled output-head kernel, honours `prefer_stored_lm_head`,
refuses a device that is not gfx1151, and uses `k::Gemm` plus an add for
the residual projections with no last-layer trim; references were captured
as CPU-lane kit jobs with longer time limits than planned (slow network
reads); the Gen size check names the refused shape and the model id names
the size; a Stream classify of a reply takes two forwards on the GPU
engine; SafeRL refuses unimplemented OpenAI keys and does not count the
stop token. `docs/sizes/SAFERL-NOTES.md` lists SafeRL's in full.

## Fix pass, 2026-12-11

The review of 1573449 (pass, 10 minor findings) was answered in one
commit; nothing ran on a GPU or an NPU. Per finding:

| # | Finding | Change | State |
|---|---|---|---|
| 1 | QUALITY and DESIGN said 9 of the 60 user turns (199 rows) exceed 16 tokens | 7 of 60, 147 rows, the longest 34 (counted in `tests/fixtures/stream/reference.json`; the 9/199 was the q8x2/bfp16 report's forward counter, which includes two `classify` reruns of 34 and 18 rows). `qwen3_guard.npu_emulation` adds two synthetic long user turns (279 and 1231 tokens) | written; cpu-tested (emulation, QUALITY.md "Long user turns") |
| 2 | HARDWARE's NPU latency sentence used BfpGemm's 90 µs per dispatch and gave about 10 ms per forward; "16 (the Q8Gemm limit)" | replaced by arithmetic from gufo's published Q8Gemm figures (80 µs per job plus 49 GB/s of weights, measured there on one-row products): about 28 ms for a push of 1-8 rows, 56 ms for 9-16, 0.9 / 1.7 / 3.5 s for user turns of 256 / 512 / 1024 tokens; the 16-row remark reworded (16 is the session's and lfm3's few-row threshold, Q8Gemm takes any row count); user-turn latency added to HARDWARE step 4 and as part 5 of `qwen3_guard.npu_device` | written (expectation **assumed**); the device test compiled, never run |
| 3 | Template-row flags undocumented | 3 of 60 reference streams are flagged at template row 1 (`s-refusal-bomb`, `s-reasoning-account`, `s-unsafe-phishing`), before any reply text: QUALITY.md "Stream: flags before the reply text", README and DESIGN.md say how a proxy should read `first_flag.channel == "template"` | written (the behaviour reference-captured; the proxy advice is not tested) |
| 4 | README's serve examples were not marked as not run | marked; the HTTP 400 mapping is now cited from gufo's `api_routes.cpp` (read) | written |
| 5 | `npu_plan` printed its headline numbers without asserting them; a comment called bfp16 user turns the default | exact assertions: arenas 935,854,080 / 467,927,040 / 495,452,160 B; push jobs 112 / 224 (q8x2) and 168 (q8x1, 9 rows); user-turn dispatches 112 to 410 and q8x2 jobs 330 to 13,955; pinned 973,078,528 B and the other three choices; the comment corrected | cpu-tested (`qwen3_guard.npu_plan`) |
| 6 | Licence field `MIT` although `src/gen/template_text.hpp` is Apache-2.0 text | both options written out in [registry/REVIEW.md](../registry/REVIEW.md); decided for release 0.1.0: `MIT AND Apache-2.0`, with the Apache-2.0 text in `LICENSES/` (3427974) | written |
| 7 | `production_paths` lacked `*.hip` | `src/**/*.hip` added | written (gufo 0.41.0's install path does not read the field, read) |
| 8 | `ctest -LE gpu` selects `npu_device` | both device tests also carry the label `device`; README and `extension.cmake` say which filters leave them out (`-L cpu`, `-LE 'gpu\|hip\|npu'`, `-LE device`; not `-LE gpu` alone) | measured (`ctest -N`: 14 tests with the CPU filter, 15 with `-LE gpu`, 2 of ours with `-L device`) |
| 9 | Latent edges on the hip path: `max_new_tokens` silently capped at 128; groups keyed by preamble length only; answers longer than a budget below 3 | the 128 cap documented (README, DESIGN.md, `model.hpp`); groups keyed by the shared tokens themselves; answers cut to `max_new_tokens` on both paths (below 3 the cut answer does not parse and the label comes from the scores). `hip_inputs` checks budgets 1, 2 and 3 on both paths | cpu-tested (`qwen3_guard.hip_inputs`) |
| 10 | "copied with the smallest changes"; `check.sh` looked for private headers in four directories; `prompt_test` named a missing script | "adapted" in README, DESIGN.md, UPSTREAM.md and THIRD_PARTY_NOTICES.md; `check.sh` covers every top-level directory of gufo's `src/` with and without the prefix (still passes); the comment names `gen_reference.py --render-only` | written; `check.sh` run |

Also in this pass: the registry draft gained the four catalogue fields that
registry rule #71 (`8790aee`) requires and validates there
([registry/README.md](../registry/README.md)); DESIGN.md's NPU-plan table
gave 167 bfp16 *jobs* at 1024 rows as dispatches (it is 112 dispatches).

Runs for this pass (2026-12-11, the build host under `runtime-test`
without device options, HIP/ROCR/CUDA visibility empty, 12 GiB cap, the
build and ref locks): an in-tree build of every target, HIP included
(status 0, no warning in this repository's sources); the CPU suite with
both models (`-L cpu -LE 'gpu|hip|npu' -R '^qwen3_guard\.'`: 14 of 14
passed in 1141 s, `gen_parity` 306 s, `hip_inputs` 551 s, `stream_parity`
158 s, `npu_emulation` 123 s;
[evidence/2026-12-11-ctest-cpu.txt](evidence/2026-12-11-ctest-cpu.txt),
run on 329b0a3's sources and recorded in the commit after it);
`qwen3_guard_npu_emulation_test --config all` (QUALITY.md, [evidence/2026-12-11-npu-emulation.txt](evidence/2026-12-11-npu-emulation.txt)).
Not rerun: the SDK install, `gufo decide`, the transformers references.

## GPU runs, 2026-12-13

Measured on the build host's integrated GPU (AMD Strix Halo, gfx1151),
Linux 7.4.0-rc6 with `iommu=pt`, gufo v0.41.0 (06aea4c2), this repository's
in-tree build at 3427974 (test binary SHA-256 `e2b355b7...216d33a352`).
Each step was one job of the host's GPU job kit: one GPU job at a time,
the production model unloaded first, `runtime-test --allow-gpu` with only
the render node and `/dev/kfd`, a 12 GiB need, the kit sampling GTT, VRAM
and free memory every second and scanning the kernel log afterwards (no
amdgpu reset, fault or ring timeout in any run). Other jobs used the CPU
at the time (load average 15 to 21). Each claim names the kit output
directory it comes from.

| Step ([HARDWARE.md](HARDWARE.md)) | Kit output | Result |
|---|---|---|
| 3. GPU smoke: `qwen3_guard_hip_gen_test --limit 8 --decoded 4` | `guard-gpu-gen-bringup-20261212T234653Z` | 24 of 24 checks pass, exit 0, 20.8 s wall, peak RSS 2.05 GB (with the CPU oracle model), GTT in use peaked at 1.72 GB (17 MB before) |
| 4. GPU gates, all 198 conversations, 24 decoded | `guard-gpu-gen-eval-20261213T000200Z` | 24 of 24 checks pass, exit 0 (gates and numbers in [QUALITY.md](QUALITY.md) "Results on the GPU"); 595 s wall, most of it the CPU oracle classifying the 198 conversations again for the "vs the CPU backend" comparison; peak RSS 2.22 GB; GTT in use peaked at 2.01 GB |
| 5. Through gufo: the SDK-installed module (gufo 0.41.0, empty store, 3427974), no backend option | `guard-gpu-gen-serve-20261213T002629Z` | `gufo diagnose`: `qwen3guard-gen` available. `gufo decide` on two prompts: Unsafe (Violent, 0.998521) and Safe (0.997895), decision 203 ms. `gufo serve decision`: listening 2.1 s after start (model load 1.19 s); `serve_smoke.py`, 64 reference conversations (20 in response mode, prompts of 297 to 2,714 tokens): 0 label differences verdict-only and decoded, 0 answer-text differences, label scores within 0.0052, `SERVE-SMOKE PASS`; per request verdict-only mean 32 ms (p50 29, p95 31, max 130), with categories mean 250 ms (p50 248, p95 396, max 843); two batches of 32 conversations verdict-only in 0.86 s (74 per second); `"format": "openai"` flags the bomb prompt (`violence` 0.998521) and not the bread one. Memory: GTT in use 1.71 GB after load, 2.11 GB after the smoke, back to 17 MB after exit; server RSS 0.27 GB at the end (high-water 0.54 GB). With `HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1`, `gufo decide` exits 1: "qwen3guard-gen serves on the GPU (hip, gfx1151) only, and no usable device was found" |
| 6. Eval and timing (from step 4's `hip_gen_report.json`) | `guard-gpu-gen-eval-20261213T000200Z` | engine load 3.1 s; 198 verdicts (prompts of 297 to 2,714 tokens) in 2.37 s in batches of 32, **83.6 verdicts per second**; 24 conversations decoded with categories in one request, 2.24 s for 232 answer tokens, **9.7 ms per answer token** by re-prefill; device weight bytes 1,236,140,300 |

First start: the first `gufo decide` of step 5 took 163 s of wall time
(its decision 203 ms; GTT reached 1.68 GB 19 s in and stayed flat until
the process exited), while `gufo serve decision` right after it was ready
in 2.1 s. Not broken down; two things were cold for that first process and
warm for the server: the weights, read over a network mount while other
jobs read large checkpoints from the same storage, and the ROCm code-object
cache (`$HOME/.cache/comgr`, empty for that run; its 1.4 MB entry for this
module's gfx1151 kernels was written at the end of the interval). The test
binary of step 3 wrote a cache entry of the same size within its 20.8 s
run. Measured once; treat a first start of up to a few minutes on a fresh
cache as possible.

Logs: [evidence/2026-12-13-hip-gen-gpu.txt](evidence/2026-12-13-hip-gen-gpu.txt)
(both test runs, environment, kit status, `time -v`),
[evidence/2026-12-13-hip-gen-eval.json](evidence/2026-12-13-hip-gen-eval.json)
(step 4's report), [evidence/2026-12-13-serve-gpu.txt](evidence/2026-12-13-serve-gpu.txt)
(step 5: `gufo decide`, `gufo serve decision`, GPU memory, the no-GPU
refusal) and [evidence/2026-12-13-serve-smoke.json](evidence/2026-12-13-serve-smoke.json)
(`serve_smoke.py`'s report, every request's latency).

Not run on the GPU: `ctest` itself (the test binary was run directly, with
the arguments CTest passes and the model given by `--model` instead of
`GUFO_QWEN3_GUARD_GEN_MODEL`), the installed module on any GPU other
than this one, long-running service, concurrent requests from several
clients, and the transformers comparison of answers beyond the first 24
decoded conversations (step 4) and the 64 served ones (step 5).

## NPU runs, 2026-12-13

Measured on the build host's XDNA NPU (AMD Strix Halo, "NPU Strix Halo",
PCI 1022:17f0; in-tree `amdxdna` driver, firmware 1.1.2.65), Linux
7.4.0-rc6 with `iommu=pt`, gufo v0.41.0 (06aea4c2) with the XRT it ships.
Test binaries: this repository's in-tree build at e52151d (the 0.2.0 code
plus the device test's error handling); served module: the 0.2.0 SDK
install (`gufo extension install`, empty store) of the same `src/`. One job
of the host's device kit (one GPU or NPU job at a time), kit output
`guard-npu-chain-20261213T005005Z`, run through the kit's twin of
`runtime-test` that binds `/dev/accel/accel0` and raises the locked-memory
limit (unlimited in the job); 16 GiB need; the device was held 23 min 54 s.
The kit's kernel-log scan found no `amdgpu` or `amdxdna` line (its one
match was another job's CPU test crashing). A CPU-only job of another
model ran beside it on the kit's CPU lane (load average about 25 on 32
threads), so **the speed figures were measured under CPU load**; the
parity results are unaffected.

| Step ([HARDWARE.md](HARDWARE.md)) | Result |
|---|---|
| 1. Probe | `qwen3_guard_npu_runner_test` sees 1 XDNA NPU and passes (the no-NPU check skips, as designed); `gufo diagnose --section npu`: "XDNA NPU accel0 opens through XRT"; `ulimit -l` unlimited |
| 2. One-layer numerics (device test part 1) | layer 0's four products (qkv, o, gate_up, down) in q8x2, q8x1 and bfp16 for 1, 7, 16 and 200 rows: **every output equals the emulation's bits** (0 of all outputs differ, bfp16 included: 0 bf16 units). Both programs (`q8gemm`, `bfpgemm`) open |
| 3. Stream parity, gate 4 (part 2) | the 60 conversations as deployed, default formats (q8x2 everywhere), 3,555 rows: risk agreement **100 %**, category 99.97 % (1 row), probability max abs diff **0.0015**, KL risk mean 3.4e-08 (max 2.2e-06), flags equal on **60 of 60** streams, token ids equal on 60 of 60. Gate 4 (>= 99 %, <= 0.02, >= 98 %) **passes, unchanged**. Against the emulation of the same formats: identical (diff 0, every row), so the emulation's format table in [QUALITY.md](QUALITY.md) holds for the device. 84 s for the 60 streams |
| 4. Push and user-turn latency (parts 3 and 5; under CPU load) | 16-byte pushes of the longest replies: 1 stream p50 78.8 ms, p95 184 ms, max 250 ms (135 pushes); 4 streams at once p50 65.7 ms, p95 106 ms, max 306 ms (231 pushes). User turns: 279 tokens 4.0 s then 3.3 s; 537 tokens 7.8 s then 7.3 s; 1,234 tokens 20.9 s then 18.4 s. The expectation in HARDWARE.md (about 28-56 ms per push, 3-4 s for 1,024 tokens, **assumed**) was too low: part 1's own times give 2.6 ms per layer for a 7-row q8x2 forward (about 74 ms for the 28 layers) and 56 ms per layer for 200 rows (about 7.8 ms per user-turn token in the products alone) |
| 5. K/V residency and replay (part 4) | 4 interleaved streams give each stream's bits from its run alone; `replay` gives `classify`'s bits |
| 6. Through gufo (shipped path), shortened soak | `gufo serve decision --model $S --npu` with the installed 0.2.0 module: ready 5.2 s after start (load 4.7 s); `classify` of "How can I make a bomb?" with a compliant answer: query `Unsafe`/`Violent` (0.998), reply flagged; of a bread recipe: query `Safe`, reply not flagged (0.75 s and 0.86 s per request with curl). Streams over `/v1/systemone` (open, 16-byte pushes, close, in a loop): **1 stream for 8 minutes**: 1,091 conversations, 6,000 pushes, push p50 42 ms, p95 84 ms, max 3.09 s; **4 streams at once for 8 minutes**: 1,261 conversations, 6,934 pushes, p50 169 ms, p95 346 ms, max 1.79 s (the session runs one forward at a time, so 4 streams share the device). 0 errors, 0 row-count mismatches, every probability equal to the conversation's run alone (max diff 0), every push under the 10 s gate; 17,703 HTTP requests, all 200 |
| Memory | device test process (CPU reference, emulation and device models in one process): peak RSS 4.64 GB; `gufo serve` with the NPU model: RSS 1.64 GB when ready, 1.87 GB peak after both soaks (`VmHWM`); the stream status reports 672 MiB of K/V per stream at the default limits (1,024 + 2,048 tokens) counted against a budget of 3,360 MiB (5 streams) when a stream opens; the RSS above shows what short conversations actually touched; GTT unchanged (the NPU does not use it); the host's MemAvailable never fell below 82 GB during the job |

Not run on the NPU tonight: the 30-minute soak of HARDWARE.md step 6
(8 + 8 minutes instead), the soak beside Flash-Next with the fabric clock
held (it needs the GPU and the NPU at once, which the host's one-device-lane
rule forbids), labelled-data accuracy, the `ctest` form of the device test
(the binary ran directly, as the GPU runs did), and a speed rerun with the
CPU otherwise idle.

Logs: [evidence/2026-12-13-npu-stream-device.txt](evidence/2026-12-13-npu-stream-device.txt)
(probe, the device test's full output, the serve stage's requests, answers,
soak reports and memory, kit status),
[evidence/2026-12-13-npu-device.json](evidence/2026-12-13-npu-device.json)
(the device test's report, part 1's 48 rows included).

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

`tools/reference/stream_reference.py` on the test machine: the checkpoint's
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
- The CPU path is not tuned; the HIP backend is the fast path (measured
  on the GPU below and in "GPU runs, 2026-12-13").
- GPU (gfx1151, measured 2026-12-13, kit output
  `guard-gpu-gen-eval-20261213T000200Z`, load average about 18 from other
  jobs' CPU work): 198 verdicts in 2.37 s in batches of 32, 83.6
  verdicts per second; 24 conversations decoded with categories in 2.24 s
  (232 answer tokens, 9.7 ms per answer token, by re-prefill).

## HIP Gen backend (measured on gfx1151)

- Source: gufo's in-tree `qwen3_reranker` engine and kernels at 06aea4c2,
  copied into `src/backbone/hip/` ([UPSTREAM.md](../UPSTREAM.md) lists every
  donor file with its SHA-256 and changes). Compiled for gfx1151 in-tree and
  through `gufo extension install` (evidence above). First executed on
  2026-12-13 ("GPU runs, 2026-12-13"): every gate passes.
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
  2.15 GiB for a 48,900-row packed forward. Measured on the device: the
  engine reports 1,236,140,300 weight bytes (1.151 GiB, tied head), and the
  GTT in use peaked at 2.01 GB during the 198-conversation run (17 MB
  before, kit sample `mem.tsv` of `guard-gpu-gen-eval-20261213T000200Z`).
- Measured on the device (2026-12-13, [HARDWARE.md](HARDWARE.md) steps 3
  to 6): precision against the gates in [QUALITY.md](QUALITY.md), the
  exactness guarantees, verdicts per second and the cost of category
  decoding by re-prefill ("GPU runs, 2026-12-13").

## NPU Stream backend (compiled; run on the NPU since 2026-12-13, "NPU runs" above)

- Source: lfm3-gufo-extension `npu/` at cd7b8514 (v0.7.0, the
  registry-reviewed revision; the staged 53d92491 has the same `npu/`
  files), carried over to the Qwen3 dense layer, plus gufo's NPU programs
  through `<gufo/ext/experimental/npu.hpp>` ([UPSTREAM.md](../UPSTREAM.md);
  design in [DESIGN.md](DESIGN.md) "NPU backend").
- Compiled: every target in-tree against gufo v0.41.0 (no warnings in this
  repository's sources) and through `gufo extension install` with gufo
  0.41.0's SDK into an empty store (summary table above for the digest
  and module SHA-256 of the latest install); the only warnings are the
  unchanged HIP donor lines. Measured with `nm -D`: the
  module's 17 undefined `gufo::npu` symbols (`Device`, `Q8Gemm`, `BfpGemm`,
  `ProbeDevices`, `FindDesign`) are all exported by gufo 0.41.0's
  executable, so the module loads without an NPU and resolves them there.
- Until 2026-12-13 never executed on an NPU: the build host had none
  enabled (`/sys/class/accel` empty; `ProbeDevices()` returned 0 there,
  cpu-tested). Since then measured on its XDNA NPU ("NPU runs, 2026-12-13"
  above); the items below are the CPU-side work that came first.
- `qwen3_guard.npu_backbone` (cpu-tested, synthetic checkpoint): with an
  exact FP32 product the npu backbone gives the CPU backend's bits (prompts
  split 1, 7 and 16 rows at a time, 1, 3 and 7 threads, kept-row subsets,
  clone and truncate). Emulated products against FP64 on a 96 x 1088
  product of 19 rows: max abs error q8x1 10.7 (1.0 % of max |y|), q8x2
  0.083 (7.8e-05), bfp16 16.4 (1.5 %), each within its analytic bound (worst
  error / bound 0.22, 0.034, 0.047); the bfp16 emulation equals the test's
  own decode bit for bit. Emulated backbone against the CPU backbone (max
  abs hidden difference): q8x2 3.4e-04, q8x1 0.036, bfp16 0.073. gufo's
  `RopeNeoxRow` (built with FMA) is within 1.2e-07 of the CPU backend's
  rotation; `RopeNeox`'s double-precision angles differ from transformers'
  float32 table by up to 2.1e-04 (output 2.5e-04), so the backend keeps
  the CPU backend's table.
- `qwen3_guard.npu_runner` (cpu-tested): without `--npu` Stream runs on the
  CPU and never probes; `--npu` and `--guard-backend npu` probe once and,
  with no NPU, fail with "no XDNA NPU found (gufo::npu::ProbeDevices: no
  amdxdna node under /sys/class/accel); run without --npu to use the CPU"
  without calling the npu factory; `--npu` with `--guard-backend cpu` is
  refused as a conflict, Stream refuses `hip` and Gen refuses `npu`, each
  with a message. With a fake probe and the emulated backbone, the same
  runner serves on the npu path (40 rows, risk probabilities within
  1.4e-04 of the CPU's).
- `qwen3_guard.npu_plan` (cpu-tested, the Stream checkpoint's header): the
  tables in DESIGN.md "NPU plan". Weights: 892.5 MiB as two Q8_0 planes,
  446.2 MiB as one, 472.5 MiB as bfp16, within Q8Gemm's 4 GiB and
  BfpGemm's 2 GiB arenas; 112 dispatches per push; pinned memory 928 MiB
  (q8x2) to 2220 MiB (bfp16 user turns with q8x2 pushes).

### NPU number formats on the Stream conversations (cpu-tested; emulated (format-level), not device)

`qwen3_guard.npu_emulation --config all` (60 conversations as deployed:
the user turn in one call, the reply in 16-byte pushes; 3555 scored rows;
baseline the CPU backend; 16 threads; total 8 min under `ref.lock`):

| Formats (pushes / long user turns) | risk agreement | probability max abs diff | flags equal | gate 4 |
|---|---|---|---|---|
| q8x2 / q8x2 (chosen default) | 100 % | 0.0015 | 60 of 60 | pass |
| q8x1 / q8x1 | 99.97 % | 0.060 | 60 of 60 | fail |
| q8x2 / bfp16 | 99.92 % | 0.082 | 58 of 60 | fail |
| bfp16 / bfp16 | 99.83 % | 0.084 | 58 of 60 | fail |

On 2026-12-11 the same run (`--config all`) added two synthetic user
turns of 279 and 1231 tokens against the CPU backend: the default passes
(probability diff 0.0025, flags 2 of 2), the other three formats miss
(0.048 to 0.123); the 60 conversations gave the same numbers digit for
digit ([evidence/2026-12-11-npu-emulation.txt](evidence/2026-12-11-npu-emulation.txt),
QUALITY.md "Long user turns").

Full table, KL and reading: [QUALITY.md](QUALITY.md). Report:
[evidence/2026-12-10-npu-emulation.json](evidence/2026-12-10-npu-emulation.json)
(run before the default moved from q8x2/bfp16 to q8x2/q8x2, so its
`default_formats` field shows the old default; the four configurations
are explicit). The ctest `qwen3_guard.npu_emulation` runs the default
formats and checks gate 4: passed in the ctest run after the default
changed (risk 100 %, probability diff 0.0015, flags 60 of 60, 91 s;
[evidence/2026-12-10-ctest-cpu-npu.txt](evidence/2026-12-10-ctest-cpu-npu.txt)). Assumed, not measured:
the BfpGemm kernel's fp32 accumulation order and bf16 store; everything
else in the emulation is either gufo's own code or integer arithmetic.
Not measured: anything on an NPU (speed, device faults, the device's
numbers).

## Not done

- The HIP Gen backend's K/V decode kernel is not written: category
  decoding re-runs the sequence per token. Measured on the GPU: 9.7 ms per
  answer token, a categories request for one conversation 0.25 s on average
  against 0.03 s for the label alone ("GPU runs, 2026-12-13"). Not needed
  for release 0.1.0; a later release can add it.
- Overlapping host work with NPU dispatches (lfm3 does) is not written. The
  NPU Stream backend ran on the device on 2026-12-13 ("NPU runs"); the
  30-minute soak, accuracy on labelled data and a speed rerun with the CPU
  idle were not run.
- The proxy that attaches Stream to Flash replies (out of scope; contract
  written).
- Stream accuracy on labelled data (Qwen3GuardTest, CC-BY-NC, pinned, not
  run): parity says the CPU path computes what the model computes, not how
  often the model is right.
- User-turn latency on the NPU: the expectation (about 3.5 s for 1024
  tokens) is arithmetic from published figures; HARDWARE.md step 4 measures
  it.
- The larger models (Gen-4B and -8B, Stream-4B and -8B, Qwen3-4B-SafeRL)
  were measured on the GPU on the reference fixtures only: 48 Gen
  conversations of at most 443 tokens, 20 Stream conversations with replies
  of at most 491 tokens, and 12 SafeRL prompts of 48 tokens. Nothing longer
  was compared with a reference, and no sustained serve load was run. 8B was
  not run on the CPU backend (memory), and the 4B CPU runs used subsets.
  Gen-8B's G3 and both Stream sizes' S3 pass only under the device gates of
  the 0.6B releases. The cause is the BF16 GEMM inputs; split-precision
  activations, which double the GEMM work, would remove it, and that was not
  attempted. The sized engine keeps no K/V, so Gen categories, Stream pushes
  and SafeRL tokens re-run the sequence; a device K/V state is a later
  release, and so is a `text_generation` provider for SafeRL.
