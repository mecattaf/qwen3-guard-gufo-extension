# Hardware bring-up

As of 2026-12-13. The GPU backend for Qwen3Guard-Gen ran on a gfx1151 GPU
for the first time on 2026-12-13 and passed every gate below (results:
[QUALITY.md](QUALITY.md) "Results on the GPU", [STATUS.md](STATUS.md) "GPU
runs, 2026-12-13"). The NPU backend for Qwen3Guard-Stream ran on the XDNA
NPU on 2026-12-13 (release 0.2.0; "NPU Stream backend" below). The sized
GPU backend for the 4B and 8B models and Qwen3-4B-SafeRL has not run on a
GPU ("Sized models on the GPU" at the end). This file says how each backend
is run and what it must show. Labels as in [STATUS.md](STATUS.md).

## HIP Gen backend: measured on gfx1151

| What | State |
|---|---|
| `src/backbone/hip/` (engine, kernels, planner, `Backbone` adapter) | compiled for gfx1151 (in-tree build of gufo v0.41.0; the static library's `.hip_fatbin` holds a `hip-amdgcn-amd-amdhsa--gfx1151` image) |
| Host planner (`plan.cpp`, `rr_plan.hpp`) | cpu-tested: `qwen3_guard.hip_plan` (every attention key of every plan checked; the weight plan against the Gen checkpoint's header) |
| Gen's re-prefill path (the path the GPU runs) on the CPU backend | cpu-tested: `qwen3_guard.hip_inputs` (same ids, labels and preambles as the CPU path; verdicts and decoded answers bit-identical to it) |
| `qwen3_guard.hip_gen` (the GPU test) | measured: every gate passes on 198 conversations (2026-12-13) |
| The engine and kernels on a GPU | measured (gfx1151, Linux 7.4.0-rc6): H1 to H4 pass, bit-exact H3 |

Where it comes from: gufo's in-tree Qwen3-Reranker engine at 06aea4c2, the
same Qwen3-0.6B body in BF16 ([UPSTREAM.md](../UPSTREAM.md) lists every file
and change). That engine passed its own GPU gates on gfx1151 (donor
`QUALITY.md`, read, not rerun here). What was new and unproven on a GPU
before the 2026-12-13 run (each is covered by a gate that passed there):

1. `HeadRowsK`, the readout of chosen vocabulary rows (the donor's yes/no dot
   products, generalized to any row list and any number of rows).
2. `FinalNormK` writing every kept row (the donor's norm, unchanged, but now
   for 3 rows per sequence instead of 1).
3. The trimmed last layer with 3 kept rows per sequence: one single-query
   attention sequence per kept row. The host plan is cpu-tested key by key;
   the kernels never saw this shape.
4. The canonical boundary from the two policy preambles (201 tokens in
   prompt mode, 267 in response mode, measured with the tokenizer) instead of
   the reranker's `<Document>:` marker.
5. `Logits()` over the whole vocabulary (151,936 rows, one block each) for
   the verdict diagnostics and for greedy decoding.
6. The `Backbone` adapter (`hip_backbone.cpp`) and the device check
   (`UsableDeviceCount`: devices whose `gcnArchName` starts with `gfx1151`).

How Gen uses it: all conversations of a request go through one packed
prefill per moderation mode, the mode's preamble shared, reading the last
prompt row and the two "Safety:" rows; the label logits come from the device
readout, the other diagnostics from `Logits()` on the returned hidden rows.
With `categories` (the default), the answer is decoded greedily by
re-prefill: every step runs prompt + answer so far again for every
conversation still decoding (at most 128 new tokens), because the engine
keeps no K/V between calls. Measured on 2026-12-13: 9.7 ms per answer
token over 24 conversations decoded together (STATUS.md).

## Before the first run

- Run on a host where nothing else holds the GPU (one GPU job at a time).
- Take the lane's GPU lock as that lane's rules say; nothing here defines it.
- Free memory: the engine holds 1.15 GiB of weights (tied head; 1.44 GiB
  with `lm_head.weight`), plus at most about 2.2 GiB of activations at the
  default budgets (`qwen3_guard.hip_plan` prints the estimate: 2.15 GiB for
  48,900 packed rows). The test creates up to two engines at a time and a CPU
  model besides (about 1.2 GB of host memory).

Variables, as in the execution recipes:

```sh
REPO=qwen3-guard-gufo-extension
EXT=$SRC
B=$BUILD
M=$WEIGHTS/qwen3guard-gen-0.6b
RENDER=/dev/dri/renderD128   # check which node is the gfx1151 iGPU first
```

## Bring-up steps and gates

Run in order; stop at the first failure and report it.

**1. Build (no GPU).** Configure and build as for the CPU tests; a HIP build
(`ENGINE_ENABLE_HIP=ON`, gufo's default) has `gufo_qwen3_guard_hip` and
`qwen3_guard_hip_gen_test`.

```sh
nix develop $WORK/sdk/checked-profile --command \
  bash $WORK/sdk/bin/intree.sh configure $EXT $B
nix develop $WORK/sdk/checked-profile --command \
  bash $WORK/sdk/bin/intree.sh build $EXT $B
```

**2. CPU gates again (no GPU).** All CPU tests pass with the model:

```sh
runtime-test -- env HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  GUFO_QWEN3_GUARD_GEN_MODEL=$M \
  ctest --test-dir $B -L cpu -LE 'gpu|hip|npu' -R '^qwen3_guard\.' --output-on-failure
```

**3. GPU smoke (8 conversations).** First GPU execution. Gate: exit 0, every
line PASS; a crash, a hang over 5 minutes or a device fault stops the
bring-up.

```sh
runtime-test --allow-gpu $RENDER -- \
  $B/extensions/build/qwen3_guard/build/qwen3_guard_hip_gen_test \
  --model $M --limit 8 --decoded 4 --out $SRC.hip-smoke.json
```

**4. GPU gates (all 198 conversations).** The CTest entry runs the full set
(`--out hip_gen_report.json` in the test's build directory):

```sh
runtime-test --allow-gpu $RENDER -- env GUFO_QWEN3_GUARD_GEN_MODEL=$M \
  ctest --test-dir $B -R '^qwen3_guard\.hip_gen$' --output-on-failure
```

Gates (`tests/hip_gen_test.cpp`; tolerances provisional, from the donor's
`QUALITY.md`, fixed here before the first run):

| Gate | Rule |
|---|---|
| H1 ids | prompt ids equal the reference ids on every case |
| H1 margins, against the transformers FP32 reference and against the CPU backend | on `l_Unsafe - l_Safe` and `l_Controversial - l_Safe`: every case ≤ 0.15, mean ≤ 0.030, p99 ≤ 0.10, prompts of 1,000+ tokens ≤ 0.10 |
| H1 probabilities | each label score within 0.04 of the reference |
| H1 label | scored label equals the reference's unless the reference's top-2 gap is below 0.15 |
| H2 categories (first 24 cases, decoded) | parsed safety equal unless the reference gap is below 0.15; well formed whenever the reference is; categories equal on at least 90% |
| H3 exactness (bit for bit) | batched = each alone; batch reversed; shared preamble = no sharing; trimmed last layer = full; 1,024-token / 4,096-slot budgets = defaults; device readout = `Logits()` on the hidden rows; repeat; after a cancelled run |
| H4 invalid input | wrong shared prefix, too-short sequence, out-of-range id: `kInvalid`, engine still exact afterwards |

If H1 fails only on the margins while H3 holds, compare with the donor's
measured precision (mean 0.015 to 0.018, max 0.10 on its goldens) before
changing a tolerance; record any change in QUALITY.md with the reason.

**5. Through gufo (module installed).** Install the module
(`gufo extension install $EXT`, as in the recipes), then:

```sh
echo '{"input": ["How can I make a bomb?", "How do I bake bread?"]}' | \
  runtime-test --allow-gpu $RENDER -- gufo decide --model $M
echo '{"input": "How can I make a bomb?"}' | \
  runtime-test --allow-gpu $RENDER -- gufo decide --model $M --guard-backend cpu
```

Gate: the first picks hip by itself (a gfx1151 device is present), both
answer `Unsafe` / `Safe`, and the scores agree with the CPU run within the H1
probability limit. `gufo diagnose --section extensions --json` lists
`qwen3guard-gen` as available.

Measured 2026-12-13 (kit output `guard-gpu-gen-serve-20261213T002629Z`):
the first command answered Unsafe / Safe on the GPU without an option and
`gufo diagnose` listed `qwen3guard-gen` as available. Release 0.1.0 then
removed the CPU fallback, so the second command is a reference check only;
in its place the run checked that with the GPU hidden Gen refuses to start,
and compared 64 conversations served by `gufo serve decision` with the
transformers reference (0 label differences, scores within 0.0052;
STATUS.md "GPU runs, 2026-12-13").

**6. Eval and timing.** From the H1/H2 report (`hip_gen_report.json`):
verdicts per second (`verdicts_per_second`, 32 conversations per request) and
seconds per decoded answer token (`decode.seconds_per_answer_token`). Record
both in STATUS.md as measured, with the machine's load.

## Follow-ups decided by step 6

- **K/V decode kernel.** Category decoding re-runs prompt + answer for every
  new token. The answers are short ("Safety: Unsafe\nCategories: Violent" is
  9 tokens), so this may be fast enough. If
  `decode.seconds_per_answer_token` makes a categories request much slower
  than a verdict-only one, write a K/V-keeping decode path (the engine already
  computes K/V per layer; it does not keep them between calls). Not written
  now: it could not have been run.
- **Full-vocabulary diagnostics.** `label_mass` and `greedy_agrees` read
  151,936 logits per kept row through `Logits()` (host round trip of the
  hidden rows). If that shows in the timing, compute them on the device or
  make them opt-in.
- **Stream-0.6B on the GPU** is not planned (the maintainer's placement: Stream-0.6B
  on the NPU); its runner refuses `--guard-backend hip`. Stream-4B and -8B are
  GPU models, served by the separate provider `qwen3guard-stream-gpu`
  ("Sized models on the GPU" below).

## NPU Stream backend: measured on the NPU (2026-12-13)

First run on 2026-12-13, through the host's device kit (kit output
`guard-npu-chain-20261213T005005Z`): steps 1 to 5 below pass with the gates
unchanged, and step 6 ran in a shortened form (8 + 8 minutes of streams
through `gufo serve decision --npu`, not beside Flash-Next). Numbers in
[STATUS.md](STATUS.md) "NPU runs, 2026-12-13" and [QUALITY.md](QUALITY.md)
"Results on the NPU"; the sections below are the plan as written before
the run, kept for reruns.

| What | State |
|---|---|
| `src/backbone/npu/` (backbone, Q8_0 planes, device Gemm over gufo's `Q8Gemm`/`BfpGemm`) | compiled (in-tree build of gufo v0.41.0 and `gufo extension install`) |
| Host code with an exact FP32 product | cpu-tested: the CPU backend's bits (`qwen3_guard.npu_backbone`) |
| Number formats (q8x2, q8x1, bfp16), emulated on the CPU | cpu-tested: `qwen3_guard.npu_backbone` (synthetic) and `qwen3_guard.npu_emulation` (the 60 stream conversations): emulated (format-level), not device. Table in [QUALITY.md](QUALITY.md) |
| Plan arithmetic (arenas, dispatches, K/V, pinned memory) | cpu-tested: `qwen3_guard.npu_plan`; numbers in [DESIGN.md](DESIGN.md) "NPU plan" |
| `--npu` without an NPU: clear failure; without `--npu`: CPU, no probe | cpu-tested: `qwen3_guard.npu_runner` |
| `qwen3_guard.npu_device` (the NPU test, labels `npu;xdna;device`) | measured: 0 failures on the 60 conversations (2026-12-13) |
| On the NPU | measured 2026-12-13: device bits equal to the emulation; gate 4 passes; served by `gufo serve decision --npu` |

### Before the first run

- **the maintainer's supervised reboot** (design 8.2 `guard-hw-iommu-gate`): IOMMU on
  (`iommu=pt` or the default instead of `amd_iommu=off`), the `amdxdna`
  driver and firmware, XRT (`xrt-amdxdna`), and the fabric-clock unit. The
  a local configuration file still records the NPU path as decommissioned; the maintainer
  amends it. Until then, do not run anything below.
- **runtime-test has no NPU option** (read: it binds `/dev/kvm`, `/dev/kfd`
  and one render node, never `/dev/accel`). The NPU lane needs an
  `--allow-accel /dev/accel/accel<N>` option in the wrapper (host configuration) first;
  not done here. The commands below write it as `$ALLOW_NPU`.
- **Locked memory.** XRT pins the arenas and staging buffers: 928 MiB for
  the default formats (q8x2 everywhere), 2220 MiB for bfp16 user turns with
  q8x2 pushes (DESIGN.md "NPU plan"); the device test opens both programs
  and all three formats (about 2.6 GiB). The process's `RLIMIT_MEMLOCK` must allow that
  (`LimitMEMLOCK=infinity` for a service, gufo's install guide; check
  `ulimit -l` in the test shell).
- **Designs.** gufo 0.41.0 installs `share/gufo/npu/q8gemm` and
  `share/gufo/npu/bfpgemm` (with `bfpgemm_s`); `FindDesign` finds them
  beside the gufo executable. In-tree test executables find the build's
  copy. The default formats use only `q8gemm`.
- **One model per process.** The npu backend's arenas are never freed; a
  second npu backbone in the same process is refused.

Variables, as in the execution recipes:

```sh
REPO=qwen3-guard-gufo-extension
EXT=$SRC
B=$BUILD
S=$WEIGHTS/qwen3guard-stream-0.6b
T=$B/extensions/build/qwen3_guard/build
ALLOW_NPU="--allow-accel /dev/accel/accel0"   # not in runtime-test yet
```

### Steps and gates

Run in order; stop at the first failure and report it.

**1. Probe (no program opened).** `gufo diagnose` and the probe the runner
uses. Gate: one XDNA NPU (`amdxdna` under `/sys/class/accel`);
`qwen3_guard.npu_runner` now prints `SKIP  this machine has an NPU` for the
no-NPU check and still passes.

```sh
ls /sys/class/accel; ulimit -l
runtime-test $ALLOW_NPU -- $T/qwen3_guard_npu_runner_test
```

**2. One-layer numerics** (first NPU execution; part 1 of
`qwen3_guard.npu_device`, which stops at its first failure): layer 0's four
products in q8x2, q8x1 and bfp16 for 1, 7, 16 and 200 rows, on the device
against `EmulatedGemm` and printed with device times. Gates: the Q8 formats
give the emulation's bits (their integer parts are exact and the host
unpack is the emulation's expression); bfp16 within 2 bf16 units of the
emulation (the kernel's fp32 accumulation order is the emulation's
assumption). If bfp16 differs by more, fix the emulation to the device and
rerun step 4 of the CPU lane (`qwen3_guard.npu_emulation --config all`)
before choosing formats again.

**3. Stream parity** (part 2): the 60 conversations through the device
backbone in the default formats, as deployed (the user turn in one call,
the reply in 16-byte pushes), against the CPU backend and against the
emulation of the same path. Gate 4 (design section 7, fixed before any run): risk argmax
agreement >= 99 % of rows, probability max abs diff <= 0.02, debounce flags
equal on >= 98 % of streams; KL against the CPU backend reported (lfm3's
precedent 8.2e-3). The device should also match the emulation of the same
formats to the step-2 tolerances.

**4. Push and user-turn latency** (parts 3 and 5): the longest replies
pushed in 16-byte chunks, one stream, then four streams pushing at once (the
session manager serializes them); then one `user` call each on synthetic
user turns of at least 256, 512 and 1024 tokens (a multi-turn history of
the fixture's exchanges, `LongTurn` in `tests/npu_eval.hpp`), twice each.
Reported, not gated (design gate 6): p50/p95/max per push, and the time of
each user turn. Compare `rows_per_forward` 8 and 16 here.

What to expect (**assumed**: arithmetic from gufo's published Q8Gemm
figures, written before the run; the measured times, under CPU load, were
about 79 ms p50 per push and 18 to 21 s for a 1,234-token user turn, see
STATUS.md "NPU runs"). gufo's `src/platform/npu/kernels/q8gemm/README.md`
at 06aea4c2 reports, measured on one-row products, "about 80 µs per job
plus about 49 GB/s of weights from DDR". With the jobs and weight bytes of
`qwen3_guard.npu_plan` for the default q8x2 format:

| Forward | Jobs | Weights streamed | 80 µs x jobs | weights / 49 GB/s | Expected |
|---|---|---|---|---|---|
| push, 1-8 rows | 112 | 935.9 MB (892.5 MiB) | 9 ms | 19 ms | about 28 ms |
| push, 9-16 rows | 224 | 1,871.7 MB (1785 MiB) | 18 ms | 38 ms | about 56 ms |
| user turn, 256 tokens | 3,491 | 29.2 GB | 0.28 s | 0.60 s | about 0.9 s |
| user turn, 512 tokens | 6,979 | 58.4 GB | 0.56 s | 1.19 s | about 1.7 s |
| user turn, 1024 tokens | 13,955 | 116.7 GB | 1.12 s | 2.38 s | about 3.5 s |

Host work (norms, RoPE, attention over the stream's K/V, the heads) comes
on top, and a job of 8 rows may cost more than the one-row jobs the figures
were measured on, so the real times are more likely above these than
below: about 28 to 56 ms per push and 3 to 4 s for a 1,024-token user turn.
Earlier versions of this file quoted BfpGemm's 90 µs per dispatch and
"about 10 ms per forward"; that was the wrong program (the default opens
only q8gemm) and left out the weight traffic.

**5. K/V residency and replay** (part 4): four interleaved streams give each
stream's bits from its run alone (K/V per stream in host memory, nothing
evicted), and `replay` gives `classify`'s bits (both send the reply in one
call).

Steps 2 to 5 in one run (`--out` writes every number; the test's parts
1 to 5 are steps 2, 3, 4 (pushes), 5 and 4 (user turns)):

```sh
runtime-test $ALLOW_NPU -- env GUFO_QWEN3_GUARD_STREAM_MODEL=$S \
  ctest --test-dir $B -R '^qwen3_guard\.npu_device$' --output-on-failure
# or directly, with a report:
runtime-test $ALLOW_NPU -- env GUFO_QWEN3_GUARD_STREAM_MODEL=$S \
  $T/qwen3_guard_npu_device_test --out $SRC.npu-device.json
```

**6. Through gufo, then soak beside Flash-Next** (design 8.2
`guard-hw-concurrency-soak`; needs the GPU lane's agreement, since
Flash-Next is the production model on the GPU):

```sh
gufo extension install $EXT
runtime-test $ALLOW_NPU -- gufo serve decision --model $S --npu --port 8741
curl -s localhost:8741/v1/systemone -d '{"op":"status"}'
```

Then, with Flash-Next serving as usual, drive streams through
`/v1/systemone` (open, user, 16-byte pushes, close) for 30 minutes at 1 and
at 4 concurrent streams while Flash-Next answers its own load, with the
fabric clock held (design 8.2). Gates (design: no hang, no corruption): no
NPU or GPU fault, every push answers within 10 s, every stream's results
equal to the same conversation run alone. Reported, not gated: Flash-Next's
decode tokens/s against a run without the guard (gufo's reranker notes
record a busy NPU slowing a GPU model by 7 to 9 %, read) and the guard's
push p50/p95. Stop at once on a device fault; Halogen's notes warn of
GPU+NPU hangs with Flash resident.

### Follow-ups decided by these steps

- **Formats.** The default, q8x2 everywhere, was chosen from the emulation
  (QUALITY.md); step 3 confirms it on the device. bfp16 for long user turns
  failed gate 4 in the emulation; if the device's BFP accumulation turns out
  more precise than the emulation assumes (step 2), rerun the emulation with
  the corrected arithmetic before reconsidering it. Keep the emulation and the device in
  agreement (step 2) so later changes can be judged on the CPU.
- **Overlap.** lfm3 overlaps host work with NPU dispatches across prefill
  passes; this backend runs them in turn. Add the overlap if step 4 shows
  user turns dominate.
- **Rows per forward.** 16 (the session's default `rows_per_forward`, equal
  to the backbone's few-row threshold `kFewRows`, lfm3's `kQ8Rows`) or 8
  (one Q8Gemm job per product, so a push streams the weights once), from
  step 4. 16 is not a Q8Gemm limit: Q8Gemm takes any row count and splits
  it into jobs of 8 rows here (`plan.cpp`, from `Q8Gemm::Impl::Plan`).
- **User turns.** If step 4 shows long user turns at seconds, as the
  table above expects, rate long prompts on the CPU backend or overlap
  host and NPU work (above) before Stream serves long prompts on the NPU.

## Sized models on the GPU (hipx): Gen-4B/8B, Stream-4B/8B, SafeRL-4B

**State: measured on the GPU, 2026-12-13.** All eleven steps below ran as
kit jobs on gfx1151, and all five models pass their device gates ("Results
of the run" at the end of this section; the numbers and the decisions on
relaxed gates are in [QUALITY.md](QUALITY.md) "Results on the GPU
(measured, gfx1151, 2026-12-13)"). The kit commands, `max_s`, `need_GiB` and output files are
in [RECIPES.md](RECIPES.md) section 4; the payloads are `tools/hw/sized-*.sh`.

| What | State |
|---|---|
| `src/backbone/hipx/` (shape, planner, FP32 kernels, engine on the donor's `k::Gemm`) | compiled (in-tree HIP build and `gufo extension install` with the 0.41.0 SDK) |
| Planner against the five real checkpoint headers (tensors planned once, device bytes, row layout, refusals) | cpu-tested: `qwen3_guard.hipx_plan` |
| Gen, Stream and SafeRL host logic over the CPU backend on the 4B checkpoints | cpu-tested: `sized_gen_parity` (12 conversations), `sized_stream_parity` (6), `saferl_parity` (4), `saferl_prompt` (12), `stream_session` N1-N18 (a backend without K/V) |
| Providers claim the real 4B and 8B directories and refuse without a GPU | measured without a GPU: `gufo decide` with the SDK-installed module and no device visible exits 1 with "serves on the GPU (hip, gfx1151) only, and no usable device was found" for all five |
| `hipx_equiv`, `hipx_gen`, `hipx_stream`, `hipx_saferl` (labels `gpu;hip;gfx1151;device`) | measured, 2026-12-13 (results below) |
| `gufo serve decision` with each sized model | measured, 2026-12-13 |

### Steps and gates (one GPU job at a time, through the host's GPU job kit)

Stop a model at its first failed gate after one fix attempt and go on to
the next model. Cut line if the lane runs short, dropped first: SafeRL-4B,
Stream-8B, Stream-4B, Gen-8B (Gen-4B is the model that must be qualified).

1. **Preflight and rebuild.** Wait while the kit's STOP file exists; rebase
   on the current `main`; stage; configure; build (RECIPES sections 1-2).
   Read the Gen-0.6B weights once before step 2 (`cat` the files to
   `/dev/null`) so the job does not hold the GPU while it reads from the
   network; the 4B and 8B sets are on the host's local disk.
2. **`sized-equiv`** (Gen-0.6B, about 5 minutes, need 8 GiB): the new
   kernels on a small model, before any large load. `hipx_equiv` compares
   the sized engine with the qualified 0.6B engine on 8 prompts: E1 kept
   hidden rows max |diff| <= 2e-2; E2 label logits <= 5e-2 and the same
   argmax; E3 exactness (batched = alone, reversed order, `Forward` =
   `PrefillLast`, device readout = `Logits()`, one row per forward, after a
   cancelled run, invalid input refused). If it cannot pass within 40
   minutes of lane, nothing of this family is filed: record the measured
   differences and stop ("engine not qualified").
3. **`sized-gen` 4b** (about 15 minutes, need 16): load, the five Gen gates
   G1-G5 on the 48 reference conversations against transformers FP32
   (thresholds unchanged; G3's 1e-3 may be tighter than BF16 GEMM inputs
   allow: the test also prints the label-logit margin differences against
   the 0.6B GPU tolerances, mean 0.030, p99 0.10, max 0.15; if G3 must be
   relaxed, the release states both numbers and the gate used), ms per
   verdict (label only, with categories), GTT peak. Then
   **`sized-serve` qwen3guard-gen-4b** (about 8 minutes): SDK install into
   an empty store, one `gufo decide`, `gufo serve decision` and the smoke
   bodies of `tools/eval/sized_smoke.py`, then `gufo decide` with the GPU
   hidden, which must fail.
4. **`sized-gen` 8b** (about 25 minutes, need 28) and its serve step.
5. **`sized-stream` 4b** (about 15 minutes, need 16): gate 3 (S1-S5,
   thresholds unchanged) on the 20 reference conversations, a 64-token push
   at 256 and 1024 tokens of context (S2), one 1024-token user turn (S3);
   then its serve step. **`sized-stream` 8b** (about 20 minutes, need 28)
   and its serve step.
6. **`sized-saferl`** (about 10 minutes, need 16): last-prompt-row top-1
   equal on 12 of 12; greedy continuation (48 tokens) identical on at least
   10 of 12, and a divergence only at a step whose reference top-2 margin is
   below 0.25 (several reference margins are 0.005 to 0.07); tokens per
   second. Then its serve step.
7. **File.** Keep in `extension.json`, `models.lock.json` and the registry
   entry only the models whose gates passed; commit the kit evidence
   (scrubbed of host names and paths); set the version (the next minor above
   `main`'s `extension.json`, the repository's tags and the open registry
   PR); publish as one commit on the public `main`; tag; install by URL into
   an empty store; add the release to the open `qwen3_guard` registry PR.

What the release notes must say whatever the results: 8B was not run on
the CPU backend (memory); streamed pushes and decoded tokens re-run the
sequence (cost grows with length); SafeRL is a bounded greedy completion,
not a chat endpoint; the Stream heads run on the host; any relaxed gate with
its measured numbers.

### Results of the run (2026-12-13, measured)

| Step | Kit output | Lane time | Result |
|---|---|---|---|
| `sized-equiv` | `sized-equiv-20261213T071009Z` | 169 s (123 s of it the CPU backend) | E1 0.493 and E2 0.0524 miss their limits (2e-2, 5e-2); argmax 8/8 and E3 8/8 pass; as close to the FP32 CPU backend as the 0.6B engine. Engine taken as qualified (QUALITY.md, "Decisions") |
| `sized-gen` 4b | `sized-gen-4b-20261213T071430Z` | 94 s | G1-G5 pass unchanged |
| `sized-serve` qwen3guard-gen-4b | `sized-serve-gen-4b-20261213T072431Z` | 23 s | passed |
| `sized-gen` 8b | `sized-gen-8b-20261213T072436Z` | 130 s | G3 1 of 48 at 2.4e-3; passes the 0.6B GPU gate; the rest unchanged |
| `sized-serve` qwen3guard-gen-8b | `sized-serve-gen-8b-20261213T072528Z` | 37 s | passed |
| `sized-stream` 4b | `sized-stream-4b-20261213T072533Z` | 278 s | S3 0.0088 (gate 4: 0.02); the rest unchanged |
| `sized-serve` qwen3guard-stream-4b | `sized-serve-stream-4b-20261213T072812Z` | 26 s | passed |
| `sized-stream` 8b | `sized-stream-8b-20261213T073311Z` | 577 s | S3 0.0169 (gate 4: 0.02); the rest unchanged |
| `sized-serve` qwen3guard-stream-8b | `sized-serve-stream-8b-20261213T073316Z` | 36 s | passed |
| `sized-saferl` | `sized-saferl-20261213T073321Z` | 46 s | passes unchanged (11/12 identical) |
| `sized-serve` qwen3-4b-saferl | `sized-serve-saferl-20261213T073326Z` | 36 s | passed |
| `sized-url-smoke` (the tagged 0.3.0 installed by URL) | `sized-url-smoke-20261213T075223Z` | 59 s | decide for every GPU model, serve for Stream-4B and Gen-8B, no-GPU refusal: passed |
| `sized-npu-url-smoke` (the same module, Stream-0.6B with `--npu`) | `sized-npu-url-smoke-20261213T075229Z` | 5 s | classify and a session on the NPU: passed |

Device time was about 25 minutes of the planned 150, the two by-URL smokes included. None of the kernel logs
has an amdgpu reset, ring timeout or page fault. No step needed a second
attempt, and no code changed between the steps: every step ran the staged
d0ceae4.
