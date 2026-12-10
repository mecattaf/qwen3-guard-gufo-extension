# Hardware bring-up

As of 2026-12-10. Nothing in this repository has run on a GPU or an NPU. This
file says how the GPU backend for Qwen3Guard-Gen is to be run for the first
time, and what it must show. Labels as in [STATUS.md](STATUS.md).

## HIP Gen backend: written, compiled, not run

| What | State |
|---|---|
| `src/backbone/hip/` (engine, kernels, planner, `Backbone` adapter) | compiled for gfx1151 (in-tree build of gufo v0.41.0; the static library's `.hip_fatbin` holds a `hip-amdgcn-amd-amdhsa--gfx1151` image) |
| Host planner (`plan.cpp`, `rr_plan.hpp`) | cpu-tested: `qwen3_guard.hip_plan` (every attention key of every plan checked; the weight plan against the Gen checkpoint's header) |
| Gen's re-prefill path (the path the GPU runs) on the CPU backend | cpu-tested: `qwen3_guard.hip_inputs` (same ids, labels and preambles as the CPU path; verdicts and decoded answers bit-identical to it) |
| `qwen3_guard.hip_gen` (the GPU test) | compiled, never run |
| The engine and kernels on a GPU | not run |

Where it comes from: gufo's in-tree Qwen3-Reranker engine at 06aea4c2, the
same Qwen3-0.6B body in BF16 ([UPSTREAM.md](../UPSTREAM.md) lists every file
and change). That engine passed its own GPU gates on gfx1151 (donor
`QUALITY.md`, read, not rerun here). What is new and unproven on a GPU:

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
keeps no K/V between calls. Written and unmeasured.

## Before the first run

- The GPU lane is open (EXEC-RULES / the owner's decision). Until then, do not run
  anything below.
- Take the lane's GPU lock as that lane's rules say; nothing here defines it.
- Free memory: the engine holds 1.15 GiB of weights (tied head; 1.44 GiB
  with `lm_head.weight`), plus at most about 2.2 GiB of activations at the
  default budgets (`qwen3_guard.hip_plan` prints the estimate: 2.15 GiB for
  48,900 packed rows). The test creates up to two engines at a time and a CPU
  model besides (about 1.2 GB of host memory).

Variables, as in the execution recipes:

```sh
REPO=qwen3-guard-gufo-extension
EXT=/var/tmp/extension-tests/$REPO
B=/var/tmp/extension-tests/$REPO.build
M=/opt/models/weights/gufoext-qwen3guard-gen-0.6b
RENDER=/dev/dri/renderD128   # check which node is the gfx1151 iGPU first
```

## Bring-up steps and gates

Run in order; stop at the first failure and report it.

**1. Build (no GPU).** Configure and build as for the CPU tests; a HIP build
(`ENGINE_ENABLE_HIP=ON`, gufo's default) has `gufo_qwen3_guard_hip` and
`qwen3_guard_hip_gen_test`.

```sh
nix develop /var/tmp/extension-tests/sdk/checked-profile --command \
  bash /var/tmp/extension-tests/sdk/bin/intree.sh configure $EXT $B
nix develop /var/tmp/extension-tests/sdk/checked-profile --command \
  bash /var/tmp/extension-tests/sdk/bin/intree.sh build $EXT $B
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
  --model $M --limit 8 --decoded 4 --out /var/tmp/extension-tests/$REPO.hip-smoke.json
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
- **Stream on the GPU** is not planned (the owner's placement: Stream on the NPU);
  the Stream runner refuses `--guard-backend hip`.
