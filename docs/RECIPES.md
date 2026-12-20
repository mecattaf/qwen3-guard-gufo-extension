# Recipes: build, test and run the sized models (Gen-4B/8B, Stream-4B/8B, SafeRL-4B)

These recipes describe the 0.3.0 qualification on Gufo 0.41.0.
For 0.3.1 and 0.3.2 (no code change between them), use Gufo at `1669d55c` (API 0.3.111) for the in-tree build
and the matching SDK for module installs. Make that Gufo executable
available on PATH or set `GUFO` to its absolute path. Set `SDK` to the SDK
directory if the executable has no built-in location. The kit uses the
Python interpreter at `$W/venv/python/bin/python3` unless `PY` is set.
The scripts also accept `TIME` (GNU time), `CURL` and `CARD` overrides.

Placeholders:

```sh
HOST=<compute-host>                       # the machine with the gfx1151 GPU (ssh name)
W=<absolute-work-root>                    # work root on HOST
LIB=<absolute-weights-root>               # directory holding the gufoext-* checkpoints
REPO=qwen3-guard-sizes                    # staged checkout name; sibling build dir below
EXT=$W/$REPO                              # staged checkout on HOST
B=$EXT.build                              # build dir (a sibling, so rsync --delete keeps it)
K=$W/gpu-kit                              # the GPU job kit on HOST
WT=<local-worktree>                       # the branch checkout on the machine you edit on
RT=<runtime-test>                         # the runtime-isolation wrapper on HOST
```

The kit payloads are `tools/hw/sized-*.sh` in this repository. The kit starts a payload as
`bash <payload> <out-dir>` and passes no other argument, so the size or model id travels in an
environment variable (`SIZE`, `MODEL_ID`). Evidence labels: **compiled**, **cpu-tested**,
**measured** (run on the device), **not run**. Every step of section 4 was run on the GPU on
2026-12-13 with the original kit paths. The results are in [QUALITY.md](QUALITY.md) "Results on
the GPU (measured, gfx1151, 2026-12-13)" and the kit output directories in [STATUS.md](STATUS.md)
"Sized models".

## 1. Preflight

Stop on STOP. Do not start a build, a CPU reference or a job while it exists:

```sh
ssh $HOST 'test ! -e '$K'/STOP && a=$(df --output=avail -BG /nix | tail -1 | tr -dc 0-9); m=$(awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo); echo "nix_free=${a}G mem_avail=${m}G"; [ "$a" -ge 40 ] && [ "$m" -ge 30 ]' && echo PREFLIGHT-OK || echo PREFLIGHT-STOP
```

If the host does not answer, or STOP exists, wait for the lane to reopen, then rebuild what was
interrupted (the build tree under `$W` survives a reboot; `~/.cache` and `/tmp` do not).

## 2. Stage, configure, build

```sh
rsync -a --delete --exclude .git/ $WT/ $HOST:$EXT/

fleet-exec $HOST --cwd $W -- flock -w 3600 $W/locks/build.lock \
  systemd-run --user --scope -q -p MemoryMax=32G -p MemorySwapMax=0 -- nice -n 10 \
  nix develop $W/sdk/checked-profile --command \
  bash $W/sdk/bin/intree.sh configure $EXT $B

fleet-exec $HOST --cwd $W -- flock -w 3600 $W/locks/build.lock \
  systemd-run --user --scope -q -p MemoryMax=32G -p MemorySwapMax=0 -- nice -n 10 \
  nix develop $W/sdk/checked-profile --command \
  env JOBS=24 bash $W/sdk/bin/intree.sh build $EXT $B
```

Re-run configure after changing `extension.json` or `extension.cmake`. Build only the device
tests with `... intree.sh build $EXT $B qwen3_guard_hipx_equiv_test qwen3_guard_hipx_gen_test
qwen3_guard_hipx_stream_test qwen3_guard_hipx_saferl_test`. Test binaries land in
`$B/extensions/build/qwen3_guard/build/` (the payloads use that path and `$B` as above;
override with the environment variables `EXT` and `B` to test a payload from another stage).
If the build is killed by the memory cap, retry once with `JOBS=8`.

## 3. CPU tests (no GPU)

```sh
fleet-exec $HOST --cwd $W -- flock -w 3600 $W/locks/ref.lock \
  systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 -- nice -n 10 \
  nix develop $W/sdk/checked-profile --command \
  $RT -- env W=$W LIB=$LIB HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
  ctest --test-dir $B -L cpu -LE 'gpu|hip|npu' -R '^qwen3_guard\.' --output-on-failure
```

Tests that read a checkpoint take its directory from the variables below (set after `env`; a test
picks its fixture from the checkpoint's size; unset or missing is exit 77, skipped):

| Variable | Directory under the Library weights |
|---|---|
| `GUFO_QWEN3_GUARD_GEN_MODEL` | `gufoext-qwen3guard-gen-0.6b` (the 0.6B tests) |
| `GUFO_QWEN3_GUARD_STREAM_MODEL` | `gufoext-qwen3guard-stream-0.6b` (the 0.6B tests) |
| `GUFO_QWEN3_GUARD_SIZED_GEN_MODEL` | `gufoext-qwen3guard-gen-4b` (CPU: 4b only; 8b does not fit 16 GiB) |
| `GUFO_QWEN3_GUARD_SIZED_STREAM_MODEL` | `gufoext-qwen3guard-stream-4b` |
| `GUFO_QWEN3_GUARD_SAFERL_MODEL` | `gufoext-qwen3-4b-saferl` |

The Library root is `$LIB` on HOST. Set `GUFO_QWEN3_GUARD_LIBRARY=$LIB`
to include optional checkpoint headers in the synthetic tests.
The CPU subsets of the plan, `--limit 12` (Gen), `--limit 6` (Stream) and `--limit 4` (SafeRL), are the
arguments ctest passes; run a binary directly without `--limit` for its whole fixture. With all five
variables set, the whole CPU suite took 60 minutes on a shared host (`docs/evidence/2026-12-13-ctest-cpu-sizes.txt`).

## 4. Device jobs: the kit commands

Every device job goes through the kit, one at a time, GPU lane. Template (replace the
bracketed parts, keep the rest):

```sh
fleet-exec $HOST --cwd $W -- $RT --allow-gpu /dev/dri/renderD128 -- \
  env W=$W LIB=$LIB WAIT=3600 [SIZE=4b|8b | MODEL_ID=<id>] \
  bash --noprofile --norc $K/gpu_job.sh <step-id> $EXT/tools/hw/<payload>.sh <max_s> <need_GiB>
```

Launch each job in the background and wait for it to end: a foreground ssh session that is cut takes
the queued or running job with it. Before `sized-equiv`, read the Gen-0.6B weights once outside the lane
(`ssh $HOST "cat $LIB/gufoext-qwen3guard-gen-0.6b/*.safetensors > /dev/null"`), so the
job does not hold the GPU while it reads from the network. Every step id starts with `sized-`, so the
kit's queue counts them as one family.

The command prints the output directory first: `$K/out/<step-id>-<utc>/`.
The kit takes `max_s` as a hard timeout and `need_GiB` as the memory it must find free.
Run them in this order; stop a model at its first failed gate after one fix attempt.

| Order | step-id | Variable | Payload | max_s | need_GiB |
|---|---|---|---|---|---|
| 1 | `sized-equiv` | | `sized-equiv.sh` | 600 | 8 |
| 2 | `sized-gen-4b` | `SIZE=4b` | `sized-gen.sh` | 900 | 16 |
| 3 | `sized-serve-gen-4b` | `MODEL_ID=qwen3guard-gen-4b` | `sized-serve.sh` | 600 | 16 |
| 4 | `sized-gen-8b` | `SIZE=8b` | `sized-gen.sh` | 1500 | 28 |
| 5 | `sized-serve-gen-8b` | `MODEL_ID=qwen3guard-gen-8b` | `sized-serve.sh` | 600 | 28 |
| 6 | `sized-stream-4b` | `SIZE=4b` | `sized-stream.sh` | 900 | 16 |
| 7 | `sized-serve-stream-4b` | `MODEL_ID=qwen3guard-stream-4b` | `sized-serve.sh` | 600 | 16 |
| 8 | `sized-stream-8b` | `SIZE=8b` | `sized-stream.sh` | 1200 | 28 |
| 9 | `sized-serve-stream-8b` | `MODEL_ID=qwen3guard-stream-8b` | `sized-serve.sh` | 600 | 28 |
| 10 | `sized-saferl` | | `sized-saferl.sh` | 900 | 16 |
| 11 | `sized-serve-saferl` | `MODEL_ID=qwen3-4b-saferl` | `sized-serve.sh` | 600 | 16 |

The exact commands (copy, do not edit):

```sh
L="fleet-exec $HOST --cwd $W -- $RT --allow-gpu /dev/dri/renderD128 -- env W=$W LIB=$LIB WAIT=3600"
G="bash --noprofile --norc $K/gpu_job.sh"
P=$EXT/tools/hw
$L $G sized-equiv $P/sized-equiv.sh 600 8
$L SIZE=4b $G sized-gen-4b $P/sized-gen.sh 900 16
$L MODEL_ID=qwen3guard-gen-4b $G sized-serve-gen-4b $P/sized-serve.sh 600 16
$L SIZE=8b $G sized-gen-8b $P/sized-gen.sh 1500 28
$L MODEL_ID=qwen3guard-gen-8b $G sized-serve-gen-8b $P/sized-serve.sh 600 28
$L SIZE=4b $G sized-stream-4b $P/sized-stream.sh 900 16
$L MODEL_ID=qwen3guard-stream-4b $G sized-serve-stream-4b $P/sized-serve.sh 600 16
$L SIZE=8b $G sized-stream-8b $P/sized-stream.sh 1200 28
$L MODEL_ID=qwen3guard-stream-8b $G sized-serve-stream-8b $P/sized-serve.sh 600 28
$L $G sized-saferl $P/sized-saferl.sh 900 16
$L MODEL_ID=qwen3-4b-saferl $G sized-serve-saferl $P/sized-serve.sh 600 16
```

(`$L` and `$G` are words, not quoted strings: expand them unquoted, or paste the lines.)

### What each payload does

- `sized-equiv.sh`: ctest `qwen3_guard.hipx_equiv` on `gufoext-qwen3guard-gen-0.6b`. The sized engine against
  the 0.6B engine, 8 prompts: kept hidden rows max abs diff <= 2e-2, label logits <= 5e-2, same argmax.
- `sized-gen.sh`: ctest `qwen3_guard.hipx_gen` on `gufoext-qwen3guard-gen-<size>`: the five Gen gates on the
  48 reference conversations, ms per verdict (label only, with categories), `Describe()`.
- `sized-stream.sh`: ctest `qwen3_guard.hipx_stream` on `gufoext-qwen3guard-stream-<size>`: gate 3 on 20
  conversations, a 64-token push at 256 and 1024 tokens of context, one 1024-token user turn.
- `sized-saferl.sh`: ctest `qwen3_guard.hipx_saferl` on `gufoext-qwen3-4b-saferl`: top-1 equal 12/12, greedy
  continuation identical on at least 10/12, tokens per second.
- `sized-serve.sh`: installs the staged checkout with the matching SDK into an empty store under the output
  directory (compiles the module, about 2 minutes), one `gufo decide` request, `gufo serve decision` on
  loopback port 18111 (override with `PORT`), one `POST /v1/systemone`, then every body of
  `tools/eval/sized_smoke.py` for the provider, then a `gufo decide` with the GPU hidden that must fail.

### Expected output files (in `$K/out/<step-id>-<utc>/`)

Kit: `job.log`, `mem.tsv`, `status.json`, `kernel.txt` (and `overlap` if the CPU lane was busy).

| Payload | Files |
|---|---|
| `sized-equiv`, `sized-gen`, `sized-stream`, `sized-saferl` (`<t>` is `hipx_equiv`, `hipx_gen`, `hipx_stream`, `hipx_saferl`) | `summary.json`, `<t>.txt` (the test's output, last line `rc=N`), `<t>_report.json` (the test's `--out`, if it wrote one), `<t>.time.txt` (GNU time -v), `<t>.mem.tsv` (epoch, gtt bytes, vram bytes, RSS kB every 0.5 s), `env.txt` |
| `sized-serve` | `summary.json`, `serve.txt`, `serve_report.json`, `serve.mem.tsv`, `install.log`, `modules/` (empty store and HOME, delete it after the run), `gufo-version.txt`, `diagnose.json`, `decide-gpu.json`/`.err`, `first-request.json`, `ready.txt`, `serve.log`, `server-rss-end.txt`, `decide-nogpu.json`/`.err`, `env.txt` |

`summary.json` (schema `qwen3_guard.sized-summary.v1`) holds `exit_status` and `status` (`passed`, `skipped` for 77,
`refused` for 3 (serve), `failed`), `wall_seconds`, `time.max_rss_kib`, `memory.gtt_used_bytes_peak` and `_delta`, `memory.vram_used_bytes_peak`,
`test.gate_lines` (every PASS/FAIL line, with `gates_passed` and `gates_failed`), `test.numbers` (figures printed as
`name=value` or `name: value` on lines that mention ms, tok, diff, max, margin, gate, mem or gtt, copied as printed),
`test.skip_lines`, `no_usable_gpu_refusal`, and the test's own report under `report`. The serve summary adds `result`,
`install_rc`, `install_seconds`, `decide_rc`, `post_rc`, `ready_seconds`, `smoke_rc`, `nogpu_decide_rc` and
`server_vmhwm_kib`. The summary copies figures; read `<t>.txt` for what the gates were.
The payload exit status is the test's (0, 77 skipped, else its code); `sized-serve` exits 0, 1 (a step failed),
2 (bad argument or missing model directory) or 3 (refused: no usable GPU, nothing served).

### Exit 75 or 76 from the kit

- **75**: nothing ran. The lane was busy, the memory budget did not fit, or a preflight failed (the reason is the
  `PREFLIGHT REFUSED` or `REFUSED AFTER LOCK` line in `job.log`). If the line says llama-swap has a model loaded,
  production wins: wait (at most 15 minutes at a time), then run the same command again. `WAIT=3600` already queues
  for the lock; a second 75 for the same reason means retry later, not a different command.
- **76**: aborted while running (production loaded a model, memory fell, or STOP). A job the kit killed is not a
  failure of the code. Check STOP; if present, wait for the lane to reopen, then repeat the same step.
- Exit 124 from the payload's `timeout` (max_s reached): `summary.json` is still written for `sized-serve`; for the
  test payloads read `<t>.txt` and `<t>.mem.tsv`. Do not raise `max_s` above the table without writing the reason down.
- Never touch the production model server. amdgpu reset, ring timeout or page fault in `kernel.txt`: record it in
  the incident log, wait 5 minutes, retry once.

## 5. Proving a payload's paths without a GPU

Under `runtime-test` with no GPU option (no `/dev/kfd`, no `/dev/dri`) and the visibility variables empty, a payload
runs as far as the first device call and stops: the test payloads exit 77 (the stub or "no gfx1151 HIP device" skip),
`sized-serve` installs the module and then exits 3 with "no usable device" in `serve.txt`:

```sh
fleet-exec $HOST --cwd $W -- $RT -- env W=$W LIB=$LIB HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
  SIZE=4b bash --noprofile --norc $EXT/tools/hw/sized-gen.sh $W/$REPO.out/sized-gen
```

## 6. Request bodies

`python3 -I tools/eval/sized_smoke.py print` writes the bodies of the three providers (Gen prompt and response
moderation and a batch; Stream `classify` and a 3-push session `open`, `push1`..`push3`, `close`; SafeRL completion).
`... body --provider stream --name classify` prints one; `... run --url http://127.0.0.1:<port> --provider gen`
posts them in order. The same JSON goes to `gufo decide` on standard input.

## 7. Cleanup

Remove `modules/` from each serve output directory and the build tree of finished work
(`rm -rf -- "$B"`, never with a variable that might be empty). Keep `summary.json` and the logs as evidence.
