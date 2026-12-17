#!/usr/bin/env bash
# CPU-only kit payload: one FP32 reference capture of the sized models.
# Launched through the kit's CPU lane (see docs/RECIPES.md and tools/reference/README):
#   env W=<work-root> LIB=<weights-root> LANE=cpu WAIT=3600 KIND=<gen|stream|saferl> MODEL_ID=<library id> REVISION=<sha> \
#       bash gpu_job.sh <step> this-script <max_s> <need_GiB>
# $1 = kit output directory. Results land in $1/ref/reference.json and are copied to
# $REF_DEST (default: <stage>.ref/$KIND-$SIZE). No GPU or NPU is opened.
set -u
OUT=$1
W=${W:?set W to the kit work root}
LIB=${LIB:-${GUFO_QWEN3_GUARD_LIBRARY:?set LIB or GUFO_QWEN3_GUARD_LIBRARY to the weights root}}
EXT=${EXT:-$W/qwen3-guard-sizes-refs}
KIND=${KIND:?KIND}
MODEL_ID=${MODEL_ID:?MODEL_ID}
MODEL=$LIB/$MODEL_ID
THREADS=${THREADS:-16}
case "$KIND" in
  gen)    PY=$W/venv/python/bin/python3;     SCRIPT=gen_reference.py
          ARGS=(--eval "$EXT/tests/fixtures/eval" --ids-file "$EXT/tests/fixtures/sizes/gen-ids.txt");;
  stream) PY=$W/venv/python-tf4/bin/python3; SCRIPT=stream_reference.py
          ARGS=(--eval "$EXT/tests/fixtures/eval" --ids-file "$EXT/tests/fixtures/sizes/stream-ids.txt"
                --revision "${REVISION:-}" --skip-weight-hash);;
  saferl) PY=$W/venv/python/bin/python3;     SCRIPT=saferl_reference.py
          ARGS=(--prompts "$EXT/tools/reference/saferl_prompts.jsonl" --max-new 48);;
  *) echo "bad KIND $KIND"; exit 2;;
esac
mkdir -p "$OUT/ref" "$W/qwen3-guard-sizes-refs.hf-home"
{
  echo "date $(date -u +%FT%TZ) host $(hostname) kernel $(uname -r)"
  echo "kind $KIND model $MODEL_ID revision ${REVISION:-}"
  echo "tool $(sha256sum "$EXT/tools/reference/$SCRIPT")"
  echo "staged head $(cat "$EXT/staged-head.txt" 2>/dev/null)"
} > "$OUT/env.txt"
env -u HF_TOKEN HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$W/qwen3-guard-sizes-refs.hf-home \
  TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=$THREADS \
  nice -n 10 "$PY" -I -c '
import resource, runpy, sys, time
script, rest = sys.argv[1], sys.argv[2:]
sys.argv = [script] + rest
start = time.time()
rc = 0
try:
    runpy.run_path(script, run_name="__main__")
except SystemExit as exit_:
    rc = exit_.code or 0
finally:
    print(f"wall {time.time() - start:.1f} s, max RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576:.2f} GiB", flush=True)
sys.exit(rc)
' "$EXT/tools/reference/$SCRIPT" --model "$MODEL" --out "$OUT/ref" --threads "$THREADS" "${ARGS[@]}" \
  > "$OUT/capture.log" 2>&1
rc=$?
echo "capture rc=$rc" >> "$OUT/capture.log"
if [ "$rc" = 0 ] && [ -n "${REF_DEST:-}" ]; then
  mkdir -p "$REF_DEST" && cp "$OUT/ref/"*.json "$REF_DEST/"
fi
exit $rc
