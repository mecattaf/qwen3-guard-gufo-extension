#!/usr/bin/env bash
# Step sized-serve: the installed module of one model, end to end.
#   1. `gufo extension install` of the staged checkout with the v0.41.0 SDK
#      into an empty store and HOME under $1/modules (compiles the module).
#   2. one `gufo decide` request on the GPU default (no --guard-backend).
#   3. `gufo serve decision` on a loopback port, one POST /v1/systemone, then
#      the whole request set of tools/eval/sized_smoke.py for the provider.
#   4. with the GPU hidden the same decide must be refused (it must fail).
# GPU memory (gtt, vram) and the server's RSS are sampled every 0.5 s.
# Model from MODEL_ID (the kit passes no arguments) or argument 2: one of
#   qwen3guard-gen-4b  qwen3guard-gen-8b  qwen3guard-stream-4b
#   qwen3guard-stream-8b  qwen3-4b-saferl
# Kit: max_s 600, need_GiB 16 for the 4B models, 28 for the 8B ones.
# Exit: 0 all steps passed, 1 a step failed, 2 bad argument or missing model,
# 3 refused for lack of a usable GPU (nothing was served).
# $1 = kit output directory. Writes summary.json, serve.txt,
# serve_report.json, serve.mem.tsv, install.log, decide-gpu.{json,err},
# decide-nogpu.{json,err}, serve.log, ready.txt, server-rss-end.txt, env.txt.
set -uo pipefail
. "$(dirname "$0")/common.sh"
sz_out "${1:-}"
MODEL_ID=${2:-${MODEL_ID:-}}
case "$MODEL_ID" in
  qwen3guard-gen-4b)    ID=gufoext-qwen3guard-gen-4b;    PROV=gen;;
  qwen3guard-gen-8b)    ID=gufoext-qwen3guard-gen-8b;    PROV=gen;;
  qwen3guard-stream-4b) ID=gufoext-qwen3guard-stream-4b; PROV=stream;;
  qwen3guard-stream-8b) ID=gufoext-qwen3guard-stream-8b; PROV=stream;;
  qwen3-4b-saferl)      ID=gufoext-qwen3-4b-saferl;      PROV=saferl;;
  *) echo "MODEL_ID (or argument 2) must be a served model id, got '$MODEL_ID'" >&2; exit 2;;
esac
sz_model "$ID"
PORT=${PORT:-18111}
URL=http://127.0.0.1:$PORT
SMOKE=$EXT/tools/eval/sized_smoke.py
FIRST=$("$PY" -I "$SMOKE" body --provider "$PROV" --name "$(case $PROV in gen) echo prompt;; stream) echo classify;; saferl) echo completion;; esac)")
sz_env
MOD=$OUT/modules
mkdir -p "$MOD/home" "$MOD/store"
SP=
FIN=
finish() { # status rc: write the summary once and leave
  [ -n "$FIN" ] && return; FIN=1
  [ -n "$SP" ] && { kill "$SP" 2>/dev/null; wait "$SP" 2>/dev/null; }
  sz_sample_stop
  RC=$2; WALL=$(awk -v a="$T0" -v b="$(date +%s.%N)" 'BEGIN{printf "%.2f", b-a}')
  sz_summary serve "$MODEL_ID" --set "result=\"$1\"" --set "provider=\"$PROV\"" \
    --set "install_rc=${INSTALL_RC:-null}" --set "install_seconds=${INSTALL_S:-null}" \
    --set "decide_rc=${DECIDE_RC:-null}" --set "post_rc=${POST_RC:-null}" \
    --set "ready_seconds=${READY_S:-null}" --set "smoke_rc=${SMOKE_RC:-null}" \
    --set "nogpu_decide_rc=${NOGPU_RC:-null}" --set "server_vmhwm_kib=${HWM:-null}"
  exit "$RC"
}
T0=$(date +%s.%N)
trap 'finish "terminated by the kit timeout" 124' TERM INT
: > "$OUT/serve.txt"
sz_sample "$OUT/serve.mem.tsv"

# 1. install
t=$(date +%s.%N)
env HOME="$MOD/home" GUFO_SDK_DIR="$SDK" GUFO_EXTENSIONS_DIR="$MOD/store" \
  CMAKE_BUILD_PARALLEL_LEVEL=16 "$GUFO" extension install "$EXT" --yes > "$OUT/install.log" 2>&1
INSTALL_RC=$?
INSTALL_S=$(awk -v a="$t" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}')
echo "install rc=$INSTALL_RC in ${INSTALL_S}s" >> "$OUT/serve.txt"
[ "$INSTALL_RC" = 0 ] || finish "install failed" 1
export HOME=$MOD/home GUFO_EXTENSIONS_DIR=$MOD/store
"$GUFO" --version > "$OUT/gufo-version.txt" 2>&1
"$GUFO" diagnose --section extensions --json > "$OUT/diagnose.json" 2> "$OUT/diagnose.err"

# 2. decide on the GPU default
printf '%s' "$FIRST" | "$GUFO" decide --model "$M" > "$OUT/decide-gpu.json" 2> "$OUT/decide-gpu.err"
DECIDE_RC=$?
echo "decide rc=$DECIDE_RC" >> "$OUT/serve.txt"
if [ "$DECIDE_RC" != 0 ]; then
  cat "$OUT/decide-gpu.err" >> "$OUT/serve.txt"
  if grep -qi 'no usable' "$OUT/decide-gpu.err"; then
    echo "REFUSED no usable GPU: nothing served" >> "$OUT/serve.txt"
    finish "refused: no usable GPU" 3
  fi
  finish "decide failed" 1
fi

# 3. serve
"$GUFO" serve decision --model "$M" --host 127.0.0.1 --port "$PORT" > "$OUT/serve.log" 2>&1 &
SP=$!
t=$(date +%s.%N)
ready=0
for i in $(seq 300); do
  if "$CURL" -fsS --max-time 120 -d "$FIRST" "$URL/v1/systemone" > "$OUT/first-request.json" 2>/dev/null; then ready=1; break; fi
  kill -0 "$SP" 2>/dev/null || break
  sleep 1
done
READY_S=$(awk -v a="$t" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}')
echo "ready=$ready after ${READY_S}s" > "$OUT/ready.txt"
grep -E 'VmRSS|VmHWM' "/proc/$SP/status" >> "$OUT/ready.txt" 2>&1
POST_RC=$([ "$ready" = 1 ] && echo 0 || echo 1)
echo "post /v1/systemone rc=$POST_RC" >> "$OUT/serve.txt"
[ "$ready" = 1 ] || finish "server not ready" 1
# sample the server's RSS from here on
sz_sample_stop
sz_sample "$OUT/serve.mem.tsv" "$SP"
timeout --signal=TERM 300 "$PY" -I "$SMOKE" run --url "$URL" --provider "$PROV" \
  --out "$OUT/serve_report.json" >> "$OUT/serve.txt" 2>&1
SMOKE_RC=$?
echo "sized_smoke rc=$SMOKE_RC" >> "$OUT/serve.txt"
HWM=$(awk '/^VmHWM:/{print $2}' "/proc/$SP/status" 2>/dev/null)
grep -E 'VmRSS|VmHWM' "/proc/$SP/status" > "$OUT/server-rss-end.txt" 2>&1
kill "$SP" 2>/dev/null; wait "$SP" 2>/dev/null; SP=

# 4. no silent CPU fallback: with the GPU hidden decide must fail.
printf '%s' "$FIRST" | env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 \
  "$GUFO" decide --model "$M" > "$OUT/decide-nogpu.json" 2> "$OUT/decide-nogpu.err"
NOGPU_RC=$?
echo "decide without GPU rc=$NOGPU_RC (nonzero expected)" >> "$OUT/serve.txt"
[ "$SMOKE_RC" = 0 ] && [ "$NOGPU_RC" != 0 ] && finish "passed" 0
finish "a step failed (see serve.txt)" 1
