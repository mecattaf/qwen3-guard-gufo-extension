#!/usr/bin/env bash
# Shared setup of the sized-* kit payloads (sourced, never run). A payload is
# started by the kit as `bash <payload> <out-dir>`, so its arguments arrive as
# environment variables: SIZE (4b|8b) for sized-gen and sized-stream, and
# MODEL_ID for sized-serve. A second positional argument is accepted too.
#
# Require an explicit weights root. A payload changes directory to its
# output before reading checkpoints, so relative roots are ambiguous.
LIB=${LIB:-${GUFO_QWEN3_GUARD_LIBRARY:-}}
case "$LIB" in
  /*) ;;
  *) echo "set LIB or GUFO_QWEN3_GUARD_LIBRARY to an absolute weights directory" >&2; exit 2 ;;
esac
# Keep the original kit layout when W is set. Otherwise use this checkout
# and PATH. EXT, B, PY and the tool names can be overridden individually.
if [ -n "${W:-}" ]; then
  EXT=${EXT:-$W/qwen3-guard-sizes}
  PY=${PY:-$W/venv/python/bin/python3}
fi
EXT=${EXT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
B=${B:-$EXT.build}
T=$B/extensions/build/qwen3_guard/build
PY=${PY:-python3}
TIME=${TIME:-time}
CURL=${CURL:-curl}
GUFO=${GUFO:-gufo}
if [ -n "${SDK:-}" ]; then
  export GUFO_SDK_DIR="$SDK"
fi
HW=$EXT/tools/hw

# The drm card that has the GTT counters (card1 on the target host).
if [ -z "${CARD:-}" ]; then
  CARD=/sys/class/drm/card1/device
  for c in /sys/class/drm/card*/device; do
    [ -r "$c/mem_info_gtt_used" ] && { CARD=$c; break; }
  done
fi

# sz_out DIR: create and enter the kit output directory.
sz_out() {
  OUT=${1:?kit output directory as the first argument}
  mkdir -p "$OUT" && cd "$OUT" || exit 1
  OUT=$PWD
}

# sz_model ID: the Library directory of a weights id, or exit 2.
sz_model() {
  M=$LIB/$1
  [ -d "$M" ] || { echo "model directory $M is missing" | tee "$OUT/error.txt"; exit 2; }
}

# sz_env: facts about the run, written to env.txt.
sz_env() {
  {
    echo "date $(date -u +%FT%TZ) host $(hostname) kernel $(uname -r)"
    echo "staged head $(cat "$EXT.staged-head.txt" 2>/dev/null)"
    echo "ext $EXT build $B"
    echo "visible HIP=[${HIP_VISIBLE_DEVICES-unset}] ROCR=[${ROCR_VISIBLE_DEVICES-unset}] CUDA=[${CUDA_VISIBLE_DEVICES-unset}]"
    echo "devices: kfd=[$(ls /dev/kfd 2>/dev/null)] dri=[$(ls /dev/dri 2>/dev/null)]"
    echo "load $(cut -d' ' -f1-3 /proc/loadavg)"
    echo "gtt_used_before $(cat "$CARD/mem_info_gtt_used" 2>/dev/null) vram_used_before $(cat "$CARD/mem_info_vram_used" 2>/dev/null)"
  } > "$OUT/env.txt" 2>&1
}

# sz_sample FILE [PID]: background sampler, one tab-separated row per 0.5 s:
# epoch, gtt_used bytes, vram_used bytes, VmRSS kB of PID (empty without PID).
# Prints the sampler's pid in SAMPLER; stop it with sz_sample_stop.
sz_sample() {
  local file=$1 pid=${2:-}
  : > "$file"
  (
    while :; do
      printf '%s\t%s\t%s\t%s\n' "$(date +%s.%N)" \
        "$(cat "$CARD/mem_info_gtt_used" 2>/dev/null)" \
        "$(cat "$CARD/mem_info_vram_used" 2>/dev/null)" \
        "$([ -n "$pid" ] && awk '/^VmRSS:/{print $2}' "/proc/$pid/status" 2>/dev/null)"
      sleep 0.5
    done
  ) >> "$file" 2>/dev/null &
  SAMPLER=$!
}
sz_sample_stop() {
  [ -n "${SAMPLER:-}" ] && { kill "$SAMPLER" 2>/dev/null; wait "$SAMPLER" 2>/dev/null; }
  SAMPLER=
}

# sz_run_test NAME BINARY [ARGS...]: run one device test binary under time -v,
# stdout and stderr to $OUT/NAME.txt, memory samples to $OUT/NAME.mem.tsv, and
# the exit status in RC. The sampler reads the GPU counters (and the test's
# RSS comes from time -v). Returns 0 whatever the test returned.
sz_run_test() {
  local name=$1; shift
  [ -x "$1" ] || { echo "test binary $1 is missing" | tee "$OUT/$name.txt"; RC=2; WALL=0; return 0; }
  sz_sample "$OUT/$name.mem.tsv"
  local t0 t1
  t0=$(date +%s.%N)
  "$TIME" -v -o "$OUT/$name.time.txt" "$@" > "$OUT/$name.txt" 2>&1
  RC=$?
  t1=$(date +%s.%N)
  sz_sample_stop
  WALL=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.2f", b-a}')
  echo "rc=$RC" >> "$OUT/$name.txt"
  echo "gtt_used_after $(cat "$CARD/mem_info_gtt_used" 2>/dev/null)" >> "$OUT/env.txt"
}

# sz_summary NAME MODEL_ID [KEY=VALUE ...]: write $OUT/summary.json from the
# files sz_run_test left behind (rc, wall seconds, gate lines, ms figures, peak
# GPU memory and RSS, the test's own --out report).
sz_summary() {
  local name=$1 model=$2; shift 2
  "$PY" -I "$HW/summarize.py" --out "$OUT" --name "$name" --model "$model" \
    --rc "${RC:-1}" --wall "${WALL:-0}" "$@" || echo "summarize failed" >> "$OUT/error.txt"
}

# sz_size ARG: the size from the argument or $SIZE, validated (4b or 8b).
sz_size() {
  SZ=${1:-${SIZE:-}}
  case "$SZ" in 4b|8b) ;; *) echo "size must be 4b or 8b (argument 2 or SIZE), got '$SZ'" >&2; exit 2;; esac
}

# The test variables of plan section 1.3. Fixtures are picked by the checkpoint.
sz_test_env() {
  export HF_HUB_OFFLINE=1
  export GUFO_QWEN3_GUARD_SIZED_GEN_MODEL=${GUFO_QWEN3_GUARD_SIZED_GEN_MODEL:-}
  export GUFO_QWEN3_GUARD_SIZED_STREAM_MODEL=${GUFO_QWEN3_GUARD_SIZED_STREAM_MODEL:-}
  export GUFO_QWEN3_GUARD_SAFERL_MODEL=${GUFO_QWEN3_GUARD_SAFERL_MODEL:-}
}

# Exit status of a payload from a test's: 0 pass, 77 skip, else the code.
sz_exit() { exit "${RC:-1}"; }
