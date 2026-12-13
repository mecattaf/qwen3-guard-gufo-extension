#!/usr/bin/env bash
# Step sized-gen: ctest qwen3_guard.hipx_gen on Gen-<size>. The five Gen gates
# on the 48 reference conversations through Backend::kHip, ms per verdict
# (label only and with categories), the backend's Describe() and the GPU
# memory peak. Kit: max_s 900 / need_GiB 16 for 4b; max_s 1500 / need_GiB 28
# for 8b. Size from SIZE=4b|8b (the kit passes no arguments) or argument 2.
# $1 = kit output directory. Writes summary.json, hipx_gen.txt,
# hipx_gen_report.json, hipx_gen.time.txt, hipx_gen.mem.tsv, env.txt.
set -uo pipefail
. "$(dirname "$0")/common.sh"
sz_out "${1:-}"
sz_size "${2:-}"
ID=gufoext-qwen3guard-gen-$SZ
sz_model "$ID"
sz_test_env
export GUFO_QWEN3_GUARD_SIZED_GEN_MODEL=$M
sz_env
sz_run_test hipx_gen "$T/qwen3_guard_hipx_gen_test" --out "$OUT/hipx_gen_report.json"
sz_summary hipx_gen "$ID" --set 'ctest_name="qwen3_guard.hipx_gen"' --set "size=\"$SZ\""
sz_exit
