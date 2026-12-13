#!/usr/bin/env bash
# Step sized-equiv: ctest qwen3_guard.hipx_equiv, run directly. The sized
# engine (hipx) against the 0.6B engine on Gen-0.6B, 8 prompts: hidden rows
# max abs diff <= 2e-2, label logits <= 5e-2, same argmax. First device run of
# the new kernels; small on purpose. Kit: max_s 600, need_GiB 8.
# $1 = kit output directory. Writes summary.json, hipx_equiv.txt,
# hipx_equiv_report.json, hipx_equiv.time.txt, hipx_equiv.mem.tsv, env.txt.
set -uo pipefail
. "$(dirname "$0")/common.sh"
sz_out "${1:-}"
ID=gufoext-qwen3guard-gen-0.6b
sz_model "$ID"
sz_test_env
export GUFO_QWEN3_GUARD_SIZED_GEN_MODEL=$M GUFO_QWEN3_GUARD_GEN_MODEL=$M
sz_env
sz_run_test hipx_equiv "$T/qwen3_guard_hipx_equiv_test" --out "$OUT/hipx_equiv_report.json"
sz_summary hipx_equiv "$ID" --set 'ctest_name="qwen3_guard.hipx_equiv"'
sz_exit
