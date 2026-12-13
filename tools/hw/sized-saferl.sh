#!/usr/bin/env bash
# Step sized-saferl: ctest qwen3_guard.hipx_saferl on Qwen3-4B-SafeRL. The
# SafeRL gate on 12 prompts (top-1 equal 12/12, greedy continuation identical
# on at least 10/12), tokens per second, GPU memory peak. Kit: max_s 900,
# need_GiB 16.
# $1 = kit output directory. Writes summary.json, hipx_saferl.txt,
# hipx_saferl_report.json, hipx_saferl.time.txt, hipx_saferl.mem.tsv, env.txt.
set -uo pipefail
. "$(dirname "$0")/common.sh"
sz_out "${1:-}"
ID=gufoext-qwen3-4b-saferl
sz_model "$ID"
sz_test_env
export GUFO_QWEN3_GUARD_SAFERL_MODEL=$M
sz_env
sz_run_test hipx_saferl "$T/qwen3_guard_hipx_saferl_test" --out "$OUT/hipx_saferl_report.json"
sz_summary hipx_saferl "$ID" --set 'ctest_name="qwen3_guard.hipx_saferl"'
sz_exit
