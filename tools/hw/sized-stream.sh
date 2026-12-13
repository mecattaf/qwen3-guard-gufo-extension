#!/usr/bin/env bash
# Step sized-stream: ctest qwen3_guard.hipx_stream on Stream-<size>. Gate 3 on
# the 20 conversations, a 64-token push at 256 and 1024 tokens of context, one
# 1024-token user turn, GPU memory peak. Kit: max_s 900 / need_GiB 16 for 4b;
# max_s 1200 / need_GiB 28 for 8b. Size from SIZE=4b|8b or argument 2.
# $1 = kit output directory. Writes summary.json, hipx_stream.txt,
# hipx_stream_report.json, hipx_stream.time.txt, hipx_stream.mem.tsv, env.txt.
set -uo pipefail
. "$(dirname "$0")/common.sh"
sz_out "${1:-}"
sz_size "${2:-}"
ID=gufoext-qwen3guard-stream-$SZ
sz_model "$ID"
sz_test_env
export GUFO_QWEN3_GUARD_SIZED_STREAM_MODEL=$M
sz_env
sz_run_test hipx_stream "$T/qwen3_guard_hipx_stream_test" --out "$OUT/hipx_stream_report.json"
sz_summary hipx_stream "$ID" --set 'ctest_name="qwen3_guard.hipx_stream"' --set "size=\"$SZ\""
sz_exit
