#!/usr/bin/env bash
# Source checks that need no build: registry review rules and repository
# hygiene. Run from the repository root: bash tools/dev/check.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
fail=0
bad() { echo "check: $*"; fail=1; }

# No process launching, downloads or build-time fetching in shipped code.
# Comment lines are skipped (the HIP donor's comments say "the memory system (...)").
if grep -rnE '\b(system|popen|execv|execl|execvp|fork|posix_spawn|dlopen)\s*\(' src |
   grep -vE '^[^:]+:[0-9]+:\s*(//|\*)'; then bad "process launching in src/"; fi
if grep -rnE 'getenv\s*\(' src; then bad "getenv in src/ (tests only)"; fi
if grep -rnE 'execute_process|FetchContent|file\s*\(\s*DOWNLOAD' extension.cmake; then
  bad "build-time process or download in extension.cmake"
fi
# Only the public extension surface: no header from gufo's own source tree
# (its top-level src/ directories, with or without the src/ prefix) and none
# from gufo/internal. This repository's own sources live under src/backbone,
# src/gen and src/stream, which the pattern does not name.
gufo_dirs='runtime|platform|serving|cli|models|families|formats|protocol|tooling|core|ext'
if grep -rnE "#include\s+[<\"]((src/)?($gufo_dirs)/|gufo/internal)" src tests; then
  bad "private gufo header included"
fi
# The template text is generated; it must match the extractor's header.
head -1 src/gen/template_text.hpp | grep -q 'The Qwen3Guard-Gen chat template text' ||
  bad "src/gen/template_text.hpp is not the generated file"
# Fixtures are frozen: MANIFEST.json hashes must match.
python3 -I - <<'PY' || fail=1
import hashlib, json, os, sys
root = "tests/fixtures/eval"
m = json.load(open(os.path.join(root, "MANIFEST.json")))
ok = True
for name, info in m["files"].items():
    h = hashlib.sha256(open(os.path.join(root, name), "rb").read()).hexdigest()
    if h != info["sha256"]:
        print(f"check: {name} changed since it was frozen"); ok = False
def prefix_hash(name, rows):
    with open(os.path.join(root, name), "rb") as f:
        return hashlib.sha256(b"".join(f.readlines()[:rows])).hexdigest()
# The Gen fixtures were made when stream.jsonl had its first 16 rows; the
# Stream rows added later (STREAM_MORE) are appended, so those 16 lines must
# still hash to what the Gen fixtures record.
GEN_STREAM_ROWS = 16
for fixture in ("tests/fixtures/gen/reference.json", "tests/fixtures/gen/render.json"):
    ref = json.load(open(fixture))
    for name, h in ref["inputs"].items():
        if name not in m["files"] or m["files"][name]["sha256"] == h:
            continue
        if name == "stream.jsonl" and prefix_hash(name, GEN_STREAM_ROWS) == h:
            continue
        print(f"check: {fixture} was made from another {name}"); ok = False
sref = "tests/fixtures/stream/reference.json"
if os.path.exists(sref):
    meta = json.load(open(os.path.join("tests/fixtures/stream", "MANIFEST.json")))
    for name, info in meta["files"].items():
        h = hashlib.sha256(open(os.path.join("tests/fixtures/stream", name), "rb").read()).hexdigest()
        if h != info["sha256"]:
            print(f"check: tests/fixtures/stream/{name} changed since it was captured"); ok = False
    if json.load(open(sref))["inputs"]["stream.jsonl"] != m["files"]["stream.jsonl"]["sha256"]:
        print("check: the Stream reference was made from another stream.jsonl"); ok = False
sys.exit(0 if ok else 1)
PY
exit $fail
