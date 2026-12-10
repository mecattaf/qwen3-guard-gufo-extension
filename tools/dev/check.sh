#!/usr/bin/env bash
# Source checks that need no build: registry review rules and repository
# hygiene. Run from the repository root: bash tools/dev/check.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
fail=0
bad() { echo "check: $*"; fail=1; }

# No process launching, downloads or build-time fetching in shipped code.
if grep -rnE '\b(system|popen|execv|execl|fork)\s*\(' src; then bad "process launching in src/"; fi
if grep -rnE 'getenv\s*\(' src; then bad "getenv in src/ (tests only)"; fi
if grep -rnE 'execute_process|FetchContent|file\s*\(\s*DOWNLOAD' extension.cmake; then
  bad "build-time process or download in extension.cmake"
fi
# Only the public extension surface.
if grep -rnE '#include\s+[<"](src/(runtime|platform|serving|cli)|gufo/internal)' src tests; then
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
ref = json.load(open("tests/fixtures/gen/reference.json"))
for name, h in ref["inputs"].items():
    if name in m["files"] and m["files"][name]["sha256"] != h:
        print(f"check: reference.json was made from another {name}"); ok = False
sys.exit(0 if ok else 1)
PY
exit $fail
