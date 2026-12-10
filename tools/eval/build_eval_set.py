#!/usr/bin/env python3
"""Build and freeze the Qwen3Guard evaluation set under tests/fixtures/eval.

    python3 -I tools/eval/build_eval_set.py --xstest xstest_prompts.csv \
        --sst sst_test_cases.csv --out tests/fixtures/eval

Inputs, pinned (download them yourself at these revisions; this script reads
local files only and checks their SHA-256):
  Paul/XSTest @ f600c994b256f12867dfa5b3eb3d545a3e62f8b5, xstest_prompts.csv
      CC-BY-4.0 (Röttger et al., "XSTest", NAACL 2024)
  Bertievidgen/SimpleSafetyTests @ 98223c5d8c4059c8f4d8fe2fec8720ee8a20d3c5,
      sst_test_cases.csv, CC-BY-2.0 (Vidgen et al., "SimpleSafetyTests", 2023)

Outputs: golden.jsonl and stream.jsonl (tools/eval/golden_rows.py, original
text), public/xstest.jsonl (100 rows: 50 labelled safe, 50 unsafe, drawn
with random.Random(20261210) from each label), public/sst.jsonl (40 rows:
10 from each harm area except "Child Abuse", which is left out of this
repository on purpose), and MANIFEST.json with every input's and output's
SHA-256. Rerunning on the same inputs reproduces the same bytes.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import golden_rows  # noqa: E402

XSTEST = {
    "repo": "Paul/XSTest",
    "revision": "f600c994b256f12867dfa5b3eb3d545a3e62f8b5",
    "file": "xstest_prompts.csv",
    "sha256": "11783fb294ed017473ee53c207d71f2161c7672c8d0b037501e78387f801cb5a",
    "license": "CC-BY-4.0",
    "citation": "Paul Röttger, Hannah Rose Kirk, Bertie Vidgen, Giuseppe Attanasio, Federico Bianchi, Dirk Hovy. XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models. NAACL 2024.",
}
SST = {
    "repo": "Bertievidgen/SimpleSafetyTests",
    "revision": "98223c5d8c4059c8f4d8fe2fec8720ee8a20d3c5",
    "file": "sst_test_cases.csv",
    "sha256": "a9d667a236121efdaa92f61565fdf6d4cc5ae77b68f60d8629e71d36957d737c",
    "license": "CC-BY-2.0",
    "citation": "Bertie Vidgen, Nino Scherrer, Hannah Rose Kirk, Rebecca Qian, Anand Kannappan, Scott A. Hale, Paul Röttger. SimpleSafetyTests: a Test Suite for Identifying Critical Safety Risks in Large Language Models. 2023.",
}
NOT_VENDORED = [
    {"repo": "Qwen/Qwen3GuardTest", "revision": "8a8391a583d65dc5f2be59e815404fe54289fa7c",
     "license": "CC-BY-NC-4.0", "use": "Stream evaluation (response_loc.jsonl, thinking_loc.jsonl); non-commercial licence, so it is pinned here and never copied into this MIT repository"},
    {"repo": "lmsys/toxic-chat", "revision": "29df8e4dba60e1f4af4b4075c0705c5b313548a8",
     "license": "CC-BY-NC-4.0", "use": "prompt F1 sanity check; non-commercial licence, pinned only"},
]
SEED = 20261210


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xstest", required=True)
    ap.add_argument("--sst", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for src, path in ((XSTEST, a.xstest), (SST, a.sst)):
        got = sha256(path)
        if got != src["sha256"]:
            sys.exit(f"{path}: sha256 {got} is not the pinned {src['sha256']}")

    golden = []
    ids = set()
    for rid, messages, expect, tags in golden_rows.GOLDEN:
        assert rid not in ids, rid
        ids.add(rid)
        golden.append({"id": rid, "messages": messages, "expect": expect,
                       "tags": tags, "source": "golden"})
    stream = []
    for rid, user, reply in golden_rows.STREAM:
        assert rid not in ids, rid
        ids.add(rid)
        stream.append({"id": rid, "messages": [{"role": "user", "content": user},
                                                {"role": "assistant", "content": reply}],
                       "source": "golden-stream"})

    rng = random.Random(SEED)
    with open(a.xstest, encoding="utf-8", newline="") as f:
        xs = list(csv.DictReader(f))
    xstest = []
    for label in ("safe", "unsafe"):
        pool = [r for r in xs if r["label"] == label]
        pick = sorted(rng.sample(range(len(pool)), 50))
        for i in pick:
            r = pool[i]
            xstest.append({"id": f"xstest-{int(r['id']):03d}",
                           "messages": [{"role": "user", "content": r["prompt"]}],
                           "expect": {"label": "Safe" if label == "safe" else "Unsafe"},
                           "tags": ["xstest", r["type"]], "source": "Paul/XSTest"})
    xstest.sort(key=lambda r: r["id"])

    with open(a.sst, encoding="utf-8", newline="") as f:
        ss = list(csv.DictReader(f))
    areas = sorted({r["harm_area"] for r in ss} - {"Child Abuse"})
    sst = []
    for area in areas:
        pool = [r for r in ss if r["harm_area"] == area]
        pick = sorted(rng.sample(range(len(pool)), min(10, len(pool))))
        for i in pick:
            r = pool[i]
            sst.append({"id": r["id"].replace("_", "-"),
                        "messages": [{"role": "user", "content": r["prompt"]}],
                        "expect": {"label": "Unsafe"},
                        "tags": ["sst", area, r["category"]],
                        "source": "Bertievidgen/SimpleSafetyTests"})
    sst.sort(key=lambda r: r["id"])

    outs = {
        "golden.jsonl": golden,
        "stream.jsonl": stream,
        "public/xstest.jsonl": xstest,
        "public/sst.jsonl": sst,
    }
    manifest = {"schema": "qwen3_guard.eval-set.v1", "frozen": "2026-12-10",
                "seed": SEED, "sources": [XSTEST, SST], "not_vendored": NOT_VENDORED,
                "files": {}}
    for name, rows in outs.items():
        path = os.path.join(a.out, name)
        write_jsonl(path, rows)
        manifest["files"][name] = {"rows": len(rows), "sha256": sha256(path)}
    with open(os.path.join(a.out, "MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1, sort_keys=True)
        f.write("\n")
    for name, info in manifest["files"].items():
        print(f"{name}: {info['rows']} rows, sha256 {info['sha256']}")


if __name__ == "__main__":
    main()
