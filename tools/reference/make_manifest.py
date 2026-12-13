#!/usr/bin/env python3
"""Write MANIFEST.json next to a captured sizes reference.json.

    python3 -I tools/reference/make_manifest.py --dir tests/fixtures/sizes/gen-4b \
        --kind gen --model-id gufoext-qwen3guard-gen-4b --repo Qwen/Qwen3Guard-Gen-4B \
        --revision SHA --kit-out compute-host-kit-out-dir --ids-file tests/fixtures/sizes/gen-ids.txt
"""
import argparse
import hashlib
import json
import os

TOOLS = {"gen": "gen_reference.py", "stream": "stream_reference.py", "saferl": "saferl_reference.py"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--kind", required=True, choices=sorted(TOOLS))
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--kit-out", required=True)
    ap.add_argument("--ids-file", default="")
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    ref_path = os.path.join(a.dir, "reference.json")
    with open(ref_path, encoding="utf-8") as f:
        ref = json.load(f)
    tool = os.path.join(here, TOOLS[a.kind])
    m = {"schema": "qwen3_guard.sizes-reference-manifest.v1", "kind": a.kind,
         "model": {"library_id": a.model_id, "repo": a.repo, "revision": a.revision},
         "tool": {"path": "tools/reference/" + TOOLS[a.kind], "sha256": sha256(tool)},
         "transformers": ref["env"]["transformers"], "torch": ref["env"]["torch"],
         "python": ref["env"]["python"], "threads": ref["env"]["threads"],
         "precision": ref.get("precision", ""), "kit_output_dir": a.kit_out,
         "reference_json": {"sha256": sha256(ref_path), "bytes": os.path.getsize(ref_path),
                            "cases": len(ref["cases"]),
                            "seconds_total": ref.get("seconds_total")}}
    if a.ids_file:
        m["ids_file"] = {"path": a.ids_file, "sha256": sha256(a.ids_file)}
        with open(a.ids_file, encoding="utf-8") as f:
            want = [l.strip() for l in f if l.strip()]
        m["covers_ids_file"] = [c["id"] for c in ref["cases"]] == want
    if a.kind == "stream":
        m["code_files"] = {k: v for k, v in ref["model_files"].items() if k.endswith(".py")}
    with open(os.path.join(a.dir, "MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump(m, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
