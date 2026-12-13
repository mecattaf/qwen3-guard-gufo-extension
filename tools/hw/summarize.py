#!/usr/bin/env python3
"""Write summary.json for a sized-* kit payload.

  summarize.py --out DIR --name NAME --model ID --rc N --wall SECONDS
               [--test NAME]... [--report FILE] [--set KEY=VALUE]...

Reads what the payload left in DIR: NAME.txt (the test's output), NAME.time.txt
(GNU time -v), NAME.mem.tsv (epoch, gtt bytes, vram bytes, rss kB samples) and
the report JSON the test wrote with --out. Standard library only; run with -I.

The device tests print PASS/FAIL/NOTE/SKIP lines and may print numbers as
`name=value` or `name: value`. Lines that are gates are copied as they are;
numbers are collected from lines that mention ms, tok, diff, max, margin or
gate, so a figure is never invented, only copied.
"""
import argparse
import json
import os
import re

NUM = re.compile(r"([A-Za-z_][\w.\-/]*)\s*[=:]\s*(-?\d+(?:\.\d+)?(?:[eE]-?\d+)?)\s*(ms|s|tok/s|GB|GiB|MiB|MB)?")
KEEP = re.compile(r"ms|tok|diff|max|margin|gate|mem|gtt", re.I)


def read(path):
    try:
        with open(path, errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def time_v(path):
    out = {}
    for line in read(path).splitlines():
        if "Maximum resident set size" in line:
            out["max_rss_kib"] = int(line.rsplit(":", 1)[1])
        elif "Elapsed (wall clock)" in line:
            out["elapsed"] = line.rsplit(": ", 1)[1].strip()
        elif "Exit status" in line:
            out["time_exit_status"] = int(line.rsplit(":", 1)[1])
    return out


def samples(path):
    gtt, vram, rss, n = [], [], [], 0
    for line in read(path).splitlines():
        p = line.split("\t")
        if len(p) < 4:
            continue
        n += 1
        for lst, v in ((gtt, p[1]), (vram, p[2]), (rss, p[3])):
            if v.strip().isdigit():
                lst.append(int(v))
    return {
        "samples": n,
        "gtt_used_bytes_min": min(gtt) if gtt else None,
        "gtt_used_bytes_peak": max(gtt) if gtt else None,
        "gtt_used_bytes_delta": (max(gtt) - min(gtt)) if gtt else None,
        "vram_used_bytes_peak": max(vram) if vram else None,
        "rss_kib_peak_sampled": max(rss) if rss else None,
    }


def parse_test(text):
    gates, notes, skips, nums = [], [], [], {}
    for line in text.splitlines():
        s = line.strip()
        if s.startswith(("PASS", "FAIL", "OK:", "FAILED:")):
            gates.append(s)
        elif s.startswith("NOTE"):
            notes.append(s)
        elif s.startswith("SKIP"):
            skips.append(s)
        if s.startswith(("PASS", "FAIL")) or KEEP.search(s):
            for m in NUM.finditer(s):
                key = m.group(1)
                nums.setdefault(key, []).append(
                    {"value": float(m.group(2)), "unit": m.group(3) or ""})
    return {
        "gate_lines": gates,
        "gates_passed": sum(1 for g in gates if g.startswith("PASS")),
        "gates_failed": sum(1 for g in gates if g.startswith(("FAIL", "FAILED"))),
        "note_lines": notes[:200],
        "skip_lines": skips,
        "numbers": nums,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--rc", type=int, required=True)
    ap.add_argument("--wall", type=float, default=0)
    ap.add_argument("--report")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    d = a.out
    text = read(os.path.join(d, a.name + ".txt"))
    status = "passed" if a.rc == 0 else "skipped" if a.rc == 77 else "failed"
    s = {
        "schema": "qwen3_guard.sized-summary.v1",
        "step": a.name,
        "model": a.model,
        "exit_status": a.rc,
        "status": status,
        "wall_seconds": a.wall,
        "time": time_v(os.path.join(d, a.name + ".time.txt")),
        "memory": samples(os.path.join(d, a.name + ".mem.tsv")),
        "test": parse_test(text),
        "no_usable_gpu_refusal": "no usable" in text,
    }
    for kv in a.set:
        k, _, v = kv.partition("=")
        try:
            s[k] = json.loads(v)
        except ValueError:
            s[k] = v
    rp = a.report or os.path.join(d, a.name + "_report.json")
    if os.path.exists(rp):
        try:
            s["report_file"] = os.path.basename(rp)
            s["report"] = json.load(open(rp))
        except ValueError:
            s["report_error"] = "report is not valid JSON"
    with open(os.path.join(d, "summary.json"), "w") as f:
        json.dump(s, f, indent=1)
    print(json.dumps({k: s[k] for k in ("step", "model", "exit_status", "status")}))


if __name__ == "__main__":
    main()
