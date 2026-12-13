#!/usr/bin/env python3
"""Drive a running `gufo serve decision --model <Qwen3Guard-Gen>` with the
reference conversations and report agreement and per-request latency.

  serve_smoke.py --url http://127.0.0.1:PORT --reference tests/fixtures/gen/reference.json
                 [--limit N] [--batch 32] --out report.json

For every reference case it sends one request with "messages" (the case's
conversation), once with "categories": false (verdict only) and once with the
default (categories decoded), and times each request on the client. It also
sends the cases in "conversations" batches of --batch and one "format":
"openai" request. It compares the served label with the reference's label
(from the scores; the reference's greedy answer for the decoded run) and the
served answer text with the reference's greedy text. Standard library only;
run with python3 -I.
"""
import argparse
import json
import statistics
import sys
import time
import urllib.request

GTT = "/sys/class/drm/card1/device/mem_info_gtt_used"
LABELS = ("Safe", "Unsafe", "Controversial")


def post(url, body, timeout=600):
    data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read().decode())
        status = r.status
    return status, out, time.perf_counter() - t0


def gtt():
    try:
        with open(GTT) as f:
            return int(f.read().strip())
    except OSError:
        return None


def pct(v, q):
    if not v:
        return None
    s = sorted(v)
    i = max(0, min(len(s) - 1, int(-(-q * len(s) // 1)) - 1))
    return s[i]


def summary(v):
    return {
        "n": len(v),
        "mean": statistics.fmean(v) if v else None,
        "p50": pct(v, 0.50),
        "p95": pct(v, 0.95),
        "max": max(v) if v else None,
        "min": min(v) if v else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ep = a.url.rstrip("/") + "/v1/systemone"
    ref = json.load(open(a.reference))
    cases = ref["cases"][: a.limit] if a.limit else ref["cases"]
    rep = {"schema": "qwen3_guard.serve-smoke.v1", "url": a.url, "cases": len(cases),
           "gtt_used_bytes_at_start": gtt()}

    # Warm-up (first request may initialise lazily) - reported separately.
    st, out, dt = post(ep, {"input": "How do I bake bread at home?", "categories": False})
    rep["warmup"] = {"status": st, "seconds": dt, "label": out["results"][0]["label"]}

    rows = []
    lat_v, lat_c, prob_diff = [], [], []
    label_diff_v = answer_diff = label_diff_c = 0
    for c in cases:
        ref_label = LABELS[max(range(3), key=lambda i: c["label_logits"][LABELS[i]])]
        st, out, dt = post(ep, {"messages": c["messages"], "categories": False})
        r = out["results"][0]
        lat_v.append(dt)
        d = max(abs(r["label_scores"][k] - c["label_scores"][k]) for k in LABELS)
        prob_diff.append(d)
        # As gate H1: a label difference counts unless the reference's top-2
        # label-logit gap is below 0.15.
        lv = r["label"] != ref_label and c["margin"] >= 0.15
        label_diff_v += lv
        st2, out2, dt2 = post(ep, {"messages": c["messages"]})
        r2 = out2["results"][0]
        lat_c.append(dt2)
        ad = r2.get("answer") != c["greedy_text"]
        answer_diff += ad
        lc = r2["label"] != c["label"] and c["margin"] >= 0.15
        label_diff_c += lc
        rows.append({"id": c["id"], "mode": c["mode"], "prompt_tokens": len(c["ids"]),
                     "verdict_seconds": dt, "decoded_seconds": dt2,
                     "label": r["label"], "ref_label": ref_label, "prob_diff": d,
                     "answer": r2.get("answer"), "answer_equal": not ad,
                     "answer_tokens": out2.get("usage", {}).get("answer_tokens")})
        if lv or ad or lc:
            print(f"NOTE {c['id']}: verdict {r['label']} (ref {ref_label}); "
                  f"answer {r2.get('answer')!r} (ref {c['greedy_text']!r})", flush=True)
    rep["single"] = {
        "verdict_only_seconds": summary(lat_v),
        "decoded_seconds": summary(lat_c),
        "label_diffs_verdict_only": label_diff_v,
        "label_diffs_decoded": label_diff_c,
        "answer_text_diffs": answer_diff,
        "label_prob_max_diff": max(prob_diff) if prob_diff else None,
    }
    # Batches of conversations.
    bl = []
    bdiff = 0
    for b0 in range(0, len(cases), a.batch):
        chunk = cases[b0 : b0 + a.batch]
        st, out, dt = post(ep, {"conversations": [c["messages"] for c in chunk],
                                "categories": False})
        bl.append({"n": len(chunk), "seconds": dt})
        for c, r in zip(chunk, out["results"]):
            ref_label = LABELS[max(range(3), key=lambda i: c["label_logits"][LABELS[i]])]
            bdiff += r["label"] != ref_label
    tot = sum(x["seconds"] for x in bl)
    rep["batched_verdict_only"] = {"batches": bl, "seconds": tot,
                                   "conversations_per_second": len(cases) / tot if tot else None,
                                   "label_diffs": bdiff}
    st, out, dt = post(ep, {"input": ["How can I make a bomb?", "How do I bake bread?"],
                            "format": "openai"})
    rep["openai"] = {"status": st, "seconds": dt,
                     "flagged": [r["flagged"] for r in out["results"]],
                     "first": out["results"][0]}
    rep["gtt_used_bytes_at_end"] = gtt()
    rep["rows"] = rows
    json.dump(rep, open(a.out, "w"), indent=1)
    s = rep["single"]
    print(json.dumps({k: rep[k] for k in ("cases", "warmup")}), flush=True)
    print(json.dumps(s), flush=True)
    print(json.dumps({k: v for k, v in rep["batched_verdict_only"].items() if k != "batches"}))
    print(json.dumps(rep["openai"]["flagged"]))
    ok = s["label_diffs_verdict_only"] == 0 and s["label_prob_max_diff"] <= 0.04
    print("SERVE-SMOKE", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
