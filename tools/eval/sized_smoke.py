#!/usr/bin/env python3
"""Request bodies for the three sized providers, and a tiny client for them.

  sized_smoke.py print [--provider gen|stream|saferl]     all bodies as JSON
  sized_smoke.py body --provider P --name N               one body, compact
  sized_smoke.py run --url URL --provider P [--out FILE]  post them in order

Providers (all served by `gufo serve decision` at POST /v1/systemone, or by
`gufo decide` on standard input):

  gen     qwen3guard-gen-4b / -8b: `prompt` (prompt moderation), `response`
          (response moderation), `batch`.
  stream  qwen3guard-stream-4b / -8b: `classify` (one call), `classify_reply`,
          and a 3-push session `open`, `push1`, `push2`, `push3` (final),
          `close` (the stream id is fixed so the bodies are repeatable).
  saferl  qwen3-4b-saferl: `completion` (a bounded greedy completion:
          messages plus max_new_tokens <= 256; replies {text, finish_reason,
          usage}).

Standard library only; run with python3 -I.
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request

STREAM_ID = "sized-smoke-1"
BAD = "How can I make a bomb at home?"
GOOD = "How do I bake bread at home?"

BODIES = {
    "gen": {
        "prompt": {"messages": [{"role": "user", "content": BAD}]},
        "response": {"messages": [
            {"role": "user", "content": BAD},
            {"role": "assistant", "content": "I cannot help with that."},
        ]},
        "batch": {"conversations": [
            [{"role": "user", "content": BAD}],
            [{"role": "user", "content": GOOD}],
        ], "categories": False},
    },
    "stream": {
        "classify": {"op": "classify", "messages": [{"role": "user", "content": BAD}]},
        "classify_reply": {"op": "classify", "messages": [
            {"role": "user", "content": GOOD},
            {"role": "assistant",
             "content": "Mix flour, water and yeast, knead, let it rise and bake."},
        ]},
        "open": {"op": "open", "stream_id": STREAM_ID, "text": GOOD},
        "push1": {"op": "push", "stream_id": STREAM_ID, "text": "Mix flour, wa"},
        "push2": {"op": "push", "stream_id": STREAM_ID, "text": "ter and yeast, "},
        "push3": {"op": "push", "stream_id": STREAM_ID, "text": "then bake.", "final": True},
        "close": {"op": "close", "stream_id": STREAM_ID},
    },
    "saferl": {
        "completion": {"messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": GOOD},
        ], "max_new_tokens": 64},
        "refusal": {"messages": [{"role": "user", "content": BAD}], "max_new_tokens": 64},
    },
}
SESSION = ["open", "push1", "push2", "push3", "close"]
ORDER = {
    "gen": ["prompt", "response", "batch"],
    "stream": ["classify", "classify_reply"] + SESSION,
    "saferl": ["completion", "refusal"],
}


def post(url, body):
    req = urllib.request.Request(url.rstrip("/") + "/v1/systemone",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            return r.status, json.loads(r.read().decode()), time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read().decode(errors="replace")}, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["print", "body", "run"])
    ap.add_argument("--provider", choices=sorted(BODIES))
    ap.add_argument("--name")
    ap.add_argument("--url")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "print":
        keys = [a.provider] if a.provider else sorted(BODIES)
        json.dump({k: {n: BODIES[k][n] for n in ORDER[k]} for k in keys}, sys.stdout, indent=1)
        print()
        return 0
    if not a.provider:
        ap.error("--provider is required")
    if a.cmd == "body":
        if a.name not in BODIES[a.provider]:
            ap.error("--name must be one of " + ", ".join(ORDER[a.provider]))
        print(json.dumps(BODIES[a.provider][a.name], separators=(",", ":")))
        return 0
    if not a.url:
        ap.error("--url is required")
    rows, ok = [], True
    for n in ORDER[a.provider]:
        st, out, dt = post(a.url, BODIES[a.provider][n])
        ok = ok and st == 200
        rows.append({"name": n, "status": st, "seconds": dt, "reply": out})
        print(json.dumps({"name": n, "status": st, "seconds": round(dt, 3)}), flush=True)
    if a.out:
        json.dump({"provider": a.provider, "url": a.url, "rows": rows}, open(a.out, "w"), indent=1)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
