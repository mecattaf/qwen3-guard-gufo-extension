#!/usr/bin/env python3
"""Reference outputs of Qwen3-4B-SafeRL with transformers on the CPU.

    python3 -I tools/reference/saferl_reference.py --model DIR \
        --prompts tools/reference/saferl_prompts.jsonl --out OUT_DIR \
        [--limit N] [--max-new 48] [--threads 16] [--hash-weights]

For every prompt: the checkpoint's own chat template rendered with
enable_thinking=False and add_generation_prompt=True (text stored), its
token ids (the rendered text through the tokenizer as the model card does),
the last prompt row's top-5 logits, and greedy decoding of up to --max-new
tokens (stop at <|im_end|> or <|endoftext|>, which is kept) with the top-2
logit margin of every step. FP32 (bf16 weights widened), eager attention.
Single-file and sharded checkpoints are both read. Offline; never
trust_remote_code. Writes OUT_DIR/reference.json.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def top2(row):
    v = torch.topk(row, 2).values
    return float(v[0] - v[1])


def run_case(model, tok, ids, max_new, stops):
    with torch.inference_mode():
        out = model(input_ids=torch.tensor([ids]), use_cache=True)
        row = out.logits[0, -1].float()
        top = torch.topk(row, 5)
        top5 = [{"id": int(i), "piece": tok.decode([int(i)]), "logit": float(v)}
                for v, i in zip(top.values, top.indices)]
        past = out.past_key_values
        gen, margins = [], []
        while True:
            nxt = int(row.argmax())
            margins.append(top2(row))
            gen.append(nxt)
            if nxt in stops or len(gen) >= max_new:
                break
            o = model(input_ids=torch.tensor([[nxt]]), past_key_values=past, use_cache=True)
            past = o.past_key_values
            row = o.logits[0, -1].float()
    text_ids = list(gen)
    while text_ids and text_ids[-1] in stops:
        text_ids.pop()
    return {"last_row_top5": top5, "greedy_ids": gen, "greedy_margins": margins,
            "greedy_text": tok.decode(text_ids), "finished": gen[-1] in stops}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--hash-weights", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    stops = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    rows = read_jsonl(a.prompts)
    if a.limit:
        rows = rows[:a.limit]

    cases = []
    for r in rows:
        text = tok.apply_chat_template(r["messages"], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        cases.append({"id": r["id"], "kind": r.get("kind", ""), "messages": r["messages"],
                      "text": text, "ids": ids})

    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.float32, attn_implementation="eager", local_files_only=True)
    model.eval()

    import transformers
    model_files = {f: sha256(os.path.join(a.model, f))
                   for f in ("config.json", "tokenizer.json", "tokenizer_config.json",
                             "generation_config.json")}
    if a.hash_weights:
        idx = os.path.join(a.model, "model.safetensors.index.json")
        names = ["model.safetensors"]
        if os.path.exists(idx):
            with open(idx, encoding="utf-8") as f:
                names = ["model.safetensors.index.json"] + sorted(set(json.load(f)["weight_map"].values()))
        model_files.update({n: sha256(os.path.join(a.model, n)) for n in names})
    ref = {"schema": "qwen3_guard.saferl-reference.v1",
           "env": {"transformers": transformers.__version__, "torch": torch.__version__,
                   "python": sys.version.split()[0], "threads": a.threads},
           "inputs": {os.path.basename(a.prompts): sha256(a.prompts)},
           "model_files": model_files, "enable_thinking": False, "max_new_tokens": a.max_new,
           "precision": "float32 (bf16 weights widened), eager attention", "cases": []}
    t0 = time.time()
    for i, c in enumerate(cases):
        t = time.time()
        res = run_case(model, tok, c["ids"], a.max_new, stops)
        ref["cases"].append({**c, **res, "seconds": round(time.time() - t, 3)})
        print(f"[{i + 1}/{len(cases)}] {c['id']}: {len(c['ids'])} ids, min margin "
              f"{min(res['greedy_margins']):.3f}, {res['greedy_text'][:60]!r} "
              f"({time.time() - t:.1f}s)", flush=True)
    ref["seconds_total"] = round(time.time() - t0, 1)
    path = os.path.join(a.out, "reference.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(ref, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")
    import resource
    print(f"reference.json: {len(ref['cases'])} cases in {ref['seconds_total']}s; "
          f"max RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MiB")


if __name__ == "__main__":
    main()
