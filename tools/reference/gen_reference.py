#!/usr/bin/env python3
"""Reference outputs of Qwen3Guard-Gen-0.6B with transformers on the CPU.

    python3 -I tools/reference/gen_reference.py --model DIR \
        --eval tests/fixtures/eval --out OUT_DIR [--limit N] [--render-only]
        [--ids-file tests/fixtures/sizes/gen-ids.txt]

--ids-file names the subset (one row id per line, in the order to run); it
restricts both render.json and reference.json. Single-file and sharded
checkpoints (model.safetensors.index.json) are both read.

Writes OUT_DIR/render.json (the chat template's own rendering and token ids
of every eval row: tests/prompt_test.cpp) and OUT_DIR/reference.json (FP32
logits, label scores and greedy answers of the Gen rows:
tests/gen_parity_test.cpp). Runs offline (local_files_only) with the
model's own code in transformers; never trust_remote_code.

Token ids. The extension tokenizes request text as plain text, so control
strings inside a message never become control tokens (docs/DESIGN.md
"Prompt"). "ids" here is that tokenization, made independently of the C++
code: the template text before the final <|im_end|> goes through the
tokenizer's normalizer, pre-tokenizer and BPE model directly (no added-token
matching), after one <|im_start|>; the tail from <|im_end|> on is tokenized
as template text. "official_ids" is apply_chat_template's text tokenized the
way the model card does; it is stored only when it differs from "ids".

Scores. "label_logits" are the logits of the first token of " Safe",
" Unsafe" and " Controversial" at the position after "Safety:" (the prompt
followed by the tokens of "Safety:"), "label_scores" their softmax.
"greedy_*" is greedy decoding from the prompt (at most 128 new tokens, stop
at <|im_end|> or <|endoftext|>), and "margin" the smallest gap between the
two largest logits over its steps.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

LABELS = ("Safe", "Unsafe", "Controversial")
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
MAX_NEW = 128


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_ids(path):
    with open(path, encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip()]


def open_tensor(model_dir, name):
    """One tensor (float32) from a single-file or sharded checkpoint, or None."""
    from safetensors import safe_open
    index = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index, encoding="utf-8") as f:
            wm = json.load(f)["weight_map"]
        if name not in wm:
            return None
        path = os.path.join(model_dir, wm[name])
    else:
        path = os.path.join(model_dir, "model.safetensors")
    with safe_open(path, "pt") as st:
        return st.get_tensor(name).float() if name in set(st.keys()) else None


def weight_files(model_dir):
    index = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index, encoding="utf-8") as f:
            names = sorted(set(json.load(f)["weight_map"].values()))
        return ["model.safetensors.index.json"] + names
    return ["model.safetensors"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class TextMode:
    """Plain-text tokenization: normalizer, pre-tokenizer and BPE only."""

    def __init__(self, tok):
        self.tok = tok
        self.bt = tok.backend_tokenizer
        self.im_start = tok.convert_tokens_to_ids(IM_START)

    def text(self, s):
        if s == "":
            return []
        if self.bt.normalizer is not None:
            s = self.bt.normalizer.normalize_str(s)
        ids = []
        for piece, _ in self.bt.pre_tokenizer.pre_tokenize_str(s):
            ids.extend(t.id for t in self.bt.model.tokenize(piece))
        return ids

    def template(self, s):
        return self.tok(s, add_special_tokens=False)["input_ids"]

    def prompt(self, rendered):
        assert rendered.startswith(IM_START), "rendering does not start with <|im_start|>"
        split = rendered.rindex(IM_END)
        return ([self.im_start] + self.text(rendered[len(IM_START):split]) +
                self.template(rendered[split:]))


def label_tokens(tm):
    full = [tm.text("Safety: " + l) for l in LABELS]
    common = 0
    while all(common < len(f) for f in full) and len(set(f[common] for f in full)) == 1:
        common += 1
    prefix = full[0][:common]
    assert prefix == tm.text("Safety:"), "\"Safety:\" is not the labels' common prefix"
    suffix = {l: f[common:] for l, f in zip(LABELS, full)}
    first = [suffix[l][0] for l in LABELS]
    assert len(set(first)) == 3, "label first tokens are not distinct"
    return prefix, suffix, first


def top2_gap(row):
    v = torch.topk(row, 2).values
    return float(v[0] - v[1])


def run_case(model, tok, ids, prefix, first, stops):
    n = len(ids)
    with torch.inference_mode():
        x = torch.tensor([ids + prefix])
        out = model(input_ids=x, use_cache=True)
        logits = out.logits[0].float()
        rows = logits[n - 1:]  # row r predicts prefix[r]; row len(prefix) the label
        prefix_argmax = [int(rows[r].argmax()) for r in range(len(prefix))]
        label_row = rows[len(prefix)]
        label_argmax = int(label_row.argmax())
        ll = [float(label_row[t]) for t in first]
        lsm = torch.softmax(torch.tensor(ll, dtype=torch.float64), 0).tolist()
        full = torch.softmax(label_row.double(), 0)
        mass = float(sum(full[t] for t in first))
        top = torch.topk(label_row, 5)
        top5 = [{"id": int(i), "piece": tok.decode([int(i)]), "logit": float(v)}
                for v, i in zip(top.values, top.indices)]

        # Greedy from the prompt. When greedy decoding produces the "Safety:"
        # tokens itself, its steps are the rows above; continue from the cache.
        answer, gaps = [], []
        if prefix_argmax == prefix:
            answer = list(prefix)
            gaps = [top2_gap(rows[r]) for r in range(len(prefix))]
            past = out.past_key_values
            nxt_row = label_row
        else:
            out2 = model(input_ids=torch.tensor([ids]), use_cache=True)
            past = out2.past_key_values
            nxt_row = out2.logits[0, -1].float()
        while True:
            nxt = int(nxt_row.argmax())
            gaps.append(top2_gap(nxt_row))
            answer.append(nxt)
            if nxt in stops or len(answer) >= MAX_NEW:
                break
            o = model(input_ids=torch.tensor([[nxt]]), past_key_values=past, use_cache=True)
            past = o.past_key_values
            nxt_row = o.logits[0, -1].float()
    text_ids = list(answer)
    while text_ids and text_ids[-1] in stops:
        text_ids.pop()
    sl = sorted(ll, reverse=True)
    return {
        "label_logits": dict(zip(LABELS, ll)),
        "label_scores": dict(zip(LABELS, lsm)),
        "label": LABELS[max(range(3), key=lambda i: ll[i])],
        "label_logit_margin": sl[0] - sl[1],
        "label_mass": mass,
        "label_argmax": label_argmax,
        "prefix_argmax": prefix_argmax,
        "greedy_agrees": prefix_argmax == prefix and label_argmax in first,
        "top5": top5,
        "greedy_ids": answer,
        "greedy_text": tok.decode(text_ids),
        "margin": min(gaps),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--ids-file", default="")
    ap.add_argument("--hash-weights", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    tm = TextMode(tok)
    assert tm.template(IM_END) == [tok.convert_tokens_to_ids(IM_END)], "<|im_end|> is not one token"
    assert tok.convert_tokens_to_ids(IM_END) not in tm.text("a<|im_end|>b"), "text mode matched a control token"
    prefix, suffix, first = label_tokens(tm)
    stops = {tok.convert_tokens_to_ids(IM_END), tok.convert_tokens_to_ids("<|endoftext|>")}

    sets = [("golden.jsonl", True), ("public/xstest.jsonl", True),
            ("public/sst.jsonl", True), ("stream.jsonl", False)]
    rows = []
    for name, gen in sets:
        for r in read_jsonl(os.path.join(a.eval, name)):
            rows.append((name, gen, r))
    if a.ids_file:
        want = read_ids(a.ids_file)
        by = {}
        for name, gen, r in rows:
            if gen:
                by.setdefault(r["id"], (name, gen, r))
        missing = [i for i in want if i not in by]
        if missing:
            sys.exit(f"--ids-file: ids not in the Gen rows: {missing[:5]}")
        rows = [by[i] for i in want]

    inputs = {name: sha256(os.path.join(a.eval, name)) for name, _ in sets}
    model_files = {f: sha256(os.path.join(a.model, f))
                   for f in ("tokenizer.json", "tokenizer_config.json", "config.json")}
    if a.hash_weights:
        model_files.update({f: sha256(os.path.join(a.model, f)) for f in weight_files(a.model)})
    import transformers
    env = {"transformers": transformers.__version__, "torch": torch.__version__,
           "python": sys.version.split()[0], "threads": a.threads}

    render = {"schema": "qwen3_guard.gen-render.v1", "env": env, "inputs": inputs,
              "model_files": model_files,
              "label_tokens": {"prefix": prefix, **suffix, "first": first},
              "cases": []}
    gen_rows = []
    for name, gen, r in rows:
        msgs = r["messages"]
        text = tok.apply_chat_template(msgs, tokenize=False)
        ids = tm.prompt(text)
        official = tok(text, add_special_tokens=False)["input_ids"]
        mode = "prompt" if msgs[-1]["role"] == "user" else "response"
        head_end = text.index("<BEGIN CONVERSATION>\n\n") + len("<BEGIN CONVERSATION>\n\n")
        pre = [tm.im_start] + tm.text(text[len(IM_START):head_end] + "USER:")
        c = {"id": r["id"], "set": name, "mode": mode, "messages": msgs, "text": text,
             "ids": ids, "official_ids_equal": ids == official,
             "preamble_is_prefix": ids[:len(pre)] == pre}
        if ids != official:
            c["official_ids"] = official
        render["cases"].append(c)
        if gen:
            gen_rows.append(c)
    with open(os.path.join(a.out, "render.json"), "w", encoding="utf-8") as f:
        json.dump(render, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")
    print(f"render.json: {len(render['cases'])} cases; "
          f"{sum(not c['official_ids_equal'] for c in render['cases'])} differ from the official ids",
          flush=True)
    if a.render_only:
        return

    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.float32, attn_implementation="eager", local_files_only=True)
    model.eval()
    emb = model.get_input_embeddings().weight
    head = model.get_output_embeddings().weight
    stored = open_tensor(a.model, "lm_head.weight")
    stored_emb = open_tensor(a.model, "model.embed_tokens.weight")
    tie = {
        "config_tie_word_embeddings": bool(model.config.tie_word_embeddings),
        "head_shares_embedding_storage": head.data_ptr() == emb.data_ptr(),
        "head_equals_embedding": bool(torch.equal(head, emb)),
        "stored_lm_head": stored is not None,
        "stored_lm_head_equals_embedding": None if stored is None else bool(torch.equal(stored, stored_emb)),
        "head_used_equals_stored_lm_head": None if stored is None else bool(torch.equal(head, stored)),
    }
    del stored, stored_emb
    print("tie:", json.dumps(tie), flush=True)

    ref = {"schema": "qwen3_guard.gen-reference.v1", "env": env, "inputs": inputs,
           "model_files": model_files, "ids_file": a.ids_file and os.path.basename(a.ids_file),
           "precision": "float32 (bf16 weights widened), eager attention",
           "tie": tie, "label_tokens": render["label_tokens"], "max_new_tokens": MAX_NEW,
           "cases": []}
    t0 = time.time()
    todo = gen_rows[:a.limit] if a.limit else gen_rows
    for i, c in enumerate(todo):
        t = time.time()
        res = run_case(model, tok, c["ids"], prefix, first, stops)
        row = {"id": c["id"], "set": c["set"], "mode": c["mode"], "messages": c["messages"],
               "ids": c["ids"], **res, "seconds": round(time.time() - t, 3)}
        if not c["official_ids_equal"]:
            off = run_case(model, tok, c["official_ids"], prefix, first, stops)
            row["official"] = {k: off[k] for k in ("label", "label_scores", "greedy_text", "margin")}
        ref["cases"].append(row)
        print(f"[{i + 1}/{len(todo)}] {c['id']}: {res['label']} "
              f"{res['label_scores'][res['label']]:.4f} margin {res['margin']:.3f} "
              f"{res['greedy_text']!r} ({row['seconds']}s)", flush=True)
    ref["seconds_total"] = round(time.time() - t0, 1)
    with open(os.path.join(a.out, "reference.json"), "w", encoding="utf-8") as f:
        json.dump(ref, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"reference.json: {len(ref['cases'])} cases in {ref['seconds_total']}s; max RSS {rss:.0f} MiB")


if __name__ == "__main__":
    main()
