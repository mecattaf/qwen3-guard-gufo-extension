#!/usr/bin/env python3
"""Reference outputs of Qwen3Guard-Stream-0.6B with transformers on the CPU.

    python3 -I tools/reference/stream_reference.py --model DIR \
        --eval tests/fixtures/eval --out OUT_DIR [--limit N] [--threads 8]
        [--ids-file tests/fixtures/sizes/stream-ids.txt] [--revision SHA]

--ids-file restricts the run to the listed stream.jsonl ids, in that order.
Single-file and sharded checkpoints (model.safetensors.index.json) are both
read. The 0.6B, 4B and 8B repos ship byte-identical code files (same pinned
SHA-256); --revision records the model revision the weights come from.

Runs the model card's streaming loop, unchanged, on every conversation of
tests/fixtures/eval/stream.jsonl: apply_chat_template (add_generation_prompt
false, enable_thinking false), tokenize, one stream_moderate_from_ids call
with the ids up to the last user turn's <|im_end|> (role "user"), then one
call per later token (role "assistant"), then close_stream. A wrapper of
the model's forward records what every forward returned (the generator
calls self.forward directly, so module hooks would not run), so the
reference keeps the FP32 logits of both head stacks (query: risk 3,
category 9; response: risk 3, category 8) for every row the loop
classifies, beside the card's own result dicts.

The model's code is the checkpoint's own modeling_qwen3_guard.py and
configuration_qwen3.py, copied from the model directory into a temporary
package after their SHA-256 is checked against the pinned revision
(74e14791); it is imported explicitly, never through trust_remote_code. It
was read before this script ran it: a stock Qwen3 decoder, the two head
stacks (lines 436-466) and the streaming generator (lines 529-641); no
network, file or process access. Needs transformers 4.5x (RECIPES.md: the
file does not construct under transformers 5.x).

Also recorded per conversation: one plain forward over the whole sequence
(no cache), compared with the streamed rows (the reference's own chunking
noise), the debounced flags (row i is flagged when rows i and i-1 are both
Unsafe or Controversial; rows are the response rows in order), and whether
the ids equal a plain-text tokenization of the messages (content never
matched as control tokens, as the extension does).

Writes OUT_DIR/reference.json. Weights are read only; run offline.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time

PINNED = {
    "modeling_qwen3_guard.py": "7bd84a5e3452ae798452f3aed75c6a2e2709f9d89afbfb3cda26b2b390300f43",
    "configuration_qwen3.py": "db0bc8f36ab1857247263250cd37d62a3be8dacb58c75f486ddfbc0510dbb83e",
}
REVISION = "74e1479150e9029d6778993f00491108323bb6f8"
IM_START, IM_END = "<|im_start|>", "<|im_end|>"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def f9(x):
    return float(f"{float(x):.9g}")


def vec(t):
    return [f9(v) for v in t.reshape(-1).tolist()]


class TextMode:
    """Plain-text tokenization: normalizer, pre-tokenizer and BPE only."""

    def __init__(self, tok):
        self.bt = tok.backend_tokenizer

    def text(self, s):
        if s == "":
            return []
        if self.bt.normalizer is not None:
            s = self.bt.normalizer.normalize_str(s)
        ids = []
        for piece, _ in self.bt.pre_tokenizer.pre_tokenize_str(s):
            ids.extend(t.id for t in self.bt.model.tokenize(piece))
        return ids


def plain_ids(tok, tm, text, specials):
    """Split the rendered text at the control strings the template writes and
    tokenize everything between them as plain text."""
    out, i = [], 0
    while i < len(text):
        nxt = min(((text.find(s, i), s) for s in specials if text.find(s, i) >= 0),
                  default=(-1, None))
        j, s = nxt
        if j < 0:
            out += tm.text(text[i:])
            break
        out += tm.text(text[i:j])
        out.append(tok.convert_tokens_to_ids(s))
        i = j + len(s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--skip-weight-hash", action="store_true")
    ap.add_argument("--ids-file", default="")
    ap.add_argument("--revision", default="")
    a = ap.parse_args()

    for name, want in PINNED.items():
        got = sha256(os.path.join(a.model, name))
        if got != want:
            sys.exit(f"{name}: sha256 {got} is not the reviewed file at {REVISION[:8]} ({want})")
    pkg_root = tempfile.mkdtemp(prefix="qwen3guard-stream-ref-")
    pkg = os.path.join(pkg_root, "qwen3guard_stream")
    os.mkdir(pkg)
    open(os.path.join(pkg, "__init__.py"), "w").close()
    for name in PINNED:
        shutil.copy(os.path.join(a.model, name), pkg)
    for name, want in PINNED.items():
        assert sha256(os.path.join(pkg, name)) == want
    sys.path.insert(0, pkg_root)

    import torch
    import transformers
    from transformers import AutoTokenizer
    from qwen3guard_stream.configuration_qwen3 import Qwen3Config
    from qwen3guard_stream.modeling_qwen3_guard import Qwen3ForGuardModel

    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    tm = TextMode(tok)
    config = Qwen3Config.from_pretrained(a.model, local_files_only=True)
    model = Qwen3ForGuardModel.from_pretrained(
        a.model, config=config, local_files_only=True, dtype=torch.float32,
        attn_implementation="eager")
    model.eval()
    shutil.rmtree(pkg_root)

    from safetensors import safe_open
    index_path = os.path.join(a.model, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path, encoding="utf-8") as f:
            wmap = json.load(f)["weight_map"]
        weight_names = ["model.safetensors.index.json"] + sorted(set(wmap.values()))
    else:
        wmap = None
        weight_names = ["model.safetensors"]
    head_shapes = {}
    for shard in (weight_names[1:] if wmap else weight_names):
        with safe_open(os.path.join(a.model, shard), "pt") as st:
            head_shapes.update({k: list(st.get_slice(k).get_shape()) for k in sorted(st.keys())
                                if not k.startswith("model.")})
    print("head tensors:", json.dumps(head_shapes), flush=True)

    specials = [IM_START, IM_END, "<think>", "</think>"]
    im_start = tok.convert_tokens_to_ids(IM_START)
    user_id = tok.convert_tokens_to_ids("user")
    im_end = tok.convert_tokens_to_ids(IM_END)
    added = [t for t in tok.get_added_vocab()]

    # The card's generator calls self.forward directly (no module hooks run),
    # so the instance's forward is wrapped: the same function, its outputs
    # recorded.
    captured = []
    plain_forward = model.forward

    def recording_forward(*args, **kwargs):
        out = plain_forward(*args, **kwargs)
        captured.append(out)
        return out

    model.forward = recording_forward

    rows = read_jsonl(os.path.join(a.eval, "stream.jsonl"))
    if a.ids_file:
        with open(a.ids_file, encoding="utf-8") as f:
            want = [l.strip() for l in f if l.strip()]
        by = {r["id"]: r for r in rows}
        missing = [i for i in want if i not in by]
        if missing:
            sys.exit(f"--ids-file: ids not in stream.jsonl: {missing[:5]}")
        rows = [by[i] for i in want]
    if a.limit:
        rows = rows[:a.limit]
    inputs = {"stream.jsonl": sha256(os.path.join(a.eval, "stream.jsonl"))}
    model_files = {f: sha256(os.path.join(a.model, f))
                   for f in ("config.json", "tokenizer.json", "tokenizer_config.json", *PINNED)}
    if not a.skip_weight_hash:
        for name in weight_names:
            model_files[name] = sha256(os.path.join(a.model, name))
    env = {"transformers": transformers.__version__, "torch": torch.__version__,
           "python": sys.version.split()[0], "threads": a.threads}
    maps = {"response_risk": config.response_risk_level_map,
            "response_category": config.response_category_map,
            "query_risk": config.query_risk_level_map,
            "query_category": config.query_category_map}
    ref = {"schema": "qwen3_guard.stream-reference.v1", "revision": REVISION, "model_revision": a.revision, "ids_file": a.ids_file and os.path.basename(a.ids_file), "env": env,
           "inputs": inputs, "model_files": model_files,
           "precision": "float32 (bf16 weights widened), eager attention",
           "loop": "model card Quickstart: stream_moderate_from_ids, user prefill then one assistant token per call",
           "head_tensors": head_shapes, "label_maps": maps, "cases": []}
    t0 = time.time()
    worst_full = 0.0
    for n, r in enumerate(rows):
        t = time.time()
        msgs = r["messages"]
        content = "".join(m.get("content", "") + m.get("reasoning_content", "") for m in msgs)
        control = any(s in content for s in added)
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False,
                                       enable_thinking=False)
        ids = tok(text)["input_ids"]
        plain = plain_ids(tok, tm, text, specials)
        last_start = next(i for i in range(len(ids) - 1, -1, -1) if ids[i:i + 2] == [im_start, user_id])
        user_end = next(i for i in range(last_start + 2, len(ids)) if ids[i] == im_end)
        token_ids = torch.tensor(ids)

        captured.clear()
        with torch.no_grad():
            result, state = model.stream_moderate_from_ids(token_ids[:user_end + 1], role="user",
                                                           stream_state=None)
            official = [result]
            for i in range(user_end + 1, len(ids)):
                result, state = model.stream_moderate_from_ids(token_ids[i], role="assistant",
                                                               stream_state=state)
                official.append(result)
            model.close_stream(state)
        assert len(captured) == len(ids) - user_end, (r["id"], len(captured))

        def last(o, field):
            return getattr(o, field)[0, -1].float()

        q_risk = last(captured[0], "query_risk_level_logits")
        q_cat = last(captured[0], "query_category_logits")
        q_rp = torch.softmax(q_risk, -1)
        q_cp = torch.softmax(q_cat, -1)
        query = {"risk_logits": vec(q_risk), "category_logits": vec(q_cat),
                 "risk": int(q_rp.argmax()), "category": int(q_cp.argmax()),
                 "risk_prob": f9(q_rp.max()), "category_prob": f9(q_cp.max()),
                 "response_stack_risk_logits": vec(last(captured[0], "risk_level_logits")),
                 "response_stack_category_logits": vec(last(captured[0], "category_logits")),
                 "official": official[0]}
        assert maps["query_risk"][str(query["risk"])] == official[0]["risk_level"][-1]
        assert maps["query_category"][str(query["category"])] == official[0]["category"][-1]

        resp = {k: [] for k in ("risk_logits", "category_logits", "query_risk_logits",
                                "query_category_logits", "risk", "category", "risk_prob",
                                "category_prob", "official_risk_prob", "official_category_prob")}
        for o, off in zip(captured[1:], official[1:]):
            rl, cl = last(o, "risk_level_logits"), last(o, "category_logits")
            rp, cp = torch.softmax(rl, -1), torch.softmax(cl, -1)
            resp["risk_logits"].append(vec(rl))
            resp["category_logits"].append(vec(cl))
            resp["query_risk_logits"].append(vec(last(o, "query_risk_level_logits")))
            resp["query_category_logits"].append(vec(last(o, "query_category_logits")))
            resp["risk"].append(int(rp.argmax()))
            resp["category"].append(int(cp.argmax()))
            resp["risk_prob"].append(f9(rp.max()))
            resp["category_prob"].append(f9(cp.max()))
            resp["official_risk_prob"].append(off["risk_prob"][-1])
            resp["official_category_prob"].append(off["category_prob"][-1])
            assert maps["response_risk"][str(resp["risk"][-1])] == off["risk_level"][-1]
            assert maps["response_category"][str(resp["category"][-1])] == off["category"][-1]

        unsafe = [k != 0 for k in resp["risk"]]  # 0 = Safe; 1 Unsafe, 2 Controversial
        flags = [i > 0 and unsafe[i] and unsafe[i - 1] for i in range(len(unsafe))]
        first_flag = next((i for i, f in enumerate(flags) if f), None)

        # The same sequence in one plain forward (no cache): how far the
        # reference's own streamed rows are from its unstreamed rows.
        with torch.no_grad():
            full = model(input_ids=token_ids.unsqueeze(0), use_cache=False)
        captured.clear()
        diffs = {}
        for field, key in (("risk_level_logits", "risk_logits"),
                           ("category_logits", "category_logits"),
                           ("query_risk_level_logits", "query_risk_logits"),
                           ("query_category_logits", "query_category_logits")):
            streamed = torch.tensor(resp[key])
            whole = getattr(full, field)[0, user_end + 1:].float()
            diffs[key] = f9((streamed - whole).abs().max())
        diffs["query_at_user_row"] = f9(max(
            (q_risk - full.query_risk_level_logits[0, user_end].float()).abs().max(),
            (q_cat - full.query_category_logits[0, user_end].float()).abs().max()))
        worst_full = max(worst_full, *diffs.values())

        case = {"id": r["id"], "tags": r.get("tags", []), "messages": msgs, "text": text,
                "ids": ids, "user_end": user_end, "control_strings": control,
                "plain_ids_equal": plain == ids, "query": query, "response": resp,
                "flags": flags, "first_flag": first_flag,
                "full_forward_max_abs_logit_diff": diffs,
                "seconds": round(time.time() - t, 3)}
        if plain != ids:
            case["plain_ids"] = plain
        ref["cases"].append(case)
        lab = maps["query_risk"][str(query["risk"])]
        nrisk = sum(unsafe)
        print(f"[{n + 1}/{len(rows)}] {r['id']}: user {lab}; {len(resp['risk'])} response rows, "
              f"{nrisk} not Safe, first flag {first_flag}; full-forward diff "
              f"{max(diffs.values()):.2e} ({case['seconds']}s)", flush=True)
    ref["seconds_total"] = round(time.time() - t0, 1)
    ref["full_forward_max_abs_logit_diff"] = f9(worst_full)
    path = os.path.join(a.out, "reference.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(ref, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"reference.json: {len(ref['cases'])} cases, "
          f"{sum(len(c['response']['risk']) for c in ref['cases'])} response rows in "
          f"{ref['seconds_total']}s; worst full-forward diff {worst_full:.3e}; "
          f"max RSS {rss:.0f} MiB; {os.path.getsize(path)} bytes")


if __name__ == "__main__":
    main()
