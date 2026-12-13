#!/usr/bin/env python3
"""Long-context arXiv replay set from LooGLE's summarization task (bigai-nlco/LooGLE,
data/summarization.jsonl: arXiv papers from 2022+, the reference answer is the abstract).

One request per paper: BOS + "User: <paper>\\n\\nSummarize the paper above in one
paragraph.\\n\\nAssistant:", generating as many tokens as the reference abstract has
(capped at --out-cap), in sharegpt_replay.py's format (each paper is a one-turn
"conversation", so papers run concurrently).

Selection, to bound the run time: every arXiv paper whose request fits in --ctx and is
at least --long tokens (the long tail is the point of the experiment), plus a seeded
random sample of the shorter ones up to --n papers in total.

    python3 gen_loogle_arxiv.py --src /ssd3/k3/tmp/longctx/loogle/data/summarization.jsonl
"""
import argparse, hashlib, json, os, random, re, sys

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="/ssd3/k3/tmp/longctx/loogle/data/summarization.jsonl")
ap.add_argument("--hf", default="/ssd3/k3/hf")
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--long", type=int, default=32768)
ap.add_argument("--ctx", type=int, default=131072)
ap.add_argument("--out-cap", type=int, default=512)
ap.add_argument("--seed", type=int, default=20260930)
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                              "data", "loogle_arxiv_ids.json"))
a = ap.parse_args()

sys.path.insert(0, a.hf)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.hf, trust_remote_code=True)

papers = {}
for line in open(a.src):
    r = json.loads(line)
    if r["doc_id"] in papers: continue
    # arXiv documents: titled by their arXiv id (e.g. 2201.00447); the rest are Wikipedia.
    if not re.fullmatch(r"\d{4}\.\d{4,5}(v\d+)?", r["title"].strip()): continue
    papers[r["doc_id"]] = r
print(f"{len(papers)} arXiv papers in {a.src}")

reqs = []
for r in papers.values():
    prompt = [tok.bos_token_id] + tok.encode(
        f"User: {r['context']}\n\nSummarize the paper above in one paragraph.\n\nAssistant:")
    ans = r["answer"] if isinstance(r["answer"], str) else " ".join(map(str, r["answer"]))
    out = max(16, min(a.out_cap, len(tok.encode(" " + ans))))
    if len(prompt) + out > a.ctx: continue
    reqs.append({"id": r["title"].strip(), "prompt": prompt, "out": out})

long_ = [q for q in reqs if len(q["prompt"]) >= a.long]
short = [q for q in reqs if len(q["prompt"]) < a.long]
random.Random(a.seed).shuffle(short)
sel = long_ + short[: max(0, a.n - len(long_))]
random.Random(a.seed + 1).shuffle(sel)          # long papers spread through the replay
out = [{"id": q["id"], "requests": [{"prompt": q["prompt"], "out": q["out"]}]} for q in sel]

isl = sorted(len(q["prompt"]) for q in sel); osl = [q["out"] for q in sel]
qt = lambda v, p: v[min(len(v) - 1, int(len(v) * p))]
h = hashlib.sha256(json.dumps(out).encode()).hexdigest()[:16]
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump({"seed": a.seed, "sha256_16": h, "source": "bigai-nlco/LooGLE summarization (arXiv)",
           "conversations": out}, open(a.out, "w"))
print(f"{len(sel)} papers ({len(long_)} >= {a.long} tokens), {sum(isl)} in / {sum(osl)} out; "
      f"ISL p50 {qt(isl, .5)} p90 {qt(isl, .9)} max {isl[-1]}; OSL p50 {qt(sorted(osl), .5)}; sha {h}")
