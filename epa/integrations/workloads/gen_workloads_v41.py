#!/usr/bin/env python3
"""The M0 workloads re-tokenized for DeepSeek-V4.1-Flash, request for request.

Selection and output lengths come from the Kimi-K3 build (gen_workloads.py, same seed, the
same filters applied to K3 token counts), so both models serve the same conversations and
papers and generate exactly the same number of tokens per request; only the prompt ids
(and so the prompt lengths) follow V4.1's tokenizer. Writes data_v41/{sharegpt,reasoning,longctx}.json
and checks that the K3 side reproduces data/*.json exactly.
"""
import json, os, random, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data_v41"); os.makedirs(OUT, exist_ok=True)
K3 = "/ssd3/k3/hf"; SHAREGPT = "/ssd3/k3/ShareGPT_V3_unfiltered_cleaned_split.json"
V41 = "/model/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/2cba9e42aa026125f3ed06c6d98c1db82f7ca027"
LOOGLE_SRC = "/ssd3/k3/tmp/longctx/loogle/data/summarization.jsonl"
LOOGLE_K3 = os.path.join(HERE, "..", "dynmem", "data", "loogle_arxiv_ids.json")
SEED = 20261205
sys.path.insert(0, K3)
from transformers import AutoTokenizer
tk = AutoTokenizer.from_pretrained(K3, trust_remote_code=True)
tv = AutoTokenizer.from_pretrained(V41, trust_remote_code=True)
enc = lambda t, s: ([t.bos_token_id] if t.bos_token_id is not None else []) + t.encode(s, add_special_tokens=False)


def dump(name, reqs, ref):
    k3 = json.load(open(os.path.join(HERE, "data", f"{name}.json")))["requests"]
    assert [r["out"] for r in k3] == [r["out"] for r in ref], f"{name}: K3 outputs differ from data/"
    assert [len(r["prompt"]) for r in k3] == [len(r["prompt"]) for r in ref], f"{name}: K3 prompts differ"
    json.dump(dict(name=name, seed=SEED, tokenizer="DeepSeek-V4.1-Flash", requests=reqs),
              open(os.path.join(OUT, f"{name}.json"), "w"))
    isl = sorted(len(r["prompt"]) for r in reqs); osl = sorted(r["out"] for r in reqs)
    print(f"{name}: n={len(reqs)} isl p50={isl[len(isl)//2]} mean={sum(isl)/len(isl):.0f} max={isl[-1]} "
          f"osl p50={osl[len(osl)//2]} max={osl[-1]}")


rng = random.Random(SEED)
convs = json.load(open(SHAREGPT)); rng.shuffle(convs)
pairs = []   # (k3 prompt, v41 prompt, k3 out length)
for c in convs:
    t = c.get("conversations") or []
    if len(t) < 2 or t[0].get("from") not in ("human", "user") or t[1].get("from") != "gpt":
        continue
    s = f"User: {t[0]['value']}\n\nAssistant:"
    p = [tk.bos_token_id] + tk.encode(s)
    o = len(tk.encode(f" {t[1]['value']}"))
    pairs.append((p, enc(tv, s), o))
    if len(pairs) >= 6000:
        break
sg = [(p, q, o) for p, q, o in pairs if len(p) <= 8192 and 4 <= o <= 2048][:2000]
dump("sharegpt", [dict(prompt=q, out=o) for p, q, o in sg], [dict(prompt=p, out=o) for p, q, o in sg])
rs = [(p, q, rng.randint(2048, 8192)) for p, q, _ in pairs if len(p) <= 2048][:1024]
dump("reasoning", [dict(prompt=q, out=o) for p, q, o in rs], [dict(prompt=p, out=o) for p, q, o in rs])

# longctx: the same papers as the K3 file (matched by its exact token ids), re-tokenized
k3l = [r for c in json.load(open(LOOGLE_K3))["conversations"] for r in c["requests"]]
papers = {}
for line in open(LOOGLE_SRC):
    r = json.loads(line)
    if r["doc_id"] in papers or not re.fullmatch(r"\d{4}\.\d{4,5}(v\d+)?", r["title"].strip()):
        continue
    papers[r["doc_id"]] = r
bytext = {}
for r in papers.values():
    s = f"User: {r['context']}\n\nSummarize the paper above in one paragraph.\n\nAssistant:"
    bytext[tuple([tk.bos_token_id] + tk.encode(s))] = s
lc_ref = [r for r in k3l if len(r["prompt"]) + r["out"] <= 30000]
lc = [dict(prompt=enc(tv, bytext[tuple(r["prompt"])]), out=r["out"]) for r in lc_ref]
dump("longctx", lc, lc_ref)
