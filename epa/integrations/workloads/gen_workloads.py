#!/usr/bin/env python3
"""M0 workloads for the EPA-in-mInfer study, as token ids (Kimi-K3 tokenizer).

  sharegpt  : first human turn of ShareGPT V3, real answer length (isl <= 8k, osl 4..2k)
  reasoning : ShareGPT prompts (isl <= 2k), long outputs uniform in [2k, 8k]
  longctx   : LooGLE arXiv documents (isl <= 30k, fits --ctx 33000), real answer length

Each file: {"name", "seed", "requests": [{"prompt": [ids], "out": n}]}. Outputs are
forced with ignore_eos, so every arm generates exactly the same number of tokens.
"""
import json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data"); os.makedirs(OUT, exist_ok=True)
HF = "/ssd3/k3/hf"; SHAREGPT = "/ssd3/k3/ShareGPT_V3_unfiltered_cleaned_split.json"
LOOGLE = os.path.join(HERE, "..", "dynmem", "data", "loogle_arxiv_ids.json")
SEED = 20261205
sys.path.insert(0, HF)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(HF, trust_remote_code=True)


def dump(name, reqs):
    with open(os.path.join(OUT, f"{name}.json"), "w") as f:
        json.dump(dict(name=name, seed=SEED, requests=reqs), f)
    isl = sorted(len(r["prompt"]) for r in reqs); osl = sorted(r["out"] for r in reqs)
    print(f"{name}: n={len(reqs)} isl p50={isl[len(isl)//2]} max={isl[-1]} "
          f"osl p50={osl[len(osl)//2]} max={osl[-1]}")


rng = random.Random(SEED)
convs = json.load(open(SHAREGPT)); rng.shuffle(convs)
pairs = []
for c in convs:
    t = c.get("conversations") or []
    if len(t) < 2 or t[0].get("from") not in ("human", "user") or t[1].get("from") != "gpt":
        continue
    p = [tok.bos_token_id] + tok.encode(f"User: {t[0]['value']}\n\nAssistant:")
    o = len(tok.encode(f" {t[1]['value']}"))
    pairs.append((p, o))
    if len(pairs) >= 6000:
        break

dump("sharegpt", [dict(prompt=p, out=o) for p, o in pairs if len(p) <= 8192 and 4 <= o <= 2048][:2000])
dump("reasoning", [dict(prompt=p, out=rng.randint(2048, 8192)) for p, _ in pairs if len(p) <= 2048][:1024])
lg = json.load(open(LOOGLE))["conversations"]
dump("longctx", [dict(prompt=r["prompt"], out=r["out"]) for c in lg for r in c["requests"]
                 if len(r["prompt"]) + r["out"] <= 30000])
