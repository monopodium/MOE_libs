# Workloads for the EPA inference studies (mInfer and SGLang)

The request files are not checked in (about 21 MB, derived from public datasets).
This page records how to rebuild them byte for byte. The scripts here are copies of
the ones that built the files used in every run:

| Script here | Original location | Writes |
|---|---|---|
| `gen_loogle_arxiv.py` | `mInfer/runs/dynmem/` | `mInfer/runs/dynmem/data/loogle_arxiv_ids.json` |
| `gen_workloads.py` | `mInfer/runs/epa/` | `mInfer/runs/epa/data/{sharegpt,reasoning,longctx}.json` (Kimi-K3 token ids) |
| `gen_workloads_v41.py` | `mInfer/runs/epa/` | `mInfer/runs/epa/data_v41/...` (same requests, DeepSeek-V4.1-Flash token ids) |

Run them from their original location (paths are relative to the script), in this order.

## Inputs

| Input | Path used | Source | sha256 |
|---|---|---|---|
| ShareGPT V3 | `/ssd3/k3/ShareGPT_V3_unfiltered_cleaned_split.json` | Hugging Face `anon8231489123/ShareGPT_Vicuna_unfiltered`, file `ShareGPT_V3_unfiltered_cleaned_split.json` (the file vLLM and SGLang benchmarks use) | `35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4` |
| LooGLE summarization | `/ssd3/k3/tmp/longctx/loogle/data/summarization.jsonl` | Hugging Face `bigai-nlco/LooGLE`, `data/summarization.jsonl` (arXiv papers, reference answer = abstract) | `50b563d24518e53114bd1abc532cb725b13530812d3ba823143f0356e81e82d7` |
| Kimi-K3 tokenizer | `/ssd3/k3/hf` | `moonshotai/Kimi-K3` | |
| DeepSeek-V4.1-Flash tokenizer | HF snapshot `2cba9e42aa026125f3ed06c6d98c1db82f7ca027` | `deepseek-ai/DeepSeek-V4.1-Flash` | |

## Steps

```
# 1. LooGLE arXiv set (100 papers, seed 20260930, defaults: --n 100 --long 32768 --ctx 131072 --out-cap 512)
cd mInfer/runs/dynmem && python3 gen_loogle_arxiv.py --src /ssd3/k3/tmp/longctx/loogle/data/summarization.jsonl
# 2. K3 workloads (seed 20261205)
cd ../epa && python3 gen_workloads.py
# 3. V4.1 workloads (same requests and output lengths, re-tokenized; checks step 2 is reproduced)
python3 gen_workloads_v41.py
```

## What each workload is

Each file is `{"name", "seed", "requests": [{"prompt": [token ids], "out": n}]}`. The client
(`mInfer/runs/epa/bench.py`) sends `ignore_eos` so every request generates exactly `out` tokens.

| Workload | Built from | Filter / length rule | Requests in file |
|---|---|---|---|
| sharegpt | first human turn of ShareGPT V3 (shuffled with the seed); prompt `BOS + "User: <text>\n\nAssistant:"`; `out` = token length of the real first answer | input ≤ 8,192, output 4–2,048 | 2,000 |
| reasoning | the same ShareGPT prompts | input ≤ 2,048; `out` drawn uniform in [2,048, 8,192] (synthetic, seeded) | 1,024 |
| reasoning, declared 30K | the reasoning file, sent with `max_tokens = 30,000` (`bench.py --declare 30000`); the client disconnects after `out` tokens | | same file |
| longctx | the LooGLE arXiv set; prompt asks for a one-paragraph summary; `out` = abstract length capped at 512 | input + output ≤ 30,000 (fits context 33,000) | 70 |

## Checksums of the files used in the runs

```
4a667cedbedef4bbf9e233e9f1c12d1f84975e14b2a00ec256667270af80d518  data/sharegpt.json
1c5865cf58b925c8dccf84c97c1e233977c0db20fc14db3b5f16985c61e5b198  data/reasoning.json
23a95d64576c6bbb9aa3993e62bb8a989a078a27cf12caad8ba07cc4968f0f06  data/longctx.json
3b5ad8fe01f3507c242e90910ccdd9fd1bcb9a6c9d410d4ed70f7cd0c68b6097  data_v41/sharegpt.json
dc27bc6b05946df675225d20b45da5ee496c60e1507cced2c5302285183516c8  data_v41/reasoning.json
10466c32b9a87484a54a7b5b5fdde474338b3185711cc19677d3c9cce9e7b80f  data_v41/longctx.json
ae465cb091c88cd6447ae0d868e62880aba7614b4a641eb4459a8080d7f0b41a  dynmem/data/loogle_arxiv_ids.json  (internal sha256_16 3833abcf17071434)
```

Who uses them: the mInfer EPA study (`mInfer/runs/epa/*_sweep.sh`, Kimi-K3, `data/`) and the
SGLang online study (`sglang/online_sweep.sh`: K3 uses `data/`, V4.1 uses `data_v41/`).
