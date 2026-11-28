#!/bin/bash
# Serving comparison: SGLang native MoE, upstream DistMOE, EPA DistMOE at two memory budgets, KV-bound load.
# Per-run CLEAN: each run starts after 60 s with no other user's GPU process; a run that saw one is redone.
cd "$(dirname "$0")"
OUT=results/serve.jsonl
B="--dataset-name random --random-input-len 8192 --random-output-len 1024 --random-range-ratio 1 --num-prompts 2048 --max-concurrency 1024 --seed 1 --disable-tqdm"
foreign() { for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sort -u); do u=$(ps -o user= -p $p 2>/dev/null); [ -n "$u" ] && [ "$u" != "$(whoami)" ] && echo "$u $p"; done; }
quiet60() { local n=0; while [ $n -lt 12 ]; do if [ -n "$(foreign)" ]; then n=0; else n=$((n+1)); fi; sleep 5; done; }
for frac in 0.25 0.20; do
  for mode in native upstream epa; do
    tag=serve_${mode}_f${frac}
    grep -q "\"tag\": \"$tag\", .*\"clean\": true" $OUT 2>/dev/null && continue
    for a in 1 2 3; do
      quiet60
      OUT=$OUT ./run_serve.sh $mode $frac $tag $B | grep "^SERVE"
      tail -1 $OUT | grep -q '"clean": true' && break
      echo "$tag: not CLEAN, again"
    done
  done
done
echo RUNS DONE
