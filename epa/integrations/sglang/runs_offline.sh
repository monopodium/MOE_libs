#!/bin/bash
# Offline throughput, decode-heavy (input 1,024, output 3,072; 2,048 requests at once): the KV cache sets
# how many requests decode together. native / upstream / EPA at one memory budget, two repeats each.
# Per-run CLEAN: start after 60 s with no other user's GPU process; a run that saw one is redone.
cd "$(dirname "$0")"
OUT=results/offline.jsonl
B="--dataset-name random --random-input-len 1024 --random-output-len 3072 --random-range-ratio 1 --num-prompts 2048 --seed 1"
foreign() { for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sort -u); do u=$(ps -o user= -p $p 2>/dev/null); [ -n "$u" ] && [ "$u" != "$(whoami)" ] && echo "$u $p"; done; }
quiet60() { local n=0; while [ $n -lt 12 ]; do if [ -n "$(foreign)" ]; then n=0; else n=$((n+1)); fi; sleep 5; done; }
for rep in 1 2; do
  for frac in ${FRACS:-0.20}; do
    for mode in upstream epa native; do
      tag=off_${mode}_f${frac}_r${rep}
      grep -q "\"tag\": \"$tag\", .*\"clean\": true" $OUT 2>/dev/null && continue
      for a in 1 2 3; do
        quiet60
        OUT=$OUT ./run_offline.sh $mode $frac $tag $B | grep "^OFFLINE"
        tail -1 $OUT | grep -q '"clean": true' && break
        echo "$tag: not CLEAN, again"
      done
    done
  done
done
echo RUNS DONE
