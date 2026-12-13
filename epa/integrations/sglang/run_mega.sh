#!/bin/bash
# One mega_check.py run (SGLang Engine, DP attention 8 + EP 8, DeepGEMM Mega MoE), CLEAN-checked.
#   run_mega.sh TAG MODEL_DIR MODE [k=v Engine args...]      MODE: base | epa (EPA_BETA, default 2.0)
# Output: results/mega_<TAG>.json (plus clean, start, end); log in /run/user/1008/sg4/<TAG>.log.
# CLEAN: starts after 60 s with no other user's GPU process; any seen during the run marks it not clean.
set -u
TAG=$1; MODEL=$2; MODE=$3; shift 3
H=$(cd "$(dirname "$0")" && pwd)
LOG=/run/user/1008/sg4; mkdir -p $LOG $H/results
export CUDA_HOME=/home/Shuang/envs/cuda132 PATH=/home/Shuang/envs/sglang-0.5.22/bin:/home/Shuang/envs/cuda132/bin:$PATH
export HF_HOME=/model/huggingface DG_JIT_CACHE_DIR=/run/user/1008/sg4/dgcache_$MODE MEGA=$MODE
foreign() { for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sort -u); do u=$(ps -o user= -p $p 2>/dev/null); [ -n "$u" ] && [ "$u" != "$(whoami)" ] && echo "$u $p"; done; }
n=0; while [ $n -lt 12 ]; do if [ -n "$(foreign)" ]; then n=0; else n=$((n+1)); fi; sleep 5; done
: > $LOG/$TAG.foreign; ( while true; do foreign >> $LOG/$TAG.foreign; sleep 3; done ) & W=$!
: > "$LOG/$TAG.json"; T0=$(date +%T)   # no stale result from an earlier run
cd $H && timeout 5400 python mega_check.py $LOG/$TAG.json $MODEL "$@" > $LOG/$TAG.log 2>&1; RC=$?
for p in $(ps -u $(whoami) -o pid=,cmd= | awk '/mega_check.py|sglang::/ && !/awk/ {print $1}'); do kill -9 $p 2>/dev/null; done
until [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | while read p; do [ "$(ps -o user= -p $p 2>/dev/null)" = "$(whoami)" ] && echo x; done)" ]; do sleep 5; done
kill $W
python3 - $LOG/$TAG.json $H/results/mega_$TAG.json $RC $T0 $(date +%T) $([ -s $LOG/$TAG.foreign ] && echo false || echo true) <<'EOF'
import json, sys
src, dst, rc, t0, t1, clean = sys.argv[1:7]
try: r = json.load(open(src))
except Exception as e: r = dict(error=str(e))
r.update(rc=int(rc), start=t0, end=t1, clean=clean == 'true')
json.dump(r, open(dst, 'w'))
print('MEGA', dst, 'rc', rc, 'clean', clean, {k: r.get(k) for k in ('buffer_bytes', 'max_total_num_tokens', 'prefill', 'decode')})
EOF
