#!/bin/bash
# One offline-throughput run (SGLang Engine, no HTTP: the client and the streaming detokenizer are not the
# bottleneck): Qwen3-30B-A3B BF16, DP attention 8 + EP 8, MODE's MoE, every request submitted at once, so
# the scheduler runs as many as the KV cache holds.
#   run_offline.sh MODE FRAC TAG [offline_throughput args...]
#   MODE: native | upstream | epa;  FRAC: --mem-fraction-static, the same for every MODE
# CLEAN only if no other user's GPU process was seen. One JSON line per run in $OUT.
set -u
MODE=$1; FRAC=$2; TAG=$3; shift 3
H=$(cd "$(dirname "$0")" && pwd)
M=/model/huggingface/hub/models--Qwen--Qwen3-30B-A3B-Instruct-2507/snapshots/0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe
LOG=/run/user/1008/sg/$TAG.log; RES=/run/user/1008/sg/$TAG.result.jsonl; FOR=/run/user/1008/sg/$TAG.foreign
OUT=${OUT:-$H/results/offline.jsonl}
mkdir -p /run/user/1008/sg $H/results; : > $LOG; : > $RES; : > $FOR
export CUDA_HOME=/home/Shuang/envs/cuda132 PATH=/home/Shuang/envs/sglang-0.5.22/bin:/home/Shuang/envs/cuda132/bin:$PATH
export HF_HOME=/model/huggingface DISTMOE_EPA_ALIGN=0 SGLANG_DISTMOE_TMAX=${TMAX:-16384}
unset SGLANG_DISTMOE_DEBUG
ARGS="--model-path $M --tp 8 --dp 8 --enable-dp-attention --ep 8 --mem-fraction-static $FRAC \
  --chunked-prefill-size $((8 * ${TMAX:-16384})) --max-prefill-tokens ${TMAX:-16384} --cuda-graph-max-bs-decode ${MAXBS:-160}"
if [ "$MODE" = native ]; then unset SGLANG_DISTMOE; ARGS="$ARGS --moe-a2a-backend none"
else export SGLANG_DISTMOE=$MODE; ARGS="$ARGS --moe-a2a-backend megamoe"; fi
foreign() { for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sort -u); do u=$(ps -o user= -p $p 2>/dev/null); [ -n "$u" ] && [ "$u" != "$(whoami)" ] && echo "$u $p"; done; }
( while true; do foreign | sed "s/^/$(date +%T) /" >> $FOR; sleep 3; done ) & W=$!
T0=$(date +%T)
cd $H && timeout 3600 python sglang_distmoe.py offline $ARGS --result-filename $RES "$@" > $LOG 2>&1; RC=$?
T1=$(date +%T)
for p in $(ps -u $(whoami) -o pid=,cmd= | awk '/sglang_distmoe.py|sglang::/ && !/awk/ {print $1}'); do kill -9 $p 2>/dev/null; done
until [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | while read p; do [ "$(ps -o user= -p $p 2>/dev/null)" = "$(whoami)" ] && echo x; done)" ]; do sleep 5; done
kill $W
CLEAN=true; [ -s $FOR ] && CLEAN=false
python - "$MODE" "$FRAC" "$TAG" "$LOG" "$RES" "$CLEAN" "$RC" "$T0" "$T1" "$OUT" "$*" <<'EOF'
import json, re, sys, statistics as st
mode, frac, tag, log, res, clean, rc, t0, t1, out, bargs = sys.argv[1:12]
text = open(log, errors='replace').read()
kv = [int(x) for x in re.findall(r'max_total_num_tokens=(\d+)', text)]
ctx = [float(x) for x in re.findall(r'DistMOE context: .*?, ([\d.]+) GiB of device memory', text)]
# decode batches of rank 0: requests running and KV use
dec = [(int(a), float(b)) for a, b in re.findall(r'DP0 TP0 EP0\] Decode batch, #running-req: (\d+), #token: \d+, token usage: ([\d.]+)', text)]
rec = dict(tag=tag, mode=mode, mem_fraction_static=float(frac), clean=clean == 'true', rc=int(rc), start=t0, end=t1,
           kv_tokens_per_rank=min(kv) if kv else None, distmoe_ctx_GiB=max(ctx) if ctx else 0.0,
           rank0_running_max=max(d[0] for d in dec) if dec else None,
           rank0_running_median=st.median(d[0] for d in dec) if dec else None,
           rank0_kv_usage_max=max(d[1] for d in dec) if dec else None, bench_args=bargs)
try:
    rec.update(json.loads(open(res).read().strip().splitlines()[-1]))
except Exception as e:
    rec['bench_error'] = str(e)[:200]
print('OFFLINE', json.dumps(rec), flush=True)
with open(out, 'a') as f:
    f.write(json.dumps(rec) + '\n')
EOF
