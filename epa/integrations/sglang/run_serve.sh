#!/bin/bash
# One serving run: start SGLang (Qwen3-30B-A3B BF16, DP attention 8 + EP 8) with MODE's MoE, wait until
# ready, record the KV pool size, run bench_serving (unless BENCH=0), stop the server.
#   run_serve.sh MODE FRAC TAG [bench_serving args...]
#   MODE: native (SGLang's own MoE) | upstream (DistMOE) | epa (DistMOE on the EPArena pool)
#   FRAC: --mem-fraction-static (the same budget for every MODE; the KV cache gets what is left)
# A watcher records other users' GPU processes; the run is CLEAN only if it saw none.
# Output: one JSON line per run in results/serve.jsonl (server facts + bench_serving's summary).
set -u
MODE=$1; FRAC=$2; TAG=$3; shift 3
H=$(cd "$(dirname "$0")" && pwd)
M=/model/huggingface/hub/models--Qwen--Qwen3-30B-A3B-Instruct-2507/snapshots/0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe
PORT=${PORT:-30020}
LOG=/run/user/1008/sg/$TAG.log; BOUT=/run/user/1008/sg/$TAG.bench.jsonl; FOR=/run/user/1008/sg/$TAG.foreign
OUT=${OUT:-$H/results/serve.jsonl}
mkdir -p /run/user/1008/sg $H/results; : > $LOG; : > $BOUT; : > $FOR
export CUDA_HOME=/home/Shuang/envs/cuda132 PATH=/home/Shuang/envs/sglang-0.5.22/bin:/home/Shuang/envs/cuda132/bin:$PATH
export HF_HOME=/model/huggingface DISTMOE_EPA_ALIGN=0 SGLANG_DISTMOE_TMAX=${TMAX:-16384}
unset SGLANG_DISTMOE_DEBUG
COMMON="--model-path $M --tp 8 --dp 8 --enable-dp-attention --ep 8 --port $PORT --mem-fraction-static $FRAC \
  --chunked-prefill-size $((8 * ${TMAX:-16384})) --max-prefill-tokens ${TMAX:-16384} --cuda-graph-max-bs-decode ${MAXBS:-128}"
if [ "$MODE" = native ]; then
  unset SGLANG_DISTMOE
  ARGS="$COMMON --moe-a2a-backend none"
else
  export SGLANG_DISTMOE=$MODE
  ARGS="$COMMON --moe-a2a-backend megamoe"
fi
foreign() { for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sort -u); do u=$(ps -o user= -p $p 2>/dev/null); [ -n "$u" ] && [ "$u" != "$(whoami)" ] && echo "$u $p"; done; }
( while true; do foreign | sed "s/^/$(date +%T) /" >> $FOR; sleep 3; done ) & W=$!
T0=$(date +%T)
cd $H && nohup python sglang_distmoe.py $ARGS > $LOG 2>&1 &
SRV=$!
until grep -q "fired up" $LOG || ! kill -0 $SRV 2>/dev/null; do sleep 5; done
RC=0
if grep -q "fired up" $LOG; then
  if [ "${BENCH:-1}" = 1 ]; then
    python -m sglang.bench_serving --backend sglang --port $PORT --model $M --tokenizer $M --output-file $BOUT "$@" \
      > /run/user/1008/sg/$TAG.bench.txt 2>&1; RC=$?
  fi
else
  RC=99
fi
T1=$(date +%T)
# stop the server and wait until this run's processes leave the GPUs
for p in $(ps -u $(whoami) -o pid=,cmd= | awk '/sglang_distmoe.py|sglang::/ && !/awk/ {print $1}'); do kill -9 $p 2>/dev/null; done
until [ -z "$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | while read l; do p=${l%%,*}; [ "$(ps -o user= -p $p 2>/dev/null)" = "$(whoami)" ] && echo x; done)" ]; do sleep 5; done
kill $W
CLEAN=true; [ -s $FOR ] && CLEAN=false
python - "$MODE" "$FRAC" "$TAG" "$LOG" "$BOUT" "$CLEAN" "$RC" "$T0" "$T1" "$OUT" "$*" <<'EOF'
import json, re, sys
mode, frac, tag, log, bout, clean, rc, t0, t1, out, bargs = sys.argv[1:12]
text = open(log, errors='replace').read()
kv = [int(x) for x in re.findall(r'max_total_num_tokens=(\d+)', text)]
ctx = [float(x) for x in re.findall(r'DistMOE context: .*?, ([\d.]+) GiB of device memory', text)]
avail = [float(x) for x in re.findall(r'available_gpu_mem=([\d.]+) GB', text)]
rec = dict(tag=tag, mode=mode, mem_fraction_static=float(frac), clean=clean == 'true', rc=int(rc), start=t0, end=t1,
           kv_tokens_per_rank=min(kv) if kv else None, distmoe_ctx_GiB=max(ctx) if ctx else 0.0,
           avail_after_init_GB=min(avail) if avail else None, bench_args=bargs)
try:
    b = [json.loads(l) for l in open(bout)][-1]
    keep = ('duration', 'completed', 'request_throughput', 'input_throughput', 'output_throughput', 'total_throughput',
            'mean_ttft_ms', 'median_ttft_ms', 'p99_ttft_ms', 'mean_tpot_ms', 'median_tpot_ms', 'p99_tpot_ms',
            'mean_itl_ms', 'mean_e2e_latency_ms', 'concurrency', 'max_concurrency')
    rec.update({k: b[k] for k in keep if k in b})
except Exception as e:
    rec['bench_error'] = str(e)[:200]
print('SERVE', json.dumps(rec), flush=True)
with open(out, 'a') as f:
    f.write(json.dumps(rec) + '\n')
EOF
