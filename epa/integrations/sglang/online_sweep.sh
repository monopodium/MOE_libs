#!/bin/bash
# Online (closed-loop, streaming) serving sweep of SGLang + DeepGEMM Mega MoE, with the same
# workloads, points, bench client and CLEAN rules as the mInfer EPA study (mInfer/runs/epa).
#   online_sweep.sh MODEL MODE FRAC...     MODEL: v41 | k3   MODE: base | epa (EPA_BETA, default 6)
# Baseline = SGLang's own DeepGEMM Mega MoE (worst-case ring); EPA = the patched DeepGEMM ring.
# Tries each --mem-fraction-static in turn and keeps the first at which the server starts and
# every point completes without a server death. Run under the GPU flock.
# Results: results/online_<MODEL>_<MODE>_f<FRAC>.jsonl (one line per CLEAN point) + per-request records.
set -u
MODEL=$1; MODE=$2; shift 2
H=$(cd "$(dirname "$0")" && pwd)
E=/home/Shuang/shuangma/mkernel_project/mInfer/runs/epa
LOG=/run/user/1008/sgon; mkdir -p $LOG $H/results
export CUDA_HOME=/home/Shuang/envs/cuda132 PATH=/home/Shuang/envs/sglang-0.5.22/bin:/home/Shuang/envs/cuda132/bin:$PATH
export HF_HOME=/model/huggingface DG_JIT_CACHE_DIR=$LOG/dgcache_$MODE
export SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=${CAP:-8192}
if [ $MODE = epa ]; then
  export PYTHONPATH=$(cd $H/../deepgemm/sgl-DeepGEMM-epa/build && pwd)${PYTHONPATH:+:$PYTHONPATH}
  export DG_EPA_RING_LOAD=${EPA_BETA:-6}
else
  unset DG_EPA_RING_LOAD
fi
if [ $MODEL = v41 ]; then
  M=/model/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/2cba9e42aa026125f3ed06c6d98c1db82f7ca027
  PAR="--dp 8 --enable-dp-attention"; DATA=$E/data_v41
else
  M=$(ls -d /model/huggingface/hub/models--moonshotai--Kimi-K3/snapshots/* | head -1)
  PAR=""; DATA=$E/data     # attention TP 8: DP attention does not fit K3's non-expert weights
fi
PORT=30100
POINTS="sharegpt 64 256
sharegpt 128 512
sharegpt 256 1024
reasoning 128 256
reasoning 256 512
reasoning 64 128 --declare 30000
reasoning 128 256 --declare 30000
reasoning 256 512 --declare 30000
longctx 8 70
longctx 32 70"
foreign() { for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sort -u); do
  u=$(ps -o user= -p $p 2>/dev/null); [ -n "$u" ] && [ "$u" != "$(whoami)" ] && echo "$u $p"; done; }
wait_free() { n=0; while [ $n -lt 12 ]; do if [ -n "$(foreign)" ]; then n=0; else n=$((n+1)); fi; sleep 5; done; }
stop() { for p in $(ps -u $(whoami) -o pid=,cmd= | awk '/sglang.launch_server|sglang::/ && !/awk/ {print $1}'); do kill -9 $p 2>/dev/null; done
  until [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | while read p; do [ "$(ps -o user= -p $p 2>/dev/null)" = "$(whoami)" ] && echo x; done)" ]; do sleep 5; done; }

for F in "$@"; do
  ARM=${MODEL}_${MODE}_f$F; TAG=online_$ARM; SL=$LOG/$TAG.log; OUT=$H/results/$TAG.jsonl; FOR=$LOG/$TAG.foreign
  wait_free
  echo "$(date +%T) start $TAG"
  nohup python -m sglang.launch_server --model-path $M --trust-remote-code --tp 8 --ep 8 $PAR \
     --moe-a2a-backend megamoe --mem-fraction-static $F --context-length 33000 \
     --chunked-prefill-size 65536 --max-prefill-tokens 8192 --served-model-name default \
     --host 127.0.0.1 --port $PORT > $SL 2>&1 &
  SRV=$!
  until grep -q "fired up" $SL || ! kill -0 $SRV 2>/dev/null; do sleep 10; done
  if ! grep -q "fired up" $SL; then echo "$TAG: server did not start"; tail -5 $SL; stop; continue; fi
  grep -E "max_total_num_tokens|KV Cache is allocated|mamba|avail mem" $SL | tail -4 | cut -c1-250
  # warm-up (not recorded): JIT kernels and CUDA graphs are built on first use
  /ssd3/k3/envs/vllm-k3/bin/python $E/bench.py --base http://127.0.0.1:$PORT --data $DATA/sharegpt.json \
    --concurrency 32 --requests 64 --arm warm --out $LOG/warm.jsonl > $LOG/$TAG.warm 2>&1
  ok=1
  while read -r w c n rest; do
    [ -z "$w" ] && continue
    for try in 1 2 3; do
      : > $FOR; ( while kill -0 $SRV 2>/dev/null; do foreign >> $FOR; sleep 5; done ) & S=$!
      /ssd3/k3/envs/vllm-k3/bin/python $E/bench.py --base http://127.0.0.1:$PORT --data $DATA/$w.json \
        --concurrency $c --requests $n $rest --arm $ARM --out $H/results/$TAG.all.jsonl > $LOG/$TAG.last 2>&1
      kill $S 2>/dev/null; wait $S 2>/dev/null
      if ! kill -0 $SRV 2>/dev/null; then echo "$(date +%T) SERVER DIED at $w c=$c"; tail -8 $SL | cut -c1-250; ok=0; break 2; fi
      if [ -s $FOR ]; then echo "$(date +%T) $w c=$c UNCLEAN, retry"; wait_free; continue; fi
      tail -1 $LOG/$TAG.last | tee -a $OUT | cut -c1-260; break
    done
  done <<< "$POINTS"
  stop
  [ $ok = 1 ] && { echo "$(date +%T) $TAG done"; break; }
done
