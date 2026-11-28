#!/bin/bash
# e2e training breakdown at 11 layers (CLEAN per run, as run_e2e3.sh):
#   eager --breakdown: memory per layer (attention / MoE) and per phase (forward, backward, optimizer)
#   graph --prof: per-kernel GPU time of 3 replays (rank 0), classified later
D=/home/Shuang/shuangma/mkernel_project/MOE_libs/epa/integrations/dist_moe
export CUDA_HOME=/home/Shuang/envs/cuda132 PATH=/home/Shuang/envs/cuda132/bin:$PATH DISTMOE_EPA_ALIGN=1 DISTMOE_EPA_TILE=16
unset DISTMOE_TM_REVERSE EPA_DUMP_MAP EPA_PROF EPA_DEBUG_DECISIONS MB_H MB_I CUDA_LAUNCH_BLOCKING
TR="/home/Shuang/envs/deepinfer/bin/torchrun --nproc-per-node 8"
LOG=/run/user/1008/dm/bd; OUT=$D/results/e2e_breakdown.jsonl; mkdir -p $LOG
foreign() { for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sort -u); do u=$(ps -o user= -p $p 2>/dev/null); [ -n "$u" ] && [ "$u" != "$(whoami)" ] && echo "$u $p"; done; }
quiet60() { local n=0; while [ $n -lt 12 ]; do if [ -n "$(foreign)" ]; then n=0; else n=$((n+1)); fi; sleep 5; done; }
cd $D
run() { local name=$1; shift
  [ -e $LOG/done_$name ] && return
  for a in 1 2 3 4 5 6; do
    quiet60
    : > $LOG/f_$name; ( while true; do foreign >> $LOG/f_$name; sleep 2; done ) & W=$!
    t0=$(date +%T)
    timeout 1500 $TR --master-port $((29700 + RANDOM % 90)) e2e_train.py --tag $name --iters 20 --warmup 5 "$@" > $LOG/$name.txt 2>&1; rc=$?
    kill $W; wait $W 2>/dev/null
    [ -s $LOG/f_$name ] && { echo "$t0 $name retry (other user)"; continue; }
    grep -h "^RESULT\|^BREAKDOWN" $LOG/$name.txt | sed "s/^/$name /" >> $OUT
    touch $LOG/done_$name; echo "$t0 $name CLEAN rc=$rc"; return
  done
}
run B11_up_min   --layers 11 --pkg upstream --slot min --breakdown
run B11_epa_s2   --layers 11 --pkg fork --epa 1.25 --breakdown
run B11_epa_p8.3 --layers 11 --pkg fork --epa 2 --pool 8.3 --breakdown
run P11_up_min   --layers 11 --pkg upstream --slot min --graph --prof $LOG/prof_up_min.json
run P11_epa_p8.3 --layers 11 --pkg fork --epa 2 --pool 8.3 --graph --prof $LOG/prof_epa_p8.3.json
run P11_epa_s2   --layers 11 --pkg fork --epa 1.25 --graph --prof $LOG/prof_epa_s2.json
echo BD DONE
