#!/bin/bash
# EPA host fallback experiments (CLEAN per run: 60 s with no other user's GPU process before, watched every
# 2 s, redone if one appears). Every run (failed or not) leaves one JSON line in $OUT.
#   exp1: imbalance sweep, hot{p} routing (GPU 0 receives 1 + 7p x balanced), 4 layers, graph
#   exp2: pool sweep, uniform routing, EPA window 1.25 with the host fallback, 4 layers, graph
D=/home/Shuang/shuangma/mkernel_project/MOE_libs/epa/integrations/dist_moe
export CUDA_HOME=/home/Shuang/envs/cuda132 PATH=/home/Shuang/envs/cuda132/bin:$PATH DISTMOE_EPA_ALIGN=1 DISTMOE_EPA_TILE=16
unset DISTMOE_TM_REVERSE EPA_DUMP_MAP EPA_PROF EPA_DEBUG_DECISIONS MB_H MB_I CUDA_LAUNCH_BLOCKING
TR="/home/Shuang/envs/deepinfer/bin/torchrun --nproc-per-node 8"
OUT=$D/results/host_fallback.jsonl; LOG=/run/user/1008/dm/hx; DUMP=/run/user/1008/dm/hxdump; mkdir -p $LOG $DUMP
foreign() { for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sort -u); do u=$(ps -o user= -p $p 2>/dev/null); [ -n "$u" ] && [ "$u" != "$(whoami)" ] && echo "$u $p"; done; }
quiet60() { local n=0; while [ $n -lt 12 ]; do if [ -n "$(foreign)" ]; then n=0; else n=$((n+1)); fi; sleep 5; done; }
cd $D
run() { local name=$1 exp=$2; shift 2
  [ -e $LOG/done_$name ] && { echo "$name already done"; return; }
  for a in 1 2 3 4 5 6; do
    quiet60
    : > $LOG/f_$name; ( while true; do foreign >> $LOG/f_$name; sleep 2; done ) & W=$!
    t0=$(date +%T)
    timeout 3000 $TR --master-port $((29500 + RANDOM % 90)) epa_train.py --tag $name --dump $DUMP/$name "$@" > $LOG/$name.txt 2>&1; rc=$?
    kill $W; wait $W 2>/dev/null
    [ -s $LOG/f_$name ] && { echo "$t0 $name retry (other user)"; continue; }
    if [ $rc = 0 ]; then
      grep -h "^RESULT" $LOG/$name.txt | head -1 | cut -c8- | python3 -c "import json,sys; r=json.loads(sys.stdin.read()); r['exp']='$exp'; r['failed']=False; print(json.dumps(r))" >> $OUT
      echo "$t0 $name CLEAN ok"
    else
      why=$(grep -h "exceeded\|ValueError\|RuntimeError\|out of memory\|invalid" $LOG/$name.txt | head -1 | sed 's/"/'"'"'/g' | cut -c1-300)
      python3 -c "import json,sys; print(json.dumps(dict(tag='$name', exp='$exp', failed=True, rc=$rc, reason=sys.argv[1], args=sys.argv[2])))" "$why" "$*" >> $OUT
      echo "$t0 $name CLEAN FAILED rc=$rc: $why"
    fi
    touch $LOG/done_$name; return
  done
  echo "$name GAVE UP"
}
P="--layers 4 --iters 10 --warmup 3 --graph"
SLOW="--layers 4 --iters 3 --warmup 1 --graph"   # tier C (frames in host memory): seconds per step
# exp1: imbalance 1, 2, 4, 6, 8 x
for p in 0.0 0.143 0.429 0.714 1.0; do
  run e1_up8_h$p   exp1 $P --pkg upstream --routing hot$p --slot min --factor 8
  run e1_up2_h$p   exp1 $P --pkg upstream --routing hot$p --slot min --factor 2
  run e1_epa_h$p   exp1 $P --pkg fork --epa 1.25 --pool 2.0 --routing hot$p
  run e1_host_h$p  exp1 $P --pkg fork --epa 1.25 --pool 0.25 --host --routing hot$p
done
# exp2: pool sweep, uniform
for pool in 11.09 4 2.0 1.0 0.5 0.25; do
  run e2_host_p$pool exp2 $P --pkg fork --epa 1.25 --pool $pool --host --routing hot0.0
done
for pool in 0.15 0.1; do
  run e2_host_p$pool exp2 $SLOW --pkg fork --epa 1.25 --pool $pool --host --routing hot0.0
done
run e2_nohost_p1.0 exp2 $P --pkg fork --epa 1.25 --pool 1.0 --routing hot0.0
echo HOST DONE
