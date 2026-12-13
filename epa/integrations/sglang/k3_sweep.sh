#!/bin/bash
# Kimi-K3 (attention TP 8, EP 8, Mega MoE): baseline ring vs EPA ring, each at the highest
# --mem-fraction-static it runs at, over prefill-heavy, mixed and decode-heavy workloads.
#   k3_sweep.sh MODE BETA FRAC...   tries each FRAC in turn (one Engine each) and stops at the first failure
# Workloads (all requests at once; lengths after published traces): longdoc 8192/64 (long-document QA or
# summarization), coding 1536/16 (Splitwise coding), chat 512/256 (ShareGPT-like), reasoning 1024/2048.
H=$(cd "$(dirname "$0")" && pwd); cd $H
MODE=$1; BETA=$2; shift 2
# one-shot: titan stage P runs first when its marker exists (queued behind this sweep's GPU lock)
if [ -e /run/user/1008/titan/run_P_first ]; then
  rm -f /run/user/1008/titan/run_P_first; cp ../titan/run_titan.sh /run/user/1008/titan/run_titan_P.sh
  (cd ../titan && TT_HOME=$PWD bash /run/user/1008/titan/run_titan_P.sh lprof15 > /run/user/1008/titan/driver_P.log 2>&1)
  (cd ../titan && TT_HOME=$PWD bash /run/user/1008/titan/run_titan_P.sh ecount > /run/user/1008/titan/driver_Q.log 2>&1)
fi
[ -e /run/user/1008/titan/run_R_first ] && { rm -f /run/user/1008/titan/run_R_first; cp ../titan/run_titan.sh /run/user/1008/titan/run_titan_R.sh; (cd ../titan && TT_HOME=$PWD bash /run/user/1008/titan/run_titan_R.sh krep > /run/user/1008/titan/driver_R.log 2>&1); }
[ -e /run/user/1008/titan/run_P2_first ] && { rm -f /run/user/1008/titan/run_P2_first /run/user/1008/titan/done_P_L15_*; cp ../titan/run_titan.sh /run/user/1008/titan/run_titan_P2.sh; (cd ../titan && TT_HOME=$PWD bash /run/user/1008/titan/run_titan_P2.sh lprof15 > /run/user/1008/titan/driver_P2.log 2>&1); }
M=$(ls -d /model/huggingface/hub/models--moonshotai--Kimi-K3/snapshots/* | head -1)
export MEGA_PAR=tp MEGA_SHARED=0 EPA_BETA=$BETA
export WORKLOADS="longdoc:64:8192:64;coding:256:1536:16;chat:256:512:256;reasoning:128:1024:2048"
for F in "$@"; do
  TAG=k3_${MODE}${BETA:+_b$BETA}_f$F
  ./run_mega.sh $TAG $M $MODE trust_remote_code=True mem_fraction_static=$F
  python3 -c "import json,sys; r=json.load(open('results/mega_$TAG.json')); sys.exit(0 if r.get('rc')==0 and r.get('reasoning') else 1)" || { echo "$TAG failed"; break; }
done
