#!/bin/bash
# Why does EPA's extra memory help chat more than reasoning? Baseline at 0.915 vs EPA beta=6 at 0.935,
# 3 runs each (interleaved), chat and reasoning only, with SGLang's scheduler log on (log_level=info)
# so the log records the KV and mamba-state pool sizes, max_running_requests and #running-req per batch.
# Same synthetic workloads as k3_sweep.sh. Results: results/mega_k3r<i>_*.json, logs /run/user/1008/sg4/.
H=$(cd "$(dirname "$0")" && pwd); cd $H
M=$(ls -d /model/huggingface/hub/models--moonshotai--Kimi-K3/snapshots/* | head -1)
export MEGA_PAR=tp MEGA_SHARED=0
export WORKLOADS="chat:256:512:256;reasoning:128:1024:2048"
for i in 1 2 3; do
  EPA_BETA= ./run_mega.sh k3r${i}_base_f0.915 $M base trust_remote_code=True mem_fraction_static=0.915 log_level=info
  EPA_BETA=6.0 ./run_mega.sh k3r${i}_epa_b6.0_f0.935 $M epa trust_remote_code=True mem_fraction_static=0.935 log_level=info
done
echo "K3 RERUN DONE $(date +%T)"
