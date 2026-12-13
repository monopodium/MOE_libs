#!/bin/bash
# Both models, baseline vs EPA beta 6, each at the highest --mem-fraction-static that serves every point.
# Kimi-K3 fractions from the offline study (baseline fails at 0.935, EPA runs it); V4.1 ladder from the top.
H=$(cd "$(dirname "$0")" && pwd)
echo "$(date +%T) online queue start"
# Kimi-K3 first (memory-tight, mInfer's model), then V4.1
bash $H/online_sweep.sh k3  base 0.915 0.895
bash $H/online_sweep.sh k3  epa  0.935 0.915
bash $H/online_sweep.sh v41 base 0.93 0.91 0.89
bash $H/online_sweep.sh v41 epa  0.95 0.93 0.91
echo "ONLINE QUEUE DONE $(date +%T)"
