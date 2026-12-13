#!/bin/bash
# TorchTitan + DistMOE experiments: DeepSeek-V3 (real weights, first TT_LAYERS layers), 8 GPUs, EP 8 + FSDP 8.
#   run_titan.sh step2    one run each of native / baseline / EPA at 8 layers (results/titan_step2.jsonl)
#   run_titan.sh repeat   A: 3 runs each of native, baseline, EPA with the baseline's DistMOE memory
#                         (pool 11.625 GiB) and EPA small (window 1.25, pool 3 GiB), 8 layers
#   run_titan.sh layers   B: no activation checkpointing; add MoE layers until the run fails, for
#                         baseline and EPA small: how many MoE layers each fits
#   run_titan.sh ac L     C: at L layers, every activation-checkpointing policy (none, attn, full) for
#                         baseline and EPA small: what each needs to fit and how fast it then runs
# Second round (CUDA graphs, at most 32 documents per microbatch as torchtitan's 671B Dist-MoE recipe,
# DISTMOE_EPA_ALIGN=0: no pad rows, the package default; A-C above ran eager with ALIGN=1):
#   run_titan.sh speed    D: 8 layers, 3 runs each of baseline, baseline with the minimum slot (every MoE
#                         layer recomputes), EPA small, EPA with the baseline's memory; plus one eager
#                         run each that counts the MoE layers recomputing (TT_DIAG=1)
#   run_titan.sh gdepth   E: no activation checkpointing; add layers until the run fails, for baseline,
#                         baseline-min and EPA small
#   run_titan.sh calib    H: 8 layers, EPA's pool lowered until its whole-GPU peak matches baseline's
#                         (D: EPA at pool 11.625 peaked 2.7 GiB above baseline); 3 runs each of baseline,
#                         EPA pool 8.875 and 9.5, plus eager runs counting the recomputing MoE layers
#   run_titan.sh acretry  I: experiment C's baseline at 16 layers with attn and full activation
#                         checkpointing again (eager, as C), with PyTorch allocator retries per step (TT_ALLOC=1)
#   run_titan.sh prof15   J: G's configs at 15 layers again, eager with the same document cap, timing each
#                         step's phases on the GPU (TT_PROF=1): forward, activation-checkpointing recompute,
#                         DistMOE backward with and without its own recompute, optimizer
#   run_titan.sh g15s8    K: G again with baseline's scratch_capacity_factor 8 (any routing fits; 4 is
#                         torchtitan's default). Baseline runs with full activation checkpointing; if it does
#                         not fit, its activation slot is lowered until it does. EPA's pool is then set so its
#                         whole-GPU peak matches baseline's (G: the peak moves 1:1 with the pool). One run each of
#                         baseline, EPA small and that EPA pool, plus eager runs counting MoE recompute
#   run_titan.sh kprof15  L: K's three configs (baseline scratch 8 slot 8.625 GiB full AC, EPA small, EPA pool
#                         6.125 GiB), CUDA graphs, with a kernel profile of 3 steps (TT_KPROF, results/kprof_*.json)
#   run_titan.sh epaac15  M: EPA small and EPA pool 6.125 GiB at 15 layers with full activation checkpointing
#                         (K ran them without), CUDA graphs, with kernel profiles, plus eager recompute counts
#   run_titan.sh epaacbig N: EPA with full activation checkpointing and a pool raised until its whole-GPU peak
#                         reaches baseline's in K (M at pool 6.125 peaked 14.9 GiB lower): tries 21, 20, 19 GiB
#   run_titan.sh kprofo   O: kernel profiles in start order (forward / backward / optimizer split) of K's and M's
#                         configs at 15 layers (N's runs record the same profile), CUDA graphs (results/kprofo_*.json)
#   run_titan.sh lprof15  P: per-layer attention / FFN time, forward and backward (TT_LPROF=1, eager with the same
#                         document cap) for K's, M's and N's configs at 15 layers
#   run_titan.sh ecount   Q: E's cells at 11-14 layers again, eager with the same document cap, counting the MoE
#                         layers that recompute (TT_DIAG=1)
#   run_titan.sh krep     R: runs 2 and 3 of K's, M's and N's six configs at 15 layers (run 1 is K, M, N),
#                         interleaved, CUDA graphs, no profiler
#   run_titan.sh g15      G: 15 layers, where baseline does not fit even when every MoE layer recomputes
#                         (E). EPA's pool is raised from 3 GiB in 0.5 GiB steps while it fits; then 3 runs
#                         each of EPA small, EPA with the largest pool that fit, and baseline with attn and
#                         full activation checkpointing; plus eager runs counting the recomputing MoE layers
# Memory: parse_log.py records PyTorch's peak (TorchTitan's 'memory') and the whole-GPU peak from NVML
# (dev_peak_GiB); only the latter includes DistMOE's buffers and EPA's pool.
# CLEAN per run (as dist_moe/run_host.sh): 60 s with no other user's GPU process before, watched every
# 2 s, redone if one appears. Logs in /run/user/1008/titan; one JSON line per run in results/titan_<stage>.jsonl.
H=${TT_HOME:-$(cd "$(dirname "$0")" && pwd)}   # TT_HOME: the repo dir when a snapshot copy of this script runs
export CUDA_HOME=/home/Shuang/envs/cuda132 PATH=/home/Shuang/envs/cuda132/bin:$PATH
export DISTMOE_EPA_ALIGN=${DISTMOE_EPA_ALIGN:-1} DISTMOE_EPA_TILE=16
case $1 in speed|gdepth|g15|calib|prof15|g15s8|kprof15|epaac15|epaacbig|kprofo|kprofr|lprof15|ecount|krep) export DISTMOE_EPA_ALIGN=0 TT_GRAPH=1;; esac
STAGE=$1
LOG=/run/user/1008/titan; OUT=$H/results/titan_$STAGE.jsonl; mkdir -p $LOG $H/results
foreign() { for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sort -u); do u=$(ps -o user= -p $p 2>/dev/null); [ -n "$u" ] && [ "$u" != "$(whoami)" ] && echo "$u $p"; done; }
quiet60() { local n=0; while [ $n -lt 12 ]; do if [ -n "$(foreign)" ]; then n=0; else n=$((n+1)); fi; sleep 5; done; }
cd $H
# run NAME VAR=VALUE...: one CLEAN run; returns 0 if it trained every step
run() { local name=$1; shift
  if [ ! -e $LOG/done_$name ]; then
    local ok=0
    for a in 1 2 3 4 5 6; do
      quiet60
      : > $LOG/f_$name; ( while true; do foreign >> $LOG/f_$name; sleep 2; done ) & W=$!
      t0=$(date +%T)
      env "$@" timeout 3600 /home/Shuang/envs/titan/bin/python -m torch.distributed.run --nproc-per-node 8 \
        --master-port $((29800 + RANDOM % 90)) titan_distmoe.py --output-dir $LOG/out_$name > $LOG/$name.txt 2>&1; rc=$?
      kill $W; wait $W 2>/dev/null
      # a failed run can leave workers behind: wait until this user's processes leave the GPUs
      until [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | while read p; do [ "$(ps -o user= -p $p 2>/dev/null)" = "$(whoami)" ] && echo x; done)" ]; do sleep 5; done
      [ -s $LOG/f_$name ] && { echo "$t0 $name retry (other user)"; continue; }
      python3 $H/parse_log.py $name $LOG/$name.txt $rc "$*" >> $OUT
      touch $LOG/done_$name; ok=1; echo "$t0 $name CLEAN rc=$rc"; break
    done
    [ $ok = 1 ] || { echo "$name GAVE UP"; return 2; }
  fi
  python3 -c "import json,sys; r=[json.loads(l) for l in open('$OUT') if json.loads(l)['tag']=='$name'][-1]; sys.exit(1 if r['failed'] else 0)"
}
EPA_SMALL="EPA_WINDOW=1.25 EPA_POOL_GIB=3"
POOL_SAME=11.625   # baseline's DistMOE device buffer at 8 layers (memory plan: slots 5.625 + scratch 6.0 GiB)
case $STAGE in
step2)
  for p in native baseline epa; do run s2_$p PKG=$p TT_STEPS=20; done ;;
repeat)
  for r in 1 2 3; do
    run A_native_r$r   PKG=native   TT_STEPS=20
    run A_baseline_r$r PKG=baseline TT_STEPS=20
    run A_epasame_r$r  PKG=epa      TT_STEPS=20 EPA_POOL_GIB=$POOL_SAME
    run A_epasmall_r$r PKG=epa      TT_STEPS=20 $EPA_SMALL
  done ;;
layers)
  for p in baseline epasmall; do
    cfg="PKG=$p"; [ $p = epasmall ] && cfg="PKG=epa $EPA_SMALL"
    for L in $(seq ${LMIN:-13} 1 40); do
      run B_${p}_L$L $cfg TT_LAYERS=$L TT_STEPS=10 || { echo "$p fails at $L layers"; break; }
    done
  done ;;
ac)
  L=$2
  for p in baseline epasmall; do for ac in none attn full; do
    cfg="PKG=$p"; [ $p = epasmall ] && cfg="PKG=epa $EPA_SMALL"
    run C_${p}_L${L}_$ac $cfg TT_LAYERS=$L TT_AC=$ac TT_STEPS=20
  done; done ;;
speed)
  for r in 1 2 3; do
    run D_baseline_r$r PKG=baseline
    run D_basemin_r$r  PKG=baseline TT_SLOTF=0
    run D_epasmall_r$r PKG=epa $EPA_SMALL
    run D_epasame_r$r  PKG=epa EPA_WINDOW=1.25 EPA_POOL_GIB=$POOL_SAME
  done
  run D_baseline_count PKG=baseline TT_GRAPH=0 TT_MAXDOC=32 TT_DIAG=1 TT_STEPS=10
  run D_basemin_count  PKG=baseline TT_SLOTF=0 TT_GRAPH=0 TT_MAXDOC=32 TT_DIAG=1 TT_STEPS=10
  run D_epasmall_count PKG=epa $EPA_SMALL TT_GRAPH=0 TT_MAXDOC=32 TT_DIAG=1 TT_STEPS=10
  run D_epasame_count  PKG=epa EPA_WINDOW=1.25 EPA_POOL_GIB=$POOL_SAME TT_GRAPH=0 TT_MAXDOC=32 TT_DIAG=1 TT_STEPS=10 ;;
gdepth)
  for p in baseline basemin epasmall; do
    cfg="PKG=$p"; [ $p = basemin ] && cfg="PKG=baseline TT_SLOTF=0"; [ $p = epasmall ] && cfg="PKG=epa $EPA_SMALL"
    for L in $(seq ${LMIN:-11} 1 40); do
      run E_${p}_L$L $cfg TT_LAYERS=$L TT_STEPS=10 || { echo "$p fails at $L layers"; break; }
    done
  done ;;
g15)
  best=3
  for P in 3.5 4 4.5 5 5.5 6 6.5 7; do
    run G_L15_epapool${P}_probe PKG=epa TT_LAYERS=15 EPA_WINDOW=1.25 EPA_POOL_GIB=$P TT_STEPS=10 || break; best=$P
  done
  echo "largest EPA pool that fits at 15 layers: $best GiB"
  for r in 1 2 3; do
    run G_L15_epasmall_r$r         PKG=epa TT_LAYERS=15 $EPA_SMALL
    run G_L15_epapool${best}_r$r   PKG=epa TT_LAYERS=15 EPA_WINDOW=1.25 EPA_POOL_GIB=$best
    run G_L15_baseattn_r$r         PKG=baseline TT_LAYERS=15 TT_AC=attn
    run G_L15_basefull_r$r         PKG=baseline TT_LAYERS=15 TT_AC=full
  done
  run G_L15_epasmall_count       PKG=epa TT_LAYERS=15 $EPA_SMALL TT_GRAPH=0 TT_MAXDOC=32 TT_DIAG=1 TT_STEPS=10
  run G_L15_epapool${best}_count PKG=epa TT_LAYERS=15 EPA_WINDOW=1.25 EPA_POOL_GIB=$best TT_GRAPH=0 TT_MAXDOC=32 TT_DIAG=1 TT_STEPS=10 ;;
calib)
  for r in 1 2 3; do
    run H_baseline_r$r PKG=baseline
    for P in 8.875 9.5; do run H_epapool${P}_r$r PKG=epa EPA_WINDOW=1.25 EPA_POOL_GIB=$P; done
  done
  for P in 8.875 9.5; do run H_epapool${P}_count PKG=epa EPA_WINDOW=1.25 EPA_POOL_GIB=$P TT_GRAPH=0 TT_MAXDOC=32 TT_DIAG=1 TT_STEPS=10; done ;;
acretry)
  for ac in attn full; do run I_baseline_L16_${ac} PKG=baseline TT_LAYERS=16 TT_AC=$ac TT_STEPS=20 TT_ALLOC=1; done
  run I_epasmall_L16_none PKG=epa $EPA_SMALL TT_LAYERS=16 TT_AC=none TT_STEPS=20 TT_ALLOC=1 ;;
prof15)
  P="TT_LAYERS=15 TT_GRAPH=0 TT_MAXDOC=32 TT_PROF=1 TT_STEPS=12"
  run J_L15_basefull PKG=baseline TT_AC=full $P
  run J_L15_epasmall PKG=epa $EPA_SMALL $P
  run J_L15_epapool6.5 PKG=epa EPA_WINDOW=1.25 EPA_POOL_GIB=6.5 $P ;;
g15s8)
  peak() { python3 -c "import json; r=[json.loads(l) for l in open('$OUT') if json.loads(l)['tag']=='$1'][-1]; print(r['dev_peak_GiB'])"; }
  B="PKG=baseline TT_LAYERS=15 TT_AC=full TT_SCRATCH=8"
  if run K_L15_base8_probe $B TT_STEPS=10; then BS=""; BTAG=base8
  else
    BS=none
    for SL in 8.625 8.125 7.625 7.125 6.625 6.125 5.125 4.125 3.125; do
      run K_L15_base8_slot${SL}_probe $B TT_SLOT_GIB=$SL TT_STEPS=10 && { BS=$SL; break; }
    done
    [ $BS = none ] && { echo "baseline with scratch 8 does not fit at 15 layers"; exit 1; }
    BTAG=base8_slot$BS; B="$B TT_SLOT_GIB=$BS"
  fi
  echo "baseline config: $B"
  for r in 1; do run K_L15_${BTAG}_r$r $B; done
  BP=$(python3 -c "import json; v=[json.loads(l)['dev_peak_GiB'] for l in open('$OUT') if json.loads(l)['tag'].startswith('K_L15_${BTAG}_r')]; print(max(v))")
  # G: EPA pool 3 GiB peaks at 264.96 GiB and the peak moves 1:1 with the pool; round down to 1/8 GiB
  P=$(python3 -c "print(max(3.0, int((3.0 + $BP - 264.96) * 8) / 8))")
  echo "baseline peak $BP GiB -> EPA pool $P GiB"
  for r in 1; do
    run K_L15_epasmall_r$r PKG=epa TT_LAYERS=15 $EPA_SMALL
    run K_L15_epapool${P}_r$r PKG=epa TT_LAYERS=15 EPA_WINDOW=1.25 EPA_POOL_GIB=$P
  done
  C="TT_GRAPH=0 TT_MAXDOC=32 TT_DIAG=1 TT_STEPS=10"
  run K_L15_${BTAG}_count $B $C
  run K_L15_epapool${P}_count PKG=epa TT_LAYERS=15 EPA_WINDOW=1.25 EPA_POOL_GIB=$P $C ;;
kprof15)
  K="TT_LAYERS=15 TT_STEPS=20"
  run L_L15_base8_slot8.625 PKG=baseline TT_AC=full TT_SCRATCH=8 TT_SLOT_GIB=8.625 $K TT_KPROF=$H/results/kprof_L15_base8_slot8.625.json
  run L_L15_epasmall PKG=epa $EPA_SMALL $K TT_KPROF=$H/results/kprof_L15_epasmall.json
  run L_L15_epapool6.125 PKG=epa EPA_WINDOW=1.25 EPA_POOL_GIB=6.125 $K TT_KPROF=$H/results/kprof_L15_epapool6.125.json ;;
epaac15)
  K="TT_LAYERS=15 TT_AC=full"
  run M_L15_epasmall_full PKG=epa $EPA_SMALL $K TT_KPROF=$H/results/kprof_L15_epasmall_full.json
  run M_L15_epapool6.125_full PKG=epa EPA_WINDOW=1.25 EPA_POOL_GIB=6.125 $K TT_KPROF=$H/results/kprof_L15_epapool6.125_full.json
  C="TT_GRAPH=0 TT_MAXDOC=32 TT_DIAG=1 TT_STEPS=10"
  run M_L15_epasmall_full_count PKG=epa $EPA_SMALL $K $C
  run M_L15_epapool6.125_full_count PKG=epa EPA_WINDOW=1.25 EPA_POOL_GIB=6.125 $K $C ;;
epaacbig)
  K="PKG=epa EPA_WINDOW=1.25 TT_LAYERS=15 TT_AC=full"
  for P in 21 20 19; do
    run N_L15_epapool${P}_full $K EPA_POOL_GIB=$P TT_KPROF=$H/results/kprofo_L15_epapool${P}_full.json && break
  done
  run N_L15_epapool${P}_full_count $K EPA_POOL_GIB=$P TT_GRAPH=0 TT_MAXDOC=32 TT_DIAG=1 TT_STEPS=10 ;;
kprofo)
  R=$H/results/kprofo_L15
  E="PKG=epa EPA_WINDOW=1.25 TT_LAYERS=15"
  run O_L15_base8_slot8.625_full PKG=baseline TT_LAYERS=15 TT_AC=full TT_SCRATCH=8 TT_SLOT_GIB=8.625 TT_KPROF=${R}_base8_slot8.625_full.json
  run O_L15_epasmall_none $E EPA_POOL_GIB=3 TT_KPROF=${R}_epasmall_none.json
  run O_L15_epapool6.125_none $E EPA_POOL_GIB=6.125 TT_KPROF=${R}_epapool6.125_none.json
  run O_L15_epasmall_full $E EPA_POOL_GIB=3 TT_AC=full TT_KPROF=${R}_epasmall_full.json
  run O_L15_epapool6.125_full $E EPA_POOL_GIB=6.125 TT_AC=full TT_KPROF=${R}_epapool6.125_full.json ;;
kprofr)
  # 2026-12-08: O's kernel profile again for K's baseline and EPA pool 6.125 GiB (no checkpointing), 3 runs each,
  # CUDA graphs: per-phase GPU kernel time of the real config, to check that forward compute is the same
  # (P's eager CUDA-event intervals include communication waits)
  R=$H/results/kprofr_L15
  for r in 1 2 3; do
    run Or_L15_base8_slot8.625_full_r$r PKG=baseline TT_LAYERS=15 TT_AC=full TT_SCRATCH=8 TT_SLOT_GIB=8.625 TT_KPROF=${R}_base8_slot8.625_full_r$r.json
    run Or_L15_epapool6.125_none_r$r PKG=epa EPA_WINDOW=1.25 TT_LAYERS=15 EPA_POOL_GIB=6.125 TT_KPROF=${R}_epapool6.125_none_r$r.json
  done ;;
lprof15)
  L="TT_LAYERS=15 TT_GRAPH=0 TT_MAXDOC=32 TT_LPROF=1 TT_STEPS=12"
  E="PKG=epa EPA_WINDOW=1.25"
  run P_L15_base8_slot8.625_full PKG=baseline TT_AC=full TT_SCRATCH=8 TT_SLOT_GIB=8.625 $L
  run P_L15_epasmall_none $E EPA_POOL_GIB=3 $L
  run P_L15_epapool6.125_none $E EPA_POOL_GIB=6.125 $L
  run P_L15_epapool6.125_full $E EPA_POOL_GIB=6.125 TT_AC=full $L
  P=$(python3 -c "import json; r=[json.loads(l) for l in open('$H/results/titan_epaacbig.jsonl')]; ok=[x['tag'] for x in r if not x['failed'] and not x['tag'].endswith('_count')]; print(ok[-1].split('epapool')[1].split('_')[0] if ok else '')" 2>/dev/null)
  [ -n "$P" ] && run P_L15_epapool${P}_full $E EPA_POOL_GIB=$P TT_AC=full $L ;;
ecount)
  for L in 11 12 13 14; do
    C="TT_LAYERS=$L TT_GRAPH=0 TT_MAXDOC=32 TT_DIAG=1 TT_STEPS=10"
    run Q_baseline_L${L}_count PKG=baseline $C
    run Q_basemin_L${L}_count PKG=baseline TT_SLOTF=0 $C
    run Q_epasmall_L${L}_count PKG=epa $EPA_SMALL $C
  done ;;
krep)
  E="PKG=epa EPA_WINDOW=1.25 TT_LAYERS=15"
  for r in 2 3; do
    run R_L15_base8_slot8.625_full_r$r PKG=baseline TT_LAYERS=15 TT_AC=full TT_SCRATCH=8 TT_SLOT_GIB=8.625
    run R_L15_epasmall_none_r$r $E EPA_POOL_GIB=3
    run R_L15_epapool6.125_none_r$r $E EPA_POOL_GIB=6.125
    run R_L15_epasmall_full_r$r $E EPA_POOL_GIB=3 TT_AC=full
    run R_L15_epapool6.125_full_r$r $E EPA_POOL_GIB=6.125 TT_AC=full
    run R_L15_epapool21_full_r$r $E EPA_POOL_GIB=21 TT_AC=full
  done ;;
esac
echo "TITAN $STAGE DONE"
