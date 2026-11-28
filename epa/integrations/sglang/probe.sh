#!/bin/bash
# KV pool size of upstream and EPA DistMOE at one memory budget (no benchmark)
cd "$(dirname "$0")"
BENCH=0 OUT=results/probe.jsonl ./run_serve.sh upstream ${1:-0.25} probe_up
BENCH=0 OUT=results/probe.jsonl ./run_serve.sh epa ${1:-0.25} probe_epa
