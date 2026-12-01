"""One JSON line for a torchtitan run: per-step metrics from rank 0's log lines, plus a summary.

    python3 parse_log.py TAG LOG RC ARGS
tps is torchtitan's tokens per second per GPU; the summary averages steps after WARMUP (default 5).
"""
import json
import os
import re
import sys

tag, log, rc, args = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
warmup = int(os.environ.get('WARMUP', '5'))
text = re.sub(r'\x1b\[[0-9;]*m', '', open(log, errors='replace').read())
pat = re.compile(r'step:\s+(\d+)\s+loss:\s+([\d.]+)\s+grad_norm:\s+([\d.]+)\s+memory:\s+([\d.]+)GiB\(([\d.]+)%\)'
                 r'\s+tps:\s+([\d,]+)\s+tflops:\s+([\d.]+)')
steps = {}
for m in pat.finditer(text):   # every rank prints the step; loss/tps agree, memory is the max over ranks
    s = int(m.group(1))
    if s in steps:
        steps[s]['mem_GiB'] = max(steps[s]['mem_GiB'], float(m.group(4)))
        steps[s]['mem_pct'] = max(steps[s]['mem_pct'], float(m.group(5)))
    steps.setdefault(s, dict(step=s, loss=float(m.group(2)), grad_norm=float(m.group(3)),
                             mem_GiB=float(m.group(4)), mem_pct=float(m.group(5)),
                             tps=int(m.group(6).replace(',', '')), tflops=float(m.group(7))))
steps = [steps[s] for s in sorted(steps)]
late = [s for s in steps if s['step'] > warmup]
dev = [float(x) for x in re.findall(r'DEVMEM rank=\d+ peak_GiB=([\d.]+)', text)]
err = re.findall(r'\[rank0\]:\s*(\w+(?:Error|Exception)[^\n]*)', text)
alloc = {}
for rk, st, rt in re.findall(r'ALLOC rank=(\d+) step=(\d+) retries=(\d+)', text):
    alloc[int(st)] = max(alloc.get(int(st), 0), int(rt))   # max over ranks
for s in steps:
    if s['step'] in alloc:
        s['alloc_retries'] = alloc[s['step']]
rec = dict(tag=tag, rc=rc, args=args, failed=rc != 0 or not steps, error=err[-1][:300] if err else None,
           n_steps=len(steps), warmup=warmup,
           tps_mean=round(sum(s['tps'] for s in late) / len(late), 1) if late else None,
           tflops_mean=round(sum(s['tflops'] for s in late) / len(late), 2) if late else None,
           peak_mem_GiB=max((s['mem_GiB'] for s in steps), default=None),   # PyTorch allocator only
           dev_peak_GiB=max(dev) if dev else None,   # whole GPU (NVML), max over ranks: includes DistMOE buffers
           dev_ranks=len(dev),
           loss_first=steps[0]['loss'] if steps else None, loss_last=steps[-1]['loss'] if steps else None,
           alloc_retries_total=sum(alloc.values()) if alloc else None,
           steps=steps)
print(json.dumps(rec))
