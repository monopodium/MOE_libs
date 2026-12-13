"""Group a TT_KPROF kernel profile into parts, per phase of the training step.

    python3 kprof_classify.py kprof_*.json   -> one JSON line per file

Input: {"steps": [[[name, start_us, dur_us], ...] per profiled step]} (kernels in start order), or the
older {name: [ms per step, launches per step]} (no order: phase "all" only).
A step is split by position: forward until the first loss-backward kernel, backward until the first
optimizer kernel after that, optimizer to the end; every kernel goes to the phase it starts in, so
FSDP communication on its own stream lands where it is issued. Activation-checkpointing recompute runs
inside backward. Output: {phase: {part: ms per step}}, averaged over the profiled steps.
"""
import json
import re
import sys

PARTS = [   # first match wins
    ('routed', r'dist_moe|dist_grouped_gemm|grouped_gemm|symm_mem|_triton_scale_and_sum|_triton_broadcast_and_scale|'
               r'_triton_.*(dispatch|combine|route|epa|swiglu|gather|scatter|permute|count|plan)|epa|ttp'),
    ('attention', r'sdpa|flash|cudnn|fmha|attention'),
    ('comm', r'nccl'),
    ('optimizer', r'FusedOptimizer'),
    ('foreach', r'multi_tensor_apply'),   # gradient norm, FSDP's foreach copies and scaling
    ('fsdp_copy', r'chunk_cat|split_with_sizes|CatArrayBatchedCopy|converting_copy'),
    ('dense', r'nvjet|gemm|cutlass|sm\d+_xmma|cublas'),
]
LOSS_BWD = r'log_softmax_backward|nll_loss_backward|cross_entropy.*backward'
OPT = r'FusedOptimizer'   # the AdamW step itself; gradient-norm kernels before it stay in backward


def part_of(name):
    for p, pat in PARTS:
        if re.search(pat, name, re.I):
            return p
    return 'other'


def split_step(ev):
    """Index of the first backward and the first optimizer kernel in one step's ordered kernels."""
    b = next(i for i, e in enumerate(ev) if re.search(LOSS_BWD, e[0]))
    o = next(i for i, e in enumerate(ev) if i > b and re.search(OPT, e[0]))
    return b, o


def classify(path):
    d = json.load(open(path))
    if 'steps' not in d:
        out = {'all': {}}
        for name, (ms, n) in d.items():
            out['all'][part_of(name)] = out['all'].get(part_of(name), 0.0) + ms
        return out
    steps = d['steps']
    out = {'forward': {}, 'backward': {}, 'optimizer': {}}
    for ev in steps:
        b, o = split_step(ev)
        for i, (name, _, dur) in enumerate(ev):
            ph = 'forward' if i < b else ('backward' if i < o else 'optimizer')
            p = part_of(name)
            out[ph][p] = out[ph].get(p, 0.0) + dur / 1e3 / len(steps)
    return out


if __name__ == '__main__':
    for f in sys.argv[1:]:
        out = classify(f)
        out = {ph: {k: round(v, 2) for k, v in sorted(parts.items())} for ph, parts in out.items()}
        print(json.dumps(dict(file=f, phases=out,
                              total=round(sum(sum(p.values()) for p in out.values()), 2))))
