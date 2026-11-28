"""DistMOE forward-only (inference) memory and latency: upstream inference context, upstream training
context under no_grad, and the EPA fork (training context under no_grad, small pool).

torchrun --nproc-per-node 8 infer_bench.py --mode epa --tokens 16384,64
Shape defaults to Qwen3-30B-A3B's MoE (H 2,048, I 768, 128 experts, top-8). One JSON line per token count.
"""
import argparse
import json
import os
import statistics as st
import sys

import torch
import torch.distributed as dist

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOTS = {'upstream': os.environ.get('DIST_MOE_UPSTREAM', os.path.join(_HERE, '../../../dist_moe')),
         'fork': os.path.join(_HERE, 'dist_moe-epa')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['up_infer', 'up_train', 'epa', 'epa_infer'])
    ap.add_argument('--tokens', default='16384,64', help='per-GPU tokens per call (the first is the max)')
    ap.add_argument('--H', type=int, default=2048)
    ap.add_argument('--I', type=int, default=768)
    ap.add_argument('--E', type=int, default=128)
    ap.add_argument('--K', type=int, default=8)
    ap.add_argument('--layers', type=int, default=48)
    ap.add_argument('--factor', type=float, default=8.0, help='routing guarantee (device scratch capacity factor)')
    ap.add_argument('--window', type=float, default=1.25)
    ap.add_argument('--pool', type=float, default=0.0)
    ap.add_argument('--graph', action='store_true')
    ap.add_argument('--iters', type=int, default=20)
    ap.add_argument('--out', default='')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    sys.path.insert(0, ROOTS['upstream' if a.mode.startswith('up') else 'fork'])
    import dist_moe

    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', device_id=torch.device('cuda', rank))
    R = dist.get_world_size()
    toks = [int(t) for t in a.tokens.split(',')]
    Tmax, H, I, E, K, L = max(toks), a.H, a.I, a.E, a.K, a.layers
    kw = dict(max_num_local_input_tokens=Tmax, hidden_dim=H, intermediate_dim=I, top_k=K, num_experts=E,
              max_moe_layers_per_activation_slot=1, device_scratch_capacity_factor=a.factor)
    if a.mode in ('up_infer', 'epa_infer'):
        kw.update(inference=True, num_activation_slots=0)
    if a.mode in ('epa', 'epa_infer'):
        kw['epa'] = dist_moe.api.EpaConfig(window_factor=a.window, **(dict(pool_bytes=int(a.pool * 2**30)) if a.pool else {}))
    torch.cuda.synchronize()
    m0 = torch.cuda.memory_allocated()
    ctx = dist_moe.create_context(group=dist.group.WORLD, config=dist_moe.Config(**kw), device=torch.device('cuda', rank))
    torch.cuda.synchronize()
    tp = getattr(ctx.activation_buffer, 'ttp', None) if ctx.activation_buffer is not None else None
    plan = ctx.memory_plan
    comm = sum(b.hdl.buffer_size if hasattr(b.hdl, 'buffer_size') else b.local().numel() * b.local().element_size()
               for b in (ctx.buffers.routing, ctx.buffers.dispatch, ctx.buffers.combine))
    dm_bytes = tp.num_pages * tp.pool.page_bytes() if tp is not None else plan.total_device_buffer_bytes + comm
    ctx_alloc = torch.cuda.memory_allocated() - m0

    gen = torch.Generator(device='cuda').manual_seed(100 + rank)
    El = E // R
    ws = [(torch.randn(El, 2 * I, H, dtype=torch.bfloat16, device='cuda', generator=gen) * 0.02,
           torch.randn(El, H, I, dtype=torch.bfloat16, device='cuda', generator=gen) * 0.02) for _ in range(L)]
    for T in toks:
        x = torch.randn(T, H, dtype=torch.bfloat16, device='cuda', generator=gen) * 0.1
        router = torch.randn(T, E, device='cuda', generator=gen)
        w, idx = router.topk(K, dim=-1)
        scores = torch.softmax(w, dim=-1)

        def fwd():
            ctx.reset()
            out = x
            with torch.no_grad():
                for w13, w2 in ws:
                    out = out + dist_moe.routed_experts(out, idx, scores, w13, w2, ctx)
            return out

        ref = fwd().clone()
        torch.cuda.synchronize()
        if os.environ.get('INF_PROF') and rank == 0 and T == min(toks):
            from torch.profiler import ProfilerActivity, profile
            for _ in range(3):
                fwd()
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                fwd(); torch.cuda.synchronize()
            ev = [e for e in prof.key_averages() if e.device_type.name == 'CUDA']
            ev.sort(key=lambda e: -e.device_time_total)
            print('PROF kernels', sum(e.count for e in ev), 'gpu_us', round(sum(e.device_time_total for e in ev), 1))
            for e in ev[:25]:
                print('PROF', f'{e.count:5d} {e.device_time_total:9.1f} us  {e.key[:110]}')
        run = fwd
        if a.graph:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    fwd()
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            r0, a0 = torch.cuda.memory_reserved(), torch.cuda.memory_allocated()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                cap = fwd()
            torch.cuda.synchronize()
            if rank == 0:
                print('GRAPHMEM', a.mode, T, 'reserved +%.3f GiB' % ((torch.cuda.memory_reserved() - r0) / 2**30),
                      'allocated +%.3f GiB' % ((torch.cuda.memory_allocated() - a0) / 2**30), flush=True)
            run = g.replay
        for _ in range(3):
            run()
        torch.cuda.synchronize()
        times = []
        for _ in range(a.iters):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record(); run(); e.record(); e.synchronize()
            times.append(s.elapsed_time(e))
        h = ref.float().view(-1)
        fp = torch.tensor([h.sum().item(), h.abs().sum().item()], device='cuda', dtype=torch.float64)
        dist.all_reduce(fp)
        med = torch.tensor([st.median(times)], device='cuda')
        dist.all_reduce(med, op=dist.ReduceOp.MAX)
        if rank == 0:
            rec = dict(tag=a.tag, mode=a.mode, graph=a.graph, T=T, Tmax=Tmax, H=H, I=I, E=E, K=K, layers=L, factor=a.factor,
                       window=a.window if a.mode.startswith('epa') else None, pool=a.pool, ms=round(med.item(), 3),
                       us_per_layer=round(med.item() * 1e3 / L, 1), distmoe_GiB=round(dm_bytes / 2**30, 3),
                       ctx_alloc_GiB=round(ctx_alloc / 2**30, 3), out_sum=fp[0].item(), out_abs=fp[1].item(),
                       ttp_errors=tp.errors() if tp is not None else 0)
            print('RESULT', json.dumps(rec), flush=True)
            if a.out:
                with open(a.out, 'a') as f:
                    f.write(json.dumps(rec) + '\n')
    torch.cuda.synchronize()
    dist.barrier()
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
