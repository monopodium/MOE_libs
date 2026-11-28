"""End-to-end training step of a DeepSeek-style MoE transformer with DistMOE experts (upstream or EPA).

Model: DeepSeek-V4.1-Flash MoE dimensions (H 5,120, expert I 2,304, 384 routed experts top-6, one shared
expert, vocab 129,280). Attention is simplified to GQA (64 heads x 128, 8 KV heads) with causal SDPA.
Parallelism: experts EP = world size (DistMOE); everything else is data parallel (grads all-reduced).
One sequence of --tokens tokens per GPU per step, random token ids, fused AdamW (BF16 state) on BF16 params. --graph captures the whole step.

torchrun --nproc-per-node 8 e2e_train.py --pkg fork --epa 2 --pool 8.3 --layers 10
Writes one JSON line (rank 0): step time, tokens/s, peak memory, the first steps' losses.
"""
import argparse
import json
import os
import statistics as st
import sys

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOTS = {'upstream': os.environ.get('DIST_MOE_UPSTREAM', os.path.join(_HERE, '../../../dist_moe')),
         'fork': os.path.join(_HERE, 'dist_moe-epa')}
H, I, E, K, V = 5120, 2304, 384, 6, 129280
NH, NKV, HD, QR = 64, 8, 128, 1280


MEM = None   # --breakdown: per-layer memory deltas of one eager step


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d, dtype=torch.bfloat16))

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.w, 1e-6)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_a = nn.Linear(H, QR, bias=False, dtype=torch.bfloat16)
        self.q_norm = RMSNorm(QR)
        self.q_b = nn.Linear(QR, NH * HD, bias=False, dtype=torch.bfloat16)
        self.kv = nn.Linear(H, 2 * NKV * HD, bias=False, dtype=torch.bfloat16)
        self.o = nn.Linear(NH * HD, H, bias=False, dtype=torch.bfloat16)

    def forward(self, x):
        T = x.shape[0]
        q = self.q_b(self.q_norm(self.q_a(x))).view(T, NH, HD).transpose(0, 1)
        k, v = self.kv(x).view(T, 2, NKV, HD).unbind(1)
        o = F.scaled_dot_product_attention(q[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None],
                                           is_causal=True, enable_gqa=True)
        return self.o(o[0].transpose(0, 1).reshape(T, NH * HD))


class MoE(nn.Module):
    def __init__(self, dm, ctx, R, gen):
        super().__init__()
        self.dm, self.ctx = dm, ctx
        self.router = nn.Linear(H, E, bias=False, dtype=torch.float32)
        El = E // R
        self.w13 = nn.Parameter(torch.randn(El, 2 * I, H, dtype=torch.bfloat16, device='cuda', generator=gen) * 0.02)
        self.w2 = nn.Parameter(torch.randn(El, H, I, dtype=torch.bfloat16, device='cuda', generator=gen) * 0.02)
        self.w2.expert = self.w13.expert = True
        self.sh13 = nn.Linear(H, 2 * I, bias=False, dtype=torch.bfloat16)
        self.sh2 = nn.Linear(I, H, bias=False, dtype=torch.bfloat16)

    def forward(self, x):
        logits = self.router(x.float())
        w, idx = logits.topk(K, dim=-1)
        scores = torch.softmax(w, dim=-1)
        m = torch.cuda.memory_allocated() if MEM is not None else 0
        routed = self.dm.routed_experts(x, idx, scores, self.w13, self.w2, self.ctx)
        if MEM is not None:
            MEM['routed'].append(torch.cuda.memory_allocated() - m)
        g, u = self.sh13(x).chunk(2, dim=-1)
        return routed + self.sh2(F.silu(g) * u)


class Block(nn.Module):
    def __init__(self, dm, ctx, R, gen):
        super().__init__()
        self.n1, self.n2 = RMSNorm(H), RMSNorm(H)
        self.attn = Attention()
        self.moe = MoE(dm, ctx, R, gen)
        self.ckpt = False   # recompute the attention sub-block in backward (activation checkpointing)

    def _attn(self, x):
        return self.attn(self.n1(x))

    def forward(self, x):
        m0 = torch.cuda.memory_allocated() if MEM is not None else 0
        if self.ckpt:
            x = x + torch.utils.checkpoint.checkpoint(self._attn, x, use_reentrant=False)
        else:
            x = x + self._attn(x)
        m1 = torch.cuda.memory_allocated() if MEM is not None else 0
        out = x + self.moe(self.n2(x))
        if MEM is not None:   # memory each sub-block keeps for backward (and its output), this layer
            MEM['attn'].append(m1 - m0)
            MEM['moe'].append(torch.cuda.memory_allocated() - m1)
        return out


class Model(nn.Module):
    def __init__(self, dm, ctx, R, L, gen):
        super().__init__()
        self.emb = nn.Embedding(V, H, dtype=torch.bfloat16)
        self.blocks = nn.ModuleList(Block(dm, ctx, R, gen) for _ in range(L))
        self.norm = RMSNorm(H)
        self.head = nn.Linear(H, V, bias=False, dtype=torch.bfloat16)

    def forward(self, ids, labels):
        x = self.emb(ids)
        for b in self.blocks:
            x = b(x)
        return F.cross_entropy(self.head(self.norm(x)).float(), labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkg', default='fork')
    ap.add_argument('--epa', type=float, default=0.0, help='window factor; 0 = off')
    ap.add_argument('--slot', default='min', help="'min' or an activation slot capacity factor (upstream)")
    ap.add_argument('--pool', type=float, default=0.0, help='EPA pool GiB per GPU')
    ap.add_argument('--layers', type=int, default=8)
    ap.add_argument('--tokens', type=int, default=4096)
    ap.add_argument('--factor', type=float, default=8.0)
    ap.add_argument('--iters', type=int, default=20)
    ap.add_argument('--warmup', type=int, default=5)
    ap.add_argument('--out', default='')
    ap.add_argument('--tag', default='')
    ap.add_argument('--graph', action='store_true', help='capture the whole training step in one CUDA graph')
    ap.add_argument('--ckpt-attn', type=int, default=0, help='recompute attention in the first N blocks')
    ap.add_argument('--breakdown', action='store_true', help='eager: one instrumented step, memory per layer and phase')
    ap.add_argument('--prof', default='', help='graph: per-kernel GPU time of 3 replays (rank 0) -> this JSON file')
    a = ap.parse_args()
    sys.path.insert(0, ROOTS[a.pkg])
    import dist_moe

    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', device_id=torch.device('cuda', rank))
    R = dist.get_world_size()
    T, L = a.tokens, a.layers

    kw = dict(max_num_local_input_tokens=T, hidden_dim=H, intermediate_dim=I, top_k=K, num_experts=E,
              max_moe_layers_per_activation_slot=L, device_scratch_capacity_factor=a.factor)
    if a.slot != 'min' and not a.pool:
        kw['activation_slot_capacity_factor'] = float(a.slot)
    if a.epa > 0:
        kw['epa'] = dist_moe.api.EpaConfig(window_factor=a.epa, **(dict(pool_bytes=int(a.pool * 2**30)) if a.pool else {}))
    torch.cuda.synchronize()
    m0 = torch.cuda.memory_allocated()
    ctx = dist_moe.create_context(group=dist.group.WORLD, config=dist_moe.Config(**kw), device=torch.device('cuda', rank))
    torch.cuda.synchronize()
    tp = getattr(ctx.activation_buffer, 'ttp', None)
    plan = ctx.memory_plan
    comm = sum(b.hdl.buffer_size if hasattr(b.hdl, 'buffer_size') else b.local().numel() * b.local().element_size()
               for b in (ctx.buffers.routing, ctx.buffers.dispatch, ctx.buffers.combine))
    dm_bytes = tp.num_pages * tp.pool.page_bytes() if tp is not None else plan.total_device_buffer_bytes + comm

    # identical dense weights on every rank (seed 0), expert weights per rank
    torch.manual_seed(0)
    gen = torch.Generator(device='cuda').manual_seed(100 + rank)
    with torch.device('cuda'):
        model = Model(dist_moe, ctx, R, L, gen)
    for b in model.blocks[:a.ckpt_attn]:
        b.ckpt = True
    dense = [p for p in model.parameters() if not getattr(p, 'expert', False)]
    # fused AdamW: fast in eager mode and graph-capturable (capturable foreach costs ~27 ms per step here)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.1, fused=True,
                            capturable=a.graph)
    n_params = sum(p.numel() for p in model.parameters())
    tok_gen = torch.Generator(device='cuda').manual_seed(1000 + rank)

    ids_buf = torch.empty(T + 1, dtype=torch.int64, device='cuda')

    def fill():   # a new batch, outside the graph
        ids_buf.copy_(torch.randint(0, V, (T + 1,), device='cuda', generator=tok_gen))

    def core():
        ctx.reset()
        loss = model(ids_buf[:-1], ids_buf[1:])
        loss.backward()
        grads = [p.grad for p in dense]
        flat = torch._utils._flatten_dense_tensors(grads)
        dist.all_reduce(flat)
        flat.div_(R)
        for g, s_ in zip(grads, torch._utils._unflatten_dense_tensors(flat, grads)):
            g.copy_(s_)
        opt.step()
        return loss.detach()

    torch.cuda.reset_peak_memory_stats()
    losses = []
    import time
    if a.graph:
        # whole step in one CUDA graph: warm up on a side stream, capture with no grads allocated
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for i in range(a.warmup):
                fill()
                losses.append(core().clone())
                opt.zero_grad(set_to_none=True)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cap_loss = core()

        def run():
            graph.replay()
            return cap_loss.clone()
    else:
        def run():
            loss = core()
            opt.zero_grad(set_to_none=True)
            return loss
        for i in range(a.warmup):
            fill()
            losses.append(run())
    torch.cuda.synchronize()
    if a.breakdown and not a.graph:
        global MEM
        fill()
        torch.cuda.synchronize()
        G = 2 ** 30
        m_static = torch.cuda.memory_allocated()   # params + AdamW state (grads are None between steps)
        MEM = dict(attn=[], moe=[], routed=[])
        torch.cuda.reset_peak_memory_stats()
        ctx.reset()
        loss = model(ids_buf[:-1], ids_buf[1:])
        torch.cuda.synchronize()
        m_fwd, pk_fwd = torch.cuda.memory_allocated(), torch.cuda.max_memory_allocated()
        mem_rec = dict(MEM)
        MEM = None
        torch.cuda.reset_peak_memory_stats()
        loss.backward()
        torch.cuda.synchronize()
        m_bwd, pk_bwd = torch.cuda.memory_allocated(), torch.cuda.max_memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        grads = [p.grad for p in dense]
        flat = torch._utils._flatten_dense_tensors(grads)
        dist.all_reduce(flat)
        flat.div_(R)
        for g, s_ in zip(grads, torch._utils._unflatten_dense_tensors(flat, grads)):
            g.copy_(s_)
        del flat
        opt.step()
        torch.cuda.synchronize()
        pk_opt = torch.cuda.max_memory_allocated()
        opt.zero_grad(set_to_none=True)
        if rank == 0:
            r = lambda v: round(v / G, 3)
            print('BREAKDOWN', json.dumps(dict(
                tag=a.tag, layers=L, static_GiB=r(m_static), fwd_end_GiB=r(m_fwd), fwd_peak_GiB=r(pk_fwd),
                bwd_end_GiB=r(m_bwd), bwd_peak_GiB=r(pk_bwd), opt_peak_GiB=r(pk_opt), distmoe_GiB=r(dm_bytes),
                attn_GiB_per_layer=[r(v) for v in mem_rec['attn']], moe_GiB_per_layer=[r(v) for v in mem_rec['moe']],
                routed_out_GiB_per_layer=[r(v) for v in mem_rec['routed']])), flush=True)
    times, host = [], []
    for i in range(a.iters):
        fill()
        h0 = time.perf_counter()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        losses.append(run())
        e.record()
        host.append((time.perf_counter() - h0) * 1e3)
        e.synchronize()
        times.append(s.elapsed_time(e))
    if a.prof:
        from torch.profiler import ProfilerActivity, profile
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(3):
                fill()
                run()
            torch.cuda.synchronize()
        agg = {}
        for ev in prof.events():
            if ev.device_type == torch.autograd.DeviceType.CUDA:
                k = ev.name[:120]
                c = agg.setdefault(k, [0.0, 0])
                c[0] += ev.device_time_total / 3
                c[1] += 1
        if rank == 0:
            with open(a.prof, 'w') as f:
                json.dump(agg, f)
    loss_t = torch.stack(losses)
    dist.all_reduce(loss_t)
    med = torch.tensor([st.median(times)], device='cuda')
    dist.all_reduce(med, op=dist.ReduceOp.MAX)
    free, total = torch.cuda.mem_get_info()
    peak = torch.tensor([torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved(), total - free],
                        device='cuda', dtype=torch.float64)
    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    if rank == 0:
        rec = dict(tag=a.tag, graph=a.graph, ckpt_attn=a.ckpt_attn, pkg=a.pkg, epa=a.epa, pool=a.pool, slot=a.slot, layers=L, T=T, R=R,
                   step_ms=round(med.item(), 2), tokens_per_s=round(T * R / med.item() * 1e3),
                   times_ms=[round(t, 2) for t in times], host_ms=round(st.median(host), 2), loss_first=[float(x) / R for x in loss_t[:3].tolist()],
                   loss_bits=[float(x) for x in loss_t[:3].tolist()], params_per_gpu=n_params,
                   distmoe_bytes=int(dm_bytes), torch_peak_GiB=round(peak[0].item() / 2**30, 2),
                   torch_reserved_GiB=round(peak[1].item() / 2**30, 2), device_used_GiB=round(peak[2].item() / 2**30, 2),
                   ttp_errors=tp.errors() if tp is not None else 0)
        print('RESULT', json.dumps(rec), flush=True)
        if a.out:
            with open(a.out, 'a') as f:
                f.write(json.dumps(rec) + '\n')
    torch.cuda.synchronize()
    dist.barrier()
    if a.graph:
        # a graph holding NCCL work can hang process-group teardown: leave once every rank is done
        sys.stdout.flush()
        os._exit(0)
    ctx.close()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
