"""One MoE layer on DeepEP V2.5 + DeepGEMM: upstream vs DeepEP + the EPArena two-table pool (epa::ttp).

usage: python bench_moe_arena.py --world 8 --tokens 4096 --routing uniform,extreme,hot,zipf2.0 --pool-pages 800

Layer (CUDA graph, no CPU sync):
  dispatch (expanded, 128-row alignment) -> GEMM 1 (x W13) -> SiLU(gate) * up -> GEMM 2 (a W2) -> combine
Modes:
  upstream  DeepEP's worst-case recv_x; h, a, y torch tensors of the same rows
  arena     design doc "Example: DeepEP, the calls of one layer" (v2). The pool is DeepEP's NVLink buffer:
            ep (BYTES, bottom pages), the borrowed pieces' work buffers (BYTES: stage x2, hw, aw), recv_x, h,
            a, y (alias recv_x), y_b. ep and the work buffers are donated while the local GEMMs run.
            dispatch notify (one warp, epa::ttp::rt::run_program):
              pre:   release(a), acquire(ep), release(y), release(y_b), acquire(work)   (the previous layer's)
                     begin_epoch, place(recv_x, up to the local budget, [free]), lend, borrow
              post:  release(ep, keep), release(work, keep), place(h, [donors, free]), handover(recv_x, y),
                     place(a, [free, donors])
            side stream, during GEMM 2: release(h); acquire(work) if this GPU borrows
            piece 0's conditional node (only when this GPU borrows): release(a), map_tiles(y_b, borrowed
                     tiles, [free, peer(recv_x)])
            borrowed pieces: pull (prefetched by the GEMM before) -> GEMM 1 -> act -> GEMM 2, whose D epilogue
                     writes y_b through its tile map: a local page, or the lender's page over NVLink
            GEMM 1 reads A through recv_x's tile map and writes D through h's; GEMM 2 reads a's, writes y's.
            State calls may run before the kernels they serve finish: a call changes only tables, and a tile
            map is cleared only after its last reader (stream order), so no data moves early.
Checks: combined outputs bitwise equal to upstream, every row placed, a few tokens vs a torch reference.
"""
import argparse
import json
import math
import os
import statistics as st
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

from bench_deepep import E, K, make_routing, dist, mp
from bench_moe_gemm import H, I, ALIGN, expert_weights, silu_mul

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'python'))
from epa import ttp  # noqa: E402

PB = 2 << 20


@triton.jit
def act_paged(hv, av, hmap, amap, total_ptr, cap_rows, I: tl.constexpr, BLOCK: tl.constexpr):
    """SiLU(gate) * up for row r < min(rows, local rows): h and a rows through their tile maps."""
    r = tl.program_id(0)
    if r >= tl.minimum(tl.load(total_ptr), cap_rows):
        return
    t = r // 128
    hr = tl.load(hmap + t).to(tl.int64) * 128 + (r % 128)
    ar = tl.load(amap + t).to(tl.int64) * 128 + (r % 128)
    for c0 in range(0, I, BLOCK):
        c = c0 + tl.arange(0, BLOCK)
        g = tl.load(hv + hr * (2 * I) + c).to(tl.float32)
        u = tl.load(hv + hr * (2 * I) + I + c).to(tl.float32)
        tl.store(av + ar * I + c, (g / (1 + tl.exp(-g)) * u).to(tl.bfloat16))


def pages_for(n):   # pages n tiles of recv_x / h / a take on the grid (one run), plus slack for run ends
    return math.ceil(n * 7 / 8) + 1, (n + 1) // 2, (n + 3) // 4


def worker(rank, world, args):
    try:
        _worker(rank, world, args)
    except Exception as ex:
        if isinstance(ex, torch.OutOfMemoryError) or 'out of memory' in str(ex).lower():
            print(f'OOM rank {rank}: {str(ex).splitlines()[0]}', flush=True)
            os._exit(3)
        raise


def _worker(rank, world, args):
    os.environ.update(MASTER_ADDR='127.0.0.1', MASTER_PORT=str(args.port))
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', rank=rank, world_size=world, device_id=torch.device('cuda', rank))
    import deep_ep
    import deep_gemm
    TT = ttp.ext()
    group = dist.new_group(list(range(world)))
    L = E // world
    dev = torch.device('cuda', rank)
    NL = args.layers
    W13s = [torch.empty(L, 2 * I, H, device=dev, dtype=torch.bfloat16) for _ in range(NL)]
    W2s = [torch.empty(L, H, I, device=dev, dtype=torch.bfloat16) for _ in range(NL)]
    for li in range(NL):
        for le in range(L):
            W13s[li][le], W2s[li][le] = expert_weights(li * 100000 + rank * L + le, dev)
    torch.cuda.synchronize()

    for T in args.tokens:
        worst_rows = world * T * min(K, L) + (ALIGN - 1) * L
        max_tiles = worst_rows // ALIGN + 2
        WORK, NP = args.work, args.pieces
        # buffer = the pool (pages); DeepEP's own size is the EP buffer object at the bottom
        os.environ['EP_TTP_POOL_BYTES'] = str(args.pool_pages * PB)
        buf = deep_ep.EPBuffer(group, num_max_tokens_per_rank=T, hidden=H, num_topk=K,
                               allow_hybrid_mode=False, explicitly_destroy=True)
        os.environ.pop('EP_TTP_POOL_BYTES', None)
        ep_bytes = buf.ep_num_bytes
        assert buf.runtime.ttp_buffer_bytes() == args.pool_pages * PB, (buf.runtime.ttp_buffer_bytes(), args.pool_pages)
        assert buf.runtime.ttp_buffer_ptr() % PB == 0, 'DeepEP buffer is not 2 MiB aligned'
        pool = TT.TTPool(args.pool_pages, PB, rank, world, 0, buf.runtime.ttp_buffer_ptr())
        O = {}
        # the EP buffer and the borrowed pieces' work buffers are donated while the local GEMMs run (h, a lease them)
        O['ep'] = pool.add_bytes('ep', ep_bytes, pinned=False)
        WK = ('stage', 'hw', 'aw') if WORK else ()
        WB = dict(stage=2 * WORK * H * 2, hw=WORK * 2 * I * 2, aw=WORK * I * 2)
        for k in WK:
            O[k] = pool.add_bytes(k, WB[k], pinned=False)
        O['recv_x'] = pool.add_rows('recv_x', H * 2, ALIGN, max_tiles)
        O['h'] = pool.add_rows('h', 2 * I * 2, ALIGN, max_tiles)
        O['a'] = pool.add_rows('a', I * 2, ALIGN, max_tiles)
        O['y'] = pool.add_rows('y', H * 2, ALIGN, max_tiles, alias=O['recv_x'])
        O['y_b'] = pool.add_rows('y_b', H * 2, ALIGN, max_tiles)
        pool.seal()
        ttp.connect(pool, pages_ptrs=buf.runtime.ttp_peer_pages())
        st0 = pool.stats()
        # D: pages h and a can lease (the EP buffer and the work buffers)
        D = (ep_bytes + PB - 1) // PB + sum((WB[k] + PB - 1) // PB for k in WK)
        F = st0['free_count'] - args.margin
        local = 0   # the largest local budget whose recv_x, h and a fit
        for n in range(1, max_tiles + 1):
            rp, hp, ap = pages_for(n)
            if rp + max(0, hp + ap - D) > F:
                break
            local = n
        if args.local_tiles:
            local = min(local, args.local_tiles)
        out = torch.zeros(8, dtype=torch.int32, device='cuda')
        L_rows = local * ALIGN
        # The state calls of one layer, as three programs (epa::ttp::rt::run_program) and two places in DeepEP:
        # h takes the donors first (aw, hw, stage, then ep: the top of the list), a the free pages first, so after
        # h is released the work buffers are not leased and can come back while a still holds its pages.
        src_h, src_a = ttp.src(ttp.DONORS, ttp.FREE), ttp.src(ttp.FREE, ttp.DONORS)
        # dispatch notify, before begin_epoch: what the previous layer left (its tile maps were read by then)
        P_pre = ttp.program(('release', O['a'], 0), ('acquire', O['ep']), ('release', O['y'], 0), ('release', O['y_b'], 0),
                            *(('acquire', O[k]) for k in WK))
        # dispatch notify, after the borrow: ep and the work buffers donated, h and a placed, recv_x handed to y.
        # Only state: GEMM 1 runs after dispatch, so nothing writes h or a before the EP buffer's data is consumed.
        P_post = ttp.program(('release', O['ep'], 1), *(('release', O[k], 1) for k in WK),
                             ('place', O['h'], ttp.dev(0), src_h), ('handover', O['recv_x'], O['y']),
                             ('place', O['a'], ttp.dev(0), src_a))
        # side stream, after the activation, overlapping GEMM 2: h released; the work buffers come back when
        # this GPU borrows (vals[5] = borrowed tiles > 0), else in the next pre
        P_side = ttp.program(('release', O['h'], 0), ('diff', 5, ttp.dev(1), local),
                             *(('acquire_if', O[k], ttp.dev(5)) for k in WK))
        # in piece 0's conditional node (only when this GPU borrows): a released, so y_b gets its pages; y_b's
        # tiles are recv_x's indices [local, local + vals[5]): free pages here, else the lender's page
        P_yb = ttp.program(('release', O['a'], 0), ('diff', 5, ttp.dev(1), local),
                           ('map', O['y_b'], local, ttp.dev(5), ttp.src(ttp.FREE, ttp.peer(O['recv_x']))))
        tiles_ar = torch.arange(max_tiles + 1, dtype=torch.int32, device='cuda')
        buf.runtime.ttp_attach(pool.ctl_ptr(), O['recv_x'], O['y'], O['y_b'], O['ep'], local, D, args.margin, out,
                               pre=P_pre, post=P_post, tiles=tiles_ar)
        side = torch.cuda.Stream()
        dist.barrier()
        rx_map, h_map, a_map, yb_map = (pool.tile_map(O[k]) for k in ('recv_x', 'h', 'a', 'y_b'))
        hv = pool.pages_view(2 * I * 2, torch.bfloat16)
        av = pool.pages_view(I * 2, torch.bfloat16)
        peers = pool.peer_pages_tensor()
        pool_base = buf.runtime.ttp_buffer_ptr()
        peer_bases = [int(v) for v in peers.tolist()[:world]]   # GPU g's pool base (a lender's tiles: g != rank)
        peer_bases[rank] = pool_base
        YB_FLAGS = 2 | 8 | (args.pm_flags & 4)   # D only, epa::ttp codes (peer tiles), cache by M
        ttp_src = (rx_map, pool.peer_pages_ptr(), pool_base, ALIGN, out[3:4], pool.epoch_ptr())
        dummy_hdr = torch.zeros(8, dtype=torch.int32, device='cuda')
        if WORK:
            stage_all = pool.bytes_tensor(O['stage']).view(torch.bfloat16)[: 2 * WORK * H].view(2, WORK, H)
            hw = pool.bytes_tensor(O['hw']).view(torch.bfloat16)[: WORK * 2 * I].view(WORK, 2 * I)
            aw = pool.bytes_tensor(O['aw']).view(torch.bfloat16)[: WORK * I].view(WORK, I)
            stamps = [torch.zeros(WORK, dtype=torch.int64, device='cuda') for _ in range(2)]
        caps = [WORK] * NP if WORK else []
        COVER = sum(caps)

        def piece_pull(p):
            return (stage_all[p % 2], dummy_hdr, L_rows + p * WORK, stamps[p % 2])

        modes = [m for m in (dict(name='upstream'), dict(name='arena')) if m['name'] in args.modes]
        for routing in args.routing:
            gen = torch.Generator(device='cuda').manual_seed(1000 * rank + T)
            topk, w = make_routing(T, routing, gen)
            topk = topk.to(deep_ep.topk_idx_t)
            x = (torch.randn((T, H), generator=gen, device='cuda') * 0.5).to(torch.bfloat16)

            def mark(m, name):   # --phases: CUDA events between the layer's steps (eager only)
                if m.get('ev') is not None:
                    e = torch.cuda.Event(enable_timing=True); e.record(); m['ev'].append((name, e))

            def layer(m):
                li = m.get('li', 0)
                m['li'] = (li + 1) % NL
                W13, W2 = W13s[li], W2s[li]
                if m['name'] == 'upstream':
                    rx, _, _, handle, _ = buf.dispatch(x=x, topk_idx=topk, topk_weights=w, num_experts=E, num_max_tokens_per_rank=T,
                                                       expert_alignment=ALIGN, do_cpu_sync=False, do_expand=True,
                                                       allocate_on_comm_stream=False, async_with_compute_stream=False)
                    mark(m, 'dispatch')
                    psum = handle.psum_num_recv_tokens_per_expert
                    M = rx.shape[0]
                    h = torch.empty(M, 2 * I, device='cuda', dtype=torch.bfloat16)
                    a = torch.empty(M, I, device='cuda', dtype=torch.bfloat16)
                    deep_gemm.m_grouped_bf16_gemm_nt_contiguous(rx, W13, h, psum, use_psum_layout=True)
                    mark(m, 'gemm1')
                    silu_mul[(M,)](h, a, psum[-1:], I=I, BLOCK=1024)
                    mark(m, 'act')
                    del h
                    y = torch.empty_like(rx)
                    deep_gemm.m_grouped_bf16_gemm_nt_contiguous(a, W2, y, psum, use_psum_layout=True)
                    mark(m, 'gemm2')
                    del a
                    o, _, _ = buf.combine(x=y, handle=handle, topk_weights=None, allocate_on_comm_stream=False, async_with_compute_stream=False)
                    mark(m, 'combine')
                    return o, handle, M
                # arena: the state calls of this layer run in dispatch's notify warp (pre, post), on the side stream
                # during GEMM 2 and in piece 0's conditional node; no separate state launch on the critical path
                os.environ['EP_TTP'] = '1'
                rx, _, _, handle, _ = buf.dispatch(x=x, topk_idx=topk, topk_weights=w, num_experts=E, num_max_tokens_per_rank=T,
                                                   expert_alignment=ALIGN, do_cpu_sync=False, do_expand=True,
                                                   allocate_on_comm_stream=False, async_with_compute_stream=False)
                mark(m, 'dispatch')
                os.environ.pop('EP_TTP', None)
                psum = handle.psum_num_recv_tokens_per_expert
                psum_l = psum.clamp(max=L_rows)
                deep_gemm.m_grouped_bf16_gemm_nt_contiguous(rx, W13, hv, psum_l, use_psum_layout=True, expected_m_for_psum_layout=L_rows,
                                                            epa_pages=(rx_map, ALIGN, args.pm_flags), epa_pages_d=h_map)
                mark(m, 'gemm1')
                act_paged[(L_rows,)](hv, av, h_map, a_map, psum[-1:], L_rows, I=I, BLOCK=1024)
                mark(m, 'act')
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):   # overlaps GEMM 2; joined before the borrowed pieces
                    pool.run(P_side, vals=out, tiles=tiles_ar)
                # GEMM 2 prefetches piece 0 into stage (stage is leased to h during GEMM 1, so not earlier)
                pf2 = piece_pull(0) if WORK and NP else None
                deep_gemm.m_grouped_bf16_gemm_nt_contiguous(av, W2, rx, psum_l, use_psum_layout=True, expected_m_for_psum_layout=L_rows,
                                                            epa_pages=(a_map, ALIGN, args.pm_flags), epa_pages_d=rx_map,
                                                            epa_prefetch=pf2, epa_ttp=ttp_src if pf2 is not None else None)
                mark(m, 'gemm2')
                torch.cuda.current_stream().wait_stream(side)
                if WORK and NP:   # borrowed rows, in pieces of WORK rows (empty pieces skipped with conditional nodes)
                    if m.get('bases') is None:
                        m['bases'] = (L_rows + WORK * torch.arange(NP, device='cuda', dtype=torch.int32)).view(NP, 1)
                    psum_all = torch.minimum((psum.view(1, -1) - m['bases']).clamp_(min=0), torch.full_like(m['bases'], WORK)).to(torch.int32)
                    gcap = m.get('graph') if args.cond else None
                    opened = 0
                    for p in range(NP):
                        psum_p = psum_all[p]
                        if gcap is not None:
                            gcap.begin_capture_to_if_node(psum_all[p, -1:] > 0)
                            opened += 1
                        if p == 0:
                            pool.run(P_yb, vals=out, tiles=tiles_ar)
                        stage, _, base, st_ = piece_pull(p)
                        deep_gemm.m_grouped_bf16_gemm_nt_contiguous_epa_pull(
                            stage, W13, hw, psum_p, dummy_hdr, base, st_, epa_ttp=ttp_src)
                        mark(m, 'piece_gemm1')
                        silu_mul[(WORK,)](hw, aw, psum_p[-1:], I=I, BLOCK=1024)
                        mark(m, 'piece_act')
                        # D = y_b: rows base.. of y_b's tile map; codes <= -2 are tiles on a lender's pool
                        yb_p = yb_map[base // ALIGN:]
                        deep_gemm.m_grouped_bf16_gemm_nt_contiguous(aw, W2, rx, psum_p, use_psum_layout=True,
                                                                    epa_pages=(yb_p, ALIGN, YB_FLAGS), epa_pages_d=yb_p,
                                                                    epa_peer_bases=peer_bases,
                                                                    epa_prefetch=piece_pull(p + 1) if p + 1 < NP else None,
                                                                    epa_ttp=ttp_src if p + 1 < NP else None)
                        mark(m, 'piece_gemm2')
                    for _ in range(opened):
                        gcap.end_capture_to_conditional_node()
                o, _, _ = buf.combine(x=rx, handle=handle, topk_weights=None, allocate_on_comm_stream=False, async_with_compute_stream=False)
                mark(m, 'combine')
                return o, handle, L_rows

            outs, info = {}, {}
            for m in modes:
                m['li'] = NL - 1
                layer(m)
                torch.cuda.synchronize()
                base_mem = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                o, handle, M = layer(m)
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated() - base_mem
                total = int(handle.psum_num_recv_tokens_per_expert[-1])
                outs[m['name']] = o.clone()
                rec = dict(peak=peak, rows=total, rows_alloc=M)
                if m['name'] == 'arena':
                    ov = out.tolist()
                    st1 = pool.stats()
                    rec.update(local_tiles=ov[0], tiles=ov[1], not_mapped_call=ov[2], lent_pages=ov[4],
                               borrowed_rows=max(0, total - L_rows), beyond_pieces=max(0, total - L_rows - COVER),
                               errors=st1['errors'], pool_free_after=st1['free_count'])
                info[m['name']] = rec
                del o, handle
            eq = torch.tensor([float(all(torch.equal(outs[modes[0]['name']], v) for v in outs.values()))], device='cuda')
            a_inf = info.get('arena', {})
            fits = torch.tensor([float(a_inf.get('beyond_pieces', 0) == 0 and a_inf.get('errors', 0) == 0 and
                                       a_inf.get('not_mapped_call', 0) == 0)], device='cuda')
            dist.all_reduce(eq, op=dist.ReduceOp.MIN)
            dist.all_reduce(fits, op=dist.ReduceOp.MIN)
            ref_err = 0.0
            for t in range(2):
                acc = torch.zeros(H, device='cuda', dtype=torch.float32)
                for e in topk[t].tolist():
                    w13, w2 = expert_weights(e, dev)
                    hh = w13.float() @ x[t].float()
                    aa = (torch.nn.functional.silu(hh[:I]) * hh[I:]).to(torch.bfloat16).float()
                    acc += (w2.float() @ aa).to(torch.bfloat16).float()
                got = outs[modes[-1]['name']][t].float()
                ref_err = max(ref_err, ((got - acc).norm() / acc.norm()).item())
            err = torch.tensor([ref_err], device='cuda')
            dist.all_reduce(err, op=dist.ReduceOp.MAX)
            del outs

            if args.profile:   # per-kernel GPU time on the GPU with the most rows (eager, 5 layers)
                rows_t = torch.tensor([float(info[modes[0]['name']]['rows'])], device='cuda')
                allr = [torch.empty_like(rows_t) for _ in range(world)]
                dist.all_gather(allr, rows_t)
                busiest = int(torch.cat(allr).argmax())
                for m in modes:
                    for _ in range(2): layer(m)
                    torch.cuda.synchronize(); dist.barrier()
                    TT.TTPool.op_times()
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                        for _ in range(5): layer(m)
                        torch.cuda.synchronize()
                    tt = TT.TTPool.op_times()
                    if rank == busiest and m['name'] == 'arena':   # per-op ns inside k_run (first layer)
                        inv = {v: k for k, v in ttp.OPS.items()}
                        seq, t0 = [], None
                        for xv in tt[:40]:
                            op, t = xv >> 56, xv & ((1 << 56) - 1)
                            if op == 63: t0 = t; seq.append('|'); continue
                            seq.append(f"{inv.get(op, op)}:{(t - t0) / 1e3:.1f}"); t0 = t
                        print('OPTIME', routing, ' '.join(seq), flush=True)
                    agg = {}
                    if rank == busiest and m['name'] == 'arena':
                        seq = [round(ev.device_time_total, 1) for ev in prof.events() if ev.device_type == torch.autograd.DeviceType.CUDA and 'k_run' in ev.name]
                        print('KRUN_SEQ', routing, seq[:12], flush=True)
                    for ev in prof.events():
                        if ev.device_type == torch.autograd.DeviceType.CUDA:
                            nm = ev.name.replace('(anonymous namespace)::', '').split('<')[0].split('(')[0].replace('void deep_ep::ep::', '').replace('deep_gemm::', '')[:34]
                            agg[nm] = agg.get(nm, 0.0) + ev.device_time_total / 5
                    if rank == busiest:
                        print('PROFILE', T, routing, m['name'], 'rank', rank,
                              {k: round(v, 1) for k, v in sorted(agg.items(), key=lambda kv: -kv[1])}, 'total', round(sum(agg.values()), 1), flush=True)
                    dist.barrier()

            if args.phases:   # time per step on the busiest GPU, eager, median of 5 layers
                rows_t = torch.tensor([float(info[modes[0]['name']]['rows'])], device='cuda')
                allr = [torch.empty_like(rows_t) for _ in range(world)]
                dist.all_gather(allr, rows_t)
                busiest = int(torch.cat(allr).argmax())
                for m in modes:
                    for _ in range(2): layer(m)
                    res = []
                    for _ in range(5):
                        torch.cuda.synchronize(); dist.barrier()
                        m['ev'] = []; mark(m, 'start'); layer(m); torch.cuda.synchronize()
                        ev = m.pop('ev'); d = {}
                        for (_, a), (n, b) in zip(ev, ev[1:]):
                            d[n] = d.get(n, 0.0) + a.elapsed_time(b) * 1e3
                        d['total'] = ev[0][1].elapsed_time(ev[-1][1]) * 1e3
                        res.append(d)
                    if rank == busiest:
                        med = {k: round(st.median(r.get(k, 0.0) for r in res), 1) for k in res[0]}
                        print('PHASES', T, routing, m['name'], args.pool_pages, 'rank', rank, med, flush=True)
                    dist.barrier()

            graph_us = {}
            for m in modes:
                torch.cuda.synchronize(); dist.barrier()
                for _ in range(2):
                    layer(m)
                torch.cuda.synchronize()
                m['li'] = 0
                g = torch.cuda.CUDAGraph()
                m['graph'] = g
                with torch.cuda.graph(g):
                    for _ in range(args.graph_iters):
                        layer(m)
                m.pop('graph', None)
                times = []
                for _ in range(args.reps):
                    torch.cuda.synchronize(); dist.barrier()
                    t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    t0.record(); g.replay(); t1.record()
                    torch.cuda.synchronize()
                    times.append(t0.elapsed_time(t1) * 1e3 / args.graph_iters)
                del g
                v = torch.tensor([st.median(times)], device='cuda', dtype=torch.float64)
                allv = [torch.empty_like(v) for _ in range(world)]
                dist.all_gather(allv, v)
                graph_us[m['name']] = dict(median=torch.cat(allv).median().item(), max=torch.cat(allv).max().item())
            st2 = pool.stats()
            e_all = torch.tensor([float(st2['errors'])], device='cuda')   # pool errors: the max over GPUs
            dist.all_reduce(e_all, op=dist.ReduceOp.MAX)
            for m in modes:
                r = info[m['name']]
                # memory of the layer above the weights: upstream = EP buffer + torch peak; arena = the pool + torch peak
                mem = (ep_bytes if m['name'] == 'upstream' else args.pool_pages * PB) + r['peak']
                v = torch.tensor([mem, r['rows'], r.get('borrowed_rows', 0), r['peak']], device='cuda', dtype=torch.float64)
                lst = [torch.empty_like(v) for _ in range(world)]
                dist.all_gather(lst, v)
                allv = torch.stack(lst)
                if rank == 0:
                    rec = dict(T=T, routing=routing, world=world, mode=m['name'], pm_flags=args.pm_flags,
                               pool_pages=args.pool_pages if m['name'] == 'arena' else 0, local_tiles=local if m['name'] == 'arena' else 0,
                               work=WORK, pieces=NP,
                               layer_us_median=round(graph_us[m['name']]['median'], 1), layer_us_max_rank=round(graph_us[m['name']]['max'], 1),
                               mem_MB_max=round(allv[:, 0].max().item() / 1e6, 1), torch_peak_MB_max=round(allv[:, 3].max().item() / 1e6, 1),
                               ep_MB=round(ep_bytes / 1e6, 1),
                               rows_max=int(allv[:, 1].max()), rows_mean=round(allv[:, 1].mean().item()),
                               borrowed_rows_max=int(allv[:, 2].max()),
                               bitwise_equal=bool(eq.item()), all_rows_placed=bool(fits.item()), ref_rel_err=round(err.item(), 5),
                               pool_errors=int(e_all.item()) if m['name'] == 'arena' else 0)
                    print(json.dumps(rec), flush=True)
                    if args.out:
                        with open(args.out, 'a') as f:
                            f.write(json.dumps(rec) + '\n')
        del pool
        buf.destroy()
        torch.cuda.synchronize()
        dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--world', type=int, default=8)
    p.add_argument('--tokens', default='4096')
    p.add_argument('--routing', default='uniform')
    p.add_argument('--pool-pages', type=int, default=800)
    p.add_argument('--local-tiles', type=int, default=0, help='cap on the local budget (0: the largest that fits the pool)')
    p.add_argument('--margin', type=int, default=4, help='pages kept back from lending')
    p.add_argument('--work', type=int, default=4096, help='rows per borrowed piece (0: no pieces)')
    p.add_argument('--pieces', type=int, default=8)
    p.add_argument('--cond', type=int, default=1)
    p.add_argument('--graph-iters', type=int, default=4)
    p.add_argument('--layers', type=int, default=2)
    p.add_argument('--reps', type=int, default=5)
    p.add_argument('--port', type=int, default=29771)
    p.add_argument('--modes', default='upstream,arena')
    p.add_argument('--out', default='')
    p.add_argument('--profile', type=int, default=0)
    p.add_argument('--phases', type=int, default=0, help='print time per step on the busiest GPU (eager)')
    p.add_argument('--pm-flags', type=int, default=7, help='DeepGEMM page map: 3 = A and D with look-ahead, 7 = A and D read once per M block')
    a = p.parse_args()
    a.tokens = [int(t) for t in a.tokens.split(',')]
    a.routing = a.routing.split(',')
    a.modes = a.modes.split(',')
    mp.spawn(worker, args=(a.world, a), nprocs=a.world)
