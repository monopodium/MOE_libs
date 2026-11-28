"""Microbenchmarks of epa::ttp (the two-table pool).

  calls     GPU time of every run-time call (CUPTI, per kernel) in the DeepEP-like sequence of one
            layer, v1 (EP buffer pinned) and v2 (EP buffer donated), uniform (222 tiles) and extreme
            (352 tiles); plus the whole sequence replayed as a CUDA graph and launched eagerly
  memory    pages each object holds in those sequences, against one tile per page
  scale     place / release time against the number of tiles
  kv        map_tiles / unmap_tiles of k KV blocks in a half-full, fragmented pool (holes reused)
  lookup    rows copied through the tile map (ObjView) vs the same copy from a dense tensor
  host      evict / prefetch bandwidth through the pinned host tier
  borrow    (--world N) lend + borrow across GPUs: the hot GPU borrows from every other GPU

usage: python bench/bench_ttp.py [--world 8] [--out bench/results/ttp_micro.jsonl]
"""
import argparse
import json
import os
import statistics as stt
import sys
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python'))
from epa import ttp  # noqa: E402

MiB = 1 << 20
PB = 2 * MiB
OUT = []


def emit(**kw):
    OUT.append(kw)
    print(json.dumps(kw), flush=True)


def kernel_times(fn, reps):
    """Mean GPU time (us) of every kernel fn launches, per call of fn (CUPTI)."""
    fn(); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
    res, cnt = {}, {}
    for e in prof.key_averages():
        if e.device_type.name != 'CUDA' or e.count == 0:
            continue
        name = e.key.replace('(anonymous namespace)::', '').replace('void ', '').split('(')[0]
        res[name] = res.get(name, 0.0) + e.self_device_time_total / reps
        cnt[name] = cnt.get(name, 0) + e.count / reps
    kernel_times.counts = cnt
    return res


def make_pool(E, pages, pinned_ep, host_pages=0):
    pool = E.TTPool(pages, PB, 0, 1, host_pages)
    ids = dict(ep=pool.add_bytes('ep', 452 * MiB, pinned=pinned_ep))
    ids['recv_x'] = pool.add_rows('recv_x', 14336, 128, 2048)
    ids['h'] = pool.add_rows('h', 8192, 128, 2048)
    ids['a'] = pool.add_rows('a', 4096, 128, 2048)
    ids['y'] = pool.add_rows('y', 14336, 128, 2048, alias=ids['recv_x'])
    ids['y_b'] = pool.add_rows('y_b', 14336, 128, 2048)
    ids['kv'] = pool.add_rows('kv', 4096, 64, 16384)
    pool.seal()
    return pool, ids


def layer_calls(pool, I, n, v2):
    F, DF = ttp.src(ttp.FREE), ttp.src(ttp.DONORS, ttp.FREE)
    pool.begin_epoch()
    pool.place(I['recv_x'], n=n, take_from=F)
    if v2:
        pool.release(I['ep'], True)
    pool.place(I['h'], n=n, take_from=DF if v2 else F)
    pool.handover(I['recv_x'], I['y'])
    pool.place(I['a'], n=n, take_from=DF if v2 else F)
    pool.release(I['h'], False)
    pool.release(I['a'], False)
    if v2:
        pool.acquire(I['ep'])
    pool.release(I['y'], False)


def bench_calls(E, args):
    for v2 in (False, True):
        for n, routing in ((222, 'uniform'), (352, 'extreme')):
            pages = 616 if v2 else 800
            pool, I = make_pool(E, pages, pinned_ep=not v2)
            # memory: pages held at the busiest point (after a is placed)
            F, DF = ttp.src(ttp.FREE), ttp.src(ttp.DONORS, ttp.FREE)
            pool.begin_epoch(); pool.place(I['recv_x'], n=n, take_from=F)
            if v2:
                pool.release(I['ep'], True)
            pool.place(I['h'], n=n, take_from=DF if v2 else F)
            pool.handover(I['recv_x'], I['y'])
            pool.place(I['a'], n=n, take_from=DF if v2 else F)
            torch.cuda.synchronize()
            st = pool.stats()
            used = pages - st['free_count']
            emit(bench='memory', version='v2' if v2 else 'v1', routing=routing, tiles=n, pool_pages=pages,
                 pages_used=used, MiB_used=used * 2, not_mapped=st['not_mapped'], errors=st['errors'],
                 recv_x_pages=st['objects'][I['y']]['pages_held'], h_pages=st['objects'][I['h']]['pages_held'],
                 a_pages=st['objects'][I['a']]['pages_held'], one_tile_per_page_recv_x=n,
                 leased=st['frame_states'][3])
            for o in ('h', 'a'):
                pool.release(I[o], False)
            if v2:
                pool.acquire(I['ep'])
            pool.release(I['y'], False)
            torch.cuda.synchronize()
            assert pool.stats()['free_count'] == pages - 226 and pool.stats()['errors'] == 0
            # per-kernel GPU time
            kt = kernel_times(lambda: layer_calls(pool, I, n, v2), args.reps)
            # whole sequence: eager (host launches) and CUDA graph
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(args.reps):
                layer_calls(pool, I, n, v2)
            torch.cuda.synchronize()
            eager = (time.perf_counter() - t0) / args.reps * 1e6
            g = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                layer_calls(pool, I, n, v2)
                torch.cuda.synchronize()
                with torch.cuda.graph(g, stream=s):
                    layer_calls(pool, I, n, v2)
            torch.cuda.synchronize()
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            reps = []
            for _ in range(5):
                ev[0].record()
                for _ in range(args.reps):
                    g.replay()
                ev[1].record(); torch.cuda.synchronize()
                reps.append(ev[0].elapsed_time(ev[1]) * 1e3 / args.reps)
            st = pool.stats()
            assert st['errors'] == 0 and st['free_count'] == pages - 226, st
            cn = kernel_times.counts
            calls = {k.replace('k_', ''): round(v / cn[k], 2) for k, v in kt.items() if k.startswith('k_')}
            ncalls = {k.replace('k_', ''): round(cn[k]) for k in kt if k.startswith('k_')}
            emit(bench='calls', version='v2' if v2 else 'v1', routing=routing, tiles=n, pool_pages=pages, per_call_us=calls, calls_per_layer=ncalls,
                 kernel_sum_us=round(sum(kt.values()), 1), graph_us=round(stt.median(reps), 1), eager_us=round(eager, 1),
                 launches=11 if v2 else 9)
            del g, pool


def bench_scale(E, args):
    pool, I = make_pool(E, 1200, pinned_ep=True)
    for n in (16, 64, 128, 256, 512, 1024):
        def f():
            pool.place(I['recv_x'], n=n, take_from=ttp.src(ttp.FREE))
            pool.release(I['recv_x'], False)
        kt = kernel_times(f, args.reps)
        def g2():
            pool.place(I['h'], n=n, take_from=ttp.src(ttp.FREE))
            pool.release(I['h'], False)
        kh = kernel_times(g2, args.reps)
        emit(bench='scale', tiles=n, place_recv_x_us=round(kt.get('k_place', 0), 2), release_recv_x_us=round(kt.get('k_release', 0), 2),
             place_h_us=round(kh.get('k_place', 0), 2), release_h_us=round(kh.get('k_release', 0), 2), pool_pages=1200)


def bench_kv(E, args):
    import random
    rng = random.Random(0)
    pool, I = make_pool(E, 1200, pinned_ep=True)
    kv = I['kv']
    live = set()
    # fill half the KV grid, then free a random third: holes everywhere
    all_ids = list(range(16384))
    first = rng.sample(all_ids, 6000)
    pool.map_tiles(kv, torch.tensor(first, dtype=torch.int32, device='cuda'), take_from=ttp.src(ttp.FREE))
    live.update(first)
    gone = rng.sample(first, 2000)
    pool.unmap_tiles(kv, torch.tensor(gone, dtype=torch.int32, device='cuda'))
    live.difference_update(gone)
    torch.cuda.synchronize()
    st = pool.stats()
    emit(bench='kv_state', live_blocks=len(live), pages_held=st['objects'][kv]['pages_held'], holes=st['objects'][kv]['holes'])
    for k in (1, 16, 128, 512):
        free_ids = [t for t in all_ids if t not in live]
        add = torch.tensor(rng.sample(free_ids, k), dtype=torch.int32, device='cuda')
        def f():
            pool.map_tiles(kv, add, take_from=ttp.src(ttp.FREE))
            pool.unmap_tiles(kv, add)
        kt = kernel_times(f, args.reps)
        emit(bench='kv', blocks=k, map_us=round(kt.get('k_map_tiles', 0), 2), unmap_us=round(kt.get('k_unmap_tiles', 0), 2),
             holes_before=st['objects'][kv]['holes'])


def bench_lookup(E, args):
    """Tiles copied through the tile map (one 4-byte read per tile, then a contiguous tile) vs the same
    kernel over a dense tensor; plus the per-row variant (one lookup per row) for reference."""
    import random
    rng = random.Random(1)
    pool, I = make_pool(E, 1200, pinned_ep=True)
    pool.place(I['recv_x'], n=352, take_from=ttp.src(ttp.FREE))
    kv = I['kv']
    blocks = rng.sample(range(16384), 4000)
    pool.map_tiles(kv, torch.tensor(blocks, dtype=torch.int32, device='cuda'), take_from=ttp.src(ttp.FREE))
    for name, oid, tl, tb, tr in (('recv_x', I['recv_x'], list(range(352)), 14336 * 128, 128), ('kv', kv, blocks, 4096 * 64, 64)):
        tiles = torch.tensor(tl, dtype=torch.int32, device='cuda')
        # baseline: the same kernel over the same bytes, given the grid tiles directly (no tile-map read)
        codes = pool.tile_map(oid)[tiles.long()].contiguous()
        kp = kernel_times(lambda: pool.gather_tiles(oid, tiles, True), args.reps)
        kd = kernel_times(lambda: pool.gather_tiles(oid, codes, False), args.reps)
        rows = (tiles.long().view(-1, 1) * tr + torch.arange(tr, device='cuda').view(1, -1)).flatten()
        kr = kernel_times(lambda: pool.gather(oid, rows), args.reps)
        tp, td, trw = sum(v for k, v in kp.items() if k.startswith('k_gather_tiles')), sum(v for k, v in kd.items() if k.startswith('k_gather_tiles')), kr.get('k_gather', 0)
        nbytes = len(tl) * tb
        emit(bench='lookup', object=name, tiles=len(tl), tile_bytes=tb, MB=round(nbytes / 1e6),
             paged_us=round(tp, 1), dense_us=round(td, 1), paged_GBps=round(2 * nbytes / tp / 1e3, 1),
             dense_GBps=round(2 * nbytes / td / 1e3, 1), overhead_pct=round(100 * (tp / td - 1), 2),
             per_row_lookup_us=round(trw, 1))


def bench_host(E, args):
    pool, I = make_pool(E, 1200, pinned_ep=True, host_pages=640)
    for name, oid, k in (('recv_x', I['recv_x'], 128), ('kv', I['kv'], 1024)):
        if name == 'recv_x':
            pool.place(oid, n=k, take_from=ttp.src(ttp.FREE))
        else:
            pool.map_tiles(oid, torch.arange(k, dtype=torch.int32, device='cuda'), take_from=ttp.src(ttp.FREE))
        tiles = torch.arange(k, dtype=torch.int32, device='cuda')
        def f():
            pool.evict(oid, tiles)
            pool.prefetch(oid, tiles, take_from=ttp.src(ttp.FREE))
        kt = kernel_times(f, max(3, args.reps // 10))
        st = pool.stats()
        assert st['errors'] == 0, st
        tb = 14336 * 128 if name == 'recv_x' else 4096 * 64
        cp = kt.get('k_copy', 0) / 2
        emit(bench='host', object=name, tiles=k, MB=round(k * tb / 1e6), evict_plan_us=round(kt.get('k_evict_plan', 0), 1),
             evict_commit_us=round(kt.get('k_evict_commit', 0), 1), prefetch_plan_us=round(kt.get('k_prefetch_plan', 0), 1),
             prefetch_commit_us=round(kt.get('k_prefetch_commit', 0), 1), copy_us_each=round(cp, 1), copy_GBps=round(k * tb / cp / 1e3, 1))


def borrow_worker(rank, world, port, reps, outq):
    import torch.distributed as dist
    os.environ.update(MASTER_ADDR='127.0.0.1', MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', rank=rank, world_size=world, device_id=torch.device('cuda', rank))
    E = ttp.ext()
    pages = 616
    pool = E.TTPool(pages, PB, rank, world, 0)
    rx = pool.add_rows('recv_x', 14336, 128, 2048)
    pool.seal()
    ttp.connect(pool)
    hot = 0
    n_local = 235 if rank == hot else 222   # the doc's hot example: 235 local + 236 borrowed on the hot GPU
    want = 236 if rank == hot else 0
    times = {'lend': [], 'borrow': [], 'place': [], 'begin_epoch': []}
    got = 0
    for it in range(reps):
        dist.barrier()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            pool.begin_epoch()
            pool.place(rx, n=n_local, take_from=ttp.src(ttp.FREE))
            pool.lend(max_pages=0 if rank == hot else 195)
            torch.cuda.synchronize()
            dist.barrier()   # every lender has published: borrow is timed without waiting for them
            pool.borrow(rx, first=n_local, n=want)
            torch.cuda.synchronize()
        for e in prof.key_averages():
            name = e.key.replace('(anonymous namespace)::', '').split('(')[0]
            for k in times:
                if name == 'k_' + k:
                    times[k].append(e.self_device_time_total)
        m = pool.tile_map(rx)[n_local:n_local + want]
        got = int((m <= -2).sum())
        torch.cuda.synchronize()
        dist.barrier()
        pool.release(rx, False)
        torch.cuda.synchronize()
    med = {k: round(stt.median(v[1:]), 1) if len(v) > 1 else None for k, v in times.items()}
    res = [None] * world
    dist.all_gather_object(res, dict(rank=rank, got=got, want=want, **med))
    if rank == 0:
        outq.put(res)
    dist.destroy_process_group()


def bench_borrow(args):
    ctx = torch.multiprocessing.get_context('spawn')
    q = ctx.SimpleQueue()
    torch.multiprocessing.start_processes(borrow_worker, args=(args.world, args.port, 20, q), nprocs=args.world, start_method='spawn')
    res = q.get()
    hot = res[0]
    lenders = res[1:]
    emit(bench='borrow', world=args.world, hot_tiles_borrowed=hot['got'], wanted=hot['want'], borrow_us=hot['borrow'],
         hot_place_us=hot['place'], lend_us_median_lender=stt.median(r['lend'] for r in lenders),
         begin_epoch_us=hot['begin_epoch'], note='borrow timed after every lender published (no waiting)')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--world', type=int, default=1)
    p.add_argument('--port', type=int, default=29951)
    p.add_argument('--reps', type=int, default=50)
    p.add_argument('--only', default='calls,scale,kv,lookup,host,borrow')
    p.add_argument('--out', default=str(Path(__file__).resolve().parent / 'results' / 'ttp_micro.jsonl'))
    args = p.parse_args()
    E = ttp.ext()
    only = args.only.split(',')
    emit(bench='env', gpu=torch.cuda.get_device_name(), torch=torch.__version__, page_bytes=PB)
    if 'calls' in only:
        bench_calls(E, args)
    if 'scale' in only:
        bench_scale(E, args)
    if 'kv' in only:
        bench_kv(E, args)
    if 'lookup' in only:
        bench_lookup(E, args)
    if 'host' in only:
        bench_host(E, args)
    if 'borrow' in only and args.world > 1:
        bench_borrow(args)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'w') as f:
        for r in OUT:
            f.write(json.dumps(r) + '\n')
