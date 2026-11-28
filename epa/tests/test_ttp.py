"""Correctness tests of epa::ttp (the two-table pool). One GPU: placement, grid packing, release /
donate / acquire, handover, sparse map / unmap with hole reuse, evict / prefetch. Several GPUs
(--world N): lend / borrow, the peer(obj) source, wait_state, begin_epoch returning lent pages.

After every step the tables are checked against each other (check()):
  - every mapped local grid tile lies in pages its object holds, and each page's tile count equals the
    number of its holder's mapped grid tiles that touch it
  - no byte of the pool belongs to two objects' tiles
  - the free bitmap, free_count and the FREE frames agree; reverse maps invert tile maps
and data is checked by writing rows through the tile maps (scatter) and reading them back (gather).

usage: python tests/test_ttp.py [--world 4]
"""
import argparse
import os
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python'))
from epa import ttp  # noqa: E402

MiB = 1 << 20
PB = 2 * MiB


def dec(f):
    f = int(f) & ((1 << 64) - 1)
    return dict(state=f & 7, owner=(f >> 3) & 255, holder=(f >> 11) & 255, gpu=(f >> 19) & 255, tiles=(f >> 27) & 255)


class Checker:
    def __init__(self, pool, objs):
        self.pool, self.objs = pool, objs   # objs: name -> (id, row_bytes, tile_rows, alias)

    def check(self, where=''):
        torch.cuda.synchronize()
        pool = self.pool
        st = pool.stats()
        assert st['errors'] == 0 or where.startswith('expect_err'), f'{where}: errors {st["errors"]}'
        N = pool.num_pages()
        fr = [dec(f) for f in pool.frames().cpu().tolist()]
        lay = pool.layout().tolist()
        ctl = pool.ctl_tensor().cpu()
        bm = ctl[lay[3]:lay[3] + 4 * ((N + 31) // 32)].view(torch.int32).tolist()
        bits = [(bm[p >> 5] >> (p & 31)) & 1 for p in range(N)]
        nfree = sum(bits)
        assert nfree == st['free_count'], f'{where}: bitmap {nfree} != free_count {st["free_count"]}'
        for p in range(N):
            if bits[p]:
                assert fr[p]['state'] == 0, f'{where}: page {p} in bitmap but state {fr[p]}'
        owner_of_byte = []   # (start, end, obj)
        touch = {}           # page -> count of holder's tiles
        for name, (oid, rb, tr, alias) in self.objs.items():
            if alias >= 0:
                continue
            tb = rb * tr
            m = pool.tile_map(oid).cpu().tolist()
            rv = pool.rev_map(oid).cpu().tolist()
            for t, c in enumerate(m):
                if c >= 0:
                    assert rv[c] == t, f'{where}: {name} rev[{c}]={rv[c]} != {t}'
                    lo, hi = c * tb, (c + 1) * tb
                    owner_of_byte.append((lo, hi, name))
                    for pg in range(lo // PB, (hi - 1) // PB + 1):
                        f = fr[pg]
                        holders = {oid} | {o2 for n2, (o2, *_r, a2) in self.objs.items() if a2 == oid}
                        assert f['holder'] in holders and f['state'] in (1, 3, 5, 6), f'{where}: {name} tile {t} -> c {c} page {pg} frame {f}'
                        touch[pg] = touch.get(pg, 0) + 1
            for c, t in enumerate(rv):
                if t >= 0:
                    assert m[t] == c, f'{where}: {name} rev {c}->{t} but map {m[t]}'
        for pg, n in touch.items():
            assert fr[pg]['tiles'] == n, f'{where}: page {pg} tiles {fr[pg]["tiles"]} != {n} ({fr[pg]})'
        owner_of_byte.sort()
        for (a0, a1, n0), (b0, b1, n1) in zip(owner_of_byte, owner_of_byte[1:]):
            assert a1 <= b0, f'{where}: tiles overlap {n0} [{a0},{a1}) and {n1} [{b0},{b1})'
        return st, fr


def rows_of(pool, oid, tile_rows):
    m = pool.tile_map(oid).cpu()
    ts = (m != -1).nonzero().flatten()
    if ts.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device='cuda')
    return (ts.view(-1, 1) * tile_rows + torch.arange(tile_rows).view(1, -1)).flatten().cuda()


def roundtrip(pool, oid, rb, tr, gen, where):
    rows = rows_of(pool, oid, tr)
    if rows.numel() == 0:
        return None
    data = torch.randint(0, 255, (rows.numel(), rb), dtype=torch.uint8, device='cuda', generator=gen)
    pool.scatter(oid, rows, data)
    back = pool.gather(oid, rows)
    torch.cuda.synchronize()
    assert torch.equal(back, data), f'{where}: data mismatch'
    return rows, data


def single(args):
    E = ttp.ext()
    gen = torch.Generator(device='cuda').manual_seed(0)
    N = 800
    pool = E.TTPool(N, PB, 0, 1, 64)
    ep = pool.add_bytes('ep', 452 * MiB, pinned=False)
    rx = pool.add_rows('recv_x', 14336, 128, 1024)
    h = pool.add_rows('h', 8192, 128, 1024)
    a = pool.add_rows('a', 4096, 128, 1024)
    y = pool.add_rows('y', 14336, 128, 1024, alias=rx)
    yb = pool.add_rows('y_b', 14336, 128, 1024)
    kv = pool.add_rows('kv', 4096, 64, 8192)
    pool.seal()
    objs = dict(recv_x=(rx, 14336, 128, -1), h=(h, 8192, 128, -1), a=(a, 4096, 128, -1), y=(y, 14336, 128, rx),
                y_b=(yb, 14336, 128, -1), kv=(kv, 4096, 64, -1))
    C = Checker(pool, objs)
    st, fr = C.check('seal')
    assert st['free_count'] == N - 226 and sum(f['state'] == 1 and f['owner'] == ep for f in fr) == 226, 'ep at the bottom, 226 pages'
    print('seal ok: ep = 226 pages at the bottom, free', st['free_count'])

    # 1. dense placement on the grid: 222 recv_x tiles in one run = 195 pages (not 222)
    F = ttp.src(ttp.FREE)
    pool.begin_epoch()
    pool.place(rx, n=222, take_from=F)
    st, fr = C.check('place recv_x')
    held = st['objects'][rx]['pages_held']
    assert held == 195, f'recv_x 222 tiles should hold 195 pages, holds {held}'
    assert min(p for p in range(N) if fr[p]['holder'] == rx) >= N - 195, 'recv_x from the top'
    roundtrip(pool, rx, 14336, 128, gen, 'recv_x data')
    print('place recv_x 222 tiles -> 195 pages at the top, data ok')

    pool.place(h, n=222, take_from=F)
    pool.place(a, n=222, take_from=F)
    st, _ = C.check('place h a')
    assert st['objects'][h]['pages_held'] == 111 and st['objects'][a]['pages_held'] == 56, st['objects']
    rd = roundtrip(pool, rx, 14336, 128, gen, 'recv_x after h/a')
    roundtrip(pool, h, 8192, 128, gen, 'h data')
    roundtrip(pool, a, 4096, 128, gen, 'a data')
    back = pool.gather(rx, rd[0]); torch.cuda.synchronize()
    assert torch.equal(back, rd[1]), 'h / a placement overwrote recv_x'
    print('place h (111 pages), a (56 pages); no overlap, data ok')

    # 2. place smaller / larger again
    pool.place(h, n=100, take_from=F)
    st, _ = C.check('shrink h')
    assert st['objects'][h]['pages_held'] == 50, st['objects'][h]
    pool.place(h, n=222, take_from=F)
    C.check('grow h')
    print('place shrink / grow ok')

    # 3. handover recv_x -> y; release y frees recv_x's pages
    pool.handover(rx, y)
    st, _ = C.check('handover')
    assert st['objects'][y]['state'] == ttp.ACTIVE and st['objects'][rx]['state'] == ttp.IDLE
    back = pool.gather(y, rd[0]); torch.cuda.synchronize()
    assert torch.equal(back, rd[1]), 'y does not read recv_x rows after handover'
    for o in (y, h, a):
        pool.release(o, False)
    st, _ = C.check('release all')
    assert st['free_count'] == N - 226, st['free_count']
    print('handover recv_x -> y (same rows), release y/h/a: every page back, free', st['free_count'])

    # 4. donate the EP buffer (v2): h and a sit in its pages; acquire fails until they are released
    pool.release(ep, True)
    st, fr = C.check('donate ep')
    assert st['frame_states'][2] == 226, st['frame_states']
    D = ttp.src(ttp.DONORS, ttp.FREE)
    pool.place(h, n=222, take_from=D)
    pool.place(a, n=222, take_from=D)
    st, fr = C.check('h a from donors')
    leased = sum(f['state'] == 3 for f in fr)
    assert st['objects'][h]['pages_held'] == 111 and st['objects'][a]['pages_held'] == 56 and leased == 167, (st['objects'], leased)
    assert st['objects'][ep]['pages_out'] == 167
    roundtrip(pool, h, 8192, 128, gen, 'h in donated pages')
    pool.acquire(ep)
    st, _ = C.check('expect_err acquire busy')
    assert st['errors'] & 1, 'acquire while leased must flag'
    pool.release(h, False); pool.release(a, False)
    st, _ = C.check('expect_err after release h a')
    assert st['objects'][ep]['pages_out'] == 0
    torch.cuda.synchronize()
    pool.clear_errors()
    pool.acquire(ep)
    st, fr = C.check('acquire ep')
    assert st['objects'][ep]['state'] == ttp.ACTIVE and sum(f['owner'] == ep and f['state'] == 1 for f in fr) == 226, st
    print('v2: EP donated, h + a in 167 leased EP pages, acquire refused while leased, ok after release')

    # 5. sparse KV: map / unmap random blocks, holes reused, data survives
    rng = random.Random(1)
    live = {}
    for step in range(30):
        free_ids = [t for t in range(8192) if t not in live]
        new = rng.sample(free_ids, rng.randint(1, 120))
        tt = torch.tensor(new, dtype=torch.int32, device='cuda')
        pool.map_tiles(kv, tt, take_from=ttp.src(ttp.FREE))
        for t in new:
            live[t] = None
        if live and step % 2:
            gone = rng.sample(sorted(live), rng.randint(1, len(live) // 2 + 1))
            pool.unmap_tiles(kv, torch.tensor(gone, dtype=torch.int32, device='cuda'))
            for t in gone:
                del live[t]
        st, _ = C.check(f'kv step {step}')
    held = st['objects'][kv]['pages_held']
    assert held * 8 - len(live) == st['objects'][kv]['holes'], (held, len(live), st['objects'][kv]['holes'])
    # fill the holes: the next map_tiles must not take new pages while holes exist
    k_fill = st['objects'][kv]['holes']
    free_ids = [t for t in range(8192) if t not in live][:k_fill]
    pool.map_tiles(kv, torch.tensor(free_ids, dtype=torch.int32, device='cuda'), take_from=ttp.src(ttp.FREE))
    st2, _ = C.check('kv fill holes')
    assert st2['objects'][kv]['pages_held'] == held and st2['objects'][kv]['holes'] == 0, (held, st2['objects'][kv])
    for t in free_ids:
        live[t] = None
    kd = roundtrip(pool, kv, 4096, 64, gen, 'kv data')
    print(f'kv: {len(live)} blocks in {held} pages, {k_fill} holes reused without new pages, data ok')

    # 6. evict / prefetch through the host tier
    some = sorted(live)[:40]
    tt = torch.tensor(some, dtype=torch.int32, device='cuda')
    pool.evict(kv, tt)
    st, _ = C.check('evict')
    codes = pool.tile_map(kv).cpu()[some]
    assert all(((-c - 2) >> 24) == 63 for c in codes.tolist()), 'evicted tiles must point at host memory'
    back = pool.gather(kv, kd[0]); torch.cuda.synchronize()
    assert torch.equal(back, kd[1]), 'evicted rows read from host differ'
    pool.prefetch(kv, tt, take_from=ttp.src(ttp.FREE))
    st, _ = C.check('prefetch')
    assert (pool.tile_map(kv).cpu()[some] >= 0).all()
    back = pool.gather(kv, kd[0]); torch.cuda.synchronize()
    assert torch.equal(back, kd[1]), 'prefetched rows differ'
    assert st['host_free'] == 64
    print('evict 40 kv blocks to host (read in place from host), prefetch back: data ok, host pages all free')
    pool.release(kv, False)
    st, _ = C.check('release kv')
    assert st['free_count'] == N - 226
    print('SINGLE OK')


def multi(rank, world, port):
    import torch.distributed as dist
    os.environ.update(MASTER_ADDR='127.0.0.1', MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', rank=rank, world_size=world, device_id=torch.device('cuda', rank))
    E = ttp.ext()
    N = 300
    pool = E.TTPool(N, PB, rank, world, 0)
    rx = pool.add_rows('recv_x', 14336, 128, 2048)
    h = pool.add_rows('h', 8192, 128, 2048)
    yb = pool.add_rows('y_b', 14336, 128, 2048)
    pool.seal()
    ttp.connect(pool)
    objs = dict(recv_x=(rx, 14336, 128, -1), h=(h, 8192, 128, -1), y_b=(yb, 14336, 128, -1))
    C = Checker(pool, objs)
    gen = torch.Generator(device='cuda').manual_seed(rank)
    nm_prev = 0
    for it in range(3):
        pool.begin_epoch()
        # rank 0 is short: 250 recv_x tiles (219 pages) + 100 h tiles (50 pages) of 300; the others lend 40 pages each
        n_local = 250 if rank == 0 else 60 + 10 * rank
        pool.place(rx, n=n_local, take_from=ttp.src(ttp.FREE))
        pool.place(h, n=100 if rank == 0 else 20, take_from=ttp.src(ttp.FREE))
        pool.lend(max_pages=0 if rank == 0 else 40)
        want = 150 if rank == 0 else 0
        pool.borrow(rx, first=n_local, n=want)
        torch.cuda.synchronize()
        st = pool.stats()
        m = pool.tile_map(rx).cpu()
        if rank == 0:
            codes = m[n_local:n_local + want]
            got = int((codes <= -2).sum())
            gpus = sorted({(-c - 2) >> 24 for c in codes.tolist() if c <= -2})
            assert got + int((codes == -1).sum()) == want and st['not_mapped'] - nm_prev == want - got, (got, st['not_mapped'], nm_prev)
            assert len(gpus) == world - 1, f'should borrow from every lender: {gpus}'
            rows = (torch.arange(n_local, n_local + got).view(-1, 1) * 128 + torch.arange(128).view(1, -1)).flatten().cuda()
            data = torch.randint(0, 255, (rows.numel(), 14336), dtype=torch.uint8, device='cuda', generator=gen)
            pool.scatter(rx, rows, data)   # rows written into the lenders' pages over NVLink
            back = pool.gather(rx, rows); torch.cuda.synchronize()
            assert torch.equal(back, data), 'borrowed rows'
            # peer(recv_x): y_b on the same remote pages once free pages (the released h) run out
            pool.release(h, False)
            tiles = torch.arange(n_local, n_local + want, dtype=torch.int32, device='cuda')
            pool.map_tiles(yb, tiles, take_from=ttp.src(ttp.FREE, ttp.peer(rx)))
            torch.cuda.synchronize()
            mb = pool.tile_map(yb).cpu()[n_local:n_local + want]
            n_loc, n_peer, n_none = int((mb >= 0).sum()), int((mb <= -2).sum()), int((mb == -1).sum())
            assert n_loc > 0 and n_peer > 0, f'expected both local and peer y_b tiles: {n_loc} {n_peer}'
            assert n_loc + n_peer + n_none == want
            assert torch.equal(mb[mb <= -2], codes[mb <= -2]), 'peer y_b tiles must be the borrowed recv_x pages'
            nm_prev = pool.stats()['not_mapped']
            print(f'[it {it}] rank 0 borrowed {got}/{want} tiles from GPUs {gpus} ({want - got} not mapped); data over NVLink ok; '
                  f'y_b: {n_loc} local (released h pages), {n_peer} on the lenders\' pages, {n_none} not mapped', flush=True)
        C.check(f'multi it {it} rank {rank}')
        dist.barrier()
        if rank != 0:   # the lent pages: claimed ones are LENT, owned by no object of this GPU
            fr = [dec(f) for f in pool.frames().cpu().tolist()]
            lent = sum(f['state'] == 4 for f in fr)
            assert 0 < lent <= 40 and st['lend_count'] == 40, (lent, st['lend_count'])
        dist.barrier()
        for o in (rx, h, yb):
            pool.release(o, False)
        torch.cuda.synchronize()
        dist.barrier()
    # wait_state: rank 1 waits for rank 0's recv_x to become ACTIVE
    if world > 1:
        side = torch.cuda.Stream()
        if rank == 1:   # on a side stream: the NCCL barrier below must not queue behind the wait
            with torch.cuda.stream(side):
                pool.wait_state(0, rx, ttp.ACTIVE)
        dist.barrier()
        if rank == 0:
            pool.begin_epoch(); pool.place(rx, n=10, take_from=ttp.src(ttp.FREE)); torch.cuda.synchronize()
        if rank == 1:
            side.synchronize()
            print('rank 1 saw rank 0 recv_x ACTIVE (wait_state)', flush=True)
        dist.barrier()
    pool.begin_epoch()
    torch.cuda.synchronize()
    st = pool.stats()
    dist.barrier()
    print(f'rank {rank}: after begin_epoch free {st["free_count"]} (lent pages back)', flush=True)
    if rank == 0:
        print('MULTI OK', flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--world', type=int, default=1)
    p.add_argument('--port', type=int, default=29911)
    args = p.parse_args()
    ttp.ext()
    single(args)
    if args.world > 1:
        torch.multiprocessing.spawn(multi, args=(args.world, args.port), nprocs=args.world)
