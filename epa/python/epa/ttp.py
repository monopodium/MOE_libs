"""epa.ttp: the EPArena two-table pool (include/epa/ttp.cuh, csrc/ttp_ext.cu).

    from epa import ttp
    ext = ttp.ext()
    pool = ext.TTPool(num_pages, 2 << 20, rank, world, host_pages)
    x = pool.add_rows('recv_x', 14336, 128, max_tiles)
    pool.seal(); ttp.connect(pool, group)          # peers (IPC), when world > 1
    pool.place(x, n=222, take_from=ttp.src(ttp.FREE))
"""
from .build import ROOT, load

FREE, DONORS, END, PEER = 0xFD, 0xFC, 0xFF, 0x80
IDLE, ACTIVE, PARKED = 0, 1, 2
FRAME_STATES = ['FREE', 'OWNED', 'DONATED', 'LEASED', 'LENT', 'PINNED', 'MOVING']
ERRORS = {1: 'acquire_busy', 2: 'handover', 4: 'host_full', 8: 'bad_arg', 16: 'not_local'}
_ext = None


def ext(verbose=False):
    global _ext
    if _ext is None:
        _ext = load('epa_ttp', [ROOT / 'csrc' / 'ttp_ext.cu'], verbose=verbose)
    return _ext


def peer(obj):
    return PEER | obj


def src(*s):
    """take_from: up to 4 sources (FREE, DONORS, peer(obj))."""
    v = 0xFFFFFFFF
    for i, x in enumerate(s[:4]):
        v = (v & ~(0xFF << (8 * i))) | (x << (8 * i))
    return v


def connect(pool, group=None, pages_ptrs=()):
    """Map every peer's pool (IPC handles over torch.distributed)."""
    import torch
    import torch.distributed as dist
    hp, hc = pool.ipc_handles()
    world = dist.get_world_size(group)
    allp, allc = [None] * world, [None] * world
    dist.all_gather_object(allp, hp.numpy().tobytes(), group=group)
    dist.all_gather_object(allc, hc.numpy().tobytes(), group=group)
    t = lambda b: torch.frombuffer(bytearray(b), dtype=torch.uint8)
    pool.open_peers([t(b) for b in allp], [t(b) for b in allc], list(pages_ptrs))
    torch.cuda.synchronize()
    dist.barrier(group)


# run(): programs of run-time calls in one launch (csrc/ttp_ext.cu, k_run)
OPS = dict(end=0, begin=1, acquire=2, release=3, park=4, handover=5, place=6, map=7, unmap=8, lend=9, borrow=10,
           wait=11, wait_all=12, diff=13, acquire_if=14)


def dev(i):
    """A count argument read from vals[i] on the device."""
    return -(i + 1)


def program(*ops, device='cuda'):
    """ops: tuples like ('place', obj, n_or_dev, take_from); returns the int32 program tensor."""
    import torch
    out = []
    for op in ops:
        out.append(OPS[op[0]])
        for x in op[1:]:
            out.append(int(x) if int(x) < (1 << 31) else int(x) - (1 << 32))
    out.append(0)
    return torch.tensor(out, dtype=torch.int32, device=device)
