"""DistMOE's memory as one EPArena two-table pool (epa::ttp, include/epa/ttp.cuh).

Every byte DistMOE allocates for itself lives in one pool per GPU, made once per context and
mapped by every peer (CUDA IPC):

    object        kind   state                         what it holds
    routing       BYTES  pinned                        expert ids peers read
    dispatch      BYTES  pinned                        x published for peers' gathers, grad-x routes
    combine       BYTES  pinned                        h3 routes peers scatter, grad h3 for peers
    signals       BYTES  pinned                        barrier signal pads
    ptrs[l]       BYTES  pinned                        layer l's routing pointer tables (fwd -> bwd)
    route_tmp     BYTES  pinned                        per-call routing pointer scratch
    frame         ROWS   placed per planner call       the call's scratch, from the top free run
    ck[s, l]      ROWS   placed in forward, released   layer l's checkpoint, from the lowest free run
                         in backward

ROWS objects here have one 2 MiB page per tile: DistMOE's kernels address a tensor as base +
row * stride, so each object is placed as one run of pages (see _ttp_plan.cu). The fixed objects
have the same offsets on every GPU, so a peer's buffer is the peer's pool base plus that offset
(_TtpSymmetricMemory below stands in for torch symmetric memory). Tensors DistMOE returns to its
caller (the layer output, grad x, grad scores, weight gradients) are the caller's, as for any
PyTorch op.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Sequence

import torch
import torch.distributed as dist

PAGE = 2 << 20
EPA_ROOT = Path(os.environ.get('EPA_ROOT', Path(__file__).resolve().parents[4]))
_TTP = None
_PLAN = None
_SIGNAL_PAD_BYTES = 32 * 72 * 4


def _ext():
    global _TTP, _PLAN
    if _TTP is None:
        import sys
        sys.path.insert(0, str(EPA_ROOT / 'python'))
        from epa import ttp, build   # noqa: E402  (the EPArena repo, not the vendored copy)
        _TTP = (ttp, ttp.ext())
        _PLAN = build.load('dm_ttp_plan', [Path(__file__).with_name('_ttp_plan.cu')])
    return _TTP, _PLAN


def pages(nbytes: int) -> int:
    return (int(nbytes) + PAGE - 1) // PAGE


class _TtpSymmetricMemory:
    """A pinned BYTES object of the pool as a torch symmetric-memory handle: the same offset in
    every GPU's pool; peers' pools are mapped by IPC."""

    def __init__(self, pool: 'TtpPool', obj: int, nbytes: int, signal_obj: int):
        self.rank, self.world_size = pool.rank, pool.world
        self.buffer_size = nbytes
        first = pool.pool.bytes_first_page(obj) * PAGE
        sig = pool.pool.bytes_first_page(signal_obj) * PAGE
        self.buffer_ptrs = [int(b) + first for b in pool.peer_bases]
        self.signal_pad_ptrs = [int(b) + sig for b in pool.peer_bases]
        self._payload = pool.pool.bytes_tensor(obj)[:nbytes]
        self._signal_pad = pool.pool.bytes_tensor(signal_obj)[:_SIGNAL_PAD_BYTES]

    def get_buffer(self, rank: int, sizes: Sequence[int], dtype: torch.dtype, storage_offset: int = 0) -> torch.Tensor:
        if rank != self.rank:
            raise ValueError('only the local view of a pool buffer is a tensor (peers: buffer_ptrs)')
        start = storage_offset * dtype.itemsize
        end = start + math.prod(sizes) * dtype.itemsize
        if end > self.buffer_size:
            raise ValueError(f'requested {end} bytes from a {self.buffer_size}-byte pool buffer')
        return self._payload[start:end].view(dtype).view(tuple(sizes))

    def get_signal_pad(self, rank: int, sizes: tuple[int, ...] = (), dtype: torch.dtype | None = None,
                       storage_offset: int = 0) -> torch.Tensor:
        dtype = torch.uint32 if dtype is None else dtype
        if not sizes:
            sizes = (_SIGNAL_PAD_BYTES // dtype.itemsize,)
        start = storage_offset * dtype.itemsize
        return self._signal_pad[start:start + math.prod(sizes) * dtype.itemsize].view(dtype).view(sizes)


class TtpPool:
    """One context's pool: the fixed objects (sizes in bytes, in order) and the activation part."""

    def __init__(self, group, device, fixed: dict[str, int], activation_bytes: int, *, num_slots: int,
                 num_layers: int, frame_rows: dict[str, int] | None = None, max_rows: int = 0, tile_rows: int = 128):
        """frame_rows: row bytes of the aligned frame's six tensor objects (x_gathered, h1, h2, grad_h2,
        grad_h3_gathered, grad_h1: 128-row tiles, at most max_rows rows)."""
        (ttp, TT), _ = _ext()
        self.ttp = ttp
        self.group = group
        self.rank, self.world = dist.get_rank(group), dist.get_world_size(group)
        self.fixed_pages = sum(pages(b) for b in fixed.values()) + pages(_SIGNAL_PAD_BYTES)
        self.activation_pages = pages(activation_bytes)
        self.num_pages = self.fixed_pages + self.activation_pages
        with torch.cuda.device(device):
            self.pool = TT.TTPool(self.num_pages, PAGE, self.rank, self.world, 0)
            self.obj = {name: self.pool.add_bytes(name, nbytes, True) for name, nbytes in fixed.items()}
            self.obj['signals'] = self.pool.add_bytes('signals', _SIGNAL_PAD_BYTES, True)
            self.obj['frame'] = self.pool.add_rows('frame', PAGE, 1, self.num_pages)
            self.tile_rows = tile_rows
            self.max_tiles = max_rows // tile_rows + 2
            self.fobj = None
            if frame_rows:
                for name, rb in frame_rows.items():
                    o = self.pool.add_rows(f'f.{name}', rb, tile_rows, self.max_tiles)
                    self.fobj = o if self.fobj is None else self.fobj
            self.ck0 = None
            for s in range(num_slots):
                for li in range(num_layers):
                    o = self.pool.add_rows(f'ck{s}.{li}', PAGE, 1, self.num_pages)
                    self.ck0 = o if self.ck0 is None else self.ck0
            self.pool.seal()
            ttp.connect(self.pool, group)
            self.peer_bases = self.pool.peer_pages_tensor().tolist()[: self.world]
            self.peer_bases[self.rank] = self.pool.pages_ptr()
            self.tiles = torch.arange(self.num_pages + 1, dtype=torch.int32, device=device)
            # planner state (_ttp_plan.cu): [0] checkpoint to release at the next call, [1] fewest free
            # pages seen, [2, 3] the frame's run, [4 + 2i, 5 + 2i] checkpoint i's run
            self.state = torch.zeros(4 + 2 * num_slots * num_layers + 12 + 2 + 3, dtype=torch.int64, device=device)
            self.state[0], self.state[1] = -1, self.num_pages
            # tile maps of the frame tensors (kernels/_tile_map.py), one int64 address per tensor:
            # forward x_gathered, h1, h2; backward x_gathered, h1, h2, grad_h2, grad_h3_gathered,
            # grad_h1. Step 1: the identity map (rows where the offsets put them, 128-row tiles)
            self.identity_map = torch.arange(self.max_tiles + 2, dtype=torch.int32, device=device)
            self.maps = torch.full((6,), self.identity_map.data_ptr(), dtype=torch.int64, device=device)
        for b in self.pool.peer_pages_tensor().tolist()[: self.world]:
            assert b % PAGE == 0
        self.num_slots, self.num_layers = num_slots, num_layers

    # views
    def symmetric(self, name: str, nbytes: int) -> _TtpSymmetricMemory:
        return _TtpSymmetricMemory(self, self.obj[name], nbytes, self.obj['signals'])

    def bytes_view(self, name: str, nbytes: int) -> torch.Tensor:
        return self.pool.bytes_tensor(self.obj[name])[:nbytes]

    def pages_u8(self) -> torch.Tensor:
        """The whole pool as uint8: the activation base (planner offsets are from the pool base)."""
        return self.pool.pages_view(PAGE, torch.uint8).view(-1)

    def total_bytes(self) -> int:
        st = self.pool.layout() if hasattr(self.pool, 'layout') else None
        del st
        return self.num_pages * PAGE

    def errors(self) -> int:
        return int(self.pool.stats()['errors'])

    # routing tables (host side: which ptrs object a layer's forward fills; its backward gives it back)
    def reset_tables(self):
        self.free_tables = list(reversed(self.tables))
        self.table_of = {}

    def routing_alloc(self):
        """An allocator for one dist_dispatch_routing call: kept tensors in a free ptrs object (until
        the layer's backward), per-call ones in route_tmp."""
        if not self.free_tables:
            raise RuntimeError('EPArena pool: more live layers than routing table objects')
        name = self.free_tables.pop()
        self.last_table = name
        regions = {True: [name, 0], False: ['route_tmp', 0]}

        def alloc(shape, dtype, kept):
            region = regions[bool(kept)]
            view = self.pool.bytes_tensor(self.obj[region[0]])
            n = math.prod(shape) * dtype.itemsize
            start = (region[1] + 255) // 256 * 256
            if start + n > view.numel():
                raise RuntimeError(f'EPArena pool: {region[0]} too small ({start + n} > {view.numel()})')
            region[1] = start + n
            t = view[start:start + n].view(dtype).view(shape)
            if kept:
                self.table_of[t.data_ptr()] = name
            return t
        return alloc

    def give_back_last_table(self):
        """A call no backward consumes (inference, no_grad): its table is free once the call's kernels
        are enqueued (later writers follow them in stream order)."""
        name = getattr(self, 'last_table', None)
        if name is not None:
            self.last_table = None
            for k in [k for k, v in self.table_of.items() if v == name]:
                del self.table_of[k]
            self.free_tables.append(name)

    def give_back_table(self, t: torch.Tensor):
        """After a backward read its routing tables (any kept tensor of that call)."""
        name = self.table_of.pop(t.data_ptr(), None)
        if name is not None:
            self.free_tables.append(name)

    # route_tmp outside routing: [0] recompute pointers, [1], [2] a ring of round slices of a pointer
    # table (each consumed by one kernel before the next is written, stream order)
    def scratch_table(self, like: torch.Tensor, i: int) -> torch.Tensor:
        view = self.pool.bytes_tensor(self.obj['route_tmp'])
        n = like.numel() * like.element_size()
        step = (n + 255) // 256 * 256
        assert (i + 1) * step <= view.numel(), 'route_tmp too small for a pointer table'
        return view[i * step: i * step + n].view(like.dtype).view(like.shape)

    def round_slice(self, like: torch.Tensor) -> torch.Tensor:
        self._ring = 1 - getattr(self, '_ring', 0)
        return self.scratch_table(like, 1 + self._ring)

    # planner (one warp per call, see _ttp_plan.cu)
    align = False   # expert groups padded to 128 rows (api._epa_m): frames hold whole 128-row tiles
    # debug (env DISTMOE_TM_REVERSE=1): the call's per-expert row counts (int64), so a one-round frame
    # holds its expert groups in reverse order and every kernel must address them through the maps
    rev_groups = None

    def shape(self, mc, slot_pages: int, lean: bool, layers_in_slot: int | None = None) -> list[int]:
        es = mc.element_size
        L = self.num_layers if layers_in_slot is None else layers_in_slot
        return [mc.num_tokens, mc.topk, mc.hidden_dim * es, mc.intermediate_dim * es, self.world, self.num_slots,
                L, self.num_layers, int(slot_pages), self.fobj if self.align else self.obj['frame'], 0 if self.ck0 is None else self.ck0,
                int(lean) | (2 if self.align else 0) | (4 if self.ck_host_first else 0), self.max_tiles, self.tile_rows,
                self.min_tiles, self.host_tiles, self.host_off, self.host_ck_pages]

    # host fallback (EpaConfig.host_fallback): pinned host memory the GPU addresses directly (UVA), at
    # pool base + host_off: a checkpoint stack, then one frame of host_tiles tiles
    min_tiles = host_tiles = host_off = host_ck_pages = 0
    host_buf = None
    ck_host_first = False
    window_rows = None   # the rounds' window when the host fallback sets it (else the configured one)
    tier = 'A'

    def enable_host(self, min_tiles: int, host_tiles: int, ck_pages: int, frame_row_bytes: int,
                    ck_host_first: bool = False, tier: str = 'A'):
        assert self.align, 'the host fallback needs tile-mapped frames (DISTMOE_EPA_ALIGN=1)'
        nbytes = ck_pages * PAGE + host_tiles * self.tile_rows * frame_row_bytes
        self.host_buf = torch.empty(nbytes + PAGE, dtype=torch.uint8, pin_memory=True)
        base = (self.host_buf.data_ptr() + PAGE - 1) // PAGE * PAGE
        self.min_tiles, self.host_tiles, self.host_ck_pages = int(min_tiles), int(host_tiles), int(ck_pages)
        self.ck_host_first, self.tier = bool(ck_host_first), tier
        self.window_rows = int(min_tiles) * self.tile_rows
        self.host_off = base - self.pool.pages_ptr()
        self.host_bytes = nbytes
        from .kernels._tile_map import UNBOUNDED_BUFFERS
        UNBOUNDED_BUFFERS.add(self.pool.pages_ptr())

    def host_counts(self) -> tuple[int, int]:
        """(frames, checkpoints) placed in host memory since the pool was made."""
        i = 4 + 2 * self.num_slots * self.num_layers + 12 + 2
        return int(self.state[i + 1].item()), int(self.state[i + 2].item())

    def plan_forward(self, shape, recv_1, recv_R, recv_snap_R, saved_R, layer_N, slot_1, need_recompute_1, offs,
                     frame_rows_1, tm=None, scratch=False):
        """tm: int64 [3, 2] [offset, tile map] of x_gathered, h1, h2 (aligned groups only).
        scratch: a forward no backward consumes: the frame only, no checkpoint, layer state unchanged."""
        _, plan = _ext()
        plan.plan_forward(self.pool.pages_ptr(), self.pool.ctl_ptr(), shape, recv_1, recv_R, recv_snap_R, saved_R,
                          layer_N, slot_1, need_recompute_1, offs, frame_rows_1, self.state,
                          None if tm is None else self.maps, tm, self.identity_map, self.rev_groups, scratch)

    def plan_backward(self, shape, recv_1, recv_R, saved_R, layer_N, slot_1, need_recompute_1, fwd_xg_1, fwd_h1_1,
                      offs, frame_out, tm=None):
        """tm: int64 [6, 2] [offset, tile map] of the six backward tensors (aligned groups only)."""
        _, plan = _ext()
        plan.plan_backward(self.pool.pages_ptr(), self.pool.ctl_ptr(), shape, recv_1, recv_R, saved_R, layer_N,
                           slot_1, need_recompute_1, fwd_xg_1, fwd_h1_1, offs, frame_out, self.state,
                           None if tm is None else self.maps, tm, self.identity_map, self.rev_groups)

    def reset(self, shape):
        _, plan = _ext()
        plan.reset(self.pool.pages_ptr(), self.pool.ctl_ptr(), shape, self.state)
