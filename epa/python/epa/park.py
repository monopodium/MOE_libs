"""epa.park: keep a checkpoint on peer GPUs while its owner needs the space, then bring it back.

A layer's saved state (one contiguous range of the owner's pool) that the owner cannot keep
through the later layers is split into at most one piece per peer and copied into the kept
state of peers that have room (`push`). Before the layer's backward it is copied back into
the same local range (`pull`), so every consumer still reads one contiguous tensor.

    pieces: device [R, 3] int64, row h = (bytes, local byte offset, byte offset in peer h's buffer);
            bytes == 0: nothing on peer h (a GPU that is not parked has an all-zero table)
    copy_pieces(buf, peer_ptrs, pieces, to_peer=True)    # push, after the layer's forward
    copy_pieces(buf, peer_ptrs, pieces, to_peer=False)   # pull, before the layer's backward

`peer_ptrs[h]` is the base address of peer h's pool (a symmetric allocation). Sizes and
offsets are device tensors, so both copies are CUDA-graph safe and never sync; a piece of 0
bytes exits at once. Which peers hold what is decided by the library's planner (every GPU
computes the same table from the per-GPU kept bytes it already tracks).
"""
from __future__ import annotations

import torch

__all__ = ['copy_pieces', 'PIECE_COLS']

PIECE_COLS = 3   # bytes, local offset, remote offset


def copy_pieces(buf: torch.Tensor, peer_ptrs: torch.Tensor, pieces: torch.Tensor, to_peer: bool,
                num_programs: int | None = None, run_1: torch.Tensor | None = None,
                delta_1: torch.Tensor | None = None) -> None:
    """buf: local uint8 pool; peer_ptrs: device [R] int64 bases; pieces: device [R, 3] int64.
    run_1: optional device [1] int32 flag (0: exit at once). delta_1: optional device [1] int64
    added to every local offset (a prefetch that lands away from where the pieces were written).
    Offsets and sizes must be multiples of 16 bytes."""
    R = peer_ptrs.numel()
    if num_programs is None:
        num_programs = torch.cuda.get_device_properties(buf.device).multi_processor_count * 2
    # every program works on every non-empty piece (a GPU usually parks on 1-2 peers)
    _kernel[(num_programs,)](buf, peer_ptrs, pieces,
                             run_1 if run_1 is not None else pieces,
                             delta_1 if delta_1 is not None else pieces,
                             R=R, TO_PEER=to_peer, HAS_RUN=run_1 is not None,
                             HAS_DELTA=delta_1 is not None, BLOCK=1024)


def _make_kernel():
    try:
        import triton
        import triton.language as tl
    except ImportError:
        return None

    @triton.jit
    def kernel(buf_ptr, peer_ptrs, pieces, run_ptr, delta_ptr, R: tl.constexpr, TO_PEER: tl.constexpr,
               HAS_RUN: tl.constexpr, HAS_DELTA: tl.constexpr, BLOCK: tl.constexpr):
        k = tl.arange(0, BLOCK)
        run = 1
        if HAS_RUN:
            run = tl.load(run_ptr)
        delta = 0
        if HAS_DELTA:
            delta = tl.load(delta_ptr)
        for h in tl.static_range(R):
            nbytes = tl.load(pieces + h * 3)
            if (nbytes > 0) & (run != 0):
                local_off = tl.load(pieces + h * 3 + 1) + delta
                remote_off = tl.load(pieces + h * 3 + 2)
                local = (buf_ptr + local_off).to(tl.pointer_type(tl.int64))
                remote = (tl.load(peer_ptrs + h) + remote_off).to(tl.pointer_type(tl.int64), bitcast=True)
                words = nbytes // 8
                for w0 in tl.range(tl.program_id(0) * BLOCK, words, tl.num_programs(0) * BLOCK):
                    m = w0 + k < words
                    if TO_PEER:
                        tl.store(remote + w0 + k, tl.load(local + w0 + k, mask=m), mask=m)
                    else:
                        tl.store(local + w0 + k, tl.load(remote + w0 + k, mask=m), mask=m)

    return kernel


_kernel = _make_kernel()
