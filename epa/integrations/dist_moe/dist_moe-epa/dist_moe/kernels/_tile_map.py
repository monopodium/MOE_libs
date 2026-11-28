"""Tile maps for activation tensors (EPArena two-table pool, epa/ttp.cuh).

An activation operand given as an int64[2] offset tensor ``[byte offset, map address]`` is
addressed through its tile map: row ``r`` lives at

    base + offset + (map[r // TILE_ROWS] * TILE_ROWS + r % TILE_ROWS) * row_bytes

where ``map`` is an int32 array of TILE_ROWS-row tiles (an epa::ttp tile map: entry c is grid tile c of
the object, ``c * tile_bytes`` from the base). An int64[1] offset tensor is the plain layout
(``base + offset + r * row_bytes``). Expert groups are padded to whole tiles, and the kernels look
the map up once per group (TMA descriptors, row writers): a group's tiles are placed as one run.
"""
from __future__ import annotations

import os

import cutlass
import cutlass.cute as cute

# rows per tile (a power of two): expert groups are padded to it. The kernels look a map up once per
# group, so it only sets the padding (DeepGEMM, which addresses every 128-row M block, needs 128).
TILE_ROWS = int(os.environ.get('DISTMOE_EPA_TILE', '16'))


# activation buffers (data_ptr) whose offsets may leave the buffer: the EPArena pool with the host
# fallback, whose frames and checkpoints may be in pinned host memory. Their kernels get size -1.
UNBOUNDED_BUFFERS: set[int] = set()


def range_bytes(buffer) -> int:
    """The size the kernels check activation offsets against (-1: not checked)."""
    return -1 if buffer.data_ptr() in UNBOUNDED_BUFFERS else buffer.nbytes


def offsets_tile_mapped(offsets) -> bool:
    """Trace time: an int64[2] offset tensor carries a tile map."""
    return offsets is not None and cute.size(offsets.shape) == 2


def map_addr_of(offsets_ptr: cute.Pointer, mapped: bool):
    """The map address of an offset tensor (``None`` without a map: identity rows)."""
    if not mapped:
        return None
    return cutlass.Int64(cute.make_tensor(offsets_ptr, cute.make_layout(2))[1])


def tm_row(map_addr, row):
    """Physical row of logical row ``row`` (``row`` itself without a map)."""
    if map_addr is None:
        return row
    row = cutlass.Int32(row)
    tile = row // cutlass.Int32(TILE_ROWS)
    code = cute.arch.load(
        cute.make_ptr(
            cutlass.Int32,
            map_addr + cutlass.Int64(tile) * cutlass.Int64(4),
            cute.AddressSpace.gmem,
        ),
        cutlass.Int32,
    )
    return code * cutlass.Int32(TILE_ROWS) + (row - tile * cutlass.Int32(TILE_ROWS))
