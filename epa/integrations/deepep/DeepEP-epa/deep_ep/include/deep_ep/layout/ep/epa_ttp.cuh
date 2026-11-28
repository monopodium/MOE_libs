#pragma once

// EPArena two-table pool (epa/ttp.cuh) in DeepEP. The pool is DeepEP's NVLink buffer: the EP buffer
// is the pool's bottom BYTES object, so DeepEP's own dispatch / combine layout does not move.
// recv_x, h, a, y (alias of recv_x) and y_b are pool objects. The dispatch notify block runs the
// per-call placement (begin_epoch, place recv_x, lend, borrow); the copy epilogue writes received
// rows through recv_x's tile map; combine reads y through y_b's map, else y's.
//
// The context is passed where the segment header goes (int* epa_seg): its first int is kMagic,
// which a segment header (first int = rows, > 0) never has.
#include <epa/ttp.cuh>

namespace deep_ep::layout {

struct EPATTP {
    static constexpr int kMagic = -0x54545031;
    int magic;
    int recv_x, y, y_b, ep;     // object ids
    int local_tiles;            // tiles of recv_x placed on this GPU each call (the rest are borrowed)
    int donate_pages;           // pages h and a can lease from the EP buffer (v2), 0 in v1
    int margin;                 // pages kept back from lending
    ::epa::ttp::Pool pool;
    int* out;                   // [0] local tiles, [1] tiles this call, [2] tiles not mapped, [3] rows this call, [4] pages lent
    // state-call programs the notify warp runs (epa::ttp::rt::run_program, vals = out): pre before
    // begin_epoch (the previous call's releases), post after the borrow (h, a for this call)
    const int* pre_prog;
    const int* post_prog;
    const int* tiles;           // MAP / UNMAP tile lists of the programs

#if defined(__CUDACC__)
    __device__ __forceinline__ static const EPATTP* from(const int* p) {
        return (p != nullptr and __ldg(p) == kMagic) ? reinterpret_cast<const EPATTP*>(p) : nullptr;
    }
    // Row `slot` of y for combine: a borrowed row's y is in y_b's tile (local, or the lender's page);
    // every other row's y is in y's tile (= recv_x's pages, alias)
    __device__ __forceinline__ void* y_row(const int& slot, const int64_t& row_bytes) const {
        const ::epa::ttp::PoolView pv(pool);
        const auto yb = pv.object(y_b), yo = pv.object(y);
        const int t = slot / yo.tile_rows;
        int c = yb.code(t);
        if (c == -1) c = yo.code(t);
        char* p = yo.tile_at(c);
        return p != nullptr ? p + static_cast<int64_t>(slot - t * yo.tile_rows) * row_bytes : nullptr;
    }
#endif
};

}  // namespace deep_ep::layout
