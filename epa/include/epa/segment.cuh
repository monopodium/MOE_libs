// EPArena segment: one GPU's receive rows (recv_x, and y leased in its rows), kept in pages.
//
// Rows are numbered in the usual expanded layout: each local expert's rows start at a multiple
// of P, so logical tile t = rows [t * P, (t + 1) * P) belongs to one expert. A page is P rows.
// One table, `tile_page`, says where each tile is:
//
//   tile t < N (the first C = N * P rows)   one of this GPU's N pages (any page: pages belong
//                                           to experts and stay with them across calls)
//   tile t >= N (rows past C)               a page lent by another GPU this call
//
// Every consumer (the dispatch copy, both GEMMs, the overflow pull, combine) reads a row with
// `row()`: one table lookup, no search. The pages need not be contiguous or in order.
//
// The dispatch that fills the segment (DeepEP: the notify block, expanded layout, no CPU sync)
// does three things per call, all on the GPU:
//   1. pages per expert: expert e keeps `held[e]` pages in `etable[e]`; it gives back the ones
//      it does not need this call and takes more from the free list when it needs more
//   2. lend: this GPU's free pages are mapped to its unused tiles [N - free, N) and published
//      (epoch, claim_next) for the other GPUs
//   3. borrow: tiles past N claim lent tiles from the other GPUs (one CAS per lender) and copy
//      their page ids into this GPU's table
// A lent page is free again at the lender's next call: every borrower has finished the call
// it borrowed for before any GPU enters the next dispatch.
//
// Region (at the tail of the EP buffer, the same offset on every GPU):
//   [header, kHeaderBytes][N pages of P rows][tables]
// Header, ints:
//   [0] C = N * P   [1] epoch (+1 per call)   [2] first lent row   [3] claim_next (row)
//   [4] tiles borrowed this call   [5] rows this call   [6] rows not placed this call
//   [7] rows borrowed (total)   [8] P   [9] N   [10] T (tile table entries)   [11] L
//   [12, 13] byte offset of the tables from the header (int64)   [14] free pages   [15] lenders this call
//   [16 + 3j] lender j of this call: GPU, first lent row, tiles   (j < kMaxClaims, notify only)
//   bytes [512, 512 + 8R): this GPU's address of rank r's pages; [512 + 8R]: a local buffer
//   the caller may point tiles at (owner R), e.g. where the borrowed rows' y is leased
// Tables, ints:
//   tile_page [T]       page code of each logical tile: >= 0 a page of this GPU, -1 not placed,
//                       else -(2 + owner << 20 | page) (owner: a GPU, or R for the local buffer)
//   held      [L]       pages each expert keeps
//   etable    [L][N]    the pages of each expert, in its tile order
//   free_list [N]       free pages (the first [14] entries)
#pragma once

#include <cstdint>
#if not defined(__CUDACC_RTC__)
#include <vector>
#endif

#if defined(__CUDACC__)
#define EPA_SEG_HD __host__ __device__ __forceinline__
#else
#define EPA_SEG_HD inline
#endif

namespace epa {

struct Segment {
    int* hd;
    static constexpr int kHeaderBytes = 4096, kMaxClaims = 16, kOwnerShift = 20;

    EPA_SEG_HD int cap() const { return hd[0]; }
    EPA_SEG_HD int page_rows() const { return hd[8]; }
    EPA_SEG_HD int num_pages() const { return hd[9]; }
    EPA_SEG_HD int num_tiles() const { return hd[10]; }
    EPA_SEG_HD int num_keys() const { return hd[11]; }
    EPA_SEG_HD unsigned long long* bases() const { return reinterpret_cast<unsigned long long*>(reinterpret_cast<char*>(hd) + 512); }
    // This GPU's pages (they follow the header)
    EPA_SEG_HD void* local_rows() const { return reinterpret_cast<char*>(hd) + kHeaderBytes; }

    EPA_SEG_HD int64_t tables_offset() const { return *reinterpret_cast<const int64_t*>(hd + 12); }
    EPA_SEG_HD int* tile_page() const { return reinterpret_cast<int*>(reinterpret_cast<char*>(hd) + tables_offset()); }
    EPA_SEG_HD int* held() const { return tile_page() + num_tiles(); }
    EPA_SEG_HD int* etable() const { return held() + num_keys(); }
    EPA_SEG_HD int* free_list() const { return etable() + static_cast<int64_t>(num_keys()) * num_pages(); }

    EPA_SEG_HD static int code(const int& owner, const int& page) { return -(2 + ((owner << kOwnerShift) | page)); }

    // Host sizing: pages, tables and the whole region (2 MB aligned)
    static int64_t tables_bytes(const int64_t& pages, const int64_t& tiles, const int64_t& keys) {
        return 4 * (tiles + keys + keys * pages + pages);
    }
    static int64_t region_bytes(const int64_t& pages, const int64_t& page_bytes, const int64_t& tiles, const int64_t& keys) {
        const int64_t b = kHeaderBytes + pages * page_bytes + tables_bytes(pages, tiles, keys);
        return (b + (2 << 20) - 1) / (2 << 20) * (2 << 20);
    }
#if not defined(__CUDACC_RTC__)
    // Host image of the header (bases filled by the caller) and of the tables: nothing held,
    // every page free, every tile unplaced
    static std::vector<int> header_image(const int& pages, const int& P, const int& tiles, const int& keys, const int64_t& page_bytes) {
        std::vector<int> h(kHeaderBytes / 4, 0);
        h[0] = pages * P, h[8] = P, h[9] = pages, h[10] = tiles, h[11] = keys, h[14] = pages;
        *reinterpret_cast<int64_t*>(h.data() + 12) = kHeaderBytes + static_cast<int64_t>(pages) * page_bytes;
        return h;
    }
    static std::vector<int> tables_image(const int& pages, const int& tiles, const int& keys) {
        std::vector<int> t(tables_bytes(pages, tiles, keys) / 4, 0);
        for (int i = 0; i < tiles; ++ i) t[i] = -1;
        int* fl = t.data() + tiles + keys + static_cast<int64_t>(keys) * pages;
        for (int i = 0; i < pages; ++ i) fl[i] = i;
        return t;
    }
#endif

#if defined(__CUDACC__)
    // Address of logical row `idx` (this GPU's pages start at `local`), or nullptr if not placed
    __device__ __forceinline__ void* row(const int& idx, void* local, const int64_t& row_bytes) const {
        const int P = hd[8], t = idx / P;
        if (t >= hd[10]) return nullptr;
        const int c = tile_page()[t];
        const int64_t r = idx - static_cast<int64_t>(t) * P;
        if (c >= 0) return static_cast<char*>(local) + (static_cast<int64_t>(c) * P + r) * row_bytes;
        if (c == -1) return nullptr;
        const int g = -c - 2;
        return reinterpret_cast<char*>(bases()[g >> kOwnerShift]) + (static_cast<int64_t>(g & ((1 << kOwnerShift) - 1)) * P + r) * row_bytes;
    }
#endif
};

#if defined(__CUDACC__)
// Segment::row with the header read once: a kernel that looks up many rows makes one view at its
// start, and each lookup is then a single read of the (L1-cached) page table. The table must not
// change while the kernel runs (it is written by an earlier kernel: dispatch, or a redirect).
struct SegmentView {
    const int* tile_page = nullptr;
    const unsigned long long* bases = nullptr;
    int page_rows = 1, num_tiles = 0;

    SegmentView() = default;
    __device__ __forceinline__ explicit SegmentView(int* hd) {
        if (hd == nullptr) return;
        const Segment seg{hd};
        tile_page = seg.tile_page(), bases = seg.bases();
        page_rows = hd[8], num_tiles = hd[10];
    }
    __device__ __forceinline__ bool enabled() const { return tile_page != nullptr; }
    __device__ __forceinline__ void* row(const int& idx, void* local, const int64_t& row_bytes) const {
        const int t = idx / page_rows;
        if (t >= num_tiles) return nullptr;
        const int c = __ldg(tile_page + t);
        const int64_t r = idx - static_cast<int64_t>(t) * page_rows;
        if (c >= 0) return static_cast<char*>(local) + (static_cast<int64_t>(c) * page_rows + r) * row_bytes;
        if (c == -1) return nullptr;
        const int g = -c - 2;
        return reinterpret_cast<char*>(__ldg(bases + (g >> Segment::kOwnerShift))) +
               (static_cast<int64_t>(g & ((1 << Segment::kOwnerShift) - 1)) * page_rows + r) * row_bytes;
    }
};
#endif

// A GEMM operand whose rows are a segment's own pages: logical row m (m < C, so its tile is on
// this GPU) is physical row tile_page[m / P] * P + m % P of the pages tensor. A GEMM with a page
// map loads A (kA) and / or stores D (kD) through it; a block of at most P rows that starts at a
// multiple of its size never crosses a page, so one lookup per block is enough.
// epa::ttp (two-table pool): a tile-map code c >= 0 is grid tile c, i.e. rows [c * P, c * P + P) of the
// whole pool viewed as rows of the object's row size, so the same map() applies; D may use its own map
// (tile_page_d: GEMM 1 reads recv_x's map and writes h's).
struct PageMap {
    const int* tile_page;
    int page_rows;
    int flags;
    const int* tile_page_d = nullptr;   // D's table when it differs from A's (nullptr: tile_page)
    const void* peer_cd = nullptr;      // kTTP: one CUtensorMap per GPU over that GPU's pool (global memory)
    static constexpr int kA = 1, kD = 2;
    static constexpr int kCacheM = 4;   // read an entry when the M block changes (no look-ahead scheduler)
    static constexpr int kTTP = 8;      // D entries are epa::ttp tile-map codes: c >= 0 grid tile c here,
                                        // <= -2 tile (x & 0xFFFFFF) on GPU (x >> 24), x = -c - 2 (via peer_cd)

    EPA_SEG_HD static PageMap disabled() { return PageMap{nullptr, 0, 0, nullptr, nullptr}; }
    EPA_SEG_HD bool on(int which) const { return (flags & which) != 0; }
    EPA_SEG_HD const int* d_table() const { return tile_page_d != nullptr ? tile_page_d : tile_page; }
#if defined(__CUDACC__)
    __device__ __forceinline__ uint32_t map(const uint32_t& m) const {
        const uint32_t P = static_cast<uint32_t>(page_rows), t = m / P;
        return static_cast<uint32_t>(__ldg(tile_page + t)) * P + (m - t * P);
    }
#endif
};

}  // namespace epa
