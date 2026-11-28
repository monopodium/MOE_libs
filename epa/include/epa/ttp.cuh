// epa::ttp: the EPArena two-table pool (design doc "EPArena two-table pool: design").
//
// One pool per GPU: N pages of `page_bytes` (2 MiB by default) in one contiguous allocation, plus
// a control region with two tables:
//   object table  one 64-byte descriptor per object + each object's tile map (int32 per tile)
//   frame table   one 64-bit entry per page + free pages (bitmap), the donor list (runs of pages)
//                 and one reverse map per object (int32 per grid tile)
//
// Tile grid: object o's grid tile c covers bytes [c * tile_bytes, (c + 1) * tile_bytes) of the
// pool, so a tile may cross a page boundary. o may use grid tile c only if it holds every page
// the tile touches. Tile-map codes:  c >= 0  grid tile c on this GPU
//                                    -1      not mapped
//                                    <= -2   -(2 + (g << 24 | c)): grid tile c on GPU g
//                                            (g = 63: host memory, an evicted tile)
//
// Object states (run time, one per object): ACTIVE, PARKED, IDLE. Frame states: FREE, OWNED,
// DONATED, LEASED, LENT, PINNED, MOVING.
//
// Run-time calls (namespace rt) are device functions called by ONE FULL WARP, stream-ordered with
// the kernels that read the maps; every one has a host wrapper (csrc/ttp_ext.cu) that launches a
// one-warp kernel. Kernels only read tile maps (PoolView / ObjView).
//
// Region layout. Pages first, so the pool base is the allocation base (DeepEP's EP buffer is the
// object at the bottom pages); the control region is a separate allocation:
//   pages:  [N x page_bytes]
//   ctl:    [Header 4 KiB][Desc x kMaxObjects][tile maps][frames u64 x N][bitmap u32][donor runs
//           int2 x N][reverse maps][host frames u64][host bitmap][copy list]
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#include <cuda/atomic>
#define TTP_HD __host__ __device__ __forceinline__
#define TTP_D __device__ __forceinline__
#else
#define TTP_HD inline
#endif

namespace epa::ttp {

constexpr int kMaxObjects = 64;        // object ids 0..63
constexpr int kNone = 255;             // "no object" in a frame
constexpr int kHostGpu = 63;           // remote code GPU 63 = host memory
constexpr int kMaxGpus = 62;
constexpr int kMaxClaims = 16;
constexpr int kHeaderBytes = 4096;

enum Kind : uint8_t { kRows = 0, kBytes = 1 };
enum ObjState : uint8_t { kIdle = 0, kActive = 1, kParked = 2 };
enum FrameState : uint32_t { kFree = 0, kOwned = 1, kDonated = 2, kLeased = 3, kLent = 4, kPinned = 5, kMoving = 6 };

// take_from sources, packed one per byte (low byte first), 0xFF ends the list
constexpr uint32_t kSrcEnd = 0xFF, kSrcFree = 0xFD, kSrcDonors = 0xFC, kSrcPeer = 0x80;   // kSrcPeer | obj2
TTP_HD uint32_t sources(uint32_t a, uint32_t b = kSrcEnd, uint32_t c = kSrcEnd, uint32_t d = kSrcEnd) {
    return a | (b << 8) | (c << 16) | (d << 24);
}
TTP_HD uint32_t src_peer(int obj2) { return kSrcPeer | static_cast<uint32_t>(obj2); }

// Error flags (header.errors)
constexpr uint32_t kErrAcquireBusy = 1, kErrHandover = 2, kErrHostFull = 4, kErrBadArg = 8, kErrNotLocal = 16;

struct Header {
    int64_t num_pages, page_bytes, ctl_bytes;
    int32_t num_objects, rank, world, sealed;
    int64_t obj_off, map_off, frame_off, bitmap_off, donor_off, rev_off;
    int64_t host_frame_off, host_bitmap_off, copy_off;
    int64_t map_ints, rev_ints, copy_cap;
    int32_t free_count, donor_count, host_free, host_pages;
    uint32_t epoch, errors;
    int64_t not_mapped;
    int32_t lend_first, lend_count, claim_next, lend_epoch;   // claim_next and lend_epoch: touched by peers
    int32_t num_claims, copy_count;
    int64_t drop_off;                                         // scratch: pages a warp gives back (num_pages ints)
    int32_t drop_count, pad_;
    int32_t claims[kMaxClaims][3];                            // (GPU, first page, pages) borrowed this epoch
    uint64_t host_base;                                       // pinned host memory for evicted tiles (device pointer)
    uint64_t peer_pages[64];                                  // pool base of every GPU, as mapped here
    uint64_t peer_ctl[64];                                    // control region of every GPU, as mapped here
};
static_assert(sizeof(Header) <= kHeaderBytes, "header fits 4 KiB");

struct Desc {
    uint8_t id, kind, pinned, state;
    uint8_t keep_place, valid;
    int16_t alias;                 // object whose tile map this one reads; -1 = its own map
    uint32_t row_bytes, tile_rows;
    uint64_t tile_bytes;           // row_bytes * tile_rows (BYTES: whole pages)
    uint32_t max_tiles, map_offset;   // tile map: ints from the maps base
    uint32_t num_tiles, pages_out;
    uint32_t epoch, rev_offset;       // reverse map: ints from the reverse-maps base
    uint32_t grid_size, first_page;   // grid tiles in the pool; BYTES: first page
    uint32_t bytes_pages, holes;      // BYTES: pages; ROWS: empty grid tiles inside pages it holds
};
static_assert(sizeof(Desc) == 64, "descriptor is 64 bytes");

struct CopyItem { uint64_t src, dst, bytes; int32_t tile, code; };   // code: the tile-map code after the move

// Frame entry: state:3 owner:8 holder:8 gpu:8 tiles:8 epoch:29
TTP_HD uint64_t frame_pack(uint32_t st, uint32_t owner, uint32_t holder, uint32_t gpu, uint32_t tiles, uint32_t epoch) {
    return static_cast<uint64_t>(st & 7) | (static_cast<uint64_t>(owner & 255) << 3) | (static_cast<uint64_t>(holder & 255) << 11) |
           (static_cast<uint64_t>(gpu & 255) << 19) | (static_cast<uint64_t>(tiles & 255) << 27) | (static_cast<uint64_t>(epoch & 0x1FFFFFFF) << 35);
}
TTP_HD uint32_t f_state(uint64_t f) { return f & 7; }
TTP_HD uint32_t f_owner(uint64_t f) { return (f >> 3) & 255; }
TTP_HD uint32_t f_holder(uint64_t f) { return (f >> 11) & 255; }
TTP_HD uint32_t f_gpu(uint64_t f) { return (f >> 19) & 255; }
TTP_HD uint32_t f_tiles(uint64_t f) { return (f >> 27) & 255; }
TTP_HD uint32_t f_epoch(uint64_t f) { return static_cast<uint32_t>(f >> 35); }

TTP_HD int code_remote(int g, int c) { return -(2 + ((g << 24) | c)); }
TTP_HD int code_gpu(int code) { return (-code - 2) >> 24; }
TTP_HD int code_tile(int code) { return (-code - 2) & 0xFFFFFF; }

// Grid math (all int64)
TTP_HD int64_t cdiv64(int64_t a, int64_t b) { return (a + b - 1) / b; }
TTP_HD int64_t grid_lo(int64_t first_page, int64_t pb, int64_t tb) { return cdiv64(first_page * pb, tb); }   // first grid tile at/after a page
TTP_HD int64_t grid_hi(int64_t end_page, int64_t pb, int64_t tb) { return end_page * pb / tb; }              // grid tiles ending at/before a page end
TTP_HD int64_t page_of(int64_t c, int64_t pb, int64_t tb) { return c * tb / pb; }
TTP_HD int64_t page_end(int64_t c, int64_t pb, int64_t tb) { return cdiv64((c + 1) * tb, pb); }            // one past the last page tile c touches

// The pool as kernels and run-time calls see it: two pointers (both identical in layout on every GPU)
struct Pool {
    char* pages = nullptr;
    char* ctl = nullptr;
    TTP_HD Header* hd() const { return reinterpret_cast<Header*>(ctl); }
    TTP_HD Desc* desc(int id) const { return reinterpret_cast<Desc*>(ctl + kHeaderBytes) + id; }
    TTP_HD int* maps() const { return reinterpret_cast<int*>(ctl + hd()->map_off); }
    TTP_HD uint64_t* frames() const { return reinterpret_cast<uint64_t*>(ctl + hd()->frame_off); }
    TTP_HD uint32_t* bitmap() const { return reinterpret_cast<uint32_t*>(ctl + hd()->bitmap_off); }
    TTP_HD int2* donors() const { return reinterpret_cast<int2*>(ctl + hd()->donor_off); }
    TTP_HD int* revs() const { return reinterpret_cast<int*>(ctl + hd()->rev_off); }
    TTP_HD uint64_t* host_frames() const { return reinterpret_cast<uint64_t*>(ctl + hd()->host_frame_off); }
    TTP_HD uint32_t* host_bitmap() const { return reinterpret_cast<uint32_t*>(ctl + hd()->host_bitmap_off); }
    TTP_HD CopyItem* copies() const { return reinterpret_cast<CopyItem*>(ctl + hd()->copy_off); }
    TTP_HD int* drops() const { return reinterpret_cast<int*>(ctl + hd()->drop_off); }
    // the descriptor whose tile map / reverse map object `id` uses (follows alias)
    TTP_HD Desc* map_desc(int id) const { Desc* d = desc(id); return d->alias >= 0 ? desc(d->alias) : d; }
    TTP_HD int* map_of(int id) const { return maps() + map_desc(id)->map_offset; }
    TTP_HD int* rev_of(int id) const { return revs() + map_desc(id)->rev_offset; }
};

// ---------------------------------------------------------------------------------------------
// Kernel side: one lookup per tile
// ---------------------------------------------------------------------------------------------
#if defined(__CUDACC__)
struct ObjView {
    const int* map = nullptr;
    const uint64_t* peer_pages = nullptr;
    char* pages = nullptr;
    char* host = nullptr;
    int64_t row_bytes = 0, tile_bytes = 0;
    int tile_rows = 1, rank = 0;

    TTP_D int code(int t) const { return __ldg(map + t); }
    // address of grid tile `code` (local, peer or host), or nullptr if not mapped
    TTP_D char* tile_at(int c) const {
        if (c >= 0) return pages + static_cast<int64_t>(c) * tile_bytes;
        if (c == -1) return nullptr;
        const int g = code_gpu(c);
        char* base = g == kHostGpu ? host : reinterpret_cast<char*>(__ldg(peer_pages + g));
        return base + static_cast<int64_t>(code_tile(c)) * tile_bytes;
    }
    TTP_D char* tile(int t) const { return tile_at(code(t)); }
    TTP_D char* row(int64_t i) const {
        const int t = static_cast<int>(i / tile_rows);
        char* p = tile(t);
        return p == nullptr ? nullptr : p + (i - static_cast<int64_t>(t) * tile_rows) * row_bytes;
    }
};

struct PoolView {
    Pool p;
    const uint64_t* peer_pages;
    char* host;
    int rank;
    TTP_D explicit PoolView(Pool pool) : p(pool) {
        const Header* h = pool.hd();
        peer_pages = h->peer_pages, host = reinterpret_cast<char*>(h->host_base), rank = h->rank;
    }
    TTP_D ObjView object(int id) const {
        const Desc* d = p.desc(id);
        ObjView o;
        o.map = p.map_of(id), o.peer_pages = peer_pages, o.pages = p.pages, o.host = host;
        o.row_bytes = d->row_bytes, o.tile_bytes = d->tile_bytes, o.tile_rows = d->tile_rows, o.rank = rank;
        return o;
    }
};
#endif

// ---------------------------------------------------------------------------------------------
// Run-time calls: device functions for ONE FULL WARP (lane = threadIdx.x % 32)
// ---------------------------------------------------------------------------------------------
#if defined(__CUDACC__)
namespace rt {

using sys_i32 = cuda::atomic_ref<int, cuda::thread_scope_system>;
constexpr unsigned kFull = 0xFFFFFFFFu;

TTP_D int lane() { return threadIdx.x & 31; }
template <typename T> TTP_D T bcast(T v) { return __shfl_sync(kFull, v, 0); }
TTP_D int warp_excl_sum(int v, int& total) {   // exclusive prefix sum over the warp
    int x = v;
    for (int d = 1; d < 32; d <<= 1) { const int y = __shfl_up_sync(kFull, x, d); if (lane() >= d) x += y; }
    total = __shfl_sync(kFull, x, 31);
    return x - v;
}

// A page space: GPU pages, or the host tier (same bitmap / frame rules)
struct Space {
    uint64_t* frames;
    uint32_t* bm;
    int32_t* free_count;
    int64_t n, pb;
};
TTP_D Space gpu_space(Pool p) { Header* h = p.hd(); return Space{p.frames(), p.bitmap(), &h->free_count, h->num_pages, h->page_bytes}; }
TTP_D Space host_space(Pool p) { Header* h = p.hd(); return Space{p.host_frames(), p.host_bitmap(), &h->host_free, h->host_pages, h->page_bytes}; }

TTP_D uint32_t mask_bits(int lo, int hi) { return hi - lo == 32 ? kFull : (((1u << (hi - lo)) - 1u) << lo); }   // bits [lo, hi)
// warp: pages [a, b) leave the free bitmap
TTP_D void bits_clear_w(const Space& s, int64_t a, int64_t b) {
    if (b > a) {
        for (int64_t w = (a >> 5) + lane(); w <= ((b - 1) >> 5); w += 32) {
            const int lo = static_cast<int>(max(a, w * 32) - w * 32), hi = static_cast<int>(min(b, w * 32 + 32) - w * 32);
            atomicAnd(s.bm + w, ~mask_bits(lo, hi));
        }
        if (lane() == 0) atomicSub(s.free_count, static_cast<int32_t>(b - a));
    }
    __syncwarp();
}
TTP_D void bit_set(const Space& s, int64_t i) { atomicOr(s.bm + (i >> 5), 1u << (i & 31)); atomicAdd(s.free_count, 1); }

// Highest free run [a, b) with b <= pos (one thread)
TTP_D bool run_down(const Space& s, int64_t pos, int64_t& a, int64_t& b) {
    int64_t p = pos - 1;
    while (p >= 0) {
        const uint32_t w = s.bm[p >> 5] & mask_bits(0, static_cast<int>(p & 31) + 1);
        if (w == 0) { p = (p & ~int64_t(31)) - 1; continue; }
        b = (p & ~int64_t(31)) + (31 - __clz(w)) + 1;
        break;
    }
    if (p < 0) return false;
    int64_t q = b - 1;
    while (q > 0) {
        const int64_t r = q - 1;
        const uint32_t w = ~s.bm[r >> 5] & mask_bits(0, static_cast<int>(r & 31) + 1);
        if (w == 0) { q = r & ~int64_t(31); continue; }
        q = (r & ~int64_t(31)) + (31 - __clz(w)) + 1;
        break;
    }
    a = q;
    return true;
}
// Lowest free run [a, b) with a >= pos (one thread)
TTP_D bool run_up(const Space& s, int64_t pos, int64_t& a, int64_t& b) {
    int64_t p = pos;
    a = s.n;
    while (p < s.n) {
        const uint32_t w = s.bm[p >> 5] & (kFull << (p & 31));
        if (w == 0) { p = (p & ~int64_t(31)) + 32; continue; }
        a = (p & ~int64_t(31)) + __ffs(w) - 1;
        break;
    }
    if (a >= s.n) return false;
    int64_t q = a + 1;
    while (q < s.n) {
        const uint32_t w = ~s.bm[q >> 5] & (kFull << (q & 31));
        if (w == 0) { q = (q & ~int64_t(31)) + 32; continue; }
        q = (q & ~int64_t(31)) + __ffs(w) - 1;
        break;
    }
    b = q < s.n ? q : s.n;
    return true;
}

// warp versions: 32 bitmap words (1,024 pages) per step
TTP_D bool run_down_w(const Space& s, int64_t pos, int64_t& a, int64_t& b) {
    if (pos <= 0) return false;
    const int64_t w_hi = (pos - 1) >> 5;
    b = -1;
    for (int64_t w0 = w_hi; w0 >= 0 and b < 0; w0 -= 32) {   // highest free page below pos
        const int64_t w = w0 - lane();
        uint32_t x = 0;
        if (w >= 0) x = s.bm[w] & (w == w_hi ? mask_bits(0, static_cast<int>((pos - 1) & 31) + 1) : kFull);
        const uint32_t m = __ballot_sync(kFull, x != 0);
        if (m) {
            const int l = __ffs(m) - 1;
            const uint32_t xl = __shfl_sync(kFull, x, l);
            b = (w0 - l) * 32 + (31 - __clz(xl)) + 1;
        }
    }
    if (b < 0) return false;
    const int64_t r = b - 1, wr = r >> 5;   // extend down: the highest used page below b
    a = 0;
    for (int64_t w0 = wr; w0 >= 0; w0 -= 32) {
        const int64_t w = w0 - lane();
        uint32_t x = 0;
        if (w >= 0) x = ~s.bm[w] & (w == wr ? mask_bits(0, static_cast<int>(r & 31) + 1) : kFull);
        const uint32_t m = __ballot_sync(kFull, x != 0);
        if (m) {
            const int l = __ffs(m) - 1;
            const uint32_t xl = __shfl_sync(kFull, x, l);
            a = (w0 - l) * 32 + (31 - __clz(xl)) + 1;
            break;
        }
    }
    return true;
}
TTP_D bool run_up_w(const Space& s, int64_t pos, int64_t& a, int64_t& b) {
    const int64_t nw = (s.n + 31) >> 5, w_lo = pos >> 5;
    a = -1;
    for (int64_t w0 = w_lo; w0 < nw and a < 0; w0 += 32) {   // lowest free page at or above pos
        const int64_t w = w0 + lane();
        uint32_t x = 0;
        if (w < nw) x = s.bm[w] & (w == w_lo ? (kFull << (pos & 31)) : kFull);
        const uint32_t m = __ballot_sync(kFull, x != 0);
        if (m) {
            const int l = __ffs(m) - 1;
            const uint32_t xl = __shfl_sync(kFull, x, l);
            a = (w0 + l) * 32 + __ffs(xl) - 1;
        }
    }
    if (a < 0 or a >= s.n) return false;
    const int64_t q = a + 1, wq = q >> 5;    // extend up: the lowest used page above a
    b = s.n;
    for (int64_t w0 = wq; w0 < nw; w0 += 32) {
        const int64_t w = w0 + lane();
        uint32_t x = 0;
        if (w < nw) x = ~s.bm[w] & (w == wq ? (kFull << (q & 31)) : kFull);
        const uint32_t m = __ballot_sync(kFull, x != 0);
        if (m) {
            const int l = __ffs(m) - 1;
            const uint32_t xl = __shfl_sync(kFull, x, l);
            b = min(s.n, (w0 + l) * 32 + __ffs(xl) - 1);
            break;
        }
    }
    return true;
}

TTP_D void flag(Pool p, uint32_t e) { atomicOr(&p.hd()->errors, e); }

// Donor list: a stack of runs [x, y) of pages. A pushed run that continues the top run is merged (one thread).
TTP_D void push_donor_run(Pool p, int64_t a, int64_t b) {
    Header* h = p.hd();
    int2* d = p.donors();
    if (b <= a) return;
    if (h->donor_count > 0) {
        int2& top = d[h->donor_count - 1];
        if (top.y == a) { top.y = static_cast<int>(b); return; }
        if (top.x == b) { top.x = static_cast<int>(a); return; }
    }
    if (h->donor_count < h->num_pages) d[h->donor_count++] = make_int2(static_cast<int>(a), static_cast<int>(b));
}

// warp: dst[i] = v0 + i * step for i in [0, n), 16-byte stores in the aligned middle
TTP_D void fill_seq_w(int* dst, int64_t n, int v0, int step) {
    if (n <= 0) return;
    const int64_t head = min(n, static_cast<int64_t>(((16 - (reinterpret_cast<uintptr_t>(dst) & 15)) & 15) / 4));
    if (lane() < head) dst[lane()] = v0 + lane() * step;
    int4* d4 = reinterpret_cast<int4*>(dst + head);
    const int64_t n4 = (n - head) / 4;
    for (int64_t q = lane(); q < n4; q += 32) {
        const int b = v0 + static_cast<int>(head + 4 * q) * step;
        d4[q] = make_int4(b, b + step, b + 2 * step, b + 3 * step);
    }
    for (int64_t i = head + 4 * n4 + lane(); i < n; i += 32) dst[i] = v0 + static_cast<int>(i) * step;
}

// warp: hold grid tiles [c0, c0 + k) of object o (size tb) on pages nobody held before (a free run or a
// donor run): each page gets its tile count once; codes go into the map, tiles into the reverse map
TTP_D void hold_fresh_w(Pool p, const Space& s, int o, int owner, uint32_t st, int64_t c0, int64_t k, int64_t tb, int gpu,
                        int* map, int* rev, const int* tiles, int64_t t0, int64_t done) {
    const uint32_t epoch = p.hd()->epoch;
    const int64_t p0 = page_of(c0, s.pb, tb), p1 = page_end(c0 + k - 1, s.pb, tb);
    if (tb == s.pb) {   // one tile per page: no division
        const uint64_t f = frame_pack(st, owner, o, gpu, 1, epoch);
        for (int64_t pg = p0 + lane(); pg < p1; pg += 32) s.frames[pg] = f;
    } else
    for (int64_t pg = p0 + lane(); pg < p1; pg += 32) {
        const int64_t first = max(c0, pg * s.pb / tb), last = min(c0 + k - 1, ((pg + 1) * s.pb - 1) / tb);
        s.frames[pg] = frame_pack(st, owner, o, gpu, static_cast<uint32_t>(last - first + 1), epoch);
    }
    if (tiles == nullptr) {   // dense: two sequences
        fill_seq_w(map + t0 + done, k, static_cast<int>(c0), 1);
        fill_seq_w(rev + c0, k, static_cast<int>(t0 + done), 1);
    } else
    for (int64_t j = lane(); j < k; j += 32) {
        const int64_t t = tiles[done + j];
        map[t] = static_cast<int>(c0 + j), rev[c0 + j] = static_cast<int>(t);
    }
    __syncwarp();
}

// warp: place up to `want` tiles of o in a run [a, b), highest grid tiles (from_top) or lowest. Returns k;
// [ua, ub) = the pages it now holds (all inside [a, b)).
TTP_D int64_t fill_from_run_w(Pool p, const Space& s, int o, int owner, uint32_t st, int64_t a, int64_t b, bool from_top, int64_t want,
                              int* map, int* rev, const int* tiles, int64_t t0, int64_t done, int64_t& ua, int64_t& ub) {
    const int64_t tb = static_cast<int64_t>(p.map_desc(o)->tile_bytes), pb = s.pb;
    const int64_t clo = grid_lo(a, pb, tb), chi = grid_hi(b, pb, tb);
    if (chi <= clo or want <= 0) return 0;
    const int64_t k = min(want, chi - clo), c0 = from_top ? chi - k : clo;
    hold_fresh_w(p, s, o, owner, st, c0, k, tb, p.hd()->rank, map, rev, tiles, t0, done);
    ua = page_of(c0, pb, tb), ub = page_end(c0 + k - 1, pb, tb);
    return k;
}

// One thread: empty slots a run of fresh pages leaves for o (tiles that divide the page)
TTP_D void add_holes(Pool p, int o, int64_t ua, int64_t ub, int64_t k) {
    Desc* d = p.desc(o);
    const int64_t pb = p.hd()->page_bytes, tb = p.map_desc(o)->tile_bytes;
    if (pb % tb == 0) atomicAdd(&d->holes, static_cast<uint32_t>((ub - ua) * (pb / tb) - k));
}

// warp: reuse empty grid tiles inside pages o already holds (tiles that divide the page). A lane per
// page: it finds the page's empty slots; a prefix sum hands out the tiles. Returns tiles placed.
TTP_D int64_t fill_holes_w(Pool p, int o, int64_t want, int* map, int* rev, const int* tiles, int64_t t0, int64_t done0) {
    Desc* d = p.desc(o);
    const Header* h = p.hd();
    const int64_t pb = h->page_bytes, tb = p.map_desc(o)->tile_bytes;
    if (d->holes == 0 or pb % tb != 0 or want <= 0) return 0;
    const int tpp = static_cast<int>(pb / tb);
    uint64_t* fr = p.frames();
    int64_t got = 0;
    for (int64_t base = 0; base < h->num_pages and got < want; base += 32) {
        const int64_t pg = base + lane();
        int e = 0;
        uint64_t f = 0;
        if (pg < h->num_pages) {
            f = fr[pg];
            if (f_holder(f) == static_cast<uint32_t>(o) and (f_state(f) == kOwned or f_state(f) == kLeased) and f_tiles(f) > 0 and
                static_cast<int>(f_tiles(f)) < tpp)
                e = tpp - static_cast<int>(f_tiles(f));
        }
        int total;
        const int excl = warp_excl_sum(e, total);
        if (e > 0 and got + excl < want) {
            int64_t idx = got + excl;
            uint32_t added = 0;
            for (int sl = 0; sl < tpp and idx < want and static_cast<int64_t>(added) < e; ++ sl) {
                const int64_t c = pg * tpp + sl;
                if (rev[c] != -1) continue;
                const int64_t t = tiles != nullptr ? tiles[done0 + idx] : t0 + done0 + idx;
                map[t] = static_cast<int>(c), rev[c] = static_cast<int>(t);
                ++ idx, ++ added;
            }
            fr[pg] = frame_pack(f_state(f), f_owner(f), f_holder(f), f_gpu(f), f_tiles(f) + added, h->epoch);
        }
        got = min(want, got + total);
        __syncwarp();
    }
    if (lane() == 0) atomicSub(&d->holes, static_cast<uint32_t>(got));
    __syncwarp();
    return got;
}

// warp: the usable top of a donor run [a, b): pages still DONATED whose owner is IDLE, of one owner.
TTP_D bool donor_valid_top_w(Pool p, int64_t a, int64_t b, int64_t& va, int64_t& vb, int& owner) {
    const uint64_t* fr = p.frames();
    // every object's state, one load per lane (objects lane and lane + 32), looked up by shuffle
    const uint32_t s_lo = p.desc(lane())->state, s_hi = p.desc(lane() + 32)->state;
    constexpr int kU = 8;   // 8 frame loads in flight per lane
    vb = -1;
    for (int64_t top = b - 1; top >= a and vb < 0; top -= 32 * kU) {   // first valid page from the top
        uint64_t fv[kU];
        #pragma unroll
        for (int u = 0; u < kU; ++ u) { const int64_t q = top - 32 * u - lane(); fv[u] = q >= a ? fr[q] : 0; }
        #pragma unroll
        for (int u = 0; u < kU; ++ u) {
            const int64_t q = top - 32 * u - lane();
            const uint32_t ow = f_owner(fv[u]);
            const uint32_t sl = __shfl_sync(kFull, s_lo, ow & 31), sh = __shfl_sync(kFull, s_hi, ow & 31);
            const bool ok = q >= a and f_state(fv[u]) == kDonated and ow < 64 and (ow < 32 ? sl : sh) == kIdle;
            const uint32_t m = __ballot_sync(kFull, ok);
            if (m and vb < 0) vb = top - 32 * u - (__ffs(m) - 1) + 1;
        }
    }
    if (vb < 0) return false;
    owner = static_cast<int>(f_owner(fr[vb - 1]));
    va = a;
    bool found = false;
    for (int64_t top = vb - 2; top >= a and not found; top -= 32 * kU) {   // extend down while valid and the same owner
        uint64_t fv[kU];
        #pragma unroll
        for (int u = 0; u < kU; ++ u) { const int64_t q = top - 32 * u - lane(); fv[u] = q >= a ? fr[q] : 0; }
        #pragma unroll
        for (int u = 0; u < kU; ++ u) {
            const int64_t q = top - 32 * u - lane();
            const bool bad = q >= a and not (f_state(fv[u]) == kDonated and f_owner(fv[u]) == static_cast<uint32_t>(owner));
            const uint32_t m = __ballot_sync(kFull, bad);
            if (m and not found) { va = top - 32 * u - (__ffs(m) - 1) + 1; found = true; }
        }
    }
    return true;
}

// warp: place `want` tiles of o from the take_from sources. Dense (tiles == nullptr): logical tiles
// [t0, t0 + want), free pages from the top; sparse: tiles[0..want), holes first, free pages from the
// bottom. Returns the number not placed (their codes are -1).
TTP_D int64_t place_from(Pool p, int o, uint32_t take_from, int64_t want, const int* tiles, int64_t t0, bool dense) {
    Header* h = p.hd();
    int* map = p.map_of(o);
    int* rev = p.rev_of(o);
    const Space gs = gpu_space(p);
    int64_t done = dense ? 0 : fill_holes_w(p, o, want, map, rev, tiles, t0, 0);
    for (int si = 0; si < 4 and done < want; ++ si) {
        const uint32_t src = (take_from >> (8 * si)) & 0xFF;
        if (src == kSrcEnd) break;
        if (src == kSrcFree) {
            int64_t pos = dense ? gs.n : 0;
            while (done < want) {
                int64_t a = 0, b = 0;
                const bool ok = dense ? run_down_w(gs, pos, a, b) : run_up_w(gs, pos, a, b);
                if (not ok) break;
                int64_t ua = 0, ub = 0;
                const int64_t k = fill_from_run_w(p, gs, o, o, kOwned, a, b, dense, want - done, map, rev, tiles, t0, done, ua, ub);
                if (k > 0) {
                    bits_clear_w(gs, ua, ub);
                    if (lane() == 0) add_holes(p, o, ua, ub, k);
                    done += k;
                }
                pos = dense ? (k > 0 ? ua : a) : (k > 0 ? ub : b);
            }
        } else if (src == kSrcDonors) {
            while (done < want) {
                const int cnt = bcast(h->donor_count);
                if (cnt == 0) break;
                const int2 run = p.donors()[cnt - 1];
                int64_t va = 0, vb = 0;
                int owner = 0;
                const bool ok = donor_valid_top_w(p, run.x, run.y, va, vb, owner);
                if (lane() == 0) h->donor_count = cnt - 1;   // pop; what is left goes back below
                __syncwarp();
                if (not ok) continue;
                int64_t ua = 0, ub = 0;
                const int64_t k = fill_from_run_w(p, gs, o, owner, kLeased, va, vb, true, want - done, map, rev, tiles, t0, done, ua, ub);
                if (lane() == 0) {
                    push_donor_run(p, run.x, k > 0 ? ua : va);
                    if (k > 0) { atomicAdd(&p.desc(owner)->pages_out, static_cast<uint32_t>(ub - ua)); add_holes(p, o, ua, ub, k); }
                }
                __syncwarp();
                done += k;
            }
        } else if ((src & 0xC0) == kSrcPeer) {   // the remote page that holds the same tile of obj2
            const int* m2 = p.map_of(static_cast<int>(src & 0x3F));
            while (done < want) {
                const int64_t j = done + lane();
                int c = 0;
                bool remote = false;
                if (j < want) { c = m2[tiles != nullptr ? tiles[j] : t0 + j]; remote = c <= -2; }
                const uint32_t m = __ballot_sync(kFull, remote);
                const int run = __ffs(~m) - 1;   // lanes [0, run) are remote (run = -1: all 32)
                const int n = run < 0 ? 32 : run;
                if (lane() < n and j < want) map[tiles != nullptr ? tiles[j] : t0 + j] = c;
                done = min(want, done + n);
                __syncwarp();
                if (n < 32) break;
            }
        } else if (lane() == 0) {
            flag(p, kErrBadArg);
        }
    }
    for (int64_t j = done + lane(); j < want; j += 32) map[tiles != nullptr ? tiles[j] : t0 + j] = -1;
    if (lane() == 0) { h->not_mapped += want - done; p.desc(o)->epoch = h->epoch; }
    __syncwarp();
    return want - done;
}

// warp: give back logical tiles (tiles[0..k) or [t0, t0 + k)) of o. A page is given back when its last
// tile of its holder leaves: OWNED -> FREE, LEASED -> DONATED to its owner (and its donor list).
TTP_D void unmap_w(Pool p, int o, const int* tiles, int64_t t0, int64_t k) {
    Header* h = p.hd();
    Desc* d = p.desc(o);
    int* map = p.map_of(o);
    int* rev = p.rev_of(o);
    const int64_t pb = h->page_bytes, tb = p.map_desc(o)->tile_bytes;
    const bool divides = pb % tb == 0;
    const uint32_t tpp = divides ? static_cast<uint32_t>(pb / tb) : 0;
    uint64_t* fr = p.frames();
    int* drop = p.drops();
    uint32_t unmapped = 0;
    for (int64_t j = lane(); j < k; j += 32) {
        const int64_t t = tiles != nullptr ? tiles[j] : t0 + j;
        const int c = map[t];
        if (c == -1) continue;
        map[t] = -1, ++ unmapped;
        if (c < 0) continue;   // remote or host: the lender takes its pages back at its next epoch
        rev[c] = -1;
        for (int64_t pg = page_of(c, pb, tb); pg < page_end(c, pb, tb); ++ pg) {
            const unsigned long long old = atomicAdd(reinterpret_cast<unsigned long long*>(fr + pg), ~((1ull << 27) - 1ull));   // tiles - 1
            if (f_tiles(old) == 1) drop[atomicAdd(&h->drop_count, 1)] = static_cast<int>(pg);
            else if (divides) atomicAdd(&d->holes, 1u);
        }
    }
    for (int s = 16; s > 0; s >>= 1) unmapped += __shfl_xor_sync(kFull, unmapped, s);
    __syncwarp();
    const int nd = h->drop_count;
    const Space gs = gpu_space(p);
    for (int i = lane(); i < nd; i += 32) {
        const int64_t pg = drop[i];
        const uint64_t f = fr[pg];
        if (divides) atomicSub(&d->holes, tpp - 1);
        if (f_state(f) == kLeased) {
            fr[pg] = frame_pack(kDonated, f_owner(f), f_owner(f), h->rank, 0, h->epoch);
            atomicSub(&p.desc(f_owner(f))->pages_out, 1u);
        } else {
            fr[pg] = frame_pack(kFree, kNone, kNone, h->rank, 0, h->epoch);
            bit_set(gs, pg);
            drop[i] = -1;
        }
    }
    __syncwarp();
    if (lane() == 0) {
        for (int i = 0; i < nd; ++ i) if (drop[i] >= 0) push_donor_run(p, drop[i], drop[i] + 1);
        h->drop_count = 0;
        d->num_tiles -= unmapped;
    }
    __syncwarp();
}

// warp: pages [lo, hi) that can hold object o's pages: a BYTES object's own range; a ROWS object's
// pages are those its mapped local tiles touch (min / max over its tile map), so scans skip the rest
TTP_D void page_bounds(Pool p, int o, int64_t& lo, int64_t& hi) {
    const Desc* d = p.desc(o);
    const Header* h = p.hd();
    if (d->kind == kBytes) { lo = d->first_page, hi = d->first_page + d->bytes_pages; return; }
    const Desc* md = p.map_desc(o);
    const int* map = p.map_of(o);
    const int64_t n = (md->valid & 2) ? md->max_tiles : max(md->num_tiles, d->num_tiles);
    int cmin = 0x7fffffff, cmax = -1;
    for (int64_t t0 = 0; t0 < n; t0 += 256) {   // 8 loads in flight per lane
        int cv[8];
        #pragma unroll
        for (int u = 0; u < 8; ++ u) { const int64_t t = t0 + 32 * u + lane(); cv[u] = t < n ? map[t] : -1; }
        #pragma unroll
        for (int u = 0; u < 8; ++ u) if (cv[u] >= 0) cmin = min(cmin, cv[u]), cmax = max(cmax, cv[u]);
    }
    cmin = __reduce_min_sync(kFull, cmin), cmax = __reduce_max_sync(kFull, cmax);
    if (cmax < 0) { lo = hi = 0; return; }
    const int64_t tb = md->tile_bytes;
    lo = page_of(cmin, h->page_bytes, tb), hi = min(h->num_pages, page_end(cmax, h->page_bytes, tb));
}

// ---- the calls of the interface ----

TTP_D void begin_epoch(Pool p) {
    Header* h = p.hd();
    const int lf = h->lend_first, lc = h->lend_count;
    const uint32_t e = h->epoch + 1;
    for (int64_t pg = lf + lane(); pg < lf + lc; pg += 32) {   // LENT (and unclaimed) pages come home
        p.frames()[pg] = frame_pack(kFree, kNone, kNone, h->rank, 0, e);
        atomicOr(p.bitmap() + (pg >> 5), 1u << (pg & 31));
    }
    __syncwarp();
    if (lane() == 0) {
        h->free_count += lc;
        h->epoch = e, h->lend_count = 0, h->num_claims = 0;
        sys_i32(h->claim_next).store(0, cuda::memory_order_relaxed);
    }
    __syncwarp();
}

// ACTIVE; a keep_place object gets its donated pages back. Fails (flag, false) while pages are out.
TTP_D bool acquire(Pool p, int o) {
    Desc* d = p.desc(o);
    const Header* h = p.hd();
    if (d->pages_out != 0) {
        if (lane() == 0) flag(p, kErrAcquireBusy);
        __syncwarp();
        return false;
    }
    uint64_t* fr = p.frames();
    const int64_t pb = h->page_bytes, tb = p.map_desc(o)->tile_bytes;
    const int* rev = p.rev_of(o);
    int64_t lo, hi;
    page_bounds(p, o, lo, hi);
    for (int64_t pass = lo; pass < hi; pass += 256) {
      uint64_t fv[8];
      #pragma unroll
      for (int u = 0; u < 8; ++ u) { const int64_t q = pass + 32 * u + lane(); fv[u] = q < hi ? fr[q] : 0; }
      #pragma unroll
      for (int u = 0; u < 8; ++ u) {
        const int64_t pg = pass + 32 * u + lane();
        const uint64_t f = fv[u];
        if (pg < hi and f_state(f) == kDonated and f_owner(f) == static_cast<uint32_t>(o)) {
            uint32_t t = 1;   // BYTES: one "tile" per page
            if (d->kind == kRows) {   // a lessee overwrote the count: count o's grid tiles on this page again
                t = 0;
                for (int64_t c = pg * pb / tb; c <= ((pg + 1) * pb - 1) / tb; ++ c) t += rev[c] != -1;
            }
            fr[pg] = frame_pack(d->pinned ? kPinned : kOwned, o, o, h->rank, t, h->epoch);
        }
      }
    }
    __syncwarp();
    if (lane() == 0) d->state = kActive, d->keep_place = 0, d->epoch = h->epoch;
    __syncwarp();
    return true;
}

// IDLE. keep_place = false: pages it owns go to the free pages and its tile map is cleared; true: they go
// on the donor list and the map stays. Pages it holds as a lessee go back to their owner's donor list.
TTP_D void release(Pool p, int o, bool keep_place) {
    Header* h = p.hd();
    Desc* d = p.desc(o);
    uint64_t* fr = p.frames();
    int64_t ra = -1, rb = -1;   // lane 0: the donor run being built
    constexpr int kU = 8;       // 8 loads in flight per lane
    int64_t lo, hi;
    page_bounds(p, o, lo, hi);
    for (int64_t pass = lo & ~int64_t(31); pass < hi; pass += 32 * kU) {
    uint64_t fv[kU];
    #pragma unroll
    for (int u = 0; u < kU; ++ u) { const int64_t q = pass + 32 * u + lane(); fv[u] = q < hi ? fr[q] : 0; }
    #pragma unroll
    for (int u = 0; u < kU; ++ u) {
        const int64_t base = pass + 32 * u;
        const int64_t pg = base + lane();
        int act = 0;   // 1 free, 2 donate
        if (pg < hi) {
            const uint64_t f = fv[u];
            const uint32_t st = f_state(f);
            if (f_holder(f) == static_cast<uint32_t>(o) and (st == kOwned or st == kLeased or st == kMoving)) {
                if (st == kLeased) {
                    fr[pg] = frame_pack(kDonated, f_owner(f), f_owner(f), h->rank, 0, h->epoch);
                    atomicSub(&p.desc(f_owner(f))->pages_out, 1u);
                    act = 2;
                } else if (keep_place) {
                    fr[pg] = frame_pack(kDonated, o, o, h->rank, f_tiles(f), h->epoch);
                    act = 2;
                } else {
                    fr[pg] = frame_pack(kFree, kNone, kNone, h->rank, 0, h->epoch);
                    act = 1;
                }
            }
        }
        const uint32_t fm = __ballot_sync(kFull, act == 1), dm = __ballot_sync(kFull, act == 2);
        if (lane() == 0) {
            if (fm) { atomicOr(p.bitmap() + (base >> 5), fm); h->free_count += __popc(fm); }
            uint32_t m = dm;
            while (m) {   // runs of donated pages in this group, merged with the run being built
                const int lo = __ffs(m) - 1;
                const uint32_t rest = ~(m >> lo);
                const int len = rest == 0 ? 32 - lo : __ffs(rest) - 1;
                const int64_t a = base + lo, b = a + len;
                if (rb == a) rb = b;
                else { if (ra >= 0) push_donor_run(p, ra, rb); ra = a, rb = b; }
                m = (lo + len >= 32) ? 0 : (m & ~mask_bits(0, lo + len));
            }
        }
        __syncwarp();
    }
    }
    if (lane() == 0 and ra >= 0) push_donor_run(p, ra, rb);
    __syncwarp();
    if (not keep_place and d->kind == kRows) {
        int* map = p.map_of(o);
        int* rev = p.rev_of(o);
        const Desc* md = p.map_desc(o);
        if (md->valid & 2) {   // sparse (map_tiles was used): any tile may be mapped
            for (int64_t t = lane(); t < md->max_tiles; t += 32) map[t] = -1;
            for (int64_t c = lane(); c < md->grid_size; c += 32) rev[c] = -1;
        } else {               // dense: only [0, num_tiles) is mapped
            const int64_t nt = max(md->num_tiles, d->num_tiles);
            for (int64_t t = lane(); t < nt; t += 32) { const int c = map[t]; if (c >= 0) rev[c] = -1; map[t] = -1; }
        }
    }
    __syncwarp();
    if (lane() == 0) {
        if (not keep_place and d->kind == kRows) { d->num_tiles = 0; p.map_desc(o)->num_tiles = 0; d->holes = 0; p.map_desc(o)->holes = 0; p.map_desc(o)->valid &= ~2; }
        d->state = kIdle, d->keep_place = keep_place, d->epoch = h->epoch;
    }
    __syncwarp();
}

TTP_D void park(Pool p, int o) {
    if (lane() == 0) p.desc(o)->state = kParked, p.desc(o)->epoch = p.hd()->epoch;
    __syncwarp();
}

// from IDLE, to ACTIVE on the same pages (to aliases from)
TTP_D void handover(Pool p, int from, int to) {
    Header* h = p.hd();
    Desc *df = p.desc(from), *dt = p.desc(to);
    if (dt->alias != from) {
        if (lane() == 0) flag(p, kErrHandover);
        __syncwarp();
        return;
    }
    uint64_t* fr = p.frames();
    int64_t lo, hi;
    page_bounds(p, from, lo, hi);
    for (int64_t pass = lo; pass < hi; pass += 256) {
        uint64_t fv[8];
        #pragma unroll
        for (int u = 0; u < 8; ++ u) { const int64_t q = pass + 32 * u + lane(); fv[u] = q < hi ? fr[q] : (static_cast<uint64_t>(kNone) << 11); }
        #pragma unroll
        for (int u = 0; u < 8; ++ u) {
            const int64_t pg = pass + 32 * u + lane();
            const uint64_t f = fv[u];
            if (f_holder(f) != static_cast<uint32_t>(from)) continue;
            if (f_state(f) == kOwned) fr[pg] = frame_pack(kOwned, to, to, f_gpu(f), f_tiles(f), h->epoch);
            else if (f_state(f) == kLeased) fr[pg] = frame_pack(kLeased, f_owner(f), to, f_gpu(f), f_tiles(f), h->epoch);
        }
    }
    __syncwarp();
    if (lane() == 0) {
        df->state = kIdle, dt->state = kActive;
        dt->num_tiles = df->num_tiles, dt->holes = df->holes;
        df->epoch = dt->epoch = h->epoch;
    }
    __syncwarp();
}

// Dense: maps logical tiles [0, n) and unmaps the rest. Returns tiles not mapped.
TTP_D int64_t place(Pool p, int o, int64_t n, uint32_t take_from) {
    Desc* d = p.desc(o);
    const int64_t had = d->num_tiles;
    if (had > n) unmap_w(p, o, nullptr, n, had - n);
    const int64_t have = min(had, n);
    const int64_t missing = place_from(p, o, take_from, n - have, nullptr, have, true);
    if (lane() == 0) d->num_tiles = static_cast<uint32_t>(n), d->state = kActive;
    __syncwarp();
    return missing;
}

// Sparse: maps tiles[0..k) (any order). Returns tiles not mapped.
TTP_D int64_t map_tiles(Pool p, int o, const int* tiles, int64_t k, uint32_t take_from) {
    const int64_t missing = place_from(p, o, take_from, k, tiles, 0, false);
    if (lane() == 0) { Desc* d = p.desc(o); d->num_tiles += static_cast<uint32_t>(k - missing), d->state = kActive; p.map_desc(o)->valid |= 2; }
    __syncwarp();
    return missing;
}

TTP_D void unmap_tiles(Pool p, int o, const int* tiles, int64_t k) { unmap_w(p, o, tiles, 0, k); }

// Publish up to max_pages free pages (the highest free run) for the peers this epoch.
TTP_D int64_t lend(Pool p, int64_t max_pages) {
    Header* h = p.hd();
    const Space gs = gpu_space(p);
    int64_t a = 0, b = 0;
    const bool ok = max_pages > 0 and run_down_w(gs, gs.n, a, b);
    const int64_t n = ok ? min(max_pages, b - a) : 0;
    if (n > 0) bits_clear_w(gs, b - n, b);
    if (lane() == 0) {
        h->lend_first = static_cast<int>(b - n), h->lend_count = static_cast<int>(n);
        sys_i32(h->claim_next).store(0, cuda::memory_order_relaxed);
        __threadfence_system();
        sys_i32(h->lend_epoch).store(static_cast<int>(h->epoch), cuda::memory_order_release);
    }
    __syncwarp();
    return n;
}

// Claim peers' lent pages for logical tiles [first, first + n) of o, one CAS per lender. Waits until each
// lender has published this epoch (lenders never wait, so there is no cycle). Returns tiles not mapped.
TTP_D int64_t borrow(Pool p, int o, int64_t first, int64_t n) {
    Header* h = p.hd();
    int* map = p.map_of(o);
    const int64_t pb = h->page_bytes, tb = p.map_desc(o)->tile_bytes;
    int64_t got = 0;
    int nc = 0;
    for (int k = 1; k < h->world and got < n and nc < kMaxClaims; ++ k) {
        const int g = (h->rank + k) % h->world;
        Header* ph = reinterpret_cast<Header*>(h->peer_ctl[g]);
        int64_t c0 = 0, k2 = 0, end = 0;
        if (lane() == 0) {
            sys_i32 pe(ph->lend_epoch), pc(ph->claim_next);
            while (pe.load(cuda::memory_order_acquire) < static_cast<int>(h->epoch)) __nanosleep(64);
            const int lf = *reinterpret_cast<volatile int*>(&ph->lend_first), lc = *reinterpret_cast<volatile int*>(&ph->lend_count);
            int c = pc.load(cuda::memory_order_relaxed);
            while (true) {
                k2 = 0;
                if (c >= lc) break;
                const int64_t lo = grid_lo(lf + c, pb, tb), hi = grid_hi(lf + lc, pb, tb);
                k2 = min(n - got, hi - lo);
                if (k2 <= 0) { k2 = 0; break; }
                c0 = lo, end = page_end(lo + k2 - 1, pb, tb);
                if (pc.compare_exchange_weak(c, static_cast<int>(end - lf), cuda::memory_order_relaxed)) break;
            }
        }
        k2 = bcast(k2), c0 = bcast(c0), end = bcast(end);
        if (k2 == 0) continue;
        uint64_t* pfr = reinterpret_cast<uint64_t*>(reinterpret_cast<char*>(ph) + h->frame_off);
        const int64_t p0 = page_of(c0, pb, tb);
        for (int64_t pg = p0 + lane(); pg < end; pg += 32) pfr[pg] = frame_pack(kLent, kNone, o, h->rank, 1, h->epoch);
        for (int64_t j = lane(); j < k2; j += 32) map[first + got + j] = code_remote(g, static_cast<int>(c0 + j));
        if (lane() == 0) h->claims[nc][0] = g, h->claims[nc][1] = static_cast<int>(p0), h->claims[nc][2] = static_cast<int>(end - p0);
        ++ nc, got += k2;
        __syncwarp();
    }
    for (int64_t j = got + lane(); j < n; j += 32) map[first + j] = -1;
    if (lane() == 0) { h->num_claims = nc; h->not_mapped += n - got; }
    __threadfence_system();
    __syncwarp();
    return n - got;
}

// wait_state with an epoch: the peer's object reached `state` in this epoch or later (a state left
// over from an earlier call does not count; peers' epochs advance together, one per call)
TTP_D void wait_state_epoch(Pool p, int g, int o, int state) {
    if (lane() == 0) {
        const Pool pp{reinterpret_cast<char*>(p.hd()->peer_pages[g]), reinterpret_cast<char*>(p.hd()->peer_ctl[g])};
        const Desc* d = pp.desc(o);
        const uint32_t e = p.hd()->epoch;
        while (not (*reinterpret_cast<const volatile uint8_t*>(&d->state) == state and *reinterpret_cast<const volatile uint32_t*>(&d->epoch) >= e))
            __nanosleep(64);
        __threadfence_system();
    }
    __syncwarp();
}

TTP_D void wait_state(Pool p, int g, int o, int state) {
    if (lane() == 0) {
        const Pool pp{reinterpret_cast<char*>(p.hd()->peer_pages[g]), reinterpret_cast<char*>(p.hd()->peer_ctl[g])};
        volatile uint8_t* s = &pp.desc(o)->state;
        while (*s != state) __nanosleep(64);
        __threadfence_system();
    }
    __syncwarp();
}

// ---- evict / prefetch: plan (here) -> copy (multi-block kernel) -> commit (here) ----
// Not on DeepEP's path; planned by one thread, tile by tile.

// one thread: hold one grid tile c of o in space s on pages that may already hold o's tiles
TTP_D void hold_one(const Space& s, int o, int64_t c, int64_t tb, uint32_t epoch, int gpu) {
    for (int64_t pg = page_of(c, s.pb, tb); pg < page_end(c, s.pb, tb); ++ pg) {
        const uint64_t f = s.frames[pg];
        const uint32_t before = (f_holder(f) == static_cast<uint32_t>(o) and f_state(f) == kOwned) ? f_tiles(f) : 0;
        s.frames[pg] = frame_pack(kOwned, o, o, gpu, before + 1, epoch);
    }
}
TTP_D void set_moving(Pool p, int64_t c, int64_t tb, bool moving) {
    const Header* h = p.hd();
    for (int64_t pg = page_of(c, h->page_bytes, tb); pg < page_end(c, h->page_bytes, tb); ++ pg) {
        const uint64_t f = p.frames()[pg];
        const uint32_t st = moving ? kMoving : (f_owner(f) == f_holder(f) ? kOwned : kLeased);
        if (moving or f_state(f) == kMoving) p.frames()[pg] = frame_pack(st, f_owner(f), f_holder(f), f_gpu(f), f_tiles(f), h->epoch);
    }
}

// One evict call places its tiles in consecutive host grid tiles of the lowest host runs (a host page is
// shared only by tiles of one evict call; it is free again when they have all been prefetched).
TTP_D void evict_plan(Pool p, int o, const int* tiles, int64_t k) {
    Header* h = p.hd();
    if (lane() == 0) {
        const Space hs = host_space(p);
        const int64_t tb = p.map_desc(o)->tile_bytes;
        const int* map = p.map_of(o);
        h->copy_count = 0;
        int64_t pos = 0, a = 0, b = 0, next = 0, end = 0;   // host grid tiles [next, end) of the current run
        for (int64_t j = 0; j < k and h->copy_count < h->copy_cap; ++ j) {
            const int c = map[tiles[j]];
            if (c < 0) { flag(p, kErrNotLocal); continue; }
            while (next >= end) {
                if (not run_up(hs, pos, a, b)) break;
                next = grid_lo(a, hs.pb, tb), end = grid_hi(b, hs.pb, tb), pos = b;
                if (next < end) {   // the pages these tiles will touch leave the bitmap as they are used
                    for (int64_t pg = a; pg < b; ++ pg) { hs.bm[pg >> 5] &= ~(1u << (pg & 31)); *hs.free_count -= 1; }
                    for (int64_t pg = a; pg < b; ++ pg) hs.frames[pg] = frame_pack(kOwned, o, o, kHostGpu, 0, h->epoch);
                }
            }
            if (next >= end) { flag(p, kErrHostFull); break; }
            const int64_t hc = next++;
            hold_one(hs, o, hc, tb, h->epoch, kHostGpu);
            set_moving(p, c, tb, true);
            p.copies()[h->copy_count++] = CopyItem{reinterpret_cast<uint64_t>(p.pages + c * tb), h->host_base + static_cast<uint64_t>(hc * tb),
                                                   static_cast<uint64_t>(tb), tiles[j], code_remote(kHostGpu, static_cast<int>(hc))};
        }
        // pages of the last run no tile used go back to the host bitmap
        for (int64_t pg = a; pg < b and end > 0; ++ pg)
            if (f_tiles(hs.frames[pg]) == 0 and f_state(hs.frames[pg]) == kOwned and f_holder(hs.frames[pg]) == static_cast<uint32_t>(o)) {
                hs.frames[pg] = frame_pack(kFree, kNone, kNone, kHostGpu, 0, h->epoch);
                hs.bm[pg >> 5] |= 1u << (pg & 31);
                *hs.free_count += 1;
            }
    }
    __syncwarp();
}
// commit an evict: the GPU pages the tile leaves are given back; the map points at host memory
TTP_D void evict_commit(Pool p, int o) {
    Header* h = p.hd();
    const int n = h->copy_count;
    const int64_t tb = p.map_desc(o)->tile_bytes;
    if (lane() == 0) for (int i = 0; i < n; ++ i) set_moving(p, p.map_of(o)[p.copies()[i].tile], tb, false);
    __syncwarp();
    for (int i = 0; i < n; ++ i) {
        const CopyItem it = p.copies()[i];
        unmap_w(p, o, &it.tile, 0, 1);
        if (lane() == 0) { p.map_of(o)[it.tile] = it.code; p.desc(o)->num_tiles += 1; }   // still mapped, now in host memory
        __syncwarp();
    }
}
TTP_D void prefetch_plan(Pool p, int o, const int* tiles, int64_t k, uint32_t take_from) {
    Header* h = p.hd();
    int* map = p.map_of(o);
    int* tl = p.drops();   // scratch: the tiles to bring back (placed together, so they pack on the grid)
    const int64_t tb = p.map_desc(o)->tile_bytes;
    int m = 0;
    if (lane() == 0) {
        for (int64_t j = 0; j < k and m < h->copy_cap and m < h->num_pages; ++ j) {
            const int hcode = map[tiles[j]];
            if (hcode > -2 or code_gpu(hcode) != kHostGpu) { flag(p, kErrBadArg); continue; }
            tl[m] = tiles[j], p.copies()[m].code = hcode, map[tiles[j]] = -1, ++ m;
        }
    }
    m = bcast(m);
    __syncwarp();
    const int64_t miss = place_from(p, o, take_from, m, tl, 0, false);
    if (lane() == 0) {
        h->not_mapped -= miss;   // a tile that stays in host memory is not "not mapped"
        const Space hs = host_space(p);
        int w = 0;
        for (int i = 0; i < m; ++ i) {
            const int t = tl[i], hcode = p.copies()[i].code, c = map[t];
            if (c < 0) { map[t] = hcode; continue; }   // no room: stays in host memory
            set_moving(p, c, tb, true);
            const int64_t hc = code_tile(hcode);
            p.copies()[w++] = CopyItem{h->host_base + static_cast<uint64_t>(hc * tb), reinterpret_cast<uint64_t>(p.pages + c * tb),
                                       static_cast<uint64_t>(tb), t, c};
            // the host tile is free once the copy (the next kernel in this stream) has read it
            for (int64_t pg = page_of(hc, hs.pb, tb); pg < page_end(hc, hs.pb, tb); ++ pg) {
                const uint64_t f = hs.frames[pg];
                if (f_tiles(f) > 1) hs.frames[pg] = frame_pack(kOwned, f_owner(f), f_holder(f), kHostGpu, f_tiles(f) - 1, h->epoch);
                else { hs.frames[pg] = frame_pack(kFree, kNone, kNone, kHostGpu, 0, h->epoch); hs.bm[pg >> 5] |= 1u << (pg & 31); *hs.free_count += 1; }
            }
        }
        h->copy_count = w;
    }
    __syncwarp();
}
TTP_D void prefetch_commit(Pool p, int o) {
    Header* h = p.hd();
    if (lane() == 0) {
        const int64_t tb = p.map_desc(o)->tile_bytes;
        for (int i = 0; i < h->copy_count; ++ i) set_moving(p, p.copies()[i].code, tb, false);
    }
    __syncwarp();
}

// One-run objects (the caller found the run, e.g. a planner that sizes an object to the top free run):
// place_run holds grid tiles [c0, c0 + k) of o as its logical tiles [0, k) on free pages; release_run
// gives them back. Same tables as place / release (frames, bitmap, maps, descriptor), no search and no
// scan. The pages [page_of(c0), page_end(c0 + k - 1)) must be free and hold no other object's tiles.
TTP_D void place_run(Pool p, int o, int64_t c0, int64_t k) {
    Header* h = p.hd();
    const Space gs = gpu_space(p);
    const int64_t tb = static_cast<int64_t>(p.map_desc(o)->tile_bytes);
    if (k > 0) {
        hold_fresh_w(p, gs, o, o, kOwned, c0, k, tb, h->rank, p.map_of(o), p.rev_of(o), nullptr, 0, 0);
        bits_clear_w(gs, page_of(c0, gs.pb, tb), page_end(c0 + k - 1, gs.pb, tb));
    }
    if (lane() == 0) {
        Desc* d = p.desc(o);
        d->num_tiles = static_cast<uint32_t>(k), d->state = kActive, d->epoch = h->epoch, d->holes = 0;
        p.map_desc(o)->valid &= ~2;
    }
    __syncwarp();
}
TTP_D void release_run(Pool p, int o, int64_t c0, int64_t k) {
    Header* h = p.hd();
    const Space gs = gpu_space(p);
    const int64_t tb = static_cast<int64_t>(p.map_desc(o)->tile_bytes);
    int* map = p.map_of(o);
    int* rev = p.rev_of(o);
    if (k > 0) {
        const int64_t a = page_of(c0, gs.pb, tb), b = page_end(c0 + k - 1, gs.pb, tb);
        const uint64_t f = frame_pack(kFree, kNone, kNone, h->rank, 0, h->epoch);
        for (int64_t pg = a + lane(); pg < b; pg += 32) gs.frames[pg] = f;
        for (int64_t w = (a >> 5) + lane(); w <= ((b - 1) >> 5); w += 32) {
            const int lo = static_cast<int>(max(a, w * 32) - w * 32), hi = static_cast<int>(min(b, w * 32 + 32) - w * 32);
            atomicOr(gs.bm + w, mask_bits(lo, hi));
        }
        fill_seq_w(map, k, -1, 0);
        fill_seq_w(rev + c0, k, -1, 0);
        if (lane() == 0) atomicAdd(gs.free_count, static_cast<int32_t>(b - a));
    }
    if (lane() == 0) {
        Desc* d = p.desc(o);
        d->num_tiles = 0, d->state = kIdle, d->keep_place = 0, d->epoch = h->epoch, d->holes = 0;
    }
    __syncwarp();
}

// A program: run-time calls in order, run by one warp (k_run in csrc/ttp_ext.cu, or a warp inside another
// kernel, e.g. DeepEP's dispatch notify). Each op is [code, args...], ended by kOpEnd; a count argument
// v >= 0 is the value, v < 0 reads vals[-v - 1] (a device int array). MAP / UNMAP take their tiles from
// `tiles` + offset (a count argument).
enum Op : int { kOpEnd = 0, kOpBegin = 1, kOpAcquire = 2, kOpRelease = 3, kOpPark = 4, kOpHandover = 5, kOpPlace = 6,
                kOpMap = 7, kOpUnmap = 8, kOpLend = 9, kOpBorrow = 10, kOpWait = 11, kOpWaitAll = 12, kOpDiff = 13, kOpAcquireIf = 14 };
TTP_D int64_t prog_ref(const int* vals, int v) { return v >= 0 ? v : static_cast<int64_t>(*reinterpret_cast<volatile const int*>(vals + (-v - 1))); }
// on_op(code): called by the whole warp after each op (timing hooks); returns false on a bad op
template <typename F>
TTP_D bool run_program(Pool p, const int* prog, int* vals, const int* tiles, F&& on_op) {
    for (int i = 0;;) {
        const int op = prog[i];
        if (op == kOpEnd) return true;
        const int* a = prog + i + 1;
        switch (op) {
            case kOpBegin: begin_epoch(p); i += 1; break;
            case kOpAcquire: acquire(p, a[0]); i += 2; break;
            case kOpAcquireIf: if (prog_ref(vals, a[1]) > 0) acquire(p, a[0]); i += 3; break;   // acquire when a count is > 0
            case kOpRelease: release(p, a[0], a[1] != 0); i += 3; break;
            case kOpPark: park(p, a[0]); i += 2; break;
            case kOpHandover: handover(p, a[0], a[1]); i += 3; break;
            case kOpPlace: place(p, a[0], prog_ref(vals, a[1]), static_cast<uint32_t>(a[2])); i += 4; break;
            case kOpMap: map_tiles(p, a[0], tiles + prog_ref(vals, a[1]), prog_ref(vals, a[2]), static_cast<uint32_t>(a[3])); i += 5; break;
            case kOpUnmap: unmap_tiles(p, a[0], tiles + prog_ref(vals, a[1]), prog_ref(vals, a[2])); i += 4; break;
            case kOpLend: lend(p, prog_ref(vals, a[0])); i += 2; break;
            case kOpBorrow: borrow(p, a[0], prog_ref(vals, a[1]), prog_ref(vals, a[2])); i += 4; break;
            case kOpWait: wait_state(p, a[0], a[1], a[2]); i += 4; break;
            case kOpWaitAll:
                for (int g = 0; g < p.hd()->world; ++ g) if (g != p.hd()->rank) wait_state_epoch(p, g, a[0], a[1]);
                i += 3; break;
            case kOpDiff: {   // vals[a0] = max(0, ref(a1) - ref(a2))
                const int64_t d = prog_ref(vals, a[1]) - prog_ref(vals, a[2]);
                __syncwarp();
                if (lane() == 0) vals[a[0]] = static_cast<int>(d > 0 ? d : 0);
                __threadfence();
                __syncwarp();
                i += 4; break;
            }
            default: if (lane() == 0) flag(p, kErrBadArg); __syncwarp(); return false;
        }
        on_op(op);
    }
}
TTP_D bool run_program(Pool p, const int* prog, int* vals, const int* tiles) {
    return run_program(p, prog, vals, tiles, [](int) {});
}

}  // namespace rt
#endif

}  // namespace epa::ttp
