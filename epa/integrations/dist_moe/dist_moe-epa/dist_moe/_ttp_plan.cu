// DistMOE's activation planner on the EPArena two-table pool (epa/ttp.cuh).
//
// The pool is all the memory DistMOE allocates. Fixed BYTES objects (communication buffers, routing
// tables) sit in the bottom pages; two kinds of ROWS objects, one 2 MiB page per tile, come and go:
//   ck[slot * L + layer]  the checkpoint a layer keeps from its forward to its backward
//                         (x in recompute mode; x_gathered, h1, h3 in save mode), placed from the
//                         lowest free run, so kept state grows up from the fixed objects
//   frame                 one call's scratch (forward: x_gathered, h1, h2 or h2 only; backward: the
//                         six tensors of the liveness layout), placed from the top free run
// DistMOE's kernels address a tensor as base + row * stride with one TMA descriptor, so every
// object is placed as one run of pages (the planner sizes the frame to the top run) and a tensor's
// offset is its object's first page times the page size, plus its offset inside the object.
//
// With aligned groups (shape.lean bit 1) the frame is six ROWS objects of `tile`-row tiles instead, one per
// tensor (x_gathered, h1, h2, grad_h2, grad_h3_gathered, grad_h1, object ids frame .. frame + 5), and
// the kernels address them through their tile maps (kernels/_tile_map.py). Each tensor is placed as
// one run of tiles (a CuTe GEMM reads an expert group through one TMA descriptor, so a group's tiles
// must be contiguous), but the tensors of a call may sit in different free runs. Liveness sharing as in
// the Triton layout: h2 lives in the first half of grad_h1's run (dead before grad_h1 is written), and
// the lean layout's x_gathered is grad_h3_gathered's tiles.
//
// One planner call is one launch of one warp, as the Triton planner it replaces. It releases what
// the previous call left (that call's frame; a save-mode checkpoint whose backward ended), decides
// save or recompute with the upstream rule (on page counts, from every GPU's counts, so every GPU
// decides the same), places the objects and writes the offsets the kernels read. Releasing a
// checkpoint before the copy that reads it is safe: a call changes tables only, and the kernels run
// in stream order after it.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#include <epa/ttp.cuh>

using namespace epa::ttp;

namespace {

constexpr int64_t kAlign = 128;
constexpr uint32_t kErrNotContiguous = 32;   // an object did not get one run of pages

__device__ __forceinline__ int64_t align(int64_t b) { return (b + kAlign - 1) / kAlign * kAlign; }
__device__ __forceinline__ int64_t cdiv(int64_t a, int64_t b) { return (a + b - 1) / b; }
__device__ __forceinline__ int64_t imax(int64_t a, int64_t b) { return a > b ? a : b; }
__device__ __forceinline__ int64_t imin(int64_t a, int64_t b) { return a < b ? a : b; }
// rows a frame holds: all received rows if they fit, else a multiple of the 128-row tile (rounds start
// on a tile, so padded groups never straddle one)
__device__ __forceinline__ int64_t tile_rows(int64_t recv, int64_t fit, bool align) {
    return fit >= recv ? recv : imax(0, align ? fit / 128 * 128 : fit);
}

struct Shape {
    int64_t T, K, HD, FD;   // tokens per GPU, top-k, hidden and intermediate row bytes
    int EP, N, L, Lmax;     // GPUs, activation slots, layers in this slot (the rule), ck objects per slot
    int64_t slot_pages;     // kept state a slot may reach (pool pages minus the window reserve)
    int frame, ck0, lean;   // object ids; bit 0: lean layout allowed, bit 1: rows in 128-row tiles (padded groups),
                            // bit 2: checkpoints in host memory first (host fallback, pool below the reserve)
    int64_t max_tiles;      // aligned frames: tiles a tensor object may map
    int64_t tile;           // aligned frames: rows per tile (the routing's group multiple)
    // host fallback (aligned frames; host_tiles = 0: off). Pinned host memory mapped into the GPU's
    // address space at pool base + host_off: [checkpoint stack, host_ck pages][frame area]. A call whose
    // frame gets fewer than min_tiles tiles (and fewer than its rows need) on the GPU puts its frame in
    // the frame area (host_tiles tiles); a checkpoint without a GPU run of pages goes on the stack.
    int64_t min_tiles, host_tiles, host_off, host_ck;
};

// The planner's state (int64): [0] checkpoint to release at the next call (-1: none), [1] fewest free
// pages seen, [2, 3] the frame's run (first page, pages), [4 + 2i, 5 + 2i] checkpoint i's run
constexpr int kStFrame = 2, kStCk = 4;
// aligned frames: the six tensor objects' runs follow the checkpoints, [kStCk + 2 N Lmax + 2j, + 1]
constexpr int kFx = 0, kFh1 = 1, kFh2 = 2, kFg2 = 3, kFg3 = 4, kFg1 = 5, kNumF = 6;
// scratch frames (forwards no backward consumes, non-aligned): [kScr] 1 while the held frame is one,
// laid out for [kScr + 1] rows, so the next scratch call reuses it as it is (no release, no placement)
__device__ __forceinline__ int st_scr(const Shape& s) { return kStCk + 2 * s.N * s.Lmax + 2 * kNumF; }
// host fallback: [kHost] top of the checkpoint stack (pages), [+1] frames placed in host memory,
// [+2] checkpoints placed in host memory (counts since the pool was made)
__device__ __forceinline__ int st_host(const Shape& s) { return st_scr(s) + 2; }

// warp: the highest / lowest free run [a, b) of pages; a = b = 0 if none
__device__ void top_run(Pool p, int64_t& a, int64_t& b) {
    const rt::Space gs = rt::gpu_space(p);
    if (not rt::run_down_w(gs, gs.n, a, b)) a = b = 0;
}
__device__ void low_run(Pool p, int64_t& a, int64_t& b) {
    const rt::Space gs = rt::gpu_space(p);
    if (not rt::run_up_w(gs, 0, a, b)) a = b = 0;
}

// warp: object o (state slot i) takes `pages` pages starting at c0, or gives its run back
__device__ void hold(Pool p, int64_t* st, int i, int o, int64_t c0, int64_t pages) {
    rt::place_run(p, o, c0, pages);
    if (rt::lane() == 0) st[i] = c0, st[i + 1] = pages;
    __syncwarp();
}
__device__ void drop(Pool p, int64_t* st, int i, int o) {
    const int64_t c0 = st[i], n = st[i + 1];
    if (n > 0) rt::release_run(p, o, c0, n);
    if (rt::lane() == 0) st[i + 1] = 0;
    __syncwarp();
}

// warp: checkpoint ci gives its run back: GPU pages to the pool; a host run leaves the stack, whose top
// becomes the end of the highest host run still held
__device__ void drop_ck(Pool p, const Shape& s, int64_t* st, int ci) {
    const int i = kStCk + 2 * ci;
    const int64_t c0 = st[i], n = st[i + 1];
    if (c0 >= 0) { drop(p, st, i, s.ck0 + ci); return; }
    if (rt::lane() == 0 and n > 0) {
        st[i + 1] = 0;
        int64_t top = 0;
        for (int j = 0; j < s.N * s.Lmax; ++ j)
            if (st[kStCk + 2 * j] < 0 and st[kStCk + 2 * j + 1] > 0) top = imax(top, -st[kStCk + 2 * j] - 1 + st[kStCk + 2 * j + 1]);
        st[st_host(s)] = top;
    }
    __syncwarp();
}

// warp: checkpoint ci takes `pages` pages: the bottom of the lowest free GPU run, else (host fallback)
// the top of the host stack. Returns its byte offset from the pool base.
__device__ int64_t hold_ck(Pool p, const Shape& s, int64_t* st, int ci, int64_t pages) {
    int64_t a, b;
    low_run(p, a, b);
    const int64_t PB = p.hd()->page_bytes;
    // lean bit 2: checkpoints go to host memory first (a pool below the frame reserve keeps its pages for frames)
    if (s.host_tiles == 0 or (not (s.lean & 4) and b - a >= pages)) {
        if (b - a < pages and rt::lane() == 0) rt::flag(p, kErrNotContiguous);
        hold(p, st, kStCk + 2 * ci, s.ck0 + ci, a, imin(pages, b - a));
        return a * PB;
    }
    const int64_t top = st[st_host(s)];
    __syncwarp();
    if (rt::lane() == 0) {
        if (top + pages > s.host_ck) rt::flag(p, kErrNotContiguous);
        st[kStCk + 2 * ci] = -1 - top, st[kStCk + 2 * ci + 1] = pages;
        st[st_host(s)] = top + pages, st[st_host(s) + 2] += 1;
    }
    __syncwarp();
    return s.host_off + top * PB;
}

// warp: what the previous call left: its frame, and a save-mode checkpoint whose backward ended
__device__ __forceinline__ int st_f(const Shape& s, int j) { return kStCk + 2 * s.N * s.Lmax + 2 * j; }
__device__ void release_pending(Pool p, const Shape& s, int64_t* st) {
    if (s.lean & 2) for (int j = 0; j < kNumF; ++ j) drop(p, st, st_f(s, j), s.frame + j);
    else drop(p, st, kStFrame, s.frame);
    const int64_t i = st[0];
    if (i >= 0) drop_ck(p, s, st, static_cast<int>(i));
    if (rt::lane() == 0) st[0] = -1;
    __syncwarp();
}

// warp: the frame takes the top `pages` pages of the top run [a, b)
__device__ void place_frame(Pool p, const Shape& s, int64_t* st, int64_t a, int64_t b, int64_t pages) {
    pages = imax(0, imin(pages, b - a));
    hold(p, st, kStFrame, s.frame, b - pages, pages);
}


// ---- aligned frames: tensors as runs of 128-row tiles ---------------------------------------------
constexpr int kMaxRuns = 16;
struct Runs { int n; int64_t a[kMaxRuns], b[kMaxRuns]; };   // free runs [a, b) of pages, highest first

__device__ void free_runs(Pool p, Runs& r) {   // warp; every lane gets the list
    const rt::Space gs = rt::gpu_space(p);
    int64_t pos = gs.n;
    r.n = 0;
    while (r.n < kMaxRuns) {
        int64_t a, b;
        if (not rt::run_down_w(gs, pos, a, b)) break;
        r.a[r.n] = a, r.b[r.n] = b, ++ r.n;
        pos = a;
    }
}

// one thread: place tensors (tile bytes tb[i], `tiles` tiles each, in the given order) first-fit from
// the top of the runs; c0[i] = first grid tile. False if one does not fit.
__device__ bool fit_runs(const Runs& r, int64_t PB, int m, const int64_t* tb, int64_t tiles, int64_t* c0) {
    int64_t top[kMaxRuns];
    for (int j = 0; j < r.n; ++ j) top[j] = r.b[j];
    for (int i = 0; i < m; ++ i) {
        bool ok = false;
        for (int j = 0; j < r.n and not ok; ++ j) {
            const int64_t lo = grid_lo(r.a[j], PB, tb[i]), hi = grid_hi(top[j], PB, tb[i]);
            if (hi - lo >= tiles) { c0[i] = hi - tiles, top[j] = page_of(c0[i], PB, tb[i]), ok = true; }
        }
        if (not ok) return false;
    }
    return true;
}

// warp: the most tiles (<= want) for which the tensors fit, and c0 for that count (every lane). Each
// pass tests 32 counts at once (one per lane), narrowing [lo, hi) 32-fold.
__device__ int64_t max_fit(const Runs& r, int64_t PB, int m, const int64_t* tb, int64_t want, int64_t* c0) {
    int64_t tmp[5];
    if (__all_sync(rt::kFull, fit_runs(r, PB, m, tb, want, tmp))) { for (int i = 0; i < m; ++ i) c0[i] = tmp[i]; return want; }
    int64_t lo = 0, hi = want;   // fits(lo), not fits(hi)
    while (hi - lo > 1) {
        const int64_t step = (hi - lo + 31) / 32, n = lo + step * (rt::lane() + 1);
        const bool ok = n < hi and fit_runs(r, PB, m, tb, n, tmp);
        const uint32_t ballot = __ballot_sync(rt::kFull, ok);   // fits is monotone: lanes [0, k) fit
        const int k = __popc(ballot);
        const int64_t nlo = lo + step * k, nhi = imin(hi, lo + step * (k + 1));
        lo = nlo, hi = nhi;
    }
    fit_runs(r, PB, m, tb, lo, c0);
    return lo;
}

__device__ __forceinline__ int64_t map_addr(Pool p, int o) { return reinterpret_cast<int64_t>(p.map_of(o)); }

// warp: place the tensors j_i (object frame + j_i) at c0[i], `tiles` tiles each. Debug (rev_groups
// != nullptr, one round): the expert groups' tiles in reverse order inside each run, so every kernel
// must find its groups through the map.
__device__ void place_frames(Pool p, const Shape& s, int64_t* st, int m, const int* js, const int64_t* c0,
                             int64_t tiles, const int64_t* rev_groups, int G) {
    for (int i = 0; i < m; ++ i) {
        const int o = s.frame + js[i];
        hold(p, st, st_f(s, js[i]), o, c0[i], tiles);
        if (rev_groups != nullptr and rt::lane() == 0) {
            int* map = p.map_of(o);
            int64_t start = 0;
            for (int g = 0; g < G; ++ g) {
                const int64_t n = cdiv(rev_groups[g], s.tile);
                for (int64_t t = 0; t < n; ++ t) map[start + t] = static_cast<int>(c0[i] + tiles - start - n + t);
                start += n;
            }
        }
        __syncwarp();
    }
}

// aligned frames run with one warp per tensor object (kNumF warps): every warp gives back its object
// of the previous call, warp 0 decides, then every warp places its tensor (the tensors hold disjoint
// pages; the bitmap and counts are updated atomically). Non-aligned calls are one warp.
struct PlacePlan { int m, rev; int js[5]; int64_t c0[5]; int64_t tiles; };
__shared__ PlacePlan g_plan;

__device__ void release_pending_par(Pool p, const Shape& s, int64_t* st) {
    const int w = threadIdx.x >> 5;
    if (s.lean & 2) {
        if (w < kNumF) drop(p, st, st_f(s, w), s.frame + w);
        __syncthreads();
    } else if (w == 0) {
        drop(p, st, kStFrame, s.frame);
    }
    if (w == 0) {
        const int64_t i = st[0];
        if (i >= 0) drop_ck(p, s, st, static_cast<int>(i));
        if (rt::lane() == 0) st[0] = -1;
        __syncwarp();
    }
}

__device__ void place_own(Pool p, const Shape& s, int64_t* st, const int64_t* rev_groups, int G) {
    const int w = threadIdx.x >> 5;
    if (w < g_plan.m)
        place_frames(p, s, st, 1, &g_plan.js[w], &g_plan.c0[w], g_plan.tiles, g_plan.rev ? rev_groups : nullptr, G);
}

// warps 1..: wait for warp 0's plan, place their tensor
__device__ void follow(Pool p, const Shape& s, int64_t* st, const int64_t* rev_groups, int G) {
    __syncthreads();
    place_own(p, s, st, rev_groups, G);
    __syncthreads();
}

// warp 0: publish the plan, place tensor 0 while the other warps place theirs
__device__ void lead(Pool p, const Shape& s, int64_t* st, int m, const int* js, const int64_t* c0, int64_t tiles,
                     bool rev, const int64_t* rev_groups, int G) {
    if (rt::lane() == 0) {
        g_plan.m = m, g_plan.rev = rev, g_plan.tiles = tiles;
        for (int i = 0; i < m; ++ i) g_plan.js[i] = js[i], g_plan.c0[i] = c0[i];
    }
    __syncthreads();
    place_own(p, s, st, rev_groups, G);
    __syncthreads();
}

__global__ void k_plan_forward(Pool p, Shape s, const int* recv_1, const int* recv_R, int* recv_snap_R,
                               int64_t* saved_R, int64_t* layer_N, const int64_t* slot_1,
                               bool* need_recompute_1, int64_t* offs, int64_t* frame_rows_1, int64_t* st,
                               const int64_t* maps, int64_t* tm, const int* identity, const int64_t* rev_groups, int G,
                               bool scratch) {
    // scratch: a forward no backward consumes (inference, no_grad): the frame only, in the recompute
    // layout (x_gathered, h1, h2); no checkpoint, and the layer/accounting state is left as it is
    const int64_t PB = p.hd()->page_bytes;
    const int scr = st_scr(s);
    if (scratch and not (s.lean & 2) and st[scr] == 1 and st[0] < 0 and st[kStFrame + 1] > 0) {
        // the previous call's scratch frame is still held: same offsets, rows up to its capacity
        if (rt::lane() == 0) {
            const int64_t cap = st[scr + 1], end = (st[kStFrame] + st[kStFrame + 1]) * PB;
            const int64_t h2 = end - align(cap * s.FD), h1 = h2 - align(cap * 2 * s.FD), xg = h1 - align(cap * s.HD);
            need_recompute_1[0] = true;
            offs[0] = 0, offs[1] = xg, offs[2] = h1, offs[3] = h2, offs[4] = 0, offs[5] = 0;
            frame_rows_1[0] = imin(recv_1[0], cap);
            if (tm != nullptr)
                for (int i = 0; i < 3; ++ i) tm[2 * i] = offs[1 + i], tm[2 * i + 1] = maps[i];
        }
        return;
    }
    if (rt::lane() == 0 and threadIdx.x == 0) st[scr] = 0;
    __syncthreads();
    release_pending_par(p, s, st);
    if ((s.lean & 2) and (threadIdx.x >> 5) != 0) { follow(p, s, st, rev_groups, G); return; }
    const int64_t recv = recv_1[0];
    // an inference context has no slots (N = 0): no slot state is read or written
    const int slot = s.N > 0 ? static_cast<int>(slot_1[0] % s.N) : 0;
    const int64_t layer = s.N > 0 ? layer_N[slot] : 0;
    const int64_t later = s.L - 1 - layer;
    const int64_t x_pages = cdiv(align(s.T * s.HD), PB), h3 = align(s.T * s.K * s.HD);
    // the upstream rule on pages, worst GPU: saved + this checkpoint + x of every later layer <= slot
    int64_t worst = 0, mine_save = 0;
    for (int r = 0; r < s.EP and not scratch; ++ r) {
        const int64_t rr = recv_R[r];
        const int64_t ck = cdiv(align(rr * s.HD) + align(rr * 2 * s.FD) + h3, PB);
        worst = imax(worst, saved_R[slot * s.EP + r] + ck);
        if (r == p.hd()->rank) mine_save = ck;
    }
    const bool recompute = scratch or worst + later * x_pages > s.slot_pages;
    // the checkpoint: the bottom of the lowest free run (kept state grows up)
    const int ci = slot * s.Lmax + static_cast<int>(layer);
    const int64_t ck_pages = scratch ? 0 : recompute ? x_pages : mine_save;
    int64_t a, b;
    int64_t ck_off = 0;
    if (not scratch) ck_off = hold_ck(p, s, st, ci, ck_pages);
    else { low_run(p, a, b); ck_off = a * PB; }
    if (s.lean & 2) {   // aligned: x_gathered, h1, h2 (recompute) or h2 (save) as runs of tiles
        Runs r;
        free_runs(p, r);
        const int m = recompute ? 3 : 1;
        const int js3[3] = {kFh1, kFx, kFh2}, js1[1] = {kFh2};   // largest first
        const int* js = recompute ? js3 : js1;
        int64_t tb[3], c0[3] = {0, 0, 0};
        const int64_t rbj[kNumF] = {s.HD, 2 * s.FD, s.FD, s.FD, s.HD, 2 * s.FD};
        for (int i = 0; i < m; ++ i) tb[i] = s.tile * rbj[js[i]];
        const int64_t want = imin(cdiv(recv, s.tile), s.max_tiles);
        int64_t tiles = max_fit(r, PB, m, tb, want, c0);
        // host fallback: the GPU frame holds less than a window (and less than the call): the frame
        // goes to host memory, as one plain run per tensor (identity maps)
        const bool host = s.host_tiles > 0 and tiles < imin(want, s.min_tiles);
        if (host) tiles = imin(want, s.host_tiles);
        const int64_t rows = imin(recv, tiles * s.tile);
        lead(p, s, st, host ? 0 : m, js, c0, tiles, rows >= recv, rev_groups, G);
        if (rt::lane() == 0) {
            const int64_t id = reinterpret_cast<int64_t>(identity);
            const int64_t hf = s.host_off + s.host_ck * PB, rt_ = tiles * s.tile;   // host frame area
            for (int r2 = 0; r2 < s.EP and not scratch; ++ r2) {
                const int64_t rr = recv_R[r2];
                if (recv_snap_R != nullptr) recv_snap_R[r2] = static_cast<int>(rr);
                saved_R[slot * s.EP + r2] += recompute ? x_pages : cdiv(align(rr * s.HD) + align(rr * 2 * s.FD) + h3, PB);
            }
            if (not scratch) layer_N[slot] = layer + 1;
            need_recompute_1[0] = recompute;
            // save mode: x_gathered, h1, h3 in the checkpoint, plain rows
            const int64_t h1s = ck_off + align(recv * s.HD);
            offs[0] = recompute ? ck_off : 0;
            offs[1] = recompute ? 0 : ck_off, offs[2] = recompute ? 0 : h1s, offs[3] = 0;
            offs[4] = recompute ? 0 : h1s + align(recv * 2 * s.FD);
            offs[5] = s.N > 0 ? slot_1[0] : 0;
            frame_rows_1[0] = rows;
            tm[0] = offs[1], tm[1] = recompute ? map_addr(p, s.frame + kFx) : id;
            tm[2] = offs[2], tm[3] = recompute ? map_addr(p, s.frame + kFh1) : id;
            tm[4] = 0, tm[5] = map_addr(p, s.frame + kFh2);
            if (host) {   // h2, then (recompute) h1, x_gathered
                tm[4] = hf, tm[5] = id;
                if (recompute) tm[2] = hf + rt_ * s.FD, tm[3] = id, tm[0] = hf + rt_ * 3 * s.FD, tm[1] = id;
                st[st_host(s) + 1] += 1;
            }
            st[1] = imin(st[1], static_cast<int64_t>(p.hd()->free_count));
        }
        return;
    }
    // the frame: the top free run
    top_run(p, a, b);
    const int64_t end = b * PB, floor = a * PB;
    const int64_t row = recompute ? s.HD + 3 * s.FD : s.FD;
    const int64_t fit = (end - floor - 3 * kAlign) / row;
    const int64_t rows = tile_rows(recv, fit, s.lean & 2);
    const int64_t lay = scratch ? imax(fit, 0) : rows;   // scratch frames: laid out for their capacity
    const int64_t h2 = end - align(lay * s.FD);
    const int64_t h1 = recompute ? h2 - align(lay * 2 * s.FD) : ck_off + align(recv * s.HD);
    const int64_t xg = recompute ? h1 - align(lay * s.HD) : ck_off;
    place_frame(p, s, st, a, b, b - (recompute ? xg : h2) / PB);
    if (rt::lane() == 0) {
        for (int r = 0; r < s.EP and not scratch; ++ r) {
            const int64_t rr = recv_R[r];
            if (recv_snap_R != nullptr) recv_snap_R[r] = static_cast<int>(rr);
            saved_R[slot * s.EP + r] += recompute ? x_pages : cdiv(align(rr * s.HD) + align(rr * 2 * s.FD) + h3, PB);
        }
        if (not scratch) layer_N[slot] = layer + 1;
        need_recompute_1[0] = recompute;
        offs[0] = recompute ? ck_off : 0;
        offs[1] = xg, offs[2] = h1, offs[3] = h2;
        offs[4] = recompute ? 0 : h1 + align(recv * 2 * s.FD);
        offs[5] = s.N > 0 ? slot_1[0] : 0;
        frame_rows_1[0] = rows;
        if (scratch) st[scr] = 1, st[scr + 1] = imax(fit, 0);
        if (tm != nullptr)   // [offset, tile map] of x_gathered, h1, h2 (kernels/_tile_map.py)
            for (int i = 0; i < 3; ++ i) tm[2 * i] = offs[1 + i], tm[2 * i + 1] = maps[i];
        st[1] = imin(st[1], static_cast<int64_t>(p.hd()->free_count));
    }
}

__global__ void k_plan_backward(Pool p, Shape s, const int* recv_1, const int* recv_R, int64_t* saved_R,
                                int64_t* layer_N, const int64_t* slot_1, const bool* need_recompute_1,
                                const int64_t* fwd_xg_1, const int64_t* fwd_h1_1, int64_t* offs, int64_t* frame_out,
                                int64_t* st, const int64_t* maps, int64_t* tm, const int* identity,
                                const int64_t* rev_groups, int G) {
    const int64_t PB = p.hd()->page_bytes;
    if (threadIdx.x == 0) st[st_scr(s)] = 0;   // the frame it places is not a scratch frame
    __syncthreads();
    release_pending_par(p, s, st);
    if ((s.lean & 2) and (threadIdx.x >> 5) != 0) { follow(p, s, st, rev_groups, G); return; }
    const int64_t recv = recv_1[0];
    const int slot = static_cast<int>(slot_1[0] % s.N);
    const int64_t layer = layer_N[slot] - 1;
    const bool recompute = need_recompute_1[0];
    const int ci = slot * s.Lmax + static_cast<int>(layer);
    // recompute: x is copied to the dispatch buffer before the frame's first writer, so the frame may
    // take its pages now; save: x_gathered and h1 are read through this backward, released next call
    if (recompute) drop_ck(p, s, st, ci);
    else if (rt::lane() == 0) st[0] = ci;
    __syncwarp();
    if (s.lean & 2) {   // aligned: grad_h1 (h2 in its first half), grad_h2, grad_h3 (x_gathered when
                        // lean), h1 and x_gathered (recompute) as runs of tiles
        Runs r;
        free_runs(p, r);
        const int64_t rbj[kNumF] = {s.HD, 2 * s.FD, s.FD, s.FD, s.HD, 2 * s.FD};
        int full[5] = {kFg1, kFh1, kFg3, kFx, kFg2}, nfull = recompute ? 5 : 3;
        if (not recompute) full[1] = kFg3, full[2] = kFg2;
        // largest first
        for (int i = 0; i < nfull; ++ i)
            for (int j = i + 1; j < nfull; ++ j)
                if (rbj[full[j]] > rbj[full[i]]) { const int t = full[i]; full[i] = full[j], full[j] = t; }
        int leanj[5], nlean = 0;
        for (int i = 0; i < nfull; ++ i) if (full[i] != kFx) leanj[nlean ++] = full[i];
        int64_t tbf[5], tbl[5], c0f[5] = {0, 0, 0, 0, 0}, c0l[5] = {0, 0, 0, 0, 0};
        for (int i = 0; i < nfull; ++ i) tbf[i] = s.tile * rbj[full[i]];
        for (int i = 0; i < nlean; ++ i) tbl[i] = s.tile * rbj[leanj[i]];
        const int64_t want = imin(cdiv(recv, s.tile), s.max_tiles);
        const int64_t tf = max_fit(r, PB, nfull, tbf, want, c0f);
        const int64_t tl = (s.lean & 1) and recompute and tf < want ? max_fit(r, PB, nlean, tbl, want, c0l) : 0;
        // host fallback: neither layout gets a window on the GPU: the full layout in host memory
        const bool host = s.host_tiles > 0 and (tl > tf ? tl : tf) < imin(want, s.min_tiles);
        const bool lean = not host and tl > tf;
        const int m = lean ? nlean : nfull;
        const int* js = lean ? leanj : full;
        int64_t c0[5];
        for (int i = 0; i < m; ++ i) c0[i] = lean ? c0l[i] : c0f[i];
        const int64_t tiles = host ? imin(want, s.host_tiles) : lean ? tl : tf, rows = imin(recv, tiles * s.tile);
        lead(p, s, st, host ? 0 : m, js, c0, tiles, rows >= recv, rev_groups, G);
        if (rt::lane() == 0) {
            const int64_t id = reinterpret_cast<int64_t>(identity);
            const int64_t x_pages = cdiv(align(s.T * s.HD), PB), h3 = align(s.T * s.K * s.HD);
            for (int r2 = 0; r2 < s.EP; ++ r2) {
                const int64_t rr = recv_R[r2];
                saved_R[slot * s.EP + r2] -= recompute ? x_pages : cdiv(align(rr * s.HD) + align(rr * 2 * s.FD) + h3, PB);
            }
            layer_N[slot] = layer;
            // [offset, map]: x_gathered, h1, h2, grad_h2, grad_h3_gathered, grad_h1
            const int xo = lean ? s.frame + kFg3 : s.frame + kFx;
            tm[0] = recompute ? 0 : fwd_xg_1[0], tm[1] = recompute ? map_addr(p, xo) : id;
            tm[2] = recompute ? 0 : fwd_h1_1[0], tm[3] = recompute ? map_addr(p, s.frame + kFh1) : id;
            // h2: the first half of grad_h1's run (plain rows from its first tile)
            tm[4] = st[st_f(s, kFg1)] * s.tile * 2 * s.FD, tm[5] = id;
            tm[6] = 0, tm[7] = map_addr(p, s.frame + kFg2);
            tm[8] = 0, tm[9] = map_addr(p, s.frame + kFg3);
            tm[10] = 0, tm[11] = map_addr(p, s.frame + kFg1);
            if (host) {   // grad_h1 (h2 in its first half), grad_h2, grad_h3, then (recompute) h1, x_gathered
                const int64_t rt_ = tiles * s.tile, g1 = s.host_off + s.host_ck * PB;
                const int64_t g2 = g1 + rt_ * 2 * s.FD, g3 = g2 + rt_ * s.FD, hh1 = g3 + rt_ * s.HD, hx = hh1 + rt_ * 2 * s.FD;
                tm[4] = g1, tm[5] = id, tm[6] = g2, tm[7] = id, tm[8] = g3, tm[9] = id, tm[10] = g1, tm[11] = id;
                if (recompute) tm[0] = hx, tm[1] = id, tm[2] = hh1, tm[3] = id;
                st[st_host(s) + 1] += 1;
            }
            for (int i = 0; i < 6; ++ i) offs[i] = tm[2 * i];
            frame_out[0] = rows, frame_out[1] = lean;
            st[1] = imin(st[1], static_cast<int64_t>(p.hd()->free_count));
        }
        return;
    }
    int64_t a, b;
    top_run(p, a, b);
    const int64_t end = b * PB, floor = a * PB;
    const int64_t HD = s.HD, FD = s.FD, F2 = 2 * s.FD;
    int64_t row = 3 * F2 / 2 + (HD > FD ? HD : 0);
    if (recompute) row += HD + F2;
    int64_t rows = tile_rows(recv, (end - floor - 6 * kAlign) / row, s.lean & 2);
    const int64_t lean_rows = tile_rows(recv, (end - floor - 5 * kAlign) / (row - HD), s.lean & 2);
    const bool lean = (s.lean & 1) and recompute and rows < recv and lean_rows > rows;
    if (lean) rows = lean_rows;
    // the liveness layout of the Triton planner, from the top of the run
    const int64_t gh1 = end - align(rows * F2);
    const int64_t gh2 = gh1 - align(rows * FD);
    const int64_t h2 = end - align(rows * FD);
    const int64_t gh3 = (HD <= FD ? h2 : gh2) - align(rows * HD);
    int64_t xg, h1, bottom;
    if (recompute) {
        h1 = imin(gh2, gh3) - align(rows * F2);
        xg = lean ? gh3 : h1 - align(rows * HD);
        bottom = lean ? h1 : xg;
    } else {
        xg = fwd_xg_1[0], h1 = fwd_h1_1[0];
        bottom = imin(gh2, gh3);
    }
    place_frame(p, s, st, a, b, b - bottom / PB);
    if (rt::lane() == 0) {
        const int64_t x_pages = cdiv(align(s.T * s.HD), PB), h3 = align(s.T * s.K * s.HD);
        for (int r = 0; r < s.EP; ++ r) {
            const int64_t rr = recv_R[r];
            saved_R[slot * s.EP + r] -= recompute ? x_pages : cdiv(align(rr * HD) + align(rr * F2) + h3, PB);
        }
        layer_N[slot] = layer;
        offs[0] = xg, offs[1] = h1, offs[2] = h2, offs[3] = gh2, offs[4] = gh3, offs[5] = gh1;
        frame_out[0] = rows, frame_out[1] = lean;
        if (tm != nullptr)   // [offset, tile map] of the six (kernels/_tile_map.py)
            for (int i = 0; i < 6; ++ i) tm[2 * i] = offs[i], tm[2 * i + 1] = maps[i];
        st[1] = imin(st[1], static_cast<int64_t>(p.hd()->free_count));
    }
}

// start of a step (ctx.reset): every checkpoint and the frame back to the free pages
__global__ void k_reset(Pool p, Shape s, int64_t* st) {
    if (rt::lane() == 0) st[st_scr(s)] = 0;
    __syncwarp();
    release_pending(p, s, st);   // the frame (aligned: the six tensor objects)
    for (int i = 0; i < s.N * s.Lmax; ++ i) drop_ck(p, s, st, i);
    if (rt::lane() == 0) st[st_host(s)] = 0;
    __syncwarp();
}

Pool pool_of(int64_t pages, int64_t ctl) { return Pool{reinterpret_cast<char*>(pages), reinterpret_cast<char*>(ctl)}; }
Shape shape_of(const std::vector<int64_t>& v) {
    TORCH_CHECK(v.size() == 18, "shape: T, K, HD, FD, EP, N, L, Lmax, slot_pages, frame, ck0, lean, max_tiles, tile, "
                "min_tiles, host_tiles, host_off, host_ck");
    return Shape{v[0], v[1], v[2], v[3], static_cast<int>(v[4]), static_cast<int>(v[5]), static_cast<int>(v[6]),
                 static_cast<int>(v[7]), v[8], static_cast<int>(v[9]), static_cast<int>(v[10]), static_cast<int>(v[11]), v[12], v[13],
                 v[14], v[15], v[16], v[17]};
}
template <typename T> T* ptr(const c10::optional<torch::Tensor>& t) { return t.has_value() ? static_cast<T*>(t->data_ptr()) : nullptr; }
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }

void plan_forward(int64_t pages, int64_t ctl, const std::vector<int64_t>& shape, const torch::Tensor& recv_1,
                  const torch::Tensor& recv_R, const c10::optional<torch::Tensor>& recv_snap_R, const torch::Tensor& saved_R,
                  const torch::Tensor& layer_N, const torch::Tensor& slot_1,
                  const torch::Tensor& need_recompute_1, const torch::Tensor& offs, const torch::Tensor& frame_rows_1,
                  const torch::Tensor& st, const c10::optional<torch::Tensor>& maps, const c10::optional<torch::Tensor>& tm,
                  const c10::optional<torch::Tensor>& identity, const c10::optional<torch::Tensor>& rev_groups,
                  bool scratch) {
    TORCH_CHECK(recv_1.scalar_type() == torch::kInt and recv_R.scalar_type() == torch::kInt and slot_1.scalar_type() == torch::kLong);
    k_plan_forward<<<1, (shape_of(shape).lean & 2) ? 32 * kNumF : 32, 0, cur()>>>(pool_of(pages, ctl), shape_of(shape), recv_1.data_ptr<int>(), recv_R.data_ptr<int>(),
                                        ptr<int>(recv_snap_R), saved_R.data_ptr<int64_t>(), layer_N.data_ptr<int64_t>(),
                                        slot_1.data_ptr<int64_t>(), need_recompute_1.data_ptr<bool>(),
                                        offs.data_ptr<int64_t>(), frame_rows_1.data_ptr<int64_t>(), st.data_ptr<int64_t>(),
                                        ptr<int64_t>(maps), ptr<int64_t>(tm), ptr<int>(identity), ptr<int64_t>(rev_groups),
                                        rev_groups.has_value() ? static_cast<int>(rev_groups->numel()) : 0, scratch);
}
void plan_backward(int64_t pages, int64_t ctl, const std::vector<int64_t>& shape, const torch::Tensor& recv_1,
                   const torch::Tensor& recv_R, const torch::Tensor& saved_R, const torch::Tensor& layer_N,
                   const torch::Tensor& slot_1, const torch::Tensor& need_recompute_1, const torch::Tensor& fwd_xg_1,
                   const torch::Tensor& fwd_h1_1, const torch::Tensor& offs, const torch::Tensor& frame_out, const torch::Tensor& st,
                   const c10::optional<torch::Tensor>& maps, const c10::optional<torch::Tensor>& tm,
                   const c10::optional<torch::Tensor>& identity, const c10::optional<torch::Tensor>& rev_groups) {
    k_plan_backward<<<1, (shape_of(shape).lean & 2) ? 32 * kNumF : 32, 0, cur()>>>(pool_of(pages, ctl), shape_of(shape), recv_1.data_ptr<int>(), recv_R.data_ptr<int>(),
                                         saved_R.data_ptr<int64_t>(), layer_N.data_ptr<int64_t>(), slot_1.data_ptr<int64_t>(),
                                         need_recompute_1.data_ptr<bool>(), fwd_xg_1.data_ptr<int64_t>(), fwd_h1_1.data_ptr<int64_t>(),
                                         offs.data_ptr<int64_t>(),
                                         frame_out.data_ptr<int64_t>(), st.data_ptr<int64_t>(),
                                         ptr<int64_t>(maps), ptr<int64_t>(tm), ptr<int>(identity), ptr<int64_t>(rev_groups),
                                        rev_groups.has_value() ? static_cast<int>(rev_groups->numel()) : 0);
}
void reset(int64_t pages, int64_t ctl, const std::vector<int64_t>& shape, const torch::Tensor& st) {
    k_reset<<<1, 32, 0, cur()>>>(pool_of(pages, ctl), shape_of(shape), st.data_ptr<int64_t>());
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("plan_forward", &plan_forward);
    m.def("plan_backward", &plan_backward);
    m.def("reset", &reset);
    m.attr("ERR_NOT_CONTIGUOUS") = kErrNotContiguous;
}
