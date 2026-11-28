// Host side of epa::ttp (the two-table pool, include/epa/ttp.cuh) as a PyTorch extension.
//
// Setup (host, once):  TTPool(num_pages, page_bytes, rank, world, host_pages, pages_ptr)
//                      add_rows / add_bytes -> id, seal(), then ipc_handles() + open_peers() (or
//                      set_peer_pages() when the caller already mapped the peers' pages, as DeepEP does)
// Run time:            one host wrapper per device call; each launches a one-warp kernel on the
//                      current stream (counts may come from device tensors, so CUDA graphs work)
// Views:               tile_map(id), pages_view(row_bytes), bytes_tensor(id), gather / scatter, stats()
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstring>
#include <string>
#include <vector>

#include <epa/ttp.cuh>

using namespace epa::ttp;

#define CK(x) do { auto e_ = (x); TORCH_CHECK(e_ == cudaSuccess, "CUDA: ", cudaGetErrorString(e_), " at ", __LINE__); } while (0)

namespace {

cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }
const int* dptr(const c10::optional<torch::Tensor>& t) {
    if (not t.has_value()) return nullptr;
    TORCH_CHECK(t->is_cuda() and t->scalar_type() == torch::kInt and t->is_contiguous(), "int32 CUDA tensor expected");
    return t->data_ptr<int>();
}
// a count: the device value *p when p != nullptr, else v
__device__ __forceinline__ int64_t val(const int* p, int64_t v) { return p != nullptr ? static_cast<int64_t>(*p) : v; }

// ---- one-warp kernels, one per run-time call ----
__global__ void k_begin_epoch(Pool p) { rt::begin_epoch(p); }
__global__ void k_acquire(Pool p, int o) { rt::acquire(p, o); }
__global__ void k_release(Pool p, int o, bool keep) { rt::release(p, o, keep); }
__global__ void k_park(Pool p, int o) { rt::park(p, o); }
__global__ void k_handover(Pool p, int a, int b) { rt::handover(p, a, b); }
__global__ void k_place(Pool p, int o, const int* n_ptr, int64_t n, uint32_t src) { rt::place(p, o, val(n_ptr, n), src); }
__global__ void k_map_tiles(Pool p, int o, const int* tiles, const int* k_ptr, int64_t k, uint32_t src) { rt::map_tiles(p, o, tiles, val(k_ptr, k), src); }
__global__ void k_unmap_tiles(Pool p, int o, const int* tiles, const int* k_ptr, int64_t k) { rt::unmap_tiles(p, o, tiles, val(k_ptr, k)); }
__global__ void k_lend(Pool p, const int* m_ptr, int64_t m) { rt::lend(p, val(m_ptr, m)); }
__global__ void k_borrow(Pool p, int o, const int* f_ptr, int64_t f, const int* n_ptr, int64_t n) { rt::borrow(p, o, val(f_ptr, f), val(n_ptr, n)); }
__global__ void k_wait_state(Pool p, int g, int o, int s) { rt::wait_state(p, g, o, s); }
__global__ void k_evict_plan(Pool p, int o, const int* tiles, int64_t k) { rt::evict_plan(p, o, tiles, k); }
__global__ void k_evict_commit(Pool p, int o) { rt::evict_commit(p, o); }
__global__ void k_prefetch_plan(Pool p, int o, const int* tiles, int64_t k, uint32_t src) { rt::prefetch_plan(p, o, tiles, k, src); }
__global__ void k_prefetch_commit(Pool p, int o) { rt::prefetch_commit(p, o); }

// op timing (debug): g_tt[k] = (op code << 56) | globaltimer ns at the op's end; g_tn counts entries
__device__ uint64_t g_tt[4096];
__device__ int g_tn;
__device__ __forceinline__ uint64_t gtimer() { uint64_t t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void tmark(int op) {
    if (threadIdx.x == 0) { const int k = g_tn; if (k < 4096) { g_tt[k] = (static_cast<uint64_t>(op) << 56) | (gtimer() & ((1ull << 56) - 1)); g_tn = k + 1; } }
}
__global__ void k_run(Pool p, const int* prog, int* vals, const int* tiles) {
    tmark(63);
    rt::run_program(p, prog, vals, tiles, [](int op) { tmark(op); });
}

// copy list: block i copies item i / split, 16 bytes per thread step
__global__ void k_copy(Pool p, int split) {
    const Header* h = p.hd();
    const int item = blockIdx.x / split, part = blockIdx.x % split;
    if (item >= h->copy_count) return;
    const CopyItem it = p.copies()[item];
    const int64_t n16 = it.bytes / 16, per = (n16 + split - 1) / split;
    const int4* s = reinterpret_cast<const int4*>(it.src);
    int4* d = reinterpret_cast<int4*>(it.dst);
    for (int64_t i = part * per + threadIdx.x; i < min(n16, (part + 1) * per); i += blockDim.x) d[i] = s[i];
}

// rows <-> dense through ObjView: block per row
__global__ void k_gather(Pool p, int o, const int64_t* rows, int64_t n, char* out, int64_t row_bytes) {
    const PoolView pv(p);
    const ObjView ov = pv.object(o);
    for (int64_t j = blockIdx.x; j < n; j += gridDim.x) {
        const char* src = ov.row(rows[j]);
        int4* d = reinterpret_cast<int4*>(out + j * row_bytes);
        for (int64_t i = threadIdx.x; i < row_bytes / 16; i += blockDim.x) d[i] = src ? reinterpret_cast<const int4*>(src)[i] : int4{0, 0, 0, 0};
    }
}
__global__ void k_scatter(Pool p, int o, const int64_t* rows, int64_t n, const char* in, int64_t row_bytes) {
    const PoolView pv(p);
    const ObjView ov = pv.object(o);
    for (int64_t j = blockIdx.x; j < n; j += gridDim.x) {
        char* dst = ov.row(rows[j]);
        if (dst == nullptr) continue;
        const int4* s = reinterpret_cast<const int4*>(in + j * row_bytes);
        for (int64_t i = threadIdx.x; i < row_bytes / 16; i += blockDim.x) reinterpret_cast<int4*>(dst)[i] = s[i];
    }
}

// the same copy with no lookup: row r of a dense tensor (baseline for the lookup cost)
__global__ void k_gather_dense(const char* src, const int64_t* rows, int64_t n, char* out, int64_t row_bytes) {
    for (int64_t j = blockIdx.x; j < n; j += gridDim.x) {
        const int4* s = reinterpret_cast<const int4*>(src + rows[j] * row_bytes);
        int4* d = reinterpret_cast<int4*>(out + j * row_bytes);
        for (int64_t i = threadIdx.x; i < row_bytes / 16; i += blockDim.x) d[i] = s[i];
    }
}

// tile-granular copies (how GEMM-like kernels read): block per tile, one tile-map read, then the tile's
// rows are one contiguous range. Dense baseline: the same kernel over a contiguous tensor.
template <bool kMap>
__global__ void k_gather_tiles(Pool p, int o, const int* idx, int64_t n, char* out) {
    const PoolView pv(p);
    const ObjView ov = pv.object(o);
    const int64_t tb = ov.tile_bytes;
    for (int64_t j = blockIdx.x; j < n; j += gridDim.x) {
        // kMap: idx = logical tiles, one tile-map read; else idx = the grid tiles themselves (no read)
        const int4* s = reinterpret_cast<const int4*>(kMap ? ov.tile(idx[j]) : ov.tile_at(idx[j]));
        int4* d = reinterpret_cast<int4*>(out + j * tb);
        for (int64_t i = threadIdx.x; i < tb / 16; i += blockDim.x) d[i] = s[i];
    }
}

struct ObjSpec {
    std::string name;
    int kind, pinned, alias;
    int64_t row_bytes, tile_rows, max_tiles, nbytes;
};

}  // namespace

class TTPool {
public:
    TTPool(int64_t num_pages, int64_t page_bytes, int rank, int world, int64_t host_pages, int64_t pages_ptr)
        : num_pages_(num_pages), page_bytes_(page_bytes), rank_(rank), world_(world), host_pages_(host_pages) {
        TORCH_CHECK(page_bytes % 4096 == 0 and num_pages > 0 and world <= kMaxGpus, "bad pool shape");
        CK(cudaGetDevice(&device_));
        if (pages_ptr != 0) {
            pages_ = reinterpret_cast<char*>(pages_ptr);
        } else {   // one plain allocation; cudaMalloc of >= 2 MiB is 2 MiB aligned
            CK(cudaMalloc(&alloc_, num_pages * page_bytes));
            pages_ = static_cast<char*>(alloc_);
            TORCH_CHECK(reinterpret_cast<uintptr_t>(pages_) % (2 << 20) == 0, "pool base not 2 MiB aligned");
        }
    }
    ~TTPool() {
        for (auto* q : opened_) cudaIpcCloseMemHandle(q);
        if (ctl_) cudaFree(ctl_);
        if (alloc_) cudaFree(alloc_);
        if (host_) cudaFreeHost(host_);
    }

    int add_rows(const std::string& name, int64_t row_bytes, int64_t tile_rows, int64_t max_tiles, int alias) {
        TORCH_CHECK(not sealed_ and specs_.size() < kMaxObjects, "add_rows after seal or too many objects");
        TORCH_CHECK(row_bytes % 16 == 0 and (row_bytes * tile_rows) % 128 == 0, "row_bytes must be 16-aligned and tiles 128-aligned");
        if (alias >= 0) {
            TORCH_CHECK(alias < static_cast<int>(specs_.size()) and specs_[alias].kind == kRows and specs_[alias].row_bytes == row_bytes and
                        specs_[alias].tile_rows == tile_rows, "alias needs a ROWS object with the same row and tile size");
            max_tiles = specs_[alias].max_tiles;
        }
        specs_.push_back(ObjSpec{name, kRows, 0, alias, row_bytes, tile_rows, max_tiles, 0});
        return static_cast<int>(specs_.size()) - 1;
    }
    int add_bytes(const std::string& name, int64_t nbytes, bool pinned) {
        TORCH_CHECK(not sealed_ and specs_.size() < kMaxObjects, "add_bytes after seal or too many objects");
        specs_.push_back(ObjSpec{name, kBytes, pinned ? 1 : 0, -1, 0, 0, 0, nbytes});
        return static_cast<int>(specs_.size()) - 1;
    }

    void seal(int64_t copy_cap) {
        TORCH_CHECK(not sealed_, "sealed twice");
        const int64_t N = num_pages_, pb = page_bytes_;
        // sizes of every table
        int64_t map_ints = 0, rev_ints = 0;
        std::vector<Desc> ds(kMaxObjects);
        std::memset(ds.data(), 0, sizeof(Desc) * kMaxObjects);
        int64_t next_bottom = 0;
        for (size_t i = 0; i < specs_.size(); ++ i) {
            const auto& s = specs_[i];
            Desc& d = ds[i];
            d.id = static_cast<uint8_t>(i), d.kind = static_cast<uint8_t>(s.kind), d.pinned = static_cast<uint8_t>(s.pinned);
            d.valid = 1, d.alias = static_cast<int16_t>(s.alias);
            if (s.kind == kRows) {
                d.state = kIdle;
                d.row_bytes = static_cast<uint32_t>(s.row_bytes), d.tile_rows = static_cast<uint32_t>(s.tile_rows);
                d.tile_bytes = static_cast<uint64_t>(s.row_bytes * s.tile_rows);
                d.max_tiles = static_cast<uint32_t>(s.max_tiles);
                d.grid_size = static_cast<uint32_t>(N * pb / d.tile_bytes);
                if (s.alias < 0) {
                    d.map_offset = static_cast<uint32_t>(map_ints), map_ints += s.max_tiles;
                    d.rev_offset = static_cast<uint32_t>(rev_ints), rev_ints += d.grid_size;
                } else {
                    d.map_offset = ds[s.alias].map_offset, d.rev_offset = ds[s.alias].rev_offset;
                }
            } else {   // BYTES: whole pages at the bottom, in order of add_bytes
                d.state = kActive;
                d.tile_bytes = static_cast<uint64_t>(pb), d.row_bytes = static_cast<uint32_t>(std::min<int64_t>(pb, 1 << 30)), d.tile_rows = 1;
                d.first_page = static_cast<uint32_t>(next_bottom);
                d.bytes_pages = static_cast<uint32_t>((s.nbytes + pb - 1) / pb);
                next_bottom += d.bytes_pages;
                TORCH_CHECK(next_bottom <= N, "BYTES objects do not fit the pool");
            }
        }
        const int64_t host_n = host_pages_;
        auto al = [](int64_t x) { return (x + 255) / 256 * 256; };
        Header h;
        std::memset(&h, 0, sizeof(h));
        int64_t off = kHeaderBytes + sizeof(Desc) * kMaxObjects;
        h.obj_off = kHeaderBytes;
        h.map_off = off, off = al(off + 4 * std::max<int64_t>(map_ints, 1));
        h.frame_off = off, off = al(off + 8 * N);
        h.bitmap_off = off, off = al(off + 4 * ((N + 31) / 32));
        h.donor_off = off, off = al(off + 8 * N);
        h.rev_off = off, off = al(off + 4 * std::max<int64_t>(rev_ints, 1));
        h.host_frame_off = off, off = al(off + 8 * std::max<int64_t>(host_n, 1));
        h.host_bitmap_off = off, off = al(off + 4 * ((std::max<int64_t>(host_n, 1) + 31) / 32));
        h.copy_off = off, off = al(off + sizeof(CopyItem) * copy_cap);
        h.drop_off = off, off = al(off + 4 * N);
        h.ctl_bytes = off;
        h.num_pages = N, h.page_bytes = pb, h.num_objects = static_cast<int32_t>(specs_.size());
        h.rank = rank_, h.world = world_, h.sealed = 1;
        h.map_ints = map_ints, h.rev_ints = rev_ints, h.copy_cap = copy_cap;
        h.host_pages = static_cast<int32_t>(host_n);
        if (host_n > 0) {
            CK(cudaHostAlloc(&host_, host_n * pb, cudaHostAllocMapped | cudaHostAllocPortable));
            void* dp = nullptr;
            CK(cudaHostGetDevicePointer(&dp, host_, 0));
            h.host_base = reinterpret_cast<uint64_t>(dp);
        }
        h.peer_pages[rank_] = reinterpret_cast<uint64_t>(pages_);
        // image of the whole control region
        std::vector<char> img(off, 0);
        // frames, bitmap: BYTES objects at the bottom, every other page FREE
        auto* fr = reinterpret_cast<uint64_t*>(img.data() + h.frame_off);
        auto* bm = reinterpret_cast<uint32_t*>(img.data() + h.bitmap_off);
        for (int64_t pg = 0; pg < N; ++ pg) {
            int owner = -1;
            for (size_t i = 0; i < specs_.size(); ++ i)
                if (ds[i].kind == kBytes and pg >= ds[i].first_page and pg < ds[i].first_page + ds[i].bytes_pages) owner = static_cast<int>(i);
            if (owner >= 0) fr[pg] = frame_pack(ds[owner].pinned ? kPinned : kOwned, owner, owner, rank_, 1, 0);
            else fr[pg] = frame_pack(kFree, kNone, kNone, rank_, 0, 0), bm[pg >> 5] |= 1u << (pg & 31), ++ h.free_count;
        }
        auto* hfr = reinterpret_cast<uint64_t*>(img.data() + h.host_frame_off);
        auto* hbm = reinterpret_cast<uint32_t*>(img.data() + h.host_bitmap_off);
        for (int64_t pg = 0; pg < host_n; ++ pg) hfr[pg] = frame_pack(kFree, kNone, kNone, kHostGpu, 0, 0), hbm[pg >> 5] |= 1u << (pg & 31);
        h.host_free = static_cast<int32_t>(host_n);
        std::memset(img.data() + h.map_off, 0xFF, 4 * map_ints);   // every tile -1
        std::memset(img.data() + h.rev_off, 0xFF, 4 * rev_ints);
        std::memcpy(img.data(), &h, sizeof(h));
        std::memcpy(img.data() + kHeaderBytes, ds.data(), sizeof(Desc) * kMaxObjects);
        CK(cudaMalloc(&ctl_, off));
        CK(cudaMemcpy(ctl_, img.data(), off, cudaMemcpyHostToDevice));
        h_ = h, ds_ = ds, sealed_ = true;
        layout_ = torch::tensor({h.obj_off, h.map_off, h.frame_off, h.bitmap_off, h.donor_off, h.rev_off, h.ctl_bytes, map_ints, rev_ints}, torch::kLong);
    }

    Pool pool() const { TORCH_CHECK(sealed_, "seal() first"); return Pool{pages_, static_cast<char*>(ctl_)}; }

    // ---- peers ----
    std::vector<torch::Tensor> ipc_handles() const {
        TORCH_CHECK(sealed_, "seal() first");
        cudaIpcMemHandle_t hp{}, hc{};
        if (alloc_) CK(cudaIpcGetMemHandle(&hp, alloc_));
        CK(cudaIpcGetMemHandle(&hc, ctl_));
        auto t = [](const cudaIpcMemHandle_t& x) {
            auto r = torch::empty({static_cast<int64_t>(sizeof(x))}, torch::kUInt8);
            std::memcpy(r.data_ptr(), &x, sizeof(x));
            return r;
        };
        return {t(hp), t(hc)};
    }
    // pages: each GPU's pool-pages handle (unused for this rank, or when pages_ptrs is given)
    void open_peers(const std::vector<torch::Tensor>& pages_h, const std::vector<torch::Tensor>& ctl_h, const std::vector<int64_t>& pages_ptrs) {
        TORCH_CHECK(sealed_ and static_cast<int>(ctl_h.size()) == world_, "one handle per GPU");
        uint64_t pp[64] = {}, pc[64] = {};
        for (int g = 0; g < world_; ++ g) {
            if (g == rank_) { pp[g] = reinterpret_cast<uint64_t>(pages_), pc[g] = reinterpret_cast<uint64_t>(ctl_); continue; }
            cudaIpcMemHandle_t x{};
            void* q = nullptr;
            std::memcpy(&x, ctl_h[g].data_ptr(), sizeof(x));
            CK(cudaIpcOpenMemHandle(&q, x, cudaIpcMemLazyEnablePeerAccess));
            opened_.push_back(q), pc[g] = reinterpret_cast<uint64_t>(q);
            if (not pages_ptrs.empty()) { pp[g] = static_cast<uint64_t>(pages_ptrs[g]); continue; }
            std::memcpy(&x, pages_h[g].data_ptr(), sizeof(x));
            CK(cudaIpcOpenMemHandle(&q, x, cudaIpcMemLazyEnablePeerAccess));
            opened_.push_back(q), pp[g] = reinterpret_cast<uint64_t>(q);
        }
        CK(cudaMemcpy(static_cast<char*>(ctl_) + offsetof(Header, peer_pages), pp, sizeof(pp), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(static_cast<char*>(ctl_) + offsetof(Header, peer_ctl), pc, sizeof(pc), cudaMemcpyHostToDevice));
        std::memcpy(peer_pages_, pp, sizeof(pp));
    }

    // ---- run-time calls (current stream) ----
    void begin_epoch() { k_begin_epoch<<<1, 32, 0, cur()>>>(pool()); }
    void acquire(int o) { k_acquire<<<1, 32, 0, cur()>>>(pool(), o); }
    void release(int o, bool keep) { k_release<<<1, 32, 0, cur()>>>(pool(), o, keep); }
    void park(int o) { k_park<<<1, 32, 0, cur()>>>(pool(), o); }
    void handover(int a, int b) { k_handover<<<1, 32, 0, cur()>>>(pool(), a, b); }
    void place(int o, int64_t n, const c10::optional<torch::Tensor>& n_dev, int64_t src) {
        k_place<<<1, 32, 0, cur()>>>(pool(), o, dptr(n_dev), n, static_cast<uint32_t>(src));
    }
    void map_tiles(int o, const torch::Tensor& tiles, const c10::optional<torch::Tensor>& k_dev, int64_t src) {
        k_map_tiles<<<1, 32, 0, cur()>>>(pool(), o, dptr(tiles), dptr(k_dev), tiles.numel(), static_cast<uint32_t>(src));
    }
    void unmap_tiles(int o, const torch::Tensor& tiles, const c10::optional<torch::Tensor>& k_dev) {
        k_unmap_tiles<<<1, 32, 0, cur()>>>(pool(), o, dptr(tiles), dptr(k_dev), tiles.numel());
    }
    void lend(int64_t m, const c10::optional<torch::Tensor>& m_dev) { k_lend<<<1, 32, 0, cur()>>>(pool(), dptr(m_dev), m); }
    void borrow(int o, int64_t first, const c10::optional<torch::Tensor>& first_dev, int64_t n, const c10::optional<torch::Tensor>& n_dev) {
        k_borrow<<<1, 32, 0, cur()>>>(pool(), o, dptr(first_dev), first, dptr(n_dev), n);
    }
    // run a program of calls (see k_run) in one launch on the current stream
    void run(const torch::Tensor& prog, const c10::optional<torch::Tensor>& vals, const c10::optional<torch::Tensor>& tiles) {
        TORCH_CHECK(prog.is_cuda() and prog.scalar_type() == torch::kInt, "program: int32 CUDA tensor");
        int* v = vals.has_value() ? vals->data_ptr<int>() : nullptr;
        k_run<<<1, 32, 0, cur()>>>(pool(), prog.data_ptr<int>(), v, dptr(tiles));
    }
    void clear_errors() { CK(cudaMemset(static_cast<char*>(ctl_) + offsetof(Header, errors), 0, 4)); }
    void wait_state(int g, int o, int s) { k_wait_state<<<1, 32, 0, cur()>>>(pool(), g, o, s); }
    void evict(int o, const torch::Tensor& tiles, int split) {
        TORCH_CHECK(host_pages_ > 0, "no host tier");
        k_evict_plan<<<1, 32, 0, cur()>>>(pool(), o, dptr(tiles), tiles.numel());
        k_copy<<<static_cast<int>(tiles.numel()) * split, 512, 0, cur()>>>(pool(), split);
        k_evict_commit<<<1, 32, 0, cur()>>>(pool(), o);
    }
    void prefetch(int o, const torch::Tensor& tiles, int64_t src, int split) {
        k_prefetch_plan<<<1, 32, 0, cur()>>>(pool(), o, dptr(tiles), tiles.numel(), static_cast<uint32_t>(src));
        k_copy<<<static_cast<int>(tiles.numel()) * split, 512, 0, cur()>>>(pool(), split);
        k_prefetch_commit<<<1, 32, 0, cur()>>>(pool(), o);
    }

    // ---- views ----
    torch::Tensor tile_map(int o) const {
        const Desc& d = ds_.at(o).alias >= 0 ? ds_.at(ds_.at(o).alias) : ds_.at(o);
        auto* p = reinterpret_cast<int*>(static_cast<char*>(ctl_) + h_.map_off) + d.map_offset;
        return torch::from_blob(p, {static_cast<int64_t>(d.max_tiles)}, torch::TensorOptions().dtype(torch::kInt).device(torch::kCUDA, device_));
    }
    torch::Tensor rev_map(int o) const {
        const Desc& d = ds_.at(o).alias >= 0 ? ds_.at(ds_.at(o).alias) : ds_.at(o);
        auto* p = reinterpret_cast<int*>(static_cast<char*>(ctl_) + h_.rev_off) + d.rev_offset;
        return torch::from_blob(p, {static_cast<int64_t>(d.grid_size)}, torch::TensorOptions().dtype(torch::kInt).device(torch::kCUDA, device_));
    }
    torch::Tensor ctl_tensor() const {
        return torch::from_blob(ctl_, {h_.ctl_bytes}, torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, device_));
    }
    torch::Tensor frames() const {
        return torch::from_blob(static_cast<char*>(ctl_) + h_.frame_off, {num_pages_}, torch::TensorOptions().dtype(torch::kLong).device(torch::kCUDA, device_));
    }
    // the whole pool as rows of row_bytes (for a GEMM operand: row c * tile_rows + r of grid tile c)
    torch::Tensor pages_view(int64_t row_bytes, torch::ScalarType dt) const {
        const int64_t es = torch::elementSize(dt);
        return torch::from_blob(pages_, {num_pages_ * page_bytes_ / row_bytes, row_bytes / es}, torch::TensorOptions().dtype(dt).device(torch::kCUDA, device_));
    }
    torch::Tensor bytes_tensor(int o) const {
        const Desc& d = ds_.at(o);
        TORCH_CHECK(d.kind == kBytes, "not a BYTES object");
        return torch::from_blob(pages_ + static_cast<int64_t>(d.first_page) * page_bytes_, {static_cast<int64_t>(d.bytes_pages) * page_bytes_},
                                torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, device_));
    }
    torch::Tensor gather(int o, const torch::Tensor& rows) const {
        const int64_t rb = ds_.at(o).row_bytes;
        auto out = torch::empty({rows.numel(), rb}, torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, device_));
        if (rows.numel()) k_gather<<<static_cast<int>(std::min<int64_t>(rows.numel(), 4096)), 256, 0, cur()>>>(pool(), o, rows.data_ptr<int64_t>(), rows.numel(), static_cast<char*>(out.data_ptr()), rb);
        return out;
    }
    void scatter(int o, const torch::Tensor& rows, const torch::Tensor& src) const {
        const int64_t rb = ds_.at(o).row_bytes;
        TORCH_CHECK(src.nbytes() == static_cast<size_t>(rows.numel() * rb), "src must be rows x row_bytes");
        if (rows.numel()) k_scatter<<<static_cast<int>(std::min<int64_t>(rows.numel(), 4096)), 256, 0, cur()>>>(pool(), o, rows.data_ptr<int64_t>(), rows.numel(), static_cast<const char*>(src.data_ptr()), rb);
    }
    static torch::Tensor gather_dense(const torch::Tensor& src, const torch::Tensor& rows) {
        const int64_t rb = src.nbytes() / src.size(0);
        auto out = torch::empty({rows.numel(), rb}, src.options().dtype(torch::kUInt8));
        if (rows.numel()) k_gather_dense<<<static_cast<int>(std::min<int64_t>(rows.numel(), 4096)), 256, 0, cur()>>>(static_cast<const char*>(src.data_ptr()), rows.data_ptr<int64_t>(), rows.numel(), static_cast<char*>(out.data_ptr()), rb);
        return out;
    }
    // copy tiles through the tile map (logical tiles), or by grid tile (codes, no map read): same kernel
    torch::Tensor gather_tiles(int o, const torch::Tensor& idx, bool through_map) const {
        const int64_t tb = ds_.at(o).alias >= 0 ? ds_.at(ds_.at(o).alias).tile_bytes : ds_.at(o).tile_bytes;
        auto out = torch::empty({idx.numel(), tb}, torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, device_));
        const int g = static_cast<int>(std::min<int64_t>(idx.numel(), 8192));
        if (through_map) k_gather_tiles<true><<<g, 512, 0, cur()>>>(pool(), o, idx.data_ptr<int>(), idx.numel(), static_cast<char*>(out.data_ptr()));
        else k_gather_tiles<false><<<g, 512, 0, cur()>>>(pool(), o, idx.data_ptr<int>(), idx.numel(), static_cast<char*>(out.data_ptr()));
        return out;
    }
    // host copies of the tables (synchronizes)
    pybind11::dict stats() const {
        CK(cudaDeviceSynchronize());
        Header h;
        std::vector<Desc> ds(kMaxObjects);
        std::vector<uint64_t> fr(num_pages_);
        CK(cudaMemcpy(&h, ctl_, sizeof(h), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ds.data(), static_cast<char*>(ctl_) + kHeaderBytes, sizeof(Desc) * kMaxObjects, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(fr.data(), static_cast<char*>(ctl_) + h.frame_off, 8 * num_pages_, cudaMemcpyDeviceToHost));
        pybind11::dict r;
        r["epoch"] = h.epoch, r["errors"] = h.errors, r["not_mapped"] = h.not_mapped, r["free_count"] = h.free_count;
        r["donor_count"] = h.donor_count, r["lend_first"] = h.lend_first, r["lend_count"] = h.lend_count;
        r["claim_next"] = h.claim_next, r["num_claims"] = h.num_claims, r["host_free"] = h.host_free;
        pybind11::list claims;
        for (int i = 0; i < h.num_claims; ++ i) claims.append(pybind11::make_tuple(h.claims[i][0], h.claims[i][1], h.claims[i][2]));
        r["claims"] = claims;
        pybind11::list objs;
        for (size_t i = 0; i < specs_.size(); ++ i) {
            pybind11::dict o;
            o["name"] = specs_[i].name, o["state"] = ds[i].state, o["num_tiles"] = ds[i].num_tiles, o["pages_out"] = ds[i].pages_out;
            o["holes"] = ds[i].holes, o["keep_place"] = ds[i].keep_place;
            int owned = 0, held = 0;
            for (int64_t pg = 0; pg < num_pages_; ++ pg) {
                owned += f_owner(fr[pg]) == i and f_state(fr[pg]) != kFree and f_state(fr[pg]) != kLent;
                held += f_holder(fr[pg]) == i and (f_state(fr[pg]) == kOwned or f_state(fr[pg]) == kLeased or f_state(fr[pg]) == kPinned or f_state(fr[pg]) == kMoving);
            }
            o["pages_owned"] = owned, o["pages_held"] = held;
            objs.append(o);
        }
        r["objects"] = objs;
        pybind11::list states(7);
        std::vector<int> cnt(7, 0);
        for (auto f : fr) cnt[f_state(f)]++;
        for (int i = 0; i < 7; ++ i) states[i] = cnt[i];
        r["frame_states"] = states;
        return r;
    }
    // header fields kernels outside this extension read (DeepGEMM RowPull, Triton kernels)
    torch::Tensor peer_pages_tensor() const {
        return torch::from_blob(static_cast<char*>(ctl_) + offsetof(Header, peer_pages), {64}, torch::TensorOptions().dtype(torch::kLong).device(torch::kCUDA, device_));
    }
    int64_t peer_pages_ptr() const { return reinterpret_cast<int64_t>(static_cast<char*>(ctl_) + offsetof(Header, peer_pages)); }
    int64_t epoch_ptr() const { return reinterpret_cast<int64_t>(static_cast<char*>(ctl_) + offsetof(Header, epoch)); }
    int64_t bytes_first_page(int o) const { return ds_.at(o).first_page; }
    int64_t num_pages() const { return num_pages_; }
    int64_t page_bytes() const { return page_bytes_; }
    int64_t pages_ptr() const { return reinterpret_cast<int64_t>(pages_); }
    int64_t ctl_ptr() const { return reinterpret_cast<int64_t>(ctl_); }
    torch::Tensor layout() const { return layout_; }

private:
    int64_t num_pages_, page_bytes_;
    int rank_, world_, device_ = 0;
    int64_t host_pages_;
    char* pages_ = nullptr;
    void* alloc_ = nullptr;
    void* ctl_ = nullptr;
    void* host_ = nullptr;
    bool sealed_ = false;
    Header h_{};
    std::vector<Desc> ds_;
    std::vector<ObjSpec> specs_;
    std::vector<void*> opened_;
    uint64_t peer_pages_[64] = {};
    torch::Tensor layout_;
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    namespace py = pybind11;
    py::class_<TTPool>(m, "TTPool")
        .def(py::init<int64_t, int64_t, int, int, int64_t, int64_t>(), py::arg("num_pages"), py::arg("page_bytes") = 2 << 20,
             py::arg("rank") = 0, py::arg("world") = 1, py::arg("host_pages") = 0, py::arg("pages_ptr") = 0)
        .def("add_rows", &TTPool::add_rows, py::arg("name"), py::arg("row_bytes"), py::arg("tile_rows"), py::arg("max_tiles"), py::arg("alias") = -1)
        .def("add_bytes", &TTPool::add_bytes, py::arg("name"), py::arg("nbytes"), py::arg("pinned") = true)
        .def("seal", &TTPool::seal, py::arg("copy_cap") = 4096)
        .def("ipc_handles", &TTPool::ipc_handles)
        .def("open_peers", &TTPool::open_peers, py::arg("pages_handles"), py::arg("ctl_handles"), py::arg("pages_ptrs") = std::vector<int64_t>{})
        .def("begin_epoch", &TTPool::begin_epoch)
        .def("acquire", &TTPool::acquire)
        .def("release", &TTPool::release, py::arg("id"), py::arg("keep_place"))
        .def("park", &TTPool::park)
        .def("handover", &TTPool::handover)
        .def("place", &TTPool::place, py::arg("id"), py::arg("n") = 0, py::arg("n_dev") = py::none(), py::arg("take_from") = 0xFFFFFFFD)
        .def("map_tiles", &TTPool::map_tiles, py::arg("id"), py::arg("tiles"), py::arg("k_dev") = py::none(), py::arg("take_from") = 0xFFFFFFFD)
        .def("unmap_tiles", &TTPool::unmap_tiles, py::arg("id"), py::arg("tiles"), py::arg("k_dev") = py::none())
        .def("lend", &TTPool::lend, py::arg("max_pages") = 0, py::arg("max_dev") = py::none())
        .def("borrow", &TTPool::borrow, py::arg("id"), py::arg("first") = 0, py::arg("first_dev") = py::none(), py::arg("n") = 0, py::arg("n_dev") = py::none())
        .def("wait_state", &TTPool::wait_state)
        .def("clear_errors", &TTPool::clear_errors)
        .def_static("op_times", []() { int n = 0; CK(cudaMemcpyFromSymbol(&n, g_tn, 4)); std::vector<uint64_t> v(n); if (n) CK(cudaMemcpyFromSymbol(v.data(), g_tt, 8 * n)); int z = 0; CK(cudaMemcpyToSymbol(g_tn, &z, 4)); return v; })
        .def("run", &TTPool::run, py::arg("prog"), py::arg("vals") = py::none(), py::arg("tiles") = py::none())
        .def("evict", &TTPool::evict, py::arg("id"), py::arg("tiles"), py::arg("split") = 8)
        .def("prefetch", &TTPool::prefetch, py::arg("id"), py::arg("tiles"), py::arg("take_from") = 0xFFFFFFFD, py::arg("split") = 8)
        .def("tile_map", &TTPool::tile_map)
        .def("rev_map", &TTPool::rev_map)
        .def("ctl_tensor", &TTPool::ctl_tensor)
        .def("frames", &TTPool::frames)
        .def("pages_view", &TTPool::pages_view)
        .def("bytes_tensor", &TTPool::bytes_tensor)
        .def("gather", &TTPool::gather)
        .def("scatter", &TTPool::scatter)
        .def("stats", &TTPool::stats)
        .def_static("gather_dense", &TTPool::gather_dense)
        .def("gather_tiles", &TTPool::gather_tiles, py::arg("id"), py::arg("idx"), py::arg("through_map") = true)
        .def("num_pages", &TTPool::num_pages)
        .def("peer_pages_tensor", &TTPool::peer_pages_tensor)
        .def("peer_pages_ptr", &TTPool::peer_pages_ptr)
        .def("epoch_ptr", &TTPool::epoch_ptr)
        .def("bytes_first_page", &TTPool::bytes_first_page)
        .def("page_bytes", &TTPool::page_bytes)
        .def("pages_ptr", &TTPool::pages_ptr)
        .def("ctl_ptr", &TTPool::ctl_ptr)
        .def("layout", &TTPool::layout);
    m.attr("SRC_FREE") = kSrcFree;
    m.attr("SRC_DONORS") = kSrcDonors;
    m.attr("SRC_END") = kSrcEnd;
    m.attr("SRC_PEER") = kSrcPeer;
    m.def("sources", [](std::vector<int64_t> s) {
        uint32_t v = 0xFFFFFFFFu;
        for (size_t i = 0; i < s.size() and i < 4; ++ i) v = (v & ~(0xFFu << (8 * i))) | (static_cast<uint32_t>(s[i]) << (8 * i));
        return static_cast<int64_t>(v);
    });
}
