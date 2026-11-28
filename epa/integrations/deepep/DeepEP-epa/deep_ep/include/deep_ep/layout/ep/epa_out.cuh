#pragma once

// Page-ring helpers of epa::Arena with GPU-scope ordering, for rings that only one GPU
// touches (the receive arena's page manager, layout/ep/epa.cuh). recv_x pages are not here:
// they are the EPArena segment's (layout/ep/epa_seg.cuh, epa/segment.cuh).
#include <epa/arena.cuh>

namespace deep_ep::layout {

// The output arena is used by one GPU only, so its ring needs GPU-scope ordering, not the
// system scope epa::Arena uses for peers (a system-scope release costs ~1.5 us, and the first
// one on an SM after launch far more). Same ring protocol as epa::Arena.
#if defined(__CUDACC__)
namespace epa_out {
template <typename T> using dev_ref = cuda::atomic_ref<T, cuda::thread_scope_device>;

// Return the n pages of `pages` with ticket t0 = tail fetch-add (by one thread); slots i of
// [0, n) filled by any thread.
__device__ __forceinline__ void give_slot(const epa::Arena& a, unsigned long long t0, int i, int page) {
    const unsigned long long t = t0 + i;
    dev_ref<unsigned long long> s(a.seq()[t % a.num_pages]);
    while ((s.load(cuda::memory_order_acquire) >> epa::Arena::kIdBits) != epa::Arena::seq_of(t)) __nanosleep(20);
    s.store(((t + 1) << epa::Arena::kIdBits) | static_cast<unsigned>(page), cuda::memory_order_release);
}
// n pages or -1 (one thread).
// floor: pages that must stay free (peer spill keeps them for receive-page growth).
__device__ __forceinline__ long long try_take(const epa::Arena& a, int n, int floor = 0) {
    dev_ref<int> f(a.meta()->free_pages);
    int cur = f.load(cuda::memory_order_relaxed);
    while (cur >= n + floor and not f.compare_exchange_weak(cur, cur - n, cuda::memory_order_relaxed)) {}
    if (cur < n + floor)
        return -1;
    return static_cast<long long>(dev_ref<unsigned long long>(a.meta()->head).fetch_add(n, cuda::memory_order_relaxed));
}
__device__ __forceinline__ int page_at(const epa::Arena& a, unsigned long long ticket, int i) {
    const unsigned long long t = ticket + i;
    dev_ref<unsigned long long> s(a.seq()[t % a.num_pages]);
    unsigned long long w;
    while (((w = s.load(cuda::memory_order_acquire)) >> epa::Arena::kIdBits) != epa::Arena::seq_of(t + 1)) __nanosleep(20);
    s.store((t + a.num_pages) << epa::Arena::kIdBits, cuda::memory_order_release);
    return static_cast<int>(w & ((1u << epa::Arena::kIdBits) - 1));
}
}  // namespace epa_out
#endif

}  // namespace deep_ep::layout
