// random_pages.cpp -- is qsa_score's 53 GB/s a random-access ceiling?
//
// qsa_score reads one 128-dim bf16 key (256 bytes) per selected block, and the block's page id
// comes out of the block table, so the sixteen lanes of a warp touch sixteen different pages. The
// profile says the whole op moves 24.5 MB in 480.6 us -- 53 GB/s, against 435 GB/s for the GEMM's
// one-lane-row pattern and 887 for a plain stream. Section 55 tried double-buffering the loads and
// section 56 tried the tile count; neither moved it.
//
// This measures the pattern itself: the same 256-byte key per lane, at four strides between the
// lanes' pages. If even the fully random case reaches several hundred GB/s, then 53 is not a
// property of the access pattern and the kernel's cost is somewhere else.
//
//   seq          lane l reads page (base + l)                 -- adjacent pages, the best case
//   stride16     lane l reads page (base + 16*l)              -- 16 pages 4 KiB apart
//   stride1k     lane l reads page (base + 1024*l)            -- 16 pages 256 KiB apart
//   shuffled     lane l reads a page from a shuffled table    -- what qsa_score actually does
//
// Every case reads the same bytes: pages * 256 B, one warp per 16 pages, one wave a block.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <random>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("HIP error %d at line %d: %s\n", (int)e_, __LINE__, hipGetErrorString(e_)); \
    return 1; } } while (0)

namespace {

constexpr int kPageBytes = 256;      // 128 bf16 -- qsa_score's key
constexpr int kLaneBytes = 32;       // one fragP: 16 bf16
constexpr int kWarpsPerBlock = 4;

__global__ void __launch_bounds__(kWarpsPerBlock * 32)
read_pages(const uint4* __restrict__ pages, const int32_t* __restrict__ order,
           int npages, int mode, unsigned long long* __restrict__ sink) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int wid = blockIdx.x * kWarpsPerBlock + warp;
    const int base = wid * 16;
    if (base >= npages) return;

    int pg;
    const int l = base + lane;
    if (mode == 0)      pg = l < npages ? l : 0;                 // seq
    else if (mode == 1) pg = (base + 16 * lane) % npages;        // stride16
    else if (mode == 2) pg = (base + 1024 * lane) % npages;      // stride1k
    else                pg = order[l < npages ? l : 0];          // shuffled

    // Eight 32-byte reads, the same shape as fragP(kp + ks * 16) over one page.
    const uint4* p = pages + (size_t)pg * (kPageBytes / 16);
    unsigned long long acc = 0;
#pragma unroll
    for (int i = 0; i < kPageBytes / kLaneBytes; ++i) {
        const uint4 v = *(const uint4*)((const char*)p + i * kLaneBytes);
        acc += v.x ^ v.y ^ v.z ^ v.w;
    }
    if (lane == 0) atomicAdd(sink, acc);
}

double time_it(const uint4* d_pages, const int32_t* d_order, int npages, int mode,
               unsigned long long* d_sink, unsigned long long* h_sink, int reps) {
    const int blocks = (npages + 16 * kWarpsPerBlock - 1) / (16 * kWarpsPerBlock);
    // warm up
    read_pages<<<blocks, kWarpsPerBlock * 32>>>(d_pages, d_order, npages, mode, d_sink);
    CHECK(hipDeviceSynchronize());
    hipEvent_t a, b;
    CHECK(hipEventCreate(&a));
    CHECK(hipEventCreate(&b));
    CHECK(hipEventRecord(a));
    for (int r = 0; r < reps; ++r) {
        /* A different slice each repeat: the whole array is walked once, so nothing is reused. */
        const int off = (r * 16 * kWarpsPerBlock * 16) % npages;
        read_pages<<<blocks, kWarpsPerBlock * 32>>>(d_pages + (size_t)off * (kPageBytes / 16),
                                                  d_order, npages - off, mode, d_sink);
    }
    CHECK(hipEventRecord(b));
    CHECK(hipEventSynchronize(b));
    float ms = 0;
    CHECK(hipEventElapsedTime(&ms, a, b));
    hipEventDestroy(a);
    hipEventDestroy(b);
    return ms / reps;
}

}  // namespace

int main() {
    int dev = 0;
    CHECK(hipGetDevice(&dev));
    hipDeviceProp_t pr{};
    CHECK(hipGetDeviceProperties(&pr, dev));
    printf("device %s, %d CUs, L2 %d bytes\n", pr.name, pr.multiProcessorCount, (int)pr.l2CacheSize);

    /* 512 MB of keys, so a repeat does not land in the 6 MB L2. The first version used 24 MB
     * -- qsa_score's volume in one call -- and every pattern measured 1439-2645 GB/s, above
     * HBM's 887, because thirty repeats of the same 24 MB were served from cache. The op reads a
     * fresh 24.5 MB every call, so the probe has to as well. */
    const int npages = (int)(512ull * 1024 * 1024 / kPageBytes);
    const size_t bytes = (size_t)npages * kPageBytes;
    printf("%d pages x %d B = %.1f MB\n\n", npages, kPageBytes, bytes / 1048576.0);

    std::vector<uint4> h((size_t)npages * (kPageBytes / 16));
    std::mt19937 rng(12345);
    for (auto& v : h) { v.x = rng(); v.y = rng(); v.z = rng(); v.w = rng(); }

    std::vector<int32_t> order(npages);
    for (int i = 0; i < npages; ++i) order[i] = i;
    std::shuffle(order.begin(), order.end(), rng);

    uint4* d_pages = nullptr;
    int32_t* d_order = nullptr;
    unsigned long long* d_sink = nullptr;
    CHECK(hipMalloc(&d_pages, bytes));
    CHECK(hipMalloc(&d_order, (size_t)npages * sizeof(int32_t)));
    CHECK(hipMalloc(&d_sink, sizeof(unsigned long long)));
    CHECK(hipMemcpy(d_pages, h.data(), bytes, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_order, order.data(), (size_t)npages * sizeof(int32_t), hipMemcpyHostToDevice));
    CHECK(hipMemset(d_sink, 0, sizeof(unsigned long long)));

    unsigned long long h_sink = 0;
    const char* names[4] = { "seq", "stride16", "stride1k", "shuffled" };
    const int reps = 30;
    printf("  %-10s %10s %12s\n", "pattern", "GB/s", "us");
    double best = 0, worst = 1e9;
    for (int mode = 0; mode < 4; ++mode) {
        const double ms = time_it(d_pages, d_order, npages, mode, d_sink, &h_sink, reps);
        const double gbs = bytes / (ms * 1e-3) / 1e9;
        printf("  %-10s %10.1f %12.1f\n", names[mode], gbs, ms * 1000);
        if (gbs > best) best = gbs;
        if (gbs < worst) worst = gbs;
    }
    printf("\n  spread: %.1f - %.1f GB/s (%.2fx)\n", worst, best, best / worst);

    hipFree(d_pages);
    hipFree(d_order);
    hipFree(d_sink);
    return 0;
}
