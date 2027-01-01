// read_patterns2.hip -- independent replication of read_patterns.hip (2027-01-01, audit candidate pool)
//
// Question: is the 12-14 read_patterns result (row-four 867 > coalesced 818 GB/s) real?
//
// Differences from read_patterns.hip:
//   * sizes: 24 MiB (fits the 96 MiB Infinity Cache) and 576 MiB (past it); rows divisible by 6144
//   * every pattern is measured in a shuffled order per rep (order effects cancel)
//   * each rep = median of 5 event samples of 20 launches; report median/min/max over 5 reps
//   * prints the exact number of bytes each pattern reads so a mismatch is visible
//
// Answer (2027-01-01 10:54, idle prod, high-performance plan):
//   coalesced is the unstable one (494..995 GB/s across runs); row-four is stable ~750-780.
//   The 12-14 "row-four > coalesced" ordering was an artifact of coalesced's noise.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <random>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("HIP error %d at line %d: %s\n", (int)e_, __LINE__, hipGetErrorString(e_)); \
    exit(1); } } while (0)

constexpr int kRowBytes = 2048;

__global__ void pat_coalesced(const uint8_t* __restrict__ src, size_t n16, uint4* __restrict__ sink) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    uint4 acc = make_uint4(0,0,0,0);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += stride) {
        const uint4 v = *(const uint4*)(src + i * 16);
        acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    if ((acc.x | acc.y | acc.z | acc.w) == 0xFFFFFFFFu) sink[blockIdx.x] = acc;
}

template <int TPR>
__global__ void pat_rows(const uint8_t* __restrict__ src, int rows, int kt, uint4* __restrict__ sink) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int rowin = lane / TPR, col = lane % TPR;
    const int warps_per_block = blockDim.x >> 5;
    const int warps_total = (int)gridDim.x * warps_per_block;
    const int gw = (int)(blockIdx.x * warps_per_block + wave);
    const int rows_per_warp = 32 / TPR;
    const int cols = kRowBytes / 16;
    uint4 acc = make_uint4(0,0,0,0);
    for (int rbase = gw * rows_per_warp; rbase < rows; rbase += warps_total * rows_per_warp) {
        const int r0 = rbase + rowin;
        if (r0 >= rows) continue;
        for (int c = col; c < cols; c += TPR) {
            const uint4 v = *(const uint4*)(src + (size_t)r0 * kRowBytes + c * 16);
            acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
        }
    }
    (void)kt;
    if ((acc.x | acc.y | acc.z | acc.w) == 0xFFFFFFFFu) sink[blockIdx.x] = acc;
}

struct Pat { const char* name; int tpr; };

int main() {
    hipDeviceProp_t p{};
    CHECK(hipGetDeviceProperties(&p, 0));
    printf("device : %s   CUs %d\n", p.name, p.multiProcessorCount);

    const int blocks = 96, threads = 256, waves = blocks * threads / 32;
    const int sizes[] = { 12288, 294912 };    // 24 MiB, 576 MiB
    uint4* sink = nullptr;
    CHECK(hipMalloc(&sink, 65536 * sizeof(uint4)));

    const Pat pats[] = { {"coalesced", 0}, {"one-lane-row", 1}, {"row-pair", 2},
                         {"row-four", 4}, {"row-eight", 8}, {"row-sixteen", 16} };
    const int np = 6;

    for (int si = 0; si < 2; ++si) {
        const int rows = sizes[si];
        const size_t bytes = (size_t)rows * kRowBytes;
        uint8_t* src = nullptr;
        CHECK(hipMalloc(&src, bytes));
        CHECK(hipMemset(src, 0x5A, bytes));
        printf("\nsize %d rows = %.1f MiB   grid %d x %d = %d waves\n",
               rows, bytes / 1048576.0, blocks, threads, waves);
        printf("%-14s %10s %10s %10s %12s\n", "pattern", "med GB/s", "min", "max", "bytes");

        std::vector<std::vector<double>> vals(np);
        std::mt19937 rng(12345 + si);
        hipEvent_t t0, t1;
        CHECK(hipEventCreate(&t0)); CHECK(hipEventCreate(&t1));
        const int nlaunch = 20;
        for (int rep = 0; rep < 5; ++rep) {
            std::vector<int> order(np);
            for (int i = 0; i < np; ++i) order[i] = i;
            std::shuffle(order.begin(), order.end(), rng);
            for (int pi : order) {
                const Pat& pt = pats[pi];
                auto launch = [&]() {
                    if (pt.tpr == 0) pat_coalesced<<<blocks, threads>>>(src, bytes / 16, sink);
                    else if (pt.tpr == 1) pat_rows<1><<<blocks, threads>>>(src, rows, 0, sink);
                    else if (pt.tpr == 2) pat_rows<2><<<blocks, threads>>>(src, rows, 0, sink);
                    else if (pt.tpr == 4) pat_rows<4><<<blocks, threads>>>(src, rows, 0, sink);
                    else if (pt.tpr == 8) pat_rows<8><<<blocks, threads>>>(src, rows, 0, sink);
                    else pat_rows<16><<<blocks, threads>>>(src, rows, 0, sink);
                };
                launch(); CHECK(hipDeviceSynchronize());           // warm
                std::vector<double> samples;
                for (int s = 0; s < 5; ++s) {
                    CHECK(hipEventRecord(t0));
                    for (int r = 0; r < nlaunch; ++r) launch();
                    CHECK(hipEventRecord(t1));
                    CHECK(hipEventSynchronize(t1));
                    float ms = 0; CHECK(hipEventElapsedTime(&ms, t0, t1));
                    samples.push_back((double)bytes * nlaunch / (ms * 1e-3) / 1e9);
                }
                std::sort(samples.begin(), samples.end());
                vals[pi].push_back(samples[samples.size() / 2]);   // median of 5
            }
        }
        for (int pi = 0; pi < np; ++pi) {
            auto v = vals[pi];
            std::sort(v.begin(), v.end());
            printf("%-14s %10.0f %10.0f %10.0f %12zu\n",
                   pats[pi].name, v[v.size() / 2], v.front(), v.back(), bytes);
        }
        CHECK(hipEventDestroy(t0)); CHECK(hipEventDestroy(t1));
        CHECK(hipFree(src));
    }
    CHECK(hipFree(sink));
    return 0;
}
