// dual_stream.hip -- does concurrency add, for the shapes the decode step runs?
//
// Sections 216-219 closed every single-kernel lever: the decode step's ~18.5 ms is ~800 serial
// kernels each running at 20-60% of its own ceiling (ssm_inz's one-lane-row read at 311 GB/s
// against the pattern's 553 against the streaming 887). The last surviving software route is
// device-side concurrency: issue independent chains on parallel streams so one kernel's idle
// bandwidth overlaps another's. One question before touching the scheduler:
//
//   do two low-utilisation kernels RUN TOGETHER better than SEQUENTIALLY?
//
// Controls that make the answer interpretable:
//   (i)  a SINGLE kernel over both buffers with DOUBLE the waves (192 blocks) -- separates
//        "two streams" from "twice the waves";
//   (ii) a bandwidth-bound pair (rows16 ~903 alone) concurrent -- expected to add to ~the
//        887-914 streaming ceiling and no further; if even that fails, streams are pointless.
//
// Patterns and geometry are read_patterns.hip's exactly: kRows 12288, kRowBytes 2048,
// 96 blocks x 256 threads = 768 waves a launch, one 24 MiB buffer an ssm_inz-scale weight read.

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <functional>
#include <chrono>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("HIP error %d at line %d: %s\n", (int)e_, __LINE__, hipGetErrorString(e_)); \
    return 1; } } while (0)

constexpr int kRows     = 12288;
constexpr int kK        = 2048;
constexpr int kRowBytes = kK;
constexpr size_t kBytes = (size_t)kRows * kRowBytes;   // 24.0 MiB
constexpr int kBlocks   = 96;
constexpr int kThreads  = 256;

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
__global__ void pat_rows(const uint8_t* __restrict__ src, int rows, uint4* __restrict__ sink) {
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
    if ((acc.x | acc.y | acc.z | acc.w) == 0xFFFFFFFFu) sink[blockIdx.x] = acc;
}

/* Control (i): ONE launch, 192 blocks, blocks 0-95 read buffer a and 96-191 read buffer b --
 * the same total wave count (1536) as two concurrent 96-block kernels, one stream, one launch. */
template <int TPR>
__global__ void pat_rows_2buf(const uint8_t* __restrict__ a, const uint8_t* __restrict__ b,
                              int rows, uint4* __restrict__ sink) {
    const uint8_t* const src = blockIdx.x < kBlocks ? a : b;
    const unsigned bx = blockIdx.x % (unsigned)kBlocks;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int rowin = lane / TPR, col = lane % TPR;
    const int warps_per_block = blockDim.x >> 5;
    const int warps_total = kBlocks * warps_per_block;
    const int gw = (int)(bx * warps_per_block + wave);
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
    if ((acc.x | acc.y | acc.z | acc.w) == 0xFFFFFFFFu) sink[bx] = acc;
}

static uint8_t *g_a = nullptr, *g_b = nullptr;
static uint4*   g_sink = nullptr;
static hipStream_t s0, s1;


/* Host wall clock timing with full device syncs on both ends -- cross-stream events cost
 * hundreds of us on this driver (measured: they dominated the first version of this probe),
 * so the only honest span here is sync -> launches -> sync. */
static double wall_pair(const std::function<void()>& fa, const std::function<void()>& fb,
                        bool parallel) {
    double best = 1e9;
    for (int r = 0; r < 12; ++r) {
        hipDeviceSynchronize();
        auto t0 = std::chrono::steady_clock::now();
        if (parallel) {
            fa(); fb();
            hipStreamSynchronize(s0); hipStreamSynchronize(s1);
        } else {
            fa(); fb();
            hipDeviceSynchronize();
        }
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (r >= 2 && ms < best) best = ms;          // warm 2, report the MIN of 10 (no contention)
    }
    return best;
}
static double wall_one(const std::function<void()>& fa) {
    double best = 1e9;
    for (int r = 0; r < 12; ++r) {
        hipDeviceSynchronize();
        auto t0 = std::chrono::steady_clock::now();
        fa();
        hipDeviceSynchronize();
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (r >= 2 && ms < best) best = ms;
    }
    return best;
}

int main() {
    CHECK(hipInit(0));
    hipDeviceProp_t prop{};
    CHECK(hipGetDeviceProperties(&prop, 0));
    printf("device : %s   CUs %d\n", prop.name, prop.multiProcessorCount);
    printf("buffer : 2 x %.1f MiB (N=%d K=%d); a launch = %d blocks x %d = 768 waves\n\n",
           kBytes / 1048576.0, kRows, kK, kBlocks, kThreads);

    CHECK(hipMalloc(&g_a, kBytes));
    CHECK(hipMalloc(&g_b, kBytes));
    CHECK(hipMemset(g_a, 0x5A, kBytes));
    CHECK(hipMemset(g_b, 0xA5, kBytes));
    CHECK(hipMalloc(&g_sink, 192 * sizeof(uint4)));
    CHECK(hipStreamCreate(&s0));
    CHECK(hipStreamCreateWithFlags(&s1, hipStreamNonBlocking));
    hipEventDestroy(evA0);

    const double mb = kBytes / 1e6, mb2 = 2.0 * mb;
    double ms;

    ms = wall_one([&]{ pat_rows<1><<<dim3(kBlocks), dim3(kThreads), 0, s0>>>(g_a, kRows, g_sink); });
    printf("  rows1 alone                        %8.3f ms  %5.0f GB/s  (pattern ceiling ~553)\n",
           ms, mb / ms);

    ms = wall_one([&]{ pat_coalesced<<<dim3(kBlocks), dim3(kThreads), 0, s0>>>(g_a, (size_t)kBytes/16, g_sink); });
    printf("  coalesced alone                    %8.3f ms  %5.0f GB/s\n", ms, mb / ms);

    ms = wall_pair([&]{ pat_rows<1><<<dim3(kBlocks), dim3(kThreads), 0, s0>>>(g_a, kRows, g_sink); },
                 [&]{ pat_rows<1><<<dim3(kBlocks), dim3(kThreads), 0, s0>>>(g_b, kRows, g_sink); },
                 false);
    printf("  rows1 x2 SEQUENTIAL                %8.3f ms  %5.0f GB/s  <- today's engine\n",
           ms, mb2 / ms);

    ms = wall_pair([&]{ pat_rows<1><<<dim3(kBlocks), dim3(kThreads), 0, s0>>>(g_a, kRows, g_sink); },
                 [&]{ pat_rows<1><<<dim3(kBlocks), dim3(kThreads), 0, s1>>>(g_b, kRows, g_sink); },
                 true);
    printf("  rows1 x2 CONCURRENT                %8.3f ms  %5.0f GB/s  <- the hypothesis\n",
           ms, mb2 / ms);

    ms = wall_one([&]{ pat_rows_2buf<1><<<dim3(2*kBlocks), dim3(kThreads), 0, s0>>>(g_a, g_b, kRows, g_sink); });
    printf("  rows1 x2 ONE KERNEL 192 blocks     %8.3f ms  %5.0f GB/s  <- control (i): waves\n",
           ms, mb2 / ms);

    ms = wall_pair([&]{ pat_coalesced<<<dim3(kBlocks), dim3(kThreads), 0, s0>>>(g_a, (size_t)kBytes/16, g_sink); },
                 [&]{ pat_rows<1><<<dim3(kBlocks), dim3(kThreads), 0, s1>>>(g_b, kRows, g_sink); },
                 true);
    printf("  coalesced || rows1 CONCURRENT      %8.3f ms  %5.0f GB/s  <- the engine mix\n",
           ms, mb2 / ms);

    ms = wall_pair([&]{ pat_rows<16><<<dim3(kBlocks), dim3(kThreads), 0, s0>>>(g_a, kRows, g_sink); },
                 [&]{ pat_rows<16><<<dim3(kBlocks), dim3(kThreads), 0, s1>>>(g_b, kRows, g_sink); },
                 true);
    printf("  rows16 x2 CONCURRENT               %8.3f ms  %5.0f GB/s  <- control (ii): bw pair\n",
           ms, mb2 / ms);

    CHECK(hipGetLastError());
    hipStreamDestroy(s0); hipStreamDestroy(s1);
    CHECK(hipFree(g_a)); CHECK(hipFree(g_b)); CHECK(hipFree(g_sink));
    return 0;
}
