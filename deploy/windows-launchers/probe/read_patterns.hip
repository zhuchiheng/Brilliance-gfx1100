// read_patterns.cpp -- does the GEMM's weight-read pattern actually cost bandwidth?
//
// The engine's int8 GEMM at decode reads its weight one lane a row: lane r reads 16 bytes at
// B + n0*b_rb + kt + k, so a warp's 32 lanes touch 16 rows b_rb = 2048 bytes apart and use 16 of
// each 64-byte line. A plain streaming read of the same volume reaches 887 GB/s on this card
// (hbm_peak). The GEMM reaches 170. If the pattern is the reason, this measures the gap directly.
//
// Four patterns over the same bytes and the same grid:
//   coalesced     thread i reads src[i]                     -- the 887 GB/s reference
//   one-lane-row  the GEMM's: lane r takes row r, 16 B each -- 16 lines a warp, 25% of each
//   row-pair      two lanes a row, 16 B each                -- 8 lines a warp, 50% of each
//   row-eight     eight lanes a row, 16 B each              -- 4 lines a warp, 100% of each
//
// The last is what staging through LDS is supposed to buy. If row-eight does not reach the
// coalesced figure, then the pattern is not what limits the GEMM and the staging work was aimed at
// the wrong thing.

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <string>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("HIP error %d at line %d: %s\n", (int)e_, __LINE__, hipGetErrorString(e_)); \
    return 1; } } while (0)

constexpr int kRows = 12288;      // the ssm_inz weight's row count
constexpr int kK    = 2048;       // and its K
constexpr int kRowBytes = kK;     // int8 codes: one byte an element

// thread i reads a flat slice: 16 B each, consecutive threads consecutive addresses.
__global__ void pat_coalesced(const uint8_t* __restrict__ src, size_t n16, uint4* __restrict__ sink) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    uint4 acc = make_uint4(0,0,0,0);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += stride) {
        const uint4 v = *(const uint4*)(src + i * 16);
        acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    if ((acc.x | acc.y | acc.z | acc.w) == 0xFFFFFFFFu) sink[blockIdx.x] = acc;
}

// `tpr` lanes share a row, each taking 16 B; consecutive lane groups walk consecutive rows, so a
// warp covers 32/tpr rows of tpr*16 contiguous bytes. tpr 1 is the GEMM's own pattern.
template <int TPR>
__global__ void pat_rows(const uint8_t* __restrict__ src, int rows, int kt, uint4* __restrict__ sink) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int rowin = lane / TPR, col = lane % TPR;         // this lane's row within the warp's set
    const int warps_per_block = blockDim.x >> 5;
    const int warps_total = (int)gridDim.x * warps_per_block;
    const int gw = (int)(blockIdx.x * warps_per_block + wave);
    const int rows_per_warp = 32 / TPR;
    const int cols = kRowBytes / 16;                        // 16-byte units a row
    uint4 acc = make_uint4(0,0,0,0);
    /* Every warp walks the whole row set in strides, so the bytes read do not depend on TPR. */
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

static uint8_t* g_src = nullptr;
static uint4*   g_sink = nullptr;
static const size_t kBytes = (size_t)kRows * kRowBytes;

template <class F>
static double time_it(F launch, double* ms_out) {
    hipEvent_t t0, t1;
    hipEventCreate(&t0); hipEventCreate(&t1);
    launch();                                   // warm
    hipDeviceSynchronize();
    hipEventRecord(t0);
    for (int r = 0; r < 10; ++r) launch();
    hipEventRecord(t1);
    hipEventSynchronize(t1);
    float ms = 0;
    hipEventElapsedTime(&ms, t0, t1);
    *ms_out = ms;
    hipEventDestroy(t0); hipEventDestroy(t1);
    return (double)kBytes * 10.0 / (ms * 1e-3) / 1e9;
}

int main() {
    hipDeviceProp_t p{};
    CHECK(hipGetDeviceProperties(&p, 0));
    printf("device : %s   CUs %d\n", p.name, p.multiProcessorCount);
    printf("buffer : %.1f MiB  (N=%d K=%d, the ssm_inz shape)\n", kBytes / 1048576.0, kRows, kK);
    CHECK(hipMalloc(&g_src, kBytes));
    CHECK(hipMemset(g_src, 0x5A, kBytes));
    CHECK(hipMalloc(&g_sink, 65536 * sizeof(uint4)));

    // 96 blocks x 256 = 768 waves, the GEMM's own wave count at this shape.
    const int blocks = 96, threads = 256;
    printf("grid   : %d blocks x %d = %d waves\n\n", blocks, threads, blocks * threads / 32);

    printf("%-16s %10s %10s\n", "pattern", "GB/s", "lines/warp");
    double ms = 0;

    double g = time_it([&]{ pat_coalesced<<<blocks, threads>>>(g_src, kBytes / 16, g_sink); }, &ms);
    printf("%-16s %10.0f %10s\n", "coalesced", g, "8 full");

    g = time_it([&]{ pat_rows<1><<<blocks, threads>>>(g_src, kRows, 0, g_sink); }, &ms);
    printf("%-16s %10.0f %10s\n", "one-lane-row", g, "16 at 25%");

    g = time_it([&]{ pat_rows<2><<<blocks, threads>>>(g_src, kRows, 0, g_sink); }, &ms);
    printf("%-16s %10.0f %10s\n", "row-pair", g, "8 at 50%");

    g = time_it([&]{ pat_rows<4><<<blocks, threads>>>(g_src, kRows, 0, g_sink); }, &ms);
    printf("%-16s %10.0f %10s\n", "row-four", g, "8 at 50%");

    g = time_it([&]{ pat_rows<8><<<blocks, threads>>>(g_src, kRows, 0, g_sink); }, &ms);
    printf("%-16s %10.0f %10s\n", "row-eight", g, "4 full");

    g = time_it([&]{ pat_rows<16><<<blocks, threads>>>(g_src, kRows, 0, g_sink); }, &ms);
    printf("%-16s %10.0f %10s\n", "row-sixteen", g, "2 full");

    printf("\n=== reference\n");
    printf("  pure streaming read, 1 GiB      887-914 GB/s  (hbm_peak)\n");
    printf("  engine's int8 GEMM at this shape     170 GB/s\n");

    hipFree(g_src); hipFree(g_sink);
    return 0;
}
