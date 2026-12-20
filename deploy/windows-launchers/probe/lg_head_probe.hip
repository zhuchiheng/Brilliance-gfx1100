// lg_head_probe.hip -- does the logits head's 2080-byte row pitch cost bandwidth?
//
// The stored i8 lm_head row is K=2048 codes + 16 bf16 scales + pad = 2080 B (r3d_i8lm_row_bytes),
// which is 16-aligned but not 256-aligned. logits_kernel reads it the row-eight way (8 lanes share
// a row, 16 B each, so a wave covers 4 rows in 128 B segments). If row start misalignment is what
// keeps logits_gemm at ~528 GB/s (profile: 963 us a call over 508 MB), a padded pitch should show
// it in the pure-read pattern here before anyone touches the kernel.
//
// Patterns over one buffer of 248320 rows:
//   coalesced            flat 16 B/thread            -- full-bandwidth reference
//   row-eight @ STRIDE   the kernel's own lane map   -- for each stride in {2048, 2080, 2112, 2304}
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("HIP error %d at line %d: %s\n", (int)e_, __LINE__, hipGetErrorString(e_)); \
    return 1; } } while (0)

constexpr int kRows = 248320;                       // the production vocab
constexpr int kMaxStride = 2304;                    // widest pitched layout we time
static uint8_t* g_src = nullptr;
static uint4*   g_sink = nullptr;

// thread i reads a flat 16 B slice, consecutive threads consecutive addresses.
__global__ void pat_coalesced(const uint8_t* __restrict__ src, size_t n16, uint4* __restrict__ sink) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    uint4 acc = make_uint4(0, 0, 0, 0);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += stride) {
        const uint4 v = *(const uint4*)(src + i * 16);
        acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    if ((acc.x | acc.y | acc.z | acc.w) == 0xFFFFFFFFu) sink[blockIdx.x] = acc;
}

// The logits_kernel<true,MT> weight fetch: 8 lanes a row, 16 B each, a wave = 4 rows of 128 B.
// `pitch` is the stored row bytes (2080 production; 2048/2112/2304 hypotheticals).
template <int PITCH>
__global__ void pat_row8(const uint8_t* __restrict__ src, int rows, uint4* __restrict__ sink) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int rowin = lane >> 3, col = lane & 7;               // 8 lanes a row -> 4 rows a wave
    const int warps_per_block = blockDim.x >> 5;
    const int warps_total = (int)gridDim.x * warps_per_block;
    const int gw = (int)(blockIdx.x * warps_per_block + wave);
    uint4 acc = make_uint4(0, 0, 0, 0);
    for (int rbase = gw * 4; rbase < rows; rbase += warps_total * 4) {
        const int r0 = rbase + rowin;
        if (r0 >= rows) continue;
        const uint8_t* row = src + (size_t)r0 * PITCH;
        for (int c = col; c < 128; c += 8) {                   // 2048 B = 128 units of 16 B
            const uint4 v = *(const uint4*)(row + c * 16);
            acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
        }
    }
    if ((acc.x | acc.y | acc.z | acc.w) == 0xFFFFFFFFu) sink[blockIdx.x] = acc;
}

static double g_ms = 0;
template <class F>
static double time_bytes(long long bytes, F launch) {
    hipEvent_t t0, t1;
    hipEventCreate(&t0); hipEventCreate(&t1);
    launch();
    hipDeviceSynchronize();
    hipEventRecord(t0);
    for (int r = 0; r < 10; ++r) launch();
    hipEventRecord(t1);
    hipEventSynchronize(t1);
    float ms = 0;
    hipEventElapsedTime(&ms, t0, t1);
    g_ms = ms;
    hipEventDestroy(t0); hipEventDestroy(t1);
    return (double)bytes * 10.0 / (ms * 1e-3) / 1e9;
}

int main() {
    hipDeviceProp_t p{};
    CHECK(hipGetDeviceProperties(&p, 0));
    printf("device : %s   CUs %d\n", p.name, p.multiProcessorCount);
    const long long span = (long long)kRows * kMaxStride;
    CHECK(hipMalloc(&g_src, span));
    CHECK(hipMemset(g_src, 0x5A, span));
    CHECK(hipMalloc(&g_sink, 65536 * sizeof(uint4)));
    const int blocks = 96, threads = 256;
    printf("grid   : %d blocks x %d threads = %d waves; rows %d\n\n",
           blocks, threads, blocks * threads / 32, kRows);

    printf("%-22s %10s %12s\n", "pattern", "GB/s", "us/10x");
    double g;

    g = time_bytes((long long)kRows * 2048, [&]{
        pat_coalesced<<<blocks, threads>>>(g_src, (long long)kRows * 2048 / 16, g_sink); });
    printf("%-22s %10.0f %12.0f   (flat over the dense 2048 area)\n", "coalesced", g, g_ms);

    g = time_bytes((long long)kRows * 2048, [&]{
        pat_row8<2048><<<blocks, threads>>>(g_src, kRows, g_sink); });
    printf("%-22s %10.0f %12.0f   dense rows, 256-aligned\n", "row8 pitch2048", g, g_ms);

    g = time_bytes((long long)kRows * 2080, [&]{
        pat_row8<2080><<<blocks, threads>>>(g_src, kRows, g_sink); });
    printf("%-22s %10.0f %12.0f   PRODUCTION pitch (2048+32 tail)\n", "row8 pitch2080", g, g_ms);

    g = time_bytes((long long)kRows * 2112, [&]{
        pat_row8<2112><<<blocks, threads>>>(g_src, kRows, g_sink); });
    printf("%-22s %10.0f %12.0f   128-aligned pitch\n", "row8 pitch2112", g, g_ms);

    g = time_bytes((long long)kRows * 2304, [&]{
        pat_row8<2304><<<blocks, threads>>>(g_src, kRows, g_sink); });
    printf("%-22s %10.0f %12.0f   256-aligned pitch (+10.8%% VRAM)\n", "row8 pitch2304", g, g_ms);

    printf("\n=== reference: hbm_peak 887-914 GB/s; logits_gemm_i8 963 us a call over 508 MB = 528 GB/s\n");
    hipFree(g_src); hipFree(g_sink);
    return 0;
}
