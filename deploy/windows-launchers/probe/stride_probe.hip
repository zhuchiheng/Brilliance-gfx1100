// stride_probe.hip -- does the 2 KiB row stride (K=2048 int8) cost weight-read bandwidth?
//
// Question: an int8 GEMM with K=2048 has rows exactly 2048 B apart. The devcommunity case
// (Bekhouche) says a 2 KiB pitch can halve a strided access; the fix is a padded pitch
// (2064/2080/...). This measures whether any such pitch effect exists for OUR read patterns.
//
// Patterns (same as read_patterns.hip):
//   TPR 1 : one lane per row, 16 B each (the GEMM decode read)
//   TPR 8 : eight lanes per row, 16 B each (the coalesced "staged" read)
// rot: start each row at (row * rot) 16-byte columns (wraps within the row) -- the cheap
//      "staggered K" pattern, to see whether a per-row phase change helps at pitch 2048.
//
// Buffer: 12288 rows x 2048 useful bytes = 24 MiB; a pitch up to 4096 only enlarges the
// allocation, every measurement still reads the same 24 MiB of useful bytes.
//
// Build: . win\env.ps1 ; hipcc --offload-arch=gfx1100 -O2 stride_probe.hip -o stride_probe.exe

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("HIP error %d at line %d: %s\n", (int)e_, __LINE__, hipGetErrorString(e_)); \
    return 1; } } while (0)

constexpr int kRows = 12288;
constexpr int kK    = 2048;          // the ssm_inz shape and the K that makes a 2 KiB row
constexpr int kMaxPitch = 4096;

static uint8_t* g_src = nullptr;
static uint4*   g_sink = nullptr;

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
__global__ void pat_rows(const uint8_t* __restrict__ src, int rows, int kbytes, int pitch,
                         int rot, uint4* __restrict__ sink) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int rowin = lane / TPR, col = lane % TPR;
    const int warps_per_block = blockDim.x >> 5;
    const int warps_total = (int)gridDim.x * warps_per_block;
    const int gw = (int)(blockIdx.x * warps_per_block + wave);
    const int rows_per_warp = 32 / TPR;
    const int cols = kbytes / 16;
    uint4 acc = make_uint4(0,0,0,0);
    for (int rbase = gw * rows_per_warp; rbase < rows; rbase += warps_total * rows_per_warp) {
        const int r0 = rbase + rowin;
        if (r0 >= rows) continue;
        const int cs = rot ? (int)(((long long)r0 * rot) % cols) : 0;
        for (int c = col; c < cols; c += TPR) {
            int cc = c + cs; if (cc >= cols) cc -= cols;
            const uint4 v = *(const uint4*)(src + (size_t)r0 * pitch + (size_t)cc * 16);
            acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
        }
    }
    if ((acc.x | acc.y | acc.z | acc.w) == 0xFFFFFFFFu) sink[blockIdx.x] = acc;
}

template <class F>
static double time_it(F launch, double* ms_out) {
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
    *ms_out = ms;
    hipEventDestroy(t0); hipEventDestroy(t1);
    return (double)kRows * kK * 10.0 / (ms * 1e-3) / 1e9;
}

template <int TPR>
static void run_rows(const char* name, int pitch, int rot) {
    double ms = 0;
    double g = time_it([&]{ pat_rows<TPR><<<96, 256>>>(g_src, kRows, kK, pitch, rot, g_sink); }, &ms);
    printf("RESULT %-8s pitch=%4d rot=%3d  %8.1f GB/s  %8.3f ms\n", name, pitch, rot, g, ms / 10.0);
}

int main() {
    hipDeviceProp_t p{};
    CHECK(hipGetDeviceProperties(&p, 0));
    printf("device : %s   CUs %d\n", p.name, p.multiProcessorCount);
    printf("buffer : %d rows x %d B = %.1f MiB, pitch up to %d\n", kRows, kK,
           (double)kRows * kK / 1048576.0, kMaxPitch);
    CHECK(hipMalloc(&g_src, (size_t)kRows * kMaxPitch));
    CHECK(hipMemset(g_src, 0x5A, (size_t)kRows * kMaxPitch));
    CHECK(hipMalloc(&g_sink, 65536 * sizeof(uint4)));

    double ms = 0;
    double gc = time_it([&]{ pat_coalesced<<<96, 256>>>(g_src, (size_t)kRows * kK / 16, g_sink); }, &ms);
    printf("RESULT coalesced           %8.1f GB/s  %8.3f ms\n", gc, ms / 10.0);

    // The same read volume at different pitches: 2048 is the baseline. 2064 is the devcommunity
    // suggestion (16B pad), 4096 is a 4 KiB pitch (what round-up power-of-two buffers give).
    const int pitches[] = {2048, 2064, 2080, 2112, 2176, 2304, 2560, 3072, 4096};
    for (int pitch : pitches) run_rows<1>("TPR1", pitch, 0);
    for (int pitch : pitches) run_rows<8>("TPR8", pitch, 0);
    // Per-row phase change at the baseline pitch (staggered K), 16 B units of rotation.
    for (int rot : {1, 4, 16}) run_rows<1>("TPR1", 2048, rot);
    for (int rot : {1, 4, 16}) run_rows<8>("TPR8", 2048, rot);

    hipFree(g_src); hipFree(g_sink);
    return 0;
}
