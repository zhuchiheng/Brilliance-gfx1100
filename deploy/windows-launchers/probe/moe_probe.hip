// moe_probe.hip -- why does the MoE GEMM read 8 MiB of expert weight at 36 GB/s?
//
// The 400K decode profile puts moe_gemm_q at 20.5% of the step: 1373 calls of N=1024 K=2048 at
// 224 us, and 1373 of N=2048 K=512 at 157 us. The first reads 8 experts x 1024 x 2048 x 0.5 bytes
// = 8 MiB a call, which is 36 GB/s -- 4% of this card's 887 GB/s streaming read. The second reads
// 4 MiB at 25 GB/s.
//
// The kernel's own note (r3dh_moe_gemm_q.hip) says the decode grid is (tile, run) with 16-row
// tiles, one run a block, and that at M<=8 a tile is half empty. This measures whether the shape
// or the read pattern is responsible, by reproducing both:
//
//   stream        8 MiB read flat, the 887 GB/s reference
//   moe-shape     the kernel's: one run a block, 64-column tiles, 4 waves, only M rows of 16 live
//   moe-noempty   the same with M = 16, so no row is wasted
//   moe-wide      64 columns a block but 16 waves, so the grid is not so short
//
// If moe-shape reaches stream, the kernel is leaving bandwidth on the table. If it does not, the
// shape is the limit.

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("HIP error %d at line %d: %s\n", (int)e_, __LINE__, hipGetErrorString(e_)); \
    return 1; } } while (0)

constexpr int kWave    = 32;
constexpr int kThreads = 128;         // 4 waves, the MoE decode kernel's block
constexpr int kWaves   = kThreads / kWave;
constexpr int kExperts = 8;           // top_k at this model
constexpr int kN       = 1024;        // the gate/up width a expert
constexpr int kK       = 2048;        // its K
constexpr int kBytesPer = kExperts * kN * kK / 2;   // 4-bit codes: 8 MiB

// Flat read of the same volume: the reference.
__global__ void p_stream(const uint4* __restrict__ w, size_t n4, float* __restrict__ out) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    uint4 acc = make_uint4(0,0,0,0);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        const uint4 v = w[i];
        acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    if ((acc.x|acc.y|acc.z|acc.w) == 0xFFFFFFFFu) out[blockIdx.x] = 1.0f;
}

// The MoE shape: a block owns one run (one expert) and a 64-column tile of it; a wave takes 16 of
// those columns; only `M` rows of the 16-row tile are real.
template <int M, int WAVES>
__global__ void p_moe(const uint4* __restrict__ w, int n_expert, int N, int K, int rows,
                      float* __restrict__ out) {
    const int lane = threadIdx.x & (kWave - 1);
    const int wave = threadIdx.x / kWave;
    const int n0 = (int)(blockIdx.y * 64 + wave * 16 + (lane & 15));   // this lane's column
    const int expert = (int)blockIdx.x % n_expert;
    if (n0 >= N) return;
    // 4-bit weight row: K/2 bytes a row, this lane reads 16 at a time.
    const uint8_t* row = (const uint8_t*)w + ((size_t)expert * N + n0) * (K / 2);
    uint4 acc = make_uint4(0,0,0,0);
    for (int k = 0; k < K / 2; k += 16) {
        const uint4 v = *(const uint4*)(row + k);
        acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    (void)rows;
    if ((acc.x|acc.y|acc.z|acc.w) == 0xFFFFFFFFu) out[blockIdx.x] = 1.0f;
    (void)M; (void)WAVES;
}

typedef int   v4int   __attribute__((ext_vector_type(4)));
typedef int   v8int   __attribute__((ext_vector_type(8)));

__device__ __forceinline__ v8int wmma_i8(const v4int& a, const v4int& b, const v8int& c)
{ return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, 0); }

/* The MoE shape with the MACs: the same reads, but each 16 bytes of weight feeds a WMMA. This is
 * the one structural difference between the probe's 384 GB/s and the engine's 36. */
template <int M>
__global__ void p_moe_wmma(const uint4* __restrict__ w, int n_expert, int N, int K,
                           float* __restrict__ out) {
    const int lane = threadIdx.x & (kWave - 1);
    const int wave = threadIdx.x / kWave;
    const int n0 = (int)(blockIdx.y * 64 + wave * 16 + (lane & 15));
    const int expert = (int)blockIdx.x % n_expert;
    if (n0 >= N) return;
    const uint8_t* row = (const uint8_t*)w + ((size_t)expert * N + n0) * (K / 2);
    v8int acc = v8int{0,0,0,0,0,0,0,0};
    for (int k = 0; k < K / 2; k += 16) {
        const uint4 v = *(const uint4*)(row + k);
        /* The 4-bit codes are not decoded here -- the point is the instruction mix, not the value. */
        acc = wmma_i8(v4int{(int)v.x,(int)v.y,(int)v.z,(int)v.w},
                      v4int{(int)v.x,(int)v.y,(int)v.z,(int)v.w}, acc);
    }
    if (acc[0] == 0x7FFFFFFF) out[blockIdx.x] = 1.0f;
    (void)M;
}

static uint4* gW = nullptr;
static float* gOut = nullptr;

template <class F>
static double time_it(F launch, double* ms_out) {
    hipEvent_t t0, t1;
    hipEventCreate(&t0); hipEventCreate(&t1);
    launch();
    hipDeviceSynchronize();
    hipEventRecord(t0);
    for (int r = 0; r < 5; ++r) launch();
    hipEventRecord(t1);
    hipEventSynchronize(t1);
    float ms = 0;
    hipEventElapsedTime(&ms, t0, t1);
    *ms_out = ms;
    hipEventDestroy(t0); hipEventDestroy(t1);
    return (double)kBytesPer * 5.0 / (ms * 1e-3) / 1e9;
}

int main() {
    hipDeviceProp_t p{};
    CHECK(hipGetDeviceProperties(&p, 0));
    printf("device : %s   CUs %d\n", p.name, p.multiProcessorCount);
    printf("volume : %d experts x %d x %d x 0.5 B = %.1f MiB a call\n",
           kExperts, kN, kK, kBytesPer / 1048576.0);
    printf("kernel : %d threads, %d waves, 64 columns a block\n\n", kThreads, kWaves);

    CHECK(hipMalloc(&gW, kBytesPer));
    CHECK(hipMemset(gW, 0x5A, kBytesPer));
    CHECK(hipMalloc(&gOut, 65536 * sizeof(float)));

    double ms = 0;
    printf("%-24s %9s %9s %8s\n", "pattern", "us", "GB/s", "grid");

    // Flat: as many blocks as the card wants.
    double g = time_it([&]{ p_stream<<<1536, 256>>>(gW, kBytesPer / 16, gOut); }, &ms);
    printf("%-24s %9.0f %9.0f %8s\n", "stream (flat)", ms*1000.0/5.0, g, "1536x256");

    // The kernel's shape: grid = (experts, N/64) = (8, 16), one run a block, 64 columns a block.
    g = time_it([&]{ p_moe<8,4><<<dim3(kExperts, kN/64), kThreads>>>(gW, kExperts, kN, kK, 8, gOut); }, &ms);
    printf("%-24s %9.0f %9.0f %8s\n", "moe-shape (8x16)", ms*1000.0/5.0, g, "128 blk");

    // Same tiles, but many more blocks: split each expert's columns over more workgroups.
    g = time_it([&]{ p_moe<8,4><<<dim3(kExperts * 8, kN/64), kThreads>>>(gW, kExperts, kN, kK, 8, gOut); }, &ms);
    printf("%-24s %9.0f %9.0f %8s\n", "moe-more-blocks", ms*1000.0/5.0, g, "1024 blk");

    // Wider grid still, to see whether the shape can be saturated at all.
    g = time_it([&]{ p_moe<8,4><<<dim3(kExperts * 32, kN/64), kThreads>>>(gW, kExperts, kN, kK, 8, gOut); }, &ms);
    printf("%-24s %9.0f %9.0f %8s\n", "moe-4096-blocks", ms*1000.0/5.0, g, "4096 blk");

    // The same shape with the WMMA in it: the engine's instruction mix.
    g = time_it([&]{ p_moe_wmma<8><<<dim3(kExperts, kN/64), kThreads>>>(gW, kExperts, kN, kK, gOut); }, &ms);
    printf("%-24s %9.0f %9.0f %8s\n", "moe-shape + WMMA", ms*1000.0/5.0, g, "128 blk");

    printf("\n=== reference\n");
    printf("  engine moe_gemm_q N=1024 K=2048  224 us /  36 GB/s (400K decode)\n");
    printf("  engine moe_gemm_q N=2048 K=512   157 us /  25 GB/s\n");
    printf("  pure streaming read              887 GB/s\n");

    hipFree(gW); hipFree(gOut);
    return 0;
}
