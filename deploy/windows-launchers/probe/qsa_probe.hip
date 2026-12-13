// qsa_probe.hip -- why does the QSA block score run at 49 GB/s on a card that streams at 887?
//
// The 400K decode profile says qsa_score is 7.5% of the step: 2343 calls at 2138 us, each reading
// 102400 blocks x 4 heads x 128 dim x 2 bytes = 100 MB. That is 49 GB/s, one eighteenth of what a
// plain streaming read of the same volume reaches (hbm_peak.hip, 887 GB/s). The kernel's own note
// says a two-byte scalar read "would touch the wave's whole 256-byte row (about 145 GB/s on a
// 621 GB/s part)", so its vector path is supposed to be better than that.
//
// This measures the three things that could be responsible, separately:
//
//   stream       every lane reads its 8 bytes, consecutive blocks          -- the 887 GB/s shape
//   one-row      32 lanes read one 256-byte block-key row, block by block   -- the kernel's shape
//   indirection the same, but the block id comes from a page table first     -- + the bt[] read
//
// and it sweeps how many blocks one workgroup takes, because the kernel's own note says "LDS issue
// is this kernel's bottleneck" and a wave that owns only four blocks cannot hide much.

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("HIP error %d at line %d: %s\n", (int)e_, __LINE__, hipGetErrorString(e_)); \
    return 1; } } while (0)

constexpr int kWave    = 32;
constexpr int kThreads = 256;
constexpr int kWaves   = kThreads / kWave;
constexpr int kDim     = 128;          // indexer head_dim
constexpr int kHeads   = 4;            // indexer heads
constexpr int kBlocks  = 102400;       // 400K tokens at ratio 4
constexpr int kVPL     = kDim / kWave; // 4 bf16 a lane

// A block key is heads x dim bf16, laid out [block][head][dim] with bk_ld = heads*dim.
constexpr int kKeyElems = kHeads * kDim;
constexpr int kKeyBytes = kKeyElems * 2;   // 1024 bytes a block

// The plain shape: lane i reads 8 bytes at a time across the whole buffer.
__global__ void p_stream(const uint2* __restrict__ bk, size_t n2, float* __restrict__ out) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    uint2 acc = make_uint2(0, 0);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n2; i += stride) {
        const uint2 v = bk[i];
        acc.x ^= v.x; acc.y ^= v.y;
    }
    if ((acc.x | acc.y) == 0xFFFFFFFFu) out[blockIdx.x] = 1.0f;
}

// The kernel's shape: a wave owns `BPW` blocks, lane reads kVPL bf16 of each head.
template <int BPW, bool INDIRECT>
__global__ void p_blocks(const __bfloat16* __restrict__ bk, const int32_t* __restrict__ bt,
                         int nbs, float* __restrict__ out) {
    const int lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const int b0 = (int)blockIdx.x * (kWaves * BPW);
    float acc = 0.f;
    #pragma unroll
    for (int i = 0; i < BPW; ++i) {
        const int b = b0 + wave + i * kWaves;
        if (b >= nbs) break;
        int pg = b;
        if constexpr (INDIRECT) pg = bt[b];
        const __bfloat16* row = bk + (size_t)pg * kKeyElems;
        #pragma unroll
        for (int h = 0; h < kHeads; ++h) {
            /* One 8-byte vector a lane, the whole 256-byte head row across the wave. */
            const uint2 v = *(const uint2*)(row + (size_t)h * kDim + lane * kVPL);
            acc += __uint_as_float((v.x & 0xFFFFu) << 16) + __uint_as_float(v.x & 0xFFFF0000u);
        }
    }
    if (acc == 1e30f) out[blockIdx.x] = acc;
}

static __bfloat16* gBk = nullptr;
static int32_t*        gBt = nullptr;
static float*          gOut = nullptr;
static const size_t    kBytes = (size_t)kBlocks * kKeyBytes;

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
    return (double)kBytes * 5.0 / (ms * 1e-3) / 1e9;
}

int main() {
    hipDeviceProp_t p{};
    CHECK(hipGetDeviceProperties(&p, 0));
    printf("device : %s   CUs %d\n", p.name, p.multiProcessorCount);
    printf("shape  : %d blocks x %d heads x %d dim bf16 = %.0f MiB (the 400K QSA key)\n",
           kBlocks, kHeads, kDim, kBytes / 1048576.0);
    printf("kernel : 256 threads, %d waves, VPL %d, 8 bytes a lane a head\n\n", kWaves, kVPL);

    CHECK(hipMalloc(&gBk, kBytes));
    CHECK(hipMemset(gBk, 0x3F, kBytes));
    CHECK(hipMalloc(&gBt, (size_t)kBlocks * sizeof(int32_t)));
    CHECK(hipMalloc(&gOut, 65536 * sizeof(float)));
    // Identity page table: a 400K sequence owns every block in order, so indirection costs an
    // address read and no locality.
    {
        int32_t* h = (int32_t*)malloc((size_t)kBlocks * sizeof(int32_t));
        for (int i = 0; i < kBlocks; ++i) h[i] = i;
        CHECK(hipMemcpy(gBt, h, (size_t)kBlocks * sizeof(int32_t), hipMemcpyHostToDevice));
        free(h);
    }

    double ms = 0;
    printf("%-34s %9s %9s\n", "pattern", "us", "GB/s");

    double g = time_it([&]{ p_stream<<<3200, kThreads>>>((const uint2*)gBk, kBytes / 8, gOut); }, &ms);
    printf("%-34s %9.0f %9.0f\n", "stream (consecutive)", ms * 1000.0 / 5.0, g);

    // The kernel's own configuration, and then how it scales with blocks a workgroup.
    #define RUN_BLOCKS(BPW, IND, label)                                                       \
        g = time_it([&]{ p_blocks<BPW, IND><<<(kBlocks + kWaves * BPW - 1) / (kWaves * BPW),    \
                                              kThreads>>>(gBk, gBt, kBlocks, gOut); }, &ms);   \
        printf("%-34s %9.0f %9.0f\n", label, ms * 1000.0 / 5.0, g);

    RUN_BLOCKS(4,  false, "blocks, 4 a wave, direct")
    RUN_BLOCKS(4,  true,  "blocks, 4 a wave, indirect")
    RUN_BLOCKS(8,  true,  "blocks, 8 a wave, indirect")
    RUN_BLOCKS(16, true,  "blocks, 16 a wave, indirect")
    RUN_BLOCKS(32, true,  "blocks, 32 a wave, indirect")
    RUN_BLOCKS(64, true,  "blocks, 64 a wave, indirect")

    printf("\n=== reference\n");
    printf("  engine qsa_score, 400K            49 GB/s  (2138 us a call)\n");
    printf("  pure streaming read              887 GB/s\n");

    hipFree(gBk); hipFree(gBt); hipFree(gOut);
    return 0;
}
