// wmma_lds.cpp -- the number wmma_peak could not give: WMMA whose operands come from LDS.
//
// wmma_peak measured 134-146 TOPS with the A and B fragments held in registers and never
// reloaded. The engine's int8 trunk GEMM (libr3d/r3d_gemm_i8a8.hip) measures ~70 TOPS on
// every shape it serves, and three targeted edits to it -- skipping the weight stage,
// skipping the trailing barrier, skipping the per-group scale fold -- each moved the
// result by less than 1%. So the gap is not staging, not synchronisation, not the scale.
//
// It is that v_mmac takes its operands from VGPRs only. A kernel whose data lives in LDS
// must ds_read each fragment into registers before every MAC, and that read is on the
// critical path. wmma_peak never paid it, so it was never a fair ceiling.
//
// This one is shaped like the engine's tile kernel: a 128x128 int8 tile of A and B staged
// in LDS, one wave per 16 output columns, kTM/16 row tiles, K walked in groups of 128. The
// only things removed are the pieces the engine's own experiments already ruled out
// (the HBM staging and the scale fold), so what is left is the LDS-read WMMA loop itself.
// If this lands near 70 TOPS, the engine is at its ceiling and no rewrite helps. If it
// lands well above, the engine has room and the shape of the gap is worth chasing.

#include <hip/hip_runtime.h>
#include <cstdio>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("HIP error %d at line %d: %s\n", (int)e_, __LINE__, hipGetErrorString(e_)); \
    return 1; } } while (0)

typedef int v4int __attribute__((ext_vector_type(4)));
typedef int v8int __attribute__((ext_vector_type(8)));
typedef float v8float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ v8int wmma_i8(const v4int& a, const v4int& b, const v8int& c)
{ return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, 0); }

// The engine's geometry (r3d_gemm_i8a8.hip L205-207, L238-252).
constexpr int kWave  = 32;
constexpr int kWaves = 4;              // R3D_WAVES(4)
constexpr int kThreads = kWaves * kWave;
constexpr int kTM    = 128;            // activation rows a block
constexpr int kTN    = 128;            // weight rows a block
constexpr int kGroup = 128;            // the scale group
constexpr int kPitch = 33;             // dwords a staged row: 33 mod 32 = 1, bank-free
constexpr int kGD    = kGroup / 4;     // dwords a staged row of one group

// An opaque LDS base, exactly as the engine does it (r3d_common.h lds_base): left visible,
// the compiler hoists a register per address and the budget blows past 128 VGPRs.
__device__ __forceinline__ uint32_t lds_base(uint32_t off) {
    uint32_t v = off;
    asm volatile("" : "+v"(v));
    return v;
}

// One block: 128x128 int8 tile, K in groups of 128, one wave per 16 columns,
// kTM/16 row tiles a wave. The staged data is written once before the timed loop and
// never re-staged, so this isolates the LDS read that feeds each WMMA.
template <int GROUPS>
__global__ __launch_bounds__(kThreads) void lds_wmma_kernel(int* out, int seed) {
    __shared__ __align__(16) uint32_t s_a[kTM * kPitch];
    __shared__ __align__(16) uint32_t s_b[kTN * kPitch];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1);
    const uint32_t wave = tid / kWave;
    const uint32_t r    = lane & 15;

    // Fill both tiles once. Values are irrelevant to the timing.
    for (int i = (int)tid; i < kTM * kPitch; i += kThreads) s_a[i] = (uint32_t)(seed + i);
    for (int i = (int)tid; i < kTN * kPitch; i += kThreads) s_b[i] = (uint32_t)(seed - i);

    v8float acc[kTM / 16];
    #pragma unroll
    for (int i = 0; i < kTM / 16; ++i) acc[i] = v8float{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

    uint32_t ao[kTM / 16];
    #pragma unroll
    for (int rb = 0; rb < kTM / 16; ++rb) ao[rb] = lds_base((uint32_t)(rb * 16 + r) * kPitch);
    const uint32_t bo = lds_base((wave * 16 + r) * kPitch);

    // The timed loop. Each group walks K/16 WMMA steps per row tile, operands read from LDS
    // the way the engine reads them: two v4int per MAC, straight out of the staged rows.
    for (int g = 0; g < GROUPS; ++g) {
        const uint32_t* bp = s_b + bo;
        #pragma unroll
        for (int rb = 0; rb < kTM / 16; ++rb) {
            const uint32_t* ap = s_a + ao[rb];
            v8int sub = v8int{0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int k = 0; k < kGD; k += 4)
                sub = wmma_i8(v4int{(int)ap[k], (int)ap[k+1], (int)ap[k+2], (int)ap[k+3]},
                              v4int{(int)bp[k], (int)bp[k+1], (int)bp[k+2], (int)bp[k+3]}, sub);
            // Fold the int32 sub-sum into the accumulator without the scale: the scale was
            // measured to be free, and this keeps the register pressure where the engine's is.
            #pragma unroll
            for (int g2 = 0; g2 < 8; ++g2) acc[rb][g2] = acc[rb][g2] + (float)sub[g2];
        }
    }

    float s = 0;
    #pragma unroll
    for (int i = 0; i < kTM / 16; ++i)
        #pragma unroll
        for (int g2 = 0; g2 < 8; ++g2) s += acc[i][g2];
    if (s == 1e30f) out[0] = 1;
}

static int* g_out = nullptr;

// A block covers a 128x128 tile and GROUPS*128 of K. Each WMMA is 2*16*16*16 = 8192 flop.
// blocks * kThreads / kWave waves, each issuing (kTM/16) * (kGD/4) * GROUPS WMMAs.
template <int GROUPS>
static double time_one(int blocks, double* ms_out) {
    hipEvent_t t0, t1;
    hipEventCreate(&t0); hipEventCreate(&t1);
    lds_wmma_kernel<GROUPS><<<blocks, kThreads>>>(g_out, 1);
    hipDeviceSynchronize();

    hipEventRecord(t0);
    lds_wmma_kernel<GROUPS><<<blocks, kThreads>>>(g_out, 1);
    hipEventRecord(t1);
    hipEventSynchronize(t1);
    float ms = 0;
    hipEventElapsedTime(&ms, t0, t1);
    hipEventDestroy(t0); hipEventDestroy(t1);
    *ms_out = ms;

    const double waves = (double)blocks * kThreads / kWave;
    const double wmmas = waves * (kTM / 16.0) * (kGD / 4.0) * (double)GROUPS;
    const double flops = wmmas * 2.0 * 16.0 * 16.0 * 16.0;
    return flops / (ms * 1e-3) / 1e12;
}

int main() {
    hipDeviceProp_t p{};
    CHECK(hipGetDeviceProperties(&p, 0));
    printf("device : %s\n", p.name);
    printf("WGP    : %d   CU %d   SIMD32 %d\n",
           p.multiProcessorCount, p.multiProcessorCount * 2, p.multiProcessorCount * 4);
    printf("clock  : %.0f MHz\n", p.clockRate / 1000.0);
    printf("block  : %d threads = %d waves, %d VGPR budget a wave\n", kThreads, kWaves, 1024 / kWaves);
    CHECK(hipMalloc(&g_out, sizeof(int)));

    // The engine's shapes, as blocks of a 128x128 tile: K=2048 is 16 groups.
    printf("\n=== WMMA with both operands read from LDS, engine-shaped tile\n");
    printf("%-8s %-8s %-9s %-8s %s\n", "K", "blocks", "waves/CU", "ms", "TOPS");

    double best = 0; int best_k = 0, best_blocks = 0;
    const int wgp = p.multiProcessorCount;
    for (int groups : {4, 8, 16, 32}) {
        for (int mult : {2, 4, 8, 16}) {
            const int blocks = wgp * mult;
            double ms = 0;
            double tops = 0;
            switch (groups) {
                case 4:  tops = time_one<4>(blocks, &ms);  break;
                case 8:  tops = time_one<8>(blocks, &ms);  break;
                case 16: tops = time_one<16>(blocks, &ms); break;
                default: tops = time_one<32>(blocks, &ms); break;
            }
            if (tops > best) { best = tops; best_k = groups * kGroup; best_blocks = blocks; }
            printf("%-8d %-8d %-9.1f %-8.3f %.1f\n",
                   groups * kGroup, blocks, (double)blocks * kWaves / (wgp * 2.0), ms, tops);
        }
        printf("\n");
    }

    printf("=== best: K=%d blocks=%d -> %.1f TOPS\n", best_k, best_blocks, best);
    printf("\n=== what this is compared against\n");
    printf("  wmma_peak (fragments in registers, no LDS):  134-146 TOPS\n");
    printf("  engine's int8 trunk GEMM, every shape:       ~70 TOPS\n");
    printf("  this bench (operands from LDS):             %.1f TOPS\n", best);

    hipFree(g_out);
    return 0;
}
