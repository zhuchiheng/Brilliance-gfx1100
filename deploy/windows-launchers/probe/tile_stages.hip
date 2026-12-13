// tile_stages.hip -- does the prefill tile kernel's barrier cost anything?
//
// The decode kernel (gemm_i8a8_wmma_kernel) spends 2.4x its time waiting at __syncthreads(): a
// __clock64 probe measured 157-171 us with the barrier against 68-92 without, and the variance
// between runs is the barrier itself (whichever wave is slowest). The decode shape cannot cash
// that, because all eight waves read the same sixteen activation rows.
//
// The prefill kernel (gemm_i8a8_tile_kernel) is a different shape: one block is 128 rows by 128
// columns, four waves, eight accumulators a wave. The same 16 KiB of weight per group feeds eight
// times the WMMA work, so the barrier should be amortised away. This measures whether it is.
//
// Structure copied from libr3d/r3d_gemm_i8a8.hip's tile kernel: kTM 128 rows, kTN 128 columns,
// kGD 128, four waves, the R3D_INTERLEAVE_K order (all row tiles live, consecutive WMMAs writing
// different registers), two barriers a group.
//
//   full        as the kernel runs it
//   no_barrier  both barriers dropped (racy, timing only)
//   one_barrier only the staging barrier kept
//   no_stage    staging and both barriers dropped (weights and WMMA only)

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("HIP error %d at line %d: %s\n", (int)e_, __LINE__, hipGetErrorString(e_)); \
    return 1; } } while (0)

typedef int   v4int   __attribute__((ext_vector_type(4)));
typedef int   v8int   __attribute__((ext_vector_type(8)));
typedef float v8float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ v8int wmma_i8(const v4int& a, const v4int& b, const v8int& c)
{ return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, 0); }

constexpr int kWave    = 32;
constexpr int kWaves   = 4;          // the tile kernel's R3D_WAVES(4)
constexpr int kThreads = kWaves * kWave;
constexpr int kTM      = 128;        // rows a block
constexpr int kTN      = 128;        // columns a block
constexpr int kGD      = 128;        // the scale group, along K
constexpr int kK       = 2048;
constexpr int kN       = 12288;
constexpr int kPitch   = kGD / 4 + 1;
constexpr int kGroups  = kK / kGD;

struct Stage { long long t[3]; };    // stage, barrier, compute

template <int VARIANT>
__global__ __launch_bounds__(kThreads) void tile_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ As,
    const uint8_t* __restrict__ B, const uint16_t* __restrict__ Bs,
    uint16_t* __restrict__ Y, int M, int N, int K, int a_ld, int y_ld, Stage* out) {
    __shared__ __align__(16) uint32_t s_a[kTM * kPitch];
    __shared__ __align__(16) uint32_t s_b[kTN * kPitch];
    __shared__ float s_sa[kTM];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1);
    const uint32_t wave = tid / kWave;
    const uint32_t r    = lane & 15;

    const int m0 = (int)blockIdx.y * kTM;
    const int nb = (int)blockIdx.x * kTN;
    const uint32_t n0 = (uint32_t)nb + wave * 16 + r;
    const int n_real = (int)(n0 < (uint32_t)N ? n0 : (uint32_t)(N - 1));

    v8float acc[kTM / 16];
    #pragma unroll
    for (int i = 0; i < kTM / 16; ++i) acc[i] = v8float{0,0,0,0,0,0,0,0};

    /* Opaque bases, as the kernel does with lds_base: without this every read below is one base
     * plus a constant, and the compiler hoists a register per dword pair. */
    uint32_t ao[kTM / 16];
    #pragma unroll
    for (int rb = 0; rb < kTM / 16; ++rb) {
        uint32_t v = (uint32_t)(rb * 16 + r) * kPitch;
        asm volatile("" : "+v"(v));
        ao[rb] = v;
    }
    uint32_t bo = (uint32_t)(wave * 16 + r) * kPitch;
    asm volatile("" : "+v"(bo));
    uint32_t so = (uint32_t)(lane >> 4);
    asm volatile("" : "+v"(so));

    long long t_stage = 0, t_bar = 0, t_comp = 0;

    for (int g = 0; g < kGroups; ++g) {
        const int kt = g * kGD;
        const bool sample = (wave == 0 && g == 0);
        const long long c0 = sample ? __clock64() : 0;

        if constexpr (VARIANT != 3) {
            for (int i = (int)tid; i < kTM * (kGD / 4); i += kThreads) {
                const int row = i / (kGD / 4), q = i % (kGD / 4);
                const int rr = m0 + row;
                const uint4 v = *(const uint4*)(A + (size_t)(rr < M ? rr : M - 1) * a_ld + kt + 16 * q);
                uint32_t* d = s_a + (size_t)row * kPitch + 4 * q;
                d[0] = v.x; d[1] = v.y; d[2] = v.z; d[3] = v.w;
            }
            for (int i = (int)tid; i < kTN * (kGD / 4); i += kThreads) {
                const int col = i / (kGD / 4), q = i % (kGD / 4);
                const int nn = nb + col;
                const uint4 v = *(const uint4*)(B + (size_t)(nn < N ? nn : N - 1) * kK + kt + 16 * q);
                uint32_t* d = s_b + (size_t)col * kPitch + 4 * q;
                d[0] = v.x; d[1] = v.y; d[2] = v.z; d[3] = v.w;
            }
            if (tid < (uint32_t)kTM) {
                const int rr = m0 + (int)tid;
                s_sa[tid] = As[(size_t)(rr < M ? rr : M - 1) * kGroups + g];
            }
        }
        const long long c1 = sample ? __clock64() : 0;
        if constexpr (VARIANT == 0 || VARIANT == 2) __syncthreads();
        const long long c2 = sample ? __clock64() : 0;

        const float sbv = __uint_as_float((uint32_t)Bs[(size_t)n_real * kGroups + g] << 16);
        const uint32_t* bp = s_b + bo;
        const float* sp = s_sa + so;

        v8int sub[kTM / 16];
        #pragma unroll
        for (int rb = 0; rb < kTM / 16; ++rb) sub[rb] = v8int{0,0,0,0,0,0,0,0};
        #pragma unroll
        for (int k = 0; k < kGD; k += 4) {
            const v4int bv = v4int{ (int)bp[k], (int)bp[k+1], (int)bp[k+2], (int)bp[k+3] };
            #pragma unroll
            for (int rb = 0; rb < kTM / 16; ++rb) {
                const uint32_t* ap = s_a + ao[rb];
                sub[rb] = wmma_i8(v4int{ (int)ap[k], (int)ap[k+1], (int)ap[k+2], (int)ap[k+3] },
                                  bv, sub[rb]);
            }
        }
        #pragma unroll
        for (int rb = 0; rb < kTM / 16; ++rb) {
            #pragma unroll
            for (int g2 = 0; g2 < 8; ++g2) {
                const float t = (float)sub[rb][g2] * sp[rb * 16 + g2 * 2];
                acc[rb][g2] = acc[rb][g2] + t * sbv;
            }
        }
        const long long c3 = sample ? __clock64() : 0;
        if constexpr (VARIANT == 0) __syncthreads();

        if (sample) { t_stage = c1 - c0; t_bar = c2 - c1; t_comp = c3 - c2; }
    }

    #pragma unroll
    for (int rb = 0; rb < kTM / 16; ++rb)
        #pragma unroll
        for (int g2 = 0; g2 < 8; ++g2) {
            const int m = m0 + rb * 16 + g2 * 2 + (int)(lane >> 4);
            if (m < M && n0 < (uint32_t)N)
                Y[(size_t)m * y_ld + n0] = (uint16_t)(__builtin_bit_cast(uint32_t, acc[rb][g2]) >> 16);
        }

    if (tid == 0) {
        Stage s; s.t[0] = t_stage; s.t[1] = t_bar; s.t[2] = t_comp;
        out[blockIdx.y * gridDim.x + blockIdx.x] = s;
    }
}

static int8_t*   gA = nullptr; static float*    gAs = nullptr;
static uint8_t*  gB = nullptr; static uint16_t* gBs = nullptr;
static uint16_t* gY = nullptr; static Stage*    gOut = nullptr;
static const int gM = 1024, gN = kN, gK = kK;
static int gBlocksX = 0, gBlocksY = 0;

template <int V>
static double run(const char* name, Stage* host) {
    dim3 grid(gBlocksX, gBlocksY);
    tile_kernel<V><<<grid, kThreads>>>(gA, gAs, gB, gBs, gY, gM, gN, gK, kK, kN, gOut);
    CHECK(hipDeviceSynchronize());
    hipEvent_t e0, e1;
    hipEventCreate(&e0); hipEventCreate(&e1);
    hipEventRecord(e0);
    for (int rep = 0; rep < 5; ++rep)
        tile_kernel<V><<<grid, kThreads>>>(gA, gAs, gB, gBs, gY, gM, gN, gK, kK, kN, gOut);
    hipEventRecord(e1);
    hipEventSynchronize(e1);
    float ms = 0;
    hipEventElapsedTime(&ms, e0, e1);
    hipEventDestroy(e0); hipEventDestroy(e1);
    CHECK(hipMemcpy(host, gOut, (size_t)gBlocksX * gBlocksY * sizeof(Stage), hipMemcpyDeviceToHost));
    printf("%-12s %9.1f", name, ms * 1000.0 / 5.0);
    return ms * 1000.0 / 5.0;
}

int main() {
    hipDeviceProp_t p{};
    CHECK(hipGetDeviceProperties(&p, 0));
    printf("device : %s   CUs %d   clock %.0f MHz\n", p.name, p.multiProcessorCount, p.clockRate / 1000.0);
    gBlocksX = kN / kTN;
    gBlocksY = (gM + kTM - 1) / kTM;
    const double weightMB = (double)gN * kK / 1048576.0;
    printf("shape  : M=%d N=%d K=%d   grid (%d,%d) = %d blocks x %d threads\n",
           gM, gN, gK, gBlocksX, gBlocksY, gBlocksX * gBlocksY, kThreads);
    printf("weight : %.0f MiB, each read once per row tile (M/128 = %d times)\n\n",
           weightMB, gBlocksY);

    CHECK(hipMalloc(&gA, (size_t)gM * kK));
    CHECK(hipMalloc(&gAs, (size_t)gM * kGroups * sizeof(float)));
    CHECK(hipMalloc(&gB, (size_t)gN * kK));
    CHECK(hipMalloc(&gBs, (size_t)gN * kGroups * sizeof(uint16_t)));
    CHECK(hipMalloc(&gY, (size_t)gM * gN * sizeof(uint16_t)));
    CHECK(hipMalloc(&gOut, (size_t)gBlocksX * gBlocksY * sizeof(Stage)));
    CHECK(hipMemset(gA, 1, (size_t)gM * kK));
    CHECK(hipMemset(gAs, 0, (size_t)gM * kGroups * sizeof(float)));
    CHECK(hipMemset(gB, 1, (size_t)gN * kK));
    CHECK(hipMemset(gBs, 0, (size_t)gN * kGroups * sizeof(uint16_t)));

    Stage* h = (Stage*)malloc((size_t)gBlocksX * gBlocksY * sizeof(Stage));
    printf("%-12s %9s\n", "variant", "us");
    const double u_full = run<0>("full", h);
    const Stage s_full = h[0];
    const double u_nobar = run<1>("no_barrier", h);
    const double u_onebar = run<2>("one_barrier", h);
    const double u_nost = run<3>("no_stage", h);

    printf("\n=== block (0,0) wave 0, one group\n");
    printf("  stage    %6lld clk   (%.1f ns)\n", s_full.t[0], s_full.t[0] / 2.431);
    printf("  barrier  %6lld clk   (%.1f ns)\n", s_full.t[1], s_full.t[1] / 2.431);
    printf("  compute  %6lld clk   (%.1f ns)\n", s_full.t[2], s_full.t[2] / 2.431);
    const long long tot = s_full.t[0] + s_full.t[1] + s_full.t[2];
    printf("  barrier share of one group: %.1f%%\n", 100.0 * s_full.t[1] / tot);

    printf("\n=== variants\n");
    printf("  full        %7.1f us\n", u_full);
    printf("  no_barrier  %7.1f us   (%.2fx)\n", u_nobar, u_full / u_nobar);
    printf("  one_barrier %7.1f us   (%.2fx)\n", u_onebar, u_full / u_onebar);
    printf("  no_stage    %7.1f us   (%.2fx)\n", u_nost, u_full / u_nost);
    printf("\n=== for comparison (decode kernel, 16 rows a block)\n");
    printf("  barrier was worth 2.4x there: 157-171 us against 68-92\n");

    hipFree(gA); hipFree(gAs); hipFree(gB); hipFree(gBs); hipFree(gY); hipFree(gOut);
    free(h);
    return 0;
}
