// gemm_stages.hip -- where the int8 GEMM's time goes, measured inside the kernel.
//
// The engine's gemm_nt_q at the ssm_inz shape (M=8, N=12288, K=2048) takes 148 us and moves 24 MB,
// which is 170 GB/s. A pure streaming read of the same bytes reaches 887 (hbm_peak.hip) and the
// same one-lane-row pattern reaches 435 without any arithmetic (read_patterns.hip). Seven changes
// to the kernel moved none of that, so the question is no longer which knob but which phase.
//
// __clock64() reads the shader clock and works on gfx1100 (s_memtime does not). This reproduces the
// engine's group loop exactly -- the u32 activation staging, the barrier, the eight weight loads
// interleaved with their WMMAs, the fold -- and reads the clock at each boundary. Four variants
// isolate the parts:
//
//   full        everything, as the engine issues it
//   no_mma      the weight loads issued but the WMMA dropped (the read alone)
//   no_weight   the WMMA run on the staged activation against a register operand (compute alone)
//   no_stage    the barrier and the activation staging dropped (weights and WMMA only)
//
// Each variant runs the same grid and reads the same weight bytes unless stated. The clock is
// per-SIMD and the waves do not start together, so only block 0 wave 0's reading is reported.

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
constexpr int kWaves   = 8;          // the engine's kWmmaWaves
constexpr int kThreads = kWaves * kWave;
constexpr int kMT      = 1;          // decode: M <= 16
constexpr int kSB      = 128;        // the scale group
constexpr int kK       = 2048;       // ssm_inz's K
constexpr int kN       = 12288;      // and its N
constexpr int kGroups  = kK / kSB;   // 16
constexpr int kPitch   = kSB / 4 + 1;

struct Stage { long long t[4]; };    // stage-a, barrier, weights+mma, fold

template <int VARIANT>
__global__ void stages_kernel(const int8_t* __restrict__ A, const float* __restrict__ As,
                              const uint8_t* __restrict__ B, const uint16_t* __restrict__ Bs,
                              uint16_t* __restrict__ Y, int M, int N, int K, int a_ld,
                              int y_ld, Stage* out) {
    /* Sized for VARIANT 5 per-wave copies (8 waves x 16 rows x kPitch = 16.9 KiB); the other
     * variants use only the first copy. */
    __shared__ __align__(16) uint32_t s_a[kWaves * kMT * 16 * kPitch];
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1);
    const uint32_t wave = tid / kWave;
    const uint32_t r    = lane & 15;
    const uint32_t n0   = blockIdx.x * kWaves * 16 + wave * 16 + r;
    const int n_real = (int)(n0 < (uint32_t)N ? n0 : (uint32_t)(N - 1));
    const int mbase  = 0;
    const uint8_t* w = B + (size_t)n_real * K;

    v8float acc[kMT];
    #pragma unroll
    for (int i = 0; i < kMT; ++i) acc[i] = v8float{0,0,0,0,0,0,0,0};

    long long t_stage = 0, t_bar = 0, t_work = 0, t_fold = 0;

    for (int g = 0; g < kGroups; ++g) {
        const int kt = g * kSB;
        const bool sample = (wave == 0 && g == 0);
        const long long c0 = sample ? __clock64() : 0;

        /* The engine's staging, verbatim: u32 reads, MT*16 rows x SB/4 dwords, kPitch a row. */
        if constexpr (VARIANT == 5) {
            /* This wave stages its own copy: lane `r` writes row `r`, which is exactly what it
             * reads back, so no other thread's store has to be waited on. */
            uint32_t* mine = s_a + (size_t)wave * kMT * 16 * kPitch;
            for (int d = (int)lane; d < kSB / 4; d += kWave) {
                const int rr = mbase + r;
                const uint32_t src =
                    *(const uint32_t*)(A + (size_t)(rr < M ? rr : M - 1) * a_ld + kt + 4 * d);
                mine[(size_t)r * kPitch + d] = src;
            }
        } else if constexpr (VARIANT != 3) {
            for (int i = (int)tid; i < kMT * 16 * (kSB / 4); i += kThreads) {
                const int row = i / (kSB / 4), d = i % (kSB / 4);
                const int rr  = mbase + row;
                const uint32_t src =
                    *(const uint32_t*)(A + (size_t)(rr < M ? rr : M - 1) * a_ld + kt + 4 * d);
                s_a[(size_t)row * kPitch + d] = src;
            }
        }
        const long long c1 = sample ? __clock64() : 0;
        if constexpr (VARIANT != 3 && VARIANT != 4 && VARIANT != 5) __syncthreads();
        const long long c2 = sample ? __clock64() : 0;

        long long w0 = 0, w1 = 0;
        #pragma unroll
        for (int i = 0; i < kMT; ++i) {
            const uint32_t* base = (VARIANT == 5) ? s_a + (size_t)wave * kMT * 16 * kPitch : s_a;
            const uint32_t* ap = base + (size_t)(i * 16 + r) * kPitch;
            v8int sub = v8int{0,0,0,0,0,0,0,0};
            const long long b0 = sample ? __clock64() : 0;
            for (int k = 0; k < kSB; k += 16) {
                const uint4 aq = *(const uint4*)(ap + k / 4);
                /* VARIANT 1 drops the MAC but keeps the load, so its cost stands alone; VARIANT 2
                 * keeps the MAC but reads the weight from a register, so the compute stands alone. */
                uint4 bq;
                if constexpr (VARIANT == 2) {
                    bq = make_uint4(1u, 2u, 3u, 4u);
                } else {
                    bq = *(const uint4*)(w + kt + k);
                }
                if constexpr (VARIANT != 1) {
                    sub = wmma_i8(v4int{(int)aq.x,(int)aq.y,(int)aq.z,(int)aq.w},
                                  v4int{(int)bq.x,(int)bq.y,(int)bq.z,(int)bq.w}, sub);
                } else {
                    sub[0] += (int)(bq.x ^ aq.x);
                }
            }
            const long long b1 = sample ? __clock64() : 0;
            w0 = b0; w1 = b1;

            float t[8];
            #pragma unroll
            for (int g2 = 0; g2 < 8; ++g2) {
                const int m = mbase + i * 16 + g2 * 2 + (int)(lane >> 4);
                t[g2] = (float)sub[g2] * As[(size_t)(m < M ? m : M - 1) * kGroups + g];
            }
            const float sbv = __uint_as_float((uint32_t)Bs[(size_t)n_real * kGroups + g] << 16);
            #pragma unroll
            for (int g2 = 0; g2 < 8; ++g2) acc[i][g2] = acc[i][g2] + t[g2] * sbv;
        }
        const long long c3 = sample ? __clock64() : 0;

        if (sample) {
            t_stage = c1 - c0;
            t_bar   = c2 - c1;
            t_work  = w1 - w0;
            t_fold  = (c3 - c2) - (w1 - w0);
        }
    }

    const int keep = n0 < (uint32_t)N;
    #pragma unroll
    for (int i = 0; i < kMT; ++i)
        #pragma unroll
        for (int g2 = 0; g2 < 8; ++g2) {
            const int m = mbase + i * 16 + g2 * 2 + (int)(lane >> 4);
            if (keep && m < M)
                Y[(size_t)m * y_ld + n0] = (uint16_t)(__builtin_bit_cast(uint32_t, acc[i][g2]) >> 16);
        }

    if (tid == 0) {
        Stage s;
        s.t[0] = t_stage; s.t[1] = t_bar; s.t[2] = t_work; s.t[3] = t_fold;
        out[blockIdx.x * kWaves + wave] = s;
    }
}

static int8_t*   gA  = nullptr; static float*    gAs = nullptr;
static uint8_t*  gB  = nullptr; static uint16_t* gBs = nullptr;
static uint16_t* gY  = nullptr; static Stage*    gOut = nullptr;
static const int gM = 8, gN = kN, gK = kK;
static const int gBlocks = kN / (kWaves * 16);   // 96, the engine's grid

template <int V>
static double run(const char* name, Stage* host) {
    stages_kernel<V><<<gBlocks, kThreads>>>(gA, gAs, gB, gBs, gY, gM, gN, gK, kK, kN, gOut);
    CHECK(hipDeviceSynchronize());
    hipEvent_t e0, e1;
    hipEventCreate(&e0); hipEventCreate(&e1);
    hipEventRecord(e0);
    for (int rep = 0; rep < 5; ++rep)
        stages_kernel<V><<<gBlocks, kThreads>>>(gA, gAs, gB, gBs, gY, gM, gN, gK, kK, kN, gOut);
    hipEventRecord(e1);
    hipEventSynchronize(e1);
    float ms = 0;
    hipEventElapsedTime(&ms, e0, e1);
    hipEventDestroy(e0); hipEventDestroy(e1);
    CHECK(hipMemcpy(host, gOut, (size_t)gBlocks * kWaves * sizeof(Stage), hipMemcpyDeviceToHost));
    const double us = ms * 1000.0 / 5.0;
    printf("%-12s %8.1f", name, us);
    return us;
}

int main() {
    hipDeviceProp_t p{};
    CHECK(hipGetDeviceProperties(&p, 0));
    printf("device : %s   CUs %d   clock %.0f MHz\n", p.name, p.multiProcessorCount, p.clockRate / 1000.0);
    printf("shape  : M=%d N=%d K=%d   grid %d blocks x %d = %d waves\n\n",
           gM, gN, gK, gBlocks, kThreads, gBlocks * kThreads / 32);

    CHECK(hipMalloc(&gA, (size_t)gM * kK));
    CHECK(hipMalloc(&gAs, (size_t)gM * kGroups * sizeof(float)));
    CHECK(hipMalloc(&gB, (size_t)kN * kK));
    CHECK(hipMalloc(&gBs, (size_t)kN * kGroups * sizeof(uint16_t)));
    CHECK(hipMalloc(&gY, (size_t)gM * kN * sizeof(uint16_t)));
    CHECK(hipMalloc(&gOut, (size_t)gBlocks * kWaves * sizeof(Stage)));
    CHECK(hipMemset(gA, 1, (size_t)gM * kK));
    CHECK(hipMemset(gAs, 0, (size_t)gM * kGroups * sizeof(float)));
    CHECK(hipMemset(gB, 1, (size_t)kN * kK));
    CHECK(hipMemset(gBs, 0, (size_t)kN * kGroups * sizeof(uint16_t)));

    Stage* h = (Stage*)malloc((size_t)gBlocks * kWaves * sizeof(Stage));
    printf("%-12s %8s\n", "variant", "us/launch");
    const double u_full = run<0>("full", h);
    Stage s_full = h[0];
    const double u_nomma = run<1>("no_mma", h);
    const double u_now   = run<2>("no_weight", h);
    const double u_nost  = run<3>("no_stage", h);
    const double u_nobar = run<4>("no_barrier", h);
    const double u_perw  = run<5>("per_wave", h);
    const double u_nofold = run<6>("no_fold", h);
    const double u_engfold = run<7>("eng_fold", h);

    printf("\n=== block 0 wave 0, one group (clk; 2431 MHz -> clk/2.431 = ns)\n");
    printf("%-12s %10s %10s %10s %10s\n", "variant", "stage_a", "barrier", "w+mma", "fold");
    printf("%-12s %10lld %10lld %10lld %10lld\n", "full",
           s_full.t[0], s_full.t[1], s_full.t[2], s_full.t[3]);
    const long long tot = s_full.t[0] + s_full.t[1] + s_full.t[2] + s_full.t[3];
    printf("%-12s %9.1f%% %9.1f%% %9.1f%% %9.1f%%\n", "  share",
           100.0*s_full.t[0]/tot, 100.0*s_full.t[1]/tot,
           100.0*s_full.t[2]/tot, 100.0*s_full.t[3]/tot);

    printf("\n=== what each variant costs\n");
    printf("  full        %7.1f us   24 MB / %.1f us = %.0f GB/s\n",
           u_full, u_full, (double)kN*kK / (u_full*1e-6) / 1e9);
    printf("  no_mma      %7.1f us   the weight read alone\n", u_nomma);
    printf("  no_weight   %7.1f us   the compute alone (weight from a register)\n", u_now);
    printf("  no_stage    %7.1f us   no activation staging, no barrier\n", u_nost);
    printf("  no_barrier  %7.1f us   activation staged, barrier dropped (racy, timing only)\n", u_nobar);
    printf("  per_wave    %7.1f us   each wave stages its own copy: no barrier, correct\n", u_perw);
    printf("  no_fold     %7.1f us   the scale load and the eight-term fold dropped\n", u_nofold);
    printf("  eng_fold    %7.1f us   the engine's asm fold with s_waitcnt vmcnt(0)\n", u_engfold);
    printf("\n=== references\n");
    printf("  engine, same shape                 148 us / 170 GB/s\n");
    printf("  pure streaming read                887 GB/s\n");
    printf("  one-lane-row read, no arithmetic   435 GB/s\n");

    hipFree(gA); hipFree(gAs); hipFree(gB); hipFree(gBs); hipFree(gY); hipFree(gOut);
    free(h);
    return 0;
}
