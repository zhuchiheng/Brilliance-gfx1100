// wmma_peak.cpp -- what can gfx1100's int8 WMMA actually do?
//
// The engine's int8 trunk GEMM (libr3d/r3d_gemm_i8a8.hip) measures ~70 TOPS on every shape it
// serves. Is that the kernel, or the instruction?
//
// The instruction is `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32` (r3d_common.h L239): a
// 16x16x16 tile, NOT 16x16x32. So one WMMA is 2*16*16*16 = 8192 flop. A wave issues one a
// cycle per SIMD on gfx11, and a CU has 4 SIMDs:
//   96 CU * 4 SIMD * 8192 flop * clock
// At 2.5 GHz that is 7.9 TOPS... which cannot be right either, so the clock and the
// issue rate both need measuring rather than assuming. That is what this does.
//
// Fragments stay in registers and are never reloaded, so the loop is the MAC and nothing
// else. Four accumulator counts: with one, each WMMA waits for the previous result; with
// more, the issue overlaps. The best of them is the instruction's throughput here.

#include <hip/hip_runtime.h>
#include <cstdio>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("HIP error %d at line %d: %s\n", (int)e_, __LINE__, hipGetErrorString(e_)); \
    return 1; } } while (0)

typedef int v4int __attribute__((ext_vector_type(4)));
typedef int v8int __attribute__((ext_vector_type(8)));

// The engine's own wrapper, copied so this measures the same instruction it does.
__device__ __forceinline__ v8int wmma_i8(const v4int& a, const v4int& b, const v8int& c)
{ return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, 0); }

#define ITERS 4096

__global__ void peak_acc1(int* out, int seed) {
    v4int a, b; v8int d;
    a = v4int{seed, seed + 1, seed + 2, seed + 3};
    b = v4int{seed - 1, seed - 2, seed - 3, seed - 4};
    d = v8int{0, 0, 0, 0, 0, 0, 0, 0};
    for (int it = 0; it < ITERS; ++it) d = wmma_i8(a, b, d);
    int s = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s += d[i];
    if (s == 0x7fffffff) out[0] = s;
}

__global__ void peak_acc2(int* out, int seed) {
    v4int a, b; v8int d0, d1;
    a = v4int{seed, seed + 1, seed + 2, seed + 3};
    b = v4int{seed - 1, seed - 2, seed - 3, seed - 4};
    d0 = v8int{0, 0, 0, 0, 0, 0, 0, 0};
    d1 = v8int{0, 0, 0, 0, 0, 0, 0, 0};
    for (int it = 0; it < ITERS; ++it) { d0 = wmma_i8(a, b, d0); d1 = wmma_i8(a, b, d1); }
    int s = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s += d0[i] + d1[i];
    if (s == 0x7fffffff) out[0] = s;
}

__global__ void peak_acc4(int* out, int seed) {
    v4int a, b; v8int d0, d1, d2, d3;
    a = v4int{seed, seed + 1, seed + 2, seed + 3};
    b = v4int{seed - 1, seed - 2, seed - 3, seed - 4};
    d0 = v8int{0,0,0,0,0,0,0,0}; d1 = d0; d2 = d0; d3 = d0;
    for (int it = 0; it < ITERS; ++it) {
        d0 = wmma_i8(a, b, d0); d1 = wmma_i8(a, b, d1);
        d2 = wmma_i8(a, b, d2); d3 = wmma_i8(a, b, d3);
    }
    int s = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s += d0[i] + d1[i] + d2[i] + d3[i];
    if (s == 0x7fffffff) out[0] = s;
}

__global__ void peak_acc8(int* out, int seed) {
    v4int a, b; v8int d0, d1, d2, d3, d4, d5, d6, d7;
    a = v4int{seed, seed + 1, seed + 2, seed + 3};
    b = v4int{seed - 1, seed - 2, seed - 3, seed - 4};
    d0 = v8int{0,0,0,0,0,0,0,0}; d1 = d0; d2 = d0; d3 = d0;
    d4 = d0; d5 = d0; d6 = d0; d7 = d0;
    for (int it = 0; it < ITERS; ++it) {
        d0 = wmma_i8(a, b, d0); d1 = wmma_i8(a, b, d1);
        d2 = wmma_i8(a, b, d2); d3 = wmma_i8(a, b, d3);
        d4 = wmma_i8(a, b, d4); d5 = wmma_i8(a, b, d5);
        d6 = wmma_i8(a, b, d6); d7 = wmma_i8(a, b, d7);
    }
    int s = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        s += d0[i] + d1[i] + d2[i] + d3[i] + d4[i] + d5[i] + d6[i] + d7[i];
    if (s == 0x7fffffff) out[0] = s;
}

static int* g_out = nullptr;

static void launch(int acc, int blocks) {
    switch (acc) {
        case 1: peak_acc1<<<blocks, 64>>>(g_out, 1); break;
        case 2: peak_acc2<<<blocks, 64>>>(g_out, 1); break;
        case 4: peak_acc4<<<blocks, 64>>>(g_out, 1); break;
        default: peak_acc8<<<blocks, 64>>>(g_out, 1); break;
    }
}

// blocks * 64 threads = blocks * 2 waves. Each wave issues ACC * ITERS WMMAs.
// One WMMA is 2*16*16*16 = 8192 flop.
static double time_one(int acc, int blocks, double* ms_out) {
    hipEvent_t t0, t1;
    hipEventCreate(&t0);
    hipEventCreate(&t1);
    launch(acc, blocks);            // warm-up: cold caches must not land in the timed run
    hipDeviceSynchronize();

    hipEventRecord(t0);
    launch(acc, blocks);
    hipEventRecord(t1);
    hipEventSynchronize(t1);
    float ms = 0;
    hipEventElapsedTime(&ms, t0, t1);
    hipEventDestroy(t0);
    hipEventDestroy(t1);
    *ms_out = ms;

    const double waves = blocks * 2.0;
    const double wmmas = waves * (double)acc * (double)ITERS;
    const double flops = wmmas * 2.0 * 16.0 * 16.0 * 16.0;
    return flops / (ms * 1e-3) / 1e12;
}

int main() {
    hipDeviceProp_t p{};
    CHECK(hipGetDeviceProperties(&p, 0));
    printf("device : %s\n", p.name);
    printf("CUs    : %d   SIMDs/CU 4   wave32\n", p.multiProcessorCount);
    printf("clock  : %.0f MHz (reported max)\n", p.clockRate / 1000.0);
    CHECK(hipMalloc(&g_out, sizeof(int)));

    const int cus = p.multiProcessorCount;
    printf("\n=== int8 WMMA (v_mmac_i32_16x16x16_iu8), fragments in registers, nothing else\n");
    printf("%-5s %-8s %-9s %-8s %s\n", "ACC", "blocks", "waves/CU", "ms", "TOPS");

    double best = 0; int best_acc = 0, best_blocks = 0; double best_ms = 0;
    for (int acc : {1, 2, 4, 8}) {
        for (int mult : {4, 8, 16, 32, 64}) {
            const int blocks = cus * mult;
            double ms = 0;
            const double tops = time_one(acc, blocks, &ms);
            if (tops > best) { best = tops; best_acc = acc; best_blocks = blocks; best_ms = ms; }
            printf("%-5d %-8d %-9.1f %-8.3f %.1f\n", acc, blocks, blocks * 2.0 / cus, ms, tops);
        }
        printf("\n");
    }

    // What one WMMA a cycle per SIMD would give at the measured rate.
    const double measured_clk_ghz = (best > 0 && best_ms > 0)
        ? best * 1e12 / ((double)cus * 4.0 * 8192.0) / 1e9 : 0;

    printf("=== best: ACC=%d blocks=%d -> %.1f TOPS\n", best_acc, best_blocks, best);
    printf("    at that rate a wave retires %.2f WMMA/cycle/SIMD if the clock is %.2f GHz\n",
           best * 1e12 / ((double)cus * 4.0 * 8192.0 * measured_clk_ghz * 1e9),
           measured_clk_ghz);
    printf("\n=== reference\n");
    printf("  engine's int8 trunk GEMM, every shape measured: ~70 TOPS\n");
    printf("  a wave issuing 1 WMMA/cycle at 2.5 GHz:          %.1f TOPS\n",
           96.0 * 4.0 * 8192.0 * 2.5e9 / 1e12);

    hipFree(g_out);
    return 0;
}
