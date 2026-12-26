// wmma_peak_f16acc.hip -- the f16-ACCUMULATOR twin of wmma_peak.hip / wmma_peak_bf16.hip.
//
// Measured today on this card, same method: bf16/f32-acc = 136.7 TFLOPS, int8 = 131.6 TOPS --
// the two fp32-acc/i32 tiles run at the SAME rate, which kills the W8A8 prefill plan
// (docs/probe-results.md 214). The remaining 2x candidate is the half-precision accumulator:
// on CDNA the f16-acc tiles issue at double the f32-acc rate; nobody has measured it here.
// r3d_common.h declares wmma_f16acc (L247) but no kernel uses it.
//
// CAUTION the engine must carry if this is fast: OSEL=false keeps the live results in the even
// halves of the 16-element accumulator (8 VGPRs x 2); the odd half is untouched. f16 accumulation
// also loses mantissa over a K chain -- a real kernel would chunk the accumulation. This probe
// only measures the issue rate. Each WMMA is still one 16x16x16 tile = 8192 flops.

#include <hip/hip_runtime.h>
#include <cstdio>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("HIP error %d at line %d: %s\n", (int)e_, __LINE__, hipGetErrorString(e_)); \
    return 1; } } while (0)

typedef _Float16 v16half __attribute__((ext_vector_type(16)));

__device__ __forceinline__ v16half wmma_f16acc(const v16half& a, const v16half& b, const v16half& c)
{ return __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a, b, c, false); }

#define ITERS 4096

#define FRAG_H(v, s) do { \
    v = v16half(); \
    _Pragma("clang unroll 16") \
    for (int i = 0; i < 16; ++i) v[i] = (float)(s) + (float)(i % 8); \
} while (0)

__global__ void peak_acc1(float* out, int seed) {
    v16half a, b, d; FRAG_H(a, seed); FRAG_H(b, seed + 1); FRAG_H(d, 0);
    for (int it = 0; it < ITERS; ++it) d = wmma_f16acc(a, b, d);
    float s = 0;
#pragma unroll
    for (int i = 0; i < 16; i += 2) s += (float)d[i];
    if (s == 1e30f) out[0] = s;
}

__global__ void peak_acc2(float* out, int seed) {
    v16half a, b, d0, d1; FRAG_H(a, seed); FRAG_H(b, seed + 1); FRAG_H(d0, 0); d1 = d0;
    for (int it = 0; it < ITERS; ++it) { d0 = wmma_f16acc(a, b, d0); d1 = wmma_f16acc(a, b, d1); }
    float s = 0;
#pragma unroll
    for (int i = 0; i < 16; i += 2) s += (float)d0[i] + (float)d1[i];
    if (s == 1e30f) out[0] = s;
}

__global__ void peak_acc4(float* out, int seed) {
    v16half a, b, d0, d1, d2, d3;
    FRAG_H(a, seed); FRAG_H(b, seed + 1); FRAG_H(d0, 0); d1 = d0; d2 = d0; d3 = d0;
    for (int it = 0; it < ITERS; ++it) {
        d0 = wmma_f16acc(a, b, d0); d1 = wmma_f16acc(a, b, d1);
        d2 = wmma_f16acc(a, b, d2); d3 = wmma_f16acc(a, b, d3);
    }
    float s = 0;
#pragma unroll
    for (int i = 0; i < 16; i += 2) s += (float)d0[i] + (float)d1[i] + (float)d2[i] + (float)d3[i];
    if (s == 1e30f) out[0] = s;
}

__global__ void peak_acc8(float* out, int seed) {
    v16half a, b, d0, d1, d2, d3, d4, d5, d6, d7;
    FRAG_H(a, seed); FRAG_H(b, seed + 1); FRAG_H(d0, 0);
    d1 = d0; d2 = d0; d3 = d0; d4 = d0; d5 = d0; d6 = d0; d7 = d0;
    for (int it = 0; it < ITERS; ++it) {
        d0 = wmma_f16acc(a, b, d0); d1 = wmma_f16acc(a, b, d1);
        d2 = wmma_f16acc(a, b, d2); d3 = wmma_f16acc(a, b, d3);
        d4 = wmma_f16acc(a, b, d4); d5 = wmma_f16acc(a, b, d5);
        d6 = wmma_f16acc(a, b, d6); d7 = wmma_f16acc(a, b, d7);
    }
    float s = 0;
#pragma unroll
    for (int i = 0; i < 16; i += 2)
        s += (float)(d0[i] + d1[i] + d2[i] + d3[i] + d4[i] + d5[i] + d6[i] + d7[i]);
    if (s == 1e30f) out[0] = s;
}

static float* g_out = nullptr;

static void launch(int acc, int blocks) {
    switch (acc) {
        case 1: peak_acc1<<<blocks, 64>>>(g_out, 1); break;
        case 2: peak_acc2<<<blocks, 64>>>(g_out, 1); break;
        case 4: peak_acc4<<<blocks, 64>>>(g_out, 1); break;
        default: peak_acc8<<<blocks, 64>>>(g_out, 1); break;
    }
}

int main() {
    hipDeviceProp_t prop{};
    CHECK(hipGetDeviceProperties(&prop, 0));
    printf("device : %s\n", prop.name);
    printf("clock  : %d MHz (reported max)\n", prop.clockRate / 1000);
    printf("\n=== f16-accumulator WMMA (v_mmac_f16_16x16x16_f16), fragments in registers, nothing else\n");
    printf("  ACC   blocks   ms       TFLOPS\n");

    CHECK(hipMalloc(&g_out, sizeof(float)));
    const int blockCounts[] = { 192, 384, 768, 1536, 3072 };
    for (int acc : { 1, 2, 4, 8 }) {
        for (int bi = 0; bi < 5; ++bi) {
            const int blocks = blockCounts[bi];
            launch(acc, blocks);
            CHECK(hipDeviceSynchronize());
            hipEvent_t e0, e1;
            CHECK(hipEventCreate(&e0)); CHECK(hipEventCreate(&e1));
            CHECK(hipEventRecord(e0));
            for (int rep = 0; rep < 3; ++rep) launch(acc, blocks);
            CHECK(hipEventRecord(e1));
            CHECK(hipDeviceSynchronize());
            float ms = 0.f;
            CHECK(hipEventElapsedTime(&ms, e0, e1));
            ms /= 3.f;
            const double flops = (double)blocks * 2.0 * ITERS * acc * 8192.0;
            printf("  %-4d  %-7d  %-8.3f %.1f\n", acc, blocks, ms, flops / (ms * 1e-3) / 1e12);
            CHECK(hipEventDestroy(e0)); CHECK(hipEventDestroy(e1));
        }
    }
    CHECK(hipGetLastError());
    CHECK(hipFree(g_out));
    return 0;
}
