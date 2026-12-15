// wmma_peak_bf16.hip -- the bf16 twin of wmma_peak.hip: same launch shapes, same loop,
// __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32 instead of the iu8 one. Run back to back with the
// int8 probe (measured best 131.6 TOPS at acc8/3072) to get the instruction-level rate ratio of
// the two formats on THIS card, which is the denominator of any W8A8 plan.
//
// Fragments stay in registers and are never reloaded, so the loop is the MAC and nothing else.
// Each bf16/fp32 WMMA (16x16x16) is 2*16*16*16 = 8192 flops, the same tile as the int8 one, so
// TOPS are directly comparable.

#include <hip/hip_runtime.h>
#include <cstdio>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("HIP error %d at line %d: %s\n", (int)e_, __LINE__, hipGetErrorString(e_)); \
    return 1; } } while (0)

typedef float v8float __attribute__((ext_vector_type(8)));
typedef short v16short __attribute__((ext_vector_type(16)));

__device__ __forceinline__ v8float wmma_bf16(const v16short& a, const v16short& b, const v8float& c)
{ return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c); }

#define ITERS 4096

// bf16 fragments: two bf16 per 32-bit lane, 8 lanes per fragment operand.
#define FRAG_INIT(v, s) v = v16short{ (short)(s), (short)((s)+1), (short)((s)+2), (short)((s)+3), \
    (short)((s)+4), (short)((s)+5), (short)((s)+6), (short)((s)+7), (short)(s), (short)((s)+1), \
    (short)((s)+2), (short)((s)+3), (short)((s)+4), (short)((s)+5), (short)((s)+6), (short)((s)+7) }
#define ACC0 v8float d0 = v8float{0,0,0,0,0,0,0,0}

__global__ void peak_acc1(float* out, int seed) {
    v16short a, b; FRAG_INIT(a, seed); FRAG_INIT(b, seed + 1);
    ACC0;
    for (int it = 0; it < ITERS; ++it) d0 = wmma_bf16(a, b, d0);
    float s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += d0[i];
    if (s == 1e30f) out[0] = s;
}

__global__ void peak_acc2(float* out, int seed) {
    v16short a, b; FRAG_INIT(a, seed); FRAG_INIT(b, seed + 1);
    ACC0; v8float d1 = d0;
    for (int it = 0; it < ITERS; ++it) { d0 = wmma_bf16(a, b, d0); d1 = wmma_bf16(a, b, d1); }
    float s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += d0[i] + d1[i];
    if (s == 1e30f) out[0] = s;
}

__global__ void peak_acc4(float* out, int seed) {
    v16short a, b; FRAG_INIT(a, seed); FRAG_INIT(b, seed + 1);
    ACC0; v8float d1 = d0, d2 = d0, d3 = d0;
    for (int it = 0; it < ITERS; ++it) {
        d0 = wmma_bf16(a, b, d0); d1 = wmma_bf16(a, b, d1);
        d2 = wmma_bf16(a, b, d2); d3 = wmma_bf16(a, b, d3);
    }
    float s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += d0[i] + d1[i] + d2[i] + d3[i];
    if (s == 1e30f) out[0] = s;
}

__global__ void peak_acc8(float* out, int seed) {
    v16short a, b; FRAG_INIT(a, seed); FRAG_INIT(b, seed + 1);
    ACC0; v8float d1 = d0, d2 = d0, d3 = d0, d4 = d0, d5 = d0, d6 = d0, d7 = d0;
    for (int it = 0; it < ITERS; ++it) {
        d0 = wmma_bf16(a, b, d0); d1 = wmma_bf16(a, b, d1);
        d2 = wmma_bf16(a, b, d2); d3 = wmma_bf16(a, b, d3);
        d4 = wmma_bf16(a, b, d4); d5 = wmma_bf16(a, b, d5);
        d6 = wmma_bf16(a, b, d6); d7 = wmma_bf16(a, b, d7);
    }
    float s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i)
        s += d0[i] + d1[i] + d2[i] + d3[i] + d4[i] + d5[i] + d6[i] + d7[i];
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
    printf("CUs    : %d   wave%zu\n", prop.multiProcessorCount, prop.warpSize);
    printf("clock  : %d MHz (reported max)\n", prop.clockRate / 1000);
    printf("\n=== bf16 WMMA (v_mmac_f32_16x16x16_bf16), fragments in registers, nothing else\n");
    printf("  ACC   blocks   waves/CU  ms       TFLOPS\n");

    CHECK(hipMalloc(&g_out, sizeof(float)));
    const int blockCounts[] = { 192, 384, 768, 1536, 3072 };
    const int wavesPerCU[] = { 8, 16, 32, 64, 128 };
    for (int acc : { 1, 2, 4, 8 }) {
        for (int bi = 0; bi < 5; ++bi) {
            const int blocks = blockCounts[bi];
            launch(acc, blocks);               // warm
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
            // one WMMA = 8192 flops; per launch, per wave: ITERS * acc; waves = blocks * 2 (64 threads)
            const double flops = (double)blocks * 2.0 * ITERS * acc * 8192.0;
            printf("  %-4d  %-7d  %-9d  %-8.3f %.1f\n", acc, blocks, wavesPerCU[bi], ms, flops / (ms * 1e-3) / 1e12);
            CHECK(hipEventDestroy(e0)); CHECK(hipEventDestroy(e1));
        }
    }
    CHECK(hipGetLastError());
    CHECK(hipFree(g_out));
    return 0;
}
