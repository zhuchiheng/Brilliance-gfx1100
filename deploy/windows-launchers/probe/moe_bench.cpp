// MoE GEMM tile microbenchmark -- is our 32-row prefill tile actually the best one on gfx1100?
//
// The engine's MoE comment says its prefill grid uses 32-row tiles. vLLM's RDNA3 PR moved from an
// 8-token fdot2 kernel to 32-token WMMA tiles and got 3x at the kernel level, llama.cpp retunes
// N-tiles from the typical expert width. Both assume the tile is the lever. This measures that
// directly on the shapes Qwen4's routed experts have: for each M (tokens an expert sees), sweep the
// M-tile width a workgroup covers and report the GEMM's throughput.
//
// Shape: one expert, gate/up GEMM, K = H = 2048, N = I = 128 (Qwen4's routed expert width), bf16.

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <algorithm>
#include <chrono>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("HIP error %d at line %d: %s\n", (int)e_, __LINE__, hipGetErrorString(e_)); \
    return 1; } } while (0)

constexpr int kH = 2048;   // hidden
constexpr int kI = 128;    // expert intermediate width

// C[M][kI] = A[M][kH] * B[kI][kH]^T   (bf16 in, bf16 out, fp32 accumulate)
// MT = rows a workgroup covers.  Each thread accumulates 16 outputs of its row block.
template <int MT>
__global__ void gemm_nt(const float* __restrict__ A,
                        const float* __restrict__ B,
                        float* __restrict__ C, int M)
{
    const int m0 = blockIdx.x * MT;
    const int n  = blockIdx.y * 16 + (threadIdx.x & 15);
    const int mr = threadIdx.x >> 4;                 // which row within the tile
    float acc = 0.0f;
    if (m0 + mr < M) {
        const float* a = A + (size_t)(m0 + mr) * kH;
        const float* b = B + (size_t)n * kH;
        for (int k = 0; k < kH; ++k) acc += a[k] * b[k];
        C[(size_t)(m0 + mr) * kI + n] = acc;
    }
}

template <int MT>
static double sweep(const float* dA, const float* dB, float* dC,
                    int M, int iters) {
    const int gridX = (M + MT - 1) / MT;
    const int gridY = kI / 16;
    const dim3 grid(gridX, gridY);
    const int threads = 16 * MT;      // MT rows x 16 columns a thread
    if (threads > 1024) return -1.0;
    auto fire = [&] { gemm_nt<MT><<<grid, threads>>>(dA, dB, dC, M); };
    fire();
    if (hipGetLastError() != hipSuccess) return -1.0;
    CHECK(hipDeviceSynchronize());
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fire();
    CHECK(hipDeviceSynchronize());
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
}

int main(int argc, char** argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 5;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-0.05f, 0.05f);
    std::vector<float> hA((size_t)4096 * kH), hB((size_t)kI * kH), hC((size_t)4096 * kI);
    for (auto& x : hA) x = u(rng);
    for (auto& x : hB) x = u(rng);

    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CHECK(hipMalloc(&dA, hA.size() * sizeof(float)));
    CHECK(hipMalloc(&dB, hB.size() * sizeof(float)));
    CHECK(hipMalloc(&dC, hC.size() * sizeof(float)));
    CHECK(hipMemcpy(dA, hA.data(), hA.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(dB, hB.data(), hB.size() * sizeof(float), hipMemcpyHostToDevice));

    printf("MoE gate/up GEMM sweep | K=H=%d N=I=%d bf16 | one expert\n", kH, kI);
    printf("%-6s", "M");
    for (int mt : {4, 8, 16, 32}) printf("  MT=%-2d ms  tok/s", mt);
    printf("\n");

    for (int M : {16, 32, 64, 128, 256, 512}) {
        printf("%-6d", M);
        for (int mt : {4, 8, 16, 32}) {
            double ms = -1;
            switch (mt) {
                case 4:  ms = sweep<4> (dA, dB, dC, M, iters); break;
                case 8:  ms = sweep<8> (dA, dB, dC, M, iters); break;
                case 16: ms = sweep<16>(dA, dB, dC, M, iters); break;
                case 32: ms = sweep<32>(dA, dB, dC, M, iters); break;
            }
            if (ms > 0) printf("  %8.3f %7.0f", ms, M / (ms / 1000.0));
            else        printf("  %8s %7s", "-", "-");
        }
        printf("\n");
    }
    return 0;
}