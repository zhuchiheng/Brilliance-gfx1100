// tile-union attention microbenchmark -- the shape of Qwen4's QSA prefill on gfx1100.
//
// Our attention issues one query row per token; each row independently gathers the blocks its
// indexer selected. SGLang's QSA prefill calls that a "single-query-per-CTA bandwidth wall" and
// shares one gather across a tile of queries. A 2048-token chunk here selects a union of ~512
// blocks (measured in the engine), so sharing should pay off at least as well.
//
//   A  one query row per workgroup; each gathers the union itself
//   B  eight query rows per workgroup, one warp a row: the block staged once into LDS and reused
//      by all eight rows, and every row's scores/accumulation running concurrently
//
// Version note: an earlier B looped the eight rows inside 256 threads -- every reduce then stalled
// all eight rows behind one barrier and B came out 18% SLOWER than A. One warp a row is what makes
// the sharing pay, and it is the same shape SGLang describes (a tile of queries over one gather).
//
// No softmax: it costs the same in both and would only blur the ratio.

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

constexpr int kHeadDim  = 256;
constexpr int kGqa      = 8;    // rows per tile in B == warps per workgroup
constexpr int kBlockTok = 4;
constexpr int kUnionBlk = 512;
constexpr int kNq       = 2048;

__global__ void attn_row(
    const float* __restrict__ q, const float* __restrict__ kv,
    const int* __restrict__ blocks, float* __restrict__ out)
{
    const int row = blockIdx.x;
    extern __shared__ float smem[];
    float* qv  = smem;
    float* acc = qv + kHeadDim;
    __shared__ float red[256];

    for (int i = threadIdx.x; i < kHeadDim; i += blockDim.x) {
        qv[i] = q[(size_t)row * kHeadDim + i];
        acc[i] = 0.0f;
    }
    __syncthreads();

    for (int b = 0; b < kUnionBlk; ++b) {
        const float* base = kv + (size_t)blocks[b] * kBlockTok * 2 * kHeadDim;
        for (int t = 0; t < kBlockTok; ++t) {
            const float* k = base + (size_t)t * 2 * kHeadDim;
            const float* v = k + kHeadDim;
            float dot = 0.0f;
            for (int i = threadIdx.x; i < kHeadDim; i += blockDim.x) dot += qv[i] * k[i];
            red[threadIdx.x] = dot;
            __syncthreads();
            for (int step = blockDim.x / 2; step > 0; step >>= 1) {
                if (threadIdx.x < step) red[threadIdx.x] += red[threadIdx.x + step];
                __syncthreads();
            }
            const float w = red[0];
            __syncthreads();
            for (int i = threadIdx.x; i < kHeadDim; i += blockDim.x) acc[i] += w * v[i];
            __syncthreads();
        }
    }
    for (int i = threadIdx.x; i < kHeadDim; i += blockDim.x)
        out[(size_t)row * kHeadDim + i] = acc[i];
}

// One warp a query row: 32 lanes cover head_dim 256 at 8 elements a lane, the block's K/V staged
// once in LDS and read by all eight warps, a warp-level reduce with no block barrier in the inner
// loop.
__global__ void attn_tile(
    const float* __restrict__ q, const float* __restrict__ kv,
    const int* __restrict__ blocks, float* __restrict__ out)
{
    const int row0 = blockIdx.x * kGqa;
    const int warp = threadIdx.x >> 5;      // which row of the tile
    const int lane = threadIdx.x & 31;
    const int row  = row0 + warp;

    extern __shared__ float smem[];
    float* stage = smem;                              // [kBlockTok][2*kHeadDim]
    float* qv    = stage + kBlockTok * 2 * kHeadDim;  // [kGqa][kHeadDim]
    float* acc   = qv + kGqa * kHeadDim;              // [kGqa][kHeadDim]

    for (int i = lane; i < kHeadDim; i += 32)
        qv[(size_t)warp * kHeadDim + i] = q[(size_t)row * kHeadDim + i];
    for (int i = lane; i < kHeadDim; i += 32)
        acc[(size_t)warp * kHeadDim + i] = 0.0f;
    __syncthreads();

    for (int b = 0; b < kUnionBlk; ++b) {
        const float* base = kv + (size_t)blocks[b] * kBlockTok * 2 * kHeadDim;
        // One cooperative stage of this block, shared by all eight rows.
        for (int i = threadIdx.x; i < kBlockTok * 2 * kHeadDim; i += blockDim.x) stage[i] = base[i];
        __syncthreads();
        for (int t = 0; t < kBlockTok; ++t) {
            const float* k = stage + (size_t)t * 2 * kHeadDim;
            const float* v = k + kHeadDim;
            const float* qr = qv + (size_t)warp * kHeadDim;
            float dot = 0.0f;
            for (int i = lane, j = 0; i < kHeadDim; i += 32, ++j) dot += qr[i] * k[i];
            // warp reduce, no block barrier
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down(dot, off, 32);
            dot = __shfl(dot, 0, 32);
            float* ar = acc + (size_t)warp * kHeadDim;
            for (int i = lane; i < kHeadDim; i += 32) ar[i] += dot * v[i];
        }
        __syncthreads();
    }
    for (int i = lane; i < kHeadDim; i += 32)
        out[(size_t)row * kHeadDim + i] = acc[(size_t)warp * kHeadDim + i];
}

int main(int argc, char** argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 5;
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);

    std::vector<float> hq((size_t)kNq * kHeadDim);
    for (auto& x : hq) x = u(rng);
    const size_t kvFloats = (size_t)kUnionBlk * kBlockTok * 2 * kHeadDim;
    std::vector<float> hkv(kvFloats);
    for (auto& x : hkv) x = u(rng);

    // A permutation of the blocks that exist: scattered access order, no out-of-range reads.
    std::vector<int> hblocks(kUnionBlk);
    for (int i = 0; i < kUnionBlk; ++i) hblocks[i] = i;
    std::shuffle(hblocks.begin(), hblocks.end(), rng);

    float *dq = nullptr, *dkv = nullptr, *dout = nullptr;
    int* dblocks = nullptr;
    CHECK(hipMalloc(&dq, hq.size() * sizeof(float)));
    CHECK(hipMalloc(&dkv, hkv.size() * sizeof(float)));
    CHECK(hipMalloc(&dout, (size_t)kNq * kHeadDim * sizeof(float)));
    CHECK(hipMalloc(&dblocks, kUnionBlk * sizeof(int)));
    CHECK(hipMemcpy(dq, hq.data(), hq.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(dkv, hkv.data(), hkv.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(dblocks, hblocks.data(), kUnionBlk * sizeof(int), hipMemcpyHostToDevice));

    const size_t smemA = (2 * kHeadDim) * sizeof(float);
    const size_t smemB = (kBlockTok * 2 * kHeadDim + 2 * kGqa * kHeadDim) * sizeof(float);

    printf("tile-union attention probe | Nq=%d G=%d HD=%d union=%d | %d iters\n",
           kNq, kGqa, kHeadDim, kUnionBlk, iters);

    auto run = [&](const char* name, bool tile) -> double {
        auto fire = [&] {
            if (tile) attn_tile<<<kNq / kGqa, 32 * kGqa, smemB>>>(dq, dkv, dblocks, dout);
            else      attn_row <<<kNq,        256,       smemA>>>(dq, dkv, dblocks, dout);
        };
        fire();
        hipError_t le = hipGetLastError();
        if (le != hipSuccess) { printf("  %s launch FAILED: %s\n", name, hipGetErrorString(le)); return -1; }
        CHECK(hipDeviceSynchronize());
        std::vector<float> hout((size_t)kNq * kHeadDim);
        CHECK(hipMemcpy(hout.data(), dout, hout.size() * sizeof(float), hipMemcpyDeviceToHost));
        double chk = 0;
        for (int i = 0; i < kHeadDim; ++i) chk += hout[i];

        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) fire();
        CHECK(hipDeviceSynchronize());
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        printf("  %-5s %9.3f ms/iter   grid %5d   checksum %.4f\n",
               name, ms, tile ? kNq / kGqa : kNq, chk);
        return ms;
    };

    const double msA = run("row", false);
    const double msB = run("tile", true);
    if (msA > 0 && msB > 0) printf("\n  A(row) / B(tile) = %.2fx\n", msA / msB);
    return 0;
}