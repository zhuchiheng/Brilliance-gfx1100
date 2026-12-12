// tile-union attention probe, now over the i4r cache -- the format the engine actually uses.
//
// The float probe said 2.83x. That number is not trustworthy on its own: i4r rows are head_dim + 4
// bytes (260 at 256), and reading one costs a nibble unpack, a scale multiply and a 256-point
// inverse Walsh-Hadamard. The WHT alone is 1024 adds -- more than the 256 multiply-adds of the dot
// it feeds. So decode, not the fetch, may dominate.
//
// Which cuts both ways for sharing:
//   - if decode dominates, sharing it across eight rows should pay MORE than the float case
//   - unless the decode is cheap enough that both forms are compute bound and the gather vanishes
//
//   A  one query row per workgroup; row decoded into LDS by itself
//   B  eight query rows per workgroup, warp a row; the block decoded ONCE into LDS, reused by all
//
// Both then run the same dot/accumulate, as in the float probe.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <random>
#include <algorithm>
#include <chrono>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("HIP error %d at line %d: %s\n", (int)e_, __LINE__, hipGetErrorString(e_)); \
    return 1; } } while (0)

constexpr int kHeadDim  = 256;
constexpr int kGqa      = 8;
constexpr int kBlockTok = 4;
constexpr int kUnionBlk = 512;
constexpr int kNq       = 2048;
constexpr int kRowBytes = kHeadDim + 4;   // i4r at head_dim 256: 128 nibble pairs + 4 scale bytes

// ---- the i4r decode, reduced to what costs time ---------------------------------------------
// Layout per head row: 4 bytes of f16 scales (K half then V half, 2 bytes each), then head_dim/2
// nibble pairs. Nibble k carries elements 2k and 2k+1 of the rotated head; the stored value is
// signed 4-bit, and the head is un-rotated by the inverse Walsh-Hadamard after scaling.

__device__ __forceinline__ float nib(uint8_t b, bool high) {
    int v = high ? (b >> 4) : (b & 0xF);
    return (v >= 8 ? v - 16 : v);
}

// Cooperative inverse WHT: 32 lanes each own several butterflies a pass, one barrier a pass. An
// earlier version had every thread run the whole transform over the same LDS buffer -- a data race
// that also made it 256x the work (1936 ms/iter against 12 ms for the float form).
__device__ __forceinline__ void inv_wht_coop(float* v, int n, int lane, int nthreads) {
    const int half = n >> 1;
    for (int h = 1; h < n; h <<= 1) {
        for (int i = lane; i < half; i += nthreads) {
            const int blk = i / h;          // which butterfly group
            const int off = i - blk * h;    // position within the group
            const int j = blk * 2 * h + off;
            const float a = v[j], b = v[j + h];
            v[j]     = a + b;
            v[j + h] = a - b;
        }
        __syncthreads();
    }
    const float inv = rsqrtf((float)n);
    for (int i = lane; i < n; i += nthreads) v[i] *= inv;
    __syncthreads();
}

// Decode one head (half 0 = K, 1 = V) of one token's row into `y` (head_dim floats).
__device__ __forceinline__ void decode_head(const uint8_t* row, int half, float* y, int lane, int nthreads) {
    const __half* sc = (const __half*)(row + (size_t)half * 2);
    const float s = __half2float(sc[0]);
    const uint8_t* codes = row + 4 + (size_t)half * (kHeadDim / 2);
    for (int i = lane; i < kHeadDim; i += nthreads) {
        const uint8_t b = codes[i >> 1];
        y[i] = nib(b, (i & 1) != 0) * s;
    }
    __syncthreads();
    inv_wht_coop(y, kHeadDim, lane, nthreads);
}

// A: one query row per workgroup; the row decodes for itself.
__global__ void attn_row_i4r(
    const float* __restrict__ q, const uint8_t* __restrict__ kv,
    const int* __restrict__ blocks, float* __restrict__ out)
{
    const int row = blockIdx.x;
    extern __shared__ float smem[];
    float* qv  = smem;              // [kHeadDim]
    float* acc = qv + kHeadDim;     // [kHeadDim]
    float* kd  = acc + kHeadDim;    // [kHeadDim] decoded K
    float* vd  = kd + kHeadDim;     // [kHeadDim] decoded V
    __shared__ float red[256];

    for (int i = threadIdx.x; i < kHeadDim; i += 256) { qv[i] = q[(size_t)row * kHeadDim + i]; acc[i] = 0.0f; }
    __syncthreads();

    for (int b = 0; b < kUnionBlk; ++b) {
        const uint8_t* base = kv + (size_t)blocks[b] * kBlockTok * kRowBytes;
        for (int t = 0; t < kBlockTok; ++t) {
            const uint8_t* r = base + (size_t)t * kRowBytes;
            decode_head(r, 0, kd, threadIdx.x, 256);
            decode_head(r, 1, vd, threadIdx.x, 256);
            float dot = 0.0f;
            for (int i = threadIdx.x; i < kHeadDim; i += 256) dot += qv[i] * kd[i];
            red[threadIdx.x] = dot;
            __syncthreads();
            for (int step = 128; step > 0; step >>= 1) {
                if (threadIdx.x < step) red[threadIdx.x] += red[threadIdx.x + step];
                __syncthreads();
            }
            const float w = red[0];
            __syncthreads();
            for (int i = threadIdx.x; i < kHeadDim; i += 256) acc[i] += w * vd[i];
            __syncthreads();
        }
    }
    for (int i = threadIdx.x; i < kHeadDim; i += 256) out[(size_t)row * kHeadDim + i] = acc[i];
}

// B: eight query rows per workgroup, warp a row; each block's K and V decoded once into LDS.
__global__ void attn_tile_i4r(
    const float* __restrict__ q, const uint8_t* __restrict__ kv,
    const int* __restrict__ blocks, float* __restrict__ out)
{
    const int row0 = blockIdx.x * kGqa;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = row0 + warp;
    extern __shared__ float smem[];
    float* kd  = smem;                   // [kBlockTok][kHeadDim] decoded K
    float* vd  = kd + kBlockTok * kHeadDim;
    float* qv  = vd + kBlockTok * kHeadDim;
    float* acc = qv + kGqa * kHeadDim;

    for (int i = lane; i < kHeadDim; i += 32)
        qv[(size_t)warp * kHeadDim + i] = q[(size_t)row * kHeadDim + i];
    for (int i = lane; i < kHeadDim; i += 32)
        acc[(size_t)warp * kHeadDim + i] = 0.0f;
    __syncthreads();

    for (int b = 0; b < kUnionBlk; ++b) {
        const uint8_t* base = kv + (size_t)blocks[b] * kBlockTok * kRowBytes;
        // Decode the whole block ONCE: kBlockTok tokens, K then V, into LDS shared by eight rows.
        for (int t = 0; t < kBlockTok; ++t) {
            const uint8_t* r = base + (size_t)t * kRowBytes;
            decode_head(r, 0, kd + (size_t)t * kHeadDim, threadIdx.x, 256);
            decode_head(r, 1, vd + (size_t)t * kHeadDim, threadIdx.x, 256);
        }
        __syncthreads();
        for (int t = 0; t < kBlockTok; ++t) {
            const float* k = kd + (size_t)t * kHeadDim;
            const float* v = vd + (size_t)t * kHeadDim;
            const float* qr = qv + (size_t)warp * kHeadDim;
            float dot = 0.0f;
            for (int i = lane; i < kHeadDim; i += 32) dot += qr[i] * k[i];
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
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);

    std::vector<float> hq((size_t)kNq * kHeadDim);
    for (auto& x : hq) x = u(rng);

    const size_t rows = (size_t)kUnionBlk * kBlockTok;
    std::vector<uint8_t> hkv(rows * kRowBytes);
    for (auto& x : hkv) x = (uint8_t)(rng() & 0xFF);
    // keep the scales sane (f16 ~0.01) so nothing overflows into NaN
    for (size_t r = 0; r < rows; ++r) {
        __half* sc = (__half*)(hkv.data() + r * kRowBytes);
        sc[0] = __float2half(0.01f);
        sc[1] = __float2half(0.01f);
    }

    std::vector<int> hblocks(kUnionBlk);
    for (int i = 0; i < kUnionBlk; ++i) hblocks[i] = i;
    std::shuffle(hblocks.begin(), hblocks.end(), rng);

    float* dq = nullptr; uint8_t* dkv = nullptr; float* dout = nullptr; int* dblocks = nullptr;
    CHECK(hipMalloc(&dq, hq.size() * sizeof(float)));
    CHECK(hipMalloc(&dkv, hkv.size()));
    CHECK(hipMalloc(&dout, (size_t)kNq * kHeadDim * sizeof(float)));
    CHECK(hipMalloc(&dblocks, kUnionBlk * sizeof(int)));
    CHECK(hipMemcpy(dq, hq.data(), hq.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(dkv, hkv.data(), hkv.size(), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(dblocks, hblocks.data(), kUnionBlk * sizeof(int), hipMemcpyHostToDevice));

    const size_t smemA = (4 * kHeadDim) * sizeof(float);
    const size_t smemB = (2 * kBlockTok * kHeadDim + 2 * kGqa * kHeadDim) * sizeof(float);

    printf("tile-union over i4r | Nq=%d G=%d HD=%d union=%d row=%dB | %d iters\n",
           kNq, kGqa, kHeadDim, kUnionBlk, kRowBytes, iters);

    auto run = [&](const char* name, bool tile) -> double {
        auto fire = [&] {
            if (tile) attn_tile_i4r<<<kNq / kGqa, 32 * kGqa, smemB>>>(dq, dkv, dblocks, dout);
            else      attn_row_i4r <<<kNq,        256,       smemA>>>(dq, dkv, dblocks, dout);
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
        printf("  %-5s %9.3f ms/iter   checksum %.4f\n", name, ms, chk);
        return ms;
    };

    const double msA = run("row", false);
    const double msB = run("tile", true);
    if (msA > 0 && msB > 0) printf("\n  A(row) / B(tile) = %.2fx   (i4r decode included)\n", msA / msB);
    return 0;
}