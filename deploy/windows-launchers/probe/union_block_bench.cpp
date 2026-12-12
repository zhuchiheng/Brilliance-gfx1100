// tile-union attention probe, block-centric -- the form that can actually win.
//
// The two earlier versions shared a decode by walking the union and having every row dot every
// block in it, which multiplies the dot work by (union / rowSel) = 1666/513 = 3.25x while saving
// only 2.46x of decode. Measured, that came out 12% SLOWER than the plain per-row form.
//
// The right shape is inverted: walk the union once, decode each block once, and run the dot only
// for the rows that actually selected that block. Then
//   decode: 1,666 instead of 4,104   (2.46x less)
//   dot:    4,104, unchanged
// and the win is whatever share decode had.
//
// Geometry is the engine's, measured at 400K:
//   a tile of 8 rows selects 4,102 blocks between them, union 1,666 (min 865, max 2,191)
//   the whole chunk's union is 25,136 -- too large to share, so the union must be per tile
//
//   A  per-row: each row decodes and dots its own 513
//   B  block-centric: each union block decoded once, dotted by the rows that chose it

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
constexpr int kTiles    = 256;          // 2048 rows / 8
constexpr int kRowBytes = kHeadDim + 4;
constexpr int kUnionBlk = 1666;
constexpr int kRowSel   = 513;

__device__ __forceinline__ float nib(uint8_t b, bool high) {
    const int v = high ? (b >> 4) : (b & 0xF);
    return (float)(v >= 8 ? v - 16 : v);
}

__device__ __forceinline__ void inv_wht_coop(float* v, int n, int lane, int nt) {
    const int half = n >> 1;
    for (int h = 1; h < n; h <<= 1) {
        for (int i = lane; i < half; i += nt) {
            const int blk = i / h, off = i - blk * h;
            const int j = blk * 2 * h + off;
            const float a = v[j], b = v[j + h];
            v[j] = a + b; v[j + h] = a - b;
        }
        __syncthreads();
    }
    const float inv = rsqrtf((float)n);
    for (int i = lane; i < n; i += nt) v[i] *= inv;
    __syncthreads();
}

__device__ __forceinline__ void decode_head(const uint8_t* row, int half, float* y, int lane, int nt) {
    const __half* sc = (const __half*)(row + (size_t)half * 2);
    const float s = __half2float(sc[0]);
    const uint8_t* codes = row + 4 + (size_t)half * (kHeadDim / 2);
    for (int i = lane; i < kHeadDim; i += nt) y[i] = nib(codes[i >> 1], (i & 1) != 0) * s;
    __syncthreads();
    inv_wht_coop(y, kHeadDim, lane, nt);
}

// A: one row a workgroup, decodes and dots its own selection.
__global__ void attn_row_i4r(const float* __restrict__ q, const uint8_t* __restrict__ kv,
                             const int* __restrict__ sel, float* __restrict__ out)
{
    const int row = blockIdx.x;
    const int* mine = sel + (size_t)row * kRowSel;
    extern __shared__ float smem[];
    float* qv = smem, *acc = qv + kHeadDim, *kd = acc + kHeadDim, *vd = kd + kHeadDim;
    __shared__ float red[256];

    for (int i = threadIdx.x; i < kHeadDim; i += 256) { qv[i] = q[(size_t)row * kHeadDim + i]; acc[i] = 0.0f; }
    __syncthreads();
    for (int b = 0; b < kRowSel; ++b) {
        const uint8_t* base = kv + (size_t)mine[b] * kBlockTok * kRowBytes;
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

// B: block-centric. One workgroup a tile of eight rows. For each union block: decode it once, then
// every row that selected it (from the inverted index) dots it. Only the decode is shared -- the
// dot count stays exactly the same as A.
//   inv_off[tile][b], inv_row[tile][b][k]: the rows of this tile that chose union block b
__global__ void attn_tile_i4r(const float* __restrict__ q, const uint8_t* __restrict__ kv,
                              const int* __restrict__ pool,
                              const int* __restrict__ inv_off,   // [kTiles][kUnionBlk+1]
                              const int* __restrict__ inv_row,   // [kTiles][kUnionBlk][kGqa]
                              float* __restrict__ out)
{
    const int tile = blockIdx.x;
    const int row0 = tile * kGqa;
    const int lane = threadIdx.x;
    extern __shared__ float smem[];
    float* kd = smem;                        // [kBlockTok][kHeadDim]
    float* vd = kd + kBlockTok * kHeadDim;
    float* qv = vd + kBlockTok * kHeadDim;   // [kGqa][kHeadDim]
    float* acc = qv + kGqa * kHeadDim;
    float* dots = acc + kGqa * kHeadDim;     // [kGqa]
    __shared__ float red[256];

    for (int r = 0; r < kGqa; ++r)
        for (int i = lane; i < kHeadDim; i += 256) {
            qv[(size_t)r * kHeadDim + i]  = q[(size_t)(row0 + r) * kHeadDim + i];
            acc[(size_t)r * kHeadDim + i] = 0.0f;
        }
    __syncthreads();

    const int* off = inv_off + (size_t)tile * (kUnionBlk + 1);
    const int* rw  = inv_row + (size_t)tile * kUnionBlk * kGqa;

    for (int b = 0; b < kUnionBlk; ++b) {
        const int nrow = off[b + 1] - off[b];
        if (nrow <= 0) continue;                  // no row of this tile chose it
        const uint8_t* base = kv + (size_t)pool[b] * kBlockTok * kRowBytes;
        for (int t = 0; t < kBlockTok; ++t) {
            const uint8_t* r = base + (size_t)t * kRowBytes;
            decode_head(r, 0, kd + (size_t)t * kHeadDim, lane, 256);
            decode_head(r, 1, vd + (size_t)t * kHeadDim, lane, 256);
        }
        __syncthreads();
        for (int t = 0; t < kBlockTok; ++t) {
            const float* k = kd + (size_t)t * kHeadDim;
            const float* v = vd + (size_t)t * kHeadDim;
            for (int j = 0; j < nrow; ++j) {
                const int r = rw[(size_t)b * kGqa + j];
                const float* qr = qv + (size_t)r * kHeadDim;
                float dot = 0.0f;
                for (int i = lane; i < kHeadDim; i += 256) dot += qr[i] * k[i];
                red[lane] = dot;
                __syncthreads();
                for (int step = 128; step > 0; step >>= 1) {
                    if (lane < step) red[lane] += red[lane + step];
                    __syncthreads();
                }
                const float w = red[0];
                __syncthreads();
                for (int i = lane; i < kHeadDim; i += 256)
                    acc[(size_t)r * kHeadDim + i] += w * v[i];
                __syncthreads();
            }
        }
        __syncthreads();
    }
    for (int r = 0; r < kGqa; ++r)
        for (int i = lane; i < kHeadDim; i += 256)
            out[(size_t)(row0 + r) * kHeadDim + i] = acc[(size_t)r * kHeadDim + i];
}

int main(int argc, char** argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 5;
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);

    const int kNq = kTiles * kGqa;
    std::vector<float> hq((size_t)kNq * kHeadDim);
    for (auto& x : hq) x = u(rng);

    const size_t rows = (size_t)kUnionBlk * kBlockTok;
    std::vector<uint8_t> hkv(rows * kRowBytes);
    for (auto& x : hkv) x = (uint8_t)(rng() & 0xFF);
    for (size_t r = 0; r < rows; ++r) {
        __half* sc = (__half*)(hkv.data() + r * kRowBytes);
        sc[0] = __float2half(0.01f);
        sc[1] = __float2half(0.01f);
    }

    std::vector<int> hpool(kUnionBlk);
    for (int i = 0; i < kUnionBlk; ++i) hpool[i] = i;
    std::shuffle(hpool.begin(), hpool.end(), rng);

    // Every row picks kRowSel of the tile's pool; the inverted index is built on the host.
    const int perTile = kUnionBlk * kGqa;
    std::vector<int> hsel((size_t)kNq * kRowSel);
    std::vector<int> inv_off((size_t)kTiles * (kUnionBlk + 1), 0);
    std::vector<int> inv_row((size_t)kTiles * perTile, 0);

    std::vector<int> pick(kUnionBlk);
    std::vector<int> cnt(kUnionBlk);
    for (int tile = 0; tile < kTiles; ++tile) {
        for (int i = 0; i < kUnionBlk; ++i) pick[i] = i;
        for (int r = 0; r < kGqa; ++r) {
            const int row = tile * kGqa + r;
            std::shuffle(pick.begin(), pick.end(), rng);
            std::copy(pick.begin(), pick.begin() + kRowSel, hsel.begin() + (size_t)row * kRowSel);
        }
        // inverted index for this tile
        std::fill(cnt.begin(), cnt.end(), 0);
        for (int r = 0; r < kGqa; ++r)
            for (int c = 0; c < kRowSel; ++c) ++cnt[hsel[(size_t)(tile * kGqa + r) * kRowSel + c]];
        int run = 0;
        for (int b = 0; b < kUnionBlk; ++b) {
            inv_off[(size_t)tile * (kUnionBlk + 1) + b] = run;
            run += cnt[b];
        }
        inv_off[(size_t)tile * (kUnionBlk + 1) + kUnionBlk] = run;
        std::vector<int> fill(cnt.size(), 0);
        for (int r = 0; r < kGqa; ++r)
            for (int c = 0; c < kRowSel; ++c) {
                const int b = hsel[(size_t)(tile * kGqa + r) * kRowSel + c];
                const int at = inv_off[(size_t)tile * (kUnionBlk + 1) + b] + fill[b]++;
                inv_row[(size_t)tile * perTile + (size_t)b * kGqa + at - inv_off[(size_t)tile * (kUnionBlk + 1) + b] + 0] = 0;
                inv_row[(size_t)tile * perTile + (size_t)b * kGqa + fill[b] - 1] = r;
            }
    }

    float* dq = nullptr; uint8_t* dkv = nullptr; float* dout = nullptr;
    int* dpool = nullptr; int* dsel = nullptr; int* dinoff = nullptr; int* dinrow = nullptr;
    CHECK(hipMalloc(&dq, hq.size() * sizeof(float)));
    CHECK(hipMalloc(&dkv, hkv.size()));
    CHECK(hipMalloc(&dout, (size_t)kNq * kHeadDim * sizeof(float)));
    CHECK(hipMalloc(&dpool, kUnionBlk * sizeof(int)));
    CHECK(hipMalloc(&dsel, hsel.size() * sizeof(int)));
    CHECK(hipMalloc(&dinoff, inv_off.size() * sizeof(int)));
    CHECK(hipMalloc(&dinrow, inv_row.size() * sizeof(int)));
    CHECK(hipMemcpy(dq, hq.data(), hq.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(dkv, hkv.data(), hkv.size(), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(dpool, hpool.data(), kUnionBlk * sizeof(int), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(dsel, hsel.data(), hsel.size() * sizeof(int), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(dinoff, inv_off.data(), inv_off.size() * sizeof(int), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(dinrow, inv_row.data(), inv_row.size() * sizeof(int), hipMemcpyHostToDevice));

    const size_t smemA = (4 * kHeadDim) * sizeof(float);
    const size_t smemB = (2 * kBlockTok * kHeadDim + 2 * kGqa * kHeadDim + kGqa) * sizeof(float);

    printf("tile-union (block-centric) over i4r | tiles=%d G=%d union=%d rowSel=%d | %d iters\n",
           kTiles, kGqa, kUnionBlk, kRowSel, iters);
    printf("  decode: A %d per tile, B %d per tile (%.2fx less) | dot: %d both\n\n",
           kGqa * kRowSel, kUnionBlk, (double)(kGqa * kRowSel) / kUnionBlk, kGqa * kRowSel);

    auto run = [&](const char* name, bool tile) -> double {
        auto fire = [&] {
            if (tile) attn_tile_i4r<<<kTiles, 256, smemB>>>(dq, dkv, dpool, dinoff, dinrow, dout);
            else      attn_row_i4r <<<kNq,   256, smemA>>>(dq, dkv, dsel, dout);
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
    if (msA > 0 && msB > 0) printf("\n  A(row) / B(tile, block-centric) = %.2fx\n", msA / msB);
    return 0;
}