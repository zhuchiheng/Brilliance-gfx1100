// qsa_score_probe.hip -- one question: can a thread-core form of the QSA block score beat the
// production WMMA matrix kernel at the real shapes, and how far is each from the read ceiling?
//
// Background (docs-probe-results.md sec 17-21, 55-56, 202, 305-ding):
//   production = qsa_score_mx_kernel<4>: one wave = 16 query rows x a block range, WMMA over
//   n=128, 4 heads resident as qf[4][8] -> 234 VGPR -> 2 waves/SIMD. Decode (M=4, nb=100355)
//   runs at 53 GB/s of the 887 ceiling because 1572 waves x tpw=4 serial tiles hide nothing.
//   sec 21: HEADS=1 four-times-grid was 1.6x faster, blocked because op[bb] = s * inv overwrites.
//
// The blocker dissolves without atomics: run the four heads as grid.z passes writing SEPARATE
// planes, then a fixed-order reduce out = (((0 + r0) + r1) + r2) + r3) * inv -- bit-identical to
// today's mx kernel, because the per-head WMMA accumulators are head-private and both forms add
// heads in order 0,1,2,3. The probe ASSERTS bitwise equality (memcmp), not closeness.
//
// Variants, all timed at production shapes:
//   mx      -- production kernel, copied verbatim (libhalo/halo_qsa_score_bf16.hip L271-376)
//   scalar  -- the file's own scalar form, copied verbatim (L62-238), for reference
//   mx1h    -- the thread-core: mx HEADS=1, grid.z = head, 4 planes + ordered reduce
//
// RESULT 2026-12-23 (RX 7900 XTX, engine co-resident):
//   CHECK mx vs CPU ref: max rel 9.1e-07 OK. mx1h+reduce vs mx: 0/256 BITWISE mismatches --
//   the head-split + ordered-reduce form is bit-identical, so it (and mixed use per M) cannot
//   flip an exact tie downstream in qsa_select. scalar vs mx: 117/256 last-bit ties, as the
//   production header comment predicts.
//   decode M=4  nb=100355: mx 0.137 ms | mx1h 0.095 ms (1.44x) | scalar 0.446 ms | ceiling ~0.9 ms/616MB
//   verify M=8  nb=100355: mx 0.100 ms | mx1h 0.136 ms (0.74x, mx1h LOSES)
//   prefill M=64/256/2048: mx1h loses (plane write traffic), and mx prefill numbers here are
//   distorted by the 128-256 MB out slab writes, not representative of the engine's small out.
//   => land as: mx1h+reduce only when M <= 4 (and n==128, heads==4), else mx. Bitwise equality
//   makes the mixed rule safe.
//
// THREAD variant, RESULT 2026-12-23 (Strata qsa_select.cu block_scores_thread_kernel ported to
//   this layout; compute tree verbatim, bf16 page-gathered keys/queries, score*inv applied):
//   CHECK thread vs mx: max rel 1.9e-06, differing lanes 117/256 -- same last-bit tie count as
//   scalar, so det-check would need re-baselining if the thread form ever landed.
//   thread LOSES to mx at every shape: decode M=4 0.664 ms vs mx 0.145 (4.6x slower), and at
//   prefill thread/mx = 2.11 (M=64), 2.20 (M=256), 1.47 (M=2048 nb=16384), 1.99 (M=2048
//   nb=32768) -- none reaches the 1.5x-faster gate. It does beat scalar ~8-13x at prefill
//   (2.0 vs 25.5 ms at M=2048 nb=16384), i.e. the LDS key-tile + 4-lane split works, but the
//   scalar FMA roofline (~29.9 TFLOP f32) is simply below WMMA here. => close the line.
//   HOST PITFALL (cost half a session): hip_bf16.h's __float2bfloat16 / __bfloat162float are
//   broken on the host side under hipcc+MSVC here (float_as_uint degrades to a value cast:
//   1.75 -> 1.0, -3.25 -> 0.0). Device use is fine. Host fill/reference must use bf16_host /
//   bf16_val below.
//
// VRAM discipline: the production engine holds ~22 GiB on this card right now, so the probe caps
// its buffers (~420 MB total) and skips mx1h where the plane slab would not fit (M*nb > 8.4 M).
//
// Build (probe README):
//   cd E:\software\_brilliance_probe\deploy\windows-launchers\probe
//   C:\ROCm64\bin\hipcc.exe --offload-arch=gfx1100 -O2 qsa_score_probe.hip -o qsa_score_probe.exe
#include "probe_common.h"

#include <hip/hip_bf16.h>
#include "../../../libhalo/halo_common.h"
#include "../../../kernelcommon/rad_gpu_wmma_gfx11.h"
#define RAD_GFX11_XOR_LANE_U32 halo_xor_lane_u32
#include "../../../kernelcommon/rad_gpu_gdn_wmma_gfx11.h"

#include <cstdio>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <random>

namespace {

/* HOST-side bf16 helpers: hip_bf16.h intrinsics are unusable on the host in this
 * build (its float_as_uint degrades to a value cast on the MSVC host path), so do
 * our own RNE conversion. Device kernels keep using the intrinsics. */
inline unsigned short bf16_host(float f) {
    unsigned u; std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (unsigned short)(u >> 16);
}
inline float bf16_val(unsigned short h) {
    unsigned u = ((unsigned)h) << 16; float f; std::memcpy(&f, &u, 4); return f;
}

constexpr int kWave    = 32;
constexpr int kThreads = 256;
constexpr int kWaves   = kThreads / kWave;
constexpr int kBPW     = 4;
constexpr int kQT      = 4;
constexpr int kMxWaves = 4;
constexpr int kMxQ     = 16;
constexpr int kMxKS    = 8;
constexpr long long kMxWavesTarget = 4096;
constexpr long long kMxMinTiles    = 4;

/* ---- the production matrix form, verbatim (unchained) ------------------------ */
template <int HEADS>
__global__ __launch_bounds__(kMxWaves * kWave)
void qsa_score_mx_kernel(
    const unsigned short* __restrict__ q, const unsigned short* __restrict__ bk,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ cu,
    const int32_t* __restrict__ nc, float* __restrict__ out,
    int M, int nb, int nseq, int tpw, int q_ld, int bk_ld, int bt_ld, int out_ld, int vec) {

    const int lane = threadIdx.x & (kWave - 1), wave = threadIdx.x >> 5;
    const int half = lane >> 4, col = lane & 15;
    const int m0 = (int)blockIdx.y * kMxQ;
    const int wb0 = ((int)blockIdx.x * kMxWaves + wave) * tpw * 16;
    if (m0 >= M || wb0 >= nb) return;
    const float inv = rsqrtf((float)(kMxKS * 16));

    v16bf qf[HEADS][kMxKS];
    {
        const int qr = m0 + col < M ? m0 + col : M - 1;
        const unsigned short* qp = q + (size_t)qr * q_ld;
#pragma unroll
        for (int h = 0; h < HEADS; ++h)
#pragma unroll
            for (int ks = 0; ks < kMxKS; ++ks) qf[h][ks] = fragP(qp + h * kMxKS * 16 + ks * 16);
    }

    if (nseq <= 0) return;
    const int mlim = m0 + kMxQ < M ? m0 + kMxQ : M;
    const int row = m0 + col;
    const int cu0 = cu[0];
    for (int m = m0 < cu0 ? cu0 : m0; m < mlim; ) {
        int seq = -1;
        for (int i0 = 0; i0 < nseq; i0 += kWave) {
            const int i = i0 + lane;
            const unsigned long long hit = __ballot(i < nseq && m >= cu[i] && m < cu[i + 1]);
            if (hit) { seq = i0 + __ffsll((long long)hit) - 1; break; }
        }
        if (seq < 0) return;
        const int mend = cu[seq + 1] < mlim ? cu[seq + 1] : mlim;
        const bool live = row >= m && row < mend;
        const int nbs  = nc[seq] < nb ? nc[seq] : nb;
        const int bend = wb0 + tpw * 16 < nbs ? wb0 + tpw * 16 : nbs;
        const int32_t* tab = bt + (size_t)seq * bt_ld;

        int pg_next = wb0 + col < bend ? tab[wb0 + col] : -1;
        for (int b0 = wb0; b0 < bend; b0 += 16) {
            const int b  = b0 + col;
            const int pg = pg_next;
            const unsigned short* kp = bk + (size_t)(pg >= 0 ? pg : 0) * bk_ld;
            v16bf kf[kMxKS];
#pragma unroll
            for (int ks = 0; ks < kMxKS; ++ks) kf[ks] = fragP(kp + ks * 16);
            pg_next = b + 16 < bend ? tab[b + 16] : -1;
            const unsigned absent = (unsigned)__ballot(pg < 0) & 0xFFFFu;

            v8f acc[HEADS];
#pragma unroll
            for (int h = 0; h < HEADS; ++h)
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[h][e] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < kMxKS; ++ks)
#pragma unroll
                for (int h = 0; h < HEADS; ++h) acc[h] = mma(kf[ks], qf[h][ks], acc[h]);

            (void)vec;
            if (!live) continue;
            float* op = out + (size_t)row * out_ld + b0;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int bb = 2 * e + half;
                if (b0 + bb >= bend) continue;
                float s = 0.0f;
#pragma unroll
                for (int h = 0; h < HEADS; ++h) s += fmaxf(acc[h][e], 0.0f);
                op[bb] = ((absent >> bb) & 1u) ? -INFINITY : s * inv;
            }
        }
        m = mend;
    }
}

/* ---- the thread-core: same kernel, HEADS=1, grid.z picks the head, writes plane z.
 *      relu is applied per head; -INFINITY marks absent pages. The reduce below sums
 *      the planes in head order, so the result bits equal the 4-head kernel's. ------ */
template <>
__global__ __launch_bounds__(kMxWaves * kWave)
void qsa_score_mx_kernel<1>(
    const unsigned short* __restrict__ q, const unsigned short* __restrict__ bk,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ cu,
    const int32_t* __restrict__ nc, float* __restrict__ out,
    int M, int nb, int nseq, int tpw, int q_ld, int bk_ld, int bt_ld, int out_ld, int vec) {

    const int h = (int)blockIdx.z;
    const int lane = threadIdx.x & (kWave - 1), wave = threadIdx.x >> 5;
    const int half = lane >> 4, col = lane & 15;
    const int m0 = (int)blockIdx.y * kMxQ;
    const int wb0 = ((int)blockIdx.x * kMxWaves + wave) * tpw * 16;
    if (m0 >= M || wb0 >= nb) return;

    v16bf qf[kMxKS];
    {
        const int qr = m0 + col < M ? m0 + col : M - 1;
        const unsigned short* qp = q + (size_t)qr * q_ld + (size_t)h * kMxKS * 16;
#pragma unroll
        for (int ks = 0; ks < kMxKS; ++ks) qf[ks] = fragP(qp + ks * 16);
    }

    if (nseq <= 0) return;
    const int mlim = m0 + kMxQ < M ? m0 + kMxQ : M;
    const int row = m0 + col;
    const int cu0 = cu[0];
    for (int m = m0 < cu0 ? cu0 : m0; m < mlim; ) {
        int seq = -1;
        for (int i0 = 0; i0 < nseq; i0 += kWave) {
            const int i = i0 + lane;
            const unsigned long long hit = __ballot(i < nseq && m >= cu[i] && m < cu[i + 1]);
            if (hit) { seq = i0 + __ffsll((long long)hit) - 1; break; }
        }
        if (seq < 0) return;
        const int mend = cu[seq + 1] < mlim ? cu[seq + 1] : mlim;
        const bool live = row >= m && row < mend;
        const int nbs  = nc[seq] < nb ? nc[seq] : nb;
        const int bend = wb0 + tpw * 16 < nbs ? wb0 + tpw * 16 : nbs;
        const int32_t* tab = bt + (size_t)seq * bt_ld;

        int pg_next = wb0 + col < bend ? tab[wb0 + col] : -1;
        for (int b0 = wb0; b0 < bend; b0 += 16) {
            const int b  = b0 + col;
            const int pg = pg_next;
            const unsigned short* kp = bk + (size_t)(pg >= 0 ? pg : 0) * bk_ld;
            v16bf kf[kMxKS];
#pragma unroll
            for (int ks = 0; ks < kMxKS; ++ks) kf[ks] = fragP(kp + ks * 16);
            pg_next = b + 16 < bend ? tab[b + 16] : -1;
            const unsigned absent = (unsigned)__ballot(pg < 0) & 0xFFFFu;

            v8f acc;
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < kMxKS; ++ks) acc = mma(kf[ks], qf[ks], acc);

            (void)vec;
            if (!live) continue;
            float* op = out + ((size_t)h * M + row) * out_ld + b0;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int bb = 2 * e + half;
                if (b0 + bb >= bend) continue;
                op[bb] = ((absent >> bb) & 1u) ? -INFINITY : fmaxf(acc[e], 0.0f);
            }
        }
        m = mend;
    }
}

/* ordered reduce: out = (((0 + r0) + r1) + r2) + r3) * rsqrtf(n), with rsqrtf on the DEVICE so
 * the constant bits match the 4-head kernel's own rsqrtf; any plane -inf -> out -inf. */
__global__ void qsa_score_reduce_kernel(
    const float* __restrict__ plane, float* __restrict__ out, int total, size_t plane_stride, int n) {
    const int i = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float inv = rsqrtf((float)n);
    const float a = plane[i], b = plane[i + plane_stride],
                c = plane[i + 2 * plane_stride], d = plane[i + 3 * plane_stride];
    float s;
    if (a == -INFINITY || b == -INFINITY || c == -INFINITY || d == -INFINITY) s = -INFINITY;
    else { s = 0.0f; s += a; s += b; s += c; s += d; s *= inv; }
    out[i] = s;
}

/* ---- the thread-core: Strata's block_scores_thread_kernel (Strata-rdna3
 *      src/kernels/cuda/qsa_select.cu L1345-1422), ported to the probe's layout. Compute tree
 *      VERBATIM (ts_part, QG[8], 4-lanes-per-query, 2-shuffle tree, relu+sum over heads); only
 *      the address math and dtype change: q/bk are bf16 page-gathered (bt[] picks the page),
 *      keys are converted to float4s in the LDS tile (bf16_quad reads 4 bf16 per float4 slot,
 *      slot m of block j = dims [4m, 4m+4)), and single-sequence probes set s_nbid = nb for all
 *      live queries (reach = nb, no steps array). Output gets score*inv (rsqrtf(128)) so the
 *      tie check vs mx isolates ONLY the reduction-tree difference. ------------------------- */
constexpr int TS_Q  = 64;    // queries per CTA (8 per wave, four lanes per query)
constexpr int TS_KB = 32;    // key blocks per shared-memory tile
constexpr int TS_BR = 512;   // key blocks per CTA
constexpr int TS_ID = 128, TS_ID4 = TS_ID / 4, TS_HD = 4;

__device__ __forceinline__ float ts_part(const float4 k4, const float4 q4) {
    return k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;   // block_scores_kernel's per-lane expression
}

__device__ __forceinline__ float4 bf16_quad(const __hip_bfloat16* __restrict__ p) {
    return make_float4(__bfloat162float(p[0]), __bfloat162float(p[1]),
                       __bfloat162float(p[2]), __bfloat162float(p[3]));
}

__global__ __launch_bounds__(kThreads, 1) void qsa_score_thread_kernel(
    const unsigned short* __restrict__ q, const unsigned short* __restrict__ bk,
    const int32_t* __restrict__ bt, float* __restrict__ out,
    int M, int nb, int q_ld, int bk_ld, int out_ld) {

    __shared__ __align__(16) float4 ks[TS_KB][TS_ID4];
    __shared__ float so[TS_Q][TS_KB + 1];
    __shared__ int s_nbid[TS_Q];
    constexpr int QG[8] = {0, 16, 8, 24, 4, 20, 12, 28};
    const int t = threadIdx.x, lane = t & 31;
    const int ql = (t >> 5) * 8 + (lane >> 2), j4 = lane & 3;   // this lane's query (in the CTA) and quarter
    const int q0 = (int)blockIdx.y * TS_Q, qi = q0 + ql;
    if (t < TS_Q) s_nbid[t] = q0 + t < M ? nb : -1;   // single sequence: every live query reaches all nb blocks
    const float inv = rsqrtf((float)TS_ID);
    float4 qv[TS_HD][8];
    {
        const __hip_bfloat16* src = (const __hip_bfloat16*)q + (qi < M ? qi : 0) * q_ld;
#pragma unroll
        for (int h = 0; h < TS_HD; ++h)
#pragma unroll
            for (int m = 0; m < 8; ++m) qv[h][m] = bf16_quad(src + h * TS_ID + (j4 + QG[m]) * 4);
    }
    __syncthreads();
    int top = -1;   // the largest n_bid of the CTA's queries: blocks at or past it are never written here
    for (int i = 0; i < TS_Q; ++i) top = s_nbid[i] > top ? s_nbid[i] : top;
    const int b_lo = (int)blockIdx.x * TS_BR;
    int b_hi = b_lo + TS_BR;
    if (b_hi > nb) b_hi = nb;
    if (b_hi > top) b_hi = top;
    if (b_hi > nb) b_hi = nb;
    for (int b0 = b_lo; b0 < b_hi; b0 += TS_KB) {
        const int ntb = b_hi - b0 < TS_KB ? b_hi - b0 : TS_KB;
        __syncthreads();   // the previous tile's reads of ks and so are done
        for (int i = t; i < ntb * TS_ID4; i += blockDim.x)
            ks[i / TS_ID4][i % TS_ID4] =
                bf16_quad((const __hip_bfloat16*)bk + (size_t)bt[b0 + i / TS_ID4] * bk_ld + (i % TS_ID4) * 4);
        __syncthreads();
        for (int j = 0; j < ntb; ++j) {
            float4 kk[8];
#pragma unroll
            for (int m = 0; m < 8; ++m) kk[m] = ks[j][j4 + QG[m]];
            float e[TS_HD];
#pragma unroll
            for (int h = 0; h < TS_HD; ++h) {
                const float c = ((ts_part(kk[0], qv[h][0]) + ts_part(kk[1], qv[h][1])) +
                                 (ts_part(kk[2], qv[h][2]) + ts_part(kk[3], qv[h][3]))) +
                                ((ts_part(kk[4], qv[h][4]) + ts_part(kk[5], qv[h][5])) +
                                 (ts_part(kk[6], qv[h][6]) + ts_part(kk[7], qv[h][7])));
                /* Strata writes __shfl_xor_sync(0xffffffffu, ...); this ROCm 6.4 only exposes
                 * *_sync behind HIP_ENABLE_WARP_SYNC_BUILTINS with a 64-bit mask, and every lane
                 * of every warp here is live (no early return in the CTA), so the plain wave
                 * shuffle is the same tree. */
                const float d = c + __shfl_xor(c, 2);                    // lane 0: c0 + c2, lane 1: c1 + c3
                e[h] = d + __shfl_xor(d, 1);                             // lane 0: (c0 + c2) + (c1 + c3)
            }
            if (j4 == 0) {
                float score = 0.0f;
                if (bt[b0 + j] < 0) score = -INFINITY;   // absent page guard (bt is a permutation in the probe: never taken)
                else {
#pragma unroll
                    for (int h = 0; h < TS_HD; ++h) score += e[h] > 0.0f ? e[h] : 0.0f;
                    score *= inv;
                }
                so[ql][j] = score;
            }
        }
        __syncthreads();
        for (int i = t; i < TS_Q * ntb; i += blockDim.x) {
            const int q = i / ntb, j = i % ntb;
            if (b0 + j < s_nbid[q]) out[(q0 + q) * out_ld + b0 + j] = so[q][j];
        }
    }
}

/* ---- the file's scalar form, verbatim (reference) ----------------------------- */
template <int VPL, int HEADS>
__global__ __launch_bounds__(kThreads) void qsa_score_kernel(
    const __hip_bfloat16* __restrict__ q, const __hip_bfloat16* __restrict__ bk,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ cu,
    const int32_t* __restrict__ nc, float* __restrict__ out,
    int n, int heads, int nb, int nseq, int q_ld, int bk_ld, int bt_ld, int out_ld) {

    __shared__ int sh_seq;
    const int lane = threadIdx.x & (kWave - 1), wave = threadIdx.x >> 5;
    const float inv = rsqrtf((float)n);
    const int kvec = ((VPL & 3) == 0 && (bk_ld & 3) == 0) ? 4
                   : ((VPL & 1) == 0 && (bk_ld & 1) == 0) ? 2 : 1;
    const int m0 = (int)blockIdx.y * kQT;

    if (nseq <= 0) return;
    const int cu0 = cu[0];
    for (int m = m0 < cu0 ? cu0 : m0; m < m0 + kQT; ) {
        if (threadIdx.x == 0) sh_seq = -1;
        __syncthreads();
        for (int i = (int)threadIdx.x; i < nseq; i += kThreads)
            if (m >= cu[i] && m < cu[i + 1]) sh_seq = i;
        __syncthreads();
        const int seq = sh_seq;
        if (seq < 0) return;
        const int mend = cu[seq + 1] < m0 + kQT ? cu[seq + 1] : m0 + kQT;
        const int nq   = mend - m;

        const int nbs = nc[seq] < nb ? nc[seq] : nb;
        const int b0 = (int)blockIdx.x * (kWaves * kBPW);
        if (nbs <= 0 || b0 >= nbs) {
            m = mend;
            if (m < m0 + kQT) __syncthreads();
            continue;
        }
        const int b1 = (b0 + kWaves * kBPW) < nbs ? (b0 + kWaves * kBPW) : nbs;

        float qv[kQT][HEADS][VPL];
#pragma unroll
        for (int mi = 0; mi < kQT; ++mi) {
            const int row = m + (mi < nq ? mi : nq - 1);
#pragma unroll
            for (int h = 0; h < HEADS; ++h) {
                const __hip_bfloat16* qp = q + (size_t)row * q_ld + (size_t)h * n + lane * VPL;
#pragma unroll
                for (int jj = 0; jj < VPL; ++jj) qv[mi][h][jj] = __bfloat162float(qp[jj]);
            }
        }

        int   pg[kBPW];
        float kvs[kBPW][VPL];
#pragma unroll
        for (int i = 0; i < kBPW; ++i) {
            const int b = b0 + wave + i * kWaves;
            pg[i] = b < b1 ? bt[(size_t)seq * bt_ld + b] : -1;
        }
#pragma unroll
        for (int i = 0; i < kBPW; ++i) {
            float* kv = kvs[i];
            const uint16_t* kp = (const uint16_t*)bk + (size_t)(pg[i] >= 0 ? pg[i] : 0) * bk_ld
                               + lane * VPL;
            if (kvec == 4) {
#pragma unroll
                for (int j = 0; j < VPL; j += 4) {
                    const uint2 v = *(const uint2*)(kp + j);
                    kv[j + 0] = __uint_as_float((v.x & 0xFFFFu) << 16);
                    kv[j + 1] = __uint_as_float(v.x & 0xFFFF0000u);
                    kv[j + 2] = __uint_as_float((v.y & 0xFFFFu) << 16);
                    kv[j + 3] = __uint_as_float(v.y & 0xFFFF0000u);
                }
            } else {
#pragma unroll
                for (int j = 0; j < VPL; ++j)
                    kv[j] = __uint_as_float((uint32_t)kp[j] << 16);
            }
        }

#pragma unroll
        for (int i = 0; i < kBPW; ++i) {
            const int b = b0 + wave + i * kWaves;
            if (b >= b1) break;
            if (pg[i] < 0) {
                if (lane == 0)
                    for (int mi = 0; mi < nq; ++mi)
                        out[(size_t)(m + mi) * out_ld + b] = -INFINITY;
                continue;
            }
            const float* kv = kvs[i];
#pragma unroll
            for (int mi = 0; mi < kQT; ++mi) {
                if (mi >= nq) break;
                float dv[HEADS];
#pragma unroll
                for (int h = 0; h < HEADS; ++h) {
                    float d = 0.0f;
#pragma unroll
                    for (int j = 0; j < VPL; ++j) d = fmaf(qv[mi][h][j], kv[j], d);
                    dv[h] = d;
                }
                const bool hi16 = (lane & 16) != 0;
                float r2[2];
#pragma unroll
                for (int i2 = 0; i2 < 2; ++i2)
                    r2[i2] = (hi16 ? dv[i2 + 2] : dv[i2]) + swap16(hi16 ? dv[i2] : dv[i2 + 2]);
                const bool hi8 = (lane & 8) != 0;
                float r = (hi8 ? r2[1] : r2[0]) + halo_xor_lane<8>(hi8 ? r2[0] : r2[1]);
                r = halo_dpp_xor_add<0x164>(r);
                r = halo_dpp_xor_add<0x162>(r);
                r = halo_dpp_xor_add<0x161>(r);
                const float s1 = __shfl(r, 8, 32);
                const float s2 = __shfl(r, 16, 32);
                const float s3 = __shfl(r, 24, 32);
                if (lane == 0) {
                    float s = 0.0f;
                    s += fmaxf(r,  0.0f);
                    s += fmaxf(s1, 0.0f);
                    s += fmaxf(s2, 0.0f);
                    s += fmaxf(s3, 0.0f);
                    out[(size_t)(m + mi) * out_ld + b] = s * inv;
                }
            }
        }
        m = mend;
        __syncthreads();
    }
}

/* ---- grid math, verbatim from the emit --------------------------------------- */
struct MxGrid { unsigned gx, qt, tpw; };
MxGrid mx_grid(int M, int nb) {
    const long long tiles = (nb + 15) / 16;
    MxGrid g;
    g.qt = (unsigned)((M + kMxQ - 1) / kMxQ);
    long long tpw = (tiles * g.qt + kMxWavesTarget - 1) / kMxWavesTarget;
    if (tpw < kMxMinTiles) tpw = kMxMinTiles;
    g.tpw = (unsigned)tpw;
    g.gx = (unsigned)((tiles + tpw * kMxWaves - 1) / (tpw * kMxWaves));
    return g;
}

}  // namespace

int main() {
    probe::device_line();

    const int n = 128, heads = 4, nseq = 1;
    const int q_ld = heads * n, bk_ld = n;
    const size_t NB_MAX = 100355;               /* production 400K decode width */
    const size_t OUT_ROWS = 2048;               /* prefill chunk height */
    const size_t OUT_NB   = 32768;              /* out sized for the largest prefill shape */
    const size_t PL_ROWS  = 256;                /* mx1h plane slab: covers M*nb <= 4 x 256x32768 */
    const size_t PL_NB    = 32768;

    size_t free_b = 0, total_b = 0;
    CK(hipMemGetInfo(&free_b, &total_b));
    std::printf("MEM free %.2f GiB / %.2f GiB\n", free_b / 1073741824.0, total_b / 1073741824.0);

    unsigned short *q, *bk;
    int32_t *bt, *cu, *nc;
    float *out, *plane;
    unsigned *scratch;
    CK(hipMalloc((void**)&q,     OUT_ROWS * q_ld * sizeof(unsigned short)));
    CK(hipMalloc((void**)&bk,    NB_MAX * bk_ld * sizeof(unsigned short)));
    CK(hipMalloc((void**)&bt,    NB_MAX * sizeof(int32_t)));
    CK(hipMalloc((void**)&cu,    2 * sizeof(int32_t)));
    CK(hipMalloc((void**)&nc,    sizeof(int32_t)));
    CK(hipMalloc((void**)&out,   OUT_ROWS * OUT_NB * sizeof(float)));
    CK(hipMalloc((void**)&plane, 4 * PL_ROWS * PL_NB * sizeof(float)));
    CK(hipMalloc((void**)&scratch, sizeof(unsigned)));

    /* host-side fill: random bf16 data, shuffled page ids */
    std::mt19937 rng(1225u);
    std::uniform_real_distribution<float> uni(-2.0f, 2.0f);
    {
        std::vector<unsigned short> hq(OUT_ROWS * (size_t)q_ld), hbk(NB_MAX * (size_t)bk_ld);
        for (auto& v : hq)  v = bf16_host(uni(rng));
        for (auto& v : hbk) v = bf16_host(uni(rng));
        std::vector<int32_t> hbt(NB_MAX);
        for (size_t i = 0; i < NB_MAX; ++i) hbt[i] = (int32_t)i;
        std::shuffle(hbt.begin(), hbt.end(), rng);
        int32_t hcu[2] = {0, (int32_t)OUT_ROWS}, hnc[1] = {(int32_t)NB_MAX};
        CK(hipMemcpy(q,  hq.data(),  hq.size() * 2, hipMemcpyHostToDevice));
        CK(hipMemcpy(bk, hbk.data(), hbk.size() * 2, hipMemcpyHostToDevice));
        CK(hipMemcpy(bt, hbt.data(), hbt.size() * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(cu, hcu, 8, hipMemcpyHostToDevice));
        CK(hipMemcpy(nc, hnc, 4, hipMemcpyHostToDevice));
    }

    /* ---- discipline 4a: mx against a CPU reference on a small shape ---------- */
    {
        const int M = 4, NB = 64;
        CK(hipMemset(out, 0xAA, (size_t)M * NB * 4));
        MxGrid g = mx_grid(M, NB);
        qsa_score_mx_kernel<4><<<dim3(g.gx, g.qt), dim3(kMxWaves * kWave)>>>(
            q, bk, bt, cu, nc, out, M, NB, nseq, (int)g.tpw, q_ld, bk_ld, NB, NB, 0);
        CK(hipDeviceSynchronize());
        std::vector<unsigned short> hq((size_t)M * q_ld), hbk(NB_MAX * (size_t)bk_ld);
        std::vector<int32_t> hbt(NB);
        std::vector<float> ho((size_t)M * NB);
        CK(hipMemcpy(hq.data(),  q,  hq.size() * 2, hipMemcpyDeviceToHost));
        CK(hipMemcpy(hbk.data(), bk, hbk.size() * 2, hipMemcpyDeviceToHost));  /* full history: bt holds shuffled page ids up to NB_MAX */
        CK(hipMemcpy(hbt.data(), bt, NB * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(ho.data(), out, ho.size() * 4, hipMemcpyDeviceToHost));
        const float inv = 1.0f / sqrtf((float)n);
        double maxrel = 0;
        for (int m = 0; m < M; ++m)
            for (int b = 0; b < NB; ++b) {
                float s = 0.0f;
                for (int h = 0; h < heads; ++h) {
                    float d = 0.0f;
                    const unsigned short* qq = hq.data() + (size_t)m * q_ld + (size_t)h * n;
                    const unsigned short* kk = hbk.data() + (size_t)hbt[b] * bk_ld;
                    for (int j = 0; j < n; ++j) d += bf16_val(qq[j]) * bf16_val(kk[j]);
                    s += fmaxf(d, 0.0f);
                }
                float ref = s * inv;
                float got = ho[(size_t)m * NB + b];
                double den = fabs(ref) > 1e-3 ? fabs(ref) : 1e-3;
                double e = fabs(got - ref) / den;
                if (e > maxrel) maxrel = e;
            }
        std::printf("CHECK mx vs CPU reference: max rel %.3g  %s\n", maxrel, maxrel < 3e-2 ? "OK" : "FAIL");

        /* ---- 4b: mx1h+reduce must be BIT-IDENTICAL to mx --------------------- */
        CK(hipMemset(out, 0, (size_t)M * NB * 4));
        CK(hipMemset(plane, 0, 4 * (size_t)M * NB * 4));
        qsa_score_mx_kernel<1><<<dim3(g.gx, g.qt, 4), dim3(kMxWaves * kWave)>>>(
            q, bk, bt, cu, nc, plane, M, NB, nseq, (int)g.tpw, q_ld, bk_ld, NB, NB, 0);
        qsa_score_reduce_kernel<<<(M * NB + 255) / 256, 256>>>(
            plane, out, M * NB, (size_t)M * NB, n);
        CK(hipDeviceSynchronize());
        std::vector<float> ho1(ho.size());
        CK(hipMemcpy(ho1.data(), out, ho1.size() * 4, hipMemcpyDeviceToHost));
        int diff = 0;
        for (size_t i = 0; i < ho.size(); ++i) if (memcmp(&ho1[i], &ho[i], 4) != 0) ++diff;
        std::printf("CHECK mx1h+reduce vs mx: bitwise mismatches %d/%zu  %s\n", diff, ho.size(),
                    diff == 0 ? "OK (determinism claim holds)" : "FAIL");

        /* ---- 4c: scalar vs mx: last-bit noise expected (different order) ------ */
        CK(hipMemset(out, 0, (size_t)M * NB * 4));
        {
            const int VPL = n / kWave;
            dim3 ng((NB + kWaves * kBPW - 1) / (kWaves * kBPW), (M + kQT - 1) / kQT);
            qsa_score_kernel<VPL, 4><<<ng, kThreads>>>(
                (const __hip_bfloat16*)q, (const __hip_bfloat16*)bk, bt, cu, nc, out,
                n, heads, NB, nseq, q_ld, bk_ld, NB, NB);
        }
        CK(hipDeviceSynchronize());
        std::vector<float> ho2(ho.size());
        CK(hipMemcpy(ho2.data(), out, ho2.size() * 4, hipMemcpyDeviceToHost));
        double srel = 0; int tiefl = 0;
        for (size_t i = 0; i < ho.size(); ++i) {
            double den = fabs(ho[i]) > 1e-3 ? fabs(ho[i]) : 1e-3;
            double e = fabs(ho2[i] - ho[i]) / den;
            if (e > srel) srel = e;
            if (memcmp(&ho2[i], &ho[i], 4) != 0) ++tiefl;
        }
        std::printf("CHECK scalar vs mx: max rel %.3g, differing lanes %d/%zu\n", srel, tiefl, ho.size());

        /* ---- 4d: thread-core vs mx: last-bit ties expected (different tree) ---- */
        CK(hipMemset(out, 0, (size_t)M * NB * 4));
        qsa_score_thread_kernel<<<dim3((NB + TS_BR - 1) / TS_BR, (M + TS_Q - 1) / TS_Q), kThreads>>>(
            q, bk, bt, out, M, NB, q_ld, bk_ld, NB);
        CK(hipDeviceSynchronize());
        std::vector<float> ho3(ho.size());
        CK(hipMemcpy(ho3.data(), out, ho3.size() * 4, hipMemcpyDeviceToHost));
        double trem = 0; int tie3 = 0;
        for (size_t i = 0; i < ho.size(); ++i) {
            double den = fabs(ho[i]) > 1e-3 ? fabs(ho[i]) : 1e-3;
            double e = fabs(ho3[i] - ho[i]) / den;
            if (e > trem) trem = e;
            if (memcmp(&ho3[i], &ho[i], 4) != 0) ++tie3;
        }
        std::printf("CHECK thread vs mx: max rel %.3g, differing lanes %d/%zu\n", trem, tie3, ho.size());
    }

    /* ---- timing table ---------------------------------------------------------- */
    struct Shape { const char* tag; int M, nb; };
    Shape shapes[] = {
        {"decode  M=1    nb=100355",    1, 100355},
        {"decode  M=2    nb=100355",    2, 100355},
        {"decode  M=4    nb=100355",    4, 100355},
        {"verify  M=8    nb=100355",    8, 100355},
        {"prefill M=64   nb=32768",    64,  32768},
        {"prefill M=256  nb=32768",   256,  32768},
        {"prefill M=2048 nb=16384",  2048,  16384},
        {"prefill M=2048 nb=32768",  2048,  32768},
    };

    for (const Shape& sh : shapes) {
        MxGrid g = mx_grid(sh.M, sh.nb);
        const double key_bytes = (double)sh.nb * bk_ld * 2.0;   /* one read of the history */
        int32_t hnc = sh.nb, hcu[2] = {0, sh.M};
        CK(hipMemcpy(nc, &hnc, 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(cu, hcu, 8, hipMemcpyHostToDevice));

        /* raw read ceiling on the same key stream, repeated past cache */
        {
            int reps = (int)(600e6 / key_bytes) + 1;
            double rb = key_bytes * reps;
            probe::Timing t = probe::time_gpu([&] {
                for (int i = 0; i < reps; ++i)
                    probe::raw_read_kernel<<<g.gx * kMxWaves * 16 + 1, 256>>>(
                        (const uint4*)bk, (size_t)(sh.nb * bk_ld * 2 / 16), scratch);
            }, 5);
            probe::report((std::string("  ceiling ") + sh.tag).c_str(), rb, t);
        }

        /* mx (production) */
        {
            probe::Timing t = probe::time_gpu([&] {
                qsa_score_mx_kernel<4><<<dim3(g.gx, g.qt), dim3(kMxWaves * kWave)>>>(
                    q, bk, bt, cu, nc, out, sh.M, sh.nb, nseq, (int)g.tpw,
                    q_ld, bk_ld, sh.nb, sh.nb, 0);
            }, 10);
            probe::report((std::string("  mx      ") + sh.tag).c_str(), key_bytes, t);
        }

        /* mx1h: 4 head passes + ordered reduce (skipped where the plane slab is too small) */
        if ((size_t)sh.M * sh.nb <= PL_ROWS * PL_NB) {
            const size_t pstride = (size_t)sh.M * sh.nb;
            const int total = sh.M * sh.nb;
            probe::Timing t = probe::time_gpu([&] {
                qsa_score_mx_kernel<1><<<dim3(g.gx, g.qt, 4), dim3(kMxWaves * kWave)>>>(
                    q, bk, bt, cu, nc, plane, sh.M, sh.nb, nseq, (int)g.tpw,
                    q_ld, bk_ld, sh.nb, sh.nb, 0);
                qsa_score_reduce_kernel<<<(total + 255) / 256, 256>>>(plane, out, total, pstride, n);
            }, 10);
            probe::report((std::string("  mx1h    ") + sh.tag).c_str(), key_bytes, t);
        } else {
            std::printf("RESULT   mx1h     %s -- skipped (plane slab %.0f MB > %.0f MB)\n",
                        sh.tag + 8, (double)(4 * sh.M * sh.nb * 4) / 1e6,
                        (double)(4 * PL_ROWS * PL_NB * 4) / 1e6);
        }

        /* thread-core (Strata port) */
        {
            dim3 ng((sh.nb + TS_BR - 1) / TS_BR, (sh.M + TS_Q - 1) / TS_Q);
            probe::Timing t = probe::time_gpu([&] {
                qsa_score_thread_kernel<<<ng, kThreads>>>(
                    q, bk, bt, out, sh.M, sh.nb, q_ld, bk_ld, sh.nb);
            }, 10);
            probe::report((std::string("  thread  ") + sh.tag).c_str(), key_bytes, t);
        }

        /* scalar (reference) */
        {
            const int VPL = n / kWave;
            dim3 ng((sh.nb + kWaves * kBPW - 1) / (kWaves * kBPW), (sh.M + kQT - 1) / kQT);
            probe::Timing t = probe::time_gpu([&] {
                qsa_score_kernel<VPL, 4><<<ng, kThreads>>>(
                    (const __hip_bfloat16*)q, (const __hip_bfloat16*)bk, bt, cu, nc, out,
                    n, heads, sh.nb, nseq, q_ld, bk_ld, sh.nb, sh.nb);
            }, 10);
            probe::report((std::string("  scalar  ") + sh.tag).c_str(), key_bytes, t);
        }
        std::printf("RESULT grid[%s] gx=%u qt=%u tpw=%u waves=%llu\n", sh.tag, g.gx, g.qt, g.tpw,
                    (unsigned long long)g.gx * kMxWaves * g.qt);
    }

    CK(hipFree(q)); CK(hipFree(bk)); CK(hipFree(bt)); CK(hipFree(cu)); CK(hipFree(nc));
    CK(hipFree(out)); CK(hipFree(plane)); CK(hipFree(scratch));
    return 0;
}
