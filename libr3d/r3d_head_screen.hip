/* r3d_head_screen.hip -- the head screen: a small-copy pre-pass over the lm_head that replaces
 * the full-vocab int8 read + row_topk with  screen -> tau/collect/rank -> rescore(logit_rerank_i8).
 *
 * The production head is int8 (logits_gemm_i8, r3d_logits_gemm_i8.hip): 248320 rows of
 * K int8 codes + K/128 bf16 group scales + a 16-byte tail, ~508 MB read in full every decode
 * call (~963 us), then row_topk (~415 us) for the exact per-row top-R. docs/nibbler-draft-survey.md
 * candidate 1: read a SMALL COPY instead -- a 4-bit re-quantisation of the same head, ~262 MB at
 * production geometry (N=248320, K=2048) -- get approximate logits a_v plus a per-(row, vocab)
 * error bound eps, keep only the candidates whose bound clears tau, and rescore those exactly
 * with the existing logit_rerank_i8.
 *
 * Screen row format (the IQR TB=4 lm row's code+scale payload, WITHOUT its 16-byte tail --
 * the screen has no per-row pad; the shared table lives after the last row):
 *     K/2 bytes of 4-bit codes (LSB-first, two codes per byte)
 *   + K/128 * 2 bytes of bf16 group scales
 *   = hs_row_bytes(K) = align16(K/2 + K/64)  (1056 B at K=2048)
 * Each code indexes the SHARED 16-entry int8 table at hs_table(w, N, stride) -- one 16-byte
 * block for every row, exactly as logits_gemm_i8's lm_table does (r3d_logits_gemm_i8.hip:35).
 * The table's 16 levels are the uniform quantisation of the head's own int8 code range, and the
 * group scale multiplies the looked-up level exactly as logits_gemm_i8 multiplies its code.
 *
 * The bound. For a group g, the screen value is s_g * <t_g[c4_g(v)], x_g> and the head value is
 * s_g * <c8_g, x_g>, so per group |delta| <= s_g * ||t_g - c8_g||_2 * ||x_g||_2
 * (Cauchy-Schwarz), and summing groups (triangle inequality):
 *     |z_v - a_v| <= sum_g EG[n, g] * ||x[m, 128g : 128g+128]||_2  =:  eps[m, v]
 * with EG[n, g] = || t - c8 ||_2 over the group's 128 codes (host-computed at load time, f32).
 * eps is a HARD bound (per-group errors may add coherently -- no cancellation assumed), which is
 * what makes rule B's keep test exact: a kept v has z_v >= lo_v >= tau >= hi_w >= z_w for every
 * emitted w, so the exact top-c is inside the kept set. Recall is measured by the probe anyway.
 * The x group norms are precomputed once per call (hs_xnorm_kernel, [M, nkb] f32 -- X read once)
 * and eps_v is formed at the screen kernel's store phase from EG[n, g] * xnorm[m, g]; no per-(m,n)
 * x-row re-read, no eps scratch plane.
 *
 * tau/collect/rank (r3d_rad_head_screen_collect): per row m, with lo_v = a_v - eps_v and
 * hi_v = a_v + eps_v:
 *   tau[m]  = the ktop-th largest lo_v over v (the bound of the ktop-th best approximate logit);
 *   keep    = { v : hi_v >= tau[m] }  (bound clears tau -- the exact-recall rule);
 *   emit    = the top-c candidates by lo_v (desc), ties id asc -- c <= ktop, what rescore gets.
 * kept[m] = |keep|, over[m] = 1 when |keep| > c (kept candidates beyond the emit cap were
 * dropped, so the row's true top-c may be incomplete). VAL = lo (the ranking key).
 *
 * Operands:
 *   head_screen:           X bf16 [M, K]  W i8 [N, stride]  EG f32 [N, nkb]
 *                          -> AO f32 [M, N] (a_v)  EO f32 [M, N] (eps_v)
 *                          (operand 5 is unused; the xnorm buffer comes from a->scratch)
 *   head_screen_collect:   AO f32 [M, N]  EO f32 [M, N]
 *                          -> IDX i32 [M, c]  VAL f32 [M, c]  KEPT i32 [M] (opt)  OVER i32 [M] (opt)
 *                          params: ktop (tau rank, <= 32; IDX width c <= ktop)
 */
#include "r3d.h"
#include "r3d_args.h"
#include "r3d_codecs.h"

#include <cstdint>
#include <cstring>
#include <cmath>

/* ================================================================== host-side helpers */

/* The screen row's byte size: K/2 code bytes + K/64 scale bytes (K/128 groups * 2 B), 16-aligned.
 * The i8 head's row (r3d_i8lm_row_bytes) adds a 16 B tail; the screen row does not -- its table
 * is the single shared block after the last row (hs_table). At K=2048: 1024 + 32 = 1056 B. */
static inline long long hs_row_bytes(long long K) {
    const long long b = K / 2 + K / 64;
    return (b + 15) & ~15LL;
}

/* The shared 16-entry int8 table: ONE 16-byte block (4 dwords) for every row, 256-byte aligned,
 * right after the last row -- lm_table's pattern (r3d_logits_gemm_i8.hip:35-45), not a per-row
 * copy. The host writes the image's first N*stride bytes, then this block. */
R3D_HD const uint8_t* hs_table(const uint8_t* w, long long N, long long stride) {
    const long long base = (long long)N * stride;
    return w + ((base + 255) & ~255LL);
}

/* The 4-bit unpack: copies of r3d_logits_gemm_i8.hip's lm_table / lm_lookup4 / lm_codes16
 * (:35-101), which the IQR WMMA arm uses for the same job. A lookup of four codes is ONE v_perm
 * per group of eight table entries (`__builtin_amdgcn_perm`), the groups chosen bytewise by the
 * codes' upper bits -- register-only, no LDS gather per element. The scalar `tv[code]` gather this
 * replaced ran ~5x below bandwidth at M=1 (158 GB/s vs the i8 head's 849-925). */
R3D_HD void hs_table16(const uint8_t* w, uint32_t rows, uint32_t w_ld, uint32_t (&tv)[16]) {
#pragma unroll
    for (uint32_t i = 0; i < 16; ++i) tv[i] = 0u;
    const uint32_t* t = (const uint32_t*)(w + ((size_t)rows * w_ld + 255u) / 256u * 256u);
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) tv[i] = t[i]; /* TB = 4: a 16-entry int8 table = 4 dwords */
}
/* The table entries of four codes, one a byte of `x` (x's bytes are 0..15). */
R3D_HD uint32_t hs_lookup4(uint32_t x, const uint32_t (&tv)[16]) {
    const uint32_t lo = x & 0x07070707u;
    uint32_t g[8];
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i)
        if (i < 2u) g[i] = __builtin_amdgcn_perm(tv[2 * i + 1], tv[2 * i], lo);
#pragma unroll
    for (uint32_t b = 3; b < 4; ++b) {
        /* bytes whose bit b is set take the upper half of each pair of groups */
        const uint32_t m = ((x >> b) & 0x01010101u) * 0xFFu;
        const uint32_t half = 1u << (b - 3);
#pragma unroll
        for (uint32_t i = 0; i < 8; i += 2 * half)
            if (i + half < 2u) g[i] = (g[i + half] & m) | (g[i] & ~m);
    }
    return g[0];
}
/* Sixteen consecutive codes from code offset c (a multiple of 16) of a row, as int8 bytes. */
R3D_HD uint4 hs_codes16(const uint8_t* __restrict__ row, uint32_t c, const uint32_t (&tv)[16]) {
    /* 8 bytes from offset 8*(c/16), read from the dword-aligned window over them. */
    const uint32_t off = c / 16u * 8u;
    const uint32_t* p = (const uint32_t*)(row + (off & ~3u));
    uint32_t w[2];
#pragma unroll
    for (uint32_t i = 0; i < 2u; ++i) w[i] = p[i];
    const uint32_t sh = (off & 3u) * 8u;
    uint32_t d[2];
#pragma unroll
    for (uint32_t i = 0; i < 2u; ++i)
        d[i] = __builtin_amdgcn_alignbit(i + 1u < 2u ? w[i + 1u] : 0u, w[i], sh);
    uint32_t o[4];
#pragma unroll
    for (uint32_t q = 0; q < 4u; ++q) {
        uint32_t x = 0;
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            const uint32_t bit = (q * 4u + j) * 4u, i = bit >> 5, s = bit & 31u;
            const uint32_t v = (s + 4u <= 32u ? d[i] >> s
                                              : __builtin_amdgcn_alignbit(d[i + 1u], d[i], s)) & 0xfu;
            x |= v << (8u * j);
        }
        o[q] = hs_lookup4(x, tv);
    }
    return make_uint4(o[0], o[1], o[2], o[3]);
}

/* ================================================================== device: the screen */

/* screen: grid ((N + 3) / 4, (M + MT - 1) / MT), block 128 -- the same matvec arm as
 * logits_kernel (four vocab rows per 32-thread wave), but reading the 4-bit screen image and
 * emitting (a_v, eps_v) instead of z_v.
 *
 * eps_v = sum_g EG[n,g] * xnorm[m,g] is formed at the store phase from the precomputed group
 * norms (hs_xnorm_kernel below): 16 EG loads (L2-resident, the EG plane is N*nkb*4 B) + 16 xnorm
 * loads (L1-resident, [M, nkb]) per (m, n), on lane 0 only. The A pass itself is a pure 32-lane
 * dot over the screen image; the m loop breaks at mt exactly as logits_kernel's does (:146 there)
 * -- without the break an M=1 call pays all MT rows of VALU and runs ~8x below bandwidth. */
template <int MT>
__global__ void hs_screen_kernel(const uint16_t* __restrict__ x, const uint8_t* __restrict__ w,
                                 const float* __restrict__ eg, float* __restrict__ a_out,
                                 float* __restrict__ eps_out, const float* __restrict__ xnp,
                                 int M, int N, long long K,
                                 long long stride, int nkb, long long x_ld, long long a_ld,
                                 long long e_ld) {
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int m0 = blockIdx.y * MT;
    const int mt = min(MT, M - m0);

    if (n >= N) return;

    /* The SHARED 16-level table (one block for every row, hs_table) -- held as four dwords in
     * registers; hs_codes16 unpacks sixteen codes with four v_perms, no per-element gather. */
    const uint8_t* wr = w + (size_t)n * (size_t)stride;
    uint32_t tv[16];
    hs_table16(w, (uint32_t)N, (uint32_t)stride, tv);

    /* Per-group scales: K/128 bf16, right after the codes. */
    const uint16_t* sr = (const uint16_t*)(wr + K / 2);

    float acc[MT];
    for (int m = 0; m < MT; ++m) acc[m] = 0.f;

    const int nchunks = (int)(K >> 4); /* 16 codes per chunk */
    for (int c = lane; c < nchunks; c += 32) {
        const int k0 = c << 4;
        const float wsc = bf16_to_f32(sr[k0 >> 7]);
        const uint4 wb = hs_codes16(wr, (uint32_t)k0, tv);
        const uint32_t qw[4] = { wb.x, wb.y, wb.z, wb.w };
        float wv[16];
#pragma unroll
        for (int d = 0; d < 4; ++d)
#pragma unroll
            for (int b = 0; b < 4; ++b)
                wv[4 * d + b] = (float)(int8_t)((qw[d] >> (8 * b)) & 0xffu);
        for (int m = 0; m < MT; ++m) {
            if (m >= mt) break;   /* logits_kernel's matvec does the same; M=1 must not pay MT */
            const uint16_t* xr = x + (long long)m * x_ld + k0;
            float part = 0.f;
#pragma unroll
            for (int e = 0; e < 16; ++e)
                part = fmaf(wv[e], bf16_to_f32(xr[e]), part);
            acc[m] = fmaf(wsc, part, acc[m]);
        }
    }

    for (int m = 0; m < mt; ++m) {
        /* Wave-level sum over the 32 lanes, lane 0 stores -- the logits_kernel pattern. */
        for (int mask = 16; mask > 0; mask >>= 1) {
            acc[m] += __shfl_xor(acc[m], mask);
        }
        if (lane == 0) {
            a_out[(long long)(m0 + m) * a_ld + n] = acc[m];
            float eps = 0.f;
            const float* egn = eg + (long long)n * nkb;
            const float* xgn = xnp + (long long)(m0 + m) * nkb;
            for (int g = 0; g < nkb; ++g) eps = fmaf(egn[g], xgn[g], eps);
            eps_out[(long long)(m0 + m) * e_ld + n] = eps;
        }
    }
}

/* The x group norms: xnorm[m, g] = ||x[m, 128g : 128g+128]||_2 -- one thread per (m, g), X read
 * exactly once per call (M*nkb threads, each 128 bf16 = 256 B). The screen kernel's store phase
 * turns these into eps_v with the EG plane; this replaces the old per-(m,n) eps plane kernel,
 * which re-read the whole x row for every vocab row (~508M L1 loads at N=248320, M=1). */
__global__ void hs_xnorm_kernel(const uint16_t* __restrict__ x, float* __restrict__ xnorm,
                                int M, int nkb, long long x_ld) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = idx / nkb, g = idx % nkb;
    if (m >= M) return;
    const uint16_t* p = x + (long long)m * x_ld + (long long)g * 128;
    float acc = 0.f;
    for (int j = 0; j < 128; ++j) {
        const float v = bf16_to_f32(p[j]);
        acc = fmaf(v, v, acc);
    }
    xnorm[idx] = sqrtf(acc);
}

/* ================================================================== device: tau/collect/rank */

/* One block per row, 1024 threads. Phase 1: every thread scans its share of the row, keeping
 * the top `ktop` by (lo desc, id asc) in registers (kc <= 32). Phase 2: ktop rounds of block
 * argmax -- each round every thread presents its register list's CURRENT head ka[ptr]/ki[ptr]
 * and only the winning thread advances ptr -> the winners in order; tau = the ktop-th winner's lo.
 * (Popping the shared s_head/s_idx copies instead would present each thread's #1 exactly once:
 * the emitted set would be the top-ktop of the 1024 thread-heads, not the true global top-ktop.)
 * Phase 3: re-scan to count kept = #{v : hi_v >= tau} (hi = a + eps; the hard-bound rule).
 * Phase 4: emit the winners' ids (top-c by lo, id asc on ties) + their lo as VAL.
 * Phase 5: kept[m] and over[m] = (kept > c). */
__global__ void hs_collect_kernel(const float* __restrict__ a, const float* __restrict__ eps,
                                  int32_t* __restrict__ idx_out, float* __restrict__ val_out,
                                  int32_t* __restrict__ kept_out, int32_t* __restrict__ over_out,
                                  int M, int N, int ktop, int c) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int NT = blockDim.x;
    const float* ep = eps + (long long)m * N;
    const float* ap = a + (long long)m * N;

    __shared__ float s_head[1024];
    __shared__ int32_t s_idx[1024];
    __shared__ int32_t s_cnt[1024];
    __shared__ float s_wu[32];
    __shared__ int32_t s_wi[32];
    __shared__ int32_t s_wp[32];
    __shared__ float s_ev[32];
    __shared__ int32_t s_ei[32];
    __shared__ int32_t s_win;

    /* ---- phase 1: per-thread top-`ktop` by (lo desc, id asc) ---- */
    const float NEGB = -3.4028235e38f;
    float ka[32];
    int32_t ki[32];
    int kc = 0;
    for (int v = tid; v < N; v += NT) {
        const float lo = ap[v] - ep[v];
        if (kc < ktop) {
            int pos = kc;
            for (int j = 0; j < kc; ++j) {
                if (lo > ka[j] || (lo == ka[j] && v < ki[j])) { pos = j; break; }
            }
            for (int j = kc; j > pos; --j) { ka[j] = ka[j - 1]; ki[j] = ki[j - 1]; }
            ka[pos] = lo;
            ki[pos] = v;
            ++kc;
        } else if (lo > ka[kc - 1] || (lo == ka[kc - 1] && v < ki[kc - 1])) {
            int pos = kc - 1;
            for (int j = 0; j < kc - 1; ++j) {
                if (lo > ka[j] || (lo == ka[j] && v < ki[j])) { pos = j; break; }
            }
            for (int j = kc - 1; j > pos; --j) { ka[j] = ka[j - 1]; ki[j] = ki[j - 1]; }
            ka[pos] = lo;
            ki[pos] = v;
        }
    }
    /* ---- phase 2: ktop rounds of block argmax -> winners + tau ---- */
    float tau = 0.f;
    int ptr = 0;
    for (int r = 0; r < ktop; ++r) {
        const bool has = ptr < kc;
        const float u = has ? ka[ptr] : NEGB;
        const int id = has ? ki[ptr] : 0x7fffffff;
        float bu = u;
        int bi = id, bp = tid;
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float ou = __shfl_xor(bu, mask);
            const int oi = __shfl_xor(bi, mask);
            const int op = __shfl_xor(bp, mask);
            if (ou > bu || (ou == bu && oi < bi)) { bu = ou; bi = oi; bp = op; }
        }
        if ((tid & 31) == 0) { s_wu[tid >> 5] = bu; s_wi[tid >> 5] = bi; s_wp[tid >> 5] = bp; }
        __syncthreads();
        if (tid == 0) {
            float bv = s_wu[0];
            int bi = s_wi[0], bp = s_wp[0];
            for (int q = 1; q < 32; ++q)
                if (s_wu[q] > bv || (s_wu[q] == bv && s_wi[q] < bi)) { bv = s_wu[q]; bi = s_wi[q]; bp = s_wp[q]; }
            s_ev[r] = bv;
            s_ei[r] = bi;
            if (r == ktop - 1) tau = bv;
            s_win = bp;
        }
        __syncthreads();
        if (tid == s_win) ++ptr;
        __syncthreads();
    }

    /* ---- phase 3: count kept = #{v : hi_v >= tau} ---- */
    {
        int cnt = 0;
        for (int v = tid; v < N; v += NT) cnt += ((ap[v] + ep[v]) >= tau) ? 1 : 0;
        s_cnt[tid] = cnt;
        __syncthreads();
        for (int stride2 = NT >> 1; stride2 > 0; stride2 >>= 1) {
            if (tid < stride2) s_cnt[tid] += s_cnt[tid + stride2];
            __syncthreads();
        }
        if (tid == 0) {
            if (kept_out) kept_out[m] = s_cnt[0];
            if (over_out) over_out[m] = (s_cnt[0] > c) ? 1 : 0;
        }
    }

    /* ---- phase 4: emit the top-c winners (recorded in phase 2), lo desc / id asc ---- */
    if (tid == 0) {
        for (int r = 0; r < c; ++r) {
            idx_out[(long long)m * c + r] = s_ei[r];
            val_out[(long long)m * c + r] = s_ev[r];
        }
    }
}

/* ================================================================== shims */

extern "C" int r3d_rad_head_screen(const RadArgs* a, RadStream s) {
    const RadTensor* X  = r3d_opt(a, 0);
    const RadTensor* W  = r3d_opt(a, 1);
    const RadTensor* EG = r3d_opt(a, 2);
    const RadTensor* AO = r3d_opt(a, 3);
    const RadTensor* EO = r3d_opt(a, 4);
    const RadTensor* XN = r3d_opt(a, 5); /* x group norms [M, nkb] f32 (hs_xnorm_kernel's output) */
    if (!X || !W || !EG || !AO || !EO || !XN) return R3D_NO(RAD_E_INVAL);
    if (X->dtype != RAD_BF16 || W->dtype != RAD_I8 || EG->dtype != RAD_F32 ||
        AO->dtype != RAD_F32 || EO->dtype != RAD_F32 || XN->dtype != RAD_F32)
        return R3D_NO(RAD_E_DTYPE);

    const long long K = r3d_geti_or(a, "n_embd", r3d_dim(X, 1));
    const int N = (int)r3d_dim(W, 0);
    const int nkb = (int)(K >> 7);
    if (K % 128 || nkb < 1 || nkb > 64) return R3D_NO(RAD_E_SHAPE);
    if (r3d_dim(EG, 0) != N || r3d_dim(EG, 1) != nkb) return R3D_NO(RAD_E_SHAPE);

    long long Mll = 0, Ma = 0, Mb = 0;
    const long long x_ld = r3d_rows_pitch(X, K, &Mll);
    if (x_ld < 0) return R3D_NO(RAD_E_STRIDE);
    const int M = (int)Mll;
    if (M <= 0) return R3D_NO(RAD_E_SHAPE);
    const long long a_ld = r3d_rows_pitch(AO, N, &Ma);
    const long long e_ld = r3d_rows_pitch(EO, N, &Mb);
    if (a_ld < 0 || e_ld < 0) return R3D_NO(RAD_E_STRIDE);
    if (Ma < Mll || Mb < Mll) return R3D_NO(RAD_E_SHAPE);

    // 16 B suffices for every access below: the screen image is read via uint2 (8 B) and the
    // table lives at align256(N*stride). Host-vector buffers (rad_alloc) are 16-aligned; a
    // 256 B requirement would reject valid caller buffers for no kernel benefit.
    if (((uintptr_t)r3d_p(X) & 15) || ((uintptr_t)r3d_p(W) & 15) ||
        ((uintptr_t)r3d_p(EG) & 15)) return R3D_NO(RAD_E_ALIGN);

    /* The x norms' home: operand 5, [M, nkb] f32 contiguous. */
    if (r3d_dim(XN, 0) != Mll || r3d_dim(XN, 1) != nkb) return R3D_NO(RAD_E_SHAPE);
    if (((uintptr_t)r3d_p(XN) & 15)) return R3D_NO(RAD_E_ALIGN);
    float* xnp = (float*)r3d_p(XN);

    const uint16_t* xp = (const uint16_t*)r3d_p(X);
    const uint8_t* wp = (const uint8_t*)r3d_p(W);
    const float* egp = (const float*)r3d_p(EG);
    float* aop = (float*)r3d_p(AO);
    float* eop = (float*)r3d_p(EO);
    const long long stride = hs_row_bytes(K);
    const hipStream_t st = (hipStream_t)s;

    /* The x norms first (the screen kernel's store phase reads them), then the screen. */
    {
        const int nt = M * nkb;
        const dim3 g((unsigned)((nt + 255) / 256));
        hs_xnorm_kernel<<<g, 256, 0, st>>>(xp, xnp, M, nkb, x_ld);
    }
    if (M <= 32) {
        const dim3 grid((unsigned)((N + 3) / 4), (unsigned)((M + 7) / 8));
        hs_screen_kernel<8><<<grid, 128, 0, st>>>(xp, wp, egp, aop, eop, xnp, M, N, K, stride,
                                                  nkb, x_ld, a_ld, e_ld);
    } else {
        const dim3 grid((unsigned)((N + 3) / 4), (unsigned)((M + 31) / 32));
        hs_screen_kernel<32><<<grid, 128, 0, st>>>(xp, wp, egp, aop, eop, xnp, M, N, K, stride,
                                                   nkb, x_ld, a_ld, e_ld);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int r3d_rad_head_screen_collect(const RadArgs* a, RadStream s) {
    const RadTensor* AO = r3d_opt(a, 0);
    const RadTensor* EO = r3d_opt(a, 1);
    const RadTensor* IDX = r3d_opt(a, 2);
    const RadTensor* VAL = r3d_opt(a, 3);
    const RadTensor* KEPT = r3d_opt(a, 4);
    const RadTensor* OVER = r3d_opt(a, 5);
    if (!AO || !EO || !IDX || !VAL) return R3D_NO(RAD_E_INVAL);
    if (AO->dtype != RAD_F32 || EO->dtype != RAD_F32 || IDX->dtype != RAD_I32 ||
        VAL->dtype != RAD_F32) return R3D_NO(RAD_E_DTYPE);
    if (KEPT && KEPT->dtype != RAD_I32) return R3D_NO(RAD_E_DTYPE);
    if (OVER && OVER->dtype != RAD_I32) return R3D_NO(RAD_E_DTYPE);

    const int M = (int)r3d_dim(AO, 0);
    const int N = (int)r3d_dim(AO, 1);
    const int ktop = (int)r3d_geti_or(a, "ktop", r3d_dim(IDX, 1));
    const int c = (int)r3d_dim(IDX, 1);
    if (M <= 0 || N <= 0 || ktop <= 0 || c <= 0 || ktop > 32 || c > ktop)
        return R3D_NO(RAD_E_SHAPE);
    if (r3d_dim(EO, 0) != M || r3d_dim(EO, 1) != N) return R3D_NO(RAD_E_SHAPE);
    if (KEPT && r3d_dim(KEPT, 0) != M) return R3D_NO(RAD_E_SHAPE);
    if (OVER && r3d_dim(OVER, 0) != M) return R3D_NO(RAD_E_SHAPE);

    const hipStream_t st = (hipStream_t)s;
    hs_collect_kernel<<<M, 1024, 0, st>>>((const float*)r3d_p(AO), (const float*)r3d_p(EO),
                                          (int32_t*)r3d_p(IDX), (float*)r3d_p(VAL),
                                          KEPT ? (int32_t*)r3d_p(KEPT) : nullptr,
                                          OVER ? (int32_t*)r3d_p(OVER) : nullptr,
                                          M, N, ktop, c);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
