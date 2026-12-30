/* r3d_attn_qsa3.hip -- QSA3's prefill-only sparse attention, ported from the ggml/CUDA
 * fattn-qsa3.cu (E:\software\radiance-qwen4). The kernels' math is the contract; the only changes
 * are the ggml -> libr3d plumbing:
 *
 *   ggml_tensor* operands      -> RadArgs/RadTensor direct reads (r3d_args.h)
 *   ggml_cuda_kernel_launch    -> hipLaunchKernelGGL
 *   qsa3_scratch<T> (pool/slab)-> sub-buffers carved from RadArgs::scratch, 16-byte aligned
 *   dst->op_params scale       -> the "scale" f64 param (r3d_getf, default 1/sqrt(256))
 *   GGML_CUDA_QSA3 env gate    -> RADIANCE_QSA3
 *
 * Five kernel groups, in launch order (line refs are fattn-qsa3.cu):
 *   1. qsa3_rows_kernel  (:79)  -- union builder A: per-query-row bitmap/rank-sort of the top-k
 *                                  cell ids (sortedness check + the two sort fallbacks).
 *   2. qsa3_merge_kernel (:166) -- union builder B: one 128-lane workgroup per group of 4 queries
 *                                  merges the 4 sorted rows into the per-group block union, folding
 *                                  the derived per-cell visibility into the umask bits.
 *   3. qsa3_pack_*       (:307) -- repack the natural [D=256, H, N] F16/BF16/Q8_0 (/Q4_0/Q5_1 for
 *                                  V) cache views into the WMMA F16 block layouts pk16/pv16 in one
 *                                  pass each (bit-identical to the old cast+permute+cont graph).
 *   4. qsa3_attn_kernel<8>/<12> (:498) -- WMMA score + PV + online softmax over 4-key blocks for
 *                                  QSA3_G*HQ = 32..128 rows; the output stage (:734-757) is per-tile
 *                                  F32 in LDS -> a coalesced 16-byte store to `out` (F32, NO gate).
 *   5. the entry + scratch fn below (:766 predicate, :864 scratch, :898 launcher).
 *
 * GATE-FUSE (Option A, milestone 2): the output stage at the bottom of qsa3_attn_kernel stores
 * O/li as F32 with no gate. The planned epilogue replaces it with sigmoid(gate) * (O/li) ->
 * rotate -> q8_rot int8 codes, mirroring attn_paged_gate_had_quant's epilogue (the ghq rows in
 * r3d_rows.cpp); the gate rides as a new operand and the output becomes int8 codes + f32 scales.
 * Milestone 1 keeps the port as-is so the row compiles and selftests; see the marked block.
 *
 * Standalone unit: hip + r3d_args.h only (no r3d_common.h / r3dh_* headers -- they clash with
 * each other, and this unit includes neither family).
 */
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "r3d_args.h"

/* The ggml build defined RDNA3/RDNA4 per arch; ROCm clang names the targets __gfxXXXX__ instead.
 * libr3d compiles for gfx11 (gfx1100/gfx1151), so the RDNA3 arm is the one taken here; the RDNA4
 * arm stays for the gfx12 ports (the shim is verbatim from fattn-qsa3.cu :33-73). */
#if !defined(RDNA3) && !defined(RDNA4)
#if defined(__gfx1200__) || defined(__gfx1201__)
#define RDNA4 1
#elif defined(__gfx1100__) || defined(__gfx1151__) || defined(__gfx1102__)
#define RDNA3 1
#endif
#endif

typedef float v8f  __attribute__((ext_vector_type(8)));

#define QSA3_L2E 1.4426950408889634f
#define QSA3_G 4

// Fragment-layout shim.  Both gens compute a 16x16x16 F16 tile with fp32 accumulation; only the
// lane bookkeeping differs (see gated_delta_net_chunked_bf16.cu vs ..._gfx11.cu):
//   gfx11: 16 halfs/lane (the whole K row, lanes 16-31 mirror 0-15), accumulator m = 2*e + hi
//   gfx12:  8 halfs/lane ("two runs of four": k = 4*hi + {0..3} and 4*hi + 8 + {0..3}), m = 8*hi + e
#if defined(RDNA4)
typedef _Float16 qsa3_frag_t __attribute__((ext_vector_type(8)));
#define QSA3_ACC_M(e, hi) (8*(hi) + (e))
#else
typedef short qsa3_frag_t __attribute__((ext_vector_type(16)));
#define QSA3_ACC_M(e, hi) (2*(e) + (hi))
#endif

// K-contiguous fragment from a 16-wide F16 row (gfx12 reads the lane's two 8-byte runs).
static __device__ __forceinline__ qsa3_frag_t qsa3_frag_row(const uint16_t * row, const int hi) {
#if defined(RDNA4)
    const uint16_t * p = row + 4 * hi;
    return __builtin_bit_cast(qsa3_frag_t, (uint2[2]){*reinterpret_cast<const uint2 *>(p), *reinterpret_cast<const uint2 *>(p + 8)});
#else
    (void) hi;
    return __builtin_bit_cast(qsa3_frag_t, (uint4[2]){*reinterpret_cast<const uint4 *>(row), *reinterpret_cast<const uint4 *>(row + 8)});
#endif
}

// the kernel's row map is (QSA3_G * HQ) rows = QSA3_G queries x HQ heads (templated for HQ = 8 and HQ = 12)

static __device__ __forceinline__ uint16_t qsa3_f2h(const float f) { return __builtin_bit_cast(uint16_t, (_Float16) f); }
static __device__ __forceinline__ float qsa3_h2f(const uint16_t h) { return (float) __builtin_bit_cast(_Float16, h); }

/* ---- gate-fuse (milestone 2) epilogue helpers -----------------------------------------------
 * Local copies of the ghq row's device helpers -- r3d_attn_decode_h256.hip's r3dh_gq_gate (:869),
 * rad_gpu_fwht_part<8,16> (kernelcommon/rad_gpu_fwht_gfx11.h) and r3dh_q8.h's q8_pack4<true> --
 * reimplemented here because this standalone unit includes neither the r3dh_* nor r3d_common
 * families (:31).  Bit-identical to the ghq epilogue: the bf16 round-to-nearest-even is
 * r3dh_common.h's f32_to_bf16, the Hadamard's cross-lane exchange is __shfl_xor (r3dh_q8.h:47-49
 * documents it as bit-identical to r3dh_fwht.h's DPP butterflies), and the int8 codes are
 * q8_pack4<true>'s clamp-to-+-127 round-to-nearest.  The Hadamard here is the width-128 form over
 * VPL=8 values/lane across LPG=16 adjacent lanes -- one 128-column scale group per 16-lane half of
 * the wave, exactly kHaloGqGroup=128 (r3d_attn_decode_h256.hip:867). */
static __device__ __forceinline__ uint16_t qsa3_f32_to_bf16(const float f) {
    const uint32_t u = __float_as_uint(f);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
static __device__ __forceinline__ float qsa3_bf16_to_f32(const uint16_t h) {
    return __int_as_float((int32_t)((uint32_t)h << 16));
}
/* sigmoid(gate) * x with both operands bf16 and the product rounded to bf16: r3dh_gq_gate verbatim. */
static __device__ __forceinline__ uint16_t qsa3_gq_gate(const uint16_t gb, const uint16_t xb) {
    const float    gv = qsa3_bf16_to_f32(gb);
    const uint16_t ab = qsa3_f32_to_bf16(1.0f / (1.0f + expf(-gv)));
    return qsa3_f32_to_bf16(qsa3_bf16_to_f32(ab) * qsa3_bf16_to_f32(xb));
}
/* One Hadamard butterfly stage across the lanes a mask selects (rad_gpu_fwht_xstage). */
template <int VPL, int MASK>
static __device__ __forceinline__ void qsa3_fwht_xstage(float* v, int lane) {
    const unsigned int sm = (lane & MASK) ? 0x80000000u : 0u;
#pragma unroll
    for (int j = 0; j < VPL; ++j) {
        const float o = __shfl_xor(v[j], MASK, 32);
        v[j] = __int_as_float(__float_as_uint(v[j]) ^ sm) + o;
    }
}
/* The width-(VPL*LPG) Hadamard of a block VPL contiguous values/lane over LPG adjacent lanes
 * (rad_gpu_fwht_part).  In-lane stages by ascending stride, then one cross-lane stage per power of
 * two below LPG; a butterfly's two results do not depend on the lane that holds an index, so any
 * (VPL, LPG) with the same product gives the same bits. */
template <int VPL, int LPG>
static __device__ __forceinline__ void qsa3_fwht_part(float* v, int lane) {
#pragma unroll
    for (int h = 1; h < VPL; h <<= 1)
#pragma unroll
        for (int j = 0; j < VPL; ++j)
            if ((j & h) == 0) { const float a = v[j], b = v[j + h]; v[j] = a + b; v[j + h] = a - b; }
    if constexpr (LPG > 1)  qsa3_fwht_xstage<VPL, 1>(v, lane);
    if constexpr (LPG > 2)  qsa3_fwht_xstage<VPL, 2>(v, lane);
    if constexpr (LPG > 4)  qsa3_fwht_xstage<VPL, 4>(v, lane);
    if constexpr (LPG > 8)  qsa3_fwht_xstage<VPL, 8>(v, lane);
    if constexpr (LPG > 16) qsa3_fwht_xstage<VPL, 16>(v, lane);
}
/* Four values times `inv` as four int8 codes in one dword, value 0 in the low byte: q8_pack4<true>. */
static __device__ __forceinline__ uint32_t qsa3_q8_pack4(float a, float b, float c, float d, float inv) {
    const int ia = (int)rintf(fminf(fmaxf(a * inv, -127.0f), 127.0f));
    const int ib = (int)rintf(fminf(fmaxf(b * inv, -127.0f), 127.0f));
    const int ic = (int)rintf(fminf(fmaxf(c * inv, -127.0f), 127.0f));
    const int id = (int)rintf(fminf(fmaxf(d * inv, -127.0f), 127.0f));
    return ((uint32_t)ia & 0xFFu) | (((uint32_t)ib & 0xFFu) << 8) |
           (((uint32_t)ic & 0xFFu) << 16) | (((uint32_t)id & 0xFFu) << 24);
}

// Portable WMMA dispatch: gfx12 renamed the builtin and uses the 8-half fragment above; gfx11 keeps
// the first-gen builtin and its 16-half fragment.  The entry is gated to RDNA3 (libr3d is gfx11
// only; fattn-qsa3.cu gated to RDNA3_0/RDNA3_5/RDNA4), so only the matching arm is ever launched.
static __device__ __forceinline__ v8f qsa3_wmma_f16(const qsa3_frag_t a, const qsa3_frag_t b, const v8f c) {
#if defined(RDNA4)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#elif defined(RDNA3)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    return c; // RDNA1/RDNA2: no WMMA; qsa3 is runtime-gated to RDNA3/RDNA4
#endif
}

// The ggml block structs the q8_0/q4_0/q5_1 pack paths read (libquant/lq_ggml_port.h's copies of
// ggml-common.h; `d` kept as its raw bit pattern so qsa3_h2f/qsa3_f2h do the conversion).
struct qsa3_block_q8_0 { uint16_t d; int8_t  qs[32]; };   // 34 B, one f16 scale per 32 codes
struct qsa3_block_q4_0 { uint16_t d; uint8_t qs[16]; };   // 18 B, two 4-bit codes per byte
struct qsa3_block_q5_1 { uint16_t d; uint16_t m; uint8_t qh[4]; uint8_t qs[16]; }; // 24 B, d/m + the 5th bit

// ------------------------------------------------------------------------------------------------------------
// union builder, kernel A: per query row, check that the (validity-transformed) row is non-decreasing; if not,
// rank-sort it into srow[q] and set sflag[q]. Sentinel 0x7FFFFFFF for invalid (-1 / >= nk) entries.
#define QSA3_SENT 0x7FFFFFFF
__global__ __launch_bounds__(256) void qsa3_rows_kernel(
        const int * __restrict__ ids, const size_t i1, const int ns, const int nk, const int bitmap_words,
        int * __restrict__ srow, int * __restrict__ sflag) {
    extern __shared__ int ent[];   // [ns] normalized keys (the sortedness check and the fallback sort)
    // Bitmap path (only when bitmap_words > 0, see the entry): a nk-bit cell presence map plus the
    // 256 per-lane scan offsets, carved out of the same dynamic smem right after ent.
    uint32_t * bitmap = reinterpret_cast<uint32_t *>(ent + ns);
    int      * ssum   = reinterpret_cast<int *>(bitmap + bitmap_words);
    __shared__ int unsorted;
    __shared__ int nvalid;
    const int q = blockIdx.x, tid = threadIdx.x;
    const int * row = reinterpret_cast<const int *>(reinterpret_cast<const char *>(ids) + (size_t) q * i1);
    for (int j = tid; j < ns; j += 256) { const int key = row[j]; ent[j] = (key >= 0 && key < nk) ? key : QSA3_SENT; }
    if (tid == 0) { unsorted = 0; }
    __syncthreads();
    for (int j = tid; j + 1 < ns; j += 256) { if (ent[j] > ent[j+1]) { unsorted = 1; } }
    __syncthreads();
    if (unsorted) {
        int * dst = srow + (size_t) q * ns;
        if (bitmap_words > 0) {
            // The row is the indexer's top-k selection, i.e. a SET of cell ids, so a presence bitmap
            // enumerates it in ascending order - exactly the order the rank sort produces - for
            // O(ns + nk/32) per row instead of O(ns^2).  The rows are long contiguous runs of a few
            // ranges, so the bitmap is also dense and the popcount scan is cheap.
            for (int i = tid; i < bitmap_words; i += 256) { bitmap[i] = 0u; }
            __syncthreads();
            for (int j = tid; j < ns; j += 256) {
                const int v = ent[j];
                if (v >= 0 && v < nk) { atomicOr(&bitmap[v >> 5], 1u << (v & 31)); }
            }
            __syncthreads();
            const int per = (bitmap_words + 255) / 256;
            const int w0  = tid * per, w1 = min(w0 + per, bitmap_words);
            int cnt = 0;
            for (int w = w0; w < w1; ++w) { cnt += __popc(bitmap[w]); }
            ssum[tid] = cnt;
            __syncthreads();
            if (tid == 0) {
                int run = 0;
                for (int i = 0; i < 256; ++i) { const int v = ssum[i]; ssum[i] = run; run += v; }
                nvalid = run;
            }
            __syncthreads();
            int o = ssum[tid];
            for (int w = w0; w < w1; ++w) {
                uint32_t m = bitmap[w];
                while (m) { const int b = __ffs(m) - 1; m &= m - 1; dst[o++] = (w << 5) + b; }
            }
            __syncthreads();
            // sentinels sort after every valid key (the merge kernel binary-searches for the first
            // entry >= QSA3_SENT to get a row's valid count)
            if (tid == 0) { for (int i = nvalid; i < ns; ++i) { dst[i] = QSA3_SENT; } }
        } else {
            // nk is too large for the bitmap budget: the plain cell-level rank sort
            for (int j = tid; j < ns; j += 256) {
                const int e = ent[j];
                int rank = 0;
                for (int k = 0; k < ns; ++k) { const int f = ent[k]; rank += (f < e) || (f == e && k < j); }
                dst[rank] = e;
            }
        }
    }
    if (tid == 0) { sflag[q] = unsorted; }
}

// kernel B: one workgroup (128 lanes) per group of 4 queries. Lane = key sub-range; the range boundaries are the
// quantiles of the first non-empty row (block aligned), so the work per lane is balanced for the real (sorted,
// similar) rows. Each lane merges the 4 sorted rows inside its range: pass 1 counts, block-wide prefix sum,
// pass 2 writes.
#define QSA3_MERGE_LANES 128
static __device__ __forceinline__ int qsa3_get(const int * __restrict__ p, const int j, const int nk, const bool raw) {
    const int key = p[j];
    return raw ? ((key >= 0 && key < nk) ? key : QSA3_SENT) : key;
}

// Per-cell visibility (the derived-visibility predicate the VEC kernel applies): a cell is visible
// for a query iff 0 <= cell_vis[c] <= q_vis[q].  It is folded into the per-(query,cell) `umask` bit
// here, at merge time, so the attention kernel needs no per-cell load/branch in its hot loop: the
// block-level `kv` test it already does then carries the same -inf.  Bit-identical to applying the
// predicate in the attention kernel (the umask bit indexes the same cell: 4*block + cc).
// `cell_vis` is the caller's row for THIS query's sequence column (a unified cache holds every
// sequence of the batch in one stream, so a cell's owning sequence is a per-QUERY property).
static __device__ __forceinline__ bool qsa3_cell_visible(const int * cell_vis, const int qv, const int c) {
    if (cell_vis == nullptr) { return true; }
    const int cv = cell_vis[c];
    return cv >= 0 && cv <= qv;
}

__global__ __launch_bounds__(QSA3_MERGE_LANES) void qsa3_merge_kernel(
        const int * __restrict__ ids, const size_t i1, const int n_q, const int ns, const int nk,
        const int * __restrict__ srow, const int * __restrict__ sflag,
        const int * __restrict__ cell_vis, const int * __restrict__ q_vis,
        const int * __restrict__ q_vis_col,
        uint32_t * __restrict__ ublk, uint16_t * __restrict__ umask, int * __restrict__ ucount, const int cap) {
    extern __shared__ int rows_s[];
    __shared__ int scan_s[QSA3_MERGE_LANES];
    const int lane = threadIdx.x;
    const int g = blockIdx.x;
    // per-query visibility key (only when the derived-visibility predicate is in force; the mask path
    // passes cell_vis == nullptr and is applied by the attention kernel), and the per-query cell
    // COLUMN when the batch holds more than one sequence
    const int * cvis = cell_vis;
    const int * cvisq[QSA3_G];
    int qvv[QSA3_G];
#pragma unroll
    for (int qi = 0; qi < QSA3_G; ++qi) {
        qvv[qi]   = (cvis != nullptr && q_vis != nullptr) ? q_vis[QSA3_G*g + qi] : 0;
        cvisq[qi] = cvis != nullptr ? cvis + (q_vis_col != nullptr ? (size_t) q_vis_col[QSA3_G*g + qi]*nk : 0) : nullptr;
    }
#pragma unroll
    for (int qi = 0; qi < QSA3_G; ++qi) {
        const int q = QSA3_G * g + qi;
        int * dst = rows_s + qi * ns;
        if (q < n_q) {
            const bool rw = sflag[q] == 0;
            const int * src = rw ? reinterpret_cast<const int *>(reinterpret_cast<const char *>(ids) + (size_t) q * i1) : srow + (size_t) q * ns;
            for (int j = lane; j < ns; j += QSA3_MERGE_LANES) { dst[j] = qsa3_get(src, j, nk, rw); }
        } else {
            for (int j = lane; j < ns; j += QSA3_MERGE_LANES) { dst[j] = QSA3_SENT; }
        }
    }
    __syncthreads();
    const int * rp[QSA3_G]; bool raw[QSA3_G]; int cnt[QSA3_G];
#pragma unroll
    for (int qi = 0; qi < QSA3_G; ++qi) {
        raw[qi] = false; rp[qi] = rows_s + qi * ns;
        int a = 0, b = ns;
        while (a < b) { const int mid = (a + b) >> 1; if (rp[qi][mid] < QSA3_SENT) { a = mid + 1; } else { b = mid; } }
        cnt[qi] = a;
    }
    int kmax = -1, ref = -1;
#pragma unroll
    for (int qi = 0; qi < QSA3_G; ++qi) {
        if (cnt[qi] > 0) { kmax = max(kmax, qsa3_get(rp[qi], cnt[qi] - 1, nk, raw[qi])); if (ref < 0) { ref = qi; } }
    }
    uint32_t * ob = ublk + (size_t) g * cap;
    uint16_t * om = umask + (size_t) g * cap;
    if (kmax < 0) { if (lane == 0) { ucount[g] = 0; } return; }
    // lane range [lo, hi) in key space, block aligned, from the reference row's quantiles
    const int rc = cnt[ref];
    const int lo = lane == 0 ? 0 : (qsa3_get(rp[ref], (int) (((long long) rc * lane) / QSA3_MERGE_LANES), nk, raw[ref]) & ~3);
    const int hi = lane == QSA3_MERGE_LANES - 1 ? ((kmax + 4) & ~3)
                 : (qsa3_get(rp[ref], (int) (((long long) rc * (lane + 1)) / QSA3_MERGE_LANES), nk, raw[ref]) & ~3);
    int p[QSA3_G], pe[QSA3_G];
#pragma unroll
    for (int qi = 0; qi < QSA3_G; ++qi) {
        int a = 0, b = cnt[qi];
        while (a < b) { const int mid = (a + b) >> 1; if (qsa3_get(rp[qi], mid, nk, raw[qi]) < lo) { a = mid + 1; } else { b = mid; } }
        p[qi] = a; b = cnt[qi];
        while (a < b) { const int mid = (a + b) >> 1; if (qsa3_get(rp[qi], mid, nk, raw[qi]) < hi) { a = mid + 1; } else { b = mid; } }
        pe[qi] = a;
    }
    // pass 1: count union blocks in range
    int n = 0;
    {
        int pp[QSA3_G]; int head[QSA3_G];
#pragma unroll
        for (int qi = 0; qi < QSA3_G; ++qi) { pp[qi] = p[qi]; head[qi] = pp[qi] < pe[qi] ? qsa3_get(rp[qi], pp[qi], nk, raw[qi]) : QSA3_SENT; }
        while (true) {
            int b = QSA3_SENT;
#pragma unroll
            for (int qi = 0; qi < QSA3_G; ++qi) { b = min(b, head[qi]); }
            if (b == QSA3_SENT) { break; }
            b >>= 2;
#pragma unroll
            for (int qi = 0; qi < QSA3_G; ++qi) {
                if (head[qi] != QSA3_SENT && (head[qi] >> 2) == b) {
                    const int * rr = rp[qi];
                    int pn = pp[qi];
                    if ((head[qi] & 3) == 0 && pn + 3 < pe[qi] && rr[pn+3] == head[qi] + 3 && rr[pn+1] == head[qi] + 1 && rr[pn+2] == head[qi] + 2) { pn += 4; }
                    else { do { ++pn; } while (pn < pe[qi] && (rr[pn] >> 2) == b); }
                    pp[qi] = pn; head[qi] = pn < pe[qi] ? rr[pn] : QSA3_SENT;
                }
            }
            ++n;
        }
    }
    scan_s[lane] = n;
    __syncthreads();
    for (int off = 1; off < QSA3_MERGE_LANES; off <<= 1) {
        const int v = lane >= off ? scan_s[lane - off] : 0;
        __syncthreads();
        scan_s[lane] += v;
        __syncthreads();
    }
    const int total = scan_s[QSA3_MERGE_LANES - 1];
    int o = scan_s[lane] - n;
    {
        int head[QSA3_G];
#pragma unroll
        for (int qi = 0; qi < QSA3_G; ++qi) { head[qi] = p[qi] < pe[qi] ? qsa3_get(rp[qi], p[qi], nk, raw[qi]) : QSA3_SENT; }
        while (true) {
            int b = QSA3_SENT;
#pragma unroll
            for (int qi = 0; qi < QSA3_G; ++qi) { b = min(b, head[qi]); }
            if (b == QSA3_SENT) { break; }
            b >>= 2;
            uint32_t mk = 0;
#pragma unroll
            for (int qi = 0; qi < QSA3_G; ++qi) {
                if (head[qi] != QSA3_SENT && (head[qi] >> 2) == b) {
                    const int * rr = rp[qi];
                    int pn = p[qi];
                    if ((head[qi] & 3) == 0 && pn + 3 < pe[qi] && rr[pn+3] == head[qi] + 3 && rr[pn+1] == head[qi] + 1 && rr[pn+2] == head[qi] + 2) {
                        for (int k2 = 0; k2 < 4; ++k2) { if (qsa3_cell_visible(cvisq[qi], qvv[qi], head[qi] + k2)) { mk |= 1u << (4*qi + k2); } }
                        pn += 4;
                    }
                    else { do { const int c2 = rr[pn]; if (qsa3_cell_visible(cvisq[qi], qvv[qi], c2)) { mk |= 1u << (4*qi + (c2 & 3)); } ++pn; } while (pn < pe[qi] && (rr[pn] >> 2) == b); }
                    p[qi] = pn; head[qi] = pn < pe[qi] ? rr[pn] : QSA3_SENT;
                }
            }
            ob[o] = (uint32_t) b; om[o] = (uint16_t) mk; ++o;
        }
    }
    if (lane == QSA3_MERGE_LANES - 1) {
        int t = total;
        while (t & 3) { ob[t] = 0xFFFFFFFFu; om[t] = 0; ++t; }
        ucount[g] = t;
    }
}

// ------------------------------------------------------------------------------------------------------------
// Fused qsa3 pack (session 7).  The graph used to build pk/pv as cast + permute + cont + reshape + permute +
// cont - three passes over the cache, the two `cont`s element-scalar (`cpy_scalar<half,half>`).  These two
// kernels do the whole re-layout in ONE pass from the natural contiguous F16 view `nat [D=256, H=n_head_kv,
// N=n_kv]`, so the packs are bit-identical to the graph form (a pure permutation of the same F16 values):
//   pk[a + 16*k + 64*b + 1024*m] = nat[(a + 16*b) + 256*h + 256*H*n],  m = n/4 + (N/4)*h, k = n&3
//   pv[k + 4*d + 1024*m]         = nat[ d            + 256*h + 256*H*n]
// (D = 16*16 fixes the two 16-wide dims `a` and `b`; both kernels write 32 B / 8 B per thread.)
__global__ __launch_bounds__(256) void qsa3_pack_keys_kernel(
        const uint16_t * __restrict__ nat, uint16_t * __restrict__ pk, const int H, const int N) {
    const int q = N >> 2;                     // 4-key groups per head
    const int total = H * q * 64;             // H * (N/4) * 16 (b) * 4 (k)
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const int n0 = t & 3;                     // k = n & 3
    const int j  = (t >> 2) & 15;             // b = d >> 4
    const int r  = t >> 6;
    const int qq = r % q;                     // n >> 2
    const int h  = r / q;
    const uint16_t * s = nat + (size_t) 16 * j + (size_t) 256 * h + (size_t) 256 * H * (4 * qq + n0);
    uint16_t * d = pk + (size_t) 16 * n0 + (size_t) 64 * j + (size_t) 1024 * ((size_t) qq + (size_t) q * h);
    *reinterpret_cast<uint4 *>(d)     = *reinterpret_cast<const uint4 *>(s);
    *reinterpret_cast<uint4 *>(d + 8) = *reinterpret_cast<const uint4 *>(s + 8);
}

__global__ __launch_bounds__(256) void qsa3_pack_values_kernel(
        const uint16_t * __restrict__ nat, uint16_t * __restrict__ pv, const int H, const int N) {
    const int q = N >> 2;
    const int total = 256 * q * H;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const int d  = t & 255;
    const int r  = t >> 8;
    const int qq = r % q;
    const int h  = r / q;
    const uint16_t * s = nat + d + (size_t) 256 * h + (size_t) 256 * H * (4 * qq);
    uint16_t * o = pv + (size_t) 4 * d + (size_t) 1024 * ((size_t) qq + (size_t) q * h);
    const size_t ks = (size_t) 256 * H;
    uint16_t v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) { v[k] = s[(size_t) k * ks]; }
    *reinterpret_cast<uint2 *>(o) = make_uint2((uint32_t) v[0] | ((uint32_t) v[1] << 16), (uint32_t) v[2] | ((uint32_t) v[3] << 16));
}

static __device__ __forceinline__ uint16_t qsa3_bf16_to_f16(const uint16_t b) {
    return qsa3_f2h(__uint_as_float((uint32_t) b << 16));
}

static __global__ __launch_bounds__(256) void qsa3_pack_keys_bf16_kernel(
        const uint16_t * __restrict__ nat, uint16_t * __restrict__ pk, const int H, const int N) {
    const int q = N >> 2;
    const int total = H * q * 64;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const int n0 = t & 3;
    const int j  = (t >> 2) & 15;
    const int r  = t >> 6;
    const int qq = r % q;
    const int h  = r / q;
    const uint16_t * s = nat + (size_t) 16 * j + (size_t) 256 * h + (size_t) 256 * H * (4 * qq + n0);
    uint16_t * d = pk + (size_t) 16 * n0 + (size_t) 64 * j + (size_t) 1024 * ((size_t) qq + (size_t) q * h);
    uint16_t tmp[16];
#pragma unroll
    for (int a = 0; a < 16; ++a) { tmp[a] = qsa3_bf16_to_f16(s[a]); }
    *reinterpret_cast<uint4 *>(d)     = *reinterpret_cast<const uint4 *>(tmp);
    *reinterpret_cast<uint4 *>(d + 8) = *reinterpret_cast<const uint4 *>(tmp + 8);
}

static __global__ __launch_bounds__(256) void qsa3_pack_values_bf16_kernel(
        const uint16_t * __restrict__ nat, uint16_t * __restrict__ pv, const int H, const int N) {
    const int q = N >> 2;
    const int total = 256 * q * H;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const int d  = t & 255;
    const int r  = t >> 8;
    const int qq = r % q;
    const int h  = r / q;
    const uint16_t * s = nat + d + (size_t) 256 * h + (size_t) 256 * H * (4 * qq);
    uint16_t * o = pv + (size_t) 4 * d + (size_t) 1024 * ((size_t) qq + (size_t) q * h);
    const size_t ks = (size_t) 256 * H;
    uint16_t v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) { v[k] = qsa3_bf16_to_f16(s[(size_t) k * ks]); }
    *reinterpret_cast<uint2 *>(o) = make_uint2((uint32_t) v[0] | ((uint32_t) v[1] << 16), (uint32_t) v[2] | ((uint32_t) v[3] << 16));
}

// Fused Q8_0 dequant + pack for D=256 (8 block_q8_0 per head row): avoids materializing F32/F16
// intermediate cast buffers in the compute graph (saves ~4 GiB/GPU at 1M ctx and 4 KV passes/layer).
static __global__ __launch_bounds__(256) void qsa3_pack_keys_q8_0_kernel(
        const qsa3_block_q8_0 * __restrict__ nat, uint16_t * __restrict__ pk, const int H, const int N) {
    const int q = N >> 2;
    const int total = H * q * 64;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const int n0 = t & 3;
    const int j  = (t >> 2) & 15;             // 16-elem chunk in [0, 15]; 2 chunks per block_q8_0
    const int r  = t >> 6;
    const int qq = r % q;
    const int h  = r / q;
    const qsa3_block_q8_0 * blk = nat + ((size_t) h + (size_t) H * (4 * qq + n0)) * 8 + (j >> 1);
    const float sc = qsa3_h2f(blk->d);
    const int8_t * qs = blk->qs + ((j & 1) << 4);
    uint16_t tmp[16];
#pragma unroll
    for (int a = 0; a < 16; ++a) { tmp[a] = qsa3_f2h(sc * (float) qs[a]); }
    uint16_t * d = pk + (size_t) 16 * n0 + (size_t) 64 * j + (size_t) 1024 * ((size_t) qq + (size_t) q * h);
    *reinterpret_cast<uint4 *>(d)     = *reinterpret_cast<const uint4 *>(tmp);
    *reinterpret_cast<uint4 *>(d + 8) = *reinterpret_cast<const uint4 *>(tmp + 8);
}

static __global__ __launch_bounds__(256) void qsa3_pack_values_q8_0_kernel(
        const qsa3_block_q8_0 * __restrict__ nat, uint16_t * __restrict__ pv, const int H, const int N) {
    const int q = N >> 2;
    const int total = 256 * q * H;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const int d  = t & 255;
    const int r  = t >> 8;
    const int qq = r % q;
    const int h  = r / q;
    const int bidx = d >> 5;                  // block_q8_0 index in [0, 7]
    const int qidx = d & 31;                  // element in [0, 31]
    const size_t step = (size_t) H * 8;
    const qsa3_block_q8_0 * b0 = nat + ((size_t) h + (size_t) H * (4 * qq)) * 8 + bidx;
    uint16_t v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const qsa3_block_q8_0 * bk = b0 + (size_t) k * step;
        v[k] = qsa3_f2h(qsa3_h2f(bk->d) * (float) bk->qs[qidx]);
    }
    uint16_t * o = pv + (size_t) 4 * d + (size_t) 1024 * ((size_t) qq + (size_t) q * h);
    *reinterpret_cast<uint2 *>(o) = make_uint2((uint32_t) v[0] | ((uint32_t) v[1] << 16), (uint32_t) v[2] | ((uint32_t) v[3] << 16));
}

static __global__ __launch_bounds__(256) void qsa3_pack_values_q4_0_kernel(
        const qsa3_block_q4_0 * __restrict__ nat, uint16_t * __restrict__ pv, const int H, const int N) {
    const int q = N >> 2;
    const int total = 256 * q * H;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const int d  = t & 255;
    const int r  = t >> 8;
    const int qq = r % q;
    const int h  = r / q;
    const int bidx = d >> 5;
    const int qidx = d & 31;
    const int byte = qidx & 15;
    const bool hi  = qidx >= 16;
    const size_t step = (size_t) H * 8;
    const qsa3_block_q4_0 * b0 = nat + ((size_t) h + (size_t) H * (4 * qq)) * 8 + bidx;
    uint16_t v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const qsa3_block_q4_0 * bk = b0 + (size_t) k * step;
        const int qv = (hi ? (int)(bk->qs[byte] >> 4) : (int)(bk->qs[byte] & 0x0F)) - 8;
        v[k] = qsa3_f2h(qsa3_h2f(bk->d) * (float) qv);
    }
    uint16_t * o = pv + (size_t) 4 * d + (size_t) 1024 * ((size_t) qq + (size_t) q * h);
    *reinterpret_cast<uint2 *>(o) = make_uint2((uint32_t) v[0] | ((uint32_t) v[1] << 16), (uint32_t) v[2] | ((uint32_t) v[3] << 16));
}

static __global__ __launch_bounds__(256) void qsa3_pack_values_q5_1_kernel(
        const qsa3_block_q5_1 * __restrict__ nat, uint16_t * __restrict__ pv, const int H, const int N) {
    const int q = N >> 2;
    const int total = 256 * q * H;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const int d  = t & 255;
    const int r  = t >> 8;
    const int qq = r % q;
    const int h  = r / q;
    const int bidx = d >> 5;
    const int qidx = d & 31;
    const int byte = qidx & 15;
    const bool hi  = qidx >= 16;
    const size_t step = (size_t) H * 8;
    const qsa3_block_q5_1 * b0 = nat + ((size_t) h + (size_t) H * (4 * qq)) * 8 + bidx;
    uint16_t v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const qsa3_block_q5_1 * bk = b0 + (size_t) k * step;
        uint32_t qh;
        memcpy(&qh, bk->qh, sizeof(qh));
        const int qv = (hi ? (int)(bk->qs[byte] >> 4) : (int)(bk->qs[byte] & 0x0F)) | (int)(((qh >> qidx) & 1u) << 4);
        // ggml's block_q5_1 carries the delta/min pair as one half2 (dm.x = d, dm.y = m).
        const float dx = qsa3_h2f(bk->d), dy = qsa3_h2f(bk->m);
        v[k] = qsa3_f2h(dx * (float) qv + dy);
    }
    uint16_t * o = pv + (size_t) 4 * d + (size_t) 1024 * ((size_t) qq + (size_t) q * h);
    *reinterpret_cast<uint2 *>(o) = make_uint2((uint32_t) v[0] | ((uint32_t) v[1] << 16), (uint32_t) v[2] | ((uint32_t) v[3] << 16));
}

struct qsa3_layout {
    size_t q1, q2, o1, o2, m1;
    size_t gq1, gq2;                 /* gate  [n_q, nh, 256] bf16: head/query pitch in ELEMENTS   */
    size_t q81, q82;                 /* q8    [n_q, nh, 256] i8:   head/query pitch in ELEMENTS   */
    size_t sc1, sc2;                 /* q8_scale [n_q, nh, 2] f32: head/query pitch in ELEMENTS   */
    int nk, n_q, gqa, cap;
    int fuse;                        /* 1 = gate-fuse epilogue (gated out + q8/q8_scale); 0 = F32 O/li */
    float scale;
};

template <int HQ>
__global__ __launch_bounds__(256) void qsa3_attn_kernel(
        const float * __restrict__ q, const uint16_t * __restrict__ pk, const uint16_t * __restrict__ pv,
        const uint16_t * __restrict__ mask,
        const uint32_t * __restrict__ ublk, const uint16_t * __restrict__ umask,
        const int * __restrict__ ucount, float * __restrict__ out,
        const uint16_t * __restrict__ gate, uint8_t * __restrict__ q8, float * __restrict__ q8_scale,
        const qsa3_layout s) {
    constexpr int NROWS  = QSA3_G * HQ;
    constexpr int NTILES = NROWS / 16;
    static_assert(NROWS % 16 == 0 && NTILES >= 2 && NTILES <= 8, "QSA3_G * HQ must be 32..128 in steps of 16");

    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, r = lane & 15, hi = lane >> 4;
    const int g = blockIdx.x, kvh = blockIdx.y;
    __shared__ float4 part[NTILES][8][64];
    __shared__ uint4  ptile[NTILES][32];
    __shared__ float  alpha_s[NROWS];
    __shared__ float  l_s[NROWS];
    /* The gate-fuse gather: one tile's 16 output rows at their full 256-dim width, bf16, so a single
     * wave can own a whole row and run the ghq width-128 Hadamard + int8 quantiser on it.  Only read
     * when s.fuse; the !fuse path keeps using `part` as its F32 staging (ostage) exactly as before. */
    __shared__ uint16_t gfull[16][256];

    const size_t nblk = (size_t) s.nk / 4;
    const uint16_t * pkg = pk + (size_t) kvh * nblk * 1024;
    const uint16_t * pvg = pv + (size_t) kvh * nblk * 1024;
    const uint32_t * gblk = ublk + (size_t) g * s.cap;
    const uint16_t * gmsk = umask + (size_t) g * s.cap;
    const int nchunks = ucount[g] >> 2;

    qsa3_frag_t qf[NTILES][2];
    {
        uint16_t * stage = reinterpret_cast<uint16_t *>(&part[0][0][0]) + w * (NROWS * 32);
        const _Float16 hs = (_Float16) s.scale;
#pragma unroll
        for (int c = 0; c < HQ; ++c) {
            const int row = 4*c + (lane >> 3), dq = 4 * (lane & 7);
            const int qi = row / HQ, h = row - HQ*qi;
            const int query = QSA3_G * g + qi;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (query < s.n_q) {
                v = *reinterpret_cast<const float4 *>(reinterpret_cast<const char *>(q) + (size_t) query * s.q1 + (size_t) (kvh * s.gqa + h) * s.q2 + (size_t) (32*w + dq) * 4);
            }
            const uint16_t h0 = __builtin_bit_cast(uint16_t, (_Float16) v.x * hs), h1 = __builtin_bit_cast(uint16_t, (_Float16) v.y * hs);
            const uint16_t h2 = __builtin_bit_cast(uint16_t, (_Float16) v.z * hs), h3 = __builtin_bit_cast(uint16_t, (_Float16) v.w * hs);
            *reinterpret_cast<uint2 *>(stage + row * 32 + dq) = make_uint2((uint32_t) h0 | ((uint32_t) h1 << 16), (uint32_t) h2 | ((uint32_t) h3 << 16));
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < NTILES; ++i)
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                qf[i][t] = qsa3_frag_row(stage + (16*i + r) * 32 + 16*t, hi);
            }
        __syncthreads();
    }
    v8f O[NTILES][2];
#pragma unroll
    for (int i = 0; i < NTILES; ++i)
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int e = 0; e < 8; ++e) { O[i][t][e] = 0.f; }
    float m = -INFINITY, l = 0.f;                       // owner state (waves 0..NTILES-1): row 16w + r
    const int own_row = 16*w + r, own_qi = own_row / HQ;

    // the mask row of THIS query.  The mask is [n_kv, n_tps, 1, n_stream] and a query's row starts
    // `m1` bytes in, so the cell value is mrow[4*block + cc].  Reading it at the row base instead of
    // at the query's own row applies query 0's visibility to every query of the chunk, i.e. a prefill
    // chunk only ever sees the first token's causal prefix (found while validating issue #445: the
    // mask arm of this kernel read 0.33 mean KLD against the derived arm, which is the correct one,
    // on Flash-Next at 512 tokens; the derived form is the default, so no text gate could see it).
    const int q_row = QSA3_G*g + own_qi;
    const uint16_t * mask_row = (w < NTILES && mask != nullptr && q_row < s.n_q)
            ? (const uint16_t *) ((const char *) mask + (size_t) q_row * s.m1) : nullptr;

    auto load_desc = [&](const int c, uint4 & bb, uint32_t & m01, uint32_t & m23) {
        bb = *reinterpret_cast<const uint4 *>(gblk + 4*c);
        const uint2 mm = *reinterpret_cast<const uint2 *>(gmsk + 4*c);
        m01 = mm.x; m23 = mm.y;
    };
    auto blk_of = [&](const uint4 bb, const int j) -> int {
        const uint32_t v = j == 0 ? bb.x : j == 1 ? bb.y : j == 2 ? bb.z : bb.w;
        return v == 0xFFFFFFFFu ? 0 : (int) v;
    };
    auto load_k = [&](const uint4 bb, qsa3_frag_t * kf) {
        const int kb = blk_of(bb, r >> 2);
        const uint16_t * krow = pkg + (size_t) kb * 1024 + (r & 3) * 16 + w * 128;
#pragma unroll
        for (int t = 0; t < 2; ++t) { kf[t] = qsa3_frag_row(krow + t*64, hi); }
    };

    uint4 bb = make_uint4(0, 0, 0, 0);
    uint32_t m01 = 0, m23 = 0;
    qsa3_frag_t kf[2];
    if (nchunks > 0) { load_desc(0, bb, m01, m23); load_k(bb, kf); }

    for (int c = 0; c < nchunks; ++c) {
        v8f sc[NTILES];
#pragma unroll
        for (int i = 0; i < NTILES; ++i) {
#pragma unroll
            for (int e = 0; e < 8; ++e) { sc[i][e] = 0.f; }
#pragma unroll
            for (int t = 0; t < 2; ++t) { sc[i] = qsa3_wmma_f16(kf[t], qf[i][t], sc[i]); }
        }
        qsa3_frag_t vf[2];
        {
            const int kb0 = blk_of(bb, 0), kb1 = blk_of(bb, 1), kb2 = blk_of(bb, 2), kb3 = blk_of(bb, 3);
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int d = 32*w + 16*t + r;
#if defined(RDNA4)
                // the lane's two runs are keys 4*hi..4*hi+3 (block kb_hi) and 4*hi+8..4*hi+11 (kb_{hi+2})
                const uint2 v0 = *reinterpret_cast<const uint2 *>(pvg + (size_t) (hi ? kb1 : kb0) * 1024 + d * 4);
                const uint2 v1 = *reinterpret_cast<const uint2 *>(pvg + (size_t) (hi ? kb3 : kb2) * 1024 + d * 4);
                vf[t] = __builtin_bit_cast(qsa3_frag_t, (uint2[2]){v0, v1});
#else
                const uint2 v0 = *reinterpret_cast<const uint2 *>(pvg + (size_t) kb0 * 1024 + d * 4);
                const uint2 v1 = *reinterpret_cast<const uint2 *>(pvg + (size_t) kb1 * 1024 + d * 4);
                const uint2 v2 = *reinterpret_cast<const uint2 *>(pvg + (size_t) kb2 * 1024 + d * 4);
                const uint2 v3 = *reinterpret_cast<const uint2 *>(pvg + (size_t) kb3 * 1024 + d * 4);
                vf[t] = __builtin_bit_cast(qsa3_frag_t, (uint2[4]){v0, v1, v2, v3});
#endif
            }
        }
        // --- prefetch next chunk's descriptor and K fragments ---
        uint4 nbb = make_uint4(0, 0, 0, 0);
        uint32_t nm01 = 0, nm23 = 0;
        qsa3_frag_t kfn[2];
        if (c + 1 < nchunks) { load_desc(c + 1, nbb, nm01, nm23); load_k(nbb, kfn); }
        else { kfn[0] = kf[0]; kfn[1] = kf[1]; }
#pragma unroll
        for (int i = 0; i < NTILES; ++i) {
            if (i != w) {
                part[i][w][lane*2+0] = make_float4(sc[i][0], sc[i][1], sc[i][2], sc[i][3]);
                part[i][w][lane*2+1] = make_float4(sc[i][4], sc[i][5], sc[i][6], sc[i][7]);
            }
        }
        __syncthreads();
        if (w < NTILES) {
            float scf[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) { scf[e] = 0.f; }
#pragma unroll
            for (int w2 = 0; w2 < 8; ++w2) {
                if (w2 == w) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) { scf[e] += sc[w][e]; }
                } else {
                    const float4 a = part[w][w2][lane*2+0], b = part[w][w2][lane*2+1];
                    scf[0] += a.x; scf[1] += a.y; scf[2] += a.z; scf[3] += a.w; scf[4] += b.x; scf[5] += b.y; scf[6] += b.z; scf[7] += b.w;
                }
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int mrow = QSA3_ACC_M(e, hi);
                const int j = mrow >> 2, cc = mrow & 3;
                const uint32_t mk = ((j < 2 ? m01 : m23) >> (16 * (j & 1))) & 0xFFFFu;
                const bool kv = (mk >> (own_qi * 4 + cc)) & 1u;
                if (!kv) {
                    scf[e] = -INFINITY;
                } else if (mask_row != nullptr) {
                    scf[e] += qsa3_h2f(mask_row[4 * blk_of(bb, j) + cc]);
                }
            }
            float mloc = scf[0];
#pragma unroll
            for (int e = 1; e < 8; ++e) { mloc = fmaxf(mloc, scf[e]); }
            mloc = fmaxf(mloc, __shfl_xor(mloc, 16));
            const float mnew  = fmaxf(m, mloc);
            const float alpha = mnew == -INFINITY ? 1.f : exp2f((m - mnew) * QSA3_L2E);
            float p[8], ls = 0.f;
#pragma unroll
            for (int e = 0; e < 8; ++e) { p[e] = mnew == -INFINITY ? 0.f : exp2f((scf[e] - mnew) * QSA3_L2E); ls += p[e]; }
            ls += __shfl_xor(ls, 16);
            l = l * alpha + ls;
            m = mnew;
            uint16_t ph[16];
#if defined(RDNA4)
            // the lane's p[e] is the probability of key 8*hi + e; ph must hold keys 0..15 in order
            float po[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) { po[e] = __shfl_xor(p[e], 16); }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                ph[e]   = qsa3_f2h(hi ? po[e] : p[e]);
                ph[8+e] = qsa3_f2h(hi ? p[e] : po[e]);
            }
#else
            uint32_t pp[4], po[4];
#pragma unroll
            for (int e2 = 0; e2 < 4; ++e2) {
                pp[e2] = (uint32_t) qsa3_f2h(p[2*e2]) | ((uint32_t) qsa3_f2h(p[2*e2+1]) << 16);
                po[e2] = (uint32_t) __shfl_xor((int) pp[e2], 16);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint16_t mine  = (e & 1) ? (uint16_t) (pp[e>>1] >> 16) : (uint16_t) (pp[e>>1] & 0xffffu);
                const uint16_t other = (e & 1) ? (uint16_t) (po[e>>1] >> 16) : (uint16_t) (po[e>>1] & 0xffffu);
                ph[2*e]   = hi ? other : mine;
                ph[2*e+1] = hi ? mine  : other;
            }
#endif
            if (hi == 0) {
                ptile[w][r*2+0] = make_uint4((uint32_t) ph[0] | ((uint32_t) ph[1] << 16), (uint32_t) ph[2] | ((uint32_t) ph[3] << 16),
                                             (uint32_t) ph[4] | ((uint32_t) ph[5] << 16), (uint32_t) ph[6] | ((uint32_t) ph[7] << 16));
                ptile[w][r*2+1] = make_uint4((uint32_t) ph[8] | ((uint32_t) ph[9] << 16), (uint32_t) ph[10] | ((uint32_t) ph[11] << 16),
                                             (uint32_t) ph[12] | ((uint32_t) ph[13] << 16), (uint32_t) ph[14] | ((uint32_t) ph[15] << 16));
                alpha_s[own_row] = alpha;
            }
        }
        __syncthreads();
        float al[NTILES];
        bool any_scale = false;
#pragma unroll
        for (int i = 0; i < NTILES; ++i) {
            al[i] = alpha_s[16*i + r];
            any_scale |= (al[i] != 1.f);
        }
        if (__ballot(any_scale)) {
#pragma unroll
            for (int i = 0; i < NTILES; ++i)
#pragma unroll
                for (int t = 0; t < 2; ++t)
#pragma unroll
                    for (int e = 0; e < 8; ++e) { O[i][t][e] *= al[i]; }
        }
#pragma unroll
        for (int i = 0; i < NTILES; ++i) {
#if defined(RDNA4)
            const uint2 * prow = reinterpret_cast<const uint2 *>(&ptile[i][r*2]);
            const qsa3_frag_t pf = __builtin_bit_cast(qsa3_frag_t, (uint2[2]){prow[hi], prow[hi+2]});
#else
            const qsa3_frag_t pf = __builtin_bit_cast(qsa3_frag_t, (uint4[2]){ptile[i][r*2+0], ptile[i][r*2+1]});
#endif
#pragma unroll
            for (int t = 0; t < 2; ++t) { O[i][t] = qsa3_wmma_f16(vf[t], pf, O[i][t]); }
        }
        kf[0] = kfn[0]; kf[1] = kfn[1];
        bb = nbb; m01 = nm01; m23 = nm23;
    }

    if (w < NTILES && hi == 0) { l_s[own_row] = l; }
    __syncthreads();
    // GATE-FUSE (Option A, milestone 2): two arms, picked by s.fuse -- the launcher sets it from the
    // gate operand's presence and RADIANCE_QSA3_GATE (=0 forces the F32 arm for the A/B).  Both arms
    // write `out`; the fuse arm additionally writes the int8 codes (q8) and their f32 scales
    // (q8_scale), mirroring attn_paged_gate_had_quant's epilogue (r3d_attn_decode_h256.hip:844-958).
    if (s.fuse) {
        // Phase 1: stage this tile's 16 rows at their full 256-dim width into gfull as the gated bf16
        // product sigmoid(gate) * (O/li).  Each wave stores its own 32-dim slice (fdim = 32*w + d), so
        // gfull[row][0..255] is the whole row once all eight waves have stored; xb = bf16(O/li) is the
        // product's x operand exactly as ghq's merge hands over a bf16 row.
        // Phase 2: one wave owns two whole rows (16 rows / 8 waves) and runs the ghq epilogue on each
        // -- width-128 Hadamard, group absmax over the 16-lane group, scale = absmax/127 (1 at zero),
        // int8 codes -- writing q8 / q8_scale and the UNROTATED product to `out`.
        constexpr int DPL = 8;                       // dims a lane owns in phase 2 (32 lanes * 8 = 256)
        constexpr int LPG = 128 / DPL;               // 16 lanes per 128-column scale group (kHaloGqGroup)
#pragma unroll
        for (int i = 0; i < NTILES; ++i) {
            const float li_r = l_s[16*i + r];        // the row's softmax denominator (r = lane & 15)
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int d    = 16*t + QSA3_ACC_M(e, hi);        // dim within this wave's 32-dim slice
                    const int fdim = 32*w + d;                        // dim within the full 256-wide row
                    const uint16_t xb = qsa3_f32_to_bf16(li_r > 0.f ? O[i][t][e] / li_r : 0.f);
                    const int row = 16*i + r, qi = row / HQ, h = row - HQ*qi;
                    const int query = QSA3_G * g + qi;
                    uint16_t prod = xb;
                    if (query < s.n_q) {
                        const int head = kvh * s.gqa + h;
                        prod = qsa3_gq_gate(gate[(size_t) query * s.gq2 + (size_t) head * s.gq1 + fdim], xb);
                    }
                    gfull[r][fdim] = prod;
                }
            __syncthreads();
            // phase 2: wave w owns rows w and w+8 of the tile (query/head are wave-uniform, so the
            // shfl butterflies below stay warp-consistent and the skip is taken by all lanes together).
            for (int rr2 = w; rr2 < 16; rr2 += 8) {
                const int row = 16*i + rr2, qi = row / HQ, h = row - HQ*qi;
                const int query = QSA3_G * g + qi;
                if (query >= s.n_q) continue;
                const int head = kvh * s.gqa + h;
                float v[DPL];
                uint16_t xb[DPL];
#pragma unroll
                for (int j = 0; j < DPL; ++j) { xb[j] = gfull[rr2][lane * DPL + j]; v[j] = qsa3_bf16_to_f32(xb[j]); }
                qsa3_fwht_part<DPL, LPG>(v, lane);                   // the width-128 Hadamard, per 16-lane group
                float m = 0.f;
#pragma unroll
                for (int j = 0; j < DPL; ++j) m = fmaxf(m, fabsf(v[j]));
                m = fmaxf(m, __shfl_xor(m, 8));                     // absmax over the 16-lane group (LPG=16)
                m = fmaxf(m, __shfl_xor(m, 4));
                m = fmaxf(m, __shfl_xor(m, 2));
                m = fmaxf(m, __shfl_xor(m, 1));
                const float sc  = m > 0.f ? m * (1.0f / 127.0f) : 1.0f;
                const float inv = 1.0f / sc;
                if ((lane % LPG) == 0)
                    q8_scale[(size_t) query * s.sc2 + (size_t) head * s.sc1 + (lane * DPL) / 128] = sc;
                uint32_t pk[DPL / 4];
#pragma unroll
                for (int q4 = 0; q4 < DPL / 4; ++q4)
                    pk[q4] = qsa3_q8_pack4(v[4*q4+0], v[4*q4+1], v[4*q4+2], v[4*q4+3], inv);
                uint8_t * qp = reinterpret_cast<uint8_t *>(reinterpret_cast<char *>(q8) + (size_t) query * s.q82 + (size_t) head * s.q81) + lane * DPL;
                *reinterpret_cast<uint2 *>(qp) = make_uint2(pk[0], pk[1]);
                float * op = reinterpret_cast<float *>(reinterpret_cast<char *>(out) + (size_t) query * s.o2 + (size_t) head * s.o1) + lane * DPL;
#pragma unroll
                for (int j = 0; j < DPL; ++j) op[j] = qsa3_bf16_to_f32(xb[j]);   // the unrotated product
            }
            __syncthreads();
        }
    } else {
        // the milestone-1 arm, unchanged: stage O/li as F32 per tile in LDS, then a coalesced
        // 16-byte store to `out` (F32, no gate).  `part` is this arm's staging; gfull is unused.
        float * ostage = reinterpret_cast<float *>(&part[0][0][0]) + w * (16 * 32);
#pragma unroll
        for (int i = 0; i < NTILES; ++i) {
            const float li = l_s[16*i + r];
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int e = 0; e < 8; ++e) { ostage[r * 32 + 16*t + QSA3_ACC_M(e, hi)] = li > 0.f ? O[i][t][e] / li : 0.f; }
            __syncthreads();
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int rr = 4*c + (lane >> 3), dq = 4 * (lane & 7);
                const int row = 16*i + rr, qi = row / HQ, h = row - HQ*qi;
                const int query = QSA3_G * g + qi;
                if (query < s.n_q) {
                    float * dst = reinterpret_cast<float *>(reinterpret_cast<char *>(out) + (size_t) query * s.o2 + (size_t) (kvh * s.gqa + h) * s.o1) + 32*w + dq;
                    *reinterpret_cast<float4 *>(dst) = *reinterpret_cast<const float4 *>(ostage + rr * 32 + dq);
                }
            }
            __syncthreads();
        }
    }
}

// ------------------------------------------------------------------------------------------------------------
// host side
//
// Operand order (the ggml src indices, ported exactly):
//   0 q (f32 [n_head, n_q, 256])   1 k   2 v   3 ids (i32 [n_q, ns])   4 mask (f16 [n_q, nk] or
//   absent)   5 cell_vis   6 q_vis   7 pk   8 pv (the natural [256, nh_kv, nk] cache views)
//   9 page-pool position list (null => this kernel; non-null => the VEC kernel, refuse)
//   10 q_vis_col (per-query sequence column; null = one sequence)   11 out (f32 [n_q, n_head, 256])
enum {
    OPD_Q = 0, OPD_K = 1, OPD_V = 2, OPD_IDS = 3, OPD_MASK = 4, OPD_CELL_VIS = 5, OPD_Q_VIS = 6,
    OPD_PK = 7, OPD_PV = 8, OPD_POOL = 9, OPD_Q_VIS_COL = 10, OPD_OUT = 11,
    OPD_GATE = 12, OPD_Q8 = 13, OPD_Q8_SCALE = 14,
};

// The support predicate, ported from fattn-qsa3.cu :766-854. libr3d compiles for gfx11 only, so
// the ggml device check (RDNA3_0/RDNA3_5/RDNA4) is implicit; RADIANCE_QSA3=0 replaces
// GGML_CUDA_QSA3=0 for A/B and bisect (a non-zero value is a no-op kept for older scripts).
static int qsa3_supported(const RadArgs* a) {
    const RadTensor * q = r3d_opt(a, OPD_Q), * k = r3d_opt(a, OPD_K), * v = r3d_opt(a, OPD_V);
    const RadTensor * ids = r3d_opt(a, OPD_IDS), * mask = r3d_opt(a, OPD_MASK);
    const RadTensor * pk = r3d_opt(a, OPD_PK), * pv = r3d_opt(a, OPD_PV);
    const RadTensor * pool = r3d_opt(a, OPD_POOL), * out = r3d_opt(a, OPD_OUT);

    if (pool != nullptr) {
        return RAD_E_UNSUPPORTED;   // a page pool's K/V position list is the VEC kernel's
    }
    if (q == nullptr || k == nullptr || v == nullptr || ids == nullptr || pk == nullptr ||
        pv == nullptr || out == nullptr) {
        return RAD_E_INVAL;         // the graph did not build the packs (or a required operand)
    }
    static const int qsa3_env = []() {
        const char * e = getenv("RADIANCE_QSA3");
        return e ? atoi(e) : -1;
    }();
    if (qsa3_env == 0) {
        return RAD_E_UNSUPPORTED;
    }
    const int64_t n_q = r3d_dim(q, 1);
    if (n_q < 128) {
        return RAD_E_SHAPE;         // prefill-only: the W=1..8 band keeps the VEC kernel
    }
    if (!r3d_is_f32(q) || !r3d_is_f32(out) || !r3d_is_i32(ids) || !r3d_contig(out)) {
        return RAD_E_DTYPE;
    }
    const int64_t nh_kv = r3d_dim(k, 0);
    const int64_t gqa = nh_kv > 0 ? r3d_dim(q, 0) / nh_kv : 0;
    // The natural view's row width, in elements: D=256 for f16/bf16. q8_0 is described as a
    // RAD_I8 physical-bytes row (the i4r cache-row convention: "their elements are those
    // bytes"), so its row is 8 block_q8_0 = 8 * (2 + 32) = 272 bytes, and the row-major
    // [n_head_kv, n_kv, 272] view is ggml's F-order [256, n_head_kv, n_kv] the same byte string.
    auto view_w = [](const RadTensor * x) -> int64_t { return r3d_is_i8(x) ? 272 : 256; };
    if (r3d_dim(q, 2) != 256 || r3d_dim(k, 2) != view_w(k) || r3d_dim(v, 2) != view_w(v) ||
        (gqa != 8 && gqa != 12) || r3d_dim(q, 0) != gqa * nh_kv || r3d_dim(v, 0) != nh_kv) {
        return RAD_E_SHAPE;         // the WMMA tiles and the row map support D=256 with gqa=8 or gqa=12
    }
    // The gate-fuse planes (milestone 2), validated only when supplied (gate/q8/q8_scale optional).
    // gate [n_q, nh, 256] bf16, q8 [n_q, nh, 256] i8, q8_scale [n_q, nh, 2] f32, nh = gqa * nh_kv.
    {
        const RadTensor * gate = r3d_opt(a, OPD_GATE), * q8 = r3d_opt(a, OPD_Q8), * q8s = r3d_opt(a, OPD_Q8_SCALE);
        const int64_t nh = gqa * nh_kv;
        if (gate != nullptr && (!r3d_is_bf16(gate) || r3d_dim(gate, 0) != n_q || r3d_dim(gate, 1) != nh || r3d_dim(gate, 2) != 256))
            return RAD_E_DTYPE;
        if (q8 != nullptr && (!r3d_is_i8(q8) || r3d_dim(q8, 0) != n_q || r3d_dim(q8, 1) != nh || r3d_dim(q8, 2) != 256))
            return RAD_E_DTYPE;
        if (q8s != nullptr && (!r3d_is_f32(q8s) || r3d_dim(q8s, 0) != n_q || r3d_dim(q8s, 1) != nh || r3d_dim(q8s, 2) != 2))
            return RAD_E_DTYPE;
    }
    const int64_t nk = r3d_dim(k, 1);
    if (nk < 4 || nk % 4 || r3d_dim(v, 1) != nk) {
        return RAD_E_SHAPE;
    }
    const int64_t ns = r3d_dim(ids, 1);
    if (ns < 1 || ns > 2560 || r3d_dim(ids, 0) < n_q || !r3d_aligned(r3d_p(ids), 4)) {
        return RAD_E_SHAPE;
    }
    // src[7]/src[8] are the NATURAL contiguous views [D=256, n_head_kv, n_kv] the entry packs into
    // F16 block layouts itself (F16, BF16, Q8_0; plus Q4_0/Q5_1 for V when K is Q8_0, the mixed
    // pair, to avoid graph F16 casts).
    auto pack_view_ok = [&](const RadTensor * p, const bool is_v) -> bool {
        if (!r3d_contig(p) || r3d_dim(p, 0) != nh_kv || r3d_dim(p, 1) != nk || r3d_dim(p, 2) != view_w(p)) {
            return false;
        }
        if (r3d_is_f16(p) || r3d_is_bf16(p)) {
            return r3d_aligned(r3d_p(p), 16) != 0;   // r3d_aligned returns 0/1, not a pointer
        }
        if (r3d_is_i8(p)) {         // the q8_0 code plane (one f16 scale per 32 codes)
            return r3d_aligned(r3d_p(p), 2) != 0;
        }
        (void) is_v;
        return false;               // the q4_0/q5_1 mixed pair needs an engine dtype constant (milestone 2)
    };
    if (!pack_view_ok(pk, false) || !pack_view_ok(pv, true)) {
        return RAD_E_DTYPE;
    }
    if (mask != nullptr) {
        if (!r3d_is_f16(mask) || r3d_dim(mask, 1) < nk || r3d_dim(mask, 0) < n_q) {
            return RAD_E_DTYPE;
        }
    } else if (r3d_opt(a, OPD_CELL_VIS) == nullptr || r3d_opt(a, OPD_Q_VIS) == nullptr) {
        return RAD_E_INVAL;         // no mask and no derived visibility: the op is malformed
    }
    return RAD_OK;
}

// The workspace: pk16/pv16 (the packed F16 caches), ublk/umask/ucount (the per-group block union)
// and srow/sflag (the rows kernel's sorted-row fallback). Sized from the PARAMS, never the operand
// shapes: Registry::scratch_size builds a RadArgs with no tensors at declare time
// (r3d_gemm_wa16_nt_m64.hip:513-527 is the same pattern). Every sub-buffer starts 16-byte aligned.
static int64_t qsa3_scratch_need(const RadArgs* a) {
    const int64_t n_q   = rad_param_getdim(a->p, a->n_p, "n_q", 0);
    const int64_t ns    = rad_param_getdim(a->p, a->n_p, "ns", 0);
    const int64_t nk    = rad_param_getdim(a->p, a->n_p, "nk", 0);
    const int64_t nh_kv = rad_param_getdim(a->p, a->n_p, "nh_kv", 0);
    if (n_q < 1 || ns < 1 || nk < 4 || nk % 4 || nh_kv < 1) return 0;
    const int64_t ngroups = (n_q + QSA3_G - 1) / QSA3_G;
    const int64_t cap     = (QSA3_G * ns + 3) & ~3LL;
    const int64_t pk16 = 256 * nk * nh_kv * (int64_t) sizeof(uint16_t);
    const int64_t ublk = ngroups * cap * (int64_t) sizeof(uint32_t);
    const int64_t umask = ngroups * cap * (int64_t) sizeof(uint16_t);
    const int64_t ucount = ngroups * (int64_t) sizeof(int32_t);
    const int64_t srow = n_q * ns * (int64_t) sizeof(int32_t);
    const int64_t sflag = n_q * (int64_t) sizeof(int32_t);
    const auto align = [](int64_t x) { return (x + 15) & ~15LL; };
    return align(pk16) + align(pk16) /*pv16*/ + align(ublk) + align(umask) + align(ucount) +
           align(srow) + align(sflag);
}

extern "C" int64_t r3d_attn_qsa3_scratch(const RadArgs* a) {
    if (a == nullptr) return 0;
    return qsa3_scratch_need(a);
}

extern "C" int r3d_rad_attn_qsa3(const RadArgs* a, RadStream s) {
    int rc = qsa3_supported(a);
    if (rc != RAD_OK) return R3D_NO(rc);

    const RadTensor * q = r3d_opt(a, OPD_Q), * k = r3d_opt(a, OPD_K), * ids = r3d_opt(a, OPD_IDS);
    const RadTensor * mask = r3d_opt(a, OPD_MASK), * cell_vis = r3d_opt(a, OPD_CELL_VIS);
    const RadTensor * q_vis = r3d_opt(a, OPD_Q_VIS), * q_vis_col = r3d_opt(a, OPD_Q_VIS_COL);
    const RadTensor * pk = r3d_opt(a, OPD_PK), * pv = r3d_opt(a, OPD_PV), * out = r3d_opt(a, OPD_OUT);
    // The gate-fuse planes (milestone 2), all optional.  RADIANCE_QSA3_GATE=0 forces the F32 arm
    // (the A/B baseline); otherwise the row fuses iff all three are supplied.
    const RadTensor * gate = r3d_opt(a, OPD_GATE), * q8 = r3d_opt(a, OPD_Q8), * q8_scale = r3d_opt(a, OPD_Q8_SCALE);
    const char * gate_env = getenv("RADIANCE_QSA3_GATE");
    const bool gate_off = gate_env != nullptr && gate_env[0] == '0';
    const bool fuse = !gate_off && gate != nullptr && q8 != nullptr && q8_scale != nullptr;

    const int n_q    = (int) r3d_dim(q, 1);
    const int ns     = (int) r3d_dim(ids, 1);
    const int nk     = (int) r3d_dim(k, 1);
    const int nh_kv  = (int) r3d_dim(k, 0);
    const int ngroups = (n_q + QSA3_G - 1) / QSA3_G;
    const int cap     = (QSA3_G * ns + 3) & ~3;
    const int hq      = (int) (r3d_dim(q, 0) / r3d_dim(k, 0));   // gqa 8 or 12 (the predicate checked)
    float scale = (float) r3d_getf(a, "scale", 0.0625);          // 1/sqrt(256) when the graph names none

    // ---- carve the scratch (the same layout qsa3_scratch_need computed) ----
    const int64_t need = qsa3_scratch_need(a);
    if (a->scratch == nullptr || a->scratch_bytes < need) return R3D_NO(RAD_E_SCRATCH);
    // r3d_aligned() returns 0/1 (r3d_args.h:191), not a pointer: align the base by hand.
    uintptr_t base = reinterpret_cast<uintptr_t>(a->scratch);
    base = (base + 15) & ~static_cast<uintptr_t>(15);
    char * cur = reinterpret_cast<char *>(base);
    auto take = [&](int64_t bytes) -> void* {
        void * p = cur;
        cur += (bytes + 15) & ~15LL;
        return p;
    };
    uint16_t * pk16 = static_cast<uint16_t *>(take(256 * (int64_t) nk * nh_kv * 2));
    uint16_t * pv16 = static_cast<uint16_t *>(take(256 * (int64_t) nk * nh_kv * 2));
    uint32_t * ublk = static_cast<uint32_t *>(take((int64_t) ngroups * cap * 4));
    uint16_t * umask = static_cast<uint16_t *>(take((int64_t) ngroups * cap * 2));
    int32_t * ucount = static_cast<int32_t *>(take((int64_t) ngroups * 4));
    int32_t * srow = static_cast<int32_t *>(take((int64_t) n_q * ns * 4));
    int32_t * sflag = static_cast<int32_t *>(take((int64_t) n_q * 4));
    (void) need;

    hipStream_t stream = static_cast<hipStream_t>(s);
    hipError_t e;

    // ---- fused pack: one pass per tensor from the natural [D, n_head_kv, n_kv] view into the
    // F16 block layouts the WMMA attention kernel reads (fattn-qsa3.cu :919-950) ----
    {
        const int q4 = nk >> 2;
        const int tk = nh_kv * q4 * 64;
        const int tv = 256 * q4 * nh_kv;
        if (tk > 0) {
            if (r3d_is_i8(pk)) {
                hipLaunchKernelGGL(qsa3_pack_keys_q8_0_kernel, dim3((tk + 255) / 256), dim3(256), 0, stream,
                        static_cast<const qsa3_block_q8_0 *>(r3d_p(pk)), pk16, nh_kv, nk);
            } else if (r3d_is_bf16(pk)) {
                hipLaunchKernelGGL(qsa3_pack_keys_bf16_kernel, dim3((tk + 255) / 256), dim3(256), 0, stream,
                        static_cast<const uint16_t *>(r3d_p(pk)), pk16, nh_kv, nk);
            } else {
                hipLaunchKernelGGL(qsa3_pack_keys_kernel, dim3((tk + 255) / 256), dim3(256), 0, stream,
                        static_cast<const uint16_t *>(r3d_p(pk)), pk16, nh_kv, nk);
            }
            e = hipGetLastError();
            if (e != hipSuccess) return R3D_NO(RAD_E_DEVICE);
        }
        if (tv > 0) {
            if (r3d_is_i8(pv)) {
                hipLaunchKernelGGL(qsa3_pack_values_q8_0_kernel, dim3((tv + 255) / 256), dim3(256), 0, stream,
                        static_cast<const qsa3_block_q8_0 *>(r3d_p(pv)), pv16, nh_kv, nk);
            } else if (r3d_is_bf16(pv)) {
                hipLaunchKernelGGL(qsa3_pack_values_bf16_kernel, dim3((tv + 255) / 256), dim3(256), 0, stream,
                        static_cast<const uint16_t *>(r3d_p(pv)), pv16, nh_kv, nk);
            } else {
                hipLaunchKernelGGL(qsa3_pack_values_kernel, dim3((tv + 255) / 256), dim3(256), 0, stream,
                        static_cast<const uint16_t *>(r3d_p(pv)), pv16, nh_kv, nk);
            }
            e = hipGetLastError();
            if (e != hipSuccess) return R3D_NO(RAD_E_DEVICE);
        }
    }

    // ---- rows + merge: the per-group block union (fattn-qsa3.cu :957-977) ----
    {
        // rows-kernel dynamic smem: [ns] keys + the nk-bit presence bitmap + 256 scan offsets.
        // When that does not fit the 48 KiB budget (a very long cache) the kernel falls back to the
        // rank sort and only the key array is allocated.
        const int    bitmap_words = (nk + 31) / 32;
        const size_t rows_smem_bm = (size_t) ns * sizeof(int32_t) + (size_t) bitmap_words * sizeof(uint32_t) + 256 * sizeof(int32_t);
        const bool   rows_bitmap  = rows_smem_bm <= 48 * 1024;
        const size_t rows_smem    = rows_bitmap ? rows_smem_bm : (size_t) ns * sizeof(int32_t);
        const size_t i1 = (size_t) r3d_stride(ids, 0) * 4;   // the ids row pitch, in bytes
        const int * ids_p = static_cast<const int *>(r3d_p(ids));
        hipLaunchKernelGGL(qsa3_rows_kernel, dim3(n_q), dim3(256), rows_smem, stream,
                ids_p, i1, ns, nk, rows_bitmap ? bitmap_words : 0, srow, sflag);
        e = hipGetLastError();
        if (e != hipSuccess) return R3D_NO(RAD_E_DEVICE);

        hipLaunchKernelGGL(qsa3_merge_kernel, dim3(ngroups), dim3(QSA3_MERGE_LANES),
                (size_t) QSA3_G * ns * sizeof(int32_t), stream,
                ids_p, i1, n_q, ns, nk, srow, sflag,
                (mask == nullptr && cell_vis != nullptr) ? static_cast<const int *>(r3d_p(cell_vis)) : nullptr,
                (mask == nullptr && q_vis    != nullptr) ? static_cast<const int *>(r3d_p(q_vis))    : nullptr,
                (mask == nullptr && cell_vis != nullptr && q_vis_col != nullptr) ? static_cast<const int *>(r3d_p(q_vis_col)) : nullptr,
                ublk, umask, ucount, cap);
        e = hipGetLastError();
        if (e != hipSuccess) return R3D_NO(RAD_E_DEVICE);
    }

    // ---- attention (fattn-qsa3.cu :979-1003). The layout's strides are BYTE pitches, exactly as
    // ggml's nb[]: q1/q2 are the query/head pitches of q [n_head, n_q, 256], o1/o2 the head/query
    // pitches of out [n_q, n_head, 256] (the two operands transpose each other's roles), m1 the
    // mask row pitch of mask [n_q, nk]. ----
    qsa3_layout layout;
    layout.q1 = (size_t) r3d_stride(q, 1) * 4;
    layout.q2 = (size_t) r3d_stride(q, 0) * 4;
    layout.o1 = (size_t) r3d_stride(out, 1) * 4;
    layout.o2 = (size_t) r3d_stride(out, 0) * 4;
    layout.m1 = mask != nullptr ? (size_t) r3d_stride(mask, 0) * 2 : 0;
    // The gate-fuse planes use ELEMENT pitches (the kernel indexes them as gate[..*gq2 + head*gq1 +
    // dim], q8[..*q82 + head*q81 + dim], q8_scale[..*sc2 + head*sc1 + group]); i8/q8 pitches are
    // bytes already.  Zero when the operand is absent (fuse off), so the unused pointers stay null.
    layout.gq1 = gate      != nullptr ? (size_t) r3d_stride(gate, 1)      : 0;
    layout.gq2 = gate      != nullptr ? (size_t) r3d_stride(gate, 0)      : 0;
    layout.q81 = q8        != nullptr ? (size_t) r3d_stride(q8, 1)        : 0;
    layout.q82 = q8        != nullptr ? (size_t) r3d_stride(q8, 0)        : 0;
    layout.sc1 = q8_scale  != nullptr ? (size_t) r3d_stride(q8_scale, 1)  : 0;
    layout.sc2 = q8_scale  != nullptr ? (size_t) r3d_stride(q8_scale, 0)  : 0;
    layout.nk = nk; layout.n_q = n_q; layout.gqa = hq; layout.cap = cap; layout.scale = scale;
    layout.fuse = fuse ? 1 : 0;

    const uint16_t * mask_p = mask != nullptr ? static_cast<const uint16_t *>(r3d_p(mask)) : nullptr;
    const float * q_p = static_cast<const float *>(r3d_p(q));
    float * out_p = static_cast<float *>(r3d_wp(out));
    const uint16_t * gate_p = fuse ? static_cast<const uint16_t *>(r3d_p(gate)) : nullptr;
    uint8_t * q8_p = fuse ? static_cast<uint8_t *>(r3d_wp(q8)) : nullptr;
    float * q8sc_p = fuse ? static_cast<float *>(r3d_wp(q8_scale)) : nullptr;
    if (hq == 8) {
        hipLaunchKernelGGL(qsa3_attn_kernel<8>, dim3(ngroups, nh_kv), dim3(256), 0, stream,
                q_p, pk16, pv16, mask_p, ublk, umask, ucount, out_p, gate_p, q8_p, q8sc_p, layout);
    } else {
        hipLaunchKernelGGL(qsa3_attn_kernel<12>, dim3(ngroups, nh_kv), dim3(256), 0, stream,
                q_p, pk16, pv16, mask_p, ublk, umask, ucount, out_p, gate_p, q8_p, q8sc_p, layout);
    }
    e = hipGetLastError();
    if (e != hipSuccess) return R3D_NO(RAD_E_DEVICE);
    return RAD_OK;
}
