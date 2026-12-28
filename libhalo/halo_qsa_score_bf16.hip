// The QSA indexer's block score: how much one query wants each compressed block of key history.
//
//   score[m][b] = ( sum over heads h of relu( q[m][h] . bk[bt[seq(m)][b]] ) ) / sqrt(n)
//
// The top budget/ratio scores per query select the blocks attention reads (docs/QSA.md;
// halo_qsa_block_key_bf16.hip builds `bk`).
//
// The relu is per (block, head), then summed over heads, as in the reference
// (`relu(scores).sum(dim=-1)`); summing first would let one head's negative cancel another's
// positive and still rank plausibly.
//
// `bt` holds page ids, not block indices: the attention KV group is paged at `ratio` tokens, so a
// compress block is a page, block keys are stored per page, and the sequence's attention block
// table is the list scored. The top-k is then directly the block table attention reads.
//
// An absent entry scores -inf, not zero: tables are padded, and a real score can be zero.
//
// Returns a RAD status rather than throwing, for the reason given in halo_gemm_fp8a8.hip.

#include "halo.h"
#include "halo_args.h"
#include "halo_emit.h"
#include "halo_common.h"
#include "halo_chain.h"
#include "halo_gdn_wmma.h"

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace {

constexpr int kWave    = 32;
constexpr int kThreads = 256;
constexpr int kWaves   = kThreads / kWave;
constexpr int kMaxH    = 8;               // indexer query heads; 4 on this model
constexpr int kMaxVPL  = 8;               // n / kWave, so n <= 256
// Scalar form: one wave per block, and a workgroup covers a tile of queries, so the key history
// (the only real traffic) is read once per tile instead of once per query row.
//
// kQT = 4 matches a decode row group (1 + n_spec rows at depth 3), so tiles usually align with
// sequences; a tile straddling two sequences is processed per part, reading the keys once per
// part. The tile lives in registers (see the scoring loop).
constexpr int kBPW     = 4;               // blocks a WAVE; a workgroup owns kWaves * kBPW = 32
constexpr int kQT      = 4;               // query rows a workgroup, and the grid's third axis

/* The scoring loop spells out halo_wave_sum's five butterfly steps so they can be hoisted out of
 * the head loop (see there); same lanes, order and bits. */

// `m` is a query row, not a sequence: a prefill chunk has many queries over one history, each
// selecting its own set (docs/QSA.md, "Per-query selection"). A query finds its sequence's block-table row by
// scanning `cu`.
//
// A lane owns n / 32 consecutive dims of the query heads and the block key, so a head's dot is one
// wave reduction and each block key is read once for all heads and all kQT queries.
//
// `nc` (complete blocks per sequence) bounds the block loop; nb is a declared width sized for
// max_ctx and would mostly score padding. nc is an upper bound for every query in the chunk;
// qsa_select applies the exact per-query bound from `pos`.
template <int VPL, int HEADS>
__global__ __launch_bounds__(kThreads) void qsa_score_kernel(
    const __hip_bfloat16* __restrict__ q, const __hip_bfloat16* __restrict__ bk,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ cu,
    const int32_t* __restrict__ nc, float* __restrict__ out,
    int n, int heads, int nb, int nseq, int q_ld, int bk_ld, int bt_ld, int out_ld) {

    __shared__ int sh_seq;
    const int lane = threadIdx.x & (kWave - 1), wave = threadIdx.x >> 5;
    const float inv = rsqrtf((float)n);
    /* Load width: the widest vector dividing both VPL and the row pitch (a KV cache row pitch
     * need not be a multiple of anything). */
    const int kvec = ((VPL & 3) == 0 && (bk_ld & 3) == 0) ? 4
                   : ((VPL & 1) == 0 && (bk_ld & 1) == 0) ? 2 : 1;
    const int m0 = (int)blockIdx.y * kQT;

    /* The tile walks its queries one sequence at a time (block table row, complete-block count
     * and block bound are per sequence). Usually one iteration. Start at cu[0] when a tile
     * straddles a non-zero cu[0] so valid rows after cu[0] are not skipped. */
    if (nseq <= 0) return;
    const int cu0 = cu[0];
    for (int m = m0 < cu0 ? cu0 : m0; m < m0 + kQT; ) {
        /* The sequence of query `m`. Exactly one i matches, so the store is deterministic. A query
         * past the batch matches nothing and ends the tile. */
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
        /* The block axis is sized from the declared width, so most workgroups on a short context
         * skip here, before the query load. A skip, not a return: a straddling tile may be past
         * the first sequence's blocks but inside the second's. The bound is uniform, so barriers
         * stay matched.
         *
         * The skip path still needs the barrier: the next part starts with thread 0 resetting
         * sh_seq, and a wave that has not read this part's value would leave early. */
        const int b0 = (int)blockIdx.x * (kWaves * kBPW);
        if (nbs <= 0 || b0 >= nbs) {
            m = mend;
            if (m < m0 + kQT) __syncthreads();
            continue;
        }
        const int b1 = (b0 + kWaves * kBPW) < nbs ? (b0 + kWaves * kBPW) : nbs;

        /* The query tile in registers (kQT * HEADS * VPL, 64 at this model's shape), loaded once
         * for all of this workgroup's blocks; in LDS every block would re-read it, and LDS issue
         * is this kernel's bottleneck. A query past the part reads its last row, unscored. */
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

        /* Issue all of this wave's loads before scoring: each block is two dependent reads (page
         * id, then key), so all page ids are read first, then all keys, instead of 2 * kBPW
         * serial latencies. A block past the end or without a page reads page 0's key (always
         * present) and is skipped below. */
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
            /* One vector load per lane instead of VPL two-byte loads, each of which would touch
             * the wave's whole 256-byte row (about 145 GB/s on a 621 GB/s part). Same bytes and
             * registers, so the sum is bit-identical. */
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
            } else if (kvec == 2) {
#pragma unroll
                for (int j = 0; j < VPL; j += 2) {
                    const uint32_t v = *(const uint32_t*)(kp + j);
                    kv[j + 0] = __uint_as_float((v & 0xFFFFu) << 16);
                    kv[j + 1] = __uint_as_float(v & 0xFFFF0000u);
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
                /* BRILLIANCE (QSA_QUAD, from Strata-rdna3's block_scores_rows_kernel): reduce-SCATTER
                 * instead of reduce-broadcast. The old form ran all five butterfly steps on every
                 * head -- 5 x HEADS shuffles -- and left every lane holding all HEADS sums, of which
                 * only lane 0's were used. Here lane bit 4 picks the head pair and bit 3 picks within
                 * it, so after xor 16 and xor 8 each lane holds exactly ONE head's partial and the
                 * remaining three steps (xor 4, 2, 1) run once instead of HEADS times: 5 shuffles
                 * cover all four heads' xor-16 and xor-8 (2 + 2), then 3 more, then 3 gathers from
                 * lane 8h to lane 0 -- 10 instead of 20.
                 *
                 * Bit-exactness: every sum adds the same two operands in the same order as the
                 * broadcast form, because the butterfly's pairing is unchanged -- only WHICH lane
                 * carries a given head's running sum moves. The final relu-and-add over heads runs
                 * in head order on lane 0, as before. */
                float dv[HEADS];
#pragma unroll
                for (int h = 0; h < HEADS; ++h) {
                    float d = 0.0f;
#pragma unroll
                    for (int j = 0; j < VPL; ++j) d = fmaf(qv[mi][h][j], kv[j], d);
                    dv[h] = d;
                }
                /* xor 16: lanes 0-15 keep heads 0,1; lanes 16-31 keep heads 2,3. Two shuffles
                 * carry both halves of each pair (head h travels with head h^2). */
                const bool hi16 = (lane & 16) != 0;
                float r2[2];
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    r2[i] = (hi16 ? dv[i + 2] : dv[i]) + swap16(hi16 ? dv[i] : dv[i + 2]);
                /* xor 8: lanes 0-7 and 16-23 keep the first head of their pair, the rest the
                 * second. */
                const bool hi8 = (lane & 8) != 0;
                float r = (hi8 ? r2[1] : r2[0]) + halo_xor_lane<8>(hi8 ? r2[0] : r2[1]);
                /* The remaining three steps: every lane now carries one head's sum. */
                r = halo_dpp_xor_add<0x164>(r);   /* xor 4 */
                r = halo_dpp_xor_add<0x162>(r);   /* xor 2 */
                r = halo_dpp_xor_add<0x161>(r);   /* xor 1 */
                /* Lane 8h holds head h's full sum. Gather the three others to lane 0 and add the
                 * relus in head order, as the broadcast form did. */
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
        /* The next part resets sh_seq, so all reads of it must be done. */
        __syncthreads();
    }
}

/* ================================================================== the matrix form
 *
 * The same score as a matrix product. Per head, 16 queries x 16 blocks is one 16x16 tile of
 * K_tile . Q_h^T (eight bf16 WMMA steps over 128 dims); a lane then holds one query against eight
 * consecutive blocks of every head's tile, so relu and head sum happen in registers.
 *
 * The scalar form reads the key history once per four query rows and does a lane reduction per
 * head per block, so it is linear in M (a 2048-row chunk at 80K context: 9.3 ms per call). Here
 * the history is read once per 16 queries with no reductions. It is used for every batch it fits,
 * since it was faster at every measured shape except a single short-context query (by ~0.25 us),
 * e.g. at 200K context: M=1 29.9 -> 12.7 us, M=32 437 -> 27.2 us, M=2048 27.7 -> 1.36 ms.
 *
 * One form for all batch sizes also keeps a score a function of its query: the two forms sum in
 * different orders and differ in the last bit (rel_l2 ~4e-8), which could flip an exact tie.
 *
 * One wave owns 16 query rows (re-read per head per tile from cache -- eight fragments = 64 VGPRs
 * resident at a time, never all four heads) and a range of `tpw` block tiles, each one page-id
 * read and eight fragment loads. A workgroup is four
 * waves on consecutive block ranges of the same query rows, sharing them through the WGP cache.
 * No LDS, no barrier. A tile with rows of two sequences is scored per sequence, as in the scalar
 * form (decode rows next to a prefill chunk). */
constexpr int kMxWaves = 4;     // waves a workgroup, each on its own block range
constexpr int kMxQ     = 16;    // query rows a wave: the WMMA tile's N
constexpr int kMxKS    = 8;     // 16-wide K steps: n = 128, the only width this form is built for
/* Target grid size in waves for sizing a wave's block range: a couple of rounds of resident
 * capacity (64 CUs x 4 SIMDs x ~6-8 waves at this form's register count) ... */
constexpr long long kMxWavesTarget = 4096;
/* ... and at least this many tiles per wave, since loading the 16 query rows (16 KiB at four
 * heads) would otherwise dominate. */
constexpr long long kMxMinTiles    = 4;

/* PORT (PR#61 Phoenix1x, feat/rx7900gre-5600x-qwen4-windows-tuning @ 2db057ac): the coalesced
 * form's grid target. Theirs is 80 CUs x 4 SIMDs x 8 waves x 2 rounds = 5120; ours is 96 CUs, so
 * the like-for-like value is 6144 — left to the local retest to pick (docs gate: 400K A/B), the
 * patch keeps their number for now so the first A/B measures their exact tuning. Applies ONLY to
 * the RADIANCE_HALO_QSA_COALESCE=1 form; the default form keeps kMxWavesTarget. */
constexpr long long kMxWavesTargetCoal = 5120;

/* Bank-conflict-free 16B-chunk XOR swizzle over 16 rows x 128 bf16 (256 B/row = 16 chunks of 16 B).
 * Both row r (0..15) and chunk c (0..15) are 4-bit indices, so c ^ r is a bijection on 0..15:
 *   - coalesced 256 B wave write (32 lanes x uint2 = 8 B/lane): 32 distinct banks (0 conflicts);
 *   - WMMA fragment read (16 lanes x ds_read_b128): all 32 banks hit at peak 128 B/cycle. */
__device__ __forceinline__ int qsa_lds_u2_idx(int r, int lane) {
    const int c = (lane >> 1) ^ r;
    return r * 32 + c * 2 + (lane & 1);
}
__device__ __forceinline__ v16bf qsa_lds_frag(const unsigned short* tile, int r, int ks) {
    const int c0 = (2 * ks) ^ r;
    const int c1 = (2 * ks + 1) ^ r;
    union { uint4 w[2]; v16bf f; } u;
    u.w[0] = *(const uint4*)(tile + r * 128 + c0 * 8);
    u.w[1] = *(const uint4*)(tile + r * 128 + c1 * 8);
    return u.f;
}
__device__ __forceinline__ uint2 qsa_ld_u2(const unsigned short* p, bool aligned) {
    if (aligned) return *(const uint2*)p;
    const uint32_t lo = (uint32_t)p[0] | ((uint32_t)p[1] << 16);
    const uint32_t hi = (uint32_t)p[2] | ((uint32_t)p[3] << 16);
    return make_uint2(lo, hi);
}

/* The coalesced matrix form (PR#61 RADIANCE_HALO_QSA_COALESCE), launched only when the env is on;
 * the default qsa_score_mx_kernel above is untouched by it. RDNA3 (gfx1100) wave32 WMMA takes
 * 16-bf16 v16bf fragments (8 VGPRs each). Their diagnosis — qf[4][8] (256 VGPRs) + kf[8] + acc[4]
 * overflow the 256-VGPR file and spill ~130 VGPRs to global scratch per block tile — is the same
 * spill our audit B (2026-12-23) fixed with the per-head reload + unroll 1 above; this is a second
 * answer to the same lesion: stage q once per workgroup into LDS (16 KiB) and keys per wave
 * (16 KiB), read fragments back through ds_read, and coalesce the scattered f32 writeback through
 * the wave's own key tile (1 KiB of the existing 4 KiB) after the mmas. 32 KiB LDS = 2 workgroups
 * = 8 waves/CU on the 64 KiB file. Bit-identical by construction: ks=0..7 per head, heads 0..3,
 * then * inv, exactly as the fused form (the values staged into LDS equal the fragP loads — the
 * XOR swizzle is a bijection within each 16-chunk row and the fragment read inverts it).
 * NOT the §341/§347 b256 layout variant: the wave's row/tile mapping and grid shape are unchanged,
 * only the memory paths go through LDS. The mx1h PLANE form is unaffected (it passes vec=0). */
template <int HEADS>
__device__ __forceinline__ void qsa_score_mx_coal_body(
    const unsigned short* __restrict__ q, const unsigned short* __restrict__ bk,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ cu,
    const int32_t* __restrict__ nc, float* __restrict__ out,
    int M, int nb, int nseq, int tpw, int q_ld, int bk_ld, int bt_ld, int out_ld) {

    const int tid = (int)threadIdx.x;
    const int lane = tid & (kWave - 1), wave = tid >> 5;
    const int half = lane >> 4, col = lane & 15;
    const int m0 = (int)blockIdx.y * kMxQ;
    if (m0 >= M || nseq <= 0) return;       /* workgroup-uniform before the s_q barrier */
    const int wb0 = ((int)blockIdx.x * kMxWaves + wave) * tpw * 16;
    const float inv = rsqrtf((float)(kMxKS * 16));

    __shared__ __attribute__((aligned(16))) unsigned short s_q[HEADS * kMxQ * 128];
    __shared__ __attribute__((aligned(16))) unsigned short s_k[kMxWaves * 16 * 128];

    const bool q_u2 = ((q_ld & 3) == 0) && ((((uintptr_t)q) & 7u) == 0);
    const bool bk_u2 = ((bk_ld & 3) == 0) && ((((uintptr_t)bk) & 7u) == 0);

    /* Cooperatively stage the 16 query rows for all HEADS into XOR-swizzled s_q (one barrier). */
    for (int idx = wave; idx < HEADS * kMxQ; idx += kMxWaves) {
        const int h = idx / kMxQ, r = idx - h * kMxQ;
        const int qr = m0 + r < M ? m0 + r : M - 1;
        const unsigned short* qp = q + (size_t)qr * q_ld + (size_t)h * 128 + lane * 4;
        const uint2 v = qsa_ld_u2(qp, q_u2);
        *((uint2*)(s_q + h * (kMxQ * 128)) + qsa_lds_u2_idx(r, lane)) = v;
    }
    __syncthreads();

    if (wb0 >= nb) return;                  /* wave-uniform past the workgroup barrier */

    unsigned short* const skw = s_k + wave * (16 * 128);
    const int mlim = m0 + kMxQ < M ? m0 + kMxQ : M;
    const int cu0 = cu[0];
    for (int m = m0 < cu0 ? cu0 : m0; m < mlim; ) {
        /* The sequence of query `m`: exactly one entry of `cu` brackets it. */
        int seq = -1;
        for (int i0 = 0; i0 < nseq; i0 += kWave) {
            const int i = i0 + lane;
            const unsigned long long hit = __ballot(i < nseq && m >= cu[i] && m < cu[i + 1]);
            if (hit) { seq = i0 + __ffsll((long long)hit) - 1; break; }
        }
        if (seq < 0) return;                /* past the batch: so is every later row */
        const int mend = cu[seq + 1] < mlim ? cu[seq + 1] : mlim;
        const int nbs  = nc[seq] < nb ? nc[seq] : nb;
        const int bend = wb0 + tpw * 16 < nbs ? wb0 + tpw * 16 : nbs;
        const int32_t* tab = bt + (size_t)seq * bt_ld;

        /* Read the next tile's page id while this tile's keys load, hiding one dependent latency
         * per tile. */
        int pg_next = wb0 + col < bend ? tab[wb0 + col] : -1;
        for (int b0 = wb0; b0 < bend; b0 += 16) {
            const int b  = b0 + col;
            const int pg = pg_next;
            pg_next = b + 16 < bend ? tab[b + 16] : -1;
            /* Which of the tile's sixteen blocks have no page: lanes 0-15 each read one. */
            const unsigned absent = (unsigned)__ballot(pg < 0) & 0xFFFFu;

            /* Coalesced 256 B wave loads of all 16 block keys into this wave's private LDS tile
             * in 4-block pipelined batches (4 x uint2 = 8 VGPRs in flight). */
#pragma unroll
            for (int bi0 = 0; bi0 < 16; bi0 += 4) {
                uint2 kv[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int pgi = __builtin_amdgcn_readlane(pg, bi0 + k);
                    const unsigned short* kp = bk + (size_t)(pgi >= 0 ? pgi : 0) * bk_ld + lane * 4;
                    kv[k] = qsa_ld_u2(kp, bk_u2);
                }
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    *((uint2*)skw + qsa_lds_u2_idx(bi0 + k, lane)) = kv[k];
            }
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");

            v8f acc[HEADS];
#pragma unroll
            for (int h = 0; h < HEADS; ++h)
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[h][e] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < kMxKS; ++ks) {
                const v16bf kf = qsa_lds_frag(skw, col, ks);
#pragma unroll
                for (int h = 0; h < HEADS; ++h) {
                    const v16bf qf = qsa_lds_frag(s_q + h * (kMxQ * 128), col, ks);
                    acc[h] = mma(kf, qf, acc[h]);
                }
            }
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");

            /* D[block][query]: this lane holds query `col` against blocks b0 + 2*e + half on
             * gfx11 (D[2*e + (lane>>4)][lane & 15], halo_wmma.h). */
            /* Coalesced 64B cache-line writeback via per-wave skw LDS (1 KiB of existing 4 KiB;
             * 0 extra LDS, 0 __syncthreads(), 0 bank conflicts via col^bb XOR swizzle):
             * eliminates 8x-16x scattered-row write amplification at long contexts (128K-512K). */
            float* const sout = (float*)skw;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int bb = 2 * e + half;
                float s = 0.0f;
#pragma unroll
                for (int h = 0; h < HEADS; ++h) s += fmaxf(acc[h][e], 0.0f);
                sout[col * 16 + (bb ^ col)] = ((absent >> bb) & 1u) ? -INFINITY : s * inv;
            }
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");

            const bool b_in = (b0 + col) < bend;
            const int r_lo = (m - m0) & ~1;
            const int r_hi = mend - m0;
            for (int r0 = r_lo; r0 < r_hi; r0 += 2) {
                const int r = r0 + half;
                const int qr = m0 + r;
                if (qr >= m && qr < mend && b_in) {
                    out[(size_t)qr * out_ld + b0 + col] = sout[r * 16 + (col ^ r)];
                }
            }
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
        }
        m = mend;
    }
}

template <int HEADS, class CH = HaloUnchained>
__global__ __launch_bounds__(kMxWaves * kWave)
void qsa_score_mx_coal_kernel(
    const unsigned short* __restrict__ q, const unsigned short* __restrict__ bk,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ cu,
    const int32_t* __restrict__ nc, float* __restrict__ out,
    int M, int nb, int nseq, int tpw, int q_ld, int bk_ld, int bt_ld, int out_ld, int vec) {
    (void)vec;
    if (CH::on) halo_chain_wait();
    qsa_score_mx_coal_body<HEADS>(q, bk, bt, cu, nc, out, M, nb, nseq, tpw, q_ld, bk_ld, bt_ld, out_ld);
    if (CH::on) halo_chain_done();
}

/* PLANE = the mx1h form (docs sec 324): one head per launch (blockIdx.z), writing that head's
 * relu plane WITHOUT the head sum and WITHOUT the 1/sqrt(n) scale -- `out` is then the plane
 * slab [4][M][nb] with pitch nb -- and qsa_score_reduce_kernel does the ordered reduce. Bit-
 * identical to the fused form: the per-head WMMA accumulators are head-private and both forms
 * add the heads in order 0,1,2,3 (probe memcmp 0/256, probe/qsa_score_probe.hip). */
template <int HEADS, bool PLANE = false>
__device__ __forceinline__ void qsa_score_mx_kernel_body(
    const unsigned short* __restrict__ q, const unsigned short* __restrict__ bk,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ cu,
    const int32_t* __restrict__ nc, float* __restrict__ out,
    int M, int nb, int nseq, int tpw, int q_ld, int bk_ld, int bt_ld, int out_ld, int vec) {

    const int lane = threadIdx.x & (kWave - 1), wave = threadIdx.x >> 5;
    const int half = lane >> 4, col = lane & 15;
    const int m0 = (int)blockIdx.y * kMxQ;
    const int wb0 = ((int)blockIdx.x * kMxWaves + wave) * tpw * 16;
    if (m0 >= M || wb0 >= nb) return;       /* wave-uniform, and nothing below synchronises */
    const float inv = rsqrtf((float)(kMxKS * 16));

    /* Query row `col` of this wave's tile. A row past the batch reads the last row and is never
     * stored. The query fragments load one head at a time INSIDE the tile loop (qfh below), and
     * the head loop runs #pragma unroll 1: with the loop unrolled clang lifted every head's
     * fragments in front of the tile loop anyway -- 32 fragments = 256 VGPRs, which is what
     * spilled this kernel (audit B, 2026-12-23: 256 VGPR / 116 spill / 468 B private segment).
     * Same fix and lesson as r3d_mhc.hip:304. Residency peaks near 180-200 VGPR (8+ waves/SIMD
     * instead of 6) and the reload is cache-fed: the whole q is M * HEADS * 128 * 2 bytes --
     * 8 KiB at decode M=8, 2 MiB at the widest prefill chunk, both inside L2. Bit-identical to
     * the hoisted form: each head still accumulates its eight ks steps in order, and tot keeps
     * the store's own head order (0.0f start, heads 0..3 -- relu output is never -0). */
    const int qr = m0 + col < M ? m0 + col : M - 1;

    if (nseq <= 0) return;
    const int mlim = m0 + kMxQ < M ? m0 + kMxQ : M;
    const int row = m0 + col;
    const int cu0 = cu[0];
    for (int m = m0 < cu0 ? cu0 : m0; m < mlim; ) {
        /* The sequence of query `m`: exactly one entry of `cu` brackets it. */
        int seq = -1;
        for (int i0 = 0; i0 < nseq; i0 += kWave) {
            const int i = i0 + lane;
            const unsigned long long hit = __ballot(i < nseq && m >= cu[i] && m < cu[i + 1]);
            if (hit) { seq = i0 + __ffsll((long long)hit) - 1; break; }
        }
        if (seq < 0) return;                /* past the batch: so is every later row */
        const int mend = cu[seq + 1] < mlim ? cu[seq + 1] : mlim;
        const bool live = row >= m && row < mend;
        const int nbs  = nc[seq] < nb ? nc[seq] : nb;
        const int bend = wb0 + tpw * 16 < nbs ? wb0 + tpw * 16 : nbs;
        const int32_t* tab = bt + (size_t)seq * bt_ld;

        /* Read the next tile's page id while this tile's key loads, hiding one dependent latency
         * per tile. */
        int pg_next = wb0 + col < bend ? tab[wb0 + col] : -1;
        for (int b0 = wb0; b0 < bend; b0 += 16) {
            /* A operand: block b0 + col's key. A block past the end or without a page reads page
             * 0's key (always present) and is masked or skipped at the store. */
            const int b  = b0 + col;
            const int pg = pg_next;
            const unsigned short* kp = bk + (size_t)(pg >= 0 ? pg : 0) * bk_ld;
            v16bf kf[kMxKS];
#pragma unroll
            for (int ks = 0; ks < kMxKS; ++ks) kf[ks] = fragP(kp + ks * 16);
            pg_next = b + 16 < bend ? tab[b + 16] : -1;
            /* Which of the tile's sixteen blocks have no page: lanes 0-15 each read one. */
            const unsigned absent = (unsigned)__ballot(pg < 0) & 0xFFFFu;

            v8f tot;
#pragma unroll
            for (int e = 0; e < 8; ++e) tot[e] = 0.0f;
#pragma unroll 1   /* keeps the spill away: unrolled, all four heads' fragments go resident */
            for (int h = 0; h < (PLANE ? 1 : HEADS); ++h) {
                /* gfx1151: the lane holds the whole 16-wide k run, so there is no half-wave k
                 * term (libhalo/halo_wmma.h). One head's eight fragments (64 VGPRs) live here. */
                const unsigned short* qp = q + (size_t)qr * q_ld
                                         + (size_t)(PLANE ? (int)blockIdx.z : h) * kMxKS * 16;
                v16bf qfh[kMxKS];
#pragma unroll
                for (int ks = 0; ks < kMxKS; ++ks) qfh[ks] = fragP(qp + ks * 16);
                v8f acc;
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
#pragma unroll
                for (int ks = 0; ks < kMxKS; ++ks) acc = mma(kf[ks], qfh[ks], acc);
#pragma unroll
                for (int e = 0; e < 8; ++e) tot[e] = tot[e] + fmaxf(acc[e], 0.0f);
            }

            /* D[block][query]: this lane holds query `col` against blocks b0 + 2*e + half on
             * gfx1151 (D[2*e + (lane>>4)][lane & 15], halo_wmma.h) -- the even (or odd) blocks
             * of the tile, so these are eight strided f32 stores rather than gfx12's two
             * contiguous float4s. The wave's stores go to sixteen different query rows anyway
             * (out_ld apart), so the vector width buys nothing here. */
            (void)vec;
            if (!live) continue;
            float* op = out + (PLANE ? ((size_t)(int)blockIdx.z * M + row) : (size_t)row) * out_ld + b0;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int bb = 2 * e + half;                 /* the block within the tile */
                if (b0 + bb >= bend) continue;
                if (PLANE) {
                    /* relu only: the head sum and the scale happen in the reduce, in head order,
                     * so the bits equal the fused form's. */
                    op[bb] = ((absent >> bb) & 1u) ? -INFINITY : tot[e];
                } else {
                    op[bb] = ((absent >> bb) & 1u) ? -INFINITY : tot[e] * inv;
                }
            }
        }
        m = mend;
    }
}

/* qsa_score_mx_kernel's chained form (halo_chain.h): the body above, bracketed so every block waits once and adds once. */
template <int HEADS, class CH = HaloUnchained, bool PLANE = false>
__global__ __launch_bounds__(kMxWaves * kWave)
void qsa_score_mx_kernel(
    const unsigned short* __restrict__ q, const unsigned short* __restrict__ bk,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ cu,
    const int32_t* __restrict__ nc, float* __restrict__ out,
    int M, int nb, int nseq, int tpw, int q_ld, int bk_ld, int bt_ld, int out_ld, int vec) {
    if (CH::on) halo_chain_wait();
    qsa_score_mx_kernel_body<HEADS, PLANE>(q, bk, bt, cu, nc, out, M, nb, nseq, tpw, q_ld, bk_ld, bt_ld, out_ld, vec);
    if (CH::on) halo_chain_done();
}

/* The mx1h reduce (docs sec 324): out = (((0 + r0) + r1) + r2) + r3) * rsqrtf(n), with the
 * rsqrtf computed here on the device so the constant bits equal the fused kernel's own; any
 * plane entry -inf makes the output -inf, as the fused kernel's absent mask does. The planes
 * hold the per-head relu sums unscaled; the head order is the fused kernel's (probe memcmp
 * 0/256). grid = (ceil(nb/256), M); the plane head stride is M * nb. */
template <class CH = HaloUnchained>
__global__ __launch_bounds__(kThreads)
void qsa_score_reduce_kernel(
    const float* __restrict__ plane, float* __restrict__ out,
    int nb, int out_ld, int n, size_t hstride) {
    if (CH::on) halo_chain_wait();
    const int row = (int)blockIdx.y;
    const int b   = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (b < nb) {
        const float inv = rsqrtf((float)n);
        const size_t i = (size_t)row * nb + b;
        const float a = plane[i], c = plane[hstride + i],
                    d = plane[2 * hstride + i], e = plane[3 * hstride + i];
        float s;
        if (a == -INFINITY || c == -INFINITY || d == -INFINITY || e == -INFINITY) s = -INFINITY;
        else { s = 0.0f; s += a; s += c; s += d; s += e; s *= inv; }
        out[(size_t)row * out_ld + b] = s;
    }
    if (CH::on) halo_chain_done();
}

/* Form override for tests (halo_selftest compares the two): 0 = automatic, 1 = scalar,
 * 2 = matrix. Like halo_gemm_fp8a8_pin_mw. */
int g_qsa_form = 0;

}  // namespace

extern "C" void halo_qsa_score_pin_form(int form) { g_qsa_form = form; }

/* BRILLIANCE (HALO_QSA_FORM): 0 the rule (the matrix form whenever it fits), 1 the scalar form,
 * 2 the matrix form or a shape error. The rule already picks the matrix form for this model, so
 * measuring the two apart needs a way to force one -- the pinned form is set by the selftest, not
 * by a running engine. */
static int qsa_form_from_env() {
    static int cached = -1;
    if (cached >= 0) return cached;
    const char* s = getenv("HALO_QSA_FORM");
    cached = s ? atoi(s) : 0;
    return cached;
}

/* Off by default: the sec 327 engine A/B showed no end-to-end gain (400K 142.0 vs 142.4,
 * 150K paired-flat), so 1 opts in via HALO_QSA_MX1H=1 to retest on a clean machine. */
static int qsa_mx1h_from_env() {
    static int cached = -1;
    if (cached >= 0) return cached;
    const char* s = getenv("HALO_QSA_MX1H");
    cached = s ? atoi(s) : 0;
    return cached;
}

//   q    [M][heads*n]    bf16, `q_ld` elements a row (0 = heads*n); M is query rows
//   bk   [pages][n]      bf16, `bk_ld` elements a row (0 = n)
//   bt   [nseq][nb]      i32, `bt_ld` elements a row (0 = nb); negative = no block
//   cu   [nseq+1]        i32, cumulative query counts: which sequence a query row belongs to
//   nc   [nseq]          i32, complete blocks a sequence; the block loop's bound
//   out  [M][nb]         f32, `out_ld` elements a row (0 = nb)
static int halo_qsa_score_bf16_emit(long long q, long long bk, long long bt, long long cu, long long nc, long long out,
                                  int M, int n, int heads, int nb, int nseq,
                                  int q_ld, int bk_ld, int bt_ld, int out_ld, RadStream stream,
                                  void* plane, long long plane_cap) {
    int emit_rc = RAD_OK;
    if (!q || !bk || !bt || !cu || !nc || !out) return HALO_NO(RAD_E_INVAL);
    if (M <= 0 || n <= 0 || heads <= 0 || nb <= 0 || nseq <= 0) return HALO_NO(RAD_E_SHAPE);
    /* A lane owns n/32 dims, at most 8. */
    if (n % kWave || n / kWave > kMaxVPL || heads > kMaxH) return HALO_NO(RAD_E_SHAPE);
    if (!q_ld) q_ld = heads * n;
    if (!bk_ld) bk_ld = n;
    if (!bt_ld) bt_ld = nb;
    if (!out_ld) out_ld = nb;
    /* Grid axes are sized from declared widths (live counts are device data); surplus workgroups
     * exit early. The matrix form is used whenever it fits (n = 128, at most four heads, so the
     * query rows fit in registers); the scalar form serves the rest. */
    const bool mx_fits = n == kMxKS * 16 && heads <= 4;
    const int form = g_qsa_form ? g_qsa_form : qsa_form_from_env();
    if (form == 2 && !mx_fits) return HALO_NO(RAD_E_SHAPE);
    const bool mx = form == 1 ? false : mx_fits;
    if (mx) {
        /* Tiles per wave: about kMxWavesTarget waves in the grid, at least kMxMinTiles each. */
        const long long qt = (M + kMxQ - 1) / kMxQ, tiles = (nb + 15) / 16;
        /* PORT (PR#61): off by default (our gate rule), 1 opts in. Their two grid-sizing deltas
         * apply to the coalesced form only: the 5120-wave target (their 80-CU occupancy math) and
         * the decode floor of 2 tiles per wave (at qt == 1 and M <= 8 the staged s_q is 1-8 KiB,
         * so a finer split buys waves without costing query reuse). The default form's sizing and
         * every one of its bits are unchanged. */
        static const int coalesce_on = [] {
            const char* e = getenv("RADIANCE_HALO_QSA_COALESCE");
            return (e && e[0] == '1' && !e[1]) ? 1 : 0;
        }();
        const long long target = coalesce_on ? kMxWavesTargetCoal : kMxWavesTarget;
        const long long min_t  = (coalesce_on && qt == 1 && M <= 8) ? 2 : kMxMinTiles;
        long long tpw = (tiles * qt + target - 1) / target;
        if (tpw < min_t) tpw = min_t;
        const unsigned gx = (unsigned)((tiles + tpw * kMxWaves - 1) / (tpw * kMxWaves));
        const int vec = (out_ld % 4 == 0) && ((out & 15) == 0);
        /* The mx1h form (docs sec 324): at M <= 4 with exactly four heads and n = 128, run the
         * matrix kernel once per head into four packed planes (grid.z = head), then reduce them
         * in head order -- bit-identical to the fused kernel, 1.30-1.44x at decode M=4, so
         * qsa_select's exact ties do not flip. M = 8 and prefill keep the fused form: there the
         * planes' extra write traffic loses. The planes are the row's scratch; without one (a
         * cold tool call) or over HALO_QSA_MX1H=0, this is the fused form. */
        const bool mx1h = plane && qsa_mx1h_from_env() && M <= 4 && n == kMxKS * 16 && heads == 4
                       && plane_cap >= (long long)4 * M * nb * 4;
        if (mx1h) {
            const unsigned rb = (unsigned)((nb + kThreads - 1) / kThreads);
            emit_rc = HALO_EMIT(stream, (halo_chain_flag() ? qsa_score_mx_kernel<1, r4dchain, true>
                                                           : qsa_score_mx_kernel<1, HaloUnchained, true>),
                                dim3(gx, (unsigned)qt, 4), dim3(kMxWaves * kWave), 0,
                                (const unsigned short*)q, (const unsigned short*)bk,
                                (const int32_t*)bt, (const int32_t*)cu, (const int32_t*)nc,
                                (float*)plane, M, nb, nseq, (int)tpw, q_ld, bk_ld, bt_ld, nb, 0);
            emit_rc = HALO_EMIT(stream, (halo_chain_flag() ? qsa_score_reduce_kernel<r4dchain>
                                                           : qsa_score_reduce_kernel<HaloUnchained>),
                                dim3(rb, (unsigned)M), dim3(kThreads), 0,
                                (const float*)plane, (float*)out, nb, out_ld, n, (size_t)M * nb);
            return emit_rc;
        }
        /* The coalesced form (PR#61 RADIANCE_HALO_QSA_COALESCE): same grid, same args, the staged
         * kernel instead of the register form. mx1h wins when both envs are on (its block returns
         * above); no instantiation exists for PLANE + coalesce — the plane path already passes
         * vec=0 and stays the uncoalesced kernel. */
        if (coalesce_on) {
#define RAD_QSA_MXC(H)                                                                            \
            emit_rc = HALO_EMIT(stream, (halo_chain_flag() ? qsa_score_mx_coal_kernel<H, r4dchain> : qsa_score_mx_coal_kernel<H, HaloUnchained>), dim3(gx, (unsigned)qt), \
                                dim3(kMxWaves * kWave), 0, (const unsigned short*)q,              \
                                (const unsigned short*)bk,                                        \
                                (const int32_t*)bt, (const int32_t*)cu, (const int32_t*)nc,       \
                                (float*)out, M, nb, nseq, (int)tpw, q_ld, bk_ld, bt_ld, out_ld, vec)
            switch (heads) {
                case 1: RAD_QSA_MXC(1); break;
                case 2: RAD_QSA_MXC(2); break;
                case 3: RAD_QSA_MXC(3); break;
                case 4: RAD_QSA_MXC(4); break;
                default: return HALO_NO(RAD_E_SHAPE);
            }
#undef RAD_QSA_MXC
            return emit_rc;
        }
#define RAD_QSA_MX(H)                                                                             \
        emit_rc = HALO_EMIT(stream, (halo_chain_flag() ? qsa_score_mx_kernel<H, r4dchain> : qsa_score_mx_kernel<H, HaloUnchained>), dim3(gx, (unsigned)qt),          \
                           dim3(kMxWaves * kWave), 0, (const unsigned short*)q,                   \
                           (const unsigned short*)bk,                                             \
                           (const int32_t*)bt, (const int32_t*)cu, (const int32_t*)nc,            \
                           (float*)out, M, nb, nseq, (int)tpw, q_ld, bk_ld, bt_ld, out_ld, vec)
        switch (heads) {
            case 1: RAD_QSA_MX(1); break;
            case 2: RAD_QSA_MX(2); break;
            case 3: RAD_QSA_MX(3); break;
            case 4: RAD_QSA_MX(4); break;
            default: return HALO_NO(RAD_E_SHAPE);
        }
#undef RAD_QSA_MX
        return emit_rc;
    }
    const unsigned nbg = (unsigned)((nb + kWaves * kBPW - 1) / (kWaves * kBPW));
    const unsigned nmg = (unsigned)((M + kQT - 1) / kQT);
    /* Dims per lane (n / 32) are a template parameter: as a runtime value the dot is a rolled loop
     * and the block key a runtime-indexed array in scratch. The instantiations cover every n and
     * head count the checks admit (n % 32 == 0, n <= 256, heads <= 8). */
#define RAD_QSA_GO(V, H)                                                                       \
    emit_rc = HALO_EMIT(stream, (qsa_score_kernel<V, H>), dim3(nbg, nmg), dim3(kThreads), 0,      \
                       (const __hip_bfloat16*)q, (const __hip_bfloat16*)bk, (const int32_t*)bt, \
                       (const int32_t*)cu, (const int32_t*)nc,                                  \
                       (float*)out, n, heads, nb, nseq, q_ld, bk_ld, bt_ld, out_ld)
#define RAD_QSA_HEADS(V)                                        \
    switch (heads) {                                            \
        case 1: RAD_QSA_GO(V, 1); break;                        \
        case 2: RAD_QSA_GO(V, 2); break;                        \
        case 3: RAD_QSA_GO(V, 3); break;                        \
        case 4: RAD_QSA_GO(V, 4); break;                        \
        case 5: RAD_QSA_GO(V, 5); break;                        \
        case 6: RAD_QSA_GO(V, 6); break;                        \
        case 7: RAD_QSA_GO(V, 7); break;                        \
        case 8: RAD_QSA_GO(V, 8); break;                        \
        default: return HALO_NO(RAD_E_SHAPE);                    \
    }
    switch (n / kWave) {
        case 1: RAD_QSA_HEADS(1); break;
        case 2: RAD_QSA_HEADS(2); break;
        case 3: RAD_QSA_HEADS(3); break;
        case 4: RAD_QSA_HEADS(4); break;
        case 5: RAD_QSA_HEADS(5); break;
        case 6: RAD_QSA_HEADS(6); break;
        case 7: RAD_QSA_HEADS(7); break;
        case 8: RAD_QSA_HEADS(8); break;
        default: return HALO_NO(RAD_E_SHAPE);
    }
#undef RAD_QSA_HEADS
#undef RAD_QSA_GO
    return emit_rc;
}

// ============================================================== the plugin ABI entry point

/* The mx1h path's scratch: four head planes [4][M][nb] f32, packed (pitch nb). Called at
 * declare with the band's upper bound, so the M range is capped at the form's M <= 4 rule and
 * the arena fits every mx1h launch; a launch whose live shape does not fit, or whose params
 * say the form does not apply, takes the fused matrix form instead (the emit checks both). */
extern "C" int64_t halo_qsa_score_scratch(const RadArgs* a) {
    if (!qsa_mx1h_from_env()) return 0;             /* off: no planes, the fused form takes no scratch */
    const long long n      = halo_geti_or(a, "n", 0);
    const long long heads  = halo_geti_or(a, "heads", 0);
    const long long m      = halo_geti_or(a, "M", 0);
    const long long blocks = halo_geti_or(a, "blocks", 0);
    if (n != kMxKS * 16 || heads != 4 || m < 1 || blocks < 1) return 0;
    const long long mc = m < 4 ? m : 4;
    return 4 * mc * blocks * (long long)sizeof(float);
}

enum { QS_Q = 0, QS_BK = 1, QS_BT = 2, QS_CU = 3, QS_NC = 4, QS_OUT = 5 };

extern "C" int halo_rad_qsa_score(const RadArgs* a, RadStream stream) {
    HaloChainScope halo_chs_(halo_chain_small(a, 64));   /* halo_chain.h */
    const RadTensor* q  = halo_opt(a, QS_Q);
    const RadTensor* bk = halo_opt(a, QS_BK);
    const RadTensor* bt = halo_opt(a, QS_BT);
    const RadTensor* cu = halo_opt(a, QS_CU);
    const RadTensor* nc = halo_opt(a, QS_NC);
    const RadTensor* o  = halo_opt(a, QS_OUT);
    if (!q || !bk || !bt || !cu || !nc || !o) return HALO_NO(RAD_E_INVAL);
    /* bk may be a rank-4 KV cache (see halo_qsa_block_key_bf16.hip); a page holds n contiguous
     * values either way. */
    if (bk->rank < 2 || bt->rank != 2 || o->rank != 2) return HALO_NO(RAD_E_SHAPE);
    const long long n     = halo_geti_or(a, "n", 0);
    const long long heads = halo_geti_or(a, "heads", 0);
    if (n <= 0 || heads <= 0) return HALO_NO(RAD_E_INVAL);
    const long long M = o->shape[0];
    /* nb = min(table width, score-plane width). Both are sized for max_ctx / ratio (by the KV
     * manager and the architecture respectively, and may round differently), so the minimum is
     * never below the live count. qsa_select bounds its reads by nc regardless. */
    const long long nb = bt->shape[1] < o->shape[1] ? bt->shape[1] : o->shape[1];
    if (M < 1 || nb < 1) return HALO_NO(RAD_E_SHAPE);
    /* The sequence count comes from cu, not the table height (max_seqs), as in qsa_work and
     * qsa_tail_store. */
    if (cu->rank != 1 || cu->shape[0] < 2) return HALO_NO(RAD_E_SHAPE);
    const long long nseq = cu->shape[0] - 1;
    if (bt->shape[0] < nseq || halo_numel(nc) < nseq) return HALO_NO(RAD_E_SHAPE);
    if (bk->shape[0] < 1 || halo_numel(bk) / bk->shape[0] != n) return HALO_NO(RAD_E_SHAPE);
    if (halo_numel(q) < M * heads * n) return HALO_NO(RAD_E_SHAPE);
    const long long qp = halo_row_pitch(q), kp = halo_row_pitch(bk);
    const long long tp = halo_row_pitch(bt), op = halo_row_pitch(o);
    if (qp < 0 || kp < 0 || tp < 0 || op < 0) return HALO_NO(RAD_E_STRIDE);
    return halo_qsa_score_bf16_emit(halo_addr(q), halo_addr(bk), halo_addr(bt), halo_addr(cu),
                                   halo_addr(nc), halo_addr(o),
                                   (int)M, (int)n, (int)heads, (int)nb, (int)nseq,
                                   (int)qp, (int)kp, (int)tp, (int)op, stream,
                                   a->scratch, a->scratch_bytes);
}
