/* r3d_gemm_i8a8.hip -- the int8 trunk GEMM: gemm_nt_q at dtype i8a8 and i8a8h, every M.
 *
 *   y[M,N] = a[M,K] @ b[N,K]^T, int8 a against signed int8 codes, the scale group 128.
 *
 * The operands are quant_act_i8g's (i8a8) or had_quant_act_i8g's (i8a8h): the activation's codes
 * are row-major, with one f32 scale per (row, group); the weight is the container's I8 [N, K] as
 * stored, with one bf16 scale per (row, group). i8a8h is the same launch: the rotation is in the
 * stored weight and in the activation's quantiser, and the weight's scale carries the /128. This
 * is the w8a8 wave-matrix arm (r3d_gemm_w8a8_nt_m64.hip) with those three differences: no step
 * order to unpermute, the activation scale read per group, and a bf16 weight scale.
 *
 * ---- the group law --------------------------------------------------------------------------
 *
 * libref's quant_dot: a group's 128 products are |a * code| <= 128 * 128, their sum at most 2^21,
 * an exact integer far inside i32 and exact in f32, so the eight wmma steps of a group chain an
 * i32 sub-sum with no rounding, and the group term is
 *
 *   acc += (sub * a_scale[m, g]) * b_scale[n, g]
 *
 * in f32, in ascending group order, then one bf16 store. Each of the three operations rounds
 * as the reference's does (two multiplies, then the add), so the row is bit-identical to
 * libref's quant_dot, not merely inside gemm_nt_q's tolerance.
 *
 * ---- the shape of a block -------------------------------------------------------------------
 *
 * A wave is one 16-column tile of N over MT 16-row tiles of M; a block is eight waves, and the
 * grid is (N / 128, M / (16 * MT)). The B fragment (the weight column) is loaded once per 16-k
 * step and reused over the MT row tiles. MT is 1 for M <= 16 (decode: no second tile of clamped
 * duplicate rows) and 2 for 17 <= M < 128. A block reads its 128 weight rows once, so the weight
 * is read ceil(M / (16 * MT)) times in all; from M = 128 the tile kernel below serves the launch.
 *
 * ---- the B pointer --------------------------------------------------------------------------
 *
 * The weight row base `w = B + n_real * b_rb` carries NO group offset; the group's k-base
 * enters the fragment read exactly once, as `w + kt + k` with kt = g * 128.
 *
 * ---- the register budget --------------------------------------------------------------------
 *
 * Read from the built object (.vgpr_count): 104 at MT = 1 and 117 at MT = 2, no spills, of the
 * 128 a wave that eight waves a SIMD leave on gfx11.
 */

#include <hip/hip_runtime.h>

#include "r3d.h"
#include "r3d_common.h"
#include "r3d_codecs.h"
#include "r3d_launch.h"

#include <algorithm>
#include <cstring>
#include <cstdlib>

namespace {

constexpr int kWaves        = 8;
#ifndef R3D_INTERLEAVE_K
#define R3D_INTERLEAVE_K 1
#endif
/* RB_CHUNK: how many row tiles R3D_INTERLEAVE_K keeps in flight. 8 (the whole tile) is 64
 * VGPRs of sub-sums on top of acc's 64 -- over the 4-waves-a-SIMD floor's budget, and the object
 * spills 198 VGPRs (measured 2026-12-23, .kd). At 4 the floor's budget holds; the k loop runs
 * twice instead of once, re-reading the staged LDS group a second time -- the LDS reads are the
 * cheap side here, the HBM weight traffic does not change. */
#ifndef R3D_RB_CHUNK
#define R3D_RB_CHUNK 4
#endif
constexpr int kBlockThreads = kWaves * kWave;

/* BRILLIANCE (R3D_WWAVES): libr4d's narrow tile launches one wave a block over N/16 blocks
 * (768 of them at N=12288); this kernel packs eight waves into each of 96. Same wave count,
 * eight times fewer blocks to schedule -- and at M=16 libr4d's own NT is 1, so reuse is not
 * where its 552 GB/s comes from. This makes the block granularity the variable, with the
 * arithmetic untouched (n0 = blockIdx.x*W*16 + wave*16 + r covers N either way). */
#ifndef R3D_WWAVES
#define R3D_WWAVES 8
#endif
constexpr int kWmmaWaves     = R3D_WWAVES;
constexpr int kWmmaThreads   = kWmmaWaves * kWave;

/* BRILLIANCE (R3D_NT): one wave serves R3D_NT 16-column tiles instead of one. Each tile keeps
 * its own accumulator, so consecutive WMMAs write different registers and the issue overlaps
 * -- the chain was one long dependent run at MT=1, which is what decode sees. The weight each
 * tile reads is its own (N side), so the byte count is unchanged; what changes is how many
 * independent MACs are in flight. n0 and the store walk the tiles the same way. */
#ifndef R3D_NT
#define R3D_NT 1
#endif
constexpr int kNT = R3D_NT;
constexpr int kGroup        = 128;            /* the scale group: one k tile, eight wmma steps */
constexpr int kPitch        = 33;             /* dwords a staged a row: 33 mod 32 = 1, bank-free */
#ifndef R3D_SWAP_AB
#define R3D_SWAP_AB 0
#endif


/* Signed i8 in, signed i32 out: the builtin's sign selectors take the operands' signedness as
 * compile-time constants, both signed for this grid. */

template <bool NT>
__device__ __forceinline__ r3d_u32x4 ldw(const uint8_t* p)
{
    if constexpr (NT) return *(const __attribute__((address_space(1))) r3d_u32x4*)p;
    else return __builtin_bit_cast(r3d_u32x4, *(const uint4*)p);
}

/* y[M,N] = a[M,K] @ b[N,K]^T, MT 16-row tiles a wave, one 16-column tile a wave, one scale
 * group a k tile. The dot2 arm's contract: K a multiple of the group, the group term the
 * reference's, in ascending group order.
 *
 * BRILLIANCE (GEMM_PERWAVE, section 218): the decode arm's template also carries PW. With
 * BRILLIANCE_GEMM_PERWAVE=1 the launcher selects PW=true for mt==1, group==128 -- the ssm_inz
 * shape. Each wave then stages the A tile into its own LDS copy instead of one cooperative copy
 * behind two block barriers per group; the wave's own DS instructions retire in order, so its
 * reads see its writes with no barrier at all (the gemm_stages probe's per_wave arm, which it
 * reports as correct, and 16.7% faster than the full form at this shape). */
template <bool NT, int MT, int SB, bool PW = false>
__global__ __launch_bounds__(kWmmaThreads) R3D_WAVES(8) void gemm_i8a8_wmma_kernel(
    const int8_t* __restrict__ a, const float* __restrict__ sa, int sa_rb,
    const uint8_t* __restrict__ B, int b_rb, const uint16_t* __restrict__ sb,
    int sb_rb, uint16_t* __restrict__ Y,
    int M, int N, int K, int a_ld, int y_ld)
{
    __shared__ __align__(16) uint32_t s_a[MT * 16 * (SB / 4 + 1) * (PW ? kWmmaWaves : 1)];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1);
    const uint32_t wave = tid / kWave;
    const uint32_t r = lane & 15;                   // the replicated row/column index

    const uint32_t n0 = (uint32_t)blockIdx.x * kWmmaWaves * kNT * 16 + wave * kNT * 16 + r;
    const int n_real = (int)(n0 < (uint32_t)N ? n0 : (uint32_t)(N - 1));
    const int mbase = (int)blockIdx.y * MT * 16;    // this block's first row
    uint32_t* const saw = s_a + (PW ? (size_t)wave * MT * 16 * (SB / 4 + 1) : 0u);

    /* Each of the kNT tiles has its own weight row; `wj[j]` is that row's base. */
    const uint8_t* wj[kNT];
    #pragma unroll
    for (int j = 0; j < kNT; ++j) {
        const uint32_t nj = n0 + (uint32_t)(j * 16);
        const int nrj = (int)(nj < (uint32_t)N ? nj : (uint32_t)(N - 1));
        wj[j] = B + (size_t)nrj * b_rb;
    }
    const uint8_t* w = B + (size_t)n_real * b_rb;   // the row base: NO group offset
    v8float acc[MT][kNT];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < kNT; ++j) acc[i][j] = v8float{ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };

    for (int g = 0; g < K / SB; ++g) {
        const int kt = g * SB;

        /* Stage MT*16 rows x 128 i8, row-major as the quantiser stored them. A row past M
         * re-reads the last real row, whose products the store drops. */
        if constexpr (PW) {
            /* The wave stages its own copy: 16 dwords a lane at SB=128 against the cooperative
             * form's 2, paid back by dropping both barriers, and every read below is a wave
             * hit on bytes this wave wrote first. */
            for (int i = (int)lane; i < MT * 16 * (SB / 4); i += kWave) {
                const int row = i / (SB / 4), d = i % (SB / 4);
                const int rr = mbase + row;
                const uint32_t src =
                    *(const uint32_t*)(a + (size_t)(rr < M ? rr : M - 1) * a_ld + kt + 4 * d);
                saw[(size_t)row * (SB / 4 + 1) + d] = src;
            }
        } else {
            for (int i = (int)tid; i < MT * 16 * (SB / 4); i += kWmmaThreads) {
                const int row = i / (SB / 4), d = i % (SB / 4);
                const int rr = mbase + row;
                const uint32_t src =
                    *(const uint32_t*)(a + (size_t)(rr < M ? rr : M - 1) * a_ld + kt + 4 * d);
                saw[(size_t)row * (SB / 4 + 1) + d] = src;
            }
            group_barrier();
        }

        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            const uint32_t* ap = saw + (size_t)(i * 16 + r) * (SB / 4 + 1);
            v8int sub[kNT];
            #pragma unroll
            for (int j = 0; j < kNT; ++j) sub[j] = v8int{ 0, 0, 0, 0, 0, 0, 0, 0 };
            for (int k = 0; k < SB; k += 16) {
                const r3d_u32x4 aq = *(const r3d_u32x4*)(ap + k / 4);
                #pragma unroll
                for (int j = 0; j < kNT; ++j) {
                const r3d_u32x4 bq = ldw<NT>(wj[j] + kt + k);
                /* BRILLIANCE (R3D_SWAP_AB): the weight sits on the B side here, so every 16-column
                 * tile reads its own copy -- libr4d keeps it on the A side, where one read serves
                 * NT tiles (its narrow body: "a wave owns one 16-row weight tile, so its A operand
                 * for 64 k is this lane's 32 bytes"). Swapping the operands puts the weight on A;
                 * the product is then the transpose of what the store expects, which the store
                 * undoes. The MACs still walk k ascending, so each accumulator sums in the same
                 * order and the values are unchanged. */
                if constexpr (R3D_SWAP_AB) {
                    sub[j] = wmma_i8(v4int{ (int)bq.x, (int)bq.y, (int)bq.z, (int)bq.w },
                                  v4int{ (int)aq.x, (int)aq.y, (int)aq.z, (int)aq.w }, sub[j]);
                } else {
                    sub[j] = wmma_i8(v4int{ (int)aq.x, (int)aq.y, (int)aq.z, (int)aq.w },
                                  v4int{ (int)bq.x, (int)bq.y, (int)bq.z, (int)bq.w }, sub[j]);
                }
                }   /* j */
            }
            /* The group term, the reference's parentheses and the reference's roundings: the
             * product (sub * a_scale) * b_scale is rounded to f32 and then added, a v_mul and a
             * v_add, never a v_fmac. A fused multiply-add keeps the product unrounded, which
             * lands about half the launches of a model one bf16 step from quant_dot at their
             * worst element; libref and every unit here are built -ffp-contract=off, and an asm
             * fmac is outside that flag's reach. The b_scale load, its drain, its convert and
             * the eight terms run as one asm block: the load goes straight from global, the
             * drain is a vmcnt this asm owns, and the scale's register is written only by this
             * block's global_load, so no fragment load can clobber it mid-group. v20 (the scale)
             * and v21 (the rounded product) are named in the clobber because this LLVM aliases a
             * constrained asm output with a dead input register; the clobber keeps every
             * t/acc/sub register out of both across the block. The weight's scale is bf16: its
             * f32 is the word shifted up 16. The activation's scale is this group's, one per
             * (row, group). */
            #pragma unroll
            for (int j = 0; j < kNT; ++j) {
            float t[8];
            #pragma unroll
            for (int g2 = 0; g2 < 8; ++g2) {
                const int m = mbase + i * 16 + g2 * 2 + (int)(lane >> 4);
                t[g2] = (float)sub[j][g2] * sa[(size_t)(m < M ? m : M - 1) * sa_rb + g];
            }
            {
                const uint32_t nj = n0 + (uint32_t)(j * 16);
                const int n_real_j = (int)(nj < (uint32_t)N ? nj : (uint32_t)(N - 1));
                const uint64_t ga = (uint64_t)(sb + (size_t)n_real_j * sb_rb + g);
                asm volatile(
                    "global_load_u16 v20, %[ga], off\n\t"
                    "s_waitcnt vmcnt(0)\n\t"
                    "v_lshlrev_b32_e32 v20, 16, v20\n\t"
                    "v_mul_f32_e32 v21, %[t0], v20\n\t"
                    "v_add_f32_e32 %[a0], %[a0], v21\n\t"
                    "v_mul_f32_e32 v21, %[t1], v20\n\t"
                    "v_add_f32_e32 %[a1], %[a1], v21\n\t"
                    "v_mul_f32_e32 v21, %[t2], v20\n\t"
                    "v_add_f32_e32 %[a2], %[a2], v21\n\t"
                    "v_mul_f32_e32 v21, %[t3], v20\n\t"
                    "v_add_f32_e32 %[a3], %[a3], v21\n\t"
                    "v_mul_f32_e32 v21, %[t4], v20\n\t"
                    "v_add_f32_e32 %[a4], %[a4], v21\n\t"
                    "v_mul_f32_e32 v21, %[t5], v20\n\t"
                    "v_add_f32_e32 %[a5], %[a5], v21\n\t"
                    "v_mul_f32_e32 v21, %[t6], v20\n\t"
                    "v_add_f32_e32 %[a6], %[a6], v21\n\t"
                    "v_mul_f32_e32 v21, %[t7], v20\n\t"
                    "v_add_f32_e32 %[a7], %[a7], v21"
                    : [a0] "+v"(acc[i][j][0]), [a1] "+v"(acc[i][j][1]), [a2] "+v"(acc[i][j][2]),
                      [a3] "+v"(acc[i][j][3]), [a4] "+v"(acc[i][j][4]), [a5] "+v"(acc[i][j][5]),
                      [a6] "+v"(acc[i][j][6]), [a7] "+v"(acc[i][j][7])
                    : [ga] "v"(ga),
                      [t0] "v"(t[0]), [t1] "v"(t[1]), [t2] "v"(t[2]), [t3] "v"(t[3]),
                      [t4] "v"(t[4]), [t5] "v"(t[5]), [t6] "v"(t[6]), [t7] "v"(t[7])
                    : "v20", "v21");
            }
            }   /* j */
            }
        if constexpr (!PW)
            group_barrier();                  // the next tile's stage must not race this one's reads
    }

    const bool keep = (n0 < (uint32_t)N);
    if (!keep) return;
    #pragma unroll
    for (int i = 0; i < MT; ++i)
    #pragma unroll
        for (int j = 0; j < kNT; ++j)
    #pragma unroll
        for (int g2 = 0; g2 < 8; ++g2) {
            /* With the operands swapped the accumulator holds y^T, so its row index is the
             * column's and vice versa: g2 now walks the M side and the lane half the N side. */
            const int m = R3D_SWAP_AB
                ? (mbase + i * 16 + (int)(lane >> 4) * 8 + g2)
                : (mbase + i * 16 + g2 * 2 + (int)(lane >> 4));
            const int nn = R3D_SWAP_AB ? (int)(n0 - (uint32_t)r + (uint32_t)(g2 & 0)) : (int)n0 + j * 16;
            const int nnc = R3D_SWAP_AB ? nn : ((nn < N) ? nn : (N - 1));
            if (m < M) Y[(size_t)m * y_ld + nnc] = f32_to_bf16(acc[i][j][g2]);
        }
}

/* The prefill tile: y[M,N] over 128 x 128 output tiles, the wave-matrix twin of the bf16 tile in
 * r3d_vocab_bf16_wmma.hip. A block stages one scale group of both operands in LDS (128 activation
 * rows and 128 weight rows, 128 codes each) and the 128 activation scales of the group; wave w owns
 * columns [w*16, w*16+16) and all eight 16-row tiles. Per row tile the group's eight wave-matrix
 * steps chain an exact i32 sub-sum, and the group closes into that tile's f32 accumulator with the
 * reference's parentheses and roundings, written in C (this unit is built -ffp-contract=off):
 *
 *   acc = acc + ((float)sub * a_scale[m, g]) * b_scale[n, g]
 *
 * The weight is read ceil(M / 128) times in all, a quarter of the 32-row block's reads. Rows past
 * M and columns past N are staged clamped to the last real one and dropped at the store.
 *
 * Registers: a block holds 34,304 bytes of LDS, and with that much the compiler does not hold the
 * kernel to an eight-waves-a-SIMD budget (a draft declared so was allocated 256 registers). The
 * kernel declares four waves a SIMD, 256 registers a wave, and the built object's .vgpr_count is
 * 163 with no spill: 64 accumulators, the group's 32 weight-fragment registers (read from LDS
 * once a group and kept over the eight row tiles), the sub-sum, an activation fragment and the
 * store's addresses. */
constexpr int kTM = 128;                      /* activation rows a block */
constexpr int kTN = 128;                      /* weight rows (output columns) a block */
constexpr int kGD = kGroup / 4;               /* dwords a staged row of one group */

/* The activation's 16-byte load: the shim holds `a` and its pitch to 4 bytes, not 16. */
typedef r3d_u32x4 r3d_u32x4_a4 __attribute__((aligned(4)));

/* A value the optimiser cannot see through: an empty asm that takes and returns it in a VGPR. */
__device__ __forceinline__ uint32_t lds_base(uint32_t v)
{
    asm volatile("" : "+v"(v));
    return v;
}

template <bool NT, int SB>
__global__ __launch_bounds__(kBlockThreads) R3D_WAVES(4) void gemm_i8a8_tile_kernel(
    const int8_t* __restrict__ a, const float* __restrict__ sa, int sa_rb,
    const uint8_t* __restrict__ B, int b_rb, const uint16_t* __restrict__ sb,
    int sb_rb, uint16_t* __restrict__ Y,
    int M, int N, int K, int a_ld, int y_ld)
{
    __shared__ __align__(16) uint32_t s_a[kTM * kPitch];
    __shared__ __align__(16) uint32_t s_b[kTN * kPitch];
    __shared__ float s_sa[kTM];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1);
    const uint32_t wave = tid / kWave;
    const uint32_t r = lane & 15;                   // the replicated row/column index

    const int m0 = (int)blockIdx.y * kTM;
    const int nb = (int)blockIdx.x * kTN;
    const uint32_t n0 = (uint32_t)nb + wave * 16 + r;
    const int n_real = (int)(n0 < (uint32_t)N ? n0 : (uint32_t)(N - 1));

    v8float acc[kTM / 16];
    #pragma unroll
    for (int i = 0; i < kTM / 16; ++i) acc[i] = v8float{ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };

    /* The LDS row bases of this lane, one a row tile, each made opaque to the optimiser. Left
     * visible, every read below is `one base + a constant up to 15 KB`, the 2-address LDS load
     * reaches 1 KB, and the compiler keeps a register for the address of every pair of dwords
     * (about 130 of them, hoisted out of the group loop). With an opaque base a row tile's 32
     * dwords are within the load's own offset field. */
    uint32_t ao[kTM / 16];
    #pragma unroll
    for (int rb = 0; rb < kTM / 16; ++rb) ao[rb] = lds_base((uint32_t)(rb * 16 + r) * kPitch);
    const uint32_t bo = lds_base((wave * 16 + r) * kPitch);
    const uint32_t so = lds_base(lane >> 4);

    if constexpr (SB == 128) {
        for (int g = 0; g < K / kGroup; ++g) {
            const int kt = g * kGroup;

            /* Stage the group: 16 bytes a thread a turn, the weight straight from its stored rows. */
            for (int i = (int)tid; i < kTM * (kGD / 4); i += kBlockThreads) {
                const int row = i / (kGD / 4), q = i % (kGD / 4);
                const int rr = m0 + row;
                const r3d_u32x4 v = *(const r3d_u32x4_a4*)(a + (size_t)(rr < M ? rr : M - 1) * a_ld + kt + 16 * q);
                uint32_t* d = s_a + (size_t)row * kPitch + 4 * q;
                d[0] = v.x; d[1] = v.y; d[2] = v.z; d[3] = v.w;
            }
            for (int i = (int)tid; i < kTN * (kGD / 4); i += kBlockThreads) {
                const int col = i / (kGD / 4), q = i % (kGD / 4);
                const int nn = nb + col;
                const r3d_u32x4 v = ldw<NT>(B + (size_t)(nn < N ? nn : N - 1) * b_rb + kt + 16 * q);
                uint32_t* d = s_b + (size_t)col * kPitch + 4 * q;
                d[0] = v.x; d[1] = v.y; d[2] = v.z; d[3] = v.w;
            }
            if (tid < (uint32_t)kTM) {
                const int rr = m0 + (int)tid;
                s_sa[tid] = ldg_f32(sa + (size_t)(rr < M ? rr : M - 1) * sa_rb + g);
            }
            group_barrier();

            const float sbv = bf16_to_f32((uint16_t)ldg_u16(sb + (size_t)n_real * sb_rb + g));
            const uint32_t* bp = s_b + bo;
            const float* sp = s_sa + so;
            /* BRILLIANCE (R3D_INTERLEAVE_K): the row tiles are the independent axis. The old
             * order ran one row tile's whole K run before touching the next, so every WMMA
             * waited on the one before it: the built object had 64 WMMAs on two accumulators
             * and a serial chain of 8, i.e. 256 cycles of a 32-cycle instruction with nothing
             * to overlap. Swapping the loops keeps all kTM/16 sub-sums live and interleaves
             * them, so consecutive WMMAs write different registers and the issue can overlap.
             * Costs kTM/16 * 8 more VGPRs; that is the trade this switch exists to measure.
             * (This branch measured 163 VGPR / no spill at R3D_WAVES(4) -- it fits, so it keeps
             * the full interleave. The SB=256 branch below is the one that spilled.) */
            if constexpr (R3D_INTERLEAVE_K) {
                v8int sub[kTM / 16];
                #pragma unroll
                for (int rb = 0; rb < kTM / 16; ++rb) sub[rb] = v8int{ 0, 0, 0, 0, 0, 0, 0, 0 };
                #pragma unroll
                for (int k = 0; k < kGD; k += 4) {
                    const v4int bv = v4int{ (int)bp[k], (int)bp[k + 1], (int)bp[k + 2], (int)bp[k + 3] };
                    #pragma unroll
                    for (int rb = 0; rb < kTM / 16; ++rb) {
                        const uint32_t* ap = s_a + ao[rb];
                        sub[rb] = wmma_i8(v4int{ (int)ap[k], (int)ap[k + 1], (int)ap[k + 2], (int)ap[k + 3] },
                                          bv, sub[rb]);
                    }
                }
                #pragma unroll
                for (int rb = 0; rb < kTM / 16; ++rb) {
                    #pragma unroll
                    for (int g2 = 0; g2 < 8; ++g2) {
                        const float t = (float)sub[rb][g2] * sp[rb * 16 + g2 * 2];
                        acc[rb][g2] = acc[rb][g2] + t * sbv;
                    }
                }
            } else {
                #pragma unroll
                for (int rb = 0; rb < kTM / 16; ++rb) {
                    const uint32_t* ap = s_a + ao[rb];
                    v8int sub = v8int{ 0, 0, 0, 0, 0, 0, 0, 0 };
                    #pragma unroll
                    for (int k = 0; k < kGD; k += 4)
                        sub = wmma_i8(v4int{ (int)ap[k], (int)ap[k + 1], (int)ap[k + 2], (int)ap[k + 3] },
                                      v4int{ (int)bp[k], (int)bp[k + 1], (int)bp[k + 2], (int)bp[k + 3] }, sub);
                    #pragma unroll
                    for (int g2 = 0; g2 < 8; ++g2) {
                        const float t = (float)sub[g2] * sp[rb * 16 + g2 * 2];
                        acc[rb][g2] = acc[rb][g2] + t * sbv;
                    }
                }
            }
            group_barrier();                  // the next group's stage must not race these reads
        }
    } else {
        /* Group 256 at a 128-K LDS tile: the two halves' int32 sub-sums are added (exactly, in
         * int32) before the group's one fold, because the scales are per 256 of K. The sub-sums
         * stay live across the second half's stage -- but R3D_RB_CHUNK of them at a time: all 8
         * (64 VGPRs) on top of acc's 64 spilled 198 VGPRs past the four-waves floor (measured
         * 2026-12-23, .kd). Chunking re-runs the stage per chunk (the A rows are re-read; the B
         * rows are already in s_b for the whole group), and every sub-sum still accumulates its
         * own 256 of K in order before the one fold, so the bits do not move. */
        v8int sub[R3D_RB_CHUNK];
        const uint32_t* bp = s_b + bo;
        for (int g = 0; g < K / SB; ++g) {
            const float sbv = bf16_to_f32((uint16_t)ldg_u16(sb + (size_t)n_real * sb_rb + g));
            const float* sp = s_sa + so;
            for (int c0 = 0; c0 < kTM; c0 += 16 * R3D_RB_CHUNK) {
                for (int h = 0; h < 2; ++h) {
                    const int kt = g * SB + h * 128;

                    /* Stage one 128-K half: as above. */
                    for (int i = (int)tid; i < kTM * (kGD / 4); i += kBlockThreads) {
                        const int row = i / (kGD / 4), q = i % (kGD / 4);
                        const int rr = m0 + row;
                        const r3d_u32x4 v = *(const r3d_u32x4_a4*)(a + (size_t)(rr < M ? rr : M - 1) * a_ld + kt + 16 * q);
                        uint32_t* d = s_a + (size_t)row * kPitch + 4 * q;
                        d[0] = v.x; d[1] = v.y; d[2] = v.z; d[3] = v.w;
                    }
                    for (int i = (int)tid; i < kTN * (kGD / 4); i += kBlockThreads) {
                        const int col = i / (kGD / 4), q = i % (kGD / 4);
                        const int nn = nb + col;
                        const r3d_u32x4 v = ldw<NT>(B + (size_t)(nn < N ? nn : N - 1) * b_rb + kt + 16 * q);
                        uint32_t* d = s_b + (size_t)col * kPitch + 4 * q;
                        d[0] = v.x; d[1] = v.y; d[2] = v.z; d[3] = v.w;
                    }
                    if (h == 0 && tid < (uint32_t)kTM) {
                        const int rr = m0 + (int)tid;
                        s_sa[tid] = ldg_f32(sa + (size_t)(rr < M ? rr : M - 1) * sa_rb + g);
                    }
                    group_barrier();

                    #pragma unroll
                    for (int rb = 0; rb < R3D_RB_CHUNK; ++rb) {
                        if (h == 0) sub[rb] = v8int{ 0, 0, 0, 0, 0, 0, 0, 0 };
                        const uint32_t* ap = s_a + ao[c0 / 16 + rb];
                        #pragma unroll
                        for (int k = 0; k < kGD; k += 4)
                            sub[rb] = wmma_i8(v4int{ (int)ap[k], (int)ap[k + 1], (int)ap[k + 2], (int)ap[k + 3] },
                                              v4int{ (int)bp[k], (int)bp[k + 1], (int)bp[k + 2], (int)bp[k + 3] }, sub[rb]);
                    }
                    group_barrier();              // the next half's stage must not race these reads
                }

                #pragma unroll
                for (int rb = 0; rb < R3D_RB_CHUNK; ++rb) {
                    #pragma unroll
                    for (int g2 = 0; g2 < 8; ++g2) {
                        const float t = (float)sub[rb][g2] * sp[(c0 / 16 + rb) * 16 + g2 * 2];
                        acc[c0 / 16 + rb][g2] = acc[c0 / 16 + rb][g2] + t * sbv;
                    }
                }
                group_barrier();              // the next chunk's s_sa store must not race this fold
            }
        }
    }

    if (n0 >= (uint32_t)N) return;
    #pragma unroll
    for (int rb = 0; rb < kTM / 16; ++rb)
    #pragma unroll
        for (int g2 = 0; g2 < 8; ++g2) {
            const int m = m0 + rb * 16 + g2 * 2 + (int)(lane >> 4);
            if (m < M) Y[(size_t)m * y_ld + n0] = f32_to_bf16(acc[rb][g2]);
        }
}

}  // namespace

/* ==================================================================================================
 * The RadArgs shim. Schema positions: a 0, a_scale 1, b 2, b_scale 3, y 4, a_sum 5, b_ref 6.
 * ================================================================================================== */
extern "C" int r3d_rad_gemm_nt_q_i8a8(const RadArgs* a, RadStream s)
{
    if (!a) return R3D_NO(RAD_E_INVAL);
    const char* dt = r3d_gets(a, "dtype");
    if (!dt || (std::strcmp(dt, "i8a8") != 0 && std::strcmp(dt, "i8a8h") != 0))
        return R3D_NO(RAD_E_DTYPE);
    const long long grp = r3d_geti_or(a, "group", kGroup);
    if (grp != kGroup && grp != 256) return R3D_NO(RAD_E_SHAPE);
    if (grp == 256 && std::strcmp(dt, "i8a8h") != 0) return R3D_NO(RAD_E_DTYPE);

    const RadTensor* A = r3d_opt(a, 0);
    const RadTensor* AS = r3d_opt(a, 1);
    const RadTensor* B = r3d_opt(a, 2);
    const RadTensor* BS = r3d_opt(a, 3);
    const RadTensor* Y = r3d_opt(a, 4);
    const RadTensor* ASUM = r3d_opt(a, 5);
    const RadTensor* BREF = r3d_opt(a, 6);
    if (!r3d_p(A) || !r3d_p(AS) || !r3d_p(B) || !r3d_p(BS) || !r3d_p(Y))
        return R3D_NO(RAD_E_INVAL);
    if (r3d_has(ASUM) || r3d_has(BREF)) return R3D_NO(RAD_E_DTYPE);

    if (!r3d_is_i8(A)) return R3D_NO(RAD_E_DTYPE);
    if (!r3d_is_f32(AS)) return R3D_NO(RAD_E_DTYPE);
    if (B->dtype != RAD_I8) return R3D_NO(RAD_E_DTYPE);
    if (BS->dtype != RAD_BF16) return R3D_NO(RAD_E_DTYPE);
    if (!r3d_is_bf16(Y)) return R3D_NO(RAD_E_DTYPE);

    const long long N = r3d_geti_or(a, "N", 0), K = r3d_geti_or(a, "K", 0);
    if (N < 1 || K < 1) return R3D_NO(RAD_E_SHAPE);
    if (K % grp) return R3D_NO(RAD_E_SHAPE);
    const long long G = K / grp;

    const long long ynel = r3d_numel(Y);
    if (ynel % N) return R3D_NO(RAD_E_SHAPE);
    const long long M = ynel / N;
    if (M < 1 || M > (1 << 24)) return R3D_NO(RAD_E_SHAPE);

    if (r3d_numel(A) < M * K) return R3D_NO(RAD_E_SHAPE);
    if (r3d_numel(AS) < M * G) return R3D_NO(RAD_E_SHAPE);
    if (r3d_numel(B) < N * K) return R3D_NO(RAD_E_SHAPE);
    if (r3d_numel(BS) < N * G) return R3D_NO(RAD_E_SHAPE);

    const long long ap = r3d_row_pitch(A);
    if (ap < K || ap % 4) return R3D_NO(RAD_E_STRIDE);
    const long long asp = M > 1 ? r3d_row_pitch(AS) : G;
    if (asp < G) return R3D_NO(RAD_E_STRIDE);
    if (!r3d_contig(B)) return R3D_NO(RAD_E_STRIDE);
    const long long bp = r3d_row_pitch(B), bsp = r3d_row_pitch(BS);
    if (bp < K || (bp & 15) || bsp < G) return R3D_NO(RAD_E_STRIDE);
    long long yrows = 0;
    const long long yp = r3d_rows_pitch(Y, N, &yrows);
    if (yp < N) return R3D_NO(RAD_E_STRIDE);
    if (!r3d_aligned(r3d_p(A), 4) || !r3d_aligned(r3d_p(B), 16)) return R3D_NO(RAD_E_ALIGN);

    R3dGemmCfg c;
    r3d_cfg_gemm(a, &c);

    const dim3 block(kBlockThreads);
    if (M >= kTM) {
        const dim3 tgrid((unsigned)((N + kTN - 1) / kTN), (unsigned)((M + kTM - 1) / kTM));
#define R3D_I8A8T(NTV, SBV)                                                                       \
    R3D_KLAUNCH((gemm_i8a8_tile_kernel<NTV, SBV>), tgrid, block, (hipStream_t)s,                  \
                (const int8_t*)r3d_p(A), (const float*)r3d_p(AS), (int)asp,                       \
                (const uint8_t*)r3d_p(B), (int)bp, (const uint16_t*)r3d_p(BS), (int)bsp,          \
                (uint16_t*)r3d_wp(Y), (int)M, (int)N, (int)K, (int)ap, (int)yp)
        if (grp == 256) { if (c.nt) R3D_I8A8T(true, 256); else R3D_I8A8T(false, 256); }
        else            { if (c.nt) R3D_I8A8T(true, 128); else R3D_I8A8T(false, 128); }
#undef R3D_I8A8T
        return hipGetLastError() == hipSuccess ? RAD_OK : R3D_NO(RAD_E_DEVICE);
    }
    const int mt = M <= 16 ? 1 : 2;
    const dim3 wblock(kWmmaThreads);
    const dim3 grid((unsigned)((N + kWmmaWaves * kNT * 16 - 1) / (kWmmaWaves * kNT * 16)),
                    (unsigned)((M + mt * 16 - 1) / (mt * 16)));
    /* BRILLIANCE (GEMM_PERWAVE): runtime selection of the per-wave arm. A static const bool
     * read once, and the branch picks between two compile-time instantiations -- a template
     * argument cannot name it, hence R3D_I8A8P rather than threading PW through R3D_I8A8S.
     * Only group==128 and mt==1 take the arm: at SB=256 the eight copies need 32.5 KiB of
     * LDS and would halve block occupancy, and mt==2 is the prefill shape, which the barrier
     * does not bind (tile kernel serves it anyway). */
    static const bool perwave = [] {
        const char* e = std::getenv("BRILLIANCE_GEMM_PERWAVE");
        return e && e[0] && e[0] != '0';
    }();
#define R3D_I8A8(NTV, MTV, SBV)                                                                   \
    R3D_KLAUNCH((gemm_i8a8_wmma_kernel<NTV, MTV, SBV>), grid, wblock, (hipStream_t)s,              \
                (const int8_t*)r3d_p(A), (const float*)r3d_p(AS), (int)asp,                       \
                (const uint8_t*)r3d_p(B), (int)bp, (const uint16_t*)r3d_p(BS), (int)bsp,          \
                (uint16_t*)r3d_wp(Y), (int)M, (int)N, (int)K, (int)ap, (int)yp)
#define R3D_I8A8P(NTV)                                                                            \
    R3D_KLAUNCH((gemm_i8a8_wmma_kernel<NTV, 1, 128, true>), grid, wblock, (hipStream_t)s,          \
                (const int8_t*)r3d_p(A), (const float*)r3d_p(AS), (int)asp,                       \
                (const uint8_t*)r3d_p(B), (int)bp, (const uint16_t*)r3d_p(BS), (int)bsp,          \
                (uint16_t*)r3d_wp(Y), (int)M, (int)N, (int)K, (int)ap, (int)yp)
#define R3D_I8A8S(SBV)                                                                         \
    if (c.nt) { if (mt == 1) R3D_I8A8(true, 1, SBV); else R3D_I8A8(true, 2, SBV); }            \
    else      { if (mt == 1) R3D_I8A8(false, 1, SBV); else R3D_I8A8(false, 2, SBV); }
    if (grp == 256) { R3D_I8A8S(256) }
    else if (perwave && mt == 1) { if (c.nt) R3D_I8A8P(true); else R3D_I8A8P(false); }
    else { R3D_I8A8S(128) }
#undef R3D_I8A8S
#undef R3D_I8A8P
#undef R3D_I8A8
    return hipGetLastError() == hipSuccess ? RAD_OK : R3D_NO(RAD_E_DEVICE);
}

