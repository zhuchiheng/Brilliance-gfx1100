/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Dylan Johnston, keptn42, and the radiance contributors
 * Derived from Dyluhn/radiance-exl3, modified for KTQ. */
// ktqi_moe.hip.h -- the routed-expert GEMMs (moe_ktq_gate_up, moe_ktq_down; include/ktqi_moe_abi.h) over ktqi
// experts on gfx1201's f16 matrix cores, with the trellis decode a template parameter R, a rate policy
// (ktqi_rate.hip.h) -- THE CODEBOOK HOOK: nothing in this file knows a codebook. Included by a codebook's translation
// unit (ktqi_moe_mad.hip), which instantiates it and exports the launch.
//
// LINEAGE. radiance-exl3's exl3r4d MoE library (Dylan Johnston, Apache-2.0; skeleton tcclaviger's libr4d fork), as this
// fork carried it until 9ddc84aa cut it to the dense linear, and as mikoskinen/r9700-exact-serving and
// Dad_Vibes/radiance-ds4.1-vibes (exl3/kernels/exl3r4d) continued it. Kept, function for function, through the device
// code that survived the cut (ktqr4d_common.hip.h): rotate128, the transposed wmma(weight, activation) with decode in
// registers, the 128-point output rotation (had16_lane, had_tiles), EPI 1 (h = f16(silu(gate) * up), and its h_rot
// rotation by down's suh), EPI 2 (bf16 y), WTAB addressing (planes_of: a pointer an expert a plane, two parity
// classes), a workgroup owning one expert's run. moe_pass below is that library's moe_pass in the form the dense
// linear's nt_pass kept (buffer loads, PF stages, MT tiles a workgroup).
//
// WHAT IS DIFFERENT FROM THAT LIBRARY:
//   * the weight is the ktqi record at any rate (R), not an integer-K uK plane with K a template int and three
//     codebooks; the mad-only shortcuts of the dense decode form (DQ: grid indices into the WMMA) are NOT used here,
//     so a codebook is exactly R::decode;
//   * UNITS vs direct LDS run resolution: in prefill (rw != 16), a small kernel (ktqi_moe_units_kernel) turns
//     expert_offset into a table of units once a launch and zeroes unowned rows; in decode (rw == 16), each
//     workgroup resolves its unit directly from expert_offset in LDS without launching ktqi_moe_units_kernel, and
//     blockIdx.y == 0 zeroes unowned rows per column block;
//   * two forms only: DECODE (a pass of <= 16 tokens: one 16-row tile a workgroup, ktqi_moe_prep_kernel rotates rows
//     once per active unit when rot != 0 and down with h_rot = 1 skips prep) and PREFILL (KTQI_MOE_MT tiles a
//     workgroup, rows rotated once by ktqi_moe_prep_kernel). Not ported: the fused gate_up_down, prep_gu / a_rot,
//     the _mod4 (four-class) builds, the staged / stream K loops, the persistent (WGB / WGQ / PDN) launches, classes
//     of different width.
//
// THE ARITHMETIC of a row is the dense linear's (ktqi_nt.hip.h nt_pass): the same rotate128, the same decode, one
// WMMA a 16 k in ascending order from zero, epilogue_block. gate_up: EPI 1 (MATS 2); down: EPI 2 with EPIC.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <stdlib.h>

#include "ktqr4d_common.hip.h"
#include "ktqi_rate.hip.h"
#include "ktqi_a8q.hip.h"
#include "ktqi_moe_dev.h"
#include "ktqi_chain.hip.h"

#ifndef KTQR4D_NT
#define KTQR4D_NT 1
#endif

static_assert(sizeof(KtqiMoe) <= RAD_CHAIN_KARG_OFF, "KtqiMoe must fit before RAD_CHAIN_KARG_OFF");
static_assert(sizeof(KtqiMoe) <= 512, "KtqiMoe + implicit kernargs must fit in 768 B AQL slot");

#ifndef KTQI_MOE_NPW     // column tiles a wave: gate_up 16 waves a workgroup (two matrices), down 4
#define KTQI_MOE_NPW 2
#endif
#ifndef KTQI_MOE_PF      // load stages of the K loop
#define KTQI_MOE_PF 2
#endif
#ifndef KTQI_MOE_DOT_ROWS
#define KTQI_MOE_DOT_ROWS 2
#endif
#define KTQI_MOE_KCTR_N 4096

extern "C" unsigned* ktqi_kctr_for_shared(void* stream, const void* key);

typedef __attribute__((address_space(1))) const int32_t* gi32;

/* Map routed slot index f to token index f / top_k via precomputed reciprocal inv_k (0 when top_k == 1). */
static __device__ __forceinline__ uint32_t moe_slot_token(uint32_t f, uint32_t inv_k) {
  return inv_k ? __umulhi(f, inv_k) : f;
}

/* Resolve workgroup unit u directly from off[0 .. ne] using extern LDS (NWAVES + 4 ints).
 * Every workgroup hits the same uniform barriers before returning false for u >= total_units
 * and after reading s_sel so faster waves cannot overwrite LDS before slower waves read s_sel. */
template <int NTH>
static __device__ __forceinline__ bool ktqi_moe_find_unit_raw(const int32_t* off_raw, int ne, int T, int rw,
                                                               int max_units, int u, float* lds, int& e_out,
                                                               int& rc_out, int& r1_out) {
  static_assert(NTH % WAVE32 == 0, "NTH must be a multiple of WAVE32");
  constexpr int NWAVES = NTH / WAVE32;
  const int tid = (int)threadIdx.x;
  const int lane = tid % WAVE32;
  const int wave = __builtin_amdgcn_readfirstlane(tid / WAVE32);
  const gi32 off_ptr = (gi32)ktqi_uniform_ptr(off_raw);
  const int C = (ne + NTH - 1) / NTH;
  const int e0 = tid * C;
  int sum = 0;
  int prev_o = (e0 < ne) ? min(max(off_ptr[e0], 0), T) : 0;
  for (int i = 0; i < C; i++) {
    const int e = e0 + i;
    if (e >= ne) break;
    const int o1 = min(max(off_ptr[e + 1], prev_o), T);
    const int len = o1 - prev_o;
    if (len > 0) sum += (len + rw - 1) / rw;
    prev_o = o1;
  }
  const int inc = ktqi_wave_prefix_i32(sum, lane);
  int* s_wave = (int*)lds;
  int* s_sel = s_wave + NWAVES;
  if (lane == WAVE32 - 1) s_wave[wave] = inc;
  lds_barrier();
  int wbase = 0;
  int total_units = 0;
#pragma unroll
  for (int w = 0; w < NWAVES; w++) {
    const int sw = s_wave[w];
    total_units += sw;
    if (w < wave) wbase += sw;
  }
  total_units = __builtin_amdgcn_readfirstlane(min(total_units, max_units));
  const int my_start = wbase + inc - sum;
  if (u < total_units && u >= my_start && u < my_start + sum) {
    int rem = u - my_start;
    int prev = min(max(off_ptr[e0], 0), T);
    for (int i = 0; i < C; i++) {
      const int e = e0 + i;
      if (e >= ne) break;
      const int o1 = min(max(off_ptr[e + 1], prev), T);
      const int len = o1 - prev;
      const int cnt = len > 0 ? (len + rw - 1) / rw : 0;
      if (rem < cnt) {
        const int rc = prev + rem * rw;
        s_sel[0] = e;
        s_sel[1] = rc;
        s_sel[2] = min(rc + rw, o1);
        break;
      }
      rem -= cnt;
      prev = o1;
    }
  }
  lds_barrier();
  if (u >= total_units) return false;
  e_out = __builtin_amdgcn_readfirstlane(s_sel[0]);
  rc_out = __builtin_amdgcn_readfirstlane(s_sel[1]);
  r1_out = __builtin_amdgcn_readfirstlane(s_sel[2]);
  lds_barrier();
  return true;
}

template <int NTH>
static __device__ __forceinline__ bool ktqi_moe_find_unit(const Ktqr4dGemm& p, int rw, int max_units, int u,
                                                           float* lds, int& e_out, int& rc_out, int& r1_out) {
  return ktqi_moe_find_unit_raw<NTH>(p.off, p.n_expert, p.T, rw, max_units, u, lds, e_out, rc_out, r1_out);
}

/* Zero trailing unowned rows [offN, T) for column block cb on blockIdx.y == 0;
 * rows [0, off0) belong to an earlier cohort and are left untouched. */
template <int NTH>
static __device__ __forceinline__ void ktqi_moe_zero_unowned_raw(const int32_t* off_raw, int ne, int T, void* y_raw,
                                                                  int64_t y_pitch, int cb) {
  constexpr int NWAVES = NTH / WAVE32;
  const gi32 off_ptr = (gi32)ktqi_uniform_ptr(off_raw);
  const int off0 = min(max(__builtin_amdgcn_readfirstlane(off_ptr[0]), 0), T);
  const int offN = min(max(__builtin_amdgcn_readfirstlane(off_ptr[ne]), off0), T);
  const int tid = (int)threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid / WAVE32);
  const int lane = tid % WAVE32;
  unsigned short* ybase = (unsigned short*)ktqi_uniform_ptr(y_raw) + (size_t)cb * 128;
  const size_t yp = (size_t)y_pitch;
  for (int r = offN + wave; r < T; r += NWAVES)
    *(v2u*)(ybase + (size_t)r * yp + 4 * lane) = (v2u)(0u);
}

template <int NTH>
static __device__ __forceinline__ void ktqi_moe_zero_unowned(const Ktqr4dGemm& p, int cb) {
  ktqi_moe_zero_unowned_raw<NTH>(p.off, p.n_expert, p.T, p.y, p.y_pitch, cb);
}

#ifdef KTQI_MOE_SHARED_IMPL
// ----------------------------------------------------------------------------- the unit table, and the zero rows
// Workgroup 0: units from expert_offset -- each thread counts its experts' units, an LDS prefix gives its first slot,
// it writes them. Workgroups 1..: trailing rows [off[n_expert], T) zeroed (rows < off[0] belong to an earlier cohort
// and are left untouched; a dropped row inside a run is the GEMM epilogue's, live = false).
static __device__ __forceinline__ void ktqi_moe_units_body(const KtqiMoe& q) {
  const Ktqr4dGemm& p = q.q.g;
  const int tid = (int)threadIdx.x;
  const int ne = p.n_expert, rw = q.rw;
  if (blockIdx.x > 0) {
    if (ktqi_moe_acc_gather(&q)) {
      if (ktqi_moe_acc_zero(&q)) {
        const size_t total4 = ((size_t)ktqi_moe_M_tok(&q) * (size_t)p.y_cols) >> 2;
        const size_t idx4 = ((size_t)blockIdx.x - 1u) * 256u + (size_t)tid;
        if (idx4 < total4) ((v4u*)ktqi_uniform_ptr(ktqi_moe_acc_i32(&q)))[idx4] = (v4u)(0u);
      }
      return;
    }
    const int row = ((int)blockIdx.x - 1) * 8 + tid / WAVE32, l = tid % WAVE32;
    if (row >= p.T) return;
    const int o0 = max(0, min(p.off[0], p.T)), o1 = max(o0, min(p.off[ne], p.T));
    if (row < o0) return;
    if (row < o1) return;
    unsigned short* yr = (unsigned short*)p.y + (size_t)row * p.y_pitch;
    for (int c = 0; c < p.y_cols; c += 128) *(v2u*)(yr + c + 4 * l) = (v2u)(0u);
    return;
  }
  if (ktqi_moe_acc_zero(&q) && tid == 0) *(unsigned*)ktqi_uniform_ptr(ktqi_moe_ovf(&q)) = 0u;
  const int C = (ne + 255) / 256;
  int sum = 0;
  for (int i = 0; i < C; i++) {
    const int e = tid * C + i;
    if (e < ne) {
      const int o = max(0, min(p.off[e], p.T));
      const int o1 = max(o, min(p.off[e + 1], p.T));
      const int len = o1 - o;
      if (len > 0) sum += (len + rw - 1) / rw;
    }
  }
  const int lane = tid % WAVE32;
  const int wave = tid / WAVE32;
  const int inc = ktqi_wave_prefix_i32(sum, lane);
  __shared__ int s_wave[8];
  if (lane == WAVE32 - 1) s_wave[wave] = inc;
  __syncthreads();
  int wbase = 0;
#pragma unroll
  for (int w = 0; w < 8; w++) wbase += w < wave ? s_wave[w] : 0;
  int base = wbase + inc - sum;
  if (tid == 255) q.units[0] = min(base + sum, q.max_units);
  for (int i = 0; i < C; i++) {
    const int e = tid * C + i;
    if (e >= ne) break;
    const int o = max(0, min(p.off[e], p.T));
    const int o1 = max(o, min(p.off[e + 1], p.T));
    for (int r = o; r < o1; r += rw) {
      if (base >= q.max_units) break;   // a malformed offset table: never past the scratch
      int* u = q.units + KTQI_MOE_UNIT_HEAD + 4 * base;
      u[0] = e;
      u[1] = r;
      u[2] = min(r + rw, o1);
      u[3] = 0;
      base++;
    }
  }
}

template <class CH = R4dUnchained>
__global__ void __launch_bounds__(256) ktqi_moe_units_kernel(KtqiMoe q) {
  if constexpr (CH::on) r4d_chain_wait();
  ktqi_moe_units_body(q);
  if constexpr (CH::on) r4d_chain_done();
}
#endif

/* The input rotation of a unit's rows (executed by ktqi_moe_prep_kernel). */
template <int MATS, bool TOK_X = (MATS == 2)>
static __device__ __forceinline__ void moe_rotate(const Ktqr4dGemm& p, const Planes& w, int rc, int nrows, int wave,
                                                  int nwaves, int lane, uint32_t inv_k) {
  constexpr int NB = 4;
  typedef const __attribute__((address_space(1))) v2u* gv2;
  const int blocks = w.cols / 128, per_row = MATS * blocks, tasks = nrows * per_row;
  const gu8 xb = (gu8)ktqi_uniform_ptr(p.x);
  const gi32 sorted = (gi32)ktqi_uniform_ptr(p.sorted);
  _Float16* xo = (_Float16*)ktqi_uniform_ptr(p.xr);
  for (int t0 = wave; t0 < tasks; t0 += NB * nwaves) {
    int bi[NB], bm[NB], bk[NB], bt[NB];
    v2u bx[NB], bs[NB];
#pragma unroll
    for (int b = 0; b < NB; b++) {
      const int t1 = t0 + b * nwaves, tsk = t1 < tasks ? t1 : t0;
      bi[b] = tsk / per_row;
      const int rem = tsk - bi[b] * per_row;
      bm[b] = rem / blocks;
      bk[b] = rem - bm[b] * blocks;
      bt[b] = sorted[rc + bi[b]];
    }
#pragma unroll
    for (int b = 0; b < NB; b++) {
      const int xrow = bt[b] >= 0
          ? (TOK_X ? (int)min(moe_slot_token((uint32_t)bt[b], inv_k), (uint32_t)(p.n_tok - 1)) : rc + bi[b])
          : 0;
      bx[b] = *(gv2)(xb + ((size_t)xrow * p.x_pitch + bk[b] * 128 + 4 * lane) * 2);
      bs[b] = *(gv2)((gu8)(const unsigned char*)(bm[b] ? w.suh1 : w.suh) + (size_t)(bk[b] * 128 + 4 * lane) * 2);
    }
#pragma unroll
    for (int b = 0; b < NB; b++)
      if (t0 + b * nwaves < tasks) {   // wave-uniform
        const v2u o = bt[b] >= 0 ? rotate128_math(bx[b], bs[b], p.x_bf16 == 0, lane) : (v2u)(0u);
        *(v2u*)(xo + (size_t)(rc + bi[b]) * p.xr_pitch + bm[b] * w.cols + bk[b] * 128 + 4 * lane) = o;
      }
  }
}

#ifdef KTQI_MOE_SHARED_IMPL
/* One workgroup a unit: quantises runs to a8g128 (xb, sa, bias) for dot_run and/or (aq, sa) for i8 WMMA,
 * and rotates longer runs into f16 p.xr when ROT is true in dot/f16 modes. */
template <int MATS, bool TOK_X, bool ROT, bool DIRECT, bool CAN_DOT, bool USE_I8>
static __device__ __forceinline__ void ktqi_moe_prep_body(const KtqiMoe& q, float* lds) {
  const Ktqr4dGemm& p = q.q.g;
  const int u = (int)blockIdx.x;
  int e = 0, rc = 0, r1 = 0;
  if constexpr (DIRECT) {
    if (!ktqi_moe_find_unit<256>(p, q.rw, q.max_units, u, lds, e, rc, r1)) return;
  } else {
    if (u >= __builtin_amdgcn_readfirstlane(q.units[0])) return;
    const int* un = q.units + KTQI_MOE_UNIT_HEAD + 4 * u;
    e = __builtin_amdgcn_readfirstlane(un[0]);
    rc = __builtin_amdgcn_readfirstlane(un[1]);
    r1 = __builtin_amdgcn_readfirstlane(un[2]);
  }
  const int nrows = r1 - rc;
  if (nrows <= 0) return;
  const Planes w = planes_of(p, e);
  const int lane = (int)threadIdx.x % WAVE32;
  const int wave = __builtin_amdgcn_readfirstlane((int)threadIdx.x / WAVE32);
  const bool do_dot = CAN_DOT && (nrows <= KTQI_MOE_DOT_ROWS);
  if (do_dot || USE_I8) {
    typedef const __attribute__((address_space(1))) v2u* gv2;
    const int K = w.cols, nkb = K / 128;
    const size_t RB = (size_t)(CAN_DOT ? KTQI_MAD_ROW_BYTES(K) : KTQI_A8_ROW_BYTES(K));
    const gu8 xb = (gu8)ktqi_uniform_ptr(p.x);
    const gi32 sorted = (gi32)ktqi_uniform_ptr(p.sorted);
    unsigned char* const xr_base = (unsigned char*)ktqi_uniform_ptr(p.xr);
    if constexpr (USE_I8 && ROT && MATS == 2) {
      if (!do_dot) {
        if (nrows >= 8) {
          /* Fused gate+up I8 prefill prep: wave-per-row with next-block prefetch. */
          for (int bi = wave; bi < nrows; bi += 256 / WAVE32) {
            const int row = rc + bi;
            const int bt = __builtin_amdgcn_readfirstlane(sorted[row]);
            unsigned char* const rb0 = xr_base + (size_t)row * q.xr_stride;
            unsigned char* const rb1 = rb0 + RB;
            if (bt < 0) {
              for (int kb = 0; kb < nkb; kb++) {
                *(unsigned*)(rb0 + (size_t)(kb * 128 + 4 * lane)) = 0u;
                *(unsigned*)(rb1 + (size_t)(kb * 128 + 4 * lane)) = 0u;
                if (lane == 0) {
                  ((float*)(rb0 + (size_t)K))[kb] = 0.0f;
                  ((float*)(rb1 + (size_t)K))[kb] = 0.0f;
                }
              }
              continue;
            }
            const int xrow = TOK_X ? (int)min(moe_slot_token((uint32_t)bt, q.inv_k), (uint32_t)(p.n_tok - 1)) : row;
            const gu8 xrow_p = xb + (size_t)xrow * p.x_pitch * 2;
            v2u xv = *(gv2)(xrow_p + (size_t)(4 * lane) * 2);
            for (int kb = 0; kb < nkb; kb++) {
              const v2u xv_cur = xv;
              if (kb + 1 < nkb) xv = *(gv2)(xrow_p + (size_t)((kb + 1) * 128 + 4 * lane) * 2);
              const v2u sv0 = *(gv2)((gu8)(const unsigned char*)w.suh + (size_t)(kb * 128 + 4 * lane) * 2);
              const v2u sv1 = *(gv2)((gu8)(const unsigned char*)w.suh1 + (size_t)(kb * 128 + 4 * lane) * 2);
              const v2u v0 = rotate128_math(xv_cur, sv0, p.x_bf16 == 0, lane);
              const float m0 = wave_max(amax4(v0));
              *(unsigned*)(rb0 + (size_t)(kb * 128 + 4 * lane)) = quant4(v0, ktqi_a8_inv(m0));
              if (lane == 0) ((float*)(rb0 + (size_t)K))[kb] = ktqi_a8_scale(m0);
              const v2u v1 = rotate128_math(xv_cur, sv1, p.x_bf16 == 0, lane);
              const float m1 = wave_max(amax4(v1));
              *(unsigned*)(rb1 + (size_t)(kb * 128 + 4 * lane)) = quant4(v1, ktqi_a8_inv(m1));
              if (lane == 0) ((float*)(rb1 + (size_t)K))[kb] = ktqi_a8_scale(m1);
            }
          }
        } else {
          /* Small-nrows fused gate+up I8 prep: distribute nrows * nkb across all 8 waves. */
          const int ftasks = nrows * nkb;
          for (int t = wave; t < ftasks; t += 256 / WAVE32) {
            const int bi = t / nkb;
            const int kb = t - bi * nkb;
            const int row = rc + bi;
            const int bt = __builtin_amdgcn_readfirstlane(sorted[row]);
            unsigned char* const rb0 = xr_base + (size_t)row * q.xr_stride;
            unsigned char* const rb1 = rb0 + RB;
            if (bt < 0) {
              *(unsigned*)(rb0 + (size_t)(kb * 128 + 4 * lane)) = 0u;
              *(unsigned*)(rb1 + (size_t)(kb * 128 + 4 * lane)) = 0u;
              if (lane == 0) {
                ((float*)(rb0 + (size_t)K))[kb] = 0.0f;
                ((float*)(rb1 + (size_t)K))[kb] = 0.0f;
              }
              continue;
            }
            const int xrow = TOK_X ? (int)min(moe_slot_token((uint32_t)bt, q.inv_k), (uint32_t)(p.n_tok - 1)) : row;
            const v2u xv = *(gv2)(xb + ((size_t)xrow * p.x_pitch + kb * 128 + 4 * lane) * 2);
            const v2u sv0 = *(gv2)((gu8)(const unsigned char*)w.suh + (size_t)(kb * 128 + 4 * lane) * 2);
            const v2u sv1 = *(gv2)((gu8)(const unsigned char*)w.suh1 + (size_t)(kb * 128 + 4 * lane) * 2);
            const v2u v0 = rotate128_math(xv, sv0, p.x_bf16 == 0, lane);
            const float m0 = wave_max(amax4(v0));
            *(unsigned*)(rb0 + (size_t)(kb * 128 + 4 * lane)) = quant4(v0, ktqi_a8_inv(m0));
            if (lane == 0) ((float*)(rb0 + (size_t)K))[kb] = ktqi_a8_scale(m0);
            const v2u v1 = rotate128_math(xv, sv1, p.x_bf16 == 0, lane);
            const float m1 = wave_max(amax4(v1));
            *(unsigned*)(rb1 + (size_t)(kb * 128 + 4 * lane)) = quant4(v1, ktqi_a8_inv(m1));
            if (lane == 0) ((float*)(rb1 + (size_t)K))[kb] = ktqi_a8_scale(m1);
          }
        }
        return;
      }
    }
    const int per_row = MATS * nkb, tasks = nrows * per_row;
    for (int t = wave; t < tasks; t += 256 / WAVE32) {
      const int bi = t / per_row;
      const int rem = t - bi * per_row;
      const int bm = rem / nkb;
      const int kb = rem - bm * nkb;
      const int row = rc + bi;
      const int bt = __builtin_amdgcn_readfirstlane(sorted[row]);
      unsigned char* const rb = xr_base + (size_t)row * q.xr_stride + (size_t)bm * RB;
      if (bt < 0) {
        if (do_dot) {
          *(v4u*)(rb + (size_t)(kb * 128 + 4 * lane) * 4) = (v4u)(0u);
          if (lane == 0) ((float*)(rb + (size_t)4 * K))[kb] = 0.0f;
          if (lane < 2) ((int*)(rb + (size_t)4 * K + (size_t)4 * nkb))[2 * kb + lane] = 0;
        } else {
          *(unsigned*)(rb + (size_t)(kb * 128 + 4 * lane)) = 0u;
          if (lane == 0) ((float*)(rb + (size_t)K))[kb] = 0.0f;
        }
        continue;
      }
      v2u v;
      if constexpr (ROT) {
        const int xrow = TOK_X ? (int)min(moe_slot_token((uint32_t)bt, q.inv_k), (uint32_t)(p.n_tok - 1)) : row;
        const v2u xv = *(gv2)(xb + ((size_t)xrow * p.x_pitch + kb * 128 + 4 * lane) * 2);
        const v2u sv = *(gv2)((gu8)(const unsigned char*)(bm ? w.suh1 : w.suh) + (size_t)(kb * 128 + 4 * lane) * 2);
        v = rotate128_math(xv, sv, p.x_bf16 == 0, lane);
      } else {
        v = *(gv2)(xb + ((size_t)row * p.x_pitch + kb * 128 + 4 * lane) * 2);
      }
      const float m = wave_max(amax4(v));
      const float inv = ktqi_a8_inv(m), sc = ktqi_a8_scale(m);
      const unsigned q4 = quant4(v, inv);
      if (do_dot) {
        v4u o;
#pragma unroll
        for (int f = 0; f < 4; f++) o[f] = ((q4 >> (8 * f)) & 0xFFu) * 0x01010101u;
        *(v4u*)(rb + (size_t)(kb * 128 + 4 * lane) * 4) = o;
        const int s4 = ktqi_mad_half_sum_i32(
            __builtin_amdgcn_sudot4(true, (int)q4, true, 0x01010101, 0, false));
        if (lane == 0) ((float*)(rb + (size_t)4 * K))[kb] = sc;
        if (lane < 2) ((int*)(rb + (size_t)4 * K + (size_t)4 * nkb))[2 * kb + lane] = 126 * s4;
      } else {
        *(unsigned*)(rb + (size_t)(kb * 128 + 4 * lane)) = q4;
        if (lane == 0) ((float*)(rb + (size_t)K))[kb] = sc;
      }
    }
    return;
  }
  if constexpr (ROT) {
    moe_rotate<MATS, TOK_X>(p, w, rc, nrows, wave, 256 / WAVE32, lane, q.inv_k);
  }
}

template <int MATS, bool TOK_X, bool ROT, bool DIRECT, bool CAN_DOT, bool USE_I8, class CH = R4dUnchained>
__global__ void __launch_bounds__(256) ktqi_moe_prep_kernel(KtqiMoe q) {
  if constexpr (CH::on) r4d_chain_wait();
  extern __shared__ float lds[];
  ktqi_moe_prep_body<MATS, TOK_X, ROT, DIRECT, CAN_DOT, USE_I8>(q, lds);
  if constexpr (CH::on) r4d_chain_done();
}
#else
extern "C" int ktqi_moe_units_prep_go(const KtqiMoe* a, void* stream);
#endif

#ifdef KTQI_MOE_SHARED_IMPL
template <bool ROT, bool DIRECT, bool CAN_DOT, bool USE_I8, class CH>
static const void* moe_prep_fn_ch(bool gate_up, bool up) {
  if (gate_up) return (const void*)ktqi_moe_prep_kernel<2, true, ROT, DIRECT, CAN_DOT, USE_I8, CH>;
  if (up) return (const void*)ktqi_moe_prep_kernel<1, true, ROT, DIRECT, CAN_DOT, USE_I8, CH>;
  return (const void*)ktqi_moe_prep_kernel<1, false, ROT, DIRECT, CAN_DOT, USE_I8, CH>;
}

template <bool ROT, bool DIRECT, bool CAN_DOT, bool USE_I8>
static const void* moe_prep_fn(bool gate_up, bool up, bool chain) {
  return chain ? moe_prep_fn_ch<ROT, DIRECT, CAN_DOT, USE_I8, r4dchain>(gate_up, up)
               : moe_prep_fn_ch<ROT, DIRECT, CAN_DOT, USE_I8, R4dUnchained>(gate_up, up);
}

template <bool DIRECT>
static const void* moe_prep_pick(bool gate_up, bool up, bool rot, bool can_dot, bool use_i8, bool chain) {
  if (can_dot && use_i8)
    return rot ? moe_prep_fn<true, DIRECT, true, true>(gate_up, up, chain)
               : moe_prep_fn<false, DIRECT, true, true>(gate_up, up, chain);
  if (can_dot)
    return rot ? moe_prep_fn<true, DIRECT, true, false>(gate_up, up, chain)
               : moe_prep_fn<false, DIRECT, true, false>(gate_up, up, chain);
  if (use_i8)
    return rot ? moe_prep_fn<true, DIRECT, false, true>(gate_up, up, chain)
               : moe_prep_fn<false, DIRECT, false, true>(gate_up, up, chain);
  return moe_prep_fn<true, DIRECT, false, false>(gate_up, up, chain);
}

extern "C" int ktqi_moe_units_prep_go(const KtqiMoe* a, void* stream) {
  const Ktqr4dGemm& g = a->q.g;
  const bool gate_up = a->gate_up != 0, up = a->up != 0, decode = a->rw == 16, rot = a->rot != 0;
  const bool can_dot = a->moe_mode == KTQI_MOE_MODE_AUTO || a->moe_mode == KTQI_MOE_MODE_DOT;
  const bool use_i8 = a->moe_mode == KTQI_MOE_MODE_AUTO || a->moe_mode == KTQI_MOE_MODE_I8;
  const bool acc_gather = ktqi_moe_acc_gather(a);
  const bool skip_prep =
      (!rot && a->h_a8 != 0 && (a->moe_mode == KTQI_MOE_MODE_AUTO || a->moe_mode == KTQI_MOE_MODE_I8)) ||
      (decode && (gate_up || up) && a->moe_mode == KTQI_MOE_MODE_F16);
  const bool need_prep = !skip_prep && (can_dot || use_i8 || rot);
  const bool use_chain = a->chain != 0 && (((int64_t)g.T + g.top_k - 1) / g.top_k <= KTQI_CHAIN_MAX_M);
  if (decode && !need_prep && !acc_gather) return RAD_OK;
  KtqiMoe q = *a;
  void* args[] = {&q};
  const hipStream_t st = (hipStream_t)stream;
  if (!decode || acc_gather) {
    const void* uf = use_chain ? (const void*)ktqi_moe_units_kernel<r4dchain>
                               : (const void*)ktqi_moe_units_kernel<R4dUnchained>;
    const unsigned zero_wgs = acc_gather
        ? (ktqi_moe_acc_zero(a)
               ? (unsigned)((((size_t)ktqi_moe_M_tok(a) * (size_t)g.y_cols) / 4u + 255u) / 256u)
               : 0u)
        : (unsigned)((g.T + 7) / 8);
    if (hipLaunchKernel(uf, dim3(1u + zero_wgs), dim3(256), args, 0, st) != hipSuccess) return RAD_E_DEVICE;
  }
  if (need_prep) {
    const void* pf = decode ? moe_prep_pick<true>(gate_up, up, rot, can_dot, use_i8, use_chain)
                            : moe_prep_pick<false>(gate_up, up, rot, can_dot, use_i8, use_chain);
    const size_t smem = decode ? (size_t)(256 / WAVE32 + 4) * sizeof(int) : 0u;
    const unsigned prep_wgs = ktqi_cliff_rows((unsigned)a->max_units, 1u, 8u);
    if (hipLaunchKernel(pf, dim3(prep_wgs), dim3(256), args, smem, st) != hipSuccess) return RAD_E_DEVICE;
  }
  return RAD_OK;
}

/* Finalize deterministic int32 fixed-point accumulator (moe_ktq_down_gather):
 * 1 block of 256 threads per token row. Reads acc_i32[tok, 8*q..+7], replays any sparse
 * overflow entries when *ovf_cnt > 0, adds optional shared expert (sh * gate), writes optional
 * BF16 y, and fuses optional HyperConn hc_write (hc_h[s] += inj[s] * y) directly from registers. */
static __device__ __forceinline__ float dng_bf2f(uint16_t b) {
  return __builtin_bit_cast(float, (unsigned)b << 16);
}
static __device__ __forceinline__ uint16_t dng_f2bf_fast(float f) {
  return f32_to_bf16(f);
}

__global__ void __launch_bounds__(256) ktqi_moe_acc_finalize_kernel(KtqiMoeFinalize f) {
  const int tok = (int)blockIdx.x;
  if (tok >= f.M) return;
  const int tid = (int)threadIdx.x;
  __shared__ float s_inj[8];
  if (f.hc > 0 && f.inj && tid < f.hc)
    s_inj[tid] = dng_bf2f(f.inj[(size_t)tok * (size_t)f.inj_pitch + tid]);
  if (f.hc > 0 && f.inj) __syncthreads();

  const unsigned raw_ovf = __builtin_amdgcn_readfirstlane(*(const unsigned*)ktqi_uniform_ptr(f.ovf));
  const unsigned n_ovf = raw_ovf < KTQI_MOE_OVF_MAX ? raw_ovf : KTQI_MOE_OVF_MAX;
  const KtqiMoeOvf* const ovf_buf = (const KtqiMoeOvf*)((const unsigned char*)ktqi_uniform_ptr(f.ovf) + KTQI_MOE_OVF_HDR_BYTES);

  float gate = 0.0f;
  const uint16_t* sh_row = nullptr;
  if (f.sh && f.sg) {
    sh_row = f.sh + (size_t)tok * (size_t)f.sh_pitch;
    const float g0 = dng_bf2f(f.sg[(size_t)tok * (size_t)f.sg_pitch]);
    gate = f.sig ? (1.0f / (1.0f + expf(-g0))) : g0;
  }
  const int32_t* const acc_row = (const int32_t*)ktqi_uniform_ptr(f.acc_i32) + (size_t)tok * (size_t)f.N;
  uint16_t* const y_row = f.y ? (f.y + (size_t)tok * (size_t)f.y_pitch) : nullptr;
  uint16_t* const h_row = (f.hc > 0 && f.inj && f.hc_h) ? (f.hc_h + (size_t)tok * (size_t)f.hc_pitch) : nullptr;

  const int wpr = f.N >> 3;
  for (int q = tid; q < wpr; q += 256) {
    const int c0 = q << 3;
    const int4 a0 = *(const int4*)(acc_row + c0);
    const int4 a1 = *(const int4*)(acc_row + c0 + 4);
    float yv[8] = {
      (float)a0.x * KTQI_MOE_ACC_INV_SCALE, (float)a0.y * KTQI_MOE_ACC_INV_SCALE,
      (float)a0.z * KTQI_MOE_ACC_INV_SCALE, (float)a0.w * KTQI_MOE_ACC_INV_SCALE,
      (float)a1.x * KTQI_MOE_ACC_INV_SCALE, (float)a1.y * KTQI_MOE_ACC_INV_SCALE,
      (float)a1.z * KTQI_MOE_ACC_INV_SCALE, (float)a1.w * KTQI_MOE_ACC_INV_SCALE,
    };
    if (n_ovf > 0u) {
      double ovf_sum[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
      for (unsigned oi = 0u; oi < n_ovf; ++oi) {
        if (ovf_buf[oi].tok == tok) {
          const int dc = ovf_buf[oi].col - c0;
          if ((unsigned)dc < 8u) ovf_sum[dc] += (double)ovf_buf[oi].val;
        }
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) yv[e] = (float)((double)yv[e] + ovf_sum[e]);
    }
    uint16_t yb[8];
    if (sh_row) {
      const v4u sp = *(const v4u*)(sh_row + c0);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const uint16_t s0 = (uint16_t)(sp[e] & 0xFFFFu);
        const uint16_t s1 = (uint16_t)(sp[e] >> 16);
        const uint16_t p0 = dng_f2bf_fast(dng_bf2f(s0) * gate);
        const uint16_t p1 = dng_f2bf_fast(dng_bf2f(s1) * gate);
        const uint16_t g0 = dng_f2bf_fast(yv[2 * e]);
        const uint16_t g1 = dng_f2bf_fast(yv[2 * e + 1]);
        yb[2 * e]     = dng_f2bf_fast(dng_bf2f(p0) + dng_bf2f(g0));
        yb[2 * e + 1] = dng_f2bf_fast(dng_bf2f(p1) + dng_bf2f(g1));
      }
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) yb[e] = dng_f2bf_fast(yv[e]);
    }
    v4u ypk;
#pragma unroll
    for (int e = 0; e < 4; ++e) ypk[e] = (unsigned)yb[2 * e] | ((unsigned)yb[2 * e + 1] << 16);
    if (y_row) *(v4u*)(y_row + c0) = ypk;
    if (h_row) {
      float yf[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) yf[e] = dng_bf2f(yb[e]);
      for (int s = 0; s < f.hc; ++s) {
        const float p_inj = s_inj[s];
        uint16_t* const hs = h_row + (size_t)s * (size_t)f.N + c0;
        const v4u hp = *(const v4u*)hs;
        v4u ho;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float h0 = dng_bf2f((uint16_t)(hp[e] & 0xFFFFu));
          const float h1 = dng_bf2f((uint16_t)(hp[e] >> 16));
          const uint16_t o0 = dng_f2bf_fast(h0 + p_inj * yf[2 * e]);
          const uint16_t o1 = dng_f2bf_fast(h1 + p_inj * yf[2 * e + 1]);
          ho[e] = (unsigned)o0 | ((unsigned)o1 << 16);
        }
        *(v4u*)hs = ho;
      }
    }
  }
}

extern "C" int ktqi_launch_moe_finalize(const KtqiMoeFinalize* f, void* stream) {
  if (!f || f->M < 1 || f->N < 128 || (f->N % 128) != 0) return RAD_E_SHAPE;
  KtqiMoeFinalize q = *f;
  void* args[] = {&q};
  const unsigned gx = ktqi_cliff_rows((unsigned)f->M, 1u, 8u);
  if (hipLaunchKernel((const void*)ktqi_moe_acc_finalize_kernel, dim3(gx), dim3(256), args, 0,
                      (hipStream_t)stream) != hipSuccess)
    return RAD_E_DEVICE;
  return RAD_OK;
}
#endif

// ----------------------------------------------------------------------------- one unit x one 128-column block
// The workgroup: 8 MATS / NPW waves, wave c holding local tiles c NPW .. c NPW + NPW - 1 of the block's 8 MATS (gate's
// 8, then up's 8); MT 16-row tiles of the unit's rows [rc, r1).
template <class R, int NPW, int MATS, int MT, bool TOK_X = (MATS == 2), bool RELU2 = false, bool KS = false>
static __device__ __forceinline__ void moe_pass(const Ktqr4dGemm& p, const Planes& w, int cb, int rc, int r1, float* lds,
                                                int m, bool rot_in, uint32_t inv_k = 0u, int unit_id = 0, int ksn = 1,
                                                float* kpart = nullptr, unsigned* kctr = nullptr, int z_slice = -1) {
  static_assert(!KS || MT == 1, "moe_pass K-split is decode (MT=1) only");
  constexpr int NW = R::NW;
  const int WORDS = R::words(m);
  constexpr bool FUSE_ROT = (MT == 1 && TOK_X);
  static_assert(!FUSE_ROT || NPW == 2, "FUSE_ROT assumes 4 waves/matrix (NPW == 2)");
  constexpr int PF = (MT == 1) ? 3 : KTQI_MOE_PF;
  const int tid = (int)threadIdx.x, lane = tid % WAVE32;
  const int wave = __builtin_amdgcn_readfirstlane(tid / WAVE32);
  const int col_local = wave;
  const int h = lane >> 4, nl = lane & 15;
  const int width = MATS == 2 ? w.rows / 2 : w.rows;   // the output's columns
  if (cb * 128 >= width) {
    if (cb * 128 < p.y_cols) {
      const gi32 sorted_d = (gi32)ktqi_uniform_ptr(p.sorted);
      uint16_t* const y16 = (uint16_t*)p.y;
      const int c0 = cb * 128, c1 = min(c0 + 128, p.y_cols);
      for (int r = rc; r < r1; ++r)
        if (sorted_d[r] < 0)
          for (int c = c0 + tid; c < c1; c += (int)blockDim.x) y16[(size_t)r * p.y_pitch + c] = 0;
    }
    return;
  }
  const int ntiles = w.rows / 16, ksteps = w.cols / 16, nkb = w.cols / 128;
  int kb0 = 0, kb1 = nkb;
  const int z = KS ? (z_slice >= 0 ? z_slice : (int)blockIdx.z) : 0;
  if constexpr (KS) {
    kb0 = nkb * z / ksn;
    kb1 = nkb * (z + 1) / ksn;
  }
  const int ks0 = KS ? kb0 * 8 : 0;
  const int kps = KS ? (kb1 - kb0) * 8 : ksteps;
  const int vl = col_local * NPW;
  const int mat = vl / 8;
  const int nt0 = mat * (width / 16) + cb * 8 + vl % 8;

  const R plan(lane, m);
  const unsigned* wexp = w.codes;
  const size_t kbytes = (size_t)ntiles * WORDS * 4;

  // Tile t's rows: rc + 16 t + nl; a row past the run reads the run's first row (valid memory) and is not stored.
  const gi32 sorted = (gi32)ktqi_uniform_ptr(p.sorted);
  const void* xr_base = rot_in ? p.xr : p.x;
  const int64_t xr_el_pitch = rot_in ? p.xr_pitch : p.x_pitch;
  int row[MT];
  bool in_run[MT], live[MT];
  unsigned avo[MT];
#pragma unroll
  for (int t = 0; t < MT; t++) {
    row[t] = rc + KTQ_BLOCK * t + nl;
    in_run[t] = row[t] < r1;
    live[t] = in_run[t] && sorted[in_run[t] ? row[t] : rc] >= 0;
    avo[t] = (unsigned)((size_t)(in_run[t] ? row[t] : rc) * xr_el_pitch + 4 * h) * 2;
  }
  const gu8 abase = (gu8)(const unsigned char*)((const _Float16*)xr_base + (size_t)mat * w.cols + (size_t)ks0 * 16);

  v8f acc[MT][NPW];
#pragma unroll
  for (int t = 0; t < MT; t++)
#pragma unroll
    for (int j = 0; j < NPW; j++) acc[t][j] = (v8f)(0.f);

  const __amdgpu_buffer_rsrc_t wrs =
      __builtin_amdgcn_make_buffer_rsrc((void*)ktqi_uniform_ptr(wexp), (short)0, 0x7fffffff, 0x31004000);
  const unsigned bso = (unsigned)(((size_t)ks0 * ntiles + nt0) * WORDS * 4);
  [[maybe_unused]] const unsigned bwm = 4u * (unsigned)plan.woff[0][0];
  [[maybe_unused]] const unsigned bw0 = 4u * (unsigned)plan.woff[0][1];
  [[maybe_unused]] const unsigned bwp = 4u * (unsigned)plan.woff[1][NW - 1];

  // Plain weight loads (kAux=0): avoids L1/L2 bypass on overlapping 128-B cache lines across adjacent tiles/lanes.
  constexpr int kAux = 0;

  v8h svp[epi_opw<NPW, MATS>()][MATS];
  svh_early<NPW, MATS>(w, col_local, lane, cb, svp);

#define MOE_LOAD_W(ks, W_)                                                           \
  do {                                                                               \
    const unsigned so_ = bso + (unsigned)(ks) * (unsigned)kbytes;                    \
    _Pragma("unroll") for (int j = 0; j < NPW; j++) {                                \
      if constexpr (R::K4) {                                                         \
        const unsigned m_ = __builtin_amdgcn_raw_buffer_load_b32(wrs, bwm + j * WORDS * 4, so_, kAux); \
        const unsigned z_ = __builtin_amdgcn_raw_buffer_load_b32(wrs, bw0 + j * WORDS * 4, so_, kAux); \
        const unsigned q_ = __builtin_amdgcn_raw_buffer_load_b32(wrs, bwp + j * WORDS * 4, so_, kAux); \
        W_[j][0][0] = m_; W_[j][0][1] = z_; W_[j][1][0] = z_; W_[j][1][1] = q_;      \
      } else {                                                                       \
        _Pragma("unroll") for (int r = 0; r < 2; r++)                                \
          _Pragma("unroll") for (int x = 0; x < NW; x++) {                           \
            if constexpr (R::JOIN) {                                                 \
              if (r == 0 && x == 1) { W_[j][0][1] = 0u; continue; }                  \
            }                                                                        \
            if constexpr (R::JOIN3) {                                                \
              if (r == 0 && x == 2) { W_[j][0][2] = 0u; continue; }                  \
            }                                                                        \
            W_[j][r][x] = __builtin_amdgcn_raw_buffer_load_b32(wrs, 4u * (unsigned)plan.woff[r][x] + j * WORDS * 4, so_, kAux); \
          }                                                                          \
      }                                                                              \
    }                                                                                \
  } while (0)

  if constexpr (FUSE_ROT) {
    // Fuse rotate128 cooperatively into double-buffered XOR-swizzled LDS (2 stages x MATS x 16 x 128 halfs = 16 KiB
    // for MATS=2, 8 KiB for MATS=1). Swizzle chunk ^ (row & 15) is bank-conflict-free on both 8-B stores
    // and 8-B frag_lds reads across all nrows 1..16, keeping gate_up within 16 KiB (4 WGs/CU = 8 waves/SIMD).
    constexpr int kMatHalfs = 16 * 128;
    constexpr int kStageHalfs = MATS * kMatHalfs;
    const int nkb_s = kb1 - kb0;
    const int nrows = r1 - rc;
    const int w_mat = wave & 3;
    const int lrow = in_run[0] ? nl : 0;
    const int rsw = lrow & 15;
    typedef const __attribute__((address_space(1))) v2u* gv2;
    const gu8 xb = (gu8)ktqi_uniform_ptr(p.x);
    const gu8 suh_ptr = (gu8)(const unsigned char*)ktqi_uniform_ptr(mat ? w.suh1 : w.suh);
    auto stage_rot = [&](int kb, int st) {
      if (w_mat >= nrows) return;
      _Float16* const dst_mat = ((_Float16*)lds) + st * kStageHalfs + mat * kMatHalfs;
      const v2u sv = *(gv2)(suh_ptr + (size_t)(kb * 128 + 4 * lane) * 2);
      for (int bi = w_mat; bi < nrows; bi += 4) {
        const int bt = __builtin_amdgcn_readfirstlane(sorted[rc + bi]);
        v2u o = (v2u)(0u);
        if (bt >= 0) {
          const int xrow = (int)min(moe_slot_token((uint32_t)bt, inv_k), (uint32_t)(p.n_tok - 1));
          const v2u xv = *(gv2)(xb + ((size_t)xrow * p.x_pitch + kb * 128 + 4 * lane) * 2);
          o = rotate128_math(xv, sv, p.x_bf16 == 0, lane);
        }
        const int sc = lane ^ (bi & 15);
        *(v2u*)(dst_mat + bi * 128 + 4 * sc) = o;
      }
    };
    unsigned wb[2][NPW][2][NW];
    stage_rot(kb0, 0);
    MOE_LOAD_W(0, wb[0]);
    if (1 < kps) MOE_LOAD_W(1, wb[1]);
    lds_barrier();
    for (int g = 0; g < nkb_s; g++) {
      const int cur = g & 1, nxt = cur ^ 1;
      const _Float16* const src_row = ((const _Float16*)lds) + cur * kStageHalfs + mat * kMatHalfs + lrow * 128;
      // Prefetch next 128-K block's suh + first row's x into VGPRs so global latency hides behind all 8 WMMA steps.
      v2u nxv = (v2u)(0u), nsv = (v2u)(0u);
      int nbt = -1;
      if (g + 1 < nkb_s && w_mat < nrows) {
        const int nkb_i = kb0 + g + 1;
        nsv = *(gv2)(suh_ptr + (size_t)(nkb_i * 128 + 4 * lane) * 2);
        nbt = __builtin_amdgcn_readfirstlane(sorted[rc + w_mat]);
        if (nbt >= 0) {
          const int xrow = (int)min(moe_slot_token((uint32_t)nbt, inv_k), (uint32_t)(p.n_tok - 1));
          nxv = *(gv2)(xb + ((size_t)xrow * p.x_pitch + nkb_i * 128 + 4 * lane) * 2);
        }
      }
#pragma unroll
      for (int u = 0; u < 8; u++) {
        const int ks = g * 8 + u;
        const int c0 = (4 * u + h) ^ rsw, c1 = (4 * u + h + 2) ^ rsw;
        const v2ull ax = {*(const unsigned long long*)(src_row + 4 * c0),
                          *(const unsigned long long*)(src_row + 4 * c1)};
        const v8h af = __builtin_bit_cast(v8h, ax);
        v8h wf[NPW];
#pragma unroll
        for (int j = 0; j < NPW; j++) wf[j] = plan.decode(wb[u & 1][j]);
        if (ks + 2 < kps) MOE_LOAD_W(ks + 2, wb[u & 1]);
#pragma unroll
        for (int j = 0; j < NPW; j++) acc[0][j] = mma(wf[j], af, acc[0][j]);
      }
      if (g + 1 < nkb_s) {
        if (w_mat < nrows) {
          const int nkb_i = kb0 + g + 1;
          _Float16* const dst_mat = ((_Float16*)lds) + nxt * kStageHalfs + mat * kMatHalfs;
          const v2u o0 = nbt >= 0 ? rotate128_math(nxv, nsv, p.x_bf16 == 0, lane) : (v2u)(0u);
          *(v2u*)(dst_mat + w_mat * 128 + 4 * (lane ^ (w_mat & 15))) = o0;
          for (int bi = w_mat + 4; bi < nrows; bi += 4) {
            const int bt = __builtin_amdgcn_readfirstlane(sorted[rc + bi]);
            v2u o = (v2u)(0u);
            if (bt >= 0) {
              const int xrow = (int)min(moe_slot_token((uint32_t)bt, inv_k), (uint32_t)(p.n_tok - 1));
              const v2u xv = *(gv2)(xb + ((size_t)xrow * p.x_pitch + nkb_i * 128 + 4 * lane) * 2);
              o = rotate128_math(xv, nsv, p.x_bf16 == 0, lane);
            }
            *(v2u*)(dst_mat + bi * 128 + 4 * (lane ^ (bi & 15))) = o;
          }
        }
        lds_barrier();
      }
    }
    lds_barrier();
  } else {
    const __amdgpu_buffer_rsrc_t ars =
        __builtin_amdgcn_make_buffer_rsrc((void*)ktqi_uniform_ptr((const void*)abase), (short)0, 0x7fffffff, 0x31004000);
#define MOE_LOAD(ks, W_, A_)                                                         \
  do {                                                                               \
    MOE_LOAD_W(ks, W_);                                                              \
    _Pragma("unroll") for (int t = 0; t < MT; t++) {                                 \
      const v2u x0_ = __builtin_amdgcn_raw_buffer_load_b64(ars, avo[t], (unsigned)(ks) * 32u, 0);       \
      const v2u x1_ = __builtin_amdgcn_raw_buffer_load_b64(ars, avo[t] + 16u, (unsigned)(ks) * 32u, 0); \
      const v4u x4_ = {x0_[0], x0_[1], x1_[0], x1_[1]};                              \
      A_[t] = __builtin_bit_cast(v8h, x4_);                                          \
    }                                                                                \
  } while (0)
#define MOE_COMPUTE(W_, A_)                                                          \
  do {                                                                               \
    _Pragma("unroll") for (int j = 0; j < NPW; j++) {                                \
      const v8h wf = plan.decode(W_[j]);   /* THE CODEBOOK HOOK */                   \
      _Pragma("unroll") for (int t = 0; t < MT; t++) acc[t][j] = mma(wf, A_[t], acc[t][j]); \
    }                                                                                \
  } while (0)

    // The loads are unconditional (the step index clamps to the last one).
    unsigned wb[PF][NPW][2][NW];
    v8h ab[PF][MT];
#pragma unroll
    for (int u = 0; u < PF - 1; u++) MOE_LOAD(u < kps ? u : kps - 1, wb[u], ab[u]);
    int ks = 0;
    for (; ks + PF <= kps; ks += PF) {
#pragma unroll
      for (int u = 0; u < PF; u++) {
        const int ls = ks + u + PF - 1 < kps ? ks + u + PF - 1 : kps - 1;
        MOE_LOAD(ls, wb[(u + PF - 1) % PF], ab[(u + PF - 1) % PF]);
        MOE_COMPUTE(wb[u], ab[u]);
      }
    }
#pragma unroll
    for (int u = 0; u < PF - 1; u++)
      if (ks + u < kps) MOE_COMPUTE(wb[u], ab[u]);
#undef MOE_LOAD
#undef MOE_COMPUTE
  }
#undef MOE_LOAD_W

  if constexpr (KS) {
    // Deterministic K-split reduction: each slice writes MATS * 16 * 128 floats to kpart; the last
    // arriving workgroup resets kctr[slot], acquires partials, sums slices 0..ksn-1 in order, and runs epilogue.
    const int ncb = p.y_cols / 128;
    const int slot = unit_id * ncb + cb;
    constexpr size_t kSliceElems = (size_t)MATS * 16 * 128;
    float* const kp = (float*)ktqi_uniform_ptr(kpart);
    unsigned* const kc = (unsigned*)ktqi_uniform_ptr(kctr);
    float* const pz = kp + ((size_t)slot * ksn + (size_t)z) * kSliceElems;
#pragma unroll
    for (int j = 0; j < NPW; j++) {
      if (in_run[0]) {
        float* const d = pz + ((size_t)(wave * NPW + j) * 16 + nl) * 16 + 8 * h;
        *(v4f*)d = (v4f){acc[0][j][0], acc[0][j][1], acc[0][j][2], acc[0][j][3]};
        *(v4f*)(d + 4) = (v4f){acc[0][j][4], acc[0][j][5], acc[0][j][6], acc[0][j][7]};
      }
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (tid == 0)
      ((unsigned*)lds)[0] = __hip_atomic_fetch_add(&kc[slot], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    const unsigned arrived = (unsigned)__builtin_amdgcn_readfirstlane((int)((unsigned*)lds)[0]);
    __syncthreads();
    if (arrived != (unsigned)ksn - 1u) return;
    if (tid == 0) __hip_atomic_store(&kc[slot], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#pragma unroll
    for (int j = 0; j < NPW; j++) {
      v8f s = (v8f)(0.f);
      if (in_run[0]) {
        for (int z = 0; z < ksn; z++) {
          const float* const d = kp + ((size_t)slot * ksn + (size_t)z) * kSliceElems +
                                 ((size_t)(wave * NPW + j) * 16 + nl) * 16 + 8 * h;
          const v4f a = *(const v4f*)d, b = *(const v4f*)(d + 4);
          s += (v8f){a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]};
        }
      }
      acc[0][j] = s;
    }
  }

#pragma unroll
  for (int t = 0; t < MT; t++)
    epilogue_block<NPW, MATS, true, false, true, RELU2, (MT > 1)>(p, w, acc[t], col_local, 0, lane, cb, row[t], in_run[t], live[t], lds, svp);
}

template <class R, int NPW, int MATS, int MT, bool DIRECT, bool TOK_X = (MATS == 2), bool RELU2 = false, bool KS = false, int DNG = 1>
static __device__ __forceinline__ void ktqi_moe_gemm_body(const KtqiMoe& q, float* lds, int bx, int by, int bz) {
  const Ktqr4dGemm& p = q.q.g;
  const int u = by;
  const bool can_dot = q.moe_mode == KTQI_MOE_MODE_AUTO || q.moe_mode == KTQI_MOE_MODE_DOT;
  const int ncb = p.y_cols / 128;
  const int cb0 = bx * DNG;
  int e = 0, rc = 0, r1 = 0;
  if constexpr (DIRECT) {
    constexpr int NTH = 8 * MATS / NPW * WAVE32;
    if (!can_dot && by == 0 && (!KS || bz == 0)) {
      if constexpr (DNG == 1) {
        ktqi_moe_zero_unowned<NTH>(p, cb0);
      } else {
#pragma unroll
        for (int g = 0; g < DNG; ++g)
          if (cb0 + g < ncb) ktqi_moe_zero_unowned<NTH>(p, cb0 + g);
      }
    }
    if (!ktqi_moe_find_unit<NTH>(p, q.rw, q.max_units, u, lds, e, rc, r1)) return;
  } else {
    if (u >= __builtin_amdgcn_readfirstlane(q.units[0])) return;
    const int* un = q.units + KTQI_MOE_UNIT_HEAD + 4 * u;
    e = __builtin_amdgcn_readfirstlane(un[0]);
    rc = __builtin_amdgcn_readfirstlane(un[1]);
    r1 = __builtin_amdgcn_readfirstlane(un[2]);
  }
  if (can_dot && (r1 - rc) <= KTQI_MOE_DOT_ROWS) return;
  const Planes w = planes_of(p, e);
  if constexpr (DNG == 1) {
    moe_pass<R, NPW, MATS, MT, TOK_X, RELU2, KS>(p, w, cb0, rc, r1, lds, q.q.m, q.rot != 0,
                                                 q.inv_k, u, q.q.ksn, q.q.part, q.q.kctr, bz);
  } else {
    for (int g = 0; g < DNG; ++g) {
      if (cb0 + g >= ncb) break;
      moe_pass<R, NPW, MATS, MT, TOK_X, RELU2, KS>(p, w, cb0 + g, rc, r1, lds, q.q.m, q.rot != 0,
                                                   q.inv_k, u, q.q.ksn, q.q.part, q.q.kctr, bz);
      if (g + 1 < DNG && cb0 + g + 1 < ncb) lds_barrier();
    }
  }
}

template <class R, int NPW, int MATS, int MT, bool DIRECT, bool TOK_X = (MATS == 2), bool RELU2 = false, class CH = R4dUnchained, bool KS = false, int DNG = 1>
__global__ void __launch_bounds__(8 * MATS / NPW * WAVE32)
__attribute__((amdgpu_waves_per_eu((MATS == 2 && MT > 1) ? 4 : (MT == 1 ? 8 : 6), (MATS == 2 && MT > 1) ? 4 : (MT == 1 ? 8 : 6))))
ktqi_moe_gemm_kernel(KtqiMoe q) {
  if constexpr (CH::on) r4d_chain_wait();
  int bx = (int)blockIdx.x;
  int by = (int)blockIdx.y;
  int bz = KS ? (int)blockIdx.z : 0;
#ifdef __HIP_DEVICE_COMPILE__
  if constexpr (KS) {
    asm volatile("" : "+s"(bx), "+s"(by), "+s"(bz));
  } else {
    asm volatile("" : "+s"(bx), "+s"(by));
  }
#endif
  extern __shared__ float lds[];
  ktqi_moe_gemm_body<R, NPW, MATS, MT, DIRECT, TOK_X, RELU2, KS, DNG>(q, lds, bx, by, bz);
  if constexpr (CH::on) r4d_chain_done();
}

// ----------------------------------------------------------------------------- mad byte-sum sudot4 GEMV (dot_run)
template <class R, int NPW, int MATS, int TT, bool RELU2 = false, bool KS = false>
static __device__ __forceinline__ void moe_dot_pass(const Ktqr4dGemm& p, const Planes& w, int cb, int rc, int r1,
                                                    uint32_t xr_stride, float* lds, int m, int unit_id = 0,
                                                    int ksn = 1, float* kpart = nullptr, unsigned* kctr = nullptr,
                                                    bool h_a8 = false, int z_slice = -1) {
  static_assert(R::CBV == KTQI_DEV_CB_MAD, "dot_run is mad's");
  constexpr int NW = R::NW, PF = KTQI_MOE_PF;
  static_assert(8 % PF == 0, "KTQI_MOE_PF must divide 8");
  const int WORDS = R::words(m);
  const int tid = (int)threadIdx.x, lane = tid % WAVE32;
  const int wave = __builtin_amdgcn_readfirstlane(tid / WAVE32);
  const int h = lane >> 4, nl = lane & 15;
  const int nrows = r1 - rc;
  const int width = MATS == 2 ? w.rows / 2 : w.rows;
  if (cb * 128 >= width) {
    if (cb * 128 < p.y_cols) {
      const gi32 sorted_d = (gi32)ktqi_uniform_ptr(p.sorted);
      uint16_t* const y16 = (uint16_t*)p.y;
      const int c0 = cb * 128, c1 = min(c0 + 128, p.y_cols);
      for (int r = rc; r < r1; ++r)
        if (sorted_d[r] < 0)
          for (int c = c0 + tid; c < c1; c += (int)blockDim.x) y16[(size_t)r * p.y_pitch + c] = 0;
    }
    return;
  }
  const int ntiles = w.rows / 16, K = w.cols, nkb = K / 128;
  int kb0 = 0, kb1 = nkb;
  const int z = KS ? (z_slice >= 0 ? z_slice : (int)blockIdx.z) : 0;
  if constexpr (KS) {
    kb0 = nkb * z / ksn;
    kb1 = nkb * (z + 1) / ksn;
  }
  const int nkb_s = kb1 - kb0, kps = nkb_s * 8;
  const int vl = wave * NPW, mat = vl / 8, w_mat = wave & 3;
  const int nt0 = mat * (width / 16) + cb * 8 + vl % 8;

  const size_t RB = (size_t)KTQI_MAD_ROW_BYTES(K);
  const unsigned char* const reg = (const unsigned char*)ktqi_uniform_ptr(p.xr) + (size_t)mat * RB;

  const R plan(lane, m);
  const __amdgpu_buffer_rsrc_t wrs =
      __builtin_amdgcn_make_buffer_rsrc((void*)ktqi_uniform_ptr(w.codes), (short)0, 0x7fffffff, 0x31004000);
  const __amdgpu_buffer_rsrc_t xrs =
      __builtin_amdgcn_make_buffer_rsrc((void*)ktqi_uniform_ptr(reg), (short)0, 0x7fffffff, 0x31004000);
  const size_t tile0 = (size_t)kb0 * 8 * ntiles + nt0;
  const unsigned bso = (unsigned)(tile0 * WORDS * 4), kbytes = (unsigned)ntiles * WORDS * 4, jbytes = WORDS * 4;
  [[maybe_unused]] const unsigned bwm = 4u * (unsigned)plan.woff[0][0];
  [[maybe_unused]] const unsigned bw0 = 4u * (unsigned)plan.woff[0][1];
  [[maybe_unused]] const unsigned bwp = 4u * (unsigned)plan.woff[1][NW - 1];
  constexpr int kAux = KTQR4D_NT ? 1 : 0;

  auto loadw = [&](int ks, unsigned (&W)[NPW][2][NW]) {
    const unsigned so = bso + (unsigned)ks * kbytes;
#pragma unroll
    for (int j = 0; j < NPW; j++) {
      if constexpr (R::K4) {
        const unsigned m_ = __builtin_amdgcn_raw_buffer_load_b32(wrs, bwm + j * jbytes, so, kAux);
        const unsigned z_ = __builtin_amdgcn_raw_buffer_load_b32(wrs, bw0 + j * jbytes, so, kAux);
        const unsigned q_ = __builtin_amdgcn_raw_buffer_load_b32(wrs, bwp + j * jbytes, so, kAux);
        W[j][0][0] = m_; W[j][0][1] = z_; W[j][1][0] = z_; W[j][1][1] = q_;
      } else {
#pragma unroll
        for (int r = 0; r < 2; r++)
#pragma unroll
          for (int x = 0; x < NW; x++) {
            if constexpr (R::JOIN) {
              if (r == 0 && x == 1) { W[j][0][1] = 0u; continue; }
            }
            if constexpr (R::JOIN3) {
              if (r == 0 && x == 2) { W[j][0][2] = 0u; continue; }
            }
            W[j][r][x] = __builtin_amdgcn_raw_buffer_load_b32(wrs, 4u * (unsigned)plan.woff[r][x] + j * jbytes, so, kAux);
          }
      }
    }
  };
  unsigned wb[PF][NPW][2][NW];
#pragma unroll
  for (int u = 0; u < PF - 1; u++) loadw(u < kps ? u : kps - 1, wb[u]);

  float accf[NPW][TT];
#pragma unroll
  for (int j = 0; j < NPW; j++)
#pragma unroll
    for (int t = 0; t < TT; t++) accf[j][t] = 0.f;

  // Stage each 128-K block's active rows of xb in LDS (shared across the 4 waves of a matrix) so
  // the inner loop keeps zero activation staging VGPRs across steps.
  const bool compact_h = (MATS == 1 && !RELU2) && h_a8;
  uint32_t* const xb_lds = (uint32_t*)lds + (size_t)mat * (TT * 128);
  const size_t meta_off = compact_h ? (size_t)K : (size_t)4 * K;
  const float* const sa0 = (const float*)ktqi_uniform_ptr(reg + meta_off);
  const int* const bs0 = (const int*)ktqi_uniform_ptr(reg + meta_off + (size_t)4 * nkb);
  const size_t xsd4 = (size_t)xr_stride / 4;
  for (int g = 0; g < nkb_s; g++) {
    const int kg = kb0 + g;
    for (int t = w_mat; t < nrows; t += 4) {
      if (compact_h) {
        const unsigned xoff = (unsigned)((size_t)(rc + t) * xr_stride + (size_t)kg * 128u + (size_t)lane * 4u);
        const unsigned q4 = __builtin_amdgcn_raw_buffer_load_b32(xrs, xoff, 0u, 0);
        v4u xv;
#pragma unroll
        for (int f = 0; f < 4; f++) xv[f] = ((q4 >> (8 * f)) & 0xFFu) * 0x01010101u;
        *(v4u*)(xb_lds + t * 128 + lane * 4) = xv;
      } else {
        const unsigned xoff = (unsigned)((size_t)(rc + t) * xr_stride + (size_t)kg * 512u + (size_t)lane * 16u);
        const v4u xv = __builtin_bit_cast(v4u, __builtin_amdgcn_raw_buffer_load_b128(xrs, xoff, 0u, 0));
        *(v4u*)(xb_lds + t * 128 + lane * 4) = xv;
      }
    }
    lds_barrier();
    float sa[TT];
    int bs[TT];
#pragma unroll
    for (int t = 0; t < TT; t++) {
      if (t < nrows) {
        const size_t ro = (size_t)(rc + t) * xsd4;
        sa[t] = sa0[ro + kg];
        bs[t] = bs0[ro + 2 * kg + h];
      }
    }
    int ai[NPW][TT];
#pragma unroll
    for (int j = 0; j < NPW; j++)
#pragma unroll
      for (int t = 0; t < TT; t++) ai[j][t] = 0;
#pragma nounroll
    for (int u0 = 0; u0 < 8; u0 += PF) {
#pragma unroll
      for (int du = 0; du < PF; du++) {
        const int ks = g * 8 + u0 + du;
        const int ls = ks + PF - 1 < kps ? ks + PF - 1 : kps - 1;
        loadw(ls, wb[(du + PF - 1) % PF]);
        const int xoff_lds = (u0 + du) * 16 + 4 * h;
        v4u xa[TT], xbv[TT];
#pragma unroll
        for (int t = 0; t < TT; t++) {
          if (t < nrows) {
            xa[t] = *(const v4u*)(xb_lds + t * 128 + xoff_lds);
            xbv[t] = *(const v4u*)(xb_lds + t * 128 + xoff_lds + 8);
          }
        }
#pragma unroll
        for (int j = 0; j < NPW; j++) {
          unsigned hh[8];
          plan.madh(wb[du % PF][j], hh);
#pragma unroll
          for (int t = 0; t < TT; t++) {
            if (t < nrows) {
#pragma unroll
              for (int e = 0; e < 4; e++) {
                ai[j][t] = __builtin_amdgcn_sudot4(false, (int)hh[e], true, (int)xa[t][e], ai[j][t], false);
                ai[j][t] = __builtin_amdgcn_sudot4(false, (int)hh[4 + e], true, (int)xbv[t][e], ai[j][t], false);
              }
            }
          }
        }
      }
    }
#pragma unroll
    for (int j = 0; j < NPW; j++)
#pragma unroll
      for (int t = 0; t < TT; t++)
        if (t < nrows) accf[j][t] = fmaf((float)(ai[j][t] - bs[t]), sa[t], accf[j][t]);
    lds_barrier();
  }

  const float step = (float)__builtin_bit_cast(_Float16, (unsigned short)KTQI_I8_STEP);
  float* const tr = lds + wave * (NPW * TT * 16);
  if constexpr (KS) {
    // Deterministic K-split reduction: each slice writes MATS * TT * 128 floats to kpart; the last
    // arriving workgroup resets kctr[slot], invalidates L0, sums slices 0..ksn-1 in order, and runs epilogue.
    const int ncb = p.y_cols / 128;
    const int slot = unit_id * ncb + cb;
    constexpr size_t kSliceElems = (size_t)MATS * TT * 128;
    float* const kp = (float*)ktqi_uniform_ptr(kpart);
    unsigned* const kc = (unsigned*)ktqi_uniform_ptr(kctr);
    float* const pz = kp + ((size_t)slot * ksn + (size_t)z) * kSliceElems;
#pragma unroll
    for (int j = 0; j < NPW; j++)
#pragma unroll
      for (int t = 0; t < TT; t++)
        if (t < nrows) {
          const float c = (accf[j][t] + x16_f(accf[j][t])) * step;
          if (h == 0) pz[((wave * NPW + j) * TT + t) * 16 + nl] = c;
        }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (tid == 0)
      ((unsigned*)lds)[0] = __hip_atomic_fetch_add(&kc[slot], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    const unsigned arrived = (unsigned)__builtin_amdgcn_readfirstlane((int)((unsigned*)lds)[0]);
    __syncthreads();
    if (arrived != (unsigned)ksn - 1u) return;
    if (tid == 0) __hip_atomic_store(&kc[slot], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#pragma unroll
    for (int j = 0; j < NPW; j++)
#pragma unroll
      for (int t = 0; t < TT; t++)
        if (t < nrows && h == 0) {
          float s = 0.0f;
          for (int z = 0; z < ksn; z++) {
            const float* const pzr = kp + ((size_t)slot * ksn + (size_t)z) * kSliceElems;
            s += pzr[((wave * NPW + j) * TT + t) * 16 + nl];
          }
          tr[(j * TT + t) * 16 + nl] = s;
        }
  } else {
#pragma unroll
    for (int j = 0; j < NPW; j++)
#pragma unroll
      for (int t = 0; t < TT; t++)
        if (t < nrows) {
          const float c = (accf[j][t] + x16_f(accf[j][t])) * step;
          if (h == 0) tr[(j * TT + t) * 16 + nl] = c;
        }
  }
  lds_barrier();
  v8f acc[NPW];
#pragma unroll
  for (int j = 0; j < NPW; j++)
#pragma unroll
    for (int e = 0; e < 8; e++)
      acc[j][e] = nl < nrows ? tr[(j * TT + (nl < nrows ? nl : 0)) * 16 + 8 * h + e] : 0.f;
  lds_barrier();

  const gi32 sorted = (gi32)ktqi_uniform_ptr(p.sorted);
  const int row = rc + nl;
  const bool in_run = nl < nrows;
  const bool live = in_run && sorted[in_run ? row : rc] >= 0;
  epilogue_block<NPW, MATS, false, false, true, RELU2, false>(p, w, acc, wave, 0, lane, cb, row, in_run, live, lds);
}

// ----------------------------------------------------------------------------- INT8 WMMA tile (moe_i8_pass)
// 128-K activation tile in LDS (s_a[MATS][16*MT][136], s_as[MATS][16*MT]),
// inline register weight decode (plan.decode8 in native k-order, ds_load_2addr_b32 activations), kRbBias / kRbFlush=8 fold,
// KTQI_A8_WS scaling, and shared epilogue_block.
// DBUF (the prefill forms, MT > 1): two such tiles (KTQI_MOE_I8_LDS). Block kb + 1's rows and scales are loaded into
// registers before block kb's decode and WMMAs (their latency runs under them), stored into the other tile after them,
// and one barrier a block separates the stores from the next block's reads: the tile block kb + 1 goes to was last
// read in block kb - 1, which every wave left through the barrier before. Without DBUF (the decode forms, one 16-row
// tile): load, store, barrier, compute, barrier a block. The same bytes reach the same WMMAs either way.
// DBUF also loads the weight's code words two k-steps ahead of their decode across column tiles and blocks (the decode
// forms within a column tile, as before), and both take the epilogue's svh once a unit, under the K loop.
// BUFS (derived from DBUF and MATS):
//   0 (decode, !DBUF): single tile, load-store-barrier-compute-barrier per block.
//   1 (gate_up prefill, DBUF && MATS == 2): single-buffered 17.9 KiB LDS tile + VGPR prefetch of block kb+1
//     across the WMMA loop (halves LDS from 35.8 KiB so 2 WGs/CU = 4 waves/SIMD fit on gfx1201).
//   2 (down / up prefill, DBUF && MATS == 1): double-buffered 17.9 KiB LDS tiles (fits 3 WGs/CU).
// CBG (1 or 2, down prefill only): when CBG == 2, 8 waves (256 threads) cooperatively load one shared activation
// tile into LDS and compute two consecutive 128-column blocks (cb and cb + 1) in parallel, doubling wave
// occupancy (24 waves/CU = 6 waves/SIMD) and halving activation HBM reads and workgroup dispatches.
template <class R, int NPW, int MATS, int MT, bool RELU2 = false, bool DBUF = true, bool ACC_OUT = false, int CBG = 1>
static __device__ __forceinline__ void moe_i8_pass(const Ktqr4dGemm& p, const Planes& w, int cb, int rc, int r1,
                                                   uint32_t xr_stride, float* lds, int m, int moe_mode,
                                                   uint32_t inv_k = 0u, const void* ew = nullptr, int64_t ew_pitch = 0,
                                                   int ew_f32 = 1, int32_t* acc_i32 = nullptr, void* ovf = nullptr,
                                                   int M_tok = 0) {
  static_assert(CBG == 1 || (CBG == 2 && MATS == 1 && MT > 1 && !RELU2), "CBG=2 is down prefill only");
  constexpr int BUFS = !DBUF ? 0 : (MATS == 2 ? 1 : 2);
  constexpr int NW = R::NW;
  constexpr int RBLK = 16 * MT;
  constexpr int P = 136;   // lds_pitch<128>() = 128 + 8 (bank-conflict-free)
  constexpr int kRbBias = 0x4B400000;
  constexpr float kRbBiasF = 12582912.0f;
  const int WORDS = R::words(m);
  const int tid = (int)threadIdx.x, lane = tid % WAVE32;
  const int wave = __builtin_amdgcn_readfirstlane(tid / WAVE32);
  const int grp = (CBG == 2) ? (wave >> 2) : 0;
  const int w_loc = (CBG == 2) ? (wave & 3) : wave;
  const int cb_my = cb + grp;
  const int h = lane >> 4, nl = lane & 15;
  const int nrows = r1 - rc;
  const int width = MATS == 2 ? w.rows / 2 : w.rows;
  if (cb * 128 >= width) {
    if constexpr (CBG == 1) {
      if (cb * 128 < p.y_cols) {
        const gi32 sorted_d = (gi32)ktqi_uniform_ptr(p.sorted);
        uint16_t* const y16 = (uint16_t*)p.y;
        const int c0 = cb * 128, c1 = min(c0 + 128, p.y_cols);
        for (int r = rc; r < r1; ++r)
          if (sorted_d[r] < 0)
            for (int c = c0 + tid; c < c1; c += (int)blockDim.x) y16[(size_t)r * p.y_pitch + c] = 0;
      }
    }
    return;
  }
  const int ntiles = w.rows / 16, K = w.cols, nkb = K / 128;
  const int vl = w_loc * NPW, mat = vl / 8, w_mat = (CBG == 2) ? wave : (wave & 3);
  const int tid_mat = w_mat * WAVE32 + lane;
  const int nt0 = mat * (width / 16) + cb_my * 8 + vl % 8;

  const size_t RB = (size_t)(moe_mode == KTQI_MOE_MODE_I8 ? KTQI_A8_ROW_BYTES(K) : KTQI_MAD_ROW_BYTES(K));
  const unsigned char* const reg = (const unsigned char*)ktqi_uniform_ptr(p.xr) + (size_t)mat * RB;
  const float* const sa0 = (const float*)ktqi_uniform_ptr(reg + (size_t)K);
  const size_t xsd4 = (size_t)xr_stride / 4;

  constexpr int BUFB = MATS * RBLK * (P + 4);   // one tile: [MATS][RBLK][P] B, then [MATS][RBLK] f32
  uint8_t* const s_a = (uint8_t*)lds + (size_t)mat * (RBLK * P);
  float* const s_as = (float*)((uint8_t*)lds + (size_t)MATS * (RBLK * P)) + (size_t)mat * RBLK;

  const R plan(lane, m);
  const __amdgpu_buffer_rsrc_t wrs =
      __builtin_amdgcn_make_buffer_rsrc((void*)ktqi_uniform_ptr(w.codes), (short)0, 0x7fffffff, 0x31004000);
  const unsigned bso = (unsigned)((size_t)nt0 * WORDS * 4), kbytes = (unsigned)ntiles * WORDS * 4, jbytes = WORDS * 4;
  [[maybe_unused]] const unsigned bwm = 4u * (unsigned)plan.woff[0][0];
  [[maybe_unused]] const unsigned bw0 = 4u * (unsigned)plan.woff[0][1];
  [[maybe_unused]] const unsigned bwp = 4u * (unsigned)plan.woff[1][NW - 1];
  // Plain weight loads (no nontemporal hint): with cold weights the int8 tile ran x0.88-0.97 a pass at 64 and 2048 tokens
  // (gate_up + down, Gemma-4-26B-A4B / Qwen3.5 expert shapes, K2-K5) without it, ~1 % slower at 16 tokens of integer K.
  constexpr int kAux = 0;

  auto loadw = [&](int kstep, int j, unsigned (&W)[2][NW]) {
    const unsigned so = bso + (unsigned)kstep * kbytes;
    if constexpr (R::K4) {
      const unsigned m_ = __builtin_amdgcn_raw_buffer_load_b32(wrs, bwm + j * jbytes, so, kAux);
      const unsigned z_ = __builtin_amdgcn_raw_buffer_load_b32(wrs, bw0 + j * jbytes, so, kAux);
      const unsigned q_ = __builtin_amdgcn_raw_buffer_load_b32(wrs, bwp + j * jbytes, so, kAux);
      W[0][0] = m_; W[0][1] = z_; W[1][0] = z_; W[1][1] = q_;
    } else {
#pragma unroll
      for (int r = 0; r < 2; r++)
#pragma unroll
        for (int x = 0; x < NW; x++) {
          if constexpr (R::JOIN) {
            if (r == 0 && x == 1) { W[0][1] = 0u; continue; }
          }
          if constexpr (R::JOIN3) {
            if (r == 0 && x == 2) { W[0][2] = 0u; continue; }
          }
          W[r][x] = __builtin_amdgcn_raw_buffer_load_b32(wrs, 4u * (unsigned)plan.woff[r][x] + j * jbytes, so, kAux);
        }
    }
  };

  typedef int i2v __attribute__((ext_vector_type(2)));
  typedef int i8v __attribute__((ext_vector_type(8)));

  v8f out[MT][NPW];
  float corr[MT];
#pragma unroll
  for (int t = 0; t < MT; t++) {
    corr[t] = 0.0f;
#pragma unroll
    for (int j = 0; j < NPW; j++) out[t][j] = (v8f)(0.0f);
  }

  // A thread's share of a block's tile: NR rows of 16 bytes (8 threads a row -> 128 B = a 128-K block;
  // 4*CBG waves a matrix -> 16*CBG rows an iteration); the first RBLK threads also take a row's scale.
  constexpr int LOAD_ROWS = 16 * CBG;
  constexpr int NR = RBLK / LOAD_ROWS;
  const int sr0 = tid_mat / 8, sc = (tid_mat % 8) * 16;
  v4u nv[NR];
  float nas = 0.0f;
  auto a_load = [&](int kb) {
#pragma unroll
    for (int i = 0; i < NR; i++) {
      const int sr = i * LOAD_ROWS + sr0;
      if (sr < nrows)
        nv[i] = *(const __attribute__((address_space(1))) v4u*)(reg + (size_t)(rc + sr) * xr_stride + (size_t)kb * 128 + sc);
    }
    if (tid_mat < RBLK) {
      const int rr = min(tid_mat, nrows - 1);
      nas = sa0[(size_t)(rc + rr) * xsd4 + kb];
    }
  };
  auto a_store = [&](int buf) {
#pragma unroll
    for (int i = 0; i < NR; i++) {
      const int sr = i * LOAD_ROWS + sr0;
      if (sr < nrows) *(v4u*)(s_a + (size_t)buf * BUFB + (size_t)sr * P + sc) = nv[i];
    }
    if (tid_mat < RBLK) *(float*)((uint8_t*)(s_as + tid_mat) + (size_t)buf * BUFB) = nas;
  };
  if constexpr (BUFS >= 1) {
    a_load(0);
    a_store(0);
    if (nkb > 1) a_load(1);
    lds_barrier();
  }
  unsigned wb[2][2][NW];   // the codes of the next two k-steps (BUFS >= 1: carried across column tiles and blocks)
  if constexpr (BUFS >= 1) {
    loadw(0, 0, wb[0]);
    loadw(1, 0, wb[1]);
  }
  // The epilogue's svh, once a unit and under the K loop (KTQR4D_SVH_EARLY's form) instead of a global round trip
  // behind the reduction barrier of every tile of the unit.
  v8h svp[epi_opw<NPW, MATS>()][MATS];
  svh_early<NPW, MATS>(w, w_loc, lane, cb_my, svp);
  for (int kb = 0; kb < nkb; kb++) {
    const int buf = (BUFS == 2) ? (kb & 1) : 0;
    if constexpr (BUFS == 0) {
      a_load(kb);
      a_store(0);
      lds_barrier();
    }
    const uint8_t* const c_a = s_a + (size_t)buf * BUFB;
    const float* const c_as = (const float*)((const uint8_t*)s_as + (size_t)buf * BUFB);

#pragma unroll
    for (int j = 0; j < NPW; j++) {
      i2v wf[8];
      if constexpr (BUFS == 0) {
        loadw(kb * 8 + 0, j, wb[0]);
        loadw(kb * 8 + 1, j, wb[1]);
      }
#pragma unroll
      for (int ks = 0; ks < 8; ks++) {
        unsigned d[2];
        plan.decode8(wb[ks & 1], d);
        // the codes two k-steps ahead; BUFS >= 1: from k-step 6 those are the next column tile's (or next block's)
        // first two, loaded under this tile's WMMAs
        if (ks + 2 < 8) {
          loadw(kb * 8 + ks + 2, j, wb[ks & 1]);
        } else if constexpr (BUFS >= 1) {
          const int j2 = (j + 1) % NPW, kb2 = kb + (j + 1) / NPW;
          if (kb2 < nkb) loadw(kb2 * 8 + ks - 6, j2, wb[ks & 1]);
        }
        /* Keep plan.decode8's native k-order ({4h..4h+3}, {8+4h..8+4h+3}) and read the matching
         * two dwords from LDS below (zero ds_bpermute shuffles; int32 WMMA sum is exact). */
        wf[ks][0] = (int)d[0];
        wf[ks][1] = (int)d[1];
      }
#pragma unroll
      for (int t = 0; t < MT; t++) {
        if (t * KTQ_BLOCK < nrows) {
          v8f raw = __builtin_bit_cast(v8f, (i8v)(kRbBias));
#pragma unroll
          for (int ks = 0; ks < 8; ks++) {
            const uint8_t* const ap = c_a + (size_t)(t * 16 + nl) * P + ks * 16 + h * 4;
            const i2v bf = {*(const int*)ap, *(const int*)(ap + 8)};
            raw = __builtin_bit_cast(v8f, __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                                              true, wf[ks], true, bf, __builtin_bit_cast(i8v, raw), false));
          }
          const float as = c_as[t * 16 + nl];
          if (j == 0) corr[t] += as;
#pragma unroll
          for (int e = 0; e < 8; e++) out[t][j][e] = fmaf(raw[e], as, out[t][j][e]);
        }
      }
    }
    if ((kb & 7) == 7) {
#pragma unroll
      for (int t = 0; t < MT; t++) {
        if (t * KTQ_BLOCK < nrows) {
#pragma unroll
          for (int j = 0; j < NPW; j++)
#pragma unroll
            for (int e = 0; e < 8; e++) out[t][j][e] = fmaf(-kRbBiasF, corr[t], out[t][j][e]);
          corr[t] = 0.0f;
        }
      }
    }
    if constexpr (BUFS == 2) {
      if (kb + 1 < nkb) {
        a_store(buf ^ 1);
        if (kb + 2 < nkb) a_load(kb + 2);
      }
      lds_barrier();
    } else if constexpr (BUFS == 1) {
      if (kb + 1 < nkb) {
        lds_barrier();
        a_store(0);
        if (kb + 2 < nkb) a_load(kb + 2);
      }
      lds_barrier();
    } else {
      lds_barrier();
    }
  }

  if ((nkb & 7) != 0) {
#pragma unroll
    for (int t = 0; t < MT; t++)
      if (t * KTQ_BLOCK < nrows)
#pragma unroll
        for (int j = 0; j < NPW; j++)
#pragma unroll
          for (int e = 0; e < 8; e++) out[t][j][e] = fmaf(-kRbBiasF, corr[t], out[t][j][e]);
  }

  const float ws = KTQI_A8_WS;
#pragma unroll
  for (int t = 0; t < MT; t++)
    if (t * KTQ_BLOCK < nrows)
#pragma unroll
      for (int j = 0; j < NPW; j++)
#pragma unroll
        for (int e = 0; e < 8; e++) out[t][j][e] *= ws;

  const gi32 sorted = (gi32)ktqi_uniform_ptr(p.sorted);
  float* const epi_lds = (CBG == 2) ? (lds + (size_t)grp * 2048) : lds;
#pragma unroll
  for (int t = 0; t < MT; t++) {
    if (t * KTQ_BLOCK < nrows) {
      const int row = rc + KTQ_BLOCK * t + nl;
      const bool in_run = row < r1;
      const int slot = in_run ? sorted[row] : -1;
      const bool live = in_run && slot >= 0;
      epilogue_block<NPW, MATS, true, false, true, RELU2, (MT > 1), ACC_OUT>(
          p, w, out[t], w_loc, 0, lane, cb_my, row, in_run, live, epi_lds, svp, 0,
          ew, ew_pitch, ew_f32, acc_i32, ovf, inv_k, M_tok, slot);
    }
  }
}

template <class R, int NPW, int MATS, int TT, bool DIRECT, bool RELU2 = false, bool KS = false>
static __device__ __forceinline__ void ktqi_moe_dot_body(const KtqiMoe& q, float* lds) {
  const Ktqr4dGemm& p = q.q.g;
  const int u = (int)blockIdx.y;
  int e = 0, rc = 0, r1 = 0;
  if constexpr (DIRECT) {
    constexpr int NTH = 8 * MATS / NPW * WAVE32;
    if (blockIdx.y == 0 && (!KS || blockIdx.z == 0)) ktqi_moe_zero_unowned<NTH>(p, (int)blockIdx.x);
    if (!ktqi_moe_find_unit<NTH>(p, q.rw, q.max_units, u, lds, e, rc, r1)) return;
  } else {
    if (u >= __builtin_amdgcn_readfirstlane(q.units[0])) return;
    const int* un = q.units + KTQI_MOE_UNIT_HEAD + 4 * u;
    e = __builtin_amdgcn_readfirstlane(un[0]);
    rc = __builtin_amdgcn_readfirstlane(un[1]);
    r1 = __builtin_amdgcn_readfirstlane(un[2]);
  }
  const int nrows = r1 - rc;
  if (nrows <= 0 || nrows > TT) return;
  const Planes w = planes_of(p, e);
  moe_dot_pass<R, NPW, MATS, TT, RELU2, KS>(p, w, (int)blockIdx.x, rc, r1, q.xr_stride, lds, q.q.m, u, q.q.ksn,
                                            q.q.part, q.q.kctr, q.h_a8 != 0);
}

template <class R, int NPW, int MATS, int TT, bool DIRECT, bool RELU2 = false, bool KS = false, class CH = R4dUnchained>
__global__ void __launch_bounds__(8 * MATS / NPW * WAVE32)
__attribute__((amdgpu_waves_per_eu(6, 6)))
ktqi_moe_dot_kernel(KtqiMoe q) {
  if constexpr (CH::on) r4d_chain_wait();
  extern __shared__ float lds[];
  ktqi_moe_dot_body<R, NPW, MATS, TT, DIRECT, RELU2, KS>(q, lds);
  if constexpr (CH::on) r4d_chain_done();
}

template <class R, int NPW, int MATS, int MT, bool DIRECT, bool RELU2 = false, int DNG = 1, bool ACC_OUT = false, int CBG = 1>
static __device__ __forceinline__ void ktqi_moe_i8_body(const KtqiMoe& q, float* lds, int bx, int by) {
  const Ktqr4dGemm& p = q.q.g;
  const int u = by;
  const bool can_dot = q.moe_mode == KTQI_MOE_MODE_AUTO || q.moe_mode == KTQI_MOE_MODE_DOT;
  const int ncb = p.y_cols / 128;
  const int cb0 = bx * (DNG * CBG);
  int e = 0, rc = 0, r1 = 0;
  if constexpr (DIRECT) {
    constexpr int NTH = 8 * MATS * CBG / NPW * WAVE32;
    if constexpr (!ACC_OUT) {
      if (!can_dot && by == 0) {
        if constexpr (DNG == 1) {
          ktqi_moe_zero_unowned<NTH>(p, cb0);
        } else {
#pragma unroll
          for (int g = 0; g < DNG; ++g)
            if (cb0 + g < ncb) ktqi_moe_zero_unowned<NTH>(p, cb0 + g);
        }
      }
    }
    if (!ktqi_moe_find_unit<NTH>(p, q.rw, q.max_units, u, lds, e, rc, r1)) return;
  } else {
    if (u >= __builtin_amdgcn_readfirstlane(q.units[0])) return;
    const int* un = q.units + KTQI_MOE_UNIT_HEAD + 4 * u;
    e = __builtin_amdgcn_readfirstlane(un[0]);
    rc = __builtin_amdgcn_readfirstlane(un[1]);
    r1 = __builtin_amdgcn_readfirstlane(un[2]);
  }
  const int nrows = r1 - rc;
  if (nrows <= 0 || (can_dot && nrows <= KTQI_MOE_DOT_ROWS)) return;
  const Planes w = planes_of(p, e);
  if constexpr (DNG == 1) {
    moe_i8_pass<R, NPW, MATS, MT, RELU2, (MT > 1), ACC_OUT, CBG>(
        p, w, cb0, rc, r1, q.xr_stride, lds, q.q.m, q.moe_mode, q.inv_k,
        ktqi_moe_ew(&q), ktqi_moe_ew_pitch(&q), ktqi_moe_ew_f32(&q), ktqi_moe_acc_i32(&q),
        ktqi_moe_ovf(&q), ktqi_moe_M_tok(&q));
  } else {
    for (int g = 0; g < DNG; ++g) {
      if (cb0 + g >= ncb) break;
      moe_i8_pass<R, NPW, MATS, MT, RELU2, (MT > 1), false, 1>(p, w, cb0 + g, rc, r1, q.xr_stride, lds, q.q.m, q.moe_mode);
      if (g + 1 < DNG && cb0 + g + 1 < ncb) lds_barrier();
    }
  }
}

template <class R, int NPW, int MATS, int MT, bool DIRECT, bool RELU2 = false, class CH = R4dUnchained, int DNG = 1,
          bool ACC_OUT = false, int CBG = 1>
__global__ void __launch_bounds__(8 * MATS * CBG / NPW * WAVE32)
__attribute__((amdgpu_waves_per_eu((MATS == 2 && MT > 1) ? 4 : 6, (MATS == 2 && MT > 1) ? 4 : 6)))
ktqi_moe_i8_kernel(KtqiMoe q) {
  if constexpr (CH::on) r4d_chain_wait();
  int bx = (int)blockIdx.x;
  int by = (int)blockIdx.y;
#ifdef __HIP_DEVICE_COMPILE__
  asm volatile("" : "+s"(bx), "+s"(by));
#endif
  extern __shared__ float lds[];
  ktqi_moe_i8_body<R, NPW, MATS, MT, DIRECT, RELU2, DNG, ACC_OUT, CBG>(q, lds, bx, by);
  if constexpr (CH::on) r4d_chain_done();
}

template <class R, int NPW, int MATS, bool RELU2 = false, bool KS = false>
static __device__ __forceinline__ void ktqi_moe_auto_body(const KtqiMoe& q, float* lds, int bx, int by, int bz) {
  const Ktqr4dGemm& p = q.q.g;
  const int u = by;
  constexpr int NTH = 8 * MATS / NPW * WAVE32;
  if (by == 0 && (!KS || bz == 0)) ktqi_moe_zero_unowned<NTH>(p, bx);
  int e = 0, rc = 0, r1 = 0;
  if (!ktqi_moe_find_unit<NTH>(p, q.rw, q.max_units, u, lds, e, rc, r1)) return;
  const int nrows = r1 - rc;
  if (nrows <= 0) return;
  const Planes w = planes_of(p, e);
  if (nrows <= KTQI_MOE_DOT_ROWS) {
    moe_dot_pass<R, NPW, MATS, KTQI_MOE_DOT_ROWS, RELU2, KS>(p, w, bx, rc, r1, q.xr_stride, lds, q.q.m,
                                                             u, q.q.ksn, q.q.part, q.q.kctr, q.h_a8 != 0, bz);
  } else {
    if constexpr (KS) {
      if (bz != 0) return;
    }
    moe_i8_pass<R, NPW, MATS, 1, RELU2, false>(p, w, bx, rc, r1, q.xr_stride, lds, q.q.m, q.moe_mode);
  }
}

template <class R, int NPW, int MATS, bool RELU2 = false, bool KS = false, class CH = R4dUnchained>
__global__ void __launch_bounds__(8 * MATS / NPW * WAVE32)
__attribute__((amdgpu_waves_per_eu(6, 6)))
ktqi_moe_auto_kernel(KtqiMoe q) {
  if constexpr (CH::on) r4d_chain_wait();
  int bx = (int)blockIdx.x;
  int by = (int)blockIdx.y;
  int bz = (int)blockIdx.z;
#ifdef __HIP_DEVICE_COMPILE__
  asm volatile("" : "+s"(bx), "+s"(by), "+s"(bz));
#endif
  extern __shared__ float lds[];
  ktqi_moe_auto_body<R, NPW, MATS, RELU2, KS>(q, lds, bx, by, bz);
  if constexpr (CH::on) r4d_chain_done();
}

template <class R, class CH>
static const void* moe_dot_fn_ch(bool gate_up, bool up, bool decode, bool ks) {
  constexpr int NPW = KTQI_MOE_NPW, TT = KTQI_MOE_DOT_ROWS;
  if (gate_up) {
    if (!decode) return (const void*)ktqi_moe_dot_kernel<R, NPW, 2, TT, false, false, false, CH>;
    return ks ? (const void*)ktqi_moe_dot_kernel<R, NPW, 2, TT, true, false, true, CH>
              : (const void*)ktqi_moe_dot_kernel<R, NPW, 2, TT, true, false, false, CH>;
  }
  if (up) {
    if (!decode) return (const void*)ktqi_moe_dot_kernel<R, NPW, 1, TT, false, true, false, CH>;
    return ks ? (const void*)ktqi_moe_dot_kernel<R, NPW, 1, TT, true, true, true, CH>
              : (const void*)ktqi_moe_dot_kernel<R, NPW, 1, TT, true, true, false, CH>;
  }
  if (!decode) return (const void*)ktqi_moe_dot_kernel<R, NPW, 1, TT, false, false, false, CH>;
  return ks ? (const void*)ktqi_moe_dot_kernel<R, NPW, 1, TT, true, false, true, CH>
            : (const void*)ktqi_moe_dot_kernel<R, NPW, 1, TT, true, false, false, CH>;
}

template <class R>
static const void* moe_dot_fn(bool gate_up, bool up, bool decode, bool chain, bool ks = false) {
  return chain ? moe_dot_fn_ch<R, r4dchain>(gate_up, up, decode, ks)
               : moe_dot_fn_ch<R, R4dUnchained>(gate_up, up, decode, ks);
}

// wide: the int8 tile alone (KTQI_MOE_MODE_I8, prefill form): ktqi_moe_rw_i8's tiles a unit (ktqi_moe_dev.h)
template <class R, class CH>
static const void* moe_i8_fn_ch(bool gate_up, bool up, bool decode, bool wide = false, int dng = 1) {
  constexpr int NPW = KTQI_MOE_NPW, MT = KTQI_MOE_MT, GU_MT = KTQI_MOE_GU_MT;
  constexpr int WMT = KTQI_MOE_I8_MT, WGU_MT = KTQI_MOE_I8_GU_MT;
  if (wide && !decode) {
    if (gate_up) return (const void*)ktqi_moe_i8_kernel<R, NPW, 2, WGU_MT, false, false, CH>;
    if (up) return (const void*)ktqi_moe_i8_kernel<R, NPW, 1, WMT, false, true, CH>;
    return (const void*)ktqi_moe_i8_kernel<R, NPW, 1, WMT, false, false, CH>;
  }
  if (gate_up) return decode ? (const void*)ktqi_moe_i8_kernel<R, NPW, 2, 1, true, false, CH>
                             : (const void*)ktqi_moe_i8_kernel<R, NPW, 2, GU_MT, false, false, CH>;
  if (up) return decode ? (const void*)ktqi_moe_i8_kernel<R, NPW, 1, 1, true, true, CH>
                        : (const void*)ktqi_moe_i8_kernel<R, NPW, 1, MT, false, true, CH>;
  if (!decode) return (const void*)ktqi_moe_i8_kernel<R, NPW, 1, MT, false, false, CH>;
  if (dng == 4) return (const void*)ktqi_moe_i8_kernel<R, NPW, 1, 1, true, false, CH, 4>;
  if (dng == 2) return (const void*)ktqi_moe_i8_kernel<R, NPW, 1, 1, true, false, CH, 2>;
  return (const void*)ktqi_moe_i8_kernel<R, NPW, 1, 1, true, false, CH, 1>;
}

template <class R>
static const void* moe_i8_acc_fn(bool decode, bool wide, bool cbg2 = false) {
  constexpr int NPW = KTQI_MOE_NPW, MT = KTQI_MOE_MT, WMT = KTQI_MOE_I8_MT;
  if (decode) return (const void*)ktqi_moe_i8_kernel<R, NPW, 1, 1, true, false, R4dUnchained, 1, true, 1>;
  if (cbg2) {
    return wide ? (const void*)ktqi_moe_i8_kernel<R, NPW, 1, WMT, false, false, R4dUnchained, 1, true, 2>
                : (const void*)ktqi_moe_i8_kernel<R, NPW, 1, MT, false, false, R4dUnchained, 1, true, 2>;
  }
  return wide ? (const void*)ktqi_moe_i8_kernel<R, NPW, 1, WMT, false, false, R4dUnchained, 1, true, 1>
              : (const void*)ktqi_moe_i8_kernel<R, NPW, 1, MT, false, false, R4dUnchained, 1, true, 1>;
}

template <class R>
static const void* moe_i8_dn_cbg2_fn(bool wide) {
  constexpr int NPW = KTQI_MOE_NPW, MT = KTQI_MOE_MT, WMT = KTQI_MOE_I8_MT;
  return wide ? (const void*)ktqi_moe_i8_kernel<R, NPW, 1, WMT, false, false, R4dUnchained, 1, false, 2>
              : (const void*)ktqi_moe_i8_kernel<R, NPW, 1, MT, false, false, R4dUnchained, 1, false, 2>;
}

template <class R>
static const void* moe_i8_fn(bool gate_up, bool up, bool decode, bool chain, bool wide = false, int dng = 1) {
  return chain ? moe_i8_fn_ch<R, r4dchain>(gate_up, up, decode, wide, dng)
               : moe_i8_fn_ch<R, R4dUnchained>(gate_up, up, decode, wide, dng);
}

template <class R, class CH>
static const void* moe_auto_fn_ch(bool gate_up, bool up, bool ks) {
  constexpr int NPW = KTQI_MOE_NPW;
  if (gate_up) {
    return ks ? (const void*)ktqi_moe_auto_kernel<R, NPW, 2, false, true, CH>
              : (const void*)ktqi_moe_auto_kernel<R, NPW, 2, false, false, CH>;
  }
  if (up) {
    return ks ? (const void*)ktqi_moe_auto_kernel<R, NPW, 1, true, true, CH>
              : (const void*)ktqi_moe_auto_kernel<R, NPW, 1, true, false, CH>;
  }
  return ks ? (const void*)ktqi_moe_auto_kernel<R, NPW, 1, false, true, CH>
            : (const void*)ktqi_moe_auto_kernel<R, NPW, 1, false, false, CH>;
}

template <class R>
static const void* moe_auto_fn(bool gate_up, bool up, bool chain, bool ks = false) {
  return chain ? moe_auto_fn_ch<R, r4dchain>(gate_up, up, ks)
               : moe_auto_fn_ch<R, R4dUnchained>(gate_up, up, ks);
}

template <class R, class CH>
static const void* moe_fn_ch(bool gate_up, bool up, bool decode, bool ks, int dng = 1) {
  constexpr int NPW = KTQI_MOE_NPW, MT = KTQI_MOE_MT, GU_MT = KTQI_MOE_GU_MT;
  if (gate_up) {
    if (!decode) return (const void*)ktqi_moe_gemm_kernel<R, NPW, 2, GU_MT, false, true, false, CH, false>;
    return ks ? (const void*)ktqi_moe_gemm_kernel<R, NPW, 2, 1, true, true, false, CH, true>
              : (const void*)ktqi_moe_gemm_kernel<R, NPW, 2, 1, true, true, false, CH, false>;
  }
  if (up) {
    if (!decode) return (const void*)ktqi_moe_gemm_kernel<R, NPW, 1, MT, false, true, true, CH, false>;
    return ks ? (const void*)ktqi_moe_gemm_kernel<R, NPW, 1, 1, true, true, true, CH, true>
              : (const void*)ktqi_moe_gemm_kernel<R, NPW, 1, 1, true, true, true, CH, false>;
  }
  if (!decode) return (const void*)ktqi_moe_gemm_kernel<R, NPW, 1, MT, false, false, false, CH, false>;
  if (ks) return (const void*)ktqi_moe_gemm_kernel<R, NPW, 1, 1, true, false, false, CH, true, 1>;
  if (dng == 4) return (const void*)ktqi_moe_gemm_kernel<R, NPW, 1, 1, true, false, false, CH, false, 4>;
  if (dng == 2) return (const void*)ktqi_moe_gemm_kernel<R, NPW, 1, 1, true, false, false, CH, false, 2>;
  return (const void*)ktqi_moe_gemm_kernel<R, NPW, 1, 1, true, false, false, CH, false, 1>;
}

template <class R>
static const void* moe_fn(bool gate_up, bool up, bool decode, bool chain, bool ks = false, int dng = 1) {
  return chain ? moe_fn_ch<R, r4dchain>(gate_up, up, decode, ks, dng)
               : moe_fn_ch<R, R4dUnchained>(gate_up, up, decode, ks, dng);
}

// One op at rate policy R:
//   auto: host moe_auto_pick() resolves to f16 (sparse decode / small T) or i8 (dense prefill);
//         direct AUTO launches retain the unified dot_run/auto_kernel path.
//   dot:  dot_run + f16 WMMA.
//   i8:   i8 WMMA.
//   f16:  f16 WMMA (with fused decode rotate128 and optional K-split on gate_up/up).
template <class R>
static int ktqi_moe_launch_t(const KtqiMoe* a, void* stream) {
  const Ktqr4dGemm& g = a->q.g;
  const bool gate_up = a->gate_up != 0, up = a->up != 0, decode = a->rw == 16;
  const bool is_auto = a->moe_mode == KTQI_MOE_MODE_AUTO;
  const bool is_dot = a->moe_mode == KTQI_MOE_MODE_DOT;
  const bool is_i8 = a->moe_mode == KTQI_MOE_MODE_I8;
  const bool can_dot = is_auto || is_dot;
  const bool use_i8 = is_auto || is_i8;
  const bool use_chain = a->chain != 0 && (((int64_t)g.T + g.top_k - 1) / g.top_k <= KTQI_CHAIN_MAX_M);
  if (gate_up && up) return RAD_E_INVAL;
  if ((gate_up || up) && !a->rot) return RAD_E_INVAL;
  const int mats = gate_up ? 2 : 1;
  const int pre_rw = 16 * (gate_up ? KTQI_MOE_GU_MT : KTQI_MOE_MT);
  const bool wide = is_i8 && !decode && a->rw == ktqi_moe_rw_i8(gate_up);   // moe.c: the int8 tile alone, its own tiles a unit
  if (a->rw != 16 && a->rw != pre_rw && !wide) return RAD_E_INVAL;
  if (g.T < 1 || a->max_units < 1 || a->max_units > 65535) return RAD_E_UNSUPPORTED;
  if (g.y_cols % 128 || (!decode && !a->units) || !g.xr) return RAD_E_SHAPE;
  const int nc = g.n_class > 0 && g.n_class <= 4 ? g.n_class : 1;
  int min_cols = g.cls[0].cols;
  for (int c = 0; c < nc; ++c) {
    if (g.cls[c].cols < 128 || g.cls[c].cols % 128) return RAD_E_SHAPE;
    if (g.cls[c].cols < min_cols) min_cols = g.cls[c].cols;
  }
  if ((can_dot || use_i8) && a->xr_stride == 0) return RAD_E_SHAPE;
  const int prc = ktqi_moe_units_prep_go(a, stream);
  if (prc != RAD_OK) return prc;
  KtqiMoe q = *a;
  const int ncb = g.y_cols / 128;
  const int nkb = min_cols / 128;
  int dng = 1;
  if (!gate_up && !up && decode && !can_dot && ncb >= 16) {
    const int64_t total_wgs = (int64_t)ncb * a->max_units;
    if (total_wgs >= 1024) dng = 4;
    else if (total_wgs >= 512) dng = 2;
  }
  bool ks = decode && (gate_up || up || dng == 1) && (can_dot || a->moe_mode == KTQI_MOE_MODE_F16) &&
            q.q.ksn > 1 && q.q.ksn <= nkb && q.q.part && (int64_t)ncb * a->max_units <= KTQI_MOE_KCTR_N;
  if (ks && !(q.q.kctr = ktqi_kctr_for_shared(stream, g.y))) ks = false;
  if (!ks) q.q.ksn = 1;
  void* args[] = {&q};
  const hipStream_t st = (hipStream_t)stream;
  const size_t min_down_smem = (!decode && use_i8) ? (size_t)9216 : (size_t)8 * 256 * 4;
  size_t smem = gate_up ? (size_t)kHrotStage : min_down_smem;
  if (use_i8 && !decode) {   // moe_i8_pass's two tiles of staged rows and scales (the epilogue reuses the region)
    const size_t need = KTQI_MOE_I8_LDS(mats, wide ? a->rw : pre_rw);
    if (need > smem) smem = need;
  }
  const uint32_t waves = (uint32_t)(8 * mats / KTQI_MOE_NPW);
  const dim3 block(waves * WAVE32);
  auto pad_gy = [&](uint32_t per_unit) -> uint32_t {
    const uint32_t gy = ktqi_cliff_rows((uint32_t)a->max_units, per_unit, waves);
    return gy <= 65535u ? gy : (uint32_t)a->max_units;
  };
  const uint32_t gx1 = (uint32_t)ncb;
  const uint32_t gxdn = (uint32_t)((ncb + dng - 1) / dng);
  const uint32_t gzks = ks ? (uint32_t)q.q.ksn : 1u;
  const dim3 grid1(gx1, pad_gy(gx1), 1u);
  const dim3 grid_dn(gxdn, pad_gy(gxdn), 1u);
  const dim3 grid_ks(gx1, pad_gy(gx1 * gzks), gzks);
  if (is_auto) {
    if (decode) {
      const void* fn = (g.T <= KTQI_MOE_DOT_ROWS)
          ? moe_dot_fn<R>(gate_up, up, true, use_chain, ks)
          : moe_auto_fn<R>(gate_up, up, use_chain, ks);
      if (hipLaunchKernel(fn, grid_ks, block, args, smem, st) != hipSuccess) return RAD_E_DEVICE;
      return RAD_OK;
    }
    if (hipLaunchKernel(moe_dot_fn<R>(gate_up, up, false, use_chain, false), grid1, block, args, smem, st) != hipSuccess)
      return RAD_E_DEVICE;
    if (g.T > KTQI_MOE_DOT_ROWS) {
      if (hipLaunchKernel(moe_i8_fn<R>(gate_up, up, false, use_chain), grid1, block, args, smem, st) != hipSuccess)
        return RAD_E_DEVICE;
    }
    return RAD_OK;
  }
  if (is_i8) {
    bool cbg2_ok = !decode && !gate_up && !up && !use_chain && (ncb & 1) == 0 && ncb >= 2;
    for (int c = 0; cbg2_ok && c < nc; ++c)
      if (g.cls[c].rows != g.y_cols) cbg2_ok = false;
    const bool use_cbg2 = cbg2_ok;
    if (ktqi_moe_acc_gather(a)) {
      if (use_cbg2) {
        const uint32_t gx2 = (uint32_t)(ncb / 2);
        const dim3 grid2(gx2, ktqi_cliff_rows((uint32_t)a->max_units, gx2, 8u) <= 65535u
                                  ? ktqi_cliff_rows((uint32_t)a->max_units, gx2, 8u)
                                  : (uint32_t)a->max_units, 1u);
        const size_t smem2 = smem < 16384u ? 16384u : smem;
        if (hipLaunchKernel(moe_i8_acc_fn<R>(false, wide, true), grid2, dim3(8u * WAVE32), args, smem2, st) != hipSuccess)
          return RAD_E_DEVICE;
        return RAD_OK;
      }
      if (hipLaunchKernel(moe_i8_acc_fn<R>(decode, wide, false), grid1, block, args, smem, st) != hipSuccess)
        return RAD_E_DEVICE;
      return RAD_OK;
    }
    if (use_cbg2) {
      const uint32_t gx2 = (uint32_t)(ncb / 2);
      const dim3 grid2(gx2, ktqi_cliff_rows((uint32_t)a->max_units, gx2, 8u) <= 65535u
                                ? ktqi_cliff_rows((uint32_t)a->max_units, gx2, 8u)
                                : (uint32_t)a->max_units, 1u);
      const size_t smem2 = smem < 16384u ? 16384u : smem;
      if (hipLaunchKernel(moe_i8_dn_cbg2_fn<R>(wide), grid2, dim3(8u * WAVE32), args, smem2, st) != hipSuccess)
        return RAD_E_DEVICE;
      return RAD_OK;
    }
    if (hipLaunchKernel(moe_i8_fn<R>(gate_up, up, decode, use_chain, wide, dng), dng > 1 ? grid_dn : grid1, block, args, smem, st) != hipSuccess)
      return RAD_E_DEVICE;
    return RAD_OK;
  }
  if (is_dot) {
    if (hipLaunchKernel(moe_dot_fn<R>(gate_up, up, decode, use_chain, ks), grid_ks, block, args, smem, st) != hipSuccess)
      return RAD_E_DEVICE;
    if (g.T <= KTQI_MOE_DOT_ROWS) return RAD_OK;
  }
  const bool f16_ks = !can_dot && ks;
  if (hipLaunchKernel(moe_fn<R>(gate_up, up, decode, use_chain, f16_ks, dng), f16_ks ? grid_ks : (dng > 1 ? grid_dn : grid1), block, args, smem, st) != hipSuccess)
    return RAD_E_DEVICE;
  return RAD_OK;
}

template <int CB>
static int ktqi_moe_launch_cb_int(const KtqiMoe* a, void* stream) {
  const int m = a->q.m;
  if (m < 16 || m > 128 || m % 16) return RAD_E_DTYPE;
  switch (m / 16) {
    case 1: return ktqi_moe_launch_t<RateInt<1, CB>>(a, stream);
    case 2: return ktqi_moe_launch_t<RateInt<2, CB>>(a, stream);
    case 3: return ktqi_moe_launch_t<RateInt<3, CB>>(a, stream);
    case 4: return ktqi_moe_launch_t<RateInt<4, CB>>(a, stream);
    case 5: return ktqi_moe_launch_t<RateInt<5, CB>>(a, stream);
    case 6: return ktqi_moe_launch_t<RateInt<6, CB>>(a, stream);
    case 7: return ktqi_moe_launch_t<RateInt<7, CB>>(a, stream);
    default: return ktqi_moe_launch_t<RateInt<8, CB>>(a, stream);
  }
}

template <int CB>
static int ktqi_moe_launch_cb_frac(const KtqiMoe* a, void* stream) {
  const int m = a->q.m;
  if (m < 2 || m > 128 || m % 2 || m % 16 == 0) return RAD_E_DTYPE;
  if (m < 16) return ktqi_moe_launch_t<RateFrac<CB, 1>>(a, stream);
  if (m < 64) return ktqi_moe_launch_t<RateFrac<CB, 0, true>>(a, stream);   // K1.125..K3.875: JOIN (3 loads/tile)
  if (m < 86) return ktqi_moe_launch_t<RateFrac<CB, 0, false>>(a, stream);  // K4.125..K5.25: 4 loads/tile
  return ktqi_moe_launch_t<RateFrac<CB, 2, true>>(a, stream);        // K5.375..K7.875: JOIN3 (5 loads/tile)
}

