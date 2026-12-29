#include "gen_common.h"
// DFlash2's candidate lattice grown best-first into a tree (rad_drafter_tree), one workgroup per
// sequence. docs/OPS.md, `dflash_tree`, is the contract; libref's ref_dflash_tree the reference.
//
// The selector (gen_dflash_select_bf16.hip) walks one path: at each position the candidate with the
// best edge score after the previous pick. A tree keeps more than one way forward where the walk is
// unsure. Node 0 is the anchor. Expanding a node at lattice position l with token t scores every
// candidate c at l + 1 exactly as the walk scores it after t,
//
//   score[c] = unary[l+1, c] + sum_r pred[t][r] * hp[l+1][r] * succ[cand[l+1, c]][r]
//
// and pushes each valid candidate as a child with log probability parent + log_softmax(score/temp)
// over the valid candidates. Each round takes the untaken child with the largest log probability
// (ties to the one pushed first), until `nodes` are taken; the taken nodes, in order, are the
// proposal, each with its parent's node index. A parent is always taken before its child.
//
// The same latency-kernel shape as the walk: `nodes` expansions of K dot products of R each, and a
// reduction over a frontier of at most nodes * K entries per round, all in LDS.
//
// `depth_bonus` (λ): each round ranks the frontier by lp + λ·(l+1)/steps instead of lp alone —
// WETAP's depth term (arXiv 2511.00606 §4.2 Score_v = α·p̃ + (1−α)·l, additive approximation).
// λ = 0 is the plain best-first tree. Under a chain prefix the forced rounds are single-parent,
// so every candidate shares l and λ cannot reorder them: the two knobs are orthogonal.
#include <hip/hip_runtime.h>
#include "gen_dflash_conv_body.h"   // gen_bf2f, gen_u16
#include "gen_chain.h"

#define DTR_THREADS 256
#define DTR_WAVE    32
#define DTR_WAVES   (DTR_THREADS / DTR_WAVE)
#define DTR_MAX_K   32              // the entry point rejects more
#define DTR_MAX_R   512
#define DTR_MAX_N   63              // nodes and steps: the node table and the frontier below
#define DTR_FRONT   (DTR_MAX_N * DTR_MAX_K)

// cand   [rows, cand_ld] i32   row = s * steps + l
// unary  [rows, cand_ld] f32
// hp     [rows, hp_ld]   bf16  (null: ones, the bigram form)
// anchor [M * anchor_stride] i32
// pred, succ [vocab, R] bf16
// tok, par   [M, out_ld] i32   the taken nodes' tokens and parents, nodes a row
__device__ __forceinline__ void gen_dflash_tree_body(
    const int* __restrict__ cand, const float* __restrict__ unary,
    const gen_u16* __restrict__ hp, const int* __restrict__ anchor,
    const gen_u16* __restrict__ pred, const gen_u16* __restrict__ succ,
    int* __restrict__ tok_out, int* __restrict__ par_out, int steps, int K, int R, int V, int N,
    float inv_temp, int cand_ld, int hp_ld, int out_ld, int anchor_stride, int chain_prefix,
    float lam)
{
  const int s    = blockIdx.x;
  const int tid  = threadIdx.x;
  const int lane = tid & (DTR_WAVE - 1);
  const int wave = tid / DTR_WAVE;

  __shared__ float sa[DTR_MAX_R];
  __shared__ float ssc[DTR_MAX_K];
  // the frontier: every child pushed so far, in push order; a taken one's lp becomes -inf
  __shared__ float f_lp[DTR_FRONT];
  __shared__ int   f_tok[DTR_FRONT];
  __shared__ short f_par[DTR_FRONT];
  __shared__ short f_l[DTR_FRONT];
  __shared__ int   n_front;
  // the taken nodes, node 0 the anchor
  __shared__ int   n_tok[DTR_MAX_N + 1];
  __shared__ int   n_l[DTR_MAX_N + 1];
  __shared__ float n_lp[DTR_MAX_N + 1];
  // the round's reduction
  __shared__ float r_lp[DTR_WAVES];
  __shared__ int   r_ix[DTR_WAVES];
  __shared__ int   take;

  constexpr int CPW = (DTR_MAX_K + DTR_WAVES - 1) / DTR_WAVES;

  if (tid == 0) {
    n_tok[0] = anchor[(long long)s * anchor_stride];
    n_l[0]   = -1;
    n_lp[0]  = 0.0f;
    n_front  = 0;
  }
  __syncthreads();

  // Push node n's children: every valid candidate at its next position. Uniform across the block.
  auto expand = [&](int n) {
    const int l = n_l[n] + 1;
    if (l >= steps) return;
    const long long row = (long long)s * steps + l;
    const int pid = n_tok[n];
    const bool pid_ok = pid >= 0 && pid < V;
    const gen_u16* __restrict__ prow = pred + (long long)(pid_ok ? pid : 0) * R;
    if (!pid_ok) {
      for (int r = tid; r < R; r += DTR_THREADS) sa[r] = 0.0f;
    } else if (hp) {
      const gen_u16* __restrict__ hrow = hp + row * hp_ld;
      for (int r = tid; r < R; r += DTR_THREADS) sa[r] = gen_bf2f(prow[r]) * gen_bf2f(hrow[r]);
    } else {
      for (int r = tid; r < R; r += DTR_THREADS) sa[r] = gen_bf2f(prow[r]);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < CPW; ++i) {
      const int c = wave + i * DTR_WAVES;
      if (c < K) {
        const long long at = row * cand_ld + c;
        const int cid = cand[at];
        const bool ok = cid >= 0 && cid < V;
        const gen_u16* __restrict__ srow = succ + (long long)(ok ? cid : 0) * R;
        float acc = 0.0f;
#pragma unroll 8
        for (int r = lane; r < R; r += DTR_WAVE) acc += sa[r] * gen_bf2f(srow[r]);
        acc = gen_wave_sum32(ok ? acc : 0.0f);
        if (lane == 0) ssc[c] = ok ? (acc + unary[at]) * inv_temp : -INFINITY;
      }
    }
    __syncthreads();
    // log_softmax over the valid candidates and the push, in c order, by one thread (K <= 32)
    if (tid == 0) {
      float mx = -INFINITY;
      for (int c = 0; c < K; ++c) mx = fmaxf(mx, ssc[c]);
      if (mx > -INFINITY) {
        float sum = 0.0f;
        for (int c = 0; c < K; ++c) if (ssc[c] > -INFINITY) sum += expf(ssc[c] - mx);
        const float lse = mx + logf(sum);
        int f = n_front;
        for (int c = 0; c < K && f < DTR_FRONT; ++c) {
          if (!(ssc[c] > -INFINITY)) continue;
          f_lp[f]  = n_lp[n] + (ssc[c] - lse);
          f_tok[f] = cand[row * cand_ld + c];
          f_par[f] = (short)n;
          f_l[f]   = (short)l;
          ++f;
        }
        n_front = f;
      }
    }
    __syncthreads();
  };

  expand(0);
  for (int j = 1; j <= N; ++j) {
    // the round: the largest untaken log probability, the earliest pushed among equals
    // A chain prefix takes the greedy walk's child (the parent is the previous node) first.
    const bool chain = j <= chain_prefix;
    float best = -INFINITY;
    int   bix  = -1;
    const int nf = n_front;
    const float inv_steps = 1.0f / (float)steps;
    for (int f = tid; f < nf; f += DTR_THREADS) {
      if (chain && f_par[f] != j - 1) continue;
      const float v = lam != 0.0f ? f_lp[f] + lam * (float)(f_l[f] + 1) * inv_steps : f_lp[f];
      if (v > best) { best = v; bix = f; }      // ascending f: the first of equals stays
    }
    for (int d = DTR_WAVE / 2; d > 0; d >>= 1) {
      const float ov = __shfl_xor(best, d, 32);
      const int   oi = __shfl_xor(bix, d, 32);
      if (ov > best || (ov == best && oi >= 0 && (bix < 0 || oi < bix))) { best = ov; bix = oi; }
    }
    if (lane == 0) { r_lp[wave] = best; r_ix[wave] = bix; }
    __syncthreads();
    if (tid == 0) {
      float b = -INFINITY;
      int   bi = -1;
      for (int w = 0; w < DTR_WAVES; ++w)
        if (r_lp[w] > b || (r_lp[w] == b && r_ix[w] >= 0 && (bi < 0 || r_ix[w] < bi))) {
          b = r_lp[w]; bi = r_ix[w];
        }
      int t, p, l;
      float lp;
      if (bi < 0 || !(b > -INFINITY)) {
        // a dry frontier: token 0 under the last node, never expanded
        t = 0; p = j - 1; l = steps; lp = -INFINITY;
      } else {
        t = f_tok[bi]; p = f_par[bi]; l = f_l[bi]; lp = f_lp[bi];
        f_lp[bi] = -INFINITY;
      }
      n_tok[j] = t; n_l[j] = l; n_lp[j] = lp;
      tok_out[(long long)s * out_ld + (j - 1)] = t;
      par_out[(long long)s * out_ld + (j - 1)] = p;
      take = (bi >= 0 && b > -INFINITY) ? 1 : 0;
    }
    __syncthreads();
    if (take && j < N) expand(j);
  }
}

__global__ __launch_bounds__(DTR_THREADS) void gen_dflash_tree_kernel(
    const int* __restrict__ cand, const float* __restrict__ unary,
    const gen_u16* __restrict__ hp, const int* __restrict__ anchor,
    const gen_u16* __restrict__ pred, const gen_u16* __restrict__ succ,
    int* __restrict__ tok, int* __restrict__ par, int steps, int K, int R, int V, int N,
    float inv_temp, int cand_ld, int hp_ld, int out_ld, int anchor_stride, int chain_prefix,
    float lam) {
  gen_dflash_tree_body(cand, unary, hp, anchor, pred, succ, tok, par, steps, K, R, V, N, inv_temp,
                       cand_ld, hp_ld, out_ld, anchor_stride, chain_prefix, lam);
}
__global__ __launch_bounds__(DTR_THREADS) void r4dchain_dflash_tree(
    const int* __restrict__ cand, const float* __restrict__ unary,
    const gen_u16* __restrict__ hp, const int* __restrict__ anchor,
    const gen_u16* __restrict__ pred, const gen_u16* __restrict__ succ,
    int* __restrict__ tok, int* __restrict__ par, int steps, int K, int R, int V, int N,
    float inv_temp, int cand_ld, int hp_ld, int out_ld, int anchor_stride, int chain_prefix,
    float lam) {
  gen_chain_wait();
  gen_dflash_tree_body(cand, unary, hp, anchor, pred, succ, tok, par, steps, K, R, V, N, inv_temp,
                       cand_ld, hp_ld, out_ld, anchor_stride, chain_prefix, lam);
  gen_chain_done();
}

// ============================================================== WETAP full-form construction
// WETAP (arXiv 2612.21876): entropy-guided dynamic width, layer by layer, then probability-depth
// joint pruning to the node budget. Selected when `wetap_wmax > 0`; the best-first frontier above
// is the default and is untouched. Child scores are the same lattice edge scores (unary + the
// pred/succ rank dot, hp when present, log_softmax over the valid candidates at the position,
// divided by temp); a child's cumulative log probability is its parent's plus that log_softmax.
// Width: the first layer keeps up to wetap_wmin children (the largest cumulative probabilities);
// after layer t the entropy H of that layer's l1-normalised cumulative probabilities gives
//   W_{t+1} = round(wmin + (wmax - wmin) * clamp(H / log W_t, 0, 1)^gamma).
// The W largest are taken deterministically (ties by push order) where the paper samples.
// The tree may exceed the node budget N; it is then pruned (WETAP Algorithm 2) by
//   Score_v = alpha * p~_v + (1 - alpha) * depth_v / D,
// p~ the min-max normalised cumulative probability over the tree, D its maximum depth: S1 the top
// B by score, S2 close under ancestors, S3 drop the shallowest leaf of least probability while
// over budget, S4 drop the leaf of least probability while over budget. Surviving nodes are
// written in the original (layer, index) order, so a parent always precedes its child.
#define DTRW_MAX_N    63
#define DTRW_MAX_CAND 1024

__device__ __forceinline__ void gen_dflash_wetap_body(
    const int* __restrict__ cand, const float* __restrict__ unary,
    const gen_u16* __restrict__ hp, const int* __restrict__ anchor,
    const gen_u16* __restrict__ pred, const gen_u16* __restrict__ succ,
    int* __restrict__ tok_out, int* __restrict__ par_out, int steps, int K, int R, int V, int N,
    float inv_temp, int cand_ld, int hp_ld, int out_ld, int anchor_stride, int wmin, int wmax,
    float gamma, float alpha)
{
  const int s    = blockIdx.x;
  const int tid  = threadIdx.x;
  const int lane = tid & (DTR_WAVE - 1);
  const int wave = tid / DTR_WAVE;
  constexpr int CPW = (DTR_MAX_K + DTR_WAVES - 1) / DTR_WAVES;

  __shared__ float sa[DTR_MAX_R];
  __shared__ float ssc[DTR_MAX_K];

  // the pre-prune tree: node 0 the anchor, the rest appended layer by layer
  __shared__ int   n_tok[DTRW_MAX_N + 1];
  __shared__ short n_par[DTRW_MAX_N + 1];
  __shared__ short n_l[DTRW_MAX_N + 1];
  __shared__ float n_lp[DTRW_MAX_N + 1];
  __shared__ float n_p[DTRW_MAX_N + 1];

  // the current layer's candidate children, in parent/candidate push order
  __shared__ float c_lp[DTRW_MAX_CAND];
  __shared__ int   c_tok[DTRW_MAX_CAND];
  __shared__ short c_par[DTRW_MAX_CAND];
  __shared__ unsigned char c_sel[DTRW_MAX_CAND];

  __shared__ int n_cand, n_wet, wet_W, wet_ls, wet_lc;
  __shared__ float r_v[DTR_WAVES];
  __shared__ int   r_i[DTR_WAVES];

  if (tid == 0) {
    n_tok[0] = anchor[(long long)s * anchor_stride];
    n_par[0] = -1;
    n_l[0]   = -1;
    n_lp[0]  = 0.0f;
    n_p[0]   = 1.0f;
    n_wet    = 1;
    n_cand   = 0;
  }
  __syncthreads();

  int ls = 0, lc = 1;
  for (int layer = 0; layer < steps && lc > 0; ++layer) {
    // the width of this layer: W_1 = wmin, then from the previous layer's entropy
    if (tid == 0) {
      int W = wmin;
      if (layer > 0) {
        float sum = 0.0f;
        for (int u = ls; u < ls + lc; ++u) sum += n_p[u];
        if (sum > 0.0f) {
          float H = 0.0f;
          for (int u = ls; u < ls + lc; ++u) {
            const float q = n_p[u] / sum;
            if (q > 0.0f) H -= q * logf(q);
          }
          const float hmax = logf((float)lc);
          float hn = hmax > 0.0f ? H / hmax : 0.0f;
          if (hn < 0.0f) hn = 0.0f;
          if (hn > 1.0f) hn = 1.0f;
          W = (int)lroundf((float)wmin + (float)(wmax - wmin) * powf(hn, gamma));
        }
      }
      if (W < wmin) W = wmin;
      if (W > wmax) W = wmax;
      wet_W = W;
    }
    __syncthreads();
    if (wet_W <= 0) break;

    // expand every node of the current layer into c_* (all candidates, in parent/c order)
    if (tid == 0) n_cand = 0;
    __syncthreads();
    for (int u = ls; u < ls + lc; ++u) {
      const int l = n_l[u] + 1;
      if (l >= steps) continue;
      const long long row = (long long)s * steps + l;
      const int pid = n_tok[u];
      const bool pid_ok = pid >= 0 && pid < V;
      const gen_u16* __restrict__ prow = pred + (long long)(pid_ok ? pid : 0) * R;
      if (!pid_ok) {
        for (int r = tid; r < R; r += DTR_THREADS) sa[r] = 0.0f;
      } else if (hp) {
        const gen_u16* __restrict__ hrow = hp + row * hp_ld;
        for (int r = tid; r < R; r += DTR_THREADS) sa[r] = gen_bf2f(prow[r]) * gen_bf2f(hrow[r]);
      } else {
        for (int r = tid; r < R; r += DTR_THREADS) sa[r] = gen_bf2f(prow[r]);
      }
      __syncthreads();
      for (int i = 0; i < CPW; ++i) {
        const int c = wave + i * DTR_WAVES;
        if (c < K) {
          const long long at = row * cand_ld + c;
          const int cid = cand[at];
          const bool ok = cid >= 0 && cid < V;
          const gen_u16* __restrict__ srow = succ + (long long)(ok ? cid : 0) * R;
          float acc = 0.0f;
#pragma unroll 8
          for (int r = lane; r < R; r += DTR_WAVE) acc += sa[r] * gen_bf2f(srow[r]);
          acc = gen_wave_sum32(ok ? acc : 0.0f);
          if (lane == 0) ssc[c] = ok ? (acc + unary[at]) * inv_temp : -INFINITY;
        }
      }
      __syncthreads();
      if (tid == 0) {
        float mx = -INFINITY;
        for (int c = 0; c < K; ++c) mx = fmaxf(mx, ssc[c]);
        if (mx > -INFINITY) {
          float sum = 0.0f;
          for (int c = 0; c < K; ++c) if (ssc[c] > -INFINITY) sum += expf(ssc[c] - mx);
          const float lse = mx + logf(sum);
          int f = n_cand;
          for (int c = 0; c < K && f < DTRW_MAX_CAND; ++c) {
            if (!(ssc[c] > -INFINITY)) continue;
            c_lp[f]  = n_lp[u] + (ssc[c] - lse);
            c_tok[f] = cand[row * cand_ld + c];
            c_par[f] = (short)u;
            ++f;
          }
          n_cand = f;
        }
      }
      __syncthreads();
    }
    if (n_cand <= 0) break;

    // keep the W candidates of largest cumulative probability (ties: earlier push)
    if (tid == 0) {
      int w = wet_W;
      if (w > n_cand) w = n_cand;
      if (w > DTRW_MAX_N - n_wet) w = DTRW_MAX_N - n_wet;
      wet_W = w;
      for (int f = 0; f < n_cand; ++f) c_sel[f] = 0;
    }
    __syncthreads();
    const int W = wet_W;
    if (W <= 0) break;
    for (int pick = 0; pick < W; ++pick) {
      float best = -INFINITY;
      int   bix  = -1;
      for (int f = tid; f < n_cand; f += DTR_THREADS) {
        if (c_sel[f]) continue;
        if (c_lp[f] > best || (c_lp[f] == best && (bix < 0 || f < bix))) { best = c_lp[f]; bix = f; }
      }
      for (int d = DTR_WAVE / 2; d > 0; d >>= 1) {
        const float ov = __shfl_xor(best, d, 32);
        const int   oi = __shfl_xor(bix, d, 32);
        if (ov > best || (ov == best && oi >= 0 && (bix < 0 || oi < bix))) { best = ov; bix = oi; }
      }
      if (lane == 0) { r_v[wave] = best; r_i[wave] = bix; }
      __syncthreads();
      if (tid == 0) {
        float b = -INFINITY;
        int   bi = -1;
        for (int w = 0; w < DTR_WAVES; ++w)
          if (r_v[w] > b || (r_v[w] == b && r_i[w] >= 0 && (bi < 0 || r_i[w] < bi))) {
            b = r_v[w]; bi = r_i[w];
          }
        if (bi >= 0) c_sel[bi] = 1;
      }
      __syncthreads();
    }

    // append the kept candidates in push order: a fresh layer of nodes
    if (tid == 0) {
      const int base = n_wet;
      int add = 0;
      for (int f = 0; f < n_cand; ++f) {
        if (!c_sel[f]) continue;
        const int u = base + add;
        const int p = (int)c_par[f];
        n_tok[u] = c_tok[f];
        n_par[u] = (short)p;
        n_l[u]   = (short)(n_l[p] + 1);
        n_lp[u]  = c_lp[f];
        n_p[u]   = expf(c_lp[f]);
        ++add;
      }
      wet_ls = base;
      wet_lc = add;
      n_wet = base + add;
    }
    __syncthreads();
    ls = wet_ls;
    lc = wet_lc;
  }

  // ---- WETAP Algorithm 2: probability-depth joint pruning to the node budget N ----
  __shared__ unsigned char keep[DTRW_MAX_N + 1];
  if (tid == 0) {
    const int T = n_wet;                    // includes the anchor, index 0
    for (int u = 0; u <= DTRW_MAX_N; ++u) keep[u] = 0;
    if (T - 1 > N) {
      float pmax = -INFINITY, pmin = INFINITY, D = 0.0f;
      for (int u = 1; u < T; ++u) {
        pmax = fmaxf(pmax, n_p[u]);
        pmin = fminf(pmin, n_p[u]);
        const float d = (float)(n_l[u] + 1);
        if (d > D) D = d;
      }
      if (!(D > 0.0f)) D = 1.0f;
      const float inv_rng = 1.0f / (pmax - pmin + 1e-12f);
      int cnt = 0;
      // S1: the B nodes of highest score
      for (int b = 0; b < N; ++b) {
        float bs = -INFINITY;
        int   bu = -1;
        for (int u = 1; u < T; ++u) {
          if (keep[u]) continue;
          const float pn = (n_p[u] - pmin) * inv_rng;
          const float lv = (float)(n_l[u] + 1) / D;
          const float sc = alpha * pn + (1.0f - alpha) * lv;
          if (sc > bs) { bs = sc; bu = u; }
        }
        if (bu < 0) break;
        keep[bu] = 1; ++cnt;
      }
      // S2: close under ancestors
      for (int u = 1; u < T; ++u) {
        if (!keep[u]) continue;
        int a = (int)n_par[u];
        while (a > 0 && !keep[a]) { keep[a] = 1; ++cnt; a = (int)n_par[a]; }
      }
      // S3: drop the shallowest leaf of least probability while over budget
      while (cnt > N) {
        int bu = -1, bd = 1 << 20;
        float bp = 0.0f;
        for (int u = 1; u < T; ++u) {
          if (!keep[u]) continue;
          bool leaf = true;
          for (int w = 1; w < T; ++w) if (keep[w] && (int)n_par[w] == u) { leaf = false; break; }
          if (!leaf) continue;
          const int d = (int)n_l[u] + 1;
          if ((float)d >= D - 1e-6f) continue;     // not shallower than the deepest level
          if (bu < 0 || d < bd || (d == bd && n_p[u] < bp)) { bu = u; bd = d; bp = n_p[u]; }
        }
        if (bu < 0) break;
        keep[bu] = 0; --cnt;
      }
      // S4: drop the leaf of least probability while over budget
      while (cnt > N) {
        int bu = -1;
        float bp = 0.0f;
        for (int u = 1; u < T; ++u) {
          if (!keep[u]) continue;
          bool leaf = true;
          for (int w = 1; w < T; ++w) if (keep[w] && (int)n_par[w] == u) { leaf = false; break; }
          if (!leaf) continue;
          if (bu < 0 || n_p[u] < bp) { bu = u; bp = n_p[u]; }
        }
        if (bu < 0) break;
        keep[bu] = 0; --cnt;
      }
    } else {
      for (int u = 1; u < T; ++u) keep[u] = 1;
    }

    // write the surviving nodes in original index order (topological: a parent precedes its child)
    int newidx[DTRW_MAX_N + 1];
    newidx[0] = 0;
    for (int u = 1; u < T; ++u) newidx[u] = 0;
    int j = 0;
    for (int u = 1; u < T; ++u) {
      if (!keep[u]) continue;
      newidx[u] = j + 1;                          // 1-based among the emitted nodes
      tok_out[(long long)s * out_ld + j] = n_tok[u];
      par_out[(long long)s * out_ld + j] = newidx[(int)n_par[u]];
      ++j;
    }
    for (; j < N; ++j) {                          // dry: token 0 under the previous node
      tok_out[(long long)s * out_ld + j] = 0;
      par_out[(long long)s * out_ld + j] = j;
    }
  }
}

__global__ __launch_bounds__(DTR_THREADS) void gen_dflash_wetap_kernel(
    const int* __restrict__ cand, const float* __restrict__ unary,
    const gen_u16* __restrict__ hp, const int* __restrict__ anchor,
    const gen_u16* __restrict__ pred, const gen_u16* __restrict__ succ,
    int* __restrict__ tok, int* __restrict__ par, int steps, int K, int R, int V, int N,
    float inv_temp, int cand_ld, int hp_ld, int out_ld, int anchor_stride, int wmin, int wmax,
    float gamma, float alpha) {
  gen_dflash_wetap_body(cand, unary, hp, anchor, pred, succ, tok, par, steps, K, R, V, N,
                        inv_temp, cand_ld, hp_ld, out_ld, anchor_stride, wmin, wmax, gamma, alpha);
}
__global__ __launch_bounds__(DTR_THREADS) void r4dchain_dflash_wetap(
    const int* __restrict__ cand, const float* __restrict__ unary,
    const gen_u16* __restrict__ hp, const int* __restrict__ anchor,
    const gen_u16* __restrict__ pred, const gen_u16* __restrict__ succ,
    int* __restrict__ tok, int* __restrict__ par, int steps, int K, int R, int V, int N,
    float inv_temp, int cand_ld, int hp_ld, int out_ld, int anchor_stride, int wmin, int wmax,
    float gamma, float alpha) {
  gen_chain_wait();
  gen_dflash_wetap_body(cand, unary, hp, anchor, pred, succ, tok, par, steps, K, R, V, N,
                        inv_temp, cand_ld, hp_ld, out_ld, anchor_stride, wmin, wmax, gamma, alpha);
  gen_chain_done();
}

// ============================================================== the plugin ABI entry point
enum { DT_CAND = 0, DT_UNARY, DT_HP, DT_ANCHOR, DT_PRED, DT_SUCC, DT_TOK, DT_PAR };

static long long dt_plane(const RadTensor* t, uint32_t dtype, long long width, long long rows) {
    if (!t || !t->data || t->rank != 2) return -1;
    if (t->dtype != dtype) return -1;
    if (t->shape[1] < width || t->shape[0] < rows) return -1;
    const long long pitch = gen_row_pitch(t);
    return (pitch >= width) ? pitch : -1;
}

extern "C" int gen_rad_dflash_tree(const RadArgs* a, RadStream st) {
    const RadTensor* cand = gen_opt(a, DT_CAND);
    const RadTensor* un   = gen_opt(a, DT_UNARY);
    const RadTensor* hp   = gen_opt(a, DT_HP);
    const RadTensor* anc  = gen_opt(a, DT_ANCHOR);
    const RadTensor* pr   = gen_opt(a, DT_PRED);
    const RadTensor* sc   = gen_opt(a, DT_SUCC);
    const RadTensor* tok  = gen_opt(a, DT_TOK);
    const RadTensor* par  = gen_opt(a, DT_PAR);
    if (!cand || !un || !anc || !pr || !sc || !tok || !par) return GEN_NO(RAD_E_INVAL);

    const long long steps = gen_geti_or(a, "steps", 0);
    const long long K     = gen_geti_or(a, "top_k", 0);
    const long long R     = gen_geti_or(a, "rank", 0);
    const long long V     = gen_geti_or(a, "n_vocab", 0);
    const long long N     = gen_geti_or(a, "nodes", steps);
    const double    temp  = rad_args_getf_or(a, "temp", 1.0);
    /* A chain prefix: the first nodes follow the greedy walk's child (the previous node's
     * best), the rest of the tree is best-first over what is left. 0 is the plain tree. */
    const long long cn    = gen_geti_or(a, "chain_nodes", 0);
    const int       cpre  = (int)(cn < 0 ? 0 : cn > N ? N : cn);
    /* λ: the frontier ranks by lp + λ·(l+1)/steps. 0 is the plain best-first tree. */
    const float     lam   = (float)rad_args_getf_or(a, "depth_bonus", 0.0);
    /* WETAP full form: wetap_wmax > 0 selects the layer-by-layer entropy-guided construction
     * with probability-depth joint pruning (arXiv 2612.21876); 0 is the best-first frontier. */
    const long long wmin  = gen_geti_or(a, "wetap_wmin", 0);
    const long long wmax  = gen_geti_or(a, "wetap_wmax", 0);
    const float     wgam  = (float)rad_args_getf_or(a, "wetap_gamma", 2.0);
    const float     walp  = (float)rad_args_getf_or(a, "wetap_alpha", 0.5);
    const bool      wetap = wmax > 0;
    /* M from the output plane, as dflash_select: the parameter is the band's bound. */
    if (tok->rank != 2 || par->rank != 2) return GEN_NO(RAD_E_SHAPE);
    const long long M = tok->shape[0];
    if (M <= 0 || steps <= 0 || K <= 0 || R <= 0 || V <= 0 || N <= 0) return GEN_NO(RAD_E_INVAL);
    if (K > DTR_MAX_K || R < DTR_WAVE || R > DTR_MAX_R || (R % DTR_WAVE) || N > DTR_MAX_N ||
        steps > DTR_MAX_N || !(temp > 0.0))
        return GEN_NO(RAD_E_SHAPE);

    const long long rows    = M * steps;
    const long long cand_ld = dt_plane(cand, RAD_I32, K, rows);
    const long long un_ld   = dt_plane(un,   RAD_F32, K, rows);
    const long long out_ld  = dt_plane(tok,  RAD_I32, N, M);
    const long long par_ld  = dt_plane(par,  RAD_I32, N, M);
    const bool      has_hp  = hp && hp->data;
    const long long hp_ld   = has_hp ? dt_plane(hp, RAD_BF16, R, rows) : 0;
    if (cand_ld < 0 || un_ld < 0 || hp_ld < 0 || out_ld < 0 || par_ld < 0) return GEN_NO(RAD_E_SHAPE);
    if (cand_ld != un_ld || out_ld != par_ld) return GEN_NO(RAD_E_STRIDE);
    if (pr->dtype != RAD_BF16 || sc->dtype != RAD_BF16) return GEN_NO(RAD_E_DTYPE);
    if (!gen_contig(pr) || !gen_contig(sc)) return GEN_NO(RAD_E_STRIDE);
    if (gen_numel(pr) < V * R || gen_numel(sc) < V * R) return GEN_NO(RAD_E_SHAPE);
    const long long astr = gen_geti_or(a, "anchor_stride", 1);
    if (anc->dtype != RAD_I32 && anc->dtype != RAD_U32) return GEN_NO(RAD_E_DTYPE);
    if (astr < 1 || !gen_contig(anc)) return GEN_NO(RAD_E_SHAPE);
    if (gen_numel(anc) < (M - 1) * astr + 1) return GEN_NO(RAD_E_SHAPE);

    const bool ch = gen_geti_or(a, "chain", 0) != 0 && M <= 64;
    if (wetap) {
      if (wmin < 1 || wmin > wmax || wmax > 32 || !(wgam > 0.0f) ||
          !(walp >= 0.0f && walp <= 1.0f))
        return GEN_NO(RAD_E_SHAPE);
      if (ch)
        hipLaunchKernelGGL(r4dchain_dflash_wetap, dim3((unsigned)M), dim3(DTR_THREADS), 0,
                           (hipStream_t)st,
                           (const int*)cand->data, (const float*)un->data,
                           has_hp ? (const gen_u16*)hp->data : nullptr, (const int*)anc->data,
                           (const gen_u16*)pr->data, (const gen_u16*)sc->data,
                           (int*)tok->data, (int*)par->data, (int)steps, (int)K, (int)R,
                           (int)V, (int)N, (float)(1.0 / temp), (int)cand_ld, (int)hp_ld,
                           (int)out_ld, (int)astr, (int)wmin, (int)wmax, wgam, walp);
      else
        hipLaunchKernelGGL(gen_dflash_wetap_kernel, dim3((unsigned)M), dim3(DTR_THREADS), 0,
                           (hipStream_t)st,
                           (const int*)cand->data, (const float*)un->data,
                           has_hp ? (const gen_u16*)hp->data : nullptr, (const int*)anc->data,
                           (const gen_u16*)pr->data, (const gen_u16*)sc->data,
                           (int*)tok->data, (int*)par->data, (int)steps, (int)K, (int)R,
                           (int)V, (int)N, (float)(1.0 / temp), (int)cand_ld, (int)hp_ld,
                           (int)out_ld, (int)astr, (int)wmin, (int)wmax, wgam, walp);
      return GEN_RAW((int)hipGetLastError());
    }
    hipLaunchKernelGGL((ch ? r4dchain_dflash_tree : gen_dflash_tree_kernel), dim3((unsigned)M),
                       dim3(DTR_THREADS), 0, (hipStream_t)st,
                       (const int*)cand->data, (const float*)un->data,
                       has_hp ? (const gen_u16*)hp->data : nullptr, (const int*)anc->data,
                       (const gen_u16*)pr->data, (const gen_u16*)sc->data,
                       (int*)tok->data, (int*)par->data, (int)steps, (int)K, (int)R, (int)V, (int)N,
                       (float)(1.0 / temp), (int)cand_ld, (int)hp_ld, (int)out_ld, (int)astr,
                       cpre, lam);
    return GEN_RAW((int)hipGetLastError());
}
