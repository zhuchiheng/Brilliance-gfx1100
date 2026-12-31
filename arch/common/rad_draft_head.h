/* rad_draft_head.h -- shared speculative-drafter head helpers:
 *
 *   DraftTopK    -- row_topk over a rank's vocab slice + optional TP all_gather of (id, val) pairs
 *                   + row_topk_merge (shortlist of R candidates) or pair_argmax (global top-1).
 *   DraftHeadQ2  -- optional 2-bit / 8-bit / bf16 draft head (weights, quant_act_i8 + gemm_nt_q or
 *                   gemm_nt / logits_gemm, optional logit_rerank, and DraftTopK).
 *
 * Used by DFlash2, DSpark, MTP-Q, MTP-HC, Gemma4-DFlash, Muse-DFlash and ERNIE-DSpark.
 */
#pragma once

#include "rad_arch.h"
#include "rad_linear.h"

#include <cstdio>

namespace rad { namespace arch {

/* ================================================================== DraftTopK */

struct DraftTopK {
    rad_op op_topk    = 0;
    rad_op op_topk_pre = 0;   /* the prefix head's row_topk (RAD_DF2_HEAD_ROWS); 0 when off */
    rad_op op_gather  = 0;   /* all_gather of (id, val) pairs when sharded */
    rad_op op_merge   = 0;   /* row_topk_merge (merge_topk) or pair_argmax (!merge_topk) */
    bool   sharded    = false;
    bool   pair_always = false;
    bool   merge_topk = false;
    /* Optional int32 [n_cols] table of the token ids the logits' columns stand for (a shortlist
     * head, ascending); row_topk reports them in place of column + vocab_off. */
    rad_buf ids = 0;

    /* The row_topk declaration shared by the full and the prefix head: the same op over `n_cols`
     * columns of `dlog`. When unsharded, vocab_off is omitted (an optional parameter present with
     * value 0 is a different declaration from an absent one). */
    rad_op topk_declare(RadBuilder* b, const Geom& g, int64_t max_m, int64_t n_cols, int64_t R,
                        const char* dtype, bool is_sharded,
                        rad_buf dlog, rad_buf idx, rad_buf val, rad_buf pair) {
        /* `ids`: the columns are a shortlist's token ids, not column + vocab_off; split, the pairs
         * carry them to the merge. */
        if (ids) {
            const rad_op op = RAD_OP(b, "row_topk",
                                     RAD_PARAMS(RAD_RANGE("M", 1, max_m), RAD_INT("N", n_cols),
                                                RAD_INT("R", R), RAD_STR("dtype", dtype)),
                                     RAD_NOWEIGHTS);
            return is_sharded ? rw(b, op, { dlog, ids }, { idx, val, pair })
                              : rw(b, op, { dlog, ids }, { idx, val });
        }
        return is_sharded
            ? rw(b, RAD_OP(b, "row_topk",
                    RAD_PARAMS(RAD_RANGE("M", 1, max_m), RAD_INT("N", n_cols),
                               RAD_INT("R", R), RAD_INT("vocab_off", g.vocab_off),
                               RAD_STR("dtype", dtype)),
                    RAD_NOWEIGHTS),
                 { dlog }, { idx, val, pair })
            : rw(b, RAD_OP(b, "row_topk",
                    RAD_PARAMS(RAD_RANGE("M", 1, max_m), RAD_INT("N", n_cols),
                               RAD_INT("R", R), RAD_STR("dtype", dtype)),
                    RAD_NOWEIGHTS),
                 { dlog }, { idx, val });
    }

    /* Top-R shortlist: row_topk (+ all_gather + row_topk_merge when sharded).
     * When unsharded, vocab_off is omitted (an optional parameter present with value 0 is a
     * different declaration from an absent one). Callers that declare logit_rerank between
     * row_topk and all_gather/row_topk_merge use declare_topk + declare_gather_merge. */
    int declare_topk(RadBuilder* b, const Geom& g, int64_t max_m, int64_t n_cols, int64_t R,
                     const char* dtype, bool is_sharded,
                     rad_buf dlog, rad_buf idx, rad_buf val, rad_buf pair) {
        sharded     = is_sharded;
        pair_always = false;
        merge_topk  = true;
        op_topk = topk_declare(b, g, max_m, n_cols, R, dtype, is_sharded, dlog, idx, val, pair);
        return op_topk ? RAD_OK : RAD_E_INVAL;
    }

    /* The prefix head's top-R (Strata 156ac50f): the same row_topk over the cap-wide plane
     * instead of the full head's. Does not touch sharded/pair_always/merge_topk -- the caller
     * declares the full head first and the prefix head mirrors it. The `ids` table is shared, so
     * a shortlist head with `ids` must keep the cap equal to n_cols. */
    int declare_topk_pre(RadBuilder* b, const Geom& g, int64_t max_m, int64_t n_cols, int64_t R,
                         const char* dtype, bool is_sharded,
                         rad_buf dlog, rad_buf idx, rad_buf val, rad_buf pair) {
        op_topk_pre = topk_declare(b, g, max_m, n_cols, R, dtype, is_sharded,
                                   dlog, idx, val, pair);
        return op_topk_pre ? RAD_OK : RAD_E_INVAL;
    }

    /* The top-R op a step issues: the prefix head's when the step reads the prefix plane and one
     * is declared, the full head's otherwise. */
    rad_op topk_op(bool head_pre) const { return head_pre && op_topk_pre ? op_topk_pre : op_topk; }

    int declare_gather_merge(RadBuilder* b, const Geom& g, int64_t max_m, int64_t R,
                             const char* merge_dtype, rad_buf pair, rad_buf gath,
                             rad_buf idx, rad_buf val) {
        if (!sharded) return RAD_OK;
        op_gather = rw(b, RAD_OP(b, "all_gather",
                           RAD_PARAMS(RAD_INT("world_size", g.world),
                                      RAD_INT("numel", max_m * R * 2),
                                      RAD_STR("dtype", "f32"),
                                      RAD_INT("row", R * 2)),
                           RAD_NOWEIGHTS),
                       { pair }, { gath });
        op_merge = rw(b, RAD_OP(b, "row_topk_merge",
                          RAD_PARAMS(RAD_RANGE("M", 1, max_m), RAD_INT("R", R),
                                     RAD_INT("world_size", g.world),
                                     RAD_STR("dtype", merge_dtype)),
                          RAD_NOWEIGHTS),
                      { gath }, { idx, val });
        return (op_gather && op_merge) ? RAD_OK : RAD_E_INVAL;
    }

    int declare_merge(RadBuilder* b, const Geom& g, int64_t max_m, int64_t n_cols, int64_t R,
                      const char* dtype, const char* merge_dtype, bool is_sharded,
                      rad_buf dlog, rad_buf idx, rad_buf val, rad_buf pair, rad_buf gath) {
        RAD_ARCH_TRY(declare_topk(b, g, max_m, n_cols, R, dtype, is_sharded, dlog, idx, val, pair));
        return declare_gather_merge(b, g, max_m, R, merge_dtype, pair, gath, idx, val);
    }

    /* Top-1 argmax:
     *   - sharded:     row_topk(R, vocab_off) -> all_gather -> pair_argmax -> out_tok
     *   - always_pair: row_topk(R)            -> pair_argmax               -> out_tok
     *   - otherwise:   row_topk(R = 1)                                     -> {out_tok, val} */
    int declare_argmax(RadBuilder* b, const Geom& g, int64_t max_m, int64_t n_cols, int64_t R,
                       const char* dtype, bool is_sharded, bool always_pair,
                       rad_buf dlog, rad_buf idx, rad_buf val, rad_buf pair, rad_buf gath,
                       rad_buf out_tok) {
        sharded     = is_sharded;
        pair_always = always_pair;
        merge_topk  = false;
        if (sharded) {
            op_topk = rw(b, RAD_OP(b, "row_topk",
                            RAD_PARAMS(RAD_RANGE("M", 1, max_m), RAD_INT("N", n_cols),
                                       RAD_INT("R", R), RAD_INT("vocab_off", g.vocab_off),
                                       RAD_STR("dtype", dtype)),
                            RAD_NOWEIGHTS),
                         { dlog }, { idx, val, pair });
            op_gather = rw(b, RAD_OP(b, "all_gather",
                               RAD_PARAMS(RAD_INT("world_size", g.world),
                                          RAD_INT("numel", max_m * R * 2),
                                          RAD_STR("dtype", "f32"),
                                          RAD_INT("row", R * 2)),
                               RAD_NOWEIGHTS),
                           { pair }, { gath });
            op_merge = rw(b, RAD_OP(b, "pair_argmax",
                            RAD_PARAMS(RAD_RANGE("M", 1, max_m), RAD_INT("n", g.world * R),
                                       RAD_STR("dtype", "f32")),
                            RAD_NOWEIGHTS),
                        { gath }, { out_tok });
            return (op_topk && op_gather && op_merge) ? RAD_OK : RAD_E_INVAL;
        }
        if (pair_always) {
            op_topk = rw(b, RAD_OP(b, "row_topk",
                            RAD_PARAMS(RAD_RANGE("M", 1, max_m), RAD_INT("N", n_cols),
                                       RAD_INT("R", R), RAD_STR("dtype", dtype)),
                            RAD_NOWEIGHTS),
                         { dlog }, { idx, val, pair });
            op_merge = rw(b, RAD_OP(b, "pair_argmax",
                            RAD_PARAMS(RAD_RANGE("M", 1, max_m), RAD_INT("n", R),
                                       RAD_STR("dtype", "f32")),
                            RAD_NOWEIGHTS),
                        { pair }, { out_tok });
            return (op_topk && op_merge) ? RAD_OK : RAD_E_INVAL;
        }
        op_topk = rw(b, RAD_OP(b, "row_topk",
                        RAD_PARAMS(RAD_RANGE("M", 1, max_m), RAD_INT("N", n_cols),
                                   RAD_INT("R", 1), RAD_STR("dtype", dtype)),
                        RAD_NOWEIGHTS),
                     { dlog }, { out_tok, val });
        return op_topk ? RAD_OK : RAD_E_INVAL;
    }

    void step_topk(RadCtx* c, int64_t S, rad_buf dlog, rad_buf idx, rad_buf val,
                   rad_buf pair, bool head_pre = false) const {
        const rad_op op = topk_op(head_pre);
        if (ids)
            RAD_ISSUE_N(c, op, S, brows(dlog, S), brows(idx, S), brows(val, S),
                        sharded ? brows(pair, S) : RAD_NONE, RAD_B(ids));
        else if (sharded || pair_always)
            RAD_ISSUE_N(c, op, S, brows(dlog, S), brows(idx, S), brows(val, S),
                        brows(pair, S));
        else
            RAD_ISSUE_N(c, op, S, brows(dlog, S), brows(idx, S), brows(val, S), RAD_NONE);
    }

    void step_merge(RadCtx* c, int64_t S, rad_buf pair, rad_buf gath, rad_buf idx,
                    rad_buf val) const {
        if (!op_merge) return;
        RAD_ISSUE(c, op_gather, brows(pair, S), brows(gath, S));
        RAD_ISSUE_N(c, op_merge, S, brows(gath, S), brows(idx, S), brows(val, S));
    }

    void step_argmax(RadCtx* c, int64_t S, rad_buf dlog, rad_buf idx, rad_buf val,
                     rad_buf pair, rad_buf gath, rad_buf out_tok) const {
        if (sharded) {
            RAD_ISSUE_N(c, op_topk, S, brows(dlog, S), brows(idx, S), brows(val, S),
                        brows(pair, S));
            RAD_ISSUE(c, op_gather, brows(pair, S), brows(gath, S));
            RAD_ISSUE_N(c, op_merge, S, brows(gath, S), brows(out_tok, S), RAD_NONE);
        } else if (pair_always) {
            RAD_ISSUE_N(c, op_topk, S, brows(dlog, S), brows(idx, S), brows(val, S),
                        brows(pair, S));
            RAD_ISSUE_N(c, op_merge, S, brows(pair, S), brows(out_tok, S), RAD_NONE);
        } else {
            RAD_ISSUE_N(c, op_topk, S, brows(dlog, S), brows(out_tok, S), brows(val, S),
                        RAD_NONE);
        }
    }
};

/* ================================================================== DraftHeadQ2 */

struct DraftHeadQ2 {
    enum { W2_GROUP = 128 };

    rad_weight w_dh      = 0;
    rad_weight w_dhs     = 0;
    bool       head_i8   = false;
    /* A bf16-scaled int8 head runs the i8a8 GEMM: one f32 scale per (row, 128 of K), from
     * quant_act_i8g -- quant_act_i8 writes a single scale a row, which i8a8 refuses. */
    bool       head_i8g  = false;
    /* The scheme an int8 head is declared under: `w8a8` for an F16 group scale, `i8a8` for a BF16
     * one. Set by declare_weights from the plane the container actually holds, read by
     * declare_gemm. See the note there. */
    const char* i8_scheme = "w8a8";
    bool       head_bf16 = false;
    rad_op     op_dquant  = 0;
    rad_op     op_dlogits = 0;
    /* The prefix head's GEMM (Strata 156ac50f, RAD_DF2_HEAD_ROWS); 0 when the feature is off. */
    rad_op     op_dlogits_pre = 0;
    rad_op     op_drerank = 0;
    DraftTopK  topk{};

    /* Declare the draft head weight views (caller has already called map_copy for `dhn`).
     *   - allow_i8_bf16: also accept symmetric i8[1x128] or plain bf16 encodings (DFlash2).
     *   - verify_u2:     strictly verify unrotated U2 + F16 scale + U8 zero per 128 (MTP-Q). */
    int declare_weights(RadBuilder* b, const char* dhn, const char* scale_name,
                        int64_t hrows, int64_t K, int shard, RadWeightGroup grp,
                        bool allow_i8_bf16 = false, bool verify_u2 = false) {
        head_i8 = false;
        head_bf16 = false;
        if (allow_i8_bf16) {
            RadEncoding dhe{};
            const bool head_known = weight_enc(b, dhn, &dhe);
            const RadEncPlane* sc = nullptr;
            head_i8 = head_known && rad_enc_is(&dhe, "affine") && dhe.n_planes == 2 &&
                      !dhe.transform[0] && dhe.plane[0].dtype == RAD_I8 &&
                      dhe.plane[0].block[1] == 1 &&
                      /* BRILLIANCE: a container converted with an earlier recipe holds this head
                       * as i8 with a bf16 scale (`output.weight` under rtn scale=bf16), and the
                       * declaration's job here is to accept the head as it is stored, not to
                       * prescribe its scale's width. f16 is what a fresh u2 convert writes; bf16
                       * is what an --in-place container inherits from its lm_head. */
                      (sc = rad_enc_plane(&dhe, "scale")) &&
                      (sc->dtype == RAD_F16 || sc->dtype == RAD_BF16) &&
                      sc->block[0] == 1 && sc->block[1] == W2_GROUP;
            if (head_i8) {
                w_dh  = decl_view(b, dhn, nullptr, "codes", RAD_I8, { hrows, K },
                                  RAD_ACCESS_PER_TOKEN, shard, grp);
                /* The view's dtype follows the plane that is actually there. */
                w_dhs = decl_view(b, scale_name, dhn, "scale", sc->dtype,
                                  { hrows, K / W2_GROUP }, RAD_ACCESS_PER_TOKEN, shard, grp);
                /* The scheme names the scale's width as well as the codes': `w8a8` is int8 codes
                 * with an F16 group scale (r3d_gemm_w8a8_nt_m64.hip checks BS->dtype == RAD_F16 and
                 * refuses anything else at issue), while a container's `output.weight` -- what an
                 * --in-place DFlash2 head copies -- carries a BF16 scale, which is `i8a8`'s
                 * (r3d_gemm_i8a8.hip checks RAD_BF16). Declaring w8a8 for a bf16-scaled head picks
                 * a kernel that then refuses the step. */
                i8_scheme = sc->dtype == RAD_BF16 ? "i8a8" : "w8a8";
                head_i8g  = sc->dtype == RAD_BF16;
            } else if (head_known && rad_enc_is(&dhe, "plain") && dhe.n_planes == 1 &&
                       dhe.plane[0].dtype == RAD_BF16) {
                head_bf16 = true;
                w_dh = decl_w(b, dhn, RAD_BF16, { hrows, K }, RAD_ACCESS_PER_TOKEN, shard, grp);
            } else {
                w_dh  = decl_view(b, dhn, nullptr, "codes", RAD_U2, { hrows, K },
                                  RAD_ACCESS_PER_TOKEN, shard, grp);
                w_dhs = decl_view(b, scale_name, dhn, "scale,zero", RAD_F16, { hrows, K },
                                  RAD_ACCESS_PER_TOKEN, shard, grp);
            }
            return (w_dh && (head_bf16 || w_dhs)) ? RAD_OK : RAD_E_INVAL;
        }
        if (verify_u2) {
            RadEncoding enc{}, expected = rad_enc_affine(RAD_U2, RAD_F16, 1, W2_GROUP);
            rad_enc_add_plane(&expected, "zero", RAD_U8, 1, W2_GROUP);
            if (!weight_enc(b, dhn, &enc) || !rad_enc_equal(&enc, &expected)) {
                std::fprintf(stderr, "radiance: %s requires unrotated U2 codes with an F16 scale "
                                     "and U8 zero per group of 128\n", dhn);
                return RAD_E_DTYPE;
            }
        }
        w_dh  = decl_view(b, dhn, nullptr, "codes", RAD_U2, { hrows, K },
                          RAD_ACCESS_PER_TOKEN, shard, grp);
        w_dhs = decl_view(b, scale_name, dhn, "scale,zero", RAD_F16, { hrows, K },
                          RAD_ACCESS_PER_TOKEN, shard, grp);
        return (w_dh && w_dhs) ? RAD_OK : RAD_E_INVAL;
    }

    int declare_gemm(RadBuilder* b, const Geom& g, int64_t max_m, int64_t hrows,
                     rad_buf x_in, rad_buf dq, rad_buf ds, rad_buf dsum, rad_buf dlog,
                     rad_weight w_thead = 0) {
        if (!head_bf16 && !w_thead)
            op_dquant = head_i8g
                ? rw(b, RAD_OP(b, "quant_act_i8g",
                          RAD_PARAMS(RAD_RANGE("M", 1, max_m), RAD_INT("n", g.n_embd),
                                     RAD_INT("group", W2_GROUP), RAD_STR("dtype", g.dtype)),
                          RAD_NOWEIGHTS),
                      { x_in }, { dq, ds })
                : rw(b, RAD_OP(b, "quant_act_i8",
                          RAD_PARAMS(RAD_RANGE("M", 1, max_m), RAD_INT("n", g.n_embd),
                                     RAD_INT("group", W2_GROUP), RAD_STR("dtype", g.dtype)),
                          RAD_NOWEIGHTS),
                      { x_in }, { dq, ds, dsum });
        op_dlogits = w_thead
            ? rw(b, RAD_OP(b, "logits_gemm",
                    RAD_PARAMS(RAD_RANGE("M", 1, max_m), RAD_INT("n_vocab", hrows),
                               RAD_INT("n_embd", g.n_embd), RAD_STR("dtype", g.dtype)),
                    RAD_WEIGHTS(w_thead)),
                 { x_in }, { dlog })
            : head_bf16
            ? rw(b, RAD_OP(b, "gemm_nt",
                    RAD_PARAMS(RAD_RANGE("M", 1, max_m), RAD_INT("N", hrows),
                               RAD_INT("K", g.n_embd), RAD_STR("dtype", g.dtype)),
                    RAD_WEIGHTS(w_dh)),
                 { x_in }, { dlog })
            : head_i8
            ? decl_gemm_q(b, max_m, hrows, g.n_embd, W2_GROUP, i8_scheme, w_dh, w_dhs,
                          { dq, ds }, dlog)
            : decl_gemm_q(b, max_m, hrows, g.n_embd, W2_GROUP, "w2a8", w_dh, w_dhs,
                          { dq, ds, dsum }, dlog);
        return (op_dlogits && (head_bf16 || w_thead || op_dquant)) ? RAD_OK : RAD_E_INVAL;
    }

    /* The prefix head's GEMM (Strata 156ac50f): the same declarations as declare_gemm over `hcap`
     * vocabulary rows instead of the full head. The quant_act op is shared -- its output width
     * does not depend on the head's width. Declared only when the caller has a cap below the full
     * head; op_dlogits_pre then serves the steps the scheduler leaves on the prefix. */
    int declare_gemm_pre(RadBuilder* b, const Geom& g, int64_t max_m, int64_t hcap,
                         rad_buf x_in, rad_buf dq, rad_buf ds, rad_buf dsum, rad_buf dlog_pre,
                         rad_weight w_thead = 0) {
        op_dlogits_pre = w_thead
            ? rw(b, RAD_OP(b, "logits_gemm",
                    RAD_PARAMS(RAD_RANGE("M", 1, max_m), RAD_INT("n_vocab", hcap),
                               RAD_INT("n_embd", g.n_embd), RAD_STR("dtype", g.dtype)),
                    RAD_WEIGHTS(w_thead)),
                 { x_in }, { dlog_pre })
            : head_bf16
            ? rw(b, RAD_OP(b, "gemm_nt",
                    RAD_PARAMS(RAD_RANGE("M", 1, max_m), RAD_INT("N", hcap),
                               RAD_INT("K", g.n_embd), RAD_STR("dtype", g.dtype)),
                    RAD_WEIGHTS(w_dh)),
                 { x_in }, { dlog_pre })
            : head_i8
            ? decl_gemm_q(b, max_m, hcap, g.n_embd, W2_GROUP, i8_scheme, w_dh, w_dhs,
                          { dq, ds }, dlog_pre)
            : decl_gemm_q(b, max_m, hcap, g.n_embd, W2_GROUP, "w2a8", w_dh, w_dhs,
                          { dq, ds, dsum }, dlog_pre);
        return op_dlogits_pre ? RAD_OK : RAD_E_INVAL;
    }

    int declare_rerank(RadBuilder* b, const Geom& g, int64_t max_m, int64_t R, int64_t n_vocab,
                       bool is_sharded, rad_weight w_lm, rad_buf x_in, rad_buf idx, rad_buf val,
                       rad_buf pair) {
        if (!w_lm) return RAD_OK;
        op_drerank = RAD_OP(b, "logit_rerank",
                        RAD_PARAMS(RAD_RANGE("M", 1, max_m), RAD_INT("R", R),
                                   RAD_INT("n_vocab", n_vocab), RAD_INT("n_embd", g.n_embd),
                                   RAD_INT("vocab_off", g.vocab_off), RAD_STR("dtype", g.dtype)),
                        RAD_WEIGHTS(w_lm));
        if (!op_drerank) return RAD_E_INVAL;
        rad_buf rd[2] = { x_in, idx };
        rad_buf wr[3] = { idx, val, pair };
        rad_op_reads (b, op_drerank, rd, 2);
        rad_op_writes(b, op_drerank, wr, is_sharded ? 3 : 2);
        return RAD_OK;
    }

    void step_logits(RadCtx* c, int64_t S, rad_buf x_in, rad_buf dq, rad_buf ds, rad_buf dsum,
                     rad_buf dlog, rad_weight w_thead = 0, bool head_pre = false) const {
        const rad_op op = head_pre && op_dlogits_pre ? op_dlogits_pre : op_dlogits;
        if (w_thead) {
            RAD_ISSUE_N(c, op, S, brows(x_in, S), RAD_W(w_thead), brows(dlog, S));
        } else if (head_bf16) {
            RAD_ISSUE_N(c, op, S, brows(x_in, S), RAD_W(w_dh), brows(dlog, S));
        } else if (head_i8g) {
            RAD_ISSUE_N(c, op_dquant, S, brows(x_in, S), brows(dq, S), brows(ds, S));
            RAD_ISSUE_N(c, op, S, brows(dq, S), brows(ds, S), RAD_W(w_dh), RAD_W(w_dhs),
                        brows(dlog, S), RAD_NONE, RAD_NONE);
        } else {
            RAD_ISSUE_N(c, op_dquant, S, brows(x_in, S), brows(dq, S), brows(ds, S), RAD_B(dsum));
            RAD_ISSUE_N(c, op, S, brows(dq, S), brows(ds, S), RAD_W(w_dh), RAD_W(w_dhs),
                        brows(dlog, S), head_i8 ? RAD_NONE : RAD_B(dsum), RAD_NONE);
        }
    }

    void step_topk_rerank_merge(RadCtx* c, int64_t S, rad_buf x_in, rad_buf dlog,
                                rad_buf idx, rad_buf val, rad_buf pair, rad_buf gath,
                                rad_weight w_lm = 0, bool head_pre = false) const {
        topk.step_topk(c, S, dlog, idx, val, pair, head_pre);
        if (op_drerank) {
            const RadOperand p_out = topk.sharded ? brows(pair, S) : RAD_NONE;
            RAD_ISSUE_N(c, op_drerank, S, brows(x_in, S), RAD_W(w_lm), brows(idx, S),
                        brows(idx, S), brows(val, S), p_out);
        }
        topk.step_merge(c, S, pair, gath, idx, val);
    }
};

} }  /* namespace rad::arch */
