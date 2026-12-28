// gen_qsa_tree_table.hip - gen_rad_qsa_tree_table: widen one anchor selection into a tree verify's
// block list.
//
// A QSA tree verify step shares its anchor row's selection (the top-k complete blocks and the
// partial page, docs/QSA.md). The verify rows themselves are written by this step's `kv_store`
// into the blocks right after the anchor's partial page. `attn_paged_tree` reads a dense block
// list, so this op appends those blocks (from the sequence's block table) to the anchor's
// selection and writes the flat length the attention's causal mask uses: the anchor's prefix
// length plus this step's rows. `attn_paged_tree` then masks the rows inside the appended blocks
// by `spec_parent`.
#include "gen_common.h"
#include <cstdint>

namespace {

__global__ __launch_bounds__(256) void qsa_tree_table_kernel(
    const int32_t* __restrict__ sel,   /* [1, topk + 1] the anchor row's selection */
    const int32_t* __restrict__ nsel,  /* [1] its valid entries */
    const int32_t* __restrict__ bt,    /* [1, pitch] the sequence's block table (page ids) */
    const int32_t* __restrict__ used,  /* [1] context + rows: the attention's seqused */
    int32_t* __restrict__ out,         /* [1, blocks] */
    int32_t* __restrict__ out_used,    /* [1] */
    int ratio, int rows, int blocks, int pitch, int selw) {
    const int n = nsel[0];
    const int total = used[0];
    if (n < 1 || n > selw || n > blocks || ratio < 1 || rows < 1) return;
    const int ctx = total - rows;            /* the anchor is row 0 of the verify block */
    if (ctx < 0) return;
    /* qsa_select's seqused for the anchor at position p = ctx: the flat length of its selection
     * over `n` pages (the partial page last, p % ratio = ratio - 1 with none). */
    const int v = (n - 1) * ratio + (ctx % ratio) + 1;
    const int nblk = (v + rows + ratio - 1) / ratio;   /* pages the tree's keys occupy */
    if (nblk > blocks) return;
    const int cp = ctx / ratio;              /* the anchor's own block (the partial page) */
    for (int i = (int)threadIdx.x; i < n; i += (int)blockDim.x) out[i] = sel[i];
    for (int k = (int)threadIdx.x; k < nblk - n; k += (int)blockDim.x) {
        const int b = cp + 1 + k;
        out[n + k] = b < pitch ? bt[b] : -1;
    }
    /* The flat index of the anchor is v - 1 (qsa_select's seqused for that row is v), so the last
     * row's own index is v + rows - 2 and the attention's seqused is one less than the token
     * count: pos(r) = seqused - rows + r = v - 1 + r, the row's index in this list. */
    if (threadIdx.x == 0) out_used[0] = v + rows - 1;
}

}  // namespace

extern "C" int gen_rad_qsa_tree_table(const RadArgs* a, RadStream stream) {
    const RadTensor* sel  = gen_opt(a, 0);
    const RadTensor* nsel = gen_opt(a, 1);
    const RadTensor* bt   = gen_opt(a, 2);
    const RadTensor* used = gen_opt(a, 3);
    const RadTensor* out  = gen_opt(a, 4);
    const RadTensor* ou   = gen_opt(a, 5);
    if (!sel || !nsel || !bt || !used || !out || !ou) return GEN_NO(RAD_E_INVAL);
    if (sel->dtype != RAD_I32 || nsel->dtype != RAD_I32 || bt->dtype != RAD_I32 ||
        used->dtype != RAD_I32 || out->dtype != RAD_I32 || ou->dtype != RAD_I32)
        return GEN_NO(RAD_E_DTYPE);
    const long long ratio = gen_geti_or(a, "ratio", 0);
    const long long rows  = gen_geti_or(a, "rows", 0);
    const long long blocks = gen_numel(out);
    const long long selw = gen_numel(sel);
    const long long pitch = gen_dim(bt, 1);
    if (ratio < 1 || ratio > 64 || rows < 1 || rows > 64 || blocks < 1 || selw < 1 || selw > 4096 ||
        pitch < 1)
        return GEN_NO(RAD_E_SHAPE);
    if (gen_numel(nsel) < 1 || gen_numel(used) < 1 || gen_numel(ou) < 1)
        return GEN_NO(RAD_E_SHAPE);
    return GEN_EMIT(stream, qsa_tree_table_kernel, dim3(1), dim3(256), 0,
                    (const int32_t*)sel->data, (const int32_t*)nsel->data,
                    (const int32_t*)bt->data, (const int32_t*)used->data,
                    (int32_t*)out->data, (int32_t*)ou->data,
                    (int)ratio, (int)rows, (int)blocks, (int)pitch, (int)selw);
}
