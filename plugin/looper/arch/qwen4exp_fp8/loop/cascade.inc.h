/* Included in qwen4exp_fp8 after Model. See the upstream HC-Cascade v4.0 model card
 * and cascade_v4.py at 445767e4 for the inference equations. */
namespace {

constexpr int kCascadeStart = 12;
constexpr int kCascadeEnd = 40;
constexpr int kCascadeHopEnd = 28;
constexpr int kCascadeWidth = 2048;
constexpr int kCascadeWide = 4 * kCascadeWidth;
constexpr int kCascadeRanks = 65;

static int cascade_resolve(const RadBuildCtx* ctx, Model& m, const char* path) {
    const auto& g = m.g;
    if (g.world != 1 || g.n_layer != kCascadeEnd || g.n_embd != kCascadeWidth ||
        m.moecfg.n_expert_all != 256 || m.moecfg.top_k != 8 || !m.moecfg.norm_topk ||
        m.moecfg.calib || m.calib.on || ctx->max_tok <= 0) {
        std::fprintf(stderr, "radiance: HC-Cascade v4 requires Qwen4-35B-A3B at TP1, without calibration\n");
        return RAD_E_UNSUPPORTED;
    }
    std::string error;
    m.cascade.adapter = loopq::Adapter::open(path, &error, true);
    if (!m.cascade.adapter) {
        std::fprintf(stderr, "radiance: HC-Cascade v4: %s\n", error.c_str());
        return RAD_E_INVAL;
    }
    return RAD_OK;
}

static RadOperand cascade_ranks(rad_buf buf, int cols, int64_t rows) {
    return bcol_at(buf, 0, kCascadeRanks, 0, cols, rows);
}

static void cascade_refine(const void* arg, RadCtx* c, int site, int64_t, int64_t row, int64_t n) {
    if (site != kLoopFfnRouter) return;
    const auto& d = *static_cast<const CascadeLayer*>(arg);
    const auto logits = brow_slice(d.refined.w.logits, row, n, 256);
    const RadOperand t = cascade_ranks(d.rank, 16, n);
    RAD_ISSUE_N(c, d.refine_shrink, n, brows(d.unit, n), d.refine_down.operand(d.weights), t);
    RAD_ISSUE_N(c, d.refine_add, n, t, d.refine_up.operand(d.weights), RAD_NONE, logits,
                RAD_NONE, RAD_NONE);
}

static int cascade_declare(RadBuilder* b, const RadBuildCtx* ctx, Model& m) {
    auto& a = m.cascade;
    if (!a.adapter) return RAD_OK;
    if (m.hccfg.hc != 4 || a.adapter->n_tensors() != 200) {
        std::fprintf(stderr, "radiance: HC-Cascade v4 expects four residual streams and 200 tensors\n");
        return RAD_E_INVAL;
    }

    const int64_t rows = a.rows = std::min<int64_t>(m.moecfg.rows, 128);
    auto& nm = m.nm;
    /* These buffers are reused across layers and subranges of a batch. */
    a.unit = decl_b(b, nm.f("cascade_unit"), RAD_F32, {rows, kCascadeWide}, RAD_BUF_PERSIST);
    a.expert_unit = decl_b(b, nm.f("cascade_expert_unit"), RAD_F32, {rows, kCascadeWidth}, RAD_BUF_PERSIST);
    a.rank = decl_b(b, nm.f("cascade_rank"), RAD_F32, {rows, kCascadeRanks}, RAD_BUF_PERSIST);
    if (!a.unit || !a.expert_unit || !a.rank) return RAD_E_NOMEM;

    std::vector<float> weights;
    if (!ctx->shape_probe) weights.reserve(18202640);
    size_t weight_count = 0;
    auto append = [&](CascadeLayer::Matrix& dest, const std::string& name,
                      std::initializer_list<int64_t> shape) -> bool {
        const auto tensor = a.adapter->get_unmarked(name);
        if (!tensor.ok() || tensor.shape != std::vector<int64_t>(shape)) {
            std::fprintf(stderr, "radiance: HC-Cascade v4: missing or wrong shape for %s\n", name.c_str());
            return false;
        }
        dest = {weight_count, (int)tensor.numel()};
        weight_count += dest.elements;
        if (!ctx->shape_probe)
            weights.insert(weights.end(), tensor.data, tensor.data + dest.elements);
        return true;
    };
    auto norm = [&](rad_buf x, rad_buf y, int groups, rad_weight gain) {
        return rw(b, rad_decl_op(b, "hc_cascade_norm",
                   RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("K", kCascadeWidth),
                              RAD_INT("groups", groups), RAD_F64("eps", gain ? m.g.eps : 1e-6),
                              RAD_F64("wadd", gain ? m.g.wadd : 0.0)),
                   gain ? &gain : nullptr, gain ? 1 : 0),
                  {x}, {y});
    };
    auto shrink = [&](rad_buf x, int k, int rank, int gate = -1) {
        return rw(b, RAD_OP(b, "hc_cascade_shrink",
                   RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("K", k),
                              RAD_INT("R", rank), RAD_INT("gate", gate)), RAD_NOWEIGHTS),
                  {x}, {a.rank});
    };
    auto expand = [&](int mode, rad_buf x, rad_buf extra = 0) {
        return rw(b, RAD_OP(b, "hc_cascade_expand",
                   RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("mode", mode)), RAD_NOWEIGHTS),
                  {a.rank, x, extra}, {x});
    };

    a.layers.resize(kCascadeEnd - kCascadeStart);
    for (int i = kCascadeStart; i < kCascadeEnd; ++i) {
        const Layer& l = m.layers[i];
        auto& d = a.layers[i - kCascadeStart];
        const std::string ref = "router_refiners." + std::to_string(i) + '.';
        if (!append(d.refine_down, ref + "down_proj.weight", {16, kCascadeWide}) ||
            !append(d.refine_up, ref + "up_proj.weight", {256, 16}))
            return RAD_E_INVAL;
        d.unit = a.unit;
        d.rank = a.rank;
        d.refined = l.mlp;
        d.refined.router_fused_rows = 0;  /* the delta belongs between the router GEMM and top-k */
        d.refined.loop.fn = cascade_refine;
        d.refined.loop.u = &d;
        d.refine_shrink = shrink(a.unit, kCascadeWide, 16);
        d.refine_add = expand(0, d.refined.w.logits);
        /* Each stock layer has its own base norm weights. */
        d.refine_norm = norm(m.b_h, a.unit, 4, l.hc_ffn.w_norm);
        if (!d.refine_shrink || !d.refine_add || !d.refine_norm) return RAD_E_UNSUPPORTED;
        if (i >= kCascadeHopEnd) continue;

        const std::string hop = "hop2_cascades." + std::to_string(i) + '.';
        CascadeLayer::Matrix gate_w, gate_b;
        if (!append(d.query_down, hop + "query_down", {64, kCascadeWide}) ||
            !append(gate_w, hop + "u_gate_w", {kCascadeWide}) ||
            !append(d.query_up, hop + "query_up", {kCascadeWidth, 64}) ||
            !append(d.router_down, hop + "router_delta_down", {16, kCascadeWidth}) ||
            !append(d.router_up, hop + "router_delta_up", {256, 16}) ||
            !append(d.out_down, hop + "out_down", {32, kCascadeWidth}) ||
            !append(d.out_up, hop + "out_up", {2 * kCascadeWidth, 32}) ||
            !append(d.gate, hop + "g_hop2", {2, kCascadeWidth}) ||
            !append(gate_b, hop + "u_gate_b", {1}))
            return RAD_E_INVAL;
        d.query_down.elements += gate_w.elements;
        ++d.gate.elements;
        if (!ctx->shape_probe)
            for (int j = 0; j < d.gate.elements - 1; ++j)
                weights[d.gate.offset + j] = std::tanh(weights[d.gate.offset + j]);

        d.hop2 = l.mlp;
        auto& h = d.hop2;
        h.op_sgate = 0;
        h.gfold = false;
        h.gather_out_rows = h.gather_out_rows6 = 0;
        h.loop_reuse_route = 1;  /* the cascade supplies the IDs and scores in FP32 rank order */
        h.xp_next = nullptr;
        const auto& w = h.w;
        h.op_gather = rw(b, RAD_OP(b, h.gather_inv ? "moe_gather_inv" : "moe_gather",
                         RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", kCascadeWidth),
                                    RAD_INT("top_k", 8), RAD_STR("dtype", "bf16"),
                                    RAD_STR("act", "none")), RAD_NOWEIGHTS),
                         {w.edn, w.ew, h.gather_inv ? w.inv : w.sorted}, {w.h.x});
        if (!h.act_bf16() && !h.op_hq) {
            const char* quant = h.a8 ? "had_quant_act_i8g" :
                                h.c.expert_rot ? "had_quant_act_fp8" : "quant_act_fp8";
            h.op_hq = rw(b, RAD_OP(b, quant,
                           RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", kCascadeWidth),
                                      RAD_INT("group", h.gin_g), RAD_STR("dtype", "bf16")),
                           RAD_NOWEIGHTS), {w.h.x}, {h.gin_q, h.gin_s});
            if (!h.op_hq) return RAD_E_UNSUPPORTED;
        }
        d.query_shrink = shrink(a.unit, kCascadeWide, kCascadeRanks, 64);
        d.query_expand = expand(1, w.h.x, a.unit);
        d.router_shrink = shrink(w.h.x, kCascadeWidth, 16);
        d.router_select = rw(b, RAD_OP(b, "hc_cascade_expand",
                             RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("mode", 3)),
                             RAD_NOWEIGHTS), {a.rank, w.logits}, {w.ids, w.ew});
        d.output_norm = norm(w.h.x, a.expert_unit, 1, 0);
        d.output_shrink = shrink(a.expert_unit, kCascadeWidth, 32);
        d.inject = expand(2, m.b_h);
        if (!h.op_gather || !d.query_shrink || !d.query_expand || !d.router_shrink ||
            !d.router_select || !d.output_norm || !d.output_shrink || !d.inject)
            return RAD_E_UNSUPPORTED;
    }

    /* Normalize without the stock gain for the second hop. This op has the same layout for
     * every core layer and reads the stream after the shared+routed first-hop write. */
    const rad_op post_norm = norm(m.b_h, a.unit, 4, 0);
    if (!post_norm) return RAD_E_UNSUPPORTED;
    for (int i = kCascadeStart; i < kCascadeHopEnd; ++i)
        a.layers[i - kCascadeStart].post_norm = post_norm;
    /* Brilliance: the core hands each pass its rows' reasoning phase (abi/rad_reasoning_rows.h). */
    RAD_ARCH_TRY(rad_declare_reasoning_rows(b));
    if (ctx->shape_probe) return RAD_OK;
    const int64_t bytes = weights.size() * sizeof(float);
    a.device_weights = static_cast<float*>(rad_dev_alloc(bytes, RAD_MEM_DEVICE));
    if (!a.device_weights) return RAD_E_NOMEM;
    RadStream stream = nullptr;
    RAD_ARCH_TRY(rad_stream_create(&stream, 0));
    int status = rad_memcpy_async(a.device_weights, weights.data(), bytes, stream);
    if (status >= 0) status = rad_stream_sync(stream);
    rad_stream_destroy(stream);
    if (status < 0) return status;
    for (auto& d : a.layers) d.weights = a.device_weights;
    std::fprintf(stderr, "radiance: HC-Cascade v4 active for Qwen4 reasoning rows (TP1)\n");
    return RAD_OK;
}

static void cascade_ffn(RadCtx* c, Model& m, const RadBatch* batch, int li) {
    auto& a = m.cascade;
    const auto& d = a.layers[li - kCascadeStart];
    const auto& l = m.layers[li];
    const int64_t total = batch->n_tok;
    const uint8_t* const reasoning = rad_batch_reasoning_rows(batch);   /* non-null: step_serial */
    for (int64_t row = 0; row < total;) {
        const bool on = reasoning[row];
        const int64_t cut = batch->ckpt_cut > row ? batch->ckpt_cut : total;
        const int64_t end = std::min({total, cut, row + (on ? a.rows : d.refined.c.rows)});
        int64_t stop = row + 1;
        while (stop < end && bool(reasoning[stop]) == on) ++stop;
        const int64_t n = stop - row;
        const auto stream = brow_slice(m.b_h, row, n, kCascadeWide);
        const auto unit = brows(a.unit, n);
        if (on) {
            RAD_ISSUE_N(c, d.refine_norm, n, stream, RAD_W(l.hc_ffn.w_norm), unit);
            d.refined.pass(c, total, row, n);
        } else {
            l.mlp.pass(c, total, row, n);
        }
        l.hc_ffn.write(c, total, row, n);
        if (on && li < kCascadeHopEnd) {
            const auto& h = d.hop2;
            const auto x = brow_slice(h.w.h.x, row, n, kCascadeWidth);
            const auto logits = brow_slice(h.w.logits, row, n, 256);
            const auto expert_unit = brows(a.expert_unit, n);
            const auto narrow = cascade_ranks(a.rank, 16, n);
            const auto query = cascade_ranks(a.rank, kCascadeRanks, n);
            RAD_ISSUE_N(c, d.post_norm, n, stream, RAD_NONE, unit);
            RAD_ISSUE_N(c, d.query_shrink, n, unit, d.query_down.operand(d.weights), query);
            RAD_ISSUE_N(c, d.query_expand, n, cascade_ranks(a.rank, 64, n),
                        d.query_up.operand(d.weights), unit, x, RAD_NONE, RAD_NONE);
            RAD_ISSUE_N(c, h.op_router, n, x, RAD_W(h.w_router), logits);
            RAD_ISSUE_N(c, d.router_shrink, n, x, d.router_down.operand(d.weights), narrow);
            RAD_ISSUE_N(c, d.router_select, n, narrow, d.router_up.operand(d.weights), RAD_NONE, logits,
                        brow_slice(h.w.ids, row, n, 8), brow_slice(h.w.ew, row, n, 8));
            h.pass(c, total, row, n);
            RAD_ISSUE_N(c, d.output_norm, n, x, RAD_NONE, expert_unit);
            /* Carry the scalar uncertainty dot from the query in column 64 until injection. */
            RAD_ISSUE_N(c, d.output_shrink, n, expert_unit, d.out_down.operand(d.weights),
                        cascade_ranks(a.rank, 32, n));
            RAD_ISSUE_N(c, d.inject, n, query, d.out_up.operand(d.weights), d.gate.operand(d.weights),
                        stream, RAD_NONE, RAD_NONE);
        }
        row = stop;
    }
    l.mlp.route_report(c);
}

}  // namespace
