/* tests/loop_graph_test.cpp -- the forked plugin's declared graph and issued steps, on the stock
 * tree's recording fakes (Radiance tests/arch_fakes.h): no GPU, no model file, no core.
 *
 * Built twice from this one source:
 *   loop_graph_test         over this project's fork (arch/qwen4exp_fp8/qwen4exp_fp8.cpp)
 *   loop_graph_test_stock   over the stock plugin (-DLOOP_GRAPH_STOCK), for the fingerprints only
 *
 * `--fingerprint [flash-next|qwen4-35b]` prints, for both geometries or the one named, for one, two and four ranks and for decode, prefill, mixed and
 * checkpoint-cut steps, a hash of everything declare recorded and a hash of every issue of the step
 * (op, row count, lane and every operand's kind, handle, offset, rows and columns).
 * tests/run_graph_tests.sh runs it on the stock build, on the fork with no adapter and on the fork
 * with the adapter at one pass, and requires the three outputs to be the same text: that is the
 * "T = 1 or no adapter is the stock program, op for op" gate, as far as it can be had without a
 * card.
 *
 * Without arguments (fork only) the cases declare with the real adapter at T = 2 and 3 and check
 * the looped step: the stock lint clean (no aliased transient, no operand past its buffer, no
 * buffer outside its planned life, every KV operand's layer bound), the number of adapter ops a
 * step issues, each pass's virtual layers in its KV operands, and the unfused router and shared
 * expert on exactly the looped passes and the coda.
 *
 * The loop cases use Flash Next geometry. The HC-Cascade cases use Qwen4-35B-A3B.
 */
#define RAD_ARCH_NO_EXPORTS 1

/* The fake hands out pinned host memory only; the fork uploads the adapter to "device" memory at
 * declare. Rename the fake's pair and wrap it. */
#define rad_dev_alloc rad_dev_alloc_fake_
#define rad_dev_free  rad_dev_free_fake_
#include "arch_fakes.h"
#undef rad_dev_alloc
#undef rad_dev_free

static long g_dev_live = 0;
extern "C" void* rad_dev_alloc(int64_t bytes, int kind) {
    if (kind == RAD_MEM_DEVICE) {
        ++g_dev_live;
        return bytes > 0 ? std::calloc(1, (size_t)bytes) : nullptr;
    }
    return rad_dev_alloc_fake_(bytes, kind);
}
extern "C" void rad_dev_free(void* p, int kind) {
    if (kind == RAD_MEM_DEVICE) { if (p) --g_dev_live; std::free(p); return; }
    rad_dev_free_fake_(p, kind);
}
extern "C" int  rad_stream_create(RadStream* out, int) { if (out) *out = nullptr; return RAD_OK; }
extern "C" void rad_stream_destroy(RadStream) {}
extern "C" const char* rad_dev_last_error(void) { return ""; }
/* Brilliance: the reasoning-row mask (abi/rad_reasoning_rows.h), which the core hands the looper
 * build in place of ABI 51's RadBatch::reasoning_h. The fake answers every pass with one mask. */
#include "rad_reasoning_rows.h"
static const uint8_t* g_fake_reasoning = nullptr;
static int g_fake_reasoning_declared = 0;
extern "C" int rad_declare_reasoning_rows(RadBuilder*) { ++g_fake_reasoning_declared; return RAD_OK; }
extern "C" const uint8_t* rad_batch_reasoning_rows(const RadBatch*) { return g_fake_reasoning; }

#ifdef LOOP_GRAPH_STOCK
#include LOOP_GRAPH_STOCK_SRC                             /* the Radiance checkout's, by full path */
#else
#include "qwen4exp_fp8/qwen4exp_fp8.cpp"                  /* this project's fork */
#endif

#include <unistd.h>

namespace {

/* The adapter: LOOP_TEST_ADAPTER in the environment, else the CMake cache variable (loop_tests.cmake);
 * without one the looped cases skip. RADIANCE_LOOP_ADAPTER is what the cases themselves set. */
#ifndef LOOP_TEST_ADAPTER_DEFAULT
#define LOOP_TEST_ADAPTER_DEFAULT ""
#endif
const char* adapter_path() {
    const char* e = std::getenv("LOOP_TEST_ADAPTER");
    return e && *e ? e : LOOP_TEST_ADAPTER_DEFAULT;
}
#define kAdapter adapter_path()

std::string layer_types(int count) {
    std::string s;
    for (int i = 0; i < count / 4; ++i)
        s += "linear_attention linear_attention linear_attention full_attention ";
    s.pop_back();
    return s;
}

struct Q4 {
    std::string lt;
    std::unique_ptr<MetaKV> mk;
    explicit Q4(bool flash = false) : lt(layer_types(flash ? 48 : 40)) {
        RadModelMeta m{};
        m.arch_id = "qwen4exp"; m.name = flash ? "test-flash-next" : "test-qwen4-35b"; m.quant = "";
        m.n_layers = flash ? 48 : 40; m.n_embd = flash ? 2560 : 2048;
        m.n_head = flash ? 24 : 16; m.n_head_kv = 2; m.head_dim = 256;
        m.n_ff = flash ? 640 : 512; m.n_vocab = 248320; m.n_ctx_train = 262144;
        m.rms_eps = 1e-6f; m.rope_theta = 1e7f; m.rope_scale = 1.0f;
        mk = std::make_unique<MetaKV>(m);
        const std::pair<const char*, const char*> kv[] = {
            { "full_attention_interval", "4" }, { "hc_count", "4" }, { "hc_lowrank", flash ? "320" : "256" },
            { "heads_per_ngram", "8" }, { "hidden_act", "silu" }, { "indexer_budget", "2048" },
            { "indexer_compress_ratio", "4" }, { "indexer_head_dim", "128" },
            { "indexer_n_heads", "4" }, { "layer_types", lt.c_str() },
            { "linear_conv_kernel_dim", "4" }, { "linear_key_head_dim", "128" },
            { "linear_num_key_heads", "16" }, { "linear_num_value_heads", flash ? "48" : "32" },
            { "linear_value_head_dim", "128" }, { "make_ngram_vocab_size_divisible_by", "512" },
            { "moe_intermediate_size", flash ? "640" : "512" }, { "mtp_num_hidden_layers", "1" },
            { "ngram_size", "3" }, { "ngram_vocab_size_base", flash ? "20000000" : "10000000" },
            { "num_experts", flash ? "512" : "256" }, { "num_experts_per_tok", flash ? "10" : "8" },
            { "output_gate_type", "sigmoid" }, { "partial_rotary_factor", "0.25" },
            { "ple_conv_kernel_size", "4" }, { "ple_embed_dim", flash ? "2560" : "2048" }, { "ple_layer_ids", "2" },
            { "shared_expert_intermediate_size", flash ? "640" : "512" }, { "split_ngram_parts", "128" },
            { "rope_parameters.partial_rotary_factor", "0.25" }, { "eos_token_id", "248044" },
        };
        for (const auto& p : kv) mk->set(p.first, p.second);
    }
    const RadModelMeta* meta() { return mk->meta(); }
};

/* IQR-V4's trellis form (u4 codes of the computed trellis under an f32 scale a row and one a
 * 128-K block, /fwht128), and the rotated int8 form of the rest of the trunk. */
RadEncoding iqr_enc(int64_t run) {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "trellis");
    rad_enc_add_plane(&e, "codes", RAD_U4, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_F32, 1, 0);
    const int t = rad_enc_add_table(&e, "trellis", RAD_I8, 1 << 16, 1);
    e.plane[t].block[0] = run;
    rad_enc_add_table(&e, "trellis.mad", RAD_U32, 2, 1);
    rad_enc_add_plane(&e, "scale.col", RAD_F32, 0, 128);
    rad_enc_copy_str(e.transform, "fwht128");
    return e;
}
/* IQ8R: rotated int8 RTN, group 128, fwht128, on the whole trunk and every routed expert. */
void iqr_like(RadBuilder* b) {
    RadEncoding r8 = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    rad_enc_copy_str(r8.transform, "fwht128");
    (void)iqr_enc;
    b->encs.clear();
    for (const char* t : { "ffn_gate_up_exps", "ffn_down_exps", "ffn_gate_up_shexp", "ssm_inz.weight",
                           "attn_qg.weight", "qsa_qk.weight", "attn_k.weight", "attn_v.weight",
                           "attn_output.weight", "ssm_out.weight", "ffn_down_shexp" })
        b->encs.push_back({ t, r8 });
}

RadBuildCtx q4_ctx(int rank, int world) {
    RadBuildCtx c = build_ctx(rank, world);
    c.max_tok = 2048; c.max_seqs = 8; c.max_spec = 3; c.max_ctx = 200000;
    return c;
}

uint64_t issue_hash(const std::vector<std::unique_ptr<RadCtx>>& v) {
    Fnv f;
    for (const auto& c : v) {
        f.i((int64_t)c->issues.size());
        for (const RecIssue& is : c->issues) {
            f.i(is.op).i(is.n).i(is.lane).i((int64_t)is.opd.size());
            for (const RadOperand& o : is.opd)
                f.i(o.kind).i(o.dtype).i(o.handle).i(o.raw != nullptr).i(o.offset).i(o.rows).i(o.cols);
        }
        f.i((int64_t)c->snaps.size()).i((int64_t)c->joins.size()).i((int64_t)c->copies.size());
    }
    return f.h;
}

struct StepCase { const char* name; std::vector<int> dq, pq; int32_t ctx; int64_t cut; };
const StepCase kSteps[] = {
    { "decode4",   { 1, 1, 1, 1 }, {},         0,    0 },
    { "verify",    { 4, 4 },       {},         0,    0 },
    { "prefill",   {},             { 64, 64 }, 9000, 0 },
    { "prefill1",  {},             { 96 },     0,    0 },
    { "mixed",     { 1, 4 },       { 6 },      300,  0 },
};

size_t count_issues(const RadBuilder& b, const RadCtx& c, const char* name) {
    size_t n = 0;
    for (const auto& i : c.issues)
        if (const RecOp* o = b.op_of(i.op); o && o->op == name) ++n;
    return n;
}

int fingerprint_main(const char* only) {
  /* Flash Next (the flash-next mode's model) and Qwen4-35B-A3B (HC-Cascade's); `only` names one. */
  for (bool flash : { true, false }) {
    if (only && std::strcmp(only, flash ? "flash-next" : "qwen4-35b") != 0) continue;
    Q4 q(flash);
    printf("geometry %s\n", flash ? "flash-next" : "qwen4-35b");
    for (int world : { 1, 2, 4 })
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            iqr_like(&b);
            RadBuildCtx ctx = q4_ctx(rank, world);
            const int rc = qwen4exp_fp8::declare(&b, q.meta(), &ctx);
            if (rc != RAD_OK) { printf("declare world %d rank %d: %d\n", world, rank, rc); return 1; }
            printf("world %d rank %d graph %016llx ops %zu bufs %zu weights %zu binds %zu "
                   "fused_router %d sh_fold %d\n", world, rank,
                   (unsigned long long)graph_hash(b), b.ops.size(), b.bufs.size(),
                   b.weights.size(), b.binds.size(), count_op(b, "router_gemm_topk_scatter"),
                   count_op(b, "gemm_nt_q_gated"));
            for (const StepCase& s : kSteps) {
                const auto k = kit(b, s.dq, s.pq, s.ctx);
                const auto v = run_passes(b, qwen4exp_fp8::step, { k.get() }, rank, world);
                const size_t lint = lint_step(b, view(v)).size();
                printf("world %d rank %d step %-9s issues %zu trace %016llx lint %zu fail %d\n",
                       world, rank, s.name, v[0]->issues.size(),
                       (unsigned long long)issue_hash(v), lint, v[0]->step_fail.empty() ? 0 : 1);
            }
        }
  }
    return 0;
}

}  /* namespace */

#ifndef LOOP_GRAPH_STOCK

namespace {

bool have_adapter() { return *kAdapter && access(kAdapter, R_OK) == 0; }

struct Env {
    Env(const char* adapter, int passes) {
        if (adapter) setenv("RADIANCE_LOOP_ADAPTER", adapter, 1);
        else unsetenv("RADIANCE_LOOP_ADAPTER");
        setenv("RADIANCE_LOOP_PASSES", std::to_string(passes).c_str(), 1);
    }
    ~Env() { unsetenv("RADIANCE_LOOP_ADAPTER"); unsetenv("RADIANCE_LOOP_PASSES"); }
};

/* The adapter ops of one trunk step of one MoE pass (every kit here is narrower than a pass):
 *   shrinks  per extra pass: entry 1 + mixers 1 + 16 layers x (in, out, ffn, down)
 *            coda: 8 layers x 4
 *   expands  per extra pass: entry 1 + 16 mixers + 12 delta nets x (in.x, ab, out) +
 *            4 attentions x (q|gate, k, v, o) + 16 x (router, shared gate_up, shared down)
 *            coda: 6 x 3 + 2 x 4 + 8 x 3 */
size_t want_shrinks(int T) { return (size_t)(T - 1) * (2 + 16 * 4) + 8 * 4; }
size_t want_expands(int T) {
    return (size_t)(T - 1) * (1 + 16 + 12 * 3 + 4 * 4 + 16 * 3) + (6 * 3 + 2 * 4 + 8 * 3);
}
/* A step of more than kLoopWideRows rows: a stacked output is one lora_expand a run of columns
 * that read one module (the delta net's in.x: q|k|v and z; the shared gate_up: gate and up; every
 * other output is one run, and the delta net's narrow a|b keeps its padded expand), and a mixer is
 * one loop_expand:
 *   expands  per extra pass: entry 1 + 12 delta nets x (2 + 1 + 1) + 4 attentions x 4 +
 *            16 x (router 1 + shared gate_up 2 + shared down 1); coda: 6 x 4 + 2 x 4 + 8 x 4 */
size_t want_wide_expands(int T) {
    return (size_t)(T - 1) * (1 + 12 * 4 + 4 * 4 + 16 * 4) + (6 * 4 + 2 * 4 + 8 * 4);
}
/* The same step at up to Loop::fused_rows rows, in loopk's one-launch forms:
 *   loop_lora_site  per extra pass: 16 layers x (in, out, router, down); coda: 8 x 4
 *   loop_expand     per extra pass: 16 mixers + 16 shared gate_up; coda: 8 shared gate_up
 *   lora_shrink     the entry's and the mixers' one stacked shrink a pass
 *   lora_expand     the entry's
 * 141 adapter launches a T = 2 decode step with the entry's norms and the anchor's copy (283 as
 * pairs). */
size_t want_sites(int T) { return (size_t)(T - 1) * (16 * 4) + 8 * 4; }
size_t want_applies(int T) { return (size_t)(T - 1) * (16 + 16) + 8; }

}  /* namespace */

TEST(the_looped_step_lints_clean_and_issues_the_adapter_at_one_two_and_four_ranks) {
    if (!have_adapter()) SKIP("no adapter (LOOP_TEST_ADAPTER)");
    Q4 q(true);
    /* `pairs` 1: RADIANCE_LOOP_FUSED_ROWS=0, libr4d's shrink / expand pair at every height.
     * `pairs` 2: RADIANCE_LOOP_PREFILL=0, a wide step without its own forms. */
    for (int pairs : { 0, 1, 2 })
    for (int T : { 2, 3 })
        for (int world : { 1, 2, 4 })
            for (int rank = 0; rank < world; ++rank) {
                if (pairs && (T != 2 || world != 2)) continue;
                Env env(kAdapter, T);
                if (pairs == 1) setenv("RADIANCE_LOOP_FUSED_ROWS", "0", 1);
                else unsetenv("RADIANCE_LOOP_FUSED_ROWS");
                if (pairs == 2) setenv("RADIANCE_LOOP_PREFILL", "0", 1);
                else unsetenv("RADIANCE_LOOP_PREFILL");
                RadBuilder b;
                iqr_like(&b);
                RadBuildCtx ctx = q4_ctx(rank, world);
                REQUIRE_EQ(qwen4exp_fp8::declare(&b, q.meta(), &ctx), RAD_OK);
                const qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
                REQUIRE(m.loop.on);
                CHECK_EQ(m.loop.T, T);
                CHECK(m.loop.dev != nullptr);
                CHECK(!m.pipe_on);
                /* Every extra pass binds the 16 core layers again: 12 delta nets in two groups,
                 * 4 attentions in three (K/V, the indexer's tail and its block keys). */
                size_t vbinds = 0;
                for (const auto& bd : b.binds) vbinds += bd.first >= qwen4exp_fp8::kLoopVlBase;
                CHECK_EQ(vbinds, (size_t)(T - 1) * (12 * 2 + 4 * 3));
                /* The loop's buffers are persistent, and nothing else was added to the arena. */
                for (const char* n : { "loop_anchor", "loop_cat", "loop_zmix", "loop_tent", "loop_t" }) {
                    const RecBuf* rb = find_b(b, n);
                    REQUIRE(rb != nullptr);
                    CHECK_EQ((int)rb->d.kind, (int)RAD_BUF_PERSIST);
                }
                for (const StepCase& s : kSteps) {
                    const auto k = kit(b, s.dq, s.pq, s.ctx);
                    const auto v = run_passes(b, qwen4exp_fp8::step, { k.get() }, rank, world);
                    CHECK_PASSES(b, v);
                    const RadCtx& c = *v[0];
                    /* A rank with no attention head computes no attention LoRA. */
                    const bool azero = m.g.attn_zero;
                    const size_t az2 = azero ? (size_t)(T - 1) * 4 * 2 + 2 * 2 : 0;
                    int64_t rows = 0;
                    for (int n : s.dq) rows += n;
                    for (int n : s.pq) rows += n;
                    const bool few = pairs != 1 && rows <= m.loop.fused_rows;
                    const bool wide = pairs != 2 && rows > qwen4exp_fp8::kLoopWideRows;
                    CHECK_EQ(m.loop.fused_rows, pairs == 1 ? 0 : 64);
                    CHECK_EQ(m.loop.wide, pairs != 2);
                    CHECK_EQ(m.loop.wide_mix, pairs != 2);
                    if (few) {
                        CHECK_EQ(count_issues(b, c, "loop_lora_site"), want_sites(T) - az2);
                        CHECK_EQ(count_issues(b, c, "loop_expand"), want_applies(T));
                        CHECK_EQ(count_issues(b, c, "lora_shrink"), (size_t)(T - 1) * 2);
                        CHECK_EQ(count_issues(b, c, "lora_expand"), (size_t)(T - 1));
                        /* the anchor's copy alone */
                        CHECK_EQ(count_issues(b, c, "loop_scale_cols"), (size_t)1);
                        if (T == 2 && !azero) {
                            size_t all = 0;
                            for (const char* n : { "loop_lora_site", "loop_expand", "lora_shrink",
                                                   "lora_expand", "loop_entry_pre", "loop_scale_cols" })
                                all += count_issues(b, c, n);
                            CHECK_EQ(all, (size_t)141);
                        }
                    } else if (wide) {
                        const size_t azx = azero ? (size_t)(T - 1) * 4 * 4 + 2 * 4 : 0;
                        CHECK_EQ(count_issues(b, c, "lora_shrink"), want_shrinks(T) - az2);
                        CHECK_EQ(count_issues(b, c, "lora_expand"), want_wide_expands(T) - azx);
                        CHECK_EQ(count_issues(b, c, "loop_lora_site"), (size_t)0);
                        CHECK_EQ(count_issues(b, c, "loop_expand"), (size_t)(T - 1) * 16);
                        CHECK_EQ(count_issues(b, c, "loop_scale_cols"), (size_t)1);
                        /* Only the delta nets' a|b still reads a stacked rank: every other
                         * expand takes one module's 16 columns of t (the entry's reads its own
                         * buffer whole). */
                        size_t stacked = 0;
                        for (const RecIssue& is : c.issues)
                            if (const RecOp* o = b.op_of(is.op); o && o->op == "lora_expand") {
                                stacked += is.opd[0].cols != 0 && is.opd[0].cols != 16;
                                /* A run narrows its output's columns only where the buffer is
                                 * [rows, columns] (a column view keeps the last dimension's
                                 * stride); a run that is the whole row is a row slice. */
                                const RadOperand& y = is.opd[4];
                                if (y.kind == RAD_OPK_BUF && y.cols > 0) {
                                    const RadBufDecl& d = b.bufs[(size_t)y.handle - 1].d;
                                    CHECK_EQ((int)d.rank, 2);
                                    CHECK(y.cols < d.shape[1]);
                                }
                            }
                        CHECK_EQ(stacked, (size_t)(T - 1) * 12 + 6);
                    } else {
                        const size_t sh = want_shrinks(T) - az2;
                        const size_t ex = want_expands(T) - (azero ? (size_t)(T - 1) * 4 * 4 + 2 * 4 : 0);
                        CHECK_EQ(count_issues(b, c, "lora_shrink"), sh);
                        CHECK_EQ(count_issues(b, c, "lora_expand"), ex);
                        CHECK_EQ(count_issues(b, c, "loop_lora_site"), (size_t)0);
                        CHECK_EQ(count_issues(b, c, "loop_expand"), (size_t)0);
                        /* The anchor's copy and a scale in front of every looped layer-pass. */
                        CHECK_EQ(count_issues(b, c, "loop_scale_cols"), (size_t)1 + (size_t)(T - 1) * 16);
                    }
                    CHECK_EQ(count_issues(b, c, "loop_entry_pre"), (size_t)(T - 1));
                    /* Each pass's KV operands name its own virtual layers, each of them, and no
                     * real core layer is issued against more than once. */
                    std::map<int64_t, int> kv_layers;
                    for (const RecIssue& is : c.issues)
                        for (const RadOperand& o : is.opd)
                            if (o.kind == RAD_OPK_KV) ++kv_layers[o.offset];
                    for (int p = 1; p < T; ++p)
                        for (int l = 16; l < 32; ++l) {
                            const int vl = qwen4exp_fp8::loop_vl(p, l, 16, 16);
                            if (azero && (l % 4) == 3) {
                                /* the indexer still keeps its keys for the pass */
                                CHECK(kv_layers.count(vl) != 0);
                                continue;
                            }
                            CHECK(kv_layers.count(vl) != 0);
                            CHECK_EQ(kv_layers[vl], kv_layers[l]);
                        }
                    if (::radtest::failures() != 0) return;
                }
                unsetenv("RADIANCE_LOOP_FUSED_ROWS");
                unsetenv("RADIANCE_LOOP_PREFILL");
            }
    CHECK(true);
}

/* The looped passes and the coda take the unfused router and the unfused shared gate_up (the
 * LoRA targets' outputs exist as buffers there); every other layer-pass keeps the fused forms. */
TEST(only_the_looped_passes_and_the_coda_unfuse_the_router_and_the_shared_expert) {
    if (!have_adapter()) SKIP("no adapter (LOOP_TEST_ADAPTER)");
    Q4 q(true);
    for (int T : { 1, 2, 3 }) {
        Env env(kAdapter, T);
        RadBuilder b;
        iqr_like(&b);
        RadBuildCtx ctx = q4_ctx(0, 2);
        REQUIRE_EQ(qwen4exp_fp8::declare(&b, q.meta(), &ctx), RAD_OK);
        const auto k = kit(b, { 1, 1 }, {});
        const auto v = run_passes(b, qwen4exp_fp8::step, { k.get() }, 0, 2);
        CHECK_PASSES(b, v);
        const RadCtx& c = *v[0];
        const size_t looped = T > 1 ? (size_t)(T - 1) * 16 + 8 : 0;
        const size_t fused_r = count_issues(b, c, "router_gemm_topk_scatter");
        const size_t fused_s = count_issues(b, c, "gemm_nt_q_gated");
        fprintf(stderr, "  T %d: fused routers %zu, shared folds %zu, issues %zu, adapter on the "
                        "card %.1f MiB\n", T, fused_r, fused_s, c.issues.size(),
                (double)qwen4exp_fp8::g_model[0].loop.dev_bytes / (1024.0 * 1024.0));
        if (count_op(b, "router_gemm_topk_scatter") > 0) CHECK_EQ(fused_r, (size_t)48 - (T > 1 ? 8 : 0));
        if (count_op(b, "gemm_nt_q_gated") > 0) CHECK_EQ(fused_s, (size_t)48 - (T > 1 ? 8 : 0));
        (void)looped;
        CHECK_EQ(qwen4exp_fp8::g_model[0].loop.on, T > 1);
    }
}

/* The control vector's projection follows every pass's feed-forward write by default (Strata),
 * and only pass 0's under RADIANCE_LOOP_CVEC=pass0. */
TEST(the_control_vector_follows_every_pass_unless_asked_for_pass_zero) {
    if (!have_adapter()) SKIP("no adapter (LOOP_TEST_ADAPTER)");
    Q4 q(true);
    static float dirs[48 * 2560];
    static float scales[48];
    for (int l = 4; l <= 36; ++l) scales[l] = 1.0f;
    RadControlVector cv{};
    cv.dir = dirs; cv.scales = scales; cv.n_embd = 2560; cv.n_layers = 48;
    for (int mode = 0; mode < 2; ++mode) {
        Env env(kAdapter, 3);
        if (mode == 1) setenv("RADIANCE_LOOP_CVEC", "pass0", 1);
        RadBuilder b;
        iqr_like(&b);
        RadBuildCtx ctx = q4_ctx(0, 2);
        ctx.cvec = &cv;
        const int rc = qwen4exp_fp8::declare(&b, q.meta(), &ctx);
        unsetenv("RADIANCE_LOOP_CVEC");
        REQUIRE_EQ(rc, RAD_OK);
        auto k = kit(b, { 1, 1 }, {});
        k->b.control_vector = 1;
        const auto v = run_passes(b, qwen4exp_fp8::step, { k.get() }, 0, 2);
        CHECK(steps_ok(v));
        /* Layers 4..36 are steered: 33 once, and the 16 core layers again in each of 2 passes. */
        CHECK_EQ(count_issues(b, *v[0], "hc_project"), (size_t)33 + (mode == 0 ? 2 * 16 : 0));
    }
}

/* A re-declare frees the rank's upload; a sizing declare uploads nothing and declares the same
 * program. */
TEST(a_sizing_declare_matches_the_real_one_and_uploads_nothing) {
    if (!have_adapter()) SKIP("no adapter (LOOP_TEST_ADAPTER)");
    Q4 q(true);
    Env env(kAdapter, 2);
    RadBuilder b;
    iqr_like(&b);
    RadBuildCtx ctx = q4_ctx(0, 2);
    REQUIRE_EQ(qwen4exp_fp8::declare(&b, q.meta(), &ctx), RAD_OK);
    /* The slot's upload, whatever an earlier case left in it having been freed. */
    const long live0 = g_dev_live - 1;
    RadBuilder bp;
    iqr_like(&bp);
    RadBuildCtx pc = q4_ctx(0, 2);
    pc.shape_probe = 1;
    REQUIRE_EQ(qwen4exp_fp8::declare(&bp, q.meta(), &pc), RAD_OK);
    CHECK_EQ(g_dev_live, live0 + 1);
    CHECK_EQ(graph_hash(bp), graph_hash(b));
    CHECK(qwen4exp_fp8::g_model[0].loop.dev != nullptr);     /* the real declare's, untouched */
    RadBuilder b2;
    iqr_like(&b2);
    REQUIRE_EQ(qwen4exp_fp8::declare(&b2, q.meta(), &ctx), RAD_OK);
    CHECK_EQ(g_dev_live, live0 + 1);
}

/* v4's forward math (RADIANCE_LOOP_V4=1, the sidecar's delta_rms_match): the entry's expand and
 * every mixer become a loop_expand into the f32 delta plane plus one loop_rms_mix; nothing else
 * of the step changes. */
TEST(v4_math_issues_an_rms_matched_update_per_mixer_and_entry) {
    if (!have_adapter()) SKIP("no adapter (LOOP_TEST_ADAPTER)");
    Q4 q(true);
    for (int fr : { 64, 0 })
    for (int T : { 2, 3 })
        for (int world : { 1, 2 })
            for (int rank = 0; rank < world; ++rank) {
                Env env(kAdapter, T);
                setenv("RADIANCE_LOOP_V4", "1", 1);
                setenv("RADIANCE_LOOP_FUSED_ROWS", std::to_string(fr).c_str(), 1);
                RadBuilder b;
                iqr_like(&b);
                RadBuildCtx ctx = q4_ctx(rank, world);
                const int rc = qwen4exp_fp8::declare(&b, q.meta(), &ctx);
                unsetenv("RADIANCE_LOOP_V4");
                unsetenv("RADIANCE_LOOP_FUSED_ROWS");
                REQUIRE_EQ(rc, RAD_OK);
                const qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
                REQUIRE(m.loop.on);
                CHECK(m.loop.v4);
                const RecBuf* rb = find_b(b, "loop_delta");
                REQUIRE(rb != nullptr);
                CHECK_EQ((int)rb->d.kind, (int)RAD_BUF_PERSIST);
                for (const StepCase& s : kSteps) {
                    const auto k = kit(b, s.dq, s.pq, s.ctx);
                    const auto v = run_passes(b, qwen4exp_fp8::step, { k.get() }, rank, world);
                    CHECK_PASSES(b, v);
                    const RadCtx& c = *v[0];
                    int64_t rows = 0;
                    for (int n : s.dq) rows += n;
                    for (int n : s.pq) rows += n;
                    const bool few = fr > 0 && rows <= m.loop.fused_rows;
                    const bool azero = m.g.attn_zero;
                    const size_t az2 = azero ? (size_t)(T - 1) * 4 * 2 + 2 * 2 : 0;
                    CHECK_EQ(count_issues(b, c, "loop_rms_mix"), (size_t)(T - 1) * 17);
                    CHECK_EQ(count_issues(b, c, "loop_entry_pre"), (size_t)(T - 1));
                    /* The anchor's copy alone: no mixer scales the stream on its own. */
                    CHECK_EQ(count_issues(b, c, "loop_scale_cols"), (size_t)1);
                    if (few) {
                        CHECK_EQ(count_issues(b, c, "loop_lora_site"), want_sites(T) - az2);
                        /* the shared gate_up applies + every mixer's and the entry's delta */
                        CHECK_EQ(count_issues(b, c, "loop_expand"),
                                 (size_t)(T - 1) * (16 + 16 + 1) + 8);
                        CHECK_EQ(count_issues(b, c, "lora_expand"), (size_t)0);
                    }
                    if (::radtest::failures() != 0) return;
                }
            }
    CHECK(true);
}

/* RADIANCE_LOOP_ONEPASS=1 at T = 1: the adapter's LoRAs over the core (pass slot (0, 0)) and the
 * coda in one pass, on the real layer ids: no extra KV, no entry, mixer or anchor copy. */
TEST(one_pass_mode_runs_the_loras_once_on_the_real_layers) {
    if (!have_adapter()) SKIP("no adapter (LOOP_TEST_ADAPTER)");
    Q4 q(true);
    for (int world : { 1, 2, 4 })
        for (int rank = 0; rank < world; ++rank) {
            Env env(kAdapter, 1);
            setenv("RADIANCE_LOOP_ONEPASS", "1", 1);
            RadBuilder b;
            iqr_like(&b);
            RadBuildCtx ctx = q4_ctx(rank, world);
            const int rc = qwen4exp_fp8::declare(&b, q.meta(), &ctx);
            unsetenv("RADIANCE_LOOP_ONEPASS");
            REQUIRE_EQ(rc, RAD_OK);
            const qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
            REQUIRE(m.loop.on);
            CHECK(m.loop.onepass);
            CHECK_EQ(m.loop.T, 1);
            size_t vbinds = 0;
            for (const auto& bd : b.binds) vbinds += bd.first >= qwen4exp_fp8::kLoopVlBase;
            CHECK_EQ(vbinds, (size_t)0);
            CHECK(find_b(b, "loop_anchor") == nullptr);
            for (const StepCase& s : kSteps) {
                const auto k = kit(b, s.dq, s.pq, s.ctx);
                const auto v = run_passes(b, qwen4exp_fp8::step, { k.get() }, rank, world);
                CHECK_PASSES(b, v);
                const RadCtx& c = *v[0];
                int64_t rows = 0;
                for (int n : s.dq) rows += n;
                for (int n : s.pq) rows += n;
                const bool azero = m.g.attn_zero;
                const size_t az2 = azero ? (size_t)4 * 2 + 2 * 2 : 0;
                CHECK_EQ(count_issues(b, c, "loop_entry_pre"), (size_t)0);
                CHECK_EQ(count_issues(b, c, "loop_scale_cols"), (size_t)0);
                if (rows <= m.loop.fused_rows)
                    CHECK_EQ(count_issues(b, c, "loop_lora_site"), (size_t)16 * 4 + 8 * 4 - az2);
                for (const RecIssue& is : c.issues)
                    for (const RadOperand& o : is.opd)
                        if (o.kind == RAD_OPK_KV) CHECK(o.offset < qwen4exp_fp8::kLoopVlBase);
                if (::radtest::failures() != 0) return;
            }
        }
    CHECK(true);
}

/* ---- multi-block adapters (docs/LOOP.md, Multi-block): LOOP_TEST_MB_ADAPTERS, a colon-separated list of
 * make_random_adapter.py --blocks files (mb-*.safetensors); without one these cases
 * skip. The expectations come from each file's own sidecar. */
#ifndef LOOP_TEST_MB_ADAPTERS_DEFAULT
#define LOOP_TEST_MB_ADAPTERS_DEFAULT ""
#endif
namespace {

std::vector<std::string> mb_adapters() {
    const char* e = std::getenv("LOOP_TEST_MB_ADAPTERS");
    const std::string all = e && *e ? e : LOOP_TEST_MB_ADAPTERS_DEFAULT;
    std::vector<std::string> out;
    size_t a = 0;
    while (a <= all.size()) {
#if defined(_WIN32)
        size_t z = all.find(';', a);   /* Brilliance: ':' is in every drive-letter path */
#else
        size_t z = all.find(':', a);
#endif
        if (z == std::string::npos) z = all.size();
        const std::string p = all.substr(a, z - a);
        if (!p.empty() && access(p.c_str(), R_OK) == 0) out.push_back(p);
        a = z + 1;
    }
    return out;
}

struct MbEnv {
    MbEnv(const std::string& adapter, int v4, const char* block_passes = nullptr) {
        setenv("RADIANCE_LOOP_ADAPTER", adapter.c_str(), 1);
        unsetenv("RADIANCE_LOOP_PASSES");
        setenv("RADIANCE_LOOP_V4", std::to_string(v4).c_str(), 1);
        if (block_passes) setenv("RADIANCE_LOOP_BLOCK_PASSES", block_passes, 1);
        else unsetenv("RADIANCE_LOOP_BLOCK_PASSES");
    }
    ~MbEnv() {
        for (const char* k : { "RADIANCE_LOOP_ADAPTER", "RADIANCE_LOOP_PASSES", "RADIANCE_LOOP_V4",
                               "RADIANCE_LOOP_BLOCK_PASSES" })
            unsetenv(k);
    }
};

/* What a multi-block adapter's step must issue, from its sidecar (and the block passes in use). */
struct MbWant {
    struct Blk { int start, end, T, off; bool one; int n() const { return end - start; } };
    std::vector<Blk> blk;
    int coda_start = 0, n_coda = 0;
    size_t extra = 0, passes = 0, looping = 0;      /* sum (T-1) n, sum (T-1), looping blocks */
    size_t lp = 0, lp_full = 0;                     /* LoRA'd layer-passes, of them attention */
    size_t mix = 0, one_n = 0, vbinds = 0;          /* sum (T-1) n mixers, one-pass layers */

    static bool full(int l) { return (l % 4) == 3; }
    MbWant(const loopq::Config& c, const std::vector<int>& T) {
        int off = 0;
        for (size_t k = 0; k < c.blocks.size(); ++k) {
            const loopq::BlockCfg& bc = c.blocks[k];
            Blk b{ bc.core_start, bc.core_end, T[k], off, T[k] == 1 };
            blk.push_back(b);
            off += (b.T - 1) * b.n();
            extra += (size_t)((b.T - 1) * b.n());
            passes += (size_t)(b.T - 1);
            looping += b.T > 1;
            mix += (size_t)((b.T - 1) * b.n());
            if (b.one) one_n += (size_t)b.n();
            const int reps = b.one ? 1 : b.T - 1;
            for (int l = b.start; l < b.end; ++l) {
                lp += (size_t)reps;
                lp_full += full(l) ? (size_t)reps : 0;
                vbinds += (size_t)(b.T - 1) * (full(l) ? 3 : 2);
            }
        }
        coda_start = c.coda_start;
        n_coda = c.coda_layers;
        for (int l = coda_start; l < coda_start + n_coda; ++l) { ++lp; lp_full += full(l); }
    }
};

}  /* namespace */

/* Several loop blocks: each block's passes bind its own virtual layers (disjoint ranges, one after
 * the other from 64), each looping block copies its own anchor behind the stream that enters it
 * (behind the previous block's last pass), a block of one pass issues only its LoRAs on the real
 * layers, and the op counts are the per-block sums of the single block's. */
TEST(multi_block_adapters_issue_each_block_its_own_passes_and_virtual_layers) {
    const std::vector<std::string> ads = mb_adapters();
    if (ads.empty()) SKIP("no multi-block adapter (LOOP_TEST_MB_ADAPTERS)");
    Q4 q(true);
    for (const std::string& path : ads) {
        std::string err;
        const auto ad = loopq::Adapter::open(path, &err);
        REQUIRE(ad != nullptr);
        const loopq::Config& cfg = ad->cfg();
        REQUIRE(cfg.multi);
        std::vector<int> T0;
        for (const auto& bc : cfg.blocks) T0.push_back(bc.passes);
        fprintf(stderr, "  %s: %zu blocks\n", path.c_str(), cfg.blocks.size());
        for (int v4 : { 0, 1 })
        for (int world : { 1, 2 })
            for (int rank = 0; rank < world; ++rank) {
                MbEnv env(path, v4);
                const MbWant w(cfg, T0);
                RadBuilder b;
                iqr_like(&b);
                RadBuildCtx ctx = q4_ctx(rank, world);
                REQUIRE_EQ(qwen4exp_fp8::declare(&b, q.meta(), &ctx), RAD_OK);
                const qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
                REQUIRE(m.loop.on);
                CHECK_EQ((int)m.loop.v4, v4);
                REQUIRE_EQ(m.loop.blocks.size(), w.blk.size());
                for (size_t k = 0; k < w.blk.size(); ++k) {
                    const auto& K = m.loop.blocks[k];
                    CHECK_EQ(K.start, w.blk[k].start);
                    CHECK_EQ(K.end, w.blk[k].end);
                    CHECK_EQ(K.T, w.blk[k].T);
                    CHECK_EQ(K.vl_off, w.blk[k].off);
                    CHECK_EQ(K.onepass, w.blk[k].one);
                    /* Each looping block's anchor is its own persistent buffer. */
                    if (K.T > 1) {
                        REQUIRE(K.b_anchor != 0);
                        CHECK_EQ((int)b.bufs[(size_t)K.b_anchor - 1].d.kind, (int)RAD_BUF_PERSIST);
                        for (size_t j = 0; j < k; ++j)
                            CHECK(m.loop.blocks[j].b_anchor != K.b_anchor);
                    } else {
                        CHECK(K.b_anchor == 0);
                    }
                }
                CHECK_EQ(m.loop.coda_start, w.coda_start);
                /* The extra layers, sum (T_k - 1) n_k of them, stay below the vision tower's
                 * groups (n_layer + 64). */
                CHECK(w.extra <= (size_t)48);
                size_t vbinds = 0;
                for (const auto& bd : b.binds) {
                    vbinds += bd.first >= qwen4exp_fp8::kLoopVlBase;
                    CHECK(bd.first < qwen4exp_fp8::kLoopVlBase + (int)w.extra ||
                          bd.first < qwen4exp_fp8::kLoopVlBase);
                }
                CHECK_EQ(vbinds, w.vbinds);
                for (const StepCase& s : kSteps) {
                    const auto k = kit(b, s.dq, s.pq, s.ctx);
                    const auto v = run_passes(b, qwen4exp_fp8::step, { k.get() }, rank, world);
                    CHECK_PASSES(b, v);
                    const RadCtx& c = *v[0];
                    int64_t rows = 0;
                    for (int n : s.dq) rows += n;
                    for (int n : s.pq) rows += n;
                    const bool few = rows <= m.loop.fused_rows;
                    const bool azero = m.g.attn_zero;
                    const size_t az2 = azero ? w.lp_full * 2 : 0;
                    CHECK_EQ(count_issues(b, c, "loop_entry_pre"), w.passes);
                    /* One anchor copy a looping block; no mixer scales on its own (the one-launch
                     * forms at these heights, or v4). */
                    CHECK_EQ(count_issues(b, c, "loop_scale_cols"), w.looping);
                    if (v4) CHECK_EQ(count_issues(b, c, "loop_rms_mix"), w.mix + w.passes);
                    else    CHECK_EQ(count_issues(b, c, "loop_rms_mix"), (size_t)0);
                    if (few) {
                        CHECK_EQ(count_issues(b, c, "loop_lora_site"), w.lp * 4 - az2);
                        /* the shared gate_up of every LoRA'd layer-pass, every mixer (under v4
                         * its delta), and under v4 every entry's delta */
                        CHECK_EQ(count_issues(b, c, "loop_expand"),
                                 w.lp + w.mix + (v4 ? w.passes : 0));
                        CHECK_EQ(count_issues(b, c, "lora_shrink"), w.passes * 2);
                        CHECK_EQ(count_issues(b, c, "lora_expand"), v4 ? (size_t)0 : w.passes);
                    } else {
                        CHECK_EQ(count_issues(b, c, "loop_lora_site"), (size_t)0);
                        CHECK_EQ(count_issues(b, c, "loop_expand"),
                                 v4 ? w.mix + w.passes : w.mix);
                    }
                    /* Each block's passes name exactly its own virtual layers: block k's pass p,
                     * layer l is 64 + off_k + (p - 1) n_k + (l - start_k), every one of them, as
                     * often as the real layer, and no other id at or above 64. */
                    std::map<int64_t, int> kv_layers;
                    for (const RecIssue& is : c.issues)
                        for (const RadOperand& o : is.opd)
                            if (o.kind == RAD_OPK_KV) ++kv_layers[o.offset];
                    std::map<int64_t, int> want_v;
                    for (const auto& bk : w.blk)
                        for (int p = 1; p < bk.T; ++p)
                            for (int l = bk.start; l < bk.end; ++l) {
                                const int vl = qwen4exp_fp8::kLoopVlBase + bk.off + (p - 1) * bk.n() +
                                               (l - bk.start);
                                CHECK_EQ(qwen4exp_fp8::loop_vl(p, l, bk.start, bk.n(), bk.off), vl);
                                CHECK(want_v.count(vl) == 0);       /* the ranges are disjoint */
                                want_v[vl] = l;
                            }
                    for (const auto& kv : kv_layers)
                        if (kv.first >= qwen4exp_fp8::kLoopVlBase) CHECK(want_v.count(kv.first) != 0);
                    for (const auto& vv : want_v) {
                        CHECK(kv_layers.count(vv.first) != 0);
                        if (!(azero && MbWant::full(vv.second)))
                            CHECK_EQ(kv_layers[vv.first], kv_layers[vv.second]);
                    }
                    /* Each later looping block's anchor copy follows the previous looping block's
                     * last pass (its last virtual layer's KV), and precedes its own first pass. */
                    int64_t prev_last = -1;
                    for (size_t kb = 0; kb < m.loop.blocks.size(); ++kb) {
                        const auto& K = m.loop.blocks[kb];
                        if (K.T <= 1) continue;
                        int64_t copy_at = -1, first_v = -1, last_v = -1;
                        const int v0 = qwen4exp_fp8::kLoopVlBase + K.vl_off;
                        const int v1 = v0 + (K.T - 1) * K.n();
                        for (size_t ii = 0; ii < c.issues.size(); ++ii) {
                            const RecIssue& is = c.issues[ii];
                            const RecOp* o = b.op_of(is.op);
                            if (o && o->op == "loop_scale_cols" && copy_at < 0 && is.opd.size() > 2 &&
                                is.opd[2].kind == RAD_OPK_BUF && is.opd[2].handle == (int64_t)K.b_anchor)
                                copy_at = (int64_t)ii;
                            for (const RadOperand& od : is.opd)
                                if (od.kind == RAD_OPK_KV && od.offset >= v0 && od.offset < v1) {
                                    if (first_v < 0) first_v = (int64_t)ii;
                                    last_v = (int64_t)ii;
                                }
                        }
                        CHECK(copy_at >= 0);
                        CHECK(copy_at < first_v);
                        CHECK(copy_at > prev_last);
                        prev_last = last_v;
                    }
                    if (::radtest::failures() != 0) return;
                }
            }
        /* A one-pass block's and the coda's layers replace the real ones (the unfused router);
         * every other layer keeps the fused forms. */
        {
            MbEnv env(path, 1);
            const MbWant w(cfg, T0);
            RadBuilder b;
            iqr_like(&b);
            RadBuildCtx ctx = q4_ctx(0, 2);
            REQUIRE_EQ(qwen4exp_fp8::declare(&b, q.meta(), &ctx), RAD_OK);
            const auto k = kit(b, { 1, 1 }, {});
            const auto v = run_passes(b, qwen4exp_fp8::step, { k.get() }, 0, 2);
            CHECK_PASSES(b, v);
            if (count_op(b, "router_gemm_topk_scatter") > 0)
                CHECK_EQ(count_issues(b, *v[0], "router_gemm_topk_scatter"),
                         (size_t)48 - (size_t)w.n_coda - w.one_n);
        }
        /* RADIANCE_LOOP_BLOCK_PASSES: one more pass on every looping block; a list of the wrong
         * length is refused. */
        {
            std::string bp;
            std::vector<int> T1;
            for (int t : T0) {
                T1.push_back(t > 1 ? t + 1 : t);
                bp += (bp.empty() ? "" : ",") + std::to_string(T1.back());
            }
            MbEnv env(path, 1, bp.c_str());
            const MbWant w(cfg, T1);
            RadBuilder b;
            iqr_like(&b);
            RadBuildCtx ctx = q4_ctx(0, 2);
            REQUIRE_EQ(qwen4exp_fp8::declare(&b, q.meta(), &ctx), RAD_OK);
            const qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[0];
            for (size_t kb = 0; kb < m.loop.blocks.size(); ++kb) CHECK_EQ(m.loop.blocks[kb].T, T1[kb]);
            size_t vbinds = 0;
            for (const auto& bd : b.binds) vbinds += bd.first >= qwen4exp_fp8::kLoopVlBase;
            CHECK_EQ(vbinds, w.vbinds);
            const auto k = kit(b, { 1, 1 }, {});
            const auto v = run_passes(b, qwen4exp_fp8::step, { k.get() }, 0, 2);
            CHECK_PASSES(b, v);
            CHECK_EQ(count_issues(b, *v[0], "loop_entry_pre"), w.passes);
        }
        {
            MbEnv env(path, 1, "2");
            RadBuilder b;
            iqr_like(&b);
            RadBuildCtx ctx = q4_ctx(0, 2);
            CHECK_EQ(qwen4exp_fp8::declare(&b, q.meta(), &ctx), RAD_E_INVAL);
        }
    }
    CHECK(true);
}


/* The Looper guards (G1-G10, listed in docs/LOOP.md): each wrong adapter is refused at
 * open with the guard's tag in the message; the right variant opens. Tiny synthetic adapters, no
 * model: a safetensors file of zeros and its sidecar. */
namespace {
struct GuardFile { std::vector<std::pair<std::string, std::vector<int64_t>>> t; std::string dtype_of; };
std::string guard_dir() {
    static std::string d;
    if (d.empty()) {
        /* Brilliance: the suite's scratch directory (RAD_TEST_TMPDIR), else TEMP / TMPDIR, else ".". */
        const char* t = std::getenv("RAD_TEST_TMPDIR");
        if (!t || !*t) t = std::getenv("TEMP");
        if (!t || !*t) t = std::getenv("TMPDIR");
        std::string tmpl = std::string(t && *t ? t : ".") + "/loop_guards_XXXXXX";
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        d = mkdtemp(buf.data()) ? std::string(buf.data()) : std::string(t && *t ? t : ".");
    }
    return d;
}
/* Writes <dir>/<stem>.safetensors (F32 zeros; `bf16` names one tensor stored as BF16) and
 * <stem>.json = {"loop_config": {base fields + extra}, + top}; returns the safetensors path. */
std::string write_guard(const std::string& stem, const std::vector<std::pair<std::string, std::vector<int64_t>>>& ts,
                        const std::string& lc_extra, const std::string& top = "", bool with_delta = true,
                        const std::string& bf16 = "") {
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < ts.size(); ++i) {
        int64_t n = 1;
        std::string sh;
        for (size_t k = 0; k < ts[i].second.size(); ++k) {
            n *= ts[i].second[k];
            sh += (k ? "," : "") + std::to_string(ts[i].second[k]);
        }
        const uint64_t bytes = (uint64_t)n * (ts[i].first == bf16 ? 2 : 4);
        hdr += (i ? "," : "") + std::string("\"") + ts[i].first + "\":{\"dtype\":\"" +
               (ts[i].first == bf16 ? "BF16" : "F32") + "\",\"shape\":[" + sh + "],\"data_offsets\":[" +
               std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
        off += (bytes + 3) & ~(uint64_t)3;
    }
    hdr += "}";
    const std::string st = guard_dir() + "/" + stem + ".safetensors";
    FILE* f = fopen(st.c_str(), "wb");
    const uint64_t hl = hdr.size();
    fwrite(&hl, 8, 1, f);
    fwrite(hdr.data(), 1, hdr.size(), f);
    std::vector<char> z((size_t)off, 0);
    fwrite(z.data(), 1, z.size(), f);
    fclose(f);
    const std::string js = guard_dir() + "/" + stem + ".json";
    f = fopen(js.c_str(), "w");
    fprintf(f, "{\"loop_config\": {\"core_start\": 12, \"core_end\": 28, \"coda_lora_layers\": 8, "
               "\"lora_rank\": 4, \"lora_alpha\": 8%s%s%s}%s%s}",
            with_delta ? ", \"delta_rms_match\": true" : "", lc_extra.empty() ? "" : ", ", lc_extra.c_str(),
            top.empty() ? "" : ", ", top.c_str());
    fclose(f);
    return st;
}
/* "" when it opens; else the error. */
std::string guard_open(const std::string& st, loopq::Config* cfg = nullptr) {
    std::string err;
    const auto ad = loopq::Adapter::open(st, &err);
    if (ad && cfg) *cfg = ad->cfg();
    return ad ? "" : (err.empty() ? "?" : err);
}
bool has_tag(const std::string& e, const char* tag) { return e.find(tag) != std::string::npos; }
}  /* namespace */

TEST(looper_guards_refuse_adapters_the_looper_would_serve_wrong) {
    unsetenv("RADIANCE_LOOP_V4");
    unsetenv("RADIANCE_LOOP_TMAX");
    using TS = std::vector<std::pair<std::string, std::vector<int64_t>>>;
    const TS one = { { "core_steps.0.self_attn.q_proj.lora_a", { 4, 16 } },
                     { "core_steps.0.self_attn.q_proj.lora_b", { 16, 4 } } };
    /* the base file opens */
    CHECK_EQ(guard_open(write_guard("ok", one, "")), std::string());
    /* G1 mixer_source */
    CHECK(has_tag(guard_open(write_guard("g1", one, "\"mixer_source\": \"layer_tap\"")), "(G1)"));
    CHECK_EQ(guard_open(write_guard("g1ok", one, "\"mixer_source\": \"core_exit\"")), std::string());
    /* G2 s_hat_mode against the math */
    CHECK(has_tag(guard_open(write_guard("g2", one, "\"s_hat_mode\": \"mul_ref_rms\"")), "(G2)"));
    CHECK_EQ(guard_open(write_guard("g2ok", one, "\"s_hat_mode\": \"rms_match\"")), std::string());
    CHECK_EQ(guard_open(write_guard("g2al", one, "\"delta_rms_match\": false, \"s_hat_mode\": \"mul_ref_rms\"", "",
                                    false)), std::string());
    CHECK(has_tag(guard_open(write_guard("g2al2", one, "\"delta_rms_match\": false, \"s_hat_mode\": \"rms_match\"",
                                         "", false)), "(G2)"));
    /* G3 delta_rms_match required unless RADIANCE_LOOP_V4 states the math */
    CHECK(has_tag(guard_open(write_guard("g3", one, "", "", false)), "(G3)"));
    setenv("RADIANCE_LOOP_V4", "1", 1);
    CHECK_EQ(guard_open(write_guard("g3env", one, "", "", false)), std::string());
    unsetenv("RADIANCE_LOOP_V4");
    /* G4 the slot cap from T_max / max_trained_passes; disagreement refused */
    loopq::Config c;
    CHECK_EQ(guard_open(write_guard("g4top", one, "", "\"T_max\": 3"), &c), std::string());
    CHECK_EQ(c.t_max, 3);
    CHECK_EQ(guard_open(write_guard("g4mtp", one, "\"max_trained_passes\": 2"), &c), std::string());
    CHECK_EQ(c.t_max, 2);
    CHECK(has_tag(guard_open(write_guard("g4dis", one, "\"max_trained_passes\": 2", "\"T_max\": 3")), "(G4)"));
    CHECK(has_tag(guard_open(write_guard("g4dis2", one, "\"t_max\": 2", "\"T_max\": 3")), "(G4)"));
    CHECK_EQ(guard_open(write_guard("g4same", one, "\"t_max\": 3, \"max_trained_passes\": 3", "\"T_max\": 3"), &c),
             std::string());
    CHECK_EQ(c.t_max, 3);
    /* G5 a non-F32 tensor */
    CHECK(has_tag(guard_open(write_guard("g5", one, "", "", true, "core_steps.0.self_attn.q_proj.lora_b")), "(G5)"));
    /* G6 LoRA gates: pair and shape */
    TS g6 = one;
    g6.push_back({ "core_steps.0.self_attn.q_proj.pass_delta", { 3, 4 } });
    CHECK(has_tag(guard_open(write_guard("g6a", g6, "")), "(G6)"));
    g6.push_back({ "core_steps.0.self_attn.q_proj.rem_delta", { 3, 4 } });
    CHECK_EQ(guard_open(write_guard("g6ok", g6, "")), std::string());
    g6.back().second = { 3, 5 };
    CHECK(has_tag(guard_open(write_guard("g6b", g6, "")), "(G6)"));
    /* G6 slot vectors: pair and [S, D] */
    TS sv = one;
    sv.push_back({ "workspace_entry.g_mix_base", { 32 } });
    sv.push_back({ "workspace_entry.g_mix_pass", { 3, 32 } });
    CHECK(has_tag(guard_open(write_guard("g6c", sv, "")), "(G6)"));
    sv.push_back({ "workspace_entry.g_mix_rem", { 3, 32 } });
    CHECK_EQ(guard_open(write_guard("g6sok", sv, "")), std::string());
    sv.back().second = { 3, 16 };
    CHECK(has_tag(guard_open(write_guard("g6d", sv, "")), "(G6)"));
    /* G7 shared gate/up LoRAs come as a pair */
    TS g7 = one;
    g7.push_back({ "core_steps.0.mlp.shared_expert.gate_proj.lora_a", { 4, 16 } });
    CHECK(has_tag(guard_open(write_guard("g7", g7, "")), "(G7)"));
    g7.push_back({ "core_steps.0.mlp.shared_expert.up_proj.lora_a", { 4, 16 } });
    CHECK_EQ(guard_open(write_guard("g7ok", g7, "")), std::string());
    /* G8 one rank */
    CHECK(has_tag(guard_open(write_guard("g8", one, "\"router_lora_rank\": 8")), "(G8)"));
    /* G9 a trained router LoRA the file lacks; with the tensor it opens and requires it */
    CHECK(has_tag(guard_open(write_guard("g9", one, "\"router_lora_rank\": 4")), "(G9)"));
    TS g9 = one;
    g9.push_back({ "core_steps.0.mlp.gate.lora_a", { 4, 16 } });
    g9.push_back({ "core_steps.0.mlp.gate.lora_b", { 8, 4 } });
    CHECK_EQ(guard_open(write_guard("g9ok", g9, "\"router_lora_rank\": 4"), &c), std::string());
    CHECK(c.router_required);
    /* G10 unread tensors: all before any get(), none after every one is read */
    {
        std::string err;
        const auto ad = loopq::Adapter::open(write_guard("g10", one, ""), &err);
        REQUIRE(ad != nullptr);
        CHECK_EQ(ad->unread().size(), (size_t)2);
        (void)ad->get("core_steps.0.self_attn.q_proj.lora_a");
        CHECK_EQ(ad->unread().size(), (size_t)1);
        (void)ad->get("core_steps.0.self_attn.q_proj.lora_b");
        CHECK(ad->unread().empty());
    }
}


TEST(looper_modes_reject_the_other_models_before_opening_the_adapter) {
    for (bool flash : {false, true}) {
        Q4 q(flash);
        RadModelMeta meta = *q.meta();
        const RadParam options[] = {
            RAD_STR("looper-mode", flash ? "hc-cascade" : "flash-next"),
            RAD_STR("looper-adapter", "/missing/adapter.safetensors")
        };
        meta.options = options;
        meta.n_options = 2;
        RadBuilder b;
        iqr_like(&b);
        const RadBuildCtx ctx = q4_ctx(0, 1);
        CHECK_EQ(qwen4exp_fp8::declare(&b, &meta, &ctx), RAD_E_UNSUPPORTED);
    }
}

TEST(cascade_v4_keeps_the_stock_graph_for_inactive_rows_and_uses_no_extra_kv) {
    const char* adapter = std::getenv("HC_CASCADE_TEST_ADAPTER");
    if (!adapter || !*adapter) SKIP("no adapter (HC_CASCADE_TEST_ADAPTER)");
    Env loop("off", 1);
    Q4 q;
    RadBuildCtx ctx = q4_ctx(0, 1);
    RadBuilder stock;
    iqr_like(&stock);
    REQUIRE_EQ(qwen4exp_fp8::declare(&stock, q.meta(), &ctx), RAD_OK);
    auto plain = kit(stock, {1, 1}, {}, 32);
    const auto stock_step = run_passes(stock, qwen4exp_fp8::step, {plain.get()}, 0, 1);

    const RadParam options[] = { RAD_STR("looper-mode", "hc-cascade"),
                                 RAD_STR("looper-adapter", adapter) };
    RadModelMeta meta = *q.meta();
    meta.options = options;
    meta.n_options = 2;
    RadBuilder adapted;
    iqr_like(&adapted);
    REQUIRE_EQ(qwen4exp_fp8::declare(&adapted, &meta, &ctx), RAD_OK);
    CHECK_EQ(adapted.binds.size(), stock.binds.size());

    auto batch = kit(adapted, {1, 1}, {}, 32);
    const auto inactive = run_passes(adapted, qwen4exp_fp8::step, {batch.get()}, 0, 1);
    CHECK_EQ(issue_hash(inactive), issue_hash(stock_step));

    CHECK(g_fake_reasoning_declared > 0);   /* the cascade asked the core for the mask */
    const uint8_t reasoning[] = {1, 0};
    g_fake_reasoning = reasoning;
    const auto active = run_passes(adapted, qwen4exp_fp8::step, {batch.get()}, 0, 1);
    g_fake_reasoning = nullptr;
    CHECK(active[0]->step_fail.empty());
    CHECK(lint_step(adapted, view(active)).empty());
    const RadCtx& trace = *active[0];
    int routers = 0, second_hops = 0;
    for (const auto& op : trace.issues) {
        if (adapted.ops[op.op - 1].op != "hc_cascade_expand") continue;
        CHECK_EQ(op.n, 1);
        for (const auto& param : adapted.ops[op.op - 1].p) {
            if (param.key != "mode") continue;
            routers += param.ival == 0;
            second_hops += param.ival == 3;
        }
    }
    CHECK_EQ(routers, 28);
    CHECK_EQ(second_hops, 16);
}

/* Brilliance: the looper build is served only from the Looper's plugin home, which every model of
 * the process shares. A model that chose nothing is one meant for the stock plugin and is refused;
 * looper-mode off, or the environment set to off, serves it unchanged. */
TEST(looper_build_refuses_a_model_that_sets_no_looper_mode) {
    unsetenv("RADIANCE_LOOP_ADAPTER");
    unsetenv("RADIANCE_HC_CASCADE_ADAPTER");
    for (bool flash : {false, true}) {
        Q4 q(flash);
        const RadBuildCtx ctx = q4_ctx(0, 1);
        RadBuilder unset;
        iqr_like(&unset);
        CHECK_EQ(qwen4exp_fp8::declare(&unset, q.meta(), &ctx), RAD_E_INVAL);

        /* Each graph is hashed right after its own declare: the recorded weights point into the
         * plugin's per-slot model (RadWeightDecl::source), which the next declare on the slot
         * rebuilds, so a builder read after a later declare reads freed memory. */
        uint64_t explicit_hash = 0, env_hash = 0;
        {
            /* The kit's own meta, its options set for this declare and put back. */
            const RadParam off[] = { RAD_STR("looper-mode", "off") };
            RadModelMeta* meta = const_cast<RadModelMeta*>(q.meta());
            const RadParam* const saved = meta->options;
            const auto saved_n = meta->n_options;
            meta->options = off;
            meta->n_options = 1;
            RadBuilder b;
            iqr_like(&b);
            const int rc = qwen4exp_fp8::declare(&b, meta, &ctx);
            meta->options = saved;
            meta->n_options = saved_n;
            CHECK_EQ(rc, RAD_OK);
            explicit_hash = graph_hash(b);
        }
        {
            Env env("off", 1);
            RadBuilder b;
            iqr_like(&b);
            CHECK_EQ(qwen4exp_fp8::declare(&b, q.meta(), &ctx), RAD_OK);
            env_hash = graph_hash(b);
        }
        CHECK_EQ(env_hash, explicit_hash);
    }
}

#endif  /* !LOOP_GRAPH_STOCK */

int main(int argc, char** argv) {
    if (argc > 1 && !std::strcmp(argv[1], "--fingerprint")) return fingerprint_main(argc > 2 ? argv[2] : nullptr);
    return ::radtest::run_all(argc, argv);
}
