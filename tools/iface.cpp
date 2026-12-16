/* iface.cpp -- CLI plumbing shared by the tools.
 *
 * The plugin loader and declare phase stay in core/build/startup.h, shared with the engine: a
 * second copy could disagree on hierarchy order, which decides the layout baked into a container.
 */
#include "iface.h"
#include "util/kernel_list.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#if defined(_WIN32)
#include "os/os.h"   /* Brilliance: os::default_home */
#endif
#include <sys/stat.h>

namespace rad {

/* Same fallback as the engine (core/config.cpp): RAD_DEFAULT_HOME. Do not derive it from the
 * install prefix; the home is a directory below it, so the tools would find a different plugin
 * tree. */
std::string rad_home() {
    if (const char* e = std::getenv("RADIANCE_HOME")) if (*e) return e;
#if defined(_WIN32)
    /* Brilliance: the engine's fallback on Windows (core/config.cpp): the home beside the
     * executable, so the tools in an unzipped package find the same plugins it does. */
    return os::default_home();
#elif defined(RAD_DEFAULT_HOME)
    return RAD_DEFAULT_HOME;
#else
    return ".";
#endif
}

std::vector<std::string> rad_split_list(const std::string& s) { return rad_split_kernel_list(s); }

std::vector<std::string> rad_hierarchy_from_env() {
    const char* e = std::getenv("RADIANCE_KERNELS");
    return (e && *e) ? rad_split_list(e) : std::vector<std::string>{};
}

bool rad_parse_int(const char* text, int64_t lo, int64_t hi, int64_t* out, std::string* why) {
    char* end = nullptr;
    errno = 0;
    const long long n = text ? std::strtoll(text, &end, 10) : 0;
    if (!text || !*text || !end || *end || errno == ERANGE) {
        if (why) *why = fmt("takes a whole number, not '%s'", text ? text : "");
        return false;
    }
    if (n < lo || n > hi) {
        if (why) *why = hi == INT64_MAX ? fmt("must be >= %lld, not %lld", (long long)lo, n)
                                        : fmt("must be in [%lld, %lld], not %lld", (long long)lo,
                                              (long long)hi, n);
        return false;
    }
    *out = n;
    return true;
}

int rad_load_quantizers(Registry& reg, const std::string& home) {
    std::vector<std::string> qdirs;
    for (const std::string& d : rad_home_dirs(home)) {
        struct stat st {};
        if (stat((d + "/quantizers").c_str(), &st) == 0 && S_ISDIR(st.st_mode))
            qdirs.push_back(d + "/quantizers");
    }
    if (qdirs.empty()) qdirs.push_back(rad_home_dirs(home).front() + "/quantizers");
    return reg.load_dirs(qdirs, {});
}

ContainerMeta::ContainerMeta(const RadFile& f) {
    meta.arch_id = f.str(f.header().arch_id);
    meta.name    = f.str(f.header().model_name);
    meta.quant   = f.str(f.header().quant);
    auto mi = [&](const char* k) { int64_t v = 0; f.get_i(k, &v); return v; };
    auto mf = [&](const char* k, double d) { double v = d; f.get_f(k, &v); return (float)v; };
    meta.n_layers = mi("n_layers");  meta.n_embd = mi("n_embd");
    meta.n_head   = mi("n_head");    meta.n_head_kv = mi("n_head_kv");
    meta.head_dim = mi("head_dim");  meta.n_ff = mi("n_ff");
    meta.n_vocab  = mi("n_vocab");   meta.n_ctx_train = mi("n_ctx_train");
    meta.n_expert = mi("n_expert");  meta.n_expert_used = mi("n_expert_used");
    meta.n_expert_shared = mi("n_expert_shared");

    /* The same two collisions Engine::load_meta repairs, and for the same reason: a container
     * extended in place by `rad-convert --in-place --draft-model` carries the drafter's dense
     * `n_*` block ahead of the trunk's, and `get_i` answers with the first key of that name. A
     * tool that reads 0 there sizes the graph wrong rather than merely logging: qwen4exp's
     * `qsa_score` is `{qsa_rows, max_ctx / ratio}`, so a zero context declares a zero-width
     * buffer, `decl_numel` returns 0, and `decl_buffer` refuses it as "cannot size dtype" --
     * an error that names the dtype and hides the real cause. Keep the two readers in step.
     *
     * The expert count first, from the directory (`index_experts` counts the entries present, so
     * a container holding routed weights cannot be dense); then the trained context, from the
     * field `checkpoint.cpp` derives it from. Both only when the meta says 0 or less, so a
     * container that states the values keeps them. */
    if (meta.n_expert <= 0) {
        int64_t widest = 0;
        for (int64_t l = 0; l < meta.n_layers; ++l) {
            const RadFile::ExpertGroup* g = f.group_for_layer((int32_t)l);
            if (g && (int64_t)g->n_expert > widest) widest = (int64_t)g->n_expert;
        }
        if (widest > 0) meta.n_expert = widest;
    }
    if (meta.n_expert_used <= 0 || meta.n_expert_used > meta.n_expert)
        meta.n_expert_used = mi("num_experts_per_tok") > 0 ? mi("num_experts_per_tok")
                                                           : mi("text_config.num_experts_per_tok");
    if (meta.n_ctx_train <= 0) {
        int64_t ctx = mi("max_position_embeddings");
        if (ctx <= 0) ctx = mi("n_positions");
        if (ctx <= 0) ctx = mi("text_config.max_position_embeddings");
        /* A converter may write these as strings, which `get_i` does not match. */
        if (ctx <= 0) {
            for (const char* k : { "max_position_embeddings", "n_positions",
                                   "text_config.max_position_embeddings" }) {
                const char* s = f.get_s(k, nullptr);
                if (!s || !*s) continue;
                char* end = nullptr;
                const long long v = std::strtoll(s, &end, 10);
                if (end && *end == '\0' && v > 0) { ctx = (int64_t)v; break; }
            }
        }
        if (ctx > 0) meta.n_ctx_train = ctx;
    }
    meta.rms_eps = mf("rms_eps", 1e-6); meta.rope_theta = mf("rope_theta", 10000.f);
    meta.rope_scale = 1.f;   /* the rotary's scaling is the free-form rope keys (rad_builder.h) */

    for (int64_t i = 0; i < f.meta_count(); ++i) {
        const RadFileKV& e = f.meta_at(i);
        if (e.type != RAD_P_STR) continue;
        keys_.push_back(f.str(e.key));
        vals_.push_back(f.str(e.v.s));
    }
    for (const std::string& s : keys_) key_ptrs_.push_back(s.c_str());
    for (const std::string& s : vals_) val_ptrs_.push_back(s.c_str());
    meta.n_kv = (int)keys_.size();
    meta.kv_key = key_ptrs_.data();
    meta.kv_val = val_ptrs_.data();
}

const char* rad_flag_value(const char* tool, int argc, char** argv, int* i, const char* flag) {
    if (*i + 1 >= argc) {
        std::fprintf(stderr, "%s: %s needs a value\n", tool, flag);
        std::exit(2);
    }
    return argv[++*i];
}

int64_t rad_flag_int(const char* tool, const char* flag, const char* text, int64_t lo, int64_t hi) {
    int64_t v = 0;
    std::string why;
    if (!rad_parse_int(text, lo, hi, &v, &why)) {
        std::fprintf(stderr, "%s: %s %s\n", tool, flag, why.c_str());
        std::exit(2);
    }
    return v;
}

}  /* namespace rad */
