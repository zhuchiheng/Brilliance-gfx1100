/* looper_impl.inc.h -- LOOP: the Looper's declare and step code for qwen4exp_fp8.cpp (docs/LOOP.md).
 *
 * qwen4exp_fp8.cpp includes this via looper_glue.inc.h after g_model, on a line that was blank
 * before the port, and calls it only from RAD_LOOP(...) sites (arch/common/rad_loop_hook.h). It is
 * empty outside the looper build (RAD_QWEN4EXP_LOOP, plugin/looper), so the stock plugin compiles
 * the pre-port text on the pre-port line numbers. */
#ifdef RAD_QWEN4EXP_LOOP
#include "loop_qwen4exp.inc.h"   /* the loop's declare and step */
#include "cascade.inc.h"

static const char* const kLooperModes[] = {"auto", "off", "flash-next", "hc-cascade"};
static const RadOptionSpec kLooperOptions[] = {
    {"looper-mode", RAD_OPT_ENUM, "auto", kLooperModes, 4,
     "Choose Flash Next looping, Qwen4 HC-Cascade v4, or off. Auto reads the legacy environment."},
    {"looper-adapter", RAD_OPT_STRING, "", nullptr, 0,
     "Path to the selected mode's safetensors file with a matching JSON sidecar."},
    {"looper-passes", RAD_OPT_INT, "2", nullptr, 0,
     "Number of recurrent passes for Flash Next (1 to 8)."},
};

static int resolve_looper(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx, Model& m) {
    const auto* opts = meta->options;
    const int n = meta->n_options;
    const std::string_view mode = rad_param_gets(opts, n, "looper-mode", "auto");
    const char* path = rad_param_gets(opts, n, "looper-adapter", "");
    if (mode == "auto") {
        if (*path) {
            std::fprintf(stderr, "radiance: looper-adapter requires an explicit looper-mode\n");
            return RAD_E_INVAL;
        }
        auto enabled_path = [](const char* key) -> const char* {
            const char* value = std::getenv(key);
            return value && *value && std::strcmp(value, "off") && std::strcmp(value, "none")
                       ? value : nullptr;
        };
        const char* flash = enabled_path("RADIANCE_LOOP_ADAPTER");
        const char* cascade = enabled_path("RADIANCE_HC_CASCADE_ADAPTER");
        if (flash && cascade) {
            std::fprintf(stderr, "radiance: select one Looper adapter in the environment or set "
                                 "looper-mode and looper-adapter for each model in YAML\n");
            return RAD_E_INVAL;
        }
        if (flash) {
            const char* passes = std::getenv("RADIANCE_LOOP_PASSES");
            return loop_resolve(b, ctx, m, flash, loop_env_int("RADIANCE_LOOP_PASSES", 2),
                                passes && *passes);
        }
        if (cascade) return cascade_resolve(ctx, m, cascade);
        /* Brilliance: this build is reached only through the Looper's plugin home, which shadows
         * the stock plugin for every model of the process. A model that chose nothing (no
         * looper-mode, no looper environment) is one meant for the stock plugin: refused, so a
         * process mixing it with a looper model fails at load rather than serving it with this
         * build. An environment variable set to off or none is a choice, and serves stock. */
        auto given = [](const char* key) { const char* v = std::getenv(key); return v && *v; };
        if (given("RADIANCE_LOOP_ADAPTER") || given("RADIANCE_HC_CASCADE_ADAPTER")) return RAD_OK;
        std::fprintf(stderr, "radiance: this is the Looper build of qwen4exp_fp8 (the radiance-looper "
                             "plugin home), and this model sets no looper-mode. Set plugin-options: "
                             "qwen4exp_fp8: looper-mode: off (or flash-next, hc-cascade) for it, or "
                             "serve it in a process without the Looper home (docs/LOOP.md: one plugin "
                             "set per process)\n");
        return RAD_E_INVAL;
    }
    if (mode == "off") return RAD_OK;
    if ((mode != "flash-next" && mode != "hc-cascade") || !*path) {
        std::fprintf(stderr, "radiance: looper-mode flash-next or hc-cascade requires looper-adapter\n");
        return RAD_E_INVAL;
    }
    if (mode == "hc-cascade") return cascade_resolve(ctx, m, path);
    const int64_t passes = rad_param_geti(opts, n, "looper-passes", 2);
    if (passes < 1 || passes > 8) {
        std::fprintf(stderr, "radiance: looper-passes must be between 1 and 8\n");
        return RAD_E_INVAL;
    }
    return loop_resolve(b, ctx, m, path, (int)passes, false);
}

/* The last declare's adapter upload, freed when the slot declares again. */
static void looper_release(Model& m) {
    loop_release(m);
    if (m.cascade.device_weights) rad_dev_free(m.cascade.device_weights, RAD_MEM_DEVICE);
}

/* The mode, before the buffers are sized. */
static int looper_begin(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx, Model& m) {
    m.media = VisionTower::present(meta) && ctx->max_enc_patches > 0;   /* early, for loop_resolve */
    RAD_ARCH_TRY(resolve_looper(b, meta, ctx, m));
    /* The loop's passes and the cascade read every layer on one rank's walk; the 2xTP2 pipeline
     * prototype splits the layers between two stages. */
    if ((m.loop.on || m.cascade.adapter) && m.pipe_stages > 1) {
        std::fprintf(stderr, "radiance: the Looper does not run under RADIANCE_PIPE_STAGE\n");
        return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
}

/* The passes and the cascade, after every layer is final. */
static int looper_declare(RadBuilder* b, const RadBuildCtx* ctx, Model& m) {
    RAD_ARCH_TRY(loop_declare(b, ctx, m));
    RAD_ARCH_TRY(cascade_declare(b, ctx, m));
    return RAD_OK;
}
#endif  /* RAD_QWEN4EXP_LOOP */
