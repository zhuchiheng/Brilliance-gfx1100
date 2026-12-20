// gemm_iqr_probe.cpp -- C6: does any (kw, vgpr) point of gemm_nt_q_iqr_m64's tuning
// space beat the compiled-in default at the engine's decode geometries?
//
// Why: rad-tune cannot measure this row. The kbench draw feeds randomised operand data, so the
// kernel refuses the shape (a trellis weight needs its 65536-entry table and mad coefficients)
// and rad-tune skips the whole op: candidate 0 never produces a reference output
// (tools/rad_tune.cpp:797). This probe builds a real stored IQR weight through the row's own
// layout/relayout hooks, the way moe_w4nl_probe.cpp does, then sweeps kw x vgpr through the
// RadArgs params the row reads (libr3d/r3dh_gemm_iqr.hip:371-374).
//
// Geometry (docs sec 285/288, production profile):
//   gemm_nt_q is the second-largest op pool; the dominant geometry is blk.*.ssm_inz.weight at
//   N=12288 K=2048, weight trellis:codes=u5[...],trellis=i8{65536x1},trellis.mad=u32{2x1},
//   scale.col=f32[*x128]/fwht128, run 256 (tcq_rows=256 in the container metadata).
//
// Path rule (r3dh_gemm_iqr.hip:416,431-452,459-484):
//   u5 => gemv_max<F>() = 1, so M=1 is the GEMV path (the only place kw/vgpr are read);
//   M>=2 is the tile path, which ignores both axes (kw comes from `wide` only). The probe
//   still sweeps the tile rows to prove that, rather than assume it.
//
// Timing only: bytes are pseudo-random and the trellis table is the mild function the selftest
// builds (tests/selftest_util.h:541-544), so no read is skipped and nothing denormals away.
// Numerics are proven by radiance_home's own r3d_selftest (st_moe_iqr_case over
// gemm_nt_q_iqr_m64), not here.
//
// Build (the SDK toolchain, NOT the system ROCm 6.4: libr3d.dll imports amdhip64_7.dll and a
// probe linked against amdhip64_6.dll registers its kernels in the other runtime, so every launch
// returns RAD_E_DEVICE with hip errored). The SDK lives in .toolchain\rocm-venv:
//   clang++ -O2 -std=c++17 -D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1
//     -I<sdk>\include -I E:\software\_brilliance_probe gemm_iqr_probe.cpp -o gemm_iqr_probe.exe
//     -L<sdk>\lib -lamdhip64
// <sdk> = E:\software\_brilliance_probe\.toolchain\rocm-venv\Lib\site-packages\_rocm_sdk_devel
// Pure ASCII.

#include <hip/hip_runtime.h>
#include "abi/rad_abi.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>
#ifdef _WIN32
#define NOMINMAX 1
#include <windows.h>
#endif

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) {                        \
    std::printf("HIP error %d at line %d: %s\n", (int)e_, __LINE__, hipGetErrorString(e_)); \
    return 1; } } while (0)

typedef int (*InitFn)(void);
typedef int (*CountFn)(void);
typedef const RadKernelInfo* (*AtFn)(int);

static void* load_lib(const char* path) { return (void*)LoadLibraryA(path); }
static void* load_sym(void* h, const char* n) { return (void*)GetProcAddress((HMODULE)h, n); }

static uint32_t g_st = 12345u;
static inline uint32_t rnd() { g_st = g_st * 1664525u + 1013904223u; return (g_st >> 8) & 0xffffu; }

struct Pool {
    std::vector<void*> dev, host;
    void* put(const void* src, size_t n) {
        void* d = nullptr;
        if (hipMalloc(&d, n ? n : 4) != hipSuccess) return nullptr;
        dev.push_back(d);
        if (src && n) (void)hipMemcpy(d, src, n, hipMemcpyHostToDevice);
        else (void)hipMemset(d, 0, n ? n : 4);
        return d;
    }
    void free_all() {
        for (void* d : dev) (void)hipFree(d);
        for (void* h : host) (void)hipHostFree(h);
        dev.clear(); host.clear();
    }
};

/* One stored IQR weight at (N, K) in the production form: u5 codes, f32 row scale, f32
 * 128-column scale, i8 65536-entry trellis table, u32 mad coefficients; run = 256.
 * Returns bytes written to wbuf/sbuf, and the stored dtypes. */
struct StoredWeight {
    std::vector<uint8_t> w, s;
    uint32_t wdt = 0, sdt = 0;
};

static bool build_weight(const RadKernelInfo* k, int N, int K, uint32_t bits, int run,
                         StoredWeight* out, const char** why) {
    RadEncoding enc;
    rad_enc_clear(&enc);
    rad_enc_copy_str(enc.scheme, "trellis");
    rad_enc_copy_str(enc.transform, "fwht128");
    rad_enc_add_plane(&enc, "codes", bits, 1, 1);
    rad_enc_add_plane(&enc, "scale", RAD_F32, 1, 0);
    const int t1 = rad_enc_add_table(&enc, "trellis", RAD_I8, 65536, 1);
    enc.plane[t1].block[0] = run;
    enc.plane[t1].block[1] = 0;
    rad_enc_add_table(&enc, "trellis.mad", RAD_U32, 2, 1);
    rad_enc_add_plane(&enc, "scale.col", RAD_F32, 0, 128);

    const int ic = rad_enc_find(&enc, "codes");
    const int is = rad_enc_find(&enc, "scale");
    const int ia = rad_enc_find(&enc, "trellis");
    const int im = rad_enc_find(&enc, "trellis.mad");
    const int il = rad_enc_find(&enc, "scale.col");
    int64_t rr[5], cc[5];
    std::vector<uint8_t> buf[5];
    const int idx[5] = { ic, is, ia, im, il };
    for (int z = 0; z < 5; ++z) {
        rad_enc_plane_dims(&enc.plane[idx[z]], N, K, &rr[z], &cc[z]);
        const int64_t rb = rad_enc_row_bytes(enc.plane[idx[z]].dtype, cc[z]);
        buf[z].assign((size_t)(rr[z] * rb), 0);
    }
    for (auto& x : buf[0]) x = (uint8_t)rnd();
    {
        float* sp = (float*)buf[1].data();
        for (size_t i = 0; i < buf[1].size() / 4; ++i)
            sp[i] = std::ldexp(1.0f + (float)(rnd() % 64) / 64.0f, -9 - (int)(rnd() % 4));
    }
    {
        uint32_t* ab = (uint32_t*)buf[3].data();
        ab[0] = (rnd() & 0xFFFFFFu) | 1u;
        ab[1] = rnd();
    }
    {
        const uint32_t A = ((uint32_t*)buf[3].data())[0], Bc = ((uint32_t*)buf[3].data())[1];
        int8_t* tb = (int8_t*)buf[2].data();
        for (uint32_t s2 = 0; s2 < 65536u; ++s2) {
            const uint32_t hv = ((s2 & 0xFFFFFFu) * A + Bc) & 0x3F3F3F3Fu;
            tb[s2] = (int8_t)((int)((hv & 0xFFu) + ((hv >> 8) & 0xFFu) +
                                    ((hv >> 16) & 0xFFu) + (hv >> 24)) - 126);
        }
    }
    {
        float* cf = (float*)buf[4].data();
        for (size_t i = 0; i < buf[4].size() / 4; ++i)
            cf[i] = std::ldexp(1.0f, (int)(rnd() % 4) - 1);
    }
    auto pnt = [&](int z) {
        RadTensor x; std::memset(&x, 0, sizeof x);
        x.data = buf[z].data();
        x.dtype = enc.plane[idx[z]].dtype;
        x.rank = 2; x.shape[0] = rr[z]; x.shape[1] = cc[z];
        rad_tensor_pack(&x);
        return x;
    };
    const int selw[3] = { ic, ia, im };
    const int sels[2] = { is, il };
    RadTensor pw[3] = { pnt(0), pnt(2), pnt(3) };
    RadTensor ps2[2] = { pnt(1), pnt(4) };

    std::vector<RadParam> lp = {
        { "N", RAD_P_INT, N, 0, nullptr, 0.0 },
        { "K", RAD_P_INT, K, 0, nullptr, 0.0 },
        { "N_odd", RAD_P_INT, N, 0, nullptr, 0.0 },
        { "K_odd", RAD_P_INT, K, 0, nullptr, 0.0 },
        { "group", RAD_P_INT, 128, 0, nullptr, 0.0 },
        { "dtype", RAD_P_STR, 0, 0, "i8a8h", 0.0 },
        { "parts", RAD_P_INT, 2, 0, nullptr, 0.0 } };

    RadLayout lw{}, ls{};
    if (k->layout(lp.data(), (int)lp.size(), 2, &enc, selw, pw, 3, &lw) != RAD_OK || lw.bytes <= 0) {
        *why = "layout(w) refused"; return false;
    }
    if (k->layout(lp.data(), (int)lp.size(), 3, &enc, sels, ps2, 2, &ls) != RAD_OK || ls.bytes <= 0) {
        *why = "layout(s) refused"; return false;
    }
    out->w.assign((size_t)lw.bytes, 0);
    out->s.assign((size_t)ls.bytes, 0);
    if (k->relayout(lp.data(), (int)lp.size(), 2, &enc, selw, pw, 3, out->w.data(), lw.bytes) != RAD_OK) {
        *why = "relayout(w) refused"; return false;
    }
    if (k->relayout(lp.data(), (int)lp.size(), 3, &enc, sels, ps2, 2, out->s.data(), ls.bytes) != RAD_OK) {
        *why = "relayout(s) refused"; return false;
    }
    out->wdt = (uint32_t)lw.dtype;
    out->sdt = (uint32_t)ls.dtype;
    return true;
}

int main(int argc, char** argv) {
    const char* lib = argc > 1 ? argv[1] : "libr3d.dll";
    const int want_bits = argc > 2 ? std::atoi(argv[2]) : 5;
    const uint32_t bits = want_bits == 3 ? RAD_U3 : want_bits == 4 ? RAD_U4 : RAD_U5;
    const int run = argc > 3 ? std::atoi(argv[3]) : 256;

    CHECK(hipInit(0));
    hipDeviceProp_t prop{};
    CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("device: %s (%s), %d CU | codes=u%d run=%d\n",
                prop.name, prop.gcnArchName, prop.multiProcessorCount, want_bits, run);

    void* h = load_lib(lib);
    if (!h) { std::printf("cannot load %s\n", lib); return 1; }
    auto kcnt = (CountFn)load_sym(h, "rad_kernel_count");
    auto kat = (AtFn)load_sym(h, "rad_kernel_at");
    auto kin = (InitFn)load_sym(h, "rad_init");
    if (!kcnt || !kat) { std::printf("plugin registry symbols missing\n"); return 1; }
    if (kin) (void)kin();

    const RadKernelInfo* k = nullptr;
    for (int i = 0; i < kcnt(); ++i) {
        const RadKernelInfo* r = kat(i);
        if (r && r->name && !std::strcmp(r->name, "gemm_nt_q_iqr_m64")) { k = r; break; }
    }
    if (!k) { std::printf("gemm_nt_q_iqr_m64 row missing\n"); return 1; }

    hipStream_t st = nullptr;
    CHECK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));

    struct Geom { const char* name; int N, K; };
    const Geom geoms[] = {
        { "ssm_inz N12288 K2048", 12288, 2048 },
        { "N2048 K4096", 2048, 4096 },
        { "N8192 K2048", 8192, 2048 },
        { "N1024 K2048", 1024, 2048 },
        { "N512 K2048", 512, 2048 },
        { "N256 K2048", 256, 2048 },
    };
    /* kw x vgpr = 3 x 3; 0 on either axis is "auto" (the compiled-in rule). */
    const int kws[] = { 0, 4, 8 };
    const int vgprs[] = { 0, 128, 192 };

    for (const Geom& g : geoms) {
        const int N = g.N, K = g.K;
        StoredWeight sw;
        const char* why = "";
        if (!build_weight(k, N, K, bits, run, &sw, &why)) {
            std::printf("%-25s weight refused: %s\n", g.name, why);
            continue;
        }
        Pool P;
        void* dw = P.put(sw.w.data(), sw.w.size());
        void* ds = P.put(sw.s.data(), sw.s.size());
        if (!dw || !ds) { std::printf("%s: hipMalloc failed\n", g.name); P.free_all(); continue; }

        std::printf("\n=== %s   w %.2f MiB + s %.2f MiB ===\n", g.name,
                    sw.w.size() / 1048576.0, sw.s.size() / 1048576.0);
        std::printf("%-4s %-6s %-4s %10s %9s %9s  %s\n", "M", "kw", "vgpr", "med us", "min us", "max us", "path");

        for (int M : { 1, 2, 4, 8 }) {
            const bool gemv_path = (bits == RAD_U5) ? (M == 1) : (M <= 2);
            const uint32_t pi = M == 1 ? 0u : (bits == RAD_U5 ? 1u : (M == 2 ? 0u : 1u));
            (void)pi;

            std::vector<int8_t> ha((size_t)M * K, 1);
            std::vector<float> has((size_t)M * (K / 128), 0.01f);
            for (auto& v : ha) v = (int8_t)((int)(rnd() % 255) - 127);
            for (auto& v : has) v = std::ldexp(1.0f + (float)(rnd() % 64) / 64.0f, -7);
            std::vector<uint16_t> hy((size_t)M * N, 0);

            void* da = P.put(ha.data(), ha.size());
            void* das = P.put(has.data(), has.size() * 4);
            void* dy = P.put(hy.data(), hy.size() * 2);
            if (!da || !das || !dy) { std::printf("alloc failed\n"); break; }

            auto t2 = [&](void* d, uint32_t dt, long long r, long long c) {
                RadTensor t{}; t.data = d; t.dtype = dt; t.rank = 2;
                t.shape[0] = r; t.shape[1] = c;
                t.stride[0] = c; t.stride[1] = 0;
                return t;
            };
            RadTensor ops[5] = {
                t2(da, RAD_I8, M, K), t2(das, RAD_F32, M, K / 128),
                t2(dw, sw.wdt, N, K), t2(ds, sw.sdt, N, K / 128),
                t2(dy, RAD_BF16, M, N)
            };
            /* The kernel reads y's shape from the tensor (M, N), the weights' from theirs. */
            for (int i = 0; i < 5; ++i) { ops[i].stride[1] = 1; rad_tensor_pack(&ops[i]); }

            /* Interleaved rounds: a sequential config sweep drifts with clock/occupancy state.
             * Identical launches 10 s apart were seen 17.6 vs 32.0 us on the same tile kernel, so
             * configs must be sampled round-robin and the spread treated as the noise floor. The
             * duplicated (0,0) entry is the control. */
            struct Cfg { int kw, vg; };
            std::vector<Cfg> cfgs;
            for (int kw : kws) for (int vg : vgprs) cfgs.push_back({ kw, vg });
            cfgs.push_back({ 0, 0 });
            const int rounds = 31, n = 32;
            std::vector<std::vector<double>> samples(cfgs.size());
            std::vector<int> bad(cfgs.size(), 0);
            auto metric = [&](int kw, int vg, RadArgs* a) {
                std::vector<RadParam> pp = {
                    { "M", RAD_P_INT, M, 0, nullptr, 0.0 },
                    { "N", RAD_P_INT, N, 0, nullptr, 0.0 },
                    { "K", RAD_P_INT, K, 0, nullptr, 0.0 },
                    { "group", RAD_P_INT, 128, 0, nullptr, 0.0 },
                    { "dtype", RAD_P_STR, 0, 0, "i8a8h", 0.0 },
                    { "kw", RAD_P_INT, kw, 0, nullptr, 0.0 },
                    { "vgpr", RAD_P_INT, vg, 0, nullptr, 0.0 } };
                *a = RadArgs{};
                a->t = ops; a->n_t = 5; a->p = pp.data(); a->n_p = (int)pp.size();
                a->rank = 0; a->world_size = 1; a->kv_used_max_h = -1;
                a->wgp_count = prop.multiProcessorCount;
                return pp;
            };
            for (int round = 0; round < rounds; ++round) {
                const int j = (round & 1) ? (int)cfgs.size() - 1 : 0;
                const int step = (round & 1) ? -1 : 1;
                for (int s = 0; s < (int)cfgs.size(); ++s) {
                    const int ci = j + s * step;
                    if (bad[ci]) continue;
                    const Cfg c = cfgs[ci];
                    RadArgs args; std::vector<RadParam> pp = metric(c.kw, c.vg, &args);
                    const int rc0 = k->launch(&args, (RadStream)st);
                    if (rc0 != RAD_OK) { bad[ci] = 1; continue; }
                    CHECK(hipDeviceSynchronize());
                    for (int i = 0; i < 4; ++i) (void)k->launch(&args, (RadStream)st);
                    CHECK(hipDeviceSynchronize());
                    hipEvent_t e0, e1;
                    CHECK(hipEventCreate(&e0)); CHECK(hipEventCreate(&e1));
                    CHECK(hipEventRecord(e0, st));
                    for (int i = 0; i < n; ++i) (void)k->launch(&args, (RadStream)st);
                    CHECK(hipEventRecord(e1, st));
                    CHECK(hipEventSynchronize(e1));
                    float ms = 0.f;
                    CHECK(hipEventElapsedTime(&ms, e0, e1));
                    (void)hipEventDestroy(e0); (void)hipEventDestroy(e1);
                    if (ms > 0.f) samples[ci].push_back(ms * 1000.0 / n);
                }
            }
            for (size_t ci = 0; ci < cfgs.size(); ++ci) {
                if (bad[ci] || samples[ci].empty()) {
                    std::printf("%-4d %-6d %-4d  launch rc=%d (%s)\n", M, cfgs[ci].kw, cfgs[ci].vg, -15, "device error");
                    continue;
                }
                std::sort(samples[ci].begin(), samples[ci].end());
                const double med = samples[ci][samples[ci].size() / 2];
                const double best = samples[ci].front();
                /* The row's own rule: gemv for M==1, and for 2-3-bit codes also M==2. */
                const bool is_gemv = (M == 1) || (bits == RAD_U3 && M == 2);
                const char* ctl = (ci == cfgs.size() - 1) ? "  (control)" : "";
                std::printf("%-4d %-6d %-4d %10.2f %9.2f %9.2f  %s%s\n", M, cfgs[ci].kw, cfgs[ci].vg,
                            med, best, samples[ci].back(),
                            is_gemv ? "gemv" : "tile", ctl);
                std::printf("        rounds:");
                for (double s : samples[ci]) std::printf(" %.1f", s);
                std::printf("\n");
            }
        }
        P.free_all();
    }
    (void)hipStreamDestroy(st);
    return 0;
}