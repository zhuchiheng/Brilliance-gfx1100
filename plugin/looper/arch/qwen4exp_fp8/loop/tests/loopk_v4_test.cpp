/* loopk_v4_test.cpp -- v4's loopk pieces on a card against their host rows, byte for byte
 * (loopk.h): loop_rms_mix (with and without k1, y aliasing ref),
 * loop_entry_pre with rms_match 1 (h aliasing m), and loop_expand's overwrite (k1 = 0 over a y full
 * of NaN). Each in the plain and the chained form. Shapes are Qwen4-35B-A3B's wide stream (4 x
 * 2048) at 1, 7, 64 and 300 rows. Exits 77 without a card.
 */
#include "rad_abi.h"
#include "rad_device.h"
#include "rad_plugin.h"

#include "plugin/plugin_dlopen.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

RadStream g_s{};
int g_fail = 0, g_checks = 0;

struct Dev {
    void* p = nullptr;
    int64_t bytes = 0;
    ~Dev() { if (p) rad_dev_free(p, RAD_MEM_DEVICE); }
    template <class V> void up(const std::vector<V>& v) {
        if (p) rad_dev_free(p, RAD_MEM_DEVICE);
        bytes = (int64_t)(v.size() * sizeof(V));
        p = rad_dev_alloc(bytes > 0 ? bytes : 16, RAD_MEM_DEVICE);
        if (!p) { fprintf(stderr, "alloc failed\n"); std::exit(1); }
        rad_memcpy_async(p, v.data(), bytes, g_s);
        rad_stream_sync(g_s);
    }
    template <class V> std::vector<V> down() const {
        std::vector<V> v((size_t)bytes / sizeof(V));
        rad_memcpy_async(v.data(), p, bytes, g_s);
        rad_stream_sync(g_s);
        return v;
    }
};

RadTensor mat(void* data, uint32_t dt, int64_t rows, int64_t cols) {
    RadTensor t{};
    t.data = data; t.dtype = dt; t.rank = 2;
    t.shape[0] = rows; t.shape[1] = cols; t.stride[0] = cols; t.stride[1] = 1;
    return t;
}
RadTensor vec(void* data, uint32_t dt, int64_t n) {
    RadTensor t{};
    t.data = data; t.dtype = dt; t.rank = 1; t.shape[0] = n; t.stride[0] = 1;
    return t;
}
RadTensor none() { RadTensor t{}; t.dtype = RAD_DT_INVALID; return t; }

struct Plugin {
    void* h = nullptr;
    int (*count)() = nullptr;
    const RadKernelInfo* (*at)(int) = nullptr;
    bool open(const char* path) {
        h = rad::plugin_dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!h) { fprintf(stderr, "dlopen %s: %s\n", path, dlerror()); return false; }
        count = (int (*)())dlsym(h, "rad_kernel_count");
        at = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
        return count && at;
    }
    const RadKernelInfo* row(const char* name) const {
        for (int i = 0; i < count(); ++i)
            if (const RadKernelInfo* r = at(i); r && r->name && !std::strcmp(r->name, name)) return r;
        return nullptr;
    }
};

bool g_chain = false;
int launch(const RadKernelInfo* k, std::vector<RadTensor> t, std::vector<RadParam> p) {
    if (g_chain && k->domain == RAD_DOMAIN_DEVICE) p.push_back(RAD_INT("chain", 1));
    RadArgs a{};
    a.t = t.data(); a.n_t = (int)t.size();
    a.p = p.data(); a.n_p = (int)p.size();
    a.world_size = 1;
    const int rc = k->launch(&a, g_s);
    if (k->domain == RAD_DOMAIN_DEVICE) rad_stream_sync(g_s);
    if (rc < 0) fprintf(stderr, "launch %s: %d\n", k->name, rc);
    return rc;
}

std::mt19937 g_rng(42);
std::vector<uint16_t> rbf(size_t n, float sd) {
    std::normal_distribution<float> d(0.0f, sd);
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = rad_f32_to_bf16(d(g_rng));
    return v;
}
std::vector<float> rf(size_t n, float mean, float sd) {
    std::normal_distribution<float> d(mean, sd);
    std::vector<float> v(n);
    for (auto& x : v) x = d(g_rng);
    return v;
}

template <class V>
void same(const char* what, const std::vector<V>& dev, const std::vector<V>& host) {
    ++g_checks;
    size_t bad = 0, first = 0;
    for (size_t i = 0; i < dev.size(); ++i)
        if (std::memcmp(&dev[i], &host[i], sizeof(V)) != 0) { if (!bad) first = i; ++bad; }
    if (bad) {
        ++g_fail;
        printf("  FAIL %s: %zu of %zu differ (first at %zu)\n", what, bad, dev.size(), first);
    }
}

const RadKernelInfo *k_mix, *k_mix_ref, *k_ent, *k_ent_ref, *k_exp, *k_exp_ref;
const int64_t n = 2048, hc = 4, D = n * hc;

void test_rms_mix(int64_t M, bool with_k1, bool alias) {
    const auto d = rf((size_t)(M * D), 0.0f, 0.7f);
    const auto ref = rbf((size_t)(M * D), 20.0f);
    const auto y0 = alias ? ref : rbf((size_t)(M * D), 18.0f);
    const auto g = rf((size_t)D, 0.1f, 0.05f), k1 = rf((size_t)D, 1.0f, 0.02f);
    Dev dd, dr, dy, dg, dk;
    dd.up(d); dr.up(ref); dy.up(y0); dg.up(g); dk.up(k1);
    std::vector<RadParam> p = { RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc), RAD_F64("eps", 1e-6),
                                RAD_STR("dtype", "bf16") };
    void* yd = alias ? dr.p : dy.p;
    launch(k_mix, { mat(dd.p, RAD_F32, M, D), mat(dr.p, RAD_BF16, M, D), vec(dg.p, RAD_F32, D),
                    with_k1 ? vec(dk.p, RAD_F32, D) : none(), mat(yd, RAD_BF16, M, D) }, p);
    std::vector<float> hd = d, hg = g, hk = k1;
    std::vector<uint16_t> hr = ref, hy = y0;
    void* yh = alias ? hr.data() : hy.data();
    launch(k_mix_ref, { mat(hd.data(), RAD_F32, M, D), mat(hr.data(), RAD_BF16, M, D), vec(hg.data(), RAD_F32, D),
                        with_k1 ? vec(hk.data(), RAD_F32, D) : none(), mat(yh, RAD_BF16, M, D) }, p);
    const auto got = alias ? dr.down<uint16_t>() : dy.down<uint16_t>();
    const auto& want = alias ? hr : hy;
    char w[96];
    snprintf(w, sizeof w, "loop_rms_mix M=%lld k1=%d alias=%d chain=%d", (long long)M, with_k1, alias, g_chain);
    same(w, got, want);
    /* sanity: the delta's RMS per stream equals ref's (k1 = 1, g = 1 check by hand on row 0) */
}

void test_entry(int64_t M, int rms) {
    const auto a = rbf((size_t)(M * D), 20.0f), m = rbf((size_t)(M * D), 25.0f);
    const auto ws = rf((size_t)D, 1.0f, 0.1f), gs = rf((size_t)D, 0.1f, 0.05f);
    Dev da, dm, dw, dg, dc;
    da.up(a); dm.up(m); dw.up(ws); dg.up(gs);
    dc.up(std::vector<uint16_t>((size_t)(M * 2 * D), 0));
    std::vector<RadParam> p = { RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc), RAD_F64("eps", 1e-6),
                                RAD_STR("dtype", "bf16"), RAD_INT("rms_match", rms) };
    launch(k_ent, { mat(da.p, RAD_BF16, M, D), mat(dm.p, RAD_BF16, M, D), vec(dw.p, RAD_F32, D),
                    vec(dg.p, RAD_F32, D), mat(dc.p, RAD_BF16, M, 2 * D), mat(dm.p, RAD_BF16, M, D) }, p);
    std::vector<uint16_t> ha = a, hm = m, hc_((size_t)(M * 2 * D), 0);
    std::vector<float> hw = ws, hg = gs;
    launch(k_ent_ref, { mat(ha.data(), RAD_BF16, M, D), mat(hm.data(), RAD_BF16, M, D), vec(hw.data(), RAD_F32, D),
                        vec(hg.data(), RAD_F32, D), mat(hc_.data(), RAD_BF16, M, 2 * D),
                        mat(hm.data(), RAD_BF16, M, D) }, p);
    char w[96];
    snprintf(w, sizeof w, "loop_entry_pre rms_match=%d M=%lld h chain=%d", rms, (long long)M, g_chain);
    same(w, dm.down<uint16_t>(), hm);
    snprintf(w, sizeof w, "loop_entry_pre rms_match=%d M=%lld cat chain=%d", rms, (long long)M, g_chain);
    same(w, dc.down<uint16_t>(), hc_);
}

void test_expand_overwrite(int64_t M) {
    const int64_t R = 128;
    const auto t = rf((size_t)(M * R), 0.0f, 1.0f);
    const auto B = rbf((size_t)(D * R), 0.09f);
    std::vector<float> y((size_t)(M * D), std::nanf(""));
    const std::vector<float> k1((size_t)D, 0.0f);
    Dev dt, dB, dy, dk;
    dt.up(t); dB.up(B); dy.up(y); dk.up(k1);
    std::vector<RadParam> p = { RAD_INT("M", M), RAD_INT("N", D), RAD_INT("R", R), RAD_STR("dtype", "f32") };
    launch(k_exp, { mat(dt.p, RAD_F32, M, R), mat(dB.p, RAD_BF16, D, R), mat(dy.p, RAD_F32, M, D), none(),
                    vec(dk.p, RAD_F32, D) }, p);
    std::vector<float> ht = t, hy = y, hk = k1;
    std::vector<uint16_t> hB = B;
    launch(k_exp_ref, { mat(ht.data(), RAD_F32, M, R), mat(hB.data(), RAD_BF16, D, R), mat(hy.data(), RAD_F32, M, D),
                        none(), vec(hk.data(), RAD_F32, D) }, p);
    const auto got = dy.down<float>();
    size_t nan = 0;
    for (float v : got) nan += std::isnan(v);
    ++g_checks;
    if (nan) { ++g_fail; printf("  FAIL loop_expand overwrite M=%lld: %zu NaN left\n", (long long)M, nan); }
    char w[96];
    snprintf(w, sizeof w, "loop_expand overwrite M=%lld chain=%d", (long long)M, g_chain);
    same(w, got, hy);
}

void test_cascade_hop2(const RadKernelInfo* expand) {
    Dev dt, dw, db, dy, di, ds;
    std::vector<float> rank(65, 0.0f);
    rank[0] = 2.0f;
    rank[64] = 0.0f;  // sigmoid(0) = 1/2
    dt.up(rank);
    std::vector<float> w(2 * n * 32, 0.0f);
    w[0] = 1.0f;
    w[n * 32] = -1.0f;
    dw.up(w);
    std::vector<float> gate(2 * n + 1, 0.5f);
    gate.back() = 0.0f;
    db.up(gate);
    std::vector<uint16_t> stream(D, rad_f32_to_bf16(4.0f));
    dy.up(stream);
    if (launch(expand, {mat(dt.p, RAD_F32, 1, 65), vec(dw.p, RAD_F32, w.size()),
                        vec(db.p, RAD_F32, gate.size()), mat(dy.p, RAD_BF16, 1, D), none(), none()},
                        {RAD_INT("M", 1), RAD_INT("mode", 2)}) < 0) ++g_fail;
    stream[2 * n] = rad_f32_to_bf16(4.5f);
    stream[3 * n] = rad_f32_to_bf16(3.5f);
    same("HC-Cascade hop-2 injection touches only lanes 2 and 3", dy.down<uint16_t>(), stream);

    std::vector<float> delta(256 * 16, 0.0f);
    delta[7 * 16] = 0.001f;
    dw.up(delta);
    /* A delta smaller than BF16's step at this logit still selects expert 7 first. */
    dy.up(std::vector<uint16_t>(256, rad_f32_to_bf16(1.0f)));
    di.up(std::vector<int32_t>(8, -1));
    ds.up(std::vector<uint16_t>(8, 0));
    if (launch(expand, {mat(dt.p, RAD_F32, 1, 16), vec(dw.p, RAD_F32, delta.size()), none(),
                        mat(dy.p, RAD_BF16, 1, 256), mat(di.p, RAD_I32, 1, 8),
                        mat(ds.p, RAD_BF16, 1, 8)},
                        {RAD_INT("M", 1), RAD_INT("mode", 3)}) < 0) ++g_fail;
    same("HC-Cascade hop-2 top-k retains FP32 router deltas",
         di.down<int32_t>(), std::vector<int32_t>{7, 0, 1, 2, 3, 4, 5, 6});
}

}  /* namespace */

int main() {
#ifdef _WIN32
    setvbuf(stdout, nullptr, _IONBF, 0);
#else
    setvbuf(stdout, nullptr, _IOLBF, 0);
#endif
    RadDeviceProps dp{};
    if (rad_dev_count() < 1 || rad_dev_props(0, &dp) != RAD_OK || dp.is_host_backend) {
        printf("SKIP: no card\n");
        return 77;
    }
    Plugin lk;
    const char* pl = std::getenv("LOOPK_LIB_OVERRIDE");
    if (!lk.open(pl && *pl ? pl : LOOPK_LIB)) return 1;
    k_mix = lk.row("loopk_rms_mix"); k_mix_ref = lk.row("ref_loopk_rms_mix");
    k_ent = lk.row("loopk_entry_pre"); k_ent_ref = lk.row("ref_loopk_entry_pre");
    k_exp = lk.row("loopk_expand"); k_exp_ref = lk.row("ref_loopk_expand");
    if (!k_mix || !k_mix_ref || !k_ent || !k_ent_ref || !k_exp || !k_exp_ref) { printf("a row is missing\n"); return 1; }
    if (rad_dev_set(0) < 0 || rad_stream_create(&g_s, 0) != RAD_OK) { printf("no stream\n"); return 1; }
    printf("card: %s (%s)\n", dp.name, dp.arch);
    for (bool chain : { false, true }) {
        g_chain = chain;
        for (int64_t M : { 1, 7, 64, 300 }) {
            test_rms_mix(M, true, true);
            test_rms_mix(M, false, false);
            test_entry(M, 0);
            test_entry(M, 1);
            test_expand_overwrite(M);
        }
    }
    g_chain = false;
    const auto* cascade = lk.row("loopk_cascade_expand");
    if (!cascade) { printf("HC-Cascade row missing\n"); return 1; }
    test_cascade_hop2(cascade);
    printf("%d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
