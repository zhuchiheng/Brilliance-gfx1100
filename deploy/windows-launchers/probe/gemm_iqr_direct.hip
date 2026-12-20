// gemm_iqr_direct.hip -- one-TU rebuild of r3dh_gemm_iqr.hip so the launch's exact hipError_t
// is visible (r3dh_emit folds it into RAD_E_DEVICE and launch_form eats hipGetLastError()).
#include "E:/software/_brilliance_probe/libr3d/r3dh_gemm_iqr.hip"

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <string>

extern "C" int r3dh_rad_gated_had_quant_i8g(const RadArgs*, RadStream) { return -1; }

static uint32_t g_st = 12345u;
static inline uint32_t rnd() { g_st = g_st * 1664525u + 1013904223u; return (g_st >> 8) & 0xffffu; }

struct StoredWeight { std::vector<uint8_t> w, s; uint32_t wdt = 0, sdt = 0; };

static bool build_weight(int N, int K, uint32_t bits, int run, StoredWeight* out, const char** why) {
    RadEncoding enc; rad_enc_clear(&enc);
    rad_enc_copy_str(enc.scheme, "trellis");
    rad_enc_copy_str(enc.transform, "fwht128");
    rad_enc_add_plane(&enc, "codes", bits, 1, 1);
    rad_enc_add_plane(&enc, "scale", RAD_F32, 1, 0);
    const int t1 = rad_enc_add_table(&enc, "trellis", RAD_I8, 65536, 1);
    enc.plane[t1].block[0] = run; enc.plane[t1].block[1] = 0;
    rad_enc_add_table(&enc, "trellis.mad", RAD_U32, 2, 1);
    rad_enc_add_plane(&enc, "scale.col", RAD_F32, 0, 128);

    const int ic = rad_enc_find(&enc, "codes"), is = rad_enc_find(&enc, "scale");
    const int ia = rad_enc_find(&enc, "trellis"), im = rad_enc_find(&enc, "trellis.mad");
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
        for (size_t i = 0; i < buf[1].size() / 4; ++i) sp[i] = std::ldexp(1.0f + (float)(rnd() % 64) / 64.0f, -9 - (int)(rnd() % 4));
    }
    { uint32_t* ab = (uint32_t*)buf[3].data(); ab[0] = (rnd() & 0xFFFFFFu) | 1u; ab[1] = rnd(); }
    {
        const uint32_t A = ((uint32_t*)buf[3].data())[0], Bc = ((uint32_t*)buf[3].data())[1];
        int8_t* tb = (int8_t*)buf[2].data();
        for (uint32_t s2 = 0; s2 < 65536u; ++s2) {
            const uint32_t hv = ((s2 & 0xFFFFFFu) * A + Bc) & 0x3F3F3F3Fu;
            tb[s2] = (int8_t)((int)((hv & 0xFFu) + ((hv >> 8) & 0xFFu) + ((hv >> 16) & 0xFFu) + (hv >> 24)) - 126);
        }
    }
    {
        float* cf = (float*)buf[4].data();
        for (size_t i = 0; i < buf[4].size() / 4; ++i) cf[i] = std::ldexp(1.0f, (int)(rnd() % 4) - 1);
    }
    auto pnt = [&](int z) {
        RadTensor x; std::memset(&x, 0, sizeof x);
        x.data = buf[z].data(); x.dtype = enc.plane[idx[z]].dtype;
        x.rank = 2; x.shape[0] = rr[z]; x.shape[1] = cc[z];
        rad_tensor_pack(&x); return x;
    };
    const int selw[3] = { ic, ia, im };
    const int sels[2] = { is, il };
    RadTensor pw[3] = { pnt(0), pnt(2), pnt(3) };
    RadTensor ps2[2] = { pnt(1), pnt(4) };
    RadTensor batch[8];
    {
        std::vector<RadParam> lp = {
            { "N", RAD_P_INT, N, 0, nullptr, 0.0 }, { "K", RAD_P_INT, K, 0, nullptr, 0.0 },
            { "N_odd", RAD_P_INT, N, 0, nullptr, 0.0 }, { "K_odd", RAD_P_INT, K, 0, nullptr, 0.0 },
            { "group", RAD_P_INT, 128, 0, nullptr, 0.0 }, { "dtype", RAD_P_STR, 0, 0, "i8a8h", 0.0 },
            { "parts", RAD_P_INT, 2, 0, nullptr, 0.0 } };
        RadLayout lw{}, ls{};
        if (r3dh_rad_layout_iqr(lp.data(), (int)lp.size(), 2, &enc, selw, pw, 3, &lw) != RAD_OK || lw.bytes <= 0) { *why = "layout(w) refused"; return false; }
        if (r3dh_rad_layout_iqr(lp.data(), (int)lp.size(), 3, &enc, sels, ps2, 2, &ls) != RAD_OK || ls.bytes <= 0) { *why = "layout(s) refused"; return false; }
        out->w.assign((size_t)lw.bytes, 0); out->s.assign((size_t)ls.bytes, 0);
        if (r3dh_rad_relayout_iqr(lp.data(), (int)lp.size(), 2, &enc, selw, pw, 3, out->w.data(), lw.bytes) != RAD_OK) { *why = "relayout(w) refused"; return false; }
        if (r3dh_rad_relayout_iqr(lp.data(), (int)lp.size(), 3, &enc, sels, ps2, 2, out->s.data(), ls.bytes) != RAD_OK) { *why = "relayout(s) refused"; return false; }
        out->wdt = (uint32_t)lw.dtype; out->sdt = (uint32_t)ls.dtype;
    }
    return true;
}

int main(int argc, char** argv) {
    const int N = 12288, K = 2048, M = 1;
    const int want_bits = argc > 1 ? std::atoi(argv[1]) : 5;
    const uint32_t bits = want_bits == 3 ? RAD_U3 : want_bits == 4 ? RAD_U4 : RAD_U5;
    const int run = argc > 2 ? std::atoi(argv[2]) : 256;
    const int kw = argc > 3 ? std::atoi(argv[3]) : 0;
    const int vg = argc > 4 ? std::atoi(argv[4]) : 0;

    if (hipInit(0) != hipSuccess) return 1;
    hipDeviceProp_t prop{}; hipGetDeviceProperties(&prop, 0);
    std::printf("device: %s | u%d run=%d kw=%d vg=%d M=%d\n", prop.name, want_bits, run, kw, vg, M);

    StoredWeight sw; const char* why = "";
    if (!build_weight(N, K, bits, run, &sw, &why)) { std::printf("weight refused: %s\n", why); return 1; }
    std::printf("stored w=%zu B s=%zu B dt=%u/%u\n", sw.w.size(), sw.s.size(), sw.wdt, sw.sdt);

    void *dw = nullptr, *ds = nullptr, *da = nullptr, *das = nullptr, *dy = nullptr;
    hipMalloc(&dw, sw.w.size()); hipMemcpy(dw, sw.w.data(), sw.w.size(), hipMemcpyHostToDevice);
    hipMalloc(&ds, sw.s.size()); hipMemcpy(ds, sw.s.data(), sw.s.size(), hipMemcpyHostToDevice);
    std::vector<int8_t> ha((size_t)M * K, 1); std::vector<float> has((size_t)M * (K / 128), 0.01f);
    std::vector<uint16_t> hy((size_t)M * N, 0);
    hipMalloc(&da, ha.size()); hipMemcpy(da, ha.data(), ha.size(), hipMemcpyHostToDevice);
    hipMalloc(&das, has.size() * 4); hipMemcpy(das, has.data(), has.size() * 4, hipMemcpyHostToDevice);
    hipMalloc(&dy, hy.size() * 2); hipMemcpy(dy, hy.data(), hy.size() * 2, hipMemcpyHostToDevice);

    auto t2 = [&](void* d, uint32_t dt, long long r, long long c) {
        RadTensor t{}; t.data = d; t.dtype = dt; t.rank = 2; t.shape[0] = r; t.shape[1] = c;
        t.stride[0] = c; t.stride[1] = 1; rad_tensor_pack(&t); return t;
    };
    RadTensor ops[5] = { t2(da, RAD_I8, M, K), t2(das, RAD_F32, M, K / 128), t2(dw, sw.wdt, N, K),
                         t2(ds, sw.sdt, N, K / 128), t2(dy, RAD_BF16, M, N) };
    std::vector<RadParam> pp = {
        { "M", RAD_P_INT, M, 0, nullptr, 0.0 }, { "N", RAD_P_INT, N, 0, nullptr, 0.0 },
        { "K", RAD_P_INT, K, 0, nullptr, 0.0 }, { "group", RAD_P_INT, 128, 0, nullptr, 0.0 },
        { "dtype", RAD_P_STR, 0, 0, "i8a8h", 0.0 },
        { "kw", RAD_P_INT, kw, 0, nullptr, 0.0 }, { "vgpr", RAD_P_INT, vg, 0, nullptr, 0.0 } };
    RadArgs args{}; args.t = ops; args.n_t = 5; args.p = pp.data(); args.n_p = (int)pp.size();
    args.rank = 0; args.world_size = 1; args.kv_used_max_h = -1; args.wgp_count = prop.multiProcessorCount;

    hipStream_t st = nullptr; hipStreamCreateWithFlags(&st, hipStreamNonBlocking);
    const int rc = r3dh_rad_gemm_iqr_m64(&args, (RadStream)st);
    const hipError_t le = hipGetLastError();
    std::printf("launch rc=%d (%s) hipLast=%d (%s)\n", rc, rad_strerror(rc), (int)le, hipGetErrorString(le));
    if (rc == RAD_OK) {
        hipError_t e = hipDeviceSynchronize();
        std::printf("sync=%d (%s)\n", (int)e, hipGetErrorString(e));
    }
    return rc == RAD_OK ? 0 : 2;
}