// moe_w4nl_probe.cpp -- time the real grouped MoE GEMM rows at the engine's decode geometry.
//
// Why: the kbench fixture carries no moe_gemm_q case for the w4nl rows (the i8a8 standard
// fixture's geometry change drops every other dtype at record time), so the benchmark harness
// cannot be pointed at them. This probe drives the rows directly, the way i8v_probe.cpp drives
// the narrow GEMMs: load libr3d.dll, resolve the rows through rad_kernel_at, build the operands
// each row's contract demands at the production shapes (N/K/n_expert/top_k of the 35B-A3B
// container, the short-run routing of a decode step), and time back-to-back batches.
//
// Arms (rows of op "moe_gemm_q"):
//   moe_gemm_iqr  : the production container's form -- computed-trellis (tcq_code=mad) 4-bit
//                   experts through the row's own layout/relayout hooks (selftest_util's
//                   st_moe_iqr_case transplanted, B=4 L=16 run=128).
//   moe_gemm_w4nl : codebook int4 (w4nl64a8i8h) through halo_rad_layout_moe_w4.
//   moe_gemm_i8a8 : int8 experts (i8a8h) -- the transcode candidate's comparison arm.
//
// Geometry (docs sec 266 profile) and routing (sec 352):
//   S1 gate_up_shexp : N=1024 K=2048, token a,   a_group 256, parts 2
//   S2 down_shexp    : N=2048 K=512,  sorted a,  a_group 128, parts 1
//   S2 short-K arms  : same, K=256 / K=128 (nkb 2 / 1): per-run fixed overhead ablation.
// n_expert=256, top_k=8. Routing: T = M*8 rows spread as runs of L consecutive rows over T/L
// experts from expert 100. L=1 is production decode (single-row runs, the dot path at runs <=
// kDotRows=2); L>=3 forces the WMMA tile path through the real row layout. L is capped by M for
// the token-order shape (a run holds distinct tokens) and by T otherwise.
//
// Timing-only: numerics are proven by r3d_selftest (build_w4nl_case, check_moe_iqr_numerics);
// the bytes here are pseudo-random so no read is skipped and nothing denormals away.
//
// Build:
//   clang++ -O2 -std=c++17 -D__HIP_PLATFORM_AMD__ -I"$hip\include" -I"E:\...\_brilliance_probe" ^
//     moe_w4nl_probe.cpp -o moe_w4nl_probe.exe -L"$hip\lib" -lamdhip64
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
    void* ptrs(const std::vector<void*>& v) {   // device array of device pointers (matches the official test upload)
        void* d = nullptr;
        if (hipMalloc(&d, v.size() * sizeof(void*)) != hipSuccess) return nullptr;
        dev.push_back(d);
        if (hipMemcpy(d, v.data(), v.size() * sizeof(void*), hipMemcpyHostToDevice) != hipSuccess) return nullptr;
        return d;
    }
    void free_all() {
        for (void* d : dev) (void)hipFree(d);
        for (void* d : host) (void)hipHostFree(d);
        dev.clear(); host.clear();
    }
};

static const float kTable[16] = { 1.125f, 3.25f, 5.5f, 8.0f, 11.0f, 14.0f, 18.0f, 22.0f,
                                  -1.125f, -3.25f, -5.5f, -8.0f, -11.0f, -14.0f, -18.0f, -22.0f };

int main(int argc, char** argv) {
    const char* lib = argc > 1 ? argv[1] : "libr3d.dll";
    const char* arm = argc > 2 ? argv[2] : "all";   // iqr | w4nl | i8a8 | all

    CHECK(hipInit(0));
    hipDeviceProp_t prop{};
    CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("device: %s (%s), %d CU\n", prop.name, prop.gcnArchName, prop.multiProcessorCount);

    void* h = load_lib(lib);
    if (!h) { std::printf("cannot load %s\n", lib); return 1; }
    auto kcnt = (CountFn)load_sym(h, "rad_kernel_count");
    auto kat = (AtFn)load_sym(h, "rad_kernel_at");
    auto kin = (InitFn)load_sym(h, "rad_init");   // optional on this plugin
    if (!kcnt || !kat) { std::printf("plugin registry symbols missing\n"); return 1; }
    if (kin) (void)kin();
    const RadKernelInfo *ri = nullptr, *rw = nullptr, *r8 = nullptr;
    const bool use_model = std::strcmp(arm, "imodel") == 0;
    if (use_model) arm = "iqr";
    for (int i = 0; i < kcnt(); ++i) {
        const RadKernelInfo* k = kat(i);
        if (!k || !k->name) continue;
        if (use_model ? !std::strcmp(k->name, "model_moe_iqr_512_768_strict")
                     : !std::strcmp(k->name, "moe_gemm_iqr")) ri = k;
        else if (!std::strcmp(k->name, "moe_gemm_w4nl")) rw = k;
        else if (!std::strcmp(k->name, "moe_gemm_i8a8")) r8 = k;
    }
    std::printf("rows: iqr=%p w4nl=%p i8a8=%p\n", (void*)!!ri, (void*)!!rw, (void*)!!r8);
    if (!ri || !rw || !r8) { std::printf("a row is missing from the plugin\n"); return 1; }

    hipStream_t st = nullptr;
    CHECK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));

    const long long NE = 256, TK = 8;
    struct Geom { const char* name; int N, K, AG; int order; int ne, tk; };   // 0 token, 1 sorted
    const Geom geoms[] = {
        { "S0 fixture 512/2560 t",   512, 2560, 128, 0, 512, 10 },   // = tests/r3d_moe_iqr_fixture.h params
        { "S1 N1024 K2048 token AG256", 1024, 2048, 256, 0, 256, 8 },
        { "S2 N2048 K512  sorted AG128", 2048, 512, 128, 1, 256, 8 },
        { "S2 N2048 K256  sorted AG128", 2048, 256, 128, 1, 256, 8 },
        { "S2 N2048 K128  sorted AG128", 2048, 128, 128, 1, 256, 8 },
    };

    struct Arm { const RadKernelInfo* k; const char* tag; int kind; };  // 0 iqr 1 w4nl 2 i8a8
    const Arm arms[] = { { ri, "iqr (mad trellis u4, production form)", 0 },
                         { rw, "w4nl (codebook int4)", 1 },
                         { r8, "i8a8 (int8 experts)", 2 } };

    for (const Arm& A : arms) {
        const char* nm = A.kind == 0 ? "iqr" : A.kind == 1 ? "w4nl" : "i8a8";
        if (std::strcmp(arm, "all") && std::strcmp(arm, nm)) continue;
        std::printf("\n--- moe_gemm_q / %s ---\n", A.tag);
        std::printf("%-30s %2s %3s %10s %8s %9s %8s %3s\n",
                    "geometry", "M", "runL", "MiB wt/call", "us/call", "host us", "GB/s eff", "pd");
        double tot = 0.0;

        for (const Geom& g : geoms) {
            const int N = g.N, K = g.K, AG = g.AG;
            const long long NE = g.ne, TK = g.tk;
            const bool sorted_a = g.order == 1;
            const int G = A.kind == 1 ? 64 : 128;          // scale group
            const int NG = K / G;
            const int sct = A.kind == 0 ? K / 128 : NG;   // scale tensor columns

            for (int M : { 1, 2, 4, 8 }) {
              for (int L : { 1, 2, 4, 8 }) {
                const int T0 = M * (int)TK;
                if (L > T0 || T0 % L != 0) continue;
                if (g.order == 0 && L > M) continue;
                const int T = M * (int)TK;
                const int AR = sorted_a ? T : M;
                const int nrun = T / L;      // hot experts = runs; rows per run = L
                const int hot0 = 100;

                Pool P;
                std::vector<std::vector<uint8_t>> wj((size_t)NE), sj((size_t)NE);
                uint32_t wdt = 0, sdt = 0;
                double mbRead = 0.0;
                bool bad = false;
                const char* why = "";
                char whybuf[64];

                // hook params (no tensors needed by layout): the iqr hook takes the bare list
                std::vector<RadParam> lp = {
                    { "N", RAD_P_INT, N, 0, nullptr, 0.0 },
                    { "K", RAD_P_INT, K, 0, nullptr, 0.0 },
                    { "N_odd", RAD_P_INT, N, 0, nullptr, 0.0 },
                    { "K_odd", RAD_P_INT, K, 0, nullptr, 0.0 },
                    { "group", RAD_P_INT, 128, 0, nullptr, 0.0 },
                    { "dtype", RAD_P_STR, 0, 0,
                      A.kind == 1 ? "w4nl64a8i8h" : "i8a8h", 0.0 },
                    { "parts", RAD_P_INT, sorted_a ? 1 : 2, 0, nullptr, 0.0 } };

                int hotc = 0;
                for (int e = 0; e < (int)NE && !bad; ++e) {
                    const bool hot = (e >= hot0 && e < hot0 + nrun);
                    if (!hot) { wj[e].assign(4, 0); sj[e].assign(4, 0); continue; }
                    ++hotc;
                    if (A.kind == 0) {
                        // ---- IQR expert: the st_moe_iqr_case planes (B=4, L=16, run=128)
                        RadEncoding enc; rad_enc_clear(&enc);
                        rad_enc_copy_str(enc.scheme, "trellis");
                        rad_enc_copy_str(enc.transform, "fwht128");
                        rad_enc_add_plane(&enc, "codes", RAD_U4, 1, 1);
                        rad_enc_add_plane(&enc, "scale", RAD_F32, 1, 0);
                        const int t1 = rad_enc_add_table(&enc, "trellis", RAD_I8, 1 << 16, 1);
                        enc.plane[t1].block[0] = 128; enc.plane[t1].block[1] = 0;
                        rad_enc_add_table(&enc, "trellis.mad", RAD_U32, 2, 1);
                        rad_enc_add_plane(&enc, "scale.col", RAD_F32, 0, 128);
                        const int ic = rad_enc_find(&enc, "codes");
                        const int is = rad_enc_find(&enc, "scale");
                        const int ia = rad_enc_find(&enc, "trellis");
                        const int im = rad_enc_find(&enc, "trellis.mad");
                        const int il = rad_enc_find(&enc, "scale.col");
                        // plane buffers at their own extents
                        int64_t rr[5], cc[5];
                        std::vector<uint8_t> buf[5];
                        const int idx[5] = { ic, is, ia, im, il };
                        for (int z = 0; z < 5; ++z) {
                            rad_enc_plane_dims(&enc.plane[idx[z]], N, K, &rr[z], &cc[z]);
                            const int64_t rb = rad_enc_row_bytes(enc.plane[idx[z]].dtype, cc[z]);
                            buf[z].assign((size_t)(rr[z] * rb), 0);
                        }
                        for (auto& x : buf[0]) x = (uint8_t)rnd();               // 4-bit codes
                        { float* sp = (float*)buf[1].data();                    // row scales, every f32
                          for (size_t i = 0; i < buf[1].size() / 4; ++i)
                              sp[i] = std::ldexp(1.0f + (float)(rnd() % 64) / 64.0f, -9 - (int)(rnd() % 4)); }
                        { uint32_t* ab = (uint32_t*)buf[3].data();               // mad A odd, B any
                          ab[0] = (rnd() & 0xFFFFFFu) | 1u; ab[1] = rnd(); }
                        { const uint32_t A = ((uint32_t*)buf[3].data())[0], Bc = ((uint32_t*)buf[3].data())[1];
                          int8_t* tb = (int8_t*)buf[2].data();                   // trellis = mad(index,A,B)
                          for (uint32_t s2 = 0; s2 < 65536u; ++s2) {
                              const uint32_t hv = ((s2 & 0xFFFFFFu) * A + Bc) & 0x3F3F3F3Fu;
                              tb[s2] = (int8_t)((int)((hv & 0xFFu) + ((hv >> 8) & 0xFFu) +
                                                      ((hv >> 16) & 0xFFu) + (hv >> 24)) - 126);
                          } }
                        { float* cf = (float*)buf[4].data();                     // col scales, every f32
                          for (size_t i = 0; i < buf[4].size() / 4; ++i)
                              cf[i] = std::ldexp(1.0f, (int)(rnd() % 4) - 1); }
                        auto pnt = [&](int z) {
                            RadTensor x; std::memset(&x, 0, sizeof x);
                            x.data = buf[z].data();
                            x.dtype = enc.plane[idx[z]].dtype;
                            x.rank = 2; x.shape[0] = rr[z]; x.shape[1] = cc[z];
                            rad_tensor_pack(&x);
                            return x; };
                        const int selw[3] = { ic, ia, im };
                        const int sels[2] = { is, il };
                        RadTensor pw[3] = { pnt(0), pnt(2), pnt(3) };
                        RadTensor ps2[2] = { pnt(1), pnt(4) };
                        RadLayout lw{}, ls{};
                        const int rl1 = A.k->layout(lp.data(), (int)lp.size(), 2, &enc, selw, pw, 3, &lw);
                        if (rl1 != RAD_OK || lw.bytes <= 0) {
                            std::printf("   [iqr layout(w) rc=%d bytes=%lld]\n", rl1, (long long)lw.bytes);
                            bad = true; why = "iqr layout refused"; break;
                        }
                        const int rl2 = A.k->layout(lp.data(), (int)lp.size(), 3, &enc, sels, ps2, 2, &ls);
                        if (rl2 != RAD_OK || ls.bytes <= 0) {
                            std::printf("   [iqr layout(s) rc=%d bytes=%lld]\n", rl2, (long long)ls.bytes);
                            bad = true; why = "iqr scale layout refused"; break;
                        }
                        wj[e].assign((size_t)lw.bytes, 0);
                        sj[e].assign((size_t)ls.bytes, 0);
                        const int rw1 = A.k->relayout(lp.data(), (int)lp.size(), 2, &enc, selw, pw, 3,
                                                     wj[e].data(), lw.bytes);
                        if (rw1 != RAD_OK) {
                            std::printf("   [iqr relayout(w) rc=%d lw.bytes=%lld]\n", rw1, (long long)lw.bytes);
                            bad = true; why = "iqr relayout refused"; break;
                        }
                        const int rs1 = A.k->relayout(lp.data(), (int)lp.size(), 3, &enc, sels, ps2, 2,
                                                     sj[e].data(), ls.bytes);
                        if (rs1 != RAD_OK) {
                            std::printf("   [iqr relayout(s) rc=%d ls.bytes=%lld]\n", rs1, (long long)ls.bytes);
                            bad = true; why = "iqr relayout refused"; break;
                        }
                        wdt = lw.dtype; sdt = ls.dtype;
                        if (hotc == 1) std::printf("   [iqr stored: w %lld B, s %lld B, dtype %u/%u]\n",
                                                   (long long)lw.bytes, (long long)ls.bytes,
                                                   lw.dtype, ls.dtype);
                        mbRead = (double)nrun * (double)(wj[e].size() + sj[e].size()) / (1024.0 * 1024.0);
                    } else if (A.kind == 1) {
                        // ---- W4NL expert: halo_rad_layout_moe_w4 (the r3d_selftest w4nl case)
                        std::vector<uint8_t> codes((size_t)N * K / 2), sc((size_t)N * NG);
                        for (auto& x : codes) x = (uint8_t)rnd();
                        for (auto& x : sc)
                            x = (uint8_t)((((rnd() % 8u) + 4u) << 3) | (rnd() & 7u) | ((rnd() & 1u) << 7));
                        float lvl = 0x1p-13f;   // kW4G64Scale
                        std::vector<float> tab(16);
                        for (int i = 0; i < 16; ++i) tab[i] = kTable[i];
                        auto plane = [](RadTensor& t, void* d, uint32_t dt, long long r, long long cc) {
                            t = RadTensor{}; t.data = d; t.dtype = dt; t.rank = 2;
                            t.shape[0] = r; t.shape[1] = cc; t.stride[0] = cc; t.stride[1] = 1; };
                        RadTensor pw[2], ps2[2];
                        plane(pw[0], codes.data(), RAD_U4, N, K);
                        plane(pw[1], tab.data(), RAD_F32, 1, 16);
                        plane(ps2[0], sc.data(), RAD_F8E4M3, N, NG);
                        plane(ps2[1], &lvl, RAD_F32, 1, 1);
                        RadEncoding enc; rad_enc_clear(&enc);
                        rad_enc_copy_str(enc.scheme, "affine");
                        rad_enc_copy_str(enc.transform, "fwht128");
                        enc.n_planes = 4;
                        rad_enc_copy_str(enc.plane[0].role, "codes");
                        enc.plane[0].dtype = RAD_U4; enc.plane[0].kind = RAD_PLANE_TILED;
                        enc.plane[0].block[0] = 1; enc.plane[0].block[1] = 1;
                        rad_enc_copy_str(enc.plane[1].role, "scale");
                        enc.plane[1].dtype = RAD_F8E4M3; enc.plane[1].kind = RAD_PLANE_TILED;
                        enc.plane[1].block[0] = 1; enc.plane[1].block[1] = G;
                        rad_enc_copy_str(enc.plane[2].role, "scale.1");
                        enc.plane[2].dtype = RAD_F32; enc.plane[2].kind = RAD_PLANE_TILED;
                        enc.plane[2].block[0] = 0; enc.plane[2].block[1] = 0;
                        rad_enc_copy_str(enc.plane[3].role, "table");
                        enc.plane[3].dtype = RAD_F32; enc.plane[3].kind = RAD_PLANE_TABLE;
                        enc.plane[3].extent[0] = 1; enc.plane[3].extent[1] = 16;
                        const int sel_w[2] = { 0, 3 }, sel_s[2] = { 1, 2 };
                        RadLayout lw{}, ls{};
                        if (A.k->layout(lp.data(), (int)lp.size(), 2, &enc, sel_w, pw, 2, &lw) != RAD_OK ||
                            lw.bytes <= 0 ||
                            A.k->layout(lp.data(), (int)lp.size(), 3, &enc, sel_s, ps2, 2, &ls) != RAD_OK ||
                            ls.bytes <= 0) { bad = true; why = "w4nl layout refused"; break; }
                        wj[e].assign((size_t)lw.bytes, 0);
                        sj[e].assign((size_t)ls.bytes, 0);
                        if (A.k->relayout(lp.data(), (int)lp.size(), 2, &enc, sel_w, pw, 2,
                                          wj[e].data(), lw.bytes) != RAD_OK ||
                            A.k->relayout(lp.data(), (int)lp.size(), 3, &enc, sel_s, ps2, 2,
                                          sj[e].data(), ls.bytes) != RAD_OK) {
                            bad = true; why = "w4nl relayout refused"; break;
                        }
                        wdt = (uint32_t)lw.dtype; sdt = RAD_F8E4M3;
                        mbRead = (double)nrun * (double)(wj[e].size() + sj[e].size()) / (1024.0 * 1024.0);
                    } else {
                        // ---- plain int8 expert (no hooks): bytes + bf16 scales per 128 of K
                        wj[e].assign((size_t)N * K, 0);
                        for (auto& x : wj[e]) x = (uint8_t)rnd();
                        sj[e].assign((size_t)N * (K / 128) * 2, 0);
                        for (auto& x : sj[e]) x = (uint8_t)(rnd() & 0x3fu);
                        wdt = RAD_I8; sdt = RAD_BF16;
                        mbRead = (double)nrun * (double)(wj[e].size() + sj[e].size()) / (1024.0 * 1024.0);
                    }
                }

                if (!bad) {
                    auto tabt = [&](const std::vector<std::vector<uint8_t>>& all, int par,
                                    uint32_t dt, long long cols) -> RadTensor {
                        const long long n = NE / 2;
                        std::vector<void*> ptr;
                        for (long long x = 0; x < n; ++x)
                            ptr.push_back(P.put(all[2 * x + par].data(), all[2 * x + par].size()));
                        RadTensor t{};
                        t.data = P.ptrs(ptr); t.dtype = dt; t.rank = 3;
                        t.shape[0] = n; t.shape[1] = N; t.shape[2] = cols;
                        t.stride[0] = 0; t.stride[1] = cols; t.stride[2] = 1;
                        return t;
                    };
                    std::vector<int8_t> a((size_t)AR * K, 1);
                    std::vector<float> as((size_t)AR * (K / AG), 0.01f);
                    std::vector<int32_t> sorted(T), off((size_t)NE + 1, 0);
                    for (int i = 0; i < T; ++i) sorted[i] = sorted_a ? i : (i % M);
                    for (int e = 0; e <= (int)NE; ++e)
                        off[e] = (e <= hot0) ? 0 : (e < hot0 + nrun ? (e - hot0) * L : T);
                    std::vector<uint16_t> hy((size_t)T * N, 0x7fc0u);

                    auto dense2 = [&](const void* src, size_t n, uint32_t dt,
                                      long long r, long long cc) {
                        RadTensor t{}; t.data = P.put(src, n); t.dtype = dt; t.rank = 2;
                        t.shape[0] = r; t.shape[1] = cc; t.stride[0] = cc; t.stride[1] = 1;
                        return t; };
                    auto vec1 = [&](const void* src, size_t n, uint32_t dt, long long cnt) {
                        RadTensor t{}; t.data = P.put(src, n); t.dtype = dt; t.rank = 1;
                        t.shape[0] = cnt; t.stride[0] = 1; return t; };

                    // contract order: a, a_scale, w, w_scale, sorted_tok, expert_offset,
                    //                 w_odd, w_odd_scale, y, split(absent)
                    RadTensor ops[10];
                    ops[0] = dense2(a.data(), a.size(), RAD_I8, AR, K);
                    ops[1] = dense2(as.data(), as.size() * 4, RAD_F32, AR, K / AG);
                    ops[2] = tabt(wj, 0, wdt, K);
                    ops[3] = tabt(sj, 0, sdt, sct);
                    ops[4] = vec1(sorted.data(), (size_t)T * 4, RAD_I32, T);
                    ops[5] = vec1(off.data(), (size_t)(NE + 1) * 4, RAD_I32, NE + 1);
                    ops[6] = tabt(wj, 1, wdt, K);
                    ops[7] = tabt(sj, 1, sdt, sct);
                    ops[8] = dense2(hy.data(), hy.size() * 2, RAD_BF16, T, N);
                    ops[9] = RadTensor{};

                    std::vector<RadParam> pp = {
                        { "M", RAD_P_INT, M, 0, nullptr, 0.0 },
                        { "N", RAD_P_INT, N, 0, nullptr, 0.0 },
                        { "K", RAD_P_INT, K, 0, nullptr, 0.0 },
                        { "n_expert", RAD_P_INT, NE, 0, nullptr, 0.0 },
                        { "top_k", RAD_P_INT, TK, 0, nullptr, 0.0 },
                        { "group", RAD_P_INT, 128, 0, nullptr, 0.0 },
                        { "a_order", RAD_P_STR, 0, 0, sorted_a ? "sorted" : "token", 0.0 },
                        { "dtype", RAD_P_STR, 0, 0,
                          A.kind == 1 ? "w4nl64a8i8h" : "i8a8h", 0.0 },
                        { "N_odd", RAD_P_INT, N, 0, nullptr, 0.0 },
                        { "K_odd", RAD_P_INT, K, 0, nullptr, 0.0 },
                        { "parts", RAD_P_INT, sorted_a ? 1 : 2, 0, nullptr, 0.0 },
                        { "a_group", RAD_P_INT, AG, 0, nullptr, 0.0 },
                        { "pd", RAD_P_INT, 1, 0, nullptr, 0.0 } };
                    const int pdidx = (int)pp.size() - 1;   /* the dot path's prefetch depth */

                    RadArgs args{};
                    args.t = ops; args.n_t = 10;
                    args.p = pp.data(); args.n_p = (int)pp.size();
                    args.rank = 0; args.world_size = 1;
                    args.kv_used_max_h = -1;
                    args.wgp_count = prop.multiProcessorCount;
                    if (A.k->scratch) {
                        const int64_t sb = A.k->scratch(&args);
                        if (sb < 0) { bad = true; why = "scratch query failed"; }
                        else if (sb > 0) {
                            void* scp = P.put(nullptr, (size_t)sb);
                            if (!scp) { bad = true; why = "scratch alloc failed"; }
                            args.scratch = scp; args.scratch_bytes = sb;
                        }
                    }

                    if (!bad) {
                        /* the dot path's prefetch-depth sweep: iqr at L==1 (the single-row dot run)
                         * is the only place PD moves; every other arm/config runs PD=1 once. */
                        const int pdv_list[3] = { 1, 2, 4 };
                        const int npdv = (A.kind == 0 && L == 1) ? 3 : 1;
                        for (int pi = 0; pi < npdv; ++pi) {
                            const int pdv = pdv_list[pi];
                            pp[pdidx].ival = pdv;
                            const hipError_t pre = hipGetLastError();   // stale-error probe (b460 lesson)
                            int rc = A.k->launch(&args, (RadStream)st);
                            const hipError_t post = hipGetLastError();  // what the row's CHK saw
                            (void)hipGetLastError();
                            CHECK(hipDeviceSynchronize());
                            if (rc != RAD_OK) { bad = true; std::snprintf((char*)whybuf, sizeof whybuf,
                                                                          "launch pd%d rc=%d pre=%d post=%d",
                                                                          pdv, rc, (int)pre, (int)post);
                                               why = whybuf; }
                            else {
                                for (int i = 0; i < 8; ++i) (void)A.k->launch(&args, (RadStream)st);
                                CHECK(hipDeviceSynchronize());
                                std::vector<double> g2;
                                for (int rep = 0; rep < 5; ++rep) {
                                    const int n = 32;
                                    hipEvent_t f0, f1;
                                    CHECK(hipEventCreate(&f0)); CHECK(hipEventCreate(&f1));
                                    CHECK(hipEventRecord(f0, st));
                                    for (int i = 0; i < n; ++i) (void)A.k->launch(&args, (RadStream)st);
                                    CHECK(hipEventRecord(f1, st));
                                    CHECK(hipEventSynchronize(f1));
                                    float m2 = 0.f;
                                    CHECK(hipEventElapsedTime(&m2, f0, f1));
                                    (void)hipEventDestroy(f0); (void)hipEventDestroy(f1);
                                    if (m2 > 0.f) g2.push_back(m2 * 1000.0 / n);
                                }
                                if (g2.empty()) { bad = true; why = "no timings"; }
                                else {
                                    std::sort(g2.begin(), g2.end());
                                    const double us = g2[g2.size() / 2];
                                    double host = 0.0;
                                    {
                                        auto t0 = std::chrono::steady_clock::now();
                                        for (int i = 0; i < 64; ++i) (void)A.k->launch(&args, (RadStream)st);
                                        auto t1 = std::chrono::steady_clock::now();
                                        CHECK(hipDeviceSynchronize());
                                        host = std::chrono::duration<double, std::micro>(t1 - t0).count() / 64.0;
                                    }
                                    const double gbs = us > 0 ? mbRead / (us * 1e-6) / 1024.0 : 0.0;
                                    std::printf("%-30s %2d %3d %10.2f %8.1f %9.2f %8.1f %3d\n",
                                                g.name, M, L, mbRead, us, host, gbs, pdv);
                                    tot += us;
                                }
                            }
                        }
                    }
                }
                if (bad) std::printf("%-30s %2d L%d  FAIL: %s\n", g.name, M, L, why);
                P.free_all();
            }
            }
        }
        std::printf("  arm sum over both shapes x M(1,2,4,8): %.1f us\n", tot);
    }
    (void)hipStreamDestroy(st);
    return 0;
}
