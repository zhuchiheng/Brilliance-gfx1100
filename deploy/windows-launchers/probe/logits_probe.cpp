// logits_probe.cpp -- time the logits_gemm row at the engine's decode geometries, matvec vs WMMA.
//
// Why: the 400K decode window shows logits_gemm at 963 us/call over the 508 MB i8 head
// (528 GB/s) while a pure-read probe of the SAME pitch-2080 row pattern hits 820 GB/s, so the
// loss is inside the kernel, not the layout. Dispatch (r3d_logits_gemm_i8.hip:392) sends
// M < 4 to the matvec logits_kernel and M >= 4 to the WMMA form; the decode step runs the
// target head at M=1 (matvec) and the draft band at M=7 (WMMA). This probe measures per-M
// timings through the row's own launch hook, so the matvec-vs-WMMA step at M=3 -> M=4 is
// directly visible, and it checks numerics against a CPU dot reference.
//
// Build (run from the probe directory; engine must NOT be needed):
//   $tc='E:\software\_brilliance_probe\.toolchain\rocm-venv\Lib\site-packages\_rocm_sdk_devel'
//   clang++ -O2 -std=c++17 -D__HIP_PLATFORM_AMD__ -I"$tc\include" ^
//     -I"E:\software\_brilliance_probe" logits_probe.cpp -o logits_probe.exe ^
//     -L"$tc\lib" -lamdhip64
// Pure ASCII.

#include <hip/hip_runtime.h>
#include "abi/rad_abi.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <chrono>
#include <vector>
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

static uint32_t g_st = 987654321u;
static inline uint32_t rnd() { g_st = g_st * 1664525u + 1013904223u; return g_st; }

static inline float bf2f(uint16_t u) { uint32_t w = (uint32_t)u << 16; return *(float*)&w; }
static inline uint16_t f2bf(float f) { uint32_t w = *(uint32_t*)&f; return (uint16_t)((w + 0x8000u) >> 16); }

int main(int argc, char** argv) {
    const char* lib = argc > 1 ? argv[1] : "E:\\software\\_brilliance_probe\\build-win\\hip\\radiance_home\\libr3d.dll";
    const int doCheck = (argc > 2 && !std::strcmp(argv[2], "check"));

    CHECK(hipInit(0));
    hipDeviceProp_t prop{};
    CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("device: %s, %d CU\n", prop.name, prop.multiProcessorCount);

    HMODULE h = LoadLibraryA(lib);
    if (!h) { std::printf("cannot load %s\n", lib); return 1; }
    auto kcnt = (CountFn)(void*)GetProcAddress(h, "rad_kernel_count");
    auto kat = (AtFn)(void*)GetProcAddress(h, "rad_kernel_at");
    auto kin = (InitFn)(void*)GetProcAddress(h, "rad_init");
    if (!kcnt || !kat) { std::printf("registry symbols missing\n"); return 1; }
    if (kin) (void)kin();

    const RadKernelInfo* rl = nullptr;
    for (int i = 0; i < kcnt(); ++i) {
        const RadKernelInfo* k = kat(i);
        if (k && k->name && !std::strcmp(k->name, "logits_gemm_i8")) rl = k;
    }
    if (!rl || !rl->launch) { std::printf("row logits_gemm_i8 not found\n"); return 1; }
    std::printf("row: %s (op %s)\n", rl->name, rl->op ? rl->op : "?");

    const long long N = 248320, K = 2048;
    const long long sk = K / 128;               // 16 groups
    const long long STR = K + 2 * sk;           // 2080 row pitch, self-packed layout

    // W: [N, STR] i8 storage rows: K codes then sk bf16 scales (engine relayout form).
    std::vector<uint8_t> hw((size_t)(N * STR));
    std::vector<float> ref_scale((size_t)N * 0 + 1); // placeholder
    std::vector<uint16_t> scales((size_t)(N * sk));
    for (long long r = 0; r < N; ++r) {
        uint8_t* row = hw.data() + (size_t)(r * STR);
        for (long long c = 0; c < K; ++c) row[c] = (uint8_t)(rnd() & 0xffu);   // any i8 bits
        for (long long g = 0; g < sk; ++g) {
            float s = 0.001f + 0.004f * (float)(rnd() & 1023u) / 1023.0f;
            uint16_t b = f2bf(s);
            scales[(size_t)(r * sk + g)] = b;
            std::memcpy(row + K + 2 * g, &b, 2);
        }
    }
    // X: up to 8 rows, bf16, pitch = K (contiguous; engine band may differ but 8|2048 holds).
    const int MMAX = 8;
    std::vector<uint16_t> hx((size_t)(MMAX * K));
    for (auto& v : hx) v = f2bf((float)((int)(rnd() & 255u) - 128) * 0.02f);
    std::vector<uint16_t> hxp_full = hx;

    void *dw = nullptr, *dx = nullptr, *dy = nullptr;
    const size_t ybytes = (size_t)(MMAX * N * 4);
    CHECK(hipMalloc(&dw, hw.size()));
    CHECK(hipMalloc(&dx, (size_t)(MMAX * 2112) * 2));
    CHECK(hipMalloc(&dy, ybytes));
    CHECK(hipMemcpy(dw, hw.data(), hw.size(), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));

    std::vector<float> hy((size_t)(MMAX * N));

    hipStream_t st = nullptr;
    CHECK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
    hipEvent_t e0, e1;
    CHECK(hipEventCreate(&e0)); CHECK(hipEventCreate(&e1));

    for (int M : {1, 2, 3, 4, 7, 8}) {
        const long long LDX = (argc > 3 && !std::strcmp(argv[3], "p")) ? 2112 : K;
        // Arm "x": full-process timing (memcpy + launch + sampler-like readback each rep),
        // to check whether row-internal event timing hides launch/sync cost in the engine.
        if (argc > 3 && !std::strcmp(argv[3], "x")) {
            RadTensor X{}; X.data = dx; X.dtype = RAD_BF16; X.rank = 2;
            X.shape[0] = M; X.shape[1] = K; X.stride[0] = K; X.stride[1] = 1;
            RadTensor W{}; W.data = dw; W.dtype = RAD_I8; W.rank = 2;
            W.shape[0] = N; W.shape[1] = STR; W.stride[0] = STR; W.stride[1] = 1;
            RadTensor Y{}; Y.data = dy; Y.dtype = RAD_F32; Y.rank = 2;
            Y.shape[0] = M; Y.shape[1] = N; Y.stride[0] = N; Y.stride[1] = 1;
            const RadTensor ts[3] = { X, W, Y };
            RadParam ps[2] = { RAD_INT("n_vocab", N), RAD_INT("n_embd", K) };
            RadArgs a{}; a.t = ts; a.n_t = 3; a.p = ps; a.n_p = 2; a.wgp_count = prop.multiProcessorCount;
            const int rc0 = rl->launch(&a, st);
            if (rc0 != RAD_OK) { std::printf("M=%d launch rc=%d\n", M, rc0); continue; }
            CHECK(hipStreamSynchronize(st));
            const int reps = 15;
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) {
                CHECK(hipMemcpyAsync(dx, hxp_full.data(), (size_t)(MMAX * K) * 2, hipMemcpyHostToDevice, st));
                (void)rl->launch(&a, st);
                CHECK(hipMemcpyAsync(hy.data(), dy, (size_t)(M * N * 4), hipMemcpyDeviceToHost, st));
                CHECK(hipStreamSynchronize(st));
            }
            auto t1 = std::chrono::steady_clock::now();
            double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / reps;
            std::printf("M=%-2d  %8.1f us/rep  (full process: copy-in + logits + logits-out)\n", M, us);
            continue;
        }
        std::vector<uint16_t> hxp((size_t)(MMAX * LDX), 0);
        for (int m = 0; m < MMAX; ++m)
            for (long long c = 0; c < K; ++c) hxp[(size_t)(m * LDX + c)] = hx[(size_t)(m * K + c)];
        CHECK(hipMemcpy(dx, hxp.data(), hxp.size() * 2, hipMemcpyHostToDevice));
        RadTensor X{}; X.data = dx; X.dtype = RAD_BF16; X.rank = 2;
        X.shape[0] = M; X.shape[1] = K; X.stride[0] = LDX; X.stride[1] = 1;
        RadTensor W{}; W.data = dw; W.dtype = RAD_I8; W.rank = 2;
        W.shape[0] = N; W.shape[1] = STR; W.stride[0] = STR; W.stride[1] = 1;
        RadTensor Y{}; Y.data = dy; Y.dtype = RAD_F32; Y.rank = 2;
        Y.shape[0] = M; Y.shape[1] = N; Y.stride[0] = N; Y.stride[1] = 1;
        const RadTensor ts[3] = { X, W, Y };
        RadParam ps[2] = { RAD_INT("n_vocab", N), RAD_INT("n_embd", K) };
        RadArgs a{}; a.t = ts; a.n_t = 3; a.p = ps; a.n_p = 2; a.wgp_count = prop.multiProcessorCount;

        const int rc = rl->launch(&a, st);
        if (rc != RAD_OK) { std::printf("M=%d launch rc=%d\n", M, rc); continue; }
        CHECK(hipStreamSynchronize(st));

        int reps = 40;
        CHECK(hipEventRecord(e0, st));
        for (int i = 0; i < reps; ++i) (void)rl->launch(&a, st);
        CHECK(hipEventRecord(e1, st));
        CHECK(hipEventSynchronize(e1));
        float ms = 0.f; CHECK(hipEventElapsedTime(&ms, e0, e1));
        const double us = ms * 1000.0 / reps;
        std::printf("M=%-2d  %8.1f us/call   %6.1f GB/s head-read\n",
                    M, us, (double)hw.size() / (us * 1e3));

        if (doCheck) {
            CHECK(hipMemcpy(hy.data(), dy, (size_t)(M * N * 4), hipMemcpyDeviceToHost));
            double worst = 0.0; long long wn = -1;
            for (int n = 7; n < N; n += 12373) {           // sample columns
                for (int m = 0; m < M; ++m) {
                    double acc = 0.0;
                    const uint8_t* row = hw.data() + (size_t)(n * STR);
                    for (long long g = 0; g < sk; ++g) {
                        float s = bf2f(scales[(size_t)(n * sk + g)]);
                        double part = 0.0;
                        for (int j = 0; j < 128; ++j)
                            part += (double)(int8_t)row[g * 128 + j] *
                                    (double)bf2f(hx[(size_t)(m * K + g * 128 + j)]);
                        acc += s * part;
                    }
                    const double got = hy[(size_t)(m * N + n)];
                    const double denom = std::abs(acc) < 1.0 ? 1.0 : std::abs(acc);
                    const double rel = std::abs(got - acc) / denom;
                    if (rel > worst) { worst = rel; wn = n; }
                }
            }
            std::printf("      numerics: worst rel %.3e (col %lld)\n", worst, wn);
        }
    }
    std::printf("note: dispatch boundary is M<4 matvec, M>=4 WMMA (I8 head)\n");
    return 0;
}
