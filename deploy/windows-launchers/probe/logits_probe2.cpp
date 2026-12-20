// logits_probe2.cpp -- why does the engine see ~1000-1700 us/call for logits_gemm_i8
// while logits_probe.cpp back-to-back sees ~640 us? Three candidate mechanisms:
//   A. back-to-back pipelining bonus (launch queue depth hides per-kernel ramp)
//   B. clock/power decay between calls (engine's logits fires once per ~16 ms step)
//   C. L2 pollution from the ops in between (engine floods L2 with moe/KV traffic)
// Modes:
//   (default)  back-to-back reps, event window      -- reproduces probe.cpp baseline
//   solo       sync after EVERY launch, timed alone  -- A removed: per-call cold-queue time
//   sleep:N    launch, wait N us host-side, solo    -- adds B's idle window; sweep N
//   pollute:MB between solo calls, stream a MB-sized scratch read+write, then time    -- adds C
// Pure ASCII. Build:
//   $tc='E:\software\_brilliance_probe\.toolchain\rocm-venv\Lib\site-packages\_rocm_sdk_devel'
//   clang++ -O2 -std=c++17 -D__HIP_PLATFORM_AMD__ -I"$tc\include" -I"E:\software\_brilliance_probe" logits_probe2.cpp -o logits_probe2.exe -L"$tc\lib" -lamdhip64

#include <hip/hip_runtime.h>
#include "abi/rad_abi.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <chrono>
#include <vector>
#include <algorithm>
#ifdef _WIN32
#define NOMINMAX 1
#include <windows.h>
#endif

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) {                        \
    std::printf("HIP error %d at line %d: %s\n", (int)e_, __LINE__, hipGetErrorString(e_)); \
    return 1; } } while (0)

typedef int (*CountFn)(void);
typedef const RadKernelInfo* (*AtFn)(int);

static uint32_t g_st = 987654321u;
static inline uint32_t rnd() { g_st = g_st * 1664525u + 1013904223u; return g_st; }
static inline uint16_t f2bf(float f) { uint32_t w = *(uint32_t*)&f; return (uint16_t)((w + 0x8000u) >> 16); }

static void busy_wait_us(long long us) {
    auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() < (double)us) {}
}

int main(int argc, char** argv) {
    const char* lib = argc > 1 ? argv[1] : "E:\\software\\_brilliance_probe\\build-win\\hip\\radiance_home\\kernels\\libr3d.dll";
    const char* mode = argc > 2 ? argv[2] : "b2b";
    const long long arg = argc > 3 ? std::atoll(argv[3]) : 0;

    CHECK(hipInit(0));
    hipDeviceProp_t prop{};
    CHECK(hipGetDeviceProperties(&prop, 0));

    HMODULE h = LoadLibraryA(lib);
    if (!h) { std::printf("cannot load %s\n", lib); return 1; }
    auto kcnt = (CountFn)(void*)GetProcAddress(h, "rad_kernel_count");
    auto kat = (AtFn)(void*)GetProcAddress(h, "rad_kernel_at");
    if (!kcnt || !kat) { std::printf("registry symbols missing\n"); return 1; }

    const RadKernelInfo* rl = nullptr;
    for (int i = 0; i < kcnt(); ++i) {
        const RadKernelInfo* k = kat(i);
        if (k && k->name && !std::strcmp(k->name, "logits_gemm_i8")) rl = k;
    }
    if (!rl || !rl->launch) { std::printf("row logits_gemm_i8 not found\n"); return 1; }

    const long long N = 248320, K = 2048;
    const long long sk = K / 128;
    const long long STR = K + 2 * sk;

    std::vector<uint8_t> hw((size_t)(N * STR));
    for (long long r = 0; r < N; ++r) {
        uint8_t* row = hw.data() + (size_t)(r * STR);
        for (long long c = 0; c < K; ++c) row[c] = (uint8_t)(rnd() & 0xffu);
        for (long long g = 0; g < sk; ++g) {
            float s = 0.001f + 0.004f * (float)(rnd() & 1023u) / 1023.0f;
            uint16_t b = f2bf(s);
            std::memcpy(row + K + 2 * g, &b, 2);
        }
    }
    const int M = 8;                       // engine verify band: M=7/8, WMMA form
    std::vector<uint16_t> hx((size_t)(M * K));
    for (auto& v : hx) v = f2bf((float)((int)(rnd() & 255u) - 128) * 0.02f);

    void *dw = nullptr, *dx = nullptr, *dy = nullptr, *scratch = nullptr;
    CHECK(hipMalloc(&dw, hw.size()));
    CHECK(hipMalloc(&dx, (size_t)(M * K) * 2));
    CHECK(hipMalloc(&dy, (size_t)(M * N * 4)));
    CHECK(hipMemcpy(dw, hw.data(), hw.size(), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));

    // scratch stream buffer for pollute mode (read + in-place write to evict L2)
    size_t scr_bytes = 0;
    if (!std::strncmp(mode, "pollute", 7)) {
        scr_bytes = (size_t)(arg > 0 ? arg : 200) * 1024ull * 1024ull;
        CHECK(hipMalloc(&scratch, scr_bytes));
        CHECK(hipMemset(scratch, 0x5a, scr_bytes));
    }

    hipStream_t st = nullptr;
    CHECK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
    hipEvent_t e0, e1;
    CHECK(hipEventCreate(&e0)); CHECK(hipEventCreate(&e1));

    RadTensor X{}; X.data = dx; X.dtype = RAD_BF16; X.rank = 2;
    X.shape[0] = M; X.shape[1] = K; X.stride[0] = K; X.stride[1] = 1;
    RadTensor W{}; W.data = dw; W.dtype = RAD_I8; W.rank = 2;
    W.shape[0] = N; W.shape[1] = STR; W.stride[0] = STR; W.stride[1] = 1;
    RadTensor Y{}; Y.data = dy; Y.dtype = RAD_F32; Y.rank = 2;
    Y.shape[0] = M; Y.shape[1] = N; Y.stride[0] = N; Y.stride[1] = 1;
    const RadTensor ts[3] = { X, W, Y };
    RadParam ps[2] = { RAD_INT("n_vocab", N), RAD_INT("n_embd", K) };
    RadArgs a{}; a.t = ts; a.n_t = 3; a.p = ps; a.n_p = 2; a.wgp_count = prop.multiProcessorCount;

    // warm
    if (rl->launch(&a, st) != RAD_OK) { std::printf("warm launch failed\n"); return 1; }
    CHECK(hipStreamSynchronize(st));

    std::vector<double> samples;
    if (!std::strcmp(mode, "b2b")) {
        const int reps = 40;
        CHECK(hipEventRecord(e0, st));
        for (int i = 0; i < reps; ++i) (void)rl->launch(&a, st);
        CHECK(hipEventRecord(e1, st));
        CHECK(hipEventSynchronize(e1));
        float ms = 0.f; CHECK(hipEventElapsedTime(&ms, e0, e1));
        std::printf("b2b     : %8.1f us/call (back-to-back, queue full)\n", ms * 1000.0 / reps);
    } else if (!std::strcmp(mode, "solo")) {
        for (int i = 0; i < 20; ++i) {
            CHECK(hipEventRecord(e0, st));
            (void)rl->launch(&a, st);
            CHECK(hipEventRecord(e1, st));
            CHECK(hipEventSynchronize(e1));
            float ms = 0.f; CHECK(hipEventElapsedTime(&ms, e0, e1));
            samples.push_back(ms * 1000.0);
        }
    } else if (!std::strcmp(mode, "sleep")) {
        const long long idle = arg > 0 ? arg : 16000;   // us
        for (int i = 0; i < 15; ++i) {
            busy_wait_us(idle);
            CHECK(hipEventRecord(e0, st));
            (void)rl->launch(&a, st);
            CHECK(hipEventRecord(e1, st));
            CHECK(hipEventSynchronize(e1));
            float ms = 0.f; CHECK(hipEventElapsedTime(&ms, e0, e1));
            samples.push_back(ms * 1000.0);
        }
    } else if (!std::strncmp(mode, "pollute", 7)) {
        for (int i = 0; i < 15; ++i) {
            // stream the scratch buffer (read+write) to evict W rows from L2
            hipEventRecord(e0, st);
            hipMemcpyAsync(scratch, (char*)scratch + 1024, scr_bytes - 1024, hipMemcpyDeviceToDevice, st);
            hipEventRecord(e1, st);
            hipEventSynchronize(e1);
            CHECK(hipEventRecord(e0, st));
            (void)rl->launch(&a, st);
            CHECK(hipEventRecord(e1, st));
            CHECK(hipEventSynchronize(e1));
            float ms = 0.f; CHECK(hipEventElapsedTime(&ms, e0, e1));
            samples.push_back(ms * 1000.0);
        }
    } else {
        std::printf("unknown mode\n"); return 1;
    }

    if (!samples.empty()) {
        std::sort(samples.begin(), samples.end());
        std::printf("%-8s: min %7.1f  med %7.1f  max %7.1f us/call  (n=%zu)\n",
                    mode, samples.front(), samples[samples.size()/2], samples.back(), samples.size());
    }
    return 0;
}
