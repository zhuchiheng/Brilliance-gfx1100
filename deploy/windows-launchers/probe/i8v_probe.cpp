// i8v_probe.cpp -- the real libr3d int8 narrow GEMM timed per shape, at the engine's geometry.
//
// Why this exists: the engine's per-op profile synchronises around every launch
// (core/runtime/ctx.cpp:905), so its absolute times are inflated (~2.5x) and its per-call
// numbers cannot be turned into a bandwidth. rad-kbench refuses trellis weights and withholds
// device times on this backend. So: load libr3d.dll, resolve the row's own entry point
// (r3dh_rad_gemm_i8a8_m16, the one r3d_i8_gemm_rows.h registers), build the operands
// r3dh_fp8_args.h's fp8_ops() demands, and time it the way the engine issues it -- back to
// back in a batch, device timestamps around the batch, weights rotated so each launch reads
// them from memory rather than from L2.
//
// Operand contract (libr3d/r3dh_fp8_args.h:37-107), operands F_A, F_ASCALE, F_B, F_BSCALE, F_Y:
//   a       [M][K]      int8, row pitch K, numel exactly M*K
//   ascale  [M][K/128]  f32
//   b       [N][K]      int8, row pitch K (this probe uses the plain i8 block form)
//   bscale  [N][K/128]  bf16 (uint16 bits)
//   y       [M][N]      bf16, row pitch exactly N
// plus params M, N, K, group=128, dtype="i8a8h", a_group=128.
//
// Pure ASCII.

#include <hip/hip_runtime.h>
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

// ---- the ABI slices this probe needs (abi/rad_types.h, abi/rad_abi.h) -------------------
enum { RAD_MAX_RANK = 6 };
typedef struct RadTensor {
    void*    data;
    uint32_t dtype;
    uint32_t rank;
    int64_t  shape[RAD_MAX_RANK];
    int64_t  stride[RAD_MAX_RANK];
} RadTensor;

enum { RAD_P_INT = 1, RAD_P_STR = 2, RAD_P_RANGE = 3, RAD_P_F64 = 4 };
typedef struct RadParam {
    const char* key;
    int         kind;
    long long   ival;
    long long   ihi;
    const char* sval;
    double      dval;
} RadParam;

typedef struct RadArgs {
    const RadTensor* t;
    int              n_t;
    const RadParam*  p;
    int              n_p;
    void*            scratch;
    int64_t          scratch_bytes;
    void*            instance;
    int              rank;
    int              world_size;
    int32_t          kv_used_max_h;
    int32_t          wgp_count;
} RadArgs;

typedef int (*LaunchFn)(const RadArgs*, void* stream);

static void* load_lib(const char* path) {
#ifdef _WIN32
    return (void*)LoadLibraryA(path);
#else
    return dlopen(path, RTLD_NOW);
#endif
}
static void* load_sym(void* h, const char* name) {
#ifdef _WIN32
    return (void*)GetProcAddress((HMODULE)h, name);
#else
    return dlsym(h, name);
#endif
}

// RAD_DTYPE codes (abi/rad_types.h): I8 and BF16 are what this family stores.
enum { DT_I8 = 8, DT_F32 = 1, DT_BF16 = 3 };   /* abi/rad_types.h:96-103 */

static RadTensor mk(void* data, int rows, int cols, uint32_t dtype) {
    RadTensor t{};
    t.data = data;
    t.dtype = dtype;
    t.rank = 2;
    t.shape[0] = rows;
    t.shape[1] = cols;
    t.stride[0] = cols;
    t.stride[1] = 1;
    return t;
}

struct Shape { const char* name; int N, K; double cps; };

int main(int argc, char** argv) {
    const char* lib = argc > 1 ? argv[1] : "libr3d.dll";
    const int M = argc > 2 ? std::atoi(argv[2]) : 8;

    CHECK(hipInit(0));
    hipDeviceProp_t prop{};
    CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("device: %s (%s), %d CU, M=%d\n", prop.name, prop.gcnArchName,
                prop.multiProcessorCount, M);

    void* h = load_lib(lib);
    if (!h) { std::printf("cannot load %s\n", lib); return 1; }
    LaunchFn run = (LaunchFn)load_sym(h, "r3dh_rad_gemm_i8a8_m16");
    // The engine hands the row a real stream; the null stream has implicit-sync semantics.
    hipStream_t st = nullptr;
    if (!std::getenv("I8V_NULL_STREAM")) CHECK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
    if (!run) { std::printf("%s does not export r3dh_rad_gemm_i8a8_m16\n", lib); return 1; }

    // calls per decode step, measured from the engine's own 20-step profile window
    const Shape shapes[] = {
        {"ffn_down_shexp", 2048, 512, 38.0},
        {"attn_v (blk)", 512, 2048, 19.0},
        {"attn_k (dflash)", 256, 2048, 20.0},
        {"attn_q (dflash)", 2048, 2048, 10.95},
        {"ssm_out", 2048, 4096, 38.0},
        {"ffn_down (dflash)", 2048, 6144, 5.0},
        {"ffn_gate_up (dflash)", 12288, 2048, 33.5},
        {"attn_output (blk)", 2048, 4096, 19.0},
        {"attn_k (blk)", 512, 2048, 19.0},
        {"gate_up_shexp", 1024, 2048, 38.0},
        {"attn_qg", 8192, 2048, 10.45},
        {"ple_key", 8192, 2048, 19.0},
        // same 1 MiB and 2 MiB of weight at two shapes: how much is the grid, not the bytes
        {"1MiB wide-short", 2048, 512, 1.0},
        {"1MiB narrow-tall", 512, 2048, 1.0},
        {"2MiB tall", 2048, 1024, 1.0},
        {"2MiB wide", 1024, 2048, 1.0},
        {"4MiB tall", 2048, 2048, 1.0},
        {"4MiB wide", 4096, 1024, 1.0},
        // the floor: almost no weight at all
        {"tiny 16x128", 16, 128, 1.0},
        {"tiny 64x128", 64, 128, 1.0},
        {"tiny 128x128", 128, 128, 1.0},
        {"tiny 256x128", 256, 128, 1.0},
        {"tiny 512x128", 512, 128, 1.0},
        // C4-(b): the qkv fusion at a fixed K=2048, sweeping N from the narrow
        // attn_k/attn_v (512) up to the fused qg+k+v width (9216). The grid is
        // ceil(N / (kWmmaWaves*16)) = ceil(N/128) blocks, so N=512 is 4 blocks on
        // 48 CUs (8% occupancy) and N=9216 is 72 blocks. This is the occupancy
        // curve C4-(b)'s second claimed benefit rests on -- measured on the same
        // kernel and the same K rather than extrapolated from another family.
        {"qkv-occ N=512", 512, 2048, 10.0},
        {"qkv-occ N=1024", 1024, 2048, 10.0},
        {"qkv-occ N=2048", 2048, 2048, 10.0},
        {"qkv-occ N=4096", 4096, 2048, 10.0},
        {"qkv-occ N=8192", 8192, 2048, 10.0},
        {"qkv-occ N=9216", 9216, 2048, 10.0},
    };
    const int COPIES = 4;

    std::printf("\n%-22s %6s %6s %9s %9s %8s %10s %8s %9s\n",
                "shape", "N", "K", "MiB/call", "us/call", "host us", "GB/s", "calls/stp", "ms/step", "%of553");
    std::printf("%-22s %6s %6s %9s %9s %8s %10s %8s %9s\n",
                "----------------------", "-----", "-----", "---------", "---------",
                "--------", "--------", "----------", "--------", "--------");

    double totMs = 0.0;
    for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); ++s) {
        const int N = shapes[s].N, K = shapes[s].K;
        const size_t wbytes = (size_t)N * K;
        const size_t abytes = (size_t)M * K;
        const size_t sbytes = (size_t)M * (K / 128) * 4;
        const size_t wsbytes = (size_t)N * (K / 128) * 2;

        uint8_t* w = nullptr;
        uint8_t* a = nullptr;
        float* as = nullptr;
        uint16_t* ws = nullptr;
        void* c = nullptr;
        const size_t wtotal = wbytes * COPIES;
        bool ok = hipMalloc(&w, wtotal) == hipSuccess &&
                  hipMalloc(&a, abytes) == hipSuccess &&
                  hipMalloc(&as, sbytes) == hipSuccess &&
                  hipMalloc(&ws, wsbytes) == hipSuccess &&
                  hipMalloc(&c, (size_t)M * N * 2) == hipSuccess;
        if (!ok) { std::printf("%-22s alloc failed\n", shapes[s].name); continue; }
        CHECK(hipMemset(w, 1, wtotal));
        CHECK(hipMemset(a, 1, abytes));
        CHECK(hipMemset(as, 0, sbytes));
        CHECK(hipMemset(ws, 0x3c, wsbytes));   // a small positive bf16 bit pattern
        CHECK(hipMemset(c, 0, (size_t)M * N * 2));
        CHECK(hipDeviceSynchronize());

        RadTensor ta = mk(a, M, K, DT_I8);
        RadTensor tas = mk(as, M, K / 128, DT_F32);
        RadTensor tb = mk(w, N, K, DT_I8);
        RadTensor tbs = mk(ws, N, K / 128, DT_BF16);
        RadTensor ty = mk(c, M, N, DT_BF16);
        RadTensor ops[5] = { ta, tas, tb, tbs, ty };
        RadParam ps[5] = {
            { "M", RAD_P_INT, M, 0, nullptr, 0.0 },
            { "N", RAD_P_INT, N, 0, nullptr, 0.0 },
            { "K", RAD_P_INT, K, 0, nullptr, 0.0 },
            { "group", RAD_P_INT, 128, 0, nullptr, 0.0 },
            { "dtype", RAD_P_STR, 0, 0, "i8a8h", 0.0 },
        };
        RadParam pa6[2] = { { "a_group", RAD_P_INT, 128, 0, nullptr, 0.0 },
                            { "split_n", RAD_P_INT, 0, 0, nullptr, 0.0 } };
        RadParam all[7];
        for (int i = 0; i < 5; ++i) all[i] = ps[i];
        all[5] = pa6[0];
        all[6] = pa6[1];

        RadArgs args{};
        args.t = ops;
        args.n_t = 5;
        args.p = all;
        args.n_p = 7;
        args.scratch = nullptr;
        args.scratch_bytes = 0;
        args.rank = 0;
        args.world_size = 1;
        args.kv_used_max_h = -1;
        args.wgp_count = prop.multiProcessorCount;

        auto call = [&](int copy) {
            RadArgs a2 = args;
            RadTensor o2[5];
            for (int i = 0; i < 5; ++i) o2[i] = ops[i];
            o2[2].data = w + (size_t)copy * wbytes;
            a2.t = o2;
            return run(&a2, (void*)st);
        };

        const double mibS = (double)wbytes / (1024.0 * 1024.0);
        // -- sweep the split when the shape is one of the K-poor ones
        if (const char* sw = std::getenv("I8V_SWEEP_SK")) {
            if (sw[0] == '1') {
                std::printf("--- split sweep for N=%d K=%d ---\n", N, K);
                for (int sk = 1; sk <= 16; ++sk) {
                    if ((K / 128) % sk) continue;
                    RadArgs a3 = args;
                    RadParam p3[7];
                    for (int i = 0; i < 7; ++i) p3[i] = all[i];
                    p3[6].ival = sk;
                    a3.p = p3;
                    const int r3 = run(&a3, (void*)st);
                    CHECK(hipDeviceSynchronize());
                    if (r3 != 0) { std::printf("  SK=%2d refused rc=%d\n", sk, r3); continue; }
                    for (int i = 0; i < 8; ++i) (void)run(&a3, (void*)st);
                    CHECK(hipDeviceSynchronize());
                    std::vector<double> g2;
                    for (int rep = 0; rep < 5; ++rep) {
                        int n = 32;
                        hipEvent_t f0, f1;
                        CHECK(hipEventCreate(&f0));
                        CHECK(hipEventCreate(&f1));
                        CHECK(hipEventRecord(f0, st));
                        for (int i = 0; i < n; ++i) (void)run(&a3, (void*)st);
                        CHECK(hipEventRecord(f1, st));
                        CHECK(hipEventSynchronize(f1));
                        float m2 = 0.f;
                        CHECK(hipEventElapsedTime(&m2, f0, f1));
                        (void)hipEventDestroy(f0); (void)hipEventDestroy(f1);
                        if (m2 > 0.f) { g2.push_back(m2 * 1000.0 / n);
                            int nn = (int)(n * (1.0f / (m2 > 0.1f ? m2 : 0.1f)));
                            n = nn > 32 ? nn : 32; if (n > 20000) n = 20000; }
                    }
                    std::sort(g2.begin(), g2.end());
                    const double u2 = g2.empty() ? 0.0 : g2[g2.size() / 2];
                    std::printf("  SK=%2d  %7.1f us  %6.0f GB/s  groups/wave=%d\n",
                                sk, u2, u2 > 0 ? mibS / (u2 * 1e-6) / 1024.0 : 0.0,
                                (K / sk) / 128);
                }
                (void)hipFree(w); (void)hipFree(a); (void)hipFree(as); (void)hipFree(ws); (void)hipFree(c);
                continue;
            }
        }

        // warm vs cold: the same 1 MiB weight every launch stays in L2; rotating 4 copies is cold.
        {
            std::vector<double> warm, cold;
            for (int mode = 0; mode < 2; ++mode) {
                for (int rep = 0; rep < 5; ++rep) {
                    int n = 64;
                    hipEvent_t g0, g1;
                    CHECK(hipEventCreate(&g0));
                    CHECK(hipEventCreate(&g1));
                    CHECK(hipEventRecord(g0, st));
                    for (int i = 0; i < n; ++i) (void)call(mode == 0 ? 0 : (i % COPIES));
                    CHECK(hipEventRecord(g1, st));
                    CHECK(hipEventSynchronize(g1));
                    float m3 = 0.f;
                    CHECK(hipEventElapsedTime(&m3, g0, g1));
                    (void)hipEventDestroy(g0); (void)hipEventDestroy(g1);
                    if (m3 > 0.f) {
                        (mode == 0 ? warm : cold).push_back(m3 * 1000.0 / n);
                        int nn = (int)(n * (1.0f / (m3 > 0.1f ? m3 : 0.1f)));
                        n = nn > 64 ? nn : 64;
                        if (n > 20000) n = 20000;
                    }
                }
            }
            std::sort(warm.begin(), warm.end());
            std::sort(cold.begin(), cold.end());
            const double w = warm.empty() ? 0 : warm[warm.size() / 2];
            const double c2 = cold.empty() ? 0 : cold[cold.size() / 2];
            std::printf("  warm(L2) %6.1f us  cold(rotated) %6.1f us  ratio %.2fx\n", w, c2,
                        c2 > 0 ? w / c2 : 0.0);
        }

        const int rc0 = call(0);
        CHECK(hipDeviceSynchronize());
        if (rc0 != 0) {
            std::printf("%-22s entry refused (rc=%d) M=%d N=%d K=%d\n",
                        shapes[s].name, rc0, M, N, K);
            (void)hipFree(w); (void)hipFree(a); (void)hipFree(as); (void)hipFree(ws); (void)hipFree(c);
            continue;
        }
        for (int i = 0; i < 8; ++i) (void)call(i % COPIES);
        CHECK(hipDeviceSynchronize());

        std::vector<double> got;
        for (int rep = 0; rep < 7; ++rep) {
            int n = 32;
            hipEvent_t e0, e1;
            CHECK(hipEventCreate(&e0));
            CHECK(hipEventCreate(&e1));
            CHECK(hipEventRecord(e0, st));
            for (int i = 0; i < n; ++i) (void)call(i % COPIES);
            CHECK(hipEventRecord(e1, st));
            CHECK(hipEventSynchronize(e1));
            float ms = 0.f;
            CHECK(hipEventElapsedTime(&ms, e0, e1));
            (void)hipEventDestroy(e0);
            (void)hipEventDestroy(e1);
            if (ms > 0.f) {
                got.push_back(ms * 1000.0 / n);
                int nn = (int)(n * (1.0f / (ms > 0.1f ? ms : 0.1f)));
                n = nn > 32 ? nn : 32;
                if (n > 20000) n = 20000;
            }
        }
        // Host-side cost of the same batch: if this is close to the device interval, the
        // launches are submission-bound (the GPU idles waiting for the host between them),
        // not kernel-bound.
        double hostUs = 0.0;
        {
            const int n = 64;
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < n; ++i) (void)call(i % COPIES);
            auto t1 = std::chrono::steady_clock::now();
            CHECK(hipDeviceSynchronize());
            hostUs = std::chrono::duration<double, std::micro>(t1 - t0).count() / n;
        }
        std::sort(got.begin(), got.end());
        const double us = got.empty() ? 0.0 : got[got.size() / 2];
        const double mib = (double)wbytes / (1024.0 * 1024.0);
        const double gbs = us > 0 ? mib / (us * 1e-6) / 1024.0 : 0.0;
        const double msStep = us * shapes[s].cps / 1000.0;
        totMs += msStep;
        std::printf("%-22s %6d %6d %9.2f %9.1f %8.1f %8.0f %10.1f %8.3f %8.0f%%\n",
                    shapes[s].name, N, K, mib, us, hostUs, gbs, shapes[s].cps, msStep,
                    100.0 * gbs / 553.0);
        (void)hipFree(w); (void)hipFree(a); (void)hipFree(as); (void)hipFree(ws); (void)hipFree(c);
    }
    std::printf("\nsum of the listed shapes: %.3f ms/step\n", totMs);
    return 0;
}
