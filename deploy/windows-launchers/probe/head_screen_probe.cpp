// head_screen_probe.cpp -- recall + speed of the head screen (docs/nibbler-draft-survey.md candidate 1).
//
// Question: the production head is int8 (logits_gemm_i8): 248320 x (K int8 codes + K/128 bf16
// scales + 16 B tail) = 516.5 MB read in full every decode call (~963 us) + row_topk (~415 us).
// The screen replaces that with a ~270 MB 4-bit small copy: pass 1 reads it -> approximate logits
// a_v + a hard bound eps (Cauchy-Schwarz on the low plane), tau/collect/rank keep the candidates
// whose bound clears tau, rescore (logit_rerank_i8) those exactly. Does the screen reach the
// full head's exact top-32, and what does screen+collect cost vs the full read?
//
// Method: synthetic head in the logits_probe layout (N=248320, K=2048, pitch 2080, i8 codes are
// arbitrary bits, group scales bf16 0.001..0.005, X = ((rnd&255)-128)*0.02). The screen image is
// DERIVED from it at load time the way the engine would: nearest of the 16-level uniform table
// t[j] = -128 + 17j per code (LSB-first 4-bit packing), bf16 group scales kept, and
// EG[n,g] = s_g * ||t - c8||_2 (the group scale folded in -- the kernel's eps = sum_g EG*||x_g||
// is then the hard per-group Cauchy-Schwarz bound summed over groups). Ground truth = the full
// int8 head via r3d_rad_logits_gemm_i8; screen path = r3d_rad_head_screen + r3d_rad_head_screen_collect
// (ktop = c = 32, the DFlash2 rescore width). Recall over MREC rows; speed at M=1 (target head,
// matvec) and M=7 (DFlash2 draft band, WMMA); raw-read ceilings measured in the same run.
//
// Build (from the probe directory; engine not needed -- the DLL is dlopened):
//   $tc='E:\software\_brilliance_probe\.toolchain\rocm-venv\Lib\site-packages\_rocm_sdk_devel'
//   & "$tc\bin\hipcc.exe" --offload-arch=gfx1100 -O2 -std=c++17 -I"$tc\include" ^
//     -I"E:\software\_brilliance_probe" -I. head_screen_probe.cpp -o head_screen_probe.exe
// Pure ASCII.
#include <hip/hip_runtime.h>
#include "abi/rad_abi.h"
#include "probe_common.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <vector>
#ifdef _WIN32
#define NOMINMAX 1
#include <windows.h>
#endif

typedef int (*ShimFn)(const RadArgs*, RadStream);

static uint32_t g_st = 987654321u;
static inline uint32_t rnd() { g_st = g_st * 1664525u + 1013904223u; return g_st; }

static inline float bf2f(uint16_t u) { uint32_t w = (uint32_t)u << 16; return *(float*)&w; }
static inline uint16_t f2bf(float f) { uint32_t w = *(uint32_t*)&f; return (uint16_t)((w + 0x8000u) >> 16); }

// Host exact top-k by (val desc, id asc) -- the row_topk contract, scanned v ascending so ties
// take the smaller id first.
static void topk_host(const float* z, int n, int k, int32_t* id_out, float* v_out) {
    float ka[32];
    int32_t ki[32];
    int kc = 0;
    for (int v = 0; v < n; ++v) {
        const float val = z[v];
        if (kc < k) {
            int pos = kc;
            for (int j = 0; j < kc; ++j)
                if (val > ka[j] || (val == ka[j] && v < ki[j])) { pos = j; break; }
            for (int j = kc; j > pos; --j) { ka[j] = ka[j - 1]; ki[j] = ki[j - 1]; }
            ka[pos] = val; ki[pos] = v; ++kc;
        } else if (val > ka[k - 1] || (val == ka[k - 1] && v < ki[k - 1])) {
            int pos = k - 1;
            for (int j = 0; j < k - 1; ++j)
                if (val > ka[j] || (val == ka[j] && v < ki[j])) { pos = j; break; }
            for (int j = k - 1; j > pos; --j) { ka[j] = ka[j - 1]; ki[j] = ki[j - 1]; }
            ka[pos] = val; ki[pos] = v;
        }
    }
    for (int j = 0; j < kc && j < k; ++j) { id_out[j] = ki[j]; v_out[j] = ka[j]; }
}

int main(int argc, char** argv) {
    const char* lib = argc > 1
        ? argv[1]
        : "E:\\software\\_brilliance_probe\\build-win\\hip\\radiance_home\\kernels\\libr3d.dll";
    const int mrec_arg = argc > 2 ? std::atoi(argv[2]) : 0;
    const bool min_alloc = argc > 3 && !std::strcmp(argv[3], "min");   // bisect: skip the screen-side buffers

    const long long N = 248320, K = 2048;
    const int SK = 16;                       // K/128 groups
    const long long STR = K + 2 * SK;        // 2080: i8 head row (codes + bf16 scales)
    const long long STRIPE = (K / 2 + K / 64 + 15) & ~15LL;   // 1056 = hs_row_bytes(K)
    int MREC = 3072;                         // recall rows ("a few thousand", Nibbler-style)
    if (mrec_arg > 0) MREC = mrec_arg;       // debug override
    const int KTOP = 32, CC = 32;            // tau rank / emit width (DFlash2 kRerankR = 32)

    CK(hipInit(0));
    probe::device_line();
    hipDeviceProp_t prop{};
    CK(hipGetDeviceProperties(&prop, 0));

    HMODULE h = LoadLibraryA(lib);
    if (!h) { std::printf("cannot load %s\n", lib); return 1; }
    auto fn_logits = (ShimFn)(void*)GetProcAddress(h, "r3d_rad_logits_gemm_i8");
    auto fn_screen = (ShimFn)(void*)GetProcAddress(h, "r3d_rad_head_screen");
    auto fn_collect = (ShimFn)(void*)GetProcAddress(h, "r3d_rad_head_screen_collect");
    if (!fn_logits || !fn_screen || !fn_collect) {
        std::printf("shim missing: logits=%p screen=%p collect=%p\n",
                    (void*)fn_logits, (void*)fn_screen, (void*)fn_collect);
        return 1;
    }
    // rad_init initialises the DLL's device state; logits_probe's registry path calls it
    // before the first launch (skip it and the first launch fails invalid-argument).
    typedef int (*InitFn)(void);
    auto kin = (InitFn)(void*)GetProcAddress(h, "rad_init");
    if (kin) (void)kin();

    /* ---- 1. host images: the i8 head, then the screen derived from it ---- */
    int8_t tab[16];
    for (int j = 0; j < 16; ++j) tab[j] = (int8_t)(-128 + 17 * j);   // -128..127 uniform, step 17
    int lut[256];
    for (int c8 = -128; c8 < 128; ++c8) {
        int best = 0;
        double bd = 1e30;
        for (int j = 0; j < 16; ++j) {
            const double d = std::fabs((double)c8 - tab[j]);
            if (d < bd) { bd = d; best = j; }
        }
        lut[c8 + 128] = best;
    }

    std::vector<uint8_t> hw((size_t)(N * STR));        // i8 head image
    std::vector<uint16_t> hscale((size_t)(N * SK));    // its bf16 group scales (host copy)
    std::vector<uint8_t> hscr((size_t)(N * STRIPE));   // screen image (4-bit codes + scales)
    std::vector<float> heg((size_t)(N * SK));         // EG[n,g] = s_g * ||t - c8||_2
    for (long long n = 0; n < N; ++n) {
        uint8_t* row = hw.data() + (size_t)(n * STR);
        uint8_t* srow = hscr.data() + (size_t)(n * STRIPE);
        float* eg = heg.data() + (size_t)(n * SK);
        for (int g = 0; g < SK; ++g) {
            const float s = 0.001f + 0.004f * (float)(rnd() & 1023u) / 1023.0f;
            const uint16_t b = f2bf(s);
            std::memcpy(row + K + 2 * g, &b, 2);
            hscale[(size_t)(n * SK + g)] = b;
            double acc = 0.0;
            for (int j = 0; j < 128; ++j) {
                row[g * 128 + j] = (uint8_t)(int8_t)((rnd() & 255u) - 128);   // the i8 codes (uniform int8)
                const int c8 = (int)(int8_t)row[g * 128 + j];
                const int c4 = lut[c8 + 128];
                srow[(size_t)(g * 128 + j) >> 1] |= (uint8_t)(c4 << (((g * 128 + j) & 1) * 4));
                const double d = (double)tab[c4] - (double)c8;
                acc += d * d;
            }
            srow[K / 2 + 2 * g] = (uint8_t)(b & 0xff);          // bf16 scale (LE: low byte first)
            srow[K / 2 + 2 * g + 1] = (uint8_t)(b >> 8);
            eg[g] = (float)(s * std::sqrt(acc));
        }
    }
    // The screen buffer: N*STRIPE rows, then the shared 16-byte table at align256(N*STRIPE).
    const long long tbase = (N * STRIPE + 255) & ~255LL;
    std::vector<uint8_t> himg((size_t)(tbase + 16));
    std::memcpy(himg.data(), hscr.data(), hscr.size());
    for (int j = 0; j < 16; ++j) himg[(size_t)tbase + j] = (uint8_t)tab[j];

    // X: bf16 activations, same distribution as logits_probe.
    std::vector<uint16_t> hx((size_t)(MREC * K));
    for (auto& v : hx) v = f2bf((float)((int)(rnd() & 255u) - 128) * 0.02f);

    /* ---- 2. device buffers ---- */
    void *dw = nullptr, *dscr = nullptr, *deg = nullptr, *dx = nullptr;
    void *dAO = nullptr, *dEO = nullptr, *dXN = nullptr, *dY = nullptr;
    void *dIDX = nullptr, *dVAL = nullptr, *dKEPT = nullptr, *dOVER = nullptr, *dceil = nullptr;
    const size_t i8b = (size_t)(N * STR), scrb = (size_t)(tbase + 16), egb = (size_t)(N * SK) * 4;
    const size_t xb = (size_t)(MREC * K) * 2, plb = (size_t)MREC * N * 4;
    CK(hipMalloc(&dw, i8b));
    CK(hipMalloc(&dx, xb));
    CK(hipMalloc(&dY, plb));
    if (!min_alloc) {
        CK(hipMalloc(&dscr, scrb)); CK(hipMalloc(&deg, egb));
        CK(hipMalloc(&dAO, plb)); CK(hipMalloc(&dEO, plb)); CK(hipMalloc(&dXN, (size_t)MREC * SK * 4));
        CK(hipMalloc(&dIDX, (size_t)MREC * CC * 4)); CK(hipMalloc(&dVAL, (size_t)MREC * CC * 4));
        CK(hipMalloc(&dKEPT, (size_t)MREC * 4)); CK(hipMalloc(&dOVER, (size_t)MREC * 4));
        CK(hipMalloc(&dceil, 4));
    }
    CK(hipMemcpy(dw, hw.data(), i8b, hipMemcpyHostToDevice));
    CK(hipMemcpy(dx, hx.data(), xb, hipMemcpyHostToDevice));
    if (!min_alloc) {
        CK(hipMemcpy(dscr, himg.data(), scrb, hipMemcpyHostToDevice));
        CK(hipMemcpy(deg, heg.data(), egb, hipMemcpyHostToDevice));
    }

    hipStream_t st = nullptr;
    CK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));

    /* ---- 3. ground truth: the full int8 head over all MREC rows ---- */
    std::vector<float> hY((size_t)(MREC * N));
    {
        RadTensor X{}; X.data = dx; X.dtype = RAD_BF16; X.rank = 2;
        X.shape[0] = MREC; X.shape[1] = K; X.stride[0] = K; X.stride[1] = 1;
        RadTensor W{}; W.data = dw; W.dtype = RAD_I8; W.rank = 2;
        W.shape[0] = N; W.shape[1] = STR; W.stride[0] = STR; W.stride[1] = 1;
        RadTensor Y{}; Y.data = dY; Y.dtype = RAD_F32; Y.rank = 2;
        Y.shape[0] = MREC; Y.shape[1] = N; Y.stride[0] = N; Y.stride[1] = 1;
        const RadTensor ts[3] = { X, W, Y };
        RadParam ps[2] = { RAD_INT("n_vocab", N), RAD_INT("n_embd", K) };
        RadArgs a{}; a.t = ts; a.n_t = 3; a.p = ps; a.n_p = 2; a.wgp_count = prop.multiProcessorCount;
        {   // DIAG: is the launch error stale or live?  (memgetinfo moved AFTER the first launch --
            // as the first HIP call after stream creation it broke the lazy module load.)
            const hipError_t pre = hipGetLastError();
            std::printf("      pre-launch last: %s\n", hipGetErrorString(pre));
            // DIAG: registry path (logits_probe's) vs direct export call.
            typedef int (*CountFn)(void);
            typedef const RadKernelInfo* (*AtFn)(int);
            typedef int (*LaunchFn)(const RadArgs*, RadStream);
            auto kcnt = (CountFn)(void*)GetProcAddress(h, "rad_kernel_count");
            auto kat = (AtFn)(void*)GetProcAddress(h, "rad_kernel_at");
            const RadKernelInfo* rl = nullptr;
            if (kcnt && kat)
                for (int i = 0; i < kcnt(); ++i) {
                    const RadKernelInfo* k = kat(i);
                    if (k && k->name && !std::strcmp(k->name, "logits_gemm_i8")) rl = k;
                }
            std::printf("      direct=%p registry=%p same=%d\n", (void*)fn_logits,
                        rl ? (void*)rl->launch : nullptr,
                        rl && rl->launch == (LaunchFn)(void*)fn_logits);
            const int rc0 = fn_logits(&a, st);
            std::printf("      attempt1 rc=%d\n", rc0);
            const int rc1 = rl ? rl->launch(&a, st) : -99;
            std::printf("      attempt2 (registry) rc=%d\n", rc1);
            const int rc2 = fn_logits(&a, st);
            std::printf("      attempt3 rc=%d\n", rc2);
            size_t fr = 0, tot = 0;
            hipMemGetInfo(&fr, &tot);
            std::printf("      vram free %.1f MiB / %.1f MiB\n", fr / 1048576.0, tot / 1048576.0);
        }
        const int rc = fn_logits(&a, st);
        if (rc != RAD_OK) {
            std::printf("logits_gemm_i8 rc=%d\n", rc);
            const hipError_t se = hipDeviceSynchronize();
            std::printf("      sync: %s | last: %s\n", hipGetErrorString(se),
                        hipGetErrorString(hipGetLastError()));
            return 1;
        }
        CK(hipStreamSynchronize(st));
        CK(hipMemcpy(hY.data(), dY, plb, hipMemcpyDeviceToHost));
    }
    if (min_alloc) {
        std::printf("MIN mode: logits OK, stopping before screen sections\n");
        {   // COLLECT DIAG: is the 764 us phase-1 scan or phase-2's 32 argmax rounds?
            // Self-contained: 8 rows of AO/EO (the full buffers are min_alloc-skipped).
            const int DROWS = 8;
            float *da8 = nullptr, *de8 = nullptr;
            int32_t *dix8 = nullptr; float *dvl8 = nullptr, *dkp8 = nullptr, *dov8 = nullptr;
            CK(hipMalloc((void**)&da8, (size_t)DROWS * N * 4));
            CK(hipMalloc((void**)&de8, (size_t)DROWS * N * 4));
            CK(hipMalloc((void**)&dix8, (size_t)DROWS * CC * 4));
            CK(hipMalloc((void**)&dvl8, (size_t)DROWS * CC * 4));
            CK(hipMalloc((void**)&dkp8, (size_t)DROWS * 4));
            CK(hipMalloc((void**)&dov8, (size_t)DROWS * 4));
            std::vector<float> pa8((size_t)DROWS * N), pe8((size_t)DROWS * N);
            for (int m = 0; m < DROWS; ++m)
                for (int v = 0; v < N; ++v) {
                    pa8[(size_t)m * N + v] = (float)(((v * 2654435761u + m * 40503u) >> 8) & 0xffff) * 1e-3f;
                    pe8[(size_t)m * N + v] = 0.05f;
                }
            CK(hipMemcpy(da8, pa8.data(), pa8.size() * 4, hipMemcpyHostToDevice));
            CK(hipMemcpy(de8, pe8.data(), pe8.size() * 4, hipMemcpyHostToDevice));
            auto collect_run = [&](int mrows, int ktp) {
                RadTensor AO2{}; AO2.data = da8; AO2.dtype = RAD_F32; AO2.rank = 2;
                AO2.shape[0] = mrows; AO2.shape[1] = N; AO2.stride[0] = N; AO2.stride[1] = 1;
                RadTensor EO2{}; EO2.data = de8; EO2.dtype = RAD_F32; EO2.rank = 2;
                EO2.shape[0] = mrows; EO2.shape[1] = N; EO2.stride[0] = N; EO2.stride[1] = 1;
                RadTensor IDX{}; IDX.data = dix8; IDX.dtype = RAD_I32; IDX.rank = 2;
                IDX.shape[0] = mrows; IDX.shape[1] = ktp; IDX.stride[0] = CC; IDX.stride[1] = 1;
                RadTensor VAL{}; VAL.data = dvl8; VAL.dtype = RAD_F32; VAL.rank = 2;
                VAL.shape[0] = mrows; VAL.shape[1] = ktp; VAL.stride[0] = CC; VAL.stride[1] = 1;
                RadTensor KP{}; KP.data = dkp8; KP.dtype = RAD_I32; KP.rank = 1;
                KP.shape[0] = mrows; KP.stride[0] = 1;
                RadTensor OV{}; OV.data = dov8; OV.dtype = RAD_I32; OV.rank = 1;
                OV.shape[0] = mrows; OV.stride[0] = 1;
                const RadTensor cs[6] = { AO2, EO2, IDX, VAL, KP, OV };
                RadParam cps[1] = { RAD_INT("ktop", ktp) };
                RadArgs ca{}; ca.t = cs; ca.n_t = 6; ca.p = cps; ca.n_p = 1;
                ca.wgp_count = prop.multiProcessorCount;
                return fn_collect(&ca, st);
            };
            CK(hipStreamSynchronize(st));
            for (int ktp : { 1, 4, 32 }) {
                const int r = collect_run(1, ktp);
                std::printf("      collect M=1 ktop=%d rc=%d ", ktp, r);
                if (r == RAD_OK) {
                    const probe::Timing t = probe::time_gpu([&] { (void)collect_run(1, ktp); }, 10, st);
                    std::printf("best %.3f ms median %.3f ms\n", t.best_ms, t.median_ms);
                } else std::printf("\n");
            }
            for (int mr : { 7, 8 }) {
                const int r = collect_run(mr, CC);
                std::printf("      collect M=%d ktop=%d rc=%d ", mr, CC, r);
                if (r == RAD_OK) {
                    const probe::Timing t = probe::time_gpu([&] { (void)collect_run(mr, CC); }, 10, st);
                    std::printf("best %.3f ms median %.3f ms\n", t.best_ms, t.median_ms);
                } else std::printf("\n");
            }
        }
        return 0;
    }
    std::vector<int32_t> ex_id((size_t)MREC * CC);
    std::vector<float> ex_v((size_t)MREC * CC);
    for (int m = 0; m < MREC; ++m)
        topk_host(hY.data() + (size_t)m * N, (int)N, CC, ex_id.data() + (size_t)m * CC,
                  ex_v.data() + (size_t)m * CC);

    /* ---- 4. screen + collect over the same rows: recall ---- */
    std::vector<int32_t> em_id((size_t)MREC * CC);
    std::vector<float> em_v((size_t)MREC * CC);
    std::vector<int32_t> hKEPT(MREC), hOVER(MREC);
    {
        RadTensor X{}; X.data = dx; X.dtype = RAD_BF16; X.rank = 2;
        X.shape[0] = MREC; X.shape[1] = K; X.stride[0] = K; X.stride[1] = 1;
        RadTensor W{}; W.data = dscr; W.dtype = RAD_I8; W.rank = 2;
        W.shape[0] = N; W.shape[1] = STRIPE; W.stride[0] = STRIPE; W.stride[1] = 1;
        RadTensor EG{}; EG.data = deg; EG.dtype = RAD_F32; EG.rank = 2;
        EG.shape[0] = N; EG.shape[1] = SK; EG.stride[0] = SK; EG.stride[1] = 1;
        RadTensor AO{}; AO.data = dAO; AO.dtype = RAD_F32; AO.rank = 2;
        AO.shape[0] = MREC; AO.shape[1] = N; AO.stride[0] = N; AO.stride[1] = 1;
        RadTensor EO{}; EO.data = dEO; EO.dtype = RAD_F32; EO.rank = 2;
        EO.shape[0] = MREC; EO.shape[1] = N; EO.stride[0] = N; EO.stride[1] = 1;
        RadTensor XN{}; XN.data = dXN; XN.dtype = RAD_F32; XN.rank = 2;
        XN.shape[0] = MREC; XN.shape[1] = SK; XN.stride[0] = SK; XN.stride[1] = 1;
        const RadTensor ts[6] = { X, W, EG, AO, EO, XN };
        RadParam ps[1] = { RAD_INT("n_embd", K) };
        RadArgs a{}; a.t = ts; a.n_t = 6; a.p = ps; a.n_p = 1; a.wgp_count = prop.multiProcessorCount;
        const int rc = fn_screen(&a, st);
        if (rc != RAD_OK) { std::printf("head_screen rc=%d\n", rc); return 1; }
        CK(hipStreamSynchronize(st));

        RadTensor AO2{}; AO2.data = dAO; AO2.dtype = RAD_F32; AO2.rank = 2;
        AO2.shape[0] = MREC; AO2.shape[1] = N; AO2.stride[0] = N; AO2.stride[1] = 1;
        RadTensor EO2{}; EO2.data = dEO; EO2.dtype = RAD_F32; EO2.rank = 2;
        EO2.shape[0] = MREC; EO2.shape[1] = N; EO2.stride[0] = N; EO2.stride[1] = 1;
        RadTensor IDX{}; IDX.data = dIDX; IDX.dtype = RAD_I32; IDX.rank = 2;
        IDX.shape[0] = MREC; IDX.shape[1] = CC; IDX.stride[0] = CC; IDX.stride[1] = 1;
        RadTensor VAL{}; VAL.data = dVAL; VAL.dtype = RAD_F32; VAL.rank = 2;
        VAL.shape[0] = MREC; VAL.shape[1] = CC; VAL.stride[0] = CC; VAL.stride[1] = 1;
        RadTensor KP{}; KP.data = dKEPT; KP.dtype = RAD_I32; KP.rank = 1;
        KP.shape[0] = MREC; KP.stride[0] = 1;
        RadTensor OV{}; OV.data = dOVER; OV.dtype = RAD_I32; OV.rank = 1;
        OV.shape[0] = MREC; OV.stride[0] = 1;
        const RadTensor cs[6] = { AO2, EO2, IDX, VAL, KP, OV };
        RadParam cps[1] = { RAD_INT("ktop", KTOP) };
        RadArgs ca{}; ca.t = cs; ca.n_t = 6; ca.p = cps; ca.n_p = 1;
        ca.wgp_count = prop.multiProcessorCount;
        const int rc2 = fn_collect(&ca, st);
        if (rc2 != RAD_OK) { std::printf("head_screen_collect rc=%d\n", rc2); return 1; }
        CK(hipStreamSynchronize(st));
        CK(hipMemcpy(em_id.data(), dIDX, em_id.size() * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(em_v.data(), dVAL, em_v.size() * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(hKEPT.data(), dKEPT, MREC * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(hOVER.data(), dOVER, MREC * 4, hipMemcpyDeviceToHost));
    }

    int hit1 = 0, hit20 = 0, hit32 = 0;
    long long kept_sum = 0, over_rows = 0;
    int shown = 0;
    for (int m = 0; m < MREC; ++m) {
        const int32_t* ex = ex_id.data() + (size_t)m * CC;
        const int32_t* em = em_id.data() + (size_t)m * CC;
        if (ex[0] == em[0]) ++hit1;
        int in20 = 0;
        for (int j = 0; j < 20; ++j)
            for (int q = 0; q < CC; ++q)
                if (ex[j] == em[q]) { ++in20; break; }
        if (in20 == 20) ++hit20;
        for (int j = 0; j < CC; ++j)
            for (int q = 0; q < CC; ++q)
                if (ex[j] == em[q]) { ++hit32; break; }
        kept_sum += hKEPT[m];
        over_rows += hOVER[m];
        if (shown < 3 && ex[0] != em[0]) {
            std::printf("      miss row %d: exact top-1 %d (z %.4f), screen top-1 %d (lo %.4f)\n",
                        m, ex[0], ex_v[(size_t)m * CC], em[0], em_v[(size_t)m * CC]);
            ++shown;
        }
    }
    std::printf("RESULT recall@1   (top-1, %d rows)      | %6.2f%% (%d/%d)\n",
                MREC, 100.0 * hit1 / MREC, hit1, MREC);
    std::printf("RESULT recall@20  (exact top-20 subset) | %6.2f%% (%d/%d)\n",
                100.0 * hit20 / MREC, hit20, MREC);
    std::printf("RESULT recall@32  (set overlap, %d rows)| %6.2f%% (%lld/%d)\n",
                MREC, 100.0 * hit32 / (CC * MREC), (long long)hit32, CC * MREC);
    std::printf("      kept/row mean %.1f (cap %d), over rows %d/%d\n",
                (double)kept_sum / MREC, CC, (int)over_rows, MREC);

    /* ---- 5. numerics: bound, a_v/eps_v vs CPU reference, collect vs host brute force ---- */
    const int chk_rows[8] = { 0, 1, 2, 3, 511, 1023, 2047, MREC - 1 };
    std::vector<float> rowA((size_t)N), rowE((size_t)N), rowZ((size_t)N);
    long long viol = 0;
    double worst_a = 0, worst_e = 0;
    int worst_an = -1, worst_en = -1;
    for (int ri = 0; ri < 8; ++ri) {
        const int m = chk_rows[ri];
        if (m >= MREC) continue;   // small-MREC debug override: dAO/dEO hold MREC rows only
        CK(hipMemcpy(rowA.data(), (float*)dAO + (size_t)m * N, (size_t)N * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(rowE.data(), (float*)dEO + (size_t)m * N, (size_t)N * 4, hipMemcpyDeviceToHost));
        std::memcpy(rowZ.data(), hY.data() + (size_t)m * N, (size_t)N * 4);   // hY is the host copy of dY
        // (a) the hard bound |z - a| <= eps over the whole row.
        for (int v = 0; v < N; ++v)
            if (std::fabs((double)rowZ[v] - rowA[v]) > (double)rowE[v] + 1e-6)
                ++viol;
        // (b) a_v and eps_v against a CPU double reference on sampled columns. The reference is
        // rebuilt from the ORIGINAL i8 head + the same lut, so it also validates the packing.
        for (int n = 7; n < N; n += 12373) {
            double ra = 0, re = 0;
            for (int g = 0; g < SK; ++g) {
                const float s = bf2f(hscale[(size_t)n * SK + g]);
                double part = 0, nrm = 0;
                for (int j = 0; j < 128; ++j) {
                    const int c8 = (int)(int8_t)hw[(size_t)n * STR + g * 128 + j];
                    const int code = lut[c8 + 128];
                    const double xv = bf2f(hx[(size_t)m * K + g * 128 + j]);
                    part += (double)tab[code] * xv;
                    nrm += xv * xv;
                }
                ra += (double)s * part;
                re += (double)heg[(size_t)n * SK + g] * std::sqrt(nrm);
            }
            const double da = std::fabs(rowA[n] - ra), de = std::fabs(rowE[n] - re);
            const double rel_a = da / (std::fabs(ra) < 1.0 ? 1.0 : std::fabs(ra));
            const double rel_e = de / (std::fabs(re) < 1.0 ? 1.0 : std::fabs(re));
            if (rel_a > worst_a) { worst_a = rel_a; worst_an = n; }
            if (rel_e > worst_e) { worst_e = rel_e; worst_en = n; }
        }
        // (c) collect vs host brute force: top-32 by lo = a - eps (desc, id asc), tau, kept, over.
        {
            std::vector<float> lo((size_t)N), hi((size_t)N);
            for (int v = 0; v < N; ++v) { lo[v] = rowA[v] - rowE[v]; hi[v] = rowA[v] + rowE[v]; }
            int32_t hb[CC]; float hv[CC];
            topk_host(lo.data(), (int)N, CC, hb, hv);
            const float tau = hv[CC - 1];
            int kept = 0;
            for (int v = 0; v < N; ++v) if (hi[v] >= tau) ++kept;
            int bad = 0;
            for (int j = 0; j < CC; ++j) {
                if (em_id[(size_t)m * CC + j] != hb[j]) ++bad;
                else if (std::fabs(em_v[(size_t)m * CC + j] - hv[j]) > 1e-5) ++bad;
            }
            if (bad || kept != hKEPT[m] || ((kept > CC) ? 1 : 0) != hOVER[m])
                std::printf("      collect mismatch row %d: bad %d kept %d/%d over %d/%d\n",
                            m, bad, kept, hKEPT[m], (kept > CC) ? 1 : 0, hOVER[m]);
        }
    }
    std::printf("RESULT numerics: bound violations %lld (of %d) | worst rel a_v %.3e (col %d) | "
                "worst rel eps %.3e (col %d)\n",
                viol, 8 * (int)N, worst_a, worst_an, worst_e, worst_en);

    /* ---- 6. speed at the production geometries ---- */
    /* Clock warmup: 7 back-to-back runs showed the compute/latency-bound kernels (screen, collect,
     * WMMA full read) swinging 1.6-21x BETWEEN processes while best~=median WITHIN one -- the GPU
     * power state, not the kernel. The pure-bandwidth matvec (M=1 full read, 839-975 GB/s in every
     * run) is the anchor. Spin ~150 ms of continuous launches first so the timed reps start at a
     * boosted clock instead of mid-ramp. */
    {
        RadTensor Xw{}; Xw.data = dx; Xw.dtype = RAD_BF16; Xw.rank = 2;
        Xw.shape[0] = 1; Xw.shape[1] = K; Xw.stride[0] = K; Xw.stride[1] = 1;
        RadTensor Ww{}; Ww.data = dw; Ww.dtype = RAD_I8; Ww.rank = 2;
        Ww.shape[0] = N; Ww.shape[1] = STR; Ww.stride[0] = STR; Ww.stride[1] = 1;
        RadTensor Yw{}; Yw.data = dY; Yw.dtype = RAD_F32; Yw.rank = 2;
        Yw.shape[0] = 1; Yw.shape[1] = N; Yw.stride[0] = N; Yw.stride[1] = 1;
        const RadTensor tw[3] = { Xw, Ww, Yw };
        RadParam pw[2] = { RAD_INT("n_vocab", N), RAD_INT("n_embd", K) };
        RadArgs aw{}; aw.t = tw; aw.n_t = 3; aw.p = pw; aw.n_p = 2; aw.wgp_count = prop.multiProcessorCount;
        for (int i = 0; i < 250; ++i) (void)fn_logits(&aw, st);
        CK(hipStreamSynchronize(st));
    }
    struct Geom { int M; const char* tag; };
    const Geom geoms[2] = { { 1, "target head (matvec)" }, { 7, "draft band (WMMA)" } };
    for (const Geom& gm : geoms) {
        const int M = gm.M;
        RadTensor X{}; X.data = dx; X.dtype = RAD_BF16; X.rank = 2;
        X.shape[0] = M; X.shape[1] = K; X.stride[0] = K; X.stride[1] = 1;
        RadTensor W{}; W.data = dw; W.dtype = RAD_I8; W.rank = 2;
        W.shape[0] = N; W.shape[1] = STR; W.stride[0] = STR; W.stride[1] = 1;
        RadTensor Y{}; Y.data = dY; Y.dtype = RAD_F32; Y.rank = 2;
        Y.shape[0] = M; Y.shape[1] = N; Y.stride[0] = N; Y.stride[1] = 1;
        const RadTensor ts[3] = { X, W, Y };
        RadParam ps[2] = { RAD_INT("n_vocab", N), RAD_INT("n_embd", K) };
        RadArgs a{}; a.t = ts; a.n_t = 3; a.p = ps; a.n_p = 2; a.wgp_count = prop.multiProcessorCount;
        const int rcl = fn_logits(&a, st);
        if (rcl != RAD_OK) { std::printf("M=%d logits rc=%d\n", M, rcl); continue; }

        RadTensor W2{}; W2.data = dscr; W2.dtype = RAD_I8; W2.rank = 2;
        W2.shape[0] = N; W2.shape[1] = STRIPE; W2.stride[0] = STRIPE; W2.stride[1] = 1;
        RadTensor EG{}; EG.data = deg; EG.dtype = RAD_F32; EG.rank = 2;
        EG.shape[0] = N; EG.shape[1] = SK; EG.stride[0] = SK; EG.stride[1] = 1;
        RadTensor AO{}; AO.data = dAO; AO.dtype = RAD_F32; AO.rank = 2;
        AO.shape[0] = M; AO.shape[1] = N; AO.stride[0] = N; AO.stride[1] = 1;
        RadTensor EO{}; EO.data = dEO; EO.dtype = RAD_F32; EO.rank = 2;
        EO.shape[0] = M; EO.shape[1] = N; EO.stride[0] = N; EO.stride[1] = 1;
        RadTensor XN{}; XN.data = dXN; XN.dtype = RAD_F32; XN.rank = 2;
        XN.shape[0] = M; XN.shape[1] = SK; XN.stride[0] = SK; XN.stride[1] = 1;
        const RadTensor ss[6] = { X, W2, EG, AO, EO, XN };
        RadParam sps[1] = { RAD_INT("n_embd", K) };
        RadArgs sa{}; sa.t = ss; sa.n_t = 6; sa.p = sps; sa.n_p = 1;
        sa.wgp_count = prop.multiProcessorCount;
        const int rcs = fn_screen(&sa, st);
        if (rcs != RAD_OK) { std::printf("M=%d screen rc=%d\n", M, rcs); continue; }

        RadTensor IDX{}; IDX.data = dIDX; IDX.dtype = RAD_I32; IDX.rank = 2;
        IDX.shape[0] = M; IDX.shape[1] = CC; IDX.stride[0] = CC; IDX.stride[1] = 1;
        RadTensor VAL{}; VAL.data = dVAL; VAL.dtype = RAD_F32; VAL.rank = 2;
        VAL.shape[0] = M; VAL.shape[1] = CC; VAL.stride[0] = CC; VAL.stride[1] = 1;
        const RadTensor cs[4] = { AO, EO, IDX, VAL };
        RadParam cps[1] = { RAD_INT("ktop", KTOP) };
        RadArgs ca{}; ca.t = cs; ca.n_t = 4; ca.p = cps; ca.n_p = 1;
        ca.wgp_count = prop.multiProcessorCount;
        const int rcc = fn_collect(&ca, st);
        if (rcc != RAD_OK) { std::printf("M=%d collect rc=%d\n", M, rcc); continue; }

        /* Per-geometry warmup: spin all three kernels at THIS M (~150 launches each) so the timed
         * reps start at a boosted clock and the scheduler/L2 state is settled. The M=1 matvec was
         * already stable with the global warmup; M=7 (WMMA + 7-block collect) was still bistable
         * across processes (full 655<->1750 us, collect 340/3774/7328) -- warm it too. */
        for (int i = 0; i < 150; ++i) { (void)fn_logits(&a, st); (void)fn_screen(&sa, st); (void)fn_collect(&ca, st); }
        CK(hipStreamSynchronize(st));

        char nm1[80], nm2[80], nm3[80];
        std::snprintf(nm1, sizeof nm1, "full int8 head read M=%d (%s)", M, gm.tag);
        std::snprintf(nm2, sizeof nm2, "screen pass   M=%d (%s)", M, gm.tag);
        std::snprintf(nm3, sizeof nm3, "collect       M=%d (%s)", M, gm.tag);
        const probe::Timing tl = probe::time_gpu([&] { (void)fn_logits(&a, st); }, 10, st);
        const probe::Timing ts2 = probe::time_gpu([&] { (void)fn_screen(&sa, st); }, 10, st);
        const probe::Timing tc = probe::time_gpu([&] { (void)fn_collect(&ca, st); }, 10, st);
        probe::report(nm1, (double)i8b, tl);
        probe::report(nm2, (double)(N * STRIPE + N * SK * 4), ts2);
        probe::report(nm3, (double)(2.0 * M * N * 4), tc);
        const double us_full = tl.median_ms * 1000.0;
        const double us_scr = ts2.median_ms * 1000.0;
        const double us_col = tc.median_ms * 1000.0;
        std::printf("RESULT head path M=%-2d | full %.1f us -> screen %.1f + collect %.1f = %.1f us "
                    "| %.2fx pass1 (rescore of %d rows not in these kernels)\n",
                    M, us_full, us_scr, us_col, us_scr + us_col,
                    us_full / (us_scr + us_col), CC);
    }

    /* ---- 7. raw-read ceilings, same run ---- */
#ifdef __HIPCC__
    probe::raw_read(dw, i8b, (unsigned*)dceil);
    probe::raw_read(dscr, (size_t)(N * STRIPE), (unsigned*)dceil);
#else
    std::printf("note: raw-read ceilings skipped (plain clang++ build, no device code)\n");
#endif

    std::printf("note: screen image %lld MB vs i8 head %lld MB; EG %lld MB; eps plane M*N*4 B/call\n",
                (N * STRIPE) / (1 << 20), (N * STR) / (1 << 20), (N * SK * 4) / (1 << 20));
    return 0;
}
