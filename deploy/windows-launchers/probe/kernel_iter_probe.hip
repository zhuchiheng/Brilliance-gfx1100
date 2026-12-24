// kernel_iter_probe.hip -- the Engine Tuning Kit's probe, speaking the kit's protocol.
//
// This is the piece tools/kernel-iter/ points at. Single process, arms on the SAME input, ABBA
// sandwich (base1 -> candidates -> base2), byte-compare per candidate, protocol lines for
// measure.py/screen.py:  KI v= L= P= arm= us= lo= hi= p10= p90= exact= role=base1|base2|cand
// plus one KI_PAIR per timed repetition and a final #KISUM with the preempt fraction. See
// tools/kernel-iter/ (kit originals from 1314521gjy/engine-tuning-kit, Apache-2.0).
//
// WHY A TWIN ARM (null test). The kit's rules were written for its own timing shape; this probe
// supplies the shape, so the rules must be checked against it: twin runs the BASE kernel a second
// time and reports itself as a candidate. base vs twin differ by pure noise, so every promotion
// gate (p10 drift <= 2%, robust wins, sign fraction with its 0.5 tie band) must refuse to crown
// it -- if twin ever passes, the gate is wrong, not the kernel. pinned answers the section 330
// question with the mechanism.
//
// FIRST ROUND subject (already closed by section 330, kept as the mechanism's live carrier):
// the wsum all-reduce's permlanex16 pin. clang 20 (ROCm 7.1.1) could sink the exchange into the
// following lane-0 branch; our clang 24.0.0git does not (wsum_pin_probe: all cells bitwise equal).
//   arms:  base  = unpinned halo_wave_sum exchange (libhalo/halo_common.h:198-205 shape) -- baseline
//          pinned = same with Strata's empty-asm pin -- candidate
//          twin   = same unpinned kernel, independently timed -- NULL candidate (must not pass)
//
// Build:  . E:\software\_brilliance_probe\win\env.ps1
//         hipcc --offload-arch=gfx1100 -O2 kernel_iter_probe.hip -o kernel_iter_probe.exe
// Run + screen (from the repo root):
//         python tools\kernel-iter\measure.py --config tools\kernel-iter\config.json --batch b1 `
//             --visit-file unused --proj wsum --stage slow --reps 7 --warmup 2 --out tmp-ki-slow.json
//         python tools\kernel-iter\screen.py --input tmp-ki-slow.json --stage slow

#include "probe_common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int kN       = 64;   // rows reduced (2 wavefronts x 32 lanes)
constexpr int kVisits  = 12;   // ABBA visit groups (screen wants >= 3 stable)
constexpr int kLayer   = 0;    // one projection here, layer is protocol padding

// ---- the exchange + DPP adds, matching libhalo/halo_common.h:198-205 (halo_wave_sum) ----------
__device__ __forceinline__ uint32_t pl16(uint32_t v) {
    return (uint32_t)__builtin_amdgcn_permlanex16((int)v, (int)v, 0x76543210u, 0xFEDCBA98u, false, false);
}
__device__ __forceinline__ uint32_t pl16_pin(uint32_t v) {
    uint32_t x = (uint32_t)__builtin_amdgcn_permlanex16((int)v, (int)v, 0x76543210u, 0xFEDCBA98u, false, false);
    asm volatile("" : "+v"(x));   // Strata's pin: never moved into a branch
    return x;
}
template <unsigned CTRL>
__device__ __forceinline__ float dpp_add(float v) {
    return v + __builtin_bit_cast(float,
        __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), CTRL, 0xF, 0xF, true));
}

// The wave-sum tree of halo_wave_sum: xor-16 is an ADD onto the partner row (v += swap16(v)),
// then row_xmask folds 8/4/2/1 (0x168, 0x164, 0x162, 0x161). The store sits inside the lane-0
// exec-masked block -- the shape Strata's #45 bug needed.
template <bool PIN>
__global__ void wsum_kernel(const float* __restrict__ in, float* __restrict__ out, int n) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    float h = (row < n) ? in[row] : 0.f;
    const uint32_t u = __builtin_bit_cast(uint32_t, h);
    h += __builtin_bit_cast(float, PIN ? pl16_pin(u) : pl16(u));   // xor 16
    h = dpp_add<0x168>(h);   // xor 8
    h = dpp_add<0x164>(h);   // xor 4
    h = dpp_add<0x162>(h);   // xor 2
    h = dpp_add<0x161>(h);   // xor 1
    if (lane == 0) out[blockIdx.x] = h;
}

// Nearest-rank quantile (no interpolation): what `reps` samples can honestly support.
double quantile(std::vector<double> s, double q) {
    std::sort(s.begin(), s.end());
    const int n = (int)s.size();
    int i = (int)std::ceil(q * n) - 1;
    if (i < 0) i = 0;
    if (i >= n) i = n - 1;
    return s[i];
}

struct Arm {
    const char* name;
    bool pinned;      // which kernel
    bool is_base;     // emits role=base1/base2 instead of cand
};

struct BurstResult {
    std::vector<double> us;   // one sample per timed launch (microseconds)
    long spikes = 0;          // samples > 1.5x the burst median (preempt proxy)
};

}   // namespace

int main(int argc, char** argv) {
    int reps = 7, warmup = 2;
    std::string proj = "wsum";
    std::string base = "base";
    std::string cands = "pinned,twin";
    for (int i = 1; i < argc; ++i) {
        auto next = [&](const char* /*fallback*/) -> const char* { return i + 1 < argc ? argv[++i] : ""; };
        if (!std::strcmp(argv[i], "--reps"))        reps = std::atoi(next("7"));
        else if (!std::strcmp(argv[i], "--warmup")) warmup = std::atoi(next("2"));
        else if (!std::strcmp(argv[i], "--proj"))   proj = next("wsum");
        else if (!std::strcmp(argv[i], "--base"))   base = next("base");
        else if (!std::strcmp(argv[i], "--cands"))  cands = next("pinned,twin");
        // --visit-file and --flush are accepted and ignored: this probe self-generates one input.
        else if (!std::strcmp(argv[i], "--visit-file")) ++i;
        else if (!std::strcmp(argv[i], "--flush")) ++i;
    }
    if (reps < 3) reps = 3;
    std::vector<std::string> cand_list;
    for (size_t p = 0; p <= cands.size(); ) {
        size_t c = cands.find(',', p);
        std::string t = cands.substr(p, (c == std::string::npos ? cands.size() : c) - p);
        if (!t.empty()) cand_list.push_back(t);
        p = (c == std::string::npos) ? cands.size() + 1 : c + 1;
    }

    probe::device_line();

    const int n = kN;
    std::vector<float> h_in(n);
    for (int i = 0; i < n; ++i) h_in[i] = (float)(0.5 + 0.25 * std::sin((double)i * 0.37));

    float* d_in = nullptr;
    float* d_out = nullptr;
    const int nblk = (n + 31) / 32;
    CK(hipMalloc(&d_in, n * sizeof(float)));
    CK(hipMalloc(&d_out, nblk * sizeof(float)));
    CK(hipMemcpy(d_in, h_in.data(), n * sizeof(float), hipMemcpyHostToDevice));

    const int threads = 32;
    const int blocks = nblk;
    auto launch = [&](bool pinned) {
        if (pinned) wsum_kernel<true><<<blocks, threads>>>(d_in, d_out, n);
        else        wsum_kernel<false><<<blocks, threads>>>(d_in, d_out, n);
        CK(hipGetLastError());
    };
    auto grab = [&](std::vector<float>& dst) {
        CK(hipDeviceSynchronize());
        CK(hipMemcpy(dst.data(), d_out, nblk * sizeof(float), hipMemcpyDeviceToHost));
    };

    // Guard 1: 0xFF poison the output, run base, require no un-initialised lane-0 cell survived and
    // no NaN (the input is non-degenerate, so either means the store shape broke).
    std::vector<float> out_base(nblk, 0.f), out_cmp(nblk, 0.f);
    CK(hipMemset(d_out, 0xFF, nblk * sizeof(float)));
    launch(false); grab(out_base);
    bool poisoned = false;
    // A 0xFF-filled float is a quiet NaN: survivors mean lane 0 never stored.
    for (int i = 0; i < nblk; ++i)
        if (std::isnan(out_base[i])) poisoned = true;
    std::printf("GUARD poison/NaN %s\n", poisoned ? "FAIL" : "ok");

    // Guard 2: determinism -- run the base kernel twice, compare bitwise.
    launch(false); grab(out_cmp);
    const bool deterministic = (out_base == out_cmp);
    std::printf("GUARD repeat-determinism %s\n", deterministic ? "ok" : "FAIL");

    // Bitwise gate per candidate (pinned vs base is the section 330 question; twin must match).
    struct CandExact { std::string name; bool exact; double max_abs; };
    std::vector<CandExact> exacts;
    for (const auto& c : cand_list) {
        const bool pinned = (c == "pinned");
        launch(pinned); grab(out_cmp);
        double ma = 0;
        for (int i = 0; i < nblk; ++i) ma = std::max(ma, (double)std::fabs(out_cmp[i] - out_base[i]));
        exacts.push_back({c, out_cmp == out_base, ma});
        std::printf("EXACT %s==base %d  max|diff|=%.3e\n", c.c_str(),
                    exacts.back().exact ? 1 : 0, ma);
    }

    hipEvent_t ea = nullptr, eb = nullptr;
    CK(hipEventCreate(&ea));
    CK(hipEventCreate(&eb));
    // One rep = kBurst launches of the same kernel between ONE event pair, us per launch. A single
    // 2 us kernel timed launch-by-launch returns negative elapsed times under a co-resident engine
    // (section 351: hipEvent glitches at -43 us here); a 16-launch burst measures ~30-500 us, and
    // any non-positive burst is a real preemption: dropped and counted, never emitted (the kit
    // regex accepts unsigned values only).
    constexpr int kBurst = 16;
    auto burst = [&](bool pinned, int r) {
        BurstResult br;
        br.us.reserve(r);
        for (int i = 0; i < r; ++i) {
            CK(hipEventRecord(ea, nullptr));
            for (int b = 0; b < kBurst; ++b) launch(pinned);
            CK(hipEventRecord(eb, nullptr));
            CK(hipEventSynchronize(eb));
            float ms = 0.f;
            CK(hipEventElapsedTime(&ms, ea, eb));
            if (ms <= 0.f) { ++br.spikes; continue; }
            br.us.push_back((double)ms * 1000.0 / kBurst);
        }
        if (!br.us.empty()) {
            const double med = quantile(br.us, 0.5);
            if (med > 0) for (double x : br.us) if (x > 1.5 * med) ++br.spikes;
        }
        return br;
    };

    long total_launch = 0, total_spikes = 0;
    int measured = 0;
    for (int v = 1; v <= kVisits; ++v) {
        for (int w = 0; w < warmup; ++w) { launch(false); }
        for (const auto& c : cand_list) { launch(c == "pinned"); }
        CK(hipDeviceSynchronize());

        // ABBA sandwich in EXECUTION order: base1 -> candidates -> base2 (drift is only meaningful
        // if the two base bursts bracket the candidate runs). Row order is irrelevant to aggregate().
        BurstResult b1 = burst(false, reps);
        std::vector<BurstResult> cx;
        for (const auto& c : cand_list) cx.push_back(burst(c == "pinned", reps));
        BurstResult b2 = burst(false, reps);

        auto emit = [&](const char* arm, const char* role, const BurstResult& s, int exact) {
            double med = quantile(s.us, 0.5);
            double lo = *std::min_element(s.us.begin(), s.us.end());
            double hi = *std::max_element(s.us.begin(), s.us.end());
            std::printf("KI v=%d L=%d P=%s arm=%s us=%.4f lo=%.4f hi=%.4f p10=%.4f p90=%.4f "
                        "exact=%d role=%s\n",
                        v, kLayer, proj.c_str(), arm, med, lo, hi,
                        quantile(s.us, 0.1), quantile(s.us, 0.9), exact, role);
            total_launch += (long)s.us.size();
            total_spikes += s.spikes;
            return med;
        };
        // Roles per the kit protocol: the SAME base arm twice, base1 then base2; aggregate() pairs
        // them per visit for the drift gate and compares candidates against their mean.
        double m1 = emit(base.c_str(), "base1", b1, 1);
        double m2 = emit(base.c_str(), "base2", b2, 1);
        const double mean_base = 0.5 * (m1 + m2);
        (void)mean_base;
        for (size_t j = 0; j < cand_list.size(); ++j) {
            const int ex = exacts[j].exact ? 1 : 0;
            emit(cand_list[j].c_str(), "cand", cx[j], ex);
            // Per-repetition pairs (kit sign test with its 0.5% tie band lives in measure.py).
            for (int r = 0; r < reps; ++r) {
                const double b = 0.5 * (b1.us[r] + b2.us[r]);
                std::printf("KI_PAIR v=%d L=%d P=%s arm=%s b=%.4f c=%.4f\n",
                            v, kLayer, proj.c_str(), cand_list[j].c_str(), b, cx[j].us[r]);
            }
        }
        ++measured;
    }

    std::printf("#KISUM visits=%d measured=%d total_ms=%.3f preempt=%.4f\n",
                kVisits, measured, (double)total_launch / 1000.0,
                total_launch ? (double)total_spikes / (double)total_launch : 0.0);

    CK(hipEventDestroy(ea));
    CK(hipEventDestroy(eb));
    CK(hipFree(d_in));
    CK(hipFree(d_out));
    return poisoned || !deterministic ? 1 : 0;
}
