// kernel_iter_probe.hip -- the Engine Tuning Kit's probe: single-process multi-arm screening.
//
// This is the piece tools/kernel-iter/ points at. It loads the input ONCE, then runs every candidate
// arm against the baseline on the SAME data, ABBA-interleaves them within one process, and prints
// one VISIT line per arm per visit in the protocol screen.py parses. No engine, no recompile per
// candidate: that is the whole point (Strata-rdna3 #46's Engine Tuning Kit,
// skills/kernel-iteration/SKILL.md).
//
// FIRST ROUND hosted here (a real pending question, section 330): the wsum all-reduce's permlanex16
// pin. ROCm 7.1.1's clang 20 sank v_permlanex16 -- the last step of rdna_gr's wave-sum -- into the
// following lane-0 branch, so the exchange read lane 16's register before lane 16 had added its
// row-mirror partner (max rel err 0.559; pinned -> 1.3e-7). Strata's fix is an empty
// `asm volatile("" : "+v"(x))` right after the exchange. Our halo_xor_lane_u32<16> has no pin.
//   arms:  base_wsum = the unpinned exchange (our current shape) -- the baseline
//          pinned    = the same exchange with Strata's empty-asm pin -- the candidate
// The screen then answers, bitwise: does the pin change the result on THIS clang (gfx1100), and what
// does it cost? exact = (pinned output == unpinned output). If they are bitwise equal the pin is a
// no-op here and only a last-step site would need it; if it costs >2% it stays off (clang 22
// precedent, 7ae7d59a: the pin cost TP decode 0.7%).
//
// MEASUREMENT SHAPE. A visit is kBurst launches of one arm, each timed on its own event pair, so the
// visit carries a real median, p10 and p90 rather than a median with invented shoulders (the kit's
// robust-win test needs a real p90-vs-p10 comparison). stall is the fraction of a visit's launches
// slower than 1.5x its median -- a preemption/clock spike proxy, reported as measured, not assumed.
//
// Build (README):  . E:\software\_brilliance_probe\win\env.ps1
//                 hipcc --offload-arch=gfx1100 -O2 kernel_iter_probe.hip -o kernel_iter_probe.exe
// Run + screen:
//                 python tools\kernel-iter\measure.py --exe deploy\windows-launchers\probe\kernel_iter_probe.exe > visits.jsonl
//                 python tools\kernel-iter\screen.py visits.jsonl

#include "probe_common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr int kN      = 64;   // rows reduced (2 wavefronts x 32 lanes)
constexpr int kVisits = 12;   // ABBA visit groups (screen.py wants >=3 stable)
constexpr int kBurst  = 9;    // launches timed per arm per visit (median/p10/p90 come from these)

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

// The wave-sum tree of halo_wave_sum: the xor-16 stage is an ADD onto the partner row (v += swap16(v)),
// then row_xmask adds fold 8/4/2/1 -- ctrl 0x168, 0x164, 0x162, 0x161, the same words the header uses.
// PIN selects the pinned exchange. The result lands in lane 0 of each block (the rdna_gr store shape,
// inside an exec-masked block -- Strata's bug site).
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

struct Stats {
    double med = 0, p10 = 0, p90 = 0, spike = 0;
};

// Quantile of a sorted-in-place sample, nearest-rank (no interpolation): the shape a small burst can
// honestly support. n == 1 returns the single sample for every percentile.
double quantile(std::vector<double> s, double q) {
    std::sort(s.begin(), s.end());
    const int n = (int)s.size();
    int i = (int)std::ceil(q * n) - 1;
    if (i < 0) i = 0;
    if (i >= n) i = n - 1;
    return s[i];
}

Stats stats_of(const std::vector<double>& s) {
    Stats st;
    st.med = quantile(s, 0.5);
    st.p10 = quantile(s, 0.1);
    st.p90 = quantile(s, 0.9);
    if (st.med > 0) {
        int slow = 0;
        for (double v : s) if (v > 1.5 * st.med) ++slow;
        st.spike = (double)slow / (double)s.size();
    }
    return st;
}

}   // namespace

int main() {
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

    auto arm_base = [&] { wsum_kernel<false><<<blocks, threads>>>(d_in, d_out, n); CK(hipGetLastError()); };
    auto arm_pinned = [&] { wsum_kernel<true><<<blocks, threads>>>(d_in, d_out, n); CK(hipGetLastError()); };

    // Warm both arms once so the first timed launch is not the one that pays first-touch costs.
    arm_base(); arm_pinned();
    CK(hipDeviceSynchronize());

    // The bitwise gate: run each arm, copy its output, compare pinned vs base (the real question --
    // does the pin change the result on this clang?). exact = (pinned == base).
    std::vector<float> out_base(nblk), out_pin(nblk);
    arm_base(); CK(hipDeviceSynchronize());
    CK(hipMemcpy(out_base.data(), d_out, nblk * sizeof(float), hipMemcpyDeviceToHost));
    arm_pinned(); CK(hipDeviceSynchronize());
    CK(hipMemcpy(out_pin.data(), d_out, nblk * sizeof(float), hipMemcpyDeviceToHost));
    const bool exact = (out_pin == out_base);
    double max_abs = 0;
    for (int i = 0; i < nblk; ++i) max_abs = std::max(max_abs, (double)std::fabs(out_pin[i] - out_base[i]));
    std::printf("EXACT  pinned==base %d   max|pinned-base| = %.3e   (1 = pin is a no-op on this clang)\n",
                exact ? 1 : 0, max_abs);

    // Time one arm kBurst times, each launch on its own event pair, and return the samples in ms.
    hipEvent_t ea = nullptr, eb = nullptr;
    CK(hipEventCreate(&ea));
    CK(hipEventCreate(&eb));
    auto burst = [&](bool pinned) {
        std::vector<double> us;
        us.reserve(kBurst);
        for (int r = 0; r < kBurst; ++r) {
            CK(hipEventRecord(ea, nullptr));
            if (pinned) arm_pinned(); else arm_base();
            CK(hipEventRecord(eb, nullptr));
            CK(hipEventSynchronize(eb));
            float ms = 0.f;
            CK(hipEventElapsedTime(&ms, ea, eb));
            us.push_back((double)ms * 1000.0);
        }
        return us;
    };

    // ABBA within one process: the baseline arm is "base_wsum" (unpinned, our current shape); the
    // candidate arm is "pinned". screen.py takes the lexicographically-first base* arm as baseline.
    for (int v = 1; v <= kVisits; ++v) {
        const int phase = (v - 1) % 4;
        const bool base_first = (phase == 0 || phase == 3);   // A B B A per visit group
        Stats sb, sp;
        if (base_first) {
            sb = stats_of(burst(false));
            sp = stats_of(burst(true));
        } else {
            sp = stats_of(burst(true));
            sb = stats_of(burst(false));
        }
        std::printf("VISIT arm=base_wsum visit=%d us=%.4f base_us=%.4f cand_p10_us=%.4f base_p10_us=%.4f "
                    "cand_p90_us=%.4f base_p90_us=%.4f exact=%d stall=%.3f\n",
                    v, sb.med, sb.med, sb.p10, sb.p10, sb.p90, sb.p90, exact ? 1 : 0, sb.spike);
        std::printf("VISIT arm=pinned visit=%d us=%.4f base_us=%.4f cand_p10_us=%.4f base_p10_us=%.4f "
                    "cand_p90_us=%.4f base_p90_us=%.4f exact=%d stall=%.3f\n",
                    v, sp.med, sb.med, sp.p10, sb.p10, sp.p90, sb.p90, exact ? 1 : 0, sp.spike);
    }

    CK(hipEventDestroy(ea));
    CK(hipEventDestroy(eb));
    CK(hipFree(d_in));
    CK(hipFree(d_out));
    return 0;
}
