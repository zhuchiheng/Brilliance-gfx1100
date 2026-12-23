// wsum_pin_probe.hip -- does THIS clang sink v_permlanex16 into a lane-0 branch?
//
// Strata-rdna3 #45 (e728fa47): ROCm 7.1.1's clang 20 moved v_permlanex16 -- the LAST step of
// rdna_gr's wsum all-reduce -- together with its add into the following `if (lane == 0)` block.
// There only lane 0 is active, so the exchange reads lane 16's register before lane 16 added its
// row-mirror partner: the sums were wrong (max rel err 0.559; pinned -> 1.3e-7). Their fix: an
// empty `asm volatile("" : "+v"(x))` right after the exchange (never moved into a branch), gated
// off on clang 22 (7ae7d59a: clang 22 keeps it outside, and the pin cost TP decode 0.7%).
//
// Our halo_xor_lane_u32<16> (libhalo/halo_common.h:161) has NO pin. Two questions, one harness:
//   (a) LAST-step pattern (Strata's bug): permlanex16 AFTER the DPP adds, result -> lane-0 store.
//   (b) FIRST-step pattern (ours everywhere): permlanex16 BEFORE the DPP adds, result -> lane-0 store.
// For each: unpinned vs pinned, vs a scalar CPU reference. If (a) goes wrong and (b) does not,
// our first-step sites are safe unpinned and only a last-step site would need the pin.
//
// Build (README):  . E:\software\_brilliance_probe\win\env.ps1
//                 hipcc --offload-arch=gfx1100 -O2 wsum_pin_probe.hip -o wsum_pin_probe.exe
#include "probe_common.h"

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

// The exchange, exactly as libhalo/halo_common.h:161 (N == 16 crosses the two 16-lane rows).
__device__ __forceinline__ uint32_t pl16(uint32_t v) {
    return (uint32_t)__builtin_amdgcn_permlanex16((int)v, (int)v, 0x76543210u, 0xFEDCBA98u, false, false);
}
// The same exchange with Strata's pin: a volatile asm that is never moved into a branch.
__device__ __forceinline__ uint32_t pl16_pin(uint32_t v) {
    uint32_t x = (uint32_t)__builtin_amdgcn_permlanex16((int)v, (int)v, 0x76543210u, 0xFEDCBA98u, false, false);
    asm volatile("" : "+v"(x));
    return x;
}
// DPP row/row-mirror adds (the 8/4/2/1 steps), matching halo_dpp_xor_add's ctrl words. CTRL must be
// a compile-time constant (the builtin requires it), so it is a template parameter.
template <unsigned CTRL>
__device__ __forceinline__ float dpp_add(float v) {
    return v + __builtin_bit_cast(float,
        __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), CTRL, 0xF, 0xF, true));
}

// (a) LAST-step: DPP 8/4/2/1 first, then permlanex16, then store from lane 0. (Strata's rdna_gr.)
template <bool PIN>
__global__ __launch_bounds__(256) void k_last(const float* __restrict__ in, float* __restrict__ out) {
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    float v = in[blockIdx.x * 256 + tid];
    v = dpp_add<0x168>(v);           // xor 8
    v = dpp_add<0x164>(v);           // xor 4
    v = dpp_add<0x162>(v);           // xor 2
    v = dpp_add<0x161>(v);           // xor 1
    uint32_t x = PIN ? pl16_pin(__float_as_uint(v)) : pl16(__float_as_uint(v));
    v = __uint_as_float(x);         // the permlanex16 partner (xor 16) replaces, per rdna_gr wsum
    if (lane == 0) out[blockIdx.x * 8 + wave] = v;   // lane-0-only store: the sink target
}

// (b) FIRST-step: permlanex16 first, then DPP 8/4/2/1, then store from lane 0. (ours: halo_wave_sum.)
template <bool PIN>
__global__ __launch_bounds__(256) void k_first(const float* __restrict__ in, float* __restrict__ out) {
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    float v = in[blockIdx.x * 256 + tid];
    uint32_t x = PIN ? pl16_pin(__float_as_uint(v)) : pl16(__float_as_uint(v));
    v = __uint_as_float(x) + v;     // v += swap16(v)
    v = dpp_add<0x168>(v);
    v = dpp_add<0x164>(v);
    v = dpp_add<0x162>(v);
    v = dpp_add<0x161>(v);
    if (lane == 0) out[blockIdx.x * 8 + wave] = v;
}

// Scalar reference: the same butterfly in C, per wave of 32 lanes.
static float ref_wave(const float* in, int base, int last_step) {
    float w[32];
    for (int i = 0; i < 32; ++i) w[i] = in[base + i];
    if (!last_step) {
        // first-step: xor16 (swap16) then xor 8/4/2/1
        for (int i = 0; i < 32; ++i) w[i] = w[i] + w[i ^ 16];
    }
    for (int o = 8; o >= 1; o >>= 1)
        for (int i = 0; i < 32; ++i) w[i] = w[i] + w[i ^ o];
    if (last_step) {
        // last-step: xor 8/4/2/1 done above, then xor16 replaces
        for (int i = 0; i < 32; ++i) w[i] = w[i ^ 16];
    }
    return w[0];   // lane 0's value after the butterfly == the wave sum (both orders)
}

int main() {
    probe::device_line();
    const int NB = 512, NT = 256, NW = NT / 32;   // 512 blocks x 8 waves
    std::vector<float> hin((size_t)NB * NT), out((size_t)NB * NW);
    srand(12345);
    for (auto& x : hin) x = (float)(rand() % 2000 - 1000) * 0.01f;   // varied data, no plateau
    float* d_in; float* d_out;
    CK(hipMalloc(&d_in, hin.size() * sizeof(float)));
    CK(hipMalloc(&d_out, out.size() * sizeof(float)));
    CK(hipMemcpy(d_in, hin.data(), hin.size() * sizeof(float), hipMemcpyHostToDevice));

    auto run = [&](const char* nm, auto kern, int last_step) {
        CK(hipMemset(d_out, 0, out.size() * sizeof(float)));
        kern<<<NB, NT>>>(d_in, d_out);
        CK(hipDeviceSynchronize());
        std::vector<float> h(out.size());
        CK(hipMemcpy(h.data(), d_out, out.size() * sizeof(float), hipMemcpyDeviceToHost));
        double maxrel = 0; int bad = 0;
        for (int b = 0; b < NB; ++b)
            for (int w = 0; w < NW; ++w) {
                float got = h[(size_t)b * NW + w];
                float exp = ref_wave(hin.data(), b * NT + w * 32, last_step);
                double d = std::fabs((double)got - exp);
                double rel = d / (std::fabs((double)exp) + 1e-12);
                if (rel > maxrel) maxrel = rel;
                if (rel > 1e-5) ++bad;
            }
        std::printf("RESULT %-22s max_rel=%.3e  bad=%d/%d  %s\n", nm, maxrel, bad,
                    (int)(h.size()), bad == 0 ? "OK" : "WRONG");
    };
    run("last  unpinned", k_last<false>, 1);
    run("last  pinned",   k_last<true>,  1);
    run("first unpinned", k_first<false>, 0);
    run("first pinned",   k_first<true>,  0);

    CK(hipFree(d_in)); CK(hipFree(d_out));
    return 0;
}