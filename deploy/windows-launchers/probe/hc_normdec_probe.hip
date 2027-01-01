// hc_normdec_probe.hip -- offline probe for audit F15 (hc_read: is 8-block parallelism the cause?)
//
// Question: hcf_normdec_kernel runs grid=rows (rows=8 in decode) with 1024 threads/block =>
//           at most 16 of 96 CUs. Does splitting one row across k blocks (grid=rows*k) make the
//           single kernel faster?
// Split design: block b owns warps [b*kW, (b+1)*kW) of every stream (kW = 8/k). Per-warp sums
// go to a global wsum[rows][HC][8]; a second kernel sums the 8 slots in the original order
// (for i<8 t += wsum[i]) and then runs the original normalise+inject code. With k=1 the split
// path degenerates to the original two-level reduction order => bit-identical outputs.
//
// This is the first half of F15 only (offline single-kernel time, normdec part). No engine change.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("HIP error %d line %d: %s\n", (int)e_, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)

// ---- helpers copied from libr3d/r3dh_common.h + r3dh_hc_read.hip + rad_gpu_hc_f16_gfx11.h
__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u = __builtin_bit_cast(uint32_t, f);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    return __builtin_bit_cast(float, (uint32_t)h << 16);
}
__device__ __forceinline__ float hc_sigmoid(float v) { return 1.0f / (1.0f + expf(-v)); }
__device__ __forceinline__ float hcf_sigmoid(float v) { return __builtin_amdgcn_rcpf(1.0f + __expf(-v)); }
__device__ __forceinline__ float hcf_n(uint32_t hbits, float s, float g) {
    return bf16_to_f32(f32_to_bf16(bf16_to_f32((uint16_t)hbits) * s * g));
}
__device__ __forceinline__ uint32_t hcf_pk16(float a, float b) {
    return __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(a, b));
}
constexpr int kHcfMaxHc = 4;

// ---- the production body (HC=4, BF=false), copied verbatim from r3dh_hc_read.hip:560-680
template <int HC, bool BF>
__device__ __forceinline__ void body_orig(
    const uint16_t* __restrict__ h, long long hrow, const float* __restrict__ gain, float wadd,
    const uint16_t* __restrict__ injw, float* __restrict__ sc, uint16_t* __restrict__ Nf,
    uint16_t* __restrict__ inj, long long irow, int n, float eps) {
    constexpr int HN_CH = 2;
    __shared__ float red[HC][8];
    __shared__ float ired[HC][HC][8];
    const int m = blockIdx.x, tid = threadIdx.x, c = tid >> 8, v = tid & 255;
    const int lane = tid & 31, wv = v >> 5;
    const int HN = HC * n, nch = n / 8;
    const uint16_t* hr = h + (long long)m * hrow + (long long)c * n;
    uint4 hv[HN_CH];
    float4 g0[HN_CH], g1[HN_CH];
    uint4 iv[HN_CH][HC];
#pragma unroll
    for (int j = 0; j < HN_CH; ++j) {
        const int i = v + 256 * j;
        const int ic = i < nch ? i : 0;
        const long long k0 = (long long)c * n + ic * 8;
        hv[j] = *(const uint4*)(hr + ic * 8);
        g0[j] = *(const float4*)(gain + k0);
        g1[j] = *(const float4*)(gain + k0 + 4);
        if (injw)
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) iv[j][cc] = *(const uint4*)(injw + (long long)cc * HN + k0);
    }
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < HN_CH; ++j) {
        if (v + 256 * j >= nch) break;
        const uint32_t d[4] = { hv[j].x, hv[j].y, hv[j].z, hv[j].w };
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float a = bf16_to_f32((uint16_t)d[e]), b = bf16_to_f32((uint16_t)(d[e] >> 16));
            ss += a * a;
            ss += b * b;
        }
    }
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) ss += __shfl_xor(ss, mask);
    if (lane == 0) red[c][wv] = ss;
    __syncthreads();
    float t = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) t += red[c][i];
    const float sm = 1.0f / sqrtf(t / (float)n + eps);
    if (v == 0) sc[m * kHcfMaxHc + c] = sm;
    float ip[HC];
#pragma unroll
    for (int cc = 0; cc < HC; ++cc) ip[cc] = 0.0f;
#pragma unroll
    for (int j = 0; j < HN_CH; ++j) {
        const int i = v + 256 * j;
        if (i >= nch) break;
        const long long k0 = (long long)c * n + i * 8;
        const uint32_t hw[4] = { hv[j].x, hv[j].y, hv[j].z, hv[j].w };
        const float gg[8] = { g0[j].x + wadd, g0[j].y + wadd, g0[j].z + wadd, g0[j].w + wadd,
                              g1[j].x + wadd, g1[j].y + wadd, g1[j].z + wadd, g1[j].w + wadd };
        float nv[8];
        uint32_t ad[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            nv[2 * e]     = hcf_n(hw[e] & 0xffffu, sm, gg[2 * e]);
            nv[2 * e + 1] = hcf_n(hw[e] >> 16, sm, gg[2 * e + 1]);
            ad[e] = hcf_pk16(nv[2 * e], nv[2 * e + 1]);
        }
        *(uint4*)(Nf + (long long)m * HN + k0) = make_uint4(ad[0], ad[1], ad[2], ad[3]);
        if (injw)
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                const uint32_t iw[4] = { iv[j][cc].x, iv[j][cc].y, iv[j][cc].z, iv[j][cc].w };
                float u = ip[cc];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    u += nv[2 * e] * bf16_to_f32((uint16_t)iw[e]);
                    u += nv[2 * e + 1] * bf16_to_f32((uint16_t)(iw[e] >> 16));
                }
                ip[cc] = u;
            }
    }
    if (!inj) return;
#pragma unroll
    for (int cc = 0; cc < HC; ++cc) {
        float u = ip[cc];
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) u += __shfl_xor(u, mask);
        if (lane == 0) ired[cc][c][wv] = u;
    }
    __syncthreads();
    if (tid < HC) {
        float u = 0.0f;
        for (int cs = 0; cs < HC; ++cs)
#pragma unroll
            for (int i = 0; i < 8; ++i) u += ired[tid][cs][i];
        inj[(long long)m * irow + tid] = f32_to_bf16(2.0f * hcf_sigmoid(u * (1.0f / (float)HC)));
    }
}

template <int HC>
__global__ __launch_bounds__(HC * 256)
void hc_base_kernel(const uint16_t* __restrict__ h, long long hrow, const float* __restrict__ gain,
                    float wadd, const uint16_t* __restrict__ injw, float* __restrict__ sc,
                    uint16_t* __restrict__ Nf, uint16_t* __restrict__ inj, long long irow, int n, float eps) {
    body_orig<HC, false>(h, hrow, gain, wadd, injw, sc, Nf, inj, irow, n, eps);
}

// ---- split part 1: grid (rows, k), blockDim = HC * (256 / k). Warp sums only.
template <int HC, int K>
__global__ __launch_bounds__(HC * (256 / K))
void hc_split_stats(const uint16_t* __restrict__ h, long long hrow, const float* __restrict__ gain,
                    const uint16_t* __restrict__ injw, float* __restrict__ wsum, int n) {
    constexpr int TPW = 256 / K;           // threads per stream in a block
    constexpr int KW = 8 / K;              // warps per stream per block
    const int m = blockIdx.x, b = blockIdx.y;
    const int tid = threadIdx.x, c = tid / TPW, v_local = tid - c * TPW;
    const int v = b * TPW + v_local;       // global chunk index in this stream
    const int lane = v_local & 31;
    const int HN = HC * n, nch = n / 8;
    if (v >= nch) return;
    const uint16_t* hr = h + (long long)m * hrow + (long long)c * n;
    const uint4 hv = *(const uint4*)(hr + v * 8);
    float ss = 0.0f;
    const uint32_t d[4] = { hv.x, hv.y, hv.z, hv.w };
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float a = bf16_to_f32((uint16_t)d[e]), bb = bf16_to_f32((uint16_t)(d[e] >> 16));
        ss += a * a;
        ss += bb * bb;
    }
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) ss += __shfl_xor(ss, mask);
    if (lane == 0) wsum[((long long)m * HC + c) * 8 + b * KW + (v_local >> 5)] = ss;
}

// ---- split part 2: grid (rows), blockDim = HC*256. Sum the 8 warp slots in order, then emit Nf/inj.
template <int HC>
__global__ __launch_bounds__(HC * 256)
void hc_split_norm(const uint16_t* __restrict__ h, long long hrow, const float* __restrict__ gain,
                   float wadd, const uint16_t* __restrict__ injw, const float* __restrict__ wsum,
                   float* __restrict__ sc, uint16_t* __restrict__ Nf, uint16_t* __restrict__ inj,
                   long long irow, int n, float eps) {
    __shared__ float ired[HC][HC][8];
    const int m = blockIdx.x, tid = threadIdx.x, c = tid >> 8, v = tid & 255;
    const int lane = tid & 31, wv = v >> 5;
    const int HN = HC * n, nch = n / 8;
    float t = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) t += wsum[((long long)m * HC + c) * 8 + i];
    const float sm = 1.0f / sqrtf(t / (float)n + eps);
    if (v == 0) sc[m * kHcfMaxHc + c] = sm;
    const uint16_t* hr = h + (long long)m * hrow + (long long)c * n;
    float ip[HC];
#pragma unroll
    for (int cc = 0; cc < HC; ++cc) ip[cc] = 0.0f;
    if (v < nch) {
        const uint4 hv = *(const uint4*)(hr + v * 8);
        const long long k0 = (long long)c * n + v * 8;
        const float4 a0 = *(const float4*)(gain + k0), a1 = *(const float4*)(gain + k0 + 4);
        const uint32_t hw[4] = { hv.x, hv.y, hv.z, hv.w };
        const float gg[8] = { a0.x + wadd, a0.y + wadd, a0.z + wadd, a0.w + wadd,
                              a1.x + wadd, a1.y + wadd, a1.z + wadd, a1.w + wadd };
        float nv[8]; uint32_t ad[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            nv[2 * e]     = hcf_n(hw[e] & 0xffffu, sm, gg[2 * e]);
            nv[2 * e + 1] = hcf_n(hw[e] >> 16, sm, gg[2 * e + 1]);
            ad[e] = hcf_pk16(nv[2 * e], nv[2 * e + 1]);
        }
        *(uint4*)(Nf + (long long)m * HN + k0) = make_uint4(ad[0], ad[1], ad[2], ad[3]);
        if (injw)
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                const uint4 iw = *(const uint4*)(injw + (long long)cc * HN + k0);
                const uint32_t w[4] = { iw.x, iw.y, iw.z, iw.w };
                float u = ip[cc];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    u += nv[2 * e] * bf16_to_f32((uint16_t)w[e]);
                    u += nv[2 * e + 1] * bf16_to_f32((uint16_t)(w[e] >> 16));
                }
                ip[cc] = u;
            }
    }
    if (!inj) return;
#pragma unroll
    for (int cc = 0; cc < HC; ++cc) {
        float u = ip[cc];
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) u += __shfl_xor(u, mask);
        if (lane == 0) ired[cc][c][wv] = u;
    }
    __syncthreads();
    if (tid < HC) {
        float u = 0.0f;
        for (int cs = 0; cs < HC; ++cs)
#pragma unroll
            for (int i = 0; i < 8; ++i) u += ired[tid][cs][i];
        inj[(long long)m * irow + tid] = f32_to_bf16(2.0f * hcf_sigmoid(u * (1.0f / (float)HC)));
    }
}

static uint32_t seed = 123456789u;
static float rndf() { seed = seed * 1664525u + 1013904223u; return ((int)(seed >> 8) % 2000 - 1000) * 0.001f; }

template <class F>
static double time_it(F launch, int reps) {
    hipEvent_t t0, t1; CK(hipEventCreate(&t0)); CK(hipEventCreate(&t1));
    launch(); CK(hipDeviceSynchronize());
    std::vector<double> s;
    for (int r = 0; r < reps; ++r) {
        CK(hipEventRecord(t0));
        for (int i = 0; i < 20; ++i) launch();
        CK(hipEventRecord(t1)); CK(hipEventSynchronize(t1));
        float ms = 0; CK(hipEventElapsedTime(&ms, t0, t1));
        s.push_back(ms * 1000.0 / 20.0);
    }
    std::sort(s.begin(), s.end());
    CK(hipEventDestroy(t0)); CK(hipEventDestroy(t1));
    return s[s.size() / 2];
}

int main() {
    hipDeviceProp_t p{}; CK(hipGetDeviceProperties(&p, 0));
    printf("device : %s   CUs %d\n", p.name, p.multiProcessorCount);
    const int HC = 4, n = 2048, HN = HC * n, rows = 8;
    const long long hrow = HN, irow = HC;
    const float wadd = 1.0f, eps = 1e-6f;

    uint16_t *h, *injw, *Nf_b, *inj_b, *Nf_s, *inj_s;
    float *gain, *sc_b, *sc_s, *wsum;
    CK(hipMalloc(&h, (size_t)rows * HN * 2)); CK(hipMalloc(&gain, (size_t)HN * 4));
    CK(hipMalloc(&injw, (size_t)HN * 2)); CK(hipMalloc(&wsum, (size_t)rows * HC * 8 * 4));
    CK(hipMalloc(&sc_b, rows * 4 * 4)); CK(hipMalloc(&sc_s, rows * 4 * 4));
    CK(hipMalloc(&Nf_b, (size_t)rows * HN * 2)); CK(hipMalloc(&Nf_s, (size_t)rows * HN * 2));
    CK(hipMalloc(&inj_b, rows * HC * 2)); CK(hipMalloc(&inj_s, rows * HC * 2));

    std::vector<uint16_t> hh((size_t)rows * HN), iw((size_t)HN);
    std::vector<float> gg((size_t)HN);
    for (auto& v : hh) { float f = rndf(); v = (uint16_t)(__builtin_bit_cast(uint32_t, f) >> 16); }
    for (auto& v : iw) { float f = rndf(); v = (uint16_t)(__builtin_bit_cast(uint32_t, f) >> 16); }
    for (auto& v : gg) v = rndf();
    CK(hipMemcpy(h, hh.data(), hh.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(injw, iw.data(), iw.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(gain, gg.data(), gg.size() * 4, hipMemcpyHostToDevice));

    auto launch_base = [&]() {
        hc_base_kernel<HC><<<dim3(rows), HC * 256>>>(h, hrow, gain, wadd, injw, sc_b, Nf_b, inj_b, irow, n, eps);
    };
    auto launch_split = [&](int k) {
        if (k == 1) hc_split_stats<HC, 1><<<dim3(rows, 1), HC * 256>>>(h, hrow, gain, injw, wsum, n);
        if (k == 2) hc_split_stats<HC, 2><<<dim3(rows, 2), HC * 128>>>(h, hrow, gain, injw, wsum, n);
        if (k == 4) hc_split_stats<HC, 4><<<dim3(rows, 4), HC * 64>>>(h, hrow, gain, injw, wsum, n);
        if (k == 8) hc_split_stats<HC, 8><<<dim3(rows, 8), HC * 32>>>(h, hrow, gain, injw, wsum, n);
        hc_split_norm<HC><<<dim3(rows), HC * 256>>>(h, hrow, gain, wadd, injw, wsum, sc_s, Nf_s, inj_s, irow, n, eps);
    };

    // correctness: split (each k) vs base, bitwise
    launch_base(); CK(hipDeviceSynchronize());
    std::vector<uint16_t> Nb((size_t)rows * HN), Nb2((size_t)rows * HN), Ns((size_t)rows * HN);
    std::vector<uint16_t> ib(rows * HC), is(rows * HC);
    std::vector<float> sb(rows * 4), ss_(rows * 4);
    CK(hipMemcpy(sb.data(), sc_b, sb.size() * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(Nb.data(), Nf_b, Nb.size() * 2, hipMemcpyDeviceToHost));
    CK(hipMemcpy(ib.data(), inj_b, ib.size() * 2, hipMemcpyDeviceToHost));
    for (int k : {1, 2, 4, 8}) {
        launch_split(k); CK(hipDeviceSynchronize());
        CK(hipMemcpy(ss_.data(), sc_s, ss_.size() * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(Ns.data(), Nf_s, Ns.size() * 2, hipMemcpyDeviceToHost));
        CK(hipMemcpy(is.data(), inj_s, is.size() * 2, hipMemcpyDeviceToHost));
        int nbad = 0, nbadf = 0, nbadi = 0;
        for (size_t i = 0; i < sb.size(); ++i) nbadf += (std::memcmp(&sb[i], &ss_[i], 4) != 0);
        for (size_t i = 0; i < Nb.size(); ++i) nbad += (Nb[i] != Ns[i]);
        for (size_t i = 0; i < ib.size(); ++i) nbadi += (ib[i] != is[i]);
        printf("correctness k=%d : sc diff %d, Nf diff %d, inj diff %d\n", k, nbadf, nbad, nbadi);
    }
    (void)Nb2;

    printf("\nrows=%d n=%d HC=%d wadd=%.1f eps=%g  (20 launches/event sample, 7 samples, median)\n", rows, n, HC, wadd, eps);
    printf("%-28s %12s\n", "variant", "us/launch");
    double usb = time_it(launch_base, 7);
    printf("%-28s %12.2f\n", "base (grid=rows, 1024thr)", usb);
    for (int k : {1, 2, 4, 8}) {
        double us = time_it([&] { launch_split(k); }, 7);
        printf("%-28s %12.2f   (%.2fx)\n", k == 1 ? "split k=1 (2 launches)" : (std::string("split k=") + std::to_string(k)).c_str(), us, usb / us);
    }
    // order effect check: base again at end
    printf("%-28s %12.2f\n", "base (again at end)", time_it(launch_base, 7));
    return 0;
}
