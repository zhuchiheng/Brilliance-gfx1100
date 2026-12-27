// probe_common.h -- the few things every probe in this directory needs: error checks, timing GPU
// work with HIP events, one line of output per measurement in a fixed format, and a raw read-speed
// baseline printed next to every streaming benchmark. Ported in shape from Nibbler's
// lab/common/lab.h (docs/probe-results.md sec 301/304): the format is the point, so that results
// from different programs and different days can be compared. The existing 34 probes keep their own
// code; new probes include this header.
#pragma once
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x)                                                                                              \
    do {                                                                                                   \
        hipError_t e_ = (x);                                                                              \
        if (e_ != hipSuccess) {                                                                           \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_));        \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

namespace probe {

struct Timing {
    double best_ms = 0, median_ms = 0;
};

// Runs fn() twice to warm up, then `reps` times, each timed on the GPU between two events of stream s.
template <class F>
Timing time_gpu(F&& fn, int reps = 10, hipStream_t s = nullptr) {
    hipEvent_t a, b;
    CK(hipEventCreate(&a));
    CK(hipEventCreate(&b));
    fn();
    fn();
    CK(hipStreamSynchronize(s));
    std::vector<double> ms;
    for (int r = 0; r < reps; ++r) {
        CK(hipEventRecord(a, s));
        fn();
        CK(hipEventRecord(b, s));
        CK(hipEventSynchronize(b));
        float t = 0;
        CK(hipEventElapsedTime(&t, a, b));
        ms.push_back(t);
    }
    CK(hipEventDestroy(a));
    CK(hipEventDestroy(b));
    std::sort(ms.begin(), ms.end());
    return {ms.front(), ms[ms.size() / 2]};
}

// One measurement, one line. `bytes` is what the kernel had to read from memory per run (0 if not a
// streaming test); GB/s uses 1e9 bytes. Lines start with RESULT so they can be collected with a search.
inline void report(const char* name, double bytes, Timing t) {
    if (bytes > 0)
        std::printf("RESULT %-44s | %8.1f MB | best %8.3f ms | median %8.3f ms | %6.1f GB/s best | %6.1f GB/s median\n",
                    name, bytes / 1e6, t.best_ms, t.median_ms, bytes / t.best_ms / 1e6, bytes / t.median_ms / 1e6);
    else
        std::printf("RESULT %-44s | best %8.3f ms | median %8.3f ms\n", name, t.best_ms, t.median_ms);
    std::fflush(stdout);
}

// The machine's identity, printed once per run: the same binary on a different card, power plan or
// clock reads differently (sec 301: two graphrate runs of the same exe came out 20%+ apart).
// hipDeviceAttributeWarpSize is the wavefront size on AMD (32 on gfx1100).
inline void device_line() {
    hipDeviceProp_t p{};
    CK(hipGetDeviceProperties(&p, 0));
    int wave = 0;
    CK(hipDeviceGetAttribute(&wave, hipDeviceAttributeWarpSize, 0));
    std::printf("DEVICE %s | %d CUs | wave%d | %d MHz\n", p.name, p.multiProcessorCount, wave,
                (int)(p.clockRate / 1000));
}

#if defined(__HIP_PLATFORM_AMD__) && defined(__HIPCC__)
// __HIPCC__ gate: this section is device syntax (__global__, <<<>>>). Plain clang++ builds
// (moe_w4nl pattern: -D__HIP_PLATFORM_AMD__ without offload) cannot compile it, and a probe that
// mixes its own code object with DLL-launched kernels must stay host-only (head_screen_probe).
// The device clock, and the only safe way to take a difference from it. gfx1100's __clock64 is a
// 20-bit counter: it wraps at 2^20 ticks = 431 us at 2431 MHz, and s_memtime / s_memrealtime do not
// exist here (sec 292). clk_delta is wrap-safe for spans shorter than the wrap; longer ones are void.
__device__ __forceinline__ unsigned long long clk() { return __clock64(); }
__device__ __forceinline__ unsigned long long clk_delta(unsigned long long a, unsigned long long b) {
    return ((unsigned long long)b - (unsigned long long)a) & 0xFFFFFull;
}

// The raw read speed of this GPU right now: streams `bytes` at p with 16-byte loads and does nothing
// else. Every streaming benchmark prints this next to its own numbers, as the ceiling it is measured
// against. Read tests want >=512 MB so the buffer does not sit in cache (sec 301). Plain loads
// through __restrict__, the same pattern as hbm_peak.hip's stream_read (the 887 GB/s baseline) --
// HIP has no __ldcs here, and the ceiling must be measured the way the baseline was.
__global__ void raw_read_kernel(const uint4* __restrict__ p, size_t n, unsigned* out) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    unsigned acc = 0;
    for (; i + 3 * stride < n; i += 4 * stride) {
        const uint4 a = p[i], b = p[i + stride], c = p[i + 2 * stride], d = p[i + 3 * stride];
        acc ^= a.x ^ a.w ^ b.y ^ b.z ^ c.x ^ c.z ^ d.y ^ d.w;
    }
    for (; i < n; i += stride) {
        const uint4 a = p[i];
        acc ^= a.x ^ a.w;
    }
    if (acc == 0x9E3779B9u) out[0] = acc;   // keeps the loads alive
}

inline Timing raw_read(const void* dev_ptr, size_t bytes, unsigned* dev_scratch, int reps = 10) {
    int cu = 0;
    CK(hipDeviceGetAttribute(&cu, hipDeviceAttributeMultiprocessorCount, 0));
    Timing t = time_gpu(
        [&] { raw_read_kernel<<<cu * 16, 512>>>((const uint4*)dev_ptr, bytes / sizeof(uint4), dev_scratch); }, reps);
    report("raw read (ceiling)", (double)bytes, t);
    return t;
}
#endif

}   // namespace probe
