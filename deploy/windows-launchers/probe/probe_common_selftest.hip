// probe_common_selftest.hip -- proof that probe_common.h compiles, links and behaves on this box.
// Exercises every part of the header: CK, device_line, time_gpu, report (both variants), raw_read
// (the ceiling), the CPU-reference check (discipline 4: a fast wrong kernel is worth nothing) and
// clk_delta (the 20-bit clock of sec 292).
// Build: . .\win\env.ps1; hipcc --offload-arch=gfx1100 -O2 probe_common_selftest.hip -o probe_common_selftest.exe
// Run:   .\probe_common_selftest.exe   (well under a minute; every line starts with DEVICE/RESULT/CHECK)
#include "probe_common.h"

// A kernel with an exact CPU reference: out[i] = 2*in[i] + 1, in f32.
__global__ void ref_kernel(const float* __restrict__ in, float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = 2.0f * in[i] + 1.0f;
}

// Fills the buffer with position-dependent data, so the read ceiling is not reading a constant.
__global__ void fill_kernel(uint4* __restrict__ p, size_t n, unsigned seed) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += stride) {
        p[i] = make_uint4((unsigned)i + seed, (unsigned)(i >> 16), seed, (unsigned)i ^ 0x5A5A5A5Au);
    }
}

// Times its own body with the device clock and writes the tick count out: proves clk_delta.
__global__ void clk_kernel(unsigned long long* out) {
    const unsigned long long a = probe::clk();
    float acc = 0;
    for (int i = 0; i < 100000; ++i) acc += (float)i;
    out[0] = probe::clk_delta(a, probe::clk());
    out[1] = (unsigned)(acc != 0.0f);
}

int main() {
    probe::device_line();
    int cu = 0;
    CK(hipDeviceGetAttribute(&cu, hipDeviceAttributeMultiprocessorCount, 0));

    // 1. The CPU reference check (discipline 4).
    const int n = 1 << 20;
    std::vector<float> h(n);
    for (int i = 0; i < n; ++i) h[i] = (float)i * 0.5f - 3.0f;
    float *din = nullptr, *dout = nullptr;
    CK(hipMalloc(&din, (size_t)n * sizeof(float)));
    CK(hipMalloc(&dout, (size_t)n * sizeof(float)));
    CK(hipMemcpy(din, h.data(), (size_t)n * sizeof(float), hipMemcpyHostToDevice));
    ref_kernel<<<(n + 255) / 256, 256>>>(din, dout, n);
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(h.data(), dout, (size_t)n * sizeof(float), hipMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) {
        const float want = 2.0f * ((float)i * 0.5f - 3.0f) + 1.0f;
        if (h[i] != want) {
            std::fprintf(stderr, "FAIL ref_kernel: i=%d got %f want %f\n", i, h[i], want);
            return 1;
        }
    }
    std::printf("CHECK ref_kernel: %d elements bitwise equal to the CPU reference\n", n);

    // 2. The clock helper: clk_delta on a bounded loop must advance and stay inside the wrap.
    unsigned long long* dclk = nullptr;
    CK(hipMalloc(&dclk, 2 * sizeof(unsigned long long)));
    clk_kernel<<<1, 32>>>(dclk);
    unsigned long long hclk[2] = {0, 0};
    CK(hipMemcpy(hclk, dclk, 2 * sizeof(unsigned long long), hipMemcpyDeviceToHost));
    if (hclk[0] == 0 || hclk[1] != 1) {
        std::fprintf(stderr, "FAIL clk_delta: %llu ticks\n", hclk[0]);
        return 1;
    }
    std::printf("CHECK clk_delta: 100000 FMAs in %llu ticks (< 2^20 wrap)\n", hclk[0]);

    // 3. time_gpu + report, the time-only variant (bytes = 0).
    probe::report("time_gpu smoke (ref_kernel)", 0,
                  probe::time_gpu([&] { ref_kernel<<<(n + 255) / 256, 256>>>(din, dout, n); }));

    // 4. The raw-read ceiling on 640 MB (discipline 3: >=512 MB, far past any cache), then the same
    //    buffer through time_gpu as an ordinary streaming arm -- report's bytes>0 variant.
    const size_t bytes = 640ull * 1000 * 1000;
    uint4* dbuf = nullptr;
    unsigned* dscratch = nullptr;
    CK(hipMalloc(&dbuf, bytes));
    CK(hipMalloc(&dscratch, sizeof(unsigned)));
    fill_kernel<<<cu * 16, 512>>>(dbuf, bytes / sizeof(uint4), 12345u);
    CK(hipDeviceSynchronize());
    probe::raw_read(dbuf, bytes, dscratch);
    probe::report("selftest stream arm (640 MB)", (double)bytes,
                  probe::time_gpu([&] {
                      probe::raw_read_kernel<<<cu * 16, 512>>>((const uint4*)dbuf, bytes / sizeof(uint4), dscratch);
                  }));

    CK(hipFree(din));
    CK(hipFree(dout));
    CK(hipFree(dclk));
    CK(hipFree(dbuf));
    CK(hipFree(dscratch));
    std::printf("probe_common_selftest: OK\n");
    return 0;
}