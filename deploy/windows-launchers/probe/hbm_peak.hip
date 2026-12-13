// hbm_peak.cpp -- what does this card's HBM actually deliver, for a read-only kernel?
//
// The question this answers: the engine's int8 GEMM shapes all sit at 60-190 GB/s on an 8K decode,
// against a 960 GB/s spec. Is that a kernel that is leaving bandwidth on the table, or is the
// achievable figure simply lower than the spec?
//
// Two things decide it, and neither is the spec sheet:
//   - a pure streaming read of a buffer far larger than L2, with enough threads to saturate, which
//     is the best any kernel can do;
//   - the same read at the sizes the engine actually touches, so the answer is comparable rather
//     than aspirational.
//
// Reports GB/s for buffer sizes from 1 MiB (inside L2) to 1 GiB (far outside it), at several
// thread counts. If the large sizes plateau well under 960, that plateau is the card's real
// streaming bandwidth and the GEMM figures should be read against it, not against the spec.

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("HIP error %d at line %d: %s\n", (int)e_, __LINE__, hipGetErrorString(e_)); \
    return 1; } } while (0)

// One thread reads 16 bytes a stride, accumulates into a register the compiler cannot drop, and
// writes one value per block so the loads are not dead code. No shared memory, no barriers: this is
// the memory system and nothing else.
__global__ void stream_read(const uint4* __restrict__ src, size_t n4, uint4* __restrict__ sink) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    uint4 acc = make_uint4(0, 0, 0, 0);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        const uint4 v = src[i];
        acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    const unsigned any = acc.x | acc.y | acc.z | acc.w;
    if (any == 0xFFFFFFFFu) sink[blockIdx.x] = acc;   // never true; keeps the loop alive
}

int main() {
    hipDeviceProp_t p{};
    CHECK(hipGetDeviceProperties(&p, 0));
    printf("device : %s\n", p.name);
    printf("CUs    : %d   clock %.0f MHz\n", p.multiProcessorCount, p.clockRate / 1000.0);
    printf("L2     : %.1f MiB\n", p.l2CacheSize / 1048576.0);
    printf("memory : %.1f GiB at %.0f MHz (bus %d bit)\n",
           p.totalGlobalMem / 1073741824.0, p.memoryClockRate / 1000.0, p.memoryBusWidth);
    const double spec = 2.0 * (p.memoryClockRate * 1000.0) * (p.memoryBusWidth / 8.0) / 1e9;
    printf("spec   : %.0f GB/s from clock x bus width\n", spec);

    const size_t max_bytes = 1024ull * 1024 * 1024;      // 1 GiB
    uint4* buf = nullptr;
    CHECK(hipMalloc(&buf, max_bytes));
    CHECK(hipMemset(buf, 0x5A, max_bytes));
    uint4* sink = nullptr;
    CHECK(hipMalloc(&sink, 65536 * sizeof(uint4)));

    printf("\n=== streaming read, GB/s\n");
    printf("%-10s", "size");
    for (int blocks : {96, 192, 384, 768, 1536, 3072, 6144, 12288, 24576}) printf("%12s", (std::to_string(blocks) + " blk").c_str());
    printf("\n");

    hipEvent_t t0, t1;
    CHECK(hipEventCreate(&t0));
    CHECK(hipEventCreate(&t1));

    for (size_t mb : {256, 1024}) {
        const size_t bytes = mb * 1024 * 1024;
        if (bytes > max_bytes) continue;
        const size_t n4 = bytes / sizeof(uint4);
        printf("%-10s", (std::to_string(mb) + "M").c_str());
        for (int blocks : {96, 192, 384, 768, 1536, 3072, 6144, 12288, 24576}) {
            stream_read<<<blocks, 256>>>(buf, n4, sink);   // warm
            CHECK(hipDeviceSynchronize());
            CHECK(hipEventRecord(t0));
            for (int rep = 0; rep < 3; ++rep) stream_read<<<blocks, 256>>>(buf, n4, sink);
            CHECK(hipEventRecord(t1));
            CHECK(hipEventSynchronize(t1));
            float ms = 0;
            CHECK(hipEventElapsedTime(&ms, t0, t1));
            const double gbs = (double)bytes * 3.0 / (ms * 1e-3) / 1e9;
            printf("%12.0f", gbs);
        }
        printf("\n");
    }

    printf("\n=== reference\n");
    printf("  spec from clock x bus            %.0f GB/s\n", spec);
    printf("  engine's int8 GEMM, 8K decode    60-190 GB/s\n");
    printf("  engine's link (USB4, from README) 3.85 GB/s\n");

    hipFree(buf);
    hipFree(sink);
    hipEventDestroy(t0);
    hipEventDestroy(t1);
    return 0;
}
