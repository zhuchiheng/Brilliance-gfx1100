// launch_floor.cpp -- what ANY kernel launch costs on this backend, measured the way the
// engine issues launches: back to back on one stream, device timestamps around the batch.
//
// If an empty kernel also costs ~8-9 us, then the int8 GEMV's fixed per-call cost is the
// backend's launch path and no kernel-side change can remove it; the only lever left is
// fewer launches. If the empty kernel is much cheaper, the cost is inside the GEMV.
//
// Pure ASCII.

#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
#include <algorithm>

__global__ void empty_kernel(int* p) { if (p) *p = 1; }

// a kernel with the GEMV's block shape but no work
__global__ __launch_bounds__(512) void shape_only(int* p, int M, int K) {
    if (p && threadIdx.x == 1024) *p = M + K;
}

// The GEMV declares M*K bytes of dynamic LDS. A block's LDS request is what the scheduler has
// to honour before it can place the block, so this variant asks for the same sizes the int8
// GEMV asks for and does nothing else.
__global__ __launch_bounds__(512) void lds_only(int* p) {
    extern __shared__ int s[];
    if (p && threadIdx.x == 1024) *p = s[0];
}

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) {                        \
    std::printf("HIP error %d at line %d: %s\n", (int)e_, __LINE__, hipGetErrorString(e_)); \
    return 1; } } while (0)

int main() {
    CHECK(hipInit(0));
    hipDeviceProp_t prop{};
    CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("device: %s (%s), %d CU\n\n", prop.name, prop.gcnArchName,
                prop.multiProcessorCount);

    int* d = nullptr;
    CHECK(hipMalloc(&d, 8));
    CHECK(hipMemset(d, 0, 8));

    struct Case { const char* name; int grid; int block; };
    const Case cases[] = {
        {"empty 1 block x 32", 1, 32},
        {"empty 16 blocks x 32", 16, 32},
        {"empty 128 blocks x 128", 128, 128},
        {"empty 512 blocks x 256", 512, 256},
        {"shape_only 16 x 512", 16, 512},
        {"shape_only 128 x 128", 128, 128},
        {"lds 1 block, 4 KiB", 1, 256},
        {"lds 1 block, 16 KiB", 1, 256},
        {"lds 1 block, 32 KiB", 1, 256},
        {"lds 1 block, 48 KiB", 1, 256},
    };
    const int ldsBytes[] = {0, 0, 0, 0, 0, 0, 4096, 16384, 32768, 49152};

    std::printf("%-26s %10s %10s\n", "case", "us/launch", "rel to 1x32");
    double base = 0.0;
    int ci = 0;
    for (const Case& c : cases) {
        const int smem = ldsBytes[ci++];
        auto launch = [&]() {
            if (smem > 0) lds_only<<<c.grid, c.block, smem>>>(d);
            else empty_kernel<<<c.grid, c.block>>>(d);
        };
        for (int i = 0; i < 32; ++i) launch();
        CHECK(hipDeviceSynchronize());

        std::vector<double> got;
        for (int rep = 0; rep < 7; ++rep) {
            int n = 64;
            hipEvent_t e0, e1;
            CHECK(hipEventCreate(&e0));
            CHECK(hipEventCreate(&e1));
            CHECK(hipEventRecord(e0, nullptr));
            for (int i = 0; i < n; ++i) launch();
            CHECK(hipEventRecord(e1, nullptr));
            CHECK(hipEventSynchronize(e1));
            float ms = 0.f;
            CHECK(hipEventElapsedTime(&ms, e0, e1));
            (void)hipEventDestroy(e0);
            (void)hipEventDestroy(e1);
            if (ms > 0.f) {
                got.push_back(ms * 1000.0 / n);
                int nn = (int)(n * (1.0f / (ms > 0.1f ? ms : 0.1f)));
                n = nn > 64 ? nn : 64;
                if (n > 20000) n = 20000;
            }
        }
        std::sort(got.begin(), got.end());
        const double us = got.empty() ? 0.0 : got[got.size() / 2];
        if (base <= 0.0) base = us;
        std::printf("%-26s %10.2f %10.2fx\n", c.name, us, base > 0 ? us / base : 0.0);
    }
    (void)hipFree(d);
    return 0;
}
