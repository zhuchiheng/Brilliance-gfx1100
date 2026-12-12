// Launch overhead microbenchmark -- the ceiling on what "fewer launches" can buy.
//
// The engine issues 208,925 launches in a 400K prefill and the GPU idles 24.4 s of the 88.8 s step
// waiting for the host between them. Before spending weeks on a persistent-kernel rewrite (the
// monokernel idea) it is worth knowing the actual per-launch cost here: if it is 5 us, 208,925
// launches cost ~1 s and the 24.4 s must come from somewhere else.
//
// Measures: (a) empty kernels back to back, (b) one kernel whose grid does the same loop, so the
// difference is submission, not work.

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <chrono>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("HIP error %d at line %d: %s\n", (int)e_, __LINE__, hipGetErrorString(e_)); \
    return 1; } } while (0)

__global__ void tiny(int* p) {
    if (threadIdx.x == 0 && p) p[blockIdx.x] = blockIdx.x;
}

// The same number of blocks touched, but in one launch: the grid itself is the loop.
__global__ void one_launch(int* p, int reps) {
    for (int i = 0; i < reps; ++i)
        if (threadIdx.x == 0 && p) p[(blockIdx.x + i) & 1023] = i;
}

int main(int argc, char** argv) {
    const int reps = argc > 1 ? atoi(argv[1]) : 2000;
    int* d = nullptr;
    CHECK(hipMalloc(&d, 4096 * sizeof(int)));
    CHECK(hipMemset(d, 0, 4096 * sizeof(int)));

    // warm
    tiny<<<64, 32>>>(d);
    CHECK(hipDeviceSynchronize());

    auto bench = [&](const char* name, auto fire) -> double {
        fire();
        CHECK(hipDeviceSynchronize());
        const auto t0 = std::chrono::steady_clock::now();
        fire();
        CHECK(hipDeviceSynchronize());
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        printf("  %-22s %9.3f ms   %.3f us/launch\n", name, ms, ms * 1000.0 / reps);
        return ms;
    };

    printf("launch overhead probe | %d launches per measurement\n\n", reps);

    const double many = bench("many tiny launches", [&] {
        for (int i = 0; i < reps; ++i) tiny<<<64, 32>>>(d);
    });
    const double one = bench("one launch, looped grid", [&] {
        one_launch<<<64, 32>>>(d, reps);
    });

    printf("\n  submission cost of %d launches = %.3f ms (%.3f us each)\n",
           reps, many - one, (many - one) * 1000.0 / reps);
    printf("  extrapolated to 208,925 launches = %.2f s\n",
           (many - one) / reps * 208925.0 / 1000.0);
    return 0;
}