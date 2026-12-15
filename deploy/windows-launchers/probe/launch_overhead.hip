// launch_overhead.hip -- the fixed cost of launch+sync on this driver, to calibrate dual_stream.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <chrono>
__global__ void nullk(int* p) { if (p) *p = 1; }
int main() {
    hipInit(0);
    int* z = nullptr; hipMalloc(&z, 4);
    for (int reps = 0; reps < 3; ++reps) {
        double acc1 = 0, acc2 = 0, acc3 = 0;
        for (int i = 0; i < 200; ++i) {
            hipDeviceSynchronize();
            auto t0 = std::chrono::steady_clock::now();
            nullk<<<1, 32>>>(z);
            hipDeviceSynchronize();
            auto t1 = std::chrono::steady_clock::now();
            acc1 += std::chrono::duration<double, std::micro>(t1 - t0).count();
            nullk<<<1, 32>>>(z);
            nullk<<<1, 32>>>(z);
            hipDeviceSynchronize();
            auto t2 = std::chrono::steady_clock::now();
            acc2 += std::chrono::duration<double, std::micro>(t2 - t1).count();
            nullk<<<96, 256>>>(nullptr);
            hipStreamSynchronize(0);
            auto t3 = std::chrono::steady_clock::now();
            acc3 += std::chrono::duration<double, std::micro>(t3 - t2).count();
        }
        if (reps == 2) {
            printf("  1 launch + devsync        %6.1f us median-ish (avg)\n", acc1 / 200);
            printf("  2 launches + devsync      %6.1f us\n", acc2 / 200);
            printf("  1 launch(768w) + streamsync %6.1f us\n", acc3 / 200);
        }
    }
    return 0;
}