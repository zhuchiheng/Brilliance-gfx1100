#include <hip/hip_runtime.h>
#include <cstdio>

template <int VG>
__global__ __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(VG)))
void k(int* p) { if (threadIdx.x == 0) p[blockIdx.x] = 1; }

int main() {
    hipInit(0);
    int* d = nullptr;
    hipError_t e0 = hipMalloc(&d, 768 * 4);
    std::printf("malloc=%d %s\n", (int)e0, hipGetErrorString(e0));
    e0 = hipGetLastError();
    std::printf("after malloc last=%s\n", hipGetErrorString(e0));

    auto run = [&](const char* nm, void (*fn)(int*)) {
        for (int i = 0; i < 3; ++i) {
            fn<<<768, 128>>>(d);
            hipError_t e = hipGetLastError();
            std::printf("%s launch%d -> %d %s\n", nm, i, (int)e, hipGetErrorString(e));
            if (e == hipSuccess) { hipDeviceSynchronize(); break; }
        }
    };
    run("vg=1 ", k<1>);
    run("vg=8 ", k<8>);
    run("vg=12", k<12>);
    return 0;
}