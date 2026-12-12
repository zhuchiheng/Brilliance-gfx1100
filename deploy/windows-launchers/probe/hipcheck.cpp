// Minimal HIP sanity check: device, arch, and launch overhead.
#include <hip/hip_runtime.h>
#include <cstdio>

__global__ void add(float* p, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] += 1.0f;
}

int main() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) { printf("no device\n"); return 1; }
    hipDeviceProp_t prop{};
    hipGetDeviceProperties(&prop, dev);
    printf("device : %s\n", prop.name);
    printf("gcnArch: %s  (CUs %d)\n", prop.gcnArchName, prop.multiProcessorCount);

    const int n = 1 << 20;
    float* d = nullptr;
    hipMalloc(&d, n * sizeof(float));
    hipMemset(d, 0, n * sizeof(float));

    hipEvent_t a, b;
    hipEventCreate(&a); hipEventCreate(&b);
    hipEventRecord(a, 0);
    for (int i = 0; i < 100; ++i) add<<<(n + 255) / 256, 256>>>(d, n);
    hipEventRecord(b, 0);
    hipEventSynchronize(b);
    float ms = 0;
    hipEventElapsedTime(&ms, a, b);
    printf("100 launches of 1M-element add: %.3f ms total, %.1f us/launch\n", ms, ms * 10.0f);
    hipFree(d);
    return 0;
}
