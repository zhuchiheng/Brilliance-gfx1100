// cu_probe.hip -- what does HIP report as CU count on gfx1100 and how many blocks really run at once?
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <chrono>

__global__ void spin_kernel(unsigned long long* out, int iters) {
    float a = (float)(threadIdx.x & 31) * 0.001f + (float)(blockIdx.x & 7);
    float b = 1.0000001f, c = 0.0000001f;
    for (int i = 0; i < iters; ++i) { a = a * b + c; }
    if (threadIdx.x == 0) out[blockIdx.x] = (unsigned long long)__float_as_uint(a);
}

int main() {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("start\n");
    hipDeviceProp_t p{};
    if (hipGetDeviceProperties(&p, 0) != hipSuccess) { printf("props fail\n"); return 1; }
    int mp = -1, maxthr = -1, wgsize = -1, lds = -1, maxblk = -1;
    hipDeviceGetAttribute(&mp, hipDeviceAttributeMultiprocessorCount, 0);
    hipDeviceGetAttribute(&maxthr, hipDeviceAttributeMaxThreadsPerMultiProcessor, 0);
    hipDeviceGetAttribute(&wgsize, hipDeviceAttributeWarpSize, 0);
    hipDeviceGetAttribute(&lds, hipDeviceAttributeMaxSharedMemoryPerMultiprocessor, 0);
    hipDeviceGetAttribute(&maxblk, hipDeviceAttributeMaxBlocksPerMultiProcessor, 0);
    printf("name=%s  gcn=%s\n", p.name, p.gcnArchName);
    printf("prop.multiProcessorCount=%d  attr.MultiprocessorCount=%d\n", p.multiProcessorCount, mp);
    printf("prop.maxThreadsPerMultiProcessor=%d  attr=%d\n", p.maxThreadsPerMultiProcessor, maxthr);
    printf("prop.warpSize=%d attr=%d  maxBlocksPerMP=%d  ldsPerMP=%d\n", p.warpSize, wgsize, maxblk, lds);
    printf("prop.totalGlobalMem=%.2f GiB  clockRate(kHz)=%d  memoryClockRate(kHz)=%d  busWidth=%d\n",
           (double)p.totalGlobalMem / (1024.0 * 1024.0 * 1024.0), p.clockRate, p.memoryClockRate, p.memoryBusWidth);

    int occ = 0;
    hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ, (const void*)spin_kernel, 1024, 0);
    printf("occupancy(1024 thr, 0 lds) = %d blocks per reported MP\n", occ);
    int occ512 = 0;
    hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ512, (const void*)spin_kernel, 512, 0);
    printf("occupancy(512 thr, 0 lds) = %d blocks per reported MP\n", occ512);

    unsigned long long* out = nullptr;
    printf("before hipMalloc\n");
    hipError_t e = hipMalloc(&out, 1024ULL * sizeof(unsigned long long));
    printf("hipMalloc -> %d\n", (int)e);
    const int nb[] = {48, 96, 120, 144, 168, 192, 204, 216, 240, 288, 384, 576, 768};
    const int cyc = 300000;
    spin_kernel<<<8, 1024>>>(out, cyc);
    hipDeviceSynchronize();
    for (int i = 0; i < (int)(sizeof(nb) / sizeof(nb[0])); ++i) {
        int n = nb[i];
        double best = 1e9;
        for (int rep = 0; rep < 3; ++rep) {
            auto t0 = std::chrono::steady_clock::now();
            spin_kernel<<<n, 1024>>>(out, cyc);
            hipDeviceSynchronize();
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (ms < best) best = ms;
        }
        printf("blocks=%4d (1024 thr)  best-of-3 %8.2f ms\n", n, best);
    }
    hipFree(out);
    return 0;
}
