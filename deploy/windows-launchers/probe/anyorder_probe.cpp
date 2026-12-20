// NOTE (2026-12-20, sec 290): kept for the T117/T118 history. Its sentinels are
// ambiguous — h_busy starts at -1 and the seen poison 0xFF is also -1 — so
// "seen=-1" cannot distinguish "fast ran before slowk's first store" from
// "fast never ran". Use anyorder_probe2.cpp (per-kernel ran counters and
// distinct sentinels) for any conclusion about the flag.
//
// anyorder_probe.cpp — does hipExtAnyOrderLaunch actually reorder same-stream
// kernels on Windows (driver 32.0.32029, HIP runtime 3686 / ROCm72-portable 3679)?
//
// Clock-free design (s_memrealtime does not exist on gfx1100):
//   slowk: sets *busy=1, spins a bounded iteration loop, sets *busy=0.
//   fastk: reads busy (atomic, L2-coherent) into *seen.
// Launch slow then fast on the SAME (default) stream:
//   serial execution     -> fast starts only after slow finished -> seen = 0
//   reordered/overlapped -> fast starts while slow still spinning -> seen = 1
// Both kernels are bounded and share no unbounded waits -> cannot hang the GPU.
//
// Built with the pip rocm-sdk 10.2.0 clang; run against either runtime by
// dropping the chosen amdhip64_7.dll next to the exe.

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

extern "C" __global__ void slowk(int* busy, long long* spin, long long iters) {
    atomicExch(busy, 1);
    long long acc = 0;
    for (long long i = 0; i < iters; ++i) {
        acc += (i ^ (acc >> 7));
        // conditional side effect keeps -O2 from deleting the loop
        if ((acc & 0xFFFF) == 0xDEAD) atomicAdd(busy, 0);
    }
    *spin = acc;
    atomicExch(busy, 0);
}

extern "C" __global__ void fastk(int* busy, int* seen) {
    int s = atomicAdd(busy, 0);  // device-scope read, L2-coherent
    *seen = s;
}

int main(int argc, char** argv) {
    long long iters = (argc > 1) ? atoll(argv[1]) : 80000000LL;  // ~0.3-1 s
    int reps = (argc > 2) ? atoi(argv[2]) : 3;

    if (hipSetDevice(0) != hipSuccess) { printf("setDevice failed\n"); return 1; }

    int *d_busy, *d_seen;
    long long* d_spin;
    hipMalloc((void**)&d_busy, 4);
    hipMalloc((void**)&d_seen, 4);
    hipMalloc((void**)&d_spin, 8);

    int h_busy, h_seen;
    printf("iters=%lld\n", iters);
    for (int r = 0; r < reps; ++r) {
        // --- baseline: normal launches ---
        h_busy = -1;
        hipMemcpy(d_busy, &h_busy, 4, hipMemcpyHostToDevice);
        hipMemset(d_seen, 0xFF, 4);  // poison
        void* sargs[] = { &d_busy, &d_spin, &iters };
        void* fargs[] = { &d_busy, &d_seen };
        int e0 = (int)hipLaunchKernel(slowk, dim3(1), dim3(32), sargs, 0, (hipStream_t)0);
        e0 |= (int)hipLaunchKernel(fastk, dim3(1), dim3(32), fargs, 0, (hipStream_t)0);
        hipDeviceSynchronize();
        hipMemcpy(&h_seen, d_seen, 4, hipMemcpyDeviceToHost);
        printf("[rep %d] normal   err=%d  fast saw busy=%d  => %s\n", r, (int)e0, h_seen,
               h_seen == 0 ? "serial (expected)" : "OVERLAP?!");

        // --- any-order marked launches ---
        h_busy = -1;
        hipMemcpy(d_busy, &h_busy, 4, hipMemcpyHostToDevice);
        hipMemset(d_seen, 0xFF, 4);
        int e1 = (int)hipExtLaunchKernel((const void*)slowk, dim3(1), dim3(32), sargs, 0,
                                           (hipStream_t)0, nullptr, nullptr, hipExtAnyOrderLaunch);
        e1 |= (int)hipExtLaunchKernel((const void*)fastk, dim3(1), dim3(32), fargs, 0,
                                 (hipStream_t)0, nullptr, nullptr, hipExtAnyOrderLaunch);
        hipDeviceSynchronize();
        hipMemcpy(&h_seen, d_seen, 4, hipMemcpyDeviceToHost);
        printf("[rep %d] anyorder err=%d  fast saw busy=%d  => %s\n", r, (int)e1, h_seen,
               h_seen == 1 ? "REORDERED (flag honored: kernels overlapped)"
                           : "SERIAL (flag ignored)");
    }
    hipFree(d_busy); hipFree(d_seen); hipFree(d_spin);
    return 0;
}
