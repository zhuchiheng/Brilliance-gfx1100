// anyorder_probe2.cpp — does hipExtAnyOrderLaunch actually run slowk/fastk
// out of order on Windows, or did a kernel silently fail to execute?
//
// Supersedes anyorder_probe.cpp for any conclusion about the flag: the old
// probe starts busy at -1 and poisons seen with 0xFF (-1), so a fastk that
// reads busy before slowk's first store is indistinguishable from a fastk
// that never ran. This version counts each kernel's execution separately and
// uses distinct sentinels.
//
// Clock-free design (gfx1100 has no s_memrealtime):
//   slowk: ran[0] += 1, *busy = 1, bounded spin, *spin = acc, *busy = 0.
//   fastk: ran[1] += 1, *seen = atomicRead(busy).
// Launch slowk then fastk on the SAME (default) stream; both kernels are
// bounded, so a broken flag can only produce a wrong order, never a hang.
//
// Branches per rep:
//   0 normal            hipLaunchKernel for both
//   1 ext(flag=0)       hipExtLaunchKernel for both, flags=0
//   2 ext(anyorder)     hipExtLaunchKernel for both, hipExtAnyOrderLaunch
//
// Interpretation (slow_ran/fast_ran are per-kernel execution counts):
//   slow_ran=0 or fast_ran=0                 a launch did not execute
//   both ran, seen=1                         overlap: fast saw slow's busy=1
//   both ran, seen=0                         serial: fast started after slow finished
//   both ran, seen=-7                        fast ran before slow's first store
//   both ran, seen=0x7F7F7F7F               fast ran but did not write seen
//
// Build with the pip rocm-sdk 10.2.0 clang (hipcc.exe is pinned to stale 6.4
// headers). SITEPKG = ...\.toolchain\rocm-venv\Lib\site-packages:
//   clang.exe --offload-arch=gfx1100 -x hip -O2 --driver-mode=g++ -fuse-ld=lld ^
//     -isystem %SITEPKG%\_rocm_sdk_core\include ^
//     -isystem %SITEPKG%\_rocm_sdk_devel\include ^
//     --rocm-device-lib-path=%SITEPKG%\_rocm_sdk_core\lib\llvm\amdgcn\bitcode ^
//     -L%SITEPKG%\_rocm_sdk_core\lib -lamdhip64 anyorder_probe2.cpp -o anyorder_probe2.exe
// Run against another runtime by dropping its amdhip64_7.dll next to the exe.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

extern "C" __global__ void slowk(int* busy, long long* spin, long long iters, int* ran) {
    if (threadIdx.x == 0) atomicAdd(&ran[0], 1);
    atomicExch(busy, 1);
    long long acc = 0;
    for (long long i = 0; i < iters; ++i) {
        acc += (i ^ (acc >> 7));
        if ((acc & 0xFFFF) == 0xDEAD) atomicAdd(ran, 0);  // keep loop at -O2
    }
    *spin = acc;
    atomicExch(busy, 0);
}

extern "C" __global__ void fastk(int* busy, int* seen, int* ran) {
    if (threadIdx.x == 0) atomicAdd(&ran[1], 1);
    int s = atomicAdd(busy, 0);
    *seen = s;
}

int main(int argc, char** argv) {
    long long iters = (argc > 1) ? atoll(argv[1]) : 10000000LL;
    int reps = (argc > 2) ? atoi(argv[2]) : 1;
    const int BUSY0 = -7;
    const unsigned POISON = 0x7F7F7F7Fu;

    int ver = 0;
    hipRuntimeGetVersion(&ver);
    printf("hipRuntimeGetVersion=%d iters=%lld\n", ver, iters);
    if (hipSetDevice(0) != hipSuccess) { printf("setDevice failed\n"); return 1; }

    int *d_busy, *d_seen, *d_ran;
    long long* d_spin;
    hipMalloc((void**)&d_busy, 4);
    hipMalloc((void**)&d_seen, 4);
    hipMalloc((void**)&d_ran, 8);
    hipMalloc((void**)&d_spin, 8);

    for (int r = 0; r < reps; ++r) {
        for (int mode = 0; mode < 3; ++mode) {
            int hb = BUSY0, hseen = (int)POISON;
            int hran[2] = {0, 0};
            hipMemcpy(d_busy, &hb, 4, hipMemcpyHostToDevice);
            hipMemcpy(d_seen, &hseen, 4, hipMemcpyHostToDevice);
            hipMemcpy(d_ran, hran, 8, hipMemcpyHostToDevice);
            void* sargs[] = { &d_busy, &d_spin, &iters, &d_ran };
            void* fargs[] = { &d_busy, &d_seen, &d_ran };
            int e;
            if (mode == 0) {
                e = (int)hipLaunchKernel(slowk, dim3(1), dim3(32), sargs, 0, (hipStream_t)0);
                e |= (int)hipLaunchKernel(fastk, dim3(1), dim3(32), fargs, 0, (hipStream_t)0);
            } else if (mode == 1) {
                e = (int)hipExtLaunchKernel((const void*)slowk, dim3(1), dim3(32), sargs, 0,
                                            (hipStream_t)0, nullptr, nullptr, 0);
                e |= (int)hipExtLaunchKernel((const void*)fastk, dim3(1), dim3(32), fargs, 0,
                                             (hipStream_t)0, nullptr, nullptr, 0);
            } else {
                e = (int)hipExtLaunchKernel((const void*)slowk, dim3(1), dim3(32), sargs, 0,
                                            (hipStream_t)0, nullptr, nullptr, hipExtAnyOrderLaunch);
                e |= (int)hipExtLaunchKernel((const void*)fastk, dim3(1), dim3(32), fargs, 0,
                                             (hipStream_t)0, nullptr, nullptr, hipExtAnyOrderLaunch);
            }
            hipDeviceSynchronize();
            hipMemcpy(&hb, d_busy, 4, hipMemcpyDeviceToHost);
            hipMemcpy(&hseen, d_seen, 4, hipMemcpyDeviceToHost);
            hipMemcpy(hran, d_ran, 8, hipMemcpyDeviceToHost);
            const char* n = mode == 0 ? "normal" : mode == 1 ? "ext(flag=0)" : "ext(anyorder)";
            const char* verdict;
            if (hran[0] != 1 || hran[1] != 1)
                verdict = hran[0] == 0 && hran[1] == 0 ? "NEITHER KERNEL RAN"
                                                       : "NOT BOTH KERNELS RAN EXACTLY ONCE";
            else if (hseen == 1) verdict = "overlap (fast saw busy=1)";
            else if (hseen == 0) verdict = "serial (fast saw slowk done)";
            else if (hseen == BUSY0) verdict = "both ran; fast was before slowk's first store";
            else if ((unsigned)hseen == POISON) verdict = "both ran; fastk did not write seen";
            else verdict = "other";
            printf("rep %d %-13s err=%d slow_ran=%d fast_ran=%d busy=%d seen=%d(0x%08X) => %s\n",
                   r, n, e, hran[0], hran[1], hb, hseen, (unsigned)hseen, verdict);
        }
    }
    return 0;
}
