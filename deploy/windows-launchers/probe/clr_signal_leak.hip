// clr_signal_leak.hip -- does this ROCm runtime leak device memory on "launch with a start event"?
//
// Modeled after the upstream regression test
//   Unit_hipExtLaunchKernelGGL_StartEvent_NoMemoryGrowth
// (ROCm/rocm-systems PR #18911 / commit 52bde00f): a kernel launched through
// hipExtLaunchKernelGGL with a start (and stop) event, synchronised after every launch,
// cycling over 16 event pairs.  The buggy CLR allocated a new 64-signal batch (~2 MB of
// device memory) every 64 launches; the fixed one stays flat.
//
// Arms:
//   16p     16 event pairs, hipExtLaunchKernelGGL start+stop events (the upstream test arm)
//   1p      same, a single event pair
//   startonly  start event only (stop = nullptr)
//   plain   no events at all: control
//   record  hipEventRecord pair around a plain <<<>>> launch: the pattern launch_floor uses
//
// Pure ASCII.

#include <hip/hip_runtime.h>
#include <hip/hip_ext.h>
#include <windows.h>
#include <psapi.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

__global__ void mKernel(double* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *out = 1.0;
}

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) {                                 \
    std::printf("HIP error %d at line %d: %s\n", (int)e_, __LINE__, hipGetErrorString(e_));       \
    return 1; } } while (0)

static size_t commit_bytes() {
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    if (!GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*)&pmc, sizeof(pmc)))
        return 0;
    return (size_t)pmc.PrivateUsage;
}

int main(int argc, char** argv) {
    const char* mode = argc > 1 ? argv[1] : "16p";
    const int launches = argc > 2 ? std::atoi(argv[2]) : 4096;
    const int warm = argc > 3 ? std::atoi(argv[3]) : 256;

    CHECK(hipInit(0));
    int dev = 0;
    CHECK(hipGetDevice(&dev));
    hipDeviceProp_t prop{};
    CHECK(hipGetDeviceProperties(&prop, dev));
    const char* envsig = std::getenv("DEBUG_CLR_DEV_SIGNALS");
    std::printf("device %s (%s)  mode=%s  launches=%d  warm=%d  DEBUG_CLR_DEV_SIGNALS=%s\n",
                prop.name, prop.gcnArchName, mode, launches, warm, envsig ? envsig : "(unset)");

    hipStream_t stream = nullptr;
    CHECK(hipStreamCreate(&stream));
    double* d_out = nullptr;
    CHECK(hipMalloc(&d_out, sizeof(double)));
    CHECK(hipMemsetAsync(d_out, 0, sizeof(double), stream));

    const int pairs = 16;
    hipEvent_t start[pairs], stop[pairs];
    for (int i = 0; i < pairs; ++i) { start[i] = nullptr; stop[i] = nullptr; }
    const bool use_events = std::strcmp(mode, "plain") != 0;
    const bool both = std::strcmp(mode, "16p") == 0 || std::strcmp(mode, "1p") == 0 ||
                      std::strcmp(mode, "record") == 0;
    if (both) {
        const int n_pairs = std::strcmp(mode, "16p") == 0 ? pairs : 1;
        for (int i = 0; i < n_pairs; ++i) {
            CHECK(hipEventCreate(&start[i]));
            CHECK(hipEventCreate(&stop[i]));
        }
    } else if (std::strcmp(mode, "startonly") == 0) {
        CHECK(hipEventCreate(&start[0]));
    }

    auto launch = [&](int i) -> hipError_t {
        const int p = i % (std::strcmp(mode, "16p") == 0 ? pairs : 1);
        if (std::strcmp(mode, "record") == 0) {
            hipError_t e = hipEventRecord(start[p], stream);
            if (e != hipSuccess) return e;
            mKernel<<<1, 32, 0, stream>>>(d_out);
            e = hipGetLastError();
            if (e != hipSuccess) return e;
            return hipEventRecord(stop[p], stream);
        }
        if (std::strcmp(mode, "plain") == 0) {
            mKernel<<<1, 32, 0, stream>>>(d_out);
            return hipGetLastError();
        }
        if (std::strcmp(mode, "startonly") == 0) {
            hipExtLaunchKernelGGL(mKernel, dim3(1), dim3(32), 0, stream, start[0], nullptr, 0, d_out);
            return hipGetLastError();
        }
        hipExtLaunchKernelGGL(mKernel, dim3(1), dim3(32), 0, stream, start[p], stop[p], 0, d_out);
        return hipGetLastError();
    };

    for (int i = 0; i < warm; ++i) {
        hipError_t e = launch(i);
        if (e != hipSuccess) { std::printf("warm launch %d: %s\n", i, hipGetErrorString(e)); return 1; }
        e = hipStreamSynchronize(stream);
        if (e != hipSuccess) { std::printf("warm sync %d: %s\n", i, hipGetErrorString(e)); return 1; }
    }

    size_t free_before = 0, total = 0;
    CHECK(hipMemGetInfo(&free_before, &total));
    const size_t commit_before = commit_bytes();
    std::printf("after warm: free %zu miB  total %zu miB  commit %zu miB\n",
                free_before >> 20, total >> 20, commit_before >> 20);

    size_t free_prev = free_before;
    const int step = 512;
    for (int done = 0; done < launches; ++done) {
        hipError_t e = launch(done);
        if (e != hipSuccess) { std::printf("launch %d: %s\n", done, hipGetErrorString(e)); return 1; }
        e = hipStreamSynchronize(stream);
        if (e != hipSuccess) { std::printf("sync %d: %s\n", done, hipGetErrorString(e)); return 1; }
        if ((done + 1) % step == 0) {
            size_t f = 0, t = 0;
            CHECK(hipMemGetInfo(&f, &t));
            const long long growth = (long long)free_before - (long long)f;
            std::printf("  after %6d launches: free %zu miB  growth %+lld KiB  (%.1f B/launch)  commit %zu miB\n",
                        done + 1, f >> 20, growth >> 10,
                        (double)growth / (double)(done + 1), commit_bytes() >> 20);
            free_prev = f;
        }
    }
    size_t free_after = 0;
    CHECK(hipMemGetInfo(&free_after, &total));
    const long long growth = (long long)free_before - (long long)free_after;
    const size_t commit_after = commit_bytes();
    std::printf("RESULT mode=%s launches=%d devgrowth_bytes=%lld (%.1f B/launch) hostcommit_growth_bytes=%lld\n",
                mode, launches, growth, (double)growth / (double)launches,
                (long long)commit_after - (long long)commit_before);

    (void)hipFree(d_out);
    if (both) {
        const int n_pairs = std::strcmp(mode, "16p") == 0 ? pairs : 1;
        for (int i = 0; i < n_pairs; ++i) { (void)hipEventDestroy(start[i]); (void)hipEventDestroy(stop[i]); }
    } else if (std::strcmp(mode, "startonly") == 0) {
        (void)hipEventDestroy(start[0]);
    }
    (void)hipStreamDestroy(stream);
    return 0;
}
