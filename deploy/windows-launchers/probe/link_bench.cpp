// USB4 link bandwidth, measured three ways: pinned H2D, pinned D2H, and pageable both ways.
// The figure this repo quotes (3.85 GB/s) comes from an earlier run; this re-derives it on the
// same card so a later comparison rests on a number measured here, not inherited.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <chrono>
#include <cstring>
#include <vector>

#define CHECK(x) do { hipError_t e_=(x); if(e_!=hipSuccess){printf("HIP %d: %s\n",(int)e_,hipGetErrorString(e_));return 1;} } while(0)

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Copy `bytes` pinned->device `reps` times, each timed on the host clock around a device sync.
static double timed_transfer(void* dst, const void* src, size_t bytes, int reps, bool h2d) {
    // One untimed pass to fault pages in and warm the driver path.
    CHECK(h2d ? hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice)
              : hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost));
    CHECK(hipDeviceSynchronize());

    const double t0 = now_s();
    for (int i = 0; i < reps; ++i)
        CHECK(h2d ? hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice)
                  : hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost));
    CHECK(hipDeviceSynchronize());
    const double t1 = now_s();
    return (t1 - t0) / reps;
}

int main() {
    hipDeviceProp_t p;
    CHECK(hipGetDeviceProperties(&p, 0));
    printf("device: %s (%s), %.1f GiB\n\n", p.name, p.gcnArchName, p.totalGlobalMem / 1073741824.0);

    const size_t kSizes[] = { 16u << 20, 64u << 20, 256u << 20, 512u << 20 };
    const size_t kMax = 512u << 20;

    void* d = nullptr;
    CHECK(hipMalloc(&d, kMax));

    void* pin = nullptr;
    CHECK(hipHostMalloc(&pin, kMax, hipHostMallocMapped));
    void* pageable = malloc(kMax);   // plain malloc: pageable
    memset(pin, 1, kMax);
    memset(pageable, 1, kMax);

    printf("%-10s %8s %10s %10s   %10s %10s\n",
           "size", "reps", "pin H2D", "pin D2H", "page H2D", "page D2H");
    printf("%-10s %8s %10s %10s   %10s %10s\n",
           "", "", "GB/s", "GB/s", "GB/s", "GB/s");

    for (size_t sz : kSizes) {
        const int reps = (int)((1u << 30) / sz);   // about a GiB through the link per measurement
        const int r = reps < 4 ? 4 : reps;

        const double h2d_pin = timed_transfer(d, pin, sz, r, true);
        const double d2h_pin = timed_transfer(d, pin, sz, r, false);
        const double h2d_pg  = timed_transfer(d, pageable, sz, r, true);
        const double d2h_pg  = timed_transfer(d, pageable, sz, r, false);

        const double gb = 1e-9;
        printf("%7zuMiB %8d %10.2f %10.2f   %10.2f %10.2f\n",
               sz >> 20, r, sz / h2d_pin * gb, sz / d2h_pin * gb, sz / h2d_pg * gb, sz / d2h_pg * gb);
    }

    // The largest size is closest to sustained streaming; report it as the headline.
    const size_t sz = kMax;
    const int r = 8;
    const double h2d = sz / timed_transfer(d, pin, sz, r, true) * 1e-9;
    const double d2h = sz / timed_transfer(d, pin, sz, r, false) * 1e-9;
    printf("\nheadline (512 MiB, 8 reps, pinned): H2D %.2f GB/s, D2H %.2f GB/s\n", h2d, d2h);

    hipHostFree(pin);
    free(pageable);
    hipFree(d);
    return 0;
}
