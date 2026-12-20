// probe_common_smoke.cpp -- the .cpp path: ten of the sixteen .cpp probes in this directory carry
// __global__ kernels (hipcc compiles .cpp in HIP mode), so probe_common.h must work there too.
// Build: . .\win\env.ps1; hipcc --offload-arch=gfx1100 -O2 probe_common_smoke.cpp -o probe_common_smoke.exe
// Run:   .\probe_common_smoke.exe   (seconds; proves raw_read + report from a .cpp translation unit)
#include "probe_common.h"

int main() {
    probe::device_line();
    const size_t bytes = 512ull * 1000 * 1000;
    uint4* buf = nullptr;
    unsigned* scratch = nullptr;
    CK(hipMalloc(&buf, bytes));
    CK(hipMalloc(&scratch, sizeof(unsigned)));
    CK(hipMemset(buf, 0x3C, bytes));       // one value is enough for a smoke
    probe::raw_read(buf, bytes, scratch);  // prints the RESULT ceiling line
    CK(hipFree(buf));
    CK(hipFree(scratch));
    std::printf("probe_common_smoke: OK\n");
    return 0;
}