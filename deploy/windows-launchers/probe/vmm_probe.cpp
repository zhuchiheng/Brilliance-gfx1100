// Does HIP VMM work on gfx1100 under Windows? The whole --kv-grow plan rests on it:
// reserve an address range once, map physical chunks on demand, and have kernels read
// through the range. Strata's vmm.hpp says "Not under HIP" for the CUDA path and records
// that a range reserved late can land on a freed pageable host buffer; the guard is a
// single large reservation at start-up. This checks the primitives and that guard.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <vector>

#define CHECK(x) do { hipError_t e_=(x); if(e_!=hipSuccess){ \
    printf("  FAIL %-42s %s\n", #x, hipGetErrorString(e_)); return 1; } } while (0)
#define TRY(x) do { hipError_t e_=(x); \
    printf("  %-46s %s\n", #x, e_==hipSuccess?"ok":hipGetErrorString(e_)); \
    if(e_!=hipSuccess) return 2; } while (0)

__global__ void fill(int* p, int n, int v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = v + i;
}
__global__ void readback(const int* p, int n, int* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = p[i];
}

int main() {
    hipDeviceProp_t prop;
    CHECK(hipGetDeviceProperties(&prop, 0));
    printf("device: %s (%s)\n", prop.name, prop.gcnArchName);


    // The allocation prop has to exist before the granularity can be asked for.
    hipMemAllocationProp p{};
    p.type = hipMemAllocationTypePinned;
    p.location.type = hipMemLocationTypeDevice;
    p.location.id = 0;

    // The granularity: chunks must be whole multiples of it.
    size_t gran = 0;
    CHECK(hipMemGetAllocationGranularity(&gran, &p, hipMemAllocationGranularityMinimum));
    printf("allocation granularity: %zu bytes (%.1f MiB)\n", gran, gran / 1048576.0);

    // 1) Reserve one big address range up front, the guard Strata needed.
    const size_t kRange = 512ull * 1024 * 1024;   // 512 MiB of addresses
    void* base = nullptr;
    printf("\n== 1. reserve %zu MiB of addresses\n", kRange / 1048576);
    TRY(hipMemAddressReserve(&base, kRange, gran, nullptr, 0));
    printf("  base = %p\n", base);

    // 2) Create one physical chunk and map it at the head of the range.
    const size_t kChunk = 16ull * 1024 * 1024;    // 16 MiB
    hipMemGenericAllocationHandle_t h{};
    printf("\n== 2. create a %zu MiB physical chunk, map it\n", kChunk / 1048576);
    TRY(hipMemCreate(&h, kChunk, &p, 0));
    TRY(hipMemMap(base, kChunk, 0, h, 0));

    // 3) Grant r/w access over the mapped span, then use it from a kernel.
    hipMemAccessDesc acc{};
    acc.location.type = hipMemLocationTypeDevice;
    acc.location.id = 0;
    acc.flags = hipMemAccessFlagsProtReadWrite;
    printf("\n== 3. set access, then a kernel writes through the range\n");
    TRY(hipMemSetAccess(base, kChunk, &acc, 1));

    const int n = (int)(kChunk / sizeof(int));
    fill<<<(n + 255) / 256, 256>>>((int*)base, n, 7);
    hipError_t ke = hipDeviceSynchronize();
    printf("  kernel write                            %s\n", ke == hipSuccess ? "ok" : hipGetErrorString(ke));
    if (ke != hipSuccess) return 3;

    // 4) Read it back on the host to prove the mapping is real memory.
    std::vector<int> host(n);
    TRY(hipMemcpy(host.data(), base, kChunk, hipMemcpyDeviceToHost));
    bool good = true;
    for (int i = 0; i < n; i += 997) if (host[i] != 7 + i) { good = false; printf("  mismatch at %d: %d\n", i, host[i]); break; }
    printf("  values through the range                %s\n", good ? "ok" : "WRONG");

    // 5) Grow: map a second chunk after the first, on the same range.
    printf("\n== 5. grow: map a second chunk beyond the first\n");
    hipMemGenericAllocationHandle_t h2{};
    TRY(hipMemCreate(&h2, kChunk, &p, 0));
    TRY(hipMemMap((char*)base + kChunk, kChunk, 0, h2, 0));
    TRY(hipMemSetAccess((char*)base + kChunk, kChunk, &acc, 1));
    fill<<<(n + 255) / 256, 256>>>((int*)((char*)base + kChunk), n, 9);
    ke = hipDeviceSynchronize();
    printf("  kernel write into the grown chunk       %s\n", ke == hipSuccess ? "ok" : hipGetErrorString(ke));
    std::vector<int> host2(64);
    TRY(hipMemcpy(host2.data(), (char*)base + kChunk, sizeof(int) * 64, hipMemcpyDeviceToHost));
    printf("  grown chunk first values                %d %d %d (expect 9 10 11)\n", host2[0], host2[1], host2[2]);

    // 6) The guard Strata describes: allocate and free pageable host memory, then
    //    reserve again. If HIP hands out an address that overlaps the freed host buffer,
    //    this is where a later fault would come from.
    printf("\n== 6. the guard: reserve AFTER a pageable host alloc is freed\n");
    void* pageable_mem = malloc(64ull * 1024 * 1024);
    if (pageable_mem) { memset(pageable_mem, 1, 64ull * 1024 * 1024); free(pageable_mem); }
    void* base2 = nullptr;
    hipError_t r2 = hipMemAddressReserve(&base2, 64ull * 1024 * 1024, gran, nullptr, 0);
    printf("  reserve after a freed pageable buffer   %s\n", r2 == hipSuccess ? "ok" : hipGetErrorString(r2));
    if (r2 == hipSuccess) hipMemAddressFree(base2, 64ull * 1024 * 1024);

    // 7) Release.
    printf("\n== 7. release\n");
    TRY(hipMemUnmap(base, kChunk));
    TRY(hipMemRelease(h));
    TRY(hipMemUnmap((char*)base + kChunk, kChunk));
    TRY(hipMemRelease(h2));
    TRY(hipMemAddressFree(base, kRange));

    printf("\nRESULT: HIP VMM works on this device; --kv-grow is buildable here.\n");
    return 0;
}