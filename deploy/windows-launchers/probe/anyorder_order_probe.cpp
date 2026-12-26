// anyorder_order_probe.cpp -- what hipExtAnyOrderLaunch actually guarantees on this box.
//
// Why (docs/probe-results.md sec 291): the engine's "chain" mechanism (libr3d/r3dh_chain.h,
// libr4d/r4d_chain.h) needs exactly one thing -- keep submission order, drop only the
// wait-for-completion. On Windows the only knob that touches the barrier is
// hipExtAnyOrderLaunch, whose contract is "any order" (hip_runtime_api.h:8111), which is
// strictly weaker than what chain needs. sec 283 proved the flag is honored (kernels overlap);
// it said nothing about order or forward progress.
//
// The question that decides whether chain can be ported: a chained consumer spins in its
// prologue waiting for the producer. If the consumer can become resident and fill the CUs
// before the producer is scheduled, the producer never runs and the spin never ends -- a GPU
// hang with no timeout. Case 4 is that experiment, sized to exactly fill the GPU.
//
// Cases (all spins bounded, so no configuration can hang the GPU):
//   0  nb=1  prod-first, plain launch    -- baseline: consumer starts after producer ends
//   1  nb=1  prod-first, anyorder        -- overlap (repeats sec 283)
//   2  nb=N  prod-first, anyorder        -- does the producer still finish? starvation?
//   3  nb=N  cons-first, anyorder        -- many consumers, only some resident
//   4  fill  cons-first, anyorder        -- consumers occupy EVERY CU slot: forward progress?
//   5  fill  prod-first, anyorder        -- the shape chain actually uses
//
// Build: . .\win\env.ps1; hipcc --offload-arch=gfx1100 -O2 anyorder_order_probe.cpp -o ...exe

#include <hip/hip_runtime.h>
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct Ctl {
    int prod_started;   // max over producer blocks that have started
    int prod_done;      // producer blocks finished
    int cons_first;     // latch: 1 once the first consumer block has taken the snapshot
    int snap_started;   // prod_started when the first consumer block ran
    int snap_done;      // prod_done    when the first consumer block ran
    int cons_ran;       // consumer blocks that ran at all
    int cons_seen;      // consumer blocks that saw prod_done == nb
    int cons_timeout;   // consumer blocks that gave up
    int who_first;      // -1 unset, 0 producer's block ran first, 1 consumer's
};

static Ctl* d_ctl = nullptr;

// L2-coherent read of a word another kernel writes.
static __device__ __forceinline__ int ld_agent(const int* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

extern "C" __global__ void k_prod(Ctl* c, long long iters) {
    if (threadIdx.x == 0) {
        atomicCAS(&c->who_first, -1, 0);
        atomicMax(&c->prod_started, (int)blockIdx.x + 1);
    }
    // A dependency chain the compiler cannot fold away, so the block stays resident for a
    // measurable time; the guarded side effect keeps the loop from being optimised out.
    long long acc = (long long)blockIdx.x * 131 + threadIdx.x;
    for (long long i = 0; i < iters; ++i) {
        acc += (i ^ (acc >> 7));
        if ((acc & 0xFFFFF) == 0xDEAD) atomicAdd(&c->prod_done, 0);
    }
    if (threadIdx.x == 0) atomicAdd(&c->prod_done, 1);
}

extern "C" __global__ void k_cons(Ctl* c, int nb, long long cap) {
    if (threadIdx.x == 0) {
        atomicCAS(&c->who_first, -1, 1);
        atomicAdd(&c->cons_ran, 1);
        if (atomicCAS(&c->cons_first, 0, 1) == 0) {
            c->snap_started = ld_agent(&c->prod_started);
            c->snap_done    = ld_agent(&c->prod_done);
        }
        int d = 0;
        long long n = 0;
        while (n < cap) {
            d = ld_agent(&c->prod_done);
            if (d >= nb) break;
            ++n;
        }
        if (d >= nb) atomicAdd(&c->cons_seen, 1);
        else         atomicAdd(&c->cons_timeout, 1);
    }
}

static void die(const char* what, hipError_t e) {
    std::printf("%s failed: %s\n", what, hipGetErrorString(e));
    std::exit(1);
}

static void reset_ctl() {
    Ctl h;
    std::memset(&h, 0, sizeof h);
    h.who_first = -1;
    if (hipMemcpy(d_ctl, &h, sizeof h, hipMemcpyHostToDevice) != hipSuccess)
        die("hipMemcpy(reset)", hipGetLastError());
}

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static void launch_one(bool anyorder, const void* fn, dim3 g, dim3 b, void** args) {
    hipError_t e = anyorder
        ? hipExtLaunchKernel(fn, g, b, args, 0, (hipStream_t)0, nullptr, nullptr,
                             hipExtAnyOrderLaunch)
        : hipLaunchKernel(fn, g, b, args, 0, (hipStream_t)0);
    if (e != hipSuccess) die(anyorder ? "hipExtLaunchKernel" : "hipLaunchKernel", e);
}

static double time_producer(int nb, long long iters) {
    void* pa[] = { &d_ctl, &iters };
    reset_ctl();
    const double t0 = now_ms();
    launch_one(false, (const void*)k_prod, dim3(nb), dim3(256), pa);
    if (hipDeviceSynchronize() != hipSuccess) die("sync(calibrate)", hipGetLastError());
    return now_ms() - t0;
}

struct Case {
    const char* name;
    int prod_blocks;
    int cons_blocks;
    bool anyorder;
    bool consumer_first;
};

static void run_case(const Case& k, long long iters, long long cap, int reps) {
    std::printf("\n-- %s (prod %d blocks, cons %d blocks, %s, %s first)\n", k.name,
                k.prod_blocks, k.cons_blocks, k.anyorder ? "anyorder" : "plain",
                k.consumer_first ? "consumer" : "producer");
    for (int r = 0; r < reps; ++r) {
        reset_ctl();
        int pnb = k.prod_blocks, cnb = k.cons_blocks;
        void* pa[] = { &d_ctl, &iters };
        void* ca[] = { &d_ctl, &pnb, &cap };

        const double t0 = now_ms();
        if (k.consumer_first) {
            launch_one(k.anyorder, (const void*)k_cons, dim3(cnb), dim3(256), ca);
            launch_one(k.anyorder, (const void*)k_prod, dim3(pnb), dim3(256), pa);
        } else {
            launch_one(k.anyorder, (const void*)k_prod, dim3(pnb), dim3(256), pa);
            launch_one(k.anyorder, (const void*)k_cons, dim3(cnb), dim3(256), ca);
        }
        if (hipDeviceSynchronize() != hipSuccess) die("sync(case)", hipGetLastError());
        const double ms = now_ms() - t0;

        Ctl h;
        if (hipMemcpy(&h, d_ctl, sizeof h, hipMemcpyDeviceToHost) != hipSuccess)
            die("memcpy(readback)", hipGetLastError());

        std::printf("  [%d] %7.0f ms  first=%-8s snap_done=%d/%d seen=%d timeout=%d "
                    "producer_done=%d/%d\n",
                    r, ms,
                    h.who_first == 0 ? "producer" : h.who_first == 1 ? "consumer" : "none",
                    h.snap_done, pnb, h.cons_seen, h.cons_timeout, h.prod_done, pnb);
    }
}

int main(int argc, char** argv) {
    if (hipSetDevice(0) != hipSuccess) { std::printf("hipSetDevice failed\n"); return 1; }

    hipDeviceProp_t p{};
    if (hipGetDeviceProperties(&p, 0) != hipSuccess) { std::printf("props failed\n"); return 1; }
    int rt = 0;
    hipRuntimeGetVersion(&rt);

    char dll[MAX_PATH] = "(unknown)";
    if (HMODULE m = GetModuleHandleA("amdhip64_7.dll")) GetModuleFileNameA(m, dll, MAX_PATH);
    else if (HMODULE m6 = GetModuleHandleA("amdhip64_6.dll")) GetModuleFileNameA(m6, dll, MAX_PATH);

    int max_blocks_per_cu = 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_cu, (const void*)k_cons,
                                                     256, 0) != hipSuccess)
        max_blocks_per_cu = 0;
    const int fill = p.multiProcessorCount * (max_blocks_per_cu > 0 ? max_blocks_per_cu : 8);

    std::printf("device : %s\n", p.name);
    std::printf("CUs    : %d, max resident blocks/CU %d -> fill grid %d\n",
                p.multiProcessorCount, max_blocks_per_cu, fill);
    std::printf("runtime: %d (hipRuntimeGetVersion)\n", rt);
    std::printf("dll    : %s\n", dll);

    if (hipMalloc((void**)&d_ctl, sizeof(Ctl)) != hipSuccess) { std::printf("malloc failed\n"); return 1; }

    const int reps = (argc > 1) ? std::atoi(argv[1]) : 3;
    const long long iters = (argc > 2) ? std::atoll(argv[2]) : 20000000LL;
    const int many = p.multiProcessorCount * 32;

    const double prod_ms = time_producer(many, iters);
    // Bounded spin: about ten producer-runtimes of polls (an agent-scope atomic load runs at
    // roughly 75 ns here), so a timeout means starvation rather than a short cap.
    long long cap = (long long)(prod_ms * 10.0 * 1e6 / 75.0) + 1000000LL;
    std::printf("producer (%d blocks) alone: %.0f ms -> consumer cap %lld polls\n", many, prod_ms, cap);

    const Case cases[] = {
        { "case 0  nb=1 prod-first plain",   1,    1,    false, false },
        { "case 1  nb=1 prod-first anyorder", 1,    1,    true,  false },
        { "case 2  nb=N prod-first anyorder", many, many, true,  false },
        { "case 3  nb=N cons-first anyorder", many, many, true,  true  },
        { "case 4  FILL cons-first anyorder", many, fill, true,  true  },
        { "case 5  FILL prod-first anyorder", many, fill, true,  false },
    };
    for (const Case& c : cases) run_case(c, iters, cap, reps);

    std::printf("\nreading:\n");
    std::printf("  case 1 vs 0 : snap_done < nb only in 1 -> the flag drops the wait-for-completion.\n");
    std::printf("  case 2      : producer_done == nb -> a spinning consumer behind the producer\n");
    std::printf("                does not starve it.\n");
    std::printf("  case 4      : timeout == 0 and producer_done == nb -> consumers that fill\n");
    std::printf("                every CU slot do NOT starve a later producer; the runtime still\n");
    std::printf("                schedules it, forward progress holds. (The earlier \"timeout > 0\"\n");
    std::printf("                hypothesis was tested across 4 rounds and disproved -- sec 291.)\n");
    std::printf("  case 5      : timeout == 0 and snap_done < nb -> chain's own shape is safe:\n");
    std::printf("                producer first, overlap at the tail, forward progress holds.\n");

    hipFree(d_ctl);
    return 0;
}
