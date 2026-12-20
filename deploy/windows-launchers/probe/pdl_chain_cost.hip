// pdl_chain_cost.hip -- what a chained wait costs, and whether it survives reversed submission.
//
// Why (docs-probe-results.md sec 292, "四、待定问题与建议顺序"): anyorder_order_probe.cpp answered the
// ORDER and FORWARD-PROGRESS questions with spinning no-op blocks and found that a consumer resident
// on every CU does not starve a later producer. It explicitly refused to extrapolate the cost:
// "decode 场景里消费者是 GEMM/attention（不是空转自旋），实际代价会小得多，但必须用真实 kernel 量，
// 不能用本探针的空转比例外推". Two things are therefore still unmeasured:
//
//   (1) THE COST. A chained consumer (libr3d/r3dh_chain.h: r3dh_chain_wait) spins on a counter while
//       the producer runs. Those resident spinning blocks hold CU slots and put polls into one L2
//       channel. How much does that slow the producer, and how much wall time does the pair take
//       versus plain serialization and versus free overlap?
//
//   (2) THE ORDER. Chain's wait is counter-based (ctr >= target), so it should not need dispatch
//       order -- but nobody verified that the counter still resolves when submission order is
//       violated. If a chain of four real GEMMs only works submitted 0,1,2,3 and stalls submitted
//       3,2,1,0, then chain is silently depending on a property hipExtAnyOrderLaunch does not promise.
//
// The workload is the engine's own decode GEMM, verbatim from gemm_stages.hip variant 0: the ssm_inz
// shape M=8 N=12288 K=2048, 96 blocks x 256 threads, 24 MB of weight reads. Nothing here is a
// stand-in for the real op.
//
// Cases (every spin bounded, so no configuration can hang the GPU):
//   A  producer alone                       -- the uncontended reference
//   B  plain, producer then consumer        -- serialization: the AQL barrier bit does its job
//   C  anyorder, consumer does not wait     -- the overlap ceiling (wrong results, timing only)
//   D  anyorder, consumer waits (chain)     -- the shape chain actually issues
//   E  chain of 4, submitted 0,1,2,3        -- does a real dependent chain make progress?
//   F  chain of 4, submitted 3,2,1,0        -- the order question: is the counter enough?
//
// Build: . .\win\env.ps1; hipcc --offload-arch=gfx1100 -O2 pdl_chain_cost.hip -o pdl_chain_cost.exe

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

typedef int   v4int   __attribute__((ext_vector_type(4)));
typedef int   v8int   __attribute__((ext_vector_type(8)));
typedef float v8float __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ v8int wmma_i8(const v4int& a, const v4int& b, const v8int& c)
{ return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, 0); }

constexpr int kWave    = 32;
constexpr int kWaves   = 8;
constexpr int kThreads = kWaves * kWave;
constexpr int kMT      = 1;
constexpr int kSB      = 128;
constexpr int kK       = 2048;
constexpr int kN       = 12288;
constexpr int kGroups  = kK / kSB;
constexpr int kPitch   = kSB / 4 + 1;
constexpr int kBlocks  = kN / (kWaves * 16);   // 96, the engine's grid
constexpr int kChainN  = 4;                    // chain length for cases E/F
/* Every launch of every case gets its own slot. Sharing them was the first draft's second bug: cases
 * E/F reuse slots 0..3, so a dump taken after them printed E/F's numbers under A-D's labels, and the
 * "B body = -378 us" that started this was E's link-0 data read as B's consumer. */
constexpr int kSlots   = 24;   // 0..14 used by A-F, 15..18 by G
/* Weight buffers. The first drafts had every launch read the same 24 MB tensor, which lands in the
 * 96 MB Infinity Cache: the second kernel of case B then cost only ~35 us net, so the "serialized
 * baseline" every ratio divides by was a cache hit. In the engine each op reads its own tensor out of
 * a 40 GB model. Eight buffers rotate, so consecutive launches never share weights and a tensor is
 * not reused until ~192 MB has streamed past (twice the MALL). */
constexpr int kBufs    = 8;
/* Multiplier on the calibrated spin cap. F's reversed submission stalled out at 24/24 blocks timing
 * out; if the cause were merely "the last link has to wait for three kernels, so it needs more than
 * ten runtimes of slack", then a larger cap would let it through. That is the cheap hypothesis and
 * it is testable from the command line, so it is a knob rather than a rewrite. */
static double g_cap_scale = 1.0;

// Per-block clocks, three stamps each: start, after the wait, end.
struct Clk { long long t[3]; };

/* gfx1100's __clock64() is a 20-bit counter, not 32: measured here, it wraps at 1048576 ticks
 * (2^20 = 431 us at 2431 MHz), and a probe that stepped past the boundary three times in 16 samples
 * caught it. Subtracting two raw stamps therefore yields a huge negative number whenever a wrap
 * falls between them -- that, and not compiler reordering, is what produced every "-370 us wait" in
 * the earlier drafts. Deltas must be masked; spans must stay under 431 us, which every stamp pair
 * here does (the widest is a chain link's wait + body, ~230 us). */
static inline long long clk_delta(long long a, long long b) {
    return (long long)(((unsigned long long)b - (unsigned long long)a) & 0xFFFFFULL);
}

static int8_t*   gA   = nullptr;
static float*    gAs  = nullptr;
static uint8_t*  gB[kBufs]  = {};
static uint16_t* gBs[kBufs] = {};
static uint16_t* gY   = nullptr;
static Clk*      gClk = nullptr;
/* One arena for every per-launch counter. Five separate hipMemsets cost ~107 us -- 48% of a case --
 * which swamped the very differences being measured. One buffer, one memset. */
static char*     gArena = nullptr;
static unsigned long long* gCtr = nullptr;   // the chain counter
static int*      gPolls   = nullptr;         // polls spent waiting, per block
static int*      gTimeout = nullptr;         // 1 where a block gave up
static int*      gOrder   = nullptr;         // per block: which chain link wrote last
static const int gM = 8, gN = kN, gK = kK;

// The engine's decode GEMM, as gemm_stages.hip issues it (variant 0 "full"), bracketed by the chain
// wait and the chain done exactly as r3dh_chain.h brackets a real kernel's body.
template <int CHAIN>
__global__ void gemm_k(const int8_t* __restrict__ A, const float* __restrict__ As,
                       const uint8_t* __restrict__ B, const uint16_t* __restrict__ Bs,
                       uint16_t* __restrict__ Y, int M, int N, int K, int a_ld, int y_ld,
                       unsigned long long* ctr, unsigned long long target,
                       Clk* clk, int* polls, int* timeout, int* order, int tag,
                       long long cap) {
    __shared__ __align__(16) uint32_t s_a[kMT * 16 * kPitch];
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1);
    const uint32_t wave = tid / kWave;
    const uint32_t r    = lane & 15;
    const uint32_t n0   = blockIdx.x * kWaves * 16 + wave * 16 + r;
    const int n_real = (int)(n0 < (uint32_t)N ? n0 : (uint32_t)(N - 1));
    const int mbase  = 0;
    const uint8_t* w = B + (size_t)n_real * K;

    /* s_memtime and s_memrealtime do not exist on gfx1100 (ld.lld rejects both, and the target
     * feature s-memrealtime compiles but reads back 0), so __clock64() is the only counter. It is a
     * 20-bit counter that wraps -- see clk_delta above -- which is the real cause of every negative
     * interval this probe reported. The empty asm barriers only keep the reads from being sunk past
     * the spin; they are not what fixes the sign. */
    long long c_start = 0, c_wait = 0;
    if (tid == 0) { asm volatile("" ::: "memory"); c_start = __clock64(); }

    // ---- chain prologue: one lane waits for the producer's blocks, then the acquire ----
    long long n_poll = 0;
    bool timed_out = false;
    if constexpr (CHAIN == 1) {
        if (tid == 0) {
            while (__hip_atomic_load(ctr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) {
                if (n_poll >= cap) { timed_out = true; break; }
                ++n_poll;
            }
        }
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        // libr3d/r3dh_chain.h:96 -- the scalar cache is what an agent fence leaves behind.
        asm volatile("s_gl1_inv\n\ts_dcache_inv\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
    }

    /* Read by the same lane that spun, after the spin and after the acquire: a read taken by another
     * lane would sit after a __syncthreads() whose cost belongs to the prologue, not to the wait. */
    if (tid == 0) { asm volatile("" ::: "memory"); c_wait = __clock64(); }

    v8float acc[kMT];
    #pragma unroll
    for (int i = 0; i < kMT; ++i) acc[i] = v8float{0,0,0,0,0,0,0,0};

    for (int g = 0; g < kGroups; ++g) {
        const int kt = g * kSB;
        for (int i = (int)tid; i < kMT * 16 * (kSB / 4); i += kThreads) {
            const int row = i / (kSB / 4), d = i % (kSB / 4);
            const int rr  = mbase + row;
            const uint32_t src =
                *(const uint32_t*)(A + (size_t)(rr < M ? rr : M - 1) * a_ld + kt + 4 * d);
            s_a[(size_t)row * kPitch + d] = src;
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < kMT; ++i) {
            const uint32_t* ap = s_a + (size_t)(i * 16 + r) * kPitch;
            v8int sub = v8int{0,0,0,0,0,0,0,0};
            for (int k = 0; k < kSB; k += 16) {
                const uint4 aq = *(const uint4*)(ap + k / 4);
                const uint4 bq = *(const uint4*)(w + kt + k);
                sub = wmma_i8(v4int{(int)aq.x,(int)aq.y,(int)aq.z,(int)aq.w},
                              v4int{(int)bq.x,(int)bq.y,(int)bq.z,(int)bq.w}, sub);
            }
            float t[8];
            #pragma unroll
            for (int g2 = 0; g2 < 8; ++g2) {
                const int m = mbase + i * 16 + g2 * 2 + (int)(lane >> 4);
                t[g2] = (float)sub[g2] * As[(size_t)(m < M ? m : M - 1) * kGroups + g];
            }
            const float sbv = __uint_as_float((uint32_t)Bs[(size_t)n_real * kGroups + g] << 16);
            #pragma unroll
            for (int g2 = 0; g2 < 8; ++g2) acc[i][g2] = acc[i][g2] + t[g2] * sbv;
        }
    }

    const int keep = n0 < (uint32_t)N;
    #pragma unroll
    for (int i = 0; i < kMT; ++i)
        #pragma unroll
        for (int g2 = 0; g2 < 8; ++g2) {
            const int m = mbase + i * 16 + g2 * 2 + (int)(lane >> 4);
            if (keep && m < M)
                Y[(size_t)m * y_ld + n0] = (uint16_t)(__builtin_bit_cast(uint32_t, acc[i][g2]) >> 16);
        }

    // ---- chain epilogue: release, then one add a block (r3dh_chain.h:123) ----
    if constexpr (CHAIN == 1) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __syncthreads();
        if (tid == 0) {
            /* Written BEFORE the increment: whatever link increments last has run last, so the
             * surviving value names the link that finished the chain. */
            order[blockIdx.x] = tag;
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            __hip_atomic_fetch_add(ctr, 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    long long c_end = 0;
    if (tid == 0) { asm volatile("" ::: "memory"); c_end = __clock64(); }
    if (tid == 0) {
        clk[blockIdx.x].t[0] = c_start;
        clk[blockIdx.x].t[1] = c_wait;
        clk[blockIdx.x].t[2] = c_end;
        polls[blockIdx.x]   = (int)n_poll;
        timeout[blockIdx.x] = timed_out ? 1 : 0;
    }
}

static void die(const char* what, hipError_t e) {
    std::printf("%s failed: %s\n", what, hipGetErrorString(e));
    std::exit(1);
}
#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) die(#x, e_); } while (0)

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

// One launch's argument set, kept alive by the caller for the whole launch sequence.
struct Flat {
    const int8_t* A; const float* As; const uint8_t* B; const uint16_t* Bs; uint16_t* Y;
    int M, N, K, a_ld, y_ld;
    unsigned long long* ctr; unsigned long long target;
    Clk* clk; int* polls; int* timeout; int* order; int tag; long long cap;
    void* v[18];
    /* buf selects the weight tensor this launch reads. Consecutive launches of a case must use
     * different buffers or the second one is a MALL hit and the measurement is meaningless. */
    Flat(unsigned long long tgt, int slot, int tg, long long cp, int buf = 0)
        : A(gA), As(gAs), B(gB[buf % kBufs]), Bs(gBs[buf % kBufs]), Y(gY),
          M(gM), N(gN), K(gK), a_ld(kK), y_ld(kN),
          ctr(gCtr), target(tgt), clk(gClk + (size_t)slot * kBlocks),
          polls(gPolls + (size_t)slot * kBlocks), timeout(gTimeout + (size_t)slot * kBlocks),
          order(gOrder + (size_t)slot * kBlocks), tag(tg), cap(cp) {
        v[0]=&A; v[1]=&As; v[2]=&B; v[3]=&Bs; v[4]=&Y; v[5]=&M; v[6]=&N; v[7]=&K;
        v[8]=&a_ld; v[9]=&y_ld; v[10]=&ctr; v[11]=&target; v[12]=&clk; v[13]=&polls;
        v[14]=&timeout; v[15]=&order; v[16]=&tag; v[17]=&cap;
    }
};

static void launch(bool anyorder, const void* fn, int nb, void** args) {
    hipError_t e = anyorder
        ? hipExtLaunchKernel(fn, dim3(nb), dim3(kThreads), args, 0, (hipStream_t)0, nullptr, nullptr,
                             hipExtAnyOrderLaunch)
        : hipLaunchKernel(fn, dim3(nb), dim3(kThreads), args, 0, (hipStream_t)0);
    if (e != hipSuccess) die(anyorder ? "hipExtLaunchKernel" : "hipLaunchKernel", e);
}

static long long g_cap = 0;

static void reset() {
    CHECK(hipMemset(gCtr, 0, sizeof(unsigned long long)));
    /* gClk is its own allocation; the arena is exactly the three int arrays carved out of it. */
    CHECK(hipMemset(gArena, 0, (size_t)kBlocks * kSlots * 3 * sizeof(int)));
    /* order[] must start at -1: 0 is a valid link index, so a zeroed arena would read as "link 0
     * finished last" for every block that never ran. */
    CHECK(hipMemset(gOrder, 0xFF, (size_t)kBlocks * kSlots * sizeof(int)));
}

struct Stat {
    double total_ms;
    long long wait_clk;   // block 0: c_wait - c_start
    long long body_clk;   // block 0: c_end  - c_wait
    int polls_max;
    int timeouts;
    Clk raw0;             // block 0's stamps, copied out at summarize time
};

static Stat summarize(double total_ms, int slot, int nb) {
    std::vector<Clk> h((size_t)nb);
    std::vector<int> p((size_t)nb), to((size_t)nb);
    CHECK(hipMemcpy(h.data(),  gClk + (size_t)slot * kBlocks, (size_t)nb * sizeof(Clk), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(p.data(),  gPolls + (size_t)slot * kBlocks, (size_t)nb * sizeof(int), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(to.data(), gTimeout + (size_t)slot * kBlocks, (size_t)nb * sizeof(int), hipMemcpyDeviceToHost));
    Stat s{};
    s.total_ms  = total_ms;
    s.wait_clk  = clk_delta(h[0].t[0], h[0].t[1]);
    s.body_clk  = clk_delta(h[0].t[1], h[0].t[2]);
    s.raw0      = h[0];
    s.polls_max = 0;
    s.timeouts  = 0;
    for (int i = 0; i < nb; ++i) {
        s.polls_max = std::max(s.polls_max, p[i]);
        s.timeouts += to[i];
    }
    return s;
}

static double time_reps(int reps, void (*body)(), Stat* out, int slot, int nb) {
    std::vector<double> t;
    for (int r = 0; r < reps; ++r) {
        const double t0 = now_ms();
        body();
        CHECK(hipDeviceSynchronize());
        t.push_back(now_ms() - t0);
    }
    std::sort(t.begin(), t.end());
    if (out) *out = summarize(t[t.size() / 2], slot, nb);
    return t[t.size() / 2];
}

// ---- case bodies -----------------------------------------------------------------------------
/* Z: the harness itself -- reset()'s five memsets and nothing else. Every wall number below carries
 * this, and the first draft compared D/B at 0.986x without knowing whether that was a real 1.4% win
 * or 23 us of signal under 300 us of memset. Measure the floor instead of arguing about it. */
static void body_Z() {
    reset();
}
// A: producer alone, plain.
static void body_A() {
    reset();
    Flat f(0, 0, 0, g_cap);
    launch(false, (const void*)gemm_k<0>, kBlocks, f.v);
}
// B: plain producer then plain consumer -- the AQL barrier serializes them.
static void body_B() {
    reset();
    Flat p(0, 1, 0, g_cap, 0);
    Flat c(0, 2, 1, g_cap, 1);
    launch(false, (const void*)gemm_k<0>, kBlocks, p.v);
    launch(false, (const void*)gemm_k<0>, kBlocks, c.v);
}
// C: anyorder, consumer does not wait -- free overlap (results are wrong; timing only).
static void body_C() {
    reset();
    Flat p(0, 3, 0, g_cap, 2);
    Flat c(0, 4, 1, g_cap, 3);
    launch(true, (const void*)gemm_k<0>, kBlocks, p.v);
    launch(true, (const void*)gemm_k<0>, kBlocks, c.v);
}
// D: anyorder, consumer waits for the producer -- chain's shape. The producer is the chained form
// with target 0: it does not wait, but it does increment the counter, which is what a real chain
// producer does (r3dh_chain_done). A plain producer never increments, and the consumer would spin
// to its cap -- that was the first draft's bug.
static void body_D() {
    reset();
    Flat p(0, 5, 0, g_cap, 4);
    Flat c(kBlocks, 6, 1, g_cap, 5);
    launch(true, (const void*)gemm_k<1>, kBlocks, p.v);
    launch(true, (const void*)gemm_k<1>, kBlocks, c.v);
}
/* E/F: a chain of four real GEMMs, submitted forward or reversed.
 * G is F with eight blocks per link instead of 96. F times out 24/96 blocks and a 16x larger spin cap
 * does not rescue it, which is consistent with "the first-dispatched link's 96 blocks fill all 48 CUs,
 * so the link that would increment the counter never gets scheduled" -- but consistent is not proof.
 * At eight blocks a link, all four links (32 blocks) fit on the device at once, so the occupancy
 * explanation predicts G is clean no matter what order it is submitted in. If G also times out,
 * occupancy is the wrong story and something in the reversed order itself is broken. */
template <bool REVERSE, int BASE, int BUF0, int NB>
static void body_chain() {
    reset();
    Flat f[kChainN] = {
        Flat(0 * NB, BASE + 0, 0, g_cap, BUF0 + 0),
        Flat(1 * NB, BASE + 1, 1, g_cap, BUF0 + 1),
        Flat(2 * NB, BASE + 2, 2, g_cap, BUF0 + 2),
        Flat(3 * NB, BASE + 3, 3, g_cap, BUF0 + 3),
    };
    if constexpr (REVERSE) {
        for (int k = kChainN - 1; k >= 0; --k)
            launch(true, (const void*)gemm_k<1>, NB, f[k].v);
    } else {
        for (int k = 0; k < kChainN; ++k)
            launch(true, (const void*)gemm_k<1>, NB, f[k].v);
    }
}
static void body_E() { body_chain<false, 7, 0, kBlocks>(); }
static void body_F() { body_chain<true, 11, 4, kBlocks>(); }
static void body_G() { body_chain<true, 15, 4, 8>(); }

static uint64_t checksum() {
    std::vector<uint16_t> y((size_t)gM * gN);
    CHECK(hipMemcpy(y.data(), gY, y.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
    uint64_t h = 1469598103934665603ull;
    for (uint16_t v : y) { h ^= v; h *= 1099511628211ull; }
    return h;
}

// Which chain link finished last, per block. All kChainN-1 means the chain resolved in link order
// even when the launches were submitted backwards.
static void order_report(const char* nm, int slot) {
    std::vector<int> o((size_t)kBlocks);
    CHECK(hipMemcpy(o.data(), gOrder + (size_t)slot * kBlocks, (size_t)kBlocks * sizeof(int),
                    hipMemcpyDeviceToHost));
    int cnt[kChainN] = {0, 0, 0, 0};
    for (int v : o) if (v >= 0 && v < kChainN) ++cnt[v];
    std::printf("  %-30s last link per block: ", nm);
    for (int k = 0; k < kChainN; ++k) std::printf("%d:%d  ", k, cnt[k]);
    std::printf("\n");
}

int main(int argc, char** argv) {
    CHECK(hipSetDevice(0));
    hipDeviceProp_t p{};
    CHECK(hipGetDeviceProperties(&p, 0));
    const int reps = (argc > 1) ? std::atoi(argv[1]) : 5;
    if (argc > 2) g_cap_scale = std::atof(argv[2]);

    CHECK(hipMalloc(&gA,  (size_t)gM * gK));
    CHECK(hipMalloc(&gAs, (size_t)gM * kGroups * sizeof(float)));
    for (int b = 0; b < kBufs; ++b) {
        CHECK(hipMalloc(&gB[b],  (size_t)gN * gK));
        CHECK(hipMalloc(&gBs[b], (size_t)gN * kGroups * sizeof(uint16_t)));
    }
    CHECK(hipMalloc(&gY,  (size_t)gM * gN * sizeof(uint16_t)));
    CHECK(hipMalloc(&gClk, (size_t)kBlocks * kSlots * sizeof(Clk)));
    CHECK(hipMalloc(&gCtr, sizeof(unsigned long long)));
    /* One allocation, carved into the three int arrays the kernels write. */
    CHECK(hipMalloc(&gArena, (size_t)kBlocks * kSlots * 3 * sizeof(int)));
    gPolls   = (int*)gArena;
    gTimeout = gPolls   + (size_t)kBlocks * kSlots;
    gOrder   = gTimeout + (size_t)kBlocks * kSlots;
    CHECK(hipMemset(gA, 1, (size_t)gM * gK));
    CHECK(hipMemset(gAs, 0, (size_t)gM * kGroups * sizeof(float)));
    for (int b = 0; b < kBufs; ++b) {
        /* Same CONTENT in every buffer, different ADDRESSES. Identical content keeps the checksum
         * cross-check alive (a chained result must equal the plain one bit for bit); distinct
         * addresses are what stops the next launch from being a MALL hit. */
        CHECK(hipMemset(gB[b], 1, (size_t)gN * gK));
        CHECK(hipMemset(gBs[b], 0, (size_t)gN * kGroups * sizeof(uint16_t)));
    }

    std::printf("device : %s   CUs %d   clock %.0f MHz\n", p.name, p.multiProcessorCount,
                p.clockRate / 1000.0);
    std::printf("work   : ssm_inz GEMM M=%d N=%d K=%d, grid %d blocks x %d threads (24 MB)\n",
                gM, gN, gK, kBlocks, kThreads);

    // Warm up: the first launch of a module on this driver costs milliseconds, and calibrating the
    // spin cap off that would make the cap thousands of times too long.
    for (int i = 0; i < 3; ++i) body_A();
    CHECK(hipDeviceSynchronize());

    // Calibrate the cap from the warm, uncontended GEMM: ~75 ns a poll at agent scope, ten runtimes
    // of slack -- the same rule as anyorder_order_probe.cpp.
    Stat sw{};
    const double t_warm = time_reps(3, body_A, &sw, 0, kBlocks);
    g_cap = (long long)((t_warm * 10.0 * 1e6 / 75.0 + 200000.0) * g_cap_scale);
    std::printf("warm   : %.1f us a launch -> consumer cap %lld polls (%.1f ms of spin)\n\n",
                t_warm * 1000, g_cap, g_cap * 75.0 / 1e6);

    Stat sa{}, sb{}, sc{}, sd_p{}, sd_c{}, se{}, sf{}, sg{};
    const double tA = time_reps(reps, body_A, &sa, 0, kBlocks);
    const double tZ = time_reps(reps, body_Z, nullptr, 0, 0);
    const uint64_t sum_A = checksum();

    const double tB = time_reps(reps, body_B, &sb, 2, kBlocks);
    const double tC = time_reps(reps, body_C, &sc, 4, kBlocks);

    // D needs both slots: the producer's body under a spinning consumer, and the consumer's own wait.
    {
        std::vector<double> t;
        for (int r = 0; r < reps; ++r) {
            const double t0 = now_ms();
            body_D();
            CHECK(hipDeviceSynchronize());
            t.push_back(now_ms() - t0);
        }
        std::sort(t.begin(), t.end());
        sd_p = summarize(t[t.size() / 2], 5, kBlocks);
        sd_c = summarize(t[t.size() / 2], 6, kBlocks);
    }
    const double tD = sd_p.total_ms;
    const uint64_t sum_D = checksum();

    const double tE = time_reps(reps, body_E, &se, 7 + kChainN - 1, kBlocks);
    const uint64_t sum_E = checksum();
    order_report("E  chain of 4, 0,1,2,3", 7 + kChainN - 1);

    const double tF = time_reps(reps, body_F, &sf, 11 + kChainN - 1, kBlocks);
    const uint64_t sum_F = checksum();
    order_report("F  chain of 4, 3,2,1,0", 11 + kChainN - 1);

    // G: the same reversed chain at eight blocks a link. See body_chain's comment for why.
    const double tG = time_reps(reps, body_G, &sg, 15 + kChainN - 1, 8);
    order_report("G  chain of 4 rev, 8 blk/link", 15 + kChainN - 1);

    const double mhz = p.clockRate / 1000.0;
    auto us = [mhz](long long c) { return c / mhz; };

    std::printf("\n=== wall time per case (%d reps, median)\n", reps);
    std::printf("  %-40s %10.1f us   (harness floor: reset() only)\n", "Z  nothing", tZ * 1000);
    std::printf("  %-40s %10.1f us   x%.2f vs A\n", "A  producer alone", tA * 1000, 1.0);
    std::printf("  %-40s %10.1f us   x%.2f\n", "B  plain, serialized (2 kernels)", tB * 1000, tB / tA);
    std::printf("  %-40s %10.1f us   x%.2f\n", "C  anyorder, no wait (overlap ceiling)", tC * 1000, tC / tA);
    std::printf("  %-40s %10.1f us   x%.2f\n", "D  anyorder + wait (chain shape)", tD * 1000, tD / tA);
    std::printf("  %-40s %10.1f us   x%.2f\n", "E  chain of 4, submitted 0,1,2,3", tE * 1000, tE / tA);
    std::printf("  %-40s %10.1f us   x%.2f\n", "F  chain of 4, submitted 3,2,1,0", tF * 1000, tF / tA);
    std::printf("  %-40s %10.1f us   x%.2f\n", "G  chain of 4 rev, 8 blocks/link", tG * 1000, tG / tA);

    std::printf("\n=== block 0, clocks -> us at %.0f MHz\n", mhz);
    std::printf("  %-40s %9s %9s %9s %9s\n", "case", "wait_us", "body_us", "polls", "timeouts");
    auto row = [&](const char* nm, const Stat& s) {
        std::printf("  %-40s %9.1f %9.1f %9d %9d\n", nm, us(s.wait_clk), us(s.body_clk),
                    s.polls_max, s.timeouts);
    };
    row("A  producer alone", sa);
    row("B  plain, serialized", sb);
    row("C  anyorder, no wait", sc);
    row("D  producer (consumer spinning)", sd_p);
    row("D  consumer (the wait itself)", sd_c);
    row("E  chain link 3", se);
    row("F  chain link 3 (reversed)", sf);
    row("G  chain link 3 (rev, 8 blk)", sg);

    std::printf("\n=== the cost of a chained wait, with the real GEMM\n");
    std::printf("  producer body, no consumer        %8.1f us  (A)\n", us(sa.body_clk));
    std::printf("  producer body, consumer spinning  %8.1f us  (D)\n", us(sd_p.body_clk));
    std::printf("  producer slowdown from the spin   %8.2fx\n",
                sd_p.body_clk > 0 ? (double)sd_p.body_clk / (double)sa.body_clk : 0.0);
    std::printf("  consumer wait                     %8.1f us  (D, the prologue spin)\n", us(sd_c.wait_clk));
    std::printf("  pair: chain vs serialized  D/B    %8.3fx   (<1 = chain wins)\n", tD / tB);
    std::printf("  pair: chain vs free overlap D/C   %8.3fx   (what the wait itself costs)\n", tD / tC);
    std::printf("  chain of 4 vs 4 serialized E/(4A) %8.3fx\n", tE / (4 * tA));
    std::printf("  chain of 4 vs 4 serialized F/(4A) %8.3fx\n", tF / (4 * tA));

    /* The floor decides whether every ratio above means anything: if Z is a large share of A, then
     * D-B and D-C are differences of two big numbers and cannot be read as "what the wait costs".
     * Both the gross and the net-of-floor numbers are printed so the doc can quote either. */
    std::printf("\n=== net of the harness floor\n");
    std::printf("  floor share of A                        %7.1f%%\n", 100.0 * tZ / tA);
    std::printf("  A - Z   (one real GEMM)               %10.1f us\n", (tA - tZ) * 1000);
    std::printf("  B - Z   (two real GEMMs)              %10.1f us\n", (tB - tZ) * 1000);
    std::printf("  C - Z   (pair, free overlap)          %10.1f us\n", (tC - tZ) * 1000);
    std::printf("  D - Z   (pair, chained)               %10.1f us\n", (tD - tZ) * 1000);
    std::printf("  pair net: chained vs serialized (D-Z)/(B-Z)  %.3fx\n", (tD - tZ) / (tB - tZ));
    std::printf("  pair net: what the wait costs  (D-Z)-(C-Z)  %+8.1f us\n",
                ((tD - tZ) - (tC - tZ)) * 1000);

    std::printf("\n=== order and correctness\n");
    std::printf("  checksum A (plain)    %016llx\n", (unsigned long long)sum_A);
    std::printf("  checksum D (chained)  %016llx   %s\n", (unsigned long long)sum_D,
                sum_A == sum_D ? "MATCH" : "MISMATCH");
    std::printf("  checksum E (chain fwd) %016llx   %s\n", (unsigned long long)sum_E,
                sum_A == sum_E ? "MATCH" : "MISMATCH");
    std::printf("  checksum F (chain rev) %016llx   %s\n", (unsigned long long)sum_F,
                sum_A == sum_F ? "MATCH" : "MISMATCH");
    std::printf("  timeouts E/F          %d / %d   (0 = every block saw its predecessor)\n",
                se.timeouts, sf.timeouts);
    std::printf("  polls E/F             %d / %d\n", se.polls_max, sf.polls_max);
    std::printf("  timeouts G            %d / 32  polls %d  (8 blk/link: all 4 links fit at once)\n",
                sg.timeouts, sg.polls_max);

    // Raw block-0 stamps, so a negative derived number can be traced to the read it came from
    // rather than blamed on the clock.
    std::printf("\n=== raw block-0 stamps (clk), captured when each case was summarized\n");
    auto dump = [&](const char* nm, const Stat& s) {
        std::printf("  %-40s start=%12lld wait=%12lld end=%12lld\n", nm,
                    s.raw0.t[0], s.raw0.t[1], s.raw0.t[2]);
    };
    dump("A  producer", sa);
    dump("B  producer", sb);
    dump("C  producer", sc);
    dump("D  producer", sd_p);
    dump("D  consumer", sd_c);
    dump("E  link 3", se);
    dump("F  link 3", sf);

    hipFree(gA); hipFree(gAs); hipFree(gY);
    for (int b = 0; b < kBufs; ++b) { hipFree(gB[b]); hipFree(gBs[b]); }
    hipFree(gClk); hipFree(gCtr); hipFree(gArena);
    return 0;
}
