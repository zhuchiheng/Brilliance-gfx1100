// Isolated prototype of shared read-only expert reads over PCIe for the DeepSeek route trace.
//
// One translation unit, no header, four C entry points:
//   void  pair_fill(void* host, int owner);
//   void* pair_create();
//   int   pair_run(void* ctx, const void* const* slots, const int* ids, int n, int verify);
//   int   pair_destroy(void* ctx);
//
// Data contract:
//   Each owner has 8 slots of 8,388,608 bytes (64 MiB total): one int8 matrix of
//   2048 rows x 4096 columns per slot. Slot id = owner * 8 + slot (0..31).
//   pair_fill writes the 64 MiB of deterministic signed 8-bit matrix data on the CPU
//   using a SplitMix64 stream seeded per id; every slot has its own stream.
//   pair_run receives host-side `slots` (n translated device pointers to those
//   host-resident slots) and `ids` (n expected ids in 0..31), n in 0..16.
//
// Computation:
//   Identical deterministic int8 input vector x[4096] for every slot; exact int32
//   dot product per row (max magnitude 4096 * 128 * 128 = 67,108,864, no overflow).
//   One batched kernel launch: grid (2048 rows, n slots), 256 threads per workgroup,
//   one workgroup per row, coalesced 32-byte sector reads along K, warp shuffle
//   reduction plus a 32-byte shared array (8 int32 warp partials). No oversize
//   partials. The kernel only reads `slots`.
//
// Verification (verify=1):
//   All n * 2048 outputs are compared against an independent scalar CPU expected
//   value derived from the byte formula, cached per id in the context so a route
//   trace repeating ids pays the expected computation only once per id.
//   verify=0 runs the identical kernel and synchronizes without the DtoH copy.
//
// HIP status:
//   Every HIP call (including launch via hipGetLastError and hipStreamSynchronize)
//   is checked, logged with name/string to stderr, and propagated as a negative
//   int (-hipError_t). -1 denotes an argument or verification mismatch.
//   No HIP host pinning, environment changes, fallback or fabricated timing.

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>

namespace {

constexpr int kSlotRows = 2048;
constexpr int kSlotK = 4096;
constexpr int kSlotBytes = kSlotRows * kSlotK;          // 8388608
constexpr int kSlotsPerOwner = 8;
constexpr int kMaxOwners = 4;
constexpr int kMaxIds = kMaxOwners * kSlotsPerOwner;    // 32
constexpr int kMaxN = 16;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kGroupsPerRow = kSlotK / 8;

constexpr uint64_t kGamma = 0x9E3779B97F4A7C15ull;

// SplitMix64 finalizer; unsigned wraparound is well defined.
inline uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

inline uint64_t slot_seed(int id) {
    return mix64(0x5041495220534C4Full ^
                 (static_cast<uint64_t>(static_cast<unsigned>(id)) * kGamma));
}

inline int8_t byte_as_i8(uint64_t z, int b) {
    const unsigned u = static_cast<unsigned>((z >> (8 * b)) & 0xFFu);
    return static_cast<int8_t>(u < 128u ? static_cast<int>(u) : static_cast<int>(u) - 256);
}

// Byte p (0-based within a slot) comes from group p/8: state = seed + (p/8 + 1) * kGamma,
// z = mix64(state), shifted by 8 * (p % 8). pair_fill advances the same state sequentially,
// and expected_row reproduces that state directly per row.

// The identical deterministic int8 input vector, 4096 bytes.
inline void build_input(int8_t* x) {
    uint64_t state = mix64(0x504149522058494Eull);
    for (int g = 0; g < kGroupsPerRow; ++g) {
        state += kGamma;
        const uint64_t z = mix64(state);
        for (int b = 0; b < 8; ++b) x[g * 8 + b] = byte_as_i8(z, b);
    }
}

// Independent scalar CPU expected dot product for one row of one slot.
inline int32_t expected_row(int id, int row, const int8_t* x) {
    uint64_t state = slot_seed(id) +
                     static_cast<uint64_t>(row) * static_cast<uint64_t>(kGroupsPerRow) * kGamma;
    int32_t sum = 0;
    for (int g = 0; g < kGroupsPerRow; ++g) {
        state += kGamma;
        const uint64_t z = mix64(state);
        for (int b = 0; b < 8; ++b) {
            sum += static_cast<int32_t>(byte_as_i8(z, b)) *
                   static_cast<int32_t>(x[g * 8 + b]);
        }
    }
    return sum;
}

inline int hip_fail(const char* what, hipError_t e, const char* file, int line) {
    std::fprintf(stderr, "pair_probe: %s failed at %s:%d: hipError %d %s (%s)\n",
                 what, file, line, static_cast<int>(e),
                 hipGetErrorName(e), hipGetErrorString(e));
    return -static_cast<int>(e);
}

// Fail closed on any unexpected prior HIP fault on this thread: report it and
// refuse GPU work instead of logging and continuing.
inline int check_entry_hip_error(const char* where) {
    const hipError_t stale = hipGetLastError();
    if (stale != hipSuccess) {
        std::fprintf(stderr, "pair_probe: %s entry: prior hipGetLastError %d %s (%s)\n",
                     where, static_cast<int>(stale),
                     hipGetErrorName(stale), hipGetErrorString(stale));
        return -static_cast<int>(stale);
    }
    return 0;
}

#define PAIR_CHECK(call)                                                        \
    do {                                                                        \
        hipError_t e_ = (call);                                                 \
        if (e_ != hipSuccess)                                                   \
            return hip_fail(#call, e_, __FILE__, __LINE__);                     \
    } while (0)

__global__ void pair_matvec_kernel(const int8_t* const* __restrict__ slots,
                                   const int8_t* __restrict__ x,
                                   int32_t* __restrict__ out) {
    const int row = blockIdx.x;
    const int slot = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int8_t* w = slots[slot] + static_cast<size_t>(row) * kSlotK;
    int32_t acc = 0;
    for (int k = tid; k < kSlotK; k += kThreads)
        acc += static_cast<int32_t>(w[k]) * static_cast<int32_t>(x[k]);

    for (int step = 16; step > 0; step >>= 1)
        acc += __shfl_down(acc, step, 32);

    __shared__ int32_t warp_sums[kWarps];
    if (lane == 0) warp_sums[warp] = acc;
    __syncthreads();

    if (warp == 0) {
        int32_t v = (lane < kWarps) ? warp_sums[lane] : 0;
        for (int step = kWarps / 2; step > 0; step >>= 1)
            v += __shfl_down(v, step, 32);
        if (lane == 0) out[slot * kSlotRows + row] = v;
    }
}

struct PairCtx {
    hipStream_t stream = nullptr;
    int8_t* d_x = nullptr;                 // 4096 bytes
    const int8_t** d_slots = nullptr;      // kMaxN translated device pointers
    int32_t* d_out = nullptr;              // kMaxN * kSlotRows int32
    int8_t h_x[kSlotK] = {};
    int32_t* h_out = nullptr;              // kMaxN * kSlotRows int32 (verify only)
    int32_t expected[kMaxIds][kSlotRows] = {};
    uint8_t expected_ready[kMaxIds] = {};
};

inline int ensure_expected(PairCtx* c, int id) {
    if (c->expected_ready[id]) return 0;
    for (int row = 0; row < kSlotRows; ++row)
        c->expected[id][row] = expected_row(id, row, c->h_x);
    c->expected_ready[id] = 1;
    return 0;
}

} // namespace

extern "C" void pair_fill(void* host, int owner) {
    if (!host || owner < 0 || owner >= kMaxOwners) {
        std::fprintf(stderr, "pair_probe: pair_fill bad argument: host=%p owner=%d\n",
                     host, owner);
        return;
    }
    uint8_t* base = static_cast<uint8_t*>(host);
    for (int s = 0; s < kSlotsPerOwner; ++s) {
        const int id = owner * kSlotsPerOwner + s;
        uint64_t state = slot_seed(id);
        uint8_t* p = base + static_cast<size_t>(s) * kSlotBytes;
        for (size_t off = 0; off < kSlotBytes; off += 8) {
            state += kGamma;
            const uint64_t z = mix64(state);
            for (int b = 0; b < 8; ++b)
                p[off + b] = static_cast<uint8_t>((z >> (8 * b)) & 0xFFu);
        }
    }
}

extern "C" void* pair_create() {
    if (check_entry_hip_error("pair_create") != 0) return nullptr;
    int dev = 0;
    hipError_t e = hipGetDevice(&dev);
    if (e != hipSuccess) {
        hip_fail("hipGetDevice", e, __FILE__, __LINE__);
        return nullptr;
    }

    PairCtx* c = new (std::nothrow) PairCtx{};
    if (!c) {
        std::fprintf(stderr, "pair_probe: new PairCtx failed\n");
        return nullptr;
    }
    c->h_out = static_cast<int32_t*>(std::calloc(kMaxN * kSlotRows, sizeof(int32_t)));
    if (!c->h_out) {
        std::fprintf(stderr, "pair_probe: calloc h_out failed\n");
        delete c;
        return nullptr;
    }

    bool ok = true;
    bool has_stream = false, has_x = false, has_slots = false, has_out = false;
    auto check = [&](const char* what, hipError_t err) {
        if (err != hipSuccess) {
            hip_fail(what, err, __FILE__, __LINE__);
            ok = false;
        }
    };

    check("hipStreamCreate", hipStreamCreate(&c->stream));
    has_stream = ok;
    if (ok) check("hipMalloc(d_x)", hipMalloc(reinterpret_cast<void**>(&c->d_x), kSlotK));
    has_x = ok && c->d_x != nullptr;
    if (ok) check("hipMalloc(d_slots)",
                  hipMalloc(reinterpret_cast<void**>(&c->d_slots),
                            kMaxN * sizeof(const int8_t*)));
    has_slots = ok && c->d_slots != nullptr;
    if (ok) check("hipMalloc(d_out)",
                  hipMalloc(reinterpret_cast<void**>(&c->d_out),
                            kMaxN * kSlotRows * sizeof(int32_t)));
    has_out = ok && c->d_out != nullptr;
    if (ok) {
        build_input(c->h_x);
        check("hipMemcpy(x H2D)",
              hipMemcpy(c->d_x, c->h_x, kSlotK, hipMemcpyHostToDevice));
    }

    if (!ok) {
        if (has_out) check("hipFree(d_out) cleanup", hipFree(c->d_out));
        if (has_slots) check("hipFree(d_slots) cleanup", hipFree(c->d_slots));
        if (has_x) check("hipFree(d_x) cleanup", hipFree(c->d_x));
        if (has_stream) check("hipStreamDestroy cleanup", hipStreamDestroy(c->stream));
        std::free(c->h_out);
        delete c;
        return nullptr;
    }
    return c;
}

extern "C" int pair_run(void* ctx, const void* const* slots, const int* ids,
                        int n, int verify) {
    PairCtx* c = static_cast<PairCtx*>(ctx);
    if (!c) {
        std::fprintf(stderr, "pair_probe: pair_run null ctx\n");
        return -1;
    }
    const int prior_err = check_entry_hip_error("pair_run");
    if (prior_err) return prior_err;
    if (n < 0 || n > kMaxN) {
        std::fprintf(stderr, "pair_probe: pair_run bad n=%d (expected 0..%d)\n", n, kMaxN);
        return -1;
    }
    for (int i = 0; i < n; ++i) {
        if (!slots || !slots[i]) {
            std::fprintf(stderr, "pair_probe: pair_run null slots[%d]\n", i);
            return -1;
        }
        if (!ids || ids[i] < 0 || ids[i] >= kMaxIds) {
            std::fprintf(stderr, "pair_probe: pair_run bad ids[%d]=%d (expected 0..%d)\n",
                         i, ids ? ids[i] : -1, kMaxIds - 1);
            return -1;
        }
    }

    // Cache independent CPU expected results before touching the GPU so the timed
    // kernel/barrier path is not inflated by first-use scalar expected computation.
    if (verify) {
        for (int i = 0; i < n; ++i) {
            int err = ensure_expected(c, ids[i]);
            if (err) return err;
        }
    }

    if (n > 0) {
        PAIR_CHECK(hipMemcpy(c->d_slots, slots,
                             static_cast<size_t>(n) * sizeof(const void*),
                             hipMemcpyHostToDevice));
        pair_matvec_kernel<<<dim3(kSlotRows, static_cast<unsigned>(n)),
                             kThreads, 0, c->stream>>>(c->d_slots, c->d_x, c->d_out);
        hipError_t launch_err = hipGetLastError();
        if (launch_err != hipSuccess)
            return hip_fail("pair_matvec_kernel launch", launch_err, __FILE__, __LINE__);
    }

    PAIR_CHECK(hipStreamSynchronize(c->stream));
    hipError_t tail_err = hipGetLastError();
    if (tail_err != hipSuccess)
        return hip_fail("hipGetLastError after sync", tail_err, __FILE__, __LINE__);

    if (verify && n > 0) {
        PAIR_CHECK(hipMemcpy(c->h_out, c->d_out,
                             static_cast<size_t>(n) * kSlotRows * sizeof(int32_t),
                             hipMemcpyDeviceToHost));
        int bad = 0;
        for (int i = 0; i < n; ++i) {
            const int32_t* got = c->h_out + static_cast<size_t>(i) * kSlotRows;
            const int32_t* exp = c->expected[ids[i]];
            for (int row = 0; row < kSlotRows; ++row) {
                if (got[row] != exp[row]) {
                    if (bad < 8)
                        std::fprintf(stderr,
                                     "pair_probe: mismatch i=%d id=%d row=%d got=%d expected=%d\n",
                                     i, ids[i], row, got[row], exp[row]);
                    ++bad;
                }
            }
        }
        if (bad) {
            std::fprintf(stderr, "pair_probe: verify failed: %d mismatched rows of %d\n",
                         bad, n * kSlotRows);
            return -1;
        }
    }
    return 0;
}

extern "C" int pair_destroy(void* ctx) {
    PairCtx* c = static_cast<PairCtx*>(ctx);
    if (!c) return 0;
    int err = 0;
    auto check = [&](const char* what, hipError_t e) {
        if (e != hipSuccess) {
            hip_fail(what, e, __FILE__, __LINE__);
            if (!err) err = -static_cast<int>(e);
        }
    };
    if (c->d_out) check("hipFree(d_out)", hipFree(c->d_out));
    if (c->d_slots) check("hipFree(d_slots)", hipFree(c->d_slots));
    if (c->d_x) check("hipFree(d_x)", hipFree(c->d_x));
    if (c->stream) check("hipStreamDestroy", hipStreamDestroy(c->stream));
    std::free(c->h_out);
    delete c;
    return err;
}
