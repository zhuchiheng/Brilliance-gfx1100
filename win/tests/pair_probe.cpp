/* Brilliance (runbook row pair-probe): isolated four-rank Windows HIP prototype for DS41TRACE
 * host-expert pair sharing. Launched by an external harness with HIP_VISIBLE_DEVICES set to the
 * one or two cards this process serves; each process hosts one or two global ranks (0..3).
 *
 * Named 64 MiB sections (eight 8 MiB immutable slots per owner) are mapped once per process with
 * rad_dev_map_shared. Only the owning rank fills its section before the initial process barrier.
 * Each rank thread selects its own bus-verified device with rad_dev_set, translates the mapped
 * views through rad_dev_device_ptr and checks them against hipHostGetDevicePointer, and hands the
 * HIP kernel only device addresses. No raw host pointers ever reach a kernel.
 *
 * The BRT gate is passed by rad_dev_count() before any direct HIP call in this process.
 *
 * Usage: pair_probe <nonce> <ranksCSV> <busCSV> <mode> <routeFile> <repeats>
 *   mode: private | oneway | bidir; repeats: 0..1000 (0 = verification only).
 *   route line: step layer h0 h1 h2 h3 a0 a1 a2 a3
 *     h_i: owner i's host expert count (0..8); a_i: owner i's first slots executed on partner
 *     rank i XOR 2 instead (0 <= a_i <= h_i), at most one direction per pair (0/2 or 1/3).
 *     Slots h_i..7 are not host experts.
 */
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include "../../abi/rad_device.h"

#include <hip/hip_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

/* Implemented by the sibling TU win/tests/pair_probe_kernel.hip. No shared header by contract. */
extern "C" void pair_fill(void* host, int owner);
extern "C" void* pair_create();
extern "C" int pair_run(void* ctx, const void* const* slots, const int* ids, int n, int verify);
extern "C" int pair_destroy(void* ctx);

namespace {

constexpr int kRankCount = 4;
constexpr int kSlots = 8;
constexpr int64_t kSlotBytes = 8388608;
constexpr int64_t kOwnerBytes = kSlotBytes * kSlots;
constexpr int kBarrierSeconds = 600;
constexpr int kMaxRepeats = 1000;
constexpr int kMaxLines = 100000;
constexpr uint64_t kMaxTimingSlots = 2000000;

enum Mode { kPrivate, kOneway, kBidir };
enum ErrorCode {
    kErrArgs = 2,
    kErrDevice = 3,
    kErrPci = 4,
    kErrMap = 5,
    kErrRoute = 6,
    kErrControl = 7,
    kErrBarrier = 8,
    kErrSetup = 9,
    kErrOther = 90,
    kErrTimeout = 99
};

/* One cache line per rank keeps the Interlocked epochs independent across processes. */
struct alignas(64) RankSlot {
    LONG epoch;
    LONG status;
    LONG pad[14];
};
static_assert(sizeof(RankSlot) == 64, "control slots must not share a cache line");

struct Ctrl {
    RankSlot slot[kRankCount];
};

/* Acquire load of a peer-published flag; no write cycle on the polling path. */
LONG load_acquire(const LONG& v) {
    return std::atomic_ref<const LONG>(v).load(std::memory_order_acquire);
}

struct CtrlGuard {
    HANDLE h = nullptr;
    Ctrl* p = nullptr;
    ~CtrlGuard() {
        if (p) (void)UnmapViewOfFile(p);
        if (h) (void)CloseHandle(h);
    }
};

struct RouteLine {
    int step = 0;
    int layer = 0;
    int h[kRankCount] = {};
    int a[kRankCount] = {};
};

struct RankArg {
    int rank = -1;
    int device = -1;
    int bus = -1;
    int repeats = 0;
    int epoch = 0;
    int error = 0;
    uint64_t assignments = 0;
    uint64_t bytes = 0;
    Ctrl* ctrl = nullptr;
    void* ctx = nullptr;
    void* section[kRankCount] = {};
    const void* base[kRankCount] = {};
    const std::vector<RouteLine>* lines = nullptr;
    double* raw_us = nullptr;
};

/* Monotonic epochs, published with full-fence InterlockedExchange. A nonzero status aborts the
 * barrier without waiting for the other ranks; spin with YieldProcessor and occasional
 * SwitchToThread (no Sleep), so barriers add no millisecond-scale quantization. */
int barrier(Ctrl* c, int rank, int epoch, int code) {
    if (code != 0) (void)InterlockedExchange(&c->slot[rank].status, code);
    (void)InterlockedExchange(&c->slot[rank].epoch, epoch);
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::seconds(kBarrierSeconds);
    unsigned spins = 0;
    for (;;) {
        int bad = 0;
        bool all = true;
        for (int r = 0; r < kRankCount; ++r) {
            const LONG st = load_acquire(c->slot[r].status);
            if (st != 0) {
                bad = static_cast<int>(st);
                break;
            }
            if (load_acquire(c->slot[r].epoch) < epoch) all = false;
        }
        if (bad != 0) return bad;
        if (all) return 0;
        if (std::chrono::steady_clock::now() >= deadline) return kErrTimeout;
        for (int k = 0; k < 32; ++k) YieldProcessor();
        if ((++spins & 7u) == 0) SwitchToThread();
    }
}

void abort_all(Ctrl* c, int code) {
    if (!c) return;
    for (int r = 0; r < kRankCount; ++r) {
        (void)InterlockedExchange(&c->slot[r].status, code);
        (void)InterlockedExchange(&c->slot[r].epoch, 1);
    }
}

bool parse_long(const std::string& s, long& v) {
    if (s.empty()) return false;
    char* end = nullptr;
    errno = 0;
    const long x = std::strtol(s.c_str(), &end, 10);
    if (errno != 0 || end != s.c_str() + s.size()) return false;
    v = x;
    return true;
}

bool parse_csv(const char* s, int* out, int& count, bool is_rank) {
    count = 0;
    bool seen[kRankCount] = {};
    const std::string text(s ? s : "");
    size_t at = 0;
    for (;;) {
        const size_t comma = text.find(',', at);
        const std::string tok = text.substr(at, comma == std::string::npos
                                                   ? std::string::npos : comma - at);
        long v = 0;
        if (!parse_long(tok, v)) return false;
        if (is_rank) {
            if (v < 0 || v >= kRankCount || seen[static_cast<int>(v)]) return false;
            seen[static_cast<int>(v)] = true;
        } else {
            if (v < 0 || v > 0xFFFF) return false;
        }
        if (count >= kRankCount) return false;
        out[count++] = static_cast<int>(v);
        if (comma == std::string::npos) break;
        at = comma + 1;
    }
    return count >= 1;
}

bool valid_nonce(const std::string& s) {
    if (s.empty() || s.size() > 64) return false;
    for (char c : s) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') ||
                        (c >= 'A' && c <= 'Z') || c == '_' || c == '-';
        if (!ok) return false;
    }
    return true;
}

/* hipDeviceGetPCIBusId yields e.g. "0000:06:00.0"; extract the bus field as hex. */
bool bus_from_pci(const char* id, int& bus) {
    if (!id) return false;
    const char* first = std::strchr(id, ':');
    if (!first) return false;
    const char* p = first + 1;
    const char* second = std::strchr(p, ':');
    if (!second || second == p) return false;
    int v = 0;
    int digits = 0;
    for (; p < second; ++p) {
        int d = -1;
        if (*p >= '0' && *p <= '9') d = *p - '0';
        else if (*p >= 'a' && *p <= 'f') d = *p - 'a' + 10;
        else if (*p >= 'A' && *p <= 'F') d = *p - 'A' + 10;
        else return false;
        v = v * 16 + d;
        if (v > 0xFFFF) return false;
        ++digits;
    }
    if (digits == 0) return false;
    bus = v;
    return true;
}

bool load_routes(const char* path, Mode mode, std::vector<RouteLine>& lines,
                 std::string& why) {
    std::ifstream in(path);
    if (!in) {
        why = "cannot open route file";
        return false;
    }
    std::string raw;
    while (std::getline(in, raw)) {
        const size_t first = raw.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) continue;
        std::istringstream ss(raw.substr(first));
        long v[10] = {};
        for (int k = 0; k < 10; ++k) {
            if (!(ss >> v[k])) {
                why = "route line has fewer than 10 integers";
                return false;
            }
        }
        long extra = 0;
        if (ss >> extra) {
            why = "route line has trailing garbage";
            return false;
        }
        RouteLine ln;
        ln.step = static_cast<int>(v[0]);
        ln.layer = static_cast<int>(v[1]);
        if (v[0] < 0 || v[0] > 1000000000 || v[1] < 0 || v[1] > 1000000000) {
            why = "route step/layer out of range";
            return false;
        }
        for (int r = 0; r < kRankCount; ++r) {
            ln.h[r] = static_cast<int>(v[2 + r]);
            ln.a[r] = static_cast<int>(v[6 + r]);
            if (v[2 + r] < 0 || v[2 + r] > kSlots || v[6 + r] < 0 ||
                v[6 + r] > kSlots || v[6 + r] > v[2 + r]) {
                why = "route h/a out of range (need 0 <= a <= h <= 8)";
                return false;
            }
        }
        if (mode == kPrivate && (ln.a[0] || ln.a[1] || ln.a[2] || ln.a[3])) {
            why = "private mode requires all a_i = 0";
            return false;
        }
        if (mode == kOneway && (ln.a[1] || ln.a[2])) {
            why = "oneway mode requires a1 = a2 = 0";
            return false;
        }
        if ((ln.a[0] > 0 && ln.a[2] > 0) || (ln.a[1] > 0 && ln.a[3] > 0)) {
            why = "both directions on one pair (0/2 or 1/3) are not allowed";
            return false;
        }
        lines.push_back(ln);
        if (lines.size() > kMaxLines) {
            why = "route file has too many lines";
            return false;
        }
    }
    if (lines.empty()) {
        why = "route file has no lines";
        return false;
    }
    return true;
}

int build_slots(const RankArg& a, const RouteLine& ln, const void* slots[16], int ids[16]) {
    int n = 0;
    const int partner = a.rank ^ 2;
    const unsigned char* own = static_cast<const unsigned char*>(a.base[a.rank]);
    for (int s = ln.a[a.rank]; s < ln.h[a.rank]; ++s) {
        slots[n] = own + static_cast<size_t>(s) * kSlotBytes;
        ids[n] = a.rank * kSlots + s;
        ++n;
    }
    const unsigned char* peer = static_cast<const unsigned char*>(a.base[partner]);
    for (int s = 0; s < ln.a[partner]; ++s) {
        slots[n] = peer + static_cast<size_t>(s) * kSlotBytes;
        ids[n] = partner * kSlots + s;
        ++n;
    }
    return n;
}

struct CtxGuard {
    RankArg& a;
    ~CtxGuard() {
        if (a.ctx) {
            const int d = pair_destroy(a.ctx);
            a.ctx = nullptr;
            if (d != 0 && a.error == 0) a.error = d;
        }
    }
};

struct RankGuard {
    RankArg& a;
    int code = 0;
    bool published = false;
    bool drained = false;
    ~RankGuard() {
        if (code == 0 && !drained) code = kErrOther;
        if (code != 0 && !published) {
            published = true;
            (void)barrier(a.ctrl, a.rank, ++a.epoch, code);
        }
        if (a.error == 0) a.error = code;
    }
    void fail(int c) {
        code = c;
        published = true;
        (void)barrier(a.ctrl, a.rank, ++a.epoch, code);
    }
    void sync() {
        const int rc = barrier(a.ctrl, a.rank, ++a.epoch, 0);
        if (rc != 0) {
            code = rc;
            published = true;
            if (rc == kErrTimeout) (void)barrier(a.ctrl, a.rank, ++a.epoch, rc);
        }
    }
};

void run_rank(RankArg& a) {
    CtxGuard cx{a};
    RankGuard g{a};
    auto execute = [&](const RouteLine& ln, int verify) -> bool {
        const void* slots[16];
        int ids[16];
        const int n = build_slots(a, ln, slots, ids);
        if (pair_run(a.ctx, slots, ids, n, verify) != 0) return false;
        a.assignments += static_cast<uint64_t>(n);
        a.bytes += static_cast<uint64_t>(n) * static_cast<uint64_t>(kSlotBytes);
        return true;
    };
    if (rad_dev_set(a.device) != RAD_OK) { g.fail(kErrDevice); return; }
    char id[64] = {};
    if (hipDeviceGetPCIBusId(id, static_cast<int>(sizeof id), a.device) != hipSuccess) {
        g.fail(kErrPci); return;
    }
    int seen_bus = -1;
    if (!bus_from_pci(id, seen_bus) || seen_bus != a.bus) { g.fail(kErrPci); return; }
    for (int o = 0; o < kRankCount; ++o) {
        if (!a.section[o]) continue;
        void* dp = rad_dev_device_ptr(a.section[o]);
        void* expected = nullptr;
        if (hipHostGetDevicePointer(&expected, a.section[o], 0) != hipSuccess) {
            g.fail(kErrSetup); return;
        }
        if (!dp || dp != expected) { g.fail(kErrSetup); return; }
        a.base[o] = dp;
    }
    a.ctx = pair_create();
    if (!a.ctx) { g.fail(kErrSetup); return; }
    g.sync();
    if (g.code != 0) return;
    /* One untimed verification pass across every route line, including empty assignments. */
    for (const RouteLine& ln : *a.lines) {
        if (!execute(ln, 1)) { g.fail(kErrSetup); return; }
        g.sync();
        if (g.code != 0) return;
    }
    /* Timed reps: rank0's clock spans its work plus the four-rank barrier for each layer.
     * Raw durations are stored in a preallocated array and formatted only after all passes. */
    const size_t nlines = a.lines->size();
    for (int rep = 1; rep <= a.repeats; ++rep) {
        for (size_t idx = 0; idx < nlines; ++idx) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!execute((*a.lines)[idx], 0)) { g.fail(kErrSetup); return; }
            g.sync();
            if (g.code != 0) return;
            if (a.rank == 0 && a.raw_us) {
                const double us = std::chrono::duration<double, std::micro>(
                                      std::chrono::steady_clock::now() - t0).count();
                a.raw_us[static_cast<size_t>(rep - 1) * nlines + idx] = us;
            }
        }
    }
    g.sync();
    if (g.code != 0) return;
    g.drained = true;
}

int fail(const char* what) {
    std::fprintf(stderr, "E pair_probe: %s\n", what);
    return 1;
}

int run(int argc, char** argv) {
    /* First device call in the process: passes the BRT gate before any direct HIP call. */
    const int visible = rad_dev_count();

    if (argc != 7) {
        std::fprintf(stderr,
                     "usage: pair_probe <nonce> <ranksCSV> <busCSV> <mode> <routeFile> <repeats>\n");
        return kErrArgs;
    }
    const std::string nonce(argv[1]);
    if (!valid_nonce(nonce)) return fail("invalid nonce");

    /* Named control memory for the four-rank epoch barrier, opened before any work that could
     * fail so peers learn of an abort immediately instead of waiting out the barrier. */
    const std::string ctrl_name = "Local\\pair_probe_ctrl_" + nonce;
    CtrlGuard ctrl;
    auto abort = [&](const char* what, int code) -> int {
        abort_all(ctrl.p, code);
        return fail(what);
    };

    ctrl.h = CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0,
                                static_cast<DWORD>(sizeof(Ctrl)), ctrl_name.c_str());
    if (!ctrl.h) return fail("CreateFileMappingA for control failed");
    ctrl.p = static_cast<Ctrl*>(MapViewOfFile(ctrl.h, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(Ctrl)));
    if (!ctrl.p) return fail("MapViewOfFile for control failed");

    if (visible < 1 || visible > 2) return abort("expected 1 or 2 visible HIP devices", kErrDevice);

    int ranks[kRankCount] = {};
    int buses[kRankCount] = {};
    int nlocal = 0;
    int nbus = 0;
    if (!parse_csv(argv[2], ranks, nlocal, true)) return abort("invalid ranksCSV", kErrArgs);
    if (!parse_csv(argv[3], buses, nbus, false) || nbus != nlocal)
        return abort("invalid busCSV or rank/bus count mismatch", kErrArgs);
    if (nlocal != visible) return abort("visible device count must equal local rank count", kErrPci);
    if (nlocal == 2 && (ranks[0] ^ 2) != ranks[1])
        return abort("two local ranks must form a pair (0,2) or (1,3)", kErrArgs);

    const std::string mode_str(argv[4]);
    Mode mode = kPrivate;
    if (mode_str == "private") mode = kPrivate;
    else if (mode_str == "oneway") mode = kOneway;
    else if (mode_str == "bidir") mode = kBidir;
    else return abort("invalid mode (want private, oneway or bidir)", kErrArgs);

    long reps_long = 0;
    if (!parse_long(argv[6], reps_long) || reps_long < 0 || reps_long > kMaxRepeats)
        return abort("invalid repeats (want 0..1000)", kErrArgs);
    const int repeats = static_cast<int>(reps_long);

    std::vector<RouteLine> lines;
    std::string why;
    if (!load_routes(argv[5], mode, lines, why)) return abort(why.c_str(), kErrRoute);
    if (static_cast<uint64_t>(lines.size()) * static_cast<uint64_t>(repeats) > kMaxTimingSlots)
        return abort("route lines x repeats exceeds the timing buffer cap", kErrArgs);

    /* The pagefile-backed control mapping is zero-initialized by Windows and shared across
     * processes; never reset status or epochs here, or a peer's abort could be cleared. */

    /* Map bus -> HIP ordinal by PCI id, never by ordinal position: HIP can reorder visible cards. */
    struct BusDev {
        int bus;
        int dev;
    };
    std::vector<BusDev> bus_dev;
    for (int d = 0; d < visible; ++d) {
        char id[64] = {};
        if (hipDeviceGetPCIBusId(id, static_cast<int>(sizeof id), d) != hipSuccess)
            return abort("hipDeviceGetPCIBusId failed", kErrPci);
        int bus = -1;
        if (!bus_from_pci(id, bus)) return abort("could not parse PCI bus id", kErrPci);
        bus_dev.push_back({bus, d});
    }
    int devices[kRankCount] = {};
    for (int i = 0; i < nlocal; ++i) {
        int dev = -1;
        for (const BusDev& e : bus_dev) if (e.bus == buses[i]) dev = e.dev;
        if (dev < 0) {
            std::fprintf(stderr, "E pair_probe: rank %d expected bus %d, no visible device matches\n",
                         ranks[i], buses[i]);
            return abort("device bus misroute", kErrPci);
        }
        devices[i] = dev;
    }

    /* Each local rank reads its own section plus its partner's first a slots when any line moves
     * slots that way. Each needed owner is mapped once per process, shared across local ranks. */
    bool need[kRankCount] = {};
    for (int i = 0; i < nlocal; ++i) need[ranks[i]] = true;
    for (const RouteLine& ln : lines) {
        for (int i = 0; i < nlocal; ++i) {
            const int partner = ranks[i] ^ 2;
            if (ln.a[partner] > 0) need[partner] = true;
        }
    }

    void* sections[kRankCount] = {};
    auto unmap_all = [&]() {
        for (int o = 0; o < kRankCount; ++o) {
            if (sections[o]) {
                rad_dev_free(sections[o], RAD_MEM_HOST_MAPPED);
                sections[o] = nullptr;
            }
        }
    };

    for (int o = 0; o < kRankCount; ++o) {
        if (!need[o]) continue;
        const std::string name = "Local\\pair_probe_slot_" + nonce + "_o" + std::to_string(o);
        int created = 0;
        sections[o] = rad_dev_map_shared(name.c_str(), kOwnerBytes, &created);
        if (!sections[o]) {
            abort_all(ctrl.p, kErrMap);
            unmap_all();
            return fail("rad_dev_map_shared failed");
        }
    }
    /* Immutable content is loaded by the owning rank only, before the initial barrier. */
    for (int i = 0; i < nlocal; ++i) pair_fill(sections[ranks[i]], ranks[i]);

    std::vector<double> raw_us;
    bool local_rank0 = false;
    for (int i = 0; i < nlocal; ++i) if (ranks[i] == 0) local_rank0 = true;
    if (local_rank0 && repeats > 0)
        raw_us.assign(lines.size() * static_cast<size_t>(repeats), 0.0);

    RankArg args[kRankCount] = {};
    std::thread workers[kRankCount];
    int started = 0;
    for (int i = 0; i < nlocal; ++i) {
        RankArg& a = args[started];
        a.rank = ranks[i];
        a.device = devices[i];
        a.bus = buses[i];
        a.repeats = repeats;
        a.ctrl = ctrl.p;
        a.lines = &lines;
        a.raw_us = (a.rank == 0 && repeats > 0) ? raw_us.data() : nullptr;
        for (int o = 0; o < kRankCount; ++o) a.section[o] = sections[o];
        try {
            workers[started] = std::thread(run_rank, std::ref(a));
            ++started;
        } catch (...) {
            abort_all(ctrl.p, kErrOther);
            fail("std::thread creation failed");
            break;
        }
    }
    for (int i = 0; i < started; ++i) {
        if (workers[i].joinable()) workers[i].join();
    }

    int err = 0;
    if (started != nlocal) err = kErrOther;
    uint64_t expected[kRankCount] = {};
    for (const RouteLine& ln : lines) {
        for (int r = 0; r < kRankCount; ++r) {
            expected[r] += static_cast<uint64_t>(1 + repeats) *
                           static_cast<uint64_t>((ln.h[r] - ln.a[r]) + ln.a[r ^ 2]);
        }
    }
    for (int i = 0; i < started; ++i) {
        if (args[i].error != 0) err = args[i].error;
        if (args[i].assignments != expected[args[i].rank] ||
            args[i].bytes != args[i].assignments * static_cast<uint64_t>(kSlotBytes)) {
            std::fprintf(stderr, "E pair_probe: rank %d assignment total %llu (expected %llu)\n",
                         args[i].rank, static_cast<unsigned long long>(args[i].assignments),
                         static_cast<unsigned long long>(expected[args[i].rank]));
            err = kErrSetup;
        }
    }
    /* Mappings and control memory stay alive until every rank has drained (or aborted);
     * CtrlGuard releases the control mapping and handle on return. */
    unmap_all();

    if (err != 0) {
        std::fprintf(stderr, "E pair_probe: run failed with code %d\n", err);
        return 1;
    }
    std::string out;
    if (local_rank0) {
        for (int rep = 1; rep <= repeats; ++rep) {
            for (size_t idx = 0; idx < lines.size(); ++idx) {
                char buf[160];
                const int len = std::snprintf(buf, sizeof buf,
                                              "PAIR_TIME rep=%d step=%d layer=%d us=%.3f\n",
                                              rep, lines[idx].step, lines[idx].layer,
                                              raw_us[static_cast<size_t>(rep - 1) * lines.size() + idx]);
                if (len > 0) out.append(buf, static_cast<size_t>(len));
            }
        }
    }
    for (int i = 0; i < started; ++i) {
        char buf[192];
        const int len = std::snprintf(buf, sizeof buf,
                                      "PAIR_RANK rank=%d bus=%d assignments=%llu bytes=%llu\n",
                                      args[i].rank, args[i].bus,
                                      static_cast<unsigned long long>(args[i].assignments),
                                      static_cast<unsigned long long>(args[i].bytes));
        if (len > 0) out.append(buf, static_cast<size_t>(len));
    }
    if (!out.empty()) {
        (void)std::fwrite(out.data(), 1, out.size(), stdout);
        (void)std::fflush(stdout);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "E pair_probe: %s\n", e.what());
        return 1;
    } catch (...) {
        return fail("unexpected exception");
    }
}
