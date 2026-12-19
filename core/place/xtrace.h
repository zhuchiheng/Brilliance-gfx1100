/* xtrace.h -- BRT M1: why the mover reads an expert from the model file.
 *
 * Opt-in and bounded. Off (the default) the mover holds a null pointer and each hook is one
 * branch. On, the mover records every residency transition that can leave a unit without an
 * in-memory copy (a pool eviction, a hot-cache drop, a slab drop, a stager rollback) and every
 * expert weight it fills from the model file or the RAM store, and joins each read to the unit's
 * last transition: an initial drive miss (the plan put the unit on the drive and nothing moved it
 * since: the true capacity miss), an initial RAM-store unit (the plan put it on the file tier but
 * the RAM store holds it), a reread after a named drop, or unexplained (the unit was last seen
 * holding a memory copy, or was never on the file tier, so a transition went unrecorded). The join
 * lives in the per-unit table, which never drops; the event ring keeps the first `capacity`
 * records unsampled and counts the rest as dropped, so a read whose transition record was dropped
 * is counted as lost evidence rather than silently attributed.
 *
 * Memory is diagnostic and hard-capped: bind() sizes the ring, the per-unit table and the
 * descriptions together, metadata included, against `max_bytes` (kMaxBytes by default), clamps
 * the ring to what fits and refuses (returns false, allocates nothing) when the per-unit table
 * alone does not fit. Allocation is nothrow; nothing allocates, locks or throws after bind().
 * Emission takes one relaxed fetch_add for the ticket and one release store for the slot's ready
 * flag, so any thread may emit; the mover emits from its rank thread after the relay workers have
 * joined. Nothing here changes what the mover places, reads or publishes.
 *
 * Byte accounting matches MoverStats exactly, so a trace reconciles to the counters for the same
 * interval (reconcile()): file reads and bytes against ssd_reads / ssd_bytes, RAM-store copies
 * against ram_weights / ram_bytes, evictions against pool_evictions. Load-time reads
 * (build_ram_store) are not post-load expert traffic and are not traced; mapped (zero-copy mmap)
 * access is not observable here, and the dump names both as untraced. */
#pragma once
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <new>
#include <vector>

namespace rad {

/* Why a unit has no memory copy, as last recorded. */
enum class XCause : uint8_t {
    None = 0,      /* nothing recorded since bind */
    Initial,       /* placed on the drive by the plan (capacity), never moved since */
    InitialRam,    /* placed on the file tier by the plan, held by the RAM store, never moved */
    Resident,      /* last transition gave it a memory copy (deposit, hot admit) */
    PoolEvict,     /* a full pool relabelled it to the file tier for a deposit */
    HotDrop,       /* the hot VRAM cache dropped it (copyless demotion) */
    SlabDrop,      /* drop_slab gave up its slot with the container as its copy */
    Rollback,      /* a failed file read undid its admission or deposit */
    Unexplained,   /* a read found no transition that explains it */
    kCount
};

/* What a record is. Transitions first, then the two read kinds. */
enum class XKind : uint8_t {
    Deposit = 0, Admit, PoolEvict, HotDrop, SlabDrop, Rollback, FileRead, RamCopy, kCount
};

/* Where a read's bytes came from. */
enum class XSource : uint8_t {
    None = 0,
    Direct,        /* O_DIRECT window read of the stored form (stage_file_units) */
    Relaid,        /* planes read from the drive and relaid on the read (stage_relay) */
    Stage,         /* the swap stager's blocking ring read (resolve_stage_source) */
    Ram,           /* copied out of the RAM store: no drive read */
    kCount
};

inline const char* xcause_name(XCause c) {
    static const char* const n[] = { "none", "initial", "initial_ram", "resident", "pool_evict",
                                     "hot_drop", "slab_drop", "rollback", "unexplained" };
    static_assert(sizeof n / sizeof n[0] == (size_t)XCause::kCount, "cause names");
    return (size_t)c < sizeof n / sizeof n[0] ? n[(size_t)c] : "?";
}
inline const char* xkind_name(XKind k) {
    static const char* const n[] = { "deposit", "admit", "pool_evict", "hot_drop", "slab_drop",
                                     "rollback", "file_read", "ram_copy" };
    static_assert(sizeof n / sizeof n[0] == (size_t)XKind::kCount, "kind names");
    return (size_t)k < sizeof n / sizeof n[0] ? n[(size_t)k] : "?";
}
inline const char* xsource_name(XSource s) {
    static const char* const n[] = { "none", "direct", "relaid", "stage", "ram" };
    static_assert(sizeof n / sizeof n[0] == (size_t)XSource::kCount, "source names");
    return (size_t)s < sizeof n / sizeof n[0] ? n[(size_t)s] : "?";
}

/* One record. `seq` is 1-based and dense over everything emitted, dropped or not, so a gap in a
 * dump is visible and `cause_seq` > capacity means the joined transition was dropped. */
struct XEvent {
    uint64_t seq = 0;
    uint64_t cause_seq = 0;     /* reads: the transition joined to; 0 for an initial read */
    int64_t  bytes = 0;
    int32_t  unit = -1;
    int32_t  weight = -1;       /* rad_weight, or -1 for a unit-level record */
    int32_t  dispatch = -1;
    int16_t  layer = -1, expert = -1;
    int16_t  rank = -1;
    XKind    kind = XKind::FileRead;
    XCause   cause = XCause::None;
    XSource  source = XSource::None;
    uint8_t  backed = 0;        /* transitions: every weight had a RAM-store copy; reads: likewise */
};

struct XTotals {
    uint64_t emitted = 0, kept = 0, dropped = 0;
    uint64_t transitions[(size_t)XKind::kCount] = {};
    uint64_t file_reads = 0, file_bytes = 0;            /* compare ssd_reads / ssd_bytes */
    uint64_t ram_copies = 0, ram_bytes = 0;             /* compare ram_weights / ram_bytes */
    uint64_t reads_by_cause[(size_t)XCause::kCount] = {};   /* file reads only */
    uint64_t bytes_by_cause[(size_t)XCause::kCount] = {};
    uint64_t ram_by_cause[(size_t)XCause::kCount] = {};     /* RAM-store copies */
    uint64_t reads_by_source[(size_t)XSource::kCount] = {};
    uint64_t bytes_by_source[(size_t)XSource::kCount] = {};
    /* File reads of a unit evicted while backed by the RAM store (avoidable by source choice)
     * and while unbacked (the eviction destroyed its last memory copy). */
    uint64_t reads_backed_victim = 0, reads_unbacked_victim = 0;
    /* RAM-store copies that served an evicted unit: an eviction that cost no drive read. */
    uint64_t ram_after_evict = 0;
    /* File reads whose joined transition record was dropped from the ring. */
    uint64_t lost_evidence = 0;
};

/* The counters the trace reconciles against, as MoverStats names them (a copy keeps this header
 * free of mover.h). */
struct XCounters {
    uint64_t ssd_reads = 0, ssd_bytes = 0, ram_weights = 0, ram_bytes = 0, pool_evictions = 0;
};

struct XReconcile {
    bool reads_ok = false, bytes_ok = false, ram_ok = false, evict_ok = false;
    bool complete = false;       /* nothing dropped, no lost evidence, nothing unexplained */
    bool ok() const { return reads_ok && bytes_ok && ram_ok && evict_ok && complete; }
};

/* Per-unit description bind() needs: what the plan placed where. */
struct XUnitDesc {
    int16_t layer = -1, expert = -1;
    bool    initial_file = false;   /* the plan put it on the file tier */
    bool    initial_ram = false;    /* ... and the RAM store holds it (MoveUnit::ram_held) */
};

/* Who wrote a dump, so dumps of different processes, ranks, devices and sessions never collide
 * and each reconciles against its own counters. */
struct XDumpInfo {
    long long pid = -1, session = -1, instance = -1;
    int device = -1;
    bool have_counters = false;
    XCounters now, base;
};

class ResidencyTrace {
public:
    /* The diagnostic's hard ceiling, ring and metadata together. */
    static constexpr size_t kMaxBytes = (size_t)64 << 20;
    static constexpr size_t kMaxRecords = (size_t)1 << 24;

    /* BRILLIANCE_XTRACE_EVENTS: decimal digits only (no sign, space, suffix or overflow),
     * 1..kMaxRecords. Anything else is refused and the trace stays off. */
    static bool parse_count(const char* s, size_t* out) {
        if (!s || !*s || !out) return false;
        uint64_t v = 0;
        for (const char* p = s; *p; ++p) {
            if (*p < '0' || *p > '9') return false;
            v = v * 10 + (uint64_t)(*p - '0');
            if (v > (uint64_t)kMaxRecords) return false;
        }
        if (v == 0) return false;
        *out = (size_t)v;
        return true;
    }

    /* Bytes a bind of `units` units and `cap` records allocates, metadata included. */
    static size_t bytes_for(size_t units, size_t cap) {
        return sizeof(ResidencyTrace) + units * kUnitBytes + cap * kRecordBytes;
    }

    /* Sizes everything; the only allocation, nothrow and capped at `max_bytes`. The ring is
     * clamped to what fits beside the per-unit table; false (and nothing held) when the table
     * alone, or one record beside it, does not fit, or an allocation fails. */
    bool bind(const std::vector<XUnitDesc>& units, size_t capacity, int rank,
              size_t max_bytes = kMaxBytes) {
        reset();
        const size_t n = units.size();
        if (n > (max_bytes - std::min(max_bytes, sizeof(ResidencyTrace))) / kUnitBytes) return false;
        const size_t room = max_bytes - std::min(max_bytes, bytes_for(n, 0));
        const size_t cap = std::min({ std::max<size_t>(capacity, 1), room / kRecordBytes,
                                      kMaxRecords });
        if (cap == 0) return false;
        ring_.reset(new (std::nothrow) XEvent[cap]);
        ready_.reset(new (std::nothrow) std::atomic<uint8_t>[cap]);
        desc_.reset(new (std::nothrow) XUnitDesc[n ? n : 1]);
        cause_.reset(new (std::nothrow) std::atomic<uint8_t>[n ? n : 1]);
        backed_.reset(new (std::nothrow) std::atomic<uint8_t>[n ? n : 1]);
        last_.reset(new (std::nothrow) std::atomic<uint64_t>[n ? n : 1]);
        if (!ring_ || !ready_ || !desc_ || !cause_ || !backed_ || !last_) { reset(); return false; }
        rank_ = (int16_t)rank;
        cap_ = cap;
        requested_ = capacity;
        n_ = n;
        for (size_t i = 0; i < cap_; ++i) ready_[i].store(0, std::memory_order_relaxed);
        for (size_t u = 0; u < n_; ++u) {
            desc_[u] = units[u];
            const XCause c = !units[u].initial_file ? XCause::None
                             : units[u].initial_ram ? XCause::InitialRam : XCause::Initial;
            cause_[u].store((uint8_t)c, std::memory_order_relaxed);
            backed_[u].store(units[u].initial_ram ? 1 : 0, std::memory_order_relaxed);
            last_[u].store(0, std::memory_order_relaxed);
        }
        next_.store(0, std::memory_order_relaxed);
        for (auto& a : c_) a.store(0, std::memory_order_relaxed);
        return true;
    }
    bool   bound() const { return cap_ > 0 && ring_ != nullptr; }
    size_t capacity() const { return cap_; }
    size_t requested() const { return requested_; }
    size_t units() const { return n_; }
    size_t held_bytes() const { return bound() ? bytes_for(n_, cap_) : 0; }
    int    rank() const { return rank_; }
    void   set_dispatch(int d) { dispatch_.store(d, std::memory_order_relaxed); }

    /* A transition of `unit`. `backed`: every weight of the unit had a RAM-store copy. */
    void transition(XKind k, int32_t unit, int64_t bytes, bool backed) {
        if (!bound() || !valid(unit) || (uint8_t)k >= (uint8_t)XKind::FileRead) return;
        XEvent e = base(unit);
        e.kind = k;
        e.bytes = bytes;
        e.backed = backed ? 1 : 0;
        e.cause = after(k);
        const uint64_t seq = emit(e);
        cause_[(size_t)unit].store((uint8_t)e.cause, std::memory_order_relaxed);
        backed_[(size_t)unit].store(e.backed, std::memory_order_relaxed);
        last_[(size_t)unit].store(seq, std::memory_order_relaxed);
        add(kTrans + (size_t)k, 1);
    }

    /* The cause a read of `unit` would be attributed to now, and the transition it joins to.
     * The mover captures this when it decides a read (before that read's own deposit or admit
     * transition) and passes it to read() when the read is counted. */
    struct Join { uint64_t seq = 0; XCause cause = XCause::None; uint8_t backed = 0; };
    Join join(int32_t unit) const {
        Join j;
        if (!bound() || !valid(unit)) { j.cause = XCause::Unexplained; return j; }
        j.cause = (XCause)cause_[(size_t)unit].load(std::memory_order_relaxed);
        j.seq = last_[(size_t)unit].load(std::memory_order_relaxed);
        j.backed = backed_[(size_t)unit].load(std::memory_order_relaxed);
        if (j.cause == XCause::None || j.cause == XCause::Resident) j.cause = XCause::Unexplained;
        return j;
    }

    /* One counted fill of `unit` (weight `weight`, or -1 for the whole unit) from `src`. */
    void read(int32_t unit, int32_t weight, int64_t bytes, XSource src, const Join& j) {
        if (!bound() || (size_t)src >= (size_t)XSource::kCount) return;
        const XCause cause = (size_t)j.cause < (size_t)XCause::kCount ? j.cause
                                                                       : XCause::Unexplained;
        XEvent e = base(unit);
        e.kind = src == XSource::Ram ? XKind::RamCopy : XKind::FileRead;
        e.weight = weight;
        e.bytes = bytes;
        e.source = src;
        e.cause = cause;
        e.cause_seq = j.seq;
        e.backed = j.backed;
        emit(e);
        const uint64_t b = (uint64_t)std::max<int64_t>(bytes, 0);
        add(kBySrc + (size_t)src, 1);
        add(kBySrcB + (size_t)src, b);
        if (src == XSource::Ram) {
            add(kRam, 1);
            add(kRamB, b);
            add(kRamByCause + (size_t)cause, 1);
            if (cause == XCause::PoolEvict) add(kRamAfterEvict, 1);
            return;
        }
        add(kFile, 1);
        add(kFileB, b);
        add(kByCause + (size_t)cause, 1);
        add(kByCauseB + (size_t)cause, b);
        if (cause == XCause::PoolEvict) add(j.backed ? kBackedVictim : kUnbackedVictim, 1);
        if (j.seq > cap_) add(kLost, 1);
    }

    XTotals totals() const {
        XTotals t;
        const uint64_t n = next_.load(std::memory_order_acquire);
        t.emitted = n;
        t.kept = std::min<uint64_t>(n, cap_);
        t.dropped = n - t.kept;
        for (size_t k = 0; k < (size_t)XKind::kCount; ++k) t.transitions[k] = get(kTrans + k);
        t.file_reads = get(kFile);
        t.file_bytes = get(kFileB);
        t.ram_copies = get(kRam);
        t.ram_bytes = get(kRamB);
        for (size_t c = 0; c < (size_t)XCause::kCount; ++c) {
            t.reads_by_cause[c] = get(kByCause + c);
            t.bytes_by_cause[c] = get(kByCauseB + c);
            t.ram_by_cause[c] = get(kRamByCause + c);
        }
        for (size_t s = 0; s < (size_t)XSource::kCount; ++s) {
            t.reads_by_source[s] = get(kBySrc + s);
            t.bytes_by_source[s] = get(kBySrcB + s);
        }
        t.reads_backed_victim = get(kBackedVictim);
        t.reads_unbacked_victim = get(kUnbackedVictim);
        t.ram_after_evict = get(kRamAfterEvict);
        t.lost_evidence = get(kLost);
        return t;
    }

    /* The trace against the counters' change over the same interval (`now` - `base`). */
    XReconcile reconcile(const XCounters& now, const XCounters& base) const {
        const XTotals t = totals();
        XReconcile r;
        r.reads_ok = t.file_reads == now.ssd_reads - base.ssd_reads;
        r.bytes_ok = t.file_bytes == now.ssd_bytes - base.ssd_bytes;
        r.ram_ok = t.ram_copies == now.ram_weights - base.ram_weights &&
                   t.ram_bytes == now.ram_bytes - base.ram_bytes;
        r.evict_ok = t.transitions[(size_t)XKind::PoolEvict] ==
                     now.pool_evictions - base.pool_evictions;
        r.complete = t.dropped == 0 && t.lost_evidence == 0 &&
                     t.reads_by_cause[(size_t)XCause::Unexplained] == 0 &&
                     t.ram_by_cause[(size_t)XCause::Unexplained] == 0;
        return r;
    }

    /* Calls f(const XEvent&) for each kept record in order; only slots whose ready flag is set,
     * so a walk taken while another thread emits never reads a half-written slot. No allocation. */
    template <class F> void for_each_record(F&& f) const {
        if (!bound()) return;
        const uint64_t n = std::min<uint64_t>(next_.load(std::memory_order_acquire), cap_);
        for (uint64_t i = 0; i < n; ++i)
            if (ready_[(size_t)i].load(std::memory_order_acquire)) f(ring_[(size_t)i]);
    }

    /* The kept records as a vector (tests and tools; allocates, so never on the hot path or in a
     * destructor -- write_tsv streams with for_each_record instead). */
    std::vector<XEvent> records() const {
        std::vector<XEvent> v;
        for_each_record([&](const XEvent& e) { v.push_back(e); });
        return v;
    }

    /* Tab-separated dump: `#` totals, reconciliation and evidence-gap lines, then one row per kept
     * record, streamed. Never overwrites: an existing `path` is refused (-2). Allocates nothing
     * and does not throw, so a destructor may call it. 0 on success, -1 on an I/O failure. */
    int write_tsv(const char* path, const XDumpInfo* info = nullptr) const noexcept {
        if (!path || !*path) return -1;
        std::FILE* f = std::fopen(path, "wbx");
        if (!f) return errno == EEXIST ? -2 : -1;
        typedef unsigned long long ull;
        const XTotals t = totals();
        const uint64_t unexplained = t.reads_by_cause[(size_t)XCause::Unexplained] +
                                     t.ram_by_cause[(size_t)XCause::Unexplained];
        std::fprintf(f, "# xtrace v2 pid=%lld session=%lld instance=%lld device=%d rank=%d "
                        "units=%llu capacity=%llu requested=%llu held_bytes=%llu cap_bytes=%llu\n",
                     info ? info->pid : -1LL, info ? info->session : -1LL,
                     info ? info->instance : -1LL, info ? info->device : -1, (int)rank_, (ull)n_,
                     (ull)cap_, (ull)requested_, (ull)held_bytes(), (ull)kMaxBytes);
        std::fprintf(f, "# emitted=%llu kept=%llu dropped=%llu lost_evidence=%llu unexplained=%llu\n",
                     (ull)t.emitted, (ull)t.kept, (ull)t.dropped, (ull)t.lost_evidence,
                     (ull)unexplained);
        std::fprintf(f, "# file_reads=%llu file_bytes=%llu ram_copies=%llu ram_bytes=%llu "
                        "backed_victim_reads=%llu unbacked_victim_reads=%llu ram_after_evict=%llu\n",
                     (ull)t.file_reads, (ull)t.file_bytes, (ull)t.ram_copies, (ull)t.ram_bytes,
                     (ull)t.reads_backed_victim, (ull)t.reads_unbacked_victim,
                     (ull)t.ram_after_evict);
        for (size_t c = 0; c < (size_t)XCause::kCount; ++c)
            if (t.reads_by_cause[c] || t.ram_by_cause[c])
                std::fprintf(f, "# cause %s file_reads=%llu file_bytes=%llu ram_copies=%llu\n",
                             xcause_name((XCause)c), (ull)t.reads_by_cause[c],
                             (ull)t.bytes_by_cause[c], (ull)t.ram_by_cause[c]);
        for (size_t k = 0; k < (size_t)XKind::FileRead; ++k)
            std::fprintf(f, "# transition %s=%llu\n", xkind_name((XKind)k), (ull)t.transitions[k]);
        if (info && info->have_counters) {
            const XReconcile r = reconcile(info->now, info->base);
            const XCounters& a = info->now;
            const XCounters& b = info->base;
            std::fprintf(f, "# reconcile %s reads trace=%llu counters=%llu %s; bytes trace=%llu "
                            "counters=%llu %s; ram trace=%llu/%llu counters=%llu/%llu %s; "
                            "evictions trace=%llu counters=%llu %s; complete=%s\n",
                         r.ok() ? "PASS" : "FAIL", (ull)t.file_reads,
                         (ull)(a.ssd_reads - b.ssd_reads), r.reads_ok ? "ok" : "MISMATCH",
                         (ull)t.file_bytes, (ull)(a.ssd_bytes - b.ssd_bytes),
                         r.bytes_ok ? "ok" : "MISMATCH", (ull)t.ram_copies, (ull)t.ram_bytes,
                         (ull)(a.ram_weights - b.ram_weights), (ull)(a.ram_bytes - b.ram_bytes),
                         r.ram_ok ? "ok" : "MISMATCH",
                         (ull)t.transitions[(size_t)XKind::PoolEvict],
                         (ull)(a.pool_evictions - b.pool_evictions),
                         r.evict_ok ? "ok" : "MISMATCH", r.complete ? "yes" : "no");
        } else {
            std::fprintf(f, "# reconcile UNKNOWN no counters given\n");
        }
        if (t.dropped)
            std::fprintf(f, "# missing %llu records dropped past capacity (seq %llu..%llu)\n",
                         (ull)t.dropped, (ull)cap_ + 1, (ull)t.emitted);
        if (t.lost_evidence)
            std::fprintf(f, "# missing %llu file reads joined to a dropped transition record\n",
                         (ull)t.lost_evidence);
        if (unexplained)
            std::fprintf(f, "# missing %llu reads with no recorded transition (unexplained)\n",
                         (ull)unexplained);
        std::fprintf(f, "# untraced mapped (mmap) access and load-time RAM-store reads\n");
        std::fprintf(f, "seq\tkind\trank\tdispatch\tunit\tlayer\texpert\tweight\tbytes\tsource\t"
                        "cause\tcause_seq\tbacked\n");
        for_each_record([f](const XEvent& e) {
            std::fprintf(f, "%llu\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%lld\t%s\t%s\t%llu\t%u\n",
                         (ull)e.seq, xkind_name(e.kind), (int)e.rank, e.dispatch, e.unit,
                         (int)e.layer, (int)e.expert, e.weight, (long long)e.bytes,
                         xsource_name(e.source), xcause_name(e.cause), (ull)e.cause_seq,
                         (unsigned)e.backed);
        });
        const bool err = std::ferror(f) != 0;
        return (std::fclose(f) == 0 && !err) ? 0 : -1;
    }

private:
    static constexpr size_t kUnitBytes = sizeof(XUnitDesc) + 2 * sizeof(std::atomic<uint8_t>) +
                                         sizeof(std::atomic<uint64_t>);
    static constexpr size_t kRecordBytes = sizeof(XEvent) + sizeof(std::atomic<uint8_t>);

    enum : size_t {
        kTrans = 0,
        kFile = kTrans + (size_t)XKind::kCount, kFileB, kRam, kRamB,
        kByCause, kByCauseB = kByCause + (size_t)XCause::kCount,
        kRamByCause = kByCauseB + (size_t)XCause::kCount,
        kBySrc = kRamByCause + (size_t)XCause::kCount, kBySrcB = kBySrc + (size_t)XSource::kCount,
        kBackedVictim = kBySrcB + (size_t)XSource::kCount, kUnbackedVictim, kRamAfterEvict, kLost,
        kNC
    };
    std::atomic<uint64_t> c_[kNC] = {};

    size_t cap_ = 0, n_ = 0, requested_ = 0;
    int16_t rank_ = -1;
    std::atomic<int> dispatch_{ -1 };
    std::unique_ptr<XEvent[]> ring_;
    std::unique_ptr<std::atomic<uint8_t>[]> ready_;
    std::atomic<uint64_t> next_{ 0 };
    std::unique_ptr<XUnitDesc[]> desc_;
    std::unique_ptr<std::atomic<uint8_t>[]> cause_, backed_;
    std::unique_ptr<std::atomic<uint64_t>[]> last_;

    void reset() {
        ring_.reset(); ready_.reset(); desc_.reset(); cause_.reset(); backed_.reset();
        last_.reset();
        cap_ = n_ = requested_ = 0;
    }
    bool valid(int32_t u) const { return u >= 0 && (size_t)u < n_; }
    void add(size_t i, uint64_t v) { c_[i].fetch_add(v, std::memory_order_relaxed); }
    uint64_t get(size_t i) const { return c_[i].load(std::memory_order_relaxed); }
    XEvent base(int32_t unit) const {
        XEvent e;
        e.unit = unit;
        e.rank = rank_;
        e.dispatch = dispatch_.load(std::memory_order_relaxed);
        if (valid(unit)) {
            e.layer = desc_[(size_t)unit].layer;
            e.expert = desc_[(size_t)unit].expert;
        }
        return e;
    }
    static XCause after(XKind k) {
        switch (k) {
        case XKind::Deposit: case XKind::Admit: return XCause::Resident;
        case XKind::PoolEvict: return XCause::PoolEvict;
        case XKind::HotDrop:   return XCause::HotDrop;
        case XKind::SlabDrop:  return XCause::SlabDrop;
        case XKind::Rollback:  return XCause::Rollback;
        default:               return XCause::Unexplained;
        }
    }
    /* Ticket, then the slot if it fits; the seq is returned either way so joins stay exact. */
    uint64_t emit(XEvent& e) {
        const uint64_t t = next_.fetch_add(1, std::memory_order_relaxed);
        e.seq = t + 1;
        if (t < cap_) {
            ring_[(size_t)t] = e;
            ready_[(size_t)t].store(1, std::memory_order_release);
        }
        return e.seq;
    }
};

}  /* namespace rad */
