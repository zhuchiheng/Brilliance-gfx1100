/* xtrace_test.cpp -- BRT M1: the residency trace (core/place/xtrace.h) attributes every expert
 * file read to its cause and reconciles to the mover's counters.
 *
 * A deterministic host replay: a tiny model of the mover's file-tier cycle (a pool of two slots,
 * a RAM store holding some units, units the plan put on the drive) drives the trace through the
 * same calls, in the same order, that core/place/mover.cpp makes, and keeps the MoverStats
 * counters the mover would keep. Each case proves one part of the M1 pass: an initial miss (the
 * genuine over-capacity case), an unbacked victim reread from the drive, a backed victim served
 * from the RAM store with no drive read, a backed victim the swap stager still reads from the
 * drive, a hot drop and a slab drop, an unexplained read, lost evidence when the ring is too
 * small, and reconciliation. Pure host code; no device, file or thread outlives a case.
 */
#include "rad_test.h"

#include "place/xtrace.h"

#include <cstdio>
#include <string>
#include <thread>
#include <vector>

using namespace rad;

namespace {

/* The replay's mover: per-unit state and the counters MoverStats names. */
struct Replay {
    enum class T { Pool, File };
    struct U { T tier; bool ram; int64_t bytes; };
    std::vector<U> units;
    std::vector<int> pool;            /* unit per slot, -1 free */
    XCounters c;
    ResidencyTrace tr;

    Replay(size_t cap, int slots) {
        /* u0, u1: pool residents, unbacked. u2: pool resident with a RAM-store copy.
         * u3, u4: on the drive from the start (the plan's overflow). */
        units = { { T::Pool, false, 100 }, { T::Pool, false, 100 }, { T::Pool, true, 100 },
                  { T::File, false, 100 }, { T::File, false, 100 } };
        pool.assign((size_t)slots, -1);
        for (int s = 0, u = 0; s < slots && u < 3; ++s, ++u) pool[(size_t)s] = u;
        std::vector<XUnitDesc> d(units.size());
        for (size_t u = 0; u < units.size(); ++u) {
            d[u].layer = 0;
            d[u].expert = (int16_t)u;
            d[u].initial_file = units[u].tier == T::File;
        }
        tr.bind(d, cap, 0);
    }
    /* stage_file_units for one unit: join taken at the decision, the victim relabelled and the
     * deposit made as the mover does, then the read counted from the RAM store or the drive. */
    void stage(int u, int victim_slot) {
        U& x = units[(size_t)u];
        if (x.tier != T::File) return;
        const ResidencyTrace::Join j = tr.join(u);
        if (victim_slot >= 0) {
            const int v = pool[(size_t)victim_slot];
            units[(size_t)v].tier = T::File;
            ++c.pool_evictions;
            tr.transition(XKind::PoolEvict, v, units[(size_t)v].bytes, units[(size_t)v].ram);
            pool[(size_t)victim_slot] = u;
            x.tier = T::Pool;
            tr.transition(XKind::Deposit, u, x.bytes, x.ram);
        }
        if (x.ram) {
            ++c.ram_weights;
            c.ram_bytes += (uint64_t)x.bytes;
            tr.read(u, u * 10, x.bytes, XSource::Ram, j);
        } else {
            ++c.ssd_reads;
            c.ssd_bytes += (uint64_t)x.bytes;
            tr.read(u, u * 10, x.bytes, XSource::Direct, j);
        }
    }
    /* resolve_stage_source: the swap stager reads the drive even when a RAM copy exists. */
    void swap_stage(int u) {
        ++c.ssd_reads;
        c.ssd_bytes += (uint64_t)units[(size_t)u].bytes;
        tr.read(u, -1, units[(size_t)u].bytes, XSource::Stage, tr.join(u));
    }
};

uint64_t cause(const XTotals& t, XCause c) { return t.reads_by_cause[(size_t)c]; }

}  // namespace

TEST(an_initial_miss_is_the_over_capacity_case_and_reconciles) {
    Replay r(64, 3);
    const XCounters base = r.c;
    r.stage(3, -1);                                   /* no victim: read into the layer buffer */
    const XTotals t = r.tr.totals();
    CHECK(t.file_reads == 1 && t.file_bytes == 100);
    CHECK(cause(t, XCause::Initial) == 1);
    CHECK(t.reads_by_source[(size_t)XSource::Direct] == 1);
    CHECK(r.tr.reconcile(r.c, base).ok());
}

TEST(an_unbacked_victim_is_reread_from_the_drive_and_joined_to_its_eviction) {
    Replay r(64, 3);
    const XCounters base = r.c;
    r.stage(3, 0);                                    /* u3 evicts unbacked u0 */
    r.stage(0, 1);                                    /* u0 comes back: evicts unbacked u1 */
    const XTotals t = r.tr.totals();
    CHECK(cause(t, XCause::Initial) == 1);
    CHECK(cause(t, XCause::PoolEvict) == 1);
    CHECK(t.reads_unbacked_victim == 1 && t.reads_backed_victim == 0);
    CHECK(t.transitions[(size_t)XKind::PoolEvict] == 2);
    /* The reread names the eviction record that caused it. */
    const std::vector<XEvent> ev = r.tr.records();
    uint64_t evict_u0 = 0;
    for (const XEvent& e : ev)
        if (e.kind == XKind::PoolEvict && e.unit == 0) evict_u0 = e.seq;
    bool joined = false;
    for (const XEvent& e : ev)
        if (e.kind == XKind::FileRead && e.unit == 0) joined = e.cause_seq == evict_u0 && evict_u0;
    CHECK(joined);
    CHECK(r.tr.reconcile(r.c, base).ok());
}

TEST(a_backed_victim_is_distinct_and_costs_no_drive_read_through_the_file_stager) {
    Replay r(64, 3);
    const XCounters base = r.c;
    r.stage(3, 2);                                    /* u3 evicts backed u2 */
    r.stage(2, -1);                                   /* u2 served from the RAM store */
    XTotals t = r.tr.totals();
    CHECK(t.file_reads == 1);                         /* u3's initial miss only */
    CHECK(t.ram_copies == 1 && t.ram_after_evict == 1);
    CHECK(t.reads_backed_victim == 0);
    /* The swap stager has no RAM-store path: the same backed victim is a drive read there. */
    r.swap_stage(2);
    t = r.tr.totals();
    CHECK(t.reads_backed_victim == 1 && t.reads_unbacked_victim == 0);
    CHECK(t.reads_by_source[(size_t)XSource::Stage] == 1);
    CHECK(r.tr.reconcile(r.c, base).ok());
}

TEST(hot_and_slab_drops_are_their_own_causes) {
    Replay r(64, 3);
    const XCounters base = r.c;
    r.tr.transition(XKind::Admit, 3, 100, false);
    r.tr.transition(XKind::HotDrop, 3, 100, false);
    r.tr.transition(XKind::SlabDrop, 4, 100, false);
    r.swap_stage(3);
    r.swap_stage(4);
    const XTotals t = r.tr.totals();
    CHECK(cause(t, XCause::HotDrop) == 1 && cause(t, XCause::SlabDrop) == 1);
    CHECK(cause(t, XCause::Initial) == 0);
    CHECK(r.tr.reconcile(r.c, base).ok());
}

TEST(a_read_with_no_explaining_transition_is_unexplained_and_blocks_reconciliation) {
    Replay r(64, 3);
    const XCounters base = r.c;
    r.swap_stage(0);                                  /* u0 is a pool resident: nothing recorded */
    r.tr.transition(XKind::Deposit, 3, 100, false);
    r.swap_stage(3);                                  /* deposited and never evicted */
    const XTotals t = r.tr.totals();
    CHECK(cause(t, XCause::Unexplained) == 2);
    const XReconcile rc = r.tr.reconcile(r.c, base);
    CHECK(rc.reads_ok && rc.bytes_ok && !rc.complete && !rc.ok());
}

TEST(a_full_ring_counts_dropped_records_and_lost_evidence_exactly) {
    Replay r(2, 3);                                   /* two records kept */
    const XCounters base = r.c;
    r.stage(3, 0);   /* seq 1 evict u0, 2 deposit u3, 3 read u3 (dropped) */
    r.stage(0, 1);   /* seq 4 evict u1, 5 deposit u0, 6 read u0 (joined to seq 1: kept) */
    r.stage(1, 0);   /* seq 7 evict u3, 8 deposit u1, 9 read u1 (joined to seq 4: dropped) */
    const XTotals t = r.tr.totals();
    CHECK(t.emitted == 9 && t.kept == 2 && t.dropped == 7);
    CHECK(t.lost_evidence == 1);
    CHECK(r.tr.records().size() == 2);
    /* The totals still attribute every read even when the records are gone. */
    CHECK(cause(t, XCause::Initial) == 1 && cause(t, XCause::PoolEvict) == 2);
    const XReconcile rc = r.tr.reconcile(r.c, base);
    CHECK(rc.reads_ok && rc.bytes_ok && rc.evict_ok && !rc.complete);
}

TEST(a_counter_mismatch_fails_reconciliation) {
    Replay r(64, 3);
    const XCounters base = r.c;
    r.stage(3, -1);
    XCounters off = r.c;
    ++off.ssd_reads;                                  /* a read the trace never saw */
    CHECK(!r.tr.reconcile(off, base).reads_ok);
    off = r.c;
    off.ssd_bytes += 4096;
    CHECK(!r.tr.reconcile(off, base).bytes_ok);
}

TEST(concurrent_emitters_keep_dense_sequences_and_exact_totals) {
    Replay r(4096, 3);
    const int kThreads = 4, kEach = 500;
    std::vector<std::thread> th;
    for (int t = 0; t < kThreads; ++t)
        th.emplace_back([&r, t] {
            for (int i = 0; i < kEach; ++i)
                r.tr.read(3 + (t & 1), t, 8, XSource::Relaid, r.tr.join(3 + (t & 1)));
        });
    for (std::thread& x : th) x.join();
    const XTotals t = r.tr.totals();
    CHECK(t.emitted == (uint64_t)kThreads * kEach && t.dropped == 0);
    CHECK(t.file_reads == (uint64_t)kThreads * kEach);
    CHECK(t.file_bytes == (uint64_t)kThreads * kEach * 8);
    const std::vector<XEvent> ev = r.tr.records();
    CHECK(ev.size() == (size_t)kThreads * kEach);
    bool dense = true;
    for (size_t i = 0; i < ev.size(); ++i) dense = dense && ev[i].seq == i + 1;
    CHECK(dense);
}

TEST(the_dump_writes_totals_and_one_row_per_kept_record) {
    Replay r(64, 3);
    r.stage(3, 0);
    r.stage(0, 1);
    const std::string path = radtest::tmp_path("xtrace.tsv");
    const char* name = path.c_str();
    std::remove(name);
    CHECK(r.tr.write_tsv(name) == 0);
    CHECK(r.tr.write_tsv(name) == -2);                /* never overwrites earlier evidence */
    std::FILE* f = std::fopen(name, "rb");
    CHECK(f != nullptr);
    int rows = 0, comments = 0;
    char line[512];
    while (f && std::fgets(line, sizeof line, f)) {
        if (line[0] == '#') ++comments;
        else ++rows;
    }
    if (f) std::fclose(f);
    std::remove(name);
    CHECK(comments >= 5);
    CHECK(rows == 1 + (int)r.tr.records().size());    /* header + records */
}

RAD_TEST_MAIN()

/* ---- Integration hardening: strict opt-in parsing, the hard byte cap, the RAM-backed initial
 * tier, and a dump that reconciles against the counters and names what is missing. */

TEST(the_record_count_is_parsed_strictly) {
    size_t n = 0;
    CHECK(ResidencyTrace::parse_count("4096", &n) && n == 4096);
    CHECK(ResidencyTrace::parse_count("1", &n) && n == 1);
    for (const char* bad : { "", "0", "-1", "+5", " 5", "5 ", "12x", "0x10", "1e6", "4k",
                             "99999999999999999999999" })
        CHECK(!ResidencyTrace::parse_count(bad, &n));
    CHECK(!ResidencyTrace::parse_count(nullptr, &n));
    char over[32];
    std::snprintf(over, sizeof over, "%llu", (unsigned long long)ResidencyTrace::kMaxRecords + 1);
    CHECK(!ResidencyTrace::parse_count(over, &n));
}

TEST(the_byte_cap_clamps_the_ring_and_refuses_a_table_that_cannot_fit) {
    std::vector<XUnitDesc> d(8);
    ResidencyTrace t;
    const size_t cap_bytes = ResidencyTrace::bytes_for(d.size(), 10);
    CHECK(t.bind(d, 1000000, 0, cap_bytes));
    CHECK(t.capacity() == 10 && t.requested() == 1000000);
    CHECK(t.held_bytes() <= cap_bytes);
    /* The per-unit table alone over the cap: nothing held, every hook a no-op. */
    ResidencyTrace u;
    CHECK(!u.bind(std::vector<XUnitDesc>(100000), 4, 0, 4096));
    CHECK(!u.bound() && u.held_bytes() == 0);
    u.read(0, 0, 8, XSource::Direct, u.join(0));
    u.transition(XKind::PoolEvict, 0, 8, false);
    CHECK(u.totals().emitted == 0 && u.totals().file_reads == 0);
    /* The default cap holds a realistic request with its metadata. */
    ResidencyTrace w;
    CHECK(w.bind(std::vector<XUnitDesc>(4096), 1u << 20, 0));
    CHECK(w.held_bytes() <= ResidencyTrace::kMaxBytes);
}

TEST(a_ram_backed_initial_unit_is_not_a_capacity_miss) {
    std::vector<XUnitDesc> d(2);
    d[0].initial_file = true;                         /* on the drive: the capacity miss */
    d[1].initial_file = true;
    d[1].initial_ram = true;                          /* on the file tier, held by the RAM store */
    ResidencyTrace t;
    CHECK(t.bind(d, 64, 3));
    XCounters base, now;
    t.read(0, 0, 100, XSource::Relaid, t.join(0));
    ++now.ssd_reads; now.ssd_bytes += 100;
    t.read(1, 1, 100, XSource::Ram, t.join(1));
    ++now.ram_weights; now.ram_bytes += 100;
    const XTotals x = t.totals();
    CHECK(x.reads_by_cause[(size_t)XCause::Initial] == 1);
    CHECK(x.reads_by_cause[(size_t)XCause::InitialRam] == 0);
    CHECK(x.ram_by_cause[(size_t)XCause::InitialRam] == 1);
    CHECK(x.ram_after_evict == 0);
    CHECK(t.reconcile(now, base).ok());
    CHECK(t.rank() == 3);
}

TEST(the_dump_reconciles_and_names_missing_evidence) {
    std::vector<XUnitDesc> d(2);
    d[0].initial_file = true;
    ResidencyTrace t;
    CHECK(t.bind(d, 1, 0));                           /* one record kept */
    t.read(0, 0, 10, XSource::Direct, t.join(0));
    t.read(1, 1, 10, XSource::Direct, t.join(1));     /* never on the file tier: unexplained */
    XDumpInfo info;
    info.pid = 42; info.session = 7; info.instance = 1; info.device = 2;
    info.have_counters = true;
    info.now.ssd_reads = 3;                           /* one more than the trace saw */
    info.now.ssd_bytes = 20;
    const std::string path = radtest::tmp_path("xtrace_missing.tsv");
    std::remove(path.c_str());
    CHECK(t.write_tsv(path.c_str(), &info) == 0);
    std::FILE* f = std::fopen(path.c_str(), "rb");
    CHECK(f != nullptr);
    bool fail = false, dropped = false, unexplained = false, untraced = false, ident = false;
    char line[1024];
    while (f && std::fgets(line, sizeof line, f)) {
        const std::string s(line);
        ident = ident || s.find("pid=42 session=7 instance=1 device=2 rank=0") != std::string::npos;
        fail = fail || (s.find("# reconcile FAIL") == 0 &&
                        s.find("reads trace=2 counters=3 MISMATCH") != std::string::npos);
        dropped = dropped || s.find("# missing 1 records dropped") == 0;
        unexplained = unexplained || s.find("# missing 1 reads with no recorded") == 0;
        untraced = untraced || s.find("# untraced") == 0;
    }
    if (f) std::fclose(f);
    std::remove(path.c_str());
    CHECK(ident && fail && dropped && unexplained && untraced);
}
