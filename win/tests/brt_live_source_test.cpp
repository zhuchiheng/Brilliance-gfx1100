/* brt_live_source_test.cpp -- the composed LiveSource (win/brt/live_source.h), with no GPU.
 *
 * ProcessLiveSource behind the real Host::admit_live on a fake platform, each of its four readers
 * on its own existing seam: a fake MachineOs (live_machine.h), a scripted PinCounterPort over
 * rad::PinCounters (live_pins.h), a scripted JobLedgerPort (live_job_room.h) and a small CardProbe
 * (live_cards.h). One shared log shows which reader ran when. The readers' own rules are tested in
 * their own files; these cases show only that the composition reaches them, for exactly the ask,
 * in the host's order, and that the host decides on what they read:
 *   compose_*   all four readers in one capture: ticket, order, bus-by-address, exact figures
 *   direct_*    the source called directly: every reading stamped with exactly the ask's ticket
 *   fresh_*     readings that change are read again; a capture the ledger moved under is stale
 *   zero_*      Known 0 against Unknown on every reader, each refusal leaving the ledger as it was
 *   cards_*     no card call when none is needed; no probe bound; a failed restoration
 * No device, no environment, no machine reading: every figure is built by hand.
 */
#include "rad_test.h"
#include "brt/brt.h"
#include "brt/card_file_win32.h"
#include "brt/card_loader.h"
#include "brt/live_source.h"
#include "brt/native_card.h"

#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {
namespace brt = brl::brt;
namespace hb = rad::hb;
using hb::Bytes;

constexpr std::int64_t kGiB = std::int64_t{1} << 30;
constexpr std::uint64_t kUGiB = std::uint64_t{1} << 30;

using Log = std::vector<std::string>;

std::size_t first(const Log& log, const std::string& prefix) {
    for (std::size_t i = 0; i < log.size(); ++i)
        if (log[i].rfind(prefix, 0) == 0) return i;
    return log.size();
}
int count(const Log& log, const std::string& prefix) {
    int n = 0;
    for (const auto& e : log) n += e.rfind(prefix, 0) == 0 ? 1 : 0;
    return n;
}

struct OkPlatform final : brt::Platform {
    bool claim_instance(std::string*) override { return true; }
    void release_instance() override {}
    bool freeze_process(const brt::Selection&, std::string*) override { return true; }
    void thaw_process() override {}
};

/* The operating system's dynamic readings; `during` runs inside the capture (no host lock held). */
struct FakeOs final : brt::MachineOs {
    Log*                  log = nullptr;
    std::uint64_t         now = 5'000'000;
    brt::MemReading       mem{128 * kGiB, 64 * kGiB, 200 * kGiB};
    std::int64_t          commit = 1 * kGiB;
    brt::JobReading       job_now{brt::JobRead::NotInJob, {}};
    std::function<void()> during;
    std::uint64_t now_ns() override { log->push_back("os:clock"); return now; }
    brt::MemReading memory() override {
        log->push_back("os:memory");
        if (during) during();
        return mem;
    }
    std::int64_t process_commit() override { log->push_back("os:commit"); return commit; }
    brt::JobReading job() override { log->push_back("os:job"); return job_now; }
};

rad::PinCounters active(std::int64_t engine, std::int64_t lib) {
    return rad::PinCounters{true, engine, lib, rad::kPinMarginBytes};
}

struct FakePins {
    Log*             log = nullptr;
    rad::PinCounters now = active(3 * kGiB + 5, 7);
    static rad::PinCounters read(void* ctx) {
        auto* self = static_cast<FakePins*>(ctx);
        self->log->push_back("pins");
        return self->now;
    }
};

struct FakeJob {
    Log*                  log = nullptr;
    brt::JobLedgerFigures now{brt::JobLedgerProbe::NoJob, 0, 0};
    static brt::JobLedgerFigures read(void* ctx) {
        auto* self = static_cast<FakeJob*>(ctx);
        self->log->push_back("job");
        return self->now;
    }
};

struct Dev {
    std::string     address;
    brt::HipMemInfo hip;
    brt::DxgiLocal  dx;
};

/* The runtime as read_live_cards sees it: a per-thread current device, HIP only for it. */
struct FakeProbe final : brt::CardProbe {
    Log*             log = nullptr;
    std::vector<Dev> devs;
    int              current = 0;
    int              refuse_set_to = -1;   /* set_current_device(d) fails for this d */
    int              calls = 0;
    void note(const std::string& s) {
        ++calls;
        log->push_back("card:" + s);
    }
    bool list_devices(std::vector<std::string>* pci, std::string*) override {
        note("list");
        pci->clear();
        for (const auto& d : devs) pci->push_back(d.address);
        return true;
    }
    bool current_device(int* d, std::string*) override {
        note("get");
        *d = current;
        return true;
    }
    bool set_current_device(int d, std::string* why) override {
        note("set:" + std::to_string(d));
        if (d == refuse_set_to) {
            *why = "fake set refused";
            return false;
        }
        current = d;
        return true;
    }
    brt::HipMemInfo hip_mem_info_current() override {
        note("hip@" + std::to_string(current));
        return devs.at(static_cast<std::size_t>(current)).hip;
    }
    brt::DxgiLocal dxgi_local(int d) override {
        note("dx:" + std::to_string(d));
        return devs.at(static_cast<std::size_t>(d)).dx;
    }
};

/* Every seam, sharing one log. Bus 9 is device 0 and bus 3 device 1, so an ordinal match reads the
 * wrong card; device 2 (bus 32) is the thread's current device and is never asked. */
struct Rig {
    Log       log;
    FakeOs    os;
    FakePins  pins;
    FakeJob   job;
    FakeProbe probe;
    Rig() {
        os.log = pins.log = job.log = probe.log = &log;
        probe.devs = {
            {"0000:09:00.0", {true, 20 * kUGiB, 32 * kUGiB}, {true, 30 * kUGiB, 5 * kUGiB}},   /* room 20 */
            {"0000:03:00.0", {true, 11 * kUGiB, 32 * kUGiB}, {}},                              /* room 11 */
            {"0000:20:00.0", {true, 1 * kUGiB, 32 * kUGiB}, {}},
        };
        probe.current = 2;
    }
    Rig(const Rig&) = delete;
    Rig& operator=(const Rig&) = delete;
    brt::LiveReaders readers() {
        brt::LiveReaders r;
        r.os = &os;
        r.pins = {&FakePins::read, &pins};
        r.job = {&FakeJob::read, &job};
        return r;
    }
};

/* The process's pin inputs as the binding would hand them over (device_pin_snapshot()). */
hb::Snapshot process_inputs() {
    hb::Snapshot p;
    p.taken_ns = 1'000;
    p.visible = 3;
    p.selected = 2;
    p.shared_budget = Bytes::known(99 * kGiB);
    p.budget_from_formula = true;
    return p;
}

brt::RankNeed rank(int r, int card, std::int64_t pinned, std::int64_t vram) {
    brt::RankNeed n;
    n.rank = r;
    n.card = card;
    n.pinned = pinned;
    n.vram_committed = vram;
    return n;
}

brt::Request host_only() {
    brt::Request req;
    req.what = "brt_live_source_test host-only";
    req.ranks = {rank(0, -1, 1 * kGiB, 0)};
    return req;
}

brt::Request on_cards_9_and_3() {
    brt::Request req;
    req.what = "brt_live_source_test two cards";
    req.ranks = {rank(0, 9, 1 * kGiB, 2 * kGiB), rank(1, 3, 0, 1 * kGiB)};   /* asked out of order */
    return req;
}

struct Running {
    OkPlatform     pf;
    brt::Host      h{pf};
    brt::SessionId s = 0;
    Running() {
        std::string why;
        if (h.start(brt::parse_selector(nullptr), &why)) s = h.open_session(&why);
    }
    ~Running() {
        h.stop();
        h.retire_session(s);
    }
};

/* What a refusal must leave as it was. */
struct LedgerMark {
    std::uint64_t generation, epoch;
    std::size_t   reservations;
    std::int64_t  pins;
    explicit LedgerMark(const brt::Host& h) {
        const auto v = h.view();
        generation = v->generation;
        epoch = v->epoch;
        reservations = v->reservations.size();
        pins = v->totals.pins();
    }
    bool operator==(const LedgerMark&) const = default;
};

}  // namespace

/* ------------------------------------------------------------------ all four together */

TEST(compose_four_readers_exact_ticket_order_and_buses) {
    Running run;
    REQUIRE(run.s != 0);
    Rig rig;
    rig.job.now = {brt::JobLedgerProbe::Read, 40 * kGiB, 10 * kGiB};
    brt::CardReadTrace trace;
    brt::ProcessLiveSource src(process_inputs(), brt::PoolBacking::HipMalloc, &rig.probe, &trace, rig.readers());
    const brt::LiveAdmission a = run.h.admit_live(run.s, on_cards_9_and_3(), src);
    CHECK(a.captured);
    CHECK(a.admission.ok);
    CHECK(a.admission.id != 0);
    CHECK(a.ticket.id != 0);
    CHECK_EQ(a.capacity.epoch, a.ticket.epoch);   /* every reading carried this ticket, or no grant */

    /* The host's order, each reader once: machine, pins, job room (one pair of probes), cards. */
    CHECK(first(rig.log, "os:") < first(rig.log, "pins"));
    CHECK(first(rig.log, "pins") < first(rig.log, "job"));
    CHECK(first(rig.log, "job") < first(rig.log, "card:"));
    CHECK(first(rig.log, "card:") < rig.log.size());
    CHECK_EQ(count(rig.log, "pins"), 1);
    CHECK_EQ(count(rig.log, "job"), 2);
    CHECK_EQ(count(rig.log, "card:list"), 1);

    /* Buses by address, ascending: bus 3 (device 1) then bus 9 (device 0); bus 32 never sampled. */
    REQUIRE_EQ(a.capacity.cards.size(), std::size_t{2});
    CHECK_EQ(a.capacity.cards[0].card, 3);
    CHECK(a.capacity.cards[0].vram_free == Bytes::known(11 * kGiB));
    CHECK_EQ(a.capacity.cards[1].card, 9);
    CHECK(a.capacity.cards[1].vram_free == Bytes::known(20 * kGiB));
    CHECK(first(rig.log, "card:hip@1") < first(rig.log, "card:hip@0"));
    CHECK_EQ(count(rig.log, "card:hip@2"), 0);
    CHECK_EQ(count(rig.log, "card:dx:2"), 0);
    REQUIRE_EQ(trace.devices.size(), std::size_t{2});
    CHECK_EQ(trace.devices[0], 1);
    CHECK_EQ(trace.devices[1], 0);
    CHECK_EQ(rig.probe.current, 2);   /* restored */
    CHECK(!trace.restore_failed);

    /* Each figure exactly as its reader gave it: kept process inputs, fresh dynamic ones. */
    const hb::Snapshot& m = a.capacity.machine;
    CHECK_EQ(m.taken_ns, std::uint64_t{5'000'000});
    CHECK_EQ(m.visible, 3);
    CHECK_EQ(m.selected, 2);
    CHECK(m.shared_budget == Bytes::known(99 * kGiB));
    CHECK(m.budget_from_formula);
    CHECK(m.ram_total == Bytes::known(128 * kGiB));
    CHECK(m.ram_avail == Bytes::known(64 * kGiB));
    CHECK(m.commit_avail == Bytes::known(200 * kGiB));
    CHECK_EQ(m.process_commit, 1 * kGiB);
    CHECK(m.job_object == Bytes::unbounded());
    CHECK(a.capacity.pool_backing == brt::PoolBacking::HipMalloc);
    CHECK_EQ(a.capacity.engine_pinned, 3 * kGiB + 5);
    CHECK_EQ(a.capacity.lib_pinned, std::int64_t{7});
    CHECK(a.capacity.job_pin_room == Bytes::known(30 * kGiB));
}

TEST(direct_every_reading_carries_exactly_the_asked_ticket) {
    Rig rig;
    brt::ProcessLiveSource src(process_inputs(), brt::PoolBacking::VirtualMemory, &rig.probe, nullptr, rig.readers());
    brt::CaptureAsk ask;
    ask.ticket = {77, 5};
    ask.cards = {9};
    brt::LiveMachine m;
    brt::LivePins p;
    brt::LiveJobRoom j;
    brt::LiveCards c;
    std::string why;
    CHECK(src.read_machine(ask, &m, &why));
    CHECK(src.read_pins(ask, &p, &why));
    CHECK(src.read_job_room(ask, &j, &why));
    CHECK(src.read_cards(ask, &c, &why));
    CHECK(m.ticket == ask.ticket && p.ticket == ask.ticket && j.ticket == ask.ticket && c.ticket == ask.ticket);
    CHECK(m.pool_backing == brt::PoolBacking::VirtualMemory);
    REQUIRE_EQ(c.cards.size(), std::size_t{1});
    CHECK(c.cards[0].card == 9 && c.cards[0].vram_free == Bytes::known(20 * kGiB));
    /* Ticket 0 is no capture: every reader refuses it, and no card is touched. */
    const int card_calls = rig.probe.calls;
    brt::CaptureAsk none = ask;
    none.ticket = {};
    CHECK(!src.read_machine(none, &m, &why));
    CHECK(!src.read_pins(none, &p, &why));
    CHECK(!src.read_job_room(none, &j, &why));
    CHECK(!src.read_cards(none, &c, &why));
    CHECK_EQ(rig.probe.calls, card_calls);
}

/* ------------------------------------------------------------------ freshness */

TEST(fresh_changed_readings_are_read_again_and_a_moved_capture_is_stale) {
    Running run;
    REQUIRE(run.s != 0);
    Rig rig;
    brt::LiveAdmission first_grant;
    {
        brt::ProcessLiveSource src(process_inputs(), brt::PoolBacking::HipMalloc, nullptr, nullptr, rig.readers());
        first_grant = run.h.admit_live(run.s, host_only(), src);
        REQUIRE(first_grant.admission.ok);
        /* The same source again, every reading changed: nothing of the first capture survives. */
        rig.os.now = 6'000'000;
        rig.os.mem.avail = 50 * kGiB;
        rig.os.commit = 2 * kGiB;
        rig.pins.now = active(4 * kGiB, 0);
        rig.job.now = {brt::JobLedgerProbe::Read, 20 * kGiB, 1 * kGiB};
        const brt::LiveAdmission second = run.h.admit_live(run.s, host_only(), src);
        CHECK(second.admission.ok);
        CHECK(second.ticket.id > first_grant.ticket.id);
        CHECK_EQ(second.capacity.machine.taken_ns, std::uint64_t{6'000'000});
        CHECK(second.capacity.machine.ram_avail == Bytes::known(50 * kGiB));
        CHECK_EQ(second.capacity.machine.process_commit, 2 * kGiB);
        CHECK_EQ(second.capacity.engine_pinned, 4 * kGiB);
        CHECK_EQ(second.capacity.lib_pinned, std::int64_t{0});
        CHECK(second.capacity.job_pin_room == Bytes::known(19 * kGiB));
        CHECK_EQ(count(rig.log, "pins"), 2);
    }
    /* A realization during the capture moves the epoch: stale, and nothing granted. */
    brt::Realization rz;
    rz.session = run.s;
    rz.id = first_grant.admission.id;
    rz.kind = brt::Kind::Pinned;
    rz.bytes = 1 * kGiB;
    rz.event = "weights-pool";
    bool realized = false;
    rig.os.during = [&] { realized = run.h.realize(rz); };
    const std::size_t held_before = run.h.view()->reservations.size();
    {
        brt::ProcessLiveSource src(process_inputs(), brt::PoolBacking::HipMalloc, nullptr, nullptr, rig.readers());
        const brt::LiveAdmission stale = run.h.admit_live(run.s, host_only(), src);
        CHECK(realized);
        CHECK(stale.captured);
        CHECK(!stale.admission.ok);
        CHECK_EQ(stale.admission.code, std::string("stale-capacity"));
        CHECK_EQ(stale.admission.id, brt::ReservationId{0});
        CHECK_EQ(run.h.view()->reservations.size(), held_before);
    }
    /* A retry is a new capture on a new source: read anew at the new epoch, and granted. */
    rig.os.during = nullptr;
    brt::ProcessLiveSource retry_src(process_inputs(), brt::PoolBacking::HipMalloc, nullptr, nullptr, rig.readers());
    const brt::LiveAdmission retry = run.h.admit_live(run.s, host_only(), retry_src);
    CHECK(retry.admission.ok);
    CHECK_EQ(retry.capacity.epoch, run.h.live_epoch());
    CHECK_EQ(count(rig.log, "pins"), 4);
}

/* ------------------------------------------------------------------ zero against unknown */

TEST(zero_known_zero_and_unknown_differ_on_every_reader_and_refusals_change_nothing) {
    Running run;
    REQUIRE(run.s != 0);
    struct Case {
        const char*               name;
        std::function<void(Rig&)> set;
        const char*               code;     /* "" admits */
        brt::Request              req;
    };
    const Case cases[] = {
        {"Available Unknown", [](Rig& r) { r.os.mem.avail = -1; }, "unknown-ram", host_only()},
        {"Available Known 0", [](Rig& r) { r.os.mem.avail = 0; }, "host-floor", host_only()},
        {"pins Unknown", [](Rig& r) { r.pins.now = rad::PinCounters{}; }, "unknown-pins", host_only()},
        {"pins Known 0", [](Rig& r) { r.pins.now = active(0, 0); }, "", host_only()},
        {"job room Unknown", [](Rig& r) { r.job.now = {brt::JobLedgerProbe::Unreadable, 0, 0}; }, "job-limit", host_only()},
        {"job room Known 0", [](Rig& r) { r.job.now = {brt::JobLedgerProbe::Read, 8 * kGiB, 8 * kGiB}; }, "job-limit",
         host_only()},
        {"card Unknown", [](Rig& r) { r.probe.devs[0].hip = {}; r.probe.devs[0].dx = {}; }, "unknown-vram",
         on_cards_9_and_3()},
        {"card Known 0", [](Rig& r) { r.probe.devs[0].dx = {true, 16 * kUGiB, 17 * kUGiB}; }, "vram", on_cards_9_and_3()},
    };
    for (const Case& c : cases) {
        Rig rig;
        c.set(rig);
        const LedgerMark before(run.h);
        brt::ProcessLiveSource src(process_inputs(), brt::PoolBacking::HipMalloc, &rig.probe, nullptr, rig.readers());
        const brt::LiveAdmission a = run.h.admit_live(run.s, c.req, src);
        if (!*c.code) {
            CHECK(a.admission.ok);
            continue;
        }
        if (a.admission.code != c.code)
            ::radtest::fail(__FILE__, __LINE__, std::string(c.name) + ": " + a.admission.code + " vs " + c.code);
        CHECK(!a.admission.ok);
        CHECK_EQ(a.admission.id, brt::ReservationId{0});
        CHECK(LedgerMark(run.h) == before);
        CHECK_EQ(rig.probe.current, 2);   /* no card left switched */
    }
    /* The Capacity says which it was: the job room and the card, Unknown against Known 0. */
    {
        Rig rig;
        rig.job.now = {brt::JobLedgerProbe::Unreadable, 0, 0};
        brt::ProcessLiveSource src(process_inputs(), brt::PoolBacking::HipMalloc, nullptr, nullptr, rig.readers());
        CHECK(run.h.admit_live(run.s, host_only(), src).capacity.job_pin_room == Bytes::unknown());
    }
    {
        Rig rig;
        rig.job.now = {brt::JobLedgerProbe::Read, 8 * kGiB, 8 * kGiB};
        brt::ProcessLiveSource src(process_inputs(), brt::PoolBacking::HipMalloc, nullptr, nullptr, rig.readers());
        CHECK(run.h.admit_live(run.s, host_only(), src).capacity.job_pin_room == Bytes::known(0));
    }
}

/* ------------------------------------------------------------------ the cards */

TEST(cards_no_card_call_when_none_is_needed_and_none_without_a_probe) {
    Running run;
    REQUIRE(run.s != 0);
    Rig rig;
    brt::CardReadTrace trace;
    trace.original_device = 42;   /* written only by a cards reading */
    brt::Request req = host_only();
    req.ranks.push_back(rank(1, 3, 0, 0));   /* a card, but a recorded zero of committed VRAM */
    {
        brt::ProcessLiveSource src(process_inputs(), brt::PoolBacking::HipMalloc, &rig.probe, &trace, rig.readers());
        const brt::LiveAdmission a = run.h.admit_live(run.s, req, src);
        CHECK(a.admission.ok);
        CHECK(a.capacity.cards.empty());
        CHECK_EQ(rig.probe.calls, 0);
        CHECK_EQ(trace.original_device, 42);
    }
    {   /* No probe bound yet: a request with no VRAM still captures and admits. */
        brt::ProcessLiveSource src(process_inputs(), brt::PoolBacking::HipMalloc, nullptr, nullptr, rig.readers());
        CHECK(run.h.admit_live(run.s, host_only(), src).admission.ok);
    }
    {   /* ...and one that commits VRAM fails the cards reading before any device is touched. */
        const LedgerMark before(run.h);
        brt::ProcessLiveSource src(process_inputs(), brt::PoolBacking::HipMalloc, nullptr, nullptr, rig.readers());
        const brt::LiveAdmission a = run.h.admit_live(run.s, on_cards_9_and_3(), src);
        CHECK(!a.captured && !a.admission.ok);
        CHECK_EQ(a.admission.code, std::string("capture-failed"));
        CHECK_EQ(a.reading, std::string("cards"));
        CHECK(has(a.admission.text, "no card probe is bound"));
        CHECK(LedgerMark(run.h) == before);
        CHECK_EQ(rig.probe.calls, 0);
    }
}

TEST(cards_failed_restoration_is_refused_and_visible_to_the_binding) {
    Running run;
    REQUIRE(run.s != 0);
    Rig rig;
    rig.probe.refuse_set_to = 2;   /* switching back to the original fails */
    brt::CardReadTrace trace;
    const LedgerMark before(run.h);
    brt::ProcessLiveSource src(process_inputs(), brt::PoolBacking::HipMalloc, &rig.probe, &trace, rig.readers());
    const brt::LiveAdmission a = run.h.admit_live(run.s, on_cards_9_and_3(), src);
    CHECK(!a.captured && !a.admission.ok);
    CHECK_EQ(a.admission.code, std::string("capture-failed"));
    CHECK_EQ(a.reading, std::string("cards"));
    CHECK(has(a.admission.text, "now unknown"));
    CHECK(trace.restore_failed);              /* what W3 checks before any more device work */
    CHECK(rig.probe.current != 2);            /* the thread really is on another device */
    CHECK(LedgerMark(run.h) == before);
}

/* Initial-load arithmetic with stand-ins for the two private loader records.
 * These fixtures supply their own scratch limits. They never run the loader. */
namespace {
namespace loader = brl::brt::card_loader;
struct FakeRun { std::int64_t ny, wb, sp = 0; };
struct FakeStage { bool dev; };
}  // namespace

TEST(loader_empty_walk_still_maps_inputs_and_staging_is_independent) {
    const std::vector<FakeRun> runs;
    const std::vector<FakeStage> host{{false}};
    const std::vector<FakeStage> device{{true}, {false}, {true}};
    const auto empty = loader::from_walk(runs, host, 0, 0);
    REQUIRE(empty);
    CHECK_EQ(empty->new_pageable, 4 * kGiB);
    CHECK_EQ(empty->new_pins(), 0);
    CHECK_EQ(empty->window_bytes, 0);
    const auto staged = loader::from_walk(runs, device, 0, 4096);
    REQUIRE(staged);
    CHECK_EQ(staged->new_pins(), kGiB);
    CHECK_EQ(staged->new_pageable, 4 * kGiB + 4096);
    CHECK(!empty->covers(*staged));
    CHECK(!loader::from_walk(runs, host, 1, 0));
}

TEST(loader_tp1_full_rows_short_reads_and_one_upload_ring) {
    const std::vector<FakeRun> runs{{1, 3 * kGiB}, {1, 1}};
    const std::vector<FakeStage> host{{false}};
    const std::vector<FakeStage> device{{true}, {true}};
    const auto direct = loader::from_walk(runs, host, 2, 0);
    const auto staged = loader::from_walk(runs, device, 27, 0);
    REQUIRE(direct && staged);
    CHECK_EQ(direct->window_bytes, 67'117'056);
    CHECK_EQ(direct->new_pins(), 134'234'112);
    CHECK_EQ(staged->windows, 8);
    CHECK_EQ(staged->new_window_pins, 536'936'448);
    CHECK_EQ(staged->new_pins(), 1'610'678'272);
    CHECK(staged->covers(*direct));
    CHECK(!loader::from_walk(runs, host, 0, 0));
}

TEST(loader_strided_limit_checks_width_count_ring_and_scratch_separately) {
    const std::vector<FakeRun> runs{{1, kGiB}, {3, (128LL << 20) + 1, kGiB}, {2, 17, 32}};
    const std::vector<FakeStage> host{{false}};
    const auto wide = loader::from_walk(runs, host, 1, 0);
    const auto limit = loader::peak({8, 128LL << 20, 0, 4096});
    REQUIRE(wide && limit);
    CHECK_EQ(wide->window_bytes, (128LL << 20) + 3 * 4096);
    CHECK_EQ(limit->window_bytes, (128LL << 20) + 2 * 4096);
    CHECK(!limit->covers(*wide));
    const auto two = loader::from_walk(runs, host, 2, 0);
    REQUIRE(two);
    CHECK(!wide->covers(*two));
    const auto ring_only = loader::peak({0, 0, 1, 0});
    const auto more_scratch = loader::peak({1, 0, 0, 8192});
    REQUIRE(ring_only && more_scratch);
    CHECK(!limit->covers(*ring_only));
    CHECK(!limit->covers(*more_scratch));
    CHECK(limit->covers(*limit));
}

TEST(loader_missing_malformed_and_overflow_refuse) {
    CHECK(!loader::peak({}));
    CHECK(!loader::peak({-1, 0, 0, 0}));
    CHECK(!loader::peak({1, -1, 0, 0}));
    CHECK(!loader::peak({1, 0, -1, 0}));
    CHECK(!loader::peak({1, 0, 0, -1}));
    CHECK(!loader::peak({1, 0, 0, 1}));
    CHECK(!loader::peak({0, 1, 0, 0}));
    CHECK(!loader::peak({1, INT64_MAX, 0, 0}));
    CHECK(!loader::peak({1, INT64_MAX - 4095, 0, 0}));
    CHECK(!loader::peak({8, INT64_MAX / 8, 0, 0}));
    CHECK(!loader::peak({0, 0, 1, INT64_MAX - 4095 - 4 * kGiB}));
    const std::vector<FakeStage> stages;
    CHECK(!loader::from_walk(std::vector<FakeRun>{{0, 1}}, stages, 1, 0));
    CHECK(!loader::from_walk(std::vector<FakeRun>{{2, -1}}, stages, 1, 0));
    CHECK(!loader::from_walk(std::vector<FakeRun>{{2, 8, 7}}, stages, 1, 0));
    CHECK(!loader::from_walk(std::vector<FakeRun>{{3, 1, INT64_MAX / 2 + 1}}, stages, 1, 0));
}

TEST(loader_cache_credit_needs_exact_padded_keys_and_distinct_buffers) {
    const loader::Work w{3, 0, 1, 0};
    const auto cold = loader::peak(w);
    const auto reused = loader::peak(w, {2, 67'117'056, true});
    REQUIRE(cold && reused);
    CHECK_EQ(reused->new_pins(), 67'117'056);
    CHECK_EQ(reused->new_pageable, cold->new_pageable);
    CHECK(!reused->covers(*cold));
    CHECK(!loader::peak(w, {-1, 67'117'056, false}));
    CHECK(!loader::peak(w, {2, 64LL << 20, false}));
    CHECK(!loader::peak(w, {4, 67'117'056, false}));
    CHECK(!loader::peak({1, 0, 0, 0}, {0, 0, true}));
    CHECK(loader::peak({1, (128LL << 20) - 8192, 0, 0}, {1, 128LL << 20, false}));
    CHECK(!loader::peak({1, 128LL << 20, 0, 0}, {1, (128LL << 20) + 8192, false}));
    const loader::Work same_key{2, kGiB - 8192, 1, 0};
    CHECK(!loader::peak(same_key, {2, kGiB, true}));
    const auto both = loader::peak(same_key, {1, kGiB, true});
    REQUIRE(both);
    CHECK_EQ(both->new_pins(), kGiB);
}

TEST(loader_fake_live_admission_keeps_reserves_and_counts_existing_pins_once) {
    Running run;
    REQUIRE(run.s != 0);
    Rig rig;
    const auto load = loader::peak({8, 0, 1, 4096}, {0, 0, true});
    REQUIRE(load);
    auto request = host_only();   // one GiB already planned, plus this load's new bytes
    auto& need = request.ranks.front();
    need.pinned += load->new_pins();
    need.pageable = load->new_pageable;
    need.misc = rad::kHostMiscAllowance;
    const auto required = need.pinned + need.pageable + need.misc;
    auto inputs = process_inputs();
    inputs.visible = inputs.selected = 1;
    // 2 GiB margin, 1 GiB staging reserve, 1 GiB live borrowed ring.
    inputs.shared_budget = Bytes::known(4 * kGiB + need.pinned);
    rig.pins.now = active(kGiB + 1, 0);
    rig.os.mem.avail = required + 6 * kGiB;
    rig.os.mem.commit_avail = required;
    brt::ProcessLiveSource src(inputs, brt::PoolBacking::HipMalloc, nullptr, nullptr, rig.readers());
    const LedgerMark before(run.h);
    CHECK_EQ(run.h.admit_live(run.s, request, src).admission.code, std::string("proc-cap"));
    rig.pins.now = active(kGiB, 0);
    --rig.os.mem.avail;
    CHECK_EQ(run.h.admit_live(run.s, request, src).admission.code, std::string("host-floor"));
    ++rig.os.mem.avail;
    --rig.os.mem.commit_avail;
    CHECK_EQ(run.h.admit_live(run.s, request, src).admission.code, std::string("commit"));
    CHECK(LedgerMark(run.h) == before);
    ++rig.os.mem.commit_avail;
    REQUIRE(run.h.admit_live(run.s, request, src).admission.ok);
    CHECK_EQ(run.h.view()->totals.pins(), need.pinned);
}

/* W3 ordering through the real native binding, with the rig's host-only seams. */
namespace {
struct ColdProbe final : brt::NativeCardProbe {
    explicit ColdProbe(Rig& r) : NativeCardProbe(0, "0000:09:00.0"), dev(r.probe) {}
    FakeProbe& dev;
    std::function<void()> at_hip;
    brt::CardReadTrace trace;

    brt::ProcessLiveSource source(Rig& rig) {
        auto process = process_inputs();
        process.selected = 1;   // retain all three visible devices for the pin cap
        return bind(process, brt::PoolBacking::Unknown, trace, rig.readers());
    }

    bool count(int* n, std::string*) override {
        dev.note("list");
        *n = static_cast<int>(dev.devs.size());
        return true;
    }
    bool address(int d, std::string* bdf, std::string*) override {
        *bdf = dev.devs.at(static_cast<std::size_t>(d)).address;
        return true;
    }
    bool open_adapter(int, AdapterIdentity* id, std::string*) override {
        *id = {0, 42, 42, true, 1, 9, 0, 0, 1};
        return true;
    }
    brt::DxgiLocal local_memory() override { return dev.dxgi_local(0); }
    bool current_device(int* d, std::string* why) override { return dev.current_device(d, why); }
    bool set_current_device(int d, std::string* why) override { return dev.set_current_device(d, why); }
    brt::HipMemInfo hip_mem_info_current() override {
        const auto sample = dev.hip_mem_info_current();
        if (at_hip) at_hip();
        return sample;
    }
};

brt::Request cold_request() {
    brt::Request req;
    req.what = "private one-card capture";
    req.private_card_commit = true;
    req.ranks = {rank(0, 9, kGiB, kGiB)};
    req.ranks.front().vram_pools = kGiB;
    return req;
}
}  // namespace

TEST(cold_native_first_hip_precedes_all_host_readings_and_job_commit_refusal) {
    Running run;
    REQUIRE(run.s != 0);
    Rig rig;
    ColdProbe probe(rig);
    rig.probe.current = 0;   // no switch to warm the device
    rig.os.commit = 12'242'944;
    constexpr std::int64_t after = 46'051'328;
    // The old reading fits. With setup included the job is one byte short.
    rig.os.job_now = {brt::JobRead::Limits, {true, 2 * kGiB + after - 1, -1}};
    probe.at_hip = [&] {
        rig.os.now = 6'000'000;
        rig.os.commit = after;
        rig.os.mem.avail = 50 * kGiB;
        rig.os.mem.commit_avail = 90 * kGiB;
        rig.pins.now = active(4 * kGiB, 13);
        rig.job.now = {brt::JobLedgerProbe::Read, 10 * kGiB, 2 * kGiB};
    };
    const LedgerMark before(run.h);
    auto src = probe.source(rig);
    const auto a = run.h.admit_live(run.s, cold_request(), src);
    REQUIRE(a.captured);
    CHECK(a.ticket.id && a.capacity.epoch == a.ticket.epoch);
    CHECK(!a.admission.ok && !a.admission.id && a.admission.code == "job-object");
    CHECK(LedgerMark(run.h) == before);
    const Log expected{"card:list", "card:get", "card:dx:0", "card:hip@0", "card:dx:0",
                       "os:clock", "os:memory", "os:commit", "os:job", "pins", "job", "job"};
    CHECK(rig.log == expected);
    CHECK_EQ(a.capacity.machine.process_commit, after);
    CHECK_EQ(a.capacity.machine.taken_ns, std::uint64_t{6'000'000});
    CHECK(a.capacity.machine.ram_avail == Bytes::known(50 * kGiB));
    CHECK(a.capacity.machine.commit_avail == Bytes::known(90 * kGiB));
    CHECK_EQ(a.capacity.engine_pinned, 4 * kGiB);
    CHECK_EQ(a.capacity.lib_pinned, std::int64_t{13});
    CHECK(a.capacity.job_pin_room == Bytes::known(8 * kGiB));
    REQUIRE_EQ(a.capacity.cards.size(), std::size_t{1});
    CHECK(a.capacity.cards.front().vram_free == Bytes::known(20 * kGiB));

    ++rig.os.job_now.limit.job;
    ColdProbe retry(rig);
    auto next = retry.source(rig);
    const auto exact = run.h.admit_live(run.s, cold_request(), next);
    CHECK(exact.ticket.id > a.ticket.id && exact.captured && exact.admission.ok && exact.admission.id);
    CHECK_EQ(count(rig.log, "card:hip@0"), 2);
    CHECK_EQ(count(rig.log, "os:memory"), 2);
}

TEST(cold_native_restores_before_host_and_keeps_each_limit) {
    Running run;
    REQUIRE(run.s != 0);
    struct Case { const char* code; void (*change)(Rig&); };
    const Case cases[] = {
        {"host-floor", [](Rig& r) { r.os.mem.avail = 7 * kGiB - 1; }},
        {"commit", [](Rig& r) { r.os.mem.commit_avail = kGiB - 1; }},
        {"proc-cap", [](Rig& r) { r.pins.now = active(30 * kGiB, 0); }},
        {"proc-cap", [](Rig& r) { r.pins.now = active(29 * kGiB, 1); }},
        {"unknown-pins", [](Rig& r) { r.pins.now = {}; }},
        {"job-limit", [](Rig& r) { r.job.now = {brt::JobLedgerProbe::Read, kGiB, 1}; }},
        {"job-object", [](Rig& r) { r.os.job_now = {}; }},
    };
    for (const auto& c : cases) {
        Rig rig;
        ColdProbe probe(rig);
        probe.at_hip = [&] { c.change(rig); };
        const LedgerMark before(run.h);
        auto src = probe.source(rig);
        const auto a = run.h.admit_live(run.s, cold_request(), src);
        CHECK_EQ(a.admission.code, std::string(c.code));
        CHECK(!a.admission.ok && !a.admission.id && LedgerMark(run.h) == before);
        CHECK(probe.trace.restores == 1 && !probe.trace.restore_failed && rig.probe.current == 2);
        const Log expected{"card:list", "card:get", "card:dx:0", "card:set:0", "card:get", "card:hip@0",
                           "card:set:2", "card:get", "card:dx:0", "os:clock", "os:memory", "os:commit",
                           "os:job", "pins", "job", "job"};
        CHECK(rig.log == expected);
    }
}

TEST(cold_native_identity_and_restore_failures_stop_before_host) {
    Running run;
    REQUIRE(run.s != 0);
    for (bool restore : {false, true}) {
        Rig rig;
        ColdProbe probe(rig);
        if (restore) rig.probe.refuse_set_to = 2;
        else rig.probe.devs[0].address = "0000:09:00.1";
        const LedgerMark before(run.h);
        auto src = probe.source(rig);
        const auto a = run.h.admit_live(run.s, cold_request(), src);
        CHECK(!a.captured && !a.admission.ok && !a.admission.id);
        CHECK(a.admission.code == "capture-failed" && a.reading == "cards");
        CHECK(probe.trace.restore_failed == restore && probe.trace.samples.empty());
        CHECK_EQ(count(rig.log, "card:hip@"), restore ? 1 : 0);
        CHECK_EQ(count(rig.log, "card:dx:"), restore ? 1 : 0);
        CHECK(!count(rig.log, "os:") && !count(rig.log, "pins") && !count(rig.log, "job"));
        CHECK(LedgerMark(run.h) == before);
    }
}

TEST(cold_native_machine_exception_after_restore_ends_capture) {
    Running run;
    REQUIRE(run.s != 0);
    Rig rig;
    ColdProbe probe(rig);
    rig.os.during = [] { throw std::runtime_error("machine unavailable"); };
    const LedgerMark before(run.h);
    auto src = probe.source(rig);
    const auto a = run.h.admit_live(run.s, cold_request(), src);
    CHECK(!a.captured && !a.admission.ok && !a.admission.id);
    CHECK(a.admission.code == "capture-failed" && a.reading == "machine");
    CHECK(has(a.admission.text, "machine unavailable"));
    CHECK(probe.trace.restores == 1 && !probe.trace.restore_failed && rig.probe.current == 2);
    CHECK(!count(rig.log, "pins") && !count(rig.log, "job"));
    CHECK(LedgerMark(run.h) == before);
}

TEST(cold_native_empty_ask_skips_device_and_epoch_change_during_hip_is_stale) {
    Running run;
    REQUIRE(run.s != 0);
    Rig rig;
    ColdProbe first_probe(rig);
    auto host_src = first_probe.source(rig);
    const auto held = run.h.admit_live(run.s, host_only(), host_src);
    REQUIRE(held.admission.ok);
    CHECK(!rig.probe.calls && first_probe.trace.samples.empty());
    brt::Realization rz;
    rz.session = run.s;
    rz.id = held.admission.id;
    rz.kind = brt::Kind::Pinned;
    rz.bytes = kGiB;
    rz.event = "weights-pool";
    ColdProbe probe(rig);
    bool realized = false;
    probe.at_hip = [&] { realized = run.h.realize(rz); };
    auto src = probe.source(rig);
    const auto a = run.h.admit_live(run.s, cold_request(), src);
    CHECK(realized && a.captured && a.ticket.id > held.ticket.id && a.ticket.epoch != run.h.live_epoch());
    CHECK(!a.admission.ok && !a.admission.id && a.admission.code == "stale-capacity");
    CHECK_EQ(run.h.view()->reservations.size(), std::size_t{1});
    CHECK_EQ(count(rig.log, "card:hip@"), 1);
    CHECK_EQ(count(rig.log, "os:memory"), 2);
}

namespace {
namespace cf = brl::brt::card_file;
using FileReader = cf::Reader;
using FileStamp = cf::detail::Stamp;

constexpr auto catalog_name = LR"(D:\models\catalog\model.rad)";
constexpr auto target_name = LR"(\\?\Volume{abcdef01-1234-5678-9000-123456789abc}\store\model.rad)";

struct FileScript {
    // 1 is private. 2..6 are borrowed. Reopening can reuse any borrowed value.
    std::array<FileStamp, 7> sample{};
    std::array<int, 7> reads{};
    int opens = 0, unprotects = 0, closes = 0, closed = 0;
    int unreadable = 0, change_on_second = 0;
    bool open_ok = true, protect_ok = true, protected_now = false;
    bool unprotect_ok = true, close_ok = true, lose_during_read = false;
    FileScript() {
        FileStamp s{};
        (void)cf::detail::volume_root(target_name, s.volume);
        s.serial = 0x1234567800000001ULL;
        s.id[0] = 9;
        s.id[15] = 1;
        s.bytes = 5 * kGiB + 7;
        s.created = 1;
        s.written = 2;
        s.changed = 3;
        s.attributes = 32;
        s.links = 2;
        s.fixed_disk = true;
        sample.fill(s);
    }
};

struct FilePort {
    using Handle = int;
    FileScript* f;
    bool valid(int h) const noexcept { return h >= 1 && h <= 6; }
    int open(const wchar_t*) const noexcept { ++f->opens; return f->open_ok ? 1 : 0; }
    bool protect(int h) const noexcept {
        f->protected_now = h == 1 && f->protect_ok;
        return f->protected_now;
    }
    bool protected_only(int h) const noexcept { return h == 1 && f->protected_now; }
    bool unprotect(int h) const noexcept {
        ++f->unprotects;
        if (!protected_only(h) || !f->unprotect_ok) return false;
        f->protected_now = false;
        return true;
    }
    bool close(int h) const noexcept {
        ++f->closes;
        f->closed = h;
        return !f->protected_now && f->close_ok;
    }
    bool read(int h, FileStamp& s) const noexcept {
        if (!valid(h) || f->unreadable == h) return false;
        s = f->sample[h];
        if (++f->reads[h] == 2 && h == f->change_on_second) ++s.changed;
        if (h != 1 && f->lose_during_read) f->protected_now = false;
        return true;
    }
};
using FileOwner = cf::Owner<FilePort>;
static_assert(!std::is_copy_constructible_v<FileOwner> && !std::is_move_constructible_v<FileOwner>);
}  // namespace

TEST(cold_file_junction_aliases_and_all_readers) {
    FileScript f;
    FileOwner owner(FilePort{&f});
    REQUIRE(owner.acquire(catalog_name));
    REQUIRE(f.protected_now && f.opens == 1 && f.reads[1] >= 2);
    REQUIRE(owner.check(FileReader::Main, 2));
    REQUIRE(owner.check_size(5 * kGiB + 7));
    REQUIRE(owner.check(FileReader::Sweep, 3));   // preflight
    for (int i = 0; i < 6; ++i) REQUIRE(owner.check(FileReader::Sweep, 4));
    REQUIRE(owner.check(FileReader::Mover, 5));
    REQUIRE(owner.check(FileReader::Warmer, 6));
    CHECK(f.reads[4] == 12 && f.reads[5] == 2 && f.reads[6] == 2);
    CHECK(f.protected_now && !f.closes && f.opens == 1);
    const auto done = owner.finish();
    CHECK(done.intact && done.released && f.closed == 1 && f.closes == 1);
    CHECK(!owner.check(FileReader::Main, 2) && !owner.stable());
    CHECK(!owner.acquire(catalog_name) && !owner.finish().released && f.closes == 1);
}

TEST(cold_file_resolved_volume_and_stream_boundaries) {
    cf::detail::Volume a{}, b{};
    REQUIRE(cf::detail::volume_root(target_name, a));
    REQUIRE(cf::detail::volume_root(LR"(\\?\Volume{abcdef01-1234-5678-9000-123456789abc}\alias.rad)", b));
    CHECK(a == b);
    CHECK(!cf::detail::volume_root(catalog_name, b));
    CHECK(!cf::detail::volume_root(LR"(\\server\share\model.rad)", b));
    CHECK(!cf::detail::volume_root(LR"(\\?\Volume{abcdef01-1234-5678-9000-123456789abc}\f:other)", b));
    CHECK(!cf::detail::volume_root(LR"(\\?\Volume{00000000-0000-0000-0000-000000000000}\f)", b));
    CHECK(!cf::detail::volume_root(LR"(\\?\Volume{abcdef01-1234-5678-9000-123456789abx}\f)", b));
    CHECK(!cf::detail::volume_root(LR"(\\?\Volume{abcdef01-1234-5678-9000-123456789abc}\)", b));
}

TEST(cold_file_each_reopen_checks_the_actual_handle) {
    for (const auto reader : {FileReader::Main, FileReader::Sweep, FileReader::Mover, FileReader::Warmer}) {
        for (int change = 0; change < 12; ++change) {
            FileScript f;
            FileOwner owner(FilePort{&f});
            REQUIRE(owner.acquire(catalog_name));
            REQUIRE(owner.check(FileReader::Main, 2));
            REQUIRE(owner.check(reader, 3));
            auto& s = f.sample[3];   // same name and recycled handle value
            switch (change) {
            case 0: s.volume[11] = L'b'; break;
            case 1: s.serial ^= 1ULL << 52; break;
            case 2: ++s.id[15]; break;
            case 3: ++s.bytes; break;
            case 4: ++s.written; break;
            case 5: ++s.changed; break;
            case 6: ++s.created; break;
            case 7: s.deleting = true; break;
            case 8: s.fixed_disk = false; break;
            case 9: s.directory = true; break;
            case 10: --s.links; break;
            case 11: f.unreadable = 3; break;
            }
            CHECK(!owner.check(reader, 3));
            CHECK(f.protected_now && !f.closes && !owner.check(reader, 2));
            const auto done = owner.finish();
            CHECK(!done.intact && done.released && f.closed == 1 && f.closes == 1);
        }
    }
}

TEST(cold_file_bad_start_and_invalid_borrows_are_terminal) {
    for (int bad = 0; bad < 10; ++bad) {
        FileScript f;
        FileOwner owner(FilePort{&f});
        auto& s = f.sample[1];
        switch (bad) {
        case 0: f.open_ok = false; break;
        case 1: f.protect_ok = false; break;
        case 2: s.serial = 0; break;
        case 3: s.id = {}; break;
        case 4: s.bytes = 0; break;
        case 5: s.fixed_disk = false; break;
        case 6: s.deleting = true; break;
        case 7: s.directory = true; break;
        case 8: f.unreadable = 1; break;
        case 9: f.change_on_second = 1; break;
        }
        CHECK(!owner.acquire(catalog_name));
        CHECK(!owner.acquire(catalog_name) && f.opens == 1);
        CHECK(!owner.check(FileReader::Main, 2));
        const auto done = owner.finish();
        CHECK(!done.intact && done.released && f.closes == (bad == 0 ? 0 : 1));
    }
    for (int h : {-1, 0, 1, 2}) {
        FileScript f;
        FileOwner owner(FilePort{&f});
        REQUIRE(owner.acquire(catalog_name));
        CHECK(!owner.check(h == 2 ? FileReader::Mover : FileReader::Main, h));
        CHECK(!owner.check(FileReader::Main, 2));
    }
}

TEST(cold_file_unstable_sample_or_owner_invalidates_load) {
    for (int bad = 0; bad < 5; ++bad) {
        FileScript f;
        FileOwner owner(FilePort{&f});
        REQUIRE(owner.acquire(catalog_name));
        REQUIRE(owner.check(FileReader::Main, 2));
        if (bad == 0) {
            CHECK(!owner.check_size(5 * kGiB + 6));
        } else if (bad == 1) {
            f.change_on_second = 3;
            CHECK(!owner.check(FileReader::Warmer, 3));
        } else if (bad == 2) {
            ++f.sample[1].changed;
            CHECK(!owner.check(FileReader::Sweep, 3));
        } else if (bad == 3) {
            owner.refuse();
            CHECK(!owner.stable());
        } else {
            ++f.sample[1].written;   // only detected on final release
        }
        const auto done = owner.finish();
        CHECK(!done.intact && done.released && f.closes == 1);
    }
}

TEST(cold_file_lost_guard_or_uncertain_close_never_retried) {
    for (int bad = 0; bad < 5; ++bad) {
        FileScript f;
        {
            FileOwner owner(FilePort{&f});
            REQUIRE(owner.acquire(catalog_name));
            REQUIRE(owner.check(FileReader::Main, 2));
            if (bad == 0) {
                f.lose_during_read = true;
                CHECK(!owner.check(FileReader::Mover, 3));
                f.protected_now = true;  // recycled value cannot restore ownership
            } else if (bad == 1) {
                ++f.sample[1].id[0];
                CHECK(!owner.stable());
            } else if (bad == 2) f.unreadable = 1;
            else if (bad == 3) f.unprotect_ok = false;
            else f.close_ok = false;
            const auto done = owner.finish();
            CHECK(!done.intact && !done.released);
            CHECK(!owner.finish().released);
        }
        CHECK(f.unprotects == (bad >= 3 ? 1 : 0));
        CHECK(f.closes == (bad == 4 ? 1 : 0));
    }
}

TEST(cold_file_unwind_keeps_guard_until_owner_destruction) {
    FileScript f;
    {
        FileOwner owner(FilePort{&f});
        REQUIRE(owner.acquire(catalog_name));
        REQUIRE(owner.check(FileReader::Main, 2));
        CHECK(!owner.acquire(catalog_name));
        CHECK(f.protected_now && !f.closes && f.opens == 1);
    }
    CHECK(f.closes == 1 && f.closed == 1 && !f.protected_now);
}

TEST(cold_file_reader_requires_view_section_unmap_and_descriptor_receipts) {
    for (unsigned bits = 0; bits < 16; ++bits) {
        cf::MainReceipt r;
        REQUIRE(r.begin());
        CHECK(!r.ready() && !r.complete());
        r.mapping(bits & 1, bits & 2);
        CHECK(r.ready() == ((bits & 3) == 3));
        CHECK(!r.complete());
        r.finish(bits & 4, bits & 8);
        CHECK(!r.ready() && r.complete() == (bits == 15));
        r.finish(true, true);
        CHECK(!r.complete());
    }
}

TEST(cold_file_reader_rejects_missing_reordered_or_duplicate_evidence) {
    for (int mode = 0; mode < 5; ++mode) {
        cf::MainReceipt r;
        if (mode == 0) r.mapping(true, true);
        const bool started = r.begin();
        CHECK(started == (mode != 0));
        if (mode == 1) CHECK(!r.begin());
        if (mode == 2) r.finish(true, true);
        if (mode == 3) r.mapping(true, true);
        if (mode != 4) r.mapping(true, true);
        r.finish(true, true);
        CHECK(!r.complete());
    }
}

RAD_TEST_MAIN()
