/* brt_live_job_room_test.cpp -- BRT W2's read-only job-room reader (win/brt/live_job_room.h), with
 * no GPU and no live behaviour changed.
 *
 * fake_*  the reader against scripted job-ledger probes: exact, exhausted and over-limit rooms, a
 *         zero limit, the one unlimited value, bad readings (negative limits and totals, the int64
 *         edges), an unreadable ledger kept apart from an unlimited one, a total and a limit that
 *         change while they are read, a probe that throws, the capture ticket, no stale room left
 *         in the output, a concurrent writer, and the reader feeding Host::admit_live through a
 *         LiveSource (a Bounded room too small and an unreadable room are both refused job-limit).
 * host_*  the production port in this test process, which is not a PPC rank: ppc::link_ctl() is
 *         null, so the room is Unbounded; a Ctl that maps no section reads unavailable.
 * section_*  (Windows only) a real control section made here, as ppc_ctl_test does: the reader
 *         follows the ledger's own reserve, release, shared bytes and limit, and agrees with its
 *         CAS at the exhausted edge. CPU only: nothing is pinned and no rank is linked. */
#include "rad_test.h"
#include "brt/brt.h"
#include "brt/card_spans.h"
#include "brt/card_loader_scratch.h"
#include "brt/card_scratch_slots.h"
#include "brt/card_loader_walk.h"
#include "brt/live_job_room.h"
#include "device/device.h"
#include "rad_format.h"
#include "ppc/ctl.h"
#include "rad_types.h"

#include <atomic>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace {
namespace brt = brl::brt;
using brt::JobLedgerFigures;
using brt::JobLedgerProbe;
using brt::JobRoomStatus;
using rad::hb::Bytes;
using rad::hb::State;

constexpr std::int64_t kMiB = std::int64_t{1} << 20;
constexpr std::int64_t kGiB = std::int64_t{1} << 30;
constexpr std::int64_t kMax = std::numeric_limits<std::int64_t>::max();
constexpr std::int64_t kMin = std::numeric_limits<std::int64_t>::min();

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

JobLedgerFigures read_fig(std::int64_t limit, std::int64_t total) {
    JobLedgerFigures f;
    f.probe = JobLedgerProbe::Read;
    f.limit = limit;
    f.total = total;
    return f;
}
JobLedgerFigures no_job() {
    JobLedgerFigures f;
    f.probe = JobLedgerProbe::NoJob;
    return f;
}
JobLedgerFigures unreadable() { return JobLedgerFigures{}; }

/* Returns the scripted probes in order, then repeats the last one. */
struct Script {
    std::vector<JobLedgerFigures> seq;
    std::size_t next = 0;
    int calls = 0;
    static JobLedgerFigures read(void* ctx) {
        auto* s = static_cast<Script*>(ctx);
        ++s->calls;
        if (s->seq.empty()) return JobLedgerFigures{};
        const JobLedgerFigures f = s->seq[s->next < s->seq.size() ? s->next : s->seq.size() - 1];
        if (s->next < s->seq.size()) ++s->next;
        return f;
    }
    brt::JobLedgerPort port() { return brt::JobLedgerPort{&Script::read, this}; }
};

/* A steady ledger: every probe reads the same figures. */
brt::JobRoomReading steady(JobLedgerFigures f) {
    Script s;
    s.seq = {f};
    return brt::read_job_room_now(s.port());
}

/* ------------------------------------------------------------------ bounded rooms */

TEST(fake_exact_room_is_limit_less_total) {
    const brt::JobRoomReading r = steady(read_fig(10 * kGiB, 4 * kGiB));
    CHECK(r.status == JobRoomStatus::Bounded);
    CHECK(r.room == Bytes::known(6 * kGiB));
    CHECK_EQ(r.limit, 10 * kGiB);
    CHECK_EQ(r.total, 4 * kGiB);
    CHECK_EQ(r.probes, 2);
    CHECK(r.why.empty());
    /* An empty ledger: the whole limit. */
    CHECK(steady(read_fig(10 * kGiB, 0)).room == Bytes::known(10 * kGiB));
    /* One byte short of the limit: one byte of room. */
    CHECK(steady(read_fig(10 * kGiB, 10 * kGiB - 1)).room == Bytes::known(1));
}

TEST(fake_exhausted_and_over_limit_rooms_saturate_at_zero) {
    const brt::JobRoomReading at = steady(read_fig(10 * kGiB, 10 * kGiB));
    CHECK(at.status == JobRoomStatus::Bounded);
    CHECK(at.room == Bytes::known(0));
    /* A limit lowered under what is held, or shared bytes set past it: Known 0, never negative. */
    const brt::JobRoomReading over = steady(read_fig(5 * kGiB, 10 * kGiB));
    CHECK(over.status == JobRoomStatus::Bounded);
    CHECK(over.room.state == State::Known);
    CHECK_EQ(over.room.v, std::int64_t{0});
}

TEST(fake_zero_limit_is_no_room_never_unlimited) {
    const brt::JobRoomReading r = steady(read_fig(0, 0));
    CHECK(r.status == JobRoomStatus::Bounded);
    CHECK(r.room == Bytes::known(0));
    CHECK(r.room.state != State::Unbounded);
}

TEST(fake_int64_edges_do_not_overflow) {
    CHECK(steady(read_fig(kMax, 0)).room == Bytes::known(kMax));
    CHECK(steady(read_fig(kMax, kMax)).room == Bytes::known(0));
    CHECK(steady(read_fig(kMax, 1)).room == Bytes::known(kMax - 1));
    CHECK(steady(read_fig(0, kMax)).room == Bytes::known(0));
    CHECK(steady(read_fig(1, kMax)).room == Bytes::known(0));
}

/* ------------------------------------------------------------------ unbounded and failed rooms */

TEST(fake_only_minus_one_is_unlimited) {
    const brt::JobRoomReading r = steady(read_fig(-1, 3 * kGiB));
    CHECK(r.status == JobRoomStatus::Unlimited);
    CHECK(r.room == Bytes::unbounded());
    CHECK(steady(read_fig(-1, 0)).room == Bytes::unbounded());
    CHECK(steady(read_fig(-1, kMax)).room == Bytes::unbounded());
}

TEST(fake_outside_a_job_is_unbounded) {
    const brt::JobRoomReading r = steady(no_job());
    CHECK(r.status == JobRoomStatus::NotInJob);
    CHECK(r.room == Bytes::unbounded());
    CHECK(r.why.empty());
}

TEST(fake_bad_readings_fail_closed) {
    /* Negative limits other than -1: the job's own CAS refuses every pin on them (hb::from_pin_limit
     * reads them as Known 0), so the reader never calls them unlimited. -18 is RAD_E_UNSUPPORTED,
     * what the non-Windows Ctl's ledger_limit() returns. */
    for (std::int64_t lim : {std::int64_t{-2}, std::int64_t{RAD_E_UNSUPPORTED}, kMin}) {
        const brt::JobRoomReading r = steady(read_fig(lim, 0));
        CHECK(r.status == JobRoomStatus::Inconsistent);
        CHECK(r.room == Bytes::unknown());
        CHECK(has(r.why, "neither a limit nor -1"));
    }
    /* A negative total would overstate the room: refused, with a limit or without one. */
    for (std::int64_t lim : {std::int64_t{-1}, std::int64_t{0}, 10 * kGiB, kMax}) {
        for (std::int64_t tot : {std::int64_t{-1}, kMin}) {
            const brt::JobRoomReading r = steady(read_fig(lim, tot));
            CHECK(r.status == JobRoomStatus::Inconsistent);
            CHECK(r.room == Bytes::unknown());
            CHECK(has(r.why, "total reads negative"));
        }
    }
}

TEST(fake_unreadable_ledger_is_unknown_not_unlimited) {
    const brt::JobRoomReading r = steady(unreadable());
    CHECK(r.status == JobRoomStatus::Unavailable);
    CHECK(r.room == Bytes::unknown());
    CHECK(r.room.state != State::Unbounded);
    CHECK(has(r.why, "cannot be read"));
    /* No port bound: unavailable too, with no probe taken. */
    const brt::JobRoomReading none = brt::read_job_room_now(brt::JobLedgerPort{});
    CHECK(none.status == JobRoomStatus::Unavailable);
    CHECK(none.room == Bytes::unknown());
    CHECK_EQ(none.probes, 0);
}

TEST(fake_a_probe_that_throws_is_unavailable) {
    brt::JobLedgerPort p;
    p.read = [](void*) -> JobLedgerFigures { throw std::runtime_error("fake probe failure"); };
    const brt::JobRoomReading r = brt::read_job_room_now(p);
    CHECK(r.status == JobRoomStatus::Unavailable);
    CHECK(r.room == Bytes::unknown());
    CHECK(has(r.why, "threw"));
}

TEST(fake_classify_alone_refuses_a_pair_that_disagrees) {
    /* read_job_room_now never hands such a pair on; the pure function still fails closed. */
    const brt::JobRoomReading lim = brt::classify_job_room(read_fig(10 * kGiB, 0), read_fig(8 * kGiB, 0));
    CHECK(lim.status == JobRoomStatus::Inconsistent && lim.room == Bytes::unknown());
    const brt::JobRoomReading mixed = brt::classify_job_room(no_job(), read_fig(10 * kGiB, 0));
    CHECK(mixed.status == JobRoomStatus::Unavailable && mixed.room == Bytes::unknown());
    const brt::JobRoomReading mixed2 = brt::classify_job_room(no_job(), unreadable());
    CHECK(mixed2.status == JobRoomStatus::Unavailable && mixed2.room == Bytes::unknown());
}

/* ------------------------------------------------------------------ figures that move */

TEST(fake_total_changing_between_probes_takes_the_smaller_room) {
    Script up;
    up.seq = {read_fig(10 * kGiB, 2 * kGiB), read_fig(10 * kGiB, 3 * kGiB)};
    const brt::JobRoomReading a = brt::read_job_room_now(up.port());
    CHECK(a.status == JobRoomStatus::Bounded);
    CHECK(a.room == Bytes::known(7 * kGiB));
    CHECK_EQ(a.probes, 2);
    Script down;
    down.seq = {read_fig(10 * kGiB, 3 * kGiB), read_fig(10 * kGiB, 2 * kGiB)};
    CHECK(brt::read_job_room_now(down.port()).room == Bytes::known(7 * kGiB));
}

TEST(fake_no_stale_room_between_reads) {
    /* One port, the ledger moving between calls: each call reads it again. */
    Script s;
    s.seq = {read_fig(10 * kGiB, 1 * kGiB), read_fig(10 * kGiB, 1 * kGiB), read_fig(10 * kGiB, 9 * kGiB),
             read_fig(10 * kGiB, 9 * kGiB), read_fig(-1, 9 * kGiB), read_fig(-1, 9 * kGiB),
             unreadable(),                  unreadable()};
    CHECK(brt::read_job_room_now(s.port()).room == Bytes::known(9 * kGiB));
    CHECK(brt::read_job_room_now(s.port()).room == Bytes::known(1 * kGiB));
    CHECK(brt::read_job_room_now(s.port()).room == Bytes::unbounded());
    CHECK(brt::read_job_room_now(s.port()).room == Bytes::unknown());
    CHECK_EQ(s.calls, 8);
}

TEST(fake_limit_changing_once_settles_and_every_time_fails_closed) {
    Script once;
    once.seq = {read_fig(10 * kGiB, 0), read_fig(8 * kGiB, 1 * kGiB), read_fig(8 * kGiB, 1 * kGiB)};
    const brt::JobRoomReading a = brt::read_job_room_now(once.port());
    CHECK(a.status == JobRoomStatus::Bounded);
    CHECK(a.room == Bytes::known(7 * kGiB));
    CHECK_EQ(a.limit, 8 * kGiB);
    CHECK_EQ(a.probes, 3);
    /* A limit that moves at every probe: bounded attempts, then Unknown. */
    static std::atomic<std::int64_t> moving{ 0 };
    moving = 0;
    brt::JobLedgerPort p;
    p.read = [](void*) { return read_fig(kGiB + moving.fetch_add(1), 0); };
    const brt::JobRoomReading b = brt::read_job_room_now(p);
    CHECK(b.status == JobRoomStatus::Inconsistent);
    CHECK(b.room == Bytes::unknown());
    CHECK_EQ(b.probes, 1 + brt::kJobRoomAttempts);
    CHECK(has(b.why, "changed on each"));
}

TEST(fake_job_link_changing_between_probes) {
    /* A job linked between two probes: the next stable pair decides. */
    Script appears;
    appears.seq = {no_job(), read_fig(4 * kGiB, 1 * kGiB), read_fig(4 * kGiB, 1 * kGiB)};
    const brt::JobRoomReading a = brt::read_job_room_now(appears.port());
    CHECK(a.status == JobRoomStatus::Bounded);
    CHECK(a.room == Bytes::known(3 * kGiB));
    /* Flapping between no job and a job on every probe: never Unbounded. */
    Script flap;
    for (int i = 0; i < 2 * (brt::kJobRoomAttempts + 2); ++i) flap.seq.push_back(i % 2 ? read_fig(4 * kGiB, 0) : no_job());
    const brt::JobRoomReading b = brt::read_job_room_now(flap.port());
    CHECK(b.status == JobRoomStatus::Inconsistent);
    CHECK(b.room == Bytes::unknown());
    /* Readable, then not: Unknown. */
    Script lost;
    lost.seq = {read_fig(4 * kGiB, 0), unreadable(), unreadable()};
    CHECK(brt::read_job_room_now(lost.port()).room == Bytes::unknown());
}

/* A ledger in shared memory as the reader sees it: a writer thread moves the total inside
 * [0, limit + 1 GiB] while readings are taken. Every reading is Bounded and within [0, limit]. */
TEST(fake_concurrent_writer_never_yields_more_than_the_limit) {
    static std::atomic<std::int64_t> limit{ 0 }, total{ 0 };
    limit = 8 * kGiB;
    total = 0;
    std::atomic<bool> done{ false };
    std::thread w([&] {
        std::int64_t t = 0;
        while (!done.load(std::memory_order_acquire)) {
            t = (t + 64 * kMiB) % (9 * kGiB);
            total.store(t, std::memory_order_release);
        }
    });
    brt::JobLedgerPort p;
    p.read = [](void*) {
        const std::int64_t l = limit.load(std::memory_order_acquire);
        return read_fig(l, total.load(std::memory_order_acquire));
    };
    int bad = 0;
    for (int i = 0; i < 20000; ++i) {
        const brt::JobRoomReading r = brt::read_job_room_now(p);
        if (r.status != JobRoomStatus::Bounded || r.room.state != State::Known || r.room.v < 0 ||
            r.room.v > 8 * kGiB)
            ++bad;
    }
    done = true;
    w.join();
    CHECK_EQ(bad, 0);
}

/* ------------------------------------------------------------------ the capture's ticket */

TEST(fake_reading_is_stamped_with_this_captures_ticket_and_overwrites_the_output) {
    Script s;
    s.seq = {read_fig(10 * kGiB, 4 * kGiB)};
    brt::CaptureAsk ask;
    ask.ticket = brt::CaptureTicket{7, 3};
    brt::LiveJobRoom out;
    out.ticket = brt::CaptureTicket{1, 1};
    out.room = Bytes::known(99 * kGiB);
    std::string why;
    brt::JobRoomReading detail;
    CHECK(brt::read_live_job_room(ask, &out, &why, s.port(), &detail));
    CHECK(out.ticket == ask.ticket);
    CHECK(out.room == Bytes::known(6 * kGiB));
    CHECK(detail.status == JobRoomStatus::Bounded);
    /* The next capture, the ledger now unreadable: its own ticket, and the earlier room is not left
     * behind in the output. */
    Script gone;
    gone.seq = {unreadable()};
    brt::CaptureAsk next;
    next.ticket = brt::CaptureTicket{8, 3};
    CHECK(brt::read_live_job_room(next, &out, &why, gone.port(), &detail));
    CHECK(out.ticket == next.ticket);
    CHECK(out.room == Bytes::unknown());
    CHECK(detail.status == JobRoomStatus::Unavailable);
    /* Calls that cannot be served. */
    why.clear();
    CHECK(!brt::read_live_job_room(ask, nullptr, &why, s.port()));
    CHECK(has(why, "no job-room reading"));
    why.clear();
    CHECK(!brt::read_live_job_room(ask, &out, &why, brt::JobLedgerPort{}));
    CHECK(has(why, "no job-ledger port"));
    why.clear();
    CHECK(!brt::read_live_job_room({}, &out, &why, s.port()));
    CHECK(has(why, "no capture ticket"));
    CHECK(out.ticket == next.ticket && out.room == Bytes::unknown());
}

/* ------------------------------------------------------------------ through Host::admit_live */

struct QuietPlatform final : brt::Platform {
    bool claim_instance(std::string*) override { return true; }
    void release_instance() override {}
    bool freeze_process(const brt::Selection&, std::string*) override { return true; }
    void thaw_process() override {}
};

rad::hb::Snapshot one_card_machine() {
    rad::hb::Snapshot m;
    m.visible = m.selected = 1;
    m.shared_budget = Bytes::known(34 * kGiB);
    m.ram_total = Bytes::known(128 * kGiB);
    m.ram_avail = Bytes::known(100 * kGiB);
    m.commit_avail = Bytes::unbounded();
    m.job_object = Bytes::unbounded();
    return m;
}

/* Everything but the job room is fixed; the job room comes from the reader on a scripted ledger. */
struct ReaderSource final : brt::LiveSource {
    Script ledger;
    brt::JobRoomReading last;
    bool read_machine(const brt::CaptureAsk& a, brt::LiveMachine* out, std::string*) override {
        out->ticket = a.ticket;
        out->machine = one_card_machine();
        return true;
    }
    bool read_pins(const brt::CaptureAsk& a, brt::LivePins* out, std::string*) override {
        out->ticket = a.ticket;
        out->engine = Bytes::known(0);
        out->lib = Bytes::known(0);
        return true;
    }
    bool read_job_room(const brt::CaptureAsk& a, brt::LiveJobRoom* out, std::string* why) override {
        ledger.next = 0;
        return brt::read_live_job_room(a, out, why, ledger.port(), &last);
    }
    bool read_cards(const brt::CaptureAsk& a, brt::LiveCards* out, std::string*) override {
        out->ticket = a.ticket;
        for (int card : a.cards) out->cards.push_back({card, Bytes::known(31 * kGiB)});
        return true;
    }
};

TEST(fake_reader_feeds_admit_live) {
    QuietPlatform p;
    brt::Host h(p);
    std::string why;
    REQUIRE(h.start(brt::parse_selector(nullptr), &why));
    const brt::SessionId s = h.open_session(&why);
    brt::Request req;
    req.what = "job-room reader";
    brt::RankNeed n;
    n.card = 3;
    n.pinned = 1 * kGiB;
    n.vram_committed = 1 * kGiB;
    req.ranks.push_back(n);
    ReaderSource src;
    /* 512 MiB of job room for a 1 GiB pin: refused by the job limit. */
    src.ledger.seq = {read_fig(4 * kGiB, 4 * kGiB - 512 * kMiB)};
    brt::LiveAdmission tight = h.admit_live(s, req, src);
    CHECK(!tight.admission.ok);
    CHECK_EQ(tight.admission.code, std::string("job-limit"));
    CHECK(tight.capacity.job_pin_room == Bytes::known(512 * kMiB));
    CHECK(h.view()->reservations.empty());
    /* An identified job whose ledger cannot be read: refused, never admitted as unlimited. */
    src.ledger.seq = {unreadable()};
    brt::LiveAdmission unread = h.admit_live(s, req, src);
    CHECK(!unread.admission.ok);
    CHECK_EQ(unread.admission.code, std::string("job-limit"));
    CHECK(src.last.status == JobRoomStatus::Unavailable);
    CHECK(h.view()->reservations.empty());
    /* A bad limit: refused the same way. */
    src.ledger.seq = {read_fig(-2, 0)};
    CHECK(!h.admit_live(s, req, src).admission.ok);
    CHECK(h.view()->reservations.empty());
    /* 2 GiB of room: granted, on this capture's ticket. */
    src.ledger.seq = {read_fig(4 * kGiB, 2 * kGiB)};
    brt::LiveAdmission fits = h.admit_live(s, req, src);
    CHECK(fits.admission.ok && fits.admission.id != 0);
    CHECK(fits.capacity.job_pin_room == Bytes::known(2 * kGiB));
    CHECK(fits.ticket.id != tight.ticket.id);
    /* No job: Unbounded, granted. */
    src.ledger.seq = {no_job()};
    brt::LiveAdmission free_ = h.admit_live(s, req, src);
    CHECK(free_.admission.ok);
    CHECK(free_.capacity.job_pin_room == Bytes::unbounded());
    CHECK_EQ(h.view()->reservations.size(), std::size_t{2});
    CHECK(h.stop());
}

/* ------------------------------------------------------------------ this process, for real */

TEST(host_this_process_is_not_a_rank_and_reads_unbounded) {
    REQUIRE(rad::ppc::link_ctl() == nullptr);
    const brt::JobRoomReading r = brt::read_job_room_now(brt::linked_job_ledger());
    CHECK(r.status == JobRoomStatus::NotInJob);
    CHECK(r.room == Bytes::unbounded());
    CHECK_EQ(r.probes, 2);
    brt::CaptureAsk ask;
    ask.ticket = brt::CaptureTicket{42, 9};
    brt::LiveJobRoom out;
    std::string why;
    CHECK(brt::read_live_job_room(ask, &out, &why));   /* the production port */
    CHECK(out.ticket == ask.ticket);
    CHECK(out.room == Bytes::unbounded());
}

TEST(host_a_ctl_with_no_section_is_unavailable) {
    /* Never opened: no section on any platform (off Windows Ctl::open is unsupported). */
    rad::ppc::Ctl none;
    std::int64_t limit = 123, total = 456;
    CHECK(!none.ledger_read(&limit, &total));
    CHECK_EQ(limit, std::int64_t{123});   /* untouched */
    CHECK_EQ(total, std::int64_t{456});
    CHECK(brt::job_ledger_figures(&none).probe == JobLedgerProbe::Unreadable);
    CHECK(brt::job_ledger_figures(nullptr).probe == JobLedgerProbe::NoJob);
    brt::JobLedgerPort p;
    p.ctx = &none;
    p.read = [](void* c) { return brt::job_ledger_figures(static_cast<const rad::ppc::Ctl*>(c)); };
    const brt::JobRoomReading r = brt::read_job_room_now(p);
    CHECK(r.status == JobRoomStatus::Unavailable);
    CHECK(r.room == Bytes::unknown());
}

#if defined(_WIN32)
std::string fresh_job() {
    static std::atomic<int> n{ 0 };
    return "lj" + std::to_string(GetCurrentProcessId()) + "-" + std::to_string(n.fetch_add(1));
}

/* A real control section, made and opened in this process; no rank is linked. */
TEST(section_reader_follows_the_job_ledger) {
    const std::string job = fresh_job();
    rad::ppc::Ctl sup;
    REQUIRE_OK(sup.create(job, 2, 128 << 10, 21));
    rad::ppc::Ctl r0;
    REQUIRE_OK(r0.open(job, 0, 2));
    brt::JobLedgerPort p;
    p.ctx = &r0;
    p.read = [](void* c) { return brt::job_ledger_figures(static_cast<const rad::ppc::Ctl*>(c)); };
    /* A new section has no limit: -1, unlimited. */
    CHECK(brt::read_job_room_now(p).status == JobRoomStatus::Unlimited);
    sup.ledger_set_limit(10 * kGiB);
    CHECK(brt::read_job_room_now(p).room == Bytes::known(10 * kGiB));
    CHECK_OK(r0.ledger_reserve(3 * kGiB));
    CHECK(brt::read_job_room_now(p).room == Bytes::known(7 * kGiB));
    sup.ledger_set_shared(1 * kGiB);
    CHECK(brt::read_job_room_now(p).room == Bytes::known(6 * kGiB));
    /* Exhausted exactly: the reader says 0 and the job's CAS refuses the next byte. */
    CHECK_OK(r0.ledger_reserve(6 * kGiB));
    CHECK(brt::read_job_room_now(p).room == Bytes::known(0));
    CHECK_EQ(r0.ledger_reserve(1), (int)RAD_E_NOMEM);
    /* A limit lowered under what is held: 0, not negative. */
    sup.ledger_set_limit(5 * kGiB);
    CHECK(brt::read_job_room_now(p).room == Bytes::known(0));
    sup.ledger_set_limit(0);
    CHECK(brt::read_job_room_now(p).room == Bytes::known(0));
    sup.ledger_set_limit(-1);
    CHECK(brt::read_job_room_now(p).room == Bytes::unbounded());
    sup.ledger_set_limit(-2);
    CHECK(brt::read_job_room_now(p).status == JobRoomStatus::Inconsistent);
    CHECK_EQ(r0.ledger_reserve(1), (int)RAD_E_NOMEM);   /* the CAS agrees: -2 is no room */
    sup.ledger_set_limit(10 * kGiB);
    r0.ledger_release(9 * kGiB);
    sup.ledger_set_shared(0);
    CHECK(brt::read_job_room_now(p).room == Bytes::known(10 * kGiB));
    /* The supervisor's own view reads the same ledger. */
    CHECK(brt::job_ledger_figures(&sup).probe == JobLedgerProbe::Read);
    /* Closed: unavailable, never unlimited. */
    r0.close();
    CHECK(brt::read_job_room_now(p).status == JobRoomStatus::Unavailable);
    CHECK(rad::ppc::link_ctl() == nullptr);   /* nothing here linked this process to the job */
}
#endif

/* TP1 device sizing. Synthetic byte counts, no live readers or device calls. */
namespace spans = brt::card_spans;
static_assert(spans::detail::kPageMin == rad::kPageMin);
static_assert(spans::detail::kPoolAlign == RAD_ALIGN_POOL);
static_assert(spans::detail::kRoomUnit == 2 * kMiB);
static_assert(spans::detail::kUnit == RAD_ALIGN_UNIT);

struct FakeSpans {
    spans::Layout layout;
    brt::Request base;

    FakeSpans() {
        layout.tp = 1;
        layout.owner = 7;
        layout.bus = 3;
        layout.path = spans::Path::Elastic;
        layout.granule = 4 * kMiB;
        layout.weights = 5 * kMiB;
        layout.kv = 3 * kMiB;
        layout.kv_reserve = 9 * kMiB;
        layout.kv_extent_limit = 4 * kMiB;
        layout.arena = 2 * kMiB;
        layout.staging = layout.batch = 2 * kMiB - 1;
        layout.mm = layout.pix = layout.crd = layout.cu = 0;
        layout.tier_stage = layout.tier_index = layout.prefetch = 0;
        layout.weight_tables = layout.route_rows = 0;
        layout.step_slots = 512;
        layout.eog = 4;
        layout.complete = layout.growth_bounded = true;
        brt::RankNeed n;
        n.card = 3;
        n.vram_pools = 8 * kMiB;
        n.vram_committed = 12 * kMiB - 1;
        base.ranks.push_back(n);
    }

    void add_tier() {
        layout.tier_stage = 4 * kMiB + 1;
        layout.tier_index = 4;
        layout.staging += 8 * kMiB;   // W2 already holds 6 + 2 MiB
        base.ranks[0].vram_committed += 8 * kMiB;
    }

    spans::Result size(brt::PoolBacking policy = brt::PoolBacking::Unknown) const {
        return spans::size_for_open(base, layout, policy);
    }
};

TEST(fake_spans_elastic_separates_va_backing_and_job_holds) {
    FakeSpans f;
    const auto r = f.size();
    REQUIRE(r.status == spans::Status::Ok);
    CHECK_EQ(r.weights.physical, 8 * kMiB);
    CHECK_EQ(r.weights.ordinary, 5 * kMiB);   // dispatch fallback uses the request
    CHECK_EQ(r.weights.room, 8 * kMiB);       // paging covers the 6 MiB fallback
    CHECK_EQ(r.kv.physical, 4 * kMiB);
    CHECK_EQ(r.kv.va, 12 * kMiB);
    CHECK_EQ(r.kv.ordinary, 0);
    CHECK_EQ(r.kv.room, 4 * kMiB);
    CHECK_EQ(r.arena.va, 4 * kMiB);           // exactly kPageMin
    CHECK_EQ(r.arena.room, 4 * kMiB);
    CHECK_EQ(r.staging.va, 0);                // one byte below
    CHECK_EQ(r.staging.physical, 2 * kMiB - 1);
    CHECK_EQ(r.staging.room, 2 * kMiB);
    CHECK_EQ(r.supplemental.physical, 516);
    CHECK_EQ(r.supplemental.room, 4 * kMiB);  // slots and EOG each need a room unit
    CHECK_EQ(r.total.va, 24 * kMiB);
    CHECK_EQ(r.total.raw_va, 34 * kMiB);      // +4 each for weights and arena, +2 for KV
    CHECK_EQ(r.total.physical, 18 * kMiB + 515);
    CHECK_EQ(r.total.ordinary, 9 * kMiB + 515);
    CHECK_EQ(r.physical_included, 12 * kMiB - 1);
    CHECK_EQ(r.physical_delta, 6 * kMiB + 516);
    CHECK_EQ(r.total.room, 22 * kMiB);
    CHECK_EQ(r.room_delta, 10 * kMiB + 1);
    CHECK_EQ(r.job_included, 8 * kMiB);
    CHECK_EQ(r.job_delta, 4 * kMiB + 515);    // arena, batch, slots and EOG exactly once
    CHECK_EQ(r.job_hold, 12 * kMiB + 515);    // retains W2 KV allowance
    CHECK_EQ(f.base.ranks[0].vram_reserved, 0);
    CHECK_EQ(f.base.ranks[0].vram_committed, r.physical_included);
    CHECK_EQ(f.base.ranks[0].vram_pools, r.job_included);
}

TEST(fake_spans_ordinary_kv_takes_whole_range_and_either_covers_both) {
    FakeSpans f;
    ++f.layout.kv_reserve;
    f.layout.kv_extent_limit = -1;   // both modes cover the entire range
    f.layout.path = spans::Path::Ordinary;
    f.layout.granule = 0;
    const auto a = f.size(brt::PoolBacking::HipMalloc);
    REQUIRE(a.status == spans::Status::Ok);
    CHECK_EQ(a.total.va, 0);
    CHECK_EQ(a.total.raw_va, 0);
    CHECK_EQ(a.kv.physical, 9 * kMiB + 1);
    CHECK_EQ(a.kv.room, 10 * kMiB);
    CHECK_EQ(a.weights.room, 6 * kMiB);
    CHECK_EQ(a.total.room, 24 * kMiB);
    CHECK_EQ(a.room_delta, 12 * kMiB + 1);
    CHECK_EQ(a.physical_hold, 18 * kMiB + 516);
    CHECK_EQ(a.job_hold, a.physical_hold);
    CHECK_EQ(a.job_delta, 10 * kMiB + 516);
    f.layout.path = spans::Path::Either;
    f.layout.granule = 4 * kMiB;
    const auto b = f.size();
    REQUIRE(b.status == spans::Status::Ok);
    CHECK_EQ(b.kv.physical, 12 * kMiB);
    CHECK_EQ(b.kv.ordinary, 9 * kMiB + 1);
    CHECK_EQ(b.kv.room, 12 * kMiB);   // larger of the two paths, charged once
    CHECK_EQ(b.total.room, 30 * kMiB);
    CHECK_EQ(b.room_delta, 18 * kMiB + 1);
    CHECK_EQ(b.total.va, 24 * kMiB);
    CHECK_EQ(b.total.raw_va, 36 * kMiB);
    CHECK_EQ(b.physical_hold, 26 * kMiB + 515);
    CHECK_EQ(b.job_hold, a.job_hold);
}

TEST(fake_spans_elastic_tail_requires_enforced_granule_limit) {
    FakeSpans f;
    for (std::int64_t limit : {std::int64_t{-1}, std::int64_t{0}}) {
        f.layout.kv_extent_limit = limit;
        CHECK(f.size().status == spans::Status::Unbounded);
    }
    f.layout.kv_extent_limit = f.layout.kv;   // an unrounded byte budget cannot prove a granule cap
    CHECK(f.size().status == spans::Status::Inconsistent);
    f.layout.kv_extent_limit = 8 * kMiB;
    CHECK(f.size().status == spans::Status::Inconsistent);
    f.layout.kv_extent_limit = -1;
    f.layout.kv_reserve = 4 * kMiB;     // no VA beyond the covered granules
    CHECK(f.size().status == spans::Status::Ok);
}

TEST(fake_spans_small_elastic_kv_ignores_dispatch_threshold) {
    FakeSpans f;
    f.layout.kv_extent_limit = -1;
    f.layout.weights = f.layout.kv = kMiB;
    f.base.ranks[0].vram_pools = 2 * kMiB;
    f.base.ranks[0].vram_committed = 6 * kMiB - 1;
    for (std::int64_t reserve : {std::int64_t{0}, kMiB - 1, kMiB}) {
        f.layout.kv_reserve = reserve;
        const auto r = f.size();
        REQUIRE(r.status == spans::Status::Ok);
        CHECK_EQ(r.weights.physical, kMiB);
        CHECK_EQ(r.weights.room, 2 * kMiB);
        CHECK_EQ(r.weights.va, 0);
        CHECK_EQ(r.kv.physical, 4 * kMiB);
        CHECK_EQ(r.kv.va, 4 * kMiB);
        CHECK_EQ(r.kv.room, 4 * kMiB);
        CHECK_EQ(r.total.room, 16 * kMiB);
    }
    f.layout.path = spans::Path::Either;
    f.layout.kv_reserve = kMiB + 1;
    const auto either = f.size();
    REQUIRE(either.status == spans::Status::Ok);
    CHECK_EQ(either.kv.ordinary, kMiB + 1);
    CHECK_EQ(either.kv.room, 4 * kMiB);   // subthreshold fallback cannot shrink elastic room
    CHECK_EQ(either.total.room, 16 * kMiB);
}

TEST(fake_spans_batch_media_round_individually) {
    FakeSpans f;
    f.layout.batch = 2 * kMiB + 1;
    f.layout.mm = f.layout.pix = 2 * kMiB + 2;
    f.layout.crd = 16;
    f.layout.cu = 8;
    f.layout.staging = 6 * kMiB + 29;
    f.base.ranks[0].vram_committed = 16 * kMiB + 29;
    const auto r = f.size();
    REQUIRE(r.status == spans::Status::Ok);
    CHECK_EQ(r.staging.physical, 12 * kMiB + 24);   // one aggregate would round to only 8 MiB
    CHECK_EQ(r.staging.va, 12 * kMiB);
    CHECK_EQ(r.staging.raw_va, 24 * kMiB);
    CHECK_EQ(r.staging.ordinary, 6 * kMiB + 29);
    CHECK_EQ(r.staging.room, 16 * kMiB);   // 4 + 4 + 4 + 2 + 2
    CHECK_EQ(r.total.room, 36 * kMiB);
    f.layout.mm = 0;
    CHECK(f.size().status == spans::Status::Invalid);
}

TEST(fake_spans_tier_preserves_each_w2_allowance) {
    FakeSpans f;
    f.add_tier();
    const auto r = f.size();
    REQUIRE(r.status == spans::Status::Ok);
    CHECK_EQ(r.staging.ordinary, 6 * kMiB + 4);
    CHECK_EQ(r.staging.physical, 10 * kMiB + 3);
    CHECK_EQ(r.staging.va, 8 * kMiB);
    CHECK_EQ(r.staging.room, 12 * kMiB);   // batch 2, stage 8, index 2
    CHECK_EQ(r.total.room, 32 * kMiB);
    CHECK_EQ(r.room_delta, 12 * kMiB + 1);
    CHECK_EQ(r.physical_hold - r.total.physical, 2 * kMiB - 4);   // index slack cannot fund stage
    CHECK_EQ(r.physical_delta, 8 * kMiB + 516);
    CHECK_EQ(r.job_delta, 8 * kMiB + 520);
    f.layout.tier_index = 0;
    CHECK(f.size().status == spans::Status::Invalid);
}

TEST(fake_spans_supplemental_distinguishes_dispatch_and_native) {
    FakeSpans f;
    f.layout.weight_tables = 2 * kMiB + 64;
    f.layout.route_rows = 32;
    const spans::Extra extras[] = {{spans::Origin::Dispatch, 2 * kMiB + 1},
                                   {spans::Origin::Native, 2 * kMiB + 1}};
    f.layout.extras = extras;
    const auto r = f.size();
    REQUIRE(r.status == spans::Status::Ok);
    CHECK_EQ(r.supplemental.va, 8 * kMiB);
    CHECK_EQ(r.supplemental.physical, 10 * kMiB + 549);
    CHECK_EQ(r.supplemental.ordinary, 6 * kMiB + 614);
    CHECK_EQ(r.supplemental.room, 18 * kMiB);
    CHECK_EQ(r.total.room, 36 * kMiB);
    CHECK_EQ(r.physical_delta, 16 * kMiB + 549);
    CHECK_EQ(r.job_delta, 10 * kMiB + 613);
}

TEST(fake_spans_refuse_unknown_policy_geometry_and_growth) {
    FakeSpans f;
    CHECK(f.size(brt::PoolBacking::VirtualMemory).status == spans::Status::Unsupported);
    CHECK(f.size(brt::PoolBacking::HipMalloc).status == spans::Status::Unsupported);
    CHECK(f.size(static_cast<brt::PoolBacking>(99)).status == spans::Status::Unsupported);
    for (std::int64_t g : {kMin, std::int64_t{0}, kMiB, 3 * kMiB, 128 * kMiB}) {
        f.layout.granule = g;
        CHECK(f.size().status == spans::Status::Unsupported);
    }
    f.layout.granule = 2 * kMiB;
    f.layout.path = spans::Path::Unknown;
    CHECK(f.size().status == spans::Status::Unsupported);
    f.layout.path = spans::Path::Ordinary;
    CHECK(f.size().status == spans::Status::Invalid);
    f.layout.granule = 0;
    CHECK(f.size(brt::PoolBacking::VirtualMemory).status == spans::Status::Unsupported);
    f.layout.growth_bounded = false;
    CHECK(f.size().status == spans::Status::Unbounded);
    f.layout.path = spans::Path::Elastic;
    f.layout.granule = 2 * kMiB;
    CHECK(f.size().status == spans::Status::Unbounded);
    f.layout.growth_bounded = true;
    f.layout.prefetch = kMiB;
    CHECK(f.size().status == spans::Status::Unsupported);
}

TEST(fake_spans_refuse_missing_or_malformed_allocation_facts) {
    using L = spans::Layout;
    for (auto field : {&L::weights, &L::kv, &L::kv_reserve, &L::arena, &L::staging, &L::prefetch,
                       &L::batch, &L::mm, &L::pix, &L::crd, &L::cu, &L::tier_stage, &L::tier_index,
                       &L::weight_tables, &L::route_rows, &L::step_slots, &L::eog}) {
        FakeSpans f;
        f.layout.*field = -1;
        CHECK(f.size().status == spans::Status::Invalid);
    }
    for (auto field : {&L::weights, &L::kv, &L::arena, &L::batch, &L::step_slots, &L::eog}) {
        FakeSpans f;
        f.layout.*field = 0;
        CHECK(f.size().status == spans::Status::Invalid);
    }
    FakeSpans f;
    spans::Extra extra[] = {{spans::Origin::Unknown, 1}};
    f.layout.extras = extra;
    CHECK(f.size().status == spans::Status::Unsupported);
    extra[0] = {spans::Origin::Native, 0};
    CHECK(f.size().status == spans::Status::Invalid);
    f.layout.extras = {};
    f.layout.complete = false;
    CHECK(f.size().status == spans::Status::Invalid);
    f.layout.complete = true;
    f.layout.tp = 2;
    CHECK(f.size().status == spans::Status::Invalid);
    f.layout.tp = 1;
    f.layout.owner = 0;
    CHECK(f.size().status == spans::Status::Invalid);
}

TEST(fake_spans_refuse_wrong_rank_or_modified_base) {
    FakeSpans f;
    auto& n = f.base.ranks[0];
    n.rank = 1;
    CHECK(f.size().status == spans::Status::Invalid);
    n.rank = 0;
    n.card = 9;
    CHECK(f.size().status == spans::Status::Invalid);
    n.card = 3;
    n.vram_pools_known = false;
    CHECK(f.size().status == spans::Status::Invalid);
    n.vram_pools_known = true;
    n.vram_committed_known = false;
    CHECK(f.size().status == spans::Status::Invalid);
    n.vram_committed_known = true;
    n.vram_reserved = 1;
    CHECK(f.size().status == spans::Status::Invalid);
    n.vram_reserved = 0;
    --n.vram_pools;
    CHECK(f.size().status == spans::Status::Inconsistent);
    ++n.vram_pools;
    ++n.vram_committed;
    CHECK(f.size().status == spans::Status::Inconsistent);
    ++f.layout.staging;   // totals agree, individual slabs still disagree
    CHECK(f.size().status == spans::Status::Inconsistent);
    f.base.ranks.resize(2);
    CHECK(f.size().status == spans::Status::Invalid);
    f.base.ranks.clear();
    CHECK(f.size().status == spans::Status::Invalid);
}

TEST(fake_spans_refuse_overflow_without_partial_totals) {
    FakeSpans f;
    f.layout.kv_reserve = kMax;
    CHECK(f.size().status == spans::Status::Overflow);
    f.layout.kv_reserve = 0;
    f.layout.weights = kMax - (kMiB - 1);
    CHECK(f.size().status == spans::Status::Overflow);
    f.layout.weights = 5 * kMiB;
    spans::Extra extra[] = {{spans::Origin::Dispatch, kMax - 4 * kMiB}};
    f.layout.extras = extra;
    CHECK(f.size().status == spans::Status::Overflow);   // paging chunk count
    extra[0] = {spans::Origin::Native, kMax - 1024};
    const auto over = f.size();
    CHECK(over.status == spans::Status::Overflow);
    CHECK_EQ(over.weights.physical, 0);
    CHECK_EQ(over.total.raw_va, 0);
    CHECK_EQ(over.job_hold, 0);
    CHECK_EQ(over.total.room, 0);
    CHECK_EQ(over.room_delta, 0);
    CHECK(!over.covered_rank);
    extra[0] = {spans::Origin::Dispatch, 1LL << 62};
    CHECK(f.size().status == spans::Status::Overflow);   // physical and VA fit separately only
}

TEST(fake_spans_native_rounding_checks_the_intermediate) {
    spans::Span s;
    // The native expression evaluates bytes + unit before subtracting one.
    CHECK(!spans::detail::add_dispatch(s, kMax - 2 * kMiB + 1, 0));
    CHECK_EQ(s.room, 0);
    REQUIRE(spans::detail::add_dispatch(s, kMax - 2 * kMiB, 0));
    CHECK_EQ(s.room, kMax - 2 * kMiB + 1);
    CHECK_EQ(s.ordinary, kMax - 2 * kMiB);
}

// Leave exactly the largest representable multiple of 2 MiB for room plus VA.
// One more native byte crosses the next unit while backing plus VA still fits.
void check_room_overflow(FakeSpans f, std::int64_t room, std::int64_t va) {
    constexpr auto last = kMax - 2 * kMiB + 1;
    spans::Extra extra[] = {{spans::Origin::Native, last - room - va}};
    f.layout.extras = extra;
    const auto fit = f.size();
    REQUIRE(fit.status == spans::Status::Ok);
    CHECK_EQ(fit.total.room, last - va);
    CHECK_EQ(fit.total.raw_va, va);
    CHECK(fit.physical_hold < kMax - va);
    ++extra[0].bytes;
    const auto over = f.size();
    CHECK(over.status == spans::Status::Overflow);
    CHECK_EQ(over.total.room, 0);
    CHECK_EQ(over.total.raw_va, 0);
    CHECK_EQ(over.job_hold, 0);
    CHECK(!over.covered_rank);
}

TEST(fake_spans_refuse_room_and_room_plus_va_overflow) {
    FakeSpans f;
    check_room_overflow(f, 22 * kMiB, 34 * kMiB);
    f.layout.path = spans::Path::Either;
    check_room_overflow(f, 30 * kMiB, 36 * kMiB);
    f.layout.path = spans::Path::Ordinary;
    f.layout.granule = 0;
    check_room_overflow(f, 24 * kMiB, 0);
    f.add_tier();
    check_room_overflow(f, 32 * kMiB, 0);
}

TEST(fake_spans_covered_rank_preserves_host_charges) {
    FakeSpans f;
    auto& base = f.base.ranks[0];
    base.pinned = 7;
    base.pageable = 11;
    base.misc = 13;
    base.checkpoint_pin_bound = 17;
    const auto r = f.size();
    REQUIRE(r.status == spans::Status::Ok);
    REQUIRE(r.covered_rank.has_value());
    CHECK_EQ(r.covered_rank->pinned, 7);
    CHECK_EQ(r.covered_rank->pageable, 11);
    CHECK_EQ(r.covered_rank->misc, 13);
    CHECK_EQ(r.covered_rank->checkpoint_pin_bound, 17);
    base = *r.covered_rank;
    CHECK(!f.size().covered_rank);   // never extend the already covered rank again
}

void check_span_limits(const FakeSpans& f, std::int64_t room, std::int64_t job, std::int64_t va,
                       brt::PoolBacking policy = brt::PoolBacking::Unknown) {
    const auto r = f.size(policy);
    REQUIRE(r.status == spans::Status::Ok);
    REQUIRE(r.covered_rank.has_value());
    auto ask = f.base;
    auto& n = ask.ranks[0];
    CHECK_EQ(n.vram_committed + r.physical_delta, r.physical_hold);
    CHECK_EQ(n.vram_committed + r.room_delta, room);
    CHECK_EQ(n.vram_pools + r.job_delta, job);
    n = *r.covered_rank;
    CHECK_EQ(n.rank, 0);
    CHECK_EQ(n.card, 3);
    CHECK(n.vram_committed_known && n.vram_pools_known);
    CHECK_EQ(n.vram_committed, room);
    CHECK_EQ(n.vram_committed, r.total.room);
    CHECK_EQ(n.vram_reserved, va);
    CHECK_EQ(n.vram_reserved, r.total.raw_va);
    CHECK_EQ(n.vram_pools, job);
    CHECK_EQ(n.vram_pools, r.job_hold);
    brt::Ledger ledger;
    brt::Capacity c;
    c.epoch = ledger.epoch();
    c.machine = one_card_machine();
    c.pool_backing = policy;
    c.machine.process_commit = kGiB;
    c.machine.job_object = Bytes::known(kGiB + job);
    c.cards.push_back({3, Bytes::known(room)});
    CHECK(ledger.preflight(ask, c).ok);
    --c.machine.job_object.v;
    const auto short_job = ledger.preflight(ask, c);
    CHECK(!short_job.ok);
    CHECK_EQ(short_job.code, std::string("job-object"));
    ++c.machine.job_object.v;
    --c.cards[0].vram_free.v;
    const auto short_card = ledger.preflight(ask, c);
    CHECK(!short_card.ok);
    CHECK_EQ(short_card.code, std::string("vram"));
    c.cards[0].vram_free = Bytes::known(r.physical_hold);
    CHECK_EQ(ledger.preflight(ask, c).code, std::string("vram"));   // backing alone is insufficient
}

TEST(fake_spans_job_and_card_limits_bind_independently) {
    FakeSpans f;
    check_span_limits(f, 22 * kMiB, 12 * kMiB + 515, 34 * kMiB);
}

TEST(fake_spans_ordinary_job_and_card_limits) {
    FakeSpans f;
    f.layout.path = spans::Path::Ordinary;
    f.layout.granule = 0;
    ++f.layout.kv_reserve;
    check_span_limits(f, 24 * kMiB, 18 * kMiB + 516, 0, brt::PoolBacking::HipMalloc);
}

TEST(fake_spans_mixed_job_and_card_limits) {
    FakeSpans f;
    f.layout.path = spans::Path::Either;
    f.layout.granule = 8 * kMiB;
    const spans::Extra extras[] = {{spans::Origin::Dispatch, 2 * kMiB + 1},
                                   {spans::Origin::Native, 2 * kMiB + 1}};
    f.layout.extras = extras;
    // 8 + 16 + 8 + 2 + 4 MiB, then 8 for dispatch and 4 for direct native.
    check_span_limits(f, 50 * kMiB, 22 * kMiB + 517, 72 * kMiB);
}

TEST(fake_spans_tier_job_and_card_limits) {
    FakeSpans f;
    f.add_tier();
    check_span_limits(f, 32 * kMiB, 16 * kMiB + 520, 46 * kMiB);
    f.layout.path = spans::Path::Ordinary;
    f.layout.granule = 0;
    check_span_limits(f, 32 * kMiB, 22 * kMiB + 520, 0);
}

// Cold container walk in producer order. Only offsets and byte counts, no model data.
namespace scratch = brt::card_loader;
struct ColdWalk {
    struct Weight {
        std::int64_t stored_bytes;
        int n_sel = 1;
        bool identity = false, widen = false, narrow = false, pad_cols = false;
    };
    struct Program { std::vector<Weight> weights{{0}}; } prog;
    struct Run {
        int stage;
        std::uint8_t* dst;
        std::int64_t wb, span, sp;
        std::int64_t foff = 0, ny = 1;
        int rank = 0, dev = 0;
    };
    struct Stage {
        Program* prog;
        std::size_t wi;
        std::uint8_t* dst;
        bool dev;
        std::int64_t in_bytes, remaining;
        int device = 3;
        std::int64_t plane_off[2]{};
        bool fill = false, clip = false, in = false, own = false, reserved = false, direct_issued = false;
        std::int64_t direct_lo = -1, direct_hi = -1;
        std::vector<Run> gather{};
    };

    scratch::ColdPath path{1, 1, 3, 2, 16 * kGiB, 4096, true, true};
    std::uint8_t token{};
    std::vector<Run> runs;
    std::vector<Stage> stages;
    void add(std::int64_t bytes, std::int64_t stored, bool dev, bool split = false) {
        const int i = (int)stages.size();
        stages.push_back({&prog, prog.weights.size(), &token, dev, (bytes + 63) / 64 * 64, bytes});
        prog.weights.push_back({stored});
        if (split) runs.push_back({i, nullptr, 1, 1, 1});
        const auto tail = bytes - (split ? 1 : 0);
        runs.push_back({i, reinterpret_cast<std::uint8_t*>(std::intptr_t(split)), tail, tail, tail, 1});
    }
    auto plan() const { return scratch::cold_plan(path, runs, stages); }
};

TEST(fake_loader_scratch_empty_and_unstaged_keep_nonworker_costs) {
    ColdWalk f;
    auto p = f.plan();
    REQUIRE(p && p->required());
    CHECK(p->limits == scratch::Scratch{});
    CHECK_EQ(p->required()->new_pageable, 4 * kGiB + 4096);
    CHECK_EQ(p->required()->new_pins(), 0);
    f.runs.push_back({-1, &f.token, 1, 1, 1, 0, 1, 0, 1});
    p = f.plan();
    REQUIRE(p && p->required());
    CHECK_EQ(p->required()->new_pageable, 4 * kGiB + 4096 + 6 * kMiB);
    CHECK_EQ(p->required()->new_pins(), 8 * (64 * kMiB + 8192));
    CHECK(p->limits == scratch::Scratch{});
    f.add(1, 100, false);
    p = f.plan();
    REQUIRE(p);
    CHECK_EQ(p->limits.spill, 4096);
    CHECK_EQ(p->limits.output, 0);
    CHECK_EQ(p->required()->ring_bytes, 0);
}

TEST(fake_loader_scratch_all_spills_and_independent_worker_maxima) {
    ColdWalk f;
    f.add(1, 700 * kMiB + 1, true);
    f.add(4097, 1, true, true);
    f.add(2 * kMiB + 1, 4097, true, true);
    f.add(4 * kMiB, kGiB, false, true);
    f.add(4 * kMiB + 1, kGiB, false, true);  // too large to gather
    const auto p = f.plan();
    REQUIRE(p && p->required());
    CHECK_EQ(p->limits.spill, 10 * kMiB + 5 * 4096);
    CHECK_EQ(p->limits.output, 700 * kMiB + 3 * 4096);
    CHECK_EQ(p->limits.gather, 6 * kMiB + 4096);
    CHECK_EQ(p->tracking, 4096);
    CHECK_EQ(p->required()->new_pageable, 4 * kGiB + 722 * kMiB + 11 * 4096);
    CHECK_EQ(p->required()->new_pins(), kGiB + 8 * (64 * kMiB + 8192));
    f.path.workers = 3;
    const auto more = f.plan();
    REQUIRE(more);
    CHECK(*more != *p);
    CHECK_EQ(more->limits.gather, p->limits.gather + 8192);
    CHECK_EQ(more->limits.output, p->limits.output + 4096);
}

TEST(fake_loader_scratch_plane_padding_gaps_and_duplicate_runs) {
    ColdWalk f;
    f.add(4096, 1, false);
    f.prog.weights[1].n_sel = 2;
    auto& s = f.stages[0];
    s.plane_off[1] = 4096;
    s.in_bytes = 4160;
    auto& q = f.runs[0];
    q.wb = q.sp = q.span = 4095;
    f.runs.push_back({0, reinterpret_cast<std::uint8_t*>(4096), 1, 1, 1});
    const auto p = f.plan();
    REQUIRE(p);
    CHECK_EQ(p->limits.spill, 8192);
    CHECK_EQ(p->limits.gather, 0);
    s.plane_off[1] = 4095;
    CHECK(!f.plan());
    s.plane_off[1] = 4096;
    f.runs.back().dst = nullptr;
    CHECK(!f.plan());
    f.runs.pop_back();
    CHECK(!f.plan());
}

TEST(fake_loader_scratch_refuses_unproved_paths_and_mixed_modes) {
    ColdWalk f;
    f.add(64, 64, true);
    REQUIRE(f.plan());
    const auto valid = f.path;
    for (int workers : {-1, 0, 1, 17}) {
        f.path.workers = workers;
        CHECK(!f.plan());
    }
    f.path = valid;
    f.path.checked_ranges = false;
    CHECK(!f.plan());
    f.path = valid;
    f.path.cold_main_only = false;
    CHECK(!f.plan());
    f.path = valid;
    f.path.tp = 2;
    CHECK(!f.plan());
    f.path = valid;
    for (auto other : std::vector<std::int64_t>{-1, 0, 1, kMax - 4095}) {
        f.path.other = other;
        CHECK(!f.plan());
    }
    f.path = valid;
    f.add(64, 64, false);
    auto& s = f.stages.back();
    for (auto* flag : {&s.fill, &s.clip, &s.own, &s.reserved, &s.direct_issued}) {
        *flag = true;
        CHECK(!f.plan());
        *flag = false;
    }
    s.device = 1;
    CHECK(!f.plan());
    s.device = 3;
    s.prog = nullptr;
    CHECK(!f.plan());
    s.prog = &f.prog;
    auto& q = f.runs.back();
    q.dev = 1;
    CHECK(!f.plan());
    q.dev = 0;
    q.ny = 2;
    CHECK(!f.plan());
    q.ny = 1;
    q.foff = f.path.file_bytes - q.span + 1;
    CHECK(!f.plan());
    q.foff--;
    REQUIRE(f.plan());
}

TEST(fake_loader_scratch_zero_alignment_and_sum_overflow) {
    ColdWalk f;
    f.add(1, 1, true);
    for (auto n : std::vector<std::int64_t>{0, -1, kMax}) {
        f.stages[0].in_bytes = n;
        CHECK(!f.plan());
        f.stages[0].in_bytes = 64;
        f.prog.weights[1].stored_bytes = n;
        CHECK(!f.plan());
    }
    f.prog.weights[1].stored_bytes = kMax / 2;
    f.add(1, kMax / 2, true);
    CHECK(!f.plan());
    f.prog.weights[1].stored_bytes = 1;
    f.prog.weights[2].stored_bytes = 1;
    f.path.file_bytes = kMax;
    CHECK(!f.plan());
    f.path.file_bytes = kGiB;
    f.runs[0].wb = f.runs[0].span = f.runs[0].sp = kMax;
    CHECK(!f.plan());
}

// A fake owns one token. Observe both callbacks from inside the allocator,
// while the debit must still be visible. No payload is allocated or touched.
struct ScratchStore {
    scratch::Budget& budget;
    scratch::Scratch before{}, freeing{};
    std::uint8_t token{};
    std::size_t bytes = 0;
    int takes = 0, frees = 0;
    bool available = true;
    scratch::Storage port() {
        return {this, [](void* ctx, std::size_t n) noexcept -> void* {
                    auto& f = *static_cast<ScratchStore*>(ctx);
                    ++f.takes;
                    f.before = f.budget.live();
                    f.bytes = n;
                    return f.available ? &f.token : nullptr;
                },
                [](void* ctx, void*) noexcept {
                    auto& f = *static_cast<ScratchStore*>(ctx);
                    ++f.frees;
                    f.freeing = f.budget.live();
                }};
    }
};

TEST(fake_loader_scratch_overlap_refuses_before_allocation_and_holds_through_free) {
    using scratch::Kind;
    scratch::Budget budget({8192, 4096, 4096});
    ScratchStore a{budget}, b{budget}, c{budget}, d{budget}, denied{budget};
    scratch::Buffer first, second, extra;
    REQUIRE(first.get(budget, Kind::Spill, 1, a.port()));
    REQUIRE(second.get(budget, Kind::Spill, 4096, b.port()));
    CHECK_EQ(b.before.spill, 8192);
    CHECK(!extra.get(budget, Kind::Spill, 1, denied.port()));
    CHECK_EQ(denied.takes, 0);
    {
        scratch::Buffer gather;
        REQUIRE(gather.get(budget, Kind::Gather, 64, c.port()));
        {
            scratch::Buffer output;
            REQUIRE(output.get(budget, Kind::Output, 65, d.port()));
            CHECK_EQ(d.before.spill, 8192);
            CHECK_EQ(d.before.gather, 4096);
            CHECK_EQ(d.before.output, 4096);
            CHECK(!extra.get(budget, Kind::Output, 1, denied.port()));
        }
        CHECK_EQ(d.freeing.output, 4096);
        CHECK_EQ(budget.live().output, 0);
        CHECK_EQ(budget.live().gather, 4096);
    }
    CHECK_EQ(c.freeing.gather, 4096);
    CHECK_EQ(budget.live().spill, 8192);
    first.reset();
    first.reset();
    CHECK_EQ(a.frees, 1);
    CHECK_EQ(a.freeing.spill, 8192);
    CHECK_EQ(budget.live().spill, 4096);
    second.reset();
    CHECK(budget.live() == scratch::Scratch{});
    CHECK_EQ(denied.takes, 0);
}

TEST(fake_loader_scratch_gather_reuse_growth_and_failed_replacement) {
    using scratch::Kind;
    scratch::Budget budget({0, 0, 4 * kMiB}), other({0, 0, 4096});
    ScratchStore f{budget};
    scratch::Buffer retained;
    REQUIRE(retained.get(budget, Kind::Gather, 1, f.port()));
    CHECK(retained.get(budget, Kind::Gather, 4096, f.port()));
    CHECK(!retained.get(other, Kind::Gather, 1, f.port()));
    CHECK(!retained.get(budget, Kind::Spill, 1, f.port()));
    CHECK_EQ(f.takes, 1);
    REQUIRE(retained.get(budget, Kind::Gather, 4097, f.port()));
    CHECK_EQ(f.freeing.gather, 4096);
    CHECK_EQ(f.before.gather, 8192);
    CHECK_EQ(f.bytes, std::size_t(8192));
    f.available = false;
    CHECK(!retained.get(budget, Kind::Gather, 4 * kMiB, f.port()));
    CHECK_EQ(f.before.gather, 4 * kMiB);
    CHECK_EQ(f.freeing.gather, 8192);
    CHECK_EQ(f.frees, 2);
    CHECK(budget.live() == scratch::Scratch{});
    CHECK(!retained.get(budget, Kind::Gather, 4 * kMiB + 1, f.port()));
    CHECK(!retained.get(budget, Kind::Gather, kMax, f.port()));
    CHECK(!retained.get(budget, Kind::Gather, 0, f.port()));
    CHECK_EQ(f.takes, 3);
}

TEST(fake_loader_scratch_partial_spill_survives_other_worker_failure) {
    using scratch::Kind;
    scratch::Budget budget({8192, 4096, 0});
    ScratchStore partial{budget}, refused{budget};
    refused.available = false;
    {
        scratch::Buffer unfinished, worker;
        REQUIRE(unfinished.get(budget, Kind::Spill, 4097, partial.port()));
        CHECK(!worker.get(budget, Kind::Output, 4096, refused.port()));
        CHECK_EQ(refused.before.output, 4096);
        CHECK_EQ(budget.live().output, 0);
        CHECK_EQ(refused.frees, 0);
        CHECK_EQ(budget.live().spill, 8192);
        refused.available = true;
        REQUIRE(worker.get(budget, Kind::Output, 4096, refused.port()));
    }
    CHECK_EQ(partial.freeing.output, 0);
    CHECK_EQ(partial.freeing.spill, 8192);
    CHECK(budget.live() == scratch::Scratch{});
}

// Dedicated worker slots. Synthetic page addresses are identity tokens only.
// Observe debit order inside both callbacks, including partial preparation.
struct SlotProbe {
    using Key = scratch::SlotKey;
    using Backing = scratch::SlotBacking;
    using State = Backing::State;
    enum class Reply { Normal, Absent, Unknown, Short, Misaligned, Overlap, Wrap, Cancel };
    scratch::WorkerSlots* owner = nullptr;
    int backs = 0, frees = 0, special = -1, keep = -1;
    bool matched = true;
    Reply reply = Reply::Normal;
    struct Record {
        Key key{};
        scratch::Scratch before{}, freeing{};
        bool released = false;
    };
    std::array<Record, 2 * scratch::worker_limit> calls{};

    static void* token(int i) { return reinterpret_cast<void*>(std::uintptr_t(i + 1) << 24); }
    Backing back(Key key) {
        const int i = backs++;
        calls[i].key = key;
        calls[i].before = owner->live();
        if (i == special) {
            switch (reply) {
            case Reply::Absent: return {State::Absent};
            case Reply::Unknown: return {};
            case Reply::Short: return {State::Backed, token(i), key.bytes - 4096};
            case Reply::Misaligned:
                return {State::Backed, reinterpret_cast<void*>(std::uintptr_t{4097}), key.bytes};
            case Reply::Overlap: return {State::Backed, token(0), key.bytes};
            case Reply::Wrap: return {State::Backed, reinterpret_cast<void*>(UINTPTR_MAX - 4095), key.bytes};
            case Reply::Cancel: matched &= !owner->close(); break;
            case Reply::Normal: break;
            }
        }
        return {State::Backed, token(i), key.bytes};
    }
    bool release(Key key, void* base) {
        ++frees;
        for (int i = 0; i < backs; ++i) {
            if (base != token(i)) continue;
            auto& r = calls[i];
            matched &= !r.released && r.key == key;
            r.released = true;
            r.freeing = owner->live();
            return i != keep;
        }
        matched = false;
        return false;
    }
    scratch::SlotProvider port() {
        return {this, [](void* ctx, Key key) noexcept { return static_cast<SlotProbe*>(ctx)->back(key); },
                [](void* ctx, Key key, void* base) noexcept {
                    return static_cast<SlotProbe*>(ctx)->release(key, base);
                }};
    }
};

TEST(fake_loader_slots_exact_independent_top_workers) {
    ColdWalk f;
    f.add(4097, 8193, true, true);
    f.add(4096, 1, true);
    f.add(4 * kMiB, 65536, false, true);
    f.add(4 * kMiB + 1, 4097, true, true);
    f.add(8192, 8192, true, true);
    const auto p = f.plan();
    REQUIRE(p);
    CHECK_EQ(p->outputs.bytes[0], 12288);
    CHECK_EQ(p->outputs.bytes[1], 8192);
    CHECK_EQ(p->outputs.bytes[2], 0);
    CHECK_EQ(p->gathers.bytes[0], 4 * kMiB);
    CHECK_EQ(p->gathers.bytes[1], 8192);
    CHECK_EQ(p->gathers.bytes[2], 0);
    f.path.workers = 3;
    const auto wider = f.plan();
    REQUIRE(wider);
    CHECK_EQ(wider->outputs.bytes[2], 8192);
    CHECK_EQ(wider->gathers.bytes[2], 8192);
    SlotProbe probe;
    scratch::WorkerSlots slots(*p, probe.port());
    probe.owner = &slots;
    REQUIRE(slots.prepare(*p));
    CHECK_EQ(probe.backs, 4);
    CHECK_EQ(probe.calls[0].before.output, 12288);
    CHECK_EQ(probe.calls[1].before.output, 20480);
    CHECK_EQ(probe.calls[1].before.gather, 0);
    CHECK_EQ(probe.calls[2].before.gather, 4 * kMiB);
    CHECK_EQ(probe.calls[3].before.gather, p->limits.gather);
    CHECK_EQ(slots.live().output, p->limits.output);
    CHECK_EQ(slots.live().spill, 0);
    REQUIRE(slots.close());
    CHECK_EQ(probe.frees, 4);
    CHECK(probe.matched);
    CHECK_EQ(probe.calls[3].freeing.gather, p->limits.gather);
    CHECK_EQ(probe.calls[1].freeing.output, p->limits.output);
    CHECK_EQ(probe.calls[0].freeing.output, 12288);
    CHECK(slots.live() == scratch::Scratch{});
}

TEST(fake_loader_slots_empty_and_full_worker_limit) {
    ColdWalk f;
    f.path.workers = scratch::worker_limit;
    const auto empty = f.plan();
    REQUIRE(empty);
    SlotProbe probe;
    scratch::WorkerSlots none(*empty, probe.port());
    probe.owner = &none;
    REQUIRE(none.prepare(*empty));
    CHECK(!none.take(scratch::Kind::Output, 1).data());
    CHECK(none.close());
    CHECK_EQ(probe.backs, 0);
    for (int i = 0; i <= scratch::worker_limit; ++i) f.add(64, 1, true, true);
    const auto full = f.plan();
    REQUIRE(full);
    {
        scratch::WorkerSlots slots(*full, probe.port());
        probe.owner = &slots;
        REQUIRE(slots.prepare(*full));
        CHECK_EQ(probe.backs, 2 * scratch::worker_limit);
        CHECK_EQ(slots.live().output, 4096 * scratch::worker_limit);
        CHECK_EQ(slots.live().gather, 4096 * scratch::worker_limit);
        for (int i = 0; i < probe.backs; ++i) {
            CHECK_EQ(probe.calls[i].key.index, i % scratch::worker_limit);
            CHECK(probe.calls[i].key.kind ==
                  (i < scratch::worker_limit ? scratch::Kind::Output : scratch::Kind::Gather));
        }
    }
    CHECK_EQ(probe.frees, 2 * scratch::worker_limit);
    CHECK(probe.matched);
}

TEST(fake_loader_slots_refuse_changed_shape_and_missing_remainder) {
    ColdWalk f;
    f.add(1, 12288, true);
    f.add(1, 4096, true);
    const auto p = f.plan();
    REQUIRE(p);
    f.prog.weights[1].stored_bytes = f.prog.weights[2].stored_bytes = 8192;
    const auto different = f.plan();
    REQUIRE(different && different->limits == p->limits);
    SlotProbe probe;
    scratch::WorkerSlots slots(*p, probe.port());
    probe.owner = &slots;
    CHECK(!slots.prepare(*different));
    CHECK(!slots.prepare(*p));
    auto invalid = *p;
    invalid.path.other = -1;
    scratch::WorkerSlots missing(invalid, probe.port());
    probe.owner = &missing;
    CHECK(!missing.prepare(invalid));
    invalid = *p;
    invalid.outputs.bytes[0] -= 4096;
    CHECK(!invalid.required());
    invalid = *p;
    invalid.outputs.bytes[2] = 4096;
    invalid.limits.output += 4096;
    CHECK(!invalid.required());
    auto port = probe.port();
    port.release = nullptr;
    scratch::WorkerSlots incomplete(*p, port);
    probe.owner = &incomplete;
    CHECK(!incomplete.prepare(*p));
    CHECK_EQ(probe.backs, 0);
}

TEST(fake_loader_slots_no_fragmentation_growth_or_cross_class_credit) {
    using scratch::Kind;
    ColdWalk f;
    f.add(8193, 8193, true, true);
    f.add(2, 1, true, true);
    f.add(2, 1, true, true);
    const auto p = f.plan();
    REQUIRE(p);
    SlotProbe probe;
    scratch::WorkerSlots slots(*p, probe.port());
    probe.owner = &slots;
    REQUIRE(slots.prepare(*p));
    CHECK(!slots.take(Kind::Spill, 1).data());
    CHECK(!slots.take(Kind::Output, 0).data());
    CHECK(!slots.take(Kind::Output, kMax).data());
    CHECK(!slots.take(Kind::Gather, 12289).data());
    for (auto kind : {Kind::Gather, Kind::Output}) {
        auto first = slots.take(kind, 1);
        auto second = slots.take(kind, 1);
        REQUIRE(first.data() && second.data() && first.data() != second.data());
        CHECK(first.data() == SlotProbe::token(kind == Kind::Output ? 1 : 3));
        CHECK(!slots.take(kind, 1).data());
        first.reset();
        // A small job occupies the large slot. The aggregate would fit.
        CHECK(!slots.take(kind, 8193).data());
        second.reset();
        auto full = slots.take(kind, 12288);
        CHECK(full.data() == SlotProbe::token(kind == Kind::Output ? 0 : 2));
    }
    CHECK_EQ(probe.backs, 4);
    CHECK_EQ(probe.frees, 0);
    CHECK(slots.close());
}

TEST(fake_loader_slots_lease_transfer_and_join_before_close) {
    using scratch::Kind;
    ColdWalk f;
    f.add(64, 1, true, true);
    const auto p = f.plan();
    REQUIRE(p);
    SlotProbe probe;
    scratch::WorkerSlots slots(*p, probe.port());
    probe.owner = &slots;
    REQUIRE(slots.prepare(*p));
    auto gather = slots.take(Kind::Gather, 64);
    auto output = slots.take(Kind::Output, 1);
    REQUIRE(gather.data() && output.data());
    auto* saved = gather.data();
    output = std::move(gather);
    CHECK(!gather.data() && output.data() == saved);
    auto again = slots.take(Kind::Output, 4096);
    REQUIRE(again.data());
    bool exclusive = false;
    std::thread worker([&, moved = std::move(output)]() mutable {
        exclusive = moved.data() == saved && !slots.take(Kind::Gather, 1).data() &&
                    !slots.take(Kind::Output, 1).data();
        moved.reset();
    });
    worker.join();
    CHECK(exclusive && !output.data());
    CHECK(!slots.close());
    CHECK(!slots.take(Kind::Gather, 1).data());
    CHECK_EQ(probe.frees, 0);
    again.reset();
    CHECK(slots.close());
    CHECK(slots.close());
    CHECK(!slots.prepare(*p));
    CHECK_EQ(probe.frees, 2);
    CHECK(probe.matched);
}

TEST(fake_loader_slots_partial_prefix_and_cancel_before_publication) {
    ColdWalk f;
    f.add(64, 1, true, true);
    const auto p = f.plan();
    REQUIRE(p);
    for (auto reply : {SlotProbe::Reply::Absent, SlotProbe::Reply::Cancel}) {
        SlotProbe probe;
        probe.special = reply == SlotProbe::Reply::Absent ? 1 : 0;
        probe.reply = reply;
        scratch::WorkerSlots slots(*p, probe.port());
        probe.owner = &slots;
        CHECK(!slots.prepare(*p));
        CHECK_EQ(probe.backs, probe.special + 1);
        CHECK_EQ(probe.frees, 1);
        CHECK(probe.matched && slots.live() == scratch::Scratch{});
        CHECK(!slots.take(scratch::Kind::Output, 1).data());
    }
}

TEST(fake_loader_slots_uncertain_receipt_retains_debit) {
    using Reply = SlotProbe::Reply;
    ColdWalk f;
    f.add(4097, 1, true, true);
    const auto p = f.plan();
    REQUIRE(p);
    for (auto reply : {Reply::Unknown, Reply::Short, Reply::Misaligned, Reply::Overlap, Reply::Wrap}) {
        SlotProbe probe;
        probe.special = 1;
        probe.reply = reply;
        scratch::WorkerSlots slots(*p, probe.port());
        probe.owner = &slots;
        CHECK(!slots.prepare(*p));
        CHECK(!slots.close());
        CHECK_EQ(probe.frees, 1);
        CHECK(probe.matched);
        CHECK_EQ(slots.live().output, 0);
        CHECK_EQ(slots.live().gather, 8192);
    }
}

TEST(fake_loader_slots_failed_release_stays_charged_through_teardown) {
    ColdWalk f;
    f.add(2, 4097, true, true);
    const auto p = f.plan();
    REQUIRE(p);
    SlotProbe probe;
    probe.keep = 0;
    {
        scratch::WorkerSlots slots(*p, probe.port());
        probe.owner = &slots;
        REQUIRE(slots.prepare(*p));
        CHECK(!slots.close());
        CHECK(!slots.close());
        CHECK_EQ(slots.live().output, 8192);
        CHECK_EQ(slots.live().gather, 0);
        CHECK(!slots.take(scratch::Kind::Output, 1).data());
    }
    CHECK_EQ(probe.frees, 2);
    CHECK(probe.matched);
}

// Metadata only. The file interface deliberately has no payload accessor.
using WalkStatus = scratch::WalkStatus;
struct WalkFixture {
    rad::Program prog;
    rad::Plan placement;
    RadFileHeader hdr{};
    RadFileEntry entry{};
    RadFilePlane planes[RAD_ENC_MAX_PLANES]{};
    RadEncoding enc = rad_enc_plain(RAD_BF16);
    scratch::WalkInputs in{3, 2, kMiB, kMiB, true, 4096};
    bool present = true;
    mutable int lookups = 0;
    rad::WeightInfo& weight() { return prog.weights[1]; }
    bool is_open() const { return true; }
    const RadFileHeader& header() const { return hdr; }
    std::int64_t size() const { return 16 * kGiB; }
    const RadFileEntry* find(const std::string& name) const {
        return present && name == "w" ? &entry : nullptr;
    }
    const RadEncoding& encoding(const RadFileEntry&) const { return enc; }
    const RadFilePlane& plane(const RadFileEntry&, int k) const {
        ++lookups;
        return planes[k];
    }
    auto observe() const { return scratch::walk(prog, placement, *this, in); }

    WalkFixture() {
        hdr.file_bytes = size();
        hdr.data_off = RAD_ALIGN_POOL;
        hdr.data_bytes = hdr.file_bytes - hdr.data_off;
        hdr.enc_count = hdr.plane_count = 1;
        entry.rank = 2;
        entry.shape[0] = 3;
        entry.shape[1] = 5;
        entry.n_planes = 1;
        entry.offset = hdr.data_off;
        entry.bytes = 30;
        planes[0] = {entry.offset, entry.bytes};
        prog.ctx.world_size = 1;
        prog.weights.resize(2);
        auto& w = weight();
        w.source = "w";
        w.enc_known = true;
        w.enc = enc;
        w.n_sel = 1;
        w.decl.rank = w.stored_rank = 2;
        w.decl.shape[0] = w.stored_shape[0] = w.sel_rows[0] = 3;
        w.decl.shape[1] = w.stored_shape[1] = w.sel_cols[0] = 5;
        w.decl.dtype = w.stored_dtype = RAD_BF16;
        placement.vram_budget = in.device_capacity;
        placement.weight.resize(2);
        placement.unit_of_weight = {-1, 0};
        placement.weight[1].unit = 0;
        placement.classes.resize(1);
        placement.classes[0].stride = RAD_ALIGN_UNIT;
        placement.classes[0].n_units = 1;
        auto& u = placement.units.emplace_back();
        u.slab_class = 0;
        u.slot_bytes = RAD_ALIGN_UNIT;
        u.weights = {1};
        u.offset = {0};
        store(30);
    }
    void store(std::int64_t n) {
        weight().stored_bytes = placement.weight[1].bytes = placement.units[0].bytes = n;
    }
    void widen() {
        weight().widen = true;
        weight().decl.dtype = weight().stored_dtype = RAD_F32;
        store(60);
    }
    void pin() {
        placement.weight[1].tier = placement.units[0].tier = rad::Tier::HostPinned;
        placement.weight[1].site = placement.units[0].site = rad::Site::DeviceZeroCopy;
    }
};

TEST(fake_loader_walk_direct_and_external_remainder) {
    WalkFixture f;
    auto r = f.observe();
    REQUIRE(r.plan);
    CHECK(r.status == WalkStatus::Ok);
    CHECK_EQ(r.totals.direct, 30);
    CHECK_EQ(r.totals.device_pool, 30);
    CHECK_EQ(r.totals.runs, 1);
    CHECK(r.plan->path.checked_ranges && r.plan->sweep && !r.plan->upload);
    CHECK_EQ(r.plan->required()->new_window_pins, 8 * (64 * kMiB + 8192));
    f.in.other.reset();
    r = f.observe();
    CHECK(!r.plan && r.status == WalkStatus::NeedRemainder);
    CHECK_EQ(r.totals.total, 30);
    for (auto n : {0LL, -1LL, 123LL, 9223372036854771712LL}) {
        f.in.other = n;
        CHECK(!f.observe().plan);
    }
}

TEST(fake_loader_walk_widen_matches_postplacement_and_split_gather) {
    WalkFixture f;
    f.widen();
    auto r = f.observe();
    REQUIRE(r.plan);
    CHECK_EQ(r.totals.staged_dense, 30);
    CHECK_EQ(r.totals.staged_padded, 64);
    CHECK_EQ(r.totals.stored, 60);
    CHECK_EQ(r.totals.stages, 1);
    ColdWalk actual;
    actual.prog.weights.push_back({60, 1, true, true});
    actual.stages.push_back({&actual.prog, 1, &actual.token, true, 64, 30});
    actual.runs.push_back({0, nullptr, 30, 30, 30, std::int64_t(f.entry.offset)});
    CHECK(actual.plan() == r.plan);
    f.weight().row_order = {2, 0, 1};
    r = f.observe();
    REQUIRE(r.plan);
    CHECK_EQ(r.totals.runs, 2);
    CHECK_EQ(r.plan->limits.gather, 4096);
    CHECK_EQ(r.plan->limits.output, 4096);
    f.pin();
    r = f.observe();
    REQUIRE(r.plan);
    CHECK_EQ(r.totals.host_pool, 4096);
    CHECK_EQ(r.plan->limits.output, 0);
    CHECK_EQ(r.plan->limits.spill, 4096);
    CHECK(!r.plan->upload);
    f.weight().row_order = {2, 0, 0};
    CHECK(!f.observe().plan);
    f.weight().row_order = {2, -1, 0};
    CHECK(!f.observe().plan);
}

TEST(fake_loader_walk_narrow_padding_and_direct_lengths) {
    WalkFixture f;
    f.store(29);
    CHECK(!f.observe().plan);
    f.store(30);
    f.enc = f.weight().enc = rad_enc_plain(RAD_F32);
    f.entry.bytes = f.planes[0].bytes = 60;
    f.weight().narrow = true;
    auto r = f.observe();
    REQUIRE(r.plan);
    CHECK_EQ(r.totals.staged_dense, 60);
    f.weight().widen = true;
    CHECK(!f.observe().plan);
    f.weight().widen = false;
    f.store(32);
    CHECK(!f.observe().plan);
    WalkFixture pad;
    pad.weight().pad_cols = true;
    pad.weight().decl.shape[1] = pad.weight().stored_shape[1] = 9;
    pad.store(54);
    r = pad.observe();
    REQUIRE(r.plan);
    CHECK_EQ(r.totals.staged_dense, 30);
    CHECK_EQ(r.totals.stored, 54);
    pad.store(53);
    CHECK(!pad.observe().plan);
}

TEST(fake_loader_walk_selection_precedes_plane_access) {
    WalkFixture f;
    auto& w = f.weight();
    for (int n : {-1, 0, RAD_ENC_MAX_PLANES + 1}) {
        w.n_sel = n;
        CHECK(!f.observe().plan);
    }
    w.n_sel = 1;
    for (int k : {-1, 1, INT32_MAX}) {
        w.sel[0] = k;
        CHECK(!f.observe().plan);
    }
    w.sel[0] = 0;
    f.entry.enc = 1;
    CHECK(!f.observe().plan);
    f.entry.enc = 0;
    f.entry.plane_first = UINT64_MAX;
    CHECK(!f.observe().plan);
    CHECK_EQ(f.lookups, 0);
}

TEST(fake_loader_walk_checked_shapes_bits_and_block_rounding) {
    WalkFixture f;
    f.entry.rank = RAD_MAX_RANK + 1;
    CHECK(!f.observe().plan);
    f.entry.rank = 3;
    f.entry.shape[0] = kMax;
    f.entry.shape[2] = 1;
    CHECK(!f.observe().plan);
    f.entry.rank = 2;
    f.entry.shape[0] = 1;
    f.entry.shape[1] = kMax / 16 + 1;
    CHECK(!f.observe().plan);
    f.entry.shape[1] = 5;
    f.entry.shape[0] = 3;
    f.enc.plane[0].block[1] = kMax;
    f.weight().enc = f.enc;
    CHECK(!f.observe().plan);
    f.enc = f.weight().enc = rad_enc_plain(RAD_BF16);
    f.weight().sel_rows[0] = kMax;
    CHECK(!f.observe().plan);
    f.weight().sel_rows[0] = 3;
    f.weight().stored_shape[0] = kMax;
    CHECK(!f.observe().plan);
    f.weight().stored_shape[0] = 3;
    f.weight().decl.shape[0] = 0;
    CHECK(!f.observe().plan);
}

TEST(fake_loader_walk_aligned_plane_entry_and_file_extents) {
    WalkFixture f;
    f.planes[0].offset = UINT64_MAX - 255;
    CHECK(!f.observe().plan);
    f.planes[0].offset = f.entry.offset + 1;
    ++f.entry.bytes;
    CHECK(!f.observe().plan);
    f.planes[0].offset = f.entry.offset;
    f.planes[0].bytes = 31;
    CHECK(!f.observe().plan);
    f.planes[0].bytes = f.entry.bytes = 30;
    f.planes[0].offset = f.entry.offset = f.hdr.file_bytes;
    CHECK(!f.observe().plan);
    f.planes[0].offset = f.entry.offset = f.hdr.data_off;
    f.hdr.data_bytes = UINT64_MAX;
    CHECK(!f.observe().plan);
}

TEST(fake_loader_walk_unit_slot_and_pool_boundaries) {
    WalkFixture f;
    auto& u = f.placement.units[0];
    u.offset[0] = 1;
    CHECK(!f.observe().plan);
    u.offset[0] = 0;
    f.weight().align = 3;
    CHECK(!f.observe().plan);
    f.weight().align = RAD_ALIGN_UNIT;
    u.movable = true;
    u.slab_slot = f.placement.weight[1].slab_slot = 0;
    auto& sc = f.placement.classes[0];
    sc.movable = true;
    sc.n_slots = 1;
    f.in.device_capacity = f.placement.vram_budget = 8192;
    auto r = f.observe();
    REQUIRE(r.plan);
    CHECK_EQ(r.totals.device_pool, 8192);
    --f.in.device_capacity;
    --f.placement.vram_budget;
    CHECK(!f.observe().plan);
    f.in.device_capacity = f.placement.vram_budget = kMiB;
    u.slab_slot = f.placement.weight[1].slab_slot = 1;
    CHECK(!f.observe().plan);
    u.slab_slot = f.placement.weight[1].slab_slot = 0;
    sc.n_stage = kMax;
    CHECK(!f.observe().plan);
    WalkFixture host;
    host.pin();
    host.in.host_capacity = 4095;
    CHECK(!host.observe().plan);
}

TEST(fake_loader_walk_alias_is_a_checked_slice_once) {
    WalkFixture f;
    f.weight().align = 2;
    auto a = f.weight();
    a.alias_of = 1;
    a.alias_row_off = 1;
    a.alias_byte_off = 10;
    a.stored_bytes = 20;
    a.decl.shape[0] = a.stored_shape[0] = a.sel_rows[0] = 2;
    f.prog.weights.push_back(a);
    f.placement.weight.resize(3);
    f.placement.weight[2].unit = 0;
    f.placement.unit_of_weight.push_back(0);
    const auto r = f.observe();
    REQUIRE(r.plan);
    CHECK_EQ(r.totals.aliases, 1);
    CHECK_EQ(r.totals.total, 30);
    CHECK_EQ(r.totals.stored, 30);
    auto& alias = f.prog.weights[2];
    alias.alias_byte_off = kMax;
    CHECK(!f.observe().plan);
    alias.alias_byte_off = 10;
    alias.alias_row_off = 2;
    CHECK(!f.observe().plan);
    alias.alias_row_off = 1;
    alias.alias_of = 2;
    CHECK(!f.observe().plan);
}

TEST(fake_loader_walk_multiplane_layout_and_per_plane_padding) {
    WalkFixture f;
    auto& w = f.weight();
    f.enc = w.enc = rad_enc_affine(RAD_I8, RAD_F32, 0, 0);
    f.entry.n_planes = 2;
    f.hdr.plane_count = 2;
    f.planes[0].bytes = 15;
    f.planes[1] = {f.entry.offset + RAD_ALIGN_SUB, 4};
    f.entry.bytes = RAD_ALIGN_SUB + 4;
    w.n_sel = 2;
    w.sel[1] = 1;
    w.sel_rows[1] = w.sel_cols[1] = 1;
    w.identity = false;
    w.layout_tag = "walk-fixture";
    w.lay_op = w.lay_band = w.lay_dom = w.lay_operand = 0;
    auto& op = f.prog.ops.emplace_back();
    op.weights = {1};
    rad::KernelRow row;
    RadKernelInfo info{};
    info.relayout = [](const RadParam*, int, int, const RadEncoding*, const int*,
                       const RadTensor*, int, void*, std::int64_t) -> int {
        CHECK(false);  // metadata observation must never invoke the plugin
        return RAD_E_UNSUPPORTED;
    };
    row.info = &info;
    op.bands.emplace_back().dom[0].row = &row;
    const auto r = f.observe();
    REQUIRE(r.plan);
    CHECK_EQ(r.totals.runs, 2);
    CHECK_EQ(r.totals.staged_dense, 19);
    CHECK_EQ(r.totals.staged_padded, 128);
    CHECK_EQ(r.plan->limits.gather, 0);
    w.sel[1] = 0;
    CHECK(!f.observe().plan);
    w.sel[1] = 1;
    w.lay_operand = 1;
    CHECK(!f.observe().plan);
    w.lay_operand = 0;
    w.lay_band = INT32_MAX;
    CHECK(!f.observe().plan);
    w.lay_band = 0;
    f.planes[1].offset = f.planes[0].offset;
    CHECK(!f.observe().plan);
}

TEST(fake_loader_walk_optional_empty_and_unsupported_modes) {
    WalkFixture f;
    f.present = false;
    CHECK(!f.observe().plan);
    f.weight().decl.optional = 1;
    f.weight().enc_known = false;
    auto r = f.observe();
    REQUIRE(r.plan);
    CHECK_EQ(r.totals.absent, 1);
    CHECK(!r.plan->sweep && !r.plan->upload);
    CHECK_EQ(r.plan->required()->new_pageable, 4 * kGiB + 4096);
    f.in.cold_main_only = false;
    CHECK(!f.observe().plan);
    f.in.cold_main_only = true;
    f.prog.ctx.world_size = 2;
    CHECK(!f.observe().plan);
    f.prog.ctx.world_size = 1;
    for (auto tier : {rad::Tier::SSD, rad::Tier::Mapped, rad::Tier::HostPageable}) {
        f.placement.units[0].tier = f.placement.weight[1].tier = tier;
        r = f.observe();
        CHECK(r.status == WalkStatus::Unsupported && !r.plan);
    }
}

TEST(fake_loader_walk_nonleading_selected_plane_and_reshape) {
    WalkFixture f;
    auto& w = f.weight();
    f.enc = w.enc = rad_enc_affine(RAD_I8, RAD_BF16, 1, 2);
    f.entry.n_planes = 2;
    f.hdr.plane_count = 2;
    f.planes[0].bytes = 15;
    f.planes[1] = {f.entry.offset + RAD_ALIGN_SUB, 18};
    f.entry.bytes = RAD_ALIGN_SUB + 18;
    w.sel[0] = 1;
    w.sel_cols[0] = w.decl.shape[1] = w.stored_shape[1] = 3;
    f.store(18);
    const auto r = f.observe();
    REQUIRE(r.plan);
    CHECK_EQ(r.totals.total, 18);
    CHECK_EQ(r.totals.runs, 1);
    WalkFixture reshape;
    reshape.entry.shape[0] = 5;
    reshape.entry.shape[1] = 3;
    CHECK(reshape.observe().plan);
    reshape.entry.shape[0] = 4;
    CHECK(!reshape.observe().plan);
}

TEST(fake_loader_walk_aggregate_overflow_and_bad_rectangle) {
    WalkFixture f;
    f.widen();
    scratch::WalkTotals t;
    scratch::scratch_detail::Charges charges;
    scratch::walk_detail::Plane d{3, 5, 10, 30, RAD_ALIGN_POOL};
    rad::PlaneShare share;
    share.rows = 3;
    share.cols = 5;
    share.row_bytes = 10;
    share.dtype = RAD_BF16;
    share.rects.push_back({0, 3, 0, 10});
    const auto consume = [&] {
        return scratch::walk_detail::consume(f.weight(), &d, &share, true, t, charges);
    };
    t.staged_padded = kMax - 63;
    CHECK(consume() == WalkStatus::Overflow);
    t = {};
    t.total = kMax - 29;
    CHECK(consume() == WalkStatus::Overflow);
    t = {};
    share.rects[0].row0 = 1;
    CHECK(consume() == WalkStatus::Range);
    share.rects[0] = {0, 3, 0, 9};
    CHECK(consume() == WalkStatus::Range);
    share.rects[0] = {0, 2, 0, 10};
    CHECK(consume() == WalkStatus::Range);
}

// A directory with no payload interface. "a" precedes "w" in the tower
// layout even though it follows "w" in the program and in the file.
struct TowerFixture : WalkFixture {
    RadFileEntry second = entry;
    RadFilePlane extra{};
    rad::KernelRow kernel{};

    TowerFixture() {
        in.tower = scratch::TowerProof{RAD_ALIGN_POOL, rad::TablePlacement::Vram, true,
                                       [](const std::string& id) { return id.size() == 16; }};
        weight().decl.group = {-1, -1, 0};
        auto& u = placement.units[0];
        u.access = weight().decl.access = RAD_ACCESS_PER_REQUEST;
        u.tier = placement.weight[1].tier = rad::Tier::Mapped;
        u.site = placement.weight[1].site = rad::Site::DeviceZeroCopy;
        u.slab_class = -1;
        u.slot_bytes = 0;
        placement.classes.clear();
        placement.totals.bytes[int(rad::Tier::Mapped)] = placement.tower_host_bytes = 30;
    }
    void append() {
        hdr.plane_count = 2;
        second.plane_first = 1;
        second.offset += RAD_ALIGN_UNIT;
        extra = {second.offset, 30};
        auto w = weight();
        w.source = "a";
        prog.weights.push_back(w);
        auto u = placement.units.front();
        u.weights = {2};
        placement.units.push_back(u);
        auto pl = placement.weight[1];
        pl.unit = 1;
        placement.weight.push_back(pl);
        placement.unit_of_weight.push_back(1);
        placement.totals.bytes[int(rad::Tier::Mapped)] = placement.tower_host_bytes = 60;
    }
    const RadFileEntry* find(const std::string& name) const {
        return name == "a" ? &second : WalkFixture::find(name);
    }
    const RadFilePlane& plane(const RadFileEntry& e, int k) const {
        return &e == &second ? extra : WalkFixture::plane(e, k);
    }
    auto observe() const { return scratch::walk(prog, placement, *this, in); }
    void refused() const {
        const auto r = observe();
        CHECK(!r.plan && !r.tower && !r.totals.total);
    }
};

TEST(fake_loader_tower_direct_one_owner_outside_pools) {
    TowerFixture f;
    f.in.host_capacity = 0;
    f.in.tower->unheld = [](const std::string& id) { return id == "9f0022326204c78c"; };
    auto r = f.observe();
    REQUIRE(r.status == WalkStatus::Ok && r.plan && r.tower);
    REQUIRE(r.tower->slots.size() == 1);
    CHECK_EQ(r.tower->slots[0].handle, 1u);
    CHECK_EQ(r.tower->stored, 30);
    CHECK_EQ(r.tower->allocation, 30);
    CHECK_EQ(r.tower->pins, RAD_ALIGN_POOL);
    CHECK_EQ(r.totals.host_pool, 0);
    CHECK_EQ(r.totals.device_pool, 0);
    CHECK_EQ(r.totals.direct, 30);
    CHECK_EQ(r.totals.runs, 1);
    CHECK(!r.plan->upload);
    CHECK_EQ(r.plan->required()->new_window_pins, 8 * (64 * kMiB + 8192));
    f.in.other.reset();
    r = f.observe();
    CHECK(r.status == WalkStatus::NeedRemainder && r.tower && !r.plan);
    f.in.other = 4095;
    CHECK(!f.observe().plan);
}

TEST(fake_loader_tower_sorted_group_and_host_stage) {
    TowerFixture f;
    f.append();
    auto& w = f.prog.weights[2];
    w.widen = true;
    w.decl.dtype = w.stored_dtype = RAD_F32;
    w.stored_bytes = f.placement.weight[2].bytes = 60;
    f.placement.totals.bytes[int(rad::Tier::Mapped)] = f.placement.tower_host_bytes = 90;
    // A single unit with tight internal alignment. The allocation instead
    // packs the two sorted descriptions separately at unit alignment.
    f.weight().decl.group = w.decl.group = {7, -1, 0};
    w.align = 2;
    f.placement.units.resize(1);
    auto& u = f.placement.units[0];
    u.layer = 7;
    u.weights = {1, 2};
    u.offset = {0, 30};
    u.bytes = 90;
    f.placement.weight[2].unit = f.placement.unit_of_weight[2] = 0;
    const auto r = f.observe();
    REQUIRE(r.tower && r.plan);
    CHECK(r.tower->id == "51b99d5c334e7d7c");
    REQUIRE(r.tower->slots.size() == 2);
    CHECK_EQ(r.tower->slots[0].handle, 2u);
    CHECK_EQ(r.tower->slots[0].offset, 0);
    CHECK_EQ(r.tower->slots[0].bytes, 60);
    CHECK_EQ(r.tower->slots[1].handle, 1u);
    CHECK_EQ(r.tower->slots[1].offset, RAD_ALIGN_UNIT);
    CHECK_EQ(r.tower->stored, 90);
    CHECK_EQ(r.tower->allocation, RAD_ALIGN_UNIT + 30);
    CHECK_EQ(r.tower->pins, RAD_ALIGN_POOL);
    CHECK_EQ(r.totals.direct, 30);
    CHECK_EQ(r.totals.staged_padded, 64);
    CHECK_EQ(r.totals.stored, 90);
    CHECK_EQ(r.plan->limits.spill, 4096);
    CHECK(!r.plan->upload && !r.plan->limits.output);
    ColdWalk actual;
    actual.runs.push_back({-1, &actual.token, 30, 30, 30, std::int64_t(f.entry.offset)});
    actual.add(30, 60, false);
    actual.runs.back().foff = std::int64_t(f.second.offset);
    CHECK(actual.plan() == r.plan);
    ++u.offset[1];
    f.refused();
}

TEST(fake_loader_tower_pin_boundary_and_wrong_allowance) {
    TowerFixture f;
    auto resize = [&](std::int64_t n) {
        f.entry.shape[0] = f.weight().decl.shape[0] = f.weight().stored_shape[0] = f.weight().sel_rows[0] = 1;
        f.entry.shape[1] = f.weight().decl.shape[1] = f.weight().stored_shape[1] = f.weight().sel_cols[0] = n / 2;
        f.entry.bytes = f.planes[0].bytes = n;
        f.store(n);
        f.placement.totals.bytes[int(rad::Tier::Mapped)] = f.placement.tower_host_bytes = n;
    };
    resize(RAD_ALIGN_POOL);
    REQUIRE(f.observe().plan);
    resize(RAD_ALIGN_POOL + 2);
    f.refused();
    f.in.tower->pins = 2 * RAD_ALIGN_POOL;
    auto r = f.observe();
    REQUIRE(r.plan && r.tower);
    CHECK_EQ(r.tower->allocation, RAD_ALIGN_POOL + 2);
    CHECK_EQ(r.tower->pins, 2 * RAD_ALIGN_POOL);
    for (auto n : {0LL, -1LL, 4194305LL, 6291456LL}) {
        f.in.tower->pins = n;
        f.refused();
    }
}

TEST(fake_loader_tower_exclusion_and_reuse_fail_closed) {
    TowerFixture f;
    f.in.tower->exclusive_fill = false;
    f.refused();
    f.in.tower->exclusive_fill = true;
    f.in.tower->unheld = nullptr;
    f.refused();
    f.in.tower->unheld = [](const std::string&) { return false; };
    f.refused();
    f.in.tower.reset();
    f.refused();
    CHECK_EQ(f.lookups, 1);
}

TEST(fake_loader_tower_placement_is_not_a_tier_label) {
    TowerFixture f;
    auto& u = f.placement.units[0];
    ++f.placement.tower_host_bytes;
    f.refused();
    --f.placement.tower_host_bytes;
    ++f.placement.totals.bytes[int(rad::Tier::Mapped)];
    f.refused();
    --f.placement.totals.bytes[int(rad::Tier::Mapped)];
    u.slab_class = 0;
    f.refused();
    u.slab_class = -1;
    u.movable = true;
    f.refused();
    u.movable = false;
    u.site = f.placement.weight[1].site = rad::Site::Host;
    f.refused();
    u.site = f.placement.weight[1].site = rad::Site::DeviceZeroCopy;
    f.weight().decl.access = RAD_ACCESS_PER_TOKEN;
    f.refused();
    u.access = RAD_ACCESS_PER_TOKEN;
    f.refused();
    u.access = f.weight().decl.access = RAD_ACCESS_PER_REQUEST;
    u.layer = f.weight().decl.group.layer = 2;
    u.expert = f.weight().decl.group.expert = 0;
    f.refused();
}

TEST(fake_loader_tower_reader_and_embedding_exclusions) {
    TowerFixture f;
    auto& op = f.prog.ops.emplace_back();
    op.weights = {1};
    op.op = "encoder";
    f.refused();  // no device band
    op.bands.emplace_back().dom[RAD_DOMAIN_DEVICE].row = &f.kernel;
    REQUIRE(f.observe().plan);
    op.op = "embed_lookup_q";
    f.refused();
    op.op = "embed_lookup";
    f.in.tower->embedding = rad::TablePlacement::Ram;
    f.refused();
    f.in.tower->embedding = rad::TablePlacement::Auto;
    f.refused();
}

TEST(fake_loader_tower_embedding_uses_only_pool_slot) {
    TowerFixture f;
    f.append();
    auto& op = f.prog.ops.emplace_back();
    op.weights = {2};
    op.op = "embed_lookup";
    op.bands.emplace_back().dom[RAD_DOMAIN_DEVICE].row = &f.kernel;
    f.in.tower->embedding = rad::TablePlacement::Ram;
    auto& u = f.placement.units[1];
    u.host_forced = true;
    u.tier = f.placement.weight[2].tier = rad::Tier::HostPinned;
    u.slab_class = 0;
    u.slot_bytes = RAD_ALIGN_UNIT;
    auto& sc = f.placement.classes.emplace_back();
    sc.stride = RAD_ALIGN_UNIT;
    sc.n_units = 1;
    f.placement.embedding_host_bytes = f.in.host_capacity = RAD_ALIGN_UNIT;
    f.placement.totals.bytes[int(rad::Tier::Mapped)] = f.placement.tower_host_bytes = 30;
    f.placement.totals.bytes[int(rad::Tier::HostPinned)] = f.placement.forced_host_used = 30;
    const auto r = f.observe();
    REQUIRE(r.plan && r.tower);
    CHECK_EQ(r.tower->allocation, 30);
    CHECK_EQ(r.totals.host_pool, RAD_ALIGN_UNIT);
    CHECK_EQ(r.totals.direct, 60);
    CHECK_EQ(r.totals.runs, 2);
    u.host_forced = false;
    f.refused();
}

TEST(fake_loader_tower_requires_present_whole_unique_sources) {
    TowerFixture f;
    f.weight().decl.optional = 1;
    f.present = false;
    f.weight().enc_known = false;
    f.refused();
    f.present = f.weight().enc_known = true;
    f.weight().row_order = {2, 0, 1};
    f.refused();
    f.weight().row_order.clear();
    --f.planes[0].bytes;
    f.refused();
    ++f.planes[0].bytes;
    f.append();
    f.prog.weights[2].source = "w";
    f.refused();
    f.prog.weights[2].alias_of = 1;
    f.refused();
}

TEST(fake_loader_tower_store_and_disk_stay_component_only) {
    TowerFixture f;
    f.append();
    auto& u = f.placement.units[1];
    auto& w = f.prog.weights[2];
    auto& pl = f.placement.weight[2];
    u.layer = w.decl.group.layer = 1;
    u.expert = w.decl.group.expert = 0;
    u.access = w.decl.access = RAD_ACCESS_CONDITIONAL;
    u.ram_held = true;
    u.tier = pl.tier = rad::Tier::SSD;
    u.site = pl.site = rad::Site::DeviceStaged;
    f.placement.ram_units = 1;
    f.placement.ram_bytes = RAD_ALIGN_UNIT;
    f.placement.totals.bytes[int(rad::Tier::Mapped)] = f.placement.tower_host_bytes = 30;
    auto r = f.observe();
    REQUIRE(r.status == WalkStatus::TowerOnly && r.tower && !r.plan);
    CHECK_EQ(r.tower->allocation, 30);
    CHECK_EQ(r.totals.total, 0);
    u.layer = w.decl.group.layer = -1;
    u.expert = w.decl.group.expert = -1;
    u.access = w.decl.access = RAD_ACCESS_PER_TOKEN;
    u.ram_held = false;
    u.tier = pl.tier = rad::Tier::Mapped;
    u.site = pl.site = rad::Site::Host;
    f.placement.ram_units = 0;
    f.placement.ram_bytes = 0;
    f.placement.totals.bytes[int(rad::Tier::Mapped)] = 60;
    auto& op = f.prog.ops.emplace_back();
    op.weights = {2};
    op.op = "embed_lookup_q";
    r = f.observe();
    REQUIRE(r.status == WalkStatus::TowerOnly && r.tower && !r.plan);
    CHECK_EQ(r.tower->stored, 30);
    --f.planes[0].bytes;
    f.refused();
}

TEST(fake_loader_tower_checked_alignment_and_aggregate_overflow) {
    TowerFixture f;
    namespace detail = scratch::walk_detail;
    scratch::TowerGeometry g{};
    std::vector<detail::TowerPart> parts{{"a", kMax - 4095, 1}, {"b", 1, 2}};
    CHECK(detail::pack_tower(parts, *f.in.tower, kMax - 4094, g) == WalkStatus::Overflow);
    g = {};
    parts = {{"a", kMax - 4096, 1}};
    CHECK(detail::pack_tower(parts, *f.in.tower, kMax - 4096, g) == WalkStatus::Overflow);
    g = {};
    parts = {{"a", kMax - 4096, 1}, {"b", 4097, 2}};
    CHECK(detail::pack_tower(parts, *f.in.tower, kMax, g) == WalkStatus::Overflow);
}

// Directory and final placement only. No model data or destination pointers.
struct StoreFixture : TowerFixture {
    RadFileEntry third = entry;
    RadFilePlane last{}, scale{};
    RadEncoding expert = enc;
    RadKernelInfo info{};
    StoreFixture() {
        append();
        auto& p = placement;
        auto& u = p.units[1];
        auto& w = prog.weights[2];
        u.layer = w.decl.group.layer = 1;
        u.expert = w.decl.group.expert = 0;
        u.access = w.decl.access = RAD_ACCESS_CONDITIONAL;
        u.ram_held = true;
        u.tier = p.weight[2].tier = rad::Tier::SSD;
        u.site = p.weight[2].site = rad::Site::DeviceStaged;
        u.slab_class = 0;
        p.classes.emplace_back().n_units = 1;
        p.totals.bytes[int(rad::Tier::Mapped)] = p.tower_host_bytes = 30;
        p.totals.bytes[int(rad::Tier::SSD)] = 30;
        p.strategy = rad::Strategy::ExpertTiered;
        p.ram_units = 1;
        p.ram_budget = 64 * kMiB;
        p.file_windows = 128 * kMiB;
        in.store = scratch::StoreProof{p.ram_budget, 64 * kMiB, 2, false};
        p.vram_budget = in.device_capacity = 128 * kMiB;
        in.host_capacity = 320 * kMiB;
        pack(4096);
    }
    void pack(std::int64_t stride) {
        auto& p = placement;
        p.ram_bytes = p.file_layer_max = p.units[1].slot_bytes = p.classes[0].stride = stride;
        p.file_stage_vram = 2 * stride + 4096;
        p.file_stage_reserve = 136 * kMiB + 4 * stride;
        p.host_budget = in.host_capacity - p.file_stage_reserve;
    }
    void sibling(bool grouped) {
        auto& p = placement;
        auto w = weight();  // plain even when the first member is relaid
        w.decl.group = prog.weights[2].decl.group;
        w.decl.access = RAD_ACCESS_CONDITIONAL;
        w.source = "b";
        w.align = 64;
        third.offset += 80 * kMiB;
        last = {third.offset, 30};
        third.plane_first = hdr.plane_count++;
        auto pl = p.weight[2];
        if (grouped) {
            auto& u = p.units[1];
            u.weights.push_back(3);
            u.offset.push_back(64);
            u.bytes = 94;
        } else {
            auto u = p.units[1];
            u.weights = {3};
            u.expert = w.decl.group.expert = 1;
            p.units.push_back(u);
            pl.unit = 2;
            ++p.classes[0].n_units;
            p.ram_units = 2;
            p.ram_bytes = p.file_layer_max = 8192;
            p.file_stage_vram = 20480;
        }
        prog.weights.push_back(w);
        p.weight.push_back(pl);
        p.unit_of_weight.push_back(pl.unit);
        p.totals.bytes[int(rad::Tier::SSD)] += 30;
    }
    void relay() {
        auto& w = prog.weights[2];
        expert = w.enc = rad_enc_affine(RAD_I8, RAD_F32, 0, 0);
        second.enc = 1;
        hdr.enc_count = 2;
        ++hdr.plane_count;
        second.n_planes = 2;
        extra.bytes = 15;
        scale = {second.offset + RAD_ALIGN_UNIT, 4};
        second.bytes = RAD_ALIGN_UNIT + 4;
        w.n_sel = 2;
        w.sel[1] = 1;
        w.sel_rows[1] = w.sel_cols[1] = 1;
        w.identity = false;
        w.layout_tag = "store-fixture";
        w.lay_op = w.lay_band = w.lay_dom = w.lay_operand = 0;
        auto& op = prog.ops.emplace_back();
        op.weights = {2};
        info.relayout = [](const RadParam*, int, int, const RadEncoding*, const int*,
                           const RadTensor*, int, void*, std::int64_t) -> int {
            CHECK(false);
            return RAD_E_UNSUPPORTED;
        };
        kernel.info = &info;
        op.bands.emplace_back().dom[RAD_DOMAIN_DEVICE].row = &kernel;
        placement.units[1].file_relaid = true;
        placement.relaid_units = 1;
        placement.relay_input_max = 19;
    }
    const RadFileEntry* find(const std::string& name) const {
        return name == "b" ? &third : TowerFixture::find(name);
    }
    const RadEncoding& encoding(const RadFileEntry& e) const {
        return &e == &second ? expert : enc;
    }
    const RadFilePlane& plane(const RadFileEntry& e, int k) const {
        if (&e == &third) return last;
        if (&e == &second && k == 1) return scale;
        return TowerFixture::plane(e, k);
    }
    std::int64_t size() const { return std::int64_t(hdr.file_bytes); }
    auto observe() const { return scratch::walk(prog, placement, *this, in); }
    void rejected() const {
        const auto r = observe();
        CHECK(!r.store && !r.tower && !r.plan && !r.totals.runs && !r.totals.total);
    }
};

TEST(fake_loader_store_single_owner_and_no_sweep) {
    StoreFixture f;
    auto r = f.observe();
    REQUIRE(r.status == WalkStatus::StoreOnly && r.store && r.tower && !r.plan);
    REQUIRE(r.store->reads.size() == 1 && r.store->units.size() == 1);
    CHECK_EQ(r.tower->pins, 2 * kMiB);
    CHECK_EQ(r.store->payload, 30);
    CHECK_EQ(r.store->allocation, 4096);
    CHECK_EQ(r.store->budget, 64 * kMiB);
    CHECK_EQ(r.store->relay_allowance, 64 * kMiB);
    CHECK_EQ(r.store->relay_fill_bound, 4096);
    CHECK_EQ(r.store->tail_bounce, 0);
    CHECK_EQ(r.store->host_pool, 136 * kMiB + 16384);
    CHECK_EQ(r.store->device_pool, 12288);
    CHECK_EQ(r.store->reads[0].first, 2 * kMiB + 4096);
    CHECK(!r.store->reads[0].relaid && !r.totals.stages && !r.totals.runs);
    f.in.other.reset();
    r = f.observe();
    CHECK(r.status == WalkStatus::StoreOnly && r.store && !r.plan);
    f.in.tower->exclusive_fill = false;
    f.rejected();
    f.in.tower->exclusive_fill = true;
    f.in.tower->unheld = [](const std::string&) { return false; };
    f.rejected();
}

TEST(fake_loader_store_internal_gap_mixed_relayout) {
    StoreFixture f;
    f.relay();
    f.sibling(true);
    f.placement.relay_input_max = 30;  // larger direct sibling
    const auto r = f.observe();
    REQUIRE(r.store && !r.plan && r.store->reads.size() == 2);
    const auto& reads = r.store->reads;
    CHECK_EQ(r.store->stored, 60);
    CHECK_EQ(r.store->payload, 94);
    CHECK_EQ(r.store->allocation, 4096);
    CHECK(reads[0].relaid && !reads[1].relaid);
    CHECK_EQ(reads[0].dense, 19);
    CHECK_EQ(reads[0].span, 4100);
    CHECK_EQ(reads[0].aligned, 8192);
    CHECK_EQ(reads[1].offset, 64);
    CHECK_EQ(reads[1].capacity, 4032);
    CHECK_EQ(r.store->relay_fill_bound, 12288);
    f.placement.relay_input_max = 19;
    f.rejected();
    f.placement.relay_input_max = 30;
    f.placement.units[1].offset[1] = 29;
    f.rejected();
}

TEST(fake_loader_store_plan_order_and_layer_max) {
    StoreFixture f;
    f.sibling(false);
    f.placement.units[2].profile_share = 1;
    auto r = f.observe();
    REQUIRE(r.store && r.store->units.size() == 2 && r.store->reads.size() == 2);
    CHECK_EQ(r.store->units[0].index, 1);
    CHECK_EQ(r.store->units[1].offset, 4096);
    CHECK_EQ(r.store->reads[1].handle, 3u);
    CHECK_EQ(r.store->reads[1].offset, 4096);
    CHECK_EQ(r.store->allocation, 8192);
    CHECK_EQ(r.store->buffers, 20480);
    f.placement.units[2].layer = f.prog.weights[3].decl.group.layer = 2;
    f.rejected();
    f.placement.file_layer_max = 4096;
    f.placement.file_stage_vram = 12288;
    r = f.observe();
    REQUIRE(r.store);
    CHECK_EQ(r.store->layer_max, 4096);
    CHECK_EQ(r.store->allocation, 8192);
    f.placement.units[2].expert = f.prog.weights[3].decl.group.expert = 0;
    f.placement.units[2].layer = f.prog.weights[3].decl.group.layer = 1;
    f.rejected();
}

TEST(fake_loader_store_reservation_and_actual_carves) {
    StoreFixture f;
    auto& p = f.placement;
    f.in.tower.reset();
    auto& u = p.units[0];
    u.layer = f.weight().decl.group.layer = 0;
    u.access = f.weight().decl.access = RAD_ACCESS_PER_TOKEN;
    u.tier = p.weight[1].tier = rad::Tier::VRAM;
    u.site = p.weight[1].site = rad::Site::Device;
    u.slab_class = 1;
    f.store(5000);
    f.entry.shape[0] = f.weight().decl.shape[0] = f.weight().stored_shape[0] = f.weight().sel_rows[0] = 500;
    f.entry.bytes = f.planes[0].bytes = 5000;
    f.second.offset += RAD_ALIGN_UNIT;
    f.extra.offset = f.second.offset;
    auto& sc = p.classes.emplace_back();
    sc.n_units = 1;
    sc.stride = u.slot_bytes = 8192;
    p.totals.bytes[int(rad::Tier::Mapped)] = p.tower_host_bytes = 0;
    p.totals.bytes[int(rad::Tier::VRAM)] = 5000;
    p.file_stage_reserve += 16384;
    p.host_budget -= 16384;
    p.vram_budget = f.in.device_capacity = 20480;
    auto r = f.observe();
    REQUIRE(r.status == WalkStatus::StoreOnly && r.store && !r.tower && !r.plan);
    CHECK_EQ(r.store->reserved, 136 * kMiB + 32768);
    CHECK_EQ(r.store->host_pool, 136 * kMiB + 16384);
    CHECK_EQ(r.store->device_pool, 20480);  // 5000 rounded up before buffers
    --p.vram_budget;
    --f.in.device_capacity;
    f.rejected();
    ++p.vram_budget;
    ++f.in.device_capacity;
    p.dynamic = false;
    f.in.store->static_prefill = true;
    f.rejected();
    f.pack(4096);
    r = f.observe();
    REQUIRE(r.store);
    CHECK_EQ(r.store->reserved, r.store->host_pool);
}

TEST(fake_loader_store_counts_budgets_and_pool_limits) {
    StoreFixture f;
    auto& p = f.placement;
    for (auto* field : {&p.ram_units, &p.ram_bytes, &p.ram_budget, &p.file_layer_max,
                        &p.file_stage_vram, &p.file_windows, &p.file_stage_reserve,
                        &p.host_budget, &p.relaid_units, &p.relay_input_max,
                        &p.totals.bytes[int(rad::Tier::SSD)], &f.in.store->relay_allowance}) {
        ++*field;
        f.rejected();
        --*field;
    }
    f.in.host_capacity = p.file_stage_reserve;
    p.host_budget = 0;
    f.rejected();
    ++f.in.host_capacity;
    ++p.host_budget;
    REQUIRE(f.observe().store);
    f.in.store->threads = 9;
    f.rejected();
    f.in.store->threads = 2;
    p.classes[0].n_stage = 1;
    f.rejected();  // routed units have layer buffers, no exact-prefetch slab ring
    p.classes[0].n_stage = 0;
    p.classes[0].stride = kMax;
    f.rejected();
}

TEST(fake_loader_store_no_drive_or_unreadable_unit) {
    StoreFixture f;
    auto& p = f.placement;
    auto& u = p.units[1];
    u.file_direct = false;
    f.rejected();
    u.file_direct = true;
    u.file_relaid = true;
    f.rejected();
    u.file_relaid = false;
    u.movable = true;
    f.rejected();
    u.movable = false;
    u.slab_slot = p.weight[2].slab_slot = 0;
    f.rejected();
    u.slab_slot = p.weight[2].slab_slot = -1;
    u.ram_held = false;
    f.rejected();
    p.disk_units = 1;
    p.disk_bytes = 4096;
    p.ram_units = p.ram_bytes = 0;
    f.rejected();
}

TEST(fake_loader_store_whole_present_source_and_hook) {
    StoreFixture f;
    auto& w = f.prog.weights[2];
    w.decl.optional = 1;
    w.source = "absent";
    auto r = f.observe();
    CHECK(r.status == WalkStatus::Missing && r.weight == 2 && !r.store && !r.plan);
    w.source = "a";
    w.row_order = {0, 2, 1};
    f.rejected();
    w.row_order.clear();
    w.alias_of = 1;
    f.rejected();
    w.alias_of = 0;
    f.relay();
    REQUIRE(f.observe().store);
    --f.scale.bytes;
    f.rejected();
    ++f.scale.bytes;
    f.placement.units[1].file_relaid = false;
    f.rejected();
    f.placement.units[1].file_relaid = true;
    f.info.relayout = nullptr;
    f.rejected();
}

TEST(fake_loader_store_span_gap_and_selected_start_skew) {
    StoreFixture f;
    f.relay();
    f.scale.offset = f.second.offset + 32 * kMiB;
    f.second.bytes = 32 * kMiB + 4;
    f.rejected();  // only 19 dense bytes, over a window apart

    StoreFixture d;
    auto& w = d.prog.weights[2];
    d.expert = w.enc = rad_enc_affine(RAD_I8, RAD_BF16, 1, 1);
    d.hdr.enc_count = 2;
    d.second.enc = 1;
    ++d.hdr.plane_count;
    d.second.n_planes = 2;
    w.sel[0] = 1;
    d.second.shape[0] = w.stored_shape[0] = w.decl.shape[0] = w.sel_rows[0] = 1;
    d.second.shape[1] = w.stored_shape[1] = w.decl.shape[1] = w.sel_cols[0] = 16 * kMiB;
    d.extra.bytes = 16 * kMiB;
    d.scale = {d.second.offset + 16 * kMiB, 32 * kMiB};
    d.second.bytes = 48 * kMiB;
    w.stored_bytes = d.placement.units[1].bytes = d.placement.weight[2].bytes = 32 * kMiB;
    d.placement.totals.bytes[int(rad::Tier::SSD)] = 32 * kMiB;
    d.pack(32 * kMiB);
    const auto r = d.observe();
    REQUIRE(r.store && r.store->reads.size() == 1);
    CHECK_EQ(r.store->reads[0].first, std::int64_t(d.scale.offset));
    CHECK_EQ(r.store->relay_max, 32 * kMiB);
    d.scale.offset += RAD_ALIGN_SUB;
    d.second.bytes += RAD_ALIGN_SUB;
    d.rejected();  // still exactly one window before outward rounding
}

TEST(fake_loader_store_tail_bounce_is_separate) {
    StoreFixture f;
    f.hdr.file_bytes = f.second.offset + f.second.bytes;
    f.hdr.data_bytes = f.hdr.file_bytes - f.hdr.data_off;
    const auto r = f.observe();
    REQUIRE(r.store && !r.plan);
    CHECK_EQ(r.store->tail_bounce, kMiB);
    CHECK_EQ(r.store->relay_fill_bound, 4096);
    CHECK_EQ(r.store->allocation, 4096);
    --f.hdr.file_bytes;
    --f.hdr.data_bytes;
    f.rejected();
}

TEST(fake_loader_store_disk_ngram_never_completes) {
    StoreFixture f;
    auto& p = f.placement;
    auto u = p.units[0];
    auto w = f.weight();
    auto pl = p.weight[1];
    u.weights = {3};
    u.access = w.decl.access = RAD_ACCESS_PER_TOKEN;
    u.site = pl.site = rad::Site::Host;
    pl.unit = 2;
    w.source = "unproved-disk-table";
    p.units.push_back(u);
    p.weight.push_back(pl);
    p.unit_of_weight.push_back(2);
    f.prog.weights.push_back(w);
    p.totals.bytes[int(rad::Tier::Mapped)] += 30;
    auto& op = f.prog.ops.emplace_back();
    op.weights = {3};
    op.op = "embed_lookup_q";
    auto r = f.observe();
    REQUIRE(r.status == WalkStatus::StoreOnly && r.tower && r.store && !r.plan);
    CHECK_EQ(r.store->reads.size(), std::size_t(1));
    CHECK_EQ(r.tower->stored, 30);
    CHECK(!r.totals.total);
    f.in.store.reset();
    r = f.observe();
    CHECK(r.status == WalkStatus::TowerOnly && r.tower && !r.store && !r.plan);
    WalkFixture resident;
    auto& lookup = resident.prog.ops.emplace_back();
    lookup.weights = {1};
    lookup.op = "embed_lookup_planes";
    CHECK(!resident.observe().plan);
}

TEST(fake_loader_store_dynamic_spare_after_file_carves) {
    StoreFixture f;
    auto& p = f.placement;
    // One pooled and one movable resident in the same class as the store.
    for (int i = 1; i <= 2; ++i) {
        auto u = p.units[1];
        auto pl = p.weight[2];
        auto w = f.prog.weights[2];
        u.weights = {rad_weight(i + 2)};
        u.expert = w.decl.group.expert = i;
        u.tier = pl.tier = i == 1 ? rad::Tier::HostPinned : rad::Tier::VRAM;
        u.site = pl.site = i == 1 ? rad::Site::DeviceZeroCopy : rad::Site::Device;
        u.movable = true;
        u.ram_held = false;
        if (i == 2) u.slab_slot = pl.slab_slot = 0;
        pl.unit = i + 1;
        p.units.push_back(u);
        p.unit_of_weight.push_back(pl.unit);
        p.weight.push_back(pl);
        p.totals.bytes[int(u.tier)] = 30;
        f.prog.weights.push_back(w);
    }
    auto& sc = p.classes[0];
    sc.n_units = 3;
    sc.n_slots = sc.n_shadow = 1;
    sc.movable = true;
    p.host_budget = 3 * 4096;
    f.in.host_capacity = p.file_stage_reserve + p.host_budget;
    auto r = f.observe();
    REQUIRE(r.store);
    CHECK_EQ(r.store->host_pool, p.file_stage_reserve + 8192);
    CHECK_EQ(r.store->device_pool, 24576);
    --f.in.host_capacity;
    --p.host_budget;
    r = f.observe();
    REQUIRE(r.store);
    CHECK_EQ(r.store->host_pool, p.file_stage_reserve + 4096);
}

TEST(fake_loader_store_checked_limits_and_ownership) {
    StoreFixture f;
    f.placement.ram_budget = f.in.store->budget = kMax - (kMiB - 1);
    auto r = f.observe();
    CHECK(r.status == WalkStatus::Overflow && !r.store && !r.plan && !r.tower);
    f.placement.ram_budget = f.in.store->budget = kMiB;
    f.in.store->threads = 1;
    f.in.store->relay_allowance = 32 * kMiB;
    f.relay();
    f.sibling(true);
    f.placement.relay_input_max = 30;
    r = f.observe();
    REQUIRE(r.store);
    CHECK_EQ(r.store->relay_fill_bound, 8192);  // retained maximum, one thread
    f.prog.weights[2].stored_bytes = f.placement.weight[2].bytes = kMax;
    f.rejected();
}

// A directory only. The large-table cases change integer extents, never
// the fixture's backing. Start beside a cold tower and a held expert.
struct NgramFixture : StoreFixture {
    RadFileEntry table{};
    RadFilePlane pieces[3]{};
    RadEncoding format{};
    RadKernelInfo host_info{};
    rad::KernelRow host_row{};
    bool found = true;
    std::int64_t extent = StoreFixture::size();

    explicit NgramFixture(bool routed = true) {
        if (!routed) {
            in.store.reset();
            in.tower.reset();
            prog.weights.resize(1);
            placement = rad::Plan{};
            placement.vram_budget = in.device_capacity;
            placement.weight.resize(1);
            placement.unit_of_weight = {-1};
        }
        in.disk = scratch::DiskProof{false, 4, 4 * kGiB};
        host_info.domain = RAD_DOMAIN_HOST;
        host_row.info = &host_info;
        table.rank = 2;
        table.layer = table.expert = -1;
        table.offset = 8 * kMiB;
        table.enc = hdr.enc_count++;
        table.plane_first = hdr.plane_count;
    }
    void declare(const RadEncoding& encoding, std::int64_t rows = 3, std::int64_t cols = 8) {
        format = encoding;
        table.shape[0] = rows;
        table.shape[1] = cols;
        table.n_planes = format.n_planes;
        hdr.plane_count += table.n_planes;
        const bool grouped = format.n_planes > 1 && format.plane[1].block[1] > 0;
        host_info.op = grouped ? "embed_lookup_planes" : "embed_lookup_q";
        auto& op = prog.ops.emplace_back();
        op.op = host_info.op;
        op.base.set_i("n_vocab", rows);
        op.base.set_i("n_embd", cols);
        op.base.set_s("dtype", "bf16");
        if (grouped) op.base.set_i("group", format.plane[1].block[1]);
        op.ranged_key = "M";
        op.range_lo = 1;
        op.range_hi = 16;
        auto& band = op.bands.emplace_back();
        band.hi = op.range_hi;
        auto& host = band.dom[RAD_DOMAIN_HOST];
        host.row = &host_row;
        host.geom = op.base;
        host.geom.set_i("M", band.hi);
        for (int i = 0; i < format.n_planes; ++i) {
            const auto h = rad_weight(prog.weights.size());
            op.weights.push_back(h);
            op.weight_opd.push_back(i + 1);
            auto& w = prog.weights.emplace_back();
            w.source = "lookup";
            w.enc = format;
            w.enc_known = true;
            w.n_sel = 1;
            w.sel[0] = i;
            const auto& plane = format.plane[i];
            rad_enc_plane_dims(&plane, rows, cols, &w.sel_rows[0], &w.sel_cols[0]);
            const bool scalar = i == 1 && !plane.block[0];
            w.decl.group = {-1, -1, 0};
            w.decl.access = scalar || i == 2 ? RAD_ACCESS_PER_TOKEN : RAD_ACCESS_VOCAB;
            w.stored_rank = w.decl.rank = scalar ? 1 : 2;
            w.stored_dtype = w.decl.dtype = plane.dtype;
            w.stored_shape[0] = w.decl.shape[0] = w.sel_rows[0];
            if (!scalar) w.stored_shape[1] = w.decl.shape[1] = w.sel_cols[0];
            w.logical_bytes = rad_dtype_bytes(plane.dtype, w.sel_rows[0] * w.sel_cols[0]);
            w.stored_bytes = w.sel_rows[0] * rad_dtype_bytes(plane.dtype, w.sel_cols[0]);
            const auto at = (table.bytes + 255) / 256 * 256;
            pieces[i] = {table.offset + at, std::uint64_t(w.stored_bytes)};
            table.bytes = at + pieces[i].bytes;

            auto& pl = placement.weight.emplace_back();
            pl.unit = int(placement.units.size());
            placement.unit_of_weight.push_back(pl.unit);
            auto& u = placement.units.emplace_back();
            u.site = pl.site = rad::Site::Host;
            u.tier = pl.tier = rad::Tier::Mapped;
            u.access = w.decl.access;
            u.bytes = pl.bytes = w.stored_bytes;
            u.weights = {h};
            u.offset = {0};
            placement.totals.bytes[int(rad::Tier::Mapped)] += u.bytes;
        }
    }
    const RadFileEntry* find(const std::string& name) const {
        if (name == "lookup") return found ? &table : nullptr;
        return StoreFixture::find(name);
    }
    const RadEncoding& encoding(const RadFileEntry& e) const {
        return &e == &table ? format : StoreFixture::encoding(e);
    }
    const RadFilePlane& plane(const RadFileEntry& e, int k) const {
        return &e == &table ? pieces[k] : StoreFixture::plane(e, k);
    }
    std::int64_t size() const { return extent; }
    auto observe() const { return scratch::walk(prog, placement, *this, in); }
    void refused_disk() const {
        const auto r = observe();
        CHECK(r.ngram_state() == scratch::NgramState::Unsupported);
        CHECK(!r.ngram && !r.store && !r.tower && !r.plan && !r.totals.runs && !r.totals.total);
    }
};

TEST(fake_loader_ngram_absent_requires_no_reader) {
    WalkFixture dense;
    const auto resident = dense.observe();
    CHECK(resident.plan && resident.ngram_state() == scratch::NgramState::Absent);
    NgramFixture f;
    auto r = f.observe();
    CHECK(r.store && r.tower && !r.plan && r.ngram_state() == scratch::NgramState::Absent);
    f.declare(rad_enc_plain(RAD_BF16));
    f.prog.ops[0].weights.clear();
    f.prog.ops[0].weight_opd.clear();
    f.refused_disk();
    f.prog.ops.clear();  // unexplained mapping
    f.refused_disk();
}

TEST(fake_loader_ngram_disk_only_no_sweep_or_scratch_credit) {
    NgramFixture f(false);
    f.declare(rad_enc_plain(RAD_BF16));
    f.in.other.reset();
    auto r = f.observe();
    REQUIRE(r.status == WalkStatus::NgramOnly && r.ngram_state() == scratch::NgramState::Disk);
    CHECK(!r.plan && !r.store && !r.tower && !r.totals.runs && !r.totals.total);
    CHECK_EQ(r.ngram->mapped, 48);
    CHECK_EQ(r.ngram->file_bytes, f.extent);
    CHECK_EQ(r.ngram->warm_buffers, 0);
    CHECK_EQ(r.ngram->warm_threshold, 0);
    CHECK_EQ(r.ngram->context_runs, 4096 * std::int64_t(sizeof(rad::PageRun)));
    f.in.other = 4096;
    r = f.observe();
    REQUIRE(r.ngram && !r.plan);
    f.in.disk.reset();
    f.refused_disk();
}

TEST(fake_loader_ngram_fp8_hint_tower_and_store_once) {
    NgramFixture f;
    f.declare(rad_enc_affine(RAD_F8E4M3, RAD_BF16, 0, 0));
    auto hint = f.prog.ops[0];
    hint.range_hi = hint.bands[0].hi = 2;
    hint.bands[0].dom[RAD_DOMAIN_HOST].geom.set_i("M", 2);
    f.prog.ops.push_back(hint);
    f.in.disk->warm = true;
    const auto r = f.observe();
    REQUIRE(r.status == WalkStatus::StoreOnly && r.store && r.tower && r.ngram && !r.plan);
    CHECK_EQ(r.store->reads.size(), std::size_t(1));
    CHECK_EQ(r.tower->stored, 30);
    CHECK(!r.totals.runs && !r.totals.stored && !r.totals.tracking);
    const auto& g = *r.ngram;
    REQUIRE(g.views.size() == 2 && g.ranges.size() == 2);
    CHECK_EQ(g.views[1].handle, rad_weight(4));
    CHECK_EQ(g.views[1].plane, 1);
    CHECK_EQ(g.views[1].offset, 8 * kMiB + 256);
    CHECK_EQ(g.mapped, 26);
    CHECK_EQ(g.planner_bytes, 8192);
    CHECK_EQ(g.page_cover, 4096);
    CHECK_EQ(g.keep_records, 2 * std::int64_t(sizeof(scratch::NgramGeometry::Range)));
    CHECK_EQ(g.warm_records, 3 * g.keep_records);
    CHECK_EQ(g.warm_buffers, 4096);  // separate ranges join
    CHECK_EQ(g.warm_threshold, 6 * kGiB + 26);
    f.in.store.reset();
    const auto tower = f.observe();
    CHECK(tower.status == WalkStatus::TowerOnly && tower.tower && tower.ngram && !tower.plan);
}

TEST(fake_loader_ngram_grouped_codes_scale_and_codebook) {
    NgramFixture f(false);
    auto enc = rad_enc_affine(RAD_U4, RAD_F16, 1, 4);
    rad_enc_add_table(&enc, "table", RAD_F32, 1, 16);
    f.declare(enc);
    const auto r = f.observe();
    REQUIRE(r.ngram && r.ngram->views.size() == 3 && !r.plan);
    CHECK_EQ(r.ngram->mapped, 12 + 12 + 64);
    CHECK_EQ(r.ngram->page_cover, 4096);
    f.prog.ops[0].base.set_i("group", 2);
    f.prog.ops[0].bands[0].dom[RAD_DOMAIN_HOST].geom.set_i("group", 2);
    f.refused_disk();
}

TEST(fake_loader_ngram_per_row_scale_and_touching_ranges) {
    NgramFixture f(false);
    f.declare(rad_enc_affine(RAD_F8E4M3, RAD_F32, 1, 0), 32, 8);
    f.in.disk->warm = true;
    const auto r = f.observe();
    REQUIRE(r.ngram && r.ngram->ranges.size() == 1);
    CHECK_EQ(r.ngram->ranges[0].second, 384);
    CHECK_EQ(r.ngram->warm_threshold, 6 * kGiB + 384);
    f.prog.weights[2].sel[0] = 0;
    f.refused_disk();
}

TEST(fake_loader_ngram_warm_reader_split_cap_and_tail) {
    NgramFixture f(false);
    f.declare(rad_enc_plain(RAD_BF16), 257 * 1024 + 1, 512);
    f.in.disk = scratch::DiskProof{true, 4, 9 * kGiB};
    auto r = f.observe();
    REQUIRE(r.ngram && !r.plan);
    // 66 MiB spans. The first three cap at 64 MiB, the last
    // requests 59 MiB + 1024 bytes, rounded separately.
    CHECK_EQ(r.ngram->warm_readers, 4);
    CHECK_EQ(r.ngram->warm_buffers, 251 * kMiB + 4096);
    CHECK_EQ(r.ngram->warm_threshold, 9 * kGiB + 257 * kMiB + 1024);
    f.in.disk->hardware_threads = 0;
    r = f.observe();
    REQUIRE(r.ngram);
    CHECK_EQ(r.ngram->warm_readers, 1);
    CHECK_EQ(r.ngram->warm_buffers, 64 * kMiB);
    f.in.disk->hardware_threads = 128;
    r = f.observe();
    REQUIRE(r.ngram);
    CHECK_EQ(r.ngram->warm_readers, 15);
    CHECK_EQ(r.ngram->warm_buffers, 257 * kMiB + 4096);
    f.in.disk->headroom = kMax;
    f.refused_disk();
}

TEST(fake_loader_ngram_file_blob_and_selected_end) {
    NgramFixture f;
    f.declare(rad_enc_affine(RAD_F8E4M3, RAD_BF16, 0, 0));
    f.hdr.file_bytes = f.table.offset + f.table.bytes;
    f.extent = std::int64_t(f.hdr.file_bytes);
    f.hdr.data_bytes = f.hdr.file_bytes - f.hdr.data_off;
    const auto r = f.observe();
    REQUIRE(r.ngram && r.ngram->page_cover == 4096);
    CHECK_EQ(r.ngram->mapping_pages, 8 * kMiB + 4096);
    --f.extent;
    f.refused_disk();
    ++f.extent;
    --f.hdr.data_bytes;
    f.refused_disk();
    ++f.hdr.data_bytes;
    --f.pieces[1].bytes;
    f.refused_disk();
    ++f.pieces[1].bytes;
    f.pieces[1].offset = UINT64_MAX - 255;
    f.refused_disk();
    f.pieces[1].offset = f.table.offset + 256;
    f.table.plane_first = UINT64_MAX;
    f.refused_disk();
}

TEST(fake_loader_ngram_host_bands_and_exclusive_readers) {
    NgramFixture f;
    f.declare(rad_enc_plain(RAD_BF16));
    auto& op = f.prog.ops[0];
    op.bands[0].dom[RAD_DOMAIN_DEVICE].row = &f.kernel;  // dual-site still resolves disk
    REQUIRE(f.observe().ngram);
    op.device_bufs = true;
    f.refused_disk();
    op.device_bufs = false;
    f.host_row.fetches_rows = true;
    f.refused_disk();
    f.host_row.fetches_rows = false;
    auto second = op.bands[0];
    op.bands[0].hi = 8;
    op.bands[0].dom[RAD_DOMAIN_HOST].geom.set_i("M", 8);
    op.bands.push_back(second);
    REQUIRE(f.observe().ngram);
    op.bands[1].dom[RAD_DOMAIN_HOST].row = nullptr;
    f.refused_disk();
    op.bands[1] = second;
    op.bands[1].dom[RAD_DOMAIN_HOST].geom.set_i("n_vocab", 4);
    f.refused_disk();
    op.bands[1] = second;
    auto other = op;
    other.op = "embed_lookup";
    f.prog.ops.push_back(other);
    f.refused_disk();
}

TEST(fake_loader_ngram_missing_optional_and_wrong_operands) {
    NgramFixture f;
    f.declare(rad_enc_affine(RAD_F8E4M3, RAD_BF16, 0, 0));
    f.prog.weights[3].decl.optional = 1;
    f.found = false;
    const auto r = f.observe();
    CHECK(r.status == WalkStatus::Missing && r.weight == 3 && !r.ngram && !r.store && !r.tower);
    f.found = true;
    f.prog.weights[4].source = "a";
    f.refused_disk();
    f.prog.weights[4].source = "lookup";
    auto& op = f.prog.ops[0];
    op.weight_opd[1] = 1;
    f.refused_disk();
    op.weight_opd[1] = 2;
    op.weights[1] = 3;
    f.refused_disk();
    op.weights[1] = 0;
    f.refused_disk();
    op.weights[1] = rad_weight(f.prog.weights.size());
    f.refused_disk();
}

TEST(fake_loader_ngram_identity_whole_unsharded_only) {
    NgramFixture f;
    f.declare(rad_enc_plain(RAD_BF16));
    auto& w = f.prog.weights[3];
    w.decl.shard = RAD_SHARD_ROW;
    f.refused_disk();
    w.decl.shard = RAD_SHARD_NONE;
    w.row_order = {2, 1, 0};
    f.refused_disk();
    w.row_order.clear();
    w.widen = true;
    f.refused_disk();
    w.widen = false;
    w.identity = false;
    f.refused_disk();
    w.identity = true;
    w.sel[0] = RAD_ENC_MAX_PLANES;
    f.refused_disk();
    w.sel[0] = 0;
    w.decl.shape[0] = kMax;
    f.refused_disk();
    w.decl.shape[0] = 3;
    w.file_plane_offset[0] = f.table.offset;
    f.refused_disk();
    w.file_plane_offset[0] = 0;
    w.alias_of = 1;
    f.refused_disk();
}

TEST(fake_loader_ngram_mapped_total_and_placement) {
    NgramFixture f;
    f.declare(rad_enc_plain(RAD_BF16));
    auto& p = f.placement;
    ++p.totals.bytes[int(rad::Tier::Mapped)];
    f.refused_disk();
    --p.totals.bytes[int(rad::Tier::Mapped)];
    p.ngram_copy_card = true;
    f.refused_disk();
    p.ngram_copy_card = false;
    p.ngram_copy_bytes = 48;
    f.refused_disk();
    p.ngram_copy_bytes = 0;
    auto& u = p.units[2];
    u.file_direct = false;
    f.refused_disk();
    u.file_direct = true;
    u.movable = true;
    f.refused_disk();
    u.movable = false;
    u.site = p.weight[3].site = rad::Site::DeviceZeroCopy;
    f.refused_disk();
    u.site = p.weight[3].site = rad::Site::Device;
    u.tier = p.weight[3].tier = rad::Tier::VRAM;
    p.totals.bytes[int(rad::Tier::Mapped)] -= 48;
    f.refused_disk();
}

TEST(fake_loader_ngram_component_failures_discard_all) {
    NgramFixture f;
    f.declare(rad_enc_plain(RAD_BF16));
    f.in.tower->exclusive_fill = false;
    f.refused_disk();
    f.in.tower->exclusive_fill = true;
    --f.extra.bytes;
    f.refused_disk();
    ++f.extra.bytes;
    --f.planes[0].bytes;
    f.refused_disk();
    ++f.planes[0].bytes;
    f.in.cold_main_only = false;
    f.refused_disk();
    f.in.cold_main_only = true;
    f.prog.ctx.world_size = 2;
    f.refused_disk();
}

TEST(fake_loader_ngram_disjoint_bytes_shared_pages_only) {
    scratch::NgramGeometry g;
    g.file_bytes = 16384;
    g.views = {{1, 0, 8192, 256}, {2, 0, 4096, 4097}};
    const scratch::DiskProof proof{false, 1, 0};
    CHECK(scratch::walk_detail::disk_charges(proof, g) == WalkStatus::Range);
}

// A cold tower, a held expert and two independently placed residents.
// Reusing the same source for two slots still produces two deliveries.
struct SweepFixture : NgramFixture {
    SweepFixture() {
        in.combined_sweep = true;
        third.offset += 4 * kMiB;
        third.plane_first = hdr.plane_count++;
        table.plane_first = hdr.plane_count;
        last = {third.offset, third.bytes};
        resident(false);
        resident(true);
    }
    void relay() {
        StoreFixture::relay();
        // The added store scale precedes the resident plane in the directory.
        ++third.plane_first;
        ++table.plane_first;
    }
    void resident(bool device) {
        auto& p = placement;
        auto w = prog.weights[2];
        auto u = p.units[1];
        auto pl = p.weight[2];
        auto& sc = p.classes[0];
        const auto h = rad_weight(prog.weights.size());
        w.source = "b";
        w.logical_bytes = w.stored_bytes;
        u.weights = {h};
        u.expert = w.decl.group.expert = int(h);
        u.tier = pl.tier = device ? rad::Tier::VRAM : rad::Tier::HostPinned;
        u.site = pl.site = device ? rad::Site::Device : rad::Site::DeviceZeroCopy;
        u.movable = true;
        u.ram_held = false;
        ++sc.n_units;
        if (device) {
            u.slab_slot = pl.slab_slot = int(sc.n_slots++);
            sc.movable = true;
            sc.n_shadow = 1;
        }
        pl.unit = int(p.units.size());
        p.units.push_back(u);
        p.weight.push_back(pl);
        p.unit_of_weight.push_back(pl.unit);
        p.totals.bytes[int(u.tier)] += w.stored_bytes;
        prog.weights.push_back(w);
    }
    void convert(rad_weight h) {
        auto& w = prog.weights[h];
        auto& pl = placement.weight[h];
        auto& u = placement.units[std::size_t(pl.unit)];
        w.widen = true;
        w.decl.dtype = w.stored_dtype = RAD_F32;
        w.logical_bytes = w.stored_bytes = pl.bytes = u.bytes = 60;
        u.file_direct = false;
        placement.totals.bytes[int(u.tier)] += 30;
        if (h == 1) placement.tower_host_bytes += 30;
    }
    void refused(WalkStatus status, std::size_t h) const {
        const auto r = observe();
        CHECK(r.status == status && r.weight == h);
        CHECK(!r.plan && !r.tower && !r.store && !r.ngram);
        CHECK(!r.totals.total && !r.totals.runs && !r.totals.stages && !r.totals.stored);
        CHECK(!r.totals.bounce && !r.totals.tracking && !r.totals.scratch.spill);
        CHECK(!r.totals.host_pool && !r.totals.device_pool);
    }
};

TEST(fake_loader_combined_routed_unknown_remainder) {
    SweepFixture f;
    f.declare(rad_enc_affine(RAD_F8E4M3, RAD_BF16, 0, 0));
    f.in.other.reset();
    const auto r = f.observe();
    REQUIRE(r.status == WalkStatus::NeedRemainder && !r.plan && r.store && r.tower && r.ngram);
    CHECK(r.ngram_state() == scratch::NgramState::Disk);
    CHECK_EQ(r.ngram->mapped, 26);
    CHECK_EQ(r.store->stored, 30);
    CHECK_EQ(r.tower->stored, 30);
    CHECK_EQ(r.totals.runs, 3);
    CHECK_EQ(r.totals.direct, 90);
    CHECK_EQ(r.totals.total, 90);
    CHECK_EQ(r.totals.stored, 90);
    CHECK_EQ(r.totals.bounce, 6 * kMiB);
    CHECK(!r.totals.staged_dense && !r.totals.staged_padded && !r.totals.tracking);
    CHECK_EQ(r.totals.host_pool, f.placement.file_stage_reserve + 8192);
    CHECK_EQ(r.totals.device_pool, 24576);
    CHECK_EQ(r.totals.device_pool, r.store->device_pool);
    CHECK_EQ(r.totals.host_pool, r.store->host_pool);
    for (int n : {-4096, 0, 4095, 4097}) {
        f.in.other = n;
        const auto bad = f.observe();
        CHECK(bad.status == WalkStatus::NeedRemainder && !bad.plan && bad.totals.runs == 3);
    }
    f.in.other = kMax - 4095;
    f.refused(WalkStatus::Overflow, 0);
}

TEST(fake_loader_combined_stages_match_cold_producer) {
    SweepFixture f;
    f.convert(1);
    f.convert(4);
    f.prog.weights[4].row_order = {2, 0, 1};
    f.declare(rad_enc_plain(RAD_BF16));
    const auto r = f.observe();
    REQUIRE(r.status == WalkStatus::Ok && r.plan && r.tower && r.store && r.ngram);
    CHECK_EQ(r.tower->allocation, 60);
    CHECK_EQ(r.totals.direct, 30);
    CHECK_EQ(r.totals.staged_dense, 60);
    CHECK_EQ(r.totals.staged_padded, 128);
    CHECK_EQ(r.totals.stored, 150);
    CHECK_EQ(r.totals.total, 90);
    CHECK_EQ(r.totals.runs, 4);
    CHECK_EQ(r.totals.stages, 2);
    CHECK_EQ(r.totals.scratch.spill, 8192);
    CHECK_EQ(r.totals.scratch.gather, 4096);
    CHECK_EQ(r.totals.scratch.output, 4096);
    CHECK_EQ(r.totals.tracking, 4096);
    ColdWalk actual;
    actual.add(30, 60, false);
    actual.runs.back().foff = std::int64_t(f.entry.offset);
    const auto at = std::int64_t(f.third.offset);
    actual.runs.push_back({-1, &actual.token, 30, 30, 30, at});
    actual.prog.weights.push_back({60, 1, true, true});
    actual.stages.push_back({&actual.prog, 2, &actual.token, true, 64, 30});
    actual.runs.push_back({1, nullptr, 10, 10, 10, at + 20});
    actual.runs.push_back({1, reinterpret_cast<std::uint8_t*>(std::intptr_t(10)), 20, 20, 20, at});
    CHECK(actual.plan() == r.plan);
    const auto peak = r.plan->required();
    REQUIRE(peak);
    CHECK_EQ(peak->new_pins(), 8 * (64 * kMiB + 8192) + kGiB);
    CHECK_EQ(peak->new_pageable, 4 * kGiB + 6 * kMiB + 6 * 4096);
}

TEST(fake_loader_combined_host_stages_no_upload_or_store_spill) {
    SweepFixture f;
    f.relay();
    f.convert(1);
    f.convert(3);
    const auto r = f.observe();
    REQUIRE(r.plan && r.tower && r.store && r.store->reads.size() == 1);
    CHECK(r.ngram_state() == scratch::NgramState::Absent);
    CHECK(r.store->reads[0].relaid && r.store->relay_fill_bound == 8192);
    CHECK_EQ(r.totals.runs, 3);
    CHECK_EQ(r.totals.stages, 2);
    CHECK_EQ(r.totals.staged_padded, 128);
    CHECK_EQ(r.totals.scratch.spill, 8192);
    CHECK(!r.plan->upload && !r.totals.scratch.output && !r.totals.scratch.gather);
    CHECK_EQ(r.plan->required()->new_pins(), 8 * (64 * kMiB + 8192));
}

TEST(fake_loader_combined_private_layout_uses_declared_bytes) {
    SweepFixture f;
    f.relay();
    // The held and resident experts use the same two-plane layout.
    auto& op = f.prog.ops[0];
    f.info.op = "fixture";
    op.op = f.info.op;
    f.info.layout = [](const RadParam*, int, int, const RadEncoding*, const int*,
                       const RadTensor*, int, RadLayout*) -> int {
        CHECK(false);
        return RAD_E_UNSUPPORTED;
    };
    auto& held = f.prog.weights[2];
    held.decl.dtype = RAD_I8;
    held.logical_bytes = 15;
    held.stored_dtype = RAD_DT_PLUGIN_BASE + 7;
    auto& resident = f.prog.weights[4];
    const auto group = resident.decl.group;
    resident = held;
    resident.decl.group = group;
    f.placement.units[3].file_relaid = true;
    op.weights.push_back(4);
    op.weight_opd = {0, 0};
    const auto r = f.observe();
    REQUIRE(r.plan && r.store && r.store->reads.size() == 1);
    CHECK_EQ(r.store->relay_input_max, 19);
    CHECK_EQ(r.totals.staged_dense, 19);
    CHECK_EQ(r.totals.staged_padded, 128);
    CHECK_EQ(r.totals.direct, 60);
    CHECK_EQ(r.totals.stored, 90);
    CHECK_EQ(r.totals.runs, 4);
    CHECK_EQ(r.totals.stages, 1);
    CHECK_EQ(r.totals.scratch.output, 4096);
    CHECK_EQ(r.totals.scratch.spill, 4096);
    CHECK(!r.totals.scratch.gather);
    f.in.combined_sweep = false;
    CHECK(f.observe().status == WalkStatus::Layout);
    f.in.combined_sweep = true;
    --held.logical_bytes;
    f.refused(WalkStatus::Layout, 2);
    ++held.logical_bytes;
    op.weight_opd[1] = 1;
    f.refused(WalkStatus::Layout, 4);
    op.weight_opd[1] = 0;
    f.info.layout = nullptr;
    f.refused(WalkStatus::Layout, 4);
}

TEST(fake_loader_combined_alias_checks_and_no_second_delivery) {
    SweepFixture f;
    auto& p = f.placement;
    f.prog.weights[3].align = 2;
    auto slice = f.prog.weights[3];
    slice.alias_of = 3;
    slice.alias_row_off = 1;
    slice.alias_byte_off = 10;
    slice.decl.shape[0] = slice.stored_shape[0] = slice.sel_rows[0] = 2;
    slice.stored_bytes = slice.logical_bytes = 20;
    f.prog.weights.push_back(slice);
    auto pl = p.weight[3];
    pl.bytes = 0;
    p.weight.push_back(pl);
    p.unit_of_weight.push_back(pl.unit);
    const auto r = f.observe();
    REQUIRE(r.plan && r.totals.aliases == 1);
    CHECK_EQ(r.totals.runs, 3);
    CHECK_EQ(r.totals.total, 90);
    CHECK_EQ(r.totals.stored, 90);
    auto& a = f.prog.weights.back();
    a.alias_byte_off = 12;
    f.refused(WalkStatus::Alias, 5);
    a.alias_byte_off = 10;
    a.alias_of = 5;
    f.refused(WalkStatus::Alias, 5);
    a.alias_of = 2;
    f.refused(WalkStatus::Unsupported, 5);
    a.alias_of = 1;
    f.refused(WalkStatus::Unsupported, 5);
    a.alias_of = 3;
    p.weight.back().bytes = 20;
    f.refused(WalkStatus::Alias, 5);
}

TEST(fake_loader_combined_missing_proofs_do_not_downgrade) {
    SweepFixture f;
    f.declare(rad_enc_plain(RAD_BF16));
    const auto original = f.in;
    f.in.disk.reset();
    f.refused(WalkStatus::NeedDiskProof, 5);
    f.in = original;
    f.in.tower.reset();
    f.refused(WalkStatus::NeedTowerProof, 1);
    f.in = original;
    f.in.store.reset();
    f.refused(WalkStatus::NeedStoreProof, 2);
    f.in = original;
    f.in.tower->exclusive_fill = false;
    f.refused(WalkStatus::Unsupported, 0);
    f.in = original;
    f.in.tower->unheld = [](const std::string&) { return false; };
    f.refused(WalkStatus::Unsupported, 0);
    f.in = original;
    f.in.cold_main_only = false;
    f.refused(WalkStatus::Unsupported, 0);
}

TEST(fake_loader_combined_preserves_component_observations) {
    SweepFixture f;
    f.declare(rad_enc_plain(RAD_BF16));
    f.prog.weights[4].source = "missing";
    f.in.combined_sweep = false;
    auto r = f.observe();
    CHECK(r.status == WalkStatus::StoreOnly && r.tower && r.store && r.ngram && !r.totals.runs);
    f.in.combined_sweep = true;
    f.refused(WalkStatus::Missing, 4);
    f.in.store.reset();
    f.in.combined_sweep = false;
    r = f.observe();
    CHECK(r.status == WalkStatus::TowerOnly && r.tower && r.ngram && !r.plan && !r.totals.runs);
    NgramFixture disk(false);
    disk.declare(rad_enc_plain(RAD_BF16));
    CHECK(disk.observe().status == WalkStatus::NgramOnly);
    disk.in.combined_sweep = true;
    r = disk.observe();
    REQUIRE(r.plan && r.ngram && r.status == WalkStatus::Ok);
    CHECK(!r.totals.runs && !r.totals.bounce && !r.plan->sweep && !r.plan->upload);
    CHECK_EQ(r.plan->required()->new_pins(), 0);
    CHECK_EQ(r.plan->required()->new_pageable, 4 * kGiB + 4096);
}

TEST(fake_loader_combined_optional_and_resident_refusals) {
    SweepFixture f;
    f.in.other.reset();
    auto& w = f.prog.weights[3];
    w.source = "absent";
    w.decl.optional = 1;
    f.refused(WalkStatus::Missing, 3);
    w.enc_known = false;
    const auto r = f.observe();
    REQUIRE(r.status == WalkStatus::NeedRemainder && !r.plan && r.store && r.tower);
    CHECK_EQ(r.totals.absent, 1);
    CHECK_EQ(r.totals.total, 60);
    CHECK_EQ(r.totals.runs, 2);
    auto& device = f.prog.weights[4];
    device.row_order = {0, 1, 1};
    f.refused(WalkStatus::Geometry, 4);
    device.row_order.clear();
    device.stored_shape[0] = 1;
    f.refused(WalkStatus::Layout, 4);
    device.stored_shape[0] = 3;
    --f.last.bytes;
    f.refused(WalkStatus::Range, 4);
}

TEST(fake_loader_combined_placement_and_late_component_failures) {
    SweepFixture f;
    f.declare(rad_enc_plain(RAD_BF16));
    auto& p = f.placement;
    ++p.weight[4].bytes;
    f.refused(WalkStatus::Placement, 4);
    --p.weight[4].bytes;
    --p.totals.bytes[int(rad::Tier::HostPinned)];
    f.refused(WalkStatus::Placement, 0);
    ++p.totals.bytes[int(rad::Tier::HostPinned)];
    f.prog.weights[3].file_plane_bytes[1] = 1;
    f.refused(WalkStatus::Unsupported, 3);
    f.prog.weights[3].file_plane_bytes[1] = 0;
    f.found = false;
    f.refused(WalkStatus::Missing, 5);
    f.found = true;
    f.present = false;
    f.refused(WalkStatus::Missing, 1);
    f.present = true;
    --f.extra.bytes;
    f.refused(WalkStatus::Range, 2);
}

TEST(fake_loader_combined_store_tail_and_warm_inside_remainder) {
    SweepFixture f;
    f.declare(rad_enc_plain(RAD_BF16));
    f.in.disk->warm = true;
    f.second.offset = 10 * kMiB;
    f.extra.offset = f.second.offset;
    f.extent = std::int64_t(f.second.offset + f.second.bytes);
    f.hdr.file_bytes = f.extent;
    f.hdr.data_bytes = f.hdr.file_bytes - f.hdr.data_off;
    f.in.other = kMiB + 4096;
    auto r = f.observe();
    REQUIRE(r.status == WalkStatus::NeedRemainder && !r.plan && r.store && r.ngram);
    CHECK_EQ(r.store->tail_bounce, kMiB);
    CHECK_EQ(r.ngram->warm_buffers, 4096);
    CHECK_EQ(r.totals.bounce, 6 * kMiB);
    f.in.other = kMiB + 8192;
    r = f.observe();
    REQUIRE(r.plan && r.plan->sweep && !r.plan->upload);
    CHECK_EQ(r.plan->path.other, kMiB + 8192);
    CHECK_EQ(r.plan->required()->new_pageable, 4 * kGiB + 7 * kMiB + 8192);
}

TEST(fake_loader_combined_disk_tower_and_embedding_without_store) {
    SweepFixture f;
    f.in.store.reset();
    f.in.tower->embedding = rad::TablePlacement::Ram;
    auto& p = f.placement;
    p.ram_budget = p.ram_bytes = p.ram_units = 0;
    p.file_layer_max = p.file_stage_vram = p.file_stage_reserve = p.file_windows = 0;
    p.totals.bytes[int(rad::Tier::SSD)] = 0;
    p.totals.bytes[int(rad::Tier::HostPinned)] += 30;
    p.embedding_host_bytes = 4096;
    p.host_budget = f.in.host_capacity - p.embedding_host_bytes;
    p.forced_host_used = 30;
    auto& w = f.prog.weights[2];
    auto& u = p.units[1];
    u.layer = w.decl.group.layer = -1;
    u.expert = w.decl.group.expert = -1;
    u.access = w.decl.access = RAD_ACCESS_PER_REQUEST;
    u.tier = p.weight[2].tier = rad::Tier::HostPinned;
    u.site = p.weight[2].site = rad::Site::DeviceZeroCopy;
    u.host_forced = true;
    u.ram_held = false;
    u.slab_class = 1;
    --p.classes[0].n_units;
    auto& sc = p.classes.emplace_back();
    sc.n_units = 1;
    sc.stride = 4096;
    auto& op = f.prog.ops.emplace_back();
    op.weights = {2};
    op.op = "embed_lookup";
    op.bands.emplace_back().dom[RAD_DOMAIN_DEVICE].row = &f.kernel;
    f.declare(rad_enc_plain(RAD_BF16));
    const auto r = f.observe();
    REQUIRE(r.plan && r.tower && r.ngram && !r.store);
    CHECK_EQ(r.totals.runs, 4);
    CHECK_EQ(r.totals.direct, 120);
    CHECK_EQ(r.tower->allocation, 30);
    CHECK_EQ(r.totals.host_pool, 3 * 4096);
    CHECK_EQ(r.totals.device_pool, 3 * 4096);
    // The old TowerOnly exit bypasses this resident class check.
    ++p.classes[0].n_slots;
    f.refused(WalkStatus::Placement, 0);
    f.in.combined_sweep = false;
    CHECK(f.observe().status == WalkStatus::TowerOnly);
}

TEST(fake_loader_combined_store_without_sweep_readers) {
    StoreFixture f;
    f.in.tower.reset();
    f.in.combined_sweep = true;
    auto& p = f.placement;
    p.totals.bytes[int(rad::Tier::Mapped)] = p.tower_host_bytes = 0;
    p.units[0] = p.units[1];
    p.units.resize(1);
    p.units[0].weights = {1};
    p.weight[1] = p.weight[2];
    p.weight.resize(2);
    p.weight[1].unit = 0;
    p.unit_of_weight.resize(2);
    f.prog.weights[1] = f.prog.weights[2];
    f.prog.weights.resize(2);
    auto r = f.observe();
    REQUIRE(r.plan && r.store && !r.tower && r.store->reads.size() == 1);
    CHECK_EQ(r.store->relay_fill_bound, 4096);
    CHECK(!r.totals.total && !r.totals.runs && !r.totals.stages && !r.totals.bounce);
    CHECK(!r.totals.tracking && !r.plan->sweep && !r.plan->upload);
    CHECK_EQ(r.plan->required()->new_pageable, 4 * kGiB + 4096);
    CHECK_EQ(r.plan->required()->new_pins(), 0);
    f.in.other.reset();
    r = f.observe();
    CHECK(r.status == WalkStatus::NeedRemainder && !r.plan && r.store);
}

// No payload and no kernel callbacks. The real PLE codes exceed 32 bits
// and the original fake file's extent. Only its directory grows here.
struct AvxDiskFixture : SweepFixture {
    explicit AvxDiskFixture(bool per_row = false) {
        in.other.reset();
        declare(rad_enc_affine(RAD_F8E4M3, RAD_BF16, per_row ? 1 : 0, 0), 160003584, 128);
        extent = 24 * kGiB;
        hdr.file_bytes = extent;
        hdr.data_bytes = hdr.file_bytes - hdr.data_off;
        host_row.plugin = "libavx";
        host_row.fetches_rows = true;
        host_info.name = "avx_embed_lookup_q";
        host_info.family = "vocab";
        host_info.init = [](const RadParam*, int, int, int, void**) -> int {
            CHECK(false);
            return RAD_E_UNSUPPORTED;
        };
        host_info.launch = [](const RadArgs*, RadStream) -> int {
            CHECK(false);
            return RAD_E_UNSUPPORTED;
        };
        host_info.layout = [](const RadParam*, int, int, const RadEncoding*, const int*,
                              const RadTensor*, int, RadLayout*) -> int {
            CHECK(false);
            return RAD_E_UNSUPPORTED;
        };
        auto hint = prog.ops.back();
        auto& main = prog.ops.back();
        main.range_hi = main.bands[0].hi = 32768;
        main.bands[0].dom[RAD_DOMAIN_HOST].geom.set_i("M", main.range_hi);
        prog.ops.push_back(hint);  // same views, independently resolved M <= 16
    }

    void rejected(scratch::DiskSite site, WalkStatus status = WalkStatus::Unsupported) const {
        const auto r = observe();
        CHECK(r.status == status && r.disk_site == site);
        CHECK_EQ(r.weight, std::size_t(5));
        CHECK(!r.ngram && !r.tower && !r.store && !r.plan && !r.totals.runs && !r.totals.total);
    }
};

// Same large directory for both resident policies. The former store
// weight becomes a token lookup, with its own rounded pool supplement.
struct RecommendedFixture : AvxDiskFixture {
    explicit RecommendedFixture(bool small) {
        host_row.fetches_rows = false;  // portable gather, Windows self-fetch checked separately
        in.store.reset();
        in.recommended = scratch::ResidentProof{small ? 8960 * kMiB : 0, rad::TablePlacement::Ram};
        in.host_capacity = in.recommended->expert_capacity + kMiB;
        auto& p = placement;
        p.ram_budget = p.ram_units = p.ram_bytes = 0;
        p.file_stage_reserve = p.file_windows = p.file_layer_max = p.file_stage_vram = 0;
        p.totals.bytes[int(rad::Tier::SSD)] = 0;
        auto& emb = p.units[1];
        emb.ram_held = false;
        emb.host_forced = true;
        emb.layer = prog.weights[2].decl.group.layer = -1;
        emb.expert = prog.weights[2].decl.group.expert = -1;
        emb.access = prog.weights[2].decl.access = RAD_ACCESS_VOCAB;
        emb.tier = p.weight[2].tier = rad::Tier::HostPinned;
        emb.site = p.weight[2].site = rad::Site::DeviceZeroCopy;
        emb.slab_class = 1;
        p.classes[0].n_units = 2;
        auto& model = p.classes.emplace_back();
        model.stride = p.embedding_host_bytes = RAD_ALIGN_UNIT;
        model.n_units = 1;
        p.host_budget = in.host_capacity - p.embedding_host_bytes;
        p.totals.bytes[int(rad::Tier::HostPinned)] += 30;
        p.forced_host_used = 30;
        auto& lookup = prog.ops.emplace_back();
        lookup.op = "embed_lookup";
        lookup.weights = {2};
        lookup.bands.emplace_back().dom[RAD_DOMAIN_DEVICE].row = &kernel;
        if (small) {
            in.tower->embedding = rad::TablePlacement::Ram;
        } else {
            in.tower.reset();
            p.strategy = rad::Strategy::AllVram;
            p.totals.bytes[int(rad::Tier::Mapped)] -= p.tower_host_bytes;
            p.tower_host_bytes = 0;
            p.units[0].slab_class = 1;
            p.units[0].slot_bytes = RAD_ALIGN_UNIT;
            ++model.n_units;
            p.totals.bytes[int(rad::Tier::HostPinned)] -= 30;
            p.totals.bytes[int(rad::Tier::VRAM)] += 60;
            p.classes[0].n_shadow = p.classes[0].n_slots = 0;
            p.classes[0].movable = false;
            for (unsigned h : {1u, 3u, 4u}) {
                auto& u = p.units[h - 1];
                u.movable = false;
                u.slab_slot = p.weight[h].slab_slot = -1;
                u.tier = p.weight[h].tier = rad::Tier::VRAM;
                u.site = p.weight[h].site = rad::Site::Device;
            }
        }
        convert(3);
        convert(4);
    }
};

TEST(fake_loader_recommended_resident_ple_and_pool_split) {
    for (bool small : {false, true}) {
        RecommendedFixture f(small);
        const auto r = f.observe();
        REQUIRE(r.status == WalkStatus::NeedRemainder && !r.plan && !r.store && r.ngram);
        CHECK(r.tower.has_value() == small);
        CHECK_EQ(r.ngram->views.size(), std::size_t(2));
        CHECK_EQ(r.ngram->mapped, 20480458754LL);
        CHECK_EQ(r.totals.runs, 4);
        CHECK_EQ(r.totals.stored, 180);
        CHECK_EQ(r.totals.scratch.spill, 8192);
        CHECK_EQ(r.totals.scratch.output, small ? 4096 : 8192);
        CHECK_EQ(r.totals.device_experts, small ? 4096 : 8192);
        CHECK_EQ(r.totals.pinned_experts, small ? 4096 : 0);
        CHECK_EQ(r.totals.host_spares, small ? 4096 : 0);
        CHECK_EQ(r.totals.host_pool, small ? 12288 : 4096);
        CHECK_EQ(r.totals.device_pool, small ? 12288 : 8192 + 60);
        f.in.other = 4096;
        f.refused(WalkStatus::Unsupported, 0);
        f.in.recommended.reset();
        REQUIRE(f.observe().plan);  // original combined observation remains independent
    }
}

TEST(fake_loader_recommended_rejects_store_and_inconsistent_carves) {
    RecommendedFixture f(true);
    auto& p = f.placement;
    f.in.store.emplace();
    f.refused(WalkStatus::Unsupported, 0);
    f.in.store.reset();
    p.file_windows = 4096;
    f.refused(WalkStatus::NeedStoreProof, 0);
    p.file_windows = 0;
    f.prog.ctx.expert_file_tier = 1;
    f.refused(WalkStatus::Placement, 0);
    f.prog.ctx.expert_file_tier = 0;
    for (auto* field : {&p.host_budget, &p.embedding_host_bytes, &p.forced_host_used,
                        &p.draft_host_bytes, &p.totals.bytes[int(rad::Tier::SSD)],
                        &f.in.recommended->expert_capacity}) {
        ++*field;
        f.refused(WalkStatus::Placement, 0);
        --*field;
    }
    p.units[2].site = p.weight[3].site = rad::Site::DeviceStaged;
    f.refused(WalkStatus::Placement, 3);
    p.units[2].site = p.weight[3].site = rad::Site::DeviceZeroCopy;
    f.in.tower.reset();
    f.refused(WalkStatus::NeedTowerProof, 1);
}

TEST(fake_loader_recommended_requires_checked_main_and_hint) {
    RecommendedFixture f(false);
    f.host_row.fetches_rows = true;
#if defined(_WIN32)
    const auto r = f.observe();
    REQUIRE(r.status == WalkStatus::NeedRemainder && !r.plan && !r.store && !r.tower && r.ngram);
    CHECK(r.ngram->windows_avx);
#endif
    f.host_row.plugin = "unknown";
    f.rejected(scratch::DiskSite::Fetcher);
    f.host_row.fetches_rows = false;
    f.prog.ops[1].weight_opd[0] = 0;
    f.rejected(scratch::DiskSite::Operand, WalkStatus::Geometry);
    f.prog.ops[1].weight_opd[0] = 1;
    f.in.disk.reset();
    f.refused(WalkStatus::NeedDiskProof, 5);
}

TEST(fake_loader_disk_avx_ple_windows_geometry_only) {
    AvxDiskFixture f;
#if defined(_WIN32)
    const auto r = f.observe();
    REQUIRE(r.status == WalkStatus::NeedRemainder && !r.plan && r.store && r.tower && r.ngram);
    CHECK(r.disk_site == scratch::DiskSite::None && r.ngram->windows_avx);
    REQUIRE(r.ngram->views.size() == 2 && r.ngram->ranges.size() == 1);
    CHECK_EQ(r.ngram->views[0].bytes, 20480458752LL);
    CHECK_EQ(r.ngram->views[1].bytes, 2);
    CHECK_EQ(r.ngram->mapped, 20480458754LL);
    CHECK_EQ(r.ngram->page_cover, 20480458752LL + 4096);
    CHECK_EQ(r.ngram->planner_bytes, r.ngram->page_cover);
    CHECK_EQ(r.totals.runs, 3);
    CHECK_EQ(r.totals.stored, 90);
#else
    f.rejected(scratch::DiskSite::Fetcher);
#endif
    f.in.other = 4 * kGiB;
    f.rejected(scratch::DiskSite::Fetcher);  // a remainder cannot certify this reader
    f.in.other.reset();
    f.in.combined_sweep = false;
    f.refused_disk();  // legacy components still reject self-fetch
}

TEST(fake_loader_disk_avx_unknown_reader_and_prepublication) {
    AvxDiskFixture f;
    f.host_row.plugin = "other";
    f.rejected(scratch::DiskSite::Fetcher);
    f.host_row.plugin = "libavx";
    f.host_info.name = "other";
    f.rejected(scratch::DiskSite::Fetcher);
    f.host_info.name = "avx_embed_lookup_q";
    f.host_info.layout = nullptr;
    f.rejected(scratch::DiskSite::Fetcher);
    f.prog.weights[5].file_plane_bytes[0] = 1;
    f.rejected(scratch::DiskSite::Published);
}

#if defined(_WIN32)
TEST(fake_loader_disk_avx_checks_each_hint_and_plane) {
    AvxDiskFixture f;
    auto& hint = f.prog.ops.back();
    auto& host = hint.bands[0].dom[RAD_DOMAIN_HOST];
    auto other = f.host_row;
    other.plugin = "other";
    host.row = &other;
    f.rejected(scratch::DiskSite::Fetcher);
    host.row = &f.host_row;
    host.geom.set_i("n_embd", 127);
    f.rejected(scratch::DiskSite::Dimensions);
    host.geom.set_i("n_embd", 128);
    hint.weight_opd[0] = 0;
    f.rejected(scratch::DiskSite::Operand, WalkStatus::Geometry);
    hint.weight_opd[0] = 1;
    f.prog.weights[5].stored_shape[1] = 127;
    f.rejected(scratch::DiskSite::Stored, WalkStatus::Layout);
    f.prog.weights[5].stored_shape[1] = 128;
    f.prog.weights[5].decl.shard = RAD_SHARD_ROW;
    f.rejected(scratch::DiskSite::Shard);
    AvxDiskFixture per_row(true);
    per_row.rejected(scratch::DiskSite::AvxFormat);
}
#endif

}  // namespace

RAD_TEST_MAIN()
