/* brt_ledger_test.cpp -- the BRT session ledger (win/brt/ledger.h) and its process host, with no GPU.
 *
 * ledger_*  the pure account on invented machines: dense and mixture-of-experts budgets side by
 *           side, the pin cap, the floor, VRAM committed against reserved, a kernel library's pins
 *           inside and past the allowance, shared sections charged once, a refused request that
 *           leaves no trace, partial failure and rollback, ownership and no silent growth, unknown
 *           readings that refuse rather than read as zero.
 * host_*    the same account owned by a running host (a fake platform, so no process state):
 *           concurrent reservations, a stale plan revalidated and a stale reading refused, a
 *           pending release that stays charged until retired, repeated close and stop, and the
 *           sessions a stop abandons.
 * loan_*    loans of realized backing (the KV cache's and arena's VRAM lent to the expert slab, the
 *           fleet's share): counted once, never lent twice, no retire while borrowed, recall fences
 *           that refuse stale callbacks, short and failed recalls that free nothing, rollback,
 *           borrower close, stop and late completion, concurrent lending under the host's lock.
 * live_*    the host's live admission (Host::admit_live) on a fake LiveSource: one new capture
 *           bound to one reservation, read failures and unknown or partial readings refused,
 *           cached and replayed readings refused, a stale capture refused and a fresh retry
 *           admitted with every byte charged once, a stop or close during the capture, live card
 *           and pin changes between captures, concurrent admissions, and no grant left by any
 *           refusal.
 * policy_*  the host-memory policy through the host (Host::plan, reserve, admit_live and the locked
 *           dry_plan for PlanInputs and EngineInputs): the default deciding as before and a
 *           stricter policy deciding alike in every call at the boundary, a weaker or
 *           out-of-range policy refused before anything is read, the policy kept through failed
 *           and stale captures and against a caller that changes it mid-capture, a dry plan that
 *           never grants and leaves the lock free, and committed VRAM on a known, an unidentified
 *           and an unbounded card at the live gate.
 * section_* shared-section completion bound to its reservation, membership and incarnation: a late
 *           callback after a rollback or a retire cannot complete a reused key, each sharer completes
 *           its own view once, and a refusal moves no epoch, generation or total. Every view is
 *           charged its pin (pin cap, job room) and the section its RAM and commit once (the W2
 *           re-review's B1 and B2: a second sharer's view, the last live view retiring while a
 *           sharer is pending, the limits, the callbacks and every retirement order), and a libr4d
 *           mailbox is refused while PP2XTP2 and n-gram table keys are admitted (N4).
 * release_unused_*  unused misc and pageable grants given back (loader allowance, relayout scratch,
 *           a declined store): owner, kind, bounds and single-use keys; realized and lent bytes
 *           untouched; a second session admitted where the reference admits it.
 * host_stop_* / host_section_*  shutdown closes empty sessions and keeps what is still owed
 *           visible; completion and release under concurrency and after the stop.
 * gate_*    the admission gate on incomplete readings and inputs: committed VRAM needs one finite,
 *           non-negative reading for an identified card in every grant (Ledger::reserve,
 *           the snapshot grant, admit_live) while a dry estimate marks the card and decides the rest;
 *           address reservations need no reading; pins that are a lower bound are planned but never
 *           granted, while known inputs (a known 0 included) and raw requests are; no refusal
 *           changes a populated ledger; concurrent admissions grant only verified, complete
 *           requests; the live capture carries the pool backing to the job-object check.
 * own_*     every callback names its party (Caller): rollback, retire, section completion, lending,
 *           recall, return, unback, realization and release refused for any other session, through
 *           the ledger and the host, concurrently and after a stop, each refusal leaving the whole
 *           account (fingerprint) exactly as it was.
 * reserve_* the grant is strongly exception-safe: an allocation failed at each of the grant's
 *           allocation points in turn (a test probe through LedgerTestAccess, never the global
 *           allocator or real exhaustion) leaves the whole account and its id, incarnation and
 *           generation counters as they were, and the retry grants what an unfailed ledger grants;
 *           the reservation list grows geometrically; counters that would wrap are refused.
 * unback_*  part of a realized line freed in place after its last reader drains (N7): owner-checked,
 *           single-use, never past what is realized and not lent, never a credit; shrink then lend,
 *           short and failed recalls that unlock nothing more, rolled-back and closing grants, grow
 *           increments bounded each by itself with loans split per increment, and concurrent
 *           replays and lends that never overstate backing.
 * bounds_*  card pools never past the committed VRAM they are part of, and no account total past
 *           int64 across grants, ranks and cards, raw and through admit_live.
 * chain_*   the open-failure chain through a running host (the W2 exit review's G3): a dry plan,
 *           admit_live on a new capture, the allocations made real in order, a fault part way,
 *           rollback, the frees newest first and retire, then the same request on a fresh capture
 *           granted the same lines on the same budget; with a loan out at the fault, with the host
 *           stopped before the rollback, and with a shared section view still pending at the fault.
 * link_*    the checkpoint bound granted through the link (plan_capture.h tag_checkpoint_bound;
 *           cross14.md L4, pins13 B6) and a running host: the untagged request refused before any
 *           reading, the tagged one granted with the bound held as its tagged pin; the store
 *           pinned on the device while the bound is still held (a capture in that window charges it
 *           twice and goes stale at the reconcile); a store counted at the plan's cap_slots refused
 *           and the one opened under the live slot cap reconciled; a fault after the store opens
 *           rolled back with its live bytes charged until freed, then the same grant on a fresh
 *           capture; and the live commit and job-object edges decided as the exact comparator's.
 *
 * Nothing here reads the machine or reaches the device: every Capacity is built by hand, and every
 * live reading comes from the fake source. */
#include "rad_test.h"
#include "brt/brt.h"
#include "brt/card_session.h"
#include "brt/card_backing.h"
#if defined(_WIN32)
#include "brt/card_lifetime.h"
#include "brt/card_worker_backing.h"
#include "brt/card_store.h"
#include "mem/kv.h"
#endif
#include "brt/ledger.h"
#include "brt/plan.h"
#include "brt/plan_capture.h"   /* the link (tag_checkpoint_bound), fed by the link_* cases only */
#include "brt_test_access.h"   /* the snapshot grant, test-only */

#include <atomic>
#include <chrono>
#include <functional>
#include <future>
#include <limits>
#include <mutex>
#include <new>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace brl::brt {
struct LedgerEpochTestAccess {
    static void seed_last_usable_epoch(Ledger& l) { l.epoch_ = std::numeric_limits<std::uint64_t>::max() - 1; }
};
}  // namespace brl::brt

namespace {
namespace brt = brl::brt;
namespace hb = rad::hb;

constexpr std::int64_t GiB = std::int64_t{1} << 30;

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

/* One process, `visible` cards, a shared budget of `budget` a card: the pin cap is budget/visible
 * less the 2 GiB margin, and admission keeps 1 GiB of it for staging. Available `avail`, commit
 * and job object unbounded, cards 3 and 9 with `vram_free` each. */
brt::Capacity machine(std::int64_t budget, int visible, std::int64_t avail, std::uint64_t epoch,
                      std::int64_t vram_free = 31 * GiB) {
    brt::Capacity c;
    c.machine.visible = c.machine.selected = visible;
    c.machine.shared_budget = hb::Bytes::known(budget);
    c.machine.ram_total = hb::Bytes::known(128 * GiB);
    c.machine.ram_avail = hb::Bytes::known(avail);
    c.machine.commit_avail = hb::Bytes::unbounded();
    c.machine.job_object = hb::Bytes::unbounded();
    c.cards = {{3, hb::Bytes::known(vram_free)}, {9, hb::Bytes::known(vram_free)}};
    c.epoch = epoch;
    return c;
}
/* 34 GiB on one card: a 32 GiB cap, 31 GiB for pins after staging; 100 GiB Available, 94 above
 * the floor. */
brt::Capacity one_card(std::uint64_t epoch) { return machine(34 * GiB, 1, 100 * GiB, epoch); }

brt::Request pins(std::int64_t bytes, int rank = 0, int card = 3) {
    brt::Request r;
    r.what = "pool";
    brt::RankNeed n;
    n.rank = rank;
    n.card = card;
    n.pinned = bytes;
    r.ranks.push_back(n);
    return r;
}

brt::Request dense(int card, std::int64_t vram) {
    brt::Request r;
    r.what = "dense model";
    brt::RankNeed n;
    n.card = card;
    n.vram_committed = vram;   /* weights, KV and scratch on the card */
    n.pageable = 1 * GiB;      /* a KV copy in RAM */
    n.misc = 2 * GiB;
    r.ranks.push_back(n);
    brt::RankNeed idle;        /* a rank with no needs creates nothing */
    idle.rank = 1;
    idle.card = 9;
    r.ranks.push_back(idle);
    return r;
}

brt::Request moe(int card, std::int64_t pool, std::int64_t store, std::int64_t vram) {
    brt::Request r;
    r.what = "moe model";
    brt::RankNeed n;
    n.card = card;
    n.pinned = pool;           /* the expert pool */
    n.pageable = store;        /* the RAM store */
    n.misc = 8 * GiB;          /* kHostMiscAllowance: loader transients */
    n.vram_committed = vram;
    r.ranks.push_back(n);
    return r;
}

struct FakePlatform final : brt::Platform {
    bool claim_instance(std::string*) override { return true; }
    void release_instance() override {}
    bool freeze_process(const brt::Selection&, std::string*) override { return true; }
    void thaw_process() override {}
};

struct Started {
    FakePlatform p;
    brt::Host h{p};
    Started() {
        std::string why;
        if (!h.start(brt::parse_selector(nullptr), &why)) throw std::runtime_error(why);
    }
    brt::Capacity cap() const { return one_card(h.live_epoch()); }
};

const brt::Line* line_of(const brt::View& v, brt::ReservationId id, int rank) {
    for (const auto& r : v.reservations)
        if (r.id == id)
            for (const auto& l : r.lines)
                if (l.rank == rank) return &l;
    return nullptr;
}

std::size_t lines_of(const brt::View& v, brt::ReservationId id) {
    for (const auto& r : v.reservations)
        if (r.id == id) return r.lines.size();
    return 0;
}

constexpr auto kPinned = static_cast<std::size_t>(brt::Kind::Pinned);
constexpr auto kVram = static_cast<std::size_t>(brt::Kind::VramCommitted);
constexpr auto kPageable = static_cast<std::size_t>(brt::Kind::Pageable);
constexpr auto kMisc = static_cast<std::size_t>(brt::Kind::Misc);

/* A PP2XTP2 section's key (rad_pipe_link.h: Local\\Brilliance-pipe-<job>-<tag>). The shared
 * section tests once named a libr4d-style mailbox here; mailboxes are never a SectionNeed (N4).
 * A key in the Brilliance- namespace is granted only with its origin stated (F3), so every request
 * here names kMb and kTok with kPipe; the n-gram table's key is outside it and needs none. */
const char* const kMb = "Local\\Brilliance-pipe-j-rows";
const char* const kTok = "Local\\Brilliance-pipe-j-tok";            /* another PP2XTP2 section */
const char* const kTable = "ngram-0123456789abcdef";                 /* a shared n-gram table */
constexpr brt::SectionOrigin kPipe = brt::SectionOrigin::PipeSection;

/* The incarnation of `key` that reservation `id` holds a reference on; 0 when it holds none. */
std::uint64_t incarnation(const brt::View& v, brt::ReservationId id, const std::string& key) {
    for (const auto& r : v.reservations)
        if (r.id == id)
            for (const auto& s : r.sections)
                if (s.key == key) return s.incarnation;
    return 0;
}
std::uint64_t incarnation(const brt::Ledger& l, brt::ReservationId id, const std::string& key) {
    return incarnation(l.view(), id, key);
}

/* A request for one shared section and nothing else. */
brt::Request section_only(const char* key, std::int64_t bytes, bool pinned = true) {
    brt::Request r;
    r.what = "shared section";
    r.sections.push_back({key, bytes, pinned});
    return r;
}

/* The same for a pinned PP2XTP2 section, its origin stated as its caller would. */
brt::Request pipe_only(const char* key, std::int64_t bytes) {
    brt::Request r = section_only(key, bytes);
    r.sections[0].origin = kPipe;
    return r;
}

brt::UnusedRelease unused(brt::SessionId session, brt::ReservationId id, brt::Kind kind, std::int64_t bytes,
                          const char* key, int rank = 0) {
    brt::UnusedRelease u;
    u.session = session;
    u.id = id;
    u.rank = rank;
    u.kind = kind;
    u.bytes = bytes;
    u.key = key;
    return u;
}

/* One allocation event of `session`'s reservation `id` made real (Ledger::realize, Host::realize). */
brt::Realization rz(brt::SessionId session, brt::ReservationId id, int rank, brt::Kind kind, std::int64_t bytes,
                    const char* event) {
    brt::Realization z;
    z.session = session;
    z.id = id;
    z.rank = rank;
    z.kind = kind;
    z.bytes = bytes;
    z.event = event;
    return z;
}

brt::SessionState state_of(const brt::View& v, brt::SessionId id) {
    for (const auto& s : v.sessions)
        if (s.id == id) return s.state;
    throw std::runtime_error("no such session in the view");
}

/* A one-rank load on card 3: `vram` committed and `pool` pinned, both made real. */
brt::Request load(std::int64_t vram, std::int64_t pool = 0, int rank = 0, int card = 3) {
    brt::Request r = pins(pool, rank, card);
    r.what = "load";
    r.ranks[0].vram_committed = vram;
    return r;
}

/* A KV loan of `owner`'s realized VRAM, asked for by `lender` (the owner reservation's session, unless a
 * test means otherwise), to `borrower`. */
brt::LoanRequest kv_loan(brt::SessionId lender, brt::ReservationId owner, brt::SessionId borrower,
                         std::int64_t bytes, int rank = 0) {
    brt::LoanRequest q;
    q.session = lender;
    q.owner = owner;
    q.rank = rank;
    q.kind = brt::Kind::VramCommitted;
    q.borrower = borrower;
    q.source = brt::LoanSource::Kv;
    q.bytes = bytes;
    return q;
}

/* ------------------------------------------------------------------ the pure account */

TEST(ledger_dense_and_moe_budgets_side_by_side) {
    brt::Ledger l;
    l.open(1);
    l.open(2);
    l.open(3);
    const brt::Capacity c = one_card(l.epoch());

    const brt::Admission d = l.reserve(1, dense(3, 20 * GiB), c, 0);
    REQUIRE(d.ok);
    const brt::View v1 = l.view();
    CHECK_EQ(lines_of(v1, d.id), std::size_t{1});   /* the idle rank created no line */
    const brt::Line* dl = line_of(v1, d.id, 0);
    REQUIRE(dl != nullptr);
    CHECK_EQ(dl->held[kPinned], std::int64_t{0});    /* no experts, no expert pool */
    CHECK_EQ(v1.totals.pins(), std::int64_t{0});

    const brt::Admission m = l.reserve(2, moe(9, 20 * GiB, 30 * GiB, 28 * GiB), c, 0);
    REQUIRE(m.ok);
    CHECK_EQ(l.totals().pins(), 20 * GiB);
    CHECK(m.generation > d.generation);

    /* A second pool past the process pin cap: 20 + 20 > 31. */
    const brt::Admission m2 = l.reserve(3, moe(9, 20 * GiB, 0, 0), c, 0);
    CHECK(!m2.ok);
    CHECK_EQ(m2.code, std::string("proc-cap"));
    CHECK(has(m2.text, "host memory check [proc-cap]"));
    /* A store past the floor: 100 - 6 - 20 pinned - 31 pageable - 10 misc leaves 33 GiB. */
    const brt::Admission s = l.reserve(3, moe(9, 0, 40 * GiB, 0), c, 0);
    CHECK(!s.ok);
    CHECK_EQ(s.code, std::string("host-floor"));
    /* VRAM committed on card 3: 20 held + 12 > 31 free. */
    const brt::Admission vr = l.reserve(3, dense(3, 12 * GiB), c, 0);
    CHECK(!vr.ok);
    CHECK_EQ(vr.code, std::string("vram"));
    CHECK(has(vr.text, "pci-bus:3"));
    /* Reserved address space is not physical: 100 GiB of it on the same card is admitted. */
    brt::Request va;
    brt::RankNeed n;
    n.card = 3;
    n.vram_reserved = 100 * GiB;
    va.ranks.push_back(n);
    const brt::Admission a = l.reserve(3, va, c, 0);
    CHECK(a.ok);
    CHECK_EQ(l.totals().held[kVram], 48 * GiB);   /* committed only: 20 + 28 */
}

TEST(ledger_refused_request_leaves_no_trace) {
    brt::Ledger l;
    l.open(1);
    const brt::Capacity c = one_card(l.epoch());
    REQUIRE(l.reserve(1, pins(10 * GiB), c, 0).ok);
    const auto gen = l.generation();
    const auto before = l.view();
    brt::Request bad = pins(1 * GiB);
    bad.ranks.push_back(bad.ranks[0]);   /* the same rank twice */
    const brt::Admission a = l.reserve(1, bad, c, 0);
    CHECK(!a.ok && a.code == "invalid");
    const brt::Admission b = l.reserve(1, pins(-1), c, 0);
    CHECK(!b.ok && b.code == "invalid");
    const brt::Admission o = l.reserve(1, pins(25 * GiB), c, 0);   /* 10 + 25 > 31 */
    CHECK(!o.ok && o.code == "proc-cap");
    CHECK_EQ(l.generation(), gen);
    CHECK_EQ(l.view().reservations.size(), before.reservations.size());
    CHECK_EQ(l.totals().pins(), 10 * GiB);
}

TEST(ledger_library_pins_are_charged_in_full_once) {
    /* 1.5 GiB of a kernel library's own pins, inside the live pin path's 2 GiB allowance, are still
     * charged here, as the engine's host admission charges every pin: 31 - 1.5 = 29.5 GiB of room.
     * Without the full charge this would admit 31 GiB, 1.5 GiB past the reference. */
    brt::Ledger a;
    a.open(1);
    brt::Capacity c = one_card(a.epoch());
    c.lib_pinned = 3 * GiB / 2;
    const brt::Admission over = a.plan(1, pins(31 * GiB), c);
    CHECK(!over.ok && over.code == "proc-cap");
    CHECK(!a.reserve(1, pins(31 * GiB), c, 0).ok);
    CHECK(!a.plan(1, pins(29 * GiB + GiB / 2 + 1), c).ok);   /* one byte past the boundary */
    CHECK(!a.reserve(1, pins(29 * GiB + GiB / 2 + 1), c, 0).ok);
    CHECK(a.plan(1, pins(29 * GiB + GiB / 2), c).ok);        /* the boundary itself */
    CHECK(a.reserve(1, pins(29 * GiB + GiB / 2), c, 0).ok);
    /* Exactly the allowance (2 GiB), and past it (3 GiB): each charged once, in full, never twice. */
    brt::Ledger d;
    d.open(1);
    c.lib_pinned = 2 * GiB;
    CHECK(!d.plan(1, pins(29 * GiB + 1), c).ok);
    CHECK(d.plan(1, pins(29 * GiB), c).ok);
    brt::Ledger b;
    b.open(1);
    c.lib_pinned = 3 * GiB;
    const brt::Admission r = b.reserve(1, pins(29 * GiB), c, 0);
    CHECK(!r.ok && r.code == "proc-cap");
    CHECK(b.reserve(1, pins(28 * GiB), c, 0).ok);
    /* Library and engine pins together: the same room as either alone, no allowance. */
    brt::Ledger m;
    m.open(1);
    c.lib_pinned = 1 * GiB;
    c.engine_pinned = 1 * GiB;
    CHECK(!m.plan(1, pins(29 * GiB + 1), c).ok);
    CHECK(m.plan(1, pins(29 * GiB), c).ok);
    /* Live pins that overflow refuse; they are never wrapped into room. */
    c.engine_pinned = INT64_MAX;
    CHECK_EQ(m.plan(1, pins(1), c).code, std::string("overflow"));
    c.engine_pinned = 0;
    c.lib_pinned = -1;
    CHECK_EQ(m.plan(1, pins(1), c).code, std::string("overflow"));
    /* What the engine has pinned already is the live reading's, not the ledger's. */
    brt::Ledger e;
    e.open(1);
    c.lib_pinned = 0;
    c.engine_pinned = 11 * GiB;
    CHECK(!e.reserve(1, pins(21 * GiB), c, 0).ok);
    CHECK(e.reserve(1, pins(20 * GiB), c, 0).ok);
}

TEST(ledger_shared_section_charges_its_ram_once_and_a_pin_per_view_until_the_last_user) {
    /* Superseded premise (the W2 re-review, B1): a second reference used to cost nothing. Every
     * reference maps a view of its own, which the native backend pins once per view; the physical
     * bytes are resident once however many views map them. */
    brt::Ledger l;
    l.open(1);
    l.open(2);
    const brt::Capacity c = one_card(l.epoch());
    brt::Request r = pins(0);
    r.sections.push_back({kMb, 1 * GiB, true, kPipe});
    const brt::Admission a = l.reserve(1, r, c, 0);
    const brt::Admission b = l.reserve(2, r, c, 0);
    REQUIRE(a.ok && b.ok);
    CHECK_EQ(l.totals().sections_pinned, 1 * GiB);        /* the RAM once in this process */
    CHECK_EQ(l.totals().section_views_pinned, 1 * GiB);   /* B's view: a pin of its own, no RAM */
    CHECK_EQ(l.totals().resident_pins(), 1 * GiB);
    CHECK_EQ(l.totals().pins(), 2 * GiB);
    brt::Request other = r;
    other.sections[0].bytes = 2 * GiB;
    const brt::Admission x = l.reserve(1, other, c, 0);
    CHECK(!x.ok && x.code == "invalid" && has(x.text, "one section has one size"));
    std::string why;
    const auto epoch = l.epoch();
    const std::uint64_t inc = incarnation(l, a.id, kMb);
    CHECK(inc != 0 && inc == incarnation(l, b.id, kMb));   /* one section, two references */
    CHECK(l.realize_section(brt::Caller{1}, a.id, kMb, inc, &why));
    CHECK(l.epoch() > epoch);
    CHECK_EQ(l.totals().sections_pinned, std::int64_t{0});   /* resident now: in the live reading */
    CHECK_EQ(l.totals().pins(), 1 * GiB);                    /* B's view is still to be pinned */
    CHECK(!l.realize_section(brt::Caller{1}, a.id, kMb, inc, &why));   /* A's view, once */
    CHECK(has(why, "already realized"));
    CHECK(l.realize_section(brt::Caller{2}, b.id, kMb, inc, &why));    /* B completes its own view */
    CHECK_EQ(l.totals().pins(), std::int64_t{0});
    CHECK(!l.realize_section(brt::Caller{2}, b.id, kMb, inc, &why));
    CHECK(l.retire(brt::Caller{1}, a.id, &why));
    REQUIRE_EQ(l.view().sections.size(), std::size_t{1});   /* b still maps it */
    CHECK_EQ(l.view().sections[0].mapped, 1);
    CHECK_EQ(l.totals().pins(), std::int64_t{0});           /* B's view is live: nothing comes back */
    CHECK(l.retire(brt::Caller{2}, b.id, &why));
    CHECK(l.view().sections.empty());
}

TEST(ledger_realized_section_keeps_its_charge_in_the_live_reading) {
    /* A pinned section held by the ledger, then made real: its bytes move from the ledger's charge
     * to the live reading's engine_pinned, where pin_reserve charges a mapped view
     * (PinLedger::engine; ledger.h, "sections"). The room for further pins is the same before and
     * after: the section is counted once, never in both places and never in neither. */
    brt::Ledger l;
    l.open(1);
    brt::Capacity c = one_card(l.epoch());
    brt::Request r = pins(0);
    r.sections.push_back({kMb, 1 * GiB, true, kPipe});
    const brt::Admission g = l.reserve(1, r, c, 0);
    REQUIRE(g.ok);
    CHECK(!l.plan(1, pins(30 * GiB + 1), c).ok);
    CHECK(l.plan(1, pins(30 * GiB), c).ok);
    std::string why;
    CHECK(l.realize_section(brt::Caller{1}, g.id, kMb, incarnation(l, g.id, kMb), &why));
    c = one_card(l.epoch());
    c.engine_pinned = 1 * GiB;
    const brt::Admission after = l.plan(1, pins(30 * GiB + 1), c);
    CHECK(!after.ok && after.code == "proc-cap");
    CHECK(l.plan(1, pins(30 * GiB), c).ok);
}

TEST(ledger_finite_job_ceilings_refuse_at_the_boundary) {
    /* A Windows job object: its room less the process's private commit must hold the pins. */
    brt::Ledger l;
    l.open(1);
    brt::Capacity c = one_card(l.epoch());
    c.machine.job_object = hb::Bytes::known(40 * GiB);
    c.machine.process_commit = 30 * GiB;
    CHECK(l.plan(1, pins(10 * GiB), c).ok);
    const brt::Admission j = l.plan(1, pins(10 * GiB + 1), c);
    CHECK(!j.ok && j.code == "job-object");
    c.machine.process_commit = -1;   /* a finite job with no commit reading: refused, not read as 0 */
    CHECK_EQ(l.plan(1, pins(1), c).code, std::string("job-object"));
    /* The process-per-card job's pin room, with what the ledger already holds counted once. */
    c = one_card(l.epoch());
    c.job_pin_room = hb::Bytes::known(6 * GiB);
    REQUIRE(l.reserve(1, pins(2 * GiB), c, 0).ok);
    CHECK(l.plan(1, pins(4 * GiB, 1), c).ok);
    const brt::Admission p = l.plan(1, pins(4 * GiB + 1, 1), c);
    CHECK(!p.ok && p.code == "job-limit");
    c.job_pin_room = hb::Bytes::known(0);   /* Known(0) is no room, never unbounded */
    CHECK_EQ(l.plan(1, pins(1, 1), c).code, std::string("job-limit"));
}

TEST(ledger_partial_failure_rolls_back_only_its_own_reservation) {
    brt::Ledger l;
    l.open(1);
    l.open(2);
    const brt::Capacity c = one_card(l.epoch());
    const brt::Admission other = l.reserve(2, pins(5 * GiB), c, 0);
    REQUIRE(other.ok);
    brt::Request tp2;
    tp2.what = "tp2 load";
    for (int rank : {0, 1}) {
        brt::RankNeed n;
        n.rank = rank;
        n.card = rank ? 9 : 3;
        n.pinned = 4 * GiB;
        n.vram_committed = 10 * GiB;
        tp2.ranks.push_back(n);
    }
    tp2.sections.push_back({kTok, GiB / 2, true, kPipe});
    const brt::Admission a = l.reserve(1, tp2, c, 0);
    REQUIRE(a.ok);
    std::string why;
    CHECK(l.realize(rz(1, a.id, 0, brt::Kind::Pinned, 4 * GiB, "pool"), &why));
    CHECK(l.realize(rz(1, a.id, 0, brt::Kind::VramCommitted, 10 * GiB, "vram"), &why));
    /* Rank 1's setup fails: roll back. */
    CHECK(l.rollback(brt::Caller{1}, a.id, &why));
    const brt::View v = l.view();
    const brt::Line* r0 = line_of(v, a.id, 0);
    const brt::Line* r1 = line_of(v, a.id, 1);
    REQUIRE(r0 && r1);
    CHECK_EQ(r1->held[kPinned], std::int64_t{0});
    CHECK_EQ(r0->realized[kPinned], 4 * GiB);   /* real: waits for retire */
    CHECK(l.find(a.id)->state == brt::ResState::Retiring);
    CHECK(v.sections.empty());                    /* never registered: released now */
    CHECK_EQ(l.totals().pins(), 5 * GiB);         /* only the other session's grant */
    CHECK(l.find(other.id)->state == brt::ResState::Held);
    CHECK(!l.realize(rz(1, a.id, 1, brt::Kind::Pinned, 1, "pool"), &why));   /* nothing held to make real */
    CHECK(has(why, "reserve again to grow"));
    CHECK(!l.rollback(brt::Caller{1}, a.id, &why));
    CHECK(l.retire(brt::Caller{1}, a.id, &why));
    CHECK(l.find(a.id) == nullptr);
    CHECK(!l.retire(brt::Caller{1}, a.id, &why));
    CHECK(has(why, "already retired"));
    /* Retiring the partial load cannot make a pre-realization reading current again. */
    const auto generation = l.generation();
    const brt::Admission stale = l.reserve(1, pins(2 * GiB), c, 0);
    REQUIRE(!stale.ok && stale.code == "stale-capacity");
    CHECK_EQ(l.generation(), generation);
    CHECK_EQ(l.totals().pins(), 5 * GiB);
    /* A reservation with nothing real is released by the rollback itself. */
    const brt::Admission b = l.reserve(1, pins(2 * GiB), one_card(l.epoch()), 0);
    REQUIRE(b.ok);
    CHECK_EQ(l.totals().pins(), 7 * GiB);
    CHECK(l.rollback(brt::Caller{1}, b.id, &why));
    CHECK(l.find(b.id) == nullptr);
    CHECK_EQ(l.totals().pins(), 5 * GiB);
    REQUIRE(l.find(other.id));
    CHECK(l.find(other.id)->state == brt::ResState::Held);
}

TEST(ledger_ownership_and_no_silent_growth) {
    brt::Ledger l;
    l.open(1);
    const brt::Capacity c = one_card(l.epoch());
    const brt::Admission a = l.reserve(1, pins(4 * GiB, 2, 9), c, 0);
    REQUIRE(a.ok);
    const brt::Reservation* r = l.find(a.id);
    REQUIRE(r);
    CHECK_EQ(r->session, brt::SessionId{1});
    CHECK_EQ(r->generation, a.generation);
    CHECK_EQ(r->lines.size(), std::size_t{1});
    CHECK_EQ(r->lines[0].rank, 2);
    CHECK_EQ(r->lines[0].card, 9);
    std::string why;
    CHECK(!l.realize(rz(1, a.id, 2, brt::Kind::Pinned, 5 * GiB, "pool"), &why));   /* more than granted */
    CHECK(!l.realize(rz(1, a.id, 0, brt::Kind::Pinned, 1, "pool"), &why));         /* a rank it does not hold */
    CHECK(!l.realize(rz(1, a.id, 2, brt::Kind::Pinned, -1, "pool"), &why));
    CHECK(!l.realize(rz(1, a.id + 100, 2, brt::Kind::Pinned, 1, "pool"), &why));  /* unknown: a stale callback */
    CHECK(l.realize(rz(1, a.id, 2, brt::Kind::Pinned, 4 * GiB, "pool"), &why));
    const brt::Admission u = l.reserve(77, pins(1), c, 0);
    CHECK(!u.ok && u.code == "unknown-session");
    CHECK(l.close(1, &why));
    const brt::Admission s = l.reserve(1, pins(1), c, 0);
    CHECK(!s.ok && s.code == "session-closed");
}

/* A pageable-only request on rank 0: a RAM store and nothing else. */
brt::Request store(std::int64_t bytes) {
    brt::Request r = pins(0);
    r.what = "ram store";
    r.ranks[0].pageable = bytes;
    return r;
}

TEST(ledger_realize_is_single_use_per_event_and_splits_across_events) {
    brt::Ledger l;
    l.open(1);
    /* One rank: a 10 GiB pinned pool, a 6 GiB RAM store, and an 8 GiB hipMalloc weights pool that is
     * charged both as committed VRAM and as a commit charge (VramPools). */
    brt::Request q = load(8 * GiB, 10 * GiB);
    q.ranks[0].pageable = 6 * GiB;
    q.ranks[0].vram_pools = 8 * GiB;
    const brt::Admission a = l.reserve(1, q, one_card(l.epoch()), 0);
    REQUIRE(a.ok);
    constexpr auto kPools = static_cast<std::size_t>(brt::Kind::VramPools);
    const brt::View granted_view = l.view();
    const brt::Line* ln = line_of(granted_view, a.id, 0);
    REQUIRE(ln);
    const std::array<std::int64_t, brt::kKinds> granted = ln->held;
    std::string why;
    auto epoch = l.epoch();
    auto gen = l.generation();

    /* The first piece of the pool, then the repeats of that callback. */
    CHECK(l.realize(rz(1, a.id, 0, brt::Kind::Pinned, 4 * GiB, "pool-0"), &why));
    CHECK_EQ(l.epoch(), epoch + 1);
    CHECK_EQ(l.generation(), gen + 1);
    epoch = l.epoch();
    gen = l.generation();
    const brt::Totals after_first = l.totals();
    CHECK_EQ(after_first.held[kPinned], 6 * GiB);
    /* 6 GiB are still held, so the old check would have taken a second 4 GiB: the receipt refuses. */
    CHECK(!l.realize(rz(1, a.id, 0, brt::Kind::Pinned, 4 * GiB, "pool-0"), &why));
    CHECK(has(why, "duplicate callback"));
    CHECK(!l.realize(rz(1, a.id, 0, brt::Kind::Pinned, 2 * GiB, "pool-0"), &why));   /* altered amount */
    CHECK(has(why, "altered arguments"));
    CHECK(!l.realize(rz(1, a.id, 0, brt::Kind::Pageable, 4 * GiB, "pool-0"), &why));   /* altered kind */
    CHECK(has(why, "altered arguments"));
    CHECK_EQ(l.epoch(), epoch);
    CHECK_EQ(l.generation(), gen);
    CHECK(l.totals().held == after_first.held);

    /* The legitimate splits: the rest of the pool, the store in two fills, and the weights pool's
     * two kinds, each its own event. */
    CHECK(l.realize(rz(1, a.id, 0, brt::Kind::Pinned, 6 * GiB, "pool-1"), &why));
    CHECK(l.realize(rz(1, a.id, 0, brt::Kind::Pageable, 2 * GiB, "ram-store-fill-0"), &why));
    CHECK(l.realize(rz(1, a.id, 0, brt::Kind::Pageable, 4 * GiB, "ram-store-fill-1"), &why));
    CHECK(l.realize(rz(1, a.id, 0, brt::Kind::VramCommitted, 8 * GiB, "weights-pool/vram"), &why));
    CHECK(l.realize(rz(1, a.id, 0, brt::Kind::VramPools, 8 * GiB, "weights-pool/commit"), &why));
    CHECK_EQ(l.epoch(), epoch + 5);       /* once per accepted event, never for a refusal */
    CHECK_EQ(l.generation(), gen + 5);

    /* Exact totals: everything granted is realized, once; nothing is held, released or lent. */
    const brt::View v = l.view();
    ln = line_of(v, a.id, 0);
    REQUIRE(ln);
    for (std::size_t k = 0; k < brt::kKinds; ++k) {
        CHECK_EQ(ln->held[k], std::int64_t{0});
        CHECK_EQ(ln->realized[k], granted[k]);
        CHECK_EQ(ln->released[k], std::int64_t{0});
    }
    CHECK_EQ(ln->realized[kPinned], 10 * GiB);
    CHECK_EQ(ln->realized[kPageable], 6 * GiB);
    CHECK_EQ(ln->realized[kVram], 8 * GiB);
    CHECK_EQ(ln->realized[kPools], 8 * GiB);
    CHECK_EQ(v.totals.pins(), std::int64_t{0});
    REQUIRE(ln->receipts.size() == std::size_t{6});
    const std::vector<std::string> events{"pool-0", "pool-1", "ram-store-fill-0", "ram-store-fill-1",
                                          "weights-pool/vram", "weights-pool/commit"};
    std::array<std::int64_t, brt::kKinds> by_receipt{};
    for (std::size_t i = 0; i < events.size(); ++i) {
        CHECK_EQ(ln->receipts[i].event, events[i]);
        by_receipt[static_cast<std::size_t>(ln->receipts[i].kind)] += ln->receipts[i].bytes;
    }
    CHECK(by_receipt == ln->realized);   /* the receipts account for every realized byte */
    /* A late repeat of any event, with nothing held, is still named a duplicate and changes nothing. */
    for (const auto& e : ln->receipts) {
        CHECK(!l.realize(rz(1, a.id, 0, e.kind, e.bytes, e.event.c_str()), &why));
        CHECK(has(why, "duplicate callback"));
    }
    CHECK_EQ(l.epoch(), epoch + 5);
    CHECK_EQ(l.generation(), gen + 5);
}

TEST(ledger_realize_refuses_bad_arguments_stale_owners_rollback_and_retire_without_a_trace) {
    brt::Ledger l;
    l.open(1);
    l.open(2);
    brt::Request tp2;
    tp2.what = "tp2 load";
    for (int rank : {0, 1}) {
        brt::RankNeed n;
        n.rank = rank;
        n.card = rank ? 9 : 3;
        n.pinned = 4 * GiB;
        n.vram_committed = 10 * GiB;
        tp2.ranks.push_back(n);
    }
    const brt::Admission a = l.reserve(1, tp2, one_card(l.epoch()), 0);
    REQUIRE(a.ok);
    std::string why;
    REQUIRE(l.realize(rz(1, a.id, 0, brt::Kind::Pinned, 4 * GiB, "pool"), &why));
    /* Each refusal below leaves the epoch, the generation, every total and every receipt as is. */
    const auto same = [&](const brt::View& was) {
        const brt::View now = l.view();
        CHECK_EQ(now.epoch, was.epoch);
        CHECK_EQ(now.generation, was.generation);
        CHECK(now.totals.held == was.totals.held);
        CHECK_EQ(now.reservations.size(), was.reservations.size());
        for (std::size_t i = 0; i < was.reservations.size() && i < now.reservations.size(); ++i)
            for (std::size_t j = 0; j < was.reservations[i].lines.size(); ++j) {
                const brt::Line& x = was.reservations[i].lines[j];
                const brt::Line& y = now.reservations[i].lines[j];
                CHECK(x.held == y.held);
                CHECK(x.realized == y.realized);
                CHECK_EQ(x.receipts.size(), y.receipts.size());
            }
    };
    const brt::View before = l.view();

    /* A kind outside Kind is refused before it indexes anything, whatever else the call says. */
    for (const auto bad : {std::uint8_t{6}, std::uint8_t{7}, std::uint8_t{255}}) {
        CHECK(!l.realize(rz(1, a.id, 1, static_cast<brt::Kind>(bad), 1 * GiB, "pool-bad"), &why));
        CHECK(has(why, "not a ledger kind"));
        CHECK(!l.realize(rz(1, a.id, 0, static_cast<brt::Kind>(bad), 4 * GiB, "pool"), &why));
        CHECK(has(why, "not a ledger kind"));
    }
    /* Zero and negative amounts; an empty event. */
    CHECK(!l.realize(rz(1, a.id, 1, brt::Kind::Pinned, 0, "zero"), &why));
    CHECK(has(why, "at least one byte"));
    CHECK(!l.realize(rz(1, a.id, 1, brt::Kind::Pinned, -1, "negative"), &why));
    CHECK(!l.realize(rz(1, a.id, 1, brt::Kind::Pinned, INT64_MIN, "negative"), &why));
    CHECK(!l.realize(rz(1, a.id, 1, brt::Kind::Pinned, 1, ""), &why));
    CHECK(has(why, "needs an event"));
    /* Stale ownership: another session, no session, an unknown one. */
    CHECK(!l.realize(rz(2, a.id, 1, brt::Kind::Pinned, 4 * GiB, "pool"), &why));
    CHECK(has(why, "only its own grant"));
    CHECK(!l.realize(rz(0, a.id, 1, brt::Kind::Pinned, 4 * GiB, "pool"), &why));
    CHECK(!l.realize(rz(77, a.id, 1, brt::Kind::Pinned, 4 * GiB, "pool"), &why));
    /* A reservation that was never granted, a rank with no line, more than is held. */
    CHECK(!l.realize(rz(1, a.id + 100, 1, brt::Kind::Pinned, 1, "pool"), &why));
    CHECK(has(why, "stale callback"));
    CHECK(!l.realize(rz(1, a.id, 5, brt::Kind::Pinned, 1, "pool"), &why));
    CHECK(has(why, "holds nothing for rank 5"));
    CHECK(!l.realize(rz(1, a.id, 1, brt::Kind::Pinned, 4 * GiB + 1, "pool"), &why));
    CHECK(has(why, "reserve again to grow"));
    same(before);

    /* Rank 1's setup fails: roll back. Rank 0's pool is real and waits for retire; nothing more
     * becomes real through the rolled-back reservation, and its receipt still names the duplicate. */
    REQUIRE(l.rollback(brt::Caller{1}, a.id, &why));
    const brt::View rolled = l.view();
    CHECK(!l.realize(rz(1, a.id, 1, brt::Kind::Pinned, 4 * GiB, "pool"), &why));
    CHECK(has(why, "retiring"));
    CHECK(!l.realize(rz(1, a.id, 0, brt::Kind::VramCommitted, 10 * GiB, "vram"), &why));
    CHECK(has(why, "retiring"));
    CHECK(!l.realize(rz(1, a.id, 0, brt::Kind::Pinned, 4 * GiB, "pool"), &why));
    CHECK(has(why, "duplicate callback"));
    CHECK(!l.realize(rz(2, a.id, 0, brt::Kind::Pinned, 4 * GiB, "pool-2"), &why));   /* still owned */
    CHECK(has(why, "only its own grant"));
    same(rolled);

    /* Retired: every callback for it is stale. */
    REQUIRE(l.retire(brt::Caller{1}, a.id, &why));
    const brt::View retired = l.view();
    CHECK(!l.realize(rz(1, a.id, 0, brt::Kind::Pinned, 4 * GiB, "pool"), &why));
    CHECK(has(why, "stale callback"));
    CHECK(!l.realize(rz(1, a.id, 1, brt::Kind::Pinned, 1, "pool-late"), &why));
    CHECK(has(why, "stale callback"));
    same(retired);

    /* A rollback with nothing real releases the reservation at once: a late callback is stale. */
    const brt::Admission b = l.reserve(1, pins(2 * GiB), one_card(l.epoch()), 0);
    REQUIRE(b.ok);
    REQUIRE(l.rollback(brt::Caller{1}, b.id, &why));
    const brt::View gone = l.view();
    CHECK(!l.realize(rz(1, b.id, 0, brt::Kind::Pinned, 2 * GiB, "pool"), &why));
    CHECK(has(why, "stale callback"));
    same(gone);
    CHECK_EQ(l.totals().pins(), std::int64_t{0});
}

TEST(ledger_realize_duplicate_cannot_breach_the_pin_cap_or_the_floor) {
    /* The review's reproduction (N1). A grant made real in pieces; the engine's callback for the
     * first piece arrives twice. Accepted, the duplicate would move the second half out of the
     * ledger's charge while the live reading shows only the first, and the next admission would
     * grant that half again: past the pin cap for a pool, past the 6 GiB floor for a RAM store. */
    {
        brt::Ledger l;
        l.open(1);
        l.open(2);
        const brt::Admission a = l.reserve(1, pins(10 * GiB), one_card(l.epoch()), 0);
        REQUIRE(a.ok);
        std::string why;
        REQUIRE(l.realize(rz(1, a.id, 0, brt::Kind::Pinned, 5 * GiB, "pool-0"), &why));
        const auto epoch = l.epoch();
        CHECK(!l.realize(rz(1, a.id, 0, brt::Kind::Pinned, 5 * GiB, "pool-0"), &why));
        CHECK(has(why, "duplicate callback"));
        CHECK_EQ(l.epoch(), epoch);
        CHECK_EQ(l.totals().held[kPinned], 5 * GiB);   /* the half not yet pinned is still charged */
        /* The live reading shows the 5 GiB pinned. 31 GiB for pins - 5 live - 5 held = 21 GiB of
         * room; with the duplicate accepted it would have been 26. */
        brt::Capacity c = one_card(l.epoch());
        c.engine_pinned = 5 * GiB;
        const brt::Admission over = l.plan(2, pins(21 * GiB + 1), c);
        CHECK(!over.ok && over.code == "proc-cap");
        CHECK(!l.reserve(2, pins(21 * GiB + 1), c, 0).ok);
        CHECK(l.plan(2, pins(21 * GiB), c).ok);
        /* The second half arrives under its own event: charged once, now by the live reading. */
        REQUIRE(l.realize(rz(1, a.id, 0, brt::Kind::Pinned, 5 * GiB, "pool-1"), &why));
        c = one_card(l.epoch());
        c.engine_pinned = 10 * GiB;
        CHECK(!l.plan(2, pins(21 * GiB + 1), c).ok);
        CHECK(l.plan(2, pins(21 * GiB), c).ok);
    }
    {
        /* A RAM store has no live guard at allocation: here a duplicate would breach the floor. */
        brt::Ledger l;
        l.open(1);
        l.open(2);
        const brt::Admission a = l.reserve(1, store(10 * GiB), machine(34 * GiB, 1, 20 * GiB, l.epoch()), 0);
        REQUIRE(a.ok);
        std::string why;
        REQUIRE(l.realize(rz(1, a.id, 0, brt::Kind::Pageable, 5 * GiB, "ram-store-fill-0"), &why));
        CHECK(!l.realize(rz(1, a.id, 0, brt::Kind::Pageable, 5 * GiB, "ram-store-fill-0"), &why));
        CHECK(has(why, "duplicate callback"));
        CHECK_EQ(l.totals().held[kPageable], 5 * GiB);
        /* Available now shows the 5 GiB filled: 15 - 6 floor - 5 still to fill leaves 4 GiB. With
         * the duplicate accepted it would have admitted 9, and the second fill would then leave
         * Available 1 GiB under the floor. */
        const brt::Capacity c = machine(34 * GiB, 1, 15 * GiB, l.epoch());
        const brt::Admission over = l.plan(2, store(4 * GiB + 1), c);
        CHECK(!over.ok && over.code == "host-floor");
        CHECK_EQ(l.reserve(2, store(4 * GiB + 1), c, 0).code, std::string("host-floor"));
        const brt::Admission fits = l.reserve(2, store(4 * GiB), c, 0);
        REQUIRE(fits.ok);
        /* Both fills done: Available 10 GiB, B's 4 GiB still held, exactly the floor left. */
        REQUIRE(l.realize(rz(1, a.id, 0, brt::Kind::Pageable, 5 * GiB, "ram-store-fill-1"), &why));
        const brt::Capacity done = machine(34 * GiB, 1, 10 * GiB, l.epoch());
        CHECK_EQ(l.totals().held[kPageable], 4 * GiB);
        CHECK_EQ(l.plan(2, store(1), done).code, std::string("host-floor"));
    }
}

TEST(ledger_unknown_readings_refuse_or_are_reported_never_read_as_zero) {
    brt::Ledger l;
    l.open(1);
    brt::Capacity c = one_card(l.epoch());
    c.machine.ram_avail = hb::Bytes::unknown();
    const brt::Admission r = l.reserve(1, pins(1 * GiB), c, 0);
    CHECK(!r.ok && r.code == "unknown-ram");
    c = one_card(l.epoch());
    c.machine.shared_budget = hb::Bytes::unknown();
    const brt::Admission b = l.reserve(1, pins(1 * GiB), c, 0);
    CHECK(!b.ok && b.code == "unknown-budget");
    c = one_card(l.epoch());
    c.job_pin_room = hb::Bytes::known(3 * GiB);
    const brt::Admission j = l.reserve(1, pins(4 * GiB), c, 0);
    CHECK(!j.ok && j.code == "job-limit");
    c.job_pin_room = hb::Bytes::unknown();
    CHECK_EQ(l.reserve(1, pins(1 * GiB), c, 0).code, std::string("job-limit"));
    c = one_card(l.epoch());
    c.cards[0].vram_free = hb::Bytes::unknown();
    const auto before = l.view();
    const brt::Admission v = l.reserve(1, dense(3, 64 * GiB), c, 0);
    /* Changed (the admission gate): this reserve used to be admitted with the card reported as
     * unverified. A grant on a card nobody read could commit 64 GiB on a 32 GiB card, so the grant
     * is refused now and the card is still reported, by the refusal; the dry estimate (plan) keeps
     * the old behaviour: it admits on what it can check and lists the card. */
    CHECK(!v.ok && v.code == "unknown-vram");
    CHECK_EQ(v.unverified_cards.size(), std::size_t{1});
    CHECK_EQ(v.unverified_cards[0], 3);
    CHECK(v.unverified_reasons == std::vector<std::string>{"vram-not-read"});
    CHECK_EQ(l.generation(), before.generation);
    CHECK(l.view().reservations.empty());
    const brt::Admission dry = l.plan(1, dense(3, 64 * GiB), c);
    CHECK(dry.ok && dry.unverified_cards == std::vector<int>{3});
}

/* ------------------------------------------------------------------ owned by the host */

TEST(host_concurrent_reservations_admit_exactly_what_fits) {
    Started s;
    const brt::Capacity c = s.cap();
    constexpr int kThreads = 8;
    std::atomic<int> admitted{0}, refused{0};
    std::vector<brt::ReservationId> ids(kThreads, 0);
    std::vector<std::thread> threads;
    for (int i = 0; i < kThreads; ++i)
        threads.emplace_back([&, i] {
            std::string why;
            const brt::SessionId sid = s.h.open_session(&why);
            const brt::Admission a = brt::HostTestAccess::reserve(s.h, sid, pins(5 * GiB), c);
            if (a.ok) { ids[i] = a.id; ++admitted; }
            else if (a.code == "proc-cap") ++refused;
        });
    for (auto& t : threads) t.join();
    CHECK_EQ(admitted.load(), 6);   /* 6 x 5 GiB of 31 */
    CHECK_EQ(refused.load(), 2);
    const auto v = s.h.view();
    CHECK_EQ(v->totals.pins(), 30 * GiB);
    std::set<brt::ReservationId> distinct;
    for (auto id : ids)
        if (id) distinct.insert(id);
    CHECK_EQ(distinct.size(), std::size_t{6});
}

TEST(host_stale_plan_is_revalidated_and_stale_capacity_refused) {
    Started s;
    std::string why;
    const brt::SessionId a = s.h.open_session(&why), b = s.h.open_session(&why);
    const auto planned = s.h.view();   /* an immutable picture */
    const brt::Admission p = s.h.plan(a, pins(20 * GiB), s.cap());
    CHECK(p.ok && p.id == 0);           /* a plan reserves nothing */
    CHECK_EQ(s.h.view()->totals.pins(), std::int64_t{0});
    const brt::Admission rb = brt::HostTestAccess::reserve(s.h, b, pins(20 * GiB), s.cap());
    REQUIRE(rb.ok);
    /* a's plan is now stale: revalidated on fresh capacity, and refused. */
    const brt::Admission ra = brt::HostTestAccess::reserve(s.h, a, pins(20 * GiB), s.cap(), planned->generation);
    CHECK(!ra.ok && ra.code == "proc-cap" && ra.revalidated);
    CHECK_EQ(planned->totals.pins(), std::int64_t{0});   /* the picture did not move */
    const brt::Admission ra2 = brt::HostTestAccess::reserve(s.h, a, pins(10 * GiB), s.cap(), planned->generation);
    CHECK(ra2.ok && ra2.revalidated);
    /* A reading taken before b's pins became real is stale. */
    const brt::Capacity old = s.cap();
    CHECK(s.h.realize(rz(b, rb.id, 0, brt::Kind::Pinned, 20 * GiB, "pool"), &why));
    const brt::Admission st = brt::HostTestAccess::reserve(s.h, a, pins(1 * GiB), old);
    CHECK(!st.ok && st.code == "stale-capacity");
    /* A fresh reading carries b's 20 GiB as pinned; the ledger no longer does: counted once.
     * 31 - 20 live - 10 held leaves 1 GiB. */
    brt::Capacity fresh = s.cap();
    fresh.engine_pinned = 20 * GiB;
    CHECK(brt::HostTestAccess::reserve(s.h, a, pins(1 * GiB), fresh).ok);
    fresh = s.cap();
    fresh.engine_pinned = 20 * GiB;
    CHECK(!brt::HostTestAccess::reserve(s.h, a, pins(1), fresh).ok);
}

TEST(host_realize_concurrent_replays_complete_each_event_once) {
    Started s;
    std::string why;
    const brt::SessionId a = s.h.open_session(&why);
    const brt::SessionId b = s.h.open_session(&why);
    constexpr int kThreads = 16;

    /* One callback delivered by many threads at once: exactly one moves its bytes. */
    {
        const brt::Admission ra = brt::HostTestAccess::reserve(s.h, a, pins(4 * GiB), s.cap());
        REQUIRE(ra.ok);
        const auto epoch = s.h.live_epoch();
        const auto gen = s.h.view()->generation;
        std::atomic<bool> go{false};
        std::atomic<int> ok{0}, duplicate{0}, other{0};
        std::vector<std::thread> threads;
        for (int i = 0; i < kThreads; ++i)
            threads.emplace_back([&] {
                while (!go.load()) std::this_thread::yield();
                std::string w;
                if (s.h.realize(rz(a, ra.id, 0, brt::Kind::Pinned, 2 * GiB, "pool-0"), &w)) ++ok;
                else if (has(w, "duplicate callback")) ++duplicate;
                else ++other;
            });
        go = true;
        for (auto& t : threads) t.join();
        CHECK_EQ(ok.load(), 1);
        CHECK_EQ(duplicate.load(), kThreads - 1);
        CHECK_EQ(other.load(), 0);
        CHECK_EQ(s.h.live_epoch(), epoch + 1);
        CHECK_EQ(s.h.view()->generation, gen + 1);
        const auto v = s.h.view();
        const brt::Line* ln = line_of(*v, ra.id, 0);
        REQUIRE(ln);
        CHECK_EQ(ln->held[kPinned], 2 * GiB);       /* the half still to pin stays charged */
        CHECK_EQ(ln->realized[kPinned], 2 * GiB);
        CHECK_EQ(ln->receipts.size(), std::size_t{1});
        CHECK_EQ(v->totals.pins(), 2 * GiB);
        CHECK(s.h.retire(brt::Caller{a}, ra.id, &why));
    }

    /* Four legitimate split events, each delivered by four threads at once, while another
     * session presents the same events for the same reservation: each event completes once, the
     * foreign callbacks never, and the totals are exact. Then every event is replayed at once with
     * an altered amount: all refused, nothing moves. */
    {
        const brt::Admission ra = brt::HostTestAccess::reserve(s.h, a, pins(8 * GiB), s.cap());
        REQUIRE(ra.ok);
        const auto epoch = s.h.live_epoch();
        const char* const events[] = {"pool-0", "pool-1", "pool-2", "pool-3"};
        std::atomic<bool> go{false};
        std::array<std::atomic<int>, 4> done{};
        std::atomic<int> dup{0}, foreign{0}, other{0};
        std::vector<std::thread> threads;
        for (int i = 0; i < kThreads; ++i)
            threads.emplace_back([&, i] {
                while (!go.load()) std::this_thread::yield();
                const int e = i % 4;
                std::string w;
                if (s.h.realize(rz(a, ra.id, 0, brt::Kind::Pinned, 2 * GiB, events[e]), &w)) ++done[e];
                else if (has(w, "duplicate callback")) ++dup;
                else ++other;
                if (s.h.realize(rz(b, ra.id, 0, brt::Kind::Pinned, 2 * GiB, events[e]), &w)) ++other;
                else if (has(w, "only its own grant")) ++foreign;
                else ++other;
            });
        go = true;
        for (auto& t : threads) t.join();
        for (const auto& d : done) CHECK_EQ(d.load(), 1);
        CHECK_EQ(dup.load(), kThreads - 4);
        CHECK_EQ(foreign.load(), kThreads);
        CHECK_EQ(other.load(), 0);
        CHECK_EQ(s.h.live_epoch(), epoch + 4);
        const auto gen = s.h.view()->generation;

        std::atomic<bool> go2{false};
        std::atomic<int> altered{0};
        threads.clear();
        for (int i = 0; i < kThreads; ++i)
            threads.emplace_back([&, i] {
                while (!go2.load()) std::this_thread::yield();
                std::string w;
                if (s.h.realize(rz(a, ra.id, 0, brt::Kind::Pinned, 1 * GiB, events[i % 4]), &w)) ++other;
                else if (has(w, "altered arguments")) ++altered;
                else ++other;
            });
        go2 = true;
        for (auto& t : threads) t.join();
        CHECK_EQ(altered.load(), kThreads);
        CHECK_EQ(other.load(), 0);
        CHECK_EQ(s.h.live_epoch(), epoch + 4);
        CHECK_EQ(s.h.view()->generation, gen);

        const auto v = s.h.view();
        const brt::Line* ln = line_of(*v, ra.id, 0);
        REQUIRE(ln);
        REQUIRE(ln->receipts.size() == std::size_t{4});
        for (const auto& r : ln->receipts) {
            CHECK(r.kind == brt::Kind::Pinned);
            CHECK_EQ(r.bytes, 2 * GiB);
        }
        CHECK_EQ(ln->realized[kPinned], 8 * GiB);
        CHECK_EQ(ln->held[kPinned], std::int64_t{0});
        CHECK_EQ(v->totals.pins(), std::int64_t{0});
    }
}

TEST(host_pending_release_stays_charged_until_retired) {
    Started s;
    std::string why;
    const brt::SessionId a = s.h.open_session(&why), b = s.h.open_session(&why);
    const brt::Admission ra = brt::HostTestAccess::reserve(s.h, a, pins(30 * GiB), s.cap());
    REQUIRE(ra.ok);
    CHECK(s.h.close_session(a, &why));
    CHECK_EQ(s.h.open_sessions(), std::size_t{1});
    CHECK(s.h.view()->sessions[0].state == brt::SessionState::Retiring);
    CHECK(!s.h.close_session(a, &why));   /* repeated close */
    CHECK(has(why, "is not open"));
    const brt::Admission early = brt::HostTestAccess::reserve(s.h, b, pins(5 * GiB), s.cap());
    CHECK(!early.ok && early.code == "proc-cap");   /* a pending free is still charged */
    CHECK_EQ(s.h.retire_session(a), std::size_t{1});
    CHECK_EQ(s.h.retire_session(a), std::size_t{0});
    CHECK(s.h.view()->sessions[0].state == brt::SessionState::Closed);
    CHECK(brt::HostTestAccess::reserve(s.h, b, pins(5 * GiB), s.cap()).ok);
    CHECK(!s.h.retire(brt::Caller{a}, ra.id, &why));      /* repeated retire */
}

TEST(host_stop_abandons_what_is_left_and_repeats_safely) {
    Started s;
    std::string why;
    const brt::SessionId a = s.h.open_session(&why);   /* holds 10 */
    const brt::SessionId b = s.h.open_session(&why);   /* open, holds nothing */
    const brt::SessionId c = s.h.open_session(&why);   /* closed, retiring 5 */
    const brt::SessionId d = s.h.open_session(&why);   /* closed cleanly */
    REQUIRE(brt::HostTestAccess::reserve(s.h, a, pins(10 * GiB), s.cap()).ok);
    const brt::Admission rc = brt::HostTestAccess::reserve(s.h, c, pins(5 * GiB), s.cap());
    REQUIRE(rc.ok);
    CHECK(s.h.close_session(c, &why));
    CHECK(s.h.close_session(d, &why));
    std::size_t abandoned = 0;
    CHECK(s.h.stop(&abandoned));
    /* a and c still hold grants: abandoned. b holds and borrows nothing: closed by the stop, since
     * no later call could clear it (it was counted abandoned, for good, before). */
    CHECK_EQ(abandoned, std::size_t{2});
    CHECK_EQ(s.h.abandoned_sessions(), std::size_t{2});
    CHECK(state_of(*s.h.view(), b) == brt::SessionState::Closed);
    CHECK(s.h.state() == brt::State::Quiesced);
    CHECK_EQ(s.h.view()->totals.pins(), 15 * GiB);   /* kept: nothing showed it was released */
    const brt::Admission late = brt::HostTestAccess::reserve(s.h, a, pins(1), s.cap());
    CHECK(!late.ok && late.code == "not-running");
    CHECK_EQ(s.h.plan(a, pins(1), s.cap()).code, std::string("not-running"));
    CHECK(!s.h.realize(rz(c, rc.id, 0, brt::Kind::Pinned, 1, "pool"), &why));   /* no device work after quiesce */
    CHECK(has(why, "quiesced"));
    CHECK_EQ(s.h.open_session(&why), brt::SessionId{0});
    CHECK(s.h.stop(&abandoned));
    CHECK_EQ(abandoned, std::size_t{0});
    /* A late retire clears what it can show is released. */
    CHECK_EQ(s.h.retire_session(a), std::size_t{1});
    CHECK(s.h.retire(brt::Caller{c}, rc.id, &why));
    CHECK_EQ(s.h.abandoned_sessions(), std::size_t{0});   /* b was closed at stop, nothing held */
    CHECK_EQ(s.h.view()->totals.pins(), std::int64_t{0});
    CHECK(!s.h.close_session(b, &why));
    CHECK(has(why, "is not open"));
}

/* ------------------------------------------------------------------ loans */

TEST(loan_lends_realized_backing_without_charging_it_again) {
    brt::Ledger l;
    l.open(1);
    const brt::Admission a = l.reserve(1, load(10 * GiB, 4 * GiB), one_card(l.epoch()), 0);
    REQUIRE(a.ok);
    std::string why;
    REQUIRE(l.realize(rz(1, a.id, 0, brt::Kind::VramCommitted, 8 * GiB, "vram"), &why));
    REQUIRE(l.realize(rz(1, a.id, 0, brt::Kind::Pinned, 4 * GiB, "pool"), &why));
    const brt::Totals before = l.totals();
    brt::Capacity c = one_card(l.epoch());
    c.engine_pinned = 4 * GiB;   /* the pool is real: the live reading carries it */
    const brt::Admission p0 = l.plan(1, load(2 * GiB, 27 * GiB), c);
    const brt::Admission p1 = l.plan(1, load(2 * GiB, 27 * GiB + 1), c);
    REQUIRE(p0.ok && !p1.ok);
    const auto epoch = l.epoch(), gen = l.generation();

    /* The cache lends 6 GiB of its realized VRAM to the same session's expert slab. */
    const brt::LoanGrant g = l.lend(kv_loan(1, a.id, 1, 6 * GiB));
    REQUIRE(g.ok);
    CHECK(g.id != 0 && g.fence != 0);
    CHECK_EQ(l.epoch(), epoch);        /* no charge moved */
    CHECK(l.generation() > gen);       /* plans made before it are revalidated */
    const brt::Totals after = l.totals();
    CHECK(after.held == before.held);
    CHECK_EQ(after.pins(), before.pins());
    CHECK_EQ(after.lent[kVram], 6 * GiB);
    CHECK_EQ(after.recalling[kVram], std::int64_t{0});
    CHECK_EQ(after.loans, std::size_t{1});
    /* The same admissions on the same reading: the loan is accounted once, in the live reading. */
    c.epoch = l.epoch();
    CHECK(l.plan(1, load(2 * GiB, 27 * GiB), c).ok);
    CHECK(!l.plan(1, load(2 * GiB, 27 * GiB + 1), c).ok);

    const brt::View v = l.view();
    REQUIRE(v.loans.size() == 1);
    const brt::Loan& x = v.loans[0];
    CHECK_EQ(x.id, g.id);
    CHECK_EQ(x.owner, a.id);
    CHECK_EQ(x.owner_session, brt::SessionId{1});
    CHECK_EQ(x.borrower, brt::SessionId{1});
    CHECK_EQ(x.rank, 0);
    CHECK_EQ(x.card, 3);
    CHECK_EQ(x.generation, g.generation);
    CHECK_EQ(x.fence, g.fence);
    CHECK(x.state == brt::LoanState::Lent && !x.abandoned);
    const brt::Line* ln = line_of(v, a.id, 0);
    REQUIRE(ln);
    CHECK_EQ(ln->lent[kVram], 6 * GiB);
    CHECK_EQ(ln->realized[kVram], 8 * GiB);
    CHECK_EQ(ln->held[kVram], 2 * GiB);
    CHECK_EQ(l.lent_by(1), std::size_t{1});
    CHECK_EQ(l.borrowed_by(1), std::size_t{1});
}

TEST(loan_refuses_double_lending_unbacked_bytes_and_bad_parties) {
    brt::Ledger l;
    l.open(1);
    l.open(2);
    l.open(3);
    std::string why;
    REQUIRE(l.close(3, &why));   /* holds and borrows nothing: Closed */
    const brt::Admission a = l.reserve(1, load(10 * GiB, 2 * GiB), one_card(l.epoch()), 0);
    REQUIRE(a.ok);
    REQUIRE(l.realize(rz(1, a.id, 0, brt::Kind::VramCommitted, 8 * GiB, "vram"), &why));
    REQUIRE(l.lend(kv_loan(1, a.id, 1, 6 * GiB)).ok);
    const auto gen = l.generation();
    /* The same bytes twice: 6 of 8 are out, so 3 more is a double loan. */
    const brt::LoanGrant twice = l.lend(kv_loan(1, a.id, 2, 3 * GiB));
    CHECK(!twice.ok && twice.code == "lent-out");
    CHECK(has(twice.text, "a byte is lent once"));
    REQUIRE(l.lend(kv_loan(1, a.id, 2, 2 * GiB)).ok);
    CHECK_EQ(l.lend(kv_loan(1, a.id, 1, 1)).code, std::string("lent-out"));
    /* Granted but not real (the 2 GiB still held, the pinned pool never pinned) is not backing. */
    brt::LoanRequest held = kv_loan(1, a.id, 1, 1);
    held.kind = brt::Kind::Pinned;
    CHECK_EQ(l.lend(held).code, std::string("lent-out"));
    const auto gen2 = l.generation();
    brt::LoanRequest q = kv_loan(1, a.id, 1, 1);
    q.kind = brt::Kind::VramReserved;   /* address space is not backing */
    CHECK_EQ(l.lend(q).code, std::string("invalid"));
    q.kind = brt::Kind::Misc;
    CHECK_EQ(l.lend(q).code, std::string("invalid"));
    CHECK_EQ(l.lend(kv_loan(1, a.id, 1, 0)).code, std::string("invalid"));
    CHECK_EQ(l.lend(kv_loan(1, a.id, 1, -1)).code, std::string("invalid"));
    CHECK_EQ(l.lend(kv_loan(1, a.id, 1, 1, 5)).code, std::string("invalid"));   /* no line for rank 5 */
    CHECK_EQ(l.lend(kv_loan(1, a.id + 50, 1, 1)).code, std::string("unknown-reservation"));
    CHECK_EQ(l.lend(kv_loan(1, a.id, 77, 1)).code, std::string("unknown-session"));
    CHECK_EQ(l.lend(kv_loan(1, a.id, 3, 1)).code, std::string("session-closed"));
    /* Refusals leave no trace. */
    CHECK_EQ(l.generation(), gen2);
    CHECK(gen2 > gen);
    CHECK_EQ(l.totals().lent[kVram], 8 * GiB);
    CHECK_EQ(l.view().loans.size(), std::size_t{2});
}

TEST(loan_recall_fences_refuse_stale_callbacks_and_failed_recall_frees_nothing) {
    brt::Ledger l;
    l.open(1);
    const brt::Admission a = l.reserve(1, load(8 * GiB), one_card(l.epoch()), 0);
    REQUIRE(a.ok);
    std::string why;
    REQUIRE(l.realize(rz(1, a.id, 0, brt::Kind::VramCommitted, 8 * GiB, "vram"), &why));
    const brt::LoanGrant g = l.lend(kv_loan(1, a.id, 1, 6 * GiB));
    REQUIRE(g.ok);
    /* No recall in flight: the grant's fence completes nothing. */
    CHECK(!l.complete_recall(brt::Caller{1}, g.id, g.fence, 6 * GiB, &why));
    CHECK(has(why, "stale callback"));
    brt::RecallTicket t1;
    REQUIRE(l.begin_recall(brt::Caller{1}, g.id, &t1, &why));
    CHECK(t1.id == g.id && t1.fence != g.fence);
    CHECK(l.find_loan(g.id)->state == brt::LoanState::Recalling);
    CHECK_EQ(l.totals().recalling[kVram], 6 * GiB);
    brt::RecallTicket again;
    CHECK(!l.begin_recall(brt::Caller{1}, g.id, &again, &why));     /* one recall at a time */
    CHECK(has(why, "already recalling"));
    CHECK(!l.complete_recall(brt::Caller{1}, g.id, g.fence, 6 * GiB, &why));   /* the old fence */
    CHECK(!l.complete_recall(brt::Caller{1}, g.id, 0, 6 * GiB, &why));
    CHECK(!l.complete_recall(brt::Caller{1}, g.id, t1.fence, 6 * GiB + 1, &why));
    CHECK(!l.complete_recall(brt::Caller{1}, g.id, t1.fence, -1, &why));
    CHECK(l.find_loan(g.id)->state == brt::LoanState::Recalling);   /* refusals changed nothing */

    /* The recall failed (the slab could not drain): nothing returned, nothing freed. */
    const auto epoch = l.epoch();
    CHECK(l.complete_recall(brt::Caller{1}, g.id, t1.fence, 0, &why));
    REQUIRE(l.find_loan(g.id));
    CHECK(l.find_loan(g.id)->state == brt::LoanState::Lent);
    CHECK_EQ(l.find_loan(g.id)->bytes, 6 * GiB);
    CHECK_EQ(l.totals().lent[kVram], 6 * GiB);
    CHECK_EQ(l.epoch(), epoch);
    CHECK(!l.retire(brt::Caller{1}, a.id, &why));
    CHECK(has(why, "still lends"));
    CHECK(!l.complete_recall(brt::Caller{1}, g.id, t1.fence, 0, &why));   /* a repeated callback */

    /* Retried: a short recall (a donor stayed) returns part; the old ticket is stale. */
    brt::RecallTicket t2;
    REQUIRE(l.begin_recall(brt::Caller{1}, g.id, &t2, &why));
    CHECK(t2.fence != t1.fence);
    CHECK(!l.complete_recall(brt::Caller{1}, g.id, t1.fence, 6 * GiB, &why));
    CHECK(l.complete_recall(brt::Caller{1}, g.id, t2.fence, 2 * GiB, &why));
    CHECK_EQ(l.find_loan(g.id)->bytes, 4 * GiB);
    CHECK_EQ(line_of(l.view(), a.id, 0)->lent[kVram], 4 * GiB);
    /* The 2 GiB that came back can be lent again; the 4 still out cannot. */
    CHECK_EQ(l.lend(kv_loan(1, a.id, 1, 4 * GiB + 1)).code, std::string("lent-out"));
    const brt::LoanGrant g2 = l.lend(kv_loan(1, a.id, 1, 4 * GiB));
    REQUIRE(g2.ok);
    CHECK(g2.id != g.id);   /* ids are never reused */

    brt::RecallTicket t3;
    REQUIRE(l.begin_recall(brt::Caller{1}, g.id, &t3, &why));
    CHECK(l.complete_recall(brt::Caller{1}, g.id, t3.fence, 4 * GiB, &why));
    CHECK(l.find_loan(g.id) == nullptr);
    CHECK(!l.complete_recall(brt::Caller{1}, g.id, t3.fence, 0, &why));   /* late duplicate of the last callback */
    CHECK(has(why, "not outstanding"));
    CHECK(!l.begin_recall(brt::Caller{1}, g.id, &t3, &why));
    CHECK(!l.retire(brt::Caller{1}, a.id, &why));                          /* g2 is still out */
    std::vector<brt::RecallTicket> all;
    CHECK_EQ(l.begin_recall_owner(brt::Caller{1}, a.id, &all, &why), std::size_t{1});
    REQUIRE(all.size() == 1);
    CHECK(l.complete_recall(brt::Caller{1}, all[0].id, all[0].fence, 4 * GiB, &why));
    CHECK_EQ(l.totals().loans, std::size_t{0});
    CHECK_EQ(line_of(l.view(), a.id, 0)->lent[kVram], std::int64_t{0});
    CHECK(l.retire(brt::Caller{1}, a.id, &why));
}

TEST(loan_owner_close_and_rollback_keep_lent_backing_until_every_rank_returns) {
    brt::Ledger l;
    l.open(1);
    brt::Request tp2;
    tp2.what = "tp2 load";
    for (int rank : {0, 1}) {
        brt::RankNeed n;
        n.rank = rank;
        n.card = rank ? 9 : 3;
        n.vram_committed = 10 * GiB;
        n.pinned = 2 * GiB;
        tp2.ranks.push_back(n);
    }
    const brt::Admission a = l.reserve(1, tp2, one_card(l.epoch()), 0);
    REQUIRE(a.ok);
    std::string why;
    REQUIRE(l.realize(rz(1, a.id, 0, brt::Kind::VramCommitted, 10 * GiB, "vram"), &why));
    REQUIRE(l.realize(rz(1, a.id, 1, brt::Kind::VramCommitted, 10 * GiB, "vram"), &why));
    const brt::LoanGrant k0 = l.lend(kv_loan(1, a.id, 1, 3 * GiB, 0));
    const brt::LoanGrant k1 = l.lend(kv_loan(1, a.id, 1, 3 * GiB, 1));
    REQUIRE(k0.ok && k1.ok);
    CHECK_EQ(l.find_loan(k1.id)->card, 9);
    /* The pinned pool fails on rank 1: roll back. The unpinned grant goes, the lent VRAM stays. */
    CHECK(l.rollback(brt::Caller{1}, a.id, &why));
    CHECK(l.find(a.id)->state == brt::ResState::Retiring);
    CHECK_EQ(l.totals().pins(), std::int64_t{0});
    CHECK_EQ(l.totals().lent[kVram], 6 * GiB);
    CHECK_EQ(l.lend(kv_loan(1, a.id, 1, 1, 0)).code, std::string("not-held"));   /* no new loan */
    CHECK(!l.retire(brt::Caller{1}, a.id, &why));
    CHECK(has(why, "still lends 2"));
    /* The owner's close is accepted once; the session stays Retiring while it lends. */
    CHECK(l.close(1, &why));
    CHECK(!l.close(1, &why));
    CHECK(l.session(1)->state == brt::SessionState::Retiring);
    CHECK_EQ(l.retire_session(1), std::size_t{0});
    /* Fence both ranks at once, then one recall fails: the other rank's return frees nothing yet. */
    std::vector<brt::RecallTicket> fenced;
    CHECK_EQ(l.begin_recall_owner(brt::Caller{1}, a.id, &fenced, &why), std::size_t{2});
    CHECK_EQ(l.begin_recall_owner(brt::Caller{1}, a.id, &fenced, &why), std::size_t{0});   /* repeated: none Lent */
    REQUIRE(fenced.size() == 2);
    CHECK(l.complete_recall(brt::Caller{1}, fenced[0].id, fenced[0].fence, 3 * GiB, &why));
    CHECK(l.complete_recall(brt::Caller{1}, fenced[1].id, fenced[1].fence, 0, &why));
    CHECK(!l.retire(brt::Caller{1}, a.id, &why));
    CHECK(l.session(1)->state == brt::SessionState::Retiring);
    std::vector<brt::RecallTicket> retry;
    CHECK_EQ(l.begin_recall_owner(brt::Caller{1}, a.id, &retry, &why), std::size_t{1});
    CHECK(l.complete_recall(brt::Caller{1}, retry[0].id, retry[0].fence, 3 * GiB, &why));
    CHECK_EQ(l.retire_session(1), std::size_t{1});
    CHECK(l.session(1)->state == brt::SessionState::Closed);
    CHECK(l.view().loans.empty());
}

TEST(loan_borrower_session_retires_only_after_its_loans_return) {
    brt::Ledger l;
    l.open(1);   /* owns the backing */
    l.open(2);   /* borrows it, holds nothing of its own */
    const brt::Admission a = l.reserve(1, load(6 * GiB), one_card(l.epoch()), 0);
    REQUIRE(a.ok);
    std::string why;
    REQUIRE(l.realize(rz(1, a.id, 0, brt::Kind::VramCommitted, 6 * GiB, "vram"), &why));
    brt::LoanRequest q = kv_loan(1, a.id, 2, 4 * GiB);
    q.source = brt::LoanSource::Fleet;
    const brt::LoanGrant g = l.lend(q);
    REQUIRE(g.ok);
    CHECK(l.find_loan(g.id)->source == brt::LoanSource::Fleet);
    CHECK(l.close(2, &why));
    CHECK(l.session(2)->state == brt::SessionState::Retiring);   /* it still reads the bytes */
    CHECK_EQ(l.count(brt::SessionState::Retiring), std::size_t{1});
    CHECK_EQ(l.lend(kv_loan(1, a.id, 2, 1)).code, std::string("session-closed"));
    brt::RecallTicket t;
    REQUIRE(l.begin_recall(brt::Caller{1}, g.id, &t, &why));
    CHECK(l.complete_recall(brt::Caller{2}, g.id, t.fence, 4 * GiB, &why));
    CHECK(l.session(2)->state == brt::SessionState::Closed);
    CHECK(l.session(1)->state == brt::SessionState::Open);
    CHECK(l.retire(brt::Caller{1}, a.id, &why));
}

TEST(host_loans_after_stop_are_recalled_and_cleared_only_by_a_late_completion) {
    Started s;
    std::string why;
    const brt::SessionId a = s.h.open_session(&why);
    const brt::Admission ra = brt::HostTestAccess::reserve(s.h, a, load(10 * GiB), s.cap());
    REQUIRE(ra.ok);
    REQUIRE(s.h.realize(rz(a, ra.id, 0, brt::Kind::VramCommitted, 10 * GiB, "vram"), &why));
    const brt::LoanGrant lent = s.h.lend(kv_loan(a, ra.id, a, 4 * GiB));
    const brt::LoanGrant flying = s.h.lend(kv_loan(a, ra.id, a, 3 * GiB));
    REQUIRE(lent.ok && flying.ok);
    brt::RecallTicket inflight;
    REQUIRE(s.h.begin_recall(brt::Caller{a}, flying.id, &inflight, &why));   /* in flight when the stop comes */

    std::size_t abandoned = 0;
    CHECK(s.h.stop(&abandoned));
    CHECK_EQ(abandoned, std::size_t{1});
    const auto v = s.h.view();
    REQUIRE(v->loans.size() == 2);
    brt::Fence stop_fence = 0;
    for (const auto& x : v->loans) {
        CHECK(x.abandoned);
        CHECK(x.state == brt::LoanState::Recalling);
        if (x.id == lent.id) stop_fence = x.fence;
        if (x.id == flying.id) {
            CHECK_EQ(x.fence, inflight.fence);   /* its recall may still land */
        }
    }
    CHECK(stop_fence != 0 && stop_fence != lent.fence);
    CHECK_EQ(v->totals.lent[kVram], 7 * GiB);
    CHECK_EQ(v->totals.held[kVram], std::int64_t{0});

    /* Nothing new after the stop, and a repeated stop changes nothing. */
    const brt::LoanGrant late = s.h.lend(kv_loan(a, ra.id, a, 1));
    CHECK(!late.ok && late.code == "not-running");
    brt::RecallTicket t;
    CHECK(!s.h.begin_recall(brt::Caller{a}, lent.id, &t, &why));
    CHECK(has(why, "quiesced"));
    std::vector<brt::RecallTicket> none;
    CHECK_EQ(s.h.begin_recall_owner(brt::Caller{a}, ra.id, &none), std::size_t{0});
    CHECK(s.h.stop(&abandoned));
    CHECK_EQ(abandoned, std::size_t{0});
    CHECK_EQ(s.h.view()->loans[0].fence, v->loans[0].fence);
    CHECK(!s.h.retire(brt::Caller{a}, ra.id, &why));                       /* still borrowed */

    /* Late completions: a stale fence is refused; a short one keeps the stop's recall owed. */
    CHECK(!s.h.complete_recall(brt::Caller{a}, lent.id, lent.fence, 4 * GiB, &why));
    CHECK(s.h.complete_recall(brt::Caller{a}, lent.id, stop_fence, 1 * GiB, &why));
    const brt::Loan* still = nullptr;
    const auto v2 = s.h.view();
    for (const auto& x : v2->loans)
        if (x.id == lent.id) still = &x;
    REQUIRE(still);
    REQUIRE(still->state == brt::LoanState::Recalling && still->fence != stop_fence);
    CHECK_EQ(still->bytes, 3 * GiB);
    CHECK(!s.h.complete_recall(brt::Caller{a}, lent.id, stop_fence, 1 * GiB, &why));
    CHECK_EQ(s.h.view()->generation, v2->generation);
    CHECK(s.h.complete_recall(brt::Caller{a}, lent.id, still->fence, 0, &why));
    CHECK(!s.h.complete_recall(brt::Caller{a}, lent.id, still->fence, 0, &why));
    CHECK(!s.h.complete_recall(brt::Caller{a}, lent.id, still->fence, 3 * GiB, &why));
    CHECK(!s.h.retire(brt::Caller{a}, ra.id, &why));
    const auto v3 = s.h.view();
    brt::Fence remaining = 0;
    for (const auto& x : v3->loans) {
        if (x.id != lent.id) continue;
        CHECK_EQ(x.bytes, 3 * GiB);
        remaining = x.fence;
    }
    REQUIRE(remaining != 0 && remaining != still->fence && remaining != stop_fence);
    CHECK(s.h.complete_recall(brt::Caller{a}, lent.id, remaining, 3 * GiB, &why));
    CHECK(s.h.complete_recall(brt::Caller{a}, flying.id, inflight.fence, 3 * GiB, &why));
    CHECK(!s.h.complete_recall(brt::Caller{a}, flying.id, inflight.fence, 3 * GiB, &why));   /* repeated */
    CHECK(s.h.view()->loans.empty());
    CHECK(s.h.retire(brt::Caller{a}, ra.id, &why));
    CHECK_EQ(s.h.abandoned_sessions(), std::size_t{0});
    CHECK_EQ(s.h.view()->totals.lent[kVram], std::int64_t{0});
}

TEST(host_concurrent_lends_never_lend_a_byte_twice) {
    Started s;
    std::string why;
    const brt::SessionId a = s.h.open_session(&why);
    const brt::Admission ra = brt::HostTestAccess::reserve(s.h, a, load(10 * GiB), s.cap());
    REQUIRE(ra.ok);
    REQUIRE(s.h.realize(rz(a, ra.id, 0, brt::Kind::VramCommitted, 10 * GiB, "vram"), &why));
    constexpr int kThreads = 8;
    std::atomic<int> granted{0}, refused{0};
    std::vector<brt::LoanId> ids(kThreads, 0);
    std::vector<std::thread> threads;
    for (int i = 0; i < kThreads; ++i)
        threads.emplace_back([&, i] {
            const brt::LoanGrant g = s.h.lend(kv_loan(a, ra.id, a, 2 * GiB));
            if (g.ok) { ids[i] = g.id; ++granted; }
            else if (g.code == "lent-out") ++refused;
        });
    for (auto& t : threads) t.join();
    CHECK_EQ(granted.load(), 5);   /* 5 x 2 GiB of 10 */
    CHECK_EQ(refused.load(), 3);
    const auto v = s.h.view();
    CHECK_EQ(v->totals.lent[kVram], 10 * GiB);
    CHECK_EQ(line_of(*v, ra.id, 0)->lent[kVram], 10 * GiB);
    std::set<brt::LoanId> distinct;
    for (auto id : ids)
        if (id) distinct.insert(id);
    CHECK_EQ(distinct.size(), std::size_t{5});
    /* Concurrent recalls of the same loan: exactly one starts. */
    const brt::LoanId first = *distinct.begin();
    std::atomic<int> started{0};
    std::vector<brt::RecallTicket> tickets(kThreads);
    threads.clear();
    for (int i = 0; i < kThreads; ++i)
        threads.emplace_back([&, i] {
            if (s.h.begin_recall(brt::Caller{a}, first, &tickets[i])) ++started;
        });
    for (auto& t : threads) t.join();
    CHECK_EQ(started.load(), 1);
}

/* ------------------------------------------------------------------ live admission */

/* The device binding's reads, faked. By default: the one-card machine, no live pins, outside a
 * process-per-card job, cards 3 and 9 with 31 GiB committable; each reading is stamped with the
 * ticket it was asked for and answers only the asked cards. */
struct FakeSource final : brt::LiveSource {
    hb::Snapshot machine = one_card(0).machine;
    hb::Bytes engine = hb::Bytes::known(0), lib = hb::Bytes::known(0), job = hb::Bytes::unbounded();
    brt::PoolBacking pool_backing = brt::PoolBacking::Unknown;   /* as the binding reads VMem */
    std::vector<brt::CardRoom> cards = {{3, hb::Bytes::known(31 * GiB)}, {9, hb::Bytes::known(31 * GiB)}};
    bool verbatim_cards = false;     /* return `cards` as they stand, not only the asked ones */
    bool leave_pins_unset = false;   /* a source that fills no pin figure: both stay Unknown */
    bool replay = false;             /* stamp every reading with the first capture's ticket */
    std::string fail, throw_at;      /* the reading that fails, or throws */
    std::function<void()> during;    /* once, inside a capture: after the machine, before the pins */

    std::atomic<int> machine_reads{0}, pin_reads{0}, job_reads{0}, card_reads{0};
    std::mutex mu;
    std::vector<brt::CaptureAsk> asks;   /* guarded by mu */
    brt::CaptureTicket first;            /* guarded by mu */

    int reads() const { return machine_reads + pin_reads + job_reads + card_reads; }
    brt::CaptureTicket stamp(const brt::CaptureAsk& a) {
        std::lock_guard<std::mutex> g(mu);
        if (!first.id) first = a.ticket;
        return replay ? first : a.ticket;
    }
    bool step(const std::string& name, std::string* why) {
        if (throw_at == name) throw std::runtime_error(name + " probe crashed");
        if (fail == name) {
            *why = name + " probe returned an error";
            return false;
        }
        return true;
    }
    bool read_machine(const brt::CaptureAsk& a, brt::LiveMachine* out, std::string* why) override {
        ++machine_reads;
        {
            std::lock_guard<std::mutex> g(mu);
            asks.push_back(a);
        }
        if (!step("machine", why)) return false;
        out->ticket = stamp(a);
        out->machine = machine;
        out->pool_backing = pool_backing;
        return true;
    }
    bool read_pins(const brt::CaptureAsk& a, brt::LivePins* out, std::string* why) override {
        ++pin_reads;
        if (during) {
            const auto f = std::move(during);
            during = nullptr;
            f();   /* the host's lock is not held here: this may call back into the host */
        }
        if (!step("pins", why)) return false;
        out->ticket = stamp(a);
        if (!leave_pins_unset) {
            out->engine = engine;
            out->lib = lib;
        }
        return true;
    }
    bool read_job_room(const brt::CaptureAsk& a, brt::LiveJobRoom* out, std::string* why) override {
        ++job_reads;
        if (!step("job-room", why)) return false;
        out->ticket = stamp(a);
        out->room = job;
        return true;
    }
    bool read_cards(const brt::CaptureAsk& a, brt::LiveCards* out, std::string* why) override {
        ++card_reads;
        if (!step("cards", why)) return false;
        out->ticket = stamp(a);
        for (const auto& c : cards)
            if (verbatim_cards || std::find(a.cards.begin(), a.cards.end(), c.card) != a.cards.end())
                out->cards.push_back(c);
        return true;
    }
};

/* A refusal grants nothing: no reservation, no held byte, no new generation. */
void check_no_trace(const brt::View& before, const brt::View& after) {
    CHECK_EQ(after.generation, before.generation);
    CHECK_EQ(after.reservations.size(), before.reservations.size());
    CHECK_EQ(after.totals.pins(), before.totals.pins());
    for (std::size_t k = 0; k < brt::kKinds; ++k) CHECK_EQ(after.totals.held[k], before.totals.held[k]);
}

TEST(live_success_binds_one_new_capture_to_one_reservation_and_keeps_optional_readings) {
    Started s;
    std::string why;
    const brt::SessionId a = s.h.open_session(&why);
    FakeSource src;
    src.machine.taken_ns = 123456789;
    src.machine.process_commit = 7 * GiB;
    src.machine.job_object = hb::Bytes::known(200 * GiB);
    src.machine.pin_override = 20 * GiB;   /* lowers the cap: 20 GiB, 19 after staging */
    src.machine.budget_from_formula = true;
    src.lib = hb::Bytes::known(512ll << 20);
    const std::uint64_t epoch = s.h.live_epoch();

    const brt::LiveAdmission r = s.h.admit_live(a, load(10 * GiB, 5 * GiB), src);
    REQUIRE(r.admission.ok);
    CHECK(r.captured && r.reading.empty());
    CHECK(r.admission.id != 0);
    CHECK_EQ(r.ticket.id, std::uint64_t{1});
    CHECK_EQ(r.ticket.epoch, epoch);
    CHECK_EQ(r.capacity.epoch, epoch);
    CHECK_EQ(src.machine_reads.load() + src.pin_reads.load() + src.job_reads.load() + src.card_reads.load(), 4);
    REQUIRE(src.asks.size() == 1);
    CHECK(src.asks[0].ticket == r.ticket);
    CHECK(src.asks[0].cards == std::vector<int>{3});   /* only the card the request commits VRAM on */
    /* The capture as read, optional fields included: nothing normalized, nothing guessed. */
    CHECK_EQ(r.capacity.machine.taken_ns, std::uint64_t{123456789});
    CHECK_EQ(r.capacity.machine.process_commit, 7 * GiB);
    CHECK(r.capacity.machine.job_object == hb::Bytes::known(200 * GiB));
    CHECK(r.capacity.machine.commit_avail == hb::Bytes::unbounded());
    CHECK_EQ(r.capacity.machine.pin_override, 20 * GiB);
    CHECK(r.capacity.machine.budget_from_formula);
    CHECK(r.capacity.job_pin_room == hb::Bytes::unbounded());   /* outside a job: not Unknown, not 0 */
    CHECK_EQ(r.capacity.lib_pinned, std::int64_t{512} << 20);
    REQUIRE(r.capacity.cards.size() == 1);
    CHECK_EQ(r.capacity.cards[0].card, 3);
    CHECK(r.capacity.cards[0].vram_free == hb::Bytes::known(31 * GiB));
    CHECK(r.admission.unverified_cards.empty());
    /* One grant, charged once. */
    const auto v = s.h.view();
    CHECK_EQ(v->reservations.size(), std::size_t{1});
    CHECK_EQ(v->totals.pins(), 5 * GiB);
    CHECK_EQ(v->totals.held[kVram], 10 * GiB);
    /* The cap the override set is the one decided on: 19 GiB less 5 held less the library's 0.5. */
    const brt::LiveAdmission over = s.h.admit_live(a, pins(14 * GiB), src);
    CHECK(!over.admission.ok && over.admission.code == "pin-override");
    CHECK(over.captured);
    /* Every call is a new capture: a new ticket, the same epoch while nothing became real. */
    const brt::LiveAdmission next = s.h.admit_live(a, pins(13 * GiB), src);
    CHECK(next.admission.ok);
    CHECK_EQ(next.ticket.id, std::uint64_t{3});
    CHECK_EQ(next.ticket.epoch, epoch);
    CHECK(src.asks[2].cards.empty());   /* no VRAM committed: no card is read */
    CHECK_EQ(src.card_reads.load(), 1);
    /* The plan generation is revalidated on the capture, as the snapshot grant does. */
    const auto planned = s.h.view();
    REQUIRE(brt::HostTestAccess::reserve(s.h, a, pins(1), s.cap()).ok);
    const brt::LiveAdmission re = s.h.admit_live(a, pins(1), src, planned->generation);
    CHECK(re.admission.ok && re.admission.revalidated);
}

TEST(live_read_failures_and_unknown_readings_refuse_and_grant_nothing) {
    Started s;
    std::string why;
    const brt::SessionId a = s.h.open_session(&why);
    FakeSource held_src;
    REQUIRE(s.h.admit_live(a, pins(4 * GiB), held_src).admission.ok);   /* something already held */
    const auto before = s.h.view();

    struct Case { const char* fail; const char* throws; const char* code; const char* reading; int reads; };
    const Case cases[] = {
        {"machine", "", "capture-failed", "machine", 1},
        {"pins", "", "capture-failed", "pins", 2},
        {"job-room", "", "capture-failed", "job-room", 3},
        {"cards", "", "capture-failed", "cards", 4},
        {"", "machine", "capture-failed", "machine", 1},
        {"", "pins", "capture-failed", "pins", 2},
        {"", "cards", "capture-failed", "cards", 4},
    };
    for (const auto& c : cases) {
        FakeSource src;
        src.fail = c.fail;
        src.throw_at = c.throws;
        const brt::LiveAdmission r = s.h.admit_live(a, load(8 * GiB, 1 * GiB), src);
        CHECK(!r.admission.ok && !r.captured);
        CHECK_EQ(r.admission.code, std::string(c.code));
        CHECK_EQ(r.reading, std::string(c.reading));
        CHECK_EQ(src.reads(), c.reads);   /* the first failure ends the capture */
        CHECK(has(r.admission.text, *c.throws ? "threw" : "failed"));
        CHECK(r.admission.id == 0);
    }

    /* Mandatory pins that are not a known figure: never read as 0. */
    {
        FakeSource src;
        src.leave_pins_unset = true;
        const brt::LiveAdmission r = s.h.admit_live(a, pins(1), src);
        CHECK(!r.admission.ok && r.admission.code == "unknown-pins" && r.reading == "pins");
    }
    {
        FakeSource src;
        src.engine = hb::Bytes::unknown();
        CHECK_EQ(s.h.admit_live(a, pins(1), src).admission.code, std::string("unknown-pins"));
        src.engine = hb::Bytes::unbounded();
        CHECK_EQ(s.h.admit_live(a, pins(1), src).admission.code, std::string("unknown-pins"));
        src.engine = hb::Bytes{hb::State::Known, -1};
        CHECK_EQ(s.h.admit_live(a, pins(1), src).admission.code, std::string("unknown-pins"));
        src.engine = hb::Bytes::known(0);
        src.lib = hb::Bytes::unknown();
        const brt::LiveAdmission r = s.h.admit_live(a, pins(1), src);
        CHECK(r.admission.code == "unknown-pins" && has(r.admission.text, "library"));
    }
    /* Unknown host readings keep the ledger's own refusals. */
    {
        FakeSource src;
        src.machine.ram_avail = hb::Bytes::unknown();
        CHECK_EQ(s.h.admit_live(a, pins(1 * GiB), src).admission.code, std::string("unknown-ram"));
        src.machine = one_card(0).machine;
        src.machine.shared_budget = hb::Bytes::unknown();
        CHECK_EQ(s.h.admit_live(a, pins(1 * GiB), src).admission.code, std::string("unknown-budget"));
        src.machine = hb::Snapshot{};   /* a source that filled nothing in */
        CHECK(!s.h.admit_live(a, pins(1 * GiB), src).admission.ok);
    }
    /* A job's room: unread refuses; malformed refuses. */
    {
        FakeSource src;
        src.job = hb::Bytes::unknown();
        CHECK_EQ(s.h.admit_live(a, pins(1), src).admission.code, std::string("job-limit"));
        src.job = hb::Bytes{hb::State::Known, -1};
        const brt::LiveAdmission r = s.h.admit_live(a, pins(1), src);
        CHECK(r.admission.code == "capture-failed" && r.reading == "job-room");
        src.job = hb::Bytes::known(3 * GiB);
        CHECK_EQ(s.h.admit_live(a, pins(4 * GiB), src).admission.code, std::string("job-limit"));
    }
    /* VRAM on no identified card is refused before anything is read. */
    {
        FakeSource src;
        const brt::LiveAdmission r = s.h.admit_live(a, load(1 * GiB, 0, 0, -1), src);
        CHECK(!r.admission.ok && r.admission.code == "invalid" && r.ticket.id == 0);
        CHECK_EQ(src.reads(), 0);
    }
    check_no_trace(*before, *s.h.view());
    /* The host still admits once the reading is whole again. */
    FakeSource good;
    CHECK(s.h.admit_live(a, pins(1 * GiB), good).admission.ok);
}

TEST(live_cached_or_replayed_readings_are_refused_never_admitted_on) {
    Started s;
    std::string why;
    const brt::SessionId a = s.h.open_session(&why);
    FakeSource src;
    const brt::LiveAdmission first = s.h.admit_live(a, load(10 * GiB, 10 * GiB), src);
    REQUIRE(first.admission.ok);
    const auto before = s.h.view();

    /* A source that answers from its first capture: every reading carries the old ticket. */
    src.replay = true;
    const brt::LiveAdmission r = s.h.admit_live(a, pins(1), src);
    CHECK(!r.admission.ok && r.admission.code == "capture-mismatch" && r.reading == "machine");
    CHECK(has(r.admission.text, "cached"));
    CHECK(!r.captured);
    src.replay = false;

    /* A cached plan reading still says it fits; the live capture says it does not. */
    src.engine = hb::Bytes::known(15 * GiB);   /* pinned since, outside this ledger (a library's own) */
    const brt::Admission planned = s.h.plan(a, pins(8 * GiB), first.capacity);
    CHECK(planned.ok);   /* 31 - 10 held: 21 GiB on the old reading */
    const brt::LiveAdmission live = s.h.admit_live(a, pins(8 * GiB), src);
    CHECK(!live.admission.ok && live.admission.code == "proc-cap");   /* 31 - 15 - 10: 6 GiB */
    CHECK(live.captured);
    CHECK_EQ(live.capacity.engine_pinned, 15 * GiB);
    check_no_trace(*before, *s.h.view());
    CHECK(s.h.admit_live(a, pins(6 * GiB), src).admission.ok);   /* exactly what is left */
}

TEST(live_stale_capture_is_refused_and_a_fresh_retry_admits_with_each_byte_charged_once) {
    Started s;
    std::string why;
    const brt::SessionId a = s.h.open_session(&why), b = s.h.open_session(&why);
    FakeSource src;
    const brt::LiveAdmission ra = s.h.admit_live(a, pins(20 * GiB), src);
    REQUIRE(ra.admission.ok);

    /* While b's capture is read, a's 20 GiB become real: on another thread in the engine, here
     * from inside the source, which proves the capture is read without the host's lock. */
    std::uint64_t seen_epoch = 0;
    src.during = [&] {
        seen_epoch = s.h.live_epoch();
        CHECK(s.h.realize(rz(a, ra.admission.id, 0, brt::Kind::Pinned, 20 * GiB, "pool"), &why));
        src.engine = hb::Bytes::known(20 * GiB);   /* the native ledger now holds them */
    };
    const auto before = s.h.view();
    const brt::LiveAdmission stale = s.h.admit_live(b, pins(11 * GiB), src);
    CHECK_EQ(seen_epoch, stale.ticket.epoch);   /* the epoch was taken before the reading */
    CHECK(!stale.admission.ok && stale.admission.code == "stale-capacity");
    CHECK(stale.captured);   /* whole, but older than the ledger */
    CHECK(has(stale.admission.text, "capture again"));
    {
        const auto after = s.h.view();
        CHECK_EQ(after->reservations.size(), before->reservations.size());   /* b holds nothing */
        CHECK_EQ(after->totals.pins(), std::int64_t{0});                     /* a's left the ledger */
        CHECK(after->epoch > stale.ticket.epoch);
    }

    /* A fresh retry captures anew and sees a's pins live, not held: 31 - 20 leaves 11. */
    const brt::LiveAdmission fresh = s.h.admit_live(b, pins(11 * GiB), src);
    REQUIRE(fresh.admission.ok);
    CHECK(fresh.ticket.id > stale.ticket.id);
    CHECK_EQ(fresh.ticket.epoch, s.h.live_epoch());
    CHECK_EQ(fresh.capacity.engine_pinned, 20 * GiB);
    CHECK_EQ(s.h.view()->totals.pins(), 11 * GiB);
    /* Counted once: nothing more fits. Had the 20 been counted twice the retry would have been
     * refused; had they been counted nowhere this would be admitted. */
    const brt::LiveAdmission none = s.h.admit_live(b, pins(1), src);
    CHECK(!none.admission.ok && none.admission.code == "proc-cap");
    /* And the reverse: b's 11 become real and the source carries them; still exactly full. */
    REQUIRE(s.h.realize(rz(b, fresh.admission.id, 0, brt::Kind::Pinned, 11 * GiB, "pool"), &why));
    src.engine = hb::Bytes::known(31 * GiB);
    CHECK_EQ(s.h.admit_live(b, pins(1), src).admission.code, std::string("proc-cap"));
    src.engine = hb::Bytes::known(20 * GiB);   /* b's 11 freed and retired: the next capture sees the room */
    REQUIRE(s.h.retire(brt::Caller{b}, fresh.admission.id, &why));
    CHECK(s.h.admit_live(b, pins(11 * GiB), src).admission.ok);
}

TEST(live_source_reusing_the_input_cannot_change_the_grant_or_evade_a_refusal) {
    Started s;
    std::string why;
    const brt::SessionId id = s.h.open_session(&why);
    FakeSource src;
    brt::Request request = pins(32 * GiB);
    const auto before = s.h.view();
    src.during = [&] { request = pins(1); };
    const auto refused = s.h.admit_live(id, request, src);
    CHECK_EQ(request.ranks.front().pinned, std::int64_t{1});
    CHECK(!refused.admission.ok && refused.admission.code == "proc-cap");
    CHECK_EQ(s.h.view()->generation, before->generation);
    CHECK_EQ(s.h.view()->reservations.size(), before->reservations.size());
    CHECK_EQ(s.h.view()->totals.pins(), std::int64_t{0});

    request = pins(4 * GiB);
    src.during = [&] { request = pins(2 * GiB); };
    const auto granted = s.h.admit_live(id, request, src);
    REQUIRE(granted.admission.ok);
    CHECK_EQ(request.ranks.front().pinned, 2 * GiB);
    CHECK_EQ(s.h.view()->totals.pins(), 4 * GiB);
    CHECK_EQ(s.h.view()->reservations.size(), before->reservations.size() + 1);
}

TEST(live_stop_or_close_during_capture_refuses_and_leaks_no_grant) {
    {
        Started s;
        std::string why;
        const brt::SessionId a = s.h.open_session(&why);
        FakeSource src;
        REQUIRE(s.h.admit_live(a, pins(5 * GiB), src).admission.ok);
        const auto before = s.h.view();
        std::size_t abandoned = 0;
        src.during = [&] { CHECK(s.h.stop(&abandoned)); };
        const brt::LiveAdmission r = s.h.admit_live(a, pins(1 * GiB), src);
        CHECK(!r.admission.ok && r.admission.code == "not-running");
        CHECK(has(r.admission.text, "during capture"));
        CHECK(r.admission.id == 0);
        CHECK_EQ(abandoned, std::size_t{1});
        const auto after = s.h.view();
        CHECK_EQ(after->reservations.size(), before->reservations.size());
        CHECK_EQ(after->totals.pins(), 5 * GiB);   /* only what was held before, now abandoned */
        /* Once stopped, nothing is read at all. */
        const int reads = src.reads();
        const brt::LiveAdmission late = s.h.admit_live(a, pins(1), src);
        CHECK(!late.admission.ok && late.admission.code == "not-running" && late.ticket.id == 0);
        CHECK_EQ(src.reads(), reads);
    }
    {
        Started s;
        std::string why;
        const brt::SessionId a = s.h.open_session(&why);
        FakeSource src;
        const auto before = s.h.view();
        src.during = [&] { CHECK(s.h.close_session(a, &why)); };
        const brt::LiveAdmission r = s.h.admit_live(a, pins(1 * GiB), src);
        CHECK(!r.admission.ok && r.admission.code == "session-closed");
        CHECK(r.captured);
        CHECK_EQ(s.h.view()->reservations.size(), before->reservations.size());
        CHECK(s.h.view()->sessions[0].state == brt::SessionState::Closed);   /* nothing to retire */
        /* A closed or unknown session is refused before anything is read. */
        const int reads = src.reads();
        CHECK_EQ(s.h.admit_live(a, pins(1), src).admission.code, std::string("session-closed"));
        CHECK_EQ(s.h.admit_live(99, pins(1), src).admission.code, std::string("unknown-session"));
        CHECK_EQ(src.reads(), reads);
    }
}

TEST(live_card_and_pin_changes_between_captures_are_decided_on_the_new_reading) {
    Started s;
    std::string why;
    const brt::SessionId a = s.h.open_session(&why);
    FakeSource src;
    const brt::LiveAdmission r1 = s.h.admit_live(a, load(20 * GiB), src);
    REQUIRE(r1.admission.ok);
    REQUIRE(s.h.realize(rz(a, r1.admission.id, 0, brt::Kind::VramCommitted, 20 * GiB, "vram"), &why));
    src.cards[0].vram_free = hb::Bytes::known(11 * GiB);   /* the card now shows them used */
    const auto before = s.h.view();

    /* VRAM, live. */
    CHECK_EQ(s.h.admit_live(a, load(12 * GiB), src).admission.code, std::string("vram"));
    src.cards[0].vram_free = hb::Bytes::known(5 * GiB);    /* another process took some */
    CHECK_EQ(s.h.admit_live(a, load(10 * GiB), src).admission.code, std::string("vram"));
    /* Card answers that do not match the ask: missing, repeated, not asked, unknown. */
    src.verbatim_cards = true;
    src.cards = {{9, hb::Bytes::known(31 * GiB)}};
    brt::LiveAdmission m = s.h.admit_live(a, load(1 * GiB), src);
    CHECK(m.admission.code == "partial-capture" && m.reading == "cards" && has(m.admission.text, "pci-bus:3"));
    src.cards = {{3, hb::Bytes::known(31 * GiB)}, {3, hb::Bytes::known(31 * GiB)}};
    CHECK_EQ(s.h.admit_live(a, load(1 * GiB), src).admission.code, std::string("partial-capture"));
    src.cards = {{3, hb::Bytes::known(31 * GiB)}, {9, hb::Bytes::known(31 * GiB)}};
    m = s.h.admit_live(a, load(1 * GiB), src);
    CHECK(m.admission.code == "partial-capture" && has(m.admission.text, "not asked"));
    src.cards = {{3, hb::Bytes::unknown()}};
    m = s.h.admit_live(a, load(1 * GiB), src);
    CHECK(m.admission.code == "unknown-vram" && !m.captured);
    src.cards = {{3, hb::Bytes::unbounded()}};
    CHECK_EQ(s.h.admit_live(a, load(1 * GiB), src).admission.code, std::string("unknown-vram"));
    src.cards = {{3, hb::Bytes{hb::State::Known, -1}}};
    CHECK_EQ(s.h.admit_live(a, load(1 * GiB), src).admission.code, std::string("capture-failed"));
    /* A dry plan on a hand-made Capacity keeps its rule: an unread card is reported. The grant on
     * the same Capacity (the snapshot grant) refuses it and reports it too. */
    brt::Capacity hand = s.cap();
    hand.cards[0].vram_free = hb::Bytes::unknown();
    const brt::Admission kept = s.h.plan(a, load(1 * GiB), hand);
    CHECK(kept.ok && kept.unverified_cards == std::vector<int>{3});
    const brt::Admission held = brt::HostTestAccess::reserve(s.h, a, load(1 * GiB), hand);
    CHECK(!held.ok && held.code == "unknown-vram" && held.unverified_cards == std::vector<int>{3});

    /* Pins, live: a library's pins are charged in full, the engine's as read. */
    src.verbatim_cards = false;
    src.cards = {{3, hb::Bytes::known(11 * GiB)}, {9, hb::Bytes::known(31 * GiB)}};
    src.engine = hb::Bytes::known(30 * GiB);
    CHECK_EQ(s.h.admit_live(a, pins(2 * GiB), src).admission.code, std::string("proc-cap"));
    src.engine = hb::Bytes::known(20 * GiB);
    src.lib = hb::Bytes::known(10 * GiB);
    CHECK_EQ(s.h.admit_live(a, pins(2 * GiB), src).admission.code, std::string("proc-cap"));
    check_no_trace(*before, *s.h.view());
    src.lib = hb::Bytes::known(0);
    CHECK(s.h.admit_live(a, pins(2 * GiB), src).admission.ok);
    /* A two-rank request reads both its cards, each once. */
    brt::Request two = load(5 * GiB);
    brt::RankNeed r9;
    r9.rank = 1;
    r9.card = 9;
    r9.vram_committed = 5 * GiB;
    two.ranks.push_back(r9);
    const brt::LiveAdmission both = s.h.admit_live(a, two, src);
    CHECK(both.admission.ok);
    CHECK(src.asks.back().cards == (std::vector<int>{3, 9}));
    CHECK_EQ(both.capacity.cards.size(), std::size_t{2});
}

TEST(live_concurrent_admissions_admit_exactly_what_fits_and_never_share_a_capture) {
    Started s;
    FakeSource src;
    constexpr int kThreads = 8;
    std::atomic<int> admitted{0}, refused{0};
    std::vector<std::uint64_t> tickets(kThreads, 0);
    std::vector<std::thread> threads;
    for (int i = 0; i < kThreads; ++i)
        threads.emplace_back([&, i] {
            std::string why;
            const brt::SessionId sid = s.h.open_session(&why);
            const brt::LiveAdmission a = s.h.admit_live(sid, pins(5 * GiB), src);
            tickets[i] = a.ticket.id;
            if (a.admission.ok) ++admitted;
            else if (a.admission.code == "proc-cap") ++refused;
        });
    for (auto& t : threads) t.join();
    CHECK_EQ(admitted.load(), 6);   /* 6 x 5 GiB of 31 */
    CHECK_EQ(refused.load(), 2);
    CHECK_EQ(s.h.view()->totals.pins(), 30 * GiB);
    CHECK_EQ(s.h.view()->reservations.size(), std::size_t{6});
    const std::set<std::uint64_t> distinct(tickets.begin(), tickets.end());
    CHECK_EQ(distinct.size(), std::size_t{kThreads});
    CHECK(!distinct.count(0));
}

/* ------------------------------------------------------------------ the policy through the host */

/* One rank on `card` (-1: none selected): `pool` pinned, a RAM store of `store` (its budget, its
 * share and its allocation alike) and `vram` committed. The dry plan adds the 8 GiB loader
 * allowance on the same line. view() borrows the figures this object owns. */
brt::EngineInputs one_rank(std::int64_t pool, std::int64_t store, std::int64_t vram, int card = 3) {
    brt::EngineInputs e;
    e.ok = true;
    rad::ppc::RankFigures r;
    r.rank = 0;
    r.planned = true;
    r.pool_budget = pool;
    r.ram_budget = store;
    r.weights_pool_bytes = vram;
    e.figures.shape = "one";
    e.figures.world = 1;
    e.figures.admitted = true;
    e.figures.pins = pool;
    e.figures.ram_store = store;
    e.figures.ranks = {r};
    e.requested = {"one", 1, 1};
    if (card >= 0) e.cards = {{0, card}};
    e.store = {{0, true, store}};
    /* No checkpoint slot and no host arena, recorded as a known 0: the request is complete, so
     * reserve() and admit_live() decide on it (an unrecorded figure is a lower bound they refuse;
     * gate_pins_* covers that). */
    e.checkpoint_pins = {true, 0};
    e.activation_pins = {true, 0};
    return e;
}

/* The Request the dry plan builds from `e`, whatever a policy says. */
brt::Request request_of(const brt::EngineInputs& e) {
    brt::DryPlan p;
    const bool built = brt::to_request(e.view(), &p);
    CHECK(built);
    return p.request;
}

/* `at`, stamped with the host's epoch now. */
brt::Capacity stamped(const brt::Host& h, brt::Capacity at) {
    at.epoch = h.live_epoch();
    return at;
}

/* The fake source reads `at`: its machine and its cards. */
void read_as(FakeSource& src, const brt::Capacity& at) {
    src.machine = at.machine;
    src.cards = at.cards;
}

/* Every host decision on one plan, one reading and one policy: both dry plans and plan on one
 * running host, then reserve and admit_live each on a host of its own, so neither sees the other's
 * grant. str() lists each code ("ok" when admitted), how many reservations each granting call left,
 * and how many readings the live capture took. */
struct Across {
    std::string dry_inputs, dry_engine, plan, reserve, live;
    std::size_t reserve_held = 0, live_held = 0;
    int live_reads = 0;
    std::string str() const {
        const auto c = [](const std::string& s) { return s.empty() ? std::string("ok") : s; };
        return "dry_inputs:" + c(dry_inputs) + " dry_engine:" + c(dry_engine) + " plan:" + c(plan) +
               " reserve:" + c(reserve) + "/" + std::to_string(reserve_held) + " live:" + c(live) + "/" +
               std::to_string(live_held) + " reads:" + std::to_string(live_reads);
    }
};

/* What Across::str() reads when every call decides `code` ("" admitted) after `reads` readings. */
std::string every_call(const std::string& code, int reads) {
    Across x;
    x.dry_inputs = x.dry_engine = x.plan = x.reserve = x.live = code;
    x.reserve_held = x.live_held = code.empty() ? 1 : 0;
    x.live_reads = reads;
    return x.str();
}

Across across(const brt::EngineInputs& e, const brt::Capacity& at, const hb::Policy& pol) {
    Across x;
    const brt::Request req = request_of(e);
    std::string why;
    {
        Started s;
        const brt::SessionId a = s.h.open_session(&why);
        const auto before = s.h.view();
        const brt::DryPlan pi = s.h.dry_plan(a, e.view(), stamped(s.h, at), pol);
        const brt::DryPlan pe = s.h.dry_plan(a, e, stamped(s.h, at), pol);
        const brt::Admission pl = s.h.plan(a, req, stamped(s.h, at), pol);
        x.dry_inputs = pi.code;
        x.dry_engine = pe.code;
        x.plan = pl.code;
        CHECK(pi.admission.id == 0 && pe.admission.id == 0 && pl.id == 0);   /* planning grants nothing */
        check_no_trace(*before, *s.h.view());
        CHECK_EQ(s.h.live_epoch(), before->epoch);
    }
    {
        Started s;
        const brt::SessionId a = s.h.open_session(&why);
        x.reserve = brt::HostTestAccess::reserve(s.h, a, req, stamped(s.h, at), 0, pol).code;
        x.reserve_held = s.h.view()->reservations.size();
    }
    {
        Started s;
        const brt::SessionId a = s.h.open_session(&why);
        FakeSource src;
        read_as(src, at);
        x.live = s.h.admit_live(a, req, src, 0, pol).admission.code;
        x.live_held = s.h.view()->reservations.size();
        x.live_reads = src.reads();
    }
    return x;
}

/* True when another thread takes the host's lock within a few seconds: no call left it held. */
bool lock_free(const brt::Host& h) {
    std::packaged_task<std::uint64_t()> probe([&h] { return h.live_epoch(); });
    std::future<std::uint64_t> done = probe.get_future();
    std::thread(std::move(probe)).detach();
    return done.wait_for(std::chrono::seconds(10)) == std::future_status::ready;
}

TEST(policy_default_and_stricter_policies_decide_alike_at_the_boundary_in_every_host_call) {
    /* The host floor. 4 GiB pinned, a 2 GiB store and the 8 GiB allowance need 14 GiB above the
     * floor: 20 GiB Available is exactly enough at the default 6 GiB floor. */
    const brt::EngineInputs e = one_rank(4 * GiB, 2 * GiB, 10 * GiB);
    hb::Policy floor_byte, floor7, others;
    floor_byte.floor = hb::kDefaultHostFloor + 1;
    floor7.floor = 7 * GiB;
    others.phys_reserve = 4 * GiB;   /* guards this admission does not read: the live pin path's */
    others.fleet_floor = 16 * GiB;   /* and Fleet's */
    struct FloorCase { const char* what; std::int64_t avail; hb::Policy pol; const char* code; };
    const FloorCase floors[] = {
        {"default, exact", 20 * GiB, hb::Policy{}, ""},
        {"default, a byte short", 20 * GiB - 1, hb::Policy{}, "host-floor"},
        {"floor a byte stricter", 20 * GiB, floor_byte, "host-floor"},
        {"floor 7 GiB, exact", 21 * GiB, floor7, ""},
        {"floor 7 GiB, a byte short", 21 * GiB - 1, floor7, "host-floor"},
        {"other guards raised, exact", 20 * GiB, others, ""},
    };
    for (const auto& c : floors) {
        const Across x = across(e, machine(34 * GiB, 1, c.avail, 0), c.pol);
        CHECK_EQ(std::string(c.what) + ": " + x.str(), std::string(c.what) + ": " + every_call(c.code, 4));
    }

    /* The pin cap. 34 GiB on one card less the 2 GiB margin and the 1 GiB staging reserve leaves
     * 31 GiB for pins; a larger margin or reserve leaves less. */
    hb::Policy margin_byte, staging_byte, margin3;
    margin_byte.pin_margin = 2 * GiB + 1;
    staging_byte.staging_reserve = 1 * GiB + 1;
    margin3.pin_margin = 3 * GiB;
    const brt::EngineInputs pool31 = one_rank(31 * GiB, 0, 10 * GiB), pool30 = one_rank(30 * GiB, 0, 10 * GiB),
                            pool30_byte = one_rank(30 * GiB + 1, 0, 10 * GiB);
    struct PinCase { const char* what; const brt::EngineInputs* e; hb::Policy pol; const char* code; };
    const PinCase caps[] = {
        {"default, exact", &pool31, hb::Policy{}, ""},
        {"margin a byte stricter", &pool31, margin_byte, "proc-cap"},
        {"staging a byte stricter", &pool31, staging_byte, "proc-cap"},
        {"margin 3 GiB, exact", &pool30, margin3, ""},
        {"margin 3 GiB, a byte over", &pool30_byte, margin3, "proc-cap"},
    };
    for (const auto& c : caps) {
        const Across x = across(*c.e, machine(34 * GiB, 1, 100 * GiB, 0), c.pol);
        CHECK_EQ(std::string(c.what) + ": " + x.str(), std::string(c.what) + ": " + every_call(c.code, 4));
    }
}

TEST(policy_weaker_or_out_of_range_is_refused_in_every_host_call_before_anything_is_read) {
    const brt::EngineInputs e = one_rank(4 * GiB, 2 * GiB, 10 * GiB);
    const brt::Capacity roomy = machine(34 * GiB, 1, 100 * GiB, 0);   /* room under any valid policy */
    const hb::Policy d{};
    struct Case { const char* what; std::int64_t hb::Policy::*field; std::int64_t v; const char* code; };
    const Case cases[] = {
        {"pin margin a byte lower", &hb::Policy::pin_margin, d.pin_margin - 1, "weaker-policy"},
        {"pin margin negative", &hb::Policy::pin_margin, -1, "weaker-policy"},
        {"staging reserve a byte lower", &hb::Policy::staging_reserve, d.staging_reserve - 1, "weaker-policy"},
        {"staging reserve 0", &hb::Policy::staging_reserve, 0, "weaker-policy"},
        {"host floor a byte lower", &hb::Policy::floor, d.floor - 1, "weaker-policy"},
        {"host floor 0", &hb::Policy::floor, 0, "weaker-policy"},
        {"physical reserve a byte lower", &hb::Policy::phys_reserve, d.phys_reserve - 1, "weaker-policy"},
        {"fleet floor a byte lower", &hb::Policy::fleet_floor, d.fleet_floor - 1, "weaker-policy"},
        {"host floor past the ceiling", &hb::Policy::floor, brt::kPolicyCeiling + 1, "invalid"},
        {"pin margin at int64's end", &hb::Policy::pin_margin, std::numeric_limits<std::int64_t>::max(), "invalid"},
        {"fleet floor past the ceiling", &hb::Policy::fleet_floor, brt::kPolicyCeiling + 1, "invalid"},
    };
    for (const auto& c : cases) {
        hb::Policy pol;
        pol.*c.field = c.v;
        const Across x = across(e, roomy, pol);
        CHECK_EQ(std::string(c.what) + ": " + x.str(), std::string(c.what) + ": " + every_call(c.code, 0));
    }

    Started s;
    std::string why;
    const brt::SessionId a = s.h.open_session(&why);
    const auto before = s.h.view();
    hb::Policy weak;
    weak.floor = 5 * GiB;
    /* The refusal names the field, plans nothing and reports the ledger as it stands. */
    const brt::DryPlan p = s.h.dry_plan(a, e, stamped(s.h, roomy), weak);
    CHECK(!p.ok && p.code == "weaker-policy" && has(p.text, "host floor"));
    CHECK(p.request.ranks.empty() && p.tiers.empty());
    CHECK(p.admission.code == "weaker-policy" && p.admission.id == 0);
    CHECK_EQ(p.generation, before->generation);
    CHECK_EQ(p.epoch, before->epoch);
    const brt::Admission r = brt::HostTestAccess::reserve(s.h, a, request_of(e), stamped(s.h, roomy), 0, weak);
    CHECK(!r.ok && has(r.text, "only raise"));
    check_no_trace(*before, *s.h.view());
    /* Every field at the ceiling is accepted and leaves no pin room: it refuses, nothing wraps. */
    hb::Policy top;
    top.pin_margin = top.staging_reserve = top.floor = top.phys_reserve = top.fleet_floor = brt::kPolicyCeiling;
    CHECK_EQ(s.h.plan(a, request_of(e), stamped(s.h, roomy), top).code, std::string("proc-cap"));
    CHECK_EQ(s.h.dry_plan(a, e.view(), stamped(s.h, roomy), top).code, std::string("proc-cap"));
    FakeSource src;
    read_as(src, roomy);
    CHECK_EQ(s.h.admit_live(a, request_of(e), src, 0, top).admission.code, std::string("proc-cap"));
    check_no_trace(*before, *s.h.view());
    /* The host's state comes first: once stopped, a weak policy is "not-running", with no reading. */
    CHECK(s.h.stop());
    CHECK_EQ(s.h.plan(a, request_of(e), stamped(s.h, roomy), weak).code, std::string("not-running"));
    CHECK_EQ(brt::HostTestAccess::reserve(s.h, a, request_of(e), stamped(s.h, roomy), 0, weak).code,
             std::string("not-running"));
    CHECK_EQ(s.h.dry_plan(a, e, stamped(s.h, roomy), weak).code, std::string("not-running"));
    CHECK_EQ(s.h.dry_plan(a, e.view(), stamped(s.h, roomy), weak).code, std::string("not-running"));
    const int reads = src.reads();
    CHECK_EQ(s.h.admit_live(a, request_of(e), src, 0, weak).admission.code, std::string("not-running"));
    CHECK_EQ(src.reads(), reads);
}

TEST(policy_live_admission_keeps_its_policy_through_failed_and_stale_captures) {
    hb::Policy floor7;
    floor7.floor = 7 * GiB;
    const brt::Request load14 = request_of(one_rank(4 * GiB, 2 * GiB, 10 * GiB));   /* 14 GiB above the floor */

    /* A failed or throwing reading under a stricter policy refuses as any failed reading does. */
    {
        Started s;
        std::string why;
        const brt::SessionId a = s.h.open_session(&why);
        const auto before = s.h.view();
        for (const char* step : {"machine", "pins", "job-room", "cards"}) {
            for (const bool throws : {false, true}) {
                FakeSource src;
                read_as(src, machine(34 * GiB, 1, 21 * GiB, 0));
                (throws ? src.throw_at : src.fail) = step;
                const brt::LiveAdmission r = s.h.admit_live(a, load14, src, 0, floor7);
                CHECK(!r.admission.ok && !r.captured && r.admission.code == "capture-failed");
                CHECK_EQ(r.reading, std::string(step));
            }
        }
        check_no_trace(*before, *s.h.view());
    }

    /* A stale capture under the stricter policy, and its retry on the same policy. */
    {
        Started s;
        std::string why;
        const brt::SessionId a = s.h.open_session(&why), b = s.h.open_session(&why);
        FakeSource src;
        read_as(src, machine(34 * GiB, 1, 22 * GiB, 0));
        const brt::LiveAdmission ra = s.h.admit_live(a, pins(1 * GiB), src, 0, floor7);
        REQUIRE(ra.admission.ok);
        /* While b's capture is read, a's 1 GiB becomes real: the native ledger and Available show it. */
        src.during = [&] {
            CHECK(s.h.realize(rz(a, ra.admission.id, 0, brt::Kind::Pinned, 1 * GiB, "pool"), &why));
            src.engine = hb::Bytes::known(1 * GiB);
            src.machine.ram_avail = hb::Bytes::known(21 * GiB);
        };
        const auto before = s.h.view();
        const brt::LiveAdmission stale = s.h.admit_live(b, load14, src, 0, floor7);
        CHECK(!stale.admission.ok && stale.admission.code == "stale-capacity" && stale.captured);
        CHECK_EQ(s.h.view()->reservations.size(), before->reservations.size());
        /* The retry reads anew: 21 GiB less the 7 GiB floor is exactly the 14 b needs. */
        const brt::LiveAdmission fresh = s.h.admit_live(b, load14, src, 0, floor7);
        REQUIRE(fresh.admission.ok);
        CHECK(fresh.ticket.id > stale.ticket.id);
        /* Full under the stricter floor, in the live and the planned decision alike; the default
         * floor still has 1 GiB, so the policy given is the one decided on. */
        const auto full = s.h.view();
        CHECK_EQ(s.h.admit_live(b, pins(1), src, 0, floor7).admission.code, std::string("host-floor"));
        brt::Capacity same = stamped(s.h, machine(34 * GiB, 1, 21 * GiB, 0));
        same.engine_pinned = 1 * GiB;
        CHECK_EQ(s.h.plan(b, pins(1), same, floor7).code, std::string("host-floor"));
        check_no_trace(*full, *s.h.view());
        CHECK(s.h.plan(b, pins(1 * GiB), same).ok);
        CHECK(s.h.admit_live(b, pins(1 * GiB), src).admission.ok);
    }

    /* The policy is copied on entry: a caller that changes its own object during the capture
     * changes nothing, and the changed object is checked when it is given again. */
    {
        Started s;
        std::string why;
        const brt::SessionId a = s.h.open_session(&why);
        FakeSource src;
        read_as(src, machine(34 * GiB, 1, 21 * GiB - 1, 0));   /* a byte short at 7 GiB, room at 6 */
        hb::Policy pol = floor7;
        const auto before = s.h.view();
        src.during = [&] { pol = hb::Policy{}; };
        const brt::LiveAdmission r = s.h.admit_live(a, load14, src, 0, pol);
        CHECK(!r.admission.ok && r.admission.code == "host-floor" && r.captured);
        pol = floor7;
        src.during = [&] { pol.floor = 0; };
        CHECK_EQ(s.h.admit_live(a, load14, src, 0, pol).admission.code, std::string("host-floor"));
        check_no_trace(*before, *s.h.view());
        const int reads = src.reads();
        const brt::LiveAdmission weak = s.h.admit_live(a, load14, src, 0, pol);
        CHECK(weak.admission.code == "weaker-policy" && weak.ticket.id == 0);
        CHECK_EQ(src.reads(), reads);
        CHECK(s.h.admit_live(a, load14, src).admission.ok);   /* the default floor: 20 GiB is enough */
    }
}

TEST(policy_dry_plan_never_grants_and_leaves_the_host_lock_free) {
    Started s;
    std::string why;
    const brt::SessionId a = s.h.open_session(&why);
    const brt::EngineInputs e = one_rank(4 * GiB, 2 * GiB, 10 * GiB);
    const brt::Capacity exact = machine(34 * GiB, 1, 20 * GiB, 0);   /* just enough at the default floor */
    const brt::Capacity roomy = machine(34 * GiB, 1, 100 * GiB, 0);
    hb::Policy floor7, weak;
    floor7.floor = 7 * GiB;
    weak.staging_reserve = 0;
    const auto before = s.h.view();

    /* Admitted again and again by both entries: nothing is held, so the room stays. */
    for (int i = 0; i < 3; ++i) {
        const brt::DryPlan pi = s.h.dry_plan(a, e.view(), stamped(s.h, exact));
        const brt::DryPlan pe = s.h.dry_plan(a, e, stamped(s.h, exact));
        CHECK(pi.ok && pe.ok && pi.admission.id == 0 && pe.admission.id == 0);
        CHECK(pi.generation == before->generation && pi.epoch == before->epoch);
        CHECK(pe.generation == before->generation && pe.epoch == before->epoch);
        CHECK(lock_free(s.h));
    }
    /* Refused by the policy, by the ledger, by its inputs and for its session: nothing taken. */
    CHECK_EQ(s.h.dry_plan(a, e, stamped(s.h, exact), floor7).code, std::string("host-floor"));
    CHECK(lock_free(s.h));
    CHECK_EQ(s.h.dry_plan(a, e.view(), stamped(s.h, exact), weak).code, std::string("weaker-policy"));
    CHECK(lock_free(s.h));
    brt::EngineInputs bad = e;
    bad.ok = false;
    bad.code = "inconsistent";
    bad.text = "a test's inconsistent inputs";
    CHECK_EQ(s.h.dry_plan(a, bad, stamped(s.h, exact)).code, std::string("inconsistent"));
    CHECK(lock_free(s.h));
    CHECK_EQ(s.h.dry_plan(99, e, stamped(s.h, exact)).code, std::string("unknown-session"));
    CHECK(lock_free(s.h));
    check_no_trace(*before, *s.h.view());
    CHECK_EQ(s.h.live_epoch(), before->epoch);

    /* The plan held: the same request reserves, once, and the next dry plan sees that grant. */
    REQUIRE(brt::HostTestAccess::reserve(s.h, a, request_of(e), stamped(s.h, exact)).ok);
    CHECK_EQ(s.h.dry_plan(a, e, stamped(s.h, exact)).code, std::string("host-floor"));
    CHECK(lock_free(s.h));

    /* From inside a live capture, where the host's lock is not held, a dry plan takes the lock and
     * gives it back and moves no epoch, so it does not make the capture stale. */
    FakeSource src;
    read_as(src, roomy);
    std::string inner = "not run";
    src.during = [&] {
        const brt::DryPlan p = s.h.dry_plan(a, e, stamped(s.h, roomy), floor7);
        inner = p.ok && p.admission.id == 0 ? "ok" : p.code;
    };
    const brt::LiveAdmission live = s.h.admit_live(a, pins(1 * GiB), src, 0, floor7);
    CHECK_EQ(inner, std::string("ok"));
    CHECK(live.admission.ok);
    CHECK(lock_free(s.h));

    /* Dry plans on four threads beside five reservations: every grant is a reservation's own. */
    const auto mid = s.h.view();
    std::atomic<bool> done{false};
    std::atomic<int> planned{0}, granted_by_plans{0};
    std::vector<std::thread> planners;
    for (int i = 0; i < 4; ++i)
        planners.emplace_back([&] {
            while (!done.load()) {
                const brt::DryPlan p = s.h.dry_plan(a, e, stamped(s.h, roomy), floor7);
                if (p.admission.id != 0) ++granted_by_plans;
                ++planned;
            }
        });
    int reserved = 0;
    for (int i = 0; i < 5; ++i)
        if (brt::HostTestAccess::reserve(s.h, a, pins(1 * GiB), stamped(s.h, roomy), 0, floor7).ok) ++reserved;
    while (planned.load() < 100) std::this_thread::yield();
    done = true;
    for (auto& t : planners) t.join();
    CHECK_EQ(reserved, 5);
    CHECK_EQ(granted_by_plans.load(), 0);
    CHECK_EQ(s.h.view()->reservations.size(), mid->reservations.size() + 5);
    CHECK_EQ(s.h.view()->totals.pins(), mid->totals.pins() + 5 * GiB);
    CHECK(lock_free(s.h));

    /* A stopped host plans nothing and still gives its lock back. */
    CHECK(s.h.stop());
    const brt::DryPlan stopped = s.h.dry_plan(a, e, stamped(s.h, roomy));
    CHECK(stopped.code == "not-running" && stopped.generation == s.h.view()->generation);
    CHECK(lock_free(s.h));
}

TEST(policy_live_gate_decides_vram_on_known_unidentified_and_unbounded_cards) {
    hb::Policy floor7;
    floor7.floor = 7 * GiB;
    const brt::Capacity roomy = machine(34 * GiB, 1, 100 * GiB, 0);

    /* Known: committed VRAM up to the card's reading exactly, and not a byte past it, in every
     * host call; the policy moves no VRAM verdict. */
    const brt::EngineInputs whole = one_rank(1 * GiB, 0, 31 * GiB);
    brt::Capacity short_card = roomy;
    short_card.cards[0].vram_free = hb::Bytes::known(31 * GiB - 1);   /* card 3 */
    for (const hb::Policy& pol : {hb::Policy{}, floor7}) {
        CHECK_EQ(across(whole, roomy, pol).str(), every_call("", 4));
        CHECK_EQ(across(whole, short_card, pol).str(), every_call("vram", 4));
    }

    /* Unidentified: a plan whose rank has no selected card still states its VRAM. The dry plan says
     * the card is unknown and grants nothing; the live gate refuses before any reading, after the
     * policy check. */
    {
        Started s;
        std::string why;
        const brt::SessionId a = s.h.open_session(&why);
        const auto before = s.h.view();
        const brt::DryPlan p = s.h.dry_plan(a, one_rank(1 * GiB, 0, 10 * GiB, -1), stamped(s.h, roomy), floor7);
        CHECK(p.admission.id == 0);
        bool said = false;
        for (const auto& u : p.unknowns) said = said || (u.field == "ranks[0].card" && u.reason == "card-not-selected");
        CHECK(said);
        REQUIRE(p.request.ranks.size() == 1);
        CHECK(p.request.ranks[0].card == -1 && p.request.ranks[0].vram_committed == 10 * GiB);
        FakeSource src;
        read_as(src, roomy);
        const brt::LiveAdmission r = s.h.admit_live(a, p.request, src, 0, floor7);
        CHECK(!r.admission.ok && r.admission.code == "invalid" && has(r.admission.text, "no identified card"));
        CHECK(r.ticket.id == 0);
        hb::Policy weak;
        weak.floor = 0;
        CHECK_EQ(s.h.admit_live(a, p.request, src, 0, weak).admission.code, std::string("weaker-policy"));
        CHECK_EQ(src.reads(), 0);
        check_no_trace(*before, *s.h.view());
    }

    /* Unbounded: a card that states no limit is not room. One of two cards so: the whole request
     * is refused, both cards read in one capture, nothing granted. */
    {
        Started s;
        std::string why;
        const brt::SessionId a = s.h.open_session(&why);
        brt::Request two = load(5 * GiB);
        brt::RankNeed r9;
        r9.rank = 1;
        r9.card = 9;
        r9.vram_committed = 5 * GiB;
        two.ranks.push_back(r9);
        FakeSource src;
        read_as(src, roomy);
        src.cards[1].vram_free = hb::Bytes::unbounded();   /* card 9 */
        const auto before = s.h.view();
        const brt::LiveAdmission r = s.h.admit_live(a, two, src, 0, floor7);
        CHECK(!r.admission.ok && r.admission.code == "unknown-vram" && r.reading == "cards");
        CHECK(has(r.admission.text, "pci-bus:9"));
        CHECK(src.asks.back().cards == (std::vector<int>{3, 9}));
        CHECK_EQ(src.card_reads.load(), 1);
        check_no_trace(*before, *s.h.view());
        src.cards[1].vram_free = hb::Bytes::known(5 * GiB);   /* read: exactly enough */
        CHECK(s.h.admit_live(a, two, src, 0, floor7).admission.ok);
    }
}

/* ------------------------------------------------------------------ section completion */

TEST(section_late_realize_after_rollback_cannot_complete_a_reused_key) {
    /* A reserves a section and rolls back before mapping it, so the section goes; B reserves the
     * same key (PPC names are deterministic), a new incarnation; then A's setup thread reports the
     * mapping. By key alone that callback would realize B's section and drop its 1 GiB from the
     * charge before anything is mapped. */
    brt::Ledger l;
    l.open(1);
    l.open(2);
    const brt::Capacity c = one_card(l.epoch());
    const brt::Admission a = l.reserve(1, pipe_only(kMb, 1 * GiB), c, 0);
    REQUIRE(a.ok);
    const std::uint64_t inc_a = incarnation(l, a.id, kMb);
    REQUIRE(inc_a != 0);
    std::string why;
    REQUIRE(l.rollback(brt::Caller{1}, a.id, &why));
    CHECK(l.find(a.id) == nullptr);
    CHECK(l.view().sections.empty());
    const brt::Admission b = l.reserve(2, pipe_only(kMb, 1 * GiB), c, 0);
    REQUIRE(b.ok);
    const std::uint64_t inc_b = incarnation(l, b.id, kMb);
    CHECK(inc_b != 0 && inc_b != inc_a);   /* the same key, a new section */
    const auto epoch = l.epoch(), gen = l.generation();
    CHECK(!l.realize_section(brt::Caller{1}, a.id, kMb, inc_a, &why));   /* the late callback */
    CHECK(has(why, "stale callback"));
    CHECK(!l.realize_section(brt::Caller{1}, a.id, kMb, inc_b, &why));   /* naming B's incarnation does not help */
    CHECK(!l.realize_section(brt::Caller{2}, b.id, kMb, inc_a, &why));   /* B's reservation, A's incarnation */
    CHECK(has(why, "incarnation"));
    CHECK(!l.realize_section(brt::Caller{2}, b.id, kMb, 0, &why));
    CHECK(!l.realize_section(brt::Caller{2}, b.id, "Local\\Brilliance-pipe-j-ctl", inc_b, &why));
    CHECK(has(why, "holds no reference"));
    /* Every refusal left the account as it was: B's section is still charged, and not real. */
    CHECK_EQ(l.epoch(), epoch);
    CHECK_EQ(l.generation(), gen);
    CHECK_EQ(l.totals().sections_pinned, 1 * GiB);
    REQUIRE(l.view().sections.size() == 1);
    CHECK_EQ(l.view().sections[0].mapped, 0);
    CHECK_EQ(l.view().sections[0].incarnation, inc_b);
    /* B's own completion is accepted, once. */
    CHECK(l.realize_section(brt::Caller{2}, b.id, kMb, inc_b, &why));
    CHECK(l.epoch() > epoch);
    CHECK(l.generation() > gen);
    CHECK_EQ(l.totals().pins(), std::int64_t{0});
    const auto epoch2 = l.epoch();
    CHECK(!l.realize_section(brt::Caller{2}, b.id, kMb, inc_b, &why));
    CHECK(has(why, "already realized"));
    CHECK_EQ(l.epoch(), epoch2);
}

TEST(section_retire_then_reuse_refuses_the_older_incarnation) {
    brt::Ledger l;
    l.open(1);
    l.open(2);
    const brt::Admission a = l.reserve(1, pipe_only(kMb, 1 * GiB), one_card(l.epoch()), 0);
    REQUIRE(a.ok);
    const std::uint64_t inc_a = incarnation(l, a.id, kMb);
    std::string why;
    REQUIRE(l.realize_section(brt::Caller{1}, a.id, kMb, inc_a, &why));
    REQUIRE(l.retire(brt::Caller{1}, a.id, &why));   /* unmapped: the last reference went */
    CHECK(l.view().sections.empty());
    const brt::Admission b = l.reserve(2, pipe_only(kMb, 1 * GiB), one_card(l.epoch()), 0);
    REQUIRE(b.ok);
    const std::uint64_t inc_b = incarnation(l, b.id, kMb);
    CHECK(inc_b > inc_a);   /* incarnations are never reused */
    const auto epoch = l.epoch(), gen = l.generation();
    CHECK(!l.realize_section(brt::Caller{1}, a.id, kMb, inc_a, &why));   /* a duplicate of A's completion */
    CHECK(has(why, "stale callback"));
    CHECK(!l.realize_section(brt::Caller{2}, b.id, kMb, inc_a, &why));
    CHECK_EQ(l.epoch(), epoch);
    CHECK_EQ(l.generation(), gen);
    CHECK_EQ(l.totals().sections_pinned, 1 * GiB);   /* B's section stays charged until mapped */
    CHECK(l.realize_section(brt::Caller{2}, b.id, kMb, inc_b, &why));
    CHECK_EQ(l.totals().sections_pinned, std::int64_t{0});
    CHECK(l.retire(brt::Caller{2}, b.id, &why));
    CHECK(l.view().sections.empty());
}

TEST(section_each_sharer_completes_its_own_view_and_survives_a_sharer_rollback) {
    /* Superseded premise (the W2 re-review, B1 and B2): one sharer's completion used to complete the
     * section for every sharer, and a sharer that joined after the mapping was charged nothing.
     * Each reference completes its own view; a view not yet real is charged its pin. */
    brt::Ledger l;
    l.open(1);
    l.open(2);
    l.open(3);
    const brt::Capacity c = one_card(l.epoch());
    const brt::Admission a = l.reserve(1, pipe_only(kMb, 1 * GiB), c, 0);
    const brt::Admission b = l.reserve(2, pipe_only(kMb, 1 * GiB), c, 0);
    const brt::Admission o = l.reserve(3, pipe_only(kTok, GiB / 2), c, 0);
    REQUIRE(a.ok && b.ok && o.ok);
    const std::uint64_t inc = incarnation(l, a.id, kMb);
    CHECK_EQ(incarnation(l, b.id, kMb), inc);   /* one section, one incarnation, two references */
    CHECK_EQ(l.totals().sections_pinned, 1 * GiB + GiB / 2);
    CHECK_EQ(l.totals().section_views_pinned, 1 * GiB);   /* B's view beside A's */
    std::string why;
    /* A's setup fails before the mapping: its reference goes, B's keeps the section charged. */
    REQUIRE(l.rollback(brt::Caller{1}, a.id, &why));
    CHECK(l.find(a.id) == nullptr);
    CHECK_EQ(l.view().sections.size(), std::size_t{2});
    CHECK_EQ(l.totals().sections_pinned, 1 * GiB + GiB / 2);
    CHECK_EQ(l.totals().section_views_pinned, std::int64_t{0});   /* only B's view is left */
    const auto epoch = l.epoch();
    CHECK(!l.realize_section(brt::Caller{1}, a.id, kMb, inc, &why));   /* A's late callback */
    CHECK(!l.realize_section(brt::Caller{3}, o.id, kMb, inc, &why));   /* not a sharer */
    CHECK(has(why, "holds no reference"));
    CHECK_EQ(l.epoch(), epoch);
    CHECK(l.realize_section(brt::Caller{2}, b.id, kMb, inc, &why));
    CHECK_EQ(l.totals().sections_pinned, GiB / 2);
    /* A sharer that joins after the mapping maps a view of its own: its pin is charged, not the RAM. */
    l.open(4);
    const brt::Admission d = l.reserve(4, pipe_only(kMb, 1 * GiB), one_card(l.epoch()), 0);
    REQUIRE(d.ok);
    CHECK_EQ(incarnation(l, d.id, kMb), inc);
    CHECK_EQ(l.totals().sections_pinned, GiB / 2);
    CHECK_EQ(l.totals().section_views_pinned, 1 * GiB);
    const auto before_d = l.epoch();
    CHECK(l.realize_section(brt::Caller{4}, d.id, kMb, inc, &why));   /* D's own view */
    CHECK(l.epoch() > before_d);
    CHECK_EQ(l.totals().section_views_pinned, std::int64_t{0});
    CHECK(!l.realize_section(brt::Caller{4}, d.id, kMb, inc, &why));
    CHECK(has(why, "already realized"));
    /* D rolls back with its own view real: its reference stays until retire, as before. */
    CHECK(l.rollback(brt::Caller{4}, d.id, &why));
    REQUIRE(l.find(d.id));
    CHECK(l.find(d.id)->state == brt::ResState::Retiring);
    CHECK(l.retire(brt::Caller{2}, b.id, &why));
    CHECK_EQ(l.view().sections.size(), std::size_t{2});   /* D still maps it */
    CHECK_EQ(l.totals().sections_pinned, GiB / 2);         /* D's live view keeps the RAM resident */
    CHECK(l.retire(brt::Caller{4}, d.id, &why));
    CHECK(l.retire(brt::Caller{3}, o.id, &why));
    CHECK(l.view().sections.empty());
    CHECK_EQ(l.totals().pins(), std::int64_t{0});
    CHECK(l.view().reservations.empty());
}

/* ------------------------------------------------------------------ releasing unused grants */

TEST(release_unused_lowers_only_what_is_held_with_strict_checks) {
    brt::Ledger l;
    l.open(1);
    l.open(2);
    /* A load on card 3: 10 GiB VRAM and a 4 GiB pool, 3 GiB pageable (a 1 GiB KV copy and 2 GiB of
     * relayout scratch) and the 8 GiB loader allowance. */
    brt::Request q = load(10 * GiB, 4 * GiB);
    q.ranks[0].pageable = 3 * GiB;
    q.ranks[0].misc = 8 * GiB;
    const brt::Admission a = l.reserve(1, q, one_card(l.epoch()), 0);
    REQUIRE(a.ok);
    std::string why;
    REQUIRE(l.realize(rz(1, a.id, 0, brt::Kind::VramCommitted, 10 * GiB, "vram"), &why));
    REQUIRE(l.realize(rz(1, a.id, 0, brt::Kind::Pinned, 4 * GiB, "pool"), &why));
    REQUIRE(l.realize(rz(1, a.id, 0, brt::Kind::Pageable, 1 * GiB, "kv-copy"), &why));   /* the KV copy */
    REQUIRE(l.lend(kv_loan(1, a.id, 1, 6 * GiB)).ok);
    const auto epoch = l.epoch(), gen = l.generation();
    const brt::Totals before = l.totals();

    /* Refused, each changing nothing. */
    CHECK(!l.release_unused(unused(2, a.id, brt::Kind::Misc, 1, "loader-misc"), &why));   /* not its owner */
    CHECK(has(why, "only its own grant"));
    CHECK(!l.release_unused(unused(1, a.id + 50, brt::Kind::Misc, 1, "loader-misc"), &why));
    CHECK(has(why, "stale release"));
    CHECK(!l.release_unused(unused(1, a.id, brt::Kind::Misc, 1, "loader-misc", 4), &why));   /* no rank 4 */
    CHECK(has(why, "holds nothing for rank 4"));
    for (brt::Kind k : {brt::Kind::Pinned, brt::Kind::VramCommitted, brt::Kind::VramReserved}) {
        CHECK(!l.release_unused(unused(1, a.id, k, 1, "other"), &why));   /* no pin, no VRAM here */
        CHECK(has(why, "only a misc or pageable grant"));
    }
    CHECK(!l.release_unused(unused(1, a.id, brt::Kind::Misc, 0, "loader-misc"), &why));
    CHECK(!l.release_unused(unused(1, a.id, brt::Kind::Misc, -1, "loader-misc"), &why));
    CHECK(!l.release_unused(unused(1, a.id, brt::Kind::Misc, 8 * GiB + 1, "loader-misc"), &why));
    CHECK(has(why, "cannot release"));
    /* 1 GiB of the 3 is real: only the 2 GiB still held can go. */
    CHECK(!l.release_unused(unused(1, a.id, brt::Kind::Pageable, 2 * GiB + 1, "relay-scratch"), &why));
    CHECK(!l.release_unused(unused(1, a.id, brt::Kind::Misc, 1, ""), &why));
    CHECK(has(why, "needs a key"));
    CHECK_EQ(l.epoch(), epoch);
    CHECK_EQ(l.generation(), gen);
    CHECK(l.totals().held == before.held);

    /* Partial: the loader allowance, then the relayout scratch, each once. */
    CHECK(l.release_unused(unused(1, a.id, brt::Kind::Misc, 8 * GiB, "loader-misc"), &why));
    CHECK_EQ(l.epoch(), epoch);    /* no byte reached the live reading: earlier readings stay valid */
    CHECK(l.generation() > gen);   /* plans made before it are revalidated */
    const auto gen1 = l.generation();
    CHECK(!l.release_unused(unused(1, a.id, brt::Kind::Misc, 8 * GiB, "loader-misc"), &why));
    CHECK(has(why, "duplicate"));
    CHECK(l.release_unused(unused(1, a.id, brt::Kind::Pageable, 1 * GiB, "relay-scratch"), &why));
    CHECK(l.generation() > gen1);
    const auto gen2 = l.generation();
    /* A replay of the scratch release would free the other 1 GiB still held: refused by its key. */
    CHECK(!l.release_unused(unused(1, a.id, brt::Kind::Pageable, 1 * GiB, "relay-scratch"), &why));
    CHECK(has(why, "duplicate"));
    CHECK_EQ(l.generation(), gen2);
    CHECK_EQ(l.epoch(), epoch);

    const brt::View v = l.view();
    const brt::Line* ln = line_of(v, a.id, 0);
    REQUIRE(ln);
    CHECK_EQ(ln->held[kMisc], std::int64_t{0});
    CHECK_EQ(ln->released[kMisc], 8 * GiB);
    CHECK_EQ(ln->held[kPageable], 1 * GiB);
    CHECK_EQ(ln->realized[kPageable], 1 * GiB);
    CHECK_EQ(ln->released[kPageable], 1 * GiB);
    CHECK_EQ(ln->released_keys.size(), std::size_t{2});
    /* Realized and lent backing is untouched. */
    CHECK_EQ(ln->realized[kVram], 10 * GiB);
    CHECK_EQ(ln->lent[kVram], 6 * GiB);
    CHECK_EQ(ln->realized[kPinned], 4 * GiB);
    CHECK_EQ(v.totals.lent[kVram], 6 * GiB);
    CHECK_EQ(v.loans.size(), std::size_t{1});
    /* No byte lost or counted twice: held + realized + released is the grant, for every kind
     * (pinned, pageable, misc, VRAM committed, VRAM reserved). */
    const std::array<std::int64_t, brt::kKinds> granted{4 * GiB, 3 * GiB, 8 * GiB, 10 * GiB, 0};
    for (std::size_t k = 0; k < brt::kKinds; ++k)
        CHECK_EQ(ln->released[k] + ln->held[k] + ln->realized[k], granted[k]);
    /* What was given back cannot be made real afterwards (grow by reserving again); the rest can. */
    CHECK(!l.realize(rz(1, a.id, 0, brt::Kind::Misc, 1, "misc"), &why));
    CHECK(l.realize(rz(1, a.id, 0, brt::Kind::Pageable, 1 * GiB, "pageable-rest"), &why));
    CHECK_EQ(l.totals().held[kPageable], std::int64_t{0});
}

TEST(release_unused_admits_a_second_session_where_the_reference_does) {
    /* Session A (dense, one card) loads and keeps serving; Windows then shows 15 GiB Available
     * with the 6 GiB floor. Session B asks for the same figures: a 1 GiB KV copy and the 8 GiB
     * loader allowance, 9 GiB against 9 of room. The engine's host admission, deciding each load
     * alone with the same hb arithmetic, admits it. While A's spent allowance stays held the ledger
     * charges 8 more and refuses; once A gives it back, the ledger and the reference agree. */
    brt::Ledger l;
    l.open(1);
    l.open(2);
    const auto figures = [] {
        brt::Request r;
        r.what = "dense load";
        brt::RankNeed n;
        n.card = 3;
        n.vram_committed = 10 * GiB;
        n.pageable = 1 * GiB;
        n.misc = 8 * GiB;   /* kHostMiscAllowance */
        r.ranks.push_back(n);
        return r;
    };
    const brt::Admission a = l.reserve(1, figures(), one_card(l.epoch()), 0);
    REQUIRE(a.ok);
    std::string why;
    REQUIRE(l.realize(rz(1, a.id, 0, brt::Kind::VramCommitted, 10 * GiB, "vram"), &why));
    REQUIRE(l.realize(rz(1, a.id, 0, brt::Kind::Pageable, 1 * GiB, "kv-copy"), &why));
    /* After A's load: 15 GiB Available (A's real bytes already out of it), 21 GiB free on card 3. */
    const auto after_a = [&] { return machine(34 * GiB, 1, 15 * GiB, l.epoch(), 21 * GiB); };

    /* The reference: B alone on the same reading, charged as the engine's host admission does. */
    hb::Charges ref;
    ref.pageable_new = 1 * GiB;
    ref.misc = 8 * GiB;
    const hb::Verdict reference = hb::admit(after_a().machine, ref);
    CHECK(reference.ok);
    hb::Charges past = ref;
    past.misc += 1;
    CHECK(!hb::admit(after_a().machine, past).ok);   /* the boundary is exact */

    /* A then B, before the release: A's allowance is still held, 8 + 9 > 9, refused at the floor. */
    const brt::Admission held = l.plan(2, figures(), after_a());
    CHECK(!held.ok && held.code == "host-floor");
    CHECK(has(held.text, "[host-floor]"));
    const brt::Capacity read_before = after_a();   /* read before the release */

    /* A's load is done: the allowance is given back, and nothing else of A moves. */
    REQUIRE(l.release_unused(unused(1, a.id, brt::Kind::Misc, 8 * GiB, "loader-misc"), &why));
    CHECK_EQ(l.totals().held[kMisc], std::int64_t{0});
    CHECK_EQ(line_of(l.view(), a.id, 0)->realized[kVram], 10 * GiB);

    /* A then B, after it: the same decision as the reference, at the same boundary. */
    brt::Request one_more = figures();
    one_more.ranks[0].misc += 1;
    const brt::Admission over = l.plan(2, one_more, after_a());
    CHECK(!over.ok && over.code == "host-floor");
    CHECK(l.plan(2, figures(), after_a()).ok);
    /* The release moved no epoch, so a reading taken before it is still current. */
    const brt::Admission b = l.reserve(2, figures(), read_before, 0);
    CHECK(b.ok);
    CHECK_EQ(b.ok, reference.ok);
    CHECK_EQ(l.totals().held[kMisc], 8 * GiB);   /* B's own allowance, until B's load is done */
}

TEST(release_unused_declined_store_per_rank_then_rollback_and_retire_leave_no_leak) {
    brt::Ledger l;
    l.open(1);
    brt::Request tp2;
    tp2.what = "tp2 moe load";
    for (int rank : {0, 1}) {
        brt::RankNeed n;
        n.rank = rank;
        n.card = rank ? 9 : 3;
        n.pinned = 2 * GiB;
        n.pageable = 6 * GiB;   /* each rank's share of the RAM store */
        n.vram_committed = 10 * GiB;
        tp2.ranks.push_back(n);
    }
    tp2.ranks[0].pageable += GiB / 2;   /* the relayout scratch, on the first line */
    tp2.ranks[0].misc = 8 * GiB;        /* the loader allowance, on the first line */
    const brt::Admission a = l.reserve(1, tp2, one_card(l.epoch()), 0);
    REQUIRE(a.ok);
    std::string why;
    REQUIRE(l.realize(rz(1, a.id, 0, brt::Kind::Pinned, 2 * GiB, "pool"), &why));
    REQUIRE(l.realize(rz(1, a.id, 0, brt::Kind::Pageable, 6 * GiB, "ram-store"), &why));   /* rank 0's store filled */
    /* Rank 1's store is declined after load: its share goes, once. */
    CHECK(l.release_unused(unused(1, a.id, brt::Kind::Pageable, 6 * GiB, "ram-store-declined", 1), &why));
    CHECK(!l.release_unused(unused(1, a.id, brt::Kind::Pageable, 6 * GiB, "ram-store-declined", 1), &why));
    CHECK(has(why, "duplicate"));
    /* A key names one release on one line: on rank 0 only the scratch is still unreal, so a store
     * release there is out of bounds, and the filled store is never touched. */
    CHECK(!l.release_unused(unused(1, a.id, brt::Kind::Pageable, 6 * GiB, "ram-store-declined", 0), &why));
    CHECK(has(why, "cannot release"));
    CHECK(l.release_unused(unused(1, a.id, brt::Kind::Pageable, GiB / 2, "relay-scratch", 0), &why));
    CHECK_EQ(l.totals().held[kPageable], std::int64_t{0});
    CHECK_EQ(l.totals().held[kMisc], 8 * GiB);
    CHECK_EQ(l.totals().pins(), 2 * GiB);   /* rank 1's pool, not yet pinned */
    /* Rank 1's pool then fails: roll back. The never-real rest goes; the release record stays. */
    REQUIRE(l.rollback(brt::Caller{1}, a.id, &why));
    REQUIRE(l.find(a.id));
    CHECK(l.find(a.id)->state == brt::ResState::Retiring);
    CHECK_EQ(l.totals().held[kMisc], std::int64_t{0});
    CHECK_EQ(l.totals().pins(), std::int64_t{0});
    /* Nothing is held after the rollback, so a late allowance release has nothing to give back. */
    CHECK(!l.release_unused(unused(1, a.id, brt::Kind::Misc, 8 * GiB, "loader-misc"), &why));
    CHECK(has(why, "cannot release"));
    const brt::View v = l.view();
    const brt::Line* r0 = line_of(v, a.id, 0);
    const brt::Line* r1 = line_of(v, a.id, 1);
    REQUIRE(r0 && r1);
    CHECK_EQ(r0->realized[kPageable], 6 * GiB);
    CHECK_EQ(r0->realized[kPinned], 2 * GiB);
    CHECK_EQ(r0->released[kPageable], GiB / 2);
    CHECK_EQ(r1->released[kPageable], 6 * GiB);
    CHECK_EQ(r1->realized[kPageable], std::int64_t{0});
    REQUIRE(l.retire(brt::Caller{1}, a.id, &why));
    CHECK(!l.release_unused(unused(1, a.id, brt::Kind::Misc, 1, "late"), &why));   /* retired */
    CHECK(has(why, "stale release"));
    const brt::Totals t = l.totals();
    for (std::size_t k = 0; k < brt::kKinds; ++k) CHECK_EQ(t.held[k], std::int64_t{0});
    CHECK_EQ(t.pins(), std::int64_t{0});
    CHECK(l.view().reservations.empty());
    CHECK(l.session(1)->state == brt::SessionState::Open);   /* the session itself was not closed */
}

/* ------------------------------------------------------------------ checkpoint pin bound (G1 R4)
 *
 * A rank's automatic checkpoint store pin granted as a tagged upper bound
 * (RankNeed::checkpoint_pin_bound) and reconciled once, at its exact size, by
 * Ledger::reconcile_checkpoint_bound (ledger.h, CHECKPOINT BOUND). */

std::string fingerprint(const brt::View& v);   /* defined with the own_* cases below */

/* The whole account (fingerprint) and every line's checkpoint fields, which fingerprint() does not
 * print: two equal prints mean a call changed nothing. */
std::string ck_print(const brt::Ledger& l) {
    const brt::View v = l.view();
    std::string s = fingerprint(v);
    for (const auto& r : v.reservations)
        for (const auto& ln : r.lines)
            s += " CK" + std::to_string(r.id) + ":" + std::to_string(ln.rank) + ":" +
                 std::to_string(ln.checkpoint_bound) + ":" + std::to_string(ln.checkpoint_bound_granted) + ":" +
                 ln.checkpoint_event + ":" + std::to_string(ln.checkpoint_actual);
    return s;
}

/* One line of a reservation, printed whole, for "an unrelated grant was not touched". */
std::string line_print(const brt::Ledger& l, brt::ReservationId id, int rank) {
    const brt::View v = l.view();
    const brt::Line* ln = line_of(v, id, rank);
    if (!ln) return "none";
    std::string s;
    for (std::size_t k = 0; k < brt::kKinds; ++k)
        s += std::to_string(ln->held[k]) + "/" + std::to_string(ln->realized[k]) + "/" + std::to_string(ln->lent[k]) +
             "/" + std::to_string(ln->released[k]) + " ";
    s += std::to_string(ln->receipts.size()) + ":" + std::to_string(ln->checkpoint_bound) + ":" + ln->checkpoint_event;
    return s;
}

/* The store's exact size for `session`'s reservation `id`, granted at `generation`, on `rank`. */
brt::CheckpointReconcile ck(brt::SessionId session, brt::ReservationId id, std::uint64_t generation, int rank,
                            hb::Bytes actual, const char* event = "checkpoint-store") {
    brt::CheckpointReconcile c;
    c.session = session;
    c.id = id;
    c.granted_generation = generation;
    c.rank = rank;
    c.actual = actual;
    c.event = event;
    return c;
}

/* `pinned` ordinary pins and a tagged checkpoint bound of `bound` on one rank of card 3. */
brt::Request ck_pins(std::int64_t pinned, std::int64_t bound, int rank = 0, int card = 3) {
    brt::Request r = pins(pinned, rank, card);
    r.what = "load with an automatic checkpoint store";
    r.ranks[0].checkpoint_pin_bound = bound;
    return r;
}

TEST(checkpoint_bound_exact_realizes_all_gives_back_nothing_and_equals_an_exact_grant) {
    brt::Ledger l;
    l.open(1);
    const brt::Admission a = l.reserve(1, ck_pins(2 * GiB, 3 * GiB), one_card(l.epoch()), 0);
    REQUIRE(a.ok);
    /* The bound is charged in full, as a held pin, until it is reconciled. */
    CHECK_EQ(l.totals().held[kPinned], 5 * GiB);
    CHECK_EQ(l.totals().pins(), 5 * GiB);
    {
        const brt::View v = l.view();
        const brt::Line* ln = line_of(v, a.id, 0);
        REQUIRE(ln);
        CHECK_EQ(ln->checkpoint_bound, 3 * GiB);
        CHECK_EQ(ln->checkpoint_bound_granted, 3 * GiB);
        CHECK(ln->checkpoint_event.empty());
        CHECK_EQ(ln->checkpoint_actual, std::int64_t{-1});
    }
    std::string why;
    /* Ordinary pins realize only the untagged part: no other pin realizes the tagged bytes. */
    CHECK(!l.realize(rz(1, a.id, 0, brt::Kind::Pinned, 2 * GiB + 1, "pool"), &why));
    CHECK(has(why, "tagged checkpoint bound"));
    REQUIRE(l.realize(rz(1, a.id, 0, brt::Kind::Pinned, 2 * GiB, "pool"), &why));
    CHECK(!l.realize(rz(1, a.id, 0, brt::Kind::Pinned, 1, "pool-more"), &why));
    CHECK(has(why, "tagged checkpoint bound"));
    /* Never released unused as an ordinary pin either. */
    CHECK(!l.release_unused(unused(1, a.id, brt::Kind::Pinned, 3 * GiB, "checkpoint-declined"), &why));
    CHECK(has(why, "only a misc or pageable grant"));

    const auto epoch = l.epoch();
    const auto gen = l.generation();
    REQUIRE(l.reconcile_checkpoint_bound(ck(1, a.id, a.generation, 0, hb::Bytes::known(3 * GiB)), &why));
    CHECK_EQ(l.epoch(), epoch + 1);        /* bytes reached the live reading: older readings are stale */
    CHECK_EQ(l.generation(), gen + 1);
    {
        const brt::View v = l.view();
        const brt::Line* ln = line_of(v, a.id, 0);
        REQUIRE(ln);
        CHECK_EQ(ln->held[kPinned], std::int64_t{0});
        CHECK_EQ(ln->realized[kPinned], 5 * GiB);
        CHECK_EQ(ln->released[kPinned], std::int64_t{0});
        CHECK_EQ(ln->checkpoint_bound, std::int64_t{0});
        CHECK_EQ(ln->checkpoint_bound_granted, 3 * GiB);
        CHECK_EQ(ln->checkpoint_event, std::string("checkpoint-store"));
        CHECK_EQ(ln->checkpoint_actual, 3 * GiB);
        REQUIRE_EQ(ln->receipts.size(), std::size_t{2});
        CHECK_EQ(ln->receipts[1].event, std::string("checkpoint-store"));
        CHECK_EQ(ln->receipts[1].bytes, 3 * GiB);
    }
    CHECK_EQ(l.totals().pins(), std::int64_t{0});

    /* Once: a duplicate, a replay with another size or event, and an ordinary realization under
     * the reconcile's event are refused, changing nothing. */
    const std::string after = ck_print(l);
    CHECK(!l.reconcile_checkpoint_bound(ck(1, a.id, a.generation, 0, hb::Bytes::known(3 * GiB)), &why));
    CHECK(has(why, "duplicate"));
    CHECK(!l.reconcile_checkpoint_bound(ck(1, a.id, a.generation, 0, hb::Bytes::known(2 * GiB)), &why));
    CHECK(has(why, "replay"));
    CHECK(!l.reconcile_checkpoint_bound(ck(1, a.id, a.generation, 0, hb::Bytes::known(0)), &why));
    CHECK(has(why, "replay"));
    CHECK(!l.reconcile_checkpoint_bound(ck(1, a.id, a.generation, 0, hb::Bytes::known(3 * GiB), "store-2"), &why));
    CHECK(has(why, "replay"));
    CHECK(!l.realize(rz(1, a.id, 0, brt::Kind::Pinned, 1, "checkpoint-store"), &why));
    CHECK_EQ(ck_print(l), after);

    /* The account equals an exact grant of the same bytes made real the ordinary way. */
    brt::Ledger e;
    e.open(1);
    const brt::Admission x = e.reserve(1, pins(5 * GiB), one_card(e.epoch()), 0);
    REQUIRE(x.ok);
    REQUIRE(e.realize(rz(1, x.id, 0, brt::Kind::Pinned, 2 * GiB, "pool"), &why));
    REQUIRE(e.realize(rz(1, x.id, 0, brt::Kind::Pinned, 3 * GiB, "checkpoint-store"), &why));
    const brt::View tv = l.view();
    const brt::View ev = e.view();
    CHECK(line_of(tv, a.id, 0)->held == line_of(ev, x.id, 0)->held);
    CHECK(line_of(tv, a.id, 0)->realized == line_of(ev, x.id, 0)->realized);
    CHECK(tv.totals.held == ev.totals.held);
    CHECK_EQ(tv.totals.pins(), ev.totals.pins());
    CHECK_EQ(tv.epoch, ev.epoch);
}

TEST(checkpoint_bound_smaller_and_genuine_zero_give_the_remainder_back_once_and_unknown_is_never_zero) {
    brt::Ledger l;
    l.open(1);
    brt::Request tp2 = ck_pins(1 * GiB, 4 * GiB);
    brt::RankNeed r1;
    r1.rank = 1;
    r1.card = 9;
    r1.checkpoint_pin_bound = 4 * GiB;   /* a rank with only a tagged bound has a line of its own */
    tp2.ranks.push_back(r1);
    const brt::Admission a = l.reserve(1, tp2, one_card(l.epoch()), 0);
    REQUIRE(a.ok);
    REQUIRE_EQ(lines_of(l.view(), a.id), std::size_t{2});
    CHECK_EQ(l.totals().pins(), 9 * GiB);
    std::string why;

    /* Smaller: rank 0's store opened at 1.5 GiB; the 2.5 GiB rest goes back in the same step. */
    const brt::Capacity before_rank0 = one_card(l.epoch());
    const auto e0 = l.epoch();
    const auto g0 = l.generation();
    REQUIRE(l.reconcile_checkpoint_bound(ck(1, a.id, a.generation, 0, hb::Bytes::known(GiB + GiB / 2)), &why));
    CHECK_EQ(l.epoch(), e0 + 1);
    CHECK_EQ(l.generation(), g0 + 1);
    {
        const brt::View v = l.view();
        const brt::Line* ln = line_of(v, a.id, 0);
        REQUIRE(ln);
        CHECK_EQ(ln->held[kPinned], 1 * GiB);   /* the ordinary pool, untouched */
        CHECK_EQ(ln->realized[kPinned], GiB + GiB / 2);
        CHECK_EQ(ln->released[kPinned], 2 * GiB + GiB / 2);
        CHECK_EQ(ln->checkpoint_actual, GiB + GiB / 2);
    }
    CHECK_EQ(l.totals().pins(), 1 * GiB + 4 * GiB);   /* rank 0's pool and rank 1's bound */
    /* A reading taken before the realization lacks its bytes: refused as stale. */
    l.open(2);
    const brt::Admission stale = l.reserve(2, pins(1 * GiB), before_rank0, 0);
    CHECK(!stale.ok && stale.code == "stale-capacity");

    /* Unknown is never zero: an Unknown, Unbounded or defaulted size is refused, changing nothing. */
    const std::string idle = ck_print(l);
    CHECK(!l.reconcile_checkpoint_bound(ck(1, a.id, a.generation, 1, hb::Bytes::unknown()), &why));
    CHECK(has(why, "unknown"));
    CHECK(!l.reconcile_checkpoint_bound(ck(1, a.id, a.generation, 1, hb::Bytes::unbounded()), &why));
    CHECK(has(why, "unbounded"));
    brt::CheckpointReconcile defaulted;   /* every field defaulted: actual is Unknown, not 0 */
    defaulted.session = 1;
    defaulted.id = a.id;
    defaulted.granted_generation = a.generation;
    defaulted.rank = 1;
    defaulted.event = "checkpoint-store";
    CHECK(!l.reconcile_checkpoint_bound(defaulted, &why));
    CHECK(has(why, "never read as 0"));
    CHECK_EQ(ck_print(l), idle);

    /* A genuine zero (no store opened on rank 1): the whole bound goes back, nothing becomes real,
     * so the epoch stays and a reading taken before it is still current. */
    const brt::Capacity before_zero = one_card(l.epoch());
    const auto e1 = l.epoch();
    const auto g1 = l.generation();
    REQUIRE(l.reconcile_checkpoint_bound(ck(1, a.id, a.generation, 1, hb::Bytes::known(0)), &why));
    CHECK_EQ(l.epoch(), e1);
    CHECK_EQ(l.generation(), g1 + 1);
    {
        const brt::View v = l.view();
        const brt::Line* ln = line_of(v, a.id, 1);
        REQUIRE(ln);
        CHECK_EQ(ln->held[kPinned], std::int64_t{0});
        CHECK_EQ(ln->realized[kPinned], std::int64_t{0});
        CHECK_EQ(ln->released[kPinned], 4 * GiB);
        CHECK(ln->receipts.empty());              /* nothing was made real */
        CHECK_EQ(ln->checkpoint_actual, std::int64_t{0});
        CHECK_EQ(ln->checkpoint_event, std::string("checkpoint-store"));
    }
    CHECK(!l.reconcile_checkpoint_bound(ck(1, a.id, a.generation, 1, hb::Bytes::known(0)), &why));
    CHECK(has(why, "duplicate"));
    CHECK(!l.reconcile_checkpoint_bound(ck(1, a.id, a.generation, 1, hb::Bytes::known(1)), &why));
    CHECK(has(why, "replay"));
    CHECK(l.reserve(2, pins(1 * GiB), before_zero, 0).ok);

    /* Every byte granted is held, real or given back, once. */
    const brt::View v = l.view();
    CHECK_EQ(line_of(v, a.id, 0)->held[kPinned] + line_of(v, a.id, 0)->realized[kPinned] +
                 line_of(v, a.id, 0)->released[kPinned],
             5 * GiB);
    CHECK_EQ(line_of(v, a.id, 1)->held[kPinned] + line_of(v, a.id, 1)->realized[kPinned] +
                 line_of(v, a.id, 1)->released[kPinned],
             4 * GiB);
}

TEST(checkpoint_bound_returned_room_admits_as_an_exact_grant_does) {
    /* 34 GiB on one card: 31 GiB for pins after staging. Session 1 reserves a 30 GiB bound and its
     * store opens at 10 GiB; the live reading then shows those 10 GiB pinned. Session 2's asks are
     * decided exactly as beside an exact 10 GiB grant, at the same boundary. */
    brt::Ledger tagged;
    tagged.open(1);
    tagged.open(2);
    const brt::Admission a = tagged.reserve(1, ck_pins(0, 30 * GiB), one_card(tagged.epoch()), 0);
    REQUIRE(a.ok);
    std::string why;
    CHECK(!tagged.plan(2, pins(2 * GiB), one_card(tagged.epoch())).ok);   /* the whole bound is charged */
    REQUIRE(tagged.reconcile_checkpoint_bound(ck(1, a.id, a.generation, 0, hb::Bytes::known(10 * GiB)), &why));
    brt::Ledger exact;
    exact.open(1);
    exact.open(2);
    const brt::Admission x = exact.reserve(1, pins(10 * GiB), one_card(exact.epoch()), 0);
    REQUIRE(x.ok);
    REQUIRE(exact.realize(rz(1, x.id, 0, brt::Kind::Pinned, 10 * GiB, "checkpoint-store"), &why));
    const auto reading = [](const brt::Ledger& l) {
        brt::Capacity c = one_card(l.epoch());
        c.engine_pinned = 10 * GiB;   /* the store, now in the live reading */
        return c;
    };
    bool some_ok = false, some_refused = false;
    for (const std::int64_t ask : {20 * GiB, 21 * GiB, 21 * GiB + 1, 22 * GiB}) {
        const brt::Admission t = tagged.plan(2, pins(ask), reading(tagged));
        const brt::Admission e = exact.plan(2, pins(ask), reading(exact));
        CHECK_EQ(t.ok, e.ok);
        CHECK_EQ(t.code, e.code);
        some_ok = some_ok || t.ok;
        some_refused = some_refused || !t.ok;
    }
    CHECK(some_ok && some_refused);   /* the boundary was crossed */
    CHECK(tagged.plan(2, pins(21 * GiB), reading(tagged)).ok);
    CHECK(!tagged.plan(2, pins(21 * GiB + 1), reading(tagged)).ok);
}

TEST(checkpoint_bound_refusals_change_nothing_over_bound_wrong_owner_generation_rank_and_untagged) {
    brt::Ledger l;
    l.open(1);
    l.open(2);
    brt::Request req = ck_pins(1 * GiB, 2 * GiB);
    brt::RankNeed plain;   /* rank 1: ordinary pins only */
    plain.rank = 1;
    plain.card = 9;
    plain.pinned = 1 * GiB;
    req.ranks.push_back(plain);
    const brt::Admission a = l.reserve(1, req, one_card(l.epoch()), 0);
    REQUIRE(a.ok);
    const brt::Admission b = l.reserve(2, ck_pins(0, 1 * GiB), one_card(l.epoch()), 0);   /* unrelated */
    REQUIRE(b.ok);
    REQUIRE(a.generation != b.generation);
    std::string why;
    REQUIRE(l.realize(rz(1, a.id, 0, brt::Kind::Pinned, 1 * GiB, "pool"), &why));

    const std::string before = ck_print(l);
    const auto refused = [&](const brt::CheckpointReconcile& c, const char* part) {
        why.clear();
        CHECK(!l.reconcile_checkpoint_bound(c, &why));
        CHECK(has(why, part));
        CHECK_EQ(ck_print(l), before);
    };
    const hb::Bytes two = hb::Bytes::known(2 * GiB);
    refused(ck(1, a.id, a.generation, 0, hb::Bytes::known(2 * GiB + 1)), "above the upper bound");
    refused(ck(1, a.id, a.generation, 0, hb::Bytes::known(3 * GiB)), "never widened");   /* not from `pinned` */
    refused(ck(2, a.id, a.generation, 0, two), "belongs to session");
    refused(ck(2, a.id, b.generation, 0, two), "belongs to session");
    refused(ck(1, a.id, a.generation + 1, 0, two), "another grant");
    refused(ck(1, a.id, b.generation, 0, two), "another grant");
    refused(ck(1, a.id, 0, 0, two), "another grant");
    refused(ck(1, a.id, a.generation, 7, two), "holds nothing for rank 7");
    refused(ck(1, a.id, a.generation, 1, hb::Bytes::known(0)), "no tagged checkpoint pin bound");
    refused(ck(1, a.id, a.generation, 1, hb::Bytes::known(1 * GiB)), "no tagged checkpoint pin bound");
    refused(ck(1, a.id, a.generation, 0, hb::Bytes{hb::State::Known, -1}), "cannot be");
    refused(ck(1, a.id, a.generation, 0, two, ""), "needs an event");
    refused(ck(1, a.id, a.generation, 0, two, "pool"), "already realized 'pool'");
    refused(ck(1, 999, a.generation, 0, two), "stale reconcile");
    /* Nor through any other call: an untagged release, or the other session's reconcile on its own
     * grant, which leaves this grant's lines as they were. */
    CHECK(!l.release_unused(unused(1, a.id, brt::Kind::Pinned, 1 * GiB, "pins-declined", 1), &why));
    CHECK_EQ(ck_print(l), before);
    const std::string a0 = line_print(l, a.id, 0);
    const std::string a1 = line_print(l, a.id, 1);
    REQUIRE(l.reconcile_checkpoint_bound(ck(2, b.id, b.generation, 0, hb::Bytes::known(GiB / 2)), &why));
    CHECK_EQ(line_print(l, a.id, 0), a0);
    CHECK_EQ(line_print(l, a.id, 1), a1);
    /* The rank's own bound is still whole and reconciles at its exact size. */
    REQUIRE(l.reconcile_checkpoint_bound(ck(1, a.id, a.generation, 0, two), &why));
    CHECK_EQ(line_of(l.view(), a.id, 0)->realized[kPinned], 3 * GiB);
    CHECK_EQ(line_of(l.view(), a.id, 1)->held[kPinned], 1 * GiB);   /* rank 1's pins: still ordinary */
    CHECK(l.realize(rz(1, a.id, 1, brt::Kind::Pinned, 1 * GiB, "pool"), &why));
}

TEST(checkpoint_bound_rollback_mid_way_gives_back_the_unreconciled_bound_and_keeps_outstanding_charges) {
    brt::Ledger l;
    l.open(1);
    l.open(2);
    brt::Request tp2;
    tp2.what = "tp2 load with automatic checkpoint stores";
    for (int rank : {0, 1}) {
        brt::RankNeed n;
        n.rank = rank;
        n.card = rank ? 9 : 3;
        n.vram_committed = 10 * GiB;
        n.checkpoint_pin_bound = 3 * GiB;
        tp2.ranks.push_back(n);
    }
    const brt::Admission a = l.reserve(1, tp2, one_card(l.epoch()), 0);
    REQUIRE(a.ok);
    const brt::Admission b = l.reserve(2, pins(1 * GiB), one_card(l.epoch()), 0);   /* unrelated, held */
    REQUIRE(b.ok);
    const std::string b0 = line_print(l, b.id, 0);
    std::string why;
    REQUIRE(l.realize(rz(1, a.id, 0, brt::Kind::VramCommitted, 10 * GiB, "vram"), &why));
    REQUIRE(l.reconcile_checkpoint_bound(ck(1, a.id, a.generation, 0, hb::Bytes::known(2 * GiB)), &why));
    const brt::LoanGrant g = l.lend(kv_loan(1, a.id, 1, 4 * GiB));   /* the KV cache lends to the slab */
    REQUIRE(g.ok);
    CHECK_EQ(l.totals().pins(), 3 * GiB + 1 * GiB);   /* rank 1's bound and B's pool */

    /* Neither a wrong owner nor a blocked retirement can discard rank 1's protection. */
    const std::string lent = ck_print(l);
    CHECK(!l.rollback(brt::Caller{2}, a.id, &why));
    CHECK(!l.retire(brt::Caller{2}, a.id, &why));
    CHECK(!l.retire(brt::Caller{1}, a.id, &why));
    CHECK_EQ(l.retire_session(1), std::size_t{0});
    CHECK_EQ(ck_print(l), lent);

    /* Rank 1 fails before its store opens: roll back. Its unreconciled bound goes with what else
     * was never real; rank 0's reconciled store, its VRAM and the loan stay until retire. */
    const auto before_drop = l.epoch();
    REQUIRE(l.rollback(brt::Caller{1}, a.id, &why));
    CHECK_EQ(l.epoch(), before_drop + 1);   /* the ledger cannot know whether rank 1 opened */
    REQUIRE(l.find(a.id));
    CHECK(l.find(a.id)->state == brt::ResState::Retiring);
    CHECK_EQ(l.totals().pins(), 1 * GiB);   /* B's alone */
    {
        const brt::View v = l.view();
        const brt::Line* r0 = line_of(v, a.id, 0);
        const brt::Line* r1 = line_of(v, a.id, 1);
        REQUIRE(r0 && r1);
        CHECK_EQ(r0->realized[kPinned], 2 * GiB);
        CHECK_EQ(r0->released[kPinned], 1 * GiB);
        CHECK_EQ(r0->realized[kVram], 10 * GiB);
        CHECK_EQ(r0->lent[kVram], 4 * GiB);
        CHECK_EQ(r1->held[kPinned], std::int64_t{0});
        CHECK_EQ(r1->checkpoint_bound, std::int64_t{0});
        CHECK_EQ(r1->checkpoint_bound_granted, 3 * GiB);
        CHECK(r1->checkpoint_event.empty());
        CHECK_EQ(v.totals.lent[kVram], 4 * GiB);
    }
    CHECK_EQ(line_print(l, b.id, 0), b0);

    /* A late reconcile after the rollback has nothing to complete: refused, changing nothing. */
    const std::string rolled = ck_print(l);
    CHECK(!l.reconcile_checkpoint_bound(ck(1, a.id, a.generation, 1, hb::Bytes::known(0)), &why));
    CHECK(has(why, "rollback"));
    CHECK(!l.reconcile_checkpoint_bound(ck(1, a.id, a.generation, 1, hb::Bytes::known(3 * GiB)), &why));
    CHECK(!l.realize(rz(1, a.id, 1, brt::Kind::Pinned, 1, "checkpoint-store"), &why));
    CHECK_EQ(ck_print(l), rolled);

    /* The loan is outstanding: no retire until it comes back. */
    CHECK(!l.retire(brt::Caller{1}, a.id, &why));
    CHECK(has(why, "still lends"));
    brt::RecallTicket t;
    REQUIRE(l.begin_recall(brt::Caller{1}, g.id, &t, &why));
    REQUIRE(l.complete_recall(brt::Caller{1}, t.id, t.fence, 4 * GiB, &why));
    REQUIRE(l.retire(brt::Caller{1}, a.id, &why));
    CHECK_EQ(l.epoch(), before_drop + 1);   /* neither rank has an outstanding bound now */
    CHECK(!l.reconcile_checkpoint_bound(ck(1, a.id, a.generation, 0, hb::Bytes::known(2 * GiB)), &why));
    CHECK(has(why, "stale reconcile"));
    const brt::Totals tt = l.totals();
    CHECK_EQ(tt.held[kPinned], 1 * GiB);   /* B's, untouched */
    CHECK_EQ(tt.pins(), 1 * GiB);
    CHECK_EQ(tt.loans, std::size_t{0});
    CHECK_EQ(line_print(l, b.id, 0), b0);
}

TEST(checkpoint_bound_untagged_requests_are_unchanged_and_lower_bounds_stay_refused) {
    std::string why;
    /* No tagged component: the line carries none, and the reconcile has nothing to complete. */
    {
        brt::Ledger l;
        l.open(1);
        const brt::Admission a = l.reserve(1, pins(2 * GiB), one_card(l.epoch()), 0);
        REQUIRE(a.ok);
        const brt::View v = l.view();
        const brt::Line* ln = line_of(v, a.id, 0);
        REQUIRE(ln);
        CHECK_EQ(ln->checkpoint_bound, std::int64_t{0});
        CHECK_EQ(ln->checkpoint_bound_granted, std::int64_t{0});
        CHECK_EQ(ln->checkpoint_actual, std::int64_t{-1});
        CHECK(!l.reconcile_checkpoint_bound(ck(1, a.id, a.generation, 0, hb::Bytes::known(0)), &why));
        CHECK(has(why, "no tagged"));
        CHECK(l.realize(rz(1, a.id, 0, brt::Kind::Pinned, 2 * GiB, "pool"), &why));   /* all of it, as before */
    }
    /* The bound is charged exactly as the same bytes of ordinary pins, at the pin cap's boundary
     * (31 GiB after staging) and against a process-per-card job's pin room. */
    for (const std::int64_t total : {31 * GiB, 31 * GiB + 1}) {
        brt::Ledger t, o;
        t.open(1);
        o.open(1);
        const brt::Admission at = t.plan(1, ck_pins(5 * GiB, total - 5 * GiB), one_card(t.epoch()));
        const brt::Admission ao = o.plan(1, pins(total), one_card(o.epoch()));
        CHECK_EQ(at.ok, ao.ok);
        CHECK_EQ(at.code, ao.code);
        CHECK_EQ(at.ok, total == 31 * GiB);
        brt::Capacity job = one_card(t.epoch());
        job.job_pin_room = hb::Bytes::known(31 * GiB);
        const brt::Admission jt = t.reserve(1, ck_pins(5 * GiB, total - 5 * GiB), job, 0);
        const brt::Admission jo = o.reserve(1, pins(total), job, 0);
        CHECK_EQ(jt.ok, jo.ok);
        CHECK_EQ(jt.code, jo.code);
    }
    /* A request whose pins are a lower bound is refused whatever it tags; a dry plan only marks it. */
    {
        brt::Ledger l;
        l.open(1);
        brt::Request lb = ck_pins(1 * GiB, 4 * GiB);
        lb.pins_lower_bound = true;
        lb.pins_unrecorded = {"checkpoint_pins"};
        const std::string idle = ck_print(l);
        const brt::Admission r = l.reserve(1, lb, one_card(l.epoch()), 0);
        CHECK(!r.ok && r.code == "incomplete-request");
        CHECK(r.pins_lower_bound);
        CHECK_EQ(ck_print(l), idle);
        const brt::Admission p = l.plan(1, lb, one_card(l.epoch()));
        CHECK(p.ok && p.pins_lower_bound);
    }
    /* A negative bound is invalid, an overflowing one overflow, in the plan and the grant. */
    {
        brt::Ledger l;
        l.open(1);
        const std::string idle = ck_print(l);
        CHECK_EQ(l.plan(1, ck_pins(1 * GiB, -1), one_card(l.epoch())).code, std::string("invalid"));
        CHECK_EQ(l.reserve(1, ck_pins(1 * GiB, -1), one_card(l.epoch()), 0).code, std::string("invalid"));
        CHECK_EQ(l.reserve(1, ck_pins(INT64_MAX, 1), one_card(l.epoch()), 0).code, std::string("overflow"));
        CHECK_EQ(l.reserve(1, ck_pins(1, INT64_MAX), one_card(l.epoch()), 0).code, std::string("overflow"));
        CHECK_EQ(ck_print(l), idle);
    }
}

TEST(checkpoint_bound_grant_is_exception_safe_and_the_retry_matches) {
    brt::Ledger base;
    base.open(1);
    const brt::Capacity c = one_card(base.epoch());
    const brt::Request req = ck_pins(2 * GiB, 3 * GiB);
    brt::Ledger control = base;
    std::size_t points = 0;
    const brt::Admission want =
        brt::LedgerTestAccess::reserve_probed(control, 1, req, c, 0, [&](std::size_t n) { points = n + 1; });
    REQUIRE(want.ok);
    REQUIRE(points > 0);
    const std::string granted = ck_print(control);
    const std::string idle = ck_print(base);
    for (std::size_t k = 0; k < points; ++k) {
        brt::Ledger trial = base;
        bool threw = false;
        try {
            brt::LedgerTestAccess::reserve_probed(trial, 1, req, c, 0, [&](std::size_t n) {
                if (n == k) throw std::bad_alloc();
            });
        } catch (const std::bad_alloc&) {
            threw = true;
        }
        CHECK(threw);
        CHECK_EQ(ck_print(trial), idle);   /* no tagged bound, id or generation left behind */
        const brt::Admission again = trial.reserve(1, req, c, 0);
        REQUIRE(again.ok);
        CHECK_EQ(again.id, want.id);
        CHECK_EQ(again.generation, want.generation);
        CHECK_EQ(ck_print(trial), granted);
    }
}

TEST(checkpoint_bound_host_gates_quiesced_realization_and_concurrent_replays_apply_once) {
    Started s;
    std::string why;
    const brt::SessionId sid = s.h.open_session(&why);
    brt::Request req = ck_pins(0, 4 * GiB);
    brt::RankNeed r1;
    r1.rank = 1;
    r1.card = 9;
    r1.checkpoint_pin_bound = 4 * GiB;
    req.ranks.push_back(r1);
    const brt::Admission a = brt::HostTestAccess::reserve(s.h, sid, req, s.cap());
    REQUIRE(a.ok);

    /* Concurrent callbacks for rank 0, the same and altered: exactly one is accepted. */
    std::atomic<int> accepted{0};
    std::vector<std::thread> threads;
    for (int i = 0; i < 8; ++i)
        threads.emplace_back([&, i] {
            const std::int64_t size = (i % 2) ? 1 * GiB : 2 * GiB;
            if (s.h.reconcile_checkpoint_bound(ck(sid, a.id, a.generation, 0, hb::Bytes::known(size))))
                ++accepted;
        });
    for (auto& t : threads) t.join();
    CHECK_EQ(accepted.load(), 1);
    {
        const auto v = s.h.view();
        const brt::Line* ln = line_of(*v, a.id, 0);
        REQUIRE(ln);
        CHECK_EQ(ln->held[kPinned], std::int64_t{0});
        CHECK_EQ(ln->realized[kPinned] + ln->released[kPinned], 4 * GiB);
        CHECK(ln->checkpoint_actual == 1 * GiB || ln->checkpoint_actual == 2 * GiB);
        CHECK_EQ(ln->realized[kPinned], ln->checkpoint_actual);
    }

    /* After the stop nothing becomes real; a genuine zero still gives the bound back, and an
     * unknown size is refused in every state. */
    std::size_t abandoned = 0;
    REQUIRE(s.h.stop(&abandoned));
    CHECK_EQ(abandoned, std::size_t{1});
    const std::string stopped = fingerprint(*s.h.view());
    CHECK(!s.h.reconcile_checkpoint_bound(ck(sid, a.id, a.generation, 1, hb::Bytes::known(1 * GiB)), &why));
    CHECK(has(why, "nothing becomes real"));
    CHECK(!s.h.reconcile_checkpoint_bound(ck(sid, a.id, a.generation, 1, hb::Bytes::unknown()), &why));
    CHECK(has(why, "unknown"));
    CHECK_EQ(fingerprint(*s.h.view()), stopped);
    REQUIRE(s.h.reconcile_checkpoint_bound(ck(sid, a.id, a.generation, 1, hb::Bytes::known(0)), &why));
    CHECK_EQ(s.h.view()->totals.pins(), std::int64_t{0});
    CHECK_EQ(line_of(*s.h.view(), a.id, 1)->released[kPinned], 4 * GiB);
    /* The abandoned session's record clears on a late retire, with nothing left charged. */
    REQUIRE(s.h.retire(brt::Caller{sid}, a.id, &why));
    CHECK(s.h.view()->reservations.empty());
}

TEST(checkpoint_bound_stop_preserves_multiple_bounds_until_one_late_retirement) {
    Started s;
    FakeSource src;
    std::string why;
    const auto a = s.h.open_session(&why), b = s.h.open_session(&why);
    auto req = ck_pins(0, 2 * GiB);
    req.ranks.push_back(ck_pins(0, 3 * GiB, 1, 9).ranks.front());
    const auto grant = s.h.admit_live(a, req, src).admission;
    REQUIRE(grant.ok);
    const auto epoch = s.h.live_epoch();
    src.during = [&] { CHECK(s.h.stop()); };
    const auto stopped = s.h.admit_live(b, pins(1), src);
    CHECK(!stopped.admission.ok && stopped.admission.code == "not-running" && stopped.admission.id == 0);
    CHECK_EQ(s.h.abandoned_sessions(), std::size_t{1});
    CHECK_EQ(s.h.view()->totals.pins(), 5 * GiB);
    CHECK_EQ(s.h.live_epoch(), epoch);
    const auto abandoned = fingerprint(*s.h.view());
    CHECK(!s.h.rollback(brt::Caller{a}, grant.id, &why));
    CHECK(!s.h.retire(brt::Caller{b}, grant.id, &why));
    CHECK_EQ(fingerprint(*s.h.view()), abandoned);
    CHECK_EQ(s.h.retire_session(a), std::size_t{1});
    CHECK_EQ(s.h.abandoned_sessions(), std::size_t{0});
    CHECK(s.h.view()->reservations.empty());
    CHECK_EQ(s.h.live_epoch(), epoch + 1);
    CHECK_EQ(s.h.retire_session(a), std::size_t{0});
    CHECK_EQ(s.h.live_epoch(), epoch + 1);
}

TEST(checkpoint_bound_epoch_exhaustion_never_reuses_a_stamp_or_blocks_cleanup) {
    brt::Ledger l;
    l.open(1);
    std::string why;
    brt::LedgerEpochTestAccess::seed_last_usable_epoch(l);
    const auto last = one_card(l.epoch());
    const auto a = l.reserve(1, ck_pins(0, GiB), last, 0);
    const auto b = l.reserve(1, ck_pins(0, GiB), last, 0);
    auto req = ck_pins(GiB, GiB);
    req.sections.push_back({kTable, GiB, true});
    const auto c = l.reserve(1, req, last, 0);
    REQUIRE(a.ok && b.ok && c.ok);
    REQUIRE(l.rollback(brt::Caller{1}, a.id, &why));
    constexpr auto top = std::numeric_limits<std::uint64_t>::max();
    REQUIRE_EQ(l.epoch(), top);
    const auto exhausted = one_card(top);
    const auto before = ck_print(l);
    CHECK_EQ(l.reserve(1, pins(1), last, 0).code, std::string("stale-capacity"));
    CHECK_EQ(l.plan(1, pins(1), exhausted).code, std::string("overflow"));
    CHECK_EQ(l.preflight(pins(1), exhausted).code, std::string("overflow"));
    const auto refused = l.reserve(1, pins(1), exhausted, 0);
    CHECK(!refused.ok && !refused.id && refused.code == "overflow");
    CHECK_EQ(ck_print(l), before);

    /* All other transfers on existing grants still complete at saturation. */
    REQUIRE(l.retire(brt::Caller{1}, b.id, &why));
    CHECK_EQ(l.epoch(), top);
    REQUIRE(l.realize(rz(1, c.id, 0, brt::Kind::Pinned, GiB, "pool"), &why));
    CHECK_EQ(l.epoch(), top);
    REQUIRE(l.realize_section(brt::Caller{1}, c.id, kTable, incarnation(l, c.id, kTable), &why));
    CHECK_EQ(l.epoch(), top);
    REQUIRE(l.reconcile_checkpoint_bound(ck(1, c.id, c.generation, 0, hb::Bytes::known(GiB)), &why));
    CHECK_EQ(l.epoch(), top);
    CHECK_EQ(l.retire_session(1), std::size_t{1});
    CHECK(l.view().reservations.empty());
    CHECK_EQ(l.reserve(1, pins(1), exhausted, 0).code, std::string("overflow"));
}

/* ------------------------------------------------------------------ shutdown and the host */

TEST(host_stop_closes_empty_sessions_and_keeps_obligations_visible) {
    Started s;
    std::string why;
    const brt::SessionId owner = s.h.open_session(&why);      /* holds a load and lends from it */
    const brt::SessionId borrower = s.h.open_session(&why);   /* holds nothing, borrows */
    const brt::SessionId idle = s.h.open_session(&why);       /* open, never reserved */
    const brt::SessionId done = s.h.open_session(&why);       /* reserved and retired, still open */
    const brt::SessionId spent = s.h.open_session(&why);      /* rolled back to nothing, still open */
    const brt::Admission ro = brt::HostTestAccess::reserve(s.h, owner, load(10 * GiB), s.cap());
    REQUIRE(ro.ok);
    REQUIRE(s.h.realize(rz(owner, ro.id, 0, brt::Kind::VramCommitted, 10 * GiB, "vram"), &why));
    const brt::LoanGrant g = s.h.lend(kv_loan(owner, ro.id, borrower, 4 * GiB));
    REQUIRE(g.ok);
    const brt::Admission rd = brt::HostTestAccess::reserve(s.h, done, pins(1 * GiB), s.cap());
    REQUIRE(rd.ok);
    REQUIRE(s.h.retire(brt::Caller{done}, rd.id, &why));
    const brt::Admission rs = brt::HostTestAccess::reserve(s.h, spent, pins(1 * GiB), s.cap());
    REQUIRE(rs.ok);
    REQUIRE(s.h.rollback(brt::Caller{spent}, rs.id, &why));

    std::size_t abandoned = 99;
    CHECK(s.h.stop(&abandoned));
    CHECK_EQ(abandoned, std::size_t{2});   /* the owner and the borrower still owe something */
    CHECK_EQ(s.h.abandoned_sessions(), std::size_t{2});
    CHECK_EQ(s.h.open_sessions(), std::size_t{0});
    const auto v = s.h.view();
    CHECK(state_of(*v, owner) == brt::SessionState::Abandoned);
    CHECK(state_of(*v, borrower) == brt::SessionState::Abandoned);
    CHECK(state_of(*v, idle) == brt::SessionState::Closed);
    CHECK(state_of(*v, done) == brt::SessionState::Closed);
    CHECK(state_of(*v, spent) == brt::SessionState::Closed);
    /* The obligations stay visible: the owner's reservation, its realized VRAM and the loan. */
    REQUIRE(v->reservations.size() == 1);
    CHECK(v->reservations[0].state == brt::ResState::Retiring);
    CHECK_EQ(line_of(*v, ro.id, 0)->realized[kVram], 10 * GiB);
    REQUIRE(v->loans.size() == 1);
    CHECK(v->loans[0].abandoned && v->loans[0].state == brt::LoanState::Recalling);
    CHECK_EQ(v->totals.lent[kVram], 4 * GiB);
    /* A repeated stop changes nothing; a closed session is not reopened or closed again. */
    CHECK(s.h.stop(&abandoned));
    CHECK_EQ(abandoned, std::size_t{0});
    CHECK_EQ(s.h.view()->generation, v->generation);
    CHECK(!s.h.close_session(idle, &why));
    CHECK(has(why, "is not open"));
    CHECK_EQ(s.h.retire_session(idle), std::size_t{0});
    CHECK(state_of(*s.h.view(), idle) == brt::SessionState::Closed);
    /* The owner cannot retire while the loan is out; the late completion settles the borrower,
     * then the late retire settles the owner. */
    CHECK_EQ(s.h.retire_session(owner), std::size_t{0});
    CHECK_EQ(s.h.abandoned_sessions(), std::size_t{2});
    CHECK(s.h.complete_recall(brt::Caller{owner}, g.id, v->loans[0].fence, 4 * GiB, &why));
    CHECK_EQ(s.h.abandoned_sessions(), std::size_t{1});
    CHECK(state_of(*s.h.view(), borrower) == brt::SessionState::Closed);
    CHECK_EQ(s.h.retire_session(owner), std::size_t{1});
    CHECK_EQ(s.h.abandoned_sessions(), std::size_t{0});
    const auto end = s.h.view();
    CHECK(end->reservations.empty() && end->loans.empty() && end->sections.empty());
    for (const auto& x : end->sessions) CHECK(x.state == brt::SessionState::Closed);
    for (std::size_t k = 0; k < brt::kKinds; ++k) CHECK_EQ(end->totals.held[k], std::int64_t{0});
}

TEST(host_section_completion_and_unused_release_once_under_concurrency_and_after_stop) {
    Started s;
    std::string why;
    const brt::SessionId a = s.h.open_session(&why);
    brt::Request q = pins(0);
    q.what = "load";
    q.ranks[0].misc = 8 * GiB;
    q.ranks[0].pageable = 4 * GiB;
    q.sections.push_back({kMb, GiB / 2, true, kPipe});
    const brt::Admission ra = brt::HostTestAccess::reserve(s.h, a, q, s.cap());
    REQUIRE(ra.ok);
    /* The section's incarnation is read from the reservation's record after the grant. */
    const std::uint64_t inc = incarnation(*s.h.view(), ra.id, kMb);
    REQUIRE(inc != 0);
    CHECK(!s.h.realize_section(brt::Caller{a}, ra.id, kMb, inc + 1, &why));
    CHECK(has(why, "stale callback"));

    /* Eight threads complete the same section and replay the same scratch release: one each wins. */
    constexpr int kThreads = 8;
    std::atomic<int> realized{0}, released{0};
    std::vector<std::thread> threads;
    for (int i = 0; i < kThreads; ++i)
        threads.emplace_back([&] {
            if (s.h.realize_section(brt::Caller{a}, ra.id, kMb, inc)) ++realized;
            if (s.h.release_unused(unused(a, ra.id, brt::Kind::Pageable, 1 * GiB, "relay-scratch"))) ++released;
        });
    for (auto& t : threads) t.join();
    CHECK_EQ(realized.load(), 1);
    CHECK_EQ(released.load(), 1);
    const auto v = s.h.view();
    CHECK_EQ(v->totals.held[kPageable], 3 * GiB);
    CHECK_EQ(v->totals.sections_pinned, std::int64_t{0});
    CHECK_EQ(v->epoch, s.h.live_epoch());

    /* The host stops mid-load: the session still holds, so it is abandoned and stays charged. */
    std::size_t abandoned = 0;
    CHECK(s.h.stop(&abandoned));
    CHECK_EQ(abandoned, std::size_t{1});
    CHECK(!s.h.realize_section(brt::Caller{a}, ra.id, kMb, inc, &why));   /* nothing becomes real after quiesce */
    CHECK(has(why, "quiesced"));
    /* A late release of what never became real only lowers the abandoned charge. */
    const auto epoch = s.h.live_epoch();
    CHECK(s.h.release_unused(unused(a, ra.id, brt::Kind::Misc, 8 * GiB, "loader-misc"), &why));
    CHECK(!s.h.release_unused(unused(a, ra.id, brt::Kind::Misc, 8 * GiB, "loader-misc"), &why));
    CHECK_EQ(s.h.live_epoch(), epoch);
    CHECK_EQ(s.h.view()->totals.held[kMisc], std::int64_t{0});
    CHECK_EQ(s.h.view()->totals.held[kPageable], 3 * GiB);   /* still owed: still shown */
    CHECK_EQ(s.h.abandoned_sessions(), std::size_t{1});
    CHECK(s.h.retire(brt::Caller{a}, ra.id, &why));
    CHECK_EQ(s.h.abandoned_sessions(), std::size_t{0});
    CHECK(s.h.view()->sections.empty());
    CHECK(!s.h.release_unused(unused(a, ra.id, brt::Kind::Pageable, 1, "late"), &why));
    CHECK(has(why, "stale release"));
}

/* ------------------------------------------------------------------ the admission gate */

/* A one-rank request on `card` that commits `committed` bytes of VRAM and reserves `reserved`
 * bytes of address space, and nothing else. */
brt::Request on_card(int card, std::int64_t committed, std::int64_t reserved = 0, int rank = 0) {
    brt::Request r;
    r.what = "gate";
    brt::RankNeed n;
    n.rank = rank;
    n.card = card;
    n.vram_committed = committed;
    n.vram_reserved = reserved;
    r.ranks.push_back(n);
    return r;
}

/* Everything a refusal must leave as it was: generation and epoch, every session's state and
 * reservations, every reservation's state and lines, the sections, the loans and the totals. */
void check_unmutated(const brt::View& before, const brt::View& after) {
    check_no_trace(before, after);
    CHECK_EQ(after.epoch, before.epoch);
    CHECK_EQ(after.discarded_sessions, before.discarded_sessions);
    REQUIRE_EQ(after.sessions.size(), before.sessions.size());
    for (std::size_t i = 0; i < before.sessions.size(); ++i) {
        CHECK_EQ(after.sessions[i].id, before.sessions[i].id);
        CHECK(after.sessions[i].state == before.sessions[i].state);
        CHECK_EQ(after.sessions[i].closed_order, before.sessions[i].closed_order);
        CHECK(after.sessions[i].reservations == before.sessions[i].reservations);
    }
    REQUIRE_EQ(after.reservations.size(), before.reservations.size());
    for (std::size_t i = 0; i < before.reservations.size(); ++i) {
        const brt::Reservation& a = after.reservations[i];
        const brt::Reservation& b = before.reservations[i];
        CHECK_EQ(a.id, b.id);
        CHECK(a.state == b.state);
        REQUIRE_EQ(a.lines.size(), b.lines.size());
        for (std::size_t j = 0; j < b.lines.size(); ++j) {
            CHECK_EQ(a.lines[j].card, b.lines[j].card);
            CHECK(a.lines[j].held == b.lines[j].held);
            CHECK(a.lines[j].realized == b.lines[j].realized);
            CHECK(a.lines[j].lent == b.lines[j].lent);
        }
    }
    CHECK_EQ(after.sections.size(), before.sections.size());
    CHECK_EQ(after.loans.size(), before.loans.size());
    for (std::size_t k = 0; k < brt::kKinds; ++k) CHECK_EQ(after.totals.lent[k], before.totals.lent[k]);
    CHECK_EQ(after.totals.sections_pinned, before.totals.sections_pinned);
    CHECK_EQ(after.totals.sections_pageable, before.totals.sections_pageable);
    CHECK_EQ(after.totals.section_views_pinned, before.totals.section_views_pinned);
}

/* A card reading no grant may commit VRAM on, made from one_card's: the card the request names,
 * how the reading is spoiled, the reason a dry estimate lists, the code of Ledger::reserve and
 * the snapshot grant, and the code of admit_live (whose capture refuses most of them first). */
struct BadCard {
    const char*                         name;
    int                                 card;
    std::function<void(brt::Capacity&)> spoil;
    const char*                         reason;
    const char*                         code;
    const char*                         live;
};

std::vector<BadCard> bad_cards() {
    return {
        {"unidentified", -1, [](brt::Capacity&) {}, "card-not-identified", "invalid", "invalid"},
        {"missing", 5, [](brt::Capacity&) {}, "vram-not-read", "unknown-vram", "partial-capture"},
        {"unknown", 3, [](brt::Capacity& c) { c.cards[0].vram_free = hb::Bytes::unknown(); }, "vram-not-read",
         "unknown-vram", "unknown-vram"},
        {"unbounded", 3, [](brt::Capacity& c) { c.cards[0].vram_free = hb::Bytes::unbounded(); }, "vram-unbounded",
         "unknown-vram", "unknown-vram"},
        {"negative", 3, [](brt::Capacity& c) { c.cards[0].vram_free = hb::Bytes{hb::State::Known, -1}; },
         "vram-negative", "invalid", "capture-failed"},
        {"duplicate", 3, [](brt::Capacity& c) { c.cards.push_back({3, hb::Bytes::known(31 * GiB)}); },
         "vram-duplicate", "invalid", "partial-capture"},
    };
}

TEST(gate_vram_commitment_needs_a_usable_card_reading_address_reservation_does_not) {
    constexpr auto kReserved = static_cast<std::size_t>(brt::Kind::VramReserved);
    for (const BadCard& b : bad_cards()) {
        /* The pure account: the dry estimate decides the rest and marks the card; the grant
         * refuses, still names the card, and changes nothing. */
        {
            brt::Ledger l;
            l.open(1);
            brt::Capacity c = one_card(l.epoch());
            b.spoil(c);
            const brt::View before = l.view();
            const brt::Admission dry = l.plan(1, on_card(b.card, 1 * GiB), c);
            CHECK(dry.ok);
            CHECK(dry.unverified_cards == std::vector<int>{b.card});
            CHECK(dry.unverified_reasons == std::vector<std::string>{b.reason});
            const brt::Admission g = l.reserve(1, on_card(b.card, 1 * GiB), c, 0);
            CHECK(!g.ok && g.id == 0);
            CHECK_EQ(g.code, std::string(b.code));
            CHECK(g.unverified_cards == std::vector<int>{b.card});
            CHECK(g.unverified_reasons == std::vector<std::string>{b.reason});
            CHECK(has(g.text, "no finite card reading"));
            check_unmutated(before, l.view());
            /* Address space is not physical: the same card, only reserved, needs no reading. */
            const brt::Admission addr = l.reserve(1, on_card(b.card, 0, 64 * GiB), c, 0);
            CHECK(addr.ok && addr.unverified_cards.empty());
            CHECK_EQ(l.totals().held[kReserved], 64 * GiB);
            CHECK_EQ(l.totals().held[kVram], std::int64_t{0});
        }
        /* Through the host: the snapshot grant on the same reading, then a live capture of it. */
        {
            Started s;
            std::string why;
            const brt::SessionId a = s.h.open_session(&why);
            brt::Capacity c = s.cap();
            b.spoil(c);
            const auto before = s.h.view();
            const brt::Admission hr = brt::HostTestAccess::reserve(s.h, a, on_card(b.card, 1 * GiB), c);
            CHECK(!hr.ok);
            CHECK_EQ(hr.code, std::string(b.code));
            CHECK(hr.unverified_cards == std::vector<int>{b.card});
            check_unmutated(*before, *s.h.view());
            FakeSource src;
            read_as(src, c);
            const brt::LiveAdmission lr = s.h.admit_live(a, on_card(b.card, 1 * GiB), src);
            CHECK(!lr.admission.ok && lr.admission.id == 0);
            CHECK_EQ(lr.admission.code, std::string(b.live));
            check_unmutated(*before, *s.h.view());
            /* A live address reservation asks for no card at all. */
            const int card_reads = src.card_reads.load();
            const brt::LiveAdmission la = s.h.admit_live(a, on_card(b.card, 0, 64 * GiB), src);
            CHECK(la.admission.ok && la.admission.unverified_cards.empty());
            CHECK_EQ(src.card_reads.load(), card_reads);
            REQUIRE(!src.asks.empty());
            CHECK(src.asks.back().cards.empty());
            CHECK_EQ(s.h.view()->totals.held[kReserved], 64 * GiB);
            CHECK_EQ(s.h.view()->totals.held[kVram], std::int64_t{0});
        }
    }

    /* One unbounded card and one good one in a request: the estimate lists only card 9, and a
     * known card that is short still refuses [vram] with card 9 listed; the grant refuses the whole
     * request and names card 9 with its reason. */
    brt::Ledger l;
    l.open(1);
    brt::Capacity c = one_card(l.epoch());
    c.cards[1].vram_free = hb::Bytes::unbounded();   /* card 9 */
    brt::Request two = on_card(9, 1, 0, 0);
    two.ranks.push_back(on_card(3, 30 * GiB, 0, 1).ranks[0]);
    const brt::Admission dry = l.plan(1, two, c);
    CHECK(dry.ok && dry.unverified_cards == std::vector<int>{9});
    two.ranks[1].vram_committed = 32 * GiB;   /* past card 3's 31 GiB */
    const brt::Admission over = l.plan(1, two, c);
    CHECK_EQ(over.code, std::string("vram"));
    CHECK(over.unverified_cards == std::vector<int>{9});
    two.ranks[1].vram_committed = 30 * GiB;
    const brt::View before = l.view();
    const brt::Admission g = l.reserve(1, two, c, 0);
    CHECK(!g.ok && g.code == "unknown-vram" && g.unverified_cards == std::vector<int>{9});
    CHECK(has(g.text, "pci-bus:9 (vram-unbounded)"));
    check_unmutated(before, l.view());
    c.cards[1].vram_free = hb::Bytes::known(1);   /* read: exactly enough */
    CHECK(l.reserve(1, two, c, 0).ok);
}

TEST(gate_pins_known_inputs_are_granted_and_incomplete_inputs_only_planned) {
    const brt::Capacity roomy = machine(34 * GiB, 1, 100 * GiB, 0);
    /* one_rank records no checkpoint slot and no host arena as a known 0. */
    const brt::EngineInputs known = one_rank(4 * GiB, 2 * GiB, 10 * GiB);
    const brt::EngineInputs ck = [&] {
        brt::EngineInputs e = known;
        e.checkpoint_pins = {true, 1 * GiB};
        return e;
    }();
    const brt::EngineInputs unrec = [&] {
        brt::EngineInputs e = known;
        e.checkpoint_pins = {};
        return e;
    }();
    const brt::EngineInputs neither = [&] {
        brt::EngineInputs e = known;
        e.checkpoint_pins = {};
        e.activation_pins = {};
        return e;
    }();

    /* Known inputs, a known 0 included: complete, carried as complete, granted by every entry. */
    for (const brt::EngineInputs* e : {&known, &ck}) {
        brt::DryPlan p;
        REQUIRE(brt::to_request(e->view(), &p));
        CHECK(!p.pins_lower_bound && !p.request.pins_lower_bound && p.request.pins_unrecorded.empty());
        CHECK_EQ(across(*e, roomy, hb::Policy{}).str(), every_call("", 4));
    }

    /* Not recorded: the dry estimate still decides and says so; nothing grants it, and the live
     * path reads nothing for it. */
    for (const brt::EngineInputs* e : {&unrec, &neither}) {
        Started s;
        std::string why;
        const brt::SessionId a = s.h.open_session(&why);
        const auto before = s.h.view();
        const brt::DryPlan pi = s.h.dry_plan(a, e->view(), stamped(s.h, roomy));
        const brt::DryPlan pe = s.h.dry_plan(a, *e, stamped(s.h, roomy));
        CHECK(pi.ok && pe.ok);
        CHECK(pi.pins_lower_bound && pi.request.pins_lower_bound && pe.request.pins_lower_bound);
        REQUIRE(!pi.request.pins_unrecorded.empty());
        CHECK_EQ(pi.request.pins_unrecorded.front(), std::string("checkpoint_pins"));
        CHECK_EQ(pi.request.pins_unrecorded.size(), e == &neither ? std::size_t{2} : std::size_t{1});
        const brt::Admission pl = s.h.plan(a, pi.request, stamped(s.h, roomy));
        CHECK(pl.ok && pl.pins_lower_bound && pl.id == 0);

        brt::Ledger l;
        l.open(1);
        brt::Capacity c = roomy;
        c.epoch = l.epoch();
        const brt::View lb = l.view();
        const brt::Admission lr = l.reserve(1, pi.request, c, 0);
        CHECK(!lr.ok && lr.code == "incomplete-request" && lr.pins_lower_bound && lr.id == 0);
        CHECK(has(lr.text, "checkpoint_pins"));
        check_unmutated(lb, l.view());

        const brt::Admission hr = brt::HostTestAccess::reserve(s.h, a, pi.request, stamped(s.h, roomy));
        CHECK(!hr.ok && hr.code == "incomplete-request");
        FakeSource src;
        read_as(src, roomy);
        const brt::LiveAdmission lv = s.h.admit_live(a, pi.request, src);
        CHECK(!lv.admission.ok && lv.admission.code == "incomplete-request" && lv.admission.pins_lower_bound);
        CHECK(lv.ticket.id == 0 && !lv.captured);
        CHECK_EQ(src.reads(), 0);
        check_unmutated(*before, *s.h.view());

        /* Recorded, as a known 0, the same load is granted. */
        brt::EngineInputs fixed = *e;
        fixed.checkpoint_pins = {true, 0};
        fixed.activation_pins = {true, 0};
        CHECK(s.h.admit_live(a, request_of(fixed), src).admission.ok);
    }

    /* A raw request that never carried these costs is complete and granted; one that names an
     * unrecorded input without the flag is a lower bound all the same. */
    brt::Ledger l;
    l.open(1);
    brt::Capacity c = roomy;
    c.epoch = l.epoch();
    CHECK(l.reserve(1, pins(1 * GiB), c, 0).ok);
    brt::Request named = pins(1 * GiB);
    named.pins_unrecorded = {"activation_pins"};
    const brt::View before = l.view();
    const brt::Admission r = l.reserve(1, named, c, 0);
    CHECK(!r.ok && r.code == "incomplete-request" && has(r.text, "activation_pins"));
    check_unmutated(before, l.view());
    const brt::Admission p = l.plan(1, named, c);
    CHECK(p.ok && p.pins_lower_bound);
}

TEST(gate_refusals_leave_a_populated_ledger_exactly_as_it_was) {
    Started s;
    std::string why;
    const brt::SessionId a = s.h.open_session(&why);
    const brt::SessionId b = s.h.open_session(&why);
    /* Something of everything: a grant with real and held bytes, a shared section and a loan. */
    brt::Request base = load(10 * GiB, 2 * GiB);
    base.sections.push_back({"Local\\Brilliance-pipe-gate-rows", std::int64_t{64} << 20, true, kPipe});
    const brt::Admission g = brt::HostTestAccess::reserve(s.h, a, base, s.cap());
    REQUIRE(g.ok);
    REQUIRE(s.h.realize(rz(a, g.id, 0, brt::Kind::VramCommitted, 4 * GiB, "vram"), &why));
    REQUIRE(s.h.lend(kv_loan(a, g.id, b, 1 * GiB)).ok);
    const auto before = s.h.view();
    REQUIRE(before->sections.size() == std::size_t{1});
    REQUIRE(before->loans.size() == std::size_t{1});

    for (const BadCard& bc : bad_cards()) {
        brt::Capacity c = s.cap();
        bc.spoil(c);
        const brt::Admission hr = brt::HostTestAccess::reserve(s.h, b, on_card(bc.card, 1), c);
        CHECK_EQ(hr.code, std::string(bc.code));
        FakeSource src;
        read_as(src, c);
        CHECK_EQ(s.h.admit_live(b, on_card(bc.card, 1), src).admission.code, std::string(bc.live));
        const brt::Admission dry = s.h.plan(b, on_card(bc.card, 1), c);   /* the estimate still decides */
        CHECK(dry.ok && dry.unverified_cards == std::vector<int>{bc.card});
        check_unmutated(*before, *s.h.view());
    }
    brt::Request partial = pins(1 * GiB);
    partial.pins_lower_bound = true;
    CHECK_EQ(brt::HostTestAccess::reserve(s.h, b, partial, s.cap()).code, std::string("incomplete-request"));
    FakeSource src;
    CHECK_EQ(s.h.admit_live(b, partial, src).admission.code, std::string("incomplete-request"));
    CHECK_EQ(src.reads(), 0);
    check_unmutated(*before, *s.h.view());
    CHECK_EQ(s.h.live_epoch(), before->epoch);
}

TEST(gate_concurrent_admissions_grant_only_verified_complete_requests) {
    /* 24 sessions at once, half through admit_live and half through the snapshot grant: a third ask
     * 5 GiB on card 3 (6 fit in 31 GiB), a third commit VRAM on a card with no usable reading
     * (card 9, Unknown live and Unbounded by hand, or no card), a third are lower bounds. */
    Started s;
    FakeSource src;
    src.cards[1].vram_free = hb::Bytes::unknown();     /* card 9, live */
    brt::Capacity hand = s.cap();
    hand.cards[1].vram_free = hb::Bytes::unbounded();  /* card 9, by hand */
    constexpr int kThreads = 24;
    std::vector<std::string> codes(kThreads);
    std::vector<std::thread> threads;
    for (int i = 0; i < kThreads; ++i)
        threads.emplace_back([&, i] {
            std::string why;
            const brt::SessionId sid = s.h.open_session(&why);
            brt::Request req = load(5 * GiB);
            if (i % 3 == 1) req.ranks[0].card = (i / 6) % 2 == 1 ? -1 : 9;   /* both paths each */
            if (i % 3 == 2) req.pins_lower_bound = true;
            codes[i] = i % 2 == 0 ? s.h.admit_live(sid, req, src).admission.code
                                  : brt::HostTestAccess::reserve(s.h, sid, req, hand).code;
        });
    for (auto& t : threads) t.join();
    int granted = 0, short_room = 0;
    for (int i = 0; i < kThreads; ++i) {
        if (i % 3 == 0) {
            granted += codes[i].empty() ? 1 : 0;
            short_room += codes[i] == "vram" ? 1 : 0;
        } else if (i % 3 == 1) {
            CHECK_EQ(codes[i], std::string((i / 6) % 2 == 1 ? "invalid" : "unknown-vram"));
        } else {
            CHECK_EQ(codes[i], std::string("incomplete-request"));
        }
    }
    CHECK_EQ(granted, 6);
    CHECK_EQ(short_room, 2);
    const auto v = s.h.view();
    CHECK_EQ(v->reservations.size(), std::size_t{6});
    CHECK_EQ(v->totals.held[kVram], 30 * GiB);
    for (const auto& r : v->reservations)
        for (const auto& line : r.lines) CHECK_EQ(line.card, 3);
}

TEST(gate_live_pool_backing_is_carried_and_decides_the_job_object_boundary) {
    /* 4 GiB of private commit; a start with 20 GiB of card pools (committed on card 3 as well) and
     * 2 GiB pinned. hipMalloc pools are charged to the job object: 4 + 20 + 2 = 26 GiB. Virtual
     * memory is not: 4 + 2 = 6 GiB. Unknown is charged as hipMalloc. */
    brt::Request start = load(20 * GiB, 2 * GiB);
    start.ranks[0].vram_pools = 20 * GiB;
    auto live = [&](brt::PoolBacking backing, std::int64_t limit, brt::LiveAdmission* out) {
        Started s;
        std::string why;
        const brt::SessionId a = s.h.open_session(&why);
        FakeSource src;
        src.machine.process_commit = 4 * GiB;
        src.machine.job_object = hb::Bytes::known(limit);
        src.pool_backing = backing;
        const auto before = s.h.view();
        *out = s.h.admit_live(a, start, src);
        if (!out->admission.ok) check_unmutated(*before, *s.h.view());
    };
    struct Edge {
        brt::PoolBacking backing;
        std::int64_t     edge;
    };
    for (const Edge& k : {Edge{brt::PoolBacking::HipMalloc, 26 * GiB}, Edge{brt::PoolBacking::Unknown, 26 * GiB},
                          Edge{brt::PoolBacking::VirtualMemory, 6 * GiB}}) {
        brt::LiveAdmission at, under;
        live(k.backing, k.edge, &at);
        live(k.backing, k.edge - 1, &under);
        CHECK(at.captured && under.captured);
        CHECK(at.capacity.pool_backing == k.backing);   /* carried as read, Unknown included */
        CHECK(at.admission.ok);
        CHECK(!under.admission.ok && under.admission.code == "job-object");
    }
    /* One byte under the hipMalloc edge: a process that maps virtual memory starts, one whose pools
     * are hipMalloc or not known does not. */
    for (const brt::PoolBacking backing :
         {brt::PoolBacking::VirtualMemory, brt::PoolBacking::HipMalloc, brt::PoolBacking::Unknown}) {
        brt::LiveAdmission r;
        live(backing, 26 * GiB - 1, &r);
        CHECK_EQ(r.admission.ok, backing == brt::PoolBacking::VirtualMemory);
    }
    /* A backing outside the enumeration names no allocation: the capture fails, nothing granted. */
    brt::LiveAdmission bad;
    live(static_cast<brt::PoolBacking>(7), 100 * GiB, &bad);
    CHECK(!bad.admission.ok && bad.admission.code == "capture-failed" && bad.reading == "machine");
    CHECK(!bad.captured);
    /* A hand-made Capacity keeps its own backing: the snapshot grant and plan decide on it as given. */
    Started s;
    std::string why;
    const brt::SessionId a = s.h.open_session(&why);
    brt::Capacity c = s.cap();
    c.machine.process_commit = 4 * GiB;
    c.machine.job_object = hb::Bytes::known(26 * GiB - 1);
    CHECK_EQ(s.h.plan(a, start, c).code, std::string("job-object"));   /* Unknown: as hipMalloc */
    c.pool_backing = brt::PoolBacking::VirtualMemory;
    CHECK(brt::HostTestAccess::reserve(s.h, a, start, c).ok);
}

/* ------------------------------------------------------------------ snapshot hardening (W2 N5, N8)
 *
 * snapshot_*  a capacity stamped ahead of the ledger is refused (invalid) by every decision, raw
 *             and through the host, while the live path's own stamp still admits; a committed-VRAM
 *             sum that passes int64 on one card is refused (overflow) with its card and its parts
 *             before any grant, raw and through admit_live; the dry preflight decides exactly as a
 *             session's dry plan does while opening, recording and granting nothing, and every
 *             existing path keeps its session check. The grant on a hand-built Capacity is reached
 *             through HostTestAccess only (brt_host_test checks Host has no public one). */

TEST(snapshot_future_epoch_is_refused_raw_and_through_the_host) {
    /* The pure account: plan, preflight and reserve alike, and nothing changes. */
    brt::Ledger l;
    l.open(1);
    const brt::Capacity ahead = one_card(l.epoch() + 1);
    const brt::View before = l.view();
    const brt::Admission dry = l.plan(1, pins(1 * GiB), ahead);
    CHECK(!dry.ok && dry.code == "invalid" && dry.id == 0);
    CHECK(has(dry.text, "ahead of this ledger's"));
    CHECK_EQ(l.preflight(pins(1 * GiB), ahead).code, std::string("invalid"));
    const brt::Admission g = l.reserve(1, pins(1 * GiB), ahead, 0);
    CHECK(!g.ok && g.code == "invalid" && g.id == 0);
    /* A wrapped stamp is no fresher than any reading. */
    CHECK_EQ(l.reserve(1, pins(1 * GiB), one_card(std::numeric_limits<std::uint64_t>::max()), 0).code,
             std::string("invalid"));
    check_unmutated(before, l.view());
    /* An older stamp is still stale, and the ledger's own epoch still admits. */
    CHECK_EQ(l.plan(1, pins(1 * GiB), one_card(l.epoch() - 1)).code, std::string("stale-capacity"));
    CHECK(l.reserve(1, pins(1 * GiB), one_card(l.epoch()), 0).ok);

    /* Through the host: plan, both dry plans, the preflight and the snapshot grant refuse it. */
    Started s;
    std::string why;
    const brt::SessionId a = s.h.open_session(&why);
    const brt::EngineInputs e = one_rank(4 * GiB, 2 * GiB, 10 * GiB);
    REQUIRE(s.h.dry_plan(a, e, s.cap()).ok);   /* the same inputs on the host's own stamp */
    brt::Capacity c = s.cap();
    c.epoch += 1;
    const auto hb0 = s.h.view();
    CHECK_EQ(s.h.plan(a, pins(1 * GiB), c).code, std::string("invalid"));
    CHECK_EQ(s.h.dry_plan(a, e, c).code, std::string("invalid"));
    CHECK_EQ(s.h.dry_plan(a, e.view(), c).code, std::string("invalid"));
    CHECK_EQ(s.h.dry_preflight(e, c).code, std::string("invalid"));
    const brt::Admission hr = brt::HostTestAccess::reserve(s.h, a, pins(1 * GiB), c);
    CHECK(!hr.ok && hr.code == "invalid" && hr.id == 0);
    check_unmutated(*hb0, *s.h.view());
    /* The live path stamps its capture with the ledger's epoch itself: never ahead, still admitted. */
    FakeSource src;
    const brt::LiveAdmission lv = s.h.admit_live(a, pins(1 * GiB), src);
    CHECK(lv.captured && lv.admission.ok);
    CHECK_EQ(lv.capacity.epoch, hb0->epoch);
}

TEST(snapshot_vram_sum_overflow_is_refused_with_its_card_raw_and_through_the_host) {
    constexpr std::int64_t kMax = std::numeric_limits<std::int64_t>::max();
    constexpr std::int64_t kHalf = kMax / 2 + 1;   /* two of these pass int64 */
    /* Two ranks on one card whose sum passes int64, on a card whose reading is as large as any
     * figure: the sum is refused, never wrapped into room or skipped. */
    brt::Request two = on_card(3, kHalf, 0, 0);
    two.ranks.push_back(on_card(3, kHalf, 0, 1).ranks[0]);

    brt::Ledger l;
    l.open(1);
    brt::Capacity c = one_card(l.epoch());
    c.cards[0].vram_free = hb::Bytes::known(kMax);   /* card 3 */
    const brt::View before = l.view();
    const brt::Admission dry = l.plan(1, two, c);
    CHECK(!dry.ok && dry.code == "overflow");
    CHECK(has(dry.text, "pci-bus:3") && has(dry.text, "rank 1"));
    CHECK_EQ(l.preflight(two, c).code, std::string("overflow"));
    const brt::Admission g = l.reserve(1, two, c, 0);
    CHECK(!g.ok && g.code == "overflow" && g.id == 0);
    check_unmutated(before, l.view());
    /* What the process already holds on the card counts in the sum, and is named. */
    REQUIRE(l.reserve(1, on_card(3, kHalf), c, 0).ok);
    const brt::View held = l.view();
    const brt::Admission more = l.reserve(1, on_card(3, kHalf), c, 0);
    CHECK(!more.ok && more.code == "overflow" && more.id == 0);
    CHECK(has(more.text, "pci-bus:3") && has(more.text, "held by this process"));
    check_unmutated(held, l.view());
    /* Card 9's own reading decides card 9: its sum does not overflow, it is short ("vram"). */
    CHECK_EQ(l.plan(1, on_card(9, kHalf), c).code, std::string("vram"));

    /* Through the host: the live capture reads the same cards and refuses the same way. */
    Started s;
    std::string why;
    const brt::SessionId a = s.h.open_session(&why);
    FakeSource src;
    src.cards = {{3, hb::Bytes::known(kMax)}, {9, hb::Bytes::known(31 * GiB)}};
    const auto hb0 = s.h.view();
    const brt::LiveAdmission lv = s.h.admit_live(a, two, src);
    CHECK(lv.captured && !lv.admission.ok && lv.admission.code == "overflow" && lv.admission.id == 0);
    check_unmutated(*hb0, *s.h.view());
    REQUIRE(s.h.admit_live(a, on_card(3, kHalf), src).admission.ok);
    const auto hb1 = s.h.view();
    const brt::LiveAdmission again = s.h.admit_live(a, on_card(3, kHalf), src);
    CHECK(again.captured && !again.admission.ok && again.admission.code == "overflow");
    CHECK(has(again.admission.text, "held by this process"));
    check_unmutated(*hb1, *s.h.view());
}

TEST(snapshot_dry_preflight_decides_as_a_session_plan_and_records_nothing) {
    /* The pure account, with 20 GiB already held so the preflight decides against the ledger's
     * charge: the same verdict and text as an Open session's plan, at and around the pin cap. */
    brt::Ledger l;
    l.open(1);
    REQUIRE(l.reserve(1, pins(20 * GiB), one_card(l.epoch()), 0).ok);
    const brt::View before = l.view();
    CHECK(l.plan(1, pins(1 * GiB), one_card(l.epoch())).ok);
    CHECK(!l.plan(1, pins(12 * GiB), one_card(l.epoch())).ok);
    for (const std::int64_t ask : {1 * GiB, 10 * GiB, 11 * GiB, 12 * GiB, 40 * GiB}) {
        const brt::Admission planned = l.plan(1, pins(ask), one_card(l.epoch()));
        const brt::Admission pre = l.preflight(pins(ask), one_card(l.epoch()));
        CHECK_EQ(pre.ok, planned.ok);
        CHECK_EQ(pre.code, planned.code);
        CHECK_EQ(pre.text, planned.text);
        CHECK(pre.id == 0 && pre.generation == before.generation);
    }
    /* Marks as the plan marks: an unverified card and a lower-bound request are listed, not granted. */
    brt::Request marked = on_card(5, 1 * GiB);   /* card 5 is not read */
    marked.pins_lower_bound = true;
    const brt::Admission mp = l.plan(1, marked, one_card(l.epoch()));
    const brt::Admission mf = l.preflight(marked, one_card(l.epoch()));
    CHECK(mf.ok == mp.ok && mf.unverified_cards == mp.unverified_cards &&
          mf.unverified_reasons == mp.unverified_reasons && mf.pins_lower_bound && mp.pins_lower_bound);
    check_unmutated(before, l.view());

    /* No session at all: the preflight decides; every session path still checks its session. */
    brt::Ledger empty;
    CHECK(empty.preflight(pins(1 * GiB), one_card(empty.epoch())).ok);
    CHECK(empty.view().sessions.empty() && empty.view().reservations.empty());
    CHECK_EQ(empty.plan(1, pins(1 * GiB), one_card(empty.epoch())).code, std::string("unknown-session"));
    CHECK_EQ(empty.reserve(1, pins(1 * GiB), one_card(empty.epoch()), 0).code, std::string("unknown-session"));
    std::string why;
    empty.open(7);
    REQUIRE(empty.close(7, &why));
    CHECK_EQ(empty.plan(7, pins(1 * GiB), one_card(empty.epoch())).code, std::string("session-closed"));
    CHECK(empty.preflight(pins(1 * GiB), one_card(empty.epoch())).ok);

    /* Through the host: repeated preflights open no session and leave no record. */
    Started s;
    const brt::EngineInputs e = one_rank(4 * GiB, 2 * GiB, 10 * GiB);
    const auto hb0 = s.h.view();
    for (int i = 0; i < 64; ++i) {
        const brt::DryPlan pi = s.h.dry_preflight(e.view(), s.cap());
        const brt::DryPlan pe = s.h.dry_preflight(e, s.cap());
        CHECK(pi.ok && pe.ok && pi.admission.id == 0 && pe.admission.id == 0);
    }
    check_unmutated(*hb0, *s.h.view());
    CHECK(s.h.view()->sessions.empty());
    CHECK_EQ(s.h.open_sessions(), std::size_t{0});
    CHECK(lock_free(s.h));
    /* The same verdict, request and unknowns as an Open session's dry plan on the same reading,
     * admitted and refused. */
    const brt::SessionId a = s.h.open_session(&why);
    brt::Capacity short_ram = s.cap();
    short_ram.machine.ram_avail = hb::Bytes::known(10 * GiB);
    for (const brt::Capacity& at : {s.cap(), short_ram}) {
        const brt::DryPlan planned = s.h.dry_plan(a, e, at);
        const brt::DryPlan pre = s.h.dry_preflight(e, at);
        CHECK_EQ(pre.ok, planned.ok);
        CHECK_EQ(pre.code, planned.code);
        CHECK_EQ(pre.text, planned.text);
        CHECK(pre.generation == planned.generation && pre.epoch == planned.epoch);
        CHECK_EQ(pre.unknowns.size(), planned.unknowns.size());
        REQUIRE_EQ(pre.request.ranks.size(), planned.request.ranks.size());
        for (std::size_t i = 0; i < pre.request.ranks.size(); ++i)
            CHECK(pre.request.ranks[i].pinned == planned.request.ranks[i].pinned &&
                  pre.request.ranks[i].pageable == planned.request.ranks[i].pageable &&
                  pre.request.ranks[i].misc == planned.request.ranks[i].misc &&
                  pre.request.ranks[i].vram_committed == planned.request.ranks[i].vram_committed);
    }
    CHECK(!s.h.dry_preflight(e, short_ram).ok);
    /* Nothing was granted; the preflight's request is granted only through a session's capture. */
    CHECK(s.h.view()->reservations.empty());
    const brt::DryPlan pre = s.h.dry_preflight(e, s.cap());
    FakeSource src;
    CHECK(s.h.admit_live(a, pre.request, src).admission.ok);
    /* The session checks stay where they were: an unknown or closed session is refused. */
    CHECK_EQ(s.h.dry_plan(a + 100, e, s.cap()).code, std::string("unknown-session"));
    CHECK_EQ(s.h.admit_live(a + 100, pre.request, src).admission.code, std::string("unknown-session"));
    const brt::SessionId b = s.h.open_session(&why);
    REQUIRE(s.h.close_session(b, &why));
    CHECK_EQ(s.h.dry_plan(b, e, s.cap()).code, std::string("session-closed"));
    CHECK_EQ(brt::HostTestAccess::reserve(s.h, b, pre.request, s.cap()).code, std::string("session-closed"));
    /* Gated as dry_plan: the policy, then a stopped host. */
    hb::Policy weak;
    weak.floor = hb::kDefaultHostFloor - 1;
    CHECK_EQ(s.h.dry_preflight(e, s.cap(), weak).code, std::string("weaker-policy"));
    CHECK(s.h.stop());
    CHECK_EQ(s.h.dry_preflight(e, s.cap()).code, std::string("not-running"));
    CHECK_EQ(s.h.dry_preflight(e.view(), s.cap()).code, std::string("not-running"));
}

/* ------------------------------------------------------------------ N2 through the host's grant
 *
 * Committed VRAM not recorded for a rank (no device figures, as bring-up leaves every rank of a
 * multi-card load) is refused by the test snapshot grant and by admit_live before any reading, on one rank or
 * many, with every refusal leaving the host as it was; a stale reading is refused first. Recorded
 * VRAM on every rank is read card by card and granted at the exact boundary; a recorded 0, an
 * address-only and a host-only rank ask for no card and are granted. */

/* Two ranks, tp 2, on cards 3 and 9, no store, card pools recorded (20 GiB each), no checkpoint slot
 * or arena; the figures record no VRAM (weights_pool_bytes 0). `vram` gives each rank's entry. */
brt::EngineInputs two_rank(std::vector<brt::VramFigure> vram) {
    brt::EngineInputs e;
    e.ok = true;
    e.figures.shape = "one";
    e.figures.world = 2;
    e.figures.admitted = true;
    for (int i = 0; i < 2; ++i) {
        rad::ppc::RankFigures r;
        r.rank = i;
        r.planned = true;
        e.figures.ranks.push_back(r);
        e.store.push_back({i, true, 0});
        e.vram_pools.push_back({i, true, 20 * GiB});
    }
    e.requested = {"one", 2, 2};
    e.cards = {{0, 3}, {1, 9}};
    e.vram = std::move(vram);
    e.checkpoint_pins = {true, 0};
    e.activation_pins = {true, 0};
    return e;
}

TEST(live_n2_unrecorded_vram_on_any_rank_is_refused_before_any_reading) {
    struct Case {
        const char*                   name;
        std::vector<brt::VramFigure>  vram;
        std::vector<int>              missing;
    };
    for (const Case& k : {Case{"both missing", {}, {0, 1}}, Case{"rank 1 missing", {{0, true, 25 * GiB}}, {1}},
                          Case{"rank 0 marked unknown", {{0, false, 0}, {1, true, 25 * GiB}}, {0}}}) {
        Started s;
        std::string why;
        const brt::SessionId a = s.h.open_session(&why);
        const brt::EngineInputs e = two_rank(k.vram);
        FakeSource src;
        src.cards = {{3, hb::Bytes::known(31 * GiB)}, {9, hb::Bytes::known(1 * GiB)}};   /* card 9 nearly full */
        brt::Capacity c = s.cap();
        c.cards = src.cards;
        const auto before = s.h.view();
        /* The dry plans decide and list the ranks; nothing is granted. */
        const brt::DryPlan pe = s.h.dry_plan(a, e, stamped(s.h, c));
        const brt::DryPlan pi = s.h.dry_plan(a, e.view(), stamped(s.h, c));
        CHECK(pe.vram_unrecorded == k.missing && pi.vram_unrecorded == k.missing);
        CHECK(pe.admission.vram_unrecorded == k.missing);
        CHECK(pe.admission.id == 0 && pi.admission.id == 0);
        const brt::Request req = request_of(e);
        CHECK(brt::vram_unrecorded(req) == k.missing);
        /* the test snapshot grant and admit_live: refused, the ranks named, nothing read, nothing changed. */
        const brt::Admission hr = brt::HostTestAccess::reserve(s.h, a, req, stamped(s.h, c));
        CHECK(!hr.ok && hr.code == "incomplete-request" && hr.vram_unrecorded == k.missing);
        const brt::LiveAdmission lv = s.h.admit_live(a, req, src);
        CHECK(!lv.admission.ok && lv.admission.id == 0);
        CHECK_EQ(lv.admission.code, std::string("incomplete-request"));
        CHECK(lv.admission.vram_unrecorded == k.missing);
        CHECK(!lv.admission.pins_lower_bound);
        CHECK(has(lv.admission.text, "committed VRAM of rank"));
        CHECK(has(lv.admission.text, "nothing is read or reserved"));
        CHECK(lv.ticket.id == 0 && !lv.captured);
        CHECK_EQ(src.reads(), 0);
        check_unmutated(*before, *s.h.view());
        CHECK_EQ(s.h.live_epoch(), before->epoch);
    }
}

TEST(live_n2_recorded_vram_on_every_rank_is_read_and_granted_at_the_boundary) {
    const brt::EngineInputs e = two_rank({{0, true, 25 * GiB}, {1, true, 20 * GiB}});
    const brt::Request req = request_of(e);
    REQUIRE(req.ranks.size() == std::size_t{2});
    CHECK(req.ranks[0].vram_committed_known && req.ranks[1].vram_committed_known);
    struct Room {
        std::int64_t free3, free9;
        bool         ok;
    };
    for (const Room& room : {Room{25 * GiB, 20 * GiB, true}, Room{25 * GiB - 1, 20 * GiB, false},
                             Room{25 * GiB, 20 * GiB - 1, false}}) {
        const bool ok = room.ok;
        Started s;
        std::string why;
        const brt::SessionId a = s.h.open_session(&why);
        FakeSource src;
        src.cards = {{3, hb::Bytes::known(room.free3)}, {9, hb::Bytes::known(room.free9)}};
        const auto before = s.h.view();
        const brt::LiveAdmission lv = s.h.admit_live(a, req, src);
        CHECK(lv.captured);
        CHECK_EQ(src.card_reads.load(), 1);
        REQUIRE(!src.asks.empty());
        CHECK(src.asks.back().cards == std::vector<int>({3, 9}));
        CHECK_EQ(lv.admission.ok, ok);
        CHECK(lv.admission.vram_unrecorded.empty());
        if (ok) {
            CHECK_EQ(s.h.view()->totals.held[kVram], 45 * GiB);
        } else {
            CHECK_EQ(lv.admission.code, std::string("vram"));
            check_unmutated(*before, *s.h.view());
        }
    }
}

TEST(live_n2_known_zero_address_only_and_host_only_ask_no_card_and_are_granted) {
    Started s;
    std::string why;
    const brt::SessionId a = s.h.open_session(&why);
    FakeSource src;
    src.cards.clear();   /* no card can be read at all */
    /* A recorded 0 on both ranks. */
    auto empty = two_rank({{0, true, 0}, {1, true, 0}});
    empty.vram_pools = {{0, true, 0}, {1, true, 0}};
    const brt::Request zero = request_of(empty);
    CHECK(brt::vram_unrecorded(zero).empty());
    const brt::LiveAdmission z = s.h.admit_live(a, zero, src);
    CHECK(z.admission.ok && z.captured);
    /* Address space only, on a card no one reads. */
    const brt::LiveAdmission ad = s.h.admit_live(a, on_card(3, 0, 64 * GiB), src);
    CHECK(ad.admission.ok);
    /* Host-only: no card, pageable bytes only. */
    brt::Request host;
    brt::RankNeed h;
    h.card = -1;
    h.pageable = 1 * GiB;
    host.ranks.push_back(h);
    const brt::LiveAdmission ho = s.h.admit_live(a, host, src);
    CHECK(ho.admission.ok);
    CHECK_EQ(src.card_reads.load(), 0);
    for (const auto& ask : src.asks) CHECK(ask.cards.empty());
    const auto v = s.h.view();
    CHECK_EQ(v->totals.held[kVram], std::int64_t{0});
    CHECK_EQ(v->totals.held[static_cast<std::size_t>(brt::Kind::VramReserved)], 64 * GiB);
    CHECK_EQ(v->totals.held[kPageable], 1 * GiB);
    /* The same raw rank marked not recorded: refused before any reading; with a size: invalid. */
    brt::Request unrec = on_card(3, 0);
    unrec.ranks[0].vram_committed_known = false;
    const int reads = src.reads();
    const auto before = s.h.view();
    const brt::LiveAdmission u = s.h.admit_live(a, unrec, src);
    CHECK(!u.admission.ok && u.admission.code == "incomplete-request" && u.admission.vram_unrecorded == std::vector<int>{0});
    unrec.ranks[0].vram_committed = 1 * GiB;
    CHECK_EQ(s.h.admit_live(a, unrec, src).admission.code, std::string("invalid"));
    CHECK_EQ(brt::HostTestAccess::reserve(s.h, a, unrec, s.cap()).code, std::string("invalid"));
    /* A lower-bound pin and an unrecorded rank together: one refusal naming both. */
    brt::Request both = on_card(3, 0);
    both.ranks[0].vram_committed_known = false;
    both.pins_unrecorded = {"checkpoint_pins"};
    const brt::LiveAdmission b = s.h.admit_live(a, both, src);
    CHECK(!b.admission.ok && b.admission.code == "incomplete-request");
    CHECK(b.admission.pins_lower_bound && b.admission.vram_unrecorded == std::vector<int>{0});
    CHECK(has(b.admission.text, "checkpoint_pins") && has(b.admission.text, "committed VRAM of rank 0"));
    const brt::Admission br = brt::HostTestAccess::reserve(s.h, a, both, s.cap());
    CHECK(!br.ok && br.code == "incomplete-request" && br.pins_lower_bound);
    CHECK(has(br.text, "checkpoint_pins") && has(br.text, "committed VRAM of rank 0"));
    CHECK_EQ(src.reads(), reads);
    check_unmutated(*before, *s.h.view());
}

TEST(live_n2_stale_readings_are_refused_first_and_a_fresh_capture_grants_each_byte_once) {
    Started s;
    std::string why;
    const brt::SessionId a = s.h.open_session(&why);
    const brt::SessionId b = s.h.open_session(&why);
    /* Session b holds 2 GiB on card 3, not yet real. */
    const brt::Admission other = brt::HostTestAccess::reserve(s.h, b, load(2 * GiB), s.cap());
    REQUIRE(other.ok);
    const brt::Capacity old = s.cap();
    const brt::Request unrec = request_of(two_rank({}));
    const brt::Request known = request_of(two_rank({{0, true, 25 * GiB}, {1, true, 20 * GiB}}));
    /* A reading taken before b's bytes became real is stale for both requests: refused first, the
     * unrecorded ranks still reported; a fresh one still refuses the unrecorded request. */
    REQUIRE(s.h.realize(rz(b, other.id, 0, brt::Kind::VramCommitted, 2 * GiB, "first"), &why));
    const auto before = s.h.view();
    const brt::Admission st = brt::HostTestAccess::reserve(s.h, a, unrec, old);
    CHECK_EQ(st.code, std::string("stale-capacity"));
    CHECK(st.vram_unrecorded == std::vector<int>({0, 1}));
    CHECK_EQ(brt::HostTestAccess::reserve(s.h, a, known, old).code, std::string("stale-capacity"));
    CHECK_EQ(brt::HostTestAccess::reserve(s.h, a, unrec, s.cap()).code, std::string("incomplete-request"));
    check_unmutated(*before, *s.h.view());
    /* The live path: the epoch moves during the capture of the known request (b's last bytes are
     * made real), so it is refused as stale and grants nothing; captured again, it is granted once. */
    const brt::Admission more = brt::HostTestAccess::reserve(s.h, b, load(1 * GiB), s.cap());
    REQUIRE(more.ok);
    FakeSource src;
    src.during = [&] {
        std::string w;
        CHECK(s.h.realize(rz(b, more.id, 0, brt::Kind::VramCommitted, 1 * GiB, "more"), &w));
    };
    const auto mid = s.h.view();
    const brt::LiveAdmission lv = s.h.admit_live(a, known, src);
    CHECK(!lv.admission.ok && lv.admission.code == "stale-capacity");
    CHECK_EQ(s.h.view()->reservations.size(), mid->reservations.size());
    CHECK_EQ(s.h.view()->totals.held[kVram], std::int64_t{0});
    const brt::LiveAdmission again = s.h.admit_live(a, known, src);
    CHECK(again.admission.ok && again.captured);
    CHECK_EQ(s.h.view()->totals.held[kVram], 45 * GiB);   /* b's 3 GiB are real: charged by the reading */
    CHECK_EQ(s.h.view()->reservations.size(), mid->reservations.size() + 1);
}


/* ------------------------------------------------------------------ ownership and shrink */

/* A session id is never a Caller by accident: retire(id, sid) with the arguments swapped does not
 * compile, and a plain integer never converts to a Caller implicitly. */
static_assert(std::is_constructible_v<brt::Caller, brt::SessionId>);
static_assert(!std::is_convertible_v<brt::SessionId, brt::Caller>);
static_assert(!std::is_default_constructible_v<brt::Caller>);

/* Everything the account holds, as one string: two equal fingerprints mean a call changed nothing
 * at all -- generation, epoch, sessions, every reservation with every line field, receipt, unback
 * and release key, the sections, every loan with its fence, state and flag, and the totals. */
std::string fingerprint(const brt::View& v) {
    std::string s = "g" + std::to_string(v.generation) + " e" + std::to_string(v.epoch);
    const auto num = [&s](std::int64_t x) { s += "," + std::to_string(x); };
    const auto arr = [&](const char* name, const std::array<std::int64_t, brt::kKinds>& a) {
        s += std::string(" ") + name;
        for (const auto x : a) num(x);
    };
    s += " discarded=" + std::to_string(v.discarded_sessions);
    for (const auto& x : v.sessions) {
        s += " S" + std::to_string(x.id) + ":" + brt::session_state_name(x.state);
        s += ":" + std::to_string(x.closed_order);
        for (const auto r : x.reservations) num(static_cast<std::int64_t>(r));
    }
    for (const auto& r : v.reservations) {
        s += " R" + std::to_string(r.id) + ":" + std::to_string(r.session) + ":" + std::to_string(r.generation) +
             ":" + brt::res_state_name(r.state) + ":" + r.what;
        if (r.private_card_commit) s += " private-card-commit";
        for (const auto& l : r.lines) {
            s += " L" + std::to_string(l.rank) + ":" + std::to_string(l.card) + (l.vram_pools_unknown ? ":u" : ":k");
            arr("held", l.held);
            arr("real", l.realized);
            arr("lent", l.lent);
            arr("rel", l.released);
            arr("unb", l.unbacked);
            for (const auto& k : l.released_keys) s += " rk:" + k;
            for (const auto& x : l.receipts)
                s += " rc:" + x.event + ":" + brt::kind_name(x.kind) + ":" + std::to_string(x.bytes);
            for (const auto& x : l.unbacks)
                s += " ub:" + x.event + ":" + brt::kind_name(x.kind) + ":" + std::to_string(x.bytes);
        }
        for (const auto& x : r.sections)
            s += " ref:" + x.key + ":" + std::to_string(x.incarnation) + (x.mapped ? ":mapped" : ":pending");
    }
    for (const auto& x : v.sections)
        s += " X" + x.key + ":" + std::to_string(x.bytes) + (x.pinned ? ":p" : ":q") + ":" + std::to_string(x.refs) +
             ":" + std::to_string(x.mapped) + ":" + std::to_string(x.incarnation);
    for (const auto& x : v.loans)
        s += " N" + std::to_string(x.id) + ":" + std::to_string(x.owner) + ":" + std::to_string(x.owner_session) + ":" +
             std::to_string(x.borrower) + ":" + std::to_string(x.rank) + ":" + std::to_string(x.card) + ":" +
             brt::kind_name(x.kind) + ":" + brt::loan_source_name(x.source) + ":" + std::to_string(x.bytes) + ":" +
             std::to_string(x.generation) + ":" + std::to_string(x.fence) + ":" + brt::loan_state_name(x.state) +
             (x.abandoned ? ":abandoned" : ":live");
    arr(" T.held", v.totals.held);
    arr("T.lent", v.totals.lent);
    arr("T.recalling", v.totals.recalling);
    s += " T" + std::to_string(v.totals.loans) + ":" + std::to_string(v.totals.sections_pinned) + ":" +
         std::to_string(v.totals.sections_pageable) + ":" + std::to_string(v.totals.section_views_pinned) + ":" +
         std::to_string(v.totals.vram_pools_unknown);
    return s;
}
std::string fingerprint(const brt::Ledger& l) { return fingerprint(l.view()); }
std::string fingerprint(const brt::Host& h) { return fingerprint(*h.view()); }

/* `bytes` of `kind` on `rank` of `session`'s reservation `id` freed in place (Ledger::unback). */
brt::Unback ub(brt::SessionId session, brt::ReservationId id, int rank, brt::Kind kind, std::int64_t bytes,
               const char* event) {
    brt::Unback u;
    u.session = session;
    u.id = id;
    u.rank = rank;
    u.kind = kind;
    u.bytes = bytes;
    u.event = event;
    return u;
}

/* A one-rank load on card 3 with `vram` committed, `pool` pinned and the mailbox section. */
brt::Request load_with_section(std::int64_t vram, std::int64_t pool) {
    brt::Request r = load(vram, pool);
    r.sections.push_back({kMb, 1 * GiB, true, kPipe});
    return r;
}

TEST(own_every_callback_refuses_a_session_that_is_not_its_party_and_changes_nothing) {
    brt::Ledger l;
    l.open(1);   /* the owner and lender */
    l.open(2);   /* borrows from it */
    l.open(3);   /* a stranger with grants of its own */
    const brt::Admission a = l.reserve(1, load_with_section(10 * GiB, 2 * GiB), one_card(l.epoch()), 0);
    const brt::Admission o = l.reserve(3, pins(1 * GiB), one_card(l.epoch()), 0);
    REQUIRE(a.ok && o.ok);
    const std::uint64_t inc = incarnation(l, a.id, kMb);
    REQUIRE(inc != 0);
    std::string why;
    REQUIRE(l.realize(rz(1, a.id, 0, brt::Kind::VramCommitted, 8 * GiB, "vram"), &why));
    const brt::LoanGrant g = l.lend(kv_loan(1, a.id, 2, 4 * GiB));   /* stays Lent */
    const brt::LoanGrant h = l.lend(kv_loan(1, a.id, 2, 2 * GiB));   /* a recall in flight */
    REQUIRE(g.ok && h.ok);
    brt::RecallTicket th;
    REQUIRE(l.begin_recall(brt::Caller{1}, h.id, &th, &why));
    const std::string before = fingerprint(l);

    /* The stranger, no session, an unknown one, and the borrower where only the owner may act. */
    for (const brt::SessionId who : {brt::SessionId{3}, brt::SessionId{0}, brt::SessionId{77}, brt::SessionId{2}}) {
        const brt::Caller by{who};
        CHECK(!l.rollback(by, a.id, &why));
        CHECK(has(why, "rolls back only its own grant"));
        CHECK(!l.retire(by, a.id, &why));
        CHECK(has(why, "retires only its own grant"));   /* the party is decided before the loans */
        CHECK(!l.realize_section(by, a.id, kMb, inc, &why));
        CHECK(has(why, "only through its own grant"));
        const brt::LoanGrant to_self = l.lend(kv_loan(who, a.id, 2, 1));
        CHECK_EQ(to_self.code, std::string("not-owner"));
        CHECK(has(to_self.text, "only the owner lends"));
        CHECK_EQ(l.lend(kv_loan(who, a.id, 1, 1)).code, std::string("not-owner"));
        brt::RecallTicket t;
        CHECK(!l.begin_recall(by, g.id, &t, &why));
        CHECK(has(why, "only the lender recalls"));
        std::vector<brt::RecallTicket> tickets;
        CHECK_EQ(l.begin_recall_owner(by, a.id, &tickets, &why), std::size_t{0});
        CHECK(tickets.empty());
        CHECK(has(why, "only the lender recalls"));
        CHECK(!l.unback(ub(who, a.id, 0, brt::Kind::VramCommitted, 1, "kv-flex-unback-0"), &why));
        CHECK(has(why, "unbacks only its own grant"));
        CHECK(!l.realize(rz(who, a.id, 0, brt::Kind::VramCommitted, 1, "vram-1"), &why));
        CHECK(!l.release_unused(unused(who, a.id, brt::Kind::Pageable, 1, "late"), &why));
        if (who != 2) {   /* the borrower is a party to the completion */
            CHECK(!l.complete_recall(by, h.id, th.fence, 1, &why));
            CHECK(has(why, "only a party to it"));
        }
        CHECK_EQ(fingerprint(l), before);
    }
    /* The owner may not act on the stranger's grant either. */
    CHECK(!l.retire(brt::Caller{1}, o.id, &why));
    CHECK(!l.rollback(brt::Caller{1}, o.id, &why));
    CHECK_EQ(fingerprint(l), before);

    /* The parties: the borrower reports part of the return; its fence is then spent for everyone. */
    CHECK(l.complete_recall(brt::Caller{2}, h.id, th.fence, 1 * GiB, &why));
    CHECK(!l.complete_recall(brt::Caller{1}, h.id, th.fence, 1 * GiB, &why));   /* a late duplicate */
    CHECK(has(why, "stale callback"));
    CHECK_EQ(l.find_loan(h.id)->bytes, 1 * GiB);   /* no extra credit */
    std::vector<brt::RecallTicket> fenced;
    CHECK_EQ(l.begin_recall_owner(brt::Caller{1}, a.id, &fenced, &why), std::size_t{2});
    REQUIRE(fenced.size() == 2);
    for (const auto& t : fenced) {
        const brt::Loan* x = l.find_loan(t.id);
        REQUIRE(x);
        CHECK(l.complete_recall(brt::Caller{t.id == g.id ? brt::SessionId{2} : brt::SessionId{1}}, t.id, t.fence,
                                x->bytes, &why));
    }
    CHECK(l.view().loans.empty());
    CHECK(l.session(2)->state == brt::SessionState::Open);
    /* No loan is left, so only the party check refuses the stranger now. */
    const std::string idle = fingerprint(l);
    CHECK(!l.retire(brt::Caller{3}, a.id, &why));
    CHECK(has(why, "retires only its own grant"));
    CHECK_EQ(fingerprint(l), idle);
    CHECK(l.realize_section(brt::Caller{1}, a.id, kMb, inc, &why));
    CHECK(l.retire(brt::Caller{1}, a.id, &why));
    CHECK(l.rollback(brt::Caller{3}, o.id, &why));
    CHECK(l.view().reservations.empty());
}

TEST(unback_after_the_last_reader_drains_is_owner_checked_single_use_and_never_credits) {
    /* The review's reproduction (N7): 8 GiB of VRAM realized, 6 GiB lent, and the engine unbacks
     * part of the line. Before, there was no call short of retiring the whole line, so the ledger
     * kept 8 GiB as lendable backing after the shrink. */
    brt::Ledger l;
    l.open(1);
    l.open(2);
    const brt::Admission a = l.reserve(1, load(8 * GiB), one_card(l.epoch()), 0);
    REQUIRE(a.ok);
    std::string why;
    REQUIRE(l.realize(rz(1, a.id, 0, brt::Kind::VramCommitted, 8 * GiB, "vram"), &why));
    const brt::LoanGrant g = l.lend(kv_loan(1, a.id, 1, 6 * GiB));
    REQUIRE(g.ok);
    const brt::Capacity c = one_card(l.epoch());
    REQUIRE(l.plan(1, pins(31 * GiB), c).ok);
    REQUIRE(!l.plan(1, pins(31 * GiB + 1), c).ok);
    const auto epoch = l.epoch();
    const auto gen = l.generation();
    const std::string fresh = fingerprint(l);

    /* Refused, each changing nothing: a lent byte still has a reader, and nothing is unbacked past
     * what is real; bad kinds, amounts, events, owners, reservations and ranks. */
    CHECK(!l.unback(ub(1, a.id, 0, brt::Kind::VramCommitted, 2 * GiB + 1, "kv-flex-unback-0"), &why));
    CHECK(has(why, "recall the loan before freeing what it lends"));
    CHECK(!l.unback(ub(1, a.id, 0, brt::Kind::Pinned, 1, "pool-unback"), &why));   /* nothing pinned is real */
    CHECK(has(why, "cannot unback"));
    for (const auto bad : {std::uint8_t{6}, std::uint8_t{7}, std::uint8_t{255}}) {
        CHECK(!l.unback(ub(1, a.id, 0, static_cast<brt::Kind>(bad), 1, "kv-flex-unback-0"), &why));
        CHECK(has(why, "not a ledger kind"));
    }
    for (const std::int64_t bad : {std::int64_t{0}, std::int64_t{-1}, std::numeric_limits<std::int64_t>::min()}) {
        CHECK(!l.unback(ub(1, a.id, 0, brt::Kind::VramCommitted, bad, "kv-flex-unback-0"), &why));
        CHECK(has(why, "at least one byte"));
    }
    CHECK(!l.unback(ub(1, a.id, 0, brt::Kind::VramCommitted, 1, ""), &why));
    CHECK(has(why, "needs an event"));
    CHECK(!l.unback(ub(2, a.id, 0, brt::Kind::VramCommitted, 1, "kv-flex-unback-0"), &why));
    CHECK(has(why, "unbacks only its own grant"));
    CHECK(!l.unback(ub(1, a.id + 100, 0, brt::Kind::VramCommitted, 1, "kv-flex-unback-0"), &why));
    CHECK(has(why, "stale callback"));
    CHECK(!l.unback(ub(1, a.id, 5, brt::Kind::VramCommitted, 1, "kv-flex-unback-0"), &why));
    CHECK(has(why, "holds nothing for rank 5"));
    CHECK_EQ(fingerprint(l), fresh);

    /* The unlent 2 GiB are unbacked once. The generation moves, the epoch and every charge do not. */
    CHECK(l.unback(ub(1, a.id, 0, brt::Kind::VramCommitted, 2 * GiB, "kv-flex-unback-0"), &why));
    CHECK_EQ(l.epoch(), epoch);
    CHECK_EQ(l.generation(), gen + 1);
    {
        const brt::View v = l.view();
        const brt::Line* ln = line_of(v, a.id, 0);
        REQUIRE(ln);
        CHECK_EQ(ln->realized[kVram], 6 * GiB);
        CHECK_EQ(ln->lent[kVram], 6 * GiB);
        CHECK_EQ(ln->unbacked[kVram], 2 * GiB);
        CHECK_EQ(ln->held[kVram], std::int64_t{0});
        REQUIRE(ln->unbacks.size() == std::size_t{1});
        CHECK_EQ(ln->unbacks[0].event, std::string("kv-flex-unback-0"));
        REQUIRE(ln->receipts.size() == std::size_t{1});   /* the realization's receipt survives */
        for (std::size_t k = 0; k < brt::kKinds; ++k) CHECK_EQ(v.totals.held[k], std::int64_t{0});
    }
    /* The same reading decides exactly as before: an unback moves no charge. */
    CHECK(l.plan(1, pins(31 * GiB), c).ok);
    CHECK(!l.plan(1, pins(31 * GiB + 1), c).ok);

    const std::string shrunk = fingerprint(l);
    /* A duplicate, a replay with altered arguments, and a new event with no unlent byte left. */
    CHECK(!l.unback(ub(1, a.id, 0, brt::Kind::VramCommitted, 2 * GiB, "kv-flex-unback-0"), &why));
    CHECK(has(why, "duplicate callback"));
    CHECK(!l.unback(ub(1, a.id, 0, brt::Kind::VramCommitted, 1 * GiB, "kv-flex-unback-0"), &why));
    CHECK(has(why, "altered arguments"));
    CHECK(!l.unback(ub(1, a.id, 0, brt::Kind::Pageable, 2 * GiB, "kv-flex-unback-0"), &why));
    CHECK(has(why, "altered arguments"));
    CHECK(!l.unback(ub(1, a.id, 0, brt::Kind::VramCommitted, 1, "kv-flex-unback-1"), &why));
    CHECK(has(why, "of them lent, so it cannot unback"));
    /* Shrink then lend: nothing is lendable, the 8 GiB the review's repro lent included. */
    CHECK_EQ(l.lend(kv_loan(1, a.id, 1, 8 * GiB)).code, std::string("lent-out"));
    CHECK_EQ(l.lend(kv_loan(1, a.id, 1, 1)).code, std::string("lent-out"));
    /* No credit to make real again: the realization replayed after the shrink is still a duplicate,
     * and a new one finds nothing held. */
    CHECK(!l.realize(rz(1, a.id, 0, brt::Kind::VramCommitted, 8 * GiB, "vram"), &why));
    CHECK(has(why, "duplicate callback"));
    CHECK(!l.realize(rz(1, a.id, 0, brt::Kind::VramCommitted, 2 * GiB, "vram-again"), &why));
    CHECK(has(why, "reserve again to grow"));
    CHECK(!l.retire(brt::Caller{1}, a.id, &why));   /* the loan is still out */
    CHECK_EQ(fingerprint(l), shrunk);

    /* A short recall unlocks only what came back; its late duplicate unlocks nothing more. */
    brt::RecallTicket t;
    REQUIRE(l.begin_recall(brt::Caller{1}, g.id, &t, &why));
    CHECK(!l.unback(ub(1, a.id, 0, brt::Kind::VramCommitted, 1, "kv-flex-unback-1"), &why));   /* recalling */
    CHECK(l.complete_recall(brt::Caller{1}, g.id, t.fence, 2 * GiB, &why));
    CHECK(!l.complete_recall(brt::Caller{1}, g.id, t.fence, 2 * GiB, &why));
    CHECK(!l.unback(ub(1, a.id, 0, brt::Kind::VramCommitted, 2 * GiB + 1, "kv-flex-unback-1"), &why));
    CHECK(l.unback(ub(1, a.id, 0, brt::Kind::VramCommitted, 2 * GiB, "kv-flex-unback-1"), &why));
    const std::string short_return = fingerprint(l);
    CHECK(!l.complete_recall(brt::Caller{1}, g.id, t.fence, 2 * GiB, &why));
    CHECK(!l.unback(ub(1, a.id, 0, brt::Kind::VramCommitted, 1, "kv-flex-unback-2"), &why));
    CHECK_EQ(fingerprint(l), short_return);
    /* A failed recall (0 returned) unlocks nothing. */
    REQUIRE(l.begin_recall(brt::Caller{1}, g.id, &t, &why));
    CHECK(l.complete_recall(brt::Caller{1}, g.id, t.fence, 0, &why));
    CHECK(!l.unback(ub(1, a.id, 0, brt::Kind::VramCommitted, 1, "kv-flex-unback-2"), &why));
    {
        const brt::View v = l.view();
        const brt::Line* ln = line_of(v, a.id, 0);
        REQUIRE(ln);
        CHECK_EQ(ln->realized[kVram], 4 * GiB);
        CHECK_EQ(ln->lent[kVram], 4 * GiB);
        CHECK_EQ(ln->unbacked[kVram], 4 * GiB);
    }
    /* The full return, then the rest is unbacked and the reservation retires. */
    REQUIRE(l.begin_recall(brt::Caller{1}, g.id, &t, &why));
    CHECK(l.complete_recall(brt::Caller{1}, g.id, t.fence, 4 * GiB, &why));
    CHECK(l.unback(ub(1, a.id, 0, brt::Kind::VramCommitted, 4 * GiB, "kv-flex-unback-2"), &why));
    {
        const brt::View v = l.view();
        const brt::Line* ln = line_of(v, a.id, 0);
        REQUIRE(ln);
        CHECK_EQ(ln->realized[kVram], std::int64_t{0});
        CHECK_EQ(ln->unbacked[kVram], 8 * GiB);
        CHECK_EQ(ln->unbacks.size(), std::size_t{3});
    }
    CHECK_EQ(l.epoch(), epoch);   /* no unback ever moved the epoch */
    CHECK(!l.unback(ub(1, a.id, 0, brt::Kind::VramCommitted, 1, "kv-flex-unback-3"), &why));
    CHECK(l.retire(brt::Caller{1}, a.id, &why));
    CHECK(!l.unback(ub(1, a.id, 0, brt::Kind::VramCommitted, 1, "kv-flex-unback-3"), &why));
    CHECK(has(why, "stale callback"));
}

TEST(unback_rolled_back_and_closing_grants_shrink_only_their_own_real_bytes) {
    /* A rollback leaves the real part Retiring; the engine then frees it in two steps before the
     * retire. A closed owner, too, frees in place. Neither step reaches what is held or another
     * kind, and the pool's two kinds are unbacked as two events, as they were realized. */
    brt::Ledger l;
    l.open(1);
    brt::Request q = load(6 * GiB, 4 * GiB);
    q.ranks[0].vram_pools = 6 * GiB;
    const brt::Admission a = l.reserve(1, q, one_card(l.epoch()), 0);
    REQUIRE(a.ok);
    std::string why;
    REQUIRE(l.realize(rz(1, a.id, 0, brt::Kind::VramCommitted, 6 * GiB, "weights-pool/vram"), &why));
    REQUIRE(l.realize(rz(1, a.id, 0, brt::Kind::VramPools, 6 * GiB, "weights-pool/commit"), &why));
    REQUIRE(l.realize(rz(1, a.id, 0, brt::Kind::Pinned, 1 * GiB, "pool-0"), &why));
    REQUIRE(l.rollback(brt::Caller{1}, a.id, &why));   /* the other 3 GiB of the pool never pin */
    REQUIRE(l.find(a.id) && l.find(a.id)->state == brt::ResState::Retiring);
    CHECK(l.close(1, &why));
    CHECK(l.session(1)->state == brt::SessionState::Retiring);
    const std::string rolled = fingerprint(l);
    /* What the rollback released was never real: nothing more of the pinned pool can be unbacked. */
    CHECK(!l.unback(ub(1, a.id, 0, brt::Kind::Pinned, 1 * GiB + 1, "pool-free"), &why));
    CHECK_EQ(fingerprint(l), rolled);
    CHECK(l.unback(ub(1, a.id, 0, brt::Kind::VramCommitted, 6 * GiB, "weights-pool-free/vram"), &why));
    CHECK(l.unback(ub(1, a.id, 0, brt::Kind::VramPools, 6 * GiB, "weights-pool-free/commit"), &why));
    CHECK(l.unback(ub(1, a.id, 0, brt::Kind::Pinned, 1 * GiB, "pool-free"), &why));
    const brt::View v = l.view();
    const brt::Line* ln = line_of(v, a.id, 0);
    REQUIRE(ln);
    for (std::size_t k = 0; k < brt::kKinds; ++k) {
        CHECK_EQ(ln->held[k], std::int64_t{0});
        CHECK_EQ(ln->realized[k], std::int64_t{0});
    }
    CHECK_EQ(ln->unbacked[kPinned], 1 * GiB);
    CHECK_EQ(ln->unbacked[kVram], 6 * GiB);
    CHECK_EQ(ln->receipts.size(), std::size_t{3});
    CHECK_EQ(ln->unbacks.size(), std::size_t{3});
    /* Still recorded until retired: a pending free is still a record. */
    CHECK(l.session(1)->state == brt::SessionState::Retiring);
    CHECK_EQ(l.retire_session(1), std::size_t{1});
    CHECK(l.session(1)->state == brt::SessionState::Closed);
}

TEST(unback_grow_increments_stay_separately_bounded_and_loans_split_per_increment) {
    /* The base carve and one grow are two reservations. An engine loan of 6 GiB to the slab spans
     * both, so it is two ledger loans; the grow is then shrunk away while the base keeps lending. */
    brt::Ledger l;
    l.open(1);
    const brt::Admission base = l.reserve(1, load(4 * GiB), one_card(l.epoch()), 0);
    REQUIRE(base.ok);
    const brt::Admission grow = l.reserve(1, load(4 * GiB), one_card(l.epoch()), 0);
    REQUIRE(grow.ok);
    std::string why;
    REQUIRE(l.realize(rz(1, base.id, 0, brt::Kind::VramCommitted, 4 * GiB, "kv-carve"), &why));
    REQUIRE(l.realize(rz(1, grow.id, 0, brt::Kind::VramCommitted, 4 * GiB, "kv-flex-0"), &why));
    /* Never pooled: neither increment lends more than its own backing. */
    const std::string both = fingerprint(l);
    CHECK_EQ(l.lend(kv_loan(1, base.id, 1, 6 * GiB)).code, std::string("lent-out"));
    CHECK_EQ(l.lend(kv_loan(1, grow.id, 1, 4 * GiB + 1)).code, std::string("lent-out"));
    CHECK_EQ(fingerprint(l), both);
    const brt::LoanGrant on_base = l.lend(kv_loan(1, base.id, 1, 4 * GiB));
    const brt::LoanGrant on_grow = l.lend(kv_loan(1, grow.id, 1, 2 * GiB));
    REQUIRE(on_base.ok && on_grow.ok);
    CHECK_EQ(l.totals().lent[kVram], 6 * GiB);

    /* The grow cannot shrink under its loan; the base's spare bytes do not help it. */
    const std::string lent = fingerprint(l);
    CHECK(!l.unback(ub(1, grow.id, 0, brt::Kind::VramCommitted, 4 * GiB, "kv-flex-unback-0"), &why));
    CHECK(has(why, "recall the loan"));
    CHECK(!l.unback(ub(1, base.id, 0, brt::Kind::VramCommitted, 1, "kv-flex-unback-0"), &why));   /* all lent */
    CHECK(!l.retire(brt::Caller{1}, grow.id, &why));
    CHECK_EQ(fingerprint(l), lent);
    /* Recall the grow's loan only, newest first; it comes back short, then the rest. */
    std::vector<brt::RecallTicket> fenced;
    CHECK_EQ(l.begin_recall_owner(brt::Caller{1}, grow.id, &fenced, &why), std::size_t{1});
    REQUIRE(fenced.size() == 1);
    CHECK(fenced[0].id == on_grow.id);
    CHECK(l.find_loan(on_base.id)->state == brt::LoanState::Lent);   /* the base's loan is untouched */
    CHECK(l.complete_recall(brt::Caller{1}, fenced[0].id, fenced[0].fence, 1 * GiB, &why));
    CHECK(!l.unback(ub(1, grow.id, 0, brt::Kind::VramCommitted, 3 * GiB + 1, "kv-flex-unback-0"), &why));
    CHECK(l.unback(ub(1, grow.id, 0, brt::Kind::VramCommitted, 3 * GiB, "kv-flex-unback-0"), &why));
    CHECK(!l.retire(brt::Caller{1}, grow.id, &why));
    CHECK(has(why, "still lends 1"));
    fenced.clear();
    CHECK_EQ(l.begin_recall_owner(brt::Caller{1}, grow.id, &fenced, &why), std::size_t{1});
    REQUIRE(fenced.size() == 1);
    CHECK(l.complete_recall(brt::Caller{1}, fenced[0].id, fenced[0].fence, 1 * GiB, &why));
    CHECK(l.unback(ub(1, grow.id, 0, brt::Kind::VramCommitted, 1 * GiB, "kv-flex-unback-1"), &why));
    CHECK(l.retire(brt::Caller{1}, grow.id, &why));
    /* The base is exactly as it was: its loan, its realized bytes, nothing unbacked. */
    const brt::View v = l.view();
    const brt::Line* b = line_of(v, base.id, 0);
    REQUIRE(b);
    CHECK_EQ(b->realized[kVram], 4 * GiB);
    CHECK_EQ(b->lent[kVram], 4 * GiB);
    CHECK_EQ(b->unbacked[kVram], std::int64_t{0});
    CHECK_EQ(l.totals().lent[kVram], 4 * GiB);
    CHECK(!l.retire(brt::Caller{1}, base.id, &why));
    CHECK(has(why, "still lends 1"));
}

TEST(own_host_checks_the_party_in_every_state_and_after_stop) {
    Started s;
    std::string why;
    const brt::SessionId a = s.h.open_session(&why);   /* owns and lends */
    const brt::SessionId b = s.h.open_session(&why);   /* borrows */
    const brt::SessionId c = s.h.open_session(&why);   /* a stranger */
    const brt::Admission ra = brt::HostTestAccess::reserve(s.h, a, load_with_section(10 * GiB, 0), s.cap());
    REQUIRE(ra.ok);
    const std::uint64_t inc = incarnation(*s.h.view(), ra.id, kMb);
    REQUIRE(s.h.realize(rz(a, ra.id, 0, brt::Kind::VramCommitted, 10 * GiB, "vram"), &why));
    const brt::LoanGrant g = s.h.lend(kv_loan(a, ra.id, b, 4 * GiB));
    REQUIRE(g.ok);
    CHECK_EQ(s.h.lend(kv_loan(c, ra.id, c, 1)).code, std::string("not-owner"));
    CHECK_EQ(s.h.lend(kv_loan(b, ra.id, b, 1)).code, std::string("not-owner"));   /* no re-lending */
    const std::string running = fingerprint(s.h);

    /* Strangers and the borrower, where it is not a party, change nothing through the host. */
    brt::RecallTicket t;
    std::vector<brt::RecallTicket> fenced;
    for (const brt::SessionId who : {c, b}) {
        const brt::Caller by{who};
        CHECK(!s.h.rollback(by, ra.id, &why));
        CHECK(!s.h.retire(by, ra.id, &why));
        CHECK(!s.h.realize_section(by, ra.id, kMb, inc, &why));
        CHECK(!s.h.begin_recall(by, g.id, &t, &why));
        CHECK(has(why, "only the lender recalls"));
        CHECK_EQ(s.h.begin_recall_owner(by, ra.id, &fenced, &why), std::size_t{0});
        CHECK(!s.h.unback(ub(who, ra.id, 0, brt::Kind::VramCommitted, 1, "kv-flex-unback-0"), &why));
    }
    CHECK(fenced.empty());
    CHECK_EQ(fingerprint(s.h), running);

    /* Concurrently: the stranger hammers every call while the owner unbacks its 6 unlent GiB in
     * distinct 1 GiB events. Every owner event lands once, no stranger call lands at all. */
    constexpr int kThreads = 8;
    std::atomic<bool> go{false};
    std::atomic<int> owner_ok{0}, owner_refused{0}, stranger_ok{0};
    std::vector<std::thread> threads;
    for (int i = 0; i < kThreads; ++i)
        threads.emplace_back([&, i] {
            while (!go.load()) std::this_thread::yield();
            const std::string ev = "park-decommit-" + std::to_string(i);
            if (s.h.unback(ub(a, ra.id, 0, brt::Kind::VramCommitted, 1 * GiB, ev.c_str()))) ++owner_ok;
            else ++owner_refused;
            brt::RecallTicket x;
            std::vector<brt::RecallTicket> xs;
            if (s.h.unback(ub(c, ra.id, 0, brt::Kind::VramCommitted, 1, ev.c_str()))) ++stranger_ok;
            if (s.h.retire(brt::Caller{c}, ra.id)) ++stranger_ok;
            if (s.h.rollback(brt::Caller{c}, ra.id)) ++stranger_ok;
            if (s.h.begin_recall(brt::Caller{c}, g.id, &x)) ++stranger_ok;
            if (s.h.begin_recall_owner(brt::Caller{c}, ra.id, &xs) != 0) ++stranger_ok;
            if (s.h.lend(kv_loan(c, ra.id, c, 1)).ok) ++stranger_ok;
        });
    go = true;
    for (auto& th : threads) th.join();
    CHECK_EQ(owner_ok.load(), 6);   /* 10 realized, 4 lent */
    CHECK_EQ(owner_refused.load(), kThreads - 6);
    CHECK_EQ(stranger_ok.load(), 0);
    {
        const auto v = s.h.view();
        const brt::Line* ln = line_of(*v, ra.id, 0);
        REQUIRE(ln);
        CHECK_EQ(ln->realized[kVram], 4 * GiB);
        CHECK_EQ(ln->lent[kVram], 4 * GiB);
        CHECK_EQ(ln->unbacked[kVram], 6 * GiB);
        CHECK_EQ(ln->unbacks.size(), std::size_t{6});
    }

    /* The stop recalls the loan; late callbacks still name their party. */
    std::size_t abandoned = 0;
    CHECK(s.h.stop(&abandoned));
    CHECK_EQ(abandoned, std::size_t{2});   /* the owner holds, the borrower borrows */
    REQUIRE(s.h.view()->loans.size() == 1);
    const brt::Fence stop_fence = s.h.view()->loans[0].fence;
    const std::string stopped = fingerprint(s.h);
    CHECK(!s.h.begin_recall(brt::Caller{a}, g.id, &t, &why));
    CHECK(has(why, "quiesced"));
    CHECK_EQ(s.h.begin_recall_owner(brt::Caller{a}, ra.id, &fenced, &why), std::size_t{0});
    CHECK(has(why, "quiesced"));
    CHECK(!s.h.complete_recall(brt::Caller{c}, g.id, stop_fence, 4 * GiB, &why));
    CHECK(has(why, "only a party to it"));
    CHECK(!s.h.unback(ub(c, ra.id, 0, brt::Kind::VramCommitted, 1, "late-unback"), &why));
    CHECK(!s.h.retire(brt::Caller{c}, ra.id, &why));
    CHECK(!s.h.realize_section(brt::Caller{a}, ra.id, kMb, inc, &why));   /* nothing becomes real */
    CHECK_EQ(fingerprint(s.h), stopped);
    /* The borrower reports a short return late; only that comes back for the owner to free. */
    CHECK(s.h.complete_recall(brt::Caller{b}, g.id, stop_fence, 1 * GiB, &why));
    CHECK(!s.h.complete_recall(brt::Caller{b}, g.id, stop_fence, 1 * GiB, &why));   /* the fence is spent */
    CHECK(!s.h.unback(ub(a, ra.id, 0, brt::Kind::VramCommitted, 1 * GiB + 1, "late-unback"), &why));
    CHECK(s.h.unback(ub(a, ra.id, 0, brt::Kind::VramCommitted, 1 * GiB, "late-unback"), &why));
    CHECK(!s.h.retire(brt::Caller{a}, ra.id, &why));
    const brt::Fence rest = s.h.view()->loans[0].fence;
    CHECK(rest != stop_fence);
    CHECK(s.h.complete_recall(brt::Caller{a}, g.id, rest, 3 * GiB, &why));
    CHECK_EQ(s.h.abandoned_sessions(), std::size_t{1});   /* the borrower settled */
    CHECK(!s.h.retire(brt::Caller{c}, ra.id, &why));
    CHECK(s.h.retire(brt::Caller{a}, ra.id, &why));
    CHECK_EQ(s.h.abandoned_sessions(), std::size_t{0});
    CHECK(s.h.view()->reservations.empty() && s.h.view()->loans.empty() && s.h.view()->sections.empty());
}

TEST(unback_concurrent_replays_and_lends_never_overstate_backing) {
    Started s;
    std::string why;
    const brt::SessionId a = s.h.open_session(&why);
    const brt::Admission ra = brt::HostTestAccess::reserve(s.h, a, load(8 * GiB), s.cap());
    REQUIRE(ra.ok);
    REQUIRE(s.h.realize(rz(a, ra.id, 0, brt::Kind::VramCommitted, 8 * GiB, "vram"), &why));
    constexpr int kThreads = 16;

    /* One unback callback delivered by every thread at once: exactly one frees its bytes. */
    {
        const auto gen = s.h.view()->generation;
        const auto epoch = s.h.live_epoch();
        std::atomic<bool> go{false};
        std::atomic<int> ok{0}, duplicate{0}, other{0};
        std::vector<std::thread> threads;
        for (int i = 0; i < kThreads; ++i)
            threads.emplace_back([&] {
                while (!go.load()) std::this_thread::yield();
                std::string w;
                if (s.h.unback(ub(a, ra.id, 0, brt::Kind::VramCommitted, 1 * GiB, "kv-flex-unback-0"), &w)) ++ok;
                else if (has(w, "duplicate callback")) ++duplicate;
                else ++other;
            });
        go = true;
        for (auto& t : threads) t.join();
        CHECK_EQ(ok.load(), 1);
        CHECK_EQ(duplicate.load(), kThreads - 1);
        CHECK_EQ(other.load(), 0);
        CHECK_EQ(s.h.view()->generation, gen + 1);
        CHECK_EQ(s.h.live_epoch(), epoch);
    }

    /* Lends and unbacks race for the 7 GiB left: together they take exactly 7, never more. */
    std::atomic<bool> go{false};
    std::atomic<int> lent{0}, unbacked{0}, lent_out{0}, cannot{0}, other{0};
    std::vector<std::thread> threads;
    for (int i = 0; i < kThreads; ++i)
        threads.emplace_back([&, i] {
            while (!go.load()) std::this_thread::yield();
            if (i % 2) {
                const brt::LoanGrant gr = s.h.lend(kv_loan(a, ra.id, a, 1 * GiB));
                if (gr.ok) ++lent;
                else if (gr.code == "lent-out") ++lent_out;
                else ++other;
            } else {
                std::string w;
                const std::string ev = "park-decommit-" + std::to_string(i);
                if (s.h.unback(ub(a, ra.id, 0, brt::Kind::VramCommitted, 1 * GiB, ev.c_str()), &w)) ++unbacked;
                else if (has(w, "cannot unback")) ++cannot;
                else ++other;
            }
        });
    go = true;
    for (auto& t : threads) t.join();
    CHECK_EQ(lent.load() + unbacked.load(), 7);
    CHECK_EQ(lent_out.load() + cannot.load(), kThreads - 7);
    CHECK_EQ(other.load(), 0);
    const auto v = s.h.view();
    const brt::Line* ln = line_of(*v, ra.id, 0);
    REQUIRE(ln);
    CHECK_EQ(ln->lent[kVram], lent.load() * GiB);
    CHECK_EQ(ln->realized[kVram], 8 * GiB - (unbacked.load() + 1) * GiB);
    CHECK_EQ(ln->realized[kVram], ln->lent[kVram]);   /* every byte still backed is lent, none twice */
    CHECK_EQ(ln->unbacked[kVram], (unbacked.load() + 1) * GiB);
    CHECK_EQ(v->totals.lent[kVram], ln->lent[kVram]);
    CHECK_EQ(v->loans.size(), static_cast<std::size_t>(lent.load()));
}

/* ------------------------------------------------------------------ the grant's exception safety */

/* Ledger::reserve with one allocation failed: `fail_at` is the allocation point that throws
 * std::bad_alloc; *points (when given) is how many points the call reached. True when it threw. */
bool reserve_failing(brt::Ledger& l, brt::SessionId sid, const brt::Request& req, const brt::Capacity& c,
                     std::size_t fail_at, std::size_t* points = nullptr) {
    std::size_t seen = 0;
    try {
        (void)brt::LedgerTestAccess::reserve_probed(l, sid, req, c, 0, [&](std::size_t n) {
            seen = n + 1;
            if (n == fail_at) throw std::bad_alloc();
        });
    } catch (const std::bad_alloc&) {
        if (points) *points = seen;
        return true;
    }
    if (points) *points = seen;
    return false;
}

/* Two ranks (rank 1 asks for nothing and makes no line), an existing pinned section shared again
 * and a pageable section charged afresh. */
brt::Request grant_with_sections() {
    brt::Request r = load(4 * GiB, 1 * GiB);
    r.what = "grow with sections";
    brt::RankNeed idle;
    idle.rank = 1;
    idle.card = 9;
    r.ranks.push_back(idle);
    r.sections.push_back({kMb, 1 * GiB, true, kPipe});
    r.sections.push_back({kTable, 2 * GiB, false, brt::SectionOrigin::TableShare});
    return r;
}

TEST(reserve_failed_allocation_at_every_point_leaves_no_trace_and_the_retry_matches) {
    brt::Ledger base;
    base.open(1);
    base.open(2);
    const brt::Admission first = base.reserve(1, load_with_section(10 * GiB, 2 * GiB), one_card(base.epoch()), 0);
    REQUIRE(first.ok);
    const brt::Capacity c = one_card(base.epoch());
    const brt::Request req = grant_with_sections();

    /* The control: the same grant with no failure, every point counted. */
    brt::Ledger control = base;
    std::size_t points = 0;
    const brt::Admission want = brt::LedgerTestAccess::reserve_probed(control, 2, req, c, 0,
                                                                      [&](std::size_t n) { points = n + 1; });
    REQUIRE(want.ok);
    /* what, lines, added, shared, the references, a key per reference (2), the fresh section's key,
     * then room in sections_, the session's list and res_. */
    CHECK_EQ(points, std::size_t{11});
    const std::string granted = fingerprint(control);
    const std::uint64_t inc_shared = incarnation(control, want.id, kMb);
    const std::uint64_t inc_fresh = incarnation(control, want.id, kTable);
    CHECK(inc_shared != 0 && inc_shared == incarnation(base, first.id, kMb));   /* the same section */
    CHECK(inc_fresh > inc_shared);
    CHECK_EQ(lines_of(control.view(), want.id), std::size_t{1});                  /* rank 1 makes none */
    CHECK_EQ(control.totals().sections_pageable, 2 * GiB);

    const std::string idle = fingerprint(base);
    for (std::size_t k = 0; k < points; ++k) {
        brt::Ledger trial = base;
        std::size_t reached = 0;
        CHECK(reserve_failing(trial, 2, req, c, k, &reached));
        CHECK_EQ(reached, k + 1);                    /* it stopped at the failed allocation */
        CHECK_EQ(fingerprint(trial), idle);          /* sessions, reservations, refs, totals, gen, epoch */
        CHECK_EQ(trial.generation(), base.generation());
        CHECK_EQ(trial.epoch(), base.epoch());
        CHECK(trial.find(want.id) == nullptr);
        /* No id, incarnation or generation was consumed: the retry is the control's grant. */
        const brt::Admission again = trial.reserve(2, req, c, 0);
        REQUIRE(again.ok);
        CHECK_EQ(again.id, want.id);
        CHECK_EQ(again.generation, want.generation);
        CHECK_EQ(incarnation(trial, again.id, kMb), inc_shared);
        CHECK_EQ(incarnation(trial, again.id, kTable), inc_fresh);
        CHECK_EQ(fingerprint(trial), granted);
    }
    /* A point past the last is never reached: the grant completes. */
    brt::Ledger past = base;
    CHECK(!reserve_failing(past, 2, req, c, points));
    CHECK_EQ(fingerprint(past), granted);

    /* A refusal decides before the grant: it reaches no allocation point and changes nothing. */
    brt::Ledger refused = base;
    std::size_t none = 0;
    const brt::Admission o = brt::LedgerTestAccess::reserve_probed(refused, 2, pins(40 * GiB), c, 0,
                                                                   [&](std::size_t n) { none = n + 1; });
    CHECK(!o.ok && o.code == "proc-cap");
    CHECK_EQ(none, std::size_t{0});
    CHECK_EQ(fingerprint(refused), idle);
}

TEST(reserve_failed_first_grant_of_a_session_and_of_a_ledger_leaves_no_trace) {
    /* An empty ledger: the first reservation, the first section and the session's first entry. */
    brt::Ledger base;
    base.open(1);
    const brt::Capacity c = one_card(base.epoch());
    const brt::Request req = load_with_section(6 * GiB, 1 * GiB);
    brt::Ledger control = base;
    const brt::Admission want = control.reserve(1, req, c, 0);
    REQUIRE(want.ok);
    CHECK_EQ(want.id, brt::ReservationId{1});
    const std::string idle = fingerprint(base);
    std::size_t points = 0;
    {
        brt::Ledger count = base;
        CHECK(!reserve_failing(count, 1, req, c, std::numeric_limits<std::size_t>::max(), &points));
    }
    REQUIRE(points > 0);
    for (std::size_t k = 0; k < points; ++k) {
        brt::Ledger trial = base;
        CHECK(reserve_failing(trial, 1, req, c, k));
        CHECK_EQ(fingerprint(trial), idle);
        CHECK(trial.view().sections.empty());
        CHECK(trial.session(1)->reservations.empty());
        std::string why;
        CHECK(trial.close(1, &why));   /* nothing held: the session closes outright */
        CHECK(trial.session(1)->state == brt::SessionState::Closed);
    }
    /* A failure through a probe that throws something else propagates it unchanged. */
    brt::Ledger other = base;
    bool threw = false;
    try {
        (void)brt::LedgerTestAccess::reserve_probed(other, 1, req, c, 0, [](std::size_t n) {
            if (n == 2) throw std::length_error("a test");
        });
    } catch (const std::length_error&) {
        threw = true;
    }
    CHECK(threw);
    CHECK_EQ(fingerprint(other), idle);
    CHECK_EQ(other.reserve(1, req, c, 0).id, want.id);
}

TEST(reserve_list_grows_geometrically_and_every_grant_keeps_its_id) {
    brt::Ledger l;
    l.open(1);
    const brt::Capacity c = one_card(l.epoch());
    std::size_t growths = 0, cap = brt::LedgerTestAccess::reservations_capacity(l);
    constexpr std::size_t kGrants = 1000;
    for (std::size_t i = 0; i < kGrants; ++i) {
        const brt::Admission a = l.reserve(1, pins(0), c, 0);   /* no line: only the record */
        REQUIRE(a.ok);
        CHECK_EQ(a.id, static_cast<brt::ReservationId>(i + 1));
        const std::size_t now = brt::LedgerTestAccess::reservations_capacity(l);
        if (now != cap) ++growths;
        CHECK(now >= i + 1);
        cap = now;
    }
    /* Doubling: about log2(1000) + 1 reallocations, never one a grant. */
    CHECK(growths <= 12);
    CHECK_EQ(l.view().reservations.size(), kGrants);
    CHECK_EQ(l.session(1)->reservations.size(), kGrants);
    CHECK_EQ(l.view().reservations.front().id, brt::ReservationId{1});
    CHECK_EQ(l.view().reservations.back().id, static_cast<brt::ReservationId>(kGrants));
}

TEST(reserve_counters_that_would_wrap_are_refused_as_overflow_with_no_trace) {
    constexpr std::uint64_t kTop = std::numeric_limits<std::uint64_t>::max();
    const auto with = [](std::uint64_t next_res, std::uint64_t next_section, std::uint64_t generation) {
        brt::Ledger l;
        l.open(1);
        brt::LedgerTestAccess::set_counters(l, next_res, next_section, generation);
        return l;
    };
    const auto refused = [](brt::Ledger& l, const brt::Request& req) {
        const std::string before = fingerprint(l);
        std::size_t reached = 0;
        const brt::Admission a = brt::LedgerTestAccess::reserve_probed(l, 1, req, one_card(l.epoch()), 0,
                                                                       [&](std::size_t n) { reached = n + 1; });
        CHECK(!a.ok && a.code == "overflow");
        CHECK_EQ(a.id, brt::ReservationId{0});
        CHECK_EQ(reached, std::size_t{0});
        CHECK_EQ(fingerprint(l), before);
    };
    {
        brt::Ledger l = with(kTop, 1, 1);   /* the next id would wrap to 0 */
        refused(l, pins(1 * GiB));
    }
    {
        brt::Ledger l = with(1, 1, kTop);   /* the generation would wrap */
        refused(l, pins(1 * GiB));
    }
    {
        brt::Ledger l = with(1, kTop, 1);   /* a fresh section would take the last incarnation */
        refused(l, pipe_only(kMb, 1 * GiB));
        /* With no section charged afresh nothing is consumed: still granted. */
        const brt::Admission a = l.reserve(1, pins(1 * GiB), one_card(l.epoch()), 0);
        CHECK(a.ok);
        CHECK_EQ(a.id, brt::ReservationId{1});
    }
    {
        brt::Ledger l = with(kTop - 1, kTop - 1, kTop - 1);   /* the last of each is granted */
        const brt::Admission a = l.reserve(1, pipe_only(kMb, 1 * GiB), one_card(l.epoch()), 0);
        REQUIRE(a.ok);
        CHECK_EQ(a.id, brt::ReservationId{kTop - 1});
        CHECK_EQ(a.generation, std::uint64_t{kTop});
        CHECK_EQ(incarnation(l, a.id, kMb), std::uint64_t{kTop - 1});
        refused(l, pins(1 * GiB));   /* then every counter is at its end */
    }
}

/* ------------------------------------------------------------------ review bounds (N1, N2)
 *
 * bounds_*  a rank's card pools never exceed the committed VRAM they are part of (N1): refused
 *           invalid raw and by admit_live before any reading, the exact boundary granted, an
 *           unrecorded committed figure and unrecorded pools decided as before. No total of the
 *           account passes int64 across grants, ranks or cards (N2): address-only bytes, committed
 *           VRAM on several cards and realized (then lent) bytes all count, the exact boundary is
 *           granted and one byte past it refused (overflow) with no trace, raw and through
 *           admit_live, and a dry estimate still marks what it cannot verify. */

TEST(bounds_n1_card_pools_past_committed_vram_are_invalid_raw_and_live) {
    const auto need = [](std::int64_t committed, std::int64_t pools) {
        brt::Request r = on_card(3, committed);
        r.ranks[0].vram_pools = pools;
        return r;
    };
    brt::Ledger l;
    l.open(1);
    brt::Capacity c = one_card(l.epoch());
    c.pool_backing = brt::PoolBacking::VirtualMemory;   /* the pools charge no job object */
    const brt::View before = l.view();
    /* The review's case (a recorded 0 with 20 GiB of pools on card 3), and one byte past a match. */
    for (const brt::Request& bad : {need(0, 20 * GiB), need(20 * GiB, 20 * GiB + 1)}) {
        const brt::Admission dry = l.plan(1, bad, c);
        CHECK(!dry.ok && dry.code == "invalid");
        CHECK(has(dry.text, "exceed its committed VRAM"));
        CHECK_EQ(l.preflight(bad, c).code, std::string("invalid"));
        const brt::Admission g = l.reserve(1, bad, c, 0);
        CHECK(!g.ok && g.code == "invalid" && g.id == 0);
    }
    /* Reserved address space holds no pool either. */
    brt::Request addr = on_card(3, 0, 64 * GiB);
    addr.ranks[0].vram_pools = 1;
    CHECK_EQ(l.reserve(1, addr, c, 0).code, std::string("invalid"));
    check_unmutated(before, l.view());
    /* The exact boundary: granted, and its committed bytes are asked of the card. */
    REQUIRE(l.reserve(1, need(20 * GiB, 20 * GiB), c, 0).ok);
    CHECK_EQ(l.totals().held[kVram], 20 * GiB);
    CHECK_EQ(l.reserve(1, need(12 * GiB, 12 * GiB), c, 0).code, std::string("vram"));   /* 32 > 31 GiB free */
    /* Committed VRAM not recorded bounds nothing: planned with the rank listed, never granted. */
    brt::Request unrec = need(0, 20 * GiB);
    unrec.ranks[0].vram_committed_known = false;
    const brt::Admission up = l.plan(1, unrec, c);
    CHECK(up.ok && up.vram_unrecorded == std::vector<int>{0});
    CHECK_EQ(l.reserve(1, unrec, c, 0).code, std::string("incomplete-request"));
    /* Pools not recorded: decided as before (virtual memory: no job object question). */
    brt::Request pools_unknown = need(5 * GiB, 0);
    pools_unknown.ranks[0].vram_pools_known = false;
    CHECK(l.reserve(1, pools_unknown, c, 0).ok);

    /* Through the host: refused before any reading, leaving the host as it was. */
    Started s;
    std::string why;
    const brt::SessionId a = s.h.open_session(&why);
    FakeSource src;
    src.pool_backing = brt::PoolBacking::VirtualMemory;
    const auto hb0 = s.h.view();
    for (const brt::Request& bad : {need(0, 20 * GiB), need(20 * GiB, 20 * GiB + 1)}) {
        const brt::LiveAdmission lv = s.h.admit_live(a, bad, src);
        CHECK(!lv.captured && !lv.admission.ok && lv.admission.code == "invalid" && lv.admission.id == 0);
        CHECK(has(lv.admission.text, "exceed its committed VRAM"));
    }
    CHECK_EQ(src.reads(), 0);
    check_unmutated(*hb0, *s.h.view());
    const brt::LiveAdmission ok = s.h.admit_live(a, need(20 * GiB, 20 * GiB), src);
    CHECK(ok.captured && ok.admission.ok);
    CHECK_EQ(s.h.admit_live(a, unrec, src).admission.code, std::string("incomplete-request"));
}

TEST(bounds_n2_totals_across_grants_ranks_and_cards_never_pass_int64) {
    constexpr std::int64_t kMax = std::numeric_limits<std::int64_t>::max();
    constexpr std::int64_t kHalf = kMax / 2 + 1;   /* two of these pass int64 */
    constexpr auto kReserved = static_cast<std::size_t>(brt::Kind::VramReserved);
    std::string why;

    /* The review's case: two grants of address space only, each at int64's end. Each passes the
     * per-rank check; the second is refused (overflow) before the totals could wrap. */
    brt::Ledger l;
    l.open(1);
    const brt::Admission first = l.reserve(1, on_card(3, 0, kMax), one_card(l.epoch()), 0);
    REQUIRE(first.ok);
    const brt::View one = l.view();
    const brt::Admission dry = l.plan(1, on_card(3, 0, kMax), one_card(l.epoch()));
    CHECK(!dry.ok && dry.code == "overflow");
    CHECK(has(dry.text, "vram-reserved"));
    CHECK_EQ(l.preflight(on_card(3, 0, 1), one_card(l.epoch())).code, std::string("overflow"));   /* one byte past */
    const brt::Admission second = l.reserve(1, on_card(3, 0, kMax), one_card(l.epoch()), 0);
    CHECK(!second.ok && second.code == "overflow" && second.id == 0);
    check_unmutated(one, l.view());
    CHECK_EQ(l.totals().held[kReserved], kMax);
    CHECK_EQ(l.view().totals.held[kReserved], kMax);
    /* A dry estimate still marks a card it cannot read and decides the rest. */
    const brt::Admission marked = l.plan(1, on_card(5, 1 * GiB), one_card(l.epoch()));
    CHECK(marked.ok && marked.unverified_cards == std::vector<int>{5});
    /* The exact boundary once the first grant is retired: kMax - 1 and 1 are granted, 1 more is not. */
    REQUIRE(l.retire(brt::Caller{1}, first.id, &why));
    REQUIRE(l.reserve(1, on_card(3, 0, kMax - 1), one_card(l.epoch()), 0).ok);
    REQUIRE(l.reserve(1, on_card(9, 0, 1), one_card(l.epoch()), 0).ok);
    CHECK_EQ(l.totals().held[kReserved], kMax);
    CHECK_EQ(l.reserve(1, on_card(9, 0, 1), one_card(l.epoch()), 0).code, std::string("overflow"));

    /* One request whose ranks pass int64 together. */
    brt::Ledger r;
    r.open(1);
    brt::Request ranks = on_card(3, 0, kHalf);
    ranks.ranks.push_back(on_card(9, 0, kHalf, 1).ranks[0]);
    CHECK_EQ(r.plan(1, ranks, one_card(r.epoch())).code, std::string("overflow"));
    CHECK_EQ(r.reserve(1, ranks, one_card(r.epoch()), 0).code, std::string("overflow"));
    CHECK(r.view().reservations.empty());

    /* Committed VRAM on two cards, each within its own int64 reading: realized bytes count too, so
     * the lent total (never more than what is realized) cannot wrap either. */
    brt::Ledger v;
    v.open(1);
    const auto huge = [&v] {
        constexpr std::int64_t top = std::numeric_limits<std::int64_t>::max();
        brt::Capacity c = one_card(v.epoch());
        c.cards = {{3, hb::Bytes::known(top)}, {9, hb::Bytes::known(top)}};
        return c;
    };
    const brt::Admission a = v.reserve(1, on_card(3, kHalf), huge(), 0);
    REQUIRE(a.ok);
    REQUIRE(v.realize(rz(1, a.id, 0, brt::Kind::VramCommitted, kHalf, "card-3"), &why));
    const brt::View realized = v.view();
    const brt::Admission past = v.reserve(1, on_card(9, kHalf), huge(), 0);   /* card 9 alone fits */
    CHECK(!past.ok && past.code == "overflow" && past.id == 0);
    CHECK(has(past.text, "vram-committed"));
    check_unmutated(realized, v.view());
    const brt::Admission b = v.reserve(1, on_card(9, kHalf - 1), huge(), 0);   /* exactly kMax in all */
    REQUIRE(b.ok);
    REQUIRE(v.realize(rz(1, b.id, 0, brt::Kind::VramCommitted, kHalf - 1, "card-9"), &why));
    REQUIRE(v.lend(kv_loan(1, a.id, 1, kHalf)).ok);
    REQUIRE(v.lend(kv_loan(1, b.id, 1, kHalf - 1)).ok);
    CHECK_EQ(v.totals().lent[kVram], kMax);
    CHECK(v.plan(1, on_card(3, 0, 1), huge()).ok);   /* address space is another kind: still room */
    CHECK_EQ(v.plan(1, on_card(3, 1), huge()).code, std::string("overflow"));   /* card 3 alone fits */

    /* Through the host: the live capture is taken, and the grant is refused with no trace. */
    Started s;
    const brt::SessionId h = s.h.open_session(&why);
    FakeSource src;
    REQUIRE(s.h.admit_live(h, on_card(3, 0, kMax), src).admission.ok);
    const auto hb1 = s.h.view();
    const brt::LiveAdmission lv = s.h.admit_live(h, on_card(3, 0, 1), src);
    CHECK(lv.captured && !lv.admission.ok && lv.admission.code == "overflow" && lv.admission.id == 0);
    check_unmutated(*hb1, *s.h.view());
    CHECK_EQ(s.h.view()->totals.held[kReserved], kMax);
}

/* ------------------------------------------------------------------ shared section views (B1, B2, N4) */

/* `bytes` of pageable RAM on no card (a RAM store): host RAM and commit only. */
brt::Request ram_only(std::int64_t bytes) {
    brt::Request r;
    r.what = "ram store";
    brt::RankNeed n;
    n.card = -1;
    n.pageable = bytes;
    r.ranks.push_back(n);
    return r;
}

/* One card, a shared budget of `budget` (the pin room is budget - 2 GiB of margin - 1 GiB of
 * staging), `engine_pinned` live pins and `avail` Available, stamped with `l`'s epoch. */
brt::Capacity reading(const brt::Ledger& l, std::int64_t budget, std::int64_t engine_pinned, std::int64_t avail) {
    brt::Capacity c = machine(budget, 1, avail, l.epoch());
    c.engine_pinned = engine_pinned;
    return c;
}

/* The ledger's section charges: (physical pinned, physical pageable, pending views' pins). */
void check_sections(const brt::Ledger& l, std::int64_t pinned, std::int64_t pageable, std::int64_t views) {
    const brt::Totals t = l.totals();
    CHECK_EQ(t.sections_pinned, pinned);
    CHECK_EQ(t.sections_pageable, pageable);
    CHECK_EQ(t.section_views_pinned, views);
}

/* The W2 review's F1, F2 and F4 (brt-budget.physical). One 21 GiB budget on one card is a 19 GiB
 * cap and 18 GiB of pins after staging; the floor is 6 GiB and the live pin path's physical
 * reserve 1 GiB; the n-gram table is 8 GiB pinned. */

/* A further view of a resident section is pinned through pin_reserve, whose hb::admit_pin needs the
 * view's bytes plus 1 GiB in Available when it is mapped, although the view takes no RAM. */
TEST(section_extra_view_is_refused_where_the_live_pin_path_lacks_available) {
    brt::Ledger l;
    for (brt::SessionId id : {1, 2, 3}) l.open(id);
    std::string why;
    /* 1. Available 15 GiB: session 1 reserves the table, 15 - 6 - 8 = 1 GiB above the floor. */
    const brt::Capacity c15 = reading(l, 21 * GiB, 0, 15 * GiB);
    const brt::Admission s1 = l.reserve(1, section_only(kTable, 8 * GiB), c15, 0);
    REQUIRE(s1.ok);
    /* 2. Session 2 asks for a view of it: 8 + 8 = 16 GiB of pins fit, and the view takes no RAM, but
     * once session 1 has mapped, Available is 7 GiB and 7 - 1 < 8: the live path would refuse the
     * second mapping during setup. Refused now, by plan(), preflight() and reserve() alike, with no
     * trace, and the real rooms reported. */
    const std::string before = fingerprint(l);
    const auto gen = l.generation(), epoch = l.epoch();
    const brt::Admission r2 = l.reserve(2, section_only(kTable, 8 * GiB), c15, 0);
    CHECK(!r2.ok);
    CHECK_EQ(r2.code, std::string("physical-now"));
    CHECK(r2.host == hb::Reason::PhysicalNow);
    CHECK(has(r2.text, "host memory check [physical-now]"));
    CHECK(has(r2.text, "8.00 GiB"));
    CHECK_EQ(r2.id, brt::ReservationId{0});
    CHECK(r2.budget.host_room == hb::Bytes::known(1 * GiB));    /* the physical pass's room, not Unbounded */
    CHECK(r2.budget.pin_room == hb::Bytes::known(10 * GiB));    /* 18 - the table's 8 */
    CHECK_EQ(l.plan(2, section_only(kTable, 8 * GiB), c15).code, std::string("physical-now"));
    CHECK_EQ(l.preflight(section_only(kTable, 8 * GiB), c15).code, std::string("physical-now"));
    CHECK_EQ(fingerprint(l), before);
    CHECK_EQ(l.generation(), gen);
    CHECK_EQ(l.epoch(), epoch);
    /* 3. The exact boundary before any mapping: with 17 GiB, Available at the second mapping is at
     * worst 17 - 8 = 9 GiB, and 9 - 1 = 8 covers the view exactly. A byte less is refused. */
    CHECK_EQ(l.plan(2, section_only(kTable, 8 * GiB), reading(l, 21 * GiB, 0, 17 * GiB - 1)).code,
             std::string("physical-now"));
    CHECK_EQ(fingerprint(l), before);
    const brt::Capacity c17 = reading(l, 21 * GiB, 0, 17 * GiB);
    const brt::Admission s2 = l.reserve(2, section_only(kTable, 8 * GiB), c17, 0);
    REQUIRE(s2.ok);
    check_sections(l, 8 * GiB, 0, 8 * GiB);   /* the view is a pin; the pages are charged once */
    /* The transient room stays reserved against later, unrelated grants: none is left above the
     * view's 9 GiB, though 3 GiB remain above the floor. The floor is still decided first. */
    CHECK(l.plan(3, ram_only(0), c17).ok);
    CHECK_EQ(l.plan(3, ram_only(1), c17).code, std::string("physical-now"));
    CHECK_EQ(l.plan(3, ram_only(3 * GiB), c17).code, std::string("physical-now"));
    CHECK_EQ(l.plan(3, ram_only(3 * GiB + 1), c17).code, std::string("host-floor"));
    CHECK_EQ(l.plan(3, pins(1), c17).code, std::string("physical-now"));
    /* 4. Session 1 maps: 8 GiB pinned live, Available 9 GiB. The live path's own check for session
     * 2's mapping holds exactly, and fails a byte lower; the ledger keeps that room. */
    REQUIRE(l.realize_section(brt::Caller{1}, s1.id, kTable, incarnation(l, s1.id, kTable), &why));
    check_sections(l, 0, 0, 8 * GiB);
    const brt::Capacity c9 = reading(l, 21 * GiB, 8 * GiB, 9 * GiB);
    hb::Charges map2;
    map2.pinned_now = c9.engine_pinned;
    map2.pins_new = 8 * GiB;
    CHECK(hb::admit_pin(c9.machine, map2).ok);
    hb::Snapshot lower = c9.machine;
    lower.ram_avail = hb::Bytes::known(9 * GiB - 1);
    CHECK(hb::admit_pin(lower, map2).why == hb::Reason::PhysicalNow);
    CHECK(l.plan(3, ram_only(0), c9).ok);
    CHECK_EQ(l.plan(3, ram_only(1), c9).code, std::string("physical-now"));
    /* 5. Session 2 maps: both views live, Available unchanged, and no further view pending. All
     * 3 GiB above the floor are free for RAM again: the table's pages were counted once. */
    REQUIRE(l.realize_section(brt::Caller{2}, s2.id, kTable, incarnation(l, s2.id, kTable), &why));
    check_sections(l, 0, 0, 0);
    const brt::Capacity both = reading(l, 21 * GiB, 16 * GiB, 9 * GiB);
    CHECK(l.plan(3, ram_only(3 * GiB), both).ok);
    CHECK_EQ(l.plan(3, ram_only(3 * GiB + 1), both).code, std::string("host-floor"));
}

TEST(section_pending_extra_view_keeps_its_transient_ram_against_unrelated_grants) {
    brt::Ledger l;
    for (brt::SessionId id : {1, 2, 3, 4}) l.open(id);
    std::string why;
    const brt::Admission s1 = l.reserve(1, section_only(kTable, 8 * GiB), reading(l, 21 * GiB, 0, 100 * GiB), 0);
    REQUIRE(s1.ok);
    REQUIRE(l.realize_section(brt::Caller{1}, s1.id, kTable, incarnation(l, s1.id, kTable), &why));
    /* A view asked after the mapping (mapped == 1): Available itself must cover 8 + 1 GiB. */
    CHECK(l.plan(2, section_only(kTable, 8 * GiB), reading(l, 21 * GiB, 8 * GiB, 9 * GiB)).ok);
    CHECK_EQ(l.plan(2, section_only(kTable, 8 * GiB), reading(l, 21 * GiB, 8 * GiB, 9 * GiB - 1)).code,
             std::string("physical-now"));
    const brt::Capacity c20 = reading(l, 21 * GiB, 8 * GiB, 20 * GiB);
    const brt::Admission s2 = l.reserve(2, section_only(kTable, 8 * GiB), c20, 0);
    REQUIRE(s2.ok);
    check_sections(l, 0, 0, 8 * GiB);
    /* Unrelated grants: 14 GiB are above the floor, 11 GiB above what the pending view needs. */
    CHECK(l.plan(3, ram_only(11 * GiB), c20).ok);
    CHECK_EQ(l.plan(3, ram_only(11 * GiB + 1), c20).code, std::string("physical-now"));
    CHECK_EQ(l.plan(3, ram_only(14 * GiB + 1), c20).code, std::string("host-floor"));
    const brt::Admission s3 = l.reserve(3, ram_only(6 * GiB), c20, 0);
    REQUIRE(s3.ok);
    /* A later grant sees the earlier one held: 5 GiB are left, not 11. */
    CHECK(l.plan(4, ram_only(5 * GiB), c20).ok);
    const std::string before = fingerprint(l);
    const brt::Admission s4 = l.reserve(4, ram_only(5 * GiB + 1), c20, 0);
    CHECK_EQ(s4.code, std::string("physical-now"));
    CHECK(s4.budget.host_room == hb::Bytes::known(3 * GiB - 1));   /* 20 - 6 - 6 - the ask: the floor alone admits it */
    CHECK_EQ(fingerprint(l), before);
    /* Session 3's RAM becomes real: it leaves the ledger for the reading, and the room is the same. */
    REQUIRE(l.realize(rz(3, s3.id, 0, brt::Kind::Pageable, 6 * GiB, "ram-store-fill-0"), &why));
    const brt::Capacity c14 = reading(l, 21 * GiB, 8 * GiB, 14 * GiB);
    CHECK(l.plan(4, ram_only(5 * GiB), c14).ok);
    CHECK_EQ(l.plan(4, ram_only(5 * GiB + 1), c14).code, std::string("physical-now"));
    /* The mapper retires first (the binding's order: release, then unmap). Session 2's view is then
     * the section's first: its pages are charged again and no transient room is asked. */
    {
        brt::Ledger m = l;
        REQUIRE(m.retire(brt::Caller{1}, s1.id, &why));
        check_sections(m, 8 * GiB, 0, 0);
        const brt::Capacity unmapped = reading(m, 21 * GiB, 0, 22 * GiB);   /* after the unmap */
        CHECK(m.plan(4, ram_only(8 * GiB), unmapped).ok);                    /* 22 - 6 - 8 */
        CHECK_EQ(m.plan(4, ram_only(8 * GiB + 1), unmapped).code, std::string("host-floor"));
    }
    /* The pending view retires unmapped: nothing is pending, and the floor alone decides. */
    REQUIRE(l.retire(brt::Caller{2}, s2.id, &why));
    check_sections(l, 0, 0, 0);
    CHECK(l.plan(4, ram_only(8 * GiB), c14).ok);
    CHECK_EQ(l.plan(4, ram_only(8 * GiB + 1), c14).code, std::string("host-floor"));
}

TEST(section_extra_view_check_is_hb_admit_pin_with_its_policy_and_readings) {
    std::string why;
    brt::Ledger l;
    for (brt::SessionId id : {1, 2, 3}) l.open(id);
    const brt::Admission s1 = l.reserve(1, section_only(kTable, 8 * GiB), reading(l, 21 * GiB, 0, 100 * GiB), 0);
    REQUIRE(s1.ok);
    REQUIRE(l.realize_section(brt::Caller{1}, s1.id, kTable, incarnation(l, s1.id, kTable), &why));
    const brt::Request view = section_only(kTable, 8 * GiB);
    const brt::Capacity c9 = reading(l, 21 * GiB, 8 * GiB, 9 * GiB);
    const brt::Capacity c9_short = reading(l, 21 * GiB, 8 * GiB, 9 * GiB - 1);
    const std::string before = fingerprint(l);
    /* The physical reserve is the live path's default; a policy may raise it, never lower it. */
    hb::Policy raised, zero, negative, huge, floor0;
    raised.phys_reserve = hb::Policy{}.phys_reserve + 1;
    zero.phys_reserve = 0;
    negative.phys_reserve = -1;
    huge.phys_reserve = std::numeric_limits<std::int64_t>::max();
    floor0.floor = 0;   /* hb keeps its 6 GiB floor: a lower one is ignored */
    CHECK(l.plan(2, view, c9).ok);
    CHECK_EQ(l.plan(2, view, c9, raised).code, std::string("physical-now"));
    for (const hb::Policy& p : {zero, negative, floor0}) {
        CHECK(l.plan(2, view, c9, p).ok);
        CHECK_EQ(l.plan(2, view, c9_short, p).code, std::string("physical-now"));
    }
    CHECK_EQ(l.plan(2, view, c9, huge).code, std::string("physical-now"));   /* refused, never wrapped */
    brt::Capacity top = c9;
    top.machine.ram_avail = hb::Bytes::known(std::numeric_limits<std::int64_t>::max());
    CHECK_EQ(l.plan(2, view, top, huge).code, std::string("physical-now"));
    CHECK(l.plan(2, view, top).ok);
    /* A real unknown fails closed; an explicitly Unbounded Available stays unlimited. */
    brt::Capacity unknown = c9;
    unknown.machine.ram_avail = hb::Bytes::unknown();
    CHECK_EQ(l.plan(2, view, unknown).code, std::string("unknown-ram"));
    brt::Capacity unbounded = c9;
    unbounded.machine.ram_avail = hb::Bytes::unbounded();
    CHECK(l.plan(2, view, unbounded).ok);
    CHECK_EQ(fingerprint(l), before);
    REQUIRE(l.reserve(2, view, unbounded, 0).ok);
    CHECK(l.plan(3, ram_only(std::int64_t{1} << 62), unbounded).ok);
    CHECK_EQ(l.plan(3, ram_only(1), c9).code, std::string("physical-now"));
    CHECK_EQ(l.plan(3, ram_only(1), unknown).code, std::string("unknown-ram"));
    /* Several views: the largest decides, never their sum (a mapped view takes no RAM). A 40 GiB
     * budget leaves 37 GiB of pins. */
    brt::Ledger m;
    m.open(1);
    m.open(2);
    brt::Request two = section_only(kTable, 8 * GiB);
    two.sections.push_back({kTok, 2 * GiB, true, brt::SectionOrigin::PipeSection});
    const brt::Admission t1 = m.reserve(1, two, reading(m, 40 * GiB, 0, 100 * GiB), 0);
    REQUIRE(t1.ok);
    REQUIRE(m.realize_section(brt::Caller{1}, t1.id, kTable, incarnation(m, t1.id, kTable), &why));
    REQUIRE(m.realize_section(brt::Caller{1}, t1.id, kTok, incarnation(m, t1.id, kTok), &why));
    const brt::Capacity m8 = reading(m, 40 * GiB, 10 * GiB, 8 * GiB);
    /* Use the same pipe origin for both mappings. Omitting it fails before the RAM check. */
    CHECK_EQ(m.plan(2, section_only(kTok, 2 * GiB), m8).code, std::string("invalid"));
    const brt::Admission tok = m.plan(2, pipe_only(kTok, 2 * GiB), m8);
    CHECK(tok.ok);
    const brt::Admission both = m.plan(2, two, m8);
    CHECK_EQ(both.code, std::string("physical-now"));
    CHECK(has(both.text, "(8.00 GiB)"));
    CHECK(m.plan(2, two, reading(m, 40 * GiB, 10 * GiB, 9 * GiB)).ok);
    /* A pageable view pins nothing, so it asks nothing of the live pin path. */
    brt::Ledger q;
    q.open(1);
    q.open(2);
    const brt::Admission u1 = q.reserve(1, section_only(kTable, 8 * GiB, false), reading(q, 21 * GiB, 0, 100 * GiB), 0);
    REQUIRE(u1.ok);
    REQUIRE(q.realize_section(brt::Caller{1}, u1.id, kTable, incarnation(q, u1.id, kTable), &why));
    CHECK(q.plan(2, section_only(kTable, 8 * GiB, false), reading(q, 21 * GiB, 0, 6 * GiB)).ok);
}

TEST(section_view_pass_refusal_reports_the_real_host_rooms) {
    /* The W2 review's F4: the pin cap of section views is decided on a copy of the reading whose
     * RAM, commit and job-object rooms are Unbounded. A refusal there reports the physical pass's
     * real rooms, with the views' room for pins laid over them. A 15 GiB budget is 12 GiB of pins. */
    brt::Ledger l;
    for (brt::SessionId id : {1, 2, 3}) l.open(id);
    std::string why;
    const brt::Admission s1 = l.reserve(1, section_only(kTable, 8 * GiB), reading(l, 15 * GiB, 0, 100 * GiB), 0);
    REQUIRE(s1.ok);
    REQUIRE(l.realize_section(brt::Caller{1}, s1.id, kTable, incarnation(l, s1.id, kTable), &why));
    brt::Capacity live = reading(l, 15 * GiB, 8 * GiB, 92 * GiB);
    live.machine.commit_avail = hb::Bytes::known(50 * GiB);
    live.machine.job_object = hb::Bytes::known(40 * GiB);
    live.machine.process_commit = 4 * GiB;
    const std::string before = fingerprint(l);
    const brt::Admission r = l.reserve(2, section_only(kTable, 8 * GiB), live, 0);
    CHECK_EQ(r.code, std::string("proc-cap"));
    CHECK(r.budget.proc_pin_cap == hb::Bytes::known(13 * GiB));
    CHECK(r.budget.pin_room == hb::Bytes::known(4 * GiB));           /* 12 - 8 live */
    CHECK(r.budget.host_room == hb::Bytes::known(86 * GiB));         /* 92 - 6 */
    CHECK(r.budget.commit_room == hb::Bytes::known(50 * GiB));
    CHECK(r.budget.job_object_room == hb::Bytes::known(36 * GiB));   /* 40 - 4 */
    CHECK(r.budget.admissible_pins == hb::Bytes::known(4 * GiB));
    CHECK(r.budget.limiting == hb::Reason::ProcPinCap);
    CHECK_EQ(fingerprint(l), before);
    /* With a view pending, an unrelated pin request refused by the views' pin cap reports the same. */
    brt::Ledger m;
    for (brt::SessionId id : {1, 2, 3}) m.open(id);
    const brt::Admission t1 = m.reserve(1, section_only(kTable, 4 * GiB), reading(m, 15 * GiB, 0, 100 * GiB), 0);
    REQUIRE(t1.ok);
    REQUIRE(m.realize_section(brt::Caller{1}, t1.id, kTable, incarnation(m, t1.id, kTable), &why));
    brt::Capacity live4 = reading(m, 15 * GiB, 4 * GiB, 96 * GiB);
    live4.machine.commit_avail = hb::Bytes::known(50 * GiB);
    REQUIRE(m.reserve(2, section_only(kTable, 4 * GiB), live4, 0).ok);
    const std::string pending = fingerprint(m);
    const brt::Admission p = m.reserve(3, pins(4 * GiB + 1), live4, 0);
    CHECK_EQ(p.code, std::string("proc-cap"));
    CHECK(p.budget.pin_room == hb::Bytes::known(4 * GiB));      /* 12 - 4 live - 4 pending view */
    CHECK(p.budget.host_room == hb::Bytes::known(90 * GiB));    /* 96 - 6 */
    CHECK(p.budget.commit_room == hb::Bytes::known(50 * GiB));
    CHECK(p.budget.job_object_room == hb::Bytes::unbounded());  /* no job object in this reading */
    CHECK_EQ(fingerprint(m), pending);
}

TEST(section_unmap_before_release_is_the_window_the_binding_must_close) {
    /* The W2 review's F2. Session 1 holds the table's only reference, mapped: a sampled View shows no
     * pending sharer. Session 2 then reserves the key while the view is live, charged its pin only. */
    brt::Ledger l;
    for (brt::SessionId id : {1, 2, 3}) l.open(id);
    std::string why;
    const brt::Admission s1 = l.reserve(1, section_only(kTable, 8 * GiB), reading(l, 21 * GiB, 0, 100 * GiB), 0);
    REQUIRE(s1.ok);
    REQUIRE(l.realize_section(brt::Caller{1}, s1.id, kTable, incarnation(l, s1.id, kTable), &why));
    const brt::View sampled = l.view();
    REQUIRE_EQ(sampled.sections.size(), std::size_t{1});
    CHECK_EQ(sampled.sections[0].refs, sampled.sections[0].mapped);   /* "no pending sharer" */
    const brt::Capacity live = reading(l, 21 * GiB, 8 * GiB, 92 * GiB);
    const brt::Admission s2 = l.reserve(2, section_only(kTable, 8 * GiB), live, 0);
    REQUIRE(s2.ok);
    /* The hazardous order: session 1 unmaps before it releases. The reading no longer shows the view
     * (nothing pinned, 100 GiB Available) while the ledger still counts it live, so session 2's 8 GiB
     * are charged nowhere: 91 GiB of RAM pass, 5 more than the 86 the table leaves. The ledger cannot
     * see this; the binding's order excludes it (ledger.h, the binding obligation). */
    const brt::Capacity window = reading(l, 21 * GiB, 0, 100 * GiB);
    CHECK(l.plan(3, ram_only(91 * GiB), window).ok);
    /* The binding's order: release under the host's lock, then unmap. While the view is still
     * mapped the reading shows it and the ledger charges the table again (conservative); after the
     * unmap the charge is exact. No reading in between admits past 86 GiB. */
    REQUIRE(l.retire(brt::Caller{1}, s1.id, &why));
    check_sections(l, 8 * GiB, 0, 0);
    CHECK(l.plan(3, ram_only(78 * GiB), live).ok);   /* 92 - 6 - 8, the view's pages counted twice */
    CHECK_EQ(l.plan(3, ram_only(78 * GiB + 1), live).code, std::string("host-floor"));
    const brt::Capacity unmapped = reading(l, 21 * GiB, 0, 100 * GiB);
    CHECK(l.plan(3, ram_only(86 * GiB), unmapped).ok);
    CHECK_EQ(l.plan(3, ram_only(86 * GiB + 1), unmapped).code, std::string("host-floor"));
}

TEST(section_second_sharer_view_is_charged_its_pin_not_its_ram) {
    /* The W2 re-review's B1, steps 1-4, with room for the second view: a 21 GiB budget on one card
     * is a 19 GiB cap, 18 GiB of pins after staging; the n-gram table is 8 GiB pinned. */
    brt::Ledger l;
    for (brt::SessionId id : {1, 2, 3}) l.open(id);
    std::string why;
    /* 1. Session 1 reserves the table: its pin and its RAM, once. */
    const brt::Admission s1 = l.reserve(1, section_only(kTable, 8 * GiB), reading(l, 21 * GiB, 0, 100 * GiB), 0);
    REQUIRE(s1.ok);
    check_sections(l, 8 * GiB, 0, 0);
    /* 2. Session 1 maps it: the view's pin and the table's RAM are in the live reading now. */
    REQUIRE(l.realize_section(brt::Caller{1}, s1.id, kTable, incarnation(l, s1.id, kTable), &why));
    check_sections(l, 0, 0, 0);
    /* 3. Session 2 reserves the same table on a fresh reading (8 GiB pinned, Available 8 GiB lower).
     * Its view needs 8 GiB of the job's pin room: one byte short is refused. */
    const brt::Capacity live = reading(l, 21 * GiB, 8 * GiB, 92 * GiB);
    brt::Capacity job = live;
    job.job_pin_room = hb::Bytes::known(8 * GiB - 1);
    const brt::Admission short_job = l.plan(2, section_only(kTable, 8 * GiB), job);
    CHECK(!short_job.ok && short_job.code == "job-limit");
    job.job_pin_room = hb::Bytes::known(8 * GiB);
    const brt::Admission s2 = l.reserve(2, section_only(kTable, 8 * GiB), job, 0);
    REQUIRE(s2.ok);
    CHECK_EQ(incarnation(l, s2.id, kTable), incarnation(l, s1.id, kTable));   /* the same section */
    /* 8 GiB more on the pin charge -- the pin cap and the job's room -- and nothing on RAM or commit. */
    check_sections(l, 0, 0, 8 * GiB);
    CHECK_EQ(l.totals().pins(), 8 * GiB);
    CHECK_EQ(l.totals().resident_pins(), std::int64_t{0});
    CHECK_EQ(l.plan(3, pins(1), job).code, std::string("job-limit"));   /* the job's room is spent */
    /* Available less the floor is 86 GiB, and the view is charged none of it. Until it is mapped,
     * though, the live pin path needs its 8 GiB plus the 1 GiB physical reserve in Available (the
     * W2 review's F1), so 83 GiB are left for other RAM; the floor is decided first. This test once
     * admitted all 86 GiB here, after which session 2's mapping would have been refused
     * physical-now during setup. */
    CHECK(l.plan(3, ram_only(83 * GiB), live).ok);
    CHECK_EQ(l.plan(3, ram_only(83 * GiB + 1), live).code, std::string("physical-now"));
    CHECK_EQ(l.plan(3, ram_only(86 * GiB), live).code, std::string("physical-now"));
    CHECK_EQ(l.plan(3, ram_only(86 * GiB + 1), live).code, std::string("host-floor"));
    brt::Capacity commit = live;
    commit.machine.commit_avail = hb::Bytes::known(10 * GiB);
    CHECK(l.plan(3, ram_only(10 * GiB), commit).ok);
    CHECK_EQ(l.plan(3, ram_only(10 * GiB + 1), commit).code, std::string("commit"));
    /* 4. Session 3 asks 4 GiB of pins: 8 live + 8 for session 2's view + 4 > 18. Refused. */
    const brt::Admission s3 = l.reserve(3, pins(4 * GiB), live, 0);
    CHECK(!s3.ok);
    CHECK_EQ(s3.code, std::string("proc-cap"));
    CHECK(has(s3.text, "host memory check [proc-cap]"));
    /* Exactly at the cap is admitted, a byte past it is not; the reported room counts the view. */
    const brt::Admission edge = l.plan(3, pins(2 * GiB), live);
    CHECK(edge.ok);
    CHECK(edge.budget.pin_room == hb::Bytes::known(2 * GiB));
    CHECK_EQ(l.plan(3, pins(2 * GiB + 1), live).code, std::string("proc-cap"));
    /* Session 2 maps its view: the live reading holds both views, and the decision is the same. */
    REQUIRE(l.realize_section(brt::Caller{2}, s2.id, kTable, incarnation(l, s2.id, kTable), &why));
    check_sections(l, 0, 0, 0);
    const brt::Capacity both = reading(l, 21 * GiB, 16 * GiB, 92 * GiB);
    CHECK(l.plan(3, pins(2 * GiB), both).ok);
    CHECK_EQ(l.plan(3, pins(2 * GiB + 1), both).code, std::string("proc-cap"));
    /* No view is pending: all 86 GiB above the floor are free, the table's RAM counted once. */
    CHECK(l.plan(3, ram_only(86 * GiB), both).ok);
    CHECK_EQ(l.plan(3, ram_only(86 * GiB + 1), both).code, std::string("host-floor"));
}

TEST(section_second_view_past_the_pin_room_is_refused_before_it_is_mapped) {
    /* The review's own numbers: 12 GiB of pins (a 15 GiB budget). The old ledger admitted session 2's
     * 8 GiB view at no cost, then session 3's 4 GiB, and left the live pin path to refuse one of the
     * mappings during setup. Now the view is refused at admission, changing nothing, and session 3's
     * pins are granted. */
    brt::Ledger l;
    for (brt::SessionId id : {1, 2, 3}) l.open(id);
    std::string why;
    const brt::Admission s1 = l.reserve(1, section_only(kTable, 8 * GiB), reading(l, 15 * GiB, 0, 100 * GiB), 0);
    REQUIRE(s1.ok);
    REQUIRE(l.realize_section(brt::Caller{1}, s1.id, kTable, incarnation(l, s1.id, kTable), &why));
    const brt::Capacity live = reading(l, 15 * GiB, 8 * GiB, 92 * GiB);
    const std::string before = fingerprint(l);
    const brt::Admission s2 = l.reserve(2, section_only(kTable, 8 * GiB), live, 0);
    CHECK(!s2.ok);
    CHECK_EQ(s2.code, std::string("proc-cap"));
    CHECK_EQ(fingerprint(l), before);   /* no reference, no charge, no generation */
    CHECK(l.reserve(3, pins(4 * GiB), live, 0).ok);   /* 8 live + 4 = 12 */
    CHECK_EQ(l.reserve(2, section_only(kTable, 8 * GiB), live, 0).code, std::string("proc-cap"));
    /* The other order: the view first, then the pins it leaves no room for. */
    brt::Ledger m;
    for (brt::SessionId id : {1, 2, 3}) m.open(id);
    const brt::Admission t1 = m.reserve(1, section_only(kTable, 4 * GiB), reading(m, 15 * GiB, 0, 100 * GiB), 0);
    REQUIRE(t1.ok);
    REQUIRE(m.realize_section(brt::Caller{1}, t1.id, kTable, incarnation(m, t1.id, kTable), &why));
    const brt::Capacity live4 = reading(m, 15 * GiB, 4 * GiB, 96 * GiB);
    REQUIRE(m.reserve(2, section_only(kTable, 4 * GiB), live4, 0).ok);   /* 4 live + 4 view = 8 */
    CHECK_EQ(m.reserve(3, pins(4 * GiB + 1), live4, 0).code, std::string("proc-cap"));
    CHECK(m.reserve(3, pins(4 * GiB), live4, 0).ok);
}

TEST(section_last_mapper_retiring_recharges_for_unmapped_sharers) {
    /* The W2 re-review's B2, on 18 GiB of pins and 100 GiB Available: sessions 1 and 2 share an 8 GiB
     * table, session 1 maps and then unmaps it before session 2 has mapped. */
    brt::Ledger l;
    for (brt::SessionId id : {1, 2, 3}) l.open(id);
    std::string why;
    const brt::Capacity c = reading(l, 21 * GiB, 0, 100 * GiB);
    const brt::Admission s1 = l.reserve(1, section_only(kTable, 8 * GiB), c, 0);
    const brt::Admission s2 = l.reserve(2, section_only(kTable, 8 * GiB), c, 0);
    REQUIRE(s1.ok && s2.ok);
    const std::uint64_t inc = incarnation(l, s1.id, kTable);
    check_sections(l, 8 * GiB, 0, 8 * GiB);
    REQUIRE(l.realize_section(brt::Caller{1}, s1.id, kTable, inc, &why));
    check_sections(l, 0, 0, 8 * GiB);
    const auto mapped_epoch = l.epoch();
    const brt::Capacity while_live = reading(l, 21 * GiB, 8 * GiB, 92 * GiB);   /* session 1's view live */
    /* 3. Session 1 retires, then unmaps (the binding's order: release before the unmap, ledger.h).
     * Session 2 has not mapped: its mapping will need the RAM and its pin again, so the section's
     * physical charge comes back at once. */
    const auto gen = l.generation();
    REQUIRE(l.retire(brt::Caller{1}, s1.id, &why));
    check_sections(l, 8 * GiB, 0, 0);
    CHECK_EQ(l.totals().pins(), 8 * GiB);
    CHECK_EQ(l.totals().resident_pins(), 8 * GiB);
    REQUIRE_EQ(l.view().sections.size(), std::size_t{1});
    CHECK_EQ(l.view().sections[0].refs, 1);
    CHECK_EQ(l.view().sections[0].mapped, 0);
    CHECK(l.generation() > gen);
    CHECK_EQ(l.epoch(), mapped_epoch);   /* the charge only rose: no reading becomes stale */
    /* 4. A third admission on a fresh reading (the view gone: nothing pinned, 100 GiB Available) is
     * decided with session 2's 8 GiB charged: 10 GiB of pins and 86 GiB of RAM are left. */
    const brt::Capacity fresh = reading(l, 21 * GiB, 0, 100 * GiB);
    CHECK(l.plan(3, pins(10 * GiB), fresh).ok);
    CHECK_EQ(l.plan(3, pins(10 * GiB + 1), fresh).code, std::string("proc-cap"));
    CHECK(l.plan(3, ram_only(86 * GiB), fresh).ok);
    CHECK_EQ(l.plan(3, ram_only(86 * GiB + 1), fresh).code, std::string("host-floor"));
    /* A reading taken while session 1's view was live is still current, and counts those bytes twice
     * (the reading's and the ledger's): conservative, never short. */
    CHECK_EQ(l.plan(3, pins(2 * GiB + 1), while_live).code, std::string("proc-cap"));
    CHECK(l.plan(3, pins(2 * GiB), while_live).ok);
    /* 5. Session 2 maps: its own view completes (not "already realized"), and the epoch moves. */
    REQUIRE(l.realize_section(brt::Caller{2}, s2.id, kTable, inc, &why));
    CHECK(l.epoch() > mapped_epoch);
    check_sections(l, 0, 0, 0);
    CHECK_EQ(l.plan(3, pins(1), fresh).code, std::string("stale-capacity"));   /* read before the mapping */
    const brt::Capacity after = reading(l, 21 * GiB, 8 * GiB, 92 * GiB);
    CHECK(l.plan(3, pins(10 * GiB), after).ok);
    CHECK_EQ(l.plan(3, pins(10 * GiB + 1), after).code, std::string("proc-cap"));
    REQUIRE(l.retire(brt::Caller{2}, s2.id, &why));
    CHECK(l.view().sections.empty());
    CHECK_EQ(l.totals().pins(), std::int64_t{0});
}

TEST(section_retirement_orders_keep_every_pending_view_charged) {
    /* A 4 GiB table among sharers, in each order of mapping, rollback and retirement: the physical
     * bytes are charged exactly while no view is live and a reference is pending, and one pin per
     * further pending view. */
    std::string why;
    const auto share = [](brt::Ledger& l, brt::SessionId id, bool pinned = true) {
        const brt::Admission a = l.reserve(id, section_only(kTable, 4 * GiB, pinned), one_card(l.epoch()), 0);
        CHECK(a.ok);
        return a.id;
    };
    const auto map = [&](brt::Ledger& l, brt::SessionId id, brt::ReservationId r) {
        CHECK(l.realize_section(brt::Caller{id}, r, kTable, incarnation(l, r, kTable), &why));
    };
    {   /* A pending sharer retires first, then the mapper: nothing comes back. */
        brt::Ledger l;
        l.open(1);
        l.open(2);
        const auto r1 = share(l, 1), r2 = share(l, 2);
        map(l, 1, r1);
        check_sections(l, 0, 0, 4 * GiB);
        REQUIRE(l.retire(brt::Caller{2}, r2, &why));
        check_sections(l, 0, 0, 0);
        REQUIRE(l.retire(brt::Caller{1}, r1, &why));
        CHECK(l.view().sections.empty());
    }
    {   /* Two mappers and a pending sharer: the physical charge comes back only with the last view. */
        brt::Ledger l;
        for (brt::SessionId id : {1, 2, 3}) l.open(id);
        const auto r1 = share(l, 1), r2 = share(l, 2), r3 = share(l, 3);
        check_sections(l, 4 * GiB, 0, 8 * GiB);
        map(l, 1, r1);
        map(l, 2, r2);
        check_sections(l, 0, 0, 4 * GiB);
        REQUIRE(l.retire(brt::Caller{1}, r1, &why));
        check_sections(l, 0, 0, 4 * GiB);   /* session 2's view keeps the table resident */
        REQUIRE(l.retire(brt::Caller{2}, r2, &why));
        check_sections(l, 4 * GiB, 0, 0);   /* the last view went: session 3's pin is the physical one */
        map(l, 3, r3);
        check_sections(l, 0, 0, 0);
        REQUIRE(l.retire(brt::Caller{3}, r3, &why));
        CHECK(l.view().sections.empty());
    }
    {   /* The mapper leaves two pending sharers; one rolls back, the other maps. */
        brt::Ledger l;
        for (brt::SessionId id : {1, 2, 3}) l.open(id);
        const auto r1 = share(l, 1), r2 = share(l, 2), r3 = share(l, 3);
        map(l, 1, r1);
        check_sections(l, 0, 0, 8 * GiB);
        REQUIRE(l.retire(brt::Caller{1}, r1, &why));
        check_sections(l, 4 * GiB, 0, 4 * GiB);
        CHECK_EQ(l.totals().pins(), 8 * GiB);
        REQUIRE(l.rollback(brt::Caller{2}, r2, &why));   /* never mapped: released at once */
        CHECK(l.find(r2) == nullptr);
        check_sections(l, 4 * GiB, 0, 0);
        map(l, 3, r3);
        check_sections(l, 0, 0, 0);
        REQUIRE(l.retire(brt::Caller{3}, r3, &why));
        CHECK(l.view().sections.empty());
    }
    {   /* A mapper rolled back keeps its view until it retires; then the pending sharer is charged. */
        brt::Ledger l;
        l.open(1);
        l.open(2);
        const auto r1 = share(l, 1), r2 = share(l, 2);
        map(l, 1, r1);
        REQUIRE(l.rollback(brt::Caller{1}, r1, &why));
        REQUIRE(l.find(r1));
        CHECK(l.find(r1)->state == brt::ResState::Retiring);
        REQUIRE_EQ(l.find(r1)->sections.size(), std::size_t{1});
        CHECK(l.find(r1)->sections[0].mapped);
        check_sections(l, 0, 0, 4 * GiB);
        REQUIRE(l.retire(brt::Caller{1}, r1, &why));
        check_sections(l, 4 * GiB, 0, 0);
        map(l, 2, r2);
        REQUIRE(l.retire(brt::Caller{2}, r2, &why));
        CHECK(l.view().sections.empty());
    }
    {   /* retire_session takes the same path. */
        brt::Ledger l;
        l.open(1);
        l.open(2);
        const auto r1 = share(l, 1);
        share(l, 2);
        map(l, 1, r1);
        CHECK_EQ(l.retire_session(1), std::size_t{1});
        check_sections(l, 4 * GiB, 0, 0);
        CHECK_EQ(l.retire_session(2), std::size_t{1});
        CHECK(l.view().sections.empty());
    }
    {   /* A pageable table: no view pins; the RAM is charged once, and comes back the same way. */
        brt::Ledger l;
        l.open(1);
        l.open(2);
        const auto r1 = share(l, 1, false), r2 = share(l, 2, false);
        check_sections(l, 0, 4 * GiB, 0);
        CHECK_EQ(l.totals().pins(), std::int64_t{0});
        map(l, 1, r1);
        check_sections(l, 0, 0, 0);
        REQUIRE(l.retire(brt::Caller{1}, r1, &why));
        check_sections(l, 0, 4 * GiB, 0);
        map(l, 2, r2);
        check_sections(l, 0, 0, 0);
        REQUIRE(l.retire(brt::Caller{2}, r2, &why));
        CHECK(l.view().sections.empty());
    }
}

TEST(section_view_limits_are_decided_at_the_boundary_and_never_wrap) {
    std::string why;
    {   /* Pending views, none mapped, on 18 GiB of pins and a job room of 16 GiB. */
        brt::Ledger l;
        for (brt::SessionId id : {1, 2, 3}) l.open(id);
        brt::Capacity c = reading(l, 21 * GiB, 0, 100 * GiB);
        c.job_pin_room = hb::Bytes::known(16 * GiB);
        REQUIRE(l.reserve(1, section_only(kTable, 8 * GiB), c, 0).ok);
        REQUIRE(l.reserve(2, section_only(kTable, 8 * GiB), c, 0).ok);   /* 8 physical + 8 view = 16 */
        check_sections(l, 8 * GiB, 0, 8 * GiB);
        CHECK_EQ(l.plan(3, pins(1), c).code, std::string("job-limit"));
        CHECK(l.plan(3, pins(0), c).ok);
        c.job_pin_room = hb::Bytes::unbounded();
        CHECK(l.plan(3, pins(2 * GiB), c).ok);
        CHECK_EQ(l.plan(3, pins(2 * GiB + 1), c).code, std::string("proc-cap"));
        /* RAM counts the table once: 100 - 6 - 8 = 86 GiB above the floor. The second view is still
         * pending, and its mapping needs 8 + 1 GiB of Available (F1): 83 GiB are free for RAM. This
         * test once admitted all 86 GiB. */
        CHECK(l.plan(3, ram_only(83 * GiB), c).ok);
        CHECK_EQ(l.plan(3, ram_only(83 * GiB + 1), c).code, std::string("physical-now"));
        CHECK_EQ(l.plan(3, ram_only(86 * GiB + 1), c).code, std::string("host-floor"));
        /* A third view would pin 24 GiB. */
        const std::string before = fingerprint(l);
        CHECK_EQ(l.reserve(3, section_only(kTable, 8 * GiB), c, 0).code, std::string("proc-cap"));
        CHECK_EQ(l.preflight(section_only(kTable, 8 * GiB), c).code, std::string("proc-cap"));
        CHECK_EQ(fingerprint(l), before);
    }
    {   /* With no finite room anywhere, the views' sum is still checked: refused, never wrapped. */
        brt::Ledger l;
        for (brt::SessionId id : {1, 2, 3}) l.open(id);
        brt::Capacity c = one_card(l.epoch());
        c.machine.shared_budget = hb::Bytes::unbounded();
        c.machine.ram_avail = hb::Bytes::unbounded();
        constexpr std::int64_t kHuge = std::int64_t{1} << 62;
        REQUIRE(l.reserve(1, section_only(kTable, kHuge), c, 0).ok);
        /* A second view has a pin of its own. Reject at the first unrepresentable
         * total, even when all machine readings are unlimited. */
        const std::string before = fingerprint(l);
        CHECK_EQ(l.plan(2, section_only(kTable, kHuge), c).code, std::string("overflow"));
        CHECK_EQ(l.reserve(2, section_only(kTable, kHuge), c, 0).code, std::string("overflow"));
        CHECK_EQ(fingerprint(l), before);
        check_sections(l, kHuge, 0, 0);
        REQUIRE(l.reserve(2, pins(kHuge - 1), c, 0).ok);
        CHECK_EQ(l.totals().pins(), std::numeric_limits<std::int64_t>::max());
        const std::string exact = fingerprint(l);
        CHECK_EQ(l.reserve(3, section_only(kTable, kHuge), c, 0).code, std::string("overflow"));
        CHECK_EQ(l.reserve(3, pins(1), c, 0).code, std::string("overflow"));
        CHECK_EQ(fingerprint(l), exact);
    }
}

TEST(section_view_callbacks_are_per_reference_owner_and_incarnation_checked) {
    brt::Ledger l;
    for (brt::SessionId id : {1, 2, 3}) l.open(id);
    const brt::Admission a = l.reserve(1, pipe_only(kMb, 1 * GiB), one_card(l.epoch()), 0);
    const brt::Admission b = l.reserve(2, pipe_only(kMb, 1 * GiB), one_card(l.epoch()), 0);
    const brt::Admission o = l.reserve(3, pipe_only(kTok, 1 * GiB), one_card(l.epoch()), 0);
    REQUIRE(a.ok && b.ok && o.ok);
    const std::uint64_t inc = incarnation(l, a.id, kMb);
    std::string why;
    const std::string idle = fingerprint(l);
    /* Session 2 cannot complete session 1's view, nor session 1 session 2's: each owns its reference. */
    CHECK(!l.realize_section(brt::Caller{2}, a.id, kMb, inc, &why));
    CHECK(has(why, "only through its own grant"));
    CHECK(!l.realize_section(brt::Caller{1}, b.id, kMb, inc, &why));
    CHECK(!l.realize_section(brt::Caller{1}, a.id, kMb, 0, &why));
    CHECK(!l.realize_section(brt::Caller{1}, a.id, kMb, inc + 1, &why));
    CHECK(has(why, "incarnation"));
    CHECK(!l.realize_section(brt::Caller{3}, o.id, kMb, inc, &why));
    CHECK(has(why, "holds no reference"));
    CHECK_EQ(fingerprint(l), idle);
    /* Each reference completes once; the other's completion neither completes it nor blocks it. */
    CHECK(l.realize_section(brt::Caller{1}, a.id, kMb, inc, &why));
    const std::string one = fingerprint(l);
    CHECK(!l.realize_section(brt::Caller{1}, a.id, kMb, inc, &why));
    CHECK(has(why, "already realized"));
    CHECK_EQ(fingerprint(l), one);
    CHECK(!l.find(b.id)->sections[0].mapped);
    CHECK(l.realize_section(brt::Caller{2}, b.id, kMb, inc, &why));
    CHECK(!l.realize_section(brt::Caller{2}, b.id, kMb, inc, &why));
    REQUIRE_EQ(l.view().sections.size(), std::size_t{2});
    for (const auto& x : l.view().sections)
        if (x.key == kMb) CHECK(x.refs == 2 && x.mapped == 2);

    /* Through the host, eight threads complete each of two sharers' views: one each wins. */
    Started s;
    const brt::SessionId sa = s.h.open_session(&why), sb = s.h.open_session(&why);
    const brt::Admission ra = brt::HostTestAccess::reserve(s.h, sa, pipe_only(kMb, GiB / 2), s.cap());
    const brt::Admission rb = brt::HostTestAccess::reserve(s.h, sb, pipe_only(kMb, GiB / 2), s.cap());
    REQUIRE(ra.ok && rb.ok);
    const std::uint64_t hinc = incarnation(*s.h.view(), ra.id, kMb);
    CHECK_EQ(s.h.view()->totals.pins(), 1 * GiB);
    std::atomic<int> won_a{0}, won_b{0};
    std::vector<std::thread> threads;
    for (int i = 0; i < 8; ++i)
        threads.emplace_back([&] {
            if (s.h.realize_section(brt::Caller{sa}, ra.id, kMb, hinc)) ++won_a;
            if (s.h.realize_section(brt::Caller{sb}, rb.id, kMb, hinc)) ++won_b;
            (void)s.h.realize_section(brt::Caller{sa}, rb.id, kMb, hinc);   /* never another's */
        });
    for (auto& t : threads) t.join();
    CHECK_EQ(won_a.load(), 1);
    CHECK_EQ(won_b.load(), 1);
    CHECK_EQ(s.h.view()->totals.pins(), std::int64_t{0});
    CHECK_EQ(s.h.view()->epoch, s.h.live_epoch());
}

TEST(section_libr4d_mailbox_keys_are_refused_and_pipe_and_table_keys_admitted) {
    /* The names libr4d gives its mailbox sections (r4d_mbsec.h, r4d_ar_entry.hip), in every form. */
    const char* const mailboxes[] = {
        "Local\\Brilliance-j1234-56789-g0-w2-ar-0",       /* a PPC job's host mailbox instance */
        "Local\\Brilliance-p4242-g-1-w4-ar-17",           /* one process (p<pid>), a negative group */
        "Local\\Brilliance-j1234-56789-g3-w2-settle-5",   /* a settle meeting */
        "Local\\Brilliance-p4242-check-0",                /* the coherence check */
        "Local\\Brilliance-pipe-x-g0-w2-ar-0",            /* a PPC job named pipe-x: still a mailbox */
        "local\\brilliance-J.1_a-CHECK-3",                /* another ASCII case: the same object */
        "Brilliance-j1-g0-w2-ar-1",                       /* no namespace prefix: the session's own */
        "Global\\Brilliance-j1-g0-w2-ar-1",
    };
    /* Real shared sections, and names close to a mailbox's that libr4d never writes. */
    const char* const others[] = {
        "Local\\Brilliance-pipe-default-rows",   /* PP2XTP2 (rad_pipe_link.h) */
        "Local\\Brilliance-pipe-default-tok",
        "Local\\Brilliance-pipe-j1-ctl",
        "Local\\Brilliance-j1234-56789-ctl",     /* the PPC control section: not a libr4d mailbox */
        kTable,                                  /* a shared n-gram table */
        "Local\\Brilliance-j-mb0",               /* the old tests' key: no mailbox form */
        "Local\\Brilliance-j1-g0-w2-ar-",        /* no number */
        "Local\\Brilliance-j1-g0-w2-ar-x1",
        "Local\\Brilliance-j1-gx-w2-ar-1",
        "Local\\Other-j1-g0-w2-ar-0",
        "Local\\Brilliance-j1\\x-check-0",       /* a backslash in the job: no kernel name has one */
    };
    for (const char* k : mailboxes) CHECK(brt::library_mailbox_key(k));
    for (const char* k : others) CHECK(!brt::library_mailbox_key(k));

    brt::Ledger l;
    l.open(1);
    l.open(2);
    REQUIRE(l.reserve(1, load_with_section(4 * GiB, 1 * GiB), one_card(l.epoch()), 0).ok);   /* populated */
    const brt::Capacity c = one_card(l.epoch());
    const std::string before = fingerprint(l);
    const auto refused = [&](const brt::Request& req, const char* part) {
        const brt::Admission p = l.plan(2, req, c);
        CHECK(!p.ok && p.code == "invalid");
        CHECK(has(p.text, part));
        CHECK_EQ(l.preflight(req, c).code, std::string("invalid"));
        const brt::Admission r = l.reserve(2, req, c, 0);
        CHECK(!r.ok && r.code == "invalid");
        CHECK_EQ(r.id, brt::ReservationId{0});
        CHECK_EQ(fingerprint(l), before);
    };
    for (const char* k : mailboxes) {
        refused(section_only(k, 64 << 20), "libr4d mailbox");
        brt::Request typed = section_only(k, 64 << 20);
        typed.sections[0].origin = brt::SectionOrigin::PipeSection;   /* a typed claim admits no real name */
        refused(typed, "mailbox name form");
    }
    /* A key the name cannot decide: its typed origin does. */
    brt::Request by_origin = section_only("Local\\Brilliance-j-mb0", 64 << 20);
    by_origin.sections[0].origin = brt::SectionOrigin::LibraryMailbox;
    refused(by_origin, "its origin says so");
    brt::Request beside = load(2 * GiB);   /* refused with every other need of the request */
    beside.sections.push_back({"Local\\Brilliance-p1-check-2", 4096, true});
    refused(beside, "libr4d mailbox");
    brt::Request bad = section_only(kTable, 64 << 20);
    bad.sections[0].origin = static_cast<brt::SectionOrigin>(9);
    refused(bad, "not a SectionOrigin");

    /* The PP2XTP2 sections, typed, and the n-gram table, typed or not, are granted. (An untyped
     * PP2XTP2 key was granted here before F3; it is refused now, in the test below.) */
    brt::Request rows = section_only("Local\\Brilliance-pipe-default-rows", 64 << 20);
    rows.sections[0].origin = brt::SectionOrigin::PipeSection;
    CHECK(l.reserve(2, rows, c, 0).ok);
    brt::Request table = section_only(kTable, 64 << 20);
    table.sections[0].origin = brt::SectionOrigin::TableShare;
    CHECK(l.reserve(2, table, one_card(l.epoch()), 0).ok);
    CHECK(l.reserve(2, pipe_only("Local\\Brilliance-pipe-default-tok", 64 << 20), one_card(l.epoch()), 0).ok);

    /* The host's live admission refuses one the same way, with no trace. */
    Started s;
    std::string why;
    const brt::SessionId a = s.h.open_session(&why);
    FakeSource src;
    brt::Request mailbox = pins(0);
    mailbox.sections.push_back({mailboxes[0], 64 << 20, true});
    brt::Request pipe = pins(0);
    pipe.sections.push_back({others[0], 64 << 20, true, brt::SectionOrigin::PipeSection});
    const auto pre = s.h.view();
    const brt::LiveAdmission live = s.h.admit_live(a, mailbox, src);
    CHECK_EQ(live.admission.code, std::string("invalid"));
    check_no_trace(*pre, *s.h.view());
    CHECK(s.h.admit_live(a, pipe, src).admission.ok);
}

/* F3, F5, F7: one key-and-origin check (section_identity_fault) for plan(), preflight(), reserve()
 * and Host::admit_live before any reading. */
struct OriginCase {
    const char*        key;
    brt::SectionOrigin origin;
    const char*        part;   /* the refusal's text names this; nullptr: granted */
};

const brt::SectionOrigin kUnstated = brt::SectionOrigin::Unstated;
const brt::SectionOrigin kTableShare = brt::SectionOrigin::TableShare;

const OriginCase kOriginCases[] = {
    /* The Brilliance- namespace with no PP2XTP2 origin stated: the name cannot say whose it is. */
    {"Local\\Brilliance-pipe-default-rows", kUnstated, "does not say it is a PP2XTP2 section"},
    {"Local\\Brilliance-pipe-default-tok", kTableShare, "does not say it is a PP2XTP2 section"},
    {"Local\\Brilliance-pipe-x-ctl", kUnstated, "does not say"},        /* PPC job pipe-x's, or PP2XTP2 job x's */
    {"Local\\Brilliance-j1234-56789-ctl", kUnstated, "does not say"},   /* the PPC control section */
    {"Local\\Brilliance-j-mb0", kUnstated, "does not say"},             /* the old tests' key */
    {"brilliance-PIPE-j-rows", kUnstated, "does not say"},              /* no prefix, another case */
    /* A PP2XTP2 origin on a name PP2XTP2 never gives (rad_pipe_link.h: Brilliance-pipe-<job>-<tag>). */
    {"Local\\Brilliance-j1234-56789-ctl", kPipe, "not a PP2XTP2 section's name"},
    {"Local\\Brilliance-j1-hostcoll", kPipe, "not a PP2XTP2 section's name"},   /* libref */
    {"Global\\Brilliance-pipex-rows", kPipe, "not a PP2XTP2 section's name"},
    /* libr4d's mailboxes, whatever origin, decided before the namespace rule; an empty job too (F7). */
    {"Local\\Brilliance--g0-w2-ar-1", kPipe, "mailbox name form"},
    {"Local\\Brilliance--check-0", kUnstated, "libr4d mailbox"},
    {"Local\\Brilliance-pipe-x-g0-w2-settle-3", kPipe, "mailbox name form"},
    {kTable, brt::SectionOrigin::LibraryMailbox, "its origin says so"},
    {"", kPipe, "needs a name"},
    /* Granted: a stated PP2XTP2 section in any case or prefix, and keys outside the namespace as before. */
    {"Local\\Brilliance-pipe-default-rows", kPipe, nullptr},
    {"Local\\Brilliance-pipe-x-ctl", kPipe, nullptr},   /* the caller's word decides the ambiguous name */
    {"global\\BRILLIANCE-PIPE-j-tok", kPipe, nullptr},
    {"Brilliance-pipe-j-rows", kPipe, nullptr},
    {kTable, kUnstated, nullptr},
    {kTable, kTableShare, nullptr},
};

TEST(section_brilliance_keys_are_granted_only_as_stated_pipe_sections_and_n_gram_keys_as_before) {
    const char* const inside[] = {
        "Local\\Brilliance-pipe-default-rows", "Local\\Brilliance-j1234-56789-ctl", "Local\\Brilliance-j1-hostcoll",
        "Brilliance-j1-ctl",                   "GLOBAL\\bRILLIANCE-x",              "Local\\Brilliance-",
    };
    const char* const outside[] = {kTable, "Local\\Other-j1-ctl", "Local\\Brilliance", "Local\\Brilliancex-j1-ctl", ""};
    for (const char* k : inside) CHECK(brt::brilliance_namespace_key(k));
    for (const char* k : outside) CHECK(!brt::brilliance_namespace_key(k));
    /* F7: an empty <job> matches libr4d's forms (the documented, wider match: it only refuses more). */
    CHECK(brt::library_mailbox_key("Local\\Brilliance--g0-w2-ar-1"));
    CHECK(brt::library_mailbox_key("Local\\Brilliance--g0-w2-settle-1"));
    CHECK(brt::library_mailbox_key("Local\\Brilliance--check-0"));

    for (const OriginCase& k : kOriginCases) {
        const std::string fault = brt::section_identity_fault({k.key, 64 << 20, true, k.origin});
        if (k.part) CHECK(has(fault, k.part));
        else CHECK_EQ(fault, std::string());
    }

    /* The ledger: every refusal is invalid in plan(), preflight() and reserve(), with no trace on a
     * populated ledger; every grantable key is planned. */
    brt::Ledger l;
    l.open(1);
    l.open(2);
    REQUIRE(l.reserve(1, load_with_section(4 * GiB, 1 * GiB), one_card(l.epoch()), 0).ok);
    const brt::Capacity c = one_card(l.epoch());
    const std::string before = fingerprint(l);
    for (const OriginCase& k : kOriginCases) {
        brt::Request req = section_only(k.key, 64 << 20);
        req.sections[0].origin = k.origin;
        const brt::Admission p = l.plan(2, req, c);
        if (!k.part) {
            CHECK(p.ok);
            CHECK(l.preflight(req, c).ok);
            continue;
        }
        CHECK(!p.ok && p.code == "invalid" && has(p.text, k.part));
        CHECK_EQ(l.preflight(req, c).code, std::string("invalid"));
        const brt::Admission r = l.reserve(2, req, c, 0);
        CHECK(!r.ok && r.code == "invalid" && r.id == brt::ReservationId{0});
        CHECK(has(r.text, k.part));
        CHECK_EQ(fingerprint(l), before);
    }
    /* A stated PP2XTP2 section and an untyped n-gram table, granted together as before. */
    brt::Request both = pipe_only("Local\\Brilliance-pipe-default-rows", 64 << 20);
    both.sections.push_back({kTable, 64 << 20, true});
    CHECK(l.reserve(2, both, c, 0).ok);
}

TEST(section_live_admission_refuses_a_bad_key_or_origin_before_any_reading) {
    Started s;
    std::string why;
    const brt::SessionId a = s.h.open_session(&why);
    REQUIRE(brt::HostTestAccess::reserve(s.h, a, load_with_section(4 * GiB, 1 * GiB), s.cap()).ok);
    for (const OriginCase& k : kOriginCases) {
        if (!k.part) continue;
        FakeSource src;
        brt::Request req = pins(1 * GiB);
        req.sections.push_back({k.key, 64 << 20, true, k.origin});
        const auto pre = s.h.view();
        const brt::LiveAdmission lv = s.h.admit_live(a, req, src);
        CHECK(!lv.admission.ok && lv.admission.code == "invalid" && lv.admission.id == 0);
        CHECK(has(lv.admission.text, k.part));
        CHECK(lv.ticket.id == 0 && !lv.captured);
        CHECK_EQ(src.reads(), 0);   /* F5: nothing is read for a request no reading can grant */
        check_no_trace(*pre, *s.h.view());
        CHECK_EQ(s.h.live_epoch(), pre->epoch);
    }

    /* The section is refused before the completeness check, as in Ledger::reserve. */
    brt::Request lower = pins(1 * GiB);
    lower.pins_lower_bound = true;
    lower.sections.push_back({"Local\\Brilliance-pipe-default-rows", 64 << 20, true});   /* untyped */
    FakeSource quiet;
    CHECK_EQ(s.h.admit_live(a, lower, quiet).admission.code, std::string("invalid"));
    brt::Ledger m;
    m.open(1);
    CHECK_EQ(m.reserve(1, lower, one_card(m.epoch()), 0).code, std::string("invalid"));
    lower.sections[0].origin = kPipe;
    CHECK_EQ(s.h.admit_live(a, lower, quiet).admission.code, std::string("incomplete-request"));
    CHECK_EQ(m.reserve(1, lower, one_card(m.epoch()), 0).code, std::string("incomplete-request"));
    CHECK_EQ(quiet.reads(), 0);

    /* A stated PP2XTP2 section and an untyped n-gram table are read for and granted. */
    FakeSource src;
    brt::Request typed = pins(1 * GiB);
    typed.sections.push_back({"Local\\Brilliance-pipe-x-ctl", 64 << 20, true, kPipe});
    typed.sections.push_back({kTable, 64 << 20, true});
    const brt::LiveAdmission granted = s.h.admit_live(a, typed, src);
    CHECK(granted.admission.ok && granted.captured);
    CHECK(src.reads() > 0);
}

/* ------------------------------------------------------------------ the open-failure chain (G3) */

/* The W2 exit review's G3 (brt-budget.ledgerexit12): the order a W3 `open` is to follow, driven
 * through a running Host with the fake platform and the fake source only. The load is one rank on
 * card 3 whose dry plan asks a 20 GiB host pool, a 2 GiB RAM store, the 8 GiB loader allowance and
 * 20 GiB of committed VRAM whose card pool is the weights pool (one_rank). Its open makes three
 * allocations, each reported after it is made: e1 the weights pool (one event per kind: its VRAM
 * and its commit charge), e2 host-pool-0 (12 GiB of the host pool) and e3 host-pool-1 (the other
 * 8 GiB). e3 fails, so it is never reported. The one-card machine has 31 GiB of pins after
 * staging, so the grant leaves exactly 11 GiB of pin room.
 *
 * The test plays the device. After each allocation or free it sets the fake source to read what a
 * device would then show (chain_device_shows). The host and the ledger free nothing and read no
 * device, and nothing here asserts that they do. What is asserted is what the host decides and
 * records on those readings: what stays charged, what is refused, and that a fresh capture after
 * the cleanup grants the same request on the same budget.
 *
 * The ledger does not order independent frees: two unback() calls on different kinds or events
 * commute, so "newest first" below is the binding's order and is not asserted as an order. The
 * orders the ledger does enforce are asserted where they bind:
 *   - a lent byte is recalled before it is freed or its reservation retired;
 *   - a rollback is accepted only while the reservation is Held, so after a stop (or a close) the
 *     unrealized holds stay charged until retire (chain_host_stop_*);
 *   - a mapped section view is released by retire() before it is unmapped (ledger.h, the binding
 *     obligation), so it is released after the lines it was set up between (chain_pending_*). */
constexpr std::int64_t kChainPool = 20 * GiB, kChainStore = 2 * GiB, kChainVram = 20 * GiB;
constexpr std::int64_t kChainPool0 = 12 * GiB;                   /* e2, real before the fault */
constexpr std::int64_t kChainPool1 = kChainPool - kChainPool0;   /* e3, the allocation that fails */
constexpr std::int64_t kChainRoom = 31 * GiB - kChainPool;       /* the pin room the grant leaves */
constexpr auto kChainPools = static_cast<std::size_t>(brt::Kind::VramPools);

brt::EngineInputs chain_inputs() { return one_rank(kChainPool, kChainStore, kChainVram); }

/* The synthetic device as the fake source reads it: `pins_live` pinned by the engine and
 * `vram_live` committed on card 3. Available stays at 100 GiB, far above the floor at every step,
 * so only the pins and card 3 are mirrored. */
void chain_device_shows(FakeSource& src, std::int64_t pins_live, std::int64_t vram_live) {
    src.engine = hb::Bytes::known(pins_live);
    src.cards = {{3, hb::Bytes::known(31 * GiB - vram_live)}, {9, hb::Bytes::known(31 * GiB)}};
}

/* The chain's grant, as the request asked: one line, rank 0 on card 3, holding exactly the
 * request's figures, with nothing real, lent, released or freed. */
void check_chain_grant(const brt::View& v, brt::ReservationId id, const brt::Request& asked) {
    REQUIRE(asked.ranks.size() == 1);
    CHECK_EQ(lines_of(v, id), std::size_t{1});
    const brt::Line* l = line_of(v, id, 0);
    REQUIRE(l);
    const brt::RankNeed& n = asked.ranks[0];
    CHECK_EQ(l->card, 3);
    CHECK_EQ(l->held[kPinned], n.pinned);
    CHECK_EQ(l->held[kPageable], n.pageable);
    CHECK_EQ(l->held[kMisc], n.misc);
    CHECK_EQ(l->held[kVram], n.vram_committed);
    CHECK_EQ(l->held[kChainPools], n.vram_pools);
    CHECK(!l->vram_pools_unknown);
    const std::array<std::int64_t, brt::kKinds> none{};
    CHECK(l->realized == none && l->lent == none && l->released == none && l->unbacked == none);
    CHECK(l->receipts.empty() && l->unbacks.empty());
}

/* `room` of pins is left on `at`, a capture at the host's current epoch: Host::plan admits exactly
 * `room`, reports it as the pin room, refuses one byte more as proc-cap, and changes nothing. */
void check_pin_room(const brt::Host& h, brt::SessionId a, const brt::Capacity& at, std::int64_t room) {
    const std::string before = fingerprint(h);
    const brt::Admission edge = h.plan(a, pins(room), at);
    CHECK(edge.ok);
    CHECK(edge.budget.pin_room == hb::Bytes::known(room));
    CHECK_EQ(h.plan(a, pins(room + 1), at).code, std::string("proc-cap"));
    CHECK_EQ(fingerprint(h), before);
}

const brt::Reservation* reservation_of(const brt::View& v, brt::ReservationId id) {
    for (const auto& r : v.reservations)
        if (r.id == id) return &r;
    return nullptr;
}

/* e1 and e2 made real in order, the fake device following each. */
void chain_realize_e1(brt::Host& h, FakeSource& src, brt::SessionId a, brt::ReservationId id,
                      std::int64_t pins_live) {
    std::string why;
    CHECK(h.realize(rz(a, id, 0, brt::Kind::VramCommitted, kChainVram, "weights-pool"), &why));
    CHECK(h.realize(rz(a, id, 0, brt::Kind::VramPools, kChainVram, "weights-pool-commit"), &why));
    chain_device_shows(src, pins_live, kChainVram);
}
void chain_realize_e2(brt::Host& h, FakeSource& src, brt::SessionId a, brt::ReservationId id,
                      std::int64_t pins_live) {
    std::string why;
    CHECK(h.realize(rz(a, id, 0, brt::Kind::Pinned, kChainPool0, "host-pool-0"), &why));
    chain_device_shows(src, pins_live + kChainPool0, kChainVram);
}

TEST(chain_dry_plan_admit_live_fault_rollback_reverse_free_and_same_budget_retry) {
    Started s;
    std::string why;
    const brt::SessionId a = s.h.open_session(&why);
    const brt::SessionId c = s.h.open_session(&why);   /* another engine: never a party to a's grant */
    REQUIRE(a != 0 && c != 0);
    FakeSource src;
    const brt::EngineInputs e = chain_inputs();

    /* 1. The dry plan decides on a snapshot and grants nothing. */
    const auto empty = s.h.view();
    const brt::Capacity snapshot = stamped(s.h, one_card(0));
    const brt::DryPlan p = s.h.dry_plan(a, e, snapshot);
    REQUIRE(p.ok);
    CHECK(p.admission.ok && p.admission.id == 0);
    CHECK(!p.request.pins_lower_bound && p.vram_unrecorded.empty() && p.admission.unverified_cards.empty());
    check_no_trace(*empty, *s.h.view());
    CHECK_EQ(s.h.live_epoch(), empty->epoch);
    REQUIRE(p.request.ranks.size() == 1);
    const brt::RankNeed& need = p.request.ranks[0];
    CHECK_EQ(need.card, 3);
    CHECK_EQ(need.pinned, kChainPool);
    CHECK_EQ(need.pageable, kChainStore);
    CHECK_EQ(need.misc, 8 * GiB);            /* kHostMiscAllowance */
    CHECK_EQ(need.vram_committed, kChainVram);
    CHECK_EQ(need.vram_pools, kChainVram);   /* the weights pool is the card pool */
    CHECK(need.vram_committed_known && need.vram_pools_known);

    /* 2. admit_live: one new capture, the plan's generation still current, one grant. */
    const brt::LiveAdmission g1 = s.h.admit_live(a, p.request, src, p.generation);
    REQUIRE(g1.admission.ok);
    CHECK(g1.captured && !g1.admission.revalidated);
    CHECK_EQ(g1.ticket.epoch, empty->epoch);
    REQUIRE(!src.asks.empty());
    CHECK(src.asks.back().cards == std::vector<int>{3});
    const brt::ReservationId id1 = g1.admission.id;
    const auto granted = s.h.view();
    check_chain_grant(*granted, id1, p.request);
    const brt::Totals first = granted->totals;
    CHECK_EQ(first.pins(), kChainPool);
    check_pin_room(s.h, a, g1.capacity, kChainRoom);

    /* 3. The open: e1, then e2, each made real after its allocation. Each realization advances the
     * epoch, so neither the plan's snapshot nor the grant's capture decides anything after it. */
    chain_realize_e1(s.h, src, a, id1, 0);
    chain_realize_e2(s.h, src, a, id1, 0);
    const std::uint64_t realized_epoch = s.h.live_epoch();
    CHECK_EQ(realized_epoch, g1.ticket.epoch + 3);
    CHECK_EQ(s.h.plan(a, pins(1), g1.capacity).code, std::string("stale-capacity"));
    CHECK_EQ(s.h.dry_plan(a, e, snapshot).code, std::string("stale-capacity"));

    /* 4. e3 fails. Only the owner may act on the grant; another session's callback changes nothing. */
    const std::string at_fault = fingerprint(s.h);
    CHECK(!s.h.rollback(brt::Caller{c}, id1, &why));
    CHECK(has(why, "rolls back only its own grant"));
    CHECK(!s.h.retire(brt::Caller{c}, id1, &why));
    CHECK(!s.h.unback(ub(c, id1, 0, brt::Kind::Pinned, kChainPool0, "host-pool-0-free"), &why));
    CHECK(!s.h.realize(rz(c, id1, 0, brt::Kind::Pinned, kChainPool1, "host-pool-1"), &why));
    CHECK_EQ(fingerprint(s.h), at_fault);

    /* 5. Rollback: what never became real is released at once; what is real stays on the line,
     * Retiring, until it is freed and retired. A charge only fell, so no capture goes stale. */
    CHECK(s.h.rollback(brt::Caller{a}, id1, &why));
    CHECK_EQ(s.h.live_epoch(), realized_epoch);
    {
        const auto v = s.h.view();
        const brt::Reservation* r = reservation_of(*v, id1);
        REQUIRE(r);
        CHECK(r->state == brt::ResState::Retiring);
        const brt::Line* l = line_of(*v, id1, 0);
        REQUIRE(l);
        for (std::size_t k = 0; k < brt::kKinds; ++k) {
            CHECK_EQ(l->held[k], std::int64_t{0});
            CHECK_EQ(v->totals.held[k], std::int64_t{0});
        }
        CHECK_EQ(l->realized[kPinned], kChainPool0);
        CHECK_EQ(l->realized[kVram], kChainVram);
        CHECK_EQ(l->realized[kChainPools], kChainVram);
        CHECK_EQ(v->totals.pins(), std::int64_t{0});
        CHECK(state_of(*v, a) == brt::SessionState::Open);   /* a rollback does not close the session */
    }
    /* Nothing more becomes real through it, it does not roll back twice, and it lends nothing. */
    CHECK(!s.h.realize(rz(a, id1, 0, brt::Kind::Pinned, kChainPool1, "host-pool-1"), &why));
    CHECK(has(why, "reserve again to grow"));
    CHECK(!s.h.rollback(brt::Caller{a}, id1, &why));
    CHECK(has(why, "cannot roll back"));
    CHECK_EQ(s.h.lend(kv_loan(a, id1, a, 1)).code, std::string("not-held"));

    /* No accidental release. e1 and e2 are still on the device, so the same request is refused
     * (the host check comes before the card check: proc-cap, 12 live + 20 > 31) ... */
    {
        const auto pre = s.h.view();
        const brt::LiveAdmission again = s.h.admit_live(a, p.request, src);
        CHECK(!again.admission.ok && again.admission.code == "proc-cap");
        CHECK(again.captured);
        check_no_trace(*pre, *s.h.view());
        /* ... and e3's 8 GiB are no longer held: another engine gets exactly 31 - 12, not a byte
         * more. Its grant has nothing real, so its own rollback releases it at once. */
        CHECK_EQ(s.h.admit_live(c, pins(31 * GiB - kChainPool0 + 1), src).admission.code, std::string("proc-cap"));
        const brt::LiveAdmission probe = s.h.admit_live(c, pins(31 * GiB - kChainPool0), src);
        REQUIRE(probe.admission.ok);
        CHECK(s.h.rollback(brt::Caller{c}, probe.admission.id, &why));
        CHECK(reservation_of(*s.h.view(), probe.admission.id) == nullptr);
        CHECK_EQ(s.h.view()->reservations.size(), pre->reservations.size());
        CHECK_EQ(s.h.view()->totals.pins(), std::int64_t{0});
    }

    /* 6. The binding frees e2, then e1, and the device follows. A free moves no charge (the reading
     * only drops), so it moves no epoch. Each free is single-use and never past what is real. */
    const std::uint64_t before_free = s.h.live_epoch();
    CHECK(s.h.unback(ub(a, id1, 0, brt::Kind::Pinned, kChainPool0, "host-pool-0-free"), &why));
    chain_device_shows(src, 0, kChainVram);
    CHECK(!s.h.unback(ub(a, id1, 0, brt::Kind::Pinned, kChainPool0, "host-pool-0-free"), &why));
    CHECK(has(why, "duplicate"));
    CHECK(!s.h.unback(ub(a, id1, 0, brt::Kind::Pinned, 1, "host-pool-1-free"), &why));   /* e3 was never real */
    CHECK(s.h.unback(ub(a, id1, 0, brt::Kind::VramPools, kChainVram, "weights-pool-commit-free"), &why));
    CHECK(s.h.unback(ub(a, id1, 0, brt::Kind::VramCommitted, kChainVram, "weights-pool-free"), &why));
    chain_device_shows(src, 0, 0);
    CHECK_EQ(s.h.live_epoch(), before_free);
    {
        const auto v = s.h.view();
        const brt::Line* l = line_of(*v, id1, 0);
        REQUIRE(l);
        const std::array<std::int64_t, brt::kKinds> none{};
        CHECK(l->realized == none);
        CHECK_EQ(l->unbacked[kPinned], kChainPool0);
        CHECK_EQ(l->unbacked[kVram], kChainVram);
        CHECK_EQ(l->unbacked[kChainPools], kChainVram);
    }
    CHECK(s.h.retire(brt::Caller{a}, id1, &why));
    CHECK(!s.h.retire(brt::Caller{a}, id1, &why));
    CHECK(has(why, "already retired"));
    CHECK(!s.h.realize(rz(a, id1, 0, brt::Kind::Pinned, kChainPool1, "host-pool-1"), &why));   /* a late e3 */
    CHECK(has(why, "stale callback"));
    CHECK(!s.h.unback(ub(a, id1, 0, brt::Kind::Pinned, 1, "late-free"), &why));
    {
        const auto v = s.h.view();
        CHECK(v->reservations.empty() && v->loans.empty() && v->sections.empty());
        CHECK_EQ(v->totals.pins(), std::int64_t{0});
        for (std::size_t k = 0; k < brt::kKinds; ++k) CHECK_EQ(v->totals.held[k], std::int64_t{0});
        CHECK(state_of(*v, a) == brt::SessionState::Open);
    }

    /* 7. The same request on a fresh capture: the plan's generation is old, so it is decided again;
     * a new id, a later ticket, the same lines and the same pin room as the first grant. */
    const brt::LiveAdmission g2 = s.h.admit_live(a, p.request, src, p.generation);
    REQUIRE(g2.admission.ok);
    CHECK(g2.admission.revalidated);
    CHECK(g2.ticket.id > g1.ticket.id);
    CHECK_EQ(g2.ticket.epoch, s.h.live_epoch());
    CHECK(g2.admission.id > id1);   /* never reused */
    const auto regranted = s.h.view();
    check_chain_grant(*regranted, g2.admission.id, p.request);
    CHECK(regranted->totals.held == first.held);
    CHECK_EQ(regranted->totals.pins(), first.pins());
    check_pin_room(s.h, a, g2.capacity, kChainRoom);
}

TEST(chain_loan_outstanding_at_the_fault_keeps_its_backing_until_recalled_then_the_retry_matches) {
    Started s;
    std::string why;
    const brt::SessionId a = s.h.open_session(&why);
    const brt::SessionId c = s.h.open_session(&why);
    FakeSource src;
    const brt::EngineInputs e = chain_inputs();
    const brt::DryPlan p = s.h.dry_plan(a, e, stamped(s.h, one_card(0)));
    REQUIRE(p.ok);
    const brt::LiveAdmission g1 = s.h.admit_live(a, p.request, src, p.generation);
    REQUIRE(g1.admission.ok);
    const brt::ReservationId id = g1.admission.id;
    const brt::Totals first = s.h.view()->totals;

    /* e1, then 6 GiB of its VRAM lent to the session's own expert slab (a KV loan), then e2; e3 fails. */
    chain_realize_e1(s.h, src, a, id, 0);
    const brt::LoanGrant loan = s.h.lend(kv_loan(a, id, a, 6 * GiB));
    REQUIRE(loan.ok);
    chain_realize_e2(s.h, src, a, id, 0);

    /* Rollback with the loan out: the unrealized holds go; the loan and the backing it reads stay. */
    CHECK(s.h.rollback(brt::Caller{a}, id, &why));
    {
        const auto v = s.h.view();
        const brt::Reservation* r = reservation_of(*v, id);
        REQUIRE(r);
        CHECK(r->state == brt::ResState::Retiring);
        const brt::Line* l = line_of(*v, id, 0);
        REQUIRE(l);
        for (std::size_t k = 0; k < brt::kKinds; ++k) CHECK_EQ(v->totals.held[k], std::int64_t{0});
        CHECK_EQ(l->realized[kVram], kChainVram);
        CHECK_EQ(l->lent[kVram], 6 * GiB);
        REQUIRE(v->loans.size() == 1);
        CHECK(v->loans[0].id == loan.id && v->loans[0].state == brt::LoanState::Lent);
        CHECK_EQ(v->loans[0].bytes, 6 * GiB);
        CHECK_EQ(v->totals.lent[kVram], 6 * GiB);
    }
    CHECK_EQ(s.h.lend(kv_loan(a, id, a, 1)).code, std::string("not-held"));

    /* e2 is not lent: the binding frees it first. */
    CHECK(s.h.unback(ub(a, id, 0, brt::Kind::Pinned, kChainPool0, "host-pool-0-free"), &why));
    chain_device_shows(src, 0, kChainVram);
    /* e1 is lent: the slab may still read it, so neither its free nor the retire is accepted, only
     * the lender recalls, and the grant's own fence completes nothing. None of it changes anything. */
    const std::string lent_out = fingerprint(s.h);
    CHECK(!s.h.unback(ub(a, id, 0, brt::Kind::VramCommitted, kChainVram, "weights-pool-free"), &why));
    CHECK(has(why, "recall the loan"));
    CHECK(!s.h.retire(brt::Caller{a}, id, &why));
    CHECK(has(why, "still lends"));
    brt::RecallTicket stolen;
    CHECK(!s.h.begin_recall(brt::Caller{c}, loan.id, &stolen, &why));
    CHECK(!s.h.complete_recall(brt::Caller{a}, loan.id, loan.fence, 6 * GiB, &why));
    CHECK_EQ(fingerprint(s.h), lent_out);

    /* The first recall comes back short: 2 GiB return, 4 stay lent and keep the free and the retire out. */
    std::vector<brt::RecallTicket> fenced;
    CHECK_EQ(s.h.begin_recall_owner(brt::Caller{a}, id, &fenced, &why), std::size_t{1});
    REQUIRE(fenced.size() == 1);
    CHECK(fenced[0].id == loan.id && fenced[0].fence != loan.fence);
    CHECK(!s.h.complete_recall(brt::Caller{c}, loan.id, fenced[0].fence, 6 * GiB, &why));   /* not a party */
    CHECK(s.h.complete_recall(brt::Caller{a}, loan.id, fenced[0].fence, 2 * GiB, &why));
    CHECK(!s.h.complete_recall(brt::Caller{a}, loan.id, fenced[0].fence, 4 * GiB, &why));   /* the fence is spent */
    {
        const auto v = s.h.view();
        REQUIRE(v->loans.size() == 1);
        CHECK(v->loans[0].state == brt::LoanState::Lent);
        CHECK_EQ(v->loans[0].bytes, 4 * GiB);
        const brt::Line* l = line_of(*v, id, 0);
        REQUIRE(l);
        CHECK_EQ(l->lent[kVram], 4 * GiB);
        CHECK_EQ(l->realized[kVram], kChainVram);
    }
    CHECK(!s.h.unback(ub(a, id, 0, brt::Kind::VramCommitted, kChainVram, "weights-pool-free"), &why));
    CHECK(!s.h.retire(brt::Caller{a}, id, &why));

    /* The second recall returns the rest; then e1 is freed and the reservation retired. */
    brt::RecallTicket last;
    REQUIRE(s.h.begin_recall(brt::Caller{a}, loan.id, &last, &why));
    CHECK(s.h.complete_recall(brt::Caller{a}, loan.id, last.fence, 4 * GiB, &why));
    CHECK(s.h.view()->loans.empty());
    CHECK(!s.h.complete_recall(brt::Caller{a}, loan.id, last.fence, 4 * GiB, &why));   /* a late duplicate */
    CHECK(has(why, "not outstanding"));
    CHECK(s.h.unback(ub(a, id, 0, brt::Kind::VramCommitted, kChainVram, "weights-pool-free"), &why));
    CHECK(s.h.unback(ub(a, id, 0, brt::Kind::VramPools, kChainVram, "weights-pool-commit-free"), &why));
    chain_device_shows(src, 0, 0);
    CHECK(s.h.retire(brt::Caller{a}, id, &why));
    {
        const auto v = s.h.view();
        CHECK(v->reservations.empty() && v->loans.empty());
        CHECK_EQ(v->totals.loans, std::size_t{0});
        CHECK_EQ(v->totals.lent[kVram], std::int64_t{0});
        CHECK_EQ(v->totals.pins(), std::int64_t{0});
    }

    /* The same request on a fresh capture: the same lines on the same budget. */
    const brt::LiveAdmission g2 = s.h.admit_live(a, p.request, src);
    REQUIRE(g2.admission.ok);
    check_chain_grant(*s.h.view(), g2.admission.id, p.request);
    CHECK(s.h.view()->totals.held == first.held);
    check_pin_room(s.h, a, g2.capacity, kChainRoom);
}

TEST(chain_host_stop_between_realize_and_rollback_abandons_and_a_late_cleanup_leaks_nothing) {
    FakeSource src;
    brt::Request asked;
    std::array<std::int64_t, brt::kKinds> first{};
    {
        Started s;
        std::string why;
        const brt::SessionId a = s.h.open_session(&why);
        const brt::SessionId c = s.h.open_session(&why);   /* holds nothing at the stop */
        const brt::EngineInputs e = chain_inputs();
        const brt::DryPlan p = s.h.dry_plan(a, e, stamped(s.h, one_card(0)));
        REQUIRE(p.ok);
        asked = p.request;
        const brt::LiveAdmission g1 = s.h.admit_live(a, asked, src, p.generation);
        REQUIRE(g1.admission.ok);
        const brt::ReservationId id = g1.admission.id;
        first = s.h.view()->totals.held;
        chain_realize_e1(s.h, src, a, id, 0);
        chain_realize_e2(s.h, src, a, id, 0);

        /* The host stops before the binding rolls back. */
        std::size_t abandoned = 0;
        CHECK(s.h.stop(&abandoned));
        CHECK_EQ(abandoned, std::size_t{1});
        CHECK(s.h.state() == brt::State::Quiesced);
        CHECK_EQ(s.h.abandoned_sessions(), std::size_t{1});
        {
            const auto v = s.h.view();
            CHECK(state_of(*v, a) == brt::SessionState::Abandoned);
            CHECK(state_of(*v, c) == brt::SessionState::Closed);
            const brt::Reservation* r = reservation_of(*v, id);
            REQUIRE(r);
            CHECK(r->state == brt::ResState::Retiring);
            /* Still charged as the stop found it: e3's pins, the store and the allowance, never real. */
            CHECK_EQ(v->totals.held[kPinned], kChainPool1);
            CHECK_EQ(v->totals.held[kPageable], kChainStore);
            CHECK_EQ(v->totals.held[kMisc], 8 * GiB);
            CHECK_EQ(v->totals.held[kVram], std::int64_t{0});
            CHECK_EQ(v->totals.held[kChainPools], std::int64_t{0});
            const brt::Line* l = line_of(*v, id, 0);
            REQUIRE(l);
            CHECK_EQ(l->realized[kPinned], kChainPool0);
            CHECK_EQ(l->realized[kVram], kChainVram);
        }

        /* The limit this documents: after the stop the reservation is no longer Held, so the
         * binding's rollback is refused and the unrealized holds stay on the abandoned record until
         * retire. Nothing new becomes real, is read or is granted, and ownership still holds. */
        const std::string stopped = fingerprint(s.h);
        CHECK(!s.h.rollback(brt::Caller{a}, id, &why));
        CHECK(has(why, "cannot roll back"));
        CHECK(!s.h.realize(rz(a, id, 0, brt::Kind::Pinned, kChainPool1, "host-pool-1"), &why));
        CHECK(has(why, "nothing becomes real now"));
        const int reads = src.reads();
        const brt::LiveAdmission late = s.h.admit_live(a, asked, src);
        CHECK(!late.admission.ok && late.admission.code == "not-running" && late.ticket.id == 0);
        CHECK_EQ(src.reads(), reads);
        CHECK_EQ(s.h.lend(kv_loan(a, id, a, 1)).code, std::string("not-running"));
        CHECK_EQ(s.h.open_session(&why), brt::SessionId{0});
        CHECK(!s.h.retire(brt::Caller{c}, id, &why));
        CHECK(!s.h.unback(ub(c, id, 0, brt::Kind::Pinned, kChainPool0, "host-pool-0-free"), &why));
        CHECK_EQ(fingerprint(s.h), stopped);
        std::size_t again = 9;
        CHECK(s.h.stop(&again));
        CHECK_EQ(again, std::size_t{0});
        CHECK_EQ(fingerprint(s.h), stopped);

        /* The engine drains late: it frees e2, then e1, and retires. Freed is not retired: the
         * session stays abandoned until the retire, which clears it. */
        CHECK(s.h.unback(ub(a, id, 0, brt::Kind::Pinned, kChainPool0, "host-pool-0-free"), &why));
        chain_device_shows(src, 0, kChainVram);
        CHECK(s.h.unback(ub(a, id, 0, brt::Kind::VramPools, kChainVram, "weights-pool-commit-free"), &why));
        CHECK(s.h.unback(ub(a, id, 0, brt::Kind::VramCommitted, kChainVram, "weights-pool-free"), &why));
        chain_device_shows(src, 0, 0);
        CHECK_EQ(s.h.abandoned_sessions(), std::size_t{1});
        CHECK(s.h.retire(brt::Caller{a}, id, &why));
        {
            const auto v = s.h.view();
            CHECK_EQ(s.h.abandoned_sessions(), std::size_t{0});
            CHECK(state_of(*v, a) == brt::SessionState::Closed);
            CHECK(v->reservations.empty() && v->loans.empty());
            CHECK_EQ(v->totals.pins(), std::int64_t{0});
            for (std::size_t k = 0; k < brt::kKinds; ++k) CHECK_EQ(v->totals.held[k], std::int64_t{0});
        }
        CHECK(!s.h.retire(brt::Caller{a}, id, &why));
        /* A stopped host is not restarted: only an Unstarted host starts. */
        CHECK(!s.h.start(brt::parse_selector(nullptr), &why));
        CHECK(s.h.state() == brt::State::Quiesced);
    }

    /* So the retry is a fresh launch: a new host on the same synthetic machine, which the device now
     * shows empty. Its dry plan and capture grant the same lines on the same budget. */
    Started t;
    std::string why;
    const brt::SessionId b = t.h.open_session(&why);
    const brt::EngineInputs e = chain_inputs();
    const brt::DryPlan p = t.h.dry_plan(b, e, stamped(t.h, one_card(0)));
    REQUIRE(p.ok);
    const brt::LiveAdmission g = t.h.admit_live(b, p.request, src, p.generation);
    REQUIRE(g.admission.ok);
    check_chain_grant(*t.h.view(), g.admission.id, asked);
    CHECK(t.h.view()->totals.held == first);
    check_pin_room(t.h, b, g.capacity, kChainRoom);
}

TEST(chain_pending_shared_view_at_the_fault_is_dropped_and_a_mapped_view_is_released_before_its_unmap) {
    Started s;
    std::string why;
    const brt::SessionId a = s.h.open_session(&why);
    const brt::SessionId b = s.h.open_session(&why);   /* another engine sharing kTok, its view live */
    FakeSource src;
    const brt::LiveAdmission gb = s.h.admit_live(b, pipe_only(kTok, 1 * GiB), src);
    REQUIRE(gb.admission.ok);
    const std::uint64_t tok = incarnation(*s.h.view(), gb.admission.id, kTok);
    REQUIRE(tok != 0);
    REQUIRE(s.h.realize_section(brt::Caller{b}, gb.admission.id, kTok, tok, &why));
    chain_device_shows(src, 1 * GiB, 0);   /* b's view is pinned */

    /* a's open adds two PP2XTP2 sections to its dry plan's request (the plan inputs carry none):
     * kMb, new, and kTok, which b holds. */
    const brt::EngineInputs e = chain_inputs();
    const brt::DryPlan p = s.h.dry_plan(a, e, stamped(s.h, one_card(0)));
    REQUIRE(p.ok);
    brt::Request req = p.request;
    req.sections.push_back({kMb, 1 * GiB, true, kPipe});
    req.sections.push_back({kTok, 1 * GiB, true, kPipe});
    const brt::LiveAdmission g1 = s.h.admit_live(a, req, src);
    REQUIRE(g1.admission.ok);
    const brt::ReservationId id = g1.admission.id;
    const auto granted = s.h.view();
    const std::uint64_t mb = incarnation(*granted, id, kMb);
    CHECK(mb != 0 && mb != tok);
    CHECK_EQ(incarnation(*granted, id, kTok), tok);                 /* b's section, not a new one */
    CHECK_EQ(granted->totals.sections_pinned, 1 * GiB);             /* kMb's bytes once, no view live */
    CHECK_EQ(granted->totals.section_views_pinned, 1 * GiB);        /* a's pending kTok view: a pin */
    const brt::Totals first = granted->totals;
    /* 31 GiB less b's live view, the 20 GiB pool, kMb and a's pending kTok view. */
    check_pin_room(s.h, a, g1.capacity, 8 * GiB);

    /* The open: e1, a's view of kMb, e2. a's view of kTok then fails to map: the fault. */
    chain_realize_e1(s.h, src, a, id, 1 * GiB);
    REQUIRE(s.h.realize_section(brt::Caller{a}, id, kMb, mb, &why));
    chain_device_shows(src, 2 * GiB, kChainVram);
    chain_realize_e2(s.h, src, a, id, 2 * GiB);
    {
        const auto v = s.h.view();
        CHECK_EQ(v->totals.sections_pinned, std::int64_t{0});        /* kMb's view is live */
        CHECK_EQ(v->totals.section_views_pinned, 1 * GiB);           /* a's kTok view is pending */
    }

    /* Rollback drops the pending reference and keeps the mapped one for retire. b is untouched. */
    CHECK(s.h.rollback(brt::Caller{a}, id, &why));
    {
        const auto v = s.h.view();
        const brt::Reservation* r = reservation_of(*v, id);
        REQUIRE(r);
        CHECK(r->state == brt::ResState::Retiring);
        REQUIRE(r->sections.size() == 1);
        CHECK(r->sections[0].key == kMb && r->sections[0].mapped && r->sections[0].incarnation == mb);
        CHECK_EQ(v->totals.section_views_pinned, std::int64_t{0});
        CHECK_EQ(v->totals.sections_pinned, std::int64_t{0});
        CHECK_EQ(v->totals.pins(), std::int64_t{0});
        const brt::Reservation* rb = reservation_of(*v, gb.admission.id);
        REQUIRE(rb);
        CHECK(rb->state == brt::ResState::Held);
        REQUIRE(rb->sections.size() == 1);
        CHECK(rb->sections[0].mapped);
        REQUIRE(v->sections.size() == 2);   /* kTok: b's live view; kMb: a's live view */
        for (const auto& x : v->sections) {
            CHECK_EQ(x.refs, 1);
            CHECK_EQ(x.mapped, 1);
        }
    }
    /* A late completion of the failed view, through either grant, or a repeated one, changes nothing. */
    const std::string rolled = fingerprint(s.h);
    CHECK(!s.h.realize_section(brt::Caller{a}, id, kTok, tok, &why));
    CHECK(has(why, "holds no reference"));
    CHECK(!s.h.realize_section(brt::Caller{a}, gb.admission.id, kTok, tok, &why));
    CHECK(has(why, "only through its own grant"));
    CHECK(!s.h.realize_section(brt::Caller{b}, gb.admission.id, kTok, tok, &why));
    CHECK(has(why, "duplicate"));
    CHECK(!s.h.realize_section(brt::Caller{a}, id, kMb, mb, &why));
    CHECK(has(why, "duplicate"));
    CHECK_EQ(fingerprint(s.h), rolled);

    /* Cleanup. e2 and e1 are freed. kMb's view is released by retire() and only then unmapped
     * (ledger.h, the binding obligation, (a)): it goes after the lines, although it was mapped
     * between them, because retire() is the only release of a mapped reference and it also ends
     * the reservation. */
    CHECK(s.h.unback(ub(a, id, 0, brt::Kind::Pinned, kChainPool0, "host-pool-0-free"), &why));
    chain_device_shows(src, 2 * GiB, kChainVram);
    CHECK(s.h.unback(ub(a, id, 0, brt::Kind::VramPools, kChainVram, "weights-pool-commit-free"), &why));
    CHECK(s.h.unback(ub(a, id, 0, brt::Kind::VramCommitted, kChainVram, "weights-pool-free"), &why));
    chain_device_shows(src, 2 * GiB, 0);
    CHECK(s.h.retire(brt::Caller{a}, id, &why));
    {
        const auto v = s.h.view();
        REQUIRE(v->sections.size() == 1);   /* kMb's last reference went with the retire */
        CHECK(v->sections[0].key == kTok && v->sections[0].incarnation == tok);
        CHECK_EQ(v->sections[0].refs, 1);
        CHECK_EQ(v->sections[0].mapped, 1);
        CHECK_EQ(v->totals.sections_pinned, std::int64_t{0});
        CHECK_EQ(v->totals.section_views_pinned, std::int64_t{0});
        CHECK_EQ(v->totals.pins(), std::int64_t{0});
        REQUIRE(v->reservations.size() == 1);
        CHECK(v->reservations[0].id == gb.admission.id);
    }
    chain_device_shows(src, 1 * GiB, 0);   /* the binding unmaps kMb's view after the retire */

    /* The same request on a fresh capture: kMb came back after its last reference went, so it is a
     * new section; b kept kTok, so it is the same one. The same charges and the same pin room. */
    const brt::LiveAdmission g2 = s.h.admit_live(a, req, src);
    REQUIRE(g2.admission.ok);
    const auto regranted = s.h.view();
    check_chain_grant(*regranted, g2.admission.id, req);
    const std::uint64_t mb2 = incarnation(*regranted, g2.admission.id, kMb);
    CHECK(mb2 != 0 && mb2 != mb && mb2 != tok);
    CHECK_EQ(incarnation(*regranted, g2.admission.id, kTok), tok);
    CHECK(regranted->totals.held == first.held);
    CHECK_EQ(regranted->totals.sections_pinned, first.sections_pinned);
    CHECK_EQ(regranted->totals.section_views_pinned, first.section_views_pinned);
    check_pin_room(s.h, a, g2.capacity, 8 * GiB);
    /* The old incarnation cannot complete the new reference; the new one can. */
    CHECK(!s.h.realize_section(brt::Caller{a}, g2.admission.id, kMb, mb, &why));
    CHECK(has(why, "stale callback"));
    CHECK(s.h.realize_section(brt::Caller{a}, g2.admission.id, kMb, mb2, &why));
}

/* ------------------------------------------------------------------ the link through the host (L4)
 *
 * cross14.md L4 (pins13 B6, cross14 P2-6): the checkpoint bound granted through the link
 * (plan_capture.h tag_checkpoint_bound) and a running Host, with the fake platform and the fake
 * source only. The load is one rank on card 3: a 4 GiB host pool, 2 GiB for store and relay, the 8 GiB
 * loader allowance and 20 GiB of committed VRAM, with an automatic checkpoint store planned at a
 * 1 GiB slot on a 128 GiB machine: a 16 GiB share, so the link tags a 16 GiB bound. The grant holds
 * 20 GiB of the one-card machine's 31 GiB of pins, leaving 11. The store opens at four slots of a
 * 1.25 GiB live slot: 5 GiB. As in the chain, the test plays the device through the fake source;
 * the host and the ledger free nothing and read no device. */
constexpr std::int64_t kLinkPool = 4 * GiB, kLinkVram = 20 * GiB;
constexpr std::int64_t kLinkRelay = GiB / 32, kLinkStore = 2 * GiB - kLinkRelay;   /* one 32 MiB window */
constexpr std::int64_t kLinkSlot = 1 * GiB, kLinkBound = 16 * GiB;
constexpr std::int64_t kLinkSlotLive = GiB + GiB / 4, kLinkOpened = 4 * kLinkSlotLive;   /* 5 GiB */
constexpr std::int64_t kLinkRoom = 31 * GiB - kLinkPool - kLinkBound;                    /* 11 GiB */

/* The load's inputs with its checkpoint figure not recorded, as a capture leaves an automatic
 * store; with `store_bytes` given, the untagged comparator whose figure is that exact amount. */
brt::EngineInputs link_inputs(std::int64_t store_bytes = -1) {
    brt::EngineInputs e = one_rank(kLinkPool, kLinkStore, kLinkVram);
    e.relay_scratch = kLinkRelay;
    e.checkpoint_pins = store_bytes < 0 ? brt::PinFigure{} : brt::PinFigure{true, store_bytes};
    return e;
}

/* The plan-only capture those inputs come from: the automatic in-RAM store planned at eight slots
 * of `slot`, nothing else late, no arenas, one process on one card, no fit, and its final host
 * admission's physical RAM read inside its interval. */
brt::PlanCapture link_capture(std::int64_t slot = kLinkSlot, std::int64_t total = 128 * GiB) {
    brt::PlanCapture c;
    c.pins_read = true;
    c.host_arenas = 0;
    c.checkpoint_slot = slot;
    c.checkpoint_store = 8 * slot;
    c.uncharged_pins = c.checkpoint_store;
    c.checkpoint_facts_read = true;
    c.checkpoint_slots_given = -1;
    c.prefix_cache = true;
    c.ranks = 1;
    c.checkpoint_probed = 1;
    c.handoff_pins = 0;
    c.kl_pins = 0;
    c.last.taken = true;
    c.last.stage = brt::VerdictStage::FromThePlans;
    c.last.ram_total = total;
    c.last.pins_new = kLinkPool;   /* no staging pins or prefix tier, checkpoint still late */
    c.last.ram_store = kLinkStore;
    c.last.relay_scratch = kLinkRelay;
    c.last.misc = 8 * GiB;
    c.last.floor = 6 * GiB;
    c.last.pins = one_card(0).machine;
    c.last.pins.ram_total = hb::reading(total);
    c.last.avail = c.last.pins.ram_avail.v;
    c.last.commit_avail = 50 * GiB;
    c.last.pins.commit_avail = hb::Bytes::known(c.last.commit_avail);
    c.last.cap = hb::planning_cap(c.last.pins);
    c.last.pin_cap = hb::to_legacy_cap(c.last.cap.bytes);
    c.last.ok = true;
    c.from_unix_ms = 1797282338020;
    c.to_unix_ms = 1797282338031;
    return c;
}

/* The tagged request: the link on that capture and those inputs, the KV-stream fact stated. */
brt::Request link_tagged() {
    const brt::EngineInputs e = link_inputs();
    const brt::CheckpointBoundTag t = brt::tag_checkpoint_bound(link_capture(), e.view(), brt::LinkKvStream::Absent);
    CHECK(t.ok);
    CHECK_EQ(t.bound.bytes, kLinkBound);
    CHECK_EQ(t.bound.cap_slots, std::int64_t{16});
    return t.request;
}

/* The host's whole account (fingerprint) and every line's checkpoint fields: ck_print for a Host. */
std::string host_ck_print(const brt::Host& h) {
    const auto v = h.view();
    std::string s = fingerprint(*v);
    for (const auto& r : v->reservations)
        for (const auto& ln : r.lines)
            s += " CK" + std::to_string(r.id) + ":" + std::to_string(ln.rank) + ":" +
                 std::to_string(ln.checkpoint_bound) + ":" + std::to_string(ln.checkpoint_bound_granted) + ":" +
                 ln.checkpoint_event + ":" + std::to_string(ln.checkpoint_actual);
    return s;
}

TEST(link_l4_tagged_grant_store_window_and_reconcile_through_the_host) {
    Started s;
    std::string why;
    const brt::SessionId a = s.h.open_session(&why);
    const brt::SessionId c = s.h.open_session(&why);   /* another engine */
    REQUIRE(a != 0 && c != 0);
    FakeSource src;
    const brt::EngineInputs e = link_inputs();

    /* 1. The dry plan decides with the store not recorded. That request is never granted, and
     * nothing is read for it. */
    const brt::DryPlan p = s.h.dry_plan(a, e, stamped(s.h, one_card(0)));
    REQUIRE(p.ok);
    CHECK(p.request.pins_lower_bound);
    const auto empty = s.h.view();
    const int reads = src.reads();
    const brt::LiveAdmission lb = s.h.admit_live(a, p.request, src, p.generation);
    CHECK(!lb.admission.ok);
    CHECK_EQ(lb.admission.code, std::string("incomplete-request"));
    CHECK_EQ(src.reads(), reads);
    check_no_trace(*empty, *s.h.view());

    /* 2. The link on the plan's own capture (an unstated KV-stream fact gives no request), then one
     * grant on a new capture, the plan's generation still current. */
    CHECK(!brt::tag_checkpoint_bound(link_capture(), e.view(), brt::LinkKvStream{}).ok);
    const brt::Request tagged = link_tagged();
    REQUIRE(tagged.ranks.size() == std::size_t{1});
    CHECK(p.request.pins_lower_bound);   /* the dry plan's own request is untouched */
    const brt::LiveAdmission g = s.h.admit_live(a, tagged, src, p.generation);
    REQUIRE(g.admission.ok);
    CHECK(!g.admission.revalidated);
    const brt::ReservationId id = g.admission.id;
    {
        const auto v = s.h.view();
        const brt::Line* l = line_of(*v, id, 0);
        REQUIRE(l);
        CHECK_EQ(l->held[kPinned], kLinkPool + kLinkBound);
        CHECK_EQ(l->held[kPageable], kLinkStore + kLinkRelay);
        CHECK_EQ(l->checkpoint_bound, kLinkBound);
        CHECK_EQ(l->checkpoint_bound_granted, kLinkBound);
        CHECK_EQ(v->totals.pins(), kLinkPool + kLinkBound);
    }
    check_pin_room(s.h, c, g.capacity, kLinkRoom);

    /* 3. The pool becomes real; no ordinary pin takes the tagged bytes. */
    CHECK(s.h.realize(rz(a, id, 0, brt::Kind::Pinned, kLinkPool, "host-pool"), &why));
    chain_device_shows(src, kLinkPool, 0);
    CHECK(!s.h.realize(rz(a, id, 0, brt::Kind::Pinned, 1, "host-pool-more"), &why));
    CHECK(has(why, "tagged checkpoint bound"));

    /* 4. The store opens under the live slot cap (12 slots of 1.25 GiB, so 4 are within it): its
     * 5 GiB are pinned on the device while the whole bound is still held. A capture in that window
     * charges them twice, in the live reading and in the held bound: it can only refuse more. */
    CHECK_EQ(brt::checkpoint_live_slot_cap(kLinkBound, kLinkSlotLive), std::int64_t{12});
    chain_device_shows(src, kLinkPool + kLinkOpened, 0);
    brt::Capacity window = stamped(s.h, one_card(0));
    window.engine_pinned = kLinkPool + kLinkOpened;
    check_pin_room(s.h, c, window, 31 * GiB - kLinkPool - kLinkOpened - kLinkBound);   /* 6 GiB */

    /* 5. P2-3: a count taken at the plan's cap_slots (16) of the live slot would be 20 GiB, past
     * the bound: refused, changing nothing. The store that opened reconciles once: 5 GiB real, the
     * other 11 GiB given back. */
    const std::string at_open = host_ck_print(s.h);
    const std::uint64_t e0 = s.h.live_epoch();
    CHECK(!s.h.reconcile_checkpoint_bound(
        ck(a, id, g.admission.generation, 0, hb::Bytes::known(16 * kLinkSlotLive)), &why));
    CHECK(has(why, "above the upper bound"));
    CHECK_EQ(host_ck_print(s.h), at_open);
    REQUIRE(s.h.reconcile_checkpoint_bound(ck(a, id, g.admission.generation, 0, hb::Bytes::known(kLinkOpened)), &why));
    CHECK_EQ(s.h.live_epoch(), e0 + 1);
    {
        const auto v = s.h.view();
        const brt::Line* l = line_of(*v, id, 0);
        REQUIRE(l);
        CHECK_EQ(l->held[kPinned], std::int64_t{0});
        CHECK_EQ(l->realized[kPinned], kLinkPool + kLinkOpened);
        CHECK_EQ(l->released[kPinned], kLinkBound - kLinkOpened);
        CHECK_EQ(l->checkpoint_bound, std::int64_t{0});
        CHECK_EQ(l->checkpoint_actual, kLinkOpened);
        CHECK_EQ(l->checkpoint_event, std::string("checkpoint-store"));
    }
    /* The window's capture is stale now; a fresh one leaves exactly what the device holds back. */
    CHECK_EQ(s.h.plan(c, pins(1), window).code, std::string("stale-capacity"));
    check_pin_room(s.h, c, stamped(s.h, window), 31 * GiB - kLinkPool - kLinkOpened);   /* 22 GiB */

    /* 6. The close: the given-back remainder never becomes real; the binding frees the store and
     * the pool and retires, leaving nothing charged; a late reconcile is a stale callback. */
    CHECK(!s.h.realize(rz(a, id, 0, brt::Kind::Pinned, 1, "host-pool-more"), &why));
    CHECK(s.h.unback(ub(a, id, 0, brt::Kind::Pinned, kLinkOpened, "checkpoint-store-free"), &why));
    chain_device_shows(src, kLinkPool, 0);
    CHECK(s.h.unback(ub(a, id, 0, brt::Kind::Pinned, kLinkPool, "host-pool-free"), &why));
    chain_device_shows(src, 0, 0);
    CHECK(s.h.retire(brt::Caller{a}, id, &why));
    const auto end = s.h.view();
    CHECK_EQ(end->epoch, e0 + 1);   /* the positive reconcile already transferred the charge */
    CHECK(end->reservations.empty());
    CHECK_EQ(end->totals.pins(), std::int64_t{0});
    for (std::size_t k = 0; k < brt::kKinds; ++k) CHECK_EQ(end->totals.held[k], std::int64_t{0});
    CHECK(!s.h.reconcile_checkpoint_bound(ck(a, id, g.admission.generation, 0, hb::Bytes::known(0)), &why));
}

TEST(link_l4_fault_after_the_store_opens_rolls_back_the_bound_keeps_live_bytes_until_freed_and_retries) {
    Started s;
    std::string why;
    const brt::SessionId a = s.h.open_session(&why);
    const brt::SessionId c = s.h.open_session(&why);   /* another engine */
    REQUIRE(a != 0 && c != 0);
    FakeSource src;
    const brt::EngineInputs e = link_inputs();
    const brt::DryPlan p = s.h.dry_plan(a, e, stamped(s.h, one_card(0)));
    REQUIRE(p.ok);
    const brt::Request tagged = link_tagged();
    const brt::LiveAdmission g1 = s.h.admit_live(a, tagged, src, p.generation);
    REQUIRE(g1.admission.ok);
    const brt::ReservationId id1 = g1.admission.id;
    const brt::Totals first = s.h.view()->totals;

    /* The pool becomes real, the store opens (5 GiB on the device), and the next allocation fails
     * before the reconcile. Dropping the bound makes earlier captures stale, since the live
     * reading now carries the whole store. */
    CHECK(s.h.realize(rz(a, id1, 0, brt::Kind::Pinned, kLinkPool, "host-pool"), &why));
    chain_device_shows(src, kLinkPool + kLinkOpened, 0);
    const std::uint64_t at_fault = s.h.live_epoch();
    REQUIRE(s.h.rollback(brt::Caller{a}, id1, &why));
    CHECK_EQ(s.h.live_epoch(), at_fault + 1);
    CHECK_EQ(s.h.plan(c, pins(1), one_card(at_fault)).code, std::string("stale-capacity"));
    {
        const auto v = s.h.view();
        const brt::Reservation* r = reservation_of(*v, id1);
        REQUIRE(r);
        CHECK(r->state == brt::ResState::Retiring);
        const brt::Line* l = line_of(*v, id1, 0);
        REQUIRE(l);
        for (std::size_t k = 0; k < brt::kKinds; ++k) CHECK_EQ(l->held[k], std::int64_t{0});
        CHECK_EQ(l->realized[kPinned], kLinkPool);   /* the pool: real until freed */
        CHECK_EQ(l->checkpoint_bound, std::int64_t{0});
        CHECK_EQ(l->checkpoint_bound_granted, kLinkBound);
        CHECK(l->checkpoint_event.empty());
        CHECK_EQ(v->totals.pins(), std::int64_t{0});
    }
    /* Nothing is left to reconcile: a late callback with the opened size, or a zero, changes nothing. */
    const std::string rolled = host_ck_print(s.h);
    CHECK(!s.h.reconcile_checkpoint_bound(ck(a, id1, g1.admission.generation, 0, hb::Bytes::known(kLinkOpened)), &why));
    CHECK(has(why, "rollback"));
    CHECK(!s.h.reconcile_checkpoint_bound(ck(a, id1, g1.admission.generation, 0, hb::Bytes::known(0)), &why));
    CHECK_EQ(host_ck_print(s.h), rolled);

    /* The store's bytes are on the device though no line holds them: the live reading charges them
     * until the binding frees them. Another engine gets exactly what is left, not a byte more. */
    const auto admits_exactly = [&](std::int64_t room) {
        CHECK_EQ(s.h.admit_live(c, pins(room + 1), src).admission.code, std::string("proc-cap"));
        const brt::LiveAdmission probe = s.h.admit_live(c, pins(room), src);
        CHECK(probe.admission.ok);
        if (probe.admission.ok) CHECK(s.h.rollback(brt::Caller{c}, probe.admission.id, &why));
    };
    admits_exactly(31 * GiB - kLinkPool - kLinkOpened);   /* 22 GiB */
    chain_device_shows(src, kLinkPool, 0);                /* the binding frees the store */
    admits_exactly(31 * GiB - kLinkPool);                 /* 27 GiB */
    CHECK(s.h.unback(ub(a, id1, 0, brt::Kind::Pinned, kLinkPool, "host-pool-free"), &why));
    chain_device_shows(src, 0, 0);
    CHECK(s.h.retire(brt::Caller{a}, id1, &why));
    CHECK_EQ(s.h.live_epoch(), at_fault + 1);   /* untagged probes, frees and final retire add nothing */
    CHECK(s.h.view()->reservations.empty());
    CHECK_EQ(s.h.view()->totals.pins(), std::int64_t{0});

    /* The same tagged request on a fresh capture: decided again (the generation moved), a new id,
     * the same line and the same room as the first grant. */
    const brt::LiveAdmission g2 = s.h.admit_live(a, tagged, src, p.generation);
    REQUIRE(g2.admission.ok);
    CHECK(g2.admission.revalidated);
    CHECK(g2.admission.id > id1);
    {
        const auto v = s.h.view();
        const brt::Line* l = line_of(*v, g2.admission.id, 0);
        REQUIRE(l);
        CHECK_EQ(l->held[kPinned], kLinkPool + kLinkBound);
        CHECK_EQ(l->held[kPageable], kLinkStore + kLinkRelay);
        CHECK_EQ(l->checkpoint_bound, kLinkBound);
        CHECK(v->totals.held == first.held);
        CHECK_EQ(v->totals.pins(), first.pins());
    }
    check_pin_room(s.h, c, g2.capacity, kLinkRoom);
}

enum class BoundDrop { Rollback, Retire, RetireSession };

/* B reads Available before A opens its store and pins after A drops the bound. With A's
 * pool realized, rollback is the 32 -> 27 GiB case. With no receipts rollback erases A.
 * For direct retirement the binding frees any recorded pool before retiring A, leaving
 * only the unreported store live. Even that net increase of 1 GiB breaks the floor. */
void link_overlapping_drop(BoundDrop drop, bool realized) {
    Started s;
    std::string why;
    const auto a = s.h.open_session(&why), b = s.h.open_session(&why);
    REQUIRE(a && b && a != b);
    FakeSource src;
    const auto device = [&](std::int64_t live) {
        src.engine = hb::Bytes::known(live);
        src.machine.ram_avail = hb::Bytes::known(36 * GiB - live);
    };
    device(0);
    const auto grant = s.h.admit_live(a, link_tagged(), src).admission;
    REQUIRE(grant.ok);
    const auto pool = realized ? kLinkPool : 0;
    if (realized) REQUIRE(s.h.realize(rz(a, grant.id, 0, brt::Kind::Pinned, pool, "host-pool"), &why));
    device(pool);

    const auto before = s.h.view();
    const auto remaining = drop == BoundDrop::Rollback ? pool : 0;
    const auto ask = 26 * GiB - pool;
    brt::Request req = pins(ask);
    req.ranks[0].pageable = 4 * GiB;
    std::string after_drop;
    src.during = [&] {
        device(pool + kLinkOpened);
        if (drop == BoundDrop::Rollback) {
            bool needs_retire = !realized;
            CHECK(s.h.rollback(brt::Caller{a}, grant.id, &why, &needs_retire));
            CHECK_EQ(needs_retire, realized);   /* unreported store still live in both cases */
        } else {
            device(kLinkOpened);
            if (drop == BoundDrop::Retire) {
                CHECK(s.h.retire(brt::Caller{a}, grant.id, &why));
            } else {
                CHECK(s.h.close_session(a, &why));
                CHECK_EQ(s.h.view()->totals.pins(), kLinkBound + kLinkPool - pool);
                CHECK_EQ(s.h.live_epoch(), before->epoch);
                CHECK_EQ(s.h.retire_session(a), std::size_t{1});
            }
        }
        after_drop = host_ck_print(s.h);
    };
    const auto stale = s.h.admit_live(b, req, src, before->generation);
    REQUIRE(stale.captured && !after_drop.empty());
    CHECK(!stale.admission.ok && stale.admission.id == 0 && stale.admission.code == "stale-capacity");
    CHECK_EQ(stale.ticket.epoch, before->epoch);
    CHECK_EQ(stale.admission.generation, before->generation + (drop == BoundDrop::RetireSession ? 2 : 1));
    CHECK_EQ(s.h.live_epoch(), before->epoch + 1);
    CHECK_EQ(host_ck_print(s.h), after_drop);
    CHECK_EQ(s.h.view()->totals.pins(), std::int64_t{0});
    CHECK_EQ(s.h.view()->reservations.size(), remaining ? std::size_t{1} : std::size_t{0});

    /* Reproduce the old decision in a dry plan only, changing just the stamp. The mixed
     * reading fits exactly at the floor, while the actual projection is 1 or 5 GiB. */
    CHECK_EQ(stale.capacity.engine_pinned, remaining + kLinkOpened);
    CHECK(stale.capacity.engine_pinned + ask <= 31 * GiB);
    CHECK_EQ(stale.capacity.machine.ram_avail.v - ask - 4 * GiB, 6 * GiB);
    const auto projected = src.machine.ram_avail.v - ask - 4 * GiB;
    CHECK_EQ(projected, GiB + pool - remaining);
    CHECK(projected < 6 * GiB);
    CHECK_EQ(s.h.plan(b, req, stale.capacity).code, std::string("stale-capacity"));
    const auto mixed = s.h.plan(b, req, stamped(s.h, stale.capacity));
    CHECK(mixed.ok && mixed.budget.host_room == hb::Bytes::known(ask));

    const auto fresh = s.h.admit_live(b, req, src, before->generation);
    CHECK(fresh.captured && fresh.ticket.id > stale.ticket.id && fresh.ticket.epoch == s.h.live_epoch());
    CHECK(fresh.capacity.machine.ram_avail == src.machine.ram_avail);
    CHECK_EQ(fresh.capacity.engine_pinned, stale.capacity.engine_pinned);
    CHECK(!fresh.admission.ok && fresh.admission.id == 0 && fresh.admission.code == "host-floor");
    CHECK_EQ(host_ck_print(s.h), after_drop);

    device(remaining);   /* A's store freed, no other change */
    const auto retry = s.h.admit_live(b, req, src, before->generation);
    REQUIRE(retry.admission.ok);
    CHECK(retry.admission.revalidated && retry.ticket.id > fresh.ticket.id);
    CHECK_EQ(retry.capacity.engine_pinned, remaining);
    CHECK(retry.capacity.machine.ram_avail.v - ask - 4 * GiB >= 6 * GiB);
    CHECK_EQ(retry.admission.id, grant.id + 1);
    CHECK_EQ(s.h.view()->totals.pins(), ask);
    REQUIRE(s.h.retire(brt::Caller{b}, retry.admission.id, &why));
    if (remaining) {
        device(0);
        REQUIRE(s.h.retire(brt::Caller{a}, grant.id, &why));
    }
    CHECK(s.h.view()->reservations.empty());
    CHECK_EQ(s.h.live_epoch(), before->epoch + 1);
}

TEST(link_l4_rollback_during_capture_requires_a_fresh_floor_check_with_or_without_a_realized_pool) {
    for (bool realized : {false, true}) link_overlapping_drop(BoundDrop::Rollback, realized);
}

TEST(link_l4_direct_and_session_retirement_during_capture_require_a_fresh_floor_check) {
    for (bool realized : {false, true}) {
        link_overlapping_drop(BoundDrop::Retire, realized);
        link_overlapping_drop(BoundDrop::RetireSession, realized);
    }
}

TEST(link_l4_unrelated_and_zero_reconciled_releases_keep_an_overlapping_capture_current) {
    Started s;
    FakeSource src;
    std::string why;
    const auto a = s.h.open_session(&why), b = s.h.open_session(&why);
    const auto held = s.h.admit_live(a, ck_pins(0, GiB), src).admission;
    const auto zero = s.h.admit_live(a, ck_pins(0, GiB), src).admission;
    const auto x = s.h.admit_live(a, pins(GiB), src).admission;
    const auto y = s.h.admit_live(a, pins(GiB), src).admission;
    REQUIRE(held.ok && zero.ok && x.ok && y.ok);
    const auto before = s.h.view();
    src.during = [&] {
        CHECK(s.h.rollback(brt::Caller{a}, x.id, &why));
        CHECK(s.h.retire(brt::Caller{a}, y.id, &why));
        CHECK(s.h.reconcile_checkpoint_bound(ck(a, zero.id, zero.generation, 0, hb::Bytes::known(0)), &why));
        CHECK(s.h.rollback(brt::Caller{a}, zero.id, &why));
    };
    const auto live = s.h.admit_live(b, pins(30 * GiB), src, before->generation);
    CHECK(live.admission.ok && live.admission.revalidated);
    CHECK_EQ(s.h.live_epoch(), before->epoch);
    CHECK_EQ(s.h.view()->totals.pins(), 31 * GiB);   /* the unrelated bound remains in full */
}

TEST(link_l4_live_commit_and_job_object_edges_decide_the_tagged_grant_as_its_exact_comparator) {
    Started s;
    std::string why;
    const brt::SessionId a = s.h.open_session(&why);
    REQUIRE(a != 0);
    const brt::Request tagged = link_tagged();
    const brt::Request exact = request_of(link_inputs(kLinkBound));
    REQUIRE(exact.ranks.size() == std::size_t{1});
    CHECK(!exact.pins_lower_bound);
    CHECK_EQ(exact.ranks[0].pinned, kLinkPool + kLinkBound);
    CHECK_EQ(exact.ranks[0].checkpoint_pin_bound, std::int64_t{0});
    /* Each reading decided on the tagged request and on its comparator, each through admit_live on
     * its own fake source; a grant has nothing real, so its rollback releases it at once and every
     * decision starts from the same empty account. */
    const auto both = [&](hb::Bytes commit, hb::Bytes job, std::int64_t process, brt::PoolBacking backing) {
        std::pair<brt::Admission, brt::Admission> out;
        for (int i = 0; i < 2; ++i) {
            FakeSource src;
            src.machine.commit_avail = commit;
            src.machine.job_object = job;
            src.machine.process_commit = process;
            src.pool_backing = backing;
            const brt::LiveAdmission g = s.h.admit_live(a, i ? exact : tagged, src);
            CHECK(g.captured);
            (i ? out.second : out.first) = g.admission;
            if (g.admission.ok) CHECK(s.h.rollback(brt::Caller{a}, g.admission.id, &why));
        }
        CHECK_EQ(s.h.view()->totals.pins(), std::int64_t{0});
        CHECK(s.h.view()->reservations.empty());
        return out;
    };
    /* Commit includes 2 GiB for store and relay, the 8 GiB allowance and 20 GiB of pins. */
    const std::int64_t commit_need = kLinkStore + kLinkRelay + 8 * GiB + kLinkPool + kLinkBound;
    REQUIRE_EQ(commit_need, 30 * GiB);
    for (const std::int64_t commit : {commit_need, commit_need - 1}) {
        const auto [t, x] = both(hb::Bytes::known(commit), hb::Bytes::unbounded(), 0, brt::PoolBacking::Unknown);
        CHECK_EQ(t.ok, x.ok);
        CHECK_EQ(t.code, x.code);
        CHECK_EQ(t.ok, commit == commit_need);
        if (commit != commit_need) CHECK_EQ(t.code, std::string("commit"));
    }
    /* The job object: 1 GiB of private commit, the 20 GiB card pool (hipMalloc), then the pins. */
    const std::int64_t process = 1 * GiB, job_need = process + kLinkVram + kLinkPool + kLinkBound;
    REQUIRE_EQ(job_need, 41 * GiB);
    for (const std::int64_t job : {job_need, job_need - 1}) {
        const auto [t, x] = both(hb::Bytes::unbounded(), hb::Bytes::known(job), process, brt::PoolBacking::HipMalloc);
        CHECK_EQ(t.ok, x.ok);
        CHECK_EQ(t.code, x.code);
        CHECK_EQ(t.ok, job == job_need);
        if (job != job_need) CHECK_EQ(t.code, std::string("job-object"));
    }
    /* Virtual-memory pools are not charged to it. */
    for (const std::int64_t job : {job_need - kLinkVram, job_need - kLinkVram - 1}) {
        const auto [t, x] =
            both(hb::Bytes::unbounded(), hb::Bytes::known(job), process, brt::PoolBacking::VirtualMemory);
        CHECK_EQ(t.ok, x.ok);
        CHECK_EQ(t.code, x.code);
        CHECK_EQ(t.ok, job == job_need - kLinkVram);
    }
}

/* Private TP1. All quantities below are synthetic bytes. Of 17 physical card
 * bytes only 13 can be ordinary. 19 more are VA. The job needs process 23,
 * pins 3 + 2, pageable 7, misc 11 and device 13 = 59. */
brt::Request private_open() {
    auto req = on_card(3, 17, 19);
    req.private_card_commit = true;
    auto& n = req.ranks[0];
    n.vram_pools = 13;
    n.pinned = 3;
    n.checkpoint_pin_bound = 2;
    n.pageable = 7;
    n.misc = 11;
    return req;
}

void private_refusal(brt::Ledger& l, const brt::Request& req, const brt::Capacity& c, const char* code) {
    const auto before = ck_print(l);
    const auto a = l.reserve(1, req, c, 0);
    CHECK(!a.ok && !a.id && a.code == code);
    CHECK_EQ(ck_print(l), before);
}

TEST(private_job_exact_rooms_and_w2_edges) {
    for (auto backing : {brt::PoolBacking::Unknown, brt::PoolBacking::HipMalloc, brt::PoolBacking::VirtualMemory}) {
        brt::Ledger l;
        l.open(1);
        auto c = one_card(l.epoch());
        c.pool_backing = backing;
        c.machine.process_commit = 23;
        c.machine.ram_avail = hb::Bytes::known(6 * GiB + 23);
        c.machine.commit_avail = hb::Bytes::known(23);
        c.job_pin_room = hb::Bytes::known(5);
        c.cards = {{3, hb::Bytes::known(17)}};
        const auto req = private_open();
        auto ordinary = req;
        ordinary.private_card_commit = false;
        c.machine.job_object = hb::Bytes::known(backing == brt::PoolBacking::VirtualMemory ? 28 : 41);
        CHECK(l.plan(1, ordinary, c).ok && l.preflight(ordinary, c).ok);
        const auto w2 = l.reserve(1, ordinary, c, 0);
        REQUIRE(w2.ok);
        REQUIRE(l.rollback(brt::Caller{1}, w2.id, nullptr));
        c.epoch = l.epoch();   /* dropping the W2 checkpoint bound invalidated the reading */

        c.machine.job_object = hb::Bytes::known(58);
        CHECK_EQ(l.preflight(req, c).code, std::string("job-object"));
        CHECK_EQ(l.plan(1, req, c).code, std::string("job-object"));
        private_refusal(l, req, c, "job-object");
        c.machine.job_object = hb::Bytes::known(59);
        auto short_room = c;
        --short_room.job_pin_room.v;
        private_refusal(l, req, short_room, "job-limit");
        short_room = c;
        --short_room.machine.commit_avail.v;
        private_refusal(l, req, short_room, "commit");
        short_room = c;
        --short_room.machine.ram_avail.v;
        private_refusal(l, req, short_room, "host-floor");
        short_room = c;
        --short_room.cards[0].vram_free.v;
        private_refusal(l, req, short_room, "vram");
        CHECK(l.plan(1, req, c).ok && l.preflight(req, c).ok);
        const auto a = l.reserve(1, req, c, 0);
        REQUIRE(a.ok);
        CHECK_EQ(a.id, w2.id + 1);
        CHECK(a.budget.job_object_room == hb::Bytes::known(5));   /* before pins_new */
        CHECK(a.budget.host_room == hb::Bytes::known(5));
        CHECK(a.budget.commit_room == hb::Bytes::known(5));
        CHECK(l.view().reservations.front().private_card_commit);
        CHECK_EQ(l.totals().pins(), std::int64_t{5});
        CHECK_EQ(l.totals().held[kChainPools], std::int64_t{13});
        CHECK_EQ(l.totals().held[kVram], std::int64_t{17});
    }
}

TEST(private_job_opt_in_is_separate_from_w2_dry_plan_and_checkpoint_tag) {
    brt::Ledger l;
    l.open(1);
    auto c = one_card(l.epoch());
    c.machine.process_commit = GiB;
    c.machine.job_object = hb::Bytes::known(41 * GiB);
    const auto dry = brt::dry_preflight(l, link_inputs(kLinkBound), c);
    REQUIRE(dry.ok && !dry.request.private_card_commit);
    auto req = link_tagged();
    REQUIRE(!req.private_card_commit && l.plan(1, req, c).ok);
    c.pool_backing = brt::PoolBacking::VirtualMemory;
    c.machine.job_object = hb::Bytes::known(21 * GiB);
    CHECK(l.plan(1, req, c).ok);
    /* This fixture's only GPU allocation is the pool. The private grant
     * also needs 2 GiB of store and relay plus 8 GiB of misc. */
    req.private_card_commit = true;
    c.machine.job_object = hb::Bytes::known(51 * GiB - 1);
    private_refusal(l, req, c, "job-object");
    ++c.machine.job_object.v;
    CHECK(l.reserve(1, req, c, 0).ok);
}

TEST(private_job_unknown_zero_and_unproven_requests) {
    brt::Ledger l;
    l.open(1);
    auto c = one_card(l.epoch());
    c.pool_backing = brt::PoolBacking::VirtualMemory;
    auto zero = pins(0);
    zero.private_card_commit = true;
    c.machine.job_object = hb::Bytes::unknown();
    private_refusal(l, zero, c, "job-object");
    c.machine.job_object = hb::Bytes::known(0);
    private_refusal(l, zero, c, "job-object");   /* unread process */
    c.machine.process_commit = 0;
    CHECK(l.plan(1, zero, c).ok);
    auto malformed = c;
    malformed.machine.job_object.v = -1;
    private_refusal(l, zero, malformed, "invalid");
    malformed = c;
    malformed.machine.process_commit = -2;
    private_refusal(l, zero, malformed, "invalid");
    malformed = c;
    malformed.pool_backing = static_cast<brt::PoolBacking>(9);
    private_refusal(l, zero, malformed, "invalid");
    const auto empty = l.reserve(1, zero, c, 0);
    REQUIRE(empty.ok && empty.id);
    CHECK(l.view().reservations.front().private_card_commit);
    REQUIRE(l.retire(brt::Caller{1}, empty.id, nullptr));
    c.epoch = l.epoch();
    for (bool misc : {false, true}) {
        auto one = zero;
        (misc ? one.ranks[0].misc : one.ranks[0].pageable) = 1;
        private_refusal(l, one, c, "job-object");
        c.machine.job_object = hb::Bytes::known(1);
        CHECK(l.preflight(one, c).ok);
        c.machine.job_object = hb::Bytes::known(0);
    }
    c.machine.job_object = hb::Bytes::unbounded();
    c.machine.process_commit = -1;
    const auto a = l.reserve(1, private_open(), c, 0);
    REQUIRE(a.ok && a.budget.job_object_room == hb::Bytes::unbounded());
    c.machine.job_object = hb::Bytes::known(100);
    private_refusal(l, pins(1), c, "job-object");
    c.machine.process_commit = 0;
    private_refusal(l, section_only(kTable, 1), c, "invalid");
    private_refusal(l, section_only(kTable, 1, false), c, "invalid");
    auto unknown = on_card(3, 1);
    unknown.ranks[0].vram_pools_known = false;
    private_refusal(l, unknown, c, "job-object");
    REQUIRE(l.rollback(brt::Caller{1}, a.id, nullptr));
    c.epoch = l.epoch();
    for (auto bad : {brt::Request{}, dense(3, 1), pins(1, 1), pins(1, 0, -1), pins(1, 0, 256),
                     unknown, on_card(3, 1), load_with_section(0, 0)}) {
        bad.private_card_commit = true;
        private_refusal(l, bad, c, "invalid");
    }
    auto incomplete = zero;
    incomplete.ranks[0].vram_committed_known = false;
    private_refusal(l, incomplete, c, "incomplete-request");
    incomplete = zero;
    incomplete.pins_lower_bound = true;
    private_refusal(l, incomplete, c, "incomplete-request");
    const auto old = l.reserve(1, unknown, c, 0);   /* ordinary VMM grant */
    REQUIRE(old.ok);
    private_refusal(l, private_open(), c, "job-object");
    REQUIRE(l.retire(brt::Caller{1}, old.id, nullptr));
    const auto share = l.reserve(1, section_only(kTable, 1), c, 0);
    REQUIRE(share.ok);
    private_refusal(l, private_open(), c, "invalid");
    REQUIRE(l.realize_section(brt::Caller{1}, share.id, kTable, incarnation(l, share.id, kTable), nullptr));
    c.epoch = l.epoch();
    private_refusal(l, private_open(), c, "invalid");
}

TEST(private_job_mixed_owners_use_one_limit_in_either_order) {
    for (bool first_private : {false, true}) {
        brt::Ledger l;
        l.open(1);
        l.open(2);
        auto c = one_card(l.epoch());
        c.pool_backing = brt::PoolBacking::VirtualMemory;
        c.machine.process_commit = 23;
        auto ordinary = on_card(9, 5, 100);
        ordinary.ranks[0].vram_pools = 2;   /* W2 covers only the pools */
        ordinary.ranks[0].pageable = 3;
        ordinary.ranks[0].misc = 2;
        ordinary.ranks[0].pinned = 1;       /* ordinary exposure = 11 */
        const auto tagged = private_open();
        const auto& first = first_private ? tagged : ordinary;
        const auto& next = first_private ? ordinary : tagged;
        c.machine.job_object = hb::Bytes::known(69);
        const auto prior = l.reserve(2, first, c, 0);
        REQUIRE(prior.ok);
        const auto held = line_print(l, prior.id, 0);
        private_refusal(l, next, c, "job-object");
        c.machine.job_object = hb::Bytes::known(70);
        const auto a = l.reserve(1, next, c, 0);
        REQUIRE(a.ok);
        private_refusal(l, pins(1), c, "job-object");
        private_refusal(l, ordinary, c, "job-object");
        c.machine.job_object = hb::Bytes::known(105);
        private_refusal(l, tagged, c, "job-object");   /* second private grant needs 36 */
        c.machine.job_object = hb::Bytes::known(106);
        const auto b = l.reserve(1, tagged, c, 0);
        REQUIRE(b.ok);
        private_refusal(l, pins(1), c, "job-object");
        REQUIRE(l.rollback(brt::Caller{1}, b.id, nullptr));
        CHECK_EQ(l.epoch(), c.epoch + 1);   /* checkpoint and private drop together */
        private_refusal(l, pins(1), c, "stale-capacity");
        c.epoch = l.epoch();
        c.machine.job_object = hb::Bytes::known(70);
        private_refusal(l, pins(1), c, "job-object");
        REQUIRE(l.rollback(brt::Caller{1}, a.id, nullptr));
        CHECK_EQ(line_print(l, prior.id, 0), held);
        REQUIRE(l.retire(brt::Caller{2}, prior.id, nullptr));
        CHECK(l.view().reservations.empty());
    }
}

TEST(private_job_live_capture_rechecks_new_holds_and_stales_on_transfer) {
    Started s;
    const auto a = s.h.open_session(nullptr);
    const auto b = s.h.open_session(nullptr);
    FakeSource src;
    src.machine.process_commit = 23;
    src.machine.job_object = hb::Bytes::known(59);
    src.pool_backing = brt::PoolBacking::VirtualMemory;
    auto one = pins(0);
    one.ranks[0].pageable = 1;
    brt::Admission inner;
    std::string after;
    src.during = [&] {
        inner = s.h.admit_live(a, private_open(), src).admission;
        after = host_ck_print(s.h);
    };
    const auto clash = s.h.admit_live(b, one, src);
    REQUIRE(inner.ok);
    CHECK(clash.captured && !clash.admission.id && clash.admission.code == "job-object");
    CHECK_EQ(host_ck_print(s.h), after);

    src.during = [&] {
        src.machine.process_commit += 4;
        CHECK(s.h.realize(rz(a, inner.id, 0, brt::Kind::Pageable, 4, "store")));
        after = host_ck_print(s.h);
    };
    const auto stale = s.h.admit_live(b, one, src);
    CHECK(stale.captured && !stale.admission.id && stale.admission.code == "stale-capacity");
    CHECK_EQ(host_ck_print(s.h), after);
    CHECK_EQ(s.h.admit_live(b, one, src).admission.code, std::string("job-object"));
    CHECK_EQ(host_ck_print(s.h), after);
    ++src.machine.job_object.v;
    const auto retry = s.h.admit_live(b, one, src).admission;
    REQUIRE(retry.ok);
    CHECK_EQ(retry.id, inner.id + 1);
    REQUIRE(s.h.rollback(brt::Caller{b}, retry.id));

    bool retiring = false;
    REQUIRE(s.h.rollback(brt::Caller{a}, inner.id, nullptr, &retiring));
    REQUIRE(retiring);
    src.machine.job_object = hb::Bytes::known(27);   /* 23 + 4 still live, no holds */
    CHECK_EQ(s.h.admit_live(b, one, src).admission.code, std::string("job-object"));
    src.during = [&] {
        src.machine.process_commit -= 4;   /* drained and freed */
        CHECK(s.h.retire(brt::Caller{a}, inner.id));
        after = host_ck_print(s.h);
    };
    CHECK_EQ(s.h.admit_live(b, one, src).admission.code, std::string("stale-capacity"));
    CHECK_EQ(host_ck_print(s.h), after);
    src.machine.job_object = hb::Bytes::known(23);
    const auto w2 = s.h.admit_live(b, one, src).admission;
    REQUIRE(w2.ok);   /* the last private owner is gone */
    CHECK(s.h.rollback(brt::Caller{b}, w2.id));
}

TEST(private_job_transfer_release_close_and_retire) {
    Started s;
    brt::CardSession engine(s.h);
    const auto other = s.h.open_session(nullptr);
    FakeSource src;
    src.machine.job_object = hb::Bytes::known(59);
    src.machine.process_commit = 23;
    auto req = private_open();
    src.during = [&] { req.private_card_commit = false; };   /* Host owns a copy */
    const auto opened = engine.open(req, src);
    REQUIRE(opened.live.admission.ok);
    const auto g = opened.grant;
    auto one = pins(0);
    one.ranks[0].misc = 1;
    src.pool_backing = brt::PoolBacking::VirtualMemory;
    const auto at_limit = [&] {
        const auto before = host_ck_print(s.h);
        const auto short_one = s.h.admit_live(other, one, src).admission;
        CHECK(!short_one.ok && !short_one.id && short_one.code == "job-object");
        CHECK_EQ(host_ck_print(s.h), before);
        ++src.machine.job_object.v;
        const auto exact = s.h.admit_live(other, one, src).admission;
        REQUIRE(exact.ok && exact.budget.job_object_room == hb::Bytes::known(0));
        CHECK(s.h.rollback(brt::Caller{other}, exact.id));
        --src.machine.job_object.v;
    };
    at_limit();
    src.engine = hb::Bytes::known(4);
    src.machine.process_commit += 4;
    REQUIRE(engine.realize(g, brt::Kind::Pinned, 3, "pin"));
    REQUIRE(engine.reconcile_checkpoint_bound(g, hb::Bytes::known(1), "ck"));
    --src.machine.job_object.v;   /* one unused bound byte */
    at_limit();
    src.machine.process_commit += 7;
    REQUIRE(engine.realize(g, brt::Kind::Pageable, 4, "store"));
    REQUIRE(engine.realize(g, brt::Kind::Misc, 3, "scratch"));
    at_limit();
    src.cards[0].vram_free.v -= 17;
    src.machine.process_commit += 13;
    REQUIRE(engine.realize(g, brt::Kind::VramPools, 13, "ordinary"));
    at_limit();   /* separate physical receipt still pending, job charge now live */
    REQUIRE(engine.realize(g, brt::Kind::VramCommitted, 17, "physical"));
    REQUIRE(engine.realize(g, brt::Kind::VramReserved, 19, "address"));
    at_limit();   /* process 47 + held 3 pageable + 8 misc */
    REQUIRE(engine.release_unused(g, brt::Kind::Pageable, 2, "slack"));
    src.machine.job_object.v -= 2;
    const auto before = host_ck_print(s.h);
    CHECK(!engine.release_unused(g, brt::Kind::Misc, 2, "slack"));
    CHECK(!engine.realize(g, brt::Kind::Pageable, 1, "store"));
    CHECK(!s.h.rollback(brt::Caller{other}, g.id));
    CHECK(!s.h.retire(brt::Caller{other}, g.id));
    CHECK_EQ(host_ck_print(s.h), before);
    REQUIRE(engine.close(g));
    at_limit();   /* Retiring still owns the 9 pending bytes */
    src.machine.process_commit -= 4;
    src.machine.job_object.v -= 4;
    REQUIRE(engine.unback(g, brt::Kind::Pageable, 4, "free"));
    at_limit();   /* no replenishment */
    CHECK(!engine.retire(g, {true, false}));
    src.machine.process_commit = 23;
    src.engine = hb::Bytes::known(0);
    src.cards[0].vram_free.v += 17;
    REQUIRE(engine.retire(g, {true, true}));
    CHECK(s.h.view()->reservations.empty());
    src.machine.job_object = hb::Bytes::known(59);
    const auto again = engine.open(private_open(), src);
    REQUIRE(again.live.admission.ok && again.grant.id != g.id);
    CHECK(engine.rollback(again.grant, true) == brt::CardSession::Rollback::Released);
}

TEST(private_job_checked_cross_kind_sums_and_cleanup_during_capture) {
    brt::Ledger l;
    l.open(1);
    auto c = one_card(l.epoch());
    c.machine.process_commit = 0;
    c.machine.job_object = hb::Bytes::known(INT64_MAX);
    auto huge = pins(0);
    huge.private_card_commit = true;
    huge.ranks[0].pageable = INT64_MAX;
    huge.ranks[0].misc = 1;
    private_refusal(l, huge, c, "overflow");
    huge.ranks[0].misc = 0;
    huge.ranks[0].pinned = 1;
    private_refusal(l, huge, c, "overflow");
    c.machine.process_commit = INT64_MAX - 35;
    private_refusal(l, private_open(), c, "overflow");
    --c.machine.process_commit;
    const auto grant = l.reserve(1, private_open(), c, 0);
    REQUIRE(grant.ok);
    c.machine.process_commit = 0;
    auto gpu = on_card(3, INT64_MAX);
    private_refusal(l, gpu, c, "overflow");
    REQUIRE(l.retire(brt::Caller{1}, grant.id, nullptr));

    /* No checkpoint or other receipt to invalidate this capture. */
    auto tagged = pins(0);
    tagged.private_card_commit = true;
    tagged.ranks[0].misc = 1;
    for (bool rollback : {false, true}) {
        c.epoch = l.epoch();
        const auto a = l.reserve(1, tagged, c, 0);
        REQUIRE(a.ok);
        if (rollback) {
            REQUIRE(l.rollback(brt::Caller{1}, a.id, nullptr));
        } else {
            REQUIRE(l.retire(brt::Caller{1}, a.id, nullptr));
        }
        private_refusal(l, pins(1), c, "stale-capacity");
        CHECK_EQ(l.epoch(), c.epoch + 1);
    }
}

/* One CardSession per engine. All bytes below are synthetic, including the live
 * readings after an allocation or free. */
static_assert(!std::is_copy_constructible_v<brt::CardSession>);
static_assert(!std::is_move_constructible_v<brt::CardSession>);

TEST(card_backing_split_physical_pins_and_verified_free) {
    Started s;
    FakeSource src;
    brt::CardSession owner(s.h);
    const auto g = owner.open(link_tagged(), src).grant;
    REQUIRE(g.id);
    brt::CardBacking b;
    CHECK(!b.post(owner, g, 1, 1, 12, 10, 3));
    REQUIRE(b.post(owner, g, 100, 200, 32, 10, 3));
    CHECK_EQ(b.posted(), 3u);
    const auto v = s.h.view();
    const auto& line = v->reservations.front().lines.front();
    CHECK_EQ(line.realized[static_cast<unsigned>(brt::Kind::Pinned)], 19);
    CHECK_EQ(line.realized[static_cast<unsigned>(brt::Kind::VramCommitted)], 300);
    CHECK(!b.post(owner, g, 1, 1, 4, 0, 0));
    CHECK(!b.release(owner, g, {true, false}));
    CHECK(!b.release(owner, g, {false, true}));
    REQUIRE(b.release(owner, g, {true, true}));
    CHECK(!b.release(owner, g, {true, true}));
    REQUIRE(owner.close(g) && owner.retire(g, {true, true}));
}

TEST(card_backing_private_job_tracks_only_ordinary_device_commit) {
    Started s;
    FakeSource src;
    brt::CardSession owner(s.h);
    auto req = link_tagged();
    req.private_card_commit = true;
    req.ranks.front().vram_pools_known = true;
    req.ranks.front().vram_pools = 1024;
    const auto g = owner.open(req, src).grant;
    REQUIRE(g.id);
    brt::CardBacking b;
    REQUIRE(b.post(owner, g, 100, 200, 32, 10, 3, true));
    CHECK_EQ(b.posted(), 4u);
    const auto v = s.h.view();
    const auto& l = v->reservations.front().lines.front();
    CHECK_EQ(l.realized[static_cast<unsigned>(brt::Kind::VramPools)], 100);
    CHECK_EQ(l.realized[static_cast<unsigned>(brt::Kind::VramCommitted)], 300);
    CHECK(!b.release(owner, g, {true, false}));
    REQUIRE(b.release(owner, g, {true, true}));
    CHECK_EQ(b.freed(), 4u);
    REQUIRE(owner.close(g) && owner.retire(g, {true, true}));
}

TEST(card_backing_partial_rejection_keeps_ordinary_until_cleanup) {
    Started s;
    FakeSource src;
    brt::CardSession owner(s.h);
    const auto req = link_tagged();
    const auto g = owner.open(req, src).grant;
    REQUIRE(g.id);
    brt::CardBacking b;
    CHECK(!b.post(owner, g, 1, req.ranks.front().vram_committed, 0, 0, 0));
    CHECK_EQ(b.posted(), 1u);
    auto stale = g;
    ++stale.generation;
    CHECK(!b.release(owner, stale, {true, true}));
    REQUIRE(b.release(owner, g, {true, true}));
    CHECK_EQ(b.freed(), 1u);
    REQUIRE(owner.close(g) && owner.retire(g, {true, true}));
}

TEST(card_session_provision_cancel_capture_and_retire) {
    Started s;
    FakeSource src;
    brt::CardSession owner(s.h);
    const auto first = owner.provision();
    REQUIRE(first && !owner.provision());
    REQUIRE(owner.cancel_provision());
    CHECK(!owner.cancel_provision());
    const auto second = owner.provision();
    REQUIRE(second && second != first);
    const auto live = owner.open(link_tagged(), src);
    REQUIRE(live.live.admission.ok && live.grant.session == second);
    CHECK(!owner.provision() && !owner.cancel_provision());
    REQUIRE(owner.close(live.grant));
    REQUIRE(owner.retire(live.grant, {true, true}));
    CHECK(!s.h.open_sessions() && s.h.view()->reservations.empty());
}

TEST(card_session_one_live_grant_reconcile_close_and_confirmed_retirement) {
    Started s;
    FakeSource src;
    brt::CardSession engine(s.h);
    const auto request = link_tagged();
    src.during = [&] { CHECK(!engine.open(request, src).live.admission.ok); };
    const auto opened = engine.open(request, src);
    REQUIRE(opened.live.admission.ok && opened.live.captured);
    const auto g = opened.grant;
    REQUIRE(g.session && g.id == opened.live.admission.id && g.generation == opened.live.admission.generation);
    CHECK(engine.accepting(g));
    CHECK(!engine.open(request, src).live.admission.ok);
    CHECK_EQ(src.reads(), 4);
    REQUIRE(src.asks.size() == 1 && src.asks[0].cards == std::vector<int>{3});
    CHECK_EQ(s.h.open_sessions(), std::size_t{1});
    CHECK_EQ(s.h.view()->totals.pins(), kLinkPool + kLinkBound);

    auto stale = g;
    ++stale.generation;
    const auto before = host_ck_print(s.h);
    CHECK(!engine.realize(stale, brt::Kind::Pinned, kLinkPool, "pool"));
    CHECK(!engine.reconcile_checkpoint_bound(stale, hb::Bytes::known(0), "store"));
    auto wrong = g;
    ++wrong.id;
    CHECK(!engine.close(wrong));
    wrong = g;
    ++wrong.session;
    CHECK(!engine.release_unused(wrong, brt::Kind::Pageable, kLinkRelay, "relay"));
    CHECK(!engine.reconcile_checkpoint_bound(g, hb::Bytes{}, "store"));
    CHECK(!engine.retire(g, {true, true}));
    CHECK_EQ(host_ck_print(s.h), before);

    chain_device_shows(src, kLinkPool, 0);
    REQUIRE(engine.realize(g, brt::Kind::Pinned, kLinkPool, "pool"));
    CHECK(!engine.realize(g, brt::Kind::Pinned, 1, "another"));   /* tagged pins only */
    chain_device_shows(src, kLinkPool + kLinkOpened, 0);
    REQUIRE(engine.reconcile_checkpoint_bound(g, hb::Bytes::known(kLinkOpened), "store"));
    CHECK(!engine.reconcile_checkpoint_bound(g, hb::Bytes::known(0), "other"));
    CHECK(engine.release_unused(g, brt::Kind::Pageable, kLinkRelay, "relay"));
    CHECK(!engine.release_unused(g, brt::Kind::Pageable, kLinkRelay, "relay"));
    REQUIRE(engine.close(g));
    CHECK(!engine.accepting(g));
    const auto closing = host_ck_print(s.h);
    CHECK(!engine.close(g));
    CHECK(!engine.realize(g, brt::Kind::Pageable, kLinkStore, "late"));
    CHECK(!engine.retire(g, {false, true}));
    CHECK(!engine.retire(g, {true, false}));
    CHECK_EQ(host_ck_print(s.h), closing);
    const auto v = s.h.view();
    const auto* line = line_of(*v, g.id, 0);
    REQUIRE(line);
    CHECK_EQ(line->realized[kPinned], kLinkPool + kLinkOpened);
    CHECK_EQ(line->released[kPinned], kLinkBound - kLinkOpened);
    CHECK_EQ(line->held[kPageable], kLinkStore);
    CHECK_EQ(v->totals.pins(), std::int64_t{0});
    chain_device_shows(src, 0, 0);   /* drained, store then pool freed */
    REQUIRE(engine.retire(g, {true, true}));
    CHECK(!engine.retire(g, {true, true}));
    CHECK(s.h.view()->reservations.empty());
    CHECK(state_of(*s.h.view(), g.session) == brt::SessionState::Closed);
}

TEST(card_session_rejects_shape_before_open_and_preserves_live_refusals) {
    Started s;
    FakeSource src;
    brt::CardSession engine(s.h);
    const auto epoch = s.h.live_epoch();
    const auto before = fingerprint(s.h);
    for (const auto& bad : {brt::Request{}, dense(3, GiB), pins(1, 1), pins(1, 0, -1), pins(1, 0, 256)})
        CHECK_EQ(engine.open(bad, src).live.admission.code, std::string("invalid"));
    CHECK_EQ(fingerprint(s.h), before);
    auto req = load(GiB);
    req.pins_lower_bound = true;
    CHECK_EQ(engine.open(req, src).live.admission.code, std::string("incomplete-request"));
    CHECK_EQ(src.reads(), 0);
    req.pins_lower_bound = false;
    src.fail = "pins";
    const auto failed = engine.open(req, src);
    CHECK_EQ(failed.live.admission.code, std::string("capture-failed"));
    CHECK_EQ(failed.live.reading, std::string("pins"));
    CHECK_EQ(src.reads(), 2);
    src.fail.clear();
    src.cards[0].vram_free = hb::Bytes::known(GiB - 1);
    const auto short_card = engine.open(req, src);
    CHECK_EQ(short_card.live.admission.code, std::string("vram"));
    CHECK(short_card.live.captured && !short_card.grant.session && !short_card.live.admission.id);
    CHECK_EQ(src.reads(), 6);
    hb::Policy strict;
    strict.floor = 100 * GiB;
    CHECK_EQ(engine.open(pins(GiB), src, 0, strict).live.admission.code, std::string("host-floor"));
    CHECK_EQ(s.h.open_sessions(), std::size_t{0});
    CHECK(s.h.view()->reservations.empty());
    CHECK_EQ(s.h.live_epoch(), epoch);
}

TEST(card_session_stale_capture_requires_explicit_retry_and_foreign_grants_do_nothing) {
    Started s;
    FakeSource src;
    brt::CardSession a(s.h), b(s.h);
    const auto first = a.open(load(GiB, GiB), src);
    REQUIRE(first.live.admission.ok);
    const auto g = first.grant;
    src.during = [&] {
        chain_device_shows(src, GiB, 0);
        CHECK(a.realize(g, brt::Kind::Pinned, GiB, "pool"));
    };
    const auto stale = b.open(load(GiB), src);
    CHECK_EQ(stale.live.admission.code, std::string("stale-capacity"));
    CHECK_EQ(src.asks.size(), std::size_t{2});
    CHECK_EQ(s.h.open_sessions(), std::size_t{1});
    const auto retry = b.open(load(GiB), src, g.generation);
    REQUIRE(retry.live.admission.ok && retry.live.admission.revalidated);
    CHECK(retry.live.ticket.id > stale.live.ticket.id);
    const auto before = fingerprint(s.h);
    CHECK(!b.realize(g, brt::Kind::VramCommitted, GiB, "wrong-owner"));
    CHECK(!b.unback(g, brt::Kind::Pinned, GiB, "wrong-free"));
    CHECK(!b.close(g));
    CHECK(b.rollback(g, true) == brt::CardSession::Rollback::Refused);
    CHECK(!b.retire(g, {true, true}));
    for (const bool initial : {false, true}) {
        bool needs_retire = initial;
        CHECK(!s.h.rollback(brt::Caller{retry.grant.session}, g.id, nullptr, &needs_retire));
        CHECK_EQ(needs_retire, initial);
    }
    CHECK_EQ(fingerprint(s.h), before);
    REQUIRE(b.rollback(retry.grant, true) == brt::CardSession::Rollback::Released);
    CHECK_EQ(s.h.view()->reservations.size(), std::size_t{1});
    REQUIRE(a.close(g));
    chain_device_shows(src, 0, 0);
    CHECK(a.retire(g, {true, true}));
    CHECK(s.h.view()->reservations.empty());
}

TEST(card_session_partial_start_keeps_real_bytes_until_free_then_same_budget_retry) {
    Started s;
    FakeSource src;
    brt::CardSession engine(s.h), other(s.h);
    const auto req = moe(3, kChainPool, kChainStore, kChainVram);
    const auto first = engine.open(req, src);
    REQUIRE(first.live.admission.ok);
    const auto g = first.grant;
    const auto initial = s.h.view()->totals.held;
    /* The fake allocator stops after the first chunk, before the second receipt. */
    const auto allocate = [&](std::int64_t bytes, const char* event) {
        if (bytes > kChainPool0 - src.engine.v) return false;
        chain_device_shows(src, src.engine.v + bytes, 0);
        return engine.realize(g, brt::Kind::Pinned, bytes, event);
    };
    REQUIRE(allocate(kChainPool0, "pool-0"));
    REQUIRE(!allocate(kChainPool1, "pool-1"));
    const auto fault = fingerprint(s.h);
    CHECK(engine.rollback(g, false) == brt::CardSession::Rollback::Refused);
    CHECK_EQ(fingerprint(s.h), fault);
    REQUIRE(engine.rollback(g, true) == brt::CardSession::Rollback::NeedsRetire);
    CHECK(engine.rollback(g, true) == brt::CardSession::Rollback::Refused);
    CHECK(!engine.accepting(g));
    CHECK(!engine.open(req, src).live.admission.ok);
    CHECK_EQ(src.asks.size(), std::size_t{1});
    const auto v = s.h.view();
    CHECK(state_of(*v, g.session) == brt::SessionState::Retiring);
    const auto* line = line_of(*v, g.id, 0);
    REQUIRE(line);
    for (auto held : line->held) CHECK_EQ(held, std::int64_t{0});
    CHECK_EQ(line->realized[kPinned], kChainPool0);
    CHECK_EQ(other.open(req, src).live.admission.code, std::string("proc-cap"));
    const auto edge = other.open(pins(31 * GiB - kChainPool0), src);
    REQUIRE(edge.live.admission.ok);   /* surviving charge counted exactly once */
    REQUIRE(other.rollback(edge.grant, true) == brt::CardSession::Rollback::Released);
    CHECK(!engine.retire(g, {true, false}));

    chain_device_shows(src, 0, 0);   /* last reader left, pool-0 freed */
    REQUIRE(engine.unback(g, brt::Kind::Pinned, kChainPool0, "free-0"));
    CHECK(!engine.unback(g, brt::Kind::Pinned, kChainPool0, "free-0"));
    REQUIRE(engine.retire(g, {true, true}));
    const auto retry = engine.open(req, src);
    REQUIRE(retry.live.admission.ok);
    CHECK(retry.live.ticket.id > first.live.ticket.id);
    CHECK(retry.grant.session != g.session && retry.grant.id != g.id && retry.grant.generation != g.generation);
    CHECK(s.h.view()->totals.held == initial);
    const auto fresh = fingerprint(s.h);
    CHECK(!engine.realize(g, brt::Kind::Pinned, kChainPool0, "pool-0"));
    CHECK(!engine.close(g));
    CHECK_EQ(fingerprint(s.h), fresh);
    REQUIRE(engine.rollback(retry.grant, true) == brt::CardSession::Rollback::Released);
    CHECK(s.h.view()->reservations.empty());
    CHECK_EQ(s.h.open_sessions(), std::size_t{0});
}

TEST(card_session_stop_during_capture_or_with_live_backing) {
    {
        Started s;
        FakeSource src;
        brt::CardSession engine(s.h);
        src.during = [&] { CHECK(s.h.stop()); };
        const auto result = engine.open(load(GiB), src);
        CHECK_EQ(result.live.admission.code, std::string("not-running"));
        CHECK(!result.grant.session && s.h.view()->reservations.empty());
        CHECK_EQ(s.h.open_sessions(), std::size_t{0});
        CHECK_EQ(engine.open(load(GiB), src).live.admission.code, std::string("not-running"));
        CHECK_EQ(src.asks.size(), std::size_t{1});
    }
    Started s;
    FakeSource src;
    brt::CardSession engine(s.h);
    const auto opened = engine.open(link_tagged(), src);
    REQUIRE(opened.live.admission.ok);
    const auto g = opened.grant;
    chain_device_shows(src, kLinkPool, 0);
    REQUIRE(engine.realize(g, brt::Kind::Pinned, kLinkPool, "pool"));
    REQUIRE(s.h.stop());
    const auto stopped = host_ck_print(s.h);
    CHECK(!engine.accepting(g));
    CHECK(engine.rollback(g, true) == brt::CardSession::Rollback::Refused);
    CHECK(!engine.reconcile_checkpoint_bound(g, hb::Bytes::known(0), "store"));
    REQUIRE(engine.close(g));   /* acknowledge Host's stop, which already closed admission */
    CHECK(!engine.retire(g, {false, false}));
    CHECK_EQ(host_ck_print(s.h), stopped);
    CHECK_EQ(s.h.abandoned_sessions(), std::size_t{1});
    CHECK_EQ(s.h.view()->totals.pins(), kLinkBound);
    chain_device_shows(src, 0, 0);   /* late confirmation only */
    REQUIRE(engine.unback(g, brt::Kind::Pinned, kLinkPool, "free"));
    REQUIRE(engine.retire(g, {true, true}));
    CHECK_EQ(s.h.abandoned_sessions(), std::size_t{0});
    CHECK(s.h.view()->reservations.empty());
}

TEST(card_session_scope_exit_only_closes_and_keeps_the_owner_record) {
    Started s;
    FakeSource src;
    brt::CardSession::Grant g;
    {
        brt::CardSession engine(s.h);
        const auto opened = engine.open(load_with_section(GiB, GiB), src);
        REQUIRE(opened.live.admission.ok);
        g = opened.grant;
        const auto inc = incarnation(*s.h.view(), g.id, kMb);
        REQUIRE(inc != 0);
        CHECK(!engine.realize_section(g, kMb, inc + 1));
        chain_device_shows(src, GiB, 0);
        REQUIRE(engine.realize_section(g, kMb, inc));
        chain_device_shows(src, 2 * GiB, 0);
        REQUIRE(engine.realize(g, brt::Kind::Pinned, GiB, "pool"));
    }
    const auto v = s.h.view();
    CHECK(state_of(*v, g.session) == brt::SessionState::Retiring);
    const auto* line = line_of(*v, g.id, 0);
    REQUIRE(line);
    CHECK_EQ(line->held[kVram], GiB);
    CHECK_EQ(line->realized[kPinned], GiB);
    REQUIRE(v->sections.size() == 1 && v->sections[0].mapped == 1);
    /* Recovery by the same owner after drain. Drop the mapped reference before unmap. */
    chain_device_shows(src, GiB, 0);
    REQUIRE(s.h.retire(brt::Caller{g.session}, g.id));
    chain_device_shows(src, 0, 0);
    CHECK(s.h.view()->sections.empty() && s.h.view()->reservations.empty());
}

TEST(card_session_history_bounds_denials_retirements_and_both_rollbacks) {
    Started s;
    brt::CardSession engine(s.h);
    using Rollback = brt::CardSession::Rollback;
    const auto start = s.h.view();
    brt::CardSession::Grant expired;
    brt::SessionId issued = 0;
    brt::ReservationId granted = 0;
    std::size_t capacity = 0;
    const auto check_closed = [&] {
        const auto v = s.h.view();
        const auto storage = brt::HostTestAccess::session_storage(s.h);
        const auto kept = issued < brt::kClosedSessionWindow ? issued : brt::kClosedSessionWindow;
        REQUIRE_EQ(v->sessions.size(), kept);
        CHECK_EQ(v->discarded_sessions, issued - kept);
        CHECK_EQ(storage.rows, kept);
        CHECK_EQ(storage.closed_id_capacity, std::size_t{0});
        if (issued == brt::kClosedSessionWindow + 1) capacity = storage.capacity;
        if (issued > brt::kClosedSessionWindow) CHECK_EQ(storage.capacity, capacity);
        auto expected = issued - kept;
        for (const auto& row : v->sessions) {
            CHECK(row.state == brt::SessionState::Closed && row.reservations.empty());
            CHECK_EQ(row.id, ++expected);
            CHECK_EQ(row.id, row.closed_order);
        }
        CHECK(v->reservations.empty() && v->sections.empty() && v->loans.empty());
        CHECK(v->totals.held == brt::Totals{}.held);
        CHECK_EQ(s.h.open_sessions(), std::size_t{0});
    };
    for (std::size_t i = 0; i <= brt::kClosedSessionWindow; ++i) {
        const auto before = s.h.view();
        for (const std::string code : {"incomplete-request", "capture-failed", "vram", "host-floor"}) {
            FakeSource src;
            auto req = load(GiB, GiB);
            if (code == "incomplete-request") req.pins_lower_bound = true;
            if (code == "capture-failed") src.fail = "pins";
            if (code == "vram") src.cards[0].vram_free = hb::Bytes::known(GiB - 1);
            if (code == "host-floor") src.machine.ram_avail = hb::Bytes::known(7 * GiB - 1);
            const auto denied = engine.open(req, src);
            REQUIRE_EQ(denied.live.admission.code, code);
            CHECK(!denied.grant.session && !denied.live.admission.id);
            ++issued;
            check_closed();
        }
        CHECK_EQ(s.h.live_epoch(), before->epoch);
        CHECK_EQ(s.h.view()->generation, before->generation + 4);

        enum class End { Close, EmptyRollback, PartialRollback };
        for (const auto end : {End::Close, End::EmptyRollback, End::PartialRollback}) {
            FakeSource src;
            const auto opened = engine.open(load(GiB, GiB), src);
            REQUIRE(opened.live.admission.ok);
            const auto g = opened.grant;
            REQUIRE_EQ(g.session, ++issued);
            REQUIRE_EQ(g.id, ++granted);
            if (end == End::EmptyRollback) {
                REQUIRE(engine.rollback(g, true) == Rollback::Released);
            } else {
                if (expired.session && i == brt::kClosedSessionWindow) {
                    const auto unchanged = fingerprint(s.h);
                    CHECK(!engine.realize(expired, brt::Kind::Pinned, GiB, "pool"));
                    CHECK(!engine.unback(expired, brt::Kind::Pinned, GiB, "free"));
                    CHECK(!engine.close(expired));
                    CHECK(engine.rollback(expired, true) == Rollback::Refused);
                    CHECK(!engine.retire(expired, {true, true}));
                    CHECK_EQ(fingerprint(s.h), unchanged);
                }
                chain_device_shows(src, GiB, 0);
                REQUIRE(engine.realize(g, brt::Kind::Pinned, GiB, "pool"));
                if (!expired.session) expired = g;
                if (end == End::Close) REQUIRE(engine.close(g));
                else REQUIRE(engine.rollback(g, true) == Rollback::NeedsRetire);
                CHECK(state_of(*s.h.view(), g.session) == brt::SessionState::Retiring);
                chain_device_shows(src, 0, 0);
                REQUIRE(engine.unback(g, brt::Kind::Pinned, GiB, "free"));
                REQUIRE(engine.retire(g, {true, true}));
            }
            check_closed();
        }
        CHECK_EQ(s.h.live_epoch(), before->epoch + 2);
    }
    CHECK_EQ(start->discarded_sessions, std::uint64_t{0});
    CHECK(start->sessions.empty());
    const auto final_view = s.h.view();
    REQUIRE(!final_view->sessions.empty());
    CHECK(expired.session < final_view->sessions.front().id);
}

TEST(host_history_keeps_unsettled_sessions_and_snapshots_through_stop_and_late_cleanup) {
    Started s;
    const auto expired = s.h.open_session(nullptr);
    REQUIRE(s.h.close_session(expired));
    const auto owner = s.h.open_session(nullptr);
    const auto closing = s.h.open_session(nullptr);
    const auto borrower = s.h.open_session(nullptr);
    const auto empty = s.h.open_session(nullptr);
    const auto a = brt::HostTestAccess::reserve(s.h, owner, load(2 * GiB, GiB), s.cap());
    const auto b = brt::HostTestAccess::reserve(s.h, closing, pins(GiB), s.cap());
    REQUIRE(a.ok && b.ok);
    REQUIRE(s.h.realize(rz(owner, a.id, 0, brt::Kind::VramCommitted, 2 * GiB, "kv")));
    const auto loan = s.h.lend(kv_loan(owner, a.id, borrower, GiB));
    REQUIRE(loan.ok);
    REQUIRE(s.h.close_session(closing));
    REQUIRE(s.h.close_session(borrower));   /* no reservation ids, still reading */
    const auto old = s.h.view();
    const auto saved = fingerprint(*old);

    /* Lose the captured session itself while the lock is released. The final reserve
     * must still see Closed and cannot hold a pointer into the old row array. */
    const auto capturing = s.h.open_session(nullptr);
    FakeSource src;
    chain_device_shows(src, 0, 2 * GiB);
    src.during = [&] {
        CHECK(s.h.close_session(capturing));
        for (std::size_t i = 0; i < brt::kClosedSessionWindow; ++i)
            CHECK(s.h.close_session(s.h.open_session(nullptr)));
    };
    const auto lost = s.h.admit_live(capturing, pins(1), src);
    CHECK(lost.captured && lost.admission.code == "session-closed");
    const auto v = s.h.view();
    REQUIRE_EQ(v->sessions.size(), brt::kClosedSessionWindow + 4);
    CHECK_EQ(v->discarded_sessions, std::uint64_t{2});
    CHECK_EQ(v->epoch, old->epoch);
    CHECK_EQ(v->sessions.front().id, owner);
    CHECK_EQ(v->sessions[4].id, capturing + 1);
    CHECK(state_of(*v, owner) == brt::SessionState::Open);
    CHECK(state_of(*v, empty) == brt::SessionState::Open);
    CHECK(state_of(*v, closing) == brt::SessionState::Retiring);
    CHECK(state_of(*v, borrower) == brt::SessionState::Retiring);
    CHECK_EQ(v->totals.pins(), 2 * GiB);
    CHECK_EQ(v->totals.lent[kVram], GiB);
    CHECK_EQ(v->reservations.size(), std::size_t{2});
    const auto recent = v->sessions.back().id;
    const auto inputs = one_rank(4 * GiB, 2 * GiB, 10 * GiB);
    for (const auto id : {expired, capturing, recent, brt::SessionId{0}, recent + 1}) {
        const std::string code = id && id <= recent ? "session-closed" : "unknown-session";
        FakeSource unused;
        CHECK_EQ(s.h.plan(id, pins(1), s.cap()).code, code);
        CHECK_EQ(s.h.dry_plan(id, inputs, s.cap()).code, code);
        CHECK_EQ(s.h.admit_live(id, pins(1), unused).admission.code, code);
        CHECK_EQ(unused.reads(), 0);
        CHECK_EQ(brt::HostTestAccess::reserve(s.h, id, pins(1), s.cap()).code, code);
        CHECK_EQ(s.h.lend(kv_loan(owner, a.id, id, 1)).code, code);
        std::string why;
        CHECK(!s.h.close_session(id, &why));
        CHECK_EQ(why.find("(closed)") != std::string::npos, code == "session-closed");
    }
    CHECK_EQ(fingerprint(s.h), fingerprint(*v));

    std::size_t abandoned = 0;
    REQUIRE(s.h.stop(&abandoned));
    CHECK_EQ(abandoned, std::size_t{3});
    const auto stopped = s.h.view();
    REQUIRE_EQ(stopped->loans.size(), std::size_t{1});
    CHECK_EQ(stopped->discarded_sessions, std::uint64_t{3});
    CHECK(state_of(*stopped, empty) == brt::SessionState::Closed);
    for (const auto id : {owner, closing, borrower})
        CHECK(state_of(*stopped, id) == brt::SessionState::Abandoned);
    CHECK(!s.h.retire(brt::Caller{owner}, a.id));
    REQUIRE(s.h.retire(brt::Caller{closing}, b.id));
    CHECK_EQ(s.h.abandoned_sessions(), std::size_t{2});
    const auto fence = stopped->loans.front().fence;
    CHECK(!s.h.complete_recall(brt::Caller{borrower}, loan.id, loan.fence, GiB));
    REQUIRE(s.h.complete_recall(brt::Caller{borrower}, loan.id, fence, GiB));
    CHECK(!s.h.complete_recall(brt::Caller{borrower}, loan.id, fence, GiB));
    CHECK_EQ(s.h.abandoned_sessions(), std::size_t{1});
    CHECK(state_of(*s.h.view(), borrower) == brt::SessionState::Closed);
    REQUIRE(s.h.retire(brt::Caller{owner}, a.id));
    const auto done = s.h.view();
    CHECK_EQ(s.h.abandoned_sessions(), std::size_t{0});
    CHECK_EQ(done->sessions.size(), brt::kClosedSessionWindow);
    CHECK_EQ(done->discarded_sessions, std::uint64_t{6});
    for (const auto id : {owner, closing, borrower, empty})
        CHECK(state_of(*done, id) == brt::SessionState::Closed);
    CHECK(done->reservations.empty() && done->loans.empty() && done->totals.held == brt::Totals{}.held);
    CHECK_EQ(brt::HostTestAccess::session_storage(s.h).closed_id_capacity, std::size_t{0});
    CHECK_EQ(fingerprint(*old), saved);
    CHECK(state_of(*old, expired) == brt::SessionState::Closed);
    CHECK_EQ(stopped->loans.front().bytes, GiB);
}

TEST(host_history_stop_closes_a_batch_and_session_ids_never_wrap) {
    Started s;
    for (std::size_t i = 0; i < brt::kClosedSessionWindow + 3; ++i) {
        const auto id = s.h.open_session(nullptr);
        REQUIRE_EQ(id, i + 1);
        const auto a = brt::HostTestAccess::reserve(s.h, id, pins(1), s.cap());
        REQUIRE(a.ok && s.h.retire(brt::Caller{id}, a.id));   /* still Open with spare id storage */
    }
    const auto old = s.h.view();
    REQUIRE_EQ(old->sessions.size(), brt::kClosedSessionWindow + 3);
    REQUIRE(s.h.stop());
    const auto v = s.h.view();
    REQUIRE_EQ(v->sessions.size(), brt::kClosedSessionWindow);
    CHECK_EQ(v->discarded_sessions, std::uint64_t{3});
    CHECK_EQ(v->generation, old->generation + 1);
    CHECK_EQ(v->epoch, old->epoch);
    CHECK_EQ(v->sessions.front().id, brt::SessionId{4});
    CHECK_EQ(brt::HostTestAccess::session_storage(s.h).closed_id_capacity, std::size_t{0});
    CHECK(state_of(*old, 1) == brt::SessionState::Open);

    Started last;
    brt::HostTestAccess::seed_last_available_session(last.h);
    const auto id = last.h.open_session(nullptr);
    REQUIRE_EQ(id, UINT64_MAX);
    REQUIRE(last.h.close_session(id));
    const auto before = fingerprint(last.h);
    std::string why;
    CHECK_EQ(last.h.open_session(&why), brt::SessionId{0});
    CHECK(!why.empty());
    brt::CardSession engine(last.h);
    FakeSource src;
    CHECK_EQ(engine.open(pins(1), src).live.admission.code, std::string("overflow"));
    CHECK_EQ(src.reads(), 0);
    CHECK_EQ(last.h.plan(0, pins(1), last.cap()).code, std::string("unknown-session"));
    CHECK_EQ(last.h.plan(id, pins(1), last.cap()).code, std::string("session-closed"));
    CHECK_EQ(fingerprint(last.h), before);
}

TEST(ledger_history_sparse_ids_keep_exact_membership) {
    brt::Ledger l;
    l.open(1000);
    for (std::size_t i = 0; i <= brt::kClosedSessionWindow; ++i) {
        const brt::SessionId id = 7 + 2 * i;
        l.open(id);
        REQUIRE(l.close(id, nullptr));
    }
    const auto c = one_card(l.epoch());
    const auto a = l.reserve(1000, load(GiB), c, 0);
    REQUIRE(a.ok && l.realize(rz(1000, a.id, 0, brt::Kind::VramCommitted, GiB, "kv"), nullptr));
    CHECK_EQ(l.view().discarded_sessions, std::uint64_t{0});
    CHECK_EQ(l.view().sessions.size(), brt::kClosedSessionWindow + 2);
    CHECK(l.has_session(7) && !l.has_session(8));
    for (const brt::SessionId id : {7, 8}) {
        const std::string code = id == 7 ? "session-closed" : "unknown-session";
        CHECK_EQ(l.plan(id, pins(1), one_card(l.epoch())).code, code);
        CHECK_EQ(l.reserve(id, pins(1), one_card(l.epoch()), 0).code, code);
        CHECK_EQ(l.lend(kv_loan(1000, a.id, id, 1)).code, code);
    }
}

TEST(host_rollback_reports_only_the_remaining_retirement_obligation) {
    enum class Setup { Mapped, Address, Unbacked };
    for (const auto setup : {Setup::Mapped, Setup::Address, Setup::Unbacked}) {
        for (const bool initial : {false, true}) {
            Started s;
            const auto id = s.h.open_session(nullptr);
            const auto by = brt::Caller{id};
            const auto req = setup == Setup::Mapped ? load_with_section(0, 0) :
                             setup == Setup::Address ? on_card(3, 0, GiB) : load(GiB);
            const auto a = brt::HostTestAccess::reserve(s.h, id, req, s.cap());
            REQUIRE(a.ok);
            if (setup == Setup::Mapped) {
                const auto inc = incarnation(*s.h.view(), a.id, kMb);
                REQUIRE(s.h.realize_section(by, a.id, kMb, inc));
            } else if (setup == Setup::Address) {
                REQUIRE(s.h.realize(rz(id, a.id, 0, brt::Kind::VramReserved, GiB, "range")));
            } else {
                REQUIRE(s.h.realize(rz(id, a.id, 0, brt::Kind::VramCommitted, GiB, "kv")));
                REQUIRE(s.h.unback(ub(id, a.id, 0, brt::Kind::VramCommitted, GiB, "free")));
            }
            bool needs_retire = initial;
            REQUIRE(s.h.rollback(by, a.id, nullptr, &needs_retire));
            CHECK_EQ(needs_retire, setup != Setup::Unbacked);
            CHECK_EQ(s.h.view()->reservations.empty(), !needs_retire);
            REQUIRE(s.h.close_session(id));
            CHECK_EQ(s.h.retire(by, a.id), needs_retire);
            CHECK(state_of(*s.h.view(), id) == brt::SessionState::Closed);
            CHECK(s.h.view()->sections.empty() && s.h.view()->reservations.empty());
        }
    }
}

#if defined(_WIN32)
/* W3 uses the real Host, CardSession, conversion and pre-pin/open/cleanup
 * boundaries. Only the readings, KV probe and RAM storage are synthetic. */
struct StoreProbe {
    std::int64_t slot = 160825344;
    std::vector<rad::KVGroupPlan> groups;
    std::int64_t checkpoint_bytes() const { return slot; }
    bool drafter_window_snapshot() const { return !groups.empty(); }
    const auto& plans() const { return groups; }
};

struct StoreRam {
    FakeSource& src;
    int calls = 0, status = RAD_OK;
    std::int64_t stride = 0, slots = 0, bytes = 0, pins = 0;
    bool disk = false;
    std::function<void()> during;

    explicit StoreRam(FakeSource& source) : src(source) {}
    bool enabled() const { return bytes != 0; }
    bool disk_mode() const { return disk; }
    auto slot_bytes() const { return stride; }
    auto stride_bytes() const { return stride; }
    auto capacity() const { return slots; }
    auto cap_bytes() const { return bytes; }
    auto pinned_bytes() const { return pins; }
    int open(std::int64_t slot, std::int64_t cap) {
        ++calls;
        stride = slot;
        slots = cap / slot;
        bytes = pins = cap;
        chain_device_shows(src, pins, 0);
        if (during) during();
        return status;
    }
    void close() {
        stride = slots = bytes = pins = 0;
        disk = false;
        chain_device_shows(src, 0, 0);
    }
};

struct StoreCase {
    Started s;
    FakeSource src;
    brt::CardSession owner{s.h};
    StoreRam ram{src};
    StoreProbe kv;
    rad::Config cfg;
    brt::CardBase base;
    brt::CardSession::Grant g;

    explicit StoreCase(int requested = -1) {
        cfg.max_ctx = 32768;
        cfg.max_seqs = 5;
        cfg.n_spec = 0;
        cfg.checkpoint_slots = requested;
        if (requested > 0) {
            if (requested != 4) throw std::runtime_error("unexpected fixed fixture");
            cfg.max_ctx = 65536;
            cfg.max_seqs = 1;
            cfg.n_spec = 3;
            cfg.checkpoint_draft_window = true;
            kv.slot = 73486500;
            auto& w = kv.groups.emplace_back();
            w.index = 1;
            w.drafter = w.win_snap = true;
            w.n_layers = 1;
            w.window_blocks = 2;
            w.block_size = 64;
            w.bytes_per_block = 4096;
        }
        auto capture = link_capture(kv.slot, 134780424192LL);
        capture.checkpoint_slots_given = requested;
        brt::Request req;
        if (requested < 0) {
            const auto inputs = link_inputs();
            const auto tag = brt::tag_checkpoint_bound(capture, inputs.view(), brt::LinkKvStream::Absent);
            if (!tag.ok) throw std::runtime_error(tag.why);
            req = tag.request;
            base.checkpoint = tag.bound;
        } else {
            capture.uncharged_pins = capture.checkpoint_store = requested * kv.slot;
            base.checkpoint = brt::checkpoint_reservation_bound(brt::checkpoint_bound_inputs(capture));
            req = request_of(link_inputs(base.checkpoint.bytes));
        }
        base.ordinary_and_bound = req.ranks.at(0);
        base.slot = kv.slot;
        base.device = 0;
        const auto result = owner.open(req, src);
        if (!result.live.admission.ok) throw std::runtime_error(result.live.admission.text);
        g = result.grant;
    }

    brt::CardStore bind() {
        return {s.h, owner, g, base, brt::CardProbeShape(cfg),
                brt::CardStoreGeometry::read(kv, cfg.checkpoint_draft_window).value()};
    }
    bool prepare(brt::CardStore& store) {
        const auto live = brt::CardStoreGeometry::read(kv, cfg.checkpoint_draft_window);
        return live && store.prepare(cfg, 0, *live, cfg.checkpoint_interval, 0, 0);
    }
};

TEST(card_store_auto_preserves_normal_choice_caps_before_open_and_reconciles_once) {
    for (std::int64_t normal : {35, 105}) {
        StoreCase f;
        auto store = f.bind();
        REQUIRE(f.prepare(store));
        auto n = normal;
        REQUIRE(store.size(f.kv.slot, n));
        CHECK_EQ(n, normal == 35 ? 35 : 104);
        CHECK(store.open(f.ram, f.kv.slot, n + 1) != RAD_OK);
        CHECK_EQ(f.ram.calls, 0);
        REQUIRE_OK(store.open(f.ram, f.kv.slot, n));
        CHECK_EQ(f.ram.bytes, normal == 35 ? 5628887040LL : 16725835776LL);
        const auto view = f.s.h.view();
        const auto* l = line_of(*view, f.g.id, 0);
        REQUIRE(l);
        CHECK_EQ(l->held[kPinned], kLinkPool);
        CHECK_EQ(l->checkpoint_actual, f.ram.bytes);
        CHECK_EQ(l->realized[kPinned], f.ram.bytes);
        CHECK_EQ(l->released[kPinned], f.base.checkpoint.bytes - f.ram.bytes);
        CHECK_EQ(l->receipts.size(), std::size_t{1});
        CHECK(store.open(f.ram, f.kv.slot, n) != RAD_OK);
        auto replay = f.bind();
        CHECK(!f.prepare(replay));
        CHECK_EQ(f.ram.calls, 1);
        CHECK_EQ(f.src.asks.size(), std::size_t{1});
        REQUIRE(f.owner.close(f.g));
        CHECK(!f.owner.retire(f.g, {true, store.freed()}));
        CHECK(!store.confirm_free(f.ram, {true, true}));
        f.ram.close();
        CHECK(!store.confirm_free(f.ram, {false, true}));
        CHECK(!store.confirm_free(f.ram, {true, false}));
        REQUIRE(store.confirm_free(f.ram, {true, true}));
        CHECK(!store.confirm_free(f.ram, {true, true}));
        REQUIRE(f.owner.retire(f.g, {true, store.freed()}));
    }
}

TEST(card_store_fixed_exact_ordinary_pin_survives_failed_start_until_freed) {
    StoreCase f(4);
    auto store = f.bind();
    REQUIRE(f.prepare(store));
    std::int64_t n = 3;
    CHECK(!store.size(f.kv.slot, n));
    n = 4;
    REQUIRE(store.size(f.kv.slot, n));
    REQUIRE_OK(store.open(f.ram, f.kv.slot, n));
    REQUIRE(f.owner.rollback(f.g, store.settled()) == brt::CardSession::Rollback::NeedsRetire);
    const auto v = f.s.h.view();
    const auto* l = line_of(*v, f.g.id, 0);
    REQUIRE(l);
    CHECK(l->checkpoint_event.empty() && l->checkpoint_actual == -1);
    CHECK_EQ(l->realized[kPinned], 293946000LL);
    CHECK_EQ(l->receipts.size(), std::size_t{1});
    CHECK(!f.owner.retire(f.g, {true, store.freed()}));
    f.ram.close();
    REQUIRE(store.confirm_free(f.ram, {true, true}));
    REQUIRE(f.owner.retire(f.g, {true, store.freed()}));
}

TEST(card_store_auto_zero_reconciles_fixed_zero_never_realizes) {
    for (int requested : {-1, 0}) {
        StoreCase f(requested);
        auto store = f.bind();
        REQUIRE(f.prepare(store));
        std::int64_t n = 0;
        REQUIRE(store.size(f.kv.slot, n));
        REQUIRE_OK(store.open(f.ram, f.kv.slot, n));
        CHECK(store.settled() && store.freed() && !f.ram.calls);
        const auto v = f.s.h.view();
        const auto* l = line_of(*v, f.g.id, 0);
        REQUIRE(l);
        CHECK_EQ(l->checkpoint_actual, requested < 0 ? 0 : -1);
        CHECK_EQ(l->released[kPinned], f.base.checkpoint.bytes);
        CHECK(l->receipts.empty());
        CHECK(store.open(f.ram, f.kv.slot, n) != RAD_OK);
        REQUIRE(f.owner.rollback(f.g, store.settled()) == brt::CardSession::Rollback::Released);
    }
}

TEST(card_store_refuses_changed_shard_draft_settings_and_overflow_before_pin) {
    StoreCase f(4);
    auto store = f.bind();
    const auto original = f.kv;
    ++f.kv.slot;
    CHECK(!f.prepare(store));
    f.kv = original;
    f.kv.groups[0].window_blocks *= 2;
    f.kv.groups[0].bytes_per_block /= 2;   // unchanged total draft bytes
    CHECK(!f.prepare(store));
    f.kv.groups[0].bytes_per_block = INT64_MAX;
    CHECK(!f.prepare(store));
    f.kv.groups.clear();
    CHECK(!f.prepare(store));
    f.kv = original;
    f.cfg.checkpoint_draft_window = false;
    CHECK(!f.prepare(store));
    f.cfg.checkpoint_draft_window = true;
    f.cfg.checkpoint_dir = "disk";
    CHECK(!f.prepare(store));
    f.cfg.checkpoint_dir.clear();
    const auto live = brt::CardStoreGeometry::read(f.kv, true);
    REQUIRE(live);
    CHECK(!store.prepare(f.cfg, 0, *live, 2048, INT64_MAX, 1));
    CHECK(!store.prepare(f.cfg, 1, *live, 2048, 0, 0));
    f.base.slot = f.kv.slot = INT64_MAX;
    auto overflow = f.bind();
    CHECK(!f.prepare(overflow));
    CHECK_EQ(f.ram.calls, 0);
    REQUIRE(f.owner.rollback(f.g, store.settled()) == brt::CardSession::Rollback::Released);
}

TEST(card_store_refuses_stale_generation_wrong_tag_and_consumed_fixed_pins) {
    StoreCase f;
    const auto g = f.g;
    ++f.g.generation;
    auto stale = f.bind();
    CHECK(!f.prepare(stale));
    f.g = g;
    f.base.checkpoint.bytes -= f.kv.slot;
    --f.base.checkpoint.cap_slots;
    f.base.ordinary_and_bound.checkpoint_pin_bound = f.base.checkpoint.bytes;
    auto changed = f.bind();
    CHECK(!f.prepare(changed));   // internally consistent, not the grant
    CHECK(!f.ram.calls);
    REQUIRE(f.owner.rollback(g, true) == brt::CardSession::Rollback::Released);

    StoreCase fixed(4);
    auto store = fixed.bind();
    REQUIRE(fixed.prepare(store));
    std::int64_t n = 4;
    REQUIRE(store.size(fixed.kv.slot, n));
    REQUIRE(fixed.owner.realize(fixed.g, brt::Kind::Pinned, kLinkPool + 1, "earlier"));
    CHECK(store.open(fixed.ram, fixed.kv.slot, n) != RAD_OK);
    CHECK(!fixed.ram.calls);
    REQUIRE(fixed.owner.rollback(fixed.g, store.settled()) == brt::CardSession::Rollback::NeedsRetire);
    REQUIRE(fixed.owner.unback(fixed.g, brt::Kind::Pinned, kLinkPool + 1, "earlier-free"));
    REQUIRE(fixed.owner.retire(fixed.g, {true, true}));
}

TEST(card_store_fixed_missing_ordinary_coverage_and_refused_receipt) {
    StoreCase f(4);
    f.base.ordinary_and_bound.pinned += 1;
    auto wrong = f.bind();
    CHECK(!f.prepare(wrong));
    --f.base.ordinary_and_bound.pinned;
    auto store = f.bind();
    REQUIRE(f.prepare(store));
    std::int64_t n = 4;
    REQUIRE(store.size(f.kv.slot, n));
    // A conflicting ordinary receipt during the fake open leaves no room for
    // the last byte. Never count the unreported backing as a confirmed free.
    f.ram.during = [&] {
        CHECK(f.owner.realize(f.g, brt::Kind::Pinned, kLinkPool + 1, "other-pin"));
    };
    REQUIRE(store.open(f.ram, f.kv.slot, n) != RAD_OK);
    CHECK(f.ram.enabled() && !store.settled());
    CHECK(f.owner.rollback(f.g, store.settled()) == brt::CardSession::Rollback::Refused);
    f.ram.close();
    REQUIRE(store.confirm_free(f.ram, {true, true}));
    REQUIRE(f.owner.rollback(f.g, store.settled()) == brt::CardSession::Rollback::NeedsRetire);
    const auto v = f.s.h.view();
    const auto* l = line_of(*v, f.g.id, 0);
    REQUIRE(l);
    CHECK_EQ(l->realized[kPinned], kLinkPool + 1);
    REQUIRE(f.owner.unback(f.g, brt::Kind::Pinned, kLinkPool + 1, "other-free"));
    REQUIRE(f.owner.retire(f.g, {true, true}));
}

TEST(card_store_partial_open_or_invalid_receipt_keeps_bound_until_confirmed_free) {
    enum class Result { Partial, Disk, Stride, Count, Capacity, Pins };
    for (auto result : {Result::Partial, Result::Disk, Result::Stride, Result::Count,
                        Result::Capacity, Result::Pins}) {
        StoreCase f;
        auto store = f.bind();
        REQUIRE(f.prepare(store));
        std::int64_t n = 35;
        REQUIRE(store.size(f.kv.slot, n));
        f.ram.during = [&] {
            switch (result) {
                case Result::Partial: f.ram.status = RAD_E_NOMEM; break;
                case Result::Disk: f.ram.disk = true; break;
                case Result::Stride: ++f.ram.stride; break;
                case Result::Count: --f.ram.slots; break;
                case Result::Capacity: --f.ram.bytes; break;
                case Result::Pins: --f.ram.pins; break;
            }
        };
        const auto before = host_ck_print(f.s.h);
        REQUIRE(store.open(f.ram, f.kv.slot, n) != RAD_OK);
        CHECK(!store.freed() && !store.settled());
        CHECK(store.open(f.ram, f.kv.slot, n) != RAD_OK);
        CHECK_EQ(f.ram.calls, 1);
        CHECK(f.owner.rollback(f.g, store.settled()) == brt::CardSession::Rollback::Refused);
        CHECK_EQ(host_ck_print(f.s.h), before);
        f.ram.close();
        CHECK(!store.confirm_free(f.ram, {true, false}));
        REQUIRE(store.confirm_free(f.ram, {true, true}));
        REQUIRE(f.owner.rollback(f.g, store.settled()) == brt::CardSession::Rollback::Released);
    }
}

TEST(card_store_stop_in_open_blocks_receipt_and_retirement_until_actual_free) {
    StoreCase f;
    auto store = f.bind();
    REQUIRE(f.prepare(store));
    std::int64_t n = 35;
    REQUIRE(store.size(f.kv.slot, n));
    f.ram.during = [&] { CHECK(f.s.h.stop()); };
    REQUIRE(store.open(f.ram, f.kv.slot, n) != RAD_OK);
    REQUIRE(f.owner.close(f.g));
    CHECK(!f.owner.retire(f.g, {true, store.freed()}));
    CHECK_EQ(f.s.h.view()->totals.pins(), kLinkPool + f.base.checkpoint.bytes);
    f.ram.close();
    REQUIRE(store.confirm_free(f.ram, {true, true}));
    REQUIRE(f.owner.retire(f.g, {true, store.freed()}));
    CHECK(f.s.h.view()->reservations.empty());
}

// Metadata only. No buffer, transfer, model, device or native pin reader.
struct PrefixFake {
    bool on = false;
    std::int64_t entry = 49152, count = 43690, device = 0;
    bool enabled() const { return on; }
    bool host_on() const { return on; }
    auto& arena() { return *this; }
    auto slot_bytes() const { return entry; }
    auto entry_bytes() const { return entry; }
    auto capacity() const { return count; }
    auto cap_bytes() const { return entry * count; }
    int used_slots() const { return 0; }
    auto staged_device_bytes() const { return device; }
    int block_size() const { return 4; }
    std::vector<std::int32_t> entry_groups() const { return {1}; }
};

struct PrefixCase {
    Started s;
    FakeSource src;
    brt::CardSession owner{s.h};
    StoreRam ram{src};
    StoreProbe kv;
    rad::Config cfg;
    brt::CardBase base;
    brt::CardSession::Grant grant;
    PrefixFake tiers, exec;
    struct Pins { bool active = true; std::int64_t engine = 0, lib = 0; } pins;
    struct Sizes { int max_batch = 341; std::int64_t max_copy = 1364, max_chain = 50001; } sizes;

    PrefixCase() {
        cfg.model = "D:/fixture/qwen4-35b-a3b-iq4r-v4-df2.rad";
        cfg.max_ctx = 200000;
        cfg.max_seqs = 4;
        cfg.n_spec = 7;
        cfg.kv_cache_dtype = "i8";
        cfg.prefix_cache_mib = 2048;
        cfg.checkpoint_slots = 32;
        cfg.checkpoint_draft_window = cfg.draft_hybrid = true;
        cfg.draft_window = rad::DraftWindow::Adaptive;
        cfg.ngram_placement = cfg.ngram_resolved = rad::TablePlacement::Disk;
        kv.slot = 73486500;
        kv.groups.resize(3);
        kv.groups[0].index = 0;
        kv.groups[0].kind = -1;
        auto& g = kv.groups[1];
        g.index = 1;
        g.block_size = 4;
        g.n_layers = 3;
        g.bytes_per_block = 49152;
        auto& w = kv.groups[2];
        w.index = 2;
        w.kind = RAD_KV_WINDOW;
        w.drafter = w.win_snap = true;
        w.n_layers = 1;
        w.block_size = 64;
        w.window_blocks = 2;
        w.bytes_per_block = 4096;
        base.device = 0;
        base.slot = kv.slot;
        base.prefix = brt::CardPrefix::read(kv);
        base.checkpoint = {brt::CheckpointBoundKind::Exact, 32 * kv.slot, 32, ""};
        auto e = link_inputs(base.checkpoint.bytes);
        e.figures.prefix_tier = 2 * GiB;
        if (!base.prefix) throw std::runtime_error("bad prefix geometry");
        e.figures.ranks[0].batch_and_tier_staging_bytes = base.prefix->device_limit();
        base.ordinary_and_bound = request_of(e).ranks.at(0);
        if (!base.prefix->charge(base.ordinary_and_bound, e.figures.prefix_tier,
                                 base.checkpoint.bytes))
            throw std::runtime_error("bad prefix fixture");
        src.machine.commit_avail = hb::Bytes::known(80 * GiB);
        src.machine.process_commit = GiB;
    }

    brt::CardStore bind(int short_kind = -1) {
        brt::Request q;
        q.private_card_commit = true;
        auto& n = q.ranks.emplace_back(base.ordinary_and_bound);
        n.vram_pools = n.vram_committed;
        if (short_kind == 0) --n.pinned;
        if (short_kind == 1) --n.pageable;
        if (short_kind == 2) {
            --n.vram_pools;
            --n.vram_committed;
        }
        if (short_kind == 3) q.private_card_commit = false;
        if (short_kind == 4) --n.vram_pools;
        auto result = owner.open(q, src);
        if (!result.live.admission.ok) throw std::runtime_error(result.live.admission.text);
        grant = result.grant;
        return {s.h, owner, grant, base, brt::CardProbeShape(cfg),
                brt::CardStoreGeometry::read(kv, true).value()};
    }
    bool checkpoint(brt::CardStore& store) {
        const auto geo = brt::CardStoreGeometry::read(kv, true);
        std::int64_t n = 32;
        if (!geo || !store.prepare(cfg, 0, *geo, 2048, 0, 0) || !store.size(kv.slot, n) ||
            store.open(ram, kv.slot, n) != RAD_OK) return false;
        pins.engine = ram.pins;
        return store.prefix_shape(kv);
    }
    bool begin(brt::CardStore& store) {
        return store.begin_prefix(tiers, exec, 2 * GiB, tiers.entry, tiers.entry, pins);
    }
    bool transfer(brt::CardStore& store) {
        tiers.on = true;
        pins.engine += tiers.cap_bytes();
        return store.transfer_prefix(tiers, sizes, pins);
    }
    void destroy(brt::CardStore& store) {
        REQUIRE(owner.close(grant));
        ram.close();
        REQUIRE(store.confirm_free(ram, {true, true}));
        CHECK(!owner.retire(grant, {true, store.freed()}));
        CHECK(!store.confirm_prefix_free(grant, {false, true}));
        CHECK(!store.confirm_prefix_free(grant, {true, false}));
        auto stale = grant;
        ++stale.generation;
        CHECK(!store.confirm_prefix_free(stale, {true, true}));
        tiers.on = exec.on = false;
        REQUIRE(store.confirm_prefix_free(grant, {true, true}));
        CHECK(!store.confirm_prefix_free(grant, {true, true}));
        REQUIRE(owner.retire(grant, {true, store.freed()}));
    }
};

TEST(card_prefix_df2_exact_held_once_and_real_geometry) {
    PrefixCase f;
    const auto& p = *f.base.prefix;
    const auto& n = f.base.ordinary_and_bound;
    CHECK_EQ(p.slots(), 43690);
    CHECK_EQ(p.arena(), 2147450880LL);
    CHECK_EQ(p.live().index, 805472);
    CHECK_EQ(n.pinned, kLinkPool + f.base.checkpoint.bytes + 2 * GiB + 805472);
    CHECK_EQ(n.pageable, kLinkStore + kLinkRelay + 3 * RAD_ALIGN_POOL);
    CHECK_EQ(n.misc, 8 * GiB);
    CHECK(p.device_limit() >= p.live().device && p.stage_limit() > p.live().stage);
    auto store = f.bind();
    REQUIRE(f.checkpoint(store));
    CHECK(!store.prefix_ready());
    PrefixFake cache;
    cache.on = true;
    REQUIRE(store.prefix_entries(cache));
    CHECK(!p.entries({2}));
    ++f.kv.groups[1].bytes_per_block;
    CHECK(!store.prefix_shape(f.kv));
    --f.kv.groups[1].bytes_per_block;
    f.pins.active = false;
    CHECK(!f.begin(store));
    f.pins.active = true;
    REQUIRE(f.begin(store));
    CHECK(!f.begin(store));
    REQUIRE(f.transfer(store));
    f.exec.on = true;
    f.exec.device = p.live().device;
    f.pins.engine += 805472;
    REQUIRE(store.finish_prefix(f.exec, f.pins));
    CHECK(store.prefix_ready() && !store.settled() && !store.freed());
    CHECK(!store.finish_prefix(f.exec, f.pins));
    const auto view = f.s.h.view();
    const auto* l = line_of(*view, f.grant.id, 0);
    REQUIRE(l);
    CHECK_EQ(l->held[kPinned], n.pinned - f.base.checkpoint.bytes);
    CHECK_EQ(l->held[kPageable], n.pageable);
    CHECK_EQ(l->receipts.size(), std::size_t{1});
    f.destroy(store);
}

TEST(card_qwen_mtp_prefix_requires_serial_settings_and_excludes_df2_snapshots) {
    PrefixCase f;
    auto& c = f.cfg;
    c.model = "D:/fixture/qwen4-35b-a3b-iq4r-v4.rad";
    c.n_spec = 2;
    CHECK(!brt::detail::card_settings_supported(c, true));
    c.checkpoint_draft_window = false;
    CHECK(!brt::detail::card_settings_supported(c));
    CHECK(brt::detail::card_settings_supported(c, true));
    for (int n : {-1, 0, 1, 3, 7}) {
        c.n_spec = n;
        CHECK(!brt::detail::card_settings_supported(c, true));
    }
    c.n_spec = 2;
    c.model = "D:/fixture/qwen4-35b-a3b-iq4r-v4-df2.rad";
    CHECK(!brt::detail::card_settings_supported(c, true));
}

TEST(card_prefix_refuses_missing_evidence_short_grants_and_other_controls) {
    for (int kind = 0; kind < 5; ++kind) {
        PrefixCase f;
        auto store = f.bind(kind);
        CHECK(!f.checkpoint(store));
        CHECK_EQ(f.ram.calls, 0);
        REQUIRE(f.owner.rollback(f.grant, store.settled()) == brt::CardSession::Rollback::Released);
    }
    for (int change = 0; change < 8; ++change) {
        PrefixCase f;
        CHECK(!brt::detail::card_settings_supported(f.cfg));
        switch (change) {
        case 0: f.base.prefix.reset(); break;
        case 1: f.base.prefix = brt::CardPrefix::read(f.kv); break; // no W2 charge
        case 2: f.cfg.prefix_cache_mib = INT64_MAX; break;
        case 3: f.cfg.prefix_cache_mib = 0; break;
        case 4: f.cfg.prefix_cache = false; break;
        case 5: f.cfg.model = "other.rad"; break;
        case 6: f.cfg.kv_streams = true; break;
        case 7: f.cfg.prefix_cache_mib = 2047; break;
        }
        auto store = f.bind();
        CHECK(!store.matches(f.cfg, 0, true));
        REQUIRE(f.owner.rollback(f.grant, store.settled()) == brt::CardSession::Rollback::Released);
    }
}

TEST(card_prefix_refuses_bad_products_and_overflow_without_partial_charge) {
    PrefixCase f;
    auto raw = brt::CardPrefix::read(f.kv);
    REQUIRE(raw);
    auto n = f.base.ordinary_and_bound;
    const auto ck = f.base.checkpoint.bytes;
    CHECK(!raw->charge(n, 0, ck));
    n.pageable = INT64_MAX;
    const auto pins = n.pinned;
    CHECK(!raw->charge(n, 2 * GiB, ck));
    CHECK_EQ(n.pinned, pins);
    n.pinned = INT64_MAX;
    n.pageable = 0;
    CHECK(!raw->charge(n, 2 * GiB, ck));
    auto& g = f.kv.groups[1];
    g.bytes_per_block = INT64_MAX;
    CHECK(!brt::CardPrefix::read(f.kv));
    g.bytes_per_block = 49152;
    g.block_size = 199999;  // LCM with the 64-token window exceeds the context
    CHECK(!brt::CardPrefix::read(f.kv));
    g.block_size = 4;
    g.kind = RAD_KV_WINDOW;
    CHECK(!brt::CardPrefix::read(f.kv));
}

TEST(card_prefix_partial_or_inactive_tier_never_unlocks_the_grant) {
    for (int fault = 0; fault < 6; ++fault) {
        PrefixCase f;
        auto store = f.bind();
        REQUIRE(f.checkpoint(store));
        REQUIRE(f.begin(store));
        if (fault == 0) {
            CHECK(!store.transfer_prefix(f.tiers, f.sizes, f.pins));
        } else if (fault == 1) {
            --f.tiers.count;
            CHECK(!f.transfer(store));
        } else if (fault == 2) {
            --f.sizes.max_chain;
            CHECK(!f.transfer(store));
        } else {
            REQUIRE(f.transfer(store));
            f.exec.on = fault != 3;
            f.exec.device = f.base.prefix->live().device;
            f.pins.engine += f.base.prefix->live().index;
            if (fault == 4) --f.pins.engine;
            if (fault == 5) { REQUIRE(f.s.h.stop()); }
            CHECK(!store.finish_prefix(f.exec, f.pins));
        }
        CHECK(!store.prefix_ready() && !store.settled() && !store.freed());
        CHECK(f.owner.rollback(f.grant, store.settled()) == brt::CardSession::Rollback::Refused);
        f.destroy(store);
    }
}

// W3 accounting only. Construct synthetic cover projections here and use the
// existing fake readers through real live admission. No device or model calls.
using Lifetime = brt::CardLifetime;
static_assert(!std::is_copy_constructible_v<Lifetime> && !std::is_move_constructible_v<Lifetime>);

struct LifetimeCase {
    Started s;
    FakeSource source;
    Lifetime owner{s.h, {17, 0, 3, "0000:03:00.0"}};
    brt::CardCoverResult cover;
    static constexpr std::int64_t page = 2LL << 20;

    explicit LifetimeCase(bool fixed = false) {
        auto& c = cover.candidate.emplace();
        auto& x = c.extras;
        auto& b = x.base;
        b.identity.model = "fixture.rad";
        b.device = 0;
        b.bdf = "0000:03:00.0";
        b.slot = page;
        b.checkpoint = {fixed ? brt::CheckpointBoundKind::Exact : brt::CheckpointBoundKind::UpperBound,
                        8 * page, 8, ""};
        auto& base = b.ordinary_and_bound;
        base.card = 3;
        base.pinned = GiB + (fixed ? 8 * page : 0);
        base.checkpoint_pin_bound = fixed ? 0 : 8 * page;
        base.misc = 8 * GiB;
        base.vram_pools = 2 * GiB;
        base.vram_committed = base.vram_pools + 2 * page;
        x.table_miss = brt::CardTableMiss::Refuse;
        x.pins.step_slots = sizeof(rad::StepSlot);
        x.pins.score_bound = x.pins.token_bound = 4;
        x.pins.group_counters = 64;
        x.additional_pins = x.pins.step_slots + 72;
        x.device = {{brt::CardExtraKind::StepSlots, x.pins.step_slots}, {brt::CardExtraKind::Eog, 4}};
        auto& l = c.layout;
        l.tp = 1;
        l.bus = 3;
        l.owner = 17;
        l.path = brt::card_spans::Path::Either;
        l.granule = page;
        l.weights = l.kv = l.kv_extent_limit = GiB;
        l.kv_reserve = l.prefetch = l.tier_stage = l.tier_index = 0;
        l.arena = l.staging = l.batch = page;
        l.mm = l.pix = l.crd = l.cu = l.weight_tables = l.route_rows = 0;
        l.step_slots = x.pins.step_slots;
        l.eog = 4;
        l.complete = l.growth_bounded = true;
        c.loader = brt::card_loader::peak({8, 0, 1, page}).value();
        c.device_margin = 16 * page;
        c.policy.floor = 7 * GiB;
        c.request.ranks.push_back(base);
        const auto spans = brt::card_spans::size_for_open(c.request, l, brt::PoolBacking::Unknown);
        auto& n = c.request.ranks.front();
        n = spans.covered_rank.value();
        n.pinned += x.additional_pins + c.loader.new_pins();
        n.pageable += c.loader.new_pageable;
        c.request.private_card_commit = true;
        source.machine.commit_avail = hb::Bytes::known(80 * GiB);
        source.machine.process_commit = GiB;
        source.cards[0].vram_free = hb::Bytes::known(n.vram_committed + c.device_margin);
    }

    Lifetime::Open open() { return owner.open(cover, source); }
    static Lifetime::Evidence verified(Lifetime::Key key, Lifetime::Debit d) {
        return {Lifetime::Outcome::Verified, key, d};
    }
};

TEST(card_lifetime_rejects_incomplete_or_changed_cover_before_capture) {
    LifetimeCase f;
    const auto refuse = [&](auto change) {
        auto input = f.cover;
        change(*input.candidate);
        CHECK(!f.owner.open(input, f.source).key);
    };
    CHECK(!f.owner.open({}, f.source).key);
    refuse([](auto& c) { c.request.private_card_commit = false; });
    refuse([](auto& c) { c.layout.complete = false; });
    refuse([](auto& c) { c.layout.growth_bounded = false; });
    refuse([](auto& c) { ++c.layout.owner; });
    refuse([](auto& c) { ++c.extras.base.device; });
    refuse([](auto& c) { c.extras.base.bdf = "0000:03:01.0"; });
    refuse([](auto& c) { c.request.ranks.front().card = 9; });
    refuse([](auto& c) { --c.request.ranks.front().vram_pools; });
    refuse([](auto& c) { --c.request.ranks.front().checkpoint_pin_bound; });
    refuse([](auto& c) { --c.loader.new_window_pins; });
    refuse([](auto& c) { c.policy.floor = 1; });
    CHECK(!f.source.reads() && !f.s.h.open_sessions() && f.s.h.view()->reservations.empty());
}

TEST(card_lifetime_live_margin_floor_and_cancel_in_capture) {
    LifetimeCase f;
    --f.source.cards.front().vram_free.v;
    CHECK(f.open().live.admission.code == "vram");
    ++f.source.cards.front().vram_free.v;
    const auto& n = f.cover.candidate->request.ranks.front();
    f.source.machine.ram_avail = hb::Bytes::known(
        n.pinned + n.checkpoint_pin_bound + n.pageable + n.misc + 7 * GiB - 1);
    CHECK(f.open().live.admission.code == "host-floor");
    ++f.source.machine.ram_avail.v;
    CHECK(f.s.h.view()->reservations.empty() && !f.s.h.open_sessions());
    f.source.during = [&] {
        CHECK(!f.open().key);
        CHECK(!f.owner.stop());
    };
    const auto a = f.open();
    REQUIRE(a.key && !a.ready);
    CHECK(f.owner.run(*a.key, {0, Lifetime::Type::Pin, 1}, f.verified) == Lifetime::Result::Refused);
    CHECK(f.owner.finish(*a.key, true, true) == Lifetime::End::Released);
    CHECK(f.owner.stop() && !f.open().key && f.s.h.view()->reservations.empty());
}

TEST(card_lifetime_stop_between_debit_and_receipt_preserves_backing) {
    LifetimeCase f;
    const auto a = f.open();
    REQUIRE(a.ready && a.key);
    const auto k = *a.key;
    const Lifetime::Debit d{0, Lifetime::Type::Ordinary, GiB};
    const auto initial = f.s.h.view()->totals.held;
    const auto result = f.owner.run(k, d, [&](auto key, auto charge) {
        CHECK(key == k && charge == d);
        CHECK(!f.owner.stop());
        CHECK(f.owner.finish(k, true, true) == Lifetime::End::Busy);
        CHECK(f.owner.finish(k, false, true) == Lifetime::End::Busy);
        CHECK(!f.owner.confirm_free(k, d, {true, true}));
        CHECK(f.owner.run(k, {1, Lifetime::Type::Pin, 1}, f.verified) == Lifetime::Result::Refused);
        CHECK(!f.open().key && f.s.h.view()->totals.held == initial);
        return f.verified(key, charge);
    });
    REQUIRE(result == Lifetime::Result::Cancelled);
    REQUIRE(f.owner.finish(k, false, true) == Lifetime::End::NeedsRetire);
    const auto v = f.s.h.view();
    const auto* l = line_of(*v, k.grant.id, 0);
    REQUIRE(l);
    CHECK_EQ(l->realized[kVram], GiB);
    CHECK_EQ(l->realized[static_cast<std::size_t>(brt::Kind::VramPools)], GiB);
    CHECK(!f.owner.stop() && !f.owner.confirm_free(k, d, {true, false}));
    REQUIRE(f.owner.confirm_free(k, d, {true, true}));
    CHECK(!f.owner.confirm_free(k, d, {true, true}));
    CHECK(f.owner.finish(k, false, true) == Lifetime::End::Released);
    CHECK(f.owner.stop() && f.s.h.view()->reservations.empty());
}

TEST(card_lifetime_prior_debit_cancel_partial_rollback_and_clean_retry) {
    LifetimeCase f;
    const auto a = f.open();
    REQUIRE(a.ready && a.key);
    const auto k = *a.key;
    const auto initial = f.s.h.view()->totals.held;
    const Lifetime::Debit d{0, Lifetime::Type::Pin, f.cover.candidate->request.ranks.front().pinned};
    int entered = 0;
    const auto result = f.owner.run(k, d, [&](auto key, auto charge) {
        auto denied = [&](auto inner, auto debit) { ++entered; return f.verified(inner, debit); };
        CHECK(f.owner.run(k, {1, d.type, 1}, denied) == Lifetime::Result::Refused);
        CHECK(f.owner.run(k, d, denied) == Lifetime::Result::Refused);
        CHECK(f.owner.cancel(k) && !f.owner.can_drain(k));
        CHECK(f.owner.finish(k, true, true) == Lifetime::End::Busy);
        CHECK(f.owner.run(k, {2, Lifetime::Type::Pageable, 1}, denied) == Lifetime::Result::Refused);
        return f.verified(key, charge);
    });
    REQUIRE(result == Lifetime::Result::Cancelled && !entered);
    CHECK(f.owner.can_drain(k));
    CHECK(f.owner.finish(k, true, false) == Lifetime::End::Busy);
    REQUIRE(f.owner.finish(k, true, true) == Lifetime::End::NeedsRetire);
    const auto v = f.s.h.view();
    const auto* l = line_of(*v, k.grant.id, 0);
    REQUIRE(l);
    CHECK_EQ(l->realized[kPinned], d.bytes);
    CHECK(!l->held[kPinned] && !l->held[kPageable] && !l->held[kMisc]);
    CHECK(!f.open().key && f.source.reads() == 4);
    CHECK(!f.owner.confirm_free(k, d, {false, true}));
    CHECK(!f.owner.confirm_free(k, {0, d.type, d.bytes - 1}, {true, true}));
    REQUIRE(f.owner.confirm_free(k, d, {true, true}));
    CHECK(!f.open().key);
    REQUIRE(f.owner.finish(k, true, true) == Lifetime::End::Released);
    const auto b = f.open();
    REQUIRE(b.ready && b.key);
    CHECK(b.key->grant.id != k.grant.id && b.live.ticket.id > a.live.ticket.id);
    CHECK(!f.owner.cancel(k) && !f.owner.confirm_free(k, d, {true, true}));
    CHECK(f.owner.run(k, d, f.verified) == Lifetime::Result::Refused);
    CHECK(f.s.h.view()->totals.held == initial);
    CHECK(f.owner.finish(*b.key, true, true) == Lifetime::End::Released);
}

TEST(card_lifetime_exact_binding_and_checkpoint_partition) {
    for (bool fixed : {false, true}) {
        LifetimeCase f(fixed);
        LifetimeCase foreign;
        const auto a = f.open();
        REQUIRE(a.ready && a.key);
        const auto k = *a.key;
        int entered = 0;
        const auto verify = [&](auto key, auto d) { ++entered; return f.verified(key, d); };
        const auto wrong = [&](auto mutate) {
            auto other = k;
            mutate(other);
            CHECK(f.owner.run(other, {0, Lifetime::Type::Pin, 1}, verify) == Lifetime::Result::Refused);
            CHECK(!f.owner.cancel(other));
            CHECK(f.owner.finish(other, false, true) == Lifetime::End::Busy);
        };
        wrong([&](auto& key) { key.engine = &foreign.owner; });
        wrong([](auto& key) { ++key.grant.session; });
        wrong([](auto& key) { ++key.grant.id; });
        wrong([](auto& key) { ++key.grant.generation; });
        wrong([](auto& key) { ++key.owner; });
        wrong([](auto& key) { ++key.bus; });
        wrong([](auto& key) { ++key.device; });
        const auto& n = f.cover.candidate->request.ranks.front();
        const auto ordinary = n.pinned - (fixed ? 8 * f.page : 0);
        CHECK(f.owner.run(k, {0, Lifetime::Type::Pin, ordinary + 1}, verify) == Lifetime::Result::Refused);
        const auto ck = Lifetime::Type::Checkpoint;
        CHECK(f.owner.run(k, {0, ck, 9 * f.page}, verify) == Lifetime::Result::Refused);
        CHECK(f.owner.run(k, {0, ck, 1}, verify) == Lifetime::Result::Refused);
        if (fixed) CHECK(f.owner.run(k, {0, ck, 0}, verify) == Lifetime::Result::Refused);
        CHECK_EQ(entered, 0);
        const Lifetime::Debit d{0, ck, (fixed ? 8 : 3) * f.page};
        REQUIRE(f.owner.run(k, d, verify) == Lifetime::Result::Recorded);
        CHECK(f.owner.run(k, {1, ck, d.bytes}, verify) == Lifetime::Result::Refused);
        CHECK_EQ(entered, 1);
        const auto v = f.s.h.view();
        const auto* l = line_of(*v, k.grant.id, 0);
        REQUIRE(l);
        CHECK_EQ(l->held[kPinned], ordinary);
        CHECK_EQ(l->realized[kPinned], d.bytes);
        CHECK_EQ(l->released[kPinned], fixed ? 0 : 5 * f.page);
        CHECK_EQ(l->checkpoint_actual, fixed ? -1 : d.bytes);
        REQUIRE(f.owner.finish(k, false, true) == Lifetime::End::NeedsRetire);
        auto stale = k;
        ++stale.grant.generation;
        CHECK(!f.owner.confirm_free(stale, d, {true, true}));
        REQUIRE(f.owner.confirm_free(k, d, {true, true}));
        CHECK(f.owner.finish(k, false, true) == Lifetime::End::Released);
    }
}

TEST(card_lifetime_failed_start_unknown_or_mismatched_result_retains_full_hold) {
    for (int mode : {0, 1, 2, 3}) {
        LifetimeCase f;
        const auto a = f.open();
        REQUIRE(a.ready && a.key);
        const auto k = *a.key;
        const auto held = f.s.h.view()->totals.held;
        const Lifetime::Debit d{0, Lifetime::Type::Pageable, GiB};
        const auto result = f.owner.run(k, d, [&](auto key, auto debit) -> Lifetime::Evidence {
            if (mode == 0) return {Lifetime::Outcome::NoBacking, key, debit};
            if (mode == 1) return {};
            if (mode == 2) --debit.bytes;
            else ++key.grant.generation;
            return f.verified(key, debit);
        });
        if (!mode) {
            CHECK(result == Lifetime::Result::Failed);
        } else {
            CHECK(result == Lifetime::Result::PendingCleanup);
            CHECK(f.owner.finish(k, true, true) == Lifetime::End::Busy);
            CHECK(!f.owner.confirm_free(k, d, {true, false}));
            CHECK(!f.open().key && f.s.h.view()->totals.held == held);
            REQUIRE(f.owner.confirm_free(k, d, {true, true}));
        }
        REQUIRE(f.owner.finish(k, true, true) == Lifetime::End::Released);
        CHECK(f.s.h.view()->reservations.empty());
        const auto retry = f.open();
        REQUIRE(retry.ready && retry.key);
        CHECK(f.owner.finish(*retry.key, false, true) == Lifetime::End::Released);
    }
}

TEST(card_lifetime_host_quiesced_during_operation_requires_late_free) {
    LifetimeCase f;
    const auto a = f.open();
    REQUIRE(a.ready && a.key);
    const auto k = *a.key;
    const auto held = f.s.h.view()->totals.held;
    const Lifetime::Debit d{0, Lifetime::Type::Pin, GiB};
    const auto result = f.owner.run(k, d, [&](auto key, auto debit) {
        CHECK(f.s.h.stop());
        CHECK(f.owner.finish(k, true, true) == Lifetime::End::Busy);
        return f.verified(key, debit);
    });
    REQUIRE(result == Lifetime::Result::PendingCleanup);
    CHECK(f.owner.finish(k, true, true) == Lifetime::End::NeedsRetire);
    CHECK(f.s.h.abandoned_sessions() == 1 && f.s.h.view()->totals.held == held);
    CHECK(!f.owner.confirm_free(k, d, {true, false}));
    REQUIRE(f.owner.confirm_free(k, d, {true, true}));
    CHECK(f.owner.finish(k, false, true) == Lifetime::End::Released);
    CHECK(!f.s.h.abandoned_sessions() && f.s.h.view()->reservations.empty());
    CHECK(!f.open().key);
}

TEST(card_lifetime_distinct_virtual_and_ordinary_receipts_clean_reopen) {
    LifetimeCase f;
    const auto a = f.open();
    REQUIRE(a.ready && a.key);
    const auto k = *a.key;
    const Lifetime::Debit va{0, Lifetime::Type::Reserve, 2 * f.page};
    const Lifetime::Debit commit{1, Lifetime::Type::Commit, f.page};
    const Lifetime::Debit ordinary{2, Lifetime::Type::Ordinary, GiB};
    REQUIRE(f.owner.run(k, va, f.verified) == Lifetime::Result::Recorded);
    CHECK(f.owner.run(k, {1, commit.type, 1}, f.verified) == Lifetime::Result::Refused);
    REQUIRE(f.owner.run(k, commit, f.verified) == Lifetime::Result::Recorded);
    REQUIRE(f.owner.run(k, ordinary, f.verified) == Lifetime::Result::Recorded);
    REQUIRE(f.owner.run(k, {3, Lifetime::Type::Checkpoint, 0}, f.verified) == Lifetime::Result::Recorded);
    const auto v = f.s.h.view();
    const auto* l = line_of(*v, k.grant.id, 0);
    REQUIRE(l);
    CHECK_EQ(l->checkpoint_actual, 0);
    CHECK_EQ(l->realized[static_cast<std::size_t>(brt::Kind::VramReserved)], va.bytes);
    CHECK_EQ(l->realized[static_cast<std::size_t>(brt::Kind::VramPools)], ordinary.bytes);
    CHECK_EQ(l->realized[kVram], ordinary.bytes + commit.bytes);
    REQUIRE(f.owner.finish(k, false, true) == Lifetime::End::NeedsRetire);
    REQUIRE(f.owner.confirm_free(k, commit, {true, true}));
    REQUIRE(f.owner.confirm_free(k, va, {true, true}));
    CHECK(f.owner.finish(k, false, true) == Lifetime::End::NeedsRetire);
    REQUIRE(f.owner.confirm_free(k, ordinary, {true, true}));
    const auto freed = f.s.h.view();
    const auto* after = line_of(*freed, k.grant.id, 0);
    REQUIRE(after);
    CHECK_EQ(after->unbacks.size(), std::size_t{4});
    REQUIRE(f.owner.finish(k, false, true) == Lifetime::End::Released);
    const auto retry = f.open();
    REQUIRE(retry.ready && retry.key);
    CHECK(retry.key->grant.session != k.grant.session && f.source.reads() == 8);
    CHECK(f.owner.finish(*retry.key, false, true) == Lifetime::End::Released);
}

TEST(card_lifetime_nested_completions_hold_barrier_until_last_receipt) {
    LifetimeCase f;
    const auto a = f.open();
    REQUIRE(a.ready && a.key);
    const auto k = *a.key;
    const Lifetime::Debit outer{0, Lifetime::Type::Pageable, GiB};
    const Lifetime::Debit inner{1, Lifetime::Type::Pin, GiB};
    const auto result = f.owner.run(k, outer, [&](auto key, auto debit) {
        const auto nested = f.owner.run(key, inner, [&](auto same, auto second) {
            CHECK(f.owner.cancel(same));
            return f.verified(same, second);
        });
        CHECK(nested == Lifetime::Result::Cancelled);
        CHECK(!f.owner.can_drain(key));
        CHECK(!f.owner.confirm_free(key, inner, {true, true}));
        CHECK(f.owner.finish(key, true, true) == Lifetime::End::Busy);
        const auto v = f.s.h.view();
        const auto* l = line_of(*v, k.grant.id, 0);
        CHECK(l && l->realized[kPinned] == GiB && !l->realized[kPageable]);
        return f.verified(key, debit);
    });
    REQUIRE(result == Lifetime::Result::Cancelled && f.owner.can_drain(k));
    REQUIRE(f.owner.finish(k, true, true) == Lifetime::End::NeedsRetire);
    REQUIRE(f.owner.confirm_free(k, outer, {true, true}));
    CHECK(f.owner.finish(k, true, true) == Lifetime::End::NeedsRetire);
    REQUIRE(f.owner.confirm_free(k, inner, {true, true}));
    CHECK(f.owner.finish(k, true, true) == Lifetime::End::Released);
}

namespace worker_test {
namespace cl = brt::card_loader;
struct Script {
    int count = 0, releases = 0, absent = 0, mismatch = 0, failed_free = 0;
    Lifetime* cancel = nullptr;
    Lifetime::Key key{};
};

struct Port {
    Script* script;
    void* allocate(cl::Size) noexcept {
        ++script->count;
        if (script->cancel) (void)script->cancel->cancel(script->key);
        if (script->count == script->absent) return nullptr;
        return reinterpret_cast<void*>(std::uintptr_t(script->count) * 65536);
    }
    bool exact(void*, cl::Size) noexcept { return script->count != script->mismatch; }
    bool release(void*) noexcept { return ++script->releases != script->failed_free; }
};
using Backing = cl::WorkerBacking<Port>;

struct Fixture : LifetimeCase {
    Script script;
    cl::ColdPlan plan{};
    Fixture() {
        plan.path = {1, 1, 0, 2, GiB, cl::block, true, true};
        plan.limits = {8192, 12288, 4096};
        plan.bounce = cl::readers << 20;
        plan.tracking = 4096;
        plan.sweep = plan.upload = true;
        plan.outputs.bytes[0] = 8192;
        plan.outputs.bytes[1] = plan.gathers.bytes[0] = 4096;
        auto& c = *cover.candidate;
        c.loader = plan.required().value();
        c.request.ranks[0].pageable = c.loader.new_pageable;
    }
};
}  // namespace worker_test

TEST(card_worker_pages_keep_full_hold_until_drained_and_confirmed) {
    namespace w = worker_test;
    w::Fixture f;
    auto a = f.open();
    REQUIRE(a.ready && a.key);
    const auto k = *a.key;
    w::Backing backing(f.owner, k, 32, f.plan, {&f.script});
    w::cl::WorkerSlots slots(f.plan, backing.provider());
    REQUIRE(slots.prepare(f.plan));
    CHECK(f.script.count == 3 && !backing.settle());
    const auto v = f.s.h.view();
    const auto* line = line_of(*v, k.grant.id, 0);
    REQUIRE(line);
    constexpr auto idx = static_cast<std::size_t>(brt::Kind::Pageable);
    CHECK_EQ(line->held[idx], f.cover.candidate->loader.new_pageable);
    CHECK_EQ(line->realized[idx], 0);
    auto lease = slots.take(w::cl::Kind::Output, 4096);
    REQUIRE(lease.data());
    CHECK(!slots.close() && !f.script.releases);
    lease.reset();
    REQUIRE(slots.close());
    CHECK(f.script.releases == 3 && !backing.settle());
    CHECK(f.owner.finish(k, true, true) == Lifetime::End::Busy);
    REQUIRE(backing.settle() && backing.settle());
    CHECK(f.script.releases == 3);
    CHECK(f.owner.finish(k, true, true) == Lifetime::End::Released);
}

TEST(card_worker_pages_missing_mismatched_or_cancelled_never_publish) {
    namespace w = worker_test;
    for (int mode = 0; mode < 3; ++mode) {
        w::Fixture f;
        auto a = f.open();
        REQUIRE(a.ready && a.key);
        auto k = *a.key;
        if (!mode) f.script.absent = 2;
        if (mode == 1) f.script.mismatch = 2;
        if (mode == 2) { f.script.cancel = &f.owner; f.script.key = k; }
        w::Backing backing(f.owner, k, 0, f.plan, {&f.script});
        w::cl::WorkerSlots slots(f.plan, backing.provider());
        CHECK(!slots.prepare(f.plan));
        CHECK(!slots.take(w::cl::Kind::Output, 1).data());
        CHECK(f.script.releases == (mode == 1 ? 2 : 1));
        REQUIRE(backing.settle());
        CHECK(f.owner.finish(k, true, true) == Lifetime::End::Released);
    }
}

TEST(card_worker_pages_reject_stale_key_overflow_and_wrong_sizes) {
    namespace w = worker_test;
    w::Fixture f;
    auto a = f.open();
    REQUIRE(a.ready && a.key);
    for (int mode = 0; mode < 3; ++mode) {
        auto k = *a.key;
        if (mode == 0) ++k.grant.generation;
        w::Backing backing(f.owner, k, mode == 1 ? SIZE_MAX : 0, f.plan, {&f.script});
        auto p = backing.provider();
        const auto b = p.back(p.context, {w::cl::Kind::Output, 0, mode == 2 ? 4096 : 8192});
        CHECK(!b.base && !f.script.count);
    }
    CHECK(f.owner.finish(*a.key, true, true) == Lifetime::End::Released);
}

TEST(card_worker_pages_failed_free_retains_charge_without_native_retry) {
    namespace w = worker_test;
    w::Fixture f;
    auto a = f.open();
    REQUIRE(a.ready && a.key);
    auto k = *a.key;
    f.script.failed_free = 2;
    w::Backing backing(f.owner, k, 0, f.plan, {&f.script});
    w::cl::WorkerSlots slots(f.plan, backing.provider());
    REQUIRE(slots.prepare(f.plan));
    CHECK(!slots.close() && !slots.close());
    REQUIRE(f.owner.cancel(k));
    CHECK(!backing.settle() && !backing.settle());
    CHECK(f.script.releases == 3);
    CHECK(f.owner.finish(k, true, true) == Lifetime::End::Busy);
    CHECK(!f.open().key);
}

TEST(card_worker_commit_only_evidence_cannot_replace_pin_receipts) {
    LifetimeCase f;
    auto a = f.open();
    REQUIRE(a.ready && a.key);
    auto k = *a.key;
    Lifetime::Debit pin{7, Lifetime::Type::Pin, 4096};
    CHECK(f.owner.run(k, pin, [](auto key, auto d) {
        return Lifetime::Evidence{Lifetime::Outcome::CommittedPageable, key, d};
    }) == Lifetime::Result::PendingCleanup);
    CHECK(f.owner.finish(k, true, true) == Lifetime::End::Busy);
    REQUIRE(f.owner.confirm_free(k, pin, {true, true}));
    CHECK(f.owner.finish(k, true, true) == Lifetime::End::Released);
}
#endif

}  // namespace

RAD_TEST_MAIN()
