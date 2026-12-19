/* brt_plan_test.cpp -- the BRT dry plan (win/brt/plan.h) against today's host admission, with no GPU.
 *
 * Each case builds the engine's plan figures (core/ppc/advise.h) by hand, as bring-up fills them
 * under --plan-only, and decides them twice on one captured snapshot: the reference
 * (place/host_admit.h, as expert_tier_admission calls it) and the candidate (the ledger's plan()).
 * Dense (no expert slot) and MoE spill side by side, insufficient pins and RAM, the known
 * one-sided differences (VRAM and the job object, which the reference does not admit), a stale plan
 * rechecked on fresh capacity, and a dry run that leaves no reservation. Boundary cases: a kernel
 * library's pins (charged in full, as the reference charges them), finite job ceilings, unbounded
 * and unknown readings, the store the ranks planned against its budget, and figures past int64.
 * The store's allocated size (Plan::ram_bytes, PlanInputs::store) against its expert payload
 * (RankFigures::ram): unaligned units and a held non-expert unit, a size not recorded, the busy-card
 * fallback's declined store, and allocations past int64.
 * The conversion from the engine's own types (engine_inputs): real rad::Config and rad::Plan, the
 * busy-card fit and its drop through mem/vram_fit.h's own functions, requested against effective
 * settings, the identity without credentials or directories, PCI addresses read strictly, a plan
 * read before the fit decision, the engine's recorded figures, and the result's borrowed lifetime.
 * The job object against the engine's own check (reference_job: admit_pool_commit's
 * job_limit_verdict): the card pools charged when they are hipMalloc memory or the backing is
 * unknown and not when they are virtual memory, the binding limit of a job's and a process's,
 * held reservations of concurrent starts, realized pools charged once, pools not recorded, and
 * sums past int64. The prefix tier charged once, as pinned, and the checkpoint and arena pins,
 * recorded or not.
 * The plan report (plan_report.h, brilliance.plan-report 1.0): the design fixtures' success and
 * refusal reproduced from typed facts, every output read strictly with rad::Json, a rank not planned
 * reported as null and never 0, paths, credentials and free text kept out, settings not captured
 * left null, the engine's verdict apart from the candidate with agreement only from compare(), and
 * malformed or contradictory facts refusing the whole report.
 * The checkpoint store's reservation bound (W2 G1, plan_capture.h checkpoint_reservation_bound)
 * against the engine's own auto sizing (rad::checkpoint_slots_auto) on a grid, a fixed count's
 * exact figure, every gap and unproved path failing closed, the exact-only capture figure and the
 * report left as they were, and the b5cb dense estimate bounded with its RAM sum still fitting.
 * The link from that bound to a grant (W2 G1, plan_capture.h tag_checkpoint_bound; cross14.md L1-L3):
 * one rank with the automatic in-RAM store and exactly checkpoint_pins missing tagged with three
 * changes from the capture's own facts, every other case returning no request; the b5cb dense
 * estimate through to_request, the link and the ledger at its RAM, commit and job-object edges; the
 * live slot cap; and the plan report's bytes unchanged with the link run.
 * The KV-stream host mirror (mirror15, arena14 C1): where KV streaming is possible it is listed
 * unknown and the pins are a lower bound, every other pin complete (zero checkpoints included);
 * the control without KV streaming unchanged; the grant and the live admission refused with
 * nothing changed; real rad::Config and the producer's own report.
 *
 * Nothing here reads the machine or reaches the device. */
#include "rad_test.h"
#include "brt/brt.h"
#include "brt/ledger.h"
#include "brt/plan.h"
#include "brt/plan_report.h"
#include "brt/plan_capture.h"
#if defined(_WIN32)
#include "brt/card_cover.h"
#include "brt/card_split.h"
#include "brt/card_inventory.h"
#include "brt/card_session.h"
#endif
#include "brt/card_extras.h"
#include "brt/card_request.h"
#include "place/host_admit.h"
#include "rad_core.h"
#include "mem/vram_fit.h"
#include "mem/prefix.h"
#include "place/planner.h"
#include "util/json.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {
namespace brt = brl::brt;
namespace hb = rad::hb;
namespace ppc = rad::ppc;

constexpr std::int64_t GiB = std::int64_t{1} << 30;
constexpr std::int64_t MiB = std::int64_t{1} << 20;

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

/* One card on pci-bus:3, a 34 GiB shared budget: a 32 GiB pin cap, 31 GiB after staging. Commit
 * is a byte count (the reference takes no unbounded reading); the job object is unbounded, as the
 * reference sets it. */
brt::Capacity snapshot(std::int64_t avail, std::uint64_t epoch, std::int64_t vram_free = 31 * GiB) {
    brt::Capacity c;
    c.machine.visible = c.machine.selected = 1;
    c.machine.shared_budget = hb::Bytes::known(34 * GiB);
    c.machine.ram_total = hb::Bytes::known(128 * GiB);
    c.machine.ram_avail = hb::Bytes::known(avail);
    c.machine.commit_avail = hb::Bytes::known(200 * GiB);
    c.machine.job_object = hb::Bytes::unbounded();
    c.cards = {{3, hb::Bytes::known(vram_free)}};
    c.epoch = epoch;
    return c;
}

/* A dense model on one card: no pinned pool, no RAM store, no routed expert anywhere. */
ppc::PlanFigures dense() {
    ppc::PlanFigures f;
    f.shape = "one";
    f.world = 1;
    ppc::RankFigures r;
    r.rank = 0;
    r.planned = true;
    r.bdf = "0000:03:00.0";
    r.weights_pool_bytes = 20 * GiB;
    r.kv_budget_bytes = 4 * GiB;
    r.arena_and_scratch_bytes = 1 * GiB;
    f.ranks.push_back(r);
    return f;
}

/* A routed model spilling experts: an 8 GiB pinned pool, a 1 GiB vision tower pinned once a
 * process, a 24 GiB RAM store, experts on every tier. */
ppc::PlanFigures moe_spill(std::int64_t pool = 8 * GiB) {
    ppc::PlanFigures f;
    f.shape = "one";
    f.world = 1;
    f.pins = pool + 1 * GiB;
    f.ram_store = 24 * GiB;
    ppc::RankFigures r;
    r.rank = 0;
    r.planned = true;
    r.pool_budget = pool;
    r.vram = 10 * GiB;
    r.pool = 6 * GiB;
    r.ram = 20 * GiB;
    r.drive = 30 * GiB;
    r.units_vram = 1200;
    r.units_off = 4800;
    r.bdf = "0000:03:00.0";
    r.weights_pool_bytes = 16 * GiB;
    r.kv_budget_bytes = 4 * GiB;
    r.arena_and_scratch_bytes = 1 * GiB;
    r.batch_and_tier_staging_bytes = 512 * MiB;
    r.expert_prefetch_bytes = 256 * MiB;
    f.ranks.push_back(r);
    return f;
}

/* Each rank's allocated store is recorded as its expert payload: every held unit a routed expert
 * and already RAD_ALIGN_UNIT-sized. The store cases below set it apart from the payload. The
 * hand-built figures pin no checkpoint slot and no host arena, and say so (recorded as 0); the
 * unrecorded case is plan_checkpoint_and_arena_pins_are_explicit. The card pools come from the
 * recorded figures (weights_pool_bytes + kv_budget_bytes) where they have them. */
brt::PlanInputs inputs(const ppc::PlanFigures& f, std::int64_t staging = 0, std::int64_t relay = 0) {
    brt::PlanInputs in;
    in.figures = &f;
    in.requested = {"one", 1, 1};
    in.cards = {{0, 3}};
    in.staging_pins = staging;
    in.relay_scratch = relay;
    for (const auto& r : f.ranks) in.store.push_back({r.rank, true, r.ram});
    in.checkpoint_pins = {true, 0};
    in.activation_pins = {true, 0};
    return in;
}

/* A Windows job object: `job` for every process together, `process` for each (-1: not set). */
rad::JobMemoryLimit job_limit(std::int64_t job, std::int64_t process = -1) {
    rad::JobMemoryLimit j;
    j.in_job = true;
    j.job = job;
    j.process = process;
    return j;
}

/* The snapshot inside that job: its binding limit, this process's private commit and how its card
 * pools are allocated. 64 GiB of free VRAM, so the card's room never decides these cases. */
brt::Capacity in_job(const rad::JobMemoryLimit& limit, std::int64_t commit, brt::PoolBacking backing,
                     std::uint64_t epoch, std::int64_t avail = 100 * GiB) {
    auto c = snapshot(avail, epoch, 64 * GiB);
    c.machine.job_object = hb::from_pin_limit(limit.binding());
    c.machine.process_commit = commit;
    c.pool_backing = backing;
    return c;
}

bool lists(const brt::DryPlan& p, const char* field, const char* reason) {
    for (const auto& u : p.unknowns)
        if (u.field == field && u.reason == reason) return true;
    return false;
}

struct Fixture {
    brt::Ledger ledger;
    Fixture() { ledger.open(1); }
};

TEST(plan_dense_has_no_expert_cost_and_matches_the_reference) {
    Fixture s;
    const auto f = dense();
    const auto in = inputs(f);
    const auto snap = snapshot(100 * GiB, s.ledger.epoch());
    const auto p = brt::dry_plan(s.ledger, 1, in, snap);
    CHECK(p.ok);
    CHECK(!p.layout_changed);
    CHECK_EQ(p.effective.shape, std::string("one"));
    REQUIRE(p.tiers.size() == std::size_t{1});
    const auto& t = p.tiers[0];
    CHECK_EQ(t.pinned, std::int64_t{0});   /* zero experts: no pool, no slot, no pinned line */
    CHECK_EQ(t.pageable, std::int64_t{0});
    CHECK_EQ(t.tier_vram + t.tier_pool + t.tier_ram + t.tier_drive + t.tier_mapped, std::int64_t{0});
    CHECK_EQ(t.misc, rad::kHostMiscAllowance);
    CHECK(t.vram_known);
    CHECK_EQ(t.vram_committed, 25 * GiB);
    CHECK_EQ(p.process_pins, std::int64_t{0});
    CHECK(p.unknowns.empty());
    const auto ref = brt::reference(in, snap);
    CHECK(ref.comparable);
    CHECK(ref.ok);
    CHECK_EQ(ref.peak, rad::kHostMiscAllowance);
    const auto c = brt::compare(ref, p);
    CHECK(c.agree);
    CHECK(c.difference.empty());
}

TEST(plan_moe_spill_charges_budgets_once_and_matches_the_reference) {
    Fixture s;
    const auto f = moe_spill();
    const auto in = inputs(f, 512 * MiB, 2 * GiB);
    const auto snap = snapshot(100 * GiB, s.ledger.epoch());
    const auto p = brt::dry_plan(s.ledger, 1, in, snap);
    REQUIRE(p.ok && !p.tiers.empty());
    const auto& t = p.tiers[0];
    /* The pool, the tower once and the staging; the store and the relayout inputs; the allowance. */
    CHECK_EQ(p.process_pins, 1 * GiB + 512 * MiB);
    CHECK_EQ(t.pinned, 8 * GiB + 1 * GiB + 512 * MiB);
    CHECK_EQ(t.pageable, 24 * GiB + 2 * GiB);
    CHECK_EQ(t.misc, rad::kHostMiscAllowance);
    /* The tiers are reported and not charged: the request is the budgets and nothing more. */
    CHECK_EQ(t.tier_pool, 6 * GiB);
    CHECK_EQ(t.tier_ram, 20 * GiB);
    CHECK_EQ(t.tier_drive, 30 * GiB);
    REQUIRE(p.request.ranks.size() == std::size_t{1});
    const auto& n = p.request.ranks[0];
    CHECK_EQ(n.pinned + n.pageable + n.misc, 9 * GiB + 512 * MiB + 26 * GiB + rad::kHostMiscAllowance);
    CHECK_EQ(n.vram_committed, 16 * GiB + 4 * GiB + 1 * GiB + 512 * MiB + 256 * MiB);
    CHECK_EQ(n.card, 3);
    const auto ref = brt::reference(in, snap);
    CHECK(ref.ok);
    CHECK_EQ(ref.peak, n.pinned + n.pageable + n.misc);   /* the same footprint, once */
    CHECK(brt::compare(ref, p).agree);
}

TEST(plan_insufficient_capacity_refuses_for_the_reference_reason) {
    Fixture s;
    /* RAM: 26 GiB pageable, 9.5 pinned and 8 misc against 40 GiB Available leave less than 6 GiB. */
    {
        const auto f = moe_spill();
        const auto in = inputs(f, 512 * MiB, 2 * GiB);
        const auto snap = snapshot(40 * GiB, s.ledger.epoch());
        const auto p = brt::dry_plan(s.ledger, 1, in, snap);
        const auto ref = brt::reference(in, snap);
        CHECK(!p.ok);
        CHECK_EQ(p.code, std::string("host-floor"));
        CHECK(!ref.ok);
        CHECK_EQ(ref.code, std::string("host-floor"));
        CHECK(brt::compare(ref, p).agree);
    }
    /* Pins: a 40 GiB pool past the 31 GiB left of the cap after staging. */
    {
        const auto f = moe_spill(40 * GiB);
        const auto in = inputs(f);
        const auto snap = snapshot(120 * GiB, s.ledger.epoch());
        const auto p = brt::dry_plan(s.ledger, 1, in, snap);
        const auto ref = brt::reference(in, snap);
        CHECK_EQ(p.code, std::string("proc-cap"));
        CHECK_EQ(ref.code, std::string("proc-cap"));
        CHECK(has(p.text, "host memory check [proc-cap]"));
        CHECK(brt::compare(ref, p).agree);
    }
    /* Unknown RAM: both refuse, neither reads it as zero. */
    {
        const auto f = dense();
        const auto in = inputs(f);
        auto snap = snapshot(100 * GiB, s.ledger.epoch());
        snap.machine.ram_avail = hb::Bytes::unknown();
        const auto p = brt::dry_plan(s.ledger, 1, in, snap);
        const auto ref = brt::reference(in, snap);
        CHECK(!p.ok);
        CHECK(!ref.ok);
        CHECK_EQ(p.code, std::string("unknown-ram"));
        CHECK(brt::compare(ref, p).agree);
    }
}

TEST(plan_vram_is_the_one_known_difference) {
    Fixture s;
    const auto f = dense();
    const auto in = inputs(f);
    const auto snap = snapshot(100 * GiB, s.ledger.epoch(), 10 * GiB);   /* 25 GiB asked, 10 free */
    const auto p = brt::dry_plan(s.ledger, 1, in, snap);
    const auto ref = brt::reference(in, snap);
    CHECK(!p.ok);
    CHECK_EQ(p.code, std::string("vram"));
    CHECK(ref.ok);   /* the reference has no VRAM admission at this layer */
    const auto c = brt::compare(ref, p);
    CHECK(!c.agree);
    CHECK(has(c.difference, "reference admits, candidate refuses [vram]"));
    /* An unread card is admitted and listed, never read as zero. */
    auto unread = snapshot(100 * GiB, s.ledger.epoch());
    unread.cards[0].vram_free = hb::Bytes::unknown();
    const auto q = brt::dry_plan(s.ledger, 1, in, unread);
    CHECK(q.ok);
    REQUIRE(q.unknowns.size() == std::size_t{1});
    CHECK_EQ(q.unknowns[0].reason, std::string("vram-not-read"));
}

TEST(plan_invalid_vram_cannot_become_an_unmeasured_request) {
    Fixture s;
    const auto snap = snapshot(100 * GiB, s.ledger.epoch());
    const auto generation = s.ledger.generation();
    auto f = dense();
    auto& r = f.ranks[0];
    for (auto field : {&r.weights_pool_bytes, &r.kv_budget_bytes, &r.arena_and_scratch_bytes,
                       &r.batch_and_tier_staging_bytes, &r.expert_prefetch_bytes}) {
        const auto original = *field;
        *field = -1;
        const auto p = brt::dry_plan(s.ledger, 1, inputs(f), snap);
        CHECK(!p.ok && p.code == "invalid");
        CHECK(p.request.ranks.empty());
        *field = original;
    }
    r.expert_prefetch_bytes = INT64_MAX - 25 * GiB;
    const auto limit = brt::dry_plan(s.ledger, 1, inputs(f), snap);
    CHECK(!limit.ok && limit.code == "vram");
    ++r.expert_prefetch_bytes;
    const auto overflow = brt::dry_plan(s.ledger, 1, inputs(f), snap);
    CHECK(!overflow.ok && overflow.code == "overflow");
    CHECK(overflow.request.ranks.empty());
    CHECK_EQ(s.ledger.generation(), generation);
}

TEST(plan_dry_run_reserves_nothing) {
    Fixture s;
    const auto g = s.ledger.generation();
    const auto e = s.ledger.epoch();
    const auto f = moe_spill();
    const auto in = inputs(f, 512 * MiB, 2 * GiB);
    for (std::int64_t avail : {100 * GiB, 40 * GiB}) {   /* admitted, then refused */
        const auto p = brt::dry_plan(s.ledger, 1, in, snapshot(avail, e));
        CHECK_EQ(p.admission.id, brt::ReservationId{0});
    }
    CHECK_EQ(s.ledger.generation(), g);
    CHECK_EQ(s.ledger.epoch(), e);
    CHECK_EQ(s.ledger.totals().pins(), std::int64_t{0});
    CHECK(s.ledger.view().reservations.empty());
}

TEST(plan_stale_plan_is_rechecked_on_fresh_capacity) {
    Fixture s;
    s.ledger.open(2);
    const auto f = moe_spill();
    const auto in = inputs(f, 512 * MiB, 2 * GiB);
    const auto p = brt::dry_plan(s.ledger, 1, in, snapshot(100 * GiB, s.ledger.epoch()));
    CHECK(p.ok);
    /* Another session takes 25 GiB of pins after the plan: the plan is now stale. */
    brt::Request other;
    other.what = "other model";
    brt::RankNeed n;
    n.card = 3;
    n.pinned = 25 * GiB;
    other.ranks.push_back(n);
    CHECK(s.ledger.reserve(2, other, snapshot(100 * GiB, s.ledger.epoch()), 0).ok);
    CHECK(s.ledger.generation() != p.generation);
    /* The plan said yes; the admission decides again and refuses, with nothing granted. */
    const auto a = s.ledger.reserve(1, p.request, snapshot(100 * GiB, s.ledger.epoch()), p.generation);
    CHECK(!a.ok);
    CHECK_EQ(a.code, std::string("proc-cap"));
    CHECK_EQ(s.ledger.totals().pins(), 25 * GiB);
    /* A reading from before the latest realize() is refused as stale, plan or not. */
    const auto old_epoch = s.ledger.epoch();
    std::string why;
    REQUIRE(s.ledger.view().reservations.size() == std::size_t{1});
    const auto id = s.ledger.view().reservations.front().id;
    CHECK(s.ledger.realize(brt::Realization{.session = 2, .id = id, .rank = 0, .kind = brt::Kind::Pinned,
                                            .bytes = 1 * GiB, .event = "pool"},
                           &why));
    const auto q = brt::dry_plan(s.ledger, 1, in, snapshot(100 * GiB, old_epoch));
    CHECK(!q.ok);
    CHECK_EQ(q.code, std::string("stale-capacity"));
    /* Once the other session lets go, the same plan is revalidated and admitted on fresh capacity. */
    CHECK(s.ledger.retire(brt::Caller{2}, id, &why));
    const auto b = s.ledger.reserve(1, p.request, snapshot(100 * GiB, s.ledger.epoch()), p.generation);
    CHECK(b.ok);
    CHECK(b.revalidated);
}

TEST(plan_unknowns_layout_and_refusals_are_explicit) {
    Fixture s;
    /* One rank process of a TP2 job: no VRAM figures (tp > 1), no card selected. */
    ppc::PlanFigures f = moe_spill();
    f.shape = "ppc";
    f.world = 2;
    f.ranks[0].rank = 1;
    f.ranks[0].weights_pool_bytes = 0;
    brt::PlanInputs in;
    in.figures = &f;
    in.requested = {"one", 2, 2};
    in.store = {{1, true, 20 * GiB}};
    const auto p = brt::dry_plan(s.ledger, 1, in, snapshot(100 * GiB, s.ledger.epoch()));
    CHECK(p.ok);
    CHECK(p.layout_changed);
    CHECK_EQ(p.effective.shape, std::string("ppc"));
    CHECK_EQ(p.effective.ranks, 1);
    CHECK_EQ(p.requested.ranks, 2);
    /* Corrected expectation: these inputs never recorded the rank's card pools or the checkpoint
     * and arena pins either. The two unknowns asserted before were not all of them; the other three
     * are said now, and none changes this verdict (no job object binds here). */
    REQUIRE(p.unknowns.size() == std::size_t{5});
    CHECK_EQ(p.unknowns[0].reason, std::string("card-not-selected"));
    CHECK_EQ(p.unknowns[1].reason, std::string("vram-figures-not-recorded"));
    CHECK(lists(p, "ranks[1].vram_pools", "vram-pools-not-recorded"));
    CHECK(lists(p, "checkpoint_pins", "pin-not-recorded"));
    CHECK(lists(p, "activation_pins", "pin-not-recorded"));
    CHECK(p.pins_lower_bound);
    CHECK_EQ(p.request.ranks[0].vram_committed, std::int64_t{0});
    CHECK(!p.request.ranks[0].vram_pools_known);
    /* Refusals before the ledger is asked. */
    brt::PlanInputs none;
    CHECK_EQ(brt::dry_plan(s.ledger, 1, none, snapshot(100 * GiB, s.ledger.epoch())).code, std::string("no-figures"));
    in.requested.world = 4;
    CHECK_EQ(brt::dry_plan(s.ledger, 1, in, snapshot(100 * GiB, s.ledger.epoch())).code,
             std::string("layout-mismatch"));
    in.requested.world = 2;
    f.ranks[0].planned = false;
    f.refusal = "the weights pool is 3 GiB short";
    const auto r = brt::dry_plan(s.ledger, 1, in, snapshot(100 * GiB, s.ledger.epoch()));
    CHECK_EQ(r.code, std::string("not-planned"));
    CHECK(has(r.text, "3 GiB short"));
    f.ranks[0].planned = true;
    f.pins = 1 * GiB;   /* less than the pool it holds */
    CHECK_EQ(brt::dry_plan(s.ledger, 1, in, snapshot(100 * GiB, s.ledger.epoch())).code, std::string("invalid"));
    /* An unbounded reading has no legacy form: the reference says so instead of guessing. */
    f.pins = 9 * GiB;
    auto unb = snapshot(100 * GiB, s.ledger.epoch());
    unb.machine.commit_avail = hb::Bytes::unbounded();
    const auto ref = brt::reference(in, unb);
    CHECK(!ref.comparable);
    CHECK(!brt::compare(ref, brt::dry_plan(s.ledger, 1, in, unb)).agree);
}

TEST(plan_library_pins_are_charged_in_full_where_the_reference_refuses) {
    /* 31 GiB of pin room after staging, less a kernel library's pins in full. The plan pins its pool
     * and the 1 GiB tower: exactly the room is admitted by both, one byte more is refused by both.
     * With only the live pin path's 2 GiB allowance the candidate would admit up to 2 GiB past the
     * reference here (the 0.5, 1.5 and 2 GiB rows); the dry plan and reserve() now refuse with it. */
    Fixture s;
    for (std::int64_t lib : {GiB / 2, 3 * GiB / 2, 2 * GiB, 3 * GiB}) {
        auto snap = snapshot(120 * GiB, s.ledger.epoch());
        snap.lib_pinned = lib;
        const std::int64_t room = 31 * GiB - lib;
        for (std::int64_t over : {std::int64_t{0}, std::int64_t{1}}) {
            const auto f = moe_spill(room - 1 * GiB + over);
            const auto in = inputs(f);
            const auto p = brt::dry_plan(s.ledger, 1, in, snap);
            const auto ref = brt::reference(in, snap);
            CHECK(ref.comparable);
            CHECK(ref.ok == (over == 0));
            CHECK(p.ok == (over == 0));
            CHECK(brt::compare(ref, p).agree);
            if (over == 0) continue;
            CHECK_EQ(ref.code, std::string("proc-cap"));
            CHECK_EQ(p.code, std::string("proc-cap"));
            /* The live admission decides as the dry one, and a refusal leaves no trace. */
            CHECK_EQ(s.ledger.reserve(1, p.request, snap, p.generation).code, std::string("proc-cap"));
            CHECK(s.ledger.view().reservations.empty());
        }
    }
    /* Engine and library pins together are one charge: 1 GiB each leaves 29 GiB. */
    auto both = snapshot(120 * GiB, s.ledger.epoch());
    both.engine_pinned = 1 * GiB;
    both.lib_pinned = 1 * GiB;
    const auto fit = moe_spill(28 * GiB);
    const auto past = moe_spill(28 * GiB + 1);
    CHECK(brt::dry_plan(s.ledger, 1, inputs(fit), both).ok);
    CHECK(brt::reference(inputs(fit), both).ok);
    CHECK_EQ(brt::dry_plan(s.ledger, 1, inputs(past), both).code, std::string("proc-cap"));
    CHECK_EQ(brt::reference(inputs(past), both).code, std::string("proc-cap"));
}

TEST(plan_job_object_charges_the_card_pools_as_the_engine_does) {
    /* Corrected (audit F1). This case used to assert that the candidate ADMITS when the job's room
     * past the private commit is exactly the 9.5 GiB of pins. The engine's own check refuses it:
     * admit_pool_commit charges every rank's weights pool and KV budget (16 + 4 = 20 GiB here) to
     * the job beside the pins whenever the pools are hipMalloc memory (!VMem::supported(): every
     * multi-card process and every PPC rank by default). Hand figures, 40 GiB limit:
     *   hipMalloc       need = commit + 20 + 9.5: the boundary is a commit of 10.5 GiB
     *   virtual memory  need = commit + 9.5:      the boundary is a commit of 30.5 GiB
     *   unknown         charged as hipMalloc */
    Fixture s;
    const auto f = moe_spill();
    const auto in = inputs(f, 512 * MiB, 2 * GiB);
    const std::int64_t pins = 9 * GiB + 512 * MiB, pools = 20 * GiB, limit = 40 * GiB;
    const auto lim = job_limit(limit);
    const auto e = s.ledger.epoch();
    {
        const auto p = brt::dry_plan(s.ledger, 1, in, snapshot(100 * GiB, e));
        REQUIRE(p.ok && p.tiers.size() == std::size_t{1});
        CHECK(p.tiers[0].vram_pools_known);
        CHECK_EQ(p.tiers[0].vram_pools, pools);   /* not the card's 21.75 GiB of committed VRAM */
        CHECK_EQ(p.request.ranks[0].vram_pools, pools);
    }
    /* The audit's counterexample: room for exactly the pins, hipMalloc pools. */
    auto hip = in_job(lim, limit - pins, brt::PoolBacking::HipMalloc, e);
    const auto p = brt::dry_plan(s.ledger, 1, in, hip);
    const auto job = brt::reference_job(in, lim, hip, true);
    CHECK(job.comparable);
    CHECK(!p.ok);
    CHECK_EQ(p.code, std::string("job-object"));
    CHECK(!job.ok);
    CHECK_EQ(job.code, std::string("job-object"));
    CHECK_EQ(job.peak, pins + pools);
    CHECK(brt::compare(job, p).agree);
    /* The host references set the job object unbounded: by design they admit, a one-sided difference. */
    const auto host = brt::reference(in, hip);
    CHECK(host.ok);
    CHECK(has(brt::compare(host, p).difference, "reference admits, candidate refuses [job-object]"));
    CHECK(brt::reference_from_plans(in, hip).ok);
    /* The hipMalloc boundary: room for the pools and the pins exactly, then one byte less. */
    hip.machine.process_commit = limit - pins - pools;
    CHECK(brt::dry_plan(s.ledger, 1, in, hip).ok);
    CHECK(brt::reference_job(in, lim, hip, true).ok);
    hip.machine.process_commit += 1;
    CHECK_EQ(brt::dry_plan(s.ledger, 1, in, hip).code, std::string("job-object"));
    CHECK_EQ(brt::reference_job(in, lim, hip, true).code, std::string("job-object"));
    /* Virtual memory: the pools are not charged; the old boundary holds, exactly. */
    auto vmm = in_job(lim, limit - pins, brt::PoolBacking::VirtualMemory, e);
    const auto pv = brt::dry_plan(s.ledger, 1, in, vmm);
    const auto jv = brt::reference_job(in, lim, vmm, false);
    CHECK(pv.ok);
    CHECK(jv.ok);
    CHECK_EQ(jv.peak, pins);
    CHECK(brt::compare(jv, pv).agree);
    vmm.machine.process_commit += 1;
    CHECK_EQ(brt::dry_plan(s.ledger, 1, in, vmm).code, std::string("job-object"));
    CHECK_EQ(brt::reference_job(in, lim, vmm, false).code, std::string("job-object"));
    /* A reference told the other backing than the snapshot's is not the same decision. */
    CHECK(!brt::reference_job(in, lim, vmm, true).comparable);
    CHECK(!brt::reference_job(in, lim, hip, false).comparable);
    /* Unknown backing is charged as hipMalloc: it refuses at the virtual-memory boundary, where the
     * engine with virtual memory would admit (one-sided), and agrees with the hipMalloc engine. */
    auto unk = in_job(lim, limit - pins, brt::PoolBacking::Unknown, e);
    const auto pu = brt::dry_plan(s.ledger, 1, in, unk);
    CHECK_EQ(pu.code, std::string("job-object"));
    CHECK(brt::reference_job(in, lim, unk, false).ok);
    CHECK(has(brt::compare(brt::reference_job(in, lim, unk, false), pu).difference,
              "reference admits, candidate refuses [job-object]"));
    CHECK(brt::compare(brt::reference_job(in, lim, unk, true), pu).agree);
    unk.machine.process_commit = limit - pins - pools;
    CHECK(brt::dry_plan(s.ledger, 1, in, unk).ok);
    /* A finite job object with no commit reading is refused by both, never read as 0. */
    hip.machine.process_commit = -1;
    CHECK_EQ(brt::dry_plan(s.ledger, 1, in, hip).code, std::string("job-object"));
    CHECK_EQ(brt::reference_job(in, lim, hip, true).code, std::string("job-object"));
    CHECK(brt::reference(in, hip).ok);
    /* No limit at all: nothing to charge, whatever the commit. */
    const auto none = job_limit(-1);
    const auto free_run = in_job(none, 500 * GiB, brt::PoolBacking::HipMalloc, e);
    CHECK(free_run.machine.job_object == hb::Bytes::unbounded());
    CHECK(brt::dry_plan(s.ledger, 1, in, free_run).ok);
    CHECK(brt::reference_job(in, none, free_run, true).ok);
    /* The process-per-card job's pin room: exactly the pins admitted, one byte less refused. */
    auto room = snapshot(100 * GiB, e);
    room.job_pin_room = hb::Bytes::known(pins);
    CHECK(brt::dry_plan(s.ledger, 1, in, room).ok);
    room.job_pin_room = hb::Bytes::known(pins - 1);
    CHECK_EQ(brt::dry_plan(s.ledger, 1, in, room).code, std::string("job-limit"));
    CHECK(brt::reference(in, room).ok);
}

TEST(plan_job_object_binds_at_the_smaller_of_the_jobs_and_the_process_limit) {
    /* JobMemoryLimit::binding(): the job's limit for all its processes, the limit for each process,
     * or the smaller of the two. Every form below binds at 40 GiB; the hipMalloc boundary is a
     * commit of 40 - 9.5 - 20 = 10.5 GiB. */
    Fixture s;
    const auto f = moe_spill();
    const auto in = inputs(f, 512 * MiB, 2 * GiB);
    const std::int64_t edge = 40 * GiB - (9 * GiB + 512 * MiB) - 20 * GiB;
    for (const auto& lim : {job_limit(40 * GiB), job_limit(-1, 40 * GiB), job_limit(60 * GiB, 40 * GiB),
                            job_limit(40 * GiB, 60 * GiB)}) {
        CHECK_EQ(lim.binding(), 40 * GiB);
        auto c = in_job(lim, edge, brt::PoolBacking::HipMalloc, s.ledger.epoch());
        CHECK(brt::dry_plan(s.ledger, 1, in, c).ok);
        CHECK(brt::compare(brt::reference_job(in, lim, c, true), brt::dry_plan(s.ledger, 1, in, c)).agree);
        c.machine.process_commit += 1;
        const auto p = brt::dry_plan(s.ledger, 1, in, c);
        CHECK_EQ(p.code, std::string("job-object"));
        CHECK(brt::compare(brt::reference_job(in, lim, c, true), p).agree);
    }
    /* A snapshot carrying the job's 60 GiB while the process is held to 40 is not the engine's
     * decision: the reference says so, and the candidate would decide on the wrong limit. */
    const auto both = job_limit(60 * GiB, 40 * GiB);
    auto wrong = in_job(job_limit(60 * GiB), edge + 1, brt::PoolBacking::HipMalloc, s.ledger.epoch());
    CHECK(!brt::reference_job(in, both, wrong, true).comparable);
    CHECK(brt::dry_plan(s.ledger, 1, in, wrong).ok);   /* why the snapshot must carry binding() */
}

TEST(plan_job_object_holds_concurrent_reservations_and_charges_realized_pools_once) {
    /* Session 2 holds a granted, not yet allocated start (9.5 GiB of pins, 20 GiB of pools); session 1
     * plans the same start. A 10 GiB commit, hipMalloc pools: 10 + (20 + 20) + 9.5 held + 9.5 new =
     * 69 GiB. The engine's own check sees one start alone (39.5 GiB), so it admits below that. */
    Fixture s;
    s.ledger.open(2);
    const auto f = moe_spill();
    const auto in = inputs(f, 512 * MiB, 2 * GiB);
    const std::int64_t commit = 10 * GiB, held = 69 * GiB;
    auto cap = [&](std::int64_t limit, std::int64_t c, brt::PoolBacking b) {
        return in_job(job_limit(limit), c, b, s.ledger.epoch(), 150 * GiB);
    };
    const auto p2 = brt::dry_plan(s.ledger, 2, in, cap(held, commit, brt::PoolBacking::HipMalloc));
    REQUIRE(p2.ok);
    const auto a2 = s.ledger.reserve(2, p2.request, cap(held, commit, brt::PoolBacking::HipMalloc), p2.generation);
    REQUIRE(a2.ok);
    CHECK_EQ(s.ledger.totals().held[static_cast<std::size_t>(brt::Kind::VramPools)], 20 * GiB);
    CHECK(brt::dry_plan(s.ledger, 1, in, cap(held, commit, brt::PoolBacking::HipMalloc)).ok);
    const auto under = cap(held - 1, commit, brt::PoolBacking::HipMalloc);
    const auto p1 = brt::dry_plan(s.ledger, 1, in, under);
    CHECK_EQ(p1.code, std::string("job-object"));
    const auto alone = brt::reference_job(in, job_limit(held - 1), under, true);
    CHECK(alone.ok);   /* one-sided: the engine's check has no concurrent start */
    CHECK(!brt::compare(alone, p1).agree);
    /* reserve() decides the same on the same reading and leaves no trace when it refuses. */
    CHECK_EQ(s.ledger.reserve(1, p1.request, under, p1.generation).code, std::string("job-object"));
    CHECK_EQ(s.ledger.view().reservations.size(), std::size_t{1});
    /* Virtual memory: held pools are not charged, held pins are: 10 + 9.5 + 9.5 = 29 GiB. */
    CHECK(brt::dry_plan(s.ledger, 1, in, cap(29 * GiB, commit, brt::PoolBacking::VirtualMemory)).ok);
    CHECK_EQ(brt::dry_plan(s.ledger, 1, in, cap(29 * GiB - 1, commit, brt::PoolBacking::VirtualMemory)).code,
             std::string("job-object"));
    /* Realizing the card's room does not release the commit charge: they are separate kinds. */
    std::string why;
    REQUIRE(s.ledger.realize(brt::Realization{.session = 2, .id = a2.id, .rank = 0, .kind = brt::Kind::VramCommitted,
                                              .bytes = 16 * GiB + 4 * GiB + 1 * GiB + 768 * MiB,
                                              .event = "weights-kv-pools/vram"},
                             &why));
    CHECK_EQ(s.ledger.totals().held[static_cast<std::size_t>(brt::Kind::VramPools)], 20 * GiB);
    CHECK_EQ(brt::dry_plan(s.ledger, 1, in, cap(held - 1, commit, brt::PoolBacking::HipMalloc)).code,
             std::string("job-object"));
    /* The pools allocated: they leave the ledger for process_commit (10 + 20 = 30 GiB in the fresh
     * reading). The boundary does not move, so they are charged once, not twice. */
    const auto before = s.ledger.epoch();
    REQUIRE(s.ledger.realize(brt::Realization{.session = 2, .id = a2.id, .rank = 0, .kind = brt::Kind::VramPools,
                                              .bytes = 20 * GiB, .event = "weights-kv-pools/commit"},
                             &why));
    CHECK_EQ(s.ledger.totals().held[static_cast<std::size_t>(brt::Kind::VramPools)], std::int64_t{0});
    CHECK(brt::dry_plan(s.ledger, 1, in, cap(held, commit + 20 * GiB, brt::PoolBacking::HipMalloc)).ok);
    CHECK_EQ(brt::dry_plan(s.ledger, 1, in, cap(held - 1, commit + 20 * GiB, brt::PoolBacking::HipMalloc)).code,
             std::string("job-object"));
    /* A reading from before that realize() may lack the pools in its commit: refused as stale. */
    auto stale = cap(held, commit, brt::PoolBacking::HipMalloc);
    stale.epoch = before;
    CHECK_EQ(brt::dry_plan(s.ledger, 1, in, stale).code, std::string("stale-capacity"));
    /* Both held now: session 1's grant is charged against a third start the same way. */
    const auto fresh = cap(held, commit + 20 * GiB, brt::PoolBacking::HipMalloc);
    const auto q = brt::dry_plan(s.ledger, 1, in, fresh);
    REQUIRE(q.ok);
    REQUIRE(s.ledger.reserve(1, q.request, fresh, q.generation).ok);
    CHECK_EQ(s.ledger.totals().held[static_cast<std::size_t>(brt::Kind::VramPools)], 20 * GiB);
}

TEST(plan_card_pools_not_recorded_are_never_read_as_zero) {
    Fixture s;
    const auto e = s.ledger.epoch();
    /* A rank whose figures carry no VRAM budgets (more than one card, or a PPC rank) and no entry. */
    auto f = moe_spill();
    f.ranks[0].weights_pool_bytes = 0;
    auto in = inputs(f, 512 * MiB, 2 * GiB);
    const auto lim = job_limit(1000 * GiB);
    const auto p = brt::dry_plan(s.ledger, 1, in, snapshot(100 * GiB, e));
    CHECK(p.ok);   /* no job object: nothing to charge them against */
    CHECK(lists(p, "ranks[0].vram_pools", "vram-pools-not-recorded"));
    CHECK(!p.tiers[0].vram_pools_known);
    CHECK(!p.request.ranks[0].vram_pools_known);
    /* A binding job object, however large, with pools that may be hipMalloc: refused, never 0. */
    for (const auto b : {brt::PoolBacking::HipMalloc, brt::PoolBacking::Unknown}) {
        const auto r = brt::dry_plan(s.ledger, 1, in, in_job(lim, 1 * GiB, b, e));
        CHECK_EQ(r.code, std::string("job-object"));
        CHECK(has(r.text, "not recorded"));
    }
    CHECK(!brt::reference_job(in, lim, in_job(lim, 1 * GiB, brt::PoolBacking::HipMalloc, e), true).comparable);
    /* Virtual memory: the pools are not the job's, and the engine does not read them either. */
    const auto vmm = in_job(lim, 1 * GiB, brt::PoolBacking::VirtualMemory, e);
    CHECK(brt::dry_plan(s.ledger, 1, in, vmm).ok);
    CHECK(brt::compare(brt::reference_job(in, lim, vmm, false), brt::dry_plan(s.ledger, 1, in, vmm)).agree);
    /* Recorded by an entry: charged, and the boundary matches the engine's (1 + 20 + 9.5 GiB). */
    in.vram_pools = {{0, true, 20 * GiB}};
    auto edge = in_job(job_limit(30 * GiB + 512 * MiB), 1 * GiB, brt::PoolBacking::HipMalloc, e);
    const auto pe = brt::dry_plan(s.ledger, 1, in, edge);
    CHECK(pe.ok);
    CHECK(!lists(pe, "ranks[0].vram_pools", "vram-pools-not-recorded"));
    CHECK(brt::compare(brt::reference_job(in, job_limit(30 * GiB + 512 * MiB), edge, true), pe).agree);
    edge.machine.process_commit += 1;
    CHECK(brt::compare(brt::reference_job(in, job_limit(30 * GiB + 512 * MiB), edge, true),
                       brt::dry_plan(s.ledger, 1, in, edge)).agree);
    CHECK_EQ(brt::dry_plan(s.ledger, 1, in, edge).code, std::string("job-object"));
    /* An entry marked not known falls back to the figures, which have none. */
    in.vram_pools = {{0, false, 20 * GiB}};
    CHECK(lists(brt::dry_plan(s.ledger, 1, in, snapshot(100 * GiB, e)), "ranks[0].vram_pools",
                "vram-pools-not-recorded"));
    /* Entries that are not one per rank of the figures, or negative, or disagree with the recorded
     * figures: invalid, and not compared. */
    for (const auto& bad : {std::vector<brt::VramPools>{{5, true, 0}},
                            std::vector<brt::VramPools>{{0, true, GiB}, {0, true, GiB}},
                            std::vector<brt::VramPools>{{0, true, -1}}}) {
        in.vram_pools = bad;
        CHECK_EQ(brt::dry_plan(s.ledger, 1, in, snapshot(100 * GiB, e)).code, std::string("invalid"));
        CHECK(!brt::reference_job(in, lim, in_job(lim, 1 * GiB, brt::PoolBacking::HipMalloc, e), true).comparable);
    }
    const auto g = moe_spill();   /* records 16 + 4 GiB */
    auto ig = inputs(g);
    ig.vram_pools = {{0, true, 19 * GiB}};
    CHECK_EQ(brt::dry_plan(s.ledger, 1, ig, snapshot(100 * GiB, e)).code, std::string("invalid"));
    CHECK(!brt::reference_job(ig, lim, in_job(lim, 1 * GiB, brt::PoolBacking::HipMalloc, e), true).comparable);
    ig.vram_pools = {{0, true, 20 * GiB}};
    CHECK(brt::dry_plan(s.ledger, 1, ig, snapshot(100 * GiB, e)).ok);
    /* A raw request that says "not recorded" and a size at once is not a request. */
    brt::Request raw;
    brt::RankNeed n;
    n.vram_pools = 1;
    n.vram_pools_known = false;
    raw.ranks.push_back(n);
    CHECK_EQ(s.ledger.plan(1, raw, snapshot(100 * GiB, e)).code, std::string("invalid"));
    /* Held while unknown: another session's grant made with no job object binding keeps refusing
     * job-object admissions of this process until it is retired, unless the pools are virtual memory. */
    s.ledger.open(2);
    in.vram_pools.clear();
    /* A zero cannot erase the remaining KV, scratch or staging figures. Keep the pool sizes
     * unknown and record the full commitment separately for this grant. */
    in.vram = {{0, true, 0}};
    CHECK_EQ(brt::dry_plan(s.ledger, 2, in, snapshot(100 * GiB, e)).code, std::string("invalid"));
    in.vram = {{0, true, 21 * GiB + 768 * MiB}};
    const auto u = brt::dry_plan(s.ledger, 2, in, snapshot(100 * GiB, e));
    REQUIRE(u.ok);
    const auto held = s.ledger.reserve(2, u.request, snapshot(100 * GiB, e), u.generation);
    REQUIRE(held.ok);
    REQUIRE(s.ledger.realize(brt::Realization{.session = 2, .id = held.id, .rank = 0,
                                             .kind = brt::Kind::VramCommitted, .bytes = 21 * GiB + 768 * MiB,
                                             .event = "card"}, nullptr));
    CHECK_EQ(s.ledger.totals().vram_pools_unknown, std::size_t{1});
    const auto known = inputs(g);
    const auto bound = in_job(lim, 1 * GiB, brt::PoolBacking::HipMalloc, s.ledger.epoch());
    const auto blocked = brt::dry_plan(s.ledger, 1, known, bound);
    CHECK_EQ(blocked.code, std::string("job-object"));
    CHECK(has(blocked.text, "held line"));
    CHECK(brt::dry_plan(s.ledger, 1, known, in_job(lim, 1 * GiB, brt::PoolBacking::VirtualMemory,
                                                    s.ledger.epoch())).ok);
    std::string why;
    REQUIRE(s.ledger.retire(brt::Caller{2}, held.id, &why));
    CHECK_EQ(s.ledger.totals().vram_pools_unknown, std::size_t{0});
    CHECK(brt::dry_plan(s.ledger, 1, known, in_job(lim, 1 * GiB, brt::PoolBacking::HipMalloc, s.ledger.epoch())).ok);
}

TEST(plan_card_pools_past_int64_refuse_and_are_not_compared) {
    Fixture s;
    const auto e = s.ledger.epoch();
    /* Two ranks with no recorded VRAM budgets whose entries sum past int64. */
    auto f = moe_spill();
    f.ranks[0].weights_pool_bytes = 0;
    ppc::RankFigures r1 = f.ranks[0];
    r1.rank = 1;
    f.ranks.push_back(r1);
    f.world = 2;
    f.pins = 2 * 8 * GiB + 1 * GiB;
    auto in = inputs(f);
    in.requested = {"one", 2, 2};
    in.vram_pools = {{0, true, INT64_MAX / 2 + 1}, {1, true, INT64_MAX / 2 + 1}};
    const auto lim = job_limit(1000 * GiB);
    for (const auto b : {brt::PoolBacking::HipMalloc, brt::PoolBacking::VirtualMemory})
        CHECK_EQ(brt::dry_plan(s.ledger, 1, in, in_job(lim, 1 * GiB, b, e)).code, std::string("overflow"));
    CHECK(!brt::reference_job(in, lim, in_job(lim, 1 * GiB, brt::PoolBacking::HipMalloc, e), true).comparable);
    /* Held and requested together past int64. Corrected inputs (review N1): the pools were given
     * with a recorded committed VRAM of 0, which the ledger now refuses as invalid (pools are part
     * of committed VRAM). The premise is kept by committing the same bytes on card 3, whose reading
     * holds them, so the held pools are as large as before and the sum that overflows is still the
     * card pools' (its text says so), decided before any card is compared. */
    s.ledger.open(2);
    brt::Request big;
    brt::RankNeed n;
    n.card = 3;
    n.vram_pools = INT64_MAX - 1;
    n.vram_committed = INT64_MAX - 1;
    big.ranks.push_back(n);
    REQUIRE(s.ledger.reserve(2, big, snapshot(100 * GiB, e, INT64_MAX - 1), 0).ok);   /* no job object binds */
    brt::Request two;
    n.vram_pools = 2;
    n.vram_committed = 2;
    two.ranks.push_back(n);
    const brt::Admission past = s.ledger.plan(1, two, snapshot(100 * GiB, s.ledger.epoch(), INT64_MAX));
    CHECK_EQ(past.code, std::string("overflow"));
    CHECK(has(past.text, "card pools"));
    /* A commit so large that the engine's own sum would wrap: not comparable; the candidate refuses. */
    const auto g = moe_spill();
    const auto ig = inputs(g);
    Fixture t;
    const auto huge = in_job(lim, INT64_MAX - 1 * GiB, brt::PoolBacking::HipMalloc, t.ledger.epoch());
    CHECK(!brt::reference_job(ig, lim, huge, true).comparable);
    CHECK_EQ(brt::dry_plan(t.ledger, 1, ig, huge).code, std::string("job-object"));
}

TEST(plan_bounds_n3_a_recorded_kv_budget_bounds_a_known_pools_entry) {
    /* Review N3. Figures with no weights pool (weights_pool_bytes 0: not recorded) still record the
     * KV budget, which the card pools include. A known entry below it is invalid in the dry plan and
     * the preflight, and the engine's own job check is not comparable on it; at or above it, it is
     * charged as before. No entry, or one marked not known, stays not recorded (never read as 0). */
    Fixture s;
    const auto e = s.ledger.epoch();
    auto f = moe_spill();
    f.ranks[0].weights_pool_bytes = 0;
    f.ranks[0].kv_budget_bytes = 8 * GiB;
    auto in = inputs(f);
    const auto lim = job_limit(1000 * GiB);
    const auto hip = in_job(lim, 1 * GiB, brt::PoolBacking::HipMalloc, e);
    for (const std::int64_t bad : {std::int64_t{0}, 8 * GiB - 1}) {
        in.vram_pools = {{0, true, bad}};
        const auto p = brt::dry_plan(s.ledger, 1, in, snapshot(100 * GiB, e));
        CHECK_EQ(p.code, std::string("invalid"));
        CHECK(has(p.text, "KV budget"));
        CHECK_EQ(brt::dry_preflight(s.ledger, in, snapshot(100 * GiB, e)).code, std::string("invalid"));
        CHECK_EQ(brt::dry_plan(s.ledger, 1, in, hip).code, std::string("invalid"));
        CHECK(!brt::reference_job(in, lim, hip, true).comparable);
    }
    for (const std::int64_t good : {8 * GiB, 20 * GiB}) {   /* the exact bound, and a weights pool beside it */
        in.vram_pools = {{0, true, good}};
        const auto p = brt::dry_plan(s.ledger, 1, in, hip);
        CHECK(p.ok);
        CHECK_EQ(p.request.ranks[0].vram_pools, good);
        CHECK(brt::compare(brt::reference_job(in, lim, hip, true), p).agree);
    }
    /* Not recorded stays not recorded: listed, and refused under a binding job object. */
    for (const auto& unknown : {std::vector<brt::VramPools>{}, std::vector<brt::VramPools>{{0, false, 0}}}) {
        in.vram_pools = unknown;
        CHECK(lists(brt::dry_plan(s.ledger, 1, in, snapshot(100 * GiB, e)), "ranks[0].vram_pools",
                    "vram-pools-not-recorded"));
        CHECK_EQ(brt::dry_plan(s.ledger, 1, in, hip).code, std::string("job-object"));
    }
    /* A recorded weights pool still needs the entry to equal the figures (16 + 8 GiB). */
    f.ranks[0].weights_pool_bytes = 16 * GiB;
    in.vram_pools = {{0, true, 8 * GiB}};
    CHECK_EQ(brt::dry_plan(s.ledger, 1, in, snapshot(100 * GiB, e)).code, std::string("invalid"));
    in.vram_pools = {{0, true, 24 * GiB}};
    CHECK(brt::dry_plan(s.ledger, 1, in, hip).ok);
    /* No KV budget recorded either: a known 0 entry is a recorded 0, as before. */
    f.ranks[0].weights_pool_bytes = 0;
    f.ranks[0].kv_budget_bytes = 0;
    in.vram_pools = {{0, true, 0}};
    const auto zero = brt::dry_plan(s.ledger, 1, in, hip);
    CHECK(zero.ok);
    CHECK(zero.request.ranks[0].vram_pools_known && zero.request.ranks[0].vram_pools == 0);
    CHECK_EQ(s.ledger.view().reservations.size(), std::size_t{0});   /* dry: nothing granted */
}

TEST(plan_prefix_tier_is_pinned_once) {
    /* A 2 GiB host prefix tier beside moe_spill (8 GiB pool, 1 GiB tower, 24 GiB store, 8 GiB misc).
     * The candidate charges it as a pin, host_admit as misc: the same 43 GiB footprint, once. */
    Fixture s;
    auto f = moe_spill();
    f.prefix_tier = 2 * GiB;
    const auto in = inputs(f);
    const auto p = brt::dry_plan(s.ledger, 1, in, snapshot(100 * GiB, s.ledger.epoch()));
    REQUIRE(p.ok && p.tiers.size() == std::size_t{1});
    CHECK_EQ(p.tiers[0].pinned, 8 * GiB + 1 * GiB + 2 * GiB);
    CHECK_EQ(p.tiers[0].misc, rad::kHostMiscAllowance);   /* not misc as well */
    CHECK_EQ(p.process_pins, 1 * GiB + 2 * GiB);
    const auto& n = p.request.ranks[0];
    const auto ref = brt::reference(in, snapshot(100 * GiB, s.ledger.epoch()));
    CHECK(ref.ok);
    CHECK_EQ(ref.peak, n.pinned + n.pageable + n.misc);   /* 43 GiB both ways */
    CHECK_EQ(ref.peak, 43 * GiB);
    /* The floor: 6 + 43 = 49 GiB admits both, one byte less refuses both for the floor. */
    const auto edge = snapshot(49 * GiB, s.ledger.epoch());
    CHECK(brt::compare(brt::reference(in, edge), brt::dry_plan(s.ledger, 1, in, edge)).agree);
    CHECK(brt::dry_plan(s.ledger, 1, in, edge).ok);
    const auto under = snapshot(49 * GiB - 1, s.ledger.epoch());
    CHECK_EQ(brt::dry_plan(s.ledger, 1, in, under).code, std::string("host-floor"));
    CHECK(brt::compare(brt::reference(in, under), brt::dry_plan(s.ledger, 1, in, under)).agree);
    /* The pin cap (31 GiB after staging): the candidate holds the tier too, so a pool past 28 GiB is
     * refused where host_admit admits up to 30 (one-sided); past 30 both refuse. */
    const auto roomy = snapshot(120 * GiB, s.ledger.epoch());
    for (const auto& [pool, cand, refs] : {std::tuple{28 * GiB, true, true}, std::tuple{28 * GiB + 1, false, true},
                                           std::tuple{30 * GiB, false, true}, std::tuple{30 * GiB + 1, false, false}}) {
        auto g = moe_spill(pool);
        g.prefix_tier = 2 * GiB;
        const auto ig = inputs(g);
        const auto pg = brt::dry_plan(s.ledger, 1, ig, roomy);
        const auto rg = brt::reference(ig, roomy);
        CHECK(pg.ok == cand);
        CHECK(rg.ok == refs);
        if (!cand) CHECK_EQ(pg.code, std::string("proc-cap"));
        if (!refs) CHECK_EQ(rg.code, std::string("proc-cap"));
        CHECK(brt::compare(rg, pg).agree == (cand == refs));
    }
    /* The PPC job's pin room holds it: 9 + 2 GiB exactly, then one byte less. */
    auto room = snapshot(100 * GiB, s.ledger.epoch());
    room.job_pin_room = hb::Bytes::known(11 * GiB);
    CHECK(brt::dry_plan(s.ledger, 1, in, room).ok);
    room.job_pin_room = hb::Bytes::known(11 * GiB - 1);
    CHECK_EQ(brt::dry_plan(s.ledger, 1, in, room).code, std::string("job-limit"));
    /* The job object, as admit_pool_commit charges it (prefix + towers + pools): 40 - 11 = 29 GiB
     * of commit with virtual-memory pools, 40 - 11 - 20 = 9 with hipMalloc ones; agreed both ways. */
    const auto lim = job_limit(40 * GiB);
    for (const auto& [backing, charged, commit] :
         {std::tuple{brt::PoolBacking::VirtualMemory, false, 29 * GiB}, std::tuple{brt::PoolBacking::HipMalloc, true, 9 * GiB}}) {
        auto c = in_job(lim, commit, backing, s.ledger.epoch());
        CHECK(brt::dry_plan(s.ledger, 1, in, c).ok);
        CHECK(brt::compare(brt::reference_job(in, lim, c, charged), brt::dry_plan(s.ledger, 1, in, c)).agree);
        c.machine.process_commit += 1;
        CHECK_EQ(brt::dry_plan(s.ledger, 1, in, c).code, std::string("job-object"));
        CHECK(brt::compare(brt::reference_job(in, lim, c, charged), brt::dry_plan(s.ledger, 1, in, c)).agree);
    }
    /* A dense plan with only the tier and no budget reading: host_admit has no pin to check and
     * admits; the candidate has one and refuses (one-sided). */
    auto d = dense();
    d.prefix_tier = 2 * GiB;
    auto bud = snapshot(100 * GiB, s.ledger.epoch());
    bud.machine.shared_budget = hb::Bytes::unknown();
    CHECK(brt::reference(inputs(d), bud).ok);
    CHECK_EQ(brt::dry_plan(s.ledger, 1, inputs(d), bud).code, std::string("unknown-budget"));
}

TEST(plan_checkpoint_and_arena_pins_are_explicit) {
    Fixture s;
    const auto roomy = snapshot(120 * GiB, s.ledger.epoch());
    /* Not recorded: said, the pin charge flagged a lower bound, and the gates no wider and no
     * narrower than with both recorded as 0: the reference's boundary at a 30 GiB pool holds. */
    for (const std::int64_t pool : {30 * GiB, 30 * GiB + 1}) {
        const auto f = moe_spill(pool);
        auto none = inputs(f);
        auto unrec = inputs(f);
        unrec.checkpoint_pins = {};
        unrec.activation_pins = {};
        const auto pn = brt::dry_plan(s.ledger, 1, none, roomy);
        const auto pu = brt::dry_plan(s.ledger, 1, unrec, roomy);
        CHECK(!pn.pins_lower_bound);
        CHECK(pu.pins_lower_bound);
        CHECK(lists(pu, "checkpoint_pins", "pin-not-recorded"));
        CHECK(lists(pu, "activation_pins", "pin-not-recorded"));
        CHECK(pn.ok == pu.ok);
        CHECK(pu.ok == (pool == 30 * GiB));
        CHECK(brt::compare(brt::reference(unrec, roomy), pu).agree);
        if (pn.ok) CHECK_EQ(pu.request.ranks[0].pinned, pn.request.ranks[0].pinned);
    }
    /* Recorded: 1 GiB of checkpoint slot and 512 MiB of arenas are pins, once, on the first line;
     * no reference has them, so a pool past 28.5 GiB is refused where host_admit admits. */
    for (const auto& [pool, ok] : {std::pair{28 * GiB + 512 * MiB, true}, std::pair{28 * GiB + 512 * MiB + 1, false}}) {
        const auto f = moe_spill(pool);
        auto in = inputs(f);
        in.checkpoint_pins = {true, 1 * GiB};
        in.activation_pins = {true, 512 * MiB};
        const auto p = brt::dry_plan(s.ledger, 1, in, roomy);
        CHECK(p.ok == ok);
        CHECK(brt::reference(in, roomy).ok);
        if (ok) {
            CHECK_EQ(p.process_pins, 1 * GiB + 1 * GiB + 512 * MiB);
            CHECK_EQ(p.tiers[0].pinned, pool + 2 * GiB + 512 * MiB);
        } else {
            CHECK_EQ(p.code, std::string("proc-cap"));
        }
    }
    /* Negative or past int64. */
    const auto f = moe_spill();
    auto in = inputs(f);
    in.checkpoint_pins = {true, -1};
    CHECK_EQ(brt::dry_plan(s.ledger, 1, in, roomy).code, std::string("invalid"));
    in.checkpoint_pins = {true, INT64_MAX};
    CHECK_EQ(brt::dry_plan(s.ledger, 1, in, roomy).code, std::string("overflow"));
    in.checkpoint_pins = {true, 0};
    in.activation_pins = {true, -1};
    CHECK_EQ(brt::dry_plan(s.ledger, 1, in, roomy).code, std::string("invalid"));
    /* A negative figure marked not recorded is not read. */
    in.activation_pins = {false, -1};
    CHECK(brt::dry_plan(s.ledger, 1, in, roomy).ok);
}

TEST(plan_unbounded_and_unknown_readings_are_explicit) {
    Fixture s;
    const auto f = moe_spill();
    const auto in = inputs(f, 512 * MiB, 2 * GiB);
    /* Unbounded Available: no reference form, said so; the candidate's verdict stands alone. */
    auto unb = snapshot(100 * GiB, s.ledger.epoch());
    unb.machine.ram_avail = hb::Bytes::unbounded();
    const auto ru = brt::reference(in, unb);
    CHECK(!ru.comparable);
    CHECK(!brt::reference_from_plans(in, unb).comparable);
    const auto cu = brt::compare(ru, brt::dry_plan(s.ledger, 1, in, unb));
    CHECK(!cu.agree);
    CHECK(has(cu.difference, "reference not comparable"));
    /* Unknown commit: both refuse for it. */
    auto com = snapshot(100 * GiB, s.ledger.epoch());
    com.machine.commit_avail = hb::Bytes::unknown();
    const auto pc = brt::dry_plan(s.ledger, 1, in, com);
    const auto rc = brt::reference(in, com);
    CHECK_EQ(pc.code, std::string("commit"));
    CHECK_EQ(rc.code, std::string("commit"));
    CHECK(brt::compare(rc, pc).agree);
    /* Unknown budget: pins cannot be shown to fit, both refuse; a plan with no pins is not refused
     * for it by either. */
    auto bud = snapshot(100 * GiB, s.ledger.epoch());
    bud.machine.shared_budget = hb::Bytes::unknown();
    const auto pb = brt::dry_plan(s.ledger, 1, in, bud);
    const auto rb = brt::reference(in, bud);
    CHECK_EQ(pb.code, std::string("unknown-budget"));
    CHECK_EQ(rb.code, std::string("unknown-budget"));
    CHECK(brt::compare(rb, pb).agree);
    const auto d = dense();
    const auto pd = brt::dry_plan(s.ledger, 1, inputs(d), bud);
    const auto rd = brt::reference(inputs(d), bud);
    CHECK(pd.ok);
    CHECK(rd.ok);
    CHECK(brt::compare(rd, pd).agree);
}

TEST(plan_second_admission_charges_the_planned_store) {
    Fixture s;
    /* The store's budget is 4 GiB; the rank planned 30 GiB into it. The engine's first admission
     * charges the budget, its second ("from the plans") the planned bytes; the candidate charges the
     * larger, once. 9 GiB of pins, 8 GiB misc, the 6 GiB floor. */
    auto f = moe_spill();
    f.ram_store = 4 * GiB;
    f.ranks[0].ram_budget = 4 * GiB;
    f.ranks[0].ram = 30 * GiB;
    const auto in = inputs(f);
    const auto snap = snapshot(40 * GiB, s.ledger.epoch());
    const auto first = brt::reference(in, snap);
    const auto second = brt::reference_from_plans(in, snap);
    const auto p = brt::dry_plan(s.ledger, 1, in, snap);
    CHECK(first.ok);                       /* 40 - 6 - 4 - 8 leaves 22 for 9 */
    CHECK(!second.ok);                     /* 40 - 6 - 30 - 8 leaves -4 */
    CHECK_EQ(second.code, std::string("host-floor"));
    CHECK(!p.ok);
    CHECK_EQ(p.code, std::string("host-floor"));
    CHECK(brt::compare(second, p).agree);
    CHECK(!brt::compare(first, p).agree);   /* one-sided: the candidate refuses what the first admits */
    CHECK_EQ(p.store_budget, 4 * GiB);
    CHECK_EQ(p.store_planned, 30 * GiB);
    CHECK_EQ(p.store_charged, 30 * GiB);
    REQUIRE(p.tiers.size() == std::size_t{1});
    CHECK_EQ(p.tiers[0].pageable, 30 * GiB);   /* the 4 GiB share and the 26 GiB rest, once */
    bool listed = false;
    for (const auto& u : p.unknowns) listed = listed || u.reason == "planned-store-exceeds-budget";
    CHECK(listed);
    /* The boundary: 53 GiB leaves exactly the 9 GiB of pins; one byte less is refused by both. */
    const auto edge = snapshot(53 * GiB, s.ledger.epoch());
    const auto pe = brt::dry_plan(s.ledger, 1, in, edge);
    const auto re = brt::reference_from_plans(in, edge);
    CHECK(pe.ok);
    CHECK(re.ok);
    REQUIRE(pe.request.ranks.size() == std::size_t{1});
    const auto& n = pe.request.ranks[0];
    CHECK_EQ(re.peak, n.pinned + n.pageable + n.misc);   /* the same footprint, once */
    const auto under = snapshot(53 * GiB - 1, s.ledger.epoch());
    CHECK_EQ(brt::dry_plan(s.ledger, 1, in, under).code, std::string("host-floor"));
    CHECK_EQ(brt::reference_from_plans(in, under).code, std::string("host-floor"));
    /* A store planned under its budget is charged at the budget, as the first admission charges it. */
    const auto g = moe_spill();
    const auto q = brt::dry_plan(s.ledger, 1, inputs(g), snapshot(100 * GiB, s.ledger.epoch()));
    CHECK_EQ(q.store_charged, 24 * GiB);
    CHECK_EQ(q.store_planned, 20 * GiB);
}

TEST(plan_store_is_charged_at_its_allocation_not_its_expert_payload) {
    Fixture s;
    /* Three held routed units each 1 byte past a RAD_ALIGN_UNIT boundary, and a 64 MiB held unit of
     * no routed expert (expert < 0): Plan::expert_tiers().b[2] counts 30 GiB + 3, Planner::hold_in_ram
     * allocates each unit rounded up, and the non-expert unit too. 9 GiB of pins, 8 GiB misc, the
     * 6 GiB floor: the second admission needs 23 GiB plus the store. */
    const std::int64_t unit = 4096;
    const std::int64_t payload = 30 * GiB + 3;
    const std::int64_t alloc = 30 * GiB + 3 * unit + 64 * MiB;
    auto f = moe_spill();
    f.ram_store = 4 * GiB;
    f.ranks[0].ram_budget = 4 * GiB;
    f.ranks[0].ram = payload;
    auto in = inputs(f);
    in.store = {{0, true, alloc}};
    /* Room for the payload, not for the allocation: the payload alone would admit (the undercharge
     * the figures gave); the engine's second admission and the candidate refuse alike. */
    const auto tight = snapshot(23 * GiB + payload, s.ledger.epoch());
    auto by_payload = in;
    by_payload.store = {{0, true, payload}};
    CHECK(brt::reference_from_plans(by_payload, tight).ok);
    const auto second = brt::reference_from_plans(in, tight);
    const auto p = brt::dry_plan(s.ledger, 1, in, tight);
    CHECK(second.comparable);
    CHECK_EQ(second.code, std::string("host-floor"));
    CHECK_EQ(p.code, std::string("host-floor"));
    CHECK(brt::compare(second, p).agree);
    /* Reported apart: the payload on the tier and in store_experts, the allocation charged once. */
    CHECK_EQ(p.store_budget, 4 * GiB);
    CHECK_EQ(p.store_experts, payload);
    CHECK(p.store_planned_known);
    CHECK_EQ(p.store_planned, alloc);
    CHECK_EQ(p.store_charged, alloc);
    REQUIRE(p.tiers.size() == std::size_t{1});
    CHECK_EQ(p.tiers[0].tier_ram, payload);
    CHECK(p.tiers[0].store_known);
    CHECK_EQ(p.tiers[0].store_bytes, alloc);
    CHECK_EQ(p.tiers[0].pageable, alloc);   /* the 4 GiB share and the rest, once, never budget + alloc */
    CHECK(lists(p, "ram_store", "planned-store-exceeds-budget"));
    /* The boundary at the allocation: exact room admits both, one byte less refuses both. */
    const auto edge = snapshot(23 * GiB + alloc, s.ledger.epoch());
    const auto pe = brt::dry_plan(s.ledger, 1, in, edge);
    const auto re = brt::reference_from_plans(in, edge);
    CHECK(pe.ok);
    CHECK(re.ok);
    REQUIRE(pe.request.ranks.size() == std::size_t{1});
    const auto& n = pe.request.ranks[0];
    CHECK_EQ(re.peak, n.pinned + n.pageable + n.misc);
    const auto under = snapshot(23 * GiB + alloc - 1, s.ledger.epoch());
    CHECK_EQ(brt::dry_plan(s.ledger, 1, in, under).code, std::string("host-floor"));
    CHECK_EQ(brt::reference_from_plans(in, under).code, std::string("host-floor"));
    /* An allocation under its budget is charged at the budget: the larger total, not the sum. */
    auto g = moe_spill();
    auto ig = inputs(g);
    ig.store = {{0, true, 20 * GiB + 5 * unit}};
    const auto q = brt::dry_plan(s.ledger, 1, ig, snapshot(100 * GiB, s.ledger.epoch()));
    CHECK(q.ok);
    CHECK_EQ(q.store_charged, 24 * GiB);
    CHECK_EQ(q.store_planned, 20 * GiB + 5 * unit);
    CHECK_EQ(q.tiers[0].pageable, 24 * GiB);
    /* An allocation smaller than the experts it holds is not a plan's: refused, not compared. */
    in.store = {{0, true, payload - 1}};
    CHECK_EQ(brt::dry_plan(s.ledger, 1, in, edge).code, std::string("invalid"));
    CHECK(!brt::reference_from_plans(in, edge).comparable);
}

TEST(plan_store_size_not_recorded_is_refused_and_not_compared) {
    Fixture s;
    const auto snap = snapshot(100 * GiB, s.ledger.epoch());
    auto f = moe_spill();
    auto in = inputs(f, 512 * MiB, 2 * GiB);
    /* No entry: the candidate refuses before the ledger is asked; the first admission (the budget)
     * is still comparable, the second has no store to charge and says so. */
    in.store.clear();
    const auto p = brt::dry_plan(s.ledger, 1, in, snap);
    CHECK(!p.ok);
    CHECK_EQ(p.code, std::string("store-unknown"));
    CHECK(lists(p, "ranks[0].store_bytes", "store-size-not-recorded"));
    CHECK(!p.store_planned_known);
    CHECK_EQ(p.store_experts, 20 * GiB);   /* still reported, never taken for the store */
    CHECK_EQ(p.store_budget, 24 * GiB);
    CHECK_EQ(p.store_charged, std::int64_t{0});
    CHECK(p.request.ranks.empty());
    const auto first = brt::reference(in, snap);
    CHECK(first.comparable);
    CHECK(first.ok);
    const auto c1 = brt::compare(first, p);
    CHECK(!c1.agree);   /* one-sided: the candidate refuses what the first admission admits */
    const auto second = brt::reference_from_plans(in, snap);
    CHECK(!second.comparable);
    CHECK(has(brt::compare(second, p).difference, "reference not comparable"));
    /* An entry marked not known is the same. */
    in.store = {{0, false, 20 * GiB}};
    CHECK_EQ(brt::dry_plan(s.ledger, 1, in, snap).code, std::string("store-unknown"));
    CHECK(!brt::reference_from_plans(in, snap).comparable);
    /* A dense plan needs its 0 recorded too: the figures do not say what a plan allocated. */
    const auto d = dense();
    auto id = inputs(d);
    id.store.clear();
    CHECK_EQ(brt::dry_plan(s.ledger, 1, id, snap).code, std::string("store-unknown"));
    CHECK(!brt::reference_from_plans(id, snap).comparable);
    id.store = {{0, true, 0}};
    CHECK(brt::dry_plan(s.ledger, 1, id, snap).ok);
    CHECK(brt::reference_from_plans(id, snap).ok);
    /* Two ranks, one recorded: only the other is listed. */
    auto f2 = moe_spill();
    ppc::RankFigures r1 = f2.ranks[0];
    r1.rank = 1;
    f2.ranks.push_back(r1);
    f2.world = 2;
    f2.pins = 2 * 8 * GiB + 1 * GiB;
    auto in2 = inputs(f2);
    in2.requested = {"one", 2, 2};
    in2.store = {{0, true, 20 * GiB}};
    const auto p2 = brt::dry_plan(s.ledger, 1, in2, snap);
    CHECK_EQ(p2.code, std::string("store-unknown"));
    CHECK(lists(p2, "ranks[1].store_bytes", "store-size-not-recorded"));
    CHECK(!lists(p2, "ranks[0].store_bytes", "store-size-not-recorded"));
    CHECK(!brt::reference_from_plans(in2, snap).comparable);
    /* Entries that are not one per rank of the figures, or negative: invalid, not compared. */
    in.store = {{5, true, 0}};
    CHECK_EQ(brt::dry_plan(s.ledger, 1, in, snap).code, std::string("invalid"));
    CHECK(!brt::reference_from_plans(in, snap).comparable);
    in.store = {{0, true, 20 * GiB}, {0, true, 20 * GiB}};
    CHECK_EQ(brt::dry_plan(s.ledger, 1, in, snap).code, std::string("invalid"));
    CHECK(!brt::reference_from_plans(in, snap).comparable);
    in.store = {{0, true, -1}};
    CHECK_EQ(brt::dry_plan(s.ledger, 1, in, snap).code, std::string("invalid"));
    CHECK(!brt::reference_from_plans(in, snap).comparable);
}

TEST(plan_declined_store_is_read_after_the_second_admission) {
    Fixture s;
    /* The busy-card fallback (vram_fit.h): the whole file tier was fitted as a 20 GiB + 64 MiB store,
     * the admission "from the plans" refused it, drop_fit_expert_ram declined it (Plan::ram_bytes 0),
     * admit(0) admitted, and bring-up folded the front rank's figures into the drive. */
    const std::int64_t fitted = 20 * GiB + 64 * MiB;
    auto f = moe_spill();
    f.ram_store = 0;
    f.ranks[0].drive += f.ranks[0].ram;
    f.ranks[0].ram = 0;
    f.ranks[0].ram_budget = 0;
    auto in = inputs(f);
    in.store = {{0, true, 0}};   /* read after the call, as the engine's final verdict charged it */
    /* 9 GiB of pins, 8 GiB misc, the floor: 40 GiB has no room for the fitted store, room without. */
    const auto snap = snapshot(40 * GiB, s.ledger.epoch());
    const auto second = brt::reference_from_plans(in, snap);
    const auto p = brt::dry_plan(s.ledger, 1, in, snap);
    CHECK(second.ok);
    CHECK(p.ok);
    CHECK(brt::compare(second, p).agree);
    CHECK(brt::compare(brt::reference(in, snap), p).agree);
    CHECK_EQ(p.store_experts, std::int64_t{0});
    CHECK_EQ(p.store_charged, std::int64_t{0});
    CHECK(p.unknowns.empty());
    /* Read before the call, the size is the store the engine refused: the dry plan refuses it too,
     * stricter than the engine's final verdict, never wider. */
    in.store = {{0, true, fitted}};
    const auto early = brt::dry_plan(s.ledger, 1, in, snap);
    CHECK_EQ(early.code, std::string("host-floor"));
    CHECK_EQ(brt::reference_from_plans(in, snap).code, std::string("host-floor"));
    CHECK_EQ(early.store_charged, fitted);
    CHECK(lists(early, "ram_store", "planned-store-exceeds-budget"));
}

TEST(plan_store_allocations_past_int64_refuse_and_are_not_compared) {
    Fixture s;
    const auto snap = snapshot(100 * GiB, s.ledger.epoch());
    /* Two ranks whose allocations sum past int64 while their payloads do not. */
    auto f = moe_spill();
    ppc::RankFigures r1 = f.ranks[0];
    r1.rank = 1;
    f.ranks.push_back(r1);
    f.world = 2;
    f.pins = 2 * 8 * GiB + 1 * GiB;
    auto in = inputs(f);
    in.requested = {"one", 2, 2};
    in.store = {{0, true, INT64_MAX / 2 + 1}, {1, true, INT64_MAX / 2 + 1}};
    CHECK_EQ(brt::dry_plan(s.ledger, 1, in, snap).code, std::string("overflow"));
    CHECK(!brt::reference_from_plans(in, snap).comparable);
    /* One allocation of INT64_MAX: with relayout inputs the first line overflows; alone it is refused
     * for the floor, never wrapped into room. The reference's sums pass int64 either way. */
    auto g = moe_spill();
    auto ig = inputs(g, 0, 1);
    ig.store = {{0, true, INT64_MAX}};
    CHECK_EQ(brt::dry_plan(s.ledger, 1, ig, snap).code, std::string("overflow"));
    CHECK(!brt::reference_from_plans(ig, snap).comparable);
    ig.relay_scratch = 0;
    CHECK_EQ(brt::dry_plan(s.ledger, 1, ig, snap).code, std::string("host-floor"));
    CHECK(!brt::reference_from_plans(ig, snap).comparable);
    CHECK(brt::reference(ig, snap).comparable);   /* the budget's admission does not read it */
}

TEST(plan_figures_past_int64_refuse_and_are_not_compared) {
    Fixture s;
    const auto snap = snapshot(100 * GiB, s.ledger.epoch());
    auto f = moe_spill();
    f.pins = INT64_MAX;
    CHECK_EQ(brt::dry_plan(s.ledger, 1, inputs(f, 1), snap).code, std::string("overflow"));
    CHECK(!brt::reference(inputs(f, 1), snap).comparable);
    f = moe_spill();
    f.ram_store = INT64_MAX;
    CHECK_EQ(brt::dry_plan(s.ledger, 1, inputs(f, 0, 1), snap).code, std::string("overflow"));
    CHECK(!brt::reference(inputs(f, 0, 1), snap).comparable);
    /* A store this large is refused for the floor, never wrapped into room. */
    CHECK_EQ(brt::dry_plan(s.ledger, 1, inputs(f), snap).code, std::string("host-floor"));
    CHECK(!brt::reference(inputs(f), snap).comparable);
    f = moe_spill();
    f.ranks[0].ram = -1;
    CHECK_EQ(brt::dry_plan(s.ledger, 1, inputs(f), snap).code, std::string("invalid"));
    CHECK(!brt::reference_from_plans(inputs(f), snap).comparable);
    f = moe_spill();
    ppc::RankFigures r1 = f.ranks[0];
    r1.rank = 1;
    f.ranks[0].ram = INT64_MAX / 2 + 1;
    r1.ram = INT64_MAX / 2 + 1;
    f.ranks.push_back(r1);
    f.world = 2;
    auto in2 = inputs(f);
    in2.requested = {"one", 2, 2};
    CHECK_EQ(brt::dry_plan(s.ledger, 1, in2, snap).code, std::string("invalid"));
    CHECK(!brt::reference_from_plans(in2, snap).comparable);
    /* Live pins past int64: the candidate refuses; the reference has no form for them. */
    auto live = snap;
    live.engine_pinned = INT64_MAX;
    live.lib_pinned = 1;
    const auto fm = moe_spill();
    CHECK_EQ(brt::dry_plan(s.ledger, 1, inputs(fm), live).code, std::string("overflow"));
    CHECK(!brt::reference(inputs(fm), live).comparable);
}

/* ------------------------------------------------------------------ from the engine's own types */

using View = brt::EngineView<rad::Config, rad::Plan>;
using ViewRank = brt::EngineRank<rad::Config, rad::Plan>;

rad::MoveUnit routed(int layer, int expert, std::int64_t bytes, rad::Tier tier) {
    rad::MoveUnit u;
    u.layer = layer;
    u.expert = expert;
    u.bytes = bytes;
    u.access = RAD_ACCESS_CONDITIONAL;
    u.tier = tier;
    return u;
}

/* The settings as launched: one card, a pinned pool, no file tier yet, and a credential that must
 * never reach the conversion's output. */
rad::Config launched() {
    rad::Config c;
    c.model = "C:\\models\\family\\Model-Q8.rad";
    c.model_revision = "";
    c.served_model_name = "model-q8";
    c.api_key = "secret-token-value";
    c.tp = 1;
    c.max_ctx = 32768;
    c.max_seqs = 4;
    c.host_pool_mib = 8192;
    c.vram_weights_mib = 16384;
    c.vram_kv_mib = 4096;
    return c;
}

/* A routed plan on the file tier, as the planner leaves it before the busy-card fit: two experts
 * on the card, two in the pinned pool, three on the drive, plus 64 MiB of a held non-expert unit
 * and padding in the file tier's packed size. */
rad::Plan routed_plan(int rank = 0, int world = 1) {
    rad::Plan p;
    p.rank = rank;
    p.world_size = world;
    p.units = {routed(1, 0, GiB, rad::Tier::VRAM),       routed(1, 1, GiB, rad::Tier::VRAM),
               routed(2, 0, GiB, rad::Tier::HostPinned), routed(2, 1, GiB, rad::Tier::HostPinned),
               routed(3, 0, GiB, rad::Tier::SSD),        routed(3, 1, GiB, rad::Tier::SSD),
               routed(3, 2, GiB, rad::Tier::SSD)};
    p.disk_bytes = 3 * GiB + 64 * MiB;
    p.disk_units = 4;
    return p;
}

/* The engine after the busy-card fit: fewer sequences, the file tier on, and fit_expert_ram's store. */
struct Fitted {
    rad::Config requested = launched();
    rad::Config effective;
    rad::Config rank;
    rad::Plan   plan = routed_plan();
    Fitted() {
        effective = requested;
        effective.max_seqs = 1;
        effective.weights_disk_tier = true;
        rank = effective;
        rad::fit_expert_ram(effective, rank, plan);
    }
    View view(std::int64_t relay = 64 * MiB) const {
        View v;
        v.requested = &requested;
        v.effective = &effective;
        ViewRank r;
        r.rank = 0;
        r.planned = true;
        r.settings = &rank;
        r.plan = &plan;
        r.bdf = "0000:03:00.0";
        r.selected_bus = 3;
        r.device = {true, 1 * GiB, 512 * MiB, 256 * MiB};
        v.ranks.push_back(r);
        v.staging_pins = 256 * MiB;
        v.relay_scratch = relay;
        v.profile = "C:\\profiles\\model-1card.yaml";
        return v;
    }
};

const brt::Setting* setting(const brt::EngineInputs& e, const char* key) {
    for (const auto& s : e.settings)
        if (s.key == key) return &s;
    return nullptr;
}

bool names(const std::vector<brt::Unknown>& u, const char* field, const char* reason) {
    for (const auto& x : u)
        if (x.field == field && x.reason == reason) return true;
    return false;
}

TEST(engine_dense_converts_from_real_types_and_matches_the_reference) {
    Fixture s;
    rad::Config cfg = launched();
    const rad::Config requested = cfg;
    rad::Plan plan;   /* dense: no routed unit, no store */
    View v;
    v.requested = &requested;
    v.effective = &cfg;
    ViewRank r;
    r.rank = 0;
    r.planned = true;
    r.settings = &cfg;
    r.plan = &plan;
    r.bdf = "0000:03:00.0";
    v.ranks.push_back(r);
    const auto e = brt::engine_inputs(v);
    REQUIRE(e.ok);
    CHECK_EQ(e.figures.shape, std::string("one"));
    CHECK_EQ(e.figures.world, 1);
    CHECK_EQ(e.figures.pins, 8192 * MiB);
    CHECK_EQ(e.figures.ram_store, std::int64_t{0});
    REQUIRE(e.store.size() == std::size_t{1});
    CHECK(e.store[0].known);
    CHECK_EQ(e.store[0].bytes, std::int64_t{0});
    REQUIRE(e.cards.size() == std::size_t{1});
    CHECK_EQ(e.cards[0].card, 3);
    CHECK(e.unknowns.empty());
    for (const auto& st : e.settings) CHECK(!st.changed);
    const auto in = e.view();
    CHECK(brt::bound(in, e));
    const auto snap = snapshot(100 * GiB, s.ledger.epoch());
    const auto p = brt::dry_plan(s.ledger, 1, e, snap);
    CHECK(p.ok);
    CHECK(!p.layout_changed);
    CHECK(lists(p, "ranks[0].vram", "vram-figures-not-recorded"));   /* no device figures given */
    const auto c = brt::compare(brt::reference(in, snap), p);
    CHECK(c.agree);
    CHECK(brt::compare(brt::reference_from_plans(in, snap), p).agree);
}

TEST(engine_busy_card_fit_reports_requested_against_effective_and_charges_the_allocation) {
    Fixture s;
    const Fitted m;
    REQUIRE(m.effective.expert_ram_mib > 0);   /* fit_expert_ram took the whole file tier */
    const auto e = brt::engine_inputs(m.view());
    REQUIRE(e.ok);
    CHECK_EQ(e.identity.model, std::string("Model-Q8.rad"));
    CHECK_EQ(e.identity.profile, std::string("model-1card.yaml"));
    CHECK_EQ(e.identity.served_name, std::string("model-q8"));
    const auto* ram = setting(e, "--expert-ram-mib");
    REQUIRE(ram != nullptr);
    CHECK(ram->changed);
    CHECK_EQ(ram->requested, std::string("0"));
    CHECK_EQ(ram->source, std::string(rad::kFitRamSource));
    const auto* tier = setting(e, "--weights-disk-tier");
    REQUIRE(tier != nullptr);
    CHECK(tier->changed);
    const auto* seqs = setting(e, "--max-num-seqs");
    REQUIRE(seqs != nullptr);
    CHECK(seqs->changed);
    CHECK_EQ(seqs->effective, std::string("1"));
    const auto* tp = setting(e, "--tp");
    REQUIRE(tp != nullptr);
    CHECK(!tp->changed);
    /* No credential and no directory anywhere in what the conversion says. */
    for (const auto& st : e.settings) CHECK(!has(st.requested + st.effective + st.source, "secret"));
    CHECK(!has(e.identity.model + e.identity.profile + e.identity.served_name, "secret"));
    CHECK(!has(e.identity.model + e.identity.profile, "\\"));
    /* The store as the plan allocates it, against the experts' payload the tiers report. */
    REQUIRE(e.figures.ranks.size() == std::size_t{1});
    const auto& rf = e.figures.ranks[0];
    CHECK_EQ(rf.vram, 2 * GiB);
    CHECK_EQ(rf.pool, 2 * GiB);
    CHECK_EQ(rf.ram, 3 * GiB);
    CHECK_EQ(rf.drive, std::int64_t{0});
    CHECK_EQ(rf.units_vram, std::int64_t{2});
    CHECK_EQ(rf.units_off, std::int64_t{5});
    CHECK_EQ(rf.ram_budget, m.plan.ram_budget);
    CHECK_EQ(e.figures.ram_store, m.plan.ram_budget);
    REQUIRE(e.store.size() == std::size_t{1});
    CHECK_EQ(e.store[0].bytes, 3 * GiB + 64 * MiB);
    CHECK_EQ(rf.weights_pool_bytes, 16384 * MiB);
    CHECK_EQ(rf.kv_budget_bytes, 4096 * MiB);
    CHECK_EQ(rf.arena_and_scratch_bytes, 1 * GiB);
    const auto snap = snapshot(100 * GiB, s.ledger.epoch());
    const auto p = brt::dry_plan(s.ledger, 1, e, snap);
    CHECK(p.ok);
    CHECK(p.store_planned_known);
    CHECK_EQ(p.store_planned, 3 * GiB + 64 * MiB);
    REQUIRE(p.tiers.size() == std::size_t{1});
    CHECK(p.tiers[0].vram_known);
    const auto in = e.view();
    CHECK(brt::compare(brt::reference(in, snap), p).agree);
    CHECK(brt::compare(brt::reference_from_plans(in, snap), p).agree);
    /* Too little RAM: both refuse for the same reason. */
    const auto tight = snapshot(12 * GiB, s.ledger.epoch());
    const auto q = brt::dry_plan(s.ledger, 1, e, tight);
    CHECK(!q.ok);
    CHECK(brt::compare(brt::reference(in, tight), q).agree);
}

TEST(engine_declined_store_is_read_after_the_drop) {
    Fitted m;
    std::string notice;
    REQUIRE(rad::drop_fit_expert_ram(m.effective, m.rank, m.plan, notice));
    /* The file tier stays, the store is gone: the relayout scratch goes with the expert tiers. */
    const auto stale_relay = brt::engine_inputs(m.view());
    CHECK(!stale_relay.ok);
    CHECK_EQ(stale_relay.code, std::string("inconsistent"));
    const auto e = brt::engine_inputs(m.view(0));
    REQUIRE(e.ok);
    CHECK_EQ(e.figures.ram_store, std::int64_t{0});
    REQUIRE(e.store.size() == std::size_t{1});
    CHECK_EQ(e.store[0].bytes, std::int64_t{0});
    CHECK_EQ(e.figures.ranks[0].ram, std::int64_t{0});
    CHECK_EQ(e.figures.ranks[0].drive, 3 * GiB);   /* bring-up's fold: the store's experts on the drive */
    const auto* ram = setting(e, "--expert-ram-mib");
    REQUIRE(ram != nullptr);
    CHECK(!ram->changed);   /* back to the launched 0 */
    CHECK_EQ(ram->source, std::string());
}

TEST(engine_plan_read_before_the_fit_decision_is_refused) {
    Fitted m;
    const rad::Plan before = routed_plan();   /* the plan as it was before fit_expert_ram */
    View v = m.view();
    v.ranks[0].plan = &before;
    const auto e = brt::engine_inputs(v);
    CHECK(!e.ok);
    CHECK_EQ(e.code, std::string("inconsistent"));
    CHECK(has(e.text, "before the fit decision"));
    /* A store past its budget, and one below the experts it holds, are refused too. */
    rad::Plan over = m.plan;
    over.ram_bytes = over.ram_budget + 1;
    v.ranks[0].plan = &over;
    CHECK_EQ(brt::engine_inputs(v).code, std::string("inconsistent"));
    rad::Plan under = m.plan;
    under.ram_bytes = 1 * GiB;
    v.ranks[0].plan = &under;
    CHECK_EQ(brt::engine_inputs(v).code, std::string("inconsistent"));
    /* A plan of another width. */
    rad::Plan wide = m.plan;
    wide.world_size = 2;
    v.ranks[0].plan = &wide;
    CHECK_EQ(brt::engine_inputs(v).code, std::string("inconsistent"));
}

TEST(engine_cards_are_read_strictly_never_guessed) {
    CHECK_EQ(brt::read_card("0000:03:00.0").bus, 3);
    CHECK_EQ(brt::read_card("0000:0a:00.0").bus, 10);
    CHECK_EQ(brt::read_card("0000:0A:00.1").bus, 10);
    CHECK_EQ(brt::read_card("").reason, std::string("card-not-read"));
    CHECK_EQ(brt::read_card("03:00.0").reason, std::string("card-address-unparsed"));   /* link_bus_of reads 3 */
    CHECK_EQ(brt::read_card("0000:03:00.0 ").reason, std::string("card-address-unparsed"));
    CHECK_EQ(brt::read_card("0000:03:00.8").reason, std::string("card-address-unparsed"));
    CHECK_EQ(brt::read_card("0001:03:00.0").reason, std::string("card-domain-not-zero"));
    CHECK_EQ(brt::read_card("0001:03:00.0").bus, -1);

    /* Two ranks in one process, tp 2. */
    rad::Config cfg = launched();
    cfg.tp = 2;
    rad::Plan p0, p1;
    p0.rank = 0;
    p1.rank = 1;
    p0.world_size = p1.world_size = 2;
    auto two = [&](const char* a, const char* b) {
        View v;
        v.requested = &cfg;
        v.effective = &cfg;
        ViewRank r0, r1;
        r0.rank = 0;
        r1.rank = 1;
        r0.planned = r1.planned = true;
        r0.settings = r1.settings = &cfg;
        r0.plan = &p0;
        r1.plan = &p1;
        r0.bdf = a;
        r1.bdf = b;
        v.ranks = {r0, r1};
        return v;
    };
    const auto ok = brt::engine_inputs(two("0000:03:00.0", "0000:09:00.0"));
    REQUIRE(ok.ok);
    REQUIRE(ok.cards.size() == std::size_t{2});
    CHECK_EQ(ok.cards[1].card, 9);
    CHECK(names(ok.unknowns, "settings.requested", "requested-not-captured"));   /* one object for both */
    const auto dup = brt::engine_inputs(two("0000:03:00.0", "0000:03:00.0"));
    CHECK(!dup.ok);
    CHECK_EQ(dup.code, std::string("card-duplicate"));
    const auto other_domain = brt::engine_inputs(two("0000:03:00.0", "0001:03:00.0"));
    REQUIRE(other_domain.ok);   /* not a duplicate: not read at all */
    CHECK_EQ(other_domain.cards[1].card, -1);
    CHECK(names(other_domain.unknowns, "ranks[1].card", "card-domain-not-zero"));
    const auto unread = brt::engine_inputs(two("0000:03:00.0", ""));
    REQUIRE(unread.ok);
    CHECK(names(unread.unknowns, "ranks[1].card", "card-not-read"));
    /* A card other than the one the launcher selected. */
    View sel = two("0000:03:00.0", "0000:09:00.0");
    sel.ranks[1].selected_bus = 32;
    const auto moved = brt::engine_inputs(sel);
    CHECK(!moved.ok);
    CHECK_EQ(moved.code, std::string("inconsistent"));
    /* A rank set that is not the layout's. */
    View short_view = two("0000:03:00.0", "0000:09:00.0");
    short_view.ranks.pop_back();
    CHECK_EQ(brt::engine_inputs(short_view).code, std::string("inconsistent"));
    View twice = two("0000:03:00.0", "0000:09:00.0");
    twice.ranks[1].rank = 0;
    CHECK_EQ(brt::engine_inputs(twice).code, std::string("inconsistent"));
}

TEST(engine_layouts_requested_against_effective) {
    Fixture s;
    /* A job's rank process: rank 1 of tp 2, alone. */
    rad::Config job = launched();
    job.tp = 2;
    job.process_per_card = true;
    job.ppc_rank = 1;
    rad::Plan p1;
    p1.rank = 1;
    p1.world_size = 2;
    View v;
    v.requested = &job;
    v.effective = &job;
    ViewRank r;
    r.rank = 1;
    r.planned = true;
    r.settings = &job;
    r.plan = &p1;
    r.bdf = "0000:03:00.0";
    v.ranks.push_back(r);
    const auto e = brt::engine_inputs(v);
    REQUIRE(e.ok);
    CHECK_EQ(e.figures.shape, std::string("ppc"));
    CHECK_EQ(e.requested.shape, std::string("ppc"));
    CHECK_EQ(e.requested.ranks, 1);
    const auto p = brt::dry_plan(s.ledger, 1, e, snapshot(100 * GiB, s.ledger.epoch()));
    CHECK(p.ok);
    CHECK(!p.layout_changed);
    v.ranks[0].rank = 0;   /* the process holds rank 1, not 0 */
    CHECK_EQ(brt::engine_inputs(v).code, std::string("inconsistent"));

    /* A profile that asked for one process a card, run as one process (BRILLIANCE_PPC=0). */
    rad::Config asked = launched();
    asked.tp = 2;
    asked.process_per_card = true;
    rad::Config ran = asked;
    ran.process_per_card = false;
    rad::Plan q0, q1;
    q0.rank = 0;
    q1.rank = 1;
    q0.world_size = q1.world_size = 2;
    View w;
    w.requested = &asked;
    w.effective = &ran;
    ViewRank w0, w1;
    w0.rank = 0;
    w1.rank = 1;
    w0.planned = w1.planned = true;
    w0.settings = w1.settings = &ran;
    w0.plan = &q0;
    w1.plan = &q1;
    w0.bdf = "0000:03:00.0";
    w1.bdf = "0000:09:00.0";
    w.ranks = {w0, w1};
    const auto f = brt::engine_inputs(w);
    REQUIRE(f.ok);
    const auto* ppc = setting(f, "--process-per-card");
    REQUIRE(ppc != nullptr);
    CHECK(ppc->changed);
    const auto q = brt::dry_plan(s.ledger, 1, f, snapshot(100 * GiB, s.ledger.epoch()));
    CHECK(q.layout_changed);
    CHECK_EQ(q.requested.ranks, 1);
    CHECK_EQ(q.effective.ranks, 2);
}

TEST(engine_recorded_figures_are_held_equal) {
    const Fitted m;
    /* plan_fig_ as bring-up fills it under --plan-only on one card. */
    ppc::PlanFigures rec;
    rec.shape = "one";
    rec.world = 1;
    rec.pins = 8192 * MiB;
    rec.ram_store = m.effective.expert_ram_mib * MiB;
    ppc::RankFigures rf;
    rf.rank = 0;
    rf.planned = true;
    rf.pool_budget = 8192 * MiB;
    rf.vram = 2 * GiB;
    rf.pool = 2 * GiB;
    rf.ram = 3 * GiB;
    rf.units_vram = 2;
    rf.units_off = 5;
    rf.ram_budget = m.plan.ram_budget;
    rf.bdf = "0000:03:00.0";
    rf.weights_pool_bytes = 16384 * MiB;
    rf.kv_budget_bytes = 4096 * MiB;
    rf.arena_and_scratch_bytes = 2 * GiB;
    rf.batch_and_tier_staging_bytes = 128 * MiB;
    rf.expert_prefetch_bytes = 64 * MiB;
    rec.ranks.push_back(rf);
    View v = m.view();
    v.recorded = &rec;
    v.ranks[0].device = {};   /* the view has no VRAM figures: the recorded ones are taken */
    const auto e = brt::engine_inputs(v);
    REQUIRE(e.ok);
    CHECK_EQ(e.figures.ranks[0].arena_and_scratch_bytes, 2 * GiB);
    CHECK_EQ(e.figures.ranks[0].expert_prefetch_bytes, 64 * MiB);
    /* With its own VRAM figures, the view must agree with the record. */
    v.ranks[0].device = {true, 1 * GiB, 128 * MiB, 64 * MiB};
    const auto d = brt::engine_inputs(v);
    CHECK(!d.ok);
    CHECK(has(d.text, "arena_and_scratch_bytes"));
    /* Any input field that differs is refused. */
    v.ranks[0].device = {};
    rec.ranks[0].pool_budget = 4096 * MiB;
    const auto e2 = brt::engine_inputs(v);
    CHECK(!e2.ok);
    CHECK_EQ(e2.code, std::string("inconsistent"));
    CHECK(has(e2.text, "pool_budget"));
}

TEST(engine_card_pools_and_pins_come_from_every_rank_and_the_view) {
    Fixture s;
    /* Two ranks in one process, tp 2, no device figures: each rank's own settings give its card
     * pools (16384 + 4096 MiB), as admit_pool_commit reads rank_cfg_. Pins: two 8 GiB pools. */
    rad::Config cfg = launched();
    cfg.tp = 2;
    rad::Plan p0, p1;
    p0.rank = 0;
    p1.rank = 1;
    p0.world_size = p1.world_size = 2;
    View v;
    v.requested = &cfg;
    v.effective = &cfg;
    ViewRank r0, r1;
    r0.rank = 0;
    r1.rank = 1;
    r0.planned = r1.planned = true;
    r0.settings = r1.settings = &cfg;
    r0.plan = &p0;
    r1.plan = &p1;
    r0.bdf = "0000:03:00.0";
    r1.bdf = "0000:09:00.0";
    v.ranks = {r0, r1};
    v.checkpoint_pins = {true, 0};
    v.activation_pins = {true, 0};
    const auto e = brt::engine_inputs(v);
    REQUIRE(e.ok);
    REQUIRE(e.vram_pools.size() == std::size_t{2});
    for (const auto& vp : e.vram_pools) {
        CHECK(vp.known);
        CHECK_EQ(vp.bytes, 20 * GiB);
    }
    CHECK_EQ(e.figures.ranks[1].weights_pool_bytes, std::int64_t{0});   /* not recorded: the entry says */
    const auto in = e.view();
    CHECK(brt::bound(in, e));
    /* hipMalloc: 4 GiB committed + 40 GiB of pools + 16 GiB of pins = 60 GiB, agreed both ways. */
    for (const auto& [backing, charged, limit] :
         {std::tuple{brt::PoolBacking::HipMalloc, true, 60 * GiB}, std::tuple{brt::PoolBacking::VirtualMemory, false, 20 * GiB}}) {
        auto c = in_job(job_limit(limit), 4 * GiB, backing, s.ledger.epoch());
        const auto p = brt::dry_plan(s.ledger, 1, e, c);
        CHECK(p.ok);
        CHECK(!p.pins_lower_bound);
        CHECK(brt::compare(brt::reference_job(in, job_limit(limit), c, charged), p).agree);
        auto under = in_job(job_limit(limit - 1), 4 * GiB, backing, s.ledger.epoch());
        const auto q = brt::dry_plan(s.ledger, 1, e, under);
        CHECK_EQ(q.code, std::string("job-object"));
        CHECK(brt::compare(brt::reference_job(in, job_limit(limit - 1), under, charged), q).agree);
    }
    /* A 1 GiB checkpoint slot from the view: a pin on the first line, which neither reference has,
     * so the 60 GiB job refuses where the engine's check admits (one-sided). */
    View ck = v;
    ck.checkpoint_pins = {true, 1 * GiB};
    const auto ek = brt::engine_inputs(ck);
    REQUIRE(ek.ok);
    const auto at = in_job(job_limit(60 * GiB), 4 * GiB, brt::PoolBacking::HipMalloc, s.ledger.epoch());
    const auto pk = brt::dry_plan(s.ledger, 1, ek, at);
    CHECK_EQ(pk.process_pins, 1 * GiB);
    CHECK_EQ(pk.code, std::string("job-object"));
    CHECK(brt::reference_job(ek.view(), job_limit(60 * GiB), at, true).ok);
    /* Not given by the view: said, a lower bound, and the verdict the same as with none. */
    View bare = v;
    bare.checkpoint_pins = {};
    bare.activation_pins = {};
    const auto eb = brt::engine_inputs(bare);
    REQUIRE(eb.ok);
    const auto pb = brt::dry_plan(s.ledger, 1, eb, at);
    CHECK(pb.ok);
    CHECK(pb.pins_lower_bound);
    CHECK(lists(pb, "checkpoint_pins", "pin-not-recorded"));
    CHECK(lists(pb, "activation_pins", "pin-not-recorded"));
    View neg = v;
    neg.activation_pins = {true, -1};
    CHECK_EQ(brt::engine_inputs(neg).code, std::string("invalid"));
}

TEST(engine_inputs_own_what_plan_inputs_borrow) {
    const Fitted m;
    View missing = m.view();
    missing.effective = nullptr;
    CHECK_EQ(brt::engine_inputs(missing).code, std::string("bad-view"));
    View no_plan = m.view();
    no_plan.ranks[0].plan = nullptr;
    CHECK_EQ(brt::engine_inputs(no_plan).code, std::string("bad-view"));
    View none = m.view();
    none.ranks.clear();
    CHECK_EQ(brt::engine_inputs(none).code, std::string("bad-view"));
    View unrequested = m.view();
    unrequested.requested = nullptr;
    const auto u = brt::engine_inputs(unrequested);
    REQUIRE(u.ok);
    CHECK(names(u.unknowns, "settings.requested", "requested-not-captured"));

    const auto e = brt::engine_inputs(m.view());
    REQUIRE(e.ok);
    const brt::EngineInputs copy = e;   /* a copy owns its own figures */
    CHECK(brt::bound(copy.view(), copy));
    CHECK(!brt::bound(e.view(), copy));
    CHECK(!brt::bound(copy.view(), e));
    /* Refused conversions ask nothing of the ledger. */
    Fixture s;
    const auto gen = s.ledger.generation();
    const auto p = brt::dry_plan(s.ledger, 1, brt::engine_inputs(missing), snapshot(100 * GiB, s.ledger.epoch()));
    CHECK(!p.ok);
    CHECK_EQ(p.code, std::string("bad-view"));
    CHECK_EQ(s.ledger.generation(), gen);
}

TEST(engine_mib_settings_past_int64_refuse) {
    Fitted m;
    m.rank.host_pool_mib = INT64_MAX / 2;
    const auto e = brt::engine_inputs(m.view());
    CHECK(!e.ok);
    CHECK_EQ(e.code, std::string("overflow"));
    Fitted n;
    View v = n.view();
    v.staging_pins = -1;
    CHECK_EQ(brt::engine_inputs(v).code, std::string("invalid"));
}

/* ------------------------------------------------------------------ N2: committed VRAM not recorded
 *
 * A rank whose figures record no VRAM (bring-up records them only on one card, on a device) is
 * carried to the request as not recorded, never as 0: the dry plan decides the rest and lists the
 * rank; the grant refuses the whole request, on one rank or many, and leaves the ledger as it was.
 * A recorded 0, an address-only rank and a host-only rank stay complete and granted. */

/* Two ranks in one process, tp 2, no device figures (weights_pool_bytes 0 on both), no store, card
 * pools recorded (20 GiB each, so no job object question), no checkpoint slot or arena. */
ppc::PlanFigures two_rank_figures() {
    ppc::PlanFigures f;
    f.shape = "one";
    f.world = 2;
    for (int i = 0; i < 2; ++i) {
        ppc::RankFigures r;
        r.rank = i;
        r.planned = true;
        r.bdf = i == 0 ? "0000:03:00.0" : "0000:09:00.0";
        f.ranks.push_back(r);
    }
    return f;
}

brt::PlanInputs two_rank_inputs(const ppc::PlanFigures& f) {
    brt::PlanInputs in;
    in.figures = &f;
    in.requested = {"one", 2, 2};
    in.cards = {{0, 3}, {1, 9}};
    in.store = {{0, true, 0}, {1, true, 0}};
    in.vram_pools = {{0, true, 20 * GiB}, {1, true, 20 * GiB}};
    in.checkpoint_pins = {true, 0};
    in.activation_pins = {true, 0};
    return in;
}

/* snapshot() with card 9 read as well. */
brt::Capacity two_cards(std::int64_t avail, std::uint64_t epoch, std::int64_t free3, std::int64_t free9) {
    auto c = snapshot(avail, epoch, free3);
    c.cards.push_back({9, hb::Bytes::known(free9)});
    return c;
}

/* What a refusal must leave as it was in a bare ledger: generation, epoch, reservations, totals. */
void same_ledger(const brt::Ledger& l, std::uint64_t generation, std::uint64_t epoch, std::size_t reservations,
                 const brt::Totals& t) {
    CHECK_EQ(l.generation(), generation);
    CHECK_EQ(l.epoch(), epoch);
    CHECK_EQ(l.view().reservations.size(), reservations);
    const brt::Totals now = l.totals();
    for (std::size_t k = 0; k < brt::kKinds; ++k) CHECK_EQ(now.held[k], t.held[k]);
    CHECK_EQ(now.pins(), t.pins());
}

constexpr auto kHeldVram = static_cast<std::size_t>(brt::Kind::VramCommitted);
constexpr auto kHeldReserved = static_cast<std::size_t>(brt::Kind::VramReserved);

TEST(plan_n2_unrecorded_vram_on_every_rank_is_planned_and_never_granted) {
    Fixture s;
    const auto f = two_rank_figures();
    const auto in = two_rank_inputs(f);
    /* Both cards nearly full: a grant that read the 0 as "no VRAM" would admit here. */
    const auto full = two_cards(100 * GiB, s.ledger.epoch(), 1 * GiB, 1 * GiB);
    const auto p = brt::dry_plan(s.ledger, 1, in, full);
    CHECK(p.ok);   /* the estimate decides the rest, with no card checked for either rank */
    CHECK(p.vram_unrecorded == std::vector<int>({0, 1}));
    CHECK(lists(p, "ranks[0].vram", "vram-figures-not-recorded"));
    CHECK(lists(p, "ranks[1].vram", "vram-figures-not-recorded"));
    CHECK(!p.pins_lower_bound && !p.request.pins_lower_bound);
    CHECK(p.admission.unverified_cards.empty());
    CHECK(p.admission.vram_unrecorded == std::vector<int>({0, 1}));
    REQUIRE(p.request.ranks.size() == std::size_t{2});
    for (const auto& n : p.request.ranks) {
        CHECK(!n.vram_committed_known);
        CHECK_EQ(n.vram_committed, std::int64_t{0});
    }
    CHECK(brt::vram_unrecorded(p.request) == std::vector<int>({0, 1}));
    std::string why;
    CHECK(brt::incomplete_request(p.request, &why));
    CHECK(has(why, "committed VRAM of rank 0, 1"));
    /* The grant: refused, the ranks named, nothing changed -- on full cards and on empty ones. */
    for (const auto& c : {full, two_cards(100 * GiB, s.ledger.epoch(), 64 * GiB, 64 * GiB)}) {
        const auto gen = s.ledger.generation();
        const auto ep = s.ledger.epoch();
        const brt::Totals t = s.ledger.totals();
        const auto g = s.ledger.reserve(1, p.request, c, p.generation);
        CHECK(!g.ok && g.id == 0);
        CHECK_EQ(g.code, std::string("incomplete-request"));
        CHECK(g.vram_unrecorded == std::vector<int>({0, 1}));
        CHECK(!g.pins_lower_bound);
        CHECK(has(g.text, "committed VRAM of rank 0, 1"));
        CHECK(has(g.text, "every rank's committed VRAM"));
        same_ledger(s.ledger, gen, ep, 0, t);
    }
    /* plan() on the raw request: decided, marked, nothing granted. */
    const auto pl = s.ledger.plan(1, p.request, full);
    CHECK(pl.ok && pl.id == 0 && pl.vram_unrecorded == std::vector<int>({0, 1}));
}

TEST(plan_n2_one_missing_rank_refuses_the_whole_grant_known_ranks_are_checked_at_the_boundary) {
    const auto f = two_rank_figures();
    auto in = two_rank_inputs(f);
    /* Rank 0 recorded (25 GiB on card 3), rank 1 not. */
    in.vram = {{0, true, 25 * GiB}};
    {
        Fixture s;
        const auto c = two_cards(100 * GiB, s.ledger.epoch(), 31 * GiB, 31 * GiB);
        const auto p = brt::dry_plan(s.ledger, 1, in, c);
        CHECK(p.ok);
        CHECK(p.vram_unrecorded == std::vector<int>({1}));
        CHECK(!lists(p, "ranks[0].vram", "vram-figures-not-recorded"));
        CHECK(lists(p, "ranks[1].vram", "vram-figures-not-recorded"));
        REQUIRE(p.request.ranks.size() == std::size_t{2});
        CHECK(p.request.ranks[0].vram_committed_known && p.request.ranks[0].vram_committed == 25 * GiB);
        CHECK(!p.request.ranks[1].vram_committed_known);
        /* The known rank is still checked by the estimate: card 3 one byte short refuses [vram]. */
        const auto short3 = two_cards(100 * GiB, s.ledger.epoch(), 25 * GiB - 1, 31 * GiB);
        const auto q = brt::dry_plan(s.ledger, 1, in, short3);
        CHECK_EQ(q.code, std::string("vram"));
        CHECK(q.vram_unrecorded == std::vector<int>({1}));
        const auto gen = s.ledger.generation();
        const auto ep = s.ledger.epoch();
        const brt::Totals t = s.ledger.totals();
        const auto g = s.ledger.reserve(1, p.request, c, p.generation);
        CHECK(!g.ok && g.code == "incomplete-request" && g.vram_unrecorded == std::vector<int>({1}));
        CHECK(has(g.text, "committed VRAM of rank 1 "));
        same_ledger(s.ledger, gen, ep, 0, t);
    }
    /* Both recorded: granted at the exact boundary of each card, refused one byte past either. */
    in.vram = {{0, true, 25 * GiB}, {1, true, 20 * GiB}};
    for (const auto& [free3, free9, ok] :
         {std::tuple{25 * GiB, 20 * GiB, true}, std::tuple{25 * GiB - 1, 20 * GiB, false},
          std::tuple{25 * GiB, 20 * GiB - 1, false}}) {
        Fixture s;
        const auto c = two_cards(100 * GiB, s.ledger.epoch(), free3, free9);
        const auto p = brt::dry_plan(s.ledger, 1, in, c);
        CHECK(p.vram_unrecorded.empty());
        CHECK_EQ(p.ok, ok);
        const auto g = s.ledger.reserve(1, p.request, c, p.generation);
        CHECK_EQ(g.ok, ok);
        CHECK(g.vram_unrecorded.empty());
        if (ok) {
            CHECK_EQ(s.ledger.totals().held[kHeldVram], 45 * GiB);
        } else {
            CHECK_EQ(g.code, std::string("vram"));
            CHECK_EQ(s.ledger.totals().held[kHeldVram], std::int64_t{0});
            CHECK(s.ledger.view().reservations.empty());
        }
    }
}

TEST(plan_n2_recorded_zero_is_granted_without_a_card_and_entries_are_strict) {
    Fixture s;
    const auto f = two_rank_figures();
    auto in = two_rank_inputs(f);
    /* A recorded 0 on both ranks: complete, no card asked, granted even with no card reading. */
    in.vram = {{0, true, 0}, {1, true, 0}};
    auto none = snapshot(100 * GiB, s.ledger.epoch());
    CHECK_EQ(brt::dry_plan(s.ledger, 1, in, none).code, std::string("invalid"));
    in.vram_pools = {{0, true, 0}, {1, true, 0}};
    none.cards.clear();
    const auto p = brt::dry_plan(s.ledger, 1, in, none);
    CHECK(p.ok && p.vram_unrecorded.empty() && p.admission.unverified_cards.empty());
    CHECK(!lists(p, "ranks[0].vram", "vram-figures-not-recorded"));
    for (const auto& n : p.request.ranks) CHECK(n.vram_committed_known && n.vram_committed == 0);
    const auto g = s.ledger.reserve(1, p.request, none, p.generation);
    CHECK(g.ok);
    CHECK_EQ(s.ledger.totals().held[kHeldVram], std::int64_t{0});
    /* An entry marked not known is not recorded. */
    in.vram = {{0, false, 0}, {1, true, 0}};
    CHECK(brt::dry_plan(s.ledger, 1, in, none).vram_unrecorded == std::vector<int>({0}));
    /* Entries that are not one per rank of the figures, or negative: invalid, nothing asked. */
    for (const auto& bad : {std::vector<brt::VramFigure>{{5, true, 0}},
                            std::vector<brt::VramFigure>{{0, true, 0}, {0, true, 0}},
                            std::vector<brt::VramFigure>{{1, true, -1}},
                            std::vector<brt::VramFigure>{{0, false, 1}}}) {
        in.vram = bad;
        const auto q = brt::dry_plan(s.ledger, 1, in, none);
        CHECK_EQ(q.code, std::string("invalid"));
        CHECK(q.request.ranks.empty());
    }
    /* A known entry must say what recorded figures say: dense records 25 GiB. */
    const auto d = dense();
    auto din = inputs(d);
    din.vram = {{0, true, 24 * GiB}};
    CHECK_EQ(brt::dry_plan(s.ledger, 1, din, snapshot(100 * GiB, s.ledger.epoch())).code, std::string("invalid"));
    din.vram = {{0, true, 25 * GiB}};
    const auto dp = brt::dry_plan(s.ledger, 1, din, snapshot(100 * GiB, s.ledger.epoch()));
    CHECK(dp.ok && dp.vram_unrecorded.empty() && dp.request.ranks[0].vram_committed == 25 * GiB);
    /* Raw requests through Ledger::reserve: address-only and host-only are complete; a rank marked
     * not recorded is incomplete; marked not recorded with a size is invalid. */
    brt::Request addr;
    brt::RankNeed a;
    a.card = 3;
    a.vram_reserved = 64 * GiB;
    addr.ranks.push_back(a);
    auto unread = snapshot(100 * GiB, s.ledger.epoch());
    unread.cards[0].vram_free = hb::Bytes::unknown();
    CHECK(s.ledger.reserve(1, addr, unread, 0).ok);
    CHECK_EQ(s.ledger.totals().held[kHeldReserved], 64 * GiB);
    brt::Request host;
    brt::RankNeed h;
    h.card = -1;
    h.pageable = 1 * GiB;
    host.ranks.push_back(h);
    CHECK(s.ledger.reserve(1, host, snapshot(100 * GiB, s.ledger.epoch()), 0).ok);
    brt::Request unrec;
    brt::RankNeed u;
    u.card = 3;
    u.vram_committed_known = false;
    unrec.ranks.push_back(u);
    const auto gen = s.ledger.generation();
    const auto ep = s.ledger.epoch();
    const brt::Totals t = s.ledger.totals();
    const std::size_t held = s.ledger.view().reservations.size();
    CHECK_EQ(s.ledger.reserve(1, unrec, snapshot(100 * GiB, s.ledger.epoch()), 0).code,
             std::string("incomplete-request"));
    unrec.ranks[0].vram_committed = 1;
    CHECK_EQ(s.ledger.reserve(1, unrec, snapshot(100 * GiB, s.ledger.epoch()), 0).code, std::string("invalid"));
    CHECK_EQ(s.ledger.plan(1, unrec, snapshot(100 * GiB, s.ledger.epoch())).code, std::string("invalid"));
    same_ledger(s.ledger, gen, ep, held, t);
}

TEST(plan_n2_stale_capacity_is_decided_first_and_the_unrecorded_rank_still_refuses_fresh) {
    Fixture s;
    s.ledger.open(2);
    const auto f = two_rank_figures();
    const auto in = two_rank_inputs(f);
    /* Another session's grant, then part of it made real: the epoch moves. */
    brt::Request other;
    brt::RankNeed n;
    n.card = 3;
    n.vram_committed = 2 * GiB;
    other.ranks.push_back(n);
    const auto og = s.ledger.reserve(2, other, snapshot(100 * GiB, s.ledger.epoch()), 0);
    REQUIRE(og.ok);
    const auto old_epoch = s.ledger.epoch();
    const auto p = brt::dry_plan(s.ledger, 1, in, two_cards(100 * GiB, old_epoch, 31 * GiB, 31 * GiB));
    REQUIRE(p.ok);
    std::string why;
    REQUIRE(s.ledger.realize(brt::Realization{.session = 2, .id = og.id, .rank = 0,
                                             .kind = brt::Kind::VramCommitted, .bytes = 2 * GiB,
                                             .event = "other"}, &why));
    REQUIRE(s.ledger.epoch() != old_epoch);
    const auto gen = s.ledger.generation();
    const auto ep = s.ledger.epoch();
    const brt::Totals t = s.ledger.totals();
    /* The old reading: stale first, with the unrecorded ranks still reported. */
    const auto stale = s.ledger.reserve(1, p.request, two_cards(100 * GiB, old_epoch, 31 * GiB, 31 * GiB), p.generation);
    CHECK_EQ(stale.code, std::string("stale-capacity"));
    CHECK(stale.vram_unrecorded == std::vector<int>({0, 1}));
    CHECK(brt::dry_plan(s.ledger, 1, in, two_cards(100 * GiB, old_epoch, 31 * GiB, 31 * GiB)).code ==
          "stale-capacity");
    /* A fresh reading: still refused, as incomplete, and still nothing changed. */
    const auto fresh = s.ledger.reserve(1, p.request, two_cards(100 * GiB, ep, 31 * GiB, 31 * GiB), p.generation);
    CHECK(!fresh.ok && fresh.code == "incomplete-request" && fresh.vram_unrecorded == std::vector<int>({0, 1}));
    same_ledger(s.ledger, gen, ep, 1, t);
    CHECK_EQ(t.held[kHeldVram], std::int64_t{0});   /* the other grant is real now, not held */
}

TEST(engine_n2_device_figures_record_every_ranks_vram_a_zero_included) {
    /* tp 2 in one process, as engine_card_pools_and_pins_come_from_every_rank_and_the_view. */
    rad::Config cfg = launched();
    cfg.tp = 2;
    rad::Plan p0, p1;
    p0.rank = 0;
    p1.rank = 1;
    p0.world_size = p1.world_size = 2;
    View v;
    v.requested = &cfg;
    v.effective = &cfg;
    ViewRank r0, r1;
    r0.rank = 0;
    r1.rank = 1;
    r0.planned = r1.planned = true;
    r0.settings = r1.settings = &cfg;
    r0.plan = &p0;
    r1.plan = &p1;
    r0.bdf = "0000:03:00.0";
    r1.bdf = "0000:09:00.0";
    v.ranks = {r0, r1};
    v.checkpoint_pins = {true, 0};
    v.activation_pins = {true, 0};
    /* No device figures: both ranks not recorded; the grant refuses. */
    {
        Fixture s;
        const auto e = brt::engine_inputs(v);
        REQUIRE(e.ok);
        CHECK(e.vram.empty());
        const auto c = two_cards(100 * GiB, s.ledger.epoch(), 31 * GiB, 31 * GiB);
        const auto p = brt::dry_plan(s.ledger, 1, e, c);
        CHECK(p.ok && p.vram_unrecorded == std::vector<int>({0, 1}));
        CHECK_EQ(s.ledger.reserve(1, p.request, c, p.generation).code, std::string("incomplete-request"));
        CHECK(s.ledger.view().reservations.empty());
    }
    /* Device figures on every rank: 16 + 4 GiB pools, 1 GiB arena, 0.5 staging, 0.25 prefetch. */
    View dv = v;
    dv.ranks[0].device = dv.ranks[1].device = {true, 1 * GiB, 512 * MiB, 256 * MiB};
    const std::int64_t each = 16 * GiB + 4 * GiB + 1 * GiB + 512 * MiB + 256 * MiB;
    {
        Fixture s;
        const auto e = brt::engine_inputs(dv);
        REQUIRE(e.ok);
        REQUIRE(e.vram.size() == std::size_t{2});
        for (const auto& x : e.vram) CHECK(x.known && x.bytes == each);
        CHECK(e.view().vram.size() == std::size_t{2});
        /* Exactly the room on both cards; one byte short on card 9 refuses [vram]. */
        const auto c = two_cards(100 * GiB, s.ledger.epoch(), each, each);
        const auto p = brt::dry_plan(s.ledger, 1, e, c);
        CHECK(p.ok && p.vram_unrecorded.empty());
        CHECK_EQ(brt::dry_plan(s.ledger, 1, e, two_cards(100 * GiB, s.ledger.epoch(), each, each - 1)).code,
                 std::string("vram"));
        const auto g = s.ledger.reserve(1, p.request, c, p.generation);
        CHECK(g.ok);
        CHECK_EQ(s.ledger.totals().held[kHeldVram], 2 * each);
    }
    /* A rank that commits nothing, recorded: pools of 0 and device figures of 0 are a known 0. */
    rad::Config zero = cfg;
    zero.vram_weights_mib = 0;
    zero.vram_kv_mib = 0;
    View zv = dv;
    zv.requested = &zero;
    zv.effective = &zero;
    zv.ranks[0].settings = zv.ranks[1].settings = &zero;
    zv.ranks[0].device = zv.ranks[1].device = {true, 0, 0, 0};
    {
        Fixture s;
        const auto e = brt::engine_inputs(zv);
        REQUIRE(e.ok);
        REQUIRE(e.vram.size() == std::size_t{2});
        for (const auto& x : e.vram) CHECK(x.known && x.bytes == 0);
        auto c = snapshot(100 * GiB, s.ledger.epoch());
        c.cards.clear();   /* no card read at all */
        const auto p = brt::dry_plan(s.ledger, 1, e, c);
        CHECK(p.ok && p.vram_unrecorded.empty());
        CHECK(!lists(p, "ranks[0].vram", "vram-figures-not-recorded"));
        CHECK(s.ledger.reserve(1, p.request, c, p.generation).ok);
    }
}

/* ------------------------------------------------------------------ N3: the production path
 *
 * The candidate charges the loader allowance and the floor on every plan; production makes that
 * check only for expert tiers or --plan-only. A dense production start makes none (or, with batch
 * staging on a device, only the staging's lockable_room). production_reference models each path,
 * and compare() never shows "no check" as an admission. */

TEST(plan_n3_dense_at_13_gib_the_candidate_refuses_where_production_makes_no_check) {
    Fixture s;
    const auto f = dense();
    const auto in = inputs(f);   /* no staging, no relayout: a dense start */
    for (const std::int64_t avail : {13 * GiB, 14 * GiB - 1}) {
        const auto snap = snapshot(avail, s.ledger.epoch());
        const auto p = brt::dry_plan(s.ledger, 1, in, snap);
        CHECK(!p.ok);
        CHECK_EQ(p.code, std::string("host-floor"));   /* 6 GiB floor + 8 GiB allowance > Available */
        /* The plan-only reference charges the same and refuses the same. */
        const auto ref = brt::reference(in, snap);
        CHECK(!ref.ok && ref.code == "host-floor");
        CHECK(brt::compare(ref, p).agree);
        const auto po = brt::production_reference(in, {true, false}, snap);
        CHECK(po.checked && po.path == "host-admission" && !po.ok && po.code == "host-floor");
        CHECK(brt::compare(po, p).agree);
        /* A production start (not --plan-only) makes no host check at all: not an admission. */
        const auto pr = brt::production_reference(in, {}, snap);
        CHECK(pr.comparable);
        CHECK(!pr.checked);
        CHECK(!pr.ok);
        CHECK(pr.code.empty());
        CHECK_EQ(pr.path, std::string("none"));
        const auto c = brt::compare(pr, p);
        CHECK(!c.agree);
        CHECK(!c.reference_checked);
        CHECK(has(c.difference, "reference made no host-memory check (none), candidate refuses [host-floor]"));
        CHECK(!has(c.difference, "reference admits"));
    }
    /* The exact boundary: 14 GiB admits in the candidate and the plan-only reference. */
    const auto at = snapshot(14 * GiB, s.ledger.epoch());
    const auto p = brt::dry_plan(s.ledger, 1, in, at);
    CHECK(p.ok);
    CHECK(brt::compare(brt::reference(in, at), p).agree);
    CHECK(brt::compare(brt::production_reference(in, {true, false}, at), p).agree);
    /* Still no production check: the comparison says so even where both would start the load. */
    const auto c = brt::compare(brt::production_reference(in, {}, at), p);
    CHECK(!c.agree && !c.reference_checked);
    CHECK(has(c.difference, "reference made no host-memory check (none), candidate admits"));
    /* On the host device the staging check is skipped too. */
    const auto hd = brt::production_reference(inputs(f, 512 * MiB), {false, true}, at);
    CHECK(!hd.checked && hd.path == "none");
}

TEST(plan_n3_dense_with_staging_is_checked_only_for_the_staging) {
    Fixture s;
    const auto f = dense();
    const auto in = inputs(f, 512 * MiB);   /* batch staging, on a device */
    /* The candidate: 6 floor + 0.5 staging + 8 allowance = 14.5 GiB. Production: 6 + 0.5 GiB. */
    for (const auto& [avail, cand_ok, prod_ok] :
         {std::tuple{14 * GiB + 512 * MiB, true, true}, std::tuple{14 * GiB + 512 * MiB - 1, false, true},
          std::tuple{13 * GiB, false, true}, std::tuple{6 * GiB + 512 * MiB, false, true},
          std::tuple{6 * GiB + 512 * MiB - 1, false, false}}) {
        const auto snap = snapshot(avail, s.ledger.epoch());
        const auto p = brt::dry_plan(s.ledger, 1, in, snap);
        CHECK_EQ(p.ok, cand_ok);
        if (!cand_ok) CHECK_EQ(p.code, std::string("host-floor"));
        const auto pr = brt::production_reference(in, {}, snap);
        CHECK(pr.comparable && pr.checked);
        CHECK_EQ(pr.path, std::string("staging-only"));
        CHECK_EQ(pr.ok, prod_ok);
        CHECK_EQ(pr.peak, 512 * MiB);
        if (!prod_ok) CHECK_EQ(pr.code, std::string("host-floor"));
        const auto c = brt::compare(pr, p);
        CHECK_EQ(c.agree, cand_ok == prod_ok);
        if (prod_ok && !cand_ok) CHECK(has(c.difference, "reference admits, candidate refuses [host-floor]"));
        /* The candidate is never the wider one. */
        CHECK(!(p.ok && !pr.ok));
    }
    /* The staging against the pin cap (31 GiB after staging): both agree at the boundary. */
    for (const std::int64_t extra : {std::int64_t{0}, std::int64_t{1}}) {
        auto snap = snapshot(100 * GiB, s.ledger.epoch());
        snap.engine_pinned = 31 * GiB - 512 * MiB + extra;
        const auto p = brt::dry_plan(s.ledger, 1, in, snap);
        const auto pr = brt::production_reference(in, {}, snap);
        CHECK_EQ(p.ok, extra == 0);
        CHECK_EQ(pr.ok, extra == 0);
        if (extra) CHECK(p.code == "proc-cap" && pr.code == "proc-cap");
        CHECK(brt::compare(pr, p).agree);
    }
    /* Unknown RAM: both refuse it, never read as room. */
    auto unk = snapshot(100 * GiB, s.ledger.epoch());
    unk.machine.ram_avail = hb::Bytes::unknown();
    const auto pu = brt::production_reference(in, {}, unk);
    CHECK(pu.checked && !pu.ok && pu.code == "unknown-ram");
    CHECK(brt::compare(pu, brt::dry_plan(s.ledger, 1, in, unk)).agree);
    /* An unbounded reading has no byte count to decide on. */
    auto unb = snapshot(100 * GiB, s.ledger.epoch());
    unb.machine.ram_avail = hb::Bytes::unbounded();
    CHECK(!brt::production_reference(in, {}, unb).comparable);
}

TEST(plan_n3_expert_tiers_take_the_host_admission_path_and_agree_at_the_boundary) {
    Fixture s;
    const auto f = moe_spill();
    auto in = inputs(f, 512 * MiB, 2 * GiB);   /* relayout scratch: expert tiers */
    /* 6 floor + 9.5 pins + 24 store + 2 relayout + 8 allowance = 49.5 GiB, both ways. */
    const std::int64_t edge = 49 * GiB + 512 * MiB;
    for (const std::int64_t avail : {edge, edge - 1}) {
        const auto snap = snapshot(avail, s.ledger.epoch());
        const auto p = brt::dry_plan(s.ledger, 1, in, snap);
        for (const bool plan_only : {false, true}) {
            const auto pr = brt::production_reference(in, {plan_only, false}, snap);
            CHECK(pr.checked && pr.path == "host-admission");
            CHECK_EQ(pr.ok, avail == edge);
            CHECK(brt::compare(pr, p).agree);
        }
        CHECK_EQ(p.ok, avail == edge);
        /* The dense plan on the same snapshot: production makes no check of it. */
        const auto d = dense();
        CHECK(!brt::production_reference(inputs(d), {}, snap).checked);
    }
    /* A store the ranks plan past its budget: a loading start's second admission refuses it, as the
     * candidate does; a --plan-only run never makes that call and admits. */
    in.store = {{0, true, 30 * GiB}};
    const auto snap = snapshot(50 * GiB, s.ledger.epoch());
    const auto p = brt::dry_plan(s.ledger, 1, in, snap);
    CHECK_EQ(p.code, std::string("host-floor"));
    const auto loading = brt::production_reference(in, {}, snap);
    CHECK(!loading.ok && loading.code == "host-floor" && loading.path == "host-admission");
    CHECK(brt::compare(loading, p).agree);
    const auto plan_only = brt::production_reference(in, {true, false}, snap);
    CHECK(plan_only.ok);
    CHECK(has(brt::compare(plan_only, p).difference, "reference admits, candidate refuses [host-floor]"));
    const auto all = snapshot(55 * GiB + 512 * MiB, s.ledger.epoch());
    CHECK(brt::production_reference(in, {}, all).ok);
    CHECK(brt::dry_plan(s.ledger, 1, in, all).ok);
    /* A RAM store with no relayout scratch cannot say which path the engine takes. */
    const auto bare = inputs(f);
    const auto nc = brt::production_reference(bare, {}, snapshot(100 * GiB, s.ledger.epoch()));
    CHECK(!nc.comparable);
    CHECK(has(brt::compare(nc, brt::dry_plan(s.ledger, 1, bare, snapshot(100 * GiB, s.ledger.epoch()))).difference,
              "reference not comparable"));
    brt::PlanInputs none;
    CHECK(!brt::production_reference(none, {}, snap).comparable);
}

/* ------------------------------------------------------------------ the plan report (plan_report.h, W2 T1)
 *
 * brilliance.plan-report 1.0 from typed facts. Every output is parsed with the tree's rad::Json and read
 * strictly (report_problem): the 1.0 shape exactly, byte figures in [0, 2^53) or null, every null listed
 * in unknown[] with a reason, no backslash, URL, '@' or environment reference anywhere. The fixtures cover
 * an admitted plan and a refusal. Fleet records model settings by their YAML paths. */

using Json = rad::Json;
constexpr std::int64_t kJsonMax = (std::int64_t{1} << 53) - 1;

bool uint_figure(const Json& j) {
    if (j.is_number_unsigned()) return j.get<std::uint64_t>() <= static_cast<std::uint64_t>(kJsonMax);
    if (j.is_number_integer()) {
        const auto v = j.get<std::int64_t>();
        return v >= 0 && v <= kJsonMax;
    }
    return false;
}

bool utc_text(const Json& j) {
    if (!j.is_string()) return false;
    const std::string s = j.get<std::string>();
    if (s.size() != 24) return false;
    for (std::size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        const char want = i == 4 || i == 7     ? '-'
                          : i == 10              ? 'T'
                          : i == 13 || i == 16   ? ':'
                          : i == 19              ? '.'
                          : i == 23              ? 'Z'
                                                 : '0';   /* a digit */
        if (want == '0' ? !(c >= '0' && c <= '9') : c != want) return false;
    }
    return true;
}

bool code_text(const Json& j) {
    if (!j.is_string()) return false;
    const std::string s = j.get<std::string>();
    if (s.empty() || s.size() > 64) return false;
    for (const char c : s)
        if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-')) return false;
    return true;
}

/* Every string in `j`, keys included, has none of what a path, URL, account or variable needs. */
bool private_strings(const Json& j, std::string* bad) {
    if (j.is_string()) {
        const std::string s = j.get<std::string>();
        for (const char* part : {"\\", ":/", "@", "%", "$", "secret"})
            if (s.find(part) != std::string::npos) {
                *bad = s;
                return false;
            }
        return true;
    }
    if (j.is_object()) {
        for (const auto& [k, v] : j.items())
            if (!private_strings(Json(k), bad) || !private_strings(v, bad)) return false;
        return true;
    }
    if (j.is_array())
        for (const auto& v : j)
            if (!private_strings(v, bad)) return false;
    return true;
}

/* The strict reader: "" when `r` is a plan report this reader takes, else the first problem.
 *   exact  the 1.0 producer's shape: every object's keys, in order, and minor 0
 *   else   a 1.x reader: name and major checked, the keys it knows required, added keys and a higher
 *          minor accepted (an additive minor) */
std::string report_problem(const Json& r, bool exact) {
    std::string why;
    auto bad = [&](const std::string& w) {
        if (why.empty()) why = w;
        return false;
    };
    auto keys = [&](const Json& o, std::initializer_list<const char*> want, const std::string& at) {
        if (!o.is_object()) return bad(at + " is not an object");
        for (const char* k : want)
            if (!o.contains(k)) return bad(at + " lacks " + k);
        if (exact) {
            if (o.size() != want.size()) return bad(at + " has a key the 1.0 producer does not write");
            auto w = want.begin();
            for (const auto& [k, v] : o.items()) {
                (void)v;
                if (k != *w++) return bad(at + "'s keys are out of order");
            }
        }
        return true;
    };
    auto listed = [&](const std::string& field) {
        for (const auto& u : r.at("unknown"))
            if (u.is_object() && u.contains("field") && u.at("field") == field) return true;
        return false;
    };
    /* A byte figure or count: an integer in [0, 2^53), or null listed in unknown[]. */
    auto figure = [&](const Json& j, const std::string& at) {
        if (uint_figure(j)) return true;
        if (!j.is_null()) return bad(at + " is not an integer in [0, 2^53)");
        return listed(at) || bad(at + " is null and not listed in unknown[]");
    };
    auto str_or_listed_null = [&](const Json& j, const std::string& at) {
        if (j.is_string()) return true;
        if (!j.is_null()) return bad(at + " is not a string");
        return listed(at) || bad(at + " is null and not listed in unknown[]");
    };
    auto boolean = [&](const Json& j, const std::string& at) {
        return j.is_boolean() || bad(at + " is not a boolean");
    };

    if (!keys(r, {"schema", "units", "captured_utc", "producer", "identity", "snapshot", "layout", "settings",
                  "fit_notice", "ranks", "host", "verdict", "candidate", "unknown", "not_measured"},
              "plan_report"))
        return why;
    /* unknown[] first: the other checks read it. */
    if (!r.at("unknown").is_array()) return "unknown is not a list";
    for (const auto& u : r.at("unknown"))
        if (!keys(u, {"field", "reason"}, "unknown[]") || !u.at("field").is_string() || !code_text(u.at("reason")))
            return why.empty() ? "unknown[] has an entry without a field or a reason code" : why;

    const Json& schema = r.at("schema");
    if (!keys(schema, {"name", "major", "minor"}, "schema")) return why;
    if (schema.at("name") != std::string(brt::kPlanReportName))
        return "schema.name is not " + std::string(brt::kPlanReportName);
    if (!schema.at("major").is_number_integer() || !schema.at("minor").is_number_integer())
        return "schema major or minor is not an integer";
    if (schema.at("major") != brt::kPlanReportMajor) return "schema.major is not 1";
    if (!uint_figure(schema.at("minor")) || (exact && schema.at("minor") != brt::kPlanReportMinor))
        return "schema.minor is not this producer's";
    if (!keys(r.at("units"), {"memory", "time"}, "units") || r.at("units").at("memory") != "bytes" ||
        r.at("units").at("time") != "utc-iso8601-ms")
        return why.empty() ? "units" : why;
    if (!utc_text(r.at("captured_utc"))) return "captured_utc is not UTC milliseconds";
    const Json& producer = r.at("producer");
    if (!keys(producer, {"command", "plan_only", "reserves", "grants"}, "producer")) return why;
    if (producer.at("plan_only") != true || producer.at("reserves") != false || producer.at("grants") != false)
        return "producer: a plan report reserves and grants nothing";
    const Json& identity = r.at("identity");
    if (!keys(identity, {"model", "revision", "served_name", "profile"}, "identity")) return why;
    for (const char* k : {"model", "profile"})
        if (!str_or_listed_null(identity.at(k), std::string("identity.") + k)) return why;
    for (const char* k : {"revision", "served_name"})
        if (!identity.at(k).is_null() && !identity.at(k).is_string()) return std::string("identity.") + k;

    const Json& snap = r.at("snapshot");
    if (!keys(snap, {"source", "from_utc", "to_utc", "ram", "pin", "cards"}, "snapshot")) return why;
    for (const char* k : {"from_utc", "to_utc"}) {
        const std::string at = std::string("snapshot.") + k;
        if (snap.at(k).is_null() ? !listed(at) : !utc_text(snap.at(k))) return at + " is neither UTC nor listed";
    }
    if (!keys(snap.at("ram"), {"total", "available"}, "snapshot.ram") ||
        !figure(snap.at("ram").at("total"), "snapshot.ram.total") ||
        !figure(snap.at("ram").at("available"), "snapshot.ram.available") ||
        !keys(snap.at("pin"), {"visible_cards", "shared_budget", "proc_pin_cap"}, "snapshot.pin") ||
        !figure(snap.at("pin").at("visible_cards"), "snapshot.pin.visible_cards") ||
        !figure(snap.at("pin").at("shared_budget"), "snapshot.pin.shared_budget") ||
        !figure(snap.at("pin").at("proc_pin_cap"), "snapshot.pin.proc_pin_cap"))
        return why;
    if (!snap.at("cards").is_array()) return "snapshot.cards is not a list";
    for (std::size_t i = 0; i < snap.at("cards").size(); ++i) {
        const Json& c = snap.at("cards").at(i);
        const std::string at = "snapshot.cards[" + std::to_string(i) + "]";
        if (!keys(c, {"rank", "id", "bdf", "integrated", "vram", "other_processes", "vram_free"}, at) ||
            !uint_figure(c.at("rank")) || !str_or_listed_null(c.at("id"), at + ".id") ||
            !str_or_listed_null(c.at("bdf"), at + ".bdf") || !figure(c.at("vram"), at + ".vram") ||
            !figure(c.at("other_processes"), at + ".other_processes") || !figure(c.at("vram_free"), at + ".vram_free"))
            return why.empty() ? at : why;
        if (!c.at("integrated").is_boolean() && !(c.at("integrated").is_null() && listed(at + ".integrated")))
            return at + ".integrated";
    }

    const Json& layout = r.at("layout");
    if (!keys(layout, {"requested", "effective", "changed"}, "layout")) return why;
    for (const char* k : {"requested", "effective"}) {
        const Json& l = layout.at(k);
        if (l.is_null() && std::string(k) == "requested" && listed("layout.requested")) continue;
        if (!keys(l, {"shape", "world", "ranks"}, std::string("layout.") + k) || !l.at("shape").is_string() ||
            !uint_figure(l.at("world")) || !uint_figure(l.at("ranks")))
            return why.empty() ? std::string("layout.") + k : why;
    }
    if (!layout.at("changed").is_boolean() && !(layout.at("changed").is_null() && listed("layout.changed")))
        return "layout.changed";

    const Json& settings = r.at("settings");
    if (!settings.is_array() || settings.size() != std::size(brt::kPlanSettingKeys))
        return "settings is not the 11 keys";
    for (std::size_t i = 0; i < settings.size(); ++i) {
        const Json& s = settings.at(i);
        const std::string at = "settings[" + std::to_string(i) + "]";
        if (!keys(s, {"key", "unit", "requested", "effective", "source", "changed", "changed_by"}, at)) return why;
        if (s.at("key") != std::string(brt::kPlanSettingKeys[i])) return at + ".key";
        const Json& unit = s.at("unit");
        const bool is_bool = unit == "bool";
        if (!is_bool && unit != "count" && unit != "tokens" && unit != "mib") return at + ".unit";
        for (const char* k : {"requested", "effective"}) {
            const Json& v = s.at(k);
            if (v.is_null()) {
                if (!listed(at + "." + k) && !listed(std::string("settings[*].") + k))
                    return at + "." + k + " is null and not listed";
                continue;
            }
            if (is_bool ? !v.is_boolean() : !uint_figure(v)) return at + "." + k + " is not its unit's type";
        }
        const Json& src = s.at("source");
        if (src.is_null() ? !listed(at + ".source")
                          : !(src == "cli" || src == "profile" || src == "environment" || src == "default-or-resolved"))
            return at + ".source";
        const Json& changed = s.at("changed");
        const Json& by = s.at("changed_by");
        if (changed.is_null()) {
            if (!listed("settings[*].changed") || !by.is_null()) return at + ".changed";
        } else if (!changed.is_boolean()) {
            return at + ".changed";
        } else if (changed == true ? !(by == "busy-card-fit" || by == "startup-resolution") : !by.is_null()) {
            return at + ".changed_by does not follow changed";
        }
    }
    if (!r.at("fit_notice").is_null() && !r.at("fit_notice").is_string()) return "fit_notice";

    const Json& ranks = r.at("ranks");
    if (!ranks.is_array() || ranks.empty()) return "ranks";
    for (std::size_t i = 0; i < ranks.size(); ++i) {
        const Json& k = ranks.at(i);
        const std::string at = "ranks[" + std::to_string(i) + "]";
        if (!keys(k, {"rank", "card", "planned", "experts", "budgets"}, at) || !uint_figure(k.at("rank")) ||
            !str_or_listed_null(k.at("card"), at + ".card") || !boolean(k.at("planned"), at + ".planned") ||
            !keys(k.at("experts"), {"bytes", "units"}, at + ".experts"))
            return why.empty() ? at : why;
        for (const char* t : {"bytes", "units"}) {
            const Json& e = k.at("experts").at(t);
            if (e.is_null()) {
                if (k.at("planned") != false || !listed(at + ".experts"))
                    return at + ".experts." + t + " is null on a planned rank";
                continue;
            }
            if (!keys(e, {"vram", "pool", "ram", "drive", "mapped"}, at + ".experts." + t)) return why;
            for (const auto& [n, v] : e.items())
                if (!uint_figure(v)) return at + ".experts." + t + "." + n;
        }
        const Json& bud = k.at("budgets");
        if (!keys(bud, {"pool", "ram_share", "ram_store_allocated", "vram_committed", "vram_pools"}, at + ".budgets"))
            return why;
        for (const auto& [n, v] : bud.items())
            if (!figure(v, at + ".budgets." + n)) return why;
    }

    const Json& host = r.at("host");
    if (!keys(host, {"charges", "floor", "required_available", "available", "shortfall", "pins_lower_bound"}, "host"))
        return why;
    if (host.at("charges").is_null()) {
        if (!listed("host.charges")) return "host.charges is null and not listed";
    } else if (!keys(host.at("charges"), {"pinned", "pageable", "misc"}, "host.charges") ||
               !figure(host.at("charges").at("pinned"), "host.charges.pinned") ||
               !figure(host.at("charges").at("pageable"), "host.charges.pageable") ||
               !figure(host.at("charges").at("misc"), "host.charges.misc")) {
        return why;
    }
    for (const char* k : {"floor", "required_available", "available", "shortfall"})
        if (!figure(host.at(k), std::string("host.") + k)) return why;
    if (!host.at("pins_lower_bound").is_boolean() &&
        !(host.at("pins_lower_bound").is_null() && listed("host.pins_lower_bound")))
        return "host.pins_lower_bound";
    if (!host.at("charges").is_null()) {
        const Json& c = host.at("charges");
        const std::int64_t need = host.at("floor").get<std::int64_t>() + c.at("pinned").get<std::int64_t>() +
                                  c.at("pageable").get<std::int64_t>() + c.at("misc").get<std::int64_t>();
        if (host.at("required_available") != need) return "host.required_available is not the floor and the charges";
        if (!host.at("available").is_null() &&
            host.at("shortfall") != std::max<std::int64_t>(0, need - host.at("available").get<std::int64_t>()))
            return "host.shortfall is not required less available";
    }

    const Json& verdict = r.at("verdict");
    if (!keys(verdict, {"ok", "code", "stage", "text", "limiting", "estimate_only"}, "verdict") ||
        !boolean(verdict.at("ok"), "verdict.ok") || !verdict.at("code").is_string())
        return why.empty() ? "verdict" : why;
    if (verdict.at("stage") != "before-the-pools" && verdict.at("stage") != "from-the-plans") return "verdict.stage";
    if (verdict.at("estimate_only") != true) return "verdict.estimate_only";
    if (!verdict.at("text").is_string() && !(verdict.at("text").is_null() && listed("verdict.text")))
        return "verdict.text";
    if (verdict.at("ok") == true) {
        if (verdict.at("code") != "" || !verdict.at("limiting").is_null()) return "verdict: an admission with a code";
    } else {
        if (!code_text(verdict.at("code"))) return "verdict.code";
        const Json& lim = verdict.at("limiting");
        if (lim.is_null()) {
            if (!listed("verdict.limiting")) return "verdict.limiting is null and not listed";
        } else if (!keys(lim, {"resource", "code"}, "verdict.limiting") || lim.at("code") != verdict.at("code")) {
            return why.empty() ? "verdict.limiting.code" : why;
        }
    }

    const Json& cand = r.at("candidate");
    if (cand.is_null()) {
        if (!listed("candidate")) return "candidate is null and not listed";
    } else {
        if (!keys(cand, {"ok", "code", "reference_path", "agree", "difference", "unverified_cards"}, "candidate") ||
            !boolean(cand.at("ok"), "candidate.ok") || !boolean(cand.at("agree"), "candidate.agree") ||
            !cand.at("code").is_string() || !cand.at("unverified_cards").is_array())
            return why.empty() ? "candidate" : why;
        const Json& path = cand.at("reference_path");
        if (!path.is_null() && path != "host-admission" && path != "staging-only" && path != "none")
            return "candidate.reference_path";
        if (cand.at("agree") == true && cand.at("difference") != "") return "candidate: agreement with a difference";
        for (const auto& u : cand.at("unverified_cards"))
            if (!keys(u, {"card", "reason"}, "candidate.unverified_cards[]") || !code_text(u.at("reason")))
                return why.empty() ? "candidate.unverified_cards[]" : why;
    }
    const Json& nm = r.at("not_measured");
    if (!nm.is_array() || nm.size() != 2 || nm.at(0) != "card_vram_in_use" || nm.at(1) != "card_live_local_budget")
        return "not_measured";
    std::string leak;
    if (!private_strings(r, &leak)) return "a string carries a path, URL, account or variable: " + leak;
    return "";
}

/* The report as Json, after a strict exact read; a refusal or a problem fails the case. */
Json read_report(const brt::PlanReport& p) {
    CHECK(p.ok);
    CHECK(p.code.empty());
    if (!p.ok || p.json.empty()) throw std::runtime_error("plan report refused [" + p.code + "]: " + p.text);
    CHECK(p.json.find('\n') == std::string::npos);   /* compact: the seam appends it after device_budgets */
    const Json j = Json::parse(p.json, nullptr, false);
    CHECK(!j.is_discarded());
    if (j.is_discarded()) throw std::runtime_error("plan report is not JSON");
    CHECK_EQ(report_problem(j, true), std::string());
    CHECK_EQ(report_problem(j, false), std::string());
    return j;
}

bool unknown_has(const Json& r, const char* field, const char* reason) {
    for (const auto& u : r.at("unknown"))
        if (u.at("field") == field && u.at("reason") == reason) return true;
    return false;
}

const Json& setting_row(const Json& r, const char* key) {
    for (const auto& s : r.at("settings"))
        if (s.at("key") == key) return s;
    throw std::runtime_error(std::string("no setting ") + key);
}

/* The fixtures' scene: one card on pci-bus:3, a MoE spill with an 8 GiB pinned pool and a 2 GiB RAM
 * store, the busy-card fit lowered --max-num-seqs from 4 to 2. Synthetic figures, as in the fixtures. */
struct ReportScene {
    brt::EngineFacts   facts;
    brt::SnapshotFacts snap;
    brt::EngineVerdict verdict;
    brt::Capacity      cap;
    std::int64_t       captured = 0;
    bool               with_reference = true;

    brt::DryPlan candidate() const {
        brt::Ledger ledger;
        return brt::dry_preflight(ledger, brt::engine_inputs(facts), cap);
    }
    brt::PlanReport report() const { return report_with(candidate()); }
    brt::PlanReport report_with(const brt::DryPlan& c) const {
        const auto in = brt::engine_inputs(facts);
        const auto ref = brt::production_reference(in.view(), {true, false}, cap);
        return brt::plan_report_json(facts, c, with_reference ? &ref : nullptr, snap, verdict, captured);
    }
};

brt::SettingsFacts scene_settings(std::int64_t seqs) {
    brt::SettingsFacts s;
    s.tp = 1;
    s.ppc_rank = -1;
    s.weights_disk_tier = true;
    s.max_ctx = 32768;
    s.max_seqs = seqs;
    s.host_pool_total_mib = 8192;
    s.expert_ram_mib = 2048;
    s.vram_weights_mib = 20480;
    s.vram_kv_mib = 4096;
    s.model = "D:\\models\\example\\example-moe-q8.rad";
    s.served_name = "example-moe";
    for (const char* k : {"--tp", "--max-model-len", "--max-num-seqs", "--host-pool-mib", "--expert-ram-mib"})
        s.given.emplace_back(k, std::string("models.example-moe.") + (k + 2));
    return s;
}

brt::Fact known(std::int64_t v) { return {true, v, ""}; }
brt::Fact unread(const char* reason) { return {false, 0, reason}; }

ReportScene success_scene() {
    ReportScene s;
    brt::EngineFacts& f = s.facts;
    f.has_requested = f.has_effective = true;
    f.requested = scene_settings(4);
    f.effective = scene_settings(2);
    brt::RankFacts r;
    r.rank = 0;
    r.planned = r.has_settings = r.has_plan = true;
    r.settings = f.effective;
    r.plan_rank = 0;
    r.plan_world = 1;
    r.ram_budget = 2048 * MiB;
    r.ram_bytes = 1584 * MiB;   /* held units, aligned: more than the 1536 MiB expert payload */
    const std::int64_t units[5] = {2048, 896, 192, 0, 0};
    for (int i = 0; i < 5; ++i) {
        r.tier_units[i] = units[i];
        r.tier_bytes[i] = units[i] * 8 * MiB;
    }
    r.bdf = "0000:03:00.0";
    r.selected_bus = 3;
    r.device = {true, 768 * MiB, 64 * MiB, 256 * MiB};
    f.ranks.push_back(r);
    f.relay_scratch = 64 * MiB;
    f.profile = "C:\\Users\\user\\profiles\\example-moe-1card.yaml";
    f.checkpoint_pins = {true, 0};
    f.activation_pins = {true, 0};

    s.snap.times_known = true;
    s.snap.from_unix_ms = 1797282338020;   /* 2026-12-14T21:05:38.020Z */
    s.snap.to_unix_ms = 1797282338031;
    s.snap.ram_total = known(134754598912);
    s.snap.ram_available = known(90 * GiB);
    s.snap.visible_cards = known(1);
    s.snap.shared_budget = known(100 * GiB);
    s.snap.proc_pin_cap = known(98 * GiB);
    brt::SnapshotCard c;
    c.rank = 0;
    c.bdf = "0000:03:00.0";
    c.integrated = {true, false, ""};
    c.vram = known(32 * GiB);
    c.other_processes = known(2 * GiB);
    c.vram_free = unread("vram-not-read");
    s.snap.cards.push_back(c);

    s.verdict.ok = true;
    s.verdict.stage = brt::VerdictStage::FromThePlans;
    s.verdict.charges = {true, 8 * GiB, 2 * GiB, 8 * GiB, 6 * GiB, false};
    s.verdict.fit_changes = {{"--max-num-seqs", 4, 2}};
    s.verdict.fit_notice = "other programs hold 2.0 GiB on this card: serving 2 concurrent requests instead of 4";

    s.cap.machine.visible = s.cap.machine.selected = 1;
    s.cap.machine.shared_budget = hb::Bytes::known(100 * GiB);
    s.cap.machine.ram_total = hb::Bytes::known(134754598912);
    s.cap.machine.ram_avail = hb::Bytes::known(90 * GiB);
    s.cap.machine.commit_avail = hb::Bytes::known(200 * GiB);
    s.cap.machine.job_object = hb::Bytes::unbounded();
    s.cap.epoch = brt::Ledger().epoch();   /* read from the fresh ledger each candidate is planned on */
    s.captured = 1797282341512;   /* 2026-12-14T21:05:41.512Z */
    return s;
}

/* The fixtures' refusal: a 32 GB PC refuses [host-floor] before the pools; the planner never ran. */
ReportScene refusal_scene() {
    ReportScene s = success_scene();
    s.facts.effective = scene_settings(4);
    brt::RankFacts& r = s.facts.ranks.front();
    r.settings = s.facts.effective;
    r.planned = false;
    r.ram_bytes = 0;
    for (int i = 0; i < 5; ++i) r.tier_bytes[i] = r.tier_units[i] = 0;
    s.snap.from_unix_ms = 1797282726880;
    s.snap.to_unix_ms = 1797282726889;
    s.snap.ram_total = known(32 * GiB);
    s.snap.ram_available = known(14 * GiB);
    s.snap.shared_budget = known(15 * GiB);
    s.snap.proc_pin_cap = known(13 * GiB);
    s.snap.cards.front().other_processes = known(0);
    s.verdict = {};
    s.verdict.ok = false;
    s.verdict.code = "host-floor";
    s.verdict.stage = brt::VerdictStage::BeforeThePools;
    s.verdict.text = "host memory check [host-floor]: not enough evidence of fit; the plan needs 24.0 GiB available "
                     "(6.0 GiB floor included), 14.0 GiB is available";
    s.verdict.limiting = brt::LimitingResource::HostRam;
    s.verdict.charges = {true, 8 * GiB, 2 * GiB, 8 * GiB, 6 * GiB, false};
    s.cap.machine.shared_budget = hb::Bytes::known(15 * GiB);
    s.cap.machine.ram_total = hb::Bytes::known(32 * GiB);
    s.cap.machine.ram_avail = hb::Bytes::known(14 * GiB);
    s.captured = 1797282727301;
    return s;
}

/* plan.rank0.success.json's plan_report. */
const char* const kSuccessReport = R"json({"schema":{"name":"brilliance.plan-report","major":1,"minor":0},"units":{"memory":"bytes","time":"utc-iso8601-ms"},"captured_utc":"2026-12-14T21:05:41.512Z","producer":{"command":"radiance --estimate-gpu-memory","plan_only":true,"reserves":false,"grants":false},"identity":{"model":"example-moe-q8.rad","revision":null,"served_name":"example-moe","profile":"example-moe-1card.yaml"},"snapshot":{"source":"engine-host-probe","from_utc":"2026-12-14T21:05:38.020Z","to_utc":"2026-12-14T21:05:38.031Z","ram":{"total":134754598912,"available":96636764160},"pin":{"visible_cards":1,"shared_budget":107374182400,"proc_pin_cap":105226698752},"cards":[{"rank":0,"id":"pci-bus:3","bdf":"0000:03:00.0","integrated":false,"vram":34359738368,"other_processes":2147483648,"vram_free":null}]},"layout":{"requested":{"shape":"one","world":1,"ranks":1},"effective":{"shape":"one","world":1,"ranks":1},"changed":false},"settings":[{"key":"--tp","unit":"count","requested":1,"effective":1,"source":"profile","changed":false,"changed_by":null},{"key":"--process-per-card","unit":"bool","requested":false,"effective":false,"source":"default-or-resolved","changed":false,"changed_by":null},{"key":"--max-model-len","unit":"tokens","requested":32768,"effective":32768,"source":"profile","changed":false,"changed_by":null},{"key":"--max-num-seqs","unit":"count","requested":4,"effective":2,"source":"profile","changed":true,"changed_by":"busy-card-fit"},{"key":"--host-pool-mib","unit":"mib","requested":8192,"effective":8192,"source":"profile","changed":false,"changed_by":null},{"key":"--expert-ram-mib","unit":"mib","requested":2048,"effective":2048,"source":"profile","changed":false,"changed_by":null},{"key":"--weights-disk-tier","unit":"bool","requested":true,"effective":true,"source":"default-or-resolved","changed":false,"changed_by":null},{"key":"--weights-file-relayout","unit":"bool","requested":false,"effective":false,"source":"default-or-resolved","changed":false,"changed_by":null},{"key":"--prefix-cache-mib","unit":"mib","requested":0,"effective":0,"source":"default-or-resolved","changed":false,"changed_by":null},{"key":"--vram-weights-mib","unit":"mib","requested":20480,"effective":20480,"source":"default-or-resolved","changed":false,"changed_by":null},{"key":"--vram-kv-mib","unit":"mib","requested":4096,"effective":4096,"source":"default-or-resolved","changed":false,"changed_by":null}],"fit_notice":"other programs hold 2.0 GiB on this card: serving 2 concurrent requests instead of 4","ranks":[{"rank":0,"card":"pci-bus:3","planned":true,"experts":{"bytes":{"vram":17179869184,"pool":7516192768,"ram":1610612736,"drive":0,"mapped":0},"units":{"vram":2048,"pool":896,"ram":192,"drive":0,"mapped":0}},"budgets":{"pool":8589934592,"ram_share":2147483648,"ram_store_allocated":1660944384,"vram_committed":26910654464,"vram_pools":25769803776}}],"host":{"charges":{"pinned":8589934592,"pageable":2147483648,"misc":8589934592},"floor":6442450944,"required_available":25769803776,"available":96636764160,"shortfall":0,"pins_lower_bound":false},"verdict":{"ok":true,"code":"","stage":"from-the-plans","text":"","limiting":null,"estimate_only":true},"candidate":{"ok":true,"code":"","reference_path":"host-admission","agree":true,"difference":"","unverified_cards":[{"card":"pci-bus:3","reason":"vram-not-read"}]},"unknown":[{"field":"snapshot.cards[0].vram_free","reason":"vram-not-read"}],"not_measured":["card_vram_in_use","card_live_local_budget"]})json";

/* plan.rank0.refusal.json's plan_report. */
const char* const kRefusalReport = R"json({"schema":{"name":"brilliance.plan-report","major":1,"minor":0},"units":{"memory":"bytes","time":"utc-iso8601-ms"},"captured_utc":"2026-12-14T21:12:07.301Z","producer":{"command":"radiance --estimate-gpu-memory","plan_only":true,"reserves":false,"grants":false},"identity":{"model":"example-moe-q8.rad","revision":null,"served_name":"example-moe","profile":"example-moe-1card.yaml"},"snapshot":{"source":"engine-host-probe","from_utc":"2026-12-14T21:12:06.880Z","to_utc":"2026-12-14T21:12:06.889Z","ram":{"total":34359738368,"available":15032385536},"pin":{"visible_cards":1,"shared_budget":16106127360,"proc_pin_cap":13958643712},"cards":[{"rank":0,"id":"pci-bus:3","bdf":"0000:03:00.0","integrated":false,"vram":34359738368,"other_processes":0,"vram_free":null}]},"layout":{"requested":{"shape":"one","world":1,"ranks":1},"effective":{"shape":"one","world":1,"ranks":1},"changed":false},"settings":[{"key":"--tp","unit":"count","requested":1,"effective":1,"source":"profile","changed":false,"changed_by":null},{"key":"--process-per-card","unit":"bool","requested":false,"effective":false,"source":"default-or-resolved","changed":false,"changed_by":null},{"key":"--max-model-len","unit":"tokens","requested":32768,"effective":32768,"source":"profile","changed":false,"changed_by":null},{"key":"--max-num-seqs","unit":"count","requested":4,"effective":4,"source":"profile","changed":false,"changed_by":null},{"key":"--host-pool-mib","unit":"mib","requested":8192,"effective":8192,"source":"profile","changed":false,"changed_by":null},{"key":"--expert-ram-mib","unit":"mib","requested":2048,"effective":2048,"source":"profile","changed":false,"changed_by":null},{"key":"--weights-disk-tier","unit":"bool","requested":true,"effective":true,"source":"default-or-resolved","changed":false,"changed_by":null},{"key":"--weights-file-relayout","unit":"bool","requested":false,"effective":false,"source":"default-or-resolved","changed":false,"changed_by":null},{"key":"--prefix-cache-mib","unit":"mib","requested":0,"effective":0,"source":"default-or-resolved","changed":false,"changed_by":null},{"key":"--vram-weights-mib","unit":"mib","requested":20480,"effective":20480,"source":"default-or-resolved","changed":false,"changed_by":null},{"key":"--vram-kv-mib","unit":"mib","requested":4096,"effective":4096,"source":"default-or-resolved","changed":false,"changed_by":null}],"fit_notice":null,"ranks":[{"rank":0,"card":"pci-bus:3","planned":false,"experts":{"bytes":null,"units":null},"budgets":{"pool":8589934592,"ram_share":null,"ram_store_allocated":null,"vram_committed":26910654464,"vram_pools":25769803776}}],"host":{"charges":{"pinned":8589934592,"pageable":2147483648,"misc":8589934592},"floor":6442450944,"required_available":25769803776,"available":15032385536,"shortfall":10737418240,"pins_lower_bound":false},"verdict":{"ok":false,"code":"host-floor","stage":"before-the-pools","text":"host memory check [host-floor]: not enough evidence of fit; the plan needs 24.0 GiB available (6.0 GiB floor included), 14.0 GiB is available","limiting":{"resource":"host-ram","code":"host-floor"},"estimate_only":true},"candidate":null,"unknown":[{"field":"snapshot.cards[0].vram_free","reason":"vram-not-read"},{"field":"ranks[0].experts","reason":"not-planned"},{"field":"ranks[0].budgets.ram_share","reason":"not-planned"},{"field":"ranks[0].budgets.ram_store_allocated","reason":"not-planned"},{"field":"candidate","reason":"not-planned"}],"not_measured":["card_vram_in_use","card_live_local_budget"]})json";

TEST(report_setting_sources_follow_fleet_paths_and_environment_overrides) {
    ReportScene s = success_scene();
    s.facts.effective.given = {{"--tp", "command line"},
                               {"--max-model-len", "models.private.label.max-model-len"},
                               {"--max-num-seqs", "environment (BRILLIANCE_MODEL_PARALLEL)"},
                               {"--host-pool-mib", "models.wrong.max-num-seqs"},
                               {"--expert-ram-mib", "environment (secret=value)"}};
    s.facts.ranks.front().settings = s.facts.effective;
    const auto result = s.report();
    const Json j = read_report(result);
    CHECK(setting_row(j, "--tp").at("source") == "cli");
    CHECK(setting_row(j, "--max-model-len").at("source") == "profile");
    CHECK(setting_row(j, "--max-num-seqs").at("source") == "environment");
    CHECK(setting_row(j, "--host-pool-mib").at("source").is_null());
    CHECK(setting_row(j, "--expert-ram-mib").at("source").is_null());
    for (const char* raw : {"private.label", "BRILLIANCE_MODEL_PARALLEL", "secret=value"})
        CHECK(result.json.find(raw) == std::string::npos);
}

TEST(report_t1_moe_spill_busy_card_fit_is_the_success_fixture) {
    const ReportScene s = success_scene();
    const auto c = s.candidate();
    REQUIRE(c.ok);   /* the candidate admits, with card 3's free VRAM unverified */
    const Json j = read_report(s.report_with(c));
    const Json want = Json::parse(kSuccessReport);
    CHECK_EQ(report_problem(want, true), std::string());   /* the fixture itself reads strictly */
    CHECK(j == want);
    if (!(j == want)) std::printf("  got  %s\n  want %s\n", j.dump().c_str(), want.dump().c_str());
    /* Typed values, not text: numbers and booleans, and only the fit's change attributed to it. */
    const Json& seqs = setting_row(j, "--max-num-seqs");
    CHECK(seqs.at("requested").is_number_integer() && seqs.at("effective").is_number_integer());
    CHECK(setting_row(j, "--weights-disk-tier").at("effective").is_boolean());
    /* The agreement is compare()'s on the production path, never assumed. */
    const auto in = brt::engine_inputs(s.facts);
    CHECK(brt::compare(brt::production_reference(in.view(), {true, false}, s.cap), c).agree);
}

TEST(report_t1_not_planned_rank_reports_null_experts_never_zero) {
    const ReportScene s = refusal_scene();
    const auto c = s.candidate();
    CHECK(!c.ok);
    CHECK_EQ(c.code, std::string("not-planned"));   /* refused before the ledger: not comparable */
    const Json j = read_report(s.report_with(c));
    CHECK(j == Json::parse(kRefusalReport));
    const Json& rank = j.at("ranks").at(0);
    CHECK(rank.at("planned") == false);
    CHECK(rank.at("experts").at("bytes").is_null());   /* never a 0 that reads as "no experts" */
    CHECK(rank.at("experts").at("units").is_null());
    CHECK(rank.at("budgets").at("ram_share").is_null());
    CHECK(unknown_has(j, "ranks[0].experts", "not-planned"));
    CHECK(j.at("candidate").is_null());
    CHECK(unknown_has(j, "candidate", "not-planned"));
    /* The engine's verdict and its shortfall stand on their own. */
    CHECK(j.at("verdict").at("ok") == false);
    CHECK(j.at("verdict").at("limiting").at("resource") == "host-ram");
    CHECK(j.at("host").at("shortfall") == 10 * GiB);
    CHECK(j.at("host").at("required_available") == 24 * GiB);
}

TEST(report_only_attributes_the_final_value_to_the_busy_card_fit) {
    auto s = success_scene();
    const auto baseline = read_report(s.report());
    CHECK(setting_row(baseline, "--max-num-seqs").at("changed_by") == "busy-card-fit");
    CHECK(baseline.at("fit_notice").is_string());

    // A 4 -> 2 fit followed by startup choosing 3 is not a 4 -> 3 fit.
    s.facts.effective.max_seqs = s.facts.ranks.front().settings.max_seqs = 3;
    const auto later = read_report(s.report());
    CHECK(setting_row(later, "--max-num-seqs").at("effective") == 3);
    CHECK(setting_row(later, "--max-num-seqs").at("changed_by") == "startup-resolution");
    CHECK(later.at("fit_notice").is_null());

    s = success_scene();
    s.verdict.fit_changes.front().before = 3;
    const auto earlier = read_report(s.report());
    CHECK(setting_row(earlier, "--max-num-seqs").at("changed_by") == "startup-resolution");
    CHECK(earlier.at("fit_notice").is_null());
    s.verdict.fit_changes.push_back({"--max-num-seqs", 4, 2});
    CHECK(!s.report().ok);
}

TEST(report_t1_dense_and_busy_card_fit_from_real_types_are_typed_and_strict) {
    /* The busy-card fit on real rad::Config and rad::Plan: fewer sequences, the file tier on, and
     * fit_expert_ram's store -- three settings the fit changed, named by the caller. */
    const Fitted m;
    const auto facts = brt::engine_facts(m.view());
    const auto e = brt::engine_inputs(facts);
    REQUIRE(e.ok);
    brt::Capacity cap = success_scene().cap;
    cap.machine.ram_avail = hb::Bytes::known(100 * GiB);
    brt::Ledger ledger;
    const auto c = brt::dry_preflight(ledger, e, cap);
    REQUIRE(c.ok);
    const auto ref = brt::production_reference(e.view(), {true, false}, cap);
    brt::SnapshotFacts snap = success_scene().snap;
    snap.ram_available = known(100 * GiB);
    brt::EngineVerdict v;
    v.ok = true;
    v.stage = brt::VerdictStage::FromThePlans;
    v.charges = {true, 8 * GiB, 4 * GiB, 8 * GiB, 6 * GiB, false};
    v.fit_changes = {{"--max-num-seqs", m.requested.max_seqs, m.effective.max_seqs},
                     {"--weights-disk-tier", 0, 1},
                     {"--expert-ram-mib", 0, m.effective.expert_ram_mib}};
    const auto p = brt::plan_report_json(facts, c, &ref, snap, v, 1797282341512);
    const Json j = read_report(p);
    CHECK(j.at("identity").at("model") == "Model-Q8.rad");
    CHECK(j.at("identity").at("profile") == "model-1card.yaml");
    CHECK(p.json.find("secret") == std::string::npos);   /* launched()'s api key never reaches it */
    const Json& ram = setting_row(j, "--expert-ram-mib");
    CHECK(ram.at("requested") == 0);
    CHECK(ram.at("effective") == m.effective.expert_ram_mib);
    CHECK(ram.at("changed_by") == "busy-card-fit");
    CHECK(ram.at("source") == "default-or-resolved");   /* "derived from the busy-card fit": no text copied */
    CHECK(setting_row(j, "--weights-disk-tier").at("requested") == false);
    CHECK(setting_row(j, "--weights-disk-tier").at("effective") == true);
    CHECK(setting_row(j, "--max-num-seqs").at("effective") == 1);
    CHECK(setting_row(j, "--tp").at("changed") == false);
    CHECK(setting_row(j, "--tp").at("changed_by").is_null());
    /* A change the caller does not name as the fit's is the startup's, never the fit's. */
    v.fit_changes = {{"--max-num-seqs", m.requested.max_seqs, m.effective.max_seqs}};
    const Json k = read_report(brt::plan_report_json(facts, c, &ref, snap, v, 1797282341512));
    CHECK(setting_row(k, "--weights-disk-tier").at("changed_by") == "startup-resolution");
    CHECK(setting_row(k, "--max-num-seqs").at("changed_by") == "busy-card-fit");
    /* Tiers as the plan put them: bytes and units per tier, the allocated store beside its payload. */
    const Json& rank = j.at("ranks").at(0);
    CHECK(rank.at("experts").at("bytes").at("vram") == 2 * GiB);
    CHECK(rank.at("experts").at("units").at("pool") == 2);
    CHECK(rank.at("budgets").at("ram_store_allocated") == 3 * GiB + 64 * MiB);

    /* Dense: no routed expert anywhere is a measured 0, and VRAM without device figures is null. */
    rad::Config cfg = launched();
    const rad::Config requested = cfg;
    rad::Plan plan;
    View dv;
    dv.requested = &requested;
    dv.effective = &cfg;
    ViewRank r;
    r.rank = 0;
    r.planned = true;
    r.settings = &cfg;
    r.plan = &plan;
    r.bdf = "0000:03:00.0";
    dv.ranks.push_back(r);
    const auto dfacts = brt::engine_facts(dv);
    const auto de = brt::engine_inputs(dfacts);
    REQUIRE(de.ok);
    const auto dc = brt::dry_preflight(ledger, de, cap);
    const auto dref = brt::production_reference(de.view(), {true, false}, cap);
    v.fit_changes.clear();
    v.charges = {true, 8 * GiB, 0, 8 * GiB, 6 * GiB, false};
    const Json d = read_report(brt::plan_report_json(dfacts, dc, &dref, snap, v, 1797282341512));
    const Json& dr = d.at("ranks").at(0);
    for (const char* t : {"vram", "pool", "ram", "drive", "mapped"}) {
        CHECK(dr.at("experts").at("bytes").at(t) == 0);
        CHECK(dr.at("experts").at("units").at(t) == 0);
    }
    CHECK(dr.at("budgets").at("vram_committed").is_null());
    CHECK(unknown_has(d, "ranks[0].budgets.vram_committed", "vram-figures-not-recorded"));
    CHECK(unknown_has(d, "candidate.ranks[0].vram", "vram-figures-not-recorded"));
}

TEST(report_privacy_paths_credentials_and_free_text_never_reach_the_report) {
    for (const auto& [model, label] :
         {std::pair<const char*, const char*>{"C:\\x\\y.rad", "y.rad"}, {"/a/b.rad", "b.rad"},
          {"\\\\server\\share\\m.rad", "m.rad"}, {"C:m.rad", "m.rad"}, {"owner/name", "owner/name"}}) {
        ReportScene s = success_scene();
        s.facts.effective.model = s.facts.requested.model = model;
        const Json j = read_report(s.report());
        CHECK(j.at("identity").at("model") == label);
    }
    ReportScene s = success_scene();
    s.facts.effective.model = s.facts.requested.model = "user@owner/name";   /* an account in a repository id */
    s.facts.effective.served_name = s.facts.requested.served_name = "admin:hunter2";
    s.facts.effective.revision = s.facts.requested.revision = "refs/pr/1";
    s.facts.profile = "\\\\server\\share\\profiles\\p.yaml";
    /* Config::given's text: a path, and a value -- neither is copied. */
    s.facts.effective.given = {{"--tp", "C:\\cfg\\secret.yaml"}, {"--max-num-seqs", "HF_TOKEN=hf_secret"},
                               {"--host-pool-mib", "BRILLIANCE_HOST_POOL_MIB"}};
    s.facts.ranks.front().settings = s.facts.effective;
    s.verdict.fit_notice = "see C:\\logs\\fit.txt for the secret";
    const auto p = s.report();
    const Json j = read_report(p);
    for (const char* part : {"secret", "hunter2", "user@", "cfg", "logs", "server", "HF_TOKEN", "BRILLIANCE_"})
        CHECK(p.json.find(part) == std::string::npos);
    CHECK(p.json.find('\\') == std::string::npos);
    CHECK(j.at("identity").at("model").is_null());
    CHECK(unknown_has(j, "identity.model", "label-withheld"));
    CHECK(j.at("identity").at("served_name").is_null());
    CHECK(unknown_has(j, "identity.served_name", "label-withheld"));
    CHECK(j.at("identity").at("revision").is_null());
    CHECK(unknown_has(j, "identity.revision", "label-withheld"));
    CHECK(j.at("identity").at("profile") == "p.yaml");
    CHECK(setting_row(j, "--tp").at("source").is_null());
    CHECK(unknown_has(j, "settings[0].source", "source-unrecognized"));
    CHECK(setting_row(j, "--max-num-seqs").at("source").is_null());
    CHECK(setting_row(j, "--host-pool-mib").at("source") == "environment");   /* the name's kind, not the name */
    CHECK(j.at("fit_notice").is_null());
    CHECK(unknown_has(j, "fit_notice", "text-withheld"));
    /* The engine's refusal text is display-only: a path in it withholds it; the code still stands. */
    ReportScene r = refusal_scene();
    r.verdict.text = "host memory check [host-floor]: see /home/user/.config";
    const Json k = read_report(r.report());
    CHECK(k.at("verdict").at("text").is_null());
    CHECK(unknown_has(k, "verdict.text", "text-withheld"));
    CHECK(k.at("verdict").at("code") == "host-floor");
    /* A refusal never echoes an input's text. */
    ReportScene bad = success_scene();
    bad.verdict.ok = false;
    bad.verdict.code = "C:\\secret";
    const auto q = bad.report();
    CHECK(!q.ok);
    CHECK(q.json.empty());
    CHECK(q.text.find("secret") == std::string::npos);
}

TEST(report_t1_requested_not_captured_is_null_for_every_setting) {
    for (const bool same : {false, true}) {
        ReportScene s = success_scene();
        if (same) s.facts.same_settings = true;   /* the "copy" is the effective object itself */
        else s.facts.has_requested = false;
        const Json j = read_report(s.report());
        for (const auto& row : j.at("settings")) {
            CHECK(row.at("requested").is_null());
            CHECK(row.at("changed").is_null());
            CHECK(row.at("changed_by").is_null());
            CHECK(!row.at("effective").is_null());
        }
        CHECK(j.at("layout").at("requested").is_null());   /* never the effective layout copied */
        CHECK(j.at("layout").at("changed").is_null());
        CHECK(unknown_has(j, "settings[*].requested", "requested-not-captured"));
        CHECK(unknown_has(j, "layout.requested", "requested-not-captured"));
        CHECK(setting_row(j, "--max-num-seqs").at("effective") == 2);
    }
}

TEST(report_t1_strict_reader_refuses_wrong_name_or_major_and_takes_minor_additions) {
    const Json good = read_report(success_scene().report());
    auto both = [&](const Json& j) { return std::make_pair(report_problem(j, true), report_problem(j, false)); };
    {
        Json j = good;
        j["schema"]["name"] = "brilliance.plan-reports";
        const auto [e, t] = both(j);
        CHECK(has(e, "schema.name") && has(t, "schema.name"));
    }
    {
        Json j = good;
        j["schema"]["major"] = 2;
        const auto [e, t] = both(j);
        CHECK(has(e, "major") && has(t, "major"));
    }
    {
        Json j = good;
        j["schema"]["major"] = "1";
        CHECK(!report_problem(j, false).empty());
    }
    {
        Json j = good;
        j["schema"] = "brilliance.plan-report 1.0";
        CHECK(!report_problem(j, false).empty());
    }
    {   /* An additive minor: a 1.x reader takes it, the 1.0 producer's exact shape does not. */
        Json j = good;
        j["schema"]["minor"] = 1;
        j["a_minor_1_field"] = Json::object({});
        j["snapshot"]["a_minor_1_fact"] = 7;
        CHECK_EQ(report_problem(j, false), std::string());
        CHECK(!report_problem(j, true).empty());
    }
    {
        Json j = good;
        j.erase("host");
        CHECK(has(report_problem(j, false), "lacks host"));
    }
    for (const Json& bad : {Json(-1), Json(static_cast<long long>(std::int64_t{1} << 53)), Json(1.5), Json("8")}) {
        Json j = good;
        j["host"]["available"] = bad;
        CHECK(!report_problem(j, false).empty());
    }
    {   /* A null with no reason is not an unknown: it is refused. */
        Json j = good;
        j["snapshot"]["ram"]["total"] = nullptr;
        CHECK(has(report_problem(j, false), "not listed"));
    }
    {
        Json j = good;
        j["identity"]["profile"] = "C:\\profiles\\p.yaml";
        CHECK(has(report_problem(j, false), "path"));
    }
    {
        Json j = good;
        j["settings"][3]["changed_by"] = nullptr;   /* changed with no attribution */
        CHECK(has(report_problem(j, false), "changed_by"));
    }
}

TEST(report_invalid_facts_refuse_the_whole_report) {
    auto refused = [](const ReportScene& s, const char* code) {
        const auto p = s.report();
        CHECK(!p.ok);
        CHECK(p.json.empty());
        CHECK_EQ(p.code, std::string(code));
        return !p.ok && p.code == code;
    };
    auto mutate = [&](auto change, const char* code) {
        ReportScene s = success_scene();
        change(s);
        return refused(s, code);
    };
    CHECK(mutate([](ReportScene& s) { s.snap.ram_total = known(-1); }, "invalid"));
    CHECK(mutate([](ReportScene& s) { s.snap.ram_total = known(64 * GiB); }, "inconsistent"));   /* < Available */
    CHECK(mutate([](ReportScene& s) { s.snap.cards[0].vram = known(std::int64_t{1} << 53); }, "overflow"));
    CHECK(mutate([](ReportScene& s) { s.snap.shared_budget = {false, 0, ""}; }, "invalid"));   /* no reason */
    CHECK(mutate([](ReportScene& s) { s.snap.shared_budget = {true, 5, "guessed"}; }, "invalid"));   /* known + one */
    CHECK(mutate([](ReportScene& s) { s.snap.proc_pin_cap = unread("Not A Code"); }, "invalid"));
    CHECK(mutate([](ReportScene& s) { s.snap.cards[0].integrated = {false, false, ""}; }, "invalid"));
    CHECK(mutate([](ReportScene& s) { s.captured = s.snap.to_unix_ms - 1; }, "time-invalid"));
    CHECK(mutate([](ReportScene& s) { std::swap(s.snap.from_unix_ms, s.snap.to_unix_ms); }, "time-invalid"));
    CHECK(mutate([](ReportScene& s) { s.captured = -1; }, "time-invalid"));
    CHECK(mutate([](ReportScene& s) { s.captured = 253402300800000; }, "time-invalid"));   /* year 10000 */
    CHECK(mutate([](ReportScene& s) { s.verdict.code = "host-floor"; }, "inconsistent"));   /* admits with a code */
    CHECK(mutate([](ReportScene& s) { s.verdict.limiting = brt::LimitingResource::HostRam; }, "inconsistent"));
    CHECK(mutate([](ReportScene& s) { s.verdict.ok = false; }, "inconsistent"));              /* refuses, no code */
    CHECK(mutate([](ReportScene& s) { s.verdict.ok = false, s.verdict.code = "Host Floor!"; }, "invalid"));
    CHECK(mutate([](ReportScene& s) { s.snap.ram_available = known(20 * GiB); }, "inconsistent"));   /* admits short */
    CHECK(mutate([](ReportScene& s) { s.verdict.charges.misc = std::int64_t{1} << 53; }, "overflow"));
    CHECK(mutate([](ReportScene& s) { s.verdict.charges.pinned = -1; }, "invalid"));
    CHECK(mutate([](ReportScene& s) { s.verdict.fit_changes = {{"--api-key", 4, 2}}; }, "invalid"));
    CHECK(mutate([](ReportScene& s) { s.snap.cards[0].rank = 5; }, "invalid"));
    CHECK(mutate([](ReportScene& s) { s.snap.cards.push_back(s.snap.cards[0]); }, "invalid"));
    CHECK(mutate([](ReportScene& s) { s.snap.cards[0].bdf = "0000:09:00.0"; }, "inconsistent"));
    CHECK(mutate([](ReportScene& s) { s.facts.ranks[0].plan_rank = 1; }, "inputs-refused"));
    CHECK(mutate([](ReportScene& s) { s.facts.effective.max_seqs = -2; }, "invalid"));
    {   /* The refusal scene with a host-floor verdict and no shortfall. */
        ReportScene s = refusal_scene();
        s.snap.ram_available = known(40 * GiB);
        CHECK(refused(s, "inconsistent"));
    }
    /* A candidate planned from other facts, or a refusal's candidate under a success, is not this report's. */
    {
        const ReportScene s = success_scene();
        ReportScene other = success_scene();
        other.facts.ranks[0].ram_bytes = 1600 * MiB;
        const auto p = s.report_with(other.candidate());
        CHECK(!p.ok);
        CHECK_EQ(p.code, std::string("candidate-mismatch"));
        const auto q = s.report_with(refusal_scene().candidate());
        CHECK(!q.ok);
        CHECK_EQ(q.code, std::string("candidate-mismatch"));
        brt::DryPlan dropped = s.candidate();
        dropped.unknowns.clear();
        dropped.unknowns.push_back({"bogus field!", "x"});
        const auto u = s.report_with(dropped);
        CHECK(!u.ok);
        CHECK_EQ(u.code, std::string("candidate-mismatch"));
        brt::DryPlan relabelled = s.candidate();   /* the ledger's verdict swapped for another */
        relabelled.ok = false;
        relabelled.code = "vram";
        CHECK_EQ(s.report_with(relabelled).code, std::string("candidate-mismatch"));
    }
    {
        const ReportScene s = success_scene();
        const auto in = brt::engine_inputs(s.facts);
        auto ref = brt::production_reference(in.view(), {true, false}, s.cap);
        ref.path = "C:\\somewhere";
        const auto p = brt::plan_report_json(s.facts, s.candidate(), &ref, s.snap, s.verdict, s.captured);
        CHECK(!p.ok);
        CHECK_EQ(p.code, std::string("invalid"));
    }
}

TEST(report_unread_facts_are_null_with_a_reason_never_a_sentinel) {
    ReportScene s = refusal_scene();
    s.snap.times_known = false;
    s.snap.ram_available = unread("os-memory-query-failed");
    s.snap.proc_pin_cap = unread("unbounded");
    s.snap.cards[0].bdf = "";
    s.snap.cards[0].other_processes = unread("gpu-process-counters-unavailable");
    s.facts.effective.max_ctx = s.facts.requested.max_ctx = 0;   /* 0: the model's training context */
    s.facts.ranks[0].settings = s.facts.effective;
    s.verdict.code = "unknown-ram";
    s.verdict.text = "";
    s.verdict.limiting = brt::LimitingResource::NotRecorded;
    s.verdict.charges = {};
    const Json j = read_report(s.report());
    const Json& snap = j.at("snapshot");
    CHECK(snap.at("from_utc").is_null() && snap.at("to_utc").is_null());
    CHECK(unknown_has(j, "snapshot.from_utc", "snapshot-time-not-recorded"));
    CHECK(snap.at("ram").at("available").is_null());
    CHECK(unknown_has(j, "snapshot.ram.available", "os-memory-query-failed"));
    CHECK(snap.at("pin").at("proc_pin_cap").is_null());
    CHECK(unknown_has(j, "snapshot.pin.proc_pin_cap", "unbounded"));
    CHECK(snap.at("cards").at(0).at("id").is_null());
    CHECK(unknown_has(j, "snapshot.cards[0].id", "card-not-read"));
    CHECK(unknown_has(j, "snapshot.cards[0].other_processes", "gpu-process-counters-unavailable"));
    CHECK(setting_row(j, "--max-model-len").at("effective").is_null());
    CHECK(unknown_has(j, "settings[2].effective", "model-training-context"));
    const Json& host = j.at("host");
    for (const char* k : {"charges", "floor", "required_available", "available", "shortfall", "pins_lower_bound"})
        CHECK(host.at(k).is_null());
    CHECK(unknown_has(j, "host.charges", "charges-not-recorded"));
    CHECK(unknown_has(j, "host.available", "os-memory-query-failed"));
    CHECK(j.at("verdict").at("text") == "");
    CHECK(j.at("verdict").at("limiting").is_null());
    CHECK(unknown_has(j, "verdict.limiting", "limiting-not-recorded"));
    /* No sentinel anywhere: no negative number in the whole report. */
    CHECK(s.report().json.find(":-") == std::string::npos);
}

TEST(report_engine_verdict_stays_apart_from_the_candidate_and_agreement_is_never_inferred) {
    /* Dense at 13 GiB: the engine's plan-only admission (here, admitted on its own charges) and the
     * candidate's stricter refusal [host-floor] are both stated; a dense loading start makes no host
     * check, and the comparison says so. */
    ReportScene s = success_scene();
    for (brt::SettingsFacts* st : {&s.facts.requested, &s.facts.effective}) {
        st->expert_ram_mib = st->host_pool_total_mib = 0;
        st->weights_disk_tier = false;
    }
    brt::RankFacts& r = s.facts.ranks.front();
    r.settings = s.facts.effective;
    r.ram_budget = r.ram_bytes = 0;
    for (int i = 0; i < 5; ++i) r.tier_bytes[i] = r.tier_units[i] = 0;
    s.facts.relay_scratch = 0;
    s.snap.ram_available = known(13 * GiB);
    s.cap.machine.ram_avail = hb::Bytes::known(13 * GiB);
    s.verdict.charges = {true, 0, 0, 0, 6 * GiB, false};
    s.verdict.fit_changes.clear();
    s.verdict.fit_notice.clear();
    const auto c = s.candidate();
    CHECK(!c.ok);
    CHECK_EQ(c.code, std::string("host-floor"));
    const auto in = brt::engine_inputs(s.facts);
    const auto none = brt::production_reference(in.view(), {}, s.cap);   /* a loading start: no check */
    CHECK(!none.checked);
    const Json j = read_report(brt::plan_report_json(s.facts, c, &none, s.snap, s.verdict, s.captured));
    CHECK(j.at("verdict").at("ok") == true);                      /* the engine's, unchanged by the candidate */
    CHECK(j.at("candidate").at("ok") == false);
    CHECK(j.at("candidate").at("code") == "host-floor");
    CHECK(j.at("candidate").at("agree") == false);                /* no check is never an agreement */
    CHECK(j.at("candidate").at("reference_path") == "none");
    CHECK(has(j.at("candidate").at("difference").get<std::string>(), "made no host-memory check"));
    /* No reference handed in: no candidate verdict is shown as compared. */
    const auto p = brt::plan_report_json(s.facts, c, nullptr, s.snap, s.verdict, s.captured);
    const Json k = read_report(p);
    CHECK(k.at("candidate").is_null());
    CHECK(unknown_has(k, "candidate", "not-compared"));
    CHECK(p.json.find("\"agree\"") == std::string::npos);
    /* The engine's verdict is never taken from the candidate: a refusing engine stays refused when
     * the candidate admits. */
    ReportScene t = success_scene();
    t.verdict = {};
    t.verdict.ok = false;
    t.verdict.code = "commit";
    t.verdict.stage = brt::VerdictStage::FromThePlans;
    t.verdict.limiting = brt::LimitingResource::Commit;
    t.verdict.charges = success_scene().verdict.charges;
    const Json q = read_report(t.report());
    CHECK(q.at("verdict").at("ok") == false);
    CHECK(q.at("verdict").at("limiting").at("resource") == "commit");
    CHECK(q.at("candidate").at("ok") == true);
}

TEST(report_recorded_plan_figures_hold_the_snapshot_and_the_verdict) {
    /* The engine's own plan_fig_ (under --plan-only) says what it read and decided: the snapshot and
     * verdict handed in must say the same, so no figure is claimed that the engine did not read. */
    ReportScene s = success_scene();
    ppc::PlanFigures rec = brt::engine_inputs(s.facts).figures;
    rec.admitted = true;
    rec.avail = 90 * GiB;
    rec.proc_cap = 98 * GiB;
    s.facts.recorded = &rec;
    read_report(s.report());
    rec.avail = 80 * GiB;
    CHECK_EQ(s.report().code, std::string("inconsistent"));
    rec.avail = -1;   /* the engine did not read Available: a snapshot that claims it is refused */
    CHECK_EQ(s.report().code, std::string("inconsistent"));
    s.snap.ram_available = unread("os-memory-query-failed");
    CHECK(s.report().ok);
    rec.avail = 90 * GiB;
    s.snap.ram_available = known(90 * GiB);
    rec.proc_cap = -1;
    CHECK_EQ(s.report().code, std::string("inconsistent"));
    rec.proc_cap = 98 * GiB;
    rec.admitted = false;
    CHECK_EQ(s.report().code, std::string("inconsistent"));
    /* A refusal's bracketed code must be the verdict's. */
    ReportScene r = refusal_scene();
    ppc::PlanFigures rr = brt::engine_inputs(r.facts).figures;
    rr.admitted = false;
    rr.avail = 14 * GiB;
    rr.proc_cap = 13 * GiB;
    rr.refusal = r.verdict.text;
    r.facts.recorded = &rr;
    read_report(r.report());
    rr.refusal = "host memory check [commit]: the peak is more than the system can still commit";
    CHECK_EQ(r.report().code, std::string("inconsistent"));
}

TEST(report_utc_text_is_exact_at_the_edges) {
    ReportScene s = success_scene();
    s.snap.times_known = false;
    for (const auto& [ms, text] : {std::pair<std::int64_t, const char*>{0, "1970-01-01T00:00:00.000Z"},
                                   {951868799999, "2000-02-29T23:59:59.999Z"},
                                   {253402300799999, "9999-12-31T23:59:59.999Z"},
                                   {1797282341512, "2026-12-14T21:05:41.512Z"}}) {
        s.captured = ms;
        CHECK(read_report(s.report()).at("captured_utc") == text);
    }
}


/* ------------------------------------------------------------------ the producer (BRT W2 T3) */
/* plan_capture.h's assembly fed the way the engine's Windows --plan-only path feeds it: the
 * requested settings as Engine::start keeps them, the busy-card fit's before and after, the host
 * admission made by the real host_admit on a real planning cap (hb::planning_cap) with its
 * readings kept as expert_tier_admission keeps them, the plan figures filled as bring-up fills
 * plan_fig_ and given their verdict as plan_figures_write gives it, and real rad::Config and
 * rad::Plan through mem/vram_fit.h's own fit_expert_ram and drop_fit_expert_ram. Synthetic
 * figures; nothing here reads the machine, a clock or a device. Windows only, like the producer:
 * elsewhere host_admit takes no planning cap and the engine captures nothing. */

#if defined(_WIN32)
using Side = brt::ProducerSide<rad::Config, rad::Plan>;

/* One expert_tier_admission, as the engine's Windows path makes and traces it. */
brt::HostReading host_reading(brt::VerdictStage stage, std::int64_t total, std::int64_t avail, hb::Bytes shared,
                              std::int64_t pins, std::int64_t store, std::int64_t relay,
                              std::int64_t prefix_tier = 0) {
    hb::Snapshot pin;
    pin.visible = pin.selected = 1;
    pin.shared_budget = shared;
    rad::HostAdmitIn in;
    in.avail = avail;
    in.commit_avail = 200 * GiB;
    const hb::Cap cap = hb::planning_cap(pin);
    in.pin_cap = hb::to_legacy_cap(cap.bytes);
    in.pinned_now = 0;
    in.pins = pins;
    in.ram_store = store;
    in.relay_scratch = relay;
    in.misc = rad::kHostMiscAllowance + prefix_tier;
    const rad::HostAdmitOut o = rad::host_admit(in, cap);
    brt::HostReading h;
    h.taken = true;
    h.stage = stage;
    h.ram_total = total;
    h.avail = in.avail;
    h.commit_avail = in.commit_avail;
    h.pins = pin;
    h.cap = cap;
    h.pin_cap = in.pin_cap;
    h.pinned_now = in.pinned_now;
    h.pins_new = in.pins;
    h.ram_store = in.ram_store;
    h.relay_scratch = in.relay_scratch;
    h.misc = in.misc;
    h.floor = in.floor;
    h.ok = o.ok;
    h.why = o.ok ? std::string() : o.why;
    return h;
}

/* One-card estimate on pci-bus:3 with the busy-card fit: 4 sequences to 1, the file tier on, and
 * fit_expert_ram's store for the whole file tier. */
struct Producer {
    rad::Config requested = launched();   /* as Engine::start was given it */
    rad::Config effective;                /* cfg_ */
    rad::Config rank;                     /* rank_cfg_[0] */
    rad::Plan   plan = routed_plan();
    brt::PlanCapture cap;
    ppc::PlanFigures fig;                 /* plan_fig_ */
    std::string notice = "Other programs use 2.00 GiB of VRAM. Serving 1 request at a time with 32768 tokens "
                         "of context instead of 4 x 32768. Reading experts from the model file on disk can "
                         "make responses much slower.";
    std::int64_t staging = 256 * MiB, relay = 64 * MiB;
    bool admitted = false;                /* plan_admitted_ */

    Producer() {
        cap.estimate = true;
        cap.selected_bus = 3;
        cap.requested = brt::detail::settings_facts(requested);
        cap.requested.model.clear();
        cap.requested.revision.clear();
        cap.requested.served_name.clear();
        cap.requested.given.clear();
        cap.requested_known = true;
        cap.from_unix_ms = 1797282338020;
        brt::CardReading card;
        card.rank = 0;
        card.bdf = "0000:03:00.0";
        card.integrated_known = true;
        card.vram = 32 * GiB;
        card.others_known = true;
        card.others = 2 * GiB;
        cap.cards = {card};
        cap.cards_read = true;
        effective = requested;
        cap.fit = {true, effective.max_seqs, 1, effective.max_ctx, effective.max_ctx, false, true};
        effective.max_seqs = 1;
        effective.weights_disk_tier = true;
        rank = effective;
        rad::fit_expert_ram(effective, rank, plan);
        if (rad::fit_ram_store(effective)) {
            cap.fit.store_set = true;
            cap.fit.store_mib = effective.expert_ram_mib;
        }
        cap.pins_read = true;
        cap.uncharged_pins = 0;
        /* W2 G3: the G1 facts bring-up records with the pins, from the effective settings: one rank,
         * its probe run (an empty slot), nothing else late. */
        cap.checkpoint_facts_read = true;
        cap.checkpoint_slots_given = effective.checkpoint_slots;
        cap.checkpoint_on_disk = !effective.checkpoint_dir.empty();
        cap.prefix_cache = effective.prefix_cache;
        cap.ranks = 1;
        cap.checkpoint_probed = 1;
        cap.handoff_pins = 0;
        cap.kl_pins = 0;
        cap.device_budget = true;
        /* bring-up's plan-only block: the figures before the first admission */
        fig.shape = "one";
        fig.world = 1;
        fig.pins = rank.host_pool_total_mib() * MiB;
        fig.ram_store = effective.expert_ram_mib * MiB;
        fig.max_model_len = effective.max_ctx;
        fig.max_num_seqs = effective.max_seqs;
        ppc::RankFigures rf;
        rf.rank = 0;
        rf.pool_budget = rank.host_pool_total_mib() * MiB;
        rf.bdf = "0000:03:00.0";
        rf.weights_pool_bytes = rank.vram_weights_mib * MiB;
        rf.kv_budget_bytes = rank.vram_kv_mib * MiB;
        rf.arena_and_scratch_bytes = 1 * GiB;
        rf.batch_and_tier_staging_bytes = 512 * MiB;
        rf.expert_prefetch_bytes = 256 * MiB;
        fig.ranks = {rf};
    }
    std::int64_t expert_store() const { return effective.expert_ram_mib * MiB; }
    /* admit_tiers' admit(): the call, its trace kept, the figures' refusal, cap and Available. */
    bool admit(brt::VerdictStage stage, std::int64_t avail, std::int64_t store, std::int64_t total = 125 * GiB) {
        const bool tiers = effective.weights_file_relayout || effective.expert_ram_mib > 0;
        cap.last = host_reading(stage, total, avail, hb::Bytes::known(100 * GiB), fig.pins + staging, store,
                                tiers ? relay : 0, fig.prefix_tier);
        if (!cap.last.ok)
            fig.refusal = std::string("host admission (") +
                          (stage == brt::VerdictStage::FromThePlans ? "from the plans" : "before the pools") +
                          "): " + cap.last.why;
        fig.proc_cap = cap.last.pin_cap;
        fig.avail = cap.last.avail;
        cap.to_unix_ms = 1797282338031;
        return cap.last.ok;
    }
    /* The plan loop's figures for the rank. */
    void planned() {
        const auto t = plan.expert_tiers();
        auto& rf = fig.ranks.front();
        rf.planned = true;
        rf.vram = t.b[0];
        rf.pool = t.b[1];
        rf.ram = t.b[2];
        rf.drive = t.b[3];
        rf.mapped = t.b[4];
        rf.units_vram = t.n[0];
        rf.units_off = t.n[1] + t.n[2] + t.n[3] + t.n[4];
        rf.ram_budget = plan.ram_budget;
    }
    /* plan_figures_write's verdict. */
    void write(int status) {
        fig.admitted = status == RAD_E_CANCELLED && admitted;
        if (!fig.admitted && fig.refusal.empty()) fig.refusal = "refused";
        if (fig.admitted) fig.refusal.clear();
    }
    brt::PlanReport report(std::int64_t captured = 1797282341512) const {
        Side side;
        side.effective = &effective;
        side.rank_index = {0};
        side.rank_settings = {&rank};
        side.plans = {&plan};
        side.figures = &fig;
        side.staging_pins = staging;
        side.notice = notice;
        side.fit_store_now = rad::fit_ram_store(effective);
        return brt::producer_report(cap, side, captured);
    }
};

TEST(producer_prefix_tier_marks_only_the_pin_subtotal_incomplete) {
    /* No checkpoint slots or other late pins. A discrete card can still pin the
     * host prefix tier. With the cache off there are no groups to populate it. */
    for (const bool enabled : {false, true}) {
        Producer p;
        p.requested.prefix_cache = p.effective.prefix_cache = p.rank.prefix_cache = p.cap.prefix_cache = enabled;
        p.requested.prefix_cache_mib = p.effective.prefix_cache_mib = p.rank.prefix_cache_mib = 2048;
        p.cap.requested.prefix_cache_mib = 2048;
        p.fig.prefix_tier = 2 * GiB;
        p.requested.checkpoint_slots = p.effective.checkpoint_slots = p.rank.checkpoint_slots = 0;
        p.cap.checkpoint_slots_given = 0;
        p.cap.checkpoint_store_fixed = true;
        REQUIRE(p.admit(brt::VerdictStage::BeforeThePools, 90 * GiB, p.expert_store()));
        p.planned();
        p.admitted = p.admit(brt::VerdictStage::FromThePlans, 90 * GiB, p.plan.ram_bytes);
        REQUIRE(p.admitted);
        p.write(RAD_E_CANCELLED);
        const Json j = read_report(p.report());
        const Json& host = j.at("host");
        CHECK(setting_row(j, "--prefix-cache-mib").at("effective") == 2048);
        CHECK(!unknown_has(j, "candidate.checkpoint_pins", "pin-not-recorded"));
        CHECK(host.at("pins_lower_bound") == enabled);
        const std::int64_t pins = p.fig.pins + p.staging, pageable = p.plan.ram_bytes + p.relay;
        CHECK(host.at("charges").at("pinned") == pins);
        CHECK(host.at("charges").at("pageable") == pageable);
        CHECK(host.at("charges").at("misc") == rad::kHostMiscAllowance + 2 * GiB);
        CHECK(host.at("required_available") == pins + pageable + rad::kHostMiscAllowance + 2 * GiB + p.cap.last.floor);
        CHECK(host.at("shortfall") == 0);
        CHECK(j.at("verdict").at("ok") == true);
        CHECK(j.at("candidate").at("agree") == true);
    }
}

TEST(producer_t3_admitted_estimate_states_the_fit_and_the_engines_own_snapshot) {
    Producer p;
    REQUIRE(p.admit(brt::VerdictStage::BeforeThePools, 90 * GiB, p.expert_store()));
    p.planned();
    std::int64_t ram = p.plan.ram_bytes;
    p.admitted = p.admit(brt::VerdictStage::FromThePlans, 90 * GiB, ram);
    REQUIRE(p.admitted);
    p.write(RAD_E_CANCELLED);
    const brt::PlanReport r = p.report();
    const Json j = read_report(r);
    CHECK(j.at("producer").at("command") == "radiance --estimate-gpu-memory");
    CHECK(j.at("producer").at("grants") == false);
    CHECK(j.at("verdict").at("ok") == true);
    CHECK(j.at("verdict").at("stage") == "from-the-plans");
    CHECK(j.at("verdict").at("code") == "");
    /* The snapshot is the admission's: its Available and planning cap, and the plan figures' too. */
    CHECK(j.at("snapshot").at("ram").at("available") == 90 * GiB);
    CHECK(j.at("snapshot").at("ram").at("total") == 125 * GiB);
    CHECK(j.at("snapshot").at("pin").at("proc_pin_cap") == p.fig.proc_cap);
    CHECK(j.at("snapshot").at("from_utc") == "2026-12-14T21:05:38.020Z");
    CHECK(j.at("snapshot").at("to_utc") == "2026-12-14T21:05:38.031Z");
    CHECK(j.at("snapshot").at("cards").at(0).at("other_processes") == 2 * GiB);
    CHECK(j.at("snapshot").at("cards").at(0).at("id") == "pci-bus:3");
    /* Requested before the fit; only the keys its one call changed are the fit's. */
    const Json& seqs = setting_row(j, "--max-num-seqs");
    CHECK(seqs.at("requested") == 4);
    CHECK(seqs.at("effective") == 1);
    CHECK(seqs.at("changed_by") == "busy-card-fit");
    CHECK(setting_row(j, "--weights-disk-tier").at("changed_by") == "busy-card-fit");
    CHECK(setting_row(j, "--expert-ram-mib").at("changed_by") == "busy-card-fit");
    CHECK(setting_row(j, "--max-model-len").at("changed") == false);
    CHECK(setting_row(j, "--max-model-len").at("changed_by").is_null());
    /* The admission's own charges: pools and staging pinned, the store and relayout pageable. */
    CHECK(j.at("host").at("charges").at("pinned") == p.fig.pins + p.staging);
    CHECK(j.at("host").at("charges").at("pageable") == ram + p.relay);
    CHECK(j.at("host").at("shortfall") == 0);
    CHECK(j.at("fit_notice").is_string());
    /* The candidate is compared, never assumed; credentials and directories stay out. */
    REQUIRE(j.at("candidate").is_object());
    CHECK(j.at("candidate").at("reference_path") == "host-admission");
    CHECK(j.at("identity").at("model") == "Model-Q8.rad");
    CHECK(j.at("identity").at("profile").is_null());
    CHECK(unknown_has(j, "identity.profile", "not-recorded"));
    p.cap.profile_label = "model-1card.yaml";
    const Json labeled = read_report(p.report());
    CHECK(labeled.at("identity").at("profile") == "model-1card.yaml");
    CHECK(labeled.at("identity").at("model") == j.at("identity").at("model"));
    CHECK(r.json.find("secret") == std::string::npos);
    CHECK(r.json.find("models") == std::string::npos);
    /* The seam keeps it after every legacy member; without it the file is byte for byte the same. */
    ppc::PlanFigures with = p.fig;
    with.report = r.json;
    REQUIRE(ppc::plan_figures_keeps_report(with));
    const std::string legacy = ppc::plan_figures_json(p.fig);
    const std::string both = ppc::plan_figures_json(with);
    CHECK_EQ(both.substr(0, legacy.size() - 2), legacy.substr(0, legacy.size() - 2));
    CHECK(has(legacy, "\"device_budgets\":{\"version\":1"));
    ppc::PlanFigures back;
    std::string err;
    REQUIRE(ppc::plan_figures_parse(both, &back, &err));
    CHECK(back.admitted);
    CHECK(back.report.empty());
}

TEST(producer_t3_early_refusal_keeps_its_stage_and_never_plans_the_rank) {
    Producer p;
    /* A 32 GB PC: the admission before the pools refuses at the floor; no rank is planned. */
    REQUIRE(!p.admit(brt::VerdictStage::BeforeThePools, 14 * GiB, p.expert_store(), 32 * GiB));
    p.write(RAD_E_NOMEM);
    REQUIRE(!p.fig.admitted);
    const Json j = read_report(p.report());
    CHECK(j.at("verdict").at("ok") == false);
    CHECK(j.at("verdict").at("code") == "host-floor");
    CHECK(j.at("verdict").at("stage") == "before-the-pools");
    CHECK(j.at("verdict").at("limiting").at("resource") == "host-ram");
    CHECK(j.at("verdict").at("text").is_string());
    const Json& rank = j.at("ranks").at(0);
    CHECK(rank.at("planned") == false);
    CHECK(rank.at("experts").at("bytes").is_null());
    CHECK(rank.at("budgets").at("ram_share").is_null());
    CHECK(unknown_has(j, "ranks[0].experts", "not-planned"));
    CHECK(j.at("candidate").is_null());
    CHECK(j.at("host").at("shortfall").get<std::int64_t>() > 0);
    CHECK(j.at("snapshot").at("ram").at("available") == 14 * GiB);
    /* The legacy figures say the same: refused, the rank not planned, no device budgets. */
    const std::string legacy = ppc::plan_figures_json(p.fig);
    CHECK(has(legacy, "\"admitted\":false"));
    CHECK(has(legacy, "[host-floor]"));
    CHECK(!has(legacy, "device_budgets"));
    /* The recorded figures are checked against the admission even when held back. */
    Producer q = p;
    q.fig.avail += 1;
    CHECK_EQ(q.report().code, std::string("inconsistent"));
}

TEST(producer_t3_final_refusal_from_the_plans_is_not_the_early_one) {
    Producer p;
    /* Room for the store's budget before the pools; from the plans, with less Available, the
     * fit's store is refused, dropped (drop_fit_expert_ram) and the start refused again without
     * it, as admit_tiers does. Every rank planned: the experts are known. */
    REQUIRE(p.admit(brt::VerdictStage::BeforeThePools, 30 * GiB, p.expert_store()));
    p.planned();
    REQUIRE(!p.admit(brt::VerdictStage::FromThePlans, 12 * GiB, p.plan.ram_bytes));
    REQUIRE(rad::drop_fit_expert_ram(p.effective, p.rank, p.plan, p.notice));
    p.fig.ram_store = 0;
    p.fig.refusal.clear();
    p.admitted = p.admit(brt::VerdictStage::FromThePlans, 12 * GiB, 0);
    REQUIRE(!p.admitted);
    auto& rf = p.fig.ranks.front();   /* bring-up's correction runs whatever the verdict */
    rf.drive += rf.ram;
    rf.ram = rf.ram_budget = 0;
    p.write(RAD_E_CANCELLED);   /* the final plan-only return is RAD_E_CANCELLED either way */
    REQUIRE(!p.fig.admitted);
    const Json j = read_report(p.report());
    CHECK(j.at("verdict").at("ok") == false);
    CHECK(j.at("verdict").at("stage") == "from-the-plans");
    CHECK(j.at("verdict").at("code") == "host-floor");
    CHECK(j.at("ranks").at(0).at("planned") == true);
    CHECK(j.at("ranks").at(0).at("experts").at("bytes").is_object());
    CHECK(j.at("snapshot").at("ram").at("available") == 12 * GiB);
    /* A refusal that came from another check after an admitted admission writes no report. */
    Producer q;
    REQUIRE(q.admit(brt::VerdictStage::BeforeThePools, 90 * GiB, q.expert_store()));
    q.write(RAD_E_NOMEM);   /* e.g. the job object or the PPC job refused after it */
    const auto r = q.report();
    CHECK(!r.ok);
    CHECK_EQ(r.code, std::string("capture-incomplete"));
    CHECK(r.json.empty());
}

TEST(producer_t3_ram_fallback_declined_and_readmitted_reads_the_store_after_the_drop) {
    Producer p;
    REQUIRE(p.admit(brt::VerdictStage::BeforeThePools, 90 * GiB, p.expert_store()));
    p.planned();
    /* From the plans the fit's store does not fit; the engine drops it and admits again with none. */
    REQUIRE(!p.admit(brt::VerdictStage::FromThePlans, 24 * GiB, p.plan.ram_bytes));
    REQUIRE(rad::drop_fit_expert_ram(p.effective, p.rank, p.plan, p.notice));
    p.cap.fit.store_dropped = true;   /* admit_tiers records the drop it made */
    p.fig.ram_store = 0;
    p.fig.refusal.clear();
    p.admitted = p.admit(brt::VerdictStage::FromThePlans, 24 * GiB, 0);
    REQUIRE(p.admitted);
    auto& rf = p.fig.ranks.front();   /* bring-up's correction: the store's experts on the drive */
    rf.drive += rf.ram;
    rf.ram = rf.ram_budget = 0;
    p.write(RAD_E_CANCELLED);
    const Json j = read_report(p.report());
    CHECK(j.at("verdict").at("ok") == true);
    CHECK(j.at("ranks").at(0).at("experts").at("bytes").at("ram") == 0);
    CHECK(j.at("ranks").at(0).at("experts").at("bytes").at("drive") == 3 * GiB);
    CHECK(j.at("ranks").at(0).at("budgets").at("ram_store_allocated") == 0);
    /* The store is gone: --expert-ram-mib is back to the launched 0 and not the fit's. */
    CHECK(setting_row(j, "--expert-ram-mib").at("changed") == false);
    CHECK(setting_row(j, "--expert-ram-mib").at("changed_by").is_null());
    CHECK(setting_row(j, "--weights-disk-tier").at("changed_by") == "busy-card-fit");
    /* Without the store the file tier needs no relayout inputs: nothing pageable is charged. */
    CHECK(j.at("host").at("charges").at("pageable") == 0);
    CHECK(j.at("fit_notice").is_string());
    /* The drop appends to the fit's real notice, past the 240 characters Desktop shows: the report
     * states the disk fallback in a form Desktop can show, from the typed drop alone. */
    const std::string concise = "Other programs are using GPU memory. The plan could not reserve RAM for experts. "
                                "Reading them from disk can make responses much slower.";
    CHECK(p.notice.size() > brt::kFitNoticeDesktopMax);
    CHECK(p.notice.size() <= std::size_t{512});
    CHECK(concise.size() <= brt::kFitNoticeDesktopMax);
    CHECK_EQ(std::string(brt::kFitDiskFallbackNotice), concise);
    CHECK_EQ(j.at("fit_notice").get<std::string>(), concise);
    /* No typed drop: the engine's own notice, unchanged, and no fallback claimed. */
    Producer untyped = p;
    untyped.cap.fit.store_dropped = false;
    CHECK_EQ(read_report(untyped.report()).at("fit_notice").get<std::string>(), p.notice);
    /* A later resolution replaced a limit the fit set: still withheld, the drop notwithstanding. */
    Producer later = p;
    later.effective.max_seqs = later.rank.max_seqs = 2;
    later.fig.max_num_seqs = 2;
    const Json l = read_report(later.report());
    CHECK(setting_row(l, "--max-num-seqs").at("changed_by") == "startup-resolution");
    CHECK(l.at("fit_notice").is_null());
    /* A fit change that does not start from the requested value supersedes the notice too. */
    Producer earlier = p;
    earlier.cap.fit.seqs_before = 3;
    CHECK(read_report(earlier.report()).at("fit_notice").is_null());
    /* The verdict itself: only an admitted plan whose store is gone, and only past the limit. */
    const brt::SettingsFacts eff = brt::detail::settings_facts(p.effective);
    CHECK_EQ(brt::engine_verdict(p.cap, true, "", p.notice, eff, false).fit_notice, concise);
    CHECK_EQ(brt::engine_verdict(p.cap, true, "", p.notice, eff, true).fit_notice, p.notice);
    CHECK_EQ(brt::engine_verdict(p.cap, false, "refused", p.notice, eff, false).fit_notice, p.notice);
    const std::string shown = p.notice.substr(0, brt::kFitNoticeDesktopMax);
    CHECK_EQ(brt::engine_verdict(p.cap, true, "", shown, eff, false).fit_notice, shown);
    brt::SettingsFacts held = eff;
    held.expert_ram_mib = p.cap.fit.store_mib;   /* a store still in place */
    CHECK_EQ(brt::engine_verdict(p.cap, true, "", p.notice, held, false).fit_notice, p.notice);
    brt::SettingsFacts replaced = eff;
    replaced.weights_disk_tier = false;
    CHECK(brt::engine_verdict(p.cap, true, "", p.notice, replaced, false).fit_notice.empty());
}

TEST(producer_t3_prefixed_host_refusals_reach_the_report_as_written) {
    /* Every refusal host_admit's admit_capped can give, in its real wording and with the engine's
     * "host admission (<stage>): " prefix: its code is read back from the typed reason, and the
     * text keeps to the report's display rule (plan_report.cpp text_ok) so Desktop can match it. */
    auto displayable = [](const std::string& t) {
        if (t.size() > 512) return false;
        for (const char c : t) {
            if (c < 0x20 || c > 0x7e) return false;
            if (std::string("\\/%$~@=`").find(c) != std::string::npos) return false;
        }
        return true;
    };
    struct Case {
        hb::Reason why;
        hb::Cap cap;
        std::int64_t avail, commit, job, process_commit;
    };
    const hb::Bytes none = hb::Bytes::unbounded();
    const std::int64_t big = 90 * GiB, no_job = -2;   /* no job-object limit */
    const Case cases[] = {
        {hb::Reason::ProcPinCap, {hb::Bytes::known(1 * GiB), hb::Reason::ProcPinCap}, big, big, no_job, -1},
        {hb::Reason::ProcPinCap, {hb::Bytes::known(0), hb::Reason::ProcPinCap}, big, big, no_job, -1},
        {hb::Reason::PinOverride, {hb::Bytes::known(1 * GiB), hb::Reason::PinOverride}, big, big, no_job, -1},
        {hb::Reason::UnknownBudget, {hb::Bytes::unknown(), hb::Reason::UnknownBudget}, big, big, no_job, -1},
        {hb::Reason::NoDevices, {hb::Bytes::unknown(), hb::Reason::NoDevices}, big, big, no_job, -1},
        {hb::Reason::HostFloor, {none, hb::Reason::ProcPinCap}, 10 * GiB, big, no_job, -1},
        {hb::Reason::UnknownRam, {none, hb::Reason::ProcPinCap}, -1, big, no_job, -1},
        {hb::Reason::Commit, {none, hb::Reason::ProcPinCap}, big, 4 * GiB, no_job, -1},
        {hb::Reason::JobObject, {none, hb::Reason::ProcPinCap}, big, big, 4 * GiB, 0},
        {hb::Reason::JobObject, {none, hb::Reason::ProcPinCap}, big, big, 4 * GiB, -1},
    };
    for (const Case& k : cases) {
        hb::Snapshot m;
        m.ram_avail = hb::reading(k.avail);
        m.commit_avail = hb::reading(k.commit);
        m.job_object = k.job == no_job ? none : hb::Bytes::known(k.job);
        m.process_commit = k.process_commit;
        hb::Charges claim;
        claim.count_staging = false;
        claim.pins_new = 8 * GiB;
        const hb::Verdict v = hb::admit_capped(m, claim, k.cap);
        REQUIRE(!v.ok);
        CHECK(v.why == k.why);
        const std::string why = hb::refusal(v.why, v.text);
        CHECK_EQ(brt::host_refusal_code(why), std::string(hb::reason_code(k.why)));
        for (const char* stage : {"before the pools", "from the plans"}) {
            const std::string text = std::string("host admission (") + stage + "): " + why;
            CHECK(displayable(text));
            CHECK(text.find("[" + std::string(hb::reason_code(k.why)) + "]") != std::string::npos);
        }
    }
    /* Through the engine's own trace and report: the prefixed text is the verdict's, byte for byte. */
    Producer p;
    REQUIRE(!p.admit(brt::VerdictStage::BeforeThePools, 14 * GiB, p.expert_store(), 32 * GiB));
    p.write(RAD_E_NOMEM);
    REQUIRE(p.fig.refusal.rfind("host admission (before the pools): host memory check [", 0) == 0);
    const Json j = read_report(p.report());
    CHECK_EQ(j.at("verdict").at("text").get<std::string>(), p.fig.refusal);
    CHECK(j.at("verdict").at("code") == "host-floor");
}

TEST(producer_t3_unread_figures_stay_unknown_never_zero_or_agreed) {
    Producer p;
    p.cap.cards.front().others_known = false;
    p.cap.cards.front().integrated_known = false;
    p.cap.from_unix_ms = p.cap.to_unix_ms = -1;
    p.cap.pins_read = false;
    /* Available unreadable: the admission refuses [unknown-ram] before the pools. */
    REQUIRE(!p.admit(brt::VerdictStage::BeforeThePools, -1, p.expert_store(), -1));
    p.cap.to_unix_ms = -1;
    p.write(RAD_E_NOMEM);
    const Json j = read_report(p.report());
    CHECK(j.at("verdict").at("code") == "unknown-ram");
    CHECK(j.at("verdict").at("limiting").at("resource") == "host-ram");
    CHECK(j.at("snapshot").at("ram").at("available").is_null());
    CHECK(unknown_has(j, "snapshot.ram.available", "os-memory-query-failed"));
    CHECK(j.at("snapshot").at("from_utc").is_null());
    CHECK(unknown_has(j, "snapshot.from_utc", "snapshot-time-not-recorded"));
    CHECK(j.at("snapshot").at("cards").at(0).at("other_processes").is_null());
    CHECK(unknown_has(j, "snapshot.cards[0].other_processes", "gpu-process-counters-unavailable"));
    CHECK(j.at("snapshot").at("cards").at(0).at("integrated").is_null());
    CHECK(j.at("host").at("shortfall").is_null());
    CHECK(j.at("host").at("pins_lower_bound") == true);
    CHECK(j.at("candidate").is_null());
    /* An unknown shared budget leaves the cap unknown, with hb's reason. */
    Producer q;
    q.cap.last = host_reading(brt::VerdictStage::BeforeThePools, 125 * GiB, 90 * GiB, hb::Bytes::unknown(),
                              q.fig.pins + q.staging, q.expert_store(), q.relay);
    REQUIRE(!q.cap.last.ok);
    q.fig.refusal = "host admission (before the pools): " + q.cap.last.why;
    q.fig.proc_cap = q.cap.last.pin_cap;
    q.fig.avail = q.cap.last.avail;
    q.cap.to_unix_ms = 1797282338031;
    q.write(RAD_E_NOMEM);
    const Json k = read_report(q.report());
    CHECK(k.at("verdict").at("code") == "unknown-budget");
    CHECK(k.at("verdict").at("limiting").at("resource") == "pin-cap");
    CHECK(k.at("snapshot").at("pin").at("proc_pin_cap").is_null());
    CHECK(unknown_has(k, "snapshot.pin.proc_pin_cap", "unknown-budget"));
    CHECK(unknown_has(k, "snapshot.pin.shared_budget", "unknown-budget"));
}

TEST(producer_t3_capture_gaps_write_no_report_and_leave_the_figures_alone) {
    Producer p;
    p.write(RAD_E_NOMEM);   /* refused before any host admission (the busy-card fit, say) */
    const std::string before = ppc::plan_figures_json(p.fig);
    auto r = p.report();
    CHECK(!r.ok);
    CHECK_EQ(r.code, std::string("capture-incomplete"));
    CHECK(r.json.empty());
    CHECK_EQ(ppc::plan_figures_json(p.fig), before);
    /* Admitted, but the last admission was the early one: not the plan-only verdict. */
    Producer q;
    REQUIRE(q.admit(brt::VerdictStage::BeforeThePools, 90 * GiB, q.expert_store()));
    q.planned();
    q.admitted = true;
    q.write(RAD_E_CANCELLED);
    CHECK_EQ(q.report().code, std::string("capture-incomplete"));
    /* A refusal whose text is no hb refusal is never given a code. */
    Producer s;
    REQUIRE(!s.admit(brt::VerdictStage::BeforeThePools, 14 * GiB, s.expert_store(), 32 * GiB));
    s.cap.last.why = "host admission refused";
    s.fig.refusal = "host admission (before the pools): host admission refused";
    s.write(RAD_E_NOMEM);
    CHECK_EQ(s.report().code, std::string("capture-incomplete"));
    /* Ranks that do not match the figures. */
    Producer t;
    REQUIRE(t.admit(brt::VerdictStage::BeforeThePools, 90 * GiB, t.expert_store()));
    t.fig.ranks.clear();
    t.write(RAD_E_NOMEM);
    CHECK_EQ(t.report().code, std::string("capture-incomplete"));
}

TEST(producer_t3_fit_keys_and_hb_codes_are_typed_never_read_from_text) {
    /* Every hb refusal maps back to its own code; anything else maps to none. */
    using R = hb::Reason;
    for (const R r : {R::ProcPinCap, R::PinOverride, R::JobPinLimit, R::HostFloor, R::Commit, R::JobObject,
                      R::PhysicalNow, R::UnknownRam, R::UnknownBudget, R::NoDevices})
        CHECK_EQ(brt::host_refusal_code(hb::refusal(r, "detail")), std::string(hb::reason_code(r)));
    CHECK_EQ(brt::host_refusal_code("the peak would leave less [host-floor]"), std::string());
    CHECK_EQ(brt::host_refusal_code(""), std::string());
    CHECK(brt::limiting_resource("no-devices") == brt::LimitingResource::NotRecorded);
    CHECK(brt::limiting_resource("job-object") == brt::LimitingResource::JobObject);
    /* The fit's keys: only what its one call changed and still holds that value. */
    brt::FitReading f{true, 4, 2, 32768, 16384, true, true};
    brt::SettingsFacts eff;
    eff.max_seqs = 2;
    eff.max_ctx = 16384;
    eff.weights_disk_tier = true;
    CHECK((brt::fit_keys(f, eff, false) == std::vector<std::string>{"--max-model-len", "--max-num-seqs"}));
    eff.max_seqs = 3;   /* resolved again later: no longer the fit's value */
    CHECK(brt::fit_keys(f, eff, false) == std::vector<std::string>{"--max-model-len"});
    brt::FitReading disk{true, 1, 1, 32768, 32768, false, true};   /* a disk change alone */
    eff = {};
    eff.max_seqs = 1;
    eff.max_ctx = 32768;
    eff.weights_disk_tier = true;
    CHECK(brt::fit_keys(disk, eff, false) == std::vector<std::string>{"--weights-disk-tier"});
    disk.store_set = true;
    disk.store_mib = 3136;
    eff.expert_ram_mib = 3136;
    CHECK(brt::fit_keys(disk, eff, true).size() == std::size_t{2});
    CHECK(brt::fit_keys(disk, eff, false).size() == std::size_t{1});   /* the store is no longer the fit's */
    CHECK(brt::fit_keys(brt::FitReading{}, eff, true).empty());          /* no fit ran */
    /* A --plan-only start names its own command. */
    Producer p;
    p.cap.estimate = false;
    p.cap.selected_bus = -1;
    REQUIRE(p.admit(brt::VerdictStage::BeforeThePools, 90 * GiB, p.expert_store()));
    p.planned();
    p.admitted = p.admit(brt::VerdictStage::FromThePlans, 90 * GiB, p.plan.ram_bytes);
    p.write(RAD_E_CANCELLED);
    CHECK(read_report(p.report()).at("producer").at("command") == "radiance --plan-only");
}

/* Finding 1 (capture9 desk review): the reference of a real plan-only capture is the engine's own
 * recorded host admission, at its own stage, on its own readings, charges and planning cap; never
 * the first call's formula read on the last call's readings. */

/* A user-given --expert-ram-mib far above the store the plan allocates: the configured 32 GiB
 * budget is charged before the pools, the planned 3 GiB + 64 MiB from the plans. */
void configured_store(Producer& p) {
    p.effective.given["--expert-ram-mib"] = "command line";
    p.effective.expert_ram_mib = p.rank.expert_ram_mib = 32768;
    p.plan.ram_budget = 32 * GiB;
    p.cap.requested.expert_ram_mib = 32768;
    p.cap.fit.store_set = false;
    p.fig.ram_store = 32 * GiB;
}

TEST(producer_v10_large_configured_store_is_compared_at_the_final_admission_on_its_own_readings) {
    Producer p;
    configured_store(p);
    REQUIRE(!rad::fit_ram_store(p.effective));
    REQUIRE(p.plan.ram_bytes == 3 * GiB + 64 * MiB);
    /* Before the pools on 56 GiB: 8.25 + 32 + 0.0625 + 8 leaves 7.69 GiB, admitted. Another program
     * takes 2 GiB while the ranks plan; from the plans on 54 GiB with the planned store, admitted. */
    REQUIRE(p.admit(brt::VerdictStage::BeforeThePools, 56 * GiB, 32 * GiB));
    p.planned();
    p.admitted = p.admit(brt::VerdictStage::FromThePlans, 54 * GiB, p.plan.ram_bytes);
    REQUIRE(p.admitted);
    p.write(RAD_E_CANCELLED);
    const Json j = read_report(p.report());
    CHECK(j.at("verdict").at("ok") == true);
    CHECK(j.at("verdict").at("stage") == "from-the-plans");
    CHECK(j.at("snapshot").at("ram").at("available") == 54 * GiB);
    CHECK(j.at("host").at("charges").at("pageable") == p.plan.ram_bytes + p.relay);
    /* The candidate charges the 32 GiB budget on 54 GiB and refuses at the floor. The reference is
     * the admission that decided (from the plans, admitted), so they do not agree. */
    REQUIRE(j.at("candidate").is_object());
    CHECK(j.at("candidate").at("ok") == false);
    CHECK(j.at("candidate").at("code") == "host-floor");
    CHECK(j.at("candidate").at("reference_path") == "host-admission");
    CHECK(j.at("candidate").at("agree") == false);
    CHECK(j.at("candidate").at("difference").is_string());
    /* What the report used to compare against: the first call's formula (the 32 GiB budget) on the
     * second call's 54 GiB. It refuses, as the candidate does, and would have claimed agreement
     * with a decision the engine never made. */
    View v;
    v.requested = &p.requested;
    v.effective = &p.effective;
    ViewRank r;
    r.rank = 0;
    r.planned = true;
    r.settings = &p.rank;
    r.plan = &p.plan;
    r.bdf = "0000:03:00.0";
    r.selected_bus = 3;
    r.device = {true, 1 * GiB, 512 * MiB, 256 * MiB};
    v.ranks.push_back(r);
    v.staging_pins = p.staging;
    v.relay_scratch = p.cap.last.relay_scratch;
    v.checkpoint_pins = {true, 0};
    v.activation_pins = {true, 0};
    const brt::EngineInputs e = brt::engine_inputs(v);
    REQUIRE(e.ok);
    brt::Ledger ledger;
    const brt::Capacity at = brt::admission_capacity(p.cap.last, ledger.epoch());
    const auto first = brt::production_reference(e.view(), {true, false}, at);
    CHECK(!first.ok);
    CHECK_EQ(first.code, std::string("host-floor"));
    const auto rec = brt::reference_recorded(e.view(), brt::recorded_admission(p.cap.last), at);
    REQUIRE(rec.comparable);
    CHECK(rec.ok);
    CHECK_EQ(rec.path, std::string("host-admission"));
    const auto cand = brt::dry_preflight(ledger, e.view(), at);
    CHECK(brt::compare(first, cand).agree);    /* the false agreement */
    CHECK(!brt::compare(rec, cand).agree);     /* the honest difference */
}

TEST(producer_v10_differing_verdict_and_reason_are_never_agreed) {
    /* The engine refuses at the floor from the plans; the candidate also charges 90 GiB of host
     * activation arenas as pins and names the pin cap: both refuse, for different reasons. */
    Producer p;
    p.cap.host_arenas = 90 * GiB;
    REQUIRE(p.admit(brt::VerdictStage::BeforeThePools, 30 * GiB, p.expert_store()));
    p.planned();
    REQUIRE(!p.admit(brt::VerdictStage::FromThePlans, 12 * GiB, p.plan.ram_bytes));
    REQUIRE(rad::drop_fit_expert_ram(p.effective, p.rank, p.plan, p.notice));
    p.fig.ram_store = 0;
    p.fig.refusal.clear();
    p.admitted = p.admit(brt::VerdictStage::FromThePlans, 12 * GiB, 0);
    REQUIRE(!p.admitted);
    auto& rf = p.fig.ranks.front();
    rf.drive += rf.ram;
    rf.ram = rf.ram_budget = 0;
    p.write(RAD_E_CANCELLED);
    const Json j = read_report(p.report());
    CHECK(j.at("verdict").at("ok") == false);
    CHECK(j.at("verdict").at("code") == "host-floor");
    CHECK(j.at("verdict").at("stage") == "from-the-plans");
    REQUIRE(j.at("candidate").is_object());
    CHECK(j.at("candidate").at("ok") == false);
    CHECK(j.at("candidate").at("code") == "proc-cap");
    CHECK(j.at("candidate").at("agree") == false);
    CHECK(j.at("candidate").at("difference").is_string());
    /* An early refusal keeps its own stage: the reference is the call before the pools, and with no
     * rank planned the candidate is not compared at all. */
    Producer q;
    configured_store(q);
    REQUIRE(!q.admit(brt::VerdictStage::BeforeThePools, 40 * GiB, 32 * GiB));
    q.write(RAD_E_NOMEM);
    const Json k = read_report(q.report());
    CHECK(k.at("verdict").at("stage") == "before-the-pools");
    CHECK(k.at("verdict").at("code") == "host-floor");
    CHECK(k.at("candidate").is_null());
}

TEST(producer_v10_genuine_agreement_is_compared_on_the_deciding_admission) {
    /* Admitted from the plans with the fit's store on 90 GiB: both admit. */
    Producer p;
    REQUIRE(p.admit(brt::VerdictStage::BeforeThePools, 90 * GiB, p.expert_store()));
    p.planned();
    p.admitted = p.admit(brt::VerdictStage::FromThePlans, 90 * GiB, p.plan.ram_bytes);
    REQUIRE(p.admitted);
    p.write(RAD_E_CANCELLED);
    const Json j = read_report(p.report());
    REQUIRE(j.at("candidate").is_object());
    CHECK(j.at("candidate").at("ok") == true);
    CHECK(j.at("candidate").at("agree") == true);
    CHECK(j.at("candidate").at("difference") == "");
    /* Refused from the plans after the store was dropped (the fallback's retry): both refuse at the
     * floor, on the retry's own charges (no store, no relayout inputs). */
    Producer q;
    REQUIRE(q.admit(brt::VerdictStage::BeforeThePools, 30 * GiB, q.expert_store()));
    q.planned();
    REQUIRE(!q.admit(brt::VerdictStage::FromThePlans, 12 * GiB, q.plan.ram_bytes));
    REQUIRE(rad::drop_fit_expert_ram(q.effective, q.rank, q.plan, q.notice));
    q.fig.ram_store = 0;
    q.fig.refusal.clear();
    q.admitted = q.admit(brt::VerdictStage::FromThePlans, 12 * GiB, 0);
    REQUIRE(!q.admitted);
    auto& rf = q.fig.ranks.front();
    rf.drive += rf.ram;
    rf.ram = rf.ram_budget = 0;
    q.write(RAD_E_CANCELLED);
    REQUIRE(q.cap.last.ram_store == 0 && q.cap.last.relay_scratch == 0);
    const Json k = read_report(q.report());
    CHECK(k.at("verdict").at("code") == "host-floor");
    REQUIRE(k.at("candidate").is_object());
    CHECK(k.at("candidate").at("code") == "host-floor");
    CHECK(k.at("candidate").at("agree") == true);
    /* A recorded admission whose own inputs give another verdict did not decide: no report. Its
     * floor refusal is recorded as a commit refusal (a valid hb code, figures to match). */
    Producer t;
    REQUIRE(!t.admit(brt::VerdictStage::BeforeThePools, 14 * GiB, t.expert_store(), 32 * GiB));
    t.cap.last.why = hb::refusal(hb::Reason::Commit, "detail");
    t.fig.refusal = "host admission (before the pools): " + t.cap.last.why;
    t.write(RAD_E_NOMEM);
    const auto bad = t.report();
    CHECK(!bad.ok);
    CHECK_EQ(bad.code, std::string("inconsistent"));
    CHECK_EQ(bad.text, std::string("the last host admission's inputs do not give its recorded verdict"));
    CHECK(bad.json.empty());
}

TEST(reference_v10_recorded_admission_is_not_comparable_on_missing_or_mismatched_inputs) {
    Fitted f;
    const brt::EngineInputs e = brt::engine_inputs(f.view());
    REQUIRE(e.ok);
    const brt::PlanInputs in = e.view();
    const std::int64_t pins = e.figures.pins + e.staging_pins;
    brt::Ledger ledger;
    /* Before the pools on the store's budget: comparable, and the planning cap is the engine's. */
    const brt::HostReading early = host_reading(brt::VerdictStage::BeforeThePools, 125 * GiB, 90 * GiB,
                                                hb::Bytes::known(100 * GiB), pins, e.figures.ram_store,
                                                e.relay_scratch);
    const brt::Capacity at = brt::admission_capacity(early, ledger.epoch());
    const brt::RecordedAdmission a = brt::recorded_admission(early);
    std::string bad;
    const auto ok = brt::reference_recorded(in, a, at, {}, &bad);
    REQUIRE(ok.comparable);
    CHECK(ok.ok);
    CHECK(bad.empty());
    /* Missing: no admission, no figures, or (from the plans) a rank's allocated store. */
    CHECK(!brt::reference_recorded(in, brt::RecordedAdmission{}, at).comparable);
    brt::PlanInputs bare = in;
    bare.figures = nullptr;
    CHECK(!brt::reference_recorded(bare, a, at).comparable);
    brt::RecordedAdmission late = a;
    late.from_the_plans = true;
    late.ram_store = f.plan.ram_bytes;
    brt::PlanInputs nostore = in;
    nostore.store.clear();
    CHECK(!brt::reference_recorded(nostore, late, at).comparable);
    CHECK(brt::reference_recorded(in, late, at).comparable);   /* the ranks' allocation, recorded */
    /* The other stage's store, or other charges, are not this call's. */
    brt::RecordedAdmission wrong = a;
    wrong.from_the_plans = true;   /* the budget charged, read as the call from the plans */
    if (e.figures.ram_store != f.plan.ram_bytes) CHECK(!brt::reference_recorded(in, wrong, at).comparable);
    wrong = a;
    wrong.pins += 1;
    CHECK(!brt::reference_recorded(in, wrong, at).comparable);
    wrong = a;
    wrong.misc += 1;
    CHECK(!brt::reference_recorded(in, wrong, at).comparable);
    /* Another snapshot: Available, commit, live pins, the planning cap or the floor. */
    brt::Capacity other = at;
    other.machine.ram_avail = hb::Bytes::known(54 * GiB);
    CHECK(!brt::reference_recorded(in, a, other).comparable);
    other = at;
    other.machine.commit_avail = hb::Bytes::unknown();
    CHECK(!brt::reference_recorded(in, a, other).comparable);
    other = at;
    other.engine_pinned += 1;
    CHECK(!brt::reference_recorded(in, a, other).comparable);
    other = at;
    other.machine.shared_budget = hb::Bytes::known(50 * GiB);
    CHECK(!brt::reference_recorded(in, a, other).comparable);
    hb::Policy tight;
    tight.floor += 1;
    CHECK(!brt::reference_recorded(in, a, at, tight).comparable);
    /* A trace whose inputs do not give its verdict is said, never compared. */
    brt::RecordedAdmission lie = a;
    lie.ok = false;
    lie.why = hb::refusal(hb::Reason::HostFloor, "detail");
    const auto r = brt::reference_recorded(in, lie, at, {}, &bad);
    CHECK(!r.comparable);
    CHECK(!bad.empty());
    /* compare() stays the only source of agreement: never agreed when not comparable. */
    CHECK(!brt::compare(r, brt::dry_preflight(ledger, in, at)).agree);
}

/* ---- BRT W2 G1: the link (plan_capture.h tag_checkpoint_bound; cross14.md L3). The plan report is
 * the same bytes with the link run on its capture: the link only reads the capture and its inputs,
 * and the report never reads the link. Windows only, like the producer. */
TEST(link_l3_plan_report_bytes_are_the_same_with_the_link_run_on_its_capture) {
    /* producer_g1's admitted estimate with an automatic store of a 600 MiB slot and the W2 G1
     * facts, its fit leaving the sequences as they were, so the bound is known and the link tags. */
    Producer p;
    p.cap.checkpoint_slot = 600 * MiB;
    p.cap.checkpoint_store = 8 * 600 * MiB;
    p.cap.checkpoint_store_fixed = false;
    p.cap.uncharged_pins = p.cap.checkpoint_store;
    p.cap.checkpoint_facts_read = true;
    p.cap.checkpoint_slots_given = -1;
    p.cap.prefix_cache = true;
    p.cap.ranks = 1;
    p.cap.checkpoint_probed = 1;
    p.cap.handoff_pins = 0;
    p.cap.kl_pins = 0;
    p.cap.fit.seqs_after = p.cap.fit.seqs_before;
    p.effective.max_seqs = p.rank.max_seqs = p.requested.max_seqs;
    p.fig.max_num_seqs = p.effective.max_seqs;
    p.notice.clear();   /* no reduction in sequences in this fixture */
    REQUIRE(p.admit(brt::VerdictStage::BeforeThePools, 90 * GiB, p.expert_store()));
    p.planned();
    p.admitted = p.admit(brt::VerdictStage::FromThePlans, 90 * GiB, p.plan.ram_bytes);
    REQUIRE(p.admitted);
    p.write(RAD_E_CANCELLED);
    const brt::PlanReport before = p.report();
    REQUIRE(before.ok);
    /* The allocated store includes packing beyond the expert payload. Use the
     * routed plan's own figures, staging and scratch for the positive control. */
    brt::PlanInputs in = inputs(p.fig, p.staging, p.relay);
    in.store.front().bytes = p.plan.ram_bytes;
    in.checkpoint_pins = brt::capture_checkpoint_pins(p.cap);
    in.activation_pins = {true, p.cap.host_arenas};
    const brt::CheckpointBoundTag t = brt::tag_checkpoint_bound(p.cap, in, brt::LinkKvStream::Absent);
    REQUIRE(t.ok);
    CHECK_EQ(t.bound.bytes, 26 * 600 * MiB);   /* 125 GiB of RAM: a share of 26 slots */
    REQUIRE_EQ(t.request.ranks.size(), std::size_t{1});
    CHECK_EQ(t.request.ranks.front().pinned, p.cap.last.pins_new);
    const auto f = dense();
    auto wrong = inputs(f);
    wrong.checkpoint_pins = in.checkpoint_pins;
    wrong.activation_pins = in.activation_pins;
    const auto mismatch = brt::tag_checkpoint_bound(p.cap, wrong, brt::LinkKvStream::Absent);
    CHECK(!mismatch.ok && mismatch.why == "inconsistent" && mismatch.request.ranks.empty());
    const brt::PlanReport after = p.report();
    REQUIRE(after.ok);
    CHECK_EQ(after.json, before.json);
    const Json j = read_report(after);
    CHECK(unknown_has(j, "candidate.checkpoint_pins", "pin-not-recorded"));
    CHECK(j.at("host").at("pins_lower_bound") == true);
    /* A refused link (the KV-stream fact not stated) leaves the bytes as they were too. */
    CHECK(!brt::tag_checkpoint_bound(p.cap, in, brt::LinkKvStream{}).ok);
    CHECK_EQ(p.report().json, before.json);
}
#endif  // _WIN32

/* ---- BRT W2 T3 pins and cards (review findings 2 and 3): the candidate's checkpoint figure is never
 * one slot taken as the whole, and a card's VRAM is its own, not a PPC job's least card. Synthetic
 * figures; nothing here reads the machine, a clock or a device. */

TEST(capture_checkpoint_figure_is_never_one_slot_and_known_only_where_proved) {
    brt::PlanCapture c;
    CHECK(!brt::capture_checkpoint_pins(c).known);   /* not read: unknown */
    c.pins_read = true;
    /* W2 G3: the G1 facts read with the pins, as bring-up records them: the prefix cache on, a
     * count given, one rank whose probe ran. */
    c.checkpoint_facts_read = true;
    c.prefix_cache = true;
    c.checkpoint_slots_given = 8;
    c.ranks = 1;
    c.checkpoint_probed = 1;
    c.handoff_pins = c.kl_pins = 0;
    /* No late pins beyond the arenas: a proved zero, whatever the store's flag says. */
    c.host_arenas = 512 * MiB;
    c.uncharged_pins = 512 * MiB;
    const brt::PinFigure none = brt::capture_checkpoint_pins(c);
    CHECK(none.known);
    CHECK_EQ(none.bytes, std::int64_t{0});
    c.host_arenas = 0;
    c.uncharged_pins = 0;
    CHECK(brt::capture_checkpoint_pins(c).known);
    /* The review's case: a 600 MiB slot under --checkpoint-slots auto, a store of at least the
     * eight-slot floor that configure_kv resolves later. Never one slot, never a guess: unknown. */
    c.host_arenas = 512 * MiB;
    c.checkpoint_slot = 600 * MiB;
    c.checkpoint_store = 8 * 600 * MiB;
    c.checkpoint_store_fixed = false;
    c.uncharged_pins = c.host_arenas + c.checkpoint_store;
    const brt::PinFigure autostore = brt::capture_checkpoint_pins(c);
    CHECK(!autostore.known);
    CHECK(!(autostore.known && autostore.bytes == c.checkpoint_slot));
    /* A count given on the command line outside a PPC job: the store configure_kv pins, all of it. */
    c.checkpoint_store_fixed = true;
    const brt::PinFigure fixed = brt::capture_checkpoint_pins(c);
    CHECK(fixed.known);
    CHECK_EQ(fixed.bytes, 8 * 600 * MiB);
    CHECK(fixed.bytes != c.checkpoint_slot);
    /* A handoff pool or a KL logits buffer on top of it: not proved, unknown. */
    c.uncharged_pins += 256 * MiB;
    CHECK(!brt::capture_checkpoint_pins(c).known);
    c.uncharged_pins -= 256 * MiB;
    REQUIRE(brt::capture_checkpoint_pins(c).known);
    /* The busy-card fit changed the sequences or the context after the store was sized: unknown. */
    c.fit = {true, 4, 1, 32768, 32768, false, false};
    CHECK(!brt::capture_checkpoint_pins(c).known);
    c.fit = {true, 1, 1, 65536, 32768, false, false};
    CHECK(!brt::capture_checkpoint_pins(c).known);
    c.fit = {true, 1, 1, 32768, 32768, false, true};   /* the file tier alone: the store stands */
    CHECK(brt::capture_checkpoint_pins(c).known);
    /* Figures that do not hold together are not recorded either. */
    c.uncharged_pins = c.host_arenas - 1;
    CHECK(!brt::capture_checkpoint_pins(c).known);
    c.uncharged_pins = c.host_arenas + c.checkpoint_store;
    c.checkpoint_store = -1;
    CHECK(!brt::capture_checkpoint_pins(c).known);
    c.checkpoint_store = 8 * 600 * MiB;
    c.pins_read = false;
    CHECK(!brt::capture_checkpoint_pins(c).known);
}

TEST(capture_cards_keep_their_own_vram_before_the_ppc_fold) {
    /* A PPC TP2 job on a 32 GiB card (rank 0, pci-bus:3) and a 16 GiB card (rank 1, pci-bus:9):
     * the fold gives every process the least capacity, and unified only where every card is. */
    const std::int64_t own[2] = {32 * GiB, 16 * GiB};
    const bool unified[2] = {false, true};
    const std::int64_t folded = own[0] < own[1] ? own[0] : own[1];
    REQUIRE(folded == 16 * GiB);
    const char* bdf[2] = {"0000:03:00.0", "0000:09:00.0"};
    for (int ri = 0; ri < 2; ++ri) {
        brt::PlanCapture c;
        brt::CardReading k;
        k.rank = ri;
        k.bdf = bdf[ri];
        k.integrated_known = true;   /* identify_devices: a discrete card */
        k.integrated = false;
        brt::record_card_budget(k, own[ri], unified[ri]);   /* this process's facts, before the fold */
        c.cards = {k};
        c.cards_read = true;
        const brt::SnapshotFacts s = brt::snapshot_facts(c);
        REQUIRE(s.cards.size() == std::size_t{1});
        CHECK_EQ(s.cards[0].rank, ri);
        CHECK_EQ(s.cards[0].bdf, std::string(bdf[ri]));
        CHECK(s.cards[0].vram.known);
        CHECK_EQ(s.cards[0].vram.value, own[ri]);
        CHECK(s.cards[0].integrated.known);
        CHECK(s.cards[0].integrated.value == unified[ri]);
    }
    CHECK(own[0] != folded);   /* rank 0's report would have said 16 GiB for its 32 GiB card */
    /* One process with both ranks (TP2 without PPC): each rank keeps its own card, in rank order. */
    brt::PlanCapture two;
    for (int ri = 0; ri < 2; ++ri) {
        brt::CardReading k;
        k.rank = ri;
        k.bdf = bdf[ri];
        brt::record_card_budget(k, own[ri], false);
        two.cards.push_back(k);
    }
    const brt::SnapshotFacts s2 = brt::snapshot_facts(two);
    REQUIRE(s2.cards.size() == std::size_t{2});
    CHECK_EQ(s2.cards[0].vram.value, 32 * GiB);
    CHECK_EQ(s2.cards[1].vram.value, 16 * GiB);
    CHECK_EQ(s2.cards[1].bdf, std::string(bdf[1]));
    /* Not unified, and no identity flag read: the flag stays unknown, never false. */
    CHECK(!s2.cards[0].integrated.known);
    /* Unified memory marks the card integrated; a card not unified keeps identify_devices' flag. */
    brt::CardReading igpu;
    igpu.integrated_known = true;
    igpu.integrated = true;
    brt::record_card_budget(igpu, 8 * GiB, false);
    CHECK(igpu.integrated_known);
    CHECK(igpu.integrated);
    /* A card the budget did not read stays unknown. */
    brt::CardReading unread;
    brt::record_card_budget(unread, 0, false);
    brt::PlanCapture u;
    u.cards = {unread};
    CHECK(!brt::snapshot_facts(u).cards.at(0).vram.known);
}

TEST(capture_never_carries_free_vram) {
    /* Engine::plan reads each rank's free VRAM to size its pools, and the capture keeps none of it:
     * checked against the plan it sized, that reading could never refuse it. Two ranks on 32 GiB
     * cards whose other processes' VRAM was read (0 and 2 GiB): each card's room stays unknown
     * (vram-not-read), never a known 0, the card's size, or the size less the others. */
    const char* bdf[2] = {"0000:03:00.0", "0000:09:00.0"};
    const std::int64_t others[2] = {0, 2 * GiB};
    brt::PlanCapture c;
    for (int ri = 0; ri < 2; ++ri) {
        brt::CardReading k;
        k.rank = ri;
        k.bdf = bdf[ri];
        k.integrated_known = true;
        k.integrated = false;
        brt::record_card_budget(k, 32 * GiB, false);
        k.others_known = true;
        k.others = others[ri];
        c.cards.push_back(k);
    }
    c.cards_read = true;
    const brt::SnapshotFacts s = brt::snapshot_facts(c);
    REQUIRE(s.cards.size() == std::size_t{2});
    for (int ri = 0; ri < 2; ++ri) {
        const brt::SnapshotCard& k = s.cards[ri];
        CHECK(k.vram.known);
        CHECK_EQ(k.vram.value, 32 * GiB);
        CHECK(k.other_processes.known);   /* the counters were read ... */
        CHECK_EQ(k.other_processes.value, others[ri]);
        CHECK(!k.vram_free.known);        /* ... and the room still was not */
        CHECK_EQ(k.vram_free.value, std::int64_t{0});
        CHECK_EQ(k.vram_free.reason, std::string("vram-not-read"));
    }
    /* The candidate's capacity, from the last host admission, carries no card room at all. */
    Fixture f;
    brt::HostReading h;
    h.taken = true;
    h.stage = brt::VerdictStage::FromThePlans;
    h.ram_total = 125 * GiB;
    h.avail = 90 * GiB;
    h.commit_avail = 200 * GiB;
    h.pins.visible = h.pins.selected = 2;
    h.pins.shared_budget = hb::Bytes::known(100 * GiB);
    h.ok = true;
    c.last = h;
    const brt::Capacity at = brt::admission_capacity(c.last, f.ledger.epoch());
    CHECK(at.cards.empty());
    CHECK_EQ(at.epoch, f.ledger.epoch());
    /* So the estimate on that capacity claims no room for card 3: admitted with the card listed
     * once as unverified (vram-not-read), never refused [vram] as if the room were 0. */
    const auto d = dense();
    const auto in = inputs(d);
    auto snap = snapshot(100 * GiB, f.ledger.epoch());
    snap.cards = at.cards;
    const auto p = brt::dry_plan(f.ledger, 1, in, snap);
    CHECK(p.ok);
    CHECK(p.admission.unverified_cards == std::vector<int>{3});
    CHECK(p.admission.unverified_reasons == std::vector<std::string>{"vram-not-read"});
    REQUIRE(p.unknowns.size() == std::size_t{1});
    CHECK_EQ(p.unknowns[0].field, std::string("cards[pci-bus:3].vram_free"));
    CHECK_EQ(p.unknowns[0].reason, std::string("vram-not-read"));
}

/* ---- BRT W2 G1: the checkpoint store's reservation bound. The bound against the engine's own auto
 * sizing (rad::checkpoint_slots_auto, core/mem/prefix.cpp, called as Engine::size_checkpoint_store
 * calls it: share MemTotal / 8, the live room last), a fixed count's exact figure, each gap and
 * unproved path failing closed, the exact-only capture figure and the report unchanged, and the
 * b5cb dense estimate. Synthetic figures; nothing here reads the machine, a clock or a device. */

static_assert(brt::kCheckpointBoundFloorSlots == rad::kCheckpointSlotsFloor,
              "the bound's floor is the auto store's own floor");

/* A policy that holds k snapshots for any session: checkpoint_slots_want is max_seqs x (k + 1). */
class HeldK final : public rad::CheckpointPolicy {
public:
    explicit HeldK(std::int64_t k) : k_(k) {}
    const char* name() const override { return "held-k"; }
    void select(const std::vector<std::int64_t>& positions, std::vector<std::int64_t>* keep) const override {
        keep->clear();
        if (!positions.empty()) keep->push_back(positions.back());
    }
    std::int64_t held(std::int64_t, std::int64_t) const override { return k_; }

private:
    std::int64_t k_;
};

/* Every gate held: one process on one card, the slot measured, the settings unchanged, nothing
 * late but the store. */
brt::CheckpointBoundInputs bound_inputs(brt::CheckpointStoreMode mode, std::int64_t slot, std::int64_t total,
                                        std::int64_t count = -1) {
    brt::CheckpointBoundInputs in;
    in.mode = mode;
    in.consistent = true;
    in.one_process_one_card = true;
    in.slot_measured = true;
    in.settings_unchanged = true;
    in.slot = slot;
    in.count = count;
    in.ram_total = total;
    in.other_late = 0;
    return in;
}

/* A one-card --plan-only capture under --checkpoint-slots auto, as bring-up fills it: the planned
 * store is the eight-slot floor, no arenas, no handoff pool, no KL buffer, the fit run and
 * changing nothing, and the last host admission's physical RAM. */
brt::PlanCapture auto_store_capture(std::int64_t slot, std::int64_t total) {
    brt::PlanCapture c;
    c.pins_read = true;
    c.host_arenas = 0;
    c.checkpoint_slot = slot;
    c.checkpoint_store = 8 * slot;
    c.checkpoint_store_fixed = false;
    c.uncharged_pins = c.checkpoint_store;
    c.checkpoint_facts_read = true;
    c.checkpoint_slots_given = -1;
    c.prefix_cache = true;
    c.ranks = 1;
    c.checkpoint_probed = 1;
    c.handoff_pins = 0;
    c.kl_pins = 0;
    c.fit = {true, 5, 5, 32768, 32768, false, false};
    c.last.taken = true;
    c.last.ram_total = total;
    return c;
}

TEST(checkpoint_bound_holds_the_real_auto_sizing_on_a_grid) {
    using K = brt::CheckpointBoundKind;
    using M = brt::CheckpointStoreMode;
    /* Slots from one byte past the b5cb share; totals from one byte to int64's end. 2105944128 is
     * the b5cb share / 8 (16847553024 / 8): the last slot the share alone gives eight. */
    const std::int64_t slots[] = {1,         7,         4096,        600 * MiB,   2105944128, 2105944129,
                                  3 * GiB,   16 * GiB,  16847553024, 16847553025, INT64_MAX / 64};
    const std::int64_t totals[] = {1, 8, 63, 8 * GiB, 32 * GiB, 134780424192, 1024 * GiB, INT64_MAX};
    const std::int64_t held[] = {0, 1, 3, 7, 40};
    const std::int64_t seqs[] = {1, 2, 5, 64};
    std::int64_t cases = 0, over = 0, combos = 0, tight = 0, floor_cases = 0, room_cases = 0;
    for (const std::int64_t slot : slots) {
        for (const std::int64_t total : totals) {
            const std::int64_t share = (total / 8) / slot;
            const brt::CheckpointBound b = brt::checkpoint_reservation_bound(bound_inputs(M::AutoRam, slot, total));
            REQUIRE(b.kind == K::UpperBound);
            REQUIRE_EQ(b.cap_slots, std::max(share, std::int64_t{8}));
            REQUIRE_EQ(b.bytes, b.cap_slots * slot);
            REQUIRE_EQ(b.why, std::string());
            if (share >= 8) CHECK(b.bytes <= total / 8);   /* at most the share itself */
            for (const std::int64_t k : held) {
                for (const std::int64_t n : seqs) {
                    HeldK pol(k);
                    const std::int64_t want = rad::checkpoint_slots_want(pol, n, 32768, 1024);
                    REQUIRE_EQ(want, n * (k + 1));
                    brt::CheckpointBoundInputs wi = bound_inputs(M::AutoRam, slot, total);
                    wi.want_ceiling = want;
                    const brt::CheckpointBound w = brt::checkpoint_reservation_bound(wi);
                    REQUIRE(w.kind == K::UpperBound);
                    REQUIRE(w.cap_slots <= b.cap_slots);   /* a ceiling only tightens */
                    ++combos;
                    const std::int64_t rooms[] = {0,         slot - 1, slot,         3 * slot, 8 * slot - 1,
                                                  8 * slot,  b.bytes,  b.bytes + slot, INT64_MAX};
                    for (const std::int64_t room : rooms) {
                        const rad::CheckpointSlots c =
                            rad::checkpoint_slots_auto(pol, n, 32768, 1024, slot, total / 8, room);
                        ++cases;
                        /* The count first, so the product below is defined. */
                        if (c.slots < 0 || c.slots > w.cap_slots || c.slots > b.cap_slots ||
                            c.slots * slot > w.bytes || c.slots * slot > b.bytes)
                            ++over;
                        if (room == INT64_MAX && c.slots == w.cap_slots) ++tight;
                        if (c.slots == 8 && share < 8) ++floor_cases;    /* the floor gave the count */
                        if (c.bound == rad::CheckpointSlots::Bound::Room) ++room_cases;
                    }
                }
            }
        }
    }
    CHECK_EQ(over, std::int64_t{0});
    CHECK_EQ(cases, combos * 9);
    CHECK_EQ(tight, combos);      /* with room to spare the bound is the count itself: never loose */
    CHECK(floor_cases > 0);       /* the eight-slot floor above the share was reached ... */
    CHECK(room_cases > 0);        /* ... and so was the room cap */
    /* With no ceiling the bound is reached too, where the want passes the share and the floor. */
    {
        HeldK pol(40);
        const std::int64_t slot = 600 * MiB, total = 134780424192;
        const rad::CheckpointSlots c = rad::checkpoint_slots_auto(pol, 64, 32768, 1024, slot, total / 8, INT64_MAX);
        const brt::CheckpointBound b = brt::checkpoint_reservation_bound(bound_inputs(M::AutoRam, slot, total));
        CHECK_EQ(c.slots, b.cap_slots);
        CHECK_EQ(c.slots * slot, b.bytes);
    }
    /* The engine's own policies (geometric backoff, keep-all, tip-only) on a smaller grid. */
    std::int64_t real_cases = 0, real_over = 0;
    for (const char* name : {"geometric", "keep-all", "tip-only"}) {
        for (const std::int64_t interval : {std::int64_t{1024}, std::int64_t{4096}}) {
            const std::unique_ptr<rad::CheckpointPolicy> pol = rad::make_checkpoint_policy(name, interval);
            REQUIRE(pol != nullptr);
            for (const std::int64_t ctx : {std::int64_t{4096}, std::int64_t{32768}}) {
                for (const std::int64_t n : {std::int64_t{1}, std::int64_t{5}}) {
                    const std::int64_t want = rad::checkpoint_slots_want(*pol, n, ctx, interval);
                    for (const std::int64_t slot : {std::int64_t{4096}, 600 * MiB, std::int64_t{2105944128}, 16 * GiB}) {
                        for (const std::int64_t total : {8 * GiB, std::int64_t{134780424192}}) {
                            brt::CheckpointBoundInputs wi = bound_inputs(M::AutoRam, slot, total);
                            const brt::CheckpointBound b = brt::checkpoint_reservation_bound(wi);
                            wi.want_ceiling = want;
                            const brt::CheckpointBound w = brt::checkpoint_reservation_bound(wi);
                            REQUIRE(b.kind == K::UpperBound);
                            REQUIRE(w.kind == K::UpperBound);
                            for (const std::int64_t room : {std::int64_t{0}, 8 * slot - 1, INT64_MAX}) {
                                const rad::CheckpointSlots c =
                                    rad::checkpoint_slots_auto(*pol, n, ctx, interval, slot, total / 8, room);
                                ++real_cases;
                                if (c.slots < 0 || c.slots > w.cap_slots || c.slots > b.cap_slots) ++real_over;
                                if (room == INT64_MAX) CHECK_EQ(c.slots, w.cap_slots);
                            }
                        }
                    }
                }
            }
        }
    }
    CHECK_EQ(real_cases, std::int64_t{3 * 2 * 2 * 2 * 4 * 2 * 3});
    CHECK_EQ(real_over, std::int64_t{0});
}

TEST(checkpoint_bound_fixed_count_is_exact_and_auto_only_an_upper_bound) {
    using K = brt::CheckpointBoundKind;
    using M = brt::CheckpointStoreMode;
    const std::int64_t slot = 600 * MiB;
    /* --checkpoint-slots 12 in RAM: configure_kv pins slot x 12, all of it; the RAM reading is not
     * needed for a count given. */
    const brt::CheckpointBound fixed = brt::checkpoint_reservation_bound(bound_inputs(M::FixedRam, slot, -1, 12));
    CHECK(fixed.kind == K::Exact);
    CHECK_EQ(fixed.cap_slots, std::int64_t{12});
    CHECK_EQ(fixed.bytes, 12 * slot);
    CHECK_EQ(fixed.why, std::string());
    /* Auto on the same slot is never exact: a ceiling over a count resolved later. */
    const brt::CheckpointBound autob =
        brt::checkpoint_reservation_bound(bound_inputs(M::AutoRam, slot, std::int64_t{134780424192}));
    CHECK(autob.kind == K::UpperBound);
    CHECK_EQ(autob.cap_slots, std::int64_t{26});   /* floor(16847553024 / 629145600) */
    /* No store at all: an exact 0, never unknown and never a slot. */
    const brt::CheckpointBound none = brt::checkpoint_reservation_bound(bound_inputs(M::None, 0, -1));
    CHECK(none.kind == K::Exact);
    CHECK_EQ(none.bytes, std::int64_t{0});
    CHECK_EQ(none.cap_slots, std::int64_t{0});
    /* The exact boundary below the plan's overflow cap (ck_cap, INT64_MAX / 8): the last count whose
     * store stays below it is exact, the next is the capped plan's, unknown. */
    const std::int64_t last = (brt::kCheckpointPlanCap - 1) / slot;
    const brt::CheckpointBound edge = brt::checkpoint_reservation_bound(bound_inputs(M::FixedRam, slot, -1, last));
    CHECK(edge.kind == K::Exact);
    CHECK_EQ(edge.bytes, last * slot);
    CHECK(edge.bytes < brt::kCheckpointPlanCap);
    const brt::CheckpointBound past = brt::checkpoint_reservation_bound(bound_inputs(M::FixedRam, slot, -1, last + 1));
    CHECK(past.kind == K::Unknown);
    CHECK_EQ(past.why, std::string("overflow"));
    const brt::CheckpointBound one =
        brt::checkpoint_reservation_bound(bound_inputs(M::FixedRam, 1, -1, brt::kCheckpointPlanCap - 1));
    CHECK(one.kind == K::Exact);
    CHECK(brt::checkpoint_reservation_bound(bound_inputs(M::FixedRam, 1, -1, brt::kCheckpointPlanCap)).kind ==
          K::Unknown);
    CHECK(brt::checkpoint_reservation_bound(bound_inputs(M::FixedRam, 1, -1, INT64_MAX)).kind == K::Unknown);
    /* A fixed mode with no count or no slot does not describe a store: invalid, unknown. */
    CHECK_EQ(brt::checkpoint_reservation_bound(bound_inputs(M::FixedRam, slot, -1, 0)).why, std::string("invalid"));
    CHECK_EQ(brt::checkpoint_reservation_bound(bound_inputs(M::FixedRam, slot, -1, -1)).why, std::string("invalid"));
    CHECK_EQ(brt::checkpoint_reservation_bound(bound_inputs(M::FixedRam, 0, -1, 12)).why, std::string("invalid"));
    /* Auto at the overflow edge: eight slots past int64 is unknown, the last that fits is bounded. */
    const std::int64_t big = INT64_MAX / 8;
    const brt::CheckpointBound fits = brt::checkpoint_reservation_bound(bound_inputs(M::AutoRam, big, 8 * GiB));
    CHECK(fits.kind == K::UpperBound);
    CHECK_EQ(fits.bytes, 8 * big);
    const brt::CheckpointBound over = brt::checkpoint_reservation_bound(bound_inputs(M::AutoRam, big + 1, 8 * GiB));
    CHECK(over.kind == K::Unknown);
    CHECK_EQ(over.why, std::string("overflow"));
}

TEST(checkpoint_bound_fails_closed_on_gaps_and_unproved_paths) {
    using K = brt::CheckpointBoundKind;
    using M = brt::CheckpointStoreMode;
    const brt::CheckpointBoundInputs good = bound_inputs(M::AutoRam, 600 * MiB, 125 * GiB);
    REQUIRE(brt::checkpoint_reservation_bound(good).kind == K::UpperBound);
    /* Unknown carries no figure that could read as a grant. */
    auto refused = [](const brt::CheckpointBoundInputs& in, const char* why) {
        const brt::CheckpointBound b = brt::checkpoint_reservation_bound(in);
        return b.kind == K::Unknown && b.bytes == -1 && b.cap_slots == -1 && b.why == why;
    };
    CHECK(refused(brt::CheckpointBoundInputs{}, "not-read"));
    for (const M mode : {M::AutoRam, M::FixedRam}) {
        brt::CheckpointBoundInputs base = good;
        base.mode = mode;
        base.count = mode == M::FixedRam ? 12 : -1;
        REQUIRE(brt::checkpoint_reservation_bound(base).kind != K::Unknown);
        brt::CheckpointBoundInputs in = base;
        in.mode = M::Unread;
        CHECK(refused(in, "not-read"));
        in = base;
        in.consistent = false;
        CHECK(refused(in, "inconsistent"));
        in = base;
        in.one_process_one_card = false;   /* a PPC rank, or two ranks in one process */
        CHECK(refused(in, "not-one-process-one-card"));
        in = base;
        in.slot_measured = false;          /* a rank's probe did not plan its shard */
        CHECK(refused(in, "slot-not-measured"));
        in = base;
        in.settings_unchanged = false;     /* the fit changed the context or the sequences */
        CHECK(refused(in, "settings-changed"));
        in = base;
        in.other_late = -1;                /* the handoff pool or KL buffer not read */
        CHECK(refused(in, "not-read"));
        in = base;
        in.other_late = 256 * MiB;         /* a handoff pool or KL buffer beside the store */
        CHECK(refused(in, "other-late-pins"));
        in = base;
        in.mode = mode == M::AutoRam ? M::AutoDisk : M::FixedDisk;
        CHECK(refused(in, "disk-store"));
        in = base;
        in.slot = 0;
        CHECK(refused(in, "invalid"));
        in.slot = -1;
        CHECK(refused(in, "invalid"));
    }
    /* Auto without the RAM reading: unknown, never the share of an unread total. */
    brt::CheckpointBoundInputs in = good;
    in.ram_total = -1;
    CHECK(refused(in, "ram-total-unread"));
    in.ram_total = 0;
    CHECK(refused(in, "ram-total-unread"));
    /* A want ceiling must be a count: 0 or below -1 is not one. */
    in = good;
    in.want_ceiling = 0;
    CHECK(refused(in, "invalid"));
    in.want_ceiling = -2;
    CHECK(refused(in, "invalid"));
    in.want_ceiling = 1;   /* a proved ceiling of one: one slot at most */
    const brt::CheckpointBound one = brt::checkpoint_reservation_bound(in);
    CHECK(one.kind == K::UpperBound);
    CHECK_EQ(one.cap_slots, std::int64_t{1});
    CHECK_EQ(one.bytes, 600 * MiB);
    /* A mode the helper does not know a store for. */
    in = good;
    in.mode = static_cast<M>(99);
    CHECK(refused(in, "invalid"));
}

TEST(checkpoint_bound_from_the_capture_leaves_the_exact_only_figure_alone) {
    using K = brt::CheckpointBoundKind;
    using M = brt::CheckpointStoreMode;
    const std::int64_t slot = 600 * MiB, total = 134780424192;
    const brt::PlanCapture base = auto_store_capture(slot, total);
    /* The auto store: the exact-only figure stays unknown, as it was; the bound is a ceiling. */
    CHECK(!brt::capture_checkpoint_pins(base).known);
    const brt::CheckpointBoundInputs in = brt::checkpoint_bound_inputs(base);
    CHECK(in.mode == M::AutoRam);
    CHECK(in.consistent);
    CHECK_EQ(in.ram_total, total);
    const brt::CheckpointBound b = brt::checkpoint_reservation_bound(in);
    CHECK(b.kind == K::UpperBound);
    CHECK_EQ(b.cap_slots, std::int64_t{26});
    CHECK_EQ(b.bytes, 26 * slot);
    /* A ceiling the caller proved tightens it: five sequences, one snapshot each. */
    const brt::CheckpointBound w = brt::checkpoint_reservation_bound(brt::checkpoint_bound_inputs(base, 5));
    CHECK(w.kind == K::UpperBound);
    CHECK_EQ(w.cap_slots, std::int64_t{5});
    auto why = [](const brt::PlanCapture& c) {
        return brt::checkpoint_reservation_bound(brt::checkpoint_bound_inputs(c)).why;
    };
    /* Facts not read: an older capture, or pins not read. */
    brt::PlanCapture c = base;
    c.checkpoint_facts_read = false;
    CHECK_EQ(why(c), std::string("not-read"));
    c = base;
    c.pins_read = false;
    CHECK_EQ(why(c), std::string("not-read"));
    /* No host admission read, so no physical RAM: unknown under auto. */
    c = base;
    c.last.taken = false;
    CHECK_EQ(why(c), std::string("ram-total-unread"));
    c = base;
    c.last.ram_total = -1;
    CHECK_EQ(why(c), std::string("ram-total-unread"));
    /* The fit changed the sequences or the context: unknown, as the exact figure is. The file tier
     * alone changes neither. */
    c = base;
    c.fit = {true, 5, 1, 32768, 32768, false, false};
    CHECK_EQ(why(c), std::string("settings-changed"));
    c.fit = {true, 5, 5, 65536, 32768, false, false};
    CHECK_EQ(why(c), std::string("settings-changed"));
    c.fit = {true, 5, 5, 32768, 32768, false, true};
    CHECK(brt::checkpoint_reservation_bound(brt::checkpoint_bound_inputs(c)).kind == K::UpperBound);
    /* A PPC rank, two ranks in one process, a rank whose probe did not plan. */
    c = base;
    c.ppc_job = true;
    CHECK_EQ(why(c), std::string("not-one-process-one-card"));
    c = base;
    c.ranks = 2;
    c.checkpoint_probed = 2;
    CHECK_EQ(why(c), std::string("not-one-process-one-card"));
    c = base;
    c.checkpoint_probed = 0;
    CHECK_EQ(why(c), std::string("slot-not-measured"));
    /* A handoff pool or a KL buffer in the lump: unknown; one the lump holds but the facts do not
     * name is inconsistent; one not read is not read. */
    c = base;
    c.handoff_pins = 256 * MiB;
    c.uncharged_pins += 256 * MiB;
    CHECK_EQ(why(c), std::string("other-late-pins"));
    CHECK(!brt::capture_checkpoint_pins(c).known);
    c = base;
    c.kl_pins = 64 * MiB;
    c.uncharged_pins += 64 * MiB;
    CHECK_EQ(why(c), std::string("other-late-pins"));
    c = base;
    c.uncharged_pins += 256 * MiB;
    CHECK_EQ(why(c), std::string("inconsistent"));
    c = base;
    c.kl_pins = -1;
    CHECK_EQ(why(c), std::string("not-read"));
    c = base;
    c.handoff_pins = INT64_MAX;
    c.kl_pins = 1;
    CHECK_EQ(why(c), std::string("not-read"));   /* their sum is past int64: not a figure */
    /* A planned store that is not the floor bring-up plans under auto, or arenas past the lump. */
    c = base;
    c.checkpoint_store = 7 * slot;
    c.uncharged_pins = c.checkpoint_store;
    CHECK_EQ(why(c), std::string("inconsistent"));
    c = base;
    c.host_arenas = c.uncharged_pins + 1;
    CHECK_EQ(why(c), std::string("inconsistent"));
    /* Host arenas beside the store are their own figure, and the bound holds without them. */
    c = base;
    c.host_arenas = 512 * MiB;
    c.uncharged_pins += 512 * MiB;
    CHECK_EQ(brt::checkpoint_reservation_bound(brt::checkpoint_bound_inputs(c)).bytes, 26 * slot);
    /* A disk store, fixed or auto: unknown. */
    c = base;
    c.checkpoint_on_disk = true;
    CHECK_EQ(why(c), std::string("disk-store"));
    c.checkpoint_slots_given = 12;
    CHECK_EQ(why(c), std::string("disk-store"));
    /* A count given in RAM: exact, and the same figure the exact-only capture records. */
    c = base;
    c.checkpoint_slots_given = 12;
    c.checkpoint_store = 12 * slot;
    c.uncharged_pins = c.checkpoint_store;
    c.checkpoint_store_fixed = true;
    const brt::CheckpointBound fx = brt::checkpoint_reservation_bound(brt::checkpoint_bound_inputs(c));
    CHECK(fx.kind == K::Exact);
    CHECK_EQ(fx.bytes, 12 * slot);
    const brt::PinFigure exact = brt::capture_checkpoint_pins(c);
    REQUIRE(exact.known);
    CHECK_EQ(exact.bytes, fx.bytes);
    /* No store (the prefix cache off, no state to snapshot, a count of 0): an exact 0 both ways. */
    for (int k = 0; k < 3; ++k) {
        c = base;
        if (k == 0) c.prefix_cache = false;
        if (k == 1) c.checkpoint_slot = 0;
        if (k == 2) c.checkpoint_slots_given = 0;
        c.checkpoint_store = 0;
        c.uncharged_pins = 0;
        const brt::CheckpointBound z = brt::checkpoint_reservation_bound(brt::checkpoint_bound_inputs(c));
        CHECK(z.kind == K::Exact);
        CHECK_EQ(z.bytes, std::int64_t{0});
        CHECK(brt::capture_checkpoint_pins(c).known);
    }
}

TEST(checkpoint_bound_b5cb_dense_auto_store_is_bounded_and_its_ram_sum_still_fits) {
    using K = brt::CheckpointBoundKind;
    /* plan-report-b5cb-dense.json (job b5cb, qwen27-preview.yaml, one card on pci-bus:3, an
     * estimate captured on d1b270faa): physical RAM, Available, the planning cap, and the host
     * charges the admission made. The fixture records no slot, so every slot is taken up to the
     * last whose bound still fits the RAM sum. That sum (pins, misc and floor against Available)
     * and the pin cap are all this case checks, by hand: the fixture records no commit reading,
     * and the ledger also charges the bound to commit and the job object (cross14 P1-2). The
     * admission itself, through to_request, the link and the ledger, is link_l2 below. */
    const std::int64_t total = 134780424192, avail = 103227105280, proc_cap = 103797807513;
    const std::int64_t pinned = 730985992, misc = 8 * GiB, host_floor = 6 * GiB;
    REQUIRE_EQ(pinned + misc + host_floor, std::int64_t{15763371528});   /* the fixture's required_available */
    /* The store is auto (Config's default; the profile names no count) and the prefix cache on; no
     * prefix tier (so no handoff pool), an estimate (so no KL buffer), one card, no PPC job, and the
     * fit changed nothing. */
    REQUIRE_EQ(rad::Config{}.checkpoint_slots, std::int64_t{-1});
    REQUIRE(rad::Config{}.prefix_cache);
    const std::int64_t share = total / 8;
    REQUIRE_EQ(share, std::int64_t{16847553024});
    const std::int64_t spare = avail - (pinned + misc + host_floor);
    REQUIRE_EQ(spare, std::int64_t{87463733752});
    const std::int64_t last = spare / 8;   /* past the share, the bound is the eight-slot floor */
    REQUIRE_EQ(last * 8, spare);
    REQUIRE(last > share / 8);
    const std::unique_ptr<rad::CheckpointPolicy> pol = rad::make_checkpoint_policy("geometric", 1024);
    for (const std::int64_t slot : {std::int64_t{1}, std::int64_t{4096}, 64 * MiB, 600 * MiB, 1 * GiB, share / 8 - 1,
                                    share / 8, share / 8 + 1, 4 * GiB, last - 1, last}) {
        const brt::PlanCapture c = auto_store_capture(slot, total);
        CHECK(!brt::capture_checkpoint_pins(c).known);   /* the report's pin-not-recorded stands */
        const brt::CheckpointBound b = brt::checkpoint_reservation_bound(brt::checkpoint_bound_inputs(c));
        REQUIRE(b.kind == K::UpperBound);
        if (slot <= share / 8) CHECK(b.bytes <= share);
        else CHECK_EQ(b.bytes, 8 * slot);
        CHECK(pinned + b.bytes + misc + host_floor <= avail);   /* the RAM sum fits with the bound charged */
        CHECK(pinned + b.bytes <= proc_cap);
        /* The engine's sizing with b5cb's 5 sequences and 32768 tokens, a synthetic interval and all
         * room: never more than the bound. */
        const rad::CheckpointSlots s = rad::checkpoint_slots_auto(*pol, 5, 32768, 1024, slot, share, INT64_MAX);
        CHECK(s.slots <= b.cap_slots);
    }
    /* pins13's arithmetic, at the slot where the bound is the share itself. */
    const brt::CheckpointBound at = brt::checkpoint_reservation_bound(
        brt::checkpoint_bound_inputs(auto_store_capture(share / 8, total)));
    CHECK_EQ(at.bytes, share);
    CHECK_EQ(pinned + at.bytes, std::int64_t{17578539016});
    CHECK_EQ(pinned + at.bytes + misc + host_floor, std::int64_t{32610924552});
    CHECK_EQ(avail - (pinned + at.bytes + misc + host_floor), std::int64_t{70616180728});
    /* One byte of slot past the last: the bound no longer fits, and it is still a bound, not a
     * licence. */
    const brt::CheckpointBound past = brt::checkpoint_reservation_bound(
        brt::checkpoint_bound_inputs(auto_store_capture(last + 1, total)));
    REQUIRE(past.kind == K::UpperBound);
    CHECK(pinned + past.bytes + misc + host_floor > avail);
    CHECK_EQ(pinned + past.bytes + misc + host_floor - avail, std::int64_t{8});
    /* Unread RAM, a changed fit or a handoff pool would make b5cb unknown again. */
    brt::PlanCapture c = auto_store_capture(600 * MiB, total);
    c.last.ram_total = -1;
    CHECK(brt::checkpoint_reservation_bound(brt::checkpoint_bound_inputs(c)).kind == K::Unknown);
}

/* ---- BRT W2 G1: the link from the bound to a grant (plan_capture.h tag_checkpoint_bound;
 * cross14.md section 4, L1 and L2). The bound reaches a request only through the link, computed
 * again from the capture's own facts, for one rank with the automatic in-RAM store and exactly
 * checkpoint_pins missing; every other case returns no request. The b5cb dense estimate is then
 * driven through to_request, the link and the ledger on the capacity its last host admission read,
 * with a commit and a job-object reading. Synthetic figures; nothing here reads the machine, a
 * clock or a device, and no caller outside these tests feeds the link. */

/* auto_store_capture as the final host admission left it: taken from the plans, inside its
 * reading interval. */
brt::PlanCapture link_capture(std::int64_t slot, std::int64_t total) {
    brt::PlanCapture c = auto_store_capture(slot, total);
    c.last.stage = brt::VerdictStage::FromThePlans;
    c.last.misc = rad::kHostMiscAllowance;   /* dense, no prefix tier */
    c.from_unix_ms = 1797282338020;
    c.to_unix_ms = 1797282338031;
    return c;
}

/* The PlanInputs made from that capture over `f`: its checkpoint figure (unknown under auto) and
 * its arenas, as producer_report sets them. Borrows `f`. */
brt::PlanInputs link_inputs(const ppc::PlanFigures& f, const brt::PlanCapture& c, std::int64_t staging = 0) {
    brt::PlanInputs in = inputs(f, staging);
    in.checkpoint_pins = brt::capture_checkpoint_pins(c);
    in.activation_pins = {true, c.host_arenas};
    return in;
}

/* A request printed whole: two equal prints are equal requests. */
std::string request_print(const brt::Request& r) {
    std::string s = r.what + (r.pins_lower_bound ? " lower-bound" : " complete");
    for (const auto& u : r.pins_unrecorded) s += " unrecorded:" + u;
    for (const auto& n : r.ranks)
        s += " R" + std::to_string(n.rank) + ":" + std::to_string(n.card) + ":" + std::to_string(n.pinned) + ":" +
             std::to_string(n.pageable) + ":" + std::to_string(n.misc) + ":" + std::to_string(n.vram_committed) +
             (n.vram_committed_known ? ":k:" : ":u:") + std::to_string(n.vram_reserved) + ":" +
             std::to_string(n.vram_pools) + (n.vram_pools_known ? ":k:" : ":u:") +
             std::to_string(n.checkpoint_pin_bound);
    for (const auto& x : r.sections)
        s += " X" + x.key + ":" + std::to_string(x.bytes) + (x.pinned ? ":p:" : ":q:") +
             std::to_string(static_cast<int>(x.origin));
    return s;
}

/* What a refused link returns: no request at all. */
bool no_request(const brt::Request& r) {
    return r.what.empty() && r.ranks.empty() && r.sections.empty() && !r.pins_lower_bound &&
           r.pins_unrecorded.empty();
}

TEST(link_l1_tags_the_auto_ram_rank_with_three_changes_from_the_captures_own_facts) {
    using K = brt::CheckpointBoundKind;
    const std::int64_t slot = 600 * MiB, total = 134780424192;
    const brt::PlanCapture c = link_capture(slot, total);
    const auto f = dense();
    const brt::PlanInputs in = link_inputs(f, c);
    REQUIRE(!in.checkpoint_pins.known);
    /* The request as the dry plan builds it: a lower bound for the store alone. */
    brt::DryPlan built;
    REQUIRE(brt::to_request(in, &built));
    REQUIRE(built.request.pins_lower_bound);
    REQUIRE(built.request.pins_unrecorded == std::vector<std::string>{"checkpoint_pins"});
    REQUIRE(built.request.ranks.size() == std::size_t{1});
    const std::string original = request_print(built.request);

    const brt::CheckpointBoundTag t = brt::tag_checkpoint_bound(c, in, brt::LinkKvStream::Absent);
    REQUIRE(t.ok);
    CHECK(t.why.empty());
    CHECK(t.text.empty());
    CHECK(t.bound.kind == K::UpperBound);
    CHECK_EQ(t.bound.cap_slots, std::int64_t{26});
    CHECK_EQ(t.bound.bytes, 26 * slot);
    /* Exactly three changes: the tag, the name out of the unrecorded list, the flag down. The store
     * is not added to the ordinary pins. */
    brt::Request want = built.request;
    want.ranks[0].checkpoint_pin_bound = 26 * slot;
    want.pins_unrecorded.clear();
    want.pins_lower_bound = false;
    CHECK_EQ(request_print(t.request), request_print(want));
    CHECK_EQ(t.request.ranks[0].pinned, built.request.ranks[0].pinned);
    /* Nothing the caller holds changed, and the same facts give the same request. */
    CHECK_EQ(request_print(built.request), original);
    CHECK(!brt::capture_checkpoint_pins(c).known);
    CHECK(!in.checkpoint_pins.known);
    CHECK_EQ(request_print(brt::tag_checkpoint_bound(c, in, brt::LinkKvStream::Absent).request),
             request_print(t.request));
    /* No want is taken from anyone: a caller's ceiling would tighten the bound to 5 slots, but the
     * link computes its own from the capture, which records none. */
    CHECK_EQ(brt::checkpoint_reservation_bound(brt::checkpoint_bound_inputs(c, 5)).cap_slots, std::int64_t{5});
    CHECK_EQ(t.bound.cap_slots, std::int64_t{26});

    /* The ledger refuses the untagged request as incomplete and grants the tagged one, the bound
     * held in full as the line's tagged pin. */
    Fixture s;
    const auto snap = snapshot(100 * GiB, s.ledger.epoch());
    const brt::Admission lb = s.ledger.reserve(1, built.request, snap, 0);
    CHECK(!lb.ok);
    CHECK_EQ(lb.code, std::string("incomplete-request"));
    const brt::Admission g = s.ledger.reserve(1, t.request, snap, 0);
    REQUIRE(g.ok);
    CHECK_EQ(s.ledger.totals().held[0], built.request.ranks[0].pinned + 26 * slot);
    const brt::View v = s.ledger.view();
    REQUIRE(v.reservations.size() == std::size_t{1});
    REQUIRE(v.reservations[0].lines.size() == std::size_t{1});
    CHECK_EQ(v.reservations[0].lines[0].checkpoint_bound, 26 * slot);
    CHECK_EQ(v.reservations[0].lines[0].checkpoint_bound_granted, 26 * slot);

    /* P2-3: the live count is capped at bytes / slot_live, never at cap_slots. cross14's example: a
     * 600 MiB planned slot on a 24 GiB machine (a 3 GiB share) bounds the store at eight slots,
     * 5,033,164,800 bytes; a 700 MiB live slot may open six, where eight would pass the bound. */
    const brt::PlanCapture small = link_capture(slot, 24 * GiB);
    const brt::CheckpointBoundTag e =
        brt::tag_checkpoint_bound(small, link_inputs(f, small), brt::LinkKvStream::Absent);
    REQUIRE(e.ok);
    CHECK_EQ(e.bound.bytes, std::int64_t{5033164800});
    CHECK_EQ(e.bound.cap_slots, std::int64_t{8});
    const std::int64_t live = 700 * MiB;
    CHECK_EQ(brt::checkpoint_live_slot_cap(e.bound.bytes, live), std::int64_t{6});
    CHECK(6 * live <= e.bound.bytes);
    CHECK_EQ(e.bound.cap_slots * live - e.bound.bytes, std::int64_t{838860800});
    CHECK_EQ(brt::checkpoint_live_slot_cap(e.bound.bytes, slot), e.bound.cap_slots);   /* the same slot */
    CHECK_EQ(brt::checkpoint_live_slot_cap(e.bound.bytes, 0), std::int64_t{-1});
    CHECK_EQ(brt::checkpoint_live_slot_cap(-1, live), std::int64_t{-1});
    CHECK_EQ(brt::checkpoint_live_slot_cap(0, live), std::int64_t{0});
}

TEST(link_l1_every_other_case_returns_no_request_and_changes_nothing) {
    using KV = brt::LinkKvStream;
    const std::int64_t slot = 600 * MiB, total = 134780424192;
    const brt::PlanCapture base = link_capture(slot, total);
    const auto f = dense();
    const brt::PlanInputs good = link_inputs(f, base);
    const brt::CheckpointBoundTag first = brt::tag_checkpoint_bound(base, good, KV::Absent);
    REQUIRE(first.ok);
    const auto refused = [](const brt::CheckpointBoundTag& t, const char* why) {
        return !t.ok && no_request(t.request) && t.why == why;
    };
    const auto tag = [](const brt::PlanCapture& c, const brt::PlanInputs& in) {
        return brt::tag_checkpoint_bound(c, in, KV::Absent);
    };
    /* The KV-stream fact must be stated: unknown (the default, or no value of the enum) and a
     * streamed group both refuse. */
    CHECK(refused(brt::tag_checkpoint_bound(base, good, KV{}), "kv-stream-unknown"));
    CHECK(refused(brt::tag_checkpoint_bound(base, good, static_cast<KV>(7)), "kv-stream-unknown"));
    CHECK(refused(brt::tag_checkpoint_bound(base, good, KV::Present), "kv-stream"));
    /* An explicit absence never overrides an unmeasured or streamed mirror. */
    auto streamed = base;
    streamed.kv_stream_possible = true;
    CHECK(refused(tag(streamed, good), "kv-stream"));
    auto absent_reading = base;
    absent_reading.pins_read = false;
    CHECK(refused(tag(absent_reading, good), "kv-stream-unknown"));
    auto mirror = good;
    mirror.kv_mirror = brt::KvMirror::Unrecorded;
    CHECK(refused(tag(base, mirror), "kv-stream"));
    /* Stale readings: the last admission not taken or not the one from the plans, the interval not
     * known or out of order. */
    brt::PlanCapture c = base;
    c.last.taken = false;
    CHECK(refused(tag(c, good), "stale-reading"));
    c = base;
    c.last.stage = brt::VerdictStage::BeforeThePools;
    CHECK(refused(tag(c, good), "stale-reading"));
    c = base;
    c.from_unix_ms = -1;
    CHECK(refused(tag(c, good), "stale-reading"));
    c = base;
    c.to_unix_ms = c.from_unix_ms - 1;
    CHECK(refused(tag(c, good), "stale-reading"));
    /* The bound unknown, for each of its own reasons: partial or inconsistent facts, a changed fit,
     * a PPC rank, an unmeasured slot, unread RAM, another late pin, a disk store. */
    const auto unknown_for = [&](const brt::PlanCapture& k, const char* reason) {
        const brt::CheckpointBoundTag t = tag(k, good);
        return refused(t, "bound-unknown") && t.bound.why == reason;
    };
    c = base;
    c.checkpoint_facts_read = false;
    CHECK(unknown_for(c, "not-read"));
    c = base;
    c.uncharged_pins += 256 * MiB;
    CHECK(unknown_for(c, "inconsistent"));
    c = base;
    c.fit = {true, 5, 1, 32768, 32768, false, false};
    CHECK(unknown_for(c, "settings-changed"));
    c = base;
    c.ppc_job = true;
    CHECK(unknown_for(c, "not-one-process-one-card"));
    c = base;
    c.checkpoint_probed = 0;
    CHECK(unknown_for(c, "slot-not-measured"));
    c = base;
    c.last.ram_total = -1;
    CHECK(unknown_for(c, "ram-total-unread"));
    c = base;
    c.handoff_pins = 256 * MiB;
    c.uncharged_pins += 256 * MiB;
    CHECK(unknown_for(c, "other-late-pins"));
    c = base;
    c.checkpoint_on_disk = true;
    CHECK(unknown_for(c, "disk-store"));
    /* An exact store is never tagged: a count given in RAM (its figure known, already in the pins)
     * or no store at all. */
    c = base;
    c.checkpoint_slots_given = 12;
    c.checkpoint_store = 12 * slot;
    c.uncharged_pins = c.checkpoint_store;
    c.checkpoint_store_fixed = true;
    REQUIRE(brt::capture_checkpoint_pins(c).known);
    CHECK(refused(tag(c, link_inputs(f, c)), "not-auto-ram"));
    c = base;
    c.prefix_cache = false;
    c.checkpoint_store = 0;
    c.uncharged_pins = 0;
    CHECK(refused(tag(c, link_inputs(f, c)), "not-auto-ram"));
    /* Double charge: the caller's checkpoint figure known (a bound handed in as a figure), or the
     * capture's (a planned automatic store taken as fixed). */
    brt::PlanInputs in = good;
    in.checkpoint_pins = {true, 26 * slot};
    CHECK(refused(tag(base, in), "double-charge"));
    c = base;
    c.checkpoint_store_fixed = true;
    REQUIRE(brt::capture_checkpoint_pins(c).known);
    CHECK(refused(tag(c, good), "double-charge"));
    /* The arenas are not the capture's; another pin missing; no figures to build a request from. */
    in = good;
    in.activation_pins = {true, 4096};
    CHECK(refused(tag(base, in), "inconsistent"));
    in = good;
    in.activation_pins = {};
    CHECK(refused(tag(base, in), "not-only-checkpoint-missing"));
    in = good;
    in.figures = nullptr;
    const brt::CheckpointBoundTag nf = tag(base, in);
    CHECK(refused(nf, "request-refused"));
    CHECK(has(nf.text, "no-figures"));
    /* Two ranks; a rank whose committed VRAM is not recorded; pins that pass int64 with the bound. */
    ppc::PlanFigures two = dense();
    ppc::RankFigures second = two.ranks[0];
    second.rank = 1;
    second.bdf = "0000:09:00.0";
    two.ranks.push_back(second);
    CHECK(refused(tag(base, link_inputs(two, base)), "not-single-rank"));
    ppc::PlanFigures unrecorded = dense();
    unrecorded.ranks[0].weights_pool_bytes = 0;
    unrecorded.ranks[0].kv_budget_bytes = 0;
    unrecorded.ranks[0].arena_and_scratch_bytes = 0;
    CHECK(refused(tag(base, link_inputs(unrecorded, base)), "other-missing"));
    c = base;
    c.last.pins_new = INT64_MAX - 26 * slot + 1;
    CHECK(refused(tag(c, link_inputs(f, c, c.last.pins_new)), "overflow"));
    --c.last.pins_new;
    CHECK(tag(c, link_inputs(f, c, c.last.pins_new)).ok);   /* the last that fits */
    /* None of it touched the capture or the inputs: the first answer stands. */
    CHECK_EQ(request_print(tag(base, good).request), request_print(first.request));
}

TEST(link_matches_the_final_charges_before_the_candidate_regroups_them) {
    auto c = link_capture(600 * MiB, 128 * GiB);
    c.host_arenas = 4096;
    c.uncharged_pins += c.host_arenas;
    auto f = moe_spill();
    f.prefix_tier = 2 * GiB;
    auto in = link_inputs(f, c, 256 * MiB);
    in.store.front().bytes = 21 * GiB;   /* 20 GiB payload, 21 allocated, 24 budgeted */
    in.relay_scratch = 64 * MiB;
    c.last.pins_new = 9 * GiB + 256 * MiB;
    c.last.ram_store = 21 * GiB;
    c.last.relay_scratch = 64 * MiB;
    c.last.misc = rad::kHostMiscAllowance + 2 * GiB;
    const auto tag = [&](const brt::PlanCapture& cap) {
        return brt::tag_checkpoint_bound(cap, in, brt::LinkKvStream::Absent);
    };
    const auto good = tag(c);
    REQUIRE(good.ok);
    REQUIRE(good.request.ranks.size() == std::size_t{1});
    const auto& rank = good.request.ranks.front();
    CHECK_EQ(rank.pinned, c.last.pins_new + f.prefix_tier + c.host_arenas);
    CHECK_EQ(rank.pageable, f.ram_store + in.relay_scratch);
    CHECK_EQ(rank.misc, rad::kHostMiscAllowance);
    const auto mismatch = [&](const brt::PlanCapture& cap) {
        const auto bad = tag(cap);
        return !bad.ok && bad.why == "inconsistent" && no_request(bad.request);
    };
    auto other = c;
    --other.last.ram_store;   /* still covered by the larger budget */
    CHECK(mismatch(other));
    ++other.last.relay_scratch;   /* same pageable total, different components */
    CHECK(mismatch(other));
    other = c;
    ++other.last.relay_scratch;
    CHECK(mismatch(other));
    other = c;
    --other.last.misc;
    CHECK(mismatch(other));
    ++other.last.pins_new;   /* same total RAM, different pins */
    CHECK(mismatch(other));
    other = c;
    other.last.misc = INT64_MIN;
    CHECK(mismatch(other));
    other = c;
    other.last.pins_new = INT64_MIN;
    CHECK(mismatch(other));
}

/* plan-report-b5cb-dense.json's figures, as the engine records them: the one card on pci-bus:3, no
 * expert, a 645,922,816-byte host pool, and its device budgets. */
ppc::PlanFigures b5cb_dense() {
    ppc::PlanFigures f;
    f.shape = "one";
    f.world = 1;
    f.admitted = true;
    f.pins = 645922816;
    f.proc_cap = 103797807513;
    f.avail = 103227105280;
    ppc::RankFigures r;
    r.rank = 0;
    r.planned = true;
    r.pool_budget = 645922816;
    r.bdf = "0000:03:00.0";
    r.weights_pool_bytes = 18038652928;
    r.kv_budget_bytes = 12552503296;
    r.arena_and_scratch_bytes = 993275904;
    r.batch_and_tier_staging_bytes = 72422408;
    f.ranks.push_back(r);
    return f;
}

/* b5cb's capture with the automatic store at `slot`, and the last host admission's own readings:
 * physical RAM, Available, the pin budget its cap came from (107,019,032,985 bytes on one visible
 * card) and a commit reading the fixture does not record (`commit`; -1 not read). */
brt::PlanCapture b5cb_capture(std::int64_t slot, std::int64_t commit) {
    brt::PlanCapture c = link_capture(slot, 134780424192);
    brt::HostReading& h = c.last;
    h.avail = 103227105280;
    h.commit_avail = commit;
    h.pins.visible = h.pins.selected = 1;
    h.pins.shared_budget = hb::Bytes::known(107019032985);
    h.pin_cap = 103797807513;
    h.pins_new = 730985992;
    h.misc = 8 * GiB;
    h.floor = 6 * GiB;
    h.ok = true;
    return c;
}

TEST(link_l2_b5cb_dense_through_to_request_the_link_and_the_ledger_at_its_ram_commit_and_job_edges) {
    const std::int64_t total = 134780424192, avail = 103227105280, staging = 85063176;
    const std::int64_t pinned = 730985992, misc = 8 * GiB, host_floor = 6 * GiB;
    const std::int64_t share = total / 8, spare = avail - (pinned + misc + host_floor), last = spare / 8;
    const std::int64_t pools = std::int64_t{18038652928} + std::int64_t{12552503296};
    REQUIRE_EQ(last * 8, spare);
    const auto f = b5cb_dense();
    const brt::PlanInputs in = link_inputs(f, b5cb_capture(share / 8, 200 * GiB), staging);
    const auto with_card = [](brt::Capacity k) {
        k.cards = {{3, hb::Bytes::known(32 * GiB)}};
        return k;
    };
    /* The tagged request and its untagged comparator (the same bytes as a known exact figure, so in
     * the ordinary pins), each planned on a fresh ledger on `k`. */
    const auto plan_both = [&](const brt::Request& tagged, std::int64_t bound, brt::Capacity k) {
        brt::Ledger g, x;
        g.open(1);
        x.open(1);
        k.epoch = g.epoch();
        brt::PlanInputs ei = in;
        ei.checkpoint_pins = {true, bound};
        brt::DryPlan e;
        CHECK(brt::to_request(ei, &e));
        CHECK(!e.request.pins_lower_bound);
        return std::make_pair(g.plan(1, tagged, k), x.plan(1, e.request, k));
    };

    /* The dry plan: the fixture's pin charge, the store not recorded, so the grant is refused. */
    {
        brt::Ledger l;
        l.open(1);
        const brt::Capacity at = brt::admission_capacity(b5cb_capture(share / 8, 200 * GiB).last, l.epoch());
        const brt::DryPlan p = brt::dry_plan(l, 1, in, at);
        REQUIRE(p.ok);
        CHECK(p.request.pins_lower_bound);
        CHECK(lists(p, "checkpoint_pins", "pin-not-recorded"));
        REQUIRE(p.request.ranks.size() == std::size_t{1});
        CHECK_EQ(p.request.ranks[0].pinned, pinned);   /* host.charges.pinned */
        CHECK_EQ(p.request.ranks[0].misc, misc);
        CHECK_EQ(p.request.ranks[0].vram_pools, pools);
        CHECK_EQ(l.reserve(1, p.request, with_card(at), p.generation).code, std::string("incomplete-request"));
    }

    /* RAM: the bound at a small slot, at the share, at the last slot whose eight-slot floor still
     * fits, and one byte of slot past it. The tagged request decides as its comparator does, and
     * the grant holds the bound as the line's tagged pin. */
    for (const std::int64_t slot : {600 * MiB, share / 8, last, last + 1}) {
        const brt::PlanCapture c = b5cb_capture(slot, 200 * GiB);
        const brt::CheckpointBoundTag t = brt::tag_checkpoint_bound(c, in, brt::LinkKvStream::Absent);
        REQUIRE(t.ok);
        const std::int64_t bound = t.bound.bytes;
        CHECK_EQ(bound, slot <= share / 8 ? t.bound.cap_slots * slot : 8 * slot);
        const auto [tagged, exact] = plan_both(t.request, bound, brt::admission_capacity(c.last, 0));
        CHECK_EQ(tagged.ok, exact.ok);
        CHECK_EQ(tagged.code, exact.code);
        const bool fits = pinned + bound + misc + host_floor <= avail;
        CHECK_EQ(fits, slot <= last);
        CHECK_EQ(tagged.ok, fits);
        if (!fits) CHECK_EQ(tagged.code, std::string("host-floor"));
        brt::Ledger g;
        g.open(1);
        const brt::Admission granted =
            g.reserve(1, t.request, with_card(brt::admission_capacity(c.last, g.epoch())), 0);
        CHECK_EQ(granted.ok, fits);
        if (fits) {
            CHECK_EQ(g.totals().held[0], pinned + bound);
            CHECK_EQ(g.view().reservations[0].lines[0].checkpoint_bound, bound);
        } else {
            CHECK_EQ(granted.code, std::string("host-floor"));
            CHECK(g.view().reservations.empty());
        }
    }

    /* Commit, at the share: the bound is charged beside misc against what the system can still
     * commit, to the byte, and a commit reading not taken refuses. */
    const brt::PlanCapture at_share = b5cb_capture(share / 8, 200 * GiB);
    const brt::CheckpointBoundTag t = brt::tag_checkpoint_bound(at_share, in, brt::LinkKvStream::Absent);
    REQUIRE(t.ok);
    REQUIRE_EQ(t.bound.bytes, share);
    const std::int64_t commit_need = misc + pinned + share;
    REQUIRE_EQ(commit_need, std::int64_t{26168473608});
    /* audit17 P2: one missing staging byte would turn this commit refusal into a grant. */
    auto short_in = in;
    --short_in.staging_pins;
    const auto bad = brt::tag_checkpoint_bound(at_share, short_in, brt::LinkKvStream::Absent);
    CHECK(!bad.ok && bad.why == "inconsistent" && no_request(bad.request));
    REQUIRE(t.request.ranks.size() == std::size_t{1});
    CHECK_EQ(t.request.ranks.front().pinned, at_share.last.pins_new);
    for (const auto room : {commit_need - 1, commit_need}) {
        brt::Ledger ledger;
        ledger.open(1);
        const auto cap = with_card(brt::admission_capacity(b5cb_capture(share / 8, room).last, ledger.epoch()));
        const auto grant = ledger.reserve(1, t.request, cap, 0);
        CHECK_EQ(grant.ok, room == commit_need);
        if (room < commit_need) {
            CHECK_EQ(grant.code, std::string("commit"));
            CHECK(ledger.view().reservations.empty());
        }
    }
    for (const std::int64_t commit : {commit_need, commit_need - 1, std::int64_t{-1}}) {
        const brt::PlanCapture c = b5cb_capture(share / 8, commit);
        const auto [tagged, exact] = plan_both(t.request, share, brt::admission_capacity(c.last, 0));
        CHECK_EQ(tagged.ok, exact.ok);
        CHECK_EQ(tagged.code, exact.code);
        CHECK_EQ(tagged.ok, commit == commit_need);
        if (commit != commit_need) CHECK_EQ(tagged.code, std::string("commit"));
    }

    /* The job object, at the share: the bound is charged beside this process's private commit and
     * its card pools (hipMalloc memory), to the byte; virtual-memory pools are not charged; a private
     * commit not read under a job limit refuses. */
    const std::int64_t proc = 2 * GiB, job_need = proc + pools + pinned + share;
    REQUIRE_EQ(job_need, std::int64_t{50317178888});
    const auto job_cap = [&](std::int64_t job, std::int64_t process, brt::PoolBacking backing) {
        brt::Capacity k = brt::admission_capacity(at_share.last, 0);
        k.machine.job_object = hb::Bytes::known(job);
        k.machine.process_commit = process;
        k.pool_backing = backing;
        return k;
    };
    for (const std::int64_t job : {job_need, job_need - 1}) {
        const auto [tagged, exact] = plan_both(t.request, share, job_cap(job, proc, brt::PoolBacking::HipMalloc));
        CHECK_EQ(tagged.ok, exact.ok);
        CHECK_EQ(tagged.code, exact.code);
        CHECK_EQ(tagged.ok, job == job_need);
        if (job != job_need) CHECK_EQ(tagged.code, std::string("job-object"));
    }
    for (const std::int64_t job : {job_need - pools, job_need - pools - 1}) {
        const auto [tagged, exact] = plan_both(t.request, share, job_cap(job, proc, brt::PoolBacking::VirtualMemory));
        CHECK_EQ(tagged.ok, exact.ok);
        CHECK_EQ(tagged.ok, job == job_need - pools);
    }
    const auto [unread, unread_exact] = plan_both(t.request, share, job_cap(job_need, -1, brt::PoolBacking::HipMalloc));
    CHECK(!unread.ok);
    CHECK_EQ(unread.code, std::string("job-object"));
    CHECK_EQ(unread_exact.code, unread.code);
}

#if defined(_WIN32)
TEST(producer_t3_candidate_takes_no_checkpoint_slot_as_its_complete_pins) {
    /* The admitted estimate, with an auto checkpoint store of a 600 MiB slot on the card. */
    Producer p;
    p.cap.checkpoint_slot = 600 * MiB;
    p.cap.checkpoint_store = 8 * 600 * MiB;
    p.cap.checkpoint_store_fixed = false;
    p.cap.uncharged_pins = p.cap.checkpoint_store;
    REQUIRE(p.admit(brt::VerdictStage::BeforeThePools, 90 * GiB, p.expert_store()));
    p.planned();
    p.admitted = p.admit(brt::VerdictStage::FromThePlans, 90 * GiB, p.plan.ram_bytes);
    REQUIRE(p.admitted);
    p.write(RAD_E_CANCELLED);
    const Json j = read_report(p.report());
    REQUIRE(j.at("candidate").is_object());
    /* The candidate says its checkpoint pins are unknown (its pin charge a lower bound), and the
     * engine's own block says the admission did not charge them. */
    CHECK(unknown_has(j, "candidate.checkpoint_pins", "pin-not-recorded"));
    CHECK(!unknown_has(j, "candidate.activation_pins", "pin-not-recorded"));
    CHECK(j.at("host").at("pins_lower_bound") == true);
    /* Even a fixed count is not proved here: the busy-card fit lowered the sequences after it. */
    Producer f = p;
    f.cap.checkpoint_store_fixed = true;
    CHECK(unknown_has(read_report(f.report()), "candidate.checkpoint_pins", "pin-not-recorded"));
    /* No late pins at all: a known zero, nothing listed. */
    Producer z = p;
    z.cap.checkpoint_slot = 0;
    z.cap.checkpoint_store = 0;
    z.cap.uncharged_pins = 0;
    const Json k = read_report(z.report());
    CHECK(!unknown_has(k, "candidate.checkpoint_pins", "pin-not-recorded"));
    CHECK(k.at("host").at("pins_lower_bound") == false);
}

TEST(producer_t3_snapshot_card_is_this_ranks_own_card) {
    /* Rank 0 of a PPC TP2 job: its own 32 GiB card, recorded before the fold to the 16 GiB card. */
    Producer p;
    brt::CardReading& card = p.cap.cards.front();
    card.integrated = false;
    brt::record_card_budget(card, 32 * GiB, false);
    REQUIRE(p.admit(brt::VerdictStage::BeforeThePools, 90 * GiB, p.expert_store()));
    p.planned();
    p.admitted = p.admit(brt::VerdictStage::FromThePlans, 90 * GiB, p.plan.ram_bytes);
    REQUIRE(p.admitted);
    p.write(RAD_E_CANCELLED);
    const Json j = read_report(p.report());
    const Json& c = j.at("snapshot").at("cards").at(0);
    CHECK(c.at("vram") == 32 * GiB);
    CHECK(c.at("id") == "pci-bus:3");
    CHECK(c.at("bdf") == "0000:03:00.0");
    CHECK(c.at("integrated") == false);
}

TEST(producer_t1_capture_never_carries_free_vram) {
    /* The admitted estimate on pci-bus:3, a 32 GiB card whose other processes' 2 GiB was read: the
     * report says its room is not read, and the candidate claims no room for the card. */
    Producer p;
    brt::record_card_budget(p.cap.cards.front(), 32 * GiB, false);
    REQUIRE(p.cap.cards.front().others_known);
    REQUIRE(p.admit(brt::VerdictStage::BeforeThePools, 90 * GiB, p.expert_store()));
    p.planned();
    p.admitted = p.admit(brt::VerdictStage::FromThePlans, 90 * GiB, p.plan.ram_bytes);
    REQUIRE(p.admitted);
    p.write(RAD_E_CANCELLED);
    const Json j = read_report(p.report());
    const Json& card = j.at("snapshot").at("cards").at(0);
    CHECK(card.at("other_processes") == 2 * GiB);
    CHECK(card.at("vram_free").is_null());
    /* The candidate lists the card once as unverified, for the same reason. */
    REQUIRE(j.at("candidate").is_object());
    CHECK(j.at("candidate").at("ok") == true);
    const Json unverified = Json::parse(R"([{"card":"pci-bus:3","reason":"vram-not-read"}])");
    CHECK(j.at("candidate").at("unverified_cards") == unverified);
    /* The unknown list names the snapshot's free VRAM once; the candidate's own
     * cards[pci-bus:3].vram_free is carried by unverified_cards, not repeated. */
    int free_rows = 0;
    for (const auto& u : j.at("unknown")) {
        const std::string field = u.at("field").get<std::string>();
        if (field.find("vram_free") != std::string::npos) ++free_rows;
        CHECK(field.find("cards[pci-bus:") == std::string::npos);
    }
    CHECK_EQ(free_rows, 1);
    CHECK(unknown_has(j, "snapshot.cards[0].vram_free", "vram-not-read"));
}

TEST(producer_g1_bound_facts_leave_the_plan_report_unchanged) {
    /* The admitted estimate with an auto store of a 600 MiB slot, captured without and with the
     * W2 G1 facts: the report is the same bytes, its checkpoint pins still unknown and its pin
     * charge still a lower bound. The facts feed the bound alone. */
    Producer p;
    p.cap.checkpoint_slot = 600 * MiB;
    p.cap.checkpoint_store = 8 * 600 * MiB;
    p.cap.checkpoint_store_fixed = false;
    p.cap.uncharged_pins = p.cap.checkpoint_store;
    p.cap.checkpoint_facts_read = false;   /* without the facts (the fixture now records them) */
    REQUIRE(p.admit(brt::VerdictStage::BeforeThePools, 90 * GiB, p.expert_store()));
    p.planned();
    p.admitted = p.admit(brt::VerdictStage::FromThePlans, 90 * GiB, p.plan.ram_bytes);
    REQUIRE(p.admitted);
    p.write(RAD_E_CANCELLED);
    Producer q = p;
    q.cap.checkpoint_facts_read = true;
    q.cap.checkpoint_slots_given = -1;
    q.cap.prefix_cache = true;
    q.cap.ranks = 1;
    q.cap.checkpoint_probed = 1;
    q.cap.handoff_pins = 0;
    q.cap.kl_pins = 0;
    const brt::PlanReport without = p.report(), with = q.report();
    REQUIRE(without.ok);
    REQUIRE(with.ok);
    CHECK_EQ(with.json, without.json);
    const Json j = read_report(with);
    CHECK(unknown_has(j, "candidate.checkpoint_pins", "pin-not-recorded"));
    CHECK(j.at("host").at("pins_lower_bound") == true);
    /* This estimate's fit lowered the sequences after the store was sized: the bound is unknown. */
    const brt::CheckpointBound b = brt::checkpoint_reservation_bound(brt::checkpoint_bound_inputs(q.cap));
    CHECK(b.kind == brt::CheckpointBoundKind::Unknown);
    CHECK_EQ(b.why, std::string("settings-changed"));
}
#endif  // _WIN32

/* ---- BRT W2 mirror15 (arena14 C1): the KV-stream host mirror is a state, never a size ---------
 *
 * Where KV streaming is possible configure_kv pins a host mirror no plan figure sizes. The plan
 * says so (kv_mirror_pins, pin-not-recorded), its pin charge is a lower bound and the grant is
 * refused (incomplete-request), with nothing changed; every other pin keeps its own figure, a
 * recorded 0 included, and a plan without KV streaming is exactly as before. */

/* The MoE spill with staging and relayout inputs, every pin outside the mirror recorded (the
 * checkpoint and arena figures a known 0, as inputs() records them), and the mirror as given. */
brt::PlanInputs mirror_inputs(const ppc::PlanFigures& f, brt::KvMirror m) {
    auto in = inputs(f, 512 * MiB, 2 * GiB);
    in.kv_mirror = m;
    return in;
}

TEST(mirror15_unrecorded_mirror_is_the_one_unknown_and_makes_the_pins_a_lower_bound) {
    Fixture s;
    const auto snap = snapshot(100 * GiB, s.ledger.epoch());
    for (const auto& f : {moe_spill(), dense()}) {
        const auto none = mirror_inputs(f, brt::KvMirror::NoStream);
        const auto unrec = mirror_inputs(f, brt::KvMirror::Unrecorded);
        /* Complete pins but the mirror: zero checkpoints and zero arenas, recorded. */
        REQUIRE(unrec.checkpoint_pins.known && unrec.checkpoint_pins.bytes == 0);
        REQUIRE(unrec.activation_pins.known && unrec.activation_pins.bytes == 0);
        const auto pn = brt::dry_plan(s.ledger, 1, none, snap);
        const auto pu = brt::dry_plan(s.ledger, 1, unrec, snap);
        REQUIRE(pn.ok);
        /* The control without KV streaming: complete, nothing about a mirror. */
        CHECK(!pn.pins_lower_bound && !pn.request.pins_lower_bound);
        CHECK(pn.request.pins_unrecorded.empty());
        CHECK(!lists(pn, "kv_mirror_pins", "pin-not-recorded"));
        CHECK(!brt::incomplete_request(pn.request, nullptr));
        /* Streaming possible: the mirror alone is listed, and the pins are a lower bound. */
        CHECK(pu.pins_lower_bound && pu.request.pins_lower_bound);
        CHECK(pu.request.pins_unrecorded == std::vector<std::string>({"kv_mirror_pins"}));
        CHECK(lists(pu, "kv_mirror_pins", "pin-not-recorded"));
        CHECK(!lists(pu, "checkpoint_pins", "pin-not-recorded"));
        CHECK(!lists(pu, "activation_pins", "pin-not-recorded"));
        CHECK_EQ(pu.unknowns.size(), pn.unknowns.size() + 1);
        std::string why;
        CHECK(brt::incomplete_request(pu.request, &why));
        CHECK(has(why, "kv_mirror_pins"));
        /* Nothing charged or inferred for it: the same lines and the same verdict as without. */
        CHECK(pu.ok == pn.ok);
        CHECK_EQ(pu.code, pn.code);
        CHECK_EQ(pu.process_pins, pn.process_pins);
        REQUIRE(pu.tiers.size() == pn.tiers.size());
        REQUIRE(pu.request.ranks.size() == pn.request.ranks.size());
        for (std::size_t i = 0; i < pu.tiers.size(); ++i) {
            CHECK_EQ(pu.tiers[i].pinned, pn.tiers[i].pinned);
            CHECK_EQ(pu.tiers[i].pageable, pn.tiers[i].pageable);
            CHECK_EQ(pu.tiers[i].misc, pn.tiers[i].misc);
            CHECK_EQ(pu.request.ranks[i].pinned, pn.request.ranks[i].pinned);
        }
        /* No reference has the mirror: the comparison is the control's. */
        const auto ref = brt::reference(unrec, snap);
        CHECK(brt::compare(ref, pu).agree == brt::compare(ref, pn).agree);
    }
    /* Recorded checkpoint and arena pins are charged as before beside it; only the mirror is unknown. */
    const auto f = moe_spill();
    auto rec = mirror_inputs(f, brt::KvMirror::Unrecorded);
    rec.checkpoint_pins = {true, 1 * GiB};
    rec.activation_pins = {true, 512 * MiB};
    const auto pr = brt::dry_plan(s.ledger, 1, rec, snap);
    const auto pc = brt::dry_plan(s.ledger, 1, mirror_inputs(f, brt::KvMirror::NoStream), snap);
    CHECK(pr.pins_lower_bound);
    CHECK_EQ(pr.process_pins, pc.process_pins + 1 * GiB + 512 * MiB);
    CHECK(pr.request.pins_unrecorded == std::vector<std::string>({"kv_mirror_pins"}));
    /* The existing unknowns stand beside it, in their order. */
    auto all = mirror_inputs(f, brt::KvMirror::Unrecorded);
    all.checkpoint_pins = {};
    all.activation_pins = {};
    const auto pa = brt::dry_plan(s.ledger, 1, all, snap);
    CHECK(lists(pa, "checkpoint_pins", "pin-not-recorded"));
    CHECK(lists(pa, "activation_pins", "pin-not-recorded"));
    CHECK(lists(pa, "kv_mirror_pins", "pin-not-recorded"));
    CHECK(pa.request.pins_unrecorded ==
          std::vector<std::string>({"checkpoint_pins", "activation_pins", "kv_mirror_pins"}));
    /* A state outside KvMirror is refused before the ledger is asked. */
    auto bad = mirror_inputs(f, static_cast<brt::KvMirror>(2));
    const auto pb = brt::dry_plan(s.ledger, 1, bad, snap);
    CHECK(!pb.ok);
    CHECK_EQ(pb.code, std::string("invalid"));
    CHECK(pb.request.ranks.empty());
}

TEST(mirror15_unrecorded_mirror_is_never_granted_and_the_refusal_changes_nothing) {
    Fixture s;
    const auto f = moe_spill();
    const auto p = brt::dry_plan(s.ledger, 1, mirror_inputs(f, brt::KvMirror::Unrecorded),
                                 snapshot(100 * GiB, s.ledger.epoch()));
    REQUIRE(p.ok);   /* the estimate decides on the pins it has */
    REQUIRE(p.pins_lower_bound);
    /* The grant: refused, the mirror named, nothing changed -- however much room there is. */
    for (const std::int64_t avail : {100 * GiB, 120 * GiB}) {
        const auto gen = s.ledger.generation();
        const auto ep = s.ledger.epoch();
        const brt::Totals t = s.ledger.totals();
        const auto g = s.ledger.reserve(1, p.request, snapshot(avail, s.ledger.epoch()), p.generation);
        CHECK(!g.ok && g.id == 0);
        CHECK_EQ(g.code, std::string("incomplete-request"));
        CHECK(g.pins_lower_bound);
        CHECK(g.vram_unrecorded.empty());
        CHECK(has(g.text, "kv_mirror_pins"));
        same_ledger(s.ledger, gen, ep, 0, t);
    }
    /* plan() on the raw request: decided, marked, nothing granted. */
    const auto gen = s.ledger.generation();
    const auto ep = s.ledger.epoch();
    const brt::Totals t = s.ledger.totals();
    const auto pl = s.ledger.plan(1, p.request, snapshot(100 * GiB, s.ledger.epoch()));
    CHECK(pl.ok && pl.id == 0 && pl.pins_lower_bound);
    same_ledger(s.ledger, gen, ep, 0, t);
    /* The control without KV streaming is granted on the same reading: the mirror alone refused. */
    const auto pn = brt::dry_plan(s.ledger, 1, mirror_inputs(f, brt::KvMirror::NoStream),
                                  snapshot(100 * GiB, s.ledger.epoch()));
    REQUIRE(pn.ok);
    const auto gn = s.ledger.reserve(1, pn.request, snapshot(100 * GiB, s.ledger.epoch()), pn.generation);
    CHECK(gn.ok && gn.id != 0);
    CHECK(!gn.pins_lower_bound);
}

TEST(mirror15_engine_view_carries_the_mirror_and_real_settings_say_when_streaming_is_possible) {
    Fixture s;
    rad::Config cfg = launched();
    /* Real rad::Config: --kv-resident off is no stream; on, or a probe that streamed, is possible. */
    CHECK(!brt::kv_streaming_possible(cfg));
    rad::Config resident = cfg;
    resident.kv_resident = 4096;
    CHECK(brt::kv_streaming_possible(resident));
    rad::Config probed = cfg;
    probed.kv_streams = true;
    CHECK(brt::kv_streaming_possible(probed));
    const rad::Config requested = cfg;
    rad::Plan plan;   /* dense */
    View v;
    v.requested = &requested;
    v.effective = &cfg;
    ViewRank r;
    r.rank = 0;
    r.planned = true;
    r.settings = &cfg;
    r.plan = &plan;
    r.bdf = "0000:03:00.0";
    v.ranks.push_back(r);
    v.checkpoint_pins = {true, 0};
    v.activation_pins = {true, 0};
    const auto en = brt::engine_inputs(v);
    REQUIRE(en.ok);
    CHECK(en.kv_mirror == brt::KvMirror::NoStream);   /* a view that says nothing has no stream */
    View vs = v;
    vs.kv_mirror = brt::KvMirror::Unrecorded;
    const auto es = brt::engine_inputs(vs);
    REQUIRE(es.ok);
    CHECK(es.kv_mirror == brt::KvMirror::Unrecorded);
    CHECK(es.view().kv_mirror == brt::KvMirror::Unrecorded);
    CHECK_EQ(es.unknowns.size(), en.unknowns.size());   /* the plan says it, once */
    const auto snap = snapshot(100 * GiB, s.ledger.epoch());
    const auto pn = brt::dry_plan(s.ledger, 1, en, snap);
    const auto ps = brt::dry_plan(s.ledger, 1, es, snap);
    CHECK(pn.ok == ps.ok);
    CHECK(!pn.pins_lower_bound);
    CHECK(ps.pins_lower_bound);
    CHECK(!lists(pn, "kv_mirror_pins", "pin-not-recorded"));
    CHECK(lists(ps, "kv_mirror_pins", "pin-not-recorded"));
    CHECK_EQ(ps.process_pins, pn.process_pins);
    View bad = v;
    bad.kv_mirror = static_cast<brt::KvMirror>(2);
    CHECK_EQ(brt::engine_inputs(bad).code, std::string("invalid"));
}

TEST(mirror15_capture_records_a_state_and_its_admission_as_a_lower_bound) {
    brt::PlanCapture c;
    CHECK(brt::capture_kv_mirror(c) == brt::KvMirror::Unrecorded);   /* the pins not read: not known */
    /* Every pin outside the mirror recorded, none at all: a known 0 checkpoint figure. */
    c.pins_read = true;
    c.uncharged_pins = 0;
    c.host_arenas = 0;
    c.checkpoint_store = 0;
    c.checkpoint_store_fixed = true;
    c.checkpoint_facts_read = true;   /* no prefix cache, one rank that measured its (empty) slot */
    c.ranks = 1;
    c.checkpoint_probed = 1;
    c.handoff_pins = 0;
    c.kl_pins = 0;
    const brt::SettingsFacts eff{};
    CHECK(brt::capture_kv_mirror(c) == brt::KvMirror::NoStream);
    CHECK(!brt::engine_verdict(c, true, "", "", eff, false).charges.pins_lower_bound);
    const brt::PinFigure ck = brt::capture_checkpoint_pins(c);
    CHECK(ck.known && ck.bytes == 0);
    brt::PlanCapture st = c;
    st.kv_stream_possible = true;
    CHECK(brt::capture_kv_mirror(st) == brt::KvMirror::Unrecorded);
    CHECK(brt::engine_verdict(st, true, "", "", eff, false).charges.pins_lower_bound);
    /* The checkpoint figure and the W2 G1 bound inputs are the mirror's neither. */
    const brt::PinFigure cs = brt::capture_checkpoint_pins(st);
    CHECK(cs.known && cs.bytes == 0);
    const auto b0 = brt::checkpoint_bound_inputs(c), b1 = brt::checkpoint_bound_inputs(st);
    CHECK(b0.mode == b1.mode && b0.consistent == b1.consistent && b0.other_late == b1.other_late);
    const brt::CheckpointBound k0 = brt::checkpoint_reservation_bound(b0);
    const brt::CheckpointBound k1 = brt::checkpoint_reservation_bound(b1);
    CHECK(k0.kind == brt::CheckpointBoundKind::Exact && k0.bytes == 0);
    CHECK(k1.kind == k0.kind && k1.bytes == k0.bytes);
}

TEST(mirror15_report_lists_the_mirror_and_refuses_complete_pins_beside_it) {
    /* The success fixture, its mirror said NoStream explicitly: the same report. */
    ReportScene n = success_scene();
    n.facts.kv_mirror = brt::KvMirror::NoStream;
    CHECK(read_report(n.report()) == Json::parse(kSuccessReport));
    /* KV streaming possible: the mirror listed for the host and the candidate, the pins a lower bound,
     * the candidate deciding as without it. */
    ReportScene s = success_scene();
    s.facts.kv_mirror = brt::KvMirror::Unrecorded;
    s.verdict.charges.pins_lower_bound = true;
    const Json j = read_report(s.report());
    CHECK(unknown_has(j, "host.kv_mirror_pins", "pin-not-recorded"));
    CHECK(unknown_has(j, "candidate.kv_mirror_pins", "pin-not-recorded"));
    CHECK(!unknown_has(j, "candidate.checkpoint_pins", "pin-not-recorded"));
    CHECK(j.at("host").at("pins_lower_bound") == true);
    CHECK(j.at("candidate").at("ok") == true);
    CHECK(j.at("host").at("charges") == Json::parse(kSuccessReport).at("host").at("charges"));
    /* The admission's pins said complete beside it: refused, nothing written. */
    ReportScene c = s;
    c.verdict.charges.pins_lower_bound = false;
    const auto rc = c.report();
    CHECK(!rc.ok);
    CHECK_EQ(rc.code, std::string("inconsistent"));
    CHECK(rc.json.empty());
    /* A refusal before the plans has no candidate: the host still lists the mirror. */
    ReportScene r = refusal_scene();
    r.facts.kv_mirror = brt::KvMirror::Unrecorded;
    r.verdict.charges.pins_lower_bound = true;
    const Json k = read_report(r.report());
    CHECK(k.at("candidate").is_null());
    CHECK(unknown_has(k, "host.kv_mirror_pins", "pin-not-recorded"));
    CHECK(k.at("host").at("pins_lower_bound") == true);
}

#if defined(_WIN32)
struct MirrorPlatform final : brt::Platform {
    bool claim_instance(std::string*) override { return true; }
    void release_instance() override {}
    bool freeze_process(const brt::Selection&, std::string*) override { return true; }
    void thaw_process() override {}
};

/* Reads snapshot()'s machine now, stamped with the capture it is asked for: no pins, no job, each
 * asked card with 31 GiB free. Counts its reads. */
struct MirrorSource final : brt::LiveSource {
    int reads = 0;
    bool read_machine(const brt::CaptureAsk& a, brt::LiveMachine* out, std::string*) override {
        ++reads;
        out->ticket = a.ticket;
        out->machine = snapshot(100 * GiB, a.ticket.epoch).machine;
        return true;
    }
    bool read_pins(const brt::CaptureAsk& a, brt::LivePins* out, std::string*) override {
        ++reads;
        out->ticket = a.ticket;
        out->engine = hb::Bytes::known(0);
        out->lib = hb::Bytes::known(0);
        return true;
    }
    bool read_job_room(const brt::CaptureAsk& a, brt::LiveJobRoom* out, std::string*) override {
        ++reads;
        out->ticket = a.ticket;
        out->room = hb::Bytes::unbounded();
        return true;
    }
    bool read_cards(const brt::CaptureAsk& a, brt::LiveCards* out, std::string*) override {
        ++reads;
        out->ticket = a.ticket;
        for (int card : a.cards) out->cards.push_back({card, hb::Bytes::known(31 * GiB)});
        return true;
    }
};

TEST(mirror15_live_admission_refuses_an_unrecorded_mirror_before_any_reading) {
    const auto f = moe_spill();
    brt::Ledger planner;
    planner.open(1);
    const auto pu = brt::dry_plan(planner, 1, mirror_inputs(f, brt::KvMirror::Unrecorded),
                                  snapshot(100 * GiB, planner.epoch()));
    const auto pn = brt::dry_plan(planner, 1, mirror_inputs(f, brt::KvMirror::NoStream),
                                  snapshot(100 * GiB, planner.epoch()));
    REQUIRE(pu.ok && pn.ok);
    MirrorPlatform plat;
    brt::Host h(plat);
    std::string why;
    REQUIRE(h.start(brt::parse_selector(nullptr), &why));
    const brt::SessionId a = h.open_session(&why);
    REQUIRE(a != 0);
    const auto before = h.view();
    MirrorSource src;
    const brt::LiveAdmission live = h.admit_live(a, pu.request, src);
    CHECK(!live.admission.ok && live.admission.id == 0);
    CHECK_EQ(live.admission.code, std::string("incomplete-request"));
    CHECK(has(live.admission.text, "kv_mirror_pins"));
    CHECK(!live.captured);
    CHECK_EQ(live.ticket.id, std::uint64_t{0});
    CHECK_EQ(src.reads, 0);   /* refused before any reading */
    const auto after = h.view();
    CHECK_EQ(after->generation, before->generation);
    CHECK_EQ(after->epoch, before->epoch);
    CHECK(after->reservations.empty());
    CHECK_EQ(after->totals.pins(), before->totals.pins());
    /* The control without KV streaming is captured and granted. */
    const brt::LiveAdmission ok = h.admit_live(a, pn.request, src);
    CHECK(ok.captured && ok.admission.ok && ok.admission.id != 0);
    CHECK_EQ(src.reads, 4);   /* machine, pins, job room and the one card asked */
    CHECK_EQ(h.view()->reservations.size(), std::size_t{1});
    CHECK(h.stop());
}

TEST(producer_mirror15_streaming_capture_reports_the_mirror_unknown_and_a_lower_bound) {
    /* The admitted estimate, every pin outside the mirror recorded (no checkpoint, no arena). */
    Producer p;
    REQUIRE(p.admit(brt::VerdictStage::BeforeThePools, 90 * GiB, p.expert_store()));
    p.planned();
    p.admitted = p.admit(brt::VerdictStage::FromThePlans, 90 * GiB, p.plan.ram_bytes);
    REQUIRE(p.admitted);
    p.write(RAD_E_CANCELLED);
    /* The control: no KV streaming, complete pins, no mirror listed. */
    REQUIRE(!brt::kv_streaming_possible(p.effective));
    const Json n = read_report(p.report());
    CHECK(n.at("host").at("pins_lower_bound") == false);
    CHECK(!unknown_has(n, "host.kv_mirror_pins", "pin-not-recorded"));
    CHECK(!unknown_has(n, "candidate.kv_mirror_pins", "pin-not-recorded"));
    /* --kv-resident on, recorded as bring-up records it from the engine's own settings. */
    Producer q = p;
    q.effective.kv_resident = 4096;
    q.cap.kv_stream_possible = brt::kv_streaming_possible(q.effective);
    REQUIRE(q.cap.kv_stream_possible);
    const Json j = read_report(q.report());
    CHECK(j.at("host").at("pins_lower_bound") == true);
    CHECK(unknown_has(j, "host.kv_mirror_pins", "pin-not-recorded"));
    CHECK(unknown_has(j, "candidate.kv_mirror_pins", "pin-not-recorded"));
    CHECK(!unknown_has(j, "candidate.checkpoint_pins", "pin-not-recorded"));
    CHECK(!unknown_has(j, "candidate.activation_pins", "pin-not-recorded"));
    /* No bytes inferred: the engine's charges and verdict and the candidate's are the control's. */
    CHECK(j.at("host").at("charges") == n.at("host").at("charges"));
    CHECK(j.at("verdict") == n.at("verdict"));
    CHECK(j.at("candidate").at("ok") == n.at("candidate").at("ok"));
    CHECK(j.at("candidate").at("agree") == n.at("candidate").at("agree"));
}
#endif  // _WIN32

/* ---- BRT W2 generator16 (inventory16 F2, I4): driver host staging -----------------------------
 *
 * The device line is measured. The driver's host inputs and outputs are not. Ordinary
 * BatchBuilder bytes and the other pin figures still count exactly once. */

TEST(generator16_dry_costs_and_reference_stay_put_but_the_request_cannot_be_granted) {
    Fixture s;
    const auto snap = snapshot(100 * GiB, s.ledger.epoch());
    auto f = dense();
    f.ranks.front().batch_and_tier_staging_bytes = 512 * MiB;
    for (const auto batch : {0 * MiB, 64 * MiB}) {
        auto in = inputs(f, batch);
        in.checkpoint_pins = {true, 128 * MiB};
        in.activation_pins = {true, 32 * MiB};
        const auto text = brt::dry_plan(s.ledger, 1, in, snap);
        REQUIRE(text.ok && !text.pins_lower_bound && !brt::incomplete_request(text.request, nullptr));
        const auto ref = brt::reference(in, snap);
        in.generator_staging_unrecorded = true;
        const auto p = brt::dry_plan(s.ledger, 1, in, snap);
        REQUIRE(p.ok && p.tiers.size() == 1 && p.request.ranks.size() == 1);
        CHECK(p.pins_lower_bound && p.request.pins_lower_bound && p.admission.pins_lower_bound);
        CHECK(lists(p, "generator_staging_pins", "pin-not-recorded"));
        CHECK(p.request.pins_unrecorded == std::vector<std::string>{"generator_staging_pins"});
        CHECK_EQ(p.process_pins, batch + 160 * MiB);
        CHECK_EQ(p.tiers.front().pinned, p.process_pins);
        CHECK_EQ(p.tiers.front().vram_committed, 25 * GiB + 512 * MiB);
        auto expected = text.request;
        expected.pins_lower_bound = true;
        expected.pins_unrecorded = {"generator_staging_pins"};
        CHECK_EQ(request_print(p.request), request_print(expected));
        const auto after = brt::reference(in, snap);
        CHECK(after.ok == ref.ok && after.code == ref.code && after.peak == ref.peak);
        CHECK(brt::compare(after, p).agree == brt::compare(ref, text).agree);

        const auto before = s.ledger.view();
        const auto g = s.ledger.reserve(1, p.request, snap, p.generation);
        CHECK(!g.ok && !g.id && g.pins_lower_bound);
        CHECK_EQ(g.code, std::string("incomplete-request"));
        CHECK(has(g.text, "generator_staging_pins"));
        same_ledger(s.ledger, before.generation, before.epoch, before.reservations.size(), before.totals);
    }
}

TEST(generator16_checkpoint_bound_cannot_clear_unrecorded_driver_pins) {
    const auto f = dense();
    auto c = link_capture(600 * MiB, 134780424192);
    auto in = link_inputs(f, c);
    const auto absent = brt::LinkKvStream::Absent;
    REQUIRE(brt::tag_checkpoint_bound(c, in, absent).ok);
    /* Even a mismatched pair must fail closed, whichever side lost the flag. */
    for (const bool captured : {false, true}) {
        for (const bool planned : {false, true}) {
            if (!captured && !planned) continue;
            c.generator_staging_unrecorded = captured;
            in.generator_staging_unrecorded = planned;
            const auto tag = brt::tag_checkpoint_bound(c, in, absent);
            CHECK(!tag.ok && no_request(tag.request));
            CHECK_EQ(tag.why, std::string("not-only-checkpoint-missing"));
        }
    }
}

TEST(generator16_report_rejects_complete_pins_and_keeps_the_unknown_without_comparison) {
    auto s = success_scene();
    s.facts.generator_staging_unrecorded = true;
    const auto bad = s.report();
    CHECK(!bad.ok && bad.code == "inconsistent" && bad.json.empty());
    s.verdict.charges.pins_lower_bound = true;
    s.with_reference = false;
    const auto j = read_report(s.report());
    CHECK(j.at("candidate").is_null());
    CHECK(j.at("host").at("pins_lower_bound") == true);
    CHECK(unknown_has(j, "host.generator_staging_pins", "pin-not-recorded"));
    CHECK(!unknown_has(j, "candidate.generator_staging_pins", "pin-not-recorded"));
}

#if defined(_WIN32)
TEST(producer_generator16_all_six_drivers_report_unknown_host_staging_even_at_zero_batch_bytes) {
    Producer p;
    p.staging = 0;
    REQUIRE(p.admit(brt::VerdictStage::BeforeThePools, 90 * GiB, p.expert_store()));
    p.planned();
    p.admitted = p.admit(brt::VerdictStage::FromThePlans, 90 * GiB, p.plan.ram_bytes);
    REQUIRE(p.admitted);
    p.write(RAD_E_CANCELLED);
    const auto control = p.report();
    const auto n = read_report(control);
    REQUIRE(n.at("host").at("pins_lower_bound") == false);
    REQUIRE(!n.at("candidate").is_null());
    CHECK(!unknown_has(n, "host.generator_staging_pins", "pin-not-recorded"));

    /* Use the real Program predicates and producer_report without initializing a driver. */
    struct Rank { rad::Program program; };
    Rank text;
    std::vector<Rank> drivers(6);
    drivers[0].program.generator.layout = RAD_GEN_LAYOUT_JOINT_GRID;
    drivers[1].program.audio_gen.max_lanes = 1;
    drivers[2].program.video_gen.max_lanes = 1;
    drivers[3].program.filter.scale = 2;
    drivers[4].program.shape_gen.max_lanes = 1;
    drivers[5].program.restoration.output = 1;
    for (const auto& driver : drivers) {
        brt::capture_generator_staging(p.cap, std::vector<const Rank*>{&driver});
        REQUIRE(p.cap.generator_staging_unrecorded);
        const auto j = read_report(p.report());
        CHECK(j.at("host").at("pins_lower_bound") == true);
        CHECK(unknown_has(j, "host.generator_staging_pins", "pin-not-recorded"));
        CHECK(unknown_has(j, "candidate.generator_staging_pins", "pin-not-recorded"));
        CHECK(j.at("host").at("charges") == n.at("host").at("charges"));
        CHECK(j.at("verdict") == n.at("verdict"));
        CHECK(j.at("candidate") == n.at("candidate"));
        CHECK(j.at("ranks") == n.at("ranks"));
    }
    /* Check all ranks and recompute the flag when the capture is reused. */
    brt::capture_generator_staging(p.cap, std::vector<const Rank*>{&text, &drivers.back(), &text});
    CHECK(p.cap.generator_staging_unrecorded);
    brt::capture_generator_staging(p.cap, std::vector<const Rank*>{&text});
    CHECK(!p.cap.generator_staging_unrecorded);
    CHECK_EQ(p.report().json, control.json);

    Producer early;
    early.staging = 0;
    brt::capture_generator_staging(early.cap, std::vector<const Rank*>{&drivers.front()});
    REQUIRE(!early.admit(brt::VerdictStage::BeforeThePools, 14 * GiB, early.expert_store(), 32 * GiB));
    early.write(RAD_E_NOMEM);
    const auto k = read_report(early.report());
    CHECK(k.at("candidate").is_null());
    CHECK(k.at("host").at("pins_lower_bound") == true);
    CHECK(unknown_has(k, "host.generator_staging_pins", "pin-not-recorded"));
    CHECK(!unknown_has(k, "candidate.generator_staging_pins", "pin-not-recorded"));
}

TEST(generator16_live_refusal_precedes_readings_and_leaves_the_ledger_unchanged) {
    const auto f = dense();
    auto in = inputs(f);
    in.generator_staging_unrecorded = true;
    brt::DryPlan p;
    REQUIRE(brt::to_request(in, &p));
    MirrorPlatform platform;
    brt::Host host(platform);
    std::string why;
    REQUIRE(host.start(brt::parse_selector(nullptr), &why));
    const auto session = host.open_session(&why);
    REQUIRE(session != 0);
    const auto before = host.view();
    MirrorSource source;
    const auto live = host.admit_live(session, p.request, source);
    CHECK(!live.admission.ok && !live.admission.id && live.admission.pins_lower_bound);
    CHECK_EQ(live.admission.code, std::string("incomplete-request"));
    CHECK(has(live.admission.text, "generator_staging_pins"));
    CHECK(!live.captured && !live.ticket.id && source.reads == 0);
    const auto after = host.view();
    CHECK_EQ(after->generation, before->generation);
    CHECK_EQ(after->epoch, before->epoch);
    CHECK(after->reservations.empty());
    CHECK(after->totals.held == before->totals.held);
    CHECK(host.stop());
}
#endif  // _WIN32

/* ---- BRT W2 arena16 (arena14 H1): the host activation arenas recorded as they are pinned --------
 *
 * Ctx::bind_arena pins a rank's host arena only where its high-water mark is positive, through
 * Arena::init(mark, 0, RAD_MEM_HOST_MAPPED): align_up(mark, RAD_ALIGN_UNIT) and no scratch. The
 * capture records each rank's mark rounded so, 0 kept 0, summed with a check; the late pins move by
 * the same bytes, so the checkpoint store, handoff pool and KL buffer beside them are unchanged. A
 * mark not read, negative or past int64 leaves the pins not read, never a measured 0. Synthetic
 * figures; nothing here reads the machine, a clock or a device. */

static_assert(brt::kHostArenaAlignUnit == static_cast<std::int64_t>(RAD_ALIGN_UNIT),
              "the capture rounds the host arenas as Arena::init does");

/* A one-card capture with the pins read as bring-up fills them, the arenas not yet recorded: a
 * fixed count of slots, the fit run and changing nothing, the last admission's physical RAM. */
brt::PlanCapture arena16_capture(std::int64_t slot, std::int64_t count, std::int64_t ranks = 1) {
    brt::PlanCapture c;
    c.pins_read = true;
    c.checkpoint_slot = slot;
    c.checkpoint_store = slot * count;
    c.checkpoint_store_fixed = true;
    c.checkpoint_facts_read = true;
    c.checkpoint_slots_given = count;
    c.prefix_cache = slot > 0 && count > 0;
    c.ranks = ranks;
    c.checkpoint_probed = ranks;
    c.handoff_pins = 0;
    c.kl_pins = 0;
    c.fit = {true, 4, 4, 32768, 32768, false, false};
    c.last.taken = true;
    c.last.ram_total = 128 * GiB;
    return c;
}

TEST(arena16_one_rank_is_rounded_up_as_arena_init_allocates_and_zero_stays_zero) {
    const std::int64_t U = 4096;
    CHECK_EQ(brt::host_arena_pin_bytes(0), std::int64_t{0});   /* no host arena is allocated at all */
    CHECK_EQ(brt::host_arena_pin_bytes(1), U);
    CHECK_EQ(brt::host_arena_pin_bytes(256), U);
    CHECK_EQ(brt::host_arena_pin_bytes(U - 1), U);
    CHECK_EQ(brt::host_arena_pin_bytes(U), U);
    CHECK_EQ(brt::host_arena_pin_bytes(U + 1), 2 * U);
    CHECK_EQ(brt::host_arena_pin_bytes(2 * U - 1), 2 * U);
    CHECK_EQ(brt::host_arena_pin_bytes(2 * U), 2 * U);
    CHECK_EQ(brt::host_arena_pin_bytes(512 * MiB), 512 * MiB);
    CHECK_EQ(brt::host_arena_pin_bytes(512 * MiB + 256), 512 * MiB + U);
    /* Around every unit boundary of a grid, against core's own align_up (Arena::init's rounding):
     * never below the mark, under one unit above it, a whole number of units, and stable. */
    for (const std::int64_t k : {std::int64_t{0}, std::int64_t{1}, std::int64_t{2}, std::int64_t{7},
                                 std::int64_t{4096}, std::int64_t{131072}, std::int64_t{1} << 40}) {
        for (std::int64_t d = -2; d <= 2; ++d) {
            const std::int64_t mark = k * U + d;
            if (mark < 0) continue;
            const std::int64_t p = brt::host_arena_pin_bytes(mark);
            CHECK_EQ(p, mark > 0 ? rad::align_up(mark, RAD_ALIGN_UNIT) : std::int64_t{0});
            CHECK(p >= mark);
            CHECK(p - mark < U);
            CHECK_EQ(p % U, std::int64_t{0});
            CHECK_EQ(brt::host_arena_pin_bytes(p), p);
        }
    }
    /* The int64 edge: the last mark whose rounding is defined, and past it. */
    const std::int64_t top = INT64_MAX - (U - 1);   /* 2^63 - 4096, itself a whole number of units */
    CHECK_EQ(top % U, std::int64_t{0});
    CHECK_EQ(brt::host_arena_pin_bytes(top), top);
    CHECK_EQ(brt::host_arena_pin_bytes(top - 1), top);
    CHECK_EQ(brt::host_arena_pin_bytes(top - (U - 1)), top);
    CHECK_EQ(brt::host_arena_pin_bytes(top + 1), std::int64_t{-1});
    CHECK_EQ(brt::host_arena_pin_bytes(INT64_MAX), std::int64_t{-1});
    /* A negative mark is not a size, never a 0. */
    CHECK_EQ(brt::host_arena_pin_bytes(-1), std::int64_t{-1});
    CHECK_EQ(brt::host_arena_pin_bytes(-U), std::int64_t{-1});
    CHECK_EQ(brt::host_arena_pin_bytes(INT64_MIN), std::int64_t{-1});
}

TEST(arena16_each_rank_is_rounded_on_its_own_and_the_lump_moves_by_the_same_bytes) {
    const std::int64_t U = 4096;
    /* One rank: 5000 raw bytes pin two units. */
    brt::PlanCapture c = arena16_capture(0, 0);
    REQUIRE(brt::capture_activation_pins(c, {5000}, 1, 5000, 5000));
    CHECK(c.pins_read);
    CHECK_EQ(c.host_arenas, 2 * U);
    CHECK_EQ(c.uncharged_pins, 2 * U);
    /* Two ranks of 1 byte each pin a unit each: never the sum rounded once. */
    c = arena16_capture(0, 0, 2);
    REQUIRE(brt::capture_activation_pins(c, {1, 1}, 2, 2, 2));
    CHECK_EQ(c.host_arenas, 2 * U);
    CHECK(c.host_arenas != brt::host_arena_pin_bytes(2));
    CHECK_EQ(c.uncharged_pins, 2 * U);
    /* Four ranks, one with no host arena, one on a boundary, one just past it, one just under the
     * third: 0 + U + 2U + 3U. The lump beside them (a 1 GiB store, a 64 MiB handoff pool, a 32 MiB
     * KL buffer) is carried as it was. */
    const std::vector<std::int64_t> marks = {0, U, U + 1, 3 * U - 5};
    const std::int64_t raw = 0 + U + (U + 1) + (3 * U - 5);
    const std::int64_t other = 1 * GiB + 64 * MiB + 32 * MiB;
    c = arena16_capture(0, 0, 4);
    REQUIRE(brt::capture_activation_pins(c, marks, 4, raw, other + raw));
    CHECK(c.pins_read);
    CHECK_EQ(c.host_arenas, 6 * U);
    CHECK_EQ(c.uncharged_pins, other + 6 * U);
    CHECK_EQ(c.uncharged_pins - c.host_arenas, other);
    /* On a grid of ranks and marks: the recorded arenas are the per-rank sum, at most 4095 bytes a
     * rank above the raw sum, and the late pins less the arenas never move. */
    const std::vector<std::int64_t> grid = {0, 1, 255, U - 1, U, U + 1, 7 * U + 3, 512 * MiB + 1};
    for (std::size_t n = 1; n <= 4; ++n) {
        for (std::size_t s = 0; s < grid.size(); ++s) {
            std::vector<std::int64_t> m;
            std::int64_t r = 0, want = 0;
            for (std::size_t i = 0; i < n; ++i) {
                const std::int64_t v = grid[(s + 3 * i) % grid.size()];
                m.push_back(v);
                r += v;
                want += v > 0 ? rad::align_up(v, RAD_ALIGN_UNIT) : 0;
            }
            brt::PlanCapture g = arena16_capture(0, 0, static_cast<std::int64_t>(n));
            REQUIRE(brt::capture_activation_pins(g, m, static_cast<std::int64_t>(n), r, 96 * MiB + r));
            CHECK_EQ(g.host_arenas, want);
            CHECK(g.host_arenas >= r);
            CHECK(g.host_arenas - r <= (U - 1) * static_cast<std::int64_t>(n));
            CHECK_EQ(g.uncharged_pins - g.host_arenas, 96 * MiB);
            CHECK((g.host_arenas == 0) == (r == 0));   /* a positive arena is never recorded as 0 */
        }
    }
}

TEST(arena16_zero_marks_stay_a_known_zero_and_the_pins_stay_complete) {
    const brt::SettingsFacts eff{};
    for (const std::int64_t n : {std::int64_t{1}, std::int64_t{2}}) {
        brt::PlanCapture c = arena16_capture(0, 0, n);
        REQUIRE(brt::capture_activation_pins(c, std::vector<std::int64_t>(static_cast<std::size_t>(n), 0), n, 0, 0));
        CHECK(c.pins_read);
        CHECK_EQ(c.host_arenas, std::int64_t{0});
        CHECK_EQ(c.uncharged_pins, std::int64_t{0});
        const brt::PinFigure ck = brt::capture_checkpoint_pins(c);
        CHECK(ck.known && ck.bytes == 0);
        CHECK(brt::capture_kv_mirror(c) == brt::KvMirror::NoStream);
        CHECK(!brt::engine_verdict(c, true, "", "", eff, false).charges.pins_lower_bound);
    }
    /* No arena beside a fixed store: the store alone, exactly as bring-up sized it. */
    brt::PlanCapture s = arena16_capture(600 * MiB, 8);
    REQUIRE(brt::capture_activation_pins(s, {0}, 1, 0, s.checkpoint_store));
    CHECK_EQ(s.host_arenas, std::int64_t{0});
    CHECK_EQ(s.uncharged_pins, 8 * 600 * MiB);
    const brt::PinFigure ck = brt::capture_checkpoint_pins(s);
    CHECK(ck.known && ck.bytes == 8 * 600 * MiB);
}

TEST(arena16_unread_negative_or_overflowing_marks_fail_closed_never_a_zero) {
    const std::int64_t U = 4096;
    const std::int64_t top = INT64_MAX - (U - 1);
    const std::int64_t half = (std::int64_t{1} << 62) - (U - 1);   /* rounds to 2^62: two of them pass int64 */
    struct Case {
        const char* what;
        std::vector<std::int64_t> marks;
        std::int64_t ranks, raw, lump;
    };
    const std::vector<Case> cases = {
        {"a rank not read", {}, 1, 0, 0},
        {"one of two ranks not read", {0}, 2, 0, 0},
        {"a mark more than the ranks", {0, 0}, 1, 0, 0},
        {"no rank", {}, 0, 0, 0},
        {"negative ranks", {}, -1, 0, 0},
        {"a negative mark", {-1}, 1, -1, 0},
        {"a negative mark netting a zero sum", {-U, U}, 2, 0, 0},
        {"a negative raw sum", {0}, 1, -1, 0},
        {"a mark whose rounding passes int64", {top + 1}, 1, top + 1, top + 1},
        {"the largest mark", {INT64_MAX}, 1, INT64_MAX, INT64_MAX},
        {"raw marks past int64", {top, top}, 2, INT64_MAX, INT64_MAX},
        {"rounded marks past int64", {half, half}, 2, 2 * half, 2 * half},
        {"marks that are not bring-up's sum", {100}, 1, 99, 99},
        {"a sum bring-up did not make", {100}, 1, 0, 0},
        {"a lump smaller than the arenas", {100}, 1, 100, 99},
        {"a lump that passes int64 once rounded", {1}, 1, 1, INT64_MAX},
    };
    const brt::SettingsFacts eff{};
    for (const Case& k : cases) {
        brt::PlanCapture c = arena16_capture(600 * MiB, 8, k.ranks > 0 ? k.ranks : 1);
        c.host_arenas = 7;      /* stale figures from before: overwritten, never kept */
        c.uncharged_pins = 9;
        const brt::PlanCapture before = c;
        const bool ok = brt::capture_activation_pins(c, k.marks, k.ranks, k.raw, k.lump);
        if (ok) std::fprintf(stderr, "arena16: recorded where it must fail closed: %s\n", k.what);
        CHECK(!ok);
        CHECK(!c.pins_read);
        CHECK_EQ(c.host_arenas, std::int64_t{-1});
        CHECK_EQ(c.uncharged_pins, std::int64_t{-1});
        /* Unknown everywhere it is read, never a 0 and never complete. */
        CHECK(!brt::capture_checkpoint_pins(c).known);
        CHECK(brt::capture_kv_mirror(c) == brt::KvMirror::Unrecorded);
        CHECK(brt::engine_verdict(c, true, "", "", eff, false).charges.pins_lower_bound);
        CHECK(brt::checkpoint_bound_inputs(c).mode == brt::CheckpointStoreMode::Unread);
        CHECK_EQ(brt::checkpoint_reservation_bound(brt::checkpoint_bound_inputs(c)).why, std::string("not-read"));
        /* Nothing else in the capture is touched. */
        CHECK_EQ(c.checkpoint_slot, before.checkpoint_slot);
        CHECK_EQ(c.checkpoint_store, before.checkpoint_store);
        CHECK(c.checkpoint_store_fixed == before.checkpoint_store_fixed);
        CHECK_EQ(c.handoff_pins, before.handoff_pins);
        CHECK_EQ(c.kl_pins, before.kl_pins);
        CHECK_EQ(c.ranks, before.ranks);
    }
}

TEST(arena16_checkpoint_decomposition_and_bound_are_unchanged_by_the_rounding) {
    using K = brt::CheckpointBoundKind;
    const std::int64_t U = 4096, slot = 600 * MiB;
    /* The same capture recorded the old way (raw arenas, raw lump) and the new. */
    auto record = [](brt::PlanCapture c, const std::vector<std::int64_t>& marks, std::int64_t lump_less_arenas) {
        std::int64_t raw = 0;
        for (const std::int64_t m : marks) raw += m;
        brt::PlanCapture old = c;
        old.host_arenas = raw;
        old.uncharged_pins = lump_less_arenas + raw;
        const bool ok = brt::capture_activation_pins(c, marks, c.ranks, raw, lump_less_arenas + raw);
        CHECK(ok);
        return std::make_pair(old, c);
    };
    auto same_bound = [](const brt::PlanCapture& a, const brt::PlanCapture& b) {
        const brt::CheckpointBoundInputs ia = brt::checkpoint_bound_inputs(a), ib = brt::checkpoint_bound_inputs(b);
        CHECK(ia.mode == ib.mode);
        CHECK(ia.consistent == ib.consistent);
        CHECK_EQ(ia.other_late, ib.other_late);
        const brt::CheckpointBound ba = brt::checkpoint_reservation_bound(ia);
        const brt::CheckpointBound bb = brt::checkpoint_reservation_bound(ib);
        CHECK(ba.kind == bb.kind);
        CHECK_EQ(ba.bytes, bb.bytes);
        CHECK_EQ(ba.cap_slots, bb.cap_slots);
        CHECK_EQ(ba.why, bb.why);
        const brt::PinFigure pa = brt::capture_checkpoint_pins(a), pb = brt::capture_checkpoint_pins(b);
        CHECK(pa.known == pb.known);
        CHECK_EQ(pa.bytes, pb.bytes);
        return bb;
    };
    /* A fixed count of eight in RAM beside a 5000-byte arena: the store exactly, both ways. */
    {
        const brt::PlanCapture c = arena16_capture(slot, 8);
        auto [old, now] = record(c, {5000}, c.checkpoint_store);
        CHECK_EQ(now.host_arenas, 2 * U);
        CHECK_EQ(now.uncharged_pins - now.host_arenas, 8 * slot);
        const brt::CheckpointBound b = same_bound(old, now);
        CHECK(b.kind == K::Exact);
        CHECK_EQ(b.bytes, 8 * slot);
        CHECK(brt::checkpoint_bound_inputs(now).consistent);
        const brt::PinFigure ck = brt::capture_checkpoint_pins(now);
        CHECK(ck.known && ck.bytes == 8 * slot);
    }
    /* The auto store: still an upper bound of the same slots, the exact figure still unknown. */
    {
        const brt::PlanCapture base = auto_store_capture(slot, 134780424192);
        auto [old, now] = record(base, {12345}, base.checkpoint_store);
        CHECK_EQ(now.host_arenas, 4 * U);
        const brt::CheckpointBound b = same_bound(old, now);
        CHECK(b.kind == K::UpperBound);
        CHECK_EQ(b.cap_slots, std::int64_t{26});
        CHECK(!brt::capture_checkpoint_pins(now).known);
    }
    /* A handoff pool and a KL buffer beside the store: carried as they were, still not proved. */
    {
        brt::PlanCapture c = arena16_capture(slot, 8);
        c.handoff_pins = 64 * MiB;
        c.kl_pins = 32 * MiB;
        auto [old, now] = record(c, {U + 1}, c.checkpoint_store + 96 * MiB);
        CHECK_EQ(now.uncharged_pins - now.host_arenas - now.checkpoint_store, 96 * MiB);
        CHECK(brt::checkpoint_bound_inputs(now).consistent);
        CHECK_EQ(same_bound(old, now).why, std::string("other-late-pins"));
    }
    /* Two ranks in one process: each rounded, the store's facts as they were. */
    {
        const brt::PlanCapture c = arena16_capture(slot, 8, 2);
        auto [old, now] = record(c, {1, U + 1}, c.checkpoint_store);
        CHECK_EQ(now.host_arenas, 3 * U);
        CHECK(brt::checkpoint_bound_inputs(now).consistent);
        CHECK_EQ(same_bound(old, now).why, std::string("not-one-process-one-card"));
    }
}

TEST(arena16_candidate_charges_the_recorded_arenas_once) {
    Fixture s;
    const auto snap = snapshot(100 * GiB, s.ledger.epoch());
    const auto f = moe_spill();
    /* Two ranks of 1 and 4097 raw bytes pin 4096 + 8192, not the raw 4098. */
    brt::PlanCapture c = arena16_capture(0, 0, 2);
    REQUIRE(brt::capture_activation_pins(c, {1, 4097}, 2, 4098, 4098));
    auto none = inputs(f, 512 * MiB, 2 * GiB);
    auto rec = none;
    rec.activation_pins = {true, c.host_arenas};   /* as producer_report hands it on */
    const auto pn = brt::dry_plan(s.ledger, 1, none, snap);
    const auto pr = brt::dry_plan(s.ledger, 1, rec, snap);
    REQUIRE(pn.ok);
    CHECK(pr.ok);
    CHECK_EQ(pr.process_pins, pn.process_pins + 12288);
    CHECK(!lists(pr, "activation_pins", "pin-not-recorded"));
    CHECK(!pr.pins_lower_bound);
}

#if defined(_WIN32)
TEST(producer_arena16_report_records_the_pinned_arenas_and_unread_marks_stay_unknown) {
    /* The admitted estimate, no checkpoint store and no KV streaming. */
    Producer p;
    REQUIRE(p.admit(brt::VerdictStage::BeforeThePools, 90 * GiB, p.expert_store()));
    p.planned();
    p.admitted = p.admit(brt::VerdictStage::FromThePlans, 90 * GiB, p.plan.ram_bytes);
    REQUIRE(p.admitted);
    p.write(RAD_E_CANCELLED);
    const Json n = read_report(p.report());
    /* No host arena on the rank: the report is the one written before this change, to the byte. */
    Producer z = p;
    REQUIRE(brt::capture_activation_pins(z.cap, {0}, 1, 0, 0));
    REQUIRE(z.report().json == p.report().json);
    CHECK(n.at("host").at("pins_lower_bound") == false);
    /* A one-byte host arena: one unit recorded, outside the admission's charge, so a lower bound
     * there; the candidate's own arena and checkpoint figures known. */
    Producer q = p;
    REQUIRE(brt::capture_activation_pins(q.cap, {1}, 1, 1, 1));
    CHECK_EQ(q.cap.host_arenas, std::int64_t{4096});
    const Json j = read_report(q.report());
    CHECK(j.at("host").at("pins_lower_bound") == true);
    CHECK(!unknown_has(j, "candidate.activation_pins", "pin-not-recorded"));
    CHECK(!unknown_has(j, "candidate.checkpoint_pins", "pin-not-recorded"));
    CHECK(j.at("verdict") == n.at("verdict"));
    /* The rank's mark not read: the pins are unknown, never the 0 an empty sum would give. */
    Producer u = p;
    REQUIRE(!brt::capture_activation_pins(u.cap, {}, 1, 0, 0));
    const Json k = read_report(u.report());
    CHECK(k.at("host").at("pins_lower_bound") == true);
    CHECK(unknown_has(k, "candidate.activation_pins", "pin-not-recorded"));
    CHECK(unknown_has(k, "candidate.checkpoint_pins", "pin-not-recorded"));
    CHECK(k.at("verdict") == n.at("verdict"));
}
#endif  // _WIN32

/* ---- BRT W2 G3 (slot16 C3): a store that may be on is a known 0 or an exact fixed amount only
 * where every rank's probe ran ----------------------------------------------------------------------
 *
 * A rank whose probe does not plan its shard (declare_ring_windows or plan_groups failing) adds
 * nothing to the slot, so bring-up sizes no store, or a store of the other ranks' shards, and records
 * it as fixed, while configure_kv later pins every rank's. The capture's checkpoint figure is then
 * unknown, never that 0 or that part: the candidate lists it, its pins are a lower bound, and the
 * grant is refused (incomplete-request) with nothing changed. A store the facts turn off (the prefix
 * cache off, a count of 0), a slot every rank measured as empty, and a fixed count every rank
 * measured stay exact. Synthetic figures; nothing here reads the machine, a clock or a device. */

/* A one-process --plan-only capture as bring-up fills it: `slot` the probed ranks' shards summed,
 * the store sized from it for `given` (< 0 auto) with the prefix cache `prefix` (ck_store), recorded
 * fixed where it is 0 or a given count, outside a PPC job; no arenas, no handoff pool, no KL buffer,
 * the fit run and changing nothing. */
brt::PlanCapture c3_capture(std::int64_t ranks, std::int64_t probed, std::int64_t given, bool prefix,
                            std::int64_t slot) {
    brt::PlanCapture c;
    const std::int64_t n = given < 0 ? brt::kCheckpointBoundFloorSlots : given;
    c.pins_read = true;
    c.host_arenas = 0;
    c.checkpoint_slot = slot;
    c.checkpoint_store = !prefix || slot <= 0 || n == 0 ? 0 : slot * n;
    c.checkpoint_store_fixed = c.checkpoint_store == 0 || given >= 0;
    c.uncharged_pins = c.checkpoint_store;
    c.checkpoint_facts_read = true;
    c.checkpoint_slots_given = given;
    c.prefix_cache = prefix;
    c.ranks = ranks;
    c.checkpoint_probed = probed;
    c.handoff_pins = 0;
    c.kl_pins = 0;
    c.fit = {true, 4, 4, 32768, 32768, false, false};
    c.last.taken = true;
    c.last.ram_total = 128 * GiB;
    return c;
}

/* The capture's checkpoint figure through the dry plan and the grant, on the MoE spill with every
 * other pin recorded: whether the plan lists it, whether its pins are a lower bound, and the grant.
 * A refused grant leaves the ledger as it was. */
struct C3Grant {
    bool        listed = false, lower = false, granted = false;
    std::string code, text;
};
C3Grant c3_grant(const brt::PlanCapture& c) {
    Fixture s;
    const auto f = moe_spill();
    auto in = inputs(f, 512 * MiB, 2 * GiB);
    in.checkpoint_pins = brt::capture_checkpoint_pins(c);   /* as producer_report hands it on */
    in.activation_pins = {true, c.host_arenas};
    const auto snap = snapshot(100 * GiB, s.ledger.epoch());
    const auto p = brt::dry_plan(s.ledger, 1, in, snap);
    CHECK(p.ok);   /* the dry estimate decides on the pins it has */
    C3Grant g;
    g.listed = lists(p, "checkpoint_pins", "pin-not-recorded");
    g.lower = p.pins_lower_bound && p.request.pins_lower_bound;
    const auto gen = s.ledger.generation();
    const auto ep = s.ledger.epoch();
    const brt::Totals t = s.ledger.totals();
    const auto a = s.ledger.reserve(1, p.request, snap, p.generation);
    g.granted = a.ok;
    g.code = a.code;
    g.text = a.text;
    if (!a.ok) same_ledger(s.ledger, gen, ep, 0, t);
    return g;
}

/* slot16 C3's own capture with the G1 facts not read. */
brt::PlanCapture c3_facts_unread(std::int64_t slot) {
    brt::PlanCapture c = c3_capture(1, 1, 4, true, slot);
    c.checkpoint_facts_read = false;
    return c;
}

TEST(g3_c3_unprobed_rank_never_makes_a_possible_store_a_known_zero_or_a_fixed_part) {
    using K = brt::CheckpointBoundKind;
    const std::int64_t shard = 64 * MiB;
    /* slot16 C3: one rank whose probe did not plan its shard, the prefix cache on, a count of 4.
     * Bring-up sizes no store (ck_slot 0) and records it fixed, so the late pins less the arenas
     * are 0 while configure_kv pins 4 slots of the real shard. It was a known 0; now unknown. */
    const brt::PlanCapture c3 = c3_capture(1, 0, 4, true, 0);
    REQUIRE(c3.checkpoint_store_fixed);
    REQUIRE_EQ(c3.uncharged_pins - c3.host_arenas, std::int64_t{0});
    CHECK(!brt::capture_checkpoint_pins(c3).known);
    const brt::CheckpointBound b3 = brt::checkpoint_reservation_bound(brt::checkpoint_bound_inputs(c3));
    CHECK(b3.kind == K::Unknown);
    CHECK_EQ(b3.why, std::string("slot-not-measured"));   /* the bound and the figure now agree */
    /* The automatic store with no probe: the same. */
    CHECK(!brt::capture_checkpoint_pins(c3_capture(1, 0, -1, true, 0)).known);
    /* Two ranks, one probed: the store bring-up sized is one rank's shards, a part, never exact. */
    const brt::PlanCapture part = c3_capture(2, 1, 4, true, shard);
    REQUIRE(part.checkpoint_store_fixed);
    REQUIRE_EQ(part.uncharged_pins - part.host_arenas, 4 * shard);
    CHECK(!brt::capture_checkpoint_pins(part).known);
    CHECK(!brt::capture_checkpoint_pins(c3_capture(2, 1, 4, true, 0)).known);   /* nor its empty part */
    /* A probe count that is not the ranks', no rank, and the facts not read: unknown. */
    CHECK(!brt::capture_checkpoint_pins(c3_capture(1, 2, 4, true, 0)).known);
    CHECK(!brt::capture_checkpoint_pins(c3_capture(1, -1, 4, true, 0)).known);
    CHECK(!brt::capture_checkpoint_pins(c3_capture(0, 0, 4, true, 0)).known);
    CHECK(!brt::capture_checkpoint_pins(c3_facts_unread(0)).known);
    CHECK(!brt::capture_checkpoint_pins(c3_facts_unread(shard)).known);
    /* Kept exact: an empty slot every rank measured, and a store the facts turn off whatever the
     * probes (the prefix cache off, a count of 0). */
    for (const brt::PlanCapture& z : {c3_capture(1, 1, 4, true, 0), c3_capture(2, 2, -1, true, 0),
                                      c3_capture(1, 0, 4, false, 0), c3_capture(2, 1, 0, true, 0),
                                      c3_capture(1, 0, -1, false, 0)}) {
        const brt::PinFigure ck = brt::capture_checkpoint_pins(z);
        CHECK(ck.known && ck.bytes == 0);
    }
    /* A fixed count every rank measured: the store, exactly. */
    const brt::PinFigure fx = brt::capture_checkpoint_pins(c3_capture(2, 2, 4, true, 2 * shard));
    CHECK(fx.known && fx.bytes == 8 * shard);
    /* A store turned off is no licence for anything late beside it: a KL buffer stays unknown. */
    brt::PlanCapture kl = c3_capture(1, 0, 4, false, 0);
    kl.kl_pins = 32 * MiB;
    kl.uncharged_pins += 32 * MiB;
    CHECK(!brt::capture_checkpoint_pins(kl).known);
}

TEST(g3_c3_zero_lump_cannot_hide_a_measured_store) {
    auto c = c3_capture(1, 1, 4, true, 64 * MiB);
    REQUIRE_EQ(c.checkpoint_store, 256 * MiB);
    c.uncharged_pins = 0;   /* audit17: only the lump changed */
    CHECK(!brt::checkpoint_bound_inputs(c).consistent);
    CHECK(!brt::capture_checkpoint_pins(c).known);
    CHECK(brt::engine_verdict(c, true, "", "", {}, false).charges.pins_lower_bound);
    const auto g = c3_grant(c);
    CHECK(g.listed && g.lower && !g.granted);
    CHECK_EQ(g.code, std::string("incomplete-request"));
    CHECK(has(g.text, "checkpoint_pins"));
    c.checkpoint_store = 0;   /* the enabled, measured slot is still nonempty */
    CHECK(!brt::capture_checkpoint_pins(c).known);
    c.checkpoint_slot = 0;
    c.handoff_pins = 1;
    CHECK(!brt::capture_checkpoint_pins(c).known);
    c.handoff_pins = 0;
    c.kl_pins = 1;
    CHECK(!brt::capture_checkpoint_pins(c).known);
    for (const auto& z : {c3_capture(1, 1, 4, true, 0), c3_capture(1, 0, 4, false, 64 * MiB),
                          c3_capture(1, 0, 0, true, 64 * MiB)}) {
        const auto pins = brt::capture_checkpoint_pins(z);
        CHECK(pins.known && pins.bytes == 0);
        CHECK(!brt::engine_verdict(z, true, "", "", {}, false).charges.pins_lower_bound);
        CHECK(c3_grant(z).granted);
    }
}

TEST(g3_c3_unproved_store_is_listed_a_lower_bound_and_never_granted) {
    /* Each unproved capture: the candidate lists its checkpoint pins, its pins are a lower bound,
     * and the grant is refused by name with nothing reserved. */
    for (const brt::PlanCapture& c : {c3_capture(1, 0, 4, true, 0), c3_capture(1, 0, -1, true, 0),
                                      c3_capture(2, 1, 4, true, 64 * MiB), c3_facts_unread(0)}) {
        const C3Grant g = c3_grant(c);
        CHECK(g.listed);
        CHECK(g.lower);
        CHECK(!g.granted);
        CHECK_EQ(g.code, std::string("incomplete-request"));
        CHECK(has(g.text, "checkpoint_pins"));
    }
    /* The exact controls: nothing listed, complete pins, granted. */
    for (const brt::PlanCapture& c : {c3_capture(1, 1, 4, true, 0), c3_capture(1, 0, 4, false, 0),
                                      c3_capture(1, 0, 0, true, 0), c3_capture(2, 2, 4, true, 128 * MiB)}) {
        const C3Grant g = c3_grant(c);
        CHECK(!g.listed);
        CHECK(!g.lower);
        CHECK(g.granted);
    }
}

#if defined(_WIN32)
TEST(producer_g3_c3_unprobed_rank_reports_the_checkpoint_pins_unknown_and_the_verdict_unchanged) {
    /* The admitted estimate: its one rank probed an empty slot, a known 0, nothing listed. */
    Producer p;
    REQUIRE(p.cap.prefix_cache);
    REQUIRE(p.admit(brt::VerdictStage::BeforeThePools, 90 * GiB, p.expert_store()));
    p.planned();
    p.admitted = p.admit(brt::VerdictStage::FromThePlans, 90 * GiB, p.plan.ram_bytes);
    REQUIRE(p.admitted);
    p.write(RAD_E_CANCELLED);
    const Json n = read_report(p.report());
    CHECK(!unknown_has(n, "candidate.checkpoint_pins", "pin-not-recorded"));
    /* A measured four-slot store cannot disappear from the late lump. */
    Producer missing = p;
    missing.cap.checkpoint_slots_given = 4;
    missing.cap.checkpoint_slot = 64 * MiB;
    missing.cap.checkpoint_store = 256 * MiB;
    missing.cap.checkpoint_store_fixed = true;
    const Json hidden = read_report(missing.report());
    CHECK(unknown_has(hidden, "candidate.checkpoint_pins", "pin-not-recorded"));
    CHECK(hidden.at("host").at("pins_lower_bound") == true);
    CHECK(hidden.at("host").at("charges") == n.at("host").at("charges"));
    CHECK(hidden.at("verdict") == n.at("verdict"));
    /* slot16 C3 through the producer: a count of 4 given, the rank's probe not run, no store sized. */
    Producer u = p;
    u.cap.checkpoint_slots_given = 4;
    u.cap.checkpoint_store_fixed = true;
    u.cap.checkpoint_probed = 0;
    const Json j = read_report(u.report());
    CHECK(unknown_has(j, "candidate.checkpoint_pins", "pin-not-recorded"));
    CHECK(!unknown_has(j, "candidate.activation_pins", "pin-not-recorded"));
    /* The reference charges and verdict are unchanged. The host total must also say it
     * is a lower bound, because Desktop reads that flag independently of the candidate. */
    CHECK(n.at("host").at("pins_lower_bound") == false);
    CHECK(j.at("host").at("pins_lower_bound") == true);
    for (const char* field : {"charges", "floor", "required_available", "available", "shortfall"})
        CHECK(j.at("host").at(field) == n.at("host").at(field));
    CHECK(j.at("verdict") == n.at("verdict"));
    CHECK(j.at("candidate").at("ok") == n.at("candidate").at("ok"));
    /* The facts not read: the same unknown. */
    Producer m = p;
    m.cap.checkpoint_facts_read = false;
    const Json unread = read_report(m.report());
    CHECK(unknown_has(unread, "candidate.checkpoint_pins", "pin-not-recorded"));
    CHECK(unread.at("host").at("pins_lower_bound") == true);
    /* The store off by the facts, no probe run: a known 0, the control's report to the byte. */
    Producer off = p;
    off.cap.prefix_cache = false;
    off.cap.checkpoint_probed = 0;
    CHECK_EQ(off.report().json, p.report().json);
}
#endif  // _WIN32

#if defined(_WIN32)
/* The W3 base uses actual Config, Plan, Program, VramFacts and traced host_admit,
 * without a report or any live operation. Synthetic units, W2 evidence21 byte
 * targets. The final ring and the host-domain mark exercise both arena helpers. */
enum class CardCase { Auto, Fixed, Zero, NoPrefix, EmptyShard, Fit };

struct CardFixture {
    static rad::Config launch(CardCase mode) {
        auto c = launched();
        c.devices = {0};
        c.max_seqs = mode == CardCase::Auto ? 5 : 1;
        c.max_ctx = mode == CardCase::Fixed ? 65536 : 32768;
        c.n_spec = mode == CardCase::Fixed ? 3 : 0;
        c.checkpoint_draft_window = mode == CardCase::Fixed;
        c.checkpoint_slots = mode == CardCase::Fixed ? 4 : mode == CardCase::Zero ? 0 : -1;
        c.prefix_cache = mode != CardCase::NoPrefix;
        c.host_pool_mib = mode == CardCase::Fixed ? 9930 : mode == CardCase::Fit ? 8192 : 616;
        c.vram_weights_mib = c.vram_kv_mib = 0;   /* split still to come */
        if (mode == CardCase::Fixed) {
            c.weights_disk_tier = c.weights_file_relayout = true;
            c.expert_ram_mib = 1525;
            c.given["--expert-ram-mib"] = "command line";
        }
        return c;
    }

    rad::Config requested, effective, rank;
    rad::Program program;
    rad::Plan plan;
    rad::VramFacts facts;
    brt::CardPlanPass pass;
    brt::CardPlacement placed{pass, rank, facts, {}, false, {}, -1, -1, {}};
    brt::CardFinalReading final{pass, {}, -1};

    explicit CardFixture(CardCase mode = CardCase::Auto)
        : requested(launch(mode)), effective(requested), pass(requested, effective, program, plan) {
        const bool fixed = mode == CardCase::Fixed;
        const bool fit = mode == CardCase::Fit;
        pass.path = brt::CardPlanPass::Path{false, false, false, false};
        pass.ranks = 1;
        pass.rank = pass.device = pass.identified_device = 0;
        pass.selected_bus = 3;
        pass.identified_bdf = "0000:03:00.0";
        pass.card = {0, pass.identified_bdf, true, false, 32 * GiB, true, 0};
        pass.from_unix_ms = 100;
        pass.probed = 1;
        pass.slot = fixed ? 73486500 : mode == CardCase::EmptyShard ? 0 : 160825344;
        pass.store = effective.prefix_cache ? pass.slot * (effective.checkpoint_slots < 0
                         ? rad::kCheckpointSlotsFloor : effective.checkpoint_slots) : 0;
        pass.drafter_snap = fixed;
        pass.raw_arenas = fixed ? 8785984 : 0;
        pass.staging = fixed ? 68129544 : 85063176;
        pass.handoff = pass.kl = 0;
        pass.host_late = pass.store + pass.raw_arenas + pass.staging;

        program.ctx.rank = 0;
        program.ctx.world_size = 1;
        program.ctx.max_ctx = effective.max_ctx;
        program.ctx.max_seqs = effective.max_seqs;
        program.ctx.max_tok = effective.max_tok;
        program.ctx.max_spec = effective.n_spec;
        program.logits_buf = 1;
        program.buffers.resize(fixed ? 3 : 2);
        auto& dev = program.buffers[1];
        dev.decl.domain = RAD_DOMAIN_DEVICE;
        dev.arena_offset = 0;
        dev.bytes = fixed ? 1201946624 - MiB : 993275904;
        if (fixed) {
            program.drafter.kind = RAD_DRAFT_BLOCK;
            program.drafter.depth = effective.n_spec;
            auto& host = program.buffers[2];
            host.decl.domain = RAD_DOMAIN_HOST;
            host.arena_offset = 0;
            host.bytes = pass.raw_arenas;
        }
        facts.capacity = pass.card.vram;
        facts.arena = rad::arena_plan_bytes(program, nullptr, nullptr);
        pass.step_device = facts.staging = fixed ? 59568392 : 72422408;
        if (fixed) {
            program.arena_stage_off = facts.arena;
            program.arena_stage_bytes = MiB;
            program.arena_bytes = facts.arena + MiB;
            effective.tower_resolved = rad::TablePlacement::Ram;
        }
        effective.vram_weights_mib = fixed ? 8105 : 17203;
        effective.vram_kv_mib = fixed ? 821 : 11971;
        if (fit) effective.weights_disk_tier = true;
        rank = effective;
        placed.fit = {true, requested.max_seqs, effective.max_seqs, requested.max_ctx, effective.max_ctx,
                      requested.weights_disk_tier, effective.weights_disk_tier};
        if (fixed || fit) {
            plan = routed_plan();
            plan.strategy = rad::Strategy::ExpertTiered;
            if (fit) {
                plan.units.push_back(routed(3, -1, 64 * MiB, rad::Tier::SSD));
                rad::fit_expert_ram(effective, rank, plan);
                placed.fit.store_set = rad::fit_ram_store(effective);
                placed.fit.store_mib = effective.expert_ram_mib;
            } else {
                /* Three routed units and a held non-expert unit. The packed
                 * allocation is below the share and above the expert payload. */
                plan.units[4].bytes = plan.units[5].bytes = 512 * MiB;
                plan.units[6].bytes = 1593034752 - GiB;
                plan.units.push_back(routed(3, -1, 1595604992 - 1593034752 - 2048, rad::Tier::SSD));
                for (auto& u : plan.units) if (u.tier == rad::Tier::SSD) u.ram_held = true;
                plan.ram_units = 4;
                plan.ram_bytes = 1595604992;
                plan.ram_budget = effective.expert_ram_mib * MiB;
                plan.disk_units = plan.disk_bytes = 0;
                plan.tower_host_bytes = 893575168;
            }
        } else {
            plan.strategy = rad::Strategy::AllVram;
        }
        plan.vram_budget = rank.vram_weights_mib * MiB;
        plan.host_budget = rank.host_pool_total_mib() * MiB;
        placed.planned = true;
        placed.drafter_snap = pass.drafter_snap;
        placed.tower_pins = fixed ? 854 * MiB : 0;
        placed.profile = "C:\\profiles\\live.yaml";
        read_final();
    }

    void read_final() {
        placed.relay_scratch = effective.weights_file_relayout || effective.expert_ram_mib ? 256 * MiB : 0;
        final.host = host_reading(brt::VerdictStage::FromThePlans, 134780424192, 96 * GiB,
                                  hb::Bytes::known(107019032985),
                                  rank.host_pool_total_mib() * MiB + placed.tower_pins + pass.staging,
                                  plan.ram_bytes, placed.relay_scratch);
        final.to_unix_ms = 103;
    }
    brt::CardBaseResult convert() const { return brt::card_base_request(placed, final); }
};

namespace inv = brt::card_loader;

// Directory metadata only. No data/plane accessors, engine, plugin or file.
struct InventoryFixture : CardFixture {
    struct Directory {
        RadFileEntry entry{};
        mutable int calls = 0;
        std::int64_t entries = 1;
        bool open = true;
        bool is_open() const { return open; }
        std::int64_t entry_count() const { return entries; }
        const RadFileEntry* find(std::string_view source) const {
            ++calls;
            return source == "present" ? &entry : nullptr;
        }
    } file;
    inv::InventoryWorkspace workspace;
    RadKernelInfo info{};
    rad::KernelRow row{};

    explicit InventoryFixture(CardCase mode = CardCase::Auto) : CardFixture(mode) {
        plan = rad::Plan{};
        plan.weight.resize(1);
        plan.unit_of_weight = {-1};
        program.weights.resize(1);
        program.ops.resize(2);
        file.entry.n_planes = 1;
        info.name = "gemm_iqr_nt_m64";
        info.family = "gemm";
        info.domain = RAD_DOMAIN_DEVICE;
        info.relayout = [](const RadParam*, int, int, const RadEncoding*, const int*,
                           const RadTensor*, int, void*, std::int64_t) -> int {
            CHECK(false);
            return RAD_E_UNSUPPORTED;
        };
        row.info = &info;
        row.plugin_order = 2;
        row.index = 17;
        program.ops[1].bands.emplace_back().dom[RAD_DOMAIN_DEVICE].row = &row;
    }

    rad::WeightInfo& add(rad::Tier tier = rad::Tier::VRAM, rad::Site site = rad::Site::Device) {
        const auto h = static_cast<rad_weight>(program.weights.size());
        auto& w = program.weights.emplace_back();
        w.source = "present";
        w.enc_known = true;
        w.n_sel = w.enc.n_planes = 1;
        w.sel_rows[0] = w.sel_cols[0] = 1;
        w.stored_dtype = RAD_BF16;
        auto& pl = plan.weight.emplace_back();
        pl.unit = int(plan.units.size());
        plan.unit_of_weight.push_back(pl.unit);
        auto& u = plan.units.emplace_back();
        u.tier = pl.tier = tier;
        u.site = pl.site = site;
        u.weights = {h};
        u.offset = {0};
        return w;
    }

    void bind(rad_weight h) {
        auto& w = program.weights[h];
        w.identity = false;
        w.lay_op = 1;
        w.lay_band = 0;
        w.lay_dom = RAD_DOMAIN_DEVICE;
        w.lay_operand = 3;
        auto& op = program.ops[1];
        op.weights.push_back(h);
        op.weight_opd.push_back(3);
    }

    inv::Inventory read() {
        return inv::inventory_detail::collect(placed, file, workspace);
    }
};

TEST(card_inventory_dense_counts_after_opaque_layout_and_missing_source) {
    InventoryFixture f;
    f.add().stored_dtype = 0x40000001u;
    f.bind(1);
    f.program.weights[1].n_sel = RAD_ENC_MAX_PLANES + 1;
    f.add().source = "missing";
    f.add().widen = true;
    f.add().narrow = true;
    f.add().pad_cols = true;
    f.add(rad::Tier::HostPinned, rad::Site::DeviceZeroCopy);
    auto& optional = f.add();
    optional.decl.optional = 1;
    optional.enc_known = false;
    optional.source = "optional";
    f.program.weights.emplace_back().alias_of = 6;
    f.plan.weight.push_back(f.plan.weight[6]);
    f.plan.unit_of_weight.push_back(f.plan.weight[6].unit);
    const auto r = f.read();
    REQUIRE(r.state == inv::InventoryState::Counted);
    CHECK(r.weights == 8 && r.aliases == 1 && r.absent == 1 && r.missing == 1 && r.first_missing == 2);
    CHECK(f.file.calls == 7 && r.store_units == 0);
    const auto& dev = r.at(inv::InventoryPath::Device);
    CHECK(dev.weights == 4 && dev.widen == 1 && dev.narrow == 1 && dev.pad == 1);
    CHECK(dev.private_dtype == 1 && dev.bad_selection == 1);
    CHECK(dev.relayout == 1 && dev.resolved == 1 && !dev.unidentified);
    CHECK(r.at(inv::InventoryPath::Pinned).direct == 1);
    REQUIRE(r.used == 1);
    const auto& key = r.rows[0].key;
    CHECK(key.family == inv::InventoryFamily::IqrGemm && key.plugin == 2 && key.index == 17);
    CHECK(key.operand == 3 && key.dtype == 0x40000001u && r.rows[0].first == 1);
}

TEST(card_inventory_routed_separates_held_siblings_tower_lookup_and_disk) {
    using P = inv::InventoryPath;
    InventoryFixture f(CardCase::Fixed);
    f.info.name = "moe_gemm_iqr_mod4";
    f.info.family = "moe";
    f.add(rad::Tier::SSD, rad::Site::DeviceStaged);
    f.bind(1);
    f.add(rad::Tier::SSD, rad::Site::DeviceStaged);
    f.bind(2);
    f.add(rad::Tier::SSD, rad::Site::DeviceStaged);
    f.plan.units.resize(1);
    auto& u = f.plan.units.front();
    u.ram_held = u.file_relaid = true;
    u.weights = {1, 2, 3};
    u.offset = {0, 256, 512};
    for (rad_weight h : {2u, 3u}) f.plan.unit_of_weight[h] = f.plan.weight[h].unit = 0;
    f.add(rad::Tier::Mapped, rad::Site::Host);
    f.program.ops.emplace_back().op = "embed_lookup_planes";
    f.program.ops.back().weights = {4};
    f.add(rad::Tier::Mapped, rad::Site::DeviceZeroCopy);
    f.bind(5);
    f.add(rad::Tier::SSD, rad::Site::DeviceStaged);
    f.add();
    f.bind(7);
    const auto r = f.read();
    REQUIRE(r.state == inv::InventoryState::Counted);
    const auto& store = r.at(P::Store);
    CHECK(r.weights == 7 && r.store_units == 1 && store.weights == 3);
    CHECK(store.direct == 1 && store.relayout == 2 && store.resolved == 2);
    CHECK(r.at(P::Tower).relayout == 1 && r.at(P::Device).relayout == 1);
    CHECK(r.at(P::Mapped).direct == 1 && r.at(P::Disk).direct == 1);
    REQUIRE(r.used == 3);
    CHECK(r.rows[0].key.family == inv::InventoryFamily::IqrMoe && r.rows[0].count == 2);
    f.program.ops.back().weights.push_back(5);
    const auto changed = f.read();
    CHECK(!changed.at(P::Tower).weights && changed.at(P::Other).weights == 1);
}

TEST(card_inventory_unidentified_callbacks_do_not_hide_later_rows) {
    InventoryFixture f;
    for (rad_weight h = 1; h <= 4; ++h) {
        f.add();
        f.bind(h);
    }
    f.program.weights[1].lay_operand = 4;
    f.program.weights[2].lay_band = -1;
    f.program.weights[3].lay_dom = RAD_N_DOMAINS;
    f.info.family = "unclassified";
    const auto r = f.read();
    const auto& d = r.at(inv::InventoryPath::Device);
    CHECK(d.relayout == 4 && d.resolved == 1 && d.unidentified == 4);
    CHECK(r.first_unidentified == 1 && r.bad_operand == 1 && r.bad_kernel == 2 && r.unknown_family == 1);
    REQUIRE(r.used == 1);
    CHECK(r.rows[0].first == 4 && r.rows[0].key.family == inv::InventoryFamily::Unknown);
    f.info.relayout = nullptr;
    CHECK(f.read().bad_kernel == 3);
    f.row.info = nullptr;
    CHECK(f.read().bad_kernel == 3);
    f.program.weights[4].lay_op = INT32_MAX;
    CHECK(f.read().bad_operand == 2);
}

TEST(card_inventory_checks_scope_sizes_and_handles_before_lookup) {
    using S = inv::InventoryState;
    InventoryFixture f;
    f.add();
    f.add();
    f.bind(2);
    f.file.open = false;
    CHECK(f.read().state == S::OutsideScope);
    f.file.open = true;
    f.pass.ranks = 2;
    CHECK(f.read().state == S::OutsideScope);
    f.pass.ranks = 1;
    f.file.entries = INT64_MAX;
    CHECK(f.read().state == S::Capacity);
    f.file.entries = 1;
    f.plan.unit_of_weight.pop_back();
    CHECK(f.read().state == S::Placement);
    f.plan.unit_of_weight.push_back(1);
    f.plan.units[1].weights[0] = 1;
    CHECK(f.read().state == S::Placement);
    f.plan.units[1].weights[0] = UINT32_MAX;
    CHECK(f.read().state == S::Placement);
    f.plan.units[1].weights[0] = 2;
    f.program.weights[2].alias_of = UINT32_MAX;
    f.plan.units.pop_back();
    CHECK(f.read().state == S::Placement);
    f.program.weights[2].alias_of = 1;
    f.plan.weight[2] = f.plan.weight[1];
    f.plan.unit_of_weight[2] = 0;
    f.program.ops[1].weights[0] = UINT32_MAX;
    CHECK(f.read().state == S::Operand);
    CHECK(f.file.calls == 0);
}

TEST(card_inventory_bounds_row_detail_and_keeps_totals) {
    InventoryFixture f;
    constexpr auto cap = inv::Inventory::capacity;
    for (rad_weight h = 1; h <= cap + 2; ++h) {
        f.add().stored_dtype = RAD_DT_PLUGIN_BASE + (h == cap + 2 ? 1u : h);
        f.bind(h);
    }
    const auto r = f.read();
    REQUIRE(r.used == cap);
    CHECK(r.rows[0].count == 2 && r.unbucketed == 1);
    const auto& dev = r.at(inv::InventoryPath::Device);
    CHECK(dev.resolved == cap + 2);
    CHECK(dev.families[static_cast<unsigned>(inv::InventoryFamily::IqrGemm)] == cap + 2);
}

/* Keep CardFixture's W2 evidence targets. All declarations below are synthetic,
 * including vocab, operand runs, expert geometry, EOGs and drafter planes. */
struct ExtraFixture : CardFixture {
    rad::SamplerConfig sampler;
    std::vector<std::int32_t> ids{18, 3, 18, 3, 7};
    RadOperandSpec operands[3] = {{"fixed", RAD_OPD_WEIGHT, 0}, {"a", RAD_OPD_WTAB, 0},
                                  {"b", RAD_OPD_WTAB, 0}};
    RadOpSchema schema{"toy", nullptr, 0, operands, 1, nullptr};
    brt::CardExtraFacts extra{pass, &sampler, 0, &ids, false, false, false, brt::CardTableMiss::Refuse};

    rad_buf buffer(const char* name, std::uint32_t dtype, std::initializer_list<std::int64_t> shape) {
        const auto handle = static_cast<rad_buf>(program.buffers.size());
        auto& b = program.buffers.emplace_back();
        b.name = name;
        b.arena_offset = handle * MiB;
        b.decl.domain = RAD_DOMAIN_DEVICE;
        b.decl.kind = RAD_BUF_PERSIST;
        b.decl.dtype = dtype;
        b.bytes = dtype == RAD_BF16 ? 2 : 4;
        for (auto dim : shape) {
            b.decl.shape[b.decl.rank++] = dim;
            b.bytes *= dim;
        }
        return handle;
    }

    explicit ExtraFixture(CardCase mode = CardCase::Auto) : CardFixture(mode) {
        /* Retain the synthetic device high-water mark with a final page. */
        auto& end = program.buffers[1];
        end.arena_offset = end.bytes - RAD_ALIGN_UNIT;
        end.bytes = RAD_ALIGN_UNIT;
        sampler.max_seqs = effective.max_seqs;
        sampler.max_tok = effective.max_tok;
        sampler.max_spec = effective.n_spec;
        sampler.n_vocab = program.meta.n_vocab = 32765;
        sampler.n_vocab_local = 32768;
        const auto rows = sampler.max_seqs * (1 + sampler.max_spec);
        program.logits_buf = buffer("logits", RAD_F32, {rows, sampler.n_vocab_local});
        extra.tokens = buffer("sampler.tokens", RAD_I32, {rows});
        program.kv_groups.resize(3);   /* null slot and two declared groups */
        program.meta.n_layers = 4;
        program.weights.resize(2);
        program.weights[1].decl.group.expert = -1;
        program.ops.resize(2);
        auto& op = program.ops[1];
        op.schema = &schema;
        op.weights = {1};
        op.weight_opd = {0};
        if (mode == CardCase::Fixed) {
            /* A leading dense layer, then a head beyond the trunk. Two runs
             * of nine pointers round independently to 128 bytes each. */
            schema.n_operands = 3;
            program.meta.n_expert = 9;
            for (int k : {1, 2}) {
                for (int j = 0; j < 9; ++j) {
                    op.weights.push_back(static_cast<rad_weight>(program.weights.size()));
                    op.weight_opd.push_back(k);
                    auto& g = program.weights.emplace_back().decl.group;
                    g.layer = 4;
                    g.expert = j;
                }
            }
        }
    }

    void scored(std::int64_t width) {
        program.score_hidden = buffer("hidden", RAD_BF16, {effective.max_seqs, width});
        program.score_table = 1;
        auto& w = program.weights[1].decl;
        w.rank = 2;
        w.dtype = RAD_BF16;
        w.shape[0] = sampler.n_vocab;
        w.shape[1] = width;
    }

    void coupled(bool adaptive) {
        for (auto* c : {&requested, &effective, &rank}) {
            c->draft_coupling = true;
            c->draft_depth_adaptive = adaptive;
        }
        sampler.draft_coupling = true;
        program.ctx.draft_coupling = 1;
        buffer("head.mtp_couple_draws", RAD_U32, {1, RAD_MTP_COUPLE_DRAW_WORDS});
        buffer("head.mtp_couple_state", RAD_U32, {5, 7, RAD_MTP_COUPLE_STATE_WORDS});
    }

    brt::CardExtraResult size() const { return brt::card_extras(placed, final, extra); }
};

TEST(card_extras_dense_keeps_the_auto_tag_and_separates_slots_eog_and_lazy_pins) {
    ExtraFixture f;
    f.final.host.pinned_now = 3239360;   /* evidence21 F1 live pins, already held */
    const auto before = f.ids;
    const auto result = f.size();
    REQUIRE(result.sizes);
    const auto& x = *result.sizes;
    static_assert(!std::is_convertible_v<brt::CardExtras, brt::Request>);
    const auto& n = x.base.ordinary_and_bound;
    CHECK_EQ(n.pinned, 730985992LL);
    CHECK_EQ(n.checkpoint_pin_bound, 16725835776LL);
    CHECK_EQ(n.misc, 8 * GiB);
    CHECK_EQ(n.vram_committed, 31656854536LL);
    CHECK_EQ(x.pins.route_banks + x.pins.file_routes + x.pins.weight_tables, 0);
    CHECK_EQ(x.pins.score_bound, 5 * 32768 * 4);
    CHECK_EQ(x.pins.token_bound, 20);
    constexpr std::int64_t slots = 5 * sizeof(rad::StepSlot);
    CHECK_EQ(x.pins.step_slots, slots);
    CHECK_EQ(x.additional_pins, slots + 20 + 5 * 32768 * 4 + 3 * 64);
    CHECK(f.ids == before);
    CHECK((x.device == std::vector<brt::CardExtraDevice>{
        {brt::CardExtraKind::StepSlots, slots}, {brt::CardExtraKind::Eog, 12}}));
    f.ids.clear();
    const auto empty = f.size();
    REQUIRE(empty.sizes);
    CHECK_EQ(empty.sizes->device.back().bytes, 4);
    CHECK_EQ(empty.sizes->additional_pins, x.additional_pins);
}

TEST(card_extras_routed_charges_each_operand_but_one_slab_and_all_banks) {
    ExtraFixture f(CardCase::Fixed);
    f.final.host.pinned_now = 647872;    /* evidence21 F1, not a new charge */
    CHECK_EQ(f.plan.disk_units, 0);
    const auto result = f.size();
    REQUIRE(result.sizes);
    const auto& x = *result.sizes;
    const auto& n = x.base.ordinary_and_bound;
    CHECK_EQ(n.pinned, 11678709144LL);
    CHECK_EQ(n.pageable, 1867513856LL);
    CHECK_EQ(n.misc, 8 * GiB);
    CHECK_EQ(n.checkpoint_pin_bound, 0);
    CHECK_EQ(n.vram_committed, 10621104392LL);
    CHECK_EQ(n.vram_pools, 9359589376LL);
    CHECK_EQ(x.pins.weight_tables, 256);
    CHECK_EQ(x.pins.route_banks, 5 * 32 * 9 * 4);
    CHECK_EQ(x.pins.file_routes, 36);
    CHECK_EQ(x.pins.token_bound, 16);
    CHECK_EQ(x.additional_pins, 256 + 5760 + 36 + 16 + 32768 * 4 + std::int64_t{sizeof(rad::StepSlot)} + 3 * 64);
    REQUIRE((x.device == std::vector<brt::CardExtraDevice>{
        {brt::CardExtraKind::WeightTables, 256}, {brt::CardExtraKind::RouteRows, 180},
        {brt::CardExtraKind::StepSlots, sizeof(rad::StepSlot)}, {brt::CardExtraKind::Eog, 12}}));

    f.program.route_table = f.buffer("routes", RAD_I32, {5, 9});
    const auto arena = f.size();
    REQUIRE(arena.sizes);
    CHECK_EQ(arena.sizes->additional_pins, x.additional_pins);
    CHECK_EQ(arena.sizes->base.ordinary_and_bound.vram_committed, n.vram_committed);
    CHECK((arena.sizes->device == std::vector<brt::CardExtraDevice>{x.device[0], x.device[2], x.device[3]}));
    f.program.meta.n_layers = 7;
    CHECK(!f.size().sizes);   /* the declared table is now too short */
    f.program.route_table = 0;
    f.program.ops.push_back(f.program.ops[1]);   /* repeated runs on another op */
    const auto longer = f.size();
    REQUIRE(longer.sizes);
    REQUIRE_EQ(longer.sizes->device.size(), std::size_t{4});
    CHECK_EQ(longer.sizes->pins.route_banks, 7 * 32 * 9 * 4);
    CHECK_EQ(longer.sizes->device[0].bytes, 512);
    CHECK_EQ(longer.sizes->device[1].bytes, 7 * 9 * 4);
}

TEST(card_extras_sizes_unequal_table_runs_and_skips_a_declined_probe) {
    ExtraFixture f(CardCase::Fixed);
    auto& op = f.program.ops[1];
    op.weights.pop_back();
    op.weight_opd.pop_back();
    std::swap(op.weights[1], op.weights[2]);   /* the same contiguous set */
    auto& probe = f.program.ops.emplace_back();
    probe.schema = &f.schema;
    probe.optional_declined = true;
    const auto x = f.size();
    REQUIRE(x.sizes);
    CHECK_EQ(x.sizes->pins.weight_tables, 128 + 64);
    REQUIRE_EQ(x.sizes->device.size(), std::size_t{4});
    CHECK_EQ(x.sizes->device.front().bytes, 128 + 64);
    probe.optional_declined = false;
    CHECK(!f.size().sizes);
}

TEST(card_extras_charges_lazy_group_counters_even_without_streaming) {
    ExtraFixture f;
    CHECK(!f.effective.kv_streams);
    const auto before = f.size();
    REQUIRE(before.sizes);
    CHECK_EQ(before.sizes->pins.group_counters, 3 * 64);
    f.program.kv_groups.emplace_back().zero = true;   /* inherits a batch position */
    const auto after = f.size();
    REQUIRE(after.sizes);
    CHECK_EQ(after.sizes->pins.group_counters, 4 * 64);
    CHECK_EQ(after.sizes->additional_pins, before.sizes->additional_pins + 64);
    CHECK(after.sizes->device == before.sizes->device);
    f.program.kv_groups.clear();
    CHECK(!f.size().sizes);
}

TEST(card_extras_leaves_large_device_requests_unrounded_and_owns_the_result) {
    const auto result = [] {
        ExtraFixture f(CardCase::Fixed);
        f.program.meta.n_layers = 2049;
        f.program.meta.n_expert = 256;
        return f.size();
    }();
    REQUIRE(result.sizes);
    const auto& x = *result.sizes;
    REQUIRE_EQ(x.device.size(), std::size_t{4});
    CHECK(x.device[1].kind == brt::CardExtraKind::RouteRows);
    CHECK_EQ(x.device[1].bytes, 2 * MiB + 1024);
    CHECK_EQ(x.pins.route_banks, 32 * (2 * MiB + 1024));
    CHECK_EQ(x.pins.file_routes, 1024);
    CHECK_EQ(x.base.bdf, std::string("0000:03:00.0"));
}

TEST(card_extras_coupling_uses_declared_pitch_and_independent_adaptive_depth) {
    for (bool adaptive : {false, true}) {
        ExtraFixture f(CardCase::Fixed);
        const auto ordinary = f.size();
        REQUIRE(ordinary.sizes);
        f.coupled(adaptive);
        const auto result = f.size();
        REQUIRE(result.sizes);
        const auto& x = *result.sizes;
        CHECK_EQ(x.pins.couple_draw, 32);
        CHECK_EQ(x.pins.couple_readback, 3 * 7 * 168);
        CHECK_EQ(x.pins.depth_readback, adaptive ? 15 * 7 * 168 : 0);
        CHECK_EQ(x.additional_pins - ordinary.sizes->additional_pins,
                 32 + (3 + (adaptive ? 15 : 0)) * 7 * 168);
        CHECK(x.device == ordinary.sizes->device);
        f.program.buffers.back().decl.shape[0] = 2;
        CHECK(!f.size().sizes);
    }
}

TEST(card_extras_score_bound_covers_logits_and_odd_bf16_union_without_summing) {
    for (int width : {1, 19}) {
        ExtraFixture f;
        f.scored(width);
        const auto result = f.size();
        REQUIRE(result.sizes);
        /* 5 requests, up to 20480 distinct IDs. At E=19 the 389215 bf16
         * elements need six whole rows. At E=1 five logits rows dominate. */
        CHECK_EQ(result.sizes->pins.score_bound, (width == 19 ? 6 : 5) * 32768 * 4);
        CHECK_EQ(result.sizes->pins.token_bound, 20);
    }
    ExtraFixture f;
    f.ids = {7};
    f.program.meta.n_vocab = f.sampler.n_vocab = 8;
    f.scored(32768);
    const auto padded = f.size();
    REQUIRE(padded.sizes);
    /* Only eight legal IDs, even though the local row has 32768 columns. */
    CHECK_EQ(padded.sizes->pins.score_bound, 7 * 32768 * 4);
}

TEST(card_extras_readback_caps_step_ids_and_verify_tokens_at_their_own_limits) {
    /* Isolate the sizing math from the immutable W2 probe for a wider grid. */
    ExtraFixture f;
    f.scored(65);
    auto& c = f.effective;
    auto& p = f.program;
    auto& s = f.sampler;
    c.max_seqs = s.max_seqs = 17;
    c.max_tok = s.max_tok = 37;
    c.n_spec = s.max_spec = 3;
    s.n_vocab_local = s.n_vocab = p.meta.n_vocab = 100000;
    p.weights[1].decl.shape[0] = s.n_vocab;
    p.buffers[p.score_hidden].decl.shape[0] = c.max_seqs;
    p.buffers[p.score_hidden].bytes = 17 * 65 * 2;
    auto& tokens = p.buffers[f.extra.tokens];
    auto& logits = p.buffers[p.logits_buf];
    logits.decl.shape[1] = s.n_vocab_local;
    logits.decl.shape[0] = tokens.decl.shape[0] = 37;
    tokens.bytes = 37 * 4;
    logits.bytes = 37 * 100000 * 4;
    brt::CardExtraPins pins;
    REQUIRE(brt::detail::extra_lazy(p, c, s, f.extra.tokens, pins));
    CHECK_EQ(pins.token_bound, 37 * 4);
    CHECK_EQ(pins.score_bound, 22 * 100000 * 4);   /* ceil((17 + 65536) * 65 / 200000) */
    c.max_tok = s.max_tok = 8;
    tokens.decl.shape[0] = 17;   /* greedy draft staging retains one row per sequence */
    REQUIRE(brt::detail::extra_lazy(p, c, s, f.extra.tokens, pins));
    CHECK_EQ(pins.token_bound, 17 * 4);
}

template<class Change>
bool extras_refuse(Change change) {
    ExtraFixture f(CardCase::Fixed);
    change(f);
    const auto result = f.size();
    return !result.sizes && !result.code.empty() && !result.text.empty();
}

TEST(card_extras_requires_same_pass_and_explicit_coverage_for_optional_paths) {
    ExtraFixture f, other;
    CHECK(!brt::card_extras(f.placed, f.final, other.extra).sizes);
    CHECK(!brt::card_extras(f.placed, other.final, f.extra).sizes);
    CHECK(extras_refuse([](auto& x) { x.extra.sampler = nullptr; }));
    CHECK(extras_refuse([](auto& x) { x.extra.eog = nullptr; }));
    CHECK(extras_refuse([](auto& x) { x.extra.tokens = 0; }));
    CHECK(extras_refuse([](auto& x) { x.extra.cpu_tail.reset(); }));
    CHECK(extras_refuse([](auto& x) { x.extra.xp_supported.reset(); }));
    CHECK(extras_refuse([](auto& x) { x.extra.op_diagnostics.reset(); }));
    CHECK(extras_refuse([](auto& x) { x.extra.op_diagnostics = true; }));
    CHECK(extras_refuse([](auto& x) { x.extra.cpu_tail = true; }));
    CHECK(extras_refuse([](auto& x) { x.extra.xp_supported = true; }));
    CHECK(extras_refuse([](auto& x) { x.facts.prefetch = 1; }));
    CHECK(extras_refuse([](auto& x) { x.facts.held_out = 1; }));
    CHECK(extras_refuse([](auto& x) { x.program.ctx.calib_tokens = 1; }));
    CHECK(extras_refuse([](auto& x) { x.extra.table_miss = brt::CardTableMiss::Unknown; }));
    CHECK(extras_refuse([](auto& x) { x.plan.units[0].tier = rad::Tier::HostPageable; }));
    CHECK(extras_refuse([](auto& x) { x.program.cvec_slots = true; }));
    CHECK(extras_refuse([](auto& x) { x.effective.calib_corpus = "calib"; }));
    CHECK(extras_refuse([](auto& x) { x.rank.kv_streams = true; }));
    CHECK(extras_refuse([](auto& x) { x.pass.path->ppc = true; }));
    f.extra.table_miss = brt::CardTableMiss::SeparateGrant;
    const auto guarded = f.size();
    REQUIRE(guarded.sizes);
    CHECK(guarded.sizes->table_miss == brt::CardTableMiss::SeparateGrant);
}

TEST(card_extras_refuses_bad_tables_and_routing_without_partial_sizes) {
    CHECK(extras_refuse([](auto& x) { x.program.ops.clear(); }));
    CHECK(extras_refuse([](auto& x) { x.program.ops[1].schema = nullptr; }));
    CHECK(extras_refuse([](auto& x) { x.schema.operands = nullptr; }));
    CHECK(extras_refuse([](auto& x) { x.schema.n_operands = rad::MAX_OPERANDS + 1; }));
    CHECK(extras_refuse([](auto& x) { x.program.ops[1].weight_opd.pop_back(); }));
    CHECK(extras_refuse([](auto& x) { x.program.ops[1].weight_opd.back() = -1; }));
    CHECK(extras_refuse([](auto& x) { x.program.ops[1].weights.back() = 0; }));
    CHECK(extras_refuse([](auto& x) { x.program.ops[1].weights[3] = 5; }));
    CHECK(extras_refuse([](auto& x) { x.program.route_table = 999; }));
    CHECK(extras_refuse([](auto& x) { x.program.route_table = 2; }));   /* host domain */
    CHECK(extras_refuse([](auto& x) { x.program.meta.n_layers = 0; }));
    CHECK(extras_refuse([](auto& x) { x.program.meta.n_expert = -1; }));
    CHECK(extras_refuse([](auto& x) { x.program.meta.n_expert = 0; }));
}

TEST(card_extras_refuses_unknown_score_shapes_eog_and_draft_mismatches) {
    CHECK(extras_refuse([](auto& x) { x.ids.push_back(-1); }));
    CHECK(extras_refuse([](auto& x) { x.ids.push_back(32765); }));
    CHECK(extras_refuse([](auto& x) { ++x.sampler.n_vocab_local; }));
    CHECK(extras_refuse([](auto& x) { --x.sampler.max_spec; }));
    CHECK(extras_refuse([](auto& x) { --x.program.buffers[x.extra.tokens].bytes; }));
    CHECK(extras_refuse([](auto& x) { x.program.score_table = 1; }));
    CHECK(extras_refuse([](auto& x) { x.scored(19); --x.program.weights[1].decl.shape[0]; }));
    CHECK(extras_refuse([](auto& x) { x.scored(19); x.program.score_hidden = 999; }));
    CHECK(extras_refuse([](auto& x) { x.scored(19); x.program.weights[1].decl.dtype = RAD_F32; }));
    CHECK(extras_refuse([](auto& x) { x.coupled(false); x.program.buffers.back().name.clear(); }));
    CHECK(extras_refuse([](auto& x) { x.coupled(true); x.program.drafter_tree = true; }));
    CHECK(extras_refuse([](auto& x) { x.coupled(true); x.rank.draft_depth_adaptive = false; }));
    CHECK(extras_refuse([](auto& x) { x.coupled(true); --x.program.buffers.back().decl.shape[2]; }));
}

TEST(card_extras_checks_products_totals_and_the_unrounded_device_floor) {
    CHECK(extras_refuse([](auto& x) {
        x.program.meta.n_layers = x.program.meta.n_expert = 1LL << 29;
    }));
    CHECK(extras_refuse([](auto& x) {
        x.coupled(true);
        x.program.buffers.back().decl.shape[1] = INT64_MAX;
    }));
    CHECK(extras_refuse([](auto& x) {
        x.scored(19);
        x.program.buffers[x.program.score_hidden].decl.shape[1] =
            x.program.weights[1].decl.shape[1] = INT64_MAX;
    }));
    for (auto delta : {1, 8192}) {
        ExtraFixture x(CardCase::Fixed);
        /* Each product fits. Banks leave 128 bytes (overflow adding extras)
         * or 8 GiB (overflow combining the W2 host requirement). */
        x.program.meta.n_layers = (1LL << 28) - delta;
        x.program.meta.n_expert = (1LL << 28) + delta;
        const auto result = x.size();
        CHECK(!result.sizes);
        CHECK_EQ(result.code, std::string("overflow"));
    }
    ExtraFixture f;
    f.facts.capacity = f.pass.card.vram = 31656854536LL + 5 * sizeof(rad::StepSlot) + 12;
    CHECK(f.size().sizes);
    --f.facts.capacity;
    --f.pass.card.vram;
    const auto below = f.size();
    CHECK(!below.sizes);
    CHECK_EQ(below.code, std::string("insufficient-vram"));
}

TEST(card_base_dense_auto_owns_a_separate_ceiling_after_the_pass_dies) {
    auto build = [] {
        CardFixture f;
        auto result = f.convert();
        f.pass.card.bdf.clear();
        f.effective.model.clear();
        f.placed.profile.clear();
        return result;
    };
    auto first = build();
    auto copy = first;
    first = {};
    const auto result = std::move(copy);
    REQUIRE(result.needs_coverage_and_admission);
    const auto& base = *result.needs_coverage_and_admission;
    static_assert(!std::is_convertible_v<brt::CardBase, brt::Request>);
    CHECK_EQ(base.identity.model, std::string("Model-Q8.rad"));
    CHECK_EQ(base.identity.profile, std::string("live.yaml"));
    CHECK_EQ(base.identity.served_name, std::string("model-q8"));
    CHECK_EQ(base.bdf, std::string("0000:03:00.0"));
    CHECK_EQ(base.device, 0);
    const auto& n = base.ordinary_and_bound;
    CHECK_EQ(n.rank, 0);
    CHECK_EQ(n.card, 3);
    CHECK(n.vram_committed_known && n.vram_pools_known);
    CHECK_EQ(n.vram_pools, 30591156224LL);
    CHECK_EQ(n.vram_committed, 31656854536LL);
    CHECK_EQ(n.pinned, 730985992LL);
    CHECK_EQ(n.pageable, 0);
    CHECK_EQ(n.misc, 8 * GiB);
    CHECK_EQ(base.slot, 160825344LL);
    CHECK(base.checkpoint.kind == brt::CheckpointBoundKind::UpperBound);
    CHECK_EQ(base.checkpoint.cap_slots, 104);
    CHECK_EQ(n.checkpoint_pin_bound, 16725835776LL);
    CHECK_EQ(n.checkpoint_pin_bound, base.checkpoint.bytes);
    CHECK_EQ(n.pinned + n.checkpoint_pin_bound + n.pageable + n.misc + rad::kHostRamFloor, 32489207304LL);
}

TEST(card_base_success_still_needs_coverage_and_a_fresh_decision) {
    CardFixture f;
    /* Enough for the traced ordinary charges. Insufficient even for the W2
     * base with its tag. The adapter cannot grant or trim to this reading. */
    f.final.host = host_reading(brt::VerdictStage::FromThePlans, 134780424192, 16 * GiB,
                                hb::Bytes::known(107019032985), f.final.host.pins_new, 0, 0);
    REQUIRE(f.final.host.ok);
    const auto result = f.convert();
    REQUIRE(result.needs_coverage_and_admission);
    const auto& n = result.needs_coverage_and_admission->ordinary_and_bound;
    CHECK_EQ(n.checkpoint_pin_bound, 16725835776LL);
    CHECK(n.pinned + n.misc + n.checkpoint_pin_bound + rad::kHostRamFloor > f.final.host.avail);
}

TEST(card_split_requires_its_own_private_process_even_after_a_refusal) {
    brt::detail::CardSplitProcess baseline;
    CHECK(baseline.enter(false));
    CHECK(baseline.enter(false));
    CHECK(!baseline.enter(true));
    brt::detail::CardSplitProcess selected;
    CHECK(selected.enter(true));
    CHECK(!selected.enter(false));
    CHECK(!selected.enter(true));
}

TEST(card_resident_expert_floor_prices_spares_without_changing_the_request) {
    using namespace rad;
    Config c{};
    c.tp = 1;
    c.placement = c.draft_expert_placement = "auto";
    c.max_seqs = 4;
    c.max_ctx = 131072;
    c.gpu_headroom_mib = 96;
    c.gpu_memory_mib = 0;
    c.host_pool_mib = 0;
    c.vram_claim = 0;
    c.weights_disk_tier = false;
    c.kv_streams = 0;
    WeightFootprint w{};
    w.routed = true;
    w.experts = 12000LL * kMiB;
    w.expert_spare = 64 * kMiB;
    w.expert_unit_max = 2 * kMiB;
    VramFacts f{};
    f.capacity = 32768LL * kMiB;
    f.free = 32583LL * kMiB;
    f.arena = 2048LL * kMiB;
    f.statics = 2303LL * kMiB;
    f.experts = w.experts;
    f.expert_floor = expert_vram_floor(w, 0);
    f.lends = true;
    auto size = [](const Config& t, VramFacts& x) {
        x.kv_one = (t.max_ctx / 64) * kMiB;
        x.kv_ceiling = t.max_seqs * x.kv_one;
        return true;
    };
    size(c, f);
    constexpr int64_t others = 2673869; // about 2.55 MiB
    std::string notice;
    bool ram = false;
    VramBudget b;
    CHECK(vram_budget_trial(c, {f}, &b) == RAD_OK);
    CHECK(b.claimable == 30423LL * kMiB && b.experts == w.experts);
    CHECK(f.expert_floor - b.experts == w.expert_spare);
    // The ordinary auto plan fits the payload without the private slab reservation.
    CHECK(fit_busy_card(c, f, w, others, true, size, &notice, &ram) == RAD_OK);
    CHECK(notice.empty() && !ram && c.max_seqs == 4 && c.max_ctx == 131072);
    CHECK(f.experts == w.experts && f.expert_floor == w.experts + w.expert_spare);
    auto adjust = [&] { return brt::detail::card_resident_ceiling(c, f, w.experts, w.expert_spare); };
    c.host_pool_mib = 1;
    CHECK(!adjust());
    c.host_pool_mib = 0;
    CHECK(!brt::detail::card_resident_ceiling(c, f, w.experts, 0));
    CHECK(!brt::detail::card_resident_ceiling(c, f, w.experts, w.expert_spare - 1));
    CHECK(f.experts == w.experts);
    REQUIRE(adjust());
    CHECK(!adjust());
    CHECK(fit_busy_card(c, f, w, others, true, size, &notice, &ram) == RAD_OK);
    CHECK(notice.empty() && !ram && !c.weights_disk_tier && !c.host_pool_mib);
    CHECK(c.max_seqs == 4 && c.max_ctx == 131072);
    Config resolved = c;
    CHECK(vram_budget_resolve(resolved, {f}, &b) == RAD_OK);
    CHECK(b.experts == f.expert_floor && b.kv == f.kv_ceiling && !b.stage);
    CHECK(resolved.vram_weights_mib == 14367 && resolved.vram_kv_mib == 8192);
    c.max_seqs = 1;
    c.max_ctx = 16384;
    size(c, f);
    f.free = (14623LL + 2048 + 96 + 16) * kMiB - 1;
    CHECK(fit_busy_card(c, f, w, others, true, size, &notice, &ram) == RAD_E_NOMEM);
    CHECK(!notice.empty() && !ram && !c.weights_disk_tier);
}

struct SplitFixture {
    rad::Config c;
    rad::VramFacts f;
    rad::VramBudget b;

    SplitFixture() {
        c.tp = 1;
        c.max_ctx = 4096;
        c.max_seqs = 1;
        c.placement = "expert_tiered";
        c.weights_disk_tier = c.weights_file_relayout = true;
        c.gpu_memory_mib = 1536;
        c.host_pool_mib = 512;
        c.expert_ram_mib = 128;
        f.free = f.capacity = 2048 * MiB;
        f.arena = 64 * MiB;
        f.staging = 32 * MiB;
        f.kv_one = f.kv_ceiling = 256 * MiB;
        f.statics = 128 * MiB;
        f.experts = 2048 * MiB;
        f.expert_layer_max = 64 * MiB;
        f.expert_floor = 128 * MiB;
        f.lends = true;
    }
};

TEST(card_split_prices_a_larger_ring_before_placement_without_spending_kv_or_headroom) {
    SplitFixture x;
    REQUIRE(brt::detail::card_split_controls(x.c));
    const auto request = x.c;
    REQUIRE(rad::vram_budget_resolve(x.c, {x.f}, &x.b) == RAD_OK);
    // 1040 MiB of experts before the ring. Withhold 16 MiB. The
    // off-card fraction rises from 1008/2048 to 1024/2048.
    REQUIRE(x.c.vram_weights_mib == 1105);
    const auto split = brt::detail::card_split(x.c, x.f, x.b, 1089);
    REQUIRE(split);
    CHECK_EQ(split->withheld, 16 * MiB);
    CHECK_EQ(split->stage, 64 * MiB);
    CHECK_EQ(split->experts, 960 * MiB);
    CHECK_EQ(split->weights, 1088 * MiB);
    CHECK_EQ(split->weights_mib, 1088);
    CHECK_EQ(split->weights + split->stage + split->withheld, x.b.weights + x.b.stage);
    CHECK_EQ(request.vram_weights_mib, 0);
    CHECK_EQ(request.vram_kv_mib, 0);
    CHECK_EQ(x.c.vram_weights_mib, 1105);
    CHECK_EQ(x.c.vram_kv_mib, 256);
    CHECK_EQ(x.c.gpu_headroom_mib, 512);
    CHECK_EQ(x.b.stage, 63 * MiB);
    CHECK_EQ(x.f.staging, 32 * MiB);
    CHECK_EQ(x.f.arena, 64 * MiB);
    CHECK_EQ(x.f.free, x.f.capacity);
}

TEST(card_split_rejects_other_controls_and_nonbinding_or_unsafe_cuts) {
    SplitFixture x;
    using brt::detail::card_split_controls;
    x.c.deterministic = true;
    CHECK(!card_split_controls(x.c));
    x.c.deterministic = false;
    x.c.placement = "auto";
    CHECK(!card_split_controls(x.c));
    x.c.placement = "expert_tiered";
    x.c.weights_disk_tier = false;
    CHECK(!card_split_controls(x.c));
    x.c.weights_disk_tier = true;
    x.f.expert_floor = 960 * MiB;
    REQUIRE(rad::vram_budget_resolve(x.c, {x.f}, &x.b) == RAD_OK);
    CHECK(!card_split_controls(x.c));  // already resolved
    auto quote = [&](std::int64_t cap) { return brt::detail::card_split(x.c, x.f, x.b, cap); };
    CHECK(!quote(0));
    CHECK(!quote(-1));
    CHECK(!quote(INT64_MAX));
    CHECK(!quote(x.c.vram_weights_mib));
    CHECK(!quote(1));
    CHECK(quote(1089));  // exact expert floor with the larger ring
    CHECK(!quote(1088));
    x.f.lends = false;
    CHECK(!quote(1089));
    x.f.lends = true;
    x.f.kv_one += 1;
    CHECK(!quote(1089));
    x.f.kv_one -= 1;
    x.f.staging = INT64_MAX;
    CHECK(!quote(1089));
}

TEST(card_base_routed_fixed_uses_the_final_ring_aligned_arena_and_whole_store_budget_once) {
    CardFixture f(CardCase::Fixed);
    const auto result = f.convert();
    REQUIRE(result.needs_coverage_and_admission);
    const auto& base = *result.needs_coverage_and_admission;
    const auto& n = base.ordinary_and_bound;
    CHECK_EQ(n.vram_pools, 9359589376LL);
    CHECK_EQ(n.vram_committed, 10621104392LL);
    CHECK_EQ(n.vram_committed - n.vram_pools - f.facts.staging, f.facts.arena + MiB);
    CHECK_EQ(base.slot, 73486500LL);   /* checkpoint stride is not an arena */
    CHECK(base.checkpoint.kind == brt::CheckpointBoundKind::Exact);
    CHECK_EQ(base.checkpoint.cap_slots, 4);
    CHECK_EQ(base.checkpoint.bytes, 293946000LL);
    CHECK_EQ(n.checkpoint_pin_bound, 0);
    CHECK_EQ(n.pinned, f.final.host.pins_new + 8790016 + base.checkpoint.bytes);
    CHECK_EQ(n.pinned, 11678709144LL);
    CHECK_EQ(n.pageable, 1867513856LL);
    CHECK_EQ(n.pinned + n.pageable + n.misc + rad::kHostRamFloor, 28578608536LL);
    CHECK_EQ(f.plan.expert_tiers().b[2], 1593034752LL);
    CHECK_EQ(f.final.host.ram_store, 1595604992LL);
    CHECK_EQ(f.pass.raw_arenas, 8785984LL);
}

TEST(card_base_disabled_and_measured_empty_stores_are_exact_zero) {
    for (const auto mode : {CardCase::Zero, CardCase::NoPrefix, CardCase::EmptyShard}) {
        CardFixture f(mode);
        const auto result = f.convert();
        REQUIRE(result.needs_coverage_and_admission);
        const auto& base = *result.needs_coverage_and_admission;
        CHECK(base.checkpoint.kind == brt::CheckpointBoundKind::Exact);
        CHECK_EQ(base.checkpoint.bytes, 0);
        CHECK_EQ(base.ordinary_and_bound.checkpoint_pin_bound, 0);
        CHECK_EQ(base.ordinary_and_bound.pinned, f.final.host.pins_new);
        f.pass.probed = 0;
        CHECK(!f.convert().needs_coverage_and_admission);
    }
}

TEST(card_base_same_shape_disk_fit_and_drop_follow_final_placement_and_source) {
    CardFixture f(CardCase::Fit);
    REQUIRE(f.placed.fit.store_set);
    const auto kept = f.convert();
    REQUIRE(kept.needs_coverage_and_admission);
    CHECK_EQ(kept.needs_coverage_and_admission->ordinary_and_bound.pageable, f.plan.ram_budget + 256 * MiB);
    bool derived = false;
    for (const auto& s : kept.needs_coverage_and_admission->settings)
        if (s.key == "--expert-ram-mib") derived = s.changed && s.source == rad::kFitRamSource;
    CHECK(derived);
    std::string notice;
    REQUIRE(rad::drop_fit_expert_ram(f.effective, f.rank, f.plan, notice));
    f.placed.fit.store_dropped = true;
    CHECK(!f.convert().needs_coverage_and_admission);   /* previous successful reading charged a different store */
    f.read_final();
    const auto dropped = f.convert();
    REQUIRE(dropped.needs_coverage_and_admission);
    CHECK_EQ(dropped.needs_coverage_and_admission->ordinary_and_bound.pageable, 0);
    CHECK_EQ(f.plan.expert_tiers().b[3], 3 * GiB);
    CHECK_EQ(kept.needs_coverage_and_admission->ordinary_and_bound.pageable, 3 * GiB + 320 * MiB);
    ++f.placed.fit.store_mib;
    CHECK(!f.convert().needs_coverage_and_admission);
}

TEST(card_base_final_reading_and_placement_must_belong_to_the_same_live_pass) {
    CardFixture a, b;
    REQUIRE(a.convert().needs_coverage_and_admission && b.convert().needs_coverage_and_admission);
    const auto mixed = brt::card_base_request(a.placed, b.final);
    CHECK(!mixed.needs_coverage_and_admission);
    CHECK_EQ(mixed.code, std::string("bad-view"));
    const auto& aliased = a.placed;
    brt::CardPlacement bad{a.pass, a.requested, a.facts, aliased.fit, true, aliased.drafter_snap,
                           aliased.tower_pins, aliased.relay_scratch, aliased.profile};
    CHECK_EQ(brt::card_base_request(bad, a.final).code, std::string("bad-view"));
    a.requested.plan_only = true;
    CHECK(!a.convert().needs_coverage_and_admission);
    b.effective.plan_estimate_bus = 3;
    CHECK(!b.convert().needs_coverage_and_admission);
    CardFixture resized;
    resized.placed.fit.seqs_before++;
    CHECK(!resized.convert().needs_coverage_and_admission);
    resized.placed.fit.ran = false;
    CHECK(!resized.convert().needs_coverage_and_admission);
}

TEST(card_base_every_mode_requires_the_real_successful_final_host_decision) {
    for (const auto mode : {CardCase::Auto, CardCase::Fixed, CardCase::Zero}) {
        CardFixture f(mode);
        REQUIRE(f.convert().needs_coverage_and_admission);
        auto refuses = [&](auto change) {
            auto trace = f.final;
            change(trace.host);
            const auto result = brt::card_base_request(f.placed, trace);
            return !result.needs_coverage_and_admission && !result.code.empty();
        };
        CHECK(refuses([](auto& h) { h.taken = false; }));
        CHECK(refuses([](auto& h) { h.stage = brt::VerdictStage::BeforeThePools; }));
        CHECK(refuses([](auto& h) { h.ok = false; }));
        CHECK(refuses([](auto& h) { h.why = "refused"; }));
        CHECK(refuses([](auto& h) { --h.pins_new; }));
        CHECK(refuses([](auto& h) { ++h.ram_store; }));
        CHECK(refuses([](auto& h) { ++h.relay_scratch; }));
        CHECK(refuses([](auto& h) { --h.misc; }));
        CHECK(refuses([](auto& h) { --h.floor; }));
        CHECK(refuses([](auto& h) { h.avail = GiB; }));   /* stale success bit */
        CHECK(refuses([](auto& h) { h.ram_total = -1; }));
        CHECK(refuses([](auto& h) { h.commit_avail = -1; }));
        CHECK(refuses([](auto& h) { --h.pin_cap; }));
        CHECK(refuses([](auto& h) { h.pinned_now = -1; }));
        CHECK(refuses([](auto& h) { h.pins.shared_budget = hb::Bytes::unknown(); }));
        CHECK(refuses([](auto& h) { h.pins.visible = 0; }));
        f.final.to_unix_ms = f.pass.from_unix_ms - 1;
        CHECK_EQ(f.convert().code, std::string("stale-reading"));
        f.final.to_unix_ms = 103;
        f.final.host = host_reading(brt::VerdictStage::FromThePlans, 128 * GiB, GiB, hb::Bytes::known(100 * GiB),
                                    f.final.host.pins_new, f.plan.ram_bytes, f.placed.relay_scratch);
        const auto denied = f.convert();
        CHECK(!denied.needs_coverage_and_admission);
        CHECK_EQ(denied.code, std::string("host-floor"));
        CHECK_EQ(denied.text, f.final.host.why);
    }
}

template<class Change>
bool card_refuses(Change change, CardCase mode = CardCase::Fixed) {
    CardFixture f(mode);
    change(f);
    const auto result = f.convert();
    return !result.needs_coverage_and_admission && !result.code.empty();
}

TEST(card_base_requires_a_measured_rank_and_selected_discrete_full_address) {
    CHECK(card_refuses([](auto& f) { f.pass.path.reset(); }));
    CHECK(card_refuses([](auto& f) { f.pass.path->host_device = true; }));
    CHECK(card_refuses([](auto& f) { f.pass.path->broker = true; }));
    CHECK(card_refuses([](auto& f) { f.pass.path->pipeline = true; }));
    CHECK(card_refuses([](auto& f) { f.pass.path->ppc = true; }));
    CHECK(card_refuses([](auto& f) { f.pass.ranks = 2; }));
    CHECK(card_refuses([](auto& f) { f.pass.rank = 1; }));
    CHECK(card_refuses([](auto& f) { f.pass.card.rank = 1; }));
    CHECK(card_refuses([](auto& f) { f.placed.planned = false; }));
    CHECK(card_refuses([](auto& f) { f.plan.rank = 1; }));
    CHECK(card_refuses([](auto& f) { f.plan.world_size = 2; }));
    CHECK(card_refuses([](auto& f) { f.requested.tp = 2; }));
    CHECK(card_refuses([](auto& f) { f.rank.ppc_rank = 0; }));
    CHECK(card_refuses([](auto& f) { f.effective.process_per_card = true; }));
    CHECK(card_refuses([](auto& f) { f.pass.identified_device = 1; }));
    CHECK(card_refuses([](auto& f) { f.rank.devices = {1}; }));
    CHECK(card_refuses([](auto& f) { f.pass.selected_bus = -1; }));
    CHECK(card_refuses([](auto& f) { f.pass.selected_bus = 9; }));
    CHECK(card_refuses([](auto& f) { f.pass.identified_bdf = "0000:03:00.1"; }));
    for (const auto* bad : {"", "03:00.0", "0001:03:00.0", "0000:03:20.0", "0000:03:00.8"})
        CHECK(card_refuses([&](auto& f) { f.pass.card.bdf = f.pass.identified_bdf = bad; }));
    CHECK(card_refuses([](auto& f) { f.pass.card.integrated_known = false; }));
    CHECK(card_refuses([](auto& f) { f.pass.card.integrated = true; }));
    CHECK(card_refuses([](auto& f) { f.facts.unified = true; }));
    CHECK(card_refuses([](auto& f) { --f.facts.capacity; }));
    CHECK(card_refuses([](auto& f) { f.pass.card.vram = f.facts.capacity = 0; }));
}

TEST(card_base_refuses_stale_geometry_unmeasured_pins_and_unsupported_paths) {
    CHECK(card_refuses([](auto& f) { f.rank.model = "D:\\other\\Model-Q8.rad"; }));
    CHECK(card_refuses([](auto& f) { f.requested.model_revision = "other"; }));
    CHECK(card_refuses([](auto& f) { --f.placed.fit.ctx_after; }));
    CHECK(card_refuses([](auto& f) { --f.rank.max_ctx; }));
    CHECK(card_refuses([](auto& f) { ++f.program.ctx.max_seqs; }));
    CHECK(card_refuses([](auto& f) { ++f.effective.max_tok; }));
    CHECK(card_refuses([](auto& f) { f.rank.n_spec = -1; }));
    CHECK(card_refuses([](auto& f) { f.effective.checkpoint_draft_window = false; }));
    CHECK(card_refuses([](auto& f) { f.pass.drafter_snap.reset(); }));
    CHECK(card_refuses([](auto& f) { f.program.drafter.depth = 0; }));
    CHECK(card_refuses([](auto& f) { f.rank.draft_window = rad::DraftWindow::Adaptive; }));
    CHECK(card_refuses([](auto& f) { f.placed.drafter_snap = false; }));
    CHECK(card_refuses([](auto& f) { ++f.effective.checkpoint_slots; }));
    CHECK(card_refuses([](auto& f) { f.rank.prefix_cache = false; }));
    CHECK(card_refuses([](auto& f) { f.pass.probed = 0; }));
    CHECK(card_refuses([](auto& f) { f.pass.probed = 2; }, CardCase::Auto));
    CHECK(card_refuses([](auto& f) { ++f.pass.slot; }));
    CHECK(card_refuses([](auto& f) { f.pass.slot = -1; }, CardCase::Zero));
    CHECK(card_refuses([](auto& f) { --f.pass.store; --f.pass.host_late; }, CardCase::Auto));
    CHECK(card_refuses([](auto& f) { ++f.pass.raw_arenas; }));
    CHECK(card_refuses([](auto& f) { --f.pass.host_late; }));
    CHECK(card_refuses([](auto& f) { f.pass.handoff = 1; ++f.pass.host_late; }));
    CHECK(card_refuses([](auto& f) { f.pass.kl = -1; }));
    CHECK(card_refuses([](auto& f) { f.program.audio_gen.max_lanes = 1; }));
    CHECK(card_refuses([](auto& f) { f.program.pooled_buf = 1; }));
    CHECK(card_refuses([](auto& f) { f.program.ctx.shape_probe = 1; }));
    CHECK(card_refuses([](auto& f) { f.rank.kv_streams = true; }));
    CHECK(card_refuses([](auto& f) { f.effective.kv_resident = 1; }));
    CHECK(card_refuses([](auto& f) { f.requested.checkpoint_dir = "disk"; }));
    CHECK(card_refuses([](auto& f) { f.effective.kv_reserve = GiB; }));
    CHECK(card_refuses([](auto& f) { f.rank.vram_claim = GiB; }));
    CHECK(card_refuses([](auto& f) { f.effective.handoff_pool_mib = 1; }));
    CHECK(card_refuses([](auto& f) { f.rank.kld_ref = "ref"; }));
    CHECK(card_refuses([](auto& f) { f.rank.prefix_cache_mib = 1; }));
    CHECK(card_refuses([](auto& f) { f.plan.ngram_copy_bytes = MiB; }));
    CHECK(card_refuses([](auto& f) { f.effective.ngram_resolved = f.rank.ngram_resolved = rad::TablePlacement::Auto; }));
}

TEST(card_base_device_store_and_overflow_checks_precede_any_handoff) {
    CHECK(card_refuses([](auto& f) { f.rank.vram_kv_mib = f.effective.vram_kv_mib = 0; }));
    CHECK(card_refuses([](auto& f) { --f.effective.vram_weights_mib; }));
    CHECK(card_refuses([](auto& f) { --f.plan.vram_budget; }));
    CHECK(card_refuses([](auto& f) { --f.plan.host_budget; }));
    CHECK(card_refuses([](auto& f) { --f.plan.ram_budget; }));
    CHECK(card_refuses([](auto& f) { --f.plan.ram_bytes; --f.final.host.ram_store; }));
    CHECK(card_refuses([](auto& f) { f.plan.strategy = rad::Strategy::Auto; }));
    CHECK(card_refuses([](auto& f) { f.facts.staging = 0; }));
    CHECK(card_refuses([](auto& f) { f.facts.prefetch = -1; }));
    CHECK(card_refuses([](auto& f) { --f.facts.staging; }));
    CHECK(card_refuses([](auto& f) { --f.facts.arena; }));
    CHECK(card_refuses([](auto& f) { f.pass.step_device = f.facts.staging = INT64_MAX; }));
    CHECK(card_refuses([](auto& f) { f.program.buffers[1].arena_offset = INT64_MAX; }));
    CHECK(card_refuses([](auto& f) { f.program.scratch_bytes = INT64_MAX; }));
    CHECK(card_refuses([](auto& f) { --f.program.arena_stage_off; }));
    CHECK(card_refuses([](auto& f) { f.plan.units.back().ram_held = false; }));
    CHECK(card_refuses([](auto& f) { --f.placed.tower_pins; --f.final.host.pins_new; }));
    CHECK(card_refuses([](auto& f) { f.placed.tower_pins = INT64_MAX; }));
    CHECK(card_refuses([](auto& f) { f.placed.relay_scratch = 0; f.final.host.relay_scratch = 0; }));
    CHECK(card_refuses([](auto& f) { f.rank.embedding_host_mib = INT64_MAX; }));
    CHECK(card_refuses([](auto& f) { f.plan.units[0].bytes = INT64_MAX; }));
    CHECK(card_refuses([](auto& f) { f.pass.slot = INT64_MAX; }, CardCase::Auto));
    CardFixture f;
    f.facts.prefetch = 8 * MiB;
    const auto result = f.convert();
    REQUIRE(result.needs_coverage_and_admission);
    CHECK_EQ(result.needs_coverage_and_admission->ordinary_and_bound.vram_committed, 31656854536LL + 8 * MiB);
}

/* Synthetic checked readings. No allocation, device access or engine start.
 * VMM on for dense, positively disabled for routed. No active loans. */
struct CoverFixture : ExtraFixture {
    RadDeviceProps props{};
    brt::CardCoverFacts cover_facts{pass, 19, &props, pass.identified_bdf, true, 4 * MiB,
                                   true, true, true, true};
    brt::CardLoaderFacts loader{pass, {8, 0, 1, 128 * MiB}, true, true, true};

    explicit CoverFixture(CardCase mode = CardCase::Auto) : ExtraFixture(mode) {
        for (auto* cfg : {&requested, &effective, &rank}) cfg->deterministic = true;
        plan.dynamic = false;
        props.device_id = pass.device;
        props.n_cu = 64;
        props.vram_bytes = facts.capacity;
        props.vram_free = facts.free = 31 * GiB;
        facts.n_queues = 2;
        facts.queue_bytes = 32 * MiB;
        facts.queue_scratch = 320 * MiB;
        final.host.pinned_now = mode == CardCase::Fixed ? 647872 : 3239360;
        if (mode == CardCase::Fixed) {
            cover_facts.vmm = false;
            cover_facts.granule = 0;
            loader.work = {8, 64 * MiB + 1, 0, 256 * MiB};
        }
    }

    brt::CardCoverResult cover() const {
        return brt::card_cover(placed, final, extra, cover_facts, loader);
    }
};

TEST(card_cover_dense_keeps_the_tag_and_cold_peak_separate_from_job_and_va) {
    const auto result = CoverFixture{}.cover();   // no borrow outlives the pass
    REQUIRE(result.candidate);
    const auto& c = *result.candidate;
    REQUIRE(c.request.private_card_commit && c.request.ranks.size() == 1 && c.request.sections.empty());
    CHECK(!brt::incomplete_request(c.request, nullptr));
    const auto& n = c.request.ranks.front();
    CHECK(n.rank == 0 && n.card == 3 && c.extras.base.device == 0 && c.extras.base.bdf == "0000:03:00.0");
    CHECK(c.extras.base.checkpoint.kind == brt::CheckpointBoundKind::UpperBound);
    CHECK_EQ(n.checkpoint_pin_bound, 16725835776LL);
    CHECK_EQ(c.extras.base.ordinary_and_bound.pinned, 730985992LL);
    constexpr std::int64_t slots = 5 * sizeof(rad::StepSlot);
    CHECK_EQ(c.extras.additional_pins, slots + 20 + 655360 + 192);
    CHECK_EQ(c.loader.new_pins(), 1610678272LL);
    CHECK_EQ(n.pinned, 730985992LL + slots + 20 + 655360 + 192 + 1610678272LL);
    CHECK_EQ(n.pageable, 4 * GiB + 128 * MiB);
    CHECK_EQ(n.misc, 8 * GiB);
    CHECK_EQ(c.policy.floor, 6 * GiB);
    CHECK_EQ(c.device_margin, (96 + 16 + 64 + 320) * MiB);
    CHECK_EQ(c.layout.batch, 72422408LL);
    CHECK_EQ(c.layout.kv_extent_limit, 11972 * MiB);
    CHECK(c.layout.extras.empty() && c.layout.kv_reserve == 0 && c.layout.tier_stage == 0);
    CHECK_EQ(n.vram_pools, 31656854536LL + slots + 12);
    /* Four independent 4 MiB paged spans. Each has one aligned retry.
     * Slots and EOG are two subthreshold requests of 2 MiB room each. */
    CHECK_EQ(n.vram_committed, (17204 + 11972 + 948 + 72 + 2 + 2) * MiB);
    CHECK_EQ(n.vram_reserved, (17204 + 11972 + 948 + 72 + 4 * 4) * MiB);
}

TEST(card_cover_routed_charges_fixed_store_relay_ring_and_each_slab_once) {
    CoverFixture f(CardCase::Fixed);
    const auto result = f.cover();
    REQUIRE(result.candidate);
    const auto& c = *result.candidate;
    const auto& n = c.request.ranks.front();
    CHECK(c.request.private_card_commit && c.extras.base.checkpoint.kind == brt::CheckpointBoundKind::Exact);
    CHECK_EQ(c.extras.base.checkpoint.bytes, 293946000LL);
    CHECK_EQ(n.checkpoint_pin_bound, 0);
    CHECK_EQ(c.layout.arena, f.facts.arena + MiB);
    CHECK_EQ(c.layout.weight_tables, 256);
    CHECK_EQ(c.layout.route_rows, 180);
    CHECK_EQ(c.loader.windows, 8);
    CHECK_EQ(c.loader.window_bytes, 64 * MiB + 12288);
    CHECK_EQ(c.loader.new_ring_pins, 0);
    constexpr std::int64_t slots = sizeof(rad::StepSlot);
    CHECK_EQ(n.pinned, 11678709144LL + 256 + 5760 + 36 + slots + 16 + 131072 + 192 +
                       8 * (64 * MiB + 12288));
    CHECK_EQ(n.pageable, 1525 * MiB + 256 * MiB + 4 * GiB + 256 * MiB);
    CHECK_EQ(n.misc, 8 * GiB);
    CHECK_EQ(n.vram_pools, 10621104392LL + 256 + 180 + slots + 12);
    CHECK_EQ(n.vram_committed, (8106 + 822 + 1148 + 58 + 4 * 2) * MiB);
    CHECK_EQ(n.vram_reserved, 0);
    f.program.route_table = f.buffer("routes", RAD_I32, {5, 9});
    const auto embedded = f.cover();
    REQUIRE(embedded.candidate);
    const auto& row = embedded.candidate->request.ranks.front();
    CHECK_EQ(row.pinned, n.pinned);
    CHECK_EQ(row.vram_pools, n.vram_pools - 180);
    CHECK_EQ(row.vram_committed, n.vram_committed - 2 * MiB);
}

TEST(card_cover_recovers_the_probe_slab_and_independent_encoder_maxima) {
    CoverFixture f;
    auto& v = f.program.encoder;
    auto& a = f.program.audio_encoder;
    v.modalities = RAD_MM_IMAGE;
    v.max_patches = f.program.ctx.max_enc_patches = 4096;
    f.effective.mm_max_patches = f.rank.mm_max_patches = 4096;
    v.patch_dim = 512;
    v.merge = 4;
    v.n_embd = 1024;
    v.n_aux = 1;
    a.modalities = RAD_MM_AUDIO;
    a.max_patches = f.program.ctx.max_audio_frames = 2048;
    f.effective.mm_audio_frames = f.rank.mm_audio_frames = 2048;
    a.patch_dim = 16;
    a.merge = 1;
    a.n_embd = 2048;
    /* max_tok 2048. The two encoders share each allocation. */
    constexpr auto media = 16 * MiB + 4 * MiB + 65536 + 8200;
    f.pass.staging += media;
    f.pass.host_late += media;
    f.pass.step_device += media;
    f.facts.staging += media;
    f.read_final();
    const auto result = f.cover();
    REQUIRE(result.candidate);
    const auto& l = result.candidate->layout;
    CHECK_EQ(l.batch, 72422408LL);
    CHECK_EQ(l.mm, 16 * MiB);
    CHECK_EQ(l.pix, 4 * MiB);
    CHECK_EQ(l.crd, 65536);
    CHECK_EQ(l.cu, 8200);
    const auto& n = result.candidate->request.ranks.front();
    CHECK_EQ(n.vram_committed, (30200 + 16 + 4 + 2 + 2) * MiB);
    CHECK_EQ(n.vram_reserved, (30212 + 16 + 4 + 8) * MiB);
    CHECK_EQ(n.vram_pools, 31656854536LL + media + 5 * std::int64_t{sizeof(rad::StepSlot)} + 12);
    CHECK_EQ(result.candidate->extras.base.ordinary_and_bound.pinned, 730985992LL + media);
    v.merge = 0;
    CHECK(!f.cover().candidate);
    v.merge = 4;
    v.patch_dim = INT64_MAX;
    CHECK(!f.cover().candidate);
    v.patch_dim = 16384;   // valid product, no room left for the batch
    CHECK(!f.cover().candidate);
}

TEST(card_cover_rejects_mixed_attempts_and_propagates_base_and_extra_refusals) {
    CoverFixture f, other;
    CHECK(!brt::card_cover(f.placed, other.final, f.extra, f.cover_facts, f.loader).candidate);
    CHECK(!brt::card_cover(f.placed, f.final, other.extra, f.cover_facts, f.loader).candidate);
    CHECK(!brt::card_cover(f.placed, f.final, f.extra, other.cover_facts, f.loader).candidate);
    CHECK(!brt::card_cover(f.placed, f.final, f.extra, f.cover_facts, other.loader).candidate);
    f.final.host.taken = false;
    CHECK_EQ(f.cover().code, std::string("stale-reading"));
    f.final.host.taken = true;
    f.ids.push_back(-1);
    CHECK_EQ(f.cover().code, std::string("invalid-eog"));
}

template<class Change>
bool cover_refuses(Change change) {
    CoverFixture f;
    change(f);
    const auto result = f.cover();
    return !result.candidate && !result.code.empty() && !result.text.empty();
}

TEST(card_cover_requires_allocation_growth_job_and_native_evidence) {
    CHECK(cover_refuses([](auto& f) { f.cover_facts.allocations_complete = false; }));
    CHECK(cover_refuses([](auto& f) { f.cover_facts.growth_bounded = false; }));
    CHECK(cover_refuses([](auto& f) { f.cover_facts.job_isolated = false; }));
    CHECK(cover_refuses([](auto& f) { f.extra.table_miss = brt::CardTableMiss::Unknown; }));
    CHECK(cover_refuses([](auto& f) { f.cover_facts.native_verified = false; }));
    CHECK(cover_refuses([](auto& f) { f.cover_facts.props = nullptr; }));
    CHECK(cover_refuses([](auto& f) { f.cover_facts.owner = 0; }));
    CHECK(cover_refuses([](auto& f) { f.cover_facts.bdf = "0000:03:00.1"; }));
    CHECK(cover_refuses([](auto& f) { f.props.device_id = 3; }));
    CHECK(cover_refuses([](auto& f) { f.props.unified = 1; }));
    CHECK(cover_refuses([](auto& f) { --f.props.vram_bytes; }));
    CHECK(cover_refuses([](auto& f) { --f.props.vram_free; }));
    CHECK(cover_refuses([](auto& f) { f.cover_facts.vmm.reset(); }));
    CHECK(cover_refuses([](auto& f) { f.cover_facts.vmm = false; }));
    CHECK(cover_refuses([](auto& f) { f.cover_facts.granule = 0; }));
    CHECK(cover_refuses([](auto& f) { f.cover_facts.granule = 3 * MiB; }));
    CHECK(cover_refuses([](auto& f) { f.facts.lends = true; }));
    CHECK(cover_refuses([](auto& f) { f.rank.kv_reserve = 1; }));
    CHECK(cover_refuses([](auto& f) { f.pass.card.others_known = false; }));
    CHECK(cover_refuses([](auto& f) { f.facts.queue_bytes = INT64_MAX; }));
    CHECK(cover_refuses([](auto& f) { --f.facts.queue_scratch; }));
    CHECK(cover_refuses([](auto& f) { f.rank.mm_max_patches = 1; }));
    CHECK(cover_refuses([](auto& f) { f.effective.gpu_headroom_mib = -1; }));
    CHECK(cover_refuses([](auto& f) { f.rank.host_headroom_mib = INT64_MAX; }));
}

TEST(card_cover_cold_loader_requires_a_checked_walk_scratch_and_enforced_limits) {
    CHECK(cover_refuses([](auto& f) { f.loader.walk_checked = false; }));
    CHECK(cover_refuses([](auto& f) { f.loader.scratch_checked = false; }));
    CHECK(cover_refuses([](auto& f) { f.loader.limits_enforced = false; }));
    CHECK(cover_refuses([](auto& f) { f.loader.work = {}; }));
    CHECK(cover_refuses([](auto& f) { f.loader.work.reads = 0; }));
    CHECK(cover_refuses([](auto& f) { f.loader.work.widest_strided = INT64_MAX; }));
    CHECK(cover_refuses([](auto& f) { f.loader.work.device_stages = -1; }));
    CHECK(cover_refuses([](auto& f) { f.loader.work.device_stages = 2; }));
    CHECK(cover_refuses([](auto& f) { f.rank.weight_sidecar = "uncovered"; }));
    CHECK(cover_refuses([](auto& f) { ++f.loader.work.scratch; }));
    CHECK(cover_refuses([](auto& f) { f.loader.work.scratch = INT64_MAX - 4095; }));
    /* The peak fits alone, then the combined host sum or job sum overflows. */
    CHECK(cover_refuses([](auto& f) { f.loader.work.scratch = INT64_MAX - 4095 - 8 * GiB; }));
    CHECK(cover_refuses([](auto& f) { f.loader.work.scratch = INT64_MAX - 4095 - 48 * GiB; }));
}

TEST(card_cover_proved_smaller_walk_reduces_only_window_pins) {
    CoverFixture f;
    const auto cold = f.cover();
    REQUIRE(cold.candidate);
    f.loader.work.reads = 2;
    const auto small = f.cover();
    REQUIRE(small.candidate);
    const auto& a = cold.candidate->request.ranks.front();
    const auto& b = small.candidate->request.ranks.front();
    CHECK_EQ(a.pinned - b.pinned, 6 * (64 * MiB + 8192));
    CHECK_EQ(b.pageable, a.pageable);
    CHECK_EQ(b.checkpoint_pin_bound, a.checkpoint_pin_bound);
    CHECK_EQ(small.candidate->loader.new_ring_pins, GiB);
    CHECK(cold.candidate->loader.covers(small.candidate->loader));
    CHECK(!small.candidate->loader.covers(cold.candidate->loader));
}

TEST(card_cover_preserves_hidden_use_queue_reserves_and_stronger_floor) {
    CoverFixture f;
    f.effective.host_headroom_mib = f.rank.host_headroom_mib = 8192;
    f.facts.others_hidden = f.pass.card.others = 64 * MiB;
    f.facts.free = (30200 + 496) * MiB;
    f.props.vram_free = f.facts.free + f.facts.others_hidden;
    const auto exact = f.cover();
    REQUIRE(exact.candidate);
    CHECK_EQ(exact.candidate->policy.floor, 8 * GiB);
    CHECK_EQ(exact.candidate->request.ranks.front().vram_committed, 30200 * MiB);
    --f.props.vram_free;
    --f.facts.free;
    CHECK_EQ(f.cover().code, std::string("insufficient-vram"));
}

/* Fresh tickets on the real Host and CardSession. Card room here is usable
 * space after the native binding has protected its separate policy margin. */
struct CoverSource final : brt::LiveSource {
    brt::Capacity cap;
    int reads = 0;

    explicit CoverSource(const brt::CardCovered& c) {
        const auto& n = c.request.ranks.front();
        const auto pins = n.pinned + n.checkpoint_pin_bound;
        const auto host = pins + n.pageable + n.misc;
        cap = snapshot(host + c.policy.floor, 0, n.vram_committed);
        cap.engine_pinned = 3 * MiB;
        cap.lib_pinned = MiB;
        cap.machine.shared_budget = hb::Bytes::known(3 * GiB + 4 * MiB + pins);
        cap.machine.commit_avail = hb::Bytes::known(host);
        cap.machine.process_commit = GiB;
        cap.machine.job_object = hb::Bytes::known(GiB + host + n.vram_pools);
        cap.job_pin_room = hb::Bytes::known(pins);
    }
    bool read_machine(const brt::CaptureAsk& ask, brt::LiveMachine* out, std::string*) override {
        ++reads;
        out->ticket = ask.ticket;
        out->machine = cap.machine;
        out->pool_backing = cap.pool_backing;
        return true;
    }
    bool read_pins(const brt::CaptureAsk& ask, brt::LivePins* out, std::string*) override {
        ++reads;
        out->ticket = ask.ticket;
        out->engine = hb::Bytes::known(cap.engine_pinned);
        out->lib = hb::Bytes::known(cap.lib_pinned);
        return true;
    }
    bool read_job_room(const brt::CaptureAsk& ask, brt::LiveJobRoom* out, std::string*) override {
        ++reads;
        out->ticket = ask.ticket;
        out->room = cap.job_pin_room;
        return true;
    }
    bool read_cards(const brt::CaptureAsk& ask, brt::LiveCards* out, std::string*) override {
        ++reads;
        out->ticket = ask.ticket;
        out->cards = cap.cards;
        return ask.cards.size() == 1 && ask.cards.front() == 3;
    }
};

TEST(card_cover_session_exact_and_one_byte_short_at_each_independent_limit) {
    for (auto mode : {CardCase::Auto, CardCase::Fixed}) {
        const auto result = CoverFixture(mode).cover();
        REQUIRE(result.candidate);
        const auto& c = *result.candidate;
        MirrorPlatform platform;
        brt::Host host(platform);
        std::string why;
        REQUIRE(host.start(brt::parse_selector(nullptr), &why));
        brt::CardSession session(host);
        CoverSource source(c);
        const auto open = [&] { return session.open(c.request, source, 0, c.policy); };
        auto short_by_one = [&](hb::Bytes& room, const char* code) {
            const auto before = source.reads;
            --room.v;
            const auto denied = open();
            ++room.v;
            CHECK(denied.live.captured && !denied.live.admission.ok && !denied.grant.id);
            CHECK_EQ(denied.live.admission.code, std::string(code));
            CHECK_EQ(source.reads, before + 4);
            CHECK(host.view()->reservations.empty() && host.open_sessions() == 0);
        };
        auto& cap = source.cap;
        short_by_one(cap.machine.shared_budget, "proc-cap");
        short_by_one(cap.machine.ram_avail, "host-floor");
        short_by_one(cap.machine.commit_avail, "commit");
        short_by_one(cap.job_pin_room, "job-limit");
        short_by_one(cap.cards.front().vram_free, "vram");
        short_by_one(cap.machine.job_object, "job-object");
        cap.pool_backing = brt::PoolBacking::VirtualMemory;
        short_by_one(cap.machine.job_object, "job-object");   // no fallback discount
        cap.pool_backing = brt::PoolBacking::Unknown;
        const auto first = open();
        REQUIRE(first.live.admission.ok && first.grant.id && session.accepting(first.grant));
        const auto view = host.view();
        REQUIRE(view && view->reservations.size() == 1 && view->reservations.front().private_card_commit);
        const auto& n = c.request.ranks.front();
        CHECK_EQ(view->totals.pins(), n.pinned + n.checkpoint_pin_bound);
        const auto held = [&](brt::Kind k) { return view->totals.held[static_cast<std::size_t>(k)]; };
        CHECK_EQ(held(brt::Kind::Pageable), n.pageable);
        CHECK_EQ(held(brt::Kind::Misc), 8 * GiB);
        CHECK_EQ(held(brt::Kind::VramReserved), n.vram_reserved);
        CHECK_EQ(held(brt::Kind::VramCommitted), n.vram_committed);
        CHECK_EQ(held(brt::Kind::VramPools), n.vram_pools);
        REQUIRE(session.rollback(first.grant, true) == brt::CardSession::Rollback::Released);
        CHECK(host.open_sessions() == 0 && host.view()->reservations.empty());
        const auto again = open();
        REQUIRE(again.live.admission.ok && again.live.ticket.id > first.live.ticket.id);
        CHECK(again.grant.id != first.grant.id && !session.accepting(first.grant));
        REQUIRE(session.rollback(again.grant, true) == brt::CardSession::Rollback::Released);
        CHECK(host.stop());
    }
}

TEST(card_cover_partial_loader_rollback_requires_free_and_retirement_before_retry) {
    const auto result = CoverFixture{}.cover();
    REQUIRE(result.candidate);
    const auto& c = *result.candidate;
    MirrorPlatform platform;
    brt::Host host(platform);
    std::string why;
    REQUIRE(host.start(brt::parse_selector(nullptr), &why));
    brt::CardSession session(host);
    CoverSource source(c);
    const auto open = [&] { return session.open(c.request, source, 0, c.policy); };
    const auto first = open();
    REQUIRE(first.live.admission.ok);
    const auto g = first.grant;
    const auto initial = host.view()->totals.held;
    const auto ring = c.loader.new_ring_pins;
    REQUIRE(ring == GiB);
    const auto before = source.cap;
    source.cap.engine_pinned += ring;
    source.cap.machine.process_commit += ring;
    source.cap.machine.ram_avail.v -= ring;
    source.cap.machine.commit_avail.v -= ring;
    source.cap.job_pin_room.v -= ring;
    REQUIRE(session.realize(g, brt::Kind::Pinned, ring, "upload-ring"));
    CHECK(session.rollback(g, false) == brt::CardSession::Rollback::Refused);
    REQUIRE(session.rollback(g, true) == brt::CardSession::Rollback::NeedsRetire);
    CHECK(!open().live.admission.ok && source.reads == 4);
    CHECK(!session.retire(g, {true, false}));
    source.cap = before;
    REQUIRE(session.unback(g, brt::Kind::Pinned, ring, "upload-ring-freed"));
    REQUIRE(session.retire(g, {true, true}));
    CHECK(host.view()->reservations.empty());
    const auto retry = open();
    REQUIRE(retry.live.admission.ok && retry.live.ticket.id > first.live.ticket.id);
    CHECK(host.view()->totals.held == initial);
    CHECK(!session.accepting(g) && source.reads == 8);
    REQUIRE(session.rollback(retry.grant, true) == brt::CardSession::Rollback::Released);
    CHECK(host.open_sessions() == 0 && host.view()->reservations.empty());
    CHECK(host.stop());
}

TEST(card_cover_routed_margin_refuses_without_rewriting_the_placement) {
    // Synthetic geometry with the attempt's aggregate room. No claim about
    // the individual media requests, dynamic loans or real growth coverage.
    CoverFixture f(CardCase::Fixed);
    f.program.route_table = f.buffer("routes", RAD_I32, {5, 9});
    auto& v = f.program.encoder;
    v.modalities = RAD_MM_IMAGE;
    v.max_patches = f.program.ctx.max_enc_patches = 4096;
    f.effective.mm_max_patches = f.rank.mm_max_patches = 4096;
    v.patch_dim = 512;
    v.merge = 4;
    v.n_embd = 1024;
    v.n_aux = 0;  // 50 MiB batch + 4 + 4 + 2 + 2 MiB media after rounding
    f.cover_facts.vmm = true;
    f.cover_facts.granule = 2 * MiB;
    f.program.scratch_regions = 2;
    f.facts.n_queues = 3;
    f.facts.queue_bytes = 13369344;
    f.props.n_cu = 32;
    f.facts.queue_scratch = 160 * MiB;
    f.props.vram_bytes = f.facts.capacity = f.pass.card.vram = 32624 * MiB;
    f.props.vram_free = f.facts.free = 33076047872LL;
    f.requested.gpu_memory_mib = f.effective.gpu_memory_mib = f.rank.gpu_memory_mib = 11422;
    f.effective.gpu_headroom_mib = f.rank.gpu_headroom_mib = 21202;
    const auto refused = f.cover();
    CHECK(!refused.candidate);
    CHECK_EQ(refused.code, std::string("insufficient-vram"));
    CHECK(refused.text.find("33093320704 free bytes") != std::string::npos);
    CHECK(refused.text.find("short by 17272832 bytes") != std::string::npos);
    CHECK(refused.text.find("at most 8088 MiB") != std::string::npos);
    CHECK_EQ(f.requested.gpu_memory_mib, 11422);
    CHECK_EQ(f.effective.gpu_headroom_mib, 21202);
    CHECK_EQ(f.rank.vram_weights_mib, 8105);
    CHECK_EQ(f.rank.vram_kv_mib, 821);
    CHECK_EQ(f.plan.vram_budget, 8105 * MiB);
    f.props.vram_free = f.facts.free = 33093320704LL;
    const auto exact = f.cover();
    REQUIRE(exact.candidate);
    CHECK_EQ(exact.candidate->device_margin, 22456565760LL);
    CHECK_EQ(exact.candidate->request.ranks.front().vram_committed, 10636754944LL);
    --f.props.vram_free;
    --f.facts.free;
    CHECK(!f.cover().candidate);
    f.cover_facts.growth_bounded = false;
    CHECK_EQ(f.cover().code, std::string("incomplete-coverage"));
}

TEST(card_cover_replan_keeps_granules_and_the_ordinary_threshold) {
    using brt::detail::cover_replan;
    // Four MiB of other requests, two MiB of margin. A one MiB
    // allocation needs two MiB of room even on a larger-granule card.
    const auto small = cover_replan(8 * MiB, 2 * MiB, 12 * MiB, 5 * MiB, 8 * MiB);
    REQUIRE(small);
    CHECK_EQ(small->max_weights_mib, 1);
    CHECK_EQ(small->minimum_free, 14 * MiB);
    CHECK_EQ(small->shortfall, 6 * MiB);
    const auto none = cover_replan(8 * MiB - 1, 2 * MiB, 12 * MiB, 5 * MiB, 8 * MiB);
    REQUIRE(none);
    CHECK_EQ(none->max_weights_mib, 0);
    const auto ordinary = cover_replan(12 * MiB - 1, 2 * MiB, 10 * MiB, 5 * MiB, 0);
    REQUIRE(ordinary);
    CHECK_EQ(ordinary->shortfall, 1);
    CHECK_EQ(ordinary->max_weights_mib, 4);
}

TEST(card_cover_replan_never_infers_a_deficit_from_invalid_or_fitting_inputs) {
    using brt::detail::cover_replan;
    CHECK(!cover_replan(33089417216LL, 325320704, 31669092352LL, 17203 * MiB, 2 * MiB));
    CHECK(!cover_replan(12 * MiB, 2 * MiB, 10 * MiB, 5 * MiB, 0));
    CHECK(!cover_replan(-1, 2 * MiB, 10 * MiB, 5 * MiB, 0));
    CHECK(!cover_replan(0, INT64_MAX, 10 * MiB, 5 * MiB, 0));
    CHECK(!cover_replan(0, 2 * MiB, 10 * MiB - 1, 5 * MiB, 0));
    CHECK(!cover_replan(0, 2 * MiB, 10 * MiB, 5 * MiB - 1, 0));
    CHECK(!cover_replan(0, 2 * MiB, 10 * MiB, 5 * MiB, 3 * MiB));
    CHECK(!cover_replan(0, 2 * MiB, 4 * MiB, 5 * MiB, 0));
}
#endif  // _WIN32

}  // namespace

RAD_TEST_MAIN()
