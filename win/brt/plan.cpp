/* plan.cpp -- Brilliance Runtime (BRT) W2: the dry plan from the engine's plan figures (plan.h).
 *
 * The arithmetic is not repeated here: the candidate is Ledger::plan (hb::admit through the
 * ledger), the references are place/host_admit.h's host_admit with hb::planning_cap, as the engine's
 * expert_tier_admission calls it, and os/job_limit.h's job_limit_verdict, as admit_pool_commit calls
 * it. This file only maps the figures onto each, once, and (engine_inputs)
 * builds the figures from the engine's own settings and plans the way bring-up builds plan_fig_. */
#include "brt/plan.h"

#include <algorithm>
#include <climits>
#include <cstddef>

#include "../../core/place/host_admit.h"

namespace brl::brt {
namespace {

namespace hb = rad::hb;

bool add(std::int64_t& sum, std::int64_t v) {
    if (v < 0 || sum > INT64_MAX - v) return false;
    sum += v;
    return true;
}

bool refuse(DryPlan* p, const char* code, const std::string& text) {
    p->ok = false;
    p->code = code;
    p->text = text;
    return false;
}

std::string rank_field(int rank, const char* what) {
    return "ranks[" + std::to_string(rank) + "]." + what;
}

/* The code inside hb::refusal's "host memory check [code]: ..." text. */
std::string code_of(const std::string& why) {
    const auto a = why.find('[');
    const auto b = why.find(']', a == std::string::npos ? 0 : a);
    if (a == std::string::npos || b == std::string::npos || b <= a + 1) return why.empty() ? "" : "unrecognized";
    return why.substr(a + 1, b - a - 1);
}

/* PlanInputs::store's entry for `rank`, or nullptr when it has none. */
const StoreSize* store_of(const PlanInputs& in, int rank) {
    const auto it = std::find_if(in.store.begin(), in.store.end(),
                                 [&](const StoreSize& s) { return s.rank == rank; });
    return it == in.store.end() ? nullptr : &*it;
}

/* "" when every PlanInputs::store entry names a rank of the figures once, with a size that is not
 * negative; else what is wrong. */
std::string store_entries_wrong(const PlanInputs& in, const rad::ppc::PlanFigures& f) {
    for (std::size_t i = 0; i < in.store.size(); ++i) {
        const StoreSize& s = in.store[i];
        const std::string who = "the RAM store size for rank " + std::to_string(s.rank);
        const auto same = [&](const rad::ppc::RankFigures& r) { return r.rank == s.rank; };
        if (std::none_of(f.ranks.begin(), f.ranks.end(), same))
            return who + " names a rank the figures do not hold";
        for (std::size_t j = 0; j < i; ++j)
            if (in.store[j].rank == s.rank) return who + " appears twice";
        if (s.known && s.bytes < 0) return who + " is negative";
    }
    return "";
}

/* PlanInputs::vram_pools' entry for `rank`, or nullptr when it has none. */
const VramPools* pools_entry(const PlanInputs& in, int rank) {
    const auto it = std::find_if(in.vram_pools.begin(), in.vram_pools.end(),
                                 [&](const VramPools& v) { return v.rank == rank; });
    return it == in.vram_pools.end() ? nullptr : &*it;
}

/* "" when every PlanInputs::vram_pools entry names a rank of the figures once, with a size that is
 * not negative; else what is wrong. */
std::string pool_entries_wrong(const PlanInputs& in, const rad::ppc::PlanFigures& f) {
    for (std::size_t i = 0; i < in.vram_pools.size(); ++i) {
        const VramPools& v = in.vram_pools[i];
        const std::string who = "the card pools for rank " + std::to_string(v.rank);
        const auto same = [&](const rad::ppc::RankFigures& r) { return r.rank == v.rank; };
        if (std::none_of(f.ranks.begin(), f.ranks.end(), same))
            return who + " name a rank the figures do not hold";
        for (std::size_t j = 0; j < i; ++j)
            if (in.vram_pools[j].rank == v.rank) return who + " appear twice";
        if (v.known && v.bytes < 0) return who + " are negative";
    }
    return "";
}

/* PlanInputs::vram's entry for `rank`, or nullptr when it has none. */
const VramFigure* vram_entry(const PlanInputs& in, int rank) {
    const auto it = std::find_if(in.vram.begin(), in.vram.end(), [&](const VramFigure& v) { return v.rank == rank; });
    return it == in.vram.end() ? nullptr : &*it;
}

/* "" when every PlanInputs::vram entry names a rank of the figures once, with a size that is not
 * negative; else what is wrong. */
std::string vram_entries_wrong(const PlanInputs& in, const rad::ppc::PlanFigures& f) {
    for (std::size_t i = 0; i < in.vram.size(); ++i) {
        const VramFigure& v = in.vram[i];
        const std::string who = "the committed VRAM for rank " + std::to_string(v.rank);
        const auto same = [&](const rad::ppc::RankFigures& r) { return r.rank == v.rank; };
        if (std::none_of(f.ranks.begin(), f.ranks.end(), same))
            return who + " names a rank the figures do not hold";
        for (std::size_t j = 0; j < i; ++j)
            if (in.vram[j].rank == v.rank) return who + " appears twice";
        if (v.known && v.bytes < 0) return who + " is negative";
        if (!v.known && v.bytes != 0) return who + " is not recorded but carries a size";
    }
    return "";
}

/* A rank's card pools (weights pool and KV budget): 1 with *out set from its known entry, or from
 * the recorded figures (weights_pool_bytes > 0); 0 when neither says; -1 with *why when the recorded
 * figures are negative or pass int64, or disagree with the entry. Without a recorded weights pool,
 * a recorded KV budget (kv_budget_bytes > 0) still bounds the entry from below: pools smaller than
 * it disagree with the figures too. */
int rank_pools(const PlanInputs& in, const rad::ppc::RankFigures& r, std::int64_t* out, std::string* why) {
    const bool recorded = r.weights_pool_bytes > 0;
    std::int64_t rec = 0;
    if (recorded && (!add(rec, r.weights_pool_bytes) || !add(rec, r.kv_budget_bytes))) {
        *why = rank_field(r.rank, "vram_pools") + " from the recorded figures is negative or passes int64";
        return -1;
    }
    const VramPools* e = pools_entry(in, r.rank);
    if (e && e->known) {
        if (recorded && e->bytes != rec) {
            *why = "rank " + std::to_string(r.rank) + "'s card pools (" + std::to_string(e->bytes) +
                   ") are not its recorded weights pool and KV budget (" + std::to_string(rec) + ")";
            return -1;
        }
        if (!recorded && e->bytes < r.kv_budget_bytes) {
            *why = "rank " + std::to_string(r.rank) + "'s card pools (" + std::to_string(e->bytes) +
                   ") are less than its recorded KV budget (" + std::to_string(r.kv_budget_bytes) +
                   "), which they include";
            return -1;
        }
        *out = e->bytes;
        return 1;
    }
    if (!recorded) return 0;
    *out = rec;
    return 1;
}

}  // namespace

bool to_request(const PlanInputs& in, DryPlan* p) {
    p->requested = in.requested;
    if (!in.figures) return refuse(p, "no-figures", "no plan figures: the engine did not plan this load");
    const rad::ppc::PlanFigures& f = *in.figures;
    p->effective = {f.shape, f.world, static_cast<int>(f.ranks.size())};
    if (f.ranks.empty()) return refuse(p, "not-planned", "the plan figures hold no rank");
    if (in.requested.world > 0 && in.requested.world != f.world)
        return refuse(p, "layout-mismatch", "the figures are for tp " + std::to_string(f.world) +
                                                ", the launch asked for tp " + std::to_string(in.requested.world));
    p->layout_changed = (!in.requested.shape.empty() && in.requested.shape != f.shape) ||
                        (in.requested.ranks > 0 && in.requested.ranks != p->effective.ranks);
    if (in.staging_pins < 0 || in.relay_scratch < 0 || f.pins < 0 || f.ram_store < 0 || f.prefix_tier < 0 ||
        (in.checkpoint_pins.known && in.checkpoint_pins.bytes < 0) ||
        (in.activation_pins.known && in.activation_pins.bytes < 0))
        return refuse(p, "invalid", "a plan figure is negative");
    if (in.kv_mirror != KvMirror::NoStream && in.kv_mirror != KvMirror::Unrecorded)
        return refuse(p, "invalid", "the KV-stream mirror's state is not one of its values");

    const std::string wrong = store_entries_wrong(in, f);
    if (!wrong.empty()) return refuse(p, "invalid", wrong);
    const std::string pools_wrong = pool_entries_wrong(in, f);
    if (!pools_wrong.empty()) return refuse(p, "invalid", pools_wrong);
    const std::string vram_wrong = vram_entries_wrong(in, f);
    if (!vram_wrong.empty()) return refuse(p, "invalid", vram_wrong);

    Request& req = p->request;
    req.what = "dry plan (" + f.shape + ", tp " + std::to_string(f.world) + ")";
    std::int64_t pools = 0, ram_shares = 0, ram_experts = 0, ram_planned = 0;
    std::vector<int> unrecorded;
    std::vector<int> seen;
    for (const auto& r : f.ranks) {
        if (std::find(seen.begin(), seen.end(), r.rank) != seen.end())
            return refuse(p, "invalid", "rank " + std::to_string(r.rank) + " appears twice in the figures");
        seen.push_back(r.rank);
        if (!r.planned)
            return refuse(p, "not-planned", "the planner did not run for rank " + std::to_string(r.rank) +
                                                (f.refusal.empty() ? std::string() : ": " + f.refusal));
        TierCost t;
        t.rank = r.rank;
        const auto sel = std::find_if(in.cards.begin(), in.cards.end(),
                                      [&](const SelectedRank& s) { return s.rank == r.rank; });
        if (sel != in.cards.end()) t.card = sel->card;
        if (t.card < 0) p->unknowns.push_back({rank_field(r.rank, "card"), "card-not-selected"});
        t.pinned = r.pool_budget;
        t.pageable = r.ram_budget;
        t.tier_vram = r.vram;
        t.tier_pool = r.pool;
        t.tier_ram = r.ram;
        t.tier_drive = r.drive;
        t.tier_mapped = r.mapped;
        std::int64_t vram = 0;
        /* A missing device budget is allowed. An invalid sum must not erase a known charge. */
        for (const auto bytes : {r.weights_pool_bytes, r.kv_budget_bytes, r.arena_and_scratch_bytes,
                                 r.batch_and_tier_staging_bytes, r.expert_prefetch_bytes}) {
            if (bytes < 0)
                return refuse(p, "invalid", rank_field(r.rank, "vram") + " has a negative byte count");
            if (!add(vram, bytes))
                return refuse(p, "overflow", rank_field(r.rank, "vram") + " exceeds int64");
        }
        /* Recorded by the figures (one card, on a device) or by the rank's entry (a recorded 0
         * included); both, they must agree. Neither: not recorded, carried to the request as such
         * (RankNeed::vram_committed_known false), never as a 0 the grant would read as no VRAM. */
        const bool recorded = r.weights_pool_bytes > 0;
        const VramFigure* ve = vram_entry(in, r.rank);
        if (ve && ve->known) {
            if (ve->bytes < vram || (recorded && ve->bytes != vram))
                return refuse(p, "invalid", "rank " + std::to_string(r.rank) + "'s committed VRAM (" +
                                                std::to_string(ve->bytes) + ") is not its recorded figures' (" +
                                                std::to_string(vram) + ")");
            t.vram_known = true;
            t.vram_committed = ve->bytes;
        } else if (recorded) {
            t.vram_known = true;
            t.vram_committed = vram;
        }
        if (!t.vram_known) {
            p->unknowns.push_back({rank_field(r.rank, "vram"), "vram-figures-not-recorded"});
            p->vram_unrecorded.push_back(r.rank);
        }
        /* The card pools as a commit charge (admit_pool_commit), apart from the card's room. */
        std::string pools_why;
        const int pools_state = rank_pools(in, r, &t.vram_pools, &pools_why);
        if (pools_state < 0) return refuse(p, "invalid", pools_why);
        t.vram_pools_known = pools_state > 0;
        if (t.vram_known && t.vram_pools_known && t.vram_committed < t.vram_pools)
            return refuse(p, "invalid", rank_field(r.rank, "vram") + " is smaller than its card pools");
        if (!t.vram_pools_known) p->unknowns.push_back({rank_field(r.rank, "vram_pools"), "vram-pools-not-recorded"});
        if (!add(pools, r.pool_budget) || !add(ram_shares, r.ram_budget) || !add(ram_experts, r.ram))
            return refuse(p, "invalid", "rank " + std::to_string(r.rank) + " has a negative or overflowing budget");
        /* The allocated store, from the rank's plan: aligned, and every held unit, so never less than
         * the expert payload the figures say it holds. Not recorded is said, never guessed. */
        const StoreSize* st = store_of(in, r.rank);
        if (st && st->known) {
            if (st->bytes < r.ram)
                return refuse(p, "invalid", "rank " + std::to_string(r.rank) + "'s allocated RAM store (" +
                                                std::to_string(st->bytes) + ") is less than the experts it holds (" +
                                                std::to_string(r.ram) + ")");
            if (!add(ram_planned, st->bytes))
                return refuse(p, "overflow", "the ranks' allocated RAM store passes int64");
            t.store_known = true;
            t.store_bytes = st->bytes;
        } else {
            unrecorded.push_back(r.rank);
        }
        /* The tiers are inside the budgets; a tier past its budget means the figures do not hold
         * what this adapter assumes, so it is said, not charged a second time. */
        if (r.pool > r.pool_budget)
            p->unknowns.push_back({rank_field(r.rank, "tier_pool"), "tier-outside-pool-budget"});
        if (r.ram > 0 && r.ram > r.ram_budget && f.ram_store < r.ram)
            p->unknowns.push_back({rank_field(r.rank, "tier_ram"), "tier-outside-ram-store"});
        p->tiers.push_back(t);
    }
    /* Pins the figures do not carry: not recorded is said, and the pin charge is then a lower bound. */
    for (const auto& [field, fig] : {std::pair<const char*, const PinFigure*>{"checkpoint_pins", &in.checkpoint_pins},
                                     std::pair<const char*, const PinFigure*>{"activation_pins", &in.activation_pins}})
        if (!fig->known) {
            p->unknowns.push_back({field, "pin-not-recorded"});
            p->pins_lower_bound = true;
            req.pins_unrecorded.push_back(field);   /* carried: reserve() refuses a lower bound */
        }
    /* The KV-stream host mirror, where KV streaming is possible: configure_kv pins it after the
     * plan and no figure sizes it, so it is said and nothing is charged for it -- never a 0, never
     * an estimate. The verdict is the one without it; the grant is refused. */
    if (in.kv_mirror == KvMirror::Unrecorded) {
        p->unknowns.push_back({"kv_mirror_pins", "pin-not-recorded"});
        p->pins_lower_bound = true;
        req.pins_unrecorded.push_back("kv_mirror_pins");
    }
    if (in.generator_staging_unrecorded) {
        p->unknowns.push_back({"generator_staging_pins", "pin-not-recorded"});
        p->pins_lower_bound = true;
        req.pins_unrecorded.push_back("generator_staging_pins");
    }
    req.pins_lower_bound = p->pins_lower_bound;
    /* Once a process: the towers (f.pins less every pool), the staging, the prefix tier and the
     * recorded checkpoint and arena pins, all pinned; the rest of the store, the relayout inputs and
     * the allowance. They land on the first rank's line. */
    if (f.pins < pools)
        return refuse(p, "invalid", "the process's pins (" + std::to_string(f.pins) +
                                        ") are less than its ranks' pools (" + std::to_string(pools) + ")");
    std::int64_t once_pins = f.pins - pools;
    if (!add(once_pins, in.staging_pins) || !add(once_pins, f.prefix_tier) ||
        (in.checkpoint_pins.known && !add(once_pins, in.checkpoint_pins.bytes)) ||
        (in.activation_pins.known && !add(once_pins, in.activation_pins.bytes)))
        return refuse(p, "overflow", "the process's pins overflow");
    p->process_pins = once_pins;
    p->store_budget = f.ram_store;
    p->store_experts = ram_experts;
    /* Without every rank's allocated store the second admission's charge is not known: the payload
     * is a lower bound, and the shares can read 0 where a store was charged. Refused, not guessed. */
    if (!unrecorded.empty()) {
        std::string ranks;
        for (int r : unrecorded) {
            p->unknowns.push_back({rank_field(r, "store_bytes"), "store-size-not-recorded"});
            ranks += (ranks.empty() ? "" : ", ") + std::to_string(r);
        }
        return refuse(p, "store-unknown", "the allocated RAM store of rank " + ranks +
                                              " is not recorded, so the admission from the plans cannot be charged");
    }
    /* The store once, at the largest of its budget (the admission before the pools), the ranks'
     * shares, and what the ranks' plans allocate (the admission from the plans): the larger total,
     * never one added to another, so neither engine call is undercharged and no byte is charged
     * twice. The ranks' shares are on their own lines; the rest is on the first. */
    p->store_planned = ram_planned;
    p->store_planned_known = true;
    p->store_charged = std::max({f.ram_store, ram_planned, ram_shares});
    const std::int64_t store_rest = p->store_charged - ram_shares;
    if (ram_shares > f.ram_store)
        p->unknowns.push_back({"ram_store", "rank-shares-exceed-store-budget"});
    if (ram_planned > f.ram_store)
        p->unknowns.push_back({"ram_store", "planned-store-exceeds-budget"});
    TierCost& first = p->tiers.front();
    if (!add(first.pinned, once_pins) || !add(first.pageable, store_rest) || !add(first.pageable, in.relay_scratch))
        return refuse(p, "overflow", "the process's host figures overflow");
    first.misc = rad::kHostMiscAllowance;
    for (const auto& t : p->tiers) {
        RankNeed n;
        n.rank = t.rank;
        n.card = t.card;
        n.pinned = t.pinned;
        n.pageable = t.pageable;
        n.misc = t.misc;
        n.vram_committed = t.vram_committed;
        n.vram_committed_known = t.vram_known;   /* not recorded: no grant reads it as 0 */
        n.vram_pools = t.vram_pools;
        n.vram_pools_known = t.vram_pools_known;
        req.ranks.push_back(n);
    }
    p->ok = true;
    return true;
}

namespace {

/* to_request, then `decide` (Ledger::plan for a session, or Ledger::preflight) on the request, then
 * the verdict and each unverified card copied out: dry_plan's and dry_preflight's one body. */
template <class Decide>
DryPlan dry_decide(const Ledger& ledger, const PlanInputs& in, Decide decide) {
    DryPlan p;
    p.generation = ledger.generation();
    p.epoch = ledger.epoch();
    if (!to_request(in, &p)) return p;
    p.admission = decide(p.request);
    p.ok = p.admission.ok;
    p.code = p.admission.code;
    p.text = p.admission.text;
    /* Each card the estimate could not verify, with the ledger's reason; -1 is no identified card
     * (the rank's own card-not-selected says which rank). reserve() refuses on any of them. */
    const auto& cards = p.admission.unverified_cards;
    const auto& reasons = p.admission.unverified_reasons;
    for (std::size_t i = 0; i < cards.size(); ++i)
        p.unknowns.push_back({cards[i] < 0 ? std::string("cards[unidentified].vram_free")
                                           : "cards[pci-bus:" + std::to_string(cards[i]) + "].vram_free",
                              i < reasons.size() ? reasons[i] : std::string("vram-not-read")});
    return p;
}

}  // namespace

DryPlan dry_plan(const Ledger& ledger, SessionId session, const PlanInputs& in, const Capacity& snapshot,
                 const hb::Policy& policy) {
    return dry_decide(ledger, in,
                      [&](const Request& req) { return ledger.plan(session, req, snapshot, policy); });
}

DryPlan dry_preflight(const Ledger& ledger, const PlanInputs& in, const Capacity& snapshot,
                      const hb::Policy& policy) {
    return dry_decide(ledger, in, [&](const Request& req) { return ledger.preflight(req, snapshot, policy); });
}

namespace {

ReferenceVerdict not_comparable(const char* why) {
    ReferenceVerdict v;
    v.comparable = false;
    v.why = why;
    return v;
}

/* host_admit on the figures, as expert_tier_admission builds it: its ram_store is the store's budget, or
 * with `planned_store` the sum of the ranks' allocated store, PlanInputs::store (the call "from the
 * plans", whose ram is the sum of Plan::ram_bytes). */
ReferenceVerdict reference_with(const PlanInputs& in, const Capacity& snapshot, const hb::Policy& policy,
                                bool planned_store) {
    if (!in.figures) return not_comparable("no plan figures");
    const rad::ppc::PlanFigures& f = *in.figures;
    const hb::Snapshot& m = snapshot.machine;
    /* host_admit reads -1 as "unreadable": an unbounded reading has no legacy form. */
    if (m.ram_avail.state == hb::State::Unbounded || m.commit_avail.state == hb::State::Unbounded)
        return not_comparable("the snapshot's RAM or commit reading is unbounded; the reference takes byte counts");
    std::int64_t store = 0;
    if (!planned_store) {
        store = f.ram_store;
    } else {
        if (!store_entries_wrong(in, f).empty())
            return not_comparable("a RAM store size is not one per rank of the figures");
        for (const auto& r : f.ranks) {
            const StoreSize* st = store_of(in, r.rank);
            if (!st || !st->known)
                return not_comparable("a rank's allocated RAM store is not recorded; "
                                      "its expert payload is not the store");
            if (st->bytes < r.ram) return not_comparable("a rank's allocated RAM store is less than its experts");
            if (!add(store, st->bytes)) return not_comparable("the ranks' allocated store is negative or overflows");
        }
    }
    /* host_admit adds its inputs without a check: a figure it would wrap has no reference form. */
    std::int64_t pinned_now = 0, pins = 0, pageable = 0, misc = rad::kHostMiscAllowance, peak = 0;
    if (f.ram_store < 0 || !add(pinned_now, snapshot.engine_pinned) || !add(pinned_now, snapshot.lib_pinned) ||
        !add(pins, f.pins) || !add(pins, in.staging_pins) || !add(pageable, store) ||
        !add(pageable, in.relay_scratch) || !add(misc, f.prefix_tier) || !add(peak, pins) || !add(peak, pageable) ||
        !add(peak, misc))
        return not_comparable("a figure is negative or the reference's sums pass int64");
    ReferenceVerdict v;
    rad::HostAdmitIn a;
    a.avail = m.ram_avail.state == hb::State::Known ? m.ram_avail.v : -1;
    a.commit_avail = m.commit_avail.state == hb::State::Known ? m.commit_avail.v : -1;
    a.pinned_now = pinned_now;   /* process_host_pins(): every pin, a library's in full */
    a.pins = pins;               /* planned_pins */
    a.ram_store = store;
    a.relay_scratch = in.relay_scratch;
    a.misc = misc;
    a.floor = policy.floor;
    const hb::Cap cap = hb::planning_cap(m, policy);   /* current_planning_cap() on this snapshot */
    a.pin_cap = hb::to_legacy_cap(cap.bytes);
    const rad::HostAdmitOut o = rad::host_admit(a, cap);
    v.ok = o.ok;
    v.peak = o.peak;
    v.why = o.why;
    v.code = o.ok ? "" : code_of(o.why);
    return v;
}

}  // namespace

ReferenceVerdict reference(const PlanInputs& in, const Capacity& snapshot, const hb::Policy& policy) {
    return reference_with(in, snapshot, policy, false);
}

ReferenceVerdict reference_from_plans(const PlanInputs& in, const Capacity& snapshot, const hb::Policy& policy) {
    return reference_with(in, snapshot, policy, true);
}

ReferenceVerdict reference_job(const PlanInputs& in, const rad::JobMemoryLimit& limit, const Capacity& snapshot,
                               bool vram_charged) {
    if (!in.figures) return not_comparable("no plan figures");
    const rad::ppc::PlanFigures& f = *in.figures;
    /* The engine checks the binding limit against this process's own commit: a snapshot that
     * carries another limit is not the same decision. */
    if (snapshot.machine.job_object != hb::from_pin_limit(limit.binding()))
        return not_comparable("the snapshot's job object is not this limit's binding one "
                              "(the smaller of the job's and the process's)");
    if (snapshot.pool_backing != PoolBacking::Unknown &&
        (snapshot.pool_backing == PoolBacking::HipMalloc) != vram_charged)
        return not_comparable("the snapshot's pool backing is not the engine's");
    if (!pool_entries_wrong(in, f).empty()) return not_comparable("a card pool entry is not one per rank of the figures");
    /* admit_pool_commit: prefix tier + batch staging + towers + every rank's pool. */
    std::int64_t pins = 0, vram = 0;
    if (!add(pins, f.pins) || !add(pins, in.staging_pins) || !add(pins, f.prefix_tier))
        return not_comparable("a pin figure is negative or the pins pass int64");
    if (vram_charged)
        for (const auto& r : f.ranks) {
            std::int64_t bytes = 0;
            std::string why;
            const int state = rank_pools(in, r, &bytes, &why);
            if (state < 0) return not_comparable("a rank's card pools are inconsistent or pass int64");
            if (state == 0)
                return not_comparable("a rank's card pools are not recorded; the engine charges every rank's");
            if (!add(vram, bytes)) return not_comparable("the ranks' card pools pass int64");
        }
    /* job_limit_verdict adds them without a check. */
    std::int64_t need = std::max<std::int64_t>(snapshot.machine.process_commit, 0);
    if (!add(need, vram) || !add(need, pins)) return not_comparable("the job's commit sum passes int64");
    const rad::JobLimitVerdict jv =
        rad::job_limit_verdict(limit, snapshot.machine.process_commit, vram, pins, vram_charged);
    ReferenceVerdict v;
    v.ok = !jv.refuse;
    v.peak = vram + pins;
    if (jv.refuse) {
        v.why = jv.message;
        v.code = code_of(jv.message);
    }
    return v;
}

ReferenceVerdict production_reference(const PlanInputs& in, const ProductionStart& start, const Capacity& snapshot,
                                      const hb::Policy& policy) {
    if (!in.figures) return not_comparable("no plan figures");
    const rad::ppc::PlanFigures& f = *in.figures;
    if (in.staging_pins < 0 || in.relay_scratch < 0 || f.pins < 0 || f.ram_store < 0)
        return not_comparable("a figure is negative");
    /* The engine passes the relayout scratch exactly when it has expert tiers; a store without it
     * cannot say which path the engine takes. */
    if (f.ram_store > 0 && in.relay_scratch == 0)
        return not_comparable("a RAM store without the relayout scratch: the inputs do not say whether "
                              "the engine takes the expert-tier path");
    const bool expert_tiers = in.relay_scratch > 0;

    /* expert_tier_admission: before the pools on every such start, and from the plans before the
     * store on one that loads. Both must admit; the first refusal is the start's. */
    if (expert_tiers || start.plan_only) {
        ReferenceVerdict first = reference(in, snapshot, policy);
        first.path = "host-admission";
        if (!first.comparable || !first.ok || start.plan_only) return first;
        ReferenceVerdict second = reference_from_plans(in, snapshot, policy);
        second.path = first.path;
        if (!second.comparable || !second.ok) return second;
        first.peak = std::max(first.peak, second.peak);
        return first;
    }

    /* A dense start without --plan-only: no host admission of its peak (no allowance, no floor on
     * the load, no commit check). Only the batch staging, on a device, is asked lockable_room. */
    ReferenceVerdict v;
    if (start.host_device || in.staging_pins == 0) {
        v.checked = false;
        v.path = "none";
        v.why = std::string("a dense start without --plan-only ") +
                (start.host_device ? "on the host device" : "with no batch staging") +
                " makes no host-memory check of the load (engine_bringup.cpp); this is neither an admission "
                "nor a refusal";
        return v;
    }
    v.path = "staging-only";
    const hb::Snapshot& m = snapshot.machine;
    if (m.ram_avail.state == hb::State::Unbounded)
        return not_comparable("the snapshot's RAM reading is unbounded; lockable_room takes a byte count");
    std::int64_t held = 0, sum = 0;
    const std::int64_t margin = std::max(policy.floor, rad::kHostRamFloor);   /* lockable_room's margin: the floor */
    if (!add(held, snapshot.engine_pinned) || !add(held, snapshot.lib_pinned) || !add(sum, f.pins) ||
        !add(sum, in.staging_pins) || !add(sum, margin) || !add(sum, held))
        return not_comparable("a figure is negative or the staging check's sums pass int64");
    v.peak = in.staging_pins;
    auto refused = [&](hb::Reason why, const std::string& text) {
        v.ok = false;
        v.why = hb::refusal(why, "step batch staging, before the pools: " + text);
        v.code = hb::reason_code(why);
        return v;
    };
    /* lockable_room(staging, still = the pools and towers, margin = the floor, mlocks false): the
     * Available test, then the planning cap against every live pin (process_host_pins). */
    if (m.ram_avail.state == hb::State::Unknown)
        return refused(hb::Reason::UnknownRam, "available physical memory cannot be read");
    if (!hb::fits(m.ram_avail, margin, f.pins, in.staging_pins))
        return refused(hb::Reason::HostFloor, "Available less the pools still to pin and the floor cannot hold it");
    const hb::Cap cap = hb::planning_cap(m, policy);
    if (cap.bytes.state == hb::State::Unknown)
        return refused(cap.reason, "cannot verify the pin limit for the visible devices");
    if (cap.bytes.state == hb::State::Known && !hb::fits(cap.bytes, held, f.pins, in.staging_pins))
        return refused(cap.reason, "the planning cap less the live pins and the pools cannot hold it");
    v.ok = true;
    return v;
}

ReferenceVerdict reference_recorded(const PlanInputs& in, const RecordedAdmission& a, const Capacity& snapshot,
                                    const hb::Policy& policy, std::string* inconsistent) {
    if (inconsistent) inconsistent->clear();
    /* Not comparable, on the path the recorded call took. */
    const auto not_recorded_match = [](const char* why) {
        ReferenceVerdict v = not_comparable(why);
        v.path = "host-admission";
        return v;
    };
    if (!in.figures) return not_recorded_match("no plan figures");
    if (!a.taken) return not_recorded_match("no host admission was recorded");
    const rad::ppc::PlanFigures& f = *in.figures;
    const hb::Snapshot& m = snapshot.machine;

    /* The charges the inputs make at the recorded call's stage. */
    std::int64_t pins = 0, misc = rad::kHostMiscAllowance, store = 0, live = 0;
    if (in.relay_scratch < 0 || !add(pins, f.pins) || !add(pins, in.staging_pins) || !add(misc, f.prefix_tier) ||
        !add(live, snapshot.engine_pinned) || !add(live, snapshot.lib_pinned))
        return not_recorded_match("a figure is negative or the recorded admission's sums pass int64");
    if (!a.from_the_plans) {
        if (f.ram_store < 0) return not_recorded_match("the RAM store's budget is negative");
        store = f.ram_store;
    } else {
        if (!store_entries_wrong(in, f).empty())
            return not_recorded_match("a RAM store size is not one per rank of the figures");
        for (const auto& r : f.ranks) {
            const StoreSize* st = store_of(in, r.rank);
            if (!st || !st->known)
                return not_recorded_match("a rank's allocated RAM store is not recorded; the admission from the "
                                          "plans charged the ranks' allocations");
            if (!add(store, st->bytes)) return not_recorded_match("the ranks' allocated store is negative or overflows");
        }
    }
    if (a.pins != pins || a.misc != misc || a.relay_scratch != in.relay_scratch || a.ram_store != store)
        return not_recorded_match(a.from_the_plans
                                      ? "the recorded admission from the plans charged other figures than these inputs"
                                      : "the recorded admission before the pools charged other figures than these inputs");
    if (a.pinned_now != live) return not_recorded_match("the recorded admission's live pins are not the snapshot's");
    if (hb::reading(a.avail) != m.ram_avail || hb::reading(a.commit_avail) != m.commit_avail)
        return not_recorded_match("the recorded admission's Available or commit reading is not the snapshot's");
    const hb::Cap snap_cap = hb::planning_cap(m, policy);
    if (a.pin_cap != hb::to_legacy_cap(a.cap.bytes) || snap_cap.bytes != a.cap.bytes || snap_cap.reason != a.cap.reason)
        return not_recorded_match("the recorded admission's planning cap is not the snapshot's under this policy");
    if (a.floor != policy.floor) return not_recorded_match("the recorded admission's floor is not the policy's");

    /* host_admit adds its inputs without a check: a figure it would wrap has no reference form. */
    std::int64_t peak = 0;
    if (a.pinned_now < 0 || !add(peak, a.pins) || !add(peak, a.ram_store) || !add(peak, a.relay_scratch) ||
        !add(peak, a.misc))
        return not_recorded_match("a recorded figure is negative or the admission's sums pass int64");
    rad::HostAdmitIn x;
    x.avail = a.avail;
    x.commit_avail = a.commit_avail;
    x.pin_cap = a.pin_cap;
    x.pinned_now = a.pinned_now;
    x.pins = a.pins;
    x.ram_store = a.ram_store;
    x.relay_scratch = a.relay_scratch;
    x.misc = a.misc;
    x.floor = a.floor;
    const rad::HostAdmitOut o = rad::host_admit(x, a.cap);   /* the engine's own planning cap */
    if (o.ok != a.ok || (!o.ok && o.why != a.why)) {
        if (inconsistent) *inconsistent = "host_admit on the recorded admission's inputs does not give its verdict";
        return not_recorded_match("the recorded verdict is not host_admit's on the recorded inputs");
    }
    ReferenceVerdict v;
    v.ok = o.ok;
    v.peak = o.peak;
    v.why = o.why;
    v.code = o.ok ? "" : code_of(o.why);
    v.path = "host-admission";
    return v;
}

Comparison compare(const ReferenceVerdict& ref, const DryPlan& cand) {
    Comparison c;
    c.reference_code = ref.code;
    c.candidate_code = cand.code;
    c.reference_checked = ref.checked;
    if (!ref.comparable) {
        c.difference = "reference not comparable: " + ref.why;
        return c;
    }
    if (!ref.checked) {
        /* Never an admission: the reference path asked nothing of the host. */
        c.difference = "reference made no host-memory check (" + (ref.path.empty() ? std::string("none") : ref.path) +
                       "), candidate " + (cand.ok ? "admits" : "refuses [" + cand.code + "]");
        return c;
    }
    c.agree = ref.ok == cand.ok && ref.code == cand.code;
    if (!c.agree)
        c.difference = std::string("reference ") + (ref.ok ? "admits" : "refuses [" + ref.code + "]") + ", candidate " +
                       (cand.ok ? "admits" : "refuses [" + cand.code + "]");
    return c;
}

/* ------------------------------------------------------------------ from the engine's own types */

namespace {

constexpr std::int64_t kMiB = std::int64_t{1} << 20;

bool mib_bytes(std::int64_t mib, std::int64_t* out) {
    if (mib < 0 || mib > (INT64_MAX >> 20)) return false;
    *out = mib * kMiB;
    return true;
}

bool hex_digits(const std::string& s, std::size_t at, std::size_t n) {
    if (at + n > s.size()) return false;
    for (std::size_t i = at; i < at + n; ++i) {
        const char c = s[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) return false;
    }
    return true;
}

int hex_value(const std::string& s, std::size_t at, std::size_t n) {
    int v = 0;
    for (std::size_t i = at; i < at + n; ++i) {
        const char c = s[i];
        v = v * 16 + (c <= '9' ? c - '0' : (c | 0x20) - 'a' + 10);
    }
    return v;
}

const char* yes_no(bool b) { return b ? "true" : "false"; }

/* The reported settings, as text, in kPlanSettingKeys' order. */
std::vector<std::string> setting_values(const SettingsFacts& s) {
    return {std::to_string(s.tp),
            yes_no(s.process_per_card),
            std::to_string(s.max_ctx),
            std::to_string(s.max_seqs),
            std::to_string(s.host_pool_total_mib),
            std::to_string(s.expert_ram_mib),
            yes_no(s.weights_disk_tier),
            yes_no(s.weights_file_relayout),
            std::to_string(s.prefix_cache_mib),
            std::to_string(s.vram_weights_mib),
            std::to_string(s.vram_kv_mib)};
}

std::string given_of(const SettingsFacts& s, const std::string& key) {
    for (const auto& g : s.given)
        if (g.first == key) return g.second;
    return "";
}

bool fail(EngineInputs* e, const char* code, const std::string& text) {
    e->ok = false;
    e->code = code;
    e->text = text;
    return false;
}

std::string rank_text(int rank) { return "rank " + std::to_string(rank); }

/* `built` against the engine's own plan_fig_: "" when they hold the same inputs, else the first
 * field that differs. The verdict fields (admitted, refusal, proc_cap, avail, job_*) and the context
 * figures are not inputs and are not compared. */
std::string recorded_differs(const rad::ppc::PlanFigures& built, const rad::ppc::PlanFigures& rec) {
    auto num = [](const char* what, std::int64_t a, std::int64_t b) {
        return a == b ? std::string() : std::string(what) + " " + std::to_string(a) + " recorded " + std::to_string(b);
    };
    if (built.shape != rec.shape) return "shape " + built.shape + " recorded " + rec.shape;
    for (const auto& d : {num("world", built.world, rec.world), num("pins", built.pins, rec.pins),
                                num("prefix_tier", built.prefix_tier, rec.prefix_tier),
                                num("ram_store", built.ram_store, rec.ram_store),
                                num("ranks", static_cast<std::int64_t>(built.ranks.size()),
                                    static_cast<std::int64_t>(rec.ranks.size()))})
        if (!d.empty()) return d;
    for (std::size_t i = 0; i < built.ranks.size(); ++i) {
        const auto& a = built.ranks[i];
        const auto& b = rec.ranks[i];
        const std::string who = "ranks[" + std::to_string(i) + "].";
        if (a.planned != b.planned) return who + "planned " + yes_no(a.planned) + " recorded " + yes_no(b.planned);
        for (const std::string& d :
             {num("rank", a.rank, b.rank), num("pool_budget", a.pool_budget, b.pool_budget),
              num("vram", a.vram, b.vram), num("pool", a.pool, b.pool), num("ram", a.ram, b.ram),
              num("drive", a.drive, b.drive), num("mapped", a.mapped, b.mapped),
              num("units_vram", a.units_vram, b.units_vram), num("units_off", a.units_off, b.units_off),
              num("ram_budget", a.ram_budget, b.ram_budget)})
            if (!d.empty()) return who + d;
        if (!a.bdf.empty() && !b.bdf.empty() && a.bdf != b.bdf) return who + "bdf " + a.bdf + " recorded " + b.bdf;
        /* VRAM budgets are compared where both sides have them (bring-up records them on one card,
         * on a device); a side without them is filled from the other by the caller. */
        if (a.weights_pool_bytes > 0 && b.weights_pool_bytes > 0)
            for (const std::string& d :
                 {num("weights_pool_bytes", a.weights_pool_bytes, b.weights_pool_bytes),
                  num("kv_budget_bytes", a.kv_budget_bytes, b.kv_budget_bytes),
                  num("arena_and_scratch_bytes", a.arena_and_scratch_bytes, b.arena_and_scratch_bytes),
                  num("batch_and_tier_staging_bytes", a.batch_and_tier_staging_bytes, b.batch_and_tier_staging_bytes),
                  num("expert_prefetch_bytes", a.expert_prefetch_bytes, b.expert_prefetch_bytes)})
                if (!d.empty()) return who + d;
    }
    return "";
}

bool build(const EngineFacts& f, EngineInputs* e) {
    if (!f.has_effective) return fail(e, "bad-view", "no resolved settings: the view names no effective Config");
    if (f.ranks.empty()) return fail(e, "bad-view", "the view holds no rank");
    const SettingsFacts& eff = f.effective;
    const SettingsFacts& req = (f.has_requested && !f.same_settings) ? f.requested : eff;

    /* Identity and settings: values only, no credential, no directory. */
    e->identity.model = model_label(eff.model);
    e->identity.revision = eff.revision;
    e->identity.served_name = eff.served_name;
    e->identity.profile = model_label(f.profile);
    if (!f.has_requested || f.same_settings)
        e->unknowns.push_back({"settings.requested", "requested-not-captured"});
    const auto rv = setting_values(req);
    const auto ev = setting_values(eff);
    for (std::size_t i = 0; i < std::size(kPlanSettingKeys); ++i) {
        Setting s;
        s.key = kPlanSettingKeys[i];
        s.requested = rv[i];
        s.effective = ev[i];
        s.source = given_of(eff, s.key);
        s.changed = rv[i] != ev[i];
        e->settings.push_back(std::move(s));
    }

    /* The layouts: requested from the launch's settings, effective from where this process runs
     * (a job's rank process has ppc_rank >= 0 and holds that one rank). */
    const bool ppc = eff.ppc_rank >= 0;
    e->requested = {req.process_per_card ? "ppc" : "one", req.tp, req.process_per_card ? 1 : req.tp};
    if (eff.tp < 1) return fail(e, "inconsistent", "the resolved tp is " + std::to_string(eff.tp));
    if (ppc) {
        if (f.ranks.size() != 1 || f.ranks.front().rank != eff.ppc_rank || eff.ppc_rank >= eff.tp)
            return fail(e, "inconsistent", "a process-per-card rank process holds rank " +
                                               std::to_string(eff.ppc_rank) + " of tp " + std::to_string(eff.tp) +
                                               " alone; the view holds " + std::to_string(f.ranks.size()) + " rank(s)");
    } else if (f.ranks.size() != static_cast<std::size_t>(eff.tp)) {
        return fail(e, "inconsistent", "one process holds every rank of tp " + std::to_string(eff.tp) +
                                           "; the view holds " + std::to_string(f.ranks.size()));
    }

    const bool expert_tiers = eff.weights_file_relayout || eff.expert_ram_mib > 0;
    if (f.tower_pins < 0 || f.staging_pins < 0 || f.relay_scratch < 0 ||
        (f.checkpoint_pins.known && f.checkpoint_pins.bytes < 0) ||
        (f.activation_pins.known && f.activation_pins.bytes < 0))
        return fail(e, "invalid", "a shared pin or the relayout scratch is negative");
    if (f.kv_mirror != KvMirror::NoStream && f.kv_mirror != KvMirror::Unrecorded)
        return fail(e, "invalid", "the KV-stream mirror's state is not one of its values");
    e->checkpoint_pins = f.checkpoint_pins;
    e->activation_pins = f.activation_pins;
    e->kv_mirror = f.kv_mirror;
    if (expert_tiers && f.relay_scratch == 0)
        return fail(e, "inconsistent", "the file tier is on but the relayout scratch is not given");
    if (!expert_tiers && f.relay_scratch > 0)
        return fail(e, "inconsistent", "a relayout scratch is given without the file tier");
    e->staging_pins = f.staging_pins;
    e->generator_staging_unrecorded = f.generator_staging_unrecorded;
    e->relay_scratch = f.relay_scratch;

    rad::ppc::PlanFigures& fig = e->figures;
    fig.shape = ppc ? "ppc" : "one";
    fig.world = eff.tp;
    std::int64_t store_mib_bytes = 0, prefix = 0;
    if (!mib_bytes(eff.expert_ram_mib, &store_mib_bytes) || !mib_bytes(eff.prefix_cache_mib, &prefix))
        return fail(e, "overflow", "expert-ram-mib or prefix-cache-mib is negative or passes int64 in bytes");
    fig.prefix_tier = prefix;
    const auto nl = static_cast<std::int64_t>(f.ranks.size());
    if (store_mib_bytes > INT64_MAX / nl) return fail(e, "overflow", "the RAM store's budget passes int64");
    fig.ram_store = nl * store_mib_bytes;   /* bring-up: ranks x expert-ram-mib, after the fit decision */
    std::int64_t pins = 0;

    std::vector<int> seen_ranks;
    std::vector<std::pair<int, int>> seen_bus;   /* bus, rank */
    for (const RankFacts& r : f.ranks) {
        const std::string who = rank_text(r.rank);
        if (!r.has_settings || !r.has_plan) return fail(e, "bad-view", who + " has no settings or no plan");
        if (r.rank < 0 || r.rank >= eff.tp) return fail(e, "inconsistent", who + " is outside tp " + std::to_string(eff.tp));
        if (std::find(seen_ranks.begin(), seen_ranks.end(), r.rank) != seen_ranks.end())
            return fail(e, "inconsistent", who + " appears twice");
        seen_ranks.push_back(r.rank);
        if (r.plan_rank != r.rank || r.plan_world != eff.tp)
            return fail(e, "inconsistent", who + "'s plan is for rank " + std::to_string(r.plan_rank) + " of " +
                                               std::to_string(r.plan_world));
        std::int64_t pool = 0, rank_store = 0;
        if (!mib_bytes(r.settings.host_pool_total_mib, &pool) || !mib_bytes(r.settings.expert_ram_mib, &rank_store))
            return fail(e, "overflow", who + "'s host pool or expert-ram-mib is negative or passes int64 in bytes");
        /* The planner sets ram_budget from the rank's expert-ram-mib; the fit sets both, its drop
         * clears both. A plan that disagrees was read before that decision. */
        if (r.ram_budget != rank_store)
            return fail(e, "inconsistent", who + "'s plan holds a " + std::to_string(r.ram_budget) +
                                               "-byte RAM store budget, its settings " + std::to_string(rank_store) +
                                               ": the plan was read before the fit decision");
        for (int i = 0; i < 5; ++i)
            if (r.tier_bytes[i] < 0 || r.tier_units[i] < 0) return fail(e, "invalid", who + " has a negative tier");
        if (r.ram_bytes < 0) return fail(e, "invalid", who + "'s RAM store is negative");
        if (r.ram_bytes > r.ram_budget)
            return fail(e, "inconsistent", who + "'s RAM store (" + std::to_string(r.ram_bytes) + ") passes its budget (" +
                                               std::to_string(r.ram_budget) + ")");
        if (r.ram_bytes < r.tier_bytes[2])
            return fail(e, "inconsistent", who + "'s RAM store (" + std::to_string(r.ram_bytes) +
                                               ") is less than the experts it holds (" + std::to_string(r.tier_bytes[2]) + ")");

        rad::ppc::RankFigures rf;
        rf.rank = r.rank;
        rf.planned = r.planned;
        rf.pool_budget = pool;
        rf.vram = r.tier_bytes[0];
        rf.pool = r.tier_bytes[1];
        rf.ram = r.tier_bytes[2];
        rf.drive = r.tier_bytes[3];
        rf.mapped = r.tier_bytes[4];
        rf.units_vram = r.tier_units[0];
        rf.units_off = 0;
        for (int i = 1; i < 5; ++i)
            if (!add(rf.units_off, r.tier_units[i])) return fail(e, "overflow", who + "'s units pass int64");
        rf.ram_budget = r.ram_budget;
        rf.bdf = r.bdf;
        if (r.device.known) {
            std::int64_t w = 0, kv = 0;
            if (!mib_bytes(r.settings.vram_weights_mib, &w) || !mib_bytes(r.settings.vram_kv_mib, &kv))
                return fail(e, "overflow", who + "'s VRAM budgets pass int64 in bytes");
            if (r.device.arena_and_scratch < 0 || r.device.batch_and_tier_staging < 0 || r.device.expert_prefetch < 0)
                return fail(e, "invalid", who + " has a negative VRAM figure");
            rf.weights_pool_bytes = w;
            rf.kv_budget_bytes = kv;
            rf.arena_and_scratch_bytes = r.device.arena_and_scratch;
            rf.batch_and_tier_staging_bytes = r.device.batch_and_tier_staging;
            rf.expert_prefetch_bytes = r.device.expert_prefetch;
            /* Recorded for this rank on any layout, a 0 included: the figures alone say "recorded"
             * only with a weights pool, so a rank that commits nothing would read as unrecorded. */
            std::int64_t total = 0;
            if (!add(total, w) || !add(total, kv) || !add(total, r.device.arena_and_scratch) ||
                !add(total, r.device.batch_and_tier_staging) || !add(total, r.device.expert_prefetch))
                return fail(e, "overflow", who + "'s committed VRAM passes int64");
            e->vram.push_back({r.rank, true, total});
        }
        /* The card pools as admit_pool_commit reads them from rank_cfg_, on every layout. */
        std::int64_t card_pools = 0, kv_pool = 0;
        if (!mib_bytes(r.settings.vram_weights_mib, &card_pools) || !mib_bytes(r.settings.vram_kv_mib, &kv_pool) ||
            !add(card_pools, kv_pool))
            return fail(e, "overflow", who + "'s VRAM budgets pass int64 in bytes");
        e->vram_pools.push_back({r.rank, true, card_pools});
        if (!add(pins, pool)) return fail(e, "overflow", "the ranks' pools pass int64");

        /* The card: read, never guessed; one rank a bus; the launcher's selection held. */
        const CardRead card = read_card(r.bdf);
        if (card.bus < 0) {
            e->unknowns.push_back({"ranks[" + std::to_string(r.rank) + "].card", card.reason});
        } else {
            if (r.selected_bus >= 0 && r.selected_bus != card.bus)
                return fail(e, "inconsistent", who + " runs on pci-bus:" + std::to_string(card.bus) +
                                                   ", the launcher selected pci-bus:" + std::to_string(r.selected_bus));
            for (const auto& [bus, other] : seen_bus)
                if (bus == card.bus)
                    return fail(e, "card-duplicate", who + " and " + rank_text(other) + " both read pci-bus:" +
                                                         std::to_string(bus));
            seen_bus.emplace_back(card.bus, r.rank);
        }
        e->cards.push_back({r.rank, card.bus});
        if (r.planned) e->store.push_back({r.rank, true, r.ram_bytes});
        fig.ranks.push_back(std::move(rf));
    }
    if (!add(pins, f.tower_pins)) return fail(e, "overflow", "the process's pins pass int64");
    fig.pins = pins;   /* bring-up: every rank's pool plus the towers, not the staging */

    if (f.recorded) {
        const std::string d = recorded_differs(fig, *f.recorded);
        if (!d.empty()) return fail(e, "inconsistent", "the engine's recorded plan figures differ: " + d);
        for (std::size_t i = 0; i < fig.ranks.size(); ++i) {
            auto& a = fig.ranks[i];
            const auto& b = f.recorded->ranks[i];
            if (a.weights_pool_bytes > 0 || b.weights_pool_bytes <= 0) continue;
            std::int64_t w = 0, kv = 0;
            const SettingsFacts& rs = f.ranks[i].settings;
            if (!mib_bytes(rs.vram_weights_mib, &w) || !mib_bytes(rs.vram_kv_mib, &kv) || w != b.weights_pool_bytes ||
                kv != b.kv_budget_bytes)
                return fail(e, "inconsistent", rank_text(a.rank) + "'s recorded VRAM budgets are not its settings'");
            a.weights_pool_bytes = b.weights_pool_bytes;
            a.kv_budget_bytes = b.kv_budget_bytes;
            a.arena_and_scratch_bytes = b.arena_and_scratch_bytes;
            a.batch_and_tier_staging_bytes = b.batch_and_tier_staging_bytes;
            a.expert_prefetch_bytes = b.expert_prefetch_bytes;
            a.integrated = b.integrated;
        }
    }
    e->ok = true;
    return true;
}

}  // namespace

CardRead read_card(const std::string& bdf) {
    CardRead c;
    if (bdf.empty()) {
        c.reason = "card-not-read";
        return c;
    }
    /* dddd:bb:dd.f, as the HIP backend writes it ("%04x:%02x:%02x.%x"). */
    if (bdf.size() != 12 || bdf[4] != ':' || bdf[7] != ':' || bdf[10] != '.' || !hex_digits(bdf, 0, 4) ||
        !hex_digits(bdf, 5, 2) || !hex_digits(bdf, 8, 2) || bdf[11] < '0' || bdf[11] > '7') {
        c.reason = "card-address-unparsed";
        return c;
    }
    if (hex_value(bdf, 0, 4) != 0) {
        c.reason = "card-domain-not-zero";   /* pci-bus:N names a bus of domain 0 only */
        return c;
    }
    c.bus = hex_value(bdf, 5, 2);
    return c;
}

std::string model_label(const std::string& model) {
    /* A repository id is "owner/name": one '/', no drive, no backslash, no leading dot or slash, and
     * not a .rad file (a relative path such as "models/x.rad" keeps only its file name). */
    const auto slash = model.find('/');
    const bool rad_file = model.size() >= 4 && model.compare(model.size() - 4, 4, ".rad") == 0;
    const bool repo_id = !rad_file && slash != std::string::npos && slash > 0 &&
                         model.find('/', slash + 1) == std::string::npos &&
                         model.find('\\') == std::string::npos && model.find(':') == std::string::npos &&
                         model[0] != '.' && slash + 1 < model.size();
    if (repo_id) return model;
    const auto cut = model.find_last_of("/\\");
    std::string tail = cut == std::string::npos ? model : model.substr(cut + 1);
    const auto drive = tail.find(':');   /* "C:model.rad" */
    return drive == std::string::npos ? tail : tail.substr(drive + 1);
}

PlanInputs EngineInputs::view() const & {
    PlanInputs in;
    in.figures = &figures;
    in.requested = requested;
    in.cards = cards;
    in.staging_pins = staging_pins;
    in.generator_staging_unrecorded = generator_staging_unrecorded;
    in.relay_scratch = relay_scratch;
    in.store = store;
    in.vram_pools = vram_pools;
    in.vram = vram;
    in.checkpoint_pins = checkpoint_pins;
    in.activation_pins = activation_pins;
    in.kv_mirror = kv_mirror;
    return in;
}

bool bound(const PlanInputs& in, const EngineInputs& owner) { return in.figures == &owner.figures; }

EngineInputs engine_inputs(const EngineFacts& facts) {
    EngineInputs e;
    build(facts, &e);
    return e;
}

namespace {

/* engine_inputs' refusal as the plan's (nothing asked of the ledger), else `plan_view` on its view
 * with its unknowns first: the EngineInputs dry_plan's and dry_preflight's one body. */
template <class PlanView>
DryPlan dry_engine(const Ledger& ledger, const EngineInputs& in, PlanView plan_view) {
    if (!in.ok) {
        DryPlan p;
        p.generation = ledger.generation();
        p.epoch = ledger.epoch();
        p.requested = in.requested;
        p.code = in.code;
        p.text = in.text;
        p.unknowns = in.unknowns;
        return p;
    }
    const PlanInputs view = in.view();
    DryPlan p = plan_view(view);
    p.unknowns.insert(p.unknowns.begin(), in.unknowns.begin(), in.unknowns.end());
    return p;
}

}  // namespace

DryPlan dry_plan(const Ledger& ledger, SessionId session, const EngineInputs& in, const Capacity& snapshot,
                 const hb::Policy& policy) {
    return dry_engine(ledger, in, [&](const PlanInputs& view) {
        return dry_plan(ledger, session, view, snapshot, policy);
    });
}

DryPlan dry_preflight(const Ledger& ledger, const EngineInputs& in, const Capacity& snapshot,
                      const hb::Policy& policy) {
    return dry_engine(ledger, in,
                      [&](const PlanInputs& view) { return dry_preflight(ledger, view, snapshot, policy); });
}

}  // namespace brl::brt
