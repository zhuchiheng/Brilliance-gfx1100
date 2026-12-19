/* One synchronous startup, one serving lifetime. No replacement grant.
 * Rank workers borrow immutable tokens until the engine joins them. */
#pragma once

#include "brt/rank_session.h"
#include "brt/rank_budget.h"
#include "brt/rank_tiers.h"

#include <atomic>

namespace brl::brt {

class RankHold {
public:
    // Independent, synchronized allocation inventory from the bound mover.
    // Complete includes verified absence. Visible means the actual bytes have
    // entered the live budget readings. Neither follows from a successful fill.
    struct PageBacking {
        RankSession::Rank owner;
        rank_tiers::Backing live{};
        std::int64_t held = -1;
        bool complete = false, visible = false;
    };
    struct PageFree {
        RankSession::Rank owner;
        // The inventory must cover failed/partial allocations and prove
        // cancellation even on a never-started rank.
        bool last_use = false, joined = false, verified_empty = false;
        // Recorded at actual free, including every retained input slot.
        // Pool release remains part of ordinary device/pin settlement.
        rank_tiers::Range store, bounce;
        std::array<rank_tiers::Range, rank_tiers::workers> inputs{};
    };

private:
    using Grant = RankSession::Grant;
    struct Charge {
        Kind kind;
        const char* name;
        std::int64_t bytes = 0;
    };
    struct Line {
        RankSession::Rank token;
        Charge device{Kind::VramCommitted, "device"};
        Charge job{Kind::VramPools, "ordinary"};
        Charge pool{Kind::Pinned, "host-pool"};
        Charge store{Kind::Pinned, "checkpoint"};
        Charge context{Kind::Pinned, "rank-context"};
        Charge other{Kind::VramCommitted, "rank-setup"};
        Charge shared{Kind::Pinned, "shared-setup"};
        Charge experts{Kind::Pageable, "expert-store"};
        Charge relay{Kind::Pageable, "expert-inputs"};
        Charge bounce{Kind::Pageable, "expert-bounce"};
    };

    // The ledger has one fungible pageable balance per rank. Freeze the
    // partition before capture and never use a residual balance as evidence.
    enum class Pages {
        Off, Blocked, Admitted, Published, Filling, Frozen, Posting, Backed, Held, Swept, HeldSwept, Settling
    };
    // Only the owner writes. Cold workers may poll active() during startup.
    std::atomic<Pages> pages_{Pages::Off};
    std::optional<rank_tiers::Pair> plan_;
    std::optional<rank_ngram::Budget> mapped_budget_;
    std::array<RankNeed, 2> needs_{};
    std::array<rank_tiers::Backing, 2> live_{};
    std::array<const void*, 2> movers_{};  // compare only while both are alive
    std::array<const void*, 2> inventories_{};  // nonmoving trackers, borrowed through last use
    std::int64_t sweep_ = 0;
    bool threaded_job_ = false;
    const Host& host_;
    RankSession session_;
    SessionId pending_ = 0;
    Grant grant_;
    std::array<Line, 4> lines_{};
    bool used_ = false, started_ = false, closing_ = false, checkpoint_done_ = false;

    bool post(Line& l, Charge& c, std::int64_t bytes) {
        if (pages_ == Pages::Settling || c.bytes || bytes <= 0 ||
            !session_.realize(l.token, c.kind, bytes, c.name)) return false;
        c.bytes = bytes;
        return true;
    }

    bool page_grant_matches(const LiveAdmission& live) const {
        if (grant_.size() != 2 || !live.captured || live.admission.id != grant_.id() ||
            live.admission.generation != grant_.generation()) return false;
        const auto view = host_.view();
        for (const auto& r : view->reservations) {
            if (r.id != grant_.id() || r.session != grant_.session() ||
                r.generation != grant_.generation()) continue;
            if (r.state != ResState::Held || r.lines.size() != 2 || !r.sections.empty() ||
                r.private_card_commit || bool(r.threaded_job_id) != threaded_job_ ||
                (threaded_job_ && r.threaded_job_id != live.capacity.threaded_job.id)) return false;
            for (std::size_t i = 0; i < 2; ++i) {
                const auto& n = needs_[i];
                const auto& l = r.lines[i];
                if (l.rank != n.rank || l.card != n.card || lines_[i].token.bus() != n.card ||
                    l.vram_pools_unknown || l.checkpoint_bound != n.checkpoint_pin_bound ||
                    !l.receipts.empty() || !l.released_keys.empty() || !l.checkpoint_event.empty() ||
                    l.held != std::array<std::int64_t, kKinds>{
                        n.pinned + n.checkpoint_pin_bound, n.pageable, n.misc,
                        n.vram_committed, n.vram_reserved, n.vram_pools}) return false;
            }
            return true;
        }
        return false;
    }

    bool pages_freed(std::span<const PageFree> proof) const {
        if (pages_ == Pages::Off) return proof.empty();
        if (proof.size() != 2 || grant_.size() != 2) return false;
        const auto same = [](rank_tiers::Range a, rank_tiers::Range b) {
            return a.base == b.base && a.bytes == b.bytes;
        };
        for (std::size_t i = 0; i < 2; ++i) {
            const auto& f = proof[i];
            if (f.owner != lines_[i].token || !f.last_use || !f.joined || !f.verified_empty)
                return false;
            // Before a complete snapshot the independent inventory must
            // also settle every partial allocation, even on a failed fill.
            const auto& b = live_[i];
            if (b.pool.base && (!same(f.store, b.store) || !same(f.bounce, b.bounce) ||
                !std::equal(f.inputs.begin(), f.inputs.end(), b.inputs.begin(), same))) return false;
        }
        return true;
    }

    // Publish ownership before any fallible verification or logging.
    template<class Open>
    LiveAdmission capture(Open&& invoke) {
        auto result = invoke(session_, std::exchange(pending_, 0));
        grant_ = result.grant;
        for (std::size_t i = 0; i < grant_.size(); ++i)
            lines_[i].token = RankSession::rank(grant_, static_cast<int>(i));
        return std::move(result.live);
    }

public:
    explicit RankHold(Host& host) : host_(host), session_(host) {}
    bool provision() {
        if (std::exchange(used_, true)) return false;
        pending_ = session_.provision();
        return pending_ != 0;
    }
    template<class Open>
    LiveAdmission open(Open&& invoke) {
        if (!pending_ || grant_.id() || pages_ != Pages::Off) return {};
        return capture(invoke);
    }

    // Opt in on the final request. Charge the private copy and pass that
    // exact request to RankProbe::open once, preserving the engine's job
    // policy. Require BOTH admission.ok and active() before any allocation.
    // A mismatched grant remains owned for cleanup, never usable for setup.
    template<class Open>
    [[nodiscard]] LiveAdmission open_pages(Request request, rank_tiers::Pair&& plan,
                                           std::int64_t sweep, Open&& invoke) {
        if (!pending_ || grant_.id() || pages_ != Pages::Off) return {};
        pages_ = Pages::Blocked;
        if (request.private_card_commit || !request.sections.empty() ||
            (request.private_threaded_commit && !threaded_commit_shape(request)) ||
            !rank_tiers::charge(plan, request.ranks, sweep)) {
            LiveAdmission refusal;
            refusal.admission.code = "invalid";
            refusal.admission.text = "invalid expert tier price or sweep";
            return refusal;
        }
        return capture_pages(request, std::move(plan), sweep, std::forward<Open>(invoke));
    }

    // Keep ordinary open_pages unable to grant mapped layouts. Refresh
    // guard, owners, layout, arena and scratch before the sole live call.
    template<class File, class Open>
    [[nodiscard]] LiveAdmission open_mapped_pages(thread_budget::MappedPrice&& price,
            const rank_ngram::Rank& first, const rank_ngram::Rank& second,
            const File& file, rank_ngram::Main main, Open&& invoke) {
        if (!pending_ || grant_.id() || pages_ != Pages::Off) return {};
        pages_ = Pages::Blocked;
        auto& p = price.pages_;
        const auto* proof = p.plan.mapped_table();
        if (!proof || !threaded_commit_shape(p.request)) return {};
        const auto fresh = rank_tiers::inspect(first, second, file, rank_tiers::Phase::Plan, *proof, main);
        if (!fresh || *fresh != p.plan || proof->budget(file, main, first, second) != price.table_) return {};
        mapped_budget_ = price.table_;
        return capture_pages(p.request, std::move(p.plan), p.sweep,
            [&](RankSession& session, SessionId sid, const Request& request) {
                return invoke(session, sid, request, std::as_const(price.policy_));
            });
    }

private:
    template<class Open>
    LiveAdmission capture_pages(const Request& request, rank_tiers::Pair&& plan,
                                std::int64_t sweep, Open&& invoke) {
        plan_.emplace(std::move(plan));
        std::copy_n(request.ranks.begin(), 2, needs_.begin());
        threaded_job_ = request.private_threaded_commit;
        sweep_ = sweep;
        auto live = capture([&](RankSession& session, SessionId sid) {
            return invoke(session, sid, std::as_const(request));
        });
        if (live.admission.ok && granted() && page_grant_matches(live)) pages_ = Pages::Admitted;
        return live;
    }
public:
    const rank_tiers::Pair* page_plan() const { return plan_ ? &*plan_ : nullptr; }

    bool granted() const { return grant_.id() != 0; }
    bool active() const {
        const auto phase = pages_.load();
        return granted() && phase != Pages::Blocked && phase != Pages::Posting &&
               phase != Pages::Settling && session_.accepting(grant_);
    }
    bool matches(std::size_t i, int rank, int device) const {
        if (i >= grant_.size()) return false;
        const auto* b = lines_[i].token.binding();
        return b && rank == b->rank && device == b->device;
    }
    // The ledger names a bus. Before accepting a page grant also compare
    // its immutable launch token to the entire final device identity.
    bool page_binding(std::size_t i, const RankSession::Binding& actual) const {
        if (pages_ != Pages::Admitted || !active() || i >= needs_.size()) return false;
        const auto& owner = lines_[i].token;
        const auto* binding = owner.binding();
        return binding && owner == RankSession::rank(grant_, static_cast<int>(i)) &&
               owner.index() == actual.rank && owner.bus() == needs_[i].card &&
               matches(i, actual.rank, actual.device) && binding->bdf == actual.bdf;
    }
    // Called after a successful whole allocation and verified owner delta.
    // The job and physical receipts are deliberately independent.
    bool backed(std::size_t i, std::int64_t bytes, std::int64_t host) {
        if (i >= grant_.size() || host < 0) return false;
        if (plan_ && (pages_ != Pages::Admitted || bytes != needs_[i].vram_pools ||
                      (host && host != (*plan_)[i].pinned_pool))) return false;
        auto& l = lines_[i];
        return post(l, l.device, bytes) && post(l, l.job, bytes) &&
               (!host || post(l, l.pool, host));
    }
    bool deferred_pool(std::size_t i, std::int64_t bytes) {
        return i < grant_.size() && (!plan_ || (pages_ == Pages::Admitted &&
               lines_[i].job.bytes && bytes == (*plan_)[i].pinned_pool)) &&
               post(lines_[i], lines_[i].pool, bytes);
    }
    RankSession::Rank token(std::size_t i) const {
        return i < grant_.size() ? lines_[i].token : RankSession::Rank{};
    }
    bool context(std::size_t i, std::int64_t bytes) {
        return i < grant_.size() && active() &&
               (!mapped_budget_ || (i < 2 && bytes >= mapped_budget_->arena[i])) &&
               (!bytes || post(lines_[i], lines_[i].context, bytes));
    }
    bool setup(std::size_t i, std::int64_t bytes) {
        return i < grant_.size() && started_ && post(lines_[i], lines_[i].other, bytes);
    }
    bool shared(std::int64_t total) {
        if (!started_ || !active() || total <= 0) return false;
        for (const auto& l : lines_)
            for (const auto* c : {&l.pool, &l.store, &l.context}) {
                if (c->bytes > total) return false;
                total -= c->bytes;
            }
        return post(lines_[0], lines_[0].shared, total);
    }
    // After both metadata walks, before the first fill. Re-run the
    // publication checks here so a plan cannot stand in for publication.
    template<class File, class Mover>
    [[nodiscard]] bool publish_pages(const rank_tiers::Rank& first, const rank_tiers::Rank& second,
                                     const File& file, const Mover& a, const Mover& b) {
        return publish_checked(a, b, [&] {
            return rank_tiers::inspect(first, second, file, rank_tiers::Phase::Published);
        });
    }
    template<class File, class Mover>
    [[nodiscard]] bool publish_mapped_pages(const rank_ngram::Rank& first, const rank_ngram::Rank& second,
            const File& file, rank_ngram::Main main, Mover& a, Mover& b) {
        if (!plan_ || !plan_->mapped_table() || !mapped_budget_ ||
            a.residency() != &first.residency || b.residency() != &second.residency) return false;
        const auto& table = *plan_->mapped_table();
        rank_ngram::Budget actual;
        if (!table.kept(file) || !rank_ngram::detail::arena(first, table.geometry(), actual) ||
            !rank_ngram::detail::arena(second, table.geometry(), actual) ||
            actual.arena != mapped_budget_->arena || actual.offsets != mapped_budget_->offsets) return false;
        return publish_checked(a, b, [&] {
            return rank_tiers::inspect(first, second, file, rank_tiers::Phase::Published,
                                       *plan_->mapped_table(), main);
        });
    }
private:
    template<class Mover, class Inspect>
    bool publish_checked(const Mover& a, const Mover& b, Inspect inspect) {
        if (pages_ != Pages::Admitted || !active() || std::addressof(a) == std::addressof(b) ||
            a.ram_store_bytes() || b.ram_store_bytes()) return false;
        for (std::size_t i = 0; i < 2; ++i) {
            const auto& l = lines_[i];
            if (l.pool.bytes != (*plan_)[i].pinned_pool ||
                l.device.bytes != needs_[i].vram_pools || l.job.bytes != l.device.bytes) return false;
        }
        const auto observed = inspect();
        if (!observed || *observed != *plan_) return false;
        movers_ = {std::addressof(a), std::addressof(b)};
        pages_ = Pages::Published;
        return true;
    }

public:
    // Record each completed fill before touching the next rank. A partial
    // pair still owes its exact frees, but cannot release the sweep or post
    // even one byte. The later visibility proof must describe these ranges.
    template<class Fill>
    [[nodiscard]] int fill_pages(Fill&& fill) {
        if (pages_ != Pages::Published || !active()) return RAD_E_STATE;
        pages_ = Pages::Filling;
        struct Cancel {
            std::atomic<Pages>& phase;
            ~Cancel() {
                if (phase == Pages::Filling) phase = Pages::Blocked;
            }
        } cancel{pages_};
        for (std::size_t i = 0; i < live_.size(); ++i) {
            if (!active()) return RAD_E_CANCELLED;
            rank_tiers::Backing snapshot{};
            const int rc = fill(i, snapshot);
            if (rc != RAD_OK) return rc < 0 ? rc : RAD_E_STATE;
            live_[i] = snapshot;
        }
        if (!active() || !rank_tiers::disjoint(*plan_, live_)) return RAD_E_STATE;
        pages_ = Pages::Frozen;
        return RAD_OK;
    }

    // Bind the independent allocation owners to this pair of fills. A
    // retry cannot substitute another tracker with identical addresses.
    template<class Inventory, class Fill>
    [[nodiscard]] int fill_held_pages(const Inventory& a, const Inventory& b, Fill&& fill) {
        if (std::addressof(a) == std::addressof(b)) return RAD_E_STATE;
        const int rc = fill_pages(std::forward<Fill>(fill));
        if (rc == RAD_OK) inventories_ = {std::addressof(a), std::addressof(b)};
        return rc;
    }

private:
    // The complete pageable partition must still belong to this grant.
    // Only rank zero's separately priced sweep can leave it before teardown.
    bool page_holds_match(bool swept) const {
        constexpr auto k = static_cast<std::size_t>(Kind::Pageable);
        const auto view = host_.view();
        for (const auto& r : view->reservations) {
            if (r.id != grant_.id() || r.session != grant_.session() ||
                r.generation != grant_.generation()) continue;
            if (r.state != ResState::Held || r.lines.size() != 2) return false;
            for (std::size_t i = 0; i < 2; ++i) {
                const auto& l = r.lines[i];
                const auto released = swept && i == 0 ? sweep_ : 0;
                if (l.rank != needs_[i].rank || l.card != needs_[i].card ||
                    l.held[k] != needs_[i].pageable - released || l.released[k] != released ||
                    l.realized[k] || l.unbacked[k] || l.lent[k]) return false;
            }
            return true;
        }
        return false;
    }

    // Single startup writer. Validate BOTH ranks before posting any part.
    // From here through last use keep posted allocations stable. Growth
    // headroom remains held, never a receipt for an allocation yet to come.
    template<class Mover>
    bool page_pair_matches(std::span<const PageBacking> proof, const Mover& first,
                           const Mover& second, bool visible, std::array<std::int64_t, 2>& relay) const {
        if (pages_ != Pages::Frozen || !active() || proof.size() != 2 ||
            std::addressof(first) != movers_[0] || std::addressof(second) != movers_[1]) return false;
        std::array<rank_tiers::Backing, 2> live{proof[0].live, proof[1].live};
        if (live != live_ || !rank_tiers::disjoint(*plan_, live)) return false;
        for (std::size_t i = 0; i < 2; ++i) {
            const auto& l = lines_[i];
            const auto& c = (*plan_)[i];
            const auto& p = proof[i];
            const auto& mover = i ? second : first;
            if (p.owner != l.token || !p.complete || p.visible != visible ||
                !rank_tiers::store_matches(c, mover, p.held, live[i].store)) return false;
            for (int j = 0; j < rank_tiers::workers; ++j) {
                const auto n = live[i].inputs[j].bytes;
                if ((n && j >= mover.relay_threads()) || n > c.relay - relay[i]) return false;
                relay[i] += n;
            }
        }
        return true;
    }

public:
    // Like CardLifetime's CommittedPageable, a frozen allocation is not a
    // live Available reading. Check both independent trackers while the
    // movers are quiescent. A cached publication alone survives teardown.
    template<class Mover, class Inventory>
    [[nodiscard]] bool pages_held(std::span<const PageBacking> proof,
                                  const Mover& first, const Mover& second,
                                  const Inventory& a, const Inventory& b) {
        std::array<std::int64_t, 2> relay{};
        if (std::addressof(a) != inventories_[0] || std::addressof(b) != inventories_[1] ||
            !page_pair_matches(proof, first, second, false, relay)) return false;
        for (std::size_t i = 0; i < 2; ++i) {
            const auto& tracker = i ? b : a;
            const auto& mover = i ? second : first;
            const auto actual = tracker.held_inventory(std::addressof(mover), needs_[i].rank,
                                                       (*plan_)[i], mover.relay_threads());
            if (!actual || !actual->complete ||
                actual->held != proof[i].held || actual->backing(live_[i].pool) != live_[i])
                return false;
        }
        if (pages_ != Pages::Frozen || !active() || !page_holds_match(false)) return false;
        pages_ = Pages::Held;  // no realizations, including retained relay and bounce
        return true;
    }

    template<class Mover>
    [[nodiscard]] bool pages_backed(std::span<const PageBacking> proof,
                                    const Mover& first, const Mover& second) {
        std::array<std::int64_t, 2> relay{};
        // A tracked fill cannot switch to live credit after a failed check.
        if (inventories_[0] || !page_pair_matches(proof, first, second, true, relay)) return false;
        pages_ = Pages::Posting;  // a refused later post can only proceed to cleanup
        for (std::size_t i = 0; i < 2; ++i) {
            auto& l = lines_[i];
            const auto& b = live_[i];
            if ((b.store.bytes && !post(l, l.experts, b.store.bytes)) ||
                (relay[i] && !post(l, l.relay, relay[i])) ||
                (b.bounce.bytes && !post(l, l.bounce, b.bounce.bytes))) return false;
        }
        pages_ = Pages::Backed;
        return true;
    }
    bool loader_done(std::int64_t bytes) {
        const bool held = pages_ == Pages::Held;
        if (pages_ != Pages::Off && ((!held && pages_ != Pages::Backed) || bytes != sweep_)) return false;
        if (held && !page_holds_match(false)) return false;
        if (!active() || !session_.release_unused(lines_[0].token, Kind::Pageable, bytes,
                                                  "sweep-finished")) return false;
        if (plan_) pages_ = held ? Pages::HeldSwept : Pages::Swept;
        return true;
    }
    bool checkpoint(std::int64_t actual, bool tagged) {
        if (!active() || actual < 0 || checkpoint_done_) return false;
        auto& l = lines_[0];
        if (tagged) {
            if (!session_.reconcile_checkpoint_bound(l.token, rad::hb::Bytes::known(actual),
                                                       l.store.name)) return false;
            l.store.bytes = actual;
        } else if (actual && !post(l, l.store, actual)) return false;
        checkpoint_done_ = true;
        return true;
    }
    bool start() {
        if (started_ || !active() || !checkpoint_done_ ||
            (pages_ != Pages::Off && pages_ != Pages::Swept &&
             (pages_ != Pages::HeldSwept || !page_holds_match(true)))) return false;
        for (std::size_t i = 0; i < grant_.size(); ++i)
            if (!lines_[i].device.bytes || !lines_[i].job.bytes ||
                (mapped_budget_ && (i >= 2 || lines_[i].context.bytes < mapped_budget_->arena[i])))
                return false;
        started_ = true;
        return true;
    }
    bool close() {
        if (!granted() || closing_) return true;
        if (!session_.close(grant_)) return false;
        closing_ = true;
        return true;
    }

    // On cancellation we defer rollback until even unreported partial
    // allocations are physically gone. Never turn one rank's free into
    // evidence for another. An incomplete proof leaves all obligations live.
    bool finish(bool joined, bool shared_free, std::span<const bool> empty) {
        return finish_pages(joined, shared_free, empty, {});
    }
    [[nodiscard]] bool finish_pages(bool joined, bool shared_free, std::span<const bool> empty,
                                    std::span<const PageFree> proof) {
        if (pages_ == Pages::Filling) return false;
        if (pending_) {
            if (!session_.cancel_provision(pending_)) return false;
            pending_ = 0;
        }
        if (!granted()) return true;
        if (plan_) pages_ = Pages::Settling;
        if (!joined || !shared_free || empty.size() != grant_.size() ||
            !std::all_of(empty.begin(), empty.end(), [](bool b) { return b; }) ||
            !pages_freed(proof)) return false;
        std::array<RankSession::Settlement, 4> settled{};
        std::array<RankSession::Completion, 4> done{};
        for (std::size_t i = 0; i < grant_.size(); ++i) {
            auto& l = lines_[i];
            settled[i] = {l.token, joined && empty[i]};
            done[i] = {l.token, joined, empty[i]};
            for (auto* c : {&l.bounce, &l.relay, &l.experts, &l.shared, &l.other,
                            &l.context, &l.store, &l.pool, &l.job, &l.device}) {
                if (!c->bytes) continue;
                if (!session_.unback(l.token, c->kind, c->bytes, std::string(c->name) + "-free"))
                    return false;
                c->bytes = 0;
            }
        }
        if (!started_ && !closing_ && session_.accepting(grant_)) {
            const auto result = session_.rollback(grant_, {settled.data(), grant_.size()}, shared_free);
            if (result == RankSession::Rollback::Released) {
                grant_ = {};
                return true;
            }
            if (result == RankSession::Rollback::NeedsRetire) closing_ = true;
            else if (session_.accepting(grant_)) return false;
        }
        if (!close() || !session_.retire(grant_, {done.data(), grant_.size()})) return false;
        grant_ = {};
        return true;
    }
};

}  // namespace brl::brt
