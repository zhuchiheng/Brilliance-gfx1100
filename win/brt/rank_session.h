/* rank_session.h -- private threaded TP2/TP4 owner. One engine, one Host
 * session and one live reservation for the entire ordered rank set. The
 * engine serializes launches, stops producers and joins callbacks before
 * destruction. Host outlives this object. Never refresh a callback's token. */
#pragma once

#include "brt/plan.h"
#include "brt/runtime.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <utility>

namespace brl::brt {

class RankSession {
public:
    // From the engine's actual selected devices, independent of the plan.
    struct Binding {
        int rank = -1;
        int device = -1;
        std::string bdf;
    };

private:
    struct Identity {
        SessionId session = 0;
        ReservationId id = 0;
        std::uint64_t generation = 0;
        std::size_t count = 0;
        bool threaded_commit = false;
        std::array<Binding, 4> devices{};
        std::array<int, 4> buses{};
    };

public:
    // A launch has its own immutable identity even if two Hosts issue the
    // same numeric ids. Rank callbacks cannot replace the index or card.
    class Rank;
    class Grant {
        friend class Rank;
        friend class RankSession;
        std::shared_ptr<const Identity> key_;
    public:
        SessionId session() const { return key_ ? key_->session : 0; }
        ReservationId id() const { return key_ ? key_->id : 0; }
        std::uint64_t generation() const { return key_ ? key_->generation : 0; }
        std::size_t size() const { return key_ ? key_->count : 0; }
        bool operator==(const Grant&) const = default;
    };

    class Rank {
        friend class RankSession;
        Grant grant_;
        int index_ = -1;
    public:
        int index() const { return grant_.size() ? index_ : -1; }
        int bus() const { return binding() ? grant_.key_->buses[static_cast<std::size_t>(index_)] : -1; }
        const Binding* binding() const {
            return grant_.size() ? &grant_.key_->devices[static_cast<std::size_t>(index_)] : nullptr;
        }
        bool operator==(const Rank&) const = default;
    };

    [[nodiscard]] static Rank rank(const Grant& grant, int index) {
        Rank r;
        if (index >= 0 && static_cast<std::size_t>(index) < grant.size()) {
            r.grant_ = grant;
            r.index_ = index;
        }
        return r;
    }

    struct Open {
        LiveAdmission live;
        Grant grant;   // empty on refusal
    };
    enum class Rollback { Refused, Released, NeedsRetire };
    struct Settlement {
        Rank owner;
        bool settled = false;
    };
    struct Completion {
        Rank owner;
        bool drained = false;
        bool freed = false;
    };

    explicit RankSession(Host& host) : host_(host) {}
    RankSession(const RankSession&) = delete;
    RankSession& operator=(const RankSession&) = delete;

    ~RankSession() {
        // Destruction cannot certify drain, free, or cancellation.
        if (phase_ == Phase::Active) host_.close_session(grant_.session());
        if (pending_) host_.close_session(pending_);
    }

    [[nodiscard]] SessionId provision() {
        std::lock_guard lock(mu_);
        if (phase_ != Phase::Idle || pending_) return 0;
        pending_ = host_.open_session(nullptr);
        return pending_;
    }

    [[nodiscard]] bool cancel_provision(SessionId sid) {
        std::lock_guard lock(mu_);
        if (!sid || sid != pending_) return false;
        if (!host_.close_session(sid) && host_.state() != State::Quiesced) return false;
        pending_ = 0;
        return true;
    }

    // A matching provision is consumed even on malformed input. Pass zero
    // for an unprovisioned launch. Host snapshots request and policy before
    // calling out. Freeze the independent device list before that point too.
    [[nodiscard]] Open open(const Request& request, std::span<const Binding> actual,
                            LiveSource& source, SessionId provisioned = 0,
                            std::uint64_t planned_generation = 0, const rad::hb::Policy& policy = {}) {
        std::unique_lock lock(mu_);
        Open out;
        auto& a = out.live.admission;
        if (phase_ != Phase::Idle || pending_ != provisioned) {
            a.code = "invalid";
            a.text = "rank session busy or provision does not match";
            return out;
        }
        SessionId sid = std::exchange(pending_, 0);
        phase_ = Phase::Opening;
        lock.unlock();   // live readers can block or re-enter
        try {
            auto key = std::make_shared<Identity>();
            if (!bind(*key, request, actual, &a.text)) {
                a.code = "invalid";
            } else {
                if (!sid) sid = host_.open_session(&a.text, &a.code);
                if (sid) {
                    Source checked(source, *key);
                    out.live = host_.admit_live(sid, request, checked, planned_generation, policy);
                }
            }
            // No allocations or diagnostic snapshots to publish a grant.
            if (a.ok) {
                key->session = sid;
                key->id = a.id;
                key->generation = a.generation;
                out.grant.key_ = std::move(key);
            } else if (sid) {
                host_.close_session(sid);
            }
        } catch (...) {
            if (sid) host_.close_session(sid);
            lock.lock();
            phase_ = Phase::Idle;
            throw;
        }
        lock.lock();
        grant_ = out.grant;
        phase_ = a.ok ? Phase::Active : Phase::Idle;
        return out;
    }

    [[nodiscard]] bool accepting(const Grant& g) const {
        std::lock_guard lock(mu_);
        return active(g, nullptr);
    }

    [[nodiscard]] bool realize(const Rank& r, Kind kind, std::int64_t bytes,
                               std::string event, std::string* why = nullptr) {
        std::lock_guard lock(mu_);
        const auto& g = r.grant_;
        return active(g, why) &&
            host_.realize({g.session(), g.id(), r.index(), kind, bytes, std::move(event)}, why);
    }

    [[nodiscard]] bool reconcile_checkpoint_bound(const Rank& r, rad::hb::Bytes actual,
                                                  std::string event, std::string* why = nullptr) {
        std::lock_guard lock(mu_);
        const auto& g = r.grant_;
        return active(g, why) && host_.reconcile_checkpoint_bound(
            {g.session(), g.id(), g.generation(), r.index(), actual, std::move(event)}, why);
    }

    [[nodiscard]] bool release_unused(const Rank& r, Kind kind, std::int64_t bytes,
                                      std::string key, std::string* why = nullptr) {
        std::lock_guard lock(mu_);
        const auto& g = r.grant_;
        return active(g, why) &&
            host_.release_unused({g.session(), g.id(), r.index(), kind, bytes, std::move(key)}, why);
    }

    // Receipts for actual frees after last use remain valid during cleanup.
    [[nodiscard]] bool unback(const Rank& r, Kind kind, std::int64_t bytes,
                              std::string event, std::string* why = nullptr) {
        std::lock_guard lock(mu_);
        const auto& g = r.grant_;
        return owns(g, why) &&
            host_.unback({g.session(), g.id(), r.index(), kind, bytes, std::move(event)}, why);
    }

    // One view per reservation/key, shared by the threads. Capture from
    // this reservation BEFORE mapping. Carry that incarnation to completion.
    [[nodiscard]] std::uint64_t section_incarnation(const Grant& g, const std::string& key) const {
        std::lock_guard lock(mu_);
        if (!active(g, nullptr)) return 0;
        const auto view = host_.view();
        for (const auto& r : view->reservations) {
            if (r.id != g.id() || r.session != g.session() || r.generation != g.generation()) continue;
            for (const auto& ref : r.sections)
                if (ref.key == key && !ref.mapped) return ref.incarnation;
        }
        return 0;
    }

    [[nodiscard]] bool realize_section(const Grant& g, const std::string& key,
                                       std::uint64_t incarnation, std::string* why = nullptr) {
        std::lock_guard lock(mu_);
        return active(g, why) &&
            host_.realize_section(Caller{g.session()}, g.id(), key, incarnation, why);
    }

    [[nodiscard]] bool close(const Grant& g, std::string* why = nullptr) {
        std::lock_guard lock(mu_);
        if (!owns(g, why)) return false;
        if (phase_ != Phase::Active) return fail(why, "rank session already closing");
        return close_locked(why);
    }

    // Instead of close on failed startup. First stop issuance, join or
    // cancel every open (including shared views), report survivors and undo
    // unreported backing. A never-started rank must confirm cancellation too.
    // If stop won, close and retire with holds intact. Only this owner
    // may close its Host session or roll back or retire its reservation.
    [[nodiscard]] Rollback rollback(const Grant& g, std::span<const Settlement> ranks,
                                    bool shared_settled, std::string* why = nullptr) {
        std::lock_guard lock(mu_);
        if (!active(g, why)) return Rollback::Refused;
        if (!shared_settled || !complete_set(g, ranks) ||
            !std::all_of(ranks.begin(), ranks.end(), [](const Settlement& r) { return r.settled; })) {
            fail(why, "settle every rank and shared operation before rollback");
            return Rollback::Refused;
        }
        bool needs_retire = false;
        if (!host_.rollback(Caller{g.session()}, g.id(), why, &needs_retire)) return Rollback::Refused;
        if (!close_locked(why)) return Rollback::Refused;
        if (needs_retire) return Rollback::NeedsRetire;
        reset();
        return Rollback::Released;
    }

    // Drain all readers, including shared users, and free ordinary backing.
    // Keep mapped views registered until AFTER successful Host retirement.
    [[nodiscard]] bool retire(const Grant& g, std::span<const Completion> ranks,
                              std::string* why = nullptr) {
        std::lock_guard lock(mu_);
        if (!owns(g, why)) return false;
        if (phase_ != Phase::Closing) return fail(why, "close before retiring ranks");
        if (!complete_set(g, ranks) ||
            !std::all_of(ranks.begin(), ranks.end(), [](const Completion& r) { return r.drained && r.freed; }))
            return fail(why, "need drain and free confirmation from every rank");
        if (!host_.retire(Caller{g.session()}, g.id(), why)) return false;
        reset();
        return true;
    }

private:
    enum class Phase { Idle, Opening, Active, Closing };

    static bool fail(std::string* why, const char* text) {
        if (why) *why = text;
        return false;
    }

    static bool bind(Identity& key, const Request& req, std::span<const Binding> actual,
                     std::string* why) {
        if (req.private_card_commit)
            return fail(why, "private card commitment requires a one-card session");
        if ((actual.size() != 2 && actual.size() != 4) || req.ranks.size() != actual.size())
            return fail(why, "threaded TP requires a complete TP2 or TP4 rank set");
        if (req.private_threaded_commit && !threaded_commit_shape(req))
            return fail(why, "threaded job requires complete ordinary device bounds and private host claims");
        key.threaded_commit = req.private_threaded_commit;
        key.count = actual.size();
        for (std::size_t i = 0; i < key.count; ++i) {
            const auto& b = actual[i];
            const auto& n = req.ranks[i];
            const int bus = read_card(b.bdf).bus;
            if (b.rank != static_cast<int>(i) || n.rank != b.rank || b.device < 0 ||
                bus < 0 || b.bdf[8] > '1' || n.card != bus)
                return fail(why, "ordered rank, device or PCI address disagrees with the plan");
            for (std::size_t j = 0; j < i; ++j)
                if (key.devices[j].device == b.device || key.buses[j] == bus)
                    return fail(why, "threaded ranks require distinct devices and PCI buses");
            key.devices[i] = b;
            key.buses[i] = bus;
        }
        return true;
    }

    // Check topology before Host grants. Preserve the source's sampling
    // order, tickets and full capacity readings, including extra visible GPUs.
    class Source final : public runtime_detail::OrderedSource {
        static runtime_detail::ReadOrder order_of(const LiveSource& source) {
            const auto* s = dynamic_cast<const runtime_detail::OrderedSource*>(&source);
            return s ? s->order : runtime_detail::ReadOrder::HostFirst;
        }
    public:
        Source(LiveSource& source, const Identity& key)
            : OrderedSource(order_of(source)), source_(source), key_(key) {}
        bool read_machine(const CaptureAsk& a, LiveMachine* out, std::string* why) override {
            if (!source_.read_machine(a, out, why)) return false;
            const auto& m = out->machine;
            if (m.selected != static_cast<int>(key_.count) || m.visible < m.selected)
                return fail(why, "live selected or visible count disagrees with threaded ranks");
            for (std::size_t i = 0; i < key_.count; ++i)
                if (key_.devices[i].device >= m.visible)
                    return fail(why, "rank device outside visible device list");
            if (key_.threaded_commit) {
                if (out->pool_backing != PoolBacking::HipMalloc ||
                    m.job_object.state != rad::hb::State::Known || m.job_object.v <= 0 || m.process_commit < 0)
                    return fail(why, "threaded job needs ordinary backing and finite live commitment readings");
            } else if (m.job_object.state != rad::hb::State::Unbounded) {
                return fail(why, "a binding or unknown job cannot use ordinary rank admission");
            }
            if (out->pool_backing == PoolBacking::VirtualMemory)
                return fail(why, "threaded pools cannot claim the one-card virtual memory exemption");
            return true;
        }
        bool read_pins(const CaptureAsk& a, LivePins* out, std::string* why) override {
            return source_.read_pins(a, out, why);
        }
        bool read_job_room(const CaptureAsk& a, LiveJobRoom* out, std::string* why) override {
            return source_.read_job_room(a, out, why);
        }
        bool read_cards(const CaptureAsk& a, LiveCards* out, std::string* why) override {
            return source_.read_cards(a, out, why);
        }
    private:
        LiveSource& source_;
        const Identity& key_;
    };

    template<class T>
    static bool complete_set(const Grant& g, std::span<const T> ranks) {
        if (ranks.size() != g.size()) return false;
        for (std::size_t i = 0; i < ranks.size(); ++i)
            if (ranks[i].owner != rank(g, static_cast<int>(i))) return false;
        return true;
    }
    bool owns(const Grant& g, std::string* why) const {
        return (g.session() && g == grant_) || fail(why, "stale or foreign rank session grant");
    }
    bool active(const Grant& g, std::string* why) const {
        return owns(g, why) && ((phase_ == Phase::Active && host_.state() == State::Running) ||
                                fail(why, "rank session or host closed to new work"));
    }
    bool close_locked(std::string* why) {
        if (!host_.close_session(grant_.session()) && host_.state() != State::Quiesced)
            return fail(why, "could not close rank session");
        phase_ = Phase::Closing;
        return true;
    }
    void reset() {
        grant_ = {};
        phase_ = Phase::Idle;
    }

    Host& host_;
    mutable std::mutex mu_;
    Phase phase_ = Phase::Idle;
    Grant grant_;
    SessionId pending_ = 0;
};

}  // namespace brl::brt
