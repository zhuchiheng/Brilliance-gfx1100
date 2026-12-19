/* card_session.h -- private, one load at a time per engine. The process Host outlives
 * this owner. The engine joins callbacks before destruction and keeps the grant from
 * open with each operation. Never look up a replacement grant for a late completion.
 * All accounting, event checks and stop decisions belong to Host. */
#pragma once

#include "brt/brt.h"

#include <mutex>
#include <utility>

namespace brl::brt {

class CardSession {
public:
    struct Grant {
        SessionId session = 0;
        ReservationId id = 0;
        std::uint64_t generation = 0;
        bool operator==(const Grant&) const = default;
    };
    struct Open {
        LiveAdmission live;
        Grant grant;   /* valid only on success, scoped to this host */
    };
    enum class Rollback { Refused, Released, NeedsRetire };
    struct Completion {
        bool drained = false;
        bool freed = false;
    };

    explicit CardSession(Host& host) : host_(host) {}
    CardSession(const CardSession&) = delete;
    CardSession& operator=(const CardSession&) = delete;

    /* A forgotten close is a pending retirement, never evidence of a free. */
    ~CardSession() {
        if (phase_ == Phase::Active) host_.close_session(grant_.session);
        if (pending_) host_.close_session(pending_);
    }

    // Attach the owner before declaration. The next open on this owner
    // consumes this session once, even when capture or admission fails.
    [[nodiscard]] SessionId provision() {
        std::lock_guard lock(mu_);
        if (phase_ != Phase::Idle || pending_) return 0;
        pending_ = host_.open_session(nullptr);
        return pending_;
    }

    [[nodiscard]] bool cancel_provision() {
        std::lock_guard lock(mu_);
        if (!pending_ || !host_.close_session(pending_)) return false;
        pending_ = 0;
        return true;
    }

    [[nodiscard]] Open open(const Request& request, LiveSource& source,
                            std::uint64_t planned_generation = 0, const rad::hb::Policy& policy = {}) {
        std::unique_lock lock(mu_);
        Open out;
        auto& a = out.live.admission;
        if (phase_ != Phase::Idle) {
            a.code = "invalid";
            a.text = "this engine already has a session opening, active or awaiting retirement";
            return out;
        }
        if (request.ranks.size() != 1 || request.ranks.front().rank != 0 ||
            request.ranks.front().card < 0 || request.ranks.front().card > 255) {
            a.code = "invalid";
            a.text = "one-card open requires only rank 0 with a PCI bus in 0-255";
            return out;
        }
        const SessionId sid = pending_ ? std::exchange(pending_, 0) : host_.open_session(&a.text, &a.code);
        if (!sid) return out;
        phase_ = Phase::Opening;
        lock.unlock();   /* the source can block or re-enter this owner */
        try {
            out.live = host_.admit_live(sid, request, source, planned_generation, policy);
        } catch (...) {
            host_.close_session(sid);
            lock.lock();
            phase_ = Phase::Idle;
            throw;
        }
        lock.lock();
        if (!a.ok) {
            host_.close_session(sid);   /* stop may already have closed the empty session */
            phase_ = Phase::Idle;
            return out;
        }
        grant_ = out.grant = {sid, a.id, a.generation};
        phase_ = Phase::Active;
        return out;
    }

    [[nodiscard]] bool accepting(Grant g) const {
        std::lock_guard lock(mu_);
        return active(g, nullptr);
    }

    [[nodiscard]] bool realize(Grant g, Kind kind, std::int64_t bytes, std::string event,
                               std::string* why = nullptr) {
        std::lock_guard lock(mu_);
        return active(g, why) && host_.realize({g.session, g.id, 0, kind, bytes, std::move(event)}, why);
    }

    [[nodiscard]] bool realize_section(Grant g, const std::string& key, std::uint64_t incarnation,
                                       std::string* why = nullptr) {
        std::lock_guard lock(mu_);
        return active(g, why) && host_.realize_section(Caller{g.session}, g.id, key, incarnation, why);
    }

    [[nodiscard]] bool reconcile_checkpoint_bound(Grant g, rad::hb::Bytes actual, std::string event,
                                                   std::string* why = nullptr) {
        std::lock_guard lock(mu_);
        return active(g, why) && host_.reconcile_checkpoint_bound(
            {g.session, g.id, g.generation, 0, actual, std::move(event)}, why);
    }

    [[nodiscard]] bool release_unused(Grant g, Kind kind, std::int64_t bytes, std::string key,
                                      std::string* why = nullptr) {
        std::lock_guard lock(mu_);
        return active(g, why) && host_.release_unused({g.session, g.id, 0, kind, bytes, std::move(key)}, why);
    }

    /* A receipt for an actual free after drain, including late cleanup after stop. */
    [[nodiscard]] bool unback(Grant g, Kind kind, std::int64_t bytes, std::string event,
                              std::string* why = nullptr) {
        std::lock_guard lock(mu_);
        return owns(g, why) && host_.unback({g.session, g.id, 0, kind, bytes, std::move(event)}, why);
    }

    /* Normal close preserves all backing. A stop has already closed the Host gate. */
    [[nodiscard]] bool close(Grant g, std::string* why = nullptr) {
        std::lock_guard lock(mu_);
        if (!owns(g, why)) return false;
        if (phase_ != Phase::Active) return fail(why, "session is already closing");
        return close_locked(why);
    }

    /* Failed start, INSTEAD of close. First finish/cancel opens, report every surviving
     * allocation or mapping and undo unreported ones. Host needs a Held reservation for
     * rollback. If stop won, use close and keep even the pending holds until retirement.
     * Released and NeedsRetire describe only the ledger obligation. Use the binding's own
     * records to confirm physical cleanup, including any unreported store. */
    [[nodiscard]] Rollback rollback(Grant g, bool settled, std::string* why = nullptr) {
        std::lock_guard lock(mu_);
        if (!active(g, why)) return Rollback::Refused;
        if (!settled) {
            fail(why, "finish or cancel pending allocations before rollback");
            return Rollback::Refused;
        }
        /* Avoid allocating a diagnostic snapshot after the ledger has changed. */
        bool needs_retire = false;
        if (!host_.rollback(Caller{g.session}, g.id, why, &needs_retire) || !close_locked(why))
            return Rollback::Refused;
        if (needs_retire) return Rollback::NeedsRetire;
        reset();
        return Rollback::Released;
    }

    /* After the last reader and all ordinary frees. Keep mapped section views live
     * through this call, then unmap them as required by Ledger::retire. */
    [[nodiscard]] bool retire(Grant g, Completion done, std::string* why = nullptr) {
        std::lock_guard lock(mu_);
        if (!owns(g, why)) return false;
        if (phase_ != Phase::Closing) return fail(why, "close the session before retirement");
        if (!done.drained || !done.freed) return fail(why, "retirement needs drain and free confirmation");
        if (!host_.retire(Caller{g.session}, g.id, why)) return false;
        reset();
        return true;
    }

private:
    enum class Phase { Idle, Opening, Active, Closing };

    static bool fail(std::string* why, const char* text) {
        if (why) *why = text;
        return false;
    }
    bool owns(Grant g, std::string* why) const {
        if (!g.session || g != grant_) return fail(why, "stale or foreign session grant");
        return true;
    }
    bool active(Grant g, std::string* why) const {
        if (!owns(g, why)) return false;
        if (phase_ != Phase::Active || host_.state() != State::Running)
            return fail(why, "session or host is closed to new work");
        return true;
    }
    bool close_locked(std::string* why) {
        if (!host_.close_session(grant_.session) && host_.state() != State::Quiesced)
            return fail(why, "could not close the owning session");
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
