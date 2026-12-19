/* brt_test_access.h -- the test-only accessors to the BRT host's snapshot grant (win/brt/brt.h)
 * and to the ledger grant's allocation points (win/brt/ledger.h).
 *
 * Host grants to its callers only through admit_live, on a capture it takes itself. The grant on a
 * caller's hand-built Capacity (Host::reserve_on_snapshot) is private, so that no production
 * caller can grant on a reading it did not capture.
 * win/tests still exercise it on purpose -- the ledger through the host's lock, its gate and its
 * policy check, on hand-built readings -- and reach it here, by name, through the friend class
 * brt.h declares.
 *
 * Ledger::reserve is strongly exception-safe. LedgerTestAccess reaches its private reserve_probed,
 * which calls a probe before each allocation the grant makes, so a test can fail any one of them
 * without replacing the global allocator or exhausting memory.
 *
 * Only win/tests include this header; production code must never define or name HostTestAccess or
 * LedgerTestAccess. Each is an ordinary class whose members are defined in the class body, the
 * same in every translation unit that includes it: no macro, no conditional member, no second
 * definition of Host or Ledger, so a test binary and the engine see one of each. */
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>

#include "brt/brt.h"

namespace brl::brt {

/* Inspect original storage under the Host lock. A copied View hides spare capacity. */
struct SessionStorage {
    std::size_t rows = 0;
    std::size_t capacity = 0;
    std::size_t closed_id_capacity = 0;
};

struct HostTestAccess {
    static SessionStorage session_storage(const Host& h);
    static void seed_last_available_session(Host& h);
    /* Host::reserve_on_snapshot: refused unless Running, then the policy is checked, then
     * Ledger::reserve on `fresh` under the host's lock. */
    static Admission reserve(Host& h, SessionId id, const Request& req, const Capacity& fresh,
                             std::uint64_t planned_generation = 0, const rad::hb::Policy& policy = {}) {
        return h.reserve_on_snapshot(id, req, fresh, planned_generation, policy);
    }
};

struct LedgerTestAccess {
    /* Ledger::reserve with `at(n)` called before the grant's n-th allocation (n from 0, in order).
     * An `at` that throws stands for that allocation failing; one that returns lets it proceed. */
    static Admission reserve_probed(Ledger& l, SessionId id, const Request& req, const Capacity& fresh,
                                    std::uint64_t planned_generation,
                                    const std::function<void(std::size_t)>& at,
                                    const rad::hb::Policy& policy = {}) {
        return l.reserve_probed(id, req, fresh, planned_generation, policy, &call, const_cast<void*>(
                                    static_cast<const void*>(&at)));
    }
    static SessionStorage session_storage(const Ledger& l) {
        SessionStorage out{l.sessions_.size(), l.sessions_.capacity(), l.empty_ids_.capacity()};
        for (const auto& s : l.sessions_)
            if (s.state == SessionState::Closed) out.closed_id_capacity += s.reservations.capacity();
        return out;
    }
    static void seed_last_available_session(Ledger& l) { l.last_host_session_ = UINT64_MAX - 1; }
    /* The capacity of the ledger's reservation list: it grows geometrically, never once a grant. */
    static std::size_t reservations_capacity(const Ledger& l) { return l.res_.capacity(); }
    /* Moves the ledger's id counters, for the overflow guards (no grant made). */
    static void set_counters(Ledger& l, ReservationId next_res, std::uint64_t next_section, std::uint64_t generation) {
        l.next_res_ = next_res;
        l.next_section_ = next_section;
        l.generation_ = generation;
    }

private:
    static void call(void* ctx, std::size_t point) {
        (*static_cast<const std::function<void(std::size_t)>*>(ctx))(point);
    }
};

inline SessionStorage HostTestAccess::session_storage(const Host& h) {
    std::lock_guard<std::mutex> lock(h.mu_);
    return LedgerTestAccess::session_storage(h.ledger_);
}

inline void HostTestAccess::seed_last_available_session(Host& h) {
    std::lock_guard<std::mutex> lock(h.mu_);
    LedgerTestAccess::seed_last_available_session(h.ledger_);
}

}  // namespace brl::brt
