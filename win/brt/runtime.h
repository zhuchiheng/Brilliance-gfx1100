/* Private capture path shared by Host::admit_live and the no-grant card observer.
 * Keep the runtime independent of the concrete readers and their device headers. */
#pragma once

#include "brt/brt.h"

#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

namespace brl::brt::runtime_detail {

/* Plain LiveSource and ordinary process sources retain the W2 order in brt.h.
 * Only the native binding opts in. The order cannot change during a capture. */
enum class ReadOrder { HostFirst, CardsFirst };

class OrderedSource : public LiveSource {
public:
    const ReadOrder order;

protected:
    explicit OrderedSource(ReadOrder value) : order(value) {}
};

/* The readings of one capture, as the source returned them, and the first one that failed. */
struct Readings {
    LiveMachine m;
    LivePins    p;
    LiveJobRoom j;
    LiveCards   c;
    std::string failed;   /* the reading that failed ("" when all arrived) */
    std::string why;
};

/* One unlocked attempt. No assembly, ledger operation or grant. On failure
 * earlier fields are diagnostic only. The caller must check failed. */
[[nodiscard]] Readings read_all(LiveSource& source, const CaptureAsk& ask);

/* Idempotent shutdown hooks run by process_stop() after Host::stop(), outside
 * any internal lock. Registration after stop() begins is rejected so late
 * callers cannot spawn new background workers past shutdown. */
class StopHooks {
public:
    using PlainFn = void(*)();
    using CtxFn   = void(*)(void*);

    bool add(PlainFn fn);
    bool add(CtxFn fn, void* ctx);
    bool stopped() const;
    void stop();

private:
    struct Entry {
        PlainFn plain = nullptr;
        CtxFn   fn = nullptr;
        void*   ctx = nullptr;
    };

    mutable std::mutex      mu_;
    std::condition_variable cv_;
    bool                    stopped_ = false;
    bool                    draining_ = false;
    std::thread::id         drainer_{};
    std::vector<Entry>      hooks_;
};

/* Process-wide shutdown hooks invoked by brl::brt::process_stop(). Returns
 * false if fn is null or process_stop() has already started. */
[[nodiscard]] bool register_process_stop(StopHooks::PlainFn fn);
[[nodiscard]] bool process_stop_requested();

}  // namespace brl::brt::runtime_detail

namespace brl::brt::threaded_proof {

/* Host issues an empty scope. Only Lifecycle can seal it from a verified
 * observation. Host consumes it under the epoch lock and records the exact
 * successful decision for the post-grant check. No callback or OS read with
 * either lock held. Lock order is Host or Lifecycle first, then this scope. */
class Capture final {
    friend class ::brl::brt::Host;
    friend class Lifecycle;

    explicit Capture(CaptureTicket ticket) : ticket_(ticket) {}
    const CaptureTicket ticket_;
    std::mutex mu_;
    enum class Phase { Empty, Sealed, Spent, Granted };
    Phase phase_ = Phase::Empty;
    Capacity bound_{};

    bool seal(const LiveMachine& m, const ThreadedJob& job) {
        std::lock_guard lock(mu_);
        if (phase_ != Phase::Empty || !ticket_.id || m.ticket != ticket_ ||
            job.epoch != ticket_.epoch || job.taken_ns != m.machine.taken_ns) return false;
        bound_.epoch = ticket_.epoch;
        bound_.machine = m.machine;
        bound_.pool_backing = m.pool_backing;
        bound_.threaded_job = job;
        phase_ = Phase::Sealed;
        return true;
    }

    void revoke() {
        std::lock_guard lock(mu_);
        phase_ = Phase::Spent;
    }

    bool matches(CaptureTicket ticket, const Capacity& c) const {
        const auto& x = bound_.machine;
        const auto& y = c.machine;
        return ticket == ticket_ && c.epoch == ticket_.epoch && c.pool_backing == bound_.pool_backing &&
               x.taken_ns == y.taken_ns && x.visible == y.visible && x.selected == y.selected &&
               x.shared_budget == y.shared_budget && x.budget_from_formula == y.budget_from_formula &&
               x.ram_total == y.ram_total && x.ram_avail == y.ram_avail && x.commit_avail == y.commit_avail &&
               x.job_object == y.job_object && x.process_commit == y.process_commit &&
               x.pin_override == y.pin_override && x.pin_override_invalid == y.pin_override_invalid;
    }

    // Called only under mu_ in Host. Never allocate after the grant to preserve a receipt.
    bool consume(CaptureTicket ticket, const LiveMachine& m, Capacity& c) {
        const bool sealed = phase_ == Phase::Sealed;
        phase_ = Phase::Spent;
        if (!sealed || m.threaded.get() != this || m.ticket != ticket || !matches(ticket, c)) return false;
        c.threaded_job = bound_.threaded_job;
        bound_ = c;
        return true;
    }

    bool granted(CaptureTicket ticket, const Capacity& c) {
        std::lock_guard lock(mu_);
        const bool issued = phase_ == Phase::Granted;
        phase_ = Phase::Spent;
        if (!issued || !matches(ticket, c) ||
            bound_.engine_pinned != c.engine_pinned || bound_.lib_pinned != c.lib_pinned ||
            bound_.job_pin_room != c.job_pin_room || bound_.cards.size() != c.cards.size()) return false;
        for (std::size_t i = 0; i < c.cards.size(); ++i)
            if (bound_.cards[i].card != c.cards[i].card ||
                bound_.cards[i].vram_free != c.cards[i].vram_free) return false;
        const auto& a = bound_.threaded_job;
        const auto& b = c.threaded_job;
        return a.id == b.id && a.epoch == b.epoch && a.taken_ns == b.taken_ns &&
               a.depth == b.depth && a.scheduler_guarantee == b.scheduler_guarantee &&
               a.job_limit == b.job_limit && a.process_limit == b.process_limit &&
               a.job_commit == b.job_commit && a.peer_hold == b.peer_hold;
    }
};

}  // namespace brl::brt::threaded_proof
