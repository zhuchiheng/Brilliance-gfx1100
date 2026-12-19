/* Private cold TP1 worker backing. No admission, grant or ledger operations.
 * The owner and provider must outlive the sweep, every lease and cleanup. */
#pragma once

#include "brt/card_loader_scratch.h"

namespace brl::brt::card_loader {

struct SlotKey {
    Kind kind;
    int index;
    Size bytes;
    bool operator==(const SlotKey&) const = default;
};

struct SlotBacking {
    enum class State { Unknown, Absent, Backed };
    State state = State::Unknown;
    void* base = nullptr;
    Size committed = 0;
};

// One context per attempt, bound externally to the original hold and stop gate.
// Record each dedicated range in durable provider state before reporting Backed.
// Absent certifies no backing or pending operation. A false release or unknown
// result leaves the provider responsible for retention beyond this object's life.
struct SlotProvider {
    void* context = nullptr;
    SlotBacking (*back)(void*, SlotKey) noexcept = nullptr;
    bool (*release)(void*, SlotKey, void*) noexcept = nullptr;
};

class WorkerSlots {
    struct Slot {
        SlotKey key{};
        std::uint8_t* base = nullptr;
        bool busy = false;
    };
    enum class Phase { Fresh, Starting, Cancelled, Ready, Draining, Releasing, Closed, Retained };

public:
    // Moving a lease transfers exclusive use. No move, resize or replacement
    // of the backing itself is possible, even while other workers are active.
    class Lease {
    public:
        Lease() = default;
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        Lease(Lease&& other) noexcept { *this = std::move(other); }
        Lease& operator=(Lease&& other) noexcept {
            if (this != &other) {
                reset();
                owner_ = std::exchange(other.owner_, nullptr);
                slot_ = std::exchange(other.slot_, nullptr);
            }
            return *this;
        }
        ~Lease() { reset(); }
        std::uint8_t* data() const { return slot_ ? slot_->base : nullptr; }
        void reset() {
            if (!slot_) return;
            std::lock_guard lock(owner_->mu_);
            slot_->busy = false;
            slot_ = nullptr;
            owner_ = nullptr;
        }

    private:
        friend class WorkerSlots;
        Lease(WorkerSlots& owner, Slot& slot) : owner_(&owner), slot_(&slot) {}
        WorkerSlots* owner_ = nullptr;
        Slot* slot_ = nullptr;
    };

    WorkerSlots(const ColdPlan& held, SlotProvider provider)
        : held_(held), provider_(provider), debit_({0, held.limits.output, held.limits.gather}) {}
    WorkerSlots(const WorkerSlots&) = delete;
    WorkerSlots& operator=(const WorkerSlots&) = delete;
    ~WorkerSlots() { (void)close(); }

    Scratch live() const { return debit_.live(); }

    // One attempt. Validate the actual producer before any provider call.
    // Publish neither class until both are complete. No lock spans a callback.
    [[nodiscard]] bool prepare(const ColdPlan& actual) {
        {
            std::lock_guard lock(mu_);
            if (phase_ != Phase::Fresh) return false;
            phase_ = Phase::Starting;
        }
        if (provider_.context && provider_.back && provider_.release &&
            held_.required() && actual == held_ &&
            populate(Kind::Output, held_.outputs) && populate(Kind::Gather, held_.gathers)) {
            std::lock_guard lock(mu_);
            if (phase_ == Phase::Starting) {
                phase_ = Phase::Ready;
                return true;
            }
        }
        release_backing();
        return false;
    }

    [[nodiscard]] Lease take(Kind kind, Size bytes) {
        const Size n = scratch_detail::pages(bytes);
        if (!n || (kind != Kind::Output && kind != Kind::Gather)) return {};
        std::lock_guard lock(mu_);
        if (phase_ != Phase::Ready) return {};
        // Each class is stored largest first. Take the smallest free fit.
        // Never split, combine, grow, wait for a peer or fall back to the heap.
        for (int i = count_; i > 0; --i) {
            Slot& slot = slots_[i - 1];
            if (slot.key.kind != kind || slot.busy || slot.key.bytes < n) continue;
            slot.busy = true;
            return Lease(*this, slot);
        }
        return {};
    }

    // Normally called after join. Early close seals checkout immediately,
    // then requires a further close once all borrowers have returned.
    [[nodiscard]] bool close() {
        {
            std::lock_guard lock(mu_);
            if (phase_ == Phase::Fresh) phase_ = Phase::Closed;
            if (phase_ == Phase::Closed) return true;
            if (phase_ == Phase::Starting) phase_ = Phase::Cancelled;
            if (phase_ != Phase::Ready && phase_ != Phase::Draining) return false;
            phase_ = Phase::Draining;
            for (int i = 0; i < count_; ++i)
                if (slots_[i].busy) return false;
            phase_ = Phase::Releasing;
        }
        return release_backing();
    }

private:
    bool distinct(void* base, Size bytes) const {
        const auto lo = reinterpret_cast<std::uintptr_t>(base);
        if (!lo || lo % block || std::uint64_t(bytes) > UINTPTR_MAX - lo) return false;
        const auto hi = lo + std::uintptr_t(bytes);
        for (int i = 0; i < count_; ++i) {
            const auto other = reinterpret_cast<std::uintptr_t>(slots_[i].base);
            if (lo < other + std::uintptr_t(slots_[i].key.bytes) && other < hi) return false;
        }
        return true;
    }

    bool populate(Kind kind, const SlotSizes& sizes) {
        for (int i = 0; i < held_.path.workers; ++i) {
            const Size n = sizes.bytes[i];
            if (!n) break;
            const SlotKey key{kind, i, n};
            {
                std::lock_guard lock(mu_);
                if (phase_ != Phase::Starting || !debit_.take(kind, n)) return false;
            }
            const auto b = provider_.back(provider_.context, key);
            if (b.state == SlotBacking::State::Absent && !b.base && !b.committed) {
                debit_.give(kind, n);
                return false;
            }
            // Never issue a free for a dubious pointer, including an alias of
            // a previous slot. Keep this debit and the provider's own record.
            if (b.state != SlotBacking::State::Backed || b.committed != n ||
                !distinct(b.base, n)) return false;
            slots_[count_++] = {key, static_cast<std::uint8_t*>(b.base), false};
        }
        return true;
    }

    // Only the prepare or close owner can be here. Release valid slots
    // once, including a partial prefix. Failed releases cannot be retried.
    bool release_backing() {
        for (int i = count_; i > 0; --i) {
            Slot& s = slots_[i - 1];
            if (provider_.release(provider_.context, s.key, s.base)) {
                debit_.give(s.key.kind, s.key.bytes);
                s.base = nullptr;
            }
        }
        const bool clean = live() == Scratch{};
        std::lock_guard lock(mu_);
        phase_ = clean ? Phase::Closed : Phase::Retained;
        return clean;
    }

    const ColdPlan held_;
    const SlotProvider provider_;
    Budget debit_;
    std::mutex mu_;
    Phase phase_ = Phase::Fresh;
    std::array<Slot, 2 * worker_limit> slots_{};
    int count_ = 0;
};

}  // namespace brl::brt::card_loader
