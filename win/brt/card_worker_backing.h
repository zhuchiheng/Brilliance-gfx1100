/* New Windows cold loader. One checked private allocation per worker slot.
 * The coordinator serializes prepare/close, joins users, drains the lifetime,
 * then acknowledges releases. Neither a lease nor a destructor returns credit. */
#pragma once

#include "brt/card_lifetime.h"
#include "brt/card_scratch_slots.h"

#if defined(_WIN32)
#include <windows.h>

namespace brl::brt::card_loader {

struct WindowsPages {
    void* allocate(Size n) const noexcept {
        SYSTEM_INFO info{};
        GetSystemInfo(&info);
        if (info.dwPageSize != block) return nullptr;
        return VirtualAlloc(nullptr, static_cast<SIZE_T>(n), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    }
    bool exact(void* p, Size n) const noexcept {
        MEMORY_BASIC_INFORMATION m{};
        return VirtualQuery(p, &m, sizeof m) == sizeof m && m.AllocationBase == p &&
               m.BaseAddress == p && m.RegionSize == static_cast<SIZE_T>(n) &&
               m.Type == MEM_PRIVATE && m.State == MEM_COMMIT && m.Protect == PAGE_READWRITE;
    }
    bool release(void* p) const noexcept { return VirtualFree(p, 0, MEM_RELEASE) != 0; }
};

template<class Pages = WindowsPages>
class WorkerBacking final {
    using Life = CardLifetime;
    enum class State { Empty, Entered, Published, Uncertain, Released, Settled };
    struct Record {
        Life::Debit debit{};
        void* base = nullptr;
        State state = State::Empty;
    };

public:
    // first reserves 2 * worker_limit receipt indices for this attempt.
    WorkerBacking(Life& life, Life::Key key, std::size_t first, const ColdPlan& plan, Pages pages = {})
        : life_(life), key_(key), first_(first), plan_(plan), pages_(pages) {}
    WorkerBacking(const WorkerBacking&) = delete;
    WorkerBacking& operator=(const WorkerBacking&) = delete;

    SlotProvider provider() noexcept {
        return {this, [](void* self, SlotKey k) noexcept {
                    return static_cast<WorkerBacking*>(self)->back(k);
                }, [](void* self, SlotKey k, void* base) noexcept {
                    return static_cast<WorkerBacking*>(self)->release(k, base);
                }};
    }

    // Call only after joining every worker and closing WorkerSlots. A failed
    // ledger acknowledgement may be retried, but never an uncertain OS free.
    [[nodiscard]] bool settle() {
        if (!life_.can_drain(key_)) return false;
        bool all = true;
        for (auto& r : records_) {
            if (r.state == State::Released && life_.confirm_free(key_, r.debit, {true, true}))
                r.state = State::Settled;
            if (r.state != State::Empty && r.state != State::Settled) all = false;
        }
        return all;
    }

private:
    Record* lookup(SlotKey k) noexcept {
        if (key_.engine != &life_ || first_ > Life::slots - records_.size() ||
            !plan_.required() || k.index < 0 || k.index >= plan_.path.workers ||
            k.bytes <= 0 || (k.kind != Kind::Output && k.kind != Kind::Gather)) return nullptr;
        const bool output = k.kind == Kind::Output;
        if ((output ? plan_.outputs : plan_.gathers).bytes[k.index] != k.bytes) return nullptr;
        return &records_[k.index + (output ? 0 : worker_limit)];
    }

    bool relinquish(Record& r) noexcept {
        r.state = State::Uncertain;
        if (!pages_.release(r.base)) return false;
        r.base = nullptr;
        r.state = State::Released;
        return true;
    }

    SlotBacking back(SlotKey k) noexcept {
        using Result = Life::Result;
        using Outcome = Life::Outcome;
        using Back = SlotBacking::State;
        auto* r = lookup(k);
        if (!r || r->state != State::Empty) return {};
        r->debit = {first_ + std::size_t(r - records_.data()), Life::Type::Pageable, k.bytes};
        Result result = Result::PendingCleanup;
        try {
            result = life_.run(key_, r->debit, [&](Life::Key key, Life::Debit d) noexcept -> Life::Evidence {
                r->state = State::Entered;
                r->base = pages_.allocate(k.bytes);
                if (!r->base) {
                    r->state = State::Settled;
                    return {Outcome::NoBacking, key, d};
                }
                // Commit is not evidence that every page reduced Available RAM.
                // Keep the entire host debit held, including after a page-out.
                if (!pages_.exact(r->base, k.bytes)) return {};
                return {Outcome::CommittedPageable, key, d};
            });
        } catch (...) {
            // The lifetime retains its pending record if evidence posting threw.
            // Nothing was handed to a worker.
        }
        if (result == Result::Recorded) {
            r->state = State::Published;
            return {Back::Backed, r->base, k.bytes};
        }
        if (r->base && !relinquish(*r)) return {};
        return {Back::Absent};
    }

    bool release(SlotKey k, void* base) noexcept {
        auto* r = lookup(k);
        return r && r->state == State::Published && base && r->base == base && relinquish(*r);
    }

    Life& life_;
    const Life::Key key_;
    const std::size_t first_;
    const ColdPlan plan_;
    Pages pages_;
    std::array<Record, 2 * worker_limit> records_{};
};

}  // namespace brl::brt::card_loader
#endif
