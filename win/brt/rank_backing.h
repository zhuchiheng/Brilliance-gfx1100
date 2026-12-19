/* Private W5, static TP2. Actual pageable host backing evidence and lifetime
 * for one Mover's RAM store, retained relay inputs and DirectFile EOF bounce.
 * One nonmoving owner per rank, bound alongside RankMoverFile before init.
 * Keep buffers stable after publishing or fail closed on attempted growth.
 * Never fabricate OS/job commit visibility or copy setup snapshots as frees. */
#pragma once

#include "brt/rank_tiers.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>

namespace brl::brt::rank_backing {

using Size = rank_tiers::Size;
using Range = rank_tiers::Range;
inline constexpr int workers = rank_tiers::workers;
inline constexpr Size block = rank_tiers::block;
inline constexpr Size bounce_bytes = rad::kMiB;
static_assert(bounce_bytes == (Size{1} << 20) && bounce_bytes % block == 0);

struct Published {
    Range store{};
    Range bounce{};
    std::array<Range, workers> inputs{};
    Size held = 0;
    // Complete proves local owned allocation inventory and post-publish freeze.
    // It NEVER proves OS/process/job commit visibility (PageBacking::visible).
    bool complete = false;

    rank_tiers::Backing backing(Range pool) const noexcept {
        return {pool, store, bounce, inputs};
    }
};

struct Released {
    // Recorded ONLY at actual release time; never copied from Published.
    Range store{};
    Range bounce{};
    std::array<Range, workers> inputs{};
    bool joined = false;
    bool verified_empty = false;
    bool never_bound = false;
    bool published = false;
    bool complete = false;
};

template<class Port, class ReleaseMutex = std::mutex>
class Tracker final {
    enum class Phase {
        Fresh,
        Bound,
        Starting,
        Ready,
        Filling,
        Filled,
        Published,
        Releasing,
        Failed,
        Sealed,
    };

    struct Slot {
        Range live{};
        Range last_freed{};
        Range teardown_freed{};
        std::uint64_t allocs = 0;
        std::uint64_t frees = 0;
        bool busy = false;
    };

    static bool same(Range a, Range b) noexcept {
        return a.base == b.base && a.bytes == b.bytes;
    }

    static bool valid_range(std::uintptr_t base, Size bytes) noexcept {
        return base != 0 && bytes > 0 && base % block == 0 && bytes % block == 0 &&
               std::uint64_t(bytes) <= UINTPTR_MAX - base;
    }

    static bool valid_cost(int rank, const rank_tiers::Cost& c) noexcept {
        if ((rank != 0 && rank != 1) ||
            c.ram < 0 || c.ram % block != 0 || std::uint64_t(c.ram) > SIZE_MAX ||
            c.input_max < 0 || c.input_max % block != 0 || std::uint64_t(c.input_max) > SIZE_MAX ||
            c.relay < 0 || c.relay % block != 0 ||
            c.input_max > INT64_MAX / workers || c.relay != workers * c.input_max ||
            (c.bounce != 0 && c.bounce != bounce_bytes) ||
            c.fill_max < 0 || c.fill_max > c.input_max || c.fill_max % block != 0 ||
            (c.fill_bounce != 0 && c.fill_bounce != c.bounce))
            return false;
        return true;
    }

    bool overlaps_any_live_locked(Range r, const Slot* skip) const noexcept {
        const auto hits = [&](const Slot& s) {
            if (&s == skip || !s.live.bytes) return false;
            return r.base < s.live.base + std::uintptr_t(s.live.bytes) &&
                   s.live.base < r.base + std::uintptr_t(r.bytes);
        };
        if (hits(store_) || hits(bounce_)) return true;
        for (const auto& s : inputs_)
            if (hits(s)) return true;
        return false;
    }

    static bool slot_clean(const Slot& s) noexcept {
        return !s.busy && s.live.base == 0 && s.live.bytes == 0 && s.allocs == s.frees;
    }

    bool all_live_disjoint_locked() const noexcept {
        std::array<Range, workers + 2> spans{};
        std::size_t count = 0;
        const auto take = [&](const Slot& s) {
            const Range r = s.live;
            if (!r.bytes) return r.base == 0;
            if (!valid_range(r.base, r.bytes)) return false;
            for (std::size_t i = 0; i < count; ++i) {
                if (r.base < spans[i].base + std::uintptr_t(spans[i].bytes) &&
                    spans[i].base < r.base + std::uintptr_t(r.bytes))
                    return false;
            }
            spans[count++] = r;
            return true;
        };
        if (!take(store_) || !take(bounce_)) return false;
        for (const auto& s : inputs_)
            if (!take(s)) return false;
        return true;
    }

    bool free_slot(Slot& s, std::uint8_t*& ptr, Size* cap) noexcept {
        Range dying{};
        void* raw = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (s.busy) {
                corrupt_ = failed_ = true;
                return false;
            }
            const Size caller_cap = cap ? *cap : s.live.bytes;
            if (!ptr) {
                if ((cap && *cap != 0) || s.live.base != 0 || s.live.bytes != 0) {
                    corrupt_ = failed_ = true;
                    return false;
                }
                return true;
            }
            const auto base = reinterpret_cast<std::uintptr_t>(ptr);
            if (phase_ == Phase::Sealed || s.live.base != base || s.live.bytes <= 0 ||
                (cap && caller_cap != s.live.bytes)) {
                corrupt_ = failed_ = true;
                return false;
            }
            dying = s.live;
            raw = ptr;
            if (phase_ == Phase::Published) phase_ = Phase::Releasing;
            s.busy = true;
            ++in_flight_;
        }
        std::lock_guard<ReleaseMutex> releasing(release_mu_);
        port_.release(raw);
        ptr = nullptr;
        if (cap) *cap = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            s.live = {};
            ++s.frees;
            s.last_freed = dying;
            if (was_published_) s.teardown_freed = dying;
            s.busy = false;
            --in_flight_;
        }
        return true;
    }

    const int rank_;
    const rank_tiers::Cost cost_;
    Port port_;
    // The allocator may recycle a range before release() returns. Serialize
    // release through its receipt with validation of newly allocated ranges.
    // Acquire this before mu_, never while holding mu_. Allocation, copying
    // and file IO stay parallel, and Port never runs under the state lock.
    ReleaseMutex release_mu_;
    mutable std::mutex mu_;
    Phase phase_ = Phase::Fresh;
    const void* bound_mover_ = nullptr;
    const void* bound_file_ = nullptr;
    int relay_threads_ = 0;
    Size filled_bytes_ = 0;
    std::size_t in_flight_ = 0;
    bool ever_bound_ = false;
    bool mover_attached_ = false;
    bool file_attached_ = false;
    bool was_published_ = false;
    bool failed_ = false;
    bool growth_refused_ = false;
    bool corrupt_ = false;
    Slot store_{};
    Slot bounce_{};
    std::array<Slot, workers> inputs_{};
    Published published_{};
    Released sealed_{};

public:
    Tracker(int rank, rank_tiers::Cost cost, Port port = {}) noexcept
        : rank_(rank), cost_(std::move(cost)), port_(std::move(port)) {}
    Tracker(const Tracker&) = delete;
    Tracker& operator=(const Tracker&) = delete;

    int rank() const noexcept { return rank_; }
    const rank_tiers::Cost& cost() const noexcept { return cost_; }

    int relay_threads() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return relay_threads_;
    }

    [[nodiscard]] bool bind(const void* mover, const void* file) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (phase_ != Phase::Fresh || !valid_cost(rank_, cost_) || !mover || !file ||
            mover == file || failed_ || corrupt_) {
            failed_ = true;
            return false;
        }
        bound_mover_ = mover;
        bound_file_ = file;
        ever_bound_ = true;
        mover_attached_ = true;
        file_attached_ = true;
        phase_ = Phase::Bound;
        return true;
    }

    [[nodiscard]] bool start(int rank, int world, Size plan_ram_bytes) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (phase_ != Phase::Bound || failed_ || corrupt_ || !mover_attached_ ||
            !file_attached_ || rank != rank_ || world != 2 || plan_ram_bytes != cost_.ram) {
            failed_ = true;
            if (phase_ == Phase::Bound) phase_ = Phase::Failed;
            return false;
        }
        phase_ = Phase::Starting;
        return true;
    }

    [[nodiscard]] bool init_ready(int relay_threads) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (phase_ != Phase::Starting || failed_ || corrupt_ || !mover_attached_ ||
            !file_attached_ || relay_threads < 1 || relay_threads > workers) {
            failed_ = true;
            if (phase_ == Phase::Starting) phase_ = Phase::Failed;
            return false;
        }
        relay_threads_ = relay_threads;
        phase_ = Phase::Ready;
        return true;
    }

    void fail_start() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        failed_ = true;
        if (phase_ == Phase::Bound || phase_ == Phase::Starting) phase_ = Phase::Failed;
    }

    [[nodiscard]] bool begin_fill(Size plan_ram_bytes) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (phase_ != Phase::Ready || failed_ || corrupt_ || !mover_attached_ ||
            !file_attached_ || plan_ram_bytes != cost_.ram || in_flight_ != 0) {
            failed_ = true;
            if (phase_ == Phase::Ready) phase_ = Phase::Failed;
            return false;
        }
        phase_ = Phase::Filling;
        return true;
    }

    [[nodiscard]] bool end_fill(bool ok, Size held_bytes) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (phase_ != Phase::Filling) {
            failed_ = true;
            return false;
        }
        if (!ok || failed_ || corrupt_ || in_flight_ != 0 || held_bytes != cost_.ram ||
            store_.live.bytes != held_bytes || (held_bytes > 0) != (store_.live.base != 0)) {
            failed_ = true;
            phase_ = Phase::Failed;
            return false;
        }
        filled_bytes_ = held_bytes;
        phase_ = Phase::Filled;
        return true;
    }

    [[nodiscard]] std::uint8_t* alloc_store(Size bytes) noexcept {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (phase_ != Phase::Filling || was_published_ || failed_ || corrupt_ ||
                !mover_attached_ || !file_attached_ || bytes <= 0 || bytes != cost_.ram ||
                bytes % block != 0 || std::uint64_t(bytes) > SIZE_MAX ||
                store_.busy || store_.live.base != 0 || store_.live.bytes != 0 ||
                store_.allocs != 0) {
                failed_ = true;
                return nullptr;
            }
            store_.busy = true;
            ++in_flight_;
        }
        void* fresh = port_.allocate(static_cast<std::size_t>(block),
                                     static_cast<std::size_t>(bytes));
        std::lock_guard<ReleaseMutex> released(release_mu_);
        std::lock_guard<std::mutex> lk(mu_);
        store_.busy = false;
        --in_flight_;
        if (!fresh) {
            failed_ = true;
            return nullptr;
        }
        const auto base = reinterpret_cast<std::uintptr_t>(fresh);
        if (!valid_range(base, bytes) || overlaps_any_live_locked({base, bytes}, &store_)) {
            corrupt_ = failed_ = true;
            return nullptr;
        }
        store_.live = {base, bytes};
        ++store_.allocs;
        return static_cast<std::uint8_t*>(fresh);
    }

    bool free_store(std::uint8_t*& ptr) noexcept {
        return free_slot(store_, ptr, nullptr);
    }

    [[nodiscard]] int ensure_input(int slot, Size need, std::uint8_t*& ptr, Size& cap) noexcept {
        if (need <= 0 || need % block != 0 || std::uint64_t(need) > SIZE_MAX ||
            slot < 0 || slot >= workers) {
            refuse_untracked();
            return RAD_E_INVAL;
        }
        void* old_ptr = nullptr;
        Range old_range{};
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (corrupt_ || !mover_attached_ || !file_attached_ || slot >= relay_threads_) {
                failed_ = true;
                return RAD_E_STATE;
            }
            if (phase_ != Phase::Filling && phase_ != Phase::Published) {
                failed_ = true;
                return RAD_E_STATE;
            }
            if (failed_ || growth_refused_) return RAD_E_STATE;
            Slot& s = inputs_[slot];
            if (s.busy) {
                corrupt_ = failed_ = true;
                return RAD_E_STATE;
            }
            const auto cur_base = reinterpret_cast<std::uintptr_t>(ptr);
            if (cur_base != s.live.base || cap != s.live.bytes) {
                corrupt_ = failed_ = true;
                return RAD_E_STATE;
            }
            if (need > cost_.input_max) {
                if (phase_ == Phase::Published) growth_refused_ = true;
                else failed_ = true;
                return RAD_E_SCRATCH;
            }
            if (ptr && cap >= need) return RAD_OK;
            if (phase_ == Phase::Published || was_published_) {
                growth_refused_ = true;
                return RAD_E_STATE;
            }
            Size other_total = 0;
            for (int j = 0; j < workers; ++j) {
                if (j == slot) continue;
                if (inputs_[j].live.bytes > cost_.relay - other_total) {
                    failed_ = true;
                    return RAD_E_SCRATCH;
                }
                other_total += inputs_[j].live.bytes;
            }
            if (need > cost_.relay - other_total) {
                failed_ = true;
                return RAD_E_SCRATCH;
            }
            old_ptr = ptr;
            old_range = s.live;
            s.busy = true;
            ++in_flight_;
        }
        if (old_ptr) {
            std::lock_guard<ReleaseMutex> releasing(release_mu_);
            port_.release(old_ptr);
            ptr = nullptr;
            cap = 0;
            std::lock_guard<std::mutex> lk(mu_);
            Slot& s = inputs_[slot];
            s.live = {};
            ++s.frees;
            s.last_freed = old_range;
        }
        void* fresh = port_.allocate(static_cast<std::size_t>(block),
                                     static_cast<std::size_t>(need));
        std::lock_guard<ReleaseMutex> released(release_mu_);
        std::lock_guard<std::mutex> lk(mu_);
        Slot& s = inputs_[slot];
        s.busy = false;
        --in_flight_;
        if (!fresh) {
            failed_ = true;
            return RAD_E_NOMEM;
        }
        const auto base = reinterpret_cast<std::uintptr_t>(fresh);
        if (!valid_range(base, need) || overlaps_any_live_locked({base, need}, &s)) {
            corrupt_ = failed_ = true;
            return RAD_E_STATE;
        }
        s.live = {base, need};
        ++s.allocs;
        ptr = static_cast<std::uint8_t*>(fresh);
        cap = need;
        return RAD_OK;
    }

    bool free_input(int slot, std::uint8_t*& ptr, Size& cap) noexcept {
        if (slot < 0 || slot >= workers) {
            std::lock_guard<std::mutex> lk(mu_);
            corrupt_ = failed_ = true;
            return false;
        }
        return free_slot(inputs_[slot], ptr, &cap);
    }

    [[nodiscard]] int ensure_bounce(std::uint8_t*& ptr, Size& cap, Size want) noexcept {
        if (want != bounce_bytes) {
            std::lock_guard<std::mutex> lk(mu_);
            corrupt_ = failed_ = true;
            return RAD_E_INVAL;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (corrupt_ || !mover_attached_ || !file_attached_) {
                failed_ = true;
                return RAD_E_STATE;
            }
            if (phase_ != Phase::Filling && phase_ != Phase::Published) {
                failed_ = true;
                return RAD_E_STATE;
            }
            if (failed_ || growth_refused_) return RAD_E_STATE;
            if (bounce_.busy) {
                corrupt_ = failed_ = true;
                return RAD_E_STATE;
            }
            const auto cur_base = reinterpret_cast<std::uintptr_t>(ptr);
            if (cur_base != bounce_.live.base || cap != bounce_.live.bytes) {
                corrupt_ = failed_ = true;
                return RAD_E_STATE;
            }
            if (ptr) {
                if (cap != want || want > cost_.bounce) {
                    corrupt_ = failed_ = true;
                    return RAD_E_STATE;
                }
                return RAD_OK;
            }
            if (phase_ == Phase::Published || was_published_) {
                growth_refused_ = true;
                return RAD_E_STATE;
            }
            if (cost_.bounce < want) {
                failed_ = true;
                return RAD_E_STATE;
            }
            bounce_.busy = true;
            ++in_flight_;
        }
        void* fresh = port_.allocate(static_cast<std::size_t>(block),
                                     static_cast<std::size_t>(want));
        std::lock_guard<ReleaseMutex> released(release_mu_);
        std::lock_guard<std::mutex> lk(mu_);
        bounce_.busy = false;
        --in_flight_;
        if (!fresh) {
            failed_ = true;
            return RAD_E_NOMEM;
        }
        const auto base = reinterpret_cast<std::uintptr_t>(fresh);
        if (!valid_range(base, want) || overlaps_any_live_locked({base, want}, &bounce_)) {
            corrupt_ = failed_ = true;
            return RAD_E_STATE;
        }
        bounce_.live = {base, want};
        ++bounce_.allocs;
        ptr = static_cast<std::uint8_t*>(fresh);
        cap = want;
        return RAD_OK;
    }

    bool free_bounce(std::uint8_t*& ptr, Size& cap) noexcept {
        return free_slot(bounce_, ptr, &cap);
    }

    bool serving_ready() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return phase_ == Phase::Published && !failed_ && !growth_refused_ && !corrupt_ &&
               mover_attached_ && file_attached_;
    }

    // A historical publication is retained for cleanup. Only return a live
    // inventory for its original mover, while the fill is still intact.
    [[nodiscard]] std::optional<Published> held_inventory(
            const void* mover, int rank, const rank_tiers::Cost& cost, int threads) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (phase_ != Phase::Published || failed_ || growth_refused_ || corrupt_ ||
            in_flight_ || !mover_attached_ || !file_attached_ || bound_mover_ != mover ||
            rank_ != rank || cost_ != cost || relay_threads_ != threads) return std::nullopt;
        return published_;
    }

    void refuse_untracked() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (phase_ == Phase::Published) growth_refused_ = true;
        failed_ = true;
    }

    bool detach_mover() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (!mover_attached_) {
            corrupt_ = failed_ = true;
            return false;
        }
        mover_attached_ = false;
        if (phase_ == Phase::Published) phase_ = Phase::Releasing;
        if (!slot_clean(store_)) corrupt_ = failed_ = true;
        for (const auto& s : inputs_)
            if (!slot_clean(s)) corrupt_ = failed_ = true;
        return !corrupt_;
    }

    bool detach_file() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (!file_attached_) {
            corrupt_ = failed_ = true;
            return false;
        }
        file_attached_ = false;
        if (phase_ == Phase::Published) phase_ = Phase::Releasing;
        if (!slot_clean(bounce_)) corrupt_ = failed_ = true;
        return !corrupt_;
    }

    template<class Verify>
    [[nodiscard]] std::optional<Published> publish(const void* mover, Size held, Verify&& verify) {
        Published candidate{};
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto fail = [&]() -> std::optional<Published> {
                failed_ = true;
                if (phase_ == Phase::Filled) phase_ = Phase::Failed;
                return std::nullopt;
            };
            if (phase_ != Phase::Filled || was_published_ || failed_ || growth_refused_ ||
                corrupt_ || in_flight_ != 0 || !mover_attached_ || !file_attached_ ||
                !mover || mover != bound_mover_ || held != filled_bytes_ || held != cost_.ram ||
                store_.live.bytes != held || (held > 0) != (store_.live.base != 0) ||
                bounce_.live.bytes < cost_.fill_bounce ||
                (bounce_.live.bytes != 0 && bounce_.live.bytes != cost_.bounce) ||
                (bounce_.live.bytes > 0) != (bounce_.live.base != 0) ||
                relay_threads_ < 1 || relay_threads_ > workers || !all_live_disjoint_locked())
                return fail();
            Size largest = 0, total = 0;
            for (int j = 0; j < workers; ++j) {
                const Range r = inputs_[j].live;
                if (r.bytes) {
                    if (j >= relay_threads_ || r.bytes > cost_.input_max ||
                        r.bytes > cost_.relay - total)
                        return fail();
                    total += r.bytes;
                    largest = std::max(largest, r.bytes);
                } else if (r.base != 0 || (j >= relay_threads_ && inputs_[j].allocs != 0)) {
                    return fail();
                }
            }
            if (largest < cost_.fill_max) return fail();
            candidate.store = store_.live;
            candidate.bounce = bounce_.live;
            for (int j = 0; j < workers; ++j) candidate.inputs[j] = inputs_[j].live;
            candidate.held = held;
            candidate.complete = true;
            ++in_flight_;
        }
        bool verified = false;
        try {
            verified = static_cast<bool>(verify(candidate));
        } catch (...) {
            verified = false;
        }
        std::lock_guard<std::mutex> lk(mu_);
        --in_flight_;
        const bool unchanged =
            phase_ == Phase::Filled && !was_published_ && !failed_ && !growth_refused_ &&
            !corrupt_ && in_flight_ == 0 && mover_attached_ && file_attached_ &&
            same(store_.live, candidate.store) && same(bounce_.live, candidate.bounce) &&
            std::equal(candidate.inputs.begin(), candidate.inputs.end(), inputs_.begin(),
                       [](Range a, const Slot& s) { return same(a, s.live); });
        if (!verified || !unchanged) {
            failed_ = true;
            if (phase_ == Phase::Filled) phase_ = Phase::Failed;
            return std::nullopt;
        }
        store_.teardown_freed = {};
        bounce_.teardown_freed = {};
        for (auto& s : inputs_) s.teardown_freed = {};
        published_ = candidate;
        was_published_ = true;
        phase_ = Phase::Published;
        return published_;
    }

    // Seal only after all workers have joined and Mover/DirectFile have been destroyed.
    [[nodiscard]] bool seal(bool joined) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (!joined) return false;
        if (phase_ == Phase::Sealed) return sealed_.verified_empty;
        if (mover_attached_ || file_attached_ || in_flight_ != 0) return false;

        // A cancelled, untouched owner can prove emptiness. A rejected
        // first bind cannot speak for buffers already held by its caller.
        bool ok = !corrupt_ && (ever_bound_ || !failed_) &&
                  slot_clean(store_) && slot_clean(bounce_);
        for (const auto& s : inputs_) ok = ok && slot_clean(s);

        Released out{};
        out.joined = true;
        out.never_bound = !ever_bound_;
        out.published = was_published_;
        if (was_published_) {
            out.store = store_.teardown_freed;
            out.bounce = bounce_.teardown_freed;
            for (int j = 0; j < workers; ++j) out.inputs[j] = inputs_[j].teardown_freed;
            ok = ok && same(out.store, published_.store) && same(out.bounce, published_.bounce) &&
                 std::equal(out.inputs.begin(), out.inputs.end(), published_.inputs.begin(), same);
        } else {
            out.store = store_.last_freed;
            out.bounce = bounce_.last_freed;
            for (int j = 0; j < workers; ++j) out.inputs[j] = inputs_[j].last_freed;
        }
        out.verified_empty = ok;
        out.complete = ok && was_published_ && !failed_ && !growth_refused_ && !corrupt_;
        sealed_ = out;
        phase_ = Phase::Sealed;
        return sealed_.verified_empty;
    }

    std::optional<Published> published() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (!was_published_) return std::nullopt;
        return published_;
    }

    Released released() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return sealed_;
    }

    bool growth_refused() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return growth_refused_;
    }

    bool corrupt() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return corrupt_;
    }

    bool detached() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return !mover_attached_ && !file_attached_ && !in_flight_;
    }

    bool sealed() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return phase_ == Phase::Sealed;
    }
};

}  // namespace brl::brt::rank_backing

#if defined(_WIN32)
#include "brt/card_attempt_monitor.h"
#include "os/os.h"

namespace rad {
class DirectFile;
class FileTier;
class Mover;
}  // namespace rad

namespace brl::brt {

namespace rank_backing {
struct WindowsPort {
    void* allocate(std::size_t align, std::size_t bytes) const noexcept {
        return rad::os::aligned_alloc(align, bytes);
    }
    void release(void* p) const noexcept { rad::os::aligned_free(p); }
};
}  // namespace rank_backing

// Only the engine owner and the bound Mover/DirectFile can mediate backing.
class RankBacking final {
    friend class rad::Mover;
    friend class rad::FileTier;
    friend class rad::DirectFile;

    rank_backing::Tracker<rank_backing::WindowsPort> tracker_;

    [[nodiscard]] bool bind(const void* mover, const void* file) noexcept {
        return tracker_.bind(mover, file);
    }
    [[nodiscard]] bool start(int rank, int world, rank_backing::Size plan_ram_bytes) noexcept {
        return tracker_.start(rank, world, plan_ram_bytes);
    }
    [[nodiscard]] bool init_ready(int relay_threads) noexcept {
        return tracker_.init_ready(relay_threads);
    }
    void fail_start() noexcept { tracker_.fail_start(); }
    [[nodiscard]] bool begin_fill(rank_backing::Size plan_ram_bytes) noexcept {
        return tracker_.begin_fill(plan_ram_bytes);
    }
    [[nodiscard]] bool end_fill(bool ok, rank_backing::Size held_bytes) noexcept {
        return tracker_.end_fill(ok, held_bytes);
    }
    [[nodiscard]] std::uint8_t* alloc_store(rank_backing::Size bytes) noexcept {
        return tracker_.alloc_store(bytes);
    }
    bool free_store(std::uint8_t*& ptr) noexcept { return tracker_.free_store(ptr); }
    [[nodiscard]] int ensure_input(int slot, rank_backing::Size need, std::uint8_t*& ptr,
                                   rank_backing::Size& cap) noexcept {
        return tracker_.ensure_input(slot, need, ptr, cap);
    }
    bool free_input(int slot, std::uint8_t*& ptr, rank_backing::Size& cap) noexcept {
        return tracker_.free_input(slot, ptr, cap);
    }
    [[nodiscard]] int ensure_bounce(std::uint8_t*& ptr, rank_backing::Size& cap,
                                    rank_backing::Size want) noexcept {
        return tracker_.ensure_bounce(ptr, cap, want);
    }
    bool free_bounce(std::uint8_t*& ptr, rank_backing::Size& cap) noexcept {
        return tracker_.free_bounce(ptr, cap);
    }
    bool serving_ready() const noexcept { return tracker_.serving_ready(); }
    void refuse_untracked() noexcept { tracker_.refuse_untracked(); }
    void detach_mover() noexcept {
        if (!tracker_.detach_mover())
            attempt_monitor::report("rank_backing_release", RAD_E_STATE);
    }
    void detach_file() noexcept {
        if (!tracker_.detach_file())
            attempt_monitor::report("rank_backing_release", RAD_E_STATE);
    }

public:
    RankBacking(int rank, rank_tiers::Cost cost) noexcept : tracker_(rank, std::move(cost)) {}
    ~RankBacking() noexcept {
        if (!tracker_.detached()) {
            attempt_monitor::report("rank_backing_attached", RAD_E_STATE, true);
            std::terminate();  // No monitor installed. Never leave a dangling owner.
        }
    }
    RankBacking(const RankBacking&) = delete;
    RankBacking& operator=(const RankBacking&) = delete;

    // Publish after build_ram_store joins. Verifies guarded file, Mover identity
    // and weight-table offsets before freezing buffers. Never sets PageBacking::visible.
    template<class Mover>
    [[nodiscard]] std::optional<rank_backing::Published> publish(Mover& mover,
                                                                 rank_backing::Size held) {
        return tracker_.publish(std::addressof(mover), held,
                                [&](const rank_backing::Published& snap) {
                                    const auto& cost = tracker_.cost();
                                    if (snap.bounce.bytes != cost.bounce) return false;
                                    for (int i = 0; i < tracker_.relay_threads(); ++i)
                                        if (snap.inputs[i].bytes != cost.input_max) return false;
                                    return mover.check_threaded_file() &&
                                           mover.relay_threads() == tracker_.relay_threads() &&
                                           rank_tiers::store_matches(tracker_.cost(), mover, held,
                                                                     snap.store);
                                });
    }

    [[nodiscard]] bool seal(bool joined) noexcept { return tracker_.seal(joined); }
    std::optional<rank_backing::Published> published() const noexcept {
        return tracker_.published();
    }
    [[nodiscard]] std::optional<rank_backing::Published> held_inventory(
            const void* mover, int rank, const rank_tiers::Cost& cost, int threads) const {
        return tracker_.held_inventory(mover, rank, cost, threads);
    }
    rank_backing::Released released() const noexcept { return tracker_.released(); }
    bool growth_refused() const noexcept { return tracker_.growth_refused(); }
    bool corrupt() const noexcept { return tracker_.corrupt(); }
    bool sealed() const noexcept { return tracker_.sealed(); }
};

}  // namespace brl::brt
#endif
