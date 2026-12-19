/* Private Windows cold TP1 loader. These are local ceilings within a separately
 * held request. Freeing a buffer never replenishes a BRT reservation. */
#pragma once

#include "brt/card_loader.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <mutex>
#include <optional>
#include <utility>

namespace brl::brt::card_loader {

using Size = std::int64_t;
inline constexpr Size gather_limit = 4LL << 20;
inline constexpr int worker_limit = 16;
inline constexpr int readers = 6;

struct ColdPath {
    int tp = -1, ranks = -1, device = -1, workers = -1;
    Size file_bytes = -1;
    // Separately proved concurrent remainder, including allocation overhead,
    // metadata, stacks and any plugin or later warm scratch. No implicit zero.
    Size other = -1;
    bool cold_main_only = false;
    bool checked_ranges = false;   // BEFORE walking: source/shape math and destination extents
    bool operator==(const ColdPath&) const = default;
};

enum class Kind { Spill, Output, Gather };
struct Scratch {
    Size spill = 0, output = 0, gather = 0;
    bool operator==(const Scratch&) const = default;
};

// Preserve the order statistics, including ties. Equal totals need not
// describe interchangeable dedicated allocations.
struct SlotSizes {
    std::array<Size, worker_limit> bytes{};
    bool operator==(const SlotSizes&) const = default;

    bool matches(int workers, Size remaining, Size ceiling) const {
        for (int i = 0; i < worker_limit; ++i) {
            const Size n = bytes[i];
            if (n < 0 || n > ceiling || n > remaining || n % block ||
                std::uint64_t(n) > SIZE_MAX || (i >= workers && n)) return false;
            remaining -= n;
            ceiling = n;
        }
        return remaining == 0;
    }
};

struct ColdPlan {
    ColdPath path;
    Scratch limits;
    Size bounce = 0, tracking = 0;
    bool sweep = false, upload = false;
    SlotSizes outputs{}, gathers{};
    bool operator==(const ColdPlan&) const = default;

    [[nodiscard]] std::optional<Peak> required() const {
        if (path.tp != 1 || path.ranks != 1 || path.device < 0 || path.device == INT32_MAX ||
            path.workers < 2 || path.workers > worker_limit || path.file_bytes <= 0 ||
            path.file_bytes > INT64_MAX - min_payload - 2 * block || !path.cold_main_only ||
            !path.checked_ranges || path.other <= 0 ||
            bounce != (sweep ? readers * (1LL << 20) : 0) ||
            (!sweep && limits.spill) || (limits.output > 0) != upload ||
            (tracking > 0) != (limits.spill > 0) || limits.gather > limits.spill ||
            (!limits.spill && (upload || limits.gather)) ||
            limits.gather > path.workers * gather_limit ||
            !outputs.matches(path.workers, limits.output, INT64_MAX) ||
            !gathers.matches(path.workers, limits.gather, gather_limit)) return std::nullopt;
        Size total = 0;
        for (Size n : {limits.spill, limits.output, limits.gather, bounce, tracking, path.other}) {
            if (n < 0 || n % block || n > INT64_MAX - total) return std::nullopt;
            total += n;
        }
        return peak({sweep ? max_windows : 0, 0, upload ? 1 : 0, total});
    }
};

namespace scratch_detail {
inline Size pages(Size n) {
    if (n <= 0 || n > INT64_MAX - (block - 1) || std::uint64_t(n) > SIZE_MAX - (block - 1))
        return 0;
    return (n + block - 1) / block * block;
}

// A job runs once. At most one output per worker, and at most one retained
// gather per worker, possibly from an earlier job. Take the two maxima separately.
struct Largest {
    std::array<Size, worker_limit> slots{};
    void insert(Size n) {
        for (auto& v : slots) {
            if (n > v) std::swap(n, v);
            if (!n) break;
        }
    }
    bool sum(int workers, Size& dst, SlotSizes* saved = nullptr) const {
        if (saved) *saved = {};
        for (int i = 0; i < workers; ++i) {
            if (slots[i] > INT64_MAX - dst) return false;
            if (saved) saved->bytes[i] = slots[i];
            dst += slots[i];
        }
        return true;
    }
};
}  // namespace scratch_detail

// One immutable set of ceilings per pool. No lock crosses allocation or free.
class Budget {
public:
    explicit Budget(Scratch limits) : limits_(limits) {}
    Scratch live() const {
        std::lock_guard lock(mu_);
        return live_;
    }

private:
    friend class Buffer;
    friend class WorkerSlots;
    static Size Scratch::*field(Kind k) {
        switch (k) {
        case Kind::Spill: return &Scratch::spill;
        case Kind::Output: return &Scratch::output;
        case Kind::Gather: return &Scratch::gather;
        }
        return nullptr;
    }
    bool take(Kind k, Size n) {
        const auto f = field(k);
        if (!f || n <= 0 || (k == Kind::Gather && n > gather_limit)) return false;
        std::lock_guard lock(mu_);
        if (limits_.*f < n || live_.*f > limits_.*f - n) return false;
        live_.*f += n;
        return true;
    }
    void give(Kind k, Size n) {
        std::lock_guard lock(mu_);
        live_.*field(k) -= n;
    }
    const Scratch limits_;
    mutable std::mutex mu_;
    Scratch live_;
};

struct Storage {
    void* context;
    void* (*allocate)(void*, std::size_t) noexcept;
    void (*release)(void*, void*) noexcept;
};

// The sole owner of both the allocation and its debit. For a gather resize
// discard the old allocation first, just like the reference worker.
class Buffer {
public:
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { reset(); }

    [[nodiscard]] std::uint8_t* get(Budget& budget, Kind kind, Size bytes, Storage storage) {
        const Size n = scratch_detail::pages(bytes);
        if (!n || !storage.allocate || !storage.release) return nullptr;
        if (ptr_) {
            if (kind != Kind::Gather || kind_ != kind || budget_ != &budget) return nullptr;
            if (n <= size_) return ptr_;
            reset();
        }
        if (!budget.take(kind, n)) return nullptr;
        ptr_ = static_cast<std::uint8_t*>(storage.allocate(storage.context, std::size_t(n)));
        if (!ptr_) {
            budget.give(kind, n);
            return nullptr;
        }
        budget_ = &budget;
        size_ = n;
        kind_ = kind;
        storage_ = storage;
        return ptr_;
    }
    void reset() {
        if (!ptr_) return;
        storage_.release(storage_.context, ptr_);
        ptr_ = nullptr;
        budget_->give(kind_, size_);
    }

private:
    Budget* budget_ = nullptr;
    Kind kind_{};
    Size size_ = 0;
    Storage storage_{};
    std::uint8_t* ptr_ = nullptr;
};

namespace scratch_detail {
// Shared by the checked preallocation walk and the post-placement comparison.
// Neither reader may substitute an aggregate size for per-stage page rounding.
struct Charges {
    Largest outputs, gathers;
    Size spill = 0;
    bool upload = false;

    bool stage(Size input, Size stored, bool device, bool split) {
        const Size in = pages(input), out = pages(stored);
        if (!in || !out || in > INT64_MAX - spill) return false;
        spill += in;  // even every input may spill
        if (device) {
            upload = true;
            outputs.insert(out);
        }
        if (split && in <= gather_limit) gathers.insert(in);
        return true;
    }

    bool finish(ColdPlan& p, std::size_t runs, std::size_t stages) const {
        static_assert(sizeof(Buffer) <= INT32_MAX);
        if (p.path.workers < 2 || p.path.workers > worker_limit ||
            stages > INT32_MAX || stages > SIZE_MAX / sizeof(Buffer) ||
            runs > INT32_MAX / 16 || stages > runs) return false;
        p.sweep = runs != 0;
        p.upload = upload;
        p.limits = {spill, 0, 0};
        p.bounce = p.sweep ? readers * (1LL << 20) : 0;
        p.tracking = stages ? pages(Size(stages) * Size(sizeof(Buffer))) : 0;
        return (!stages || p.tracking) &&
               outputs.sum(p.path.workers, p.limits.output, &p.outputs) &&
               gathers.sum(p.path.workers, p.limits.gather, &p.gathers);
    }
};
}  // namespace scratch_detail

// Producer order, before plan_direct or the in-place sort. Reconstruct each
// plane from contiguous destination pieces, including its own 64-byte pad.
// TP1 only accepts collapsed runs. Never dereference a staged run's offset.
template<class Runs, class Stages>
[[nodiscard]] std::optional<ColdPlan> cold_plan(ColdPath path, const Runs& runs, const Stages& stages) {
    ColdPlan p{path, {}};
    // out_[slot] is int. A run contributes at most eight 8 MiB pieces
    // within a 64 MiB read. Leave room for boundary pieces as well.
    if (!p.required() || stages.size() > INT32_MAX || runs.size() > INT32_MAX / 16 ||
        stages.size() > SIZE_MAX / sizeof(Buffer)) return std::nullopt;
    Size total = 0;
    for (const auto& q : runs) {
        if (q.rank != 0 || q.ny != 1 || q.wb <= 0 || q.sp < q.wb || q.span != q.wb ||
            q.foff < 0 || q.foff > path.file_bytes - q.wb || q.stage < -1 || q.wb > INT64_MAX - total ||
            (q.stage < 0 ? (!q.dst || (q.dev != 0 && q.dev != 1))
                         : (q.dev || std::size_t(q.stage) >= stages.size()))) return std::nullopt;
        total += q.wb;
    }

    scratch_detail::Charges charges;
    std::size_t j = 0;
    for (std::size_t i = 0; i < stages.size(); ++i) {
        const auto& s = stages[i];
        if (!s.prog || !s.wi || s.wi >= s.prog->weights.size() || !s.dst ||
            s.device != path.device || s.fill || s.clip || s.in || s.own || s.reserved ||
            s.direct_issued || s.direct_lo != -1 || s.direct_hi != -1 || !s.gather.empty() ||
            s.remaining <= 0 || s.remaining > s.in_bytes) return std::nullopt;
        const auto& w = s.prog->weights[s.wi];
        if (!scratch_detail::pages(s.in_bytes) || w.n_sel <= 0 ||
            std::size_t(w.n_sel) > std::size(s.plane_off) ||
            w.n_sel > 32 || (w.identity && !w.widen && !w.narrow && !w.pad_cols) ||
            int(w.widen) + int(w.narrow) + int(w.pad_cols) > 1) return std::nullopt;

        while (j < runs.size() && runs[j].stage == -1) ++j;
        const auto first = j;
        Size at = 0, dense = 0;
        for (int k = 0; k < w.n_sel; ++k) {
            const Size end = k + 1 < w.n_sel ? s.plane_off[k + 1] : s.in_bytes;
            if (s.plane_off[k] != at || end <= at || end > s.in_bytes) return std::nullopt;
            while (j < runs.size() && runs[j].stage == int(i)) {
                const auto& q = runs[j];
                const auto off = reinterpret_cast<std::intptr_t>(q.dst);
                if (off == end) break;
                if (off != at || q.wb > end - at) return std::nullopt;
                dense += q.wb;   // dense <= at + wb <= end
                at += q.wb;
                ++j;
            }
            if (at == s.plane_off[k] || (at + 63) / 64 * 64 != end) return std::nullopt;
            at = end;
        }
        if (dense != s.remaining || !charges.stage(s.in_bytes, w.stored_bytes, s.dev,
                                                    j - first > std::size_t(w.n_sel))) return std::nullopt;
    }
    while (j < runs.size() && runs[j].stage == -1) ++j;
    if (j != runs.size() || !charges.finish(p, runs.size(), stages.size()) || !p.required())
        return std::nullopt;
    return p;
}

}  // namespace brl::brt::card_loader
