/* Checked threaded bounds. The checkpoint store and cold sweep are shared
 * across ranks. Only rank zero carries those obligations. */
#pragma once
#include "brt/card_loader_scratch.h"
#include "brt/card_spans.h"
#include "brt/rank_tiers.h"
#include "device/host_policy.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace brl::brt { class RankHold; }

namespace brl::brt::thread_budget {
using Size = std::int64_t;
using card_spans::detail::add;

// The early host admission computes the store for every rank before the
// final plans exist. Prove both products and the entire host sum first.
inline std::optional<Size> planned_store(Size ranks, Size per_rank_mib, Size pins,
                                         Size relay, Size prefix_mib, Size headroom_mib) {
    constexpr Size mib = rad::kMiB;
    if ((ranks != 2 && ranks != 4) || per_rank_mib < 0 || per_rank_mib > INT64_MAX / mib / ranks ||
        prefix_mib < 0 || prefix_mib > INT64_MAX / mib ||
        headroom_mib < 0 || headroom_mib > INT64_MAX / mib) return {};
    const Size store = ranks * per_rank_mib * mib;
    const Size floor = (std::max)(rad::hb::kDefaultHostFloor, headroom_mib * mib);
    Size peak = store;
    if (!add(peak, pins) || !add(peak, relay) || !add(peak, prefix_mib * mib) ||
        !add(peak, rad::kHostMiscAllowance) || !add(peak, floor)) return {};
    return store;
}

// HIP checks available room independently for each allocation. The batch
// builder issues one request for text and four more for media when present.
inline std::optional<Size> batch_room(const std::array<Size, 5>& regions, Size total) {
    if (regions[0] <= 0 || total <= 0) return {};
    card_spans::Span span;
    for (std::size_t i = 0; i < regions.size(); ++i) {
        const Size bytes = regions[i];
        if (i && (bytes == 0) != (regions[1] == 0)) return {};
        if (bytes < 0 || (bytes && !card_spans::detail::add_dispatch(span, bytes, 0))) return {};
    }
    if (span.ordinary != total || span.room < total) return {};
    return span.room;
}

inline std::optional<Size> margin(Size head_mib, Size reserve, Size queues, Size per, Size scratch) {
    constexpr Size mib = 1LL << 20;
    if (head_mib < 0 || head_mib > INT64_MAX / mib || reserve < 0 ||
        queues < 2 || per < 0 || per > INT64_MAX / queues) return {};
    Size n = 16 * mib;
    if (!add(n, (std::max)(head_mib * mib, reserve)) || !add(n, queues * per) || !add(n, scratch))
        return {};
    return n;
}

inline bool rectangle(Size stride, Size row, Size count, Size column, Size width, Size extent, Size& left) {
    if (stride <= 0 || row < 0 || count <= 0 || column < 0 || width <= 0 || width > stride ||
        column > stride - width || extent < column + width || left < 0 || count > left / width)
        return false;
    const Size last = (extent - column - width) / stride;
    if (row > last || count - 1 > last - row) return false;
    left -= count * width;
    return true;
}

struct Store {
    Size slot = 0, limit = 0;
    bool tagged = false;
    bool fits(Size actual_slot, Size count) const {
        if (slot < 0 || limit < 0 || slot != actual_slot || count < 0 ||
            (count && (!slot || count > limit / slot))) return false;
        return tagged || slot * count == limit;
    }
};

inline std::optional<Store> store(Size slot, Size slots, bool prefix, Size total, Size floor) {
    if (slot < 0 || slots < -1 || floor <= 0) return {};
    if (!prefix || !slot || !slots) return Store{slot, 0, false};
    const bool automatic = slots == -1;
    if (automatic) {
        if (total <= 0) return {};
        slots = (std::max)(floor, total / 8 / slot);
    }
    if (slots > (INT64_MAX / 8 - 1) / slot) return {};
    return Store{slot, slot * slots, automatic};
}

// A real, enforced spill budget beside the 4 GiB region. reserve() alone
// permits oversubscription when a weight cannot be completed yet.
struct Loader {
    card_loader::Scratch scratch{card_loader::region, 0,
        card_loader::worker_limit * card_loader::gather_limit};
    Size tracking = 0;
    Size mapped_work = 0;  // loader-only range vectors, never spare tracking space
    std::optional<card_loader::Peak> peak() const {
        using namespace card_loader;
        Size other = readers * (1LL << 20);
        for (Size n : {tracking, mapped_work, scratch.spill, scratch.output, scratch.gather})
            if (!add(other, n)) return {};
        return card_loader::peak({max_windows, min_payload, 1, other});
    }
};

// Only a complete plan pair can reach the threaded probe. Build both lines
// from scratch, including the single sweep. RankHold::open_pages adds the
// retained store, relay and bounce once, to the very request it submits.
struct PagePrice {
    rank_tiers::Pair plan;
    Request request;
    Loader loader;
    Size sweep;
};

namespace pricing {
template<class Rank, class Inspect, class Price>
std::optional<PagePrice> lines(
        const Rank& first, const Rank& second, Inspect inspect, Size mapped_work,
        const std::vector<std::int32_t>& ids, Size step_host, const Store& checkpoint, Price&& price) {
    if (step_host <= 0 || ids.size() > INT32_MAX || first.program.meta.n_vocab <= 0 ||
        first.program.meta.n_vocab != second.program.meta.n_vocab ||
        std::any_of(ids.begin(), ids.end(), [&](auto id) {
            return id < 0 || id >= first.program.meta.n_vocab;
        }) || checkpoint.slot < 0 || checkpoint.limit < 0 ||
        (checkpoint.tagged && !checkpoint.limit) ||
        (checkpoint.limit && (!checkpoint.slot || checkpoint.limit % checkpoint.slot))) return {};
    auto plan = inspect();
    if (!plan || plan->has_mapped_table() != (mapped_work > 0)) return {};

    Request request;
    request.what = "private threaded engine";
    request.private_threaded_commit = true;
    request.ranks.resize(2);
    const Size eog = (std::max<Size>)(1, static_cast<Size>(ids.size())) * 4;
    card_loader::scratch_detail::Largest outputs;
    Size weights = 0;
    for (std::size_t i = 0; i < 2; ++i) {
        auto& n = request.ranks[i];
        const auto& cost = (*plan)[i];
        const auto& c = i ? second.config : first.config;
        Size pools = cost.weights_pool;
        if (c.vram_kv_mib <= 0 || c.vram_kv_mib > INT64_MAX / rad::kMiB ||
            !add(pools, c.vram_kv_mib * rad::kMiB) ||
            !price(i, cost, eog, n, outputs, weights) ||
            n.vram_pools != pools || n.pinned < cost.pinned_pool ||
            n.pageable || n.misc || n.checkpoint_pin_bound) return {};
    }
    Loader loader;
    loader.mapped_work = mapped_work;
    if (!threaded_commit_shape(request) || weights < 0 || weights > INT32_MAX ||
        !outputs.sum(card_loader::worker_limit, loader.scratch.output)) return {};
    loader.tracking = card_loader::scratch_detail::pages(
        weights * static_cast<Size>(sizeof(card_loader::Buffer)));
    const auto peak = loader.peak();
    auto& shared = request.ranks.front();
    if (!peak || (weights && !loader.tracking) ||
        !add(shared.pinned, step_host) || !add(shared.pinned, peak->new_pins())) return {};
    shared.misc = rad::kHostMiscAllowance;
    shared.pageable = peak->new_pageable;
    if (checkpoint.tagged) shared.checkpoint_pin_bound = checkpoint.limit;
    else if (!add(shared.pinned, checkpoint.limit)) return {};
    return PagePrice{std::move(*plan), std::move(request), loader, peak->new_pageable};
}

}  // namespace pricing

template<class File, class Price>
[[nodiscard]] std::optional<PagePrice> price_pages(
        const rank_tiers::Rank& first, const rank_tiers::Rank& second, const File& file,
        const std::vector<std::int32_t>& ids, Size step_host, const Store& checkpoint, Price&& price) {
    return pricing::lines(first, second, [&] {
        return rank_tiers::inspect(first, second, file, rank_tiers::Phase::Plan);
    }, 0, ids, step_host, checkpoint, std::forward<Price>(price));
}

// Only the paired overload can form this request. It is already fully
// charged. RankHold must consume it with its own adjusted host policy.
class MappedPrice {
    friend class brl::brt::RankHold;
    PagePrice pages_;
    rank_ngram::Budget table_;
    rad::hb::Policy policy_;

    MappedPrice(PagePrice&& pages, rank_ngram::Budget table, rad::hb::Policy policy)
        : pages_(std::move(pages)), table_(table), policy_(policy) {}

    template<class File, class Price>
    friend std::optional<MappedPrice> price_pages(
        const rank_ngram::Rank&, const rank_ngram::Rank&, const File&, const rank_ngram::Pair&,
        rank_ngram::Main, const std::vector<std::int32_t>&, Size, const Store&, rad::hb::Policy, Price&&);
public:
    MappedPrice(const MappedPrice&) = delete;
    MappedPrice(MappedPrice&&) = default;
    const PagePrice& pages() const { return pages_; }
    const rank_ngram::Budget& table() const { return table_; }
    const rad::hb::Policy& policy() const { return policy_; }
};

template<class File, class Price>
[[nodiscard]] std::optional<MappedPrice> price_pages(
        const rank_ngram::Rank& first, const rank_ngram::Rank& second, const File& file,
        const rank_ngram::Pair& pair, rank_ngram::Main main,
        const std::vector<std::int32_t>& ids, Size step_host, const Store& checkpoint,
        rad::hb::Policy policy, Price&& price) {
    const auto table = pair.budget(file, main, first, second);
    if (!table) {
        RAD_ERR("W5 mapped table budget refused");
        return {};
    }
    auto pages = pricing::lines(first, second, [&] {
        return rank_tiers::inspect(first, second, file, rank_tiers::Phase::Plan, pair, main);
    }, table->loading, ids, step_host, checkpoint,
    [&](std::size_t i, const rank_tiers::Cost& cost, Size eog, RankNeed& n,
        card_loader::scratch_detail::Largest& outputs, Size& weights) {
        Size pins = cost.pinned_pool;
        return add(pins, table->arena[i]) && price(i, cost, pair, eog, n, outputs, weights) &&
               n.pinned >= pins;
    });
    if (!pages) {
        RAD_ERR("W5 tier inspection or loader estimate refused");
        return {};
    }
    const auto checked = rank_tiers::charge(pages->plan, pages->request, pages->sweep,
        pages->loader.mapped_work, policy, first, second, file, main);
    if (!checked || *checked != *table) {
        RAD_ERR("W5 mapped table charge did not reconcile");
        return {};
    }
    return MappedPrice(std::move(*pages), *checked, policy);
}

}  // namespace brl::brt::thread_budget
