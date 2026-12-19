/* card_spans.h -- private Windows TP1 sizing, before the first pool allocation.
 * Pure arithmetic over one opening's immutable facts. No device reads or request edits.
 * Each bound applies to a different limit. Actual backing and VA need allocation
 * receipts. Actual private commit needs a live reading. */
#pragma once

#include "brt/ledger.h"

#include <cstdint>
#include <initializer_list>
#include <optional>
#include <span>

namespace brl::brt::card_spans {

using Bytes = std::int64_t;

/* HIP native only. Ordinary requires VMM off throughout. Elastic requires successful
 * VMem reservation for KV or refusal. Either covers a whole ordinary KV allocation too.
 * In both VMM modes ordinary dispatch can fall back to hipMalloc (dispatch.cpp:910-912). */
enum class Path { Unknown, Ordinary, Elastic, Either };
enum class Origin { Unknown, Dispatch, Native };

struct Extra {
    Origin origin = Origin::Unknown;
    Bytes bytes = -1;   // one additional allocation, never a pool carve or an aggregate
};

struct Layout {
    int tp = -1, owner = 0;
    int bus = -1;   // verified PCI bus, not device ordinal
    Path path = Path::Unknown;
    Bytes granule = -1;   // 0 only for positively disabled VMM
    Bytes weights = -1, kv = -1, kv_reserve = -1;
    // Required if KV can map more than this grant backs. Enforced ceiling in bytes
    // on the union of live granules, including the initial carve and partial grows.
    Bytes kv_extent_limit = -1;
    Bytes arena = -1;     // final arena_plan_bytes, including scratch and any prefill ring
    Bytes staging = -1, prefetch = -1;   // original VramFacts for this same fit

    // Raw device requests. Zero all four media slabs or both tier slabs when absent.
    Bytes batch = -1, mm = -1, pix = -1, crd = -1, cu = -1;
    Bytes tier_stage = -1, tier_index = -1;

    // Outside W2. Zero tables when absent, including routing rows already in the arena.
    Bytes weight_tables = -1, route_rows = -1, step_slots = -1, eog = -1;
    std::span<const Extra> extras{};
    bool complete = false;   // supported TP1, all distinct pending allocations represented
    // No additional allocation or mapping outside these bounds without a new grant.
    bool growth_bounded = false;
};

struct Span {
    Bytes physical = 0;   // maximum backing, including page padding
    Bytes va = 0;         // logical VMM spans, including any unbacked KV tail
    Bytes raw_va = 0;     // upper bound including HIP aligned retry (hipnative.cpp:2535-2572)
    Bytes ordinary = 0;   // possible hipMalloc requests at original sizes
    Bytes room = 0;       // committed VRAM to hold, rounded per allocation by card_has_room
};

enum class Status { Invalid, Unsupported, Unbounded, Inconsistent, Overflow, Ok };

struct Result {
    Status status = Status::Invalid;
    Span weights{}, kv{}, arena{}, staging{}, supplemental{}, total{};
    // For admission replace the base rank with *covered_rank. Only present on success.
    // physical_hold and physical_delta describe backing with W2 tier slack. They
    // exclude other room padding and cannot be used for vram_committed.
    Bytes physical_included = 0, job_included = 0;
    Bytes physical_hold = 0, job_hold = 0;   // VA hold is total.raw_va (W2 has none)
    Bytes physical_delta = 0, job_delta = 0;
    Bytes room_delta = 0;   // total.room less the original W2 committed amount
    std::optional<RankNeed> covered_rank{};
};

namespace detail {

// core/device/device.h kPageMin, abi/rad_format.h, core/device/paging.cpp kChunk.
inline constexpr Bytes kPageMin = 2LL << 20;
inline constexpr Bytes kPoolAlign = 2LL << 20;
inline constexpr Bytes kRoomUnit = 2LL << 20;   // hipnative.cpp card_has_room
static_assert(kRoomUnit == kPoolAlign);        // each tier slab's W2 padding is already covered
inline constexpr Bytes kUnit = 4096;
inline constexpr Bytes kChunk = 64LL << 20;

inline bool add(Bytes& dst, Bytes n) noexcept {
    if (n < 0 || dst > INT64_MAX - n) return false;
    dst += n;
    return true;
}

inline bool merge(Span& dst, const Span& s) noexcept {
    return add(dst.physical, s.physical) && add(dst.va, s.va) &&
           add(dst.raw_va, s.raw_va) && add(dst.ordinary, s.ordinary) && add(dst.room, s.room);
}

// Match rad_internal.h align_up, rejecting even an overflowing intermediate n + g.
inline bool round_up(Bytes n, Bytes g, Bytes& out) noexcept {
    if (n < 0 || g <= 0 || n > INT64_MAX - g) return false;
    out = (n + g - 1) / g * g;
    return true;
}

// Each engine-owned RAD_MEM_DEVICE request crosses the threshold independently.
// page_alloc backs its entire span in chunks. HIP native has no host shadow.
inline bool add_dispatch(Span& dst, Bytes n, Bytes g) noexcept {
    Span s{n, 0, 0, n};
    if (g > 0 && n >= kPageMin) {
        if (!round_up(n, g, s.va) || s.va > INT64_MAX - kChunk) return false;
        s.physical = s.raw_va = s.va;
        if (!add(s.raw_va, g)) return false;
    }
    // Every supported granule divides 64 MiB and is at least 2 MiB. Thus each
    // chunk is room-aligned and paging already covers the rounded fallback.
    return round_up(s.physical, kRoomUnit, s.room) && merge(dst, s);
}

}  // namespace detail

/* 'base' is the unextended W2 request. The caller still owns validation of host facts,
 * fit, backing enforcement and fresh capacity with all margins. Use the same conservative
 * policy on every overlapping capture (ledger.cpp:622-629). */
[[nodiscard]] inline Result size_for_open(const Request& base, const Layout& in, PoolBacking policy) noexcept {
    using namespace detail;
    if (base.ranks.size() != 1 || in.tp != 1 || in.owner <= 0 || in.bus < 0 || in.bus > 255 || !in.complete)
        return {Status::Invalid};
    const RankNeed& rank = base.ranks.front();
    if (rank.rank != 0 || rank.card != in.bus || !rank.vram_committed_known || !rank.vram_pools_known ||
        rank.vram_reserved != 0 || rank.vram_committed <= 0 || rank.vram_pools <= 0)
        return {Status::Invalid};
    if (!in.growth_bounded) return {Status::Unbounded};
    const Bytes g = in.granule;
    if (policy != PoolBacking::Unknown && !(policy == PoolBacking::HipMalloc && in.path == Path::Ordinary))
        return {Status::Unsupported};
    if (in.path == Path::Ordinary) {
        if (g != 0) return {Status::Invalid};
    } else if ((in.path != Path::Elastic && in.path != Path::Either) || g < kPoolAlign || kChunk % g != 0) {
        return {Status::Unsupported};
    }
    constexpr Bytes mib = 1LL << 20;
    if (in.weights <= 0 || in.kv <= 0 || in.weights % mib || in.kv % mib || in.kv_reserve < 0 ||
        in.arena <= 0 || in.arena % kUnit || in.batch <= 0 || in.staging <= 0 || in.prefetch < 0 ||
        in.weight_tables < 0 || in.weight_tables % 64 || in.route_rows < 0 || in.route_rows % 4 ||
        in.step_slots <= 0 || in.step_slots % 4 || in.eog <= 0 || in.eog % 4)
        return {Status::Invalid};
    // HIP native has no expert prefetch or uncached ring (hipnative.cpp:3024-3032).
    if (in.prefetch != 0) return {Status::Unsupported};

    Result r;
    r.job_included = in.weights;
    if (!add(r.job_included, in.kv)) return {Status::Overflow};
    r.physical_included = r.job_included;
    if (!add(r.physical_included, in.arena) || !add(r.physical_included, in.staging))
        return {Status::Overflow};
    if (r.job_included != rank.vram_pools || r.physical_included != rank.vram_committed)
        return {Status::Inconsistent};

    if (!add_dispatch(r.weights, in.weights, g) || !add_dispatch(r.arena, in.arena, g))
        return {Status::Overflow};
    // Pools::configure passes the larger size even to Pool::init_elastic's non-VMM path.
    const Bytes range = in.kv > in.kv_reserve ? in.kv : in.kv_reserve;
    if (in.path == Path::Ordinary) {
        if (!add_dispatch(r.kv, range, 0)) return {Status::Overflow};
    } else {
        if (!round_up(range, g, r.kv.va) || !round_up(in.kv, g, r.kv.physical))
            return {Status::Overflow};
        r.kv.room = r.kv.physical;   // only committed granules, never the unbacked tail
        r.kv.raw_va = r.kv.va;
        if (!add(r.kv.raw_va, kPoolAlign)) return {Status::Overflow};
        if (in.path == Path::Either) {
            // Mutually exclusive paths. The whole range may itself go through dispatch.
            Span fallback;
            if (!add_dispatch(fallback, range, g)) return {Status::Overflow};
            if (fallback.physical > r.kv.physical) r.kv.physical = fallback.physical;
            if (fallback.room > r.kv.room) r.kv.room = fallback.room;
            if (fallback.raw_va > r.kv.raw_va) r.kv.raw_va = fallback.raw_va;
            r.kv.ordinary = range;
        }
        // KVManager::flex_span backs per-layer stripes. A token limit alone does
        // not bound the padding on those disjoint commits (mem/kv.cpp:1046-1063).
        if (r.kv.va > r.kv.physical) {
            if (in.kv_extent_limit <= 0) return {Status::Unbounded};
            if (in.kv_extent_limit % g || in.kv_extent_limit > r.kv.physical)
                return {Status::Inconsistent};
        }
    }

    // BatchBuilder::device_bytes sums raw sizes. TierExec::device_bytes already
    // rounds its two buffers separately to RAD_ALIGN_POOL, even without VMM.
    if (in.mm % 2 || in.pix % 2 || in.crd % 16 || in.cu % 4 || in.tier_index % 4)
        return {Status::Invalid};
    Bytes staged = in.batch, tier_slack = 0;
    if (!add_dispatch(r.staging, in.batch, g)) return {Status::Overflow};
    for (Bytes n : {in.mm, in.pix, in.crd, in.cu}) {
        if (n < 0 || (n == 0) != (in.mm == 0)) return {Status::Invalid};
        if (!add(staged, n) || !add_dispatch(r.staging, n, g)) return {Status::Overflow};
    }
    for (Bytes n : {in.tier_stage, in.tier_index}) {
        if (n < 0 || (n == 0) != (in.tier_stage == 0)) return {Status::Invalid};
        Bytes included = 0;
        Span slab;
        if (!round_up(n, kPoolAlign, included) || !add(staged, included) || !add_dispatch(slab, n, g) ||
            !merge(r.staging, slab)) return {Status::Overflow};
        if (included > slab.physical && !add(tier_slack, included - slab.physical))
            return {Status::Overflow};
    }
    if (staged != in.staging) return {Status::Inconsistent};

    for (Bytes n : {in.weight_tables, in.route_rows, in.step_slots, in.eog})
        if (!add_dispatch(r.supplemental, n, g)) return {Status::Overflow};
    for (const Extra& e : in.extras) {
        if (e.bytes <= 0) return {Status::Invalid};
        if (e.origin != Origin::Dispatch && e.origin != Origin::Native) return {Status::Unsupported};
        if (!add_dispatch(r.supplemental, e.bytes, e.origin == Origin::Dispatch ? g : 0))
            return {Status::Overflow};
    }
    for (const Span* part : {&r.weights, &r.kv, &r.arena, &r.staging, &r.supplemental})
        if (!merge(r.total, *part)) return {Status::Overflow};

    // Tier slack belongs in the backing comparison only. Each slab's room
    // already covers its own W2 allowance, even when paging is disabled.
    r.physical_hold = r.total.physical;
    r.job_hold = r.total.ordinary;
    if (!add(r.physical_hold, tier_slack) || (in.path == Path::Elastic && !add(r.job_hold, in.kv)) ||
        r.total.room > INT64_MAX - r.total.raw_va) return {Status::Overflow};
    if (r.total.room < r.physical_hold || r.physical_hold < r.physical_included ||
        r.job_hold < r.job_included || r.job_hold > r.physical_hold)
        return {Status::Inconsistent};
    r.physical_delta = r.physical_hold - r.physical_included;
    r.job_delta = r.job_hold - r.job_included;
    r.room_delta = r.total.room - r.physical_included;
    r.covered_rank = rank;
    r.covered_rank->vram_committed = r.total.room;
    r.covered_rank->vram_pools = r.job_hold;
    r.covered_rank->vram_reserved = r.total.raw_va;
    r.status = Status::Ok;
    return r;
}

}  // namespace brl::brt::card_spans
