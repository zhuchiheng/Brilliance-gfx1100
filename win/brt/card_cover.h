/* card_cover.h -- private Windows TP1, after final placement, before any pool.
 * Sizing only. No native reads, admission, allocation permission or engine caller. */
#pragma once

#include "brt/brt.h"
#include "brt/card_extras.h"
#include "brt/card_loader.h"
#include "brt/card_spans.h"
#include "device/device.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

namespace brl::brt {

/* Borrow only during this pass. Use the successful planning props (before
 * hidden use), actual engine owner and verified native VMM configuration.
 * A failed granularity query is not evidence that VMM is disabled. */
struct CardCoverFacts {
    const CardPlanPass& pass;
    int owner = 0;
    const RadDeviceProps* props = nullptr;
    std::string bdf;
    std::optional<bool> vmm;
    std::int64_t granule = -1;
    bool native_verified = false;       // HIP native, selected device, stable allocation path
    bool allocations_complete = false; // all pending allocations identified, no sharing or discounts
    bool growth_bounded = false;        // enforce bounds or refuse before allocation, including misses
    bool job_isolated = false;          // limit covers this process, no hidden peers or outer limits
};

/* Upper inputs from the same initial container walk. Require checked offsets,
 * destinations, widths and staging, plus a separate concurrent scratch bound
 * excluding W2 and the region. Enforce each limit before use, including spill,
 * replacement and retained buffers. Use eight reads before segmentation
 * unless a smaller ceiling is proved and enforced. No cache credit. */
struct CardLoaderFacts {
    const CardPlanPass& pass;
    card_loader::Work work;
    bool walk_checked = false;
    bool scratch_checked = false;
    bool limits_enforced = false;
};

struct CardCovered {
    CardExtras extras;                 // original base, checkpoint and separate allocation limits
    card_spans::Layout layout;         // named slabs only, extras span always empty
    card_loader::Peak loader;
    std::int64_t device_margin;        // keep outside realizable bytes on the fresh room check
    rad::hb::Policy policy;            // minimum floor for the live call, retain any stricter policy
    Request request;
};

struct CardCoverResult {
    std::optional<CardCovered> candidate;
    std::string code, text;
};

namespace detail {

/* BatchBuilder::device_bytes, media_bytes and alloc_media (sched/batch.cpp).
 * The original probe knows the state-index widths. Recover its single batch
 * slab by removing the four raw media slabs, also present in host staging.
 * A bound host tier has its own two dispatches, outside batch staging. */
inline bool cover_batch(const CardPlacement& placed, card_spans::Layout& l) {
    const auto& pass = placed.pass;
    const auto& p = pass.program;
    for (const auto* cfg : {&pass.effective, &placed.rank_cfg}) {
        if (std::max<std::int64_t>(0, cfg->mm_max_patches) != p.ctx.max_enc_patches ||
            std::max<std::int64_t>(0, cfg->mm_audio_frames) != p.ctx.max_audio_frames) return false;
    }
    std::int64_t width = 0, aux = 0, patches = 0, pixels = 0, rows = 0;
    for (const auto* e : {&p.encoder, &p.audio_encoder}) {
        if (!e->modalities) continue;
        const bool audio = e == &p.audio_encoder;
        if (audio ? e->modalities != RAD_MM_AUDIO
                  : (e->modalities & ~std::uint32_t(RAD_MM_IMAGE | RAD_MM_VIDEO)) != 0) return false;
        std::int64_t elems;
        if (e->max_patches != (audio ? p.ctx.max_audio_frames : p.ctx.max_enc_patches) ||
            e->merge <= 0 || e->max_patches % e->merge || e->n_embd <= 0 ||
            e->n_aux < 0 || e->n_aux > RAD_ENCODER_MAX_AUX ||
            !extra_product(elems, {e->max_patches, e->patch_dim}) ||
            e->max_patches / e->merge > INT64_MAX / e->n_embd) return false;
        width = std::max(width, e->n_embd);
        aux = std::max(aux, e->n_aux);
        patches = std::max(patches, e->max_patches);
        pixels = std::max(pixels, elems);
        rows = std::max(rows, e->max_patches / e->merge);
    }
    if (pass.probe.prefix_mib != (pass.prefix ? CardPrefix::cap / rad::kMiB : 0)) return false;
    l.tier_stage = pass.prefix ? pass.prefix->stage_limit() : 0;
    l.tier_index = pass.prefix ? pass.prefix->index_limit() : 0;
    l.mm = l.pix = l.crd = l.cu = 0;
    if (patches && (!extra_product(l.mm, {pass.probe.tokens, width, 2, 1 + aux}) ||
                    !extra_product(l.pix, {pixels, 2}) || !extra_product(l.crd, {patches, 16}) ||
                    !extra_add(rows, 2) || !extra_product(l.cu, {rows, 4}))) return false;
    l.batch = pass.step_device;
    auto host = pass.staging;
    for (auto n : {l.mm, l.pix, l.crd, l.cu}) {
        if (n >= l.batch || n >= host) return false;
        l.batch -= n;
        host -= n;
    }
    return true;
}

/* One dispatch request per positive entry. Do not also append them to
 * Layout::extras. Missing optional tables and arena-backed rows cost zero. */
inline bool cover_supplemental(const CardExtras& x, card_spans::Layout& l) {
    l.weight_tables = l.route_rows = l.step_slots = l.eog = 0;
    for (const auto& d : x.device) {
        std::int64_t* dest;
        switch (d.kind) {
        case CardExtraKind::WeightTables: dest = &l.weight_tables; break;
        case CardExtraKind::RouteRows:    dest = &l.route_rows; break;
        case CardExtraKind::StepSlots:    dest = &l.step_slots; break;
        case CardExtraKind::Eog:          dest = &l.eog; break;
        default: return false;
        }
        if (*dest || d.bytes <= 0) return false;
        *dest = d.bytes;
    }
    return l.step_slots > 0 && l.eog > 0 && l.step_slots == x.pins.step_slots &&
           l.weight_tables == x.pins.weight_tables;
}

/* The resolver already deducted hidden use from free. Keep the other policy
 * terms separate from the room charged by size_for_open. A fresh capture
 * must independently account for hidden use and preserve these reserves. */
inline bool cover_native(const CardPlacement& placed, const CardCoverFacts& c, std::int64_t& margin) {
    const auto& p = placed.pass;
    const auto& v = placed.facts;
    const auto& cfg = p.effective;
    if (!c.native_verified || !c.props || c.owner <= 0 || c.bdf != p.card.bdf || !c.vmm.has_value() ||
        (*c.vmm ? c.granule <= 0 : c.granule != 0)) return false;
    const auto& d = *c.props;
    const bool lends = *c.vmm && !cfg.deterministic &&
                       (cfg.placement == "auto" || cfg.placement == "expert_tiered");
    if (d.device_id != p.device || d.unified || d.is_host_backend || d.n_cu <= 0 ||
        d.vram_bytes != v.capacity || d.vram_free < 0 || d.vram_free > v.capacity ||
        !p.card.others_known || p.card.others < 0 || v.others_hidden < 0 ||
        (v.others_hidden && v.others_hidden != p.card.others) ||
        v.others_hidden > d.vram_free || v.free != d.vram_free - v.others_hidden ||
        v.lends != lends || v.n_queues != 2 + (p.program.scratch_regions > 1) ||
        v.queue_bytes < 0 || v.queue_bytes > INT64_MAX / v.n_queues ||
        v.queue_scratch != rad_dev_resident_scratch_bytes(&d)) return false;
    const auto named = cfg.card_headroom_mib.find(p.device);
    if (cfg.gpu_headroom_mib < 0 || cfg.gpu_memory_mib < 0 ||
        (named != cfg.card_headroom_mib.end() && named->second < 0) ||
        (cfg.gpu_memory_mib && cfg.gpu_headroom_mib != v.capacity / rad::kMiB - cfg.gpu_memory_mib))
        return false;
    const auto head = rad::vram_budget_headroom_mib(cfg, 0);
    if (head > INT64_MAX / rad::kMiB || head != rad::vram_budget_headroom_mib(placed.rank_cfg, 0))
        return false;
    margin = 16 * rad::kMiB;   // mem/vram_budget.cpp kDriverDrift
    return extra_add(margin, head * rad::kMiB) && extra_add(margin, v.n_queues * v.queue_bytes) &&
           extra_add(margin, v.queue_scratch);
}

struct CardReplan {
    std::int64_t minimum_free;     // after hidden use, before the policy margin
    std::int64_t shortfall;
    std::int64_t max_weights_mib;  // zero if no positive pool can fit with the other slabs fixed
};

/* Refusal diagnostic only. Even an incomplete named sum can prove a deficit.
 * A missing result proves nothing. Never edit a placed pool in response: the
 * ring, tier assignments and host obligations depend on the new split. */
[[nodiscard]] inline std::optional<CardReplan> cover_replan(
        std::int64_t planning_free, std::int64_t margin, std::int64_t named_room,
        std::int64_t weights, std::int64_t granule) {
    namespace spans = card_spans::detail;
    auto need = margin;
    if (planning_free < 0 || margin <= 0 || named_room <= 0 || named_room % spans::kRoomUnit ||
        weights <= 0 || weights % rad::kMiB ||
        (granule && (granule < spans::kPoolAlign || spans::kChunk % granule)) ||
        !extra_add(need, named_room) || need <= planning_free) return std::nullopt;
    card_spans::Span current;
    if (!spans::add_dispatch(current, weights, granule) || current.room >= named_room)
        return std::nullopt;

    // Invert the same monotone per-request room rule, including the sub-page
    // ordinary path below kPageMin even when the VMM granule is much larger.
    const auto fixed = need - current.room;
    std::int64_t lo = 0, hi = weights / rad::kMiB;  // current pool already fails
    while (hi - lo > 1) {
        const auto mid = lo + (hi - lo) / 2;
        card_spans::Span trial;
        if (!spans::add_dispatch(trial, mid * rad::kMiB, granule)) return std::nullopt;
        if (trial.room <= planning_free - fixed) lo = mid;
        else hi = mid;
    }
    return CardReplan{need, need - planning_free, lo};
}

}  // namespace detail

[[nodiscard]] inline CardCoverResult card_cover(const CardPlacement& placed, const CardFinalReading& final,
                                                const CardExtraFacts& extra, const CardCoverFacts& facts,
                                                const CardLoaderFacts& load) {
    auto refuse = [](std::string code, std::string text) -> CardCoverResult {
        return {std::nullopt, std::move(code), std::move(text)};
    };
    const auto& p = placed.pass;
    if (&p != &final.pass || &p != &extra.pass || &p != &facts.pass || &p != &load.pass)
        return refuse("bad-view", "all observations must belong to this planning attempt");
    if (!facts.allocations_complete || !facts.growth_bounded || !facts.job_isolated)
        return refuse("incomplete-coverage", "need complete allocation bounds, enforced growth and job isolation");
    for (const auto* cfg : {&p.requested, &p.effective, &placed.rank_cfg}) {
        if (!cfg->weight_sidecar.empty() || !cfg->draft_model.empty() || cfg->copyless_residents ||
            cfg->kv_host_tokens || !cfg->prefix_cache_save.empty() || cfg->debug_graph)
            return refuse("unsupported", "need one container without additional sources or unbound tiers");
    }
    if (!load.walk_checked || !load.scratch_checked || !load.limits_enforced)
        return refuse("incomplete-loader", "need checked loader geometry, scratch and enforcement");
    const auto& work = load.work;
    const auto peak = card_loader::peak(work);
    // This path excludes sidecars and checkpoint sources. Each staged
    // device weight must belong to the main sweep and have a real handle.
    if (!peak || (!work.reads && work.device_stages) ||
        static_cast<std::uint64_t>(work.device_stages) >= p.program.weights.size())
        return refuse("invalid-loader", "invalid or overflowing cold container peak");

    auto sized = card_extras(placed, final, extra);
    if (!sized.sizes) return refuse(std::move(sized.code), std::move(sized.text));
    const auto& x = *sized.sizes;
    std::int64_t margin;
    if (!detail::cover_native(placed, facts, margin))
        return refuse("invalid-native", "missing or inconsistent device, backing or resolver evidence");

    card_spans::Layout l;
    const auto& cfg = placed.rank_cfg;
    l.tp = cfg.tp;
    l.owner = facts.owner;
    l.bus = p.selected_bus;
    l.path = *facts.vmm ? card_spans::Path::Either : card_spans::Path::Ordinary;
    l.granule = facts.granule;
    if (!detail::extra_product(l.weights, {cfg.vram_weights_mib, rad::kMiB}) ||
        !detail::extra_product(l.kv, {cfg.vram_kv_mib, rad::kMiB}))
        return refuse("overflow", "unrepresentable pool budget");
    l.kv_reserve = cfg.kv_reserve;   // no flex, entire range covered
    l.arena = rad::arena_plan_bytes(p.program, nullptr, nullptr);
    l.staging = placed.facts.staging;
    l.prefetch = placed.facts.prefetch;
    if (!detail::cover_batch(placed, l) || !detail::cover_supplemental(x, l))
        return refuse("invalid-layout", "inconsistent batch, media or supplemental allocations");
    l.complete = facts.allocations_complete;
    l.growth_bounded = facts.growth_bounded;
    Request request;
    request.what = "private TP1 load";
    request.ranks.push_back(x.base.ordinary_and_bound);
    const auto spans = card_spans::size_for_open(request, l, PoolBacking::Unknown);
    if (spans.status != card_spans::Status::Ok || !spans.covered_rank)
        return refuse("invalid-spans", "unsupported or inconsistent device spans or arithmetic overflow");
    l.kv_extent_limit = spans.kv.physical;   // no unbacked tail or caller-provided byte ceiling
    auto& n = request.ranks.front();
    n = *spans.covered_rank;
    if (p.prefix) {
        // The ordinary fallback counts raw requests. Retain each tier slab's
        // rounding as well, without spending the other dispatches' job room.
        const auto limit = p.prefix->device_limit();
        if (l.tier_stage > limit || l.tier_index > limit - l.tier_stage ||
            !detail::extra_add(n.vram_pools, limit - l.tier_stage - l.tier_index) ||
            n.vram_pools > n.vram_committed)
            return refuse("invalid-spans", "missing device room for the rounded prefix transfers");
    }
    if (margin > placed.facts.free || n.vram_committed > placed.facts.free - margin) {
        std::string why = "rounded device room exceeds the remaining planning budget";
        if (const auto gap = detail::cover_replan(placed.facts.free, margin, n.vram_committed,
                                                  l.weights, l.granule)) {
            why += ". Need at least " + std::to_string(gap->minimum_free) + " free bytes after hidden use, short by " +
                   std::to_string(gap->shortfall) + " bytes.";
            if (p.plan.strategy == rad::Strategy::ExpertTiered) {
                if (gap->max_weights_mib)
                    why += " With other slabs fixed, a new placement allows at most " +
                           std::to_string(gap->max_weights_mib) + " MiB of weights. Recompute all tiers and bounds.";
                else
                    why += " No positive weights pool fits with other slabs fixed.";
            }
        }
        return refuse("insufficient-vram", std::move(why));
    }

    rad::hb::Policy policy;
    for (auto mib : {p.requested.host_headroom_mib, p.effective.host_headroom_mib, cfg.host_headroom_mib}) {
        if (mib < 0 || mib > kPolicyCeiling / rad::kMiB) return refuse("invalid-floor", "invalid host headroom");
        policy.floor = std::max(policy.floor, mib * rad::kMiB);
    }
    if (!detail::extra_add(n.pinned, x.additional_pins) || !detail::extra_add(n.pinned, peak->new_pins()) ||
        !detail::extra_add(n.pageable, peak->new_pageable))
        return refuse("overflow", "pending pins or pageable bytes exceed int64");
    std::int64_t host = 0;
    for (auto bytes : {n.pinned, n.checkpoint_pin_bound, n.pageable, n.misc})
        if (!detail::extra_add(host, bytes)) return refuse("overflow", "host obligations exceed int64");
    if (host > INT64_MAX - policy.floor || host > INT64_MAX - n.vram_pools)
        return refuse("overflow", "host requirement or possible private job commitment exceeds int64");
    std::string why;
    if (incomplete_request(request, &why)) return refuse("incomplete-request", std::move(why));
    request.private_card_commit = true;
    return {CardCovered{std::move(*sized.sizes), l, *peak, margin, policy, std::move(request)}, {}, {}};
}

}  // namespace brl::brt
