#pragma once

#include "mem/vram_budget.h"
#include "place/planner.h"

#include <algorithm>

namespace rad {

/* The placements the fit serves: expert_tiered, and auto (the default), which the planner resolves to
 * expert_tiered for a model with routed experts that does not fit the card whole (Planner::plan), the
 * only case the fit changes anything. A profile that names no placement is auto: issue #29's custom
 * profile, which 2026.12.14 left failing as 2026.12.13 did because only the literal "expert_tiered"
 * was taken here. When every unit fits, auto chooses all_vram instead. Explicit all_vram and
 * layer_offload keep their own behaviour. */
inline bool fit_placement(const std::string& placement) {
    return placement == "expert_tiered" || placement == "auto";
}

template<class SizeCache>
int fit_busy_card(Config& cfg, VramFacts& facts, const WeightFootprint& weights,
                  int64_t others, bool disk_safe, SizeCache size_cache, std::string* notice,
                  bool* try_ram = nullptr, bool* vram_shortfall = nullptr) {
    if (try_ram) *try_ram = false;
    if (vram_shortfall) *vram_shortfall = false;
    notice->clear();
    if (others <= 0 || cfg.tp != 1 || cfg.vram_claim || cfg.kv_streams || facts.unified ||
        !fit_placement(cfg.placement) || cfg.draft_expert_placement != "auto" ||
        cfg.max_seqs <= 0 || cfg.max_ctx <= 0 || facts.kv_one <= 0 || facts.kv_ceiling <= 0 ||
        facts.capacity <= 0 || cfg.gpu_memory_mib > (facts.capacity >> 20) || !weights.routed) return RAD_OK;

    Config trial = cfg;
    VramFacts candidate = facts;
    VramBudget budget;
    bool sized = false;
    /* Planner::assign chooses all_vram when every aligned unit fits. Those units are fixed,
     * so Planner::finish charges no movable slab spares. Only the original payload ceiling
     * qualifies here. Keep any separately reserved ceiling and all tiered costs intact. */
    auto expert_need = [&]() {
        if (trial.placement == "auto" && !trial.weights_disk_tier && weights.experts > 0 &&
            candidate.experts == weights.experts && candidate.expert_floor > weights.experts &&
            candidate.expert_floor - weights.experts <= weights.expert_spare)
            return weights.experts;
        return candidate.expert_floor;
    };
    auto fits = [&](int64_t seqs, int64_t ctx) {
        sized = false;
        trial.max_seqs = seqs;
        trial.max_ctx = ctx;
        if (seqs == cfg.max_seqs && ctx == cfg.max_ctx) {
            candidate.kv_one = facts.kv_one;
            candidate.kv_ceiling = facts.kv_ceiling;
            candidate.kv_fixed = facts.kv_fixed;
        } else if (!size_cache(trial, candidate)) return false;
        sized = true;
        if (vram_budget_trial(trial, {candidate}, &budget) < 0) return false;
        return budget.statics >= candidate.statics && budget.experts >= expert_need() &&
               budget.kv >= std::min(candidate.kv_one, candidate.kv_ceiling);
    };
    if (fits(cfg.max_seqs, cfg.max_ctx)) return RAD_OK;

    const int64_t floor = std::min<int64_t>(16384, cfg.max_ctx);
    auto largest = [&](int64_t low, int64_t high, bool sequences) {
        while (low < high) {
            const int64_t mid = low + (high - low + 1) / 2;
            if (sequences ? fits(mid, cfg.max_ctx) : fits(1, mid)) low = mid;
            else high = mid - 1;
        }
        return sequences ? fits(low, cfg.max_ctx) : fits(1, low);
    };
    bool found = cfg.max_seqs > 1 && fits(1, cfg.max_ctx) && largest(1, cfg.max_seqs - 1, true);
    if (!found && fits(1, floor)) found = largest(floor, cfg.max_ctx, false);
    if (!found && disk_safe && !cfg.weights_disk_tier && !cfg.given.count("--weights-disk-tier") &&
        weights.experts_no_file < weights.experts) {
        const int64_t room = (cfg.host_pool_mib << 20) - file_stage_reserve(weights.layer_unit_max, true);
        if (room > 0) {
            candidate.expert_floor = expert_vram_floor_disk(weights, room);
            trial.weights_disk_tier = true;
            if (fits(1, floor)) found = largest(floor, cfg.max_ctx, false);
        }
    }
    if (!found) {
        if (!sized) return RAD_OK;
        const int64_t kv = std::min(candidate.kv_one, candidate.kv_ceiling);
        const int64_t experts = expert_need();
        const int64_t need = candidate.statics + experts + kv;
        if (need <= budget.claimable) {
            // A bad split need not be a capacity shortfall. Suppress the holder hint in that case.
            *notice = fmt("The VRAM split cannot serve 1 request with %lld tokens. "
                          "Experts get %s (need %s), KV cache gets %s (need %s). "
                          "Total claimable after fixed costs is %s.",
                          (long long)floor, humanb(budget.experts).c_str(), humanb(experts).c_str(),
                          humanb(budget.kv).c_str(), humanb(kv).c_str(), humanb(budget.claimable).c_str());
            return RAD_E_NOMEM;
        }
        if (vram_shortfall) *vram_shortfall = true;
        const int64_t available = std::max<int64_t>(budget.claimable, 0);
        *notice = fmt("Other programs use %s of VRAM. Even 1 request with %lld tokens needs %s "
                      "for weights and cache. The %s available falls short by %s. "
                      "Close GPU-heavy apps or browser tabs and retry.",
                      humanb(others).c_str(), (long long)floor, humanb(need).c_str(),
                      humanb(available).c_str(), humanb(need - available).c_str());
        return RAD_E_NOMEM;
    }
    const char* const slower = " Reading experts from the model file on disk can make responses much slower.";
    if (trial.max_seqs == cfg.max_seqs && trial.max_ctx == cfg.max_ctx)
        /* Only the disk tier changed (a profile already at 1 request): the limits are as asked, and
         * "1 x N instead of 1 x N" would say nothing. */
        *notice = fmt("Other programs use %s of VRAM. Serving %lld request%s at a time with %lld tokens "
                      "of context as configured.%s", humanb(others).c_str(),
                      (long long)trial.max_seqs, trial.max_seqs == 1 ? "" : "s", (long long)trial.max_ctx,
                      slower);
    else
        *notice = fmt("Other programs use %s of VRAM. Serving %lld request%s at a time with %lld tokens "
                      "of context instead of %lld x %lld.%s", humanb(others).c_str(),
                      (long long)trial.max_seqs, trial.max_seqs == 1 ? "" : "s", (long long)trial.max_ctx,
                      (long long)cfg.max_seqs, (long long)cfg.max_ctx,
                      trial.weights_disk_tier ? slower : "");
    // Only a file tier enabled by this fit. An explicit zero also opts out.
    if (try_ram) *try_ram = !cfg.weights_disk_tier && trial.weights_disk_tier &&
                            !cfg.expert_ram_mib && !cfg.given.count("--expert-ram-mib");
    cfg.max_seqs = trial.max_seqs;
    cfg.max_ctx = trial.max_ctx;
    cfg.weights_disk_tier = trial.weights_disk_tier;
    facts = candidate;
    return RAD_OK;
}

/* #28: the planner has charged file staging, slab padding and both layer buffers. Its disk
 * bytes are the exact packed size of the overflow, unlike a subtraction of pool budgets.
 * Record the source like the headroom derived from --gpu-memory-mib, so only this store can
 * be dropped if available memory changes during the load. */
inline constexpr char kFitRamSource[] = "derived from the busy-card fit";

inline bool fit_ram_store(const Config& cfg) {
    const auto source = cfg.given.find("--expert-ram-mib");
    return source != cfg.given.end() && source->second == kFitRamSource;
}

inline void fit_expert_ram(Config& cfg, Config& rank, Plan& plan) {
    if (plan.disk_bytes <= 0 || cfg.expert_ram_mib || cfg.given.count("--expert-ram-mib")) return;
    auto routed_file = [](const MoveUnit& unit) {
        return unit.tier == Tier::SSD && unit.access == RAD_ACCESS_CONDITIONAL && unit.layer >= 0;
    };
    for (const auto& unit : plan.units)
        if (routed_file(unit) && !unit.file_direct) return;
    cfg.given["--expert-ram-mib"] = kFitRamSource;
    cfg.expert_ram_mib = rank.expert_ram_mib = align_up(plan.disk_bytes, kMiB) / kMiB;
    // The entire file tier fits as one store. No hot-set selection or change of placement.
    for (auto& unit : plan.units)
        if (routed_file(unit)) unit.ram_held = true;
    plan.ram_budget = cfg.expert_ram_mib * kMiB;
    plan.ram_bytes = plan.disk_bytes;
    plan.ram_units = plan.disk_units;
    plan.disk_bytes = plan.disk_units = 0;
}

/* The file tier and its staging buffers stay in place. Before build_ram_store the only
 * difference is which source the stager will read, so a late refusal needs no replan. */
inline bool drop_fit_expert_ram(Config& cfg, Config& rank, Plan& plan, std::string& notice) {
    if (!fit_ram_store(cfg)) return false;
    notice += fmt(" Cannot reserve %s for experts in RAM with at least 6 GiB free."
                  " Reading them from disk instead.", humanb(plan.ram_bytes).c_str());
    cfg.given.erase("--expert-ram-mib");
    cfg.expert_ram_mib = rank.expert_ram_mib = 0;
    for (auto& unit : plan.units) unit.ram_held = false;
    plan.disk_bytes = plan.ram_bytes;
    plan.disk_units = plan.ram_units;
    plan.ram_budget = plan.ram_bytes = plan.ram_units = 0;
    return true;
}

}
