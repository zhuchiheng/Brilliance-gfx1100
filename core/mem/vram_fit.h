#pragma once

#include "mem/vram_budget.h"
#include "place/planner.h"

#include <algorithm>

namespace rad {

template<class SizeCache>
int fit_busy_card(Config& cfg, VramFacts& facts, const WeightFootprint& weights,
                  int64_t others, bool disk_safe, SizeCache size_cache, std::string* notice) {
    notice->clear();
    if (others <= 0 || cfg.tp != 1 || cfg.vram_claim || cfg.kv_streams || facts.unified ||
        cfg.placement != "expert_tiered" || cfg.draft_expert_placement != "auto" ||
        cfg.max_seqs <= 0 || cfg.max_ctx <= 0 || facts.kv_one <= 0 || facts.kv_ceiling <= 0 ||
        facts.capacity <= 0 || cfg.gpu_memory_mib > (facts.capacity >> 20) || !weights.routed) return RAD_OK;

    Config trial = cfg;
    VramFacts candidate = facts;
    VramBudget budget;
    bool sized = false;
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
        return budget.experts >= candidate.expert_floor &&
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
        const int64_t need = candidate.statics + candidate.expert_floor +
                             std::min(candidate.kv_one, candidate.kv_ceiling);
        *notice = fmt("Other programs use %s of VRAM. Even 1 request with %lld tokens needs %s "
                      "for weights and cache; %s available. Close GPU-heavy apps or browser tabs and retry.",
                      humanb(others).c_str(), (long long)floor, humanb(need).c_str(),
                      humanb(std::max<int64_t>(budget.claimable, 0)).c_str());
        return RAD_E_NOMEM;
    }
    *notice = fmt("Other programs use %s of VRAM. Serving %lld request%s at a time with %lld tokens "
                  "of context instead of %lld x %lld.%s", humanb(others).c_str(),
                  (long long)trial.max_seqs, trial.max_seqs == 1 ? "" : "s", (long long)trial.max_ctx,
                  (long long)cfg.max_seqs, (long long)cfg.max_ctx,
                  trial.weights_disk_tier ? " Reading experts from the model file on disk can make responses much slower." : "");
    cfg.max_seqs = trial.max_seqs;
    cfg.max_ctx = trial.max_ctx;
    cfg.weights_disk_tier = trial.weights_disk_tier;
    facts = candidate;
    return RAD_OK;
}

}
