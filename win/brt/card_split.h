/* W3 private, Windows start_card only. No allocation authority. */
#pragma once

#include "mem/vram_budget.h"

#include <atomic>
#include <cstdint>
#include <optional>

namespace brl::brt::detail {

// A failed split also consumes this process. Baseline-only callers retain
// their existing semantics. One latch in the engine, across caller threads.
class CardSplitProcess {
    enum class Use { Fresh, Baseline, Split };
    std::atomic<Use> use_{Use::Fresh};

public:
    bool enter(bool split) {
        Use expected = Use::Fresh;
        return use_.compare_exchange_strong(expected, split ? Use::Split : Use::Baseline) ||
               (!split && expected == Use::Baseline);
    }
};

inline bool card_split_controls(const rad::Config& c) {
    return c.tp == 1 && !c.process_per_card && c.placement == "expert_tiered" &&
           !c.deterministic && c.weights_disk_tier && c.weights_file_relayout &&
           c.draft_expert_placement == "auto" && !c.copyless_residents &&
           c.gpu_memory_mib > 0 && c.card_headroom_mib.empty() && !c.vram_claim &&
           !c.kv_reserve && c.host_pool_mib > 0 && c.expert_ram_mib > 0 &&
           !c.vram_weights_mib && !c.vram_kv_mib;
}

// A resident expert pool needs its free slots too. Without spill the
// measured floor may exceed the payload ceiling by exactly those slots.
// Never infer a missing amount from the available memory.
inline bool card_resident_ceiling(const rad::Config& c, rad::VramFacts& f,
                                  std::int64_t payload, std::int64_t spare) {
    if (c.tp != 1 || c.placement != "auto" || c.draft_expert_placement != "auto" ||
        c.host_pool_mib || c.weights_disk_tier || c.expert_ram_mib || c.weights_file_relayout ||
        f.unified || payload <= 0 || spare <= 0 || f.experts != payload ||
        f.expert_floor <= payload || f.expert_floor - payload != spare ||
        f.kv_ceiling <= 0 || f.kv_ceiling > INT64_MAX - f.expert_floor) return false;
    f.experts = f.expert_floor;
    return true;
}

struct CardSplit {
    std::int64_t weights_mib, weights, experts, stage, withheld;
};

// Input is the successful TP1 resolution from this same pass. No placement
// exists yet. Only the expert-funded ring with a fully funded KV ceiling is
// supported. There must be no opportunity to pay by taking bytes from KV.
[[nodiscard]] inline std::optional<CardSplit> card_split(
        const rad::Config& c, const rad::VramFacts& f, const rad::VramBudget& b,
        std::int64_t ceiling_mib) {
    using rad::kMiB;
    if (ceiling_mib <= 0 || ceiling_mib >= c.vram_weights_mib ||
        c.vram_weights_mib > INT64_MAX / kMiB || c.vram_kv_mib <= 0 ||
        c.vram_kv_mib > INT64_MAX / kMiB || !f.lends || f.unified || f.held_out ||
        f.expert_layer_max <= 0 || f.experts < f.expert_layer_max ||
        f.statics <= 0 || f.expert_floor < 0 || f.kv_one <= 0 || f.kv_ceiling <= 0 ||
        f.kv_one > c.vram_kv_mib * kMiB || f.kv_ceiling > c.vram_kv_mib * kMiB ||
        !b.lends || b.stage_per_rank || b.stage <= 0 || b.unusable ||
        b.kv != f.kv_ceiling || b.statics != f.statics || b.weights <= b.statics ||
        b.weights - b.statics != b.experts || b.experts > f.experts - b.stage ||
        1 + (b.weights - 1) / kMiB != c.vram_weights_mib) return std::nullopt;

    const auto hold = (c.vram_weights_mib - ceiling_mib) * kMiB;
    if (hold >= b.experts || b.experts - hold < f.expert_floor ||
        f.staging < 0 || hold > INT64_MAX - f.staging) return std::nullopt;

    // Price the withheld space as an additional fixed cost in a throwaway
    // trial only. The resolver sizes its two aligned buffers from the new
    // pre-ring off-card share. Never publish the trial staging or its report.
    auto trial = f;
    trial.staging += hold;
    rad::VramBudget next;
    if (rad::vram_budget_trial(c, {trial}, &next) != RAD_OK ||
        next.claimable != b.claimable - hold || next.headroom != b.headroom ||
        next.statics != b.statics || next.kv != b.kv || next.stage_per_rank ||
        next.stage < b.stage || next.experts <= 0 || next.experts < f.expert_floor ||
        next.weights <= next.statics || next.weights - next.statics != next.experts ||
        b.experts - hold - next.experts != next.stage - b.stage) return std::nullopt;
    const auto mib = 1 + (next.weights - 1) / kMiB;
    if (mib > ceiling_mib) return std::nullopt;
    return CardSplit{mib, next.weights, next.experts, next.stage, hold};
}

}  // namespace brl::brt::detail
