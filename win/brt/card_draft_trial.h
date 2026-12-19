/* Private W3 TP1 trial. The caller owns an isolated stream of independent
 * completions. An unlabelled prompt alone cannot prove independence. */
#pragma once
#include "sched/scheduler.h"
#include <string_view>

namespace brl::brt {

inline bool arm_card_draft_trial(rad::Scheduler& scheduler, std::string_view profile) {
    if (profile != "qwen4-35b-1card-df2" && profile != "qwen4-35b-1card-16g" &&
        profile != "inkling2-mini-iqr-v4-1card") return false;
    scheduler.set_draft_reset_filter_for_test([](const rad::Request& r) noexcept {
        return r.sp.greedy() && r.may_speculate && r.session_label.empty() &&
               !r.history_end && !r.checkpoint_at && r.output.empty() && !r.n_computed &&
               !r.n_cached && !r.n_draft && !r.media && !r.embed && !r.score &&
               !r.token_scores && !r.parcel_in && !r.parcel_out && r.plugin_words.empty();
    });
    return true;
}

}  /* namespace brl::brt */
