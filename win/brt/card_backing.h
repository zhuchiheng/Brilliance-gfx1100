// One isolated TP1 process, after the initial load and before request workers.
// Hold all remaining room (including job and address reservations) through drain.
// Checkpoint bytes have an independent receipt. Never charge pre-grant pins twice.
#pragma once
#include "brt/card_session.h"
#include <array>

namespace brl::brt {
class CardBacking {
    struct Row {
        Kind kind;
        const char* event;
        const char* release;
        std::int64_t live = 0;
    };
    std::array<Row, 4> rows_{{
        {Kind::VramCommitted, "device-ordinary", "device-ordinary-free"},
        {Kind::VramCommitted, "device-virtual", "device-virtual-free"},
        {Kind::Pinned, "engine-pins", "engine-pins-free"},
        {Kind::VramPools, "ordinary-job", "ordinary-job-free"},
    }};
    CardSession::Grant grant_{};
    unsigned posted_ = 0, freed_ = 0;
public:
    CardBacking() = default;
    CardBacking(const CardBacking&) = delete;
    CardBacking& operator=(const CardBacking&) = delete;
    unsigned posted() const { return posted_; }
    unsigned freed() const { return freed_; }
    // Partial acceptance keeps each recorded row until physical cleanup.
    [[nodiscard]] bool post(CardSession& owner, CardSession::Grant grant,
                            std::int64_t ordinary, std::int64_t virtual_bytes,
                            std::int64_t total_pins, std::int64_t declaration,
                            std::int64_t checkpoint, bool private_job = false) {
        if (grant_.id || !owner.accepting(grant) || ordinary <= 0 || virtual_bytes < 0 ||
            declaration < 0 || checkpoint < 0 || total_pins < declaration ||
            total_pins - declaration < checkpoint) return false;
        grant_ = grant;
        const std::array amounts{ordinary, virtual_bytes, total_pins - declaration - checkpoint, private_job ? ordinary : 0};
        for (std::size_t i = 0; i < amounts.size(); ++i) {
            if (!amounts[i]) continue;
            auto& row = rows_[i];
            if (!owner.realize(grant, row.kind, amounts[i], row.event)) return false;
            row.live = amounts[i];
            ++posted_;
        }
        return true;
    }
    [[nodiscard]] bool release(CardSession& owner, CardSession::Grant grant, CardSession::Completion done) {
        if (!done.drained || !done.freed || grant != grant_ || freed_ == posted_) return false;
        for (auto& row : rows_) {
            if (!row.live) continue;
            if (!owner.unback(grant, row.kind, row.live, row.release)) return false;
            row.live = 0;
            ++freed_;
        }
        return true;
    }
};
}  // namespace brl::brt
