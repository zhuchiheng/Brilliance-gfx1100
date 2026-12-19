/* Private W5. One nonmoving receipt per Mover, owned beside the main guard.
 * Bind/init and close are exclusive. During use only refusal can change,
 * including when another rank poisons the same container. Read results after
 * all users have joined and the Mover has been destroyed. */
#pragma once

#include "brt/card_file.h"
#include <atomic>
#include <cstdint>

namespace brl::brt::rank_mover {

template<class Guard>
class Receipt final {
    using Handle = typename Guard::Handle;
    enum class Phase { Fresh, Bound, Opening, Open, Ready, Ended };
    Guard& guard_;
    const int rank_;
    Phase phase_ = Phase::Fresh;
    Handle handle_{};
    std::int64_t bytes_ = -1;
    std::atomic<bool> failed_{false};
    bool released_ = false, no_open_ = false, accepted_ = false;

    bool matches(Handle h, bool direct, std::int64_t cached, std::int64_t live) noexcept {
        if (failed_ || !direct || !h || h != handle_ || bytes_ <= 0 ||
            cached != bytes_ || live != cached || !guard_.check(card_file::Reader::Mover, h) ||
            !guard_.check_size(cached)) return refuse();
        return !failed_;
    }

public:
    Receipt(Guard& guard, int rank) noexcept : guard_(guard), rank_(rank) {}
    bool refuse() noexcept {
        failed_ = true;
        return guard_.refuse();
    }
    [[nodiscard]] bool bind() noexcept {
        if (phase_ != Phase::Fresh || failed_ || !guard_.stable()) return refuse();
        phase_ = Phase::Bound;
        return true;
    }
    [[nodiscard]] bool start(int rank, int world) noexcept {
        if (phase_ != Phase::Bound || failed_ || rank != rank_ || rank < 0 ||
            rank >= world || world != 2 || !guard_.stable()) return refuse();
        phase_ = Phase::Opening;
        return true;
    }
    [[nodiscard]] bool opening() const noexcept { return phase_ == Phase::Opening && !failed_; }

    // Record possession even on a rejected open. Cleanup still owes a close.
    [[nodiscard]] bool opened(Handle h, bool direct, std::int64_t bytes) noexcept {
        if (!opening() || !h) return refuse();
        handle_ = h;
        bytes_ = bytes;
        phase_ = Phase::Open;
        return matches(h, direct, bytes, bytes);
    }
    [[nodiscard]] bool handoff(Handle h, bool direct, std::int64_t cached,
                               std::int64_t live) noexcept {
        if (phase_ != Phase::Open) return refuse();
        if (!matches(h, direct, cached, live)) return false;
        phase_ = Phase::Ready;
        return true;
    }
    [[nodiscard]] bool check(Handle h, bool direct, std::int64_t cached,
                             std::int64_t live) noexcept {
        if (phase_ != Phase::Ready) return refuse();
        return matches(h, direct, cached, live);
    }

    // Final identity failure cannot short-circuit the real close. A partial
    // startup can discharge its handle without ever completing the handoff.
    template<class Close>
    void end(Handle actual, bool direct, std::int64_t cached, std::int64_t live,
             Close close) noexcept {
        if (phase_ == Phase::Ended) return;
        accepted_ = phase_ == Phase::Ready;
        phase_ = Phase::Ended;
        if (!actual && !handle_) {
            no_open_ = true;
            return;
        }
        (void)matches(actual, direct, cached, live);
        const bool closed = close();
        released_ = actual && actual == handle_ && closed;
        if (!released_) refuse();
    }
    bool ended() const noexcept { return phase_ == Phase::Ended; }
    bool no_open() const noexcept { return no_open_; }
    bool released() const noexcept { return released_; }
    bool complete() const noexcept { return released_ && accepted_ && !failed_; }
};

}  // namespace brl::brt::rank_mover

#if defined(_WIN32)
#include "brt/card_file_win32.h"
namespace rad { class FileTier; class Mover; }

namespace brl::brt {
// Only the real owner and the Mover's private FileTier can publish evidence.
class RankMoverFile final {
    friend class rad::FileTier;
    friend class rad::Mover;
    rank_mover::Receipt<card_file::WindowsOwner> receipt_;
public:
    RankMoverFile(card_file::WindowsOwner& guard, int rank) noexcept : receipt_(guard, rank) {}
    bool no_open() const noexcept { return receipt_.no_open(); }
    bool released() const noexcept { return receipt_.released(); }
    bool complete() const noexcept { return receipt_.complete(); }
};
}  // namespace brl::brt
#endif
