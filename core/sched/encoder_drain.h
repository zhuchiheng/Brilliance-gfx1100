/* Windows encoder transfers. One pass uses the local rank streams in order.
 * A failed fence cannot excuse skipping a later reader of the same storage. */
#pragma once

#include <cstddef>
#include <exception>
#include <type_traits>

namespace rad {

template<class Sync>
bool sync_encoder_streams(std::size_t count, const Sync& sync) noexcept {
    bool ok = true;
    for (std::size_t r = 0; r < count; ++r) {
        try {
            if (sync(r) < 0) ok = false;
        } catch (...) {
            ok = false;
        }
    }
    return ok;
}

/* Declare after the owners (including any lock storage) so unwinding fences
 * first. Capture only pointers/references. The builder hands off on success,
 * the caller finishes at its existing sync point or on any earlier exit. */
template<class Sync, class Failed>
class EncoderDrain {
    std::size_t count_;
    Sync sync_;
    Failed failed_;

public:
    EncoderDrain(std::size_t count, Sync sync, Failed failed) noexcept
        : count_(count), sync_(sync), failed_(failed) {
        static_assert(std::is_nothrow_copy_constructible_v<Sync>);
        static_assert(std::is_nothrow_copy_constructible_v<Failed>);
    }
    EncoderDrain(const EncoderDrain&) = delete;
    EncoderDrain& operator=(const EncoderDrain&) = delete;
    ~EncoderDrain() noexcept { finish(); }

    void before_rank(std::size_t r) noexcept { count_ = r + 1; }
    void handoff() noexcept { count_ = 0; }
    void finish() noexcept {
        if (!sync_encoder_streams(count_, sync_)) {
            failed_();
            std::terminate();  // A failed drain must never authorize release.
        }
        count_ = 0;
    }
};

}  /* namespace rad */
