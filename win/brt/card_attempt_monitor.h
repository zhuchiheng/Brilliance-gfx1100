/* Private brt_card_attempt only. One inline variable in the static host image.
 * Never part of the plugin ABI. Install once before bootstrap and keep callback
 * and state alive through worker/TLS teardown. May run under backend locks.
 * No logging, allocation, HIP, reentry or exceptions in the callback. Latch
 * ordinary failures across threads. Fatal delivery must end the process. */
#pragma once

#include <atomic>
#include <cstdlib>

namespace brl::brt::attempt_monitor {

using Callback = void (*)(const char* fixed_phase, int code, bool fatal) noexcept;

// This counts host requests separately from DLL acknowledgements.
inline constinit std::atomic<unsigned> router_requests{0};

namespace detail {
inline constinit std::atomic<Callback> sink{nullptr};
inline constinit std::atomic<bool> failure{false};
static_assert(std::atomic<Callback>::is_always_lock_free);
}  // namespace detail

inline void install(Callback callback) noexcept {
    detail::sink.store(callback, std::memory_order_release);
}

inline bool failed() noexcept {
    return detail::failure.load(std::memory_order_acquire);
}

inline bool installed() noexcept {
    return detail::sink.load(std::memory_order_acquire) != nullptr;
}

// Numeric HIP statuses only, independent of HIP headers. Include launch timeout,
// illegal address, destroyed context, assert and device execution faults.
// A failed fence or unverified restore can also require immediate termination.
inline constexpr bool fatal_hip(int code) noexcept {
    return code == 214 || code == 700 || code == 702 || code == 709 || code == 710 ||
           (code >= 714 && code <= 719);
}

// Use string literals only. Negative codes denote non-HIP failures.
// Do not suppress a fatal notification after an earlier ordinary failure.
inline void report(const char* fixed_phase, int code, bool stop = false) noexcept {
    if (!code && !stop) return;
    if (const auto callback = detail::sink.load(std::memory_order_acquire)) {
        detail::failure.store(true, std::memory_order_release);
        const bool fatal = stop || fatal_hip(code);
        callback(fixed_phase, code, fatal);
        if (fatal) std::_Exit(2);  // fail closed even if a broken handler returns
    }
}

}  // namespace brl::brt::attempt_monitor
