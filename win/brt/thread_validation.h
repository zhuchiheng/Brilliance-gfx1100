/* Only the private entry publishes a validation run. The other executables
 * in this build keep the ordinary Fleet, transport and logging paths. */
#pragma once

#include "brt/card_attempt_monitor.h"
#include <atomic>
#include <memory>
#include <cstdint>
#include <string>
#include <vector>

namespace brl::brt::validation {

// hipMemGetInfo reads the caller's current device. A failed switch can
// leave that state uncertain, so verify restoration even on a failed read.
enum class Reading { Ok, Refused, RestoreFailed };
template<class Device>
Reading read_rank(Device& api, const std::vector<std::string>& order, int count,
                  int target, int original, const char* bdf, size_t& available, size_t& total) {
    if ((count != 2 && count != 4) || order.size() != static_cast<size_t>(count) ||
        target < 0 || target >= count || original < 0 || original >= count ||
        !bdf || !*bdf || order[target] != bdf) return Reading::Refused;
    size_t room = 0, capacity = 0;
    const bool read = (target == original || api.select(target)) && api.current(target) &&
                      api.memory(room, capacity) && api.current(target);
    if ((target != original && !api.select(original)) || !api.current(original))
        return Reading::RestoreFailed;
    if (!read || !capacity || capacity > INT64_MAX || room > capacity) return Reading::Refused;
    available = room;
    total = capacity;
    return Reading::Ok;
}

struct Run {
    virtual bool ready() noexcept = 0;
    virtual void owner_log(const char*, const char*) noexcept = 0;
    virtual ~Run() = default;
    std::vector<std::string> order;
    std::weak_ptr<void> engine;  // written and inspected on the Fleet caller
    std::atomic<bool> served{false};
    std::atomic<bool> failed{false};
    std::atomic<bool> bound{false};
    std::atomic<bool> claimed{false};

    bool failure() const noexcept { return failed.load() || attempt_monitor::failed(); }

    // One httplib task owns one socket through all its keep-alive requests.
    // A recycled socket, peer port or worker cannot reclaim the session.
    static inline thread_local bool owns_connection = false;
    bool client() noexcept {
        if (failure()) return false;
        if (!owns_connection) owns_connection = !claimed.exchange(true);
        return owns_connection;
    }
};

inline constinit std::atomic<Run*> active{nullptr};

}  // namespace brl::brt::validation
