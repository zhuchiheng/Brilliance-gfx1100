/* Private Windows W5. Only a fresh, owned hipHostMalloc may carry a serial.
 * Never infer success from disappearance of either index or a void free. */
#pragma once

#include "rad_device.h"
#include <cstdint>
#include <mutex>

namespace rad {
struct DeviceBackend;

namespace tower_pin {
struct Ticket {
    void* base;
    int64_t bytes;
    int kind;
    int owner;
    uint64_t serial; // TowerExclusive process generation, never zero or recycled
};

enum class Result { Unverified, Released };

// Under the index lock. Both tables use the base as key (void* or uintptr_t).
// Consume before returning the address to HIP. A new occupant, even one
// inserted before the old free returns, must never be erased by completion.
template<class Map>
[[nodiscard]] bool take(Map& live, const Ticket& t, int active, bool view) {
    if (view || !t.base || t.bytes <= 0 || t.kind != RAD_MEM_HOST_MAPPED ||
        !t.serial || t.owner <= 0 || t.owner != active) return false;
    const auto it = live.find(reinterpret_cast<typename Map::key_type>(t.base));
    if (it == live.end()) return false;
    const auto& row = it->second;
    if (row.serial != t.serial || row.kind != t.kind || row.owner != t.owner ||
        row.bytes != t.bytes) return false;
    live.erase(it);
    return true;
}

// The two indexes authorize a single attempt. Only native completion earns
// credit. On uncertainty the charge stays outstanding for the process.
template<class Map, class Release, class Credit>
[[nodiscard]] bool retire(Map& live, std::mutex& mu, const Ticket& t, int active,
                          Release release, Credit credit) {
    {
        std::lock_guard<std::mutex> lock(mu);
        if (!take(live, t, active, false)) return false;
    }
    if (release(t) != Result::Released) return false;
    credit(t.bytes);
    return true;
}

[[nodiscard]] void* allocate(int64_t bytes, int owner, uint64_t serial);
[[nodiscard]] bool release(const Ticket& t) noexcept;

#if defined(RAD_HAVE_HIP) && RAD_HAVE_HIP
[[nodiscard]] void* native_alloc(const DeviceBackend* selected, int64_t bytes,
                                 int owner, uint64_t serial);
[[nodiscard]] Result native_release(const Ticket& t);
#endif
} // namespace tower_pin
} // namespace rad
