/* Private W3 observation after planning, on the admitting thread. No selection,
 * switch, cache fill or allocation. Only the Windows HIP image supplies read_native.
 * A successful observation says nothing about capacity or actual backing. */
#pragma once

#include "rad_format.h"

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace brl::brt::card_granule {

struct Target {
    int ordinal;
    int bus;
    std::string_view bdf;  // canonical planned address, borrowed for this call
    std::uint64_t luid;    // independently checked by the attempt's identity reader
};

enum class State { Failed, Disabled, Unsupported, Enabled };

struct Reading {
    State state = State::Failed;
    std::int64_t granule = -1;  // effective bytes, zero only on a confirmed off path
    std::uint64_t recommended = 0;
    const char* phase = "granule_unread";
    int status = RAD_E_STATE;  // original HIP status or negative contract error on failure
};

#if defined(_WIN32) && defined(RAD_HAVE_HIP) && RAD_HAVE_HIP
[[nodiscard]] Reading read_native(Target target) noexcept;
#endif

namespace detail {

enum class Config { Auto, Off, On };
struct Cache {
    int state;
    std::int64_t granule;
};

inline int hex(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

inline bool valid(Target t) noexcept {
    const auto b = t.bdf;
    return t.ordinal == 0 && t.luid && t.bus >= 0 && t.bus <= 255 &&
           b.size() == 12 && b.starts_with("0000:") && b[7] == ':' && b[10] == '.' &&
           hex(b[5]) == t.bus / 16 && hex(b[6]) == t.bus % 16 &&
           (b[8] == '0' || b[8] == '1') && hex(b[9]) >= 0 && b[11] >= '0' && b[11] <= '7';
}

inline bool matches(std::string_view actual, std::string_view planned) noexcept {
    // HIP may zero-extend the domain to eight digits. Require the entire function.
    if (actual.size() == 16 && actual.starts_with("0000")) actual.remove_prefix(4);
    if (actual.size() != planned.size()) return false;
    for (std::size_t i = 0; i < planned.size(); ++i) {
        if (actual[i] == planned[i]) continue;
        if (hex(planned[i]) < 0 || hex(actual[i]) != hex(planned[i])) return false;
    }
    return true;
}

// Driver methods return the unmodified status. Report it before any other
// operation, including a sticky drain. No optional-feature exemptions here.
template<class Probe>
[[nodiscard]] Reading observe(Probe& p, Target t) noexcept {
    const auto fail = [&](const char* phase, int code = RAD_E_DEVICE) {
        p.report(phase, code);
        return Reading{State::Failed, -1, 0, phase, code};
    };
    if (!p.ready()) return fail("granule_monitor", RAD_E_STATE);
    if (!valid(t)) return fail("granule_target", RAD_E_INVAL);
    if (!p.active()) return fail("granule_backend", RAD_E_STATE);

    // The planner has already called VMem::supported(). Never rehabilitate
    // a missing decision or a failed first granule read by retrying it here.
    const Cache cache = p.cache();
    if (!((cache.state == 0 && cache.granule == 0) || (cache.state == 1 && cache.granule > 0)))
        return fail("granule_cache", RAD_E_STATE);

    if (const int rc = p.peek()) return fail("granule_pending", rc);
    int n = -1, dev = -1;
    if (const int rc = p.count(&n)) return fail("granule_count", rc);
    if (n != 1) return fail("granule_visible");
    if (const int rc = p.current(&dev)) return fail("granule_current", rc);
    if (dev != t.ordinal) return fail("granule_ordinal");

    char pci[64]{};
    if (const int rc = p.address(dev, pci)) return fail("granule_pci", rc);
    const auto end = std::string_view(pci, sizeof pci).find('\0');
    if (end == std::string_view::npos || !matches({pci, end}, t.bdf)) return fail("granule_bdf");
    std::uint64_t luid = 0;
    if (const int rc = p.identity(dev, &luid)) return fail("granule_props", rc);
    if (luid != t.luid) return fail("granule_luid");

    int support = -1;
    if (const int rc = p.support(dev, &support)) return fail("granule_support", rc);
    if (support != 0 && support != 1) return fail("granule_attribute");
    const Config mode = p.config();
    const bool on = support && (mode == Config::Auto ? n == 1 : mode == Config::On);
    if (cache.state != static_cast<int>(on)) return fail("granule_activation");
    Reading out = support ? Reading{State::Disabled, 0, 0, "granule_off", RAD_OK}
                          : Reading{State::Unsupported, 0, 0, "granule_unsupported", RAD_OK};
    if (on) {
        std::size_t raw = 0;
        if (const int rc = p.recommended(dev, &raw)) return fail("granule_recommended", rc);
        if (!raw || raw > static_cast<std::uint64_t>(INT64_MAX) || (raw & (raw - 1)))
            return fail("granule_size");
        const auto bytes = static_cast<std::int64_t>(raw < RAD_ALIGN_POOL ? RAD_ALIGN_POOL : raw);
        if (bytes != cache.granule) return fail("granule_changed");
        out = {State::Enabled, bytes, raw, "granule_on", RAD_OK};
    }

    int after = -1;
    if (const int rc = p.current(&after)) return fail("granule_verify", rc);
    if (after != dev) return fail("granule_device_changed");
    if (const int rc = p.peek()) return fail("granule_final", rc);
    const Cache last = p.cache();
    if (last.state != cache.state || last.granule != cache.granule || p.config() != mode)
        return fail("granule_unstable", RAD_E_STATE);
    if (!p.ready()) return fail("granule_latch", RAD_E_STATE);
    return out;
}

}  // namespace detail
}  // namespace brl::brt::card_granule
