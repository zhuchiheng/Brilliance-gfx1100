/* pin_cap.h -- Brilliance: what one process may pin for its cards on Windows, computed one way.
 *
 * The native HIP backend (win/device/hipnative.cpp) enforces this limit at every pin. The PPC
 * supervisor's job limit and the advisor (core/ppc/) predict it before a process starts. All of
 * them call these functions, so the prediction and the enforcement use the same arithmetic: the
 * budget, its fallback, the margin, the floor at 0 and BRILLIANCE_PIN_LIMIT_GIB's lowering. The
 * architecture review (2026-12-13) found the advisor recomputing it on its own.
 *
 * THE VALUES: -1 means "no limit known" (no budget and no devices, or a backend that sets none).
 * 0 means NO ROOM: the process may pin nothing. Never read 0 as unlimited. The allocator
 * (pin_ledger.h, PinLedger::reserve_engine) refuses every positive pin at 0, so a planner, admission
 * or advisor that skipped a 0 cap admitted a plan that the load then refused.
 *
 * Pure, with no HIP and no Win32, so a host test can hand it any machine. */
#pragma once
#include <algorithm>
#include <cstdint>
#include "host_policy.h"

namespace rad {

/* What the limit leaves for HIP's own pins and a kernel library's (libr4d's mailboxes), which pin
 * through HIP directly and are not charged to the account. */
constexpr int64_t kPinMarginBytes = hb::Policy{}.pin_margin;

/* WDDM's own rule for an adapter's shared-memory budget, for when no adapter states one:
 * min(0.8 x RAM, max(RAM - 16 GiB, RAM / 2)). -1 when RAM is unknown. */
inline int64_t wddm_shared_budget(int64_t ram_total) {
    if (ram_total <= 0) return -1;
    return std::min(ram_total / 5 * 4, std::max(ram_total - ((int64_t)16 << 30), ram_total / 2));
}

/* The process's pin limit from the shared-memory budget the OS states, the devices it sees and
 * BRILLIANCE_PIN_LIMIT_GIB (`env`, null when unset).
 *
 *   computed  budget / devices - margin, at least 0 (0 = no room); -1 when the budget or the
 *             devices are unknown
 *   limit     the variable's value where it is at or below `computed` (it lowers the limit), else
 *             `computed`: past that budget a pin does not fail, the next GPU operation hangs, so
 *             the variable never raises the limit (2026-11-19, the multicard robustness run F3: 100
 *             on a 47.83 GiB limit stalled rank 1's pin with no log line). With no budget known
 *             the variable is all there is and is used as given.
 *   clamped   the variable asked for more than `computed`
 *   invalid   the variable is set but not a whole number of GiB above 0; it is ignored, as before
 *   requested the variable's value in bytes, 0 when unset or invalid */
struct PinLimitChoice {
    int64_t computed = -1;
    int64_t limit = -1;
    int64_t requested = 0;
    bool    from_env = false;
    bool    clamped = false;
    bool    invalid = false;
};

inline PinLimitChoice choose_pin_limit(int64_t budget, int devices, int64_t margin, const char* env) {
    PinLimitChoice c;
    if (budget > 0 && devices > 0) c.computed = std::max<int64_t>(budget / devices - margin, 0);
    c.limit = c.computed;
    if (!env || !*env) return c;
    int64_t gib = 0;
    const char* p = env;
    while (*p == ' ' || *p == '\t') ++p;
    const char* digits = p;
    constexpr int64_t kMaxGib = INT64_MAX >> 30;
    for (; *p >= '0' && *p <= '9'; ++p) gib = std::min<int64_t>(gib * 10 + (*p - '0'), kMaxGib);
    while (*p == ' ' || *p == '\t') ++p;
    if (p == digits || *p || gib <= 0) { c.invalid = true; return c; }
    c.requested = gib << 30;
    if (c.computed >= 0 && c.requested > c.computed) { c.clamped = true; return c; }
    c.limit = c.requested;
    c.from_env = true;
    return c;
}

/* The limit exactly as the native HIP backend sets it (hipnative.cpp, pin_limit_locked):
 * `measured` is the smallest shared budget an adapter states (<= 0 when none answered, then WDDM's
 * rule from `ram_total`), over `devices`, less kPinMarginBytes, lowered by `env`. `*budget_used`
 * gets the budget the computation used. */
inline PinLimitChoice process_pin_limit(int64_t measured, int64_t ram_total, int devices,
                                        const char* env, int64_t* budget_used = nullptr) {
    const int64_t b = measured > 0 ? measured : wddm_shared_budget(ram_total);
    if (budget_used) *budget_used = b;
    return choose_pin_limit(b, devices, kPinMarginBytes, env);
}

}  /* namespace rad */
