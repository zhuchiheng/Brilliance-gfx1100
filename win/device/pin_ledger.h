/* pin_ledger.h -- Brilliance: what one process has pinned for its cards, as one account.
 *
 * Carried from Brilliance 0.2.2 (core/device/pin_ledger.h) unchanged in substance; the native HIP
 * backend (win/device/hipnative.cpp) holds the one instance, under its lock.
 *
 * Two parties pin host memory in a serving process. The engine does, through rad_dev_alloc, and
 * every such pin is taken from the process's limit before it is made. A kernel library does too
 * (libr4d's collectives' mailboxes, by hipHostMalloc or hipHostRegister of its own), and the limit
 * keeps a margin for those: past the true ceiling nothing fails, the next GPU operation hangs.
 *
 * The account, with no pin counted twice:
 *
 *   limit      what the process may pin, ALREADY less the margin (budget / devices - allowance)
 *   allowance  that margin: what the limit leaves for the library's pins and HIP's own
 *   engine     the engine's pins; each is refused when it would pass the limit
 *   lib        the library's pins, where a library reports them. The first `allowance` bytes cost
 *              the limit nothing; only the part past the allowance is charged, and a library pin
 *              is refused when that charge would pass the limit.
 *
 * A pure account with no locking of its own; the caller holds the lock. */
#pragma once
#include <algorithm>
#include <cstdint>

#include "../../core/device/pin_cap.h"
#include "../os/host_budget.h"

namespace rad {

struct PinLedger {
    int64_t engine = 0;
    int64_t lib = 0;
    int64_t allowance = 0;

    /* The library's pins past what the margin already covers. */
    int64_t lib_excess() const { return std::max<int64_t>(lib - allowance, 0); }
    /* What counts against the limit. */
    int64_t charged() const { return engine + lib_excess(); }

    template<class ReserveJob>
    hb::Verdict reserve_engine(const hb::Snapshot& machine, int64_t bytes, ReserveJob reserve_job) {
        hb::Charges claim;
        claim.pinned_now = charged();
        claim.pins_new = bytes;
        auto verdict = hb::admit_pin(machine, claim);
        if (!verdict.ok) return verdict;
        if (bytes > INT64_MAX - charged())
            return {false, hb::Reason::ProcPinCap, "the reservation overflows the process pin ledger", verdict.b};
        engine += bytes;
        if (reserve_job()) return verdict;
        release_engine(bytes);
        return {false, hb::Reason::JobPinLimit, "the process-per-card job refused the reservation", verdict.b};
    }
    void release_engine(int64_t bytes) { engine = std::max<int64_t>(engine - bytes, 0); }

    bool reserve_lib(int64_t bytes, int64_t limit) {
        if (bytes < 0) return false;
        const int64_t excess = std::max<int64_t>(lib + bytes - allowance, 0);
        if (limit >= 0 && excess > 0 && engine + excess > limit) return false;
        lib += bytes;
        return true;
    }
    void release_lib(int64_t bytes) { lib = std::max<int64_t>(lib - bytes, 0); }
};

/* PinLimitChoice and choose_pin_limit (the process's limit from the budget, the devices and
 * BRILLIANCE_PIN_LIMIT_GIB) are in core/device/pin_cap.h, shared with the PPC advisor and job limit
 * so the prediction and this enforcement compute the same figure. A limit of 0 is no room. */

/* The physical memory a pin leaves available, at least: a GiB for the system and the pin's own
 * page tables. */
constexpr int64_t kPinPhysReserve = hb::Policy{}.phys_reserve;

}  /* namespace rad */
