/* r4d_ar_rv.h -- Brilliance: the count behind the all-reduce rendezvous's barrier
 * (libr4d/r4d_ar_entry.hip, rv_barrier), host code alone so tests/r4d_ar_rv_test.cpp runs it
 * without a card.
 *
 * A sense-reversing barrier on a monotone epoch, so a rank that wakes and re-enters for the next
 * instance cannot be counted twice. The timeout is not recovery; it turns a startup deadlock into
 * a named error instead of a silent hang.
 *
 * A failed arrival: a rank whose build of an instance failed after its peers may have started
 * theirs (an allocation that ran out of memory, a failed peer enable) still arrives at the next
 * barrier they meet, marked failed. The generation then ends for every rank as soon as all have
 * arrived, with R4D_RV_FAILED: a waiting peer leaves at once instead of after the timeout, and the
 * ranks leave the instance together, so the next instance's arrivals are never counted with this
 * one's. Nothing outlives the generation, so a later engine on the same group starts clean.
 *
 * `Rv` holds the mutex the caller has locked in `lk`, a condition variable `cv` and the int counts
 * `arrived`, `epoch`, `failed` (failed arrivals in the open generation) and `failed_epoch` (the
 * last generation that ended with one; -1 none). */
#pragma once

#include <chrono>
#include <condition_variable>
#include <mutex>

enum { R4D_RV_MET = 0, R4D_RV_FAILED = 1, R4D_RV_TIMEOUT = 2 };

template <class Rv>
int r4d_rv_meet(Rv& rv, std::unique_lock<std::mutex>& lk, int world, bool failed,
                std::chrono::milliseconds wait) {
    const int e = rv.epoch;
    if (failed) ++rv.failed;
    if (++rv.arrived == world) {
        const bool bad = rv.failed > 0;
        rv.arrived = 0;
        rv.failed = 0;
        if (bad) rv.failed_epoch = e;
        rv.epoch++;
        rv.cv.notify_all();
        return bad ? R4D_RV_FAILED : R4D_RV_MET;
    }
    const bool ok = rv.cv.wait_for(lk, wait, [&] { return rv.epoch != e; });
    /* A rank that gave up takes its arrival back: a peer that failed before arriving would
     * otherwise leave it counted, and the group's next engine (its id is reused) would be released
     * one rank early. A failed arrival that gave up takes its mark back too. */
    if (!ok) {
        --rv.arrived;
        if (failed) --rv.failed;
        return R4D_RV_TIMEOUT;
    }
    /* Generation e has ended, and e + 1 cannot end without this rank, so failed_epoch speaks of
     * e or of an earlier one. */
    return rv.failed_epoch == e ? R4D_RV_FAILED : R4D_RV_MET;
}
