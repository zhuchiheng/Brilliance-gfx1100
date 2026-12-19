/* live_machine.cpp -- the machine portion of a live capture (live_machine.h). Pure: every reading
 * comes through MachineOs, so win/tests drive it with fakes. */
#include "brt/live_machine.h"

#include <utility>

namespace brl::brt {

namespace {

namespace hb = rad::hb;

/* Every field hb::Snapshot has, in order, so a field added to it cannot be dropped from a live
 * reading unnoticed: read_live_machine names each one, kept or read now. */
struct SnapshotFields {
    std::uint64_t taken_ns;
    int           visible, selected;
    hb::Bytes     shared_budget;
    bool          budget_from_formula;
    hb::Bytes     ram_total, ram_avail, commit_avail, job_object;
    std::int64_t  process_commit;
    std::int64_t  pin_override;
    bool          pin_override_invalid;
};
static_assert(sizeof(hb::Snapshot) == sizeof(SnapshotFields),
              "rad::hb::Snapshot changed: decide in read_live_machine whether the new field is kept or read now");

bool fail(std::string* why, std::string text) {
    if (why) *why = std::move(text);
    return false;
}

bool valid_state(hb::State s) {
    return s == hb::State::Known || s == hb::State::Unknown || s == hb::State::Unbounded;
}

/* -1 is "not read"; anything else below 0 is no reading at all. */
bool reading_or_unread(std::int64_t v) { return v >= -1; }

/* The process's pin inputs, as hipnative's probe or the host backend left them. */
bool check_kept(const hb::Snapshot& p, std::string* why) {
    if (p.visible < 0 || p.selected < 0)
        return fail(why, "the process's pin inputs read a negative card count (visible " + std::to_string(p.visible) +
                             ", selected " + std::to_string(p.selected) + ")");
    if (p.selected > p.visible)
        return fail(why, "the process's pin inputs select " + std::to_string(p.selected) + " cards of " +
                             std::to_string(p.visible) + " visible");
    if (!valid_state(p.shared_budget.state))
        return fail(why, "the process's shared budget is in no known state");
    if (p.shared_budget.state == hb::State::Known && p.shared_budget.v < 0)
        return fail(why, "the process's shared budget reads negative");
    if (p.pin_override < 0) return fail(why, "the process's pin override reads negative");
    return true;
}

bool check_job(const JobReading& j, std::string* why) {
    switch (j.state) {
    case JobRead::Failed:
        return true;   /* Unknown, whatever the limits say: they were not read */
    case JobRead::NotInJob:
        if (j.limit.in_job || j.limit.job != -1 || j.limit.process != -1)
            return fail(why, "the job object reads as no job but carries a job's limits");
        return true;
    case JobRead::Limits:
        if (!j.limit.in_job) return fail(why, "the job object's limits were read outside a job");
        if (!reading_or_unread(j.limit.job) || !reading_or_unread(j.limit.process))
            return fail(why, "the job object's memory limit reads below -1");
        return true;
    }
    return fail(why, "the job object reading is in no known state");
}

hb::Bytes job_object(const JobReading& j) {
    if (j.state != JobRead::Limits) return j.state == JobRead::NotInJob ? hb::Bytes::unbounded() : hb::Bytes::unknown();
    /* binding() < 0: in a job that sets no memory limit, so nothing binds. hb::from_pin_limit is not
     * used: it maps only -1 to Unbounded, and the binding limit is never another negative here. */
    const std::int64_t limit = j.limit.binding();
    return limit < 0 ? hb::Bytes::unbounded() : hb::Bytes::known(limit);
}

}  // namespace

PoolBacking pool_backing_from_vmem(std::optional<bool> vmem_supported) {
    if (!vmem_supported) return PoolBacking::Unknown;
    return *vmem_supported ? PoolBacking::VirtualMemory : PoolBacking::HipMalloc;
}

bool read_live_machine(const CaptureAsk& ask, const hb::Snapshot& process, PoolBacking backing, MachineOs& os,
                       LiveMachine* out, std::string* why) {
    if (!out) return fail(why, "no reading to fill");
    /* The host issues ids from 1 and never reuses one: 0 is no capture, so nothing is stamped with it. */
    if (ask.ticket.id == 0) return fail(why, "the capture has no ticket; the host issues one before any reading");
    if (!check_kept(process, why)) return false;
    if (backing != PoolBacking::Unknown && backing != PoolBacking::HipMalloc && backing != PoolBacking::VirtualMemory)
        return fail(why, "the pool backing given names no allocation; it is never guessed");

    /* Stamped first, as hb::probe stamps: every reading below is at least as new as the stamp. */
    const std::uint64_t taken = os.now_ns();
    if (taken == 0) return fail(why, "the steady clock did not read; the reading cannot be stamped");
    if (taken < process.taken_ns)
        return fail(why, "the steady clock reads earlier than the process's pin inputs were taken");
    const MemReading mem = os.memory();
    const std::int64_t commit = os.process_commit();
    const JobReading job = os.job();

    if (!reading_or_unread(mem.total) || !reading_or_unread(mem.avail) || !reading_or_unread(mem.commit_avail))
        return fail(why, "the memory status reads below -1, which is neither a figure nor unread");
    if (mem.total >= 0 && mem.avail > mem.total)
        return fail(why, "Available (" + std::to_string(mem.avail) + " bytes) reads more than the physical RAM (" +
                             std::to_string(mem.total) + " bytes)");
    if (!reading_or_unread(commit))
        return fail(why, "the process's private commit reads below -1, which is neither a figure nor unread");
    if (!check_job(job, why)) return false;

    LiveMachine m;
    m.ticket = ask.ticket;
    hb::Snapshot& s = m.machine;   /* a new snapshot: nothing dynamic is copied from `process` */
    /* Kept for the process, exactly as given. */
    s.visible = process.visible;
    s.selected = process.selected;
    s.shared_budget = process.shared_budget;
    s.budget_from_formula = process.budget_from_formula;
    s.pin_override = process.pin_override;
    s.pin_override_invalid = process.pin_override_invalid;
    /* Read now. hb::reading maps -1 to Unknown and keeps 0 as a Known 0 (no room). */
    s.taken_ns = taken;
    s.ram_total = hb::reading(mem.total);
    s.ram_avail = hb::reading(mem.avail);
    s.commit_avail = hb::reading(mem.commit_avail);
    s.process_commit = commit;   /* -1 stays unread: hb refuses a Known job limit on it */
    s.job_object = job_object(job);
    m.pool_backing = backing;
    *out = std::move(m);
    return true;
}

}  // namespace brl::brt
