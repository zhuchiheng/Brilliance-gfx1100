/* live_job_room.h -- Brilliance Runtime (BRT) W2: the private, read-only reader of a
 * process-per-card job's pin room, for LiveSource::read_job_room (brt.h).
 *
 * WHAT IT READS. The job pin ledger in PPC-1's control section (core/ppc/ctl.h, JobLedger): its
 * limit and its total, through Ctl::ledger_read. It writes nothing, reserves nothing and changes no
 * live behaviour. Private to the engine, like brt.h, which it includes: no plugin, export or ABI
 * sees it.
 *
 * THE OUTCOMES (JobRoomStatus), each mapped to a LiveJobRoom::room:
 *   NotInJob      no job is linked (ppc::link_ctl() null: not a PPC rank)     -> Unbounded
 *   Unlimited     the ledger's limit reads exactly -1 (Ctl::create's "none")  -> Unbounded
 *   Bounded       a limit >= 0 and a total >= 0                               -> Known(limit - total),
 *                 0 once the total reaches or passes the limit (a limit lowered under what is
 *                 held, or shared bytes set without a reserve). A limit of 0 is no room, never
 *                 unlimited (pin_cap.h's rule).
 *   Unavailable   a job is linked but its ledger cannot be read (the Ctl maps no section, off
 *                 Windows, or the probe failed or threw)                      -> Unknown
 *   Inconsistent  a ledger is read but its figures cannot be a valid state: a limit below -1, a
 *                 negative total, or the job or its limit changing on every attempt -> Unknown
 * Unknown is what brt.h asks for when the control section cannot be read; the ledger refuses on it
 * (job-limit), so an identified job whose room is not a sound figure fails closed. Only -1 reads as
 * unlimited because that is the one value the authoritative check, ledger_reserve through
 * hb::from_pin_limit, treats as unbounded: any other negative limit makes it refuse every reserve,
 * and the non-Windows Ctl's ledger_limit() returns RAD_E_UNSUPPORTED. Reading "any limit < 0" as
 * Unbounded (brt.h's summary) would admit where the job refuses.
 *
 * FRESHNESS AND LIFETIME. Nothing is cached: every call resolves ppc::link_ctl() again and loads
 * the ledger again, and the reader keeps no state between calls. A reading is two probes (each a
 * limit load and then a total load); it is accepted only when both probes see the same job state
 * and the same limit, and then takes the larger total, the smaller room. A change between probes
 * is retried a bounded number of times (kJobRoomAttempts) and then fails closed as Inconsistent.
 * The probes are atomic loads in shared memory and do not block. Within a rank the linked Ctl is a
 * static object that link_start opens once and never closes before process exit, so the pointer
 * stays valid while the process runs; a read during static destruction can find it closed, which
 * reads Unavailable, but a read racing that close is not made safe here (as for job_pin_reserve).
 * A BRT capture must not run after the host has quiesced.
 *
 * NOT AN AUTHORITY. The room is a reading, not a reservation: other ranks reserve and release
 * concurrently, and Ctl::ledger_reserve's compare-and-swap remains what grants or refuses a pin.
 * The BRT ledger's check on this room can only refuse more than the job would, never grant a pin
 * the job ledger refuses; the epoch and ticket of the capture (brt.h) keep a reading from being
 * reused for another capture.
 *
 * THE FAKEABLE PATH. JobLedgerPort is the seam: linked_job_ledger() binds the production probe
 * (ppc::link_ctl() now, then Ctl::ledger_read); a test binds a function of its own. Everything
 * else here is pure. */
#pragma once

#include <cstdint>
#include <string>
#include <utility>

#include "brt/brt.h"
#include "ppc/ctl.h"

namespace brl::brt {

/* ------------------------------------------------------------------ one probe of the ledger */

/* What one probe saw: no job linked, a job whose ledger could not be read, or the figures. */
enum class JobLedgerProbe : std::uint8_t { NoJob = 0, Unreadable, Read };

struct JobLedgerFigures {
    JobLedgerProbe probe = JobLedgerProbe::Unreadable;   /* a default probe fails closed */
    std::int64_t   limit = 0;                            /* as stored; meaningful only when Read */
    std::int64_t   total = 0;
};

/* The probe of one Ctl: null is no job; a Ctl that maps no section is Unreadable. */
inline JobLedgerFigures job_ledger_figures(const rad::ppc::Ctl* ctl) {
    JobLedgerFigures f;
    if (!ctl) {
        f.probe = JobLedgerProbe::NoJob;
        return f;
    }
    std::int64_t limit = 0, total = 0;
    if (ctl->ledger_read(&limit, &total)) {
        f.probe = JobLedgerProbe::Read;
        f.limit = limit;
        f.total = total;
    }
    return f;
}

/* Where the probes come from. `read` is called with `ctx` once a probe, with no lock held. */
struct JobLedgerPort {
    JobLedgerFigures (*read)(void* ctx) = nullptr;
    void* ctx = nullptr;
};

namespace live_job_room_detail {
inline JobLedgerFigures read_linked(void*) { return job_ledger_figures(rad::ppc::link_ctl()); }
}  // namespace live_job_room_detail

/* The production port: this process's job link, resolved again at every probe. */
inline JobLedgerPort linked_job_ledger() { return JobLedgerPort{&live_job_room_detail::read_linked, nullptr}; }

/* ------------------------------------------------------------------ the reading */

enum class JobRoomStatus : std::uint8_t { NotInJob = 0, Unlimited, Bounded, Unavailable, Inconsistent };

inline const char* job_room_status_name(JobRoomStatus s) {
    switch (s) {
    case JobRoomStatus::NotInJob: return "not-in-job";
    case JobRoomStatus::Unlimited: return "unlimited";
    case JobRoomStatus::Bounded: return "bounded";
    case JobRoomStatus::Unavailable: return "unavailable";
    case JobRoomStatus::Inconsistent: return "inconsistent";
    }
    return "invalid";
}

struct JobRoomReading {
    JobRoomStatus  status = JobRoomStatus::Unavailable;
    rad::hb::Bytes room;          /* Unknown unless the status says otherwise */
    std::int64_t   limit = 0;     /* the figures decided on, for a log line; not a reservation */
    std::int64_t   total = 0;
    int            probes = 0;    /* how many probes this reading took */
    std::string    why;           /* why the room is Unknown; empty otherwise */
};

/* Attempts at a stable pair of probes before the reading fails closed. */
inline constexpr int kJobRoomAttempts = 4;

/* Pure: what a pair of probes (`a` then `b`) means. A pair that disagrees on the job state or the
 * limit is Unavailable or Inconsistent here; read_job_room_now retries such a pair first. */
inline JobRoomReading classify_job_room(const JobLedgerFigures& a, const JobLedgerFigures& b) {
    JobRoomReading r;
    if (a.probe == JobLedgerProbe::NoJob && b.probe == JobLedgerProbe::NoJob) {
        r.status = JobRoomStatus::NotInJob;
        r.room = rad::hb::Bytes::unbounded();
        return r;
    }
    if (a.probe != JobLedgerProbe::Read || b.probe != JobLedgerProbe::Read) {
        r.status = JobRoomStatus::Unavailable;
        r.why = "this process is in a process-per-card job whose pin ledger cannot be read";
        return r;
    }
    r.limit = b.limit;
    r.total = a.total > b.total ? a.total : b.total;   /* the larger total: the smaller room */
    if (a.limit != b.limit) {
        r.status = JobRoomStatus::Inconsistent;
        r.why = "the job pin limit changed between two reads (" + std::to_string(a.limit) + " then " +
                std::to_string(b.limit) + ")";
        return r;
    }
    if (a.total < 0 || b.total < 0) {
        r.status = JobRoomStatus::Inconsistent;
        r.why = "the job pin ledger's total reads negative (" + std::to_string(a.total < b.total ? a.total : b.total) +
                " bytes)";
        return r;
    }
    if (b.limit == -1) {
        r.status = JobRoomStatus::Unlimited;
        r.room = rad::hb::Bytes::unbounded();
        return r;
    }
    if (b.limit < 0) {
        r.status = JobRoomStatus::Inconsistent;
        r.why = "the job pin limit reads " + std::to_string(b.limit) +
                ", which is neither a limit nor -1 (none); the job ledger refuses every pin on it";
        return r;
    }
    /* limit >= 0 and total >= 0: limit - total cannot overflow. */
    r.status = JobRoomStatus::Bounded;
    r.room = rad::hb::Bytes::known(r.total >= r.limit ? 0 : r.limit - r.total);
    return r;
}

/* Reads the room now through `port`: pairs of consecutive probes until one pair agrees on the job
 * state and the limit, at most kJobRoomAttempts pairs. Never throws. */
inline JobRoomReading read_job_room_now(const JobLedgerPort& port) noexcept {
    JobRoomReading r;
    try {
        if (!port.read) {
            r.why = "no job-ledger port is bound";
            return r;
        }
        int probes = 0;
        JobLedgerFigures a = port.read(port.ctx);
        ++probes;
        for (int attempt = 0; attempt < kJobRoomAttempts; ++attempt) {
            const JobLedgerFigures b = port.read(port.ctx);
            ++probes;
            const bool same_state = a.probe == b.probe;
            const bool same_limit = a.probe != JobLedgerProbe::Read || a.limit == b.limit;
            if (same_state && same_limit) {
                r = classify_job_room(a, b);
                r.probes = probes;
                return r;
            }
            a = b;
        }
        r = JobRoomReading{};
        r.status = JobRoomStatus::Inconsistent;
        r.probes = probes;
        r.why = "the job link or the job pin limit changed on each of " + std::to_string(kJobRoomAttempts) +
                " attempts to read it";
        return r;
    } catch (...) {
        JobRoomReading failed;
        failed.status = JobRoomStatus::Unavailable;
        try {
            failed.why = "reading the job pin ledger threw";
        } catch (...) {
        }
        return failed;
    }
}

/* LiveSource::read_job_room's body: the room now, stamped with this capture's ticket. true with
 * the room (Unbounded, Known, or Unknown when it cannot be read soundly; the ledger refuses
 * Unknown); `*detail`, when given, gets the full reading for a log line. false (with *why) only
 * for a call that cannot be served: no `out`, or no port bound, or a zero ticket. */
inline bool read_live_job_room(const CaptureAsk& ask, LiveJobRoom* out, std::string* why,
                               const JobLedgerPort& port = linked_job_ledger(),
                               JobRoomReading* detail = nullptr) {
    if (!out) {
        if (why) *why = "no job-room reading to fill";
        return false;
    }
    if (!port.read) {
        if (why) *why = "no job-ledger port is bound";
        return false;
    }
    if (!ask.ticket.id) {
        if (why) *why = "no capture ticket for the job pin reading";
        return false;
    }
    JobRoomReading r = read_job_room_now(port);
    out->ticket = ask.ticket;
    out->room = r.room;
    if (detail) *detail = std::move(r);
    return true;
}

}  // namespace brl::brt
