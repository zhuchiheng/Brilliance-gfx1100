/* card_job_win32.h -- private Windows process and job evidence contracts.
 * Covers TP1 non-job evidence (card_job) and W5 threaded preflight/lifecycle
 * evidence (threaded_proof). No job mutation, PPC ledger, or allocation authority. */
#pragma once

#include "brt/brt.h"
#include "brt/live_machine.h"
#include "brt/runtime.h"

#include <chrono>
#include <cstdint>
#include <mutex>
#include <optional>
#include <utility>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#if defined(BRL_BRT_W5_BROKER_SHA256)
#include "brt/threaded_broker_win32.h"
#endif

namespace brl::brt::card_job {

struct Identity {
    std::uint32_t pid = 0;
    std::uint64_t created = 0;  // complete creation FILETIME in 100 ns units
    bool operator==(const Identity&) const = default;
};

enum class Membership { Unknown, Outside, Inside };

// Preserve even out-of-range SIZE_T values for diagnostics. Only a flagged
// field is a limit. A flagged zero is a real zero, never "no limit".
inline std::optional<std::int64_t> checked_bytes(std::uint64_t raw) noexcept {
    if (raw > INT64_MAX) return std::nullopt;
    return static_cast<std::int64_t>(raw);
}

struct Limits {
    std::uint32_t flags = 0;
    std::uint64_t process = 0, job = 0;

    bool representable() const noexcept {
        return (!(flags & JOB_OBJECT_LIMIT_PROCESS_MEMORY) || checked_bytes(process)) &&
               (!(flags & JOB_OBJECT_LIMIT_JOB_MEMORY) || checked_bytes(job));
    }
};

struct Observation {
    CaptureTicket ticket;
    Identity process;
    std::optional<std::uint64_t> private_usage;  // process commitment, never job usage
    Membership membership = Membership::Unknown;
    std::optional<Limits> innermost;             // absent outside, on failure or if unknown
};

// NoJobNow proves only the membership at the last successful call. Even
// this result needs independent launch-time control for the claim lifetime.
enum class Proof {
    WrongTicket, MissingIdentity, WrongProcess, UnknownMembership, Inconsistent,
    UnreadCommit, CommitOverflow, UnreadLimits, LimitOverflow,
    UnprovenAggregate, UnprovenChain, NoJobNow
};

namespace detail {

struct Win32 {
    Identity identity() const noexcept {
        const HANDLE self = GetCurrentProcess();
        const DWORD pid = GetProcessId(self);
        FILETIME created{}, exited{}, kernel{}, user{};
        if (!pid || !GetProcessTimes(self, &created, &exited, &kernel, &user)) return {};
        return {pid, (std::uint64_t{created.dwHighDateTime} << 32) | created.dwLowDateTime};
    }

    std::optional<std::uint64_t> private_usage() const noexcept {
        PROCESS_MEMORY_COUNTERS_EX counters{};
        if (!GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters),
                                  sizeof counters) || counters.cb != sizeof counters) return std::nullopt;
        return counters.PrivateUsage;
    }

    Membership membership() const noexcept {
        BOOL inside = TRUE;
        if (!IsProcessInJob(GetCurrentProcess(), nullptr, &inside)) return Membership::Unknown;
        return inside ? Membership::Inside : Membership::Outside;
    }

    std::optional<Limits> innermost() const noexcept {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION info{};
        DWORD bytes = 0;
        if (!QueryInformationJobObject(nullptr, JobObjectExtendedLimitInformation, &info, sizeof info, &bytes) ||
            bytes != sizeof info) return std::nullopt;
        return Limits{info.BasicLimitInformation.LimitFlags, info.ProcessMemoryLimit, info.JobMemoryLimit};
    }
};

template<class Os>
Observation observe(Os& os, CaptureTicket ticket) noexcept {
    Observation s{};
    if (!ticket.id) return s;
    s.ticket = ticket;
    s.process = os.identity();
    s.private_usage = os.private_usage();
    s.membership = os.membership();
    if (s.membership == Membership::Inside) s.innermost = os.innermost();
    return s;
}

inline Proof classify(const Observation& s, CaptureTicket ticket, Identity expected) noexcept {
    if (!ticket.id || s.ticket != ticket) return Proof::WrongTicket;
    if (!expected.pid || !expected.created || !s.process.pid || !s.process.created) return Proof::MissingIdentity;
    if (s.process != expected) return Proof::WrongProcess;
    if (s.membership == Membership::Unknown) return Proof::UnknownMembership;
    if (!s.private_usage) return Proof::UnreadCommit;
    if (!checked_bytes(*s.private_usage)) return Proof::CommitOverflow;
    if (s.membership == Membership::Outside)
        return s.innermost ? Proof::Inconsistent : Proof::NoJobNow;
    if (s.membership != Membership::Inside) return Proof::Inconsistent;
    if (!s.innermost) return Proof::UnreadLimits;
    if (!s.innermost->representable()) return Proof::LimitOverflow;
    // Even a larger aggregate cap can bind as peers grow. A process-only
    // or uncapped inner job cannot rule out a tighter enclosing job.
    if (s.innermost->flags & JOB_OBJECT_LIMIT_JOB_MEMORY) return Proof::UnprovenAggregate;
    return Proof::UnprovenChain;
}

template<class Os>
Proof recheck(Os& os, CaptureTicket ticket, Identity expected, const Observation& first) noexcept {
    const auto prior = classify(first, ticket, expected);
    if (prior != Proof::NoJobNow) return prior;
    return classify(observe(os, ticket), ticket, expected);
}

}  // namespace detail

[[nodiscard]] inline Observation observe(CaptureTicket ticket) noexcept {
    detail::Win32 os;
    return detail::observe(os, ticket);
}

// expected must come independently from the launcher's retained process
// handle. Neither matching samples nor a ticket establish launch provenance.
[[nodiscard]] inline Proof recheck(CaptureTicket ticket, Identity expected, const Observation& first) noexcept {
    detail::Win32 os;
    return detail::recheck(os, ticket, expected, first);
}

}  // namespace brl::brt::card_job

namespace brl::brt { class RankProbe; }

namespace brl::brt::threaded_proof {

// Test-only synthetic observation accessor. Declared here and defined only in
// win/tests; production code never defines or names this type, so no synthetic
// attestation or observation can be constructed or injected in production.
struct ThreadedProofTestAccess;

enum class Category : std::uint8_t {
    Ok = 0,
    Absence,      // process is outside any Windows job
    Unverified,   // unread OS counter or absent trusted external scheduler attestation
    Unsupported,  // unsupported rank count or Windows job limit/nesting shape
    Malformed,    // overflowing, contradictory, or out-of-range evidence
    Stale,        // non-monotonic timestamp, replayed reading, or capture mismatch
    Changed,      // process identity, job incarnation, rank count, or limits drifted
    Lost,         // containment/attestation lost after preflight or lifecycle terminated
};

enum class Status : std::uint8_t {
    Ok = 0,
    // Absence
    NotInJob,
    // Unverified
    MissingIdentity,
    MissingTimestamp,
    UnknownMembership,
    UnreadCommit,
    UnreadLimits,
    UnverifiedAttestation,
    UnverifiedGuarantee,
    MissingJobId,
    // Unsupported
    UnsupportedRankCount,
    UnsupportedUncappedJob,
    UnsupportedProcessOnlyJob,
    UnsupportedZeroLimit,
    UnsupportedNestedJob,
    // Malformed
    Inconsistent,
    CommitOverflow,
    LimitOverflow,
    AttestationMismatch,
    InvalidPeerHold,
    PeerCommitOverflow,
    InvalidTicket,
    InvalidCapacity,
    // Stale
    StaleTimestamp,
    CaptureMismatch,
    // Changed
    ProcessChanged,
    JobChanged,
    LimitChanged,
    RankCountChanged,
    ReservationJobMismatch,
    // Lost / lifecycle state
    NotPreflighted,
    AlreadyTerminated,
    WrongStage,
    ContainmentLost,
    AttestationLost,
};

enum class Stage : std::uint8_t {
    Unchecked = 0,
    Refused,         // terminal: preflight refused before plugin/device access
    Preflighted,     // immutable baseline established by preflight
    Captured,        // one Host scope sealed, awaiting its grant
    Admitted,        // post-admission capture and fresh observation accepted
    Ready,           // launcher ready check verified live reservation job binding
    EngineReleased,  // rank owner verified intact evidence before retirement
    Released,        // terminal clean: launcher final release verified through exit
    Lost,            // terminal failure: evidence stale, changed, or lost after preflight
};

inline constexpr const char* category_name(Category c) noexcept {
    switch (c) {
    case Category::Ok:          return "ok";
    case Category::Absence:     return "absence";
    case Category::Unverified:  return "unverified";
    case Category::Unsupported: return "unsupported";
    case Category::Malformed:   return "malformed";
    case Category::Stale:       return "stale";
    case Category::Changed:     return "changed";
    case Category::Lost:        return "lost";
    }
    return "unknown";
}

inline constexpr const char* status_code(Status s) noexcept {
    switch (s) {
    case Status::Ok:                        return "ok";
    case Status::NotInJob:                  return "not-in-job";
    case Status::MissingIdentity:           return "missing-identity";
    case Status::MissingTimestamp:          return "missing-timestamp";
    case Status::UnknownMembership:         return "unknown-membership";
    case Status::UnreadCommit:              return "unread-commit";
    case Status::UnreadLimits:              return "unread-limits";
    case Status::UnverifiedAttestation:     return "missing-scheduler-attestation";
    case Status::UnverifiedGuarantee:       return "missing-scheduler-guarantee";
    case Status::MissingJobId:              return "missing-job-id";
    case Status::UnsupportedRankCount:      return "unsupported-rank-count";
    case Status::UnsupportedUncappedJob:    return "unsupported-uncapped-job";
    case Status::UnsupportedProcessOnlyJob: return "unsupported-process-only-job";
    case Status::UnsupportedZeroLimit:      return "unsupported-zero-limit";
    case Status::UnsupportedNestedJob:      return "unsupported-nested-job";
    case Status::Inconsistent:              return "inconsistent";
    case Status::CommitOverflow:            return "commit-overflow";
    case Status::LimitOverflow:             return "limit-overflow";
    case Status::AttestationMismatch:       return "attestation-mismatch";
    case Status::InvalidPeerHold:           return "invalid-peer-hold";
    case Status::PeerCommitOverflow:        return "peer-commit-overflow";
    case Status::InvalidTicket:             return "invalid-ticket";
    case Status::InvalidCapacity:           return "invalid-capacity";
    case Status::StaleTimestamp:            return "stale-timestamp";
    case Status::CaptureMismatch:           return "capture-mismatch";
    case Status::ProcessChanged:            return "process-changed";
    case Status::JobChanged:                return "job-changed";
    case Status::LimitChanged:              return "limit-changed";
    case Status::RankCountChanged:          return "rank-count-changed";
    case Status::ReservationJobMismatch:    return "reservation-job-mismatch";
    case Status::NotPreflighted:            return "not-preflighted";
    case Status::AlreadyTerminated:         return "already-terminated";
    case Status::WrongStage:                return "wrong-stage";
    case Status::ContainmentLost:           return "containment-lost";
    case Status::AttestationLost:           return "attestation-lost";
    }
    return "unknown";
}

inline constexpr Category status_category(Status s) noexcept {
    switch (s) {
    case Status::Ok:
        return Category::Ok;
    case Status::NotInJob:
        return Category::Absence;
    case Status::MissingIdentity:
    case Status::MissingTimestamp:
    case Status::UnknownMembership:
    case Status::UnreadCommit:
    case Status::UnreadLimits:
    case Status::UnverifiedAttestation:
    case Status::UnverifiedGuarantee:
    case Status::MissingJobId:
        return Category::Unverified;
    case Status::UnsupportedRankCount:
    case Status::UnsupportedUncappedJob:
    case Status::UnsupportedProcessOnlyJob:
    case Status::UnsupportedZeroLimit:
    case Status::UnsupportedNestedJob:
        return Category::Unsupported;
    case Status::Inconsistent:
    case Status::CommitOverflow:
    case Status::LimitOverflow:
    case Status::AttestationMismatch:
    case Status::InvalidPeerHold:
    case Status::PeerCommitOverflow:
    case Status::InvalidTicket:
    case Status::InvalidCapacity:
        return Category::Malformed;
    case Status::StaleTimestamp:
    case Status::CaptureMismatch:
        return Category::Stale;
    case Status::ProcessChanged:
    case Status::JobChanged:
    case Status::LimitChanged:
    case Status::RankCountChanged:
    case Status::ReservationJobMismatch:
        return Category::Changed;
    case Status::NotPreflighted:
    case Status::AlreadyTerminated:
    case Status::WrongStage:
    case Status::ContainmentLost:
    case Status::AttestationLost:
        return Category::Lost;
    }
    return Category::Malformed;
}

inline constexpr const char* status_detail(Status s) noexcept {
    switch (s) {
    case Status::Ok:
        return "verified single-job scheduler containment intact";
    case Status::NotInJob:
        return "process is outside any Windows job; W5 requires scheduler containment with a finite job memory limit";
    case Status::MissingIdentity:
        return "cannot read current process PID and full creation FILETIME";
    case Status::MissingTimestamp:
        return "steady clock timestamp unavailable for threaded job observation";
    case Status::UnknownMembership:
        return "IsProcessInJob failed; Windows job membership is unknown";
    case Status::UnreadCommit:
        return "GetProcessMemoryInfo failed; private process commitment is unread";
    case Status::UnreadLimits:
        return "QueryInformationJobObject failed; innermost job memory limits are unread";
    case Status::UnverifiedAttestation:
        return "observed finite local Windows job limit, but trusted external scheduler attestation "
               "(single non-nested job depth, non-reused incarnation, aggregate job commitment, "
               "bounded peer hold, and continuous containment) is absent";
    case Status::UnverifiedGuarantee:
        return "scheduler attestation does not certify continuous containment and limit stability";
    case Status::MissingJobId:
        return "scheduler attestation lacks a nonzero non-reused job incarnation";
    case Status::UnsupportedRankCount:
        return "W5 threaded containment supports only TP2 or TP4 rank layouts";
    case Status::UnsupportedUncappedJob:
        return "Windows job sets no aggregate job memory limit; uncapped jobs are unsupported for W5";
    case Status::UnsupportedProcessOnlyJob:
        return "Windows job sets only a process memory limit; W5 requires a finite aggregate job memory limit";
    case Status::UnsupportedZeroLimit:
        return "active Windows job or process memory limit is zero; W5 requires a positive finite limit";
    case Status::UnsupportedNestedJob:
        return "nested Windows jobs (depth > 1) are unsupported for W5";
    case Status::Inconsistent:
        return "contradictory Windows job membership and limit or attestation fields";
    case Status::CommitOverflow:
        return "process private commitment exceeds signed 64-bit byte range";
    case Status::LimitOverflow:
        return "active Windows job or process memory limit exceeds signed 64-bit byte range";
    case Status::AttestationMismatch:
        return "scheduler attestation contradicts observed process identity, job limits, or private commitment";
    case Status::InvalidPeerHold:
        return "scheduler peer commitment hold is negative";
    case Status::PeerCommitOverflow:
        return "combined external job commitment and peer hold overflows signed 64-bit bytes";
    case Status::InvalidTicket:
        return "admission capture carries no valid host-issued ticket";
    case Status::InvalidCapacity:
        return "admitted capacity contradicts the anchored job limit, backing, or commitment invariants";
    case Status::StaleTimestamp:
        return "threaded job observation timestamp is stale or replayed";
    case Status::CaptureMismatch:
        return "captured threaded job epoch or timestamp disagrees with the live admission capture";
    case Status::ProcessChanged:
        return "process PID or creation FILETIME changed after preflight";
    case Status::JobChanged:
        return "scheduler job incarnation changed after preflight";
    case Status::LimitChanged:
        return "Windows job or process memory limit changed after preflight";
    case Status::RankCountChanged:
        return "threaded rank count disagrees with the preflight anchor";
    case Status::ReservationJobMismatch:
        return "live ledger reservation job incarnation disagrees with the preflight anchor";
    case Status::NotPreflighted:
        return "threaded job evidence lifecycle was not preflighted before admission";
    case Status::AlreadyTerminated:
        return "threaded job evidence lifecycle is terminal and cannot be reused or retried";
    case Status::WrongStage:
        return "threaded job evidence lifecycle transition invoked out of order";
    case Status::ContainmentLost:
        return "Windows job membership was lost or became unreadable after preflight";
    case Status::AttestationLost:
        return "trusted scheduler attestation or containment guarantee was lost after preflight";
    }
    return "unrecognized threaded job evidence status";
}

struct Verdict {
    Status status = Status::NotPreflighted;
    Category category = Category::Lost;
    const char* detail = status_detail(Status::NotPreflighted);
    bool ok() const noexcept { return status == Status::Ok; }
    explicit operator bool() const noexcept { return ok(); }
};

inline constexpr Verdict make_verdict(Status s) noexcept {
    return {s, status_category(s), status_detail(s)};
}

// Header-only equivalent of rad::hb::min(Bytes::known(job_limit), process_limit)
// so standalone host tests need no rad_core linkage.
inline constexpr rad::hb::Bytes binding_limit(std::int64_t job_limit,
                                              rad::hb::Bytes process_limit) noexcept {
    if (job_limit < 0) return rad::hb::Bytes::unknown();
    if (process_limit.state == rad::hb::State::Unbounded)
        return rad::hb::Bytes::known(job_limit);
    if (process_limit.state == rad::hb::State::Known && process_limit.v >= 0)
        return rad::hb::Bytes::known(job_limit < process_limit.v ? job_limit : process_limit.v);
    return rad::hb::Bytes::unknown();
}

// Authoritative external scheduler attestation bound to a retained child handle
// and a single non-nested Windows job. Private constructors prevent production
// code from fabricating or injecting synthetic attestations.
class Attestation {
    friend struct ThreadedProofTestAccess;
    friend class Lifecycle;
    friend class Observation;

    std::uint64_t id_ = 0;
    int depth_ = 0;
    bool scheduler_guarantee_ = false;
    card_job::Identity process_{};
    rad::hb::Bytes job_limit_{};
    rad::hb::Bytes process_limit_{};
    std::int64_t job_commit_ = -1;
    std::int64_t peer_hold_ = -1;

    Attestation() = default;
    Attestation(std::uint64_t id, int depth, bool guarantee, card_job::Identity process,
                rad::hb::Bytes job_limit, rad::hb::Bytes process_limit,
                std::int64_t job_commit, std::int64_t peer_hold) noexcept
        : id_(id), depth_(depth), scheduler_guarantee_(guarantee), process_(process),
          job_limit_(job_limit), process_limit_(process_limit),
          job_commit_(job_commit), peer_hold_(peer_hold) {}

public:
    std::uint64_t id() const noexcept { return id_; }
    int depth() const noexcept { return depth_; }
    bool scheduler_guarantee() const noexcept { return scheduler_guarantee_; }
    card_job::Identity process() const noexcept { return process_; }
    rad::hb::Bytes job_limit() const noexcept { return job_limit_; }
    rad::hb::Bytes process_limit() const noexcept { return process_limit_; }
    std::int64_t job_commit() const noexcept { return job_commit_; }
    std::int64_t peer_hold() const noexcept { return peer_hold_; }
};

// One point-in-time observation combining local Win32 OS reads with optional
// external scheduler attestation. Only a build pinned to the trusted
// single-child broker can collect live evidence.
class Observation {
    friend struct ThreadedProofTestAccess;
    friend class Lifecycle;

    std::uint64_t taken_ns_ = 0;
    card_job::Identity process_{};
    std::optional<std::uint64_t> private_usage_;
    card_job::Membership membership_ = card_job::Membership::Unknown;
    std::optional<card_job::Limits> innermost_;
    std::optional<Attestation> attestation_;

    // Only the in-capture reading is scoped. A preflight or post-grant
    // observation cannot be repurposed by restamping the machine.
    CaptureTicket ticket_{};
    std::shared_ptr<const Capture> scope_;
    Observation() = default;
    static Observation from_win32(const CaptureAsk* ask = nullptr, int initial_ranks = 0) noexcept {
        Observation o;
        if (ask) {
            o.ticket_ = ask->ticket;
            o.scope_ = ask->threaded;
        }
        using namespace std::chrono;
        const auto ns = duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
        o.taken_ns_ = ns > 0 ? static_cast<std::uint64_t>(ns) : 0;
        card_job::detail::Win32 os;
        o.process_ = os.identity();
        o.private_usage_ = os.private_usage();
        o.membership_ = os.membership();
        if (o.membership_ == card_job::Membership::Inside) o.innermost_ = os.innermost();
#if defined(BRL_BRT_W5_BROKER_SHA256)
        static threaded_broker::Channel channel;
        if (o.innermost_ && o.innermost_->representable() && o.private_usage_) {
            const auto receipt = channel.sample(BRL_BRT_W5_BROKER_SHA256, o.process_.pid,
                                                o.process_.created, o.innermost_->job, initial_ranks);
            // Only one process can ever occupy this fresh job during the
            // child's lifetime. No peer can claim future commitment.
            if (receipt && receipt->committed >= *o.private_usage_)
                o.attestation_ = Attestation(receipt->incarnation, 1, true, o.process_,
                    rad::hb::Bytes::known(static_cast<std::int64_t>(receipt->cap)),
                    rad::hb::Bytes::unbounded(), static_cast<std::int64_t>(receipt->committed), 0);
        }
#else
        (void)initial_ranks;
#endif
        return o;
    }

public:
    std::uint64_t taken_ns() const noexcept { return taken_ns_; }
    card_job::Identity process() const noexcept { return process_; }
    const std::optional<std::uint64_t>& private_usage() const noexcept { return private_usage_; }
    card_job::Membership membership() const noexcept { return membership_; }
    const std::optional<card_job::Limits>& innermost() const noexcept { return innermost_; }
    bool has_attestation() const noexcept { return attestation_.has_value(); }
};

struct Anchor {
    card_job::Identity process{};
    std::uint64_t job_id = 0;
    std::int64_t job_limit = 0;
    rad::hb::Bytes process_limit{};
    int rank_count = 0;
    std::uint64_t last_taken_ns = 0;
    CaptureTicket admitted_ticket{};

    bool valid() const noexcept {
        return process.pid != 0 && process.created != 0 && job_id != 0 &&
               job_limit > 0 && (rank_count == 2 || rank_count == 4) && last_taken_ns != 0 &&
               (process_limit == rad::hb::Bytes::unbounded() ||
                (process_limit.state == rad::hb::State::Known && process_limit.v > 0));
    }
};

// Shared, fail-closed threaded evidence lifecycle shared from launcher preflight
// through rank admission, setup, readiness, engine retirement, and final release.
// Production callers invoke only the *_live() methods, which sample real Win32
// state directly with no synthetic injection path. Any failure is terminal.
class Lifecycle {
    friend struct ThreadedProofTestAccess;

    mutable std::mutex mu_;
    Stage stage_ = Stage::Unchecked;
    Verdict last_ = make_verdict(Status::NotPreflighted);
    Anchor anchor_{};
    bool verified_before_admit_ = false;
    std::shared_ptr<Capture> capture_;

    static bool is_terminal(Stage s) noexcept {
        return s == Stage::Refused || s == Stage::Lost || s == Stage::Released;
    }

    static Status evaluate_single(const Observation& obs, int rank_count,
                                  std::int64_t& out_job_limit,
                                  rad::hb::Bytes& out_proc_limit) noexcept {
        if (rank_count != 2 && rank_count != 4) return Status::UnsupportedRankCount;
        if (!obs.process_.pid || !obs.process_.created) return Status::MissingIdentity;
        if (!obs.taken_ns_) return Status::MissingTimestamp;
        if (obs.membership_ == card_job::Membership::Unknown) return Status::UnknownMembership;
        if (obs.membership_ == card_job::Membership::Outside) {
            if (obs.innermost_.has_value() || obs.attestation_.has_value()) return Status::Inconsistent;
            if (!obs.private_usage_) return Status::UnreadCommit;
            if (!card_job::checked_bytes(*obs.private_usage_)) return Status::CommitOverflow;
            return Status::NotInJob;
        }
        if (obs.membership_ != card_job::Membership::Inside) return Status::Inconsistent;
        if (!obs.private_usage_) return Status::UnreadCommit;
        const auto priv = card_job::checked_bytes(*obs.private_usage_);
        if (!priv) return Status::CommitOverflow;
        if (!obs.innermost_) return Status::UnreadLimits;
        if (!obs.innermost_->representable()) return Status::LimitOverflow;
        const auto& lim = *obs.innermost_;
        const bool has_job = (lim.flags & JOB_OBJECT_LIMIT_JOB_MEMORY) != 0;
        const bool has_proc = (lim.flags & JOB_OBJECT_LIMIT_PROCESS_MEMORY) != 0;
        if (!has_job)
            return has_proc ? Status::UnsupportedProcessOnlyJob : Status::UnsupportedUncappedJob;
        if (lim.job == 0 || (has_proc && lim.process == 0)) return Status::UnsupportedZeroLimit;
        const std::int64_t local_job = static_cast<std::int64_t>(lim.job);
        const rad::hb::Bytes local_proc = has_proc
            ? rad::hb::Bytes::known(static_cast<std::int64_t>(lim.process))
            : rad::hb::Bytes::unbounded();
        if (!obs.attestation_) return Status::UnverifiedAttestation;
        const auto& att = *obs.attestation_;
        if (att.depth_ > 1) return Status::UnsupportedNestedJob;
        if (att.depth_ <= 0) return Status::UnverifiedAttestation;
        if (!att.scheduler_guarantee_) return Status::UnverifiedGuarantee;
        if (!att.id_) return Status::MissingJobId;
        if (att.process_ != obs.process_) return Status::AttestationMismatch;
        if (att.job_limit_ != rad::hb::Bytes::known(local_job) || att.process_limit_ != local_proc)
            return Status::AttestationMismatch;
        if (att.job_commit_ < *priv) return Status::AttestationMismatch;
        if (att.peer_hold_ < 0) return Status::InvalidPeerHold;
        const std::int64_t other_now = att.job_commit_ - *priv;
        if (other_now > INT64_MAX - att.peer_hold_) return Status::PeerCommitOverflow;
        out_job_limit = local_job;
        out_proc_limit = local_proc;
        return Status::Ok;
    }

    Status verify_against_anchor_locked(const Observation& obs, std::uint64_t min_strict_ns) noexcept {
        if (!anchor_.valid()) return Status::NotPreflighted;
        if (!obs.process_.pid || !obs.process_.created) return Status::MissingIdentity;
        if (obs.process_ != anchor_.process) return Status::ProcessChanged;
        if (!obs.taken_ns_) return Status::MissingTimestamp;
        if (obs.taken_ns_ <= min_strict_ns) return Status::StaleTimestamp;
        if (obs.membership_ == card_job::Membership::Outside ||
            obs.membership_ == card_job::Membership::Unknown)
            return Status::ContainmentLost;
        if (obs.membership_ != card_job::Membership::Inside) return Status::Inconsistent;
        if (!obs.private_usage_) return Status::UnreadCommit;
        const auto priv = card_job::checked_bytes(*obs.private_usage_);
        if (!priv) return Status::CommitOverflow;
        if (!obs.innermost_) return Status::UnreadLimits;
        if (!obs.innermost_->representable()) return Status::LimitOverflow;
        const auto& lim = *obs.innermost_;
        const bool has_job = (lim.flags & JOB_OBJECT_LIMIT_JOB_MEMORY) != 0;
        const bool has_proc = (lim.flags & JOB_OBJECT_LIMIT_PROCESS_MEMORY) != 0;
        if (!has_job || lim.job == 0 || (has_proc && lim.process == 0)) return Status::LimitChanged;
        const std::int64_t local_job = static_cast<std::int64_t>(lim.job);
        const rad::hb::Bytes local_proc = has_proc
            ? rad::hb::Bytes::known(static_cast<std::int64_t>(lim.process))
            : rad::hb::Bytes::unbounded();
        if (local_job != anchor_.job_limit || local_proc != anchor_.process_limit)
            return Status::LimitChanged;
        if (!obs.attestation_) return Status::AttestationLost;
        const auto& att = *obs.attestation_;
        if (att.depth_ > 1) return Status::UnsupportedNestedJob;
        if (att.depth_ <= 0 || !att.scheduler_guarantee_ || !att.id_) return Status::AttestationLost;
        if (att.id_ != anchor_.job_id) return Status::JobChanged;
        if (att.process_ != anchor_.process) return Status::ProcessChanged;
        if (att.job_limit_ != rad::hb::Bytes::known(anchor_.job_limit) ||
            att.process_limit_ != anchor_.process_limit)
            return Status::LimitChanged;
        if (att.job_commit_ < *priv) return Status::AttestationMismatch;
        if (att.peer_hold_ < 0) return Status::InvalidPeerHold;
        const std::int64_t other_now = att.job_commit_ - *priv;
        if (other_now > INT64_MAX - att.peer_hold_) return Status::PeerCommitOverflow;
        anchor_.last_taken_ns = obs.taken_ns_;
        return Status::Ok;
    }

    Verdict fail_locked(Stage next_stage, Status s) noexcept {
        if (capture_) capture_->revoke();
        stage_ = next_stage;
        last_ = make_verdict(s);
        return last_;
    }

    Verdict preflight(const Observation& obs, int rank_count) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (stage_ != Stage::Unchecked)
            return fail_locked(is_terminal(stage_) ? stage_ : Stage::Lost, Status::AlreadyTerminated);
        std::int64_t job_lim = 0;
        rad::hb::Bytes proc_lim{};
        const Status s = evaluate_single(obs, rank_count, job_lim, proc_lim);
        if (s != Status::Ok) return fail_locked(Stage::Refused, s);
        anchor_.process = obs.process_;
        anchor_.job_id = obs.attestation_->id_;
        anchor_.job_limit = job_lim;
        anchor_.process_limit = proc_lim;
        anchor_.rank_count = rank_count;
        anchor_.last_taken_ns = obs.taken_ns_;
        anchor_.admitted_ticket = {};
        stage_ = Stage::Preflighted;
        last_ = make_verdict(Status::Ok);
        return last_;
    }

    Verdict verify_before_admit(const Observation& obs, int rank_count) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (stage_ == Stage::Unchecked) return fail_locked(Stage::Lost, Status::NotPreflighted);
        if (is_terminal(stage_)) return fail_locked(stage_, Status::AlreadyTerminated);
        if (stage_ != Stage::Preflighted) return fail_locked(Stage::Lost, Status::WrongStage);
        if (rank_count != anchor_.rank_count) return fail_locked(Stage::Lost, Status::RankCountChanged);
        const Status s = verify_against_anchor_locked(obs, anchor_.last_taken_ns);
        if (s != Status::Ok) return fail_locked(Stage::Lost, s);
        verified_before_admit_ = true;
        last_ = make_verdict(Status::Ok);
        return last_;
    }

    // Use a single local sample for both projections. Two separate OS reads
    // cannot establish equality of private usage, limits or the sample stamp.
    struct Sample final : MachineOs {
        std::uint64_t stamp = 0;
        MemReading mem;
        std::int64_t priv = -1;
        JobReading limits;
        std::uint64_t now_ns() override { return stamp; }
        MemReading memory() override { return mem; }
        std::int64_t process_commit() override { return priv; }
        JobReading job() override { return limits; }
    };

    Verdict capture(const CaptureAsk& ask, const rad::hb::Snapshot& process, PoolBacking backing,
                    const Observation& obs, MemReading mem, LiveMachine* out) {
        std::lock_guard lock(mu_);
        if (is_terminal(stage_)) return fail_locked(stage_, Status::AlreadyTerminated);
        if (stage_ != Stage::Preflighted || !verified_before_admit_)
            return fail_locked(Stage::Lost, Status::WrongStage);
        if (!ask.threaded || !ask.ticket.id || ask.ticket != ask.threaded->ticket_)
            return fail_locked(Stage::Lost, Status::InvalidTicket);
        if (obs.ticket_ != ask.ticket || obs.scope_ != ask.threaded)
            return fail_locked(Stage::Lost, Status::CaptureMismatch);
        if (!out || backing != PoolBacking::HipMalloc || process.selected != anchor_.rank_count)
            return fail_locked(Stage::Lost, Status::InvalidCapacity);
        const auto status = verify_against_anchor_locked(obs, anchor_.last_taken_ns);
        if (status != Status::Ok) return fail_locked(Stage::Lost, status);

        // The anchor check covers the full PID/creation pair, both active
        // limits, signed ranges, membership, attested totals and peer hold.
        const auto& a = *obs.attestation_;
        Sample os;
        os.stamp = obs.taken_ns_;
        os.mem = mem;
        os.priv = static_cast<std::int64_t>(*obs.private_usage_);
        os.limits.state = JobRead::Limits;
        os.limits.limit.in_job = true;
        os.limits.limit.job = anchor_.job_limit;
        if (anchor_.process_limit.state == rad::hb::State::Known)
            os.limits.limit.process = anchor_.process_limit.v;
        LiveMachine m;
        if (!read_live_machine(ask, process, backing, os, &m, nullptr) ||
            m.machine.job_object != binding_limit(anchor_.job_limit, anchor_.process_limit) ||
            m.machine.process_commit != os.priv || m.machine.taken_ns != obs.taken_ns_)
            return fail_locked(Stage::Lost, Status::InvalidCapacity);
        const ThreadedJob job{a.id_, ask.ticket.epoch, obs.taken_ns_, a.depth_, a.scheduler_guarantee_,
                              a.job_limit_, a.process_limit_, a.job_commit_, a.peer_hold_};
        if (!ask.threaded->seal(m, job)) return fail_locked(Stage::Lost, Status::CaptureMismatch);
        capture_ = ask.threaded;
        m.threaded = capture_;
        *out = std::move(m);
        stage_ = Stage::Captured;
        return last_ = make_verdict(Status::Ok);
    }

    friend class ::brl::brt::RankProbe;
    [[nodiscard]] Verdict capture_live(const CaptureAsk& ask, const rad::hb::Snapshot& process,
                                       PoolBacking backing, LiveMachine* out) {
        {
            std::lock_guard lock(mu_);
            if (stage_ == Stage::Unchecked) return fail_locked(Stage::Lost, Status::NotPreflighted);
            if (is_terminal(stage_)) return fail_locked(stage_, Status::AlreadyTerminated);
            if (stage_ != Stage::Preflighted || !verified_before_admit_)
                return fail_locked(Stage::Lost, Status::WrongStage);
        }
        const auto obs = Observation::from_win32(&ask);
        return capture(ask, process, backing, obs, WindowsMachineOs{}.memory(), out);
    }

    Verdict accept_admit(CaptureTicket ticket, const Capacity& capacity,
                         const Observation& after) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (stage_ == Stage::Unchecked) return fail_locked(Stage::Lost, Status::NotPreflighted);
        if (is_terminal(stage_)) return fail_locked(stage_, Status::AlreadyTerminated);
        if (stage_ != Stage::Captured || !capture_) return fail_locked(Stage::Lost, Status::WrongStage);
        if (!ticket.id) return fail_locked(Stage::Lost, Status::InvalidTicket);
        if (capacity.epoch != ticket.epoch) return fail_locked(Stage::Lost, Status::CaptureMismatch);
        const auto& cj = capacity.threaded_job;
        const auto& cm = capacity.machine;
        if (!cj.id) return fail_locked(Stage::Lost, Status::AttestationLost);
        if (cj.id != anchor_.job_id) return fail_locked(Stage::Lost, Status::JobChanged);
        if (cj.depth > 1) return fail_locked(Stage::Lost, Status::UnsupportedNestedJob);
        if (cj.depth != 1 || !cj.scheduler_guarantee)
            return fail_locked(Stage::Lost, Status::AttestationLost);
        if (cj.epoch != ticket.epoch) return fail_locked(Stage::Lost, Status::CaptureMismatch);
        if (!cj.taken_ns || !cm.taken_ns || cj.taken_ns != cm.taken_ns)
            return fail_locked(Stage::Lost, Status::CaptureMismatch);
        // capture() already advanced the anchor strictly. Only its exact
        // stamp may return, followed by a strictly newer post-grant sample.
        if (cj.taken_ns != anchor_.last_taken_ns)
            return fail_locked(Stage::Lost, Status::StaleTimestamp);
        if (cj.job_limit != rad::hb::Bytes::known(anchor_.job_limit) ||
            cj.process_limit != anchor_.process_limit)
            return fail_locked(Stage::Lost, Status::LimitChanged);
        if (cm.job_object != binding_limit(anchor_.job_limit, anchor_.process_limit))
            return fail_locked(Stage::Lost, Status::InvalidCapacity);
        if (cm.selected != anchor_.rank_count)
            return fail_locked(Stage::Lost, Status::RankCountChanged);
        if (capacity.pool_backing != PoolBacking::HipMalloc ||
            cm.process_commit < 0 || cj.job_commit < cm.process_commit)
            return fail_locked(Stage::Lost, Status::InvalidCapacity);
        if (cj.peer_hold < 0) return fail_locked(Stage::Lost, Status::InvalidPeerHold);
        if ((cj.job_commit - cm.process_commit) > INT64_MAX - cj.peer_hold)
            return fail_locked(Stage::Lost, Status::PeerCommitOverflow);
        if (!capture_->granted(ticket, capacity))
            return fail_locked(Stage::Lost, Status::CaptureMismatch);
        const Status s = verify_against_anchor_locked(after, cj.taken_ns);
        if (s != Status::Ok) return fail_locked(Stage::Lost, s);
        capture_.reset();
        anchor_.admitted_ticket = ticket;
        stage_ = Stage::Admitted;
        last_ = make_verdict(Status::Ok);
        return last_;
    }

    Verdict verify_setup(const Observation& obs) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (is_terminal(stage_)) return fail_locked(stage_, Status::AlreadyTerminated);
        if (stage_ != Stage::Admitted) return fail_locked(Stage::Lost, Status::WrongStage);
        const Status s = verify_against_anchor_locked(obs, anchor_.last_taken_ns);
        if (s != Status::Ok) return fail_locked(Stage::Lost, s);
        last_ = make_verdict(Status::Ok);
        return last_;
    }

    Verdict verify_ready(const Observation& obs, std::uint64_t reservation_job_id) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (is_terminal(stage_)) return fail_locked(stage_, Status::AlreadyTerminated);
        if (stage_ != Stage::Admitted) return fail_locked(Stage::Lost, Status::WrongStage);
        if (!reservation_job_id || reservation_job_id != anchor_.job_id)
            return fail_locked(Stage::Lost, Status::ReservationJobMismatch);
        const Status s = verify_against_anchor_locked(obs, anchor_.last_taken_ns);
        if (s != Status::Ok) return fail_locked(Stage::Lost, s);
        stage_ = Stage::Ready;
        last_ = make_verdict(Status::Ok);
        return last_;
    }

    Verdict verify_engine_release(const Observation& obs) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (is_terminal(stage_)) return fail_locked(stage_, Status::AlreadyTerminated);
        if (stage_ != Stage::Admitted && stage_ != Stage::Ready)
            return fail_locked(Stage::Lost, Status::WrongStage);
        const Status s = verify_against_anchor_locked(obs, anchor_.last_taken_ns);
        if (s != Status::Ok) return fail_locked(Stage::Lost, s);
        stage_ = Stage::EngineReleased;
        last_ = make_verdict(Status::Ok);
        return last_;
    }

    Verdict verify_final_release(const Observation& obs) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (is_terminal(stage_)) return fail_locked(stage_, Status::AlreadyTerminated);
        if (stage_ != Stage::EngineReleased) return fail_locked(Stage::Lost, Status::WrongStage);
        const Status s = verify_against_anchor_locked(obs, anchor_.last_taken_ns);
        if (s != Status::Ok) return fail_locked(Stage::Lost, s);
        stage_ = Stage::Released;
        last_ = make_verdict(Status::Ok);
        return last_;
    }

public:
    Lifecycle() = default;
    ~Lifecycle() { if (capture_) capture_->revoke(); }
    Lifecycle(const Lifecycle&) = delete;
    Lifecycle& operator=(const Lifecycle&) = delete;

    [[nodiscard]] Verdict preflight_live(int rank_count) noexcept {
        return preflight(Observation::from_win32(nullptr, rank_count), rank_count);
    }
    [[nodiscard]] Verdict verify_before_admit_live(int rank_count) noexcept {
        return verify_before_admit(Observation::from_win32(), rank_count);
    }
    [[nodiscard]] Verdict accept_admit_live(CaptureTicket ticket, const Capacity& capacity) noexcept {
        return accept_admit(ticket, capacity, Observation::from_win32());
    }
    [[nodiscard]] Verdict verify_setup_live() noexcept {
        return verify_setup(Observation::from_win32());
    }
    [[nodiscard]] Verdict verify_ready_live(std::uint64_t reservation_job_id) noexcept {
        return verify_ready(Observation::from_win32(), reservation_job_id);
    }
    [[nodiscard]] Verdict verify_engine_release_live() noexcept {
        return verify_engine_release(Observation::from_win32());
    }
    [[nodiscard]] Verdict verify_final_release_live() noexcept {
        return verify_final_release(Observation::from_win32());
    }

    bool admitted_intact() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return stage_ == Stage::Admitted || stage_ == Stage::Ready;
    }
    Stage stage() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return stage_;
    }
    Verdict last_verdict() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return last_;
    }
    Anchor anchor() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return anchor_;
    }
};

// One process-lifetime threaded evidence lifecycle shared between the private
// launcher entry and RankEngine. Never reset or reused in the same process.
inline Lifecycle& process_lifecycle() noexcept {
    static Lifecycle instance;
    return instance;
}

}  // namespace brl::brt::threaded_proof
#endif
