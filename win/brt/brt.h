/* brt.h -- Brilliance Runtime (BRT): the private Windows process host and its facade.
 *
 * One host per process, created at process entry, before
 * the first device call. It owns device binding, the process lifecycle (start, drain,
 * quiesce) and the session ledger. W2 gives the ledger its account (ledger.h): per-session
 * reservations by rank and card, generations, pending retirements, admission on fresh capacity and
 * loans of realized backing with their recall fences, all under the host's one lock.
 * Device binding lives in win/brt/device_binding.cpp and owns the one Windows dispatch table.
 *
 * Private to the engine. Only process entry points (core/main.cpp, tools/rad_convert.cpp), the
 * device gate in core/device/dispatch.cpp and win/tests include this header. It is not part of the
 * plugin SDK and no plugin may link the object that implements it (win/cmake/RadWindows.cmake
 * refuses a module that does). No HIP: this header and win/brt/runtime.cpp compile as plain C++20.
 *
 * Nothing here is on the per-token path: the gate runs once, at device binding, and the
 * host is touched at process entry, session open/close, reservation, lending and recall,
 * retirement, and process exit only.
 *
 * LIVE ADMISSION. Host::admit_live is the production entry for a reservation: it takes one new
 * capture of the machine through a LiveSource (below) and binds that capture, and only that
 * capture, to one Ledger::reserve. The epoch and a capture ticket are taken under the host's lock
 * BEFORE any reading; the readings are taken with the lock released; the grant is made under the
 * lock again only while the host still runs and the epoch is still the one taken first. A missing,
 * failed, partial, mismatched or unknown mandatory reading refuses with its reason and grants
 * nothing. It is the only grant a host offers its callers: Host::plan, Host::dry_plan and
 * Host::dry_preflight decide on a caller's Capacity and grant nothing. A grant on a caller's
 * Capacity (the snapshot grant, Host::reserve_on_snapshot) is private: win/tests reach it, to
 * exercise the ledger through the host's lock and gate on hand-built readings, only through
 * HostTestAccess (below), a class this header declares and only win/tests/brt_test_access.h
 * defines. The compiler refuses every other caller, so production cannot grant on a Capacity it
 * did not capture (DESIGN Lifecycle 2: only open admits, after reading live resources), as long as
 * production code never defines or names HostTestAccess. brt_entry_inventory_test checks that, a
 * text check of the source tree outside win/tests that has its limits (it lists them).
 *
 * POLICY. Host::plan, Host::admit_live, Host::dry_plan, Host::dry_preflight and the snapshot grant
 * take the host-memory policy (rad::hb::Policy) their decision uses and hand it to the ledger
 * unchanged. Omitted, it is the default, so every existing call decides exactly as before. A
 * policy may only raise a guard: each field must be at least its default and at most
 * kPolicyCeiling, or the call is refused (weaker-policy, or invalid past the ceiling) before
 * anything is read or asked of the ledger. Each call copies the policy once, on entry, and
 * decides on that copy throughout, so a caller that changes its own object while a live capture
 * is read changes nothing. Host::dry_plan runs the dry plan (plan.h) on the host's own ledger
 * under the host's lock: it reads the ledger and grants nothing. Host::dry_preflight does the
 * same with no session (plan.h, dry_preflight): an estimate before any load leaves no session
 * record, generation or epoch change behind.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "brt/ledger.h"

namespace brl::brt {

/* The dry plan's types (brt/plan.h). Declared here so this header's includes do not change; a
 * caller of Host::dry_plan includes brt/plan.h. */
struct PlanInputs;
struct EngineInputs;
struct DryPlan;

/* The test-only accessor to the host's snapshot grant (Host::reserve_on_snapshot). Declared here
 * and defined only in win/tests/brt_test_access.h; production code must never define or name it. It
 * is an ordinary class, the same in every translation unit that sees it: no macro, no conditional
 * member and no second definition of Host. */
struct HostTestAccess;

/* The largest value Host accepts in any policy field. It is far above any real guard: a field past
 * it is a malformed policy (a wrapped or garbage value) and is refused, not decided on. hb's rooms
 * saturate at 0, so a stricter value up to it only refuses. */
inline constexpr std::int64_t kPolicyCeiling = std::int64_t{1} << 50;   /* 1 PiB */

// Fixed identity. Reject stale selector settings instead of silently changing
// execution under an old launcher. Rank agreement uses a separate wire identity.
enum class Impl : std::uint8_t { Brilliance = 3 };
inline constexpr const char* kSelectorEnv = "BRL_BRT_PRIVATE_IMPL";
inline constexpr const char* kRankRuntime = "BRL_BRT_RANK_RUNTIME";
struct Selection {
    Impl impl = Impl::Brilliance;
    std::string source = "default";
    std::string error;
};
Selection parse_selector(const char* value);
bool implemented(Impl impl, std::string* why);
const char* impl_name(Impl impl);

/* ------------------------------------------------------------------ the process host */

enum class State : std::uint8_t {
    Unstarted = 0,
    Starting,
    Running,
    Draining,
    Quiesced,   /* terminal after a clean or repeated stop: no device operation is legal */
    Failed,     /* terminal after a start that unwound: nothing it took is still held */
};
const char* state_name(State s);

/* The host's view of the operating system and the device gate, so a fake can stand in for both in
 * win/tests/brt_host_test.cpp. Every method is called with the host's lock held and in a fixed
 * order: start runs claim_instance, then freeze_process; a failed or later stop undoes them in
 * reverse (thaw_process, then release_instance), each undo only for a step that succeeded. */
class Platform {
public:
    virtual ~Platform() = default;
    /* One host per process: refuse a second host in the same process, even one from another copy
     * of this code in a different binary. */
    virtual bool claim_instance(std::string* why) = 0;
    virtual void release_instance() = 0;
    /* Freeze the process settings this host started with (the selection among them). Refuses when
     * the process has already reached the device: the selector would be decided too late. */
    virtual bool freeze_process(const Selection& sel, std::string* why) = 0;
    virtual void thaw_process() = 0;
};

/* ------------------------------------------------------------------ live readings */

/* One capture's identity. The host issues it, under its lock, before any reading: `epoch` is the
 * ledger epoch at that moment and `id` is never 0 and never reused in this host. The source copies
 * it into every reading it takes for that capture, so a reading kept from an earlier capture or a
 * plan (a cached Capacity) cannot be presented as this one. */
struct CaptureTicket {
    std::uint64_t id = 0;
    std::uint64_t epoch = 0;
    bool operator==(const CaptureTicket&) const = default;
};

namespace threaded_proof { class Capture; }

/* What one capture must read. `cards` are the PCI buses of the request's ranks that commit VRAM,
 * each once, in ascending order; empty when the request commits none (read_cards is then not
 * called). */
struct CaptureAsk {
    CaptureTicket    ticket;
    std::vector<int> cards;
    /* Only Host creates this one-use scope, and only for a private W5 request.
     * Equal ticket numbers in another host do not identify the same capture. */
    std::shared_ptr<threaded_proof::Capture> threaded{};
};

/* The readings, each stamped with the ticket it was taken for. Every byte figure defaults to
 * Unknown, so a field the source leaves unset refuses; it is never read as 0 or as unbounded. */
struct LiveMachine {
    CaptureTicket     ticket;
    rad::hb::Snapshot machine;   /* budget, visible cards, Available, commit, job object, override */
    /* How this process's card pools are allocated (ledger.h PoolBacking): VirtualMemory only when
     * the binding knows VMem::supported() is true for this process, HipMalloc when it is false.
     * Left Unknown it is carried to the Capacity as Unknown and charged as hipMalloc against a
     * binding job object (the stricter verdict); it is never guessed to be virtual memory. */
    PoolBacking       pool_backing = PoolBacking::Unknown;
    /* Echo of the sealed scope. Copying this alone supplies no evidence. */
    std::shared_ptr<const threaded_proof::Capture> threaded{};
};
struct LivePins {
    CaptureTicket  ticket;
    rad::hb::Bytes engine;       /* the engine's pins now; mandatory, Known */
    rad::hb::Bytes lib;          /* a kernel library's pins now; mandatory, Known */
};
struct LiveJobRoom {
    CaptureTicket  ticket;
    rad::hb::Bytes room;         /* Unbounded outside a process-per-card job; Known inside one */
};
struct LiveCards {
    CaptureTicket         ticket;
    std::vector<CardRoom> cards;   /* exactly the asked cards, each once, each Known */
};

/* The backend's live reads, supplied by the device binding; a fake in win/tests. The host calls
 * these WITHOUT its lock held, so a source may block, take its own locks and call back into the
 * host. Each call reads the machine NOW for the ask it is given: it must not answer from a value
 * read for an earlier capture or a plan. false (with *why) is a read failure; an exception is
 * treated as one. By default read_machine, read_pins and read_job_room precede read_cards.
 * The native card binding completes read_cards first so host readings include device setup.
 * Empty card asks skip read_cards. The first failure ends the capture.
 * Transferring a charge to the live reading during capture advances
 * the epoch and makes the capture stale. At UINT64_MAX the epoch saturates and an otherwise
 * valid admission with the same stamp fails with overflow. Cleanup remains available.
 *
 * The existing APIs each reading maps to on Windows:
 *   read_machine   hb::probe's fields as the live pin path uses them: the process's pin inputs
 *                  (device_pin_snapshot(): shared budget, visible and selected cards, override,
 *                  fixed for the process), with ram_avail, commit_avail, process_commit and
 *                  job_object read again now (os::mem_info, os::process_commit,
 *                  IsProcessInJob and QueryInformationJobObject). A failed job query is Unknown.
 *                  Restamp taken_ns and never reuse cached Available. Read pool_backing from
 *                  VMem::supported() for this process, as
 *                  admit_pool_commit reads it; Unknown when the binding cannot say
 *   read_pins      engine: the native backend's PinLedger::engine, read under its pin lock
 *                  (win/device/pin_ledger.h) through device_pin_counters(). The
 *                  engine's host admission charges rad_dev_alloc_totals' RAD_MEM_HOST_PINNED plus
 *                  RAD_MEM_HOST_MAPPED instead, and the binding takes one of the two, not both.
 *                  lib: PinLedger::lib, what a kernel library has reported pinning. Unknown when
 *                  the backend that holds that ledger is not the one running. Nothing reports
 *                  libr4d's pins today (PinLedger::lib has no writer), so a Known 0 here is
 *                  unreported, not measured: it covers no libr4d host or section mailbox
 *                  (ledger.h, "sections")
 *   read_job_room  Unbounded outside a process-per-card rank or for an explicit -1 limit.
 *                  Otherwise use the remaining pin room from Ctl::ledger_read (live_job_room.h).
 *                  Unknown on a failed read or an invalid limit. Drain readers before unlinking.
 *   read_cards     each asked bus mapped to its device (dev_pci_address), then the smaller of the
 *                  device's free figure and its DXGI local budget less usage, as card_has_room
 *                  computes them. A spent budget is Known 0. If neither source answers, the
 *                  card is Unknown and cannot back a grant (live_cards.h). */
class LiveSource {
public:
    virtual ~LiveSource() = default;
    virtual bool read_machine(const CaptureAsk& ask, LiveMachine* out, std::string* why) = 0;
    virtual bool read_pins(const CaptureAsk& ask, LivePins* out, std::string* why) = 0;
    virtual bool read_job_room(const CaptureAsk& ask, LiveJobRoom* out, std::string* why) = 0;
    virtual bool read_cards(const CaptureAsk& ask, LiveCards* out, std::string* why) = 0;
};

/* The outcome of Host::admit_live. `admission` is the ledger's verdict and grant on the capture,
 * or the capture's own refusal, with one of the ledger's codes or:
 *   capture-failed    a reading failed, threw, or returned a negative or malformed figure
 *   capture-mismatch  a reading carries another capture's ticket (cached or replayed)
 *   partial-capture   an asked card is missing or repeated, or a card not asked is returned
 *   unknown-pins      the engine's or a library's live pins are not a Known figure
 *   unknown-vram      an asked card's committable VRAM is not a Known figure
 * and stale-capacity (the epoch moved during the capture), not-running (the host stopped before
 * or during it), weaker-policy and invalid (the policy, refused before any reading), invalid
 * (committed VRAM on no identified card, or a rank whose committed VRAM is marked not recorded yet
 * carries a size, or a shared section fails section_identity_fault) and incomplete-request
 * (pins that are a lower bound, Request::pins_lower_bound,
 * or a rank whose committed VRAM is not recorded, RankNeed::vram_committed_known false, listed in
 * Admission::vram_unrecorded), each refused before any reading. A capture's pool backing is
 * carried to the Capacity as read; a value outside PoolBacking is capture-failed. Every refusal
 * grants nothing and leaves the ledger as it was. */
struct LiveAdmission {
    Admission     admission;
    CaptureTicket ticket;               /* the capture decided on; id 0 when none was taken */
    std::string   reading;              /* the reading a capture refusal names ("" otherwise) */
    bool          captured = false;     /* every mandatory reading arrived, matched and is Known */
    Capacity      capacity;             /* that capture, as decided on; the host keeps no copy */
};

class Host {
public:
    explicit Host(Platform& platform) : platform_(platform) {}
    Host(const Host&) = delete;
    Host& operator=(const Host&) = delete;
    ~Host();   /* stops, so a host never leaves a claim behind */

    /* Unstarted -> Running, or -> Failed with *why set and every step that succeeded undone in
     * reverse order. Only an Unstarted host can start: a second call is refused and changes
     * nothing. The selection must already be implemented (resolve() checks it). */
    bool start(const Selection& sel, std::string* why);

    /* A session for one engine. Refusal returns zero and optionally reports a code
     * (not-running or overflow). Successful opens issue consecutive ids from 1, never reused. */
    SessionId open_session(std::string* why, std::string* refusal_code = nullptr);
    /* Closes an open session to new reservations and loans, once; an unknown, closed, retiring or
     * abandoned id is reported ("is not open"), not fatal. A session that still holds reservations
     * or borrows a loan is Retiring, and stays charged, until each is retired or returned. */
    bool close_session(SessionId id, std::string* why = nullptr);

    /* ---- the ledger (ledger.h). Every call takes the host's lock; none touches the device.
     * Each decision takes `policy` (default: the default policy) and checks it first, after the
     * host's state: a field below its default is refused "weaker-policy", one past
     * kPolicyCeiling "invalid", and nothing is decided, read or granted. */

    /* Pure: what a grant would decide now. Refused ("not-running") unless Running. */
    Admission plan(SessionId id, const Request& req, const Capacity& fresh,
                   const rad::hb::Policy& policy = {}) const;
    /* The production admission: one new capture through `source`, then reserve on it. Under the
     * lock: refused unless Running, the policy is checked, refused unless the session is Open, an
     * incomplete request (pins that are a lower bound, or any rank -- of one or many -- whose
     * committed VRAM is not recorded) is refused, a VRAM commitment with no identified card
     * is refused, and the epoch and a new ticket are taken. Without the lock: the readings. Under the lock again: refused if the host no longer
     * runs, the capture is incomplete or not this ticket's, or the epoch moved; otherwise
     * Ledger::reserve on exactly that capture, with the policy as copied on entry. One call
     * reserves at most once; a refusal leaves nothing held. A stale refusal is retried by calling
     * again, which captures anew. */
    /* Snapshots the request and policy before invoking any source callback. */
    LiveAdmission admit_live(SessionId id, const Request& req, LiveSource& source,
                             std::uint64_t planned_generation = 0, const rad::hb::Policy& policy = {});
    /* The dry plan (plan.h, dry_plan) on this host's ledger, under its lock. Refused
     * ("not-running") unless Running, then the policy is checked; a refusal names the ledger's
     * generation and epoch and asks nothing of the ledger. Otherwise exactly plan.h's dry_plan on
     * the same arguments: it reserves nothing and changes no generation, epoch or total. `in` and
     * `snapshot` are read during the call only. */
    DryPlan dry_plan(SessionId id, const PlanInputs& in, const Capacity& snapshot,
                     const rad::hb::Policy& policy = {}) const;
    DryPlan dry_plan(SessionId id, const EngineInputs& in, const Capacity& snapshot,
                     const rad::hb::Policy& policy = {}) const;
    /* The dry preflight (plan.h, dry_preflight) on this host's ledger, under its lock: dry_plan as
     * an Open session would get it, with no session, so a Desktop, launcher or advisor estimate
     * opens none and leaves no record. Gated as dry_plan (not-running, then the policy). Records
     * nothing and grants nothing: the ledger's sessions, reservations, generation, epoch and
     * totals are the same after the call, and its request is granted only through admit_live on
     * an Open session. */
    DryPlan dry_preflight(const PlanInputs& in, const Capacity& snapshot,
                          const rad::hb::Policy& policy = {}) const;
    DryPlan dry_preflight(const EngineInputs& in, const Capacity& snapshot,
                          const rad::hb::Policy& policy = {}) const;
    /* One allocation event became real (Ledger::realize): keyed by reservation, rank and event,
     * named by its owner session, accepted once. Refused once the host has quiesced (no device
     * operation is legal then), and for a duplicate, a replay with altered arguments, another
     * session's reservation, a zero, negative or out-of-range argument, or a rolled-back or
     * retired reservation; a refusal changes nothing. */
    bool realize(const Realization& rz, std::string* why = nullptr);
    /* Reservation `id`'s view of a section became real, completed by session `by` through its own
     * reservation, which holds a reference on `key` with this `incarnation` (Reservation::sections
     * in view()); each sharer completes its own view, once. Refused once the host has quiesced, for
     * another session's reservation, and for a stale or duplicate callback (Ledger::realize_section). */
    bool realize_section(Caller by, ReservationId id, const std::string& key, std::uint64_t incarnation,
                         std::string* why = nullptr);
    /* Give back unused misc or pageable bytes of a grant (Ledger::release_unused): the loader
     * allowance and relayout scratch after load, a declined RAM store. Allowed in any state, like
     * rollback and retire: it only lowers a charge. */
    bool release_unused(const UnusedRelease& rel, std::string* why = nullptr);
    /* The automatic checkpoint store opened: its exact size against the upper bound its grant
     * tagged (Ledger::reconcile_checkpoint_bound; ledger.h, CHECKPOINT BOUND), realized and the rest
     * given back in one step, once, under the host's lock. A positive size makes bytes real, so it
     * is refused once the host has quiesced, as realize() is; a genuine zero only gives the bound
     * back and is allowed in any state, as release_unused() is. An Unknown or Unbounded size is
     * refused in every state. Owner-, generation-, rank- and event-checked; a refusal changes
     * nothing. */
    bool reconcile_checkpoint_bound(const CheckpointReconcile& c, std::string* why = nullptr);
    /* Part of a line's realized backing was freed after its last reader drained (Ledger::unback):
     * owner-checked, once per event, never past what is realized and not lent, never a credit.
     * Allowed in any state, like retire: an engine that drains late after a stop still frees. */
    bool unback(const Unback& u, std::string* why = nullptr);
    /* Undo a partial setup of `by`'s own reservation. On success needs_retire, if supplied,
     * is set under the Host lock to whether this reservation still requires retire().
     * It is unchanged on refusal. A mapped view or reserved address range alone can require
     * retirement. Neither result proves physical allocation or free. The binding tracks both. */
    bool rollback(Caller by, ReservationId id, std::string* why = nullptr, bool* needs_retire = nullptr);
    /* Release `by`'s own reservation after its last reader; allowed in any state (a late retire
     * clears an abandoned session's record). Another session's retire is refused. */
    bool retire(Caller by, ReservationId id, std::string* why = nullptr);
    std::size_t retire_session(SessionId id);

    /* Loans of realized backing (ledger.h, LOANS and OWNERSHIP). lend is refused ("not-running")
     * unless Running, and ("not-owner") unless LoanRequest::session owns the reservation. A recall
     * begins only while Running or Draining, since it drains a borrower on the device, and only by
     * the lender. A completion is accepted in any state from the lender or the borrower, so a
     * recall the stop began can be completed late; a stale fence or a third session is refused
     * whatever the state. */
    LoanGrant   lend(const LoanRequest& req);
    bool        begin_recall(Caller by, LoanId id, RecallTicket* out, std::string* why = nullptr);
    std::size_t begin_recall_owner(Caller by, ReservationId owner, std::vector<RecallTicket>* out,
                                   std::string* why = nullptr);
    bool        complete_recall(Caller by, LoanId id, Fence fence, std::int64_t returned,
                                std::string* why = nullptr);
    /* An immutable picture for planning. All unsettled rows and the last
     * kClosedSessionWindow closures remain visible (View::discarded_sessions). */
    std::shared_ptr<const View> view() const;
    /* Read this BEFORE reading the machine, and stamp the Capacity with it. */
    std::uint64_t live_epoch() const;

    /* Running -> Draining -> Quiesced: new sessions, reservations and loans are refused from the
     * first transition; sessions still open or retiring that hold a reservation or borrow a loan
     * are marked abandoned (their count is returned through *abandoned) and their reservations
     * stay charged and recorded, since nothing here can show they were released; sessions that
     * hold and borrow nothing are closed; every outstanding loan is recalled under a new fence and
     * marked abandoned; the start steps are undone and the host is quiesced. It never
     * waits: draining the engines is their owners' work. Safe to repeat, from any state: a stop of
     * a Quiesced or Failed host changes nothing, and an Unstarted host becomes Quiesced (it can no
     * longer start). Always returns true. */
    bool stop(std::size_t* abandoned = nullptr);

    State       state() const;
    Selection   selection() const;
    std::size_t open_sessions() const;        /* Open only */
    std::size_t abandoned_sessions() const;   /* left by a stop still owing something, not yet cleared */

private:
    friend struct HostTestAccess;   /* win/tests only: the snapshot grant below */

    /* The snapshot grant: admission on a caller's Capacity, then the grant, for every rank and
     * section or none. Refused ("not-running") unless Running, then the policy is checked. Like
     * Ledger::reserve, refused for a stale or future epoch, committed VRAM without a usable card
     * reading, or an incomplete request (pins are a lower bound or committed VRAM is unknown).
     * plan() marks the last two instead.
     * Private: production grants only through admit_live, on a capture it took itself; tests reach
     * this through HostTestAccess. */
    Admission reserve_on_snapshot(SessionId id, const Request& req, const Capacity& fresh,
                                  std::uint64_t planned_generation = 0, const rad::hb::Policy& policy = {});
    void unwind_locked();

    Platform&               platform_;
    mutable std::mutex      mu_;
    State                   state_ = State::Unstarted;
    Selection               sel_;
    bool                    claimed_ = false;
    bool                    frozen_ = false;
    std::uint64_t           next_capture_ = 1;   /* guarded by mu_ */
    Ledger                  ledger_;   /* guarded by mu_ */
};

/* ------------------------------------------------------------------ the process entry */

/* Reject retired environment overrides and start the
 * process's one host on the real platform. Call first thing at every process entry that can reach
 * the device (radiance's main, its service and its rank processes run the same main) and in
 * host-only tools (rad-convert), before any other work. Returns false with *why set: the caller
 * prints it and exits 2 without touching the device. Repeating it in the same process is refused.
 * `who` names the entry in the reason ("radiance", "rad-convert"). */
bool process_bootstrap(const char* who, std::string* why);

/* Stop the process host. Idempotent; safe when bootstrap never ran or failed. */
void process_stop();

/* The process host, or nullptr before bootstrap. For diagnostics and tests. */
Host* process_host();

/* Called once by win/brt/device_binding.cpp before probing a device. Records that the device has been reached. When no host has started (a tool that has
 * no bootstrap of its own) the selector is resolved here for the first time; a non-default or
 * invalid value then ends the process with exit 2 and the reason on stderr, before any backend is
 * asked. A process that bootstrapped first passes straight through. */
void device_gate();

/* True once device_gate has run in this process. */
bool device_reached();

}  // namespace brl::brt
