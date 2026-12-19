/* ledger.h -- Brilliance Runtime (BRT) W2: the process host's session ledger.
 *
 * Every reservation a session
 * makes has one owner (process host, session, rank, card), one generation, one state and one release
 * point. The process host (brt.h, Host) holds the one Ledger of its process under its own lock; the
 * Ledger itself is a pure account with no lock, no clock, no OS call and no HIP, so a host test can
 * hand it any machine.
 *
 * WHAT IT COUNTS, AND WHAT IT LEAVES TO THE LIVE READING. The ledger holds only what a session has
 * been granted and has not yet made real ("held"). Once a byte is real -- a pin made through
 * rad_dev_alloc, a section registered, a store filled -- the engine calls realize() and the byte
 * leaves the ledger's charge: from then on it is in the live reading the next admission is given
 * (Capacity: the native backend's PinLedger fields for pins, Windows' Available for RAM, the card's
 * free VRAM). So no byte is counted twice, and this ledger does not duplicate the pin ledger
 * (win/device/pin_ledger.h): it never records a pin, only a grant not yet pinned.
 *
 *   pinned          page-locked host memory the session will pin: the process pin cap (hb::admit,
 *                   the same arithmetic as the live pin path and the planner), the job's pin room
 *                   in process per card, and host RAM (a pin is resident), each once
 *   pageable        ordinary RAM the session will allocate (RAM store, KV copies, checkpoints):
 *                   host RAM, system commit and, under the private rule below, job commit
 *   misc            loader transients and allowances, charged like pageable
 *   vram_committed  physical VRAM on the rank's card, checked against the card's free VRAM. A grant
 *                   (reserve()) needs one finite, non-negative Known reading for every card it commits
 *                   VRAM on. Committed VRAM on no identified card (-1), or on a card whose reading is
 *                   missing, Unknown, Unbounded (no finite figure), negative or given twice, is
 *                   refused and grants nothing. A dry estimate (plan()) decides the rest and lists
 *                   each such card in Admission::unverified_cards, with its reason, instead
 *                   (today's reference has no VRAM admission here, and a missing reading is never
 *                   read as zero or as room)
 *   vram_reserved   virtual address space on the card: recorded for ownership, never charged
 *                   against physical VRAM, so it needs no card reading and is granted on any card
 *   vram_pools      the card pools (weights pool and KV budget) as a commit charge, which is not the
 *                   card's room: WDDM charges a hipMalloc pool to the process's private commit, so
 *                   under a Windows job object it is charged against the job beside the pins, as
 *                   bring-up's admit_pool_commit does (job_limit_verdict). Charged when
 *                   Capacity::pool_backing is HipMalloc or Unknown. For VirtualMemory only the
 *                   private one-card rule below can charge it.
 *                   The same bytes as part of vram_committed, against a different limit, once each:
 *                   a rank whose committed VRAM and pools are both recorded and whose pools exceed
 *                   its committed VRAM is refused (invalid), in plan(), preflight() and reserve(),
 *                   and by Host::admit_live before any reading. A rank whose pools are not
 *                   recorded (RankNeed::vram_pools_known false) is refused under a binding job
 *                   object unless W2 excludes virtual pools, and keeps refusing such
 *                   admissions while its reservation is unreleased
 *   sections        named shared sections the ENGINE maps through the device table
 *                   (rad_dev_map_file: a shared n-gram table; rad_dev_map_shared: a PP2XTP2
 *                   section). Every mapping is a view of its own: the native backend makes a new
 *                   view, registers it with HIP and charges pin_reserve for it on every call, so
 *                   a realized view lands in PinLedger::engine (Capacity::engine_pinned) and in
 *                   the PPC job ledger once per view, while the physical bytes are resident once
 *                   however many views map them. So each reference (SectionRef) is charged its
 *                   own view's pin -- the process pin cap and the job's pin room -- until that
 *                   reference realizes its view, and the section's physical bytes -- host RAM
 *                   and commit -- are charged once, and only while no reference has a live view
 *                   (see SHARED SECTIONS). Released after the last reference retires. Each time
 *                   a key is charged afresh it is a new incarnation (never reused), so a key that
 *                   comes back after its last reference went is a different section to the ledger.
 *                   NOT libr4d's mailboxes. libr4d registers its PPC section mailboxes
 *                   (Local\Brilliance-<job>-...) and its host mailboxes with direct HIP calls that
 *                   no live counter reads: they are in neither PinLedger::engine nor ::lib (::lib
 *                   has no writer), nor in the PPC job ledger. The engine declares zero mailbox
 *                   bytes in its call to Ctl::agree_pins. Declared here, realize_section() would move
 *                   their bytes out of this ledger's charge into a reading that never shows them.
 *                   Never declare them as a SectionNeed, and assume no coverage of them anywhere in
 *                   this ledger, until a library reading that covers them is wired and tested;
 *                   until then only the live pin path's 2 GiB margin stands for them. The ledger
 *                   refuses one (invalid) in plan(), preflight() and reserve(), and Host::admit_live
 *                   before any reading (section_identity_fault): a SectionNeed whose origin says
 *                   LibraryMailbox, whatever its key, and any key in one of libr4d's mailbox name
 *                   forms (library_mailbox_key), whatever origin it claims. Nor any other key in the
 *                   Brilliance- namespace (brilliance_namespace_key) unless its caller states it is a
 *                   PP2XTP2 section (origin PipeSection, key Brilliance-pipe-...): the namespace
 *                   also holds the PPC job's objects (core/ppc/job.h; its -ctl control section is
 *                   never registered with HIP) and libref's host collective, so the name alone
 *                   cannot say the engine maps it
 *   external        a kernel library's own pins (libr4d) are not reserved here: the live reading
 *                   is to carry them (Capacity::lib_pinned). Today nothing reports them
 *                   (PinLedger::lib has no writer), so a lib reading of 0 is unreported, not
 *                   measured, and covers no libr4d mailbox or section. An admission charges them
 *                   in full, beside engine_pinned, as the engine's host admission does
 *                   (host_admit charges every pin the process holds); it also asks hb::admit with
 *                   the live pin path's allowance (the first kPinMarginBytes free) and keeps the
 *                   stricter verdict. The live pin path (pin_ledger.h) keeps its allowance
 *                   unchanged
 *   staging         the 1 GiB staging reserve is counted once a process by hb::admit, not per
 *                   session
 *
 * PRIVATE ONE-CARD JOB COMMIT (W3). Opt in only for an isolated process with a proven
 * job limit for this process (no unaccounted peers or outer limit). Supply the complete
 * possible ordinary device charge in vram_pools (card_spans::Result::job_hold, including
 * fallback and non-pool allocations). Neither virtual address space nor the separate
 * physical card bound is another job charge. While such a grant is present, even Retiring,
 * every admission covers held and requested pageable and misc bytes beside pins and the
 * device charge, regardless of the latest pool_backing. For ordinary overlapping requests
 * only the full physical device bound is conservative. Shared sections are unsupported.
 * Realize only after backing is visible to subsequent readings, including process_commit
 * for private bytes. Give every device job charge its own VramPools receipt. Keep unspent
 * obligations held. Settle or undo all allocations before rollback or retirement.
 *
 * PRIVATE THREADED JOB COMMIT (W5). TP2/TP4 only. Every physical byte
 * is ordinary, including rounded setup room outside the weights and KV pools.
 * VramPools remains the actual pool subset. Debit the greater pending amount
 * per line across the process, even through drain and staggered receipts.
 * A realization must already be visible to fresh process AND job readings.
 * Never transfer a charge on allocation intent. Retain every unused bound
 * until proven unnecessary and settle all ranks before rollback or retirement.
 * Every overlapping decision needs fresh scheduler evidence, including dry
 * decisions. W3 and W5 cannot certify one another's allocation contracts.
 *
 * ADMISSION. plan() reads an immutable View (the generation, epoch and held totals at one moment)
 * and reserves nothing. reserve() decides again on fresh capacity under the host's lock, whatever
 * the plan said: a plan from an older generation is revalidated, and a capacity read before the
 * latest transfer to live accounting is stale (realization or dropping an outstanding checkpoint
 * bound). Rollback and retirement of a private W3 or W5 grant also invalidate captures, once
 * per operation even with a checkpoint bound. The epoch saturates at UINT64_MAX. Even an equal
 * stamp then refuses as overflow in plan(), preflight() and reserve(), while completions and
 * cleanup remain possible.
 * A capacity stamped with an epoch AHEAD of the ledger's was not stamped from this ledger (another
 * ledger's, a wrapped or garbage value): it is refused as invalid, in plan() and preflight() too,
 * and never taken as the freshest reading. A request is admitted for all its ranks and sections or
 * for none. Every sum is checked: a request or a ledger whose committed VRAM on one card overflows
 * is refused (overflow) before any card is compared, never wrapped or ignored. Across grants, ranks
 * and cards, a request is refused (overflow) when, for any kind, what the process's unreleased lines
 * hold and have realized, its sections, and the request's own bytes would pass int64 -- address-only
 * vram_reserved and committed VRAM spread over several cards included -- so no total, held, section,
 * lent or recalling, can wrap in totals() or view().
 *
 * PREFLIGHT. preflight() is plan() for a session not opened yet: the same decision on the same
 * capacity, every check but the session's own, and nothing recorded -- no session, no reservation,
 * no generation or epoch change. A Desktop, launcher or advisor estimate uses it so that it leaves
 * no session record behind. It never grants: reserve() and the host's live admission still need an
 * Open session.
 *
 * DRY ESTIMATE AGAINST GRANT. plan() is a dry estimate and stays useful when an input is missing:
 * it decides every check it can and marks what it could not. reserve() grants only on complete
 * inputs. W5 requires complete evidence even for dry decisions. Otherwise
 * the two differ in exactly three places, and plan() marks all three:
 *   cards     committed VRAM on a card with no usable reading (see vram_committed): plan() lists it
 *             in unverified_cards and unverified_reasons; reserve() refuses (unknown-vram for a
 *             reading that is missing, Unknown or Unbounded; invalid for no identified card, a
 *             negative reading or one given twice), and its refusal lists the same cards
 *   pins      a request whose pins are a lower bound (Request::pins_lower_bound: the plan adapter
 *             had no checkpoint slot or host activation arena figure): plan() echoes the flag and
 *             decides on the pins it has; reserve() refuses it (incomplete-request). A request that
 *             records those pins, including as a known 0, or a raw request that never carried them,
 *             is not a lower bound
 *   vram      a rank whose committed VRAM is not recorded (RankNeed::vram_committed_known false:
 *             the plan adapter had no device figures for it, as bring-up leaves every rank of a
 *             multi-card or host-device load): plan() lists the rank in vram_unrecorded and decides
 *             the rest, with no card checked for it; reserve() refuses the request
 *             (incomplete-request), and Host::admit_live refuses it before any reading. Not
 *             recorded is never read as 0. A recorded 0 (known, 0 bytes), a rank that only
 *             reserves address space (vram_reserved) and a host-only rank (card -1, no VRAM) are
 *             complete and are granted as before
 * So "plan() admits" means "reserve() on the same reading would admit" only when the plan's
 * unverified_cards and vram_unrecorded are empty and its pins_lower_bound is false.
 *
 * COMPLETION. realize() and realize_section() are callbacks from the engine's setup, and a late or
 * repeated one must not complete someone else's grant, nor its own twice. A realization names its
 * owner session and one allocation event on one line (Realization: reservation, rank, event), and
 * each event completes once: the line keeps a receipt of it (Line::receipts), so a duplicated
 * callback, or a replay of the same event with another kind or amount, is refused and cannot move
 * a second share of the grant out of the ledger's charge while the live reading shows it once. A
 * grant made real in pieces (a store filled in chunks, a pool and its commit charge) names one
 * event per piece. There is no unkeyed realization. A section view completes only through a
 * reservation that is still unreleased, still holds a reference on that key, and names the
 * incarnation it was granted (Reservation::sections), and it completes that reference's own view,
 * once (SectionRef::mapped); a callback from a rolled-back or retired reservation, for an older
 * incarnation of a reused key, or for a reference whose view is already real is refused and
 * changes nothing: no epoch, no generation, no total. Another sharer's realization does not
 * complete this reference, and does not stop it from completing its own view.
 *
 * SHARED SECTIONS (decision B1 (a)): the pin is charged per reference, the RAM once per section.
 * For a section with `refs` references of which `mapped` have realized their view, pending =
 * refs - mapped, and the ledger charges (Totals):
 *   no view live (mapped 0)   the physical bytes once: sections_pinned (pin cap, job room, host
 *                             RAM, commit and job object, as a held pin is) or sections_pageable
 *                             (host RAM and commit), plus, for a pinned section, (pending - 1)
 *                             further views in section_views_pinned
 *   some view live            pending views in section_views_pinned; the physical bytes are in
 *                             Windows' Available already, and each live view in engine_pinned
 * section_views_pinned is a pin with no RAM of its own: it is charged against the process pin cap
 * and the job's pin room only. hb::admit has no input for a pin that takes no RAM (pins_still and
 * pins_new charge RAM, commit and the job object too, and pinned_now is not checked when a request
 * adds no pin), so the decision asks hb::admit twice, both unchanged: once as before with the
 * physical charges only (every host room exact), and, when any view is pending or requested, once
 * more with the views added as planned and new pins on a copy of the reading whose RAM, commit and
 * job-object rooms are Unbounded, which decides the pin cap alone. Either refusal refuses. A new
 * reference on a key this process already holds asks for its view's pin only (a pageable view asks
 * for nothing). Every sum is checked: totals() saturates a section charge at INT64_MAX rather than
 * wrap (a charge that cannot be counted never reads as room), and the decision refuses overflow.
 * Every verdict, a refusal by the view pass included, reports the physical pass's real RAM, commit
 * and job-object rooms with the view pass's room for pins laid over them.
 *
 * Extra views (the W2 review's F1). The physical pages are charged once, but the live pin path
 * does not know a view is of resident pages: pin_reserve asks hb::admit_pin for every view, and it
 * refuses (physical-now) unless Available at map time less its physical reserve (1 GiB) covers the
 * view's bytes. A view mapped while no other view of its section is live needs nothing more: its
 * section's bytes are among the physical charges the floor is kept above. Every further view -- a
 * requested reference on a key this process holds, a pending reference past the first while no
 * view is live, and every pending reference while one is -- needs that transient room, uncharged.
 * So while any such view is pending or requested, every admission (an unrelated one included) also
 * asks hb::admit_pin, unchanged, for the largest of them on the worst-case Available at its map
 * time: the reading's Available less every physical charge of the ledger and the request (all of
 * this process's grants made real). The physical reserve is the live path's default, which a
 * policy may raise and never lower; the pin cap is the view pass's. Refused physical-now, or
 * unknown-ram for an Unknown Available; an explicitly Unbounded Available stays unlimited. A
 * request with no extra view, pending or asked, never reads the physical reserve.
 *
 * Retirement order. Rollback keeps only references whose view is real (they wait for retire());
 * a pending reference rolled back or retired only lowers a charge. When the last live view's
 * reference retires while other references are still pending, the section's physical charge comes
 * back to the ledger at once with them: their mappings will need the bytes again, and Windows
 * gives them back to Available when the last view goes. Each pending reference then realizes its
 * own view as usual, which moves that charge out again and advances the epoch. The section change
 * alone does not advance the epoch. A reading taken while the view was live shows its pin and
 * RAM in use and is now charged them twice (conservative). A reading after the unmap is exact.
 * BINDING OBLIGATION (unconditional; the W2 review's F2): between the
 * engine's unmap of a live view and the release of its reference the live reading no longer shows
 * the bytes while the ledger still counts the view as live, so a grant decided in that window --
 * one that adds a pending sharer included -- undercounts the section's physical bytes, and no
 * epoch can recall it. The binding that wires sections therefore, for EVERY mapped reference and
 * whatever View shows, either
 *   (a) releases the reference under the host's lock -- retire(), or rollback() then retire() for
 *       a reference a rollback kept -- after the view's last reader has drained and BEFORE it
 *       unmaps the view (rad_dev_free(p, RAD_MEM_HOST_MAPPED)); releasing first only over-charges
 *       until the unmap, since the reading still shows the view and the ledger charges the bytes
 *       again for any pending sharer; or
 *   (b) holds the host's admissions (its lock, or a gate every grant passes) across both the unmap
 *       and the release, again only after the last reader has drained.
 * It never chooses the order from a sampled pending count (refs > mapped): the unmap is a device
 * call outside the host's lock, and a grant can add a pending sharer between the sample and the
 * unmap. Nothing in W2 calls the ledger from the device path; this is the condition the binding
 * that does must meet.
 *
 * OWNERSHIP. Every callback that changes a reservation or a loan names the session it acts for,
 * and the ledger refuses, changing nothing, when that is not a party to it: realize(),
 * realize_section(), release_unused(), unback(), rollback() and retire() only the reservation's own
 * session; lend(), begin_recall() and begin_recall_owner() only the owner reservation's session
 * (the lender recalls; a borrower cannot start a recall or lend what it borrows); complete_recall()
 * the lender or the borrower, the two parties to the loan, and nobody else. The session is a
 * Caller, an explicit type, so a session id cannot be passed where a reservation or loan id is
 * meant, or the reverse, without a compile error. Ownership is checked in every host state: a
 * late callback after a stop still names its party, and an abandoned session's record answers for
 * it. There is no unchecked variant of any of these calls. retire_session() and close() name the
 * session itself.
 *
 * SHRINK. A byte made real stays on its line's `realized` until unback() or retire(). The engine
 * frees part of a line without retiring it (KV flex_unback_above, the park's decommit,
 * xflex_give's decommit): once the last reader of those bytes has drained, it calls unback(),
 * which takes them off `realized` for good. unback() names its owner, its line, its kind and an
 * event that makes it single-use (Line::unbacks, the twin of Line::receipts), so a duplicate or a
 * replay with other arguments is refused; it takes at most what is realized and not lent (a lent
 * byte still has a reader, the borrower: recall it first), so `lent <= realized` always holds and
 * a later lend() cannot lend backing that is gone. It never adds to `held` or to any other line:
 * bytes given back are not a credit to make real again (grow by reserving again). It moves no
 * charge (the live reading drops by itself once the bytes are freed, and a reading taken before
 * that only shows more in use), so it advances the generation, never the epoch. Receipts and
 * lines survive it, so a realization replayed after a shrink is still a duplicate.
 *
 * GROW INCREMENTS. Every grow is a reservation of its own and is bounded by itself: what it may
 * lend, unback, roll back or retire is decided on its own lines, never pooled with another
 * increment's. A loan is on one line of one reservation. An engine loan that spans several
 * increments (the expert slab borrowing from the base KV carve and from a flex increment, or the
 * fleet share grown in steps) is recorded as one ledger loan per increment, each at most that
 * increment's realized and unlent bytes; growing the engine loan lends the delta from increments
 * with room, in a fixed order, and shrinking it recalls from the newest increment first. Before an
 * increment is unbacked or retired, its own loans are recalled (begin_recall_owner on that
 * increment); a short recall keeps the rest lent and so keeps it from being unbacked or retired,
 * and nothing is credited or unlocked for bytes that did not come back.
 *
 * RELEASE. A session closes to new reservations at close(). Its reservations stay charged until
 * the engine retires them (retire()): a pending free is still charged. rollback() undoes a
 * reservation whose setup failed part way: what was never made real is released at once, what was
 * made real waits for retire(). release_unused() gives back part of a grant that will never become
 * real while the rest of the reservation stays: the loader allowance (misc) and the relayout
 * scratch (pageable) once a load has finished, and a RAM store (pageable) declined after load. It
 * lowers only `held`, never what is realized or lent, and names its owner, its kind and a key that
 * makes it single-use, so a duplicate or replayed callback cannot free another hold on the same
 * line. A host that stops marks every session that still holds, lends or borrows anything
 * abandoned: its charges and records stay, as the diagnostic of what could not be released
 * safely, until a late retire() or recall completion clears them. A session that holds and borrows
 * nothing at the stop has nothing to release and is closed.
 *
 * CHECKPOINT BOUND (pins13.md R4). The automatic checkpoint store's size is known only after it
 * opens (configure_kv sizes it from live readings), so a grant can carry a provable upper bound for
 * it instead: RankNeed::checkpoint_pin_bound, a pin tagged as that bound and kept apart from the
 * rank's ordinary `pinned`. The grant charges it in full, exactly as a held pin, through every
 * check (plan(), preflight(), reserve(), the job's pin room, aggregate overflow): nothing is
 * charged less, and no other check changes. On the line it is the part checkpoint_bound of
 * held[Pinned]. Only reconcile_checkpoint_bound() completes it: given the store's exact size A
 * (a Known figure; 0 is a genuine zero, Unknown or Unbounded is refused), in one step and once, A
 * bytes become real (a receipt under its event, epoch and generation advance) and the remainder
 * bound - A is given back unused (released[Pinned]). A > bound is refused and widens nothing (an
 * invariant break: reserve again to grow). Untagged pins can never be released unused, the
 * ordinary realize() of Kind::Pinned takes only from held[Pinned] - checkpoint_bound, so no other
 * pin realizes the tagged bytes and the reconcile borrows from no other field; realized and lent
 * bytes are never touched. It names its owner, the generation that granted the reservation, the
 * rank and an event, and a duplicate, a replay with another size or event, another session's or
 * another grant's callback, and one after a rollback (which gives the unreconciled bound back with
 * the rest of what is held) or a retire are refused, changing nothing. A rank without a tagged
 * component behaves exactly as before.
 *
 * A store can be open before its size is reported. Rollback or direct retirement that drops one
 * or more outstanding bounds advances the epoch once per reservation, even with no other bytes
 * realized. A capture may have read Available before the open and pins after it. Only a fresh
 * reading can carry the store until free. The binding must finish or cancel any open before
 * dropping the bound and keep any surviving store visible to live readings until freed. Ordinary
 * allocations and mappings must be reported or undone before removing their pending holds.
 *
 * LOANS. A reservation's realized backing may be lent, in place, to a borrower on the same rank and
 * card: the KV cache's unheld blocks and the activation arena's idle top lend to the expert slab,
 * and VRAM the engine backed for the fleet's share is lent to the same slab. A loan moves no byte
 * and allocates nothing, so it changes no charge: the bytes stay realized on the owner's line, in
 * the live reading, counted once, and the loan only records who may read them (Line::lent, the
 * View's loans). What a loan pins down is release: the owner may not lend the same bytes twice,
 * nor retire while any loan on it is outstanding, because the borrower may still read them.
 * Taking a loan back is two steps, as the engine does it: begin_recall() issues a fresh retirement
 * fence, the engine drains the borrower (the slab's units go back to their host copies), and
 * complete_recall() with that fence reports how many bytes came back. A short or failed recall
 * returns only what came back and leaves the rest lent and still charged; nothing is freed on a
 * failure. A completion with an older fence, or for a loan already returned, is a stale callback
 * and is refused. Stop marks every loan abandoned, retaining an in-flight recall fence or
 * issuing one for a new recall. A short return consumes its fence even after stop.
 *
 * Nothing here is on the per-token path: the engine calls it at load, grow, lend, recall, park,
 * restore and close.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "os/host_budget.h"

namespace brl::brt {

using SessionId = std::uint64_t;       /* 0 is never a session */
using ReservationId = std::uint64_t;   /* 0 is never a reservation */
using LoanId = std::uint64_t;          /* 0 is never a loan */
using Fence = std::uint64_t;           /* 0 is never a fence */

/* The session a callback acts for (OWNERSHIP above). Explicit, and only constructible from a
 * SessionId on purpose: every id here is a plain integer, and a call such as retire(id, sid) with
 * the arguments swapped must not compile. */
struct Caller {
    SessionId session = 0;
    constexpr explicit Caller(SessionId s) : session(s) {}
};

/* ------------------------------------------------------------------ requests and capacity */

enum class Kind : std::uint8_t { Pinned = 0, Pageable, Misc, VramCommitted, VramReserved, VramPools };
inline constexpr std::size_t kKinds = 6;
const char* kind_name(Kind k);

/* What one rank of a session needs, in bytes. A kind at 0 creates nothing: a dense model with no
 * expert pool has no pinned line, and a rank whose needs are all 0 has no line at all. */
struct RankNeed {
    int          rank = 0;
    int          card = -1;   /* PCI bus of the rank's card (pci-bus:N); -1 for host-only needs */
    std::int64_t pinned = 0, pageable = 0, misc = 0, vram_committed = 0, vram_reserved = 0;
    /* The rank's weights pool and KV budget as a commit charge (Kind::VramPools; admit_pool_commit's
     * vram_weights_mib + vram_kv_mib). A caller that cannot say sets vram_pools_known false: that is
     * never read as 0 under a binding job object whose pools may be hipMalloc memory. */
    std::int64_t vram_pools = 0;
    bool         vram_pools_known = true;
    /* vram_committed is a recorded figure. A caller that cannot say how much VRAM the rank commits
     * (the plan adapter with no device figures for it) sets this false and vram_committed 0: that is
     * never read as 0. plan() lists the rank (Admission::vram_unrecorded) and decides the rest;
     * reserve() and Host::admit_live refuse the request (incomplete-request). False with a size is
     * invalid. True with 0 is a recorded zero: no card is asked for, like an address-only or a
     * host-only rank. */
    bool         vram_committed_known = true;
    /* An explicitly tagged UPPER BOUND on this rank's automatic checkpoint store pin (pins13.md
     * R4; CHECKPOINT BOUND below), separate from `pinned`. It is charged as a pin in full, against
     * every room `pinned` is (the pin cap, the job's pin room, host RAM, commit and the job object),
     * until reconcile_checkpoint_bound() names the store's exact size, once: that size is made real
     * and the rest of the bound given back in one step. Rollback and retirement may discard an
     * outstanding bound. realize() of Kind::Pinned takes only from `pinned`, release_unused() never
     * releases a pin, and a section never touches them. 0 (the default) is no tagged component and
     * the rank behaves exactly as before; negative is invalid. It is a bound, never a lower bound:
     * a request whose pins are a lower bound (Request::pins_lower_bound) is refused whatever it
     * tags. */
    std::int64_t checkpoint_pin_bound = 0;
};

/* Where a section comes from, as its caller knows it. The key alone cannot always say: a PP2XTP2
 * section (`Local\Brilliance-pipe-<job>-<tag>`, rad_pipe_link.h) and a libr4d mailbox
 * (`Local\Brilliance-<job>-...`, r4d_mbsec.h) share their first characters, and a PPC job may be
 * named anything in [A-Za-z0-9_.-], `pipe-...` included (`Local\Brilliance-pipe-x-ctl` is both PPC
 * job pipe-x's control section and PP2XTP2 job x's). So a key in the Brilliance- namespace is granted
 * only when its caller states PipeSection (section_identity_fault); outside it the key decides. */
enum class SectionOrigin : std::uint8_t {
    Unstated = 0,     /* decided by the key alone: granted only outside the Brilliance- namespace
                         (an n-gram table's key), refused (invalid) inside it */
    TableShare,       /* a shared n-gram table mapped through rad_dev_map_file; never a key in the
                         Brilliance- namespace (refused, invalid) */
    PipeSection,      /* a PP2XTP2 section mapped through rad_dev_map_shared: the only origin granted
                         in the Brilliance- namespace, and there only as Brilliance-pipe-... */
    LibraryMailbox,   /* a libr4d mailbox: never a SectionNeed, always refused (invalid) */
};

/* True when `key` has the form of a name libr4d gives its mailbox sections, which are registered
 * with direct HIP calls that no live counter reads (see "sections" above):
 *   Local\Brilliance-<job>-g<group>-w<world>-ar-<k>       a host mailbox instance (r4d_mbsec::name)
 *   Local\Brilliance-<job>-g<group>-w<world>-settle-<n>   a settle meeting (r4d_ar_entry.hip)
 *   Local\Brilliance-<job>-check-<n>                      the coherence check (r4d_ar_entry.hip)
 * <job> is any run without a backslash, the empty run included (libr4d's is 1-64 of [A-Za-z0-9_.-]:
 * a PPC job id, or p<pid>; matching an empty one too only refuses more, so
 * `Local\Brilliance--g0-w2-ar-1` matches), each number optionally signed. Matched without regard to
 * ASCII case, with the Local\ or Global\ prefix or none (an unprefixed name opens the same
 * session-local object): a key is refused if it could name one of those objects. The PP2XTP2
 * sections (`-rows`, `-tok`, `-ctl`), the PPC control section (`-ctl`) and the n-gram table's keys
 * end in no number and never match. */
bool library_mailbox_key(const std::string& key);

/* True when `key`, read as library_mailbox_key reads it (ASCII case ignored, an optional Local\ or
 * Global\ prefix), starts with `Brilliance-`: the namespace PP2XTP2 sections (Brilliance-pipe-...),
 * libr4d's mailboxes, the PPC job's objects (Brilliance-<job>-ctl and the rest, core/ppc/job.h) and
 * libref's host collective (Brilliance-<job>-hostcoll) share. A shared n-gram table's key is not in
 * it. Within it the name alone cannot say whose a key is. */
bool brilliance_namespace_key(const std::string& key);

/* A named shared section the engine maps through rad_dev_map_file or rad_dev_map_shared (a shared
 * n-gram table, a PP2XTP2 section), whose realized views the engine's pin reading shows, once per
 * view (SHARED SECTIONS above). Not a libr4d mailbox section (Local\Brilliance-<job>-...): no live
 * reading covers those (see "sections" above), so they are never declared here, and the ledger
 * refuses one (origin LibraryMailbox, or a key library_mailbox_key matches) as invalid, as it does
 * any other Brilliance- key not stated to be a PP2XTP2 section (section_identity_fault). */
struct SectionNeed {
    std::string   key;
    std::int64_t  bytes = 0;
    bool          pinned = true;   /* registered with HIP: a pin per view as well as resident RAM */
    SectionOrigin origin = SectionOrigin::Unstated;
};

/* Why `sec`'s key and origin can never be a shared section of this ledger, whatever any reading
 * says; "" when they may be granted. The one check plan(), preflight() and reserve() make (code
 * invalid) and Host::admit_live makes before any reading, in this order:
 *   - an empty key;
 *   - an origin that is not a SectionOrigin;
 *   - a libr4d mailbox: origin LibraryMailbox, or a key library_mailbox_key matches, whatever origin
 *     it claims (a typed claim never makes a library mailbox engine-made);
 *   - a key in the Brilliance- namespace (brilliance_namespace_key) unless its origin is PipeSection
 *     and the key, read the same way, starts with `Brilliance-pipe-` (rad_pipe_link.h's form). The
 *     name cannot decide such a key, so Unstated is refused there, and so are TableShare (an n-gram
 *     table is never named there) and PipeSection on a key of another form (the PPC control section
 *     Brilliance-<job>-ctl, libref's -hostcoll, ...).
 * A key outside the namespace (an n-gram table's) is decided as before, Unstated included. The size,
 * a key given twice and a size or pinning that differs from the mapped section stay the ledger's. */
std::string section_identity_fault(const SectionNeed& sec);

struct Request {
    std::string              what;   /* for refusals and diagnostics: "model X load", "grow KV" */
    std::vector<RankNeed>    ranks;
    std::vector<SectionNeed> sections;
    /* The pins above are a lower bound: an input they should include was not recorded (the plan
     * adapter's DryPlan::pins_lower_bound, a checkpoint slot or host activation arena figure).
     * plan() decides on them as a dry estimate; reserve() refuses (incomplete-request). False for
     * a request whose pins are complete, including one that records such a cost as a known 0, and
     * for a raw request that carries none of these costs. */
    bool                     pins_lower_bound = false;
    std::vector<std::string> pins_unrecorded;   /* the inputs not recorded, for the refusal's text */
    bool                     private_card_commit = false;   /* W3 only. Certifies the scope and bound above. */
    bool                     private_threaded_commit = false;  /* W5 only. No VMM exemption. */
};

/* Structural contract shared by the live rank owner and the ledger. */
bool threaded_commit_shape(const Request& req);

/* The ranks of `req` whose committed VRAM is not recorded (RankNeed::vram_committed_known false),
 * in request order. A rank named twice is the ledger's `invalid`, decided apart from this. */
std::vector<int> vram_unrecorded(const Request& req);

/* True when no reading can make `req` grantable: its pins are a lower bound (pins_lower_bound, or
 * a name in pins_unrecorded) or a rank's committed VRAM is not recorded. *why, when given, names
 * every input not recorded. Ledger::reserve and Host::admit_live refuse such a request
 * (incomplete-request), the live path before any reading; plan() decides it and marks both. */
bool incomplete_request(const Request& req, std::string* why);

/* One card's live reading. */
struct CardRoom {
    int           card = -1;   /* PCI bus */
    rad::hb::Bytes vram_free;   /* committable VRAM now; Unknown when not read. Only a Known,
                                 * non-negative figure, given once for its card, can admit
                                 * committed VRAM (Unbounded is no figure at all) */
};

/* How this process's card pools are allocated, which decides whether Windows charges them to its
 * private commit (win/os/job_limit.h, measured 2026-11-25): HipMalloc when HIP virtual memory is not
 * supported (!VMem::supported(): every pool of a process that sees more than one card, and every PPC
 * rank, which runs with BRILLIANCE_VMM=0 by default), VirtualMemory when it is. Unknown is charged
 * as HipMalloc. */
enum class PoolBacking : std::uint8_t { Unknown = 0, HipMalloc, VirtualMemory };

/* Trusted capture only. The scheduler owns one non-nested job and guarantees
 * membership, limits and the bound on additional peer consumption until drain.
 * job_commit includes process_commit exactly once. peer_hold covers additional
 * commitments by OTHER processes, never the holds tracked by this ledger.
 * Identity is a stable scheduler incarnation, not a PID or a raw handle value.
 * Default construction is deliberately insufficient for admission. */
struct ThreadedJob {
    std::uint64_t id = 0, epoch = 0, taken_ns = 0;
    int depth = 0;
    bool scheduler_guarantee = false;
    rad::hb::Bytes job_limit{}, process_limit{};  /* only process_limit may be explicitly Unbounded */
    std::int64_t job_commit = -1, peer_hold = -1;
};

/* The live reading an admission decides on. The caller reads Ledger::epoch() (Host::live_epoch())
 * FIRST, then the machine, and stamps the reading with that epoch. An older epoch is refused as
 * stale-capacity, a newer one (no ledger stamped it) as invalid. */
struct Capacity {
    rad::hb::Snapshot     machine;   /* budget, visible cards, Available, commit, job object, override.
                                      * job_object is the binding limit (JobMemoryLimit::binding(): the
                                      * smaller of the job's and the process's), process_commit this
                                      * process's private commit, which carries every realized pool */
    std::int64_t          engine_pinned = 0;   /* the native backend's PinLedger::engine, now */
    std::int64_t          lib_pinned = 0;      /* its PinLedger::lib: a kernel library's own pins, as
                                                * reported; nothing reports libr4d's today */
    rad::hb::Bytes        job_pin_room = rad::hb::Bytes::unbounded();   /* PPC job room; Unbounded outside a job */
    std::vector<CardRoom> cards;
    std::uint64_t         epoch = 0;
    PoolBacking           pool_backing = PoolBacking::Unknown;
    ThreadedJob           threaded_job{};
};

/* ------------------------------------------------------------------ the account's records */

enum class SessionState : std::uint8_t { Open = 0, Retiring, Closed, Abandoned };
enum class ResState : std::uint8_t { Held = 0, Retiring, Released };
const char* session_state_name(SessionState s);
const char* res_state_name(ResState s);

/* One allocation event made real (Ledger::realize): `bytes` of `kind` on `rank` of reservation `id`
 * are now in the live reading. Keyed by reservation, rank and event: each event completes once. */
struct Realization {
    SessionId     session = 0;   /* the owner: must be the reservation's own session */
    ReservationId id = 0;
    int           rank = 0;
    Kind          kind = Kind::Pinned;
    std::int64_t  bytes = 0;     /* at least 1, at most what the line still holds of `kind` */
    std::string   event;         /* names this allocation on the line, once: "weights-pool",
                                  * "kv-pool", "ram-store-fill-0", "ram-store-fill-1". One allocation
                                  * charged as two kinds (a hipMalloc pool's VramCommitted and its
                                  * VramPools commit charge) names one event per kind */
};

/* An accepted realization, kept on its line so a repeat of its event is recognized: a duplicate
 * (the same kind and amount) or a replay with altered arguments. */
struct RealizeReceipt {
    std::string  event;
    Kind         kind = Kind::Pinned;
    std::int64_t bytes = 0;
};

/* Part of a line's realized backing freed in place after its last reader drained (Ledger::unback):
 * KV flex_unback_above, a park decommit, xflex_give's decommit. Keyed by reservation, rank and
 * event, like a realization: each event takes effect once. */
struct Unback {
    SessionId     session = 0;   /* the owner: must be the reservation's own session */
    ReservationId id = 0;
    int           rank = 0;
    Kind          kind = Kind::VramCommitted;
    std::int64_t  bytes = 0;     /* at least 1, at most what the line has realized and not lent */
    std::string   event;         /* names this free on the line, once: "kv-flex-unback-3",
                                  * "park-decommit-1"; a hipMalloc pool freed as two kinds names one
                                  * event per kind, as its realization did */
};

/* An accepted unback, kept on its line so a repeat of its event is recognized. */
struct UnbackReceipt {
    std::string  event;
    Kind         kind = Kind::VramCommitted;
    std::int64_t bytes = 0;
};

struct Line {
    int rank = 0;
    int card = -1;
    std::array<std::int64_t, kKinds> held{};       /* granted, not yet real: charged by the ledger */
    std::array<std::int64_t, kKinds> realized{};   /* made real and still backed: charged by the
                                                    * live reading; unback() lowers it */
    std::array<std::int64_t, kKinds> lent{};       /* of realized: lent out now (Lent or Recalling);
                                                    * never charged again, never lent twice */
    bool vram_pools_unknown = false;               /* granted with its pools not recorded */
    std::array<std::int64_t, kKinds> released{};   /* granted and given back unused (release_unused):
                                                    * charged nowhere, kept for reports */
    std::vector<std::string>         released_keys;   /* each release_unused key, used once */
    std::vector<RealizeReceipt>      receipts;        /* each realize() event, accepted once; kept
                                                       * across unback() */
    std::array<std::int64_t, kKinds> unbacked{};   /* made real, then freed in place (unback()):
                                                    * charged nowhere, kept for reports */
    std::vector<UnbackReceipt>       unbacks;         /* each unback() event, accepted once */
    /* CHECKPOINT BOUND (ledger.h, below). checkpoint_bound is the part of held[Pinned] that is the
     * tagged upper bound not yet reconciled: 0 <= checkpoint_bound <= held[Pinned] always, and
     * realize() of Kind::Pinned takes at most held[Pinned] - checkpoint_bound. */
    std::int64_t checkpoint_bound = 0;
    std::int64_t checkpoint_bound_granted = 0;   /* the bound as granted; 0: no tagged component */
    std::string  checkpoint_event;               /* the accepted reconcile's event; "" before it */
    std::int64_t checkpoint_actual = -1;         /* its exact size (0 a genuine zero); -1 before it */
};

/* A reservation's reference on a shared section: the key, the incarnation it was granted, and
 * whether this reference's own view is real (realize_section() through this reservation). */
struct SectionRef {
    std::string   key;
    std::uint64_t incarnation = 0;
    bool          mapped = false;   /* this reference's view is in the live reading: its pin is no
                                     * longer charged here, and the section's RAM is resident */
};

struct Reservation {
    ReservationId            id = 0;
    SessionId                session = 0;
    std::uint64_t            generation = 0;   /* the ledger generation that granted it */
    ResState                 state = ResState::Held;
    std::string              what;
    std::vector<Line>        lines;
    std::vector<SectionRef>  sections;         /* sections this reservation holds a reference on;
                                                * realize_section() presents one of these */
    bool                     private_card_commit = false;  /* survives close and partial rollback */
    std::uint64_t            threaded_job_id = 0;  /* nonzero for W5 until retirement */
};

struct SessionRecord {
    SessionId                  id = 0;
    SessionState               state = SessionState::Open;
    std::uint64_t              opened_generation = 0;
    std::vector<ReservationId> reservations;
    std::uint64_t              closed_order = 0;   /* Host closure sequence, independent of generation */
};

struct Section {
    std::string   key;
    std::int64_t  bytes = 0;
    bool          pinned = true;
    int           refs = 0;     /* unreleased references, pending or mapped */
    int           mapped = 0;   /* of refs: references whose view is real (SectionRef::mapped);
                                 * 0 <= mapped <= refs. The physical bytes are in the live reading
                                 * while mapped > 0, and charged here while mapped == 0 */
    std::uint64_t incarnation = 0;   /* this charge of the key: never reused, never 0 */
};

/* Part of a grant that will never become real, given back (Ledger::release_unused). */
struct UnusedRelease {
    SessionId     session = 0;   /* the owner: must be the reservation's own session */
    ReservationId id = 0;
    int           rank = 0;
    Kind          kind = Kind::Misc;   /* Misc or Pageable only: no pin and no VRAM is given back here */
    std::int64_t  bytes = 0;     /* at least 1, at most what the line still holds of `kind` */
    std::string   key;           /* names this release on the line, once: "loader-misc",
                                  * "relay-scratch", "ram-store-declined" */
};

/* The exact size of a rank's automatic checkpoint store, against the upper bound its grant tagged
 * (RankNeed::checkpoint_pin_bound; Ledger::reconcile_checkpoint_bound). Keyed by owner session,
 * reservation, the generation that granted it, rank and event: one reconcile a tagged line, ever. */
struct CheckpointReconcile {
    SessionId      session = 0;              /* the owner: must be the reservation's own session */
    ReservationId  id = 0;
    std::uint64_t  granted_generation = 0;   /* Admission::generation of the grant (Reservation::generation) */
    int            rank = 0;
    rad::hb::Bytes actual;                   /* the store's exact pinned size, slot x n after it opened.
                                              * Known only: Unknown (the default) or Unbounded is
                                              * refused, never read as 0 or as the bound. A Known 0 is
                                              * a genuine zero (no store, or n = 0) */
    std::string    event;                    /* names the store's pin on the line, once:
                                              * "checkpoint-store" */
};

/* ------------------------------------------------------------------ loans */

/* Who lends, in the engine's terms (core/place/mover.h, Mover::Lender: the KV cache, the
 * activation arena, the fleet's share). Recorded for reports; the rules are the same. */
enum class LoanSource : std::uint8_t { Kv = 0, Arena, Fleet };
enum class LoanState : std::uint8_t { Lent = 0, Recalling };   /* a returned loan is removed */
const char* loan_source_name(LoanSource s);
const char* loan_state_name(LoanState s);

struct LoanRequest {
    SessionId     session = 0;    /* the lender: must be the owner reservation's own session */
    ReservationId owner = 0;      /* the reservation whose realized backing is lent */
    int           rank = 0;       /* the owner's line; the borrower is on the same rank and card */
    Kind          kind = Kind::VramCommitted;   /* Pinned, Pageable or VramCommitted: backing only */
    SessionId     borrower = 0;   /* the borrowing session (the owner's own, for its expert slab) */
    LoanSource    source = LoanSource::Kv;
    std::int64_t  bytes = 0;
};

struct Loan {
    LoanId        id = 0;
    ReservationId owner = 0;
    SessionId     owner_session = 0;
    SessionId     borrower = 0;
    int           rank = 0;
    int           card = -1;      /* the owner line's card */
    Kind          kind = Kind::VramCommitted;
    LoanSource    source = LoanSource::Kv;
    std::int64_t  bytes = 0;      /* still lent: the original less what recalls returned */
    std::uint64_t generation = 0; /* the ledger generation that granted it */
    Fence         fence = 0;      /* the current retirement fence: only it completes a recall */
    LoanState     state = LoanState::Lent;
    bool          abandoned = false;   /* a stop recalled it; only a late completion clears it */
};

/* The outcome of lend(). `code` is "" when granted, else not-running, unknown-reservation,
 * not-owner, not-held, unknown-session, session-closed, invalid or lent-out. */
struct LoanGrant {
    bool          ok = false;
    std::string   code;
    std::string   text;
    LoanId        id = 0;
    Fence         fence = 0;
    std::uint64_t generation = 0;
};

/* A recall in flight: complete_recall() needs both. */
struct RecallTicket {
    LoanId id = 0;
    Fence  fence = 0;
};

/* Totals of what the ledger itself charges (held, never realized), and, for reports only, what is
 * lent. Lent bytes are realized: they are in the live reading and are never added to a charge. */
struct Totals {
    std::array<std::int64_t, kKinds> held{};
    /* SHARED SECTIONS above; each saturates at INT64_MAX rather than wrap. */
    std::int64_t sections_pinned = 0;     /* the physical bytes of pinned sections no view of which
                                           * is real: once a section, a pin that is resident RAM */
    std::int64_t sections_pageable = 0;   /* the same for pageable sections: RAM and commit */
    std::int64_t section_views_pinned = 0;   /* the further pending views of pinned sections: a pin
                                              * each (pin cap, job room), no RAM of their own */
    std::array<std::int64_t, kKinds> lent{};        /* outstanding, Lent or Recalling */
    std::array<std::int64_t, kKinds> recalling{};   /* of lent: a recall is in flight */
    std::size_t  loans = 0;
    std::size_t  vram_pools_unknown = 0;  /* unreleased lines whose pools were not recorded */
    /* The held pins that are resident RAM as well: held pinned lines and sections_pinned. */
    std::int64_t resident_pins() const { return held[0] > INT64_MAX - sections_pinned ? INT64_MAX : held[0] + sections_pinned; }
    /* Every pin the ledger charges against the process pin cap and the job's pin room: the resident
     * pins and each pending section view. Saturates at INT64_MAX: never wraps into room. */
    std::int64_t pins() const {
        const std::int64_t r = resident_pins();
        return r > INT64_MAX - section_views_pinned ? INT64_MAX : r + section_views_pinned;
    }
};

/* Host views keep all unsettled sessions and the most recent closures, in opening
 * order. Closures in one stop follow opening order. Earlier views own their copies.
 * Direct Ledger::open ids can be sparse and keep their full history. */
inline constexpr std::size_t kClosedSessionWindow = 32;

/* An immutable picture of the ledger: what plan() reads. */
struct View {
    std::uint64_t              generation = 0;
    std::uint64_t              epoch = 0;
    Totals                     totals;
    std::vector<SessionRecord> sessions;
    std::vector<Reservation>   reservations;   /* every reservation not yet Released */
    std::vector<Section>       sections;
    std::vector<Loan>          loans;          /* every outstanding loan */
    std::uint64_t              discarded_sessions = 0;   /* older Closed rows omitted */
};

/* The outcome of plan() and reserve(). `code` is "" when admitted, else one of the hb reason
 * codes (proc-cap, pin-override, host-floor, commit, job-object, physical-now, unknown-ram,
 * unknown-budget, no-devices, job-limit) or the ledger's own: stale-capacity, vram, unknown-vram,
 * incomplete-request, not-running, unknown-session, session-closed, invalid, overflow.
 * Outside W5 only reserve() returns unknown-vram or incomplete-request (see DRY ESTIMATE AGAINST GRANT). */
struct Admission {
    bool                ok = false;
    std::string         code;
    std::string         text;
    rad::hb::Reason     host = rad::hb::Reason::None;
    bool                revalidated = false;   /* the plan's generation was not current */
    ReservationId       id = 0;
    std::uint64_t       generation = 0;        /* the ledger generation after the grant */
    /* VRAM committed on a card with no usable reading: -1 when no card is identified. A plan
     * lists them and decides the rest; a reserve() that meets one refuses and lists them too. */
    std::vector<int>    unverified_cards;
    /* One per unverified_cards entry, in the same order: card-not-identified, vram-not-read
     * (missing or Unknown), vram-unbounded, vram-negative, vram-duplicate. */
    std::vector<std::string> unverified_reasons;
    bool                pins_lower_bound = false;   /* the request's Request::pins_lower_bound */
    /* The request's ranks whose committed VRAM is not recorded (vram_unrecorded(req)), on every
     * verdict of plan() and reserve(): a plan that admits with any listed decided no card for them,
     * and a grant refuses (incomplete-request). */
    std::vector<int>    vram_unrecorded;
    rad::hb::Budget     budget;                /* hb's view of the room, for reports */
};

/* ------------------------------------------------------------------ the ledger */

/* The test-only accessor to the grant's allocation points (Ledger::reserve_probed). Declared here
 * and defined only in win/tests/brt_test_access.h; production code must never define or name it,
 * like HostTestAccess (brt.h). */
struct LedgerTestAccess;

class Ledger {
public:
    /* Direct ledger users supply distinct ids. Host uses open_host_session exclusively. */
    void open(SessionId id);
    bool has_session(SessionId id) const;
    /* Closes an Open session to new reservations and loans. A session that holds and borrows
     * nothing becomes Closed; otherwise it is Retiring until each reservation retires and each loan
     * it borrows is returned. *why on refusal ("is not open" for an unknown, closed, retiring or
     * abandoned id). */
    bool close(SessionId id, std::string* why);
    /* The host stopped. Every Open or Retiring session that still holds a reservation or borrows a
     * loan is marked Abandoned and its reservations stay charged; one that holds and borrows
     * nothing is Closed, since nothing of it is left to release. Every outstanding loan is marked
     * abandoned and, if Lent, put Recalling under a new fence. Returns how many sessions it left
     * Abandoned. Repeating it returns 0. */
    std::size_t abandon_all();
    std::size_t count(SessionState s) const;

    /* Pure: the dry estimate of what reserve() would decide now, on `fresh`, for `session`.
     * Reserves nothing. Outside W5, where reserve() would refuse for an unverified card, a lower-bound pin
     * charge or a rank whose committed VRAM is not recorded, it marks them instead
     * (unverified_cards, pins_lower_bound, vram_unrecorded) and decides the rest. */
    Admission plan(SessionId session, const Request& req, const Capacity& fresh,
                   const rad::hb::Policy& policy = {}) const;
    /* The dry preflight (see PREFLIGHT): plan() as an Open session of this ledger would get it,
     * without one. Records nothing and grants nothing: id 0, the ledger's generation, and the
     * ledger's sessions, reservations, generation, epoch and totals unchanged. */
    Admission preflight(const Request& req, const Capacity& fresh, const rad::hb::Policy& policy = {}) const;
    /* The decision on fresh capacity, then the grant: every rank and section of `req`, or none.
     * `planned_generation` is the View the caller planned against (0: none). Refused, granting
     * nothing, for committed VRAM without a usable card reading and for an incomplete request (a
     * lower-bound pin charge, or a rank whose committed VRAM is not recorded). Strongly
     * exception-safe: if an allocation throws (std::bad_alloc, std::length_error) the exception
     * propagates and the ledger is exactly as it was -- no reservation id, incarnation, section
     * reference or generation consumed -- and a retry gets the grant the failed call would have. */
    Admission reserve(SessionId session, const Request& req, const Capacity& fresh,
                      std::uint64_t planned_generation, const rad::hb::Policy& policy = {});

    /* One allocation event became real: `rz.bytes` of `rz.kind` on `rz.rank` leave the ledger's
     * charge for the live reading's, the line keeps the event's receipt, and the epoch and the
     * generation advance once. Distinct events on one line split a grant (each takes part of what
     * is held). Every check comes before any change, so a refusal moves no epoch, no generation,
     * no total and no receipt. Refused for a kind outside Kind (decided before any array is
     * indexed), an amount below 1, an empty event, an unknown or retired reservation (a stale
     * callback), another session's reservation, a rank it has no line for, an event already
     * realized on that line (a duplicate, or a replay with another kind or amount), or more than
     * the line still holds of the kind -- for Kind::Pinned, less its unreconciled checkpoint bound,
     * which only reconcile_checkpoint_bound() completes -- (no silent growth: grow by reserving again; a rollback
     * leaves nothing held, so nothing more becomes real through it). Allowed while the owner
     * session is closing or abandoned: the bytes were granted and stay charged until made real
     * or retired. */
    bool realize(const Realization& rz, std::string* why);
    /* Reservation `id`'s view of the section is mapped and registered: that view's pin (and, if it
     * is the first live view, the section's physical bytes) is in the live reading from now on, so
     * it leaves the ledger's charge, and the epoch advances. `id` is a reservation that is not
     * released and still holds a reference on `key`, and `incarnation` is the one that reference
     * names (Reservation::sections). Each reference completes its own view, once: `by` must be
     * that reservation's session, and another sharer's realization neither completes this
     * reference nor blocks it. Refused, changing nothing, for an unknown or retired reservation,
     * another session's reservation, one without a reference on the key (never granted, or
     * dropped by a rollback), an older incarnation of a reused key, or a reference whose view is
     * already real (a duplicate callback). */
    bool realize_section(Caller by, ReservationId id, const std::string& key, std::uint64_t incarnation,
                         std::string* why);
    /* Gives back `rel.bytes` of what `rel.rank` still holds of `rel.kind` (Misc or Pageable)
     * because it will never become real. Lowers `held` only: what is realized or lent is never
     * touched. Advances the generation, not the epoch (a charge only falls, and the bytes never
     * reached the live reading). Refused, changing nothing, for an unknown or retired
     * reservation, another session's reservation, a rank it has no line for, any other kind, an
     * amount below 1 or above what is held, an empty key, or a key already used on that line
     * (a duplicate or replayed callback). Allowed in any session state: a late release after a
     * stop only lowers what the abandoned session is charged. */
    bool release_unused(const UnusedRelease& rel, std::string* why);
    /* The exact size of a rank's automatic checkpoint store against the upper bound its grant tagged
     * (CHECKPOINT BOUND above), in one step: `c.actual` bytes of the bound become real (epoch and
     * generation advance, as realize(); a receipt under `c.event`), and the rest of the bound is
     * given back unused (released[Pinned]; no epoch for that part). A genuine zero makes nothing
     * real: the whole bound is given back and only the generation advances. Every check comes
     * before any change, and the one allocation (the receipt's room) before the first change, so a
     * refusal or a throw changes nothing. Refused for an actual that is not Known or is negative,
     * an empty event, an unknown or retired reservation (a stale callback), another session's
     * reservation, a granted_generation other than the reservation's, a rank it has no line for, a
     * line granted no tagged bound (ordinary pins are never released unused), a line already
     * reconciled (a duplicate, or a replay with another size or event), a bound a rollback gave
     * back, an event that already names a realization on the line, and an actual above the bound
     * (never widened). Allowed while the owner session is closing or abandoned, as realize() and
     * release_unused() are; Host gates the part that makes bytes real. */
    bool reconcile_checkpoint_bound(const CheckpointReconcile& c, std::string* why);
    /* Part of a line's realized backing was freed in place, after its last reader drained (SHRINK
     * above): `u.bytes` of `u.kind` leave `realized` for `unbacked`, and the line keeps the event's
     * receipt. Never adds to `held`: nothing becomes realizable again. Advances the generation, not
     * the epoch. Every check comes before any change. Refused for a kind outside Kind (decided
     * before any array is indexed), an amount below 1, an empty event, an unknown or retired
     * reservation (a stale callback), another session's reservation, a rank it has no line for,
     * an event already unbacked on that line (a duplicate, or a replay with another kind or
     * amount), or more than the line has realized and not lent (a lent byte still has a reader;
     * an unback past what is realized would credit bytes that were never real). Allowed in any
     * reservation or session state, a rolled-back, closing or abandoned one included: it only
     * lowers a record, like retire(). */
    bool unback(const Unback& u, std::string* why);

    /* A setup that failed part way: release pending holds and section references, invalidating
     * older captures for a private grant or an outstanding checkpoint bound. A recorded
     * real byte or mapped view keeps the reservation Retiring until retire(), else it is Released.
     * Refused, changing nothing, when not Held or when `by` is not the reservation's session. */
    bool rollback(Caller by, ReservationId id, std::string* why);
    /* The engine freed its recorded realizations, except mapped section views, and its last reader
     * drained: release the reservation and its section references. A private grant or an outstanding
     * checkpoint bound invalidates older captures. A mapped view is unmapped only
     * AFTER this call, whatever View shows, unless the host's admissions are held across both
     * (SHARED SECTIONS, "Retirement order", and its unconditional binding obligation). A
     * reference that held the section's last live view while others on the key are still pending
     * hands the section's physical charge back to the ledger. Refused, changing nothing, for
     * another session's reservation and while any loan on it is outstanding (the borrower may
     * still read the bytes). A second retire is reported. Allowed after the host stops, to clear
     * an abandoned session's record. */
    bool retire(Caller by, ReservationId id, std::string* why);
    /* retire() for every unreleased reservation of the session, then settles the session: a
     * Retiring or Abandoned session left holding and borrowing nothing is Closed. Returns how many
     * reservations it retired. */
    std::size_t retire_session(SessionId id);

    /* Lends `bytes` of the owner line's realized `kind`, not already lent, to `borrower`. The
     * lender (`req.session`) must be the owner reservation's session, both sessions Open and the
     * owner Held. Changes no charge; advances the generation. */
    LoanGrant lend(const LoanRequest& req);
    /* Starts taking a Lent loan back: it goes Recalling under a new fence, returned through *out.
     * `by` must be the lender (the owner reservation's session). Refused, changing nothing, for an
     * unknown, returned or already recalling loan (one recall at a time) and for any other
     * session, the borrower included. */
    bool begin_recall(Caller by, LoanId id, RecallTicket* out, std::string* why);
    /* begin_recall() for every Lent loan of the owner reservation, on every rank, at once: the
     * fence the park and the slab release need before anything is unmapped. `by` must be the
     * owner reservation's session. Returns how many; 0 with *why set, and nothing fenced, for an
     * unknown reservation or another session. Every ticket is appended to *out, which is grown
     * before any loan is fenced, so no fence is issued that the caller does not receive. */
    std::size_t begin_recall_owner(Caller by, ReservationId owner, std::vector<RecallTicket>* out,
                                   std::string* why);
    /* A full return removes the loan. A partial or zero return keeps the balance charged and
     * Lent, or Recalling with a fresh fence in the view if abandoned. Each fence is single-use.
     * `by` is the lender or the borrower of this loan, in any session state. Refused, changing
     * nothing, for an unknown or returned loan, a session that is neither party, a loan not
     * Recalling, a fence that is not the current one, or an amount out of range. */
    bool complete_recall(Caller by, LoanId id, Fence fence, std::int64_t returned, std::string* why);
    const Loan* find_loan(LoanId id) const;
    /* Outstanding loans the session borrows, and those lent from its reservations. */
    std::size_t borrowed_by(SessionId id) const;
    std::size_t lent_by(SessionId id) const;

    std::uint64_t generation() const { return generation_; }
    std::uint64_t epoch() const { return epoch_; }
    Totals totals() const;
    View view() const;
    const Reservation* find(ReservationId id) const;
    const SessionRecord* session(SessionId id) const;

private:
    friend class Host;
    friend struct LedgerTestAccess;   /* win/tests only: the grant's allocation points below */
    friend struct LedgerEpochTestAccess;   /* win/tests only: reach the last usable epoch */

    /* reserve() with `probe(ctx, n)` called before the grant's n-th allocation (n from 0, in a fixed
     * order) and before anything is changed; reserve() passes none. A probe that throws stands for
     * that allocation failing. */
    using AllocationProbe = void (*)(void* ctx, std::size_t point);
    Admission reserve_probed(SessionId session, const Request& req, const Capacity& fresh,
                             std::uint64_t planned_generation, const rad::hb::Policy& policy,
                             AllocationProbe probe, void* probe_ctx);
    /* `grant` true for reserve(): an unverified card or an incomplete request refuses. False for
     * plan(): outside W5 they are marked and the rest decided. */
    Admission decide(SessionId session, const Request& req, const Capacity& fresh,
                     const rad::hb::Policy& policy, bool grant) const;
    /* decide() after its session check: what plan(), preflight() and reserve() share. */
    Admission decide_capacity(const Request& req, const Capacity& fresh, const rad::hb::Policy& policy,
                              bool grant) const;
    SessionId open_host_session();
    std::optional<SessionState> session_state(SessionId id) const;
    void mark_closed(SessionRecord& s) noexcept;
    std::uint64_t discarded_sessions() const noexcept;
    void trim_history() noexcept;
    bool settle_session(SessionId id);
    bool holds_nothing(const SessionRecord& s) const;
    void advance_epoch() noexcept {
        if (epoch_ != UINT64_MAX) ++epoch_;
    }
    void invalidate_on_bound_drop(const Reservation& r) noexcept;
    void drop_section_refs(Reservation& r);
    Reservation* find_mut(ReservationId id);
    SessionRecord* session_mut(SessionId id);
    Loan* find_loan_mut(LoanId id);
    Line* line_mut(ReservationId id, int rank);
    void  drop_loan(std::size_t index);

    std::uint64_t              generation_ = 1;
    std::uint64_t              epoch_ = 1;
    ReservationId              next_res_ = 1;
    LoanId                     next_loan_ = 1;
    Fence                      next_fence_ = 1;
    std::uint64_t              next_section_ = 1;   /* section incarnations, never reused */
    SessionId                  last_host_session_ = 0;   /* direct open() never advances this */
    std::uint64_t              host_closures_ = 0;       /* at most one per issued id */
    std::vector<ReservationId> empty_ids_;   /* empty move source for final closure */
    std::vector<SessionRecord> sessions_;
    std::vector<Reservation>   res_;       /* unreleased reservations only */
    std::vector<Section>       sections_;  /* sections with refs > 0 */
    std::vector<Loan>          loans_;     /* outstanding loans only */
};

}  // namespace brl::brt
