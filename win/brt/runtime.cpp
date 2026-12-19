/* runtime.cpp -- the BRT process host, selector and device gate (brt.h).
 *
 * Plain C++20 with no HIP and no engine headers (brt/plan.h brings only the plain plan-figures
 * types, core/ppc/advise.h, as plan.cpp already does): it compiles into the private object library
 * brl_brt, which win/cmake/RadWindows.cmake links into rad_core once. Process-wide state lives in
 * this file only, never in brl_os or brl_compat (both also appear on plugin link lines).
 */
#include "brt/runtime.h"
#include "brt/plan.h"   /* Host::dry_plan: the dry plan, also in brl_brt (no core include path) */

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <exception>
#include <string>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace brl::brt {

Selection parse_selector(const char* value) {
    Selection s;
    if (value && *value)
        s.error = std::string(kSelectorEnv) +
                  " is retired. Unset it and restart. This build runs only Brilliance Runtime.";
    return s;
}

bool implemented(Impl impl, std::string* why) {
    if (impl == Impl::Brilliance) return true;
    if (why) *why = "unknown runtime implementation";
    return false;
}

const char* impl_name(Impl impl) {
    return impl == Impl::Brilliance ? "brt" : "unknown";
}

const char* state_name(State s) {
    switch (s) {
    case State::Unstarted: return "unstarted";
    case State::Starting:  return "starting";
    case State::Running:   return "running";
    case State::Draining:  return "draining";
    case State::Quiesced:  return "quiesced";
    case State::Failed:    return "failed";
    }
    return "unknown";
}

/* ------------------------------------------------------------------ the host */

Host::~Host() { (void)stop(); }

bool Host::start(const Selection& sel, std::string* why) {
    std::lock_guard<std::mutex> g(mu_);
    std::string w;
    if (state_ != State::Unstarted) {
        if (why) *why = std::string("the runtime host is ") + state_name(state_) + "; it starts once";
        return false;
    }
    if (!sel.error.empty() || !implemented(sel.impl, &w)) {
        state_ = State::Failed;
        if (why) *why = sel.error.empty() ? w : sel.error;
        return false;
    }
    state_ = State::Starting;
    sel_ = sel;
    /* Each step records its success before the next runs, so the unwind undoes exactly what was
     * taken, in reverse. */
    if (!platform_.claim_instance(&w)) {
        unwind_locked();
        state_ = State::Failed;
        if (why) *why = w;
        return false;
    }
    claimed_ = true;
    if (!platform_.freeze_process(sel_, &w)) {
        unwind_locked();
        state_ = State::Failed;
        if (why) *why = w;
        return false;
    }
    frozen_ = true;
    state_ = State::Running;
    return true;
}

void Host::unwind_locked() {
    if (frozen_) { platform_.thaw_process(); frozen_ = false; }
    if (claimed_) { platform_.release_instance(); claimed_ = false; }
}

SessionId Host::open_session(std::string* why, std::string* refusal_code) {
    std::lock_guard<std::mutex> g(mu_);
    if (state_ != State::Running) {
        if (refusal_code) *refusal_code = "not-running";
        if (why) *why = std::string("the runtime host is ") + state_name(state_) + ": no new session";
        return 0;
    }
    const SessionId id = ledger_.open_host_session();
    if (!id) {
        if (refusal_code) *refusal_code = "overflow";
        if (why) *why = "the runtime host has exhausted its session ids";
    }
    return id;
}

bool Host::close_session(SessionId id, std::string* why) {
    std::lock_guard<std::mutex> g(mu_);
    return ledger_.close(id, why);
}

namespace {
Admission not_running(State s, std::uint64_t generation) {
    Admission a;
    a.code = "not-running";
    a.text = std::string("the runtime host is ") + state_name(s) + ": no reservation";
    a.generation = generation;
    return a;
}

/* Every field the policy has, so a field added to hb::Policy cannot reach a decision unchecked. */
static_assert(sizeof(rad::hb::Policy) == 5 * sizeof(std::int64_t),
              "rad::hb::Policy changed: add the new field to policy_refusal before it reaches a decision");

/* False when `p` keeps every guard at least at its default and no field past kPolicyCeiling;
 * otherwise true with *out the refusal. A larger value is always the stricter one: a larger pin
 * margin or staging reserve lowers the pin room, a larger floor or reserve keeps more RAM free. */
bool policy_refusal(const rad::hb::Policy& p, std::uint64_t generation, Admission* out) {
    const rad::hb::Policy d{};
    struct Field { const char* name; std::int64_t v, def; };
    const Field fields[] = {
        {"pin margin", p.pin_margin, d.pin_margin},
        {"staging reserve", p.staging_reserve, d.staging_reserve},
        {"host floor", p.floor, d.floor},
        {"physical reserve", p.phys_reserve, d.phys_reserve},
        {"fleet floor", p.fleet_floor, d.fleet_floor},
    };
    for (const Field& f : fields) {
        const char* code = nullptr;
        std::string text;
        if (f.v < f.def) {
            code = "weaker-policy";
            text = std::string("the policy's ") + f.name + " (" + std::to_string(f.v) + " bytes) is below its default (" +
                   std::to_string(f.def) + " bytes); a policy can only raise a guard";
        } else if (f.v > kPolicyCeiling) {
            code = "invalid";
            text = std::string("the policy's ") + f.name + " (" + std::to_string(f.v) + " bytes) is past " +
                   std::to_string(kPolicyCeiling) + " bytes; no admission is decided on it";
        }
        if (!code) continue;
        Admission a;
        a.code = code;
        a.text = std::move(text);
        a.generation = generation;
        *out = std::move(a);
        return true;
    }
    return false;
}

/* The checks every decision makes first, in this order: the host's state, then the policy. */
bool gate(State s, std::uint64_t generation, const rad::hb::Policy& p, Admission* out) {
    if (s != State::Running) {
        *out = not_running(s, generation);
        return true;
    }
    return policy_refusal(p, generation, out);
}

/* A dry plan the gate refused: the refusal, the ledger's generation and epoch, nothing planned. */
DryPlan dry_refused(const Layout& requested, Admission a, std::uint64_t epoch) {
    DryPlan p;
    p.requested = requested;
    p.code = a.code;
    p.text = a.text;
    p.generation = a.generation;
    p.epoch = epoch;
    p.admission = std::move(a);
    return p;
}
}  // namespace

Admission Host::plan(SessionId id, const Request& req, const Capacity& fresh,
                     const rad::hb::Policy& policy) const {
    std::lock_guard<std::mutex> g(mu_);
    const rad::hb::Policy pol = policy;
    Admission refused;
    if (gate(state_, ledger_.generation(), pol, &refused)) return refused;
    return ledger_.plan(id, req, fresh, pol);
}

/* The snapshot grant: private, reached from win/tests through HostTestAccess only (brt.h). */
Admission Host::reserve_on_snapshot(SessionId id, const Request& req, const Capacity& fresh,
                                    std::uint64_t planned_generation, const rad::hb::Policy& policy) {
    std::lock_guard<std::mutex> g(mu_);
    const rad::hb::Policy pol = policy;
    Admission refused;
    if (gate(state_, ledger_.generation(), pol, &refused)) return refused;
    return ledger_.reserve(id, req, fresh, planned_generation, pol);
}

DryPlan Host::dry_plan(SessionId id, const PlanInputs& in, const Capacity& snapshot,
                       const rad::hb::Policy& policy) const {
    std::lock_guard<std::mutex> g(mu_);
    const rad::hb::Policy pol = policy;
    Admission refused;
    if (gate(state_, ledger_.generation(), pol, &refused))
        return dry_refused(in.requested, std::move(refused), ledger_.epoch());
    return ::brl::brt::dry_plan(ledger_, id, in, snapshot, pol);
}

DryPlan Host::dry_plan(SessionId id, const EngineInputs& in, const Capacity& snapshot,
                       const rad::hb::Policy& policy) const {
    std::lock_guard<std::mutex> g(mu_);
    const rad::hb::Policy pol = policy;
    Admission refused;
    if (gate(state_, ledger_.generation(), pol, &refused))
        return dry_refused(in.requested, std::move(refused), ledger_.epoch());
    return ::brl::brt::dry_plan(ledger_, id, in, snapshot, pol);
}

/* No session: nothing is opened, recorded or granted. Gated exactly as dry_plan. */
DryPlan Host::dry_preflight(const PlanInputs& in, const Capacity& snapshot, const rad::hb::Policy& policy) const {
    std::lock_guard<std::mutex> g(mu_);
    const rad::hb::Policy pol = policy;
    Admission refused;
    if (gate(state_, ledger_.generation(), pol, &refused))
        return dry_refused(in.requested, std::move(refused), ledger_.epoch());
    return ::brl::brt::dry_preflight(ledger_, in, snapshot, pol);
}

DryPlan Host::dry_preflight(const EngineInputs& in, const Capacity& snapshot, const rad::hb::Policy& policy) const {
    std::lock_guard<std::mutex> g(mu_);
    const rad::hb::Policy pol = policy;
    Admission refused;
    if (gate(state_, ledger_.generation(), pol, &refused))
        return dry_refused(in.requested, std::move(refused), ledger_.epoch());
    return ::brl::brt::dry_preflight(ledger_, in, snapshot, pol);
}

/* ------------------------------------------------------------------ live admission */

namespace {

Admission refusal(std::string code, std::string text, std::uint64_t generation) {
    Admission a;
    a.code = std::move(code);
    a.text = std::move(text);
    a.generation = generation;
    return a;
}

}  // namespace

namespace runtime_detail {

/* Finish native setup, including verified restoration, before sampling any
 * dynamic host field. Never retry a failed step or reuse a partial capture. */
Readings read_all(LiveSource& source, const CaptureAsk& ask) {
    Readings r;
    const auto* ordered = dynamic_cast<const OrderedSource*>(&source);
    const bool cards_first = ordered && ordered->order == ReadOrder::CardsFirst;
    const char* step = "cards";
    const auto cards = [&] {
        step = "cards";
        return ask.cards.empty() || source.read_cards(ask, &r.c, &r.why);
    };
    try {
        if (cards_first && !cards()) { r.failed = step; return r; }
        step = "machine";
        if (!source.read_machine(ask, &r.m, &r.why)) { r.failed = step; return r; }
        step = "pins";
        if (!source.read_pins(ask, &r.p, &r.why)) { r.failed = step; return r; }
        step = "job-room";
        if (!source.read_job_room(ask, &r.j, &r.why)) { r.failed = step; return r; }
        if (!cards_first && !cards()) r.failed = step;
    } catch (const std::exception& e) {
        r.failed = step;
        r.why = std::string("the reading threw: ") + e.what();
    } catch (...) {
        r.failed = step;
        r.why = "the reading threw";
    }
    return r;
}

bool StopHooks::add(PlainFn fn) {
    if (!fn) return false;
    std::lock_guard<std::mutex> lk(mu_);
    if (stopped_) return false;
    for (const auto& e : hooks_)
        if (e.plain == fn && !e.fn) return true;
    hooks_.push_back(Entry{fn, nullptr, nullptr});
    return true;
}

bool StopHooks::add(CtxFn fn, void* ctx) {
    if (!fn) return false;
    std::lock_guard<std::mutex> lk(mu_);
    if (stopped_) return false;
    for (const auto& e : hooks_)
        if (!e.plain && e.fn == fn && e.ctx == ctx) return true;
    hooks_.push_back(Entry{nullptr, fn, ctx});
    return true;
}

bool StopHooks::stopped() const {
    std::lock_guard<std::mutex> lk(mu_);
    return stopped_;
}

void StopHooks::stop() {
    std::vector<Entry> batch;
    {
        std::unique_lock<std::mutex> lk(mu_);
        stopped_ = true;
        if (draining_) {
            if (drainer_ == std::this_thread::get_id()) return;
            cv_.wait(lk, [this] { return !draining_; });
            return;
        }
        if (hooks_.empty()) return;
        draining_ = true;
        drainer_ = std::this_thread::get_id();
        batch = std::move(hooks_);
        hooks_.clear();
    }
    struct ClearDraining {
        StopHooks* self;
        ~ClearDraining() {
            std::lock_guard<std::mutex> lk(self->mu_);
            self->draining_ = false;
            self->drainer_ = {};
            self->cv_.notify_all();
        }
    } clear{this};

    for (auto it = batch.rbegin(); it != batch.rend(); ++it) {
        try {
            if (it->plain) it->plain();
            else if (it->fn) it->fn(it->ctx);
        } catch (...) {
        }
    }
}

}  // namespace runtime_detail

namespace {

bool known_nonnegative(const rad::hb::Bytes& b) { return b.state == rad::hb::State::Known && b.v >= 0; }

/* Checks one capture against its ask and builds the Capacity it describes. Pure. On refusal sets
 * *code, *reading and *text and returns false; *cap is then unspecified. */
bool assemble(const CaptureAsk& ask, const runtime_detail::Readings& r, Capacity* cap, std::string* code,
              std::string* reading, std::string* text) {
    const std::string tag = "capture " + std::to_string(ask.ticket.id) + ": ";
    auto no = [&](const char* c, const char* which, std::string t) {
        *code = c;
        *reading = which;
        *text = tag + std::move(t);
        return false;
    };
    if (!r.failed.empty())
        return no("capture-failed", r.failed.c_str(),
                  "the " + r.failed + " reading failed" + (r.why.empty() ? std::string() : ": " + r.why) +
                      "; nothing is admitted on a reading that was not taken");
    const char* const kCached = " reading was not taken for this capture (a cached or earlier reading); "
                                "capture again";
    if (!(r.m.ticket == ask.ticket)) return no("capture-mismatch", "machine", std::string("the machine") + kCached);
    if (!(r.p.ticket == ask.ticket)) return no("capture-mismatch", "pins", std::string("the pins") + kCached);
    if (!(r.j.ticket == ask.ticket)) return no("capture-mismatch", "job-room", std::string("the job-room") + kCached);
    if (!ask.cards.empty() && !(r.c.ticket == ask.ticket))
        return no("capture-mismatch", "cards", std::string("the cards") + kCached);

    /* The live pins are charged in full: an unread figure is never 0. */
    if (!known_nonnegative(r.p.engine))
        return no("unknown-pins", "pins", "the engine's live pins are not a known figure; they are never read as 0");
    if (!known_nonnegative(r.p.lib))
        return no("unknown-pins", "pins", "a kernel library's live pins are not a known figure; they are never read as 0");
    /* Unknown passes to the ledger, which refuses it (job-limit); a negative Known is malformed. */
    if (r.j.room.state == rad::hb::State::Known && r.j.room.v < 0)
        return no("capture-failed", "job-room", "the job's pin room reads negative");
    /* The pool backing as read: Unknown is a reading (charged as hipMalloc by the ledger), a value
     * outside the enumeration is a malformed one. */
    if (r.m.pool_backing != PoolBacking::Unknown && r.m.pool_backing != PoolBacking::HipMalloc &&
        r.m.pool_backing != PoolBacking::VirtualMemory)
        return no("capture-failed", "machine", "the pool backing reads " +
                                                   std::to_string(static_cast<unsigned>(r.m.pool_backing)) +
                                                   ", which names no allocation; it is never guessed");

    /* Exactly the asked cards, each once, each a known figure. */
    std::vector<CardRoom> cards;
    cards.reserve(ask.cards.size());
    for (int card : ask.cards) {
        const CardRoom* found = nullptr;
        for (const auto& c : r.c.cards) {
            if (c.card != card) continue;
            if (found)
                return no("partial-capture", "cards", "card pci-bus:" + std::to_string(card) + " is read twice");
            found = &c;
        }
        if (!found)
            return no("partial-capture", "cards", "card pci-bus:" + std::to_string(card) +
                                                     " was asked for and not read; its VRAM is never read as free or as 0");
        if (found->vram_free.state != rad::hb::State::Known)
            return no("unknown-vram", "cards", "card pci-bus:" + std::to_string(card) +
                                                  " has no known committable VRAM figure");
        if (found->vram_free.v < 0)
            return no("capture-failed", "cards", "card pci-bus:" + std::to_string(card) + " reads negative VRAM");
        cards.push_back(*found);
    }
    for (const auto& c : r.c.cards)
        if (std::find(ask.cards.begin(), ask.cards.end(), c.card) == ask.cards.end())
            return no("partial-capture", "cards", "card pci-bus:" + std::to_string(c.card) +
                                                     " was read but not asked for; the capture does not match the request");

    cap->machine = r.m.machine;   /* whole: optional fields are kept as read */
    cap->engine_pinned = r.p.engine.v;
    cap->lib_pinned = r.p.lib.v;
    cap->job_pin_room = r.j.room;
    cap->cards = std::move(cards);
    cap->epoch = ask.ticket.epoch;
    /* Carried as read, Unknown included: before this field a capture always reached the ledger as
     * Unknown, which charged every pool as hipMalloc even in a process that maps virtual memory. */
    cap->pool_backing = r.m.pool_backing;
    return true;
}

}  // namespace

LiveAdmission Host::admit_live(SessionId id, const Request& requested, LiveSource& source,
                               std::uint64_t planned_generation, const rad::hb::Policy& policy) {
    LiveAdmission out;
    CaptureAsk ask;
    /* A source can re-enter the caller while the host lock is released. Validate, sample
     * and reserve the same request even if the caller reuses its input during capture. */
    const Request req = requested;
    const rad::hb::Policy pol = policy;
    {
        std::lock_guard<std::mutex> g(mu_);
        if (gate(state_, ledger_.generation(), pol, &out.admission)) return out;
        /* Nothing is read for a session that cannot be granted anything. */
        const auto state = ledger_.session_state(id);
        if (!state) {
            out.admission = refusal("unknown-session", "session " + std::to_string(id) + " is not known to this host",
                                    ledger_.generation());
            return out;
        }
        if (*state != SessionState::Open) {
            out.admission = refusal("session-closed", "session " + std::to_string(id) + " is " +
                                                          session_state_name(*state) + ": no new reservation",
                                    ledger_.generation());
            return out;
        }
        /* A rank that says its committed VRAM is not recorded and gives a size at once is not a
         * request (Ledger::reserve refuses it as invalid too): nothing is read for it. */
        for (const auto& n : req.ranks) {
            if (!n.vram_committed_known && n.vram_committed != 0) {
                out.admission = refusal("invalid", "rank " + std::to_string(n.rank) +
                                                       "'s committed VRAM is not recorded but carries a size",
                                        ledger_.generation());
                return out;
            }
            /* Card pools past the committed VRAM they are part of (Ledger::reserve refuses it too):
             * the rank would ask no card for them, so nothing is read. Negative figures are left
             * to the ledger's own refusal, as before. */
            if (n.vram_committed_known && n.vram_pools_known && n.vram_committed >= 0 &&
                n.vram_pools > n.vram_committed) {
                out.admission = refusal("invalid", "rank " + std::to_string(n.rank) + "'s card pools (" +
                                                       std::to_string(n.vram_pools) +
                                                       " bytes) exceed its committed VRAM (" +
                                                       std::to_string(n.vram_committed) +
                                                       " bytes), of which they are a part",
                                        ledger_.generation());
                return out;
            }
        }
        /* A section no reading can make grantable -- an empty key, an origin that is not a
         * SectionOrigin, a libr4d mailbox whatever origin it claims, or a Brilliance- key not stated
         * a PP2XTP2 section -- is refused by Ledger::reserve with the same check
         * (section_identity_fault; its empty-key text also names the size), and there too before
         * the completeness check: nothing is read for it. (A request that also has a rank fault
         * left to the ledger, a negative or overflowing figure or a rank given twice, is refused
         * here for its section instead.) */
        for (const auto& sec : req.sections) {
            std::string fault = section_identity_fault(sec);
            if (!fault.empty()) {
                out.admission = refusal("invalid", std::move(fault), ledger_.generation());
                return out;
            }
        }
        /* Pins that are only a lower bound, or a rank whose committed VRAM is not recorded, can
         * never be granted (Ledger::reserve refuses them too): nothing is read for them. A rank
         * with unrecorded VRAM asks for no card below, so a capture would check none for it. */
        std::string missing;
        if (incomplete_request(req, &missing)) {
            const std::vector<int> vram_missing = vram_unrecorded(req);
            out.admission = refusal("incomplete-request",
                                    missing + "; nothing is read or reserved until every pinned input" +
                                        (vram_missing.empty() ? "" : " and every rank's committed VRAM") +
                                        " is recorded, a known 0 included",
                                    ledger_.generation());
            out.admission.pins_lower_bound = req.pins_lower_bound || !req.pins_unrecorded.empty();
            out.admission.vram_unrecorded = vram_missing;
            return out;
        }
        for (const auto& n : req.ranks) {
            if (n.vram_committed <= 0) continue;
            if (n.card < 0) {
                out.admission = refusal("invalid", "rank " + std::to_string(n.rank) +
                                                       " commits VRAM on no identified card; no reading can admit it",
                                        ledger_.generation());
                return out;
            }
            if (std::find(ask.cards.begin(), ask.cards.end(), n.card) == ask.cards.end()) ask.cards.push_back(n.card);
        }
        std::sort(ask.cards.begin(), ask.cards.end());
        /* The epoch first, then the readings: a change after this point makes the capture stale. */
        ask.ticket.id = next_capture_++;
        ask.ticket.epoch = ledger_.epoch();
    }
    out.ticket = ask.ticket;
    using Proof = threaded_proof::Capture;
    const auto proof = req.private_threaded_commit
        ? std::shared_ptr<Proof>(new Proof(ask.ticket)) : nullptr;
    ask.threaded = proof;

    /* No host lock: the source may block or call back into the host. */
    const auto r = runtime_detail::read_all(source, ask);
    std::string code, which, text;
    const bool whole = assemble(ask, r, &out.capacity, &code, &which, &text);
    out.captured = whole && !proof;

    std::lock_guard<std::mutex> g(mu_);
    if (state_ != State::Running) {
        if (proof) proof->revoke();
        out.admission = not_running(state_, ledger_.generation());
        out.admission.text += " (it stopped during capture " + std::to_string(ask.ticket.id) + ")";
        return out;
    }
    if (!whole) {
        if (proof) proof->revoke();
        out.reading = which;
        out.admission = refusal(std::move(code), std::move(text), ledger_.generation());
        return out;
    }
    if (ledger_.epoch() != ask.ticket.epoch) {
        if (proof) proof->revoke();
        out.admission = refusal("stale-capacity",
                                "capture " + std::to_string(ask.ticket.id) + " was taken at epoch " +
                                    std::to_string(ask.ticket.epoch) + " and the ledger moved to " +
                                    std::to_string(ledger_.epoch()) +
                                    " while it was read; capture again and retry",
                                ledger_.generation());
        return out;
    }
    // Finish private capacity assembly only for this host's own live request.
    // Serialize revocation with the grant. Neither reader nor OS runs here.
    std::unique_lock<std::mutex> proof_lock;
    if (proof) proof_lock = std::unique_lock(proof->mu_);
    if (proof ? !proof->consume(out.ticket, r.m, out.capacity) : bool(r.m.threaded)) {
        out.captured = false;
        out.reading = "machine";
        out.capacity = {};
        out.admission = refusal("job-object", "missing, mixed or spent threaded capture", ledger_.generation());
        out.admission.host = rad::hb::Reason::JobObject;
        return out;
    }
    out.captured = true;
    out.admission = ledger_.reserve(id, req, out.capacity, planned_generation, pol);
    if (proof && out.admission.ok) proof->phase_ = Proof::Phase::Granted;
    return out;
}

bool Host::realize(const Realization& rz, std::string* why) {
    std::lock_guard<std::mutex> g(mu_);
    if (state_ != State::Running && state_ != State::Draining) {
        if (why) *why = std::string("the runtime host is ") + state_name(state_) + ": nothing becomes real now";
        return false;
    }
    return ledger_.realize(rz, why);
}

bool Host::realize_section(Caller by, ReservationId id, const std::string& key, std::uint64_t incarnation,
                           std::string* why) {
    std::lock_guard<std::mutex> g(mu_);
    if (state_ != State::Running && state_ != State::Draining) {
        if (why) *why = std::string("the runtime host is ") + state_name(state_) + ": nothing becomes real now";
        return false;
    }
    return ledger_.realize_section(by, id, key, incarnation, why);
}

bool Host::release_unused(const UnusedRelease& rel, std::string* why) {
    std::lock_guard<std::mutex> g(mu_);
    return ledger_.release_unused(rel, why);
}

bool Host::reconcile_checkpoint_bound(const CheckpointReconcile& c, std::string* why) {
    std::lock_guard<std::mutex> g(mu_);
    /* The part that makes bytes real is a device event, legal only while Running or Draining, as
     * realize(). A Known 0 makes nothing real and only lowers a charge, as release_unused(). Any
     * other size is refused by the ledger, whatever the state. */
    const bool makes_real = c.actual.state == rad::hb::State::Known && c.actual.v > 0;
    if (makes_real && state_ != State::Running && state_ != State::Draining) {
        if (why) *why = std::string("the runtime host is ") + state_name(state_) + ": nothing becomes real now";
        return false;
    }
    return ledger_.reconcile_checkpoint_bound(c, why);
}

bool Host::unback(const Unback& u, std::string* why) {
    std::lock_guard<std::mutex> g(mu_);
    return ledger_.unback(u, why);
}

bool Host::rollback(Caller by, ReservationId id, std::string* why, bool* needs_retire) {
    std::lock_guard<std::mutex> g(mu_);
    if (!ledger_.rollback(by, id, why)) return false;
    if (needs_retire) *needs_retire = ledger_.find(id) != nullptr;
    return true;
}

bool Host::retire(Caller by, ReservationId id, std::string* why) {
    std::lock_guard<std::mutex> g(mu_);
    return ledger_.retire(by, id, why);
}

std::size_t Host::retire_session(SessionId id) {
    std::lock_guard<std::mutex> g(mu_);
    return ledger_.retire_session(id);
}

LoanGrant Host::lend(const LoanRequest& req) {
    std::lock_guard<std::mutex> g(mu_);
    if (state_ != State::Running) {
        LoanGrant r;
        r.code = "not-running";
        r.text = std::string("the runtime host is ") + state_name(state_) + ": no new loan";
        r.generation = ledger_.generation();
        return r;
    }
    return ledger_.lend(req);
}

bool Host::begin_recall(Caller by, LoanId id, RecallTicket* out, std::string* why) {
    std::lock_guard<std::mutex> g(mu_);
    if (state_ != State::Running && state_ != State::Draining) {
        if (why) *why = std::string("the runtime host is ") + state_name(state_) + ": no recall can start now";
        return false;
    }
    return ledger_.begin_recall(by, id, out, why);
}

std::size_t Host::begin_recall_owner(Caller by, ReservationId owner, std::vector<RecallTicket>* out,
                                     std::string* why) {
    std::lock_guard<std::mutex> g(mu_);
    if (state_ != State::Running && state_ != State::Draining) {
        if (why) *why = std::string("the runtime host is ") + state_name(state_) + ": no recall can start now";
        return 0;
    }
    return ledger_.begin_recall_owner(by, owner, out, why);
}

bool Host::complete_recall(Caller by, LoanId id, Fence fence, std::int64_t returned, std::string* why) {
    std::lock_guard<std::mutex> g(mu_);
    return ledger_.complete_recall(by, id, fence, returned, why);
}

std::shared_ptr<const View> Host::view() const {
    std::lock_guard<std::mutex> g(mu_);
    return std::make_shared<const View>(ledger_.view());
}

std::uint64_t Host::live_epoch() const {
    std::lock_guard<std::mutex> g(mu_);
    return ledger_.epoch();
}

bool Host::stop(std::size_t* abandoned) {
    std::lock_guard<std::mutex> g(mu_);
    if (abandoned) *abandoned = 0;
    switch (state_) {
    case State::Quiesced:
    case State::Failed:
        return true;   /* already final: a repeated stop changes nothing */
    case State::Unstarted:
        state_ = State::Quiesced;   /* stopped before it started: it never will */
        return true;
    case State::Starting:   /* not observable outside start's lock; kept for completeness */
    case State::Running:
    case State::Draining:
        break;
    }
    state_ = State::Draining;   /* from here open_session and reserve refuse */
    /* What still owes something is recorded and still charged, never dropped; an empty session
     * is closed. */
    const std::size_t left = ledger_.abandon_all();
    if (abandoned) *abandoned = left;
    unwind_locked();
    state_ = State::Quiesced;
    return true;
}

State Host::state() const {
    std::lock_guard<std::mutex> g(mu_);
    return state_;
}

Selection Host::selection() const {
    std::lock_guard<std::mutex> g(mu_);
    return sel_;
}

std::size_t Host::open_sessions() const {
    std::lock_guard<std::mutex> g(mu_);
    return ledger_.count(SessionState::Open);
}

std::size_t Host::abandoned_sessions() const {
    std::lock_guard<std::mutex> g(mu_);
    return ledger_.count(SessionState::Abandoned);
}

/* ------------------------------------------------------------------ the process */

namespace {

/* Allocated once and never destroyed: nothing here runs from a static destructor, so no exit
 * path can call into an unloaded library or a destroyed lock. */
std::mutex& gate_mu() {
    static std::mutex* m = new std::mutex;
    return *m;
}
bool      g_reached = false;   /* guarded by gate_mu */
bool      g_frozen = false;    /* guarded by gate_mu: the process selection is decided */
Selection g_frozen_sel;        /* guarded by gate_mu */
std::atomic<bool> g_reached_flag{false};

class ProcessPlatform final : public Platform {
public:
    bool claim_instance(std::string* why) override {
#if defined(_WIN32)
        /* One name per process: a second copy of this code (a DLL that linked rad_core by
         * mistake) finds it held and refuses, where a static in each copy would not see the
         * other. Local\ is the session namespace; the pid keeps processes apart. */
        wchar_t name[64];
        std::swprintf(name, sizeof name / sizeof name[0], L"Local\\brl-brt-host-%lu",
                      static_cast<unsigned long>(GetCurrentProcessId()));
        SetLastError(ERROR_SUCCESS);
        HANDLE h = CreateEventW(nullptr, TRUE, FALSE, name);
        const DWORD err = GetLastError();
        if (!h) {
            if (why) *why = "the runtime host could not register itself (CreateEvent error " +
                            std::to_string(err) + ")";
            return false;
        }
        if (err == ERROR_ALREADY_EXISTS) {
            CloseHandle(h);
            if (why) *why = "a second runtime host in one process: another binary in this process "
                            "already started one (check that no plugin links rad_core)";
            return false;
        }
        handle_ = h;
        return true;
#else
        static std::atomic<bool> held{false};
        if (held.exchange(true)) {
            if (why) *why = "a second runtime host in one process";
            return false;
        }
        held_ = &held;
        return true;
#endif
    }

    void release_instance() override {
#if defined(_WIN32)
        if (handle_) { CloseHandle(static_cast<HANDLE>(handle_)); handle_ = nullptr; }
#else
        if (held_) { held_->store(false); held_ = nullptr; }
#endif
    }

    bool freeze_process(const Selection& sel, std::string* why) override {
        std::lock_guard<std::mutex> g(gate_mu());
        if (g_reached) {
            if (why) *why = "the device was reached before the runtime host started, so the "
                            "implementation would be chosen too late; the host must start at "
                            "process entry (restart the process)";
            return false;
        }
        if (g_frozen && (g_frozen_sel.impl != sel.impl)) {
            if (why) *why = std::string("this process already runs the ") +
                            impl_name(g_frozen_sel.impl) + " implementation; a process cannot "
                            "change it (restart the process)";
            return false;
        }
        g_frozen = true;
        g_frozen_sel = sel;
        return true;
    }

    /* The process selection stays frozen for the life of the process: a stopped host does not
     * make another implementation selectable. */
    void thaw_process() override {}

private:
#if defined(_WIN32)
    void* handle_ = nullptr;
#else
    std::atomic<bool>* held_ = nullptr;
#endif
};

std::mutex& boot_mu() {
    static std::mutex* m = new std::mutex;
    return *m;
}
Host* g_host = nullptr;   /* guarded by boot_mu; never deleted (see gate_mu) */

runtime_detail::StopHooks& process_stop_hooks() {
    static auto* hooks = new runtime_detail::StopHooks;
    return *hooks;
}

}  // namespace

namespace runtime_detail {

bool register_process_stop(StopHooks::PlainFn fn) {
    return process_stop_hooks().add(fn);
}

bool process_stop_requested() {
    return process_stop_hooks().stopped();
}

}  // namespace runtime_detail

bool process_bootstrap(const char* who, std::string* why) {
    std::lock_guard<std::mutex> g(boot_mu());
    const std::string tag = std::string(who && *who ? who : "process") + ": ";
    if (g_host) {
        if (why) *why = tag + "the runtime host already started in this process";
        return false;
    }
    const Selection sel = parse_selector(std::getenv(kSelectorEnv));
    static ProcessPlatform* platform = new ProcessPlatform;
    g_host = new Host(*platform);
    std::string w;
    if (!g_host->start(sel, &w)) {
        if (why) *why = tag + w;
        return false;   /* g_host stays, Failed: a repeated bootstrap is refused above */
    }
    return true;
}

void process_stop() {
    Host* h = nullptr;
    {
        std::lock_guard<std::mutex> g(boot_mu());
        h = g_host;
    }
    if (h) (void)h->stop();
    process_stop_hooks().stop();
}

Host* process_host() {
    std::lock_guard<std::mutex> g(boot_mu());
    return g_host;
}

void device_gate() {
    std::string why;
    {
        std::lock_guard<std::mutex> g(gate_mu());
        if (g_reached) return;
        g_reached = true;
        g_reached_flag.store(true, std::memory_order_release);
        if (g_frozen) return;   /* the host started at process entry, as it should */
        /* No host: a tool without a bootstrap of its own. Its selection is decided here, once,
         * before any backend is asked; stale overrides are rejected here too. */
        const Selection sel = parse_selector(std::getenv(kSelectorEnv));
        if (sel.error.empty() && implemented(sel.impl, &why)) {
            g_frozen = true;
            g_frozen_sel = sel;
            return;
        }
        if (why.empty()) why = sel.error;
    }
    std::fprintf(stderr, "E brt: %s\n", why.c_str());
    std::fflush(nullptr);
    std::_Exit(2);
}

bool device_reached() { return g_reached_flag.load(std::memory_order_acquire); }

}  // namespace brl::brt
