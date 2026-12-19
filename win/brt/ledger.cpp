/* ledger.cpp -- the BRT session ledger (ledger.h).
 *
 * Plain C++20, no HIP, no engine headers, no lock of its own (the process host's lock guards the
 * one instance). The host arithmetic is win/os/host_budget.cpp's, unchanged: hb::admit with the pin
 * cap of core/device/pin_cap.h, the staging reserve and the 6 GiB floor. A kernel library's live pins
 * are charged in full, as host_admit charges them; the live pin path's allowance for them is asked
 * too, and the stricter verdict kept (decide()). Under a Windows job object the held and requested
 * card pools are charged beside the pins, as bring-up's admit_pool_commit charges them, unless the
 * capacity says they are HIP virtual memory. Private one-card grants also cover possible fallback
 * and all pending private host bytes. W5 covers every ordinary rank and
 * requires aggregate job proof (ledger.h). A loan lends realized bytes in place: it moves no
 * charge, only who may read them and when the owner may retire. A section view completes only
 * through a reservation that holds the section's current incarnation, once per reference; a
 * section's pin is charged once per pending view and its RAM once per section while no view is
 * live (ledger.h, SHARED SECTIONS); a further view of a resident section is also asked the live
 * pin path's physical check (hb::admit_pin) on the worst-case Available at its map time, and
 * release_unused() lowers only what is held,
 * once per key; unback() lowers only what is realized and not lent, once per event; a tagged
 * checkpoint pin bound is charged as a held pin and only reconcile_checkpoint_bound() completes it,
 * once, realizing its exact size and giving the rest back in one step. Every callback
 * on a reservation or a loan names its party (a Caller) and is refused for any other session.
 * Every refusal is decided before anything changes, and reserve()'s grant stages every allocation
 * before a noexcept commit, so a throw changes nothing either. plan() and reserve() share one
 * decision (decide()). Outside W5, only the grant refuses VRAM without a usable card reading and an
 * incomplete request (pins that are a lower bound, or a rank whose committed VRAM is not recorded),
 * which the dry estimate marks instead. preflight() makes the same decision without the
 * session check (decide_capacity()) and records nothing.
 */
#include "brt/ledger.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace brl::brt {

namespace hb = rad::hb;

bool threaded_commit_shape(const Request& req) {
    if (!req.private_threaded_commit || req.private_card_commit || !req.sections.empty() ||
        req.pins_lower_bound || !req.pins_unrecorded.empty() ||
        (req.ranks.size() != 2 && req.ranks.size() != 4)) return false;
    std::array<bool, 256> seen{};
    for (std::size_t i = 0; i < req.ranks.size(); ++i) {
        const auto& n = req.ranks[i];
        if (n.rank != static_cast<int>(i) || n.card < 0 || n.card > 255 || seen[n.card] ||
            !n.vram_committed_known || !n.vram_pools_known || n.vram_pools <= 0 ||
            n.vram_pools > n.vram_committed || n.vram_reserved != 0) return false;
        seen[n.card] = true;
    }
    return true;
}

const char* kind_name(Kind k) {
    switch (k) {
    case Kind::Pinned:        return "pinned";
    case Kind::Pageable:      return "pageable";
    case Kind::Misc:          return "misc";
    case Kind::VramCommitted: return "vram-committed";
    case Kind::VramReserved:  return "vram-reserved";
    case Kind::VramPools:     return "vram-pools";
    }
    return "unknown";
}

const char* session_state_name(SessionState s) {
    switch (s) {
    case SessionState::Open:      return "open";
    case SessionState::Retiring:  return "retiring";
    case SessionState::Closed:    return "closed";
    case SessionState::Abandoned: return "abandoned";
    }
    return "unknown";
}

const char* res_state_name(ResState s) {
    switch (s) {
    case ResState::Held:     return "held";
    case ResState::Retiring: return "retiring";
    case ResState::Released: return "released";
    }
    return "unknown";
}

const char* loan_source_name(LoanSource s) {
    switch (s) {
    case LoanSource::Kv:    return "kv";
    case LoanSource::Arena: return "arena";
    case LoanSource::Fleet: return "fleet";
    }
    return "unknown";
}

const char* loan_state_name(LoanState s) {
    switch (s) {
    case LoanState::Lent:      return "lent";
    case LoanState::Recalling: return "recalling";
    }
    return "unknown";
}

namespace {

constexpr std::size_t idx(Kind k) { return static_cast<std::size_t>(k); }

/* acc += v, refusing a negative amount or an overflow; acc is unchanged on refusal. */
bool add(std::int64_t& acc, std::int64_t v) {
    if (v < 0 || acc > INT64_MAX - v) return false;
    acc += v;
    return true;
}

/* acc += v for a report, never wrapped: at INT64_MAX it stays there. A grant keeps every total in
 * range (aggregate_overflow), so this only guards a sum that could not otherwise be shown safe. */
void add_capped(std::int64_t& acc, std::int64_t v) {
    if (!add(acc, v) && v > 0) acc = INT64_MAX;
}

std::string gib(std::int64_t b) {
    char t[48];
    std::snprintf(t, sizeof t, "%.2f GiB", double(b) / double(std::int64_t{1} << 30));
    return t;
}

Admission refuse(std::string code, std::string text, hb::Reason host = hb::Reason::None) {
    Admission a;
    a.code = std::move(code);
    a.text = std::move(text);
    a.host = host;
    return a;
}

/* Reconcile the two limits without changing the captured machine. hb will
 * subtract this process's private commit once. Only the aggregate limit
 * loses the other processes' current and reserved bytes. */
std::optional<Admission> threaded_room(const Request& req, const std::vector<Reservation>& res,
                                       const Capacity& fresh, hb::Snapshot& machine) {
    const auto& j = fresh.threaded_job;
    const auto known_bytes = [](hb::Bytes b) { return b.state == hb::State::Known && b.v >= 0; };
    if (!j.id || j.depth != 1 || !j.scheduler_guarantee || j.epoch != fresh.epoch ||
        !j.taken_ns || j.taken_ns != machine.taken_ns || !known_bytes(j.job_limit) ||
        (!known_bytes(j.process_limit) && j.process_limit != hb::Bytes::unbounded()) ||
        machine.job_object != hb::min(j.job_limit, j.process_limit) || machine.process_commit < 0 ||
        j.job_commit < machine.process_commit || j.peer_hold < 0)
        return refuse("job-object", "W5 needs a fresh single scheduler job, limits and aggregate commitment",
                      hb::Reason::JobObject);
    if (fresh.pool_backing != PoolBacking::HipMalloc || !known_bytes(machine.shared_budget) ||
        !known_bytes(machine.ram_total) || !known_bytes(machine.ram_avail) || machine.ram_avail.v > machine.ram_total.v ||
        !known_bytes(machine.commit_avail) || machine.pin_override_invalid || machine.pin_override < 0 ||
        machine.visible < machine.selected || (machine.selected != 2 && machine.selected != 4) ||
        (req.private_threaded_commit && machine.selected != static_cast<int>(req.ranks.size())) ||
        (!known_bytes(fresh.job_pin_room) && fresh.job_pin_room != hb::Bytes::unbounded()))
        return refuse("invalid", "W5 needs ordinary backing and complete host and topology readings");

    // A fresh reading has to cover at least the live receipts. This is a
    // consistency check, never a substitute for the source's visibility proof.
    std::int64_t live = 0, pins = 0;
    for (const auto& r : res) {
        if (r.threaded_job_id && (r.threaded_job_id != j.id ||
                                 r.lines.size() != static_cast<std::size_t>(machine.selected)))
            return refuse("invalid", "W5 scheduler job or rank count changed before retirement");
        for (const auto& l : r.lines) {
            const auto& real = l.realized;
            if (l.vram_pools_unknown || l.held[idx(Kind::VramReserved)] || real[idx(Kind::VramReserved)])
                return refuse("invalid", "W5 cannot certify an overlapping pool or virtual reservation");
            if (!add(live, std::max(real[idx(Kind::VramCommitted)], real[idx(Kind::VramPools)])) ||
                !add(live, real[idx(Kind::Pageable)]) || !add(live, real[idx(Kind::Misc)]) ||
                !add(pins, real[idx(Kind::Pinned)]))
                return refuse("overflow", "realized W5 commitments overflow");
        }
    }
    if (!add(live, pins)) return refuse("overflow", "realized W5 pins overflow commitment");
    if (live > machine.process_commit || pins > fresh.engine_pinned)
        return refuse("invalid", "W5 live readings fall below realized backing");

    auto outside = j.job_commit - machine.process_commit;
    if (!add(outside, j.peer_hold)) return refuse("overflow", "W5 peer commitment overflows");
    if (outside > j.job_limit.v)
        return refuse("job-object", "W5 peers exceed the scheduler job limit", hb::Reason::JobObject);
    machine.job_object = hb::min(j.process_limit, hb::Bytes::known(j.job_limit.v - outside));
    return std::nullopt;
}

/* Matches a section by name. */
auto by_key(const std::string& key) {
    return [&key](const Section& x) { return x.key == key; };
}

bool any(const std::array<std::int64_t, kKinds>& a) {
    return std::any_of(a.begin(), a.end(), [](std::int64_t v) { return v != 0; });
}

/* Every total the account reports (Totals: held, the sections, pins(), and lent and recalling,
 * which a line never has more of than it has realized) stays within int64 if, for each kind, the
 * bytes held and realized on every unreleased line, each pinned view or single pageable section,
 * and this request's ranks and additional charges sum within int64. A
 * grant only ever lowers those sums afterwards (realize moves held to realized, release_unused,
 * unback, rollback and retire lower them), so checking them at each grant keeps every later total
 * in range. Returns the first kind whose sum passes int64, or nullptr. VramReserved (address space,
 * never compared with a reading) and committed VRAM spread over several cards have no other bound. */
const char* aggregate_overflow(const std::vector<Reservation>& res, const std::vector<Section>& sections,
                               const Request& req) {
    std::array<std::int64_t, kKinds> sum{};
    for (const auto& r : res)
        for (const auto& l : r.lines)
            for (std::size_t k = 0; k < kKinds; ++k)
                if (!add(sum[k], l.held[k]) || !add(sum[k], l.realized[k])) return kind_name(static_cast<Kind>(k));
    const auto section_kind = [](bool pinned) { return pinned ? Kind::Pinned : Kind::Pageable; };
    for (const auto& s : sections) {
        if (s.refs <= 0) continue;
        const auto kind = section_kind(s.pinned);
        const auto copies = s.pinned ? s.refs : 1;
        if (s.bytes > INT64_MAX / copies || !add(sum[idx(kind)], s.bytes * copies))
            return kind_name(kind);
    }
    for (const auto& n : req.ranks) {
        const std::pair<Kind, std::int64_t> parts[] = {
            {Kind::Pinned, n.pinned},         {Kind::Pageable, n.pageable},          {Kind::Misc, n.misc},
            {Kind::VramCommitted, n.vram_committed}, {Kind::VramReserved, n.vram_reserved},
            {Kind::VramPools, n.vram_pools},  {Kind::Pinned, n.checkpoint_pin_bound}};
        for (const auto& [k, v] : parts)
            if (!add(sum[idx(k)], v)) return kind_name(k);
    }
    for (const auto& sec : req.sections) {
        if (!sec.pinned && std::any_of(sections.begin(), sections.end(), by_key(sec.key))) continue;
        if (!add(sum[idx(section_kind(sec.pinned))], sec.bytes)) return kind_name(section_kind(sec.pinned));
    }
    return nullptr;
}

/* a + b for non-negative a and b, saturating at INT64_MAX: a section charge that cannot be counted
 * reads as more than any room, and never wraps into room. */
std::int64_t sat_add(std::int64_t a, std::int64_t b) { return a > INT64_MAX - b ? INT64_MAX : a + b; }

/* bytes x n for non-negative bytes and n, saturating at INT64_MAX. */
std::int64_t sat_mul(std::int64_t bytes, std::int64_t n) {
    return n != 0 && bytes > INT64_MAX / n ? INT64_MAX : bytes * n;
}

bool known_origin(SectionOrigin o) {
    return static_cast<std::uint8_t>(o) <= static_cast<std::uint8_t>(SectionOrigin::LibraryMailbox);
}

const char* origin_name(SectionOrigin o) {
    switch (o) {
    case SectionOrigin::Unstated:       return "unstated";
    case SectionOrigin::TableShare:     return "table-share";
    case SectionOrigin::PipeSection:    return "pipe-section";
    case SectionOrigin::LibraryMailbox: return "library-mailbox";
    }
    return "unknown";
}

/* One token of a libr4d mailbox name, read from the right: a number (digits, optionally signed,
 * as std::to_string writes a long long) or a literal. */
struct NameToken {
    bool        number;
    const char* literal;
};

/* True when s[0, e) ends with the tokens t[0..n) read right to left, and what is left before them
 * (the job) holds no backslash. Each number is the longest run of digits, then either unsigned or
 * signed; with at most six tokens the search is a handful of comparisons. */
bool from_right(const std::string& s, std::size_t e, const NameToken* t, std::size_t n) {
    if (n == 0) return s.find('\\') >= e;
    if (!t->number) {
        const std::size_t len = std::char_traits<char>::length(t->literal);
        return e >= len && s.compare(e - len, len, t->literal) == 0 && from_right(s, e - len, t + 1, n - 1);
    }
    std::size_t d = e;
    while (d > 0 && s[d - 1] >= '0' && s[d - 1] <= '9') --d;
    if (d == e) return false;
    if (from_right(s, d, t + 1, n - 1)) return true;
    return d > 0 && s[d - 1] == '-' && from_right(s, d - 1, t + 1, n - 1);
}

/* A kernel object name as the section checks read it: ASCII upper case lowered, so no case variant
 * of a real name escapes, and one leading Local\ or Global\ removed (an unprefixed name opens the
 * same session-local object). */
std::string object_name_tail(const std::string& key) {
    std::string k = key;
    for (char& c : k)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    for (const char* ns : {"local\\", "global\\"}) {
        const std::size_t len = std::char_traits<char>::length(ns);
        if (k.compare(0, len, ns) == 0) {
            k.erase(0, len);
            break;
        }
    }
    return k;
}

constexpr char kHead[] = "brilliance-";           /* the shared namespace, lowered */
constexpr std::size_t kHeadLen = sizeof kHead - 1;
constexpr char kPipeHead[] = "brilliance-pipe-";  /* rad_pipe_link.h's object_name, lowered */
constexpr std::size_t kPipeHeadLen = sizeof kPipeHead - 1;

}  // namespace

/* ------------------------------------------------------------------ libr4d mailbox names */

bool library_mailbox_key(const std::string& key) {
    /* The forms libr4d writes (ledger.h): r4d_mbsec::name, settle_meet and the coherence check in
     * r4d_ar_entry.hip. Lowered first, so no ASCII case variant of a real name escapes. */
    std::string k = object_name_tail(key);
    if (k.compare(0, kHeadLen, kHead) != 0) return false;
    k.erase(0, kHeadLen);   /* <job>-<tail>; an empty <job> matches too, which only refuses more */
    static constexpr NameToken kInstance[] = {{true, nullptr}, {false, "-ar-"}, {true, nullptr},
                                              {false, "-w"},   {true, nullptr},  {false, "-g"}};
    static constexpr NameToken kSettle[] = {{true, nullptr}, {false, "-settle-"}, {true, nullptr},
                                            {false, "-w"},   {true, nullptr},      {false, "-g"}};
    static constexpr NameToken kCheck[] = {{true, nullptr}, {false, "-check-"}};
    return from_right(k, k.size(), kInstance, 6) || from_right(k, k.size(), kSettle, 6) ||
           from_right(k, k.size(), kCheck, 2);
}

bool brilliance_namespace_key(const std::string& key) {
    return object_name_tail(key).compare(0, kHeadLen, kHead) == 0;
}

/* ------------------------------------------------------------------ section keys and origins */

std::string section_identity_fault(const SectionNeed& sec) {
    if (sec.key.empty()) return "a shared section needs a name";
    if (!known_origin(sec.origin))
        return "section " + sec.key + " names an origin (" + std::to_string(static_cast<unsigned>(sec.origin)) +
               ") that is not a SectionOrigin";
    /* libr4d's mailboxes are in no live reading: declared here, their realization would move their
     * bytes out of every charge (ledger.h, "sections"). A typed origin decides a key the name
     * cannot; no origin admits a key in libr4d's own name forms. */
    if (sec.origin == SectionOrigin::LibraryMailbox || library_mailbox_key(sec.key))
        return "section " + sec.key + " is a libr4d mailbox (" +
               (sec.origin == SectionOrigin::LibraryMailbox
                    ? std::string("its origin says so")
                    : std::string("its key has libr4d's mailbox name form; origin ") + origin_name(sec.origin)) +
               "): no live reading covers its pins, so it is never a shared section of this ledger";
    /* The rest of the Brilliance- namespace: the name cannot say whether the engine maps it (a
     * PP2XTP2 section) or the PPC job or a library made it (ledger.h, SectionOrigin), so only the
     * caller's stated PipeSection origin on rad_pipe_link.h's own form is granted there. */
    if (brilliance_namespace_key(sec.key)) {
        if (sec.origin != SectionOrigin::PipeSection)
            return "section " + sec.key + " is in the Brilliance- namespace, which PP2XTP2 sections share with "
                   "libr4d's mailboxes, the PPC job's objects and libref's host collective, and its origin (" +
                   origin_name(sec.origin) +
                   ") does not say it is a PP2XTP2 section: the name cannot, so only origin pipe-section is "
                   "granted there";
        if (object_name_tail(sec.key).compare(0, kPipeHeadLen, kPipeHead) != 0)
            return "section " + sec.key + " has origin pipe-section but not a PP2XTP2 section's name "
                   "(Brilliance-pipe-<job>-<tag>, rad_pipe_link.h): in the Brilliance- namespace it may be the "
                   "PPC job's own object or a library's, never a section the engine maps";
    }
    return std::string();
}

/* ------------------------------------------------------------------ complete requests */

std::vector<int> vram_unrecorded(const Request& req) {
    std::vector<int> ranks;
    for (const auto& n : req.ranks)
        if (!n.vram_committed_known) ranks.push_back(n.rank);
    return ranks;
}

bool incomplete_request(const Request& req, std::string* why) {
    const bool lower_bound = req.pins_lower_bound || !req.pins_unrecorded.empty();
    const std::vector<int> vram = vram_unrecorded(req);
    if (!lower_bound && vram.empty()) return false;
    if (why) {
        std::string parts;
        if (lower_bound) {
            std::string names;
            for (const auto& n : req.pins_unrecorded) names += (names.empty() ? "" : ", ") + n;
            parts = "the request's pins are a lower bound (" + (names.empty() ? std::string("an input") : names) +
                    " not recorded)";
        }
        if (!vram.empty()) {
            std::string ranks;
            for (int r : vram) ranks += (ranks.empty() ? "" : ", ") + std::to_string(r);
            parts += (parts.empty() ? "" : "; ") + std::string("the committed VRAM of rank ") + ranks +
                     " is not recorded (never read as 0), so no card can be shown to hold it";
        }
        *why = std::move(parts);
    }
    return true;
}

/* ------------------------------------------------------------------ sessions */

void Ledger::open(SessionId id) {
    static_assert(std::is_nothrow_move_constructible_v<SessionRecord>);
    SessionRecord s;
    s.id = id;
    s.opened_generation = generation_;
    sessions_.push_back(std::move(s));
}

SessionId Ledger::open_host_session() {
    if (last_host_session_ == UINT64_MAX) return 0;
    const SessionId id = last_host_session_ + 1;
    open(id);   /* push_back is the last throwing step. Never publish a gap. */
    last_host_session_ = id;
    return id;
}

std::optional<SessionState> Ledger::session_state(SessionId id) const {
    if (const auto* s = session(id)) return s->state;
    /* Only fully Closed rows can disappear. Direct opens leave the watermark at zero. */
    if (id && id <= last_host_session_) return SessionState::Closed;
    return std::nullopt;
}

bool Ledger::has_session(SessionId id) const { return session_state(id).has_value(); }

const SessionRecord* Ledger::session(SessionId id) const {
    for (const auto& s : sessions_)
        if (s.id == id) return &s;
    return nullptr;
}

SessionRecord* Ledger::session_mut(SessionId id) {
    for (auto& s : sessions_)
        if (s.id == id) return &s;
    return nullptr;
}

void Ledger::mark_closed(SessionRecord& s) noexcept {
    s.state = SessionState::Closed;
    /* Move-assign from an empty vector with the same allocator. This releases the id
     * buffer without constructing a temporary (even a debug iterator proxy) here. */
    s.reservations = std::move(empty_ids_);
    if (last_host_session_) s.closed_order = ++host_closures_;
}

std::uint64_t Ledger::discarded_sessions() const noexcept {
    return host_closures_ > kClosedSessionWindow ? host_closures_ - kClosedSessionWindow : 0;
}

/* Called after the last use of session pointers, once for a whole stop. Stable in-place
 * compaction moves rows without allocating and changes neither generation nor epoch. */
void Ledger::trim_history() noexcept {
    static_assert(std::is_nothrow_move_assignable_v<SessionRecord>);
    const auto cutoff = discarded_sessions();
    if (!cutoff) return;
    sessions_.erase(std::remove_if(sessions_.begin(), sessions_.end(), [cutoff](const SessionRecord& s) {
        return s.state == SessionState::Closed && s.closed_order <= cutoff;
    }), sessions_.end());
}

bool Ledger::close(SessionId id, std::string* why) {
    SessionRecord* s = session_mut(id);
    if (!s || s->state != SessionState::Open) {
        if (why) {
            const auto state = session_state(id);
            *why = "session " + std::to_string(id) + " is not open" +
                   (state ? std::string(" (") + session_state_name(*state) + ")" : std::string());
        }
        return false;
    }
    if (s->reservations.empty() && borrowed_by(id) == 0) {
        mark_closed(*s);
        trim_history();
    } else {
        /* A pending free is still charged: every reservation stays until the engine retires it. */
        s->state = SessionState::Retiring;
        for (ReservationId rid : s->reservations)
            if (Reservation* r = find_mut(rid)) r->state = ResState::Retiring;
    }
    ++generation_;
    return true;
}

std::size_t Ledger::abandon_all() {
    std::size_t n = 0;
    bool changed = false;
    for (auto& s : sessions_) {
        if (s.state != SessionState::Open && s.state != SessionState::Retiring) continue;
        changed = true;
        /* Nothing held, lent or borrowed: nothing is left to release or to show, so the stop
         * closes it rather than leave a record no later call could clear. */
        if (holds_nothing(s)) {
            mark_closed(s);
            continue;
        }
        /* Still owes something: recorded and still charged, until a late retire or completion. */
        s.state = SessionState::Abandoned;
        for (ReservationId rid : s.reservations)
            if (Reservation* r = find_mut(rid)) r->state = ResState::Retiring;
        ++n;
    }
    trim_history();
    /* Every outstanding loan is recalled by the stop, whichever side the stop left behind: the
     * engine that completes it late presents this fence (it is in the View). A recall already in
     * flight keeps its fence, since its completion may still arrive. */
    for (auto& l : loans_) {
        if (l.abandoned) continue;
        l.abandoned = true;
        if (l.state == LoanState::Lent) {
            l.state = LoanState::Recalling;
            l.fence = next_fence_++;
        }
        changed = true;
    }
    if (changed) ++generation_;
    return n;
}

std::size_t Ledger::count(SessionState st) const {
    return static_cast<std::size_t>(
        std::count_if(sessions_.begin(), sessions_.end(), [&](const SessionRecord& s) { return s.state == st; }));
}

/* No unreleased reservation and no outstanding loan borrowed: a lent loan always has an owner
 * reservation, so a session that only lends is not empty. */
bool Ledger::holds_nothing(const SessionRecord& s) const {
    for (ReservationId rid : s.reservations)
        if (find(rid) != nullptr) return false;
    return borrowed_by(s.id) == 0;
}

bool Ledger::settle_session(SessionId id) {
    SessionRecord* s = session_mut(id);
    if (!s) return false;
    s->reservations.erase(std::remove_if(s->reservations.begin(), s->reservations.end(),
                                         [&](ReservationId rid) { return find(rid) == nullptr; }),
                          s->reservations.end());
    if (s->reservations.empty() && borrowed_by(id) == 0 &&
        (s->state == SessionState::Retiring || s->state == SessionState::Abandoned)) {
        mark_closed(*s);
        trim_history();
        return true;
    }
    return false;
}

/* ------------------------------------------------------------------ the account */

const Reservation* Ledger::find(ReservationId id) const {
    for (const auto& r : res_)
        if (r.id == id) return &r;
    return nullptr;
}

Reservation* Ledger::find_mut(ReservationId id) {
    for (auto& r : res_)
        if (r.id == id) return &r;
    return nullptr;
}

Totals Ledger::totals() const {
    /* Every sum capped, never wrapped; a grant keeps each in range (aggregate_overflow). */
    Totals t;
    for (const auto& r : res_)
        for (const auto& l : r.lines) {
            for (std::size_t k = 0; k < kKinds; ++k) add_capped(t.held[k], l.held[k]);
            if (l.vram_pools_unknown) ++t.vram_pools_unknown;
        }
    /* Shared sections (ledger.h, SHARED SECTIONS): the physical bytes once while no view is live,
     * and a pin for every further pending view of a pinned section. Saturating, never wrapping. */
    for (const auto& s : sections_) {
        const std::int64_t pending = std::int64_t{s.refs} - s.mapped;
        if (s.refs <= 0 || pending <= 0 || s.bytes <= 0) continue;
        std::int64_t views = pending;
        if (s.mapped == 0) {
            std::int64_t& physical = s.pinned ? t.sections_pinned : t.sections_pageable;
            physical = sat_add(physical, s.bytes);
            views = pending - 1;   /* the physical charge is one view's pin already */
        }
        if (s.pinned) t.section_views_pinned = sat_add(t.section_views_pinned, sat_mul(s.bytes, views));
    }
    /* Reported, never charged: a lent byte is realized, so the live reading already holds it. */
    for (const auto& l : loans_) {
        add_capped(t.lent[idx(l.kind)], l.bytes);
        if (l.state == LoanState::Recalling) add_capped(t.recalling[idx(l.kind)], l.bytes);
        ++t.loans;
    }
    return t;
}

View Ledger::view() const {
    View v;
    v.generation = generation_;
    v.epoch = epoch_;
    v.totals = totals();
    v.sessions = sessions_;
    v.discarded_sessions = discarded_sessions();
    v.reservations = res_;
    v.sections = sections_;
    v.loans = loans_;
    return v;
}

Admission Ledger::decide(SessionId sid, const Request& req, const Capacity& fresh,
                         const hb::Policy& policy, bool grant) const {
    const auto state = session_state(sid);
    if (!state) return refuse("unknown-session", "session " + std::to_string(sid) + " is not known to this host");
    if (*state != SessionState::Open)
        return refuse("session-closed", "session " + std::to_string(sid) + " is " +
                                            session_state_name(*state) + ": no new reservation");
    return decide_capacity(req, fresh, policy, grant);
}

Admission Ledger::decide_capacity(const Request& req, const Capacity& fresh, const hb::Policy& policy,
                                  bool grant) const {
    /* A reading taken before a realization or a bound drop may miss live charges
     * or have started under a different private job rule. */
    if (fresh.epoch < epoch_)
        return refuse("stale-capacity", "the capacity reading predates the ledger's latest change (epoch " +
                                            std::to_string(fresh.epoch) + " < " + std::to_string(epoch_) +
                                            "); read the machine again and retry");
    /* An epoch this ledger has not reached was not read from it (another ledger's, or a wrapped or
     * garbage stamp): it proves nothing about which realizations the reading shows. */
    if (fresh.epoch > epoch_)
        return refuse("invalid", "the capacity reading is stamped with epoch " + std::to_string(fresh.epoch) +
                                     ", ahead of this ledger's " + std::to_string(epoch_) +
                                     ": it was not stamped from this ledger; stamp it with the ledger's epoch "
                                     "(Host::live_epoch) before reading the machine, and retry");

    /* At saturation even an equal stamp can predate a transfer. Keep cleanup possible,
     * but never decide on a stamp that can no longer be invalidated. */
    if (epoch_ == UINT64_MAX)
        return refuse("overflow", "the ledger's capacity epoch is exhausted");

    /* Re-evaluate under the host lock, including grants made while this capture was
     * unlocked. An ordinary request or a VMM capability cannot opt another owner out. */
    const bool threaded = req.private_threaded_commit ||
        std::any_of(res_.begin(), res_.end(), [](const Reservation& r) { return r.threaded_job_id != 0; });
    const bool one_card = req.private_card_commit ||
        std::any_of(res_.begin(), res_.end(), [](const Reservation& r) { return r.private_card_commit; });
    const bool private_job = threaded || one_card;
    if (threaded && one_card)
        return refuse("invalid", "W5 and TP1 private job contracts cannot overlap");
    if (req.private_threaded_commit && !threaded_commit_shape(req))
        return refuse("invalid", "W5 requires ordered TP2 or TP4 ranks with distinct buses and ordinary pools");
    if (req.private_card_commit && (req.ranks.size() != 1 || req.ranks[0].rank != 0 ||
                                    req.ranks[0].card < 0 || req.ranks[0].card > 255))
        return refuse("invalid", "private job admission needs one rank 0 with a PCI bus in 0-255");
    if (private_job && (!req.sections.empty() || !sections_.empty()))
        return refuse("invalid", "private job admission cannot prove shared section commitment");

    /* The request's own sums, every amount checked. */
    std::int64_t pins_new = 0, pageable_new = 0, misc_new = 0, pools_new = 0;
    std::vector<int> seen_ranks;
    std::vector<int> pools_unrecorded;
    for (const auto& n : req.ranks) {
        if (std::find(seen_ranks.begin(), seen_ranks.end(), n.rank) != seen_ranks.end())
            return refuse("invalid", "rank " + std::to_string(n.rank) + " appears twice in one request");
        seen_ranks.push_back(n.rank);
        if (threaded && (!n.vram_pools_known || n.vram_reserved != 0))
            return refuse("invalid", "W5 requires recorded ordinary pools without virtual reservations");
        std::int64_t probe = 0;
        if (n.vram_committed < 0 || n.vram_reserved < 0 || n.vram_pools < 0 || !add(probe, n.vram_committed) ||
            !add(probe, n.vram_reserved))
            return refuse("invalid", "rank " + std::to_string(n.rank) +
                                         " asks for a negative or overflowing VRAM amount");
        if (!n.vram_committed_known && n.vram_committed != 0)
            return refuse("invalid", "rank " + std::to_string(n.rank) +
                                         "'s committed VRAM is not recorded but carries a size");
        if (!n.vram_pools_known) {
            if (n.vram_pools != 0)
                return refuse("invalid", "rank " + std::to_string(n.rank) +
                                             "'s card pools are not recorded but carry a size");
            pools_unrecorded.push_back(n.rank);
        }
        /* The card pools are part of the rank's committed VRAM (ledger.h, vram_pools): with both
         * recorded, pools past it would charge the job object for bytes no card is asked to hold.
         * A committed figure not recorded bounds nothing here (incomplete-request decides it). */
        if (n.vram_committed_known && n.vram_pools_known && n.vram_pools > n.vram_committed)
            return refuse("invalid", "rank " + std::to_string(n.rank) + "'s card pools (" +
                                         std::to_string(n.vram_pools) + " bytes) exceed its committed VRAM (" +
                                         std::to_string(n.vram_committed) +
                                         " bytes), of which they are a part");
        if (!add(pools_new, n.vram_pools))
            return refuse("overflow", "the card pools of rank " + std::to_string(n.rank) + " overflow the request");
        if (!add(pins_new, n.pinned) || !add(pageable_new, n.pageable) || !add(misc_new, n.misc))
            return refuse(n.pinned < 0 || n.pageable < 0 || n.misc < 0 ? "invalid" : "overflow",
                          "rank " + std::to_string(n.rank) + " asks for a negative or overflowing host amount");
        /* A tagged checkpoint bound is a pin in full until it is reconciled (ledger.h, CHECKPOINT
         * BOUND): charged with the rank's other pins, against every room they are. */
        if (n.checkpoint_pin_bound < 0)
            return refuse("invalid", "rank " + std::to_string(n.rank) + "'s checkpoint pin bound is negative (" +
                                         std::to_string(n.checkpoint_pin_bound) + " bytes)");
        if (!add(pins_new, n.checkpoint_pin_bound))
            return refuse("overflow", "rank " + std::to_string(n.rank) +
                                          "'s checkpoint pin bound overflows the request's pins");
    }
    std::vector<std::string> seen_keys;
    std::int64_t views_new = 0;   /* pins of new views of sections this process already holds */
    for (const auto& sec : req.sections) {
        if (sec.key.empty() || sec.bytes < 0)
            return refuse("invalid", "a shared section needs a name and a size of at least 0");
        /* The key and origin, as Host::admit_live checks them before any reading (ledger.h,
         * section_identity_fault): no libr4d mailbox, whatever origin it claims, and no other
         * Brilliance- key unless stated a PP2XTP2 section. */
        const std::string fault = section_identity_fault(sec);
        if (!fault.empty()) return refuse("invalid", fault);
        if (std::find(seen_keys.begin(), seen_keys.end(), sec.key) != seen_keys.end())
            return refuse("invalid", "section " + sec.key + " appears twice in one request");
        seen_keys.push_back(sec.key);
        const auto it = std::find_if(sections_.begin(), sections_.end(), by_key(sec.key));
        if (it != sections_.end()) {
            if (it->bytes != sec.bytes || it->pinned != sec.pinned)
                return refuse("invalid", "section " + sec.key + " is already mapped in this process as " +
                                             gib(it->bytes) + (it->pinned ? " pinned" : " pageable") +
                                             "; one section has one size");
            /* Its physical bytes are charged or resident once in this process already; this
             * reference maps a view of its own, which pins again (pin cap and job room) and takes
             * no RAM or commit of its own. A pageable view asks for nothing. */
            if (sec.pinned && !add(views_new, sec.bytes))
                return refuse("overflow", "section " + sec.key + "'s view overflows the request");
            continue;
        }
        if (!add(sec.pinned ? pins_new : pageable_new, sec.bytes))
            return refuse("overflow", "section " + sec.key + " overflows the request");
    }

    /* Pins that are only a lower bound (an input was not recorded): a dry estimate decides on what
     * it has and says so; a grant on them could pin past the cap by what is missing, so none is
     * made. A request that names an unrecorded input is a lower bound whatever its flag says.
     * Committed VRAM not recorded is the same: a grant would commit on a card no reading was asked
     * for, so none is made; the dry estimate lists the rank and checks no card for it. */
    const bool lower_bound = req.pins_lower_bound || !req.pins_unrecorded.empty();
    const std::vector<int> vram_missing = vram_unrecorded(req);
    std::string missing;
    if ((grant || threaded) && incomplete_request(req, &missing)) {
        Admission a = refuse("incomplete-request",
                             (req.what.empty() ? std::string() : req.what + ": ") + missing +
                                 "; nothing is reserved until every pinned input" +
                                 (vram_missing.empty() ? "" : " and every rank's committed VRAM") +
                                 " is recorded, a known 0 included");
        a.pins_lower_bound = lower_bound;
        a.vram_unrecorded = vram_missing;
        return a;
    }

    /* Host memory: the existing arithmetic, with what the ledger holds as planned pins and RAM and
     * what is real as the live reading. */
    auto machine_for_host = fresh.machine;
    if (threaded) {
        if (auto fault = threaded_room(req, res_, fresh, machine_for_host)) return std::move(*fault);
    }
    const Totals t = totals();
    hb::Charges claim;
    claim.pinned_now = fresh.engine_pinned;
    claim.lib_pinned = fresh.lib_pinned;
    claim.pins_still = t.resident_pins();   /* section views are a pin only: decided below */
    claim.pins_new = pins_new;
    claim.pageable_new = t.held[idx(Kind::Pageable)];
    claim.misc = t.held[idx(Kind::Misc)];
    if (!add(claim.pageable_new, t.sections_pageable) || !add(claim.pageable_new, pageable_new) ||
        !add(claim.misc, misc_new) || fresh.engine_pinned < 0 || fresh.lib_pinned < 0)
        return refuse("overflow", "the ledger's totals overflow with this request");
    /* The card pools against a Windows job object, as admit_pool_commit charges them: every pool
     * this process has granted and not yet allocated, and this request's. An allocated pool is in
     * process_commit already (realize() took it off the held line), so it is charged once.
     * Only ordinary W2 accounting trusts VirtualMemory to exclude all these pools. */
    std::int64_t pools = t.held[idx(Kind::VramPools)];
    if (!add(pools, pools_new)) return refuse("overflow", "the process's card pools overflow with this request");
    const bool pools_charged = private_job || fresh.pool_backing != PoolBacking::VirtualMemory;
    if (pools_charged) claim.vram_commit = pools;
    if (private_job) {
        const auto job = fresh.machine.job_object;
        if ((job.state == hb::State::Known && job.v < 0) || fresh.machine.process_commit < -1)
            return refuse("invalid", "invalid private job or process commitment reading");
        if (fresh.pool_backing != PoolBacking::Unknown && fresh.pool_backing != PoolBacking::HipMalloc &&
            fresh.pool_backing != PoolBacking::VirtualMemory)
            return refuse("invalid", "invalid private job pool backing");
        if (req.private_card_commit && (!req.ranks[0].vram_pools_known ||
                                        (req.ranks[0].vram_committed > 0 && pools_new == 0)))
            return refuse("invalid", "private job admission needs a recorded ordinary device bound");

        /* hb takes vram_commit only from the job. Its other inputs already charge RAM,
         * system commit, pins (including the checkpoint bound) and process_commit.
         * Extend just that job debit. For an ordinary line the pools may omit native
         * allocations. Top up to the larger held figure per line, since the physical
         * and job receipts may arrive separately. W5 lines are ordinary too:
         * sum max(held physical, held pools) PER LINE. Only W3 supplies
         * a smaller certified ordinary bound. Never add a pool to its own backing. */
        auto& debit = claim.vram_commit;
        if (!add(debit, claim.pageable_new) || !add(debit, claim.misc))
            return refuse("overflow", "pending private host and device commitment overflow");
        const auto cover_ordinary = [&](std::int64_t physical, std::int64_t included) {
            return physical <= included || add(debit, physical - included);
        };
        for (const auto& r : res_) {
            if (r.private_card_commit) continue;
            for (const auto& l : r.lines)
                if (!cover_ordinary(l.held[idx(Kind::VramCommitted)], l.held[idx(Kind::VramPools)]))
                    return refuse("overflow", "held ordinary device commitment overflows the job charge");
        }
        if (!req.private_card_commit) {
            for (const auto& n : req.ranks)
                if (!cover_ordinary(n.vram_committed, n.vram_pools))
                    return refuse("overflow", "requested ordinary device commitment overflows the job charge");
        }

        /* Check representability across kinds without billing these inputs twice.
         * hb still decides the actual limit, including Unknown and unread process commit. */
        auto total = debit;
        if (!add(total, claim.pins_still) || !add(total, claim.pins_new) ||
            (job.state == hb::State::Known && fresh.machine.process_commit >= 0 &&
             !add(total, fresh.machine.process_commit)))
            return refuse("overflow", "the private job commitment exceeds a 64-bit byte count");
        if (threaded && (!add(total, fresh.threaded_job.job_commit - fresh.machine.process_commit) ||
                         !add(total, fresh.threaded_job.peer_hold)))
            return refuse("overflow", "aggregate scheduler job commitment exceeds a 64-bit byte count");
    }
    /* Every live pin in full, as the engine's host admission charges them (host_admit's pinned_now
     * is process_host_pins(), every pin the process holds, with no library allowance). hb::admit's
     * allowance (the first kPinMarginBytes of lib_pinned cost nothing) is the live pin path's rule
     * and stays there unchanged; an admission here must not admit what the stricter rule refuses,
     * or it would grant up to that margin more than the reference whenever a library holds pins,
     * and a section realized into lib_pinned would leave its bytes charged nowhere. */
    hb::Charges full = claim;
    full.lib_pinned = 0;
    if (!add(full.pinned_now, fresh.lib_pinned))
        return refuse("overflow", "the process's live pins overflow");
    /* Both rules, the stricter verdict: the full charge is decided first; the allowance's verdict
     * can only refuse where the full one does today, and is kept so a later change to hb cannot
     * widen this admission. */
    const auto stricter = [&](const hb::Snapshot& machine, const hb::Charges& with_full,
                              const hb::Charges& with_allowance) {
        hb::Verdict w = hb::admit(machine, with_full, policy);
        if (w.ok) {
            hb::Verdict live = hb::admit(machine, with_allowance, policy);
            if (!live.ok) w = std::move(live);
        }
        return w;
    };
    const auto host_refusal = [&](const hb::Verdict& w) {
        const std::string what = req.what.empty() ? std::string() : req.what + ": ";
        Admission a = refuse(hb::reason_code(w.why), hb::refusal(w.why, what + w.text), w.why);
        a.budget = w.b;
        return a;
    };
    /* Pending and requested section views: a pin each against the process pin cap, and no RAM,
     * commit or job object of their own (ledger.h, SHARED SECTIONS). hb::Charges has no pin that
     * takes no RAM, so the pin cap is decided on its own: the same hb::admit, with the views as
     * planned and new pins, on a copy of the reading whose RAM, commit and job-object rooms are
     * Unbounded (no room is taken from them, so only the pin cap can refuse). Its verdict comes
     * first, as hb decides the pin cap before the other rooms. */
    std::optional<hb::Verdict> view_verdict;
    if (t.section_views_pinned > 0 || views_new > 0) {
        hb::Snapshot pins_only = fresh.machine;
        pins_only.ram_avail = pins_only.commit_avail = pins_only.job_object = hb::Bytes::unbounded();
        hb::Charges views = claim;
        if (!add(views.pins_still, t.section_views_pinned) || !add(views.pins_new, views_new))
            return refuse("overflow", "the pins of this process's section views overflow with this request");
        hb::Charges views_full = full;
        views_full.pins_still = views.pins_still;
        views_full.pins_new = views.pins_new;
        view_verdict = stricter(pins_only, views_full, views);
    }
    /* Every host room, exactly: the physical bytes of the sections once, no view. It is evaluated
     * even when the view pass refuses, so that every verdict reports the real RAM, commit and
     * job-object rooms (the view pass sees them as Unbounded) with the views' room for pins laid
     * over them (the W2 review's F4). */
    hb::Verdict v = stricter(machine_for_host, full, claim);
    if (view_verdict) {
        /* Reported room for pins: what the section views leave of the pin cap. */
        const hb::Budget& pins = view_verdict->b;
        v.b.pin_room = pins.pin_room;
        const hb::Bytes admissible = hb::min(v.b.admissible_pins, pins.pin_room);
        if (admissible != v.b.admissible_pins) v.b.limiting = pins.limiting;
        v.b.admissible_pins = admissible;
        if (!view_verdict->ok) {
            hb::Verdict w = *view_verdict;   /* the pin cap's reason and text */
            w.b = v.b;                       /* and the real rooms */
            return host_refusal(w);
        }
    }
    if (!v.ok) return host_refusal(v);

    /* The live pin path's physical check on views of a section that is already resident (the W2
     * review's F1; ledger.h, SHARED SECTIONS, "Extra views"). The native backend charges every
     * rad_dev_map_* view through pin_reserve, whose hb::admit_pin refuses (physical-now) unless
     * Available, read again at map time, less its physical reserve still covers the view's
     * bytes, although a second view of resident pages takes no RAM. The physical pass above
     * charges those pages once and leaves the view no RAM, so it alone could grant a view that
     * the live path refuses during setup. A view mapped while no other view of its section is
     * live is safe already: its section's bytes are among the charges the floor is kept above.
     * Every further view -- a requested reference on a key this process holds, a pending
     * reference past the first while no view is live, every pending reference while one is --
     * needs, transiently and without being charged, its bytes plus the reserve. The worst case
     * at its map time is every grant of this process made real and this request granted: the
     * reading's Available less every physical charge above (pins_still, pageable_new, misc and
     * pins_new; what is real is in the reading already). Only the largest such view decides,
     * since a view takes no RAM once it is mapped. Asked on every admission while one is pending,
     * so a later, unrelated grant cannot spend that transient room. Decided by hb::admit_pin
     * itself on that projected reading: the pin cap is the view pass's (so it is Unbounded
     * here), and the physical reserve is the live path's default, which a policy may raise and
     * never lower. An Unknown Available fails closed (unknown-ram, and the physical pass refuses
     * it first); an explicitly Unbounded one stays unlimited. Every subtraction is of a
     * non-negative charge from a non-negative room, stopped at the first that does not fit, so
     * nothing wraps. A request with no extra view, pending or asked, never reads the reserve. */
    std::int64_t extra_view = 0;
    for (const auto& s : sections_) {
        if (!s.pinned || s.bytes <= 0 || s.refs <= 0) continue;
        const std::int64_t pending = std::int64_t{s.refs} - s.mapped;
        if ((s.mapped > 0 ? pending : pending - 1) > 0) extra_view = std::max(extra_view, s.bytes);
    }
    for (const auto& sec : req.sections)
        if (sec.pinned && std::any_of(sections_.begin(), sections_.end(), by_key(sec.key)))
            extra_view = std::max(extra_view, sec.bytes);
    if (extra_view > 0) {
        hb::Snapshot at_map = fresh.machine;
        at_map.shared_budget = hb::Bytes::unbounded();   /* the pin cap: decided by the view pass */
        at_map.pin_override = 0;
        at_map.pin_override_invalid = false;
        if (at_map.ram_avail.state == hb::State::Known) {
            std::int64_t left = at_map.ram_avail.v;
            for (const std::int64_t cost : {claim.pins_still, claim.pageable_new, claim.misc, claim.pins_new}) {
                if (cost > left) {
                    left = 0;   /* fails the check below: no Available is left at all */
                    break;
                }
                left -= cost;
            }
            at_map.ram_avail = hb::Bytes::known(left);
        }
        hb::Policy live = policy;
        live.phys_reserve = std::max(policy.phys_reserve, hb::Policy{}.phys_reserve);
        hb::Charges view_pin;
        view_pin.pins_new = extra_view;
        const hb::Verdict pn = hb::admit_pin(at_map, view_pin, live);
        if (!pn.ok) {
            const std::string what = req.what.empty() ? std::string() : req.what + ": ";
            std::string text = pn.text;
            if (pn.why == hb::Reason::PhysicalNow)
                text = "a further view of a resident shared section (" + gib(extra_view) +
                       ") is pinned through the live pin path, which needs it plus the " +
                       gib(live.phys_reserve) + " physical reserve in Available when it is mapped; with every grant "
                       "of this process made real, Available would be " + gib(at_map.ram_avail.v);
            Admission a = refuse(hb::reason_code(pn.why), hb::refusal(pn.why, what + text), pn.why);
            a.budget = v.b;
            return a;
        }
    }
    /* Pools of unrecorded size, this request's or still held, cannot be shown to fit a job object
     * that may be charged for them: refused, never read as 0. */
    if (pools_charged && fresh.machine.job_object.state != hb::State::Unbounded &&
        (!pools_unrecorded.empty() || t.vram_pools_unknown != 0)) {
        const std::string what = req.what.empty() ? std::string() : req.what + ": ";
        Admission a = refuse(hb::reason_code(hb::Reason::JobObject),
                             hb::refusal(hb::Reason::JobObject,
                                         what + "the card pools of " +
                                             (!pools_unrecorded.empty()
                                                  ? "rank " + std::to_string(pools_unrecorded.front()) +
                                                        " of this request"
                                                  : std::to_string(t.vram_pools_unknown) +
                                                        " held line(s) of this process") +
                                             " are not recorded, and the pools may be hipMalloc memory, which "
                                             "Windows charges to the job object's commit limit"),
                             hb::Reason::JobObject);
        a.budget = v.b;
        return a;
    }

    /* The process-per-card job's room: every pin this process has granted and not yet made, and
     * this request's (what is real is already in the job's ledger, which gave the room). */
    if (fresh.job_pin_room.state != hb::State::Unbounded) {
        std::int64_t job_need = t.pins();   /* every pending section view included: one pin each */
        if (!add(job_need, pins_new) || !add(job_need, views_new)) return refuse("overflow", "the job's pins overflow");
        if (fresh.job_pin_room.state == hb::State::Unknown || job_need > fresh.job_pin_room.v) {
            Admission a = refuse("job-limit",
                                 hb::refusal(hb::Reason::JobPinLimit,
                                             fresh.job_pin_room.state == hb::State::Unknown
                                                 ? "the process-per-card job's pin room cannot be read"
                                                 : "the job would pin " + gib(job_need) +
                                                       " past what it holds, against " +
                                                       gib(fresh.job_pin_room.v) + " of room"),
                                 hb::Reason::JobPinLimit);
            a.budget = v.b;
            return a;
        }
    }

    /* VRAM: committed bytes on each card against its free reading; reserved address space is not
     * physical and is never charged here, so a rank that only reserves addresses asks for no card.
     * Only one Known, non-negative reading for the card can show committed bytes fit. No identified
     * card, a missing, Unknown or Unbounded reading (no finite figure), a negative one or one given
     * twice cannot: a dry estimate lists the card with its reason and decides the rest; a grant
     * refuses below, after every card has been looked at, and lists them all. */
    Admission ok;
    ok.ok = true;
    ok.budget = v.b;
    ok.pins_lower_bound = lower_bound;
    ok.vram_unrecorded = vram_missing;
    std::vector<int> cards;
    for (const auto& n : req.ranks)
        if (n.vram_committed > 0 && std::find(cards.begin(), cards.end(), n.card) == cards.end())
            cards.push_back(n.card);
    for (int card : cards) {
        /* Every sum checked: an overflow refuses before the card is compared, never wraps into
         * room and is never skipped. */
        const std::string on = card < 0 ? std::string("no identified card") : "card pci-bus:" + std::to_string(card);
        std::int64_t need = 0;
        for (const auto& r : res_)
            for (const auto& l : r.lines)
                if (l.card == card && !add(need, l.held[idx(Kind::VramCommitted)]))
                    return refuse("overflow", "the VRAM this process holds committed on " + on +
                                                  " (reservation " + std::to_string(r.id) + " rank " +
                                                  std::to_string(l.rank) +
                                                  " and those before it) overflows a 64-bit byte count; "
                                                  "nothing is reserved");
        const std::int64_t held_on_card = need;
        for (const auto& n : req.ranks)
            if (n.card == card && !add(need, n.vram_committed))
                return refuse("overflow", "the VRAM committed on " + on + " overflows a 64-bit byte count: " +
                                              std::to_string(held_on_card) + " bytes held by this process, plus rank " +
                                              std::to_string(n.rank) + "'s " + std::to_string(n.vram_committed) +
                                              " and this request's ranks before it" +
                                              (req.what.empty() ? std::string() : " (" + req.what + ")") +
                                              "; nothing is reserved");
        const CardRoom* room = nullptr;
        const char* unverified = nullptr;
        if (card < 0) {
            unverified = "card-not-identified";
        } else {
            for (const auto& c : fresh.cards) {
                if (c.card != card) continue;
                if (room) {
                    unverified = "vram-duplicate";   /* two readings for one card: neither is the room */
                    break;
                }
                room = &c;
            }
            if (!unverified) {
                if (!room || room->vram_free.state == hb::State::Unknown)
                    unverified = "vram-not-read";
                else if (room->vram_free.state == hb::State::Unbounded)
                    unverified = "vram-unbounded";   /* no finite figure: not room */
                else if (threaded && room->vram_free.state != hb::State::Known)
                    unverified = "vram-invalid";
                else if (room->vram_free.v < 0)
                    unverified = "vram-negative";
            }
        }
        if (unverified) {
            ok.unverified_cards.push_back(card);   /* never read as zero or as room */
            ok.unverified_reasons.push_back(unverified);
            continue;
        }
        if (need > room->vram_free.v) {
            Admission a = refuse("vram", "card pci-bus:" + std::to_string(card) + " would need " + gib(need) +
                                             " of VRAM committed against " + gib(room->vram_free.v) + " free" +
                                             (req.what.empty() ? "" : " (" + req.what + ")"));
            a.budget = v.b;
            a.unverified_cards = ok.unverified_cards;
            a.unverified_reasons = ok.unverified_reasons;
            a.pins_lower_bound = lower_bound;
            return a;
        }
    }
    /* Every total of the account across grants, ranks and cards, address-only bytes included: a
     * grant that would take one past int64 is refused, so totals() and view() never wrap. Decided
     * after the per-card sums so a card's own overflow keeps its text. */
    if (const char* kind = aggregate_overflow(res_, sections_, req)) {
        Admission a = refuse("overflow", "the " + std::string(kind) +
                                             " bytes this process holds or has realized, with this request's" +
                                             (req.what.empty() ? std::string() : " (" + req.what + ")") +
                                             ", pass a 64-bit byte count; nothing is reserved");
        a.budget = v.b;
        a.unverified_cards = ok.unverified_cards;
        a.unverified_reasons = ok.unverified_reasons;
        a.pins_lower_bound = lower_bound;
        return a;
    }
    if ((grant || threaded) && !ok.unverified_cards.empty()) {
        /* No grant for committed VRAM that no finite reading shows fits: a reading that is missing,
         * Unknown or Unbounded is unknown-vram (read the card and retry); no identified card, a
         * negative reading or one given twice is a malformed request or capacity (invalid). The
         * first card in request order names the code; the text and the lists name every one. */
        const std::string& first = ok.unverified_reasons.front();
        const bool unread = first == "vram-not-read" || first == "vram-unbounded";
        std::string which;
        for (std::size_t i = 0; i < ok.unverified_cards.size(); ++i)
            which += std::string(i ? ", " : "") +
                     (ok.unverified_cards[i] < 0 ? std::string("no identified card")
                                                 : "pci-bus:" + std::to_string(ok.unverified_cards[i])) +
                     " (" + ok.unverified_reasons[i] + ")";
        Admission a = refuse(unread ? "unknown-vram" : "invalid",
                             (req.what.empty() ? std::string() : req.what + ": ") +
                                 "VRAM is committed where no finite card reading shows it fits: " + which +
                                 "; nothing is reserved on it");
        a.budget = v.b;
        a.unverified_cards = ok.unverified_cards;
        a.unverified_reasons = ok.unverified_reasons;
        a.pins_lower_bound = lower_bound;
        return a;
    }
    return ok;
}

Admission Ledger::plan(SessionId sid, const Request& req, const Capacity& fresh, const hb::Policy& policy) const {
    Admission a = decide(sid, req, fresh, policy, /*grant=*/false);
    a.generation = generation_;
    a.pins_lower_bound = req.pins_lower_bound || !req.pins_unrecorded.empty();   /* on every verdict */
    a.vram_unrecorded = vram_unrecorded(req);
    return a;
}

Admission Ledger::preflight(const Request& req, const Capacity& fresh, const hb::Policy& policy) const {
    /* plan() without a session: the same decision an Open session gets, recorded nowhere. */
    Admission a = decide_capacity(req, fresh, policy, /*grant=*/false);
    a.id = 0;
    a.generation = generation_;
    a.pins_lower_bound = req.pins_lower_bound || !req.pins_unrecorded.empty();
    return a;
}

Admission Ledger::reserve(SessionId sid, const Request& req, const Capacity& fresh,
                          std::uint64_t planned_generation, const hb::Policy& policy) {
    return reserve_probed(sid, req, fresh, planned_generation, policy, nullptr, nullptr);
}

/* The grant is strongly exception-safe: it is built in two phases.
 *
 * STAGE: everything the grant adds -- the reservation with its lines, what and section references,
 * the sections charged afresh, and room for one more entry in sections_, the session's list and
 * res_ -- is allocated here, into locals and spare capacity only. Any allocation may throw
 * (std::bad_alloc, std::length_error); the account, its counters (next_res_, next_section_,
 * generation_, epoch_) and every section's refs are untouched until STAGE ends, so a throw leaves
 * the ledger exactly as it was and the next grant takes the same id and incarnations.
 *
 * COMMIT: a noexcept block of integer stores, nothrow moves into capacity reserved above, and
 * appends that cannot reallocate. A throw there would be std::terminate, never a half-made grant.
 *
 * Room is grown geometrically (grow_room), and a reallocation of res_ or sections_ moves the
 * existing records (both nothrow move constructible, asserted below), so a grant never copies the
 * historical reservations and the amortized cost of the room stays O(1) per grant. */
namespace {

static_assert(std::is_nothrow_move_constructible_v<Line>);
static_assert(std::is_nothrow_move_constructible_v<SectionRef>);
static_assert(std::is_nothrow_move_constructible_v<Section>);
static_assert(std::is_nothrow_move_constructible_v<Reservation>);
static_assert(std::is_nothrow_move_constructible_v<Admission>);

/* Spare capacity for `extra` more elements of `v`, so that many push_backs of a nothrow-movable
 * element cannot allocate or throw. Grows to at least twice the size; strong (std::vector::reserve):
 * on a throw `v` is unchanged. Every sum checked against max_size(). */
template <class T>
void grow_room(std::vector<T>& v, std::size_t extra) {
    const std::size_t size = v.size();
    if (extra <= v.capacity() - size) return;
    const std::size_t most = v.max_size();
    if (extra > most - size) throw std::length_error("brt ledger: a record list would pass max_size");
    const std::size_t need = size + extra;
    const std::size_t doubled = size <= most / 2 ? size * 2 : most;
    v.reserve(std::max(need, doubled));
}

}  // namespace

Admission Ledger::reserve_probed(SessionId sid, const Request& req, const Capacity& fresh,
                                 std::uint64_t planned_generation, const hb::Policy& policy,
                                 AllocationProbe probe, void* probe_ctx) {
    Admission a = decide(sid, req, fresh, policy, /*grant=*/true);
    a.revalidated = planned_generation != 0 && planned_generation != generation_;
    a.pins_lower_bound = req.pins_lower_bound || !req.pins_unrecorded.empty();
    a.vram_unrecorded = vram_unrecorded(req);
    if (!a.ok) {
        a.generation = generation_;
        return a;
    }
    /* The grant: nothing above changed the account, so a refusal leaves no trace. */
    SessionRecord* const owner = session_mut(sid);   /* decide() found it Open */
    /* Counters that would wrap (an id of 0, a reused incarnation) or a section reference count past
     * int: refused as overflow before anything is staged. Unreachable in practice; never a wrap. */
    const auto overflow = [&](std::string text) {
        Admission o = refuse("overflow", std::move(text));
        o.revalidated = a.revalidated;
        o.pins_lower_bound = a.pins_lower_bound;
        o.vram_unrecorded = std::move(a.vram_unrecorded);
        o.generation = generation_;
        return o;
    };
    std::size_t charged_afresh = 0;   /* at most req.sections.size(): no overflow */
    for (const auto& sec : req.sections) {
        const auto it = std::find_if(sections_.begin(), sections_.end(), by_key(sec.key));
        if (it == sections_.end()) ++charged_afresh;
        else if (it->refs == INT_MAX)
            return overflow("section " + sec.key + " has as many references as can be counted");
    }
    if (next_res_ == UINT64_MAX || generation_ == UINT64_MAX || charged_afresh > UINT64_MAX - next_section_)
        return overflow("the ledger's reservation, generation or section counters are exhausted; nothing is reserved");

    /* STAGE. `point()` runs before each allocation, in order; a test probe that throws stands for
     * that allocation failing (LedgerTestAccess). Production passes no probe. */
    std::size_t points = 0;
    const auto point = [&]() {
        if (probe) probe(probe_ctx, points);
        ++points;
    };
    const auto keeps = [](const RankNeed& n) {   /* zero creates nothing */
        return n.pinned != 0 || n.pageable != 0 || n.misc != 0 || n.vram_committed != 0 || n.vram_reserved != 0 ||
               n.vram_pools != 0 || !n.vram_pools_known || n.checkpoint_pin_bound != 0;
    };
    Reservation r;
    r.id = next_res_;   /* consumed only by COMMIT */
    r.session = sid;
    r.private_card_commit = req.private_card_commit;
    if (req.private_threaded_commit) r.threaded_job_id = fresh.threaded_job.id;
    point();
    r.what = req.what;
    point();
    r.lines.reserve(static_cast<std::size_t>(std::count_if(req.ranks.begin(), req.ranks.end(), keeps)));
    for (const auto& n : req.ranks) {
        if (!keeps(n)) continue;
        Line l;
        l.rank = n.rank;
        l.card = n.card;
        /* The tagged bound is part of the held pins, kept apart (ledger.h, CHECKPOINT BOUND). The
         * sum cannot overflow: decide() added both into the request's pins. */
        l.held[idx(Kind::Pinned)] = n.pinned + n.checkpoint_pin_bound;
        l.checkpoint_bound = l.checkpoint_bound_granted = n.checkpoint_pin_bound;
        l.held[idx(Kind::Pageable)] = n.pageable;
        l.held[idx(Kind::Misc)] = n.misc;
        l.held[idx(Kind::VramCommitted)] = n.vram_committed;
        l.held[idx(Kind::VramReserved)] = n.vram_reserved;
        l.held[idx(Kind::VramPools)] = n.vram_pools;
        l.vram_pools_unknown = !n.vram_pools_known;
        r.lines.push_back(std::move(l));   /* into reserved capacity: no allocation */
    }
    std::vector<Section> added;            /* the sections this grant charges afresh */
    std::vector<std::size_t> shared;       /* indices in sections_ of those it references again */
    point();
    added.reserve(charged_afresh);
    point();
    shared.reserve(req.sections.size() - charged_afresh);
    point();
    r.sections.reserve(req.sections.size());
    std::uint64_t incarnation = next_section_;   /* consumed only by COMMIT */
    for (const auto& sec : req.sections) {
        const auto it = std::find_if(sections_.begin(), sections_.end(), by_key(sec.key));
        SectionRef ref;
        point();
        ref.key = sec.key;
        if (it == sections_.end()) {
            Section x;
            point();
            x.key = sec.key;
            x.bytes = sec.bytes;
            x.pinned = sec.pinned;
            x.refs = 1;
            x.incarnation = incarnation++;   /* a key charged afresh is a new section */
            ref.incarnation = x.incarnation;
            added.push_back(std::move(x));
        } else {
            ref.incarnation = it->incarnation;
            shared.push_back(static_cast<std::size_t>(it - sections_.begin()));
        }
        r.sections.push_back(std::move(ref));
    }
    point();
    grow_room(sections_, added.size());
    point();
    grow_room(owner->reservations, 1);
    point();
    grow_room(res_, 1);

    /* COMMIT: nothing below allocates or throws. */
    const ReservationId id = r.id;
    [&]() noexcept {
        for (const std::size_t i : shared) ++sections_[i].refs;
        for (auto& x : added) sections_.push_back(std::move(x));
        next_section_ = incarnation;
        next_res_ = id + 1;
        r.generation = ++generation_;
        owner->reservations.push_back(id);
        res_.push_back(std::move(r));
    }();
    a.id = id;
    a.generation = generation_;
    return a;
}

bool Ledger::realize(const Realization& rz, std::string* why) {
    /* Every check before any change: a refused callback leaves the epoch, the generation, the
     * totals and the receipts as they were. The kind is checked first, before it indexes any
     * array. */
    const std::string who = "reservation " + std::to_string(rz.id);
    const auto k = static_cast<std::size_t>(rz.kind);
    if (k >= kKinds) {
        if (why) *why = "kind " + std::to_string(k) + " is not a ledger kind: nothing is made real";
        return false;
    }
    if (rz.bytes <= 0) {
        if (why) *why = who + " rank " + std::to_string(rz.rank) + ": a realization makes at least one byte " +
                        "real, not " + std::to_string(rz.bytes);
        return false;
    }
    if (rz.event.empty()) {
        if (why) *why = "a realization needs an event that names its allocation once";
        return false;
    }
    Reservation* r = find_mut(rz.id);
    if (!r) {
        if (why) *why = who + " is not held (retired, rolled back or unknown): a stale callback";
        return false;
    }
    if (r->session != rz.session) {
        if (why) *why = who + " belongs to session " + std::to_string(r->session) + ", not " +
                        std::to_string(rz.session) + "; a session realizes only its own grant";
        return false;
    }
    const auto line = std::find_if(r->lines.begin(), r->lines.end(), [&](const Line& l) { return l.rank == rz.rank; });
    if (line == r->lines.end()) {
        if (why) *why = who + " holds nothing for rank " + std::to_string(rz.rank);
        return false;
    }
    const auto seen = std::find_if(line->receipts.begin(), line->receipts.end(),
                                   [&](const RealizeReceipt& x) { return x.event == rz.event; });
    if (seen != line->receipts.end()) {
        if (why) {
            if (seen->kind == rz.kind && seen->bytes == rz.bytes)
                *why = who + " rank " + std::to_string(rz.rank) + " already realized '" + rz.event +
                       "': a duplicate callback";
            else
                *why = who + " rank " + std::to_string(rz.rank) + " already realized '" + rz.event + "' as " +
                       std::to_string(seen->bytes) + " bytes " + kind_name(seen->kind) + ", not " +
                       std::to_string(rz.bytes) + " bytes " + kind_name(rz.kind) +
                       ": a replay with altered arguments";
        }
        return false;
    }
    if (!line->checkpoint_event.empty() && line->checkpoint_event == rz.event) {
        if (why) *why = who + " rank " + std::to_string(rz.rank) + " already reconciled its checkpoint store as '" +
                        rz.event + "': a realization names an event of its own";
        return false;
    }
    /* A tagged checkpoint bound is completed only by reconcile_checkpoint_bound(): no other pin
     * realizes it (ledger.h, CHECKPOINT BOUND). 0 <= checkpoint_bound <= held[Pinned]. */
    const std::int64_t tagged = k == idx(Kind::Pinned) ? line->checkpoint_bound : 0;
    if (rz.bytes > line->held[k] - tagged) {
        if (why) *why = who + " rank " + std::to_string(rz.rank) + " holds " + std::to_string(line->held[k]) +
                        " bytes " + kind_name(rz.kind) +
                        (tagged > 0 ? " (" + std::to_string(tagged) +
                                          " of them the tagged checkpoint bound, which only its reconcile completes)"
                                    : std::string()) +
                        ", not " + std::to_string(rz.bytes) +
                        (r->state != ResState::Held ? std::string(" (it is ") + res_state_name(r->state) + ")"
                                                    : std::string()) +
                        "; reserve again to grow";
        return false;
    }
    /* Record the event first so allocation failure cannot leave unrecorded debits. */
    line->receipts.push_back({rz.event, rz.kind, rz.bytes});
    line->held[k] -= rz.bytes;
    line->realized[k] += rz.bytes;
    advance_epoch();
    ++generation_;
    return true;
}

bool Ledger::realize_section(Caller by, ReservationId id, const std::string& key, std::uint64_t incarnation,
                             std::string* why) {
    /* Every check before any change: a refused callback leaves the epoch, the generation and the
     * totals as they were. Each reference completes its own view (ledger.h, SHARED SECTIONS). */
    Reservation* r = find_mut(id);
    if (!r) {
        if (why) *why = "reservation " + std::to_string(id) + " is not held (retired, rolled back or unknown): " +
                        "section " + key + " is not its to complete, a stale callback";
        return false;
    }
    if (r->session != by.session) {
        if (why) *why = "reservation " + std::to_string(id) + " belongs to session " + std::to_string(r->session) +
                        ", not " + std::to_string(by.session) +
                        "; a session completes a section only through its own grant";
        return false;
    }
    const auto ref = std::find_if(r->sections.begin(), r->sections.end(),
                                  [&](const SectionRef& x) { return x.key == key; });
    if (ref == r->sections.end()) {
        if (why) *why = "reservation " + std::to_string(id) + " holds no reference on section " + key +
                        " (never granted, or released by a rollback): a stale callback";
        return false;
    }
    if (incarnation == 0 || incarnation != ref->incarnation) {
        if (why) *why = "section " + key + " incarnation " + std::to_string(incarnation) +
                        " is not the one reservation " + std::to_string(id) + " was granted (" +
                        std::to_string(ref->incarnation) + "): a stale callback";
        return false;
    }
    const auto it = std::find_if(sections_.begin(), sections_.end(), [&](const Section& x) {
        return x.key == key && x.incarnation == incarnation;
    });
    if (it == sections_.end()) {   /* a held reference keeps its section: not reachable */
        if (why) *why = "section " + key + " incarnation " + std::to_string(incarnation) + " is not reserved";
        return false;
    }
    if (ref->mapped) {
        if (why) *why = "reservation " + std::to_string(id) + " has already realized its view of section " + key +
                        ": a duplicate callback";
        return false;
    }
    if (it->mapped >= it->refs) {   /* every reference's view is real already: not reachable */
        if (why) *why = "section " + key + " has no pending view left to realize";
        return false;
    }
    /* This view's pin, and with the first live view the section's physical bytes, leave the
     * ledger's charge for the live reading: a reading taken before may lack them. */
    ref->mapped = true;
    ++it->mapped;
    advance_epoch();
    ++generation_;
    return true;
}

bool Ledger::release_unused(const UnusedRelease& rel, std::string* why) {
    /* Every check before any change: a refused release leaves the account as it was. */
    const std::string who = "reservation " + std::to_string(rel.id);
    if (rel.kind != Kind::Misc && rel.kind != Kind::Pageable) {
        if (why) *why = std::string("only a misc or pageable grant can be released unused, not ") +
                        kind_name(rel.kind);
        return false;
    }
    if (rel.key.empty()) {
        if (why) *why = "a release of unused bytes needs a key that names it once";
        return false;
    }
    Reservation* r = find_mut(rel.id);
    if (!r) {
        if (why) *why = who + " is not held (retired, rolled back or unknown): a stale release";
        return false;
    }
    if (r->session != rel.session) {
        if (why) *why = who + " belongs to session " + std::to_string(r->session) + ", not " +
                        std::to_string(rel.session) + "; a session releases only its own grant";
        return false;
    }
    const auto line = std::find_if(r->lines.begin(), r->lines.end(), [&](const Line& l) { return l.rank == rel.rank; });
    if (line == r->lines.end()) {
        if (why) *why = who + " holds nothing for rank " + std::to_string(rel.rank);
        return false;
    }
    if (std::find(line->released_keys.begin(), line->released_keys.end(), rel.key) != line->released_keys.end()) {
        if (why) *why = who + " rank " + std::to_string(rel.rank) + " already released '" + rel.key +
                        "': a duplicate or replayed release";
        return false;
    }
    const std::size_t k = idx(rel.kind);
    if (rel.bytes <= 0 || rel.bytes > line->held[k]) {
        if (why) *why = who + " rank " + std::to_string(rel.rank) + " holds " + std::to_string(line->held[k]) +
                        " bytes " + kind_name(rel.kind) + " not yet real, so it cannot release " +
                        std::to_string(rel.bytes) + " unused";
        return false;
    }
    line->released_keys.push_back(rel.key);
    line->held[k] -= rel.bytes;
    line->released[k] += rel.bytes;
    ++generation_;   /* plans made before it are revalidated; no byte left for the live reading */
    return true;
}

bool Ledger::reconcile_checkpoint_bound(const CheckpointReconcile& c, std::string* why) {
    /* Every check before any change (ledger.h, CHECKPOINT BOUND): a refusal leaves the epoch, the
     * generation, every line, receipt and total as they were. */
    const std::string who = "reservation " + std::to_string(c.id);
    if (c.actual.state != hb::State::Known) {
        if (why) *why = who + " rank " + std::to_string(c.rank) + ": the checkpoint store's exact size is " +
                        (c.actual.state == hb::State::Unbounded ? "unbounded" : "unknown") +
                        ", not a figure; it is never read as 0 or as the bound, and nothing is reconciled";
        return false;
    }
    if (c.actual.v < 0) {
        if (why) *why = who + " rank " + std::to_string(c.rank) + ": the checkpoint store's size cannot be " +
                        std::to_string(c.actual.v) + " bytes";
        return false;
    }
    if (c.event.empty()) {
        if (why) *why = "a checkpoint reconcile needs an event that names the store's pin once";
        return false;
    }
    Reservation* r = find_mut(c.id);
    if (!r) {
        if (why) *why = who + " is not held (retired, rolled back or unknown): a stale reconcile";
        return false;
    }
    if (r->session != c.session) {
        if (why) *why = who + " belongs to session " + std::to_string(r->session) + ", not " +
                        std::to_string(c.session) + "; a session reconciles only its own grant";
        return false;
    }
    if (c.granted_generation == 0 || c.granted_generation != r->generation) {
        if (why) *why = who + " was granted at generation " + std::to_string(r->generation) +
                        "; a reconcile naming generation " + std::to_string(c.granted_generation) +
                        " is for another grant";
        return false;
    }
    const auto line = std::find_if(r->lines.begin(), r->lines.end(), [&](const Line& l) { return l.rank == c.rank; });
    if (line == r->lines.end()) {
        if (why) *why = who + " holds nothing for rank " + std::to_string(c.rank);
        return false;
    }
    if (!line->checkpoint_event.empty()) {
        if (why) {
            if (line->checkpoint_event == c.event && line->checkpoint_actual == c.actual.v)
                *why = who + " rank " + std::to_string(c.rank) + " already reconciled '" + c.event +
                       "': a duplicate callback";
            else
                *why = who + " rank " + std::to_string(c.rank) + " already reconciled its checkpoint bound as '" +
                       line->checkpoint_event + "' at " + std::to_string(line->checkpoint_actual) + " bytes, not '" +
                       c.event + "' at " + std::to_string(c.actual.v) + ": a replay with altered arguments";
        }
        return false;
    }
    if (line->checkpoint_bound_granted <= 0) {
        if (why) *why = who + " rank " + std::to_string(c.rank) + " was granted no tagged checkpoint pin bound: " +
                        "its pins are made real with realize() and are never given back unused";
        return false;
    }
    if (line->checkpoint_bound <= 0) {
        if (why) *why = who + " rank " + std::to_string(c.rank) + "'s checkpoint bound was given back by a " +
                        "rollback (it is " + res_state_name(r->state) + "): nothing is left to reconcile";
        return false;
    }
    constexpr std::size_t P = idx(Kind::Pinned);
    if (line->checkpoint_bound > line->held[P]) {   /* the invariant; unreachable */
        if (why) *why = who + " rank " + std::to_string(c.rank) + " holds " + std::to_string(line->held[P]) +
                        " pinned bytes, less than its checkpoint bound " + std::to_string(line->checkpoint_bound) +
                        ": the account is inconsistent and nothing is reconciled";
        return false;
    }
    if (std::any_of(line->receipts.begin(), line->receipts.end(),
                    [&](const RealizeReceipt& x) { return x.event == c.event; })) {
        if (why) *why = who + " rank " + std::to_string(c.rank) + " already realized '" + c.event +
                        "': a checkpoint reconcile names an event of its own";
        return false;
    }
    const std::int64_t bound = line->checkpoint_bound;
    const std::int64_t actual = c.actual.v;
    if (actual > bound) {
        if (why) *why = who + " rank " + std::to_string(c.rank) + "'s checkpoint store is " + std::to_string(actual) +
                        " bytes, above the upper bound of " + std::to_string(bound) +
                        " it reserved: an invariant break, refused and never widened (reserve again to grow)";
        return false;
    }
    /* STAGE: the only allocations (the receipt and the event's copies), before any change. */
    std::string event = c.event;
    RealizeReceipt receipt{c.event, Kind::Pinned, actual};
    if (actual > 0 && line->receipts.size() == line->receipts.capacity())
        line->receipts.reserve(line->receipts.size() + 1);   /* strong: unchanged on a throw */
    /* COMMIT: integer stores, nothrow moves, and an append into the room reserved above. */
    [&]() noexcept {
        if (actual > 0) line->receipts.push_back(std::move(receipt));
        line->held[P] -= bound;
        line->realized[P] += actual;
        line->released[P] += bound - actual;
        line->checkpoint_bound = 0;
        line->checkpoint_event = std::move(event);
        line->checkpoint_actual = actual;
        if (actual > 0) advance_epoch();   /* bytes left the ledger's charge for the live reading */
        ++generation_;
    }();
    return true;
}

bool Ledger::unback(const Unback& u, std::string* why) {
    /* Every check before any change: a refused callback leaves the generation, the epoch, every
     * line and every receipt as they were. The kind is checked first, before it indexes any array. */
    const std::string who = "reservation " + std::to_string(u.id);
    const auto k = static_cast<std::size_t>(u.kind);
    if (k >= kKinds) {
        if (why) *why = "kind " + std::to_string(k) + " is not a ledger kind: nothing is unbacked";
        return false;
    }
    if (u.bytes <= 0) {
        if (why) *why = who + " rank " + std::to_string(u.rank) + ": an unback frees at least one byte, not " +
                        std::to_string(u.bytes);
        return false;
    }
    if (u.event.empty()) {
        if (why) *why = "an unback needs an event that names the free once";
        return false;
    }
    Reservation* r = find_mut(u.id);
    if (!r) {
        if (why) *why = who + " is not held (retired, rolled back or unknown): a stale callback";
        return false;
    }
    if (r->session != u.session) {
        if (why) *why = who + " belongs to session " + std::to_string(r->session) + ", not " +
                        std::to_string(u.session) + "; a session unbacks only its own grant";
        return false;
    }
    const auto line = std::find_if(r->lines.begin(), r->lines.end(), [&](const Line& l) { return l.rank == u.rank; });
    if (line == r->lines.end()) {
        if (why) *why = who + " holds nothing for rank " + std::to_string(u.rank);
        return false;
    }
    const auto seen = std::find_if(line->unbacks.begin(), line->unbacks.end(),
                                   [&](const UnbackReceipt& x) { return x.event == u.event; });
    if (seen != line->unbacks.end()) {
        if (why) {
            if (seen->kind == u.kind && seen->bytes == u.bytes)
                *why = who + " rank " + std::to_string(u.rank) + " already unbacked '" + u.event +
                       "': a duplicate callback";
            else
                *why = who + " rank " + std::to_string(u.rank) + " already unbacked '" + u.event + "' as " +
                       std::to_string(seen->bytes) + " bytes " + kind_name(seen->kind) + ", not " +
                       std::to_string(u.bytes) + " bytes " + kind_name(u.kind) + ": a replay with altered arguments";
        }
        return false;
    }
    /* Only backing that is real and that no borrower reads: lent <= realized holds afterwards, and
     * nothing is credited beyond what was made real. */
    const std::int64_t unlent = line->realized[k] - line->lent[k];
    if (u.bytes > unlent) {
        if (why) *why = who + " rank " + std::to_string(u.rank) + " has " + std::to_string(line->realized[k]) +
                        " bytes " + kind_name(u.kind) + " realized, " + std::to_string(line->lent[k]) +
                        " of them lent, so it cannot unback " + std::to_string(u.bytes) +
                        (line->lent[k] > 0 ? "; recall the loan before freeing what it lends" : "");
        return false;
    }
    /* The receipt first: if it cannot be recorded, nothing has changed. */
    line->unbacks.push_back({u.event, u.kind, u.bytes});
    line->realized[k] -= u.bytes;
    line->unbacked[k] += u.bytes;
    ++generation_;   /* lendable backing fell: plans and loans decided before it are revalidated.
                      * No charge moved (the live reading drops by itself), so the epoch stays */
    return true;
}

void Ledger::drop_section_refs(Reservation& r) {
    /* A mapped reference takes its live view with it. If it was the section's last live view and
     * other references are still pending, totals() charges the physical bytes again from now on
     * (ledger.h, SHARED SECTIONS, "Retirement order"). This alone needs no epoch change. */
    for (const auto& ref : r.sections) {
        const auto it = std::find_if(sections_.begin(), sections_.end(), [&](const Section& x) {
            return x.key == ref.key && x.incarnation == ref.incarnation;
        });
        if (it == sections_.end()) continue;
        if (ref.mapped && it->mapped > 0) --it->mapped;
        if (--it->refs <= 0) sections_.erase(it);
    }
    r.sections.clear();
}

/* A store can already be open before its reconcile, even on a grant with no receipts.
 * Removing its bound hands protection to the live readings. Invalidate earlier captures
 * once per reservation, after all checks and allocations and before clearing any line. */
void Ledger::invalidate_on_bound_drop(const Reservation& r) noexcept {
    /* A capture that started under the private rule must not finish under a
     * weaker rule on an old process reading, even on a rollback without receipts. */
    if (r.private_card_commit || r.threaded_job_id) {
        advance_epoch();
        return;
    }
    for (const auto& line : r.lines) {
        if (line.checkpoint_bound > 0) {
            advance_epoch();
            return;
        }
    }
}

bool Ledger::rollback(Caller by, ReservationId id, std::string* why) {
    Reservation* r = find_mut(id);
    if (r && r->session != by.session) {
        if (why) *why = "reservation " + std::to_string(id) + " belongs to session " + std::to_string(r->session) +
                        ", not " + std::to_string(by.session) + "; a session rolls back only its own grant";
        return false;
    }
    if (!r || r->state != ResState::Held) {
        if (why) *why = "reservation " + std::to_string(id) + " cannot roll back: " +
                        (r ? std::string(res_state_name(r->state)) : std::string("not held"));
        return false;
    }
    /* A section reference stays only where its own view is real (another sharer's view does not
     * keep it): that view waits for retire(). The kept list is built, and so allocated, before
     * anything changes. */
    std::vector<SectionRef> keep;
    keep.reserve(r->sections.size());
    for (const auto& ref : r->sections)
        if (ref.mapped) keep.push_back(ref);
    bool real = !keep.empty();
    for (const auto& l : r->lines) real = real || any(l.realized);
    /* From here on nothing allocates. */
    invalidate_on_bound_drop(*r);
    for (auto& l : r->lines) {
        l.held.fill(0);
        l.checkpoint_bound = 0;
    }
    for (const auto& ref : r->sections) {   /* a pending reference goes: a charge only falls */
        if (ref.mapped) continue;
        const auto it = std::find_if(sections_.begin(), sections_.end(), [&](const Section& x) {
            return x.key == ref.key && x.incarnation == ref.incarnation;
        });
        if (it == sections_.end()) continue;
        if (--it->refs <= 0) sections_.erase(it);
    }
    r->sections = std::move(keep);
    const SessionId sid = r->session;
    if (real) {
        r->state = ResState::Retiring;   /* what is real waits for retire() */
    } else {
        res_.erase(res_.begin() + (r - res_.data()));
    }
    ++generation_;
    settle_session(sid);
    return true;
}

bool Ledger::retire(Caller by, ReservationId id, std::string* why) {
    Reservation* r = find_mut(id);
    if (!r) {
        if (why) *why = "reservation " + std::to_string(id) + " is not held (already retired or unknown)";
        return false;
    }
    if (r->session != by.session) {
        if (why) *why = "reservation " + std::to_string(id) + " belongs to session " + std::to_string(r->session) +
                        ", not " + std::to_string(by.session) + "; a session retires only its own grant";
        return false;
    }
    /* Release while borrowed would hand a borrower's live bytes back to the allocator. */
    const auto out = std::count_if(loans_.begin(), loans_.end(), [&](const Loan& l) { return l.owner == id; });
    if (out > 0) {
        if (why) *why = "reservation " + std::to_string(id) + " still lends " + std::to_string(out) +
                        " loan(s); recall them before retiring it";
        return false;
    }
    invalidate_on_bound_drop(*r);
    drop_section_refs(*r);
    const SessionId sid = r->session;
    res_.erase(res_.begin() + (r - res_.data()));
    ++generation_;
    settle_session(sid);
    return true;
}

std::size_t Ledger::retire_session(SessionId id) {
    const SessionRecord* s = session(id);
    if (!s) return 0;
    const std::vector<ReservationId> ids = s->reservations;
    std::size_t n = 0;
    for (ReservationId rid : ids) n += retire(Caller{id}, rid, nullptr) ? 1 : 0;
    /* A session with nothing left to retire is settled too, so no Retiring or Abandoned record
     * that holds and borrows nothing outlives the call. */
    if (settle_session(id) && n == 0) ++generation_;
    return n;
}

/* ------------------------------------------------------------------ loans */

const Loan* Ledger::find_loan(LoanId id) const {
    for (const auto& l : loans_)
        if (l.id == id) return &l;
    return nullptr;
}

Loan* Ledger::find_loan_mut(LoanId id) {
    for (auto& l : loans_)
        if (l.id == id) return &l;
    return nullptr;
}

Line* Ledger::line_mut(ReservationId id, int rank) {
    Reservation* r = find_mut(id);
    if (!r) return nullptr;
    for (auto& l : r->lines)
        if (l.rank == rank) return &l;
    return nullptr;
}

std::size_t Ledger::borrowed_by(SessionId id) const {
    return static_cast<std::size_t>(
        std::count_if(loans_.begin(), loans_.end(), [&](const Loan& l) { return l.borrower == id; }));
}

std::size_t Ledger::lent_by(SessionId id) const {
    return static_cast<std::size_t>(
        std::count_if(loans_.begin(), loans_.end(), [&](const Loan& l) { return l.owner_session == id; }));
}

namespace {
LoanGrant loan_refused(std::string code, std::string text, std::uint64_t generation) {
    LoanGrant g;
    g.code = std::move(code);
    g.text = std::move(text);
    g.generation = generation;
    return g;
}
}  // namespace

LoanGrant Ledger::lend(const LoanRequest& req) {
    if (req.bytes <= 0)
        return loan_refused("invalid", "a loan lends at least one byte", generation_);
    if (req.kind != Kind::Pinned && req.kind != Kind::Pageable && req.kind != Kind::VramCommitted)
        return loan_refused("invalid", std::string("only backing can be lent, not ") + kind_name(req.kind),
                            generation_);
    const Reservation* r = find(req.owner);
    if (!r) return loan_refused("unknown-reservation", "reservation " + std::to_string(req.owner) +
                                                           " is not held (retired, rolled back or unknown)",
                                generation_);
    if (r->session != req.session)
        return loan_refused("not-owner", "reservation " + std::to_string(req.owner) + " belongs to session " +
                                             std::to_string(r->session) + ", not " + std::to_string(req.session) +
                                             "; only the owner lends its backing",
                            generation_);
    if (r->state != ResState::Held)
        return loan_refused("not-held", "reservation " + std::to_string(req.owner) + " is " +
                                            res_state_name(r->state) + ": it lends nothing new",
                            generation_);
    const SessionRecord* os = session(r->session);
    if (!os || os->state != SessionState::Open)
        return loan_refused("session-closed", "the owner session is not open", generation_);
    const auto bs = session_state(req.borrower);
    if (!bs) return loan_refused("unknown-session", "session " + std::to_string(req.borrower) +
                                                        " is not known to this host",
                                 generation_);
    if (*bs != SessionState::Open)
        return loan_refused("session-closed", "session " + std::to_string(req.borrower) + " is " +
                                                  session_state_name(*bs) + ": it borrows nothing new",
                            generation_);
    Line* line = line_mut(req.owner, req.rank);
    if (!line)
        return loan_refused("invalid", "reservation " + std::to_string(req.owner) + " holds nothing for rank " +
                                           std::to_string(req.rank),
                            generation_);
    const std::size_t k = idx(req.kind);
    const std::int64_t spare = line->realized[k] - line->lent[k];
    if (req.bytes > spare)
        return loan_refused("lent-out", "reservation " + std::to_string(req.owner) + " rank " +
                                            std::to_string(req.rank) + " has " + std::to_string(spare) +
                                            " bytes " + kind_name(req.kind) + " realized and not lent, not " +
                                            std::to_string(req.bytes) + "; a byte is lent once",
                            generation_);
    Loan l;
    l.id = next_loan_;
    l.owner = req.owner;
    l.owner_session = r->session;
    l.borrower = req.borrower;
    l.rank = req.rank;
    l.card = line->card;
    l.kind = req.kind;
    l.source = req.source;
    l.bytes = req.bytes;
    l.fence = next_fence_;
    l.generation = generation_ + 1;
    /* The record first: if it cannot be stored, no id, fence, lent byte or generation has moved.
     * `line` points into res_, which this does not touch. */
    loans_.push_back(l);
    ++next_loan_;
    ++next_fence_;
    line->lent[k] += req.bytes;
    generation_ = l.generation;   /* no charge moved: the epoch stays */
    LoanGrant g;
    g.ok = true;
    g.id = l.id;
    g.fence = l.fence;
    g.generation = generation_;
    return g;
}

bool Ledger::begin_recall(Caller by, LoanId id, RecallTicket* out, std::string* why) {
    Loan* l = find_loan_mut(id);
    if (!l) {
        if (why) *why = "loan " + std::to_string(id) + " is not outstanding (returned or unknown)";
        return false;
    }
    if (l->owner_session != by.session) {
        if (why) *why = "loan " + std::to_string(id) + " is lent by session " + std::to_string(l->owner_session) +
                        ", not " + std::to_string(by.session) + "; only the lender recalls it";
        return false;
    }
    if (l->state != LoanState::Lent) {
        if (why) *why = "loan " + std::to_string(id) + " is already recalling under fence " +
                        std::to_string(l->fence) + "; complete or fail that recall first";
        return false;
    }
    l->state = LoanState::Recalling;
    l->fence = next_fence_++;
    ++generation_;
    if (out) *out = {l->id, l->fence};
    return true;
}

std::size_t Ledger::begin_recall_owner(Caller by, ReservationId owner, std::vector<RecallTicket>* out,
                                       std::string* why) {
    const Reservation* r = find(owner);
    if (!r) {
        if (why) *why = "reservation " + std::to_string(owner) + " is not held (retired, rolled back or unknown): " +
                        "it lends nothing to recall";
        return 0;
    }
    if (r->session != by.session) {
        if (why) *why = "reservation " + std::to_string(owner) + " belongs to session " + std::to_string(r->session) +
                        ", not " + std::to_string(by.session) + "; only the lender recalls its loans";
        return 0;
    }
    const auto lent = static_cast<std::size_t>(std::count_if(loans_.begin(), loans_.end(), [&](const Loan& l) {
        return l.owner == owner && l.state == LoanState::Lent;
    }));
    if (lent == 0) return 0;
    /* Room for every ticket first: once a loan is fenced, its ticket is appended without allocating. */
    if (out) out->reserve(out->size() + lent);
    std::size_t n = 0;
    for (auto& l : loans_) {
        if (l.owner != owner || l.state != LoanState::Lent) continue;
        l.state = LoanState::Recalling;
        l.fence = next_fence_++;
        if (out) out->push_back({l.id, l.fence});
        ++n;
    }
    ++generation_;
    return n;
}

void Ledger::drop_loan(std::size_t index) {
    const SessionId borrower = loans_[index].borrower;
    loans_.erase(loans_.begin() + static_cast<std::ptrdiff_t>(index));
    settle_session(borrower);
}

bool Ledger::complete_recall(Caller by, LoanId id, Fence fence, std::int64_t returned, std::string* why) {
    Loan* l = find_loan_mut(id);
    if (!l) {
        if (why) *why = "loan " + std::to_string(id) + " is not outstanding (returned or unknown): a stale callback";
        return false;
    }
    if (by.session != l->owner_session && by.session != l->borrower) {
        if (why) *why = "loan " + std::to_string(id) + " is between sessions " + std::to_string(l->owner_session) +
                        " and " + std::to_string(l->borrower) + ", not " + std::to_string(by.session) +
                        "; only a party to it completes its recall";
        return false;
    }
    if (l->state != LoanState::Recalling || fence == 0 || fence != l->fence) {
        if (why) *why = "loan " + std::to_string(id) + " fence " + std::to_string(fence) +
                        (l->state != LoanState::Recalling ? " completes no recall (none in flight)"
                                                          : " is not the current fence " + std::to_string(l->fence)) +
                        ": a stale callback";
        return false;
    }
    if (returned < 0 || returned > l->bytes) {
        if (why) *why = "loan " + std::to_string(id) + " lends " + std::to_string(l->bytes) + " bytes, not " +
                        std::to_string(returned) + " to return";
        return false;
    }
    if (Line* line = line_mut(l->owner, l->rank)) line->lent[idx(l->kind)] -= returned;
    l->bytes -= returned;
    ++generation_;
    if (l->bytes == 0) {
        drop_loan(static_cast<std::size_t>(l - loans_.data()));
        return true;
    }
    /* A short or failed recall: the rest stays lent and charged where it is, and nothing is freed.
     * Each completion consumes its fence, including a zero-byte return. After stop there is no
     * running caller to restart recall, so publish a new fence for the balance in the next view.
     * Replaying an earlier partial return must never credit those bytes a second time. */
    if (l->abandoned)
        l->fence = next_fence_++;
    else
        l->state = LoanState::Lent;
    return true;
}

}  // namespace brl::brt
