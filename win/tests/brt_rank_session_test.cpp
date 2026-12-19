/* Standalone C++20 host test. Only the platform and live readings are
 * synthetic. W5 arithmetic uses Ledger snapshots. Lifecycle tests drive
 * Host::admit_live with sealed synthetic observations on host-issued asks. */
#include "brt/rank_session.h"
#include "brt/rank_budget.h"
#include "brt/rank_hold.h"
#include "brt/card_job_win32.h"
#if defined(_WIN32)
#include "brt/threaded_broker_win32.h"
#include "brt/thread_validation.h"
#endif

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <thread>
#include <vector>

namespace {
using namespace brl::brt;
using Session = RankSession;
using Bytes = rad::hb::Bytes;
constexpr std::int64_t GiB = 1LL << 30;

#define VERIFY_RANK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "rank_session line %d failed: %s\n", __LINE__, #expr); \
    std::exit(1); \
} } while (false)

struct PlatformStub final : Platform {
    bool claim_instance(std::string*) override { return true; }
    void release_instance() override {}
    bool freeze_process(const Selection&, std::string*) override { return true; }
    void thaw_process() override {}
};

struct Readings final : LiveSource {
    int selected = 2;
    int visible = 4;
    int reads = 0;
    Bytes job = Bytes::unbounded();
    std::int64_t engine_pins = 0;
    int missing = -1;
    int full = -1;
    PoolBacking backing = PoolBacking::HipMalloc;
    std::vector<int> asked;
    std::function<void()> during_capture;
    std::function<bool(const CaptureAsk&, LiveMachine*)> machine;

    bool read_machine(const CaptureAsk& a, LiveMachine* out, std::string*) override {
        ++reads;
        if (during_capture) during_capture();
        if (machine) return machine(a, out);
        out->ticket = a.ticket;
        out->pool_backing = backing;
        auto& m = out->machine;
        m.visible = visible;
        m.selected = selected;
        m.shared_budget = Bytes::known(64 * GiB);
        m.ram_total = Bytes::known(128 * GiB);
        m.ram_avail = Bytes::known(80 * GiB);
        m.commit_avail = Bytes::known(64 * GiB);
        m.job_object = job;
        m.process_commit = GiB;
        return true;
    }
    bool read_pins(const CaptureAsk& a, LivePins* out, std::string*) override {
        ++reads;
        out->ticket = a.ticket;
        out->engine = Bytes::known(engine_pins);
        out->lib = Bytes::known(0);
        return true;
    }
    bool read_job_room(const CaptureAsk& a, LiveJobRoom* out, std::string*) override {
        ++reads;
        out->ticket = a.ticket;
        out->room = Bytes::unbounded();
        return true;
    }
    bool read_cards(const CaptureAsk& a, LiveCards* out, std::string*) override {
        ++reads;
        out->ticket = a.ticket;
        asked = a.cards;
        for (int bus : a.cards)
            if (bus != missing) out->cards.push_back({bus, Bytes::known(bus == full ? 0 : 8 * GiB)});
        return true;
    }
};

struct Fixture {
    PlatformStub platform;
    Host host{platform};
    Session owner{host};
    Readings source;
    Request request;
    std::vector<Session::Binding> devices{
        {0, 1, "0000:09:00.0"}, {1, 0, "0000:03:00.0"},
        {2, 3, "0000:20:00.0"}, {3, 2, "0000:06:00.0"}
    };

    explicit Fixture(int count = 2) {
        std::string why;
        VERIFY_RANK(host.start(parse_selector(nullptr), &why));
        source.selected = count;
        devices.resize(count);
        const int buses[] = {9, 3, 32, 6};
        for (int i = 0; i < count; ++i) {
            RankNeed n;
            n.rank = i;
            n.card = buses[i];
            n.pinned = 10 + i;
            n.checkpoint_pin_bound = 20;
            n.pageable = 30;
            n.misc = 40;
            n.vram_committed = 100 + i;
            n.vram_pools = 80;
            request.ranks.push_back(n);
        }
    }

    Session::Grant open() {
        auto opened = owner.open(request, devices, source);
        VERIFY_RANK(opened.live.admission.ok && opened.live.captured);
        VERIFY_RANK(opened.grant.id() == opened.live.admission.id);
        VERIFY_RANK(opened.grant.generation() == opened.live.admission.generation);
        VERIFY_RANK(owner.accepting(opened.grant));
        return opened.grant;
    }
    void empty() const {
        const auto v = host.view();
        VERIFY_RANK(!host.open_sessions() && !host.abandoned_sessions());
        VERIFY_RANK(v->reservations.empty() && v->sections.empty() && !v->totals.pins());
        for (auto held : v->totals.held) VERIFY_RANK(!held);
        for (const auto& s : v->sessions) VERIFY_RANK(s.state == SessionState::Closed);
    }
};

std::vector<Session::Settlement> settled(const Session::Grant& g) {
    std::vector<Session::Settlement> result;
    for (int i = 0; i < static_cast<int>(g.size()); ++i)
        result.push_back({Session::rank(g, i), true});
    return result;
}

std::vector<Session::Completion> finished(const Session::Grant& g) {
    std::vector<Session::Completion> result;
    for (int i = 0; i < static_cast<int>(g.size()); ++i)
        result.push_back({Session::rank(g, i), true, true});
    return result;
}

void refuse_bad_inputs() {
    Fixture f;
    const auto refuse = [&](Request q, std::vector<Session::Binding> b, const char* code = "invalid") {
        const auto opened = f.owner.open(q, b, f.source);
        VERIFY_RANK(!opened.live.admission.ok && opened.live.admission.code == code);
        VERIFY_RANK(!opened.grant.session() && !f.owner.accepting(opened.grant));
        f.empty();
    };
    for (int count : {0, 1, 3, 5}) {
        auto q = f.request;
        auto b = f.devices;
        q.ranks.resize(count);
        b.resize(count);
        refuse(q, b);
    }
    auto q = f.request;
    q.ranks.pop_back();
    refuse(q, f.devices);
    q = f.request;
    std::swap(q.ranks[0], q.ranks[1]);
    refuse(q, f.devices);
    q = f.request;
    q.ranks[1].rank = 0;
    refuse(q, f.devices);
    q = f.request;
    std::swap(q.ranks[0].card, q.ranks[1].card);
    refuse(q, f.devices);
    auto b = f.devices;
    b[1].device = b[0].device;
    refuse(f.request, b);
    b = f.devices;
    b[1].rank = 2;
    refuse(f.request, b);
    b = f.devices;
    for (const char* bad : {"", "03", "0001:03:00.0", "0000:03:20.0", "0000:03:00.8"}) {
        b[1].bdf = bad;
        refuse(f.request, b);
    }
    q = f.request;
    q.ranks[1].card = 9;
    b[1].bdf = "0000:09:01.0";
    refuse(q, b);
    q = f.request;
    q.private_card_commit = true;
    refuse(q, f.devices);
    q = f.request;
    q.sections.push_back({"mailbox", 20, true, SectionOrigin::LibraryMailbox});
    refuse(q, f.devices);
    q = f.request;
    q.ranks[1].vram_committed_known = false;
    q.ranks[1].vram_committed = q.ranks[1].vram_pools = 0;
    refuse(q, f.devices, "incomplete-request");
    q = f.request;
    q.pins_lower_bound = true;
    refuse(q, f.devices, "incomplete-request");
    VERIFY_RANK(f.source.reads == 0);

    f.source.selected = 1;
    refuse(f.request, f.devices, "capture-failed");
    f.source.selected = 2;
    b = f.devices;
    b[1].device = f.source.visible;
    refuse(f.request, b, "capture-failed");
    f.source.backing = PoolBacking::VirtualMemory;
    refuse(f.request, f.devices, "capture-failed");
    f.source.backing = PoolBacking::HipMalloc;
    f.source.missing = 3;
    refuse(f.request, f.devices, "partial-capture");
    f.source.missing = -1;
    f.source.full = 3;
    refuse(f.request, f.devices, "vram");
    f.source.full = -1;
    q = f.request;
    q.sections = {{"table", 20}, {"table", 20}};
    refuse(q, f.devices);
}

void capture_and_provision() {
    Fixture f;
    auto& s = f.owner;
    const auto first = s.provision();
    VERIFY_RANK(first && !s.provision() && s.cancel_provision(first));
    const auto sid = s.provision();
    VERIFY_RANK(sid && sid != first && !s.cancel_provision(first));
    VERIFY_RANK(!s.open(f.request, f.devices, f.source, first).live.admission.ok);
    VERIFY_RANK(f.host.open_sessions() == 1);
    VERIFY_RANK(!s.open(f.request, {}, f.source, sid).live.admission.ok);
    f.empty();
    const auto next = s.provision();
    VERIFY_RANK(next);
    f.source.during_capture = [&] {
        VERIFY_RANK(!s.provision() && !s.cancel_provision(next));
        VERIFY_RANK(!s.open(f.request, f.devices, f.source).live.admission.ok);
        f.devices.clear();
        f.request.ranks.clear();
    };
    auto opened = s.open(f.request, f.devices, f.source, next);
    const auto g = opened.grant;
    VERIFY_RANK(opened.live.admission.ok && g.session() == next && g.size() == 2);
    VERIFY_RANK(Session::rank(g, 1).bus() == 3 && f.source.reads == 4);
    VERIFY_RANK(s.rollback(g, settled(g), true) == Session::Rollback::Released);
    f.empty();
}

void lifecycle(int count) {
    Fixture f(count);
    auto& s = f.owner;
    const auto g = f.open();
    VERIFY_RANK(g.size() == f.devices.size() && f.source.reads == 4 && f.host.open_sessions() == 1);
    const std::vector<int> ask = count == 2 ? std::vector<int>{3, 9} : std::vector<int>{3, 6, 9, 32};
    VERIFY_RANK(f.source.asked == ask);
    VERIFY_RANK(!s.open(f.request, f.devices, f.source).live.admission.ok);
    VERIFY_RANK(!s.retire(g, finished(g)));
    VERIFY_RANK(!s.realize(Session::rank(g, -1), Kind::Pinned, 1, "bad"));
    VERIFY_RANK(!s.realize(Session::rank(g, count), Kind::Pinned, 1, "bad"));

    std::vector<std::thread> workers;
    for (int i = 0; i < count; ++i) {
        const auto r = Session::rank(g, i);
        VERIFY_RANK(r.index() == i && r.bus() == f.request.ranks[i].card);
        VERIFY_RANK(r.binding() && r.binding()->device == f.devices[i].device);
        workers.emplace_back([&s, r, i] {
            VERIFY_RANK(!s.realize(r, Kind::Pinned, 11 + i, "over"));
            VERIFY_RANK(s.realize(r, Kind::Pinned, 10 + i, "pool"));
            VERIFY_RANK(!s.realize(r, Kind::Pageable, 1, "pool"));
            VERIFY_RANK(!s.reconcile_checkpoint_bound(r, Bytes::unknown(), "ck"));
            VERIFY_RANK(!s.reconcile_checkpoint_bound(r, Bytes::known(21), "ck"));
            VERIFY_RANK(s.reconcile_checkpoint_bound(r, Bytes::known(i), "ck"));
            VERIFY_RANK(!s.reconcile_checkpoint_bound(r, Bytes::known(0), "again"));
            VERIFY_RANK(!s.release_unused(r, Kind::Pinned, 1, "pin"));
            VERIFY_RANK(s.release_unused(r, Kind::Misc, 12, "loader"));
            VERIFY_RANK(!s.release_unused(r, Kind::Misc, 1, "loader"));
            VERIFY_RANK(s.release_unused(r, Kind::Pageable, i + 1, "ram"));
            VERIFY_RANK(s.realize(r, Kind::VramCommitted, 50 + i, "device"));
            VERIFY_RANK(s.realize(r, Kind::VramPools, 50 + i, "job"));
        });
    }
    for (auto& worker : workers) worker.join();
    const auto view = f.host.view();
    VERIFY_RANK(view->reservations.size() == 1 && view->reservations.front().lines.size() == g.size());
    const auto& reservation = view->reservations.front();
    VERIFY_RANK(reservation.generation == g.generation() && reservation.session == g.session());
    for (const auto& l : reservation.lines) {
        VERIFY_RANK(l.card == f.request.ranks.at(l.rank).card && !l.checkpoint_bound);
        VERIFY_RANK(l.checkpoint_actual == l.rank);
        VERIFY_RANK(l.realized[static_cast<int>(Kind::Pinned)] == 10 + 2 * l.rank);
        VERIFY_RANK(l.held[static_cast<int>(Kind::Pageable)] == 29 - l.rank);
        VERIFY_RANK(l.held[static_cast<int>(Kind::Misc)] == 28);
    }

    VERIFY_RANK(s.close(g) && !s.close(g) && !s.accepting(g));
    const auto r = Session::rank(g, 0);
    VERIFY_RANK(!s.realize(r, Kind::Misc, 1, "late") && !s.release_unused(r, Kind::Misc, 1, "late"));
    VERIFY_RANK(!s.unback(r, Kind::VramCommitted, 51, "free"));
    VERIFY_RANK(s.unback(r, Kind::VramCommitted, 25, "free"));
    VERIFY_RANK(!s.unback(r, Kind::VramCommitted, 25, "free"));
    VERIFY_RANK(s.unback(r, Kind::VramCommitted, 25, "tail"));
    VERIFY_RANK(s.unback(r, Kind::VramPools, 50, "job-free"));
    VERIFY_RANK(!s.unback(r, Kind::VramCommitted, 1, "free"));
    auto done = finished(g);
    done.back().drained = false;
    VERIFY_RANK(!s.retire(g, done));
    done.back().drained = true;
    done.back().freed = false;
    VERIFY_RANK(!s.retire(g, done));
    done.back() = done.front();
    VERIFY_RANK(!s.retire(g, done));
    done.pop_back();
    VERIFY_RANK(!s.retire(g, done));
    VERIFY_RANK(f.host.view()->reservations.size() == 1);
    VERIFY_RANK(!s.open(f.request, f.devices, f.source).live.admission.ok);
    VERIFY_RANK(s.retire(g, finished(g)) && !s.retire(g, finished(g)));
    f.empty();

    const auto next = f.open();
    VERIFY_RANK(next != g && !s.close(g));
    const auto generation = f.host.view()->generation;
    VERIFY_RANK(!s.realize(r, Kind::Pinned, 1, "pool"));
    VERIFY_RANK(!s.release_unused(r, Kind::Pageable, 1, "unused"));
    VERIFY_RANK(!s.reconcile_checkpoint_bound(r, Bytes::known(0), "ck"));
    VERIFY_RANK(!s.unback(r, Kind::Pinned, 1, "old"));
    VERIFY_RANK(s.rollback(next, settled(g), true) == Session::Rollback::Refused);
    VERIFY_RANK(f.host.view()->generation == generation);
    VERIFY_RANK(s.close(next) && !s.retire(next, finished(g)));
    VERIFY_RANK(s.retire(next, finished(next)));
    f.empty();
}

void zero_line_and_foreign_grant() {
    Fixture f;
    f.request.ranks[1] = RankNeed{};
    f.request.ranks[1].rank = 1;
    f.request.ranks[1].card = 3;
    const auto g = f.open();
    VERIFY_RANK(g.size() == 2 && f.host.view()->reservations[0].lines.size() == 1);
    VERIFY_RANK(f.source.asked.size() == 1 && f.source.asked[0] == 9);
    VERIFY_RANK(!f.owner.realize(Session::rank(g, 1), Kind::Pinned, 1, "no-line"));

    Fixture other;
    const auto foreign = other.open();
    VERIFY_RANK(g.session() == foreign.session() && g.id() == foreign.id() &&
                g.generation() == foreign.generation() && g != foreign);
    VERIFY_RANK(!f.owner.realize(Session::rank(foreign, 0), Kind::Pinned, 1, "foreign"));
    VERIFY_RANK(other.owner.rollback(foreign, settled(foreign), true) == Session::Rollback::Released);
    other.empty();

    auto done = finished(g);
    done.pop_back();
    VERIFY_RANK(f.owner.close(g) && !f.owner.retire(g, done));
    VERIFY_RANK(f.owner.retire(g, finished(g)));
    f.empty();
}

void partial_start() {
    Fixture f(4);
    auto& s = f.owner;
    const auto g = f.open();
    const auto r = Session::rank(g, 2);
    VERIFY_RANK(s.realize(r, Kind::Pinned, 7, "pool"));
    auto pending = settled(g);
    pending.back().settled = false;
    const auto before = f.host.view();
    VERIFY_RANK(s.rollback(g, pending, true) == Session::Rollback::Refused);
    VERIFY_RANK(s.rollback(g, settled(g), false) == Session::Rollback::Refused);
    pending.back() = pending.front();
    VERIFY_RANK(s.rollback(g, pending, true) == Session::Rollback::Refused);
    VERIFY_RANK(f.host.view()->generation == before->generation);
    VERIFY_RANK(s.rollback(g, settled(g), true) == Session::Rollback::NeedsRetire);
    const auto v = f.host.view();
    VERIFY_RANK(!f.host.open_sessions() && v->reservations.size() == 1);
    VERIFY_RANK(v->reservations.front().state == ResState::Retiring);
    for (auto held : v->totals.held) VERIFY_RANK(!held);
    VERIFY_RANK(!s.accepting(g) && !s.realize(r, Kind::Pinned, 1, "late"));
    VERIFY_RANK(!s.reconcile_checkpoint_bound(r, Bytes::known(0), "late"));
    VERIFY_RANK(s.unback(r, Kind::Pinned, 7, "free"));
    VERIFY_RANK(s.retire(g, finished(g)));
    f.empty();
}

void sections() {
    Fixture f;
    auto& s = f.owner;
    f.request.sections = {{"table", 64, true, SectionOrigin::TableShare}, {"pending", 32}};
    const auto g = f.open();
    const auto inc = s.section_incarnation(g, "table");
    VERIFY_RANK(inc && !s.section_incarnation(g, "other"));
    VERIFY_RANK(!s.realize_section(g, "table", inc + 1));
    VERIFY_RANK(s.realize_section(g, "table", inc));
    VERIFY_RANK(!s.realize_section(g, "table", inc) && !s.section_incarnation(g, "table"));
    VERIFY_RANK(s.rollback(g, settled(g), true) == Session::Rollback::NeedsRetire);
    const auto v = f.host.view();
    VERIFY_RANK(v->sections.size() == 1 && v->sections[0].mapped == 1);
    VERIFY_RANK(v->reservations[0].sections.size() == 1 && !v->totals.pins());

    // A second reservation pending on the same key pays one more view pin.
    Session peer(f.host);
    f.source.engine_pins = 64;
    f.request.sections.pop_back();
    const auto other = peer.open(f.request, f.devices, f.source).grant;
    VERIFY_RANK(peer.section_incarnation(other, "table") == inc);
    VERIFY_RANK(!s.close(other) && !peer.realize_section(g, "table", inc));
    VERIFY_RANK(!peer.realize(Session::rank(g, 0), Kind::Pinned, 1, "foreign"));
    VERIFY_RANK(f.host.view()->totals.section_views_pinned == 64);
    VERIFY_RANK(s.retire(g, finished(g)));
    f.source.engine_pins = 0;
    VERIFY_RANK(f.host.view()->totals.sections_pinned == 64);
    VERIFY_RANK(peer.rollback(other, settled(other), true) == Session::Rollback::Released);
    f.empty();

    const auto fresh = f.open();
    const auto current = s.section_incarnation(fresh, "table");
    VERIFY_RANK(current && current != inc);
    VERIFY_RANK(!s.realize_section(g, "table", current));
    VERIFY_RANK(!s.realize_section(fresh, "table", inc));
    VERIFY_RANK(s.realize_section(fresh, "table", current));
    VERIFY_RANK(s.close(fresh) && s.retire(fresh, finished(fresh)));
    f.empty();
}

void stale_capture_and_loan() {
    Fixture f;
    auto& s = f.owner;
    const auto g = f.open();
    const auto r = Session::rank(g, 1);
    Session peer(f.host);
    f.source.during_capture = [&] { VERIFY_RANK(s.realize(r, Kind::Pinned, 5, "pool")); };
    const auto refused = peer.open(f.request, f.devices, f.source);
    VERIFY_RANK(!refused.grant.id() && refused.live.admission.code == "stale-capacity");
    VERIFY_RANK(f.host.open_sessions() == 1 && f.host.view()->reservations.size() == 1);

    const auto loan = f.host.lend({g.session(), g.id(), 1, Kind::Pinned, g.session(), LoanSource::Arena, 5});
    VERIFY_RANK(loan.ok && s.close(g));
    VERIFY_RANK(!s.unback(r, Kind::Pinned, 1, "free") && !s.retire(g, finished(g)));
    RecallTicket ticket;
    VERIFY_RANK(f.host.begin_recall(Caller{g.session()}, loan.id, &ticket));
    VERIFY_RANK(f.host.complete_recall(Caller{g.session()}, loan.id, ticket.fence, 5));
    VERIFY_RANK(s.unback(r, Kind::Pinned, 5, "free") && s.retire(g, finished(g)));
    f.empty();
}

void stop_and_destruct() {
    {
        Fixture f;
        f.source.during_capture = [&] { VERIFY_RANK(f.host.stop()); };
        const auto out = f.owner.open(f.request, f.devices, f.source);
        VERIFY_RANK(!out.grant.session() && out.live.admission.code == "not-running");
        f.empty();
    }
    {
        Fixture f;
        auto& s = f.owner;
        const auto g = f.open();
        const auto r = Session::rank(g, 1);
        VERIFY_RANK(s.realize(r, Kind::Pinned, 4, "pool"));
        std::size_t abandoned = 0;
        VERIFY_RANK(f.host.stop(&abandoned) && abandoned == 1);
        const auto held = f.host.view()->totals.pins();
        VERIFY_RANK(held && !s.accepting(g) && !s.realize(r, Kind::Pinned, 1, "late"));
        VERIFY_RANK(s.rollback(g, settled(g), true) == Session::Rollback::Refused);
        VERIFY_RANK(s.close(g) && f.host.view()->totals.pins() == held);
        VERIFY_RANK(s.unback(r, Kind::Pinned, 4, "free") && s.retire(g, finished(g)));
        f.empty();
    }
    {
        Fixture f;
        Session::Grant g;
        {
            Session engine(f.host);
            g = engine.open(f.request, f.devices, f.source).grant;
            VERIFY_RANK(g.id());
        }
        const auto v = f.host.view();
        VERIFY_RANK(!f.host.open_sessions() && v->reservations.size() == 1 && v->totals.pins());
        VERIFY_RANK(v->reservations[0].state == ResState::Retiring);
        VERIFY_RANK(f.host.retire(Caller{g.session()}, g.id()));
        f.empty();
    }
}
void engine_owner(int count) {
    Fixture f(count);
    for (int i = 1; i < count; ++i) f.request.ranks[i].checkpoint_pin_bound = 0;
    std::array<bool, 4> free{true, true, true, true};
    const std::span<const bool> all{free.data(), static_cast<std::size_t>(count)};
    const auto capture = [&](Session& session, SessionId sid) {
        return session.open(f.request, f.devices, f.source, sid);
    };
    {
        RankHold h(f.host);
        VERIFY_RANK(h.provision() && !h.provision() && !h.active());
        VERIFY_RANK(h.finish(false, false, {}));  // cancelled before capture
        VERIFY_RANK(!h.provision());
        f.empty();
    }
    {
        RankHold h(f.host);
        f.source.missing = 3;
        VERIFY_RANK(h.provision() && !h.open(capture).admission.ok);
        VERIFY_RANK(!h.granted() && !h.start() && !h.backed(0, 1, 1));
        f.source.missing = -1;
        f.empty();
    }
    {
        RankHold h(f.host);
        VERIFY_RANK(h.provision() && h.open(capture).admission.ok);
        VERIFY_RANK(!h.matches(0, 0, 0) && h.matches(0, 0, 1) && !h.matches(count, count, 0));
        VERIFY_RANK(h.backed(0, 80, 0) && !h.backed(0, 80, 0));
        VERIFY_RANK(h.deferred_pool(0, 8) && !h.deferred_pool(0, 1));
        VERIFY_RANK(!h.backed(1, 81, 0));  // physical receipt succeeded, job receipt refused
        VERIFY_RANK(!h.start() && !h.finish(false, true, all));
        free[count - 1] = false;
        VERIFY_RANK(!h.finish(true, true, all) && h.active());
        free[count - 1] = true;
        VERIFY_RANK(!h.finish(true, false, all) && !h.finish(true, true, all.first(1)));
        VERIFY_RANK(h.finish(true, true, all) && !h.granted());
        f.empty();
    }
    {
        RankHold h(f.host);
        VERIFY_RANK(h.provision() && h.open(capture).admission.ok);
        for (int i = 0; i < count; ++i) VERIFY_RANK(h.backed(i, 80, 8));
        VERIFY_RANK(h.loader_done(30) && !h.loader_done(30));
        VERIFY_RANK(!h.start() && !h.checkpoint(21, true));
        VERIFY_RANK(h.checkpoint(13, true) && !h.checkpoint(0, true));
        VERIFY_RANK(h.start() && !h.start());
        for (int i = 0; i < count; ++i) {
            const auto token = h.token(i);
            VERIFY_RANK(token.binding() && token.binding()->device == f.devices[i].device);
            VERIFY_RANK(h.context(i, 1) && h.setup(i, 10) && !h.setup(i, 1));
        }
        VERIFY_RANK(!h.shared(1) && h.shared(9 * count + 13 + 1));
        VERIFY_RANK(h.close() && !h.active());
        VERIFY_RANK(!h.finish(true, false, all) && h.granted());
        VERIFY_RANK(h.finish(true, true, all));
        f.empty();
    }
    {
        RankHold h(f.host);
        VERIFY_RANK(h.provision() && h.open(capture).admission.ok);
        VERIFY_RANK(h.checkpoint(0, true));
        std::size_t abandoned = 0;
        VERIFY_RANK(f.host.stop(&abandoned) && abandoned == 1);
        VERIFY_RANK(!h.active() && h.finish(true, true, all));
        f.empty();
    }
}

// Different pool, non-pool and host demands on every card. Rank zero alone
// owns the shared store bound, sweep and allowance. All units are bytes.
Request job_request(int count) {
    Request q;
    q.private_threaded_commit = true;
    const int physical[] = {100, 60, 41, 31}, pool[] = {80, 50, 23, 20};
    for (int i = 0; i < count; ++i) {
        RankNeed n;
        n.rank = i;
        n.card = 3 + i;
        n.vram_committed = physical[i];
        n.vram_pools = pool[i];
        n.pinned = 3 + i;
        q.ranks.push_back(n);
    }
    auto& first = q.ranks.front();
    first.checkpoint_pin_bound = 2;
    first.pageable = 7;
    first.misc = 11;
    return q;
}

Capacity job_capacity(const Ledger& l, int count, std::int64_t limit, std::int64_t process = 23) {
    Capacity c;
    auto& m = c.machine;
    m.taken_ns = 100 + l.epoch();
    m.selected = count;
    m.visible = 4;
    m.shared_budget = Bytes::known(64 * GiB);
    m.ram_total = Bytes::known(128 * GiB);
    m.ram_avail = Bytes::known(80 * GiB);
    m.commit_avail = Bytes::known(64 * GiB);
    m.process_commit = process;
    m.job_object = Bytes::known(limit);
    c.pool_backing = PoolBacking::HipMalloc;
    for (int i = 0; i < count; ++i) c.cards.push_back({3 + i, Bytes::known(100)});
    auto& j = c.threaded_job;
    j.id = 42;
    j.epoch = c.epoch = l.epoch();
    j.taken_ns = m.taken_ns;
    j.scheduler_guarantee = true;
    j.depth = 1;
    j.job_limit = m.job_object;
    j.process_limit = Bytes::unbounded();
    j.job_commit = process + 13;
    j.peer_hold = 7;
    return c;
}

void job_edges(int count) {
    Ledger l;
    l.open(1);
    const auto q = job_request(count);
    // TP2: 160 ordinary + 9 pins + 18 pageable/misc. TP4: 232 + 20 + 18.
    const auto need = count == 2 ? 187 : 270;
    const auto limit = 23 + 13 + 7 + need;
    auto c = job_capacity(l, count, limit);
    auto short_job = job_capacity(l, count, limit - 1);
    VERIFY_RANK(l.preflight(q, short_job).code == "job-object");
    VERIFY_RANK(l.plan(1, q, short_job).code == "job-object");
    VERIFY_RANK(l.reserve(1, q, short_job, 0).code == "job-object");
    auto short_process = c;
    short_process.machine.job_object = short_process.threaded_job.process_limit = Bytes::known(23 + need - 1);
    VERIFY_RANK(l.reserve(1, q, short_process, 0).code == "job-object");
    auto short_card = c;
    short_card.cards.back().vram_free = Bytes::known(q.ranks.back().vram_committed - 1);
    VERIFY_RANK(l.reserve(1, q, short_card, 0).code == "vram");
    auto short_commit = c;
    short_commit.machine.commit_avail = Bytes::known(count == 2 ? 26 : 37);
    VERIFY_RANK(l.reserve(1, q, short_commit, 0).code == "commit");
    c.machine.job_object = c.threaded_job.process_limit = Bytes::known(23 + need);
    VERIFY_RANK(l.preflight(q, c).ok && l.plan(1, q, c).ok);
    const auto g = l.reserve(1, q, c, 0);
    VERIFY_RANK(g.ok && g.budget.job_object_room == Bytes::known(count == 2 ? 9 : 20));
    VERIFY_RANK(l.find(g.id) && l.find(g.id)->threaded_job_id == 42 && !l.find(g.id)->private_card_commit);
    VERIFY_RANK(l.rollback(Caller{1}, g.id, nullptr) && !l.find(g.id));
    VERIFY_RANK(l.epoch() == c.epoch + 1 && l.reserve(1, q, c, 0).code == "stale-capacity");
}

void job_receipts(bool rollback) {
    Ledger l;
    l.open(1);
    l.open(2);
    const auto g = l.reserve(1, job_request(2), job_capacity(l, 2, 230), 0);
    VERIFY_RANK(g.ok);
    Request extra;
    extra.ranks.emplace_back().pinned = 1;  // ordinary client must still observe W5
    const auto edge = [&](int process, int pins, int limit) {
        auto c = job_capacity(l, 2, limit, process);
        c.engine_pinned = pins;
        VERIFY_RANK(l.plan(2, extra, c).ok);
        auto changed = c;
        ++changed.threaded_job.id;
        VERIFY_RANK(!l.reserve(2, extra, changed, 0).ok);
        changed.threaded_job = {};
        VERIFY_RANK(!l.reserve(2, extra, changed, 0).ok);
        --c.machine.job_object.v;
        --c.threaded_job.job_limit.v;
        VERIFY_RANK(l.reserve(2, extra, c, 0).code == "job-object");
    };
    const auto stale = job_capacity(l, 2, 1000);
    VERIFY_RANK(l.realize({1, g.id, 0, Kind::VramCommitted, 80, "physical"}, nullptr));
    VERIFY_RANK(!l.realize({1, g.id, 0, Kind::VramCommitted, 80, "physical"}, nullptr));
    VERIFY_RANK(l.realize({1, g.id, 1, Kind::VramPools, 50, "pool"}, nullptr));
    VERIFY_RANK(l.reserve(2, extra, stale, 0).code == "stale-capacity");
    // Crossed receipts: max(20,80) + max(60,0) = 140, not max(80,80).
    edge(153, 0, 153 + 20 + 140 + 27 + 1);
    VERIFY_RANK(!l.reserve(2, extra, job_capacity(l, 2, 1000, 129), 0).ok);
    VERIFY_RANK(l.realize({1, g.id, 0, Kind::VramPools, 80, "pool"}, nullptr));
    VERIFY_RANK(l.realize({1, g.id, 1, Kind::VramCommitted, 50, "physical"}, nullptr));
    edge(153, 0, 153 + 20 + 30 + 27 + 1);
    VERIFY_RANK(l.realize({1, g.id, 0, Kind::VramCommitted, 7, "setup"}, nullptr));
    VERIFY_RANK(l.realize({1, g.id, 1, Kind::Pinned, 4, "context"}, nullptr));
    VERIFY_RANK(l.reconcile_checkpoint_bound({1, g.id, g.generation, 0, Bytes::known(1), "store"}, nullptr));
    VERIFY_RANK(l.release_unused({1, g.id, 0, Kind::Pageable, 7, "sweep"}, nullptr));
    edge(165, 5, 165 + 20 + 23 + 14 + 1);
    VERIFY_RANK(!l.reserve(2, extra, job_capacity(l, 2, 1000, 165), 0).ok); // missing live pins
    const auto epoch = l.epoch();
    if (rollback) {
        VERIFY_RANK(l.rollback(Caller{1}, g.id, nullptr) && l.epoch() == epoch + 1);
        edge(165, 5, 165 + 20 + 1); // surviving receipts in live usage, pending setup cancelled
    } else {
        VERIFY_RANK(l.close(1, nullptr));
        edge(165, 5, 165 + 20 + 23 + 14 + 1); // still draining
    }
    VERIFY_RANK(l.find(g.id) && l.find(g.id)->state == ResState::Retiring);
    VERIFY_RANK(l.unback({1, g.id, 0, Kind::VramCommitted, 7, "setup-free"}, nullptr));
    edge(158, 5, 158 + 20 + (rollback ? 0 : 37) + 1);
    const auto prior = l.epoch();
    VERIFY_RANK(l.retire(Caller{1}, g.id, nullptr) && l.epoch() == prior + 1);
    auto ordinary = job_capacity(l, 2, 24);
    ordinary.threaded_job = {};
    VERIFY_RANK(l.reserve(2, extra, ordinary, 0).ok);
}

void job_refusals() {
    Ledger l;
    l.open(1);
    const auto q = job_request(2);
    const auto c = job_capacity(l, 2, 1000);
    const auto reject = [&](Request request, Capacity cap) {
        const auto generation = l.generation();
        VERIFY_RANK(!l.preflight(request, cap).ok && !l.plan(1, request, cap).ok);
        const auto a = l.reserve(1, request, cap, 0);
        VERIFY_RANK(!a.ok && !a.id && l.generation() == generation && l.view().reservations.empty());
    };
    const auto bad_capacity = [&](auto edit) {
        auto bad = c;
        edit(bad);
        reject(q, bad);
    };
    bad_capacity([](Capacity& b) { b.threaded_job = {}; });
    bad_capacity([](Capacity& b) { b.threaded_job.depth = 2; });
    bad_capacity([](Capacity& b) { b.threaded_job.scheduler_guarantee = false; });
    bad_capacity([](Capacity& b) { b.threaded_job.id = 0; });
    bad_capacity([](Capacity& b) { ++b.threaded_job.epoch; });
    bad_capacity([](Capacity& b) { ++b.threaded_job.taken_ns; });
    bad_capacity([](Capacity& b) { b.threaded_job.job_commit = 22; });
    bad_capacity([](Capacity& b) { b.threaded_job.peer_hold = -1; });
    bad_capacity([](Capacity& b) { b.threaded_job.peer_hold = INT64_MAX; });
    bad_capacity([](Capacity& b) { b.threaded_job.process_limit = Bytes::unknown(); });
    bad_capacity([](Capacity& b) { b.threaded_job.job_limit = Bytes::unbounded(); });
    bad_capacity([](Capacity& b) { b.machine.process_commit = -1; });
    bad_capacity([](Capacity& b) { b.machine.job_object = Bytes::unknown(); });
    bad_capacity([](Capacity& b) { ++b.machine.job_object.v; });
    bad_capacity([](Capacity& b) { b.machine.selected = 4; });
    bad_capacity([](Capacity& b) { b.machine.commit_avail = Bytes::unknown(); });
    bad_capacity([](Capacity& b) { b.pool_backing = PoolBacking::Unknown; });
    bad_capacity([](Capacity& b) { b.pool_backing = PoolBacking::VirtualMemory; });
    bad_capacity([](Capacity& b) { b.cards.pop_back(); });
    auto malformed = q;
    malformed.private_card_commit = true;
    reject(malformed, c);
    for (int count : {1, 3}) reject(job_request(count), c);
    malformed = q;
    malformed.ranks[1].rank = 2;
    reject(malformed, c);
    malformed = q;
    malformed.ranks[1].card = malformed.ranks[0].card;
    reject(malformed, c);
    malformed = q;
    malformed.ranks[1].vram_reserved = 1;
    reject(malformed, c);
    malformed = q;
    malformed.ranks[1].vram_pools = 0;
    reject(malformed, c);
    malformed.ranks[1].vram_pools_known = false;
    reject(malformed, c);
    malformed = q;
    malformed.ranks[0].vram_committed = INT64_MAX;
    VERIFY_RANK(l.reserve(1, malformed, c, 0).code == "overflow");
    malformed = q;
    malformed.ranks[1].misc = INT64_MAX - 11;
    VERIFY_RANK(l.reserve(1, malformed, c, 0).code == "overflow");
    auto huge = job_capacity(l, 2, INT64_MAX);
    huge.threaded_job.job_commit = INT64_MAX - 10;
    VERIFY_RANK(l.reserve(1, q, huge, 0).code == "overflow");

    // W3 still charges its certified pool bound (80), not physical (100).
    auto single = job_request(1);
    single.private_threaded_commit = false;
    single.private_card_commit = true;
    auto tp1 = job_capacity(l, 1, 23 + 80 + 3 + 2 + 7 + 11);
    tp1.threaded_job = {};
    tp1.pool_backing = PoolBacking::VirtualMemory;
    VERIFY_RANK(l.plan(1, single, tp1).ok);
    --tp1.machine.job_object.v;
    VERIFY_RANK(l.reserve(1, single, tp1, 0).code == "job-object");
    single.ranks.push_back(q.ranks[1]);
    reject(single, c);
}

void job_overlap() {
    Ledger l;
    l.open(1);
    l.open(2);
    Request ordinary;
    auto& n = ordinary.ranks.emplace_back();
    n.card = 3;
    n.vram_committed = 9;
    n.vram_pools = 2;
    n.pinned = 3;
    n.pageable = 4;
    n.misc = 5;
    const auto old = l.reserve(1, ordinary, job_capacity(l, 2, 1000), 0);
    VERIFY_RANK(old.ok && l.close(1, nullptr));
    auto q = job_request(2);
    auto c = job_capacity(l, 2, 230 + 21);
    // Earlier ordinary holds still drain. Check the card and job independently.
    VERIFY_RANK(l.reserve(2, q, c, 0).code == "vram");
    c.cards[0].vram_free = Bytes::known(109);
    ++c.threaded_job.peer_hold;
    VERIFY_RANK(l.reserve(2, q, c, 0).code == "job-object");
    --c.threaded_job.peer_hold;
    const auto g = l.reserve(2, q, c, 0);
    VERIFY_RANK(g.ok && l.retire(Caller{1}, old.id, nullptr));
    VERIFY_RANK(l.rollback(Caller{2}, g.id, nullptr));

    // Dropping W5 without either a receipt or a checkpoint still invalidates
    // a capture started under the stronger private rule.
    q.ranks[0].checkpoint_pin_bound = 0;
    auto fresh = job_capacity(l, 2, 230);
    const auto next = l.reserve(2, q, fresh, 0);
    VERIFY_RANK(next.ok && l.rollback(Caller{2}, next.id, nullptr));
    VERIFY_RANK(l.plan(2, ordinary, fresh).code == "stale-capacity");
}

void job_live_gate() {
    Fixture f;
    f.source.job = Bytes::known(16 * GiB);
    VERIFY_RANK(!f.owner.open(f.request, f.devices, f.source).live.admission.ok);
    f.empty();
    f.request.private_threaded_commit = true;
    // A complete ticket and an innermost binding limit cannot prove containment.
    const auto opened = f.owner.open(f.request, f.devices, f.source);
    VERIFY_RANK(!opened.live.captured && !opened.live.admission.ok &&
                opened.live.admission.code == "job-object" && !opened.grant.id());
    f.empty();
    f.source.job = Bytes::unbounded();
    VERIFY_RANK(!f.owner.open(f.request, f.devices, f.source).live.admission.ok);
    f.empty();
}

void engine_bounds() {
    namespace budget = brl::brt::thread_budget;
    constexpr auto mib = GiB / 1024;
    VERIFY_RANK(budget::margin(32, 64 * mib, 3, mib, 2 * mib) == 85 * mib);
    VERIFY_RANK(budget::margin(96, 0, 2, 0, 0) == 112 * mib);
    VERIFY_RANK(!budget::margin(0, 0, 2, INT64_MAX, 0));
    VERIFY_RANK(!budget::margin(INT64_MAX, 0, 2, 0, 0));
    VERIFY_RANK(!budget::margin(0, 0, 1, 0, 0));
    const auto dynamic = budget::store(GiB, -1, true, 128 * GiB, 8);
    VERIFY_RANK(dynamic && dynamic->tagged && dynamic->limit == 16 * GiB);
    VERIFY_RANK(dynamic->fits(GiB, 0) && dynamic->fits(GiB, 16) && !dynamic->fits(GiB, 17));
    VERIFY_RANK(!dynamic->fits(GiB / 2, 16) && !dynamic->fits(GiB, -1));
    VERIFY_RANK(!budget::store(GiB, -1, true, -1, 8));
    VERIFY_RANK(!budget::store(INT64_MAX, 2, true, 0, 8));
    const auto fixed = budget::store(1024, 3, true, -1, 8);
    VERIFY_RANK(fixed && !fixed->tagged && fixed->fits(1024, 3) && !fixed->fits(1024, 2));
    std::int64_t left = 16;
    VERIFY_RANK(!budget::rectangle(32, INT64_MAX, 2, 0, 8, INT64_MAX, left));
    VERIFY_RANK(!budget::rectangle(32, 1, 2, 24, 8, 95, left));
    VERIFY_RANK(left == 16 && budget::rectangle(32, 1, 2, 24, 8, 96, left));
    VERIFY_RANK(!left && !budget::rectangle(32, 0, 1, 0, 1, 32, left));
    budget::Loader loader;
    const auto peak = loader.peak();
    VERIFY_RANK(peak && peak->new_pins() == GiB + 8 * (64 * mib + 8192) &&
                peak->new_pageable == 8 * GiB + 70 * mib);
    loader.scratch.output = INT64_MAX;
    VERIFY_RANK(!loader.peak());
}
}  // namespace

#if defined(_WIN32)
namespace brl::brt::threaded_proof {
struct ThreadedProofTestAccess {
    static Attestation make_attestation(std::uint64_t id, int depth, bool guarantee,
                                        card_job::Identity process, rad::hb::Bytes job_limit,
                                        rad::hb::Bytes process_limit, std::int64_t job_commit,
                                        std::int64_t peer_hold) noexcept {
        return Attestation(id, depth, guarantee, process, job_limit, process_limit,
                           job_commit, peer_hold);
    }

    static Observation make_observation(std::uint64_t taken_ns, card_job::Identity process,
                                        std::optional<std::uint64_t> private_usage,
                                        card_job::Membership membership,
                                        std::optional<card_job::Limits> innermost,
                                        std::optional<Attestation> attestation) noexcept {
        Observation o;
        o.taken_ns_ = taken_ns;
        o.process_ = process;
        o.private_usage_ = private_usage;
        o.membership_ = membership;
        o.innermost_ = innermost;
        o.attestation_ = attestation;
        return o;
    }

    static Verdict preflight(Lifecycle& lc, const Observation& obs, int rank_count) noexcept {
        return lc.preflight(obs, rank_count);
    }
    static Verdict verify_before_admit(Lifecycle& lc, const Observation& obs, int rank_count) noexcept {
        return lc.verify_before_admit(obs, rank_count);
    }
    static Verdict accept_admit(Lifecycle& lc, CaptureTicket ticket, const Capacity& cap,
                                const Observation& after) noexcept {
        return lc.accept_admit(ticket, cap, after);
    }
    static Verdict verify_setup(Lifecycle& lc, const Observation& obs) noexcept {
        return lc.verify_setup(obs);
    }
    static Verdict verify_ready(Lifecycle& lc, const Observation& obs,
                                std::uint64_t reservation_job_id) noexcept {
        return lc.verify_ready(obs, reservation_job_id);
    }
    static Verdict verify_engine_release(Lifecycle& lc, const Observation& obs) noexcept {
        return lc.verify_engine_release(obs);
    }
    static Verdict verify_final_release(Lifecycle& lc, const Observation& obs) noexcept {
        return lc.verify_final_release(obs);
    }

    static Verdict capture(Lifecycle& lc, Observation obs, const CaptureAsk& ask,
                           int count, LiveMachine* out, const CaptureAsk* sampled = nullptr) {
        const auto& at = sampled ? *sampled : ask;
        obs.ticket_ = at.ticket;
        obs.scope_ = at.threaded;
        rad::hb::Snapshot process;
        process.visible = 4;
        process.selected = count;
        process.shared_budget = rad::hb::Bytes::known(64LL << 30);
        // Cached dynamic fields must never get used.
        process.process_commit = 999;
        process.job_object = rad::hb::Bytes::unbounded();
        return lc.capture(ask, process, PoolBacking::HipMalloc, obs,
                          {128LL << 30, 80LL << 30, 64LL << 30}, out);
    }
};
}  // namespace brl::brt::threaded_proof

namespace {
namespace tp = brl::brt::threaded_proof;
namespace cj = brl::brt::card_job;
using TestProof = tp::ThreadedProofTestAccess;

constexpr cj::Identity kSyntheticProc{4242, (std::uint64_t{0x01DB1234} << 32) | 0x56789ABCULL};
constexpr std::uint64_t kSyntheticJobId = 9001;

tp::Observation make_valid_obs(std::uint64_t taken_ns, std::int64_t job_limit,
                               std::optional<std::int64_t> process_limit = std::nullopt,
                               std::int64_t private_usage = 23,
                               std::int64_t job_commit_delta = 13,
                               std::int64_t peer_hold = 7,
                               std::uint64_t job_id = kSyntheticJobId,
                               cj::Identity proc = kSyntheticProc) {
    const std::uint32_t flags = JOB_OBJECT_LIMIT_JOB_MEMORY |
        (process_limit ? JOB_OBJECT_LIMIT_PROCESS_MEMORY : 0u);
    // Deliberately populate stale UINT64_MAX when process limit flag is absent.
    const std::uint64_t raw_proc = process_limit ? static_cast<std::uint64_t>(*process_limit) : UINT64_MAX;
    const cj::Limits lim{flags, raw_proc, static_cast<std::uint64_t>(job_limit)};
    const Bytes proc_bytes = process_limit ? Bytes::known(*process_limit) : Bytes::unbounded();
    const auto att = TestProof::make_attestation(
        job_id, 1, true, proc, Bytes::known(job_limit), proc_bytes,
        private_usage + job_commit_delta, peer_hold);
    return TestProof::make_observation(
        taken_ns, proc, static_cast<std::uint64_t>(private_usage),
        cj::Membership::Inside, lim, att);
}

void preflight_distinct_refusal_reasons() {
    auto expect = [](const tp::Observation& obs, int ranks, tp::Category cat, tp::Status st) {
        tp::Lifecycle lc;
        const auto v = TestProof::preflight(lc, obs, ranks);
        VERIFY_RANK(!v.ok() && v.category == cat && v.status == st);
        VERIFY_RANK(lc.stage() == tp::Stage::Refused && !lc.admitted_intact());
        VERIFY_RANK(lc.last_verdict().status == st && v.detail && *v.detail);
        // Terminal: a refused lifecycle never retries into approval on a valid observation.
        const auto retry = TestProof::preflight(lc, make_valid_obs(9999, 1000), 2);
        VERIFY_RANK(!retry.ok() && retry.category == tp::Category::Lost &&
                    retry.status == tp::Status::AlreadyTerminated);
    };

    // Distinct Absence: outside any Windows job.
    expect(TestProof::make_observation(100, kSyntheticProc, 23ULL, cj::Membership::Outside,
                                       std::nullopt, std::nullopt),
           2, tp::Category::Absence, tp::Status::NotInJob);

    // Distinct Unsupported: rank counts, uncapped job, process-only job, zero limits, nested job.
    for (int bad_ranks : {0, 1, 3, 5})
        expect(make_valid_obs(100, 1000), bad_ranks, tp::Category::Unsupported,
               tp::Status::UnsupportedRankCount);
    expect(TestProof::make_observation(100, kSyntheticProc, 23ULL, cj::Membership::Inside,
                                       cj::Limits{0, UINT64_MAX, UINT64_MAX}, std::nullopt),
           2, tp::Category::Unsupported, tp::Status::UnsupportedUncappedJob);
    expect(TestProof::make_observation(100, kSyntheticProc, 23ULL, cj::Membership::Inside,
                                       cj::Limits{JOB_OBJECT_LIMIT_PROCESS_MEMORY, 4096, 8192},
                                       std::nullopt),
           2, tp::Category::Unsupported, tp::Status::UnsupportedProcessOnlyJob);
    expect(TestProof::make_observation(100, kSyntheticProc, 23ULL, cj::Membership::Inside,
                                       cj::Limits{JOB_OBJECT_LIMIT_JOB_MEMORY, 0, 0}, std::nullopt),
           2, tp::Category::Unsupported, tp::Status::UnsupportedZeroLimit);
    expect(TestProof::make_observation(
               100, kSyntheticProc, 23ULL, cj::Membership::Inside,
               cj::Limits{JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_PROCESS_MEMORY, 0, 4096},
               std::nullopt),
           2, tp::Category::Unsupported, tp::Status::UnsupportedZeroLimit);
    {
        const cj::Limits lim{JOB_OBJECT_LIMIT_JOB_MEMORY, 0, 4096};
        const auto nested = TestProof::make_attestation(
            kSyntheticJobId, 2, true, kSyntheticProc, Bytes::known(4096), Bytes::unbounded(), 40, 0);
        expect(TestProof::make_observation(100, kSyntheticProc, 23ULL, cj::Membership::Inside, lim, nested),
               2, tp::Category::Unsupported, tp::Status::UnsupportedNestedJob);
    }

    // Distinct Unverified: finite local job without trusted external attestation, plus OS read failures.
    expect(TestProof::make_observation(100, kSyntheticProc, 23ULL, cj::Membership::Inside,
                                       cj::Limits{JOB_OBJECT_LIMIT_JOB_MEMORY, 0, 4096}, std::nullopt),
           2, tp::Category::Unverified, tp::Status::UnverifiedAttestation);
    {
        const cj::Limits lim{JOB_OBJECT_LIMIT_JOB_MEMORY, 0, 4096};
        const auto zero_depth = TestProof::make_attestation(
            kSyntheticJobId, 0, true, kSyntheticProc, Bytes::known(4096), Bytes::unbounded(), 40, 0);
        expect(TestProof::make_observation(100, kSyntheticProc, 23ULL, cj::Membership::Inside, lim, zero_depth),
               2, tp::Category::Unverified, tp::Status::UnverifiedAttestation);
        const auto no_guarantee = TestProof::make_attestation(
            kSyntheticJobId, 1, false, kSyntheticProc, Bytes::known(4096), Bytes::unbounded(), 40, 0);
        expect(TestProof::make_observation(100, kSyntheticProc, 23ULL, cj::Membership::Inside, lim, no_guarantee),
               2, tp::Category::Unverified, tp::Status::UnverifiedGuarantee);
        const auto no_id = TestProof::make_attestation(
            0, 1, true, kSyntheticProc, Bytes::known(4096), Bytes::unbounded(), 40, 0);
        expect(TestProof::make_observation(100, kSyntheticProc, 23ULL, cj::Membership::Inside, lim, no_id),
               2, tp::Category::Unverified, tp::Status::MissingJobId);
    }
    expect(TestProof::make_observation(100, {0, kSyntheticProc.created}, 23ULL, cj::Membership::Inside,
                                       cj::Limits{JOB_OBJECT_LIMIT_JOB_MEMORY, 0, 4096}, std::nullopt),
           2, tp::Category::Unverified, tp::Status::MissingIdentity);
    expect(TestProof::make_observation(100, {kSyntheticProc.pid, 0}, 23ULL, cj::Membership::Inside,
                                       cj::Limits{JOB_OBJECT_LIMIT_JOB_MEMORY, 0, 4096}, std::nullopt),
           2, tp::Category::Unverified, tp::Status::MissingIdentity);
    expect(TestProof::make_observation(0, kSyntheticProc, 23ULL, cj::Membership::Inside,
                                       cj::Limits{JOB_OBJECT_LIMIT_JOB_MEMORY, 0, 4096}, std::nullopt),
           2, tp::Category::Unverified, tp::Status::MissingTimestamp);
    expect(TestProof::make_observation(100, kSyntheticProc, 23ULL, cj::Membership::Unknown,
                                       std::nullopt, std::nullopt),
           2, tp::Category::Unverified, tp::Status::UnknownMembership);
    expect(TestProof::make_observation(100, kSyntheticProc, std::nullopt, cj::Membership::Outside,
                                       std::nullopt, std::nullopt),
           2, tp::Category::Unverified, tp::Status::UnreadCommit);
    expect(TestProof::make_observation(100, kSyntheticProc, std::nullopt, cj::Membership::Inside,
                                       cj::Limits{JOB_OBJECT_LIMIT_JOB_MEMORY, 0, 4096}, std::nullopt),
           2, tp::Category::Unverified, tp::Status::UnreadCommit);
    expect(TestProof::make_observation(100, kSyntheticProc, 23ULL, cj::Membership::Inside,
                                       std::nullopt, std::nullopt),
           2, tp::Category::Unverified, tp::Status::UnreadLimits);

    // Distinct Malformed: inconsistent states, overflows, attestation contradictions, peer overflow.
    expect(TestProof::make_observation(100, kSyntheticProc, 23ULL, cj::Membership::Outside,
                                       cj::Limits{}, std::nullopt),
           2, tp::Category::Malformed, tp::Status::Inconsistent);
    {
        const auto att = TestProof::make_attestation(
            kSyntheticJobId, 1, true, kSyntheticProc, Bytes::known(4096), Bytes::unbounded(), 40, 0);
        expect(TestProof::make_observation(100, kSyntheticProc, 23ULL, cj::Membership::Outside,
                                           std::nullopt, att),
               2, tp::Category::Malformed, tp::Status::Inconsistent);
    }
    expect(TestProof::make_observation(100, kSyntheticProc, 23ULL, static_cast<cj::Membership>(99),
                                       std::nullopt, std::nullopt),
           2, tp::Category::Malformed, tp::Status::Inconsistent);
    expect(TestProof::make_observation(100, kSyntheticProc, std::uint64_t{INT64_MAX} + 1,
                                       cj::Membership::Inside,
                                       cj::Limits{JOB_OBJECT_LIMIT_JOB_MEMORY, 0, 4096}, std::nullopt),
           2, tp::Category::Malformed, tp::Status::CommitOverflow);
    expect(TestProof::make_observation(100, kSyntheticProc, 23ULL, cj::Membership::Inside,
                                       cj::Limits{JOB_OBJECT_LIMIT_JOB_MEMORY, 0, std::uint64_t{INT64_MAX} + 1},
                                       std::nullopt),
           2, tp::Category::Malformed, tp::Status::LimitOverflow);
    expect(TestProof::make_observation(
               100, kSyntheticProc, 23ULL, cj::Membership::Inside,
               cj::Limits{JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_PROCESS_MEMORY,
                          std::uint64_t{INT64_MAX} + 1, 4096},
               std::nullopt),
           2, tp::Category::Malformed, tp::Status::LimitOverflow);
    {
        const cj::Limits lim{JOB_OBJECT_LIMIT_JOB_MEMORY, 0, 4096};
        auto wrong_proc = kSyntheticProc;
        ++wrong_proc.pid;
        expect(TestProof::make_observation(
                   100, kSyntheticProc, 23ULL, cj::Membership::Inside, lim,
                   TestProof::make_attestation(kSyntheticJobId, 1, true, wrong_proc,
                                               Bytes::known(4096), Bytes::unbounded(), 40, 0)),
               2, tp::Category::Malformed, tp::Status::AttestationMismatch);
        expect(TestProof::make_observation(
                   100, kSyntheticProc, 23ULL, cj::Membership::Inside, lim,
                   TestProof::make_attestation(kSyntheticJobId, 1, true, kSyntheticProc,
                                               Bytes::known(8192), Bytes::unbounded(), 40, 0)),
               2, tp::Category::Malformed, tp::Status::AttestationMismatch);
        expect(TestProof::make_observation(
                   100, kSyntheticProc, 23ULL, cj::Membership::Inside, lim,
                   TestProof::make_attestation(kSyntheticJobId, 1, true, kSyntheticProc,
                                               Bytes::known(4096), Bytes::known(4096), 40, 0)),
               2, tp::Category::Malformed, tp::Status::AttestationMismatch);
        expect(TestProof::make_observation(
                   100, kSyntheticProc, 23ULL, cj::Membership::Inside, lim,
                   TestProof::make_attestation(kSyntheticJobId, 1, true, kSyntheticProc,
                                               Bytes::known(4096), Bytes::unbounded(), 22, 0)),
               2, tp::Category::Malformed, tp::Status::AttestationMismatch);
        expect(TestProof::make_observation(
                   100, kSyntheticProc, 23ULL, cj::Membership::Inside, lim,
                   TestProof::make_attestation(kSyntheticJobId, 1, true, kSyntheticProc,
                                               Bytes::known(4096), Bytes::unbounded(), 40, -1)),
               2, tp::Category::Malformed, tp::Status::InvalidPeerHold);
        expect(TestProof::make_observation(
                   100, kSyntheticProc, 23ULL, cj::Membership::Inside, lim,
                   TestProof::make_attestation(kSyntheticJobId, 1, true, kSyntheticProc,
                                               Bytes::known(4096), Bytes::unbounded(), 33, INT64_MAX)),
               2, tp::Category::Malformed, tp::Status::PeerCommitOverflow);
    }

    // Admission without prior preflight fails closed.
    {
        tp::Lifecycle skipped;
        const auto v = TestProof::verify_before_admit(skipped, make_valid_obs(200, 4096), 2);
        VERIFY_RANK(!v.ok() && v.category == tp::Category::Lost &&
                    v.status == tp::Status::NotPreflighted && skipped.stage() == tp::Stage::Lost);
    }
}

LiveAdmission grant_observation(Host& host, SessionId sid, const Request& req,
                                tp::Lifecycle& lc, const tp::Observation& obs) {
    Readings source;
    source.machine = [&](const CaptureAsk& ask, LiveMachine* m) {
        return TestProof::capture(lc, obs, ask, static_cast<int>(req.ranks.size()), m).ok();
    };
    auto live = host.admit_live(sid, req, source);
    VERIFY_RANK(live.captured && live.admission.ok && live.ticket.id &&
                lc.stage() == tp::Stage::Captured);
    return live;
}

// Keep a real grant outstanding through each post-grant check.
struct Trial {
    PlatformStub platform;
    Host host{platform};
    SessionId sid = 0;
    ReservationId reserved = 0;

    Trial() {
        VERIFY_RANK(host.start(parse_selector(nullptr), nullptr));
        sid = host.open_session(nullptr);
        VERIFY_RANK(sid);
    }
    LiveAdmission grant(tp::Lifecycle& lc, int count = 2, std::int64_t limit = 4096) {
        auto live = grant_observation(host, sid, job_request(count), lc, make_valid_obs(1020, limit));
        reserved = live.admission.id;
        return live;
    }
    ~Trial() {
        if (reserved) VERIFY_RANK(host.rollback(Caller{sid}, reserved));
        VERIFY_RANK(host.close_session(sid) && host.view()->reservations.empty() && host.stop());
    }
};

void preflight_lifecycle_success(int count, bool with_process_limit) {
    // TP2: 160 ordinary + 9 pins + 18 pageable/misc = 187. TP4: 232 + 20 + 18 = 270.
    const std::int64_t need = count == 2 ? 187 : 270;
    const std::int64_t job_lim = 23 + 13 + 7 + need;
    const std::optional<std::int64_t> proc_lim = with_process_limit
        ? std::optional<std::int64_t>(23 + need)
        : std::nullopt;

    PlatformStub platform;
    Host host{platform};
    std::string why;
    VERIFY_RANK(host.start(parse_selector(nullptr), &why));

    tp::Lifecycle lc;
    std::uint64_t clock = 1000;
    auto next_obs = [&](std::int64_t priv = 23) {
        clock += 10;
        return make_valid_obs(clock, job_lim, proc_lim, priv, 13, 7);
    };

    // 1. Launcher preflight establishes immutable anchor.
    const auto v0 = TestProof::preflight(lc, next_obs(), count);
    VERIFY_RANK(v0.ok() && lc.stage() == tp::Stage::Preflighted && !lc.admitted_intact());
    const auto anchor = lc.anchor();
    VERIFY_RANK(anchor.valid() && anchor.process == kSyntheticProc &&
                anchor.job_id == kSyntheticJobId && anchor.job_limit == job_lim &&
                anchor.rank_count == count &&
                anchor.process_limit == (proc_lim ? Bytes::known(*proc_lim) : Bytes::unbounded()));

    // 2. RankEngine pre-admission check revalidates before device probes.
    VERIFY_RANK(TestProof::verify_before_admit(lc, next_obs(), count).ok());

    // 3. Real Host + Ledger admission from the complete synthetic observation.
    const SessionId sid = host.open_session(&why);
    VERIFY_RANK(sid != 0);
    const Request req = job_request(count);
    const auto live = grant_observation(host, sid, req, lc, next_obs());
    const auto ticket = live.ticket;
    const auto& cap = live.capacity;
    const auto& adm = live.admission;
    const auto& j = cap.threaded_job;
    VERIFY_RANK(j.id == kSyntheticJobId && j.epoch == ticket.epoch && cap.epoch == ticket.epoch &&
                j.taken_ns == clock && cap.machine.taken_ns == clock && j.job_commit == 36 &&
                j.peer_hold == 7 && cap.machine.process_commit == 23 &&
                j.job_limit == Bytes::known(job_lim) && j.process_limit == anchor.process_limit &&
                cap.machine.job_object == Bytes::known(proc_lim.value_or(job_lim)));
    VERIFY_RANK(adm.ok && adm.id != 0);

    // 4. RankEngine post-admission binds ticket, capacity, and fresh post-grant observation.
    VERIFY_RANK(TestProof::accept_admit(lc, ticket, cap, next_obs()).ok());
    VERIFY_RANK(lc.stage() == tp::Stage::Admitted && lc.admitted_intact());
    VERIFY_RANK(lc.anchor().admitted_ticket == ticket);

    // 5. Realize per-rank receipts, reconcile checkpoint bound, release loader scratch, verify setup.
    for (int i = 0; i < count; ++i) {
        const auto& n = req.ranks[static_cast<std::size_t>(i)];
        VERIFY_RANK(host.realize({sid, adm.id, i, Kind::VramCommitted, n.vram_pools, "device"}));
        VERIFY_RANK(host.realize({sid, adm.id, i, Kind::VramPools, n.vram_pools, "ordinary"}));
        VERIFY_RANK(host.realize({sid, adm.id, i, Kind::VramCommitted, n.vram_committed - n.vram_pools, "rank-setup"}));
        VERIFY_RANK(host.realize({sid, adm.id, i, Kind::Pinned, n.pinned, "shared-setup"}));
    }
    VERIFY_RANK(host.reconcile_checkpoint_bound({sid, adm.id, adm.generation, 0, Bytes::known(1), "checkpoint"}));
    VERIFY_RANK(host.release_unused({sid, adm.id, 0, Kind::Pageable, 7, "sweep-finished"}));
    VERIFY_RANK(TestProof::verify_setup(lc, next_obs(23 + need - 8)).ok());
    VERIFY_RANK(lc.admitted_intact());

    // 6. Launcher ready() binds live Reservation::threaded_job_id to the anchored incarnation.
    const auto live_view = host.view();
    VERIFY_RANK(live_view->reservations.size() == 1);
    const auto& res = live_view->reservations.front();
    VERIFY_RANK(res.threaded_job_id == kSyntheticJobId && res.lines.size() == static_cast<std::size_t>(count));
    VERIFY_RANK(TestProof::verify_ready(lc, next_obs(23 + need - 8), res.threaded_job_id).ok());
    VERIFY_RANK(lc.stage() == tp::Stage::Ready && lc.admitted_intact());

    // 7. Close session, unback all realized receipts, verify RankEngine release before retirement.
    VERIFY_RANK(host.close_session(sid));
    for (int i = 0; i < count; ++i) {
        const auto& n = req.ranks[static_cast<std::size_t>(i)];
        VERIFY_RANK(host.unback({sid, adm.id, i, Kind::VramCommitted, n.vram_pools, "device-free"}));
        VERIFY_RANK(host.unback({sid, adm.id, i, Kind::VramPools, n.vram_pools, "ordinary-free"}));
        VERIFY_RANK(host.unback({sid, adm.id, i, Kind::VramCommitted, n.vram_committed - n.vram_pools, "rank-setup-free"}));
        VERIFY_RANK(host.unback({sid, adm.id, i, Kind::Pinned, n.pinned, "shared-setup-free"}));
    }
    VERIFY_RANK(host.unback({sid, adm.id, 0, Kind::Pinned, 1, "checkpoint-free"}));
    VERIFY_RANK(TestProof::verify_engine_release(lc, next_obs(23)).ok());
    VERIFY_RANK(lc.stage() == tp::Stage::EngineReleased && !lc.admitted_intact());
    VERIFY_RANK(host.retire(Caller{sid}, adm.id));

    // 8. Launcher final release verifies intact containment through exit and quiescence.
    VERIFY_RANK(TestProof::verify_final_release(lc, next_obs(23)).ok());
    VERIFY_RANK(lc.stage() == tp::Stage::Released);
    VERIFY_RANK(host.stop());
    const auto end_view = host.view();
    VERIFY_RANK(!host.open_sessions() && !host.abandoned_sessions() && end_view->reservations.empty());

    // 9. Terminal: released lifecycle cannot be reused.
    const auto reuse = TestProof::verify_final_release(lc, next_obs(23));
    VERIFY_RANK(!reuse.ok() && reuse.category == tp::Category::Lost &&
                reuse.status == tp::Status::AlreadyTerminated);
}

void preflight_stale_changed_lost_refusals() {
    auto start_preflighted = [](tp::Lifecycle& lc, int count = 2, std::int64_t limit = 4096) {
        VERIFY_RANK(TestProof::preflight(lc, make_valid_obs(1000, limit), count).ok());
    };
    auto start_admitted = [](tp::Lifecycle& lc, int count = 2, std::int64_t limit = 4096) {
        VERIFY_RANK(TestProof::preflight(lc, make_valid_obs(1000, limit), count).ok());
        VERIFY_RANK(TestProof::verify_before_admit(lc, make_valid_obs(1010, limit), count).ok());
        Trial trial;
        const auto live = trial.grant(lc, count, limit);
        VERIFY_RANK(TestProof::accept_admit(lc, live.ticket, live.capacity, make_valid_obs(1030, limit)).ok());
    };

    // Stale: equal timestamp replay and backward timestamp.
    {
        tp::Lifecycle lc;
        start_preflighted(lc);
        const auto eq = TestProof::verify_before_admit(lc, make_valid_obs(1000, 4096), 2);
        VERIFY_RANK(!eq.ok() && eq.category == tp::Category::Stale &&
                    eq.status == tp::Status::StaleTimestamp && lc.stage() == tp::Stage::Lost);
        // Terminal after stale loss.
        const auto retry = TestProof::verify_before_admit(lc, make_valid_obs(2000, 4096), 2);
        VERIFY_RANK(!retry.ok() && retry.status == tp::Status::AlreadyTerminated);
    }
    {
        tp::Lifecycle lc;
        start_admitted(lc);
        const auto back = TestProof::verify_setup(lc, make_valid_obs(1025, 4096));
        VERIFY_RANK(!back.ok() && back.category == tp::Category::Stale &&
                    back.status == tp::Status::StaleTimestamp &&
                    lc.stage() == tp::Stage::Lost && !lc.admitted_intact());
    }

    // Stale/mismatched capture in accept_admit.
    {
        auto check_cap = [&](auto edit, tp::Category cat, tp::Status st, std::uint64_t after_ns = 1030) {
            tp::Lifecycle lc;
            start_preflighted(lc);
            VERIFY_RANK(TestProof::verify_before_admit(lc, make_valid_obs(1010, 4096), 2).ok());
            Trial trial;
            auto live = trial.grant(lc);
            edit(live.ticket, live.capacity);
            const auto v = TestProof::accept_admit(lc, live.ticket, live.capacity, make_valid_obs(after_ns, 4096));
            VERIFY_RANK(!v.ok() && v.category == cat && v.status == st &&
                        lc.stage() == tp::Stage::Lost && !lc.admitted_intact());
        };
        check_cap([](CaptureTicket& t, Capacity&) { t.id = 0; },
                  tp::Category::Malformed, tp::Status::InvalidTicket);
        check_cap([](CaptureTicket& t, Capacity&) { ++t.id; },
                  tp::Category::Stale, tp::Status::CaptureMismatch);
        check_cap([](CaptureTicket&, Capacity& c) { ++c.threaded_job.job_commit; },
                  tp::Category::Stale, tp::Status::CaptureMismatch);
        check_cap([](CaptureTicket&, Capacity& c) { ++c.threaded_job.peer_hold; },
                  tp::Category::Stale, tp::Status::CaptureMismatch);
        check_cap([](CaptureTicket&, Capacity& c) { ++c.machine.process_commit; },
                  tp::Category::Stale, tp::Status::CaptureMismatch);
        check_cap([](CaptureTicket&, Capacity& c) { ++c.cards.front().vram_free.v; },
                  tp::Category::Stale, tp::Status::CaptureMismatch);
        check_cap([](CaptureTicket&, Capacity& c) { ++c.engine_pinned; },
                  tp::Category::Stale, tp::Status::CaptureMismatch);
        check_cap([](CaptureTicket&, Capacity& c) { ++c.epoch; },
                  tp::Category::Stale, tp::Status::CaptureMismatch);
        check_cap([](CaptureTicket&, Capacity& c) { ++c.threaded_job.epoch; },
                  tp::Category::Stale, tp::Status::CaptureMismatch);
        check_cap([](CaptureTicket&, Capacity& c) { ++c.threaded_job.taken_ns; },
                  tp::Category::Stale, tp::Status::CaptureMismatch);
        check_cap([](CaptureTicket&, Capacity& c) { c.threaded_job.taken_ns = c.machine.taken_ns = 1010; },
                  tp::Category::Stale, tp::Status::StaleTimestamp);
        check_cap([](CaptureTicket&, Capacity&) {},
                  tp::Category::Stale, tp::Status::StaleTimestamp, 1020);
        check_cap([](CaptureTicket&, Capacity& c) { ++c.threaded_job.id; },
                  tp::Category::Changed, tp::Status::JobChanged);
        check_cap([](CaptureTicket&, Capacity& c) { c.threaded_job.job_limit = Bytes::known(8192); },
                  tp::Category::Changed, tp::Status::LimitChanged);
        check_cap([](CaptureTicket&, Capacity& c) { c.machine.job_object = Bytes::known(2048); },
                  tp::Category::Malformed, tp::Status::InvalidCapacity);
        check_cap([](CaptureTicket&, Capacity& c) { c.machine.selected = 4; },
                  tp::Category::Changed, tp::Status::RankCountChanged);
        check_cap([](CaptureTicket&, Capacity& c) { c.pool_backing = PoolBacking::VirtualMemory; },
                  tp::Category::Malformed, tp::Status::InvalidCapacity);
        check_cap([](CaptureTicket&, Capacity& c) { c.threaded_job.scheduler_guarantee = false; },
                  tp::Category::Lost, tp::Status::AttestationLost);
    }

    // Changed: PID, creation FILETIME, job incarnation, limits, rank count, reservation job id.
    {
        tp::Lifecycle lc;
        start_preflighted(lc);
        auto p2 = kSyntheticProc;
        ++p2.pid;
        const auto v = TestProof::verify_before_admit(lc, make_valid_obs(1010, 4096, std::nullopt, 23, 13, 7, kSyntheticJobId, p2), 2);
        VERIFY_RANK(!v.ok() && v.category == tp::Category::Changed &&
                    v.status == tp::Status::ProcessChanged && lc.stage() == tp::Stage::Lost);
    }
    {
        tp::Lifecycle lc;
        start_admitted(lc);
        auto p2 = kSyntheticProc;
        p2.created += std::uint64_t{1} << 32;
        const auto v = TestProof::verify_ready(lc, make_valid_obs(1040, 4096, std::nullopt, 23, 13, 7, kSyntheticJobId, p2), kSyntheticJobId);
        VERIFY_RANK(!v.ok() && v.category == tp::Category::Changed &&
                    v.status == tp::Status::ProcessChanged && lc.stage() == tp::Stage::Lost);
    }
    {
        tp::Lifecycle lc;
        start_preflighted(lc);
        const auto v = TestProof::verify_before_admit(lc, make_valid_obs(1010, 4096, std::nullopt, 23, 13, 7, kSyntheticJobId + 1), 2);
        VERIFY_RANK(!v.ok() && v.category == tp::Category::Changed &&
                    v.status == tp::Status::JobChanged && lc.stage() == tp::Stage::Lost);
    }
    {
        tp::Lifecycle lc;
        start_preflighted(lc);
        const auto v = TestProof::verify_before_admit(lc, make_valid_obs(1010, 8192), 2);
        VERIFY_RANK(!v.ok() && v.category == tp::Category::Changed &&
                    v.status == tp::Status::LimitChanged && lc.stage() == tp::Stage::Lost);
    }
    {
        tp::Lifecycle lc;
        start_preflighted(lc);
        const auto v = TestProof::verify_before_admit(lc, make_valid_obs(1010, 4096, 2048), 2);
        VERIFY_RANK(!v.ok() && v.category == tp::Category::Changed &&
                    v.status == tp::Status::LimitChanged && lc.stage() == tp::Stage::Lost);
    }
    {
        tp::Lifecycle lc;
        start_preflighted(lc, 2);
        const auto v = TestProof::verify_before_admit(lc, make_valid_obs(1010, 4096), 4);
        VERIFY_RANK(!v.ok() && v.category == tp::Category::Changed &&
                    v.status == tp::Status::RankCountChanged && lc.stage() == tp::Stage::Lost);
    }
    {
        tp::Lifecycle lc;
        start_admitted(lc);
        const auto v = TestProof::verify_ready(lc, make_valid_obs(1040, 4096), kSyntheticJobId + 1);
        VERIFY_RANK(!v.ok() && v.category == tp::Category::Changed &&
                    v.status == tp::Status::ReservationJobMismatch && lc.stage() == tp::Stage::Lost);
    }

    // Lost containment / lost attestation before admit, right after grant, at setup, and at release.
    {
        tp::Lifecycle lc;
        start_preflighted(lc);
        const auto out = TestProof::make_observation(1010, kSyntheticProc, 23ULL, cj::Membership::Outside,
                                                     std::nullopt, std::nullopt);
        const auto v = TestProof::verify_before_admit(lc, out, 2);
        VERIFY_RANK(!v.ok() && v.category == tp::Category::Lost &&
                    v.status == tp::Status::ContainmentLost && lc.stage() == tp::Stage::Lost);
    }
    {
        tp::Lifecycle lc;
        start_admitted(lc);
        const auto unk = TestProof::make_observation(1040, kSyntheticProc, 23ULL, cj::Membership::Unknown,
                                                     std::nullopt, std::nullopt);
        const auto v = TestProof::verify_setup(lc, unk);
        VERIFY_RANK(!v.ok() && v.category == tp::Category::Lost &&
                    v.status == tp::Status::ContainmentLost &&
                    lc.stage() == tp::Stage::Lost && !lc.admitted_intact());
    }
    {
        // Loss right after grant blocks release (no false retirement).
        tp::Lifecycle lc;
        start_preflighted(lc);
        VERIFY_RANK(TestProof::verify_before_admit(lc, make_valid_obs(1010, 4096), 2).ok());
        Trial trial;
        const auto live = trial.grant(lc);
        const auto unattested = TestProof::make_observation(
            1030, kSyntheticProc, 23ULL, cj::Membership::Inside,
            cj::Limits{JOB_OBJECT_LIMIT_JOB_MEMORY, 0, 4096}, std::nullopt);
        const auto post = TestProof::accept_admit(lc, live.ticket, live.capacity, unattested);
        VERIFY_RANK(!post.ok() && post.category == tp::Category::Lost &&
                    post.status == tp::Status::AttestationLost && lc.stage() == tp::Stage::Lost);
        const auto rel = TestProof::verify_engine_release(lc, make_valid_obs(1040, 4096));
        VERIFY_RANK(!rel.ok() && rel.status == tp::Status::AlreadyTerminated);
    }
    {
        // Loss at engine release prevents final release (no false retirement).
        tp::Lifecycle lc;
        start_admitted(lc);
        VERIFY_RANK(TestProof::verify_ready(lc, make_valid_obs(1040, 4096), kSyntheticJobId).ok());
        const auto dropped_guarantee = TestProof::make_observation(
            1050, kSyntheticProc, 23ULL, cj::Membership::Inside,
            cj::Limits{JOB_OBJECT_LIMIT_JOB_MEMORY, 0, 4096},
            TestProof::make_attestation(kSyntheticJobId, 1, false, kSyntheticProc,
                                        Bytes::known(4096), Bytes::unbounded(), 40, 0));
        const auto er = TestProof::verify_engine_release(lc, dropped_guarantee);
        VERIFY_RANK(!er.ok() && er.category == tp::Category::Lost &&
                    er.status == tp::Status::AttestationLost && lc.stage() == tp::Stage::Lost);
        const auto fr = TestProof::verify_final_release(lc, make_valid_obs(1060, 4096));
        VERIFY_RANK(!fr.ok() && fr.status == tp::Status::AlreadyTerminated);
    }
    {
        // Out-of-order stage transitions fail closed.
        tp::Lifecycle lc;
        start_preflighted(lc);
        const auto skip = TestProof::verify_ready(lc, make_valid_obs(1010, 4096), kSyntheticJobId);
        VERIFY_RANK(!skip.ok() && skip.category == tp::Category::Lost &&
                    skip.status == tp::Status::WrongStage && lc.stage() == tp::Stage::Lost);
    }
    {
        tp::Lifecycle lc;
        start_admitted(lc);
        VERIFY_RANK(TestProof::verify_ready(lc, make_valid_obs(1040, 4096), kSyntheticJobId).ok());
        const auto skip = TestProof::verify_final_release(lc, make_valid_obs(1050, 4096));
        VERIFY_RANK(!skip.ok() && skip.category == tp::Category::Lost &&
                    skip.status == tp::Status::WrongStage && lc.stage() == tp::Stage::Lost);
    }
}

void sealed_rank_session(int count) {
    Fixture f(count);
    auto req = job_request(count);
    for (std::size_t i = 0; i < req.ranks.size(); ++i)
        req.ranks[i].card = f.request.ranks[i].card;
    tp::Lifecycle lc;
    VERIFY_RANK(TestProof::preflight(lc, make_valid_obs(1000, 4096), count).ok());
    VERIFY_RANK(TestProof::verify_before_admit(lc, make_valid_obs(1010, 4096), count).ok());
    f.source.machine = [&](const CaptureAsk& ask, LiveMachine* m) {
        return TestProof::capture(lc, make_valid_obs(1020, 4096), ask, count, m).ok();
    };
    const auto result = f.owner.open(req, f.devices, f.source);
    const auto& live = result.live;
    VERIFY_RANK(live.captured && live.admission.ok && result.grant.id() == live.admission.id);
    VERIFY_RANK(TestProof::accept_admit(lc, live.ticket, live.capacity, make_valid_obs(1030, 4096)).ok());
    VERIFY_RANK(f.owner.rollback(result.grant, settled(result.grant), true) == Session::Rollback::Released);
    f.empty();
}

void capture_refusals() {
    const auto begin = [](tp::Lifecycle& lc) {
        VERIFY_RANK(TestProof::preflight(lc, make_valid_obs(1000, 4096), 2).ok());
        VERIFY_RANK(TestProof::verify_before_admit(lc, make_valid_obs(1010, 4096), 2).ok());
    };
    const auto refuse = [&](auto read) {
        Trial trial;
        tp::Lifecycle lc;
        begin(lc);
        Readings source;
        source.machine = [&](const CaptureAsk& ask, LiveMachine* m) {
            return read(lc, ask, m);
        };
        const auto live = trial.host.admit_live(trial.sid, job_request(2), source);
        VERIFY_RANK(!live.admission.ok && !live.admission.id && !live.captured &&
                    live.reading == "machine" && trial.host.view()->reservations.empty());
        VERIFY_RANK(!TestProof::accept_admit(lc, live.ticket, live.capacity, make_valid_obs(1030, 4096)));
    };
    auto bad_obs = [&](const tp::Observation& obs, tp::Status expected) {
        refuse([&](tp::Lifecycle& lc, const CaptureAsk& ask, LiveMachine* m) {
            const auto v = TestProof::capture(lc, obs, ask, 2, m);
            VERIFY_RANK(v.status == expected && lc.stage() == tp::Stage::Lost && !m->threaded);
            return v.ok();
        });
    };
    bad_obs(make_valid_obs(1010, 4096), tp::Status::StaleTimestamp);
    bad_obs(make_valid_obs(1020, 4097), tp::Status::LimitChanged);
    bad_obs(make_valid_obs(1020, 4096, 8192), tp::Status::LimitChanged); // same effective minimum
    bad_obs(make_valid_obs(1020, 4096, std::nullopt, 23, -1), tp::Status::AttestationMismatch);
    bad_obs(make_valid_obs(1020, 4096, std::nullopt, 23, 13, 7, kSyntheticJobId + 1), tp::Status::JobChanged);
    for (bool pid : {true, false}) {
        auto p = kSyntheticProc;
        if (pid) ++p.pid;
        else p.created ^= std::uint64_t{1} << 40;
        bad_obs(make_valid_obs(1020, 4096, std::nullopt, 23, 13, 7, kSyntheticJobId, p),
                tp::Status::ProcessChanged);
    }
    bad_obs(TestProof::make_observation(1020, kSyntheticProc, 23ULL, cj::Membership::Inside,
             cj::Limits{JOB_OBJECT_LIMIT_JOB_MEMORY, 0, 4096}, std::nullopt), tp::Status::AttestationLost);

    for (bool id : {true, false}) {
        refuse([&](tp::Lifecycle& lc, CaptureAsk ask, LiveMachine* m) {
            if (id) ++ask.ticket.id;
            else ++ask.ticket.epoch;
            const auto v = TestProof::capture(lc, make_valid_obs(1020, 4096), ask, 2, m);
            VERIFY_RANK(v.status == tp::Status::InvalidTicket);
            return v.ok();
        });
    }
    for (bool wrong_scope : {true, false}) {
        refuse([&](tp::Lifecycle& lc, const CaptureAsk& ask, LiveMachine* m) {
            auto sampled = ask;
            if (wrong_scope) sampled.threaded.reset();
            else ++sampled.ticket.id;
            const auto v = TestProof::capture(lc, make_valid_obs(1020, 4096), ask, 2, m, &sampled);
            VERIFY_RANK(v.status == tp::Status::CaptureMismatch);
            return v.ok();
        });
    }
    const auto edit = [&](auto change) {
        refuse([&](tp::Lifecycle& lc, const CaptureAsk& ask, LiveMachine* m) {
            VERIFY_RANK(TestProof::capture(lc, make_valid_obs(1020, 4096), ask, 2, m).ok());
            change(*m);
            return true;
        });
    };
    edit([](LiveMachine& m) { m.threaded.reset(); });
    edit([](LiveMachine& m) { ++m.machine.taken_ns; });
    edit([](LiveMachine& m) { ++m.machine.process_commit; });
    edit([](LiveMachine& m) { ++m.machine.job_object.v; });
    edit([](LiveMachine& m) { ++m.machine.commit_avail.v; });
    edit([](LiveMachine& m) { --m.machine.ram_avail.v; });
    edit([](LiveMachine& m) { --m.machine.visible; });
    edit([](LiveMachine& m) { m.pool_backing = PoolBacking::Unknown; });
    refuse([](tp::Lifecycle& lc, const CaptureAsk& ask, LiveMachine* m) {
        VERIFY_RANK(TestProof::capture(lc, make_valid_obs(1020, 4096), ask, 2, m).ok());
        LiveMachine duplicate;
        VERIFY_RANK(!TestProof::capture(lc, make_valid_obs(1021, 4096), ask, 2, &duplicate));
        return true; // the first seal was revoked before the host could consume it
    });

    // A complete, correctly sealed capture is insufficient when the ledger
    // declines the actual request. TP2 needs 230 bytes with these peers.
    {
        Trial short_job;
        tp::Lifecycle proof;
        VERIFY_RANK(TestProof::preflight(proof, make_valid_obs(1000, 229), 2).ok());
        VERIFY_RANK(TestProof::verify_before_admit(proof, make_valid_obs(1010, 229), 2).ok());
        Readings small;
        small.machine = [&](const CaptureAsk& ask, LiveMachine* m) {
            return TestProof::capture(proof, make_valid_obs(1020, 229), ask, 2, m).ok();
        };
        const auto denied = short_job.host.admit_live(short_job.sid, job_request(2), small);
        VERIFY_RANK(denied.captured && !denied.admission.ok && denied.admission.code == "job-object" &&
                    denied.capacity.threaded_job.id == kSyntheticJobId);
        const auto post = TestProof::accept_admit(proof, denied.ticket, denied.capacity, make_valid_obs(1030, 229));
        VERIFY_RANK(post.status == tp::Status::CaptureMismatch && proof.stage() == tp::Stage::Lost);
    }

    // Even identical first ticket and epoch in another Host cannot replay a
    // successful receipt. An ordinary request also rejects stray W5 evidence.
    Trial first;
    tp::Lifecycle lc;
    begin(lc);
    LiveMachine saved;
    Readings source;
    source.machine = [&](const CaptureAsk& ask, LiveMachine* m) {
        VERIFY_RANK(TestProof::capture(lc, make_valid_obs(1020, 4096), ask, 2, m).ok());
        saved = *m;
        return true;
    };
    auto req = job_request(2);
    const auto live = first.host.admit_live(first.sid, req, source);
    VERIFY_RANK(live.admission.ok);
    first.reserved = live.admission.id;
    for (bool threaded : {true, false}) {
        Trial second;
        req.private_threaded_commit = threaded;
        source.machine = [&](const CaptureAsk& ask, LiveMachine* m) {
            VERIFY_RANK(ask.ticket == saved.ticket);
            *m = saved;
            return true;
        };
        const auto replay = second.host.admit_live(second.sid, req, source);
        VERIFY_RANK(!replay.captured && !replay.admission.ok && second.host.view()->reservations.empty());
    }
    VERIFY_RANK(TestProof::accept_admit(lc, live.ticket, live.capacity, make_valid_obs(1030, 4096)).ok());
    VERIFY_RANK(!TestProof::accept_admit(lc, live.ticket, live.capacity, make_valid_obs(1040, 4096)));
}

void production_preflight_is_fail_closed() {
    for (int ranks : {2, 4}) {
        tp::Lifecycle lc;
        const auto v = lc.preflight_live(ranks);
        VERIFY_RANK(!v.ok());
        VERIFY_RANK(lc.stage() == tp::Stage::Refused && !lc.admitted_intact());
        VERIFY_RANK(v.category == tp::Category::Absence ||
                    v.category == tp::Category::Unverified ||
                    v.category == tp::Category::Unsupported);
        VERIFY_RANK(v.detail && *v.detail && *tp::status_code(v.status));
    }
}
}  // namespace
#endif

#include "rad_test.h"
TEST(threaded_job_commitment) {
    job_edges(2);
    job_edges(4);
    job_receipts(false);
    job_receipts(true);
    job_refusals();
    job_overlap();
    job_live_gate();
}
#if defined(_WIN32)
TEST(threaded_broker_device_properties_restore_and_order) {
    using validation::Reading;
    struct Fake {
        int now = 0, selections = 0;
        bool bad_read = false, bad_restore = false, drift = false;
        bool select(int d) { ++selections; now = d; return d || !bad_restore; }
        bool current(int d) const { return now == d; }
        bool memory(size_t& room, size_t& total) {
            room = 30 + now;
            total = 64;
            if (drift) now = 0;
            return !bad_read;
        }
    };
    for (int n : {2, 4}) {
        std::vector<std::string> order{"0000:03:00.0","0000:09:00.0","0000:06:00.0","0000:20:00.0"};
        order.resize(n);
        Fake api;
        size_t room = 0, total = 0;
        for (int d = 0; d < n; ++d) {
            CHECK(validation::read_rank(api, order, n, d, 0, order[d].c_str(), room, total) == Reading::Ok);
            CHECK(room == static_cast<size_t>(30 + d) && total == 64 && api.now == 0);
        }
        CHECK(api.selections == 2 * (n - 1));
        const auto read = [&] { return validation::read_rank(api, order, n, 1, 0, order[1].c_str(), room, total); };
        room = total = 0;
        CHECK(validation::read_rank(api, order, n, 1, 0, order[0].c_str(), room, total) == Reading::Refused);
        CHECK(validation::read_rank(api, order, 1, 0, 0, order[0].c_str(), room, total) == Reading::Refused);
        api.bad_read = true;
        CHECK(read() == Reading::Refused && api.now == 0);
        api.bad_read = false;
        api.drift = true;
        CHECK(read() == Reading::Refused && api.now == 0);
        api.bad_restore = true;
        CHECK(read() == Reading::RestoreFailed);
        CHECK(!room && !total);
    }
}

TEST(threaded_broker_rejects_replayed_or_mismatched_readings) {
    using Record = std::array<std::uint64_t, 8>;
    const Record reply{0x3157505435444552ULL, 2, 1234, 55, (1ULL << 40) + 3, GiB, 2, 4096};
    const auto valid = [&](const Record& value) {
        return threaded_broker::valid_reply(value, 2, 55, reply[4], GiB, 2, 1234);
    };
    VERIFY_RANK(valid(reply));
    for (size_t i = 0; i < 8; ++i) {
        auto copy = reply;
        copy[i] = 0;
        VERIFY_RANK(!valid(copy));
        copy[i] = i == 7 ? GiB + 1 : reply[i] + 1;
        VERIFY_RANK(!valid(copy));
    }
    VERIFY_RANK(!threaded_broker::valid_reply(reply, 3, 55, reply[4], GiB, 2, 1234));
    VERIFY_RANK(!threaded_broker::valid_reply(reply, 2, 55, 3, GiB, 2, 1234));
    VERIFY_RANK(!threaded_broker::valid_reply(reply, 2, 55, reply[4], GiB, 4, 1234));
}

TEST(threaded_evidence_preflight_and_lifecycle) {
    preflight_distinct_refusal_reasons();
    preflight_lifecycle_success(2, false);
    preflight_lifecycle_success(2, true);
    preflight_lifecycle_success(4, false);
    preflight_lifecycle_success(4, true);
    preflight_stale_changed_lost_refusals();
    sealed_rank_session(2);
    sealed_rank_session(4);
    capture_refusals();
    production_preflight_is_fail_closed();
}
#endif
TEST(threaded_batch_room_rounds_per_device_allocation) {
    using brl::brt::thread_budget::batch_room;
    constexpr std::int64_t mib = 1LL << 20;
    constexpr std::array<std::int64_t, 5> media{573952, 5242880, 19393920, 262080, 7288};
    constexpr auto total = media[0] + media[1] + media[2] + media[3] + media[4];
    CHECK(batch_room(media, total) == 32 * mib);
    CHECK(batch_room({total, 0, 0, 0, 0}, total) == 26 * mib);
    CHECK(batch_room({2 * mib, 0, 0, 0, 0}, 2 * mib) == 2 * mib);
    CHECK(!batch_room(media, total - 1));
    CHECK(!batch_room({1, 0, 1, 1, 1}, 4));
    CHECK(!batch_room({1, 1, 1, 1, -1}, 3));
    CHECK(!batch_room({INT64_MAX, 0, 0, 0, 0}, INT64_MAX));
    CHECK(!batch_room({INT64_MAX - 3 * mib, mib, mib, mib, mib}, INT64_MAX));
}

TEST(threaded_engine_owner_and_bounds) {
    engine_bounds();
    engine_owner(2);
    engine_owner(4);
}
TEST(threaded_rank_session_lifecycle) {
    refuse_bad_inputs();
    capture_and_provision();
    lifecycle(2);
    lifecycle(4);
    zero_line_and_foreign_grant();
    partial_start();
    sections();
    stale_capture_and_loan();
    stop_and_destruct();
}

RAD_TEST_MAIN()
