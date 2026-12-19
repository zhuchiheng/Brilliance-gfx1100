/* brt_host_test.cpp -- the BRT process host (win/brt/brt.h), with no GPU.
 *
 * fake_*     the host's lifecycle against a recording fake platform: start order, failed-start
 *            unwind in reverse, idempotent stop, sessions, the selector. No process state.
 * process_*  the real process entry, each case in its own ctest process (win/tests/CMakeLists.txt
 *            selects one case per entry and sets its environment): the selector is resolved
 *            before the first device access, a late bootstrap is refused, a candidate request is
 *            refused at entry and at the device gate, and a second host in one process is refused.
 *            The device is reached only through dev_host_only, so HIP is never asked.
 */
#include "brt/device_binding.h"
#include "rad_test.h"
#include "brt/brt.h"
#include "brt/card_stall.h"
#include "brt/runtime.h"
#include "device/device.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <windows.h>

namespace {
namespace brt = brl::brt;

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

/* Records every platform call; fails the step named in fail_at. */
struct FakePlatform final : brt::Platform {
    std::vector<std::string> log;
    std::string fail_at;
    bool claim_instance(std::string* why) override {
        log.push_back("claim");
        if (fail_at == "claim") { *why = "fake claim refused"; return false; }
        return true;
    }
    void release_instance() override { log.push_back("release"); }
    bool freeze_process(const brt::Selection& sel, std::string* why) override {
        log.push_back(std::string("freeze:") + brt::impl_name(sel.impl));
        if (fail_at == "freeze") { *why = "fake freeze refused"; return false; }
        return true;
    }
    void thaw_process() override { log.push_back("thaw"); }
};

using Log = std::vector<std::string>;

TEST(fake_selector_default_explicit_candidate_and_unknown) {
    const brt::Selection d = brt::parse_selector(nullptr);
    CHECK(d.impl == brt::Impl::Brilliance);
    CHECK_EQ(d.source, std::string("default"));
    CHECK(d.error.empty());
    CHECK(brt::parse_selector("").impl == brt::Impl::Brilliance);
    std::string why;
    CHECK(brt::implemented(brt::Impl::Brilliance, &why));
    CHECK(!brt::implemented(static_cast<brt::Impl>(1), &why));
    for (const char* v : {"reference", "candidate", "Reference", "CANDIDATE", "hip", "1", " reference"}) {
        const auto u = brt::parse_selector(v);
        CHECK(has(u.error, "is retired"));
    }
    const std::string longv(500, 'x');
    CHECK(brt::parse_selector(longv.c_str()).error.size() < 300);   /* echo is bounded */
}

TEST(fake_start_runs_steps_in_order_and_stop_undoes_them_in_reverse) {
    FakePlatform p;
    brt::Host h(p);
    CHECK(h.state() == brt::State::Unstarted);
    std::string why;
    REQUIRE(h.start(brt::parse_selector(nullptr), &why));
    CHECK(h.state() == brt::State::Running);
    CHECK(h.selection().impl == brt::Impl::Brilliance);
    CHECK(p.log == (Log{"claim", "freeze:brt"}));
    CHECK(h.stop());
    CHECK(h.state() == brt::State::Quiesced);
    CHECK(p.log == (Log{"claim", "freeze:brt", "thaw", "release"}));
}

TEST(fake_failed_claim_takes_nothing_and_fails) {
    FakePlatform p;
    p.fail_at = "claim";
    brt::Host h(p);
    std::string why;
    CHECK(!h.start(brt::parse_selector(nullptr), &why));
    CHECK_EQ(why, std::string("fake claim refused"));
    CHECK(h.state() == brt::State::Failed);
    CHECK(p.log == (Log{"claim"}));   /* nothing taken, nothing undone */
    CHECK(h.stop());
    CHECK(p.log == (Log{"claim"}));
}

TEST(fake_failed_freeze_releases_only_the_claim) {
    FakePlatform p;
    p.fail_at = "freeze";
    brt::Host h(p);
    std::string why;
    CHECK(!h.start(brt::parse_selector(nullptr), &why));
    CHECK_EQ(why, std::string("fake freeze refused"));
    CHECK(h.state() == brt::State::Failed);
    CHECK(p.log == (Log{"claim", "freeze:brt", "release"}));
    CHECK_EQ(h.open_session(&why), brt::SessionId{0});
    CHECK(h.stop());
    CHECK(h.stop());
    CHECK(p.log == (Log{"claim", "freeze:brt", "release"}));
}

TEST(fake_candidate_and_invalid_selection_are_refused_before_any_step) {
    for (const char* v : {"candidate", "bogus"}) {
        FakePlatform p;
        brt::Host h(p);
        std::string why;
        CHECK(!h.start(brt::parse_selector(v), &why));
        CHECK(!why.empty());
        CHECK(h.state() == brt::State::Failed);
        CHECK(p.log.empty());
    }
}

TEST(fake_second_start_is_refused_and_changes_nothing) {
    FakePlatform p;
    brt::Host h(p);
    std::string why;
    REQUIRE(h.start(brt::parse_selector(nullptr), &why));
    CHECK(!h.start(brt::parse_selector(nullptr), &why));
    CHECK(has(why, "starts once"));
    CHECK(h.state() == brt::State::Running);
    CHECK(p.log == (Log{"claim", "freeze:brt"}));
}

TEST(fake_sessions_open_close_and_stop_with_sessions_open) {
    FakePlatform p;
    brt::Host h(p);
    std::string why;
    CHECK_EQ(h.open_session(&why), brt::SessionId{0});   /* not started */
    CHECK(has(why, "unstarted"));
    REQUIRE(h.start(brt::parse_selector(nullptr), &why));
    const brt::SessionId a = h.open_session(&why), b = h.open_session(&why);
    CHECK(a != 0 && b != 0 && a != b);
    CHECK_EQ(h.open_sessions(), std::size_t{2});
    CHECK(h.close_session(a, &why));
    CHECK(!h.close_session(a, &why));   /* a second close is reported, not fatal */
    CHECK(has(why, "is not open"));
    const brt::SessionId c = h.open_session(&why);
    CHECK(c != a && c != b);   /* ids are not reused */
    std::size_t abandoned = 99;
    CHECK(h.stop(&abandoned));
    /* b and c were open but held and borrowed nothing: the stop closes them, and abandons none. */
    CHECK_EQ(abandoned, std::size_t{0});
    CHECK_EQ(h.abandoned_sessions(), std::size_t{0});
    CHECK_EQ(h.open_sessions(), std::size_t{0});
    CHECK_EQ(h.open_session(&why), brt::SessionId{0});
    CHECK(has(why, "quiesced"));
    CHECK(!h.close_session(b, &why));
    CHECK(h.stop(&abandoned));   /* repeated */
    CHECK_EQ(abandoned, std::size_t{0});
    CHECK(p.log == (Log{"claim", "freeze:brt", "thaw", "release"}));
}

TEST(fake_stop_before_start_is_final) {
    FakePlatform p;
    brt::Host h(p);
    CHECK(h.stop());
    CHECK(h.state() == brt::State::Quiesced);
    std::string why;
    CHECK(!h.start(brt::parse_selector(nullptr), &why));
    CHECK(p.log.empty());
}

TEST(fake_destructor_stops) {
    FakePlatform p;
    {
        brt::Host h(p);
        std::string why;
        REQUIRE(h.start(brt::parse_selector(nullptr), &why));
    }
    CHECK(p.log == (Log{"claim", "freeze:brt", "thaw", "release"}));
}

/* ------------------------------------------------------------------ the real process entry */

std::wstring instance_name() {
    return L"Local\\brl-brt-host-" + std::to_wstring(GetCurrentProcessId());
}

/* Whether the host's per-process registration exists, without taking it. */
bool instance_registered() {
    HANDLE h = OpenEventW(SYNCHRONIZE, FALSE, instance_name().c_str());
    if (!h) return false;
    CloseHandle(h);
    return true;
}

const char* selector_env() {
    const char* v = std::getenv(brt::kSelectorEnv);
    return v ? v : "";
}

std::atomic<int> g_process_stop_hook_runs{0};
std::atomic<int> g_process_stop_hook_saw_quiesced{0};

void process_stop_test_hook() {
    g_process_stop_hook_runs.fetch_add(1);
    if (auto* h = brt::process_host(); h && h->state() == brt::State::Quiesced)
        g_process_stop_hook_saw_quiesced.fetch_add(1);
}

/* ctest entry brt_host_process_order: no selector in the environment. */
TEST(process_bootstrap_precedes_first_device_access) {
    REQUIRE(!*selector_env());
    CHECK(brt::process_host() == nullptr);
    CHECK(!brt::device_reached());
    CHECK(!brt::runtime_detail::process_stop_requested());
    std::string why;
    REQUIRE(brt::process_bootstrap("brt_host_test", &why));
    CHECK(!brt::device_reached());   /* bootstrap itself never reaches the device */
    REQUIRE(brt::process_host() != nullptr);
    CHECK(brt::process_host()->state() == brt::State::Running);
    CHECK(brt::process_host()->selection().impl == brt::Impl::Brilliance);
    CHECK(instance_registered());
    {
        brt::EngineSession first, second;
        REQUIRE(first.open(1));
        CHECK(first.open(1));
        CHECK(!first.open(2));
        REQUIRE(second.open(2));
        CHECK(brt::process_host()->open_sessions() == 2);
        CHECK(!brt::bound_device());
    }
    CHECK(brt::process_host()->open_sessions() == 0);
    /* The device, host backend only: HIP is never asked. */
    rad::dev_host_only();
    CHECK(rad::device_is_host());
    CHECK(brt::device_reached());
    CHECK(brt::process_host()->state() == brt::State::Running);
    /* One host per process: a repeated bootstrap is refused and leaves the host running. */
    CHECK(!brt::process_bootstrap("brt_host_test", &why));
    CHECK(has(why, "already started"));
    CHECK(brt::process_host()->state() == brt::State::Running);
    const brt::SessionId s = brt::process_host()->open_session(&why);
    CHECK(s != 0);
    /* Early process_stop hook runs once after Host::stop() and rejects late registrations. */
    CHECK(brt::runtime_detail::register_process_stop(&process_stop_test_hook));
    CHECK(brt::runtime_detail::register_process_stop(&process_stop_test_hook));  /* deduplicated */
    brt::process_stop();
    brt::process_stop();   /* idempotent */
    CHECK(brt::runtime_detail::process_stop_requested());
    CHECK(!brt::runtime_detail::register_process_stop(&process_stop_test_hook));
    CHECK_EQ(g_process_stop_hook_runs.load(), 1);
    CHECK_EQ(g_process_stop_hook_saw_quiesced.load(), 1);
    CHECK(brt::process_host()->state() == brt::State::Quiesced);
    CHECK(!instance_registered());
    brt::EngineSession late;
    CHECK(!late.open(3));
}

/* ctest entry brt_host_process_late: the device is reached first; the bootstrap must refuse. */
TEST(process_device_first_refuses_late_bootstrap) {
    REQUIRE(!*selector_env());
    rad::dev_host_only();
    CHECK(rad::device_is_host());   /* no bootstrap: the gate resolves the reference and passes */
    CHECK(brt::device_reached());
    std::string why;
    CHECK(!brt::process_bootstrap("brt_host_test", &why));
    CHECK(has(why, "too late") && has(why, "restart the process"));
    REQUIRE(brt::process_host() != nullptr);
    CHECK(brt::process_host()->state() == brt::State::Failed);
    CHECK(!instance_registered());   /* the claim taken before the refusal was released */
    brt::process_stop();
    CHECK(brt::process_host()->state() == brt::State::Failed);
}

/* ctest entries brt_host_process_candidate (candidate) and brt_host_process_unknown (bogus). */
TEST(process_bootstrap_refuses_selector) {
    const std::string v = selector_env();
    REQUIRE(v == "candidate" || v == "bogus");
    std::string why;
    CHECK(!brt::process_bootstrap("brt_host_test", &why));
    CHECK(has(why, "brt_host_test: "));
    CHECK(has(why, "is retired"));
    CHECK(!brt::device_reached());   /* refused before the device */
    CHECK(!instance_registered());
    CHECK(brt::process_host()->state() == brt::State::Failed);
    brt::process_stop();
}

/* ctest entry brt_host_process_gate (candidate): no bootstrap, so the device gate must end the
 * process with exit 2 and its reason before any backend is selected. The entry passes on that
 * reason (PASS_REGULAR_EXPRESSION) and fails on the line below. */
TEST(process_gate_refuses_candidate_without_bootstrap) {
    REQUIRE(std::string(selector_env()) == "candidate");
    rad::dev_host_only();
    (void)rad::device_is_host();
    std::fputs("BRT GATE DID NOT STOP THE PROCESS\n", stdout);
    CHECK(false);
}

/* ctest entry brt_host_process_duplicate: another copy of the host already registered in this
 * process (stood in for by the test taking the name first) makes the bootstrap refuse. */
TEST(process_second_host_in_one_process_is_refused) {
    REQUIRE(!*selector_env());
    HANDLE other = CreateEventW(nullptr, TRUE, FALSE, instance_name().c_str());
    REQUIRE(other != nullptr);
    std::string why;
    CHECK(!brt::process_bootstrap("brt_host_test", &why));
    CHECK(has(why, "second runtime host"));
    CHECK(brt::process_host()->state() == brt::State::Failed);
    CHECK(!brt::device_reached());
    CloseHandle(other);
}

/* ------------------------------------------------------------------ grants (W2 N5, N8)
 *
 * fake_snapshot_*  what a caller of the host can grant with (run by the brt_host_fake entry): only
 * admit_live, on a capture the host takes and stamps itself. The grant on a caller's Capacity is
 * private (brt.h, reserve_on_snapshot), reached by win/tests through HostTestAccess
 * (brt_test_access.h, not included here), so the checks below see the host as production code
 * does. A plan on a caller's Capacity grants nothing, and one stamped ahead of the ledger is
 * refused. */

/* Each concept asks whether a caller outside Host (here, as in production) can make the call. A
 * requires-expression checks access, so a private member does not satisfy it. */
template <class H>
concept GrantsOnCallersCapacity = requires(H& h, brt::SessionId id, const brt::Request& r, const brt::Capacity& c) {
    h.reserve(id, r, c);
};
template <class H>
concept NamesSnapshotGrant = requires(H& h, brt::SessionId id, const brt::Request& r, const brt::Capacity& c) {
    h.reserve_on_snapshot(id, r, c);
};
template <class H>
concept AdmitsLive = requires(H& h, brt::SessionId id, const brt::Request& r, brt::LiveSource& s) {
    h.admit_live(id, r, s);
};
template <class H>
concept PlansOnCallersCapacity =
    requires(const H& h, brt::SessionId id, const brt::Request& r, const brt::Capacity& c) { h.plan(id, r, c); };
static_assert(!GrantsOnCallersCapacity<brt::Host>, "Host must offer no public grant on a caller's Capacity");
static_assert(!NamesSnapshotGrant<brt::Host>, "the snapshot grant is reached only through HostTestAccess");
static_assert(AdmitsLive<brt::Host>, "admit_live is the host's grant");
static_assert(PlansOnCallersCapacity<brt::Host>, "a plan on a caller's Capacity stays public: it grants nothing");

constexpr std::int64_t kGiB = std::int64_t{1} << 30;

/* One card, 34 GiB of shared budget (a 31 GiB pin room after the margin and staging), 100 GiB
 * Available, commit and job object unbounded. */
rad::hb::Snapshot one_card_machine() {
    rad::hb::Snapshot m;
    m.visible = m.selected = 1;
    m.shared_budget = rad::hb::Bytes::known(34 * kGiB);
    m.ram_total = rad::hb::Bytes::known(128 * kGiB);
    m.ram_avail = rad::hb::Bytes::known(100 * kGiB);
    m.commit_avail = rad::hb::Bytes::unbounded();
    m.job_object = rad::hb::Bytes::unbounded();
    return m;
}

brt::Capacity one_card_capacity(std::uint64_t epoch) {
    brt::Capacity c;
    c.machine = one_card_machine();
    c.cards = {{3, rad::hb::Bytes::known(31 * kGiB)}};
    c.epoch = epoch;
    return c;
}

/* Reads the machine above now, stamped with the capture it is asked for: no pins, no job, card 3. */
struct OneCardSource final : brt::LiveSource {
    int reads = 0;
    bool read_machine(const brt::CaptureAsk& a, brt::LiveMachine* out, std::string*) override {
        ++reads;
        out->ticket = a.ticket;
        out->machine = one_card_machine();
        return true;
    }
    bool read_pins(const brt::CaptureAsk& a, brt::LivePins* out, std::string*) override {
        ++reads;
        out->ticket = a.ticket;
        out->engine = rad::hb::Bytes::known(0);
        out->lib = rad::hb::Bytes::known(0);
        return true;
    }
    bool read_job_room(const brt::CaptureAsk& a, brt::LiveJobRoom* out, std::string*) override {
        ++reads;
        out->ticket = a.ticket;
        out->room = rad::hb::Bytes::unbounded();
        return true;
    }
    bool read_cards(const brt::CaptureAsk& a, brt::LiveCards* out, std::string*) override {
        ++reads;
        out->ticket = a.ticket;
        for (int card : a.cards) out->cards.push_back({card, rad::hb::Bytes::known(31 * kGiB)});
        return true;
    }
};

TEST(fake_snapshot_host_grants_only_on_a_capture_it_takes_itself) {
    FakePlatform p;
    brt::Host h(p);
    std::string why;
    REQUIRE(h.start(brt::parse_selector(nullptr), &why));
    const brt::SessionId a = h.open_session(&why);
    brt::Request req;
    req.what = "pool";
    brt::RankNeed n;
    n.card = 3;
    n.pinned = 1 * kGiB;
    n.vram_committed = 1 * kGiB;
    req.ranks.push_back(n);
    /* A caller's Capacity is decided on and never granted. */
    const brt::Admission planned = h.plan(a, req, one_card_capacity(h.live_epoch()));
    CHECK(planned.ok && planned.id == 0);
    CHECK(h.view()->reservations.empty());
    /* One stamped ahead of the ledger was not read from it: refused, not taken as the freshest. */
    const auto before = h.view();
    const brt::Admission ahead = h.plan(a, req, one_card_capacity(h.live_epoch() + 1));
    CHECK(!ahead.ok && ahead.code == "invalid" && ahead.id == 0);
    CHECK(has(ahead.text, "ahead of this ledger's"));
    CHECK_EQ(h.view()->generation, before->generation);
    /* The grant: one capture the host takes and stamps itself. */
    OneCardSource src;
    const brt::LiveAdmission live = h.admit_live(a, req, src);
    CHECK(live.captured && live.admission.ok && live.admission.id != 0);
    CHECK_EQ(live.capacity.epoch, before->epoch);
    CHECK_EQ(src.reads, 4);   /* machine, pins, job room and the one card asked */
    CHECK_EQ(h.view()->reservations.size(), std::size_t{1});
    CHECK(h.stop());
}

TEST(fake_stop_hooks_run_lifo_idempotently_and_reject_after_stop) {
    brt::runtime_detail::StopHooks hooks;
    CHECK(!hooks.stopped());
    CHECK(!hooks.add(static_cast<brt::runtime_detail::StopHooks::PlainFn>(nullptr)));
    CHECK(!hooks.add(static_cast<brt::runtime_detail::StopHooks::CtxFn>(nullptr), nullptr));

    struct State {
        brt::runtime_detail::StopHooks* hooks = nullptr;
        std::vector<int> order;
        bool nested_add_rejected = false;
        bool nested_stop_returned = false;
    } st;
    st.hooks = &hooks;

    auto first = [](void* p) { static_cast<State*>(p)->order.push_back(1); };
    auto second = [](void* p) {
        auto* s = static_cast<State*>(p);
        s->order.push_back(2);
        /* Lock is not held during callbacks: nested add() rejects and nested stop() returns. */
        s->nested_add_rejected = !s->hooks->add([](void*) {}, nullptr);
        s->hooks->stop();
        s->nested_stop_returned = true;
    };

    CHECK(hooks.add(first, &st));
    CHECK(hooks.add(first, &st));   /* duplicate ignored */
    CHECK(hooks.add(second, &st));

    hooks.stop();
    hooks.stop();   /* idempotent */

    CHECK(hooks.stopped());
    CHECK(st.nested_add_rejected);
    CHECK(st.nested_stop_returned);
    CHECK(st.order == (std::vector<int>{2, 1}));
    CHECK(!hooks.add(first, &st));
}

TEST(fake_stop_hooks_concurrent_stop_waits_for_active_hook) {
    brt::runtime_detail::StopHooks hooks;
    struct Sync {
        std::mutex mu;
        std::condition_variable cv;
        bool entered = false;
        bool release = false;
        std::atomic<int> runs{0};
    } sync;

    auto hook = [](void* p) {
        auto* s = static_cast<Sync*>(p);
        s->runs.fetch_add(1);
        std::unique_lock<std::mutex> lk(s->mu);
        s->entered = true;
        s->cv.notify_all();
        s->cv.wait(lk, [s] { return s->release; });
    };

    REQUIRE(hooks.add(hook, &sync));

    std::atomic<int> done{0};
    std::thread a([&] { hooks.stop(); done.fetch_add(1); });
    {
        std::unique_lock<std::mutex> lk(sync.mu);
        sync.cv.wait(lk, [&] { return sync.entered; });
    }

    std::thread b([&] { hooks.stop(); done.fetch_add(1); });
    CHECK(hooks.stopped());
    CHECK(!hooks.add(hook, &sync));   /* rejected without waiting for active hook */
    CHECK_EQ(done.load(), 0);

    {
        std::lock_guard<std::mutex> lk(sync.mu);
        sync.release = true;
    }
    sync.cv.notify_all();
    a.join();
    b.join();

    CHECK_EQ(done.load(), 2);
    CHECK_EQ(sync.runs.load(), 1);
}

TEST(fake_stop_hooks_drive_stall_worker_early_join_and_fallback) {
    brt::runtime_detail::StopHooks hooks;
    brt::card_stall::detail::WorkerController workers(std::chrono::milliseconds(1));

    struct Bridge {
        brt::runtime_detail::StopHooks* hooks = nullptr;
        brt::card_stall::detail::WorkerController* workers = nullptr;
        std::mutex mu;
        std::condition_variable cv;
        int ticks = 0;
        bool kick_entered = false;
        bool kick_release = false;
        std::atomic<int> stop_calls{0};
        std::atomic<bool> kick_done{false};

        static void stop_cb(void* p) {
            auto* b = static_cast<Bridge*>(p);
            b->stop_calls.fetch_add(1);
            b->workers->stop();
        }
    } bridge;
    bridge.hooks = &hooks;
    bridge.workers = &workers;

    auto reg_cb = [](void* p) -> brt::card_stall::detail::WorkerController::RegisterStatus {
        auto* b = static_cast<Bridge*>(p);
        const bool ok = b->hooks->add(&Bridge::stop_cb, b);
        return ok ? brt::card_stall::detail::WorkerController::RegisterStatus::Ok
                  : brt::card_stall::detail::WorkerController::RegisterStatus::Stopped;
    };
    auto tick_cb = [](void* p, int) {
        auto* b = static_cast<Bridge*>(p);
        std::lock_guard<std::mutex> lk(b->mu);
        ++b->ticks;
        b->cv.notify_all();
    };
    auto kick_cb = [](void* p) {
        auto* b = static_cast<Bridge*>(p);
        {
            std::unique_lock<std::mutex> lk(b->mu);
            b->kick_entered = true;
            b->cv.notify_all();
            b->cv.wait(lk, [b] { return b->kick_release; });
        }
        b->kick_done.store(true);
    };

    REQUIRE(workers.start_watcher(reg_cb, &bridge, tick_cb, &bridge));
    REQUIRE(workers.dispatch_kick(reg_cb, &bridge, kick_cb, &bridge));
    {
        std::unique_lock<std::mutex> lk(bridge.mu);
        bridge.cv.wait(lk, [&] { return bridge.ticks >= 1 && bridge.kick_entered; });
    }

    std::thread early_stop([&] { hooks.stop(); });
    while (!workers.stopped()) std::this_thread::yield();
    CHECK(!bridge.kick_done.load());
    {
        std::lock_guard<std::mutex> lk(bridge.mu);
        bridge.kick_release = true;
    }
    bridge.cv.notify_all();
    early_stop.join();

    CHECK(bridge.kick_done.load());
    CHECK_EQ(bridge.stop_calls.load(), 1);
    /* Simulated atexit fallback after early process_stop is an idempotent no-op. */
    Bridge::stop_cb(&bridge);
    CHECK_EQ(bridge.stop_calls.load(), 2);
    CHECK(workers.stopped());
    CHECK(!workers.start_watcher(reg_cb, &bridge, tick_cb, &bridge));
    CHECK(!workers.dispatch_kick(reg_cb, &bridge, kick_cb, &bridge));
}

}  // namespace

RAD_TEST_MAIN()
