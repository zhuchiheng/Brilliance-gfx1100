/* Synthetic metadata plus a checked close on our own executable. */
#include "os/os.h"
#include "rad_test.h"
#include "brt/rank_backing.h"
#include "brt/rank_mover_file.h"
#include "device/directio.h"
#include <thread>
#include <type_traits>

TEST(rank_mover_file_checked_close_consumes_only_its_handle) {
    using rad::os::File;
    File file = File::open(rad::os::exe_path(), File::Read);
    REQUIRE(file.valid());
    auto other = file.dup();
    REQUIRE(other.valid());
    const auto size = file.size();
    REQUIRE(size > 0);
    CHECK(file.close_checked());
    CHECK(!file.valid());
    CHECK(!file.close_checked());
    CHECK(other.size() == size);
    CHECK(other.close_checked());
}

TEST(rank_mover_file_unbound_direct_reader_still_allows_reopen) {
    const auto path = rad::os::exe_path();
    rad::DirectFile file;
    REQUIRE(file.open(path.c_str(), rad::RAD_DIO_READ) == RAD_OK);
    const auto size = file.size();
    REQUIRE(file.is_open() && file.direct() && size > 0);
    REQUIRE(file.open(path.c_str(), rad::RAD_DIO_READ) == RAD_OK);
    CHECK(file.is_open() && file.direct() && file.size() == size);
}

namespace {
namespace cf = brl::brt::card_file;
constexpr std::int64_t extent = (std::int64_t{5} << 30) + 7;

// Guard 1, main 2, independent Mover readers 3 and 4.
struct Sources {
    bool protected_now = false;
    int replaced = 0, checks[5]{};
};
struct Port {
    using Handle = int;
    Sources* src;
    int open(const wchar_t*) const noexcept { return 1; }
    bool valid(int h) const noexcept { return h >= 1 && h <= 4; }
    bool protect(int h) const noexcept { src->protected_now = h == 1; return src->protected_now; }
    bool protected_only(int h) const noexcept { return h == 1 && src->protected_now; }
    bool unprotect(int h) const noexcept {
        if (!protected_only(h)) return false;
        src->protected_now = false;
        return true;
    }
    bool close(int h) const noexcept { return h == 1 && !src->protected_now; }
    bool read(int h, cf::detail::Stamp& stamp) const noexcept {
        if (!valid(h)) return false;
        ++src->checks[h];
        stamp.volume[0] = L'V';
        stamp.serial = 1;
        stamp.id[0] = src->replaced == h ? 2 : 1;
        stamp.bytes = extent;
        stamp.created = stamp.changed = stamp.written = 1;
        stamp.attributes = stamp.links = 1;
        stamp.fixed_disk = true;
        return true;
    }
};
using Guard = cf::Owner<Port>;
using Receipt = brl::brt::rank_mover::Receipt<Guard>;
static_assert(!std::is_copy_constructible_v<Receipt> && !std::is_move_constructible_v<Receipt>);

struct SweepFile {
    int handle = 0, closes = 0;
    bool close_ok = true;
    bool open(int h) { handle = h; return valid(); }
    const SweepFile& file() const { return *this; }
    bool valid() const { return handle != 0; }
    int native() const { return handle; }
    std::int64_t size() const { return extent; }
    bool close_sweep() noexcept {
        ++closes;
        const bool owned = valid();
        handle = 0;
        return owned && close_ok;
    }
};

struct Pair {
    Sources src;
    Guard guard{Port{&src}};
    Receipt a{guard, 0}, b{guard, 1};
    int attempts = 0;
    bool begin() {
        return guard.acquire(L"synthetic") && guard.check(cf::Reader::Main, 2) &&
               guard.check_size(extent) && a.bind() && a.start(0, 2);
    }
    bool ready() {
        return begin() && a.opened(3, true, extent) && a.handoff(3, true, extent, extent);
    }
    void end(Receipt& r, int h, bool closed = true) {
        r.end(h, true, extent, extent, [&]() noexcept { ++attempts; return closed; });
    }
};
}  // namespace

TEST(rank_sweep_one_segment_late_unused_reader) {
    enum Case { Clean, OpenFailed, WrongFile, CloseFailed };
    for (auto mode : {Clean, OpenFailed, WrongFile, CloseFailed}) {
        Sources src;
        Guard guard{Port{&src}};
        REQUIRE(guard.acquire(L"synthetic") && guard.check(cf::Reader::Main, 2));
        SweepFile first, late;
        if (mode == WrongFile) src.replaced = 4;
        late.close_ok = mode != CloseFailed;
        int taken = 0, entered = 0, errors = 0;
        auto fail = [&] { ++errors; };
        // Hold the first handle through the late worker's exit. Thread start
        // and join order all accesses to the synthetic port and counters.
        cf::sweep_reader(guard, first, [&] { return first.open(3); }, [&] {
            ++taken;  // the only segment has already been delivered
            std::thread idle([&] {
                cf::sweep_reader(guard, late, [&] { return late.open(mode == OpenFailed ? 0 : 4); },
                    [&] {
                        ++entered;
                        if (taken == 1) return;
                        ++taken;
                    }, fail);
            });
            idle.join();
        }, fail);
        CHECK(taken == 1 && first.closes == 1 && !first.valid());
        CHECK(entered == (mode == Clean || mode == CloseFailed ? 1 : 0));
        CHECK(late.closes == (mode == OpenFailed ? 0 : 1) && !late.valid());
        CHECK(errors == (mode == Clean ? 0 : 1));
        const auto done = guard.finish();
        CHECK(done.released && done.intact == (mode == Clean));
    }
}

TEST(rank_sweep_probe_failed_close_and_rejected_open_still_consume_handle) {
    for (bool rejected : {false, true}) {
        Sources src;
        Guard guard{Port{&src}};
        REQUIRE(guard.acquire(L"synthetic") && guard.check(cf::Reader::Main, 2));
        SweepFile probe;
        probe.close_ok = false;
        int passed = 0, errors = 0;
        cf::sweep_reader(guard, probe, [&] { return probe.open(3) && !rejected; },
                         [&] { ++passed; }, [&] { ++errors; });
        CHECK(passed == (rejected ? 0 : 1));
        CHECK(errors == (rejected ? 2 : 1));
        CHECK(probe.closes == 1 && !probe.valid());
        const auto done = guard.finish();
        CHECK(done.released && !done.intact);
    }
}

TEST(rank_sweep_exception_after_open_or_during_work_closes_once) {
    for (bool during_open : {false, true}) {
        Sources src;
        Guard guard{Port{&src}};
        REQUIRE(guard.acquire(L"synthetic") && guard.check(cf::Reader::Main, 2));
        SweepFile f;
        int entered = 0, errors = 0;
        cf::sweep_reader(guard, f, [&] {
            f.open(3);
            if (during_open) throw 1;
            return true;
        }, [&] {
            ++entered;
            throw 2;
        }, [&] { ++errors; });
        CHECK(entered == (during_open ? 0 : 1) && errors == 1);
        CHECK(f.closes == 1 && !f.valid());
        const auto done = guard.finish();
        CHECK(done.released && !done.intact);
    }
}

TEST(rank_mover_file_two_distinct_borrows_and_late_close) {
    Pair p;
    REQUIRE(p.ready());
    REQUIRE(p.b.bind() && p.b.start(1, 2) && p.b.opened(4, true, extent));
    REQUIRE(p.b.handoff(4, true, extent, extent));
    CHECK(!p.a.complete() && !p.a.released() && !p.a.no_open());
    CHECK(p.a.check(3, true, extent, extent));
    p.end(p.a, 3);
    CHECK(p.a.complete() && p.src.protected_now && p.src.checks[3] == 8);
    CHECK(p.b.check(4, true, extent, extent));
    p.end(p.b, 4);
    CHECK(p.b.complete() && p.attempts == 2 && p.src.checks[4] == 8);
    const auto done = p.guard.finish();
    CHECK(done.intact && done.released);
}

TEST(rank_mover_file_requires_main_rank_and_one_start) {
    Pair p;
    REQUIRE(p.guard.acquire(L"synthetic") && p.a.bind() && p.a.start(0, 2));
    CHECK(!p.a.opened(3, true, extent));
    p.end(p.a, 3);
    CHECK(p.a.released() && !p.a.complete());
    Pair q;
    REQUIRE(q.begin() && q.b.bind());
    CHECK(!q.b.start(0, 2));
    Pair r;
    REQUIRE(r.ready());
    CHECK(!r.a.start(0, 2));
    r.end(r.a, 3);
    r.end(r.a, 0);
    CHECK(r.attempts == 1);
    CHECK(r.a.released() && !r.a.complete());
}

TEST(rank_mover_file_missing_or_partial_open_is_not_coverage) {
    Pair p;
    REQUIRE(p.begin());
    p.end(p.a, 0);
    CHECK(p.a.no_open() && !p.a.released() && !p.a.complete() && !p.attempts);
    Pair q;
    REQUIRE(q.begin() && q.a.opened(3, true, extent));
    q.end(q.a, 3);
    CHECK(q.a.released() && !q.a.complete() && q.attempts == 1);
    CHECK(q.guard.stable());
}

TEST(rank_mover_file_rejects_buffered_wrong_object_and_size) {
    for (int which = 0; which < 4; ++which) {
        Pair p;
        REQUIRE(p.begin());
        if (which == 1) p.src.replaced = 3;
        CHECK(!p.a.opened(3, which != 0, which == 2 ? -1 : which == 3 ? extent - 1 : extent));
        p.end(p.a, 3);
        CHECK(p.a.released() && !p.a.complete() && !p.guard.stable());
    }
}

TEST(rank_mover_file_checks_handoff_and_each_use) {
    for (int which = 0; which < 5; ++which) {
        Pair p;
        REQUIRE(p.begin() && p.a.opened(3, true, extent));
        if (which == 0) {
            p.src.replaced = 3;
            CHECK(!p.a.handoff(3, true, extent, extent));
        } else {
            REQUIRE(p.a.handoff(3, true, extent, extent));
            if (which == 4) p.src.replaced = 3;
            CHECK(!p.a.check(which == 1 ? 4 : 3, true, extent - (which == 2), extent - (which == 3)));
        }
        p.end(p.a, 3);
        CHECK(!p.a.complete() && p.a.released() && !p.guard.stable());
    }
}

TEST(rank_mover_file_peer_refusal_before_next_read_keeps_both_close_obligations) {
    Pair p;
    REQUIRE(p.ready());
    REQUIRE(p.b.bind() && p.b.start(1, 2) && p.b.opened(4, true, extent));
    REQUIRE(p.b.handoff(4, true, extent, extent));
    const int before = p.src.checks[3];
    // Peer fails after handoff. Even a batch with no disk reads must fail its entry check.
    CHECK(!p.b.refuse());
    CHECK(!p.a.check(3, true, extent, extent));
    CHECK(p.src.checks[3] == before && p.src.protected_now && p.attempts == 0);
    p.end(p.a, 3);
    p.end(p.b, 4);
    CHECK(p.a.released() && !p.a.complete() && p.b.released() && !p.b.complete());
    const auto done = p.guard.finish();
    CHECK(!done.intact && done.released && p.attempts == 2);
}

TEST(rank_mover_file_refusal_after_publish_seals_empty_but_incomplete) {
    // No store, relay inputs or bounce. Refusal alone must invalidate serving,
    // independently of any subsequent allocator or file activity.
    struct NoAlloc {};
    brl::brt::rank_backing::Tracker<NoAlloc> backing(0, {});
    int mover = 0, file = 0;
    REQUIRE(backing.bind(&mover, &file));
    REQUIRE(backing.start(0, 2, 0) && backing.init_ready(1));
    REQUIRE(backing.begin_fill(0) && backing.end_fill(true, 0));
    REQUIRE(backing.publish(&mover, 0, [](const auto& snap) { return snap.complete; }));
    REQUIRE(backing.serving_ready());
    backing.refuse_untracked();
    CHECK(!backing.serving_ready());
    REQUIRE(backing.detach_mover() && backing.detach_file() && backing.seal(true));
    const auto done = backing.released();
    CHECK(done.published && done.verified_empty && !done.complete);
}

TEST(rank_mover_file_failed_close_stays_unknown_across_cleanup_and_ranks) {
    for (bool partial : {false, true}) {
        Pair p;
        REQUIRE(p.begin() && p.a.opened(3, true, extent));
        if (!partial) { REQUIRE(p.a.handoff(3, true, extent, extent)); }
        REQUIRE(p.b.bind() && p.b.start(1, 2) && p.b.opened(4, true, extent));
        REQUIRE(p.b.handoff(4, true, extent, extent));
        p.end(p.a, 3, false);
        p.end(p.a, 0);
        CHECK(!p.a.released() && !p.a.no_open() && !p.a.complete() && p.attempts == 1);
        CHECK(!p.b.check(4, true, extent, extent));
        p.end(p.b, 4);
        CHECK(p.b.released() && !p.b.complete() && p.attempts == 2);
        const auto done = p.guard.finish();
        CHECK(!done.intact && done.released);
    }
}

TEST(rank_mover_file_late_drift_or_missing_reader_never_completes) {
    Pair p;
    REQUIRE(p.ready());
    p.src.replaced = 3;
    p.end(p.a, 3);
    CHECK(p.a.released() && !p.a.complete() && p.attempts == 1);
    Pair q;
    REQUIRE(q.ready());
    q.end(q.a, 0);
    CHECK(!q.a.no_open() && !q.a.released() && !q.a.complete());
}
