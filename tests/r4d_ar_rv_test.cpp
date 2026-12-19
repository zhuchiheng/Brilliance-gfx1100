/* r4d_ar_rv_test.cpp -- the all-reduce rendezvous's barrier count (libr4d/r4d_ar_rv.h), which
 * libr4d/r4d_ar_entry.hip's rv_barrier runs, on host threads standing in for one process's ranks.
 *
 *   Meet       every rank arrives: all pass, the epoch moves on, nothing is left counted
 *   Failed     a rank whose build failed arrives marked failed: a peer already waiting leaves at
 *              once (well inside the timeout), the failed rank waits for a late peer, every rank
 *              reports the failure, and the next generation meets as if nothing had happened
 *   Timeout    a rank alone gives up and takes its arrival (and its mark) back
 *   Lockstep   two ranks build instances in order, publishing an instance id before the barrier;
 *              when one rank's builds fail and it arrives failed, both see the failure at that
 *              instance, and every instance that meets pairs equal ids (no instance is paired with
 *              another)
 */
#include "rad_test.h"

#include "r4d_ar_init_inject.h"
#include "r4d_ar_rv.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

namespace {

struct Rv {
    std::mutex m;
    std::condition_variable cv;
    int arrived = 0;
    int epoch = 0;
    int failed = 0;
    int failed_epoch = -1;
    int id[8] = { 0 };
};

using ms = std::chrono::milliseconds;

int meet(Rv& rv, int world, bool failed, ms wait) {
    std::unique_lock<std::mutex> lk(rv.m);
    return r4d_rv_meet(rv, lk, world, failed, wait);
}

double secs_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

TEST(init_injection_is_off_unless_both_rank_and_point_are_valid) {
    using I = R4dInitInject;
    const char* off[] = { nullptr, "", "0", "off", "1", "1:", ":seq", "8:seq", "-1:seq",
                          "00:ready", " 1:ready", "1:Ready", "1:ready ", "1:published:2" };
    for (const char* s : off) {
        const auto inj = I::parse(s);
        CHECK_EQ(inj.rank, -1);
        CHECK_EQ(inj.point, I::Off);
        for (int r = 0; r < 8; ++r)
            for (auto p : { I::Seq, I::Ready, I::Published }) inj.check(r, p);
    }
}

TEST(init_injection_throws_bad_alloc_only_at_the_selected_rank_and_point) {
    using I = R4dInitInject;
    const struct { const char* spec; int rank; I::Point point; } cases[] = {
        { "0:seq", 0, I::Seq }, { "1:ready", 1, I::Ready }, { "7:published", 7, I::Published }
    };
    for (const auto& c : cases) {
        const auto inj = I::parse(c.spec);
        for (int r = 0; r < 8; ++r) {
            for (auto p : { I::Seq, I::Ready, I::Published }) {
                bool threw = false;
                try { inj.check(r, p); }
                catch (const std::bad_alloc&) { threw = true; }
                CHECK_EQ(threw, r == c.rank && p == c.point);
            }
        }
    }
}

TEST(every_rank_arriving_meets_and_leaves_nothing_counted) {
    Rv rv;
    int rc[4] = { -1, -1, -1, -1 };
    std::vector<std::thread> th;
    for (int r = 0; r < 4; ++r) th.emplace_back([&, r] { rc[r] = meet(rv, 4, false, ms(10000)); });
    for (auto& t : th) t.join();
    for (int r = 0; r < 4; ++r) CHECK_EQ(rc[r], (int)R4D_RV_MET);
    CHECK_EQ(rv.epoch, 1);
    CHECK_EQ(rv.arrived, 0);
    CHECK_EQ(rv.failed, 0);
    CHECK_EQ(rv.failed_epoch, -1);
}

TEST(a_failed_arrival_releases_a_waiting_peer_at_once) {
    Rv rv;
    int rc0 = -1, rc1 = -1;
    double waited = -1.0;
    const auto t0 = std::chrono::steady_clock::now();
    std::thread a([&] { rc0 = meet(rv, 2, false, ms(30000)); waited = secs_since(t0); });
    std::this_thread::sleep_for(ms(100));   /* rank 0 is waiting */
    std::thread b([&] { rc1 = meet(rv, 2, true, ms(30000)); });
    a.join();
    b.join();
    CHECK_EQ(rc0, (int)R4D_RV_FAILED);
    CHECK_EQ(rc1, (int)R4D_RV_FAILED);
    CHECK(waited >= 0.0 && waited < 10.0);   /* not the timeout */
    CHECK_EQ(rv.arrived, 0);
    CHECK_EQ(rv.failed, 0);
    /* The next generation starts clean: both meet. */
    std::thread c([&] { rc0 = meet(rv, 2, false, ms(10000)); });
    std::thread d([&] { rc1 = meet(rv, 2, false, ms(10000)); });
    c.join();
    d.join();
    CHECK_EQ(rc0, (int)R4D_RV_MET);
    CHECK_EQ(rc1, (int)R4D_RV_MET);
    CHECK_EQ(rv.epoch, 2);
}

TEST(a_failed_arrival_waits_for_a_late_peer_and_both_see_the_failure) {
    Rv rv;
    int rc[4] = { -1, -1, -1, -1 };
    std::thread f([&] { rc[2] = meet(rv, 4, true, ms(30000)); });
    std::this_thread::sleep_for(ms(100));
    std::vector<std::thread> th;
    for (int r : { 0, 1, 3 }) th.emplace_back([&, r] { rc[r] = meet(rv, 4, false, ms(30000)); });
    f.join();
    for (auto& t : th) t.join();
    for (int r = 0; r < 4; ++r) CHECK_EQ(rc[r], (int)R4D_RV_FAILED);
    CHECK_EQ(rv.epoch, 1);
    CHECK_EQ(rv.failed_epoch, 0);
    /* Both ranks failing their builds: one generation, both failed. */
    std::thread g([&] { rc[0] = meet(rv, 2, true, ms(10000)); });
    std::thread h([&] { rc[1] = meet(rv, 2, true, ms(10000)); });
    g.join();
    h.join();
    CHECK_EQ(rc[0], (int)R4D_RV_FAILED);
    CHECK_EQ(rc[1], (int)R4D_RV_FAILED);
    CHECK_EQ(rv.failed, 0);
}

TEST(a_rank_alone_times_out_and_takes_its_arrival_and_mark_back) {
    Rv rv;
    CHECK_EQ(meet(rv, 2, true, ms(50)), (int)R4D_RV_TIMEOUT);
    CHECK_EQ(rv.arrived, 0);
    CHECK_EQ(rv.failed, 0);
    CHECK_EQ(meet(rv, 2, false, ms(50)), (int)R4D_RV_TIMEOUT);
    CHECK_EQ(rv.arrived, 0);
    /* Nothing of either is left: the next pair meets. */
    int rc0 = -1, rc1 = -1;
    std::thread a([&] { rc0 = meet(rv, 2, false, ms(10000)); });
    std::thread b([&] { rc1 = meet(rv, 2, false, ms(10000)); });
    a.join();
    b.join();
    CHECK_EQ(rc0, (int)R4D_RV_MET);
    CHECK_EQ(rc1, (int)R4D_RV_MET);
}

/* The build's shape (libr4d/r4d_ar_entry.hip, build): publish, barrier, then a second barrier. Rank
 * 1's builds of the instances in `fail1` stop before the first barrier (an allocation out of
 * memory) and arrive there failed, as acquire's rv_fail_arrival does; at instance 9 rank 0 stops
 * between the two (a failed peer enable). A rank whose barrier fails leaves the build. */
TEST(the_ranks_stay_in_step_through_failed_instances) {
    Rv rv;
    constexpr int kN = 24;
    const std::vector<int> fail1 = { 2, 3, 7, 15, 23 };
    auto fails1 = [&](int i) {
        for (int f : fail1) if (f == i) return true;
        return false;
    };
    int res[2][kN];
    bool paired[2][kN];
    const auto t0 = std::chrono::steady_clock::now();
    auto rank = [&](int r) {
        for (int i = 0; i < kN; ++i) {
            paired[r][i] = false;
            if (r == 1 && fails1(i)) {
                res[r][i] = meet(rv, 2, true, ms(30000)) == R4D_RV_FAILED ? 1 : 2;
                continue;
            }
            {
                std::lock_guard<std::mutex> lk(rv.m);
                rv.id[r] = i;
            }
            int rc = meet(rv, 2, false, ms(30000));
            if (rc == R4D_RV_MET) {
                std::lock_guard<std::mutex> lk(rv.m);
                paired[r][i] = rv.id[1 - r] == i;
            }
            if (rc == R4D_RV_MET) rc = meet(rv, 2, r == 0 && i == 9, ms(30000));
            res[r][i] = rc == R4D_RV_MET ? 0 : rc == R4D_RV_FAILED ? 1 : 2;
        }
    };
    std::thread a(rank, 0), b(rank, 1);
    a.join();
    b.join();
    CHECK(secs_since(t0) < 20.0);   /* no barrier waited out its timeout */
    for (int i = 0; i < kN; ++i) {
        const int want = (fails1(i) || i == 9) ? 1 : 0;
        CHECK_EQ(res[0][i], want);
        CHECK_EQ(res[1][i], want);
        if (!fails1(i)) {
            CHECK(paired[0][i]);
            CHECK(paired[1][i]);
        }
    }
    CHECK_EQ(rv.arrived, 0);
    CHECK_EQ(rv.failed, 0);
}
