/* ppc_advise_test.cpp -- the process-per-card advisor's profile half (core/ppc/advise.h), stage
 * ppc6: the plan-only figures round-trip as JSON, and the verdict for the shapes the shipped profiles
 * take: ERNIE-5.5-Flash in one process (experts in the RAM store) and as a PPC job (every off-card
 * expert pinned), a model that fits one process, a profile PPC refuses as written, and a PPC plan
 * past the job limit. Pure arithmetic over figures; no device, no Win32. */
#include "rad_test.h"
#include "ppc/advise.h"
#include "ppc/job.h"

#include <string>
#include <vector>

using namespace rad::ppc;

namespace {
constexpr int64_t G = kGiB;
constexpr int64_t M = kMiB;

RankFigures rank(int r, int64_t pool_budget, int64_t vram, int64_t pool, int64_t ram, int64_t drive = 0) {
    RankFigures x;
    x.rank = r;
    x.planned = true;
    x.pool_budget = pool_budget;
    x.vram = vram;
    x.pool = pool;
    x.ram = ram;
    x.drive = drive;
    return x;
}

/* ERNIE-5.5-Flash hot-first in one process on the test machine (artifacts/pm/r034/ernie/runs/hot-server.log):
 * 4.5 GiB of pool a rank, 3.22 GiB of experts in it, about 11.5 GiB in the RAM store. */
PlanFigures ernie_one() {
    PlanFigures f;
    f.shape = "one";
    f.world = 4;
    f.admitted = true;
    f.proc_cap = (int64_t)(21.92 * G);
    f.pins = 18 * G;
    f.prefix_tier = 2 * G;
    f.ram_store = 48 * G;
    for (int r = 0; r < 4; ++r)
        f.ranks.push_back(rank(r, (int64_t)(4.5 * G), (int64_t)(18.72 * G), (int64_t)(3.22 * G),
                               r == 1 ? (int64_t)(11.55 * G) : (int64_t)(11.52 * G)));
    return f;
}

/* The PPC profile's four rank processes: 16 GiB a rank, every off-card expert pinned. */
std::vector<PlanFigures> ernie_ppc(int64_t pool_rank, int64_t unpinned_rank, bool job_ok) {
    std::vector<PlanFigures> v;
    for (int r = 0; r < 4; ++r) {
        PlanFigures f;
        f.shape = "ppc";
        f.world = 4;
        f.admitted = job_ok;
        f.refusal = job_ok ? "" : "process-per-card: the job does not fit: over the job limit";
        f.proc_cap = (int64_t)(97.67 * G);
        f.pins = pool_rank;
        f.job_known = true;
        f.job_ok = job_ok;
        f.job_pins = 4 * pool_rank;
        f.job_peak = 4 * pool_rank + kLeaderMisc + 3 * kFollowerMisc;
        f.job_left = 100 * G - f.job_peak;
        f.job_limit = 100 * G;
        f.job_why = job_ok ? "" : "over the job limit";
        f.ranks.push_back(rank(r, pool_rank, (int64_t)(19.5 * G), (int64_t)(14.0 * G), unpinned_rank));
        v.push_back(f);
    }
    return v;
}

AdviseIn red(const std::string& profile) {
    AdviseIn in;
    in.profile = profile;
    in.world = 4;
    in.avail = 105 * G;
    in.floor = kDefaultFloor;
    in.one_cap = (int64_t)(22.92 * G);
    in.card_cap = (int64_t)(97.67 * G);
    in.job_limit = 100 * G;
    in.job_limit_source = "ppc-pin-limit-gib";
    return in;
}
}  /* namespace */

TEST(advise_figures_round_trip) {
    PlanFigures f = ernie_one();
    f.refusal = "a \"quoted\" reason\\with a backslash";
    f.ranks[2].mapped = 5 * M;
    f.ranks[3].planned = false;
    PlanFigures g;
    std::string err;
    CHECK(plan_figures_parse(plan_figures_json(f), &g, &err));
    CHECK_EQ(g.shape, std::string("one"));
    CHECK_EQ(g.world, 4);
    CHECK(g.admitted);
    CHECK_EQ(g.refusal, f.refusal);
    CHECK_EQ(g.pins, f.pins);
    CHECK_EQ(g.prefix_tier, f.prefix_tier);
    CHECK_EQ(g.ranks.size(), (size_t)4);
    CHECK_EQ(g.ranks[1].ram, f.ranks[1].ram);
    CHECK_EQ(g.ranks[2].mapped, 5 * M);
    CHECK(!g.ranks[3].planned);
    CHECK(!plan_figures_parse("{\"x\":1}", &g, &err));
    CHECK(!plan_figures_parse("not json", &g, &err));
    CHECK(!plan_figures_parse("{\"shape\":\"two\",\"ranks\":[]}", &g, &err));
}

/* One process as written, PPC refused by its prefix tier: the advisor sizes the pool from the
 * one-process plan (14.77 GiB off the card at most a rank -> 16 GiB a rank, 65,536 MiB in all). */
TEST(advise_ernie_one_process_profile) {
    AdviseIn in = red("ernie55-4card.yaml");
    in.have_one = true;
    in.one = ernie_one();
    in.ppc_refusals = { "the prefix cache's host tier is not carried yet; set prefix-cache-mib: 0" };
    const AdviseOut o = advise_profile(in);
    CHECK(o.verdict == Verdict::PpcAfterChanges);
    CHECK_EQ(o.suggest_pool_mib, (int64_t)65536);
    CHECK_EQ(o.est_pins, 64 * G);
    CHECK_EQ(o.est_peak, 64 * G + kLeaderMisc + 3 * kFollowerMisc);
    CHECK(has(o.verdict_text, "expert-ram-mib: 0"));
    CHECK(has(o.verdict_text, "prefix-cache-mib: 0"));
    bool saw_unpinned = false, saw_refused = false;
    for (const std::string& l : o.lines) {
        if (has(l, "are not pinned")) saw_unpinned = true;
        if (has(l, "refused as written")) saw_refused = true;
    }
    CHECK(saw_unpinned);
    CHECK(saw_refused);
}

/* The PPC profile: one process refused at its cap, the job admitted with every expert pinned. */
TEST(advise_ernie_ppc_profile) {
    AdviseIn in = red("ernie55-4card-ppc.yaml");
    in.have_one = true;
    in.one.shape = "one";
    in.one.world = 4;
    in.one.admitted = false;
    in.one.refusal = "host admission (before the pools): pins past the cap";
    in.one.pins = 64 * G;
    for (int r = 0; r < 4; ++r) {
        RankFigures x;
        x.rank = r;
        x.pool_budget = 16 * G;
        in.one.ranks.push_back(x);
    }
    in.have_ppc = true;
    in.ppc = ernie_ppc(16 * G, 0, true);
    const AdviseOut o = advise_profile(in);
    CHECK(o.verdict == Verdict::Ppc);
    CHECK_EQ(o.est_pins, 64 * G);
    CHECK(has(o.verdict_text, "every off-card expert pinned"));
    bool saw_job = false, saw_not_planned = false;
    for (const std::string& l : o.lines) {
        if (has(l, "the job pins 64.00 GiB of the 100.00 GiB job limit")) saw_job = true;
        if (has(l, "not planned (refused before the planner)")) saw_not_planned = true;
    }
    CHECK(saw_job);
    CHECK(saw_not_planned);
}

/* A PPC plan that still leaves experts in the RAM store: PPC, with a larger pool suggested. */
TEST(advise_ppc_pool_too_small) {
    AdviseIn in = red("p.yaml");
    in.have_one = true;
    in.one = ernie_one();
    in.have_ppc = true;
    in.ppc = ernie_ppc(12 * G, 2 * G, true);
    const AdviseOut o = advise_profile(in);
    CHECK(o.verdict == Verdict::Ppc);
    CHECK(o.suggest_pool_mib > 0);
    CHECK(has(o.verdict_text, "still unpinned"));
}

/* The job refused (past its limit) with one process admitted: one process. */
TEST(advise_ppc_refused_one_admitted) {
    AdviseIn in = red("p.yaml");
    in.have_one = true;
    in.one = ernie_one();
    in.have_ppc = true;
    in.ppc = ernie_ppc(30 * G, 0, false);
    const AdviseOut o = advise_profile(in);
    CHECK(o.verdict == Verdict::OneProcess);
    CHECK(has(o.verdict_text, "refused"));
}

/* A model whose experts all sit on the cards or in the pool: one process, whatever PPC plans. */
TEST(advise_fits_one_process) {
    AdviseIn in = red("small.yaml");
    in.world = 2;
    in.have_one = true;
    in.one.shape = "one";
    in.one.world = 2;
    in.one.admitted = true;
    in.one.pins = 8 * G;
    for (int r = 0; r < 2; ++r) in.one.ranks.push_back(rank(r, 4 * G, 20 * G, 3 * G, 0));
    AdviseOut o = advise_profile(in);
    CHECK(o.verdict == Verdict::OneProcess);
    CHECK_EQ(o.suggest_pool_mib, (int64_t)0);
    in.have_ppc = true;
    for (int r = 0; r < 2; ++r) {
        PlanFigures f;
        f.shape = "ppc";
        f.world = 2;
        f.admitted = true;
        f.ranks.push_back(rank(r, 4 * G, 20 * G, 3 * G, 0));
        in.ppc.push_back(f);
    }
    o = advise_profile(in);
    CHECK(o.verdict == Verdict::OneProcess);
    CHECK(has(o.verdict_text, "no speed"));
}

/* A suggested pool past the job limit: not process per card. */
TEST(advise_suggestion_past_the_limit) {
    AdviseIn in = red("big.yaml");
    CHECK(has(advise_profile(in).lines.front(), "assuming only the chosen cards are visible, as serve.ps1 and the supervisor arrange"));
    in.job_limit = 40 * G;
    in.have_one = true;
    in.one = ernie_one();
    in.ppc_refusals = { "set prefix-cache-mib: 0" };
    const AdviseOut o = advise_profile(in);
    CHECK(o.verdict == Verdict::OneProcess);
    CHECK(has(o.verdict_text, "job limit"));
    const std::string j = advise_json(in, o);
    CHECK(has(j, "\"verdict\":\"one-process\""));
}

/* The architecture review's zero-cap finding (2026-12-13): a rank cap or job limit of 0 is no room,
 * so the advisor does not suggest a process-per-card pool that the ranks would refuse. Read as "none"
 * (> 0 tests), both used to pass the suggestion. */
TEST(advise_a_zero_cap_or_limit_suggests_no_pool) {
    AdviseIn in = red("small.yaml");
    in.have_one = true;
    in.one = ernie_one();
    in.ppc_refusals = { "set prefix-cache-mib: 0" };
    in.card_cap = 0;
    AdviseOut o = advise_profile(in);
    CHECK(o.verdict == Verdict::OneProcess);
    CHECK(has(o.verdict_text, "a rank process may pin (0.00 GiB)"));
    in.card_cap = (int64_t)(97.67 * G);
    in.job_limit = 0;
    o = advise_profile(in);
    CHECK(o.verdict == Verdict::OneProcess);
    CHECK(has(o.verdict_text, "job limit (0.00 GiB)"));
    /* -1 is no limit: the suggestion stands. */
    in.job_limit = -1;
    o = advise_profile(in);
    CHECK(o.verdict == Verdict::PpcAfterChanges);
}

RAD_TEST_MAIN()
