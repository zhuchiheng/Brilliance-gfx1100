/* protect_gate_test.cpp -- BRT M2 engine opt-in (core/place/protect_gate.h): which started engines
 * may turn on the mover's last-copy protection, and what a start reports when asked.
 *
 * Pure selection tests: the control's exact spellings, the one eligible shape (a Windows,
 * one-process, one-card, non-pipeline engine with a dynamic routed-expert plan, a built RAM store,
 * the file stager and a fully backed layout), one stable refusal reason for every other shape, and
 * the arm a start reports: only "on" is a candidate, "1" falls back to the reference policy with a
 * refusal, "require" and a malformed value stop the start. The mover's own policy and fixtures are
 * place_test's. No device, file, environment or thread.
 */
#include "rad_test.h"

#include "place/protect_gate.h"

#include <cstring>
#include <initializer_list>

using namespace rad;

namespace {

constexpr int kInval = -2, kState = -7;   /* stand-ins: protect_decide passes them through */

/* The one shape the gate accepts. */
ProtectFacts eligible() {
    ProtectFacts f;
    f.windows = true;
    f.ppc = false;
    f.pipeline = false;
    f.ranks = 1;
    f.tp = 1;
    f.dynamic = true;
    f.routed_units = 256;
    f.ram_units = 64;
    f.ram_bytes = 32ll << 20;
    f.file_stager = true;
    f.fully_backed = true;
    return f;
}

bool why_is(const ProtectFacts& f, const char* want) {
    const ProtectGate g = protect_gate(f);
    return !g.eligible && std::strcmp(g.why, want) == 0;
}

}  // namespace

TEST(the_control_takes_exact_spellings_only) {
    CHECK(protect_ask_parse(nullptr) == ProtectAsk::Unset);
    CHECK(protect_ask_parse("") == ProtectAsk::Unset);
    CHECK(protect_ask_parse("0") == ProtectAsk::Off);
    CHECK(protect_ask_parse("1") == ProtectAsk::On);
    CHECK(protect_ask_parse("require") == ProtectAsk::Require);
    for (const char* bad : { "on", "true", "yes", "01", " 1", "1 ", "2", "-1", "Require", "REQUIRE", "off" })
        CHECK(protect_ask_parse(bad) == ProtectAsk::Bad);
    CHECK(std::strcmp(kProtectEnv, "BRT_TEST_MEM_PROTECT") == 0);
    /* Outside serve.ps1's GPU_/HIP_/AMD_/BRILLIANCE_/RADIANCE_ names, so no profile line carries it. */
    CHECK(std::strncmp(kProtectEnv, "BRILLIANCE_", 11) != 0);
    CHECK(std::strncmp(kProtectEnv, "RADIANCE_", 9) != 0);
}

TEST(only_a_fully_covered_dynamic_windows_one_card_routed_plan_is_eligible) {
    const ProtectGate g = protect_gate(eligible());
    REQUIRE(g.eligible);
    CHECK(std::strcmp(g.why, "eligible") == 0);
}

TEST(every_other_shape_is_refused_with_one_stable_reason) {
    ProtectFacts f = eligible();
    f.windows = false;                 CHECK(why_is(f, "not-windows"));
    f = eligible(); f.ppc = true;      CHECK(why_is(f, "process-per-card"));
    f = eligible(); f.pipeline = true; CHECK(why_is(f, "pipeline-stage"));
    f = eligible(); f.ranks = 2;       CHECK(why_is(f, "multi-rank"));
    f = eligible(); f.tp = 2;          CHECK(why_is(f, "multi-rank"));
    f = eligible(); f.ranks = 0;       CHECK(why_is(f, "multi-rank"));
    f = eligible(); f.routed_units = 0; CHECK(why_is(f, "dense-no-routed-experts"));
    f = eligible(); f.dynamic = false; CHECK(why_is(f, "static-plan"));
    f = eligible(); f.ram_units = 0;   CHECK(why_is(f, "no-ram-store"));
    f = eligible(); f.ram_bytes = 0;   CHECK(why_is(f, "no-ram-store"));
    f = eligible(); f.file_stager = false; CHECK(why_is(f, "no-file-stager"));
    f = eligible(); f.fully_backed = false; CHECK(why_is(f, "partial-coverage"));
    /* The first unmet condition wins, so a PPC rank on another platform names the platform. */
    f = eligible(); f.windows = false; f.ppc = true; f.fully_backed = false;
    CHECK(why_is(f, "not-windows"));
    /* A default (nothing known) engine is never eligible. */
    CHECK(!protect_gate(ProtectFacts{}).eligible);
}

TEST(unasked_changes_nothing_and_asked_off_is_the_labelled_reference_arm) {
    const ProtectGate ok = protect_gate(eligible());
    ProtectDecision d = protect_decide(ProtectAsk::Unset, ok, 0, kInval, kState);
    CHECK(d.state == ProtectState::NotAsked);
    CHECK(!d.stop);
    CHECK_EQ(d.rc, 0);
    d = protect_decide(ProtectAsk::Off, ok, 0, kInval, kState);
    CHECK(d.state == ProtectState::Off);
    CHECK(!d.stop);
    CHECK(std::strcmp(protect_state_name(d.state), "off") == 0);
}

TEST(asked_on_is_a_candidate_only_when_the_gate_and_the_mover_agree) {
    const ProtectGate ok = protect_gate(eligible());
    ProtectDecision d = protect_decide(ProtectAsk::On, ok, 0, kInval, kState);
    CHECK(d.state == ProtectState::On);
    CHECK(!d.stop);
    d = protect_decide(ProtectAsk::Require, ok, 0, kInval, kState);
    CHECK(d.state == ProtectState::On);
    CHECK(!d.stop);
    /* The mover declined after the facts were taken: a refusal, never a candidate. */
    d = protect_decide(ProtectAsk::On, ok, kState, kInval, kState);
    CHECK(d.state == ProtectState::Refused);
    CHECK(std::strcmp(d.why, "mover-declined") == 0);
    CHECK(!d.stop);
    d = protect_decide(ProtectAsk::Require, ok, kState, kInval, kState);
    CHECK(d.state == ProtectState::Refused);
    CHECK(d.stop);
    CHECK_EQ(d.rc, kState);
}

TEST(a_refusal_keeps_the_reference_policy_for_1_and_stops_the_start_for_require) {
    ProtectFacts f = eligible();
    f.fully_backed = false;
    const ProtectGate no = protect_gate(f);
    ProtectDecision d = protect_decide(ProtectAsk::On, no, 0, kInval, kState);
    CHECK(d.state == ProtectState::Refused);
    CHECK(std::strcmp(d.why, "partial-coverage") == 0);
    CHECK(!d.stop);
    CHECK_EQ(d.rc, 0);
    CHECK(std::strcmp(protect_state_name(d.state), "on") != 0);
    d = protect_decide(ProtectAsk::Require, no, 0, kInval, kState);
    CHECK(d.state == ProtectState::Refused);
    CHECK(d.stop);
    CHECK_EQ(d.rc, kState);
}

TEST(a_malformed_control_stops_the_start_whatever_the_layout) {
    for (bool elig : { true, false }) {
        ProtectFacts f = eligible();
        f.fully_backed = elig;
        const ProtectDecision d = protect_decide(ProtectAsk::Bad, protect_gate(f), 0, kInval, kState);
        CHECK(d.state == ProtectState::Refused);
        CHECK(std::strcmp(d.why, "malformed-control") == 0);
        CHECK(d.stop);
        CHECK_EQ(d.rc, kInval);
    }
}

TEST(state_and_ask_names_are_the_log_tokens) {
    CHECK(std::strcmp(protect_state_name(ProtectState::NotAsked), "not-asked") == 0);
    CHECK(std::strcmp(protect_state_name(ProtectState::Off), "off") == 0);
    CHECK(std::strcmp(protect_state_name(ProtectState::On), "on") == 0);
    CHECK(std::strcmp(protect_state_name(ProtectState::Refused), "refused") == 0);
    CHECK(std::strcmp(protect_ask_name(ProtectAsk::Require), "require") == 0);
    CHECK(std::strcmp(protect_ask_name(ProtectAsk::On), "1") == 0);
    CHECK(std::strcmp(protect_ask_name(ProtectAsk::Off), "0") == 0);
}

/* BRT M2 control: the separate deposits-disabled, heat-enabled arm. Its own exact spelling, its own
 * state and log token, never a candidate, the same one eligible shape, and every refusal (the gate's
 * or the mover's) stops the start, so it never runs as another arm under its name. */
TEST(the_no_deposits_control_is_its_own_exact_spelling_and_log_token) {
    CHECK(protect_ask_parse("no-deposits") == ProtectAsk::NoDeposits);
    for (const char* bad : { "no-deposit", "nodeposits", "no_deposits", "No-Deposits", " no-deposits",
                             "no-deposits ", "control", "deposits-off", "2" })
        CHECK(protect_ask_parse(bad) == ProtectAsk::Bad);
    CHECK(std::strcmp(protect_ask_name(ProtectAsk::NoDeposits), "no-deposits") == 0);
    CHECK(std::strcmp(protect_state_name(ProtectState::NoDeposits), "no-deposits") == 0);
    CHECK(std::strcmp(protect_state_name(ProtectState::NoDeposits),
                      protect_state_name(ProtectState::On)) != 0);
}

TEST(the_no_deposits_control_runs_only_on_the_eligible_shape_and_is_never_a_candidate) {
    const ProtectGate ok = protect_gate(eligible());
    ProtectDecision d = protect_decide(ProtectAsk::NoDeposits, ok, 0, kInval, kState);
    CHECK(d.state == ProtectState::NoDeposits);
    CHECK(d.state != ProtectState::On);
    CHECK(std::strcmp(d.why, "eligible") == 0);
    CHECK(!d.stop);
    CHECK_EQ(d.rc, 0);
    /* The mover declined after the facts were taken: a refusal that stops the start. */
    d = protect_decide(ProtectAsk::NoDeposits, ok, kState, kInval, kState);
    CHECK(d.state == ProtectState::Refused);
    CHECK(std::strcmp(d.why, "mover-declined") == 0);
    CHECK(d.stop);
    CHECK_EQ(d.rc, kState);
    /* Every ineligible shape: the gate's one stable reason, and the start stops. */
    ProtectFacts shapes[12];
    for (ProtectFacts& f : shapes) f = eligible();
    shapes[0].windows = false;
    shapes[1].ppc = true;
    shapes[2].pipeline = true;
    shapes[3].ranks = 2;
    shapes[4].tp = 2;
    shapes[5].routed_units = 0;
    shapes[6].dynamic = false;
    shapes[7].ram_units = 0;
    shapes[8].ram_bytes = 0;
    shapes[9].file_stager = false;
    shapes[10].fully_backed = false;
    shapes[11] = ProtectFacts{};
    for (const ProtectFacts& f : shapes) {
        const ProtectGate g = protect_gate(f);
        CHECK(!g.eligible);
        d = protect_decide(ProtectAsk::NoDeposits, g, 0, kInval, kState);
        CHECK(d.state == ProtectState::Refused);
        CHECK(std::strcmp(d.why, g.why) == 0);
        CHECK(d.stop);
        CHECK_EQ(d.rc, kState);
    }
}
