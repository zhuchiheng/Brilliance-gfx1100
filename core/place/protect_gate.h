/* protect_gate.h -- BRT M2 engine opt-in: whether a started engine may turn on the mover's last
 * in-memory copy protection (Mover::set_copy_protection), decided once from facts the engine
 * gathers after its model, RAM store and file stager are initialised.
 *
 * Private test control, off by default. BRT_TEST_MEM_PROTECT (deliberately outside the BRILLIANCE_*
 * names, so serve.ps1's `# brilliance-env:` profile lines, -Env and -Install cannot carry it; no
 * CLI flag or profile key sets it) is read once at start:
 *   unset or empty  not asked: nothing is logged and nothing changes (the default);
 *   0               the reference arm, labelled: logs the start and end lines, protection stays off;
 *   1               the candidate arm: protection goes on when the gate passes, otherwise the
 *                   reference policy runs and the start and end lines say "refused" (candidate=0);
 *   require         as 1, but a refusal stops the start (RAD_E_STATE), so an isolated test never
 *                   measures the reference policy under the candidate's name;
 *   no-deposits     the separate deposits-disabled, heat-enabled control (never a candidate): the
 *                   same gate and protection with no pool deposit (Mover::set_no_deposit_control);
 *                   a refusal always stops the start (RAD_E_STATE), so it never runs as another arm;
 *   anything else   a malformed control: the start stops (RAD_E_INVAL) rather than guess.
 *
 * The gate passes only for a Windows, one-process, one-card (one rank, --tp 1), non-pipeline engine
 * whose dynamic plan routes experts, holds a built RAM store, runs the file stager and is fully
 * backed (Mover::fully_backed). Everything else keeps today's behaviour. Pure and header-only:
 * no allocation, no I/O, nothing on the per-token path.
 */
#pragma once

#include <cstdint>
#include <cstring>

namespace rad {

/* The variable's name, in one place for the engine, the tests and the report. */
inline constexpr const char* kProtectEnv = "BRT_TEST_MEM_PROTECT";

enum class ProtectAsk : uint8_t { Unset, Off, On, Require, Bad, NoDeposits };

/* Exact spellings only: no case folding, spaces, signs or synonyms. */
inline ProtectAsk protect_ask_parse(const char* v) {
    if (!v || !*v) return ProtectAsk::Unset;
    if (std::strcmp(v, "0") == 0) return ProtectAsk::Off;
    if (std::strcmp(v, "1") == 0) return ProtectAsk::On;
    if (std::strcmp(v, "require") == 0) return ProtectAsk::Require;
    if (std::strcmp(v, "no-deposits") == 0) return ProtectAsk::NoDeposits;
    return ProtectAsk::Bad;
}

inline const char* protect_ask_name(ProtectAsk a) {
    switch (a) {
    case ProtectAsk::Unset:   return "unset";
    case ProtectAsk::Off:     return "0";
    case ProtectAsk::On:      return "1";
    case ProtectAsk::Require: return "require";
    case ProtectAsk::Bad:     return "bad";
    case ProtectAsk::NoDeposits: return "no-deposits";
    }
    return "bad";
}

/* What the engine knows once its ranks are started. */
struct ProtectFacts {
    bool    windows = false;       /* built for Windows (_WIN32) */
    bool    ppc = false;           /* a process-per-card job: supervisor link, rank process or profile */
    bool    pipeline = false;      /* a pipeline stage (PP2xTP2 link) */
    int     ranks = 0;             /* rank objects in this process */
    int     tp = 0;                /* the configured tensor-parallel width */
    bool    dynamic = false;       /* Plan::dynamic */
    int64_t routed_units = 0;      /* plan units of a routed expert (MoveUnit::expert >= 0) */
    int64_t ram_units = 0;         /* Plan::ram_units: units the RAM store holds */
    int64_t ram_bytes = 0;         /* Plan::ram_bytes */
    bool    file_stager = false;   /* FileStager::enabled() */
    bool    fully_backed = false;  /* Mover::fully_backed() */
};

struct ProtectGate {
    bool        eligible = false;
    const char* why = "";          /* one token, for the log line and the decisions record */
};

/* The first unmet condition, in a fixed order, so a refusal names one stable reason. */
inline ProtectGate protect_gate(const ProtectFacts& f) {
    if (!f.windows)                    return { false, "not-windows" };
    if (f.ppc)                         return { false, "process-per-card" };
    if (f.pipeline)                    return { false, "pipeline-stage" };
    if (f.ranks != 1 || f.tp != 1)     return { false, "multi-rank" };
    if (f.routed_units <= 0)           return { false, "dense-no-routed-experts" };
    if (!f.dynamic)                    return { false, "static-plan" };
    if (f.ram_units <= 0 || f.ram_bytes <= 0) return { false, "no-ram-store" };
    if (!f.file_stager)                return { false, "no-file-stager" };
    if (!f.fully_backed)               return { false, "partial-coverage" };
    return { true, "eligible" };
}

/* The arm a start line reports. Only "on" is a candidate measurement; "no-deposits" is the
 * control arm. */
enum class ProtectState : uint8_t { NotAsked, Off, On, Refused, NoDeposits };

inline const char* protect_state_name(ProtectState s) {
    switch (s) {
    case ProtectState::NotAsked: return "not-asked";
    case ProtectState::Off:      return "off";
    case ProtectState::On:       return "on";
    case ProtectState::Refused:  return "refused";
    case ProtectState::NoDeposits: return "no-deposits";
    }
    return "refused";
}

/* The whole start decision, without the mover call: Unset -> NotAsked, Off -> Off, Bad -> stop,
 * On/Require -> On if the gate passes, else Refused (Require: stop), NoDeposits -> NoDeposits if
 * the gate passes, else Refused and stop. `enable_rc` is what Mover::set_copy_protection(true)
 * (or set_no_deposit_control(true)) returned, or 0 when it was not called; a refusal there (the
 * layout changed between the facts and the call) is a refusal here. */
struct ProtectDecision {
    ProtectState state = ProtectState::NotAsked;
    const char*  why = "";
    bool         stop = false;     /* the start must fail */
    int          rc = 0;           /* RAD_OK, RAD_E_INVAL or RAD_E_STATE as plain ints */
};

inline ProtectDecision protect_decide(ProtectAsk ask, const ProtectGate& g, int enable_rc,
                                      int e_inval, int e_state) {
    switch (ask) {
    case ProtectAsk::Unset: return { ProtectState::NotAsked, "not-asked", false, 0 };
    case ProtectAsk::Off:   return { ProtectState::Off, "asked-off", false, 0 };
    case ProtectAsk::Bad:   return { ProtectState::Refused, "malformed-control", true, e_inval };
    case ProtectAsk::NoDeposits:
        if (!g.eligible) return { ProtectState::Refused, g.why, true, e_state };
        if (enable_rc != 0) return { ProtectState::Refused, "mover-declined", true, e_state };
        return { ProtectState::NoDeposits, "eligible", false, 0 };
    case ProtectAsk::On:
    case ProtectAsk::Require: break;
    }
    const bool req = ask == ProtectAsk::Require;
    if (!g.eligible) return { ProtectState::Refused, g.why, req, req ? e_state : 0 };
    if (enable_rc != 0) return { ProtectState::Refused, "mover-declined", req, req ? e_state : 0 };
    return { ProtectState::On, "eligible", false, 0 };
}

/* The mover counters the end line reports as deltas since the start decision (MoverStats names;
 * a copy keeps this header free of mover.h). Taken once at start, read once at teardown. */
struct ProtectBase {
    uint64_t dispatches = 0, promotions = 0, demotions = 0, dropped = 0;
    uint64_t ssd_reads = 0, ssd_bytes = 0, ssd_staging_bytes = 0;
    uint64_t ssd_deposits = 0, ssd_deposit_bytes = 0, pool_evictions = 0;
    uint64_t ram_weights = 0, ram_bytes = 0;
};

}  // namespace rad
