/* plan_report.h -- Brilliance Runtime (BRT) W2: the plan report, brilliance.plan-report 1.0.
 *
 * The optional "plan_report" object a --plan-only start (radiance --estimate-gpu-memory, or
 * serve.ps1 -Advise) may write beside the legacy fields of its plan-figures file
 * (<BRILLIANCE_PLAN_FIGURES>.rank<r>.json, core/ppc/advise.h). It serializes, as one compact JSON
 * object, what the engine already decides in memory: who is planned (labels only), the settings as
 * requested and as effective, the layouts, each rank's routed experts by tier (bytes and units)
 * and budgets, the host-memory snapshot the engine's own plan-only admission decided on, that
 * admission's figures and verdict, and -- kept apart -- the BRT candidate (dry_preflight) with its
 * comparison against the production path. The legacy fields and device_budgets version 1 are not
 * this file's: they stay exactly as plan_figures_json writes them.
 *
 * WHAT IS EMITTED. Every value is a typed fact handed in, or arithmetic on facts handed in:
 *   - A byte figure or count is a known integer in [0, 2^53), or null with a reason code in
 *     `unknown[]`. Sentinels (-1, a 0 meaning "not read") never appear: a Fact that is not known
 *     is null, and --max-model-len's 0 (the model's training context) is null with
 *     model-training-context.
 *   - Nothing is read from the machine, the clock or a file here. The snapshot is the caller's
 *     (SnapshotFacts); a figure the caller did not read stays null. vram_free is null with
 *     vram-not-read unless the caller hands a reading.
 *   - The engine's verdict (EngineVerdict: plan-only admission, stage, limiting resource, the
 *     admission's own charges and floor) fills `verdict` and `host`. The candidate (DryPlan) and
 *     its comparison fill only `candidate`. Neither is derived from the other.
 *   - The KV-stream host mirror is never a figure. Where the facts say it is not recorded
 *     (EngineFacts::kv_mirror Unrecorded: KV streaming is possible) host.kv_mirror_pins is listed
 *     in `unknown[]` with pin-not-recorded, whether or not there is a candidate, and the candidate's
 *     own candidate.kv_mirror_pins with it. Unmeasured driver host staging follows the same rule
 *     for host.generator_staging_pins and candidate.generator_staging_pins.
 *   - Agreement is never inferred: `candidate.agree` and `difference` are compare()'s, computed
 *     here from the ReferenceVerdict the caller hands in. No reference: `candidate` is null with
 *     not-compared. A candidate refused before the ledger was asked (not-planned, store-unknown,
 *     and the other adapter refusals) is null with that code.
 *   - Requested values come only from a requested copy of the settings. When none was captured
 *     (EngineFacts::has_requested false, or the same object as the effective one) every requested
 *     setting, the requested layout and every `changed` are null with requested-not-captured,
 *     never copied from the effective ones.
 *   - Only a recorded fit change from the requested to the final value earns busy-card-fit.
 *     Other changes are startup-resolution. An unchanged setting has no attribution.
 *   - `source` is mapped from Config::given through a closed table: "" and "derived from ..."
 *     -> default-or-resolved, "command line" -> cli, an environment variable's name -> environment.
 *     Any other value is null with source-unrecognized; the given text is never copied.
 *
 * PRIVACY. Identity is labels only: the model through model_label (a .rad's file name, or a
 * repository id "owner/name"), the profile's file name, the revision and served name. A label
 * outside [A-Za-z0-9._+-] (and one '/' inside a model repository id) is withheld: null with
 * label-withheld. Free text (the engine's refusal text, the busy-card notice, compare()'s
 * difference) is display-only and is emitted only when it is printable ASCII of at most 512
 * bytes with none of \ / % $ ~ @ = ` ; otherwise null with text-withheld. No path, directory,
 * credential, environment value or Config::given text is ever copied. EngineFacts carries no
 * credential at all (no api key), so none can reach the report.
 *
 * REFUSED, NOT WRITTEN. The whole report is refused (PlanReport::ok false, `json` empty, a code
 * and a text that echo no input text) when a fact is malformed or the facts contradict each other:
 *   inputs-refused      engine_inputs(facts) refused (its code is named)
 *   candidate-mismatch  the DryPlan was not planned from these facts: to_request is run again on
 *                       engine_inputs(facts) and the candidate's layouts, per-rank costs, host
 *                       figures, refusal or ledger verdict, or unknowns differ from it
 *   invalid             a negative figure or count, a Fact known with a reason or unknown without
 *                       one, a code or reason outside [a-z0-9-], a setting key the plan does not
 *                       report, a snapshot card twice or on no planned rank, an unknown
 *                       reference path
 *   overflow            a figure or sum at or past 2^53
 *   time-invalid        captured or snapshot times outside 1970..9999, or not ordered
 *                       from <= to <= captured
 *   inconsistent        the facts disagree: a verdict that admits with a code, text or limiting
 *                       resource, or refuses without a code; an admission with a shortfall, or a
 *                       host-floor refusal without one; Available above total RAM; the engine's
 *                       recorded plan figures (plan_fig_: admitted, the refusal's [code], avail,
 *                       proc_cap) against the verdict and the snapshot; a snapshot card on another
 *                       bus than its rank; charges whose pins are said complete (pins_lower_bound
 *                       false) with unrecorded KV-stream mirror or generator staging pins
 * The caller then writes no plan_report and the legacy file is unchanged.
 *
 * Pure: no lock, clock, OS call, HIP, file or JSON parser. The tests (brt_plan_test) parse every
 * output with the tree's rad::Json and check it strictly. Nothing outside the tests calls it yet.
 */
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "brt/plan.h"

namespace brl::brt {

inline constexpr const char* kPlanReportName = "brilliance.plan-report";
inline constexpr int kPlanReportMajor = 1;
inline constexpr int kPlanReportMinor = 0;

/* A figure that was read or was not. Known: `value` in [0, 2^53) and `reason` empty. Not known:
 * `reason` a code ([a-z0-9-], e.g. os-memory-query-failed, unbounded) and `value` ignored. */
struct Fact {
    bool         known = false;
    std::int64_t value = 0;
    std::string  reason;
};

struct BoolFact {
    bool        known = false;
    bool        value = false;
    std::string reason;
};

/* One card as the engine's host probe saw it, by the rank it serves. `bdf` is dev_pci_address's
 * "dddd:bb:dd.f", read strictly by read_card; one not read is null with read_card's reason. */
struct SnapshotCard {
    int          rank = -1;
    std::string  bdf;
    BoolFact     integrated;
    Fact         vram;              /* the card's dedicated VRAM */
    Fact         other_processes;   /* VRAM other processes held (vram_others_read_) */
    Fact         vram_free;         /* a live free-VRAM reading; none today: vram-not-read */
};

/* The hb snapshot the plan-only admission decided on, with the system-clock stamps the producer
 * took around that probe (hb::Snapshot::taken_ns is a steady clock and is not used). */
struct SnapshotFacts {
    bool         times_known = false;   /* false: from_utc and to_utc null, snapshot-time-not-recorded */
    std::int64_t from_unix_ms = 0, to_unix_ms = 0;
    Fact         ram_total, ram_available;
    Fact         visible_cards, shared_budget, proc_pin_cap;
    std::vector<SnapshotCard> cards;
};

enum class ReportCommand { EstimateGpuMemory, PlanOnly };          /* radiance --estimate-gpu-memory | --plan-only */
enum class VerdictStage { BeforeThePools, FromThePlans };            /* the engine's two admissions */
enum class LimitingResource { NotRecorded, HostRam, PinCap, Commit, JobObject, Vram };

/* The engine admission's own figures (host_admit's HostAdmitIn): pins, pageable (the RAM store and
 * the relayout inputs), the loader and system allowance and the floor it kept. `pins_lower_bound`:
 * the admission omitted pins such as checkpoint slots, host arenas, a KV-stream mirror or
 * generator host staging. When charges are unknown, the charges, floor, required_available
 * and shortfall are null with charges-not-recorded. */
struct EngineCharges {
    bool         known = false;
    std::int64_t pinned = 0, pageable = 0, misc = 0, floor = 0;
    bool         pins_lower_bound = false;
};

/* Values immediately before and after a fit step. Booleans use 0 or 1. */
struct FitChange {
    std::string key;
    std::int64_t before, after;
};

/* The engine's own plan-only verdict -- the authority the report states, apart from the
 * candidate. `code` is the hb reason code of a refusal ("" when admitted); `text` the engine's
 * refusal text (display only). Save fit changes at the call site, before subsequent startup
 * resolution can alter them. The optional notice is display text only. */
struct EngineVerdict {
    ReportCommand    command = ReportCommand::EstimateGpuMemory;
    bool             ok = false;
    std::string      code;
    VerdictStage     stage = VerdictStage::BeforeThePools;
    std::string      text;
    LimitingResource limiting = LimitingResource::NotRecorded;
    EngineCharges    charges;
    std::vector<FitChange> fit_changes;
    std::string      fit_notice;
};

/* The report, or why none is written. `json` is the plan_report object, compact, no trailing
 * newline, empty when !ok. `text` names the refused field, never an input's text. */
struct PlanReport {
    bool        ok = false;
    std::string code;
    std::string text;
    std::string json;
};

/* The plan_report 1.0 object for one plan-only process.
 *   facts      the engine view as values (engine_facts); engine_inputs(facts) is taken here, so
 *              the identity, settings, figures and cards are the conversion's own
 *   candidate  dry_preflight (or dry_plan) on engine_inputs(facts) and a captured Capacity
 *   reference  reference_recorded for a capture, production_reference for a dry replay; null: not compared
 *   captured_unix_ms  the system clock when the figures file is written */
PlanReport plan_report_json(const EngineFacts& facts, const DryPlan& candidate, const ReferenceVerdict* reference,
                            const SnapshotFacts& snapshot, const EngineVerdict& verdict,
                            std::int64_t captured_unix_ms);

}  // namespace brl::brt
