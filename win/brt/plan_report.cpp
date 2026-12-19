/* plan_report.cpp -- Brilliance Runtime (BRT) W2: the plan report (plan_report.h).
 *
 * Writes the brilliance.plan-report 1.0 object from typed facts. Nothing is decided here that
 * plan.cpp decides: the conversion is engine_inputs, the agreement is compare(). This file checks
 * the facts against each other, maps them onto the contract's fields once, and writes the JSON
 * by hand, as plan_figures_json does (core/ppc/advise.cpp), so it needs no JSON library. */
#include "brt/plan_report.h"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <initializer_list>
#include <iterator>
#include <utility>

namespace brl::brt {
namespace {

/* The largest integer a JSON reader holds exactly (Desktop reads byte figures in [0, 2^53)). */
constexpr std::int64_t kMaxJsonInt = (std::int64_t{1} << 53) - 1;
/* 9999-12-31T23:59:59.999Z. */
constexpr std::int64_t kMaxUnixMs = 253402300799999;

/* ------------------------------------------------------------------ the writer */

std::string jstr(const std::string& v) {
    std::string o = "\"";
    for (const char c : v) {
        if (c == '"' || c == '\\') {
            o += '\\';
            o += c;
        } else if (static_cast<unsigned char>(c) < 0x20) {
            char b[8];
            std::snprintf(b, sizeof b, "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
            o += b;
        } else {
            o += c;
        }
    }
    return o + "\"";
}
std::string jnum(std::int64_t v) { return std::to_string(static_cast<long long>(v)); }
std::string jbool(bool b) { return b ? "true" : "false"; }
const std::string kNull = "null";

using Members = std::vector<std::pair<const char*, std::string>>;

std::string object(const Members& m) {
    std::string s = "{";
    for (std::size_t i = 0; i < m.size(); ++i) s += (i ? "," : "") + jstr(m[i].first) + ":" + m[i].second;
    return s + "}";
}

std::string array(const std::vector<std::string>& items) {
    std::string s = "[";
    for (std::size_t i = 0; i < items.size(); ++i) s += (i ? "," : "") + items[i];
    return s + "]";
}

/* ------------------------------------------------------------------ what may be written */

bool is_alnum(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9'); }

/* A reason or verdict code: [a-z0-9-], 1..64 bytes. */
bool code_ok(const std::string& s) {
    if (s.empty() || s.size() > 64) return false;
    for (const char c : s)
        if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-')) return false;
    return true;
}

/* A field name a plan.cpp unknown carries ("ranks[0].vram", "cards[pci-bus:3].vram_free"). */
bool field_ok(const std::string& s) {
    if (s.empty() || s.size() > 128) return false;
    for (const char c : s)
        if (!(is_alnum(c) || c == '_' || c == '.' || c == '[' || c == ']' || c == ':' || c == '-')) return false;
    return true;
}

/* A label: [A-Za-z0-9._+-], no leading dot, at most 200 bytes; with `repo`, one inner '/' (a
 * repository id "owner/name"). No drive, backslash, colon, '@' or whitespace can pass. */
bool label_ok(const std::string& s, bool repo) {
    if (s.empty() || s.size() > 200 || s.front() == '.') return false;
    int slashes = 0;
    for (const char c : s) {
        if (is_alnum(c) || c == '.' || c == '_' || c == '+' || c == '-') continue;
        if (c == '/' && repo) {
            ++slashes;
            continue;
        }
        return false;
    }
    return slashes == 0 || (slashes == 1 && s.front() != '/' && s.back() != '/');
}

/* Display text: printable ASCII, at most 512 bytes, none of the characters a path, a URL, an
 * environment reference or a credential needs. */
bool text_ok(const std::string& s) {
    if (s.size() > 512) return false;
    for (const char c : s) {
        if (c < 0x20 || c > 0x7e) return false;
        switch (c) {
        case '\\': case '/': case '%': case '$': case '~': case '@': case '=': case '`': return false;
        default: break;
        }
    }
    return true;
}

/* An environment variable's name, as Config::given records one: [A-Z_][A-Z0-9_]*. */
bool env_name(const std::string& s) {
    if (s.empty() || s.size() > 128 || (s[0] >= '0' && s[0] <= '9')) return false;
    for (const char c : s)
        if (!((c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_')) return false;
    return true;
}

/* Config::given's value onto the contract's sources; nullptr when the value is not recognized. */
const char* source_of(const std::string& key, const std::string& given) {
    if (given.empty() || given.rfind("derived from ", 0) == 0) return "default-or-resolved";
    if (given == "command line") return "cli";
    if (env_name(given)) return "environment";
    // Fleet records an environment override as "environment (NAME)" and a model
    // option as its YAML key path. Neither the name nor the path goes in the report.
    if (given.starts_with("environment (") && given.ends_with(')') &&
        env_name(given.substr(13, given.size() - 14))) return "environment";
    if (key.starts_with("--") && key.size() > 2) {
        const auto flag = key.substr(2);
        if (given == "server." + flag || given == "memory." + flag ||
            (given.starts_with("models.") && given.size() > 8 + flag.size() &&
             given.ends_with("." + flag))) return "profile";
    }
    return nullptr;
}

/* "YYYY-MM-DDTHH:MM:SS.mmmZ" for milliseconds since 1970 (civil_from_days, proleptic Gregorian). */
std::string utc_text(std::int64_t ms) {
    const std::int64_t secs = ms / 1000, milli = ms % 1000;
    std::int64_t days = secs / 86400;
    const std::int64_t sod = secs % 86400;
    days += 719468;
    const std::int64_t era = days / 146097;
    const std::int64_t doe = days - era * 146097;
    const std::int64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    const std::int64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const std::int64_t mp = (5 * doy + 2) / 153;
    const std::int64_t d = doy - (153 * mp + 2) / 5 + 1;
    const std::int64_t m = mp < 10 ? mp + 3 : mp - 9;
    const std::int64_t y = yoe + era * 400 + (m <= 2 ? 1 : 0);
    char b[32];
    std::snprintf(b, sizeof b, "%04lld-%02lld-%02lldT%02lld:%02lld:%02lld.%03lldZ", static_cast<long long>(y),
                  static_cast<long long>(m), static_cast<long long>(d), static_cast<long long>(sod / 3600),
                  static_cast<long long>(sod / 60 % 60), static_cast<long long>(sod % 60),
                  static_cast<long long>(milli));
    return b;
}

bool time_ok(std::int64_t ms) { return ms >= 0 && ms <= kMaxUnixMs; }

/* The code inside the engine's "host memory check [code]: ..." text, or "" when it has none. */
std::string bracket_code(const std::string& why) {
    const auto a = why.find('[');
    if (a == std::string::npos) return "";
    const auto b = why.find(']', a);
    return b == std::string::npos || b <= a + 1 ? "" : why.substr(a + 1, b - a - 1);
}

/* ------------------------------------------------------------------ the settings table */

enum class Unit { Count, Bool, Tokens, MiB };

struct SettingKind {
    const char* key;
    Unit        unit;
};
/* kPlanSettingKeys, in its order, with each value's type. */
constexpr SettingKind kSettingKinds[] = {
    {"--tp", Unit::Count},          {"--process-per-card", Unit::Bool}, {"--max-model-len", Unit::Tokens},
    {"--max-num-seqs", Unit::Count}, {"--host-pool-mib", Unit::MiB},    {"--expert-ram-mib", Unit::MiB},
    {"--weights-disk-tier", Unit::Bool}, {"--weights-file-relayout", Unit::Bool},
    {"--prefix-cache-mib", Unit::MiB}, {"--vram-weights-mib", Unit::MiB}, {"--vram-kv-mib", Unit::MiB}};
static_assert(std::size(kSettingKinds) == std::size(kPlanSettingKeys));

const char* unit_name(Unit u) {
    switch (u) {
    case Unit::Count: return "count";
    case Unit::Bool: return "bool";
    case Unit::Tokens: return "tokens";
    case Unit::MiB: return "mib";
    }
    return "";
}

/* The typed value of setting `i` (a bool as 0 or 1). */
std::int64_t setting_value(const SettingsFacts& s, std::size_t i) {
    switch (i) {
    case 0: return s.tp;
    case 1: return s.process_per_card ? 1 : 0;
    case 2: return s.max_ctx;
    case 3: return s.max_seqs;
    case 4: return s.host_pool_total_mib;
    case 5: return s.expert_ram_mib;
    case 6: return s.weights_disk_tier ? 1 : 0;
    case 7: return s.weights_file_relayout ? 1 : 0;
    case 8: return s.prefix_cache_mib;
    case 9: return s.vram_weights_mib;
    case 10: return s.vram_kv_mib;
    default: return 0;
    }
}

const char* command_name(ReportCommand c) {
    return c == ReportCommand::PlanOnly ? "radiance --plan-only" : "radiance --estimate-gpu-memory";
}
const char* stage_name(VerdictStage s) {
    return s == VerdictStage::FromThePlans ? "from-the-plans" : "before-the-pools";
}
const char* resource_name(LimitingResource r) {
    switch (r) {
    case LimitingResource::HostRam: return "host-ram";
    case LimitingResource::PinCap: return "pin-cap";
    case LimitingResource::Commit: return "commit";
    case LimitingResource::JobObject: return "job-object";
    case LimitingResource::Vram: return "vram";
    case LimitingResource::NotRecorded: break;
    }
    return "";
}

bool same_layout(const Layout& a, const Layout& b) {
    return a.shape == b.shape && a.world == b.world && a.ranks == b.ranks;
}

/* ------------------------------------------------------------------ the build */

struct Build {
    std::string code, text;
    std::vector<std::pair<std::string, std::string>> unknown;   /* field, reason, in emission order */

    bool fail(const char* c, const std::string& t) {
        if (code.empty()) {
            code = c;
            text = t;
        }
        return false;
    }
    void unknown_field(const std::string& field, const std::string& reason) { unknown.emplace_back(field, reason); }

    bool number(std::int64_t v, const std::string& field, std::string* out) {
        if (v < 0) return fail("invalid", field + " is negative");
        if (v > kMaxJsonInt) return fail("overflow", field + " is at or past 2^53");
        *out = jnum(v);
        return true;
    }
    bool sum(std::initializer_list<std::int64_t> parts, const std::string& field, std::int64_t* out) {
        std::int64_t s = 0;
        for (const auto v : parts) {
            if (v < 0) return fail("invalid", field + " has a negative part");
            if (v > kMaxJsonInt - s) return fail("overflow", field + " is at or past 2^53");
            s += v;
        }
        *out = s;
        return true;
    }
    bool fact(const Fact& f, const std::string& field, std::string* out) {
        if (f.known) {
            if (!f.reason.empty()) return fail("invalid", field + " is known and carries a reason");
            return number(f.value, field, out);
        }
        if (!code_ok(f.reason)) return fail("invalid", field + " is not known and has no valid reason code");
        unknown_field(field, f.reason);
        *out = kNull;
        return true;
    }
    bool boolean(const BoolFact& f, const std::string& field, std::string* out) {
        if (f.known) {
            if (!f.reason.empty()) return fail("invalid", field + " is known and carries a reason");
            *out = jbool(f.value);
            return true;
        }
        if (!code_ok(f.reason)) return fail("invalid", field + " is not known and has no valid reason code");
        unknown_field(field, f.reason);
        *out = kNull;
        return true;
    }
    /* A label, or null: "" is not given (null, listed only when `required`); unsafe is withheld. */
    std::string label(const std::string& s, bool repo, bool required, const std::string& field) {
        if (s.empty()) {
            if (required) unknown_field(field, "not-recorded");
            return kNull;
        }
        if (!label_ok(s, repo)) {
            unknown_field(field, "label-withheld");
            return kNull;
        }
        return jstr(s);
    }
    /* Display text, or null: "" stays "" when `empty_is_value`, else null; unsafe is withheld. */
    std::string text_value(const std::string& s, bool empty_is_value, const std::string& field) {
        if (s.empty()) return empty_is_value ? jstr(s) : kNull;
        if (!text_ok(s)) {
            unknown_field(field, "text-withheld");
            return kNull;
        }
        return jstr(s);
    }
};

std::string layout_json(const Layout& l) {
    return object({{"shape", jstr(l.shape)}, {"world", jnum(l.world)}, {"ranks", jnum(l.ranks)}});
}

bool layout_ok(const Layout& l) {
    return (l.shape == "one" || l.shape == "ppc") && l.world >= 1 && l.ranks >= 1 && l.world <= 4096 &&
           l.ranks <= l.world;
}

bool same_unknown(const Unknown& a, const Unknown& b) { return a.field == b.field && a.reason == b.reason; }

bool same_cost(const TierCost& a, const TierCost& b) {
    return a.rank == b.rank && a.card == b.card && a.pinned == b.pinned && a.pageable == b.pageable &&
           a.misc == b.misc && a.vram_committed == b.vram_committed && a.tier_vram == b.tier_vram &&
           a.tier_pool == b.tier_pool && a.tier_ram == b.tier_ram && a.tier_drive == b.tier_drive &&
           a.tier_mapped == b.tier_mapped && a.vram_known == b.vram_known && a.store_bytes == b.store_bytes &&
           a.store_known == b.store_known && a.vram_pools == b.vram_pools && a.vram_pools_known == b.vram_pools_known;
}

/* The DryPlan against the one these inputs make: to_request (plan.cpp, pure) is run again on them
 * and the candidate must hold its layouts, costs, host figures and refusal exactly, its unknowns
 * as dry_engine orders them (the conversion's, the request's, then one per unverified card), and,
 * when the request was built, the ledger's verdict. "" when it matches. `pre_ledger`: the request
 * was refused before the ledger was asked. */
std::string candidate_differs(const EngineInputs& in, const DryPlan& c, bool* pre_ledger) {
    DryPlan probe;
    const bool built = to_request(in.view(), &probe);
    *pre_ledger = !built;
    if (!same_layout(c.requested, probe.requested)) return "its requested layout";
    if (!same_layout(c.effective, probe.effective)) return "its effective layout";
    if (c.tiers.size() != probe.tiers.size()) return "its ranks";
    for (std::size_t i = 0; i < c.tiers.size(); ++i)
        if (!same_cost(c.tiers[i], probe.tiers[i])) return "rank " + std::to_string(probe.tiers[i].rank) + "'s costs";
    if (c.process_pins != probe.process_pins || c.store_budget != probe.store_budget ||
        c.store_planned != probe.store_planned || c.store_planned_known != probe.store_planned_known ||
        c.store_experts != probe.store_experts || c.store_charged != probe.store_charged ||
        c.pins_lower_bound != probe.pins_lower_bound || c.vram_unrecorded != probe.vram_unrecorded)
        return "its host figures";
    const auto& cards = c.admission.unverified_cards;
    const auto& reasons = c.admission.unverified_reasons;
    if (!built) {
        if (c.ok || !c.admission.code.empty() || c.code != probe.code || c.text != probe.text) return "its refusal";
    } else {
        if (c.ok != c.admission.ok || c.code != c.admission.code) return "its verdict";
        if (cards.size() != reasons.size()) return "its unverified cards";
    }
    const std::size_t head = in.unknowns.size(), mid = probe.unknowns.size(), tail = built ? cards.size() : 0;
    if (c.unknowns.size() != head + mid + tail) return "its unknowns";
    for (std::size_t i = 0; i < head; ++i)
        if (!same_unknown(c.unknowns[i], in.unknowns[i])) return "its unknowns";
    for (std::size_t i = 0; i < mid; ++i)
        if (!same_unknown(c.unknowns[head + i], probe.unknowns[i])) return "its unknowns";
    for (std::size_t i = 0; i < tail; ++i) {
        const Unknown& u = c.unknowns[head + mid + i];
        const std::string want = cards[i] < 0 ? std::string("cards[unidentified].vram_free")
                                              : "cards[pci-bus:" + std::to_string(cards[i]) + "].vram_free";
        if (u.field != want || u.reason != reasons[i]) return "its unknowns";
    }
    return "";
}

/* A plan.cpp field of the candidate's own unknowns that is a card's free VRAM: carried by
 * candidate.unverified_cards, not repeated. */
bool card_vram_field(const std::string& field) {
    return field.rfind("cards[", 0) == 0 && field.size() > 10 &&
           field.compare(field.size() - 10, 10, ".vram_free") == 0;
}

}  // namespace

PlanReport plan_report_json(const EngineFacts& facts, const DryPlan& candidate, const ReferenceVerdict* reference,
                            const SnapshotFacts& snapshot, const EngineVerdict& verdict,
                            std::int64_t captured_unix_ms) {
    PlanReport out;
    Build b;
    auto refused = [&]() {
        out.ok = false;
        out.code = b.code;
        out.text = b.text;
        out.json.clear();
        return out;
    };

    /* The conversion, the one the candidate was planned from. */
    const EngineInputs in = engine_inputs(facts);
    if (!in.ok) {
        b.fail("inputs-refused",
               "engine_inputs refused the facts [" + (code_ok(in.code) ? in.code : "unrecognized") + "]");
        return refused();
    }
    const auto& fig = in.figures;
    const Layout effective{fig.shape, fig.world, static_cast<int>(fig.ranks.size())};
    if (!layout_ok(effective)) {
        b.fail("invalid", "the effective layout");
        return refused();
    }
    if (fig.ranks.size() != facts.ranks.size() || fig.ranks.size() != in.cards.size() ||
        in.settings.size() != std::size(kSettingKinds)) {
        b.fail("inconsistent", "the conversion's ranks or settings");
        return refused();
    }
    const bool requested_known = facts.has_requested && !facts.same_settings;

    /* ---- times */
    if (!time_ok(captured_unix_ms)) {
        b.fail("time-invalid", "captured_utc");
        return refused();
    }
    if (snapshot.times_known &&
        (!time_ok(snapshot.from_unix_ms) || !time_ok(snapshot.to_unix_ms) ||
         snapshot.from_unix_ms > snapshot.to_unix_ms || snapshot.to_unix_ms > captured_unix_ms)) {
        b.fail("time-invalid", "snapshot.from_utc and snapshot.to_utc");
        return refused();
    }

    /* ---- the verdict's own shape, before anything is written */
    if (verdict.ok) {
        if (!verdict.code.empty() || !verdict.text.empty() || verdict.limiting != LimitingResource::NotRecorded) {
            b.fail("inconsistent", "verdict: an admission carries a code, a text or a limiting resource");
            return refused();
        }
    } else if (!code_ok(verdict.code)) {
        b.fail(verdict.code.empty() ? "inconsistent" : "invalid", "verdict.code");
        return refused();
    }
    // A later startup adjustment must not inherit the reason for an earlier value.
    const FitChange* changes[std::size(kSettingKinds)] = {};
    for (const auto& change : verdict.fit_changes) {
        const auto* kind = std::find_if(std::begin(kSettingKinds), std::end(kSettingKinds),
                                        [&](const SettingKind& s) { return change.key == s.key; });
        if (kind == std::end(kSettingKinds) || changes[kind - kSettingKinds] ||
            change.before == change.after || change.before < 0 || change.after < 0 ||
            (kind->unit == Unit::Bool && (change.before > 1 || change.after > 1))) {
            b.fail("invalid", "invalid or repeated fit change");
            return refused();
        }
        changes[kind - kSettingKinds] = &change;
    }

    /* ---- the engine's recorded figures (plan_fig_) against the verdict and the snapshot */
    if (const rad::ppc::PlanFigures* rec = facts.recorded) {
        if (rec->admitted != verdict.ok) {
            b.fail("inconsistent", "the recorded plan figures' admitted is not the verdict's");
            return refused();
        }
        const std::string rc = bracket_code(rec->refusal);
        if (!rc.empty() && rc != verdict.code) {
            b.fail("inconsistent", "the recorded refusal's code is not the verdict's");
            return refused();
        }
        const auto agrees = [](std::int64_t recorded, const Fact& f) {
            return recorded < 0 ? !f.known : (f.known && f.value == recorded);
        };
        if (!agrees(rec->avail, snapshot.ram_available)) {
            b.fail("inconsistent", "snapshot.ram.available is not the recorded plan figures' avail");
            return refused();
        }
        if (!agrees(rec->proc_cap, snapshot.proc_pin_cap)) {
            b.fail("inconsistent", "snapshot.pin.proc_pin_cap is not the recorded plan figures' proc_cap");
            return refused();
        }
    }

    /* ---- the candidate against the inputs */
    bool pre_ledger = false;
    {
        const std::string d = candidate_differs(in, candidate, &pre_ledger);
        if (!d.empty()) {
            b.fail("candidate-mismatch", "the candidate was not planned from these facts: " + d);
            return refused();
        }
        if (!candidate.code.empty() && !code_ok(candidate.code)) {
            b.fail("invalid", "candidate.code");
            return refused();
        }
    }
    if (reference && !(reference->path.empty() || reference->path == "host-admission" ||
                       reference->path == "staging-only" || reference->path == "none")) {
        b.fail("invalid", "the reference's path");
        return refused();
    }

    Members top;
    top.emplace_back("schema", object({{"name", jstr(kPlanReportName)},
                                       {"major", jnum(kPlanReportMajor)},
                                       {"minor", jnum(kPlanReportMinor)}}));
    top.emplace_back("units", object({{"memory", jstr("bytes")}, {"time", jstr("utc-iso8601-ms")}}));
    top.emplace_back("captured_utc", jstr(utc_text(captured_unix_ms)));
    top.emplace_back("producer", object({{"command", jstr(command_name(verdict.command))},
                                         {"plan_only", "true"},
                                         {"reserves", "false"},
                                         {"grants", "false"}}));

    /* ---- identity: labels only */
    top.emplace_back("identity",
                     object({{"model", b.label(model_label(in.identity.model), true, true, "identity.model")},
                             {"revision", b.label(in.identity.revision, false, false, "identity.revision")},
                             {"served_name", b.label(in.identity.served_name, true, false, "identity.served_name")},
                             {"profile", b.label(model_label(in.identity.profile), false, true, "identity.profile")}}));

    /* ---- the snapshot */
    {
        Members s;
        s.emplace_back("source", jstr("engine-host-probe"));
        if (snapshot.times_known) {
            s.emplace_back("from_utc", jstr(utc_text(snapshot.from_unix_ms)));
            s.emplace_back("to_utc", jstr(utc_text(snapshot.to_unix_ms)));
        } else {
            b.unknown_field("snapshot.from_utc", "snapshot-time-not-recorded");
            b.unknown_field("snapshot.to_utc", "snapshot-time-not-recorded");
            s.emplace_back("from_utc", kNull);
            s.emplace_back("to_utc", kNull);
        }
        std::string total, avail, visible, shared, cap;
        if (!b.fact(snapshot.ram_total, "snapshot.ram.total", &total) ||
            !b.fact(snapshot.ram_available, "snapshot.ram.available", &avail) ||
            !b.fact(snapshot.visible_cards, "snapshot.pin.visible_cards", &visible) ||
            !b.fact(snapshot.shared_budget, "snapshot.pin.shared_budget", &shared) ||
            !b.fact(snapshot.proc_pin_cap, "snapshot.pin.proc_pin_cap", &cap))
            return refused();
        if (snapshot.ram_total.known && snapshot.ram_available.known &&
            snapshot.ram_available.value > snapshot.ram_total.value) {
            b.fail("inconsistent", "snapshot.ram.available is more than snapshot.ram.total");
            return refused();
        }
        s.emplace_back("ram", object({{"total", total}, {"available", avail}}));
        s.emplace_back("pin", object({{"visible_cards", visible}, {"shared_budget", shared}, {"proc_pin_cap", cap}}));
        std::vector<std::string> cards;
        std::vector<int> seen;
        for (std::size_t i = 0; i < snapshot.cards.size(); ++i) {
            const SnapshotCard& c = snapshot.cards[i];
            const std::string at = "snapshot.cards[" + std::to_string(i) + "]";
            std::size_t ri = 0;
            while (ri < fig.ranks.size() && fig.ranks[ri].rank != c.rank) ++ri;
            if (ri == fig.ranks.size()) {
                b.fail("invalid", at + " is on no rank of the plan");
                return refused();
            }
            if (std::find(seen.begin(), seen.end(), c.rank) != seen.end()) {
                b.fail("invalid", at + " names a rank twice");
                return refused();
            }
            seen.push_back(c.rank);
            const CardRead read = read_card(c.bdf);
            std::string id = kNull, bdf = kNull;
            if (read.bus >= 0) {
                if (in.cards[ri].card >= 0 && in.cards[ri].card != read.bus) {
                    b.fail("inconsistent", at + " is on another bus than its rank");
                    return refused();
                }
                id = jstr("pci-bus:" + std::to_string(read.bus));
                bdf = jstr(c.bdf);
            } else {
                b.unknown_field(at + ".id", read.reason);
                b.unknown_field(at + ".bdf", read.reason);
            }
            std::string integrated, vram, others, vfree;
            if (!b.boolean(c.integrated, at + ".integrated", &integrated) || !b.fact(c.vram, at + ".vram", &vram) ||
                !b.fact(c.other_processes, at + ".other_processes", &others) ||
                !b.fact(c.vram_free, at + ".vram_free", &vfree))
                return refused();
            cards.push_back(object({{"rank", jnum(c.rank)},
                                    {"id", id},
                                    {"bdf", bdf},
                                    {"integrated", integrated},
                                    {"vram", vram},
                                    {"other_processes", others},
                                    {"vram_free", vfree}}));
        }
        s.emplace_back("cards", array(cards));
        top.emplace_back("snapshot", object(s));
    }

    /* ---- layouts: the requested one only from a requested copy */
    {
        const bool changed = (in.requested.shape != effective.shape) || (in.requested.ranks != effective.ranks) ||
                             (in.requested.world != effective.world);
        std::string req = kNull, chg = kNull;
        if (requested_known) {
            if (!layout_ok(in.requested)) {
                b.fail("invalid", "layout.requested");
                return refused();
            }
            req = layout_json(in.requested);
            chg = jbool(changed);
        } else {
            b.unknown_field("layout.requested", "requested-not-captured");
            b.unknown_field("layout.changed", "requested-not-captured");
        }
        top.emplace_back("layout",
                         object({{"requested", req}, {"effective", layout_json(effective)}, {"changed", chg}}));
    }

    /* ---- settings, typed */
    bool superseded = false;
    {
        if (!requested_known) {
            b.unknown_field("settings[*].requested", "requested-not-captured");
            b.unknown_field("settings[*].changed", "requested-not-captured");
        }
        std::vector<std::string> rows;
        for (std::size_t i = 0; i < std::size(kSettingKinds); ++i) {
            const SettingKind& k = kSettingKinds[i];
            const Setting& st = in.settings[i];
            const std::string at = "settings[" + std::to_string(i) + "]";
            if (st.key != k.key) {
                b.fail("inconsistent", at + " is not " + k.key);
                return refused();
            }
            auto value = [&](const SettingsFacts& s, const char* which, std::string* o) {
                const std::int64_t v = setting_value(s, i);
                if (k.unit == Unit::Bool) {
                    *o = jbool(v != 0);
                    return true;
                }
                if (k.unit == Unit::Tokens && v == 0) {   /* 0: the model's training context */
                    b.unknown_field(at + "." + which, "model-training-context");
                    *o = kNull;
                    return true;
                }
                return b.number(v, at + "." + which, o);
            };
            std::string req = kNull, eff, changed = kNull, changed_by = kNull;
            if (!value(facts.effective, "effective", &eff)) return refused();
            const auto* fit = changes[i];
            const bool by_fit = fit && requested_known && fit->before == setting_value(facts.requested, i) &&
                                fit->after == setting_value(facts.effective, i);
            if (fit && !by_fit) superseded = true;
            if (requested_known) {
                if (!value(facts.requested, "requested", &req)) return refused();
                const bool ch = setting_value(facts.requested, i) != setting_value(facts.effective, i);
                changed = jbool(ch);
                if (ch) changed_by = jstr(by_fit ? "busy-card-fit" : "startup-resolution");
            }
            std::string source = kNull;
            if (const char* src = source_of(st.key, st.source)) source = jstr(src);
            else b.unknown_field(at + ".source", "source-unrecognized");
            rows.push_back(object({{"key", jstr(k.key)},
                                   {"unit", jstr(unit_name(k.unit))},
                                   {"requested", req},
                                   {"effective", eff},
                                   {"source", source},
                                   {"changed", changed},
                                   {"changed_by", changed_by}}));
        }
        top.emplace_back("settings", array(rows));
    }
    top.emplace_back("fit_notice", superseded ? kNull : b.text_value(verdict.fit_notice, false, "fit_notice"));

    /* ---- ranks: experts by tier, and budgets */
    {
        std::vector<std::string> rows;
        for (std::size_t i = 0; i < fig.ranks.size(); ++i) {
            const auto& r = fig.ranks[i];
            const RankFacts& rf = facts.ranks[i];
            const std::string at = "ranks[" + std::to_string(i) + "]";
            if (rf.rank != r.rank) {
                b.fail("inconsistent", at + "'s facts are another rank's");
                return refused();
            }
            std::string card = kNull;
            if (in.cards[i].card >= 0) {
                card = jstr("pci-bus:" + std::to_string(in.cards[i].card));
            } else {
                const std::string why = read_card(rf.bdf).reason;
                b.unknown_field(at + ".card", code_ok(why) ? why : "card-not-read");
            }
            std::string experts;
            if (r.planned) {
                const std::int64_t bytes[5] = {r.vram, r.pool, r.ram, r.drive, r.mapped};
                const char* names[5] = {"vram", "pool", "ram", "drive", "mapped"};
                Members bm, um;
                for (int t = 0; t < 5; ++t) {
                    std::string bv, uv;
                    if (!b.number(bytes[t], at + ".experts.bytes." + names[t], &bv) ||
                        !b.number(rf.tier_units[t], at + ".experts.units." + names[t], &uv))
                        return refused();
                    bm.emplace_back(names[t], bv);
                    um.emplace_back(names[t], uv);
                }
                experts = object({{"bytes", object(bm)}, {"units", object(um)}});
            } else {
                b.unknown_field(at + ".experts", "not-planned");
                experts = object({{"bytes", kNull}, {"units", kNull}});
            }
            std::string pool, share = kNull, store = kNull, committed = kNull, pools = kNull;
            if (!b.number(r.pool_budget, at + ".budgets.pool", &pool)) return refused();
            if (r.planned) {
                if (!b.number(r.ram_budget, at + ".budgets.ram_share", &share)) return refused();
                const auto st = std::find_if(in.store.begin(), in.store.end(),
                                             [&](const StoreSize& s) { return s.rank == r.rank; });
                if (st != in.store.end() && st->known) {
                    if (!b.number(st->bytes, at + ".budgets.ram_store_allocated", &store)) return refused();
                } else {
                    b.unknown_field(at + ".budgets.ram_store_allocated", "store-size-not-recorded");
                }
            } else {
                b.unknown_field(at + ".budgets.ram_share", "not-planned");
                b.unknown_field(at + ".budgets.ram_store_allocated", "not-planned");
            }
            const auto ve = std::find_if(in.vram.begin(), in.vram.end(),
                                         [&](const VramFigure& v) { return v.rank == r.rank; });
            if (ve != in.vram.end() && ve->known) {
                if (!b.number(ve->bytes, at + ".budgets.vram_committed", &committed)) return refused();
            } else if (r.weights_pool_bytes > 0) {
                std::int64_t total = 0;
                if (!b.sum({r.weights_pool_bytes, r.kv_budget_bytes, r.arena_and_scratch_bytes,
                            r.batch_and_tier_staging_bytes, r.expert_prefetch_bytes},
                           at + ".budgets.vram_committed", &total))
                    return refused();
                committed = jnum(total);
            } else {
                b.unknown_field(at + ".budgets.vram_committed", "vram-figures-not-recorded");
            }
            const auto pe = std::find_if(in.vram_pools.begin(), in.vram_pools.end(),
                                         [&](const VramPools& v) { return v.rank == r.rank; });
            if (pe != in.vram_pools.end() && pe->known) {
                if (!b.number(pe->bytes, at + ".budgets.vram_pools", &pools)) return refused();
            } else {
                b.unknown_field(at + ".budgets.vram_pools", "vram-pools-not-recorded");
            }
            rows.push_back(object({{"rank", jnum(r.rank)},
                                   {"card", card},
                                   {"planned", jbool(r.planned)},
                                   {"experts", experts},
                                   {"budgets", object({{"pool", pool},
                                                       {"ram_share", share},
                                                       {"ram_store_allocated", store},
                                                       {"vram_committed", committed},
                                                       {"vram_pools", pools}})}}));
        }
        top.emplace_back("ranks", array(rows));
    }

    /* ---- host: the engine admission's own figures against the snapshot's Available */
    {
        const EngineCharges& ch = verdict.charges;
        std::string charges = kNull, floor = kNull, required = kNull, shortfall = kNull, lower = kNull;
        std::string avail = kNull;
        bool have_required = false, have_avail = snapshot.ram_available.known;
        std::int64_t req_bytes = 0, short_bytes = 0;
        if (have_avail) avail = jnum(snapshot.ram_available.value);   /* checked with the snapshot */
        else b.unknown_field("host.available", snapshot.ram_available.reason);
        if (ch.known) {
            std::string p, g, m;
            if (!b.number(ch.pinned, "host.charges.pinned", &p) ||
                !b.number(ch.pageable, "host.charges.pageable", &g) ||
                !b.number(ch.misc, "host.charges.misc", &m) || !b.number(ch.floor, "host.floor", &floor) ||
                !b.sum({ch.floor, ch.pinned, ch.pageable, ch.misc}, "host.required_available", &req_bytes))
                return refused();
            charges = object({{"pinned", p}, {"pageable", g}, {"misc", m}});
            required = jnum(req_bytes);
            lower = jbool(ch.pins_lower_bound);
            have_required = true;
        } else {
            for (const char* f : {"host.charges", "host.floor", "host.required_available", "host.pins_lower_bound"})
                b.unknown_field(f, "charges-not-recorded");
        }
        /* The KV-stream host mirror has no figure: where KV streaming is possible it is listed here,
         * whatever the candidate says, and charges said complete beside it are a contradiction. */
        if (in.kv_mirror == KvMirror::Unrecorded) {
            if (ch.known && !ch.pins_lower_bound) {
                b.fail("inconsistent",
                       "the admission's pins are said complete with the KV-stream mirror not recorded");
                return refused();
            }
            b.unknown_field("host.kv_mirror_pins", "pin-not-recorded");
        }
        if (in.generator_staging_unrecorded) {
            if (ch.known && !ch.pins_lower_bound) {
                b.fail("inconsistent",
                       "the admission's pins are said complete with generator host staging not recorded");
                return refused();
            }
            b.unknown_field("host.generator_staging_pins", "pin-not-recorded");
        }
        if (have_required && have_avail) {
            short_bytes = std::max<std::int64_t>(0, req_bytes - snapshot.ram_available.value);
            shortfall = jnum(short_bytes);
            if (verdict.ok && short_bytes > 0) {
                b.fail("inconsistent", "the verdict admits with a host shortfall");
                return refused();
            }
            if (!verdict.ok && verdict.code == "host-floor" && short_bytes == 0) {
                b.fail("inconsistent", "the verdict refuses host-floor with no host shortfall");
                return refused();
            }
        } else {
            b.unknown_field("host.shortfall", have_required ? snapshot.ram_available.reason : "charges-not-recorded");
        }
        top.emplace_back("host", object({{"charges", charges},
                                         {"floor", floor},
                                         {"required_available", required},
                                         {"available", avail},
                                         {"shortfall", shortfall},
                                         {"pins_lower_bound", lower}}));
    }

    /* ---- the engine's verdict */
    {
        std::string limiting = kNull;
        if (!verdict.ok) {
            if (verdict.limiting != LimitingResource::NotRecorded)
                limiting = object({{"resource", jstr(resource_name(verdict.limiting))}, {"code", jstr(verdict.code)}});
            else
                b.unknown_field("verdict.limiting", "limiting-not-recorded");
        }
        top.emplace_back("verdict", object({{"ok", jbool(verdict.ok)},
                                            {"code", jstr(verdict.code)},
                                            {"stage", jstr(stage_name(verdict.stage))},
                                            {"text", b.text_value(verdict.text, true, "verdict.text")},
                                            {"limiting", limiting},
                                            {"estimate_only", "true"}}));
    }

    /* ---- the candidate, apart from the verdict; agreement only from compare() */
    if (!reference) {
        b.unknown_field("candidate", "not-compared");
        top.emplace_back("candidate", kNull);
    } else if (pre_ledger) {
        b.unknown_field("candidate", candidate.code.empty() ? "not-planned" : candidate.code);
        top.emplace_back("candidate", kNull);
    } else {
        const Comparison cmp = compare(*reference, candidate);
        std::vector<std::string> unverified;
        const auto& uc = candidate.admission.unverified_cards;
        const auto& ur = candidate.admission.unverified_reasons;
        for (std::size_t i = 0; i < uc.size(); ++i) {
            if (!code_ok(ur[i])) {
                b.fail("invalid", "candidate.unverified_cards[" + std::to_string(i) + "].reason");
                return refused();
            }
            unverified.push_back(object({{"card", uc[i] < 0 ? kNull : jstr("pci-bus:" + std::to_string(uc[i]))},
                                         {"reason", jstr(ur[i])}}));
        }
        top.emplace_back("candidate",
                         object({{"ok", jbool(candidate.ok)},
                                 {"code", jstr(candidate.code)},
                                 {"reference_path", reference->path.empty() ? kNull : jstr(reference->path)},
                                 {"agree", jbool(cmp.agree)},
                                 {"difference", b.text_value(cmp.difference, true, "candidate.difference")},
                                 {"unverified_cards", array(unverified)}}));
        /* The candidate's own unknowns beyond the conversion's (which name fields above); its
         * unverified cards are carried by unverified_cards. */
        for (std::size_t i = in.unknowns.size(); i < candidate.unknowns.size(); ++i) {
            const Unknown& u = candidate.unknowns[i];
            if (!field_ok(u.field) || !code_ok(u.reason)) {
                b.fail("invalid", "a candidate unknown's field or reason");
                return refused();
            }
            if (!card_vram_field(u.field)) b.unknown_field("candidate." + u.field, u.reason);
        }
    }

    std::vector<std::string> unknown;
    for (const auto& [field, reason] : b.unknown)
        unknown.push_back(object({{"field", jstr(field)}, {"reason", jstr(reason)}}));
    top.emplace_back("unknown", array(unknown));
    top.emplace_back("not_measured", array({jstr("card_vram_in_use"), jstr("card_live_local_budget")}));

    if (!b.code.empty()) return refused();
    out.ok = true;
    out.json = object(top);
    return out;
}

}  // namespace brl::brt
