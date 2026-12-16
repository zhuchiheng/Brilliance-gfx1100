#include "rad_test.h"
#include "oracle/host_budget_legacy.h"
#include "../os/host_budget.h"
#include "../device/pin_ledger.h"

#include <fstream>
#include <map>
#include <stdexcept>

namespace {
namespace hb = rad::hb;
using hb::Bytes;
using hb::Reason;
using hb::State;
constexpr auto gib = legacy::ppc::kGiB;
constexpr auto floor_bytes = legacy::kHostRamFloor;

struct Reviews {
    std::map<std::string, int> hits;
    int cases = 0;

    Reviews() {
        std::ifstream input("differences.txt");
        if (!input) throw std::runtime_error("cannot read differences.txt");
        for (std::string line; std::getline(input, line);) {
            const auto end = line.find(" | ");
            if (end == std::string::npos || end + 3 >= line.size() || !hits.emplace(line.substr(0, end), 0).second)
                throw std::runtime_error("bad or duplicate review: " + line);
        }
    }
    void use(const char* delta) {
        auto found = hits.find(delta);
        if (found == hits.end()) throw std::runtime_error(std::string("unlisted difference: ") + delta);
        ++found->second;
    }
    void expect(bool matches, const char* field) const {
        if (!matches) throw std::runtime_error("grid case " + std::to_string(cases) + ": unexpected " + field);
    }
    void finish() const {
        for (const auto& [delta, count] : hits) {
            if (!count) throw std::runtime_error("stale difference: " + delta);
            std::printf("%d: %s\n", count, delta.c_str());
        }
        std::printf("%d host budget grid cases\n", cases);
    }
};

Bytes reading(int64_t value) { return value < 0 ? Bytes::unknown() : Bytes::known(value); }

struct Profile { int64_t held, pool, store; };
constexpr Profile profiles[] = {
    {0, 18 * gib, 48 * gib},
    {19 * gib, 0, 48 * gib},
    {0, 40 * gib, 36 * gib},
    {0, 64 * gib, 0},
};

struct Devices { int visible, selected; };
constexpr Devices counts[] = {{0, 0}, {1, 1}, {2, 2}, {4, 2}, {4, 4}, {5, 4}};

Bytes expected_cap(Reviews& reviews, int64_t raw, int visible, const char* env) {
    const auto old = legacy::choose_pin_limit(raw, visible, legacy::kPinMarginBytes, env);
    if (!visible) {
        if (raw > 0 || old.from_env) reviews.use("A/G/J.no-devices default-or-override -> unknown");
        return Bytes::unknown();
    }
    if (raw == 0) {
        reviews.use("A/G/J.known-zero raw-no-reading -> zero-cap");
        return Bytes::known(0);
    }
    if (raw < 0 && old.from_env) {
        reviews.use("A/J.missing-with-override override-only -> unknown");
        return Bytes::unknown();
    }
    return reading(old.limit);
}

void check_caps(Reviews& reviews, const hb::Snapshot& machine, int64_t raw, const char* env,
                Bytes expected, Bytes card) {
    const auto result = hb::budget(machine, {});
    const int visible = machine.visible;
    const auto old = legacy::process_pin_limit(raw, -1, visible, env);
    reviews.expect(machine.pin_override_invalid == old.invalid && machine.pin_override == old.requested, "A override");
    reviews.expect(result.proc_pin_cap == expected, "A process limit");
    reviews.expect(result.pin_room == reading(legacy::planner_cap(hb::to_legacy_cap(expected))), "C staging");
    auto plain = machine;
    plain.pin_override = 0;
    const auto predicted = legacy::ppc::one_process_cap(raw, visible);
    if (!visible || raw <= 0)
        reviews.expect(predicted == (raw > 0 ? legacy::choose_pin_limit(raw, 1, legacy::kPinMarginBytes, nullptr).limit : -1),
                       "G pre-correction fallback");
    const auto plain_cap = !visible ? Bytes::unknown() : raw == 0 ? Bytes::known(0) : reading(predicted);
    reviews.expect(hb::budget(plain, {}).proc_pin_cap == plain_cap, "G rank prediction");
    const auto advice = legacy::advise(raw, -1, machine.selected, env);
    reviews.expect(advice.one_cap == legacy::process_pin_limit(raw, -1, std::max(machine.selected, 1), env).limit &&
                   advice.card_cap == legacy::process_pin_limit(raw, -1, 1, env).limit, "J pre-correction caps");
    auto rank = machine;
    rank.visible = rank.selected = 1;
    reviews.expect(hb::budget(rank, {}).proc_pin_cap == card, "J one-card limit");
    if (raw > 0) {
        reviews.expect(reading(advice.card_cap) == card, "J old rank limit");
        if (visible && reading(advice.one_cap) != expected) {
            reviews.expect(visible > machine.selected && expected.v < advice.one_cap, "J divisor");
            reviews.use("J.extra-visible selected-cap -> visible-cap");
        }
    }
}

void check_live_auto_fleet(Reviews& reviews, const hb::Snapshot& machine, Bytes expected, Profile profile) {
    const auto avail = hb::to_legacy_cap(machine.ram_avail);
    const auto limit = hb::to_legacy_cap(expected);
    const auto need = profile.pool ? profile.pool : gib;
    hb::Charges claim;
    claim.pins_new = need;
    claim.pinned_now = profile.held;
    claim.lib_pinned = 3 * gib;
    legacy::PinLedger ledger{profile.held, claim.lib_pinned, legacy::kPinMarginBytes};
    rad::PinLedger runtime{claim.pinned_now, claim.lib_pinned, hb::Policy{}.pin_margin};
    const auto live = runtime.reserve_engine(machine, need, [] { return true; });
    reviews.expect(runtime.engine == claim.pinned_now + (live.ok ? need : 0) && runtime.lib == claim.lib_pinned,
                   "B engine and library balances");
    const auto live_limit = limit < 0 && machine.pin_override ? machine.pin_override : limit;
    const bool physical = legacy::pin_past_physical(need, avail, legacy::kPinPhysReserve);
    const bool engine = ledger.reserve_engine(need, live_limit);
    if (avail < 0) reviews.use("B.missing-available skip-physical -> unknown-ram");
    else if (!physical && !machine.visible) reviews.use("B.no-devices ledger-only -> no-devices");
    const auto live_reason = avail < 0 ? Reason::UnknownRam : physical ? Reason::PhysicalNow :
                             !machine.visible ? Reason::NoDevices : engine ? Reason::None :
                             machine.pin_override && live_limit == machine.pin_override ? Reason::PinOverride : Reason::ProcPinCap;
    reviews.expect(live.ok == (live_reason == Reason::None) && live.why == live_reason, "B ledger/physical verdict");
    if (live.ok && expected.state == State::Unknown) reviews.expect(!live.text.empty(), "B missing budget warning");

    claim.lib_pinned = 0;
    claim.pins_still = gib;
    const auto rooms = hb::budget(machine, claim);
    const auto shortfall = [need](Bytes room) { return room.state == State::Unknown || room.v < need; };
    const bool host_short = legacy::host_mem_short(avail, gib, floor_bytes, need);
    const bool pin_short = legacy::pin_cap_short(legacy::planner_cap(limit), profile.held, gib, need);
    if (avail < 0 && !host_short) reviews.use("D.missing-available optimistic -> refuse");
    if (limit < 0 && !pin_short) reviews.use("D.missing-cap optimistic -> refuse");
    reviews.expect(shortfall(rooms.host_room) == (avail < 0 || host_short), "D host copy");
    reviews.expect(shortfall(rooms.pin_room) == (limit < 0 || pin_short), "D pin copy");

    const auto total = 128 * gib;
    const auto old_capacity = legacy::fleet_budget(total, INT64_MAX, 0, limit);
    const auto old_room = legacy::host_room(old_capacity, profile.held, avail, gib);
    const auto capacity = hb::fleet_budget(Bytes::known(total), Bytes::unbounded(), 0, expected);
    const auto room = hb::fleet_room(capacity, profile.held, machine.ram_avail, gib);
    if (limit < 0) reviews.use("K.missing-cap host-only -> unknown");
    if (avail < 0) reviews.use("K.missing-available unlimited -> unknown");
    reviews.expect(capacity == (limit < 0 ? Bytes::unknown() : reading(old_capacity)), "K capacity");
    reviews.expect(room == (limit < 0 || avail < 0 ? Bytes::unknown() : reading(old_room)), "K available room");
}

Reason host_reason(const legacy::HostAdmitOut& result) {
    if (result.ok) return Reason::None;
    if (result.why.starts_with("the pinned pools")) return Reason::ProcPinCap;
    if (result.why.starts_with("the available physical")) return Reason::UnknownRam;
    if (result.why.starts_with("the peak (")) return Reason::HostFloor;
    if (result.why.starts_with("the peak of")) return Reason::Commit;
    throw std::runtime_error("unrecognized legacy admission reason: " + result.why);
}

void check_admission(Reviews& reviews, hb::Snapshot machine, Bytes expected, Profile profile,
                     int64_t commit, const legacy::JobMemoryLimit& object) {
    const auto avail = hb::to_legacy_cap(machine.ram_avail);
    const auto limit = hb::to_legacy_cap(expected);
    machine.commit_avail = reading(commit);
    machine.job_object = hb::from_pin_limit(object.binding());
    machine.process_commit = gib;
    hb::Charges claim;
    claim.pinned_now = profile.held;
    claim.pins_new = profile.pool;
    claim.pageable_new = profile.store;
    claim.misc = legacy::kHostMiscAllowance;
    claim.vram_commit = 24 * gib;
    const legacy::HostAdmitIn before{avail, commit, legacy::planner_cap(limit), profile.held, profile.pool, profile.store};
    const auto old = legacy::host_admit(before);
    const auto old_job = legacy::job_limit_verdict(object, gib, claim.vram_commit, profile.pool);
    const auto result = hb::admit(machine, claim);
    auto reason = host_reason(old);
    if (profile.pool && !machine.visible) {
        reviews.use("E.no-devices skip-cap -> no-devices");
        reason = Reason::NoDevices;
    } else if (profile.pool && limit < 0) {
        reviews.use("E.missing-cap skip-cap -> unknown-budget");
        reason = Reason::UnknownBudget;
    } else if (reason == Reason::ProcPinCap && machine.pin_override && limit == machine.pin_override) {
        reviews.use("E.lower-override proc-cap -> pin-override");
        reason = Reason::PinOverride;
    } else if (old.ok && commit < 0) {
        reviews.use("E.missing-commit skip-commit -> commit");
        reason = Reason::Commit;
    } else if (old.ok && old_job.refuse) reason = Reason::JobObject;
    reviews.expect(result.ok == (reason == Reason::None) && result.why == reason, "E/F verdict or reason");
    auto job_only = machine;
    job_only.shared_budget = job_only.ram_avail = job_only.commit_avail = Bytes::unbounded();
    const auto isolated = hb::admit(job_only, claim);
    reviews.expect(isolated.ok == !old_job.refuse && isolated.why == (old_job.refuse ? Reason::JobObject : Reason::None),
                   "F standalone job object");
    job_only.process_commit = -1;
    const auto missing = hb::admit(job_only, claim);
    const auto previous = legacy::job_limit_verdict(object, -1, claim.vram_commit, profile.pool);
    if (old_job.limited && !previous.refuse) reviews.use("F.missing-process-commit zero -> job-object");
    reviews.expect(missing.ok == !old_job.limited &&
                   missing.why == (old_job.limited ? Reason::JobObject : Reason::None), "F missing private commit");
    const auto other = old.peak - profile.pool;
    const auto clamp = [](int64_t value) { return std::max<int64_t>(0, value); };
    const auto pins = reading(limit < 0 ? -1 : clamp(before.pin_cap - profile.held));
    const auto host = reading(avail < 0 ? -1 : clamp(avail - floor_bytes - other));
    const auto system = reading(commit < 0 ? -1 : clamp(commit - other));
    const auto job = object.binding() < 0 ? Bytes::unbounded() : Bytes::known(clamp(object.binding() - gib - claim.vram_commit));
    reviews.expect(result.b.pin_room == pins && result.b.host_room == host && result.b.commit_room == system &&
                   result.b.job_object_room == job, "E/F individual rooms");
    Bytes maximum = Bytes::unknown();
    if (limit < 0 || avail < 0 || commit < 0) reviews.use("E/F.missing-room partial-maximum -> unknown");
    else maximum = Bytes::known(std::min({pins.v, host.v, system.v, old_job.limited ? job.v : INT64_MAX}));
    reviews.expect(result.b.admissible_pins == maximum, "E/F maximum pool");
}

void check_job(Reviews& reviews, Bytes available, Bytes card, Profile profile, int count) {
    const auto avail = hb::to_legacy_cap(available);
    const auto cap = hb::to_legacy_cap(card);
    const auto sum = cap < 0 ? -1 : count * cap;
    legacy::ppc::PinLimitIn inputs;
    inputs.sum_caps = sum;
    inputs.avail = avail;
    inputs.pageable = profile.store + legacy::ppc::kLeaderMisc + (count - 1) * legacy::ppc::kFollowerMisc;
    const auto before = legacy::ppc::resolve_pin_limit(inputs).deflt;
    const auto limit = hb::job_default_limit(reading(sum), available, inputs.pageable);
    const bool missing = sum < 0 || avail < 0;
    if (missing && before >= 0) reviews.use("H.missing-bound remaining-bound -> unknown");
    reviews.expect(limit == (missing ? Bytes::unknown() : reading(before)), "H job default");
    legacy::ppc::JobAdmitIn old;
    old.limit = before;
    old.avail = avail;
    old.shared = legacy::ppc::kDefaultRingBytes;
    std::vector<hb::RankCharges> ranks(count);
    for (int index = 0; index < count; ++index) {
        auto& rank = ranks[index];
        rank.proc_pin_cap = card;
        auto& claim = rank.c;
        claim.pinned_now = profile.held / count;
        claim.lib_pinned = legacy::ppc::kDefaultRingBytes;
        claim.pins_new = profile.pool / count;
        claim.pageable_new = profile.store / count;
        claim.misc = index ? legacy::ppc::kFollowerMisc : legacy::ppc::kLeaderMisc;
        old.ranks.push_back({claim.pins_new, gib, claim.pageable_new, 0, claim.misc, cap,
                             claim.pinned_now + claim.lib_pinned, avail});
    }
    const auto prior = legacy::ppc::admit_job(old);
    const auto result = hb::admit_job(ranks, old.shared, limit, available);
    auto code = prior.what;
    int rank = prior.rank;
    if (cap < 0) {
        reviews.use("I.missing-rank-cap skip-cap -> unknown-budget");
        code = "unknown-budget";
        rank = 0;
    }
    reviews.expect(result.ok == (prior.ok && cap >= 0) && hb::reason_code(result.why) == code && result.rank == rank,
                   "I job verdict, code or rank");
    if (missing && prior.max_pool >= 0) reviews.use("I.missing-room partial-maximum -> unknown");
    reviews.expect(result.max_equal_pool == (missing ? Bytes::unknown() : reading(prior.max_pool)), "I largest equal pool");
}

TEST(stable_refusal_codes) {
    const std::pair<Reason, const char*> reasons[] = {
        {Reason::None, ""}, {Reason::ProcPinCap, "proc-cap"}, {Reason::PinOverride, "pin-override"},
        {Reason::JobPinLimit, "job-limit"}, {Reason::HostFloor, "host-floor"}, {Reason::Commit, "commit"},
        {Reason::JobObject, "job-object"}, {Reason::PhysicalNow, "physical-now"}, {Reason::UnknownRam, "unknown-ram"},
        {Reason::UnknownBudget, "unknown-budget"}, {Reason::NoDevices, "no-devices"},
    };
    for (const auto& [reason, code] : reasons) CHECK(std::string(hb::reason_code(reason)) == code);
}

TEST(generated_host_budget_grid) {
    Reviews reviews;
    constexpr int64_t budgets[] = {-1, 0, 8 * gib, int64_t(15.2 * gib), int64_t(99.67 * gib), 153 * gib};
    constexpr int64_t available[] = {-1, 0, floor_bytes - 1, floor_bytes, floor_bytes + 1, 36 * gib, 106 * gib};
    constexpr const char* overrides[] = {nullptr, "invalid", "4", "200"};
    constexpr legacy::JobMemoryLimit objects[] = {{}, {true, -1, 40 * gib}, {true, 56 * gib, 80 * gib}};
    for (auto raw : budgets) for (auto devices : counts) for (auto avail : available) for (auto env : overrides) {
        hb::Snapshot machine;
        machine.visible = devices.visible;
        machine.selected = devices.selected;
        hb::set_pin_inputs(machine, {raw}, env);
        if (raw == 0) machine.shared_budget = Bytes::known(0);
        machine.ram_avail = reading(avail);
        const auto expected = expected_cap(reviews, raw, devices.visible, env);
        const auto card = expected_cap(reviews, raw, 1, env);
        check_caps(reviews, machine, raw, env, expected, card);
        for (auto profile : profiles) {
            check_live_auto_fleet(reviews, machine, expected, profile);
            const int64_t commits[] = {-1, profile.pool + profile.store + legacy::kHostMiscAllowance - 1, 256 * gib};
            for (int ranks : {1, 2, 4}) {
                check_job(reviews, machine.ram_avail, card, profile, ranks);
                for (auto commit : commits) for (auto object : objects) {
                    ++reviews.cases;
                    check_admission(reviews, machine, expected, profile, commit, object);
                }
            }
        }
    }
    CHECK_EQ(reviews.cases, 108864);
    reviews.finish();
}
}

RAD_TEST_MAIN()
