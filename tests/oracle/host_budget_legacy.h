#pragma once

#ifndef BRL_HOST_BUDGET_TEST
#error The frozen host budget oracle is for test targets only
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace legacy {

constexpr int64_t kPinMarginBytes = (int64_t)2 << 30;

inline int64_t wddm_shared_budget(int64_t ram_total) {
    if (ram_total <= 0) return -1;
    return std::min(ram_total / 5 * 4, std::max(ram_total - ((int64_t)16 << 30), ram_total / 2));
}

struct PinLimitChoice {
    int64_t computed = -1;
    int64_t limit = -1;
    int64_t requested = 0;
    bool    from_env = false;
    bool    clamped = false;
    bool    invalid = false;
};

inline PinLimitChoice choose_pin_limit(int64_t budget, int devices, int64_t margin, const char* env) {
    PinLimitChoice c;
    if (budget > 0 && devices > 0) c.computed = std::max<int64_t>(budget / devices - margin, 0);
    c.limit = c.computed;
    if (!env || !*env) return c;
    int64_t gib = 0;
    const char* p = env;
    while (*p == ' ' || *p == '\t') ++p;
    const char* digits = p;
    constexpr int64_t kMaxGib = INT64_MAX >> 30;
    for (; *p >= '0' && *p <= '9'; ++p) gib = std::min<int64_t>(gib * 10 + (*p - '0'), kMaxGib);
    while (*p == ' ' || *p == '\t') ++p;
    if (p == digits || *p || gib <= 0) { c.invalid = true; return c; }
    c.requested = gib << 30;
    if (c.computed >= 0 && c.requested > c.computed) { c.clamped = true; return c; }
    c.limit = c.requested;
    c.from_env = true;
    return c;
}

inline PinLimitChoice process_pin_limit(int64_t measured, int64_t ram_total, int devices,
                                        const char* env, int64_t* budget_used = nullptr) {
    const int64_t b = measured > 0 ? measured : wddm_shared_budget(ram_total);
    if (budget_used) *budget_used = b;
    return choose_pin_limit(b, devices, kPinMarginBytes, env);
}

inline int64_t plan_pin_cap(int64_t limit, int64_t keep) {
    return limit >= 0 ? std::max<int64_t>(limit - keep, 0) : -1;
}

struct PinLedger {
    int64_t engine = 0;
    int64_t lib = 0;
    int64_t allowance = 0;

    int64_t lib_excess() const { return std::max<int64_t>(lib - allowance, 0); }

    int64_t charged() const { return engine + lib_excess(); }

    bool reserve_engine(int64_t bytes, int64_t limit) {
        if (bytes < 0) return false;
        if (limit >= 0 && charged() + bytes > limit) return false;
        engine += bytes;
        return true;
    }
    void release_engine(int64_t bytes) { engine = std::max<int64_t>(engine - bytes, 0); }

    bool reserve_lib(int64_t bytes, int64_t limit) {
        if (bytes < 0) return false;
        const int64_t excess = std::max<int64_t>(lib + bytes - allowance, 0);
        if (limit >= 0 && excess > 0 && engine + excess > limit) return false;
        lib += bytes;
        return true;
    }
    void release_lib(int64_t bytes) { lib = std::max<int64_t>(lib - bytes, 0); }
};

constexpr int64_t kPinPhysReserve = (int64_t)1 << 30;

inline bool pin_past_physical(int64_t bytes, int64_t avail, int64_t reserve) {
    return avail >= 0 && bytes > avail - reserve;
}

constexpr int64_t kHostRamFloor = (int64_t)6 << 30;

constexpr int64_t kHostMiscAllowance = (int64_t)8 << 30;

struct HostAdmitIn {
    int64_t avail = -1;
    int64_t commit_avail = -1;
    int64_t pin_cap = -1;
    int64_t pinned_now = 0;
    int64_t pins = 0;
    int64_t ram_store = 0;
    int64_t relay_scratch = 0;
    int64_t misc = kHostMiscAllowance;
    int64_t floor = kHostRamFloor;
};

struct HostAdmitOut {
    bool        ok = false;
    int64_t     peak = 0;
    int64_t     left = -1;
    std::string why;
};

inline std::string host_admit_gib(int64_t b) {
    char s[48];
    std::snprintf(s, sizeof s, "%.2f GiB", (double)b / (double)((int64_t)1 << 30));
    return s;
}

inline HostAdmitOut host_admit(const HostAdmitIn& in) {
    HostAdmitOut o;
    o.peak = in.pins + in.ram_store + in.relay_scratch + in.misc;

    if (in.pin_cap >= 0 && in.pins > 0 && in.pinned_now + in.pins > in.pin_cap) {
        o.why = in.pin_cap == 0
                    ? "the pinned pools need " + host_admit_gib(in.pins) +
                          ", and this process may pin no host memory for its cards (its "
                          "shared-memory budget over the cards it sees leaves nothing above the "
                          "margins); set --host-pool-mib 0, or hide the cards it does not use"
                    : "the pinned pools need " + host_admit_gib(in.pins) + " beside the " +
                          host_admit_gib(in.pinned_now) + " this process holds pinned, past the " +
                          host_admit_gib(in.pin_cap) + " it may pin for its cards; lower --host-pool-mib";
        return o;
    }
    if (in.avail < 0) {
        o.why = "the available physical memory cannot be read, so the " +
                host_admit_gib(in.floor) + " floor cannot be shown to hold";
        return o;
    }
    o.left = in.avail - o.peak;
    if (o.left < in.floor) {
        o.why = "the peak (" + host_admit_gib(in.pins) + " pinned pools, " +
                host_admit_gib(in.ram_store) + " expert RAM, " + host_admit_gib(in.relay_scratch) +
                " relayout inputs, " + host_admit_gib(in.misc) + " loader and system) would leave " +
                host_admit_gib(o.left) + " of the " + host_admit_gib(in.avail) +
                " available, under the " + host_admit_gib(in.floor) +
                " floor; lower --expert-ram-mib or --host-pool-mib";
        return o;
    }
    if (in.commit_avail >= 0 && o.peak > in.commit_avail) {
        o.why = "the peak of " + host_admit_gib(o.peak) + " is more than the " +
                host_admit_gib(in.commit_avail) + " the system can still commit";
        return o;
    }
    o.ok = true;
    return o;
}

struct JobMemoryLimit {
    bool    in_job  = false;
    int64_t job     = -1;
    int64_t process = -1;

    int64_t binding() const {
        if (job < 0) return process;
        if (process < 0) return job;
        return job < process ? job : process;
    }
};

inline std::string job_limit_gib(int64_t b) {
    char s[48];
    std::snprintf(s, sizeof s, "%.2f GiB", (double)b / (double)((int64_t)1 << 30));
    return s;
}

inline std::string job_limit_which(const JobMemoryLimit& j) {
    const int64_t b = j.binding();
    if (b < 0) return {};
    const bool whole_job = j.job >= 0 && (j.process < 0 || j.job <= j.process);
    return (whole_job ? "the job's limit for all of its processes together, "
                      : "the job's limit for each process in it, ") + job_limit_gib(b);
}

inline std::string job_limit_note(const JobMemoryLimit& j) {
    if (j.binding() < 0) return {};
    return "This process runs in a Windows job object that limits its committed memory (" +
           job_limit_which(j) +
           "). WDDM charges VRAM allocated with hipMalloc (every pool when more than one card is "
           "visible) to commit, as it does pinned and ordinary memory, so the job's limit covers "
           "the cards' pools too and a pool can be refused as out of memory while its card has "
           "room. Raise or remove the limit in whatever started radiance (a wrapper, sandbox or "
           "service manager)";
}

struct JobLimitVerdict {
    bool        limited = false;
    bool        refuse  = false;
    std::string message;
};

inline JobLimitVerdict job_limit_verdict(const JobMemoryLimit& j, int64_t committed_now,
                                         int64_t vram, int64_t pins, bool vram_charged = true) {
    JobLimitVerdict v;
    const int64_t lim = j.binding();
    if (lim < 0) return v;
    v.limited = true;
    const int64_t now  = committed_now > 0 ? committed_now : 0;
    if (!vram_charged) vram = 0;
    const std::string cards = vram_charged
        ? "the cards' pools, " + job_limit_gib(vram) + " over every rank, which WDDM charges to "
          "commit as hipMalloc memory, and "
        : std::string("(the cards' pools are HIP virtual memory, which commit does not count) ");
    const int64_t need = now + vram + pins;
    if (need > lim) {
        v.refuse = true;
        v.message = "this process runs in a Windows job object whose memory limit (" +
                    job_limit_which(j) + ") is below what this start must commit: " + cards +
                    "the pinned host pools, " + job_limit_gib(pins) + ", beside the " +
                    job_limit_gib(now) + " it has committed, " + job_limit_gib(need) +
                    " at least, so a pool would be refused as out of memory with room for it. "
                    "Raise the limit above " + job_limit_gib(need) + " (more for the activation "
                    "arena and staging), or remove it, in whatever started radiance";
        return v;
    }
    v.message = "a Windows job object limits this process's committed memory (" + job_limit_which(j) +
                "); " + (vram_charged ? "WDDM charges the cards' hipMalloc pools to it as well. "
                                      : "the cards' pools are HIP virtual memory, not charged. ") +
                "The pools need " + job_limit_gib(vram + pins) +
                " of it beside the " + job_limit_gib(now) + " committed, leaving " +
                job_limit_gib(lim - need) + " for the activation arena, staging and the loader";
    return v;
}

inline bool host_mem_short(int64_t avail, int64_t still, int64_t margin, int64_t need) {
    return avail >= 0 && avail - still - margin < need;
}

inline bool pin_cap_short(int64_t cap, int64_t pinned, int64_t still, int64_t need) {
    return cap >= 0 && pinned + still + need > cap;
}

namespace ppc {

constexpr int     kMaxRanks = 8;
constexpr int64_t kGiB = (int64_t)1 << 30;
constexpr int64_t kMiB = (int64_t)1 << 20;

constexpr const char* kEnvPinLimit   = "BRILLIANCE_PPC_PIN_LIMIT_GIB";

constexpr const char* kEnvRamFloor   = "BRILLIANCE_PPC_RAM_FLOOR_GIB";

constexpr int64_t kPinMargin    = 2 * kGiB;
constexpr int64_t kDefaultFloor = 6 * kGiB;

constexpr int64_t kLeaderMisc   = 8 * kGiB;
constexpr int64_t kFollowerMisc = 2 * kGiB;

constexpr int64_t kWindowsReserve = 4 * kGiB;
constexpr int64_t kDefaultRingBytes = 4 * kMiB;

int64_t one_process_cap(int64_t budget, int n_cards);

int64_t ram_floor(const char* env, std::string* said = nullptr);

struct PinLimitIn {
    double      yaml_gib = -1;
    const char* env = nullptr;
    int64_t     sum_caps = -1;
    int64_t     avail = -1;
    int64_t     floor = kDefaultFloor;
    int64_t     pageable = 0;
};
struct PinLimit {
    int64_t     bytes = -1;
    int64_t     deflt = -1;
    std::string source;
    bool        clamped = false;
    std::string warn;
};
PinLimit resolve_pin_limit(const PinLimitIn& in);

struct RankPlan {
    int64_t pool = 0;
    int64_t pinned_other = 0;
    int64_t ram_store = 0;
    int64_t scratch = 0;
    int64_t misc = 0;
    int64_t proc_cap = -1;
    int64_t pinned_now = 0;
    int64_t avail = -1;
};
static_assert(sizeof(RankPlan) == 64, "RankPlan is posted in an agreement");

struct JobAdmitIn {
    std::vector<RankPlan> ranks;
    int64_t shared = 0;
    int64_t limit = -1;
    int64_t avail = -1;
    int64_t floor = kDefaultFloor;
};
struct JobAdmitOut {
    bool        ok = false;
    int64_t     pins = 0;
    int64_t     peak = 0;
    int64_t     left = -1;
    int64_t     max_pool = -1;
    int         rank = -1;
    std::string what;
    std::string why;
};
JobAdmitOut admit_job(const JobAdmitIn& in);

std::string gib_text(int64_t bytes);

inline int64_t one_process_cap(int64_t budget, int n_cards) {
    if (n_cards < 1) n_cards = 1;

    return choose_pin_limit(budget, n_cards, kPinMargin, nullptr).limit;
}

static double parse_gib(const char* v) {
    if (!v || !*v) return -1;
    char* end = nullptr;
    const double d = std::strtod(v, &end);
    if (end == v || *end || !(d > 0) || d > 1e6) return -1;
    return d;
}

inline int64_t ram_floor(const char* env, std::string* said) {
    if (said) said->clear();
    if (!env || !*env) return kDefaultFloor;
    const double g = parse_gib(env);
    if (g < 0) {
        if (said) *said = std::string(kEnvRamFloor) + "=" + env + " is not a number of GiB; the floor stays " +
                          gib_text(kDefaultFloor);
        return kDefaultFloor;
    }
    const int64_t b = (int64_t)(g * (double)kGiB);
    if (b < kDefaultFloor) {
        if (said) *said = std::string(kEnvRamFloor) + "=" + env + " would lower the floor below " +
                          gib_text(kDefaultFloor) + "; it only raises it, so it stays there";
        return kDefaultFloor;
    }
    if (said) *said = std::string(kEnvRamFloor) + " raises the floor to " + gib_text(b);
    return b;
}

inline PinLimit resolve_pin_limit(const PinLimitIn& in) {
    PinLimit o;

    int64_t d = -1;
    if (in.sum_caps >= 0) d = in.sum_caps;
    if (in.avail >= 0) {
        const int64_t room = std::max<int64_t>(0, in.avail - in.floor - std::max<int64_t>(0, in.pageable));
        d = d < 0 ? room : std::min(d, room);
    }
    o.deflt = d;
    o.bytes = d;
    o.source = "default";

    int64_t op = -1;
    std::string op_src;
    if (in.yaml_gib > 0) {
        op = (int64_t)(in.yaml_gib * (double)kGiB);
        op_src = "ppc-pin-limit-gib";
    }
    if (in.env && *in.env) {
        const double g = parse_gib(in.env);
        if (g < 0) {
            o.warn = std::string(kEnvPinLimit) + "=" + in.env + " is not a positive number of GiB; ignored";
        } else {
            const int64_t e = (int64_t)(g * (double)kGiB);
            if (op < 0 || e < op) { op = e; op_src = kEnvPinLimit; }
        }
    }
    if (op < 0) return o;
    if (d >= 0 && op > d) {
        o.clamped = true;
        const std::string w = op_src + " " + gib_text(op) + " is above what this job may pin (" +
                              gib_text(d) + "); a job limit only lowers, so " + gib_text(d) + " holds";
        o.warn = o.warn.empty() ? w : o.warn + "; " + w;
        return o;
    }
    o.bytes = op;
    o.source = op_src;
    return o;
}

inline std::string gib_text(int64_t b) {
    char s[48];
    std::snprintf(s, sizeof s, "%.2f GiB", (double)b / (double)kGiB);
    return s;
}

inline JobAdmitOut admit_job(const JobAdmitIn& in) {
    JobAdmitOut o;
    const int n = (int)in.ranks.size();
    if (n < 1) {
        o.what = "no-ranks";
        o.why = "process-per-card: no rank posted a plan";
        return o;
    }

    int64_t pins = in.shared, peak = in.shared, other = in.shared, beside = in.shared;
    for (const RankPlan& r : in.ranks) {
        pins += r.pinned_now + r.pool + r.pinned_other;
        peak += r.pool + r.pinned_other + r.ram_store + r.scratch + r.misc;
        other += r.pinned_now + r.pinned_other;
        beside += r.pinned_other + r.ram_store + r.scratch + r.misc;
    }
    o.pins = pins;
    o.peak = peak;
    o.left = in.avail >= 0 ? in.avail - peak : -1;

    int64_t most = -1;
    auto bound = [&most](int64_t v) {
        v = std::max<int64_t>(0, v);
        most = most < 0 ? v : std::min(most, v);
    };
    for (const RankPlan& r : in.ranks)
        if (r.proc_cap >= 0) bound(r.proc_cap - r.pinned_now - r.pinned_other);
    if (in.limit >= 0) bound((in.limit - other) / n);
    if (in.avail >= 0) bound((in.avail - in.floor - beside) / n);
    o.max_pool = most;
    const std::string fits = most > 0
        ? "a pinned pool of at most " + gib_text(most) + " a rank fits"
        : std::string("no pool fits beside what the ranks need");

    for (int i = 0; i < n; ++i) {
        const RankPlan& r = in.ranks[(size_t)i];

        if (r.proc_cap >= 0 && r.pinned_now + r.pool + r.pinned_other > r.proc_cap) {
            o.what = "proc-cap";
            o.rank = i;
            o.why = "process-per-card: rank " + std::to_string(i) + " would pin " +
                    gib_text(r.pool + r.pinned_other) + " beside the " + gib_text(r.pinned_now) +
                    " it holds, past the " + gib_text(r.proc_cap) + " its process may pin; " + fits;
            return o;
        }
    }
    if (in.limit >= 0 && pins > in.limit) {
        o.what = "job-limit";
        o.why = "process-per-card: the job would pin " + gib_text(pins) + ", over the " +
                gib_text(in.limit) + " job limit (the lowest of the ranks' caps added up, Available RAM "
                "less the floor and the allowances, and ppc-pin-limit-gib / BRILLIANCE_PPC_PIN_LIMIT_GIB); " + fits;
        return o;
    }
    if (in.avail < 0) {
        o.what = "unknown-ram";
        o.why = "process-per-card: the machine's available memory could not be read, so the job's "
                "host peak cannot be shown to fit";
        return o;
    }
    if (peak > in.avail - in.floor) {
        o.what = "host-floor";
        o.why = "process-per-card: the " + std::to_string(n) + " ranks together need " + gib_text(peak) +
                " of host memory (pins, RAM stores, loader transients and each process's allowance), " +
                "which would leave " + gib_text(in.avail - peak) + " of the " + gib_text(in.avail) +
                " available, under the " + gib_text(in.floor) + " floor; " + fits;
        return o;
    }
    o.ok = true;
    return o;
}

}

inline int64_t planner_cap(int64_t lim) {
    return plan_pin_cap(lim, (int64_t)1 << 30);
}

struct AdvisorCaps { int64_t one_cap, card_cap; };

inline AdvisorCaps advise(int64_t budget, int64_t ram_total, int tp, const char* proc_env) {
    AdvisorCaps in;
    in.one_cap = process_pin_limit(budget, ram_total, std::max(tp, 1), proc_env).limit;
    in.card_cap = process_pin_limit(budget, ram_total, 1, proc_env).limit;
    return in;
}

inline int64_t fleet_budget(int64_t host, int64_t cgroup, int64_t host_mib, int64_t lim) {
    int64_t host_budget_ = host_mib > 0 ? host_mib * ppc::kMiB : std::min(host, cgroup) / 4 * 3;
    if (lim >= 0 && lim < host_budget_) host_budget_ = lim;
    return host_budget_;
}

inline int64_t host_room(int64_t host_budget_, int64_t held, int64_t available, int64_t reserve) {
    constexpr int64_t kHostFloor = (int64_t)8 << 30;
    if (available < 0) available = INT64_MAX;
    return std::max<int64_t>(std::min(host_budget_ - held, available - reserve - kHostFloor), 0);
}

}
