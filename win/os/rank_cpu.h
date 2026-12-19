// One logical CPU per physical core for the Windows TP workers. No Win32
// dependencies here: host tests feed the same selector synthetic snapshots.
#pragma once

#include <cstdint>

namespace rad::os {

struct RankCpuTopology {
    uint64_t system = 0;
    uint64_t process = 0;   // shared ordering, including any BRILLIANCE_CPUS restriction
    uint64_t thread = 0;    // may only narrow the choice within our assigned core
    uint64_t cores[64]{};   // full sibling masks, one group, any enumeration order
    unsigned count = 0;
    // Windows reports higher EfficiencyClass for higher-performance cores.
    // Homogeneous CPUs and systems without a distinction report one class.
    uint8_t performance[64]{};
};

struct RankCpuChoice {
    int cpu;
    uint64_t siblings;
    const char* why;   // null on success
};

inline RankCpuChoice select_rank_cpu(const RankCpuTopology& t, int rank, int world) noexcept {
    if ((world != 2 && world != 4) || rank < 0 || rank >= world)
        return {-1, 0, "invalid TP world or global rank"};
    if (!t.process || (t.process & ~t.system) || !(t.thread & t.process))
        return {-1, 0, "empty or inconsistent affinity"};
    if (!t.count || t.count > 64)
        return {-1, 0, "invalid physical core count"};

    // Rank by performance class, then the first process-allowed CPU.
    // Re-numbering by a private thread mask could put two ranks on siblings.
    uint64_t seen = 0;
    int usable = 0;
    for (unsigned i = 0; i < t.count; ++i) {
        const uint64_t core = t.cores[i];
        if (!core || (seen & core))
            return {-1, 0, "empty or overlapping physical core masks"};
        seen |= core;
        const uint64_t allowed = core & t.process;
        if (allowed & t.thread) ++usable;
    }
    if (seen != t.system)
        return {-1, 0, "core masks disagree with active CPUs"};
    if (usable < world)
        return {-1, 0, "too few allowed physical cores"};

    // At most four selections. Never depend on core record order, CPU
    // numbering conventions, SMT width or a vendor-specific CPUID leaf.
    uint64_t taken = 0;
    for (int slot = 0; slot <= rank; ++slot) {
        unsigned best = t.count;
        uint64_t first = 0;
        for (unsigned i = 0; i < t.count; ++i) {
            const uint64_t allowed = t.cores[i] & t.process & ~taken;
            if (!allowed) continue;
            const uint64_t bit = allowed & (~allowed + 1);
            if (best == t.count || t.performance[i] > t.performance[best] ||
                (t.performance[i] == t.performance[best] && bit < first)) {
                best = i;
                first = bit;
            }
        }
        if (best == t.count) return {-1, 0, "missing assigned core"};
        const uint64_t core = t.cores[best];
        taken |= core;
        if (slot != rank) continue;
        const uint64_t allowed = core & t.process & t.thread;
        if (!allowed) return {-1, core, "thread affinity excludes assigned core"};
        int cpu = 0;
        while (((allowed >> cpu) & 1) == 0) ++cpu;
        return {cpu, core, nullptr};
    }
    return {-1, 0, "missing assigned core"};
}

}  // namespace rad::os
