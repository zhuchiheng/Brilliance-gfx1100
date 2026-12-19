/* device_snapshot.h -- private Windows startup diagnostics.
 *
 * These are separate, non-atomic samples. Ordinary allocations include pageable allocations
 * at their requested sizes. VMem counts committed backing only. The owner counter overlaps
 * both. None of these measures card usage, free space or a grant. Negative means unknown. */
#pragma once

#include <cstdint>

namespace brl::brt {

struct BrtDeviceSnapshot {
    struct Process {
        std::int64_t ordinary_live = -1;
        std::int64_t allocations_since_start = -1;   /* cumulative even after free */
        std::int64_t vmem_committed = -1;            /* all VMem ranges, across cards */
    } process;

    struct EngineCard {
        int owner = 0;
        int device = -1;   /* process-local ordinal, not a PCI bus */
        std::int64_t tracked = -1;
    } card;

    enum class KvBacking { Unknown, Ordinary, Elastic };
    struct RankPools {
        int rank = -1;
        std::int64_t weights_committed = -1;
        std::int64_t kv_committed = -1;
        KvBacking backing = KvBacking::Unknown;

        constexpr const char* kv_kind() const {
            switch (backing) {
                case KvBacking::Ordinary: return "ordinary";
                case KvBacking::Elastic: return "elastic";
                default: return "unknown";
            }
        }
    } pools;

    enum class Status { Unknown, Overflow, Mismatch, Known };
    struct PoolSum {
        Status status = Status::Unknown;
        std::int64_t bytes = -1;

        constexpr const char* problem() const {
            switch (status) {
                case Status::Overflow: return "unknown (overflow)";
                case Status::Mismatch: return "unknown (counter mismatch)";
                case Status::Known: return "";
                default: return "unknown";
            }
        }
    };

    /* Only add the two disjoint pools of this rank. At startup both charge this owner/card.
     * Weights use rad_dev_alloc. KV uses either that same path or VMem. Check only the
     * corresponding lower bounds: other ranks, engines and non-pool allocations can coexist.
     * A mismatch may be sample skew. Keep the raw readings and withhold the derived figure. */
    constexpr PoolSum checked_pools() const {
        const auto w = pools.weights_committed;
        const auto kv = pools.kv_committed;
        if (card.owner <= 0 || card.device < 0 || pools.rank < 0 || card.tracked < 0 ||
            process.ordinary_live < 0 || process.allocations_since_start < 0 ||
            process.vmem_committed < 0 || w < 0 || kv < 0 ||
            (pools.backing != KvBacking::Ordinary && pools.backing != KvBacking::Elastic))
            return {Status::Unknown};
        if (w > INT64_MAX - kv) return {Status::Overflow};
        const auto sum = w + kv;
        const bool elastic = pools.backing == KvBacking::Elastic;
        if (sum > card.tracked || (process.ordinary_live > 0 && process.allocations_since_start == 0) ||
            (elastic ? w : sum) > process.ordinary_live || (elastic && kv > process.vmem_committed))
            return {Status::Mismatch};
        return {Status::Known, sum};
    }
};

}  // namespace brl::brt
