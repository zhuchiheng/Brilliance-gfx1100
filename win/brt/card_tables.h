/* Private Windows TP1 weight-table limits. Construct on the sizing pass, consume
 * once on the same rank after admission. This does not acquire a reservation. */
#pragma once

#include "brt/card_extras.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <utility>
#include <vector>

namespace brl::brt {

class CardTables {
public:
    CardTables(const rad::Program& program, const CardExtras& sizes)
        : program_(&program), device_(sizes.base.device) {
        if (sizes.table_miss != CardTableMiss::Refuse || device_ < 0) return;
        const auto& h = sizes.pins;
        std::int64_t pins = 0;
        for (auto n : {h.weight_tables, h.route_banks, h.file_routes, h.step_slots, h.couple_draw,
                       h.couple_readback, h.depth_readback, h.score_bound, h.token_bound, h.group_counters})
            if (!detail::extra_add(pins, n)) return;
        if (pins != sizes.additional_pins) return;

        bool found = false;
        for (const auto& item : sizes.device) {
            if (item.kind != CardExtraKind::WeightTables) continue;
            if (found || item.bytes <= 0 || item.bytes != h.weight_tables) return;
            found = true;
        }
        if (found != (h.weight_tables > 0) || !snapshot(program, h.weight_tables, runs_)) return;
        limit_ = h.weight_tables;
    }

    // W5 uses the same snapshot and one-shot table refusal, bound to
    // the declared local shard. The original constructor stays TP1.
    CardTables(const rad::Program& program, const CardExtras& sizes, int rank, int world)
        : CardTables(program, sizes) {
        if ((world != 2 && world != 4) || rank < 0 || rank >= world ||
            program.ctx.rank != rank || program.ctx.world_size != world) limit_ = -1;
        rank_ = rank;
        world_ = world;
    }

    CardTables(const CardTables&) = delete;
    CardTables& operator=(const CardTables&) = delete;
    [[nodiscard]] bool valid() const { return limit_ >= 0; }

private:
    friend class rad::Ctx;
    struct Run {
        std::size_t op;
        int operand;
        rad_weight first;
        std::size_t count;
        std::uint32_t dtype, rank;
        std::array<std::int64_t, RAD_MAX_RANK> shape{};
        bool operator==(const Run&) const = default;
    };

    // extra_tables checks positional grouping, handle sets (including holes
    // hidden by duplicates), signed membership indices and per-run padding.
    // Freeze the effective templates used by bind_weights, excluding addresses
    // that load and residency legitimately change. Packed strides follow shape.
    static bool snapshot(const rad::Program& p, std::int64_t limit, std::vector<Run>& out) {
        std::int64_t bytes = 0;
        if (!detail::extra_tables(p, bytes) || bytes != limit || !std::in_range<std::size_t>(bytes))
            return false;
        for (std::size_t i = 1; i < p.ops.size(); ++i) {
            const auto& op = p.ops[i];
            for (std::size_t at = 0; at < op.weights.size();) {
                const auto start = at;
                const int k = op.weight_opd[at];
                rad_weight first = op.weights[at];
                do {
                    first = std::min(first, op.weights[at++]);
                } while (at < op.weights.size() && op.weight_opd[at] == k);
                if (op.schema->operands[k].role != RAD_OPD_WTAB) continue;

                const auto dtype = [](const rad::WeightInfo& w) {
                    return w.stored_dtype != RAD_DT_INVALID ? w.stored_dtype : w.decl.dtype;
                };
                const auto& base = p.weights[first];
                Run run{i, k, first, at - start, dtype(base), base.decl.rank};
                if (!run.rank || run.rank >= RAD_MAX_RANK || run.dtype == RAD_DT_INVALID) return false;
                std::int64_t elements = 1;
                for (std::uint32_t d = 0; d < run.rank; ++d) {
                    const auto n = base.decl.shape[d];
                    if (n <= 0 || elements > INT64_MAX / n) return false;
                    elements *= n;
                    run.shape[d] = n;
                }
                for (std::size_t j = 1; j < run.count; ++j) {
                    const auto& w = p.weights[first + j];
                    if (dtype(w) != run.dtype || w.decl.rank != run.rank ||
                        !std::equal(run.shape.begin(), run.shape.begin() + run.rank, w.decl.shape))
                        return false;
                }
                out.push_back(run);
            }
        }
        return true;
    }

    int claim(const rad::CtxDesc& d, std::int64_t& limit) {
        if (claimed_.exchange(true)) return RAD_E_STATE;
        if (!valid() || d.program != program_ || d.device != device_ || d.world_size != world_ || d.rank != rank_)
            return RAD_E_INVAL;
        std::vector<Run> now;
        if (!snapshot(*program_, limit_, now) || now != runs_) return RAD_E_INVAL;
        limit = limit_;
        return RAD_OK;
    }

    const rad::Program* program_;
    int device_;
    int rank_ = 0, world_ = 1;
    std::int64_t limit_ = -1;
    std::vector<Run> runs_;
    std::atomic<bool> claimed_{false};
};

}  // namespace brl::brt
