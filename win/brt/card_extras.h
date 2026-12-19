/* card_extras.h -- private Windows TP1 sizing after declaration and placement.
 * No device calls or admission. Consume the W2 conversion once, on this same
 * pass. Nothing here owns the loader peak or gives back any guard allowance. */
#pragma once

#include "brt/card_request.h"
#include "runtime/ctx.h"
#include "sample/sampler.h"
#include "sched/advance.h"

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace brl::brt {

/* Borrow the real rank's sampler.config(), tok_buf and vocab_->eog() for the
 * call. A known empty EOG list is different from a missing vocabulary reading.
 * Table misses (issue.cpp:resolve_weight_table) have no declared byte bound.
 * Neither policy is implemented here. A binding without one must refuse. */
enum class CardTableMiss { Unknown, Refuse, SeparateGrant };

struct CardExtraFacts {
    const CardPlanPass& pass;
    const rad::SamplerConfig* sampler = nullptr;
    rad_buf tokens = 0;
    const std::vector<std::int32_t>* eog = nullptr;
    std::optional<bool> cpu_tail, xp_supported, op_diagnostics;   /* oracle or repeat */
    CardTableMiss table_miss = CardTableMiss::Unknown;
};

enum class CardExtraKind { WeightTables, RouteRows, StepSlots, Eog };

struct CardExtraDevice {
    CardExtraKind kind;
    std::int64_t bytes;   /* one positive rad_dev_alloc request, before page rounding */
    bool operator==(const CardExtraDevice&) const = default;
};

struct CardExtraPins {
    std::int64_t weight_tables = 0, route_banks = 0, file_routes = 0;
    std::int64_t step_slots = 0, couple_draw = 0, couple_readback = 0, depth_readback = 0;
    std::int64_t score_bound = 0, token_bound = 0, group_counters = 0;   /* separate lazy pins */
};

struct CardExtras {
    CardBase base;   /* unchanged, including the automatic checkpoint tag if present */
    CardExtraPins pins;
    std::int64_t additional_pins = 0;   /* add once to ordinary pinned */
    std::vector<CardExtraDevice> device;   /* feed each to the span helper exactly once */
    CardTableMiss table_miss = CardTableMiss::Unknown;
};

struct CardExtraResult {
    std::optional<CardExtras> sizes;
    std::string code, text;
};

namespace detail {

inline bool extra_add(std::int64_t& total, std::int64_t bytes) {
    if (total < 0 || bytes < 0 || bytes > INT64_MAX - total) return false;
    total += bytes;
    return true;
}

inline bool extra_product(std::int64_t& bytes, std::initializer_list<std::int64_t> factors) {
    std::int64_t n = 1;
    for (auto f : factors) {
        if (f <= 0 || n > INT64_MAX / f) return false;
        n *= f;
    }
    bytes = n;
    return true;
}

/* Numeric only. Op 0 denotes a program check, operand -1 a check without
 * a schema position. Never copy a plugin string or retain a program view. */
struct ExtraTableFailure {
    enum Reason : std::int32_t {
        Ok = 0, ProgramSize = 1, MissingSchema = 2, OperandCount = 3, MissingOperands = 4,
        ParallelSize = 5, WeightCount = 6, LoraDeclined = 7, DeclinedWeights = 8,
        BadRole = 9, TooFewWeights = 10, TooManyWeights = 11, Position = 12,
        BadHandle = 13, MembershipOverflow = 14, Noncontiguous = 15, ByteOverflow = 16
    };
    std::int32_t op = 0, operand = -1;
    Reason reason = Ok;
};

/* Replay Builder::decl_op's compact weight map. Ctx::bind_weight_tables
 * reserves one pair of slabs with padding PER table operand, even for
 * repeated handle runs. kWtabAlign is private to Ctx. */
inline bool extra_tables(const rad::Program& p, std::int64_t& bytes, ExtraTableFailure* failure = nullptr) {
    using F = ExtraTableFailure;
    if (failure) *failure = {};
    auto fail = [&](F::Reason reason, std::size_t op = 0, int operand = -1) {
        if (failure) *failure = {static_cast<std::int32_t>(op), operand, reason};
        return false;
    };
    constexpr std::int64_t align = 64;
    if (p.ops.size() < 2 || p.weights.size() < 2 || p.ops.size() > INT32_MAX ||
        p.weights.size() > INT32_MAX) return fail(F::ProgramSize);
    if (bytes < 0) return fail(F::ByteOverflow);
    std::int64_t members = 0, total = bytes;
    std::vector<rad_weight> run;
    for (std::size_t i = 1; i < p.ops.size(); ++i) {
        const auto& op = p.ops[i];
        const auto* s = op.schema;
        if (!s) return fail(F::MissingSchema, i);
        if (s->n_operands < 0 || s->n_operands > rad::MAX_OPERANDS) return fail(F::OperandCount, i);
        if (s->n_operands && !s->operands) return fail(F::MissingOperands, i);
        if (op.weights.size() != op.weight_opd.size()) return fail(F::ParallelSize, i);
        if (op.weights.size() > INT32_MAX) return fail(F::WeightCount, i);
        if (op.lora_declined) return fail(F::LoraDeclined, i);
        if (op.optional_declined && !op.weights.empty()) return fail(F::DeclinedWeights, i);

        int fixed = 0, required = 0, tables = 0;
        for (int k = 0; k < s->n_operands; ++k) {
            const int role = s->operands[k].role;
            if (role < RAD_OPD_IN || role > RAD_OPD_WTAB) return fail(F::BadRole, i, k);
            if (role == RAD_OPD_WEIGHT) {
                ++fixed;
                if (!s->operands[k].optional) ++required;
            }
            if (role == RAD_OPD_WTAB) ++tables;
        }
        if (op.optional_declined) continue;

        /* With no tables, optionality sets only a lower bound. Even when
         * an interior optional is absent at issue, declare fills the first
         * n fixed positions. With tables, every fixed slot consumes one
         * and the first remainder tables take one extra member apiece. */
        const int n = static_cast<int>(op.weights.size());
        if (n < (tables ? fixed + tables : required)) {
            // Identify the first unmet minimum slot, even on a short declaration.
            int left = n;
            for (int k = 0; k < s->n_operands; ++k) {
                const auto& operand = s->operands[k];
                const bool needed = operand.role == RAD_OPD_WTAB ||
                    (operand.role == RAD_OPD_WEIGHT && (tables || !operand.optional));
                if (needed && left-- == 0) return fail(F::TooFewWeights, i, k);
            }
            return fail(F::TooFewWeights, i);
        }
        if (!tables && n > fixed) return fail(F::TooManyWeights, i);
        const int per_table = tables ? (n - fixed) / tables : 0;
        const int remainder = tables ? (n - fixed) % tables : 0;
        int table = 0;
        std::size_t at = 0;
        for (int k = 0; k < s->n_operands && at < op.weights.size(); ++k) {
            const int role = s->operands[k].role;
            const bool is_table = role == RAD_OPD_WTAB;
            if (role != RAD_OPD_WEIGHT && !is_table) continue;
            const int count = is_table ? per_table + (table++ < remainder) : 1;
            const auto start = at;
            for (int j = 0; j < count; ++j, ++at) {
                if (at == op.weights.size() || op.weight_opd[at] != k) return fail(F::Position, i, k);
                if (!op.weights[at] || op.weights[at] >= p.weights.size()) return fail(F::BadHandle, i, k);
            }
            if (!is_table) continue;
            /* ensure_weight_table also stores membership indices in int32. */
            if (!extra_add(members, count) || members > INT32_MAX) return fail(F::MembershipOverflow, i, k);
            run.assign(op.weights.begin() + start, op.weights.begin() + at);
            std::sort(run.begin(), run.end());
            for (std::size_t j = 1; j < run.size(); ++j)
                if (run[j] != run[j - 1] + 1) return fail(F::Noncontiguous, i, k);
            std::int64_t raw;
            if (!extra_product(raw, {count, sizeof(void*)}) || raw > INT64_MAX - align ||
                !extra_add(total, rad::align_up(raw, align))) return fail(F::ByteOverflow, i, k);
        }
        if (at != op.weights.size()) return fail(F::TooManyWeights, i);
    }
    bytes = total;
    return true;
}

/* Ctx::bind_routing and FileStager::init. Bring-up supplies the mover and
 * callback even when no layers ultimately need reads. Scratch is attempted
 * before that decision. An arena table saves only the device allocation. */
inline bool extra_routes(const rad::Program& p, const rad::Plan& plan, CardExtraPins& pins, std::int64_t& rows) {
    const auto experts = p.meta.n_expert;
    auto layers = p.meta.n_layers;
    if (layers <= 0 || experts < 0 || experts > INT32_MAX) return false;
    for (std::size_t i = 1; i < p.weights.size(); ++i) {
        const auto& g = p.weights[i].decl.group;
        if (g.expert < 0) continue;
        if (!experts) return false;
        layers = std::max(layers, std::int64_t{g.layer} + 1);
    }
    if (layers > INT32_MAX) return false;
    if (!experts) {
        for (const auto& u : plan.units)
            if (u.access == RAD_ACCESS_CONDITIONAL && u.expert >= 0) return false;
        return !p.route_table;
    }
    if (!extra_product(pins.file_routes, {experts, sizeof(std::int32_t)}) ||
        !extra_product(rows, {layers, pins.file_routes}) ||
        !extra_product(pins.route_banks, {rad::kRouteBanks, rows})) return false;
    if (p.route_table) {
        if (p.route_table >= p.buffers.size()) return false;
        const auto& b = p.buffers[p.route_table];
        if (b.decl.domain != RAD_DOMAIN_DEVICE || b.decl.kind != RAD_BUF_PERSIST ||
            b.decl.dtype != RAD_I32 || b.bytes < rows) return false;
        rows = 0;
    }
    return true;
}

/* Engine::step_state_init / depth_rule_setup. The device planes are already
 * in the arena. Use the declared state pitch, not max_seqs or the tuned depth. */
inline bool extra_draft(const rad::Program& p, const rad::Config& c, CardExtraPins& pins) {
    const auto& d = p.drafter;
    if (p.ctx.draft_coupling != int(c.draft_coupling) ||
        (c.draft_depth_load && !c.draft_depth_adaptive) ||
        (c.draft_verify_block && (c.draft_verify_traversal || c.draft_depth_adaptive)) ||
        (d.kind != RAD_DRAFT_NONE && d.kind != RAD_DRAFT_SERIAL && d.kind != RAD_DRAFT_BLOCK) ||
        (d.kind == RAD_DRAFT_NONE ? d.depth != 0 : d.depth <= 0) ||
        (c.n_spec > 0 && d.depth && d.depth != c.n_spec &&
         !(d.kind == RAD_DRAFT_BLOCK && c.draft_hybrid && d.depth == c.n_spec_head && d.depth < c.n_spec)))
        return false;
    if (!c.draft_coupling)
        return !c.draft_depth_adaptive && !c.draft_verify_traversal && !c.draft_verify_block;
    if (!c.n_spec || !d.depth || d.depth > RAD_MTP_COUPLE_MAX_ROUNDS ||
        (c.draft_depth_adaptive && (p.drafter_tree || c.draft_window == rad::DraftWindow::Adaptive)))
        return false;
    const rad::BufferInfo *draw = nullptr, *state = nullptr;
    for (std::size_t i = 1; i < p.buffers.size(); ++i) {
        const auto& b = p.buffers[i];
        if (b.name.ends_with("mtp_couple_draws")) draw = &b;
        if (b.name.ends_with("mtp_couple_state")) state = &b;
    }
    if (!draw || !state || draw->decl.rank < 1 || draw->decl.shape[0] < c.max_seqs ||
        draw->decl.domain != RAD_DOMAIN_DEVICE || state->decl.domain != RAD_DOMAIN_DEVICE) return false;
    const auto& sd = state->decl;
    if (sd.rank != 3 || sd.shape[0] < d.depth || sd.shape[1] < c.max_seqs ||
        sd.shape[2] != std::int64_t{RAD_MTP_COUPLE_STATE_WORDS}) return false;
    return extra_product(pins.couple_draw, {c.max_seqs, sizeof(RadMtpCoupleDraw)}) &&
           extra_product(pins.couple_readback, {d.depth, sd.shape[1], sizeof(RadMtpCoupleState)}) &&
           draw->bytes >= pins.couple_draw && state->bytes >= pins.couple_readback &&
           (!c.draft_depth_adaptive || extra_product(pins.depth_readback,
               {RAD_MTP_COUPLE_MAX_ROUNDS, sd.shape[1], sizeof(RadMtpCoupleState)}));
}

/* Engine::declare_sampler caps sampler.tokens at a step's maximum rows.
 * Engine::stage_scored_rows grows a single buffer for BOTH scoring modes.
 * Bound the union using Scheduler::add_locked's per-request and the engine's
 * step-wide caps. Keep the actual (+1) and (+width) intermediates in range. */
inline bool extra_lazy_rank(const rad::Program& p, const rad::Config& c,
                            const rad::SamplerConfig& s, rad_buf tok, CardExtraPins& pins, int shard) {
    const auto width = s.n_vocab_local;
    const auto seqs = c.max_seqs;
    /* BatchBuilder preserves every group position including handle zero.
     * stream_probe_issue allocates before testing any group's stream pointer,
     * even for resident KV. This is outside the batch ring and KV pool. */
    if (p.kv_groups.empty() || p.kv_groups.size() > INT32_MAX ||
        !extra_product(pins.group_counters,
                       {static_cast<std::int64_t>(p.kv_groups.size()), 16, sizeof(std::int32_t)}))
        return false;
    if (!tok || tok >= p.buffers.size() || !p.logits_buf || p.logits_buf >= p.buffers.size() ||
        (shard < 0 ? (s.rank || s.world_size != 1 || s.vocab_off)
                   : ((c.tp != 2 && c.tp != 4) || s.rank != shard || shard >= c.tp ||
                      s.world_size != c.tp || width <= 0 || s.vocab_off < 0 ||
                      (width < s.n_vocab ? s.vocab_off > s.n_vocab - width : s.vocab_off != 0))) ||
        c.max_tok <= 0 ||
        s.max_seqs != seqs || s.max_tok != c.max_tok || s.max_spec != c.n_spec ||
        s.draft_coupling != c.draft_coupling || s.draft_verify_block != c.draft_verify_block ||
        s.draft_verify_traversal != c.draft_verify_traversal ||
        s.n_vocab <= 0 || s.n_vocab != p.meta.n_vocab || (shard < 0 && width < s.n_vocab) || width > INT32_MAX ||
        seqs > INT32_MAX || c.max_tok > INT32_MAX || c.n_spec > rad::RAD_SCHED_MAX_SPEC) return false;
    std::int64_t rows;
    if (!extra_product(rows, {seqs, std::int64_t{c.n_spec} + 1})) return false;
    rows = std::min(rows, std::max(c.max_tok, seqs));
    const auto& tokens = p.buffers[tok];
    const auto& logits = p.buffers[p.logits_buf].decl;
    std::int64_t required;
    if (logits.rank != 2 || logits.dtype != RAD_F32 || logits.shape[1] != width ||
        !extra_product(required, {rows, width, sizeof(float)}) || p.buffers[p.logits_buf].bytes < required ||
        logits.shape[0] < rows || tokens.decl.rank != 1 || tokens.decl.shape[0] != rows ||
        tokens.decl.dtype != RAD_I32 || tokens.decl.kind != RAD_BUF_PERSIST ||
        tokens.decl.domain != RAD_DOMAIN_DEVICE ||
        !extra_product(pins.token_bound, {rows, sizeof(std::int32_t)}) ||
        tokens.bytes < pins.token_bound) return false;

    std::int64_t score_rows = seqs;
    if (p.score_hidden || p.score_table) {
        if (!p.score_hidden || !p.score_table || p.score_hidden >= p.buffers.size() ||
            p.score_table >= p.weights.size()) return false;
        const auto& h = p.buffers[p.score_hidden].decl;
        const auto& w = p.weights[p.score_table].decl;
        if (h.rank != 2 || w.rank != 2 || h.dtype != RAD_BF16 || w.dtype != RAD_BF16 ||
            h.shape[0] < seqs || w.shape[0] < s.n_vocab || h.shape[1] != w.shape[1] ||
            !extra_product(required, {seqs, h.shape[1], sizeof(std::uint16_t)}) ||
            p.buffers[p.score_hidden].bytes < required) return false;
        /* seqs is a positive int32 count, so both the product and sum fit. */
        const auto ids = std::min<std::int64_t>({65536, 4096 * seqs, s.n_vocab});
        std::int64_t need;
        if (!extra_product(need, {seqs + ids, h.shape[1]}) || !extra_add(need, 1)) return false;
        need /= 2;   /* bf16 elements to floats, then whole logits rows */
        if (!extra_add(need, width)) return false;
        score_rows = std::max(seqs, (need - 1) / width);
    }
    return extra_product(pins.score_bound, {score_rows, width, sizeof(float)});
}

inline bool extra_lazy(const rad::Program& p, const rad::Config& c,
                       const rad::SamplerConfig& s, rad_buf tok, CardExtraPins& pins) {
    return extra_lazy_rank(p, c, s, tok, pins, -1);
}

}  // namespace detail

/* Mirror step_state_init's sort/unique and one-element floor. Read the EOG
 * vector only here, without changing the tokenizer or retaining a view. */
[[nodiscard]] inline CardExtraResult card_extras(const CardPlacement& placed, const CardFinalReading& final,
                                                 const CardExtraFacts& facts) {
    auto refuse = [](std::string code, std::string text) -> CardExtraResult {
        return {std::nullopt, std::move(code), std::move(text)};
    };
    const auto& pass = placed.pass;
    const auto& p = pass.program;
    const auto& c = pass.effective;
    if (&pass != &facts.pass || !facts.sampler || !facts.tokens || !facts.eog ||
        !facts.cpu_tail.has_value() || !facts.xp_supported.has_value() || !facts.op_diagnostics.has_value())
        return refuse("bad-view", "need the sampler, vocabulary and runtime facts from this planning pass");
    if (*facts.cpu_tail || *facts.xp_supported || *facts.op_diagnostics || placed.facts.prefetch ||
        placed.facts.held_out || p.ctx.calib_dir || p.ctx.calib_tokens ||
        (facts.table_miss != CardTableMiss::Refuse && facts.table_miss != CardTableMiss::SeparateGrant) ||
        p.ctx.cvec || p.cvec_slots || !p.lora_sites.empty() || !p.lora_pools.empty())
        return refuse("unsupported", "uncovered optional runtime allocations or unguarded table growth");
    for (const auto* cfg : {&pass.requested, &c, &placed.rank_cfg}) {
        if (cfg->calib() || !cfg->calib_dir.empty() || cfg->diagnose_mode() ||
            cfg->autodiagnose_mode() || cfg->profile_ops ||
            cfg->draft_coupling != c.draft_coupling || cfg->draft_depth_adaptive != c.draft_depth_adaptive ||
            cfg->draft_verify_block != c.draft_verify_block ||
            cfg->draft_verify_traversal != c.draft_verify_traversal)
            return refuse("unsupported", "need ordinary serving with stable draft settings");
    }
    /* Also excludes HostPageable weights, streaming, handoff, host prefix,
     * KL, generators, embedding and multi-rank paths. Preserve its refusals. */
    auto base = card_base_request(placed, final);
    if (!base.needs_coverage_and_admission) return refuse(std::move(base.code), std::move(base.text));

    CardExtras out;
    out.base = std::move(*base.needs_coverage_and_admission);
    out.table_miss = facts.table_miss;
    auto& h = out.pins;
    std::int64_t route_rows = 0;
    if (!detail::extra_tables(p, h.weight_tables))
        return refuse("invalid-tables", "missing schema or invalid or overflowing declared operand runs");
    if (!detail::extra_routes(p, pass.plan, h, route_rows))
        return refuse("invalid-routing", "missing or overflowing routing geometry or invalid arena table");
    if (!detail::extra_draft(p, c, h))
        return refuse("invalid-draft", "unsupported drafter or missing, short or overflowing coupling planes");
    if (!detail::extra_lazy(p, c, *facts.sampler, facts.tokens, h))
        return refuse("invalid-readback", "invalid batch groups, sampler, token capacity or scored row bound");
    if (facts.eog->size() > INT32_MAX)
        return refuse("overflow", "end-of-generation count exceeds the step interface");
    auto ids = *facts.eog;
    for (auto id : ids)
        if (id < 0 || id >= p.meta.n_vocab) return refuse("invalid-eog", "token outside the vocabulary");
    std::sort(ids.begin(), ids.end());
    const auto count = std::unique(ids.begin(), ids.end()) - ids.begin();
    std::int64_t eog;
    if (!detail::extra_product(eog, {std::max<std::int64_t>(1, count), sizeof(std::int32_t)}) ||
        !detail::extra_product(h.step_slots, {c.max_seqs, sizeof(rad::StepSlot)}))
        return refuse("overflow", "step state size exceeds int64");

    /* The real sampler stages are already live. Pool slices, arena buffers
     * (including the prefill ring and draft planes), batch/media, KV, towers,
     * store and relay belong to the base. No credit against misc or floor. */
    for (auto pin : {h.weight_tables, h.route_banks, h.file_routes, h.step_slots, h.couple_draw,
                     h.couple_readback, h.depth_readback, h.score_bound, h.token_bound, h.group_counters})
        if (!detail::extra_add(out.additional_pins, pin)) return refuse("overflow", "additional pins exceed int64");
    const auto& need = out.base.ordinary_and_bound;
    auto required = final.host.floor;
    for (auto part : {need.pinned, need.checkpoint_pin_bound, need.pageable, need.misc, out.additional_pins})
        if (!detail::extra_add(required, part)) return refuse("overflow", "combined host requirement exceeds int64");

    if (h.weight_tables) out.device.push_back({CardExtraKind::WeightTables, h.weight_tables});
    if (route_rows) out.device.push_back({CardExtraKind::RouteRows, route_rows});
    out.device.push_back({CardExtraKind::StepSlots, h.step_slots});
    out.device.push_back({CardExtraKind::Eog, eog});
    auto raw = need.vram_committed;
    for (const auto& d : out.device)
        if (!detail::extra_add(raw, d.bytes)) return refuse("overflow", "combined device requirement exceeds int64");
    if (raw > placed.facts.capacity) return refuse("insufficient-vram", "raw allocations exceed card capacity");
    return {std::move(out), {}, {}};
}

}  // namespace brl::brt
