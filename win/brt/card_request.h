/* card_request.h -- Windows TP1, engine side of the private W3 boundary.
 * Pure conversion of one live planning pass, after placement and any store drop.
 * No reader, planner, report, reservation or allocation. Include from the core
 * adapter and its host tests only (the BRT object target has no engine types). */
#pragma once

#include "brt/plan_capture.h"
#include "device/device.h"
#include "mem/vram_fit.h"
#include "runtime/arena.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace brl::brt {

/* Copy at the KV and batch probe. The fit can subsequently edit cfg_ in place. */
struct CardProbeShape {
    std::int64_t ctx, seqs, tokens, slots, interval;
    std::int64_t prefix_mib;
    int spec;
    rad::DraftWindow window;
    bool prefix, draft_window, disk, stream;
    std::string checkpoint_dtype, kv_dtype;

    explicit CardProbeShape(const rad::Config& c)
        : ctx(c.max_ctx), seqs(c.max_seqs), tokens(c.max_tok), slots(c.checkpoint_slots),
          interval(c.checkpoint_interval), prefix_mib(c.prefix_cache_mib), spec(c.n_spec),
          window(c.draft_window), prefix(c.prefix_cache),
          draft_window(c.checkpoint_draft_window), disk(!c.checkpoint_dir.empty()),
          stream(kv_streaming_possible(c)), checkpoint_dtype(c.checkpoint_dtype), kv_dtype(c.kv_cache_dtype) {}
    bool operator==(const CardProbeShape&) const = default;
};

/* TP1 Qwen4 DF2 and serial MTP. Preserve the all-paged planning allowance per slab.
 * PrefixCache actually skips windows, so size its transfers independently. */
class CardPrefix {
    using B = std::int64_t;
    struct Group {
        int index;
        B block, bytes, layers;
        bool window, replicated;
        bool operator==(const Group&) const = default;
    };
    std::vector<Group> groups_;
    CardPrefix() = default;

public:
    static constexpr B cap = 2048LL * rad::kMiB, context = 200000;
    struct Transfer {
        B block = 0, entry = 0, count = 0, batch = 0, copy = 0, chain = 0;
        B stage = 0, index = 0, device = 0;
        bool operator==(const Transfer&) const = default;
    };
    bool same_shape(const CardPrefix& p) const { return groups_ == p.groups_; }
    bool bound(const RankNeed& n, B checkpoint) const {
        return checkpoint > 0 && checkpoint_ == checkpoint && pins_ == n.pinned &&
               pages_ == n.pageable && vram_ == n.vram_committed && pools_ == n.vram_pools &&
               card_ == n.card;
    }
    const Transfer& live() const { return live_; }
    B stage_limit() const { return stage_; }
    B index_limit() const { return index_; }
    B device_limit() const { return rounded(stage_) + rounded(index_); }
    B slots() const { return cap / live_.entry; }
    B arena() const { return slots() * live_.entry; }
    B pageable() const { return pageable_; }

    template<class KV>
    static std::optional<CardPrefix> read(const KV& kv) {
        CardPrefix p;
        std::size_t i = 0;
        for (const auto& g : kv.plans()) {
            if (g.index < 0 || static_cast<std::size_t>(g.index) != i++) return std::nullopt;
            if (!g.paged()) continue;
            if (g.zero || g.streamed() || g.n_layers <= 0 || g.block_size <= 0 || g.block_size > context ||
                g.bytes_per_block <= 0 || g.bytes_per_block > cap || g.bytes_per_block % g.n_layers)
                return std::nullopt;
            p.groups_.push_back({g.index, g.block_size, g.bytes_per_block, g.n_layers,
                                 g.kind == RAD_KV_WINDOW, g.replicated});
        }
        Transfer planned;
        if (!p.measure(false, p.live_) || !p.measure(true, planned)) return std::nullopt;
        p.stage_ = std::max(planned.stage, p.live_.stage);
        p.index_ = std::max(planned.index, p.live_.index);
        // HostArena::open: pin_cnt_, bits_, deferred_free_. Round each vector
        // separately and retain the pageable allowance through destruction.
        const B n = p.slots();
        if (n < 1 || n > INT32_MAX) return std::nullopt;
        p.pageable_ = rounded(4 * n) + 2 * rounded(8 * ((n + 63) / 64));
        return p;
    }

    bool entries(const std::vector<std::int32_t>& ids) const {
        if (ids.size() != static_cast<std::size_t>(live_.count)) return false;
        std::size_t i = 0;
        for (const auto& g : groups_) {
            if (g.window) continue;
            for (B j = 0; j < live_.block / g.block; ++j)
                if (ids[i++] != g.index) return false;
        }
        return i == ids.size();
    }

    // W2 already moved the entire cap from misc to ordinary pins. Add only
    // the TP1 leader's pinned transfer index and HostArena bookkeeping.
    [[nodiscard]] bool charge(RankNeed& n, B w2_prefix, B checkpoint) {
        if (checkpoint_ || w2_prefix != cap || checkpoint <= 0 || n.checkpoint_pin_bound ||
            n.pinned < cap || n.pinned - cap < checkpoint || n.pinned > INT64_MAX - live_.index ||
            n.pageable < 0 || n.pageable > INT64_MAX - pageable_ ||
            !n.vram_committed_known || !n.vram_pools_known || n.vram_pools <= 0 ||
            n.vram_committed < n.vram_pools || n.vram_committed - n.vram_pools < device_limit()) return false;
        n.pinned += live_.index;
        n.pageable += pageable_;
        pins_ = n.pinned;
        pages_ = n.pageable;
        vram_ = n.vram_committed;
        pools_ = n.vram_pools;
        card_ = n.card;
        checkpoint_ = checkpoint;
        return true;
    }

private:
    // Stage <= 4096 * cap, index <= INT32_MAX elements, slot count <= INT32_MAX.
    static B rounded(B n) { return ((n - 1) / RAD_ALIGN_POOL + 1) * RAD_ALIGN_POOL; }
    bool measure(bool windows, Transfer& t) const {
        t.block = 1;
        for (const auto& g : groups_) {
            if (!windows && g.window) continue;
            const B mul = g.block / std::gcd(t.block, g.block);
            if (t.block > context / mul) return false;
            t.block *= mul;
        }
        for (const auto& g : groups_) {
            if (!windows && g.window) continue;
            const B reps = t.block / g.block;
            if (reps > INT32_MAX - t.count || reps > (cap - t.entry) / g.bytes) return false;
            t.count += reps;
            t.entry += reps * g.bytes;
        }
        if (!t.entry) return false;
        // TierExec::sizes and alloc_device, TP1 without handoff. kRing is
        // private. Recheck sizes and the native pin deltas at configure.
        t.batch = std::clamp<B>((16LL << 20) / t.entry, 64, 4096);
        t.copy = 4 * t.batch;
        t.chain = (context - 1) / t.block + 2;
        const B width = t.copy + 4 * t.chain;
        if (t.count > INT32_MAX / width) return false;
        t.index = 4 * t.count * width;
        t.stage = t.batch * t.entry;
        t.device = rounded(t.stage) + rounded(t.index);
        return true;
    }

    B pins_ = 0, pages_ = 0, vram_ = 0, pools_ = 0, checkpoint_ = 0;
    int card_ = -1;
    Transfer live_;
    B stage_ = 0, index_ = 0, pageable_ = 0;
};

/* One stack object per Engine::plan attempt. Keep it and its referents in place
 * until conversion returns. requested is the separate entry copy. The program
 * and plan are the rank's own objects, read after the final ring and placement.
 * Missing measurements are never represented by a zero-initialized charge. */
struct CardPlanPass {
    const rad::Config& requested;
    const rad::Config& effective;
    const rad::Program& program;
    const rad::Plan& plan;
    const CardProbeShape probe;

    CardPlanPass(const rad::Config& launch, const rad::Config& cfg, const rad::Program& prog,
                 const rad::Plan& placement)
        : requested(launch), effective(cfg), program(prog), plan(placement), probe(cfg) {}
    CardPlanPass(const CardPlanPass&) = delete;
    CardPlanPass& operator=(const CardPlanPass&) = delete;

    struct Path { bool host_device, ppc, pipeline, broker; };
    std::optional<Path> path;   /* engine state outside Config */
    int ranks = 0, rank = -1, device = -1, selected_bus = -1;
    int identified_device = -1;
    std::string identified_bdf;     /* identify_devices, independent of the planning reading */
    std::optional<RadDeviceProps> planning_props;   // before adjusting for hidden use
    CardReading card;               /* BDF used for holders, identity match and dedicated capacity */
    std::int64_t from_unix_ms = -1;
    std::int64_t probed = 0, slot = -1, store = -1;
    std::int64_t step_device = -1;   /* late_step_bytes_, batch only */
    std::optional<CardPrefix> prefix;  /* same successful KV probe, before placement */
    std::optional<bool> drafter_snap;   /* actual drafter_window_snap(program) passed to the probe */
    std::int64_t raw_arenas = -1, host_late = -1, staging = -1, handoff = -1, kl = -1;
};

/* Keep the two observations tied to their original attempt, even for two
 * identical launches on the same bus in the same millisecond. */
struct CardPlacement {
    const CardPlanPass& pass;
    const rad::Config& rank_cfg;
    const rad::VramFacts& facts;
    FitReading fit;
    bool planned = false;
    std::optional<bool> drafter_snap;
    std::int64_t tower_pins = -1, relay_scratch = -1;
    std::string profile;
};

struct CardFinalReading {
    const CardPlanPass& pass;
    HostReading host;
    std::int64_t to_unix_ms = -1;
};

/* Deliberately no Request or conversion to one. Only the base charges are known.
 * The owner must cover native allocations and obtain fresh live admission. */
struct CardBase {
    Identity identity;
    std::vector<Setting> settings;
    int device = -1;
    std::string bdf;
    RankNeed ordinary_and_bound;
    CheckpointBound checkpoint;
    std::int64_t slot = -1;
    std::optional<CardPrefix> prefix{};
};

struct CardBaseResult {
    std::optional<CardBase> needs_coverage_and_admission;
    std::string code, text;
};

namespace detail {

/* The old one-argument entry remains closed to host tiers. The private
 * adapter must select the reviewed arm and capture its planning geometry. */
inline bool card_mtp_prefix(const rad::Config& c) {
    return model_label(c.model) == "qwen4-35b-a3b-iq4r-v4.rad";
}

inline bool card_settings_supported(const rad::Config& c, bool prefix = false) {
    if (c.prefix_cache_mib || prefix) {
        const bool mtp = card_mtp_prefix(c);
        if (mtp ? (c.n_spec != 2 || c.checkpoint_draft_window || c.given.count("--checkpoint-draft-window"))
                : (!c.checkpoint_draft_window || model_label(c.model) != "qwen4-35b-a3b-iq4r-v4-df2.rad"))
            return false;
        if (!prefix || c.prefix_cache_mib != 2048 || !c.prefix_cache || !c.prefix_exact ||
            c.max_ctx != CardPrefix::context || c.max_seqs != 4 || c.max_tok != 2048 ||
            c.kv_cache_dtype != "i8" || c.kv_host_tokens || !c.prefix_cache_save.empty() ||
            c.checkpoint_slots != 32 || c.checkpoint_interval != 2048 ||
            c.checkpoint_dtype != "f32" || c.state_cache_dtype != "f32" ||
            c.draft_window != rad::DraftWindow::Adaptive || !c.draft_hybrid ||
            c.ngram_placement != rad::TablePlacement::Disk || !c.draft_model.empty() ||
            !c.weight_sidecar.empty() || c.deterministic) return false;
    }
    return c.tp == 1 && !c.process_per_card && c.ppc_rank == -1 && !c.plan_only &&
           c.plan_estimate_bus == -1 && !c.pipe_remote_drafter && !c.vram_claim && !c.kv_reserve &&
           !c.kld() && !c.handoff_pool_mib && !c.handoff_p2p_mib && c.prefill_model.empty() &&
           c.checkpoint_dir.empty() && !c.kv_resident && !c.kv_streams &&
           !c.lora.enabled() && c.ngram_share_dir.empty() && c.control_vector_slots == 0 &&
           c.control_vector == "disabled" && c.control_vector_file.empty() &&
           c.host_pool_mib >= 0 && c.embedding_host_mib >= 0 &&
           c.host_pool_mib <= INT64_MAX - c.embedding_host_mib;
}

inline bool card_fit_matches(const CardPlanPass& p, const FitReading& f) {
    const auto& a = p.requested;
    const auto& e = p.effective;
    if (!f.ran || f.ctx_before != p.probe.ctx || f.ctx_after != e.max_ctx ||
        f.seqs_before != p.probe.seqs || f.seqs_after != e.max_seqs ||
        f.disk_before != a.weights_disk_tier || f.disk_after != e.weights_disk_tier ||
        (f.disk_before && !f.disk_after) ||
        (f.disk_before != f.disk_after && a.given.count("--weights-disk-tier"))) return false;
    if (!f.store_set)
        return !f.store_dropped && !f.store_mib && !rad::fit_ram_store(e) && a.expert_ram_mib == e.expert_ram_mib;
    if (f.disk_before || !f.disk_after || a.expert_ram_mib || a.given.count("--expert-ram-mib") ||
        f.store_mib <= 0) return false;
    const auto bytes = f.store_dropped ? p.plan.disk_bytes : p.plan.ram_bytes;
    if (bytes <= 0 || 1 + (bytes - 1) / rad::kMiB != f.store_mib) return false;
    return f.store_dropped ? !rad::fit_ram_store(e) && !e.expert_ram_mib
                           : rad::fit_ram_store(e) && f.store_mib == e.expert_ram_mib;
}

/* Guard Plan::expert_tiers' unchecked adds. Verify the actual packed store
 * against the final held units, including conditional non-expert units. */
inline bool card_plan_fits(const rad::Plan& plan, const rad::Config& rank) {
    if (plan.vram_shortfall || !plan.fits() ||
        (plan.strategy != rad::Strategy::AllVram && plan.strategy != rad::Strategy::ExpertTiered &&
         plan.strategy != rad::Strategy::LayerOffload) ||
        plan.dynamic == rank.deterministic || plan.ngram_copy_bytes != 0 ||
        plan.ram_bytes < 0 || plan.ram_bytes % RAD_ALIGN_UNIT != 0 ||
        rank.vram_weights_mib <= 0 || rank.vram_kv_mib <= 0 ||
        rank.vram_weights_mib > INT64_MAX / rad::kMiB || rank.host_pool_total_mib() > INT64_MAX / rad::kMiB ||
        plan.vram_budget != rank.vram_weights_mib * rad::kMiB) return false;
    auto remaining = rank.host_pool_total_mib() * rad::kMiB;
    for (auto part : {plan.embedding_host_bytes, plan.draft_host_bytes, plan.file_stage_reserve}) {
        if (part < 0 || part > remaining) return false;
        remaining -= part;
    }
    if (plan.host_budget != remaining) return false;
    std::int64_t total = 0, packed = 0, held = 0;
    for (const auto& u : plan.units) {
        if (u.bytes < 0 || u.bytes > INT64_MAX - total || u.tier < rad::Tier::VRAM ||
            u.tier > rad::Tier::Mapped || u.tier == rad::Tier::HostPageable ||
            (u.tier == rad::Tier::SSD && !rank.weights_disk_tier)) return false;
        total += u.bytes;
        if (!u.ram_held) continue;
        if (u.tier != rad::Tier::SSD || !u.file_direct || u.access != RAD_ACCESS_CONDITIONAL ||
            u.layer < 0 || u.bytes > INT64_MAX - RAD_ALIGN_UNIT) return false;
        const auto bytes = rad::align_up(u.bytes, RAD_ALIGN_UNIT);
        if (bytes > plan.ram_bytes - packed) return false;
        packed += bytes;
        ++held;
    }
    return packed == plan.ram_bytes && held == plan.ram_units;
}

/* The core arena helpers assume a successful buffer plan. Guard their
 * offset + size, align_up and scratch additions before reading either mark. */
inline bool card_arena_sized(const rad::Program& prog) {
    constexpr auto unit = kHostArenaAlignUnit;
    if (prog.logits_buf >= prog.buffers.size() || prog.scratch_regions < 1 || prog.scratch_regions > 2 ||
        prog.scratch_bytes < 0 || prog.scratch_bytes > INT64_MAX - unit ||
        prog.scratch_bytes_lane1 < -1 || prog.scratch_bytes_lane1 > prog.scratch_bytes) return false;
    auto room = INT64_MAX - rad::align_up(prog.scratch_bytes, unit);
    if (prog.scratch_regions == 2) {
        const auto lane = prog.scratch_bytes_lane1 < 0 ? prog.scratch_bytes : prog.scratch_bytes_lane1;
        room -= rad::align_up(lane, unit);
    }
    if (room < unit) return false;
    room -= unit;
    if (prog.arena_bytes < 0 || prog.arena_bytes > room || prog.arena_stage_bytes < 0) return false;
    if (prog.arena_stage_bytes && (prog.arena_stage_off < 0 || prog.arena_stage_off % unit ||
                                   prog.arena_bytes - prog.arena_stage_off != prog.arena_stage_bytes)) return false;
    for (std::size_t i = 1; i < prog.buffers.size(); ++i) {
        const auto& b = prog.buffers[i];
        const auto limit = b.decl.domain == RAD_DOMAIN_HOST ? INT64_MAX : room;
        if (b.bytes <= 0 || b.arena_offset < 0 || b.bytes > limit - b.arena_offset) return false;
    }
    return true;
}

}  // namespace detail

[[nodiscard]] inline CardBaseResult card_base_request(const CardPlacement& placed, const CardFinalReading& final) {
    auto refuse = [](std::string code, std::string text) -> CardBaseResult {
        return {std::nullopt, std::move(code), std::move(text)};
    };
    const auto& p = placed.pass;
    const auto& a = p.requested;
    const auto& e = p.effective;
    const auto& r = placed.rank_cfg;
    const auto& prog = p.program;
    const auto& v = placed.facts;
    const auto& h = final.host;
    if (&p != &final.pass || &a == &e || &a == &r)
        return refuse("bad-view", "need separate launch settings and observations from one planning pass");
    if (!p.path || p.path->host_device || p.path->ppc || p.path->pipeline || p.path->broker ||
        p.ranks != 1 || p.rank != 0 || p.card.rank != p.rank ||
        !placed.planned || prog.ctx.rank != p.rank || prog.ctx.world_size != 1 || prog.ctx.shape_probe ||
        !prog.logits_buf || prog.pooled_buf || prog.is_pass_driven())
        return refuse("unsupported", "need one successfully planned device text rank 0");
    for (const auto* cfg : {&a, &e, &r}) {
        if (!detail::card_settings_supported(*cfg, p.prefix.has_value()))
            return refuse("unsupported", "unsupported launch, host tier or device settings");
        if (cfg->model.empty() || cfg->model != e.model || cfg->model_revision != e.model_revision ||
            cfg->served_model_name != e.served_model_name ||
            (!cfg->devices.empty() && (cfg->devices.size() != 1 || cfg->devices.front() != p.device)))
            return refuse("inconsistent", "different model, revision, served name or device");
    }

    const auto card = read_card(p.card.bdf);
    if (card.bus < 0) return refuse(card.reason, "rank 0 needs a full domain-zero PCI address");
    /* read_card checks both hex digits, but the device field has only five bits. */
    if (p.card.bdf[8] > '1' || p.device < 0 || p.device != p.identified_device ||
        p.identified_bdf != p.card.bdf || p.selected_bus != card.bus || !p.card.integrated_known ||
        p.card.integrated || v.unified || v.host_reserve || v.host_pinned ||
        v.capacity <= 0 || p.card.vram != v.capacity)
        return refuse("card-mismatch", "need the selected discrete card, verified by ordinal and full BDF");

    const auto& s = p.probe;
    if (p.prefix) {
        const bool mtp = detail::card_mtp_prefix(a);
        if (a.n_spec != (mtp ? 2 : -1) || s.spec <= 0 || p.drafter_snap != !mtp ||
            (mtp && (prog.drafter.kind != RAD_DRAFT_SERIAL || prog.drafter.depth != 2)) ||
            p.slot <= 0 || e.ngram_resolved != rad::TablePlacement::Disk)
            return refuse("unsupported", "wrong Qwen4 draft, checkpoint or disk n-gram settings");
    }
    if (s.ctx <= 0 || s.seqs <= 0 || s.tokens <= 0 || s.spec < 0 || s.slots < -1 || s.interval < 0 ||
        s.stream || s.disk || !p.drafter_snap.has_value() || p.drafter_snap != placed.drafter_snap ||
        s != CardProbeShape(e) || s != CardProbeShape(r) || prog.ctx.max_ctx != s.ctx ||
        prog.ctx.max_seqs != s.seqs || prog.ctx.max_tok != s.tokens || prog.ctx.max_spec != s.spec ||
        a.max_ctx != s.ctx || a.max_seqs != s.seqs || a.checkpoint_slots != s.slots ||
        a.prefix_cache != s.prefix || a.checkpoint_draft_window != s.draft_window ||
        a.checkpoint_dtype != s.checkpoint_dtype || a.checkpoint_interval != s.interval ||
        a.draft_window != s.window || a.max_tok != s.tokens || (a.n_spec >= 0 && a.n_spec != s.spec) ||
        (*p.drafter_snap && (!s.spec || prog.drafter.kind != RAD_DRAFT_BLOCK || prog.drafter.depth <= 0)) ||
        !detail::card_fit_matches(p, placed.fit))
        return refuse("settings-changed", "unresolved or changed declaration, KV probe, batch sizing or fit");
    if (r.vram_weights_mib != e.vram_weights_mib || r.vram_kv_mib != e.vram_kv_mib ||
        r.host_pool_mib != e.host_pool_mib || r.embedding_host_mib != e.embedding_host_mib ||
        r.expert_ram_mib != e.expert_ram_mib || r.weights_disk_tier != e.weights_disk_tier ||
        r.weights_file_relayout != e.weights_file_relayout || r.deterministic != e.deterministic ||
        r.tower_resolved != e.tower_resolved || r.embedding_resolved != e.embedding_resolved ||
        r.ngram_resolved != e.ngram_resolved ||
        (e.ngram_resolved != rad::TablePlacement::Disk && e.ngram_resolved != rad::TablePlacement::Vram) ||
        (e.tower_resolved != rad::TablePlacement::Ram && e.tower_resolved != rad::TablePlacement::Vram) ||
        (e.embedding_resolved != rad::TablePlacement::Ram && e.embedding_resolved != rad::TablePlacement::Vram) ||
        (e.embedding_resolved == rad::TablePlacement::Ram) != (e.embedding_host_mib > 0) ||
        ((e.weights_file_relayout || e.expert_ram_mib > 0) && !e.weights_disk_tier) ||
        !detail::card_plan_fits(p.plan, r))
        return refuse("inconsistent", "placement or pool budgets disagree with the effective rank settings");

    if (p.plan.tower_host_bytes < 0 || placed.tower_pins < p.plan.tower_host_bytes ||
        placed.tower_pins % RAD_ALIGN_POOL ||
        (placed.tower_pins > 0) != (e.tower_resolved == rad::TablePlacement::Ram))
        return refuse("inconsistent", "need a full, aligned allowance for unshared tower pins");
    if (p.from_unix_ms < 0 || final.to_unix_ms < p.from_unix_ms ||
        !h.taken || h.stage != VerdictStage::FromThePlans)
        return refuse("stale-reading", "need the final host reading from this planning interval");
    if (!h.ok) {
        const auto code = host_refusal_code(h.why);
        return refuse(code.empty() ? "host-refused" : code, h.why);
    }
    if (!h.why.empty() || h.ram_total <= 0 || h.avail < 0 || h.avail > h.ram_total ||
        h.commit_avail < 0 || p.device >= h.pins.visible || h.pins.selected <= 0 || h.pins.selected > h.pins.visible ||
        h.pins.shared_budget.state != rad::hb::State::Known || h.pins.shared_budget.v < 0 ||
        h.pins.pin_override < 0 || h.pin_cap < 0)
        return refuse("invalid-reading", "incomplete or contradictory final host reading");

    /* Rebuild only the W2 capture used for charge conversion. host_late already
     * includes shared batch staging. Remove it once before rounding the arena. */
    PlanCapture c;
    c.from_unix_ms = p.from_unix_ms;
    c.to_unix_ms = final.to_unix_ms;
    c.last = h;
    c.fit = placed.fit;
    c.ranks = p.ranks;
    c.checkpoint_probed = p.probed;
    c.checkpoint_slot = p.slot;
    c.checkpoint_slots_given = s.slots;
    c.checkpoint_store = p.store;
    c.checkpoint_store_fixed = !p.store || (s.slots >= 0 && p.store < kCheckpointPlanCap);
    c.checkpoint_on_disk = s.disk;
    c.prefix_cache = s.prefix;
    c.handoff_pins = p.handoff;
    c.kl_pins = p.kl;
    c.kv_stream_possible = s.stream;
    c.generator_staging_unrecorded = prog.is_pass_driven();
    c.checkpoint_facts_read = true;
    static_assert(kHostArenaAlignUnit == RAD_ALIGN_UNIT);
    if (!detail::card_arena_sized(prog)) return refuse("invalid", "unresolved or overflowing buffer plan");
    if (p.staging <= 0 || p.host_late < p.staging ||
        !capture_activation_pins(c, {rad::arena_host_bytes(prog)}, p.ranks, p.raw_arenas, p.host_late - p.staging))
        return refuse("invalid", "missing or inconsistent host staging, arena or late pins");
    c.pins_read = true;
    const auto bound = checkpoint_reservation_bound(checkpoint_bound_inputs(c));
    if (bound.kind == CheckpointBoundKind::Unknown) return refuse("bound-unknown", bound.why);

    /* facts.arena predates the staging ring. Use the final program even when
     * there was no fit. Neither placement nor any probe is repeated here. */
    const auto arena = rad::arena_plan_bytes(prog, nullptr, nullptr);
    if (v.arena <= 0 || v.arena % RAD_ALIGN_UNIT || arena % RAD_ALIGN_UNIT ||
        arena - v.arena != rad::align_up(prog.arena_stage_bytes, RAD_ALIGN_UNIT) ||
        p.step_device <= 0 || v.staging < p.step_device || v.prefetch < 0 ||
        v.staging - p.step_device != (p.prefix ? p.prefix->device_limit() : 0))
        return refuse("invalid", "missing effective device arena, batch staging or prefetch");
    EngineView<rad::Config, rad::Plan> view;
    view.requested = &a;
    view.effective = &e;
    view.ranks.push_back({p.rank, placed.planned, &r, &p.plan, p.card.bdf, p.selected_bus,
                          {true, arena, v.staging, v.prefetch}});
    view.tower_pins = placed.tower_pins;
    view.staging_pins = p.staging;
    view.relay_scratch = placed.relay_scratch;
    view.profile = placed.profile;
    view.activation_pins = {true, c.host_arenas};
    view.checkpoint_pins = capture_checkpoint_pins(c);
    view.kv_mirror = capture_kv_mirror(c);
    view.generator_staging_unrecorded = c.generator_staging_unrecorded;
    const auto owner = engine_inputs(view);
    if (!owner.ok) return refuse(owner.code, owner.text);
    if (!owner.unknowns.empty() || owner.identity.model.empty())
        return refuse("incomplete-request", "unresolved launch settings or identity");
    const auto& rf = owner.figures.ranks.front();
    if (rf.pool > rf.pool_budget || rf.vram > rf.weights_pool_bytes)
        return refuse("inconsistent", "an expert tier exceeds its backing pool");

    const auto in = owner.view();   /* borrows only here, never across a move or return */
    /* Replay the actual host decision on its own inputs, including the allocated
     * store, before W2 regroups charges. No capacity escapes this comparison. */
    const auto ref = reference_recorded(in, recorded_admission(h), admission_capacity(h, 0));
    if (!ref.comparable || !ref.checked || !ref.ok) return refuse("inconsistent", ref.why);

    Request request;
    if (bound.kind == CheckpointBoundKind::UpperBound) {
        auto tag = tag_checkpoint_bound(c, in, LinkKvStream::Absent);
        if (!tag.ok) return refuse(tag.why, tag.text.empty() ? tag.bound.why : tag.text);
        request = std::move(tag.request);
    } else {
        if (!in.checkpoint_pins.known || in.checkpoint_pins.bytes != bound.bytes)
            return refuse("inconsistent", "exact store differs from the measured late pins");
        DryPlan built;
        if (!to_request(in, &built)) return refuse(built.code, built.text);
        request = std::move(built.request);
    }
    std::string why;
    if (incomplete_request(request, &why)) return refuse("incomplete-request", why);
    if (request.ranks.size() != 1 || !request.sections.empty())
        return refuse("inconsistent", "expected just one rank without shared sections");
    auto& need = request.ranks.front();
    if (need.rank != p.rank || need.card != card.bus || !need.vram_pools_known ||
        need.vram_committed > v.capacity)
        return refuse("inconsistent", "device or pool figures do not match the planned card");
    auto prefix = p.prefix;
    if (prefix && (bound.kind != CheckpointBoundKind::Exact || bound.cap_slots != 32 ||
                   !prefix->charge(need, owner.figures.prefix_tier, bound.bytes)))
        return refuse("inconsistent", "missing or overflowing Qwen4 prefix coverage");
    std::int64_t required = h.floor;
    for (auto bytes : {need.pinned, need.checkpoint_pin_bound, need.pageable, need.misc}) {
        if (bytes < 0 || bytes > INT64_MAX - required) return refuse("overflow", "host requirement exceeds int64");
        required += bytes;
    }
    return {CardBase{owner.identity, owner.settings, p.device, p.card.bdf, need, bound, p.slot,
                     std::move(prefix)}, {}, {}};
}

}  // namespace brl::brt
