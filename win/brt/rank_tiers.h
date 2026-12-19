/* Private W5, static TP2. Inspect both final plans against the same checked
 * main directory. Mapped inspection rechecks the borrowed file guard.
 * No payload reads, plugin calls, admission or fallback here. */
#pragma once

#include "brt/card_loader_walk.h"
#include "brt/ledger.h"
#include "brt/rank_ngram.h"
#include "mem/vram_fit.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <vector>

namespace brl::brt::rank_tiers {

using Size = std::int64_t;
inline constexpr int workers = 8;  // Mover::init ceiling, independent of sweep workers
inline constexpr Size block = card_loader::block;
static_assert(block == RAD_ALIGN_UNIT);

struct Rank {
    const rad::Program& program;
    const rad::Plan& plan;
    const rad::Config& config;  // final rank_cfg_, after any pool split
};

struct Read {
    rad_weight handle;
    Size store_offset;  // -1 for disk. A stored weight still needs a file read during fill.
    Size stored, first, dense, span, aligned;
    bool relaid;
    struct Plane {
        int selection;
        Size at, bytes;
        bool operator==(const Plane&) const = default;
    };
    std::array<Plane, RAD_ENC_MAX_PLANES> planes{};
    bool operator==(const Read&) const = default;
};

struct Cost {
    Size pinned_pool = 0, weights_pool = 0;    // whole pools already priced by RankEngine
    Size file_pins = 0, file_device = 0;       // carves INSIDE those pools
    Size pinned_used = 0, weights_used = 0;   // Pool::used immediately after Mover::init
    Size ram = 0, disk = 0;                   // padded units. Disk consumes no store.
    Size input_max = 0, relay = 0, bounce = 0, pageable = 0;
    Size fill_max = 0, fill_bounce = 0;  // minimum retained after a successful fill
    std::vector<Read> reads;
    bool operator==(const Cost&) const = default;
};
enum class Phase { Plan, Published };

// Publication is all-or-nothing. Keep the two observations together and
// immutable so callers cannot substitute a cheaper rank or a partial walk.
class Pair {
    std::array<Cost, 2> costs_{};
    // Preserve proof identity in Plan/Published equality. The engine must
    // keep all borrowed owners alive through both observations.
    std::optional<rank_ngram::Pair> mapped_;
    Pair() = default;
    template<class File>
    static std::optional<Pair> collect(const Rank&, const Rank&, const File&, Phase,
                                       const rank_ngram::Pair*);
    template<class File>
    friend std::optional<Pair> inspect(const Rank&, const Rank&, const File&, Phase);
    template<class File>
    friend std::optional<Pair> inspect(const rank_ngram::Rank&, const rank_ngram::Rank&,
                                       const File&, Phase, const rank_ngram::Pair&, rank_ngram::Main);
public:
    bool has_mapped_table() const { return mapped_.has_value(); }
    const rank_ngram::Pair* mapped_table() const { return mapped_ ? &*mapped_ : nullptr; }
    const Cost& operator[](std::size_t rank) const { return costs_.at(rank); }
    bool operator==(const Pair&) const = default;
};

namespace detail {
namespace walk = card_loader::walk_detail;
using walk::add;
using walk::product;
using walk::rounded;

// read_relaid reads the enclosing interval, including inter-plane gaps.
// Reuse only the whole-plane directory and layout primitives of the TP1
// walk. Never substitute world=1 for either of the mover predicates.
template<class File>
bool extent(const Rank& r, const File& file, Phase phase, rad_weight h, Size offset, Cost& out) {
    const auto reject = [&](const char* why) {
        RAD_ERR("W5 file tier rank %d weight %u: %s", r.plan.rank, unsigned(h), why);
        return false;
    };
    const auto& w = r.program.weights[h];
    if (w.source.empty() || w.source.find('\0') != std::string::npos ||
        w.decl.shard != RAD_SHARD_NONE || w.shard_lo || w.shard_hi || w.n_part_spans ||
        !w.row_order.empty() || w.widen || w.narrow || w.pad_cols ||
        w.n_sel <= 0 || w.n_sel > RAD_ENC_MAX_PLANES ||
        w.enc.n_planes <= 0 || w.enc.n_planes > RAD_ENC_MAX_PLANES ||
        w.stored_bytes > RAD_PLACE_FILE_WINDOW_BYTES ||
        w.stored_bytes > rad::file_zero_bytes()) {
        RAD_ERR("W5 extent: bytes=%lld zero=%lld shard=%d planes=%d selected=%d span=%d transforms=%d",
                (long long)w.stored_bytes, (long long)rad::file_zero_bytes(), int(w.decl.shard),
                int(w.enc.n_planes), int(w.n_sel), int(w.n_part_spans),
                int(!w.row_order.empty() || w.widen || w.narrow || w.pad_cols));
        return reject("encoding or shard");
    }
    const auto* e = file.find(w.source);
    walk::Shape decl;
    walk::Plane selected[RAD_ENC_MAX_PLANES]{};
    if (!e || !walk::shape(w.decl.rank, w.decl.shape, decl) ||
        walk::source(file, *e, w, decl, selected) != card_loader::WalkStatus::Ok ||
        !walk::stored(r.program, h, decl, true)) return reject("file directory or stored layout");
    const bool direct = rad::weight_file_direct(w, r.program.ctx.world_size);
    if (!direct && !rad::weight_file_relaid(r.program, w, r.program.ctx.world_size)) return reject("unsupported read");
    if (!direct) {
        const auto* ki = rad::weight_layout_kernel(r.program, w);
        if (!ki || !ki->layout || !ki->op || ki->domain != w.lay_dom ||
            r.program.ops[std::size_t(w.lay_op)].op != ki->op) return reject("layout kernel");
    }
    if (w.ptr || w.host_ptr || (phase == Phase::Plan && w.file_offset)) return reject("premature binding");
    if (phase == Phase::Published &&
        (w.tier != rad::Tier::SSD || w.site != rad::Site::DeviceStaged || w.slab_slot != -1 ||
         w.file_offset != std::uint64_t(selected[0].start))) return reject("published offset");

    Read read{h, offset, w.stored_bytes, INT64_MAX, 0, 0, 0, !direct};
    Size end = 0;
    for (int k = 0; k < w.n_sel; ++k) {
        const auto& d = selected[k];
        // source() checked dimensions and the containing blob before these sums.
        if (d.row != rad_dtype_bytes(w.enc.plane[w.sel[k]].dtype, d.cols) ||
            !add(read.dense, d.length)) return reject("plane stride");
        if (phase == Phase::Plan && (w.file_plane_offset[k] || w.file_plane_bytes[k])) return reject("premature plane binding");
        if (phase == Phase::Published &&
            (w.file_plane_offset[k] != std::uint64_t(d.start) ||
             w.file_plane_bytes[k] != d.length)) return reject("published plane");
        read.planes[k] = {w.sel[k], d.start, d.length};
        read.first = std::min(read.first, d.start);
        end = std::max(end, d.start + d.length);
    }
    const Size base = read.first / block * block;
    read.span = end - read.first;
    if ((direct && (w.n_sel != 1 || read.dense != w.stored_bytes)) ||
        !rounded(end - base, block, read.aligned) || read.aligned > RAD_PLACE_FILE_WINDOW_BYTES) return reject("window span");
    // read_held uses RelayIn even for identity. Direct disk extents go
    // straight into pinned windows. The EOF bounce belongs to FileTier.
    if (offset >= 0 || !direct) out.input_max = std::max(out.input_max, read.aligned);
    const bool tail = read.aligned > file.size() - base;
    if (tail) out.bounce = rad::kMiB;
    if (offset >= 0) {
        out.fill_max = std::max(out.fill_max, read.aligned);
        if (tail) out.fill_bounce = rad::kMiB;
    }
    out.reads.push_back(read);
    return true;
}

template<class File>
bool price(const Rank& r, int rank, const File& file, Phase phase, Cost& out,
           const rank_ngram::Pair* mapped) {
    const auto reject = [&](const char* why) {
        RAD_ERR("W5 tier inspection rank %d after %zu expert reads: %s", rank, out.reads.size(), why);
        return false;
    };
    using rad::Site;
    using rad::Tier;
    const auto& p = r.plan;
    const auto& prog = r.program;
    const auto& c = r.config;
    const auto n = prog.weights.size();
    Size budget, pool_mib = 0, host = 0, device = 0;
    if (c.tp != 2 || p.world_size != 2 || prog.ctx.world_size != 2 ||
        p.rank != rank || prog.ctx.rank != rank || prog.ctx.shape_probe ||
        prog.ctx.expert_file_tier != 1 || !c.deterministic || p.dynamic || c.copyless_residents ||
        c.process_per_card || c.ppc_rank != -1 || c.weight_prefetch || c.prefill_stage_static ||
        !c.weights_disk_tier || !c.weights_file_relayout || rad::fit_ram_store(c) ||
        c.placement != "expert_tiered" || p.strategy != rad::Strategy::ExpertTiered ||
        !p.fits() || p.vram_shortfall || !p.prefetch.empty() || p.slab_overhead ||
        p.tower_host_bytes || p.draft_host_bytes || p.ngram_copy_bytes || p.ngram_copy_card ||
        prog.meta.n_layers <= 0 || prog.meta.n_layers > INT32_MAX ||
        prog.meta.n_expert <= 0 || prog.meta.n_expert > INT32_MAX ||
        !n || n > INT32_MAX || p.weight.size() != n || p.unit_of_weight.size() != n ||
        p.units.empty() || p.units.size() >= n || p.classes.size() > p.units.size() ||
        c.expert_ram_mib <= 0 || !product(c.expert_ram_mib, rad::kMiB, budget) ||
        budget != p.ram_budget || !product(c.vram_weights_mib, rad::kMiB, out.weights_pool) ||
        !out.weights_pool || out.weights_pool != p.vram_budget ||
        !add(pool_mib, c.host_pool_mib) || !add(pool_mib, c.embedding_host_mib) ||
        !product(pool_mib, rad::kMiB, out.pinned_pool)) return reject("plan or fixed policy");
    if (mapped && (p.weight[0].unit != -1 || p.unit_of_weight[0] != -1 ||
                   p.weight[0].tier == Tier::Mapped || p.weight[0].bytes)) return reject("reserved handle");
    std::vector<unsigned char> seen(n);
    std::vector<Size> counts(p.classes.size());
    std::set<std::pair<int, int>> groups;
    std::map<int, Size> layers;
    std::vector<const rad::MoveUnit*> ranked;
    std::array<Size, rad::kTierCount> totals{};
    Size widest = 0, actual = 0, layer_max = 0, embedding = 0;
    Size held = 0, disk = 0, relaid = 0, planner_max = 0, forced = 0;
    for (std::size_t i = 0; i < p.units.size(); ++i) {
        const auto& u = p.units[i];
        // build_classes skips mapped units. The paired walk already checked
        // direct, single-plane, slotless Host layout and both reverse maps.
        // Count raw bytes in finish() totals only, never in a pool or store.
        if (u.tier == Tier::Mapped) {
            if (!mapped || u.weights.size() != 1) return reject("mapped unit");
            const auto h = u.weights.front();
            if (!h || h >= n || seen[h] ||
                !mapped->sole_table_member(rank, int(i), h, u.bytes) ||
                !add(totals[int(Tier::Mapped)], u.bytes)) return reject("mapped table membership");
            seen[h] = 1;
            continue;
        }
        const bool ssd = u.tier == Tier::SSD;
        Size stride;
        if (u.weights.empty() || u.weights.size() != u.offset.size() || u.bytes <= 0 ||
            u.layer == INT32_MAX || u.slab_class < 0 || std::size_t(u.slab_class) >= counts.size() ||
            !rounded(u.bytes, block, stride) || stride != u.slot_bytes ||
            stride != p.classes[u.slab_class].stride || u.movable || u.copy || u.slab_slot != -1 ||
            (u.ram_held && !ssd) || (u.layer >= 0 && !groups.emplace(u.layer, u.expert).second))
            return reject("unit or slab geometry");
        ++counts[u.slab_class];
        if (u.layer >= 0) widest = std::max(widest, stride);
        if (u.host_forced && (u.tier != Tier::HostPinned || u.layer >= 0 ||
                              !add(embedding, stride) || !add(forced, u.bytes))) return reject("forced embedding");
        if (ssd) {
            if (!u.file_direct || u.site != Site::DeviceStaged || u.pinned || u.draft_head ||
                u.access != RAD_ACCESS_CONDITIONAL || u.layer < 0 || u.layer >= prog.meta.n_layers ||
                u.expert < 0 || u.expert >= prog.meta.n_expert || !add(layers[u.layer], stride))
                return reject("staged expert eligibility");
            if (!std::isfinite(u.profile_share)) return reject("profile share");
            ranked.push_back(&u);
            layer_max = std::max(layer_max, layers[u.layer]);
            actual = std::max(actual, stride);
        } else if (u.tier == Tier::HostPinned) {
            if (u.site != Site::DeviceZeroCopy || !add(host, stride)) return reject("host placement");
        } else if (u.tier != Tier::VRAM || u.site != Site::Device || !add(device, stride))
            return reject("device placement");

        Size end = 0, unit_max = 0;
        bool relay = false;
        for (std::size_t j = 0; j < u.weights.size(); ++j) {
            const auto h = u.weights[j];
            if (!h || h >= n || seen[h]) return reject("duplicate weight");
            seen[h] = 1;
            const auto& w = prog.weights[h];
            const auto& pl = p.weight[h];
            if (w.alias_of || w.stored_bytes <= 0 || w.align <= 0 || block % w.align ||
                pl.unit != int(i) || p.unit_of_weight[h] != pl.unit || pl.tier != u.tier ||
                pl.site != u.site || pl.slab_slot != -1 || pl.bytes != w.stored_bytes ||
                !rounded(end, w.align, end) || u.offset[j] != end ||
                !add(end, pl.bytes) || end > u.bytes || !add(totals[int(u.tier)], pl.bytes))
                return reject("weight placement");
            if (!ssd) continue;
            Size offset = u.ram_held ? out.ram : -1;
            if (w.decl.group.layer != u.layer || w.decl.group.expert != u.expert ||
                w.decl.access != RAD_ACCESS_CONDITIONAL || (u.ram_held && !add(offset, u.offset[j])) ||
                !extent(r, file, phase, h, offset, out)) return reject("expert extent");
            relay |= out.reads.back().relaid;
            unit_max = std::max(unit_max, out.reads.back().dense);
        }
        if (end != u.bytes) return reject("packed unit length");
        if (!ssd) continue;
        if (relay != u.file_relaid || !add(u.ram_held ? out.ram : out.disk, stride)) return reject("relay accounting");
        if (u.ram_held) ++held;
        else ++disk;
        if (relay) {
            ++relaid;
            planner_max = std::max(planner_max, unit_max);  // includes direct siblings
        }
    }
    // Planner::hold_in_ram selects in profile order, whereas the mover
    // packs in plan order. Draft heads were excluded above.
    std::sort(ranked.begin(), ranked.end(), [](const auto* a, const auto* b) {
        if (a->profile_share != b->profile_share) return a->profile_share > b->profile_share;
        if (a->expert != b->expert) return a->expert < b->expert;
        return a->layer < b->layer;
    });
    Size remaining = budget;
    for (const auto* u : ranked) {
        if (u->ram_held != (u->slot_bytes <= remaining)) return reject("store ordering");
        if (u->ram_held) remaining -= u->slot_bytes;
    }
    for (std::size_t i = 1; i < n; ++i) {
        if (seen[i]) continue;
        const auto base = prog.weights[i].alias_of;
        if (!base || base >= i || !seen[base] || p.weight[base].tier == Tier::SSD ||
            p.weight[base].tier == Tier::Mapped ||
            p.weight[i].tier != p.weight[base].tier || p.weight[i].bytes ||
            p.weight[i].site != p.weight[base].site || p.weight[i].slab_slot != -1 ||
            p.weight[i].unit != p.weight[base].unit || p.unit_of_weight[i] != p.weight[i].unit)
            return reject("alias");
    }
    for (std::size_t i = 0; i < counts.size(); ++i) {
        const auto& sc = p.classes[i];
        if (!counts[i] || sc.n_units != counts[i] || sc.movable || sc.n_slots ||
            sc.n_shadow || sc.n_stage) return reject("slab counts");
    }
    if (totals[int(Tier::Mapped)] != (mapped ? mapped->geometry().selected : 0) ||
        !std::equal(totals.begin(), totals.end(), p.totals.bytes) ||
        out.ram != p.ram_bytes || out.ram > budget || held != p.ram_units ||
        out.disk != p.disk_bytes || disk != p.disk_units || relaid != p.relaid_units ||
        planner_max != p.relay_input_max || layer_max != p.file_layer_max ||
        embedding != p.embedding_host_bytes || forced != p.forced_host_used) return reject("tier totals");

    // File stager only. No scheduled layer-stage reads or dynamic promotions.
    const Size windows = RAD_PLACE_FILE_WINDOWS * RAD_PLACE_FILE_WINDOW_BYTES;
    const Size fixed = windows + rad::file_zero_bytes();
    Size reserved;
    if (!actual || p.file_windows != windows || !product(RAD_PLACE_FILE_STAGE_SLOTS, widest, reserved) ||
        !add(reserved, fixed) || reserved != p.file_stage_reserve || reserved >= out.pinned_pool ||
        embedding > out.pinned_pool - reserved || p.host_budget != out.pinned_pool - reserved - embedding ||
        host > out.pinned_pool - reserved ||
        !product(RAD_PLACE_FILE_STAGE_SLOTS, actual, out.file_pins) || !add(out.file_pins, fixed) ||
        out.file_pins > reserved || !product(2, layer_max, out.file_device) ||
        !add(out.file_device, block) || out.file_device != p.file_stage_vram ||
        !add(device, out.file_device) || device > out.weights_pool) return reject("staging or pool reconciliation");
    out.pinned_used = host + out.file_pins;  // bounded by pool - reserve above
    out.weights_used = device;
    // All workers can retain the largest input across repeated steps.
    out.pageable = out.ram;
    return product(workers, out.input_max, out.relay) && add(out.pageable, out.relay) &&
           add(out.pageable, out.bounce);
}
}  // namespace detail

template<class File>
std::optional<Pair> Pair::collect(const Rank& first, const Rank& second,
                                  const File& file, Phase phase, const rank_ngram::Pair* mapped) {
    if ((phase != Phase::Plan && phase != Phase::Published) || !file.is_open()) return {};
    const Size size = file.size();
    const auto& h = file.header();
    if (size <= 0 || size > INT64_MAX - card_loader::min_payload - 2 * block ||
        h.file_bytes != std::uint64_t(size) || !h.data_off || h.data_off % RAD_ALIGN_POOL ||
        !detail::walk::inside(h.data_off, h.data_bytes, 0, h.file_bytes) ||
        h.plane_count > h.file_bytes / sizeof(RadFilePlane) ||
        h.enc_count > h.file_bytes / sizeof(RadEncoding) ||
        first.config.expert_ram_mib != second.config.expert_ram_mib ||
        first.config.expert_ram_mib > INT64_MAX / (2 * rad::kMiB)) return {};
    Pair result;
    Size host = 0;
    if (!detail::price(first, 0, file, phase, result.costs_[0], mapped) ||
        !detail::price(second, 1, file, phase, result.costs_[1], mapped)) return {};
    for (const auto& cost : result.costs_)
        if (!detail::add(host, cost.pinned_pool) || !detail::add(host, cost.pageable)) return {};
    if (mapped) result.mapped_ = *mapped;
    return result;
}

// Directory is the still-open, validated RadFile or a metadata-only fixture.
// Re-run with Published after the loader walk and require equality with Plan.
template<class File>
[[nodiscard]] std::optional<Pair> inspect(const Rank& first, const Rank& second,
                                          const File& file, Phase phase) {
    return Pair::collect(first, second, file, phase, nullptr);
}

// Reobserve the original main guard, reader row, ranks and mover tables
// together. Derive the expert views from those same inputs. No detached
// handle list, rank-local opt-in or inferred publication from a cold plan.
template<class File>
[[nodiscard]] std::optional<Pair> inspect(const rank_ngram::Rank& first, const rank_ngram::Rank& second,
                                          const File& file, Phase phase, const rank_ngram::Pair& mapped,
                                          rank_ngram::Main main) {
    if (phase == Phase::Plan) {
        if (!mapped.unchanged(file, main, first, second)) return {};
    } else if (phase != Phase::Published || !mapped.published(file, main, first, second)) return {};
    return Pair::collect({first.program, first.plan, first.config},
                         {second.program, second.plan, second.config}, file, phase, &mapped);
}

namespace detail {
// Only on freshly priced lines, after rank zero received the shared sweep.
// No extra pool charges. Do not release the retained part at loader_done.
inline bool charge_lines(const Pair& costs, std::span<RankNeed> lines, Size sweep,
                         const rank_ngram::Budget* table) {
    if (costs.has_mapped_table() != bool(table) || lines.size() != 2 || sweep <= 0 ||
        lines[0].pageable != sweep || lines[1].pageable ||
        lines[0].card == lines[1].card) return false;
    Size total = sweep;
    std::array<Size, 2> retained{};
    if (table) retained[0] = table->keep;
    for (int i = 0; i < 2; ++i) {
        const auto& n = lines[i];
        const auto& c = costs[i];
        Size pins = c.pinned_pool;
        if (table && (!add(pins, table->arena[i]) || !add(retained[i], table->context) ||
                      !add(retained[i], table->tls) || !add(total, retained[i]))) return false;
        if (n.rank != i || n.card < 0 || n.card > 255 || n.pinned < pins ||
            !n.vram_pools_known || n.vram_pools < c.weights_pool || !n.vram_committed_known ||
            n.vram_committed < n.vram_pools || c.reads.empty() ||
            !detail::add(total, c.pageable) || !detail::add(total, n.pinned) ||
            !detail::add(total, n.checkpoint_pin_bound) || !detail::add(total, n.misc)) return false;
    }
    for (int i = 0; i < 2; ++i) lines[i].pageable += costs[i].pageable + retained[i];
    return true;
}
}  // namespace detail

[[nodiscard]] inline bool charge(const Pair& costs, std::span<RankNeed> lines, Size sweep) {
    return detail::charge_lines(costs, lines, sweep, nullptr);
}

// Rewalk both final layouts after per-rank pricing. The IO window is
// Available-only. Never add file pages to system or private job commit.
// sweep already includes the temporary vectors and must match the loader.
template<class File>
[[nodiscard]] std::optional<rank_ngram::Budget> charge(
        const Pair& costs, Request& request, Size sweep, Size loading, rad::hb::Policy& policy,
        const rank_ngram::Rank& first, const rank_ngram::Rank& second,
        const File& file, rank_ngram::Main main) {
    const auto* proof = costs.mapped_table();
    if (!proof || !threaded_commit_shape(request) || policy.floor < rad::hb::kDefaultHostFloor ||
        loading <= 0 || sweep <= loading) return {};
    const auto fresh = inspect(first, second, file, Phase::Plan, *proof, main);
    if (!fresh || *fresh != costs) return {};
    const auto table = proof->budget(file, main, first, second);
    Size floor = policy.floor;
    if (!table || table->loading != loading || table->headroom_mib > floor / rad::kMiB ||
        !detail::add(floor, table->file_window) ||
        !detail::charge_lines(costs, request.ranks, sweep, &*table)) return {};
    policy.floor = floor;
    return table;
}

// Check the two real file buffers and the final tail pad on the correct
// device. The private path retains separate device and pin receipts.
template<class Pool, class Mover>
[[nodiscard]] bool pools_match(const Cost& c, const Pool& host, const Pool& weights, const Mover& mover) {
    const auto pins = reinterpret_cast<std::uintptr_t>(host.base());
    const auto base = reinterpret_cast<std::uintptr_t>(weights.base());
    const auto half = mover.file_buffer_bytes();
    if (!host.ok() || !weights.ok() || !pins || !base || host.readonly() ||
        pins % block || std::uint64_t(c.pinned_pool) > UINTPTR_MAX - pins ||
        host.kind() != RAD_MEM_HOST_MAPPED || weights.kind() != RAD_MEM_DEVICE ||
        host.bytes() != c.pinned_pool || host.used() != c.pinned_used ||
        weights.bytes() != c.weights_pool || weights.used() != c.weights_used ||
        c.file_device <= block || c.file_device > c.weights_used || c.weights_used > c.weights_pool ||
        half <= 0 || half % block || half != (c.file_device - block) / 2 ||
        std::uint64_t(c.weights_pool) > UINTPTR_MAX - base) return false;
    // reserve() lays out slots, windows, then the skipped-expert zero region
    // at the end of the used host pool. The unused tail is not owned here.
    const auto staging = mover.file_staging();
    constexpr Size windows = Size{RAD_PLACE_FILE_WINDOWS} * RAD_PLACE_FILE_WINDOW_BYTES;
    const Size fixed = windows + rad::file_zero_bytes();
    if (c.pinned_used > c.pinned_pool || c.pinned_used < c.file_pins || c.file_pins <= fixed ||
        staging.count != RAD_PLACE_FILE_STAGE_SLOTS || staging.window_count != RAD_PLACE_FILE_WINDOWS ||
        staging.stride <= 0 || staging.stride % block ||
        (c.file_pins - fixed) % RAD_PLACE_FILE_STAGE_SLOTS ||
        staging.stride != (c.file_pins - fixed) / RAD_PLACE_FILE_STAGE_SLOTS) return false;
    const auto end = pins + std::uintptr_t(c.pinned_used);
    if (reinterpret_cast<std::uintptr_t>(staging.slots) != end - c.file_pins ||
        reinterpret_cast<std::uintptr_t>(staging.windows) != end - fixed ||
        reinterpret_cast<std::uintptr_t>(staging.zero) != end - rad::file_zero_bytes()) return false;
    const auto first = base + std::uintptr_t(c.weights_used - c.file_device);
    return reinterpret_cast<std::uintptr_t>(mover.file_buffer(0)) == first &&
           reinterpret_cast<std::uintptr_t>(mover.file_buffer(1)) == first + std::uintptr_t(half);
}

// Post-fill host allocation snapshot, also required after any retained
// scratch change. Caller supplies actual live CPU addresses, never device
// aliases or logical IDs. This checks ranges, not ownership or liveness.
struct Range {
    std::uintptr_t base = 0;
    Size bytes = 0;
    bool operator==(const Range&) const = default;
};
struct Backing {
    Range pool, store, bounce;
    std::array<Range, workers> inputs{};
    bool operator==(const Backing&) const = default;
};

[[nodiscard]] inline bool disjoint(const Pair& costs, const std::array<Backing, 2>& live) {
    std::array<Range, 2 * (workers + 3)> spans{};
    std::size_t count = 0;
    auto take = [&](Range r, Size cap, bool exact) {
        if (r.bytes < 0 || r.bytes > cap || (exact && r.bytes != cap)) return false;
        if (!r.bytes) return !r.base;
        if (!r.base || r.base % block || r.bytes % block ||
            std::uint64_t(r.bytes) > UINTPTR_MAX - r.base) return false;
        for (std::size_t j = 0; j < count; ++j) {
            const auto& s = spans[j];
            if (r.base < s.base + std::uintptr_t(s.bytes) &&
                s.base < r.base + std::uintptr_t(r.bytes)) return false;
        }
        spans[count++] = r;
        return true;
    };
    for (int i = 0; i < 2; ++i) {
        const auto& c = costs[i];
        const auto& b = live[i];
        if (b.bounce.bytes < c.fill_bounce || !take(b.pool, c.pinned_pool, true) ||
            !take(b.store, c.ram, true) || !take(b.bounce, c.bounce, b.bounce.bytes != 0))
            return false;
        Size largest = 0;
        for (auto input : b.inputs) {
            if (!take(input, c.input_max, false)) return false;
            largest = std::max(largest, input.bytes);
        }
        if (largest < c.fill_max) return false;
    }
    return true;
}

// After build_ram_store joins, match the actual Mover's table, including
// null disk entries. Compare integer addresses without forming a pointer
// outside a proven allocation. The real allocation receipt is independent.
template<class Mover>
[[nodiscard]] bool store_matches(const Cost& c, const Mover& mover, Size held, Range store) {
    if (held < 0 || held != c.ram || mover.ram_store_bytes() != held || store.bytes != held ||
        mover.relay_threads() < 1 || mover.relay_threads() > workers ||
        (held > 0) != (store.base != 0) || store.base % block ||
        std::uint64_t(held) > UINTPTR_MAX - store.base) return false;
    for (const auto& read : c.reads) {
        const auto at = reinterpret_cast<std::uintptr_t>(mover.ram_of(read.handle));
        if (read.store_offset == -1) {
            if (at) return false;
        } else if (read.store_offset < 0 || read.stored <= 0 || read.stored > held ||
                   read.store_offset > held - read.stored ||
                   at != store.base + std::uintptr_t(read.store_offset)) return false;
    }
    return true;
}

}  // namespace brl::brt::rank_tiers
