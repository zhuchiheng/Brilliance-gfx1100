/* Private Windows TP1 observation. No payload reads, model allocation, layout
 * callbacks, destination addresses, cache credit or admission. The engine owns
 * every borrow, including the validated open directory, for this entire call. */
#pragma once

#include "brt/card_loader_ngram.h"
#include "brt/card_loader_scratch.h"
#include "format/encoding.h"
#include "format/share.h"
#include "place/planner.h"
#include "rad_internal.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace brl::brt { struct CardPlacement; }

namespace brl::brt::card_loader {

enum class WalkStatus {
    Unsupported, Placement, Missing, Alias, Directory, Geometry, Layout, Range,
    Overflow, TowerOnly, StoreOnly, NgramOnly, NeedRemainder, Ok,
    NeedTowerProof, NeedStoreProof, NeedDiskProof
};

// Within the existing base pin allowance, never an extra loader charge.
// allocation is the exact new RAD_MEM_HOST_MAPPED request for the sole
// filling owner. pins is the rounded tower_need allowance including slack.
struct TowerGeometry {
    struct Slot { rad_weight handle; Size offset, bytes; };
    std::vector<Slot> slots;
    Size stored = 0, allocation = 0, pins = 0;
    std::string id;
};

struct TowerProof {
    Size pins = -1;
    rad::TablePlacement embedding = rad::TablePlacement::Auto;
    bool exclusive_fill = false;  // owner excludes all sharing through the fill
    bool (*unheld)(const std::string&) = nullptr;  // independent snapshot by layout id
};

// Explicit all-held routed tier. These are base allowances, independent
// of the sweep worker count and its external scratch.
struct StoreProof {
    Size budget = -1, relay_allowance = -1;
    int threads = 0;
    bool static_prefill = false;
};

struct StoreGeometry {
    struct Unit { int index; Size offset, bytes, stride; };
    struct Read {
        rad_weight handle;
        Size offset, stored, capacity;  // within the one pageable store
        Size first, dense, span, aligned;  // selected file bytes and RelayIn size
        bool relaid;
    };
    std::vector<Unit> units;
    std::vector<Read> reads;
    Size stored = 0, payload = 0;  // sum of weight bytes, sum of unit bytes including internal gaps
    Size allocation = 0, budget = 0;  // packed end, base allowance
    Size relaid_units = 0, relay_input_max = 0;  // planner's dense maximum
    Size relay_max = 0, relay_fill_bound = 0, relay_allowance = 0;
    Size tail_bounce = 0;  // possible separate retained DirectFile buffer
    Size reserved = 0, slots = 0, windows = 0, zero = 0;  // inside pinned host pool
    Size layer_max = 0, buffers = 0;  // inside device weights pool
    Size host_pool = 0, device_pool = 0;  // total mover carves including the above
};

struct WalkTotals {
    Size direct = 0, staged_dense = 0, staged_padded = 0, total = 0;
    Size stored = 0, runs = 0, stages = 0, aliases = 0, absent = 0;
    Size device_pool = 0, host_pool = 0;
    Scratch scratch{};
    Size bounce = 0, tracking = 0;
    // Recommended observation only. Initial expert strides inside the two
    // pools, then additional empty host slots. These are not new charges.
    Size device_experts = 0, pinned_experts = 0, host_spares = 0;
};

struct WalkResult {
    WalkStatus status = WalkStatus::Unsupported;
    std::size_t weight = 0;  // failing handle, zero for attempt-wide failures
    WalkTotals totals{};     // only populated for Ok or NeedRemainder
    std::optional<ColdPlan> plan{};
    std::optional<TowerGeometry> tower{};
    // StoreOnly can include a separately verified tower. No component
    // status carries a sweep, a scratch verdict or a ColdPlan.
    std::optional<StoreGeometry> store{};
    // An empty checked set is evidence of absence. A refusal or a legacy
    // component observation without disk proof supplies no such evidence.
    std::optional<NgramGeometry> ngram{};
    DiskSite disk_site = DiskSite::None;  // first refusal in disk validation or its placement prerequisite
    [[nodiscard]] NgramState ngram_state() const {
        if (!ngram) return NgramState::Unsupported;
        return ngram->views.empty() ? NgramState::Absent : NgramState::Disk;
    }
};

struct ResidentProof {
    Size expert_capacity;  // configured pinned pool before the embedding supplement
    rad::TablePlacement embedding;
};

struct WalkInputs {
    int device = -1, workers = -1;
    Size device_capacity = -1, host_capacity = -1;
    bool cold_main_only = false;  // independently established, never inferred from file size
    // External concurrent scratch, including layout metadata, digest pieces,
    // hashes and thread stacks for RAM towers. Page-rounded, strictly positive.
    // A store observation does not prove this or price it into the base.
    std::optional<Size> other{};
    std::optional<TowerProof> tower{};  // present iff resolved to RAM
    std::optional<StoreProof> store{};  // explicit file-tier observation only
    std::optional<DiskProof> disk{};    // main container only
    // Opt in only on the same finished declaration, registry, placement and
    // cold file. Require all applicable components and check every resident.
    // other includes any separate store tail bounce and table warm buffers.
    bool combined_sweep = false;
    // Private Qwen4 TP1 geometry only. The caller still owns file identity,
    // plugin verification, runtime reader memory and all live admission.
    std::optional<ResidentProof> recommended{};
};

// Call only from the same private before_pools observation. No startup caller.
[[nodiscard]] WalkResult observe_walk(const CardPlacement&, const rad::RadFile&,
                                      bool cold_main_only, std::optional<Size> other,
                                      bool exclusive_tower_fill = false, unsigned* gate = nullptr,
                                      bool recommended = false);

namespace walk_detail {
using Status = WalkStatus;

inline bool add(Size& n, Size part) {
    if (n < 0 || part < 0 || n > INT64_MAX - part) return false;
    n += part;
    return true;
}
inline bool product(Size a, Size b, Size& out) {
    if (a < 0 || b < 0 || (b && a > INT64_MAX / b)) return false;
    out = a * b;
    return true;
}
inline bool rounded(Size n, Size a, Size& out) {
    // align_up evaluates n+a before subtracting 1.
    if (n < 0 || a <= 0 || n > INT64_MAX - a) return false;
    out = (n + a - 1) / a * a;
    return true;
}
inline bool inside(std::uint64_t at, std::uint64_t n, std::uint64_t base, std::uint64_t span) {
    return at >= base && at - base <= span && n <= span - (at - base);
}

struct Shape { Size rows = 1, cols = 0, count = 0; };
inline bool shape(std::uint32_t rank, const Size* dims, Shape& s) {
    if (!rank || rank > RAD_MAX_RANK) return false;
    s = {};
    for (std::uint32_t i = 0; i + 1 < rank; ++i)
        if (dims[i] <= 0 || !product(s.rows, dims[i], s.rows)) return false;
    s.cols = dims[rank - 1];
    return s.cols > 0 && product(s.rows, s.cols, s.count);
}
inline bool bytes(std::uint32_t dtype, Size count, Size& out) {
    const int bits = rad_dtype_bits(dtype);
    if (bits <= 0 || count <= 0 || count > (INT64_MAX - 7) / bits) return false;
    out = (count * bits + 7) / 8;
    return true;
}
inline bool axis(Size n, Size b, Size& out) {
    // Also protect rad_enc_plane_dims and enc_plane_rect's actual n+b intermediate.
    if (b < 0 || n <= 0 || n > INT64_MAX - b) return false;
    out = b ? (n + b - 1) / b : 1;
    return true;
}
struct Plane {
    Size rows = 0, cols = 0, row = 0, length = 0, start = 0;
};
inline bool dimensions(const RadEncPlane& p, Shape src, Plane& d) {
    if (p.kind == RAD_PLANE_TABLE) {
        d.rows = p.extent[0];
        d.cols = p.extent[1];
    } else if (p.kind != RAD_PLANE_TILED || !axis(src.rows, p.block[0], d.rows) ||
               !axis(src.cols, p.block[1], d.cols)) return false;
    Size elements;
    return d.rows > 0 && product(d.rows, d.cols, elements) &&
           bytes(p.dtype, d.cols, d.row) && product(d.rows, d.row, d.length);
}

// Rebuild the planner's grouping and device eligibility before trusting
// Mapped. Host-only file mappings and n-gram tables are never tower slots.
struct TowerUnits {
    std::vector<unsigned char> host_only;
    std::set<std::pair<int, int>> groups;
    Size mapped = 0, stored = 0;

    bool prepare(const rad::Program& prog, const std::optional<TowerProof>& tower,
                 std::size_t& failing) {
        if (tower) {
            const auto& proof = *tower;
            if (!proof.exclusive_fill || !proof.unheld || proof.pins <= 0 ||
                proof.pins % RAD_ALIGN_POOL || (proof.embedding != rad::TablePlacement::Ram &&
                                              proof.embedding != rad::TablePlacement::Vram)) return false;
        }
        host_only.resize(prog.weights.size());
        for (const auto& op : prog.ops) {
            if (!op.bands.empty() && std::all_of(op.bands.begin(), op.bands.end(),
                    [](const auto& b) { return bool(b.dom[RAD_DOMAIN_DEVICE]); })) continue;
            for (auto h : op.weights) {
                if (h >= host_only.size()) { failing = h; return false; }
                host_only[h] = 1;
            }
        }
        for (std::size_t i = 1; i < prog.weights.size(); ++i) {
            const auto base = prog.weights[i].alias_of;
            if (!base) continue;
            if (base >= i || prog.weights[base].alias_of) { failing = i; return false; }
            if (host_only[i]) host_only[base] = 1;
        }
        return true;
    }

    Status check(const rad::Program& prog, const rad::MoveUnit& u, const std::optional<TowerProof>& tower,
                 bool& component_only, std::size_t& failing) {
        if (u.layer < 0) {
            if (u.layer != -1 || u.expert != -1 || u.weights.size() != 1) return Status::Placement;
        } else if (!groups.emplace(u.layer, u.expert).second) return Status::Placement;
        int access = -1;
        bool host = false;
        for (auto h : u.weights) {
            failing = h;
            const auto& d = prog.weights[h].decl;
            if (d.group.layer != u.layer || d.group.expert != u.expert || u.expert < -1 ||
                d.access < RAD_ACCESS_PER_TOKEN || d.access > RAD_ACCESS_VOCAB) return Status::Placement;
            if (access < 0 || rad::access_strength(d.access) > rad::access_strength(access))
                access = d.access;
            host |= host_only[h] != 0;
        }
        failing = u.weights.front();
        if (access != u.access) return Status::Placement;
        const auto first = u.weights.front();
        const bool lookup = tower && u.layer < 0 && tower->embedding == rad::TablePlacement::Ram &&
                            rad::is_embedding_table(prog, first);
        const bool expected = tower && access == RAD_ACCESS_PER_REQUEST && u.expert < 0 && !host && !lookup;
        if (u.tier != rad::Tier::Mapped) {
            if (expected || host) return Status::Placement;
            if (lookup && (u.tier != rad::Tier::HostPinned || u.site != rad::Site::DeviceZeroCopy ||
                           !u.host_forced)) return Status::Placement;
            return Status::Ok;
        }
        if (u.slab_class != -1 || u.slab_slot != -1 || u.slot_bytes || u.movable || u.host_forced ||
            u.pinned || u.copy || u.ram_held || u.file_relaid) return Status::Placement;
        if (u.site == rad::Site::Host && !expected) {
            // A file view needs its own disk proof before a combined walk.
            if (u.layer >= 0 || !rad::is_ngram_table(prog, first)) return Status::Unsupported;
            component_only = true;
        } else if (!expected || u.site != rad::Site::DeviceZeroCopy) return Status::Unsupported;
        for (auto h : u.weights) {
            failing = h;
            const Size bytes = prog.weights[h].stored_bytes;
            if (expected && rad::is_ngram_table(prog, h)) return Status::Unsupported;
            if (!add(mapped, bytes) || (expected && !add(stored, bytes))) return Status::Overflow;
        }
        return Status::Ok;
    }
};

// All SSD units must be routed and held. The planner ranks for selection,
// but build_ram_store packs in plan order, leaving a pad after the last unit.
// Called after checking the parallel maps, each internal end and class stride.
inline Status store_pools(const rad::Plan& plan, const WalkInputs& in,
                          WalkTotals& t, StoreGeometry& g, std::size_t& failing) {
    const auto& proof = *in.store;
    if (plan.strategy != rad::Strategy::ExpertTiered || plan.disk_units || plan.disk_bytes ||
        proof.budget <= 0 || proof.budget != plan.ram_budget || proof.budget % (1LL << 20) ||
        proof.threads < 1 || proof.threads > 8 || (proof.static_prefill && plan.dynamic) ||
        proof.relay_allowance != proof.threads * RAD_PLACE_FILE_WINDOW_BYTES)
        return Status::Unsupported;
    if (proof.budget > INT64_MAX - proof.relay_allowance) return Status::Overflow;
    g.budget = proof.budget;
    g.relay_allowance = proof.relay_allowance;
    Size widest = 0, routed = 0, actual = 0, fixed = 0, embedding = 0, draft = 0;
    std::map<int, Size> layers;
    for (std::size_t i = 0; i < plan.units.size(); ++i) {
        const auto& u = plan.units[i];
        if (u.tier == rad::Tier::Mapped) continue;
        failing = u.weights.front();
        const bool conditional = u.access == RAD_ACCESS_CONDITIONAL;
        if (u.host_forced) {
            if (u.tier != rad::Tier::HostPinned || u.site != rad::Site::DeviceZeroCopy ||
                u.movable || !add(u.layer < 0 ? embedding : draft, u.slot_bytes))
                return Status::Placement;
        } else if (!conditional && !add(fixed, u.slot_bytes)) return Status::Overflow;
        if (u.layer >= 0) {
            widest = std::max(widest, u.slot_bytes);
            if (conditional) routed = std::max(routed, u.slot_bytes);
        }
        if (u.tier != rad::Tier::SSD) continue;
        if (!u.ram_held || !conditional || u.layer < 0 || u.expert < 0 || !u.file_direct ||
            u.site != rad::Site::DeviceStaged || u.movable || u.pinned || u.host_forced ||
            u.slab_slot != -1) return Status::Unsupported;
        actual = std::max(actual, u.slot_bytes);
        g.units.push_back({int(i), g.allocation, u.bytes, u.slot_bytes});
        if (!add(g.allocation, u.slot_bytes) || !add(g.payload, u.bytes) ||
            !add(layers[u.layer], u.slot_bytes)) return Status::Overflow;
        g.layer_max = std::max(g.layer_max, layers[u.layer]);
        for (auto h : u.weights)
            if (!add(g.stored, plan.weight[h].bytes)) return Status::Overflow;
    }
    failing = 0;
    if (!actual || Size(g.units.size()) != plan.ram_units || g.allocation != plan.ram_bytes ||
        g.allocation > g.budget || g.stored != plan.totals.bytes[int(rad::Tier::SSD)] ||
        embedding != plan.embedding_host_bytes || draft != plan.draft_host_bytes)
        return Status::Placement;

    // Planner::plan may reserve wider slots than Mover::init actually
    // carves. Neither is an extra pin. No read-only split on a file plan.
    static_assert(block == RAD_ALIGN_UNIT);
    g.windows = RAD_PLACE_FILE_WINDOWS * RAD_PLACE_FILE_WINDOW_BYTES;
    g.zero = RAD_PLACE_FILE_ZERO_BYTES;
    const Size width = proof.static_prefill && fixed <= plan.vram_budget ? routed : widest;
    Size planned = embedding;
    if (!product(RAD_PLACE_FILE_STAGE_SLOTS, width, g.reserved) ||
        !add(g.reserved, g.windows) || !add(g.reserved, g.zero) ||
        !add(planned, draft) || !add(planned, g.reserved) ||
        !product(RAD_PLACE_FILE_STAGE_SLOTS, actual, g.slots) ||
        !product(2, g.layer_max, g.buffers) || !add(g.buffers, RAD_ALIGN_UNIT))
        return Status::Overflow;
    if (g.windows != plan.file_windows || g.reserved != plan.file_stage_reserve ||
        planned >= in.host_capacity || plan.host_budget != in.host_capacity - planned ||
        t.host_pool > in.host_capacity - g.reserved || actual > width ||
        g.layer_max != plan.file_layer_max || g.buffers != plan.file_stage_vram)
        return Status::Placement;
    // Static weights can end partway through a page. The file buffers are
    // the following device reservation. Include file pins BEFORE spare slots.
    if (!rounded(t.device_pool, RAD_ALIGN_UNIT, t.device_pool) || !add(t.device_pool, g.buffers) ||
        !add(t.host_pool, g.slots) || !add(t.host_pool, g.windows) || !add(t.host_pool, g.zero))
        return Status::Overflow;
    return Status::Ok;
}

// Called after checking all groups, strides, sites and resident totals.
// file_relaid on a resident describes eligibility only. No SSD unit,
// staging reservation, relay or held store may participate in this walk.
inline Status resident_pools(const rad::Program& prog, const rad::Plan& plan,
                             const WalkInputs& in, WalkTotals& t, std::size_t& failing) {
    const auto& proof = *in.recommended;
    const bool tiered = plan.strategy == rad::Strategy::ExpertTiered;
    const bool ram = proof.embedding == rad::TablePlacement::Ram;
    if ((!tiered && plan.strategy != rad::Strategy::AllVram) ||
        tiered != in.tower.has_value() || tiered != (proof.expert_capacity > 0) ||
        (!ram && proof.embedding != rad::TablePlacement::Vram) ||
        (in.tower && proof.embedding != in.tower->embedding) ||
        prog.ctx.expert_file_tier || plan.totals.bytes[int(rad::Tier::SSD)] || plan.draft_host_bytes ||
        proof.expert_capacity < 0 || proof.expert_capacity > in.host_capacity)
        return Status::Placement;
    Size embedding = 0, forced = 0;
    for (const auto& u : plan.units) {
        if (u.tier == rad::Tier::Mapped) continue;
        failing = u.weights.front();
        const bool host = u.tier == rad::Tier::HostPinned;
        const bool lookup = ram && u.layer < 0 && rad::is_embedding_table(prog, u.weights.front());
        if (u.host_forced != lookup || (host && u.site != rad::Site::DeviceZeroCopy) ||
            (u.movable && (!tiered || !plan.dynamic || u.expert < 0 || u.pinned)))
            return Status::Placement;
        if (lookup) {
            if (!host) return Status::Placement;
            if (!add(embedding, u.slot_bytes) || !add(forced, u.bytes)) return Status::Overflow;
        } else if (u.expert >= 0) {
            if (u.layer < 0 || u.access != RAD_ACCESS_CONDITIONAL || (host && !tiered))
                return Status::Placement;
            if (!add(host ? t.pinned_experts : t.device_experts, u.slot_bytes)) return Status::Overflow;
        } else if (host) return Status::Placement;
    }
    failing = 0;
    Size supplement;
    if (!rounded(embedding, rad::kMiB, supplement)) return Status::Overflow;
    if (!t.device_experts || tiered != (t.pinned_experts > 0) ||
        (embedding > 0) != ram || embedding != plan.embedding_host_bytes ||
        forced != plan.forced_host_used || supplement != in.host_capacity - proof.expert_capacity ||
        plan.host_budget != in.host_capacity - embedding || t.pinned_experts > proof.expert_capacity ||
        t.host_pool - embedding != t.pinned_experts) return Status::Placement;
    return Status::Ok;
}

// Reconstruct each class's slab and pinned pool and the final static carve.
// Unique slot indices plus disjoint packed unit offsets prove that every
// non-alias destination fits. No need to manufacture its eventual base.
inline Status placement(const rad::Program& prog, const rad::Plan& plan, const WalkInputs& in,
                        WalkTotals& t, std::optional<StoreGeometry>& store, bool disk,
                        std::size_t& failing, DiskSite& site) {
    using rad::Tier;
    const auto n = prog.weights.size();
    if (!n || n > INT32_MAX || plan.weight.size() != n || plan.unit_of_weight.size() != n ||
        plan.units.size() >= n || plan.classes.size() > plan.units.size() ||
        !plan.fits() || plan.vram_shortfall || plan.vram_budget != in.device_capacity || in.device_capacity <= 0 ||
        in.host_capacity < 0 || in.host_capacity > INT64_MAX - RAD_ALIGN_UNIT) return Status::Placement;
    if (in.combined_sweep) {
        // Fail before any legacy component-only exit. In particular TowerOnly
        // can return before checking the slabs or validating a single SSD job.
        for (std::size_t i = 1; i < n; ++i) {
            failing = i;
            const auto& w = prog.weights[i];
            const auto& pl = plan.weight[i];
            if (w.alias_of && (w.alias_of >= i || prog.weights[w.alias_of].alias_of))
                return Status::Alias;
            if (pl.tier == Tier::SSD && !in.store) return Status::NeedStoreProof;
            if (pl.tier == Tier::Mapped) {
                if (pl.site == rad::Site::DeviceZeroCopy && !in.tower) return Status::NeedTowerProof;
                if (pl.site == rad::Site::Host && !disk) return Status::NeedDiskProof;
            }
            if (w.ptr || w.host_ptr || w.file_offset || w.source.empty() ||
                w.source.find('\0') != std::string::npos) {
                site = DiskSite::Published;
                return Status::Unsupported;
            }
            for (int k = 0; k < RAD_ENC_MAX_PLANES; ++k)
                if (w.file_plane_offset[k] || w.file_plane_bytes[k]) {
                    site = DiskSite::Published;
                    return Status::Unsupported;
                }
        }
        failing = 0;
    }
    if (plan.ngram_copy_bytes || plan.ngram_copy_card || (!in.tower && plan.tower_host_bytes))
        return Status::Unsupported;
    if (plan.ram_budget < 0 || plan.ram_units < 0 || plan.disk_units < 0 || plan.relaid_units < 0 ||
        plan.relay_input_max < 0 || plan.ram_bytes < 0 || plan.disk_bytes < 0 ||
        plan.file_stage_vram < 0 || plan.file_stage_reserve < 0 ||
        plan.file_windows < 0 || plan.file_layer_max < 0)
        return Status::Placement;
    bool component_only = plan.ram_budget || plan.file_stage_vram || plan.file_stage_reserve ||
                          plan.file_windows || plan.file_layer_max || plan.ram_bytes || plan.disk_bytes ||
                          plan.ram_units || plan.disk_units || plan.relaid_units || plan.relay_input_max;
    if (in.combined_sweep && component_only && !in.store) return Status::NeedStoreProof;
    if (component_only && !in.tower && !in.store) return Status::Unsupported;
    TowerUnits towers;
    const bool components = in.tower || in.store || disk;
    if (components && !towers.prepare(prog, in.tower, failing)) return Status::Unsupported;
    Size resident_device = 0, resident_host = 0;
    std::vector<unsigned char> seen(n);
    for (std::size_t j = 0; j < plan.units.size(); ++j) {
        const auto& u = plan.units[j];
        failing = u.weights.empty() ? 0 : u.weights.front();
        if (u.copy || (u.tier == Tier::Mapped && !components) ||
            (u.ram_held && u.tier != Tier::SSD)) return Status::Unsupported;
        if (u.bytes <= 0 || u.weights.empty() || u.weights.size() != u.offset.size() ||
            u.layer == INT32_MAX) return Status::Placement;
        Size end = 0;
        for (std::size_t k = 0; k < u.weights.size(); ++k) {
            const auto h = u.weights[k];
            failing = h;
            if (!h || h >= n || seen[h]) return Status::Placement;
            seen[h] = 1;
            const auto& w = prog.weights[h];
            const auto& pl = plan.weight[h];
            if (w.alias_of || w.stored_bytes <= 0 || w.align <= 0 || RAD_ALIGN_UNIT % w.align ||
                pl.unit != int(j) || plan.unit_of_weight[h] != pl.unit || pl.tier != u.tier ||
                pl.site != u.site || pl.slab_slot != u.slab_slot || pl.bytes != w.stored_bytes ||
                !rounded(end, w.align, end) || end != u.offset[k] ||
                !add(end, w.stored_bytes) || end > u.bytes) return Status::Placement;
            // Planner::finish counts stored bytes, including absent optional
            // slots. Aliases own neither a slot nor a second byte charge.
            if (in.combined_sweep && (u.tier == Tier::VRAM || u.tier == Tier::HostPinned) &&
                !add(u.tier == Tier::VRAM ? resident_device : resident_host, pl.bytes))
                return Status::Overflow;
        }
        if (end != u.bytes) return Status::Placement;
        if (components) {
            const auto status = towers.check(prog, u, in.tower, component_only, failing);
            if (status != Status::Ok) {
                if (u.tier == Tier::Mapped) site = DiskSite::Unit;
                return status;
            }
        }
        if (u.tier == Tier::SSD && (in.tower || in.store)) {
            if (u.site != rad::Site::DeviceStaged) return Status::Placement;
            component_only = true;
        } else if (u.tier != Tier::VRAM && u.tier != Tier::HostPinned && u.tier != Tier::Mapped) {
            return Status::Unsupported;
        }
    }
    for (std::size_t i = 1; i < n; ++i) {
        const auto base = prog.weights[i].alias_of;
        failing = i;
        if (!seen[i] && !base) return Status::Placement;
        if ((components || in.combined_sweep) && base &&
            (plan.weight[i].tier == Tier::Mapped || plan.weight[base].tier == Tier::Mapped ||
             plan.weight[i].tier == Tier::SSD || plan.weight[base].tier == Tier::SSD))
            return Status::Unsupported;
    }
    failing = 0;
    if (in.combined_sweep && (resident_device != plan.totals.bytes[int(Tier::VRAM)] ||
                              resident_host != plan.totals.bytes[int(Tier::HostPinned)] ||
                              plan.totals.bytes[int(Tier::HostPageable)])) return Status::Placement;
    if (in.tower && (!towers.stored || towers.stored != plan.tower_host_bytes)) return Status::Placement;
    if (towers.mapped != plan.totals.bytes[int(Tier::Mapped)]) return Status::Placement;
    if (!in.combined_sweep && component_only && !in.store && in.tower) return Status::TowerOnly;
    // A lookup cannot become a resident sweep or a held expert by
    // relabelling it. Legacy components still require no disk proof.
    for (const auto& op : prog.ops) {
        if (!ngram_reader(op)) continue;
        if (!in.store && !disk) return Status::Unsupported;
        for (auto h : op.weights) {
            failing = h;
            if (!h || h >= n || plan.weight[h].tier != Tier::Mapped ||
                plan.weight[h].site != rad::Site::Host) {
                site = DiskSite::Reader;
                return Status::Unsupported;
            }
        }
        failing = 0;
    }

    struct Slots { Size units = 0, slab = 0, host = 0, staged = 0; };
    std::vector<Slots> counts(plan.classes.size());
    Size statics = 0;
    for (const auto& u : plan.units) {
        if (u.tier == Tier::Mapped) continue;  // verified outside both pools
        failing = u.weights.front();
        if (u.slab_class < 0 || std::size_t(u.slab_class) >= counts.size() ||
            (u.tier == Tier::VRAM ? u.site != rad::Site::Device :
             u.tier == Tier::SSD ? u.site != rad::Site::DeviceStaged :
             (u.site != rad::Site::DeviceZeroCopy && u.site != rad::Site::DeviceStaged &&
              u.site != rad::Site::Host))) return Status::Placement;
        auto& c = counts[std::size_t(u.slab_class)];
        ++c.units;
        if (u.site == rad::Site::DeviceStaged && u.access != RAD_ACCESS_CONDITIONAL) ++c.staged;
        Size stride;
        if (!rounded(u.bytes, RAD_ALIGN_UNIT, stride) || stride != u.slot_bytes ||
            stride != plan.classes[std::size_t(u.slab_class)].stride) return Status::Placement;
        if (u.tier == Tier::VRAM && u.movable) {
            if (u.slab_slot != c.slab++) return Status::Placement;
        } else {
            if (u.slab_slot != -1) return Status::Placement;
            if (u.tier == Tier::SSD) continue;
            if (u.tier == Tier::HostPinned) ++c.host;
            else if (!rounded(statics, RAD_ALIGN_UNIT, statics) || !add(statics, u.bytes))
                return Status::Overflow;
        }
    }
    failing = 0;
    for (std::size_t i = 0; i < counts.size(); ++i) {
        const auto& sc = plan.classes[i];
        const auto& c = counts[i];
        Size slots = c.slab, cost;
        if (!c.units || c.units != sc.n_units || sc.n_slots != c.slab || sc.movable != (c.slab > 0) ||
            sc.n_shadow < 0 || sc.n_shadow > RAD_PLACE_SHADOW_SLOTS ||
            sc.n_stage < 0 || sc.n_stage > RAD_PLACE_STAGE_RING) return Status::Placement;
        if ((in.store || in.combined_sweep) &&
            (sc.n_stage != std::min<Size>(RAD_PLACE_STAGE_RING, c.staged) ||
             (sc.n_shadow && (!plan.dynamic || !sc.movable)))) return Status::Placement;
        if (!add(slots, plan.dynamic ? sc.n_shadow : 0) || !add(slots, sc.n_stage) ||
            !product(slots, sc.stride, cost) || (slots && !add(cost, RAD_ALIGN_UNIT)) ||
            !add(t.device_pool, cost) || !product(c.host, sc.stride, cost) || !add(t.host_pool, cost))
            return Status::Overflow;
    }
    if (!add(t.device_pool, statics)) return Status::Overflow;
    if (in.store) {
        const auto status = store_pools(plan, in, t, store.emplace(), failing);
        if (status != Status::Ok) return status;
    }
    if (in.recommended) {
        const auto status = resident_pools(prog, plan, in, t, failing);
        if (status != Status::Ok) return status;
    }
    if (t.device_pool > in.device_capacity || t.host_pool > in.host_capacity) return Status::Placement;
    // Mover::init may spend remaining pinned bytes on extra slots.
    const Size initial_host = t.host_pool;
    Size spare = in.host_capacity - t.host_pool - RAD_ALIGN_UNIT;
    for (std::size_t i = 0; plan.dynamic && spare > 0 && i < counts.size(); ++i) {
        const auto& c = counts[i];
        const auto& sc = plan.classes[i];
        if (!c.host || !sc.movable) continue;
        const Size extra = std::min(c.slab, spare / sc.stride) * sc.stride;
        if (extra) {
            if (!add(t.host_pool, extra)) return Status::Overflow;
            spare -= extra + RAD_ALIGN_UNIT;
        }
    }
    if (in.recommended) {
        t.host_spares = t.host_pool - initial_host;
        if (t.host_spares > in.recommended->expert_capacity - t.pinned_experts)
            return Status::Placement;
    }
    if (store) {
        store->host_pool = t.host_pool;
        store->device_pool = t.device_pool;
        if (!in.combined_sweep) return Status::StoreOnly;
    }
    return disk && !in.combined_sweep ? Status::NgramOnly : Status::Ok;
}

inline bool stored(const rad::Program& prog, std::size_t handle, Shape decl, bool combined = false) {
    const auto& w = prog.weights[handle];
    Shape form;
    if (!shape(w.stored_rank, w.stored_shape, form) || w.stored_bytes <= 0 ||
        !scratch_detail::pages(w.stored_bytes)) return false;
    const auto src = w.enc.plane[w.sel[0]].dtype;
    Size expected;
    if (w.identity) {
        if (w.n_sel != 1 || !w.layout_tag.empty() ||
            int(w.widen) + int(w.narrow) + int(w.pad_cols) > 1 ||
            w.stored_dtype != w.decl.dtype || w.stored_rank != w.decl.rank ||
            !std::equal(w.stored_shape, w.stored_shape + w.stored_rank, w.decl.shape) ||
            w.sel_rows[0] != decl.rows) return false;
        if (w.pad_cols) {
            const auto& p = w.enc.plane[w.sel[0]];
            if (w.decl.rank != 2 || p.kind != RAD_PLANE_TILED || p.block[0] != 1 || p.block[1] != 1 ||
                rad_dtype_bits(src) < 8 || w.sel_cols[0] >= decl.cols) return false;
        } else if (w.sel_cols[0] != decl.cols) return false;
        if (w.widen || w.narrow) {
            const bool valid = w.widen ? ((src == RAD_BF16 || src == RAD_F16) && w.stored_dtype == RAD_F32)
                                       : (src == RAD_F32 && w.stored_dtype == RAD_BF16);
            return valid && bytes(w.stored_dtype, decl.count, expected) && expected == w.stored_bytes;
        }
        return src == w.stored_dtype && bytes(src, decl.cols, expected) &&
               product(decl.rows, expected, expected) && expected == w.stored_bytes;
    }
    if (w.widen || w.narrow || w.pad_cols || w.layout_tag.empty() ||
        w.lay_operand < 0 || w.lay_operand >= rad::MAX_OPERANDS) return false;
    const bool plugin_size = combined && w.stored_dtype >= RAD_DT_PLUGIN_BASE;
    if (!plugin_size && (!bytes(w.stored_dtype, form.count, expected) || expected > w.stored_bytes))
        return false;
    if (combined && w.n_sel == 1 && (w.sel_rows[0] != decl.rows || w.sel_cols[0] != decl.cols))
        return false;
    const auto* ki = rad::weight_layout_kernel(prog, w);  // bounds-checks op, band and domain
    if (!ki || !ki->relayout) return false;
    const auto& op = prog.ops[std::size_t(w.lay_op)];
    // finish_layouts cannot infer a plugin-private size (rad_dtype_bytes
    // returns zero). A successful declaration therefore had an explicit
    // RadLayout::bytes. Use only that checked slot size, never a guessed
    // bit width or a new layout call. Keep legacy observations conservative.
    if (plugin_size) {
        if (!ki->layout || ki->domain != w.lay_dom || !ki->op || op.op != ki->op ||
            w.layout_tag.find('\0') != std::string::npos ||
            !bytes(w.decl.dtype, decl.count, expected) || expected != w.logical_bytes) return false;
    }
    for (std::size_t i = 0; i < op.weights.size(); ++i) {
        if (op.weights[i] != handle) continue;
        const auto operand = i < op.weight_opd.size() && op.weight_opd[i] >= 0
                                 ? std::size_t(op.weight_opd[i]) : i;
        if (operand == std::size_t(w.lay_operand)) return true;
    }
    return false;
}

inline bool alias(const rad::Program& prog, const rad::Plan& plan, std::size_t i) {
    const auto& w = prog.weights[i];
    if (!w.alias_of || w.alias_of >= i) return false;
    const auto& b = prog.weights[w.alias_of];
    const auto& a = plan.weight[i];
    const auto& base = plan.weight[w.alias_of];
    Shape d;
    // Only an already checked, present, whole identity base. Packed
    // row-tile aliases and chains require separate layout evidence.
    if (b.alias_of || !b.enc_known || !w.enc_known || !w.identity || !b.identity ||
        b.pad_cols || w.pad_cols || w.widen != b.widen || w.narrow != b.narrow ||
        w.source != b.source || w.n_sel != 1 || w.sel[0] != b.sel[0] ||
        !rad_enc_equal(&w.enc, &b.enc) || !w.row_order.empty() || !b.row_order.empty() ||
        b.decl.shard != RAD_SHARD_NONE || w.decl.shard == RAD_SHARD_COL ||
        b.decl.n_row_parts > 1 || w.decl.n_row_parts > 1 ||
        !shape(w.decl.rank, w.decl.shape, d) || w.decl.rank != b.decl.rank ||
        w.decl.dtype != b.decl.dtype || w.align != b.align ||
        !std::equal(w.decl.shape + 1, w.decl.shape + w.decl.rank, b.decl.shape + 1) ||
        !stored(prog, i, d) || a.unit != base.unit || a.bytes != 0 || a.tier != base.tier ||
        a.site != base.site || a.slab_slot != base.slab_slot || plan.unit_of_weight[i] != a.unit)
        return false;
    const Size rows = b.decl.shape[0], count = w.decl.shape[0];
    if (rows <= 0 || b.stored_bytes % rows || w.alias_row_off < 0 ||
        w.alias_row_off > rows - count) return false;
    const Size stride = b.stored_bytes / rows;
    return w.alias_byte_off == stride * w.alias_row_off && w.alias_byte_off % w.align == 0 &&
           w.stored_bytes == stride * count && w.stored_bytes <= b.stored_bytes - w.alias_byte_off;
}

template<class File>
Status source(const File& file, const RadFileEntry& e, const rad::WeightInfo& w,
              Shape decl, Plane (&selected)[RAD_ENC_MAX_PLANES]) {
    const auto& h = file.header();
    if (e.enc >= h.enc_count || !e.n_planes || e.n_planes > RAD_ENC_MAX_PLANES ||
        !inside(e.plane_first, e.n_planes, 0, h.plane_count) ||
        !e.bytes || e.offset % RAD_ALIGN_UNIT || !inside(e.offset, e.bytes, h.data_off, h.data_bytes))
        return Status::Directory;
    const auto& enc = file.encoding(e);
    if (!w.enc_known || enc.n_planes != int(e.n_planes) || !rad_enc_equal(&w.enc, &enc) ||
        w.n_sel <= 0 || w.n_sel > enc.n_planes) return Status::Directory;
    bool used[RAD_ENC_MAX_PLANES]{};
    for (int k = 0; k < w.n_sel; ++k) {
        const int s = w.sel[k];
        if (s < 0 || s >= enc.n_planes || used[s]) return Status::Directory;
        used[s] = true;
    }

    Shape src;
    if (!shape(e.rank, e.shape, src)) return Status::Geometry;
    Plane physical[RAD_ENC_MAX_PLANES]{};
    auto end = e.offset;
    for (int k = 0; k < enc.n_planes; ++k) {
        auto& d = physical[k];
        const auto& p = file.plane(e, k);
        if (!dimensions(enc.plane[k], src, d)) return Status::Geometry;
        if ((!k && p.offset != e.offset) || p.offset % RAD_ALIGN_SUB ||
            p.bytes != std::uint64_t(d.length) || p.offset < end ||
            !inside(p.offset, p.bytes, e.offset, e.bytes)) return Status::Range;
        end = p.offset + p.bytes;  // bounded by the blob and signed file extent
        d.start = Size(p.offset);
    }
    if (end != e.offset + e.bytes) return Status::Range;
    if (w.n_sel > 1 && (src.rows != decl.rows || src.cols != decl.cols)) return Status::Geometry;
    for (int k = 0; k < w.n_sel; ++k) {
        auto& d = selected[k];
        d = physical[w.sel[k]];
        const auto& p = enc.plane[w.sel[k]];
        Size count;
        if (w.sel_rows[k] <= 0 || w.sel_cols[k] <= 0 ||
            !product(w.sel_rows[k], w.sel_cols[k], count)) return Status::Geometry;
        // The whole-plane reshape in weight_share changes the dimensions
        // passed to rad_enc_plane_dims, so check the second geometry too.
        if (w.n_sel == 1 && p.kind == RAD_PLANE_TILED && p.block[0] == 1 && p.block[1] == 1 &&
            rad_dtype_bits(p.dtype) >= 8 && src.count == count) {
            Plane reshape;
            if (!dimensions(p, {w.sel_rows[k], w.sel_cols[k], count}, reshape) ||
                reshape.length != d.length) return Status::Geometry;
            reshape.start = d.start;
            d = reshape;
        }
        if (d.rows != w.sel_rows[k] || d.cols != w.sel_cols[k]) return Status::Geometry;
    }
    if (!w.row_order.empty()) {
        // A permutation bounds all partial row/column sums inside weight_share.
        const auto& d = selected[0];
        const Size n = e.rank == 1 ? d.cols : d.rows;
        if (w.n_sel != 1 || w.decl.shard != RAD_SHARD_NONE || w.decl.n_row_parts > 1 ||
            (e.rank == 1 && d.rows != 1) || n != w.decl.shape[0] ||
            n > INT32_MAX / 16 || w.row_order.size() != std::size_t(n)) return Status::Unsupported;
        std::vector<unsigned char> seen(w.row_order.size());
        for (auto index : w.row_order) {
            if (index < 0 || index >= n || seen[std::size_t(index)]) return Status::Geometry;
            seen[std::size_t(index)] = 1;
        }
    }
    return Status::Ok;
}

// Engine::warm_ngram_table merges touching ranges even when warming is
// off. table_warm_read joins one range before starting the next. Within
// a range all readers can own their vectors at once.
inline Status disk_charges(const DiskProof& proof, NgramGeometry& g, std::size_t* failing = nullptr) {
    if (proof.headroom < 0 || g.file_bytes <= 0) return Status::Unsupported;
    if (!rounded(g.file_bytes, block, g.mapping_pages)) return Status::Overflow;
    std::sort(g.views.begin(), g.views.end(), [](const auto& a, const auto& b) {
        return a.offset < b.offset;
    });
    Size end = 0, covered = 0;
    for (const auto& v : g.views) {
        if (failing) *failing = v.handle;
        // Distinct handles must own disjoint file bytes. They can share
        // pages. The last page can extend past EOF, the read cannot.
        if (v.offset < end || v.bytes <= 0 || v.offset > g.file_bytes - v.bytes) return Status::Range;
        if (v.offset == end && !g.ranges.empty()) g.ranges.back().second += v.bytes;
        else g.ranges.emplace_back(v.offset, v.bytes);
        end = v.offset + v.bytes;
        const Size start = std::max(covered, v.offset / block * block);
        if (!rounded(end, block, covered) || !add(g.page_cover, covered - start)) return Status::Overflow;
    }
    if (failing) *failing = 0;
    // One keep_cached record per distinct extent, and the unmerged
    // ngram_warm vector, its by-value copy and the merge workspace.
    if (!product(Size(g.views.size()), sizeof(NgramGeometry::Range), g.keep_records) ||
        !product(g.keep_records, 3, g.warm_records)) return Status::Overflow;
    g.context_runs = 4096 * sizeof(rad::PageRun);
    if (!proof.warm) return Status::Ok;

    const rad::TableWarmOpts opts{};
    if (opts.io != rad::WarmIo::Handle || opts.piece <= 0 || opts.readers <= 0 ||
        g.file_bytes > INT64_MAX - opts.piece) return Status::Unsupported;
    g.warm_threshold = std::max(rad::kNgramWarmFloor, proof.headroom);
    if (!add(g.warm_threshold, g.mapped)) return Status::Overflow;
    const int nt = int(std::max(1u, std::min(unsigned(opts.readers), proof.hardware_threads)));
    for (const auto& range : g.ranges) {
        const Size n = range.second;
        Size split, span;
        if (!rounded(n, nt, split) || !rounded(split / nt, RAD_ALIGN_POOL, span))
            return Status::Overflow;
        Size lo = 0, buffers = 0;
        for (int i = 0; i < nt; ++i) {
            Size hi = lo;
            if (!add(hi, span)) return Status::Overflow;
            if (lo >= n) break;
            const Size request = std::min(opts.piece, std::min(n, hi) - lo);
            Size pages;
            if (!rounded(request, block, pages) || !add(buffers, pages)) return Status::Overflow;
            g.warm_readers = std::max(g.warm_readers, i + 1);
            lo = hi;
        }
        g.warm_buffers = std::max(g.warm_buffers, buffers);
    }
    return Status::Ok;
}

// placement has checked the parallel maps, unique unit membership,
// slot-free mappings and all aliases. Never follow a payload pointer.
template<class File>
Status disk_views(const rad::Program& prog, const rad::Plan& plan, const File& file,
                  const WalkInputs& in, NgramGeometry& g, std::size_t& failing, DiskSite& site) {
    const bool combined = in.combined_sweep;
    g.file_bytes = file.size();
    std::set<rad_weight> seen;
    for (const auto& op : prog.ops) {
        if (!ngram_reader(op)) continue;
        if (combined && !op.weights.empty()) failing = op.weights.front();
        bool avx = false;
        site = host_gather(op, combined && !in.other, avx);
        if (site != DiskSite::None) return Status::Unsupported;
        site = DiskSite::Arity;
        if (op.op == "embed_lookup_q" ? op.weights.empty() || op.weights.size() > 2
                                     : op.weights.size() < 2 || op.weights.size() > 3)
            return Status::Unsupported;
        const RadFileEntry* entry = nullptr;
        for (std::size_t i = 0; i < op.weights.size(); ++i) {
            const auto h = op.weights[i];
            failing = h;
            site = DiskSite::Reader;
            if (!h || h >= prog.weights.size() || !rad::is_ngram_table(prog, h)) return Status::Unsupported;
            const auto& w = prog.weights[h];
            const auto& pl = plan.weight[h];
            site = DiskSite::Unit;
            if (w.alias_of || w.decl.group.layer != -1 || w.decl.group.expert != -1 ||
                pl.tier != rad::Tier::Mapped || pl.site != rad::Site::Host ||
                pl.unit < 0 || std::size_t(pl.unit) >= plan.units.size() ||
                !plan.units[std::size_t(pl.unit)].file_direct) return Status::Placement;
            site = DiskSite::Published;
            if (w.ptr || w.host_ptr || w.file_offset || w.file_plane_offset[0] || w.file_plane_bytes[0] ||
                w.source.empty() || w.source.find('\0') != std::string::npos) return Status::Unsupported;
            site = DiskSite::Shard;
            if (w.decl.shard != RAD_SHARD_NONE || w.decl.n_row_parts || w.n_part_spans ||
                w.shard_lo || w.shard_hi) return Status::Unsupported;
            site = DiskSite::Direct;
            if (w.n_sel != 1 || !rad::weight_file_direct(w, 1)) return Status::Unsupported;
            site = DiskSite::Entry;
            if (!i) {
                entry = file.find(w.source);
                if (!entry) return Status::Missing;
            } else if (w.source != prog.weights[op.weights[0]].source) return Status::Directory;
            site = DiskSite::Source;
            Shape decl;
            if (!shape(w.decl.rank, w.decl.shape, decl)) return Status::Geometry;
            Plane selected[RAD_ENC_MAX_PLANES]{};
            const auto status = source(file, *entry, w, decl, selected);
            if (status != Status::Ok) return status;
            const auto& enc = w.enc;
            site = DiskSite::Encoding;
            if (enc.scheme[RAD_ENC_STR - 1] || enc.transform[0]) return Status::Unsupported;
            for (int k = 0; k < enc.n_planes; ++k)
                if (enc.plane[k].role[RAD_ENC_STR - 1]) return Status::Directory;
            site = DiskSite::Stored;
            if (!stored(prog, h, decl) || selected[0].length != w.stored_bytes) return Status::Layout;
            site = DiskSite::Logical;
            Size logical;
            if (!bytes(w.decl.dtype, decl.count, logical) || logical != w.logical_bytes)
                return Status::Geometry;
            site = DiskSite::Operand;
            if (!rad_enc_valid(&enc) || !gather_shape(op, enc, *entry, w, i))
                return Status::Geometry;
            if (avx || in.recommended) {
                // Restrict the extra observation to PLE codes plus one BF16 scale.
                // gather_shape already verified the roles, types and operand positions.
                site = DiskSite::AvxFormat;
                const auto* scale = rad_enc_plane(&enc, "scale");
                if (!scale || scale->block[0] || scale->block[1] || scale->dtype != RAD_BF16 ||
                    enc.plane[0].dtype != RAD_F8E4M3) return Status::Unsupported;
                if (in.recommended && (op.op != "embed_lookup_q" || entry->shape[0] != 160003584 ||
                                       entry->shape[1] != 128)) return Status::Unsupported;
                g.windows_avx |= avx;
            }
            site = DiskSite::Totals;
            if (!seen.insert(h).second) continue;
            Size unit;
            if (!add(g.mapped, w.stored_bytes) || !rounded(w.stored_bytes, RAD_ALIGN_UNIT, unit) ||
                !add(g.planner_bytes, unit)) return Status::Overflow;
            g.views.push_back({h, w.sel[0], selected[0].start, w.stored_bytes});
        }
        failing = 0;
    }
    site = DiskSite::Totals;
    // Main and hint gathers must read the same pair of physical views.
    if (in.recommended && g.views.size() != 2) return Status::Placement;
    Size total = plan.tower_host_bytes;
    if (!g.mapped || !add(total, g.mapped) || total != plan.totals.bytes[int(rad::Tier::Mapped)])
        return Status::Placement;
    site = DiskSite::Charges;
    return disk_charges(*in.disk, g, combined ? &failing : nullptr);
}

// engine_load publishes the selected directory offsets before skipping SSD
// weights. No LoadRun, spill, upload or sweep tracking for these jobs.
// Mover::read_held goes through read_aligned even for direct weights.
template<class File>
Status store_reads(const rad::Program& prog, const rad::Plan& plan, const File& file,
                   const StoreProof& proof, StoreGeometry& g, std::size_t& failing, bool combined) {
    scratch_detail::Largest inputs;
    for (const auto& unit : g.units) {
        const auto& u = plan.units[std::size_t(unit.index)];
        bool relaid = false;
        Size unit_max = 0;
        for (std::size_t j = 0; j < u.weights.size(); ++j) {
            const auto h = u.weights[j];
            failing = h;
            const auto& w = prog.weights[h];
            if (w.source.empty() || w.source.find('\0') != std::string::npos ||
                !w.row_order.empty()) return Status::Unsupported;
            const auto* entry = file.find(w.source);
            if (!entry) return Status::Missing;  // even an optional would have a store job
            Shape decl;
            if (!shape(w.decl.rank, w.decl.shape, decl)) return Status::Geometry;
            Plane selected[RAD_ENC_MAX_PLANES]{};
            const auto status = source(file, *entry, w, decl, selected);
            if (status != Status::Ok) return status;
            if (!stored(prog, h, decl, combined)) return Status::Layout;
            const bool direct = rad::weight_file_direct(w, 1);
            if (!direct && (!u.file_relaid || !rad::weight_file_relaid(prog, w, 1)))
                return Status::Unsupported;
            relaid |= !direct;
            Size first = INT64_MAX, end = 0, dense = 0;
            for (int k = 0; k < w.n_sel; ++k) {
                const auto& d = selected[k];
                if (!add(dense, d.length)) return Status::Overflow;
                first = std::min(first, d.start);
                end = std::max(end, d.start + d.length);  // source proved file containment
            }
            if (direct && (w.n_sel != 1 || w.stored_bytes != dense)) return Status::Range;
            // Planner compares the dense sum. The mover takes the enclosing
            // span, then expands on BOTH sides. A window-sized span can
            // still exceed the admitted pageable input by a page.
            const Size span = end - first, base = first / block * block;
            Size aligned;
            if (!rounded(end - base, block, aligned)) return Status::Overflow;
            if (w.stored_bytes > RAD_PLACE_FILE_WINDOW_BYTES || span > RAD_PLACE_FILE_WINDOW_BYTES ||
                aligned > RAD_PLACE_FILE_WINDOW_BYTES) return Status::Range;
            if (aligned > file.size() - base) g.tail_bounce = 1LL << 20;
            unit_max = std::max(unit_max, dense);
            g.relay_max = std::max(g.relay_max, aligned);
            inputs.insert(aligned);
            // Each unit end and weight offset was proved before this pass.
            g.reads.push_back({h, unit.offset + u.offset[j], w.stored_bytes,
                               unit.stride - u.offset[j], first, dense, span, aligned, !direct});
        }
        if (relaid != u.file_relaid) return Status::Placement;
        if (relaid) {
            ++g.relaid_units;
            // hold_in_ram includes direct siblings of a relaid weight.
            g.relay_input_max = std::max(g.relay_input_max, unit_max);
        }
    }
    failing = 0;
    // Each fill job is taken once. Per-thread retained maxima belong to
    // distinct jobs. Keep the full allowance for reuse after the fill.
    if (!inputs.sum(proof.threads, g.relay_fill_bound)) return Status::Overflow;
    if (g.relaid_units != plan.relaid_units || g.relay_input_max != plan.relay_input_max ||
        g.relay_fill_bound > g.relay_allowance) return Status::Placement;
    return Status::Ok;
}

inline Status consume(const rad::WeightInfo& w, const Plane* planes, const rad::PlaneShare* shares,
                      bool device, WalkTotals& t, scratch_detail::Charges& charges) {
    Size dense = 0, padded = 0;
    const Size initial = t.runs;
    for (int k = 0; k < w.n_sel; ++k) {
        const auto& d = planes[k];
        const auto& s = shares[k];
        if (s.rows != d.rows || s.cols != d.cols || s.row_bytes != d.row ||
            s.dtype != w.enc.plane[w.sel[k]].dtype) return Status::Geometry;
        Size written = 0;
        for (const auto& q : s.rects) {
            // Only whole-row rectangles or one-row vector slices collapse
            // to a single contiguous run. Prove source and destination ends
            // by subtraction before the reference loader forms offsets.
            if (q.rows <= 0 || q.row0 < 0 || q.row0 > d.rows - q.rows ||
                q.bytes <= 0 || q.byte0 < 0 || q.byte0 > d.row - q.bytes ||
                (q.rows != 1 && (q.byte0 || q.bytes != d.row))) return Status::Range;
            const Size start = q.row0 * d.row + q.byte0;
            const Size length = q.rows * q.bytes;
            if (start > d.length - length || written > d.length - length ||
                d.start > INT64_MAX - start - length) return Status::Range;
            written += length;
            if (++t.runs > INT32_MAX / 16) return Status::Overflow;
        }
        if (written != d.length) return Status::Range;
        Size aligned;
        if (!add(dense, written) || !rounded(written, 64, aligned) || !add(padded, aligned))
            return Status::Overflow;
    }
    if (!add(t.total, dense) || !add(t.stored, w.stored_bytes)) return Status::Overflow;
    if (w.identity && !w.widen && !w.narrow && !w.pad_cols) {
        if (dense != w.stored_bytes || w.n_sel != 1) return Status::Range;
        if (!add(t.direct, dense)) return Status::Overflow;
    } else {
        if (!add(t.staged_dense, dense) || !add(t.staged_padded, padded) ||
            !charges.stage(padded, w.stored_bytes, device, t.runs - initial > w.n_sel))
            return Status::Overflow;
        ++t.stages;
    }
    return Status::Ok;
}

// On TP1 the main file contributes one whole layout. Reconstruct its order
// and id from checked metadata only. tower_layouts also forms payload pointers,
// which are unnecessary here. Keep this spelling in sync with tower_share.cpp.
struct TowerPart {
    std::string description;
    Size bytes;
    rad_weight handle;
};

inline Status tower_part(rad_weight handle, const rad::WeightInfo& w,
                         const RadFileEntry& e, const RadEncoding& enc,
                         const Plane* planes, const rad::PlaneShare* shares,
                         std::vector<TowerPart>& parts) {
    if (enc.scheme[RAD_ENC_STR - 1] || enc.transform[RAD_ENC_STR - 1]) return Status::Directory;
    for (int k = 0; k < enc.n_planes; ++k)
        if (enc.plane[k].role[RAD_ENC_STR - 1]) return Status::Directory;
    if (w.source.empty() || w.source.find('\0') != std::string::npos ||
        w.layout_tag.find('\0') != std::string::npos || !w.row_order.empty())
        return Status::Unsupported;
    std::string d = w.source + "\n" + rad::enc_name(enc);
    for (std::uint32_t i = 0; i < e.rank; ++i) d += rad::fmt(" %lld", (long long)e.shape[i]);
    d += rad::fmt("\n%s %d%d%d %u", w.layout_tag.c_str(), int(w.identity), int(w.widen),
                  int(w.narrow), unsigned(w.stored_dtype));
    for (std::uint32_t i = 0; i < w.stored_rank; ++i)
        d += rad::fmt(" %lld", (long long)w.stored_shape[i]);
    d += rad::fmt(" %lld %lld\n", (long long)w.stored_bytes, (long long)w.align);
    for (int k = 0; k < w.n_sel; ++k) {
        // One complete physical plane, including after a whole-plane reshape.
        // Also protect the digest loop's last 64 MiB increment.
        const auto& p = planes[k];
        const auto& rects = shares[k].rects;
        if (rects.size() != 1 || rects[0].row0 || rects[0].byte0 ||
            rects[0].rows != p.rows || rects[0].bytes != p.row ||
            p.length > INT64_MAX - (64LL << 20)) return Status::Unsupported;
        d += rad::fmt("%d %lld 0,%lld,0,%lld\n", int(w.sel[k]), (long long)p.length,
                      (long long)p.rows, (long long)p.row);
    }
    parts.push_back({std::move(d), w.stored_bytes, handle});
    return Status::Ok;
}

inline Status pack_tower(std::vector<TowerPart>& parts, const TowerProof& proof,
                         Size expected, TowerGeometry& g, std::size_t* failing = nullptr) {
    if (parts.empty()) return Status::Missing;
    std::sort(parts.begin(), parts.end(), [](const auto& a, const auto& b) {
        return a.description < b.description;
    });
    auto hash = rad::kFnv1a64Basis;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        const auto& part = parts[i];
        if (failing) *failing = part.handle;
        if (i && part.description == parts[i - 1].description) return Status::Unsupported;
        hash = rad::fnv1a64(part.description, hash);
        // placement proved each alignment divides RAD_ALIGN_UNIT.
        Size at;
        if (!add(g.stored, part.bytes) || !rounded(g.allocation, RAD_ALIGN_UNIT, at))
            return Status::Overflow;
        g.allocation = at;
        if (!add(g.allocation, part.bytes)) return Status::Overflow;
        g.slots.push_back({part.handle, at, part.bytes});
    }
    if (failing) *failing = 0;
    if (!rounded(g.allocation, RAD_ALIGN_POOL, g.pins)) return Status::Overflow;
    if (g.stored != expected || g.pins != proof.pins) return Status::Placement;
    g.id = rad::fmt("%016llx", (unsigned long long)hash);
    // Reject even a different digest or an in-flight fill. Never take credit
    // for another holder or read the payload to try to establish a match.
    if (!proof.unheld || !proof.unheld(g.id)) return Status::Unsupported;
    return Status::Ok;
}
}  // namespace walk_detail

// File is a validated RadFile in the engine, a directory-only fixture in
// host tests. No entry bytes are dereferenced. Unknown remainder permits
// component reporting but never produces a ColdPlan.
template<class File>
[[nodiscard]] WalkResult walk(const rad::Program& prog, const rad::Plan& plan,
                              const File& file, const WalkInputs& in) {
    using namespace walk_detail;
    if (!in.cold_main_only || !file.is_open() || in.device < 0 || in.device == INT32_MAX ||
        in.workers < 2 || in.workers > worker_limit || plan.world_size != 1 || plan.rank != 0 ||
        prog.ctx.world_size != 1 || prog.ctx.rank != 0 || prog.ctx.shape_probe) return {};
    const Size extent = file.size();
    const auto& h = file.header();
    if (extent <= 0 || extent > INT64_MAX - min_payload - 2 * block ||
        h.file_bytes != std::uint64_t(extent) || !h.data_off || h.data_off % RAD_ALIGN_POOL ||
        !inside(h.data_off, h.data_bytes, 0, h.file_bytes) ||
        h.plane_count > h.file_bytes / sizeof(RadFilePlane) ||
        h.enc_count > h.file_bytes / sizeof(RadEncoding)) return {Status::Directory};

    WalkTotals t;
    std::optional<StoreGeometry> store;
    const auto reader = std::find_if(prog.ops.begin(), prog.ops.end(), ngram_reader);
    const bool declared = reader != prog.ops.end();
    const bool disk = declared && in.disk.has_value();
    if (in.combined_sweep && declared && !disk)
        return {Status::NeedDiskProof, reader->weights.empty() ? 0u : reader->weights.front()};
    if (in.recommended && (!in.combined_sweep || in.store || in.other || !disk || in.disk->warm))
        return {Status::Unsupported};
    std::size_t failed_at = 0;
    DiskSite site = DiskSite::Placement;
    const auto fit = placement(prog, plan, in, t, store, disk, failed_at, site);
    if (in.combined_sweep && fit != Status::Ok) {
        WalkResult refused{fit, failed_at};
        if (disk) refused.disk_site = site;
        return refused;
    }
    if (fit != Status::Ok && fit != Status::TowerOnly && fit != Status::StoreOnly &&
        fit != Status::NgramOnly) return {fit};
    std::optional<NgramGeometry> ngram;
    if (!declared) ngram.emplace();
    if (disk) {
        std::size_t failing = 0;
        const auto status = disk_views(prog, plan, file, in, ngram.emplace(), failing, site);
        if (status != Status::Ok) {
            WalkResult refused{status, failing};
            refused.disk_site = site;
            return refused;
        }
    }
    std::vector<TowerPart> parts;
    scratch_detail::Charges charges;
    for (std::size_t i = 1; i < prog.weights.size(); ++i) {
        const auto& w = prog.weights[i];
        const auto& pl = plan.weight[i];
        const bool tower = pl.tier == rad::Tier::Mapped && pl.site == rad::Site::DeviceZeroCopy;
        if (w.ptr || w.host_ptr) return {Status::Unsupported, i};
        if (fit != Status::Ok && !tower) continue;
        if (w.alias_of) {
            if (!alias(prog, plan, i)) return {Status::Alias, i};
            ++t.aliases;
            continue;
        }
        // Only the mover fills held units. File views were proved above.
        // A new RAM tower, although Mapped, gets real host runs and stages.
        if (in.combined_sweep && (pl.tier == rad::Tier::SSD || (pl.tier == rad::Tier::Mapped && !tower)))
            continue;
        const auto* entry = file.find(w.source);
        if (!entry) {
            if (tower || !w.decl.optional || w.enc_known) return {Status::Missing, i};
            ++t.absent;
            continue;
        }
        Shape decl;
        if (!shape(w.decl.rank, w.decl.shape, decl)) return {Status::Geometry, i};
        Plane selected[RAD_ENC_MAX_PLANES]{};
        const auto check = source(file, *entry, w, decl, selected);
        if (check != Status::Ok) return {check, i};
        if (!stored(prog, i, decl, in.combined_sweep)) return {Status::Layout, i};

        // Only now use the actual TP1 share producer. The products, bit
        // lengths, block rounding, reshape and permutation were checked above.
        rad::PlaneShare shares[RAD_ENC_MAX_PLANES];
        if (rad::weight_share(w, file.encoding(*entry), entry->rank, entry->shape,
                              1, 0, shares, nullptr) != RAD_OK) return {Status::Geometry, i};
        const auto result = consume(w, selected, shares, plan.weight[i].tier == rad::Tier::VRAM,
                                    t, charges);
        if (result != Status::Ok) return {result, i};
        if (tower) {
            const auto part = tower_part(rad_weight(i), w, *entry, file.encoding(*entry),
                                         selected, shares, parts);
            if (part != Status::Ok) return {part, i};
        }
    }
    std::optional<TowerGeometry> geometry;
    if (in.tower) {
        std::size_t failing = 0;
        const auto packed = pack_tower(parts, *in.tower, plan.tower_host_bytes, geometry.emplace(),
                                       in.combined_sweep ? &failing : nullptr);
        if (packed != Status::Ok) return {packed, failing};
    }
    if (store) {
        std::size_t failing = 0;
        const auto status = store_reads(prog, plan, file, *in.store, *store, failing, in.combined_sweep);
        if (status != Status::Ok) return {status, failing};
    }
    if (fit != Status::Ok)
        return {fit, 0, {}, {}, std::move(geometry), std::move(store), std::move(ngram)};
    ColdPlan p{{1, 1, in.device, in.workers, extent, in.other.value_or(-1), true, true}, {}};
    if (!charges.finish(p, std::size_t(t.runs), std::size_t(t.stages))) return {Status::Overflow};
    t.scratch = p.limits;
    t.bounce = p.bounce;
    t.tracking = p.tracking;
    // The external remainder must cover these separate readers as well
    // as the independently bounded metadata, stacks and plugin work. Never
    // spend the store/relay allowance or the sweep's bounces a second time.
    Size separate = store ? store->tail_bounce : 0;
    if (ngram && !add(separate, ngram->warm_buffers)) return {Status::Overflow};
    if (!in.other || *in.other <= separate || *in.other % block)
        return {Status::NeedRemainder, 0, t, {}, std::move(geometry), std::move(store), std::move(ngram)};
    if (!p.required()) return {Status::Overflow};
    return {Status::Ok, 0, t, p, std::move(geometry), std::move(store), std::move(ngram)};
}

}  // namespace brl::brt::card_loader
