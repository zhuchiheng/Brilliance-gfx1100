/* Private W3 TP1 diagnostic. Borrow the live placement, registry and open
 * main directory synchronously in before_pools. Nothing here prices memory,
 * validates a layout, calls a hook or grants permission to load. */
#pragma once

#include "brt/card_request.h"
#include "format/radfile.h"
#include "place/planner.h"

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace brl::brt::card_loader {

struct InventoryWorkspace {
    static constexpr std::size_t slots = 131072;  // includes handle zero
    unsigned char flags[slots];
};

enum class InventoryState { OutsideScope, Capacity, Placement, Operand, Counted };
enum class InventoryPath { Device, Pinned, Tower, Store, Disk, Mapped, Other };
enum class InventoryFamily {
    Unknown, Gemm, Moe, Vocab, Norm, Conv, IqrGemm, IqrMoe, IqrVocab
};

struct InventoryWork {
    std::uint32_t weights = 0, direct = 0, widen = 0, narrow = 0, pad = 0, conflicting = 0;
    std::uint32_t relayout = 0, resolved = 0, unidentified = 0;
    std::uint32_t private_dtype = 0, bad_selection = 0;
    std::uint32_t families[static_cast<unsigned>(InventoryFamily::IqrVocab) + 1]{};
};

struct InventoryRow {
    struct Key {
        InventoryPath path;
        InventoryFamily family;
        int plugin, index, domain, operand;
        std::uint32_t dtype;
        bool operator==(const Key&) const = default;
    } key;
    std::uint32_t first, count;
};

struct Inventory {
    InventoryState state = InventoryState::OutsideScope;
    std::uint32_t handle = 0;  // structural refusal where available
    std::uint32_t weights = 0, aliases = 0, absent = 0, missing = 0, bad_source = 0;
    std::uint32_t store_units = 0, first_missing = 0, first_unidentified = 0;
    std::uint32_t bad_operand = 0, bad_kernel = 0, unknown_family = 0;
    InventoryWork by_path[static_cast<unsigned>(InventoryPath::Other) + 1]{};
    static constexpr unsigned capacity = 128;
    InventoryRow rows[capacity]{};
    unsigned used = 0, unbucketed = 0;

    const InventoryWork& at(InventoryPath path) const { return by_path[static_cast<unsigned>(path)]; }
};

static_assert(sizeof(Inventory) <= 8192);
static_assert(sizeof(InventoryWorkspace) == 131072);

namespace inventory_detail {

// Row names and family labels are diagnostic hints from the resolved row.
// Never infer the kernel from a dtype, an op name or a layout tag.
inline std::string_view label(const char* s) {
    if (!s) return {};
    for (std::size_t n = 0; n < 64; ++n)
        if (!s[n]) return {s, n};
    return {};
}

inline InventoryFamily family(const RadKernelInfo& ki) {
    using F = InventoryFamily;
    const auto f = label(ki.family), name = label(ki.name);
    if (name.empty()) return F::Unknown;
    if (f == "gemm")
        return name == "gemm_iqr_nt_m64" || name == "gemm_iqr_gated" ||
               name == "gemm_iqr_dual" || name == "gemm_iqr_tiled" ? F::IqrGemm : F::Gemm;
    if (f == "moe")
        return name == "moe_gemm_iqr" || name == "moe_gemm_iqr_mod4" ? F::IqrMoe : F::Moe;
    if (f == "vocab")
        return name == "logits_gemm_iqr" || name == "logits_gemm_vocab_iqr" ? F::IqrVocab : F::Vocab;
    if (f == "norm") return F::Norm;
    if (f == "conv") return F::Conv;
    return F::Unknown;
}

enum : unsigned char { Member = 1, Operand = 2, Lookup = 4 };

inline InventoryState index(const rad::Program& prog, const rad::Plan& plan,
                            InventoryWorkspace& ws, std::uint32_t& bad) {
    const auto n = prog.weights.size();
    if (n > ws.slots || prog.ops.size() > ws.slots || plan.units.size() >= ws.slots)
        return InventoryState::Capacity;
    if (n < 2 || plan.weight.size() != n || plan.unit_of_weight.size() != n || plan.units.size() >= n)
        return InventoryState::Placement;
    for (std::size_t i = 0; i < n; ++i) ws.flags[i] = 0;
    std::size_t left = n - 1;
    for (std::size_t j = 0; j < plan.units.size(); ++j) {
        const auto& u = plan.units[j];
        if (u.weights.empty() || u.weights.size() > left || u.weights.size() != u.offset.size() ||
            u.copy || (u.ram_held && u.tier != rad::Tier::SSD)) return InventoryState::Placement;
        left -= u.weights.size();
        for (auto h : u.weights) {
            bad = h;
            if (!h || h >= n || ws.flags[h] || prog.weights[h].alias_of) return InventoryState::Placement;
            const auto& pl = plan.weight[h];
            if (pl.unit != int(j) || plan.unit_of_weight[h] != pl.unit || pl.tier != u.tier ||
                pl.site != u.site || pl.slab_slot != u.slab_slot) return InventoryState::Placement;
            ws.flags[h] = Member;
        }
        bad = 0;
    }
    for (rad_weight h = 1; h < n; ++h) {
        bad = h;
        const auto base = prog.weights[h].alias_of;
        if (!base) {
            if (!ws.flags[h]) return InventoryState::Placement;
            continue;
        }
        if (base >= h || !ws.flags[base]) return InventoryState::Placement;
        const auto& a = plan.weight[h];
        const auto& b = plan.weight[base];
        if (a.unit != b.unit || plan.unit_of_weight[h] != a.unit || a.tier != b.tier ||
            a.site != b.site || a.slab_slot != b.slab_slot || a.bytes) return InventoryState::Placement;
    }
    bad = 0;
    // Mark operand bindings once, including many weights sharing a WTAB
    // operand. Never rescan every expert in an op for each of its weights.
    left = 16 * ws.slots;
    for (std::size_t j = 0; j < prog.ops.size(); ++j) {
        const auto& op = prog.ops[j];
        if (op.weights.size() > left || op.bands.size() > ws.slots) return InventoryState::Capacity;
        if (!op.weight_opd.empty() && op.weight_opd.size() != op.weights.size())
            return InventoryState::Operand;
        left -= op.weights.size();
        const bool lookup = op.op == "embed_lookup_q" || op.op == "embed_lookup_planes";
        for (std::size_t k = 0; k < op.weights.size(); ++k) {
            const auto h = op.weights[k];
            if (!h || h >= n) {
                bad = h;
                return InventoryState::Operand;
            }
            if (lookup) ws.flags[h] |= Lookup;
            const auto& w = prog.weights[h];
            const int operand = op.weight_opd.empty() || op.weight_opd[k] < 0 ? int(k) : op.weight_opd[k];
            if (j && w.lay_op == int(j) && operand < rad::MAX_OPERANDS && w.lay_operand == operand)
                ws.flags[h] |= Operand;
        }
    }
    return InventoryState::Counted;
}

inline InventoryPath path(const rad::MoveUnit& u, unsigned char flags, const rad::Config& cfg) {
    using P = InventoryPath;
    switch (u.tier) {
    case rad::Tier::VRAM: return P::Device;
    case rad::Tier::HostPinned: return P::Pinned;
    case rad::Tier::SSD: return u.ram_held ? P::Store : P::Disk;
    case rad::Tier::Mapped:
        if (u.site == rad::Site::Host) return P::Mapped;
        if (u.site == rad::Site::DeviceZeroCopy && !(flags & Lookup) &&
            cfg.tower_resolved == rad::TablePlacement::Ram) return P::Tower;
        return P::Other;
    default: return P::Other;
    }
}

inline bool selection(const rad::WeightInfo& w, const RadFileEntry& entry) {
    if (!w.enc_known || !entry.n_planes || entry.n_planes > RAD_ENC_MAX_PLANES ||
        w.enc.n_planes != int(entry.n_planes) || w.n_sel <= 0 || w.n_sel > w.enc.n_planes) return false;
    bool seen[RAD_ENC_MAX_PLANES]{};
    for (int k = 0; k < w.n_sel; ++k) {
        const int s = w.sel[k];
        if (s < 0 || s >= w.enc.n_planes || seen[s] || w.sel_rows[k] <= 0 || w.sel_cols[k] <= 0)
            return false;
        seen[s] = true;
    }
    return true;
}

inline void callback(const rad::Program& prog, rad_weight h, bool bound,
                     InventoryPath route, InventoryWork& work, Inventory& out) {
    ++work.relayout;
    const auto& w = prog.weights[h];
    // This accessor checks signed op, band and domain before any row access.
    const auto* ki = bound ? rad::weight_layout_kernel(prog, w) : nullptr;
    if (!bound) ++out.bad_operand;
    else if (!ki || !ki->relayout || ki->domain != w.lay_dom) ++out.bad_kernel;
    else {
        const auto& op = prog.ops[std::size_t(w.lay_op)];
        const auto& row = *op.bands[std::size_t(w.lay_band)].dom[w.lay_dom].row;
        ++work.resolved;
        const auto f = family(*ki);
        ++work.families[static_cast<unsigned>(f)];
        const InventoryRow::Key key{route, f, row.plugin_order, row.index, w.lay_dom,
                                    w.lay_operand, w.stored_dtype};
        unsigned i = 0;
        while (i < out.used && !(out.rows[i].key == key)) ++i;
        if (i < out.used) ++out.rows[i].count;
        else if (i < out.capacity) out.rows[out.used++] = {key, h, 1};
        else ++out.unbucketed;
        if (f != InventoryFamily::Unknown) return;
        ++out.unknown_family;
    }
    ++work.unidentified;
    if (!out.first_unidentified) out.first_unidentified = h;
}

// Directory is the synthetic seam. Production uses only the owner-validated
// RadFile's existing string_view index. No plane data, shares or sweep state.
template<class Directory>
Inventory collect(const CardPlacement& placed, const Directory& file, InventoryWorkspace& ws) {
    Inventory out;
    const auto& p = placed.pass;
    const auto& cfg = p.effective;
    const auto& rc = placed.rank_cfg;
    const auto& prog = p.program;
    const auto& plan = p.plan;
    if (!placed.planned || !p.path || p.path->host_device || p.path->ppc || p.path->pipeline ||
        p.path->broker || p.ranks != 1 || p.rank || cfg.tp != 1 || rc.tp != 1 ||
        p.device < 0 || p.device != p.identified_device || prog.ctx.shape_probe ||
        prog.ctx.world_size != 1 || prog.ctx.rank || plan.world_size != 1 || plan.rank ||
        cfg.copyless_residents || rc.copyless_residents ||
        cfg.process_per_card || rc.process_per_card || !cfg.weight_sidecar.empty() ||
        !rc.weight_sidecar.empty() || !cfg.draft_model.empty() || !rc.draft_model.empty() ||
        !file.is_open()) return out;
    if (file.entry_count() < 0 || file.entry_count() > 1048576) {
        out.state = InventoryState::Capacity;
        return out;
    }
    out.state = index(prog, plan, ws, out.handle);
    if (out.state != InventoryState::Counted) return out;
    // Every counter and histogram bin increments at most once per handle
    // (or per unit). All are bounded by slots - 1, even on opaque layouts.
    for (const auto& u : plan.units) if (u.ram_held) ++out.store_units;
    for (rad_weight h = 1; h < prog.weights.size(); ++h) {
        ++out.weights;
        const auto& w = prog.weights[h];
        if (w.alias_of) {
            ++out.aliases;
            continue;
        }
        if (w.source.empty() || w.source.size() > 4096 || w.source.find('\0') != std::string::npos) {
            ++out.bad_source;
            continue;
        }
        const auto* entry = file.find(std::string_view(w.source));
        if (!entry) {
            if (w.decl.optional && !w.enc_known) ++out.absent;
            else {
                ++out.missing;
                if (!out.first_missing) out.first_missing = h;
            }
            continue;
        }
        const auto& u = plan.units[std::size_t(plan.unit_of_weight[h])];
        const auto route = path(u, ws.flags[h], cfg);
        auto& work = out.by_path[static_cast<unsigned>(route)];
        ++work.weights;
        if (w.stored_dtype >= RAD_DT_PLUGIN_BASE) ++work.private_dtype;
        if (!selection(w, *entry)) ++work.bad_selection;
        // Count declared operations even when geometry would refuse them.
        const int conversions = int(w.widen) + int(w.narrow) + int(w.pad_cols);
        if (conversions > 1 || (!w.identity && conversions)) ++work.conflicting;
        else if (!w.identity) callback(prog, h, (ws.flags[h] & Operand) != 0, route, work, out);
        else if (w.widen) ++work.widen;
        else if (w.narrow) ++work.narrow;
        else if (w.pad_cols) ++work.pad;
        else ++work.direct;
    }
    return out;
}

}  // namespace inventory_detail

[[nodiscard]] inline Inventory observe_inventory(const CardPlacement& placed, const rad::RadFile& file,
                                                 InventoryWorkspace& workspace) {
    return inventory_detail::collect(placed, file, workspace);
}

}  // namespace brl::brt::card_loader
