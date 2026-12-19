/* Private W5, DS41 Windows TP2. One process, one cold tower fill.
 * Read-only observations. No grant, payload read, device call or ownership transfer. */
#pragma once

#include "brt/card_file.h"
#include "brt/card_loader_walk.h"
#include "mem/tower_share.h"
#include "runtime/residency.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace brl::brt::rank_tower {
using Size = std::int64_t;
using Address = std::uintptr_t;

// The caller fences a single attempt through last release. Never serialize these borrows.
struct Owner {
    std::uint64_t process = 0, engine = 0, attempt = 0;
    int ppc_rank = -1; // actual child index, also when opted in via environment
    const void* guard = nullptr;
    const card_file::MainReceipt* mapping = nullptr;
    card_file::detail::Stamp stamp{};
    bool operator==(const Owner&) const = default;
};

struct Rank {
    const rad::Program& program;
    const rad::Plan& plan;
    const rad::Config& config;
    int device;
    Owner owner;
    const void* source; // actual tower_source result
    std::span<const rad::TowerLayout> layouts; // before grouping by id
};

struct Cost {
    Size stored = 0, source = 0, allocation = 0, pins = 0;
    Size runs = 0, stages = 0; // writer only, before sweep coalescing
    bool operator==(const Cost&) const = default;
};

namespace detail {
namespace walk = card_loader::walk_detail;
using walk::add;
using walk::rounded;

inline Address addr(const void* p) { return reinterpret_cast<Address>(p); }
inline bool range(Address a, Size n) {
    return a && n > 0 && std::uint64_t(n) <= UINTPTR_MAX - a;
}

struct Reader {
    std::string op, plugin;
    const RadKernelInfo* kernel;
    int operand;
    Size hi;
    bool operator==(const Reader&) const = default;
};

struct Slot {
    // tower_part includes source, encoding, source shape, load form, stored
    // shape, bytes, alignment, selection and the complete ordered rectangles.
    std::string description, name;
    Size offset, bytes, first, length, rows, cols;
    int layer;
    std::uint32_t dtype, rank, input;
    bool padded, staged;
    std::vector<Reader> readers;
    bool operator==(const Slot&) const = default;
};

struct Image {
    Cost cost;
    std::array<Size, 3> encoder{};
    std::string id;
    std::vector<Slot> slots;
    bool operator==(const Image&) const = default;
};

struct Local {
    int index, device;
    const rad::Program* program;
    const rad::Plan* plan;
    std::vector<rad_weight> handles; // in physical slot order
    bool operator==(const Local&) const = default;
};

inline bool mapped(const auto& x) {
    return x.tier == rad::Tier::Mapped && x.site == rad::Site::DeviceZeroCopy;
}

// Same validated main file throughout. One plain complete plane per DS41
// weight. Only built-in load forms, never a plugin-defined transformation.
template<class File>
bool part(const Rank& r, const File& file, rad_weight h, bool published,
          std::vector<walk::TowerPart>& parts, Slot& s) {
    const auto& w = r.program.weights[h];
    if (!w.name.starts_with("v.") || w.name.find('\0') != std::string::npos ||
        w.source.empty() || w.source.find_first_of("\r\n\0", 0, 3) != std::string::npos ||
        w.decl.optional || w.alias_of || w.alias_row_off || w.alias_byte_off ||
        w.decl.shard != RAD_SHARD_NONE || w.decl.n_row_parts || w.n_part_spans ||
        w.shard_lo || w.shard_hi || !w.row_order.empty() || !w.identity ||
        w.lay_op != -1 || w.lay_band != -1 || w.lay_dom != -1 || w.lay_operand != -1 ||
        w.n_sel != 1 || w.sel[0] || w.enc.n_planes != 1 || w.narrow ||
        (w.decl.dtype != RAD_BF16 && w.decl.dtype != RAD_F32) ||
        (w.decl.rank != 1 && w.decl.rank != 2)) return false;
    const auto* e = file.find(w.source);
    const auto input = w.enc.plane[0].dtype;
    const auto plain = rad_enc_plain(input);
    walk::Shape shape;
    walk::Plane planes[RAD_ENC_MAX_PLANES]{};
    Size logical;
    if (!e || !rad_enc_equal(&plain, &w.enc) ||
        !walk::shape(w.decl.rank, w.decl.shape, shape) ||
        !walk::bytes(w.decl.dtype, shape.count, logical) || logical != w.logical_bytes ||
        walk::source(file, *e, w, shape, planes) != card_loader::WalkStatus::Ok ||
        !walk::stored(r.program, h, shape)) return false;
    const auto& d = planes[0];
    if (w.pad_cols && (w.name != "v.patch.weight" || input != RAD_BF16 ||
                       d.cols != 588 || shape.cols != 592)) return false;
    rad::PlaneShare shares[RAD_ENC_MAX_PLANES];
    std::string why;
    if (rad::weight_share(w, file.encoding(*e), e->rank, e->shape,
                          r.plan.world_size, r.plan.rank, shares, &why) != RAD_OK ||
        shares[0].dtype != input || shares[0].rows != d.rows || shares[0].cols != d.cols ||
        shares[0].row_bytes != d.row ||
        walk::tower_part(h, w, *e, w.enc, planes, shares, parts) != card_loader::WalkStatus::Ok)
        return false;
    if (published) {
        if (!mapped(w) || w.slab_slot != -1 || w.file_offset != e->offset ||
            w.file_plane_offset[0] != e->offset || w.file_plane_bytes[0] != d.length ||
            !w.host_ptr || !w.ptr) return false;
    } else if (w.ptr || w.host_ptr || w.file_offset || w.file_plane_offset[0] ||
               w.file_plane_bytes[0] || w.slab_slot != -1 || mapped(w)) return false;
    for (int k = 1; k < RAD_ENC_MAX_PLANES; ++k)
        if (w.file_plane_offset[k] || w.file_plane_bytes[k]) return false;
    s = {parts.back().description, w.name, 0, w.stored_bytes, d.start, d.length,
         shape.rows, shape.cols, w.decl.group.layer, w.decl.dtype, w.decl.rank, input,
         w.pad_cols, !rad::weight_file_direct(w, r.plan.world_size), {}};
    return true;
}

template<class File>
bool inspect(const Rank& r, const File& file, int index, bool published,
             Image& image, Local& local) {
    const auto& p = r.plan;
    const auto& g = r.program;
    const auto& c = r.config;
    const auto& enc = g.encoder;
    const auto n = g.weights.size();
    if (index < 0 || index > 1 || r.device < 0 || r.device == INT32_MAX ||
        c.tp != 2 || p.world_size != 2 || g.ctx.world_size != 2 || g.ctx.shape_probe ||
        p.rank != index || g.ctx.rank != index || c.ppc_rank != r.owner.ppc_rank ||
        (c.ppc_rank < 0 && c.process_per_card) || !c.deterministic || p.dynamic ||
        !c.weight_sidecar.empty() || !c.draft_model.empty() || c.copyless_residents ||
        !p.fits() || p.vram_shortfall || c.tower_resolved != rad::TablePlacement::Ram ||
        c.embedding_resolved != rad::TablePlacement::Ram || p.tower_host_bytes <= 0 ||
        !g.meta.arch_id || std::string_view(g.meta.arch_id) != "deepseek41" ||
        g.encoder_name != "vision" || enc.modalities != RAD_MM_IMAGE || g.audio_encoder.modalities ||
        enc.patch_dim != 592 || enc.merge != 9 || enc.max_patches <= 0 ||
        enc.max_patches % enc.merge || enc.max_patches != g.ctx.max_enc_patches ||
        enc.n_embd <= 0 || enc.n_embd != g.meta.n_embd || enc.n_embd > INT64_MAX / 8 ||
        enc.max_patches / enc.merge > (INT64_MAX / 2) / enc.n_embd ||
        !enc.span_rows || !enc.out || enc.span_rows == enc.out || enc.n_aux || enc.one_grid ||
        enc.bidirectional || g.meta.n_layers <= 0 || g.meta.n_layers > INT32_MAX ||
        n < 2 || n > INT32_MAX || p.weight.size() != n || p.unit_of_weight.size() != n ||
        p.units.empty() || p.units.size() >= n || r.layouts.size() != 1 || r.source != &file)
        return false;
    image.encoder = {enc.max_patches, enc.n_embd, g.meta.n_layers};
    local = {index, r.device, &g, &p, {}};
    std::map<rad_weight, Slot> slots;
    std::vector<walk::TowerPart> parts;
    std::set<int> layers;
    std::set<std::string> names;
    std::vector<std::pair<Size, Size>> ranges;
    auto& cost = image.cost;
    for (std::size_t i = 0; i < p.units.size(); ++i) {
        const auto& u = p.units[i];
        const bool tower = mapped(u);
        if (tower && (u.weights.empty() || u.weights.size() != u.offset.size() ||
            u.layer < -1 || (u.layer >= 0 && u.layer < g.meta.n_layers) ||
            u.expert != -1 || u.access != RAD_ACCESS_PER_REQUEST ||
            (u.layer == -1 ? u.weights.size() != 1 : !layers.insert(u.layer).second) ||
            u.slab_class != -1 || u.slab_slot != -1 || u.slot_bytes || u.movable || u.copy ||
            u.host_forced || u.pinned || u.ram_held || u.file_relaid || u.draft_head)) return false;
        Size end = 0;
        bool direct = true;
        for (std::size_t j = 0; j < u.weights.size(); ++j) {
            const auto h = u.weights[j];
            if (!h || h >= n || mapped(p.weight[h]) != tower) return false;
            if (!tower) continue;
            const auto& w = g.weights[h];
            const auto& pl = p.weight[h];
            if (w.decl.group.layer != u.layer || w.decl.group.expert != -1 || w.decl.group.slot ||
                w.decl.access != u.access || w.align <= 0 || RAD_ALIGN_UNIT % w.align ||
                w.stored_bytes <= 0 || pl.unit != int(i) || p.unit_of_weight[h] != int(i) ||
                pl.slab_slot != -1 || pl.bytes != w.stored_bytes ||
                !rounded(end, w.align, end) || end != u.offset[j] || !add(end, pl.bytes) ||
                !names.insert(w.name).second || slots.contains(h)) return false;
            auto& s = slots[h];
            if (!part(r, file, h, published, parts, s) || !add(cost.stored, s.bytes) ||
                !add(cost.source, s.length) || !add(cost.runs, 1) || !add(cost.stages, s.staged))
                return false;
            direct &= !s.staged;
            ranges.emplace_back(s.first, s.length);
        }
        if (tower && (end != u.bytes || direct != u.file_direct)) return false;
    }
    if (cost.stored != p.tower_host_bytes ||
        p.totals.bytes[int(rad::Tier::Mapped)] < cost.stored) return false;
    for (rad_weight h = 1; h < n; ++h) {
        const auto& w = g.weights[h];
        if (mapped(p.weight[h]) != slots.contains(h) || slots.contains(w.alias_of) ||
            (w.name.starts_with("v.") && !slots.contains(h))) return false;
        if (!slots.contains(h) && w.decl.access == RAD_ACCESS_PER_REQUEST &&
            w.decl.group.expert < 0 && !rad::is_embedding_table(g, h)) return false;
    }
    std::sort(ranges.begin(), ranges.end());
    Size end = 0;
    for (auto [first, length] : ranges) {
        if (first < end || !add(first, length)) return false;
        end = first;
    }
    for (const auto& op : g.ops) {
        for (std::size_t i = 0; i < op.weights.size(); ++i) {
            const auto h = op.weights[i];
            if (h >= n) return false;
            if (!slots.contains(h)) continue;
            if ((op.op != "gemm_nt" && op.op != "gemm_nt_bias" && op.op != "rmsnorm" &&
                 op.op != "ds41_span_rows") || op.bands.empty() || op.optional_declined ||
                op.lora_declined || op.weight_opd.size() != op.weights.size() ||
                op.weight_opd[i] < 0 || op.weight_opd[i] >= rad::MAX_OPERANDS) return false;
            for (const auto& band : op.bands) {
                const auto* row = band.dom[RAD_DOMAIN_DEVICE].row;
                if (!row || !row->info || row->plugin.empty() || !row->info->op ||
                    row->info->domain != RAD_DOMAIN_DEVICE || op.op != row->info->op) return false;
                slots.at(h).readers.push_back({op.op, row->plugin, row->info, op.weight_opd[i], band.hi});
            }
        }
    }
    const auto& layout = r.layouts.front();
    if (layout.at.size() != parts.size() || layout.planes.size() != parts.size()) return false;
    std::sort(parts.begin(), parts.end(), [](const auto& a, const auto& b) {
        return a.description < b.description;
    });
    auto hash = rad::kFnv1a64Basis;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        const auto& part = parts[i];
        auto& s = slots.at(part.handle);
        if ((i && parts[i - 1].description == part.description) || s.readers.empty() ||
            !rounded(cost.allocation, RAD_ALIGN_UNIT, s.offset) ||
            layout.at[i].first != part.handle || layout.at[i].second != s.offset ||
            addr(layout.planes[i].first) != addr(file.base()) + Address(s.first) ||
            layout.planes[i].second != s.length) return false;
        hash = rad::fnv1a64(part.description, hash);
        cost.allocation = s.offset;
        if (!add(cost.allocation, s.bytes)) return false;
        local.handles.push_back(part.handle);
        image.slots.push_back(std::move(s));
    }
    image.id = rad::fmt("%016llx", (unsigned long long)hash);
    return layout.id == image.id && layout.bytes == cost.allocation &&
           rounded(cost.allocation, RAD_ALIGN_POOL, cost.pins);
}
} // namespace detail

// Receipts come from the guarded owner, never synthesized from log text,
// pointer equality, shared_ptr::use_count or an aggregate pin counter.
struct Allocation {
    Owner owner;
    std::uint64_t serial = 0; // unique allocation generation
    std::string id;
    std::uint64_t digest = 0;
    const rad::TowerEntry* entry = nullptr;
    std::uint8_t* base = nullptr;
    Size bytes = 0;
    bool operator==(const Allocation&) const = default;
};

struct Live {
    Allocation allocation;
    const rad::TowerHold& hold;
    int holders;
    bool exclusive, main_checked, ready; // actual entry under its lock
};

using Destinations = std::map<rad_weight, std::pair<std::uint8_t*, bool>>;
struct Binding {
    int index, device;
    std::uint64_t serial;
    const Destinations& destinations;
    const rad::ResidencyTable& residency;
    const void* device_base; // verified translation of entire allocation on this device
    std::span<void* const> translated; // raw, non-fallback translations in layout order
    bool accessible;
};

// One finalized delivery per slot, in the writer's layout order. Source and
// destination lengths differ for a widened norm or a padded patch.
struct Delivery {
    int index, device;
    std::uint64_t serial;
    rad_weight handle;
    Size first, input;
    const void* destination;
    Size stored;
    bool staged, complete;
};

struct Completion {
    int index, device;
    std::uint64_t serial;
    bool joined, fenced, readers_gone;
};

class Observation final {
    enum class Phase { Empty, Reserved, Checked, Filling, Published, Delivered, Ready, Bound, Drained, Retired, Failed };
    Phase phase_ = Phase::Empty;
    Owner owner_;
    const void* file_ = nullptr;
    Address base_ = 0;
    detail::Image image_;
    std::vector<detail::Local> ranks_;
    Allocation allocation_;
    std::weak_ptr<rad::TowerEntry> entry_;
    std::array<const rad::ResidencyTable*, 2> tables_{};
    std::vector<Address> publications_;

    // Poison first, including on allocation exceptions. A failed observation
    // has no clean rollback. Its caller must quarantine and arrange cleanup.
    bool enter(Phase expected) noexcept {
        const auto was = std::exchange(phase_, Phase::Failed);
        return was == expected;
    }

    template<class File>
    bool scan(std::span<const Rank> ranks, const File& file, bool initial, bool published) {
        if (ranks.empty() || !file.is_open() || !detail::range(detail::addr(file.base()), file.size()))
            return false;
        const auto& o = ranks.front().owner;
        const auto& h = file.header();
        if (!o.process || !o.engine || !o.attempt || !o.guard || !o.mapping || !o.mapping->ready() ||
            !o.stamp.valid() || o.stamp.bytes != file.size() || h.file_bytes != std::uint64_t(file.size()) ||
            !h.data_off || h.data_off % RAD_ALIGN_POOL ||
            !detail::walk::inside(h.data_off, h.data_bytes, 0, h.file_bytes) ||
            h.plane_count > h.file_bytes / sizeof(RadFilePlane) ||
            h.enc_count > h.file_bytes / sizeof(RadEncoding) ||
            o.ppc_rank < -1 || o.ppc_rank > 1 || ranks.size() != (o.ppc_rank == -1 ? 2u : 1u))
            return false;
        if (initial) {
            owner_ = o;
            file_ = &file;
            base_ = detail::addr(file.base());
        } else if (o != owner_ || file_ != &file || base_ != detail::addr(file.base()) ||
                   ranks.size() != ranks_.size()) return false;
        for (std::size_t i = 0; i < ranks.size(); ++i) {
            const auto& r = ranks[i];
            detail::Image image;
            detail::Local local;
            const int index = o.ppc_rank < 0 ? int(i) : o.ppc_rank;
            if (r.owner != o || (i && r.device == ranks[0].device) ||
                !detail::inspect(r, file, index, published, image, local)) return false;
            if (initial && !i) image_ = std::move(image);
            else if (image != image_) return false;
            if (initial) ranks_.push_back(std::move(local));
            else if (ranks_[i] != local) return false;
        }
        return true;
    }

    bool live(const Live& x, bool ready) const {
        const auto& h = x.hold;
        return x.allocation == allocation_ && x.holders == 1 && x.exclusive && x.main_checked &&
               owner_.mapping->ready() && x.ready == ready && h.fill != ready &&
               h.entry && h.entry.get() == allocation_.entry &&
               !entry_.owner_before(h.entry) && !h.entry.owner_before(entry_) &&
               h.base == allocation_.base && h.bytes == allocation_.bytes;
    }

    bool bindings(std::span<const Binding> views, bool again) {
        if (views.size() != ranks_.size()) return false;
        std::size_t k = 0;
        for (std::size_t i = 0; i < views.size(); ++i) {
            const auto& b = views[i];
            const auto& r = ranks_[i];
            const auto device = detail::addr(b.device_base);
            if (b.index != r.index || b.device != r.device || b.serial != allocation_.serial ||
                !b.accessible || !detail::range(device, allocation_.bytes) || device % RAD_ALIGN_UNIT ||
                b.destinations.size() != r.handles.size() || b.translated.size() != r.handles.size() ||
                (i && &views[0].residency == &b.residency)) return false;
            if (!again) tables_[i] = &b.residency;
            else if (tables_[i] != &b.residency) return false;
            for (std::size_t j = 0; j < r.handles.size(); ++j, ++k) {
                const auto h = r.handles[j];
                const auto& w = r.program->weights[h];
                const auto off = Address(image_.slots[j].offset);
                const auto it = b.destinations.find(h);
                const auto* slot = b.residency.lookup(h);
                if (it == b.destinations.end() || it->second.second != (i == 0) ||
                    detail::addr(it->second.first) != detail::addr(allocation_.base) + off ||
                    w.host_ptr != it->second.first || w.ptr != b.translated[j] ||
                    detail::addr(w.ptr) != device + off || !slot || slot->ptr != w.ptr ||
                    slot->ready || slot->generation != 2) return false; // init null, then publish once
                const auto record = detail::addr(w.ptr);
                if (!again) publications_.push_back(record);
                else if (k >= publications_.size() || publications_[k] != record) return false;
            }
        }
        return publications_.size() == k;
    }

public:
    Observation() = default;
    Observation(const Observation&) = delete;
    Observation& operator=(const Observation&) = delete;

    // Exactly one local allowance. No job-wide deduplication, even for equal ids.
    template<class File>
    [[nodiscard]] const Cost* reserve(std::span<const Rank> ranks, const File& file,
                                      Size tower_pin, bool guarded_exclusive,
                                      bool (*unheld)(const std::string&)) {
        if (!enter(Phase::Empty) || !guarded_exclusive || !unheld ||
            !scan(ranks, file, true, false) || image_.cost.pins != tower_pin || !unheld(image_.id))
            return nullptr;
        phase_ = Phase::Reserved;
        return &image_.cost;
    }

    // Recheck actual load layouts BEFORE hold_towers collapses equal ids.
    template<class File>
    [[nodiscard]] bool before_fill(std::span<const Rank> ranks, const File& file,
                                   bool guarded_exclusive, bool (*unheld)(const std::string&)) {
        if (!enter(Phase::Reserved) || !guarded_exclusive || !unheld ||
            !scan(ranks, file, false, false) || !unheld(image_.id)) return false;
        phase_ = Phase::Checked;
        return true;
    }

    template<class File>
    [[nodiscard]] bool acquired(std::span<const Rank> ranks, const File& file, const Live& x,
                                std::optional<std::uint64_t> joined_digest, Size mapped_delta) {
        if (!enter(Phase::Checked) || !joined_digest || !scan(ranks, file, false, false)) return false;
        const auto& a = x.allocation;
        if (a.owner != owner_ || !a.serial || a.id != image_.id || a.digest != *joined_digest ||
            !a.entry || a.bytes != image_.cost.allocation || mapped_delta != a.bytes ||
            !detail::range(detail::addr(a.base), a.bytes) || detail::addr(a.base) % RAD_ALIGN_UNIT ||
            !(detail::addr(a.base) + Address(a.bytes) <= base_ ||
              base_ + Address(file.size()) <= detail::addr(a.base))) return false;
        allocation_ = a;
        entry_ = x.hold.entry;
        if (!live(x, false)) return false;
        phase_ = Phase::Filling;
        return true;
    }

    // All per-slot writes to the tables have happened. No read permission.
    template<class File>
    [[nodiscard]] bool published(std::span<const Rank> ranks, const File& file, const Live& x,
                                 std::span<const Binding> views) {
        if (!enter(Phase::Filling) || !live(x, false) || !scan(ranks, file, false, true) ||
            !bindings(views, false)) return false;
        phase_ = Phase::Published;
        return true;
    }

    [[nodiscard]] bool delivered(const Live& x, std::span<const Delivery> writes,
                                 bool sweep_ok, bool workers_joined, bool fills_joined) {
        if (!enter(Phase::Published) || !sweep_ok || !workers_joined || !fills_joined ||
            !live(x, false) || writes.size() != image_.slots.size()) return false;
        const auto& writer = ranks_.front();
        for (std::size_t i = 0; i < writes.size(); ++i) {
            const auto& w = writes[i];
            const auto& s = image_.slots[i];
            if (w.index != writer.index || w.device != writer.device || w.serial != allocation_.serial ||
                w.handle != writer.handles[i] || w.first != s.first || w.input != s.length ||
                detail::addr(w.destination) != detail::addr(allocation_.base) + Address(s.offset) ||
                w.stored != s.bytes || w.staged != s.staged || !w.complete) return false;
        }
        phase_ = Phase::Delivered;
        return true;
    }

    [[nodiscard]] bool ready(const Live& x) {
        if (!enter(Phase::Delivered) || !live(x, true)) return false;
        phase_ = Phase::Ready;
        return true;
    }

    template<class File>
    [[nodiscard]] bool bound(std::span<const Rank> ranks, const File& file, const Live& x,
                             std::span<const Binding> views) {
        if (!enter(Phase::Ready) || !live(x, true) || !scan(ranks, file, false, true) ||
            !bindings(views, true)) return false;
        phase_ = Phase::Bound;
        return true;
    }

    [[nodiscard]] bool drained(const Live& x, bool sealed, std::span<const Completion> done) {
        if (!enter(Phase::Bound) || !sealed || !live(x, true) || done.size() != ranks_.size())
            return false;
        for (std::size_t i = 0; i < done.size(); ++i) {
            const auto& d = done[i];
            if (d.index != ranks_[i].index || d.device != ranks_[i].device ||
                d.serial != allocation_.serial || !d.joined || !d.fenced || !d.readers_gone)
                return false;
        }
        phase_ = Phase::Drained;
        return true;
    }

    [[nodiscard]] bool retired(const Allocation& freed, const rad::TowerHold& after,
                               bool final_drop, bool free_ok, Size released) {
        if (!enter(Phase::Drained) || freed != allocation_ || !final_drop || !free_ok ||
            released != allocation_.bytes || after.entry || after.base || after.bytes || after.fill ||
            !entry_.expired()) return false;
        phase_ = Phase::Retired;
        return true;
    }
};
} // namespace brl::brt::rank_tower
