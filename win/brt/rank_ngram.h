/* Private Windows DS1214 threaded TP2 observation. Borrows both final
 * declarations and one guarded RadFile. No payload reads or admission. */
#pragma once

#include "brt/card_file.h"
#include "brt/card_loader_walk.h"
#include "runtime/residency.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace rad { class Ctx; }

namespace brl::brt::rank_ngram {

using Size = std::int64_t;
using Check = bool (*)(void*, int, Size) noexcept;

// Use RankEngine::main_file and the same receipt as open_checked. The
// registry owner independently identifies the trusted libref gather row.
struct Main {
    void* owner;
    Check check;
    const card_file::MainReceipt& receipt;
    const rad::KernelRow& reference;
};

struct Rank {
    int index, device;
    const rad::Program& program;
    const rad::Plan& plan;
    const rad::Config& config;
    const rad::ResidencyTable& residency;  // this mover, even before init
};

struct Plane {
    Size offset, bytes, rows, cols, pitch, alignment;
    std::uint32_t dtype;
    bool operator==(const Plane&) const = default;
};

struct Geometry {
    std::array<Plane, 3> planes{};  // codes, scale, table
    Size heads = 0, max_rows = 0;
    Size id_bytes_per_layer = 0, bf16_rows_bytes = 0;  // existing arena payloads
    std::array<std::vector<Size>, 2> bands;  // both Engram layers
    Size selected = 0, footprint = 0;        // per rank, raw and planner-rounded
    bool operator==(const Geometry&) const = default;
};

struct Cost {
    Size file_bytes = 0, mapping_span = 0;
    // Coverage is an address calculation. Physical residency remains unknown.
    Size logical_bytes = 0, unique_bytes = 0, union_page_bytes = 0;
    // Element storage only. No capacity, allocator, TLS count or cache credit.
    Size keep_bytes = 0, warm_work_bytes = 0, context_bytes = 0;
    Size hint_page_entries_per_issue = 0, tls_elements_bytes_per_thread = 0;
    bool operator==(const Cost&) const = default;
};

// One maximum step, not a service-lifetime I/O estimate. Page spans are
// requests, never a count of faults, physical disk traffic or resident RAM.
struct Budget {
    Size rows = 0, payload = 0, demand = 0;  // row data + codebook per issue
    Size core_hint = 0, ref_hint = 0, core_calls = 0, ref_calls = 0;
    Size issues = 0, file_window = 0;        // both ranks, both layers
    Size keep = 0, loading = 0;              // shared private bytes
    Size context = 0, tls = 0;               // private bytes per rank
    std::array<Size, 2> arena{};             // already pinned in price_rank
    std::array<Size, 2> kv_mib{};
    Size vocab = 0, headroom_mib = 0;
    std::array<std::array<Size, 3>, 2> offsets{};
    bool operator==(const Budget&) const = default;
};

namespace detail {
namespace walk = card_loader::walk_detail;
using walk::add;
using walk::product;
using walk::rounded;
inline constexpr Size page = card_loader::block;
inline constexpr std::string_view source = "per_layer_token_embd.weight";
inline constexpr std::array<std::string_view, 3> names{
    source, "per_layer_token_embd.scale", "per_layer_token_embd.table"};
// Same candidate as ppc_identity_win32.h. An extent and leaf are filters,
// never substitutes for the live Main check.
inline constexpr Size model_bytes = 270517260288LL;
inline constexpr std::string_view model = "deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad";

// The 1214 directory stores codes, table, scale. The gather consumes
// codes, scale, table. Keep every retained handle indexed by operand.
inline constexpr std::array<int, 3> file_plane{0, 2, 1};

struct Binding {
    const rad::Program* program = nullptr;
    const rad::Plan* plan = nullptr;
    const rad::Config* config = nullptr;
    const rad::ResidencyTable* residency = nullptr;
    int device = -1;
    std::array<rad_weight, 3> handles{};
    std::array<int, 3> units{};
    std::array<int, 2> ops{};
    Size other_mapped = 0;
    bool operator==(const Binding&) const = default;
};

inline bool policy(const Rank& r, int index, std::string_view path) {
    const auto& c = r.config;
    const auto& p = r.plan;
    const auto& prog = r.program;
    const auto& ctx = prog.ctx;
    return r.index == index && r.device >= 0 && r.device != INT32_MAX &&
           ctx.rank == index && p.rank == index &&
           c.tp == 2 && p.world_size == 2 && ctx.world_size == 2 && !ctx.shape_probe &&
           !c.process_per_card && c.ppc_rank == -1 && c.deterministic && !p.dynamic &&
           p.strategy == rad::Strategy::ExpertTiered && c.placement == "expert_tiered" &&
           c.weights_disk_tier && ctx.expert_file_tier == 1 && p.prefetch.empty() &&
           p.fits() && !p.vram_shortfall && !p.ngram_copy_card && !p.ngram_copy_bytes &&
           c.ngram_placement == rad::TablePlacement::Disk &&
           c.ngram_resolved == rad::TablePlacement::Disk && !c.ngram_warm &&
           c.ngram_disk_dir.empty() && c.ngram_share_dir.empty() && c.weight_sidecar.empty() &&
           c.draft_model.empty() && !c.n_spec && !ctx.max_spec && !c.weight_prefetch &&
           ctx.weight_prefetch_off == 1 && c.row_prefetch && c.max_tok == 512 &&
           ctx.max_tok == c.max_tok && c.model == path && prog.meta.arch_id &&
           std::string_view(prog.meta.arch_id) == "deepseek41" &&
           c.kernel_hierarchy.size() == 2 && c.kernel_hierarchy[0] == "libr4d" &&
           c.kernel_hierarchy[1] == "libref" && prog.weights.size() <= INT32_MAX &&
           prog.ops.size() <= INT32_MAX && p.weight.size() == prog.weights.size() &&
           p.unit_of_weight.size() == p.weight.size() && p.units.size() < p.weight.size();
}

inline bool bf16(const rad::Geometry& g) {
    const char* dtype = g.get_s("dtype");
    long long off;
    return dtype && std::string_view(dtype) == "bf16" &&
           (!g.has("vocab_offset") || (g.get_i("vocab_offset", &off) && !off));
}

// DS declares ngram_ids immediately before each lookup. Derive the
// issue ceiling from the producer and require both complete M ranges.
inline bool readers(const Rank& r, const rad::KernelRow& row, Binding& b, Geometry& g) {
    const auto& prog = r.program;
    std::size_t count = 0;
    for (std::size_t i = 0; i < prog.ops.size(); ++i) {
        const auto& op = prog.ops[i];
        if (op.op == "ngram_ids" &&
            (i + 1 == prog.ops.size() || prog.ops[i + 1].op != "embed_lookup_planes")) return false;
        if (!walk::ngram_reader(op)) continue;
        bool avx = false;
        if (i < 2 || count == g.bands.size() || op.index != int(i) ||
            op.op != "embed_lookup_planes" || op.weights.size() != 3 ||
            walk::host_gather(op, false, avx) != card_loader::DiskSite::None ||
            !bf16(op.base) || !op.schema || !op.schema->op || op.op != op.schema->op ||
            !op.schema->operands || op.schema->n_operands != 5) return false;
        const auto* operands = op.schema->operands;
        if (operands[0].role != RAD_OPD_IN || operands[4].role != RAD_OPD_OUT) return false;
        for (int k = 1; k <= 3; ++k)
            if (operands[k].role != RAD_OPD_WEIGHT) return false;
        const auto& ids = prog.ops[i - 1];
        long long heads;
        if (ids.op != "ngram_ids" || ids.index != int(i - 1) || ids.optional_declined ||
            ids.lora_declined || ids.ranged_key != "M" || ids.range_lo != 1 ||
            ids.range_hi != prog.ctx.max_tok || !ids.base.get_i("heads", &heads) || heads <= 0 ||
            (count && heads != g.heads) || !product(ids.range_hi, heads, g.max_rows) ||
            g.max_rows > INT32_MAX || g.max_rows != op.range_hi) return false;
        g.heads = heads;
        for (const auto& band : op.bands) {
            const auto& host = band.dom[RAD_DOMAIN_HOST];
            if (host.row != &row || host.scratch_bytes || host.ranged_div > 1 ||
                host.ranged_div < 0 || !bf16(host.geom)) return false;
            g.bands[count].push_back(band.hi);
        }
        for (std::size_t k = 0; k < 3; ++k) {
            const auto h = op.weights[k];
            if (!h || h >= prog.weights.size() || (count && b.handles[k] != h)) return false;
            b.handles[k] = h;
        }
        b.ops[count++] = op.index;
    }
    return count == g.bands.size();
}

// A cold mover has no slots. init republishes a null mapped unit once,
// then publish_mapped settles it once. No fallback to a tensor template.
inline bool publication(const Rank& r, rad_weight h, const Plane& d,
                        std::uintptr_t base, bool published) {
    const auto& w = r.program.weights[h];
    const auto* slot = r.residency.lookup(h);
    for (int k = 1; k < RAD_ENC_MAX_PLANES; ++k)
        if (w.file_plane_offset[k] || w.file_plane_bytes[k]) return false;
    if (!published)
        return !slot && !w.ptr && !w.host_ptr && !w.file_offset &&
               !w.file_plane_offset[0] && !w.file_plane_bytes[0] &&
               w.tier == rad::Tier::VRAM && w.site == rad::Site::Device && w.slab_slot == -1;
    return w.tier == rad::Tier::Mapped && w.site == rad::Site::Host && w.slab_slot == -1 &&
           w.file_offset == std::uint64_t(d.offset) && w.file_plane_offset[0] == w.file_offset &&
           w.file_plane_bytes[0] == d.bytes && w.host_ptr == w.ptr &&
           reinterpret_cast<std::uintptr_t>(w.ptr) == base + std::uintptr_t(d.offset) &&
           slot && slot->ptr == w.ptr && !slot->ready && slot->generation == 2;
}

template<class File>
bool plane(const Rank& r, const File& file, const RadFileEntry& e, std::size_t k,
           Binding& b, Plane& out, std::uintptr_t base, bool published) {
    const auto h = b.handles[k];
    const auto& prog = r.program;
    const auto& w = prog.weights[h];
    const auto& pl = r.plan.weight[h];
    if (w.name != names[k] || w.source != source || w.alias_of || w.alias_byte_off ||
        w.alias_row_off || w.decl.optional || w.decl.group.layer != -1 ||
        w.decl.group.expert != -1 || w.decl.group.slot || w.decl.shard != RAD_SHARD_NONE ||
        w.decl.n_row_parts || w.shard_lo || w.shard_hi || w.n_part_spans || w.n_sel != 1 || w.sel[0] != file_plane[k] ||
        !rad::weight_file_direct(w, prog.ctx.world_size) || w.align <= 0 || page % w.align ||
        w.first_use_op != b.ops.front() || w.last_use_op != b.ops.back() ||
        !rad::is_ngram_table(prog, h) || pl.unit < 0 || std::size_t(pl.unit) >= r.plan.units.size() ||
        pl.unit != r.plan.unit_of_weight[h] || pl.tier != rad::Tier::Mapped ||
        pl.site != rad::Site::Host || pl.slab_slot != -1 || pl.bytes != w.stored_bytes) return false;
    const auto& u = r.plan.units[pl.unit];
    if (u.layer != -1 || u.expert != -1 || u.access != w.decl.access || u.tier != pl.tier ||
        u.site != pl.site || u.weights.size() != 1 || u.weights[0] != h ||
        u.offset.size() != 1 || u.offset[0] || u.bytes != pl.bytes || !u.file_direct ||
        u.file_relaid || u.slab_class != -1 || u.slab_slot != -1 || u.slot_bytes || u.movable ||
        u.copy || u.ram_held || u.pinned || u.host_forced || u.draft_head ||
        u.first_use_op != w.first_use_op || u.last_use_op != w.last_use_op) return false;
    b.units[k] = pl.unit;
    walk::Shape decl;
    walk::Plane selected[RAD_ENC_MAX_PLANES]{};
    Size logical;
    if (!walk::shape(w.decl.rank, w.decl.shape, decl) ||
        walk::source(file, e, w, decl, selected) != card_loader::WalkStatus::Ok ||
        !walk::stored(prog, h, decl) || !walk::bytes(w.decl.dtype, decl.count, logical) ||
        logical != w.logical_bytes || logical != w.stored_bytes) return false;
    for (int i : b.ops) {
        const auto& op = prog.ops[i];
        if (k < 2) {
            if (!walk::gather_shape(op, w.enc, e, w, k)) return false;
        } else {
            // Both preceding operands already checked this gather's dimensions
            // and group. The signed lookup table is private to this exact
            // encoding. TP1's floating codebook policy remains unchanged.
            if (op.weight_opd[k] != 3 || w.decl.access != RAD_ACCESS_PER_TOKEN ||
                w.decl.rank != 2 || w.decl.shape[0] != 1 || w.decl.shape[1] != 16 ||
                w.decl.dtype != RAD_I8 || w.stored_bytes != 16) return false;
        }
    }

    const auto& d = selected[0];
    rad::PlaneShare shares[RAD_ENC_MAX_PLANES];
    // source() checks file-plane subalignment. w.align is the pool alignment.
    if (d.length != w.stored_bytes ||
        rad::weight_share(w, w.enc, e.rank, e.shape, prog.ctx.world_size, r.index,
                          shares, nullptr) != RAD_OK) return false;
    const auto& s = shares[0];
    if (s.rects.size() != 1 || s.rects[0].row0 || s.rects[0].byte0 ||
        s.rects[0].rows != d.rows || s.rects[0].bytes != d.row ||
        s.rows != d.rows || s.cols != d.cols || s.row_bytes != d.row) return false;
    out = {d.start, d.length, d.rows, d.cols, d.row, w.align, s.dtype};
    return publication(r, h, out, base, published);
}

// Cross-check membership in both directions. Other mapped bytes belong
// to a separate owner and must reconcile before subtracting them.
inline bool membership(const Rank& r, Binding& b, const Geometry& g) {
    const auto& p = r.plan;
    const auto& weights = r.program.weights;
    const auto ours = [&](rad_weight h) {
        return std::find(b.handles.begin(), b.handles.end(), h) != b.handles.end();
    };
    for (std::size_t i = 0; i < p.units.size(); ++i) {
        const auto& u = p.units[i];
        if (u.weights.empty()) return false;
        for (auto h : u.weights) {
            if (!h || h >= weights.size() || p.weight[h].unit != int(i) ||
                (u.tier == rad::Tier::Mapped) != (p.weight[h].tier == rad::Tier::Mapped) ||
                (u.tier == rad::Tier::Mapped && u.site != p.weight[h].site)) return false;
        }
    }
    for (rad_weight h = 1; h < weights.size(); ++h) {
        const auto& w = weights[h];
        const auto& pl = p.weight[h];
        if (ours(h)) continue;
        if (w.source == source || (w.alias_of && (w.alias_of >= h || ours(w.alias_of))) ||
            std::find(b.units.begin(), b.units.end(), pl.unit) != b.units.end() ||
            std::find(b.units.begin(), b.units.end(), p.unit_of_weight[h]) != b.units.end())
            return false;
        if (pl.tier != rad::Tier::Mapped) continue;
        if (pl.site != rad::Site::DeviceZeroCopy || pl.unit < 0 ||
            std::size_t(pl.unit) >= p.units.size() || pl.unit != p.unit_of_weight[h] ||
            p.units[pl.unit].tier != pl.tier || p.units[pl.unit].site != pl.site ||
            p.units[pl.unit].access != RAD_ACCESS_PER_REQUEST ||
            pl.bytes != (w.alias_of ? 0 : w.stored_bytes) || !add(b.other_mapped, pl.bytes))
            return false;
        const auto& members = p.units[pl.unit].weights;
        const auto base = w.alias_of ? w.alias_of : h;
        if (p.weight[base].unit != pl.unit || weights[base].alias_of ||
            weights[base].stored_bytes <= 0 || std::count(members.begin(), members.end(), base) != 1)
            return false;
    }
    Size total = g.selected;
    return b.other_mapped == p.tower_host_bytes && add(total, b.other_mapped) &&
           total == p.totals.bytes[int(rad::Tier::Mapped)];
}

// Require the joined scalar U4 codebook layout. Reconstruct the canonical
// descriptor so transforms, extra roles and alternate plane orders fail.
template<class File>
bool directory(const File& file, const RadFileEntry& e) {
    const auto& h = file.header();
    if (e.rank != 2 || e.layer != -1 || e.expert != -1 || e.slot || e.n_planes != 3 ||
        e.shape[0] <= 16 || e.shape[0] > INT32_MAX || e.shape[1] <= 0 ||
        e.shape[1] > INT32_MAX || e.shape[1] % 32 || e.enc >= h.enc_count ||
        !walk::inside(e.plane_first, 3, 0, h.plane_count) ||
        !walk::inside(e.offset, e.bytes, h.data_off, h.data_bytes)) return false;
    const auto& enc = file.encoding(e);
    RadEncoding canonical{};
    rad_enc_copy_str(canonical.scheme, "affine");
    rad_enc_add_plane(&canonical, "codes", RAD_U4, 1, 1);
    rad_enc_add_table(&canonical, "table", RAD_I8, 1, 16);
    rad_enc_add_plane(&canonical, "scale", RAD_F16, 1, 32);
    if (!rad_enc_equal(&enc, &canonical) || !rad_enc_valid(&enc)) return false;
    // A second entry may not lend overlapping bytes under another name.
    bool found = false;
    for (Size i = 0; i < file.entry_count(); ++i) {
        const auto& other = file.entry(i);
        if (&other == &e) {
            if (found) return false;
            found = true;
        } else if (!walk::inside(other.offset, other.bytes, h.data_off, h.data_bytes) ||
                   (other.offset < e.offset + e.bytes && e.offset < other.offset + other.bytes))
            return false;
    }
    return found;
}

inline bool cost(const Geometry& g, const Binding& first, Size bytes, Cost& out) {
    // Only after full equality. Feed one canonical trio to the existing
    // union walk. Both ranks still append every warm input, even warm-off.
    card_loader::NgramGeometry views;
    views.file_bytes = bytes;
    views.mapped = g.selected;
    for (int k = 0; k < 3; ++k) {
        const auto& d = g.planes[k];
        views.views.push_back({first.handles[k], file_plane[k], d.offset, d.bytes});
    }
    if (walk::disk_charges({false, 0, 0}, views) != card_loader::WalkStatus::Ok) return false;
    out.file_bytes = bytes;
    out.mapping_span = views.mapping_pages;
    out.unique_bytes = g.selected;
    out.union_page_bytes = views.page_cover;
    out.keep_bytes = views.keep_records;
    if (!product(2, g.selected, out.logical_bytes) ||
        !product(2, views.warm_records, out.warm_work_bytes) ||
        !product(2, views.context_runs, out.context_bytes)) return false;

    // Windows libref may hint both row planes. Bound pre-merge elements
    // even with an unaligned first byte. The codebook is read separately.
    static_assert(sizeof(std::uintptr_t) == 8 && sizeof(rad::PageRun) == 16);
    Size per_row = 0;
    for (int k = 0; k < 2; ++k) {
        Size span = g.planes[k].pitch;
        if (!add(span, page - 1) || !rounded(span, page, span) || !add(per_row, span / page))
            return false;
    }
    return product(per_row, g.max_rows, out.hint_page_entries_per_issue) &&
           product(out.hint_page_entries_per_issue, 8 + 16, out.tls_elements_bytes_per_thread);
}

// Count every vector allocation in its lifetime, including old capacity
// during growth. No assumption that clear(), resize() or free returns RAM.
// Each allocation has its own page cover, including an unaligned start.
// On Windows the release x64 MSVC STL can add 32-1 + sizeof(void*) bytes
// for its manual alignment of large allocations. Other heap bookkeeping
// remains in the existing host allowance. Unknown Windows STL fails closed.
inline bool allocation(Size count, Size width, Size& total) {
    Size bytes;
    if (count <= 0 || width <= 0 || !product(count, width, bytes)) return false;
#if defined(_WIN32)
#if !defined(_MSVC_STL_VERSION) || _ITERATOR_DEBUG_LEVEL != 0
    return false;
#else
    if (bytes >= 4096 && !add(bytes, 31 + sizeof(void*))) return false;
#endif
#endif
    return add(bytes, page - 1) && rounded(bytes, page, bytes) && add(total, bytes);
}

// Single-element push_back only. No reserve or range inserts in the
// pinned libref, keep_, warm input or complement output paths.
inline bool appended(Size count, Size width, Size& total) {
    if (count <= 0) return false;
    Size capacity = 0;
    while (capacity < count) {
#if defined(_MSVC_STL_VERSION)
        const Size growth = capacity / 2;
#elif defined(__GLIBCXX__) || defined(_LIBCPP_VERSION)
        const Size growth = capacity;  // portable host fixtures
#else
        const Size growth = -1;
        return false;
#endif
        if (!add(capacity, (std::max)(Size{1}, growth)) ||
            !allocation(capacity, width, total)) return false;
    }
    return true;
}

// Both PERSIST id buffers are written before either lookup. The BF16
// destination is reused across layers but cannot overlap either id buffer.
// Validate against the actual host high-water mark on each final program.
inline bool arena(const Rank& rank, const Geometry& g, Budget& budget) {
    if (rank.index < 0 || rank.index >= 2) return false;
    const auto& prog = rank.program;
    const auto& buffers = prog.buffers;
    Size high = 0, cols;
    if (!product(g.heads, g.planes[0].cols, cols)) return false;
    std::array<const rad::BufferInfo*, 3> found{};
    std::size_t ids = 0;
    for (std::size_t i = 1; i < buffers.size(); ++i) {
        const auto& b = buffers[i];
        const auto& d = b.decl;
        if (d.domain != RAD_DOMAIN_HOST) continue;
        Size end = b.arena_offset;
        if (b.bytes <= 0 || !add(end, b.bytes)) return false;
        high = (std::max)(high, end);
        const bool rows = b.name == "engram_rows";
        if (!rows && !(b.name.starts_with("blk.") && b.name.ends_with(".engram_ids"))) continue;
        if (d.rank != 2 || d.shape[0] != rank.config.max_tok ||
            d.shape[1] != (rows ? cols : g.heads) ||
            d.dtype != (rows ? RAD_BF16 : RAD_I32) ||
            d.kind != (rows ? RAD_BUF_TRANSIENT : RAD_BUF_PERSIST) ||
            b.bytes != (rows ? g.bf16_rows_bytes : g.id_bytes_per_layer) ||
            b.first_def < 0 || b.last_use < b.first_def ||
            std::size_t(b.last_use) >= prog.ops.size()) return false;
        if (rows) {
            if (found[2]) return false;
            found[2] = &b;
        } else {
            if (ids == 2 || b.first_def || std::size_t(b.last_use) != prog.ops.size() - 1) return false;
            found[ids++] = &b;
        }
    }
    if (ids != 2 || !found[2] || found[0]->name == found[1]->name ||
        !rounded(high, page, budget.arena[rank.index])) return false;
    for (std::size_t i = 0; i < found.size(); ++i) {
        const auto& x = *found[i];
        budget.offsets[rank.index][i] = x.arena_offset;
        for (std::size_t j = 0; j < i; ++j) {
            const auto& y = *found[j];
            if (x.arena_offset < y.arena_offset + y.bytes &&
                y.arena_offset < x.arena_offset + x.bytes) return false;
        }
    }
    return true;
}
}  // namespace detail

// Retain this object within one guarded engine lifetime. Reobserve both
// ranks before publication and after both mover tables have been written.
class Pair {
    const void* file_ = nullptr;
    void* owner_ = nullptr;  // Main::check can latch a failed file identity on its owner.
    Check check_ = nullptr;
    const card_file::MainReceipt* receipt_ = nullptr;
    const rad::KernelRow* row_ = nullptr;
    const RadKernelInfo* info_ = nullptr;
    RadLaunchFn launch_ = nullptr;
    std::string kernel_, path_;
    std::uintptr_t base_ = 0;
    std::uint64_t plane_first_ = 0;
    std::uint32_t encoding_ = 0;
    std::array<detail::Binding, 2> ranks_{};
    Geometry geometry_;
    Cost cost_;
    Pair() = default;
    friend bool operator==(const Pair&, const Pair&) = default;

    template<class File>
    bool observe(const File& file, Main main, const Rank& a, const Rank& b, bool published) {
        using namespace detail;
        if (!main.owner || !main.check || !main.receipt.ready() || !file.is_open() ||
            !file.check_main(main.owner, main.check) || !file.path() ||
            !policy(a, 0, file.path()) || !policy(b, 1, file.path()) ||
            a.device == b.device || &a.residency == &b.residency) return false;
        path_ = file.path();
        const auto leaf = std::string_view(path_).substr(path_.find_last_of("/\\") + 1);
        if (leaf != model) return false;
        const Size bytes = file.size();
        const auto& h = file.header();
        base_ = reinterpret_cast<std::uintptr_t>(file.base());
        Size span;
        if (!base_ || base_ % page || bytes != model_bytes || !rounded(bytes, page, span) ||
            h.magic != RAD_MAGIC || h.version != RAD_FORMAT_VER ||
            std::uint64_t(span) > UINTPTR_MAX - base_ || h.file_bytes != std::uint64_t(bytes) ||
            !h.data_off || h.data_off % RAD_ALIGN_POOL ||
            !walk::inside(h.data_off, h.data_bytes, 0, h.file_bytes) ||
            h.dir_count > h.file_bytes / sizeof(RadFileEntry) ||
            file.entry_count() != Size(h.dir_count) || h.enc_count > h.file_bytes / sizeof(RadEncoding) ||
            h.plane_count > h.file_bytes / sizeof(RadFilePlane)) return false;
        const auto* arch = file.str(h.arch_id);
        if (!arch || std::string_view(arch) != "deepseek41") return false;
        const auto* e = file.find(source);
        if (!e || !file.str(e->name) || std::string_view(file.str(e->name)) != source ||
            !directory(file, *e)) return false;
        plane_first_ = e->plane_first;
        encoding_ = e->enc;
        owner_ = main.owner;
        check_ = main.check;
        receipt_ = &main.receipt;
        file_ = &file;
        row_ = &main.reference;
        info_ = row_->info;
        if (!info_ || !info_->name || !*info_->name || !info_->launch ||
            row_->plugin != "libref" || !row_->reference || row_->fetches_rows ||
            row_->collective || info_->relayout) return false;
        kernel_ = info_->name;
        launch_ = info_->launch;
        for (const Rank* r : {&a, &b}) {
            auto& binding = ranks_[r->index];
            binding.program = &r->program;
            binding.plan = &r->plan;
            binding.config = &r->config;
            binding.residency = &r->residency;
            binding.device = r->device;
            Geometry g;
            if (!readers(*r, *row_, binding, g)) return false;
            for (std::size_t k = 0; k < 3; ++k) {
                Size unit;
                if (!plane(*r, file, *e, k, binding, g.planes[k], base_, published) ||
                    !add(g.selected, g.planes[k].bytes) ||
                    !rounded(g.planes[k].bytes, page, unit) || !add(g.footprint, unit)) return false;
            }
            Size elements;
            if (!product(g.max_rows, 4, g.id_bytes_per_layer) ||
                !product(g.max_rows, g.planes[0].cols, elements) ||
                !product(elements, 2, g.bf16_rows_bytes) || !membership(*r, binding, g)) return false;
            if (!r->index) geometry_ = std::move(g);
            else if (geometry_ != g) return false;
        }
        return detail::cost(geometry_, ranks_[0], bytes, cost_) && main.receipt.ready() &&
               file.check_main(main.owner, main.check);
    }

public:
    template<class File>
    [[nodiscard]] static std::optional<Pair> plan(const File& file, Main main,
                                                 const Rank& a, const Rank& b) {
        Pair proof;
        if (!proof.observe(file, main, a, b, false)) return {};
        return proof;
    }

    template<class File>
    [[nodiscard]] bool unchanged(const File& file, Main main, const Rank& a, const Rank& b) const {
        Pair cold;
        return cold.observe(file, main, a, b, false) && cold == *this;
    }

    template<class File>
    [[nodiscard]] bool published(const File& file, Main main, const Rank& a, const Rank& b) const {
        Pair live;
        return live.observe(file, main, a, b, true) && live == *this;
    }

    // Ctx::bind_weights may fall back to device on a layout mismatch.
    // Check actual domains after both init calls, before any pass can run.
    template<class File, class Context>
    [[nodiscard]] bool bound(const File& file, Main main, const Rank& a, const Rank& b,
                             const Context& first, const Context& second) const {
        if (!published(file, main, a, b)) return false;
        for (int i = 0; i < 2; ++i) {
            const auto& ctx = i ? second : first;
            const auto& r = ranks_[i];
            if (ctx.rank() != i || ctx.world_size() != 2 || ctx.device() != r.device ||
                ctx.program() != r.program) return false;
#if defined(_WIN32)
            if constexpr (std::is_same_v<Context, rad::Ctx>) {
                Budget actual;
                if (!detail::arena(i ? b : a, geometry_, actual) ||
                    !ctx.mapped_inline_scratch(4096, actual.arena[i])) return false;
            }
#endif
            for (int op : r.ops)
                if (ctx.op_domain(rad_op(op)) != RAD_DOMAIN_HOST) return false;
        }
        return true;
    }

    // Called only on a freshly reobserved pair. The three table planes
    // must have the exact pitches used by both hint implementations.
    template<class File>
    [[nodiscard]] std::optional<Budget> budget(const File& file, Main main,
                                               const Rank& a, const Rank& b) const {
        using namespace detail;
        const auto reject = [](const char* why) -> std::optional<Budget> {
            RAD_ERR("W5 mapped reader: %s", why);
            return {};
        };
        if (!unchanged(file, main, a, b) || !file.mapped_keeps().empty() ||
            file.mapped_keeps().capacity() || info_->scratch || info_->init || info_->fini ||
            kernel_ != "ref_embed_lookup_planes") return reject("reader or mapping state");
        const auto& g = geometry_;
        for (const auto& p : g.planes)
            if (!file.mapped_read_only(main.receipt, p.offset, p.bytes)) return reject("plane protection");
        Budget out;
        out.rows = g.max_rows;
        out.kv_mib = {a.config.vram_kv_mib, b.config.vram_kv_mib};
        out.vocab = a.program.meta.n_vocab;
        out.headroom_mib = a.config.host_headroom_mib;
        if (out.vocab <= 0 || out.vocab != b.program.meta.n_vocab ||
            out.headroom_mib < 0 || out.headroom_mib != b.config.host_headroom_mib ||
            out.kv_mib[0] <= 0 || out.kv_mib[1] <= 0) return reject("rank limits");
        if (!arena(a, g, out) || !arena(b, g, out)) return reject("host arena geometry");
        for (const auto& binding : ranks_) {
            const auto& p = *binding.program;
            const auto& rows = p.buffers;
            for (const auto& buf : rows)
                if (buf.name == "engram_rows" && (buf.first_def > binding.ops.front() ||
                    buf.last_use < binding.ops.back())) return reject("gather liveness");
            for (int op : binding.ops)
                for (const auto& band : p.ops[op].bands)
                    if (band.dom[RAD_DOMAIN_HOST].instance) return reject("unexpected gather instance");
        }
        // The verified Windows pitches divide the page and each plane
        // starts on a pitch boundary. Even repeated IDs append one entry
        // per plane BEFORE deduplication. The old unaligned diagnostic in
        // Cost is deliberately looser. Never deduct a shared page or ID.
        const auto& book = g.planes[2];
        if (g.planes[0].pitch != 128 || g.planes[1].pitch != 16 ||
            book.bytes != 16 || book.offset % page > page - book.bytes) return reject("lookup pitch");
        for (int k = 0; k < 2; ++k) {
            const auto& p = g.planes[k];
            if (p.offset % p.pitch || page % p.pitch ||
                !add(out.payload, p.pitch)) return reject("plane alignment");
        }
        if (!product(out.payload, out.rows, out.payload) || !add(out.payload, book.bytes) ||
            !product(2, out.rows, out.core_calls) ||
            !product(out.core_calls, page, out.core_hint)) return reject("row or hint size");
        out.demand = out.core_hint;
        if (!add(out.demand, page)) return reject("file demand");
        // Include both sources even if the cached env switch disables
        // libref. Its single batched call happens before REF_PAR_FOR.
        out.ref_calls = 1;
        out.ref_hint = out.core_hint;
        out.issues = 2 * Size(g.bands.size());
        if (!add(out.file_window, out.demand) || !add(out.file_window, out.core_hint) ||
            !add(out.file_window, out.ref_hint) ||
            !product(out.file_window, out.issues, out.file_window)) return reject("file window");

        // RadFile::keep_cached deduplicates exactly three (offset,length)
        // pairs. drop_blob_cache copies them, reserves the same number,
        // then appends at most four gaps. warm-off still builds six
        // inputs, a by-value copy and a reserve(6) merge workspace.
        constexpr Size record = sizeof(std::pair<Size, Size>);
        static_assert(record == 16 && sizeof(std::size_t) == 8);
        if (!appended(3, record, out.keep) ||
            !allocation(3, record, out.loading) || !allocation(3, record, out.loading) ||
            !appended(4, record, out.loading) || !appended(6, record, out.loading) ||
            !allocation(6, record, out.loading) || !allocation(6, record, out.loading) ||
            !allocation(4096, sizeof(rad::PageRun), out.context) ||
            !appended(out.core_calls, sizeof(std::uintptr_t), out.tls) ||
            !appended(out.core_calls, 16, out.tls)) return reject("temporary vector capacity");
        if (!retained(file, main.receipt)) return reject("retained file identity");
        return out;
    }

    template<class File>
    [[nodiscard]] bool kept(const File& file) const {
        if (!receipt_ || !retained(file, *receipt_)) return false;
        const auto& ranges = file.mapped_keeps();
        if (ranges.size() != 3) return false;
        for (const auto& p : geometry_.planes)
            if (!file.mapped_read_only(*receipt_, p.offset, p.bytes) ||
                std::count(ranges.begin(), ranges.end(), std::make_pair(p.offset, p.bytes)) != 1)
                return false;
        return true;
    }

    const Cost& cost() const { return cost_; }
    const Geometry& geometry() const { return geometry_; }
    const auto& handles(std::size_t rank) const { return ranks_.at(rank).handles; }

    // The rank objects can already be gone. Touch only the original main
    // mapping and its owner until RadFile records a checked unmap and close.
    template<class File>
    [[nodiscard]] bool retained(const File& file, const card_file::MainReceipt& receipt) const {
        return file_ == &file && receipt_ == &receipt && receipt.ready() && file.is_open() &&
               file.size() == cost_.file_bytes && reinterpret_cast<std::uintptr_t>(file.base()) == base_ &&
               file.check_main(owner_, check_);
    }

    // After paired reobservation only. A tower needs its own proof, even
    // when its raw bytes reconcile in the more general observation.
    [[nodiscard]] bool sole_table_member(std::size_t rank, int unit, rad_weight h, Size bytes) const {
        if (rank >= ranks_.size()) return false;
        const auto& r = ranks_[rank];
        if (r.other_mapped) return false;
        for (std::size_t k = 0; k < r.handles.size(); ++k)
            if (r.handles[k] == h)
                return r.units[k] == unit && geometry_.planes[k].bytes == bytes;
        return false;
    }
};

// A pair borrows a single guarded mapping, even though the movers own
// independent slots. Destroy both readers before the unmap receipt. Never
// infer a successful bind from a partial or cancelled startup.
class Readers final {
    enum class State { Fresh, Cold, Published, Bound, Drained, Detached, Failed };
    State state_ = State::Fresh;
    const Pair* pair_ = nullptr;
    const card_file::MainReceipt* receipt_ = nullptr;
    bool fail() noexcept { state_ = State::Failed; return false; }
public:
    Readers() = default;
    Readers(const Readers&) = delete;
    Readers& operator=(const Readers&) = delete;
    bool active() const noexcept { return state_ != State::Fresh; }
    bool bound() const noexcept { return state_ == State::Bound; }

    template<class File>
    [[nodiscard]] bool begin(const Pair& pair, const File& file, Main main,
                             const Rank& a, const Rank& b) {
        if (active() || !pair.unchanged(file, main, a, b)) return fail();
        pair_ = &pair;
        receipt_ = &main.receipt;
        state_ = State::Cold;
        return true;
    }
    template<class File>
    [[nodiscard]] bool published(const File& file, Main main, const Rank& a, const Rank& b) {
        if (state_ != State::Cold || !pair_->published(file, main, a, b)) return fail();
        state_ = State::Published;
        return true;
    }
    template<class File, class Context>
    [[nodiscard]] bool bind(const File& file, Main main, const Rank& a, const Rank& b,
                            const Context& first, const Context& second) {
        if (state_ != State::Published || !pair_->bound(file, main, a, b, first, second))
            return fail();
        state_ = State::Bound;
        return true;
    }
    template<class File>
    [[nodiscard]] bool drain(const File& file, bool joined, bool served) noexcept {
        if (!joined || (state_ != State::Bound &&
            (served || (state_ != State::Cold && state_ != State::Published))) ||
            !pair_->retained(file, *receipt_)) return fail();
        state_ = State::Drained;
        return true;
    }
    template<class File>
    [[nodiscard]] bool detached(const File& file, bool empty) noexcept {
        if (state_ != State::Drained || !empty || !pair_->retained(file, *receipt_)) return fail();
        pair_ = nullptr;
        state_ = State::Detached;
        return true;
    }
    bool complete(const card_file::MainReceipt& receipt) const noexcept {
        return state_ == State::Detached && receipt_ == &receipt && receipt.complete();
    }
};

}  // namespace brl::brt::rank_ngram
