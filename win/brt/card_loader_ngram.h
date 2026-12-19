/* Private cold TP1 observation of reads through the main Windows file view.
 * No mapping, payload, kernel call, residency prediction or admission. */
#pragma once

#include "brt/card_loader_scratch.h"
#include "format/table_warm.h"
#include "runtime/rowprefetch.h"

#include <algorithm>
#include <string_view>
#include <utility>
#include <vector>

namespace brl::brt::card_loader {

// The owner checked the resolved disk policy and excluded redirects,
// shared copies and warm overrides. The warm decision is still in the future.
struct DiskProof {
    bool warm;
    unsigned hardware_threads;
    Size headroom;
};

enum class NgramState { Unsupported, Absent, Disk };

// Stable, numeric private diagnostics. These never replace the walk verdict.
enum class DiskSite : unsigned {
    None = 0, Placement = 1, Buffers = 2, Declaration = 3, Range = 4, Band = 5,
    Host = 6, Fetcher = 7, BandM = 8, Dimensions = 9, Arity = 10, Reader = 11,
    Unit = 12, Published = 13, Shard = 14, Direct = 15, Entry = 16, Source = 17,
    Encoding = 18, Stored = 19, Logical = 20, Operand = 21, AvxFormat = 22,
    Totals = 23, Charges = 24
};

struct NgramGeometry {
    struct View { rad_weight handle; int plane; Size offset, bytes; };
    using Range = std::pair<Size, Size>;  // file offset, length
    std::vector<View> views;              // one per weight, not per gather
    std::vector<Range> ranges;            // merged warm input, no gaps
    Size file_bytes = 0, mapping_pages = 0;  // existing main view and rounded address span
    Size mapped = 0, page_cover = 0;      // selected bytes and union of touched 4 KiB pages
    Size planner_bytes = 0;               // weight_footprint rounds each model unit
    Size keep_records = 0;                // retained RadFile::keep_ element bytes
    Size warm_records = 0;                // transient input, copy and merge element bytes
    Size warm_buffers = 0;                // peak concurrent pageable requests, rounded separately
    Size warm_threshold = 0;              // conditional Available check, never a reservation
    int warm_readers = 0;                 // maximum simultaneous readers
    // Ctx::init reserves this even when the kernel owns row prefetch.
    Size context_runs = 0;
    bool windows_avx = false;  // geometry only, excludes runtime prefetch and read-ahead
};

namespace walk_detail {

inline bool ngram_reader(const rad::OpInfo& op) {
    return op.op == "embed_lookup_q" || op.op == "embed_lookup_planes";
}

// fetches_rows suppresses core prefetch. Windows libavx still consumes the
// published mapping (avx_ngram.cpp, row_gather). This identifies the row
// in the owner's verified plugin set, never authenticates a plugin or prices
// its separate issue-time buffers and read-ahead thread.
inline bool mapped_avx(const rad::OpInfo& op, const rad::Resolved& host) {
#if defined(_WIN32)
    const auto& row = *host.row;
    const auto& k = *row.info;
    const auto* dtype = op.base.get_s("dtype");
    const auto* resolved = host.geom.get_s("dtype");
    return op.op == "embed_lookup_q" && op.weights.size() == 2 &&
           row.plugin == "libavx" && !row.reference && k.name &&
           std::string_view(k.name) == "avx_embed_lookup_q" &&
           k.family && std::string_view(k.family) == "vocab" &&
           k.init && k.launch && k.layout && !k.relayout && !k.scratch &&
           dtype && resolved && std::string_view(dtype) == "bf16" &&
           std::string_view(resolved) == dtype;
#else
    (void)op;
    (void)host;
    return false;
#endif
}

// Check every band and every hint, even when its handles were seen before.
inline DiskSite host_gather(const rad::OpInfo& op, bool geometry_only, bool& avx) {
    if (op.device_bufs) return DiskSite::Buffers;
    if (op.optional_declined || op.lora_declined || op.bands.empty() ||
        op.weights.size() != op.weight_opd.size()) return DiskSite::Declaration;
    if (op.ranged_key != "M" || op.range_lo != 1 || op.range_hi <= 0) return DiskSite::Range;
    Size previous = 0;
    for (const auto& band : op.bands) {
        const auto& host = band.dom[RAD_DOMAIN_HOST];
        if (band.hi <= previous || band.hi > op.range_hi) return DiskSite::Band;
        if (!host || !host.row->info || host.row->info->domain != RAD_DOMAIN_HOST ||
            !host.row->info->op || op.op != host.row->info->op) return DiskSite::Host;
        if (host.row->fetches_rows) {
            if (!geometry_only || !mapped_avx(op, host)) return DiskSite::Fetcher;
            avx = true;
        }
        long long m;
        if (!host.geom.get_i("M", &m) || m != band.hi) return DiskSite::BandM;
        for (std::string_view key : {"n_vocab", "n_embd", "group"}) {
            if (op.op == "embed_lookup_q" && key == "group") continue;
            long long declared, resolved;
            if (!op.base.get_i(key, &declared) || !host.geom.get_i(key, &resolved) ||
                declared != resolved) return DiskSite::Dimensions;
        }
        previous = band.hi;
    }
    return previous == op.range_hi ? DiskSite::None : DiskSite::Band;
}

// The supported builders declare all operands as views of one source.
// Require the actual schema positions, roles, type and complete row geometry.
// source() and stored() separately verify the file and identity layout.
inline bool gather_shape(const rad::OpInfo& op, const RadEncoding& enc, const RadFileEntry& e,
                         const rad::WeightInfo& w, std::size_t index) {
    long long rows, cols;
    if (!op.base.get_i("n_vocab", &rows) || !op.base.get_i("n_embd", &cols) ||
        e.rank != 2 || rows != e.shape[0] || cols != e.shape[1] ||
        enc.n_planes != int(op.weights.size()) ||
        op.weight_opd[index] != int(index + 1)) return false;
    const auto& d = w.decl;
    const auto matrix = [&](Size r, Size c, int access) {
        return d.rank == 2 && d.shape[0] == r && d.shape[1] == c && d.access == access;
    };
    if (!index && (!matrix(rows, cols, RAD_ACCESS_VOCAB) || w.sel[0] != 0)) return false;
    if (op.op == "embed_lookup_q" && enc.n_planes == 1)
        return rad_enc_is(&enc, "plain") && d.dtype == RAD_BF16;

    const auto* scale = rad_enc_plane(&enc, "scale");
    if (!rad_enc_is(&enc, "affine") || !scale || scale->kind != RAD_PLANE_TILED ||
        (index == 1 && w.sel[0] != rad_enc_find(&enc, "scale"))) return false;
    const auto codes = enc.plane[0].dtype;
    if (op.op == "embed_lookup_q") {
        if (enc.n_planes != 2 || codes != RAD_F8E4M3 || scale->block[1]) return false;
        if (!scale->block[0])
            return scale->dtype == RAD_BF16 && (!index || (d.rank == 1 && d.shape[0] == 1 &&
                                                          d.access == RAD_ACCESS_PER_TOKEN));
        return scale->block[0] == 1 && (scale->dtype == RAD_BF16 || scale->dtype == RAD_F32) &&
               (!index || matrix(rows, 1, RAD_ACCESS_VOCAB));
    }
    long long group;
    if (!op.base.get_i("group", &group) || group <= 0 || cols % group ||
        scale->block[0] != 1 || scale->block[1] != group ||
        (codes != RAD_I4 && codes != RAD_U4 && codes != RAD_I8 && codes != RAD_U8) ||
        (scale->dtype != RAD_BF16 && scale->dtype != RAD_F16 && scale->dtype != RAD_F32)) return false;
    if (index == 1) return matrix(rows, cols / group, RAD_ACCESS_VOCAB);
    if (!index) return true;
    const auto& table = enc.plane[w.sel[0]];
    return w.sel[0] == rad_enc_find(&enc, "table") && table.kind == RAD_PLANE_TABLE &&
           (codes == RAD_U4 || codes == RAD_U8) &&
           (d.dtype == RAD_BF16 || d.dtype == RAD_F16 || d.dtype == RAD_F32) &&
           matrix(table.extent[0], table.extent[1], RAD_ACCESS_PER_TOKEN) &&
           w.stored_bytes / (rad_dtype_bits(d.dtype) / 8) == (1LL << rad_dtype_bits(codes));
}

}  // namespace walk_detail
}  // namespace brl::brt::card_loader
