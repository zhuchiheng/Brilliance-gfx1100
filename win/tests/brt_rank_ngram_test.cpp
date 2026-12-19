/* C++20 CPU fixture for the private threaded observation. Directory
 * metadata and numeric addresses only. Neither maps nor reads a file. */
#include "rad_test.h"
#include "brt/rank_ngram.h"
#include "brt/rank_tiers.h"
#include "brt/rank_hold.h"
#include "format/radfile.h"
#include "runtime/ctx.h"

namespace {
namespace ng = brl::brt::rank_ngram;
namespace tiers = brl::brt::rank_tiers;
using ng::Size;
constexpr Size page = 4096, tokens = 512, heads = 24, rows = 768022850, cols = 256;
constexpr int mapped = int(rad::Tier::Mapped);

struct File {
    RadFileHeader hdr{};
    RadFileEntry e{};
    RadFilePlane pieces[3]{};
    RadEncoding enc{};
    RadFileEntry routed{};
    RadFilePlane payload{};
    RadEncoding plain = rad_enc_plain(RAD_BF16);
    std::uintptr_t address = 0x100000000ULL;
    bool open = true;
    int fd = 7;
    std::vector<std::pair<Size, Size>> kept;
    const auto& mapped_keeps() const { return kept; }
    Size bad_offset = -1;
    const brl::brt::card_file::MainReceipt* original = nullptr;
    bool mapped_read_only(const brl::brt::card_file::MainReceipt& receipt, Size offset, Size bytes) const {
        if (original != &receipt || bad_offset == offset) return false;
        for (const auto& p : pieces)
            if (offset == Size(p.offset) && bytes == Size(p.bytes)) return true;
        return false;
    }

    File() {
        // Measured 1214 metadata. No storage is allocated for the planes.
        rad_enc_copy_str(enc.scheme, "affine");
        rad_enc_add_plane(&enc, "codes", RAD_U4, 1, 1);
        rad_enc_add_table(&enc, "table", RAD_I8, 1, 16);
        rad_enc_add_plane(&enc, "scale", RAD_F16, 1, 32);
        hdr.arch_id = 1;
        e.name = 2;
        hdr.magic = RAD_MAGIC;
        hdr.version = RAD_FORMAT_VER;
        hdr.dir_count = hdr.enc_count = 1;
        hdr.plane_count = e.n_planes = 3;
        hdr.data_off = RAD_ALIGN_POOL;
        e.offset = 930799616;
        e.layer = e.expert = -1;
        e.rank = 2;
        e.shape[0] = rows;
        e.shape[1] = cols;
        pieces[0] = {e.offset, 98306924800ULL};
        pieces[1] = {99237724416ULL, 16};
        pieces[2] = {99237724672ULL, 12288365600ULL};
        e.bytes = 110595290656ULL;
        hdr.data_bytes = e.offset + e.bytes - hdr.data_off;
        hdr.file_bytes = 270517260288ULL;
    }
    void add_expert() {
        hdr.dir_count = hdr.enc_count = 2;
        hdr.plane_count = 4;
        routed.name = 3;
        routed.enc = 1;
        routed.plane_first = 3;
        routed.n_planes = 1;
        routed.rank = 2;
        routed.shape[0] = 512;
        routed.shape[1] = 1024;
        routed.offset = hdr.data_off;
        routed.bytes = rad::kMiB;
        payload = {routed.offset, routed.bytes};
    }
    bool is_open() const { return open; }
    const char* path() const { return "D:/fixture/deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad"; }
    const char* str(rad_stroff off) const {
        return off == 1 ? "deepseek41" : off == 2 ? "per_layer_token_embd.weight" :
               off == 3 ? "expert" : "";
    }
    const auto& header() const { return hdr; }
    Size size() const { return Size(hdr.file_bytes); }
    const void* base() const { return reinterpret_cast<const void*>(address); }
    bool check_main(void* owner, ng::Check check) const { return check(owner, fd, size()); }
    Size entry_count() const { return routed.bytes ? 2 : 1; }
    const auto& entry(Size i) const { return i ? routed : e; }
    const RadFileEntry* find(std::string_view name) const {
        if (name == "expert" && routed.bytes) return &routed;
        return name == "per_layer_token_embd.weight" ? &e : nullptr;
    }
    const auto& encoding(const RadFileEntry& item) const { return &item == &routed ? plain : enc; }
    const auto& plane(const RadFileEntry& item, int k) const {
        return &item == &routed ? payload : pieces[k];
    }
};

struct Slots final : rad::ResidencyTable {
    std::array<rad::WeightSlot, 4> slots{};
    std::vector<rad_weight> changed;
    bool initialized = false;
    const rad::WeightSlot* lookup(rad_weight h) const override {
        return initialized && h < slots.size() ? &slots[h] : nullptr;
    }
    std::uint64_t epoch() const override { return 1; }
    const std::vector<rad_weight>& changes() const override { return changed; }
    void clear_changes() override {}
};

constexpr RadOperandSpec operands[] = {
    {"ids", RAD_OPD_IN, 0}, {"codes", RAD_OPD_WEIGHT, 0}, {"scale", RAD_OPD_WEIGHT, 0},
    {"table", RAD_OPD_WEIGHT, 1}, {"rows", RAD_OPD_OUT, 0}};
constexpr RadOpSchema schema{"embed_lookup_planes", nullptr, 0, operands, 5, nullptr};

struct Local {
    rad::Program prog;
    rad::Plan p;
    rad::Config c;
    Slots table;
    int device = -1;

    void init(int rank, const File& f, const rad::KernelRow& row) {
        device = 3 + rank;
        p.rank = prog.ctx.rank = rank;
        p.world_size = prog.ctx.world_size = c.tp = 2;
        prog.meta.arch_id = "deepseek41";
        c.model = f.path();
        c.kernel_hierarchy = {"libr4d", "libref"};
        c.ngram_resolved = c.ngram_placement = rad::TablePlacement::Disk;
        c.n_spec = 0;
        p.strategy = rad::Strategy::ExpertTiered;
        c.placement = "expert_tiered";
        c.weights_disk_tier = true;
        prog.ctx.expert_file_tier = 1;
        c.max_tok = prog.ctx.max_tok = tokens;
        c.weight_prefetch = p.dynamic = false;
        c.row_prefetch = c.deterministic = true;
        prog.ctx.weight_prefetch_off = 1;
        prog.weights.resize(4);
        p.weight.resize(4);
        p.unit_of_weight.assign(4, -1);
        // Same source roles, different local handles and unit order.
        const std::vector<rad_weight> handles = rank ? std::vector<rad_weight>{3, 1, 2}
                                                   : std::vector<rad_weight>{1, 2, 3};
        p.units.resize(3);
        for (int k = 0; k < 3; ++k) {
            const auto h = handles[k];
            auto& w = prog.weights[h];
            auto& pl = p.weight[h];
            auto& u = p.units[h - 1];
            pl.unit = p.unit_of_weight[h] = int(h - 1);
            pl.site = u.site = rad::Site::Host;
            pl.tier = u.tier = rad::Tier::Mapped;
            u.weights = {h};
            u.offset = {0};
            w.source = "per_layer_token_embd.weight";
            w.name = k == 0 ? w.source : k == 1 ? "per_layer_token_embd.scale"
                                                : "per_layer_token_embd.table";
            w.enc = f.enc;
            w.enc_known = true;
            w.n_sel = 1;
            const int physical = rad_enc_find(&f.enc, operands[1 + k].name);
            REQUIRE(physical >= 0);
            w.sel[0] = physical;
            w.decl.group = {-1, -1, 0};
            u.access = w.decl.access = k == 2 ? RAD_ACCESS_PER_TOKEN : RAD_ACCESS_VOCAB;
            w.decl.dtype = w.stored_dtype = f.enc.plane[physical].dtype;
            w.decl.rank = w.stored_rank = 2;
            rad_enc_plane_dims(&f.enc.plane[physical], rows, cols, &w.sel_rows[0], &w.sel_cols[0]);
            w.decl.shape[0] = w.stored_shape[0] = w.sel_rows[0];
            w.decl.shape[1] = w.stored_shape[1] = w.sel_cols[0];
            w.logical_bytes = w.stored_bytes = u.bytes = pl.bytes = Size(f.pieces[physical].bytes);
            p.totals.bytes[mapped] += pl.bytes;
            u.first_use_op = w.first_use_op = 2;
            u.last_use_op = w.last_use_op = 4;
        }
        prog.ops.resize(5);
        for (int i : {2, 4}) {
            auto& ids = prog.ops[i - 1];
            ids.op = "ngram_ids";
            ids.index = i - 1;
            ids.ranged_key = "M";
            ids.range_lo = 1;
            ids.range_hi = tokens;
            ids.base.set_i("heads", heads);
            auto& op = prog.ops[i];
            op.index = i;
            op.schema = &schema;
            op.op = "embed_lookup_planes";
            op.weights = handles;
            op.weight_opd = {1, 2, 3};
            op.ranged_key = "M";
            op.range_lo = 1;
            op.range_hi = tokens * heads;
            op.base.set_i("n_vocab", rows);
            op.base.set_i("n_embd", cols);
            op.base.set_i("group", 32);
            op.base.set_s("dtype", "bf16");
            for (Size upper : {heads, tokens * heads}) {
                auto& band = op.bands.emplace_back();
                band.hi = upper;
                auto& host = band.dom[RAD_DOMAIN_HOST];
                host.row = &row;
                host.geom = op.base;
                host.geom.set_i("M", upper);
            }
        }
    }
    ng::Rank rank() const { return {p.rank, device, prog, p, c, table}; }
    void publish(const File& f) {
        table.initialized = true;
        for (auto h : prog.ops[2].weights) {
            auto& w = prog.weights[h];
            const auto& d = f.pieces[w.sel[0]];
            w.tier = rad::Tier::Mapped;
            w.site = rad::Site::Host;
            w.file_offset = w.file_plane_offset[0] = d.offset;
            w.file_plane_bytes[0] = Size(d.bytes);
            w.ptr = w.host_ptr = reinterpret_cast<void*>(f.address + d.offset);
            table.slots[h] = {w.ptr, nullptr, 2};
        }
    }
};

struct Fixture {
    File file;
    brl::brt::card_file::MainReceipt receipt;
    RadKernelInfo info{};
    rad::KernelRow row{};
    Local a, b;
    Fixture() {
        CHECK(receipt.begin());
        receipt.mapping(true, true);
        info.domain = RAD_DOMAIN_HOST;
        info.op = "embed_lookup_planes";
        info.name = "fixture_libref_gather";
        info.launch = [](const RadArgs*, RadStream) -> int {
            CHECK(false);
            return RAD_E_UNSUPPORTED;
        };
        row.plugin = "libref";
        row.reference = true;
        row.info = &info;
        a.init(0, file, row);
        b.init(1, file, row);
    }
    static bool check(void* owner, int fd, Size bytes) noexcept {
        return fd == 7 && bytes == static_cast<File*>(owner)->size();
    }
    ng::Main main() { return {&file, check, receipt, row}; }
    auto plan() { return ng::Pair::plan(file, main(), a.rank(), b.rank()); }
    bool published(const ng::Pair& pair) { return pair.published(file, main(), a.rank(), b.rank()); }
};

TEST(threaded_ngram_rejects_unopened_container_and_unbound_contexts) {
    Fixture f;
    const rad::RadFile closed;
    CHECK(!ng::Pair::plan(closed, f.main(), f.a.rank(), f.b.rank()));
    const auto pair = f.plan();
    REQUIRE(pair);
    f.a.publish(f.file);
    f.b.publish(f.file);
    REQUIRE(f.published(*pair));
    rad::Ctx first, second;
    CHECK(!pair->bound(closed, f.main(), f.a.rank(), f.b.rank(), first, second));
    CHECK(!pair->bound(f.file, f.main(), f.a.rank(), f.b.rank(), first, second));
}

TEST(threaded_ngram_two_readers_one_page_union) {
    Fixture f;
    const auto pair = f.plan();
    REQUIRE(pair);
    CHECK(pair->unchanged(f.file, f.main(), f.a.rank(), f.b.rank()));
    CHECK(pair->handles(0)[0] == 1 && pair->handles(1)[0] == 3);
    const auto& g = pair->geometry();
    CHECK(g.selected == 110595290416LL && g.footprint == 110595301376LL);
    CHECK(g.max_rows == 12288 && g.planes[0].pitch == 128 && g.planes[1].pitch == 16);
    CHECK(g.id_bytes_per_layer == 49152 && g.bf16_rows_bytes == 6291456);
    const auto& c = pair->cost();
    CHECK(c.logical_bytes == 221190580832LL && c.unique_bytes == 110595290416LL);
    CHECK(c.union_page_bytes == 110595293184LL && c.mapping_span == 270517260288LL);
    CHECK(c.file_bytes == f.file.size() && c.keep_bytes == 3 * 16);
    CHECK(c.warm_work_bytes == 6 * 3 * 16 && c.context_bytes == 2 * 4096 * 16);
    CHECK(c.hint_page_entries_per_issue == 4 * 12288 && c.tls_elements_bytes_per_thread == 49152 * 24);
    CHECK(!f.published(*pair));
    f.a.publish(f.file);
    CHECK(!f.published(*pair));
    f.b.publish(f.file);
    CHECK(f.published(*pair));
    CHECK(!f.plan());
}

TEST(threaded_ngram_1214_uses_role_order_and_signed_codebook) {
    Fixture f;
    const auto pair = f.plan();
    REQUIRE(pair);
    const auto& planes = pair->geometry().planes;
    CHECK(planes[0].offset == 930799616 && planes[0].dtype == RAD_U4);
    CHECK(planes[1].offset == 99237724672LL && planes[1].dtype == RAD_F16);
    CHECK(planes[2].offset == 99237724416LL && planes[2].dtype == RAD_I8);
    CHECK(planes[2].bytes == 16);
    auto& table = f.a.prog.weights[3];
    table.sel[0] = 2;
    CHECK(!f.plan());
    table.sel[0] = 1;
    REQUIRE(f.plan());
    f.file.enc.plane[1].dtype = RAD_U8;
    CHECK(!ng::detail::directory(f.file, f.file.e));
    f.file.enc.plane[1].dtype = RAD_I8;
    std::swap(f.file.enc.plane[1], f.file.enc.plane[2]);
    CHECK(!ng::detail::directory(f.file, f.file.e));
}

TEST(threaded_ngram_checks_the_bound_domains_and_retained_plan) {
    struct Context {
        const Local& local;
        int fallback = 0;
        int rank() const { return local.p.rank; }
        int world_size() const { return local.p.world_size; }
        int device() const { return local.device; }
        const auto* program() const { return &local.prog; }
        int op_domain(rad_op op) const { return int(op) == fallback ? RAD_DOMAIN_DEVICE : RAD_DOMAIN_HOST; }
    };
    Fixture f;
    const auto pair = f.plan();
    REQUIRE(pair);
    auto& b = f.b.prog.ops[4].bands.front();
    b.hi = 12;
    b.dom[RAD_DOMAIN_HOST].geom.set_i("M", 12);
    CHECK(!f.plan());  // each range is legal in isolation
    auto& a = f.a.prog.ops[4].bands.front();
    a.hi = 12;
    a.dom[RAD_DOMAIN_HOST].geom.set_i("M", 12);
    const auto revised = f.plan();
    REQUIRE(revised);
    CHECK(!pair->unchanged(f.file, f.main(), f.a.rank(), f.b.rank()));
    f.a.publish(f.file);
    f.b.publish(f.file);
    CHECK(!f.published(*pair));
    Context first{f.a}, second{f.b};
    auto bound = [&] {
        return revised->bound(f.file, f.main(), f.a.rank(), f.b.rank(), first, second);
    };
    CHECK(bound());
    second.fallback = 4;
    CHECK(!bound());
}

TEST(threaded_ngram_cold_pair_requires_the_independent_registry_row) {
    Fixture f;
    f.info.name = "ref_embed_lookup_planes";
    const auto pair = f.plan();
    REQUIRE(pair);
    // Even unanimous selection of a copy with identical metadata and
    // launch address fails against the independently supplied row.
    auto copy = f.row;
    for (auto* local : {&f.a, &f.b})
        for (auto& op : local->prog.ops)
            for (auto& band : op.bands) band.dom[RAD_DOMAIN_HOST].row = &copy;
    CHECK(!f.plan());
    const ng::Main substituted{&f.file, Fixture::check, f.receipt, copy};
    REQUIRE(ng::Pair::plan(f.file, substituted, f.a.rank(), f.b.rank()));
    CHECK(!pair->unchanged(f.file, substituted, f.a.rank(), f.b.rank()));
}

TEST(threaded_ngram_needs_one_guard_and_two_local_owners) {
    Fixture f;
    REQUIRE(f.plan());
    auto m = f.main();
    m.check = nullptr;
    CHECK(!ng::Pair::plan(f.file, m, f.a.rank(), f.b.rank()));
    CHECK(!ng::Pair::plan(f.file, f.main(), f.b.rank(), f.a.rank()));
    auto rb = f.b.rank();
    ng::Rank borrowed{1, rb.device, rb.program, rb.plan, rb.config, f.a.table};
    CHECK(!ng::Pair::plan(f.file, f.main(), f.a.rank(), borrowed));
    f.file.hdr.arch_id = 0;
    CHECK(!f.plan());
    f.file.hdr.arch_id = 1;
    f.file.fd = 8;
    CHECK(!f.plan());
    f.file.fd = 7;
    f.b.device = f.a.device;
    CHECK(!f.plan());
    f.b.device = 4;
    f.b.c.process_per_card = true;
    CHECK(!f.plan());
    f.b.c.process_per_card = false;
    f.receipt.finish(true, true);
    CHECK(!f.plan());
}

TEST(threaded_ngram_no_alternate_mapping_or_partial_plan) {
    Fixture f;
    auto& b = f.b;
    b.c.ngram_warm = true;
    CHECK(!f.plan());
    b.c.ngram_warm = false;
    b.c.ngram_disk_dir = "other";
    CHECK(!f.plan());
    b.c.ngram_disk_dir.clear();
    b.c.ngram_share_dir = "other";
    CHECK(!f.plan());
    b.c.ngram_share_dir.clear();
    b.c.ngram_resolved = rad::TablePlacement::Ram;
    CHECK(!f.plan());
    b.c.ngram_resolved = rad::TablePlacement::Disk;
    b.p.ngram_copy_bytes = 1;
    CHECK(!f.plan());
    b.p.ngram_copy_bytes = 0;
    ++b.p.totals.bytes[mapped];
    CHECK(!f.plan());
    --b.p.totals.bytes[mapped];
    b.p.units[0].slab_class = 0;
    CHECK(!f.plan());
    b.p.units[0].slab_class = -1;
    b.p.units[1].weights.push_back(3);
    CHECK(!f.plan());
    b.p.units[1].weights.pop_back();
    REQUIRE(f.plan());
    b.prog.weights.emplace_back().alias_of = 3;
    b.p.weight.emplace_back();
    b.p.unit_of_weight.push_back(-1);
    CHECK(!f.plan());
}

TEST(threaded_ngram_validate_every_layer_band_and_operand) {
    Fixture f;
    auto& op = f.b.prog.ops[4];
    auto& host = op.bands.back().dom[RAD_DOMAIN_HOST];
    host.row = nullptr;
    CHECK(!f.plan());
    auto other = f.row;
    host.row = &other;
    CHECK(!f.plan());
    host.row = &f.row;
    f.row.fetches_rows = true;
    CHECK(!f.plan());
    f.row.fetches_rows = false;
    host.geom.set_i("group", 16);
    CHECK(!f.plan());
    host.geom.set_i("group", 32);
    op.weight_opd.back() = 2;
    CHECK(!f.plan());
    op.weight_opd.back() = 3;
    op.weights[0] = 1;
    CHECK(!f.plan());
    op.weights[0] = 3;
    f.b.prog.ops[3].base.set_i("heads", INT64_MAX);
    CHECK(!f.plan());
    f.b.prog.ops[3].base.set_i("heads", heads);
    REQUIRE(f.plan());
    auto& extra = f.b.prog.ops.emplace_back();
    extra.op = "gemm";
    extra.weights = {3};
    CHECK(!f.plan());
}

TEST(threaded_ngram_reject_stale_or_malformed_views) {
    Fixture f;
    auto& w = f.b.prog.weights[3];
    w.file_offset = 1;
    CHECK(!f.plan());
    w.file_offset = 0;
    w.decl.shard = RAD_SHARD_ROW;
    CHECK(!f.plan());
    w.decl.shard = RAD_SHARD_NONE;
    w.sel[0] = 1;
    CHECK(!f.plan());
    w.sel[0] = 0;
    w.source = "elsewhere";
    CHECK(!f.plan());
    w.source = "per_layer_token_embd.weight";
    --f.file.hdr.file_bytes;
    CHECK(!f.plan());
    ++f.file.hdr.file_bytes;
    f.file.pieces[1].offset -= 256;  // aligned, overlaps the tail of the codes
    CHECK(!f.plan());
    f.file.pieces[1].offset += 256;
    --f.file.pieces[2].bytes;
    CHECK(!f.plan());
    ++f.file.pieces[2].bytes;
    REQUIRE(f.plan());
    f.file.enc.plane[2].block[1] = 16;
    CHECK(!f.plan());
    f.file.enc.plane[2].block[1] = 32;
    f.file.e.plane_first = UINT64_MAX;
    CHECK(!f.plan());
    f.file.e.plane_first = 0;
    REQUIRE(f.plan());
    f.file.address = UINTPTR_MAX - 4095;
    CHECK(!f.plan());
}

TEST(threaded_ngram_publication_requires_settled_rank_local_slots) {
    Fixture f;
    const auto pair = f.plan();
    REQUIRE(pair);
    f.a.publish(f.file);
    f.b.publish(f.file);
    REQUIRE(f.published(*pair));
    auto& w = f.b.prog.weights[1];
    auto& slot = f.b.table.slots[1];
    slot.ptr = nullptr;
    CHECK(!f.published(*pair));
    slot.ptr = w.ptr;
    slot.ready = &f;
    CHECK(!f.published(*pair));
    slot.ready = nullptr;
    ++slot.generation;
    CHECK(!f.published(*pair));
    --slot.generation;
    w.host_ptr = f.a.prog.weights[1].ptr;
    CHECK(!f.published(*pair));
    w.host_ptr = w.ptr;
    --w.file_plane_bytes[0];
    CHECK(!f.published(*pair));
    ++w.file_plane_bytes[0];
    REQUIRE(f.published(*pair));
    // Even a coherent new base and all six republished addresses cannot
    // replace the view retained at planning.
    f.file.address += 16 * page;
    f.a.publish(f.file);
    f.b.publish(f.file);
    CHECK(!f.published(*pair));
}

// Add one plain routed unit after the three classless views. The archive
// contains one instance of each entry, shared by two distinct rank plans.
struct Mixed : Fixture {
    static constexpr Size mib = rad::kMiB;
    static constexpr rad_weight expert = 4;

    Mixed() {
        file.add_expert();
        for (auto* r : {&a, &b}) {
            auto& p = r->p;
            auto& c = r->c;
            r->prog.meta.n_layers = r->prog.meta.n_expert = 1;
            c.weights_file_relayout = true;
            c.prefill_stage_static = false;
            c.expert_ram_mib = 1;
            c.host_pool_mib = 256;
            c.vram_weights_mib = 16;
            p.vram_budget = 16 * mib;
            p.ram_budget = p.ram_bytes = p.file_layer_max = mib;
            p.ram_units = 1;
            p.file_windows = 128 * mib;
            p.file_stage_reserve = (132 * mib + rad::file_zero_bytes());
            p.host_budget = 256 * mib - p.file_stage_reserve;
            p.file_stage_vram = 2 * mib + page;
            p.totals.bytes[int(rad::Tier::SSD)] = mib;
            p.unit_of_weight.push_back(3);
            auto& u = p.units.emplace_back();
            auto& sc = p.classes.emplace_back();
            auto& pl = p.weight.emplace_back();
            auto& w = r->prog.weights.emplace_back();
            u.layer = u.expert = 0;
            u.access = w.decl.access = RAD_ACCESS_CONDITIONAL;
            u.tier = pl.tier = rad::Tier::SSD;
            u.site = pl.site = rad::Site::DeviceStaged;
            u.ram_held = true;
            u.slab_class = 0;
            pl.unit = 3;
            sc.n_units = 1;
            sc.stride = u.slot_bytes = mib;
            u.weights = {expert};
            u.offset = {0};
            w.source = "expert";
            w.enc = file.plain;
            w.enc_known = true;
            w.decl.group = {0, 0, 0};
            w.decl.shard = RAD_SHARD_NONE;
            w.decl.dtype = w.stored_dtype = RAD_BF16;
            w.decl.rank = w.stored_rank = 2;
            w.n_sel = 1;
            w.decl.shape[0] = w.stored_shape[0] = w.sel_rows[0] = 512;
            w.decl.shape[1] = w.stored_shape[1] = w.sel_cols[0] = 1024;
            w.logical_bytes = w.stored_bytes = pl.bytes = u.bytes = mib;
        }
    }

    auto inspect(const ng::Pair& pair, tiers::Phase phase = tiers::Phase::Plan) {
        return tiers::inspect(a.rank(), b.rank(), file, phase, pair, main());
    }
    auto ordinary(tiers::Phase phase) {
        return tiers::inspect({a.prog, a.p, a.c}, {b.prog, b.p, b.c}, file, phase);
    }
    void publish(Local& r) {
        r.publish(file);
        auto& w = r.prog.weights[expert];
        w.tier = rad::Tier::SSD;
        w.site = rad::Site::DeviceStaged;
        w.file_offset = w.file_plane_offset[0] = file.routed.offset;
        w.file_plane_bytes[0] = mib;
    }
};

TEST(threaded_ngram_tiers_keep_the_guard_until_both_readers_leave) {
    struct Context {
        const Local& local;
        int rank() const { return local.p.rank; }
        int world_size() const { return local.p.world_size; }
        int device() const { return local.device; }
        const auto* program() const { return &local.prog; }
        int op_domain(rad_op) const { return RAD_DOMAIN_HOST; }
    };
    Mixed f;
    const auto cold = f.plan();
    REQUIRE(cold);
    const auto plan = f.inspect(*cold);
    REQUIRE(plan && plan->mapped_table());
    ng::Readers readers;
    REQUIRE(readers.begin(*plan->mapped_table(), f.file, f.main(), f.a.rank(), f.b.rank()));
    CHECK(!readers.bound());
    f.publish(f.a);
    f.publish(f.b);
    REQUIRE(readers.published(f.file, f.main(), f.a.rank(), f.b.rank()));
    REQUIRE(readers.bind(f.file, f.main(), f.a.rank(), f.b.rank(), Context{f.a}, Context{f.b}));
    REQUIRE(readers.bound());
    REQUIRE(readers.drain(f.file, true, true));
    REQUIRE(readers.detached(f.file, true));
    CHECK(!readers.complete(f.receipt));
    auto unrelated = f.receipt;
    unrelated.finish(true, true);
    CHECK(!readers.complete(unrelated));
    f.receipt.finish(true, true);
    CHECK(readers.complete(f.receipt));
}

TEST(threaded_ngram_tiers_cancel_and_reject_early_unmap_or_missing_join) {
    for (int mode = 0; mode < 7; ++mode) {
        Mixed f;
        const auto pair = f.plan();
        REQUIRE(pair);
        ng::Readers readers;
        REQUIRE(readers.begin(*pair, f.file, f.main(), f.a.rank(), f.b.rank()));
        if (mode == 1) f.receipt.finish(true, true);
        if (mode == 2) f.file.address += page;
        const bool drained = readers.drain(f.file, mode != 3, mode == 4);
        CHECK(drained == (mode == 0 || mode >= 5));
        if (mode == 2) f.file.address -= page;
        CHECK(readers.detached(f.file, mode != 5) == (mode == 0 || mode == 6));
        if (mode != 1) f.receipt.finish(mode != 6, true);
        CHECK(readers.complete(f.receipt) == (mode == 0));
    }
}

TEST(threaded_ngram_tiers_match_both_phases_without_admission) {
    Mixed f;
    const auto pair = f.plan();
    REQUIRE(pair);
    CHECK(!f.ordinary(tiers::Phase::Plan));
    const auto layout = f.inspect(*pair);
    REQUIRE(layout);
    CHECK(layout->has_mapped_table());
    std::array<brl::brt::RankNeed, 2> lines{};
    for (int i = 0; i < 2; ++i) {
        const auto& cost = (*layout)[i];
        REQUIRE(cost.reads.size() == 1);
        CHECK(cost.reads.front().handle == Mixed::expert && cost.reads.front().store_offset == 0);
        CHECK(cost.ram == Mixed::mib && !cost.disk && cost.pageable == 9 * Mixed::mib);
        CHECK(cost.pinned_used == (132 * Mixed::mib + rad::file_zero_bytes()) && cost.weights_used == 2 * Mixed::mib + page);
        lines[i].rank = i;
        lines[i].card = i ? 9 : 3;
        lines[i].pinned = cost.pinned_pool;
        lines[i].vram_committed = lines[i].vram_pools = cost.weights_pool;
    }
    lines[0].pageable = page;
    CHECK(!tiers::charge(*layout, lines, page));
    CHECK(lines[0].pageable == page && !lines[1].pageable);
    CHECK(!f.inspect(*pair, tiers::Phase::Published));
    f.publish(f.a);
    CHECK(!f.inspect(*pair, tiers::Phase::Published));
    f.publish(f.b);
    CHECK(!f.ordinary(tiers::Phase::Published));
    CHECK(!f.inspect(*pair));
    CHECK(f.inspect(*pair, tiers::Phase::Published) == layout);
    ++f.b.table.slots[1].generation;
    CHECK(!f.inspect(*pair, tiers::Phase::Published));
    --f.b.table.slots[1].generation;
    ++f.a.prog.weights[Mixed::expert].file_offset;
    CHECK(!f.inspect(*pair, tiers::Phase::Published));
}

TEST(threaded_ngram_tiers_reobserve_owners_and_geometry) {
    Mixed f;
    const auto pair = f.plan();
    REQUIRE(pair);
    const auto layout = f.inspect(*pair);
    REQUIRE(layout);
    Mixed other;
    REQUIRE(other.plan());
    CHECK(!other.inspect(*pair));
    CHECK(!tiers::inspect(f.b.rank(), f.a.rank(), f.file, tiers::Phase::Plan, *pair, f.main()));
    auto copy = f.b.p;
    const ng::Rank substitute{1, f.b.device, f.b.prog, copy, f.b.c, f.b.table};
    CHECK(!tiers::inspect(f.a.rank(), substitute, f.file, tiers::Phase::Plan, *pair, f.main()));
    // A coherent change on BOTH ranks still invalidates the retained proof.
    f.a.prog.weights[1].align = f.b.prog.weights[3].align = page / 2;
    CHECK(!f.inspect(*pair));
    const auto revised = f.plan();
    REQUIRE(revised);
    const auto changed = f.inspect(*revised);
    REQUIRE(changed);
    CHECK((*changed)[0] == (*layout)[0] && (*changed)[1] == (*layout)[1]);
    CHECK(*changed != *layout);
}

TEST(threaded_ngram_tiers_reject_bad_units_totals_and_aliases) {
    Mixed f;
    const auto pair = f.plan();
    REQUIRE(pair);
    REQUIRE(f.inspect(*pair));
    auto& p = f.b.p;
    p.unit_of_weight[0] = 0;
    CHECK(!f.inspect(*pair));
    p.unit_of_weight[0] = -1;
    // Reassign the intact units and both reverse links. The new plan is
    // coherent, but the original evidence still names the original units.
    auto swap_units = [&] {
        std::swap(p.units[0], p.units[1]);
        std::swap(p.weight[1].unit, p.weight[2].unit);
        std::swap(p.unit_of_weight[1], p.unit_of_weight[2]);
    };
    swap_units();
    REQUIRE(f.plan());
    CHECK(!f.inspect(*pair));
    swap_units();
    auto& u = p.units[0];
    u.slot_bytes = page;
    CHECK(!f.inspect(*pair));
    u.slot_bytes = 0;
    u.offset[0] = page;
    CHECK(!f.inspect(*pair));
    u.offset[0] = 0;
    p.unit_of_weight[1] = 1;
    CHECK(!f.inspect(*pair));
    p.unit_of_weight[1] = 0;
    p.totals.bytes[mapped] = pair->geometry().footprint;
    CHECK(!f.inspect(*pair));
    p.totals.bytes[mapped] = pair->geometry().selected;
    ++p.classes[0].n_units;
    CHECK(!f.inspect(*pair));
    --p.classes[0].n_units;
    REQUIRE(f.inspect(*pair));
    f.b.prog.weights.emplace_back().alias_of = 1;
    const auto alias = p.weight[1];
    p.weight.push_back(alias);
    p.weight.back().bytes = 0;
    p.unit_of_weight.push_back(0);
    CHECK(!f.inspect(*pair));
}

TEST(threaded_ngram_tiers_refuse_even_reconciled_tower_bytes) {
    Mixed f;
    auto& p = f.b.p;
    auto& u = p.units.emplace_back();
    auto& w = f.b.prog.weights.emplace_back();
    auto& pl = p.weight.emplace_back();
    p.unit_of_weight.push_back(4);
    pl.unit = 4;
    u.weights = {5};
    u.offset = {0};
    u.access = w.decl.access = RAD_ACCESS_PER_REQUEST;
    u.tier = pl.tier = rad::Tier::Mapped;
    u.site = pl.site = rad::Site::DeviceZeroCopy;
    u.bytes = pl.bytes = w.stored_bytes = p.tower_host_bytes = page;
    p.totals.bytes[mapped] += page;
    const auto pair = f.plan();  // observation can describe this separate owner
    REQUIRE(pair);
    CHECK(!f.inspect(*pair));
    p.tower_host_bytes = 0;
    p.totals.bytes[mapped] -= page;
    CHECK(!f.plan());
    CHECK(!f.inspect(*pair));
}
namespace tb = brl::brt::thread_budget;

struct Priced : Mixed {
    static constexpr Size id = tokens * heads * 4;
    static constexpr Size arena = 2 * id + tokens * heads * cols * 2;
    std::vector<std::int32_t> ends{1, 2};
    tb::Store store{mib, 2 * mib, true};
    rad::hb::Policy policy;
    int calls = 0, fault = 0;

    Priced() {
        file.original = &receipt;
        info.name = "ref_embed_lookup_planes";
        for (Local* r : {&a, &b}) {
            r->prog.meta.n_vocab = 3;
            r->c.vram_kv_mib = r->p.rank + 1;
            auto& v = r->prog.buffers;
            v.resize(4);
            Size offset = r->p.rank * page;
            for (int i = 1; i <= 3; ++i) {
                auto& x = v[i];
                x.name = i == 1 ? "blk.0.engram_ids" : i == 2 ? "blk.1.engram_ids" : "engram_rows";
                x.decl.domain = RAD_DOMAIN_HOST;
                x.decl.rank = 2;
                x.decl.shape[0] = tokens;
                x.decl.shape[1] = i == 3 ? heads * cols : heads;
                x.decl.dtype = i == 3 ? RAD_BF16 : RAD_I32;
                x.decl.kind = i == 3 ? RAD_BUF_TRANSIENT : RAD_BUF_PERSIST;
                x.first_def = i == 3 ? 2 : 0;
                x.last_use = 4;
                x.arena_offset = offset;
                x.bytes = i == 3 ? tokens * heads * cols * 2 : id;
                offset += x.bytes;
            }
        }
    }
    auto price(const ng::Pair& proof) {
        calls = 0;
        return tb::price_pages(a.rank(), b.rank(), file, proof, main(), ends, page, store, policy,
            [&](std::size_t i, const tiers::Cost& cost, const ng::Pair& original, Size eog,
                brl::brt::RankNeed& n, auto&, Size&) {
                CHECK(&proof == &original && int(i) == calls && eog == 8);
                ++calls;
                n.rank = int(i);
                n.card = i ? 9 : 3;
                n.vram_pools = n.vram_committed = cost.weights_pool + (Size(i) + 1) * mib;
                n.pinned = cost.pinned_pool + arena + Size(i) * page;
                if (i) {
                    if (fault == 1) --n.pinned;
                    if (fault == 2) ++n.pageable;
                    if (fault == 3) file.fd = 10;
                    if (fault == 4) ++a.p.ram_bytes;
                    if (fault == 5) n.card = 3;
                    if (fault == 6) n.pinned = INT64_MAX;
                    if (fault == 7) ++b.prog.buffers[3].arena_offset;
                    if (fault == 8) --n.vram_pools;
                    if (fault == 9) return false;
                    if (fault == 10) ++a.c.vram_kv_mib;
                    if (fault == 11) ++a.prog.meta.n_vocab;
                }
                return true;
            });
    }
};

#if defined(_WIN32) && (!defined(_MSVC_STL_VERSION) || _ITERATOR_DEBUG_LEVEL != 0)
TEST(threaded_ngram_price_refuses_unsupported_vector_abi) {
    Priced f;
    const auto pair = f.plan();
    REQUIRE(pair);
    CHECK(!f.price(*pair) && !f.calls);
}
#else
TEST(threaded_ngram_price_separates_file_io_pins_sweep_and_private_commit) {
    Priced f;
    const auto proof = f.plan();
    REQUIRE(proof);
    const auto priced = f.price(*proof);
    REQUIRE(priced && f.calls == 2);
    const auto& t = priced->table();
    CHECK(t.rows == 12288 && t.payload == 12288 * 144 + 16);
    CHECK(t.core_calls == 24576 && t.ref_calls == 1);
    CHECK(t.core_hint == 96 * f.mib && t.ref_hint == t.core_hint);
    CHECK(t.demand == t.core_hint + page && t.issues == 4);
    CHECK(t.file_window == 4 * (288 * f.mib + page));
    CHECK(priced->policy().floor == f.policy.floor + t.file_window);
    CHECK(priced->policy().pin_margin == f.policy.pin_margin);
    CHECK(t.arena[0] == f.arena && t.arena[1] == f.arena + page);
    CHECK(t.keep > 0 && t.loading > t.keep && t.context >= 4096 * 16 && t.tls > t.rows * 2 * 24);
#if defined(_WIN32)
    CHECK(t.keep == 24576 && t.loading == 106496 && t.context == 73728 && t.tls == 2334720);
#endif
    const auto& p = priced->pages();
    REQUIRE(p.loader.peak() && p.request.ranks.size() == 2);
    CHECK(p.loader.mapped_work == t.loading && p.sweep == p.loader.peak()->new_pageable);
    CHECK(p.sweep == tb::Loader{}.peak()->new_pageable + t.loading);
    const auto& x = p.request.ranks[0];
    const auto& y = p.request.ranks[1];
    CHECK(x.pageable == p.sweep + p.plan[0].pageable + t.keep + t.context + t.tls);
    CHECK(y.pageable == p.plan[1].pageable + t.context + t.tls);
    CHECK(x.misc == rad::kHostMiscAllowance && !y.misc && !y.checkpoint_pin_bound);
    CHECK(x.checkpoint_pin_bound == f.store.limit);
    CHECK(y.pinned == p.plan[1].pinned_pool + t.arena[1]);
    CHECK(x.pinned == p.plan[0].pinned_pool + t.arena[0] + page + p.loader.peak()->new_pins());
    auto again = p.request;
    auto policy = f.policy;
    CHECK(!tiers::charge(p.plan, again, p.sweep, t.loading, policy, f.a.rank(), f.b.rank(), f.file, f.main()));
    CHECK(policy.floor == f.policy.floor && again.ranks[0].pageable == x.pageable);
}

TEST(threaded_ngram_price_requires_current_arena_owners_and_file_evidence) {
    Priced f;
    const auto pair = f.plan();
    REQUIRE(pair);
    for (const auto& p : f.file.pieces) {
        f.file.bad_offset = Size(p.offset);
        CHECK(!f.price(*pair) && !f.calls);
    }
    f.file.bad_offset = -1;
    brl::brt::card_file::MainReceipt other;
    REQUIRE(other.begin());
    other.mapping(true, true);
    f.file.original = &other;
    CHECK(!f.price(*pair) && !f.calls);
    f.file.original = &f.receipt;
    f.b.prog.buffers[2].arena_offset = page;
    CHECK(!f.price(*pair) && !f.calls);
    f.b.prog.buffers[2].arena_offset += f.id;
    f.a.prog.buffers[1].last_use = 2;
    CHECK(!f.price(*pair) && !f.calls);
    f.a.prog.buffers[1].last_use = 4;
    f.a.prog.buffers[3].bytes--;
    CHECK(!f.price(*pair) && !f.calls);
    f.a.prog.buffers[3].bytes++;
    f.b.prog.buffers[3].arena_offset = INT64_MAX;
    CHECK(!f.price(*pair) && !f.calls);
    f.b.prog.buffers[3].arena_offset = page + 2 * f.id;
    REQUIRE(f.price(*pair));
    CHECK(!pair->kept(f.file));
    for (const auto& p : f.file.pieces) f.file.kept.emplace_back(p.offset, p.bytes);
    CHECK(pair->kept(f.file));
    CHECK(!f.price(*pair) && !f.calls);
    f.file.kept[2] = f.file.kept[0];
    CHECK(!pair->kept(f.file));
    f.file.kept.clear();
    CHECK(!f.price(*pair));  // stale capacity on a reused file owner
}

TEST(threaded_ngram_price_rejects_changed_pair_or_incomplete_rank_lines) {
    for (int mode = 1; mode <= 11; ++mode) {
        Priced f;
        const auto pair = f.plan();
        REQUIRE(pair);
        f.fault = mode;
        CHECK(!f.price(*pair) && f.calls == 2);
    }
    Priced f, other;
    const auto pair = f.plan();
    REQUIRE(pair);
    CHECK(!other.price(*pair) && !other.calls);
    f.ends.front() = 3;
    CHECK(!f.price(*pair) && !f.calls);
    f.ends.front() = 1;
    ++f.store.limit;
    CHECK(!f.price(*pair) && !f.calls);
    --f.store.limit;
    f.policy.floor = INT64_MAX;
    CHECK(!f.price(*pair));
    f.policy.floor = rad::hb::kDefaultHostFloor - 1;
    CHECK(!f.price(*pair));
}

TEST(threaded_ngram_price_covers_real_vector_growth_and_checks_overflow) {
    const auto check = [](auto element, Size count) {
        using T = decltype(element);
        std::vector<T> v;
        Size bytes = 0, expected = 0;
        for (Size i = 0; i < count; ++i) {
            const auto prior = v.capacity();
            v.push_back(element);
            if (v.capacity() != prior)
                CHECK(ng::detail::allocation(Size(v.capacity()), sizeof(T), bytes));
        }
        CHECK(ng::detail::appended(count, sizeof(T), expected));
        CHECK(bytes == expected);
    };
    check(std::uintptr_t{}, 24576);
    check(rad::PageRun{}, 24576);
    for (int i : {3, 4, 6}) check(rad::PageRun{}, i);
    Size n = 0;
    CHECK(!ng::detail::allocation(INT64_MAX, 16, n));
    CHECK(!ng::detail::appended(INT64_MAX, 8, n));
    n = INT64_MAX;
    CHECK(!ng::detail::allocation(1, 16, n));
}

TEST(threaded_ngram_hold_rechecks_before_passing_both_charges_to_probe) {
    using namespace brl::brt;
    struct Stub final : Platform {
        bool claim_instance(std::string*) override { return true; }
        void release_instance() override {}
        bool freeze_process(const Selection&, std::string*) override { return true; }
        void thaw_process() override {}
    };
    for (int stale = 0; stale <= 2; ++stale) {
        Stub stub;
        Host host(stub);
        RankHold hold(host);
        std::string why;
        REQUIRE(host.start(parse_selector(nullptr), &why) && hold.provision());
        Priced f;
        const auto pair = f.plan();
        REQUIRE(pair);
        auto priced = f.price(*pair);
        REQUIRE(priced);
        if (stale == 1) ++f.file.fd;
        if (stale == 2) ++f.b.prog.buffers[3].arena_offset;
        int calls = 0;
        const auto live = hold.open_mapped_pages(std::move(*priced), f.a.rank(), f.b.rank(), f.file,
            f.main(), [&](RankSession& session, SessionId sid, const Request& r, const rad::hb::Policy& policy) {
                ++calls;
                CHECK(policy.floor == f.policy.floor + 4 * (288 * f.mib + page));
                CHECK(r.private_threaded_commit && r.ranks[1].pageable > 9 * f.mib);
                CHECK(session.cancel_provision(sid));
                return RankSession::Open{};
            });
        CHECK(calls == (stale ? 0 : 1));
        CHECK(!live.admission.ok && !hold.granted());
        CHECK(hold.finish(true, true, {}));
    }
}
#endif
}  // namespace
