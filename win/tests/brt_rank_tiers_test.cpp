/* C++20 host only. Directory metadata, inert kernel descriptor and numeric
 * CPU ranges. No device, file payload, relayout, allocation of model bytes
 * or ledger grant. Add to _brt_rank_tests for the shared test main. */
#include "rad_test.h"
#include "brt/rank_tiers.h"
#include "format/radfile.h"
#include "place/mover.h"

#include <array>
#include <cstdint>
#include <string_view>

namespace {
namespace tiers = brl::brt::rank_tiers;
using tiers::Size;
constexpr Size page = tiers::block, mib = rad::kMiB;

struct Directory {
    RadFileHeader hdr{};
    RadFileEntry plain{}, packed{};
    RadEncoding data = rad_enc_plain(RAD_BF16);
    RadEncoding affine = rad_enc_affine(RAD_I8, RAD_F32, 0, 0);
    RadFilePlane planes[3]{};
    bool open = true;

    Directory() {
        hdr.data_off = RAD_ALIGN_POOL;
        hdr.enc_count = 2;
        hdr.plane_count = 3;
        plain.rank = packed.rank = 2;
        plain.shape[0] = 512;
        plain.shape[1] = 1024;
        plain.n_planes = 1;
        plain.offset = hdr.data_off;
        plain.bytes = mib;
        planes[0] = {plain.offset, plain.bytes};
        packed.shape[0] = 3;
        packed.shape[1] = 5;
        packed.enc = packed.plane_first = 1;
        packed.n_planes = 2;
        packed.offset = plain.offset + plain.bytes;
        planes[1] = {packed.offset, 15};
        gap(page);
    }
    void gap(Size n) {
        planes[2] = {packed.offset + std::uint64_t(n), 4};
        packed.bytes = std::uint64_t(n) + 4;
        hdr.file_bytes = packed.offset + packed.bytes;
        hdr.data_bytes = hdr.file_bytes - hdr.data_off;
    }
    bool is_open() const { return open; }
    Size size() const { return Size(hdr.file_bytes); }
    const auto& header() const { return hdr; }
    const RadFileEntry* find(std::string_view s) const {
        return s == "a" ? &plain : s == "b" ? &packed : nullptr;
    }
    const auto& encoding(const RadFileEntry& e) const { return e.enc ? affine : data; }
    const auto& plane(const RadFileEntry& e, int k) const { return planes[e.plane_first + k]; }
};

struct Owner {
    rad::Program prog;
    rad::Plan p;
    rad::Config c;
    RadKernelInfo kernel{};
    rad::KernelRow row{};

    void init(int index, const Directory& file) {
        c.tp = prog.ctx.world_size = p.world_size = 2;
        p.rank = prog.ctx.rank = index;
        prog.ctx.expert_file_tier = 1;
        prog.meta.n_layers = 1;
        prog.meta.n_expert = 2;
        c.deterministic = c.weights_disk_tier = c.weights_file_relayout = true;
        c.weight_prefetch = c.prefill_stage_static = p.dynamic = false;
        c.placement = "expert_tiered";
        c.expert_ram_mib = 1;
        c.host_pool_mib = 256;
        c.vram_weights_mib = 16;
        p.strategy = rad::Strategy::ExpertTiered;
        p.vram_budget = 16 * mib;
        p.ram_budget = mib;
        p.file_windows = 128 * mib;
        p.file_stage_reserve = (132 * mib + rad::file_zero_bytes());
        p.host_budget = 256 * mib - p.file_stage_reserve;
        p.file_layer_max = mib + page;
        p.file_stage_vram = 2 * p.file_layer_max + page;
        p.ram_units = p.disk_units = p.relaid_units = 1;
        p.relay_input_max = 19;
        p.ram_bytes = index ? page : mib;
        p.disk_bytes = index ? mib : page;
        p.totals.bytes[int(rad::Tier::SSD)] = mib + 30;
        p.unit_of_weight = {-1, 0, 1};
        p.weight.resize(3);
        prog.weights.resize(3);
        for (int i = 0; i < 2; ++i) {
            const auto h = rad_weight(i + 1);
            const auto& e = i ? file.packed : file.plain;
            auto& u = p.units.emplace_back();
            auto& pl = p.weight[h];
            auto& w = prog.weights[h];
            u.layer = w.decl.group.layer = 0;
            u.expert = w.decl.group.expert = i;
            u.access = w.decl.access = RAD_ACCESS_CONDITIONAL;
            u.ram_held = i == index;
            u.profile_share = u.ram_held ? 1.0f : 0.0f;
            u.tier = pl.tier = rad::Tier::SSD;
            u.site = pl.site = rad::Site::DeviceStaged;
            u.slab_class = pl.unit = i;
            auto& sc = p.classes.emplace_back();
            sc.n_units = 1;
            sc.stride = u.slot_bytes = i ? page : mib;
            u.weights = {h};
            u.offset = {0};
            w.source = i ? "b" : "a";
            w.enc = file.encoding(e);
            w.enc_known = true;
            w.decl.shard = RAD_SHARD_NONE;
            w.decl.dtype = w.stored_dtype = RAD_BF16;
            w.stored_rank = w.decl.rank = 2;
            w.n_sel = int(e.n_planes);
            w.sel[1] = 1;
            for (int k = 0; k < 2; ++k) w.stored_shape[k] = w.decl.shape[k] = e.shape[k];
            w.sel_rows[0] = e.shape[0];
            w.sel_cols[0] = e.shape[1];
            w.sel_rows[1] = w.sel_cols[1] = 1;
            w.logical_bytes = w.stored_bytes = pl.bytes = u.bytes = i ? 30 : mib;
        }
        auto& w = prog.weights[2];
        p.units[1].file_relaid = true;
        w.identity = false;
        w.layout_tag = "synthetic";
        w.lay_op = w.lay_band = w.lay_operand = 0;
        w.lay_dom = RAD_DOMAIN_DEVICE;
        auto& op = prog.ops.emplace_back();
        op.weights = {2};
        kernel.domain = RAD_DOMAIN_DEVICE;
        kernel.op = "fixture";
        op.op = kernel.op;
        kernel.layout = [](const RadParam*, int, int, const RadEncoding*, const int*,
                           const RadTensor*, int, RadLayout*) -> int {
            CHECK(false);
            return RAD_E_UNSUPPORTED;
        };
        kernel.relayout = [](const RadParam*, int, int, const RadEncoding*, const int*,
                             const RadTensor*, int, void*, Size) -> int {
            CHECK(false);
            return RAD_E_UNSUPPORTED;
        };
        row.info = &kernel;
        op.bands.emplace_back().dom[RAD_DOMAIN_DEVICE].row = &row;
    }
    void publish(const Directory& file) {
        for (int i = 1; i <= 2; ++i) {
            auto& w = prog.weights[i];
            const auto& e = *file.find(w.source);
            w.tier = p.weight[i].tier;
            w.site = p.weight[i].site;
            w.file_offset = e.offset;
            for (int k = 0; k < w.n_sel; ++k) {
                w.file_plane_offset[k] = file.plane(e, k).offset;
                w.file_plane_bytes[k] = Size(file.plane(e, k).bytes);
            }
        }
    }
    tiers::Rank rank() const { return {prog, p, c}; }
};

struct Fixture {
    Directory file;
    Owner a, b;
    Fixture() { a.init(0, file); b.init(1, file); }
    auto read(tiers::Phase phase = tiers::Phase::Plan) const {
        return tiers::inspect(a.rank(), b.rank(), file, phase);
    }
};

TEST(threaded_tiers_reject_unopened_container_and_unfilled_mover) {
    Fixture f;
    const rad::RadFile closed;
    for (auto phase : {tiers::Phase::Plan, tiers::Phase::Published})
        CHECK(!tiers::inspect(f.a.rank(), f.b.rank(), closed, phase));
    const auto costs = f.read();
    REQUIRE(costs);
    const auto& cost = (*costs)[0];
    REQUIRE(cost.ram > 0);
    rad::Mover empty;
    CHECK(!tiers::store_matches(cost, empty, cost.ram, {32 * mib, cost.ram}));
}

TEST(threaded_tiers_mixed_reads_and_publication) {
    Fixture f;
    const auto costs = f.read();
    REQUIRE(costs);
    const auto& a = (*costs)[0];
    const auto& b = (*costs)[1];
    REQUIRE(a.reads.size() == 2 && b.reads.size() == 2);
    CHECK(a.ram == mib && a.disk == page && b.ram == page && b.disk == mib);
    CHECK(a.reads[0].store_offset == 0 && b.reads[0].store_offset == -1);
    CHECK(a.reads[1].store_offset == -1 && b.reads[1].store_offset == 0);
    CHECK(a.reads[1].dense == 19 && a.reads[1].span == page + 4 && a.reads[1].aligned == 2 * page);
    CHECK(a.reads[1].relaid && !a.reads[0].relaid);
    CHECK(a.input_max == mib && b.input_max == 2 * page);
    CHECK(a.pageable == 10 * mib && b.pageable == mib + 17 * page);
    CHECK(a.file_pins == (132 * mib + rad::file_zero_bytes()) && b.file_device == 2 * mib + 3 * page);
    CHECK(!f.read(tiers::Phase::Published));
    f.a.publish(f.file);
    f.b.publish(f.file);
    CHECK(f.read(tiers::Phase::Published) == costs);
    ++f.b.prog.weights[2].file_plane_offset[1];
    CHECK(!f.read(tiers::Phase::Published));
    f.b.publish(f.file);
    --f.a.prog.weights[1].file_plane_bytes[0];
    CHECK(!f.read(tiers::Phase::Published));
}

TEST(threaded_tiers_all_held_profile_budgets_and_backing) {
    Fixture f;
    // Profile-sized limits only. The synthetic two units fit both stores.
    for (auto* r : {&f.a, &f.b}) {
        r->c.host_pool_mib = 20480;
        r->c.expert_ram_mib = 12288;
        r->p.host_budget = 20480 * mib - r->p.file_stage_reserve;
        r->p.ram_budget = 12288 * mib;
        r->p.ram_bytes = mib + page;
        r->p.disk_bytes = r->p.disk_units = 0;
        r->p.ram_units = 2;
        for (auto& u : r->p.units) u.ram_held = true;
    }
    const auto costs = f.read();
    REQUIRE(costs);
    const auto& c = (*costs)[1];
    CHECK(c.pinned_pool == 20480 * mib && c.pageable == 10 * mib + page);
    REQUIRE(c.reads.size() == 2);
    CHECK(c.reads[1].store_offset == mib);  // profile order differs from packing order
    struct Mover {
        std::uintptr_t addresses[3]{0, 2 * mib, 3 * mib};
        int workers = 8;
        Size ram_store_bytes() const { return mib + page; }
        int relay_threads() const { return workers; }
        const std::uint8_t* ram_of(rad_weight h) const {
            return reinterpret_cast<const std::uint8_t*>(addresses[h]);
        }
    } mover;
    const tiers::Range store{2 * mib, mib + page};
    CHECK(tiers::store_matches(c, mover, c.ram, store));
    CHECK(!tiers::store_matches(c, mover, c.ram - 1, store));
    mover.workers = 9;
    CHECK(!tiers::store_matches(c, mover, c.ram, store));
    mover.workers = 8;
    mover.addresses[2] = mover.addresses[1];
    CHECK(!tiers::store_matches(c, mover, c.ram, store));
}

TEST(threaded_tiers_grouped_private_layout) {
    Fixture f;
    for (auto* r : {&f.a, &f.b}) {
        auto& p = r->p;
        auto& w = r->prog.weights[2];
        w.decl.group.expert = 0;
        w.stored_dtype = RAD_DT_PLUGIN_BASE + 7;
        p.units.resize(1);
        p.classes.resize(1);
        auto& u = p.units.front();
        u.ram_held = false;
        u.file_relaid = true;
        u.bytes = mib + 30;
        u.weights.push_back(2);
        u.offset.push_back(mib);
        p.weight[2].unit = p.unit_of_weight[2] = 0;
        p.classes[0].stride = u.slot_bytes = mib + page;
        p.file_stage_reserve += 4 * page;
        p.host_budget -= 4 * page;
        p.ram_units = p.ram_bytes = 0;
        p.disk_bytes = mib + page;
        p.relay_input_max = mib;  // planner includes the direct sibling
    }
    const auto costs = f.read();
    REQUIRE(costs);
    CHECK((*costs)[0].ram == 0 && (*costs)[0].disk == mib + page);
    CHECK((*costs)[0].input_max == 2 * page);  // disk identity bypasses RelayIn
    f.a.p.units[0].offset[1] -= page;
    CHECK(!f.read());
    f.a.p.units[0].offset[1] += page;
    f.b.kernel.layout = nullptr;
    CHECK(!f.read());
}

TEST(threaded_tiers_reserved_width_and_actual_carves) {
    Fixture f;
    for (auto* r : {&f.a, &f.b}) {
        auto& p = r->p;
        auto& u = p.units[0];
        const bool host = p.rank == 0;
        u.tier = p.weight[1].tier = host ? rad::Tier::HostPinned : rad::Tier::VRAM;
        u.site = p.weight[1].site = host ? rad::Site::DeviceZeroCopy : rad::Site::Device;
        u.ram_held = false;
        p.units[1].ram_held = true;
        p.totals.bytes[int(u.tier)] = mib;
        p.totals.bytes[int(rad::Tier::SSD)] = 30;
        p.disk_units = p.disk_bytes = 0;
        p.ram_bytes = p.file_layer_max = page;
        p.file_stage_vram = 3 * page;
    }
    const auto costs = f.read();
    REQUIRE(costs);
    CHECK((*costs)[0].file_pins == (128 * mib + rad::file_zero_bytes()) + 4 * page);
    CHECK((*costs)[0].pinned_used == 137 * mib + 4 * page);
    CHECK((*costs)[1].weights_used == mib + 3 * page);
    CHECK((*costs)[1].file_device == 3 * page);
    f.b.p.units[0].tier = rad::Tier::Mapped;
    CHECK(!f.read());
}

TEST(threaded_tiers_pool_carves_and_tail) {
    Fixture f;
    const auto costs = f.read();
    REQUIRE(costs);
    struct Pool {
        int type;
        Size cap, taken;
        bool ok() const { return true; }
        bool readonly() const { return false; }
        int kind() const { return type; }
        Size bytes() const { return cap; }
        Size used() const { return taken; }
        void* base() const { return reinterpret_cast<void*>(type == RAD_MEM_DEVICE ? mib : 32 * mib); }
    } host{RAD_MEM_HOST_MAPPED, 256 * mib, (132 * mib + rad::file_zero_bytes())},
      weights{RAD_MEM_DEVICE, 16 * mib, 2 * mib + 3 * page};
    struct Mover {
        Size second = 2 * mib + page;
        rad::Mover::FileStaging staging{reinterpret_cast<void*>(32 * mib), 4, mib,
            reinterpret_cast<void*>(36 * mib), 4, reinterpret_cast<void*>(164 * mib)};
        auto file_staging() const { return staging; }
        Size file_buffer_bytes() const { return mib + page; }
        char* file_buffer(int i) const { return reinterpret_cast<char*>(i ? second : mib); }
    } mover;
    const auto& c = (*costs)[0];
    CHECK(tiers::pools_match(c, host, weights, mover));
    const auto correct = mover.staging;
    for (int change = 0; change < 6; ++change) {
        mover.staging = correct;
        switch (change) {
        case 0: mover.staging.slots = nullptr; break;
        case 1: --mover.staging.count; break;
        case 2: mover.staging.stride += page; break;
        case 3: mover.staging.windows = mover.staging.slots; break;
        case 4: --mover.staging.window_count; break;
        case 5: mover.staging.zero = reinterpret_cast<void*>(164 * mib + page); break;
        }
        CHECK(!tiers::pools_match(c, host, weights, mover));
    }
    mover.staging = correct;
    mover.second -= page;
    CHECK(!tiers::pools_match(c, host, weights, mover));
    mover.second += page;
    weights.taken -= page;
    CHECK(!tiers::pools_match(c, host, weights, mover));
}

TEST(threaded_tiers_ownership_and_atomic_charge) {
    Fixture f;
    const auto costs = f.read();
    REQUIRE(costs);
    std::array<brl::brt::RankNeed, 2> n{};
    for (int i = 0; i < 2; ++i) {
        n[i].rank = i;
        n[i].card = i ? 9 : 3;
        n[i].pinned = 256 * mib;
        n[i].vram_committed = n[i].vram_pools = 16 * mib;
    }
    n[0].pageable = 7 * mib;
    --n[1].pinned;
    CHECK(!tiers::charge(*costs, n, 7 * mib));
    CHECK(n[0].pageable == 7 * mib && !n[1].pageable);
    ++n[1].pinned;
    n[0].pageable = INT64_MAX;
    CHECK(!tiers::charge(*costs, n, INT64_MAX));
    n[0].pageable = 7 * mib;
    REQUIRE(tiers::charge(*costs, n, 7 * mib));
    CHECK(n[0].pageable == 17 * mib && n[1].pageable == mib + 17 * page);
    CHECK(n[0].pinned == 256 * mib && n[1].pinned == 256 * mib && n[1].vram_pools == 16 * mib);
    CHECK(!tiers::charge(*costs, n, 7 * mib));

    std::array<tiers::Backing, 2> live{};
    live[0].pool = {mib, 256 * mib};
    live[1].pool = {257 * mib, 256 * mib};
    live[0].store = {513 * mib, mib};
    live[1].store = {514 * mib, page};
    live[1].inputs[0] = {515 * mib, 2 * page};
    live[0].inputs[0] = {516 * mib, mib};
    CHECK(!tiers::disjoint(*costs, live));  // rank one's held read needs the tail bounce
    live[1].bounce = {517 * mib, mib};
    CHECK(tiers::disjoint(*costs, live));
    live[1].store.base -= page;
    CHECK(!tiers::disjoint(*costs, live));
    live[1].store.base += page;
    live[1].inputs[1] = live[1].inputs[0];
    CHECK(!tiers::disjoint(*costs, live));
    live[1].inputs[1] = {518 * mib, 3 * page};
    CHECK(!tiers::disjoint(*costs, live));
    live[1].inputs[1] = {UINTPTR_MAX - page + 1, page};
    CHECK(!tiers::disjoint(*costs, live));
}

TEST(threaded_tiers_reject_inconsistent_plans_and_extents) {
    auto refused = [](auto change) {
        Fixture f;
        change(f.b, f.file);
        CHECK(!f.read());
    };
    refused([](Owner& r, auto&) { r.p.rank = 0; });
    refused([](Owner& r, auto&) { r.prog.ctx.world_size = 1; });
    refused([](Owner& r, auto&) { r.p.dynamic = true; });
    refused([](Owner& r, auto&) { r.c.weights_disk_tier = false; });
    refused([](Owner& r, auto&) { r.c.given["--expert-ram-mib"] = rad::kFitRamSource; });
    refused([](Owner& r, auto&) { r.c.host_pool_mib = INT64_MAX; });
    refused([](Owner& r, auto&) { r.prog.weights[1].decl.shard = RAD_SHARD_COL; });
    refused([](Owner& r, auto&) { r.prog.weights[2].decl.shard = RAD_SHARD_ROW; });
    refused([](Owner& r, auto&) { r.prog.weights[2].row_order = {1, 0, 2}; });
    refused([](Owner& r, auto&) { r.prog.weights[2].sel[1] = 0; });
    refused([](Owner& r, auto&) { r.prog.weights[2].sel[0] = RAD_ENC_MAX_PLANES; });
    refused([](Owner& r, auto&) { r.prog.weights[2].alias_of = 1; });
    refused([](Owner& r, auto&) { r.prog.weights[2].source.clear(); });
    refused([](Owner& r, auto&) { r.kernel.relayout = nullptr; });
    refused([](Owner& r, auto&) { r.p.units[1].file_relaid = false; });
    refused([](Owner& r, auto&) { r.p.units[1].offset[0] = INT64_MAX; });
    refused([](Owner& r, auto&) { r.p.units[1].weights[0] = 1; });
    refused([](Owner& r, auto&) { r.p.units[1].slab_class = -1; });
    refused([](Owner& r, auto&) { r.p.unit_of_weight[2] = 0; });
    refused([](Owner& r, auto&) { r.p.units[0].ram_held = true; });
    refused([](Owner& r, auto&) { r.p.units[0].profile_share = 2.0f; });
    refused([](Owner& r, auto&) { ++r.p.disk_bytes; });
    refused([](Owner& r, auto&) { --r.p.ram_units; });
    refused([](Owner& r, auto&) { ++r.p.relay_input_max; });
    refused([](Owner& r, auto&) { --r.p.file_stage_reserve; });
    refused([](Owner& r, auto&) { --r.p.file_stage_vram; });
    refused([](Owner& r, auto&) { ++r.p.file_layer_max; });
    refused([](Owner&, Directory& d) { d.open = false; });
    refused([](Owner&, Directory& d) { --d.planes[2].bytes; });
    refused([](Owner&, Directory& d) { --d.hdr.data_bytes; });
    refused([](Owner&, Directory& d) { d.packed.shape[1] = INT64_MAX; });
    refused([](Owner&, Directory& d) { d.gap(RAD_PLACE_FILE_WINDOW_BYTES); });
    Fixture f;
    f.file.gap(RAD_PLACE_FILE_WINDOW_BYTES - page);
    const auto costs = f.read();
    REQUIRE(costs);
    CHECK((*costs)[0].relay == tiers::workers * RAD_PLACE_FILE_WINDOW_BYTES);
}
}  // namespace

RAD_TEST_MAIN()
