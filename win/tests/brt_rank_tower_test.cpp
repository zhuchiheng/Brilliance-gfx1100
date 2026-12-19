/* C++20 CPU fixture. Three miniature span rows, no payloads, device
 * calls, file opens, real addresses or model-sized allocations. */
#include "rad_test.h"
#include "brt/rank_tower.h"
#include "format/radfile.h"

namespace {
namespace tower = brl::brt::rank_tower;
using tower::Size;
using tower::Address;
constexpr Size mib = Size{1} << 20;
constexpr Size page = RAD_ALIGN_UNIT;
constexpr Address host = 0x300000000ULL;
constexpr Address device = 0x500000000ULL;
constexpr const char* names[] = {"image_end", "image_newline", "image_start"};

std::uint8_t* pointer(Address a) { return reinterpret_cast<std::uint8_t*>(a); }
bool cold(const std::string& id) { return !id.empty(); }
bool held(const std::string&) { return false; }

struct Directory {
    RadFileHeader hdr{};
    RadFileEntry entries[3]{};
    RadFilePlane planes[3]{};
    RadEncoding plain = rad_enc_plain(RAD_BF16);
    Size width, stride;
    explicit Directory(Size cols) : width(cols), stride((2 * cols + page - 1) / page * page) {
        hdr.data_off = RAD_ALIGN_POOL;
        hdr.enc_count = 1;
        hdr.plane_count = 3;
        for (int i = 0; i < 3; ++i) {
            auto& e = entries[i];
            e.rank = e.n_planes = 1;
            e.plane_first = i;
            e.shape[0] = cols;
            e.bytes = 2 * cols;
            e.offset = hdr.data_off + i * stride;
            planes[i] = {e.offset, e.bytes};
        }
        hdr.data_bytes = 2 * stride + 2 * cols;
        hdr.file_bytes = hdr.data_off + hdr.data_bytes;
    }
    const auto& header() const { return hdr; }
    bool is_open() const { return true; }
    Size size() const { return Size(hdr.file_bytes); }
    const std::uint8_t* base() const { return pointer(0x100000000ULL); }
    const auto& encoding(const RadFileEntry&) const { return plain; }
    const auto& plane(const RadFileEntry& e, int k) const { return planes[e.plane_first + k]; }
    const RadFileEntry* find(std::string_view name) const {
        for (int i = 0; i < 3; ++i) if (names[i] == name) return &entries[i];
        return nullptr;
    }
};

struct Table final : rad::ResidencyTable {
    rad::WeightSlot slots[4]{};
    std::vector<rad_weight> changed;
    const rad::WeightSlot* lookup(rad_weight h) const override { return h < 4 ? &slots[h] : nullptr; }
    std::uint64_t epoch() const override { return 1; }
    const std::vector<rad_weight>& changes() const override { return changed; }
    void clear_changes() override {}
};

struct Model {
    rad::Program g;
    rad::Plan p;
    rad::Config c;
    rad::TowerLayout layout;
    tower::Destinations dst;
    Table mover;
    void* translated[3]{};
    rad_weight handle(int i) const { return rad_weight(p.rank ? 3 - i : i + 1); }

    void init(int rank, const Directory& f, const rad::KernelRow& row, int child) {
        c.tp = g.ctx.world_size = p.world_size = 2;
        c.ppc_rank = child;
        c.process_per_card = child >= 0;
        c.deterministic = true;
        c.tower_resolved = c.embedding_resolved = rad::TablePlacement::Ram;
        p.rank = g.ctx.rank = rank;
        p.dynamic = false;
        g.meta.arch_id = "deepseek41";
        g.meta.n_layers = 1;
        g.encoder_name = "vision";
        g.encoder.modalities = RAD_MM_IMAGE;
        g.encoder.patch_dim = 592;
        g.encoder.merge = 9;
        g.encoder.max_patches = g.ctx.max_enc_patches = 18;
        g.encoder.n_embd = g.meta.n_embd = f.width;
        g.encoder.out = 1;
        g.encoder.span_rows = 2;
        g.weights.resize(4);
        p.weight.resize(4);
        p.unit_of_weight.resize(4, -1);
        p.totals.bytes[int(rad::Tier::Mapped)] = p.tower_host_bytes = 6 * f.width;
        auto& op = g.ops.emplace_back();
        op.op = "ds41_span_rows";
        op.weights = {handle(2), handle(1), handle(0)};
        op.weight_opd = {0, 1, 2};
        op.bands.emplace_back().dom[RAD_DOMAIN_DEVICE].row = &row;
        auto hash = rad::kFnv1a64Basis;
        for (int i = 0; i < 3; ++i) {
            const auto h = handle(i);
            auto& w = g.weights[h];
            auto& u = p.units.emplace_back();
            auto& pl = p.weight[h];
            w.name = std::string("v.") + names[i];
            w.source = names[i];
            w.decl.group.layer = w.decl.group.expert = -1;
            w.decl.shard = RAD_SHARD_NONE;
            w.decl.access = u.access = RAD_ACCESS_PER_REQUEST;
            w.decl.dtype = w.stored_dtype = RAD_BF16;
            w.decl.rank = w.stored_rank = 1;
            w.decl.shape[0] = w.stored_shape[0] = w.sel_cols[0] = f.width;
            w.n_sel = 1;
            w.sel_rows[0] = 1;
            w.enc_known = true;
            w.enc = f.plain;
            u.weights = {h};
            u.offset = {0};
            u.tier = pl.tier = rad::Tier::Mapped;
            u.site = pl.site = rad::Site::DeviceZeroCopy;
            pl.unit = p.unit_of_weight[h] = i;
            w.logical_bytes = w.stored_bytes = u.bytes = pl.bytes = 2 * f.width;
            const auto cols = std::to_string(f.width), bytes = std::to_string(w.stored_bytes);
            const auto desc = w.source + "\n" + rad::enc_name(f.plain) + " " + cols +
                "\n 100 " + std::to_string(RAD_BF16) + " " + cols + " " + bytes +
                " 4096\n0 " + bytes + " 0,1,0," + bytes + "\n";
            hash = rad::fnv1a64(desc, hash);
            layout.at.emplace_back(h, i * f.stride);
            layout.planes.emplace_back(pointer(tower::detail::addr(f.base()) + f.entries[i].offset),
                                       w.stored_bytes);
        }
        layout.id = rad::fmt("%016llx", (unsigned long long)hash);
        layout.bytes = 2 * f.stride + 2 * f.width;
    }
    void publish(const Directory& f, bool writer) {
        for (int i = 0; i < 3; ++i) {
            const auto h = handle(i);
            auto& w = g.weights[h];
            w.tier = p.weight[h].tier;
            w.site = p.weight[h].site;
            w.file_offset = w.file_plane_offset[0] = f.entries[i].offset;
            w.file_plane_bytes[0] = w.stored_bytes;
            auto* at = pointer(host + i * f.stride);
            dst[h] = {at, writer};
            w.host_ptr = at;
            w.ptr = translated[i] = pointer(device + Address(p.rank) * 0x100000000ULL + i * f.stride);
            mover.slots[h] = {w.ptr, nullptr, 2};
        }
    }
};

struct Fixture {
    Directory file;
    brl::brt::card_file::MainReceipt main;
    RadKernelInfo kernel{};
    rad::KernelRow row{};
    Model models[2];
    tower::Owner owner;
    std::vector<tower::Rank> ranks;
    std::vector<tower::Binding> views;
    std::vector<tower::Completion> done;
    std::vector<tower::Delivery> writes;
    rad::TowerHold hold;
    tower::Allocation allocation;
    tower::Observation observation;

    explicit Fixture(int child = -1, Size width = 8) : file(width) {
        (void)main.begin();
        main.mapping(true, true);
        owner = {std::uint64_t(21 + child), 7, 42, child, this, &main, {}};
        auto& stamp = owner.stamp;
        stamp.volume[0] = L'V';
        stamp.id[0] = 1;
        stamp.serial = stamp.created = stamp.written = stamp.changed = 1;
        stamp.links = stamp.attributes = 1;
        stamp.fixed_disk = true;
        stamp.bytes = file.size();
        kernel.domain = RAD_DOMAIN_DEVICE;
        kernel.op = "ds41_span_rows";
        row.info = &kernel;
        row.plugin = "fixture";
        for (int rank = 0; rank < 2; ++rank) {
            if (child >= 0 && child != rank) continue;
            auto& m = models[rank];
            m.init(rank, file, row, child);
            const int dev = child < 0 ? rank : 0;
            ranks.push_back({m.g, m.p, m.c, dev, owner, &file, {&m.layout, 1}});
            views.push_back({rank, dev, 17, m.dst, m.mover,
                             pointer(device + Address(rank) * 0x100000000ULL), m.translated, true});
            done.push_back({rank, dev, 17, true, true, true});
        }
        // Inert control block with an opaque identity. Never dereference it.
        hold.entry = std::shared_ptr<rad::TowerEntry>(std::make_shared<int>(0),
            reinterpret_cast<rad::TowerEntry*>(&kernel));
        const auto& lay = ranks[0].layouts.front();
        hold.fill = true;
        hold.base = pointer(host);
        hold.bytes = lay.bytes;
        allocation = {owner, 17, lay.id, 99, hold.entry.get(), hold.base, hold.bytes};
    }
    tower::Live live() const { return {allocation, hold, 1, true, true, !hold.fill}; }
    const tower::Cost* reserve(Size pins = 2 * mib) {
        return observation.reserve(ranks, file, pins, true, cold);
    }
    bool check_load() {
        return reserve() && observation.before_fill(ranks, file, true, cold);
    }
    bool acquire() {
        return check_load() && observation.acquired(ranks, file, live(), 99, hold.bytes);
    }
    void publish() {
        for (std::size_t i = 0; i < ranks.size(); ++i) models[ranks[i].plan.rank].publish(file, i == 0);
        const auto& r = ranks.front();
        for (int i = 0; i < 3; ++i) {
            const auto h = models[r.plan.rank].handle(i);
            const auto& w = r.program.weights[h];
            writes.push_back({r.plan.rank, r.device, 17, h, Size(w.file_offset), w.file_plane_bytes[0],
                              w.host_ptr, w.stored_bytes, false, true});
        }
    }
    bool published() { return observation.published(ranks, file, live(), views); }
    bool ready() {
        if (!acquire()) return false;
        publish();
        if (!published() || !observation.delivered(live(), writes, true, true, true)) return false;
        hold.fill = false;
        return observation.ready(live());
    }
    bool bound() { return ready() && observation.bound(ranks, file, live(), views); }
    bool drained() { return observation.drained(live(), true, done); }
    bool retire(bool ok) {
        hold = {};
        return observation.retired(allocation, hold, true, ok, allocation.bytes);
    }
};

TEST(rank_tower_rejects_unopened_container_with_ready_receipt) {
    Fixture f;
    const rad::RadFile closed;
    CHECK(!f.observation.reserve(f.ranks, closed, 2 * mib, true, cold));
}

TEST(rank_tower_threaded_one_writer_two_handle_maps) {
    Fixture f;
    const auto* c = f.reserve();
    REQUIRE(c);
    CHECK(c->stored == 48 && c->source == 48 && c->allocation == 2 * page + 16);
    CHECK(c->pins == 2 * mib && c->runs == 3 && !c->stages);
    CHECK(f.models[0].layout.at != f.models[1].layout.at);
    Fixture life;
    REQUIRE(life.bound());
    REQUIRE(life.drained());
    CHECK(life.retire(true));
    CHECK(!life.retire(true));
}

TEST(rank_tower_child_never_discounts_another_process) {
    constexpr Size cols = 154 * mib + 8; // synthetic packed end 924 MiB + 8208
    Fixture threads(-1, cols), a(0, cols), b(1, cols);
    const auto* one = threads.reserve(926 * mib);
    const auto* left = a.reserve(926 * mib);
    const auto* right = b.reserve(926 * mib);
    REQUIRE(one && left && right);
    CHECK(one->allocation == 924 * mib + 8208 && one->pins == 926 * mib);
    CHECK(left->pins + right->pins == 1852 * mib);
    Fixture follower(1);
    REQUIRE(follower.bound());
    REQUIRE(follower.drained());
    CHECK(follower.retire(true));
    Fixture mixed;
    mixed.ranks[1].owner.process++;
    CHECK(!mixed.reserve());
    Fixture missing;
    missing.ranks.pop_back();
    CHECK(!missing.reserve());
}

TEST(rank_tower_refuses_incomplete_or_divergent_plans) {
    auto refuse = [](auto change) {
        Fixture f;
        change(f);
        CHECK(!f.reserve());
    };
    refuse([](auto& f) { f.ranks[1].owner.stamp.id[1]++; });
    refuse([](auto& f) { f.ranks[1].source = nullptr; });
    refuse([](auto& f) { f.ranks[1].device = 0; });
    refuse([](auto& f) { f.models[1].p.rank = 0; });
    refuse([](auto& f) { f.models[1].layout.at[0].second++; });
    refuse([](auto& f) { f.models[1].layout.planes[0].first = f.file.base(); });
    refuse([](auto& f) { f.models[1].layout.planes.pop_back(); });
    refuse([](auto& f) { f.models[1].g.weights[1].name += ".different"; }); // same id
    refuse([](auto& f) { f.models[1].g.weights[1].decl.shard = RAD_SHARD_ROW; });
    refuse([](auto& f) { f.models[1].g.weights[1].alias_of = 2; });
    refuse([](auto& f) { f.models[1].g.weights[1].ptr = pointer(host); });
    refuse([](auto& f) { f.models[0].p.units[0].slab_class = 0; });
    refuse([](auto& f) { f.models[0].p.units[1].weights[0] = 1; });
    refuse([](auto& f) { f.models[0].p.tower_host_bytes--; });
    refuse([](auto& f) { f.models[0].g.ops.front().bands.clear(); });
    refuse([](auto& f) { f.models[1].g.ops.front().weight_opd[0] = 2; });
    refuse([](auto& f) { f.file.entries[1].offset = f.file.planes[1].offset = f.file.entries[0].offset; });
    refuse([](auto& f) { f.file.hdr.data_bytes--; });
    refuse([](auto& f) { f.models[1].g.weights[1].decl.shape[0] = INT64_MAX; });
    Fixture shortfall, external;
    CHECK(!shortfall.reserve(2 * mib - 1));
    CHECK(!external.observation.reserve(external.ranks, external.file, 2 * mib, true, held));
}

TEST(rank_tower_acquire_requires_exclusive_matching_backing) {
    auto refuse = [](auto change) {
        Fixture f;
        REQUIRE(f.check_load());
        auto x = f.live();
        change(f, x);
        CHECK(!f.observation.acquired(f.ranks, f.file, x, 99, f.hold.bytes));
        CHECK(!f.observation.acquired(f.ranks, f.file, f.live(), 99, f.hold.bytes));
    };
    refuse([](auto&, auto& x) { x.holders = 2; });
    refuse([](auto&, auto& x) { x.allocation.digest++; });
    refuse([](auto&, auto& x) { x.allocation.owner.attempt++; });
    refuse([](auto& f, auto&) { f.hold.fill = false; });
    refuse([](auto& f, auto&) { f.models[0].layout.bytes++; });
    refuse([](auto& f, auto& x) { x.allocation.base = f.hold.base = pointer(UINTPTR_MAX - 4095); });
    Fixture changed;
    REQUIRE(changed.reserve());
    changed.models[1].layout.at[0].first = 2;
    CHECK(!changed.observation.before_fill(changed.ranks, changed.file, true, cold));
    Fixture no_digest;
    REQUIRE(no_digest.check_load());
    CHECK(!no_digest.observation.acquired(no_digest.ranks, no_digest.file, no_digest.live(),
                                        std::nullopt, no_digest.hold.bytes));
    Fixture delta;
    REQUIRE(delta.check_load());
    CHECK(!delta.observation.acquired(delta.ranks, delta.file, delta.live(), 99, 2 * mib));
}

TEST(rank_tower_publication_precedes_ready_and_each_reader_must_match) {
    auto refuse = [](auto change) {
        Fixture f;
        REQUIRE(f.acquire());
        f.publish();
        change(f);
        CHECK(!f.published());
    };
    refuse([](auto& f) { f.models[1].dst[1].second = true; });
    refuse([](auto& f) { f.models[0].dst[1].second = false; });
    refuse([](auto& f) { f.models[1].translated[1] = nullptr; });
    refuse([](auto& f) { f.models[1].g.weights[2].host_ptr = pointer(host); });
    refuse([](auto& f) { f.models[1].g.weights[2].file_plane_bytes[0]--; });
    refuse([](auto& f) { f.models[1].mover.slots[1].ptr = nullptr; });
    refuse([](auto& f) { f.views[1].accessible = false; });
    refuse([](auto& f) { f.allocation.serial++; });
    Fixture early;
    REQUIRE(early.acquire());
    early.hold.fill = false;
    CHECK(!early.observation.ready(early.live()));
    Fixture joined;
    REQUIRE(joined.acquire());
    joined.publish();
    REQUIRE(joined.published());
    CHECK(!joined.observation.delivered(joined.live(), joined.writes, true, false, true));
    Fixture wrong;
    REQUIRE(wrong.acquire());
    wrong.publish();
    REQUIRE(wrong.published());
    wrong.writes[1].index = 1;
    CHECK(!wrong.observation.delivered(wrong.live(), wrong.writes, true, true, true));
    Fixture stale;
    REQUIRE(stale.ready());
    stale.models[1].mover.slots[1].generation++;
    CHECK(!stale.observation.bound(stale.ranks, stale.file, stale.live(), stale.views));
}

TEST(rank_tower_retire_requires_every_reader_and_actual_release) {
    Fixture pending;
    REQUIRE(pending.bound());
    pending.done[1].fenced = false;
    CHECK(!pending.drained());
    CHECK(!pending.retire(true));
    Fixture drop;
    REQUIRE(drop.bound());
    REQUIRE(drop.drained());
    CHECK(!drop.retire(false));
    Fixture stale;
    REQUIRE(stale.bound());
    REQUIRE(stale.drained());
    ++stale.allocation.serial;
    CHECK(!stale.retire(true));
    Fixture live;
    REQUIRE(live.bound());
    REQUIRE(live.drained());
    CHECK(!live.observation.retired(live.allocation, live.hold, true, true, live.hold.bytes));
}
} // namespace
