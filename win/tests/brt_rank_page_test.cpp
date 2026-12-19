/* C++20 CPU only. The ordinary unbounded-job RankSession exercises the
 * receipt path on a real Host. No source can supply W5 job authority here.
 * Directory metadata and numeric addresses only, no payload or device. */
#include "rad_test.h"
#include "brt/rank_hold.h"
#include "brt/rank_budget.h"
#include "brt/rank_backing.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string_view>

namespace {
using namespace brl::brt;
namespace tiers = brl::brt::rank_tiers;
using tiers::Size;
using Bytes = rad::hb::Bytes;
constexpr Size mib = rad::kMiB, page = tiers::block, sweep = 7 * mib;
constexpr Size pool = 256 * mib, device = 16 * mib;
constexpr auto pageable = static_cast<std::size_t>(Kind::Pageable);
constexpr std::array<bool, 2> empty{true, true};

struct PlatformStub final : Platform {
    bool claim_instance(std::string*) override { return true; }
    void release_instance() override {}
    bool freeze_process(const Selection&, std::string*) override { return true; }
    void thaw_process() override {}
};

struct Source final : LiveSource {
    bool read_machine(const CaptureAsk& a, LiveMachine* out, std::string*) override {
        out->ticket = a.ticket;
        out->pool_backing = PoolBacking::HipMalloc;
        auto& m = out->machine;
        m.visible = m.selected = 2;
        m.shared_budget = m.commit_avail = Bytes::known(65536 * mib);
        m.ram_total = Bytes::known(131072 * mib);
        m.ram_avail = Bytes::known(81920 * mib);
        m.job_object = Bytes::unbounded();
        m.process_commit = 1024 * mib;
        return true;
    }
    bool read_pins(const CaptureAsk& a, LivePins* out, std::string*) override {
        out->ticket = a.ticket;
        out->engine = out->lib = Bytes::known(0);
        return true;
    }
    bool read_job_room(const CaptureAsk& a, LiveJobRoom* out, std::string*) override {
        out->ticket = a.ticket;
        out->room = Bytes::unbounded();
        return true;
    }
    bool read_cards(const CaptureAsk& a, LiveCards* out, std::string*) override {
        out->ticket = a.ticket;
        for (int bus : a.cards) out->cards.push_back({bus, Bytes::known(8192 * mib)});
        return true;
    }
};

// One plain expert per rank. The second ends at unaligned EOF, requiring
// a full bounce. The larger first expert can also be made disk-only.
struct Directory {
    RadFileHeader hdr{};
    RadFileEntry entries[2]{};
    RadFilePlane planes[2]{};
    RadEncoding enc = rad_enc_plain(RAD_BF16);

    explicit Directory(bool disk) {
        hdr.plane_count = 2;
        hdr.enc_count = 1;
        hdr.data_off = hdr.file_bytes = RAD_ALIGN_POOL;
        for (int i = 0; i < 2; ++i) {
            auto& e = entries[i];
            e.rank = 2;
            e.shape[0] = i ? 3 : (disk ? 1024 : 512);
            e.shape[1] = i ? 5 : 1024;
            e.bytes = 2 * e.shape[0] * e.shape[1];
            e.offset = hdr.file_bytes;
            e.n_planes = 1;
            e.plane_first = i;
            planes[i] = {e.offset, e.bytes};
            hdr.file_bytes += e.bytes;
        }
        hdr.data_bytes = hdr.file_bytes - hdr.data_off;
    }
    bool is_open() const { return true; }
    Size size() const { return Size(hdr.file_bytes); }
    const auto& header() const { return hdr; }
    const RadFileEntry* find(std::string_view s) const {
        return s == "a" ? entries : s == "b" ? entries + 1 : nullptr;
    }
    const auto& encoding(const RadFileEntry&) const { return enc; }
    const auto& plane(const RadFileEntry& e, int k) const { return planes[e.plane_first + k]; }
};

struct Placement {
    rad::Program prog;
    rad::Plan p;
    rad::Config c;

    void init(int i, const Directory& file) {
        const auto& e = file.entries[i];
        const Size stride = i ? page : Size(e.bytes);
        p.rank = prog.ctx.rank = i;
        c.tp = p.world_size = prog.ctx.world_size = 2;
        prog.ctx.expert_file_tier = 1;
        prog.meta.n_layers = prog.meta.n_expert = 1;
        c.deterministic = c.weights_disk_tier = c.weights_file_relayout = true;
        c.weight_prefetch = c.prefill_stage_static = p.dynamic = false;
        c.placement = "expert_tiered";
        c.host_pool_mib = pool / mib;
        c.vram_weights_mib = device / mib;
        c.expert_ram_mib = 1;
        p.strategy = rad::Strategy::ExpertTiered;
        p.vram_budget = device;
        p.ram_budget = mib;
        p.file_windows = 128 * mib;
        p.file_stage_reserve = (128 * mib + rad::file_zero_bytes()) + 4 * stride;
        p.host_budget = pool - p.file_stage_reserve;
        p.file_layer_max = stride;
        p.file_stage_vram = 2 * stride + page;
        p.unit_of_weight = {-1, 0};
        p.weight.resize(2);
        prog.weights.resize(2);
        auto& u = p.units.emplace_back();
        auto& sc = p.classes.emplace_back();
        auto& pl = p.weight[1];
        auto& w = prog.weights[1];
        u.layer = w.decl.group.layer = u.expert = w.decl.group.expert = 0;
        u.access = w.decl.access = RAD_ACCESS_CONDITIONAL;
        u.tier = pl.tier = rad::Tier::SSD;
        u.site = pl.site = rad::Site::DeviceStaged;
        u.slab_class = pl.unit = 0;
        u.weights = {1};
        u.offset = {0};
        sc.n_units = 1;
        sc.stride = u.slot_bytes = stride;
        u.ram_held = stride <= p.ram_budget;
        if (u.ram_held) { p.ram_units = 1; p.ram_bytes = stride; }
        else { p.disk_units = 1; p.disk_bytes = stride; }
        w.source = i ? "b" : "a";
        w.enc = file.enc;
        w.enc_known = true;
        w.decl.shard = RAD_SHARD_NONE;
        w.decl.dtype = w.stored_dtype = RAD_BF16;
        w.decl.rank = w.stored_rank = 2;
        w.n_sel = 1;
        w.sel_rows[0] = w.decl.shape[0] = w.stored_shape[0] = e.shape[0];
        w.sel_cols[0] = w.decl.shape[1] = w.stored_shape[1] = e.shape[1];
        p.totals.bytes[int(u.tier)] = w.logical_bytes = w.stored_bytes = pl.bytes = u.bytes = Size(e.bytes);
    }
    tiers::Rank rank() const { return {prog, p, c}; }
    void publish(const Directory& file) {
        auto& w = prog.weights[1];
        w.tier = p.weight[1].tier;
        w.site = p.weight[1].site;
        w.file_offset = w.file_plane_offset[0] = file.entries[p.rank].offset;
        w.file_plane_bytes[0] = w.stored_bytes;
    }
};

struct Mover {
    tiers::Range store;
    int workers = 2;
    int relay_threads() const { return workers; }
    Size ram_store_bytes() const { return store.bytes; }
    const std::uint8_t* ram_of(rad_weight h) const {
        return h == 1 && store.base ? reinterpret_cast<const std::uint8_t*>(store.base) : nullptr;
    }
};

struct Fixture {
    PlatformStub platform;
    Host host{platform};
    RankHold hold{host};
    Source source;
    Directory file;
    Placement ranks[2];
    Request request;
    std::array<RankSession::Binding, 2> bindings{{{0, 1, "0000:09:00.0"}, {1, 0, "0000:03:00.0"}}};
    Mover movers[2];
    std::array<RankHold::PageBacking, 2> backing{};
    std::array<RankHold::PageFree, 2> frees{};

    explicit Fixture(bool disk = false) : file(disk) {
        for (int i = 0; i < 2; ++i) {
            ranks[i].init(i, file);
            auto& n = request.ranks.emplace_back();
            n.rank = i;
            n.card = i ? 3 : 9;
            n.vram_pools = n.vram_committed = device;
            n.pinned = pool;
            n.pageable = i ? 0 : sweep;
        }
    }
    bool open(bool wrong_request = false) {
        std::string why;
        auto plan = tiers::inspect(ranks[0].rank(), ranks[1].rank(), file, tiers::Phase::Plan);
        if (!plan || !host.start(parse_selector(nullptr), &why) || !hold.provision()) return false;
        const auto live = hold.open_pages(request, std::move(*plan), sweep,
            [&](RankSession& owner, SessionId sid, const Request& priced) {
                return owner.open(wrong_request ? request : priced, bindings, source, sid);
            });
        if (hold.granted()) {
            for (int i = 0; i < 2; ++i) {
                auto& b = backing[i];
                b.owner = hold.token(i);
                b.held = ranks[i].p.ram_bytes;
                b.complete = b.visible = true;
                b.live.pool = {std::uintptr_t((i ? 512 : 256) * mib), pool};
                if (b.held) {
                    b.live.store = {std::uintptr_t((i ? 8 : 4) * mib), b.held};
                    b.live.inputs[0] = {std::uintptr_t((i ? 16 : 12) * mib), b.held};
                }
                if (i) b.live.bounce = {20 * mib, mib};
                frees[i] = {b.owner, true, true, true, b.live.store, b.live.bounce, b.live.inputs};
            }
        }
        return live.admission.ok && hold.active();
    }
    bool publish() {
        if (!hold.publish_pages(ranks[0].rank(), ranks[1].rank(), file, movers[0], movers[1]))
            return false;
        for (int i = 0; i < 2; ++i) movers[i].store = backing[i].live.store;
        return true;
    }
    bool setup(bool freeze = true) {
        if (!open() || !hold.backed(0, device, pool) ||
            !hold.backed(1, device, 0) || !hold.deferred_pool(1, pool)) return false;
        for (auto& r : ranks) r.publish(file);
        if (!publish()) return false;
        return !freeze || hold.fill_pages([&](std::size_t i, tiers::Backing& snapshot) {
            snapshot = backing[i].live;
            return RAD_OK;
        }) == RAD_OK;
    }
    bool post() { return hold.pages_backed(backing, movers[0], movers[1]); }
    bool finish() { return hold.finish_pages(true, true, empty, frees); }
    bool clear() const {
        return !hold.granted() && !host.open_sessions() && !host.abandoned_sessions() &&
               host.view()->reservations.empty();
    }
};

// Exercise the same paired price as RankEngine without native device
// calls. Only the base per-rank pins and rounded device bounds are synthetic.
struct PriceFixture : Fixture {
    int calls = 0;
    int refuse = -1;
    thread_budget::Store checkpoint{mib, 8 * mib, true};
    std::vector<std::int32_t> ids{2, 4};
    Size step = 3 * mib;

    explicit PriceFixture(bool disk = false) : Fixture(disk) {
        for (int i = 0; i < 2; ++i) {
            ranks[i].prog.meta.n_vocab = 5;
            ranks[i].c.vram_kv_mib = i + 1;
            auto& n = request.ranks[i];
            n.pageable = 0;
            n.pinned += (i + 1) * page;
            n.vram_pools += (i + 1) * mib;
            n.vram_committed = n.vram_pools + 2 * mib;
        }
    }
    auto price() {
        calls = 0;
        return thread_budget::price_pages(ranks[0].rank(), ranks[1].rank(), file, ids, step, checkpoint,
            [&](std::size_t i, const tiers::Cost& cost, Size eog, RankNeed& n,
                card_loader::scratch_detail::Largest& outputs, Size& weights) {
                CHECK(i == static_cast<std::size_t>(calls));
                ++calls;
                CHECK(cost.ram == ranks[i].p.ram_bytes && eog == 8);
                n = request.ranks[i];
                outputs.insert((i + 1) * page);
                ++weights;
                return static_cast<int>(i) != refuse;
            });
    }
};

TEST(threaded_pages_price_checks_early_aggregate_before_multiplication) {
    using thread_budget::planned_store;
    constexpr Size floor_mib = 8192;
    constexpr Size last = INT64_MAX - rad::kHostMiscAllowance - floor_mib * mib - 9 * mib;
    CHECK(planned_store(2, 3, last, mib, 2, floor_mib) == 6 * mib);
    CHECK(!planned_store(2, 3, last + 1, mib, 2, floor_mib));
    CHECK(!planned_store(2, 3, last, mib + 1, 2, floor_mib));
    CHECK(!planned_store(2, 3, last, mib, 3, floor_mib));
    CHECK(!planned_store(2, 3, last, mib, 2, floor_mib + 1));
    CHECK(planned_store(4, 3, 0, 0, 0, 0) == 12 * mib);
    CHECK(planned_store(2, 0, 0, 0, 0, 0) == 0);
    for (Size count : {2, 4}) {
        CHECK(!planned_store(count, INT64_MAX / mib / count + 1, 0, 0, 0, 0));
        CHECK(!planned_store(count, INT64_MAX / mib / count, 0, 0, 0, 0));
        CHECK(!planned_store(count, 0, INT64_MAX - rad::kHostMiscAllowance, 0, 0, 0));
    }
    CHECK(!planned_store(0, 0, 0, 0, 0, 0));
    CHECK(!planned_store(2, -1, 0, 0, 0, 0));
    CHECK(!planned_store(2, 0, -1, 0, 0, 0));
    CHECK(!planned_store(2, 0, 0, -1, 0, 0));
    CHECK(!planned_store(2, 0, 0, 0, INT64_MAX, 0));
    CHECK(!planned_store(2, 0, 0, 0, 0, INT64_MAX));
}

TEST(threaded_pages_price_complete_pair_and_single_shared_sweep) {
    PriceFixture f;
    auto priced = f.price();
    REQUIRE(priced && f.calls == 2 && threaded_commit_shape(priced->request));
    const auto peak = priced->loader.peak();
    REQUIRE(peak && priced->loader.scratch.output == 3 * page &&
            priced->loader.tracking == card_loader::scratch_detail::pages(2 * sizeof(card_loader::Buffer)));
    CHECK(priced->sweep == peak->new_pageable);
    auto& lines = priced->request.ranks;
    CHECK(lines[0].pinned == pool + page + f.step + peak->new_pins());
    CHECK(lines[0].checkpoint_pin_bound == 8 * mib && lines[0].misc == rad::kHostMiscAllowance);
    CHECK(lines[1].pinned == pool + 2 * page && !lines[1].checkpoint_pin_bound && !lines[1].misc);
    CHECK(lines[0].pageable == priced->sweep && !lines[1].pageable);
    CHECK(lines[0].vram_pools == device + mib && lines[1].vram_pools == device + 2 * mib);
    REQUIRE(tiers::charge(priced->plan, lines, priced->sweep));
    CHECK(lines[0].pageable == priced->sweep + 9 * mib && lines[1].pageable == mib + 9 * page);
    CHECK(!tiers::charge(priced->plan, lines, priced->sweep));

    PriceFixture disk(true);
    disk.checkpoint.tagged = false;
    auto fixed = disk.price();
    REQUIRE(fixed && !fixed->plan[0].ram && fixed->plan[0].disk == 2 * mib);
    auto& other = fixed->request.ranks;
    CHECK(!other[0].checkpoint_pin_bound && other[0].pinned == lines[0].pinned + 8 * mib);
    REQUIRE(tiers::charge(fixed->plan, other, fixed->sweep));
    CHECK(other[0].pageable == fixed->sweep && other[1].pageable == mib + 9 * page);
}

TEST(threaded_pages_priced_request_reaches_only_the_guarded_open) {
    PriceFixture f;
    auto priced = f.price();
    std::string why;
    REQUIRE(priced && f.host.start(parse_selector(nullptr), &why) && f.hold.provision());
    int opens = 0;
    const auto result = f.hold.open_pages(std::move(priced->request), std::move(priced->plan),
        priced->sweep, [&](RankSession& owner, SessionId sid, const Request& exact) {
            ++opens;
            CHECK(threaded_commit_shape(exact));
            CHECK(exact.ranks[0].pageable == priced->sweep + 9 * mib);
            CHECK(exact.ranks[1].pageable == mib + 9 * page);
            CHECK(exact.ranks[0].checkpoint_pin_bound == 8 * mib);
            CHECK(exact.ranks[1].pinned == pool + 2 * page);
            // This source has no trusted job. Keep the real refusal.
            return owner.open(exact, f.bindings, f.source, sid);
        });
    CHECK(opens == 1 && !result.admission.ok && !f.hold.granted() && !f.hold.active());
    CHECK(f.clear());
}

TEST(threaded_pages_price_refuses_partial_or_precharged_lines) {
    PriceFixture f;
    ++f.ranks[1].p.ram_bytes;
    CHECK(!f.price() && !f.calls);
    --f.ranks[1].p.ram_bytes;
    f.refuse = 1;
    CHECK(!f.price() && f.calls == 2);
    f.refuse = -1;
    const auto saved = f.request.ranks[1];
    auto& n = f.request.ranks[1];
    n.pageable = page;
    CHECK(!f.price());
    n = saved;
    n.vram_committed_known = false;
    CHECK(!f.price());
    n = saved;
    --n.vram_pools;
    CHECK(!f.price());
    n = saved;
    n.card = f.request.ranks[0].card;
    CHECK(!f.price());
    n = saved;
    f.step = INT64_MAX;
    CHECK(!f.price());
    f.step = 0;
    CHECK(!f.price());
    f.step = mib;
    f.ids[1] = 5;
    CHECK(!f.price() && !f.calls);
}

TEST(threaded_pages_final_binding_needs_the_same_function_and_device) {
    Fixture f;
    CHECK(!f.hold.page_binding(0, f.bindings[0]));
    REQUIRE(f.open());
    CHECK(f.hold.page_binding(0, f.bindings[0]) && f.hold.page_binding(1, f.bindings[1]));
    auto stale = f.bindings[1];
    stale.bdf = "0000:03:00.1";
    CHECK(!f.hold.page_binding(1, stale));
    stale = f.bindings[1];
    stale.device = f.bindings[0].device;
    CHECK(!f.hold.page_binding(1, stale));
    CHECK(!f.hold.page_binding(1, f.bindings[0]) && !f.hold.page_binding(2, f.bindings[0]));
    REQUIRE(f.finish() && f.clear());
}

TEST(threaded_pages_partition_and_lifetime) {
    Fixture f;
    REQUIRE(f.setup());
    auto& h = f.hold;
    REQUIRE(h.page_plan());
    const auto priced = f.host.view();
    REQUIRE(priced->reservations.size() == 1 && priced->reservations[0].lines.size() == 2);
    CHECK(priced->reservations[0].lines[0].held[pageable] == sweep + 9 * mib);
    CHECK(priced->reservations[0].lines[1].held[pageable] == mib + 9 * page);
    CHECK(f.request.ranks[0].pageable == sweep && !f.request.ranks[1].pageable);
    REQUIRE(h.checkpoint(0, false));
    CHECK(!h.start() && !h.loader_done(sweep));
    REQUIRE(f.post());
    CHECK(!f.post() && !h.start());
    CHECK(!h.loader_done(sweep + page) && !h.loader_done(sweep - 1));
    REQUIRE(h.loader_done(sweep));
    CHECK(!h.loader_done(sweep) && !f.post());
    REQUIRE(h.start() && h.close());
    const auto view = f.host.view();
    REQUIRE(view->reservations.size() == 1);
    const auto& lines = view->reservations.front().lines;
    REQUIRE(lines.size() == 2);
    CHECK(lines[0].held[pageable] == 7 * mib && lines[0].realized[pageable] == 2 * mib);
    CHECK(lines[1].held[pageable] == 7 * page && lines[1].realized[pageable] == mib + 2 * page);
    CHECK(lines[0].released[pageable] == sweep && !lines[1].released[pageable]);
    const auto once = [&](int rank, const char* event, Size bytes) {
        const auto& receipts = lines[rank].receipts;
        return std::count_if(receipts.begin(), receipts.end(), [&](const auto& r) {
            return r.kind == Kind::Pageable && r.event == event && r.bytes == bytes;
        }) == 1;
    };
    CHECK(once(0, "expert-store", mib) && once(0, "expert-inputs", mib));
    CHECK(once(1, "expert-store", page) && once(1, "expert-inputs", page));
    CHECK(once(1, "expert-bounce", mib));
    CHECK(!h.finish(true, true, empty));
    CHECK(!h.finish_pages(false, true, empty, f.frees));
    CHECK(!h.finish_pages(true, false, empty, f.frees));
    auto bad = f.frees;
    bad[1].last_use = false;
    CHECK(!h.finish_pages(true, true, empty, bad));
    bad = f.frees;
    bad[1].joined = false;
    CHECK(!h.finish_pages(true, true, empty, bad));
    bad = f.frees;
    bad[1].verified_empty = false;
    CHECK(!h.finish_pages(true, true, empty, bad));
    bad = f.frees;
    bad[1].owner = bad[0].owner;
    CHECK(!h.finish_pages(true, true, empty, bad));
    bad = f.frees;
    bad[1].store.base = bad[0].store.base;
    CHECK(!h.finish_pages(true, true, empty, bad));
    bad = f.frees;
    bad[1].bounce = {};
    CHECK(!h.finish_pages(true, true, empty, bad));
    bad = f.frees;
    std::swap(bad[0].inputs[0], bad[0].inputs[1]);
    CHECK(!h.finish_pages(true, true, empty, bad));
    CHECK(f.host.view()->generation == view->generation && h.granted());
    REQUIRE(f.finish() && f.clear());
}

TEST(threaded_pages_require_complete_pair) {
    Fixture f, other;
    REQUIRE(f.setup() && other.setup());
    const auto before = f.host.view()->generation;
    auto& b = f.backing;
    auto& h = f.hold;
    CHECK(!h.pages_backed({b.data(), 1}, f.movers[0], f.movers[1]));
    CHECK(!h.pages_backed(b, f.movers[0], f.movers[0]));
    CHECK(!h.pages_backed(b, f.movers[1], f.movers[0]));
    auto replacement = f.movers[1];
    CHECK(!h.pages_backed(b, f.movers[0], replacement));
    const auto saved = b[1];
    b[1].owner = b[0].owner;
    CHECK(!f.post());
    b[1].owner = other.hold.token(1);
    CHECK(!f.post());
    b[1] = saved;
    b[1].visible = false;
    CHECK(!f.post());
    b[1] = saved;
    b[1].complete = false;
    CHECK(!f.post());
    b[1] = saved;
    --b[1].held;
    CHECK(!f.post());
    b[1] = saved;
    b[1].live.inputs[0].base = b[0].live.store.base;
    CHECK(!f.post());
    b[1] = saved;
    b[1].live.inputs[0].bytes += page;
    CHECK(!f.post());
    b[1] = saved;
    b[1].live.inputs[0] = {};
    CHECK(!f.post());
    b[1] = saved;
    b[1].live.inputs[2] = {24 * mib, page};
    CHECK(!f.post());
    b[1] = saved;
    b[1].live.bounce = {};
    CHECK(!f.post());
    b[1] = saved;
    CHECK(f.host.view()->generation == before);
    REQUIRE(f.post());
    CHECK(!h.finish_pages(true, true, empty, other.frees));
    REQUIRE(f.finish() && f.clear());
    REQUIRE(other.finish() && other.clear());
}

TEST(threaded_pages_second_fill_failure_preserves_first_release_obligation) {
    enum Failure { Cancel, Throw, Overlap };
    for (auto mode : {Cancel, Throw, Overlap}) {
        Fixture f;
        REQUIRE(f.setup(false));
        auto& h = f.hold;
        const auto before = f.host.view()->generation;
        CHECK(!f.post());  // Visibility alone cannot replace the fills.
        int calls = 0;
        auto fill = [&](std::size_t i, tiers::Backing& snapshot) -> int {
            CHECK(i == static_cast<std::size_t>(calls++));
            CHECK(!f.post() && !h.loader_done(sweep) && !f.finish());
            if (i == 1) {
                if (mode == Cancel) return RAD_E_CANCELLED;
                if (mode == Throw) throw 1;
            }
            snapshot = f.backing[i].live;
            if (i == 1) snapshot.pool = f.backing[0].live.pool;
            return RAD_OK;
        };
        int result = RAD_OK;
        bool threw = false;
        try { result = h.fill_pages(fill); } catch (int) { threw = true; }
        CHECK(threw == (mode == Throw));
        if (!threw) CHECK(result == (mode == Cancel ? RAD_E_CANCELLED : RAD_E_STATE));
        CHECK(!h.active() && h.granted() && !f.post() && !h.loader_done(sweep) && !h.start());
        CHECK(h.fill_pages(fill) == RAD_E_STATE && calls == 2);
        CHECK(f.host.view()->generation == before);
        CHECK(!h.finish_pages(true, false, empty, f.frees));
        auto wrong = f.frees;
        wrong[0].inputs[0].base += page;
        CHECK(!h.finish_pages(true, true, empty, wrong));
        CHECK(h.granted() && f.host.view()->generation == before);
        // Synthetic cancellation after independent cleanup, never a serving start.
        REQUIRE(f.finish() && f.clear());
    }
}

TEST(threaded_pages_visible_ranges_must_match_both_frozen_inventories) {
    Fixture f;
    REQUIRE(f.setup());
    auto& live = f.backing[1].live;
    const auto saved = live;
    const auto before = f.host.view()->generation;
    for (auto* slot : {&live.pool, &live.bounce, &live.inputs[0]}) {
        slot->base += 1024 * mib;  // still aligned, sized and disjoint
        CHECK(!f.post() && !f.hold.loader_done(sweep));
        live = saved;
    }
    CHECK(f.host.view()->generation == before);
    REQUIRE(f.post() && f.finish() && f.clear());
}

TEST(threaded_pages_partial_setup_and_cancellation) {
    Fixture f;
    REQUIRE(f.open());
    auto& h = f.hold;
    CHECK(!h.backed(0, device - 1, pool) && !h.backed(1, device, pool - 1));
    REQUIRE(h.backed(0, device, pool) && h.backed(1, device, 0));
    for (auto& r : f.ranks) r.publish(f.file);
    CHECK(!f.publish() && !f.post());
    REQUIRE(h.deferred_pool(1, pool));
    ++f.ranks[1].prog.weights[1].file_offset;
    CHECK(!f.publish());
    --f.ranks[1].prog.weights[1].file_offset;
    f.movers[0].store = f.backing[0].live.store;
    CHECK(!f.publish());
    f.movers[0].store = {};
    REQUIRE(f.publish() && !f.publish());
    REQUIRE(h.checkpoint(0, false));
    CHECK(!h.start() && !h.loader_done(sweep));
    const auto before = f.host.view()->generation;
    CHECK(!h.finish(true, true, empty));
    CHECK(!h.finish_pages(true, true, empty, {f.frees.data(), 1}));
    f.frees[0].verified_empty = false;
    CHECK(!f.finish() && h.granted() && !h.active() && f.host.view()->generation == before);
    f.frees[0].verified_empty = true;
    REQUIRE(f.finish() && f.clear());
}

TEST(threaded_pages_zero_store_and_stop) {
    Fixture f(true);
    REQUIRE(f.setup() && f.post());
    CHECK((*f.hold.page_plan())[0].pageable == 0);
    REQUIRE(f.hold.loader_done(sweep));
    std::size_t abandoned = 0;
    REQUIRE(f.host.stop(&abandoned) && abandoned == 1);
    CHECK(!f.hold.active() && !f.hold.finish(true, true, empty));
    REQUIRE(f.finish() && f.clear());
}

// Real ownership tracker, synthetic addresses only. These allocations are
// independent of the fill snapshots supplied to RankHold.
struct HeldFixture : Fixture {
    using Fixture::Fixture;
    struct Port {
        std::uintptr_t next = 0;
        void* allocate(std::size_t, std::size_t) {
            const auto address = next;
            next = next == 16 * mib ? 20 * mib : next + 8 * mib;
            return reinterpret_cast<void*>(address);
        }
        void release(void*) {}
    };
    struct Buffers {
        std::uint8_t *ram = nullptr, *input = nullptr, *bounce = nullptr;
        Size cap = 0, tail = 0;
    };
    std::array<std::optional<rank_backing::Tracker<Port>>, 2> owners;
    Buffers buffers[2];

    bool publish_owners(bool wrong_mover = false) {
        if (!setup(false)) return false;
        for (int i = 0; i < 2; ++i) {
            auto& p = backing[i];
            p.visible = false;
            auto& t = owners[i].emplace(i, (*hold.page_plan())[i], Port{std::uintptr_t((i ? 8 : 4) * mib)});
            const auto* owner = &movers[wrong_mover ? 1 - i : i];
            if (!t.bind(owner, &file) || !t.start(i, 2, p.held) ||
                !t.init_ready(movers[i].workers) || !t.begin_fill(p.held)) return false;
            auto& b = buffers[i];
            if (p.held) {
                b.ram = t.alloc_store(p.held);
                if (!b.ram || t.ensure_input(0, p.held, b.input, b.cap) != RAD_OK) return false;
            }
            if ((i && t.ensure_bounce(b.bounce, b.tail, mib) != RAD_OK) ||
                !t.end_fill(true, p.held) ||
                !t.publish(owner, p.held, [&](const rank_backing::Published& snap) {
                    return tiers::store_matches(t.cost(), movers[i], snap.held, snap.store);
                })) return false;
        }
        return true;
    }
    bool prepare(bool changed = false, bool wrong_mover = false) {
        if (!publish_owners(wrong_mover)) return false;
        if (changed) backing[1].live.inputs[0].base += 64 * mib;
        return hold.fill_held_pages(*owners[0], *owners[1], [&](std::size_t i, tiers::Backing& snapshot) {
            snapshot = backing[i].live;
            return RAD_OK;
        }) == RAD_OK;
    }
    bool keep() {
        return hold.pages_held(backing, movers[0], movers[1], *owners[0], *owners[1]);
    }
    bool release() {
        for (int i = 0; i < 2; ++i) {
            auto& t = *owners[i];
            auto& b = buffers[i];
            if (!t.free_store(b.ram) || !t.free_input(0, b.input, b.cap) || !t.detach_mover() ||
                !t.free_bounce(b.bounce, b.tail) || !t.detach_file() || !t.seal(true)) return false;
            const auto r = t.released();
            if (!r.complete) return false;
            frees[i] = {hold.token(i), true, r.joined, r.verified_empty, r.store, r.bounce, r.inputs};
        }
        return true;
    }
};

TEST(threaded_pages_held_require_published_empty_store) {
    HeldFixture f(true);
    REQUIRE(f.prepare());
    const auto zero = f.owners[0]->published();
    REQUIRE(zero && zero->complete && !zero->held && !zero->store.base && !zero->store.bytes);
    auto& p = f.backing[0];
    p.complete = false;
    CHECK(!f.keep() && !f.hold.loader_done(sweep));
    p.complete = zero->complete;
    p.held = -1;
    CHECK(!f.keep() && !f.hold.loader_done(sweep));
    p.held = zero->held;
    REQUIRE(f.keep() && f.hold.loader_done(sweep));
    CHECK(f.host.view()->totals.held[pageable] == mib + 9 * page);
    REQUIRE(f.release() && f.finish() && f.clear());
}

TEST(threaded_pages_held_cancel_between_snapshots_keeps_first_free) {
    HeldFixture f;
    REQUIRE(f.publish_owners());
    auto& h = f.hold;
    const auto before = f.host.view();
    // Both trackers own allocations, but only the first snapshot reaches RankHold.
    const int result = h.fill_held_pages(*f.owners[0], *f.owners[1],
        [&](std::size_t i, tiers::Backing& snapshot) -> int {
            if (i == 1) return RAD_E_CANCELLED;
            snapshot = f.backing[0].live;
            return RAD_OK;
        });
    CHECK(result == RAD_E_CANCELLED && h.granted() && !h.active());
    CHECK(!f.keep() && !f.post() && !h.loader_done(sweep) && !h.start());
    REQUIRE(f.release());
    auto wrong = f.frees;
    wrong[0].inputs[0] = {};
    CHECK(!h.finish_pages(true, true, empty, wrong));
    wrong = f.frees;
    wrong[1].verified_empty = false;
    CHECK(!h.finish_pages(true, true, empty, wrong));
    CHECK(h.granted() && f.host.view()->generation == before->generation);
    REQUIRE(f.finish() && f.clear());
}

TEST(threaded_pages_held_keep_full_price_until_exact_release) {
    HeldFixture f;
    REQUIRE(f.prepare());
    auto& h = f.hold;
    REQUIRE(h.checkpoint(0, false));
    const auto before = f.host.view();
    CHECK(!f.post() && !h.loader_done(sweep));
    REQUIRE(f.keep());
    CHECK(!f.keep() && !h.start());
    for (auto& b : f.backing) b.visible = true;
    CHECK(!f.post() && !h.loader_done(sweep - 1) && !h.loader_done(sweep + 1));
    CHECK(f.host.view()->generation == before->generation);
    constexpr Size retained = 10 * mib + 9 * page;
    CHECK(f.host.view()->totals.held[pageable] == sweep + retained);
    REQUIRE(h.loader_done(sweep));
    CHECK(!h.loader_done(sweep));
    REQUIRE(h.start() && h.close());
    const auto v = f.host.view();
    REQUIRE(v->reservations.size() == 1 && v->reservations[0].lines.size() == 2);
    const auto& lines = v->reservations[0].lines;
    CHECK(lines[0].held[pageable] == 9 * mib && lines[0].released[pageable] == sweep);
    CHECK(lines[1].held[pageable] == mib + 9 * page && !lines[1].released[pageable]);
    for (const auto& l : lines) {
        CHECK(!l.realized[pageable] && !l.unbacked[pageable]);
        CHECK(std::none_of(l.receipts.begin(), l.receipts.end(),
                           [](const auto& r) { return r.kind == Kind::Pageable; }));
    }

    // An unchanged Available sample must still protect every byte of both
    // ranks, including unused relay capacity. Probe a second session.
    const auto sid = f.host.open_session(nullptr);
    REQUIRE(sid);
    Capacity c;
    c.epoch = f.host.live_epoch();
    c.machine.visible = c.machine.selected = 2;
    c.machine.shared_budget = Bytes::known(65536 * mib);
    c.machine.ram_total = Bytes::known(131072 * mib);
    c.machine.ram_avail = Bytes::known(rad::hb::kDefaultHostFloor + retained + mib);
    c.machine.commit_avail = c.machine.job_object = Bytes::unbounded();
    Request next;
    next.ranks.emplace_back().pageable = mib;
    CHECK(f.host.plan(sid, next, c).ok);
    ++next.ranks[0].pageable;
    CHECK(f.host.plan(sid, next, c).code == "host-floor");

    REQUIRE(f.release());
    const auto generation = f.host.view()->generation;
    CHECK(!h.finish(true, true, empty));
    auto bad = f.frees;
    bad[1].verified_empty = false;
    CHECK(!h.finish_pages(true, true, empty, bad));
    bad = f.frees;
    bad[1].owner = bad[0].owner;
    CHECK(!h.finish_pages(true, true, empty, bad));
    bad = f.frees;
    bad[0].store.bytes -= page;
    CHECK(!h.finish_pages(true, true, empty, bad));
    bad = f.frees;
    bad[1].bounce = {};
    CHECK(!h.finish_pages(true, true, empty, bad));
    bad = f.frees;
    std::swap(bad[1].inputs[0], bad[1].inputs[1]);
    CHECK(!h.finish_pages(true, true, empty, bad));
    CHECK(h.granted() && f.host.view()->generation == generation);
    CHECK(f.host.plan(sid, next, c).code == "host-floor");
    REQUIRE(f.finish());
    c.epoch = f.host.live_epoch();
    CHECK(f.host.plan(sid, next, c).ok);
    REQUIRE(f.host.close_session(sid) && f.clear());
}

TEST(threaded_pages_held_require_current_independent_pair) {
    HeldFixture f, other;
    REQUIRE(f.prepare() && other.prepare());
    const auto before = f.host.view()->generation;
    auto& p = f.backing[1];
    const auto saved = p;
    auto& h = f.hold;
    auto& a = *f.owners[0];
    auto& b = *f.owners[1];
    CHECK(!h.pages_held({f.backing.data(), 1}, f.movers[0], f.movers[1], a, b));
    CHECK(!h.pages_held(f.backing, f.movers[0], f.movers[1], a, a));
    CHECK(!h.pages_held(f.backing, f.movers[0], f.movers[1], b, a));
    CHECK(!h.pages_held(f.backing, f.movers[0], other.movers[1], a, b));
    CHECK(!h.pages_held(f.backing, f.movers[0], f.movers[1], a, *other.owners[1]));
    CHECK(h.fill_held_pages(a, *other.owners[1], [](std::size_t, tiers::Backing&) {
        return RAD_OK;
    }) == RAD_E_STATE);
    CHECK(!h.pages_held(f.backing, f.movers[0], f.movers[1], a, *other.owners[1]));
    p.owner = other.hold.token(1);
    CHECK(!f.keep());
    p = saved;
    p.complete = false;
    CHECK(!f.keep());
    p = saved;
    p.visible = true;
    CHECK(!f.keep() && !f.post());
    f.backing[0].visible = true;
    CHECK(!f.post());  // Both flags set still cannot switch a tracked fill to credit.
    f.backing[0].visible = false;
    p = saved;
    --p.held;
    CHECK(!f.keep());
    p = saved;
    p.live.inputs[0].base = f.backing[0].live.store.base;
    CHECK(!f.keep());
    p = saved;
    ++f.movers[1].workers;
    CHECK(!f.keep());
    --f.movers[1].workers;
    f.movers[1].store.base += page;
    CHECK(!f.keep());
    f.movers[1].store = saved.live.store;
    REQUIRE(f.release());
    REQUIRE(b.published() && !b.serving_ready());
    CHECK(!f.keep() && !h.loader_done(sweep) && f.host.view()->generation == before);
    REQUIRE(f.finish() && f.clear());
    REQUIRE(other.release() && other.finish() && other.clear());
}

TEST(threaded_pages_held_refuse_tracker_bound_to_another_mover) {
    HeldFixture f;
    REQUIRE(f.prepare(false, true));
    const auto before = f.host.view()->generation;
    CHECK(!f.keep() && !f.post() && !f.hold.loader_done(sweep));
    CHECK(f.host.view()->generation == before);
    REQUIRE(f.release() && f.finish() && f.clear());
}

TEST(threaded_pages_held_refuse_corrupt_frozen_input_and_false_retirement) {
    HeldFixture f;
    REQUIRE(f.prepare(true));  // Fill and proof agree, the tracker has a different address.
    const auto before = f.host.view()->generation;
    CHECK(!f.keep() && !f.post() && !f.hold.loader_done(sweep));
    REQUIRE(f.release());
    CHECK(!f.finish() && f.hold.granted() && !f.hold.active());
    CHECK(!f.keep() && !f.finish() && f.host.view()->generation == before);
    // No exact free for the corrupted freeze. Leave the synthetic grant outstanding.
}

TEST(threaded_pages_held_refuse_short_partition_at_each_boundary) {
    for (int step = 0; step < 3; ++step) {
        HeldFixture f;
        REQUIRE(f.prepare() && f.hold.checkpoint(0, false));
        if (step > 0) REQUIRE(f.keep());
        if (step > 1) REQUIRE(f.hold.loader_done(sweep));
        // Simulate an erroneous independent callback on the second rank.
        const auto view = f.host.view();
        REQUIRE(view->reservations.size() == 1);
        const auto& r = view->reservations.front();
        REQUIRE(f.host.release_unused({r.session, r.id, 1, Kind::Pageable, 1, "unexpected"}));
        const auto generation = f.host.view()->generation;
        CHECK(!f.keep() && !f.hold.loader_done(sweep) && !f.hold.start());
        CHECK(f.host.view()->generation == generation && f.hold.granted());
        REQUIRE(f.release() && f.finish() && f.clear());
    }
}

TEST(threaded_pages_held_cancel_before_sweep_and_refuse_reuse) {
    HeldFixture f;
    REQUIRE(f.prepare() && f.keep());
    std::size_t abandoned = 0;
    REQUIRE(f.host.stop(&abandoned) && abandoned == 1);
    const auto before = f.host.view();
    CHECK(!f.keep() && !f.hold.loader_done(sweep) && !f.hold.start());
    REQUIRE(f.release());
    f.frees[0].last_use = false;
    CHECK(!f.finish() && f.hold.granted() && f.host.view()->generation == before->generation);
    f.frees[0].last_use = true;
    REQUIRE(f.finish() && f.clear());
    CHECK(!f.keep() && !f.post() && !f.hold.loader_done(sweep));
}

TEST(threaded_pages_bad_price_or_changed_capture) {
    Fixture invalid;
    invalid.request.ranks[1].pageable = 1;
    CHECK(!invalid.open() && !invalid.hold.granted());
    CHECK(!invalid.hold.open([&](RankSession& owner, SessionId sid) {
        return owner.open(invalid.request, invalid.bindings, invalid.source, sid);
    }).admission.ok);
    REQUIRE(invalid.hold.finish(false, false, {}) && invalid.clear());

    Fixture changed;
    CHECK(!changed.open(true) && changed.hold.granted() && !changed.hold.active());
    CHECK(!changed.hold.loader_done(sweep) && !changed.hold.finish(true, true, empty));
    REQUIRE(changed.finish() && changed.clear());

    Fixture private_job;
    private_job.request.private_threaded_commit = true;
    CHECK(!private_job.open() && private_job.clear());
}
}  // namespace

RAD_TEST_MAIN()
