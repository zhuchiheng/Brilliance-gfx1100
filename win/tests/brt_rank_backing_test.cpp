/* C++20 CPU only. Deterministic synthetic allocator and metadata cases for
 * private TP2 Mover RAM store, retained relay inputs and DirectFile bounce
 * backing evidence and lifetime. No GPU, file payload, OS calls or ledger grant.
 * Add to _brt_rank_tests for the shared test main. */
#include "rad_test.h"
#include "brt/rank_backing.h"

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
namespace tiers = brl::brt::rank_tiers;
namespace backing = brl::brt::rank_backing;
using backing::Range;
using backing::Size;
constexpr Size page = backing::block;
constexpr Size kib = Size{1} << 10;
constexpr Size mib = rad::kMiB;

struct SynthState {
    std::mutex mu;
    std::uintptr_t next_addr = 64 * mib;
    int alloc_calls = 0;
    int free_calls = 0;
    int bad_frees = 0;
    int bad_align = 0;
    int fail_on_call = 0;
    std::uintptr_t force_addr = 0;
    std::map<std::uintptr_t, std::size_t> live;
    std::vector<std::pair<std::uintptr_t, std::size_t>> released_log;

    explicit SynthState(std::uintptr_t start = 64 * mib) : next_addr(start) {}
};

struct SynthPort {
    SynthState* st = nullptr;

    void* allocate(std::size_t align, std::size_t bytes) const noexcept {
        std::lock_guard<std::mutex> lk(st->mu);
        ++st->alloc_calls;
        if (align != std::size_t(page)) ++st->bad_align;
        if (st->fail_on_call && st->alloc_calls == st->fail_on_call) return nullptr;
        if (st->force_addr) {
            const auto forced = st->force_addr;
            st->force_addr = 0;
            return reinterpret_cast<void*>(forced);
        }
        const auto addr = st->next_addr;
        st->next_addr += bytes + std::size_t(page);
        st->live[addr] = bytes;
        return reinterpret_cast<void*>(addr);
    }

    void release(void* p) const noexcept {
        std::lock_guard<std::mutex> lk(st->mu);
        ++st->free_calls;
        const auto addr = reinterpret_cast<std::uintptr_t>(p);
        const auto it = st->live.find(addr);
        if (it == st->live.end()) {
            ++st->bad_frees;
            return;
        }
        st->released_log.push_back({addr, it->second});
        st->live.erase(it);
    }
};

using Tracker = backing::Tracker<SynthPort>;
static_assert(!std::is_copy_constructible_v<Tracker> && !std::is_move_constructible_v<Tracker>);
#if defined(_WIN32)
static_assert(!std::is_copy_constructible_v<brl::brt::RankBacking> &&
              !std::is_move_constructible_v<brl::brt::RankBacking>);
#endif

// Two-rank directory fixture matching brt_rank_page_test: rank 0 holds 1 MiB
// (aligned), rank 1 holds 1 page ending at unaligned EOF (requiring 1 MiB bounce).
struct Directory {
    RadFileHeader hdr{};
    RadFileEntry entries[2]{};
    RadFilePlane planes[2]{};
    RadEncoding enc = rad_enc_plain(RAD_BF16);

    explicit Directory(bool disk_zero = false) {
        hdr.plane_count = 2;
        hdr.enc_count = 1;
        hdr.data_off = hdr.file_bytes = RAD_ALIGN_POOL;
        for (int i = 0; i < 2; ++i) {
            auto& e = entries[i];
            e.rank = 2;
            e.shape[0] = i ? 3 : (disk_zero ? 1024 : 512);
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
        constexpr Size pool = 256 * mib, device = 16 * mib;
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
};

struct FakeMover {
    Range store{};
    int workers = 4;
    int relay_threads() const { return workers; }
    Size ram_store_bytes() const { return store.bytes; }
    const std::uint8_t* ram_of(rad_weight h) const {
        return h == 1 && store.base ? reinterpret_cast<const std::uint8_t*>(store.base) : nullptr;
    }
};

tiers::Cost make_cost(Size ram, Size input_max, Size bounce, Size fill_max, Size fill_bounce) {
    tiers::Cost c{};
    c.ram = ram;
    c.input_max = input_max;
    c.relay = backing::workers * input_max;
    c.bounce = bounce;
    c.fill_max = fill_max;
    c.fill_bounce = fill_bounce;
    return c;
}

bool same_range(Range a, Range b) { return a.base == b.base && a.bytes == b.bytes; }

TEST(rank_backing_fill_replace_publish_stable_reuse_and_seal) {
    Directory file(false);
    Placement r0, r1;
    r0.init(0, file);
    r1.init(1, file);
    const auto pair = tiers::inspect(r0.rank(), r1.rank(), file, tiers::Phase::Plan);
    REQUIRE(pair);

    SynthState s0(64 * mib);
    SynthState s1(128 * mib);
    Tracker t0(0, (*pair)[0], SynthPort{&s0});
    Tracker t1(1, (*pair)[1], SynthPort{&s1});
    int mover_tag[2]{}, file_tag[2]{};

    REQUIRE(t0.bind(&mover_tag[0], &file_tag[0]));
    REQUIRE(t1.bind(&mover_tag[1], &file_tag[1]));
    REQUIRE(t0.start(0, 2, (*pair)[0].ram) && t0.init_ready(4));
    REQUIRE(t1.start(1, 2, (*pair)[1].ram) && t1.init_ready(2));
    REQUIRE(t0.begin_fill((*pair)[0].ram) && t1.begin_fill((*pair)[1].ram));

    // Rank 0: allocate store, allocate input 0, replace/grow input 0 before publish, add input 1.
    std::uint8_t* ram0 = t0.alloc_store(mib);
    REQUIRE(ram0 != nullptr);
    std::uint8_t* in0_0 = nullptr;
    Size cap0_0 = 0;
    REQUIRE(t0.ensure_input(0, 256 * kib, in0_0, cap0_0) == RAD_OK);
    const auto old_in0_addr = reinterpret_cast<std::uintptr_t>(in0_0);
    REQUIRE(t0.ensure_input(0, mib, in0_0, cap0_0) == RAD_OK);
    CHECK(reinterpret_cast<std::uintptr_t>(in0_0) != old_in0_addr);
    CHECK(cap0_0 == mib && s0.free_calls == 1);
    std::uint8_t* in0_1 = nullptr;
    Size cap0_1 = 0;
    REQUIRE(t0.ensure_input(1, 512 * kib, in0_1, cap0_1) == RAD_OK);
    REQUIRE(t0.end_fill(true, mib));

    // Rank 1: allocate 1-page store, 1-page input 0 and 1 MiB EOF bounce.
    std::uint8_t* ram1 = t1.alloc_store(page);
    REQUIRE(ram1 != nullptr);
    std::uint8_t* in1_0 = nullptr;
    Size cap1_0 = 0;
    REQUIRE(t1.ensure_input(0, page, in1_0, cap1_0) == RAD_OK);
    std::uint8_t* bounce1 = nullptr;
    Size bounce1_cap = 0;
    REQUIRE(t1.ensure_bounce(bounce1, bounce1_cap, mib) == RAD_OK);
    REQUIRE(t1.end_fill(true, page));

    FakeMover fm0{{reinterpret_cast<std::uintptr_t>(ram0), mib}, 4};
    FakeMover fm1{{reinterpret_cast<std::uintptr_t>(ram1), page}, 2};
    const auto p0 = t0.publish(&mover_tag[0], mib, [&](const backing::Published& snap) {
        return tiers::store_matches((*pair)[0], fm0, mib, snap.store);
    });
    const auto p1 = t1.publish(&mover_tag[1], page, [&](const backing::Published& snap) {
        return tiers::store_matches((*pair)[1], fm1, page, snap.store);
    });
    REQUIRE(p0 && p1 && p0->complete && p1->complete);
    CHECK(t0.serving_ready() && t1.serving_ready());

    // Published ranges integrate directly with rank_tiers::disjoint.
    const std::array<tiers::Backing, 2> live{
        p0->backing({256 * mib, 256 * mib}),
        p1->backing({512 * mib, 256 * mib}),
    };
    CHECK(tiers::disjoint(*pair, live));

    // Stable post-publish reuse allocates and frees nothing.
    const int allocs0 = s0.alloc_calls, frees0 = s0.free_calls;
    const int allocs1 = s1.alloc_calls, frees1 = s1.free_calls;
    REQUIRE(t0.ensure_input(0, 512 * kib, in0_0, cap0_0) == RAD_OK);
    REQUIRE(t0.ensure_input(1, 256 * kib, in0_1, cap0_1) == RAD_OK);
    REQUIRE(t1.ensure_bounce(bounce1, bounce1_cap, mib) == RAD_OK);
    CHECK(s0.alloc_calls == allocs0 && s0.free_calls == frees0);
    CHECK(s1.alloc_calls == allocs1 && s1.free_calls == frees1);

    // Cannot seal while Mover/DirectFile remain attached.
    CHECK(!t0.seal(true) && !t0.sealed());

    // Teardown releases every live allocation and detaches Mover then DirectFile.
    REQUIRE(t0.free_store(ram0) && !ram0);
    REQUIRE(t0.free_input(0, in0_0, cap0_0) && !in0_0 && !cap0_0);
    REQUIRE(t0.free_input(1, in0_1, cap0_1) && !in0_1 && !cap0_1);
    REQUIRE(t0.detach_mover());
    std::uint8_t* no_bounce0 = nullptr;
    Size no_bounce0_cap = 0;
    REQUIRE(t0.free_bounce(no_bounce0, no_bounce0_cap));
    REQUIRE(t0.detach_file());

    REQUIRE(t1.free_store(ram1) && !ram1);
    REQUIRE(t1.free_input(0, in1_0, cap1_0) && !in1_0 && !cap1_0);
    REQUIRE(t1.detach_mover());
    REQUIRE(t1.free_bounce(bounce1, bounce1_cap) && !bounce1 && !bounce1_cap);
    REQUIRE(t1.detach_file());

    // Must not seal before joins complete.
    CHECK(!t0.seal(false) && !t0.sealed());
    REQUIRE(t0.seal(true) && t1.seal(true));
    const auto rel0 = t0.released();
    const auto rel1 = t1.released();
    CHECK(rel0.joined && rel0.verified_empty && rel0.published && rel0.complete && !rel0.never_bound);
    CHECK(rel1.joined && rel1.verified_empty && rel1.published && rel1.complete && !rel1.never_bound);
    CHECK(same_range(rel0.store, p0->store) && same_range(rel0.bounce, p0->bounce));
    CHECK(same_range(rel0.inputs[0], p0->inputs[0]) && same_range(rel0.inputs[1], p0->inputs[1]));
    CHECK(same_range(rel1.store, p1->store) && same_range(rel1.bounce, p1->bounce));
    CHECK(same_range(rel1.inputs[0], p1->inputs[0]));
    CHECK(s0.live.empty() && s0.bad_frees == 0 && s0.bad_align == 0 && s0.alloc_calls == s0.free_calls);
    CHECK(s1.live.empty() && s1.bad_frees == 0 && s1.bad_align == 0 && s1.alloc_calls == s1.free_calls);
}

TEST(rank_backing_refuses_post_publish_growth_and_new_allocations) {
    // Allow 1 MiB input_max and 1 MiB bounce in cost, but fill only uses 512 KiB
    // on slot 0, nothing on slot 1, and no bounce. Test each post-publish refusal
    // independently from a clean Published state.
    const auto cost = make_cost(mib, mib, mib, 512 * kib, 0);
    for (int kind = 0; kind < 4; ++kind) {
        SynthState st;
        Tracker t(0, cost, SynthPort{&st});
        int mover_tag = 0, file_tag = 0;

        REQUIRE(t.bind(&mover_tag, &file_tag));
        REQUIRE(t.start(0, 2, mib) && t.init_ready(4) && t.begin_fill(mib));
        std::uint8_t* ram = t.alloc_store(mib);
        std::uint8_t* in0 = nullptr;
        Size cap0 = 0;
        REQUIRE(ram && t.ensure_input(0, 512 * kib, in0, cap0) == RAD_OK);
        REQUIRE(t.end_fill(true, mib));
        const auto pub = t.publish(&mover_tag, mib, [](const backing::Published&) { return true; });
        REQUIRE(pub && pub->complete);

        const auto saved_in0 = in0;
        const int allocs = st.alloc_calls, frees = st.free_calls;
        std::uint8_t* in1 = nullptr;
        Size cap1 = 0;
        std::uint8_t* bounce = nullptr;
        Size bounce_cap = 0;

        if (kind == 0) {
            // Attempted growth of slot 0 past published capacity fails closed with buffer intact.
            CHECK(t.ensure_input(0, mib, in0, cap0) == RAD_E_STATE);
            CHECK(in0 == saved_in0 && cap0 == 512 * kib);
        } else if (kind == 1) {
            // Attempted post-publish allocation on empty slot 1 fails closed.
            CHECK(t.ensure_input(1, page, in1, cap1) == RAD_E_STATE);
            CHECK(!in1 && !cap1);
        } else if (kind == 3) {
            CHECK(t.ensure_input(0, page + 1, in0, cap0) == RAD_E_INVAL);
            CHECK(in0 == saved_in0 && cap0 == 512 * kib);
        } else {
            // Attempted post-publish bounce allocation fails closed.
            CHECK(t.ensure_bounce(bounce, bounce_cap, mib) == RAD_E_STATE);
            CHECK(!bounce && !bounce_cap);
        }

        CHECK(t.growth_refused() && !t.serving_ready());
        CHECK(st.alloc_calls == allocs && st.free_calls == frees);

        // Intact published buffers still free cleanly and seal as verified_empty,
        // while complete remains false due to the runtime refusal.
        REQUIRE(t.free_store(ram) && t.free_input(0, in0, cap0) && t.detach_mover());
        REQUIRE(t.free_bounce(bounce, bounce_cap) && t.detach_file());
        REQUIRE(t.seal(true));
        const auto rel = t.released();
        CHECK(rel.verified_empty && rel.published && !rel.complete);
        CHECK(same_range(rel.store, pub->store) && same_range(rel.inputs[0], pub->inputs[0]));
        CHECK(same_range(rel.bounce, Range{}));
        CHECK(st.live.empty() && st.alloc_calls == st.free_calls);
    }
}

TEST(rank_backing_duplicate_bind_or_publish_is_terminal) {
    for (bool bind_twice : {false, true}) {
        SynthState state{};
        Tracker tracker(0, make_cost(0, mib, mib, 0, 0), SynthPort{&state});
        int mover = 0, file = 0;
        REQUIRE(tracker.bind(&mover, &file));
        if (bind_twice) {
            CHECK(!tracker.bind(&mover, &file));
            CHECK(!tracker.start(0, 2, 0));
        } else {
            REQUIRE(tracker.start(0, 2, 0) && tracker.init_ready(2));
            REQUIRE(tracker.begin_fill(0) && tracker.end_fill(true, 0));
            auto verify = [](const backing::Published&) { return true; };
            REQUIRE(tracker.publish(&mover, 0, verify));
            CHECK(!tracker.publish(&mover, 0, verify));
        }
        CHECK(!tracker.serving_ready());
        REQUIRE(tracker.detach_mover() && tracker.detach_file());
        REQUIRE(tracker.seal(true));
        CHECK(!tracker.released().complete);
        CHECK(state.alloc_calls == 0);
    }
}

TEST(rank_backing_failed_initial_bind_cannot_certify_empty) {
    SynthState st;
    int mover = 0;
    for (bool refused : {false, true}) {
        Tracker t(0, make_cost(0, page, 0, 0, 0), SynthPort{&st});
        if (refused) t.refuse_untracked();  // Mover refused before calling bind.
        else CHECK(!t.bind(&mover, &mover));
        CHECK(t.detached());
        CHECK(!t.seal(true) && t.sealed() && !t.seal(true));
        CHECK(!t.released().verified_empty && !t.released().complete);
    }
}

TEST(rank_backing_zero_store_rank_and_never_bound_cancellation) {
    // All-disk zero-store rank: verified absence of store, inputs and bounce.
    const auto zero_cost = make_cost(0, mib, mib, 0, 0);
    SynthState st{};
    Tracker z(0, zero_cost, SynthPort{&st});
    int mover_tag = 0, file_tag = 0;

    REQUIRE(z.bind(&mover_tag, &file_tag));
    REQUIRE(z.start(0, 2, 0) && z.init_ready(2));
    REQUIRE(z.begin_fill(0) && z.end_fill(true, 0));
    const auto pub = z.publish(&mover_tag, 0, [](const backing::Published& s) {
        return !s.store.base && !s.store.bytes && !s.bounce.base && !s.bounce.bytes;
    });
    REQUIRE(pub && pub->complete && pub->held == 0);

    // Post-publish bounce or input allocation on a zero-store rank still fails closed.
    std::uint8_t* b = nullptr;
    Size bcap = 0;
    CHECK(z.ensure_bounce(b, bcap, mib) == RAD_E_STATE);
    CHECK(!b && !bcap && st.alloc_calls == 0);

    std::uint8_t* ram = nullptr;
    REQUIRE(z.free_store(ram) && z.detach_mover() && z.free_bounce(b, bcap) && z.detach_file());
    REQUIRE(z.seal(true));
    CHECK(z.released().verified_empty && !z.released().complete && st.alloc_calls == 0);

    // Never-bound rank cancelled before Mover setup seals empty and refuses later binds.
    Tracker cancelled(1, zero_cost, SynthPort{&st});
    CHECK(!cancelled.seal(false));
    REQUIRE(cancelled.seal(true));
    CHECK(cancelled.released().verified_empty && cancelled.released().never_bound &&
          !cancelled.released().published && !cancelled.released().complete);
    CHECK(!cancelled.bind(&mover_tag, &file_tag));

    // Bound rank whose init failed before init_ready tears down cleanly.
    Tracker init_fail(1, make_cost(mib, mib, 0, page, 0), SynthPort{&st});
    REQUIRE(init_fail.bind(&mover_tag, &file_tag));
    REQUIRE(init_fail.start(1, 2, mib));
    init_fail.fail_start();
    CHECK(!init_fail.begin_fill(mib));
    CHECK(!init_fail.publish(&mover_tag, mib, [](const backing::Published&) { return true; }));
    REQUIRE(init_fail.detach_mover() && init_fail.detach_file());
    REQUIRE(init_fail.seal(true));
    CHECK(init_fail.released().verified_empty && !init_fail.released().never_bound &&
          !init_fail.released().published && !init_fail.released().complete);
}

TEST(rank_backing_partial_fill_failure_oom_and_cleanup) {
    const auto cost = make_cost(mib, mib, mib, page, 0);
    SynthState st{};
    // 1: store, 2: in0 (256 KiB), 3: in0 (512 KiB), 4: bounce (1 MiB), 5: in1 -> OOM!
    st.fail_on_call = 5;
    Tracker t(0, cost, SynthPort{&st});
    int mover_tag = 0, file_tag = 0;

    REQUIRE(t.bind(&mover_tag, &file_tag));
    REQUIRE(t.start(0, 2, mib) && t.init_ready(4) && t.begin_fill(mib));
    std::uint8_t* ram = t.alloc_store(mib);
    REQUIRE(ram != nullptr);
    std::uint8_t* in0 = nullptr;
    Size cap0 = 0;
    REQUIRE(t.ensure_input(0, 256 * kib, in0, cap0) == RAD_OK);
    REQUIRE(t.ensure_input(0, 512 * kib, in0, cap0) == RAD_OK);
    std::uint8_t* bounce = nullptr;
    Size bcap = 0;
    REQUIRE(t.ensure_bounce(bounce, bcap, mib) == RAD_OK);
    std::uint8_t* in1 = nullptr;
    Size cap1 = 0;
    CHECK(t.ensure_input(1, 256 * kib, in1, cap1) == RAD_E_NOMEM);
    CHECK(!in1 && !cap1);

    // Partial fill rollback frees store, leaves in0 and bounce until Mover/DirectFile destruction.
    REQUIRE(t.free_store(ram) && !ram);
    CHECK(!t.end_fill(false, 0));
    CHECK(!t.publish(&mover_tag, mib, [](const backing::Published&) { return true; }));
    CHECK(!t.seal(true));

    // Destructors release remaining scratch and bounce, reconciling all 4 allocations.
    REQUIRE(t.free_input(0, in0, cap0) && t.free_input(1, in1, cap1) && t.detach_mover());
    REQUIRE(t.free_bounce(bounce, bcap) && t.detach_file());
    REQUIRE(t.seal(true));
    const auto rel = t.released();
    CHECK(rel.verified_empty && !rel.published && !rel.complete && !t.corrupt());
    CHECK(st.live.empty() && st.bad_frees == 0 && st.alloc_calls == 5 && st.free_calls == 4);
}

TEST(rank_backing_rejects_misrepresented_frees_leaks_and_corrupt_allocators) {
    const auto cost = make_cost(mib, mib, 0, page, 0);
    int mover_tag = 0, file_tag = 0, other_mover = 0;

    // A. Leaked store on detach cannot fabricate a freed range from Published.
    {
        SynthState st;
        Tracker t(0, cost, SynthPort{&st});
        REQUIRE(t.bind(&mover_tag, &file_tag) && t.start(0, 2, mib) && t.init_ready(2));
        REQUIRE(t.begin_fill(mib));
        std::uint8_t* ram = t.alloc_store(mib);
        std::uint8_t* in0 = nullptr;
        Size cap0 = 0;
        REQUIRE(ram && t.ensure_input(0, page, in0, cap0) == RAD_OK && t.end_fill(true, mib));
        const auto pub = t.publish(&mover_tag, mib, [](const backing::Published&) { return true; });
        REQUIRE(pub);
        REQUIRE(t.free_input(0, in0, cap0));
        CHECK(!t.detach_mover());
        CHECK(!t.detach_file());
        CHECK(!t.seal(true) && t.sealed());
        CHECK(!t.released().verified_empty && same_range(t.released().store, Range{}) && t.corrupt());
    }

    // B. Pre-publish replacement free cannot masquerade as teardown free of the published buffer.
    {
        SynthState st;
        Tracker t(0, cost, SynthPort{&st});
        REQUIRE(t.bind(&mover_tag, &file_tag) && t.start(0, 2, mib) && t.init_ready(2));
        REQUIRE(t.begin_fill(mib));
        std::uint8_t* ram = t.alloc_store(mib);
        std::uint8_t* in0 = nullptr;
        Size cap0 = 0;
        REQUIRE(ram && t.ensure_input(0, page, in0, cap0) == RAD_OK);
        REQUIRE(t.ensure_input(0, 2 * page, in0, cap0) == RAD_OK);  // frees v1, allocates v2
        REQUIRE(t.end_fill(true, mib));
        const auto pub = t.publish(&mover_tag, mib, [](const backing::Published&) { return true; });
        REQUIRE(pub && pub->inputs[0].bytes == 2 * page);
        REQUIRE(t.free_store(ram));
        CHECK(!t.detach_mover());  // leaked v2
        CHECK(!t.detach_file());
        CHECK(!t.seal(true) && t.sealed());
        CHECK(!t.released().verified_empty && same_range(t.released().inputs[0], Range{}));
    }

    // C. Mismatched pointer on free latches corruption permanently.
    {
        SynthState st;
        Tracker t(0, cost, SynthPort{&st});
        REQUIRE(t.bind(&mover_tag, &file_tag) && t.start(0, 2, mib) && t.init_ready(2));
        REQUIRE(t.begin_fill(mib));
        std::uint8_t* ram = t.alloc_store(mib);
        std::uint8_t* bogus = ram + page;
        CHECK(!t.free_store(bogus));
        REQUIRE(t.free_store(ram));
        CHECK(!t.detach_mover());
        CHECK(!t.detach_file());
        CHECK(!t.seal(true) && t.sealed() && t.corrupt());
    }

    // D. Wrong Mover identity or failed verifier blocks publish.
    {
        SynthState st;
        Tracker t(0, cost, SynthPort{&st});
        REQUIRE(t.bind(&mover_tag, &file_tag) && t.start(0, 2, mib) && t.init_ready(2));
        REQUIRE(t.begin_fill(mib));
        std::uint8_t* ram = t.alloc_store(mib);
        std::uint8_t* in0 = nullptr;
        Size cap0 = 0;
        REQUIRE(ram && t.ensure_input(0, page, in0, cap0) == RAD_OK && t.end_fill(true, mib));
        CHECK(!t.publish(&other_mover, mib, [](const backing::Published&) { return true; }));
        CHECK(!t.publish(&mover_tag, mib, [](const backing::Published&) { return true; }));
        REQUIRE(t.free_store(ram) && t.free_input(0, in0, cap0) && t.detach_mover() && t.detach_file());
        REQUIRE(t.seal(true));
        CHECK(t.released().verified_empty && !t.released().published);
    }

    // E. Misaligned or overlapping allocator return latches corruption.
    for (int mode = 0; mode < 2; ++mode) {
        SynthState st;
        Tracker t(0, cost, SynthPort{&st});
        REQUIRE(t.bind(&mover_tag, &file_tag) && t.start(0, 2, mib) && t.init_ready(2));
        REQUIRE(t.begin_fill(mib));
        std::uint8_t* ram = t.alloc_store(mib);
        REQUIRE(ram != nullptr);
        st.force_addr = mode == 0 ? (reinterpret_cast<std::uintptr_t>(ram) + mib + 128)
                                  : reinterpret_cast<std::uintptr_t>(ram);
        std::uint8_t* in0 = nullptr;
        Size cap0 = 0;
        CHECK(t.ensure_input(0, page, in0, cap0) == RAD_E_STATE);
        CHECK(!in0 && !cap0 && t.corrupt());
        REQUIRE(t.free_store(ram));
        CHECK(!t.detach_mover());
        CHECK(!t.detach_file());
        CHECK(!t.seal(true) && t.sealed());
    }

    // F. Out-of-range worker slot, oversized input, and unbudgeted bounce refuse with zero alloc.
    for (int kind = 0; kind < 3; ++kind) {
        SynthState st;
        Tracker t(0, cost, SynthPort{&st});  // bounce == 0
        REQUIRE(t.bind(&mover_tag, &file_tag) && t.start(0, 2, mib) && t.init_ready(2));
        REQUIRE(t.begin_fill(mib));
        std::uint8_t* p = nullptr;
        Size cap = 0;
        if (kind == 0) CHECK(t.ensure_input(2, page, p, cap) == RAD_E_STATE);
        else if (kind == 1) CHECK(t.ensure_input(0, mib + page, p, cap) == RAD_E_SCRATCH);
        else CHECK(t.ensure_bounce(p, cap, mib) == RAD_E_STATE);
        CHECK(!p && !cap && st.alloc_calls == 0);
        REQUIRE(t.detach_mover() && t.detach_file() && t.seal(true));
        CHECK(t.released().verified_empty && !t.released().published);
    }
}

TEST(rank_backing_recycle_during_release_and_replacement) {
    // Keep the old range live until the new owner actually tries to validate
    // its allocation. Signalling from allocate() lets release win the race.
    struct Reuse {
        std::mutex mu;
        std::condition_variable changed;
        bool available = false, contended = false, timeout = false;
        int allocs = 0, frees = 0;
    };
    static thread_local Reuse* observer = nullptr;
    struct ObservedMutex {
        std::mutex mu;
        void lock() {
            if (observer) {
                if (mu.try_lock()) return;  // No contention is a test failure.
                std::lock_guard lk(observer->mu);
                observer->contended = true;
                observer->changed.notify_all();
            }
            mu.lock();
        }
        void unlock() { mu.unlock(); }
    };
    struct Port {
        Reuse* s;
        void* allocate(std::size_t, std::size_t bytes) const noexcept {
            std::lock_guard lk(s->mu);
            ++s->allocs;
            if (bytes == 2 * mib) return reinterpret_cast<void*>(32 * mib);
            return reinterpret_cast<void*>(64 * mib);
        }
        void release(void*) const noexcept {
            std::unique_lock lk(s->mu);
            if (++s->frees != 1) return;
            s->available = true;
            s->changed.notify_all();
            s->timeout = !s->changed.wait_for(lk, std::chrono::seconds(3),
                                              [&] { return s->contended; });
        }
    };
    for (bool bounce : {false, true}) for (bool grow : {false, true}) {
        Reuse state;
        const auto cost = make_cost(0, 2 * mib, bounce ? mib : 0,
                                    bounce ? 0 : mib, bounce ? mib : 0);
        backing::Tracker<Port, ObservedMutex> t(0, cost, Port{&state});
        int mover = 0, file = 0;
        REQUIRE(t.bind(&mover, &file) && t.start(0, 2, 0) && t.init_ready(2));
        REQUIRE(!t.detached() && t.begin_fill(0));
        std::uint8_t *a = nullptr, *b = nullptr;
        Size ac = 0, bc = 0;
        REQUIRE(t.ensure_input(0, mib, a, ac) == RAD_OK);
        const auto original = a;
        bool ok = false;
        std::thread worker([&] {
            ok = grow ? t.ensure_input(0, 2 * mib, a, ac) == RAD_OK : t.free_input(0, a, ac);
        });
        bool available;
        {
            std::unique_lock lk(state.mu);
            available = state.changed.wait_for(lk, std::chrono::seconds(3),
                                                [&] { return state.available; });
        }
        observer = &state;
        const int rc = bounce ? t.ensure_bounce(b, bc, mib) : t.ensure_input(1, mib, b, bc);
        observer = nullptr;
        worker.join();
        REQUIRE(available && ok && !state.timeout && state.contended);
        REQUIRE(rc == RAD_OK && b == original && !t.corrupt());
        REQUIRE(t.end_fill(true, 0));
        REQUIRE(t.publish(&mover, 0, [](const auto&) { return true; }));
        REQUIRE(t.free_input(0, a, ac));
        REQUIRE(bounce ? t.free_bounce(b, bc) : t.free_input(1, b, bc));
        REQUIRE(t.detach_mover() && !t.detached() && t.detach_file() && t.detached());
        CHECK(t.seal(true) && t.released().complete && state.allocs == state.frees);
    }
}

TEST(rank_backing_concurrent_workers_and_bound_validation) {
    // Reject invalid cost parameters and non-TP2 world/rank before binding.
    SynthState bad_st{};
    int mover_tag = 0, file_tag = 0;
    {
        auto c = make_cost(mib, mib, 0, page, 0);
        c.relay -= page;  // mismatch with 8 * input_max
        Tracker bad(0, c, SynthPort{&bad_st});
        CHECK(!bad.bind(&mover_tag, &file_tag));
    }
    {
        Tracker bad(2, make_cost(mib, mib, 0, page, 0), SynthPort{&bad_st});
        CHECK(!bad.bind(&mover_tag, &file_tag));
    }
    {
        Tracker bad(0, make_cost(mib, mib, page, page, 0), SynthPort{&bad_st});
        CHECK(!bad.bind(&mover_tag, &file_tag));  // bounce must be 0 or 1 MiB
    }

    // Concurrent worker fill with per-slot growth, then concurrent post-publish reuse.
    const auto cost = make_cost(mib, mib, mib, 256 * kib, mib);
    SynthState st{};
    Tracker t(0, cost, SynthPort{&st});
    REQUIRE(t.bind(&mover_tag, &file_tag) && t.start(0, 2, mib) && t.init_ready(4));
    REQUIRE(t.begin_fill(mib));

    std::uint8_t* ram = t.alloc_store(mib);
    REQUIRE(ram != nullptr);
    std::array<std::uint8_t*, 4> in_ptrs{};
    std::array<Size, 4> in_caps{};
    std::uint8_t* bounce = nullptr;
    Size bounce_cap = 0;
    std::array<int, 4> rc{};
    int bounce_rc = RAD_E_STATE;

    {
        std::vector<std::thread> th;
        for (int w = 0; w < 4; ++w) {
            th.emplace_back([&, w]() {
                int r = t.ensure_input(w, 64 * kib, in_ptrs[w], in_caps[w]);
                if (r == RAD_OK)
                    r = t.ensure_input(w, (w + 1) * 64 * kib, in_ptrs[w], in_caps[w]);
                if (w == 3 && r == RAD_OK)
                    bounce_rc = t.ensure_bounce(bounce, bounce_cap, mib);
                rc[w] = r;
            });
        }
        for (auto& x : th) x.join();
    }
    for (int w = 0; w < 4; ++w) CHECK(rc[w] == RAD_OK);
    CHECK(bounce_rc == RAD_OK && bounce != nullptr && bounce_cap == mib);
    REQUIRE(t.end_fill(true, mib));

    const auto pub = t.publish(&mover_tag, mib, [](const backing::Published&) { return true; });
    REQUIRE(pub && pub->complete);
    const int allocs_after_pub = st.alloc_calls;
    const int frees_after_pub = st.free_calls;

    {
        std::vector<std::thread> th;
        for (int w = 0; w < 4; ++w) {
            th.emplace_back([&, w]() {
                rc[w] = t.ensure_input(w, 64 * kib, in_ptrs[w], in_caps[w]);
            });
        }
        for (auto& x : th) x.join();
    }
    for (int w = 0; w < 4; ++w) CHECK(rc[w] == RAD_OK);
    CHECK(st.alloc_calls == allocs_after_pub && st.free_calls == frees_after_pub);

    REQUIRE(t.free_store(ram));
    for (int w = 0; w < 4; ++w) REQUIRE(t.free_input(w, in_ptrs[w], in_caps[w]));
    REQUIRE(t.detach_mover());
    REQUIRE(t.free_bounce(bounce, bounce_cap) && t.detach_file());
    REQUIRE(t.seal(true));
    const auto rel = t.released();
    CHECK(rel.verified_empty && rel.complete && same_range(rel.store, pub->store) &&
          same_range(rel.bounce, pub->bounce));
    for (int w = 0; w < 4; ++w) CHECK(same_range(rel.inputs[w], pub->inputs[w]));
    CHECK(st.live.empty() && st.bad_frees == 0 && st.bad_align == 0 &&
          st.alloc_calls == st.free_calls);
}
}  // namespace

RAD_TEST_MAIN()
