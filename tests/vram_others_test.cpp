/* Brilliance: the VRAM other processes hold on the serving cards (core/mem/vram_others.h): the
 * startup report's text and the settle check's verdict, on readings made up here. The live reading
 * (os::gpu_vram_holders) is Windows' and has its own check in os_gpu_test.
 *
 * The case behind it, 2026-11-22: T3 Code held about 720 MiB of the bus-32 R9700 when a four-card
 * Flash-Next server read the card, took about 256 MiB more while it loaded, and the card settled at
 * 7.28 MiB free against 263.45 MiB kept (160 MiB --gpu-headroom-mib, 103.45 MiB for later). The
 * start then failed on "step batch staging: could not reserve 12.43 MiB", naming nobody. */
#include "rad_test.h"

#include "mem/vram_budget.h"
#include "mem/vram_fit.h"
#include "mem/kv.h"
#include "mem/vram_others.h"

#include <string>
#include <vector>

using namespace rad;

static const int64_t MiB = 1024 * 1024;

static VramHolders known(std::vector<VramHolder> p) {
    VramHolders h;
    h.known = true;
    h.procs = std::move(p);
    return h;
}

static const VramHolder kT3{ 19340, "T3 Code (Nightly).exe", 720 * MiB };
static const VramHolder kHold{ 4242, "red-linkhold.exe", 16 * MiB };

TEST(the_holders_text_names_the_largest_first_and_says_none_and_unknown_apart) {
    CHECK_EQ(vram_holders_text(VramHolders{}), std::string("unknown"));
    CHECK_EQ(vram_holders_text(known({})), std::string("none"));
    CHECK_EQ(vram_holders_text(known({ VramHolder{ 7, "x.exe", 0 } })), std::string("none"));
    CHECK_EQ(vram_holders_text(known({ kHold, kT3 })),
             std::string("T3 Code (Nightly).exe (pid 19340) 720.00 MiB, red-linkhold.exe (pid 4242) 16.00 MiB"));
    /* A process that exited between the counters and the snapshot has no name. */
    CHECK_EQ(vram_holders_text(known({ VramHolder{ 99, "", 2 * MiB } })), std::string("a process (pid 99) 2.00 MiB"));
    const VramHolders many = known({ kT3, kHold, VramHolder{ 1, "a.exe", 3 * MiB }, VramHolder{ 2, "b.exe", 1 * MiB } });
    CHECK_EQ(vram_holders_text(many, 2),
             std::string("T3 Code (Nightly).exe (pid 19340) 720.00 MiB, red-linkhold.exe (pid 4242) 16.00 MiB, "
                         "and 2 more (4.00 MiB)"));
    CHECK_EQ(vram_holders_total(many), 740 * MiB);
}

TEST(growth_counts_a_new_process_whole_and_ignores_shrinking_and_unknown_readings) {
    const VramHolders then = known({ kT3, kHold });
    VramHolder t3 = kT3;
    t3.bytes += 256 * MiB;
    VramHolder hold = kHold;
    hold.bytes -= 4 * MiB;
    const VramHolder fresh{ 555, "browser.exe", 40 * MiB };
    const std::vector<VramGrowth> g = vram_holders_grown(then, known({ t3, hold, fresh }));
    REQUIRE_EQ(g.size(), (size_t)2);
    CHECK_EQ(g[0].now.pid, (uint32_t)19340);   /* largest growth first */
    CHECK_EQ(g[0].grew, 256 * MiB);
    CHECK_EQ(g[1].now.pid, (uint32_t)555);
    CHECK_EQ(g[1].grew, 40 * MiB);
    CHECK_EQ(vram_growth_total(g), 296 * MiB);
    CHECK(vram_holders_grown(VramHolders{}, known({ t3 })).empty());
    CHECK(vram_holders_grown(then, VramHolders{}).empty());
}

TEST(the_11_22_four_card_start_is_refused_naming_t3_code) {
    VramHolder t3 = kT3;
    t3.bytes += 256 * MiB;
    /* Settled at 7.28 MiB free with 103.45 MiB kept for later: no room left; the allowance is
     * the engine's own 160 MiB; the warning's "at least 353". */
    const int64_t room = (int64_t)(7.28 * MiB) - (int64_t)(103.45 * MiB);
    const int64_t taken = (int64_t)(256.17 * MiB);   /* 263.45 MiB kept, 7.28 MiB free */
    const VramSettleVerdict v = vram_settle_verdict(3, "0000:20:00.0", room, 160 * MiB, taken, 353,
                                                    known({ kT3, kHold }), known({ t3, kHold }));
    CHECK(v.refuse);
    CHECK_EQ(v.grew, 256 * MiB);
    CHECK(has(v.message, "card 3 (0000:20:00.0): other processes took 256.00 MiB more of its VRAM after "
                         "the budget read the card"));
    CHECK(has(v.message, "leaves 0 B for a kernel's first launch"));
    CHECK(has(v.message, "under the 160.00 MiB this engine needs"));
    CHECK(has(v.message, "T3 Code (Nightly).exe (pid 19340) holds 976.00 MiB now, 256.00 MiB more"));
    CHECK(!has(v.message, "red-linkhold"));   /* it did not grow */
    CHECK(has(v.message, "Close it, or set its graphics preference to another GPU"));
    CHECK(has(v.message, "--gpu-headroom-mib to at least 353"));
    CHECK(has(v.message, "Startup stops here rather than fail on a later allocation"));
}

TEST(two_processes_that_grew_are_both_named) {
    VramHolder t3 = kT3;
    t3.bytes += 100 * MiB;
    const VramHolder fresh{ 555, "browser.exe", 90 * MiB };
    const VramSettleVerdict v = vram_settle_verdict(0, "0000:03:00.0", 10 * MiB, 160 * MiB, 200 * MiB, 310,
                                                    known({ kT3 }), known({ t3, fresh }));
    CHECK(v.refuse);
    CHECK(has(v.message, "T3 Code (Nightly).exe (pid 19340) holds 820.00 MiB now, 100.00 MiB more, "
                         "browser.exe (pid 555) holds 90.00 MiB now, 90.00 MiB more"));
    CHECK(has(v.message, "Close them, or set their graphics preference"));
}

TEST(no_refusal_unless_the_card_is_short_because_of_the_others) {
    VramHolder t3 = kT3;
    t3.bytes += 64 * MiB;
    const VramHolders then = known({ kT3 }), now = known({ t3 });
    /* Not short: the growth came out of the headroom and the allowance is still there. */
    VramSettleVerdict v = vram_settle_verdict(1, "0000:09:00.0", 200 * MiB, 160 * MiB, 64 * MiB, 160, then, now);
    CHECK(!v.refuse);
    CHECK_EQ(v.grew, 64 * MiB);
    CHECK(v.message.empty());
    /* Short, but 200 MiB went missing and they took 64 of it: mostly an allocation the budget does
     * not count, and the earlier warning stands. */
    v = vram_settle_verdict(1, "0000:09:00.0", 50 * MiB, 160 * MiB, 200 * MiB, 270, then, now);
    CHECK(!v.refuse);
    /* Short, and they took half of what went missing: refused. */
    v = vram_settle_verdict(1, "0000:09:00.0", 50 * MiB, 160 * MiB, 128 * MiB, 270, then, now);
    CHECK(v.refuse);
    /* Short, nobody grew. */
    v = vram_settle_verdict(1, "0000:09:00.0", 10 * MiB, 160 * MiB, 250 * MiB, 310, then, then);
    CHECK(!v.refuse);
    CHECK_EQ(v.grew, (int64_t)0);
    /* Short, readings unknown (another platform, or the counters did not answer). */
    v = vram_settle_verdict(1, "0000:09:00.0", 10 * MiB, 160 * MiB, 250 * MiB, 310, VramHolders{}, VramHolders{});
    CHECK(!v.refuse);
    /* A holding at the budget read is never refused by itself: the plan counted it (a second
     * engine on the same cards, upstream's docs/GUIDE.md through 2.4.0, section 8). */
    const VramHolder engine{ 777, "radiance.exe", 28 * 1024 * MiB };
    v = vram_settle_verdict(1, "0000:09:00.0", 300 * MiB, 160 * MiB, 0, 160, known({ engine }), known({ engine }));
    CHECK(!v.refuse);
    v = vram_settle_verdict(1, "0000:09:00.0", 10 * MiB, 160 * MiB, 250 * MiB, 310, known({ engine }),
                            known({ engine }));
    CHECK(!v.refuse);
}

TEST(the_startup_report_lists_every_card_and_is_silent_when_nothing_is_known) {
    const std::vector<int> cards{ 0, 1, 2, 3 };
    const std::vector<std::string> bdfs{ "0000:06:00.0", "0000:03:00.0", "0000:09:00.0", "0000:20:00.0" };
    const std::vector<int64_t> r160(4, 160);
    CHECK_EQ(vram_holders_report(cards, bdfs, std::vector<VramHolders>(4), r160), std::string());
    const std::string none = vram_holders_report(cards, bdfs, { known({}), known({}), known({}), known({}) }, r160);
    CHECK_EQ(none, std::string("VRAM other processes hold on the serving cards: none (card 0 (0000:06:00.0) none; "
                               "card 1 (0000:03:00.0) none; card 2 (0000:09:00.0) none; card 3 (0000:20:00.0) none)"));
    const std::string some =
        vram_holders_report(cards, bdfs, { known({}), known({}), VramHolders{}, known({ kT3, kHold }) }, r160);
    CHECK(has(some, "card 2 (0000:09:00.0) unknown"));
    CHECK(has(some, "card 3 (0000:20:00.0) 736.00 MiB: T3 Code (Nightly).exe (pid 19340) 720.00 MiB, "
                    "red-linkhold.exe (pid 4242) 16.00 MiB"));
    CHECK(has(some, "comes out of the 160 MiB --gpu-headroom-mib, and startup stops naming them"));
    /* Several cards and no card of its own yet: the line says how to keep more on the busy one. */
    CHECK(has(some, "can keep more free on its own with memory.card-headroom-mib, {CARD: MiB}"));
}

/* Brilliance (issue #1): with memory.card-headroom-mib naming one card, the report gives each
 * card's own reserve and no longer suggests the key. One card: no per-card hint. */
TEST(the_startup_report_gives_each_cards_own_reserve) {
    const std::vector<int> cards{ 0, 1 };
    const std::vector<std::string> bdfs{ "0000:03:00.0", "0000:07:00.0" };
    const std::string s = vram_holders_report(cards, bdfs, { known({ kHold }), known({ kT3 }) }, { 160, 1536 },
                                              { false, true });
    CHECK(has(s, "comes out of each card's reserve (card 0 160 MiB, card 1 1536 MiB "
                 "(memory.card-headroom-mib))"));
    CHECK(!has(s, "can keep more free on its own"));
    const std::string one = vram_holders_report({ 0 }, { "0000:03:00.0" }, { known({ kT3 }) }, { 160 });
    CHECK(has(one, "comes out of the 160 MiB --gpu-headroom-mib"));
    CHECK(!has(one, "memory.card-headroom-mib"));
}

/* On a start of several cards the refusal's advice is the card's own reserve, not a headroom that
 * every card would pay. */
TEST(a_multi_card_refusal_names_the_cards_own_reserve) {
    VramHolder t3 = kT3;
    t3.bytes += 1100 * MiB;
    const VramSettleVerdict v = vram_settle_verdict(1, "0000:07:00.0", 10 * MiB, 160 * MiB, 1130 * MiB, 1290,
                                                    known({ kT3 }), known({ t3 }), true);
    CHECK(v.refuse);
    CHECK(has(v.message, "set memory.card-headroom-mib to {1: 1290} to leave other processes that much "
                         "more room on this card alone, while the other cards keep theirs"));
    CHECK(!has(v.message, "--gpu-headroom-mib"));
}

TEST(cards_with_no_address_are_not_read) {
    /* The host backend's cards have no PCI address: nothing is read, everything is unknown, and
     * the engine logs nothing. */
    const std::vector<VramHolders> h = read_vram_holders({ "", "" });
    REQUIRE_EQ(h.size(), (size_t)2);
    CHECK(!h[0].known);
    CHECK(!h[1].known);
    CHECK(read_vram_holders({}).empty());
}

/* ---- issue #22: other processes the free reading did not show ---------------------------------
 *
 * negbie's RX 9070 XT (16 GB, German Windows, iGPU off, so the card at 0000:03:00.0 drives the
 * display), minicpm5-2b-1card on 0.4.6: Windows' counters had dwm.exe 551 MiB, firefox.exe 492 MiB,
 * explorer.exe 152 MiB and others at 1.73 GiB on the card, but the budget's `already held`
 * (capacity - free) was 1.01 GiB, the same as on the tester's other card, where others held
 * 2.55 MiB. Claimable came to 14.43 GiB with an 11.75 GiB cache (8 x 32K, 100% of the worst case),
 * and the cache's backing failed at startup. */
static const int64_t kCap9070 = 16304 * MiB;               /* 15.92 GiB, what the card reports */
static const int64_t kHeld22  = (int64_t)(1.01 * 1024) * MiB;
static VramHolders issue22_display_card(int64_t self) {
    VramHolders h = known({ VramHolder{ 1204, "dwm.exe", 551 * MiB }, VramHolder{ 8812, "firefox.exe", 492 * MiB },
                            VramHolder{ 6640, "explorer.exe", 152 * MiB }, VramHolder{ 9120, "SearchHost.exe", 290 * MiB },
                            VramHolder{ 7004, "ShellExperienceHost.exe", 287 * MiB } });
    h.self = self;
    return h;
}

TEST(issue22_others_hidden_from_the_free_reading_are_counted_on_top) {
    const VramHolders h = issue22_display_card(kHeld22);   /* this process: what the reading covers */
    CHECK_EQ(vram_holders_total(h), 1772 * MiB);           /* 1.73 GiB */
    const VramHeldCall c = vram_held_call(kCap9070, kCap9070 - kHeld22, h);
    CHECK_EQ(c.measured, kHeld22);
    CHECK_EQ(c.own, kHeld22);
    CHECK_EQ(c.others, 1772 * MiB);
    CHECK_EQ(c.hidden, 1772 * MiB);                        /* every byte the others hold */
    CHECK(has(c.why, "so the reading left them out and the 1.73 GiB they hold is counted on top"));
    CHECK(has(c.why, "2.74 GiB counted"));
    /* As an R9700's counters read (disp22's F check): this process at 183 MiB of the 1.04 GiB
     * measured, the rest a driver reserve no counter shows. Still all of the others: what they hold
     * is not shrunk by the reserve. */
    const VramHeldCall r = vram_held_call(kCap9070, kCap9070 - kHeld22, issue22_display_card(183 * MiB));
    CHECK_EQ(r.hidden, 1772 * MiB);
    /* Counters that miss this process altogether see the others beyond the reading too. */
    CHECK_EQ(vram_held_call(kCap9070, kCap9070 - kHeld22, issue22_display_card(0)).hidden, 1772 * MiB);
    /* A lighter desktop, under the reserve: the sizes cannot tell (183 + 703 MiB < 1.01 GiB), but
     * dwm.exe on the card says it drives the display, and all of it is counted. */
    VramHolders light = known({ VramHolder{ 1204, "DWM.exe", 551 * MiB }, VramHolder{ 6640, "explorer.exe", 152 * MiB } });
    light.self = 183 * MiB;
    const VramHeldCall l = vram_held_call(kCap9070, kCap9070 - kHeld22, light);
    CHECK_EQ(l.hidden, 703 * MiB);
    CHECK(has(l.why, "the card drives a display (dwm.exe holds 551.00 MiB of it)"));
    /* The same sizes on a card with no compositor (an app's GPU preference set to a compute card)
     * cannot be told from a reading that includes them: not added. */
    VramHolders app = known({ VramHolder{ 19340, "T3 Code (Nightly).exe", 703 * MiB } });
    app.self = 183 * MiB;
    CHECK_EQ(vram_held_call(kCap9070, kCap9070 - kHeld22, app).hidden, (int64_t)0);
    /* A dwm.exe instance holding nothing on a card (as on every R9700 here) is not a display. */
    VramHolders idle = known({ VramHolder{ 24948, "dwm.exe", 0 }, VramHolder{ 4, "System", 3 * MiB } });
    idle.self = 183 * MiB;
    CHECK_EQ(vram_held_call(kCap9070, kCap9070 - kHeld22, idle).hidden, (int64_t)0);
}

TEST(others_the_free_reading_already_includes_are_not_counted_twice) {
    /* The 11-22 R9700 case: T3 Code's 720 MiB on bus 32 was in the free reading, so measured
     * covers this process plus it. The plan must not shrink. */
    VramHolders h = known({ kT3, kHold });
    h.self = 1024 * MiB;
    const int64_t cap = 32 * 1024 * MiB;
    const int64_t measured = 1024 * MiB + 736 * MiB + 200 * MiB;   /* + what the driver holds for nobody */
    const VramHeldCall c = vram_held_call(cap, cap - measured, h);
    CHECK_EQ(c.hidden, (int64_t)0);
    CHECK(has(c.why, "already covers the 736.00 MiB other processes hold"));
    /* Within the slack, the counters' and the reading's noise adds nothing either. */
    const VramHeldCall s = vram_held_call(cap, cap - (1024 + 736 - 40) * MiB, h);
    CHECK_EQ(s.hidden, (int64_t)0);
    /* And past it, a counter that over-reads this process adds what the others hold, no more. */
    VramHolders tiny = known({ VramHolder{ 77, "dwm.exe", 3 * MiB } });
    tiny.self = 1600 * MiB;
    CHECK_EQ(vram_held_call(cap, cap - 1024 * MiB, tiny).hidden, 3 * MiB);
}

TEST(no_other_process_or_no_counters_changes_nothing) {
    VramHolders none = known({});
    none.self = 900 * MiB;
    const VramHeldCall c = vram_held_call(kCap9070, kCap9070 - kHeld22, none);
    CHECK_EQ(c.hidden, (int64_t)0);
    CHECK_EQ(c.measured, kHeld22);
    CHECK(has(c.why, "no other process holds any of it"));
    const VramHeldCall u = vram_held_call(kCap9070, kCap9070 - kHeld22, VramHolders{});
    CHECK_EQ(u.hidden, (int64_t)0);
    CHECK(u.why.empty());                                  /* unknown: nothing to log */
    CHECK_EQ(vram_held_call(0, 0, issue22_display_card(kHeld22)).hidden, (int64_t)0);
}

/* The #22 card's budget: the same facts with and without the hidden 1.73 GiB. */
static Config issue22_config() {
    Config c;
    c.vram_weights_mib = 0;
    c.vram_kv_mib = 0;
    c.gpu_headroom_mib = 96;
    c.host_pool_mib = 0;
    c.max_seqs = 8;
    c.max_ctx = 32768;
    return c;
}
static VramFacts issue22_facts(int64_t hidden) {
    VramFacts f{};
    f.capacity = kCap9070;
    f.free = kCap9070 - kHeld22 - hidden;   /* the engine takes the hidden part off free */
    f.others_hidden = hidden;
    f.arena = 380 * MiB;
    f.statics = 2662 * MiB;
    f.kv_ceiling = 12032 * MiB;             /* 11.75 GiB: 8 sequences at 32K */
    f.kv_one = 1504 * MiB;
    return f;
}

TEST(issue22_budget_counts_the_larger_figure_and_shrinks_the_cache_to_fit) {
    Config before = issue22_config();
    VramBudget b0;
    CHECK_OK(vram_budget_trial(before, { issue22_facts(0) }, &b0));
    CHECK_EQ(b0.kv, b0.kv_ceiling);                        /* 100% of the worst case, as reported */
    CHECK_EQ(b0.others_hidden, (int64_t)0);
    CHECK(has(b0.report, "measured: driver context, code objects, anything else resident"));

    Config after = issue22_config();
    VramBudget b;
    CHECK_OK(vram_budget_trial(after, { issue22_facts(1772 * MiB) }, &b));
    CHECK_EQ(b.already_held, kHeld22 + 1772 * MiB);
    CHECK_EQ(b.others_hidden, 1772 * MiB);
    CHECK_EQ(b.claimable, b0.claimable - 1772 * MiB);
    /* The cache gives up full-length sequences, not the start: still at least one of them. */
    CHECK(b.kv < b.kv_ceiling);
    CHECK(b.kv >= 1504 * MiB);
    CHECK(after.vram_kv_mib * MiB + after.vram_weights_mib * MiB <= b.claimable);
    CHECK(has(b.report, "1.01 GiB measured + 1.73 GiB other processes hold beyond the free reading"));
    CHECK(has(b.report, "the free reading left them out"));
}

TEST(issue22_a_card_too_full_for_the_fixed_costs_says_what_others_hold) {
    Config c = issue22_config();
    VramBudget b;
    CHECK_EQ(vram_budget_trial(c, { issue22_facts(14 * 1024 * MiB) }, &b), RAD_E_NOMEM);
    CHECK(has(b.report, "other processes hold beyond the free reading"));
}

TEST(issue22_out_of_memory_names_the_other_processes_and_what_to_do) {
    const std::string s = vram_others_nomem_hint({ 0, 1 }, { "0000:03:00.0", "0000:0b:00.0" },
                                                 { issue22_display_card(kHeld22), known({}) });
    CHECK(has(s, "card 0 (0000:03:00.0) 1.73 GiB: dwm.exe (pid 1204) 551.00 MiB"));
    CHECK(!has(s, "card 1"));
    CHECK(has(s, "--max-num-seqs"));
    CHECK(has(s, "graphics preference to another GPU"));
    CHECK(vram_others_nomem_hint({ 0 }, { "0000:03:00.0" }, { known({}) }).empty());
    CHECK(vram_others_nomem_hint({ 0 }, { "0000:03:00.0" }, { VramHolders{} }).empty());
}

struct DisplayCard {
    Config cfg;
    WeightFootprint weights;
    VramFacts facts;
    std::vector<KVGroupInfo> groups{KVGroupInfo{}};
    std::string notice;
    int64_t others;

    DisplayCard(bool qwen, int64_t held) : others(held) {
        cfg.placement = "expert_tiered";
        cfg.gpu_memory_mib = 14336;
        cfg.host_pool_mib = qwen ? 8960 : 6144;
        cfg.max_seqs = 2;
        cfg.max_ctx = qwen ? 65536 : 32768;
        cfg.max_tok = 2048;
        cfg.n_spec = 0;
        weights.routed = true;
        weights.experts = (qwen ? 15503 : 11725) * MiB;
        weights.expert_spare = 68 * MiB;
        weights.expert_unit_max = 2 * MiB;
        weights.expert_layer_max = (qwen ? 388 : 245) * MiB;
        weights.layer_unit_max = 4 * MiB;
        facts.capacity = 16384 * MiB;
        facts.free = facts.capacity - held - (qwen ? 1055 : 1065) * MiB;
        facts.arena = (qwen ? 670 : 777) * MiB;
        facts.staging = (qwen ? 57 : 49) * MiB;
        facts.queue_scratch = 198 * MiB;
        facts.statics = (qwen ? 2601 : 2212) * MiB;
        facts.experts = weights.experts;
        facts.expert_layer_max = qwen ? weights.expert_layer_max : 0;
        facts.expert_floor = expert_vram_floor(weights, cfg.host_pool_mib * MiB);
        facts.lends = true;
        KVGroupInfo group;
        group.decl.dtype = RAD_BF16;
        group.layers = {0};
        group.decl.kind = RAD_KV_LINEAR;
        group.decl.n_head_kv = 1;
        group.decl.state_dim[0] = 512;
        group.decl.state_dim[1] = qwen ? 128000 : 6240;
        groups.push_back(group);
        group.decl.kind = RAD_KV_FULL;
        group.block_size = qwen ? 4 : 16;
        group.bytes_per_block = qwen ? 43840 : 266240;
        groups.push_back(group);
        group.decl.kind = RAD_KV_WINDOW;
        group.block_size = 16;
        group.decl.window = 2048;
        group.bytes_per_block = qwen ? 41600 : 166400;
        groups.push_back(group);
        if (!qwen) {
            group.decl.window = 1024;
            group.bytes_per_block = 1331200;
            groups.push_back(group);
        }
    }

    bool cache(const Config& trial, VramFacts& candidate) const {
        KVManager probe;
        if (probe.plan_groups(groups, trial) < 0) return false;
        candidate.kv_fixed = probe.fixed_bytes();
        candidate.kv_ceiling = probe.ceiling(trial.max_ctx);
        candidate.kv_one = probe.pool_mib_for_tokens(trial.max_ctx, (candidate.kv_ceiling + MiB - 1) / MiB) * MiB;
        return candidate.kv_one > 0;
    }

    int fit(bool disk = true) {
        if (!cache(cfg, facts)) return RAD_E_INVAL;
        return fit_busy_card(cfg, facts, weights, others, disk,
            [&](const Config& trial, VramFacts& candidate) { return cache(trial, candidate); }, &notice);
    }
};

TEST(issue28_busy_display_card_preserves_the_profile_then_uses_bounded_disk) {
    for (bool qwen : {false, true}) {
        for (int held : {0, 1, 4, 5, 8}) {
            DisplayCard card(qwen, held * 1024 * MiB);
            const Config requested = card.cfg;
            CHECK_OK(card.fit());
            VramBudget budget;
            CHECK_OK(vram_budget_trial(card.cfg, {card.facts}, &budget));
            std::fprintf(stderr, "issue28 %s held=%d GiB: %lld x %lld, disk=%d, experts=%lld MiB, KV=%lld MiB\n",
                         qwen ? "Qwen4" : "Inkling", held, (long long)card.cfg.max_seqs,
                         (long long)card.cfg.max_ctx, (int)card.cfg.weights_disk_tier,
                         (long long)(budget.experts / MiB), (long long)(budget.kv / MiB));
            CHECK(budget.experts >= card.facts.expert_floor);
            CHECK(budget.kv >= std::min(card.facts.kv_one, card.facts.kv_ceiling));
            CHECK_EQ(card.cfg.host_pool_mib, requested.host_pool_mib);
            CHECK_EQ(card.cfg.gpu_memory_mib, requested.gpu_memory_mib);
            CHECK_EQ(card.cfg.max_seqs, held <= 1 ? 2 : 1);
            CHECK_EQ(card.cfg.weights_disk_tier, held >= 4);
            CHECK_EQ(card.notice.empty(), held <= 1);
            CHECK_EQ(has(card.notice, "much slower"), held >= 4);
            CHECK(card.cfg.max_ctx >= 16384 && card.cfg.max_ctx <= requested.max_ctx);
            if (held < 8 || !qwen) CHECK_EQ(card.cfg.max_ctx, requested.max_ctx);
        }
    }
}

TEST(issue28_shrinks_slots_before_context_and_context_before_disk) {
    DisplayCard slots(true, 2250 * MiB);
    CHECK_OK(slots.fit());
    CHECK_EQ(slots.cfg.max_seqs, 1);
    CHECK_EQ(slots.cfg.max_ctx, 65536);
    CHECK(!slots.cfg.weights_disk_tier);
    DisplayCard shorter(true, 2600 * MiB);
    CHECK_OK(shorter.fit());
    CHECK_EQ(shorter.cfg.max_seqs, 1);
    CHECK(shorter.cfg.max_ctx >= 16384 && shorter.cfg.max_ctx < 65536);
    CHECK(!shorter.cfg.weights_disk_tier);
    CHECK(has(shorter.notice, "instead of 2 x 65536"));
    ++shorter.cfg.max_ctx;
    CHECK(shorter.cache(shorter.cfg, shorter.facts));
    VramBudget budget;
    CHECK_OK(vram_budget_trial(shorter.cfg, {shorter.facts}, &budget));
    CHECK(budget.experts < shorter.facts.expert_floor ||
          budget.kv < std::min(shorter.facts.kv_one, shorter.facts.kv_ceiling));
}

TEST(issue28_refuses_without_a_safe_tier_and_leaves_requested_limits_intact) {
    DisplayCard reported(true, 4188 * MiB);
    CHECK_OK(reported.fit());
    CHECK_EQ(reported.cfg.max_seqs, 1);
    CHECK_EQ(reported.cfg.max_ctx, 65536);
    CHECK(reported.cfg.weights_disk_tier);
    CHECK(has(reported.notice, "4.09 GiB"));
    CHECK(has(reported.notice, "much slower"));
    DisplayCard incompatible(true, 4188 * MiB);
    incompatible.weights.experts_no_file = incompatible.weights.experts;
    CHECK_EQ(incompatible.fit(), RAD_E_NOMEM);
    for (bool container : {false, true}) {
        DisplayCard card(true, 4188 * MiB);
        if (container) card.cfg.given["--weights-disk-tier"] = "off";
        CHECK_EQ(card.fit(container), RAD_E_NOMEM);
        CHECK_EQ(card.cfg.max_seqs, 2);
        CHECK_EQ(card.cfg.max_ctx, 65536);
        CHECK(!card.cfg.weights_disk_tier);
        CHECK(has(card.notice, "4.09 GiB"));
        CHECK(has(card.notice, "16384 tokens"));
        CHECK(has(card.notice, "Close GPU-heavy apps"));
    }
    DisplayCard full(true, 10 * 1024 * MiB);
    full.cfg.max_ctx = 8192;
    CHECK_EQ(full.fit(), RAD_E_NOMEM);
    CHECK(has(full.notice, "8192 tokens"));
}

RAD_TEST_MAIN()
