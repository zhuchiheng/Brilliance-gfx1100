/* brt_live_pins_test.cpp -- BRT's pin reading (win/brt/live_pins.h) on scripted counters, no GPU.
 *
 * adapter_*  the adapter on fake counter reads: unavailable and malformed accounts, the capture
 *            ticket, readings that change between captures, exact raw values and the library
 *            allowance boundary passed through raw. No backend, no process state.
 * host_*     the same readings through Host::admit_live on a fake platform and a fake LiveSource,
 *            so the refusal codes and the Capacity they reach are the runtime host's own.
 * process_*  the real bridge (core/device/dispatch.cpp, device_pin_counters) in its own ctest
 *            process: inactive before any device access, without reaching the device gate, and
 *            inactive on the host backend. The device is reached only through dev_host_only, so HIP
 *            is never asked.
 */
#include "rad_test.h"
#include "brt/brt.h"
#include "brt/live_pins.h"
#include "device/device.h"
#include "device/pin_ledger.h"

#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace {
namespace brt = brl::brt;
namespace hb = rad::hb;

constexpr std::int64_t kMiB = std::int64_t{1} << 20;
constexpr std::int64_t kGiB = std::int64_t{1} << 30;
constexpr std::int64_t kAllowance = rad::kPinMarginBytes;

brt::CaptureAsk ask_for(std::uint64_t id, std::uint64_t epoch = 7) {
    brt::CaptureAsk a;
    a.ticket.id = id;
    a.ticket.epoch = epoch;
    return a;
}

rad::PinCounters active(std::int64_t engine, std::int64_t lib, std::int64_t allowance = kAllowance) {
    rad::PinCounters c;
    c.active = true;
    c.engine = engine;
    c.lib = lib;
    c.allowance = allowance;
    return c;
}

bool is_unknown(const hb::Bytes& b) { return b.state == hb::State::Unknown; }
bool is_known(const hb::Bytes& b, std::int64_t v) { return b.state == hb::State::Known && b.v == v; }

/* A stale output, so every case shows the adapter overwrites it rather than leaving old figures. */
brt::LivePins stale() {
    brt::LivePins p;
    p.ticket = {99, 99};
    p.engine = hb::Bytes::known(123);
    p.lib = hb::Bytes::known(456);
    return p;
}

/* A scripted counter read: returns each reading in turn (the last one repeats) and counts calls. */
struct Script {
    std::vector<rad::PinCounters> readings;
    int calls = 0;
    rad::PinCounters operator()() {
        const std::size_t i = std::min<std::size_t>(static_cast<std::size_t>(calls), readings.size() - 1);
        ++calls;
        return readings[i];
    }
};

}  // namespace

/* ------------------------------------------------------------------ the adapter */

TEST(adapter_unavailable_reads_unknown_never_zero) {
    /* Not the active native backend: whatever the copy carries, no figure is reported. */
    rad::PinCounters zeros;            /* inactive, as a non-native backend leaves it */
    rad::PinCounters inactive_zero;    /* inactive with zeros written: still not a reading */
    inactive_zero.engine = 0;
    inactive_zero.lib = 0;
    inactive_zero.allowance = kAllowance;
    rad::PinCounters inactive_junk;    /* inactive with plausible figures: still not a reading */
    inactive_junk.engine = 5 * kGiB;
    inactive_junk.lib = 3 * kMiB;
    inactive_junk.allowance = kAllowance;
    CHECK(!zeros.active);
    CHECK_EQ(zeros.engine, std::int64_t{-1});
    CHECK_EQ(zeros.lib, std::int64_t{-1});
    for (const rad::PinCounters& raw : {zeros, inactive_zero, inactive_junk}) {
        brt::LivePins out = stale();
        std::string why;
        CHECK(brt::live_pins_from(ask_for(3), raw, &out, &why));
        CHECK(out.ticket == ask_for(3).ticket);
        CHECK(is_unknown(out.engine));
        CHECK(is_unknown(out.lib));
        CHECK(why.empty());
    }
}

TEST(adapter_malformed_account_is_refused_with_no_figure) {
    struct Bad { rad::PinCounters raw; const char* says; };
    const std::int64_t lo = std::numeric_limits<std::int64_t>::min();
    const Bad bad[] = {
        {active(-1, 0), "engine pin count reads -1"},
        {active(lo, 0), "engine pin count reads"},
        {active(0, -1), "library pin count reads -1"},
        {active(4 * kGiB, lo), "library pin count reads"},
        {active(0, 0, 0), "allowance reads 0"},
        {active(0, 0, -1), "allowance reads -1"},
        {active(0, 0, kAllowance - 1), "allowance reads"},
        {active(0, 0, kAllowance + 1), "allowance reads"},
    };
    for (const Bad& b : bad) {
        brt::LivePins out = stale();
        std::string why;
        CHECK(!brt::live_pins_from(ask_for(4), b.raw, &out, &why));
        CHECK(has(why, b.says));
        CHECK(out.ticket == brt::CaptureTicket{});   /* no ticket: it cannot pass as this capture's */
        CHECK(is_unknown(out.engine));
        CHECK(is_unknown(out.lib));
    }
}

TEST(adapter_ticket_is_required_and_stamped) {
    Script s{{active(1 * kMiB, 0)}};
    std::string why;
    /* No ticket: refused, and the counters are not read for it. */
    brt::LivePins out = stale();
    CHECK(!brt::read_live_pins(ask_for(0), &out, &why, s));
    CHECK(has(why, "no capture ticket"));
    CHECK_EQ(s.calls, 0);
    CHECK(is_unknown(out.engine) && is_unknown(out.lib));
    /* No output: refused, not read. */
    why.clear();
    CHECK(!brt::read_live_pins(ask_for(5), nullptr, &why, s));
    CHECK(has(why, "no LivePins"));
    CHECK_EQ(s.calls, 0);
    /* A capture: the output carries exactly its ticket, epoch included, over a stale one. */
    out = stale();
    CHECK(brt::read_live_pins(ask_for(5, 11), &out, &why, s));
    CHECK_EQ(s.calls, 1);
    CHECK(out.ticket == ask_for(5, 11).ticket);
    CHECK(!(out.ticket == ask_for(5, 12).ticket));
    CHECK(is_known(out.engine, 1 * kMiB));
}

TEST(adapter_changing_readings_are_read_anew_for_each_capture) {
    /* The account moves between captures (a pin made, a library report, a release); each capture
     * gets the reading taken for it, once, and none is carried over. */
    Script s{{active(1 * kGiB, 0), active(3 * kGiB, 64 * kMiB), active(2 * kGiB, 0), rad::PinCounters{}}};
    std::string why;
    brt::LivePins a, b, c, d;
    CHECK(brt::read_live_pins(ask_for(1, 1), &a, &why, s));
    CHECK(brt::read_live_pins(ask_for(2, 1), &b, &why, s));
    CHECK(brt::read_live_pins(ask_for(3, 2), &c, &why, s));
    CHECK(brt::read_live_pins(ask_for(4, 2), &d, &why, s));   /* the backend is no longer readable */
    CHECK_EQ(s.calls, 4);
    CHECK(a.ticket == ask_for(1, 1).ticket && is_known(a.engine, 1 * kGiB) && is_known(a.lib, 0));
    CHECK(b.ticket == ask_for(2, 1).ticket && is_known(b.engine, 3 * kGiB) && is_known(b.lib, 64 * kMiB));
    CHECK(c.ticket == ask_for(3, 2).ticket && is_known(c.engine, 2 * kGiB) && is_known(c.lib, 0));
    /* Never the previous capture's figures when the read stops answering. */
    CHECK(d.ticket == ask_for(4, 2).ticket && is_unknown(d.engine) && is_unknown(d.lib));
}

TEST(adapter_exact_raw_values_pass_through) {
    const std::int64_t hi = std::numeric_limits<std::int64_t>::max();
    const std::int64_t values[] = {0, 1, 4095, 4096, 4097, kMiB + 1, 22 * kGiB + 12345, 97 * kGiB, hi - 1, hi};
    for (std::int64_t e : values)
        for (std::int64_t l : {std::int64_t{0}, std::int64_t{1}, std::int64_t{72 * 1024}, e}) {
            brt::LivePins out = stale();
            std::string why;
            CHECK(brt::live_pins_from(ask_for(8), active(e, l), &out, &why));
            CHECK(is_known(out.engine, e));   /* no rounding to pages, no clamp */
            CHECK(is_known(out.lib, l));
        }
}

TEST(adapter_lib_is_reported_raw_across_the_allowance_boundary) {
    /* The live pin path charges only lib past its allowance (PinLedger::lib_excess); the reading
     * is the raw reported lib, and Ledger::reserve runs both rules on it itself. */
    const std::int64_t libs[] = {0, 1, kAllowance - 1, kAllowance, kAllowance + 1, 2 * kAllowance, 3 * kAllowance + 7};
    for (std::int64_t lib : libs) {
        rad::PinLedger ledger{0, 0, kAllowance};
        ledger.engine = 10 * kGiB;
        ledger.lib = lib;
        rad::PinCounters raw = active(ledger.engine, ledger.lib, ledger.allowance);
        brt::LivePins out;
        std::string why;
        CHECK(brt::live_pins_from(ask_for(9), raw, &out, &why));
        CHECK(is_known(out.lib, lib));                   /* raw, never lib_excess */
        CHECK(is_known(out.engine, 10 * kGiB));          /* never charged(): no excess folded in */
        if (lib <= kAllowance) CHECK_EQ(ledger.lib_excess(), std::int64_t{0});
        else CHECK_EQ(ledger.lib_excess(), lib - kAllowance);
    }
    /* lib == 0: no tracked library pins. A Known 0, which claims nothing about libr4d's unreported
     * mailboxes; the allowance in the live path still stands for them. */
    brt::LivePins zero;
    std::string why;
    CHECK(brt::live_pins_from(ask_for(10), active(0, 0), &zero, &why));
    CHECK(is_known(zero.lib, 0));
    CHECK(why.empty());
}

/* ------------------------------------------------------------------ through the runtime host */

namespace {

struct OkPlatform final : brt::Platform {
    bool claim_instance(std::string*) override { return true; }
    void release_instance() override {}
    bool freeze_process(const brt::Selection&, std::string*) override { return true; }
    void thaw_process() override {}
};

/* A LiveSource whose read_pins is the adapter on scripted counters; the other readings are filled
 * for the ticket and carry no claim (the cases below look at the capture, not the grant). */
struct PinsSource final : brt::LiveSource {
    Script script;
    bool read_machine(const brt::CaptureAsk& ask, brt::LiveMachine* out, std::string*) override {
        out->ticket = ask.ticket;
        return true;
    }
    bool read_pins(const brt::CaptureAsk& ask, brt::LivePins* out, std::string* why) override {
        return brt::read_live_pins(ask, out, why, script);
    }
    bool read_job_room(const brt::CaptureAsk& ask, brt::LiveJobRoom* out, std::string*) override {
        out->ticket = ask.ticket;
        out->room = hb::Bytes::unbounded();
        return true;
    }
    bool read_cards(const brt::CaptureAsk& ask, brt::LiveCards* out, std::string*) override {
        out->ticket = ask.ticket;
        return true;
    }
};

brt::Request host_only_request() {
    brt::Request req;
    req.what = "brt_live_pins_test";
    brt::RankNeed n;
    n.rank = 0;
    n.card = -1;
    n.pinned = 1 * kMiB;
    req.ranks.push_back(n);
    return req;
}

}  // namespace

TEST(host_unavailable_pins_refuse_unknown_pins) {
    OkPlatform p;
    brt::Host h(p);
    std::string why;
    REQUIRE(h.start(brt::parse_selector(nullptr), &why));
    const brt::SessionId s = h.open_session(&why);
    REQUIRE(s != 0);
    PinsSource src;
    src.script.readings = {rad::PinCounters{}};
    const brt::LiveAdmission a = h.admit_live(s, host_only_request(), src);
    CHECK(!a.admission.ok);
    CHECK_EQ(a.admission.code, std::string("unknown-pins"));
    CHECK_EQ(a.reading, std::string("pins"));
    CHECK(!a.captured);
    CHECK_EQ(src.script.calls, 1);
    CHECK(h.stop());
}

TEST(host_malformed_pins_refuse_capture_failed) {
    OkPlatform p;
    brt::Host h(p);
    std::string why;
    REQUIRE(h.start(brt::parse_selector(nullptr), &why));
    const brt::SessionId s = h.open_session(&why);
    REQUIRE(s != 0);
    PinsSource src;
    src.script.readings = {active(-4096, 0)};
    const brt::LiveAdmission a = h.admit_live(s, host_only_request(), src);
    CHECK(!a.admission.ok);
    CHECK_EQ(a.admission.code, std::string("capture-failed"));
    CHECK_EQ(a.reading, std::string("pins"));
    CHECK(has(a.admission.text, "never negative"));
    CHECK(!a.captured);
    CHECK(h.stop());
}

TEST(host_active_pins_reach_the_capacity_exactly_and_per_capture) {
    OkPlatform p;
    brt::Host h(p);
    std::string why;
    REQUIRE(h.start(brt::parse_selector(nullptr), &why));
    const brt::SessionId s = h.open_session(&why);
    REQUIRE(s != 0);
    PinsSource src;
    src.script.readings = {active(6 * kGiB + 4097, kAllowance + 1), active(7 * kGiB, 0)};
    const brt::LiveAdmission first = h.admit_live(s, host_only_request(), src);
    CHECK(first.captured);
    CHECK_EQ(first.capacity.engine_pinned, 6 * kGiB + 4097);
    CHECK_EQ(first.capacity.lib_pinned, kAllowance + 1);   /* raw, the ledger runs the allowance rule */
    const brt::LiveAdmission second = h.admit_live(s, host_only_request(), src);
    CHECK(second.captured);
    CHECK(!(second.ticket == first.ticket));
    CHECK_EQ(second.capacity.engine_pinned, 7 * kGiB);
    CHECK_EQ(second.capacity.lib_pinned, std::int64_t{0});
    CHECK_EQ(src.script.calls, 2);
    h.stop();
    h.retire_session(s);
}

/* ------------------------------------------------------------------ the real bridge (own process) */

/* ctest entry brt_live_pins_process: nothing before this case reaches the device. */
TEST(process_bridge_is_inactive_without_selecting_and_on_the_host_backend) {
    const char* sel = std::getenv(brt::kSelectorEnv);
    if (sel && *sel) SKIP("BRL_BRT_PRIVATE_IMPL is set; this case needs the reference default");
    if (brt::device_reached()) SKIP("the device was reached before this case; run it in its own process");
    /* Before any device access: inactive, and asking selected nothing and reached no gate. */
    const rad::PinCounters before = rad::device_pin_counters();
    CHECK(!before.active);
    CHECK_EQ(before.engine, std::int64_t{-1});
    CHECK_EQ(before.lib, std::int64_t{-1});
    CHECK(!brt::device_reached());
    brt::LivePins out = stale();
    std::string why;
    CHECK(brt::read_live_pins(ask_for(21), &out, &why));
    CHECK(out.ticket == ask_for(21).ticket && is_unknown(out.engine) && is_unknown(out.lib));
    CHECK(!brt::device_reached());
    /* The host backend, HIP never asked: still inactive, never zeros. */
    rad::dev_host_only();
    CHECK(rad::device_is_host());
    CHECK(brt::device_reached());
    const rad::PinCounters host = rad::device_pin_counters();
    CHECK(!host.active);
    CHECK_EQ(host.engine, std::int64_t{-1});
    CHECK_EQ(host.lib, std::int64_t{-1});
    out = stale();
    CHECK(brt::read_live_pins(ask_for(22), &out, &why));
    CHECK(out.ticket == ask_for(22).ticket && is_unknown(out.engine) && is_unknown(out.lib));
}

RAD_TEST_MAIN()
