/* Private class F check. Discover with radiance --list-cards under the four-bus
 * lease, then expose only the unique bus 3 device to this fresh process. */
#include "rad_internal.h"
#include "device/device.h"
#include "brt/native_card.h"
#include "brt/runtime.h"

#include <windows.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
namespace brt = brl::brt;
namespace hb = rad::hb;
constexpr int bus = 3;

void require(bool ok, const std::string& reason) {
    if (!ok) throw std::runtime_error(reason);
}

void checked(hipError_t rc, const char* call) {
    if (rc != hipSuccess)
        throw std::runtime_error(std::string(call) + " failed HIP " + std::to_string(static_cast<int>(rc)));
}

int current() {
    int device = -1;
    checked(hipGetDevice(&device), "hipGetDevice");
    return device;
}

bool known(hb::Bytes bytes) {
    return bytes.state == hb::State::Known && bytes.v >= 0;
}

void floor_check() {
    const auto avail = brt::WindowsMachineOs{}.memory().avail;
    std::cout << "available=" << avail << '\n';
    require(avail >= hb::kDefaultHostFloor, "Available missing or below the host floor");
}

LUID identity(int device) {
    hipDeviceProp_t props{};
    checked(hipGetDeviceProperties(&props, device), "hipGetDeviceProperties");
    LUID luid{};
    static_assert(sizeof luid == sizeof props.luid);
    std::memcpy(&luid, props.luid, sizeof luid);
    std::cout << "hip_luid_high=" << luid.HighPart << " low=" << luid.LowPart
              << " node_mask=" << props.luidDeviceNodeMask << '\n';
    require((luid.HighPart || luid.LowPart) && !props.integrated && props.luidDeviceNodeMask <= 1,
            "invalid discrete HIP identity");
    return luid;
}

/* Require complete evidence in this observer even though the reader permits
 * absent figures. Derive the expected bytes independently of live_card_room. */
void check_samples(const brt::CardSamples& sample, hb::Bytes room) {
    const auto& hip = sample.hip;
    const auto& before = sample.dxgi_before;
    const auto& after = sample.dxgi_after;
    std::cout << "in_call hip_answered=" << hip.answered << " hip_free=" << hip.free_bytes
              << " hip_total=" << hip.total_bytes << " before_answered=" << before.answered
              << " before_budget=" << before.budget << " before_usage=" << before.usage
              << " after_answered=" << after.answered << " after_budget=" << after.budget
              << " after_usage=" << after.usage << '\n';
    require(hip.answered && hip.total_bytes && hip.total_bytes <= INT64_MAX && hip.free_bytes <= hip.total_bytes,
            "missing or invalid in-call HIP reading");
    const auto local_room = [](const brt::DxgiLocal& local) {
        require(local.answered && local.budget && local.budget <= INT64_MAX && local.usage <= INT64_MAX,
                "missing or invalid in-call DXGI reading");
        return local.budget - (std::min)(local.budget, local.usage);
    };
    const auto first = local_room(before);
    const auto last = local_room(after);
    const auto expected = (std::min)(hip.free_bytes, (std::min)(first, last));
    const bool agrees = known(room) && static_cast<std::uint64_t>(room.v) == expected;
    std::cout << "before_room=" << first << " after_room=" << last
              << " expected_room=" << expected << " agrees=" << agrees << '\n';
    require(agrees, "combined room differs from the in-call minimum");
}

/* Keep the independent later readings as evidence of change across instants.
 * Only the in-call samples above can establish agreement for this capture. */
void corroborate(int device, LUID initial) {
    using Microsoft::WRL::ComPtr;
    const LUID luid = identity(device);
    require(luid.HighPart == initial.HighPart && luid.LowPart == initial.LowPart, "HIP LUID changed");
    ComPtr<IDXGIFactory4> factory;
    ComPtr<IDXGIAdapter3> adapter;
    require(SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) && factory, "CreateDXGIFactory1 failed");
    require(SUCCEEDED(factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter))) && adapter,
            "EnumAdapterByLuid failed");
    DXGI_QUERY_VIDEO_MEMORY_INFO local{};
    require(SUCCEEDED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local)),
            "DXGI LOCAL query failed");
    require(current() == device, "wrong current device before separate HIP reading");
    std::size_t free_bytes = 0, total = 0;
    checked(hipMemGetInfo(&free_bytes, &total), "hipMemGetInfo");
    std::cout << "separate hip_free=" << free_bytes << " hip_total=" << total
              << " local_budget=" << local.Budget << " local_usage=" << local.CurrentUsage << '\n';
    require(total && free_bytes <= total && total <= INT64_MAX && local.Budget &&
            local.Budget <= INT64_MAX && local.CurrentUsage <= INT64_MAX, "invalid independent capacity");
}

/* Observe the first call *inside* read_live_machine, before it reads any
 * dynamic figure. read_live_cards publishes samples only on full success.
 * Forward every OS call to the same real implementation as the default. */
struct ObservedMachine final : brt::MachineOs {
    explicit ObservedMachine(const brt::CardReadTrace& t) : trace(t) {}
    const brt::CardReadTrace& trace;
    brt::WindowsMachineOs windows;
    unsigned starts = 0, memories = 0, commits = 0, jobs = 0;
    bool hip_at_start = false;

    std::uint64_t now_ns() override {
        ++starts;
        hip_at_start = !trace.restore_failed && trace.samples.size() == 1 && trace.samples.front().hip.answered;
        if (!hip_at_start || memories || commits || jobs)
            throw std::runtime_error("machine reading did not start after a completed HIP sample");
        return windows.now_ns();
    }
    brt::MemReading memory() override { ++memories; return windows.memory(); }
    std::int64_t process_commit() override { ++commits; return windows.process_commit(); }
    brt::JobReading job() override { ++jobs; return windows.job(); }
};

void observe(brt::Host& host, int device, const std::string& bdf, LUID luid, const hb::Snapshot& process,
             std::uint64_t id, bool mismatch, std::uint64_t& last_stamp) {
    std::string plan = bdf;
    if (mismatch) plan.back() = plan.back() == '0' ? '1' : '0';  // valid different function, same bus
    const brt::CaptureAsk ask{{id, host.live_epoch()}, {bus}};  // local reader tags only
    std::cout << "read=" << id << " epoch=" << ask.ticket.epoch << " plan=" << plan
              << " mismatch=" << mismatch << '\n';
    auto probe = brt::make_native_card_probe(device, plan);
    require(probe != nullptr, "no native probe");
    brt::CardReadTrace trace;
    ObservedMachine os(trace);
    brt::LiveReaders readers;
    readers.os = &os;
    auto source = probe->bind(process, brt::PoolBacking::Unknown, trace, readers);
    const auto readings = brt::runtime_detail::read_all(source, ask);
    const auto& cards = readings.c;
    const auto& why = readings.why;
    const bool ok = readings.failed.empty();
    std::cout << "capture=" << id << " hip_at_machine_start=" << os.hip_at_start
              << " starts=" << os.starts << " memory=" << os.memories << " private_reads=" << os.commits
              << " job_reads=" << os.jobs << " failed=" << readings.failed << '\n';
    std::cout << "ok=" << ok << " ticket=" << cards.ticket.id << " count=" << cards.cards.size()
              << " original=" << trace.original_device << " switches=" << trace.switches
              << " restores=" << trace.restores << " restore_failed=" << trace.restore_failed
              << " why=" << why << '\n';
    require(!trace.restore_failed, "restore failed, stopping all device access");
    require(!trace.switches && !trace.restores, "unexpected device change with one visible card");
    if (mismatch) {
        const auto expected = "cards for capture " + std::to_string(id) +
            ": the device list could not be read: the planned HIP ordinal now names a different PCI address";
        require(!ok && readings.failed == "cards" && why == expected &&
                !os.starts && !os.memories && !os.commits && !os.jobs &&
                readings.m.ticket == brt::CaptureTicket{} && readings.p.ticket == brt::CaptureTicket{} &&
                readings.j.ticket == brt::CaptureTicket{} &&
                cards.ticket == brt::CaptureTicket{} && cards.cards.empty() &&
                trace.original_device == -1 && trace.devices.empty() && trace.samples.empty(),
                "wrong mismatch refusal or partial answer");
    } else {
        require(ok && why.empty() && cards.ticket == ask.ticket && cards.cards.size() == 1 &&
                cards.cards.front().card == bus && known(cards.cards.front().vram_free) &&
                trace.original_device == device && trace.devices.size() == 1 && trace.devices.front() == device,
                "missing or incorrect card evidence");
        std::cout << "bus=" << bus << " ordinal=" << trace.devices.front()
                  << " known_room=" << cards.cards.front().vram_free.v << '\n';
        require(trace.samples.size() == 1, "missing or extra in-call card samples");
        check_samples(trace.samples.front(), cards.cards.front().vram_free);
        require(os.hip_at_start && os.starts == 1 && os.memories == 1 && os.commits == 1 && os.jobs == 1,
                "expected one complete machine reading after HIP");
        const auto& machine = readings.m;
        const auto& pins = readings.p;
        const auto& job = readings.j;
        const auto& m = machine.machine;
        require(machine.ticket == ask.ticket && pins.ticket == ask.ticket && job.ticket == ask.ticket &&
                m.taken_ns > last_stamp, "wrong host ticket or stale machine sample");
        last_stamp = m.taken_ns;
        require(known(m.ram_total) && known(m.ram_avail) && m.ram_avail.v >= hb::kDefaultHostFloor &&
                known(m.commit_avail) && m.process_commit >= 0 &&
                (known(m.job_object) || m.job_object.state == hb::State::Unbounded) &&
                known(pins.engine) && known(pins.lib) && job.room.state == hb::State::Unbounded,
                "incomplete machine, pin or job evidence, or host floor breached");
        std::cout << "taken_ns=" << m.taken_ns << " available=" << m.ram_avail.v
                  << " commit_available=" << m.commit_avail.v << " private=" << m.process_commit
                  << " job_limit=" << (known(m.job_object) ? std::to_string(m.job_object.v) : "unbounded")
                  << " pins_engine=" << pins.engine.v << " pins_lib=" << pins.lib.v << " ppc_room=unbounded\n";
    }
    checked(hipPeekAtLastError(), "post-read hipPeekAtLastError");
    const int after = current();
    std::cout << "initial=" << device << " final=" << after << '\n';
    require(after == device, "HIP current device changed");
    if (!mismatch) {
        corroborate(device, luid);
        require(current() == device, "HIP current device changed during separate readings");
    }
    require(std::cout.good(), "could not record observation");
}

void run(int argc, char** argv) {
    auto* host = brt::process_host();
    require(host && host->state() == brt::State::Running && host->selection().impl == brt::Impl::Brilliance &&
            !brt::device_reached() && !rad::device_pin_counters().active, "expected fresh reference host");
    const char* job = std::getenv("RED_SCHED_JOB");
    const char* buses = std::getenv("RED_SCHED_BUSES");
    const char* cls = std::getenv("RED_SCHED_CLASS");
    require(argc == 3 && std::string_view(argv[1]) == "--red-class-f" && job && *job &&
            buses && std::string_view(buses) == "3,6,9,32" && (!cls || std::string_view(cls) == "F"),
            "requires class F, buses 3,6,9,32 and --red-class-f <discovered-bdf>");
    const std::string expected = argv[2];
    require(brt::read_card(expected).bus == bus && expected[8] <= '1', "expected a domain-zero bus 3 BDF");
    floor_check();

    // Info's device_inventory calls props on every visible device before we can check the mask.
    rad::log_set_level(rad::Log::Warn);
    const char* backend = rad::device_backend_name();
    require(brt::device_reached() && backend && std::strcmp(backend, "brt-hip") == 0 &&
            rad::device_pin_counters().active, "dispatch did not select native HIP");
    checked(hipPeekAtLastError(), "post-dispatch hipPeekAtLastError");
    const int count = rad_dev_count();
    std::cout << "reference backend=" << backend << " visible=" << count << " expected=" << expected << '\n';
    require(count == 1, "expose only the discovered bus 3 device");
    const int original = current();
    require(original >= 0 && original < count, "invalid initial HIP current device");
    char raw[64]{};
    checked(hipDeviceGetPCIBusId(raw, static_cast<int>(sizeof raw), original), "hipDeviceGetPCIBusId");
    require(!raw[sizeof raw - 1], "unterminated HIP BDF");
    const auto bdf = rad::dev_pci_address(original);
    std::cout << "initial=" << original << " hip_bdf=" << raw << " dispatch_bdf=" << bdf << '\n';
    const std::string padded = "0000" + expected;
    require(bdf == expected && (!_stricmp(raw, bdf.c_str()) || !_stricmp(raw, padded.c_str())),
            "visible BDF differs from discovery");

    int integrated = -1;
    checked(hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated, original), "HIP integrated flag");
    require(integrated == 0, "bus 3 is not discrete");
    const LUID luid = identity(original);
    const auto process = rad::device_pin_snapshot();
    std::cout << "shared=" << (known(process.shared_budget) ? std::to_string(process.shared_budget.v) : "unknown")
              << " formula=" << process.budget_from_formula << " pin_override=" << process.pin_override << '\n';
    require(process.visible == count && process.selected == count && process.taken_ns &&
            !process.pin_override && !process.pin_override_invalid, "invalid process pin inputs");
    require(known(process.shared_budget) && process.shared_budget.v > 0 && !process.budget_from_formula,
            "no measured shared budget, check HIP LUID and DXGI non-local budget");
    std::uint64_t stamp = process.taken_ns;
    observe(*host, original, bdf, luid, process, 1, false, stamp);
    observe(*host, original, bdf, luid, process, 2, true, stamp);
    observe(*host, original, bdf, luid, process, 3, false, stamp);
    floor_check();
}
}  // namespace

int main(int argc, char** argv) {
    bool booted = false, passed = false;
    try {
        std::string why;
        booted = brl::brt::process_bootstrap("brt_card_observe", &why);
        if (!booted) throw std::runtime_error(why);
        std::cout << std::unitbuf;
        run(argc, argv);
        passed = true;
    } catch (const std::exception& e) {
        std::cerr << "observation failed " << e.what() << '\n';
    } catch (...) {
        std::cerr << "observation failed with unknown exception\n";
    }
    brl::brt::process_stop();
    const auto* host = brt::process_host();
    const bool stopped = host && host->state() == brt::State::Quiesced &&
                         !host->open_sessions() && !host->abandoned_sessions();
    std::cout << "quiesced_empty=" << stopped << '\n';
    passed = passed && stopped && std::cout.good();
    std::cout << "RESULT brt-card-observe " << (passed ? "pass" : "fail") << std::endl;
    if (!booted) return 2;
    return passed && std::cout.good() ? 0 : 1;
}
