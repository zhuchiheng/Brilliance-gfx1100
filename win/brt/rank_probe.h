/* Private W5 threaded admission. Freeze the engine's ordered selection before
 * planning. One RankProbe per open on the admitting thread. Check restore_failed()
 * even on exceptions, before any cleanup that might touch the device. */
#pragma once

#include "brt/live_source.h"
#include "brt/card_job_win32.h"
#include "brt/native_card.h"
#include "brt/rank_session.h"
#include "mem/vram_others.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32) && defined(RAD_HAVE_HIP) && RAD_HAVE_HIP
#include "brt/card_attempt_monitor.h"
#include "device/device.h"
#include "os/host_probe.h"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#endif

namespace brl::brt {

// Enumeration and holder queries must never change the thread's device.
// Only the per-card NativeCardProbe may switch, through read_live_cards.
struct RankDevices {
    struct Device {
        std::string bdf;
        bool discrete = false;
        std::uint64_t luid = 0;
    };
    virtual ~RankDevices() = default;
    // All addresses in ordinal order, verified identities for selected devices.
    virtual bool scan(std::span<const RankSession::Binding> selected, std::vector<Device>& visible,
                      std::string* why) = 0;
    virtual std::unique_ptr<NativeCardProbe> probe(const RankSession::Binding& b) = 0;
    virtual std::vector<rad::VramHolders> holders(const std::vector<std::string>& bdfs) = 0;
};

class RankProbe final : private runtime_detail::OrderedSource {
public:
    using Binding = RankSession::Binding;
    class Selection {
        friend class RankProbe;
        std::vector<Binding> ranks_;
        std::array<std::uint64_t, 4> luids_{};
        std::size_t visible_ = 0;
        Selection() = default;
    };

    // No capacity or admission ticket is frozen.
    [[nodiscard]] static std::optional<Selection> freeze(RankDevices& devices,
            std::span<const Binding> selected, std::string* why) {
        Selection s;
        s.ranks_.assign(selected.begin(), selected.end());
        if (!verify(devices, s, true, why)) return std::nullopt;
        return s;
    }

    struct Final {
        Binding actual;  // re-read from the rank and dev_pci_address after planning
        std::int64_t device_margin = -1;  // complete reserve in bytes, outside realizable holds
    };

    RankProbe(RankDevices& devices, const Selection& selection, std::span<const Final> final_ranks,
              const rad::hb::Snapshot& process, PoolBacking backing, const LiveReaders& readers = {})
        : OrderedSource(runtime_detail::ReadOrder::CardsFirst), devices_(devices), selection_(selection),
          final_(final_ranks.begin(), final_ranks.end()), process_(process), backing_(backing),
          readers_(readers), host_(process_, backing_, nullptr, nullptr, readers_) {}

    // The same immutable bindings go to RankSession and the native factory.
    [[nodiscard]] RankSession::Open open(RankSession& owner, const Request& request,
            SessionId provisioned = 0, std::uint64_t generation = 0, const rad::hb::Policy& policy = {}) {
        if (std::exchange(used_, true)) {
            RankSession::Open result;
            result.live.admission.code = "invalid";
            result.live.admission.text = "rank probe already used";
            return result;
        }
        return owner.open(request, selection_.ranks_, *this, provisioned, generation, policy);
    }

    const auto& traces() const noexcept { return traces_; }  // rank order, even on failure
    bool restore_failed() const noexcept {
        for (const auto& t : traces_) if (t.restore_failed) return true;
        return false;
    }

private:
    static bool fail(std::string* why, const std::string& message) {
        if (why) *why = message;
        return false;
    }

    static bool verify(RankDevices& devices, Selection& s, bool initial, std::string* why) {
        const auto& ranks = s.ranks_;
        if (ranks.size() != 2 && ranks.size() != 4)
            return fail(why, "rank selection requires TP2 or TP4");
        for (std::size_t i = 0; i < ranks.size(); ++i) {
            const auto& b = ranks[i];
            if (b.rank != static_cast<int>(i) || b.device < 0 ||
                read_card(b.bdf).bus < 0 || b.bdf[8] > '1')
                return fail(why, "invalid rank, ordinal or PCI address in rank selection");
            for (std::size_t j = 0; j < i; ++j)
                if (b.device == ranks[j].device || read_card(b.bdf).bus == read_card(ranks[j].bdf).bus)
                    return fail(why, "duplicate selected ordinal or PCI bus");
        }

        std::vector<RankDevices::Device> visible;
        if (!devices.scan(ranks, visible, why)) return false;
        if (initial) s.visible_ = visible.size();
        if (visible.size() != s.visible_) return fail(why, "visible device count changed");
        std::array<unsigned, 256> occurrences{};
        for (const auto& d : visible) {
            const auto card = read_card(d.bdf);
            if ((card.bus < 0 && card.reason != "card-domain-not-zero") || d.bdf[8] > '1')
                return fail(why, "unreadable visible device PCI address");
            if (card.bus >= 0) ++occurrences[static_cast<std::size_t>(card.bus)];
        }
        for (std::size_t i = 0; i < ranks.size(); ++i) {
            const auto& b = ranks[i];
            const auto ordinal = static_cast<std::size_t>(b.device);
            if (ordinal >= visible.size() || visible[ordinal].bdf != b.bdf ||
                occurrences[static_cast<std::size_t>(read_card(b.bdf).bus)] != 1)
                return fail(why, "missing, changed or ambiguous PCI address for rank " + std::to_string(i));
            const auto& d = visible[ordinal];
            if (!d.discrete || !d.luid || (!initial && s.luids_[i] != d.luid))
                return fail(why, "discrete adapter or LUID changed for rank " + std::to_string(i));
            for (std::size_t j = 0; j < i; ++j)
                if (s.luids_[j] == d.luid) return fail(why, "duplicate selected adapter LUID");
            if (initial) s.luids_[i] = d.luid;
        }
        return true;
    }

    bool check_selection(std::string* why) {
        const auto& ranks = selection_.ranks_;
        if (final_.size() != ranks.size() || process_.selected != static_cast<int>(ranks.size()) ||
            process_.visible < process_.selected ||
            static_cast<std::size_t>(process_.visible) != selection_.visible_)
            return fail(why, "process visibility or selection differs from frozen ranks");
        for (std::size_t i = 0; i < ranks.size(); ++i) {
            const auto& b = final_[i].actual;
            if (b.rank != ranks[i].rank || b.device != ranks[i].device || b.bdf != ranks[i].bdf)
                return fail(why, "engine selection changed for rank " + std::to_string(i));
            if (final_[i].device_margin < (16LL << 20))  // kDriverDrift alone
                return fail(why, "missing device reserve for rank " + std::to_string(i));
        }
        return verify(devices_, selection_, false, why);
    }

    // Apply the engine's hidden-use rule to HIP free only. DXGI room can
    // already be smaller. Never subtract all other-process bytes from both.
    static bool protect(CardRoom& room, const CardSamples& samples, const rad::VramHolders& h,
                        std::int64_t margin, std::string* why) {
        const auto& hip = samples.hip;
        if (!h.known || h.self < 0 || !hip.answered || !hip.total_bytes ||
            hip.total_bytes > INT64_MAX || hip.free_bytes > hip.total_bytes)
            return fail(why, "missing HIP or Windows holder evidence for bus " + std::to_string(room.card));
        const auto capacity = static_cast<std::int64_t>(hip.total_bytes);
        const auto free = static_cast<std::int64_t>(hip.free_bytes);
        auto left = INT64_MAX - (std::max)(h.self, capacity - free);
        for (const auto& p : h.procs) {
            if (p.bytes < 0 || p.bytes > left) return fail(why, "invalid Windows holder total");
            left -= p.bytes;
        }
        const auto hidden = rad::vram_held_call(capacity, free, h).hidden;
        auto& bytes = room.vram_free;
        if (hidden < 0 || bytes.state != rad::hb::State::Known || bytes.v < 0)
            return fail(why, "invalid device room");
        const auto available = (std::min)(bytes.v, free - hidden);
        bytes.v = available > margin ? available - margin : 0;
        return true;
    }

    bool read_cards(const CaptureAsk& ask, LiveCards* out, std::string* why) override {
        *out = {};
        if (!ask.ticket.id || ask.cards.empty() || ask.cards.size() > final_.size())
            return fail(why, "invalid rank card ask");
        std::vector<std::size_t> order;
        std::vector<std::string> bdfs;
        for (int bus : ask.cards) {
            const auto& ranks = selection_.ranks_;
            const auto it = std::find_if(ranks.begin(), ranks.end(),
                [bus](const Binding& b) { return read_card(b.bdf).bus == bus; });
            if (it == ranks.end() || std::find(bdfs.begin(), bdfs.end(), it->bdf) != bdfs.end())
                return fail(why, "unselected or duplicate bus in rank card ask");
            order.push_back(static_cast<std::size_t>(it - ranks.begin()));
            bdfs.push_back(it->bdf);
        }
        if (!check_selection(why)) return false;
        LiveCards result{ask.ticket, {}};
        int original = -1;
        for (auto i : order) {
            const auto& b = selection_.ranks_[i];
            const int bus = read_card(b.bdf).bus;
            auto native = devices_.probe(b);
            if (!native) return fail(why, "native probe unavailable for rank " + std::to_string(i));
            auto& trace = traces_[i];
            auto bound = native->bind(process_, backing_, trace, readers_);
            LiveCards one;
            const bool ok = bound.read_cards({ask.ticket, {bus}}, &one, why);
            if (original >= 0 && trace.original_device >= 0 && trace.original_device != original) {
                trace.restore_failed = true;
                return fail(why, "current device changed between rank probes and is now unknown");
            }
            if (!ok) return false;
            original = trace.original_device;
            if (trace.restore_failed || original < 0 || original >= process_.visible ||
                trace.devices.size() != 1 || trace.devices.front() != b.device || trace.samples.size() != 1 ||
                one.ticket != ask.ticket || one.cards.size() != 1 || one.cards.front().card != bus)
                return fail(why, "rank probe returned inconsistent identity or restoration evidence");
            if (!trace.samples.front().hip.answered)
                return fail(why, "missing HIP free figure for rank " + std::to_string(i));
            result.cards.push_back(one.cards.front());
        }
        const auto held = devices_.holders(bdfs);
        if (held.size() != order.size()) return fail(why, "incomplete Windows holder list");
        for (std::size_t k = 0; k < order.size(); ++k) {
            const auto i = order[k];
            if (!protect(result.cards[k], traces_[i].samples.front(), held[k], final_[i].device_margin, why))
                return false;
        }
        *out = std::move(result);
        return true;
    }

    bool read_machine(const CaptureAsk& a, LiveMachine* out, std::string* why) override {
        // Recheck after all switches. For an empty ask this is the only
        // live topology check. Even a rank with no ledger line must match.
        if (!check_selection(why)) return false;
        if (!a.threaded) return host_.read_machine(a, out, why);
#if defined(_WIN32)
        const auto proof = threaded_proof::process_lifecycle().capture_live(a, process_, backing_, out);
        return proof.ok() || fail(why, proof.detail);
#else
        return fail(why, "threaded scheduler evidence requires Windows");
#endif
    }
    bool read_pins(const CaptureAsk& a, LivePins* out, std::string* why) override {
        return host_.read_pins(a, out, why);
    }
    bool read_job_room(const CaptureAsk& a, LiveJobRoom* out, std::string* why) override {
        return host_.read_job_room(a, out, why);
    }

    RankDevices& devices_;
    Selection selection_;
    const std::vector<Final> final_;
    const rad::hb::Snapshot process_;
    const PoolBacking backing_;
    const LiveReaders readers_;
    ProcessLiveSource host_;
    std::array<CardReadTrace, 4> traces_{};
    bool used_ = false;
};

#if defined(_WIN32) && defined(RAD_HAVE_HIP) && RAD_HAVE_HIP
// Include in the Windows HIP-enabled host binding. Call only after backend
// selection. Reuse the existing native probe for every switch and LOCAL pair.
class NativeRankDevices final : public RankDevices {
public:
    using Binding = RankSession::Binding;

    bool scan(std::span<const Binding> selected, std::vector<Device>& visible,
              std::string* why) override {
        const auto fail = [why](const std::string& message) {
            if (why) *why = message;
            return false;
        };
        const auto checked = [&](hipError_t rc, const char* phase) {
            if (rc == hipSuccess) return true;
            const auto code = static_cast<int>(rc);
            attempt_monitor::report(phase, code);
            return fail(std::string(phase) + " failed with HIP status " + std::to_string(code));
        };
        if (attempt_monitor::failed() || rad::device_is_host())
            return fail("native rank backend unavailable or failed");
        int n = 0;
        if (!checked(hipPeekAtLastError(), "rank_pending") ||
            !checked(hipGetDeviceCount(&n), "rank_count")) return false;
        if (n <= 0 || n != rad_dev_count()) return fail("HIP and engine device counts differ");

        // Use only adapter identities from this OS enumeration. All admission
        // counters are sampled separately, after the last device operation.
        rad::hb::MachineInfo machine;
        if (!rad::hb::read_machine(machine)) return fail("Windows adapter inventory unavailable");
        visible.resize(static_cast<std::size_t>(n));
        for (int d = 0; d < n; ++d) {
            auto& v = visible[static_cast<std::size_t>(d)];
            v.bdf = rad::dev_pci_address(d);
            if (v.bdf.empty() || attempt_monitor::failed()) return fail("missing engine PCI address");
            if (std::none_of(selected.begin(), selected.end(),
                    [d](const Binding& b) { return b.device == d; })) continue;
            hipDeviceProp_t p{};
            if (!checked(hipGetDeviceProperties(&p, d), "rank_properties")) return false;
            static_assert(sizeof p.luid == sizeof v.luid);
            std::memcpy(&v.luid, p.luid, sizeof v.luid);
            if (p.integrated || p.luidDeviceNodeMask > 1 || !v.luid || rad::dev_integrated(d))
                return fail("invalid discrete HIP identity on ordinal " + std::to_string(d));
            for (const auto& a : machine.cards) {
                if (a.luid != v.luid) continue;
                if (v.discrete || a.integrated || a.bus < 0 || a.bus > 255 ||
                    a.pci_slot < 0 || a.pci_slot > 31 || a.pci_function < 0 || a.pci_function > 7)
                    return fail("ambiguous or invalid Windows adapter for ordinal " + std::to_string(d));
                char pci[13]{};
                std::snprintf(pci, sizeof pci, "0000:%02x:%02x.%x", static_cast<unsigned>(a.bus),
                              static_cast<unsigned>(a.pci_slot), static_cast<unsigned>(a.pci_function));
                if (v.bdf != pci) return fail("HIP LUID names a different Windows PCI address");
                v.discrete = true;
            }
            if (!v.discrete || attempt_monitor::failed()) return fail("missing discrete Windows adapter");
        }
        return checked(hipPeekAtLastError(), "rank_final");
    }

    std::unique_ptr<NativeCardProbe> probe(const Binding& b) override {
        if (attempt_monitor::failed()) return {};
        return make_native_card_probe(b.device, b.bdf);
    }
    std::vector<rad::VramHolders> holders(const std::vector<std::string>& bdfs) override {
        return rad::read_vram_holders(bdfs);
    }
};
#endif

}  // namespace brl::brt
