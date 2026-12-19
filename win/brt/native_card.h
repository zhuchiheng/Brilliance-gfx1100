/* native_card.h -- private W3 one-card binding. Construct only after device selection.
 * One probe, source and fresh trace per admission on the admitting thread. Keep all
 * three alive through the call. On refusal (including exceptions) check restore_failed
 * before cleanup. If set, abort device work on that thread until explicitly rebound
 * and verified. Finish admissions before stopping the host.
 *
 * Only the Windows HIP translation unit supplies the factory. The checks here and
 * the test double need neither a runtime nor a Windows device header. */
#pragma once

#include "brt/live_source.h"
#include "brt/plan.h"

#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace brl::brt {

class NativeCardProbe : private CardProbe {
public:
    ~NativeCardProbe() override = default;
    NativeCardProbe(const NativeCardProbe&) = delete;
    NativeCardProbe& operator=(const NativeCardProbe&) = delete;

    /* ProcessLiveSource calls read_live_cards. Keep its ticket, unique bus match,
     * switch/readback/restore sequence and absent vs malformed figure rules intact. */
    [[nodiscard]] ProcessLiveSource bind(const rad::hb::Snapshot& process, PoolBacking backing,
                                         CardReadTrace& trace, const LiveReaders& readers = {}) & {
        trace = {};
        /* The first HIP memory query may itself cost host commit. Capture all
         * host counters after the card read, even on an already-current device. */
        return ProcessLiveSource(runtime_detail::ReadOrder::CardsFirst, process, backing, this, &trace, readers);
    }

protected:
    NativeCardProbe(int ordinal, std::string bdf) : ordinal_(ordinal), bdf_(std::move(bdf)) {}

    /* The Windows adapter opened for the selected HIP device. The kernel's
     * adapter address has no domain. Only domain zero is eligible here. */
    struct AdapterIdentity {
        int integrated = -1;
        std::uint64_t hip_luid = 0, adapter_luid = 0;
        bool hardware = false;
        unsigned physical_count = 0;
        unsigned bus = ~0u, slot = ~0u, function = ~0u;
        unsigned node_mask = 0;
    };

    static bool fail(std::string* why, const char* message) {
        if (why) *why = message;
        return false;
    }

private:
    const int ordinal_;
    const std::string bdf_;   /* planned dev_pci_address, never inferred from the ask */

    virtual bool count(int* n, std::string* why) = 0;
    virtual bool address(int device, std::string* bdf, std::string* why) = 0;
    virtual bool open_adapter(int device, AdapterIdentity* id, std::string* why) = 0;
    virtual DxgiLocal local_memory() = 0;

    /* HIP may pad its domain to eight places. Accept only zero extension.
     * read_card checks the complete spelling and function. Also bound PCI slots. */
    static bool normalize(std::string& bdf, bool from_hip) {
        if (from_hip && bdf.size() == 16 && bdf.starts_with("0000")) bdf.erase(0, 4);
        for (char& c : bdf)
            if (c >= 'A' && c <= 'F') c = static_cast<char>(c - 'A' + 'a');
        const CardRead card = read_card(bdf);
        return (card.bus >= 0 || (from_hip && card.reason == "card-domain-not-zero")) && bdf[8] <= '1';
    }

    bool list_devices(std::vector<std::string>* pci, std::string* why) final {
        std::string planned = bdf_;
        if (ordinal_ < 0 || !normalize(planned, false))
            return fail(why, "invalid planned HIP ordinal or PCI address");
        int n = 0;
        if (!count(&n, why)) return false;
        if (ordinal_ >= n) return fail(why, "planned ordinal is absent from the HIP device list");
        std::vector<std::string> devices;
        for (int d = 0; d < n; ++d) {
            std::string bdf;
            if (!address(d, &bdf, why)) return false;
            if (!normalize(bdf, true)) return fail(why, "invalid HIP PCI address");
            if (d == ordinal_ && bdf != planned)
                return fail(why, "the planned HIP ordinal now names a different PCI address");
            devices.push_back(std::move(bdf));
        }

        AdapterIdentity id;
        if (!open_adapter(ordinal_, &id, why)) return false;
        if (id.integrated != 0 || !id.hardware)
            return fail(why, "the selected adapter is not verified discrete hardware");
        if (!id.hip_luid || id.hip_luid != id.adapter_luid) return fail(why, "missing or mismatched adapter LUID");
        /* Require a single physical adapter even when HIP supplies no node mask.
         * Reject any positive indication of a node other than zero. */
        if (id.physical_count != 1 || id.node_mask > 1)
            return fail(why, "DXGI node zero does not identify the selected physical adapter");
        if (id.bus > 255 || id.slot > 31 || id.function > 7) return fail(why, "invalid Windows adapter address");
        char windows[13]{};
        std::snprintf(windows, sizeof windows, "0000:%02x:%02x.%x", id.bus, id.slot, id.function);
        if (planned != windows) return fail(why, "Windows adapter address differs from the planned HIP address");
        *pci = std::move(devices);
        return true;
    }

    /* A first HIP memory query can coincide with a change in LOCAL usage.
     * Recheck this same adapter on every read, including an already-current device. */
    bool resample_dxgi_after_hip() const noexcept final { return true; }

    DxgiLocal dxgi_local(int device) final {
        /* read_live_cards resolves the ask before this first sample, even if
         * already current. An identity error must never become HIP-only room. */
        if (device != ordinal_) throw std::runtime_error("the asked bus is not the selected HIP device");
        return local_memory();
    }
};

#if defined(_WIN32) && defined(RAD_HAVE_HIP) && RAD_HAVE_HIP
[[nodiscard]] std::unique_ptr<NativeCardProbe> make_native_card_probe(int ordinal, std::string bdf);
#endif

}  // namespace brl::brt
