/* W5, Windows private. Bind the threaded rank order before publishing
 * RAD_FACT_P2P. No registry writes, peer enabling or admission here. */
#pragma once

#include "brt/card_attempt_monitor.h"
#include "brt/plan.h"
#include "rad_core.h"

#include <algorithm>
#include <cstddef>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace brl::brt {

struct RankTransport {
    struct Card {
        int device, bus;
        std::string bdf;
    };
    int status = RAD_E_STATE;
    int p2p = -1;  // 0 or 1 only on success
    std::vector<Card> ranks;  // indexed by rank, never sorted by bus or ordinal
    std::string blocked;      // same ordered device pairs as Engine::start_impl
    std::string why;
};

// ordered_bdfs is the independent launch selection. devices is the actual
// local rank list. inventory is Engine::identify_devices' snapshot (DevId).
// Fresh reads must still agree before the first directed probe. A backend
// failure leaves no usable binding, even with --p2p off.
template<class Inventory, class Address, class Probe>
[[nodiscard]] RankTransport bind_rank_transport(
    const rad::Config& cfg, std::span<const int> devices,
    std::span<const std::string> ordered_bdfs, const Inventory& inventory,
    Address address, Probe probe) {
    using std::to_string;
    auto refuse = [](int status, std::string why) {
        return RankTransport{status, -1, {}, {}, std::move(why)};
    };
    if ((cfg.tp != 2 && cfg.tp != 4) || cfg.process_per_card || cfg.ppc_rank != -1)
        return refuse(RAD_E_UNSUPPORTED, "need threaded TP2 or TP4");
    if (cfg.p2p != rad::RAD_P2P_OFF && cfg.p2p != rad::RAD_P2P_AUTO && cfg.p2p != rad::RAD_P2P_ON)
        return refuse(RAD_E_INVAL, "invalid p2p mode");
    if (devices.size() != static_cast<std::size_t>(cfg.tp) || ordered_bdfs.size() != devices.size() ||
        (!cfg.devices.empty() && !std::equal(devices.begin(), devices.end(),
                                             cfg.devices.begin(), cfg.devices.end())))
        return refuse(RAD_E_INVAL, "rank count or configured device order mismatch");

    RankTransport out;
    for (std::size_t i = 0; i < devices.size(); ++i) {
        const int d = devices[i];
        const auto& bdf = ordered_bdfs[i];
        const int bus = read_card(bdf).bus;
        const auto rank = "rank " + to_string(i);
        if (d < 0 || bus < 0 || bdf[8] > '1')
            return refuse(RAD_E_DEVICE, rank + " has an invalid device or PCI address");
        for (const auto& prior : out.ranks)
            if (prior.device == d || prior.bus == bus)
                return refuse(RAD_E_DEVICE, rank + " repeats a device or PCI bus");

        bool found = false;
        for (const auto& id : inventory) {
            if (id.device == d) {
                if (found || id.integrated || id.bdf != bdf)
                    return refuse(RAD_E_DEVICE, rank + " disagrees with the discrete card inventory");
                found = true;
            } else if (read_card(id.bdf).bus == bus) {
                return refuse(RAD_E_DEVICE, rank + " has an ambiguous PCI bus");
            }
        }
        if (!found) return refuse(RAD_E_DEVICE, rank + " missing from the device inventory");
        out.ranks.push_back({d, bus, bdf});
    }

    if (attempt_monitor::failed()) return refuse(RAD_E_DEVICE, "prior device failure");
    for (const auto& card : out.ranks) {
        if (address(card.device) != card.bdf || attempt_monitor::failed())
            return refuse(RAD_E_DEVICE, "PCI address changed or unreadable for device " + to_string(card.device));
    }

    for (const auto& src : out.ranks) {
        for (const auto& dst : out.ranks) {
            if (src.device == dst.device) continue;
            const int a = probe(src.device, dst.device);
            const auto pair = to_string(src.device) + "->" + to_string(dst.device);
            if (a < 0) return refuse(a, "peer probe failed for " + pair);
            if (a > 1 || attempt_monitor::failed())
                return refuse(RAD_E_DEVICE, "unreliable peer probe for " + pair);
            if (!a) {
                if (!out.blocked.empty()) out.blocked += ", ";
                out.blocked += pair;
            }
        }
    }
    if (cfg.p2p == rad::RAD_P2P_ON && !out.blocked.empty())
        return refuse(RAD_E_UNSUPPORTED, "--p2p on requires peer access for " + out.blocked);
    out.p2p = cfg.p2p != rad::RAD_P2P_OFF && out.blocked.empty() ? 1 : 0;
    out.status = RAD_OK;
    return out;
}

}  // namespace brl::brt
