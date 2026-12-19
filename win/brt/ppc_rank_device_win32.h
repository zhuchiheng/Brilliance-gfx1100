/* Engine only. After dispatch, before any bound rank enters a collective. */
#pragma once
#if defined(_WIN32)
#include "brt/ppc_rank_win32.h"
#include "device/device.h"
#include "device/pin_snapshot.h"
#include "os/host_probe.h"
#if defined(RAD_HAVE_HIP) && RAD_HAVE_HIP
#include <hip/hip_runtime.h>
#endif

namespace brl::brt::ppc_rank {

// Reject ambiguity even across runtime versions. Borrow the already loaded
// image, then verify mapped path, guarded file and inventory with Frozen.
inline HMODULE runtime(const id::Frozen& frozen) {
    HMODULE modules[2048]{}, hip = nullptr;
    DWORD bytes{};
    if (!EnumProcessModules(GetCurrentProcess(), modules, sizeof modules, &bytes) ||
        !bytes || bytes > sizeof modules || bytes % sizeof(HMODULE)) return nullptr;
    for (size_t i = 0; i < bytes / sizeof(HMODULE); ++i) {
        const auto path = id::detail::module_path(modules[i]);
        if (path.empty()) return nullptr;
        const auto leaf = id::detail::leaf(path);
        if (!id::detail::equal(leaf.substr(0, 8), L"amdhip64")) continue;
        if (hip || !id::detail::equal(leaf, L"amdhip64_7.dll")) return nullptr;
        hip = modules[i];
    }
    return hip && frozen.verify_runtime(hip) == id::Error::Ok ? hip : nullptr;
}

inline Error observe(wire::RankFacts& f, HMODULE hip) {
#if defined(RAD_HAVE_HIP) && RAD_HAVE_HIP
    if (!hip || !device_reached() || !rad::device_pin_counters().active ||
        rad::device_is_host())
        return Error::Device;
    int integrated = -1;
    hipDeviceProp_t props{};
    if (hipPeekAtLastError() != hipSuccess || hipGetDeviceCount(&f.visible) != hipSuccess ||
        f.visible != 1 || rad_dev_count() != f.visible ||
        hipGetDevice(&f.device) != hipSuccess || f.device != 0 ||
        hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated, f.device) != hipSuccess ||
        integrated != 0 || hipGetDeviceProperties(&props, f.device) != hipSuccess ||
        props.integrated || props.luidDeviceNodeMask > 1) return Error::Device;

    uint64_t luid{};
    static_assert(sizeof luid == sizeof props.luid);
    std::memcpy(&luid, props.luid, sizeof luid);
    const auto bdf = rad::dev_pci_address(f.device);
    if (!luid || !wire::detail::bdf_ok(bdf) || !f.self.bdf.set(bdf)) return Error::Device;
    rad::hb::MachineInfo machine;
    if (!rad::hb::read_machine(machine)) return Error::Device;
    const rad::hb::CardInfo* found = nullptr;
    for (const auto& card : machine.cards) {
        if (card.luid != luid) continue;
        if (found || card.integrated || card.bus < 0 || card.bus > 255 ||
            card.pci_slot < 0 || card.pci_slot > 31 || card.pci_function < 0 || card.pci_function > 7)
            return Error::Device;
        char pci[13]{};
        std::snprintf(pci, sizeof pci, "0000:%02x:%02x.%x", unsigned(card.bus),
                      unsigned(card.pci_slot), unsigned(card.pci_function));
        if (bdf != pci) return Error::Device;
        found = &card;
    }
    if (!found) return Error::Device;
    for (const auto& card : machine.cards)
        if (&card != found && card.bus == found->bus) return Error::Device;
    f.discrete = true;

    const auto machine_pin = rad::device_pin_snapshot();
    const auto cap = rad::hb::budget(machine_pin, {}).proc_pin_cap;
    if (machine_pin.visible != 1 || machine_pin.selected != 1 || machine_pin.pin_override_invalid ||
        machine_pin.pin_override != static_cast<int64_t>(f.guards.process_override.get()) ||
        machine_pin.budget_from_formula || found->shared_from_formula || found->shared <= 0 ||
        machine_pin.shared_budget != rad::hb::Bytes::known(found->shared) ||
        cap.state != rad::hb::State::Known || cap.v <= 0 || rad_dev_pin_limit() != cap.v)
        return Error::Budget;
    f.self.shared = static_cast<uint64_t>(found->shared);
    f.self.cap = static_cast<uint64_t>(cap.v);
    return hipPeekAtLastError() == hipSuccess ? Error::Ok : Error::Device;
#else
    (void)f;
    (void)hip;
    return Error::Device;
#endif
}

template<class Inventory>
inline int begin(Launch& a, job::Ctl& ctl, const rad::Config& cfg, const Inventory& inventory,
                 uint64_t seed) try {
    if (a.phase != Launch::Phase::Joined || !a.unchanged(ctl))
        return fail(ctl, "job", Error::Control);
    a.phase = Launch::Phase::Failed;
    auto& f = a.facts;
    if (f.rank != cfg.ppc_rank || f.world != cfg.tp || !eligible(cfg))
        return fail(ctl, "engine", Error::Job);
    a.profile.models.front().cfg = cfg;
    if (a.frozen.check_settings(a.profile) != id::Error::Ok || !a.frozen.fold_environment(seed))
        return fail(ctl, "settings", Error::Identity);
    f.settings_frozen = true;
    a.hash = seed;
    a.hip = runtime(a.frozen);
    if (!a.hip) return fail(ctl, "HIP image", Error::Identity);
    if (const auto e = observe(f, a.hip); e != Error::Ok) return fail(ctl, "device", e);
    if (inventory.size() != 1 || inventory.front().device != f.device || inventory.front().integrated ||
        inventory.front().bdf != f.self.bdf.view()) return fail(ctl, "inventory", Error::Device);
    // slot_base_ and the selected architecture do not exist yet. Refuse a
    // wrong card or budget now, before opening the container or loading DLLs.
    const auto& expected = a.packet.ranks[static_cast<size_t>(f.rank)];
    if (f.self.bdf != expected.bdf) return fail(ctl, "PCI address", Error::Device);
    if (f.self != expected) return fail(ctl, "card budget", Error::Budget);
    a.phase = Launch::Phase::Observing;
    return RAD_OK;
} catch (...) { return fail(ctl, "rank capture", Error::Incomplete); }

template<class Plugins>
inline int finish(Launch& a, job::Ctl& ctl, const rad::Config& cfg, int rank, int device,
                  int group, const Plugins& plugins, HMODULE architecture) try {
    if (a.phase != Launch::Phase::Observing) return fail(ctl, "sequence", Error::Incomplete);
    a.phase = Launch::Phase::Failed;
    auto& f = a.facts;
    if (a.rejected.load() || !a.model_read.load() || !a.mapping.ready())
        return fail(ctl, "checked container mapping", Error::Incomplete);
    if (a.template_read.load() != a.frozen.external_chat()) return fail(ctl, "template reader", Error::Incomplete);
    if (!a.pending_stages.empty()) return fail(ctl, "DLL stages", Error::Incomplete);
    if (rank != f.rank || device != f.device || cfg.ppc_rank != rank || cfg.tp != f.world ||
        !eligible(cfg)) return fail(ctl, "rank assignment", Error::Job);
    a.profile.models.front().cfg = cfg;
    if (a.frozen.check_settings(a.profile) != id::Error::Ok)
        return fail(ctl, "activation settings", Error::Identity);
    if (const auto* why = a.launch_mismatch(ctl)) return fail(ctl, why, Error::Identity);
    if (runtime(a.frozen) != a.hip) return fail(ctl, "activation HIP or mapped image", Error::Identity);
    if (const auto e = a.frozen.verify_rank_modules(a.hip, plugins, architecture); e != id::Error::Ok) {
        const char* why = "activation modules";
        if (e == id::Error::Registration) why = "activation registration";
        else if (e == id::Error::Changed) why = "activation inventory";
        else if (!architecture) why = "activation architecture";
        return fail(ctl, why, Error::Identity);
    }
    const auto before = f.self;
    if (const auto e = observe(f, a.hip); e != Error::Ok) return fail(ctl, "device recheck", e);
    if (f.self != before) return fail(ctl, "device changed", Error::Device);
    f.group = group;
    f.supervisor_alive = WaitForSingleObject(a.supervisor.get(), 0) == WAIT_TIMEOUT;
    f.eligible = true;
    if (const auto e = wire::check_control(a.packet, f, ctl); e != Error::Ok)
        return fail(ctl, "control", e);
    const auto result = wire::agree(a.packet, f, ctl, a.hash);
    if (result.error != Error::Ok)
        return fail(ctl, "IDENT", result.error, result.who, result.status);
    if (!a.unchanged(ctl)) return fail(ctl, "after IDENT", Error::Control);
    a.phase = Launch::Phase::Agreed;
    a.receipt("agreed");
    return RAD_OK;
} catch (...) { return fail(ctl, "IDENT capture", Error::Incomplete); }

}  // namespace brl::brt::ppc_rank
#endif
