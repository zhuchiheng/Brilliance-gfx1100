/* Private Windows PPC inspection. No engine publication, rank admission or
 * entry point. The supervisor and launch authority supply independent inputs. */
#pragma once
#if defined(_WIN32) && defined(BRL_BRT_PPC_TRACE)
#include "brt/ppc_images_win32.h"
#include "brt/ppc_inputs_win32.h"
#include "brt/ppc_trace_win32.h"
#include "build/startup.h"
#include "device/transport.h"

namespace brl::brt::ppc_inspect {
using ppc_launch::Digest;
using ppc_profiles::Family;
using Cleanup = ppc_trace::detail::Cleanup;

namespace detail {
struct Proof {
    ppc_inputs::Owner& inputs;
    ppc_images::Owner& files;
    const ppc_inputs::Evidence& initial;
    const Digest generation;
    int rank;

    bool authenticate(Family family, const ppc_order::Inventory& inv) const {
        ppc_inputs::Evidence current;
        return family == initial.family && inputs.evidence(current) && current == initial &&
               inputs.inspection_rank(rank, inv.build_root, inv.homes) &&
               files.bound(family, generation, current.binding, inv);
    }
    bool guarded(const ppc_order::Image& image) const { return files.guarded(image); }
    bool mapped(const ppc_order::Image& image, void* h) const { return files.mapped(image, h); }
    bool modules(std::span<void* const> live) const { return files.modules(live); }

    bool selection(const ppc_order::Trace& t) const {
        const auto reader = inputs.reader();
        if (!reader || !reader->file.is_open() || !initial.quant || !initial.quant->empty()) return false;
        const auto& header = reader->file.header();
        const auto* plugin = rad::rad_tools_registry().plugin(t.selected_name);
        return plugin && plugin->handle && plugin->handle == t.selected &&
               initial.arch == reader->file.str(header.arch_id) &&
               *initial.quant == reader->file.str(header.quant) &&
               t.container_id == initial.arch && t.container_quant == initial.quant &&
               t.selected_id == initial.arch && t.selected_name == initial.arch &&
               t.selected_quant == initial.quant && !rad::transport::View{}->generation;
    }
};
} // namespace detail

// Use only inside a separately authorized rank. The comparison consumes the
// single inventory projection. Both owners must remain guarded until finish().
// A clean result covers this inspection only. It cannot witness engine use.
[[nodiscard]] inline bool inspect(ppc_inputs::Owner& inputs, ppc_images::Owner& files,
                                  int rank, Digest generation, Digest supervisor_inputs,
                                  const ppc_images::Observation& supervisor_files,
                                  std::span<const Digest> manifest, Cleanup& cleanup) noexcept try {
    cleanup = {};
    const auto* inv = files.compare(supervisor_files, manifest);
    ppc_inputs::Evidence initial;
    if (!inv || !inputs.evidence(initial) || initial.binding == Digest{} ||
        initial.binding != supervisor_inputs || generation == Digest{} ||
        !initial.quant || !initial.quant->empty() || initial.arch.empty() ||
        rad::transport::View{}->generation) return false;
    detail::Proof proof{inputs, files, initial, generation, rank};
    auto& registry = rad::rad_tools_registry();
    auto load = [&](ppc_order::Trace& t) -> int {
        const auto reader = inputs.reader();
        if (!reader || reader->fleet.models.size() != 1) return RAD_E_STATE;
        const auto& cfg = reader->fleet.models.front().cfg;
        rad::LoadedPlugins pick;
        const int rc = rad::rad_tools_load_plugins(cfg.radiance_home, cfg.kernel_hierarchy,
            initial.arch, *initial.quant, &pick, false, false);
        if (rc != RAD_OK) return rc;
        const auto* chosen = registry.plugin(pick.arch_plugin);
        if (!chosen || pick.registry || chosen->version != pick.arch_version) return RAD_E_STATE;
        size_t k = 0;
        for (const auto& p : registry.plugins()) {
            if (p.kind != RAD_PLUGIN_KERNEL) continue;
            if (k >= pick.kernels.size() || pick.kernels[k].name != p.name ||
                pick.kernels[k].version != p.version) return RAD_E_STATE;
            ++k;
        }
        if (k != pick.kernels.size() || !k) return RAD_E_STATE;
        t.container_id = initial.arch;
        t.container_quant = initial.quant;
        t.selected_name = pick.arch_plugin;
        t.selected_id = pick.arch_id;
        t.selected_quant = pick.arch_quant;
        t.selected = chosen->handle;
        return RAD_OK;
    };
    return ppc_trace::capture(registry, initial.family, *inv, proof, load, cleanup) &&
           proof.authenticate(initial.family, *inv) && !rad::transport::View{}->generation;
} catch (...) { return false; }
} // namespace brl::brt::ppc_inspect
#endif
