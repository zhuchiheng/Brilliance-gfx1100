/* Private W6 inspection. No descriptor, supervisor projection or approved
 * manifest is an observation source. No device selection or engine claim. */
#pragma once
#if defined(_WIN32)
#include "brt/ppc_agreement_win32.h"
#include "brt/ppc_rank_win32.h"
#if defined(BRL_BRT_PPC_CONSUME)
#include "brt/ppc_consume_win32.h"
#endif

namespace brl::brt::ppc_sample {
namespace wire = ppc_launch;
namespace job = rad::ppc;
namespace rank = ppc_rank;

// Supplied by the authenticated local bootstrap, independently of the
// published packet. The ordinal names the unrestricted HIP enumeration.
struct Assignment {
    int physical = -1, bus = -1;
    std::uint64_t generation{};
};

namespace detail {
inline bool launch(const rank::Inputs& env, const Assignment& a, unsigned& physical) {
    if (a.physical < 0 || a.physical > 255 || a.bus < 0 || a.bus > 255 || !a.generation ||
        env.get(kRankRuntime) != "brt-3" || env.values.contains(rank::kBound)) return false;
    for (const auto* key : {"BRILLIANCE_DEVICE", "RADIANCE_PIPE_STAGE", "RADIANCE_PIPE_REQUIRED",
                            "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"})
        if (env.values.contains(key)) return false;
    const auto seam = env.get("BRILLIANCE_PPC_SEAM");
    if (!seam.empty() && seam != "0" && seam != "off" && seam != "false") return false;
    const auto mb = env.get("BRILLIANCE_MAILBOX_SECTIONS");
    std::uint64_t gen{};
    return (mb == "1" || mb == "on") &&
           rank::decimal(env.get("HIP_VISIBLE_DEVICES"), physical) &&
           physical == static_cast<unsigned>(a.physical) &&
           (!env.values.contains(rank::kGeneration) ||
            (rank::decimal(env.get(rank::kGeneration), gen) && gen == a.generation));
}

inline bool policy(const rank::Inputs& env, const Assignment& a, const rad::Config& c,
                   std::int64_t ring_bytes, wire::RankFacts& f, DWORD& parent) {
    f = {};
    parent = 0;
    const auto value = [&](const char* key) -> const char* {
        const auto it = env.values.find(key);
        return it == env.values.end() ? nullptr : it->second.c_str();
    };
    std::string bad;
    unsigned physical{}, ring = static_cast<unsigned>(job::kDefaultRingBytes / job::kMiB);
    if (!c.process_per_card || !job::ppc_wanted(c.process_per_card, value(job::kEnvPpc), nullptr, &bad) ||
        !bad.empty() || !job::config_refusals(c).empty() || !c.devices.empty() ||
        c.tp_wire_exact != 1 || !launch(env, a, physical) ||
        !rank::decimal(env.get(job::kEnvRank), f.rank) || f.rank != c.ppc_rank ||
        !rank::decimal(env.get(job::kEnvWorld), f.world) || f.world != 4 || f.world != c.tp ||
        f.rank < 0 || f.rank >= f.world || !f.job.set(env.get(job::kEnvJob)) ||
        !wire::detail::job_ok(f.job.view()) || !rank::decimal(env.get(job::kEnvSupervisor), parent) ||
        !parent ||
        (value(job::kEnvRingMib) && !rank::decimal(env.get(job::kEnvRingMib), ring)) ||
        ring < 1 || ring > 256 || ring_bytes != ring * job::kMiB) return false;
    f.self.physical = physical;
    f.mailbox_sections = true;
    f.exact_wire = true;
    f.protocol = wire::kProtocol;
    auto& g = f.guards;
    g.floor = job::kDefaultFloor;
    if (c.ppc_pin_limit_gib != 100 || !rank::gib(c.ppc_pin_limit_gib, g.yaml_limit) ||
        (value(job::kEnvRamFloor) && !rank::gib(env.get(job::kEnvRamFloor), g.floor)) ||
        g.floor.get() < job::kDefaultFloor ||
        g.floor.get() != static_cast<std::uint64_t>(job::ram_floor(value(job::kEnvRamFloor))) ||
        (value(job::kEnvPinLimit) && !rank::gib(env.get(job::kEnvPinLimit), g.env_limit))) return false;
    if (value("BRILLIANCE_PIN_LIMIT_GIB")) {
        std::uint64_t n{};
        if (!rank::decimal(env.get("BRILLIANCE_PIN_LIMIT_GIB"), n) || !n || n > (INT64_MAX >> 30))
            return false;
        g.process_override = n * job::kGiB;
    }
    return true;
}

inline bool card(const Assignment& a, const wire::RankFacts& f) {
    const auto bdf = f.self.bdf.view();
    if (!f.discrete || f.visible != 1 || f.device != 0 || !wire::detail::bdf_ok(bdf) ||
        !f.self.cap.get() || !wire::detail::cap_ok(f.self.shared.get(),
            f.guards.process_override.get(), f.self.cap.get())) return false;
    int bus = -1;
    const auto parsed = std::from_chars(bdf.data() + 5, bdf.data() + 7, bus, 16);
    return parsed.ec == std::errc{} && parsed.ptr == bdf.data() + 7 && bus == a.bus;
}

inline bool identities(const ppc_inputs::RankEvidence& inputs, const ppc_images::Observation& images,
                       wire::RankFacts& f) {
    return inputs.rank == f.rank && images.binding != wire::Digest{} &&
           ppc_agreement::identities(inputs.inputs.family, inputs.inputs, images.bytes, f.ids);
}
}  // namespace detail

#if defined(BRL_BRT_PPC_CONSUME)
class Sampler final {
    friend struct ppc_consume::Adapter;
    struct Live {
        job::Ctl& ctl;
        HANDLE parent;
        ppc_inputs::Owner& inputs;
        ppc_images::Owner& files;
        const ppc_inputs::RankUse& use;
        std::span<const wire::Digest> approved;
    };
    Assignment assignment_;
    rank::Inputs initial_;
    wire::Digest environment_{};
    bool attempted_{}, ready_{};
    const Live* live_{};

public:
    Sampler() = default;
    Sampler(const Sampler&) = delete;
    Sampler& operator=(const Sampler&) = delete;
    // Freeze once before device dispatch. Pass &sample and this object as
    // dispatch's context. The synchronous visitor receives the same object.
    [[nodiscard]] bool freeze(Assignment assignment) noexcept;
    static bool sample(void*, const rad::Config&, wire::RankFacts&) noexcept;
    void* visitor_data{};
};
#endif
}  // namespace brl::brt::ppc_sample
#endif
