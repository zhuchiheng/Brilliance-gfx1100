/* Private W6 loader receipts. One synchronous load on the registry owner
 * thread, consumed while all registered handles are still borrowed. */
#pragma once

#if defined(_WIN32)
#include "brt/ppc_order_win32.h"

#include <array>
#include <functional>
#include <span>
#include <type_traits>
#include <utility>

namespace brl::brt::ppc_trace {
namespace order = ppc_order;
namespace detail {
using order::Flags;
using order::Outcome;
using Plugins = std::vector<rad::Plugin>;
constexpr auto max_kernels = std::size(order::detail::kernels);
constexpr auto arch_count = std::size(order::detail::architectures);
constexpr auto capacity = max_kernels + arch_count + 1;

// The capture owns one reference per successful open, independent of any
// copies of the loader's staged rows. Record acquisition before allocating.
// A failed close consumes the attempt. Never guess whether it can be retried.
enum class Phase { Pending, Filter, Rejected, Unwind, Registered };
struct Receipt {
    void* handle{};
    Phase phase{};
    int status{};
    bool transferred{};
};
struct Cleanup {
    std::array<Receipt, capacity> rows{};
    std::size_t count{};
    std::size_t observations{};
    bool mapping_failed{};
    bool failed{}, finished{};
    bool clean() const noexcept {
        if (failed || !finished || count > capacity) return false;
        for (std::size_t i = 0; i < count; ++i)
            if (rows[i].phase == Phase::Pending || rows[i].status != 0) return false;
        return true;
    }
};

struct References {
    const Plugins* owner;
    Cleanup result{};
    std::array<RadPluginCloseFn, capacity> pending_close{};
    bool draining{};
    // Between the traced pick and final close, the engine has exactly one
    // approved share. No new loading, sharing or early retirement.
    bool held{};
    const rad::Registry* lend{};
    const rad::Registry* detach{};
    bool blocked() const noexcept { return draining || held; }
    const void* observer{};
    bool (*inspect)(const void*, std::span<void* const>){};
    std::size_t expected{};
    bool observing{};

    explicit References(const Plugins& plugins) : owner(&plugins) {}
    References(const References&) = delete;
    References& operator=(const References&) = delete;

    // Identity checks and loader close results are separate evidence. A
    // missing mapping stops further loads but cannot stop cleanup.
    template<class Proof>
    void bind(const Proof& proof, std::size_t size) noexcept {
        expected = size;
        observer = &proof;
        inspect = [](const void* p, std::span<void* const> live) -> bool {
            return static_cast<const Proof*>(p)->modules(live);
        };
    }
    bool observe() noexcept {
        if (!inspect || observing || !expected || expected > capacity || result.count > expected ||
            result.mapping_failed) {
            result.mapping_failed = true;
            return false;
        }
        std::array<void*, capacity> live{};
        for (std::size_t i = 0; i < result.count; ++i)
            if (result.rows[i].phase == Phase::Pending) live[i] = result.rows[i].handle;
        observing = true;
        ++result.observations;
        try {
            if (!inspect(observer, {live.data(), expected})) result.mapping_failed = true;
        } catch (...) { result.mapping_failed = true; }
        observing = false;
        return !result.mapping_failed;
    }
    bool room() const noexcept {
        return !draining && !observing && !result.failed && !result.mapping_failed &&
               result.count < (inspect ? expected : capacity) && result.count < capacity;
    }
    [[nodiscard]] bool acquire(void* h) noexcept {
        if (!h || !room()) { result.failed = true; return false; }
        result.rows[result.count++].handle = h;
        return true;
    }
    std::size_t find(void* h) noexcept {
        for (auto i = result.count; i > 0; --i) {
            const auto& r = result.rows[i-1];
            if (r.handle == h && r.phase == Phase::Pending) return i-1;
        }
        result.failed = true;
        return capacity;
    }
    void prepared(void* h, RadPluginCloseFn callback) noexcept {
        const auto i = find(h);
        if (i != capacity) pending_close[i] = callback;
    }
    void transfer(void* h) noexcept {
        const auto i = find(h);
        if (i == capacity) return;
        result.rows[i].transferred = true;
        pending_close[i] = nullptr; // now closed by the registry
    }
    template<class Drop>
    int release(void* h, Phase phase, Drop&& drop) noexcept {
        const auto i = find(h);
        if (i == capacity || phase == Phase::Pending ||
            (phase == Phase::Registered) != result.rows[i].transferred) {
            result.failed = true;
            return -1;
        }
        auto& row = result.rows[i];
        row.phase = phase;
        row.status = -1;
        if (auto fn = std::exchange(pending_close[i], nullptr)) {
            try { fn(); } catch (...) { result.failed = true; }
        }
        try { row.status = drop(h); } catch (...) {}
        if (row.status != 0) result.failed = true;
        if (inspect) observe();
        return row.status;
    }
    template<class Drop>
    void unwind(Drop&& drop) noexcept {
        for (auto i = result.count; i > 0; --i) {
            auto& r = result.rows[i-1];
            if (r.phase == Phase::Pending && !r.transferred)
                release(r.handle, Phase::Unwind, drop);
        }
    }
};

#if defined(BRL_BRT_PPC_TRACE)
inline thread_local References* session{};
inline References* references(const Plugins& plugins) noexcept {
    return session && session->owner == &plugins ? session : nullptr;
}
#endif

struct Events {
    const Plugins* owner;
    const order::Inventory& inventory;
    const std::size_t kernels;
    std::function<bool(const order::Image&, void*)> check_mapping;
    std::function<bool(const order::Image&)> check_file;

    std::vector<order::Stage> rows{};
    std::array<std::size_t, capacity> registrations{};
    std::size_t pass{}, first{}, limit{}, registered{}, next_filter{};
    void* opening{};
    order::Stage* closing{};
    order::Stage* committing{};
    bool loading{}, inside{}, failed{};
    bool requested{};
    bool verifying{}, listed{}, permitted{};
    void* selected{};

    void reject() noexcept { failed = true; }
    bool refuse() noexcept { reject(); return false; }

    // Verifiers borrow live registry entries. Reject reentry before a
    // callback can retire them, and check the latch before using them again.
    template<class F> bool verify(F&& check) noexcept try {
        if (failed || verifying) return refuse();
        verifying = true;
        struct Reset { bool& value; ~Reset() { value = false; } } reset{verifying};
        if (!check() || failed) return refuse();
        return true;
    } catch (...) { return refuse(); }

    bool mapped(const order::Image& image, void* h) noexcept {
        return verify([&] { return check_mapping(image, h); });
    }

    // Inspection may load a fresh set, but may neither publish transport
    // callbacks nor make that set available for a cached engine startup.
    bool request(const Plugins& plugins, const std::string& home,
                 const std::vector<std::string>& hierarchy, const std::string& arch,
                 const std::string& quant, bool imported, bool tune, bool busy) noexcept try {
        const bool ernie = kernels == max_kernels;
        const auto& rule = ernie ? ppc_profiles::detail::ernie : ppc_profiles::detail::glm;
        if (failed || !loading || requested || inside || pass || busy || imported || tune ||
            owner != &plugins || !plugins.empty() || home.empty() || home != inventory.homes ||
            arch != (ernie ? "ernie55" : "glm5next") || !quant.empty() ||
            hierarchy != rad::rad_split_kernel_list(rule.kernels)) return refuse();
        requested = true;
        return true;
    } catch (...) { return refuse(); }

    bool picked(const Plugins& plugins, const std::string& name, const std::string& id,
                const std::string& quant) noexcept {
        if (!requested || !loading || selected || !complete(plugins) ||
            id != (kernels == max_kernels ? "ernie55" : "glm5next") ||
            name != id || !quant.empty()) return refuse();
        for (const auto& p : plugins) {
            if (p.name != name) continue;
            if (selected || !p.handle || p.kind != RAD_PLUGIN_ARCH || p.arch_claims.size() != 1 ||
                p.arch_claims[0].arch_id != id || p.arch_claims[0].quant != quant) return refuse();
            selected = p.handle;
        }
        return selected || refuse();
    }

    void begin(const Plugins& plugins, bool scan_or_shared) noexcept {
        if (failed || !loading || !requested || inside || scan_or_shared || pass >= 3 || &plugins != owner ||
            plugins.size() != registered) return reject();
        inside = true;
        listed = permitted = false;
        first = rows.size();
        limit = pass == 0 ? kernels : first + (pass == 1 ? arch_count : 1);
    }

    // Validate the whole pass before the first LoadLibraryExW. A late
    // unexpected file must not run its initialization before rejection.
    bool discovered(const std::vector<std::string>& paths) noexcept {
        if (failed || !inside || listed || first != rows.size() ||
            limit > inventory.images.size() || paths.size() != limit - first) return refuse();
        for (auto i = first; i < limit; ++i) {
            const auto& image = inventory.images[i];
            if (image.path != paths[i - first] || image.sha == order::Digest{}) return refuse();
        }
        listed = true;
        return true;
    }
    bool before_open(const std::string& path) noexcept {
        if (failed || !inside || !listed || permitted || opening || rows.size() >= limit ||
            rows.size() >= inventory.images.size()) return refuse();
        const auto& image = inventory.images[rows.size()];
        if (image.path != path || !verify([&] { return check_file(image); })) return refuse();
        permitted = true;
        return true;
    }

    // Called after the existing rank guard and before reading plugin exports.
    // The protected mapping verifier owns the digest evidence, including for
    // images which will disappear before the registry can be inspected.
    bool opened(const std::string& path, void* h) noexcept try {
        if (failed || !inside || !permitted || opening || !h || rows.size() >= limit ||
            rows.size() >= inventory.images.size()) return refuse();
        permitted = false;
        const auto& image = inventory.images[rows.size()];
        for (const auto& s : rows)
            if (s.handle == h && s.outcome != Outcome::FilteredAndClosed) return refuse();
        if (image.path != path || image.sha == order::Digest{} || !mapped(image, h))
            return refuse();
        opening = h;
        return !failed;
    } catch (...) { return refuse(); }

    // Only a successful stage_ reaches this event. Consume the effective
    // values once, without calling optional exports a second time.
    void staged(void* h, const std::string& path, const std::string& name, std::uint32_t kind,
                bool reference, bool generic, bool imports) noexcept try {
        if (failed || !opening || opening != h || rows.size() >= inventory.images.size() ||
            (reference && (generic || imports)) || (generic && imports)) return reject();
        const auto& image = inventory.images[rows.size()];
        const auto expected = pass == 0 ? RAD_PLUGIN_KERNEL : pass == 1 ? RAD_PLUGIN_ARCH : RAD_PLUGIN_QUANT;
        const auto flags = reference ? Flags::Reference : generic ? Flags::Generic :
                           imports ? Flags::Importer : Flags::Plain;
        if (kind != static_cast<std::uint32_t>(expected) || name.empty() ||
            (pass != 0 && flags != Flags::Plain) || image.kind != kind ||
            image.path != path || image.name != name || !mapped(image, h)) return reject();
        rows.push_back({{path, name, kind, image.sha}, h, flags, Outcome::Unknown});
        opening = nullptr;
    } catch (...) { reject(); }

    // Only unresolved rows in this pass may transition, and only after
    // the last stage. Never pass a closed handle back to mapped().
    order::Stage* pending(void* h, const std::string& path, const std::string& name) {
        if (failed || !inside || opening || closing || committing || rows.size() != limit) return nullptr;
        for (auto i = first; i < limit; ++i) {
            auto& s = rows[i];
            if (s.outcome == Outcome::Unknown && h == s.handle && path == s.image.path &&
                name == s.image.name && mapped(s.image, h)) return &s;
        }
        return nullptr;
    }

    void filtering(void* h, const std::string& path, const std::string& name) noexcept try {
        auto* s = pending(h, path, name);
        if (!s || pass != 0 || registered != 0) return reject();
        const auto i = static_cast<std::size_t>(s - rows.data());
        if (i < next_filter) return reject();
        next_filter = i + 1;
        closing = s;
    } catch (...) { reject(); }

    void closed(void* h, int status) noexcept {
        if (failed || !closing || closing->handle != h || status != 0) return reject();
        closing->outcome = Outcome::FilteredAndClosed;
        closing = nullptr;
    }

    bool ready(void* h, const std::string& path, const std::string& name) noexcept try {
        committing = pending(h, path, name);
        if (!committing) reject();
        return !failed;
    } catch (...) { return refuse(); }

    void committed(const Plugins& plugins) noexcept try {
        if (failed || &plugins != owner || registered >= capacity ||
            plugins.size() != registered + 1) return reject();
        const auto& p = plugins.back();
        auto* s = committing;
        if (!s || p.handle != s->handle || p.path != s->image.path || p.name != s->image.name ||
            p.kind != s->image.kind || p.order != static_cast<int>(registered) ||
            p.reference != (s->flags == Flags::Reference) || !mapped(s->image, p.handle)) return reject();
        committing = nullptr;
        registrations[registered++] = static_cast<std::size_t>(s - rows.data());
        s->outcome = Outcome::Registered;
    } catch (...) { reject(); }

    bool end(int status) noexcept {
        if (failed || !inside || opening || closing || committing || status != RAD_OK || rows.size() != limit)
            return refuse();
        for (auto i = first; i < limit; ++i)
            if (rows[i].outcome == Outcome::Unknown) return refuse();
        inside = false;
        ++pass;
        return true;
    }

    bool complete(const Plugins& plugins) const noexcept {
        if (failed || inside || pass != 3 || &plugins != owner || registered != plugins.size())
            return false;
        for (std::size_t i = 0; i < registered; ++i) {
            const auto& p = plugins[i];
            const auto& s = rows[registrations[i]];
            if (p.handle != s.handle || p.path != s.image.path || p.name != s.image.name ||
                p.kind != s.image.kind || p.order != static_cast<int>(i) ||
                p.reference != (s.flags == Flags::Reference)) return false;
        }
        return true;
    }
};

// No global registry extension, selector, environment marker or plugin ABI.
// The loader and caller must be linked into the same host image.
inline thread_local Events* active = nullptr;

// A different registry cannot supply evidence or inherit the observed
// registry's return codes. Reject interleaving but leave its load alone.
inline Events* current(const Plugins& plugins) noexcept {
    if (!active || active->owner == &plugins) return active;
    active->reject();
    return nullptr;
}

template<class Proof>
struct Receipts {
    Events& events;
    const Proof& proof;
    bool authenticate(order::Family family, const order::Inventory& inv) const {
        return events.verify([&] { return proof.authenticate(family, inv); });
    }
    bool mapped(const order::Image& image, void* h) const { return events.mapped(image, h); }
    bool selection(const order::Trace& t) const {
        return events.verify([&] { return proof.selection(t); });
    }
    bool observed(std::size_t i, const order::Stage& s) const {
        if (events.failed || i >= events.rows.size()) return false;
        const auto& r = events.rows[i];
        return r.outcome != Outcome::Unknown && r.outcome == s.outcome && r.handle == s.handle &&
               r.flags == s.flags && r.image == s.image;
    }
};

template<class Proof, class Load>
[[nodiscard]] bool collect(const Plugins& plugins, order::Family family,
                           const order::Inventory& inv, const Proof& proof, Load&& load,
                           order::Trace* retained = nullptr) noexcept try {
    if (active) { active->reject(); return false; }
    const bool ernie = family == order::Family::Ernie55Iq3rsDspark;
    if ((!ernie && family != order::Family::Glm53FlashMtp) || !plugins.empty() ||
        inv.images.size() != (ernie ? capacity : capacity - 1) || inv.binding == order::Digest{})
        return false;
    // Do not borrow the caller's vector across verifier callbacks.
    const order::Inventory snapshot = inv;
    Events events{&plugins, snapshot, ernie ? max_kernels : max_kernels - 1,
                  [&](const order::Image& image, void* h) { return proof.mapped(image, h); },
                  [&](const order::Image& image) { return proof.guarded(image); }};
    struct Reset { ~Reset() { active = nullptr; } } reset;
    active = &events;
    const auto binding = inv.binding;
    if (!events.verify([&] { return proof.authenticate(family, snapshot); })) return false;
    order::Trace trace;
    static_assert(std::is_same_v<decltype(load(trace)), int>);
    events.loading = true;
    const int status = load(trace);
    events.loading = false;
    if (status != RAD_OK || events.failed || !events.selected || events.selected != trace.selected ||
        !events.complete(plugins) || !trace.stages.empty() ||
        trace.binding != order::Digest{} || binding != inv.binding) return false;
    trace.binding = binding;
    trace.stages = events.rows;
    if (!order::matches(family, snapshot, trace, plugins, Receipts<Proof>{events, proof}) ||
        !events.complete(plugins) || inv.binding != snapshot.binding || inv.homes != snapshot.homes ||
        inv.build_root != snapshot.build_root || inv.images != snapshot.images) return false;
    if (retained) *retained = std::move(trace);
    return true;
} catch (...) { return false; }
}  // namespace detail

#if defined(BRL_BRT_PPC_TRACE)
// Both paths use the identical guarded acquisition and observation sequence.
// Only the retained path keeps the successful, already matched stage history.
template<class Proof, class Load>
[[nodiscard]] bool collect_registered(rad::Registry& registry, order::Family family,
        const order::Inventory& inv, const Proof& proof, Load&& load,
        detail::References& refs, order::Trace* retained = nullptr) noexcept {
    if (detail::session != &refs || refs.owner != &registry.plugins() || refs.blocked() ||
        refs.result.count || refs.result.failed || refs.result.mapping_failed ||
        registry.shared() || !registry.load_errors().empty()) return false;
    return detail::collect(registry.plugins(), family, inv, proof,
        [&](order::Trace& trace) -> int {
            static_assert(std::is_same_v<decltype(load(trace)), int>);
            auto sample = [&] { return refs.observe(); };
            if (!detail::active->verify(sample)) return RAD_E_STATE;
            const int status = load(trace);
            if (status == RAD_OK && !detail::active->verify(sample)) return RAD_E_STATE;
            return status;
        }, retained) && !registry.shared() && registry.load_errors().empty();
}

// Future private caller supplies the exact fresh registry, immutable inventory,
// trusted verifier and a synchronous loader returning the original int status.
// It fills only the observed selection and protected header fields of Trace.
// Inspection is synchronous. No borrowed plugin may escape. Teardown also
// runs on refusal or exception, with its own result separate from selection.
template<class Proof, class Load>
[[nodiscard]] bool capture(rad::Registry& registry, order::Family family,
                           const order::Inventory& inv, const Proof& proof, Load&& load,
                           detail::Cleanup& cleanup) noexcept {
    cleanup = {};
    if (detail::active) return detail::active->refuse();
    if (detail::session) { detail::session->result.failed = true; return false; }
    if (registry.shared() || !registry.plugins().empty() || !registry.load_errors().empty()) return false;
    detail::References refs(registry.plugins());
    refs.bind(proof, inv.images.size());
    struct Reset { ~Reset() { detail::session = nullptr; } } reset;
    detail::session = &refs;
    const bool accepted = collect_registered(registry, family, inv, proof, load, refs);
    try {
        registry.close();
        refs.result.finished = refs.draining && registry.plugins().empty();
    } catch (...) { refs.result.failed = true; }
    cleanup = refs.result;
    return accepted && cleanup.clean() && !cleanup.mapping_failed &&
           cleanup.count == inv.images.size() && cleanup.observations == 2 * cleanup.count + 2;
}
#endif
}  // namespace brl::brt::ppc_trace
#endif
