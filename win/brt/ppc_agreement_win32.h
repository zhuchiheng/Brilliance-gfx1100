/* Private W6 inspection agreement. Serial startup, one owner per rank.
 * No activation, transport publication or engine admission. */
#pragma once

#if defined(_WIN32)
#include "brt/ppc_inputs_win32.h"
#include "brt/ppc_images_win32.h"
#include "brt/ppc_trace_win32.h"
#include "brt/ppc_inspect_win32.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <type_traits>
#include <vector>

namespace brl::brt::ppc_agreement {
namespace wire = ppc_launch;
namespace job = rad::ppc;
using wire::Digest;
using wire::Error;
using wire::Result;
using ppc_profiles::Family;
using Cleanup = ppc_trace::detail::Cleanup;

// Local copy of protected supervisor observations. Neither native vectors
// nor handles cross the control section. The independent manifest must come
// from the launch authority, never from files.bytes.
struct Authority {
    Family family = Family::Unsupported;
    Digest generation{}, inputs{};
    ppc_images::Observation files;
};

namespace detail {
namespace pins = ppc_inputs::detail;
namespace order = ppc_order::detail;
using Sha = ppc_identity::detail::Sha;

// The caller retains the process handle. Check the PID and birth stamp
// together, including on the supervisor side before publication.
inline bool process(HANDLE h, const wire::Process& p) noexcept {
    FILETIME born{}, exited{}, kernel{}, user{};
    return h && p.pid.get() && GetProcessId(h) == p.pid.get() &&
           GetProcessTimes(h, &born, &exited, &kernel, &user) &&
           ((std::uint64_t{born.dwHighDateTime} << 32) | born.dwLowDateTime) == p.created.get() &&
           WaitForSingleObject(h, 0) == WAIT_TIMEOUT;
}

inline std::size_t plugins(Family family) noexcept {
    if (family == Family::Ernie55Iq3rsDspark) return ppc_trace::detail::capacity;
    if (family == Family::Glm53FlashMtp) return ppc_trace::detail::capacity - 1;
    return 0;
}

inline bool exact(Family family, const ppc_inputs::Evidence& e) {
    if (!plugins(family) || e.family != family || e.binding == Digest{} ||
        e.expert_identity == Digest{} || !e.quant || !e.quant->empty()) return false;
    const bool overlay = family == Family::Ernie55Iq3rsDspark;
    const auto& l = overlay ? pins::ernie : pins::glm;
    using ppc_profiles::detail::digest;
    return e.arch == l.arch && e.trunk == l.trunk && e.rows == l.rows &&
           e.source == (overlay ? ppc_inputs::Source::External : ppc_inputs::Source::Vocabulary) &&
           digest(e.profile, l.rule.profile_sha) && digest(e.expert, l.rule.expert_sha) &&
           pins::pinned(l, e.tables) && digest(e.chat, l.chat);
}

inline bool manifest_digest(Family family, std::span<const Digest> manifest, Digest& out) {
    out = {};
    const auto n = plugins(family);
    if (!n || manifest.size() != n + std::size(ppc_images::detail::adjacent) + 1) return false;
    Sha h;
    h.text("brt/w6/manifest/1");
    h.number(static_cast<std::uint64_t>(family));
    h.number(manifest.size());
    for (const auto& sha : manifest) {
        if (sha == Digest{}) return false;
        h.digest(sha);
    }
    return h.finish(out);
}

// Check the ordered manifest against a sealed input binding at IPC decode.
// This alone cannot witness use of the profile or any rank-local file.
inline bool manifest_ids(Family family, const Digest& binding,
        std::span<const Digest> manifest, wire::Identities& out) {
    out = {};
    Digest ordered{};
    if (binding == Digest{} || !manifest_digest(family, manifest, ordered)) return false;
    const auto n = plugins(family);
    // Same order as ppc_images::detail::expected, including filtered DLLs.
    static_assert(std::wstring_view(ppc_images::detail::adjacent[1]) == L"amdhip64_7.dll");
    out = {manifest.back(), manifest[n + 1], ordered, binding};
    return true;
}

}  // namespace detail

// W6-only descriptor convention. Compute BEFORE seal, from the approved
// ordered bytes and the guarded inputs. No cycle through the image binding,
// which also depends on the sealed generation. Preserve IDENT's normal seed.
[[nodiscard]] inline bool identities(Family family, const ppc_inputs::Evidence& inputs,
        std::span<const Digest> manifest, wire::Identities& out) {
    out = {};
    return detail::exact(family, inputs) &&
           detail::manifest_ids(family, inputs.binding, manifest, out);
}

// Only after all four suspended children have identities. Hash the existing
// byte-aligned, padding-free wire descriptor, including the supervisor's
// creation time, job, generation, policy, rank order, names and budgets.
[[nodiscard]] inline bool generation(const wire::Descriptor& d, Digest& out) noexcept {
    out = {};
    if (d.world.get() != 4 || wire::validate(d) != Error::Ok ||
        d.budget.guards.yaml_limit.get() != 100 * job::kGiB) return false;
    detail::Sha h;
    h.text("brt/w6/generation/1");
    h.field(&d, sizeof d);
    return h.finish(out);
}

// Supervisor only, once per held pair. Consumes its projection, never a
// child's. Caller retains both owners until the last rank has drained.
[[nodiscard]] inline bool supervisor(const job::Ctl& ctl, const wire::Descriptor& d,
        Family family, ppc_inputs::Owner& inputs, ppc_images::Owner& files,
        std::span<const Digest> manifest, Authority& out) noexcept try {
    out = {};
    ppc_inputs::Evidence e;
    wire::Identities ids;
    Authority a;
    const auto current = [&] {
        return ctl.rank() == -1 && wire::matches_job(d, ctl) == Error::Ok &&
               !ctl.header()->launch_bytes.load() && detail::process(GetCurrentProcess(), d.supervisor);
    };
    if (!generation(d, a.generation) || !current() || !inputs.evidence(e) ||
        !identities(family, e, manifest, ids) || ids != d.ids ||
        !files.evidence(a.files) || a.files.binding == Digest{}) return false;
    const auto* inv = files.compare(a.files, manifest);
    const auto reader = inputs.reader();
    if (!inv || !reader || reader->fleet.models.size() != 1 ||
        reader->fleet.models.front().cfg.radiance_home != inv->homes ||
        !files.bound(family, a.generation, e.binding, *inv) || !current()) return false;
    for (int i = 0; i < 4; ++i)
        if (inputs.inspection_rank(i, inv->build_root, inv->homes)) return false;
    a.family = family;
    a.inputs = e.binding;
    out = std::move(a);
    return true;
} catch (...) { out = {}; return false; }

// Recheck the published job on the supervisor's original process handles.
// Do not reopen by PID. The caller keeps all four handles and both owners
// through the final observation, even if a different rank has already exited.
enum class SupervisorStep { Published, Joined };

[[nodiscard]] inline bool verify_supervisor(const job::Ctl& ctl, const wire::Descriptor& d,
        const Authority& a, ppc_inputs::Owner& inputs, ppc_images::Owner& files,
        std::span<const Digest> manifest, std::span<const HANDLE> children,
        SupervisorStep step) noexcept try {
    if (children.size() != 4 || (step != SupervisorStep::Published && step != SupervisorStep::Joined))
        return false;
    const auto current = [&] {
        if (ctl.rank() != -1 || wire::matches_job(d, ctl) != Error::Ok ||
            !detail::process(GetCurrentProcess(), d.supervisor) ||
            ctl.header()->launch_bytes.load(std::memory_order_acquire) != sizeof d ||
            std::memcmp(ctl.header()->launch, &d, sizeof d)) return false;
        for (std::size_t i = 0; i < children.size(); ++i) {
            const auto& expected = d.ranks[i].process;
            const auto h = children[i];
            if (step == SupervisorStep::Published) {
                if (!detail::process(h, expected)) return false;
                continue;
            }
            FILETIME born{}, exited{}, kernel{}, user{};
            DWORD status = STILL_ACTIVE;
            if (!h || WaitForSingleObject(h, 0) != WAIT_OBJECT_0 ||
                !GetExitCodeProcess(h, &status) || status != 0 || GetProcessId(h) != expected.pid.get() ||
                !GetProcessTimes(h, &born, &exited, &kernel, &user) ||
                ((std::uint64_t{born.dwHighDateTime} << 32) | born.dwLowDateTime) != expected.created.get())
                return false;
        }
        return true;
    };
    Digest generation_now{};
    ppc_inputs::Evidence e;
    ppc_images::Observation observed;
    wire::Identities ids;
    if (!generation(d, generation_now) || generation_now != a.generation || !current() ||
        !inputs.evidence(e) || e.binding != a.inputs || !identities(a.family, e, manifest, ids) ||
        ids != d.ids || !files.evidence(observed) || observed != a.files) return false;
    return files.recheck(a.family, a.generation, a.inputs, a.files, manifest) && current();
} catch (...) { return false; }

struct Report {
    bool agreed{}, inspected{};
    card_file::Finish images{}, inputs{};
    [[nodiscard]] bool complete() const noexcept {
        return agreed && inspected && images.intact && images.released &&
               inputs.intact && inputs.released;
    }
};

namespace detail {
// Exact rank-major exchange. A common hash alone would accept repeated
// observations of one rank. No native objects, local addresses or padding.
struct Common {
    wire::U32 version, family;
    Digest generation, inputs, profile, images, selected;
    wire::Text<16> arch;
    wire::U32 empty_quant;
    bool operator==(const Common&) const = default;
};
struct Vote {
    Common common;
    wire::U32 index;
    wire::Rank self;
    bool operator==(const Vote&) const = default;
};
static_assert(alignof(Vote) == 1 && sizeof(Vote) == 240 && sizeof(Vote) <= job::kAgreeBytes);
static_assert(std::is_trivially_copyable_v<Vote> && std::has_unique_object_representations_v<Vote>);

// Called after traced capture or while its registered rows are still held.
// Proof::selection and order::matches require the exact protected header,
// named plugin, observed pick and mapped handle, and an explicit empty
// descriptor. Recover the unique selected file
// from that checked order. A Cleanup alone can never establish selection.
inline bool selection(const Authority& a, const ppc_inputs::Evidence& e,
                      const Cleanup& c, Common& out, const ppc_order::Trace* held = nullptr) {
    out = {};
    const auto n = plugins(a.family);
    if (!exact(a.family, e) || e.binding != a.inputs || c.failed || c.mapping_failed ||
        c.count != n || a.files.bytes.size() < n) return false;
    if (held) {
        if (c.finished || held->binding != a.files.binding || held->stages.size() != n ||
            !held->selected || held->selected_id != e.arch || held->selected_name != e.arch ||
            held->container_id != e.arch || held->selected_quant != e.quant ||
            held->container_quant != e.quant) return false;
    } else if (!c.clean()) return false;
    std::size_t observations = 2 * n + 2;
    const bool overlay = a.family == Family::Ernie55Iq3rsDspark;
    const auto kernels = std::size(order::kernels) - (overlay ? 0 : 1);
    Digest selected{};
    using Phase = ppc_trace::detail::Phase;
    for (std::size_t i = 0; i < n; ++i) {
        const auto& row = c.rows[i];
        bool keep = true;
        if (i < kernels) {
            const auto& k = order::kernels[i + (overlay ? 0 : 1)];
            keep = (overlay ? k.ernie : k.glm) >= 0;
        } else if (i - kernels < std::size(order::architectures) &&
                   e.arch == order::architectures[i - kernels].name) {
            if (selected != Digest{}) return false;
            if (held && held->selected != row.handle) return false;
            selected = a.files.bytes[i];
        }
        if (!row.handle || row.status != 0 || row.transferred != keep ||
            row.phase != (keep ? (held ? Phase::Pending : Phase::Registered) : Phase::Filter))
            return false;
        if (held) {
            const auto& stage = held->stages[i];
            using Outcome = ppc_order::Outcome;
            if (stage.image.sha != a.files.bytes[i] || stage.handle != row.handle ||
                stage.outcome != (keep ? Outcome::Registered : Outcome::FilteredAndClosed)) return false;
            if (keep) --observations; // each registered close still owes one module check
        }
    }
    if (c.observations != observations || selected == Digest{} || !out.arch.set(e.arch)) return false;
    out.version = held ? 2 : 1;
    out.family = static_cast<std::uint32_t>(a.family);
    out.generation = a.generation;
    out.inputs = e.binding;
    out.profile = e.profile;
    out.images = a.files.binding;
    out.selected = selected;
    out.empty_quant = 1;
    return true;
}

// Compare the actual final journal against the pre-vote snapshot. Filtered
// bases may have been reused in a later pass, so compare by acquisition slot.
inline bool settled(const Cleanup& before, const Cleanup& after) noexcept {
    using Phase = ppc_trace::detail::Phase;
    if (before.finished || before.failed || before.mapping_failed || !before.count ||
        !after.clean() || after.mapping_failed || after.count != before.count ||
        after.observations != 2 * after.count + 2) return false;
    auto expected = before.observations;
    for (std::size_t i = 0; i < before.count; ++i) {
        const auto& a = before.rows[i];
        const auto& b = after.rows[i];
        if (!a.handle || a.handle != b.handle || a.transferred != b.transferred || a.status ||
            a.phase != (a.transferred ? Phase::Pending : Phase::Filter) ||
            b.phase != (a.transferred ? Phase::Registered : Phase::Filter)) return false;
        if (a.transferred) ++expected;
    }
    return expected == after.observations;
}

// Local owns the guarded bytes and obtains fresh rank facts. The synthetic
// fixture supplies only this seam and a Ctl stand-in. Only cancel() may race
// the startup thread. Notify the link as well to wake a blocked Ctl call.
class Round final {
    enum class State { Fresh, Checking, Consumed, Refused, Closed };
    std::atomic<State> state_{State::Fresh};
    Cleanup cleanup_{};
    bool inspected_{};

    template<class Control, class Local>
    Result check(Control& ctl, Local& local, const wire::Descriptor& d, const Authority& a,
                 std::span<const Digest> manifest, std::uint64_t seed) {
        const int rank = ctl.rank();
        Digest gen{};
        if (!generation(d, gen) || a.generation != gen || a.inputs != d.ids.config ||
            !plugins(a.family) || a.files.binding == Digest{} ||
            a.files.bytes.size() != manifest.size() ||
            !std::equal(manifest.begin(), manifest.end(), a.files.bytes.begin()))
            return {Error::Identity, rank};

        wire::RankFacts facts;
        const auto live = [&]() -> Error {
            if (state_ != State::Checking || !ctl.on() || ctl.aborted() || ctl.stopped() ||
                !local.idle()) return Error::Stopped;
            facts = {};
            if (!local.sample(facts) || facts.rank != rank) return Error::Incomplete;
            if (const auto e = wire::check_control(d, facts, ctl); e != Error::Ok) return e;
            const auto& h = *ctl.header();
            if (h.launch_bytes.load(std::memory_order_acquire) != sizeof d ||
                std::memcmp(h.launch, &d, sizeof d)) return Error::Control;
            return state_ == State::Checking && local.idle() ? Error::Ok : Error::Stopped;
        };
        if (const auto e = live(); e != Error::Ok) return {e, rank};
        if (ctl.header()->rank[rank].state.load() != job::kRankStarting)
            return {Error::Incomplete, rank};

        ppc_inputs::RankEvidence first;
        wire::Identities ids;
        if (!local.witness(a.inputs, first) || first.rank != rank ||
            !identities(a.family, first.inputs, manifest, ids) || ids != d.ids)
            return {Error::Identity, rank};
        const auto retained = [&] {
            ppc_inputs::RankEvidence again;
            ppc_images::Observation files;
            return local.witness(a.inputs, again) && again.rank == rank &&
                   again.inputs == first.inputs && local.files.evidence(files) && files == a.files;
        };
        if (const auto e = live(); e != Error::Ok) return {e, rank};
        Common common{};
        constexpr bool holds = requires { local.selection_trace(); };
        if (!local.inspect(rank, a, manifest, cleanup_)) return {Error::Identity, rank};
        const ppc_order::Trace* trace = nullptr;
        if constexpr (holds) trace = &local.selection_trace();
        if (!selection(a, first.inputs, cleanup_, common, trace)) return {Error::Identity, rank};
        inspected_ = true;
        if (!retained()) return {Error::Identity, rank};
        if (const auto e = live(); e != Error::Ok) return {e, rank};

        // Validate every slot, including our own echo, before advancing
        // locally into the ordinary descriptor and configuration rounds.
        if (ctl.header()->rank[rank].state.load() != job::kRankStarting)
            return {Error::Incomplete, rank};
        ctl.set_state(job::kRankAgreeing);
        const Vote mine{common, static_cast<std::uint32_t>(rank), facts.self};
        std::array<Vote, job::kMaxRanks> votes{};
        if (const int rc = ctl.agree_all(holds ? "ident.w6.v2" : "ident.w6.v1",
                                         &mine, sizeof mine, votes.data()))
            return {Error::Agreement, -1, rc};
        if (const auto e = live(); e != Error::Ok) return {e, rank};
        for (std::uint32_t i = 0; i < 4; ++i) {
            if (votes[i] != Vote{common, i, d.ranks[i]})
                return {Error::Peer, static_cast<int>(i)};
            if (ctl.header()->rank[i].state.load() != job::kRankAgreeing)
                return {Error::Incomplete, static_cast<int>(i)};
        }
        if (!retained()) return {Error::Identity, rank};
        if (const auto e = live(); e != Error::Ok) return {e, rank};
        const auto hash = job::fnv1a(&common, sizeof common, seed);
        const auto result = wire::agree(d, facts, ctl, hash);
        if (result.error != Error::Ok) return result;
        if (!retained()) return {Error::Identity, rank};
        if (const auto e = live(); e != Error::Ok) return {e, rank};
        const auto bound = wire::bound_hash(d, hash);
        const auto agreed = [&]() -> Result {
            if constexpr (holds) {
                // Revalidate the owner after the last external sampler,
                // then check the control bytes immediately before the loan.
                if (!retained()) return {Error::Identity, rank};
                if (state_ != State::Checking || !local.idle()) return {Error::Stopped, rank};
                if (const auto e = wire::check_control(d, facts, ctl); e != Error::Ok)
                    return {e, rank};
                const auto& h = *ctl.header();
                if (h.launch_bytes.load(std::memory_order_acquire) != sizeof d ||
                    std::memcmp(h.launch, &d, sizeof d)) return {Error::Control, rank};
            }
            for (int i = 0; i < 4; ++i) {
                const auto& row = ctl.header()->rank[i];
                if (row.state.load() != job::kRankAgreeing || row.cfg_hash.load() != bound)
                    return {Error::Incomplete, i};
            }
            return {Error::Ok};
        };
        if constexpr (holds) {
            if (const auto r = agreed(); r.error != Error::Ok) return r;
            const auto used = local.visit();
            if (used.error != Error::Ok) return used;
            if (const auto e = live(); e != Error::Ok) return {e, rank};
        }
        return agreed();
    }

public:
    Round() = default;
    Round(const Round&) = delete;
    Round& operator=(const Round&) = delete;

    void cancel() noexcept {
        auto s = state_.load();
        while (s != State::Closed && s != State::Refused &&
               !state_.compare_exchange_weak(s, State::Refused)) {}
    }

    template<class Control, class Local>
    [[nodiscard]] Result run(Control& ctl, Local& local, const wire::Descriptor& descriptor,
            const Authority& supervisor_copy, std::span<const Digest> approved,
            std::uint64_t seed) noexcept {
        auto s = State::Fresh;
        if (!state_.compare_exchange_strong(s, State::Checking)) {
            cancel();
            return {Error::Incomplete};
        }
        Result result;
        try {
            // No borrowing mutable supervisor or manifest storage through
            // callbacks. Bound both copies before allocating.
            const auto count = plugins(supervisor_copy.family);
            if (count && approved.size() == count + std::size(ppc_images::detail::adjacent) + 1 &&
                supervisor_copy.files.bytes.size() == approved.size()) {
                const auto d = descriptor;
                const auto a = supervisor_copy;
                const std::vector<Digest> manifest(approved.begin(), approved.end());
                result = check(ctl, local, d, a, manifest, seed);
            }
        } catch (...) { result = {Error::Incomplete}; }
        s = State::Checking;
        if (result.error == Error::Ok && state_.compare_exchange_strong(s, State::Consumed))
            return result;
        cancel();
        return result.error == Error::Ok ? Result{Error::Stopped} : result;
    }

    // Retain failed close evidence. Never retry a handle or skip the second
    // owner if the first reports failure. Caller has joined every borrower.
    template<class Images, class Inputs>
    [[nodiscard]] Report finish(Images& files, Inputs& inputs) noexcept {
        auto s = state_.load();
        if (s == State::Checking) { cancel(); return {}; }
        s = state_.exchange(State::Closed);
        if (s == State::Closed) return {};
        const auto f = files.finish();
        const auto i = inputs.finish();
        return {s == State::Consumed, inspected_, f, i};
    }
    const Cleanup& cleanup() const noexcept { return cleanup_; }
};
}  // namespace detail

#if defined(BRL_BRT_PPC_TRACE)
// The real path accepts no caller-supplied "inspected" bit or Cleanup.
// Supply the actual borrowed RankUse and fresh, independent observations of
// the process, supervisor, device, policy and settings at each checkpoint.
class Rank final {
    detail::Round round_;

    template<class Sample>
    struct Local {
        ppc_inputs::Owner& inputs;
        ppc_images::Owner& files;
        const ppc_inputs::RankUse& use;
        Sample& observe;
        job::Ctl& ctl;
        HANDLE supervisor;

        bool sample(wire::RankFacts& f) {
            return observe(f) && detail::process(GetCurrentProcess(), f.self.process) &&
                   detail::process(supervisor, f.supervisor);
        }
        bool idle() const {
            return job::link_ctl() == &ctl && !job::link_stop_requested() && !job::link_abort_requested() &&
                   !job::link_leaving_requested() && !rad::transport::View{}->generation;
        }
        bool witness(const Digest& binding, ppc_inputs::RankEvidence& e) {
            return inputs.rank_evidence(use, binding, e);
        }
        bool inspect(int rank, const Authority& a, std::span<const Digest> manifest,
                     Cleanup& cleanup) {
            return ppc_inspect::inspect(inputs, files, rank, a.generation, a.inputs,
                                        a.files, manifest, cleanup);
        }
    };
public:
    ppc_inputs::Owner inputs;
    ppc_images::Owner files;

    // No callback or transport action follows automatically. On any failure
    // post the startup fault immediately, before logging or draining readers.
    template<class Sample>
    [[nodiscard]] Result agree(job::Ctl& ctl, const wire::Descriptor& descriptor,
            const Authority& a, std::span<const Digest> approved, const ppc_inputs::RankUse& use,
            HANDLE supervisor, Sample&& sample, std::uint64_t seed) noexcept {
        Local<Sample> local{inputs, files, use, sample, ctl, supervisor};
        const auto r = round_.run(ctl, local, descriptor, a, approved, seed);
        if (r.error != Error::Ok && job::link_ctl() == &ctl) ctl.startup_exception();
        return r;
    }
    void cancel() noexcept { round_.cancel(); }
    const Cleanup& cleanup() const noexcept { return round_.cleanup(); }
    [[nodiscard]] Report finish() noexcept { return round_.finish(files, inputs); }
};
#endif
}  // namespace brl::brt::ppc_agreement
#endif
