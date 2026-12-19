/* Private W6 inspection round. The launcher owns admission, the control
 * section, process handles, suspension and drain. No entry point or resume. */
#pragma once
#if defined(_WIN32)
#include "brt/ppc_agreement_win32.h"
#if defined(BRL_BRT_PPC_CONSUME)
#include "brt/ppc_consume_win32.h"
#include "brt/ppc_rank_win32.h"
#endif

namespace brl::brt::ppc_round {
namespace ag = ppc_agreement;
namespace wire = ppc_launch;
namespace job = rad::ppc;
using ag::Family;
using wire::Digest;
using wire::Error;
using Handle = ppc_identity::detail::Handle;

namespace detail {
// A separate, unnamed section. Only the supervisor has write access. Its
// read-only duplicate is inherited by the four suspended children. The
// generation covers the entire descriptor, including every PID and birth.
constexpr auto capacity = ppc_trace::detail::capacity + std::size(ppc_images::detail::adjacent) + 1;
struct Record {
    wire::U32 version, bytes, family, count;
    Digest generation, inputs, images;
    std::array<Digest, capacity> observed;
    bool operator==(const Record&) const = default;
};
static_assert(sizeof(Record) == 112 + 32 * capacity && alignof(Record) == 1);
static_assert(std::is_trivially_copyable_v<Record> && std::has_unique_object_representations_v<Record>);

inline bool shape(Family family, std::span<const Digest> approved) {
    const auto n = ag::detail::plugins(family);
    return n && approved.size() == n + std::size(ppc_images::detail::adjacent) + 1 &&
           approved.size() <= capacity &&
           std::none_of(approved.begin(), approved.end(), [](const Digest& d) { return d == Digest{}; });
}

inline bool encode(const ag::Authority& a, Record& out) {
    out = {};
    if (!shape(a.family, a.files.bytes) || a.generation == Digest{} ||
        a.inputs == Digest{} || a.files.binding == Digest{}) return false;
    out.version = 1;
    out.bytes = sizeof out;
    out.family = static_cast<std::uint32_t>(a.family);
    out.count = static_cast<std::uint32_t>(a.files.bytes.size());
    out.generation = a.generation;
    out.inputs = a.inputs;
    out.images = a.files.binding;
    std::copy(a.files.bytes.begin(), a.files.bytes.end(), out.observed.begin());
    return true;
}

// The trusted manifest is a separate argument. Never approve the contents
// of the section by using them as their own reference. Adapter rederives
// all four identities from the actual rank reader before loading plugins.
inline bool decode(const Record& r, const wire::Descriptor& d, Family family,
                   std::span<const Digest> approved, ag::Authority& out) {
    out = {};
    Digest gen{};
    if (!shape(family, approved) || r.version.get() != 1 || r.bytes.get() != sizeof r ||
        r.family.get() != static_cast<std::uint32_t>(family) || r.count.get() != approved.size() ||
        !ag::generation(d, gen) || r.generation != gen || r.inputs != d.ids.config ||
        r.images == Digest{}) return false;
    wire::Identities expected{};
    if (!ag::detail::manifest_ids(family, r.inputs, approved, expected) || expected != d.ids)
        return false;
    for (std::size_t i = 0; i < capacity; ++i)
        if (r.observed[i] != (i < approved.size() ? approved[i] : Digest{})) return false;
    ag::Authority a{family, gen, r.inputs, {r.images, {}}};
    a.files.bytes.assign(r.observed.begin(), r.observed.begin() + approved.size());
    out = std::move(a);
    return true;
}

inline bool close(Handle& h) noexcept {
    return !h || CloseHandle(h.release()) != 0;
}
inline bool read(HANDLE h, Record& out) noexcept {
    out = {};
    auto* view = h ? MapViewOfFile(h, FILE_MAP_READ, 0, 0, sizeof out) : nullptr;
    if (!view) return false;
    std::memcpy(&out, view, sizeof out);
    return UnmapViewOfFile(view) != 0;
}

class Channel final {
    Handle writer_, reader_;
    bool used_{}, failed_{};
public:
    HANDLE create() noexcept {
        if (used_) return nullptr;
        used_ = true;
        writer_.reset(CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE,
                                         0, sizeof(Record), nullptr));
        HANDLE h{};
        const auto self = GetCurrentProcess();
        if (!writer_ || !DuplicateHandle(self, writer_.get(), self, &h, FILE_MAP_READ, TRUE, 0))
            return nullptr;
        reader_.reset(h);
        return h;
    }
    bool seal(const Record& r) noexcept {
        if (!writer_ || !reader_ || failed_ ||
            !SetHandleInformation(reader_.get(), HANDLE_FLAG_INHERIT, 0)) return false;
        auto* v = MapViewOfFile(writer_.get(), FILE_MAP_WRITE, 0, 0, sizeof r);
        if (!v) return false;
        std::memcpy(v, &r, sizeof r);
        const bool unmapped = UnmapViewOfFile(v) != 0;
        const bool closed = close(writer_);
        Record copy{};
        failed_ = !unmapped || !closed || !read(reader_.get(), copy) || copy != r;
        return !failed_;
    }
    bool finish() noexcept {
        const bool w = close(writer_);
        const bool r = close(reader_);
        return w && r && !failed_;
    }
};

inline bool rows(const job::CtlHeader& h, bool done) noexcept {
    const auto hash = h.rank[0].cfg_hash.load();
    if (h.abort.load() || h.stop.load() || (hash != 0) != done) return false;
    for (int i = 0; i < 4; ++i) {
        const auto& r = h.rank[i];
        if (r.state.load() != (done ? job::kRankDone : job::kRankNone) ||
            r.cfg_hash.load() != hash || r.exit_code.load()) return false;
    }
    return true;
}
}  // namespace detail

struct Source {
    Family family = Family::Unsupported;
    std::string profile, profiles_root, build_root;
    std::vector<Digest> approved;
    // Supplied independently by the launcher build. Never derive this from
    // the current directory, child environment or shared section.
    Digest manifest_pin{};

    [[nodiscard]] bool pinned() const {
        Digest actual{};
        return manifest_pin != Digest{} && detail::shape(family, approved) &&
               ag::detail::manifest_digest(family, approved, actual) && actual == manifest_pin;
    }
};

struct Receipt {
    bool published{}, joined{}, channel{};
    card_file::Finish images{}, inputs{};
    [[nodiscard]] bool complete() const noexcept {
        return published && joined && channel && images.intact && images.released &&
               inputs.intact && inputs.released;
    }
};

// One serial attempt. Keep the Ctl, this object and the original process
// handles alive until finish_after_drain, including on partial launch.
class Supervisor final {
    job::Ctl& ctl_;
    ppc_inputs::Owner inputs_;
    ppc_images::Owner files_;
    detail::Channel channel_;
    ag::Authority authority_;
    Source source_{};
    wire::Descriptor d_{};
    std::array<HANDLE, 4> children_{};
    enum class Stage { Fresh, Prepared, Published, Failed, Closed };
    Stage stage_ = Stage::Fresh;

    bool fail() noexcept {
        if (stage_ != Stage::Closed) {
            stage_ = Stage::Failed;
            if (ctl_.on() && ctl_.rank() == -1) ctl_.set_abort(-1, job::kAbortStartup);
        }
        return false;
    }
    bool verify(ag::SupervisorStep step) noexcept {
        return ag::verify_supervisor(ctl_, d_, authority_, inputs_, files_, source_.approved,
                                     children_, step) &&
               detail::rows(*ctl_.header(), step == ag::SupervisorStep::Joined);
    }
public:
    explicit Supervisor(job::Ctl& ctl) : ctl_(ctl) {}

    // Borrow only for the explicit child handle list. Never inherit the
    // writable section. No child can run until publish() returns true.
    [[nodiscard]] HANDLE prepare(const Source& s) noexcept try {
        if (stage_ == Stage::Fresh && ctl_.on() && ctl_.rank() == -1 && ctl_.world() == 4 &&
            !ctl_.header()->launch_bytes.load() && detail::rows(*ctl_.header(), false) &&
            s.pinned()) {
            source_ = s;
            if (inputs_.open(s.profile, s.profiles_root, s.build_root, -1)) {
                if (auto h = channel_.create()) {
                    stage_ = Stage::Prepared;
                    return h;
                }
            }
        }
        fail();
        return nullptr;
    } catch (...) { fail(); return nullptr; }

    // Supply the unsealed launch plan from admission, including actual
    // per-card observations, budgets, job and suspended process identities.
    // The creator has already assigned the job and populated all Ctl PIDs.
    [[nodiscard]] bool publish(const wire::Descriptor& plan,
                               const std::array<HANDLE, 4>& processes) noexcept try {
        if (stage_ != Stage::Prepared) return fail();
        children_ = processes;
        if (plan.magic.get() || plan.ids != wire::Identities{} ||
            !ctl_.on() || !detail::rows(*ctl_.header(), false)) return fail();
        d_ = plan;
        for (std::size_t i = 0; i < children_.size(); ++i)
            if (!ag::detail::process(children_[i], d_.ranks[i].process)) return fail();
        ppc_inputs::Evidence inputs;
        Digest generation{};
        const auto reader = inputs_.reader();
        if (!reader || reader->fleet.models.size() != 1 || !inputs_.evidence(inputs) ||
            !ag::identities(source_.family, inputs, source_.approved, d_.ids) ||
            wire::seal(d_, ctl_.layout()) != Error::Ok || !ag::generation(d_, generation) ||
            wire::matches_job(d_, ctl_) != Error::Ok ||
            !files_.open(source_.family, source_.build_root, reader->fleet.models.front().cfg.radiance_home,
                         generation, inputs.binding) ||
            !ag::supervisor(ctl_, d_, source_.family, inputs_, files_, source_.approved, authority_))
            return fail();
        detail::Record r{};
        if (!detail::encode(authority_, r) || !channel_.seal(r) ||
            wire::publish(ctl_, d_) != Error::Ok || !verify(ag::SupervisorStep::Published))
            return fail();
        stage_ = Stage::Published;
        return true;
    } catch (...) { return fail(); }

    // A premature call invalidates the attempt but never retires guards
    // under a live child. Drain on the original handles before closing.
    [[nodiscard]] Receipt finish_after_drain() noexcept {
        if (stage_ == Stage::Closed) return {};
        for (auto h : children_) {
            if (h && WaitForSingleObject(h, 0) != WAIT_OBJECT_0) {
                fail();
                return {};
            }
        }
        Receipt r;
        r.published = stage_ == Stage::Published;
        r.joined = r.published && verify(ag::SupervisorStep::Joined);
        if (!r.joined) fail();
        r.channel = channel_.finish();
        r.images = files_.finish();
        r.inputs = inputs_.finish();
        if (!r.complete()) fail();
        stage_ = Stage::Closed;
        return r;
    }
};

#if defined(BRL_BRT_PPC_CONSUME)
// Called once on the registry thread, immediately after RankLink::start.
// Take ownership of the inherited read-only section, never the parent
// process handle. The launcher supplies its pinned source and live sampler.
[[nodiscard]] inline ppc_consume::Selection dispatch(job::RankLink& link, Handle section,
        HANDLE parent, const Source& source, std::uint64_t seed, ppc_consume::Adapter::Sample sample,
        ppc_consume::Adapter::Visit visit, void* context) noexcept {
    ppc_consume::Selection out;
    auto* ctl = link.get();
    const int index = ctl ? ctl->rank() : -1;
    const auto refuse = [&](wire::Result why) {
        if (ctl && ctl == job::link_ctl() && ctl->on()) ctl->startup_exception();
        if (!detail::close(section)) why = {Error::Control, index};
        out.result = why;
        return out;
    };
    try {
        if (!section || !sample || !visit || !parent || !ctl || index < 0 || index >= 4 ||
            !source.pinned()) return refuse({Error::Incomplete, index});
        const auto live = [&] {
            return ctl == job::link_ctl() && ctl->on() && ctl->rank() == index && ctl->world() == 4 &&
                   !job::link_leaving_requested() && !job::link_stop_requested() &&
                   !job::link_abort_requested() && !ctl->stopped() && !ctl->aborted();
        };
        if (!live() || ctl->agree_rounds() || ctl->header()->rank[index].cfg_hash.load() ||
            ctl->header()->rank[index].state.load() != job::kRankStarting)
            return refuse({Error::Control, index});
        wire::Descriptor d{};
        if (const auto e = wire::snapshot(*ctl, d); e != Error::Ok) return refuse({e, index});
        const auto current = [&] {
            wire::Descriptor now{};
            return live() && ag::detail::process(parent, d.supervisor) &&
                   ag::detail::process(GetCurrentProcess(), d.ranks[index].process) &&
                   wire::snapshot(*ctl, now) == Error::Ok && !std::memcmp(&d, &now, sizeof d);
        };
        if (!current() || !ppc_rank::parent_is(d.supervisor.pid.get()) ||
            d.supervisor.created.get() > d.ranks[index].process.created.get())
            return refuse({Error::Process, index});
        // Acquire launch_bytes before reading the associated projection.
        detail::Record record{};
        const bool read = detail::read(section.get(), record);
        const bool closed = detail::close(section);
        if (!read || !closed) return refuse({Error::Control, index});
        const Source pinned = source;
        ag::Authority a;
        if (!detail::decode(record, d, pinned.family, pinned.approved, a) || !current())
            return refuse({Error::Identity, index});
        out = ppc_consume::Adapter::select(*ctl, d, a, pinned.profile, pinned.profiles_root,
            pinned.build_root, pinned.approved, parent, seed, sample, visit, context);
        if (out.result.error != Error::Ok) return refuse(out.result);
        if (!out.complete() || !current()) return refuse({Error::Incomplete, index});

        // Do not advance a fast rank to Done while another Adapter still
        // requires all rows Agreeing. Vote only after checked local release.
        const auto& row = ctl->header()->rank[index];
        const auto hash = row.cfg_hash.load();
        if (!hash || row.state.load() != job::kRankAgreeing)
            return refuse({Error::Incomplete, index});
        int who = -1;
        if (const int rc = ctl->agree_equal("w6.retired.v1", hash, &who))
            return refuse({Error::Agreement, who, rc});
        if (!current() || row.state.load() != job::kRankAgreeing || row.cfg_hash.load() != hash)
            return refuse({Error::Control, index});
        job::rank_leaving(*ctl, false);
        return out;
    } catch (...) { return refuse({Error::Incomplete, index}); }
}
#endif
}  // namespace brl::brt::ppc_round
#endif
