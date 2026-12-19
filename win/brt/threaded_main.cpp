/* Private Windows HIP entry. Never linked into radiance or a plugin. */
#if !defined(_WIN32) || !defined(BRL_BRT_THREADED) || BRL_BRT_THREADED != 1 || \
    !defined(RAD_HAVE_HIP) || RAD_HAVE_HIP != 1 || !defined(__cpp_rtti)
#error brt_threaded requires the private Windows HIP build with RTTI
#endif

#include "rad_internal.h"
#include "brt/brt.h"
#include "brt/live_machine.h"
#include "brt/plan.h"
#include "brt/rank_entry.h"
#include "brt/rank_inputs.h"
#include "brt/rank_images.h"
#include "brt/thread_validation.h"
#include "build/startup.h"
#include "device/device.h"
#include "device/pin_snapshot.h"
#include "device/transport.h"
#include "fleet/fleet.h"
#include "os/os.h"
#include "ppc/job.h"
#include "util/stoplog.h"
#include "brt/card_file_win32.h"
#include "brt/card_job_win32.h"

#include <array>
#include <atomic>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace rt = brl::brt;
namespace monitor = rt::attempt_monitor;
namespace ppc = rad::ppc;

// No logger, heap, locks, driver calls or unwinding from a backend callback.
// Leave this sink installed even during DLL, static and TLS destruction.
constinit std::atomic<bool> reported{false}, finishing{false};
void native_failure(const char* phase, int code, bool fatal) noexcept {
    const bool late = finishing.load();
    if (reported.exchange(true) && !fatal && !late) return;
    char buf[160]{};
    char* p = buf;
    auto append = [&](const char* s) { while (*s) *p++ = *s++; };
    append("native_failure=");
    p = std::to_chars(p, p + 16, code).ptr;
    append(fatal ? " fatal=1 phase=" : " fatal=0 phase=");
    for (int i = 0; i != 80 && phase[i]; ++i) *p++ = phase[i];
    *p++ = '\n';
    const auto length = static_cast<DWORD>(p - buf);
    DWORD n = 0;
    const bool ok = WriteFile(GetStdHandle(STD_ERROR_HANDLE), buf, length, &n, nullptr) && n == length;
    if (fatal || late) std::_Exit(71);
    if (!ok) std::_Exit(72);
}

bool present(const char* key) {
    if (std::getenv(key)) return true;
    SetLastError(ERROR_SUCCESS);
    return GetEnvironmentVariableA(key, nullptr, 0) || GetLastError() != ERROR_ENVVAR_NOT_FOUND;
}

bool local_container(const std::string& name) {
    if (!name.ends_with(".rad") || name.find('\0') != name.npos ||
        name.find(':', 2) != name.npos) return false;
    const auto path = rad::os::widen(name);
    if (path.size() < 7 || path.find(L'\0') != path.npos || rad::os::narrow(path) != name) return false;
    // Metadata only. Resolve junctions to a fixed volume before arming.
    // The Engine still acquires its own guard and checks the actual reader.
    rt::card_file::detail::Win32 os;
    auto file = os.open(path.c_str());
    if (!os.valid(file)) return false;
    rt::card_file::detail::Stamp stamp;
    const bool valid = os.read(file, stamp) && stamp.valid();
    return os.close(file) && valid;
}

bool profile(const rad::fleet::FleetConfig& fc, int count, bool protected_pair) {
    if (fc.models.size() != 1 || !fc.virtuals.empty() || !fc.groups.empty() ||
        !fc.disk_tier.empty() || rad::log_level() < rad::Log::Info) return false;
    const auto& m = fc.models.front();
    const auto& c = m.cfg;
    if (!m.aliases.empty() || m.preload == rad::fleet::ModelEntry::Preload::No ||
        m.ttl_ms || m.flex != rad::fleet::FlexSpec{} || m.park != rad::fleet::ParkSpec{} ||
        c.host != "127.0.0.1" || c.port <= 0 || c.api_key.empty() ||
        c.keyless_remote_access || !c.trusted_proxies.empty() ||
        c.tp != count || c.process_per_card || c.ppc_rank != -1 || c.proceed_incompatible ||
        c.host_pool_mib < 0 ||
        c.host_pool_mib > (INT64_MAX - rad::hb::Policy{}.staging_reserve) / rad::kMiB / count ||
        c.plan_only || c.plan_estimate_bus != -1 || c.debug_graph || c.kld() || c.calib() ||
        c.diagnose_mode() || c.autodiagnose_mode() || c.profile_ops || c.pipe_remote_drafter ||
        c.vram_claim || c.kv_reserve || c.handoff_pool_mib || c.handoff_p2p_mib ||
        !c.prefill_model.empty() || !c.draft_model.empty() || !c.weight_sidecar.empty() ||
        c.copyless_residents ||
        (protected_pair ? !rt::rank_inputs::detail::layout(c) :
                          (c.expert_ram_mib || c.weights_file_relayout || c.weights_disk_tier)) ||
        c.kv_host_tokens || c.kv_resident || c.kv_streams || !c.checkpoint_dir.empty() ||
        c.prefix_cache_mib || !c.prefix_cache_save.empty() || !c.ngram_share_dir.empty() ||
        c.lora.enabled() || c.control_vector_slots || c.control_vector != "disabled" ||
        !c.control_vector_file.empty() || c.max_ctx <= 0 || c.max_seqs <= 0 || c.max_tok <= 0 ||
        !c.given.count("--max-model-len") || !c.given.count("--max-num-seqs") ||
        !c.given.count("--max-num-batched-tokens")) return false;
    return local_container(c.model);
}

bool empty_host(rt::Host& host, rt::State state, rt::SessionId expected) {
    if (rt::process_host() != &host || host.state() != state ||
        host.open_sessions() || host.abandoned_sessions()) return false;
    const auto v = host.view();
    const auto& t = v->totals;
    const std::array<std::int64_t, rt::kKinds> zero{};
    if (v->discarded_sessions || !v->reservations.empty() || !v->sections.empty() ||
        !v->loans.empty() || t.held != zero || t.lent != zero || t.recalling != zero ||
        t.loans || t.sections_pinned || t.sections_pageable || t.section_views_pinned ||
        t.vram_pools_unknown || v->sessions.size() > 1) return false;
    if (v->sessions.empty()) return !expected;
    const auto& s = v->sessions.front();
    return s.id && (!expected || s.id == expected) && s.state == rt::SessionState::Closed &&
           s.closed_order && s.reservations.empty();
}

bool empty_transport() {
    rad::transport::View h;
    return !h->generation && !h->traffic && h->defaults.empty() && !h->open_gates &&
           !h->abort_ref && !h->counters && !h->ranges && !h->capture && !h->dump &&
           !rad::transport::fault_poll.load();
}

bool empty_dispatch() {
    const auto pins = rad::device_pin_counters();
    if (!pins.active || pins.engine || pins.lib || pins.allowance < 0 ||
        rad::rad_dev_live_events() || rad::rad_dev_vmem_committed()) return false;
    for (int kind : {RAD_MEM_DEVICE, RAD_MEM_HOST, RAD_MEM_HOST_PINNED, RAD_MEM_HOST_MAPPED}) {
        std::int64_t bytes = -1, calls = -1;
        rad::rad_dev_alloc_totals(kind, &bytes, &calls);
        if (bytes || calls < 0) return false;
    }
    return true;
}

std::int64_t receipt(const rt::Line& line, rt::Kind kind, std::string_view event) {
    for (const auto& r : line.receipts)
        if (r.kind == kind && r.event == event) return r.bytes;
    return 0;
}

struct Attempt final : rt::validation::Run {
    rt::Host& host;
    std::optional<rt::rank_inputs::Owner> inputs;
    std::optional<rt::rank_images::Owner> images;
    rt::threaded_proof::Lifecycle& evidence = rt::threaded_proof::process_lifecycle();
    rt::SessionId session = 0;
    rt::ReservationId grant = 0;
    std::uint64_t generation = 0, transport_generation = 0;
    char admitted[160]{}, released[160]{};

    explicit Attempt(rt::Host& h) : host(h) {}

    // Only the owner's own two Info sites, on the synchronous Fleet thread.
    // Never infer a grant from free space, a closed session or a return code.
    void owner_log(const char* fmt, const char* msg) noexcept override {
        char* line = nullptr;
        if (!std::strcmp(fmt, "W5 admitted %zu ranks, reservation %llu generation %llu"))
            line = admitted;
        if (!std::strcmp(fmt, "W5 %zu ranks released after drain")) line = released;
        if (!line) return;
        const auto n = std::strlen(msg);
        if (*line || !n || n >= sizeof admitted || (line == released && !*admitted))
            failed.store(true);
        else
            std::memcpy(line, msg, n + 1);
    }

    bool ready() noexcept override {
        try {
            if ((inputs && (!inputs->consumed() || !images || !images->bound())) ||
                grant || engine.expired() || failure() || *released || !rt::device_reached() ||
                host.state() != rt::State::Running || host.open_sessions() != 1 ||
                host.abandoned_sessions() || !evidence.admitted_intact())
                return false;
            const auto v = host.view();
            if (v->discarded_sessions || v->sessions.size() != 1 || v->reservations.size() != 1 ||
                !v->sections.empty() || !v->loans.empty() || v->totals.vram_pools_unknown) return false;
            const auto& s = v->sessions.front();
            const auto& r = v->reservations.front();
            if (!s.id || s.state != rt::SessionState::Open || s.reservations.size() != 1 ||
                s.reservations.front() != r.id || !r.id || r.session != s.id || !r.generation ||
                r.generation > v->generation || r.state != rt::ResState::Held || r.private_card_commit ||
                !r.threaded_job_id ||
                r.what != "private threaded engine" || !r.sections.empty() || r.lines.size() != order.size())
                return false;
            if (const auto ready_proof = evidence.verify_ready_live(r.threaded_job_id); !ready_proof) {
                RAD_ERR("W5 ready evidence refused [%s/%s]: %s",
                        rt::threaded_proof::category_name(ready_proof.category),
                        rt::threaded_proof::status_code(ready_proof.status), ready_proof.detail);
                failed.store(true);
                return false;
            }
            const auto expected = rad::fmt("W5 admitted %zu ranks, reservation %llu generation %llu",
                order.size(), (unsigned long long)r.id, (unsigned long long)r.generation);
            if (expected != admitted || std::fflush(stderr) || std::ferror(stderr)) return false;
            for (std::size_t i = 0; i < order.size(); ++i) {
                const auto& l = r.lines[i];
                const auto pool = receipt(l, rt::Kind::VramPools, "ordinary");
                const auto setup = receipt(l, rt::Kind::VramCommitted, "rank-setup");
                if (l.rank != static_cast<int>(i) || l.card != rt::read_card(order[i]).bus ||
                    l.vram_pools_unknown || l.checkpoint_bound || pool <= 0 || setup <= 0 ||
                    receipt(l, rt::Kind::VramCommitted, "device") != pool ||
                    (!i && receipt(l, rt::Kind::Pinned, "shared-setup") <= 0) ||
                    (l.checkpoint_bound_granted && (i || l.checkpoint_event != "checkpoint" ||
                                                    l.checkpoint_actual < 0))) return false;
                const auto checkpoint = l.checkpoint_bound_granted ? l.checkpoint_actual
                    : receipt(l, rt::Kind::Pinned, "checkpoint");
                RAD_INFO("W5 rank=%zu bdf=%s pool=%lld setup=%lld checkpoint=%lld", i, order[i].c_str(),
                         (long long)pool, (long long)setup, (long long)checkpoint);
            }
            const auto& plugins = rad::rad_tools_registry();
            if (!plugins.shared() || plugins.plugins().empty()) return false;
            rad::transport::View live;
            if (!live->generation || !live->traffic || !rad::transport::fault_poll.load()) return false;
            transport_generation = live->generation;
            session = s.id;
            grant = r.id;
            generation = v->generation;
            return true;
        } catch (...) { return false; }
    }

    int launch(int argc, char** argv) {
        if ((argc != 6 && argc != 8) || std::strcmp(argv[1], "--config") ||
            !*argv[2] || argv[2][0] == '-' || std::strcmp(argv[3], "--bdfs")) {
            RAD_ERR("usage: brt_threaded --config FILE --bdfs BDF BDF [BDF BDF]");
            return 2;
        }
        std::array<bool, 256> seen{};
        for (int i = 4; i < argc; ++i) {
            const std::string bdf(argv[i]);
            const int bus = rt::read_card(bdf).bus;
            if (bus < 0 || bus > 255 || seen[bus] || bdf[8] > '1' ||
                bdf.find_first_of("ABCDEF") != bdf.npos) {
                RAD_ERR("W5: expected distinct, canonical domain-zero PCI buses in rank order");
                return 2;
            }
            seen[bus] = true;
            order.push_back(bdf);
        }
        std::string bad;
        if (ppc::ppc_wanted(false, std::getenv(ppc::kEnvPpc), nullptr, &bad) || !bad.empty() ||
            present("BRILLIANCE_DEVICE") || present("BRL_BRT_PPC_BOUND") ||
            present("BRL_BRT_PPC_GENERATION") || present(ppc::kEnvJob) || present(ppc::kEnvRank) ||
            present(ppc::kEnvWorld) || present(ppc::kEnvSupervisor) || present("BRILLIANCE_PPC_SEAM") ||
            present("RADIANCE_PIPE_STAGE") || present("RADIANCE_PIPE_REQUIRED") ||
            present("RADIANCE_OP_ORACLE") || present("RADIANCE_OP_REPEAT") ||
            present("RADIANCE_CPU_TAIL") || present("BRILLIANCE_DEBUG_WEIGHTS_MIB")) {
            RAD_ERR("W5: incompatible device, PPC, pipeline or diagnostic environment");
            return 2;
        }
        if (const auto preflight = evidence.preflight_live(static_cast<int>(order.size())); !preflight) {
            RAD_ERR("W5 preflight refused [%s/%s]: %s",
                    rt::threaded_proof::category_name(preflight.category),
                    rt::threaded_proof::status_code(preflight.status), preflight.detail);
            return 2;
        }
        rad::os::set_log_sink(&rad::log_line_at);
        rad::os::process_init();
        rad::fleet::FleetConfig fc;
        const char* port = std::getenv("RED_SCHED_PORT");
        if (!port) return 2;
        const auto path = rt::rank_inputs::id::path(argv[2]);
        if (rt::rank_inputs::id::equal(rt::rank_inputs::id::leaf(path), L"deepseek41-1214-2card.yaml")) {
            int leased = 0;
            const auto end = port + std::strlen(port);
            const auto parsed = std::from_chars(port, end, leased);
            if (parsed.ec != std::errc{} || parsed.ptr != end || order.size() != 2 ||
                !inputs.emplace().load(argv[2], leased, fc)) return 2;
        } else if (rad::fleet::load(argv[2], &fc) != RAD_OK) return 2;
        if (fc.log_set) rad::log_set_level(fc.log);
        if (const auto u = rad::fleet::unsupported(fc); !u.empty()) {
            RAD_ERR("%s: this build does not act on %s yet", argv[2], u.c_str());
            return 2;
        }
        if ((inputs && (fc.models.size() != 1 || !inputs->matches(fc.models.front().cfg, order))) ||
            !profile(fc, static_cast<int>(order.size()), inputs.has_value())) {
            RAD_ERR("W5: need one preloaded local TP2/TP4 text model, explicit limits, "
                    "Info logging and a keyed 127.0.0.1 listener");
            return 2;
        }
        if (std::to_string(fc.models.front().cfg.port) != port) {
            RAD_ERR("W5: listener port differs from the scheduler lease");
            return 2;
        }
        if (inputs) {
            rt::rank_images::Owner* none = nullptr;
            if (!images.emplace().acquire(fc.models.front().cfg.radiance_home,
                                          rt::rank_images::id::module_path(nullptr)) ||
                !images->initial() || !rt::rank_images::active.compare_exchange_strong(none, &*images))
                return 2;
        }
        if (rad::fleet::check_plugin_options(fc, false) != RAD_OK) return 2;
        const auto& root = rad::rad_tools_registry();
        if (rt::device_reached() || host.selection().impl != rt::Impl::Brilliance ||
            !empty_host(host, rt::State::Running, 0) || !host.view()->sessions.empty() ||
            root.shared() || root.n_instances() || !root.plugins().empty() || !empty_transport() ||
            !rt::arm_threaded(order, inputs ? &*inputs : nullptr)) {
            RAD_ERR("W5: process is not pristine or one-shot arm refused");
            return 2;
        }
        rt::validation::active.store(this);
        return rad::fleet::run(fc);
    }

    int finish(int rc) {
        // Fleet and its temporaries have unwound. Never quiesce underneath
        // an Engine, a live registry share or an unsettled reservation.
        if (!engine.expired() || !empty_host(host, rt::State::Running, session)) {
            RAD_ERR("W5: engine or ledger still live at Fleet return");
            return 1;
        }
        engine.reset();
        if (rt::validation::active.load()) {
            auto& root = rad::rad_tools_registry();
            if (root.shared() || root.n_instances()) {
                RAD_ERR("W5: plugin references survived engine destruction");
                return 1;
            }
            bool live_set = false;
            {
                rad::transport::View live;
                live_set = !root.plugins().empty() && transport_generation &&
                           live->generation == transport_generation && live->traffic &&
                           rad::transport::fault_poll.load();
            }  // release the shared transport lock before the last close
            root.close();  // retires transport and unloads plugins while the monitor is live
            const bool clean = !root.shared() && !root.n_instances() && root.plugins().empty() &&
                               empty_transport() && (!*admitted || empty_dispatch());
            const auto release_proof = evidence.verify_final_release_live();
            const bool proof = grant && session && host.view()->generation > generation &&
                rad::fmt("W5 %zu ranks released after drain", order.size()) == released &&
                bound.load() && served.load() && live_set && clean && !failure() && monitor::installed() &&
                release_proof.ok() &&
                !monitor::router_requests.load() && !std::fflush(stderr) && !std::ferror(stderr);
            if (!proof) {
                RAD_ERR("W5: incomplete validation (admitted=%d ready=%d bound=%d served=%d "
                        "released=%d transport=%d clean=%d evidence=%d[%s/%s] failed=%d)", *admitted != 0,
                        grant != 0, bound.load(), served.load(), *released != 0, live_set, clean,
                        release_proof.ok(), rt::threaded_proof::category_name(release_proof.category),
                        rt::threaded_proof::status_code(release_proof.status), failure());
                if (!rc) rc = 1;
            }
            if (!empty_host(host, rt::State::Running, session)) return 1;
            if (!rc)
                RAD_INFO("W5 retired session=%llu reservation=%llu ranks=%zu registry_empty=1 ledger_empty=1",
                         (unsigned long long)session, (unsigned long long)grant, order.size());
        }
        if (images) {
            auto* expected = &*images;
            if (!rt::rank_images::active.compare_exchange_strong(expected, nullptr)) rc = 1;
            if (!images->finish()) rc = 1;
        }
        if (inputs && !inputs->finish()) rc = 1;
        rt::process_stop();
        if (!empty_host(host, rt::State::Quiesced, session) || failure()) return 1;
        if (!rc) RAD_INFO("W5 quiesced_empty=1 open=0 abandoned=0");
        rad::stoplog::note("process.main_return", "status %d", rc);
        if (std::fflush(stderr) || std::ferror(stderr)) return 1;
        return rc;
    }

    // A lifecycle result covers the listener, the joined service thread and
    // resource retirement. The client still has to prove inference separately.
    bool report_lifecycle() const noexcept {
        const auto a = evidence.anchor();
        if (!a.valid() || !a.admitted_ticket.id || !session || !grant || !claimed.load() ||
            !bound.load() || !served.load() || failure() || !monitor::installed() ||
            evidence.stage() != rt::threaded_proof::Stage::Released ||
            a.rank_count != static_cast<int>(order.size())) return false;
        return std::fprintf(stdout,
            "RESULT w5_lifecycle pass pid=%lu created=%llu id=%llu cap=%lld ranks=%d "
            "session=%llu reservation=%llu\n",
            static_cast<unsigned long>(a.process.pid), static_cast<unsigned long long>(a.process.created),
            static_cast<unsigned long long>(a.job_id), static_cast<long long>(a.job_limit), a.rank_count,
            static_cast<unsigned long long>(session), static_cast<unsigned long long>(grant)) > 0 &&
            !std::fflush(stdout) && !std::ferror(stdout);
    }
};
}  // namespace

int main(int argc, char** argv) {
    monitor::install(&native_failure);
    try {
        std::string why;
        if (!brl::brt::process_bootstrap("brt_threaded", &why)) {
            RAD_ERR("%s", why.c_str());
            rt::process_stop();
            return 2;
        }
        auto* host = rt::process_host();
        if (!host) return 2;
        // Like the process Host, the validation record outlives late logging.
        auto* attempt = new Attempt(*host);
        int rc = 2;
        try {
            rc = attempt->launch(argc, argv);
        } catch (...) {
            RAD_ERR("W5: launch exception");
            rc = 1;
        }
        rc = attempt->finish(rc);
        finishing.store(true);
        if (!rc && !attempt->report_lifecycle()) return 1;
        return monitor::failed() ? 1 : rc;
    } catch (...) {
        RAD_ERR("W5: cannot establish teardown evidence");
        return 1;
    }
}
