/* Private class F observations and class S TP1 chat qualification.
 * The manager owns the lease, directory, inputs, discovery and post-exit checks. */
#include "engine_priv.h"
#include "rad_internal.h"
#include "device/device.h"
#include "place/host_admit.h"
#include "fleet/config.h"
#include "fleet/fleet.h"
#include "brt/card_placement.h"
#include "brt/card_stall.h"
#include "../device/transport.h"
#include "brt/card_draft_trial.h"
#include "brt/card_store.h"
#include "brt/card_backing.h"
#include "server/sink.h"
#include "server/front.h"
#include "server/server.h"
#include <thread>
#include "util/stallwatch.h"
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include "brt/card_request.h"
#include "brt/card_extras.h"
#include "brt/card_tables.h"
#include "brt/card_granule.h"
#include "brt/card_cover.h"
#include "brt/card_inventory.h"
#include "brt/card_file_win32.h"
#include "brt/card_job_win32.h"
#include "brt/card_loader_walk.h"
#include "brt/native_card.h"
#include "os/os.h"

#include <windows.h>
#include <hip/hip_runtime.h>
#include <io.h>
#include <atomic>
#include <charconv>
#include "brt/card_attempt_monitor.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <exception>
#include <filesystem>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace brt = brl::brt;
namespace hb = rad::hb;

// Only this test image exports the private acknowledgement. No entry in the
// SDK or the public executable. Keep counters valid for finalizers and workers.
static constinit std::atomic<unsigned> router_events[13]{};
extern "C" __declspec(dllexport) int brt_attempt_router_v1(int event, int code) noexcept {
    static constexpr const char* phase[] = {
        "invalid", "bind", "router_current", "router_alloc", "router_zero", "router_fence",
        "router_rollback", "router_release_current", "router_free", "router_init", "router_fini",
        "router_identity", "router_capacity"
    };
    if (event < 1 || event > 12 || !brt::attempt_monitor::installed()) return 0;
    if (code || event >= 11) {
        brt::attempt_monitor::report(phase[event], code ? code : RAD_E_DEVICE, event == 5);
        // Acknowledgement is for delivery. The failure stays latched, and
        // the DLL must still roll back an ordinary failed initialization.
        return 1;
    }
    ++router_events[event];
    return 1;
}

namespace rad {
namespace card_observation {   // engine_bringup.cpp, read only on the start_card thread
extern thread_local unsigned starts, declarations, plans, queue_pairs, fits, placements, final_reads, conversions;
extern thread_local unsigned configures, loads;
}

struct CardAttemptTestAccess {
    static bool serial_mtp(const Engine& e, int depth) {
        return e.drafter_.kind == RAD_DRAFT_SERIAL && e.drafter_name_ == "mtp" &&
               e.drafter_.depth == depth && e.cfg_.n_spec == depth;
    }
    static bool arm_trial(Engine& e, std::string_view profile) {
        return brt::arm_card_draft_trial(e.sched_, profile);
    }
    static uint64_t resets(const Engine& e) { return e.sched_.draft_resets_for_test(); }
    static void trace_draft(Engine& e, Scheduler::DraftTrace& trace) {
        e.sched_.attach_draft_trace_for_test(trace);
    }
    static int start(Engine& e, brt::CardPlacementSink& sink) { return e.start_card(sink); }

    struct Reply {
        std::array<server::SinkToken, 16> tokens{};
        std::array<server::SinkAlt, 80> alts{};
        int status = RAD_E_STATE;
    };
    using Replies = std::array<Reply, 3>;
    // Engine::serve calls card_run_ synchronously, then joins the producers.
    // Even an exceptional add/reap must leave every borrowed sink alive through
    // Engine destruction. Only the numeric replies survive into another run.
    struct Dense {
        Replies replies{};
        Scheduler::ReqStat cancel_live{}, cancel_closed{};
        bool cancel_passed = false, reload = false;
        std::optional<server::Sink> cancel;
        std::array<std::optional<server::Sink>, 3> sinks;
        int owner = 0;
    };
    inline static thread_local Dense* active = nullptr;

    static int serve_dense(Engine& e, Dense& d) {
        if (active || d.owner || e.card_run_ != &run_dense) return RAD_E_STATE;
        d.owner = e.owner();
        struct Clear { ~Clear() { CardAttemptTestAccess::active = nullptr; } } clear;
        active = &d;
        return e.serve(nullptr);
    }

    static int cancel_prefill(Engine& e, Dense& d) {
        using Clock = std::chrono::steady_clock;
        constexpr std::uint64_t id = 19;  // W0 replies keep ids 1, 2 and 3.
        constexpr int prompt = 3072;
        constexpr int output = 1;
        auto& sched = e.sched_;
        auto loop = [&] { return e.loop_status_.load(std::memory_order_acquire); };

        auto& sink = d.cancel.emplace(16);
        if (sink.id || e.cfg_.max_tok != 2048 || e.cfg_.max_ctx < prompt + output ||
            sched.requests(&d.cancel_live, 1) != 0 || sched.has_deferred())
            return RAD_E_STATE;
        if (const int rc = loop(); rc < 0) return rc;

        auto req = std::make_unique<Request>();
        req->id = sink.id = id;
        req->sink = &sink;
        // Known Qwen IDs, starting differently from W0 to avoid warming its prefix.
        req->prompt.reserve(prompt);
        for (int i = 0; i < prompt / 6; ++i)
            req->prompt.insert(req->prompt.end(), {799, 11, 1330, 11, 2250, 11});
        req->max_tokens = output;
        req->sp = e.sampling_defaults();
        req->sp.temp = 0;
        req->sp.seed = 0;
        req->sp.n_probs = -1;

        const auto deadline = Clock::now() + std::chrono::seconds(60);
        if (const int rc = sched.add(std::move(req)); rc != RAD_OK) return rc;

        // Admission also publishes sink progress. Require committed, uncached
        // rows in the scheduler's locked copy, strictly before the prompt tail.
        auto partial = [&](const Scheduler::ReqStat& row) {
            return row.id == id && row.prompt_tokens == prompt && row.cached_tokens == 0 &&
                   row.computed_tokens > 0 && row.computed_tokens < prompt && row.output_tokens == 0;
        };
        auto& live = d.cancel_live;
        auto& closed = d.cancel_closed;
        while (!sink.done() && loop() == RAD_OK && Clock::now() < deadline) {
            if (sink.progress_processed() > 0) break;
            sink.wait(5);
        }
        const bool witnessed = sched.requests(&live, 1) == 1 && partial(live) &&
            live.running && live.state == static_cast<int>(ReqState::Running) &&
            !sink.done() && sink.n_produced() == 0 && loop() == RAD_OK && Clock::now() < deadline;

        // On a missed window this is cleanup only. cancel() closes synchronously
        // and also returns OK for an already finished request. Check both ends.
        const int cancelled = sink.done() ? RAD_E_STATE : sched.cancel(id);
        if (!sink.done()) return cancelled < 0 ? cancelled : RAD_E_STATE;
        const bool terminal = sched.requests(&closed, 1) == 1 && partial(closed) &&
            !closed.running && closed.state == static_cast<int>(ReqState::Cancelled) &&
            closed.computed_tokens >= live.computed_tokens &&
            sink.finish_reason() == server::Finish::Cancelled && sink.status() == RAD_OK &&
            sink.n_produced() == 0;
        const int reaped = sched.reap(id);
        if (const int rc = loop(); rc < 0) return rc;
        if (sink.status() < 0) return sink.status();
        if (cancelled != RAD_OK) return cancelled;
        if (reaped != RAD_OK) return reaped;
        if (!witnessed || !terminal) return RAD_E_STATE;

        // reap() can defer release to the step still using the slot. Only the
        // engine may drain it. No other request has been submitted in this arm.
        while (sched.has_deferred()) {
            if (const int rc = loop(); rc < 0) return rc;
            if (Clock::now() >= deadline) return RAD_E_STATE;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        if (const int rc = loop(); rc < 0) return rc;
        if (Clock::now() >= deadline) return RAD_E_STATE;
        d.cancel_passed = true;
        return RAD_OK;
    }

    static int run_dense(Engine& e) noexcept {
        try {
            auto* d = active;
            if (!d || d->owner != e.owner() || d->cancel) return RAD_E_STATE;
            if (const int rc = cancel_prefill(e, *d); rc != RAD_OK) return rc;
            auto& replies = d->replies;
            for (auto& response : replies) {
                auto& sink = d->sinks[&response - replies.data()].emplace(128);
                sink.enable_logprobs(5);
                auto req = std::make_unique<Request>();
                sink.id = req->id = 1 + (&response - replies.data());
                // W0 qwen27-preview input IDs. Avoid tokenizer and HTTP variation here.
                req->prompt = {2427,494,799,310,16570,303,6163,4105,11,18101,539,73982,25,799,11,1330,11,2250,11};
                req->max_tokens = 16;
                req->sp = e.sampling_defaults();
                req->sp.temp = req->sp.pres_penalty = req->sp.freq_penalty = req->sp.dry_multiplier = 0;
                req->sp.rep_penalty = 1;
                req->sp.seed = 0;
                req->sp.n_probs = 5;
                req->sink = &sink;
                int rc = RAD_OK;
                e.sched_.add_all(&req, 1, &rc);
                if (rc < 0 || (d->reload && rc != RAD_OK)) return rc;
                while (!sink.done()) {
                    const int status = e.loop_status_.load(std::memory_order_acquire);
                    if (status < 0) { e.sched_.reap(sink.id); return status; }
                    sink.wait(200);
                }
                const auto got = sink.read(response.tokens.data(), response.tokens.size(), response.alts.data());
                const bool ok = got == 16 && sink.n_produced() == 16 &&
                    sink.finish_reason() == server::Finish::Length && sink.status() == RAD_OK;
                const int reaped = e.sched_.reap(sink.id);
                if (d->reload && reaped != RAD_OK) return reaped;
                if (!ok) return RAD_E_STATE;
                response.status = RAD_OK;
            }
            return RAD_OK;
        } catch (...) { return RAD_E_STATE; }
    }
    static bool serving(const Engine& e) { return e.serving_.load(std::memory_order_acquire); }

    // One idle TP1 engine, before serve starts. Engine::park marks whole
    // chunks above the fixed arena as discardable. paging.cpp picks the
    // highest such chunk first. A padded tail extends past the arena.
    struct ParkChunk {
        const char* base = nullptr;
        int64_t offset = 0, bytes = 0;
        bool matches(int owner, bool out) const {
            // A large dispatch allocation can fall back to hipMalloc. Use
            // the owner's actual page registry and fail closed on a busy
            // registry, unexpected format, different chunk or shadow.
            const auto where = dev_fault_where(base + offset);
            const auto index = offset / brt::card_spans::detail::kChunk;
            return where.starts_with("pageable of owner " + std::to_string(owner) + " card 0, ") &&
                   where.ends_with(", chunk " + std::to_string(index) + (out ?
                       ": out=1 host=0 disk=0 backed=0 dropped=1 refill=0 discard=1 sealed=0" :
                       ": out=0 host=0 disk=0 backed=0 dropped=0 refill=0 discard=0 sealed=0"));
        }
    };
    static ParkChunk park_chunk(const Engine& e) {
        constexpr auto chunk = brt::card_spans::detail::kChunk;
        if (e.ranks_.size() != 1 || e.broker_ || !VMem::supported()) return {};
        const auto& r = *e.ranks_.front();
        const auto g = VMem::granularity();
        const auto top = r.ctx.arena_bytes(), fixed = r.program.arena_fixed_bytes;
        const auto* base = static_cast<const char*>(r.ctx.arena_base());
        if (r.device || !base || fixed < 0 || top < chunk || g <= 0 || chunk % g ||
            r.heat.enabled() || r.mover.flex_capacity() || r.mover.loan_held(Mover::kLendArena) ||
            r.xflex.size() || !r.pools.kv().elastic()) return {};
        const auto end = top % g ? top - top % chunk : top;
        const auto offset = (end - 1) / chunk * chunk;
        if (offset < fixed) return {};
        return {base, offset, end - offset};
    }

    static bool park_state(const Engine& e, bool held) {
        return serving(e) && !e.stopping() && !e.stop_requested_.load() && !e.producers_stopped() &&
               e.loop_status_.load() == RAD_OK && e.memory_fence_status() == RAD_OK &&
               e.parked() == held && e.hold_req_.load() == held && e.hold_ack_.load() == held &&
               e.hold_status_.load() == RAD_OK && !e.host_spare_released();
    }

    struct Service {
        uint64_t arrivals;
        int64_t finished, failed, cancelled, decoded;
    };
    static Service service(const Engine& e) {
        const auto& s = e.sched_;
        std::lock_guard lock(s.mu_);
        return {s.arrival_, s.m_.finished, s.m_.failed, s.m_.cancelled, s.m_.decode_tokens};
    }

    // Only the Q controller and the joined caller take these copies. Never
    // borrow a Request, Server or Sink beyond its lock, or nest the locks.
    struct Drain {
        server::Front::Activity front{};
        bool locked = false, serving = false, stopping = false, closed = false;
        bool front_stop = false, requested = false, server_cleared = false;
        int loop = RAD_E_STATE;
        int64_t in_flight = -1;
        uint64_t arrivals = 0, id = 0;
        size_t running = 0, waiting = 0, ids = 0;
        int state = -1;
        bool stream = false;
        int64_t prompt = 0, computed = 0, output = 0, cap = 0;
        // Post-join ownership and frozen terminal history are separate.
        size_t retained = 0, frees = 0, reaps = 0, step_refs = 0, exports = 0;
        size_t drafts = 0, completed = 0, history = 0;
        bool open_step = false;
        int deferred = 0;
        int64_t finished = 0, cancelled = 0, failed = 0;
    };

    static Drain observe_drain(const Engine& e, const server::Front& front, bool joined) noexcept try {
        Drain d;
        d.front = front.activity(e.config().served_model_name);
        d.front_stop = front.stopping();
        {
            std::unique_lock lock(e.srv_mu_, std::try_to_lock);
            if (lock && !joined && e.srv_ && !e.srv_closing_) d.in_flight = e.srv_->in_flight();
            d.server_cleared = lock && !e.srv_ && e.srv_closing_ && !e.srv_users_;
        }
        const auto& s = e.sched_;
        std::unique_lock lock(s.mu_, std::try_to_lock);
        if (!lock) return d;  // lost observation, never delay stop for a better one
        d.locked = true;
        d.serving = serving(e);
        d.requested = e.stop_requested_.load(std::memory_order_acquire);
        d.stopping = e.stopping();
        d.loop = e.loop_status_.load(std::memory_order_acquire);
        d.closed = s.closed_;
        d.arrivals = s.arrival_;
        d.running = s.running_.size();
        d.waiting = s.waiting_.size();
        d.ids = s.by_id_.size();
        if (!joined) {
            if (d.running != 1 || d.waiting || d.ids != 1) return d;
            const auto [id, slot] = *s.by_id_.begin();
            const Request* r = s.live_req(slot, id);
            if (!r || slot != s.running_.front() || !s.reqs_[size_t(slot)]->running) return d;
            d.id = r->id;
            d.state = int(r->state);
            d.stream = r->stream;
            d.prompt = int64_t(r->prompt.size());
            d.computed = r->n_computed;
            d.output = int64_t(r->output.size());
            d.cap = r->max_tokens;
            return d;
        }
        for (const auto& p : s.reqs_) {
            if (!p) continue;
            d.retained += p->req != nullptr;
            d.frees += p->pending_free;
            d.reaps += p->reap_pending;
            d.step_refs += s.in_step(*p);
            d.exports += p->export_busy();
        }
        d.deferred = s.n_deferred_;
        d.open_step = s.step_open_ || s.next_open_ || s.group_.active;
        d.drafts = s.block_.size() + s.serial_.size();
        d.completed = s.completed_.size();
        d.finished = s.m_.finished;
        d.cancelled = s.m_.cancelled;
        d.failed = s.m_.failed;
        d.history = s.recent_done_.size();
        if (d.history == 1) {
            const auto& t = s.recent_done_.front().stat;
            d.id = t.id;
            d.state = t.state;
            d.prompt = t.prompt_tokens;
            d.computed = t.computed_tokens;
            d.output = t.output_tokens;
            d.cap = t.max_tokens;
        }
        return d;
    } catch (...) {
        return {};  // Observations must never skip request_stop or prepare_unload.
    }

    static void bind_store(Engine& e, brl::brt::CardStore& store, bool api) {
        e.card_store_ = &store;
        if (!api) e.card_run_ = &run_dense;
    }
    static bool fresh_plugins(const Engine& e) {
        const auto& root = rad_tools_registry();
        return e.slot_base_ == 0 && e.reg_ && e.reg_->shared() && root.shared() &&
               !root.plugins().empty() && !root.n_instances() && e.plugins_.registry == e.reg_.get();
    }
    static auto instances(const Engine& e) { return e.reg_->n_instances(); }
    static auto checkpoint(const Engine& e) { return e.ck_store_.pinned_bytes(); }

    static bool untouched(const Engine& e, bool inside) {
        const auto& load = e.load_progress();
        if (load.phase.load() != LoadProgress::kPreparing || load.read.load() || load.total.load() ||
            (e.card_attempt_ != nullptr) != inside || e.plan_cap_ || e.plan_only_admitted() ||
            !e.producers_stopped() || !e.rank_threads_.empty() || e.ck_store_.enabled() ||
            !e.card_copies_.empty() || !e.table_copies_.empty() || !e.table_files_.empty() ||
            !e.table_shares_.empty() || !e.towers_.empty() || e.export_thread_.joinable()) return false;
        for (const auto& r : e.ranks_) {
            if (!r || r->ctx.stream() || r->ctx.lane1_stream() || r->mover.transfer_stream() ||
                r->step_slots || r->eog) return false;
            const auto& pools = r->pools;
            if (pools.configured() || pools.host_deferred() || !pools.fit_report().empty()) return false;
        }
        return backed_pools(e) == 0;
    }

    static std::size_t backed_pools(const Engine& e) {
        std::size_t backed = 0;
        for (const auto& r : e.ranks_) {
            if (!r) continue;
            const auto& pools = r->pools;
            for (const Pool* p : {&pools.weights(), &pools.kv(), &pools.host_pinned(), &pools.host_readonly()})
                if (p->base() || p->bytes() || p->used() || p->elastic() || p->committed()) ++backed;
        }
        return backed;
    }

    static bool matches(const Engine& e, const brt::CardPlacement& placed, const RadFile& file) {
        const auto& p = placed.pass;
        return untouched(e, true) && e.ranks_.size() == 1 && e.rank_cfg_.size() == 1 &&
               &e.cfg_ == &p.effective && &e.rank_cfg_.front() == &placed.rank_cfg &&
               e.ranks_.front()->device == p.device && e.ranks_.front()->index == p.rank &&
               &e.ranks_.front()->program == &p.program && &e.ranks_.front()->plan == &p.plan &&
               e.file_.get() == &file && e.vocab_view_ && e.reg_ && e.plugins_.registry == e.reg_.get() &&
               e.plugin_options_ && !e.plugins_.arch_plugin.empty() && !e.plugins_.kernels.empty() &&
               e.slot_base_ >= 0 && e.cards_claimed_ && e.tower_pin_ == placed.tower_pins &&
               e.late_step_bytes_ == p.step_device && e.late_step_host_bytes_ == p.staging;
    }

    static const char* before_sink(const Engine& e, unsigned prior) {
        using namespace card_observation;
        if (!e.file_) return "check TP1 settings, usable BDF, machine refusals and local container";
        if (!e.reg_ || e.slot_base_ < 0) return "check metadata, plugin home, ABI, architecture and instance slot";
        if (declarations == prior) return "check vocabulary, plugin setup, topology, card claim and link probe";
        if (plans == prior) return "check declaration, sampler pins and reference kernel gate";
        if (queue_pairs == prior) return "check text rank geometry, PCI identity and queue measurements";
        if (fits == prior) return "check KV probe, device facts, table placement and fit eligibility";
        if (placements == prior) return "check fit, unchanged shape, pool split, staging and job commit";
        if (final_reads == prior) return "check placement shortfall, store budget and pre-pool admission";
        if (conversions == prior) return "check final host verdict, pin budget, store and floor";
        return "check card_base_request settings, buffers, checkpoint and final trace";
    }
};
}  // namespace rad

namespace {
using Access = rad::CardAttemptTestAccess;
namespace counts = rad::card_observation;
namespace fs = std::filesystem;
using Bytes = std::int64_t;
constexpr int bus = 3;

struct Failure { const char* reason; };
void require(bool ok, const char* reason) {
    if (!ok) throw Failure{reason};
}

// Parser, dependency and engine messages may contain paths or credentials.
// Keep only a private handle for fixed diagnostics and numeric observations.
HANDLE report = INVALID_HANDLE_VALUE;
bool isolate_output() {
    using Compare = BOOL (WINAPI*)(HANDLE, HANDLE);
    const auto base = GetModuleHandleW(L"kernelbase.dll");
    const auto same = base ? reinterpret_cast<Compare>(GetProcAddress(base, "CompareObjectHandles")) : nullptr;
    const auto output = GetStdHandle(STD_OUTPUT_HANDLE);
    const auto diagnostic = GetStdHandle(STD_ERROR_HANDLE);
    const int out = _fileno(stdout), err = _fileno(stderr);
    if (!same || out < 0 || err < 0 || out == err ||
        GetFileType(output) != FILE_TYPE_PIPE || GetFileType(diagnostic) != FILE_TYPE_PIPE ||
        !same(output, reinterpret_cast<HANDLE>(_get_osfhandle(out))) ||
        !same(diagnostic, reinterpret_cast<HANDLE>(_get_osfhandle(err))) ||
        same(output, diagnostic)) return false;

    HANDLE self = GetCurrentProcess();
    if (!DuplicateHandle(self, output, self, &report, 0, FALSE, DUPLICATE_SAME_ACCESS) ||
        !same(report, output) || _dup2(err, out) != 0) return false;
    const auto redirected = reinterpret_cast<HANDLE>(_get_osfhandle(out));
    return same(redirected, diagnostic) && !same(report, redirected) &&
           SetStdHandle(STD_OUTPUT_HANDLE, redirected) &&
           same(GetStdHandle(STD_OUTPUT_HANDLE), diagnostic);
}

// Process-wide for the private child, including declaration workers. The fault
// channel only contains a fixed phase from the monitor and a numeric status.
// Never ask the driver for text or unwind through HIP after a device fault.
std::atomic<bool> failed_native{false};
void native_failure(const char* phase, int code, bool fatal) noexcept {
    if (failed_native.exchange(true) && !fatal) return;
    char line[160]{};
    char* dst = line;
    auto literal = [&](const char* s) { while (*s) *dst++ = *s++; };
    literal("native_failure=");
    dst = std::to_chars(dst, dst + 16, code).ptr;
    literal(fatal ? " fatal=1 phase=" : " fatal=0 phase=");
    for (size_t i = 0; i < 80 && phase[i]; ++i) *dst++ = phase[i];
    *dst++ = '\n';
    const DWORD length = static_cast<DWORD>(dst - line);
    DWORD n = 0;
    const bool written = WriteFile(report, line, length, &n, nullptr) && n == length;
    if (fatal) std::_Exit(71);
    if (!written) std::_Exit(72);
}

bool hip_ok(hipError_t status) {
    brt::attempt_monitor::report("observer", status);
    return status == hipSuccess;
}

template<class... Args>
void record(const Args&... args) {
    std::ostringstream out;
    (out << ... << args) << '\n';
    const auto line = out.str();
    DWORD n = 0;
    require(out.good() && line.size() <= MAXDWORD &&
            WriteFile(report, line.data(), static_cast<DWORD>(line.size()), &n, nullptr) && n == line.size(),
            "cannot write observation");
}

std::string_view env(const char* key) {
    const char* s = std::getenv(key);
    return s ? s : "";
}

struct Launch {
    std::string bdf;
    std::string_view arm;
    const char* config;
    const char* next = nullptr;
    int cli_port = 0;
};

#if !defined(BRL_BRT_CARD_CLI)
void lease_gate(const std::string& bdf, bool solo);

bool switch_arm(int argc, char** argv) {
    return argc == 8 && std::string_view(argv[3]) == "tp1-switch";
}

Launch attempt_gate(int argc, char** argv) {
    const bool switching = switch_arm(argc, argv);
    if (switching) {
        require(std::string_view(argv[1]) == "--red-class-f" && std::string_view(argv[4]) == "--config" &&
                std::string_view(argv[6]) == "--next-config",
                "expected --red-class-f <discovered-bdf> tp1-switch --config <qwen-yaml> --next-config <ornith-yaml>");
    } else {
        require(argc == 6 && std::string_view(argv[1]) == "--red-class-f" &&
                (std::string_view(argv[3]) == "tp1-api" || std::string_view(argv[3]) == "dense" || std::string_view(argv[3]) == "dense-load" ||
                 std::string_view(argv[3]) == "dense-reload" ||
                 std::string_view(argv[3]) == "dense-reply" || std::string_view(argv[3]) == "dense-api" || std::string_view(argv[3]) == "routed" ||
                 std::string_view(argv[3]) == "routed-split16") &&
                std::string_view(argv[4]) == "--config",
                "expected --red-class-f <discovered-bdf> dense|dense-load|dense-reply|dense-reload|dense-api|routed|routed-split16 --config <reviewed-yaml>");
    }
    lease_gate(argv[2], switching || std::string_view(argv[3]) == "tp1-api");
    return {argv[2], argv[3], argv[5], switching ? argv[7] : nullptr};
}
#endif

void lease_gate(const std::string& bdf, bool solo) {
    require(!env("RED_SCHED_JOB").empty() && env("RED_SCHED_BUSES") == "3,6,9,32" &&
            (!std::getenv("RED_SCHED_CLASS") || env("RED_SCHED_CLASS") == (solo ? "S" : "F")),
            "requires manager-verified scheduler lease for 3,6,9,32");
    const auto mask = env("HIP_VISIBLE_DEVICES");
    require(brt::read_card(bdf).bus == bus && bdf[8] <= '1' && !mask.empty() &&
            mask.find_first_not_of("0123456789") == mask.npos && env("ROCR_VISIBLE_DEVICES").empty() &&
            env("CUDA_VISIBLE_DEVICES").empty() && env("GPU_DEVICE_ORDINAL").empty(),
            "rediscover a unique domain-zero bus 3 and expose just its HIP ordinal");
    // Refuse inherited debug, fault, logging, pipeline, PPC, planning and selector overrides.
    auto block = GetEnvironmentStringsW();
    require(block != nullptr, "cannot verify the launcher environment");
    bool clean = true;
    for (auto s = block; *s; s += std::wcslen(s) + 1) {
        const auto starts = [s](const wchar_t* prefix) { return !_wcsnicmp(s, prefix, std::wcslen(prefix)); };
        if ((starts(L"BRILLIANCE_") && !starts(L"BRILLIANCE_MODEL_PATH=")) ||
            (starts(L"RADIANCE_") && !starts(L"RADIANCE_HOME=")) || starts(L"BRL_") ||
            starts(L"AMD_LOG_") || starts(L"HIP_TRACE")) clean = false;
    }
    FreeEnvironmentStringsW(block);
    require(clean, "use a clean launch with only RADIANCE_HOME and BRILLIANCE_MODEL_PATH overrides");
}

fs::path local(const std::string& path) {
    fs::path p(rad::os::widen(path));
    p.make_preferred();
    const auto root = p.root_name().native();
    require(p.is_absolute() && root.size() == 2 && root[1] == L':' &&
            GetDriveTypeW(p.root_path().c_str()) == DRIVE_FIXED, "expected absolute local fixed-drive input");
    return p;
}

bool in_scheduler_job(const std::string& id) {
    const auto job = OpenJobObjectW(JOB_OBJECT_QUERY, FALSE, rad::os::widen("Local\\redsched-" + id).c_str());
    BOOL member = FALSE;
    const bool matched = job && IsProcessInJob(GetCurrentProcess(), job, &member) && member;
    const bool closed = job && CloseHandle(job);
    return matched && closed;
}

int scheduler_port() {
    const auto port = env("RED_SCHED_PORT");
    require(port.size() == 4 && port == env("RED_SCHED_PORTS") &&
            port.find_first_not_of("0123456789") == port.npos, "missing scheduler port");
    const int value = std::stoi(std::string(port));
    require(value >= 8000 && value <= 8039, "expected leased loopback address");
    return value;
}

#if defined(BRL_BRT_CARD_CLI)
Launch cli_gate(const std::string& path) {
    Launch launch{std::string(env("RED_TP1_CLI_BDF")), "tp1-api", path.c_str()};
    lease_gate(launch.bdf, true);
    const std::string id(env("RED_SCHED_JOB"));
    require(env("RED_TP1_CLI_JOB") == id && in_scheduler_job(id), "missing or mismatched TP1 CLI job");
    const auto name = local(path).filename();
    require(name == L"qwen27-preview.yaml" || name == L"qwen4-35b-1card-df2.yaml",
            "expected Qwen27 preview or Qwen4 DF2");
    require(!std::getenv("RED_TP1_DRAIN_JOB") && !std::getenv("RED_TP1_TRACE_JOB") &&
            !std::getenv("RED_TP1_ADAPT_JOB"), "expected a dedicated TP1 CLI job");
    const auto input = GetStdHandle(STD_INPUT_HANDLE);
    DWORD pending = 0;
    require(GetFileType(input) == FILE_TYPE_PIPE && PeekNamedPipe(input, nullptr, 0, nullptr, &pending, nullptr) &&
            !pending, "missing, closed or premature CLI control");
    launch.cli_port = scheduler_port();
    record("cli_entry=1 pid=", GetCurrentProcessId(), " bdf=", launch.bdf, " port=", launch.cli_port);
    return launch;
}
#endif

// Keep both manager attestations immutable. Fleet reads the model from
// each reviewed YAML without mutating process-wide environment on a live host.
void check_switch(const Launch& launch) {
    require(!std::getenv("BRILLIANCE_MODEL_PATH") && !env("RED_TP1_MODEL_1").empty() &&
            !env("RED_TP1_MODEL_2").empty() && env("RED_TP1_TRACE_JOB").empty() &&
            env("RED_TP1_ADAPT_JOB").empty(), "expected two TP1 model paths without override or trials");
    const auto first = local(launch.config), second = local(launch.next);
    require(first.filename() == L"qwen27-preview.yaml" && second.filename() == L"ornith-1.5-9b-1card.yaml" &&
            fs::is_regular_file(first) && fs::is_regular_file(second), "wrong TP1 switch profiles or order");
    const auto input = GetStdHandle(STD_INPUT_HANDLE);
    DWORD pending = 0;
    require(GetFileType(input) == FILE_TYPE_PIPE && PeekNamedPipe(input, nullptr, 0, nullptr, &pending, nullptr) &&
            !pending, "missing, closed or premature switch control");
}

// The arm selects the contract. Neither a path nor agreement between two
// copies of a substituted config establishes which control was requested.
void check_controls(const rad::Config& c, bool routed) {
    using rad::TablePlacement;
    require(c.tp == 1 && c.prefix_cache && !c.prefix_cache_mib && c.prefix_exact &&
            c.max_ctx == (routed ? 65536 : 32768) && c.max_seqs == (routed ? 1 : 5) &&
            c.max_tok == 2048 && c.kv_cache_dtype == (routed ? "i8" : "bf16") &&
            c.state_cache_dtype == "f32" && c.checkpoint_dtype == "f32" &&
            c.checkpoint_policy == "geometric-backoff" && c.checkpoint_interval == 2048 &&
            c.checkpoint_slots == (routed ? 4 : -1) && c.checkpoint_draft_window == routed,
            "wrong TP1 shape, KV type, prefix or checkpoint controls");
    require(c.draft_window == (routed ? rad::DraftWindow::Adaptive : rad::DraftWindow::Fixed) &&
            c.draft_hybrid == routed && c.draft_hybrid_match == 8 && !c.draft_hybrid_max &&
            !c.n_spec_head && !c.spec_ngram && c.spec_ngram_min == 2 && c.spec_ngram_max == 4 &&
            !c.draft_suffix && !c.draft_depth0 && !c.draft_depth_adaptive && !c.draft_coupling &&
            !c.draft_verify_block && !c.draft_verify_traversal && !c.draft_depth_load &&
            c.draft_short_from == -1 && !c.draft_max_lanes && c.draft_min_accept == 0.0 &&
            c.draft_probe == 16 && !c.draft_probe_backoff && !c.dspark_walk &&
            c.draft_model.empty() && c.debug_draft_oracle.empty() && c.plugin_options.empty(),
            "wrong draft window, hybrid or alternate proposal controls");
    require(!c.deterministic && c.gpu_memory_mib == (routed ? 11422 : 0) && c.card_headroom_mib.empty() &&
            c.placement == (routed ? "expert_tiered" : "auto") && c.host_pool_mib == (routed ? 8960 : 0) &&
            c.expert_ram_mib == (routed ? 1525 : 0) && c.weights_disk_tier == routed &&
            c.weights_file_relayout == routed && c.draft_expert_placement == "auto" &&
            c.expert_profile.empty() && c.expert_split.empty() && c.expert_pin_top == 0.0f &&
            c.embedding_placement == TablePlacement::Ram && !c.embedding_placement_given &&
            c.tower_placement == (routed ? TablePlacement::Ram : TablePlacement::Vram) &&
            c.tower_placement_given == routed && !c.ngram_warm && c.ngram_disk_dir.empty() &&
            c.ngram_placement == (routed ? TablePlacement::Disk : TablePlacement::Auto),
            "wrong GPU budget, placement, pool, store or table controls");
}

// Fleet's requested values only, before the engine resolves speculation, tables or fit.
// The caller verifies the YAML, local file identity and W3 eligibility separately.
bool prefix_profile(std::string_view name) {
    return name == "qwen4-35b-1card-df2" || name == "qwen4-35b-1card-mtp";
}

void check_recommended(const rad::Config& c, std::string_view profile_name) {
    using rad::DraftWindow;
    using rad::TablePlacement;
    const bool mtp = profile_name == "qwen4-35b-1card-mtp";
    const bool tier = prefix_profile(profile_name);
    const bool qwen16 = profile_name == "qwen4-35b-1card-16g";
    const bool preview = profile_name == "qwen27-preview";
    const bool inkling = profile_name == "inkling2-mini-iqr-v4-1card";
    const bool bolt = profile_name == "nemotron-bolt-e4b-i8g-1card";
    const bool ornith9 = profile_name == "ornith-1.5-9b-1card";
    const bool ornith35 = profile_name == "ornith-1.5-35b-1card";
    const bool qwen4 = tier || qwen16;
    const bool ornith = ornith9 || ornith35;

    // BRILLIANCE_MODEL_PATH replaces the YAML model. Accept either Windows separator.
    auto path = c.model;
    std::replace(path.begin(), path.end(), '\\', '/');
    const auto model = [&](const char* served, const char* file, int ctx, int seqs, const char* kv, int spec) {
        require(c.served_model_name == served && path == file && c.model_revision.empty(),
                "wrong recommended main model or served name");
        require(c.max_ctx == ctx && c.max_seqs == seqs && c.kv_cache_dtype == kv && c.n_spec == spec,
                "wrong recommended context, concurrency, KV type or speculative depth");
    };
    if (mtp)
        model("qwen4-35b-a3b", "D:/models/hf/davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4/"
              "qwen4-35b-a3b-iq4r-v4.rad", 200000, 4, "i8", 2);
    else if (qwen4)
        model("qwen4-35b-a3b", "D:/models/hf/davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2/"
              "qwen4-35b-a3b-iq4r-v4-df2.rad", qwen16 ? 65536 : 200000, qwen16 ? 2 : 4, "i8", -1);
    else if (preview)
        model("qwen3.8-27b", "D:/models/hf/StillDeadcode/qwen3.8-27b-iqr-v4/qwen3.8-27b-iq4r-l-v4.rad",
              32768, 5, "bf16", -1);
    else if (inkling)
        model("inkling2-mini", "D:/models/hf/StillDeadcode/inkling-2-mini-iq4r-v4/inkling-2-mini-iq4r-v4.rad",
              131072, 4, "i8", 7);
    else if (bolt)
        model("nemotron-3.5-bolt-e4b-i8g", "D:/models/hf/keptn/nemotron-3.5-bolt-e4b-i8g/nemotron-3.5-bolt-e4b-i8g.rad",
              65536, 8, "bf16", 7);
    else if (ornith9)
        model("ornith-1.5-9b", "D:/models/hf/keptn/ornith-1.5-9b-iq8r/ornith-1.5-9b-iq8r.rad",
              131072, 8, "i8", 3);
    else if (ornith35)
        model("ornith-1.5-35b-a3b", "D:/models/hf/keptn/ornith-1.5-35b-a3b-w4a8/ornith-1.5-35b-a3b-w4a8.rad",
              98304, 8, "i8", 2);
    else
        require(false, "unknown recommended TP1 profile");

    // Bolt uses an adaptive window without either hybrid or checkpoint options.
    const bool adaptive = qwen4 || inkling || bolt;
    const bool explicit_hybrid = qwen4 || inkling;
    const bool checkpoint_window = (qwen4 && !mtp) || inkling;
    const bool ram_tower = qwen16 || bolt;
    const bool extra_headroom = tier || ornith;
    require(c.tp == 1 && !c.process_per_card && c.ppc_rank == -1 && !c.plan_only && c.plan_estimate_bus == -1 &&
            c.max_tok == 2048 && c.default_max_tokens == -1 && !c.max_tokens_cap &&
            c.rope_scaling.empty() && c.mm_max_patches == (bolt ? 2520 : -1) &&
            c.mm_audio_frames == -1 && c.state_cache_dtype == "f32" && !c.kv_resident &&
            !c.kv_host_tokens && !c.kv_streams && !c.kv_reserve, "wrong recommended TP1 or batch controls");
    require(c.prefix_cache && c.prefix_exact && c.prefix_cache_mib == (tier ? 2048 : 0) &&
            c.prefix_cache_ttl == 3600 && c.prefix_cache_save.empty() && !c.tier_restore_async && !c.ckpt_stage &&
            c.checkpoint_dir.empty() && c.checkpoint_io == "direct" && c.checkpoint_staging_slots == 2 &&
            c.checkpoint_dtype == "f32" && c.checkpoint_policy == "geometric-backoff" &&
            c.checkpoint_interval == 2048 && c.checkpoint_slots == (tier ? 32 : qwen16 ? 4 : -1) &&
            c.checkpoint_draft_window == checkpoint_window, "wrong recommended prefix or checkpoint controls");
    require(c.draft_window == (adaptive ? DraftWindow::Adaptive : DraftWindow::Fixed) &&
            c.draft_hybrid == qwen4 && c.draft_hybrid_match == 8 && !c.draft_hybrid_max &&
            !c.n_spec_head && !c.spec_ngram && c.spec_ngram_min == 2 && c.spec_ngram_max == 4 &&
            !c.draft_suffix && !c.draft_depth0 && !c.draft_depth_adaptive && !c.draft_coupling &&
            !c.draft_verify_block && !c.draft_verify_traversal && !c.draft_depth_load &&
            c.draft_short_from == -1 && !c.draft_max_lanes && c.draft_min_accept == 0.0 &&
            c.draft_probe == 16 && !c.draft_probe_backoff && !c.dspark_walk && !c.pipe_remote_drafter &&
            c.draft_model.empty() && c.debug_draft_oracle.empty() && c.plugin_options.empty(),
            "wrong recommended draft controls");
    require(c.gpu_memory_mib == (qwen16 ? 14336 : 0) && c.gpu_headroom_mib == (extra_headroom ? 768 : 96) &&
            c.card_headroom_mib.empty() && !c.vram_claim && !c.vram_weights_mib && !c.vram_kv_mib &&
            c.host_headroom_mib == 4096 && c.host_pool_mib == (qwen16 ? 8960 : 0) && c.host_pool_noncoherent &&
            !c.embedding_host_mib && !c.expert_ram_mib && !c.weights_disk_tier && !c.weights_file_relayout &&
            !c.handoff_pool_mib && !c.handoff_p2p_mib && c.prefill_model.empty(),
            "wrong recommended GPU, host or file budgets");
    require(!c.deterministic && !c.prefill_stage_static && !c.copyless_residents && c.weight_sidecar.empty() &&
            c.placement == (qwen16 ? "expert_tiered" : ornith35 ? "all_vram" : "auto") &&
            c.draft_expert_placement == "auto" && !c.draft_expert_placement_given &&
            c.expert_profile.empty() && c.expert_split.empty() && c.expert_pin_top == 0.0f &&
            c.embedding_placement == TablePlacement::Ram && !c.embedding_placement_given &&
            c.tower_placement == (ram_tower ? TablePlacement::Ram : TablePlacement::Vram) &&
            c.tower_placement_given == ram_tower && !c.ngram_warm && c.ngram_disk_dir.empty() &&
            c.ngram_share_dir.empty() && c.ngram_placement == (qwen4 ? TablePlacement::Disk : TablePlacement::Auto),
            "wrong recommended placement or table controls");

    // Distinguish explicit auto, zero, fixed and off from omitted options.
    const auto given = [&](const char* key) { return c.given.count(key) != 0; };
    require(given("--model") && given("--served-model-name") && given("--tp") &&
            given("--max-model-len") && given("--max-num-seqs") && given("--max-num-batched-tokens") == ornith &&
            given("--mm-max-patches") == bolt && given("--kv-cache-dtype") == !preview &&
            given("--num-speculative-tokens") == !preview && given("--draft-window") == !preview &&
            given("--draft-hybrid") == explicit_hybrid && given("--checkpoint-draft-window") == checkpoint_window &&
            given("--checkpoint-slots") == qwen4 && given("--prefix-cache-mib") == qwen4,
            "missing or unexpected recommended shape, cache or draft option");
    require(given("--gpu-headroom-mib") == extra_headroom && given("--gpu-memory-mib") == qwen16 &&
            given("--placement") == (qwen16 || ornith35) && given("--host-pool-mib") == qwen16 &&
            given("--vision-tower-placement") == ram_tower && given("--ngram-placement") == qwen4 &&
            !given("--host-headroom-mib") && !given("--expert-ram-mib") && !given("--weights-disk-tier") &&
            !given("--weights-file-relayout"), "missing or unexpected recommended memory or placement option");
}

void check_arm(const rad::Config& c, bool routed) {
    check_controls(c, routed);
    require(c.n_spec == -1 && !c.embedding_host_mib && !c.vram_weights_mib && !c.vram_kv_mib &&
            c.gpu_headroom_mib == 96 && !c.given.count("--gpu-headroom-mib") && c.given.count("--tp") &&
            c.given.count("--max-model-len") && c.given.count("--max-num-seqs"),
            "expected explicit shape, auto speculation and unsplit budgets");
    // In particular, a missing explicit auto or zero must not pass as a parser default.
    for (const char* key : {"--gpu-memory-mib", "--kv-cache-dtype", "--placement", "--host-pool-mib",
                            "--prefix-cache-mib", "--checkpoint-slots", "--num-speculative-tokens",
                            "--draft-window", "--draft-hybrid", "--checkpoint-draft-window",
                            "--vision-tower-placement", "--ngram-placement", "--weights-disk-tier",
                            "--expert-ram-mib"})
        require((c.given.count(key) != 0) == routed, "missing routed control or overridden dense default");
}

rad::Config profile(const std::string& path, bool routed, const std::string& recommended,
                    const char* model_key) {
    require(fs::is_regular_file(local(path)), "check reviewed YAML location");
    rad::fleet::FleetConfig fc;
    require(rad::fleet::load(path, &fc) == RAD_OK, "fleet YAML or model option parsing failed");
    require(rad::fleet::unsupported(fc).empty() && fc.models.size() == 1 && fc.virtuals.empty() &&
            fc.groups.empty() && !fc.queue_reserve && fc.pinned_numa_node == -1,
            "requires one supported local profile without groups, queue or NUMA overrides");
    auto& entry = fc.models.front();
    const auto eligible = [](const auto& cards) { return cards.empty() || (cards.size() == 1 && cards[0] == 0); };
    auto& c = entry.cfg;
    require(entry.preloads(1) && entry.flex == rad::fleet::FlexSpec{} && eligible(fc.cards) &&
            eligible(entry.cards) && eligible(c.devices), "check preload, flex and visible ordinal restrictions");
    const bool tier = prefix_profile(recommended);
    require(brt::detail::card_settings_supported(c, tier) && !c.debug_graph && !c.calib() &&
            !c.diagnose_mode() && !c.autodiagnose_mode() && !c.proceed_incompatible &&
            !c.accept_reference_kernels && !c.copyless_residents && !c.kv_host_tokens &&
            c.draft_model.empty() && c.weight_sidecar.empty() && c.prefix_cache_save.empty() &&
            c.api_key.empty() && c.api_key_env.empty() && c.expert_stats.empty(),
            "requires isolated text settings, no credentials, bypasses, sidecars or diagnostics");
    c.card_headroom_mib = rad::fleet::card_headroom_for(fc, entry);
    if (recommended.empty()) check_arm(c, routed);
    else check_recommended(c, recommended);
    const auto model = local(c.model);
    const auto home = local(c.radiance_home);
    require(c.model == env(model_key) && model.extension() == L".rad" &&
            fs::is_regular_file(model) && c.radiance_home == env("RADIANCE_HOME") &&
            fs::is_directory(home / L"kernels") && fs::is_directory(home / L"architectures"),
            "verify the local model override and matching HIP plugin home");
    if (fc.log_set) rad::log_set_level(fc.log);
    require(rad::fleet::check_plugin_options(fc, false) == RAD_OK, "check plugin schemas and options");
    c.devices = {0};  // the sole eligible visible device, verified before Engine construction
    return std::move(c);
}

void floor_check() {
    const auto avail = brt::WindowsMachineOs{}.memory().avail;
    require(avail >= hb::kDefaultHostFloor, "Available unknown or below the host floor");
}

bool known(hb::Bytes b) { return b.state == hb::State::Known && b.v >= 0; }

// The ten engine counters are cumulative on the starter thread. Never
// reset them, the process monitor, the split latch or the selected backend.
void reload_counters(unsigned passes, unsigned configured) {
    using namespace counts;
    require(starts == passes && declarations == passes && plans == passes && queue_pairs == passes &&
            fits == passes && placements == passes && final_reads == passes && conversions == passes &&
            configures == configured && loads == configured, "unexpected cumulative startup counts");
    // Only the first bringup has the startup exemption (device.h).
    require(rad::dev_engine_ready.load() == (configured != 0) &&
            rad::dev_stuck_exit_ms.load() == 60000 && rad::dev_pinned_numa_node.load() == -1,
            "unexpected process readiness or startup guards");
    require(brt::attempt_monitor::installed() && !brt::attempt_monitor::failed() && !failed_native.load() &&
            !brt::attempt_monitor::router_requests.load(), "native monitor failed or dense router activity");
    for (const auto& event : router_events) require(!event.load(), "unexpected dense router event");
}

struct Usage;
struct Reload {
    std::uint64_t transport_generation = 0;
    // Dense reload holds one anchor across both opens. A switch closes
    // each anchor at retirement and carries only the first file's stamp.
    std::optional<brt::card_file::WindowsOwner> anchor;
    bool switching = false;
    brt::card_file::detail::Stamp first_file{};
    int port = 0;
    std::uint64_t generation = 1, epoch = 1;
    std::unique_ptr<Usage> baseline;  // pre-start, then the verified post-close counts
    Access::Replies reference{};

    void close_anchor(bool success) {
        if (!anchor) {
            require(!success, "missing reload file guard");
            return;
        }
        const auto guard = anchor->finish();
        anchor.reset();
        require(guard.released && (!success || guard.intact), "reload file continuity or close failed");
    }
};

struct ParkTrial {
    Access::ParkChunk chunk;
    Bytes budget = 0, reserved = 0, loaded = 0, elastic = 0;
    bool posted = false, freed = false;
};

struct Provisional {
    brt::Host& host;
    Reload* reload = nullptr;
    unsigned prior = 0;
    std::unique_ptr<Access::Dense> dense;
    brt::card_file::WindowsOwner file{};
    brt::card_file::MainReceipt reader;
    unsigned main_checks = 0;
    brt::SessionId id = 0;
    std::uint64_t generation = 0, epoch = 0;
    bool closed = false, load = false;
    brt::ReservationId grant = 0;
    std::string recommended;
    bool reply = false, api = false;
    bool drain = false;
    bool checkpoint_required = true;
    bool private_job = false, checkpoint_bound = false;
    int port = 0;
    std::unique_ptr<rad::server::Front> front;
    brt::CardSession session{host};
    brt::CardBacking backing;
    std::optional<ParkTrial> park;
    unsigned posted() const { return backing.posted() + (park && park->posted); }
    unsigned freed() const { return backing.freed() + (park && park->freed); }
    brt::CardSession::Grant ticket{};
    std::optional<brt::CardStore> store;
    unsigned receipts() const {
        if (!reply || !grant) return 0;
        const auto v = host.view();
        if (!v || v->reservations.size() != 1 || v->reservations[0].lines.size() != 1) return 0;
        const auto& line = v->reservations[0].lines[0];
        const bool fixed = std::any_of(line.receipts.begin(), line.receipts.end(), [](const auto& r) {
            return r.event == "checkpoint-store" && r.kind == brt::Kind::Pinned && r.bytes > 0;
        });
        return (line.checkpoint_actual > 0 || fixed) ? (std::any_of(line.unbacks.begin(), line.unbacks.end(),
            [](const auto& u) { return u.event == "checkpoint-store-free"; }) ? 2u : 1u) : 0u;
    }
    unsigned retired_receipts = 0;
    // Host keeps closed history in opening order. Only the last row can
    // own anything, including during admission and asynchronous cleanup.
    bool history(const brt::View& v) const {
        if (v.discarded_sessions || v.sessions.size() != prior + 1) return false;
        if (!reload) return true;
        if (prior) {
            const auto& first = v.sessions.front();
            if (first.id != 1 || first.opened_generation != 1 || first.closed_order != 1 ||
                first.state != brt::SessionState::Closed || !first.reservations.empty()) return false;
        }
        const auto& now = v.sessions.back();
        return id == prior + 1 && now.id == id && now.opened_generation == generation &&
               now.closed_order == (closed ? id : 0) && !host.abandoned_sessions() &&
               host.open_sessions() == (closed ? 0u : 1u);
    }

    bool held() const {
        const auto v = host.view();
        return load && grant && !closed && host.state() == brt::State::Running && v &&
               v->generation == generation + 1 + receipts() + posted() + freed() &&
               v->epoch == epoch + (receipts() > 0) + posted() &&
               (!reply || session.accepting(ticket)) && history(*v) &&
               v->sessions.back().id == id && v->sessions.back().state == brt::SessionState::Open &&
               v->sessions.back().reservations.size() == 1 && v->sessions.back().reservations.front() == grant &&
               (!reload || (ticket == brt::CardSession::Grant{id, grant, generation + 1} &&
                            grant == id && v->reservations.size() == 1 &&
                            v->reservations.front().generation == ticket.generation)) &&
               v->reservations.size() == 1 && v->reservations.front().id == grant &&
               v->reservations.front().session == id && v->reservations.front().state == brt::ResState::Held &&
               v->loans.empty() && v->sections.empty();
    }

    void check(brt::State state = brt::State::Running) const {
        if (grant && !closed) {
            require(state == brt::State::Running && held(), "live dense reservation lost");
            return;
        }
        const auto v = host.view();
        require(v && host.state() == state && !host.abandoned_sessions() &&
                host.open_sessions() == (closed ? 0u : 1u) && history(*v) &&
                v->sessions.back().id == id && id &&
                v->sessions.back().state == (closed ? brt::SessionState::Closed : brt::SessionState::Open) &&
                v->sessions.back().reservations.empty() && v->sessions.back().opened_generation == generation &&
                v->generation == generation + (closed ? (grant ? 3 + retired_receipts + posted() + freed() : 1) : 0) && v->epoch == epoch + (retired_receipts > 0) + (grant && (private_job || (checkpoint_bound && !retired_receipts))) + posted() &&
                v->sections.empty() && v->loans.empty() && v->reservations.empty(),
                "unexpected session, grant, generation, epoch or retained backing");
        const auto& t = v->totals;
        require(!t.loans && !t.sections_pinned && !t.sections_pageable && !t.section_views_pinned &&
                !t.vram_pools_unknown, "unsettled ledger rows");
        for (std::size_t i = 0; i < t.held.size(); ++i)
            require(!t.held[i] && !t.lent[i] && !t.recalling[i], "nonempty ledger totals");
    }

    void begin() {
        const auto sel = host.selection();
        const auto v = host.view();
        require(sel.impl == brt::Impl::Brilliance && sel.source == "default" && sel.error.empty() &&
                v && v->sessions.size() == prior && !v->discarded_sessions &&
                v->reservations.empty() && v->generation < UINT64_MAX,
                "requires default reference host and settled previous session");
        if (reload) {
            reload_counters(prior, prior);
            require(brt::process_host() == &host && host.state() == brt::State::Running &&
                    !host.open_sessions() && !host.abandoned_sessions() &&
                    v->generation == reload->generation && v->epoch == reload->epoch,
                    "reload host or ledger boundary changed");
        }
        if (!prior) {
            require(!brt::device_reached() && !rad::device_pin_counters().active,
                    "requires a fresh default reference host before dispatch");
        } else {
            require(reload && prior == 1 && brt::device_reached() && rad::device_pin_counters().active &&
                    reload->baseline &&
                    (reload->switching ? !reload->anchor && reload->first_file.valid() :
                                         reload->anchor && reload->anchor->stable()), "missing settled first load");
        }
        generation = v->generation;
        epoch = v->epoch;
        id = reply ? session.provision() : host.open_session(nullptr);  // acquired before declaration
        require(id != 0, "could not establish provisional owner");
        check();
        record("default_reference=1 provisional_session=", id, " generation=", generation, " epoch=", epoch);
    }

    void finish() {
        check();
        retired_receipts = receipts();
        if (reply && grant) {
            require((!store || store->freed()) && session.close(ticket) &&
                    session.retire(ticket, {true, true}), "dense session retirement failed");
        } else {
            require(reply ? session.cancel_provision() : host.close_session(id), "provisional session close refused");
            if (grant) require(host.retire(brt::Caller{id}, grant), "dense grant retirement failed");
        }
        closed = true;
        check();
    }
};

struct Usage {
    struct Account {
        Bytes live = -1, calls = -1;
        explicit Account(int kind) { rad::rad_dev_alloc_totals(kind, &live, &calls); }
        bool operator==(const Account&) const = default;
    };
    Account device{RAD_MEM_DEVICE}, host{RAD_MEM_HOST}, pinned{RAD_MEM_HOST_PINNED}, mapped{RAD_MEM_HOST_MAPPED};
    Bytes vmem = rad::rad_dev_vmem_committed(), events = rad::rad_dev_live_events();
    rad::PinCounters pins = rad::device_pin_counters();

    explicit Usage(const char* phase, int owner) {
        require(owner > 0, "missing Engine owner");
        const auto tracked = rad::dev_owner_bytes(owner, 0);
        record(phase, " owner=", owner, " tracked=", tracked, " device=", device.live, "/", device.calls,
               " vmem=", vmem, " events=", events, " host=", host.live, "/", host.calls,
               " pinned=", pinned.live, "/", pinned.calls, " mapped=", mapped.live, "/", mapped.calls,
               " native_engine=", pins.engine, " reported_lib=", pins.lib);
        for (auto a : {device, host, pinned, mapped})
            require(a.live >= 0 && a.calls >= 0 && (!a.live || a.calls), "missing dispatch accounting");
        require(pins.active && !pins.lib && pins.allowance >= 0 &&
                brt::card_bytes_fit({pinned.live, mapped.live}) && pins.engine == pinned.live + mapped.live,
                "unaccounted native pins or library activity");
        require(!tracked && !vmem && !device.live && !events, "unexpected device backing or event handles");
    }

    void empty() const {
        require(!host.live && !pins.engine, "host or pin cleanup cannot be confirmed");
    }

    bool same(const Usage& other) const {
        return device == other.device && host == other.host && pinned == other.pinned && mapped == other.mapped &&
               pins.allowance == other.pins.allowance;
    }
};

struct Identity {
    std::string expected;
    std::uint64_t luid = 0, stamp = 0, sample = 0;

    bool inspect_job = false;

    void read(const Provisional& owner) {
        require(!failed_native.load(), "native failure before resampling");
        owner.check();
        floor_check();
        int n = -1, current = -1;
        require(hip_ok(hipPeekAtLastError()) && hip_ok(hipGetDeviceCount(&n)) && n == 1 &&
                rad_dev_count() == 1 && hip_ok(hipGetDevice(&current)) && current == 0 &&
                rad::dev_pci_address(current) == expected, "check HIP count, current ordinal, BDF and HIP status");
        hipDeviceProp_t props{};
        require(hip_ok(hipGetDeviceProperties(&props, current)) && !props.integrated &&
                props.luidDeviceNodeMask <= 1, "need a discrete single-node HIP identity");
        std::uint64_t actual = 0;
        static_assert(sizeof actual == sizeof props.luid);
        std::memcpy(&actual, props.luid, sizeof actual);
        require(actual && (!luid || luid == actual), "HIP adapter LUID missing or changed");
        luid = actual;

        const auto process = rad::device_pin_snapshot();
        require(process.visible == 1 && process.selected == 1 && process.taken_ns &&
                !process.pin_override && !process.pin_override_invalid && !process.budget_from_formula &&
                known(process.shared_budget) && process.shared_budget.v > 0, "check measured DXGI shared pin cap");
        auto probe = brt::make_native_card_probe(current, expected);
        require(probe != nullptr, "native identity reader unavailable");
        brt::CardReadTrace trace;
        auto source = probe->bind(process, brt::PoolBacking::Unknown, trace);
        // Reader correlation only, never passed to an admission or a reservation.
        const brt::CaptureAsk ask{{++sample, owner.epoch}, {bus}};
        const auto capture = brt::runtime_detail::read_all(source, ask);
        require(!failed_native.load() && !trace.restore_failed && capture.failed.empty() && trace.samples.size() == 1,
                "native capture or device restoration failed");
        if (inspect_job) {
            // Diagnostic only. Neither the PID nor the innermost job
            // establishes the launch chain, peer limits or isolation.
            const auto s = brt::card_job::observe(ask.ticket);
            const auto limits = s.innermost.value_or(brt::card_job::Limits{});
            record("job_sample=", sample, " pid=", s.process.pid, " created=", s.process.created,
                   " membership=", int(s.membership), " commit_known=", bool(s.private_usage),
                   " private_usage=", s.private_usage.value_or(0), " inner=", bool(s.innermost),
                   " flags=", limits.flags, " process_limit=", limits.process, " job_limit=", limits.job,
                   " isolated=0");
        }
        const auto& raw = trace.samples.front();
        require(raw.hip.answered && raw.hip.total_bytes && raw.dxgi_before.answered && raw.dxgi_before.budget &&
                raw.dxgi_after.answered && raw.dxgi_after.budget, "missing native adapter reading");
        const auto& machine = capture.m;
        const auto& pins = capture.p;
        const auto& job = capture.j;
        const auto& cards = capture.c;
        const auto& m = machine.machine;
        require(machine.ticket == ask.ticket && pins.ticket == ask.ticket && job.ticket == ask.ticket &&
                m.taken_ns > stamp && m.taken_ns > process.taken_ns && known(m.ram_total) &&
                known(m.ram_avail) && m.ram_avail.v >= hb::kDefaultHostFloor && known(m.commit_avail) &&
                m.process_commit >= 0 && (known(m.job_object) || m.job_object.state == hb::State::Unbounded) &&
                known(pins.engine) && known(pins.lib) && job.room.state == hb::State::Unbounded,
                "stale or incomplete host, job, floor or pin evidence");
        // Three reads per pass. Only the middle one can include declaration pins.
        if (owner.reload && sample % 3 != 2)
            require(!pins.engine.v && !pins.lib.v, "nonzero reload boundary pins");
        stamp = m.taken_ns;
        require(!trace.switches &&
                !trace.restores && trace.original_device == current && trace.devices.size() == 1 &&
                trace.devices.front() == current && cards.ticket == ask.ticket && cards.cards.size() == 1 &&
                cards.cards.front().card == bus && known(cards.cards.front().vram_free),
                "verify fresh HIP and Windows adapter address, LUID, local room and unchanged device");
        require(hip_ok(hipPeekAtLastError()) && hip_ok(hipGetDevice(&current)) && current == 0,
                "HIP error or device changed after native reading");
        record("sample=", sample, " bdf=", expected, " luid=", luid, " visible=", n, " ordinal=", current,
               " timestamp_ns=", stamp, " available=", m.ram_avail.v, " commit=", m.commit_avail.v,
               " private=", m.process_commit, " engine_pins=", pins.engine.v, " reported_lib=", pins.lib.v,
               " card_room=", cards.cards.front().vram_free.v);
    }
};

Bytes product(Bytes n, Bytes unit) {
    require(n >= 0 && unit > 0 && n <= INT64_MAX / unit, "invalid byte product");
    return n * unit;
}

Bytes sum(std::initializer_list<Bytes> parts) {
    require(brt::card_bytes_fit(parts), "unknown or overflowing byte sum");
    Bytes total = 0;
    for (auto part : parts) total += part;
    return total;
}

void settings(const brt::CardBase& base, const rad::Config& requested, const rad::Config& effective) {
    const auto values = [](const rad::Config& c) {
        return std::vector<std::string>{
            std::to_string(c.tp), c.process_per_card ? "true" : "false", std::to_string(c.max_ctx),
            std::to_string(c.max_seqs), std::to_string(c.host_pool_total_mib()), std::to_string(c.expert_ram_mib),
            c.weights_disk_tier ? "true" : "false", c.weights_file_relayout ? "true" : "false",
            std::to_string(c.prefix_cache_mib), std::to_string(c.vram_weights_mib), std::to_string(c.vram_kv_mib)};
    };
    const auto before = values(requested), after = values(effective);
    require(base.settings.size() == std::size(brt::kPlanSettingKeys) && before.size() == base.settings.size(),
            "missing base settings");
    for (std::size_t i = 0; i < before.size(); ++i) {
        const auto& s = base.settings[i];
        require(s.key == brt::kPlanSettingKeys[i] && s.requested == before[i] && s.effective == after[i] &&
                s.changed == (before[i] != after[i]), "base settings differ from launch or live config");
        record(brt::kPlanSettingKeys[i], " requested=", before[i], " effective=", after[i]);
    }
}

void assembly(bool routed, const brt::CardBase& base, const brt::CardPlacement& placed,
              const brt::CardFinalReading& final, const rad::RadFile& file, bool snap, const Usage& live, const std::string& profile_name) {
    const auto& p = placed.pass;
    const auto& a = p.requested;
    const auto& c = p.effective;
    const auto& r = placed.rank_cfg;
    const auto& f = placed.facts;
    const auto& h = final.host;
    const auto& n = base.ordinary_and_bound;
    const auto& ck = base.checkpoint;
    require(&final.pass == &p && &a != &c && &a != &r && placed.planned && placed.fit.ran &&
            p.path && !p.path->host_device && !p.path->broker && !p.path->pipeline && !p.path->ppc &&
            !c.plan_only && p.ranks == 1 && p.rank == 0 && p.probed == 1 && !p.plan.vram_shortfall &&
            file.size() > 0 && file.entry_count() > 0 && file.path() && c.model == file.path() &&
            base.identity.model == brt::model_label(c.model) && base.identity.served_name == c.served_model_name &&
            base.identity.revision == c.model_revision, "wrong container, rank, placement or pass");
    const bool matrix = !profile_name.empty();
    const auto& ctx = p.program.ctx;
    const auto& head = p.program.drafter;
    const auto tiers = p.plan.expert_tiers();
    if (matrix) {
        check_recommended(a, profile_name);
        require(c.n_spec > 0 && c.n_spec == r.n_spec && c.n_spec == ctx.max_spec &&
                (a.n_spec < 0 || a.n_spec == c.n_spec) && a.max_ctx == c.max_ctx &&
                a.max_seqs == c.max_seqs && a.draft_window == c.draft_window &&
                a.draft_hybrid == c.draft_hybrid && a.kv_cache_dtype == c.kv_cache_dtype &&
                ctx.kv_dtype == (a.kv_cache_dtype == "i8" ? RAD_I8 : RAD_BF16) &&
                a.prefix_cache_mib == c.prefix_cache_mib && a.checkpoint_slots == c.checkpoint_slots &&
                a.gpu_memory_mib == c.gpu_memory_mib && a.placement == c.placement &&
                (!a.tower_placement_given || c.tower_resolved == a.tower_placement) &&
                (a.ngram_placement == rad::TablePlacement::Auto || a.ngram_placement == c.ngram_resolved) &&
                p.plan.dynamic, "recommended controls changed at placement");
        settings(base, a, c);
    } else {
        check_arm(a, routed);
        // The split can add the embedding to the total host pool. Check the
        // configured share separately, and the claim against this card's reading.
        for (const auto* live_cfg : {&c, &r}) {
            check_controls(*live_cfg, routed);
            const auto headroom = routed ? f.capacity / rad::kMiB - live_cfg->gpu_memory_mib : 96;
            require(headroom >= 0 && live_cfg->gpu_headroom_mib == headroom &&
                    live_cfg->embedding_resolved == rad::TablePlacement::Ram && live_cfg->embedding_host_mib > 0 &&
                    live_cfg->tower_resolved == live_cfg->tower_placement &&
                    (!routed || live_cfg->ngram_resolved == rad::TablePlacement::Disk),
                    "effective GPU claim or table placement changed");
        }
        require(c.n_spec > 0 && (routed || c.n_spec == 7) && r.n_spec == c.n_spec &&
                p.probe.spec == c.n_spec && ctx.max_spec == c.n_spec && !ctx.draft_head_off && !ctx.draft_coupling &&
                head.kind == RAD_DRAFT_BLOCK && head.depth == c.n_spec && !p.program.drafter_tree &&
                head.block >= 2 && (head.block == head.depth + 1LL || (routed && head.block == head.depth)),
                "expected the auto depth and matching block draft chain");
        require(ctx.kv_dtype == (routed ? RAD_I8 : RAD_BF16) && ctx.expert_file_tier == (routed ? 1 : 0) &&
                p.plan.dynamic && (!routed || p.plan.strategy == rad::Strategy::ExpertTiered),
                "declared KV type, file tier or placement differs from the arm");
        settings(base, a, c);
        if (routed)
            require(p.plan.dynamic && tiers.n[2] > 0 && p.plan.ram_bytes > 0 && c.expert_ram_mib == a.expert_ram_mib &&
                    c.weights_disk_tier && !placed.fit.store_dropped, "routed arm lost dynamic placement or explicit store");
        else
            require(!p.plan.ram_bytes && !c.expert_ram_mib &&
                    std::all_of(std::begin(tiers.n), std::end(tiers.n), [](auto x) { return x == 0; }),
                    "dense arm has routed units or store");
    }
    const auto cap = product(c.prefix_cache_mib, rad::kMiB);
    require(bool(base.prefix) == prefix_profile(profile_name) &&
            bool(p.prefix) == bool(base.prefix) && bool(cap) == bool(p.prefix), "prefix path changed");
    const auto index = base.prefix ? base.prefix->live().index : 0;
    const auto pages = base.prefix ? base.prefix->pageable() : 0;
    const auto staging = base.prefix ? base.prefix->device_limit() : 0;
    if (base.prefix) {
        const auto& tier = *base.prefix;
        require(tier.bound(n, ck.bytes) && tier.same_shape(*p.prefix) && cap == tier.cap,
                "prefix coverage changed");
        record("prefix_cap=", cap, " arena=", tier.arena(), " slots=", tier.slots(),
               " index=", index, " pageable=", pages, " stage=", tier.live().stage, " device=", staging);
    }
    require(h.taken && h.stage == brt::VerdictStage::FromThePlans && h.ok && h.why.empty() &&
            h.pins.visible == 1 && h.pins.selected == 1 && h.pinned_now == live.pins.engine &&
            h.floor >= rad::kHostRamFloor && h.misc == sum({rad::kHostMiscAllowance, cap}) &&
            h.ram_store == p.plan.ram_bytes && h.relay_scratch == placed.relay_scratch &&
            h.relay_scratch == (c.weights_file_relayout || c.expert_ram_mib ? rad::relay_scratch_bound(c.tp) : 0) &&
            h.pins_new == sum({product(r.host_pool_total_mib(), rad::kMiB), placed.tower_pins, p.staging}) &&
            final.to_unix_ms >= p.from_unix_ms && p.from_unix_ms > 0, "final host reading disagrees with placement");
    require(p.drafter_snap.has_value() && p.drafter_snap == placed.drafter_snap && (matrix || *p.drafter_snap == routed),
            "wrong drafter snapshot policy");
    // Policy is an input. The sink receives the actual post-plan_groups result.
    require(matrix ? (!snap || *p.drafter_snap) : snap == routed, "wrong planned drafter snapshot groups");
    if (routed)
        require(std::any_of(p.program.kv_groups.begin(), p.program.kv_groups.end(), [](const auto& g) {
                    return g.drafter && g.decl.kind == RAD_KV_WINDOW && !g.zero && !g.layers.empty();
                }), "missing nonzero drafter window declaration");
    const bool exact = matrix ? (c.checkpoint_slots >= 0 || !p.slot) : routed;
    require((p.slot > 0 || (matrix && !p.slot)) && base.slot == p.slot &&
            ck.kind == (exact ? brt::CheckpointBoundKind::Exact : brt::CheckpointBoundKind::UpperBound),
            "checkpoint stride or bound kind changed");
    const auto slots = exact ? (p.slot ? c.checkpoint_slots : 0) :
        std::max<Bytes>(brt::kCheckpointBoundFloorSlots, h.ram_total / 8 / p.slot);
    const auto arena = rad::arena_plan_bytes(p.program, nullptr, nullptr);
    const auto host_arena = brt::host_arena_pin_bytes(rad::arena_host_bytes(p.program));
    const auto pools = product(sum({r.vram_weights_mib, r.vram_kv_mib}), rad::kMiB);
    require(p.raw_arenas == rad::arena_host_bytes(p.program) && p.host_late == sum({p.raw_arenas, p.staging, p.store}) &&
            p.store == product(exact ? slots : brt::kCheckpointBoundFloorSlots, p.slot) &&
            ck.cap_slots == slots && ck.bytes == product(slots, p.slot) &&
            n.checkpoint_pin_bound == (exact ? 0 : ck.bytes) && n.rank == p.rank && n.card == bus &&
            n.pinned == sum({h.pins_new, host_arena, exact ? ck.bytes : 0, cap, index}) &&
            n.pageable == sum({product(r.expert_ram_mib, rad::kMiB), h.relay_scratch, pages}) && sum({n.misc, cap}) == h.misc &&
            n.vram_pools_known && n.vram_committed_known && !n.vram_reserved && n.vram_pools == pools &&
            n.vram_committed == sum({pools, arena, f.staging, f.prefetch}) &&
            f.staging == sum({p.step_device, staging}) && f.capacity == p.card.vram && f.free >= 0 && f.free <= f.capacity,
            "base differs from effective device split, host charges or checkpoint accounting");
    record("arm_controls gpu_mib=", c.gpu_memory_mib, " host_pool_mib=", c.host_pool_mib,
           " expert_tiered=", c.placement == "expert_tiered", " kv_i8=", ctx.kv_dtype == RAD_I8,
           " tower_ram=", c.tower_resolved == rad::TablePlacement::Ram,
           " ngram_auto=", a.ngram_placement == rad::TablePlacement::Auto,
           " ngram_disk=", c.ngram_resolved == rad::TablePlacement::Disk, " slots=", c.checkpoint_slots);
    record("draft_controls requested=", a.n_spec, " explicit_auto=", a.given.count("--num-speculative-tokens"),
           " auto_probe_ok=1 block_head=", head.kind == RAD_DRAFT_BLOCK, " head_depth=", head.depth,
           " block_rows=", head.block, " tree=", p.program.drafter_tree, " hybrid=", c.draft_hybrid,
           " checkpoint_draft_window=", c.checkpoint_draft_window);
    record("interval_ms=", p.from_unix_ms, "..", final.to_unix_ms, " entries=", file.entry_count(),
           " dynamic=", p.plan.dynamic, " speculative=", c.n_spec, " adaptive=", c.draft_window == rad::DraftWindow::Adaptive,
           " drafter_policy=", *p.drafter_snap, " drafter_planned=", snap, " slot=", p.slot,
           " provision=", p.store, " cap_slots=", slots, " checkpoint_bytes=", ck.bytes);
    record("expert_units vram=", tiers.n[0], " pool=", tiers.n[1], " ram=", tiers.n[2],
           " drive=", tiers.n[3], " mapped=", tiers.n[4], " store_used=", p.plan.ram_bytes,
           " store_budget=", p.plan.ram_budget, " relay=", h.relay_scratch);
    record("capacity=", f.capacity, " free=", f.free, " hidden=", f.others_hidden, " queue_bytes=", f.queue_bytes,
           " queue_scratch=", f.queue_scratch, " arena=", arena, " ring=", p.program.arena_stage_bytes,
           " staging=", f.staging, " prefetch=", f.prefetch, " pools=", pools, " device_base=", n.vram_committed);
    record("others_known=", p.card.others_known, " other_bytes=", p.card.others_known ? p.card.others : -1,
           " queue_count=", f.n_queues, " pin_total_ram=", h.ram_total);
    record("final_available=", h.avail, " final_commit=", h.commit_avail, " cap=", h.pin_cap,
           " pinned_now=", h.pinned_now, " pins_new=", h.pins_new, " tower=", placed.tower_pins,
           " staging_host=", p.staging, " arena_host=", host_arena, " ordinary_pins=", n.pinned,
           " bound=", n.checkpoint_pin_bound, " pageable=", n.pageable, " misc=", n.misc, " floor=", h.floor,
           " base_required=", sum({n.pinned, n.checkpoint_pin_bound, n.pageable, n.misc, h.floor}));
}

struct Sink final : brt::CardPlacementSink {
    rad::Engine& engine;
    Provisional& owner;
    Identity& identity;
    bool routed;
    unsigned calls = 0;
    std::optional<Usage> live;
    bool observed = false;

    Sink(rad::Engine& e, Provisional& o, Identity& i, bool arm)
        : engine(e), owner(o), identity(i), routed(arm) {
        allow_qwen_prefix = prefix_profile(owner.recommended);
        selected_bus = bus;
        selected_device = 0;
        selected_bdf = identity.expected;
    }

    brt::card_loader::InventoryWorkspace inventory_workspace;
    brt::card_file::MainReceipt& main_receipt() noexcept override { return owner.reader; }
    bool verify_main(int fd, std::int64_t bytes) noexcept override {
        if (fd < 0) return false;
        const auto handle = _get_osfhandle(fd);
        if (handle == -1 || !owner.file.check(brt::card_file::Reader::Main, reinterpret_cast<HANDLE>(handle)) ||
            !owner.file.check_size(bytes)) return false;
        if (auto* reload = owner.reload) {
            const auto main = reinterpret_cast<HANDLE>(handle);
            if (!reload->anchor || !reload->anchor->check(brt::card_file::Reader::Main, main) ||
                !reload->anchor->check_size(bytes)) return false;
            if (reload->switching) {
                brt::card_file::detail::Stamp stamp{};
                if (!brt::card_file::detail::Win32{}.read(main, stamp) || !stamp.valid()) return false;
                if (!owner.prior && !owner.main_checks) reload->first_file = stamp;
                if (owner.prior ? stamp.same_object(reload->first_file) : stamp != reload->first_file) return false;
            }
        }
        ++owner.main_checks;
        return true;
    }
    bool dense_load_granted() const override {
        return !routed && observed && owner.held() && !failed_native.load() && !brt::attempt_monitor::failed();
    }
    unsigned extras_calls = 0;
    std::optional<brt::CardExtras> quoted;

    void observe_extras(const brt::CardPlacement& placed, const brt::CardFinalReading& final,
                        const brt::CardExtraFacts& facts, const brt::CardExtraResult& result) override {
        require(++extras_calls == 1 && !calls && counts::configures == owner.prior &&
                counts::loads == owner.prior &&
                facts.table_miss == brt::CardTableMiss::Unknown && !result.sizes &&
                result.code == "unsupported", "expected refusal of incomplete table coverage");
        record("extras_calls=1 table_policy=unknown covered=0 grant=none");
        // Price and freeze this pass. Only the live context may claim it.
        // A planning-only observation still authorizes no table allocation.
        require(&placed.pass == &facts.pass, "different passes for placement and table sizing");
        auto proposal = facts;
        proposal.table_miss = brt::CardTableMiss::Refuse;
        auto priced = brt::card_extras(placed, final, proposal);
        const auto* sizes = priced.sizes ? &*priced.sizes : nullptr;
        if (sizes) declared_tables = std::make_shared<brt::CardTables>(facts.pass.program, *sizes);
        const bool tables = declared_tables && declared_tables->valid();
        Bytes extra_device = 0;
        if (sizes) for (const auto& slab : sizes->device)
            require(brt::detail::extra_add(extra_device, slab.bytes), "extra device bytes overflow");
        // A fixed numeric vocabulary keeps path and plugin diagnostics private.
        static constexpr std::string_view reasons[] = {"", "unsupported", "invalid-tables",
            "invalid-routing", "invalid-draft", "invalid-readback", "invalid-eog", "overflow",
            "insufficient-vram", "bad-view"};
        const auto reason = std::find(std::begin(reasons), std::end(reasons), priced.code);
        record("extra_sized=", bool(sizes), " reason=", reason - std::begin(reasons),
               " tables_valid=", tables, " table_bytes=", sizes ? sizes->pins.weight_tables : -1,
               " added_pins=", sizes ? sizes->additional_pins : -1,
               " device_slabs=", sizes ? sizes->device.size() : 0,
               " raw_device=", sizes ? extra_device : -1, " policy_installed=0");
        record("tail=", facts.cpu_tail.value_or(true), " xp=", facts.xp_supported.value_or(true),
               " debug=", facts.op_diagnostics.value_or(true), " prefetch=", placed.facts.prefetch,
               " held_out=", placed.facts.held_out, " cvec_slots=", facts.pass.program.cvec_slots);
        brt::detail::ExtraTableFailure failure;
        Bytes declared = 0;
        const bool valid = brt::detail::extra_tables(facts.pass.program, declared, &failure);
        record("table_map=", valid, " declared_bytes=", declared, " first_op=", failure.op,
               " first_operand=", failure.operand, " table_reason=", int(failure.reason));
        if (tables) quoted = std::move(priced.sizes);

    }

    int before_pools(const brt::CardBase& base, const brt::CardPlacement& placed,
                     const brt::CardFinalReading& final, const rad::RadFile& file, bool snap) override {
        require(extras_calls == 1 && ++calls == 1 && Access::matches(engine, placed, file) &&
                counts::configures == owner.prior && counts::loads == owner.prior,
                "wrong engine, setup, sink count or early allocation");
        if (owner.reload) {
            reload_counters(owner.prior + 1, owner.prior);
            require(Access::fresh_plugins(engine), "expected reopened plugin set and sole engine slot");
            record("registry_live=1 slot=0 plugins=", rad::rad_tools_registry().plugins().size(),
                   " engine_instances=", Access::instances(engine), " early_configures=", counts::configures,
                   " early_loads=", counts::loads);
        }
        const auto& p = placed.pass;
        require(bool(split_evidence) == identity.inspect_job, "unexpected or missing split");
        if (split_evidence) {
            const auto& z = *split_evidence;
            require(routed && routed_weights_ceiling_mib == 8088 && z.weights_mib > 0 &&
                    z.weights_mib <= *routed_weights_ceiling_mib &&
                    z.weights_mib == placed.rank_cfg.vram_weights_mib &&
                    z.kv_mib == placed.rank_cfg.vram_kv_mib && z.stage == p.program.arena_stage_bytes,
                    "split differs from final rank");
            record("trial_ceiling=", *routed_weights_ceiling_mib, " original_mib=", z.original_mib,
                   " original_ring=", z.original_stage, " trial_mib=", z.weights_mib,
                   " trial_ring=", z.stage, " withheld=", z.withheld, " kv_mib=", z.kv_mib);
        }
        require(base.device == selected_device && p.device == selected_device && p.identified_device == selected_device &&
                p.selected_bus == bus && p.card.bdf == selected_bdf && p.identified_bdf == selected_bdf &&
                base.bdf == selected_bdf, "engine, pass or base differs from discovered card");
        identity.read(owner);
        require(!failed_native.load() && !brt::attempt_monitor::failed() && p.planning_props,
                "missing planning properties or latched native failure");
        const auto g = brt::card_granule::read_native({selected_device, selected_bus, selected_bdf, identity.luid});
        using Mode = brt::card_granule::State;
        require(!failed_native.load() && !brt::attempt_monitor::failed() && g.status == RAD_OK &&
                (g.state == Mode::Enabled || g.state == Mode::Unsupported),
                "native granularity or device verification failed");
        const brt::CardCoverFacts facts{p, engine.owner(), &*p.planning_props, selected_bdf,
                                        g.state == Mode::Enabled, g.granule, true, false, false, false};
        Bytes margin = 0;
        const bool matches = brt::detail::cover_native(placed, facts, margin);
        record("granule_mode=", int(g.state), " recommended=", g.recommended, " granule=", g.granule,
               " native_matches=", matches, " margin=", matches ? margin : -1,
               " lending=", placed.facts.lends, " kv_reserve=", placed.rank_cfg.kv_reserve);
        // Compute a lower bound from the known slabs only. No covered rank, no
        // completeness or growth guarantee for serving.
        brt::card_spans::Layout l;
        const bool batch = brt::detail::cover_batch(placed, l);
        const bool supplemental = quoted && brt::detail::cover_supplemental(*quoted, l);
        brt::card_spans::Span seen;
        const auto unit = g.granule;
        bool sized = matches && batch && supplemental &&
            (!unit || (unit >= 2 * rad::kMiB && 64 * rad::kMiB % unit == 0)) &&
            brt::detail::extra_product(l.weights, {placed.rank_cfg.vram_weights_mib, rad::kMiB}) &&
            brt::detail::extra_product(l.kv, {placed.rank_cfg.vram_kv_mib, rad::kMiB});
        const auto arena = rad::arena_plan_bytes(p.program, nullptr, nullptr);
        for (Bytes n : {l.weights, l.kv, arena, l.batch, l.mm, l.pix, l.crd, l.cu, l.tier_stage,
                        l.tier_index, l.weight_tables, l.route_rows, l.step_slots, l.eog})
            sized = sized && n >= 0 && brt::card_spans::detail::add_dispatch(seen, n, unit);
        record("batch_valid=", batch, " slabs_valid=", supplemental, " named_room=", sized ? seen.room : -1,
               " planning_free=", placed.facts.free, " growth_covered=0");
        const auto trial = sized ? brt::detail::cover_replan(placed.facts.free, margin,
            seen.room, l.weights, unit) : std::nullopt;
        record("room_deficit=", trial ? trial->shortfall : 0, " weights_ceiling_mib=",
               trial ? trial->max_weights_mib : 0, " minimum_free=", trial ? trial->minimum_free : 0);
        live.emplace("sink", engine.owner());
        require(live->pins.engine > 0 && live->pinned.calls > 0, "no declaration pins observed");
        if (owner.reload) {
            const auto& start = *owner.reload->baseline;
            require(live->pinned.calls > start.pinned.calls && live->pins.allowance == start.pins.allowance &&
                    live->device.calls >= start.device.calls && live->host.calls >= start.host.calls &&
                    live->mapped.calls >= start.mapped.calls, "unexpected pre-pool allocation history");
        }
        assembly(routed, base, placed, final, file, snap, *live, owner.recommended);
        // Only this engine and main file are live. No Fleet, second
        // loader, sidecar or fill. Re-establish exclusivity on every load.
        const auto& cfg = p.effective;
        require(cfg.weight_sidecar.empty() && cfg.draft_model.empty() && !cfg.copyless_residents &&
                file.is_open() && cfg.model == file.path(), "cannot establish isolated main container");
        require(owner.main_checks == 1 && file.check_main(static_cast<brt::CardPlacementSink*>(this),
                brt::CardPlacementSink::check_main), "main file identity changed at placement");
        const auto inv = brt::card_loader::observe_inventory(placed, file, inventory_workspace);
        record("inventory=", int(inv.state), " handle=", inv.handle, " weights=", inv.weights,
               " aliases=", inv.aliases, " absent=", inv.absent, " missing=", inv.missing,
               " bad_source=", inv.bad_source, " store_units=", inv.store_units,
               " first_missing=", inv.first_missing, " first_unknown=", inv.first_unidentified,
               " bad_operand=", inv.bad_operand, " bad_kernel=", inv.bad_kernel,
               " unknown_family=", inv.unknown_family, " used=", inv.used, " unbucketed=", inv.unbucketed);
        unsigned path_index = 0;
        for (const auto& item : inv.by_path) {
            const auto& f = item.families;
            record("path_index=", path_index++, " weights=", item.weights, " direct=", item.direct,
                   " widen=", item.widen, " narrow=", item.narrow, " pad=", item.pad,
                   " conflict=", item.conflicting, " relayout=", item.relayout, " resolved=", item.resolved,
                   " unidentified=", item.unidentified, " private_dtype=", item.private_dtype,
                   " selection=", item.bad_selection, " unknown=", f[0], " gemm=", f[1],
                   " moe=", f[2], " vocab=", f[3], " norm=", f[4], " conv=", f[5],
                   " iqr_gemm=", f[6], " iqr_moe=", f[7], " iqr_vocab=", f[8]);
        }
        unsigned gate = 0;
        const bool small = owner.recommended == "qwen4-35b-1card-16g";
        const bool mapped = small || prefix_profile(owner.recommended);
        const auto walk = brt::card_loader::observe_walk(placed, file, true, std::nullopt,
            routed || !owner.recommended.empty(), &gate, mapped);
        const auto wh = walk.weight;
        // Count every selected host band, including repeated hints. Keep
        // reader selection distinct from validation of the underlying file.
        std::size_t fetchers = 0, recognized = 0, rejected_fetchers = 0;
        for (const auto& op : p.program.ops) {
            if (!brt::card_loader::walk_detail::ngram_reader(op)) continue;
            for (const auto& band : op.bands) {
                const auto& host = band.dom[RAD_DOMAIN_HOST];
                if (!host || !host.row->info || !host.row->fetches_rows) continue;
                ++fetchers;
                recognized += brt::card_loader::walk_detail::mapped_avx(op, host);
                if (wh && std::find(op.weights.begin(), op.weights.end(), wh) != op.weights.end())
                    ++rejected_fetchers;
            }
        }
        record("disk_site=", static_cast<unsigned>(walk.disk_site),
               " windows_avx=", int(walk.ngram && walk.ngram->windows_avx),
               " fetchers=", fetchers, " recognized=", recognized, " rejected_fetchers=", rejected_fetchers);
        const auto* rejected = wh && wh < p.program.weights.size() ? &p.program.weights[wh] : nullptr;
        record("loader_gate=", gate, " rejected=", wh, " identity=", rejected && rejected->identity,
               " tag=", rejected && !rejected->layout_tag.empty(), " planes=", rejected ? rejected->n_sel : -1,
               " dtype=", rejected ? int(rejected->decl.dtype) : -1,
               " stored_dtype=", rejected ? int(rejected->stored_dtype) : -1,
               " stored_rank=", rejected ? int(rejected->stored_rank) : -1,
               " bytes=", rejected ? rejected->stored_bytes : -1,
               " op=", rejected ? rejected->lay_op : -1, " operand=", rejected ? rejected->lay_operand : -1);
        require(!walk.plan, "unexpected loader authorization without scratch coverage");
        const auto& t = walk.totals;
        record("walk_status=", int(walk.status), " weight=", walk.weight, " runs=", t.runs,
               " stages=", t.stages, " stored=", t.stored, " sweep=", t.total,
               " bounce=", t.bounce, " tracking=", t.tracking, " cold_plan=0");
        record("tower_checked=", bool(walk.tower), " tower_bytes=", walk.tower ? walk.tower->allocation : -1,
               " tower_pins=", walk.tower ? walk.tower->pins : -1,
               " store_checked=", bool(walk.store), " store_bytes=", walk.store ? walk.store->allocation : -1,
               " relay_peak=", walk.store ? walk.store->relay_fill_bound : -1,
               " store_reads=", walk.store ? walk.store->reads.size() : 0);
        record("ngram_state=", int(walk.ngram_state()), " views=", walk.ngram ? walk.ngram->views.size() : 0,
               " mapped_bytes=", walk.ngram ? walk.ngram->mapped : -1,
               " page_cover=", walk.ngram ? walk.ngram->page_cover : -1,
               " warm_buffers=", walk.ngram ? walk.ngram->warm_buffers : -1);
        observed = true;
        if (!owner.load) return RAD_E_UNSUPPORTED;
        if (mapped) {
            const auto& rank = placed.rank_cfg;
            require(!routed && !split_evidence && owner.reply && cfg.ngram_resolved == rad::TablePlacement::Disk &&
                    !cfg.ngram_warm && walk.ngram && walk.ngram->views.size() == 2 &&
                    walk.ngram->mapped == 20480458754LL && walk.ngram->page_cover == 20480462848LL &&
                    !walk.ngram->warm_buffers && walk.ngram->windows_avx && fetchers && recognized == fetchers &&
                    !rejected_fetchers && walk.disk_site == brt::card_loader::DiskSite::None &&
                    !walk.store && !p.plan.ram_bytes && !placed.relay_scratch && !cfg.weights_file_relayout &&
                    !cfg.weights_disk_tier && !cfg.expert_ram_mib && !placed.fit.store_dropped &&
                    bool(walk.tower) == small && t.device_experts > 0 && (t.pinned_experts > 0) == small &&
                    rank.host_pool_mib == (small ? 8960 : 0) &&
                    sum({t.pinned_experts, t.host_spares}) <= product(rank.host_pool_mib, rad::kMiB) &&
                    t.host_pool <= product(rank.host_pool_total_mib(), rad::kMiB) &&
                    cfg.checkpoint_slots == (small ? 4 : 32) && base.slot > 0 &&
                    rank.prefix_cache_mib == cfg.prefix_cache_mib && rank.max_ctx == cfg.max_ctx &&
                    rank.max_seqs == cfg.max_seqs &&
                    p.plan.strategy == (small ? rad::Strategy::ExpertTiered : rad::Strategy::AllVram),
                    "Qwen4 reader, checkpoints or resident placement changed");
            record("resident_device=", t.device_experts, " resident_host=", t.pinned_experts,
                   " empty_host=", t.host_spares, " host_used=", t.host_pool);
        }
        require(!routed && !split_evidence && sized && (small || p.plan.strategy != rad::Strategy::ExpertTiered) && quoted &&
                declared_tables && declared_tables->valid() &&
                (!owner.recommended.empty() || !quoted->pins.weight_tables) && sum({seen.room, margin}) <= placed.facts.free &&
                inv.state == brt::card_loader::InventoryState::Counted && !inv.missing && !inv.bad_source &&
                !inv.store_units && !inv.bad_kernel && !inv.unbucketed && !gate && !wh &&
                walk.status == brt::card_loader::WalkStatus::NeedRemainder && t.runs && t.stages &&
                !walk.store && (!walk.tower || (!owner.recommended.empty() &&
                walk.tower->pins == placed.tower_pins)) && walk.ngram && (mapped || walk.ngram->views.empty()),
                "dense load requires isolated dense geometry and room");
        // One allowance per isolated admission, held until after destruction.
        // No scratch completeness claim, producer credit or cache reuse.
        constexpr Bytes allowance = 48LL << 30;
        const auto peak = brt::card_loader::peak({8, 0, 1, allowance});
        require(peak && sum({t.total, t.stored, t.bounce, t.tracking}) <= allowance &&
                sum({t.scratch.spill, t.scratch.output, t.scratch.gather, t.bounce, t.tracking,
                     mapped ? walk.ngram->page_cover : 0}) <= allowance,
                "dense loader exceeds trial allowance");
        brt::Request request;
        request.what = "isolated dense weights";
        if (base.prefix) {
            // The trusted class S runner owns one named job with no outer
            // job and no process or aggregate commit cap. Check again here.
            const auto id = std::string(env("RED_SCHED_JOB"));
            const bool member = in_scheduler_job(id);
            const auto proof = brt::card_job::observe({identity.sample, owner.epoch});
            require(member && proof.innermost && proof.private_usage &&
                    proof.membership == brt::card_job::Membership::Inside &&
                    !(proof.innermost->flags & (JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_PROCESS_MEMORY)) &&
                    env("RED_TP1_CHAIN") == id, "missing isolated scheduler job proof");
            request.private_card_commit = owner.private_job = true;
        }
        auto& n = request.ranks.emplace_back(base.ordinary_and_bound);
        n.vram_committed = sum({seen.room, margin});
        n.vram_reserved = seen.raw_va;
        n.vram_pools = n.vram_committed;
        if (owner.park) {
            require(unit > 0 && !owner.private_job, "park requires VMM and ordinary job accounting");
            owner.park->budget = n.vram_committed;
            owner.park->reserved = n.vram_reserved;
        }
        n.pinned = sum({n.pinned, quoted->additional_pins, peak->new_pins()});
        n.pageable = sum({n.pageable, peak->new_pageable});
        hb::Policy policy;
        for (auto mib : {p.requested.host_headroom_mib, cfg.host_headroom_mib, placed.rank_cfg.host_headroom_mib})
            policy.floor = std::max(policy.floor, product(mib, rad::kMiB));
        owner.checkpoint_required = base.checkpoint.bytes > 0;
        owner.checkpoint_bound = n.checkpoint_pin_bound > 0;
        const bool fixed = !owner.recommended.empty() && base.checkpoint.kind == brt::CheckpointBoundKind::Exact &&
                           n.checkpoint_pin_bound == 0 && n.pinned >= base.checkpoint.bytes;
        require((fixed || n.checkpoint_pin_bound > 0) && n.card == bus && n.rank == 0, "invalid dense rank");
        auto probe = brt::make_native_card_probe(selected_device, selected_bdf);
        require(bool(probe), "missing live probe");
        const auto process = rad::device_pin_snapshot();
        brt::CardReadTrace trace;
        auto source = probe->bind(process, brt::PoolBacking::Unknown, trace);
        brt::LiveAdmission result;
        try {
            if (owner.reply) {
                auto opening = owner.session.open(request, source, owner.generation, policy);
                owner.ticket = opening.grant;
                result = std::move(opening.live);
                if (!result.admission.ok) owner.closed = true;
            } else result = owner.host.admit_live(owner.id, request, source, owner.generation, policy);
        } catch (...) {
            if (trace.restore_failed) native_failure("admit_restore", RAD_E_DEVICE, true);
            throw;
        }
        if (trace.restore_failed) native_failure("admit_restore", RAD_E_DEVICE, true);
        const auto& a = result.admission;
        if (a.ok) owner.grant = a.id;
        record("admitted=", a.ok, " grant_id=", owner.grant, " captured=", result.captured,
               " reason=", int(a.host), " vram=", n.vram_committed, " pins=", n.pinned,
               " pageable=", n.pageable, " checkpoint=", n.checkpoint_pin_bound, " floor=", policy.floor);
        if (owner.reload && a.ok) {
            require(result.ticket == brt::CaptureTicket{owner.id, owner.epoch} && !a.revalidated &&
                    a.id == owner.id && a.generation == owner.generation + 1 &&
                    owner.ticket == brt::CardSession::Grant{owner.id, a.id, a.generation},
                    "wrong reload capture or grant");
            record("capture_id=", result.ticket.id, " capture_epoch=", result.ticket.epoch,
                   " grant_generation=", a.generation, " session=", owner.ticket.session);
        }
        if (owner.reply && a.ok) {
            require(planned_store && p.drafter_snap && planned_store->requested == *p.drafter_snap &&
                    planned_store->snapped == snap && planned_store->slot == base.slot &&
                    (!owner.recommended.empty() || (!*p.drafter_snap && !snap)), "checkpoint geometry changed");
            owner.store.emplace(owner.host, owner.session, owner.ticket, base, p.probe, *planned_store);
            Access::bind_store(engine, *owner.store, owner.api);
        }
        require(result.captured && trace.samples.size() == 1 && trace.samples.front().hip.answered &&
                trace.samples.front().dxgi_before.answered && trace.samples.front().dxgi_after.answered &&
                a.ok && dense_load_granted(), "fresh dense reservation refused");
        return RAD_OK;
    }
};

// Never emit arbitrary engine diagnostics. Only name recognized refusal categories.
void diagnose(const rad::Engine& e, const std::string& errors, unsigned prior = 0) {
    const auto has = [&](const char* s) { return errors.find(s) != std::string::npos; };
    if (has("unspecified launch failure") || has("hipError 719"))
        throw Failure{"device fault, stop all card work and follow the owner reboot procedure"};
    if (has("host admission (")) throw Failure{"check host floor, process pins, store and commit limits"};
    if (has("job object")) throw Failure{"check scheduler job limit and process commit"};
    if (has("W3 placement: the fit changed")) throw Failure{"fit resized the probed shape, check other card users"};
    if (has("step batch staging: refused")) throw Failure{"staging refused, check Available and pin room"};
    if (has("W3 placement [settings-changed]")) throw Failure{"compare declared, probed and fitted geometry"};
    if (has("W3 placement [inconsistent]")) throw Failure{"check rank split, tower pins and final host trace"};
    if (has("W3 placement [invalid]")) throw Failure{"check real buffer plan, arena alignment and staging"};
    if (has("W3 placement [card-mismatch]")) throw Failure{"verify the planning BDF and discrete device capacity"};
    if (has("W3 placement [stale-reading]")) throw Failure{"check the final host reading and interval"};
    if (has("W3 placement [invalid-reading]")) throw Failure{"verify RAM, commit and the measured shared budget"};
    if (has("W3 placement [bound-unknown]")) throw Failure{"check slot probe and RAM ceiling inputs"};
    throw Failure{Access::before_sink(e, prior)};
}

// Evidence is written only after both joins. A missing sample, an ambiguous
// history or a cancellation cannot qualify a full stream drain.
void report_drain(const Access::Drain& q, const Access::Drain& j, int fence, bool unload_called, int unload) {
    using State = rad::server::Front::State;
    record("drain_stop=", q.locked, " id=", q.id, " state=", q.state, " stream=", q.stream,
           " prompt=", q.prompt, " computed=", q.computed, " output=", q.output, " cap=", q.cap,
           " arrivals=", q.arrivals, " running=", q.running, " waiting=", q.waiting, " ids=", q.ids,
           " loop=", q.loop, " serving=", q.serving, " engine_stop=", q.stopping, " closed=", q.closed,
           " front_stop=", q.front_stop, " requested=", q.requested,
           " front=", int(q.front.state), " uses=", q.front.uses, " leases=", q.front.leases,
           " waiters=", q.front.waiting, " in_flight=", q.in_flight);
    record("drain_terminal=", j.history, " id=", j.id, " state=", j.state, " prompt=", j.prompt,
           " computed=", j.computed, " output=", j.output, " cap=", j.cap, " finished=", j.finished,
           " cancelled=", j.cancelled, " failed=", j.failed);
    record("drain_join=", j.locked, " arrivals=", j.arrivals, " running=", j.running,
           " waiting=", j.waiting, " ids=", j.ids, " retained=", j.retained, " deferred=", j.deferred,
           " pending_free=", j.frees, " reap_pending=", j.reaps, " step_refs=", j.step_refs,
           " open_step=", j.open_step, " drafts=", j.drafts, " exports=", j.exports,
           " completed=", j.completed, " loop=", j.loop, " serving=", j.serving,
           " engine_stop=", j.stopping, " closed=", j.closed, " server_cleared=", j.server_cleared,
           " front_stop=", j.front_stop, " requested=", j.requested,
           " front=", int(j.front.state), " uses=", j.front.uses, " leases=", j.front.leases,
           " waiters=", j.front.waiting, " fence=", fence, " unload_called=", unload_called, " unload=", unload);
    if (!unload_called || unload != RAD_OK) return;  // preserve the original API or unload failure
    require(q.locked && q.front_stop && !q.requested && q.loop == RAD_OK && q.serving && !q.stopping && !q.closed &&
            q.front.state == State::Open && q.front.uses == 1 && q.front.leases == 1 &&
            !q.front.waiting && q.in_flight == 1 && q.arrivals == 1 && q.id &&
            q.state == int(rad::ReqState::Running) && q.stream && q.prompt > 0 &&
            q.computed >= q.prompt && q.output > 0 && q.output < q.cap, "missing live stream at Q");
    require(j.locked && j.front_stop && j.requested && j.loop == RAD_OK && !j.serving && j.stopping &&
            !j.closed && j.server_cleared &&
            j.front.state == State::Cold && j.front.uses == 1 && !j.front.leases && !j.front.waiting &&
            j.arrivals == 1 && !j.running && !j.waiting && !j.ids && !j.retained && !j.deferred &&
            !j.frees && !j.reaps && !j.step_refs && !j.open_step && !j.drafts && !j.exports &&
            !j.completed && fence == RAD_OK, "incomplete drain settlement");
    require(j.history == 1 && j.id == q.id && j.state == int(rad::ReqState::Finished) &&
            j.prompt == q.prompt && j.cap == q.cap && j.output == q.cap &&
            j.finished == 1 && !j.cancelled && !j.failed, "missing full scheduler completion");
}

// The one pending piece of device-ordinary stays in the grant throughout
// the round trip. Never count a parked page as realized, spend the margin,
// or treat a decommit as credit for a new allocation.
void park_budget(const Provisional& owner, const char* stage) {
    owner.check();
    const auto& p = *owner.park;
    const auto v = owner.host.view();
    require(v && v->reservations.size() == 1 && v->reservations.front().lines.size() == 1,
            "missing park reservation");
    const auto& r = v->reservations.front();
    const auto& l = r.lines.front();
    constexpr auto physical = static_cast<std::size_t>(brt::Kind::VramCommitted);
    constexpr auto va = static_cast<std::size_t>(brt::Kind::VramReserved);
    const Bytes pending = p.posted ? 0 : p.chunk.bytes;
    const auto receipt = std::find_if(l.receipts.begin(), l.receipts.end(),
                                     [](const auto& x) { return x.event == "park-arena"; });
    require(r.id == owner.ticket.id && r.session == owner.ticket.session &&
            r.generation == owner.ticket.generation && r.state == brt::ResState::Held &&
            !l.rank && l.card == bus && !l.lent[physical] && !l.unbacked[physical] &&
            (receipt != l.receipts.end()) == p.posted &&
            (!p.posted || (receipt->kind == brt::Kind::VramCommitted && receipt->bytes == p.chunk.bytes)) &&
            l.held == v->totals.held && l.held[va] == p.reserved && p.reserved >= p.chunk.bytes &&
            l.held[physical] >= pending && l.realized[physical] == p.loaded - pending &&
            sum({l.held[physical], l.realized[physical]}) == p.budget &&
            !failed_native.load() && !brt::attempt_monitor::failed(), "park charge or identity changed");
    if (stage)
        record("park_budget=", stage, " session=", r.session, " reservation=", r.id,
               " grant_generation=", r.generation, " generation=", v->generation, " epoch=", v->epoch,
               " held=", l.held[physical], " realized=", l.realized[physical], " reserved=", l.held[va],
               " pending=", pending, " admitted=", p.budget, " posted_total=", owner.posted());
}

void exercise_park(rad::Engine& engine, Provisional& owner) {
    using State = rad::server::Front::State;
    using namespace std::chrono_literals;
    auto& p = *owner.park;
    auto& front = *owner.front;
    const auto& name = engine.config().served_model_name;
    const int id = engine.owner();
    const auto bytes = p.chunk.bytes;
    auto activity = [&](State state, int leases, unsigned uses) {
        const auto a = front.activity(name);
        return !front.stopping() && front.port() == owner.port && a.state == state &&
               a.leases == leases && !a.waiting && a.uses == uses;
    };
    const auto pins = rad::device_pin_counters();
    const auto tracked = rad::dev_owner_bytes(id, 0);
    require(pins.active && !pins.lib && pins.engine > 0 && tracked >= bytes && tracked <= p.budget,
            "missing live park backing");
    auto mapped = [&] {
        Bytes device = 0, host = 0;
        rad::dev_page_stats(id, &device, &host);
        const auto now = rad::device_pin_counters();
        require(!host && now.active && !now.lib && now.engine == pins.engine && now.allowance == pins.allowance &&
                rad::dev_owner_bytes(id, 0) == tracked && rad::rad_dev_vmem_committed() == p.elastic,
                "park changed pins, allocation ownership or elastic backing");
        return device;
    };
    floor_check();
    park_budget(owner, "before");
    const Bytes initial = mapped();
    require(initial >= bytes && initial <= p.budget && activity(State::Open, 0, 0) &&
            Access::park_state(engine, false) && !Access::service(engine).arrivals &&
            p.chunk.matches(id, false) && rad::dev_page_out_bytes(id).empty(),
            "park requires an idle, fully mapped Qwen engine");

    // Keep one real routing lease across Engine::park's detach. The observer
    // must release it even on timeout or exception. Never write a pipe while
    // holding the lease. Only the controller calls the engine transitions.
    std::shared_ptr<void> lease;
    require(front.partner(name, &lease) && lease && activity(State::Open, 1, 1), "missing park lease");
    rad::PageOut request;
    request.want.emplace(0, 1);  // first eligible chunk only, never an empty (all) request
    request.host_budget = 0;     // dir stays empty
    rad::PageResult got{};
    std::string why;
    bool blocked = false;
    const auto limit = std::chrono::steady_clock::now() + 2s;
    rad::server::Front::Activity closing;
    std::chrono::milliseconds held_for{0};
    std::jthread reader([&, held = std::move(lease)]() mutable {
        try {
            while (std::chrono::steady_clock::now() < limit && activity(State::Open, 1, 1))
                std::this_thread::sleep_for(1ms);
            if (activity(State::Closing, 1, 1) && Access::park_state(engine, false)) {
                const auto start = std::chrono::steady_clock::now();
                std::this_thread::sleep_for(25ms);
                park_budget(owner, nullptr);
                closing = front.activity(name);
                held_for = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - start);
                blocked = held && held_for >= 25ms && closing.state == State::Closing &&
                          closing.leases == 1 && !closing.waiting && closing.uses == 1 &&
                          Access::park_state(engine, false) && rad::dev_page_out_bytes(id).empty() &&
                          mapped() == initial && std::chrono::steady_clock::now() < limit;
            }
        } catch (...) { blocked = false; }
        held.reset();
    });
    const int rc = engine.park(5000, request, &got, &why);
    reader.join();
    record("park_wait=", blocked, " front=", int(closing.state), " leases=", closing.leases,
           " uses=", closing.uses, " held_ms=", held_for.count(), " rc=", rc);
    require(rc == RAD_OK && Access::park_state(engine, true), "engine did not park cleanly");
    const auto out = rad::dev_page_out_bytes(id);
    const Bytes remaining = mapped();
    const bool detached = activity(State::Cold, 0, 1);
    const bool exact = got.freed.size() == 1 && got.freed.contains(0) && got.freed.at(0) == bytes &&
                       out == got.freed && initial - remaining == bytes && p.chunk.matches(id, true) &&
                       got.dropped == bytes && !got.host && !got.disk && !got.file && !got.reused;
    park_budget(owner, "parked");
    record("park_detached=", detached, " owner=", id, " offset=", p.chunk.offset,
           " tracked=", tracked, " native_pins=", pins.engine, " elastic=", p.elastic,
           " mapped_before=", initial, " mapped_parked=", remaining,
           " freed_device=", got.freed.contains(0) ? got.freed.at(0) : -1, " dropped=", got.dropped,
           " host=", got.host, " disk=", got.disk, " file=", got.file, " reused=", got.reused);
    require(exact, "park did not discard exactly the reserved arena chunk");
    floor_check();
    const int restored = engine.unpark(&why);
    if (restored != RAD_OK) record("park_unpark_error=", restored);
    require(restored == RAD_OK && Access::park_state(engine, false) && activity(State::Open, 0, 1) &&
            !failed_native.load() && !brt::attempt_monitor::failed(), "engine did not unpark cleanly");
    const Bytes back = mapped();
    require(back == initial && rad::dev_page_out_bytes(id).empty() && p.chunk.matches(id, false) &&
            !Access::service(engine).arrivals, "park mapping or route did not return");
    require(owner.session.realize(owner.ticket, brt::Kind::VramCommitted, bytes, "park-arena"),
            "restored arena receipt refused");
    p.posted = true;
    park_budget(owner, "restored");
    require(blocked && detached && !front.peek(name, "/v1/models").empty(),
            "park did not wait on the lease or restore service");
    record("park_restored=", bytes, " mapped=", back, " rc=", restored, " port=", front.port());
}

void confirm_park_service(rad::Engine& engine, Provisional& owner) {
    const auto a = owner.front->activity(engine.config().served_model_name);
    const auto s = Access::service(engine);
    park_budget(owner, "switch");
    record("park_service_uses=", a.uses, " leases=", a.leases, " arrivals=", s.arrivals,
           " finished=", s.finished, " failed=", s.failed, " cancelled=", s.cancelled, " decoded=", s.decoded);
    require(owner.park->posted && Access::park_state(engine, false) &&
            !owner.front->stopping() && owner.front->port() == owner.port &&
            a.state == rad::server::Front::State::Open && a.uses > 1 && !a.leases && !a.waiting &&
            s.finished > 0 && s.arrivals == static_cast<std::uint64_t>(s.finished) &&
            !s.failed && !s.cancelled && s.decoded > 0, "missing successful post-park decode before switch");
}

// The scheduler owns the port. Only an explicit N after readiness can
// advance a switch. Disconnect or parent exit drains without advancing.
void serve_local(rad::Engine& engine, Provisional& owner) {
    auto input = GetStdHandle(STD_INPUT_HANDLE);
    require(GetFileType(input) == FILE_TYPE_PIPE && owner.front, "missing API control pipe");
    const bool switching = owner.reload && owner.reload->switching;
    const char command = switching && !owner.prior ? 'N' : 'Q';
    auto& front = *owner.front;
    engine.set_front(&front, {});
    std::atomic<bool> ended{false};
    int result = RAD_E_STATE;
    bool ready = false, signalled = false;
    std::exception_ptr park_failure;
    Access::Drain at_stop;
    std::jthread controller([&](std::stop_token stop) {
        bool single_q = false;
        while (!stop.stop_requested() && !ended.load()) {
            DWORD count = 0;
            if (!PeekNamedPipe(input, nullptr, 0, nullptr, &count, nullptr)) break;
            if (count) {
                char c = 0;
                DWORD read = 0;
                signalled = (!switching || (ready && count == 1)) &&
                            ReadFile(input, &c, 1, &read, nullptr) && read == 1 && c == command;
                if (signalled && owner.park) {
                    try { confirm_park_service(engine, owner); }
                    catch (...) { signalled = false; park_failure = std::current_exception(); }
                }
                single_q = signalled && ready && count == 1 && c == 'Q';
#if defined(BRL_BRT_CARD_CLI)
                signalled = single_q;
#endif
                break;
            }
            if (!ready && front.port() == owner.port && Access::serving(engine)) {
                if (owner.park) {
                    try {
                        exercise_park(engine, owner);
                        require(!stop.stop_requested() && !ended.load() &&
                                PeekNamedPipe(input, nullptr, 0, nullptr, &count, nullptr) && !count,
                                "missing or premature control during park");
                    } catch (...) { park_failure = std::current_exception(); break; }
                }
                try { record("api_ready=1 port=", owner.port); ready = true; }
                catch (...) { break; }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        front.begin_stop();
        // Sample once after publishing Front stop, before requesting engine detach.
        if (owner.drain && single_q) at_stop = Access::observe_drain(engine, front, false);
        engine.request_stop();
        // stop() before the HTTP accept loop starts is a no-op.
        while (!ended.load() && front.port() != owner.port)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        front.stop();
    });
    std::jthread listener([&] {
        result = front.run();
        ended.store(true);
    });
    const int rc = engine.serve(nullptr);
    controller.request_stop();
    controller.join();
    listener.join();
    record("api_status=", rc, " transport=", result, " sent=", signalled,
           " drained=", engine.producers_stopped());
    const bool api_ok = ready && signalled && rc == RAD_OK && result == RAD_OK && engine.producers_stopped() &&
                        (!switching || (front.stopping() && !front.port() && !Access::serving(engine) &&
                                        engine.memory_fence_status() == RAD_OK));
    const int fence = owner.drain ? engine.memory_fence_status() : RAD_OK;
    const int unload = api_ok ? engine.prepare_unload() : RAD_E_STATE;
    if (owner.drain) {
        Access::Drain settled;
        if (api_ok && unload == RAD_OK) settled = Access::observe_drain(engine, front, true);
        report_drain(at_stop, settled, fence, api_ok, unload);
    }
    if (park_failure) std::rethrow_exception(park_failure);
    require(api_ok && unload == RAD_OK, "dense API readiness or drain failed");
}

void compare_replies(const Access::Replies& reference, const Access::Replies& replies) {
    for (std::size_t i = 0; i < reference.size(); ++i) {
        const auto& a = reference[i];
        const auto& b = replies[i];
        require(a.status == RAD_OK, "missing first reply");
        for (std::size_t j = 0; j < a.tokens.size(); ++j) {
            const auto& x = a.tokens[j];
            const auto& y = b.tokens[j];
            require(x.token == y.token && x.n_alt == y.n_alt &&
                    std::bit_cast<unsigned>(x.logprob) == std::bit_cast<unsigned>(y.logprob),
                    "reloaded token differs");
        }
        for (std::size_t j = 0; j < a.alts.size(); ++j) {
            const auto& x = a.alts[j];
            const auto& y = b.alts[j];
            require(x.id == y.id &&
                    std::bit_cast<unsigned>(x.logprob) == std::bit_cast<unsigned>(y.logprob),
                    "reloaded alternative differs");
        }
    }
}

void attempt(rad::Engine& engine, Provisional& owner, Identity& identity, bool routed) {
    using namespace counts;
    Sink sink(engine, owner, identity, routed);
    rad::LogErrors errors;
    if (identity.inspect_job) {
        require(routed, "expected a separate routed placement trial");
        sink.routed_weights_ceiling_mib = 8088;
    }
    const int status = Access::start(engine, sink);
    record("status=", status, " starts=", starts, " declarations=", declarations, " plans=", plans,
           " queue_pairs=", queue_pairs, " fits=", fits, " placements=", placements,
           " final_reads=", final_reads, " conversions=", conversions, " sink_calls=", sink.calls,
           " configure_calls=", configures, " backed_pools=", Access::backed_pools(engine),
           " load_calls=", loads, " loader_phase=", engine.load_progress().phase.load(),
           " loader_read=", engine.load_progress().read.load(), " loader_total=", engine.load_progress().total.load());
    owner.check();
    if (owner.load) {
        const auto& progress = engine.load_progress();
        if (!owner.recommended.empty() && status == RAD_OK)
            record("context_tables=", sink.quoted ? sink.quoted->pins.weight_tables : -1,
                   " declared_only=", bool(sink.declared_tables));
        Usage::Account device(RAD_MEM_DEVICE);
        const auto committed = rad::rad_dev_vmem_committed();
        record("loaded_device=", device.live, " vmem=", committed, " native_pins=", rad::device_pin_counters().engine,
               " errors=", !errors.text().empty());
        if (!sink.calls) diagnose(engine, errors.text(), owner.prior);
        const unsigned pass = owner.prior + 1;
        if (owner.reload) {
            reload_counters(pass, pass);
            require(sink.live && device.calls > sink.live->device.calls, "no fresh device allocation");
        }
        require(status == RAD_OK && sink.dense_load_granted() && starts == pass && declarations == pass &&
                plans == pass && placements == pass && configures == pass && loads == pass &&
                Access::backed_pools(engine) && (device.live > 0 || committed > 0) &&
                progress.phase.load() == rad::LoadProgress::kStarting && progress.total.load() > 0 &&
                progress.read.load() == progress.total.load() && errors.text().empty(),
                "dense load failed or incomplete");
        if (owner.reply) {
            require(owner.store && owner.store->prefix_ready(), "prefix arena or index not ready");
            const auto ck = Access::checkpoint(engine);
            record("checkpoint_live=", ck, " receipts=", owner.receipts());
            require(owner.checkpoint_required ? (owner.receipts() == 1 && ck > 0) : (!owner.receipts() && !ck), "checkpoint receipt missing");
            const auto pins = rad::device_pin_counters();
            Bytes ordinary = device.live;
            if (owner.park) {
                auto& p = *owner.park;
                p.chunk = Access::park_chunk(engine);
                p.elastic = committed;
                p.loaded = sum({ordinary, committed});
                require(p.chunk.bytes > 0 && p.chunk.bytes <= brt::card_spans::detail::kChunk &&
                        p.chunk.bytes < ordinary && p.elastic > 0 && p.loaded <= p.budget &&
                        p.chunk.matches(engine.owner(), false), "no bounded disposable arena mapping");
                ordinary -= p.chunk.bytes;  // this piece stays held until verified restoration
            }
            require(sink.live && pins.active && pins.lib == 0 &&
                    owner.backing.post(owner.session, owner.ticket, ordinary, committed, pins.engine,
                                       sink.live->pins.engine, ck, owner.private_job), "device or pin realization refused");
            owner.check();
            if (owner.private_job) record("ordinary_job=", device.live);
            record("posted=", owner.posted(), " ordinary=", ordinary, " virtual=", committed,
                   " extra_pins=", pins.engine - sink.live->pins.engine - ck);
            if (owner.api) {
                static rad::Scheduler::DraftTrace trace{};
                const auto trace_job = env("RED_TP1_TRACE_JOB");
                const auto trial_job = env("RED_TP1_ADAPT_JOB");
                const bool trace_draft = !trace_job.empty();
                const int ornith_depth = owner.recommended == "ornith-1.5-35b-1card" ? 2 :
                                         owner.recommended == "ornith-1.5-9b-1card" ? 3 : 0;
                const bool qwen_mtp = owner.recommended == "qwen4-35b-1card-mtp";
                if (qwen_mtp) require(Access::serial_mtp(engine, 2), "expected depth two serial MTP head");
                if (trace_draft) {
                    require(trace_job == env("RED_SCHED_JOB"), "incorrect trace job");
                    require(ornith_depth || prefix_profile(owner.recommended) ||
                            owner.recommended == "qwen4-35b-1card-16g" ||
                            owner.recommended == "inkling2-mini-iqr-v4-1card", "unexpected trace profile");
                    if (ornith_depth)
                        require(Access::serial_mtp(engine, ornith_depth), "wrong Ornith serial MTP head or depth");
                    Access::trace_draft(engine, trace);
                }
                if (!trial_job.empty())
                    require(trace_draft && trial_job == trace_job && Access::arm_trial(engine, owner.recommended),
                            "incorrect independent request trial");
                serve_local(engine, owner);
                require(sink.dense_load_granted() && errors.text().empty(), "dense API or reservation failed");
                if (!trial_job.empty()) record("trial_resets=", Access::resets(engine));
                if (trace_draft) {
                    if (ornith_depth) record("trace_mtp=1 depth=", ornith_depth);
                    if (qwen_mtp) record("trace_mtp=1 depth=2");
                    record("trace_claimed=", trace.claimed);
                    for (int i = 0; i < trace.kReplies; ++i) {
                        const auto& r = trace.replies[i];
                        record("trace_reply=", i, " arrival=", r.arrival, " prompt=", r.prompt, " count=", r.count,
                               " partial=", int(r.partial), " overflow=", int(r.overflow));
                        for (int j = 0; j < r.count; ++j) {
                            const auto& x = r.steps[j];
                            record("trace_index=", i, " step=", j, " offset=", x.offset, " emitted=", x.emitted,
                                   " context=", x.context, " matched=", x.matched, " cached=", x.cached,
                                   " restore=", x.restore, " prefill=", x.prefill_rows, " verify=", x.verify_rows,
                                   " batch=", x.batch_rows, " proposed=", x.proposed, " accepted=", x.accepted,
                                   " source=", x.source, " ahead=", x.ahead, " depth=", x.depth, " cap=", x.cap,
                                   " cycle_depth=", x.cycle_depth, " cycle_cap=", x.cycle_cap);
                        }
                    }
                }
                return;
            }
            owner.dense = std::make_unique<Access::Dense>();
            auto& dense = *owner.dense;
            dense.reload = owner.reload != nullptr;
            const int rc = Access::serve_dense(engine, dense);
            const auto& before = dense.cancel_live;
            const auto& after = dense.cancel_closed;
            record("cancelled=", dense.cancel_passed, " id=", before.id,
                   " prompt=", before.prompt_tokens, " cached=", before.cached_tokens,
                   " computed=", before.computed_tokens, " closed_computed=", after.computed_tokens,
                   " closed_state=", after.state, " output=", after.output_tokens);
            record("inference=", rc, " drained=", engine.producers_stopped());
            require(rc == RAD_OK && engine.producers_stopped() &&
                    (!owner.reload || engine.memory_fence_status() == RAD_OK) && engine.prepare_unload() == RAD_OK &&
                    (!owner.reload || dense.cancel_passed) && sink.dense_load_granted() && errors.text().empty(),
                    "dense request or fence failed");
            unsigned index = 0;
            for (const auto& response : dense.replies) {
                require(response.status == RAD_OK, "missing dense reply");
                for (const auto& token : response.tokens) {
                    require(token.n_alt == 5 && std::isfinite(token.logprob), "incomplete token evidence");
                    record("position=", index, " token=", token.token, " bits=", std::bit_cast<unsigned>(token.logprob));
                    for (int i = 0; i < 5; ++i) {
                        const auto& alt = response.alts[(index % 16) * 5 + i];
                        require(std::isfinite(alt.logprob), "invalid alternative");
                        record("choice=", index * 5 + i, " token=", alt.id, " bits=", std::bit_cast<unsigned>(alt.logprob));
                    }
                    ++index;
                }
            }
            if (owner.reload) {
                require(index == 48, "wrong dense reply count");
                auto& reference = owner.reload->reference;
                if (!owner.prior) reference = dense.replies;
                else compare_replies(reference, dense.replies);
            }
        }
        return;
    }
    require(Access::untouched(engine, false) && !configures && !loads,
            "attempt pointer retained or pool, loader or serving state reached");
    const Usage returned("returned", engine.owner());
    if (!sink.calls) diagnose(engine, errors.text());
    require(status == RAD_E_UNSUPPORTED && sink.calls == 1 && sink.observed && sink.live &&
            starts == 1 && declarations == 1 && plans == 1 && queue_pairs == 1 && fits == 1 &&
            placements == 1 && final_reads == 1 && conversions == 1 && returned.same(*sink.live),
            "expected one observed refusal, one pass and no allocation after sink");
    require(errors.text().empty(), "engine logged an error despite reaching the sink, stop for review");
}

void run(Provisional& owner, Identity& identity, const Launch& launch) {
    auto* reload = owner.reload;
    const unsigned pass = owner.prior + 1;
    const bool split = launch.arm == "routed-split16";
    const bool routed = split || launch.arm == "routed";
    const bool switching = reload && reload->switching;
    const char* config = switching && owner.prior ? launch.next : launch.config;
    if (switching || launch.arm == "tp1-api") {
        owner.recommended = local(config).stem().string();
        require(!owner.recommended.empty(), "missing recommended stem");
    }
    if (const char* job = std::getenv("RED_TP1_PARK_JOB")) {
        const std::string id(job);
        require(switching && !id.empty() && env("RED_SCHED_JOB") == id && in_scheduler_job(id) &&
                !std::getenv("RED_TP1_DRAIN_JOB") && !std::getenv("RED_TP1_TRACE_JOB") &&
                !std::getenv("RED_TP1_ADAPT_JOB") && !std::getenv("RED_TP1_CLI_JOB"),
                "incorrect TP1 park job or arm");
        if (!owner.prior) {
            require(owner.recommended == "qwen27-preview", "wrong first park profile");
            owner.park.emplace();
        }
    }
    if (const char* job = std::getenv("RED_TP1_DRAIN_JOB")) {
        require(*job && env("RED_SCHED_JOB") == job && !reload && launch.arm == "tp1-api" &&
                owner.recommended == "qwen27-preview" && env("RED_TP1_TRACE_JOB").empty() &&
                env("RED_TP1_ADAPT_JOB").empty(), "incorrect TP1 drain job, arm or profile");
        owner.drain = true;
    }
    owner.api = !owner.recommended.empty() || launch.arm == "dense-api";
    owner.reply = reload || owner.api || launch.arm == "dense-reply";
    owner.load = owner.reply || launch.arm == "dense-load";
    if (!owner.prior) {
        record("arm=", switching ? "tp1-switch" : reload ? "dense-reload" : !owner.recommended.empty() ? "tp1-api" :
               owner.api ? "dense-api" : owner.reply ? "dense-reply" : owner.load ? "dense-load" :
               split ? "routed-split16" : routed ? "routed" : "dense");
        record("link_timing=omitted native_monitor=1 separate_pipes=1");
    }
    if (switching) record("switch_begin=", pass, " profile=", owner.recommended, " mode=tp1-api");
    if (reload) record("reload_begin=", pass, " pid=", GetCurrentProcessId(),
                       " ready_before=", rad::dev_engine_ready.load(),
                       " stuck_ms=", rad::dev_stuck_exit_ms.load());
    owner.begin();
    floor_check();
    if (!owner.prior) {
        rad::os::set_log_sink(&rad::log_line_at);
        rad::os::process_init();
    }
    auto& plugins = rad::rad_tools_registry();
    require(!plugins.shared() && plugins.plugins().empty() && !plugins.n_instances(),
            "expected a fresh process plugin registry");
    std::optional<rad::LogErrors> outer_errors;
    if (reload) outer_errors.emplace();
    identity.inspect_job = split;
    std::exception_ptr failure;
    int engine_owner = 0;
    try {
        const char* model_key = switching ? (owner.prior ? "RED_TP1_MODEL_2" : "RED_TP1_MODEL_1") :
                                           "BRILLIANCE_MODEL_PATH";
        auto cfg = profile(config, routed, owner.recommended, model_key);
        const auto model = local(cfg.model);
        if (reload && (!owner.prior || switching))
            require(!reload->anchor && reload->anchor.emplace().acquire(model.native()),
                    "cannot protect input across reload");
        require(owner.file.acquire(model.native()), "cannot pin original input identity");
        if (!owner.prior)
            require(!brt::device_reached() && !rad::device_pin_counters().active && plugins.plugins().empty(),
                    "unexpected device or registry activity during profile parsing");
        else
            require(brt::device_reached() && rad::device_pin_counters().active &&
                    reload->anchor && reload->anchor->stable(), "reload lost backend or original file");
        if (reload) {
            reload_counters(owner.prior, owner.prior);
            require(outer_errors->text().empty() && !plugins.shared() && !plugins.n_instances() &&
                    plugins.plugins().empty(), "reload profile or registry error");
        }
        rad::log_set_level(rad::Log::Warn);  // no verbose device inventory before checking the mask
        const auto* backend = rad::device_backend_name();
        require(backend && std::strcmp(backend, "brt-hip") == 0 && brt::device_reached(),
                "dispatch must select native HIP on the default host");
        identity.read(owner);
        if (owner.api) {
            owner.port = scheduler_port();
            require((!launch.cli_port || owner.port == launch.cli_port) && cfg.host == "127.0.0.1",
                    "expected leased loopback address");
            if (switching) {
                if (!owner.prior) reload->port = owner.port;
                require(owner.port == reload->port, "switch scheduler port changed");
            }
            cfg.port = owner.port;
            if (owner.recommended.empty()) cfg.served_model_name = "qwen3.8-27b";
            rad::server::TransportOptions options;
            options.port = owner.port;
            options.host = cfg.host;
            options.cors = false;
            options.drain_completions = true;
            owner.front = std::make_unique<rad::server::Front>(options, 0);
            owner.front->add(cfg.served_model_name, {}, 30000, true, {}, false, cfg.max_ctx);
        }
        rad::Engine engine(std::move(cfg));
        engine_owner = engine.owner();
        const Usage before("before_start", engine_owner);
        before.empty();
        if (!owner.prior)
            require(!before.device.calls && !before.host.calls && !before.pinned.calls && !before.mapped.calls,
                    "unexpected dispatch allocations before start");
        else
            require(before.same(*reload->baseline), "dispatch changed between loads");
        if (reload) {
            require(engine_owner == static_cast<int>(pass) && !rad::engine_owner() &&
                    rad::vmems_of(engine_owner).empty(), "unexpected reload engine owner");
            reload->baseline = std::make_unique<Usage>(before);
            reload_counters(owner.prior, owner.prior);
        }
        attempt(engine, owner, identity, routed);
    } catch (...) {
        failure = std::current_exception();
    }  // the normal Engine destructor fences, destroys ranks and releases the plugin slot first

    if (switching) owner.front.reset();  // both API threads joined, Engine no longer borrows Front
    const bool failed_at_destruction = failed_native.load();
    const bool shared = plugins.shared();
    const bool registry_ready = !reload || (!shared && !plugins.plugins().empty() && !plugins.n_instances());
    std::optional<Usage> drained;
    std::exception_ptr cleanup_failure;
    if (engine_owner > 0) {
        try {
            drained.emplace("after_engine", engine_owner);
            drained->empty();
            owner.check();
        } catch (...) {
            cleanup_failure = std::current_exception();
        }
    }
    // Last close retires transport hooks before unloading DLLs. Release
    // the shared view before close takes the registry's exclusive lock.
    bool transport_ok = true;
    if (reload && registry_ready) {
        rad::transport::View live;
        transport_ok = live->generation > reload->transport_generation && live->traffic &&
                       rad::transport::fault_poll.load();
        reload->transport_generation = live->generation;
    }
    plugins.close();
    if (reload) {
        rad::transport::View closed;
        transport_ok = transport_ok && !closed->generation && !closed->traffic &&
                       closed->defaults.empty() && !closed->open_gates && !closed->abort_ref &&
                       !closed->counters && !closed->ranges && !closed->capture && !closed->dump &&
                       !rad::transport::fault_poll.load();
    }
    const bool reader_closed = owner.reader.complete();
    if (!reader_closed) (void)owner.file.refuse();
    const auto guard = owner.file.finish();
    require(!failed_at_destruction && !failed_native.load(), "native operation or teardown failed");
    require(guard.released, "main file guard release unconfirmed");
    if (!failure && !cleanup_failure) {
        require(reader_closed, "main mapping or descriptor cleanup unconfirmed");
        require(guard.intact && owner.main_checks == 2, "main file changed before teardown");
        record("file_checks=", owner.main_checks, " original_file=1 guard_closed=1 reader_closed=1");
    }
    const auto requests = brt::attempt_monitor::router_requests.load();
    const unsigned blocks = requests ? 1u : 0u;
    if (!failure && !cleanup_failure) {
        require((routed || !owner.recommended.empty() || !requests) && router_events[1] == requests && router_events[2] == requests &&
                router_events[3] == blocks && router_events[4] == blocks && router_events[5] == blocks &&
                router_events[6] == 0 && router_events[7] == blocks && router_events[8] == blocks &&
                router_events[9] == requests && router_events[10] == requests,
                "router monitor binding, counter lifetime or cleanup mismatch");
        record("router_requests=", requests, " router_blocks=", blocks,
               " router_bytes=", blocks * 262144u, " router_frees=", router_events[8].load(),
               " router_retired=", router_events[10].load());
    }
    require(!shared && !plugins.shared() && plugins.plugins().empty() && !plugins.n_instances(),
            "registry share, plugin or instance survived engine teardown");
    if (engine_owner > 0) {
        const Usage after("after_registry", engine_owner);
        after.empty();
        if (!failure && !cleanup_failure) {
            require(hip_ok(hipPeekAtLastError()), "HIP error after engine and plugin teardown");
            identity.read(owner);
            if (reload) {
                const auto& before = *reload->baseline;
                require(registry_ready && transport_ok && drained && after.same(*drained) &&
                        after.pins.allowance == before.pins.allowance &&
                        after.device.calls > before.device.calls && after.pinned.calls > before.pinned.calls &&
                        after.host.calls >= before.host.calls && after.mapped.calls >= before.mapped.calls &&
                        !rad::engine_owner() && !Access::active && outer_errors->text().empty(),
                        "reload allocation, callback or teardown error");
                for (int i = 1; i <= engine_owner; ++i)
                    require(!rad::dev_owner_bytes(i, 0) && rad::vmems_of(i).empty(), "retained engine backing");
                *reload->baseline = after;
            }
        }
    }
    if (cleanup_failure) std::rethrow_exception(cleanup_failure);
    require(!failed_native.load(), "native failure during final observation");
    floor_check();
    if (owner.grant) require(reader_closed && guard.intact, "dense reader cleanup unverified");
    if (owner.store && owner.store->prefix_pending()) {
        require(engine_owner > 0 && reader_closed && guard.intact && owner.receipts() == 2 &&
                owner.store->confirm_prefix_free(owner.ticket, {true, true}), "prefix release missing");
        record("prefix_released=1");
    }
    if (owner.backing.posted()) {
        require(owner.store && owner.store->freed() && owner.receipts() == (owner.checkpoint_required ? 2u : 0u) &&
                owner.backing.release(owner.session, owner.ticket, {true, true}),
                "missing backing release receipt");
        if (owner.park && owner.park->posted) {
            require(owner.session.unback(owner.ticket, brt::Kind::VramCommitted, owner.park->chunk.bytes,
                                         "park-arena-free"), "missing restored arena free receipt");
            owner.park->freed = true;
            record("park_arena_freed=", owner.park->chunk.bytes, " reservation=", owner.grant);
        }
        record("freed=", owner.freed(), " checkpoint_freed=", owner.receipts() == 2);
    }
    if (!owner.closed) owner.finish();
    if (owner.grant) record("retired=", owner.grant, " generation=", owner.host.view()->generation);
    const auto v = owner.host.view();
    record("engine_destroyed=", engine_owner > 0, " registry_empty=", plugins.plugins().empty(),
           " tracked_cleanup=", engine_owner > 0, " no_grant=", v->generation == owner.generation + 1 &&
           v->reservations.empty(), " reservations=", v->reservations.size(), " session_closed=", owner.closed);
    if (failure) std::rethrow_exception(failure);
    require(engine_owner > 0 && identity.sample == 3 * pass, "incomplete ownership or native observations");
    if (reload) {
        reload_counters(pass, pass);
        const unsigned expected_receipts = switching && !owner.checkpoint_required ? 0u : 2u;
        require(owner.closed && owner.grant == pass && owner.retired_receipts == expected_receipts && owner.store &&
                owner.store->freed() && !owner.session.accepting(owner.ticket) &&
                owner.backing.posted() && owner.backing.posted() == owner.backing.freed() &&
                (!owner.park || (owner.park->posted && owner.park->freed)) &&
                reload->anchor && reload->anchor->stable() && outer_errors->text().empty(), "reload cleanup incomplete");
        reload->generation = v->generation;
        reload->epoch = v->epoch;
        record("reload_end=", pass, " owner=", engine_owner, " closed_rows=", v->sessions.size(),
               " generation=", v->generation, " epoch=", v->epoch,
               " ready_after=", rad::dev_engine_ready.load(), " instances=", plugins.n_instances(),
               " open=", owner.host.open_sessions(),
               " abandoned=", owner.host.abandoned_sessions(), " ledger_empty=1");
    }
}

#if !defined(BRL_BRT_CARD_CLI)
// Discovery uses the same private status channel. The general list command
// can return an unknown attribute and continue before its caller can inspect it.
int discover_cards() {
    if (env("RED_SCHED_JOB").empty() || env("RED_SCHED_BUSES") != "3,6,9,32" ||
        !env("HIP_VISIBLE_DEVICES").empty() || !env("ROCR_VISIBLE_DEVICES").empty() ||
        !env("CUDA_VISIBLE_DEVICES").empty() || !env("GPU_DEVICE_ORDINAL").empty()) return 2;
    std::string why;
    if (!brt::process_bootstrap("brt_card_attempt", &why)) return 2;
    struct Shutdown { ~Shutdown() { brt::process_stop(); } } stop;
    brt::device_gate();
    int count = 0;
    if (!hip_ok(hipGetDeviceCount(&count)) || count < 4 || count > 5) return 1;
    record("count ", count);
    for (int i = 0; i < count; ++i) {
        int integrated = -1;
        char pci[64]{};
        if (!hip_ok(hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated, i)) ||
            !hip_ok(hipDeviceGetPCIBusId(pci, sizeof pci, i)) ||
            !std::memchr(pci, 0, sizeof pci) || !pci[0] ||
            std::strspn(pci, "0123456789abcdefABCDEF:.") != std::strlen(pci)) return 1;
        record("device ", i, " ", pci, " ", integrated);
    }
    return failed_native.load() ? 1 : 0;
}
#endif

template<class Gate>
bool checked_run(bool switching, bool reopening, Gate gate) {
    bool stopped = false;
    try {
        if (reopening) require(brt::card_stall::arm(), "reload watcher already active");
#if !defined(BRL_BRT_CARD_CLI)
        std::string why;
        require(brl::brt::process_bootstrap("brt_card_attempt", &why),
                "bootstrap refused, check default selector and process isolation");
#endif
        auto* host = brt::process_host();
        require(host != nullptr, "missing process host");
        const Launch launch = gate();
        Identity identity{launch.bdf};
        std::optional<Reload> reload;
        if (reopening) reload.emplace().switching = switching;
        const unsigned runs = reload ? 2u : 1u;
        try {
            for (unsigned prior = 0; prior < runs; ++prior) {
                if (prior) {
                    gate();
                    reload_counters(1, 1);
                    const Usage boundary("between_loads", 1);
                    boundary.empty();
                    require(reload->baseline && boundary.same(*reload->baseline),
                            "dispatch changed after first retirement");
                }
                if (switching) check_switch(launch);
                if (reload) require(brt::card_stall::can_start(), "reload watcher not clear");
                Provisional owner{*host};
                owner.reload = reload ? &*reload : nullptr;
                owner.prior = prior;
                run(owner, identity, launch);
                if (switching) {
                    reload->close_anchor(true);
                    record("switch_end=", prior + 1, " port=", owner.port,
                           " listener_closed=1 anchor_closed=1 receipts=", owner.retired_receipts,
                           " transport_generation=", reload->transport_generation);
                }
                if (prior + 1 < runs) continue;  // destroys the entire first owner before reopening
                if (reload) {
                    const Usage final_usage("after_retirement", 2);
                    final_usage.empty();
                    require(reload->baseline && final_usage.same(*reload->baseline),
                            "dispatch changed after second retirement");
                    if (!switching) reload->close_anchor(true);
                }
                brt::process_stop();
                stopped = true;
                require(!failed_native.load(), "native failure during process shutdown");
                owner.check(brt::State::Quiesced);
                if (reload) {
                    require(brt::card_stall::can_start(), "reload watcher not clear");
                    reload_counters(2, 2);
                    const auto& plugins = rad::rad_tools_registry();
                    require(brt::process_host() == host && !plugins.shared() && plugins.plugins().empty() &&
                            !plugins.n_instances(), "unexpected registry or host at quiesce");
                    if (switching)
                        record("switch_complete=2 samples=", identity.sample,
                               " different_files=1 port=", reload->port);
                    else
                        record("reload_complete=2 samples=", identity.sample,
                               " same_file=1 replies_equal=1 positions=96 choices=480");
                }
            }
        } catch (...) {
            if (reload) reload->close_anchor(false);
            throw;
        }
        record("quiesced_empty=1 open=", host->open_sessions(), " abandoned=", host->abandoned_sessions());
        return true;
    } catch (const Failure& f) {
        if (!stopped) brt::process_stop();
        record("refused: ", f.reason);
    } catch (...) {
        if (!stopped) brt::process_stop();
        record("refused: unexpected exception, verify inputs, plugin setup and teardown");
    }
    return false;
}

bool prepare_observations() {
    if (!isolate_output()) return false;
    brt::attempt_monitor::install(&native_failure);
    return true;
}
}  // namespace

#if defined(BRL_BRT_CARD_CLI)
bool brt_card_cli_init() { return prepare_observations(); }

int brt_card_cli_run(const std::string& path) {
    try {
        const bool ok = checked_run(false, false, [&] { return cli_gate(path); }) && !failed_native.load();
        record("RESULT brt-card-cli ", ok ? "pass" : "fail");
        return ok ? 0 : 1;
    } catch (...) {
        return 2;
    }
}
#else
int main(int argc, char** argv) {
    if (!prepare_observations()) return 2;
    // Keep the private, non-inheritable handle until process exit, including
    // static teardown and late native warnings from worker threads.
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--red-discover")
            return std::getenv("RED_TP1_PARK_JOB") ? 2 : discover_cards();
        const bool switching = switch_arm(argc, argv);
        const bool reopening = switching || (argc == 6 && std::string_view(argv[3]) == "dense-reload");
        const bool ok = checked_run(switching, reopening, [&] { return attempt_gate(argc, argv); }) &&
                        !failed_native.load();
        const auto arm = argc == 6 ? std::string_view(argv[3]) : std::string_view{};
        record("RESULT brt-card-attempt", switch_arm(argc, argv) ? "-tp1-switch " :
               arm == "tp1-api" ? "-tp1-api " : arm == "dense-api" ? "-dense-api " :
               arm == "dense-reload" ? "-dense-reload " : arm == "dense-reply" ? "-dense-reply " :
               arm == "dense-load" ? "-dense-load " : arm == "dense" ? "-dense " : arm == "routed" ? "-routed " :
               arm == "routed-split16" ? "-routed-split16 " : " ",
               ok ? "pass" : "fail");
        return ok ? 0 : 1;
    } catch (...) {
        return 2;  // missing evidence or output failure
    }
}
#endif
