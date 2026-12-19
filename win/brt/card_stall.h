/* Private dense reload test, static Windows host only. Arm once before bootstrap.
 * Require can_start() between fully torn down sessions and before reporting success.
 * No reset, HIP calls, plugin exports or changes to the ordinary stall policy. */
#pragma once

#include "../device/stall_watch.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <utility>

namespace brl::brt::card_stall {

[[nodiscard]] bool arm();
[[nodiscard]] bool can_start();

namespace detail {

/* Under stall::mu. A verdict survives progress, wait_end and delayed dispatch. */
class Reload {
    rad::HipStallWatch& watch_;
    bool watcher_started_ = false;
    bool armed_ = false;
    bool stalled_ = false;
public:
    explicit Reload(rad::HipStallWatch& watch) : watch_(watch) {}
    // Even an event wait with no live streams can have dispatched an unprotected kick.
    void watcher_started() { watcher_started_ = true; }
    bool arm(std::uint64_t streams_created) {
        if (armed_ || streams_created || watcher_started_) return false;
        armed_ = true;
        return true;
    }
    rad::HipStallWatch::Verdict check(std::int64_t now) {
        const auto v = watch_.check(now);
        if (v.report && armed_) stalled_ = true;
        return v;
    }
    bool armed() const { return armed_; }
    bool can_start() const { return armed_ && !stalled_ && !watch_.waiting(); }
};

/* Only the live map node has borrowers. Under the map mutex, retirement shuts
 * admission, then drops that mutex while waiting for this stream alone. */
struct KickUsers {
    std::size_t count = 0;
    bool retiring = false;

    void drain(std::unique_lock<std::mutex>& lock, std::condition_variable& idle) {
        retiring = true;
        idle.wait(lock, [&] { return count == 0; });
    }
};

/* A snapshot is only a candidate. Revalidate the creation number and pin just
 * this node until the end of one loop iteration, including every early exit. */
class KickUse {
    std::mutex& mu_;
    std::condition_variable& idle_;
    KickUsers* users_ = nullptr;
    bool allowed_;
public:
    template<class Map>
    KickUse(bool armed, std::mutex& mu, std::condition_variable& idle, Map& live,
            typename Map::key_type stream, std::uint64_t seq)
        : mu_(mu), idle_(idle), allowed_(!armed) {
        if (!armed) return;
        std::lock_guard<std::mutex> lock(mu_);
        const auto it = live.find(stream);
        if (it == live.end() || it->second.seq != seq || it->second.users.retiring) return;
        users_ = &it->second.users;
        ++users_->count;
        allowed_ = true;
    }
    KickUse(const KickUse&) = delete;
    KickUse& operator=(const KickUse&) = delete;
    explicit operator bool() const { return allowed_; }
    ~KickUse() {
        if (!users_) return;
        std::lock_guard<std::mutex> lock(mu_);
        if (--users_->count == 0 && users_->retiring) idle_.notify_all();
    }
};

/* Owns the stall watcher thread and the asynchronous kick worker thread.
 *
 * - Both start_watcher() and dispatch_kick() run shutdown-hook registration
 *   outside mu_ so lock order never nests with the process-stop registry or
 *   the CRT atexit lock.
 * - RegisterStatus::Stopped permanently marks the controller stopped and
 *   rejects new starts; RegisterStatus::Failed refuses to spawn a thread so
 *   no joinable thread can survive into process teardown.
 * - Concurrent kick requests coalesce onto one owned kick worker; finished
 *   kick threads are reaped outside mu_ before launching a new one.
 * - stop() is idempotent and concurrent-safe: it marks stopped_, wakes the
 *   watcher, waits for in-flight registration/launch handshakes to settle,
 *   and joins both threads strictly outside mu_. No thread is ever detached. */
class WorkerController {
public:
    enum class RegisterStatus : std::uint8_t {
        Ok = 0,
        Stopped,
        Failed,
    };

    using RegisterFn = RegisterStatus(*)(void*);
    using TickFn     = void(*)(void*, int tick);
    using KickFn     = void(*)(void*);

    explicit WorkerController(std::chrono::milliseconds tick_interval = std::chrono::seconds(1))
        : tick_interval_(tick_interval) {}

    WorkerController(const WorkerController&) = delete;
    WorkerController& operator=(const WorkerController&) = delete;
    ~WorkerController() { stop(); }

    bool stopped() const noexcept { return stopped_atomic_.load(std::memory_order_acquire); }
    bool needs_watcher_start() const noexcept { return !fast_done_.load(std::memory_order_acquire); }
    bool kick_active() const {
        std::lock_guard<std::mutex> lk(mu_);
        return kick_running_ || kick_launching_;
    }

    bool start_watcher(RegisterFn reg_fn, void* reg_ctx, TickFn tick_fn, void* tick_ctx) {
        if (!tick_fn) return false;
        std::unique_lock<std::mutex> lk(mu_);
        if (stopped_ || watcher_started_ || watcher_starting_) return false;
        watcher_starting_ = true;
        starter_ = std::this_thread::get_id();
        struct ClearStarting {
            WorkerController* self;
            ~ClearStarting() {
                self->watcher_starting_ = false;
                self->starter_ = {};
                self->cv_.notify_all();
            }
        } clear{this};

        if (!ensure_hooks_locked(lk, reg_fn, reg_ctx)) return false;
        if (stopped_ || watcher_started_) return false;

        try {
            watcher_thread_ = std::thread([this, tick_fn, tick_ctx] {
                for (int tick = 1;; ++tick) {
                    {
                        std::unique_lock<std::mutex> wlk(mu_);
                        if (cv_.wait_for(wlk, tick_interval_, [this] { return stopped_; }))
                            return;
                    }
                    try {
                        tick_fn(tick_ctx, tick);
                    } catch (...) {
                    }
                }
            });
        } catch (...) {
            return false;
        }
        watcher_started_ = true;
        fast_done_.store(true, std::memory_order_release);
        return true;
    }

    bool dispatch_kick(RegisterFn reg_fn, void* reg_ctx, KickFn kick_fn, void* kick_ctx) {
        if (!kick_fn) return false;
        std::unique_lock<std::mutex> lk(mu_);
        if (stopped_) return false;
        if (kick_running_ || kick_launching_) {
            kick_pending_ = true;
            kick_pending_fn_ = kick_fn;
            kick_pending_ctx_ = kick_ctx;
            return true;
        }
        kick_launching_ = true;
        launcher_ = std::this_thread::get_id();
        struct ClearLaunching {
            WorkerController* self;
            ~ClearLaunching() {
                self->kick_launching_ = false;
                self->launcher_ = {};
                self->cv_.notify_all();
            }
        } clear{this};

        if (!ensure_hooks_locked(lk, reg_fn, reg_ctx)) {
            kick_pending_ = false;
            return false;
        }
        if (stopped_) {
            kick_pending_ = false;
            return false;
        }

        if (kick_thread_.joinable()) {
            std::thread prev = std::move(kick_thread_);
            lk.unlock();
            if (prev.get_id() != std::this_thread::get_id()) {
                try {
                    prev.join();
                } catch (...) {
                }
                lk.lock();
            } else {
                lk.lock();
                kick_thread_ = std::move(prev);
                kick_pending_ = false;
                return false;
            }
            if (stopped_) {
                kick_pending_ = false;
                return false;
            }
        }

        kick_running_ = true;
        try {
            kick_thread_ = std::thread([this, fn = kick_fn, ctx = kick_ctx]() mutable {
                for (;;) {
                    try {
                        if (fn) fn(ctx);
                    } catch (...) {
                    }
                    std::lock_guard<std::mutex> klk(mu_);
                    if (stopped_ || !kick_pending_) {
                        kick_pending_ = false;
                        kick_running_ = false;
                        cv_.notify_all();
                        return;
                    }
                    fn = kick_pending_fn_;
                    ctx = kick_pending_ctx_;
                    kick_pending_ = false;
                }
            });
        } catch (...) {
            kick_running_ = false;
            kick_pending_ = false;
            return false;
        }
        return true;
    }

    void stop() {
        std::unique_lock<std::mutex> lk(mu_);
        mark_stopped_locked();
        kick_pending_ = false;
        cv_.notify_all();

        const auto self_id = std::this_thread::get_id();
        if (joining_) {
            if (joiner_ == self_id) return;
            cv_.wait(lk, [this] { return !joining_; });
            return;
        }

        joining_ = true;
        joiner_ = self_id;
        struct ClearJoining {
            WorkerController* self;
            ~ClearJoining() {
                self->joining_ = false;
                self->joiner_ = {};
                self->cv_.notify_all();
            }
        } clear_join{this};

        cv_.wait(lk, [this, self_id] {
            return (!registering_ || registerer_ == self_id) &&
                   (!watcher_starting_ || starter_ == self_id) &&
                   (!kick_launching_ || launcher_ == self_id);
        });

        std::thread wt = std::move(watcher_thread_);
        std::thread kt = std::move(kick_thread_);
        lk.unlock();

        bool restore_wt = false;
        bool restore_kt = false;
        if (wt.joinable()) {
            if (wt.get_id() == self_id) restore_wt = true;
            else {
                try {
                    wt.join();
                } catch (...) {
                }
            }
        }
        if (kt.joinable()) {
            if (kt.get_id() == self_id) restore_kt = true;
            else {
                try {
                    kt.join();
                } catch (...) {
                }
            }
        }

        lk.lock();
        if (restore_wt) watcher_thread_ = std::move(wt);
        if (restore_kt) kick_thread_ = std::move(kt);
    }

private:
    void mark_stopped_locked() noexcept {
        stopped_ = true;
        stopped_atomic_.store(true, std::memory_order_release);
        fast_done_.store(true, std::memory_order_release);
    }

    bool ensure_hooks_locked(std::unique_lock<std::mutex>& lk, RegisterFn reg_fn, void* reg_ctx) {
        for (;;) {
            if (stopped_) return false;
            if (hooks_registered_) return true;
            if (!reg_fn) {
                hooks_registered_ = true;
                return true;
            }
            if (registering_) {
                cv_.wait(lk, [this] { return !registering_ || stopped_; });
                continue;
            }
            registering_ = true;
            registerer_ = std::this_thread::get_id();
            lk.unlock();
            RegisterStatus st = RegisterStatus::Failed;
            try {
                st = reg_fn(reg_ctx);
            } catch (...) {
                st = RegisterStatus::Failed;
            }
            lk.lock();
            registering_ = false;
            registerer_ = {};
            if (st == RegisterStatus::Ok) {
                hooks_registered_ = true;
            } else if (st == RegisterStatus::Stopped) {
                mark_stopped_locked();
            }
            cv_.notify_all();
            if (st != RegisterStatus::Ok) return false;
        }
    }

    const std::chrono::milliseconds tick_interval_;
    mutable std::mutex              mu_;
    std::condition_variable         cv_;
    std::atomic<bool>               stopped_atomic_{false};
    std::atomic<bool>               fast_done_{false};
    bool                            stopped_ = false;
    bool                            hooks_registered_ = false;
    bool                            registering_ = false;
    std::thread::id                 registerer_{};
    bool                            watcher_starting_ = false;
    std::thread::id                 starter_{};
    bool                            watcher_started_ = false;
    bool                            kick_launching_ = false;
    std::thread::id                 launcher_{};
    bool                            kick_running_ = false;
    bool                            kick_pending_ = false;
    KickFn                          kick_pending_fn_ = nullptr;
    void*                           kick_pending_ctx_ = nullptr;
    bool                            joining_ = false;
    std::thread::id                 joiner_{};
    std::thread                     watcher_thread_;
    std::thread                     kick_thread_;
};

}  // namespace detail
}  // namespace brl::brt::card_stall
