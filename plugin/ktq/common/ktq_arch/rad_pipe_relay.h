// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42 and contributors
//
// Shared pipeline-parallel stage parser, packed multi-tensor layout, and shm ring
// relay for out-of-tree KTQ architecture plugins (ABI 50).
//
// Derived from hugypufy/radiance (branch pp2xtp2, arch/common/rad_pipe_relay.h)
// with upstream attribution to @hugypufy and @CyberMonkey. Extended with
// start:end boundary parsing, packed Stage-0 drafter tap layout, bounded waits,
// and clean helper-thread shutdown.
#ifndef RAD_KTQ_PIPE_RELAY_H
#define RAD_KTQ_PIPE_RELAY_H

#include <rad_abi.h>
#include <rad_builder.h>
#include <rad_device.h>
#include <rad_runtime.h>

/* Brilliance: the shm ring is POSIX (flock, mmap of /dev/shm); on Windows the relay is off
 * (KTQ_ENABLE_PP2XTP2=0) and PipeRelay::open refuses, so none of these are needed there. */
#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <thread>

#if defined(__x86_64__) || defined(__i386__)
#define RAD_PIPE_PAUSE() __builtin_ia32_pause()
#else
#define RAD_PIPE_PAUSE() do {} while (0)
#endif

#ifndef KTQ_ENABLE_PP2XTP2
#define KTQ_ENABLE_PP2XTP2 1
#endif

namespace rad::ktq {

/* ------------------------------------------------------------------ env helpers */

inline bool pipe_opt_in_enabled() {
    const char* e = std::getenv("RADIANCE_KTQ_PP2XTP2");
    return e && e[0] == '1' && e[1] == '\0';
}

inline bool pipe_sync_mode() {
    const char* e = std::getenv("RADIANCE_PIPE_SYNC");
    return e && e[0] == '1' && e[1] == '\0';
}

inline bool pipe_debug() {
    const char* e = std::getenv("RADIANCE_PIPE_DEBUG");
    return e && e[0] == '1' && e[1] == '\0';
}

inline const char* pipe_shm_path() {
    const char* p = std::getenv("RADIANCE_PIPE_SHM");
    return (p && *p) ? p : "/dev/shm/radiance-pipe";
}

namespace detail {

inline bool parse_i64_span(const char* begin, const char* end, int64_t* out) {
    if (!begin || !end || begin >= end || !out) return false;
    bool neg = false;
    const char* p = begin;
    if (*p == '-') {
        neg = true;
        ++p;
        if (p >= end) return false;
    }
    uint64_t val = 0;
    const uint64_t limit = neg ? (uint64_t)INT64_MAX + 1ULL : (uint64_t)INT64_MAX;
    for (; p < end; ++p) {
        if (*p < '0' || *p > '9') return false;
        const uint64_t d = (uint64_t)(*p - '0');
        if (val > (limit - d) / 10ULL) return false;
        val = val * 10ULL + d;
    }
    if (neg) {
        *out = (val == (uint64_t)INT64_MAX + 1ULL) ? INT64_MIN : -(int64_t)val;
    } else {
        *out = (int64_t)val;
    }
    return true;
}

inline double pipe_ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

inline void pipe_say(RadCtx* c, const char* fmt, ...) {
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (c) {
        rad_step_fail(c, buf);
    } else {
        std::fprintf(stderr, "radiance: %s\n", buf);
    }
}

}  // namespace detail

/* ------------------------------------------------------------------ stage config */

struct PipeStageConfig {
    bool    active = false;
    int     stage = 0;
    int     stages = 1;
    int64_t layer_lo = 0;
    int64_t layer_hi = -1;
    bool    is_first = true;
    bool    is_last = true;
    bool    used_range_syntax = false;

    bool pipe_active() const { return active; }
    bool owns_layer(int64_t l) const {
        if (!active) return true;
        return l >= layer_lo && l < layer_hi;
    }
    bool is_first_stage() const { return !active || is_first; }
    bool is_last_stage() const { return !active || is_last; }
};

/* Parse RADIANCE_PIPE_STAGE value into `out` for a model with `n_layers` trunk layers.
 * - Null or empty `env_val` -> RAD_OK with `active = false`.
 * - `s/S`: requires S == 2, s in {0, 1}, n_layers >= 2. Returns RAD_E_UNSUPPORTED for valid
 *   multi-stage specs with S > 2, and RAD_E_INVAL for malformed strings or out-of-range values.
 * - `start:end`: requires 0 <= start < end <= n_layers, strict subset, and boundary alignment
 *   (start == 0 || end == n_layers). Rejects interior slices with RAD_E_UNSUPPORTED and sets
 *   `used_range_syntax = true`. */
inline int parse_pipe_stage(const char* env_val, int64_t n_layers, PipeStageConfig* out) {
    if (!out) return RAD_E_INVAL;
    *out = PipeStageConfig{};
    if (!env_val || !*env_val) {
        out->layer_lo = 0;
        out->layer_hi = n_layers > 0 ? n_layers : -1;
        return RAD_OK;
    }
    const char* slash = std::strchr(env_val, '/');
    const char* colon = std::strchr(env_val, ':');
    if (slash && !colon) {
        if (std::strchr(slash + 1, '/')) return RAD_E_INVAL;
        int64_t s = 0, total = 0;
        if (!detail::parse_i64_span(env_val, slash, &s) ||
            !detail::parse_i64_span(slash + 1, env_val + std::strlen(env_val), &total)) {
            return RAD_E_INVAL;
        }
        if (total <= 1 || s < 0 || s >= total) return RAD_E_INVAL;
        if (total > 2) return RAD_E_UNSUPPORTED;
        if (n_layers < 2) return RAD_E_INVAL;
        out->active = true;
        out->stage = (int)s;
        out->stages = 2;
        out->layer_lo = n_layers * s / 2;
        out->layer_hi = n_layers * (s + 1) / 2;
        out->is_first = (s == 0);
        out->is_last = (s == 1);
        out->used_range_syntax = false;
        return RAD_OK;
    }
    if (colon && !slash) {
        if (std::strchr(colon + 1, ':')) return RAD_E_INVAL;
        int64_t start = 0, end = 0;
        if (!detail::parse_i64_span(env_val, colon, &start) ||
            !detail::parse_i64_span(colon + 1, env_val + std::strlen(env_val), &end)) {
            return RAD_E_INVAL;
        }
        if (n_layers < 2 || start < 0 || end > n_layers || start >= end) return RAD_E_INVAL;
        if (start == 0 && end == n_layers) return RAD_E_INVAL;
        if (start != 0 && end != n_layers) return RAD_E_UNSUPPORTED;
        out->active = true;
        out->is_first = (start == 0);
        out->is_last = (end == n_layers);
        out->stage = out->is_first ? 0 : 1;
        out->stages = 2;
        out->layer_lo = start;
        out->layer_hi = end;
        out->used_range_syntax = true;
        return RAD_OK;
    }
    return RAD_E_INVAL;
}

inline int pipe_stage_from_env(int64_t n_layers, PipeStageConfig* out) {
    if (!out) return RAD_E_INVAL;
    const char* stage_env = std::getenv("RADIANCE_PIPE_STAGE");
    if (!stage_env || !*stage_env) {
        return parse_pipe_stage(nullptr, n_layers, out);
    }
#if !KTQ_ENABLE_PP2XTP2
    *out = PipeStageConfig{};
    std::fprintf(stderr,
                 "radiance: PP2xTP2 support is disabled in this build "
                 "(rebuild with -DKTQ_ENABLE_PP2XTP2=ON)\n");
    return RAD_E_UNSUPPORTED;
#else
    if (!pipe_opt_in_enabled()) {
        *out = PipeStageConfig{};
        std::fprintf(stderr,
                     "radiance: experimental PP2xTP2 is opt-in; set "
                     "RADIANCE_KTQ_PP2XTP2=1 alongside RADIANCE_PIPE_STAGE\n");
        return RAD_E_UNSUPPORTED;
    }
    return parse_pipe_stage(stage_env, n_layers, out);
#endif
}

/* ------------------------------------------------------------------ packed multi-tensor layout */

struct PipePackLayout {
    int64_t stream_cols = 0;
    int64_t tap_cols = 0;
    int     n_stage0_taps = 0;
    int64_t elem_bytes = 2;

    int64_t total_cols() const { return stream_cols + (int64_t)n_stage0_taps * tap_cols; }
    int64_t row_bytes() const { return total_cols() * elem_bytes; }
    int64_t stream_offset_bytes() const { return 0; }
    int64_t tap_col_offset(int idx) const { return stream_cols + (int64_t)idx * tap_cols; }
    int64_t tap_offset_bytes(int idx) const { return tap_col_offset(idx) * elem_bytes; }
};

/* ------------------------------------------------------------------ waits */

inline void pipe_nap(std::chrono::steady_clock::time_point t0) {
    if (std::chrono::steady_clock::now() - t0 < std::chrono::microseconds(200)) {
        for (int i = 0; i < 400; ++i) RAD_PIPE_PAUSE();
    } else {
        std::this_thread::sleep_for(std::chrono::microseconds(30));
    }
}

template <class Pred>
inline void pipe_wait(Pred ready) {
    const auto t0 = std::chrono::steady_clock::now();
    while (!ready()) pipe_nap(t0);
}

template <class Pred>
inline bool pipe_wait_bounded(Pred ready, const char* what, uint64_t a,
                              std::chrono::milliseconds timeout = std::chrono::seconds(60)) {
    const auto t0 = std::chrono::steady_clock::now();
    while (!ready()) {
        const auto dt = std::chrono::steady_clock::now() - t0;
        if (dt >= timeout) {
            std::fprintf(stderr, "radiance: pipeline prototype: no word for %lld ms: %s (%llu)\n",
                         (long long)timeout.count(), what ? what : "timeout",
                         (unsigned long long)a);
            return false;
        }
        if (dt < std::chrono::milliseconds(8)) {
            for (int i = 0; i < 2000; ++i) RAD_PIPE_PAUSE();
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(30));
        }
    }
    return true;
}

/* ------------------------------------------------------------------ shared ring relay */

struct PipeRelay {
    static constexpr uint64_t kMagic    = 0x524144504950454ull;   /* "RADPIPE4" */
    static constexpr int      kReaders  = 2;
    static constexpr int64_t  kSlotHead = 256;
    static constexpr int      kMaxRing  = 16;

    struct Slot {
        volatile uint64_t ready;
        volatile uint64_t done[kReaders];
        int64_t           rows;
        int64_t           pad[5];
    };
    struct Header {
        uint64_t magic, ring, rowb, max_rows, slot_bytes, readers;
    };

    uint8_t* base       = nullptr;
    size_t   bytes      = 0;
    Header*  h          = nullptr;
    int      ring       = 0;
    int64_t  rowb       = 0;
    int64_t  max_rows   = 0;
    int64_t  slot_bytes = 0;
    int      role       = 0;   /* 0: first stage (produces), 1: last stage (consumes) */
    int      rank       = 0;
    uint64_t pieces     = 0;
    char     why[160]   = {0};

    void*    pin            = nullptr;
    RadEvent ev[kMaxRing]   = {};
    int      ev_count       = 0;
    int64_t  rows_of[kMaxRing] = {0};
    std::atomic<uint64_t>   queued{0}, freed{0}, loaded{0}, taken{0};
    std::atomic<int>        bad{0};
    std::atomic<bool>       stop{false};
    std::mutex              mu;
    std::condition_variable cv;
    std::thread             helper;

    PipeRelay() = default;
    PipeRelay(const PipeRelay&) = delete;
    PipeRelay& operator=(const PipeRelay&) = delete;
    ~PipeRelay() { close(); }

    int open(const char* path, int role_, int rank_, int64_t rowb_, int64_t max_rows_, int ring_) {
        close();
        if (!path || !*path || (role_ != 0 && role_ != 1) || rank_ < 0 ||
            rowb_ <= 0 || max_rows_ <= 0 || ring_ < 2 || ring_ > kMaxRing) {
            std::snprintf(why, sizeof why, "invalid relay parameters (role %d, rank %d, rowb %lld, rows %lld, ring %d)",
                          role_, rank_, (long long)rowb_, (long long)max_rows_, ring_);
            return RAD_E_INVAL;
        }
        if (max_rows_ > (INT64_MAX - kSlotHead - 255) / rowb_) {
            std::snprintf(why, sizeof why, "relay slot size overflow");
            return RAD_E_INVAL;
        }

        role = role_;
        rank = rank_;
        rowb = rowb_;
        max_rows = max_rows_;
        ring = ring_;
        pieces = 0;
        queued.store(0, std::memory_order_relaxed);
        freed.store(0, std::memory_order_relaxed);
        loaded.store(0, std::memory_order_relaxed);
        taken.store(0, std::memory_order_relaxed);
        bad.store(0, std::memory_order_relaxed);
        stop.store(false, std::memory_order_relaxed);
        why[0] = '\0';

        slot_bytes = (kSlotHead + max_rows * rowb + 255) & ~(int64_t)255;
        bytes      = sizeof(Header) + (size_t)ring * (size_t)slot_bytes;

#if defined(_WIN32)
        /* Brilliance: no POSIX shm ring on Windows. */
        bytes = 0;
        std::snprintf(why, sizeof why, "the PP2xTP2 shm relay is not available on Windows");
        return RAD_E_UNSUPPORTED;
#else
        const int fd = ::open(path, O_RDWR | O_CREAT, 0600);
        if (fd < 0) {
            std::snprintf(why, sizeof why, "cannot open %s", path);
            return RAD_E_IO;
        }
        while (::flock(fd, LOCK_EX) != 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            std::snprintf(why, sizeof why, "cannot lock %s", path);
            return RAD_E_IO;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0) {
            ::flock(fd, LOCK_UN);
            ::close(fd);
            std::snprintf(why, sizeof why, "cannot stat %s", path);
            return RAD_E_IO;
        }
        if (st.st_size == 0) {
            if (::ftruncate(fd, (off_t)bytes) != 0) {
                ::flock(fd, LOCK_UN);
                ::close(fd);
                std::snprintf(why, sizeof why, "cannot size %s", path);
                return RAD_E_IO;
            }
        } else if ((size_t)st.st_size != bytes) {
            bool can_resize = true;
            if (st.st_size >= (off_t)sizeof(Header)) {
                Header existing{};
                const ssize_t nread = ::pread(fd, &existing, sizeof(existing), 0);
                if (nread == (ssize_t)sizeof(existing) && existing.magic != 0) {
                    if (existing.magic != kMagic || existing.ring != (uint64_t)ring ||
                        existing.rowb != (uint64_t)rowb || existing.max_rows != (uint64_t)max_rows ||
                        existing.slot_bytes != (uint64_t)slot_bytes ||
                        existing.readers != (uint64_t)kReaders) {
                        ::flock(fd, LOCK_UN);
                        ::close(fd);
                        std::snprintf(why, sizeof why,
                                      "%s holds another layout (ring %llu, row %llu, rows %llu)",
                                      path, (unsigned long long)existing.ring,
                                      (unsigned long long)existing.rowb,
                                      (unsigned long long)existing.max_rows);
                        return RAD_E_STATE;
                    }
                    can_resize = (st.st_size < (off_t)bytes);
                }
            }
            if (can_resize && ::ftruncate(fd, (off_t)bytes) != 0) {
                ::flock(fd, LOCK_UN);
                ::close(fd);
                std::snprintf(why, sizeof why, "cannot resize %s", path);
                return RAD_E_IO;
            }
        }

        void* m = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (m == MAP_FAILED) {
            ::flock(fd, LOCK_UN);
            ::close(fd);
            std::snprintf(why, sizeof why, "cannot map %s", path);
            return RAD_E_IO;
        }

        Header* hdr = (Header*)m;
        const uint64_t magic = __atomic_load_n(&hdr->magic, __ATOMIC_ACQUIRE);
        if (magic == 0) {
            hdr->ring       = (uint64_t)ring;
            hdr->rowb       = (uint64_t)rowb;
            hdr->max_rows   = (uint64_t)max_rows;
            hdr->slot_bytes = (uint64_t)slot_bytes;
            hdr->readers    = (uint64_t)kReaders;
            __atomic_store_n(&hdr->magic, kMagic, __ATOMIC_RELEASE);
        } else if (magic != kMagic || hdr->ring != (uint64_t)ring ||
                   hdr->rowb != (uint64_t)rowb || hdr->max_rows != (uint64_t)max_rows ||
                   hdr->slot_bytes != (uint64_t)slot_bytes || hdr->readers != (uint64_t)kReaders) {
            std::snprintf(why, sizeof why,
                          "%s holds another layout (ring %llu, row %llu, rows %llu)",
                          path, (unsigned long long)hdr->ring, (unsigned long long)hdr->rowb,
                          (unsigned long long)hdr->max_rows);
            ::munmap(m, bytes);
            ::flock(fd, LOCK_UN);
            ::close(fd);
            bytes = 0;
            return RAD_E_STATE;
        }

        ::flock(fd, LOCK_UN);
        ::close(fd);
        base = (uint8_t*)m;
        h    = hdr;
        return RAD_OK;
#endif
    }

    void close() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop.store(true, std::memory_order_release);
        }
        cv.notify_all();
        if (helper.joinable()) helper.join();
        for (int i = 0; i < ev_count; ++i) {
            if (ev[i]) {
                rad_event_destroy(ev[i]);
                ev[i] = nullptr;
            }
        }
        ev_count = 0;
        if (pin) {
            rad_dev_free(pin, RAD_MEM_HOST_PINNED);
            pin = nullptr;
        }
#if !defined(_WIN32)
        if (base && base != MAP_FAILED) {
            ::munmap(base, bytes);
        }
#endif
        base = nullptr;
        h = nullptr;
        bytes = 0;
    }

    Slot* slot(uint64_t k) const {
        return (Slot*)(base + sizeof(Header) + (size_t)(k % (uint64_t)ring) * (size_t)slot_bytes);
    }
    uint8_t* data(uint64_t k) const {
        return (uint8_t*)slot(k) + kSlotHead;
    }
    uint8_t* pin_slot(uint64_t k) const {
        return (uint8_t*)pin + (size_t)(k % (uint64_t)ring) * (size_t)max_rows * (size_t)rowb;
    }
};

inline int pipe_ring_from_env(int* out_ring) {
    if (!out_ring) return RAD_E_INVAL;
    const char* e = std::getenv("RADIANCE_PIPE_RING");
    if (!e || !*e) {
        *out_ring = 4;
        return RAD_OK;
    }
    int64_t val = 0;
    if (!detail::parse_i64_span(e, e + std::strlen(e), &val) ||
        val < 2 || val > PipeRelay::kMaxRing) {
        return RAD_E_INVAL;
    }
    *out_ring = (int)val;
    return RAD_OK;
}

inline int pipe_open_if_live(const PipeStageConfig& cfg, const RadBuildCtx* ctx, int rank,
                             int64_t rowb, PipeRelay** out_relay) {
    if (!out_relay) return RAD_E_INVAL;
    *out_relay = nullptr;
    if (!cfg.pipe_active() || !ctx || ctx->shape_probe != 0) return RAD_OK;

    int ring = 4;
    if (pipe_ring_from_env(&ring) != RAD_OK) {
        std::fprintf(stderr, "radiance: RADIANCE_PIPE_RING must be 2..%d\n", PipeRelay::kMaxRing);
        return RAD_E_INVAL;
    }
    const char* path = pipe_shm_path();
    PipeRelay* r = new PipeRelay();
    const int rc = r->open(path, cfg.is_first_stage() ? 0 : 1, rank, rowb, ctx->max_tok, ring);
    if (rc < 0) {
        std::fprintf(stderr, "radiance: RADIANCE_PIPE_STAGE: %s: %s\n", path, r->why);
        delete r;
        return rc;
    }
    *out_relay = r;
    return RAD_OK;
}

/* ------------------------------------------------------------------ staged transfer helpers */

inline void pipe_producer_loop(PipeRelay* r, int stage, int rank) {
    const bool say = pipe_debug();
    for (uint64_t k = 0;; ++k) {
        {
            std::unique_lock<std::mutex> lk(r->mu);
            r->cv.wait(lk, [&] {
                return r->stop.load(std::memory_order_acquire) ||
                       r->queued.load(std::memory_order_acquire) > k;
            });
            if (r->stop.load(std::memory_order_acquire) &&
                r->queued.load(std::memory_order_acquire) <= k) {
                return;
            }
        }
        if (r->freed.load(std::memory_order_acquire) > k) continue;
        const auto t0 = std::chrono::steady_clock::now();
        if (rad_event_sync(r->ev[k % (uint64_t)r->ring]) < 0) {
            const char* err = rad_dev_last_error();
            std::snprintf(r->why, sizeof r->why,
                          "the card's copy of piece %llu did not complete: %s",
                          (unsigned long long)k, err ? err : "");
            r->bad.store(1, std::memory_order_release);
            return;
        }
        const auto t1 = std::chrono::steady_clock::now();
        PipeRelay::Slot* s = r->slot(k);
        const int64_t rows = r->rows_of[k % (uint64_t)r->ring];
        std::memcpy(r->data(k), r->pin_slot(k), (size_t)rows * (size_t)r->rowb);
        s->rows = rows;
        __atomic_store_n(&s->ready, k + 1, __ATOMIC_RELEASE);
        r->freed.store(k + 1, std::memory_order_release);
        if (say) {
            std::fprintf(stderr,
                         "PP pipe: stage %d rank %d gives piece %llu (%lld rows): the card's copy "
                         "landed %.2f ms after the step thread asked, the file took %.2f ms\n",
                         stage, rank, (unsigned long long)k, (long long)rows,
                         detail::pipe_ms_since(t0), detail::pipe_ms_since(t1));
        }
    }
}

inline bool pipe_staged_ready(PipeRelay& r, int stage, int rank) {
    if (r.pin) return r.bad.load(std::memory_order_acquire) == 0;
    r.pin = rad_dev_alloc((int64_t)r.ring * r.max_rows * r.rowb, RAD_MEM_HOST_PINNED);
    if (!r.pin) {
        std::snprintf(r.why, sizeof r.why, "no pinned memory for the %d staged slots of %lld rows",
                      r.ring, (long long)r.max_rows);
        return false;
    }
    for (int i = 0; i < r.ring; ++i) {
        if (rad_event_create(&r.ev[i]) < 0) {
            std::snprintf(r.why, sizeof r.why, "no event for staged slot %d", i);
            for (int j = 0; j < i; ++j) {
                if (r.ev[j]) {
                    rad_event_destroy(r.ev[j]);
                    r.ev[j] = nullptr;
                }
            }
            r.ev_count = 0;
            rad_dev_free(r.pin, RAD_MEM_HOST_PINNED);
            r.pin = nullptr;
            return false;
        }
        r.ev_count = i + 1;
    }
    if (r.role == 0) {
        try {
            r.stop.store(false, std::memory_order_release);
            r.helper = std::thread(pipe_producer_loop, &r, stage, rank);
        } catch (const std::exception& e) {
            std::snprintf(r.why, sizeof r.why, "no helper thread: %s", e.what());
            for (int j = 0; j < r.ev_count; ++j) {
                if (r.ev[j]) {
                    rad_event_destroy(r.ev[j]);
                    r.ev[j] = nullptr;
                }
            }
            r.ev_count = 0;
            rad_dev_free(r.pin, RAD_MEM_HOST_PINNED);
            r.pin = nullptr;
            return false;
        }
    }
    return true;
}

inline bool pipe_produce(RadCtx* c, PipeRelay& r, int stage, int rank, rad_buf src_buf, int64_t T) {
    if (!r.base) {
        detail::pipe_say(c, "pipeline prototype: relay is not open");
        return false;
    }
    if ((rank & 1) != 0) {
        ++r.pieces;
        return true;
    }
    if (!src_buf) {
        detail::pipe_say(c, "pipeline prototype: null source buffer");
        return false;
    }
    if (T < 0 || T > r.max_rows) {
        detail::pipe_say(c, "pipeline prototype: a step of %lld rows does not fit a slot of %lld",
                         (long long)T, (long long)r.max_rows);
        return false;
    }
    const uint64_t k = r.pieces;
    PipeRelay::Slot* s = r.slot(k);
    const auto t0 = std::chrono::steady_clock::now();
    const bool staged = !pipe_sync_mode();
    if (staged && !pipe_staged_ready(r, stage, rank)) {
        detail::pipe_say(c, "pipeline prototype: %s", r.why);
        return false;
    }
    if (k >= (uint64_t)r.ring) {
        const uint64_t need = k - (uint64_t)r.ring + 1;
        if (!pipe_wait_bounded([&] {
                if (r.bad.load(std::memory_order_acquire)) return true;
                if (staged && r.freed.load(std::memory_order_acquire) < need) return false;
                for (int i = 0; i < PipeRelay::kReaders; ++i) {
                    if (__atomic_load_n(&s->done[i], __ATOMIC_ACQUIRE) < need) return false;
                }
                return true;
            }, "a reader did not finish with its slot", need - 1)) {
            detail::pipe_say(c, "pipeline prototype: a reader of piece %llu did not finish with its slot",
                             (unsigned long long)(need - 1));
            return false;
        }
    }
    if (r.bad.load(std::memory_order_acquire)) {
        detail::pipe_say(c, "pipeline prototype: %s", r.why);
        return false;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const size_t nbytes = (size_t)T * (size_t)r.rowb;
    if (staged) {
        RadEvent e = r.ev[k % (uint64_t)r.ring];
        if (rad_memcpy_async(r.pin_slot(k), rad_buf_ptr(c, src_buf), (int64_t)nbytes, rad_stream(c)) < 0 ||
            rad_event_record(e, rad_stream(c)) < 0) {
            detail::pipe_say(c, "pipeline prototype: the copy of piece %llu off the card failed",
                             (unsigned long long)k);
            return false;
        }
        r.rows_of[k % (uint64_t)r.ring] = T;
        int q = rad_event_query(e);
        if (q == 0) {
            const auto ts = std::chrono::steady_clock::now();
            while ((q = rad_event_query(e)) == 0 &&
                   std::chrono::steady_clock::now() - ts < std::chrono::milliseconds(8)) {
                for (int i = 0; i < 2000; ++i) RAD_PIPE_PAUSE();
            }
        }
        if (q < 0) {
            const char* err = rad_dev_last_error();
            detail::pipe_say(c, "pipeline prototype: the card's copy of piece %llu failed: %s",
                             (unsigned long long)k, err ? err : "");
            return false;
        }
        const uint64_t qd = r.queued.load(std::memory_order_acquire);
        const uint64_t fr = r.freed.load(std::memory_order_acquire);
        if (q == 1 && qd == fr && fr == k) {
            std::memcpy(r.data(k), r.pin_slot(k), nbytes);
            s->rows = T;
            __atomic_store_n(&s->ready, k + 1, __ATOMIC_RELEASE);
            r.freed.store(k + 1, std::memory_order_release);
            r.queued.store(k + 1, std::memory_order_release);
            if (pipe_debug()) {
                std::fprintf(stderr,
                             "PP pipe: stage %d rank %d gives piece %llu (%lld rows) from its step "
                             "thread: the card's copy landed %.2f ms after the ask\n",
                             stage, rank, (unsigned long long)k, (long long)T,
                             detail::pipe_ms_since(t1));
            }
        } else {
            {
                std::lock_guard<std::mutex> lk(r.mu);
                r.queued.store(k + 1, std::memory_order_release);
            }
            r.cv.notify_one();
            if (pipe_debug()) {
                std::fprintf(stderr,
                             "PP pipe: stage %d rank %d gives piece %llu (%lld rows): asked the card "
                             "%.2f ms after the step thread came to it\n",
                             stage, rank, (unsigned long long)k, (long long)T,
                             detail::pipe_ms_since(t0));
            }
        }
    } else {
        if (rad_memcpy_async(r.data(k), rad_buf_ptr(c, src_buf), (int64_t)nbytes, rad_stream(c)) < 0 ||
            rad_stream_sync(rad_stream(c)) < 0) {
            detail::pipe_say(c, "pipeline prototype: the copy of piece %llu off the card failed",
                             (unsigned long long)k);
            return false;
        }
        s->rows = T;
        __atomic_store_n(&s->ready, k + 1, __ATOMIC_RELEASE);
        if (pipe_debug()) {
            std::fprintf(stderr,
                         "PP pipe: stage %d rank %d gives piece %llu (%lld rows): waited %.2f ms, "
                         "copied out %.2f ms\n",
                         stage, rank, (unsigned long long)k, (long long)T,
                         detail::pipe_ms_since(t0), detail::pipe_ms_since(t1));
        }
    }
    ++r.pieces;
    return true;
}

inline bool pipe_consume(RadCtx* c, PipeRelay& r, int stage, int rank, rad_buf dst_buf, int64_t T) {
    if (!r.base) {
        detail::pipe_say(c, "pipeline prototype: relay is not open");
        return false;
    }
    if (!dst_buf) {
        detail::pipe_say(c, "pipeline prototype: null destination buffer");
        return false;
    }
    if (T < 0) {
        detail::pipe_say(c, "pipeline prototype: negative row count %lld", (long long)T);
        return false;
    }
    const uint64_t k = r.pieces;
    PipeRelay::Slot* s = r.slot(k);
    const auto t0 = std::chrono::steady_clock::now();
    const int world = c ? rad_world_size(c) : 1;
    const int me = rank & 1;
    auto mark_done = [&](PipeRelay::Slot* sl, uint64_t seq) {
        if (world <= 1) {
            for (int i = 0; i < PipeRelay::kReaders; ++i)
                __atomic_store_n(&sl->done[i], seq, __ATOMIC_RELEASE);
        } else {
            __atomic_store_n(&sl->done[me], seq, __ATOMIC_RELEASE);
        }
    };

    if (pipe_sync_mode()) {
        if (!pipe_wait_bounded([&] {
                return __atomic_load_n(&s->ready, __ATOMIC_ACQUIRE) >= k + 1;
            }, "piece never came from the first stage", k)) {
            detail::pipe_say(c, "pipeline prototype: piece %llu never came from the first stage",
                             (unsigned long long)k);
            return false;
        }
        const auto t1 = std::chrono::steady_clock::now();
        const int64_t rows = s->rows;
        if (rows != T || T > r.max_rows) {
            detail::pipe_say(c,
                             "pipeline prototype: piece %llu holds %lld rows and this stage's step has %lld: "
                             "the two engines cut the prompt differently",
                             (unsigned long long)k, (long long)rows, (long long)T);
            return false;
        }
        const size_t nbytes = (size_t)T * (size_t)r.rowb;
        if (rad_memcpy_async(rad_buf_ptr(c, dst_buf), r.data(k), (int64_t)nbytes, rad_stream(c)) < 0) {
            detail::pipe_say(c, "pipeline prototype: the copy of piece %llu onto the card failed",
                             (unsigned long long)k);
            return false;
        }
        if (rad_stream_sync(rad_stream(c)) < 0) {
            detail::pipe_say(c, "pipeline prototype: the copy of piece %llu did not land",
                             (unsigned long long)k);
            return false;
        }
        mark_done(s, k + 1);
        if (pipe_debug()) {
            std::fprintf(stderr,
                         "PP pipe: stage %d rank %d takes piece %llu (%lld rows): waited %.2f ms, "
                         "copied in %.2f ms\n",
                         stage, rank, (unsigned long long)k, (long long)T,
                         detail::pipe_ms_since(t0), detail::pipe_ms_since(t1));
        }
        ++r.pieces;
        return true;
    }

    if (!pipe_staged_ready(r, stage, rank)) {
        detail::pipe_say(c, "pipeline prototype: %s", r.why);
        return false;
    }
    if (k >= (uint64_t)r.ring) {
        const uint64_t need = k - (uint64_t)r.ring + 1;
        if (!pipe_wait_bounded([&] {
                return r.taken.load(std::memory_order_acquire) >= need;
            }, "the copy onto the card was never asked for", need - 1)) {
            detail::pipe_say(c, "pipeline prototype: the copy of piece %llu onto the card was never asked for",
                             (unsigned long long)(need - 1));
            return false;
        }
        if (rad_event_sync(r.ev[k % (uint64_t)r.ring]) < 0) {
            detail::pipe_say(c, "pipeline prototype: the card's copy of piece %llu did not complete",
                             (unsigned long long)(need - 1));
            return false;
        }
    }
    if (!pipe_wait_bounded([&] {
            return r.bad.load(std::memory_order_acquire) ||
                   __atomic_load_n(&s->ready, __ATOMIC_ACQUIRE) >= k + 1;
        }, "piece never came from the first stage", k)) {
        detail::pipe_say(c, "pipeline prototype: piece %llu never came from the first stage",
                         (unsigned long long)k);
        return false;
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (r.bad.load(std::memory_order_acquire)) {
        detail::pipe_say(c, "pipeline prototype: %s", r.why);
        return false;
    }
    const int64_t rows = s->rows;
    if (rows != T || T > r.max_rows) {
        detail::pipe_say(c,
                         "pipeline prototype: piece %llu holds %lld rows and this stage's step has %lld: "
                         "the two engines cut the prompt differently",
                         (unsigned long long)k, (long long)rows, (long long)T);
        return false;
    }
    const size_t nbytes = (size_t)T * (size_t)r.rowb;
    std::memcpy(r.pin_slot(k), r.data(k), nbytes);
    mark_done(s, k + 1);
    RadEvent e = r.ev[k % (uint64_t)r.ring];
    if (rad_memcpy_async(rad_buf_ptr(c, dst_buf), r.pin_slot(k), (int64_t)nbytes, rad_stream(c)) < 0 ||
        rad_event_record(e, rad_stream(c)) < 0) {
        detail::pipe_say(c, "pipeline prototype: the copy of piece %llu onto the card failed",
                         (unsigned long long)k);
        return false;
    }
    r.taken.store(k + 1, std::memory_order_release);
    if (pipe_debug()) {
        std::fprintf(stderr,
                     "PP pipe: stage %d rank %d takes piece %llu (%lld rows) itself: waited %.2f ms, "
                     "file to pinned in %.2f ms\n",
                     stage, rank, (unsigned long long)k, (long long)T,
                     detail::pipe_ms_since(t0), detail::pipe_ms_since(t1));
    }
    ++r.pieces;
    return true;
}

/* ------------------------------------------------------------------ stage-1 passthrough encoder */

/* Zero-weight, zero-compute encoder stub for pipeline stage 1.
 * Registers the same modality and patch geometry as stage 0 so the core
 * multimodal processor expands identical placeholder tokens, 3D mRoPE
 * positions, and bidirectional vision spans on both stages without loading
 * vision/audio weights or running encoder kernels on stage 1. */
struct PipePassthroughEncoder {
    bool     on            = false;
    uint32_t modalities    = 0;
    int64_t  patch_dim     = 0;
    int64_t  merge         = 0;
    int64_t  max_patches   = 0;
    int64_t  n_embd        = 0;
    int      bidirectional = 0;
    rad_buf  b_out         = 0;

    int declare(RadBuilder* b, const RadBuildCtx* ctx, uint32_t modalities_,
                int64_t patch_dim_, int64_t merge_, int64_t n_embd_,
                int bidirectional_ = 0, const char* buf_name = "pipe.enc.out",
                const char* enc_name = "pipe_vision_passthrough") {
        on = false;
        b_out = 0;
        if (!b || !ctx) return RAD_E_INVAL;
        const bool is_audio = (modalities_ == RAD_MM_AUDIO);
        const int64_t want = is_audio ? ctx->max_audio_frames : ctx->max_enc_patches;
        if (want <= 0) return RAD_OK;
        if (modalities_ == 0 || patch_dim_ <= 0 || merge_ <= 0 || n_embd_ <= 0)
            return RAD_E_INVAL;
        int64_t P = want;
        if (ctx->shape_probe) {
            P = (P / merge_) * merge_;
            if (P <= 0) P = merge_;
        } else if (P % merge_ != 0) {
            return RAD_E_SHAPE;
        }
        const int64_t rows = P / merge_;
        if (rows <= 0 || rows > INT64_MAX / n_embd_) return RAD_E_INVAL;

        RadBufDecl bd{};
        bd.dtype    = RAD_BF16;
        bd.rank     = 2;
        bd.shape[0] = rows;
        bd.shape[1] = n_embd_;
        bd.kind     = RAD_BUF_PERSIST;
        bd.domain   = RAD_DOMAIN_DEVICE;
        const rad_buf out_buf = rad_decl_buffer(
            b, (buf_name && *buf_name) ? buf_name : "pipe.enc.out", &bd);
        if (!out_buf) return RAD_E_INVAL;

        if (!ctx->shape_probe) {
            RadEncoderDecl e{};
            e.name          = (enc_name && *enc_name) ? enc_name : "pipe_vision_passthrough";
            e.modalities    = modalities_;
            e.patch_dim     = patch_dim_;
            e.merge         = merge_;
            e.max_patches   = P;
            e.n_embd        = n_embd_;
            e.out           = out_buf;
            e.bidirectional = bidirectional_ ? 1 : 0;
            const int rc = rad_declare_encoder(b, &e);
            if (rc < 0) return rc;
            rad_note(b, "pipeline stage 1 passthrough %s encoder: 0 weights, "
                        "%lld patches -> %lld rows of %lld%s",
                     is_audio ? "audio" : "vision",
                     (long long)P, (long long)rows, (long long)n_embd_,
                     bidirectional_ ? ", bidirectional" : "");
        }

        on            = true;
        modalities    = modalities_;
        patch_dim     = patch_dim_;
        merge         = merge_;
        max_patches   = P;
        n_embd        = n_embd_;
        bidirectional = bidirectional_ ? 1 : 0;
        b_out         = out_buf;
        return RAD_OK;
    }

    void step(RadCtx* c, const RadBatch* batch) const {
        if (!on || !batch || batch->enc_n_patch <= 0 || batch->enc_n_patch > max_patches ||
            (batch->enc_n_patch % merge) != 0 || batch->enc_n_seg <= 0) {
            detail::pipe_say(c, "pipeline stage 1 passthrough encoder: invalid pass "
                                "(patches %lld, max %lld, merge %lld, segs %lld)",
                             batch ? (long long)batch->enc_n_patch : -1LL,
                             (long long)max_patches, (long long)merge,
                             batch ? (long long)batch->enc_n_seg : -1LL);
            return;
        }
        /* Zero GPU ops: stage 0 runs the real encoder and sends vision-enriched
         * hidden states over PipeRelay; stage 1 never reads batch->mm_embd. */
    }
};

}  // namespace rad::ktq

#endif  // RAD_KTQ_PIPE_RELAY_H
