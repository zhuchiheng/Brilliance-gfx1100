/* card_loader.h -- private TP1 initial load, core/engine_load.cpp.
 * Allocation geometry only. No reservation, cache lookup or authority to allocate.
 * Keep the process limits and the entire host allowance independent of these deltas.
 * Refill, host-only reconstruction and concurrent loads need their own accounting. */
#pragma once

#include <cstdint>
#include <optional>

namespace brl::brt::card_loader {

inline constexpr std::int64_t block = 4096;             // DirectFile::alignment()
inline constexpr std::int64_t min_payload = 64LL << 20;
inline constexpr std::int64_t max_windows = 8;
inline constexpr std::int64_t ring = 1LL << 30;         // one PinRing, before any fallback
inline constexpr std::int64_t region = 4LL << 30;       // pool.start, even with no stages

struct Work {
    // Use 8 as an upper bound before segmentation for a nonempty sweep.
    std::int64_t reads = -1;             // zero only for no runs
    std::int64_t widest_strided = -1;    // max wb for ny > 1, zero if none
    std::int64_t device_stages = -1;     // StagedWeight::dev, independent of LoadRun::dev
    // Checked upper bound on concurrent extra private scratch (spill, worker output,
    // gather, bounce, warm, etc.), rounded per allocation. Exclude region and W2 backing.
    std::int64_t scratch = -1;
};

// Optional credit ONLY for distinct exact buffers exclusively checked out to this
// attempt before capture, counted in live pins and kept until use. A cache inventory
// conveys no credit. The normal one-model path passes {}.
struct Borrowed {
    std::int64_t windows = 0;
    std::int64_t window_bytes = 0;
    bool full_ring = false;
};

struct Peak {
    std::int64_t windows, window_bytes, ring_bytes;   // simultaneous geometry, including cache hits
    std::int64_t new_window_pins, new_ring_pins;     // bytes still to pin
    std::int64_t new_pageable;                       // region plus scratch, excluding pins

    [[nodiscard]] constexpr std::int64_t new_pins() const { return new_window_pins + new_ring_pins; }

    // Check the saved limit before allocating. Fewer windows cannot buy a wider
    // window, and a missing cache borrow cannot spend the other component's room.
    [[nodiscard]] constexpr bool covers(const Peak& actual) const {
        return actual.windows <= windows && actual.window_bytes <= window_bytes &&
               actual.ring_bytes <= ring_bytes && actual.new_window_pins <= new_window_pins &&
               actual.new_ring_pins <= new_ring_pins && actual.new_pageable <= new_pageable;
    }
};

[[nodiscard]] constexpr std::optional<Peak> peak(Work w, Borrowed held = {}) {
    if (w.reads < 0 || w.widest_strided < 0 || w.device_stages < 0 || w.scratch < 0 ||
        w.scratch % block != 0 || (!w.reads && w.widest_strided)) return std::nullopt;

    const auto count = w.reads < max_windows ? w.reads : max_windows;
    const auto upload = w.device_stages ? ring : 0;
    std::int64_t bytes = 0;
    if (count) {
        const auto width = w.widest_strided > min_payload ? w.widest_strided : min_payload;
        if (width > INT64_MAX - (block - 1)) return std::nullopt;
        const auto aligned = (width + (block - 1)) / block * block;
        if (aligned > INT64_MAX - 2 * block) return std::nullopt;
        bytes = aligned + 2 * block;
    }

    // Check the gross peak before any credit. Even the sum including borrowed
    // buffers must be representable. No second allocation for kSweepRingBytes.
    if (w.scratch > INT64_MAX - region - upload) return std::nullopt;
    const auto new_pageable = region + w.scratch;
    if (count && bytes > (INT64_MAX - new_pageable - upload) / count) return std::nullopt;

    if (held.windows < 0 || held.windows > count ||
        held.window_bytes != (held.windows ? bytes : 0) || (held.full_ring && !upload))
        return std::nullopt;
    // sweep_give keys by padded bytes. A window with the ring's exact size
    // shares its two-entry bucket. Other sizes above 128 MiB cannot be kept.
    if (bytes == ring) {
        if (held.windows + (held.full_ring ? 1 : 0) > 2) return std::nullopt;
    } else if (held.windows && bytes > (128LL << 20)) {
        return std::nullopt;
    }
    return Peak{count, bytes, upload, (count - held.windows) * bytes,
                held.full_ring ? 0 : upload, new_pageable};
}

// Accept the loader's own ranges without copying them or depending on Engine.
// The walk must still check file offsets, plane extents and destination ranges.
template<class Runs, class Stages>
[[nodiscard]] constexpr std::optional<Peak> from_walk(const Runs& runs, const Stages& stages,
                                                      std::int64_t reads, std::int64_t scratch,
                                                      Borrowed held = {}) {
    if (runs.empty() != (reads == 0)) return std::nullopt;
    Work w{reads, 0, 0, scratch};
    for (const auto& q : runs) {
        if (q.ny <= 0 || q.wb <= 0) return std::nullopt;
        if (q.ny == 1) continue;
        // The span includes gaps. Only one piece sets the window width.
        if (q.sp < q.wb || q.ny - 1 > (INT64_MAX - q.wb) / q.sp) return std::nullopt;
        if (q.wb > w.widest_strided) w.widest_strided = q.wb;
    }
    for (const auto& s : stages)
        if (s.dev) {
            w.device_stages = 1;
            break;
        }
    return peak(w, held);
}

}  // namespace brl::brt::card_loader
