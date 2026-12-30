#pragma once
#include <cstddef>
#include <cstdint>
#include <string_view>
#if defined(_WIN32)
#include <sys/mman.h>
#endif

// The Windows reference gather submits one bulk request for both Engram
// planes. Keep its size cutoff and the engine's choice of owner identical.
// Compare by division so even a malformed geometry cannot overflow V * rb.
namespace brl {
inline bool bulk_plane_rows(int64_t rows, int64_t row_bytes) {
    return rows > 0 && row_bytes > 0 && rows > ((int64_t{1} << 30) - 1) / row_bytes;
}

inline bool reference_prefetch(std::string_view plugin, std::string_view kernel,
                               int64_t rows, int64_t row_bytes) {
    return plugin == "libref" && kernel == "ref_embed_lookup_planes" &&
           bulk_plane_rows(rows, row_bytes);
}

/* The Windows mapped-page prefetch (core/runtime/rowprefetch.cpp, libavx/avx_ngram.cpp) hands
 * coalesced page ranges to PrefetchVirtualMemory in one bulk call per kPlanePrefetchBatch ranges.
 * 1024 * 16 bytes = 16 KiB of range entries, bounded even for a 12K-token Engram prefill; no
 * per-context hint array and no large allocation on the step path. */
static constexpr size_t kPlanePrefetchBatch = 1024;

#if defined(_WIN32)
/* Convert coalesced half-open page runs {first, last} (end ADDRESS) into PrefetchVirtualMemory
 * entries {addr, bytes} (a BYTE COUNT, never the end pointer). `n` is clamped to `cap`; returns
 * the exact bytes covered by the emitted entries. */
template <class Run>
inline uint64_t prefetch_ranges_from_runs(const Run* runs, size_t n,
                                          brl_prefetch_range* out, size_t cap) {
    if (n > cap) n = cap;
    uint64_t bytes = 0;
    for (size_t i = 0; i < n; ++i) {
        const uintptr_t a = runs[i].first;
        const size_t len = runs[i].second > a ? (size_t)(runs[i].second - a) : 0;
        out[i].addr = reinterpret_cast<void*>(a);
        out[i].bytes = len;
        bytes += len;
    }
    return bytes;
}
#endif
}
