/* r4d_ar_pcn_host.h -- host-side geometry and opt-in gate for the Windows PCN host twin's
 * LDS-cached exchange (libr4d/r4d_ar_mhc_pcn.hip, Brilliance pcn-host-lds).
 *
 * The W1 Windows PCN kernel checks its three peers' pinned host slots before folding. Its default
 * path stores each checked word into a VRAM mirror (r4d_archk_keep), then reads the mirror plus
 * the local `x` again in the fold -- every word crosses the link once and is then read back twice
 * from VRAM. The opt-in LDS path keeps the checked words (and the local `x` word from the push) in
 * shared memory instead: one 16-byte load from the peer slot, one LDS store, and the fold reads
 * only LDS. The pushed bytes, check words, hashes, handshake, deadlines, fault records and fold
 * order are unchanged, so the two paths are bit-identical.
 *
 * Four LDS slices (the three peers in ascending rank plus this rank) of `rows_max * (n / 8)`
 * int4 words each. Capped so the launch needs no hipFuncSetAttribute dynamic-LDS opt-in.
 */
#pragma once

#include <cstddef>

namespace r4d_pcn_host {

constexpr unsigned kLdsCap = 48u * 1024u;      /* default per-block dynamic LDS cap */
constexpr unsigned kLdsStaticReserve = 1024u;  /* lds_sum, handshake/check shared words */
constexpr int kLdsRanks = 4;                   /* three peers + this rank */
constexpr size_t kWordBytes = 16u;             /* int4 */

/* Same balanced row partition as ar_mhc_pcn_host_kernel: [b*M/nb, (b+1)*M/nb). */
inline int rows_max(int M, int nb) { return M > 0 && nb > 0 ? (M + nb - 1) / nb : 0; }

inline size_t lds_bytes(int M, int n, int nb) {
    const int rows = rows_max(M, nb);
    if (rows <= 0 || n < 8 || (n & 7)) return 0;
    return (size_t)kLdsRanks * (size_t)rows * (size_t)(n >> 3) * kWordBytes;
}

inline bool lds_fits(int M, int n, int nb) {
    const size_t bytes = lds_bytes(M, n, nb);
    return bytes != 0 && bytes + (size_t)kLdsStaticReserve <= (size_t)kLdsCap;
}

/* Opt-in only: unset, "0" or anything else keeps the mirror path for A/B. */
inline bool env_enabled(const char* e) {
    if (!e) return false;
    if (e[0] == '1' && e[1] == '\0') return true;
    if ((e[0] == 'o' || e[0] == 'O') && (e[1] == 'n' || e[1] == 'N') && e[2] == '\0') return true;
    return false;
}

}  // namespace r4d_pcn_host
