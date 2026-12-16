/* parity.cpp -- does libr3d's copy of the host relayout loops (r3dh_hsimd) produce exactly the
 * bytes libr4d's (r4d_hsimd) does, at every CPU level?
 *
 * The patch is a rename of upstream's files, so the only two ways it can be wrong are (a) a
 * symbol the rename broke, which the link would catch, and (b) a body the rename changed, which
 * this catches. Every entry point is driven with the same input at each level and compared byte
 * for byte, both to the other library and to its own scalar level. */
#include "r3dh_hsimd.h"
#include "r4d_hsimd.h"

#include <cstdio>
#include <cstring>
#include <vector>

static uint64_t g_z = 0x9E3779B97F4A7C15ull;
static uint64_t rnd() {
    g_z += 0x9E3779B97F4A7C15ull;
    uint64_t x = g_z;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

static int g_fail = 0, g_checks = 0;

static void cmp(const char* what, int lvl, const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    ++g_checks;
    if (a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size()) != 0) {
        size_t at = 0;
        while (at < a.size() && at < b.size() && a[at] == b[at]) ++at;
        std::printf("  FAIL %s at level %d: first difference at byte %zu (%02x vs %02x)\n",
                    what, lvl, at, at < a.size() ? a[at] : 0, at < b.size() ? b[at] : 0);
        ++g_fail;
    }
}

int main() {
    const int top3 = r3dh_hsimd::detect_level();
    const int top4 = r4d_hsimd::detect_level();
    std::printf("detected level: libr3d %s (%d), libr4d %s (%d)\n",
                r3dh_hsimd::level_name(top3), top3, r4d_hsimd::level_name(top4), top4);
    if (top3 != top4) {
        std::printf("  FAIL the two dispatchers disagree about this host\n");
        ++g_fail;
    }
    if (top3 < 1) {
        std::printf("  note: this host has no vector level, so only the scalar bodies compare\n");
    }

    /* ---- the trellis tile: the one libr3d was missing, over B = 2..7 and several unit counts */
    for (int B = 2; B <= 7; ++B) {
        for (int64_t nkb : { (int64_t)1, (int64_t)3, (int64_t)8 }) {
            const int64_t rb = (128 * B + 7) / 8;      /* a row's 128 B-bit codes */
            std::vector<uint8_t> rows((size_t)(16 * rb));
            for (auto& x : rows) x = (uint8_t)rnd();
            /* The tile reads a whole 16-row block of the tile's own bytes; pad so a level that
             * reads 16 bytes past a group stays inside the vector (the header allows it). */
            rows.resize(rows.size() + 64);
            const size_t out_bytes = (size_t)(nkb * 256 * B);
            for (int lvl = 0; lvl <= top3; ++lvl) {
                r3dh_hsimd::force_level(lvl);
                r4d_hsimd::force_level(lvl);
                std::vector<uint8_t> a(out_bytes, 0), b(out_bytes, 0);
                r3dh_hsimd::iqr_trellis_tile(rows.data(), rb, B, nkb, a.data());
                r4d_hsimd::iqr_trellis_tile(rows.data(), rb, B, nkb, b.data());
                char what[64];
                std::snprintf(what, sizeof what, "iqr_trellis_tile B=%d nkb=%lld", B, (long long)nkb);
                cmp(what, lvl, a, b);
            }
        }
    }

    /* ---- the MoE w4 nibble shuffle, both directions, odd tails included */
    {
        const int64_t sizes[] = { 4, 12, 60, 68, 132, 4100 };
        for (int64_t n : sizes) {
            std::vector<uint8_t> src((size_t)n + 64);
            for (auto& x : src) x = (uint8_t)rnd();
            for (int fwd = 0; fwd < 2; ++fwd) {
                for (int lvl = 0; lvl <= top3; ++lvl) {
                    r3dh_hsimd::force_level(lvl);
                    r4d_hsimd::force_level(lvl);
                    std::vector<uint8_t> a((size_t)n, 0), b((size_t)n, 0);
                    r3dh_hsimd::moew4_permute(src.data(), a.data(), n, fwd != 0);
                    r4d_hsimd::moew4_permute(src.data(), b.data(), n, fwd != 0);
                    char what[64];
                    std::snprintf(what, sizeof what, "moew4_permute n=%lld fwd=%d", (long long)n, fwd);
                    cmp(what, lvl, a, b);
                }
            }
        }
    }

    /* ---- the w2a8 tile, over several K */
    for (int64_t K : { (int64_t)256, (int64_t)512, (int64_t)1280 }) {
        const int64_t kpb = K / 128;
        const int64_t rb = K / 4;                       /* four codes a byte */
        std::vector<uint8_t> rows((size_t)(16 * rb) + 64);
        for (auto& x : rows) x = (uint8_t)rnd();
        for (int lvl = 0; lvl <= top3; ++lvl) {
            r3dh_hsimd::force_level(lvl);
            r4d_hsimd::force_level(lvl);
            std::vector<uint8_t> a((size_t)(kpb * 512), 0), b((size_t)(kpb * 512), 0);
            r3dh_hsimd::w2a8_tile(rows.data(), rb, kpb, a.data());
            r4d_hsimd::w2a8_tile(rows.data(), rb, kpb, b.data());
            char what[64];
            std::snprintf(what, sizeof what, "w2a8_tile K=%lld", (long long)K);
            cmp(what, lvl, a, b);
        }
    }

    /* ---- the 16-row dword transpose, over several widths */
    for (int64_t cols : { (int64_t)4, (int64_t)16, (int64_t)60, (int64_t)64 }) {
        const int64_t stride = cols;
        std::vector<uint32_t> in((size_t)(16 * stride) + 16);
        for (auto& x : in) x = (uint32_t)rnd();
        for (int lvl = 0; lvl <= top3; ++lvl) {
            r3dh_hsimd::force_level(lvl);
            r4d_hsimd::force_level(lvl);
            std::vector<uint32_t> a((size_t)(16 * cols), 0), b((size_t)(16 * cols), 0);
            r3dh_hsimd::dword_transpose16(in.data(), stride, cols, a.data());
            r4d_hsimd::dword_transpose16(in.data(), stride, cols, b.data());
            char what[64];
            std::snprintf(what, sizeof what, "dword_transpose16 cols=%lld", (long long)cols);
            cmp(what, lvl,
                std::vector<uint8_t>((uint8_t*)a.data(), (uint8_t*)a.data() + a.size() * 4),
                std::vector<uint8_t>((uint8_t*)b.data(), (uint8_t*)b.data() + b.size() * 4));
        }
    }

    /* ---- the byte transpose */
    for (int64_t rows_n : { (int64_t)1, (int64_t)16, (int64_t)17, (int64_t)40 }) {
        for (int64_t cols : { (int64_t)1, (int64_t)16, (int64_t)33 }) {
            std::vector<uint8_t> in((size_t)(rows_n * cols) + 64);
            for (auto& x : in) x = (uint8_t)rnd();
            for (int lvl = 0; lvl <= top3; ++lvl) {
                r3dh_hsimd::force_level(lvl);
                r4d_hsimd::force_level(lvl);
                std::vector<uint8_t> a((size_t)(rows_n * cols), 0), b((size_t)(rows_n * cols), 0);
                r3dh_hsimd::byte_transpose(in.data(), rows_n, cols, a.data());
                r4d_hsimd::byte_transpose(in.data(), rows_n, cols, b.data());
                char what[64];
                std::snprintf(what, sizeof what, "byte_transpose %lldx%lld",
                              (long long)rows_n, (long long)cols);
                cmp(what, lvl, a, b);
            }
        }
    }

    /* ---- the fp8 fragment tile */
    for (int64_t K : { (int64_t)128, (int64_t)256, (int64_t)1024 }) {
        const int64_t ksuper = K / 128;
        std::vector<uint8_t> rows((size_t)(16 * K) + 64);
        for (auto& x : rows) x = (uint8_t)rnd();
        for (int lvl = 0; lvl <= top3; ++lvl) {
            r3dh_hsimd::force_level(lvl);
            r4d_hsimd::force_level(lvl);
            std::vector<uint8_t> a((size_t)(ksuper * 1024), 0), b((size_t)(ksuper * 1024), 0);
            r3dh_hsimd::fp8_frag_tile(rows.data(), K, ksuper, a.data());
            r4d_hsimd::fp8_frag_tile(rows.data(), K, ksuper, b.data());
            char what[64];
            std::snprintf(what, sizeof what, "fp8_frag_tile K=%lld", (long long)K);
            cmp(what, lvl, a, b);
        }
    }

    /* ---- every level against libr3d's own scalar body, which is what "bit-exact at every level"
     * has to mean inside one library */
    for (int B = 2; B <= 7; ++B) {
        const int64_t rb = (128 * B + 7) / 8;
        const int64_t nkb = 4;
        std::vector<uint8_t> rows((size_t)(16 * rb) + 64);
        for (auto& x : rows) x = (uint8_t)rnd();
        const size_t out_bytes = (size_t)(nkb * 256 * B);
        r3dh_hsimd::force_level(0);
        std::vector<uint8_t> sc(out_bytes, 0);
        r3dh_hsimd::iqr_trellis_tile(rows.data(), rb, B, nkb, sc.data());
        for (int lvl = 1; lvl <= top3; ++lvl) {
            r3dh_hsimd::force_level(lvl);
            std::vector<uint8_t> v(out_bytes, 0);
            r3dh_hsimd::iqr_trellis_tile(rows.data(), rb, B, nkb, v.data());
            char what[64];
            std::snprintf(what, sizeof what, "libr3d lvl%d vs its own scalar, B=%d", lvl, B);
            cmp(what, lvl, v, sc);
        }
    }

    r3dh_hsimd::force_level(top3);
    r4d_hsimd::force_level(top4);

    std::printf("%d comparisons, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
