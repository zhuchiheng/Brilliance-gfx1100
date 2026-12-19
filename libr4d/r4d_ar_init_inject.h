/* Brilliance: BRILLIANCE_AR_INIT_INJECT=<rank>:<point>. Host-only, including in a HIP build.
 * Throw through the same R4D_TRY as a failed allocation. No allocations, counters or step hooks. */
#pragma once

#include <cstring>
#include <new>

struct R4dInitInject {
    enum Point { Off, Seq, Ready, Published };
    int rank = -1;
    Point point = Off;

    static R4dInitInject parse(const char* s) {
        if (!s || s[0] < '0' || s[0] > '7' || s[1] != ':') return {};
        const int r = s[0] - '0';
        if (!std::strcmp(s + 2, "seq"))       return { r, Seq };
        if (!std::strcmp(s + 2, "ready"))     return { r, Ready };
        if (!std::strcmp(s + 2, "published")) return { r, Published };
        return {};
    }

    void check(int r, Point here) const {
        if (rank == r && point == here) throw std::bad_alloc();
    }
};
