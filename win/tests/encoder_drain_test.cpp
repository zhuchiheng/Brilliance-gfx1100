/* Standalone C++20. Exercise the production guard with synchronous event
 * recording in place of a device. No engine, threads, sleeps or test runner. */
#include "../../core/sched/encoder_drain.h"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <new>
#include <optional>
#include <string_view>

namespace {

void check(bool ok, int line) {
    if (!ok) {
        std::fprintf(stderr, "encoder drain check failed at line %d\n", line);
        std::abort();
    }
}
#define CHECK(expr) check((expr), __LINE__)

struct Trace {
    char events[32]{};
    std::size_t n = 0;
    void add(char c) {
        CHECK(n < sizeof events);
        events[n++] = c;
    }
    int sync(std::size_t rank) {
        add(static_cast<char>('0' + rank));
        return 0;
    }
    std::string_view seen() const { return {events, n}; }
};

struct Owner {
    Trace& trace;
    char tag;
    ~Owner() { trace.add(tag); }
};

void unexpected_failure() { CHECK(false); }

/* Three submissions per rank (pixels, coordinates, boundaries). The failed
 * attempt can be live even if this was the rank's first copy. */
int upload(Trace& t, int stop, bool unwind) {
    rad::EncoderDrain uploads(0, [&](std::size_t r) { return t.sync(r); }, unexpected_failure);
    for (std::size_t r = 0; r < 4; ++r) {
        uploads.before_rank(r);
        for (int plane = 0; plane < 3; ++plane) {
            if (static_cast<int>(3 * r) + plane == stop) {
                if (unwind) throw std::bad_alloc();
                return -17;
            }
        }
    }
    uploads.handoff();
    return 0;
}

void partial_uploads() {
    for (int stop = 0; stop < 12; ++stop) {
        for (bool unwind : {false, true}) {
            Trace t;
            try {
                Owner staging{t, 'S'};
                CHECK(upload(t, stop, unwind) == -17);
                CHECK(!unwind);
            } catch (const std::bad_alloc&) {
                CHECK(unwind);
            }
            constexpr std::string_view prefix[] = {"0S", "01S", "012S", "0123S"};
            CHECK(t.seen() == prefix[stop / 3]);
        }
    }
}

enum class Exit { cards, prepare, dump, readback, typed_first, typed_alloc, typed_span, success };

int encode(Trace& t, Exit at) {
    Owner request{t, 'R'};
    CHECK(upload(t, -1, false) == 0);
    CHECK(t.seen().empty());  // no sync on successful handoff
    std::optional<Owner> gate;
    auto sync = [&](std::size_t r) { return t.sync(r); };
    rad::EncoderDrain pass(4, sync, unexpected_failure);
    if (at == Exit::cards) throw std::bad_alloc();
    gate.emplace(t, 'G');
    if (at == Exit::prepare) return -23;
    if (at == Exit::dump) {
        Owner pixels{t, 'P'};
        rad::EncoderDrain diagnostic(1, sync, unexpected_failure);
        throw std::bad_alloc();
    }
    if (at == Exit::readback) throw std::bad_alloc();
    pass.finish();
    CHECK(t.seen() == "0123");
    Owner host_out{t, 'H'}, span_rows{t, 'S'};
    rad::EncoderDrain typed(1, sync, unexpected_failure);
    if (at == Exit::typed_first) return -31;
    if (at == Exit::typed_alloc) throw std::bad_alloc();
    if (at == Exit::typed_span) {
        typed.finish();
        return -31;
    }
    typed.finish();
    t.add('U');  // first host use
    return 0;
}

void lifetimes() {
    struct Case { Exit at; int status; std::string_view expected; };
    constexpr int threw = 1;
    constexpr Case cases[] = {
        {Exit::cards, threw, "0123R"},
        {Exit::prepare, -23, "0123GR"},
        {Exit::dump, threw, "0P0123GR"},
        {Exit::readback, threw, "0123GR"},
        {Exit::typed_first, -31, "01230SHGR"},
        {Exit::typed_alloc, threw, "01230SHGR"},
        {Exit::typed_span, -31, "01230SHGR"},
        {Exit::success, 0, "01230USHGR"},
    };
    for (const auto& c : cases) {
        Trace t;
        int result;
        try {
            result = encode(t, c.at);
        } catch (const std::bad_alloc&) {
            result = threw;
        }
        CHECK(result == c.status);
        CHECK(t.seen() == c.expected);
    }
}

}  /* namespace */

int main() {
    partial_uploads();
    lifetimes();
    /* Exercise the production reduction separately from its fatal policy. */
    for (bool unwind : {false, true}) {
        Trace t;
        CHECK(!rad::sync_encoder_streams(4, [&](std::size_t r) {
            t.sync(r);
            if (r != 1) return 0;
            if (unwind) throw std::bad_alloc();
            return -1;
        }));
        CHECK(t.seen() == "0123");
    }
    return 0;
}
