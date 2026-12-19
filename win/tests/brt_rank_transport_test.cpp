/* CPU fixtures for the W5 threaded bring-up and libr4d's acknowledged
 * host exchange. No device calls, worker threads, sleeps or live faults. */
#include "rad_test.h"
#include "brt/rank_transport.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

struct Topology {
    struct Id { int device; std::string bdf; bool integrated = false; };
    std::vector<Id> ids{{0, "0000:09:00.0"}, {1, "0000:20:00.0"},
                        {2, "0000:03:00.0"}, {3, "0000:06:00.0"}};
    std::vector<int> devices{2, 0, 3, 1};
    std::vector<std::string> expected, live;
    std::vector<int> reads;
    std::vector<std::pair<int, int>> calls;
    rad::Config cfg{};

    explicit Topology(int tp) {
        devices.resize(tp);
        for (auto& id : ids) live.push_back(id.bdf);
        for (int d : devices) expected.push_back(live[d]);
        cfg.tp = tp;
        cfg.devices = devices;
    }

    template<class Peer>
    auto bind(Peer peer) {
        return brl::brt::bind_rank_transport(cfg, devices, expected, ids,
            [&](int d) { reads.push_back(d); return live.at(d); },
            [&](int a, int b) { calls.emplace_back(a, b); return peer(a, b); });
    }
};

TEST(rank_transport_probes_every_direction_even_when_forced_off_or_blocked) {
    for (int n : {2, 4}) {
        for (int mode : {rad::RAD_P2P_AUTO, rad::RAD_P2P_ON, rad::RAD_P2P_OFF}) {
            for (bool all : {true, false}) {
                Topology t(n);
                t.cfg.p2p = mode;
                std::vector<std::pair<int, int>> pairs;
                for (int a : t.devices)
                    for (int b : t.devices)
                        if (a != b) pairs.emplace_back(a, b);
                const auto result = t.bind([&](int a, int b) {
                    return !all && a == 0 ? 0 : 1;  // asymmetric
                });
                CHECK(t.reads == t.devices);
                CHECK(t.calls == pairs);
                const std::string blocked = n == 2 ? "0->2" : "0->2, 0->3, 0->1";
                if (!all && mode == rad::RAD_P2P_ON) {
                    CHECK(result.status == RAD_E_UNSUPPORTED && result.p2p == -1);
                    CHECK(result.ranks.empty() && result.why.find(blocked) != std::string::npos);
                    continue;
                }
                REQUIRE_OK(result.status);
                CHECK(result.p2p == (all && mode != rad::RAD_P2P_OFF ? 1 : 0));
                CHECK(result.blocked == (all ? "" : blocked));
                REQUIRE(result.ranks.size() == t.devices.size());
                for (std::size_t i = 0; i < t.devices.size(); ++i) {
                    CHECK(result.ranks[i].device == t.devices[i]);
                    CHECK(result.ranks[i].bdf == t.expected[i]);
                }
                CHECK(result.ranks[0].bus == 3 && result.ranks[1].bus == 9);
                if (n == 4) CHECK(result.ranks[3].bus == 32);
            }
        }
    }
}

TEST(rank_transport_unknown_is_never_a_host_fallback) {
    for (int n : {2, 4}) {
        for (int mode : {rad::RAD_P2P_AUTO, rad::RAD_P2P_ON, rad::RAD_P2P_OFF}) {
            for (int error : {static_cast<int>(RAD_E_IO), 2}) {
                Topology t(n);
                t.cfg.p2p = mode;
                const auto result = t.bind([&](int a, int b) { return a == 0 && b == 2 ? error : 0; });
                CHECK(result.status == (error < 0 ? error : RAD_E_DEVICE));
                CHECK(result.p2p == -1 && result.ranks.empty());
                CHECK(result.why.find("0->2") != std::string::npos);
                CHECK(t.calls.size() == static_cast<std::size_t>(n));
            }
        }
    }
}

TEST(rank_transport_refuses_identity_and_scope_errors_before_any_pair) {
    auto rejects = [](auto change) {
        Topology t(4);
        change(t);
        const auto result = t.bind([](int, int) { return 1; });
        CHECK(result.status < 0 && result.p2p == -1 && result.ranks.empty());
        CHECK(t.calls.empty());
    };
    rejects([](auto& t) { t.cfg.process_per_card = true; });
    rejects([](auto& t) { t.cfg.ppc_rank = 0; });
    rejects([](auto& t) { t.cfg.p2p = 99; });
    rejects([](auto& t) { t.cfg.tp = 3; t.expected.pop_back(); t.devices.pop_back(); t.cfg.devices = t.devices; });
    rejects([](auto& t) { t.expected.pop_back(); });
    rejects([](auto& t) { std::swap(t.expected[2], t.expected[3]); });
    rejects([](auto& t) { std::swap(t.cfg.devices[0], t.cfg.devices[1]); });
    rejects([](auto& t) { t.cfg.devices.clear(); t.devices[2] = t.devices[0]; });
    rejects([](auto& t) { t.ids[0].integrated = true; });
    rejects([](auto& t) { t.ids.pop_back(); });
    rejects([](auto& t) { t.ids.push_back(t.ids.front()); });
    rejects([](auto& t) { t.ids.push_back({4, "0000:09:01.0"}); });
    rejects([](auto& t) { t.live[0] = "0000:09:00.1"; });  // same bus
    rejects([](auto& t) { t.live[0].clear(); });
    for (const char* bad : {"", "0001:03:00.0", "0000:03:20.0", "0000:03:00.8", "0000:09:00.0"})
        rejects([&](auto& t) { t.expected[0] = t.ids[2].bdf = t.live[2] = bad; });
}

using Word = std::uint32_t;
using Tick = std::uint64_t;

// r4d_ar_seq.h is a device header. Check the scalar constants against its
// definitions in the source tree so a changed default cannot silently pass.
constexpr Word salt = 0x6C8E9CF5u, requests = 8;
constexpr Tick flag_limit = 3000000000ull, check_limit = 200000000ull, fast_limit = 1000000ull;
constexpr Tick first_rq = 20000, next_rq = 100000, ack_limit = check_limit + 100000000ull;
constexpr Tick flag_repeat = 10000000, first_repeat = 100000, max_repeat = 25600000;

TEST(rank_transport_exchange_defaults_match_libr4d) {
    std::ifstream file("r4d_ar_seq.h");
    REQUIRE(file.good());
    std::string line;
    std::map<std::string, std::string> defs;
    while (std::getline(file, line)) {
        std::istringstream row(line);
        std::string directive, name, value;
        if (!(row >> directive >> name >> value) || directive != "#define") continue;
        if (name == "R4D_ARX_T_ACK") {
            std::string plus, term;
            row >> plus >> term;
            REQUIRE(value == "(R4D_ARCHK_DEADLINE" && plus == "+");
            CHECK(check_limit + std::stoull(term) == ack_limit);
        }
        defs[name] = value;
    }
    auto value = [&](const char* name) { return std::stoull(defs.at(name), nullptr, 0); };
    CHECK(defs.count("R4D_ARX_T_ACK") == 1);
    CHECK(value("R4D_ARCHK_SALT") == salt);
    CHECK(value("R4D_ARX_N_RQ") == requests);
    CHECK(value("R4D_AR_FLAG_DEADLINE") == flag_limit);
    CHECK(value("R4D_ARCHK_DEADLINE") == check_limit);
    CHECK(value("R4D_AR_FAULT_FAST") == fast_limit);
    CHECK(value("R4D_ARX_T_RQ") == first_rq);
    CHECK(value("R4D_ARX_T_RQ2") == next_rq);
    CHECK(value("R4D_ARX_T_RE0") == flag_repeat);
    CHECK(value("R4D_ARX_T_RE") == first_repeat);
    CHECK(value("R4D_ARX_T_RE_MAX") == max_repeat);
}

// r4d_ar_seq_take advances all parity words, even for a narrow launch.
// Only blocks that ran take a handshake sequence. Model two block indices.
struct Counter {
    Word seq[2]{}, parity = 0;
    void take(int blocks) {
        ++parity;
        for (int b = 0; b < blocks; ++b) ++seq[b];
    }
    Word slot() const { return parity & 1u; }
};

bool behind(Word flag, Word want) { return static_cast<std::int32_t>(flag - want) < 0; }
Tick request(Word seq, Word n) { return (Tick{seq} << 32) | n; }

// r4d_archk_mix at dword index zero. One changing dword suffices for
// a stale line. A retry re-reads the slot and replaces the mirror.
Word check_word(Word x, Word seq) {
    x ^= x >> 16; x *= 0x85EBCA6Bu;
    x ^= x >> 13; x *= 0xC2B2AE35u;
    x ^= x >> 16;
    return x + seq * salt;
}

TEST(rank_transport_launch_parity_is_independent_of_block_sequence) {
    Counter c;
    c.take(2);
    CHECK(c.slot() == 1 && c.seq[1] == 1);
    c.take(1);
    CHECK(c.slot() == 0 && c.seq[0] == 2 && c.seq[1] == 1);
    c.take(2);
    CHECK(c.slot() == 1 && c.seq[0] == 3 && c.seq[1] == 2);
    CHECK(behind(UINT32_MAX, 0) && !behind(0, UINT32_MAX));
}

// One block, one deterministic poll at a time. link[w][r] carries
// w's push and r's reply. Control words survive across launches.
// r4d_archk_exchange and r4d_arw_exchange both serve requests while
// waiting for inbound data or acks. No assumptions about CPU timing.
template<int N>
struct Exchange {
    struct Link {
        Word flag = 0;
        Word data[2][2]{}, check[2][2]{};  // phase, parity
        Word ack[2]{};
        Tick rq[2]{};
    } link[N][N]{};
    struct Peer {
        bool arrived = false, checked = false, acked = false;
        Word mirror = 0, tries = 0, asked = 0, served = 0, missing = 0;
        Tick arrival = 0, last_rq = 0, last_repeat = 0, period = first_repeat;
    };
    struct Rank {
        Peer peer[N]{};
        int checked = 0, acked = 0;
        Tick start = 0, checked_at = 0;
        bool started = false, gone = false, done = false, fast = false;
    };
    std::array<Rank, N> ranks{};
    enum Fault { none, flag, check } fault = none;
    int reader = -1, source = -1;
    Counter count;
    bool second_due = false;
    Word seq = 0, slot = 0, phase = 0;

    bool complete() const {
        for (auto& r : ranks) if (!r.done) return false;
        return true;
    }
    bool commit() const { return complete() && fault == none && !second_due; }

    // TP2 uses s. TP4 one-shot uses 2s. The two-shot takes one
    // sequence and one parity across both hops (2s-1, 2s).
    bool begin(bool two_shot = false, Word hop = 0) {
        if (fault != none || (count.parity && !complete())) return false;
        if (hop > 1 || (hop == 1) != second_due || (two_shot && N != 4) ||
            (hop == 1 && !two_shot)) return false;
        second_due = two_shot && hop == 0;
        if (hop == 0) count.take(1);
        phase = hop;
        slot = count.slot();
        seq = N == 2 ? count.seq[0] : 2u * count.seq[0] - (two_shot ? 1u - phase : 0u);
        ranks = {};
        return true;
    }

    Word payload(int w) const { return 16u * seq + 1u + static_cast<Word>(w); }
    void push(int w, int r) {
        auto& x = link[w][r];
        x.data[phase][slot] = payload(w);
        x.check[phase][slot] = check_word(payload(w), seq);
    }
    void start(int w, Tick now = 0) {
        ranks[w].started = true;
        ranks[w].start = now;
        for (int r = 0; r < N; ++r) if (r != w) {
            push(w, r);
            link[w][r].flag = seq;
            ranks[w].peer[r].last_repeat = now;
        }
    }
    void start_all() { for (int i = 0; i < N; ++i) start(i); }

    void record(Fault kind, int r, int q) {
        if (fault == none) { fault = kind; reader = r; source = q; }
    }
    void poll(int r, Tick now) {
        auto& me = ranks[r];
        if (!me.started || me.done) return;
        const bool waiting = me.checked == N - 1;
        for (int q = 0; q < N; ++q) {
            if (q == r) continue;
            auto& p = me.peer[q];
            auto& in = link[q][r];
            auto& out = link[r][q];
            if (!p.arrived) {
                if (!behind(in.flag, seq)) {
                    p.arrived = true;
                } else if (now - me.start > (me.fast ? fast_limit : flag_limit)) {
                    record(flag, r, q);
                    me.fast = p.arrived = true;  // still check the bytes
                } else if (now - p.last_repeat > flag_repeat) {
                    out.flag = seq;
                    p.last_repeat = now;
                }
                if (p.arrived) p.arrival = now;
            }

            const Tick rq = out.rq[phase];
            const Word n = static_cast<Word>(rq);
            if ((rq >> 32) == seq && static_cast<std::int32_t>(n - p.served) > 0) {
                p.served = n;
                push(r, q);
            }
            if (waiting && !p.acked) {
                if (out.ack[phase] == seq || me.gone) {
                    p.acked = true;
                } else if (!behind(in.flag, seq + 1u) ||
                           now - me.checked_at > (me.fast ? fast_limit : ack_limit)) {
                    ++p.missing;  // lost ack is counted, not a data fault
                    p.acked = true;
                } else if (now - p.last_repeat > p.period) {
                    out.flag = in.ack[phase] = seq;
                    p.last_repeat = now;
                    p.period = std::min(max_repeat, 2 * p.period);
                }
                if (p.acked) ++me.acked;
            }
            if (!p.arrived || p.checked) continue;
            p.mirror = in.data[phase][slot];
            if (check_word(p.mirror, seq) != in.check[phase][slot]) {
                const Tick elapsed = now - p.arrival;
                ++p.tries;
                if (elapsed <= (me.fast ? fast_limit : check_limit)) {
                    if (p.tries < 2 || elapsed <= first_rq ||
                        (p.asked && now - p.last_rq <= next_rq)) continue;
                    if (p.asked < requests) {
                        p.last_rq = now;
                        in.rq[phase] = request(seq, ++p.asked);
                        continue;
                    }
                }
                record(check, r, q);
                me.gone = true;
            }
            in.ack[phase] = seq;  // also on give-up, to release the writer
            p.checked = true;
            if (++me.checked == N - 1) {
                me.checked_at = now;
                for (auto& other : me.peer) other.last_repeat = now;
            }
        }
        me.done = waiting && me.acked == N - 1;
    }
    void round(Tick now) { for (int r = 0; r < N; ++r) poll(r, now); }
};

template<int N>
void lag_and_retry() {
    Exchange<N> e;
    constexpr int last = N - 1;
    REQUIRE(e.begin());
    CHECK(e.seq == (N == 2 ? 1u : 2u) && e.slot == 1);
    for (int r = 0; r < last; ++r) e.start(r);
    e.round(0);
    e.round(flag_repeat + 1);
    for (int r = 0; r < last; ++r) {
        CHECK(e.ranks[r].checked == N - 2 && !e.ranks[r].done);
        CHECK(e.ranks[r].peer[last].asked == 0);
    }
    CHECK(!e.commit() && !e.begin());
    e.start(last, flag_repeat + 2);
    e.round(flag_repeat + 2);
    e.round(flag_repeat + 3);
    REQUIRE(e.commit());

    REQUIRE(e.begin());
    e.start_all();
    auto& x = e.link[last][0];
    auto& reader = e.ranks[0].peer[last];
    auto& writer = e.ranks[last].peer[0];
    x.data[0][e.slot] = 0;  // flag and check arrived, payload lost
    x.rq[0] = request(e.seq - 1, 9);
    e.round(0);
    e.round(first_rq);
    CHECK(writer.served == 0 && !reader.checked && reader.asked == 0);
    CHECK(!e.ranks[last].done && x.ack[0] != e.seq);
    e.poll(0, first_rq + 1);
    REQUIRE(x.rq[0] == request(e.seq, 1));
    x.rq[0] = 0;  // lose the first request too
    e.poll(last, first_rq + 1);
    const Tick next = first_rq + 1 + next_rq;
    e.round(next);
    REQUIRE(reader.asked == 1 && writer.served == 0);
    e.round(next + 1);
    REQUIRE(reader.asked == 2 && writer.served == 2 && !reader.checked);
    CHECK(x.data[0][e.slot] == e.payload(last));
    x.data[0][e.slot] = 0;  // neither the same nor an older request may re-push
    e.poll(last, next + 2);
    x.rq[0] = request(e.seq, 1);
    e.poll(last, next + 3);
    CHECK(x.data[0][e.slot] == 0 && writer.served == 2);
    e.round(next + next_rq + 2);
    REQUIRE(writer.served == 3);
    e.round(next + next_rq + 3);
    e.round(next + next_rq + 4);
    REQUIRE(e.commit());
    for (int r = 0; r < N; ++r)
        for (int q = 0; q < N; ++q) if (q != r) {
            CHECK(e.ranks[r].peer[q].mirror == e.payload(q));
            if (r != last || q != 0) CHECK(e.ranks[r].peer[q].served == 0);
        }
}

TEST(rank_transport_lag_stale_request_and_lost_delivery) {
    lag_and_retry<2>();
    lag_and_retry<4>();
}

template<int N>
void deadlines() {
    using E = Exchange<N>;
    constexpr int last = N - 1;
    E e;
    REQUIRE(e.begin());
    e.start_all();
    auto& x = e.link[last][0];
    x.data[0][e.slot] = 0;
    e.round(0);
    Tick now = first_rq + 1;
    for (Word n = 1; n <= requests; ++n, now += next_rq + 1) {
        e.round(now);
        REQUIRE(e.fault == E::none && e.ranks[last].peer[0].served == n);
        CHECK(x.ack[0] != e.seq && !e.commit());
        x.data[0][e.slot] = 0;  // no retry ever lands
    }
    e.round(now);
    CHECK(e.fault == E::check && e.reader == 0 && e.source == last);
    CHECK(e.ranks[0].peer[last].asked == requests && x.ack[0] == e.seq);
    e.round(now + 1);
    CHECK(e.complete() && !e.commit() && !e.begin());

    E fresh;
    REQUIRE(fresh.begin());
    fresh.start_all();
    fresh.round(0);
    fresh.round(1);
    CHECK(fresh.commit() && !e.commit());

    E slow;
    REQUIRE(slow.begin());
    slow.start_all();
    slow.link[last][0].data[0][slow.slot] = 0;
    slow.poll(0, 0);
    slow.poll(0, check_limit);
    CHECK(slow.fault == E::none);
    slow.poll(0, check_limit + 1);
    CHECK(slow.fault == E::check && slow.ranks[0].peer[last].asked == 1);

    E lost;
    REQUIRE(lost.begin());
    lost.start_all();
    lost.link[last][0].flag = 0;  // even matching bytes cannot clear a flag fault
    lost.poll(0, flag_limit);
    CHECK(lost.fault == E::none);
    lost.round(flag_limit + 1);
    lost.round(flag_limit + 2);
    CHECK(lost.fault == E::flag && lost.reader == 0 && lost.source == last);
    CHECK(lost.complete() && !lost.commit());
}

TEST(rank_transport_bounded_failure_and_fresh_recovery) {
    deadlines<2>();
    deadlines<4>();
}

template<int N>
void lost_ack() {
    for (bool advanced : {false, true}) {
        Exchange<N> e;
        REQUIRE(e.begin());
        e.start_all();
        e.round(0);
        e.link[0][1].ack[0] = e.seq - 1;
        e.round(first_repeat + 1);
        auto& p = e.ranks[0].peer[1];
        CHECK(!p.acked && p.period == 2 * first_repeat && !e.commit());
        e.round(ack_limit);
        CHECK(!p.acked);
        if (advanced) e.link[1][0].flag = e.seq + 1;
        e.round(advanced ? ack_limit : ack_limit + 1);
        CHECK(p.missing == 1 && e.commit());
    }
}

TEST(rank_transport_lost_ack_covered_by_progress_or_counted_timeout) {
    lost_ack<2>();
    lost_ack<4>();
}

TEST(rank_transport_wide_hops_keep_separate_checks_requests_and_acks) {
    Exchange<4> e;
    REQUIRE(e.begin(true));
    e.start_all();
    e.round(0);
    e.round(1);
    REQUIRE(e.complete() && !e.commit() && e.seq == 1 && e.slot == 1);
    CHECK(!e.begin());
    REQUIRE(e.begin(true, 1));
    REQUIRE(e.seq == 2 && e.slot == 1);
    e.start_all();
    auto& x = e.link[3][0];
    x.rq[0] = request(e.seq, 7);  // same value in the other phase
    x.ack[0] = e.seq;
    x.check[1][e.slot] = x.check[0][e.slot];
    e.round(0);
    e.round(first_rq + 1);
    CHECK(x.rq[1] == request(e.seq, 1) && e.ranks[3].peer[0].served == 1);
    CHECK(!e.ranks[3].done && x.ack[1] == 0);
    e.round(first_rq + 2);
    e.round(first_rq + 3);
    REQUIRE(e.commit() && x.ack[1] == e.seq);
    REQUIRE(e.begin());
    CHECK(e.seq == 4 && e.slot == 0);
}

}  // namespace

RAD_TEST_MAIN()
