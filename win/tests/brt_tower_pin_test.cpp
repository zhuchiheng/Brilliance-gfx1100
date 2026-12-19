/* W5 CPU only. Two tiny metadata tables, opaque address tokens, no backend. */
#include "rad_test.h"
#include "device/tower_pin.h"

#include <map>
#include <unordered_map>

namespace {
namespace pin = rad::tower_pin;
struct Row {
    int64_t bytes;
    int kind, owner;
    uint64_t serial;
};

struct Pins {
    char token[2]{};
    pin::Ticket t{token, 4096, RAD_MEM_HOST_MAPPED, 7, 19};
    std::mutex mu;
    std::unordered_map<void*, Row> ledger;
    std::map<uintptr_t, Row> native;
    int active = 7, calls = 0;
    int64_t credited = 0;
    bool view = false, reuse = false;
    pin::Result status = pin::Result::Unverified;

    Pins() { publish(t.serial); }
    void publish(uint64_t serial) {
        const Row row{t.bytes, t.kind, t.owner, serial};
        ledger.emplace(t.base, row);
        native.emplace(reinterpret_cast<uintptr_t>(t.base), row);
    }
    bool drop() {
        return pin::retire(ledger, mu, t, active, [&](const pin::Ticket& requested) {
            if (!pin::take(native, requested, active, view)) return pin::Result::Unverified;
            ++calls;
            if (reuse) publish(requested.serial + 1); // before the old completion
            return status;
        }, [&](int64_t bytes) { credited += bytes; });
    }
};

TEST(tower_pin_exact_identity_in_both_indexes) {
    auto refuse = [](auto change) {
        for (bool at_native : {false, true}) {
            Pins p;
            p.status = pin::Result::Released;
            change(at_native ? p.native.begin()->second : p.ledger.begin()->second);
            CHECK(!p.drop());
            CHECK(p.calls == 0 && p.credited == 0);
            CHECK(p.native.size() == 1);
        }
    };
    refuse([](Row& r) { ++r.serial; });
    refuse([](Row& r) { r.serial = 0; });
    refuse([](Row& r) { ++r.owner; });
    refuse([](Row& r) { ++r.bytes; });
    refuse([](Row& r) { r.kind = RAD_MEM_HOST_PINNED; });
}

TEST(tower_pin_no_proof_from_absence_or_views) {
    auto refuse = [](auto change) {
        Pins p;
        p.status = pin::Result::Released;
        change(p);
        CHECK(!p.drop());
        CHECK(p.calls == 0 && p.credited == 0);
    };
    refuse([](Pins& p) { p.ledger.clear(); });
    refuse([](Pins& p) { p.native.clear(); });
    refuse([](Pins& p) {
        auto row = p.native.extract(p.native.begin());
        row.key() = reinterpret_cast<uintptr_t>(p.token + 1);
        p.native.insert(std::move(row));
    });
    refuse([](Pins& p) { p.view = true; });
    refuse([](Pins& p) { ++p.active; });
    refuse([](Pins& p) { p.t.owner = p.active = 0; });
    refuse([](Pins& p) { p.t.base = nullptr; });
    refuse([](Pins& p) { p.t.base = p.token + 1; });
    refuse([](Pins& p) { p.t.serial = 0; });
    refuse([](Pins& p) { p.t.bytes = 0; });
    refuse([](Pins& p) { p.t.kind = RAD_MEM_DEVICE; });
}

TEST(tower_pin_matching_ordinary_metadata_is_insufficient) {
    Pins p;
    p.status = pin::Result::Released;
    p.t.serial = p.ledger.begin()->second.serial = p.native.begin()->second.serial = 0;
    CHECK(!p.drop());
    CHECK(p.calls == 0 && p.credited == 0);
    Pins ownerless;
    ownerless.status = pin::Result::Released;
    ownerless.active = ownerless.t.owner = 0;
    ownerless.ledger.begin()->second.owner = ownerless.native.begin()->second.owner = 0;
    CHECK(!ownerless.drop());
    CHECK(ownerless.calls == 0 && ownerless.credited == 0);
}

TEST(tower_pin_consumed_is_not_released) {
    Pins p;
    CHECK(!p.drop());
    CHECK(p.ledger.empty() && p.native.empty());
    p.status = pin::Result::Released;
    CHECK(!p.drop());
    CHECK(p.calls == 1 && p.credited == 0);
}

TEST(tower_pin_only_credit_the_completed_generation_once) {
    Pins p;
    p.status = pin::Result::Released;
    p.reuse = true;
    REQUIRE(p.drop());
    CHECK(p.calls == 1 && p.credited == p.t.bytes);
    CHECK(!p.drop()); // stale receipt against the same address, owner, kind and size
    CHECK(p.calls == 1 && p.credited == p.t.bytes);
    REQUIRE(p.ledger.size() == 1 && p.native.size() == 1);
    CHECK(p.ledger.begin()->second.serial == p.t.serial + 1);
    CHECK(p.native.begin()->second.serial == p.t.serial + 1);
}
} // namespace
