#include "rad_test.h"
#include "oracle/host_budget_legacy.h"
#include "util/json.h"

#include <cmath>
#include <fstream>

TEST(logged_host_pin_limits) {
    constexpr auto gib = legacy::ppc::kGiB;
    for (const auto* path : {"red.json", "issue23.json"}) {
        std::ifstream input(path);
        REQUIRE(input.good());
        const auto machine = rad::Json::parse(input);
        const auto total = static_cast<int64_t>(machine.at("usable_gib").get<double>() * gib);
        const auto measured = static_cast<int64_t>(machine.at("budget_gib").get<double>() * gib);
        const auto& readings = machine.at("readings");
        REQUIRE(!readings.empty());
        for (const auto& reading : readings) {
            const int visible = reading.at("visible").get<int>();
            const auto limit = legacy::process_pin_limit(measured, total, visible, nullptr).limit;
            CHECK(std::abs(limit - reading.at("limit_gib").get<double>() * gib) <= 0.01 * gib);
            CHECK(std::abs(legacy::planner_cap(limit) - reading.at("planner_gib").get<double>() * gib) <= 0.01 * gib);
            CHECK_EQ(legacy::advise(measured, total, visible, nullptr).one_cap, limit);
            CHECK_EQ(legacy::ppc::one_process_cap(measured, visible), limit);
            CHECK_EQ(legacy::fleet_budget(total, INT64_MAX, 0, limit), std::min(total / 4 * 3, limit));
        }
    }
}

RAD_TEST_MAIN()
