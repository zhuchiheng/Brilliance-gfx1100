#pragma once

#include <cstdint>

namespace rad {

/* Loader transients and system slack counted beside the pools and the store: the relayout pool's
 * staged inputs and outputs (Engine::kRefillHost, 4 GiB), the sweep's ring (1 GiB), and what the
 * engine and the driver allocate unpooled. The design's planning figure (ds41-research §3). */
constexpr int64_t kHostMiscAllowance = (int64_t)8 << 30;

namespace hb {

constexpr int64_t kDefaultHostFloor = (int64_t)6 << 30;

struct Policy {
    int64_t pin_margin = int64_t{2} << 30;
    int64_t staging_reserve = int64_t{1} << 30;
    int64_t floor = kDefaultHostFloor;
    int64_t phys_reserve = int64_t{1} << 30;
    int64_t fleet_floor = int64_t{8} << 30;
};

}
}
