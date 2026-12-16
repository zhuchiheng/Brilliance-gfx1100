#pragma once

#include "../../core/device/host_budget.h"

namespace rad::hb {

void set_pin_inputs(Snapshot& snapshot, const std::vector<int64_t>& raw_budgets, const char* override_gib);
Cap planning_cap(const Snapshot&, const Policy& = {});
Budget budget(const Snapshot&, const Charges&, const Policy& = {});
Verdict admit(const Snapshot&, const Charges&, const Policy& = {});
Verdict admit_pin(const Snapshot&, const Charges&, const Policy& = {});
Bytes fleet_budget(Bytes host, Bytes cgroup, int64_t configured_mib, Bytes pin_limit);
Bytes fleet_room(Bytes capacity, int64_t held, Bytes available, int64_t reserved, const Policy& = {});

struct RankCharges { Charges c; Bytes proc_pin_cap; };
struct JobVerdict { bool ok; Reason why; int rank; Bytes max_equal_pool; std::string text; };
JobVerdict admit_job(const std::vector<RankCharges>& ranks, int64_t shared, Bytes job_limit,
                     Bytes agreed_avail, const Policy& = {});
Bytes job_default_limit(Bytes sum_caps, Bytes avail, int64_t pageable, const Policy& = {});

}
