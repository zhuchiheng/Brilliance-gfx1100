#pragma once

#include "host_budget.h"

namespace rad::hb {

bool read_machine(MachineInfo& machine);
Snapshot probe(int visible, int selected);
Snapshot probe(int visible, int selected, const std::vector<int64_t>& matched_budgets, const char* override_gib);

}
