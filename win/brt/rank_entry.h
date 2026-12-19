/* Private one-model Fleet process. Call once before Fleet can start a worker.
 * The launcher owns the independent ordered PCI selection and installs the
 * process-lifetime attempt monitor before bootstrap. No environment switch. */
#pragma once
#include <string>
#include <vector>

namespace brl::brt {
namespace rank_inputs { class Owner; }
[[nodiscard]] bool arm_threaded(std::vector<std::string> ordered_bdfs, rank_inputs::Owner* inputs);
}  // namespace brl::brt
