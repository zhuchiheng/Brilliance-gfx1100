#pragma once
#include <cstdint>
namespace rad { struct DeviceBackend; }
namespace brl::brt {
// Accounting may observe the immutable process binding without starting HIP.
struct DeviceBinding {
    const rad::DeviceBackend* ops;
    bool gpu;
};
void require_host();
const DeviceBinding& device();
const DeviceBinding* bound_device();
inline const rad::DeviceBackend* bound_ops() {
    const auto* b = bound_device();
    return b ? b->ops : nullptr;
}
// The first Engine member is the last to leave, including failed starts.
// No reused session id across model switches or concurrent Fleet engines.
class Host;
class EngineSession {
public:
    EngineSession() = default;
    EngineSession(const EngineSession&) = delete;
    EngineSession& operator=(const EngineSession&) = delete;
    ~EngineSession();
    bool open(int owner);
private:
    Host* host_ = nullptr;
    std::uint64_t id_ = 0;
    int owner_ = 0;
};
}  // namespace brl::brt
