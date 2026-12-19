#include "brt/device_binding.h"
#include "brt/brt.h"
#include "brt/runtime.h"
#include "device/device.h"
#include "rad_internal.h"
#include <atomic>
#include <cstdlib>

namespace brl::brt {
namespace {
std::atomic<const DeviceBinding*> published{nullptr};
enum class DeviceRequest { Automatic, Host, Binding };
std::atomic<DeviceRequest> request{DeviceRequest::Automatic};

DeviceBinding bind() {
    device_gate();
    const auto mode = request.exchange(DeviceRequest::Binding);
#if defined(RAD_HAVE_HIP) && RAD_HAVE_HIP
    static rad::DeviceBackend gpu{};
    if (mode != DeviceRequest::Host && rad::brt_bind_hip(gpu)) {
        RAD_INFO("device: Brilliance Runtime (brt-hip), %d visible device(s)", gpu.count());
        return {&gpu, true};
    }
#else
    (void)mode;
#endif
    RAD_INFO("device: Brilliance Runtime (host)");
    return {rad::host_backend(), false};
}
}  // namespace

void require_host() {
    auto expected = DeviceRequest::Automatic;
    if (!request.compare_exchange_strong(expected, DeviceRequest::Host) && expected == DeviceRequest::Binding) {
        if (device().gpu) {
            RAD_ERR("Brilliance Runtime: host-only request after GPU initialization");
            std::_Exit(2);
        }
    }
}

const DeviceBinding& device() {
    static const DeviceBinding binding = bind();
    static const bool ready = (published.store(&binding, std::memory_order_release), true);
    (void)ready;
    return binding;
}

const DeviceBinding* bound_device() { return published.load(std::memory_order_acquire); }

bool EngineSession::open(int owner) {
    if (owner <= 0) return false;
    if (id_) return owner_ == owner && host_->state() == State::Running;
    host_ = process_host();
    // Standalone engine fixtures do not own a process host. Production
    // entries bootstrap at process start, including services and ranks.
    if (!host_) return !runtime_detail::process_stop_requested();
    std::string why;
    id_ = host_->open_session(&why);
    if (!id_) {
        RAD_ERR("Brilliance Runtime: engine %d refused: %s", owner, why.c_str());
        return false;
    }
    owner_ = owner;
    RAD_INFO("Brilliance Runtime: engine %d opened session %llu", owner_, (unsigned long long)id_);
    return true;
}

EngineSession::~EngineSession() {
    if (!id_) return;
    if (!host_->close_session(id_)) {
        RAD_ERR("Brilliance Runtime: engine %d could not close session %llu", owner_, (unsigned long long)id_);
        return;
    }
    RAD_INFO("Brilliance Runtime: engine %d closed session %llu", owner_, (unsigned long long)id_);
}
}  // namespace brl::brt
