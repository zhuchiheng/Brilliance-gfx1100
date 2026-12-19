#pragma once

#include "host_policy.h"

#include <string>
#include <vector>

namespace rad::hb {

enum class State : uint8_t { Known, Unknown, Unbounded };

struct Bytes {
    State state = State::Unknown;
    int64_t v = 0;
    static constexpr Bytes known(int64_t value) { return {State::Known, value > 0 ? value : 0}; }
    static constexpr Bytes unknown() { return {}; }
    static constexpr Bytes unbounded() { return {State::Unbounded}; }
    bool operator==(const Bytes&) const = default;
};

Bytes min(Bytes left, Bytes right);
Bytes less(Bytes room, int64_t cost);
int64_t to_legacy_cap(Bytes value);
Bytes from_pin_limit(int64_t value);
constexpr Bytes reading(int64_t value) { return value < 0 ? Bytes::unknown() : Bytes::known(value); }
bool fits(Bytes room, int64_t held, int64_t still, int64_t need);

enum class Reason : uint8_t {
    None, ProcPinCap, PinOverride, JobPinLimit, HostFloor, Commit, JobObject,
    PhysicalNow, UnknownRam, UnknownBudget, NoDevices
};
const char* reason_code(Reason reason);
std::string refusal(Reason reason, const std::string& detail);
struct Cap { Bytes bytes; Reason reason; };

struct CardInfo {
    std::string name;
    int64_t     vram = 0;              /* dedicated video memory */
    int64_t     shared = 0;            /* the shared-memory budget (DXGI non-local segment) */
    bool        shared_from_formula = false;   /* WDDM's fallback: half of RAM */
    int         bus = -1;              /* PCI bus, -1 unknown */
    int         pci_slot = -1, pci_function = -1;   /* PCI device (0-31) and function (0-7), -1 unknown */
    uint64_t    luid = 0;
    bool        integrated = false;
    uint32_t    vendor = 0, device = 0;
    /* The DXGI local segment as Windows reports it to the reading process: that process's budget and its
     * own usage, -1 when not read. Neither is the card's physical VRAM, its free space, or another
     * process's usage. */
    int64_t     local_budget = -1, local_usage = -1;
    /* Dedicated memory every other process holds on the card (Windows' GPU process counters), -1 not read;
     * 0 is a reading. Only `radiance --machine-report --json` fills it, never machine_read. */
    int64_t     others_vram = -1;
};
struct MachineInfo {
    int64_t ram_total = -1, ram_avail = -1;
    std::vector<CardInfo> cards;       /* every hardware adapter DXGI lists */
    /* System-clock Unix milliseconds just before and just after the reading, -1 when not taken. */
    int64_t read_from_unix_ms = -1, read_to_unix_ms = -1;
    int64_t others_from_unix_ms = -1, others_to_unix_ms = -1;   /* around the others_vram reading */
};

struct Snapshot {
    uint64_t taken_ns = 0;
    int visible = 0, selected = 0;
    Bytes shared_budget;
    bool budget_from_formula = false;
    Bytes ram_total, ram_avail, commit_avail, job_object;
    int64_t process_commit = -1;
    int64_t pin_override = 0;
    bool pin_override_invalid = false;
};

struct Charges {
    int64_t pinned_now = 0, lib_pinned = 0, pins_still = 0, pins_new = 0;
    int64_t pageable_new = 0, misc = 0, vram_commit = 0;
    bool count_staging = true;
};

struct Budget {
    Bytes proc_pin_cap, pin_room, host_room, commit_room, job_object_room, admissible_pins;
    Reason limiting = Reason::None;
};

struct Verdict { bool ok; Reason why; std::string text; Budget b; };
Verdict admit_capped(const Snapshot&, const Charges&, Cap, const Policy& = {});

}
