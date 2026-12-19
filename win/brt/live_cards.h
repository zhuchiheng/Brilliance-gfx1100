/* live_cards.h -- Brilliance Runtime (BRT) W2: the live card reading (LiveSource::read_cards) as a
 * pure adapter over a fakeable device probe.
 *
 * read_live_cards answers one CaptureAsk's cards from a CardProbe, the runtime's own answers behind
 * the smallest interface that can give them. It keeps nothing between calls, caches nothing, takes
 * no lock and makes no device call of its own, so win/tests drives it with a fake and the device
 * binding (W3) supplies the real probe through ProcessLiveSource. The reference path
 * (card_has_room in win/device/hipnative.cpp) is untouched.
 *
 * FRESH FOR EVERY REQUEST. Each call lists the runtime's devices again, reads the calling thread's
 * current device again and samples every asked card again. Nothing read for an earlier capture, a
 * plan or another call is used, and the answer carries exactly the ticket it was asked for.
 *
 * WHICH DEVICE IS AN ASKED CARD. A card is asked by PCI bus (CardRoom::card, pci-bus:N). It is
 * matched by its address, never by ordinal alone.
 *   - The probe lists every device's address as dev_pci_address spells it: "dddd:bb:dd.f" in hex,
 *     the HIP backend's "%04x:%02x:%02x.%x" (core/device/hip.cpp, d_pci_address). The list's index
 *     is the ordinal the probe switches to and samples.
 *   - Each address is parsed by read_card (brt/plan.h), the parser the dry plan reads every rank's
 *     address with, so a bus means the same here as there. pci-bus:N names domain 0 only: a device
 *     in another domain is never any asked card and is passed over.
 *   - An empty address (dev_pci_address's "" when the backend has none or the call failed) or one
 *     that does not parse could be any bus. The read then fails, whatever was asked: no asked card
 *     can be shown to be the only device on its bus.
 *   - An asked bus that no device names, or that two or more devices name (two functions or slots
 *     on one bus, or one address listed twice), fails the read. Nothing is guessed.
 *   - The ask must give each bus once, each 0-255, with a non-zero ticket. Any order is read (brt.h
 *     asks ascending; nothing here depends on it). The answer is in the ask's order. Only asked
 *     cards are touched: a device no asked bus names is neither switched to nor sampled.
 *
 * THE ROOM ON ONE CARD, as card_has_room (win/device/hipnative.cpp) decides it:
 *   - HIP: the free figure of hipMemGetInfo, which answers only for the calling thread's current
 *     device. It is sampled only while the card's device is current.
 *   - DXGI: this process's LOCAL-segment budget less its usage on the card's adapter. A budget of 0
 *     is no figure (card_has_room uses DXGI only when the budget is above 0). Usage at or above the
 *     budget is a budget already spent: Known 0, whatever HIP says, never Unknown.
 *   - The native probe brackets HIP with two LOCAL queries on the same verified adapter. The
 *     second follows any required restoration. Keep the minimum of all usable readings, even
 *     on first use. A missing sample removes only that figure. With none, room is Unknown: the host
 *     refuses it (unknown-vram) and never reads it as 0 or as room. This is where the reading is
 *     stricter than card_has_room, which lets an allocation through when no source answers.
 *   - A malformed figure fails the read: a value past a signed 64-bit byte count, HIP free above
 *     its total, or a HIP total of 0. A source that did not answer is not malformed; it is absent.
 *
 * NO ALLOCATION ROUNDING HERE. card_has_room rounds each allocation up to 2 MiB before comparing
 * it with the room. That rounding belongs to one allocation, not to the card: this reading reports
 * the room as read, to the byte, neither rounded down nor reduced by a unit. Whoever records a
 * reservation's committed VRAM (RankNeed::vram_committed) records each allocation's rounded size,
 * and the live room check at allocation time (card_has_room) still applies its own rounding.
 *
 * THE DEVICE SWITCH: THE CONTRACT WITH THE BINDING (W3).
 *   1. Before any switch, current_device reads the calling thread's current device (the original).
 *      If that fails, or names no listed device, the read fails before anything is switched or
 *      sampled.
 *   2. A card whose device is the original is sampled without a switch.
 *   3. Otherwise: set_current_device(card's device), then current_device must read that device (a
 *      switch that did not take would sample another card's free figure). Then HIP is sampled,
 *      then set_current_device(original), and current_device must read the original again. Every
 *      switch is restored before the next card is touched.
 *   4. A switch that fails or does not take fails the read, after the original is restored.
 *   5. A restoration that fails, or reads back as another device, fails the read even when every
 *      card was sampled. CardReadTrace::restore_failed is set and *why says so: the calling thread's
 *      current device is then UNKNOWN. The binding must not run device work on that thread as if
 *      the device were unchanged. It sets the device it needs itself, or fails the operation.
 *   6. An exception from the probe is caught. The original is restored as in 5 when a switch was
 *      outstanding before formatting any error. An allocation failure constructing a message
 *      can still propagate to the host after restoration was attempted.
 *   What the binding's probe must guarantee:
 *   - set_current_device and current_device act on the calling thread only (hipSetDevice and
 *     hipGetDevice do).
 *   - read_cards runs on the admitting thread, with the host's lock not held (brt.h).
 *   - One probe is not used by two threads at once.
 *   - dxgi_local and list_devices do not change the current device. Both LOCAL queries use the
 *     adapter verified during this enumeration, independently of HIP's current ordinal.
 *   - A failed runtime call leaves no sticky error behind (hipnative's clear_sticky), so a read that
 *     fails does not fail the next allocation.
 *   - Each figure is the runtime's answer now, never one cached by the probe.
 *
 * FAILURE. false with *why set, and *out reset to an empty LiveCards (ticket 0, no card), so no
 * partial reading can be mistaken for a capture. On true, out->ticket is the ask's ticket and
 * out->cards holds exactly the asked cards, in the ask's order, each Known or Unknown.
 *
 * Plain C++20: no HIP, no DXGI, no Windows header. The binding maps each probe call to the
 * existing API (W3):
 *   list_devices         hipGetDeviceCount and hipDeviceGetPCIBusId, then verify the adapter
 *   current_device       hipGetDevice
 *   set_current_device   hipSetDevice
 *   hip_mem_info_current hipMemGetInfo (the current device only)
 *   dxgi_local           IDXGIAdapter3::QueryVideoMemoryInfo on node zero of the verified
 *                        adapter, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, Budget and CurrentUsage
 */
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "brt/brt.h"

namespace brl::brt {

/* hipMemGetInfo on the calling thread's current device. answered false: the call failed or the
 * backend has no such figure. */
struct HipMemInfo {
    bool          answered = false;
    std::uint64_t free_bytes = 0;
    std::uint64_t total_bytes = 0;
};

/* DXGI_QUERY_VIDEO_MEMORY_INFO for the LOCAL segment group: this process's budget and current usage
 * on the device's adapter. answered false: no adapter was found for the device, or the query
 * failed. */
struct DxgiLocal {
    bool          answered = false;
    std::uint64_t budget = 0;
    std::uint64_t usage = 0;
};

/* Raw figures in acquisition order for one card. Each DXGI pair stands on its own. */
struct CardSamples {
    DxgiLocal  dxgi_before;
    HipMemInfo hip;
    DxgiLocal  dxgi_after;
};

/* The runtime's answers, one call each, read now. The binding supplies the real one (W3); win/tests
 * a fake. Every method may fail (false with *why, or answered false) or throw. */
class CardProbe {
public:
    virtual ~CardProbe() = default;
    /* Every device the runtime lists, in ordinal order, each its dev_pci_address ("" when it has
     * none). */
    virtual bool list_devices(std::vector<std::string>* pci, std::string* why) = 0;
    /* The calling thread's current device. */
    virtual bool current_device(int* device, std::string* why) = 0;
    /* Makes `device` the calling thread's current device. */
    virtual bool set_current_device(int device, std::string* why) = 0;
    /* hipMemGetInfo, which answers for the calling thread's current device only. */
    virtual HipMemInfo hip_mem_info_current() = 0;
    /* DXGI's LOCAL budget and usage for `device`'s adapter; changes no current device. */
    virtual DxgiLocal dxgi_local(int device) = 0;
    /* The private native binding opts in. Other probes keep one LOCAL read per card. */
    virtual bool resample_dxgi_after_hip() const noexcept { return false; }
};

/* What one read did, for the binding and tests. Reset at every call. */
struct CardReadTrace {
    int              original_device = -1;   /* the current device found first; -1 not read */
    int              switches = 0;           /* set_current_device calls to an asked card's device */
    int              restores = 0;           /* set_current_device calls back to the original */
    bool             restore_failed = false; /* the thread's current device is unknown (contract 5) */
    std::vector<int> devices;                /* on success, the ordinal each card was read from */
    std::vector<CardSamples> samples;        /* resampling probes only, in devices order on success */
};

/* One card's room from its two sources, as the header describes: the lower of the figures that
 * answered, a spent budget Known 0, neither Unknown. false with *why for a malformed figure. Pure. */
bool live_card_room(const HipMemInfo& hip, const DxgiLocal& dx, rad::hb::Bytes* room, std::string* why);

/* LiveSource::read_cards for `ask`, through `probe`. See the header for every rule. */
bool read_live_cards(CardProbe& probe, const CaptureAsk& ask, LiveCards* out, std::string* why,
                     CardReadTrace* trace = nullptr);

}  // namespace brl::brt
