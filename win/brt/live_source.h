/* live_source.h -- Brilliance Runtime (BRT) W2: the one concrete LiveSource (brt.h) for
 * Host::admit_live, composed from the four existing readers and nothing else.
 *
 *   read_machine   read_live_machine (live_machine.h): the process's pin inputs as given, every
 *                  dynamic field read now through a MachineOs (WindowsMachineOs by default)
 *   read_pins      read_live_pins (live_pins.h): the native backend's PinLedger, read now through a
 *                  PinCounterPort (rad::device_pin_counters by default)
 *   read_job_room  read_live_job_room (live_job_room.h): the linked PPC job's pin room, read now
 *                  through a JobLedgerPort (linked_job_ledger() by default)
 *   read_cards     read_live_cards (live_cards.h): the asked buses through an explicit CardProbe,
 *                  which the device binding (W3) supplies; none is made here
 *
 * Each method forwards the host's ask to its reader unchanged and returns the reader's answer
 * unchanged. Every rule -- the ticket stamp, a zero ticket refused, Unknown never read as 0 or as
 * unbounded, the bus-by-address match, the device switch and its restoration, the job ledger's
 * double probe, the pin allowance check -- is the reader's, and every verdict on the readings is
 * Host::admit_live's and the ledger's. This file decides nothing and adds no refusal of its own
 * beyond naming a seam that is not bound.
 *
 * FIXED AND READ NOW. Two inputs are fixed for the process and given to the constructor, because
 * reading them here would reach the device (both go through dispatch's dev(), which selects the
 * backend): the process's pin inputs (rad::device_pin_snapshot(), which read_live_machine keeps
 * field by field and validates on every call) and the pool backing (pool_backing_from_vmem of
 * VMem::supported(), as admit_pool_commit reads it; Unknown when the binding cannot say). The
 * binding reads both once, after the device is selected. Everything else is read again on every
 * call, through the readers, for exactly the ask given: the source keeps no reading, no ticket and
 * no figure between calls.
 *
 * NO DEVICE CALL. Constructing the source calls nothing. Its defaults make no device call either:
 * WindowsMachineOs asks only the operating system, device_pin_counters never selects a backend or
 * reaches the gate, and the job ledger is atomic loads in shared memory. The only device work is
 * the CardProbe's, and only for a capture that asks a card: a request that commits no VRAM is never
 * asked for cards (Host::admit_live does not call read_cards for an empty ask, and read_live_cards
 * touches no probe for one). Without a probe (nullptr, before W3 binds one) an ask for any card
 * fails the cards reading (capture-failed); an ask for none still captures.
 *
 * STATE. None of its own: no lock, no cache, no counter, no per-session record. The members are the
 * fixed inputs above and non-owning pointers to the readers' seams. Whatever state there is lives in
 * those seams (the calling thread's current device in the CardProbe) and is theirs to keep.
 *
 * FAILED RESTORATION. When read_live_cards cannot restore the calling thread's current device
 * (live_cards.h, contract 5), Host::admit_live refuses capture-failed on the cards reading with
 * "now unknown" in its text, and the CardReadTrace given to the constructor (if any) has
 * restore_failed set. The binding passes a trace and checks it after every admit_live that
 * refused on the cards: with restore_failed it must not run device work on that thread as if the
 * device were unchanged; it sets the device it needs itself or fails the operation. The trace is
 * written only by a cards reading: after a call that read no card it is as the caller left it, so
 * the caller gives a fresh one (CardReadTrace{}) for each call.
 *
 * LIFETIME AND THREADS.
 *   - Scope one source to one Host::admit_live call: make it on the admitting thread just before
 *     the call and let it go after. Host::admit_live keeps no reference to it once it returns.
 *   - The CardProbe, the MachineOs, the trace and each port's ctx are borrowed: each must outlive
 *     every call made through the source. Nothing is owned or freed here.
 *   - The host calls the readers without its lock (brt.h), on the admitting thread, so the CardProbe
 *     switches that thread's current device and restores it. A probe and its trace must not be used
 *     by two threads at once (live_cards.h); separate admitting threads use separate sources,
 *     probes and traces.
 *   - NO ADMISSION CONCURRENT WITH SHUTDOWN. The host refuses an admit_live that starts after
 *     Host::stop (not-running) before reading anything, and refuses one whose host stopped during
 *     its capture. It cannot make the readers safe against the process tearing down under them: the
 *     job link is closed at static destruction (live_job_room.h) and the HIP runtime behind the
 *     probe may unload. The binding finishes or joins every admitting call before process_stop()
 *     and process exit, and never admits from a destructor or an exit handler.
 *
 * Private to the engine like brt.h: no plugin, export or ABI sees it. Plain C++20, no HIP; header
 * only. The Windows rad_core target already carries the readers through brl_brt.
 * W3 supplies the device probe and owns shutdown ordering. */
#pragma once

#include <string>
#include <vector>

#include "brt/runtime.h"
#include "brt/live_cards.h"
#include "brt/live_job_room.h"
#include "brt/live_machine.h"
#include "brt/live_pins.h"
#include "device/pin_snapshot.h"

namespace brl::brt {

/* Where read_pins's counters come from: `read` is called with `ctx` once per capture, with no lock
 * held, as JobLedgerPort is. */
struct PinCounterPort {
    rad::PinCounters (*read)(void* ctx) = nullptr;
    void* ctx = nullptr;
};

namespace live_source_detail {
inline rad::PinCounters read_native(void*) { return rad::device_pin_counters(); }
}  // namespace live_source_detail

/* The production port: the selected backend's own account, as read_live_pins's production overload
 * reads it. */
inline PinCounterPort native_pin_counters() { return PinCounterPort{&live_source_detail::read_native, nullptr}; }

/* The readers' seams other than the cards. The defaults are the real ones; win/tests replaces each. */
struct LiveReaders {
    MachineOs*     os = nullptr;                   /* nullptr: WindowsMachineOs, made per call */
    PinCounterPort pins = native_pin_counters();
    JobLedgerPort  job = linked_job_ledger();
};

class ProcessLiveSource final : public runtime_detail::OrderedSource {
public:
    /* `process`: the process's pin inputs (copied; fixed for the process). `backing`: the pool
     * backing the binding probed (Unknown when it cannot say). `cards`: the binding's CardProbe, or
     * nullptr until one is bound. `card_trace`: where a cards reading reports what it did, or
     * nullptr. None of them is read or called here. */
    ProcessLiveSource(const rad::hb::Snapshot& process, PoolBacking backing, CardProbe* cards,
                      CardReadTrace* card_trace = nullptr, const LiveReaders& readers = {})
        : ProcessLiveSource(runtime_detail::ReadOrder::HostFirst, process, backing, cards, card_trace, readers) {}

    ProcessLiveSource(const ProcessLiveSource&) = delete;
    ProcessLiveSource& operator=(const ProcessLiveSource&) = delete;

    bool read_machine(const CaptureAsk& ask, LiveMachine* out, std::string* why) override {
#if defined(_WIN32)
        WindowsMachineOs windows;   /* stateless: made where it is needed (live_machine.h) */
        MachineOs& os = readers_.os ? *readers_.os : windows;
#else
        if (!readers_.os) return unbound(why, "no machine reader is bound (WindowsMachineOs is Windows only)");
        MachineOs& os = *readers_.os;
#endif
        return read_live_machine(ask, process_, backing_, os, out, why);
    }

    bool read_pins(const CaptureAsk& ask, LivePins* out, std::string* why) override {
        if (!readers_.pins.read) return unbound(why, "no pin-counter port is bound");
        const PinCounterPort port = readers_.pins;
        return read_live_pins(ask, out, why, [port] { return port.read(port.ctx); });
    }

    bool read_job_room(const CaptureAsk& ask, LiveJobRoom* out, std::string* why) override {
        return read_live_job_room(ask, out, why, readers_.job);
    }

    bool read_cards(const CaptureAsk& ask, LiveCards* out, std::string* why) override {
        NoCardProbe none;   /* stands in until W3 binds a probe: every call fails, nothing is touched */
        return read_live_cards(cards_ ? *cards_ : none, ask, out, why, trace_);
    }

private:
    /* Only the native binding can request cards before the host readings. */
    friend class NativeCardProbe;
    ProcessLiveSource(runtime_detail::ReadOrder read_order, const rad::hb::Snapshot& process, PoolBacking backing,
                      CardProbe* cards, CardReadTrace* card_trace, const LiveReaders& readers)
        : OrderedSource(read_order), process_(process), backing_(backing), cards_(cards), trace_(card_trace),
          readers_(readers) {}

    static bool unbound(std::string* why, const char* text) {
        if (why) *why = text;
        return false;
    }

    /* No probe bound. read_live_cards answers an ask for no card without calling it, and fails an
     * ask for any card at the device list, before anything is switched or sampled. */
    class NoCardProbe final : public CardProbe {
    public:
        bool list_devices(std::vector<std::string>*, std::string* why) override {
            return unbound(why, "no card probe is bound; the device binding (W3) supplies one");
        }
        bool current_device(int*, std::string* why) override { return unbound(why, "no card probe is bound"); }
        bool set_current_device(int, std::string* why) override { return unbound(why, "no card probe is bound"); }
        HipMemInfo hip_mem_info_current() override { return {}; }
        DxgiLocal dxgi_local(int) override { return {}; }
    };

    const rad::hb::Snapshot process_;
    const PoolBacking       backing_;
    CardProbe* const        cards_;
    CardReadTrace* const    trace_;
    const LiveReaders       readers_;
};

}  // namespace brl::brt
