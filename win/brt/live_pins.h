/* live_pins.h -- Brilliance Runtime (BRT W2): LiveSource::read_pins's figures from the native
 * backend's pin account, private to the engine like brt.h.
 *
 * A device binding's read_pins (brt.h, LiveSource) calls read_live_pins with the ask it was given.
 * Nothing calls it yet: no LiveSource is bound in production (W3), and this header changes no
 * admission, guard, ledger, allowance or startup step.
 *
 * WHAT IT READS. rad::device_pin_counters() (win/device/pin_snapshot.h): PinLedger::engine and
 * PinLedger::lib, copied together under the native backend's pin lock, only when the selected
 * backend is the native one. Each call reads anew; nothing is cached between captures.
 *
 * WHAT IT REPORTS, into LivePins for exactly the ask's ticket:
 *   engine  Known(PinLedger::engine), the raw figure
 *   lib     Known(PinLedger::lib), the raw REPORTED figure: never less the allowance (the ledger
 *           charges lib in full and runs the allowance rule itself, Ledger::reserve), never
 *           rounded, never estimated. lib == 0 means no library has reported a pin. It is not a
 *           measurement and claims no coverage of libr4d's host or section mailboxes, which pin
 *           through HIP directly and are reported by nothing today (ledger.h, "sections" and
 *           "external"); only the live pin path's allowance stands for them.
 * and, when the counters were not read from the active native backend (no backend selected yet,
 * the host backend, a build without HIP), engine and lib both Unknown with the ticket set: never a
 * made-up 0. Host::admit_live then refuses with unknown-pins, as brt.h's read_pins contract says.
 *
 * REFUSED (false, *why set; Host::admit_live refuses capture-failed): no ask ticket (id 0), no
 * output, or a malformed account from the active backend: a negative engine or lib, or an
 * allowance other than kPinMarginBytes, the one the ledger's allowance rule assumes. On refusal
 * *out is left with no figure (Unknown) and no ticket.
 *
 * Fakeable: read_live_pins takes the counter read as a callable, so win/tests hand it scripted
 * readings with no GPU and no backend. Plain C++20, no HIP. */
#pragma once

#include <string>
#include <utility>

#include "brt/brt.h"
#include "device/pin_cap.h"
#include "device/pin_snapshot.h"

namespace brl::brt {

/* The pure step: one raw account, already read, into the LivePins for `ask`. */
inline bool live_pins_from(const CaptureAsk& ask, const rad::PinCounters& raw, LivePins* out, std::string* why) {
    auto refuse = [&](std::string text) {
        if (out) *out = LivePins{};
        if (why) *why = std::move(text);
        return false;
    };
    if (!out) return refuse("no LivePins to fill");
    if (ask.ticket.id == 0) return refuse("the ask carries no capture ticket; pins are read only for a capture");
    if (!raw.active) {
        /* Nothing was read: the figures are not known, and are never read as 0. */
        *out = LivePins{};
        out->ticket = ask.ticket;
        return true;
    }
    if (raw.engine < 0)
        return refuse("the native backend's engine pin count reads " + std::to_string(raw.engine) +
                      "; a pin count is never negative");
    if (raw.lib < 0)
        return refuse("the native backend's library pin count reads " + std::to_string(raw.lib) +
                      "; a pin count is never negative");
    if (raw.allowance != rad::kPinMarginBytes)
        return refuse("the native backend's pin allowance reads " + std::to_string(raw.allowance) +
                      ", not the " + std::to_string(rad::kPinMarginBytes) +
                      " bytes the ledger's allowance rule assumes");
    out->ticket = ask.ticket;
    out->engine = rad::hb::Bytes::known(raw.engine);   /* >= 0 checked above: known() clamps nothing here */
    out->lib = rad::hb::Bytes::known(raw.lib);
    return true;
}

/* One reading for one capture: `read` is called exactly once, now, and not at all for an ask with
 * no ticket or no output (live_pins_from refuses those without needing a reading). */
template<class Read>
bool read_live_pins(const CaptureAsk& ask, LivePins* out, std::string* why, Read&& read) {
    if (!out || ask.ticket.id == 0) return live_pins_from(ask, rad::PinCounters{}, out, why);
    const rad::PinCounters raw = std::forward<Read>(read)();
    return live_pins_from(ask, raw, out, why);
}

/* The production reading: the selected backend's own account (core/device/dispatch.cpp). */
inline bool read_live_pins(const CaptureAsk& ask, LivePins* out, std::string* why) {
    return read_live_pins(ask, out, why, [] { return rad::device_pin_counters(); });
}

}  // namespace brl::brt
