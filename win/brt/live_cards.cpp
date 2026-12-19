/* live_cards.cpp -- BRT W2: the live card reading as a pure adapter (live_cards.h). No HIP, no
 * DXGI, no Windows header: every device answer comes through CardProbe. */
#include "brt/live_cards.h"
#include "brt/plan.h"   /* read_card: the one strict PCI address parser */

#include <climits>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <initializer_list>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace brl::brt {

namespace {

constexpr std::uint64_t kMaxFigure = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
constexpr int kMaxBus = 255;   /* read_card takes two hex digits */

std::string bus_name(int bus) { return "pci-bus:" + std::to_string(bus); }
std::string dev_name(int dev) { return "device " + std::to_string(dev); }
std::string colon(const std::string& e) { return e.empty() ? std::string() : ": " + e; }
std::size_t at(int i) { return static_cast<std::size_t>(i); }

bool sample_room(const CardSamples& sample, rad::hb::Bytes* room, std::string* why) {
    auto bad = [&](std::string text) {
        if (why) *why = std::move(text);
        return false;
    };
    if (!room) return bad("no place for the room");
    rad::hb::Bytes r = rad::hb::Bytes::unknown();
    const auto& hip = sample.hip;
    if (hip.answered) {
        if (hip.free_bytes > kMaxFigure || hip.total_bytes > kMaxFigure)
            return bad("HIP's free or total figure (" + std::to_string(hip.free_bytes) + " of " +
                       std::to_string(hip.total_bytes) + ") is past a signed 64-bit byte count");
        if (hip.total_bytes == 0) return bad("HIP reports a card with no memory (total 0)");
        if (hip.free_bytes > hip.total_bytes)
            return bad("HIP reports " + std::to_string(hip.free_bytes) + " bytes free of " +
                       std::to_string(hip.total_bytes));
        r = rad::hb::Bytes::known(static_cast<std::int64_t>(hip.free_bytes));
    }
    for (const auto& dx : {sample.dxgi_before, sample.dxgi_after}) {
        if (!dx.answered) continue;
        if (dx.budget > kMaxFigure || dx.usage > kMaxFigure)
            return bad("DXGI's budget or usage (" + std::to_string(dx.budget) + ", " + std::to_string(dx.usage) +
                       ") is past a signed 64-bit byte count");
        if (dx.budget > 0) {   /* a budget of 0 is no figure, as card_has_room reads it */
            /* Spent or overdrawn is a reading: Known 0, never Unknown, whatever HIP says. */
            const std::int64_t left =
                dx.usage >= dx.budget ? 0 : static_cast<std::int64_t>(dx.budget - dx.usage);
            if (r.state != rad::hb::State::Known || left < r.v) r = rad::hb::Bytes::known(left);
        }
    }
    *room = r;
    return true;
}

}  // namespace

bool live_card_room(const HipMemInfo& hip, const DxgiLocal& dx, rad::hb::Bytes* room, std::string* why) {
    return sample_room({dx, hip, {}}, room, why);
}

bool read_live_cards(CardProbe& probe, const CaptureAsk& ask, LiveCards* out, std::string* why,
                     CardReadTrace* trace) {
    CardReadTrace own;
    CardReadTrace& t = trace ? *trace : own;
    t = CardReadTrace{};
    if (out) *out = LiveCards{};
    const std::string tag = "cards for capture " + std::to_string(ask.ticket.id) + ": ";
    auto fail = [&](std::string text) {
        if (out) *out = LiveCards{};   /* nothing partial survives a failed read */
        if (why) *why = tag + std::move(text);
        return false;
    };
    if (!out) return fail("no place for the reading");

    /* The ask, before any device is touched. */
    if (ask.ticket.id == 0) return fail("ticket 0 names no capture; nothing is read");
    for (std::size_t i = 0; i < ask.cards.size(); ++i) {
        const int bus = ask.cards[i];
        if (bus < 0 || bus > kMaxBus)
            return fail("asked card " + std::to_string(bus) + " is not a PCI bus (0-255); nothing is read");
        for (std::size_t j = 0; j < i; ++j)
            if (ask.cards[j] == bus) return fail(bus_name(bus) + " is asked twice; nothing is read");
    }
    if (ask.cards.empty()) {   /* nothing to read: no device is touched */
        out->ticket = ask.ticket;
        return true;
    }

    int original = -1;
    int outstanding = -1;   /* the device switched to and not yet restored; -1 none */
    std::string restore_note;
    /* Back to the original, verified by reading it back. Never throws. */
    auto restore = [&]() noexcept -> bool {
        ++t.restores;
        outstanding = -1;   /* one attempt: a failure is reported, not retried */
        try {
            std::string e;
            int now = -1;
            if (!probe.set_current_device(original, &e))
                restore_note = "setting it back failed" + colon(e);
            else if (!probe.current_device(&now, &e))
                restore_note = "it could not be read back" + colon(e);
            else if (now != original)
                restore_note = "it reads back as " + dev_name(now);
            else
                return true;
        } catch (const std::exception& x) {
            try { restore_note = std::string("restoring it threw: ") + x.what(); }
            catch (...) { restore_note.clear(); }
        } catch (...) {
            restore_note.clear();
        }
        t.restore_failed = true;
        return false;
    };
    auto restore_text = [&]() {
        return "; the calling thread's current device could not be restored to " + dev_name(original) + " (" +
               restore_note + ") and is now unknown";
    };

    std::vector<CardRoom> cards;
    std::vector<int> devices;
    std::vector<CardSamples> samples;
    std::string step = "listing the devices";
    try {
        std::string e;
        std::vector<std::string> addresses;
        if (!probe.list_devices(&addresses, &e)) return fail("the device list could not be read" + colon(e));
        if (addresses.empty()) return fail("the runtime lists no device");
        if (addresses.size() > static_cast<std::size_t>(INT_MAX)) return fail("the device list is too long");
        const int n = static_cast<int>(addresses.size());

        /* Every listed address is read strictly; one that could be any bus fails the read. */
        std::vector<int> bus_of(addresses.size(), -1);
        for (int d = 0; d < n; ++d) {
            const CardRead c = read_card(addresses[at(d)]);
            if (c.bus >= 0) {
                bus_of[at(d)] = c.bus;
                continue;
            }
            if (c.reason == "card-domain-not-zero") continue;   /* never pci-bus:N */
            return fail(dev_name(d) + (addresses[at(d)].empty() ? std::string(" has no PCI address")
                                                                : " has the PCI address '" + addresses[at(d)] +
                                                                  "', which does not parse") +
                        "; it could be any asked card, so none is read");
        }

        /* Each asked bus to the one device that names it. */
        std::vector<int> device_for(ask.cards.size(), -1);
        for (std::size_t k = 0; k < ask.cards.size(); ++k) {
            const int bus = ask.cards[k];
            std::vector<int> named;
            for (int d = 0; d < n; ++d)
                if (bus_of[at(d)] == bus) named.push_back(d);
            if (named.empty())
                return fail(bus_name(bus) + " is named by none of the runtime's " + std::to_string(n) +
                            " devices; it is never read by ordinal");
            if (named.size() > 1) {
                std::string list;
                for (std::size_t i = 0; i < named.size(); ++i)
                    list += std::string(i ? ", " : "") + dev_name(named[i]) + " (" + addresses[at(named[i])] + ")";
                return fail(bus_name(bus) + " is named by " + list + "; the card is ambiguous and is not read");
            }
            device_for[k] = named.front();
        }

        step = "reading the current device";
        e.clear();
        if (!probe.current_device(&original, &e))
            return fail("the calling thread's current device could not be read" + colon(e) +
                        "; nothing is switched or sampled");
        if (original < 0 || original >= n)
            return fail("the calling thread's current device reads " + std::to_string(original) + ", not one of the " +
                        std::to_string(n) + " listed; nothing is switched or sampled");
        t.original_device = original;
        const bool resample = probe.resample_dxgi_after_hip();

        for (std::size_t k = 0; k < ask.cards.size(); ++k) {
            const int bus = ask.cards[k];
            const int dev = device_for[k];
            const std::string which = bus_name(bus) + " (" + dev_name(dev) + ")";
            step = "sampling " + which + "'s DXGI budget";
            CardSamples sample;
            sample.dxgi_before = probe.dxgi_local(dev);
            if (dev != original) {
                step = "switching to " + which;
                outstanding = dev;
                ++t.switches;
                e.clear();
                if (!probe.set_current_device(dev, &e)) {
                    std::string text = "switching to " + which + " failed" + colon(e);
                    if (!restore()) text += restore_text();
                    return fail(text);
                }
                int now = -1;
                std::string e2;
                const bool read_back = probe.current_device(&now, &e2);
                if (!read_back || now != dev) {
                    std::string text = "the switch to " + which + " did not take (" +
                                       (read_back ? "the current device reads " + dev_name(now)
                                                  : "the current device could not be read" + colon(e2)) +
                                       "); nothing is sampled on it";
                    if (!restore()) text += restore_text();
                    return fail(text);
                }
            }
            step = "sampling " + which + "'s HIP free figure";
            sample.hip = probe.hip_mem_info_current();
            if (dev != original) {
                step = "restoring the current device after " + which;
                if (!restore()) return fail(which + " was sampled" + restore_text());
            }
            if (resample) {
                step = "resampling " + which + "'s DXGI budget after HIP";
                sample.dxgi_after = probe.dxgi_local(dev);
            }
            rad::hb::Bytes room;
            e.clear();
            if (!sample_room(sample, &room, &e)) return fail(which + ": " + e);
            if (resample && trace) samples.push_back(sample);
            cards.push_back({bus, room});
            devices.push_back(dev);
        }
    } catch (const std::exception& x) {
        const bool restored = outstanding < 0 || restore();
        std::string text = step + " threw: " + x.what();
        if (!restored) text += restore_text();
        return fail(text);
    } catch (...) {
        const bool restored = outstanding < 0 || restore();
        std::string text = step + " threw";
        if (!restored) text += restore_text();
        return fail(text);
    }
    out->ticket = ask.ticket;
    out->cards = std::move(cards);
    t.devices = std::move(devices);
    t.samples = std::move(samples);
    return true;
}

}  // namespace brl::brt
