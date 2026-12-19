/* Private Windows W3 lifetime for one engine. Host outlives the engine.
 * Join all users before destruction. No implicit free, bulk retire or allocation.
 * Only the engine's coordinator may stop the owner or submit cleanup evidence. */
#pragma once

#include "brt/card_cover.h"
#include "brt/card_session.h"
#include "brt/runtime.h"
#include "device/host_policy.h"

#include <array>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <utility>

namespace brl::brt {

class CardLifetime {
public:
    using Bytes = std::int64_t;
    struct Binding {
        int owner, device, bus;
        std::string bdf;
    };
    struct Key {
        const CardLifetime* engine;
        CardSession::Grant grant;
        int owner, device, bus;
        bool operator==(const Key&) const = default;
    };
    struct Open {
        LiveAdmission live;
        std::optional<Key> key;  // also returned for cleanup if stop raced a grant
        bool ready = false;
    };

    // One slot per distinct backing for the entire attempt, never per pool slice.
    // Fixed metadata. Overflow refuses before the caller enters the operation.
    static constexpr std::size_t slots = 256;
    enum class Type { Pin, Pageable, Ordinary, Reserve, Commit, Checkpoint };
    struct Debit {
        std::size_t slot;
        Type type;
        Bytes bytes;
        bool operator==(const Debit&) const = default;
    };
    // A committed pageable range need not be resident. Do not convert its
    // hold to a realized charge or give an Available RAM credit.
    enum class Outcome { Unknown, NoBacking, Verified, CommittedPageable };
    struct Evidence {
        Outcome outcome = Outcome::Unknown;
        Key key{};
        Debit actual{};
    };
    enum class Result { Refused, Failed, PendingCleanup, Cancelled, Recorded };
    enum class End { Busy, NeedsRetire, Released };

    CardLifetime(Host& host, Binding binding) : session_(host), binding_(std::move(binding)) {}
    CardLifetime(const CardLifetime&) = delete;
    CardLifetime& operator=(const CardLifetime&) = delete;

    // Supply the unmodified successful result from this pass and a fresh native
    // source bound to binding_. The source protects hidden use, but NOT device_margin.
    [[nodiscard]] Open open(CardCoverResult result, LiveSource& source) {
        Open out;
        std::unique_lock lock(mu_);
        if (stopped_ || phase_ != Phase::Idle) {
            out.live.admission.code = "invalid";
            out.live.admission.text = "engine stopped or previous attempt unsettled";
            return out;
        }
        if (!result.candidate || !result.code.empty() || !result.text.empty() ||
            !valid(*result.candidate)) {
            out.live.admission.code = result.code.empty() ? "invalid" : result.code;
            out.live.admission.text = result.text.empty() ? "missing or inconsistent card coverage" : result.text;
            return out;
        }
        const auto& c = *result.candidate;
        const auto& n = c.request.ranks.front();
        const auto& ck = c.extras.base.checkpoint;
        tagged_ = ck.kind == CheckpointBoundKind::UpperBound;
        checkpoint_ = ck.bytes;
        stride_ = c.extras.base.slot;
        pins_ = n.pinned - (tagged_ ? 0 : checkpoint_);
        pageable_ = n.pageable;
        ordinary_ = n.vram_pools;
        room_ = n.vram_committed;
        va_ = n.vram_reserved;
        granule_ = c.layout.granule;
        Room room(source, binding_, c.device_margin);
        phase_ = Phase::Opening;
        lock.unlock();
        CardSession::Open opened;
        try {
            opened = session_.open(c.request, room, 0, c.policy);
        } catch (...) {
            lock.lock();
            phase_ = Phase::Idle;
            throw;
        }
        lock.lock();
        out.live = std::move(opened.live);
        if (!out.live.admission.ok) {
            phase_ = Phase::Idle;
            return out;
        }
        key_ = {this, opened.grant, binding_.owner, binding_.device, binding_.bus};
        out.key = key_;
        out.ready = !stopped_ && session_.accepting(key_.grant);
        phase_ = out.ready ? Phase::Active : Phase::Draining;
        return out;
    }

    // Process shutdown is sticky, including during the unlocked live capture.
    // Only true permits the coordinator to proceed to Host shutdown.
    [[nodiscard]] bool stop() {
        std::lock_guard lock(mu_);
        stopped_ = true;
        if (phase_ == Phase::Active) phase_ = Phase::Draining;
        return phase_ == Phase::Idle;
    }

    // Per-load cancellation permits a fresh open after actual settlement.
    [[nodiscard]] bool cancel(Key k) {
        std::lock_guard lock(mu_);
        if (!owns(k)) return false;
        if (phase_ == Phase::Active) phase_ = Phase::Draining;
        return true;
    }

    // Once true, this grant cannot enter another operation. The caller must
    // still join producers, fence users and verify native cleanup.
    [[nodiscard]] bool can_drain(Key k) {
        std::lock_guard lock(mu_);
        return owns(k) && phase_ != Phase::Active && !in_flight_;
    }

    // A synchronous accounting boundary around a caller-owned operation. No
    // asynchronous work may escape unjoined. Even on cancellation, account for
    // every surviving byte. Only Verified certifies visibility to live readings.
    template<class Operation>
    [[nodiscard]] Result run(Key k, Debit d, Operation&& operation) {
        std::unique_lock lock(mu_);
        if (phase_ != Phase::Active || !owns(k) || !session_.accepting(k.grant) ||
            d.slot >= slots || records_[d.slot].state != StateOf::Unused || !debit(d))
            return Result::Refused;
        auto& record = records_[d.slot];
        record = {d, StateOf::Pending};
        ++in_flight_;
        lock.unlock();
        Evidence evidence;
        try {
            evidence = std::forward<Operation>(operation)(Key(k), Debit(d));
        } catch (...) {
            lock.lock();
            failed();
            throw;
        }
        lock.lock();
        if (evidence.key == k && evidence.actual == d && evidence.outcome == Outcome::NoBacking) {
            record.state = StateOf::Freed;
            failed();
            return Result::Failed;
        }
        try {
            const bool held = d.type == Type::Pageable && evidence.outcome == Outcome::CommittedPageable;
            if (evidence.key != k || evidence.actual != d ||
                (!held && (evidence.outcome != Outcome::Verified || !report(record)))) {
                failed();
                return Result::PendingCleanup;
            }
        } catch (...) {
            failed();
            throw;
        }
        record.state = d.bytes ? StateOf::Live : StateOf::Freed;
        --in_flight_;
        if (phase_ == Phase::Active && session_.accepting(k.grant)) return Result::Recorded;
        phase_ = Phase::Draining;
        return Result::Cancelled;
    }

    // Begin cleanup after all producers and readers drained. Calling this early
    // closes the work gate but never waits for a reentrant caller. A failed start
    // can shed unused holds only when no backing is missing a receipt.
    [[nodiscard]] End finish(Key k, bool failed_start, bool drained) {
        std::lock_guard lock(mu_);
        if (!owns(k)) return End::Busy;
        if (phase_ == Phase::Active) phase_ = Phase::Draining;
        if (in_flight_ || !drained) return End::Busy;
        if (phase_ == Phase::Draining) {
            if (failed_start && session_.accepting(k.grant)) {
                for (const auto& r : records_)
                    if (r.state == StateOf::Pending || (r.state == StateOf::Live && !r.real))
                        return End::Busy;  // rollback would discard an unreported live hold
                const auto rb = session_.rollback(k.grant, true);
                if (rb == CardSession::Rollback::Refused) return End::Busy;
                if (rb == CardSession::Rollback::Released) return reset();
            } else if (!session_.close(k.grant)) {
                return End::Busy;
            }
            phase_ = Phase::Closing;
        }
        for (const auto& r : records_)
            if (r.state == StateOf::Pending || r.state == StateOf::Live) return End::NeedsRetire;
        if (!session_.retire(k.grant, {drained, true})) return End::Busy;
        return reset();
    }

    // A positive external receipt for the *whole* original operation (also any
    // unreported partial backing). Never infer free from a failed call or teardown.
    // Retry a refused ledger unback without freeing the physical resource twice.
    [[nodiscard]] bool confirm_free(Key k, Debit d, CardSession::Completion done) {
        std::lock_guard lock(mu_);
        if (!owns(k) || phase_ == Phase::Active || in_flight_ || !done.drained || !done.freed ||
            d.slot >= slots) return false;
        auto& r = records_[d.slot];
        if (r.debit != d || (r.state != StateOf::Live && r.state != StateOf::Pending)) return false;
        if (r.job) {
            if (!session_.unback(k.grant, Kind::VramPools, d.bytes, event(d, true))) return false;
            r.job = false;
        }
        if (r.real) {
            if (!session_.unback(k.grant, kind(d.type), d.bytes, event(d, false))) return false;
            r.real = false;
        }
        r.state = StateOf::Freed;
        return true;
    }

private:
    enum class Phase { Idle, Opening, Active, Draining, Closing };
    enum class StateOf { Unused, Pending, Live, Freed };
    struct Record {
        Debit debit{};
        StateOf state = StateOf::Unused;
        bool real = false, job = false;
    };

    bool owns(Key k) const { return key_.grant.id && key_ == k; }
    void failed() {
        --in_flight_;
        phase_ = Phase::Draining;
    }
    End reset() {
        key_ = {};
        records_.fill(Record{});
        checkpoint_used_ = false;
        phase_ = Phase::Idle;
        return End::Released;
    }

    static Kind kind(Type t) {
        switch (t) {
        case Type::Pageable: return Kind::Pageable;
        case Type::Reserve: return Kind::VramReserved;
        case Type::Ordinary:
        case Type::Commit: return Kind::VramCommitted;
        default: return Kind::Pinned;
        }
    }
    static std::string event(Debit d, bool job) {
        return std::string(job ? "w3-job-" : "w3-backing-") + std::to_string(d.slot);
    }

    bool debit(Debit d) {
        const auto n = d.bytes;
        if (d.type == Type::Checkpoint) {
            if (checkpoint_used_ || n < 0 || n > checkpoint_ || (!tagged_ && n != checkpoint_) ||
                (n && (stride_ <= 0 || n % stride_ || n / stride_ > INT32_MAX))) return false;
            checkpoint_used_ = true;
            return true;
        }
        if (n <= 0) return false;
        const auto take = [n](Bytes& room) {
            if (n > room) return false;
            room -= n;
            return true;
        };
        switch (d.type) {
        case Type::Pin: return take(pins_);
        case Type::Pageable: return take(pageable_);
        case Type::Reserve: return granule_ && take(va_);
        case Type::Commit:
        case Type::Ordinary: {
            Bytes rounded;
            if (n > physical_ || !card_spans::detail::round_up(n, card_spans::detail::kRoomUnit, rounded) ||
                rounded > room_) return false;
            if (d.type == Type::Commit) {
                if (!granule_ || n % granule_) return false;
            } else if (!take(ordinary_)) return false;
            physical_ -= n;
            room_ -= rounded;
            return true;
        }
        default: return false;
        }
    }

    bool report(Record& r) {
        const auto d = r.debit;
        if (d.type == Type::Checkpoint && tagged_) {
            if (!session_.reconcile_checkpoint_bound(key_.grant, rad::hb::Bytes::known(d.bytes),
                                                      event(d, false))) return false;
            r.real = d.bytes > 0;
            return true;
        }
        if (!d.bytes) return true; // verified fixed zero
        if (!session_.realize(key_.grant, kind(d.type), d.bytes, event(d, false))) return false;
        r.real = true;
        if (d.type == Type::Ordinary) {
            if (!session_.realize(key_.grant, Kind::VramPools, d.bytes, event(d, true))) return false;
            r.job = true;
        }
        return true;
    }

    // Recheck the projection at the handoff. This cannot recreate the original
    // pass or prove caller-supplied facts. Never construct a cover from a plan.
    bool valid(const CardCovered& c) {
        const auto& x = c.extras;
        const auto& b = x.base;
        const auto& l = c.layout;
        const auto& q = c.request;
        const int bus = read_card(b.bdf).bus;
        if (b.identity.model.empty() || !q.private_card_commit || !q.sections.empty() ||
            q.pins_lower_bound || !q.pins_unrecorded.empty() || q.ranks.size() != 1 ||
            x.table_miss != CardTableMiss::Refuse || binding_.device < 0 || b.device != binding_.device ||
            b.bdf != binding_.bdf || bus < 0 || b.bdf[8] > '1' || bus != binding_.bus ||
            l.bus != binding_.bus || l.owner != binding_.owner || !l.extras.empty() || l.tier_stage || l.tier_index ||
            (l.path != card_spans::Path::Ordinary && l.path != card_spans::Path::Either) ||
            c.device_margin < (16LL << 20) || c.policy.floor < rad::hb::kDefaultHostFloor) return false;

        const auto& n = q.ranks.front();
        const auto& base = b.ordinary_and_bound;
        Request original;
        original.ranks.push_back(base);
        const auto spans = card_spans::size_for_open(original, l, PoolBacking::Unknown);
        auto rebuilt = l;
        if (!spans.covered_rank || l.kv_extent_limit != spans.kv.physical ||
            !detail::cover_supplemental(x, rebuilt) || rebuilt.step_slots != l.step_slots ||
            rebuilt.eog != l.eog || rebuilt.route_rows != l.route_rows || rebuilt.weight_tables != l.weight_tables ||
            n.rank != 0 || n.card != l.bus || !n.vram_committed_known || !n.vram_pools_known ||
            n.vram_committed != spans.total.room || n.vram_reserved != spans.total.raw_va ||
            n.vram_pools != spans.job_hold || n.vram_committed > INT64_MAX - c.device_margin)
            return false;

        const auto& ck = b.checkpoint;
        if (b.slot < 0 || ck.cap_slots < 0 || ck.bytes < 0 || !ck.why.empty() ||
            (ck.cap_slots && (b.slot <= 0 || ck.cap_slots > INT64_MAX / b.slot)) ||
            ck.cap_slots * b.slot != ck.bytes || n.checkpoint_pin_bound != base.checkpoint_pin_bound)
            return false;
        if (ck.kind == CheckpointBoundKind::UpperBound) {
            if (ck.cap_slots < kCheckpointBoundFloorSlots || ck.bytes != n.checkpoint_pin_bound) return false;
        } else if (ck.kind != CheckpointBoundKind::Exact || n.checkpoint_pin_bound || ck.bytes > base.pinned)
            return false;

        const auto& p = x.pins;
        Bytes extra = 0;
        for (auto v : {p.weight_tables, p.route_banks, p.file_routes, p.step_slots, p.couple_draw,
                       p.couple_readback, p.depth_readback, p.score_bound, p.token_bound, p.group_counters})
            if (!detail::extra_add(extra, v)) return false;
        const auto& peak = c.loader;
        if (p.score_bound <= 0 || p.token_bound <= 0 || p.group_counters <= 0 ||
            extra != x.additional_pins || peak.windows < 0 || peak.windows > card_loader::max_windows ||
            peak.window_bytes < 0 || peak.new_pageable < card_loader::region ||
            (!peak.windows && (peak.window_bytes || peak.ring_bytes))) return false;
        const auto width = peak.windows ? peak.window_bytes - 2 * card_loader::block : 0;
        const auto gross = card_loader::peak({peak.windows, width, peak.ring_bytes ? 1 : 0,
                                              peak.new_pageable - card_loader::region});
        if (!gross || !gross->covers(peak) || !peak.covers(*gross)) return false;
        auto pins = base.pinned, pageable = base.pageable;
        if (!detail::extra_add(pins, extra) || !detail::extra_add(pins, gross->new_pins()) ||
            !detail::extra_add(pageable, peak.new_pageable) || pins != n.pinned || pageable != n.pageable ||
            n.misc != base.misc || n.misc < rad::kHostMiscAllowance) return false;
        physical_ = spans.physical_hold;
        return true;
    }

    // Preserve native cards-first sampling and every ticket. Subtract policy
    // room before the Host compares all outstanding holds on this bus.
    class Room final : public runtime_detail::OrderedSource {
    public:
        Room(LiveSource& source, const Binding& binding, Bytes margin)
            : OrderedSource(runtime_detail::ReadOrder::CardsFirst), source_(source),
              binding_(binding), margin_(margin) {}
        bool read_cards(const CaptureAsk& a, LiveCards* out, std::string* why) override {
            if (!source_.read_cards(a, out, why)) return false;
            for (auto& card : out->cards) {
                auto& free = card.vram_free;
                if (card.card == binding_.bus && free.state == rad::hb::State::Known && free.v >= 0)
                    free.v = free.v < margin_ ? 0 : free.v - margin_;
            }
            return true; // Host rejects missing, repeated, extra or malformed readings
        }
        bool read_machine(const CaptureAsk& a, LiveMachine* out, std::string* why) override {
            if (!source_.read_machine(a, out, why)) return false;
            const auto& m = out->machine;
            if (m.selected != 1 || m.visible <= binding_.device ||
                m.commit_avail.state != rad::hb::State::Known || m.commit_avail.v < 0 ||
                m.ram_avail.state != rad::hb::State::Known || m.ram_avail.v < 0 ||
                m.shared_budget.state != rad::hb::State::Known || m.shared_budget.v < 0 ||
                m.process_commit < 0) {
                if (why) *why = "missing private card, budget or commitment reading";
                return false;
            }
            return true;
        }
        bool read_pins(const CaptureAsk& a, LivePins* out, std::string* why) override {
            return source_.read_pins(a, out, why);
        }
        bool read_job_room(const CaptureAsk& a, LiveJobRoom* out, std::string* why) override {
            return source_.read_job_room(a, out, why);
        }
    private:
        LiveSource& source_;
        const Binding& binding_;
        const Bytes margin_;
    };

    CardSession session_;
    const Binding binding_;
    std::mutex mu_;
    Phase phase_ = Phase::Idle;
    bool stopped_ = false;
    Key key_{};
    std::array<Record, slots> records_{};
    std::size_t in_flight_ = 0;
    bool tagged_ = false, checkpoint_used_ = false;
    Bytes pins_ = 0, pageable_ = 0, checkpoint_ = 0, stride_ = 0;
    Bytes ordinary_ = 0, physical_ = 0, room_ = 0, va_ = 0, granule_ = 0;
};

}  // namespace brl::brt
