/* W3 private TP1 RAM checkpoint boundary. The engine's single startup thread owns
 * this record. Join the opener before cleanup. Host and CardSession must be the
 * process Host and its existing engine owner, alive through the last free.
 * No admission, fallback, destructor receipt or permission to publish here. */
#pragma once

#include "brt/card_request.h"
#include "brt/card_session.h"

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <utility>
#include <vector>

namespace brl::brt {

/* Copy from the successful planning probe before it dies, then compare against
 * the carved manager. Equal total bytes need not mean equal draft windows. */
struct CardStoreGeometry {
    struct Window {
        int index;
        std::int64_t layers, blocks, tokens, bytes;
        std::uint32_t dtype;
        bool zero;
        bool operator==(const Window&) const = default;
    };
    std::int64_t slot;
    bool requested, snapped;
    std::vector<Window> windows;
    bool operator==(const CardStoreGeometry&) const = default;

    template<class KV>
    static std::optional<CardStoreGeometry> read(const KV& kv, bool requested) {
        CardStoreGeometry g{kv.checkpoint_bytes(), requested, kv.drafter_window_snapshot(), {}};
        if (g.slot < 0 || (g.snapped && !requested)) return std::nullopt;
        auto left = g.slot;
        for (const auto& p : kv.plans()) {
            if (!p.win_snap || !p.drafter) continue;
            if (p.index < 0 || p.n_layers < 0 || p.window_blocks <= 0 ||
                p.block_size <= 0 || p.bytes_per_block < 0) return std::nullopt;
            if (!p.zero && p.n_layers > 0) {
                if (!p.bytes_per_block || p.bytes_per_block > left / p.window_blocks)
                    return std::nullopt;
                left -= p.window_blocks * p.bytes_per_block;
            }
            g.windows.push_back({p.index, p.n_layers, p.window_blocks, p.block_size,
                                 p.bytes_per_block, p.dtype, p.zero});
        }
        if (g.snapped != !g.windows.empty()) return std::nullopt;
        return g;
    }
};

class CardStore {
public:
    /* Borrow no planning objects. base is the unchanged private component of the
     * admitted request. Ordinary fixed bytes are earmarked inside its pin sum. */
    CardStore(const Host& host, CardSession& owner, CardSession::Grant grant,
              const CardBase& base, const CardProbeShape& probe, CardStoreGeometry geometry)
        : host_(host), owner_(owner), grant_(grant), need_(base.ordinary_and_bound),
          device_(base.device), slot_(base.slot), bound_(base.checkpoint),
          probe_(probe), geometry_(std::move(geometry)), prefix_(base.prefix) {}
    CardStore(const CardStore&) = delete;
    CardStore& operator=(const CardStore&) = delete;

    [[nodiscard]] bool matches(const rad::Config& cfg, int device, bool requested) const {
        return phase_ == Phase::Fresh && device >= 0 && device == device_ &&
               detail::card_settings_supported(cfg, prefix_.has_value()) &&
               !cfg.kv_host_tokens && !probe_.stream && !probe_.disk &&
               (!prefix_ || (requested == !detail::card_mtp_prefix(cfg) && geometry_.snapped == requested &&
                             cfg.ngram_resolved == rad::TablePlacement::Disk)) &&
               probe_ == CardProbeShape(cfg) && probe_.slots >= -1 && probe_.spec >= 0 &&
               probe_.ctx > 0 && probe_.ctx <= INT64_MAX / 2 && probe_.seqs > 0 &&
               probe_.seqs <= INT64_MAX / probe_.ctx && probe_.tokens > 0 && probe_.interval >= 0 &&
               cfg.host_headroom_mib >= 0 && cfg.host_headroom_mib <= INT64_MAX / MiB &&
               requested == geometry_.requested && (!requested || probe_.spec > 0) &&
               geometry_.slot == slot_ && slot_ >= 0 && covered();
    }

    /* Check before legacy auto sizing, including its floor and MiB rounding.
     * A host prefix tier requires a fixed, separately covered RAM store. */
    [[nodiscard]] bool prepare(const rad::Config& cfg, int device, const CardStoreGeometry& live,
                               std::int64_t interval, std::int64_t staging, std::int64_t arena) {
        if (!matches(cfg, device, live.requested) || live != geometry_ ||
            interval < 0 || probe_.ctx > INT64_MAX - interval ||
            staging < 0 || arena < 0 || staging > INT64_MAX - arena ||
            (prefix_ && staging + arena > INT64_MAX - need_.pinned)) return false;
        phase_ = Phase::Measured;
        return true;
    }

    /* Only the result of normal sizing enters here. Never use the provision,
     * cap_slots or a diagnostic count as the chosen count. */
    [[nodiscard]] bool size(std::int64_t slot, std::int64_t& count) {
        if (phase_ != Phase::Measured || slot != slot_ || count < 0 ||
            (probe_.slots >= 0 && count != probe_.slots) || !covered()) return false;
        auto n = count;
        if (tagged()) {
            const auto cap = checkpoint_live_slot_cap(bound_.bytes, slot);
            if (cap < 0) return false;
            n = std::min(n, cap);
        }
        if (n > INT32_MAX || (n && (!probe_.prefix || !slot || n > max_need / slot))) return false;
        const auto bytes = slot * n;
        if (tagged() ? bytes > bound_.bytes : bytes != bound_.bytes) return false;
        count_ = n;
        count = n;
        phase_ = Phase::Sized;
        return true;
    }

    /* After the existing room check. A partial open, exception, bad metadata
     * or refused receipt stays Pending, with the original hold untouched.
     * Only a deliberate zero skips open and can reconcile Known(0). */
    template<class Store>
    [[nodiscard]] int open(Store& store, std::int64_t slot, std::int64_t count) {
        if (phase_ != Phase::Sized || slot != slot_ || count != count_ ||
            !covered()) return RAD_E_STATE;
        const auto bytes = slot * count;
        store_ = &store;
        phase_ = Phase::Pending;
        if (!empty(store)) return RAD_E_STATE;   // never let open() discard existing backing
        if (count) {
            const int rc = store.open(slot, bytes);
            if (rc != RAD_OK) return rc;
            if (store.disk_mode() || !store.enabled() || store.slot_bytes() != slot ||
                store.stride_bytes() != slot || store.capacity() != count) return RAD_E_STATE;
        }
        // Validate the operands before accessors that multiply stride by capacity.
        const auto actual = store.cap_bytes();
        if (actual != bytes || store.pinned_bytes() != actual || !owner_.accepting(grant_))
            return RAD_E_STATE;
        if (tagged()) {
            if (!owner_.reconcile_checkpoint_bound(grant_, rad::hb::Bytes::known(actual), event))
                return RAD_E_STATE;
        } else if (actual && !owner_.realize(grant_, Kind::Pinned, actual, event)) {
            return RAD_E_STATE;
        }
        actual_ = actual;
        phase_ = actual ? Phase::Live : Phase::Empty;
        return RAD_OK;
    }

    /* The isolated load posts aggregate native backing after configure_kv.
     * Do not post these pins twice. From the first possible allocation through
     * destruction, even a failed configure forbids discarding the hold. */
    template<class KV>
    [[nodiscard]] bool prefix_shape(const KV& kv) const {
        const auto live = CardPrefix::read(kv);
        return prefix_ && phase_ == Phase::Live && prefix_phase_ == PrefixPhase::Fresh &&
               live && prefix_->same_shape(*live) && prefix_covered(true);
    }

    template<class Cache>
    [[nodiscard]] bool prefix_entries(const Cache& cache) const {
        return prefix_ && cache.enabled() && cache.block_size() == prefix_->live().block &&
               prefix_->entries(cache.entry_groups());
    }

    template<class Tiers, class Exec, class Pins>
    [[nodiscard]] bool begin_prefix(Tiers& tiers, const Exec& exec, std::int64_t cap,
                                    std::int64_t entry, std::int64_t slot, const Pins& pins) {
        if (!prefix_ || prefix_phase_ != PrefixPhase::Fresh || phase_ != Phase::Live ||
            cap != CardPrefix::cap || entry != prefix_->live().entry || slot != entry ||
            tiers.host_on() || tiers.arena().enabled() || exec.enabled() ||
            !pins.active || pins.lib || pins.engine < actual_ ||
            pins.engine > INT64_MAX - cap - prefix_->live().index || !prefix_covered(true)) return false;
        before_ = pins.engine;
        tiers_ = &tiers;
        exec_ = &exec;
        prefix_phase_ = PrefixPhase::Opening;
        return true;
    }

    template<class Tiers, class Sizes, class Pins>
    [[nodiscard]] bool transfer_prefix(Tiers& tiers, const Sizes& sizes, const Pins& pins) {
        if (prefix_phase_ != PrefixPhase::Opening || tiers_ != &tiers || !prefix_) return false;
        const auto& t = prefix_->live();
        const auto& a = tiers.arena();
        if (!tiers.host_on() || !a.enabled() || tiers.entry_bytes() != t.entry ||
            a.slot_bytes() != t.entry || a.capacity() != prefix_->slots() ||
            a.cap_bytes() != prefix_->arena() || a.used_slots() ||
            sizes.max_batch != t.batch || sizes.max_copy != t.copy || sizes.max_chain != t.chain ||
            !pins.active || pins.lib || pins.engine != before_ + prefix_->arena() ||
            !prefix_covered(true)) return false;
        prefix_phase_ = PrefixPhase::Moving;
        return true;
    }

    template<class Exec, class Pins>
    [[nodiscard]] bool finish_prefix(const Exec& exec, const Pins& pins) {
        if (prefix_phase_ != PrefixPhase::Moving || exec_ != &exec || !prefix_) return false;
        const auto& t = prefix_->live();
        if (!exec.enabled() || exec.slot_bytes() != t.entry || exec.entry_bytes() != t.entry ||
            exec.staged_device_bytes() != t.device || !pins.active || pins.lib ||
            pins.engine != before_ + prefix_->arena() + t.index || !prefix_covered(true)) return false;
        prefix_phase_ = PrefixPhase::Live;
        return true;
    }

    [[nodiscard]] bool prefix_ready() const {
        return !prefix_ || (phase_ == Phase::Live && prefix_phase_ == PrefixPhase::Live &&
                            owner_.accepting(grant_));
    }
    [[nodiscard]] bool prefix_pending() const {
        return prefix_phase_ != PrefixPhase::Fresh && prefix_phase_ != PrefixPhase::Freed;
    }
    // Owner joins users and verifies native counters after rank destruction.
    // Aggregate receipts, if posted, still require their own unback.
    [[nodiscard]] bool confirm_prefix_free(CardSession::Grant grant, CardSession::Completion done) {
        if (!prefix_pending() || grant != grant_ || phase_ != Phase::Empty ||
            !done.drained || !done.freed) return false;
        prefix_phase_ = PrefixPhase::Freed;
        return true;
    }

    /* Store's contribution to the engine-wide barriers, never sufficient alone.
     * A reported live store survives rollback. Unreported backing must first
     * be positively freed. close() clearing its fields is insufficient proof. */
    [[nodiscard]] bool settled() const { return phase_ != Phase::Pending && !prefix_pending(); }
    [[nodiscard]] bool freed() const { return settled() && phase_ != Phase::Live; }

    template<class Store>
    [[nodiscard]] bool confirm_free(const Store& store, CardSession::Completion done) {
        if ((phase_ != Phase::Live && phase_ != Phase::Pending) || store_ != &store ||
            !done.drained || !done.freed || !empty(store)) return false;
        if (phase_ == Phase::Live &&
            !owner_.unback(grant_, Kind::Pinned, actual_, "checkpoint-store-free")) return false;
        phase_ = Phase::Empty;
        return true;
    }

private:
    static constexpr std::int64_t MiB = 1LL << 20;
    static constexpr std::int64_t max_need = INT64_MAX - (MiB - 1);
    static constexpr const char* event = "checkpoint-store";

    template<class Store>
    static bool empty(const Store& s) {
        return !s.disk_mode() && !s.enabled() && !s.slot_bytes() && !s.stride_bytes() &&
               !s.capacity() && !s.cap_bytes() && !s.pinned_bytes();
    }
    bool tagged() const { return bound_.kind == CheckpointBoundKind::UpperBound; }

    // Until the aggregate post, only the fixed checkpoint has a receipt.
    // Check the whole base, not just enough leftover pool bytes for this tier.
    bool prefix_covered(bool opened) const {
        if (!prefix_ || !prefix_->bound(need_, bound_.bytes) || !owner_.accepting(grant_) ||
            bound_.kind != CheckpointBoundKind::Exact ||
            bound_.bytes <= 0 || bound_.cap_slots != 32 || need_.checkpoint_pin_bound ||
            need_.pinned < bound_.bytes ||
            need_.pinned - bound_.bytes < CardPrefix::cap + prefix_->live().index ||
            need_.pageable < prefix_->pageable() || !need_.vram_committed_known ||
            need_.vram_committed < prefix_->device_limit() || need_.misc < rad::kHostMiscAllowance)
            return false;
        const auto view = host_.view();
        for (const auto& r : view->reservations) {
            if (r.id != grant_.id) continue;
            if (!r.private_card_commit || r.session != grant_.session || r.generation != grant_.generation ||
                r.state != ResState::Held || r.lines.size() != 1 || !r.sections.empty()) return false;
            const auto& l = r.lines.front();
            const auto held = [&](Kind k) { return l.held[static_cast<std::size_t>(k)]; };
            if (l.rank != 0 || l.card != need_.card || l.checkpoint_bound_granted ||
                held(Kind::Pinned) < need_.pinned - (opened ? bound_.bytes : 0) ||
                held(Kind::Pageable) < need_.pageable || held(Kind::Misc) < need_.misc ||
                held(Kind::VramCommitted) < need_.vram_committed || l.vram_pools_unknown ||
                held(Kind::VramPools) < need_.vram_pools ||
                held(Kind::VramPools) - need_.vram_pools < prefix_->device_limit()) return false;
            if (!opened) return true;
            for (const auto& a : l.receipts)
                if (a.event == event && a.kind == Kind::Pinned && a.bytes == bound_.bytes)
                    return l.realized[static_cast<std::size_t>(Kind::Pinned)] >= a.bytes &&
                           owner_.accepting(grant_);
            return false;
        }
        return false;
    }

    bool covered() const {
        if (!owner_.accepting(grant_) || !grant_.id || !grant_.generation ||
            need_.rank != 0 || need_.card < 0 || need_.card > 255 || need_.pinned < 0 ||
            slot_ < 0 || probe_.slots < -1 || bound_.bytes < 0 || bound_.bytes > max_need ||
            bound_.cap_slots < 0) return false;
        if (prefix_ && !prefix_covered(false)) return false;
        const bool enabled = probe_.prefix && slot_ > 0 && probe_.slots != 0;
        if (enabled && probe_.slots < 0) {
            if (!tagged() || need_.checkpoint_pin_bound != bound_.bytes ||
                bound_.cap_slots < kCheckpointBoundFloorSlots ||
                bound_.cap_slots > max_need / slot_ || bound_.bytes != slot_ * bound_.cap_slots)
                return false;
        } else {
            const auto n = enabled ? probe_.slots : 0;
            if (bound_.kind != CheckpointBoundKind::Exact || need_.checkpoint_pin_bound ||
                bound_.cap_slots != n || n > INT32_MAX ||
                (n && n > (kCheckpointPlanCap - 1) / slot_) ||
                bound_.bytes != slot_ * n || need_.pinned < bound_.bytes) return false;
        }

        // Compare with the outstanding grant, not the Host's changing generation.
        // Prior pool receipts may already have consumed other ordinary pins.
        const auto view = host_.view();
        for (const auto& r : view->reservations) {
            if (r.id != grant_.id) continue;
            if (r.session != grant_.session || r.generation != grant_.generation ||
                r.state != ResState::Held || r.lines.size() != 1) return false;
            const auto& l = r.lines.front();
            for (const auto& receipt : l.receipts)
                if (receipt.event == event) return false;
            constexpr auto pin = static_cast<std::size_t>(Kind::Pinned);
            // Check original ordinary coverage too. A smaller grant may still
            // have enough spare pool pins to hide a missing fixed store.
            if (l.checkpoint_bound < 0 || l.held[pin] < l.checkpoint_bound) return false;
            auto missing = need_.pinned;
            for (auto part : {l.held[pin] - l.checkpoint_bound, l.realized[pin], l.unbacked[pin]})
                missing -= std::min(missing, part);
            return !missing && l.rank == 0 && l.card == need_.card && l.checkpoint_event.empty() &&
                   l.checkpoint_actual == -1 && l.checkpoint_bound == need_.checkpoint_pin_bound &&
                   l.checkpoint_bound_granted == need_.checkpoint_pin_bound &&
                   l.held[pin] >= bound_.bytes && owner_.accepting(grant_);
        }
        return false;
    }

    const Host& host_;
    CardSession& owner_;
    const CardSession::Grant grant_;
    const RankNeed need_;
    const int device_;
    const std::int64_t slot_;
    const CheckpointBound bound_;
    const CardProbeShape probe_;
    const CardStoreGeometry geometry_;
    const std::optional<CardPrefix> prefix_;
    enum class PrefixPhase { Fresh, Opening, Moving, Live, Freed };
    PrefixPhase prefix_phase_ = PrefixPhase::Fresh;
    const void* tiers_ = nullptr;
    const void* exec_ = nullptr;
    std::int64_t before_ = -1;
    enum class Phase { Fresh, Measured, Sized, Pending, Live, Empty };
    Phase phase_ = Phase::Fresh;
    const void* store_ = nullptr;
    std::int64_t count_ = -1, actual_ = -1;
};

}  // namespace brl::brt
