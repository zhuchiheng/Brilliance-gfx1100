/* W3, private. Only the isolated dense load test can carry a live grant. */
#pragma once

#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>

#include <memory>

namespace rad { class RadFile; }

namespace brl::brt {

namespace card_file { class MainReceipt; }
class CardTables;
struct CardStoreGeometry;
struct CardPlacement;
struct CardBase;
struct CardFinalReading;
struct CardExtraFacts;
struct CardExtraResult;

/* Synchronous borrows from Engine::plan. No settings or pointers escape the
 * call. The base needs coverage, fresh admission and an engine lifetime owner.
 * Returning success alone never authorizes configure. */
struct CardPlacementSink {
    int selected_bus = -1;   // required independent launch selection, never an estimate
    int selected_device = -1;
    std::string selected_bdf;   // optional additional constraints
    // Private owner only, after verifying the original profile and pinned container.
    bool allow_qwen_prefix = false;
    // Disengaged for every baseline. Set only on a separately launched,
    // independently selected routed observation. Zero is invalid.
    std::optional<std::int64_t> routed_weights_ceiling_mib;
    struct SplitEvidence {
        std::int64_t original_mib, original_stage, weights_mib, stage, withheld, kv_mib;
    };
    std::optional<SplitEvidence> split_evidence;
    // Owned probe result for before_pools. Empty windows are valid. No grant.
    std::shared_ptr<const CardStoreGeometry> planned_store;
    // Freeze the declarations on the same pass that priced the slabs.
    // Ctx claims the snapshot synchronously and keeps only the byte ceiling.
    std::shared_ptr<CardTables> declared_tables;
    virtual ~CardPlacementSink() = default;
    virtual card_file::MainReceipt& main_receipt() noexcept = 0;
    virtual bool verify_main(int fd, std::int64_t bytes) noexcept = 0;
    static bool check_main(void* owner, int fd, std::int64_t bytes) noexcept {
        return owner && static_cast<CardPlacementSink*>(owner)->verify_main(fd, bytes);
    }
    virtual bool dense_load_granted() const { return false; }
    virtual int before_pools(const CardBase&, const CardPlacement&, const CardFinalReading&,
                             const rad::RadFile&, bool drafter_snapshot_planned) = 0;
    // Separate from the base verdict. A refusal still reaches before_pools.
    // These borrows (including sampler and vocabulary) expire on return.
    virtual void observe_extras(const CardPlacement&, const CardFinalReading&,
                                const CardExtraFacts&, const CardExtraResult&) {}
};


inline bool card_selection_matches(int selected_device, int selected_bus, const std::string& selected_bdf,
                                   int device, int bus, const std::string& bdf) {
    return device >= 0 && bus >= 0 && bus <= 255 && bus == selected_bus && !bdf.empty() &&
           (selected_device == -1 || selected_device == device) &&
           (selected_bdf.empty() || selected_bdf == bdf);
}

/* Before evaluating legacy sums. Every component must be measured. */
inline bool card_bytes_fit(std::initializer_list<std::int64_t> parts) {
    std::int64_t left = INT64_MAX;
    for (auto n : parts) {
        if (n < 0 || n > left) return false;
        left -= n;
    }
    return true;
}

}  /* namespace brl::brt */
