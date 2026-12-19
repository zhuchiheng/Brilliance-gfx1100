/* W6 private input inspection and scoped selection. No entry point, startup or admission. */
#pragma once
#if defined(_WIN32)
#include "brt/ppc_inputs_win32.h"
#include "rad_builder.h"
#include "text/tokenizer.h"

#if defined(BRL_BRT_PPC_CONSUME)
#ifndef BRL_BRT_PPC_TRACE
#error W6 engine inspection requires the private traced loader
#endif
#include "brt/ppc_agreement_win32.h"
namespace rad { class Engine; }
#endif

namespace brl::brt::ppc_consume {
namespace in = ppc_inputs;
namespace detail {

// The sole edit to the protected parse is the control link's rank. Never
// repair a fleet-selected device list or undo later planning decisions.
inline std::optional<rad::Config> assign(const rad::fleet::FleetConfig& fleet, int rank) {
    if (rank < 0 || rank >= 4 || fleet.models.size() != 1) return {};
    const auto& parsed = fleet.models.front().cfg;
    if (parsed.ppc_rank != -1 || parsed.tp != 4 || !parsed.process_per_card ||
        !parsed.devices.empty() || !parsed.weight_sidecar.empty() || !parsed.draft_model.empty() ||
        parsed.expert_profile.empty() || !parsed.rope_scaling.empty() || parsed.override_add_bos != -1) return {};
    auto c = parsed;
    c.ppc_rank = rank;
    return c;
}

// Called after the real vocabulary decoder. An embedded template must
// already be present. Only the external case can replace the decoder output.
inline in::Source apply_chat(const in::Reader& r, const rad::Config& c, rad::VocabBuild& vb) {
    if (c.override_chat_template.empty()) {
        if (r.source != in::Source::Vocabulary || vb.chat_template.empty() ||
            vb.chat_template != r.raw_chat) return in::Source::Missing;
        return in::Source::Vocabulary;
    }
    if (r.source != in::Source::External || !vb.chat_template.empty() ||
        r.fleet.models.size() != 1 ||
        c.override_chat_template != r.fleet.models.front().cfg.override_chat_template)
        return in::Source::Missing;
    auto text = r.effective_chat();
    if (text.empty()) return in::Source::Missing;
    vb.chat_template = std::move(text);
    return in::Source::External;
}

// Join the engine's actual dimensions and mapped table pointers to the
// indexed expert groups. The owner separately checks all four table hashes.
inline bool tables_match(const rad::RadFile& file, const RadModelMeta& meta, in::Rows rows) {
    if (!file.is_open() || file.entry_count() <= 0 || file.meta_count() <= 0 ||
        meta.n_kv != file.meta_count() || rows.empty()) return false;
    const auto& h = file.header();
    if (reinterpret_cast<const uint8_t*>(&file.entry(0)) != file.base() + h.dir_off ||
        reinterpret_cast<const uint8_t*>(&file.meta_at(0)) != file.base() + h.meta_off ||
        file.str(0) != reinterpret_cast<const char*>(file.base() + h.str_off)) return false;
    auto same = [&](const char* key, int64_t actual) {
        int64_t value{};
        return file.get_i(key, &value) && value == actual;
    };
    if (!same("n_layers", meta.n_layers) || !same("n_expert", meta.n_expert) ||
        !same("n_expert_used", meta.n_expert_used) ||
        !same("n_expert_shared", meta.n_expert_shared)) return false;
    for (const auto& row : rows) {
        const auto* group = file.group_for_layer(row.layer);
        if (!group || group->layer != row.layer || group->n_expert != meta.n_expert ||
            group->n_slot <= 0 || row.layer >= meta.n_layers || row.expert < 0 ||
            row.expert >= group->n_expert) return false;
        // RadFile validated the complete run at open. Read only the directory.
        for (int32_t s = 0; s < group->n_slot; ++s) {
            const auto& entry = file.expert_entry(*group, row.expert, s);
            if (entry.layer != row.layer || entry.expert != row.expert || entry.slot != s)
                return false;
        }
    }
    return true;
}

// Copy into the engine's actual declaration/planning vector. Check the
// full-width layer count before the legacy loader's int32_t comparison.
inline bool copy_rows(const in::Reader& r, const rad::Config& cfg, int64_t layers,
                      std::vector<RadFileProfile>& dst) {
    if (!dst.empty() || r.rows.empty() || r.trunk <= 0 || layers != r.trunk ||
        r.fleet.models.size() != 1 || cfg.expert_profile.empty() ||
        cfg.expert_profile != r.fleet.models.front().cfg.expert_profile) return false;
    dst.assign(r.rows.begin(), r.rows.end());
    return true;
}

// All fields borrow the reader or engine until the synchronous round ends.
// Never substitute the reader's expected strings/rows for engine outputs.
inline std::optional<in::RankUse> observe(const in::Reader& r, const rad::Config& cfg,
        const rad::RadFile& tables, const RadModelMeta& meta, in::Rows rows,
        in::Source source, const rad::Vocab& vocab) {
    const auto& loaded_chat = vocab.chat_template();
    if (&tables != &r.file || !tables.is_open() || cfg.model != tables.path() ||
        !meta.arch_id || !meta.quant || !vocab.ready() ||
        meta.arch_id != tables.str(tables.header().arch_id) ||
        meta.quant != tables.str(tables.header().quant) || !*meta.arch_id || *meta.quant ||
        meta.n_layers != r.trunk ||
        r.trunk <= 0 || source == in::Source::Missing || source != r.source ||
        loaded_chat.empty() || loaded_chat != r.effective_chat() ||
        rows.data() == r.rows.data() || !in::detail::same_rows(r.rows, rows)) return {};
    return in::RankUse{cfg, tables, meta.arch_id, std::string_view(meta.quant), rows,
                       static_cast<int32_t>(meta.n_layers), source, loaded_chat};
}
}  // namespace detail

#if defined(BRL_BRT_PPC_CONSUME)
struct Inspection {
    ppc_launch::Result result{};  // preserves peer and control status
    in::RankEvidence consumed{};  // empty on every failure
};

// A synchronous borrow. The process set and this Engine's exact share are
// kept alive by select() through the callback and checked again on return.
// No borrow, job or transport user may outlive the callback.
class Selected final {
    friend struct Adapter;
    Selected(const rad::Engine& e, const rad::Registry& r, const rad::Plugin& p,
             const in::RankUse& u) : engine(e), registry(r), architecture(p), use(u) {}
public:
    Selected(const Selected&) = delete;
    Selected& operator=(const Selected&) = delete;
    const rad::Engine& engine;
    const rad::Registry& registry;
    const rad::Plugin& architecture;
    const in::RankUse& use;
};

struct Selection {
    ppc_launch::Result result{};
    ppc_agreement::Report owners{};
    ppc_agreement::Cleanup cleanup{};
    bool detached{}, settled{};
    [[nodiscard]] bool complete() const noexcept {
        return result.error == ppc_launch::Error::Ok && owners.complete() && detached &&
               settled && cleanup.clean() && !cleanup.mapping_failed;
    }
};

struct Adapter final {
    // The result borrows both the engine and the protected reader. It
    // cannot witness use until Owner checks the borrowed values in place.
    [[nodiscard]] static std::optional<in::RankUse> read(const in::Reader& reader,
        std::unique_ptr<rad::Engine>& fresh, int index, int& status);
    // Trusted integration supplies the already linked control, independent
    // authority, frozen seed and fresh policy/device samples. Never retain
    // references passed to sample or visit.
    using Sample = bool (*)(void*, const rad::Config&, ppc_launch::RankFacts&);
    using Visit = ppc_launch::Result (*)(void*, const Selected&);
    // Opens, consumes and finishes its own rank guards. No caller-provided
    // registry, pick, cleanup receipt or transport publication.
    [[nodiscard]] static Selection select(rad::ppc::Ctl& ctl,
        const ppc_launch::Descriptor& descriptor, const ppc_agreement::Authority& authority,
        const std::string& profile, const std::string& profiles_root, const std::string& build_root,
        std::span<const in::Digest> manifest, HANDLE supervisor, std::uint64_t seed,
        Sample sample, Visit visit, void* context) noexcept;
    // Legacy inspection only. Its caller owns Rank through checked finish.
    [[nodiscard]] static Inspection inspect(ppc_agreement::Rank& rank, rad::ppc::Ctl& ctl,
        const ppc_launch::Descriptor& descriptor, const ppc_agreement::Authority& authority,
        const std::string& build_root, std::span<const in::Digest> manifest,
        HANDLE supervisor, std::uint64_t seed,
        Sample sample, void* context) noexcept;
};
#endif
}  // namespace brl::brt::ppc_consume
#endif
