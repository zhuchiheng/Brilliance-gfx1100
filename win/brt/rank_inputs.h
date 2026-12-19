/* private DS1214 TP2 input owner. No device access or admission grant.
 * Hold the three read-only guards until all Engine users have joined. */
#pragma once
#if defined(_WIN32)
#include "brt/ppc_identity_win32.h"
#include <atomic>
#include <cstring>

namespace brl::brt::rank_inputs {
namespace id = ppc_identity::detail;
namespace detail {
inline bool pair(const std::vector<std::string>& order) {
    return order.size() == 2 && order[0] == "0000:03:00.0" && order[1] == "0000:09:00.0";
}
inline constexpr char root[] = "D:/models/hf/Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD/";
inline constexpr char name[] = "deepseek-v4.1-flash";

// Test host 98ba. The model uses its full live file stamp and a recorded file
// identity, not a checksum of the 270 GB payload.
inline bool model_stamp(const id::Stamp& s) {
    return s.valid() && s.links == 1 && s.serial == 9518021946387626790ull &&
        s.bytes == 270517260288LL && s.written == 134418036235326412LL &&
        s.id == decltype(s.id){0x7c, 0x1c, 0, 0, 0, 0, 2};
}

inline bool text(id::File& file, std::string_view hex, std::string& out) {
    if (!file.stable() || file.stamp.links != 1 || hex.size() != file.sha.size() * 2 ||
        file.stamp.bytes <= 0 || uint64_t(file.stamp.bytes) > id::kText) return false;
    constexpr char digits[] = "0123456789abcdef";
    for (size_t i = 0; i < file.sha.size(); ++i) {
        if (hex[2*i] != digits[file.sha[i] >> 4] || hex[2*i+1] != digits[file.sha[i] & 15])
            return false;
    }
    std::string bytes(size_t(file.stamp.bytes), '\0');
    DWORD n{};
    id::Sha hash;
    ppc_identity::Digest digest{};
    const auto h = file.handle.get();
    if (!SetFilePointerEx(h, LARGE_INTEGER{}, nullptr, FILE_BEGIN) ||
        !ReadFile(h, bytes.data(), DWORD(bytes.size()), &n, nullptr) || n != bytes.size() ||
        !hash.raw(bytes.data(), n) || !hash.finish(digest) || digest != file.sha ||
        bytes.find('\0') != bytes.npos || bytes.find('\x1a') != bytes.npos || !file.stable()) return false;
    out = std::move(bytes);
    return true;
}

inline bool layout(const rad::Config& c) {
    return c.tp == 2 && !c.process_per_card && c.ppc_rank == -1 &&
        c.served_model_name == name && c.model == std::string(root) + "deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad" &&
        c.override_chat_template == std::string(root) + "deepseek41-1214-minja.jinja" &&
        c.tp_wire_exact == 1 && c.p2p == rad::RAD_P2P_OFF && !c.tp_attn_rows &&
        c.deterministic && c.placement == "expert_tiered" && c.weights_disk_tier &&
        c.weights_file_relayout && c.host_pool_mib == 2560 && c.expert_ram_mib == 256 &&
        c.mm_max_patches == 0 && c.checkpoint_slots == 2 &&
        c.max_ctx == 32768 && c.max_seqs == 1 && c.max_tok == 512 && c.kv_cache_dtype == "bf16" &&
        !c.n_spec && c.ngram_placement == rad::TablePlacement::Disk && c.ngram_share_dir.empty() &&
        c.ngram_disk_dir.empty() && !c.ngram_warm && c.override_add_bos == 1 && !c.weight_prefetch &&
        c.expert_profile.empty() && c.weight_sidecar.empty() && c.draft_model.empty() &&
        c.plugin_options.empty() && !c.copyless_residents && !c.plan_only && !c.proceed_incompatible &&
        c.kernel_hierarchy.size() == 2 && c.kernel_hierarchy[0] == "libr4d" && c.kernel_hierarchy[1] == "libref";
}

inline bool parsed(const rad::fleet::FleetConfig& fc, int port) {
    if (fc.models.size() != 1 || !fc.virtuals.empty() || !fc.groups.empty() || !fc.cards.empty() ||
        !fc.disk_tier.empty() || fc.host_mib || fc.load_timeout_ms != 1200000 || port <= 0 || port > 65535)
        return false;
    const auto& m = fc.models.front();
    const auto& c = m.cfg;
    if (m.name != name || !m.aliases.empty() || !m.cards.empty() || !c.devices.empty() ||
        !layout(c) || c.host != "127.0.0.1" || c.port != port || c.api_key.empty() ||
        c.api_key_env.empty() || c.keyless_remote_access || !c.trusted_proxies.empty() ||
        !c.allow_hosts.empty() || id::path(c.radiance_home).empty()) return false;
    std::map<std::string, std::string> given{
        {"--host","server.host"}, {"--port","environment (BRILLIANCE_SERVER_PORT)"},
        {"--api-key-env","environment (BRILLIANCE_SERVER_API_KEY)"}, {"--kernels","server.kernels"},
        {"--radiance-home","environment (RADIANCE_HOME)"}, {"--served-model-name",std::string("models.") + name}
    };
    for (auto key : {"checkpoint-slots","deterministic","expert-ram-mib","host-pool-mib","kv-cache-dtype","max-model-len",
                     "max-num-batched-tokens","max-num-seqs","mm-max-patches","model","ngram-placement","num-speculative-tokens",
                     "override-add-bos","override-chat-template","p2p","placement","tp","tp-wire","weight-prefetch",
                     "weights-disk-tier"})
        given.emplace(std::string("--") + key, std::string("models.") + name + "." + key);
    return c.given == given;
}
}  // namespace detail

class Owner final {
    id::File profile_, model_, chat_;
    std::string chat_text_;
    bool tried_{}, ready_{}, finished_{};
    std::atomic<bool> model_seen_{}, chat_seen_{}, failed_{};
    bool refuse() noexcept { failed_.store(true); return false; }
public:
    Owner() = default;
    Owner(const Owner&) = delete;
    Owner& operator=(const Owner&) = delete;
    [[nodiscard]] bool load(const std::string& path, int port, rad::fleet::FleetConfig& fc) {
        if (std::exchange(tried_, true) || finished_ || failed_) return refuse();
        uint64_t left = 2 * id::kText;
        std::string yaml;
        rad::fleet::FleetConfig parsed;
        if (!profile_.acquire(id::Role::Profile, id::path(path), left) ||
            !detail::text(profile_, "6314b1938347e0378cd927ca912bd8456139aeef56b16bc2edf8045a49f8ba60", yaml) ||
            rad::fleet::parse(yaml, path, &parsed) != RAD_OK) return refuse();
        rad::fleet::resolve_beside(path, &parsed);
        if (!detail::parsed(parsed, port)) return refuse();
        const auto& c = parsed.models.front().cfg;
        if (!model_.acquire(id::Role::Model, id::path(c.model), left) || !detail::model_stamp(model_.stamp) ||
            !chat_.acquire(id::Role::Template, id::path(c.override_chat_template), left) ||
            !detail::text(chat_, "ed570d906c5c10fef36598c2456e978ef903865f758dbb67a82e41a2b37dc20a", chat_text_))
            return refuse();
        size_t n = 0;
        for (size_t i = 0; i < chat_text_.size(); ++i) {
            if (chat_text_[i] == '\r' && i + 1 < chat_text_.size() && chat_text_[i+1] == '\n') continue;
            chat_text_[n++] = chat_text_[i];
        }
        chat_text_.resize(n);
        if (chat_text_.empty() || !profile_.stable() || !model_.stable() || !chat_.stable()) return refuse();
        fc = std::move(parsed);
        ready_ = true;
        return true;
    }
    [[nodiscard]] bool model(HANDLE h) noexcept {
        if (!ready_ || finished_ || failed_ || h == model_.handle.get() || !model_.matches(h)) return refuse();
        model_seen_.store(true);
        return true;
    }
    [[nodiscard]] bool chat(const std::string& path, std::string& out) {
        if (!ready_ || finished_ || failed_ || !model_seen_ || chat_seen_.exchange(true) ||
            id::path(path) != chat_.name || !chat_.stable()) return refuse();
        out = chat_text_;
        return true;
    }
    [[nodiscard]] bool intact() const {
        return ready_ && !finished_ && !failed_ && profile_.stable() && model_.stable() && chat_.stable();
    }
    [[nodiscard]] bool consumed() const { return model_seen_ && chat_seen_ && intact(); }
    [[nodiscard]] bool matches(const rad::Config& c, const std::vector<std::string>& order) const {
        return detail::pair(order) && detail::layout(c) && id::path(c.model) == model_.name &&
               id::path(c.override_chat_template) == chat_.name && intact();
    }
    // Only after the last reader joins. Attempt every close after a refusal.
    [[nodiscard]] bool finish() noexcept {
        if (finished_) return false;
        bool ok = false;
        try { ok = consumed(); } catch (...) {}
        finished_ = true;
        for (auto* f : {&chat_, &model_, &profile_})
            if (f->handle && !CloseHandle(f->handle.release())) ok = false;
        return ok;
    }
};
}  // namespace brl::brt::rank_inputs
#endif
