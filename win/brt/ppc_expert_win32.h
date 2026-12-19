/* W6 private expert profiles. One serial owner, held until all consumers
 * have joined. The map's identity does not prove target model compatibility,
 * rank-local expert coverage, or any traffic from a speculative head. */
#pragma once

#if defined(_WIN32)
#include "brt/ppc_identity_win32.h"
#include "brt/ppc_profiles.h"
#include "place/xstats.h"

namespace brl::brt::ppc_profiles {

class ExpertMap final {
    using Native = card_file::detail::Win32;
    using Stamp = card_file::detail::Stamp;
    using Sha = ppc_identity::detail::Sha;
    enum class State { Empty, Held, Failed, Closed };
    State state_ = State::Empty;
    bool readers_closed_ = true;
    card_file::WindowsOwner guard_;
    std::wstring name_;
    Stamp stamp_{};
    ppc_launch::Digest content_{};
    Family family_ = Family::Unsupported;

    bool refuse() noexcept {
        if (state_ != State::Closed) state_ = State::Failed;
        return guard_.refuse();
    }

    // All allocation occurs outside this function. Every reader, even on a
    // short read or stamp mismatch, has exactly one checked close.
    bool read(std::string* bytes) noexcept {
        Native os;
        HANDLE h = os.open(name_.c_str());
        if (!os.valid(h)) return false;
        Stamp now{};
        DWORD got{};
        const auto matched = [&] { return guard_.check(card_file::Reader::Main, h); };
        bool ok = matched() && os.read(h, now) && now.valid() && now.links == 1;
        if (bytes) {
            ok = ok && guard_.check_size(static_cast<std::int64_t>(bytes->size())) &&
                 ReadFile(h, bytes->data(), static_cast<DWORD>(bytes->size()), &got, nullptr) &&
                 got == bytes->size();
            if (ok) stamp_ = now;
        } else {
            ok = ok && now == stamp_;
        }
        ok = ok && matched();
        if (!os.close(h)) readers_closed_ = false;
        return readers_closed_ && ok;
    }

public:
    // root is independently supplied. The caller first checks the untouched
    // fleet configuration with classify(). Never infer a family from a filename.
    [[nodiscard]] bool load(Family family, const std::string& root, const std::string& path,
                            std::vector<RadFileProfile>& rows, int32_t& trunk) noexcept try {
        rows.clear();
        trunk = -1;
        if (state_ != State::Empty || !detail::root(root)) return refuse();
        state_ = State::Failed;
        const auto* rule = family == Family::Ernie55Iq3rsDspark ? &detail::ernie :
                           family == Family::Glm53FlashMtp ? &detail::glm : nullptr;
        if (!rule || !rule->expert_bytes || rule->expert_bytes > ppc_identity::detail::kText ||
            path != root + "\\red\\../" + rule->expert) return refuse();
        name_ = ppc_identity::detail::path(path);
        if (name_.empty() || name_ != ppc_identity::detail::path(root + "\\" + rule->expert) ||
            !guard_.acquire(name_)) return refuse();

        std::string bytes(static_cast<size_t>(rule->expert_bytes), '\0');
        Sha hash;
        if (!read(&bytes) || !hash.raw(bytes.data(), bytes.size()) || !hash.finish(content_) ||
            !detail::digest(content_, rule->expert_sha)) return refuse();
        // Parse the very same buffer. A path reopen here would lose that guarantee.
        std::vector<RadFileProfile> parsed;
        int32_t layers = -1;
        if (rad::xs_profile_parse(path, bytes, &parsed, &layers) != RAD_OK ||
            parsed.empty() || layers <= 0 || !read(nullptr)) return refuse();
        family_ = family;
        state_ = State::Held;
        rows.swap(parsed);
        trunk = layers;
        return true;
    } catch (...) {
        return refuse();
    }

    // Compare this value across independent readers, never just the content hash.
    [[nodiscard]] bool identity(ppc_launch::Digest& out) noexcept {
        out = {};
        if (state_ != State::Held || !read(nullptr)) return refuse();
        Sha h;
        h.text("brl.ppc.expert.v1");
        h.number(static_cast<std::uint64_t>(family_));
        h.wide(name_);
        h.wide(stamp_.volume.data());
        h.number(stamp_.serial);
        h.field(stamp_.id.data(), stamp_.id.size());
        h.number(stamp_.bytes);
        h.number(stamp_.created);
        h.number(stamp_.written);
        h.number(stamp_.changed);
        h.number(stamp_.attributes);
        h.number(stamp_.links);
        h.digest(content_);
        return h.finish(out) || refuse();
    }

    [[nodiscard]] card_file::Finish finish() noexcept {
        if (state_ == State::Closed) return {};
        if (state_ != State::Held || !read(nullptr)) refuse();
        state_ = State::Closed;
        // The protected handle and its independent read handles each owe a close.
        const auto guard = guard_.finish();
        return {guard.intact && readers_closed_, guard.released && readers_closed_};
    }
};

}  // namespace brl::brt::ppc_profiles
#endif
