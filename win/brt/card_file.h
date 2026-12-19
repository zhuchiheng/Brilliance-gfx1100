/* card_file.h -- private cold TP1 container guard. No path, pointer to a view,
 * cached sample or result from another open can stand in for a borrowed handle.
 * Windows binding in card_file_win32.h. */
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <string>
#include <string_view>

namespace brl::brt::card_file {

enum class Reader { Main, Sweep, Mover, Warmer };

// One fresh file per call, including the preliminary probe. Report refusal
// before asking for work, even if every segment is already taken. Work may
// return with no segment or on cancellation. Its locks must be gone before
// abort acquires the queue mutex. The caller collects errors after joining.
template<class Guard, class File, class Open, class Work, class Abort>
void sweep_reader(Guard& guard, File& file, Open open, Work work, Abort abort) noexcept {
    auto refuse = [&] {
        guard.refuse();
        abort();
    };
    bool opened = false;
    try {
        opened = open();
        if (!opened || !guard.check(Reader::Sweep, file.file().native()) ||
            !guard.check_size(file.size())) {
            refuse();
        } else {
            work();
        }
    } catch (...) {
        refuse();
    }
    // A rejected or throwing open can already own a native handle. Consume
    // it once, independently of the guard state and any earlier refusal.
    if ((opened || file.file().valid()) && !file.close_sweep()) refuse();
}

// Lives outside Engine. A release failure is sticky even if another close
// sees an already empty descriptor. A guard receipt covers a different handle.
class MainReceipt final {
public:
    [[nodiscard]] bool begin() noexcept {
        if (begun_) invalid_ = true;
        begun_ = true;
        return !invalid_;
    }
    void mapping(bool view, bool section_closed) noexcept {
        if (!begun_ || mapped_ || ended_ || !view || !section_closed) invalid_ = true;
        mapped_ = true;
    }
    void finish(bool unmapped, bool descriptor_closed) noexcept {
        if (!mapped_ || ended_ || !unmapped || !descriptor_closed) invalid_ = true;
        ended_ = true;
    }
    bool ready() const noexcept { return begun_ && mapped_ && !ended_ && !invalid_; }
    bool complete() const noexcept { return begun_ && mapped_ && ended_ && !invalid_; }
private:
    bool begun_ = false, mapped_ = false, ended_ = false, invalid_ = false;
};

namespace detail {

/* GetFinalPathNameByHandleW(VOLUME_NAME_GUID) on the resolved object.
 * Keep only the mounted volume. A named stream can have the base file's ID
 * AND length, so reject ':' anywhere in the volume-relative name. */
using Volume = std::array<wchar_t, 50>;
inline bool volume_root(std::wstring_view name, Volume& out) noexcept {
    constexpr std::wstring_view prefix = LR"(\\?\Volume{)";
    constexpr auto end = prefix.size() + 36;
    static_assert(end + 3 == Volume{}.size());
    if (!name.starts_with(prefix) || name.size() <= end + 2 || name[end] != L'}' ||
        name[end + 1] != L'\\' || name.find(L':') != name.npos || name.find(L'\0') != name.npos)
        return false;
    bool nonzero = false;
    for (unsigned i = 0; i < 36; ++i) {
        const wchar_t c = name[prefix.size() + i];
        if (i == 8 || i == 13 || i == 18 || i == 23) {
            if (c != L'-') return false;
        } else {
            if (!(c >= L'0' && c <= L'9') && !(c >= L'a' && c <= L'f') &&
                !(c >= L'A' && c <= L'F')) return false;
            nonzero |= c != L'0';
        }
    }
    if (!nonzero) return false;
    name.copy(out.data(), end + 2);
    out[end + 2] = L'\0';
    return true;
}

struct Stamp {
    Volume volume{};
    std::uint64_t serial = 0;
    std::array<unsigned char, 16> id{};
    std::int64_t bytes = 0, created = 0, written = 0, changed = 0;
    std::uint32_t attributes = 0, links = 0;
    bool fixed_disk = false, directory = false, deleting = false;

    bool valid() const noexcept {
        return fixed_disk && !directory && !deleting && volume[0] && serial &&
               id != decltype(id){} && bytes > 0 && created > 0 && written > 0 &&
               changed > 0 && attributes && links;
    }
    bool same_object(const Stamp& b) const noexcept {
        return volume == b.volume && serial == b.serial && id == b.id;
    }
    bool operator==(const Stamp&) const = default;
};

}  // namespace detail

/* 'intact' covers the guard and the checks actually submitted, never coverage
 * of call sites. 'released' concerns only the private handle. */
struct Finish {
    bool intact = false;
    bool released = false;
};

/* One owner per attempt, outside the Engine's lifetime. Acquire once on the
 * starter, then check Main before launching readers. Concurrent checks are OK
 * with independent, live borrows. Seal starts, drain and join before finish
 * or destruction. A check cannot protect a borrower from its own concurrent
 * close. Port methods are nonthrowing and do not retain borrows. */
template<class Port>
class Owner final {
public:
    using Handle = typename Port::Handle;
    explicit Owner(Port port = {}) noexcept : port_(port) {}
    Owner(const Owner&) = delete;
    Owner& operator=(const Owner&) = delete;
    ~Owner() { if (!finished_) (void)finish(); }

    [[nodiscard]] bool acquire(const std::wstring& path) noexcept {
        if (started_ || finished_ || failed_ || path.empty() || path.find(L'\0') != path.npos)
            return refuse();
        started_ = true;
        guard_ = port_.open(path.c_str());
        if (!port_.valid(guard_)) return refuse();
        if (!port_.protect(guard_)) {
            // Still the just-created private handle. Never retry an uncertain close.
            close_ok_ = port_.close(guard_);
            return refuse();
        }
        protected_ = true;
        if (!owned() || !port_.read(guard_, original_) || !original_.valid()) return refuse();
        sampled_ = true;
        return stable();
    }

    /* No reader token is cached, including when Windows recycles a value.
     * Check after the successful open, before use, and again at handoff. */
    [[nodiscard]] bool check(Reader who, Handle borrowed) noexcept {
        if (!sampled_ || finished_ || failed_ || !port_.valid(borrowed) || borrowed == guard_)
            return refuse();
        switch (who) {
        case Reader::Main: break;
        case Reader::Sweep:
        case Reader::Mover:
        case Reader::Warmer:
            if (!main_seen_) return refuse();
            break;
        default: return refuse();
        }
        detail::Stamp a{}, b{};
        if (!stable() || !port_.read(borrowed, a) || a != original_ ||
            !port_.read(borrowed, b) || b != original_ || !stable()) return refuse();
        if (who == Reader::Main) main_seen_ = true;
        return !failed_;
    }

    /* Compare the size actually used for a view or cached by a consumer. */
    [[nodiscard]] bool check_size(std::int64_t bytes) noexcept {
        if (!main_seen_ || bytes != original_.bytes) return refuse();
        return stable();
    }

    [[nodiscard]] bool stable() noexcept {
        if (!sampled_ || finished_ || failed_ || !same_guard()) return refuse();
        return !failed_;
    }

    /* Also latch a failed borrower open, I/O, close or unmap. A refusal
     * never drops protection out from under the remaining readers. */
    bool refuse() noexcept {
        failed_ = true;
        return false;
    }

    [[nodiscard]] Finish finish() noexcept {
        if (finished_) return {};
        finished_ = true;
        if (!protected_) return {false, close_ok_};
        // Recheck even after a borrower failed. Never unprotect a suspect
        // handle, or retry CloseHandle on a possibly recycled value.
        const bool unchanged = sampled_ && same_guard();
        if (!owned() || !port_.unprotect(guard_)) return {};
        const bool closed = port_.close(guard_);
        return {closed && unchanged && main_seen_ && !failed_, closed};
    }

private:
    bool owned() noexcept {
        if (lost_ || !port_.protected_only(guard_)) {
            lost_ = true;
            return false;
        }
        return true;
    }
    bool same_guard() noexcept {
        detail::Stamp now{};
        if (!owned()) return false;
        if (!port_.read(guard_, now)) {
            // No positive identity at final close: quarantine until process exit.
            if (finished_) lost_ = true;
            return false;
        }
        if (!original_.same_object(now)) lost_ = true;
        return owned() && now == original_;
    }

    const Port port_;
    Handle guard_{};
    detail::Stamp original_{};
    bool started_ = false, protected_ = false, sampled_ = false;
    bool finished_ = false, close_ok_ = true;
    std::atomic<bool> main_seen_{false}, failed_{false}, lost_{false};
};

}  // namespace brl::brt::card_file
