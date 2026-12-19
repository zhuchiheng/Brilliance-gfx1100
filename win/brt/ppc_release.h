// Private staged supervisor. The callbacks operate on already owned handles.
// A failed stage can still own the final suspended child (e.g. a failed time query).
#pragma once
#include <cstddef>

namespace brl::brt {
template<class Publish, class Abort, class Resume>
[[nodiscard]] bool release_ranks(std::size_t owned, std::size_t world, bool staged,
                                 Publish publish, Abort abort, Resume resume) noexcept {
    bool ok = false;
    if (staged && owned == world && (world == 2 || world == 4)) {
        try { ok = publish(); }
        catch (...) { ok = false; }
    }
    if (!ok) abort();
    for (std::size_t r = 0; r < owned; ++r) {
        if (!resume(r)) {
            if (ok) abort();
            ok = false;
        }
    }
    return ok;
}
}  // namespace brl::brt
