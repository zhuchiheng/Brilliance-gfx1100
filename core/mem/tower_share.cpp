/* tower_share.cpp -- see tower_share.h. */
#include "tower_share.h"

#include "../device/device.h"
#if defined(_WIN32)
#include "../device/tower_pin.h"
#include "brt/card_attempt_monitor.h"
#endif
#include "../format/encoding.h"
#include "../format/radfile.h"
#include "../format/share.h"
#include "../rad_internal.h"
#include "../util/simd.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <map>
#include <mutex>
#include <thread>

namespace rad {

struct TowerEntry {
    enum class State { Filling, Ready, Withdrawn };
    std::string key;            /* empty for a private allocation, which is never in g_entries */
    uint8_t*    base = nullptr;
    int64_t     bytes = 0;
    int         holders = 0;
    State       state = State::Filling;
#if defined(_WIN32)
    uint64_t    serial = 0, digest = 0; // nonzero serial only for an exclusive fill
#endif
};

namespace {

std::mutex                                         g_mu;
std::condition_variable                            g_cv;
std::map<std::string, std::shared_ptr<TowerEntry>> g_entries;   /* by id and digest */
#if defined(_WIN32)
// Indexed by layout alone, so a different digest cannot bypass exclusion.
// Never use this table to reduce another engine's pin reservation.
std::map<std::string, std::shared_ptr<TowerEntry>> g_exclusive;
uint64_t g_serial = 0;
#endif

std::string key_of(const std::string& id, uint64_t digest) {
    return fmt("%s-%016llx", id.c_str(), (unsigned long long)digest);
}

/* Under g_mu. */
void drop(TowerEntry& e) {
    if (--e.holders > 0) return;
#if defined(_WIN32)
    // A woken waiter can still own the entry object after its final
    // holder has left. It must not inherit Ready with a released base.
    e.state = TowerEntry::State::Withdrawn;
#endif
    if (!e.key.empty()) {
        const auto it = g_entries.find(e.key);
        if (it != g_entries.end() && it->second.get() == &e) g_entries.erase(it);
    }
    rad_dev_free(e.base, RAD_MEM_HOST_MAPPED);
    e.base = nullptr;
}

}  // namespace

int tower_layouts(const Program& prog, const std::vector<rad_weight>& weights, const RadFile* file,
                  int world, int index, std::vector<TowerLayout>* out, std::string* why) {
    if (!out || !why) return RAD_E_INVAL;
    struct Part {
        std::string desc;
        rad_weight  w;
        std::vector<std::pair<const uint8_t*, int64_t>> src;
    };
    std::vector<Part> parts[2];   /* held whole, cut into shares */
    for (rad_weight wi : weights) {
        const WeightInfo& w = prog.weights[wi];
        if (!file) {
            parts[0].push_back(Part{ std::string(), wi, {} });
            continue;
        }
        const RadFileEntry* e = file->find(w.source);
        if (!e && w.decl.optional) continue;   /* the load skips it too */
        if (!e) {
            *why = fmt("'%s' is declared over '%s', which is not in %s", w.name.c_str(),
                       w.source.c_str(), file->path());
            return RAD_E_NOTFOUND;
        }
        PlaneShare sh[RAD_ENC_MAX_PLANES];
        std::string cut;
        if (weight_share(w, file->encoding(*e), e->rank, e->shape, world, index, sh, &cut) !=
            RAD_OK) {
            *why = fmt("'%s': %s", w.name.c_str(), cut.c_str());
            return RAD_E_SHAPE;
        }
        bool whole = true;
        std::vector<std::pair<const uint8_t*, int64_t>> src;
        std::string d = w.source + "\n" + enc_name(file->encoding(*e));
        for (uint32_t k = 0; k < e->rank; ++k) d += fmt(" %lld", (long long)e->shape[k]);
        d += fmt("\n%s %d%d%d %u", w.layout_tag.c_str(), (int)w.identity, (int)w.widen,
                 (int)w.narrow, (unsigned)w.stored_dtype);
        for (uint32_t k = 0; k < w.stored_rank; ++k)
            d += fmt(" %lld", (long long)w.stored_shape[k]);
        d += fmt(" %lld %lld\n", (long long)w.stored_bytes, (long long)w.align);
        for (int k = 0; k < w.n_sel; ++k) {
            const RadFilePlane& pl = file->plane(*e, w.sel[k]);
            const int64_t plane = (int64_t)pl.bytes, rb = sh[k].row_bytes;
            int64_t taken = 0;
            d += fmt("%d %lld", (int)w.sel[k], (long long)plane);
            for (const PlaneShare::Rect& q : sh[k].rects) {
                d += fmt(" %lld,%lld,%lld,%lld", (long long)q.row0, (long long)q.rows,
                         (long long)q.byte0, (long long)q.bytes);
                taken += q.rows * q.bytes;
                /* The bytes the load reads, as it reads them (engine_load.cpp). */
                const uint8_t* at = file->data(pl) + q.row0 * rb + q.byte0;
                if (q.byte0 == 0 && q.bytes == rb)
                    src.push_back({ at, q.rows * q.bytes });
                else
                    for (int64_t r = 0; r < q.rows; ++r) src.push_back({ at + r * rb, q.bytes });
            }
            if (taken != plane) whole = false;
            d += "\n";
        }
        for (int32_t r : w.row_order) d += fmt("%d ", (int)r);
        parts[whole ? 0 : 1].push_back(Part{ std::move(d), wi, std::move(src) });
    }
    for (std::vector<Part>& ps : parts) {
        if (ps.empty()) continue;
        if (file)
            std::sort(ps.begin(), ps.end(),
                      [](const Part& a, const Part& b) { return a.desc < b.desc; });
        TowerLayout lay;
        uint64_t h = kFnv1a64Basis;
        for (const Part& p : ps) {
            const WeightInfo& w = prog.weights[p.w];
            h = fnv1a64(p.desc, h);
            lay.bytes = align_up(lay.bytes, std::max<int64_t>(w.align, RAD_ALIGN_UNIT));
            lay.at.push_back({ p.w, lay.bytes });
            lay.bytes += w.stored_bytes;
            lay.planes.insert(lay.planes.end(), p.src.begin(), p.src.end());
        }
        if (file) lay.id = fmt("%016llx", (unsigned long long)h);
        out->push_back(std::move(lay));
    }
    return RAD_OK;
}

uint64_t tower_digest(const std::vector<std::pair<const uint8_t*, int64_t>>& parts) {
    /* Each part in 64 MiB pieces, each hashed alone through eight lanes (util/simd.h, XXH3's
     * accumulation) and folded in order, so the threads may take the pieces in any order. The
     * parts' lengths are folded too: bytes moved from one part to the next are other content. */
    constexpr int64_t kPiece = (int64_t)64 << 20;
    struct Piece { const uint8_t* p; int64_t n; };
    std::vector<Piece> pieces;
    for (const auto& part : parts)
        for (int64_t o = 0; o < part.second; o += kPiece)
            pieces.push_back(Piece{ part.first + o, std::min(kPiece, part.second - o) });
    std::vector<uint64_t> h(pieces.size());
    std::atomic<size_t> next{ 0 };
    auto work = [&] {
        for (size_t i; (i = next.fetch_add(1)) < pieces.size();) {
            const Piece& q = pieces[i];
            uint64_t lane[8] = { 0xc2b2ae3d27d4eb4full, 0x9e3779b185ebca87ull,
                                 0x165667b19e3779f9ull, 0x85ebca77c2b2ae63ull,
                                 0x27d4eb2f165667c5ull, 0x9e3779b97f4a7c15ull,
                                 0x94d049bb133111ebull, 0xbf58476d1ce4e5b9ull };
            const size_t stripes = (size_t)q.n / 64;
            simd::stripe_acc_u64x8(lane, q.p, stripes);
            uint64_t a = splitmix64((uint64_t)q.n);
            for (int j = 0; j < 8; ++j) a = splitmix64(a ^ lane[j]) + (uint64_t)j;
            for (int64_t k = (int64_t)stripes * 64; k < q.n; ++k) a = splitmix64(a ^ q.p[k]);
            h[i] = a;
        }
    };
    const size_t nt = std::max<size_t>(
        1, std::min<size_t>({ 16, (size_t)std::thread::hardware_concurrency(), pieces.size() }));
#if defined(_WIN32)
    // A partial thread launch must finish before the digest buffers unwind.
    std::vector<std::jthread> th;
#else
    std::vector<std::thread> th;
#endif
    for (size_t t = 1; t < nt; ++t) th.emplace_back(work);
    work();
    for (auto& t : th) t.join();
    uint64_t d = kFnv1a64Basis;
    for (const auto& part : parts) d = fnv1a64(&part.second, sizeof part.second, d);
    for (uint64_t x : h) d = fnv1a64(&x, sizeof x, d);
    return d;
}

int tower_share_acquire(const std::string& id, uint64_t digest, int64_t bytes, TowerHold* out,
                        std::string* why) {
    if (!out || !why || bytes <= 0) return RAD_E_INVAL;
#if defined(_WIN32)
    if (out->entry || out->base || out->bytes || out->fill || id.find('\0') != id.npos)
        return RAD_E_INVAL;
#endif
    *out = TowerHold{};
    const std::string key = id.empty() ? std::string() : key_of(id, digest);
    std::unique_lock<std::mutex> lk(g_mu);
    for (;;) {
#if defined(_WIN32)
        if (g_exclusive.count(id)) {
            *why = "the encoder layout is reserved by a private load";
            return RAD_E_STATE;
        }
#endif
        const auto it = key.empty() ? g_entries.end() : g_entries.find(key);
        if (it == g_entries.end()) break;
        const std::shared_ptr<TowerEntry> e = it->second;
        g_cv.wait(lk, [&] { return e->state != TowerEntry::State::Filling; });
        if (e->state != TowerEntry::State::Ready) continue;   /* withdrawn: start over */
#if defined(_WIN32)
        if (!e->base || e->bytes != bytes || e->holders <= 0 || e->holders == INT32_MAX) {
            *why = "inconsistent encoder allocation";
            return RAD_E_STATE;
        }
#endif
        ++e->holders;
        *out = TowerHold{ e, e->base, e->bytes, false };
        return RAD_OK;
    }
    /* Pinned outside the lock, which a pin of tens of GiB would hold for seconds; a holder
     * arriving meanwhile waits for the fill as for any other. */
    auto e = std::make_shared<TowerEntry>();
    e->key = key;
    e->bytes = bytes;
    e->holders = 1;
    if (!key.empty()) g_entries[key] = e;
    lk.unlock();
#if defined(_WIN32)
    uint8_t* base = nullptr;
    try { base = static_cast<uint8_t*>(rad_dev_alloc(bytes, RAD_MEM_HOST_MAPPED)); }
    catch (...) {
        lk.lock();
        e->state = TowerEntry::State::Withdrawn;
        if (!key.empty()) g_entries.erase(key);
        lk.unlock();
        g_cv.notify_all();
        throw;
    }
#else
    uint8_t* base = static_cast<uint8_t*>(rad_dev_alloc(bytes, RAD_MEM_HOST_MAPPED));
#endif
    lk.lock();
    if (!base) {
#if !defined(_WIN32)
        *why = fmt("pinning %s: %s", humanb(bytes).c_str(), rad_dev_last_error());
#endif
        e->state = TowerEntry::State::Withdrawn;
        drop(*e);
        lk.unlock();
        g_cv.notify_all();
#if defined(_WIN32)
        // Even allocation of the diagnostic may fail. Wake waiters first.
        *why = fmt("pinning %s: %s", humanb(bytes).c_str(), rad_dev_last_error());
#endif
        return RAD_E_NOMEM;
    }
    e->base = base;
    *out = TowerHold{ e, base, bytes, true };
    return RAD_OK;
}

void tower_share_ready(TowerHold* h) {
    if (!h || !h->entry || !h->fill) return;
    {
        std::lock_guard<std::mutex> lk(g_mu);
#if defined(_WIN32)
        if (h->entry->serial || h->entry->state != TowerEntry::State::Filling) return;
#endif
        h->entry->state = TowerEntry::State::Ready;
    }
    h->fill = false;
    g_cv.notify_all();
}

void tower_share_release(TowerHold* h) {
    if (!h || !h->entry) return;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        TowerEntry& e = *h->entry;
#if defined(_WIN32)
        if (e.serial || !e.holders) return;
#endif
        if (h->fill && e.state == TowerEntry::State::Filling) {
            e.state = TowerEntry::State::Withdrawn;
            const auto it = g_entries.find(e.key);
            if (it != g_entries.end() && it->second.get() == &e) g_entries.erase(it);
        }
        drop(e);
    }
    g_cv.notify_all();
    *h = TowerHold{};
}

bool tower_share_held(const std::string& id) {
    if (id.empty()) return false;
    std::lock_guard<std::mutex> lk(g_mu);
    const std::string prefix = id + "-";
    const auto it = g_entries.lower_bound(prefix);
    return it != g_entries.end() && it->first.compare(0, prefix.size(), prefix) == 0;
}

bool tower_share_held(const std::string& id, uint64_t digest) {
    if (id.empty()) return false;
    std::lock_guard<std::mutex> lk(g_mu);
    return g_entries.count(key_of(id, digest)) > 0;
}

int64_t tower_share_freed_by(const std::vector<TowerHold>& holds) {
    std::lock_guard<std::mutex> lk(g_mu);
    int64_t n = 0;
    for (const TowerHold& h : holds)
#if defined(_WIN32)
        if (h.entry && !h.entry->serial && h.entry->holders == 1) n += h.entry->bytes;
#else
        if (h.entry && h.entry->holders == 1) n += h.entry->bytes;
#endif
    return n;
}

#if defined(_WIN32)
TowerExclusive::~TowerExclusive() {
    if (hold_.entry && !dropped_) (void)drop_last();
}

int TowerExclusive::acquire(const std::string& id, uint64_t digest, int64_t bytes) {
#if defined(BRL_BRT_THREADED) && BRL_BRT_THREADED
    if (attempted_ || dropped_) return RAD_E_STATE;
    attempted_ = true;
    owner_ = engine_owner();
    if (owner_ <= 0) return RAD_E_STATE;
#else
    if (attempted_) return RAD_E_STATE;
    attempted_ = true;
#endif
    if (bytes <= 0 || id.size() != 16 || id.find_first_not_of("0123456789abcdef") != id.npos)
        return RAD_E_INVAL;
    auto e = std::make_shared<TowerEntry>();
    e->key = id;
    e->bytes = bytes;
    e->digest = digest;
    e->holders = 1;
    const auto prefix = id + "-";
    std::unique_lock<std::mutex> lk(g_mu);
    const auto at = g_entries.lower_bound(prefix);
    if ((at != g_entries.end() && at->first.compare(0, prefix.size(), prefix) == 0) ||
        g_serial == UINT64_MAX || !g_exclusive.emplace(id, e).second) return RAD_E_STATE;
    e->serial = ++g_serial;
    lk.unlock();
    uint8_t* base = nullptr;
#if defined(BRL_BRT_THREADED) && BRL_BRT_THREADED
    try { base = static_cast<uint8_t*>(tower_pin::allocate(bytes, owner_, e->serial)); }
#else
    try { base = static_cast<uint8_t*>(rad_dev_alloc(bytes, RAD_MEM_HOST_MAPPED)); }
#endif
    catch (...) {
        lk.lock();
        g_exclusive.erase(id);
        throw;
    }
    lk.lock();
    if (!base) {
        g_exclusive.erase(id);
        return RAD_E_NOMEM;
    }
    e->base = base;
    hold_ = TowerHold{e, base, bytes, true};
    return RAD_OK;
}

bool TowerExclusive::valid_locked() const {
    if (!hold_.entry) return false;
#if defined(BRL_BRT_THREADED) && BRL_BRT_THREADED
    if (dropped_ || owner_ <= 0 || engine_owner() != owner_) return false;
#endif
    const auto& e = *hold_.entry;
    const auto it = g_exclusive.find(e.key);
    return it != g_exclusive.end() && it->second == hold_.entry && hold_.entry.use_count() == 2 &&
           e.serial && e.holders == 1 &&
           e.bytes == hold_.bytes && e.base && e.base == hold_.base &&
           e.state == (hold_.fill ? TowerEntry::State::Filling : TowerEntry::State::Ready);
}

bool TowerExclusive::snapshot(const std::string& id, Snapshot& out) const {
    out = {};
    std::lock_guard<std::mutex> lk(g_mu);
    if (!valid_locked() || id != hold_.entry->key) return false;
    const auto& e = *hold_.entry;
    out = {&e, e.base, e.bytes, e.serial, e.digest, e.holders, !hold_.fill, owner_};
    return true;
}

bool TowerExclusive::ready() {
    std::lock_guard<std::mutex> lk(g_mu);
    if (!valid_locked() || !hold_.fill) return false;
    hold_.entry->state = TowerEntry::State::Ready;
    hold_.fill = false;
    return true;
}

bool TowerExclusive::drop_last(Release* receipt) {
    if (receipt) *receipt = {};
    std::unique_lock<std::mutex> lk(g_mu);
#if !defined(BRL_BRT_THREADED) || !BRL_BRT_THREADED
    // Ordinary host fixtures exercise logical ownership only. They can
    // never issue or substitute for a checked native release receipt.
    if (receipt || !valid_locked()) return false;
    auto& entry = *hold_.entry;
    entry.state = TowerEntry::State::Withdrawn;
    entry.holders = 0;
    auto* base = std::exchange(entry.base, nullptr);
    lk.unlock();
    rad_dev_free(base, RAD_MEM_HOST_MAPPED);
    lk.lock();
    g_exclusive.erase(entry.key);
    hold_ = {};
    return true;
#else
    if (dropped_) return false;
    const bool valid = valid_locked();
    dropped_ = true; // including refusal: never retry through the destructor
    if (!valid) {
        if (hold_.entry) brl::brt::attempt_monitor::report("tower_last", RAD_E_STATE);
        return false;
    }
    const bool was_ready = !hold_.fill;
    auto& e = *hold_.entry;
    const tower_pin::Ticket pin{e.base, e.bytes, RAD_MEM_HOST_MAPPED, owner_, e.serial};
    const Release identity{reinterpret_cast<uintptr_t>(&e), reinterpret_cast<uintptr_t>(pin.base),
                           pin.bytes, pin.serial, e.digest, pin.owner};
    const std::weak_ptr<TowerEntry> last = hold_.entry;
    e.state = TowerEntry::State::Withdrawn;
    e.holders = 0;
    e.base = nullptr;
    lk.unlock();
    const bool freed = tower_pin::release(pin);
    lk.lock();
    // An uncertain release leaves the layout withdrawn and reserved.
    if (freed) g_exclusive.erase(e.key);
    hold_ = {};
    if (!was_ready || !freed || !last.expired()) return false;
    if (receipt) *receipt = identity;
    return true;
#endif
}
#endif

}  /* namespace rad */
