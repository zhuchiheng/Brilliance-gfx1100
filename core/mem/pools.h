/* pools.h -- explicit pool budgets (spec §6).
 *
 * Every pool is budgeted explicitly: no profiling pass, no utilisation fraction. The KV vs
 * weights split depends on the workload, and an engine that re-optimises it on its own does not
 * produce reproducible benchmarks.
 *
 * Two structural properties:
 *
 *   1. A Pool holds a base, a size and a cursor, and no pointer to any other Pool. The mover is
 *      handed Pools::weights() only, so expert promotion (spec §5.4) cannot reach a KV block.
 *
 *   2. A reservation that does not fit returns null and records the shortfall by name and size.
 *      It never falls through to another pool, shrinks an earlier reservation or rounds down;
 *      the engine refuses to start instead.
 */
#pragma once
#include "rad_core.h"

#include "../device/device.h"

#include <string>
#include <string_view>
#include <vector>

namespace rad {

/* ------------------------------------------------------------------ the allocator seam */
/* Pools allocate through this interface rather than rad_dev_alloc so they run without ROCm: the
 * host backend is a primary target (docs/IMPLEMENTATION.md). The device allocator is the default;
 * the malloc one serves the no-device build and the tests. */
class MemAllocator {
public:
    virtual ~MemAllocator() = default;
    virtual void* alloc(int64_t bytes, int kind) = 0;   /* kind is RAD_MEM_* */
    virtual void  free(void* p, int kind) = 0;
    virtual const char* name() const = 0;
    /* Brilliance (0.4.0, GitHub #5): host memory the cards only read (rad_dev_alloc_host_readonly),
     * freed with free(p, RAD_MEM_HOST_MAPPED). `*distinct` is 1 when it is a cheaper kind than an
     * ordinary RAD_MEM_HOST_MAPPED allocation. By default it is an ordinary one. */
    virtual void* alloc_host_readonly(int64_t bytes, int* distinct) {
        if (distinct) *distinct = 0;
        return alloc(bytes, RAD_MEM_HOST_MAPPED);
    }
};

MemAllocator& rad_device_allocator();   /* rad_dev_alloc / rad_dev_free */
MemAllocator& rad_malloc_allocator();   /* aligned_alloc; host-only builds and tests */

/* ------------------------------------------------------------------ shortfalls */
/* What did not fit, by name and by how much. Every refusal here produces one, not just a bare
 * RAD_E_NOMEM. */
struct Shortfall {
    std::string pool;       /* which budget: "vram_weights", "vram_kv", ... */
    std::string what;       /* what was being reserved when it ran out */
    int64_t     wanted = 0;
    int64_t     available = 0;
    /* Set when the allocator refused a backing allocation: its reason (out of memory, pinned
     * limit, mapping failure). `available` is meaningless then. */
    std::string refused;
    int64_t     missing() const { return wanted - available; }
    std::string str() const;
};

/* ------------------------------------------------------------------ Pool */
/* One reservation, made once, that never grows, never shrinks and never borrows. */
class Pool {
public:
    Pool() = default;
    ~Pool();
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

    const char* name()  const { return name_.c_str(); }
    int64_t     bytes() const { return bytes_; }
    int64_t     used()  const { return used_; }
    int64_t     avail() const { return bytes_ - used_; }
    void*       base()  const { return base_; }
    int         kind()  const { return kind_; }
    /* Brilliance: backed by alloc_host_readonly, and whether the backend made the cheaper kind. */
    bool        readonly()    const { return readonly_; }
    bool        noncoherent() const { return noncoherent_; }

    /* Carve `bytes` at `align`. Returns the pointer, or null with a recorded shortfall if it does
     * not fit.
     * `off_out` receives the byte offset from base, which fixed-stride slabs use because the base
     * may be a device pointer the host cannot dereference. */
    void* reserve(std::string_view what, int64_t bytes, int64_t align, int64_t* off_out = nullptr);

    /* True when nothing was refused. Checked once at the end of startup so the report names every
     * failure, not only the first (spec §3.1). */
    bool ok() const { return shortfalls_.empty(); }

    /* ---- elastic pools ----------------------------------------------------------------------
     *
     * An elastic pool reserves its whole address range and backs only the parts that are
     * committed. Offsets from reserve() are final, so strides computed against the full range
     * stay valid while unused pages go back to the card for another pool. Addresses cannot move
     * between pools; pages can.
     *
     * Used by the KV cache and the expert slab. A KV block can be released only once nothing
     * holds it; an expert slot is a copy of a weight that also lives in host memory or the
     * container, so the mover can release it at will. That policy lives with the callers.
     *
     * Without virtual memory management (VMem in core/device/device.h), init_elastic() allocates
     * the whole range like init() and commit()/decommit() succeed as no-ops, so callers run
     * unchanged against a fixed pool that holds its maximum (allowed by spec §6). */
    bool    elastic()   const { return elastic_; }
    int64_t committed() const { return elastic_ ? vm_.committed() : bytes_; }

    /* Back [off, off+bytes) so a kernel may touch it. Rounds outward to the commit granule and is
     * idempotent: a pool growing to n may commit [0, n) each time and pays only for the new part. */
    int  commit(int64_t off, int64_t bytes);

    /* Release the pages. Rounds inward, so a granule with any byte still in use stays backed. */
    int  decommit(int64_t off, int64_t bytes);

    const std::vector<Shortfall>& shortfalls() const { return shortfalls_; }

    std::string report() const;

private:
    /* Reserve the address range and back nothing. `bytes` is the maximum the pool may ever hold
     * and what reserve() carves against; committed() is what it costs the card. Falls back to a
     * whole allocation without virtual memory management. */
    int init_elastic(std::string_view nm, int64_t bytes, int kind, MemAllocator* a);

    friend class Pools;
    int init(std::string_view nm, int64_t bytes, int kind, MemAllocator* a);
    /* Brilliance: init() through MemAllocator::alloc_host_readonly; kind RAD_MEM_HOST_MAPPED. */
    int init_host_readonly(std::string_view nm, int64_t bytes, MemAllocator* a);
    /* release(), then name the pool and set its budget with nothing reserved. */
    void reset(std::string_view nm, int64_t bytes, int kind, MemAllocator* a);
    void release();

    std::string   name_;
    int64_t       bytes_ = 0;
    int64_t       used_  = 0;
    void*         base_  = nullptr;
    int           kind_  = RAD_MEM_DEVICE;
    bool          elastic_ = false;
    bool          readonly_ = false;
    bool          noncoherent_ = false;
    VMem          vm_;
    MemAllocator* alloc_ = nullptr;
    std::vector<Shortfall> shortfalls_;
    struct Res { std::string what; int64_t off, bytes; };
    std::vector<Res> res_;
};

/* ------------------------------------------------------------------ Pools */
class Pools {
public:
    /* `vram_capacity` is what the device reports free; 0 skips the capacity check (the host
     * backend has no meaningful answer).
     *
     * Refuses, by name and size, rather than shrinking anything:
     *   - if the weight or KV budget is zero (the resolver did not run);
     *   - if weights + kv exceeds the card;
     *   - if a pool's backing allocation fails.
     */
    int configure(const Config& cfg, int64_t vram_capacity,
                  MemAllocator* device = nullptr, MemAllocator* host = nullptr);

    Pool& weights()     { return weights_; }
    Pool& kv()          { return kv_; }
    Pool& host_pinned() { return host_; }
    /* Brilliance (0.4.0, GitHub #5): the read-only share of the host pool, which place_host
     * carved out of it; empty (no budget) unless the split was made. */
    Pool& host_readonly() { return host_ro_; }

    const Pool& weights()     const { return weights_; }
    const Pool& kv()          const { return kv_; }
    const Pool& host_pinned() const { return host_; }
    const Pool& host_readonly() const { return host_ro_; }

    bool configured() const { return configured_; }

    /* ---- Brilliance (0.4.0, GitHub #5): the host pool's split by coherence.
     *
     * With Config::host_pool_noncoherent on a static plan (Config::deterministic), configure()
     * budgets the host pool and allocates nothing for it: only the mover knows, once the plan is
     * made, how much of the pool its expert pools take. Mover::init then calls place_host once,
     * before it reserves anything from the host pool:
     *
     *   - `readonly_bytes` > 0: that much becomes `host_pool_ro`, through
     *     MemAllocator::alloc_host_readonly (non-coherent where the backend has it), and the rest
     *     of the budget `host_pool`, ordinary RAD_MEM_HOST_MAPPED memory as before. The two
     *     together are the budget configure() was given: the planner, the admission and the pin
     *     ledger see the same bytes.
     *   - 0, or more than the budget: the whole pool, coherent, as configure() would have made it.
     *
     * Nothing else may be put in `host_pool_ro`: only memory the host writes before the kernels
     * reading it are queued and that no kernel, copy engine or host thread writes while they run.
     * The mailboxes, stream control words, staging rings and done flags are not Pools memory and
     * keep their own kinds: they are where the two-card hang's lost host writes were seen.
     *
     * Returns RAD_OK at once when nothing is deferred. On a refused allocation, the shortfall is
     * recorded on the pool by name, as configure() records one, and RAD_E_NOMEM is returned. */
    bool host_deferred() const { return host_deferred_; }
    int  place_host(int64_t readonly_bytes);

    /* One line naming each host region's coherence and size, for the startup log; empty when the
     * host pool has no budget. */
    std::string host_line() const;

    /* Printed at startup and on refusal. Populated on success too, for the placement report's
     * pool totals (spec §16). */
    const std::string& fit_report() const { return fit_report_; }

    std::vector<Shortfall> shortfalls() const;

private:
    Pool weights_, kv_, host_;
    Pool host_ro_;                     /* Brilliance: place_host's read-only share */
    MemAllocator* host_alloc_ = nullptr;
    bool host_deferred_ = false;
    std::string fit_report_;
    bool configured_ = false;
};

}  /* namespace rad */
