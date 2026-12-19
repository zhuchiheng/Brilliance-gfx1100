/* Windows private threaded owner, compiled into the HIP host image only.
 * One admission thread. Lifetime ends AFTER Engine member destruction. */
#pragma once

#include "rad_internal.h"
#include "engine_priv.h"
#include "brt/rank_budget.h"
#include "brt/rank_backing.h"
#include "brt/rank_mover_file.h"
#include "brt/rank_ngram.h"
#include "brt/rank_hold.h"
#include "brt/rank_inputs.h"
#include "brt/rank_probe.h"
#include "brt/rank_transport.h"
#include "brt/card_tables.h"
#include "brt/card_store.h"
#include "brt/card_file_win32.h"
#include "brt/card_job_win32.h"
#include "format/radfile.h"
#include "mem/vram_budget.h"
#include "device/pin_snapshot.h"
#include "device/device.h"

#include <cstdlib>

namespace brl::brt {

struct RankEngine {
    using Size = std::int64_t;
    Host& host;
    threaded_proof::Lifecycle& evidence = threaded_proof::process_lifecycle();
    const int owner;
    const std::vector<std::string> bdfs;
    RankHold hold;
    std::optional<RankProbe::Selection> frozen;
    std::array<std::unique_ptr<CardTables>, 4> tables;
    std::array<std::optional<CardStoreGeometry>, 4> geometry;
    std::array<Size, 4> before{}, pools{}, device_limits{};
    card_file::WindowsOwner file;
    // The engine destroys both movers before releasing these nonmoving owners.
    std::array<std::optional<RankMoverFile>, 2> mover_files;
    std::array<std::optional<RankBacking>, 2> mover_backing;
    card_file::MainReceipt reader;
    rank_ngram::Readers mapped;
    rank_inputs::Owner* inputs = nullptr;  // borrowed until the Fleet join
    static bool main_file(void* self, int fd, Size bytes) noexcept {
        auto& rank = *static_cast<RankEngine*>(self);
        auto& guard = rank.file;
        const auto handle = fd < 0 ? -1 : _get_osfhandle(fd);
        return handle != -1 && handle != -2 &&
               (!rank.inputs || rank.inputs->model(reinterpret_cast<HANDLE>(handle))) &&
               guard.check(card_file::Reader::Main, reinterpret_cast<HANDLE>(handle)) && guard.check_size(bytes);
    }
    std::array<int, 4> devices{};
    thread_budget::Loader loader;
    thread_budget::Store store;
    Size pin_start = -1, pin_limit = 0;
    bool ready = false, drained = false, claims_released = false;

    RankEngine(Host& h, int id, std::vector<std::string> order)
        : host(h), owner(id), bdfs(std::move(order)), hold(h) {}

    static Size pins() {
        const auto p = rad::device_pin_counters();
        if (!p.active || p.lib != 0 || p.allowance < 0 || p.engine < 0) return -1;
        Size total = 0;
        for (int k : {RAD_MEM_HOST_PINNED, RAD_MEM_HOST_MAPPED}) {
            Size bytes = 0, count = 0;
            rad::rad_dev_alloc_totals(k, &bytes, &count);
            if (count < 0 || (bytes && !count) || !thread_budget::add(total, bytes)) return -1;
        }
        return total == p.engine ? total : -1;
    }
    static bool empty() {
        for (int k : {RAD_MEM_DEVICE, RAD_MEM_HOST, RAD_MEM_HOST_PINNED, RAD_MEM_HOST_MAPPED}) {
            Size bytes = 0, count = 0;
            rad::rad_dev_alloc_totals(k, &bytes, &count);
            // count is cumulative since process start, only bytes are live.
            if (bytes || count < 0) return false;
        }
        return !rad::rad_dev_vmem_committed() && !rad::rad_dev_live_events() && pins() == 0;
    }
    bool running() const {
        return attempt_monitor::installed() && !attempt_monitor::failed() &&
               hold.active() && evidence.admitted_intact();
    }
    bool check_usage() const {
        if (!running()) return false;
        const auto now = pins();
        if (pin_start < 0 || now < pin_start || now - pin_start > pin_limit) return false;
        for (std::size_t i = 0; i < bdfs.size(); ++i) {
            const auto actual = rad::dev_owner_bytes(owner, devices[i]);
            if (actual < before[i] || actual - before[i] < pools[i] ||
                actual - before[i] > device_limits[i]) return false;
        }
        return true;
    }

    // Scheduler initialization is the last synchronous setup allocation.
    // All cold workers have joined and no request has been accepted.
    bool publish_setup() {
        if (!check_usage() || (mapped.active() && !mapped.bound())) return false;
        if (const auto setup_proof = evidence.verify_setup_live(); !setup_proof) {
            RAD_ERR("W5 setup evidence refused [%s/%s]: %s",
                    threaded_proof::category_name(setup_proof.category),
                    threaded_proof::status_code(setup_proof.status), setup_proof.detail);
            return false;
        }
        for (std::size_t i = 0; i < bdfs.size(); ++i) {
            const auto actual = rad::dev_owner_bytes(owner, devices[i]);
            if (actual < before[i] || actual - before[i] < pools[i] ||
                actual - before[i] > device_limits[i] ||
                !hold.setup(i, actual - before[i] - pools[i])) return false;
        }
        const auto total = pins();
        return total >= pin_start && hold.shared(total - pin_start);
    }

    // Called once for each actual final placement, before any pool.
    template<class Rank>
    bool price(Rank& r, const rad::Config& c, const rad::VramFacts& v, Size batch,
               Size eog, RankNeed& n, Size& reserve, card_loader::scratch_detail::Largest& outputs,
               Size& weights) {
        return !page_attempted_ && price_rank(r, c, v, batch, eog, n, reserve, outputs, weights, nullptr);
    }

private:
    bool page_attempted_ = false;

    // Resolve from the engine's loaded set, independently of either rank's
    // bands. Image membership alone cannot attest the DLL's contents.
    static const rad::KernelRow* reference_gather(const rad::LoadedPlugins& loaded) {
        constexpr std::array<std::string_view, 3> order{"libr4d", "libgeneric", "libref"};
        if (!loaded.registry || loaded.arch_id != "deepseek41" ||
            loaded.kernels.size() != order.size()) return nullptr;
        const auto& registry = *loaded.registry;
        const rad::Plugin* ref = nullptr;
        std::size_t i = 0;
        for (const auto& p : registry.plugins()) {
            if (p.kind != RAD_PLUGIN_KERNEL) continue;
            if (i >= order.size() || p.name != order[i] || p.order != int(i) || !p.handle ||
                loaded.kernels[i].name != p.name || loaded.kernels[i].version != p.version)
                return nullptr;
            if (p.name == "libref") ref = &p;
            ++i;
        }
        if (!ref || !ref->reference || ref->file != "ref") return nullptr;
        const auto inside = [ref](const void* ptr) {
            MEMORY_BASIC_INFORMATION m{};
            return ptr && VirtualQuery(ptr, &m, sizeof m) == sizeof m && m.Type == MEM_IMAGE &&
                   m.State == MEM_COMMIT && m.AllocationBase == ref->handle;
        };
        constexpr std::string_view op = "embed_lookup_planes";
        const auto* rows = registry.rows_for(op);
        if (!rows) return nullptr;
        const rad::KernelRow* found = nullptr;
        for (const auto* row : *rows) {
            if (!row) return nullptr;
            if (row->plugin != ref->name) continue;
            const auto* k = row->info;
            if (found || row->plugin_order != ref->order || row->index < 0 ||
                row->index >= ref->n_kernels || !row->reference || row->collective ||
                row->fetches_rows || !inside(k) || k->domain != RAD_DOMAIN_HOST ||
                !k->op || op != k->op || !k->name ||
                std::string_view(k->name) != "ref_embed_lookup_planes" ||
                !k->family || std::string_view(k->family) != "vocab" || k->init || k->fini ||
                k->layout || k->relayout || k->unrelayout || k->scratch || k->replaces ||
                k->n_constraints || k->n_tunables || k->tune_valid || !k->opd_shape || !k->launch ||
                !inside(reinterpret_cast<const void*>(k->launch))) return nullptr;
            found = row;
        }
        return found;
    }

    // Only the synchronous paired inspector supplies a tier cost. The
    // ordinary single-rank caller cannot opt a rank into SSD placement.
    template<class Rank>
    bool price_rank(Rank& r, const rad::Config& c, const rad::VramFacts& v, Size batch,
                    Size eog, RankNeed& n, Size& reserve, card_loader::scratch_detail::Largest& outputs,
                    Size& weights, const rank_tiers::Cost* pages,
                    const rank_ngram::Pair* table = nullptr) {
        const auto i = static_cast<std::size_t>(r.index);
        auto& p = r.program;
        if (i >= bdfs.size() || devices[i] != r.device || !geometry[i] ||
            p.ctx.rank != r.index || p.ctx.world_size != c.tp || p.ctx.shape_probe ||
            p.is_pass_driven() || p.pooled_buf || p.encoder.modalities || p.audio_encoder.modalities ||
            p.ctx.cvec || p.cvec_slots || !p.lora_sites.empty() || !p.lora_pools.empty() ||
            v.lends || v.held_out || v.unified || v.prefetch || v.staging <= 0 || v.staging > batch ||
            v.n_queues != 2 + (p.scratch_regions > 1) || v.free < 0 || v.free > v.capacity ||
            !detail::card_arena_sized(p) || !detail::card_plan_fits(r.plan, c)) return false;
        // No unowned reader or secondary mapping. The cold sweep checks each
        // DirectFile against the original guarded container.
        const auto allowed = [pages](rad::Tier tier) {
            return tier == rad::Tier::VRAM || tier == rad::Tier::HostPinned ||
                   (pages && tier == rad::Tier::SSD);
        };
        for (std::size_t j = 0; j < r.plan.units.size(); ++j) {
            const auto& u = r.plan.units[j];
            if (!allowed(u.tier) && (!pages || !table || u.tier != rad::Tier::Mapped ||
                j > INT32_MAX || u.weights.size() != 1 ||
                !table->sole_table_member(i, static_cast<int>(j), u.weights.front(), u.bytes))) return false;
        }
        if (r.plan.ram_bytes != (pages ? pages->ram : 0) ||
            r.plan.disk_bytes != (pages ? pages->disk : 0) ||
            c.kv_reserve || r.plan.weight.size() != p.weights.size()) return false;
        for (std::size_t j = 1; j < p.weights.size(); ++j) {
            const auto& item = p.weights[j];
            const auto& placement = r.plan.weight[j];
            if (placement.tier == rad::Tier::Mapped) {
                if (!pages || !table || item.alias_of || j > INT32_MAX || placement.bytes != item.stored_bytes ||
                    !table->sole_table_member(i, placement.unit, static_cast<rad_weight>(j), placement.bytes))
                    return false;
            } else if (item.alias_of) continue;
            else if (!allowed(placement.tier)) return false;
            if (item.n_sel <= 0 || item.n_sel > RAD_ENC_MAX_PLANES || item.stored_bytes <= 0) return false;
        }
        if (r.plan.rank != r.index || r.plan.world_size != c.tp || c.gpu_headroom_mib < 0 ||
            c.host_headroom_mib < 0 || c.host_headroom_mib > kPolicyCeiling / rad::kMiB) return false;
        const auto margin = thread_budget::margin(rad::vram_budget_headroom_mib(c, i),
                               v.host_reserve, v.n_queues, v.queue_bytes, v.queue_scratch);
        if (!margin) return false;
        reserve = *margin;
        // Recheck this rank's final split before scaling either sum.
        constexpr Size max_mib = INT64_MAX / rad::kMiB;
        if (c.vram_weights_mib <= 0 || c.vram_kv_mib <= 0 ||
            c.vram_weights_mib > max_mib - c.vram_kv_mib ||
            c.host_pool_mib < 0 || c.embedding_host_mib < 0 ||
            c.host_pool_mib > max_mib - c.embedding_host_mib) return false;
        const Size w = c.vram_weights_mib * rad::kMiB, kv = c.vram_kv_mib * rad::kMiB;
        const Size arena = rad::arena_plan_bytes(p, nullptr, nullptr);
        if (arena <= 0) return false;
        n.rank = r.index;
        n.card = read_card(bdfs[i]).bus;
        n.vram_pools = w + kv;
        n.pinned = c.host_pool_total_mib() * rad::kMiB;
        const auto arena_pins = host_arena_pin_bytes(rad::arena_host_bytes(p));
        if (!detail::extra_add(n.pinned, arena_pins)) return false;

        CardExtras x;
        x.table_miss = CardTableMiss::Refuse;
        x.base.device = r.device;
        auto& h = x.pins;
        Size rows = 0, slots = 0;
        if (!detail::extra_tables(p, h.weight_tables) || !detail::extra_routes(p, r.plan, h, rows) ||
            !detail::extra_draft(p, c, h) ||
            !detail::extra_lazy_rank(p, c, r.sampler.config(), r.tok_buf, h, r.index) ||
            !detail::extra_product(slots, {c.max_seqs, sizeof(rad::StepSlot)})) return false;
        if (h.weight_tables) x.device.push_back({CardExtraKind::WeightTables, h.weight_tables});
        // Shared Engine allocations, even though the device slabs are per rank.
        h.step_slots = i ? 0 : slots;
        if (i) h.token_bound = h.group_counters = h.couple_draw = h.couple_readback = h.depth_readback = 0;
        for (auto pin : {h.weight_tables, h.route_banks, h.file_routes, h.step_slots, h.couple_draw,
                         h.couple_readback, h.depth_readback, h.score_bound, h.token_bound, h.group_counters})
            if (!detail::extra_add(x.additional_pins, pin)) return false;
        if (!detail::extra_add(n.pinned, x.additional_pins)) return false;
        tables[i] = std::make_unique<CardTables>(p, x, r.index, c.tp);
        if (!tables[i]->valid()) return false;

        card_spans::Span spans;
        for (Size bytes : {w, kv, arena, batch, h.weight_tables, rows, slots, eog})
            if (bytes && !card_spans::detail::add_dispatch(spans, bytes, 0)) return false;
        n.vram_committed = spans.room;
        if (reserve > v.free || spans.room > v.free - reserve) {
            RAD_ERR("W5 rank %d: rounded device bytes %lld plus reserve %lld exceed %lld",
                    r.index, (long long)spans.room, (long long)reserve, (long long)v.free);
            return false;
        }
        for (std::size_t j = 1; j < p.weights.size(); ++j) {
            const auto& item = p.weights[j];
            if (item.alias_of || (item.identity && !item.widen && !item.narrow && !item.pad_cols)) continue;
            const Size bytes = card_loader::scratch_detail::pages(item.stored_bytes);
            if (!bytes || weights == INT32_MAX) return false;
            ++weights;
            outputs.insert(bytes);
        }
        return true;
    }

public:
    enum class MapStep { BeforeMovers, AfterMovers, AfterContexts };
    template<class Rank>
    [[nodiscard]] bool check_mapping(MapStep step, const std::vector<std::unique_ptr<Rank>>& ranks,
            std::span<const rad::Config> configs, const rad::RadFile& main,
            const rad::LoadedPlugins& loaded) {
        const auto* plan = hold.page_plan();
        const auto* table = plan ? plan->mapped_table() : nullptr;
        if (!table || !running() || ranks.size() != 2 || !ranks[0] || !ranks[1] ||
            configs.size() != 2 || !reader.ready() || !main.check_main(this, main_file)) return false;
        const auto* row = reference_gather(loaded);
        if (!row) return false;
        const rank_ngram::Main source{this, main_file, reader, *row};
        auto view = [&](std::size_t i) -> rank_ngram::Rank {
            auto& r = *ranks[i];
            return {r.index, r.device, r.program, r.plan, configs[i], *r.mover.residency()};
        };
        const auto a = view(0), b = view(1);
        switch (step) {
        case MapStep::BeforeMovers:
            return mapped.begin(*table, main, source, a, b);
        case MapStep::AfterMovers:
            return mapped.published(main, source, a, b) &&
                   hold.publish_mapped_pages(a, b, main, source, ranks[0]->mover, ranks[1]->mover);
        case MapStep::AfterContexts:
            return mapped.bind(main, source, a, b, ranks[0]->ctx, ranks[1]->ctx);
        }
        return false;
    }

    // Deliberately separate from the ordinary bring-up path. Both final
    // placements and the checked, still-mapped RadFile are required here.
    // Caller retains the independent host checks and owns all borrows.
    template<class Rank>
    [[nodiscard]] bool admit_pages(const std::vector<std::unique_ptr<Rank>>& ranks,
            std::span<const rad::Config> configs, std::span<const rad::VramFacts> facts,
            const CardProbeShape& shape, const rad::RadFile& main, const std::vector<std::int32_t>& ids,
            const rad::Config& engine, const rad::LoadedPlugins& loaded, bool has_ngram,
            Size batch, Size step_host, const rad::hb::Policy& policy, const std::atomic<bool>& stop) {
        const auto refuse = [](const char* stage) {
            RAD_ERR("W5 page admission refused: %s", stage);
            return false;
        };
        if (std::exchange(page_attempted_, true) || !frozen || hold.granted() ||
            ranks.size() != 2 || !ranks[0] || !ranks[1] || bdfs.size() != 2 ||
            configs.size() != 2 || facts.size() != 2 || batch <= 0 ||
            devices[0] == devices[1] || pin_start != -1 || pin_limit ||
            policy.floor < rad::hb::kDefaultHostFloor ||
            configs[0].host_headroom_mib != configs[1].host_headroom_mib ||
            shape.stream || shape.disk || shape.prefix_mib) return refuse("initial rank or cache geometry");
        const std::array<const Rank*, 2> owners{ranks[0].get(), ranks[1].get()};
        const auto intact = [&] {
            if (stop.load() || !attempt_monitor::installed() || attempt_monitor::failed() ||
                ranks.size() != 2 || !reader.ready() || !main.is_open() ||
                !main.check_main(this, main_file)) return refuse("main reader");
            for (std::size_t i = 0; i < 2; ++i)
                if (ranks[i].get() != owners[i] || owners[i]->index != static_cast<int>(i) ||
                    owners[i]->device < 0 || owners[i]->device != devices[i]) return refuse("rank binding");
            return true;
        };
        if (!intact()) return refuse("rank guard");
        Size slot = 0;
        for (std::size_t i = 0; i < 2; ++i) {
            const auto& r = *ranks[i];
            const auto& c = configs[i];
            if (r.pools.configured() || tables[i] || mover_files[i] || mover_backing[i] ||
                !geometry[i] || !thread_budget::add(slot, geometry[i]->slot) ||
                c.model.empty() || c.model != main.path() || !c.weight_sidecar.empty() ||
                (!c.devices.empty() && (c.devices.size() != 2 || c.devices[0] != devices[0] ||
                                        c.devices[1] != devices[1])) ||
                c.plan_only || shape != CardProbeShape(c) || c.ngram_resolved == rad::TablePlacement::Ram ||
                c.host_headroom_mib < 0 || c.host_headroom_mib > policy.floor / rad::kMiB) return refuse("rank pool, geometry or limits");
        }
        const auto expected = thread_budget::store(slot, configs[0].checkpoint_slots,
            configs[0].prefix_cache, rad::meminfo_bytes("MemTotal"), rad::kCheckpointSlotsFloor);
        if (!expected || slot != store.slot || expected->limit != store.limit ||
            expected->tagged != store.tagged) return refuse("checkpoint pricing");
        std::array<RankProbe::Final, 2> final{};
        const auto price_one = [&](std::size_t i, const rank_tiers::Cost& cost, Size eog, RankNeed& n,
                                   card_loader::scratch_detail::Largest& outputs, Size& weights,
                                   const rank_ngram::Pair* table) {
            auto& r = *ranks[i];
            auto& f = final[i];
            if (!intact() || !price_rank(r, configs[i], facts[i], batch, eog, n, f.device_margin,
                                         outputs, weights, &cost, table)) return refuse("final rank pricing");
            f.actual = {r.index, r.device, rad::dev_pci_address(r.device)};
            return f.actual.bdf == bdfs[i] && intact();
        };
        // A mapped request must retain the same pair and checked policy all
        // the way to the native probe. Never retry it as an ordinary request.
        if (has_ngram || loaded.arch_id == "deepseek41") {
            try {
                if (!has_ngram || !intact() || std::getenv("BRILLIANCE_NGRAM_WARM_IO") ||
                    engine.model != main.path() || engine.tp != 2 || !engine.weight_sidecar.empty() ||
                    !engine.draft_model.empty() || !engine.ngram_disk_dir.empty() ||
                    !engine.ngram_share_dir.empty() || engine.ngram_warm ||
                    engine.ngram_placement != rad::TablePlacement::Disk ||
                    engine.ngram_resolved != rad::TablePlacement::Disk) return refuse("disk table policy");
                const auto* row = reference_gather(loaded);
                if (!row) return refuse("reference gather registry");
                const auto* schema = loaded.registry->schema("embed_lookup_planes");
                if (!schema) return refuse("missing lookup schema");
                for (std::size_t i = 0; i < 2; ++i) {
                    const auto& c = configs[i];
                    if (engine.kernel_hierarchy != c.kernel_hierarchy ||
                        engine.row_prefetch != c.row_prefetch || engine.weight_prefetch != c.weight_prefetch ||
                        engine.max_tok != c.max_tok || engine.deterministic != c.deterministic ||
                        engine.placement != c.placement || engine.weights_disk_tier != c.weights_disk_tier ||
                        engine.n_spec != c.n_spec || engine.weights_file_relayout != c.weights_file_relayout ||
                        engine.devices != c.devices) return refuse("rank settings differ");
                    for (const auto& op : owners[i]->program.ops) {
                        if (op.op != "embed_lookup_planes") continue;
                        if (op.schema != schema) return refuse("lookup schema mismatch");
                        for (const auto& band : op.bands) {
                            const auto& resolved = band.dom[RAD_DOMAIN_HOST];
                            if (resolved.row != row || resolved.instance) return refuse("lookup host dispatch");
                        }
                    }
                }
                const auto view = [&](std::size_t i) -> rank_ngram::Rank {
                    auto& r = *ranks[i];
                    return {r.index, r.device, r.program, r.plan, configs[i], *r.mover.residency()};
                };
                const rank_ngram::Main source{this, main_file, reader, *row};
                const auto pair = rank_ngram::Pair::plan(main, source, view(0), view(1));
                if (!pair || !intact()) return refuse("paired disk table inspection");
                // Observe both final plans before the first per-weight refusal.
                for (const auto* owner_rank : owners) {
                    Size largest = 0;
                    std::size_t reads = 0, over = 0, old_over = 0;
                    for (const auto& unit : owner_rank->plan.units) {
                        if (unit.tier != rad::Tier::SSD) continue;
                        for (const auto h : unit.weights) {
                            if (!h || h >= owner_rank->program.weights.size()) return refuse("expert handle");
                            const auto bytes = owner_rank->program.weights[h].stored_bytes;
                            largest = (std::max)(largest, bytes);
                            ++reads;
                            old_over += bytes > RAD_PLACE_FILE_ZERO_BYTES;
                            over += bytes > rad::file_zero_bytes();
                        }
                    }
                    RAD_INFO("threaded rank %d file weights=%zu max=%lld above_8MiB=%zu zero=%lld oversized=%zu",
                             owner_rank->index, reads, (long long)largest, old_over,
                             (long long)rad::file_zero_bytes(), over);
                }
                auto priced = thread_budget::price_pages(
                    view(0), view(1), main, *pair, source, ids, step_host, store, policy,
                    [&](std::size_t i, const rank_tiers::Cost& cost, const rank_ngram::Pair& table,
                        Size eog, RankNeed& n, card_loader::scratch_detail::Largest& outputs, Size& weights) {
                        return price_one(i, cost, eog, n, outputs, weights, &table);
                    });
                if (!priced || !intact() || !priced->pages().plan.has_mapped_table()) return refuse("paired tier or scratch pricing");
                loader = priced->pages().loader;
                return admit_checked(priced->pages().request, final, true, intact, [&](auto& probe_request) {
                    return hold.open_mapped_pages(std::move(*priced), view(0), view(1), main, source,
                                                  probe_request);
                });
            } catch (...) {
                return refuse("exception in table pricing");
            }
        }
        auto priced = thread_budget::price_pages(
            {ranks[0]->program, ranks[0]->plan, configs[0]},
            {ranks[1]->program, ranks[1]->plan, configs[1]}, main, ids, step_host, store,
            [&](std::size_t i, const rank_tiers::Cost& cost, Size eog, RankNeed& n,
                card_loader::scratch_detail::Largest& outputs, Size& weights) {
                return price_one(i, cost, eog, n, outputs, weights, nullptr);
            });
        if (!priced || !intact()) return false;
        loader = priced->loader;
        return admit_final(std::move(priced->request), final, policy, &priced->plan, priced->sweep, intact);
    }

    // Shared fail-closed threaded evidence gate. Refuses before RankProbe or
    // Host::admit_live when launcher preflight or trusted scheduler attestation
    // is missing, stale, changed, or lost. No non-job, uncapped, or TP1 fallback.
    bool admit(Request request, std::span<const RankProbe::Final> final,
               const rad::hb::Policy& policy) {
        return !page_attempted_ && admit_final(std::move(request), final, policy, nullptr, 0,
                                               [] { return true; });
    }

private:
    template<class Intact>
    bool admit_final(Request request, std::span<const RankProbe::Final> final,
                     const rad::hb::Policy& policy, rank_tiers::Pair* pages, Size sweep, Intact intact) {
        if (pages && (request.ranks.size() != 2 || !request.private_threaded_commit || sweep <= 0))
            return false;
        request.private_threaded_commit = true;
        return admit_checked(request, final, pages != nullptr, intact, [&](auto& probe_request) {
            const auto open = [&](RankSession& session, SessionId sid, const Request& priced) {
                return probe_request(session, sid, priced, policy);
            };
            if (pages) return hold.open_pages(std::move(request), std::move(*pages), sweep, open);
            return hold.open([&](RankSession& session, SessionId sid) { return open(session, sid, request); });
        });
    }

    template<class Intact, class Open>
    bool admit_checked(const Request& request, std::span<const RankProbe::Final> final,
                       bool pages, Intact intact, Open open) {
        if (!frozen || request.ranks.size() != bdfs.size() || final.size() != bdfs.size() ||
            !threaded_commit_shape(request) || rad::VMem::supported() || attempt_monitor::failed())
            return false;
        if (const auto pre = evidence.verify_before_admit_live(static_cast<int>(bdfs.size())); !pre) {
            RAD_ERR("W5 admission preflight refused [%s/%s]: %s",
                    threaded_proof::category_name(pre.category),
                    threaded_proof::status_code(pre.status), pre.detail);
            return false;
        }
        WindowsMachineOs machine;
        LiveReaders readers;
        readers.os = &machine;
        NativeRankDevices native;
        RankProbe probe(native, *frozen, final, rad::device_pin_snapshot(), PoolBacking::HipMalloc, readers);
        pin_start = pins();
        if (pin_start < 0) return false;
        for (std::size_t i = 0; i < bdfs.size(); ++i) {
            const auto& n = request.ranks[i];
            before[i] = rad::dev_owner_bytes(owner, devices[i]);
            device_limits[i] = n.vram_committed;
            pools[i] = n.vram_pools;
            if (before[i] < 0 || pools[i] <= 0 || !thread_budget::add(pin_limit, n.pinned) ||
                !thread_budget::add(pin_limit, n.checkpoint_pin_bound)) return false;
        }
        for (const auto& n : request.ranks)
            RAD_INFO("threaded rank %d claim: device=%lld pins=%lld pageable=%lld misc=%lld checkpoint_bound=%lld",
                     n.rank, (long long)n.vram_committed, (long long)n.pinned, (long long)n.pageable,
                     (long long)n.misc, (long long)n.checkpoint_pin_bound);
        const auto generation = host.view()->generation;
        const auto probe_request = [&](RankSession& session, SessionId sid, const Request& priced,
                                       const rad::hb::Policy& policy) {
            struct Restore {
                RankProbe& probe;
                ~Restore() {
                    if (probe.restore_failed()) attempt_monitor::report("rank_restore", RAD_E_DEVICE, true);
                }
            } restore{probe};
            return probe.open(session, priced, sid, generation, policy);
        };
        if (!intact()) return false;
        auto live = open(probe_request);
        const auto& a = live.admission;
        if (!a.ok) {
            RAD_ERR("W5 live admission [%s]: %s", a.code.c_str(), a.text.c_str());
            return false;
        }
        // A successful probe can still have supplied a mismatched grant.
        // Keep ownership on failure. Never publish a usable page session.
        if (pages && (!intact() || !hold.page_binding(0, final[0].actual) ||
                      !hold.page_binding(1, final[1].actual))) return false;
        const auto post = evidence.accept_admit_live(live.ticket, live.capacity);
        if (!post) {
            RAD_ERR("W5 post-admission evidence refused [%s/%s]: %s",
                    threaded_proof::category_name(post.category),
                    threaded_proof::status_code(post.status), post.detail);
            return false;
        }
        if (!running()) {
            RAD_ERR("W5 post-admission runtime monitor or hold inactive");
            return false;
        }
        RAD_INFO("W5 admitted %zu ranks, reservation %llu generation %llu",
                 bdfs.size(), (unsigned long long)a.id, (unsigned long long)a.generation);
        return true;
    }

public:
    ~RankEngine() noexcept {
        try {
            // No device calls here. Never retire on an unconfirmed free.
            // The private fatal callback is still installed at this point.
            std::array<bool, 4> cleared{};
            const bool granted = hold.granted();
            if (granted)
                for (std::size_t i = 0; i < bdfs.size(); ++i)
                    cleared[i] = hold.matches(i, static_cast<int>(i), devices[i]) &&
                                 rad::dev_owner_bytes(owner, devices[i]) == 0;
            std::array<RankHold::PageFree, 2> frees{};
            const bool pages = granted && hold.page_plan();
            bool readers_closed = true;
            if (pages) {
                for (std::size_t i = 0; i < frees.size(); ++i) {
                    auto& f = frees[i];
                    f.owner = hold.token(i);
                    f.last_use = drained;
                    // Missing or partial owners cannot certify cleanup.
                    if (!mover_files[i] || !mover_files[i]->complete()) readers_closed = false;
                    if (!mover_backing[i] || !mover_backing[i]->seal(drained)) continue;
                    const auto released = mover_backing[i]->released();
                    f.joined = released.joined;
                    f.verified_empty = released.verified_empty && !released.never_bound;
                    f.store = released.store;
                    f.bounce = released.bounce;
                    f.inputs = released.inputs;
                    if (!released.complete) readers_closed = false;
                }
            }
            const auto guard = file.finish();
            if (!guard.released) attempt_monitor::report("rank_file_release", RAD_E_STATE, true);
            const bool evidence_ok = granted && evidence.verify_engine_release_live().ok();
            const bool mapped_closed = !mapped.active() ? !(pages && hold.page_plan()->has_mapped_table())
                                                        : mapped.complete(reader);
            const bool clean = granted && evidence_ok && guard.intact && reader.complete() && mapped_closed &&
                               claims_released && !attempt_monitor::failed() && empty();
            const auto empty_ranks = std::span<const bool>(cleared.data(), bdfs.size());
            const bool retired = pages
                ? hold.finish_pages(drained, clean && readers_closed, empty_ranks, frees)
                : hold.finish(drained, clean, empty_ranks);
            if (!retired)
                attempt_monitor::report("rank_retirement", RAD_E_STATE, true);
            if (granted && retired) RAD_INFO("W5 %zu ranks released after drain", bdfs.size());
        } catch (...) {
            attempt_monitor::report("rank_retirement_exception", RAD_E_STATE, true);
        }
    }
};

}  // namespace brl::brt
