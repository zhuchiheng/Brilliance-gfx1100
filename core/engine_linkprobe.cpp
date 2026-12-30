/* Brilliance (0.4.0, GitHub #5): the startup link probe's engine side (diag/linkprobe.h).
 *
 * Every serving card is timed, one card at a time: copies to and from several cards at once share
 * the host's memory and would understate the fast links. A threaded engine walks its ranks on the
 * calling thread; a process-per-card job takes turns, rank by rank, each turn closed by an
 * agreement (Ctl::agree_*, numbered by call order and the same in every process), and the figures
 * then meet in one agree_all so rank 0's log carries the comparison. Each process prints its own
 * card's line. Off (link-probe: off) or on the host backend, nothing is measured, printed or
 * agreed, the same in every process of a job. */
#include "engine_priv.h"
#include "diag/linkprobe.h"
#include "ppc/ctl.h"
#if defined(_WIN32)
#include "device/transport.h"
#endif

namespace rad {

#if defined(_WIN32)
namespace {
/* Hand the engine's serialized figures to libr4d before declare. Figures are in rank order for
 * both the threaded and the process-per-card paths (the latter agrees all of them first). */
void engine_links_publish(long long group, const std::vector<diag::LinkFigure>& figs) {
    const transport::View hooks;
    if (!hooks->engine_links) return;
    std::vector<int> rank, bus;
    std::vector<double> gbs;
    rank.reserve(figs.size());
    bus.reserve(figs.size());
    gbs.reserve(figs.size());
    for (const auto& f : figs) {
        rank.push_back(f.rank);
        bus.push_back(f.bus);
        gbs.push_back(diag::link_rate(f));
    }
    (void)hooks->engine_links(group, (int)rank.size(), rank.data(), bus.data(), gbs.data());
}
}  /* namespace */

/* Explicit clear for one engine's tp group: at the start of probe (probe off, host backend or a
 * reload) and at shutdown. No global env and no cached rates survive into another engine. */
void link_probe_reuse_clear(long long group) {
    const transport::View hooks;
    if (hooks->engine_links) (void)hooks->engine_links(group, 0, nullptr, nullptr, nullptr);
}
#endif

int Engine::link_probe_run() {
#if defined(_WIN32)
    /* Only tp4 consumes these figures (ar4_settle). The group is the actual `tp_group` handed
     * to init (engine_bringup.cpp): a process-per-card job's session id is the same in every
     * process. Clear first so probe off, host backend or a reload leaves no stale rates. */
    const long long group = ppc_session_id() ? 4096ll * ppc_session_id() : slot_base_;
    if (cfg_.tp == 4) link_probe_reuse_clear(group);
#endif
    if (!cfg_.link_probe || device_is_host() || ranks_.empty()) return RAD_OK;
    const int prev = dev_current();
    std::vector<diag::LinkFigure> figs;
    auto probe = [&](Rank& r) {
        diag::LinkFigure f{};
        f.rank = r.index;
        if (diag::link_probe_card(r.device, diag::kLinkProbeBytes, &f) != RAD_OK)
            RAD_INFO("link: rank %d: the probe could not make its 32 MiB buffers; not measured",
                     r.index);
        else
            RAD_INFO("%s", diag::link_line(f).c_str());
        figs.push_back(f);
    };
    if (ppc_) {
        if (ranks_.size() != 1) return RAD_E_STATE;
        Rank& mine = *ranks_[0];
        for (int turn = 0; turn < cfg_.tp; ++turn) {
            if (turn == mine.index) probe(mine);
            int64_t done = 0;
            RAD_TRY(ppc_agree_max("link.turn", &done));
        }
        if (figs.size() != 1) return RAD_E_STATE;
        std::vector<diag::LinkFigure> all((size_t)cfg_.tp);
        RAD_TRY(ppc_->agree_all("link.probe", &figs[0], (int64_t)sizeof(diag::LinkFigure),
                                all.data()));
        figs = std::move(all);
    } else {
        for (auto& r : ranks_) probe(*r);
    }
    if (prev >= 0) (void)rad_dev_set(prev);
#if defined(_WIN32)
    if (cfg_.tp == 4) engine_links_publish(group, figs);
#endif
    if (ppc_ && !ppc_leader()) return RAD_OK;
    const std::string w = diag::link_slow_warning(figs);
    if (!w.empty()) RAD_WARN("%s", w.c_str());
    return RAD_OK;
}

}  /* namespace rad */
