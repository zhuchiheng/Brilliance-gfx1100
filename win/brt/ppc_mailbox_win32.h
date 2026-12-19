// Private rank entry. Consume each borrowed snapshot only during its callback.
#pragma once
#include "brt/ppc_launch.h"
#include "../../libr4d/r4d_brt_mailbox.h"

namespace brl::brt::ppc_rank {
inline bool valid_join(const ppc_launch::Descriptor& packet, int rank, int world,
                       uint32_t pid, const BrlBrtMailboxV1* e) {
    if (!e || e->version != BRL_BRT_MAILBOX_V1 || e->bytes != sizeof *e ||
        e->local.reserved || e->ordinal < 0 || !e->name_bytes ||
        e->name_bytes >= sizeof e->name || e->name[e->name_bytes] ||
        std::memchr(e->name, 0, e->name_bytes) ||
        !pid || rank < 0 || rank >= world || rank >= BRL_BRT_MAILBOX_RANKS_V1 ||
        e->rank != rank || e->local.world != world ||
        e->joined.pid[rank].load() != pid) return false;
    return ppc_launch::check_mailbox(packet, e->ordinal, std::string_view(e->name, e->name_bytes),
                                     e->joined, e->local) == ppc_launch::Error::Ok;
}
}  // namespace brl::brt::ppc_rank
