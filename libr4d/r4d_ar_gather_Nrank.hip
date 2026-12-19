#include "r4d.h"
#include "r4d_ar_wide.h"
#include "r4d_chain.h"
#define RAD_AR_PFX     r4d
#define RAD_AR_UPFX    R4D
#define RAD_AR_PEERS_T R4DArWidePeers
#include "../kernelcommon/rad_gpu_ar_gather_Nrank.h"

void r4d_ar_gather_6rank(long long peer_scratch0, long long peer_scratch1, long long peer_scratch2, long long peer_scratch3, long long peer_scratch4,
                         long long peer_flags0, long long peer_flags1, long long peer_flags2, long long peer_flags3, long long peer_flags4, long long my_scratch,
                         long long my_flags, long long seq_ctrs, long long slot_stride16, long long inp, long long out,
                         long long n_elem, long long dtype, long long rank, long long row_elems, long long stream,
                         long long nblocks, long long nthreads, long long drain, long long acq, long long pub, long long dpitch,
                         long long spitch) {
  const long long ps[5] = {peer_scratch0, peer_scratch1, peer_scratch2, peer_scratch3, peer_scratch4};
  const long long pf[5] = {peer_flags0, peer_flags1, peer_flags2, peer_flags3, peer_flags4};
  /* No link gate at six ranks: the row answers 1, the engine releases by barrier. */
  ar_gather_wide_launch<6>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride16, inp, out, n_elem,
                           dtype, rank, row_elems, stream, nblocks, nthreads, drain, acq, pub,
                           0LL, 0LL, dpitch, spitch);
}
