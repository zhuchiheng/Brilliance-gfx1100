/* r3dh_iqr_layout.cpp -- libr3d (r3dh) IQR weight layout / relayout / unrelayout hooks.
 * Shared host implementation lives in kernelcommon/rad_iqr_layout.h. */

#include "r3dh_args.h"
#include "rad_encoding.h"
#include "r3dh_iqr.h"
#include "r3dh_fp8_frag.h"
#include "r3dh_enc.h"
/* Brilliance: libr3d takes the host-SIMD relayout kernels libr4d already had. Without them the
 * load-time relayout of the 40 GB container runs the scalar fallback in rad_iqr_layout.h and
 * moves ~0.3 GB/s; with them it is vectorised and measured 1.6 GB/s, which is what turns a 70 s
 * weight sweep into 13 s (the rest of the load is disk). r3dh_hsimd.* is libr4d's r4d_hsimd.*
 * renamed; every level agrees with the scalar one bit for bit, which tests/relayout_iqr_test.cpp
 * and tests/relayout_parity_test.cpp check. */
#include "r3dh_hsimd.h"
#include "r3dh_par.h"

#define RAD_IQR_PFX              r3dh
#define RAD_IQR_UPFX             R3DH
#define RAD_IQR_TAG_PFX          "r3dh"
#define RAD_IQR_USE_HSIMD_PAR    1
#define RAD_IQR_WITH_VOCAB       1
#define RAD_IQR_HALO_EMBED_CHECK 1

#include "../kernelcommon/rad_iqr_layout.h"
