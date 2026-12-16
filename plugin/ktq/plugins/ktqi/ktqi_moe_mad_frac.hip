// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Deadcode, Hero422, keptn42, and the radiance contributors
// Derived from StillDeadcode/radiance (mad/iqr) and Hero422/rad-exl3-mix, modified for KTQ.
// ktqi_moe_mad_frac.hip -- fractional-rate routed-expert KTQ kernels (codebook mad).
#include "ktqi_moe.hip.h"

extern "C" int ktqi_launch_moe_mad_frac(const KtqiMoe* a, void* stream) {
  return ktqi_moe_launch_cb_frac<KTQI_DEV_CB_MAD>(a, stream);
}
