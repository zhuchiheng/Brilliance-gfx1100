/* rad_reasoning_rows.h -- Brilliance: an optional per-row reasoning mask for an architecture that
 * runs reasoning tokens differently (the Radiance Looper's HC-Cascade, docs/HC-CASCADE.md).
 *
 * Additive host exports, beside the builder and runtime halves of the ABI. No struct changes
 * layout and RAD_ABI_VERSION does not move: a plugin that never calls these is served exactly as
 * before, and the core builds no mask for a program that did not ask for one.
 *
 * A plugin asks for the mask at declare with rad_declare_reasoning_rows. From then on the core
 * tracks, for every request whose chat template marks its reasoning (a known close marker), the
 * committed interval of generated tokens inside the reasoning span, and on each trunk pass hands the
 * plugin one byte a token row: 1 inside reasoning, 0 outside (prompt rows, answer rows, rows of a
 * request without reasoning markers). A draft row of a verify step takes the phase of its parent
 * row, never a sibling's. While a request's reasoning is still open the core issues no step ahead
 * of the previous one's commit, since the next step's mask depends on the tokens it accepts.
 *
 * rad_batch_reasoning_rows(batch) returns that mask for the pass being issued ([n_tok] host bytes,
 * valid for the issue of that pass), or null when no row of the pass is inside reasoning, on a
 * draft pass, and on every pass of a program that did not declare it. A pass with a mask depends
 * on it, so the plugin's rad_arch_pass_key returns 0 for it (the core then never records it).
 */
#ifndef RAD_REASONING_ROWS_H
#define RAD_REASONING_ROWS_H

#include "rad_builder.h"
#include "rad_runtime.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The program reads RadBatch rows' reasoning phase (above). Declare-time only. */
int rad_declare_reasoning_rows(RadBuilder* b);

/* The mask for `batch`'s rows, or null (above). */
const uint8_t* rad_batch_reasoning_rows(const RadBatch* batch);

#ifdef __cplusplus
}
#endif

#endif /* RAD_REASONING_ROWS_H */
