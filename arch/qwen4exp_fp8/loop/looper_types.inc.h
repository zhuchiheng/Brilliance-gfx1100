/* looper_types.inc.h -- LOOP: the Looper's types for qwen4exp_fp8.cpp's Model (docs/LOOP.md).
 *
 * qwen4exp_fp8.cpp includes this before `struct Model`, inside its namespace, on a line that was
 * blank before the port. It is empty outside the looper build (RAD_QWEN4EXP_LOOP, plugin/looper),
 * so the stock plugin compiles the pre-port text. */
#ifdef RAD_QWEN4EXP_LOOP
#include <loop/loop_qwen4exp.h>
#include <loop/cascade.h>
#endif
