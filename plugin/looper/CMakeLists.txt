# The Radiance Looper (docs/LOOP.md, docs/HC-CASCADE.md) as a standalone plugin home.
#
# Brilliance keeps the looper out of the stock plugins. This directory builds a second plugin home,
# <build>/radiance_home_looper (share\radiance-looper in a package), holding:
#
#   architectures/qwen4exp_fp8.dll  the qwen4exp_fp8 plugin built from the same source with the
#                                   looper compiled in (RAD_QWEN4EXP_LOOP, RAD_LOOP_HOOKS): the loop
#                                   walk, HC-Cascade, the looper-* model options;
#   kernels/loopk.dll               the looper's own ops (loopk/ here).
#
# Put first on the radiance-home search path (<looper home>;<stock home>), its qwen4exp_fp8 shadows
# the stock one by file name (core/plugin/loader.cpp, load_dirs) and loopk joins the kernel set. The
# stock home is not touched: a server started without the looper home loads exactly the stock
# plugins. One process loads one plugin set, so a looper model and a stock Qwen4-Exp model cannot
# share a server process.
#
# Without the two defines the shared blocks and qwen4exp_fp8.cpp compile to their stock text, line
# for line: the hook sites are RAD_LOOP(...) macros that expand to nothing and guarded includes that
# replace blank lines (arch/common/rad_loop_hook.h; tests: loop_stock_source, loop_graph_fingerprint,
# loop_stock_home).

set(RAD_PLUGIN_OUT ${CMAKE_BINARY_DIR}/radiance_home_looper)
set(RAD_PLUGIN_INSTALL_HOME ${CMAKE_INSTALL_DATADIR}/radiance-looper)
file(MAKE_DIRECTORY ${RAD_PLUGIN_OUT}/kernels ${RAD_PLUGIN_OUT}/architectures)

# The looper's kernels, built into this home only.
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/loopk ${CMAKE_CURRENT_BINARY_DIR}/loopk)

# The looper build of qwen4exp_fp8: the target is qwen4exp_fp8_looper, the file qwen4exp_fp8.dll, so
# it shadows the stock plugin from this home.
set(_q4 ${CMAKE_SOURCE_DIR}/arch/qwen4exp_fp8)
set(_loop_q4 ${CMAKE_CURRENT_SOURCE_DIR}/arch/qwen4exp_fp8)
rad_add_plugin(qwen4exp_fp8_looper architectures
               SOURCES ${_q4}/qwen4exp_fp8.cpp ${_q4}/pipe_link_impl.cpp ${_loop_q4}/loop/loop_adapter.cpp)
set_target_properties(qwen4exp_fp8_looper PROPERTIES OUTPUT_NAME qwen4exp_fp8)
target_compile_definitions(qwen4exp_fp8_looper PRIVATE RAD_QWEN4EXP_LOOP=1 RAD_LOOP_HOOKS=1)
target_include_directories(qwen4exp_fp8_looper PRIVATE ${_q4} ${_loop_q4})

# The looper home's kernel set is the stock home's plus loopk: the stock kernels come from the stock
# home behind it on the search path, so nothing is copied here.
add_custom_target(radiance_home_looper ALL DEPENDS loopk qwen4exp_fp8_looper)
