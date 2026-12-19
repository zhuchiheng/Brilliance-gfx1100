#!/bin/sh
# linux/build.sh -- Brilliance: the host-only build on Linux, the counterpart of
# `win\build.ps1 -Flavor host` (no HIP, no card: the host backend, every tool, plugin and test that
# needs no card). For a Linux worker of the job scheduler (README "Approved remote kinds"), and for
# anyone checking a change builds on Linux.
#
#   sh linux/build.sh [--reconfigure] [--keep-going] [--test]
#
#   --reconfigure  delete the CMake cache first
#   --keep-going   keep building past failures (ninja -k 0), to collect every error in one pass
#   --test         run ctest afterwards
#
# Configures build-linux/host with Ninja and RAD_WITH_HIP=OFF. CMAKE_BUILD_PARALLEL_LEVEL
# overrides nproc on memory-limited hosts. Keep RelWithDebInfo's -O2 -DNDEBUG and omit
# -g to reduce peak RAM. Use upstream's ./build.sh --debug for a debug build.
# Install ccache and mold on PATH for faster rebuilds. Set CCACHE_DIR to share a cache
# between worktrees. With CC=clang CXX=clang++ on the first configure, the host emulator
# sources also use the compiler launcher. Install Clang's OpenMP runtime for parallel CPU ops.
# Exit 0 when everything asked for passed; 1 configure failed, 2 build failed, 3 tests failed.
# Upstream's ./build.sh stays as it is (it runs the fast tier only, at a fixed -j8).
set -u
repo=$(cd "$(dirname "$0")/.." && pwd)
build="$repo/build-linux/host"
jobs=${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}
test=0 reconf=0 keep=0
while [ $# -gt 0 ]; do
    case "$1" in
        --test)        test=1 ;;
        --reconfigure) reconf=1 ;;
        --keep-going)  keep=1 ;;
        *) echo "linux/build.sh: unknown option $1" >&2; exit 64 ;;
    esac
    shift
done

[ "$reconf" = 1 ] && rm -f "$build/CMakeCache.txt"
echo "linux/build.sh: $build, $jobs jobs"
# CMakeLists.txt already detects ccache for C++. Enable it for C sources too.
set --
if command -v ccache >/dev/null 2>&1; then
    set -- "$@" "-DCMAKE_C_COMPILER_LAUNCHER=$(command -v ccache)"
fi
# CMake 3.29 added linker selection for executables, shared libraries and modules.
if command -v ld.mold >/dev/null 2>&1 && cmake --help-variable CMAKE_LINKER_TYPE >/dev/null 2>&1; then
    set -- "$@" -DCMAKE_LINKER_TYPE=MOLD
fi
cmake -S "$repo" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DRAD_WITH_HIP=OFF \
    "$@" \
    -DCMAKE_C_FLAGS_RELWITHDEBINFO='-O2 -DNDEBUG' -DCMAKE_CXX_FLAGS_RELWITHDEBINFO='-O2 -DNDEBUG' \
    || { echo 'linux/build.sh: configure failed'; exit 1; }
if [ "$keep" = 1 ]; then
    cmake --build "$build" -j "$jobs" -- -k 0
else
    cmake --build "$build" -j "$jobs"
fi || { echo 'linux/build.sh: build failed'; exit 2; }
echo "linux/build.sh: build ok"

if [ "$test" = 1 ]; then
    ctest --test-dir "$build" -j "$jobs" --output-on-failure --no-tests=error \
        || { echo 'linux/build.sh: tests failed'; exit 3; }
    echo "linux/build.sh: tests ok"
fi
exit 0
