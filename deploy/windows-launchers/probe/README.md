# deploy/windows-launchers/probe — standalone measurement probes

One question, one program, one table. Every probe is a standalone exe: **outside every CMake build
graph** (`windows-launchers` has 0 hits in any CMakeLists), compiled by hand, linked only against
`amdhip64` + the MSVC runtime — never against `rad_core` or `libr3d`. That is why a probe can run
while the production engine holds the GPU.

## The five disciplines (docs-probe-results.md §301, ported from Nibbler's lab/)

1. One question, one program, one table — a probe answers one question and prints one RESULT block.
2. Under a minute, RESULT lines — every measurement line starts with `RESULT` so logs can be grepped.
3. Read tests use ≥512 MB (far past any cache), different data per iteration, and print
   `raw read (ceiling)` next to their own numbers — the ceiling is measured in the same run.
4. Prove correct against a CPU reference in the same program before timing —
   **a fast wrong kernel is worth nothing**.
5. Leave a README (or a header comment) per topic: question / one-line answer / table / rejected.

## probe_common.h

The shared harness (ported in shape from Nibbler's `lab/common/lab.h`, in HIP): `CK` error macro,
`probe::Timing`, `probe::time_gpu` (warm-up ×2 + reps, best/median), `probe::report` (the RESULT
format), `probe::device_line` (machine identity per run), `probe::clk` / `probe::clk_delta`
(gfx1100's 20-bit clock, wrap-safe), `probe::raw_read` + `raw_read_kernel` (the ceiling).

Build:

    . E:\software\_brilliance_probe\win\env.ps1
    hipcc --offload-arch=gfx1100 -O2 probe_common_selftest.hip -o probe_common_selftest.exe
    .\probe_common_selftest.exe

Three HIP naming traps (found by compiling, 2026-12-21): the wavefront attribute is
`hipDeviceAttributeWarpSize` (there is no `...WavefrontSize`); the CU count is
`hipDeviceAttributeMultiprocessorCount` (there is no `...MaxComputeUnits`); and there is no
`__ldcs` — `raw_read_kernel` uses plain `__restrict__` loads, the same pattern as `hbm_peak.hip`
(the 887 GB/s baseline), so the ceiling is measured the way the baseline was.

The existing 34 probes keep their own code; the convention applies to new probes.
Templates: `probe_common_selftest.hip` (exercises every part of the header) and
`probe_common_smoke.cpp` (the .cpp path — hipcc compiles .cpp in HIP mode).