# Local RDNA3 (gfx1100) optimizations — last updated 2026-12-08

These are the only source changes this tree carries on top of upstream `3921ccc`. All of them sit behind an
existing build option or a new environment variable, so an unmodified build behaves exactly as before.

Measured on: RX 7900 XTX 24 GB (gfx1100), Ryzen 7 9700X, Windows 11, ROCm 7.2 toolchain
(`_rocm_sdk_devel` clang 24), model `qwen3.8-flash-next` V31 abliterated pack (IQ4_XS/IQ2_S experts, Q5_0 down),
512K context, `--kv int8`, `--kv-resident 20480`, `--vram-reserve-mib 2048`.

## Result (300K-token prompt, prompt compression off)

| metric | before | after | delta |
|---|---:|---:|---:|
| prefill | 2,113 tok/s | **2,583 tok/s** | **+22.2 %** |
| GPU timeline | 143.5 s | **116.7 s** | −18.7 % |
| `gemm gate/up` | 26.4 s | 20.6 s | −22 % |
| `dequant` | 13.1 s | 5.4 s | −59 % |
| `qsa select` | 15.9 s | 9.4 s | −41 % |
| short-context decode | 88–92 tok/s | 88–96 tok/s | unchanged |
| 300K decode (with kv-resident 20480) | 57.3 tok/s | ≈75 tok/s | +31 % |

## The three changes that matter

### 1. `CMakeLists.txt` — pointer-table MMQ can be built for HIP (inert unless `-DSTRATA_MMQ_TAB=ON`)

Upstream builds the pointer-table MMQ (`STRATA_MMQ_TAB`, used by `STRATA_MMQ_DIRECT=1`) only from the CUDA
branch of the MMQ target; the HIP branch never evaluated the block. This adds the same fingerprint-gated block
to the HIP branch (`target_compile_definitions(strata_mmq PRIVATE GGML_USE_HIP=1)` is the anchor) and lists
`q5_0` among the per-type instances. The `mmq.cuh` region hash must match
`36e4dc71…f043eb0` (the pinned llama.cpp `3cf03257`), otherwise the feature stays off — a different llama.cpp
scheduler therefore cannot silently break the build.

Effect at runtime: **none by itself.** It made the direct path *compilable* on HIP so the next item could be
diagnosed. `STRATA_MMQ_DIRECT=1` still selects 0 of 48 layers because `tab_has_type()` has no Q5_0 instance in
its dispatcher; the gather path is what runs.

### 2. `src/prefill/moe_mmq.cu` — drop the `__HIPCC__` gate on the tab declarations

Two `#if defined(STRATA_MMQ_TAB) && !defined(__HIPCC__)` become `#if defined(STRATA_MMQ_TAB)` (the include of
`moe_mmq_tab.hpp` and `tab_built()`). Required for item 1 to link; still inert without `-DSTRATA_MMQ_TAB=ON`.

### 3. `src/kernels/cuda/qsa_select.cu` — `STRATA_SELECT_FORCE11=1` (+5.7 % prefill)

`sel_gfx12_device()` returns true on gfx1100 as well (it accepts `gfx_arch_is_gfx11_wmma()`), so RDNA3 always ran
the *gfx12* WMMA block-scoring kernel while the engine's dedicated gfx1100 arm (`qsa_block_scores_wmma`) was
never reached. The new env var forces `sel_gfx12_device()` to false, which selects the gfx1100 arm:

```
strata select: prompt scorer arm = wmma (gfx1100, opt-in)
```

| arm | prefill | GPU timeline |
|---|---:|---:|
| gfx12 (upstream default) | 2,386 tok/s | 126.3 s |
| **gfx1100 (`STRATA_SELECT_FORCE11=1`)** | **2,522 tok/s** | **120.1 s** |

## Two measurement aids (compiled in, inert at runtime)

### `src/core/layer.cpp` + `include/strata/core/layer.hpp` — `stage_timing_dump(tag)`

Prints the per-slot milliseconds accumulated since process start (same event pairs as `stage_timing_report`,
without the reset). Called from the decode loop when `STRATA_KSTAGE=1`:

### `src/program/generate.cpp` — the call site

```cpp
if ((dec_windows % 100) == 0 && std::getenv("STRATA_KSTAGE") != nullptr)
    strata::core::stage_timing_dump("decode");
```

### `src/prefill/prefill.cpp` — `STRATA_MMQ_DEBUG=1`

Two prints in `mmq_plan()`: the per-layer formats with `fits()` verdicts, and (in the `STRATA_MMQ_DIRECT`
block) the four conditions that decide `direct`. This is what located the real problem:

```
strata mmq types: layer 0 gu_type=18 d_type=6 fits(gu,1280)=1 fits(d,2560)=0
```

`d_type=6` is **Q5_0**, and `supported()` accepts Q5_0 only under `STRATA_ORCA_Q4KS_MMQ` — so every layer fell
back to the FP16 dequantize+GEMM path (`dequant` 13.1 s). **Building with `-DSTRATA_ORCA_Q4KS_MMQ=ON` is what
produced the +12.9 % prefill**; no source change was needed for it.

## Build

`build-rdna3-optimized.cmd` is the exact recipe (Windows, MSVC vcvars + ROCm clang, Ninja):

```
cmake -G Ninja -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DGPU_TARGETS=gfx1100 \
  -DSTRATA_MMQ_TAB=ON -DSTRATA_ORCA_Q4KS_MMQ=ON ... 
cmake --build <dir> --target strata -j 12
```

Note: linking fails with `permission denied` while a `strata` process holds the output exe — stop the engine
before building.

## Runtime configuration that goes with this tree

`fork-8090-optimized-20261205.json` (Strata Terminal profile). The env block matters:

```json
"STRATA_SELECT_FORCE11": "1",
"STRATA_PF_FUSED": "1"
```

`STRATA_PF_FUSED=1` (upstream feature, no source change) routes the prompt experts through the fused int8
kernels: `gemm gate/up` 24.4 s → 20.6 s, prefill 2,448 → 2,583 tok/s.

## Verification performed

| check | result |
|---|---|
| `GET /health` | `loaded=true`, `images=true`, ctx 524288 |
| short-context decode, 3 runs | 90.5 / 101.8 / 97.0 tok/s |
| 300K prefill, 3 configurations | 2,386 / 2,448 / 2,583 tok/s |
| answer: "17 * 23 + 91" | `482` (same before and after) |
| answer: reverse-string one-liner | `s[::-1]` (same before and after) |
| rollback image | previous binary kept as `strata-before-orca.exe` |

No bit-exactness claim: `STRATA_ORCA_Q4KS_MMQ` and `STRATA_PF_FUSED` change the arithmetic (int8 dots instead of
an FP16 dequantized product), which is exactly where the time comes from. The answers compared above were equal.

## What did NOT help (measured, do not retry)

`STRATA_MMQ_TILE_ROWS=64`, `STRATA_PLE_BATCH=64`, `STRATA_MMQ_GROUP_SORT=1`, `STRATA_PF_F16=1`,
`STRATA_PF_PAD=0`, `STRATA_DENSE_MMQ=1`, `--prefill 49152` (the engine clamps it to ~24.5K for VRAM),
llama.cpp update (would invalidate the tab fingerprint and is unrelated to the bottleneck).

Roofline, for the next attempt: the MoE GEMM shapes (M≈500 per expert) reach only 5–16 % of the card's int8
peak even with AMD's own rocBLAS (`int8_gemm_bench`, 12.6–38.9 TOPS vs ~246 TOPS peak; the engine's MMQ sits at
27.5 TOPS). The remaining prefill time is bounded by VRAM (28.8 GB PLE table, 24 GB card) rather than by code.

See `KERNEL-OPT-PLAN.md` for the full measurement log and `RUNBOOK-ENGINE.md` for the deploy/rollback procedure.

## Follow-up (2026-12-06): `STRATA_QSA_ROWS=1`

Upstream PR #8139 turns four exact decode switches on by default for gfx1100. Two of them cannot apply on Windows
HIP (`STRATA_ADAPT_OVERLAP` is refused, `STRATA_GR_FUSED`'s fused path is never taken), and `STRATA_VERIFY_QDEDUP`
is already in this machine's profile. The one that was missing is `STRATA_QSA_ROWS=1` (the window's block scores
with the queries in registers); DETAILS.md lists it as exact and it is on by default on sm_86.

Measured here on the V31 pack, short prompt, 4 runs each:

| profile | decode |
|---|---:|
| without | 87.4 / 89.9 / 88.3 / 80.1 (avg 86.4) |
| with `STRATA_QSA_ROWS=1` | 90.2 / 90.5 / 89.3 / 89.3 (avg 89.8), then 5 more: median 91.4 |

+3.9 % and a visibly tighter spread. A 32K-context A/B was inconclusive (conversation-cache reuse makes the
second run of a pair unrepresentative). The switch changes no arithmetic, so no quality check beyond the usual
`17*23+91 = 482` sanity answer was needed.

## 2026-12-08 · drive the display from the iGPU (+9 % decode)

The 7900 XTX was also driving the monitor. Moving the HDMI cable to the motherboard port (the
Ryzen 7 9700X's `gfx1036` iGPU), with `iGPU Multi-Monitor` enabled in the BIOS, leaves the
discrete card to compute only:

| | display on the 7900 XTX | display on the iGPU |
|---|---:|---:|
| free VRAM after load | 1,673–1,684 MiB | 1,831 MiB |
| expert cache slots (V31) | 6,125 | 6,490 |
| decode, V31, median of 5 | 92.6 tok/s | 101.1 tok/s (best 110.0) |

No configuration changed; the WDDM reserve line stays at `23748 of 24560 MiB` because that
reserve is the OS, not the display. Details, the device-order caveat and the GameViewer A/B
(102.1 vs 104.6 tok/s, inside the spread) are in [IGPU-DISPLAY.md](IGPU-DISPLAY.md).

**If the CPU has integrated graphics, use it for the display.** Keep `--vram-reserve-mib 2048` afterwards: the 1,831 MiB it leaves free does not convert into speed when handed to the expert cache (swept 2048/1024/512 on 2026-12-08 — 107.9 / 106.8 / 102.6 tok/s).
