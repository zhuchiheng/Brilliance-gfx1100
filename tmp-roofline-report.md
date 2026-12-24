# Roofline models: AMD-Engine (Crimson) vs tela-rocm

Probe date 2026-12-25. Both repos shallow-cloned to `E:\software\_brilliance_probe\tmp-roofline\`:
- **AMD-Engine** = `amd-engine\` (github.com/Maggus407/AMD-XTX-Qwen4-Engine, "Crimson"; Rust + Vulkan, Qwen4-35B-A3B UD-IQ4_XS on RX 7900 XTX/gfx1100).
- **tela-rocm** = `tela-rocm\` (github.com/jaseyou/tela-rocm — found via GitHub search; community ROCm/HIP port of sfumato-ai/tela v0.5.23; last commit 2026-12-18).

Anchors below are `path:line` relative to each repo root. "unconfirmed (static read)" = not verified by running anything.

**Framing caveat:** tela-rocm is a **diffusion image/video engine** (MiniMax-H3, Qwen-Image 2.1, Krea 2, Ideogram 4.6, SeedVR2…), not an autoregressive LLM — there is no tok/s decode path (grep `tok/s|tokens/s` finds only weight-streaming/ring rates). The lcz-t3895 "W4A8" matches its `--quant dit=w4a8` MiniMax-H3 image path (`comfyui\README.md:18`, `docs\calibration\canonical_scenes.md:174`). Its "roofline" is therefore **per-kernel**, not per-token.

---

## 1. AMD-Engine (Crimson)

### (a) Explicit roofline model? — YES, three layers

1. **Model-level ceiling arithmetic in research docs** — `research\00-context-and-targets.md:36-61`: a weight-bytes-by-role table (dense trunk 1.650 GB read in full/token; routed experts 17.448 GB but only 8/256 = 0.545 GB/token; output head 0.417 GB) → **"Weights read per decoded token: 2.66 GB"** (:48), then a section literally titled **"## Ceiling (computed, not measured)"** (:52): `960 / 2.66 ≈ 361 tok/s` at 100% bandwidth (:55); depth-2 speculation ≈ 3.87 GB/round → 248 rounds/s × 1.78 tokens/round ≈ **440 tok/s** (:56-58); "Real engines use 25–37 % of the bandwidth bound" (:59).
2. **In-engine per-op roofline tracing** — `crates\gpu\src\roofline.rs` (Trace/Event records phase, layer, dispatches, grid, shader FNV-1a id, **bytes**, **mnk**, workgroup size parsed from SPIR-V `OpExecutionMode LocalSize`, :38-77). Enabled by `PF_RF=detail` + `PF_TRACE=1` (:20-23); hooked into prefill via `record_roofline()` / `take_roofline()` (`crates\engine\src\decode\prefill\survey.rs:27,47`, `run.rs:68,281`).
3. **Offline roofline analyzer** — `tools\roofline\` (~50 Python files). Core formula `work.py:43-57 roof(f, b, t, peak, bandwidth)`: `intensity = f/b`; `bound = min(peak, intensity*bandwidth)`; `knee = peak/bandwidth`; `fraction = f/t/bound`; `ideal_s = max(f/peak, b/bandwidth)` — "Never clamp a projection". FLOP/byte counting rules per shader family (FMA×2, WMMA 8192 ops/subgroup, IQ4_XS 136 B per 256 weights, GDN core, QSA…) documented in `tools\roofline\ANALYSIS.md:58-110`; outputs `ceilings.csv` + `roofline-fp16.svg`/`roofline-fp32.svg` (ANALYSIS.md:42-44). Ceilings default to **nominal XTX references** or a **local calibration** `ceilings.jsonl` measured on the same GPU/driver (ANALYSIS.md:12-16; measured medians `vram_copy`/`fp16_matrix`/`fp32_independent` wired in `tools\roofline\kv_kernels.py:236-243`).

README itself is empirical (measured tables), but the repo plainly *does* predict: "Ceiling (computed, not measured)" is its own header.

### (b) Hardware parameters — where they live

- **960 GB/s** HBM: `research\00-context-and-targets.md:54` ("384-bit × 20 Gbps GDDR6 = 960 GB/s (spec)"); also `research\02-rust-gpu-toolchain.md:229`.
- **FP16 peak 123 TFLOPS**: `research\02-rust-gpu-toolchain.md:250` ("512 × 96 × 2.5 GHz ≈ 123 TFLOPS f16", tagged [D] derived; "hipfire labels the same figure 'a model, not a measurement'"); `research\09-prefill-2026-12-09.md:280` (122.9 TFLOPS fp16 w/ fp32 accum). **Measured** kernel-form peak: 46 TMAC/s = 92 TFLOPS = 75% of peak (`research\09:16`; `research\10-prefill-beyond-2026-12-09.md:41`).
- **Measured stream bandwidth in code**: `crates\gpu\tests\device.rs:344-356` — stream-grid benchmark prints min/median/max GB/s; comment ":350 The R9700 measured 636 GB/s on this stream, the XTX 912 GB/s"; regression floor 700 (XTX) / 550 (R9700).
- **Power/clock context**: `research\06-below-the-engine-audit.md:84-90` (338 W board power under load vs 339 W cap, 2464 MHz vs 2526 max, mem 1249 MHz).
- **Not hardcoded in the Rust engine**: grep for `960|122.9|123` across `*.rs`/`*.glsl` finds no hardware constants (only unrelated hits). Constants live in research docs + Python tooling; the engine *measures* (device.rs stream test, hwmon via `tools\roofline\sensors.py`).
- **Bytes/token derivation**: `research\04-external-references.md:775` — independent recount (routed experts ~0.55 GB + shared 0.13 + mixers 0.32 + GDN 0.79 + QSA 0.29 + LM head 0.42 ≈ 2.5 GB/token) → "~380 tok/s at 960 GB/s"; explicitly "my arithmetic … **not a measurement**".

### (c) Predicted vs measured — YES, extensively

- Predicted: 361 tok/s (no spec) / ~440 tok/s (depth-2, physical bound) — `research\00:55-58,87`; milestone targets ≥140/≥200/≥250 tok/s decode, ≥2200/≥3500/≥6000 tok/s prefill (`research\00:82-87`); "70% gives about 250 tok/s" (`research\02:277`, planning figure 65–80% of 960 GB/s at :277).
- Measured: README "about **300 tokens/s**" (`README.md:30-31`, all experts in VRAM, high clocks); per-workload decode 285–323.5 tok/s, prefill 3.5K–6.5K tok/s (`README.md:34-42`); 512K/1M context decode 149.8–230.5 tok/s (`README.md:57-66`).
- **"We should get X but got Y" analysis**: `TODO.md:81` "Plain decode 175 / 164 / 176 (**54 % of the roof**)"; `research\06:92-95` "B8 and K6 found the round at **42–49 % of the bandwidth roof** with the routed-expert, mixer and GDN kernels **bound by instructions, not bytes**. Dense mat-vecs sit at **87–98 % of the roof**… Prefill is compute-bound (WMMA at 40–46 of 50–57 peak)"; `TODO.md:1866` budgets expert-byte savings "at 918 GB/s".
- lcz t3865's "290.5 t/s code decode (MTP spec=2)" is **not in the repo** (closest: code-guide 323.5/319.0 tok/s at 128K/256K, `README.md:38,41`) — unconfirmed (static read); likely a different prompt/clock run.

### (d) Decode bound classification

- **Modeled** as bandwidth-bound: tok/s = 960 GB/s ÷ 2.66 GB/token (`research\00:52-55`).
- **Actual** per kernel: sparse/routed-expert, mixer, GDN kernels are **instruction-bound** (42–49% of BW roof); dense mat-vecs reach 87–98% of the BW roof (`research\06:92-94`). So the residual gap to the 361/440 ceiling is attributed to instruction overhead + per-kernel/launch overhead, not raw bandwidth ("Real engines use 25–37% of the bandwidth bound", `research\00:59`).
- **Prefill = compute-bound**: WMMA at 40–46 of 50–57 achievable peak TFLOPS (`research\06:95`); measured kernel-form peak 92 TFLOPS = 75% of 122.9 (`research\09:16,280-282`).
- No explicit "latency-bound" label, but `research\04-external-references.md:524` attributes the gap vs RTX 4090+Strata to "**launch count, router batching, and dense-path kernels**… bandwidth does not explain that gap" — i.e. launch/latency effects at small M.

### (e) Vulkan specifics

- **Roofline constants are hardware-level, not API-level**: 960 GB/s GDDR6 and 123 TFLOPS WMMA are properties of gfx1100; Vulkan reaches the same WMMA via `VK_KHR_cooperative_matrix` ("exposed here"; iu4 unreachable — `research\02:255`). No doc claims Vulkan changes the roofline numbers.
- **Vulkan-specific differences that do matter** (all `research\02-rust-gpu-toolchain.md`): RADV defaults compute shaders to **wave64** (`subgroupSize = 64`), wave32 via `RADV_PERFTEST=cswave32` (:238); only `_w32` WMMA builtins exist for gfx11 (:239); Vulkan per-workgroup LDS limit 64 KiB vs 128 KiB spec (:222); "ROCm showed bursty GPU utilisation where Vulkan was steady" (:286).
- The in-engine roofline trace **is** Vulkan-shaped: shader identity = FNV-1a of SPIR-V bytes, workgroup size parsed from SPIR-V opcode stream (`crates\gpu\src\roofline.rs:9-35,38-77`).
- **How it reaches ~290–370 t/s**: MTP/speculation depth 2 (`docs\benchmarks.md:24` "speculation depth 2"; all README decode rows run with it) converts the 2.66 GB/token bandwidth roof into ~440 tok/s potential (`research\00:56-58`); measured 285–323 tok/s = 65–90% of that bound. The bytes/token → GB/s → tok/s chain is exactly the `research\00:48-58` arithmetic.

---

## 2. tela-rocm (jaseyou/tela-rocm)

### (a) Explicit roofline model? — YES, but kernel-level calibration, no model-level formula

1. **`native\apps\bench\roofline.cu`** — a hardware + kernel roofline bench. Measures **theoretical** bus BW from device props (`:334` → `gpu::dram_peak_gbps(mem_khz, bus_bits, integrated)`, impl `native\src\gpu\profile.cpp:95`), then **measured** HBM read / copy / D2D (`:343-350`), PCIe pinned/pageable H2D/D2H (`:356-357`, report `:432-434`), and best cuBLASLt/cuBLAS TFLOPS per dtype by algo search (`:379-385`). Prints "Clocks & Bus: Core=… Mem=… Bus=…-bit, Theoretical Bus = **X GB/s**" (`:423`) and every row as achieved GB/s or TOPS with **% of ceiling** (`:426-434`).
   - **Pass/fail bars hardcoded**: `k_hbm_bar_pct = 95.0`, `k_tc_bar_pct = 90.0`, `k_tc_ideal_pct = 95.0` (`:54`); HBM rows graded against the *measured* HBM_COPY roof, TC rows against a reference ceiling (`record_hbm`/`record_tc`, `:536-550`; `PASS(ideal)` ≥95%, `PASS` ≥90%).
2. **`scripts\profile_ncu.sh`** — single-pass Nsight Compute roofline & warp-stall capture ("21 verified roofline, pipe-utilization, occupancy, register, and warp-stall metrics", `docs\PERF_ENGINEERING.md:8,134`); per-kernel bottleneck classification (`PERF_ENGINEERING.md:149-153`): **MEM-BOUND** (max(DRAM%,L2%,L1%,LSU%) ≥ 60%), **COMPUTE-BOUND** (max(SM%,TC%,FMA%,XU%) ≥ 60%), else **STALL-BOUND** (inspect top-2 stalls: long_sb, short_sb, barrier, mio, lg, math_pipe, not_sel).
3. **`docs\calibration\canonical_scenes.md`** — locked canonical scenes/prompts/seeds every benchmark & parity check must reuse (:1-5, routing table :27-40): purely empirical wall-clock/parity methodology, no formula.

**No model-level "bytes → expected tok/s" prediction exists** — no LLM decode path to predict (see framing caveat). Closest to a prediction: the PASS/FAIL bars declare what each kernel *should* reach vs what it does.

### (b) Hardware parameters

- **Runtime-discovered, not hardcoded**: `gpu::dram_peak_gbps(mem_clock_khz, bus_bits, is_integrated)` (`native\src\gpu\profile.cpp:95`, decl `profile.h:65`); unit test pins the formula: 8533000 kHz × 256-bit → 546.112 GB/s (`native\tests\cpu\gpu_pick.cpp:52-59`). The bench prints core/mem MHz + bus bits from device props (`roofline.cu:422-423`).
- **Local ceilings = measured in the same run**: HBM_COPY GB/s and cuBLASLt best TFLOPS (`roofline.cu:343-350,379-385`) — i.e. it calibrates its own roof per card rather than citing spec sheets.
- ncu metrics are `% of peak sustained` (`scripts\profile_ncu.sh:93-101`).
- No PCIe-bandwidth constant in the model; PCIe measured per kind (`roofline.cu:356-357`).

### (c) Predicted vs measured

- Per kernel: every roofline.cu row prints achieved vs ceiling with PASS/FAIL against the 95%/90% bars (`:536-550`). Example measured-vs-SOL claim: "fused_qkv_f16 hits **615.1 TOPS**; fused_res_q & int8::quantize hit **935 GB/s (97.9% HBM SOL)**" (`skills\tela\models\ideogram-4.6.md:252`).
- End-to-end: all README numbers are measured wall-clock speedups (e.g. R9700 video decode 107.3 s → 32.9 s = 3.26×; 7900 XTX full render 999.0 s → 481.1 s = 2.08×, `README.md` highlights).
- **No "we should get X but got Y" model-level analysis found** — unconfirmed (static read); the repo's style is measured A/B + kernel SOL percentages.

### (d) Decode bound classification

- No LLM decode. Per-kernel: MEM-BOUND / COMPUTE-BOUND / **STALL-BOUND** taxonomy via ncu (`docs\PERF_ENGINEERING.md:149-153`) — STALL-BOUND is its latency-bound category (dependency chains, barriers, occupancy cliffs).
- HBM kernels graded against 95% of the measured copy roof (`roofline.cu:54,542`); tensor-core kernels against 90%/95% bars (`:54,549-550`).

### (e) Vulkan? — N/A

HIP/C++ engine (`.cu` sources; repo keeps NVIDIA tooling — cuBLASLt, ncu, sm_86/89/120 references — with the AMD port via HIP for gfx1100/gfx1201; whether `roofline.cu`'s cuBLASLt path runs on AMD or only on NVIDIA is unconfirmed (static read)). Roofline story is hardware-calibration + per-kernel SOL, not an API-level model.

---

## Comparison-table feed (one line each)

| | AMD-Engine (Crimson) | tela-rocm |
|---|---|---|
| Explicit roofline | **Yes ×3**: bytes/token ceiling doc (`research\00:48-61`), in-engine trace (`crates\gpu\src\roofline.rs`), offline analyzer `roof()` (`tools\roofline\work.py:43-57`) | **Yes, kernel-level**: calibration bench (`native\apps\bench\roofline.cu`) + ncu SOL/stall classification (`scripts\profile_ncu.sh`) |
| Prediction formula | tok/s = BW ÷ bytes/token (960/2.66≈361; spec-2 ≈440); roof = min(peak, AI×BW) | none at model level; per-kernel % of measured/SOL ceilings with 95/90% PASS bars |
| HW params | 960 GB/s, 123 TFLOPS (docs); measured 912 GB/s stream (device.rs:350); not hardcoded in Rust | runtime device props (mem kHz × bus bits → profile.cpp:95); ceilings re-measured each run |
| Pred vs measured | Yes: 361/440 predicted vs 285–323 measured; per-kernel 42–49% vs 87–98% of roof (06:92-95) | Yes per kernel (SOL% + PASS/FAIL); no model-level pred-vs-measured text |
| Decode bound | bandwidth-bound model; actual: instruction-bound sparse kernels, launch-overhead residual | no LLM decode; MEM/COMPUTE/STALL-BOUND per kernel |
| Stack | Rust + **Vulkan** (coopmat = same WMMA; roofline unchanged by API) | C++20 + **HIP** (NVIDIA tooling retained) |
