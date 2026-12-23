# R9700 FitQ 2.0 — Native Int8 WMMA LLM Inference for AMD RDNA4 (`gfx1201`) in ExLlamaV3

[![GPU](https://img.shields.io/badge/AMD_GPU-Radeon_AI_PRO_R9700_(gfx1201)-ed1c24?style=flat-square)](docs/qwen4-fitq2-benchmarks.md)
[![Single-Stream](https://img.shields.io/badge/Qwen4--35B--A3B_+_DFlash2-353.2_tok%2Fs-3fb950?style=flat-square)](docs/qwen4-fitq2-benchmarks.md)
[![Batched](https://img.shields.io/badge/Batched_bsz%3D16-919.9_tok%2Fs-58a6ff?style=flat-square)](docs/qwen4-fitq2-benchmarks.md)
[![Prefill](https://img.shields.io/badge/Prefill_2048-7%2C081_tok%2Fs-a371f7?style=flat-square)](docs/qwen4-fitq2-benchmarks.md)
[![VRAM](https://img.shields.io/badge/VRAM_Footprint-19.48_GiB-f0883e?style=flat-square)](docs/qwen4-fitq2-benchmarks.md)
[![Verify KL](https://img.shields.io/badge/Verify_KL_vs_FP16-0.00014_(100%25_top--1)-3fb950?style=flat-square)](docs/qwen4-fitq2-benchmarks.md)

Native **FitQ 2.0 (`FITQ2`)** inference, ROCm HIP **Int8 WMMA (`v_wmma_i32_16x16x16_iu8`)** kernels, **DFlash2** speculative decoding acceleration, and reproducible benchmarks for the **AMD Radeon AI PRO R9700** (`gfx1201` / RDNA4, 32 GB) in our [ExLlamaV3 fork](https://github.com/jraw95/exllamav3).

Instead of dequantizing compressed weights to FP16 in global memory, our `gfx1201` kernels decode packed FitQ 2.0 trellis weights straight into registers and multiply directly through RDNA4's **Int8 matrix cores** (335 measured Int8 TOPS vs 180 measured FP16 TFLOPS) with zero register spills and zero FP16 fallback dispatches.

<p align="center">
  <img src="assets/r9700-qwen4-benchmarks.svg" alt="AMD Radeon AI PRO R9700 Qwen4-35B-A3B FitQ 2.0 4bpw benchmark comparison showing 353.2 tok/s copy-edit, 240.6 tok/s code-nothink, 183.1 tok/s code-think, 150.6 tok/s reasoning, and 919.9 tok/s batched decode at batch size 16" width="820">
</p>

## Headline R9700 Benchmarks (`Qwen4-35B-A3B-FITQ2-4bpw`)

Measured on `mint-k12` (AMD Radeon AI PRO R9700 32 GB, ECC-on measured roof `551 GB/s` VRAM read / `335 Int8 TOPS`, `EXL3_EXPANDABLE_SEGMENTS=0`, `EXL3_GRAPHS=0`, `EXL3_FITQ2_STRICT_INT8=1`, `0` A16 fallbacks across `10,326,200` dispatches):

| Engine & Quantization (R9700 ECC-on) | VRAM | `copy_edit` | `code_nothink` | `code_think` | `reasoning` | `prefill 2048` | `bsz=16` batched |
|---|---:|---:|---:|---:|---:|---:|---:|
| **FitQ 2.0 4bpw + DFlash2 (ours, Stage E)** | **19.48 GiB** | **353.2 tok/s** | **240.6 tok/s** | **183.1 tok/s** | **150.6 tok/s** | **7,081 tok/s** | **919.9 tok/s** |
| RedShift 6bpw Turbo + DFlash2 | 28.2 GiB | — | 224.2 tok/s | 173.0 tok/s | 140.9 tok/s | 4,053 tok/s | — |
| Patched `llama.cpp` Vulkan `UD-Q3_K_XL` + DFlash2 | 19.0–24.3 GiB | — | 197.0 tok/s | 145.2 tok/s | — | 2,726–2,972 tok/s | — |
| `EXL3-HIP` 3bpw C++20 + MTP | 14.8 GiB | — | 175.9 tok/s | 164.1 tok/s | 139.3 tok/s | — | — |

- **Base single-token decode (no draft):** `82.1–83.3 tok/s` (`lm_head` `248320×2048 fq6` runs at `521.8 GB/s` = **94.7%** of the measured `551 GB/s` R9700 VRAM roof).
- **Batched decode scaling:** `296.0–307.4 tok/s` (`bsz=4`), `519.9–535.8 tok/s` (`bsz=8`), and **`919.9–934.8 tok/s`** (`bsz=16`, **2.5×** Stage D).
- **Numerical accuracy vs exact FP16 (`A16`) reference:** Stage E 8-token verify KL is **`0.00014` median** (`0.00063` mean, `0.00608` max) with **`100.00%` top-1 agreement**.
- **Full numbers, hardware floor derivation, and profiling breakdown:** [docs/qwen4-fitq2-benchmarks.md](docs/qwen4-fitq2-benchmarks.md).

## Project Roadmap & Checklist

### Completed Milestones
- [x] **Phase 1 — FitQ 2.0 Format Audit & Architecture Plan:** Audited `2.0-dev` trellis codebooks, shard manifests, and ExLlamaV3 integration surface ([docs/phase1-audit-and-plan.md](docs/phase1-audit-and-plan.md)).
- [x] **Stage A — Bit-Exact FitQ 2.0 Decoder & Manifest Reader:** Implemented all 16 FitQ 2.0 codes and manifest validator; passed 81/81 CPU + R9700 golden-vector tests ([ExLlamaV3 PR #1](https://github.com/jraw95/exllamav3/pull/1)).
- [x] **R9700 Hardware Roofline & Structural ISA Gate:** Measured real R9700 roofs (`551 GB/s` VRAM, `1,760 GB/s` LLC, `335 Int8 TOPS`, `3.2 µs` launch) and built automated `v_wmma_i32_16x16x16_iu8` + zero-spill verification in [`scripts/check_int8_wmma.py`](scripts/check_int8_wmma.py) ([r9700-fitq2 PR #1](https://github.com/jraw95/r9700-fitq2/pull/1)).
- [x] **Stage B — Direct Packed `gfx1201` Int8 WMMA Kernels:** Implemented Wave32 register-direct decode-to-WMMA GEMV/IGEMM kernels, split-byte 16-bit activations for high-bit codes (`fq5`/`fq5p5`/`fq6`/`plain8`), 32 MiB LLC-resident prefill slabs, and `LinearFITQ2` ([ExLlamaV3 PR #2](https://github.com/jraw95/exllamav3/pull/2)).
- [x] **Stage C — End-to-End Qwen4-35B-A3B Loading & PLE Fix:** Wired `LinearFITQ2` into ExLlamaV3's checkpoint loader, fixed Qwen4's scalar FP8 `ngram_embedding.weight_scale` bug (dropping decode KL from `0.244` to `0.00424`), and verified strict Int8 generation ([ExLlamaV3 PR #3](https://github.com/jraw95/exllamav3/pull/3)).
- [x] **Stage D — Zero-Sync Fused MoE Decode/Prefill & `Fitq2GemvPlan`:** Added device-routed MoE kernels with fused shared-expert dual-rotation + sigmoid gate, 64-CU `Fitq2GemvPlan`, fused GDN `gdn_ba_gemv`, and 4-way fused QSA attention — reaching `81.4 tok/s` decode and `7,081 tok/s` prefill ([ExLlamaV3 PR #4](https://github.com/jraw95/exllamav3/pull/4)).
- [x] **Stage E — DFlash2 Speculative Verify & Batched Decode Breakthrough:** Added GPU expert-grouped verify WMMA (`M=2..16`), `LinearFITQ2.reconstruct_columns` for Int8 `SparseHead`, native `gfx12` FP16 WMMA `GatedResidual` and skinny-M GEMM, zero-copy GDN verify, and fast `PLELayer` `save_history` — passing **365/365 tests**, **17/17 Int8 + 6/6 FP16 WMMA ISA gates** (0 spills), and reaching **353.2 tok/s** single-stream and **919.9 tok/s** `bsz=16` ([ExLlamaV3 PR #5](https://github.com/jraw95/exllamav3/pull/5), [r9700-fitq2 PR #2](https://github.com/jraw95/r9700-fitq2/pull/2)).

### Up Next
- [ ] **Merge Stage E & Consolidate Stack:** Review and merge [ExLlamaV3 PR #5](https://github.com/jraw95/exllamav3/pull/5) and consolidate the FitQ 2.0 branch stack onto `jraw95/exllamav3` `dev`.
- [ ] **ECC-Off Bandwidth Re-Benchmark (`amdgpu.ras_enable=0`):** Re-run the Stage E suite after a cold power cycle (~`610 GB/s` VRAM roof vs `551 GB/s`, targeting ~`385+ tok/s` `copy_edit` and ~`265+ tok/s` `code_nothink`).
- [ ] **Expand Model & Bitrate Coverage:** Benchmark dense `Muse-Glimmer-1.5-30B-FITQ2-K6` alongside lower-bitrate Qwen4 checkpoints (`3bpw`, `K3.5`, `1.5bpw`).
- [ ] **ROCm Wave32 FitQ 2.0 Encoder:** Port the FitQ 2.0 trellis encoder to ROCm Wave32 to quantize large models (such as NemoChonk-Nano-95B) directly on the R9700.
- [ ] **RDNA4 Quickstart & Serving Guide:** Publish prebuilt ROCm wheels and TabbyAPI / OpenAI-compatible serving instructions for AMD `gfx1201` users.

## Why Native Int8 WMMA Matters on AMD RDNA4 (`gfx1201`)

| Capability | Paper Spec | Measured on R9700 | Why It Matters for FitQ 2.0 |
|---|---:|---:|---|
| Int8 Matrix Core (`v_wmma_i32_16x16x16_iu8`) | 383 TOPS | **335 TOPS** | **1.86×** higher real compute than FP16 (`180 TFLOPS`) |
| VRAM Bandwidth (ECC-on) | 640 GB/s | **551 GB/s** | Direct packed decode avoids FP16 weight round-trips (`lm_head` hits 94.7%) |
| 64 MB Infinity Cache (LLC) | — | **1,760 GB/s** | 32 MiB prefill slabs stay cache-resident during grouped MoE & dense IGEMM |
| Structural ISA Enforcement | — | **17/17 kernels** | `check_int8_wmma.py --require-wmma-iu8 --forbid-spills` blocks silent FP16 fallback |

## Reproducibility & Key Runtime Flags

Every benchmark in this repository enforces strict Int8 WMMA execution and avoids known Linux 7.0 ROCm VMM traps:

```bash
# Required runtime flags on Linux 7.0 + AMD R9700 (gfx1201)
export EXL3_EXPANDABLE_SEGMENTS=0   # Prevents HIP VMM illegal instruction on Linux 7.0
export EXL3_GRAPHS=0                # Keep eager mode (95.7% GPU-bound; avoids graph instability)
export EXL3_FITQ2_STRICT_INT8=1     # Forbid silent FP16/A16 fallback
export EXL3_FITQ2_A16_MIN_BITS=5    # Split-byte 16-bit activations for fq5/fq5p5/fq6/plain8

# Structural ISA + zero-spill verification on compiled ExLlamaV3 extension
python3 scripts/check_int8_wmma.py path/to/exllamav3_ext*.so \
  --pattern "fitq2_.*(gemv|igemm|wmma)" \
  --require-wmma-iu8 --forbid-spills
```

## Repository Map

- [`docs/qwen4-fitq2-benchmarks.md`](docs/qwen4-fitq2-benchmarks.md) — Complete Stage C → D → E benchmark tables, verify KL vs exact `A16`, hardware floor math, and ISA gate output.
- [`docs/phase1-audit-and-plan.md`](docs/phase1-audit-and-plan.md) — FitQ 2.0 format audit, codebook specification, and staged implementation roadmap.
- [`scripts/check_int8_wmma.py`](scripts/check_int8_wmma.py) — Disassembly gate checking `v_wmma_i32_16x16x16_iu8` emission and zero VGPR scratch spills on `gfx1201`.
- [`HANDOVER.md`](HANDOVER.md) — Current project status, open PRs, and next steps.
- [`jraw95/exllamav3`](https://github.com/jraw95/exllamav3) — ExLlamaV3 fork containing the FitQ 2.0 decoder, `gfx1201` Int8 WMMA kernels, and Stage E DFlash2 verify stack ([PR #5](https://github.com/jraw95/exllamav3/pull/5)).

## FAQ

<details>
<summary><strong>Does this work on other AMD RDNA4 GPUs (RX 9070 / RX 9070 XT / R9700)?</strong></summary>

Yes. All kernels target `gfx1201` (RDNA4 Wave32) using native `v_wmma_i32_16x16x16_iu8` and `v_wmma_f32_16x16x16_f16` instructions. Models that fit within 16 GB VRAM (such as smaller FitQ 2.0 checkpoints or lower-bitrate Qwen4 quants like `3bpw`/`1.5bpw`) can run on 16 GB RDNA4 cards; `Qwen4-35B-A3B-FITQ2-4bpw` + `DFlash2` requires `19.48 GiB` VRAM (fitting comfortably on the 32 GB R9700 with `10.0 GiB` free).
</details>

<details>
<summary><strong>How accurate is strict Int8 WMMA compared to exact FP16 FitQ 2.0 dequantization?</strong></summary>

High-bitrate layers (`fq5`, `fq5p5`, `fq6`, `plain8`) use split-byte 16-bit activations (signed high byte + unsigned low byte through Int8 WMMA), achieving `-91.94 dB` median error against FP64 at the kernel level. End-to-end on `Qwen4-35B-A3B-FITQ2-4bpw`, 8-token DFlash2 verify achieves **`0.00014` median KL** (`0.00063` mean, `0.00608` max) and **`100.00%` top-1 agreement** against the exact FP16 (`A16`) reference.
</details>

<details>
<summary><strong>Why is <code>EXL3_EXPANDABLE_SEGMENTS=0</code> required?</strong></summary>

On Linux 7.0 kernels with ROCm HIP VMM, PyTorch's `expandable_segments:True` triggers an illegal instruction crash on `gfx1201`. Setting `EXL3_EXPANDABLE_SEGMENTS=0` disables VMM expandable segments and keeps execution completely stable.
</details>
