# Qwen4-35B-A3B on AMD RDNA 3 & RDNA 3.5 (Windows + Linux)

> **Attribution & Scope (Read First)**
> Almost all of the underlying inference engine and kernel code here is **upstream community work**. This repository documents **our Windows ports, loader glue, small targeted kernel patches, and verified A/B benchmarks** across **three Qwen4-35B-A3B engines** on AMD RDNA 3 (`gfx1100`) and RDNA 3.5 (`gfx1151`):
>
> | Engine | Upstream Base (Credits) | Our Actual Contribution |
> | :--- | :--- | :--- |
> | **1. Carnelian `q4_lite` + DFlash2 Q8 (HIP)** | **~99.98%** [Strata](https://github.com/Niko1221/Strata) (`Niko1221`) + [Carnelian](https://github.com/android-imdad/Carnelian) (`android-imdad`) — **808,819 lines** in `engine/src/` | **`+149 / -13` lines** in 2 loader files (**0 lines of GPU kernel code**): Windows build fix, shard-2 fallback, fused `.attn_qkv_gate.weight` split & MTP `blk.40` skip for `GSQ-RCO-IQ3_S`, zero-download [GGUF→DF2P converter](carnelian-hip/qwen4_dflash2_gguf_to_df2p.py) (`249` lines), and Windows WDDM A/B flag tuning. |
> | **2. `qwen4-vk` (Rust + Vulkan)** | **~99.5%** [AMD-XTX-Qwen4-Engine](https://github.com/Maggus407/AMD-XTX-Qwen4-Engine) (`Maggus407`) + [7900-xtx](https://github.com/jarojarojaro-jaro/7900-xtx) (`jarojarojaro-jaro`) — ~74,800 lines | Windows AMDVLK FMA prefill shader (`kernels/gemm_f16_fma.comp`), 136 MiB PLE row cache + Win32 prefetch, per-GPU Wave/RPG tuning, plus Round 2 GLSL overlap patch (`mvr_iq_2048_gu.glsl`, **`+10 / -9` lines**). |
> | **3. `qwen4-amd` (HIP WP5)** | Project Maya / Strata HIP base engine | **`+318 / -3` lines of original HIP kernels**: `native_q6_k_rpt2_kernel` (`native_mmvq.cu`, `+72/-1`), `native_down_iq3s_wp5_nb2_kernel` + `native_gu_iq3s_wp5_kernel` (`iq_kernels.cu`, `+246/-2`). |
>
> Quantizations & models: **ISTA-DASLab** (`GSQ-RCO-IQ3_S` + MTP), **Unsloth** (PLE / GGUF packaging), **RadixArk** (`Qwen4-35B-A3B-Dflash2`), **Qwen**.

---

## Best Verified Numbers (`Qwen4-35B-A3B-GSQ-RCO-IQ3_S`, Windows 11, RX 7900 XT `gfx1100` & Strix Halo 8060S `gfx1151`)

| Engine / Kernel Version | GPU | Mode / Workload | Decode | Prefill | Parity / Verification |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **1. Carnelian `q4_lite` + DFlash2 Q8** *(10,240/10,240 experts in VRAM)* | **RX 7900 XT** (`gfx1100`, 20 GB) | `code` (256 tok, `--spec 6`, `STRATA_VERIFY_ASYNC_LAUNCH=0`) | **`354.74 tok/s`** | — | **`64/64` exact** |
| **1. Carnelian `q4_lite` + DFlash2 Q8** | **RX 7900 XT** (`gfx1100`, 20 GB) | `fact` (256 tok, `--spec 6`, sync / `conf 0.40 + lc 3`) | **`193.71`** / **`208.96 tok/s`** | — | `64/64` exact (`26/64` tie w/ `conf 0.40`) |
| **1. Carnelian `q4_lite` + DFlash2 Q8** | **RX 7900 XT** (`gfx1100`, 20 GB) | `story` (256 tok, `--spec 8`, `conf 0.35 + suffix 3`) | **`152.55 tok/s`** | — | Greedy tie-break (`22/64`) |
| **1. Carnelian `q4_lite` + `MTP4`** | **RX 7900 XT** (`gfx1100`, 20 GB) | `code` / `fact` / `story` (256 tok, no suffix) | `260.81` / `189.31` / `138.75 tok/s` | **`2,438.0 tok/s`** *(4K cold, `GDN_CHUNKED=1`)* | **`64/64` exact** (`code`, `fact`) |
| **1. Carnelian `q4_lite` + DFlash2 Q8** | **Strix Halo 8060S** (`gfx1151`, 43.7 GB UMA) | `code` (256 tok, `--spec 6`, `HC_Q8=1`, `ASYNC=0`) | **`159.01 tok/s`** *(vs `55.9–59.3` prev `maya.exe`)* | `41.16 tok/s` *(25 tok)* | **`64/64` exact** |
| **1. Carnelian `q4_lite` + DFlash2 Q8** | **Strix Halo 8060S** (`gfx1151`, 43.7 GB UMA) | `fact` (256 tok, `--spec 6`, `HC_Q8=1`, `ASYNC=0`) | **`95.63 tok/s`** *(beats `94.5` plain BW ceiling!)* | `42.90 tok/s` *(27 tok)* | **`64/64` exact** |
| **1. Carnelian `q4_lite` + `MTP4`** | **Strix Halo 8060S** (`gfx1151`, 43.7 GB UMA) | `code` / `fact` (256 tok, `HC_Q8=1`, no suffix) | `111.83` / `82.70 tok/s` | `33.79` / `36.83 tok/s` | **`64/64` exact** |
| **2. `qwen4-vk` (Rust + Vulkan)** | **RX 7900 XT** (`gfx1100`, 20 GB) | Plain / `--spec 2` (`g1` + `RPG_2048=16` + `HC_DOWN_RPG=5`) | **`159.4`** / **`216.3–218.8 tok/s`** *(short burst pk 228)* | **`2,642.0 tok/s`** *(192K ctx, `q8` KV)* | Bit-exact (`6036060e1f702bbb`) |
| **2. `qwen4-vk` (Rust + Vulkan)** | **Strix Halo 8060S** (`gfx1151`, 40 CUs) | `128K` ctx (`q8` KV, Wave64, `RPG=16/64`) | **`92.8 tok/s`** | **`836.4 tok/s`** | — |
| **3. `qwen4-amd` (HIP WP5)** | **RX 7900 XT** (`gfx1100`, 20 GB) | `--spec 2`, `p=512`, `n=128` (`Q6K_RPT2` + `IQ3S_WP5`) | **`112.9 med / 115.6 pk tok/s`** *(vs `107.7` off)* | — | **`187/192 (97.40%)`** teacher gate |

*(Also measured real-world long HTML5 Canvas codegen on RX 7900 XT `Carnelian q4_lite + DFlash2 Q8`: **`279.11 tok/s`** across `6,144` non-looping tokens at `1,714.91 tok/s` prefill, `spec=6, conf=0, suffix=0`. On Windows 11, RX 7900 XT leaves `3.2 GiB` free VRAM at `8K` ctx; Strix Halo 8060S has `43.72 GB` free UMA and ran `8/8` tests with **`64/64` exact parity**.)*

---

## 1. Carnelian `q4_lite` + DFlash2 Q8 on Windows (Fastest Path)

Files added in [`carnelian-hip/`](carnelian-hip/):
- [`carnelian-windows-q4lite-iq3s.patch`](carnelian-hip/carnelian-windows-q4lite-iq3s.patch) — `+149 / -13` lines across:
  - `engine/src/program/generate.cpp`: unconditional `fused_gr.hpp` include on Windows HIP + shard-2 fallback to `--ple-gguf` when split filenames differ.
  - `engine/src/core/native_dense.cpp`: split fused `.attn_qkv_gate.weight` (30 GDN layers) into `.attn_qkv.weight` + `.attn_gate.weight` and skip MTP block `blk.40.*` so Project Maya's `GSQ-RCO-IQ3_S` pack loads cleanly.
- [`qwen4_dflash2_gguf_to_df2p.py`](carnelian-hip/qwen4_dflash2_gguf_to_df2p.py) — converts an existing `dflash-Qwen4-35B-A3B-Q8_0.gguf` directly into Carnelian's `DF2P` pack (`81` tensors, `356.6 MB`, `Q8_0` matrices copied byte-for-byte + `Q4_0` selector codebooks, `taps=[19,23,27,31,35]`, `tap=block-input`) with **zero downloads**.

### Build (Windows HIP, `gfx1100` RX 7900 XT & `gfx1151` Strix Halo 8060S)
```powershell
# Ensure Windows Kits mt.exe is on PATH for lld-link manifest embedding
# Use -DCMAKE_HIP_ARCHITECTURES=gfx1100 (RX 7900 XT), gfx1151 (Strix Halo 8060S), or "gfx1100;gfx1151"
cmake -S carnelian-ref/engine -B carnelian-build-q4lite -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_HALO_Q4_BUILD=ON `
  -DCMAKE_HIP_ARCHITECTURES="gfx1100;gfx1151"
cmake --build carnelian-build-q4lite --target strata -j 8
```

### Verified Windows WDDM Findings (Do NOT Blindly Copy Linux ROCm Flags!)
| Flag | RX 7900 XT (`gfx1100`) | Strix Halo 8060S (`gfx1151`) | Verdict |
| :--- | :--- | :--- | :---: |
| `STRATA_HC_Q8=1` *(auto-on)* | `code`: `327.37 → 352.06` (**`+7.5%`**), `fact`: `182.20 → 191.29` (**`+5.0%`**) | `code`: `146.00 → 159.01` (**`+8.9%`**), `fact`: `83.76 → 95.63` (**`+14.2%`**) | **Keep ON** *(bigger win on LPDDR5X!)* |
| `STRATA_VERIFY_ASYNC_LAUNCH=0` | `code`: `351.52 → 354.74` (**`+0.9%`**), `fact`: `190.58 → 193.71` (**`+1.6%`**) | `64/64` exact (`spec=6` wins over `spec=8 + suffix=3`) | **Set `0` on Windows** |
| `STRATA_GDN_CHUNKED=1` | `4K` cold prefill: `2,380.7 → 2,438.0 tok/s` (**`+2.4%`**), TTFT `-53.4 ms` | — | **Opt-in ON** |
| `STRATA_SH_STREAM=1` *(Linux default)* | `code`: `350.0 → 212.65 tok/s` (**`-39%`**, `T6: 12.95 → 21.41 ms`) | — | **Leave OFF on WDDM** |
| `STRATA_SIDE_MIXER=2` *(Linux default)* | `code`: `350.0 → 178.72 tok/s` (**`-49%`**, `T6: 12.95 → 25.74 ms`) | — | **Leave OFF on WDDM** |
| Both `SH_STREAM=1` + `SIDE_MIXER=2` | `code`: `350.0 → 140.91 tok/s` (**`-60%`**, `T6: 12.95 → 33.86 ms`) | — | **Leave OFF on WDDM** |

Helper scripts: [`carnelian-hip/run-carnelian-7900xt.ps1`](carnelian-hip/run-carnelian-7900xt.ps1) and [`carnelian-hip/run-carnelian-8060s.ps1`](carnelian-hip/run-carnelian-8060s.ps1).

*(Also pass `--mtp-draft-vocab carnelian-ref/terminal/data/draft_vocab_en.bin` with `--draft dflash2 --draft-fallback none` if your `mtp/` directory does not contain `draft_vocab.bin`.)*

---

## 2. `qwen4-vk` — Rust + Vulkan (`AMD_ENGINE_NO_WMMA=1` on Windows AMDVLK)

Files in this repo:
- `kernels/gemm_f16_fma.comp` — barrier-free 4×4 `uvec2` FP32 FMA prefill GEMM avoiding the Windows AMDVLK `GL_KHR_cooperative_matrix` crash path.
- `patches/qwen4-vk-windows-rdna3.patch` — 136 MiB direct-mapped in-RAM PLE row cache + Win32 `PrefetchVirtualMemory`, GGUF/mmap/exec fixes.
- [`patches/qwen4-vk-g1-overlap.patch`](patches/qwen4-vk-g1-overlap.patch) — Round 2 **`+10 / -9` line** bit-exact patch to `kernels/inc/mvr_iq_2048_gu.glsl` issuing gate + up `IqRaw` loads together before `iq_eval_sub32(rg)` (`plain 158.1 → 159.4 tok/s`, GPU `5.752 → 5.724 ms`; with `MVR_IQ_RPG_2048=16`: `214.3 → 216.3 tok/s`, `tw 8664.9 → 8549.9 us`, exact `tok_hash = 6036060e1f702bbb`).
- Rejected Round 2 experiments (regressed because `qwen4-vk` decode is memory-latency bound, not ALU-bound): `dotPacked4x8EXT`/`dp4a` in `hc_down_q8_0.comp` and `mvr_iq_512_fast.glsl`, and 2-row MLP in `mvd_q5_k.comp` (VGPR spill at `NCOL=2..4`).

### Launch Settings
```powershell
# Windows — RX 7900 XT (20 GB, 192K ctx)
$env:AMD_ENGINE_NO_WMMA = "1"
$env:AMD_ENGINE_PLE_CACHE = "1"
$env:PF_MAX_TOK = "2048"
$env:MV_WAVE4 = "32"
$env:HC_DOWN_RPG = "5"
$env:MVR_IQ_RPG_2048 = "16"   # with qwen4-vk-g1-overlap.patch (use 8 without)
$env:MVR_IQ_RPG_512 = "32"
.\amd-engine-server.exe --model Qwen4-35B-A3B-GSQ-RCO-IQ3_S.gguf --ple Qwen4-35B-A3B-PLE.gguf --mtp Qwen4-35B-A3B-MTP.gguf --ctx 196608 --kv-type q8 --spec 2 --port 8790

# Windows — Strix Halo Radeon 8060S (40 CUs, 128K ctx)
$env:AMD_ENGINE_NO_WMMA = "1"
$env:AMD_ENGINE_PLE_CACHE = "1"
$env:PF_MAX_TOK = "1024"
$env:MV_WAVE4 = "64"
$env:MVR_IQ_RPG_2048 = "16"
$env:MVR_IQ_RPG_512 = "64"
.\amd-engine-server.exe --model Qwen4-35B-A3B-GSQ-RCO-IQ3_S.gguf --ple Qwen4-35B-A3B-PLE.gguf --mtp Qwen4-35B-A3B-MTP.gguf --ctx 131072 --kv-type q8 --spec 3 --margins 0.5,1,2 --port 8792
```

---

## 3. `qwen4-amd` — Original HIP Kernel Patch (`WP5`, `+318 / -3` lines)

Patch in [`qwen4-amd-hip/qwen4-amd-wp5-kernels.patch`](qwen4-amd-hip/qwen4-amd-wp5-kernels.patch):
- `src/kernels/cuda/native_mmvq.cu` (`+72 / -1`): `native_q6_k_rpt2_kernel` — 1 warp/row, 2 rows/warp, zero LDS/barriers, shared `Q8_1` reads, auto-enabled on `>=32` WGPs & `n_in/n_out >= 1024` (rollback: `MAYA_Q6K_RPT2=0`).
- `src/kernels/cuda/iq_kernels.cu` (`+246 / -2`): `native_down_iq3s_wp5_nb2_kernel` (16 lanes/row for `nb=2` eliminating 50% idle lanes, `RPT=2` = 32 rows/block) + `native_gu_iq3s_wp5_kernel` (2 rows/warp, shared `Q8_1` reads; rollback: `MAYA_IQ3S_WP5=0`).
- Verified same-binary A/B on RX 7900 XT (`--spec 2`, `p=512`, `n=128`): `OFF 107.7 tok/s (15.75 ms/rnd)` → **`BOTH ON 112.9 med / 115.6 pk (15.54 ms/rnd)`**; parity **`187/192 (97.40%)`**.

---

## Full Credits
- **Niko1221** ([Strata](https://github.com/Niko1221/Strata)) — core Strata C++/HIP/DFlash2 engine and architecture.
- **android-imdad** ([Carnelian](https://github.com/android-imdad/Carnelian)) — RX 7900 XTX (`gfx1100`) Wave32, WMMA, IQ/Q6_K, `HC_Q8`, `GDN_CHUNKED`, and DFlash2 optimizations.
- **Maggus407** ([AMD-XTX-Qwen4-Engine](https://github.com/Maggus407/AMD-XTX-Qwen4-Engine)) — Rust + Vulkan Qwen4-35B-A3B engine base.
- **jarojarojaro-jaro** ([7900-xtx](https://github.com/jarojarojaro-jaro/7900-xtx)) — RDNA 3 Vulkan optimization series.
- **ISTA-DASLab** (`GSQ-RCO-IQ3_S` quant + MTP), **Unsloth** (PLE/GGUF packaging), **RadixArk** (`Qwen4-35B-A3B-Dflash2`), **Qwen** (base model).
