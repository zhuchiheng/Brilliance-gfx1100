# RX 7900 XTX (`gfx1100`) Tuning Kit & Field Guide for Qwen4-35B-A3B

[中文完整版 (README_CN.md)](./README_CN.md)

A practical, reproducible tuning kit, troubleshooting playbook, and same-methodology benchmark suite for running **`Qwen4-35B-A3B`** on **AMD Radeon RX 7900 XTX (24 GiB, `gfx1100`)** across:
- **Linux (ROCm 7.1, single RX 7900 XTX over OCuLink eGPU)** using Strata (`v0.2.33` & `r13rpw2`),
- **Windows 11 (No-P2P dual RX 7900 XTX 48 GiB)** using Strata `r13rpw2`,
- Benchmarked side-by-side under the exact same script against **Windows 11 single RTX 5060 Ti 16 GiB (Basalt `v0.10.0`, `NVFP4`)**.

---

## Key Takeaways

1. **Always audit your full PCIe chain (`Root Port -> Switch -> GPU`) before tuning kernels.**
   An OCuLink eGPU can report `16.0 GT/s x16` on the GPU endpoint while the upstream root port silently downgrades to **`PCIe 1.0 x4 (2.5 GT/s)`** (`0.9 GB/s` H2D). Fixing the physical link (cleaning oxidized PCIe gold fingers + cold power sequence + `iommu=pt`) lifted Strata's `PCIe probe` from **`0.9 GB/s` to `7.1 GB/s` (7.9×)**, boosting 4K/16K Prefill by **+539% / +564%** (`455 → 3,019 tok/s`) and Decode by **+15%–34%** before changing a single line of engine code.
2. **Applying the `r13rpw2` patches on Linux ROCm 7.1 (`gfx1100`) adds another +21%–25% Decode and fixes `v0.2.33`'s `--kv-grow` arithmetic regression.**
   - `R13_A_safe` (`reserve=1500`, `PF auto:32768`, `S4/P50`, no `--kv-grow`): **Conv `154.60` / Struct `174.90` / Prose `150.70` tok/s (Pred)**, PF 4K `2,860` / 16K `3,177 tok/s`, **5/5 Arith + 6/6 NIAH (8K & 16K) + JSON `tool_calls` ALL PASS**, `1,292 MiB` free VRAM.
   - `R13_B_fast` (`--kv-grow`, `reserve=512`, `PF auto:32768`, `S5/P45`): **Conv `155.55` / Struct `183.85` / Prose `150.15` tok/s (Pred)**, Hit **`99.5%`**, **5/5 Arith PASS**, zero OOM.
3. **Accurate attribution of the remaining gap vs. RTX 5060 Ti 16G (Basalt NVFP4):**
   The RTX 5060 Ti 16G does **not** fit Qwen4 entirely in VRAM—its `Qwen4-35B-A3B-NVFP4.basalt` file is **`32.02 GiB`** on disk (`40.5 GiB` total loaded), holding only **`63.1%`** of routed experts in VRAM (`97.1%–98.5%` cache hit rate). The real performance differences come from three distinct layers:
   - **Recoverable physical / OS layer**: OCuLink Gen1 x4 link downgrade (`0.9 → 7.1 GB/s`), `iommu=pt`, and Windows WDDM VRAM eviction discipline (reserve `~4,500 MiB` on display GPU / `~3,072 MiB` on headless GPU when running without `--kv-grow`).
   - **Tunable software / engine layer**: The `r13rpw2` patches (`STRATA_GR_DOWN_RPW=2`, `STRATA_COMMIT_ASYNC_MGPU=1`, `STRATA_RDNA_Q6K=1`, `STRATA_MTP_QFUSE=1`, `STRATA_VERIFY_COHERENT=1`) and Linux fused decode kernels (see also [`nicejunjie/Strata-rdna3`](https://github.com/nicejunjie/Strata-rdna3) for RDNA3 kernel exploration—note that our microbenchmarks confirmed `gfx1100` single-op GEMV already reaches 93.6%–98.4% of peak VRAM bandwidth).
   - **Hard hardware boundaries**: RDNA3 lacks native FP4/FP8 Tensor Cores, creating a ~3× Prefill compute gap vs. Blackwell (`3,177` vs. `9,705 tok/s` at 16K). Because single-op RDNA3 Decode GEMV bandwidth is already saturated (`93.6%–98.4%` of 960 GB/s), **do not spend effort rewriting RDNA3 GEMV bandwidth kernels**; focus on link health, launch overhead, MTP acceptance, and lower-bit quantization.

---

## Same-Methodology Benchmark Summary

Measured with [`benchmarks/bench_qwen4_matrix.py`](./benchmarks/bench_qwen4_matrix.py) (`temperature=0`, 1 warmup + 2 measured runs, 256K `int8` KV unless noted). See [`benchmarks/results_summary.md`](./benchmarks/results_summary.md) for full details.

| Configuration | Link / Engine | Conv (Pred / Wall) | Struct (Pred / Wall) | Prose (Pred / Wall) | PF 4K | PF 16K | Hit% | Gates |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Gen1_A_base` (1× 7900 XTX Linux) | Gen1 x4 (`0.9 GB/s`), `v0.2.33` | 107.55 / 100.49 | 107.15 / 102.76 | 107.75 / 103.56 | 365.1 | 454.6 | 97.4% | NIAH 6/6 PASS |
| `G4_A_base` (1× 7900 XTX Linux) | Gen4 x4 (`7.1 GB/s`), `v0.2.33` | 125.85 / 123.42 | 140.45 / 137.72 | 124.00 / 122.22 | 2,331.9 | 3,018.7 | 98.5% | Arith 5/5 PASS |
| `G4_B1E2_champ` (1× 7900 XTX Linux) | Gen4 x4 (`7.1 GB/s`), `v0.2.33` | 137.10 / 134.91 | 138.75 / 136.31 | 120.30 / 118.62 | 2,893.7 | 3,185.9 | 99.6% | NIAH 6/6 & Tool PASS; **Arith 4/5 ❌** |
| `G4_B1E2_S6_P40` (1× 7900 XTX Linux) | Gen4 x4 (`7.1 GB/s`), `v0.2.33` | 118.80 / 117.17 | 152.75 / 149.98 | 122.95 / 121.17 | 2,905.6 | ⚠️ 16K OOM | 99.3% | Arith 4/5 ❌ / OOM restart |
| **`R13_A_safe` (1× 7900 XTX Linux)** 🏆 | **Gen4 x4 (`7.1 GB/s`), `r13rpw2`** | **154.60 / 152.10** | **174.90 / 171.75** | **150.70 / 148.30** | **2,859.6** | **3,177.1** | 97.5% | **Arith 5/5 + NIAH 6/6 + Tool ALL PASS ✅** |
| **`R13_B_fast` (1× 7900 XTX Linux)** 🚀 | **Gen4 x4 (`7.1 GB/s`), `r13rpw2`** | **155.55 / 152.68** | **183.85 / 180.29** | **150.15 / 147.81** | **2,882.1** | **3,173.8** | **99.5%** | **Arith 5/5 PASS ✅** (Zero OOM) |
| **Dual 7900 XTX 48G (Win11 No-P2P)** | Strata `r13rpw2`, `UD-IQ4_XS` 1M | 166.8–184.1 (MED) | 224.3–252.2 (CODE5) | — | — | 4,636–5,243 (26K–53K) | — | Production verified |
| **Single RTX 5060 Ti 16G (Win11)** | Basalt `v0.10.0`, `NVFP4` (`32.02 GiB`) | **179.00** | **256.35** | **177.15** | **7,660.6** | **9,705.3** | 97.1%–98.5% | NIAH 6/6 PASS (63.1% experts in VRAM) |

### Honest Failure-Mode & Red-Line Notes
- **ROCm 7.1 Safety Red Lines (`gfx1100`)**: Keep `STRATA_GR_RDNA=0`, `ROCR_VISIBLE_DEVICES=0`, `--mtp-hnorm stream --mtp-q4 all`, do **NOT** set `HSA_OVERRIDE_GFX_VERSION`, and explicitly set Windows Wave-2 flags (`STRATA_PF_FUSED`, `STRATA_PF_F16`, `STRATA_PF_DM16`, `STRATA_PF_P1A`, `STRATA_PF_P1A_L2`, `STRATA_HIP_FAST_DEC`) to `0`.
- **Never run `setpci` live Link Retrain while `amdgpu` is loaded** on a PCIe-switch eGPU dock—it can trigger PCIe Surprise Down and kernel panic. Always power off host + dock, reseat/clean contacts, power on dock first (wait 3–5s), then boot host.
- **Known `v0.2.33` `--kv-grow` & `--spec 6` limits**: Upstream `v0.2.33` hit `4/5` on our deterministic arithmetic gate (`enable_thinking=False`) whenever `--kv-grow --vram-reserve-mib 512` was enabled, and combining `--spec 6` with `reserve=512` left only `292 MiB` free VRAM and OOM-restarted during 16K prefill. `r13rpw2` resolved the arithmetic regression (`R13_B_fast` passed `5/5` with `--spec 5`), while `R13_A_safe` (`reserve=1500`, no `--kv-grow`) provides maximum headroom (`1,292 MiB` free) and 100% gate closure.

---

## Repository Structure

- [`diagnostics/check_oculink_pcie.sh`](./diagnostics/check_oculink_pcie.sh) — Read-only full PCIe chain (`Root Port -> Switch -> GPU`), AER, `iommu=pt`, and HugePages audit script.
- [`configs/linux-single-7900xtx/`](./configs/linux-single-7900xtx/) — Sanitized configs for `G4_A_base` (`v0.2.33`), `R13_A_safe` (all-gates champion), and `R13_B_fast` (peak speed).
- [`configs/windows-dual-7900xtx/`](./configs/windows-dual-7900xtx/) — Sanitized No-P2P dual-7900 XTX `UD-IQ4_XS` 1M champion & `UD-Q4_K_M` 1M configs.
- [`patches/windows-r13rpw2/`](./patches/windows-r13rpw2/) — Parameterized `patch_r6_commit.py`, `patch_r13_rpw.py`, `patch_r9_gu.py` + build guide.
- [`benchmarks/bench_qwen4_matrix.py`](./benchmarks/bench_qwen4_matrix.py) — Stdlib-only unified benchmark + 8K/16K NIAH + 5Q arithmetic + JSON `tool_calls` gate runner.
- [`benchmarks/results_summary.md`](./benchmarks/results_summary.md) — Full raw-log-verified results tables.

---

## Credits & Upstream Ecosystem
- **Strata Engine**: [`Niko1221/Strata`](https://github.com/Niko1221/Strata)
- **RDNA3 Community Exploration**: [`nicejunjie/Strata-rdna3`](https://github.com/nicejunjie/Strata-rdna3)
- **Basalt Engine (RTX 5060 Ti NVFP4 reference baseline)**: [`jesdga95/basalt`](https://github.com/jesdga95/basalt)

## License
MIT License — see [`LICENSE`](./LICENSE).
