# Radiance 2.5.0 — Dual AMD R9700 (gfx1201) Qwen4-35B-A3B Fork

A performance-tuned fork of [Radiance 2.5.0](https://codeberg.org/StillDeadcode/radiance) (Apache-2.0) built to push **Qwen/Qwen4-35B-A3B** up to its full native **1M (`1,048,576`) context window** on **dual AMD Radeon AI PRO R9700 (`gfx1201`, 64 GB VRAM, TP=2, PCIe 5.0 P2P) + 96 GB DDR5** — combining our verified 0ULP RDNA 4 kernels, 64-chunk 2-stage 1M QSA top-k tree, `gemm_i8a8_gated`, adaptive DFlash2 block sizing, and cherry-picked runtime/drafting/HC optimizations from [`Code000-211/RadianceDARTree`](https://github.com/Code000-211/RadianceDARTree).

A **single compiled binary** supports instant CLI switching (zero recompile) between:

- **`./run.sh --0ulp`** *(aliases `--strict-0ulp`, `--lossless`)* — **Strict bit-exact `0.000e+00 ULP` lossless mode**: zero register spills across all active hot kernels (`priv=0, spv=0`), `hc_read` `ta=16`, 64-chunk 2-stage 1M QSA selection tree, fused `gemm_i8a8_gated` (`vgpr=99, priv=0`), bit-exact `piece_rows=2048`-aligned `FlashOverlap`, single-pass LDS coded AllReduce, lock-free `avx_ngram`, and chained `spechub`. Sustains **`14.8K tok/s`** exact prefill, **`275–283 tok/s`** short decode (**`231 tok/s` @ `35K`**, **`179 tok/s` @ `256K`**, **`168.9 tok/s` @ `512K`**, **`128.6 tok/s` @ `1M`** — `+46%` vs 2.4.1!), and **`1,227.8 agg gen tok/s`** (`7,317 total tok/s`) @ `C=64` — verified at literal **`0.000e+00`** max logprob diff (`mismatches=[]`) against stock Radiance 2.5.0.
- **`./run.sh --fast`** *(default, alias `--vllm-mode`)* — **Production fast mode** (`tp-wire: wht6 >= 384 KB`, lossless BF16 KV cache, FP32 GDN state, lossless BF16 HC mixing): **`15.6K tok/s`** peak prefill (`15.4K` @ `18K`, `13.6K` @ `128K`, **`7.0K` @ `1M`**), **`272 tok/s`** peak decode, **`143.7 tok/s` (`6.96 ms/tok`) @ `1M` context**, and **`1,268.0 agg gen tok/s`** (`7,567 total tok/s`, **`C=32 p95 TTFT = 1.29s`**, `-62%` vs baseline) — `9/10` KL prompts at literal `0.0000` KL and `0` eval regressions (`24/25 = ref`).
- **`./run.sh --dflash2`** — **Peak single-stream chat & 1M verified recall** via native Radiance 2.5.0 `RadixArk/Qwen4-35B-A3B-Dflash2` + adaptive block sizing (`RAD_DF2_SHORT_CTX=8192`) + `qkv_norm_rope_kv_store` @ `head_dim=128` + `gated_had_quant_i8g` + `--draft-coupling` & adaptive verify depth: **`319 tok/s`** short decode (**`359.8 tok/s`** peak), **`306.4 tok/s`** Math & Logic, **`290.1 tok/s`** Structured JSON, **`274.0 tok/s`** Python Code, **`114.4 tok/s` @ `1M` context** (`+94%` vs 2.4.1!), **`1,023.4 agg gen tok/s` @ `C=128`**, **`2.0 GiB` free VRAM/card** at 1M context, and **`5/5` (`100%`) Needle-in-a-Haystack recall from `5K` to `1,019,171` tokens**.
- **Opt-in Turbo Flag (`RADIANCE_HC_QUANT_E4M3=1`):** Load-time BF16 → FP8 E4M3 quantization of the 80 HyperConn mixing matrices (`-320 MiB VRAM/GPU`, unlocks RDNA 4 WMMA Form G + Kernel B3): pushes `--dflash2` to **`359.6 tok/s` median / `381.2 tok/s` peak** (`Dec4K 155.6`, `2.26–2.40 GiB` free VRAM/card at 1M) and MTP-3 short decode to **`319.2 tok/s`** (`+12.9%`, `0` eval regressions, `mean_kl=0.0114`; kept opt-in `0` by default to preserve lossless BF16 HC).

> Upstream Radiance documentation is preserved verbatim in [RADIANCE_UPSTREAM.md](RADIANCE_UPSTREAM.md).

---

## Headline Comparison (Radiance 2.5.0 · Dual R9700 · `1385 MHz` MCLK · 1M Config · Zero Prefix Cache)

| Metric | Stock Baseline | No-Spec *(0ULP)* | `./run.sh --0ulp` *(Strict 0ULP)* | `./run.sh --fast` *(WHT6 >= 384KB)* | `./run.sh --dflash2` *(DFlash2)* |
|---|---:|---:|---:|---:|---:|
| **Decode Short (TG)** | 157.8 tok/s | 172.1 tok/s | 274.7 tok/s *(peak 285)* | 273.6 tok/s *(peak 282)* | **318.8 tok/s** *(peak **359.8**, **381.2** w/ `HC_E4M3`)* |
| **5-Domain Decode Mean** | — | 170.3 tok/s | 251.5 tok/s *(1.48×)* | **256.7 tok/s** *(JSON: **281**)* | 256.0 tok/s *(Math: **306**, JSON: **290**, Code: **274**)* |
| **Decode @ 128K Context** | — | 143.9 tok/s | 188.6 tok/s | **199.2 tok/s** | 154.1 tok/s |
| **Decode @ 256K Context** | — | 132.7 tok/s | 178.9 tok/s | **182.7 tok/s** | 142.5 tok/s |
| **Decode @ 512K Context** | — | 125.0 tok/s | **168.9 tok/s** | 167.1 tok/s | 138.1 tok/s |
| **Decode @ 1M Context (`1,039,862` tok)** | — | **107.1 tok/s** *(+31% vs 2.4.1)* | **128.6 tok/s** *(+46% vs 2.4.1)* | **143.7 tok/s** *(6.96 ms/tok)* | **114.4 tok/s** *(+94% vs 2.4.1)* |
| **Prefill 8.8K / 18K (TTFT)** | 13.0K (1.45s) | 15.0K / 14.9K | 14.8K / 14.8K | **15.6K (0.56s) / 15.4K (1.15s)** | **15.6K (0.57s) / 15.4K (1.15s)** |
| **Prefill 128K / 256K** | — | 13.3K / 11.9K | 13.1K / 11.8K | 13.6K / 12.1K | **13.6K (9.6s) / 12.2K (21.6s)** |
| **Prefill 512K / 1M (TTFT)** | — | 9.7K / 6.9K | 9.6K / 6.9K | 9.8K / 7.0K | **9.9K (53.3s) / 7.1K (146.9s)** |
| **C=16 Aggregate Gen** | 777.2 tok/s | 794.8 tok/s | 967.1 tok/s *(78 tok/s/u)* | **999.5 tok/s** *(80 tok/s/u)* | 792.3 tok/s *(60 tok/s/u)* |
| **C=32 Aggregate Gen** | 777.5 tok/s | 1,025.6 tok/s | 1,198.1 tok/s *(52 tok/s/u)* | **1,259.4 tok/s** *(53 tok/s/u, p95 1.29s)* | 946.9 tok/s *(38 tok/s/u, p95 1.28s)* |
| **C=64 Aggregate Gen** | 790.5 tok/s | 1,038.7 tok/s | 1,227.8 tok/s *(44 tok/s/u)* | **1,268.0 tok/s** *(45 tok/s/u)* | 995.2 tok/s *(36 tok/s/u)* |
| **C=128 Aggregate Gen / Total** | 802.7 / 4,768 | 1,039.5 / 6,205 | 1,212.0 / 7,235 | **1,263.9 / 7,555** *(C=64: **7,567**)* | 1,023.4 / 6,109 |
| **Oracle / Precision / 1M Recall** | Ref (`0ULP`) | **`0.000e+00 ULP`** | **`0.000e+00 ULP`** (`mismatches=[]`) | `9/10` prompts `0.0000` KL, `0` eval regressions | **`5/5` (`100%`) 5K–1,019K needle recall** |

*(Concurrency figures measured on the 1M-context multi-agent server config with `max-num-seqs: 32`, `kv-resident: 524288`, `kv-host-tokens: 2097152`.)*

---

## Hardware Setup (Reference Benchmarks)

- **GPUs:** 2× AMD Radeon AI PRO R9700 32 GB (64 GB total VRAM, RDNA 4 / `gfx1201`, PCIe 5.0 x8/x8 P2P)
- **CPU:** AMD Ryzen 9 9950X (16-Core / 32-Thread)
- **Motherboard:** ASRock X870 Taichi Creator
- **RAM:** 96 GB (2×48 GB) Corsair Vengeance DDR5-4800 *(hosts 19.07 GiB n-gram + 40 GiB 2M-token BF16 KV mirror)*
- **OS / Stack:** Ubuntu 24.04.5 LTS, Linux 7.0.0, ROCm 7.2.4, **Radiance 2.5.0** (TP=2)

---

## Benchmarks & Publication Figures (Zero Prefix Cache)

### 1. Full 1M Context-Length Scaling (`0.6K -> 1,039,862` Tokens, 12 Doubling Steps)
Measured on the full **1M multi-agent configuration** (`max-model-len: 1048576`, `max-num-seqs: 32`, `kv-resident: 524288` hot in VRAM ring + `kv-host-tokens: 2097152` mirrored in DDR5 RAM, 100% resident experts in VRAM):
- **Prefill:** Peaks at **`15,627 tok/s`** (`0.56s` @ `8.8K`, `15,374` @ `18K`), holding **`13,611 tok/s`** @ `128K` (`9.60s`), **`12,172 tok/s`** @ `256K` (`21.6s`), **`9,870 tok/s`** @ `512K` (`53.3s`), and **`7,080 tok/s`** at **`1,039,861` tokens** (`146.9s` TTFT).
- **Decode (`TG192`):** Thanks to our 64-chunk 2-stage 1M QSA top-k tree (`libgeneric/gen_qsa_select_bf16.hip`), decode holds **`265–179 tok/s`** (`--0ulp`) across `0.6K–256K`, **`168.9 tok/s`** at `512K`, and **`143.7 tok/s` (`--fast`) / `128.6 tok/s` (`--0ulp`) / `114.4 tok/s` (`--dflash2`) / `107.1 tok/s` (`No-Spec`)** at **`1M` tokens** — up to **`+94%` faster at 1M** than Radiance 2.4.1!
- **1M Needle-in-a-Haystack Recall:** **`5/5` (`100%`)** exact retrieval at `5,059` (`0.4s`), `40,062` (`2.6s`), `159,171` (`10.6s`), `524,671` (`47.1s`), and **`1,019,171` tokens** (`141.1s`).

![Context-Length Scaling](deploy/qwen4-35b-a3b-r9700/benchmarks/figures/fig1_context_scaling.png)

### 2. Multi-Session Concurrency (`C = 1 -> 128`) & Pareto Frontier
- **MTP-3 (`--fast`)** leads the 1M-config (`max-num-seqs: 32`) concurrency ladder across `C=1..128`: **`1,000 tok/s` @ `C=16`**, **`1,259.4 tok/s` @ `C=32`** (`53.3 tok/s/user`), **`1,268.0 tok/s` @ `C=64`** (`7,567 total tok/s`), and **`1,263.9 tok/s` @ `C=128`**.
- **Strict `0ULP` (`--0ulp`)** hits **`1,227.8 tok/s` @ `C=64`** (`7,317 total tok/s`) with literal `0.000e+00` logprob diff; **DFlash2** hits **`1,023.4 tok/s` @ `C=128`**.

![Concurrency Scaling & Pareto Frontier](deploy/qwen4-35b-a3b-r9700/benchmarks/figures/fig2_concurrency_pareto.png)

### 3. Real-World Domain Decode (`TG256`, Zero Prefix Cache, 1M Server Config)
- **DFlash2 (`--dflash2`):** **`306.4 tok/s`** Math & Logic (`1.78×`), **`290.1 tok/s`** Structured JSON (`1.68×`), **`274.0 tok/s`** Python Code (`1.60×`).
- **`--fast` & `--0ulp` MTP-3 (5-domain mean `257 / 251 tok/s`):** **`282.8 tok/s`** Math & Logic (`--0ulp`), **`281.0 tok/s`** Structured JSON (`--fast`), **`248.9 tok/s`** Long-Context 4K (`--fast`, `1.53×` no-spec).

![Real-World Domain Decode](deploy/qwen4-35b-a3b-r9700/benchmarks/figures/fig3_domain_workloads.png)

### 4. End-to-End Optimization Impact (Baseline vs. `--0ulp` vs. `--fast` vs. `--dflash2`)
![End-to-End Optimization Impact](deploy/qwen4-35b-a3b-r9700/benchmarks/figures/fig4_optimization_impact.png)

### 5. Production Tail Latency (`p95 TTFT`) & Total System Throughput
Zero-spill prefill kernels, piece-aligned `FlashOverlap`, RAM-hosted embeddings, and LDS coded / `wht6` AllReduce cut `C=32` **p95 TTFT by 62% (`3.41s` to `1.29s`)** and `C=128` **p95 TTFT by 42% (`18.46s` to `10.77s`)** while driving **7.6K total tok/s** on the full 1M-context config.

![Tail Latency & Total Throughput Scaling](deploy/qwen4-35b-a3b-r9700/benchmarks/figures/fig6_latency_ttft_scaling.png)

---

## Key Engine & Kernel Optimizations in This Fork (Radiance 2.5.0)

| Area | Mode | Change (Verified `0.000e+00` on `--0ulp`) | Files |
|---|---|---|---|
| **Radiance 2.5.0 + Container Compat** | All | Upgraded cleanly to Radiance 2.5.0 (`e96d7d3f`: `libgeneric`, `kernelcommon`, native Qwen4/DFlash2, `+800 MiB/GPU` free VRAM); added `bf16x12` linear view + DFlash2 `w_thead` fallback & `short_block=1` | `arch/common/rad_linear.h`, `arch/qwen4exp_fp8/qwen4exp_fp8.cpp` |
| **64-Chunk 2-Stage 1M QSA Tree** | All | Extended `gen_qsa_select_bf16` from 16 to 64 local chunks via 2-stage radix tree merge (`19.3×` faster QSA select at 1M; **`+31%`..`+94%` live 1M decode**) | `libgeneric/gen_qsa_select_bf16.hip` |
| **Fused `gemm_i8a8_gated`** | All | Fused K-parallel INT8 shared-expert `gate_up` + SiLU + 128-wide FWHT + INT8 quant (`vgpr=99, priv=0`, `-50%` `gated_had_quant_i8g` calls, `0.000e+00`) | `libr4d/r4d_gemm_i8a8.hip`, `libr4d/r4d_plugin.h`, `libr4d/r4d_rows.cpp`, `arch/common/rad_block_moe_q.h` |
| **Zero-Spill RDNA 4 Kernels** | All | Zero-spill `r4d_gdn_chunk_scan`, `PTW=1` INT8 WMMA prefill, zero-spill MoE + `K256S` unrolled `dn_wide`, zero-spill `lm_head` WMMA, 2D `hc_up_mix_pf3` (`CH=32, RT=128`), `hc_read` `ta=16` | `libr4d/r4d_gdn_*`, `libr4d/r4d_gemm_*`, `libr4d/r4d_moe.hip`, `libr4d/r4d_hc_bf16.hip`, `libr4d/r4d_logits_gemm_i8.hip` |
| **Bit-Exact `piece_rows` `FlashOverlap` + LDS Coded AR** | All | Fixed `pre_inv` bug in `rad_ar_entry.h`, single-pass LDS coded AR, `rad_buf_concurrent`, and aligned `FlashOverlap` slices to `HyperConn::read_rows` (`2048`) for bit-exact `0.000e+00` overlap across `4K–1M` | `kernelcommon/rad_ar_entry.h`, `libr4d/r4d_ar_*`, `arch/qwen4exp_fp8/qwen4exp_fp8.cpp` |
| **Adaptive DFlash2 + DARTree Drafting** | `--dflash2` | Context- & acceptance-adaptive DFlash2 block sizing (`RAD_DF2_SHORT_CTX=8192`), `qkv_norm_rope_kv_store` @ `head_dim=128` + `gated_had_quant_i8g` (`151 -> 126` query dispatches), `--draft-coupling` & adaptive verify depth (`RAD_MTP_COUPLE_MAX_ROUNDS=15`), opt-in `RADIANCE_DF2_REPL=1` *(ported from `RadianceDARTree`)* | `core/engine.{h,cpp}`, `core/engine_draft.cpp`, `core/sched/scheduler.{h,cpp}`, `arch/common/rad_block_dflash2.h`, `abi/rad_spechub.h` |
| **HC WMMA Form G/S + Opt-In `E4M3` HC** | Opt-in | Generalized `hc_read` WMMA Form G/S + Kernel B3 to Qwen4 (`n=2048, lr=256`) + opt-in load-time BF16→E4M3 HC quant (`RADIANCE_HC_QUANT_E4M3=1`: `+12.9%` MTP / `381` peak DF2, `-320 MiB/GPU`) *(ported from `RadianceDARTree`)* | `libr4d/r4d_hc_bf16.hip`, `arch/common/rad_block_hc.h`, `core/build/rad_builder.cpp`, `kernelcommon/rad_gpu_fp8_layout.h` |
| **AQL, Wtab, Batched KV Ckpt, Lock-Free Ngram & Chained SpecHub** | All | Per-device `host_epoch`, gated CP profiler, guarded `lane_join(1,0)` *(dropped `play_pass` coalescing which caused a `-2%` doorbell bubble on PCIe 5.0)*, chained `wtab_patch/fill16` + SDMA `TierExec::copy_runs`, single-call `rad_memcpy_list_async` KV checkpoints, lock-free TLS `avx_ngram`, chained `r4dchain` `spechub` *(ported from `RadianceDARTree`)* | `core/device/aql*`, `core/runtime/*`, `core/mem/kv.{h,cpp}`, `libavx/avx_ngram.cpp`, `plugin/spechub/*` |
| **Hardware Floor & PCIe P2P** | All | Reproducible R9700 OverDrive SMU commit order (`-80 mV`, `1385 MHz` MCLK, `330 W`) + dynamic upstream PCIe ACS disable (`gpu-tune.sh`) | `deploy/qwen4-35b-a3b-r9700/scripts/gpu-tune.sh` |

---

## Quick Start

### 1. Prerequisites
- Dual AMD RDNA 4 (`gfx1201`) GPUs with ROCm 7.x (`clang`/`hipcc`, CMake, Make/Ninja)
- Recommended Linux kernel parameters in `/etc/default/grub` (`GRUB_CMDLINE_LINUX_DEFAULT`):
  ```text
  iommu=pt amdgpu.ppfeaturemask=0xfff7ffff pcie_aspm=off
  ```
  Then run `sudo update-grub && sudo reboot`.

### 2. Clone & Build (Single Binary for All Modes)
```bash
git clone https://github.com/machddev/radiance-r9700-qwen4.git
cd radiance-r9700-qwen4

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang \
  -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DRAD_GPU_TARGETS=gfx1201 -DRAD_BUILD_TESTS=OFF
cmake --build build --target radiance libr4d libgeneric qwen4exp_fp8 libavx spechub libquant rad-convert -j$(nproc)
ln -sfn radiance_home build/radiance_home_fast
```

### 3. Convert Model Weights to `.rad`
Download `Qwen/Qwen4-35B-A3B-FP8` (and optionally `RadixArk/Qwen4-35B-A3B-Dflash2`) into `./models/`, then convert once using the lossless recipes:

```bash
mkdir -p models

# Production container (used by BOTH --0ulp and --fast)
RADIANCE_HOME=$PWD/build/radiance_home \
./build/bin/rad-convert ./models/Qwen4-35B-A3B-FP8 \
  -o ./models/qwen4-35b-a3b-iq8r-opt.rad \
  --recipe ./deploy/qwen4-35b-a3b-r9700/recipes/qwen4-35b-a3b-iq8r-opt.recipe \
  --max-ctx 131072 --no-error

# Optional: DFlash2 block-diffusion drafter (used by --dflash2)
RADIANCE_HOME=$PWD/build/radiance_home \
./build/bin/rad-convert ./models/Qwen4-35B-A3B-FP8 \
  --draft-model ./models/Qwen4-35B-A3B-Dflash2 \
  -o ./models/qwen4-35b-a3b-iq8r-dflash2.rad \
  --recipe ./deploy/qwen4-35b-a3b-r9700/recipes/qwen4-35b-a3b-iq8r-dflash2.recipe \
  --max-ctx 131072 --no-error
```

### 4. Optional: R9700 OverDrive & PCIe P2P Tuning (`330 W`, `-80 mV`, `1385 MHz MCLK`)
```bash
sudo install -m 755 deploy/qwen4-35b-a3b-r9700/scripts/gpu-tune.sh /usr/local/sbin/gpu-tune.sh
```

### 5. Run & Switch Modes Without Recompiling
```bash
# Strict bit-exact 0ULP lossless mode (0.000e+00 max logprob diff, full 1M context)
./deploy/qwen4-35b-a3b-r9700/scripts/run.sh --0ulp

# Production fast mode (default — wht6 >= 384KB, lossless BF16 KV & HC, 143.7 tok/s @ 1M)
./deploy/qwen4-35b-a3b-r9700/scripts/run.sh --fast

# Peak single-stream chat + 5/5 verified 1M needle recall (DFlash2)
./deploy/qwen4-35b-a3b-r9700/scripts/run.sh --dflash2

# Optional opt-in E4M3 HC quantization (+13% decode / up to 381 tok/s DF2 / -320 MiB VRAM/GPU)
RADIANCE_HC_QUANT_E4M3=1 ./deploy/qwen4-35b-a3b-r9700/scripts/run.sh --dflash2

# Stop
./deploy/qwen4-35b-a3b-r9700/scripts/stop.sh
```

Connect any OpenAI-compatible client to:
- **Base URL:** `http://<host>:8012/v1`
- **Model:** `Qwen/Qwen4-35B-A3B`
- **API Key:** not required

### 6. Reproduce Benchmarks & Figures
```bash
# Run full zero-cache 1M benchmark suite (0.6K -> 1M, 5 domains, C=1..128)
python3 deploy/qwen4-35b-a3b-r9700/benchmarks/bench_suite.py \
  --url http://127.0.0.1:8012/v1/chat/completions \
  --model Qwen/Qwen4-35B-A3B \
  --mode mtp3 \
  --out deploy/qwen4-35b-a3b-r9700/benchmarks/data/mtp3.json

# Regenerate all 5 publication-grade 300-DPI figures
python3 deploy/qwen4-35b-a3b-r9700/benchmarks/generate_figures.py
```

---

## License & Attribution

Licensed under the **Apache License 2.0** (see [LICENSE](LICENSE)). Built on [Radiance 2.5.0](https://codeberg.org/StillDeadcode/radiance) by StillDeadcode, incorporating cherry-picked drafting, HyperConn WMMA/E4M3, AQL/runtime, lock-free n-gram, and chained spechub optimizations from [Code000-211/RadianceDARTree](https://github.com/Code000-211/RadianceDARTree).
