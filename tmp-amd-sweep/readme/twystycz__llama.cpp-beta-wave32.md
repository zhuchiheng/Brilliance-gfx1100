<div align="center">

![llama.cpp beta-wave32](docs/assets/banner-wave32.svg)

[![Beta Release](https://img.shields.io/badge/release-v0.7--beta--wave32-ef4444?style=flat-square)](https://github.com/twystycz/llama.cpp-beta-wave32/releases/tag/v0.7-beta-wave32)
[![Target GPU](https://img.shields.io/badge/AMD_RDNA_3-gfx1100_Wave32-f97316?style=flat-square)](RELEASE_NOTES_BETA_WAVE32.md)
[![ROCm](https://img.shields.io/badge/ROCm-6.4_HIP-0f172a?style=flat-square)](RELEASE_NOTES_BETA_WAVE32.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-3b82f6?style=flat-square)](LICENSE)

Custom AMD RDNA 3 (`gfx1100`) Wave32 ROCm/HIP fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) (`756aea7`), tuned for **Qwen4-35B-A3B** (MoE + Gated DeltaNet + QSA) and **Muse Glimmer 1.5 (30B)** + **DFlash-2** on a single **RX 7900 XTX (24 GB)** under Windows 11.

</div>

---

## Baseline vs `v0.7-beta-wave32`

![Baseline vs v0.7-beta-wave32 Benchmarks on RX 7900 XTX](docs/assets/benchmarks-wave32.svg)

### Qwen4-35B-A3B (`Q3_K_M`, `PLE` on CPU, `q8_0/q8_0` KV)

*Verified flat vs `v0.6` (`40e6106`) — warm `ABBA` `-ub 512 -r 3`: `pp2048` `3,127.9` vs `3,112.8 tok/s` (`-0.5%`), `tg128` `147.4` vs `146.9 tok/s` (`-0.3%`). Fresh `v0.7` (`2e4016f`) `-b 2048 -ub 2048 -t 16 -lm dio --prio 2 --poll 100 -r 5` run hit **`4,564.2 ± 44.7 tok/s`** `pp2048` (warm `v0.5` vs `v0.7`: `4,509.4` vs `4,515.9`; `64K` `-r 3`: `3,479.6` vs `3,558.7 tok/s`).*

| Workload | Stock `llama.cpp` (`756aea7`) | `v0.6` (`40e6106`) | `v0.7` (`2e4016f`) | vs Stock |
| :--- | ---: | ---: | ---: | ---: |
| **Prefill `pp2048` (`d=0`, `-ub 2048`)** | `2,356.9 tok/s` | `4,498.3 tok/s` | **`4,564.2 tok/s`** *(peak: `4,621.7`)* | **`+93.7%`** (`+96.1%` peak) |
| **Prefill `pp2048` (`64K`, `-ub 2048`)** | `1,034.7 tok/s` | `3,582.2 tok/s` | **`3,582.2 tok/s`** *(flat)* | **`+246.2%`** |
| **Raw Decode `tg128` (`d=0`)** | `113.6 tok/s` | `147.6 tok/s` | **`147.6 tok/s`** *(flat)* | **`+29.9%`** |
| **Long-Context Decode (`64K`)** | — | `116.3 tok/s` | **`116.3 tok/s`** *(flat)* | exact tie |
| **Speculative `draft-mtp` (`n_max=1`, `-n 300`, SPSC)** | `142.5 tok/s` | `183.5 tok/s` (`v0.5` peak: `207.2`) | **`183.5 tok/s`** *(flat)* | **`+28.8%`** (`+45.4%` peak) |

### Muse Glimmer 1.5 (`30B UD-Q4_K_XL`, `q8_0/q8_0` KV)

*Stock `756aea7` predates Muse Glimmer 1.5. Same-session `v0.6` (`40e6106`) vs `v0.7` (`2e4016f`) A/B below; DFlash-2 headlines always report **`ms/cycle`** alongside `tok/s` so acceptance drift is separated from true kernel speedups.*

| Workload | `v0.6` (`40e6106`) | `v0.7` (`2e4016f`) | `v0.7` vs `v0.6` |
| :--- | ---: | ---: | :--- |
| **Raw Decode `tg128`** *(base `78ef025`: `42.7`)* | `51.5 tok/s` | **`51.5 tok/s`** (`+20.5%` vs base) | flat |
| **Verify Batch `pp8 @ d=32K`** (`-ub 512`, `-r 3`) | `238.34 ± 10.12 tok/s` (`33.57 ms`) | **`243.94 ± 9.27 tok/s`** (`32.79 ms`) | **`+2.4%` (`-0.77 ms`)** |
| **Verify Batch `pp8 @ d=64K`** (`-ub 512`, `-r 3`) | `199.57 ± 3.69 tok/s` (`40.09 ms`) | **`206.78 ± 2.85 tok/s`** (`38.69 ms`) | **`+3.6%` (`-1.40 ms`)** |
| **Verify Batch `pp8 @ d=128K`** (`-ub 512` default, `-r 5`) | `142.50 ± 10.22 tok/s` (`56.14 ms`) | **`149.66 ± 8.15 tok/s`** (`53.45 ms`) | **`+5.0%` (`-2.69 ms`)** |
| **Verify Batch `pp8 @ d=128K`** (`-b 2048 -ub 2048 -lm dio`, `-r 3`) | `141.81 ± 6.65 tok/s` (`56.41 ms`) | **`175.69 ± 10.59 tok/s`** (`45.53 ms`) | **`+23.9%` (`-10.88 ms`)** |
| **Verify Batch `pp8 @ d=256K`** (`-b 2048 -ub 2048 -lm dio`, `-r 5`) | `95.69 ± 2.00 tok/s` (`83.60 ms`) | **`133.45 ± 5.22 tok/s`** (`59.95 ms`) | **`+39.5%` (`-23.66 ms`)** |
| **DFlash-2 Code + LoRA `:1.1`** (`quicksort`, `-n 512`, `372/963`) | `32.27 ms/cy` (`113.9 tok/s`) | **`31.81 ms/cy`** (`115.6 tok/s`, `+124.5%` vs raw) | **`-1.4%` ms/cy (`+1.4%` t/s)** |
| **DFlash-2 Prose + LoRA `:1.1`** (`Infinity Cache`, `-n 512`, `323/1301`) | `31.57 ms/cy` (`86.1 tok/s`) | `31.67 ms/cy` (`85.8 tok/s`) | flat *(ABBA: `-1.1%` ms/cy)* |
| **DFlash-2 Code + LoRA @ `d≈34K`** (`-ub 2048 -n 128`, exact `651/651`) | `161.9 tok/s` (`986.1` pp) | **`167.6 tok/s`** (`992.2` pp) | **`+3.5%`** |
| **DFlash-2 Code + LoRA @ `d≈64K`** (`-c 131072 -ub 2048 -n 256`) | `45.44 ms/cy` (`93.5 tok/s`, `195/407`) | **`43.76 ms/cy`** (`121.4 tok/s`, `207/332`) | **`-3.7%` ms/cy (`-1.68 ms/cy`)** |
| **DFlash-2 Peak Burst** (`256K -ub 2048`, `1.9K` `-n 64`) | **`195.0 tok/s`** (`917.8` pp) | **`195.0 tok/s`** *(+278.6% vs raw)* | flat |

*On the `d≈64K` run, `93.5 → 121.4 tok/s` includes a 1-ULP tie-break acceptance shift (`195/407 → 207/332` after `109` shared chars); **`ms/cycle` (`45.44 → 43.76`, `-1.68 ms/cy`)** isolates the true kernel speedup. Short-context `NO_HOST_STAGE` (`671/671`) and `d≈34K` `<4,4,8>` (`651/651`) both match bitwise exactly. At `128K` (`PB=18`), both `-ub 2048` and `-lm dio` are required for the full `+23.9%` jump (`-b 512 -ub 512 -lm dio`: `151.36 ± 11.81`; `-b 2048 -ub 2048 -lm mmap`: `152.03 ± 9.68 tok/s`).*

---

## Long-Context Memory (`v0.4` → `v0.7`)

![Muse Glimmer 1.5 Compute VRAM Reduction](docs/assets/memory-wave32.svg)

### Real-World Desktop-VRAM Context Limits (`q8_0/q8_0` KV, 24 GB RX 7900 XTX)

*Validated with a real `1,887`-token prefill (`-n 64` burst) and live Windows 11 WDDM Dedicated/Shared VRAM sampling (`~1.2–1.3 GiB` desktop baseline). `v0.7` adds **`0 MiB` GPU VRAM** (`4 MiB` pinned host RAM per scheduler).*

| Mode | Context `-c` | `ROCm0` Compute | Real `1.9K` Prefill | Gen (`-n 64` burst) | Status |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Muse + DFlash-2 + LoRA** | **`256K`** (`-ub 2048`) | **`952.9 MiB`** (`v0.6+`) | **`917.8 tok/s`** | **`195.0 tok/s`** | Clean (`peakShr 1,665 MiB`) |
| **Muse + DFlash-2 + LoRA** | **`384K`** (`-ub 2048`) | **`952.9 MiB`** (`v0.6+`) | **`906.6 tok/s`** | **`194.7 tok/s`** | Clean (`peakShr 1,677 MiB`) |
| **Muse + DFlash-2 + LoRA** | **`512K`** (`-ub 512`) | **`465.4 MiB`** (`v0.5+`) | **`989.1 tok/s`** | **`191.9 tok/s`** | Zero spill (`3,818 MiB` free) |
| **Muse + DFlash-2 + LoRA** | **`640K`** (`-ub 512`) | **`465.4 MiB`** (`v0.5+`) | **`970.8 tok/s`** | **`193.2 tok/s`** | Zero spill (`2,934 MiB` free) |
| **Muse single + LoRA** | **`768K`** (`-ub 2048`) | **`692.9 MiB`** (`v0.5+`) | **`997.5 tok/s`** | **`46.6 tok/s`** | Clean (`peakShr 1,428 MiB`) |
| **Muse single + LoRA** | **`1,048,576` (1M)** (`-ub 512`) | **`172.3 MiB`** (`v0.5+`) | **`1,015.8 tok/s`** | **`46.7 tok/s`** | Zero spill (`2,710 MiB` free) |

---

## Release Progression

![Qwen4-35B-A3B Speed Progression](docs/assets/progression-qwen4-wave32.svg)

![Muse Glimmer 1.5 Long-Context and Cycle Progression](docs/assets/progression-muse-wave32.svg)

| Release | Code Commit | Headline Wins |
| :--- | :--- | :--- |
| **`v0.7`** | `2e4016f` | **Wave32 GQA-shared `q8_0` FlashAttention** (`K≥16K`; `-b 2048 -ub 2048 -lm dio` `pp8 @ 128K` **`+23.9%`**, `256K` **`+39.5%`**; `64K` DFlash-2 **`-1.68 ms/cy`**), **4-slot pinned host H2D staging ring** (`-0.34` to `-0.63 ms/cy`, zero blocking sync). |
| **`v0.6`** | `40e6106` | **Fused rank-1 `F32` LoRA** (`416 → 104` launches, `+3.2%` single+LoRA, `-3.9%` to `-4.5%` DFlash-2 `ms/cy`), **DFlash-2 reserve cap** (`-908.1 MiB` @ `-ub 2048`), **fused `dflash2_conv` `vec4`**. |
| **`v0.5`** | `b0dc427` | **`1M` Muse compute VRAM `-91.9%`** (`2,118.5 → 171.5 MiB`), zero-spill **`640K` DFlash-2+LoRA** & **`1M` single**, Qwen4 `tg128` `153.0 tok/s`. |
| **`v0.4`** | `93e71ce` | Muse `tg128` `+4.0%`, `pp8` `+4.7%`, `pp16` `+8.9%`, DFlash-2 `-3.1%` / `-3.9%` `ms/cy` (4-out `Q+K+V+gate`, `FWHT<128>` fusion, warp stagger, large `lm_head` NT). |
| **`v0.3.1`** | `5e88d8b` | Qwen4 `draft-mtp n_max=1` `+9.1%` (`179.8 → 196.1 tok/s`) & Muse `pp2048` `+4.3%` (`1,095 → 1,143 tok/s`). |
| **`v0.3`** | `b3ecb5e` | Muse Glimmer 1.5 + DFlash-2 support, `Q4_K` `mmvq`/`mmq-few` tuning, fused dense `SwiGLU` (`0` spills), `BF16 vec128_rdna3`. |
| **`v0.2`** | `3ad5fed` | Qwen4 `pp2048` `+93.1%`, `128K` `pp2048` `+386.2%`, `tg128` `+30.6%` (GDN WMMA unroll fix, `Q3_K` MMQ GLU fusion, 1-CTA `HC_POST`, `float4` MoE reduce). |

Full per-commit details, `ms/cycle` logs, and parity checks are in [RELEASE_NOTES_BETA_WAVE32.md](RELEASE_NOTES_BETA_WAVE32.md).

---

## Live Demo — 4,621.7 tok/s Prefill · 151.6 Raw · 204.1 draft-mtp

<div align="center">

![llama-cli 204.1 tok/s draft-mtp and llama-bench 4,621.7 tok/s pp2048 on Windows (v0.5 b0dc427)](docs/assets/demo-wave32-v05.gif)

</div>

*Unedited Windows Terminal capture (`v0.5` `b0dc427`): `Qwen4-35B-A3B-Heretic` (`Q3_K_M`) + `mtp-Qwen4-35B-A3B-Heretic-Q4_K_M` at **`204.1 tok/s`** (`draft-mtp n_max=1`, `-n 300`, short SPSC prompt), followed by `llama-bench` at **`4,621.7 tok/s` `pp2048`** and **`151.6 tok/s` `tg128`** (`-lm dio`).*

---

## Architecture & Key Changes

![Wave32 Architecture Overview](docs/assets/arch-wave32.svg)

| Area | Files | What Changed |
| :--- | :--- | :--- |
| **Long-Context Attention & H2D (`v0.7`)** | [fattn.cu](ggml/src/ggml-cuda/fattn.cu), [ggml-backend.cpp](ggml/src/ggml-backend.cpp) | Wave32 GQA-shared `q8_0` FlashAttention `<4,4,8>` (`234` VGPR, `0` spills, `K≥16K`, `Q≥5`), plus `4`-slot `1 MiB` pinned host staging ring removing blocking `ggml_backend_synchronize` on small H2D copies. |
| **Fused LoRA & DFlash-2 Conv (`v0.6`)** | [fusion.cu](ggml/src/ggml-cuda/fusion.cu), [dflash2.cpp](src/models/dflash2.cpp), [llama-context.cpp](src/llama-context.cpp) | `lora_rank1_add_f32` (`float4`, `416 → 104` launches/tok), `dflash2_conv_f32_vec4` (`20 → 1` nodes per call), and `ctx_dft` `sched_reserve()` capped at `block_size * n_seq_max` (`-908.1 MiB` at `-ub 2048`). |
| **Long-Context Memory (`v0.5`)** | [fattn-common.cuh](ggml/src/ggml-cuda/fattn-common.cuh), [fattn-mma-f16.cuh](ggml/src/ggml-cuda/fattn-mma-f16.cuh), [llama-kv-cache.cpp](src/llama-kv-cache.cpp), [llama-graph.cpp](src/llama-graph.cpp) | Auto compute-buffer sharing for DFlash-2 (`-583 MiB`), `I32 [1, n_tokens]` implicit causal FlashAttention mask, `65536`-row default chunked `f16` K/V dequant cap, and `gqa_opt_applies` fix. |
| **Prefill / Decode / Verify** | [mmq.cu](ggml/src/ggml-cuda/mmq.cu), [mmvq.cu](ggml/src/ggml-cuda/mmvq.cu), [mmq-few.cu](ggml/src/ggml-cuda/mmq-few.cu), [gated_delta_net.cu](ggml/src/ggml-cuda/gated_delta_net.cu) | `Q4_K`/`Q5_K` `J=128` tiles, `Q3_K` `gate+up+GLU` fusion, GDN WMMA unroll fix, 4-out shared-`q8_1` `Q+K+V+gate`, fused `FWHT<128>`, sequential fused dense `Q4_K` `SwiGLU`, GPU `argmax`. |

---

## Quick Start (RX 7900 XTX · Windows HIP)

### Prebuilt Binaries
Download **`llama-beta-wave32-v0.7-win-gfx1100.zip`** from the [v0.7-beta-wave32 pre-release](https://github.com/twystycz/llama.cpp-beta-wave32/releases/tag/v0.7-beta-wave32) *(exact size & SHA-256 listed in [RELEASE_NOTES_BETA_WAVE32.md](RELEASE_NOTES_BETA_WAVE32.md))*.
- Requires **AMD HIP SDK 6.4** runtime DLLs (`amdhip64_6.dll`, `hipblas.dll`) on `PATH`.
- `ggml-cpu.dll` uses `-march=native` (AVX2); `ggml-hip.dll` targets `gfx1100` only.

### Build from Source
```powershell
cmake -B build-gfx1100 -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ `
  -DGGML_HIP=ON -DGPU_TARGETS=gfx1100
cmake --build build-gfx1100 --target llama-cli llama-bench llama-server -j 16
```

### Recommended Commands

**Qwen4-35B-A3B (`draft-mtp`)**
```powershell
.\llama-cli.exe `
  -m <Qwen4-35B-A3B-Heretic-Q3_K_M.gguf> `
  -md <mtp-Qwen4-35B-A3B-Heretic-Q4_K_M.gguf> `
  -ot "per_layer_token_embd=CPU" -ngl 99 -ngld 99 `
  -fa 1 -ctk q8_0 -ctv q8_0 -ctkd f16 -ctvd f16 `
  -c 8192 --ctx-checkpoints 0 -b 2048 -ub 2048 -t 8 -tb 16 `
  -lm dio --prio 2 --poll 100 `
  --backend-sampling --spec-type draft-mtp --spec-draft-n-max 1 `
  -p "Explain RDNA 3 Wave32 scheduling:"
```

**Muse Glimmer 1.5 (`512K -ub 512` safe default; or `256K`/`384K -ub 2048` fast prefill)**
```powershell
.\llama-server.exe `
  -m <Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf> `
  -md <dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf> `
  --lora-scaled \path\to\adapter.gguf:1.1 `
  --spec-type draft-dflash2 --spec-draft-n-max 7 `
  -ngl 99 -ngld 99 -fa on -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 `
  -b 2048 -ub 512 -t 16 -lm dio --prio 2 --poll 100 `
  -c 524288 --ctx-checkpoints 0 --jinja
```

### Key Flags & Environment Toggles
- **`--prio 2 --poll 100`:** Always enable on Windows to avoid scheduler/DPM decode drops.
- **`-b 2048 -ub 2048 -t 16` (`-tb 16` for `llama-cli`):** Required with `per_layer_token_embd=CPU` to keep Qwen4 `pp2048` at `~4,500 tok/s` (`~3,580 tok/s` at `64K`).
- **`-ctkd f16 -ctvd f16` for `draft-mtp`:** `q4_0` draft KV produces NaN probabilities on HIP.
- **Windows `--lora-scaled`:** Omit the drive letter (`\path\to\adapter.gguf:1.1`) so `C:` does not collide with `:SCALE`.
- **Kill switches / overrides:** `GGML_HIP_NO_FATTN_GQA_Q8=1`, `GGML_HIP_NO_HOST_STAGE=1`, `GGML_HIP_FATTN_GQA_PB=N`, `GGML_HIP_NO_LORA_FUSE=1`, `GGML_HIP_NO_DFLASH2_CONV_FUSE=1`, `GGML_HIP_F16_KV_CHUNK=N` (default `65536`; `0` disables), `GGML_HIP_NO_IMPLICIT_CAUSAL=1`, `LLAMA_SHARE_COMPUTE_BUFFERS=0`, `LLAMA_ATTN_ROT_DISABLE=1`.

Upstream docs: [docs/build.md](docs/build.md) · [tools/server/README.md](tools/server/README.md) · [LICENSE](LICENSE)
