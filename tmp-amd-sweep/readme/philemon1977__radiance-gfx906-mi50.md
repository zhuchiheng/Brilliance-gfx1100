# Radiance on AMD gfx906 (MI50 / Radeon VII / Radeon Pro VII) — patches, DFlash2 & MTP speculative decoding, Qwen4-35B-A3B recipes

[![GPU: gfx906](https://img.shields.io/badge/GPU-gfx906%20(Vega%2020)-red)](#)
[![Base: Radiance 2.11.0](https://img.shields.io/badge/Radiance-2.11.0%20(127f164)-orange)](#)
[![ROCm: TheRock pip wheels](https://img.shields.io/badge/ROCm-TheRock%2010.4%20pip-blue)](#)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-yellow)](#)

Patches, build recipe, model-container workflow, run configs, and benchmark notes for
running the [Radiance](https://codeberg.org/StillDeadcode/radiance) inference engine
on AMD **gfx906 / Vega 20** GPUs (wave64): **Instinct MI50 / MI60, Radeon VII, and
Radeon Pro VII** — validated on a 16 GiB Radeon Pro VII with **Qwen4-35B-A3B**,
**DFlash2** speculative decoding, and **MTP** speculative decoding, using
**TheRock ROCm pip wheels** (no `/opt/rocm` install, no Docker gfx906 build).

Search keywords: `Radiance`, `StillDeadcode Radiance`, `AMD MI50`, `MI50 16GB`,
`MI60`, `gfx906`, `Vega 20`, `Radeon VII`, `Radeon Pro VII`, `ROCm`, `TheRock`,
`HIP`, `v20`, `libv20`, `Qwen4-35B-A3B`, `DFlash2`, `MTP`, `speculative decoding`,
`MoE expert offload`, `expert tiering`, `async expert prefetch`, `KFD SDMA`, `llama.cpp alternative`.

## What this repo adds

Upstream Radiance 2.11.0 does not run cleanly on gfx906 out of the box for this stack.
Three focused patches fix the blockers:

| Patch | What it fixes |
|---|---|
| [`01-qwen4-mtp-enter-gfx906.patch`](patches/01-qwen4-mtp-enter-gfx906.patch) | Adds the missing **gfx906 wave64 `mtp_enter` kernel** to `libv20`, so the Qwen4 MTP head can run (`num-speculative-tokens: 2`). |
| [`02-dflash2-replace-draft-fixes.patch`](patches/02-dflash2-replace-draft-fixes.patch) | Fixes `rad-convert --replace-draft` on gfx906: skips optional ops that decline on this GPU, and supplies `dflash.draft_head.weight` from `mtp.draft_head.weight`. This is what makes merging a DFlash2 draft into an IQ4R container work. |
| [`03-kfd-legacy-sdma-queue-fallback.patch`](patches/03-kfd-legacy-sdma-queue-fallback.patch) | On older KFD ABIs (Linux 6.8, ioctl 1.14) where `SDMA_BY_ENGINE` returns `ENOTSUPP`, falls back to legacy plain-SDMA queues so the **DMA copy lane** and **async expert prefetch** come up. |

Everything else in this repo is the working recipe around those patches:

| Path | Contents |
|---|---|
| [`patches/`](patches/) | The three patches (cleanly apply to Radiance `127f164`) + notes |
| [`scripts/build-gfx906.sh`](scripts/build-gfx906.sh) | Build with TheRock ROCm pip wheels (`RAD_GPU_TARGETS=gfx906`, tests off) |
| [`scripts/merge-dflash2.sh`](scripts/merge-dflash2.sh) | Merge a DFlash2 safetensors draft into a `.rad` base container |
| [`scripts/radiance-qwen4`](scripts/radiance-qwen4) | Start/stop/status/logs helper for the `iq4r`, `iq8r`, `mtp` arms |
| [`configs/`](configs/) | Tested YAML configs: IQ4R-V4 + DFlash2, IQ8R-DF2, IQ4R-V4 + MTP |
| [`docs/BUILD.md`](docs/BUILD.md) | Detailed build walkthrough and environment |
| [`docs/PATCHES.md`](docs/PATCHES.md) | Root cause and implementation notes for each patch |
| [`docs/MODELS-AND-CONTAINERS.md`](docs/MODELS-AND-CONTAINERS.md) | Containers, DFlash2 merge steps, 16 GiB config knobs |
| [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) | Measured throughput, startup times, VRAM, prefetch logs |
| [`docs/NOTES-AND-GOTCHAS.md`](docs/NOTES-AND-GOTCHAS.md) | ReBAR/Above 4G, VRAM limits, KFD/SDMA, build/test failures, CPU AMX |

## Quick start

```bash
# 1. Radiance 2.11.0 + patches
git clone https://codeberg.org/StillDeadcode/radiance.git ~/radiance-src
cd ~/radiance-src && git checkout 127f164786e107d2c93c7021d9711db1c06a4a43
for p in /path/to/this-repo/patches/0*.patch; do git apply "$p"; done

# 2. TheRock ROCm venv
python3 -m venv ~/gfx906-build/venv
~/gfx906-build/venv/bin/pip install "rocm==10.4.0a20261220" rocm-sdk-devel rocm-sdk-device-gfx906

# 3. Build
SRC_DIR=~/radiance-src ROCM_VENV=~/gfx906-build/venv \
    ./scripts/build-gfx906.sh

# 4. Merge DFlash2 draft into the IQ4R-V4 base container (patch 02)
BASE_RAD=/path/to/qwen4-35b-a3b-iq4r-v4.rad \
DRAFT_DIR=/path/to/Qwen4-35B-A3B/DFlash2 \
OUT_RAD=/path/to/qwen4-35b-a3b-iq4r-v4-df2.rad \
RADIANCE_HOME=$HOME/radiance-src/build-906/radiance_home \
    ./scripts/merge-dflash2.sh

# 5. Copy configs, edit the two /path/to paths, then run
cp configs/*.yaml ~/models/radiance/
RADIANCE_MODELS=~/models/radiance ./scripts/radiance-qwen4 iq4r start
```

Minimum requirements and caveats:

- Enable **Above 4G Decoding + Resizable BAR** in firmware (upstream Radiance
  requirement; early test runs on a 256 MiB BAR failed to get usable VMM).
- A 16 GiB card loads Qwen4-35B-A3B at about **15.1 GiB VRAM** plus a **~24 GiB
  pinned host pool**; stop other GPU inference processes first.
- Linux 6.8's KFD ioctl 1.14 lacks `SDMA_BY_ENGINE`; with patch 03 the logs should
  say `expert prefetch on: 2 copies a routed layer by DMA`.
- Build full target with `-DRAD_BUILD_TESTS=OFF` (GCC 13 issue in
  `tests/v20_gemm_bias_bf16_device_test.cpp`, unrelated to the patches).

## Measured results (Radeon Pro VII 16 GiB, Qwen4-35B-A3B)

Test host: Xeon Max 9460 (40c/80t, 64 GiB on-package HBM), Ubuntu 24.04 / Linux 6.8,
Radiance 2.11.0 + all three patches, TheRock `rocm 10.4.0a20261220`.

| Config | Startup | VRAM | Decode rate (varies with draft acceptance) |
|---|---|---|---|
| IQ4R-V4 + DFlash2, 7 draft tokens | 80.2 s | 15.07 GiB | 35–50 tok/s on slower prompts; 100–185 tok/s on short repetitive/code-like prompts |
| IQ8R-DF2, 7 draft tokens | 58.7 s | 15.06 GiB | 14–28 tok/s on slower prompts; 45–84 tok/s on short repetitive prompts |
| IQ4R-V4, no speculation | 69 s | 15.15 GiB | ~48–51 tok/s on short requests |
| IQ4R-V4 + MTP, 2 draft tokens | — | — | MTP path starts after patch 01; 52–102 tok/s on some prompts but long stalls in testing |

DFlash2 acceptance depends heavily on the output distribution: prose accepts few
tokens per block, while code / deterministic numeric patterns accept many. See
[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for request-level tables and log evidence.

## Why these patches are needed

- **gfx906 wave64 MTP kernel**: the Qwen4 MTP head emits a `mtp_enter` row op that
  `libv20` had no kernel for, so `num-speculative-tokens: 2` failed with
  `mtp_enter ... no device kernel`. Patch 01 adds a tile-based `dot2_f16x2` kernel
  with RMS-norm and BF16/E4M3 `fc_h`/`fc_e` projections, registered behind the
  `v20_mtp_enter` row name.
- **DFlash2 container merge**: containers that only carry the MTP draft head need
  `dflash.draft_head.weight` duplicated from `mtp.draft_head.weight`; optional ops
  that decline on gfx906 also must be skipped instead of failing the merge. Patch 02
  does both. On the tested merge, 22,149 base weights were kept and 77 DFlash2
  weights were written; the resulting 40.4 GiB container ran with DFlash2 active.
- **Expert prefetch on Linux 6.8**: Radiance expects `KFD_IOC_QUEUE_TYPE_SDMA_BY_ENGINE`
  (KFD ioctl minor ≥ 17). Linux 6.8 exposes 1.14 and returns `ENOTSUPP (524)`, so
  Radiance fell back to compute-stream copies and printed
  `the driver refused an SDMA queue: Unknown error 524`. Patch 03 retries with the
  legacy SDMA queue type; the second queue lands on SDMA engine 1 and expert
  prefetch starts (`rank 0: expert prefetch on: 2 copies a routed layer by DMA`,
  rings 9.09 MiB for IQ4R-DF2 and 18.28 MiB for IQ8R-DF2).

## Notes / limitations

- Targets **Radiance 2.11.0 commit `127f164`**; newer upstream commits may need
  rebasing (patches are small).
- gfx906 is de-emphasized in ROCm; pin the tested TheRock package version.
- Upstream Docker images don't include gfx906 kernels — build from source.
- Radiance has **no CPU AMX kernels**; host SIMD paths are AVX-512 (VNNI / BF16) and
  AVX-VNNI. `RADIANCE_CPU_TAIL` targets int8 rotated experts, not IQ4R trellis.
- No model weights or containers are redistributed here; download them separately
  and respect their licenses.

## 中文简介

本项目是 **Radiance 2.11.0 在 AMD gfx906（Instinct MI50 / MI60、Radeon VII、Radeon Pro VII）上的补丁与配方**，在 16 GiB Radeon Pro VII 上用 Qwen4-35B-A3B 跑通并实测：

- **补丁 01**：为 `libv20` 补齐 gfx906 wave64 的 `mtp_enter` 算子，启用 Qwen4 MTP 投机解码（2 token）
- **补丁 02**：修复 `rad-convert --replace-draft`，跳过 gfx906 上 declined 的可选算子，并用 `mtp.draft_head.weight` 补出 `dflash.draft_head.weight`，使 DFlash2 草稿可合并进 IQ4R 容器（实测 22149 个基座权重保留、77 个 DFlash2 权重替换）
- **补丁 03**：Linux 6.8 的 KFD 1.14 不支持 `SDMA_BY_ENGINE`（返回 ENOTSUPP 524）时回退到普通 SDMA 队列，恢复 DMA copy lane 和专家异步预取（日志出现 `expert prefetch on: 2 copies a routed layer by DMA`）
- **配套配方**：`scripts/build-gfx906.sh`（TheRock ROCm pip wheels，无需 `/opt/rocm`）、`scripts/merge-dflash2.sh`、`scripts/radiance-qwen4`（`iq4r` / `iq8r` / `mtp` 三套启停）、`configs/` 三份 16 GiB 实测配置、`docs/` 构建/补丁/容器/基准/坑位文档

实测：IQ4R-V4 + DFlash2 启动 80.2s，显存 15.07 GiB，解码 35–50 tok/s（慢 prompt）到 100–185 tok/s（短代码/数字类高接受率 prompt）；IQ8R-DF2 启动 58.7s，解码 14–28 tok/s 到 45–84 tok/s。使用前需在 BIOS 开启 Above 4G Decoding + Resizable BAR，并确保没有其它服务占用这张 16 GiB 显卡。

## License

Apache-2.0 — see [LICENSE](LICENSE). Patches apply to Radiance (Apache-2.0, StillDeadcode).
Model containers and weights are not included and remain under their own licenses.