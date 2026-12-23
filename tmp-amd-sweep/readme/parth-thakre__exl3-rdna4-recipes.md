<div align="center">

# exl3-rdna4-recipes

**The fastest way to run NemoChonk-Nano-95B, Qwen4, Muse-Glimmer-1.5, Qwen3.8, and Inkling locally on a 16 GB AMD RX 9070 XT.**

Native **1M context**, **DFlash2** & adaptive **MTP** speculative decoding, vision, and tool calling — up to **4.82×** faster decode and **3.60×** faster prefill than stock ExLlamaV3.<br>
Runs on **Linux** (Docker, Podman, or host) and **Windows 11 (WSL2)**.

[Quick start](#quick-start) · [Models](#models) · [Speedups](#speedups) · [Windows 11](#windows-11-wsl2) · [Docs](#docs)

</div>

---

## Quick start

### Container

Linux with Docker or Podman — no host ROCm or Python needed. Starts an OpenAI-compatible API at `http://127.0.0.1:8096/v1` and web chat at `/ui/`.

```bash
# Default: Qwen4-35B-A3B (256k, requires 32 GB RAM + SSD)
curl -fL https://raw.githubusercontent.com/parth-thakre/exl3-rdna4-recipes/main/install.sh | bash

# Flagship quality (32 GB RAM): NemoChonk-Nano-95B-A7B (256k, low effort default)
curl -fL https://raw.githubusercontent.com/parth-thakre/exl3-rdna4-recipes/main/install.sh | MODEL=nemochonk bash

# 16 GB RAM machines: swap to Muse-Glimmer-1.5, Qwen3.8, or Inkling
curl -fL https://raw.githubusercontent.com/parth-thakre/exl3-rdna4-recipes/main/install.sh | MODEL=glimmer bash
```

Presets: `CTX=1m` (Qwen4 1M) · `MODEL=nemochonk` (95B MoE, 256k) · `MODEL=glimmer` (3.0 bpw, 256k) · `MODEL=glimmer35` (3.5 bpw, 128k) · `MODEL=qwen38` (96k) · `MODEL=inkling` (128k).

### Windows 11 (WSL2)

Supports **Qwen3.8-27B**, **Muse-Glimmer-1.5** (`3.0 bpw`), and **Inkling 2 Mini** via `/dev/dxg` + `librocdxg`. Run from Windows PowerShell ([WSL2 guide](docs/wsl2.md)):

```powershell
# Default: Qwen3.8-27B (checks GPU, commit memory, .wslconfig, and Ubuntu WSL2)
irm https://raw.githubusercontent.com/parth-thakre/exl3-rdna4-recipes/main/install.ps1 | iex

# Swap model: Muse-Glimmer-1.5 (3.0 bpw) or Inkling 2 Mini
$env:MODEL = "glimmer"; irm https://raw.githubusercontent.com/parth-thakre/exl3-rdna4-recipes/main/install.ps1 | iex
```

Options: `$env:MODEL = "inkling"` · `$env:DISTRO = "Ubuntu-24.04"` · `$env:NO_START = "1"`. Or run manually inside Ubuntu (`~`, not `/mnt/c`): `setup/setup_wsl2.sh && serve/run_wsl2.sh`.

### Host install

<details><summary>Linux host build (Python 3.12 + ROCm 7.x HIP SDK)</summary>

Install the [host ROCm packages](docs/troubleshooting.md#host-packages) (~15 GB for `.venv/`), then:

```bash
git clone https://github.com/parth-thakre/exl3-rdna4-recipes && cd exl3-rdna4-recipes
setup/fetch_deps.sh && setup/make_venv.sh
setup/build_exllamav3.sh && setup/install_tabby.sh
setup/download_models.sh && serve/run_tabby_qwen4.sh
```

For NemoChonk-Nano-95B: `setup/download_models.sh nemochonk && serve/run_tabby_nemochonk.sh`. For Muse-Glimmer-1.5: `setup/download_models.sh glimmer && serve/run_tabby_glimmer.sh` (or `glimmer35` + `QUANT=3.5`).

</details>

### Or let your coding agent set it up

<details><summary>Copy-paste prompt for Claude Code, Codex, OpenCode, Cursor, or Antigravity (Linux &amp; Windows 11)</summary>

```text
Set up https://github.com/parth-thakre/exl3-rdna4-recipes on this machine.

1. Read README.md from the repo first (and docs/wsl2.md if on Windows).
2. Inspect this machine read-only: OS, GPU/driver, physical RAM (and Windows commit/page file if on Windows), free disk space, and current desktop VRAM usage.
3. Recommend the best install route (Linux container, Linux host build, or Windows 11 WSL2) and best model for my RAM and free VRAM:
   - 32 GB+ RAM on Linux: Qwen4-35B-A3B (daily speed / CTX=1m on a free card) or NemoChonk-Nano-95B-A7B (flagship quality; keep reasoning_effort="low" default)
   - 16 GB RAM on Linux, or Windows 11 WSL2: Muse-Glimmer-1.5 (3.0 bpw), Qwen3.8-27B, or Inkling 2 Mini
4. Ask before running sudo, installing packages, rebooting, editing .wslconfig / /etc/wsl.conf / Windows page file, or starting large model downloads.
5. Run the repo's official scripts (install.sh / container/run.sh, setup/ + serve/, or install.ps1 / setup_wsl2.sh + run_wsl2.sh) — never clone under /mnt/c on WSL2.
6. Verify GET http://127.0.0.1:8096/health and send one short /v1/chat/completions test request.
7. Report the local API URL, active model, and where the API key file lives (tabbyAPI/api_tokens.yml for host/WSL2; no key for container) without printing any secrets.
```

</details>

### Calling the API

```bash
curl -fsS http://127.0.0.1:8096/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-EXL3-3.65bpw","messages":[{"role":"user","content":"What does a KV cache store?"}],"max_tokens":400}'
```

Container auth is disabled on localhost. Host and WSL2 installs write a bearer key to `tabbyAPI/api_tokens.yml`.

---

## Models

Measured on a single 16 GB RX 9070 XT (`gfx1201`; RX 9070 shares `gfx1201`) with speculative decoding (DFlash2 or adaptive MTP), vision, and tool calling.

| Model | Context | Code (solo / batched) | Prefill | RAM | Platforms |
|:---|---:|---:|---:|---:|:---|
| **[NemoChonk-Nano-95B](docs/nemochonk.md)** | 128k–256k · 2 slots | **103–129** / **140** (`142–150` at 128k) tok/s | 1,730–2,682 tok/s (`NO_DRAFT` peak) | 32 GB | Linux |
| **[Qwen4-35B-A3B](docs/qwen4.md)** | 256k · 4 slots | **158–180** / **226–252** tok/s | 2,632–3,186 tok/s | 32 GB | Linux |
| **[Qwen4 native 1M](docs/qwen4.md#native-1m-scaling)** | 1M · 1 slot | **98.2** tok/s | 1,880 tok/s | 32 GB | Linux |
| **[Muse-Glimmer-1.5 (3.0 bpw)](docs/glimmer.md)** | 256k · 2 slots | **128.2** / **207.5** tok/s | 1,223–2,133 tok/s | 16 GB | Linux · WSL2 (128k) |
| **[Muse-Glimmer-1.5 (3.5 bpw)](docs/glimmer.md#30-vs-35-bpw)** | 128k · 2 slots | **126.8** / **197.9** tok/s | 1,465–2,023 tok/s | 16 GB | Linux |
| **[Qwen3.8-27B](docs/models.md#qwen38-27b)** | 96k–128k · 3 slots | **~160** / **~195–200** tok/s | 1,100–1,350 tok/s | 16 GB | Linux · WSL2 |
| **[Inkling 2 Mini](docs/models.md#inkling-2-mini)** | 128k · 3 slots | **152.5** / **217.1** tok/s | 2,230–2,499 tok/s | 16 GB | Linux · WSL2 (64k MTP) |

Sharing the GPU with a desktop? Use **Qwen3.8 at 96k**, [offload more Qwen4 experts](docs/qwen4.md#sharing-the-gpu), raise NemoChonk `SPLIT`, or trim [Muse-Glimmer's context](docs/glimmer.md#sharing-the-gpu).

---

## Speedups

Built on patched [ExLlamaV3](https://github.com/turboderp-org/exllamav3) (`v1.7.5`, `603c31c4`) and unmodified [TabbyAPI](https://github.com/theroyallab/tabbyAPI) (`d6c644d`).

Direct ExLlamaV3 A/B on RX 9070 XT + Ryzen 7 9700X (ROCm 7.2, Q4 KV):

| Model | Stock upstream | + RDNA4 & Zen 5 patches | Gain |
|:---|---:|---:|---:|
| **NemoChonk-Nano-95B** (`MTP` decode / `NO_DRAFT` 32k prefill) | 64.8 / 744 tok/s (`v1.7.5`) | **110.8** (`103–129` live) / **2,682** tok/s | **+71%** / **3.60×** |
| **Qwen4-35B-A3B** (`bs=1` / `bs=4`, dynamic) | 107.6 / 149.8 tok/s (`7c6c5b1f`) | **137.5–138.9** / **197.7–209.0** tok/s | **+29%** / **+32%** |
| **Muse-Glimmer-1.5** (`3.5 bpw`, `bs=1` / `bs=2`) | 17.3 / 27.8 tok/s (`7c6c5b1f`) | **83.2** / **118.8–135.2** tok/s | **4.82×** / **4.27×** |

At **native 1M context**, Qwen4 holds **1,880 tok/s** prefill at `1,032k` (~9m 15s, **3/3 needles verbatim**, `0.96 GiB` VRAM free).

<details><summary>What the 28-commit RDNA4 &amp; Zen 5 patch stack adds</summary>

- **GPU roofline kernels (`96–100%` GDDR6 roof, `-40%` launches)** — `gfx12` WMMA multi-row GEMV (integer & half-integer `1.5/2.5/3.5 bpw`), single-launch fused-Hadamard GEMV, native wave32 `exl3_moe_coop` (`565.5 GB/s`), `128×64` Gated DeltaProduct direct scan (`2.81×`), fused `WideResidual` sites & collect+RMSNorm, fused DS3 routing, 32-row graphed `GatedMLP`, and split-decode Q4W tuning.
- **Zen 5 AVX-512 CPU MoE & prefill (`98.6%` DDR5 roof)** — `57.2 GB/s` AVX-512 VBMI wide `m<=8` microkernel, vectorized `clamped_relu2`, persistent NT `StagePool`, `act=6` fused streamed prefill (`3.60×` faster prefill), early CPU-split issue, and global-greedy heterogeneous per-layer GPU/CPU split (`EXL3_MOE_SPLIT_BALANCE=1`).
- **DFlash2 & safety hardening** — NemoChonk `block_readout` / `no_rope_layers` DFlash2 support (plus `4.0 bpw` EXL3 drafter requant: `-1.18 GiB` VRAM, `+19.6%` faster than BF16), bit-exact multi-row fused RMSNorm (`144/144`), abort-safe CPU-split rings & CUDA-memops watchdog, and `721` targeted + `1,161` suite tests green.

</details>

---

## Docs

| Guide | Covers |
|:---|:---|
| [NemoChonk-Nano-95B](docs/nemochonk.md) | #1 quality flagship, `reasoning_effort="low"` guardrail, 3.60× prefill, DFlash2 4.0 bpw |
| [Qwen4](docs/qwen4.md) | 256k daily driver, native 1M scaling, desktop sharing, Radiance comparison |
| [Muse-Glimmer-1.5](docs/glimmer.md) | 3.0 vs 3.5 bpw, benchmarks, 4.82× breakdown |
| [16 GB RAM models](docs/models.md) | Qwen3.8-27B & Inkling 2 Mini tuning, GPQA Diamond |
| [Windows 11 (WSL2)](docs/wsl2.md) | `.wslconfig`, page file & WDDM budgets, Ubuntu 22.04/24.04 benchmarks |
| [Container](container/README.md) · [Open WebUI](serve/open-webui.md) | Docker/Podman flags, storage, image builds, web chat |
| [Troubleshooting](docs/troubleshooting.md) | Host ROCm packages, GPU hang triage (`./triage.sh`), startup fixes |
| [Patches](patches/README.md) · [Measurements](notes/measurements.md) | 28-commit stack, methodology, [benchmarks](bench/README.md), [kernels](kernels/README.md), [log](notes/research-log.md), [reviews](notes/reviews.md) |

<details><summary>Credits and licences</summary>

Independent project, not affiliated with ExLlamaV3, TabbyAPI, DFlash2, Mistral AI, Qwen, Thinking Machines, Meta, ProCreations, RadixArk, Honkware, TensorFold, or aktor-lab.

- [ExLlamaV3](https://github.com/turboderp-org/exllamav3) & patches (MIT), [TabbyAPI](https://github.com/theroyallab/tabbyAPI) (AGPL-3.0), recipes ([LICENSE](LICENSE), MIT), [Qwen effort template](serve/templates/qwen4-effort-aliases.jinja) ([Apache-2.0](serve/templates/LICENSE.qwen4-apache2)), [NemoChonk effort template](serve/templates/nemochonk-low-default.jinja) ([Mistral 5 License](serve/templates/LICENSE.nemochonk-mistral5)).
- Weights keep their own licences: Mistral AI ([NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)), Qwen, Thinking Machines, turboderp, [ProCreations](https://huggingface.co/ProCreations/Qwen4-35B-A3B-EXL3-3.05bpw), [z-lab](https://github.com/z-lab/dflash)/[inco.ai](https://inco.ai/blog/dflash2/), [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), [TensorFold](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2), Meta Superintelligence Labs ([Muse-Glimmer-1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), Apache-2.0), [Honkware](https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-exl3-3.0bpw), and [aktor-lab](https://huggingface.co/aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed).
- Thanks to [Mia's AI Lab](https://github.com/MiaAI-Lab), [Rafa](https://github.com/rafatxf), [Jesse O'Brien](https://github.com/jesseobrien), Theo (for the anti-overthink idea), TensorFold, and HermiG.

</details>
