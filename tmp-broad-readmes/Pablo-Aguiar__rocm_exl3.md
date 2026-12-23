# <img src="doc/cat.png" width="40"> ExLlamaV3 for AMD ROCm, with a built-in chat UI

**Chat with EXL3 models on an AMD Radeon GPU from your browser with one command.** This fork tracks
[turboderp's ExLlamaV3](https://github.com/turboderp-org/exllamav3) **v1.7.5** (`030a1bd4`, native
ROCm backend), keeps **zero C++/HIP diffs** from upstream, and adds a bundled OpenAI-compatible
server, the [llama.cpp](https://github.com/ggml-org/llama.cpp) chat WebUI, and targeted library
hardening verified on RX 7900 XT (`gfx1100`).

```sh
./rocm_tools/exl3_webui/prepare.sh        # once: builds the WebUI (Node.js 22+, a llama.cpp checkout)
python rocm_tools/exl3_server/server.py -m /path/to/models/<model>-exl3 -cs 32768
# chat: http://127.0.0.1:3954    API: http://127.0.0.1:3953/v1
```

<p align="center">
  <img src="doc/webui.png" width="720" alt="The chat UI served by server.py: a coding question answered by Qwen3.8-27B (EXL3, 3.0 bpw) on an RX 7900 XT, reasoning collapsed">
</p>

## Why this fork

- **Server and chat UI start together.** `server.py` launches the llama.cpp WebUI once the model
  loads and stops it on exit. The UI reads model name, context size, and chat template from the
  server automatically; OpenAI clients (SillyTavern, Open WebUI, coding agents) can use
  `/v1/chat/completions` directly.
- **Parsed reasoning and tool calls.** Collapsible reasoning blocks and OpenAI `tool_calls` for
  `<think>` models (Qwen), **Hy4-flash** (`<thought>`), **gpt-oss** (OpenAI Harmony), and
  **Muse-Glimmer** — markup stays out of chat content.
- **Built-in WebUI tools and vision.** Browser tools, workspace-confined file tools, optional MCP
  CORS proxy, image attachments (`-vision`), per-message reasoning budgets (Off / Low / Medium /
  High), and mid-stream reasoning stop.
- **Speculative decoding out of the box.** Model MTP heads (`-mtp`), separate drafters such as
  DFlash (`-dm`), or zero-model context n-grams (`-ngram 2 -dds`).
- **Native v1.7.5 ROCm + library hardening.** Built directly on turboderp's native ROCm backend
  (84 registered architectures, 191 unmodified C++/HIP translation units), plus per-job failure
  isolation, stop/banned-string enforcement across terminal tokens and requeues, cache slot
  ownership guards, and `SIGINT`-safe `RowTable` / `mlock` handling.

If you are on NVIDIA and only need the core library, use
[upstream ExLlamaV3](https://github.com/turboderp-org/exllamav3) directly; this fork keeps
upstream's CUDA path untouched.

## What this fork changes over upstream v1.7.5

**Zero upstream C++/HIP/CUDA files are modified.** Verify directly against the base tag:

```sh
git diff --stat 030a1bd4 -- exllamav3/exllamav3_ext/
# (empty)
```

Only **9 Python files** under `exllamav3/` differ from upstream `v1.7.5` (`030a1bd4`), all
platform-neutral and logged in [`rocm_patches/UPSTREAM_PY_CHANGES.md`](rocm_patches/UPSTREAM_PY_CHANGES.md):

| Area | Files | Change | Record |
|---|---|---|---|
| Non-finite draft scores | `generator/draft_confidence.py`, `generator/generator.py` | Ignore NaN/Inf draft scores (cut window and log) instead of raising | [L-004](docs/changes/local.md#l-004-draft-confidence-ignores-non-finite-scores), [L-045](docs/changes/local.md) |
| Per-job failure isolation | `generator/generator.py` | Contain job-local sampling, filter activation, and worker selection errors without killing other requests | [L-046](docs/changes/local.md), [L-048](docs/changes/local.md) |
| Stop/banned string safety | `generator/job.py` | Enforce stop/banned strings on final tokens and across requeues; defer page publication until checked; hold a split UTF-8 character under long banned-string holds | [L-047](docs/changes/local.md), [L-049](docs/changes/local.md), [L-055](docs/changes/local.md) |
| Cache ownership & validation | `cache/cache.py`, `generator/generator.py`, `generator/async_generator.py` | Generation-checked recurrent slot release, `_owns_cache` guards, and constructor validation before takeover; drafter attached after the argument checks, before any resource (an incompatible SoloSpec/DFlash2 drafter never costs the running generator its cache) | [L-050](docs/changes/local.md), [L-052](docs/changes/local.md) |
| Embedding & `SIGINT` hardening | `modules/embedding.py`, `modules/row_table.py`, `util/memory.py`, `util/sigint.py` | Handle empty multimodal `TableEmbedding` decode (`U == 0`); harden `RowTable` handles and host `mlock` against errors/`SIGINT` | [L-051](docs/changes/local.md) |

**Server defaults that differ from upstream** (the library keeps upstream's; set the variable to get
upstream's behaviour; [`docs/fork/ENV_VARS.md`](docs/fork/ENV_VARS.md) §3): `EXL3_QSA_DEQUANT_TOKENS=0`
(upstream 131072, v1.7.5: its FP16 staging for QSA union prefill took ~1.4 GiB more VRAM at a 253K prompt on
Qwen4-35B-A3B, against ~256 MiB documented upstream; upstream's setting gives faster long prefill on QSA
models where the VRAM allows it), `EXL3_ROCM_HIP_GRAPHS=0`, CPU MoE worker pinning on.

Everything else added by the fork lives in fork-owned directories:
`rocm_tools/exl3_server/`, `rocm_tools/exl3_webui/`, `bench/gate_min.sh`, `tests/test_*.py`, and `docs/`.

## Performance (RX 7900 XT / gfx1100, 20 GB)

Measured on the **v1.7.2** base (2026-12-14). On v1.7.5 the alternating A/B (2026-12-20, TESTING) shows the
same decode and 11–27% faster long prefill on Qwen4-35B-A3B and Qwen3.8-Flash-Next, which need one
more `-mcl` layer for the same free VRAM at 256K. Platform: Linux
(i9-9980XE, 64 GB RAM, ROCm 10.0 pip SDK / HIP 7.15, Python 3.14, torch `2.13.0+rocm10.0.0`,
`EXL3_GRAPHS=0`), alternating A/B runs in isolated processes
([`docs/fork/TESTING.md`](docs/fork/TESTING.md)):

| Model | Served flags | Decode (t/s) | MTP greedy (t/s) | Long prefill (t/s) | Long decode (t/s) | Min free VRAM |
|---|---|---:|---:|---:|---:|---:|
| **Qwen3.8-27B** (3.00 bpw) | `-cs 128000 -cq 4 -pcs 1024 -mtp -ndt 3` (~100K) | 45.4 | 103.6 | 786.1 | 44.0 | 4,684 MiB |
| **Qwen4-35B-A3B** (3.00 bpw) | `-cs 131072 -cq 6 -mcl 24 -mtp -ndt 2 -dds` (~100K) | 65.6 | 88.5 | 1,871.7 | 67.5 | 4,161 MiB |
| **Qwen3.8-Flash-Next** (3.18 bpw) | `-cs 131072 -cq 6 -mcl 45 -mct 18 -pcs 1024 -mtp -ndt 2` (~100K) | 33.5 | 46.3 | 605.6 | 36.2 | 5,303 MiB |
| **Hy4-flash B3** (2.50 bpw) | `-cs 131072 -cq 8 -mcs 475 -mcpa -pcs 3072 -mtp -ndt 2 -dds` (~125K) | 21.5 | 25.9 | 526.4 | 19.5 | 2,738 MiB |

- **vs. official upstream (turboderp):** the same performance. The C++/HIP kernels are identical to
  upstream v1.7.5, and on v1.7.2 the paired comparison (same torch `2.13.0+rocm10.0.0`) landed within
  ±1.6% on all four models. The only difference is a server default changed to leave more VRAM free:
  `EXL3_QSA_DEQUANT_TOKENS=0` (about 1.4 GiB less VRAM at a 253K prompt on Qwen4-35B-A3B, for a somewhat
  slower long prefill on QSA models; set the variable to get upstream's behaviour).
- **vs. legacy `v1.5.3` fork line (`develop` `b5536591`):** +5.3% to +17.1% non-MTP decode, +3.3%
  to +25.5% ~100K decode, and +451 to +1,511 MiB more free VRAM on the three Qwen models.

## Requirements and platform support

| Target | Status | Notes |
|---|---|---|
| **gfx1100** (RX 7900 XT, 20 GB), Linux, ROCm 10.0 pip SDK (HIP 7.15), Python 3.14, torch `2.13.0+rocm10.0.0` | **Hardware-validated** | v1.7.5: gate 8,083 pytest cases + WMMA golden 27/27 + live validation on the three Qwen models, SenseNova Loop, Muse-Glimmer 1.5 and NemoChonk (TESTING) |
| **RDNA3 / RDNA3.5 / RDNA4** (`gfx1101`, `gfx1102`, `gfx1150`, `gfx1151`, `gfx1200`, `gfx1201`) | **Upstream native ROCm (untested here)** | Supported by upstream v1.7.5's ROCm backend; not exercised on hardware by this fork |
| **NVIDIA CUDA** | **Upstream untouched** | C++/CUDA sources are identical to turboderp v1.7.5; see [upstream README](https://github.com/turboderp-org/exllamav3) for CUDA wheels/uv |
| **Windows, multi-GPU TP, RDNA quantization (`convert.py`)** | **Not validated here** | Run conversion on CUDA or verify carefully on your target |

Additional requirements:
- **ROCm:** 10.0 recommended (pip SDK needs no system `/opt/rocm` install); FlashAttention is **not** needed (paged attention uses Triton).
- **Node.js 22+ & local `llama.cpp` checkout:** only needed once to build the bundled WebUI (`prepare.sh`). Without them, `server.py` serves the OpenAI API alone.

## Install

### ROCm 10 pip SDK (recommended)

Everything installs inside a single venv without a system ROCm installation:

```sh
git clone -b develop https://github.com/Pablo-Aguiar/rocm_exl3
cd rocm_exl3
python -m venv .venv && . .venv/bin/activate

# 1. ROCm 10 torch + ROCm devel SDK (hipcc and headers) + Python dependencies
pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1100]==2.13.0+rocm10.0.0"
pip install "rocm[libraries,devel]==10.0.*"
pip install -r requirements_rocm.txt

# 2. Build and install the native C++/HIP extension against the venv's SDK
PYTORCH_ROCM_ARCH=gfx1100 rocm_tools/build_rocm10.sh
```

Replace `gfx1100` with your GPU target (or omit `PYTORCH_ROCM_ARCH` to auto-detect via `rocminfo`).
`build_rocm10.sh` scrubs any system `/opt/rocm` from the environment, runs `rocm-sdk init` if
needed, and installs with `--no-build-isolation` (required so the C++ extension compiles against
the active torch). Pass `-e` to `build_rocm10.sh` for an editable install, and set `MAX_JOBS=8` to
cap parallel `hipcc` memory usage.

### System ROCm install

```sh
# Do NOT use requirements.txt on ROCm: PyPI's torch is the CUDA build.
pip install -r requirements_rocm.txt
pip install --no-build-isolation .
```

### Runtime environment notes

- **HIP graphs:** off by default in `exl3_server` (`EXL3_GRAPHS=0`, `EXL3_ROCM_HIP_GRAPHS=0`). Long
  ROCm 10 serving sessions previously hit memory faults with graphs enabled ([L-002](docs/changes/local.md#l-002-hip-graphs-off-by-default-on-every-runtime)).
- **Expandable segments:** off by default on ROCm (`EXL3_EXPANDABLE_SEGMENTS=1` opts in). Leave unset
  on validated profiles ([R-013](docs/fork/KNOWN_ISSUES.md)).

## Server and WebUI

```sh
# Dense model (Qwen3.8-27B) with MTP and vision
python rocm_tools/exl3_server/server.py -m /path/to/Qwen3.8-27B-exl3 -cs 128000 -cq 4 -pcs 1024 -mtp -ndt 3 -vision

# Large MoE with CPU layer offload (Qwen4-35B-A3B / Qwen3.8-Flash-Next)
python rocm_tools/exl3_server/server.py -m /path/to/Qwen4-35B-A3B-exl3 -cs 131072 -cq 6 -mcl 24 -mtp -ndt 2 -dds -vision

# Hy4-flash with per-layer CPU expert split
python rocm_tools/exl3_server/server.py -m /path/to/Hy4-flash-exl3 -cs 131072 -cq 8 -mcs 475 -mcpa -pcs 3072 -mtp -ndt 2 -dds
```

Common flags (run `python rocm_tools/exl3_server/server.py -h` for the full list):

- **Cache & offload:** `-cs N` (always set — defaults to model max context), `-cq BITS`, `-mcl N`
  (CPU MoE layers), `-mcs N` (per-layer CPU experts), `-mct N` (CPU threads), `-ngr` / `-ngl`
  (n-gram table in RAM / `mlock`ed RAM), `-rs32` (opt into fp32 GDN/KDA state; fp16 is default).
- **Speculative decoding:** `-mtp`, `-dm DIR`, `-ngram N`, `-ndt N`, `-dds`.
- **Server & WebUI:** `-host`, `-port` (default `3953`), `-webui_port` (default `3954`),
  `-no_webui`, `-vision`, `-rf auto|none`, `-chf auto|harmony|glimmer|hy4|plain`,
  `-ntsamp JSON` (sampling overrides when reasoning is off), `-webui_tools all -webui_tools_root DIR`.

Full server endpoint/flag reference: [`rocm_tools/exl3_server/README.md`](rocm_tools/exl3_server/README.md).
WebUI setup and tool guide: [`rocm_tools/exl3_webui/README.en.md`](rocm_tools/exl3_webui/README.en.md)
(Portuguese: [`rocm_tools/exl3_webui/README.md`](rocm_tools/exl3_webui/README.md)).

## Upgrading from the legacy v1.5.3 line

- **`rocm_py` and `EXL3_ROCM_*` switches are gone:** ROCm kernel selection is now handled natively
  by upstream (`exllamav3/util/cuda_flags.py` and `exllamav3_ext/rocm/`). Use `EXL3_GRAPHS=0`
  to control graph capture.
- **GDN/KDA state defaults to `fp16`:** remove the legacy `-rs16` flag from your server command;
  pass `-rs32` only if you want `fp32` recurrent state.
- **`-ngl` is handled natively by the library:** ensure `RLIMIT_MEMLOCK` covers the n-gram table
  before starting (`ulimit -l unlimited` or `LimitMEMLOCK=infinity`).
- **New models supported natively:** **Hy4-flash** (`HYV4FlashForConditionalGeneration`) and
  **Qwen4** (`Qwen4MoeForConditionalGeneration`) work out of the box with `-chf auto`.

## Supported architectures

The package registers all **84 architectures** shipped in upstream ExLlamaV3 **v1.7.5**
(`exllamav3/architecture/architectures.py`). New since v1.7.2: **NemoChonk** (Mistral 5),
**SenseNova Loop** and **Nanbeige 4.3**, plus SoloSpec drafting. NemoChonk (`-mcl 20`) and SenseNova Loop
run on gfx1100 (TESTING; NemoChonk's reasoning and tool-call markup is not parsed by the server yet).

<details>
<summary>Full architecture table (v1.7.5)</summary>

| Model family | HF architecture | Multimodal | Notes |
|---|---|:---:|---|
| **AFM** | `ArceeForCausalLM` | | |
| **AfMoE** | `AfmoeForCausalLM` | | |
| **Apertus** | `ApertursForCausalLM` | | |
| **Command-R** etc. | `CohereForCausalLM` | | |
| **Command-A**, **Command-R+** etc. | `Cohere2ForCausalLM` | | |
| **DeciLM**, **Nemotron** | `DeciLMForCausalLM` | | |
| **Deepseek V3** | `DeepseekV3ForCausalLM` | | |
| **Deepseek V4** | `DeepseekV4ForCausalLM` | ✓ | |
| **dots.llm1** | `Dots1ForCausalLM` | | |
| **ERNIE 4.5** | `Ernie4_5_ForCausalLM`<br>`Ernie4_5_MoeForCausalLM` | | |
| **EXAONE 4.0** | `Exaone4ForCausalLM` | | |
| **Gemma 2** | `Gemma2ForCausalLM` | | |
| **Gemma 3** | `Gemma3ForCausalLM`<br>`Gemma3ForConditionalGeneration` | ✓ | |
| **Gemma 4** | `Gemma4ForConditionalGeneration`<br>`Gemma4UnifiedForConditionalGeneration` | ✓ | E2B/E4B unsupported |
| **GLM 4**, **GLM 4.6**, etc. | `Glm4ForCausalLM`<br>`Glm4MoeForCausalLM` | | |
| **GLM 4.1V**, **GLM 4.5V** | `Glm4vForConditionalGeneration`<br>`Glm4vMoeForConditionalGeneration` | ✓ | |
| **GLM 4.7 Flash** | `Glm4MoeLiteForCausalLM` | | |
| **GLM 5.2** | `GlmMoeDsaForCausalLM` | | |
| **GLM 5.3-Flash** | `Glm5NextForConditionalGeneration` | ✓ | |
| **GPT-OSS** | `GptOssForCausalLM` | | |
| **HyperCLOVAX** | `HyperCLOVAXForCausalLM`<br>`HCXVisionV2ForCausalLM` | ✓ | |
| **Hy3** | `HYV3ForCausalLM` | | |
| **Hy4 flash** | `HYV4FlashForConditionalGeneration` | | Text only |
| **Inkling 2** | `Inkling2LoopForConditionalGeneration` | ✓ | |
| **IQuest-Coder** | `IQuestCoderForCausalLM` | | |
| **Kimi Linear** | `KimiLinearForCausalLM` | | |
| **Ling 3.x** | `BailingMoeV3ForCausalLM` | | |
| **Laguna 2.1** | `LagunaForCausalLM` | | |
| **LFM 2.5**, **LFM2.5-VL** | `Lfm2ForCausalLM`<br>`Lfm2MoeForCausalLM`<br>`Lfm2VlForConditionalGeneration` | ✓ | |
| **LFM 3**, **LFM3-VL** | `Lfm3ForCausalLM`<br>`Lfm3VlForConditionalGeneration` | ✓ | |
| **Llama 1/2/3**, **3.1-Nemotron** etc. | `LlamaForCausalLM` | | |
| **MiMo-RL** | `MiMoForCausalLM` | | |
| **MiMo-V2.6-Flash** | `MiMoV2ForCausalLM` | ✓ | No audio |
| **MiniMax-M2** | `MiniMaxM2ForCausalLM` | | |
| **Mistral**, **Ministral 3**, **Mistral-4** etc. | `MistralForCausalLM`<br>`Mistral3ForConditionalGeneration` | ✓ | |
| **Mixtral** | `MixtralForCausalLM` | | |
| **Nanbeige 4.3** | `NanbeigeForCausalLM` | | |
| **NemoChonk** (Mistral 5) | `NemoChonkForConditionalGeneration` | ✓ | MTP head |
| **NemotronH**, **Nemotron-3 Nano/Super** | `NemotronHForCausalLM` | | |
| **Nemotron 3.5 Bolt**, **Nemotron 3.5 Super VL** | `NemotronH_Omni_Reasoning_V3` | ✓ | Image and video input |
| **Olmo 3.1** | `Olmo3ForCausalLM` | | |
| **Olmo-Hybrid** | `OlmoHybridForCausalLM` | | |
| **Phi3**, **Phi4** | `Phi3ForCausalLM` | | |
| **Qwen 2**, **Qwen 2.5**, **Qwen 2.5 VL** | `Qwen2ForCausalLM`<br>`Qwen2_5_VLForConditionalGeneration` | ✓ | |
| **Qwen 3** | `Qwen3ForCausalLM`<br>`Qwen3MoeForCausalLM` | | |
| **Qwen 3-Next** | `Qwen3NextForCausalLM` | | |
| **Qwen 3-VL** | `Qwen3VLForConditionalGeneration` | ✓ | |
| **Qwen 3-VL MoE** | `Qwen3VLMoeForConditionalGeneration` | ✓ | |
| **Qwen 3.5** | `Qwen3_5ForConditionalGeneration` | ✓ | |
| **Qwen 3.5 MoE** | `Qwen3_5MoeForConditionalGeneration` | ✓ | |
| **Qwen 3.8-Flash-Next** | `Qwen4ExpForConditionalGeneration` | ✓ | |
| **Qwen 4 / Qwen 4 MoE** | `Qwen4ForCausalLM`, `Qwen4MoeForConditionalGeneration`<br>`Qwen4VLForConditionalGeneration`, `Qwen4MoeVLForConditionalGeneration` | ✓ | |
| **Seed-OSS** | `SeedOssForCausalLM` | | |
| **SenseNova Loop** | `SenseNovaLoopForConditionalGeneration` | ✓ | |
| **SmolLM** | `SmolLM3ForCausalLM` | | |
| **SolarOpen** | `SolarOpenForCausalLM` | | |
| **Step 3.5 Flash** | `Step3p5ForCausalLM` | | |
| **Step 3.7 Flash** | `Step3p7ForConditionalGeneration` | ✓ | |

</details>

## Documentation

- **Documentation index:** [`docs/README.md`](docs/README.md)
- **Release notes:** [`docs/fork/RELEASE_NOTES.md`](docs/fork/RELEASE_NOTES.md)
- **Testing & validation results:** [`docs/fork/TESTING.md`](docs/fork/TESTING.md) (`bench/gate_min.sh` runs tiers 1–4)
- **Known issues & limitations:** [`docs/fork/KNOWN_ISSUES.md`](docs/fork/KNOWN_ISSUES.md)
- **Upstream Python delta:** [`rocm_patches/UPSTREAM_PY_CHANGES.md`](rocm_patches/UPSTREAM_PY_CHANGES.md)
- **Change records:** [`docs/changes/local.md`](docs/changes/local.md)
- **Upstream EXL3 guides:** [`doc/convert.md`](doc/convert.md), [`doc/optimize.md`](doc/optimize.md), [`doc/env_vars.md`](doc/env_vars.md)

## License and acknowledgements

MIT, matching upstream ExLlamaV3 ([`LICENSE`](LICENSE), copyright turboderp). Third-party
components in the tree retain their own MIT licenses:

| Component | Path | License |
|---|---|---|
| `rocm_wmma_gemm` (Adel Johar), vendored | `exllamav3/exllamav3_ext/rocm/vendor/rocm_wmma_gemm/` | [MIT](exllamav3/exllamav3_ext/rocm/vendor/rocm_wmma_gemm/LICENSE) |
| Flash Linear Attention, vendored | `exllamav3/vendor/fla/` | [MIT](exllamav3/vendor/fla/LICENSE) |
| llama.cpp WebUI (ggml authors), built by `prepare.sh` | `rocm_tools/exl3_webui/` | [MIT](rocm_tools/exl3_webui/LICENSE.llama.cpp) |

Built on [ExLlamaV3](https://github.com/turboderp-org/exllamav3) by turboderp,
[CarouselAether/rocm_exl3](https://github.com/CarouselAether/rocm_exl3) (origin of this fork's
ROCm tooling, benchmarks, and server), [llama.cpp](https://github.com/ggml-org/llama.cpp),
`rocm_wmma_gemm`, [Flash Linear Attention](https://github.com/fla-org/flash-linear-attention),
[PyTorch](https://github.com/pytorch/pytorch), [QTIP](https://github.com/Cornell-RelaxML/qtip),
and [Marlin](https://github.com/IST-DASLab/marlin).
