<p align="center">
  <img src="docs/assets/logo.svg" alt="PreonStar logo" width="220">
</p>

# PreonStar

[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE)
![Platform: Linux](https://img.shields.io/badge/platform-Linux-lightgrey.svg)
![GPU: AMD BC-250 / Vulkan](https://img.shields.io/badge/GPU-BC--250%20Vulkan-red.svg)
![Language: C99](https://img.shields.io/badge/language-C99-555.svg)

> PreonStar is a fork of [**q36 (QuarkStar)**](https://github.com/Ninnix/q36) by
> Ninnix. See [Lineage and acknowledgements](#lineage-and-acknowledgements).

PreonStar is an inference engine in plain C99. It runs a 35B-parameter
mixture-of-experts model on a $150 AMD BC-250 mini-PC (16 GB unified memory,
Vulkan/RADV). When a model does not fit in memory, it streams experts from disk.

## Why

A 35B-parameter mixture-of-experts model normally wants a datacenter GPU or a
24 GB consumer card. PreonStar runs one on a $150 AMD BC-250 with 16 GB of
shared memory, and streams experts from disk when the weights do not fit. It is
for people who want to run a 35B model on one cheap board and would rather read
C than install a framework.

- **$150 board, 16 GB unified memory** instead of a 24 GB GPU
- **35B parameters, about 3B active** per token
- **Plain C99 on Vulkan/RADV**, with no Python or framework in the hot path

<details>
<summary>Contents</summary>

- [Why](#why)
- [Speed on one BC-250](#speed-on-one-bc-250)
- [What you get](#what-you-get)
- [Supported runtimes](#supported-runtimes)
- [Requirements](#requirements)
- [Quickstart](#quickstart)
- [Configuration](#configuration)
- [Performance](#performance)
- [Fitting in 16 GB](#fitting-in-16-gb)
- [Project layout](#project-layout)
- [Documentation](#documentation)
- [Status](#status)
- [Lineage and acknowledgements](#lineage-and-acknowledgements)
- [License](#license)

</details>

It runs these model families:

| Model | What it is |
|---|---|
| **Qwen4-35B-A3B** (BCQ & GGUF) | Hybrid GatedDeltaNet + QSA sparse-attention MoE (3B active, 1M ctx, MTP + vision) |
| Sage (e.g. Sage-A1.5) | Finetune of **Qwen3.6-35B-A3B** (MoE, 3B active) |
| Axion-1.0-35B | Finetune of **Qwen3.6-35B-A3B** (MoE, 3B active) |
| Swift-1.5 | Finetune of **Qwen3.8-27B** (dense) |
| **Inkling-2-Mini** (BCQ & GGUF) | Thinking Machines' `inkling2_loop` model, not based on Qwen |

Sage and Axion use the Qwen3.6-35B-A3B code path, so anything that holds for
Qwen3.6-35B-A3B holds for them too.

The repository builds a CLI, an HTTP server that speaks the OpenAI and Anthropic
APIs, a coding agent, a benchmark harness, and an evaluation runner. The hot
path has no Python and no framework. `make` is the whole build system.

## Speed on one BC-250

Measured on one AMD BC-250 (16 GB UMA, RADV, GPU governor active) with
`p36-bench` (2048-token prefill, greedy decode). Qwen4-35B-A3B BCQ v3.0 decode
was measured 2026-12-10, and its prefill 2026-12-07 with default `chunk=1024`.
Sage is from 2026-11-24. Inkling-2-Mini was refreshed 2026-12-02 with default
`Q4_1` KV. `chunk=2048` uses `P36_VK_PREFILL_CHUNK_UNSAFE=1`.

| Model | Prefill (`chunk=1024` / `2048`) | Decode (1-slot) | Decode (MTP / 4× concurrent) |
|---|---:|---:|---:|
| **Qwen4-35B-A3B, BCQ-M** *(2026-12-21, SealKV K4V2 64K)* | **957–1,045 t/s** *(974–1,191 MTP off)* | **105.3 t/s** | **194.2–197.6 t/s** *(greedy)* / **149.0 med, 152.6 mean** *(chat)* |
| **Qwen4-35B-A3B, BCQ v3.0** *(2026-12-10)* | **1,222 t/s** *(961 @ 31K)* | **94.2 t/s** | **143.6 t/s** *(MTP 1-slot, 2K. 117–134 @ 24K–31K on v1.0)* |
| Sage-A1.5 (Qwen3.6-35B-A3B finetune), APEX-I-NanoPlus | ~1,000 t/s | 118 t/s | — |
| Inkling-2-Mini, APEX-I-NanoPlus | 799 / **827 t/s** | **85.4 t/s** | **126–127 t/s** *(4× concurrent)* |
| Inkling-2-Mini, APEX-I-MiniPlus | 775 / **848 t/s** | **83.2 t/s** | — |
| Inkling-2-Mini, MiniPlus-R2 | 793 / **859 t/s** | **78.9 t/s** | **121.5 t/s** *(4× concurrent)* |

> **Recommended quants:** Start with PreonStar's native **BCQ** quants on
> [huggingface.co/Trecto](https://huggingface.co/Trecto), built for the 16 GB
> BC-250 with [bcq-quant](https://github.com/Trecto34/bcq-quant). They load
> as-is with no conversion step and use the engine's tuned Vulkan kernels.

On the same board, the `llama.cpp` Inkling-2 fork decodes Inkling-2-Mini at
47.1 t/s. PreonStar measured 77.1 t/s under the same `tg128` conditions (see
[Performance](#performance)). The cost is generality. PreonStar targets one
board and a few model families, with kernels tuned for each.

[Quickstart](#quickstart) | [Documentation](docs/README.md) | [Benchmarks](docs/benchmarks.md) | [Status](#status)

## What you get

- **Qwen4-35B-A3B** (native Vulkan **BCQ** directory format and GGUF) with
  GatedDeltaNet + QSA sparse attention, FlashHead, MTP speculative decoding,
  and vision. Also **Qwen3.6-35B-A3B** (35B total, ~3B active), dense
  **Qwen3.8-27B**, and **Inkling-2-Mini** (`inkling2_loop`, 24 physical and 48
  looped logical layers), resident or streamed from disk.
- An interactive CLI, an HTTP server with OpenAI and Anthropic wire formats, a
  native coding agent, and a batch evaluation harness. The server supports
  OpenAI `response_format` JSON mode (`json_object`, non-strict `json_schema`,
  and strict `json_schema` with a supported subset enforced byte-by-byte while
  MTP speculative decoding stays enabled — see
  [docs/server.md](docs/server.md#structured-output-response_format)) and caps
  image tokens per server (`--image-max-tokens`) and per request
  (`image_max_tokens`).
- `p36-perplexity` for perplexity and for KL divergence against a saved
  reference run (`--kld-save` / `--kld-base`, the llama.cpp method).
- Kernels tuned and measured on the AMD BC-250 (gfx1013, Vulkan/RADV). Other
  Vulkan 1.1 devices run through generic fallbacks, which are untuned and
  unvalidated. GPUs with 32-lane subgroups (e.g. NVIDIA) load a separate wave32
  shader set.
- Experimental distributed inference (`p36-stage`): Inkling-2-Mini split over
  two machines, see [distributed-inference.md](docs/distributed-inference.md).
  Qwen4 BCQ stages are merged but not documented yet. Neither is part of the
  release gates. A single-board run never touches this code.

## Supported runtimes

| Backend | Platform | Status |
|---|---|---|
| Vulkan | Linux, Vulkan 1.1+ | Production path. The BC-250 fast path is selected by device ID |
| CPU | Any C99 platform | Reference and debugging runtime |

Windows and macOS are not build targets.

`make` produces seven binaries: `p36`, `p36-server`, `p36-agent`, `p36-bench`,
`p36-eval`, `p36-stage` and `p36_test`. `make p36-perplexity` builds the
perplexity and KL tool.

## Requirements

- Linux, a C99 compiler, GNU `make`.
- 16 GB of memory to keep the default model resident. 8 GB works with SSD
  streaming.
- `glslang-tools` (or `glslc`) to compile the Vulkan shaders.
- A Vulkan driver with shader `float64` and `int64`. The engine probes subgroup
  arithmetic, 16-bit storage, and native `float16` at runtime and falls back
  when they are missing. See [backends.md](docs/backends.md).
- On the BC-250: a recent Mesa/RADV, a 512 MB UMA split, and a GPU governor to
  hold clocks. Setup steps are in [docs/hardware/bc250.md](docs/hardware/bc250.md).

## Quickstart

Prebuilt Linux x86-64 binaries are on the
[Releases](https://github.com/Trecto34/PreonStar/releases) page. They need glibc 2.35 or newer (Debian 12,
Ubuntu 22.04 and newer), a CPU with AVX2 (`x86-64-v3`), the Vulkan loader, and Mesa RADV. They are
validated on the BC-250 only. Unpack, check, and download a model into the same folder:

```sh
tar xzf preonstar-*-linux-x86_64.tar.gz && cd preonstar-*-linux-x86_64
sha256sum -c SHA256SUMS && ./p36 --version
./download_model.sh q2-imatrix
```

The binaries load their shaders from `vulkan/` next to them, so the folder can live anywhere.

To build from source on Debian/Ubuntu, install the toolchain, build, check the host, and download a model:

```sh
sudo apt-get update && sudo apt-get install -y build-essential glslang-tools libvulkan-dev
git clone https://github.com/Trecto34/PreonStar.git && cd PreonStar
make -j"$(nproc)" && ./p36 --doctor
./scripts/download_model.sh qwen4-bcq    # or inkling2-bcq, or q2-imatrix (10 GB GGUF)
```

`make` builds for Vulkan with runtime capability detection.
`make vulkan-bc250` builds the same code with a BC-250 device check. Arch and Fedora
equivalents are in
[docs/hardware/bc250.md](docs/hardware/bc250.md#1-install-linux-and-radv). The
default model is Qwen3.6-35B-A3B, about 10 GB.

Downloads with a published SHA-256 (27b, the vision projectors) are checked for
exact size and hash, including existing files. A mismatch stops the script and
keeps the file for inspection. Other targets print a warning and are not
verified. Requires `sha256sum` or `shasum`.

Run it:

```sh
./p36 -p "Explain Redis streams in one paragraph."

# Check memory fit before loading onto GPU:
./p36-server --config docs/preonstar.example.toml --profile qwen4-fast --plan

./p36-server --config docs/preonstar.example.toml --profile qwen4-fast

./p36-agent
```

Check the build without a model or a GPU:

```sh
make check
```

Install system-wide. The binaries and shaders go to `$PREFIX/lib/preonstar`,
with symlinks in `$PREFIX/bin`. Build first so nothing compiles as root:

```sh
make -j"$(nproc)" all p36-perplexity
sudo make install                  # PREFIX=/usr/local by default; DESTDIR= for packaging
```

On Arch, [tools/packaging/aur/preonstar-git](tools/packaging/aur/preonstar-git/PKGBUILD)
builds and installs a package from `main`:

```sh
cd tools/packaging/aur/preonstar-git && makepkg -si
```

## Configuration

These flags cover most use. The rest are in
[configuration.md](docs/configuration.md).

| Flag | Use |
|---|---|
| `-m, --model PATH` | Model file (`.gguf`) or BCQ model directory. Defaults to the q2 imatrix download |
| `--ctx N\|auto` | Context window in tokens, or `auto` to pick the max safe context from `MemAvailable` |
| `--config FILE` / `--profile NAME` | Load server defaults and `[profile.NAME]` from a TOML file (see [preonstar.example.toml](docs/preonstar.example.toml)) |
| `--plan` | Print dry-run memory and config plan (weights, KV, scratch, verdict, max safe `--ctx`) and exit without GPU init |
| `--doctor` (`p36`) | Zero-model preflight check of host CPU, RAM, disk, `glslangValidator`, Vulkan, BC-250 governor, shaders, and models |
| `--vision FILE` | Multimodal projector GGUF (e.g. `mmproj-Qwen4-35B-A3B-Q8_0.gguf`) |
| `--image-max-tokens N` | Server image token cap, 1..16384 (one token = 32x32 px, default 4096). Larger images are downscaled. A request can lower it with `image_max_tokens` |
| `--mtp-draft N` | Qwen4 MTP speculative draft depth (recommended: `5` with `--mtp-margin 1.0`) |
| `--ssd-streaming` | Stream experts from disk instead of keeping them resident |
| `-ctk` / `-ctv` | Qwen KV cache types: `f16`, `q8_0`, `q4_0` (GPU default `q8_0` / `q4_0`); `sealkv4` / `sealkv2` for the compressed [SealKV](docs/sealkv.md) cache (Qwen4, Vulkan, set both flags). Inkling-2 defaults to affine `Q4_1` KV (`P36_INK_KV_Q8=1` or `P36_INK_KV_F16=1` to override) |
| `--backend` | `vulkan` or `cpu` |
| `P36_POWER_HINT` (env) | BC-250 CPU power hint: `auto` (default), `off`, `listener` or `sysfs`. `listener` sends UDP `ACTIVE <inst> <seq>` / `IDLE <inst>` to 127.0.0.1:47800 (`P36_POWER_HINT_PORT`). `sysfs` sets the cpufreq governor to `performance` while busy and restores it after `P36_POWER_HINT_IDLE_S` (default 60) seconds idle. `auto` uses the listener if one is bound, else does nothing. Governors are only written with an explicit `sysfs` |
| `--kv-disk-dir DIR` | Persist the KV cache so restarts skip prefill |
| `--auto` | Hardware-aware planner: probes RAM/VRAM/GPU features and picks KV type, `--prefill-chunk`, `--mtp-draft` and `--ctx`, printed like `--plan`; explicit flags stay authoritative |
| `--ram-kv-pool-mib N` | RAM pool of up to 2 immutable pinned system+tools prefix-KV snapshots shared across `--batched-session` slots (keyed on model+KV type+exact prefix tokens; accounted in `--plan`/`--ctx auto`) |
| `--expert-profile FILE` | Opt-in per-layer routed-expert histogram (JSON dump on exit + `GET /expert-profile`) for offline bcq-quant bit-allocation/pruning recipes — see [docs/expert-profiling.md](docs/expert-profiling.md) |

Hardware-specific flags (prefill chunk width, cache sizing, CU occupancy hints)
are documented with the backend they affect.

### llama.cpp drop-in (optional)

`make llama-compat` builds `compat/llama-server`, so UIs that run a llama.cpp
folder (Unsloth Studio and others) can run `p36-server` instead. BCQ models load
through a small pointer GGUF (`scripts/bcq_gguf_pointer.py`). Setup, the flag
mapping, and the limits are in [docs/llama-compat.md](docs/llama-compat.md).

## Performance

All numbers come from one BC-250 (16 GB UMA, RADV) with greedy decoding and a
Q8_0 K / Q4_0 V cache unless stated. They need
`systemctl is-active cyan-skillfish-governor-smu` to print `active`. With the
governor stopped, the same build reads 20 to 28% slower.

Results from 2026-11-24 (`p36-bench`, 2048-token prefill chunks, 128 generated
tokens). The figures come from the 2048-token prefill that takes the context
from 2048 to 4096. In a fresh process, the first prefill runs while MoE expert
pages are still loading from SSD. On Sage it reads about 450 to 550 t/s.

| Model (APEX-I quant) | Base | Prefill (warm, 2048 tok) | Decode tg128 @ 4k |
|---|---|---:|---:|
| Sage-A1.5 NanoPlus-V2.1 *(2026-11-24)* | Qwen3.6-35B-A3B finetune | **985-1105 t/s** | **118.2 t/s** |
| Inkling-2-Mini NanoPlus-V2.1 *(2026-12-02, `Q4_1` KV)* | Inkling-2-Mini | **772 / 810 t/s** *(chunk 1024 / 2048)* | **85.1 t/s** |
| Inkling-2-Mini MiniPlus-V2.1 *(2026-12-02, `Q4_1` KV)* | Inkling-2-Mini | **715 / 815 t/s** *(chunk 1024 / 2048)* | **82.6 t/s** |

Axion-1.0-35B (Qwen3.6-35B-A3B finetune) at ctx 1024, 64 generated tokens,
decodes at 111.78 t/s. That is up from about 103.9 at the start of the
2026-11-20 decode-kernel sprint. Every step was bit-identical. See [docs/ROADMAP.md](docs/ROADMAP.md) and the
kernel ledger in
[docs/research/karpathy/AlreadyTried.md](docs/research/karpathy/AlreadyTried.md).

### Qwen4-35B-A3B (BCQ native format)

**BCQ** (BC-250 quantization) is a mixed-codec weight format built for this
board, not a GGUF mix. PreonStar runs it with dedicated Vulkan shaders
(`vulkan/bcq_*.comp`, `src/vulkan/vk_16_bcq.inc`). The first Qwen4 BCQ quant is
[**Qwen4-35B-A3B-BCQ**](https://huggingface.co/Trecto/Qwen4-35B-A3B-BCQ), now at
**v3.0**. It uses build `v4a-cal4a-u8-hb995ml995` and needs this repo at
`4882b3d`+ / tag `bcq-v3.0`. `--revision v2.0` and `v1.0` stay available for
older builds. The other Qwen4 BCQ quants are
[Qwen4-35B-A3B-Unbound-BCQ](https://huggingface.co/Trecto/Qwen4-35B-A3B-Unbound-BCQ),
[Swift-Qwen4-35B-A3B-BCQ](https://huggingface.co/Trecto/Swift-Qwen4-35B-A3B-BCQ),
[ThinkingCap-Qwen4-35B-A3B-BCQ](https://huggingface.co/Trecto/ThinkingCap-Qwen4-35B-A3B-BCQ),
and
[Fable-5-Coding-Distilled-BCQ](https://huggingface.co/Trecto/Qwen4-35B-A3B-Fable-5-Coding-Distilled-BCQ).
Sizes and runtime requirements are in
[docs/models.md](docs/models.md#bcq-quants). The quantizer, its decisions, and
its receipts are in [**bcq-quant**](https://github.com/Trecto34/bcq-quant).

| Release | Build | GPU weights | eval6 assistant KL (`p36`) | Decode 2K, MTP off / on |
|---|---|---:|---:|---:|
| v1.0 | `short-v3` (fp16 expert scales) | 11.97 GiB | 0.0685 | 93–103 / 135–143 t/s |
| v2.0 | `v4a-cal4a-u8` (u8 expert scales, cal4a calibration) | 11.98 GiB | 0.0655 | 90.1 / 133.4 t/s |
| **v3.0** | `…-u8-hb995ml995` (frequency-bucketed `lm_head`) | **11.80 GiB** | **0.0655** | **94.2 / 143.6 t/s** |

The v2.0 and v3.0 decode numbers are one interleaved A/B on the same binary and
day. The v1.0 range comes from earlier runs, so compare it loosely.

Each MoE expert gets a codec by routing importance. Cold and warm experts use
2D pair vector quantization (`pv2` 2.125 bpw, `pv25` 2.625 bpw, decoded
straight into `f16vec2`). Hot experts use `nf4b` (4.125 bpw). The sensitive
trunk stays at `q6r` (6.125 bpw, GatedDeltaNet) and `q8r` (8.125 bpw, attention,
router, shared expert). Experts are Walsh-Hadamard rotated and GPTQ-calibrated.
A knapsack allocator spends the bit budget where it lowers KL divergence most.
Routed experts average ~2.7 bpw, with u8 group scales and an f16 row
super-scale since v2.0. Weights are stored in a directory (`bcq.json` manifest
+ `safetensors` payloads) in the wave-coalesced XCOAL layout. Next to it are a
CPU-`mmap`'d 10.13 GiB Q4 per-layer n-gram embedding (PLE) table and an optional
MTP speculative draft head. GPU residency is `11.80 GiB` without MTP and
`~12.05 GiB` with MTP, plus `586 MiB` for `mmproj-Qwen4-35B-A3B-Q8_0.gguf` vision.

Since v3.0 the output head is **frequency-bucketed**. The 72,700 vocab rows
that carry 99.5 % of the probability mass on English/code (eval6) and on a
20-language calibration set stay `q8r`. The other 175,620 rows are `nf4b`.
That cuts the head from 492.6 to 322.0 MiB (−171 MiB), adding +4.5 % to decode
and +7.7 % with MTP. It does not change eval6 KL. On held-out text in seven
languages (pt/es/zh/ja/ru/ar/ko), KL vs v2.0 is 0.0021, with 99.2 % top-1
agreement. To keep more rows at 8-bit for heavy CJK use, rebuild the head with
`tools/gguf-tools/bcq_pack_head_bucket.py` (about 2 minutes. See
[docs/roadmap/bcq-quant.md](docs/roadmap/bcq-quant.md) §8.2).

It is not lossless. On eval6 (six domains, BF16 teacher, top-4096), v3.0's
assistant-turn tokens score **KL 0.0655, top-1 92.81 %, top-5 99.75 %** in the
`p36` runtime. Over all raw text (code, prose, and tool schemas included), they
score KL 0.320 and top-1 86.6 %.

v1.0 (`short-v3`) vs `Qwen4-35B-A3B-VAL-APEX-NanoPlus-V3` GGUF (~12.0 GiB) at
the same GPU footprint:

- **WikiText-2 PPL:** **6.9547** vs 7.4121 (**-6.2%** better)
- **`p36-eval --suite hard-smoke`:** **7/12** vs 5/12
- **Long-context needle retrieval:** verbatim PASS at **31K** (MTP off and on),
  **41K**, and **123K**

Measured 2026-12-07 on v1.0 (`short-v3`) on one BC-250 (default
`prefill_chunk=1024`, `Q8_0`/`Q4_0` KV, governor active). v3.0 decodes faster at
2K (table above). Its longer contexts were not re-measured. Full ledger in
[docs/roadmap/bcq-quant.md](docs/roadmap/bcq-quant.md) and
[tests/bcq_bench/RESULTS.md](tests/bcq_bench/RESULTS.md):

| Workload | Prefill | Decode (MTP off) | Decode (MTP `--mtp-draft 5 --mtp-margin 1.0`) |
|---|---:|---:|---:|
| `2K` (`p36-bench`, warm) | **1,221.7 t/s** | **93.3–103 t/s** | **135–143 t/s** *(short)* |
| `4K` (`p36-bench`) | **1,018.1 t/s** | **93.2 t/s** | — |
| `6K` (`p36-bench`) | **1,009.7 t/s** | **91.8 t/s** | — |
| `8K` (`p36-bench`) | **979.2 t/s** | **91.7 t/s** | — |
| `24K` (`p36-server` needle) | — | **~90 t/s** | **117–128 t/s** |
| `31K` (`p36-server` needle, PASS) | **960.7 t/s** *(840.5 MTP on)* | **91.0 t/s** | **133.9 t/s** |

Measured 2026-12-21 on **Qwen4-35B-A3B BCQ-M** (`unbound14-bcq-m`, 64K SealKV
K4V2, `--prefill-chunk 1024 --mtp-draft 5 --mtp-margin 1.0`, governor active)
after the Rounds 1–5 BCQ decode & MTP kernel pass (`pv3` 64-entry codebook in
LDS, `f16vec2` on `BM=2/4/8` ALU-bound dense/HC kernels, bit-exact `M=2..4` GPU
routed-expert deduplication fused with `router_topk` + `-DU8_SC` specialization,
fused `vec4 + subgroupAdd` `qwen4_hc_combine_norm`, coalesced `M<=4`
GatedDeltaNet, and dynamic script-masked MTP draft head). See
[tests/bcq_bench/RESULTS.md](tests/bcq_bench/RESULTS.md) for the full ledger:

| Workload | Baseline (`c98deb8`) | Optimized (`final_r5`) | Gain |
|---|---:|---:|---:|
| Sampled chat MTP (`6×256`, temp `0.6`, top-p `0.95`, top-k `20`) | 126.5 med / 128.0 mean | **149.0 med / 152.6 mean** *(0 loops)* | **+17.8% / +19.2%** |
| Greedy MTP (`2K`, `p36-bench`, `n=128`) | 167.4 t/s | **194.2 t/s** *(R4: 196.3; R3: 197.6)* | **+16.0%** *(+18.0% peak)* |
| Plain `M=1` decode (guard) | 99.4 t/s | **105.3 t/s** *(105.2–106.1)* | **+6.0%** |
| Decode GPU `total_ms` (`p36-bench`, `n=128`) | 748.7 ms | **630.3 ms** *(−2,881 barriers vs R4)* | **−15.8%** |
| Prefill `2K` (MTP on / off) | 1,001 / 1,175 t/s | **957 / 974 t/s** *(R4: 996 / 1,191; R3: 1,045 / 1,176)* | −4.5% / −17.2% *(host/run var)* |
| Startup (`p36-server` cold to ready) | 23.1 s | **21.1 s** | **−2.0 s** |
| `43K` 3-needle retrieval (MTP on, SealKV K4V2) | — | **3/3 exact** *(R4: 42.1 s, 405 MiB free)* | PASS (R4) |

### Inkling-2-Mini (`inkling2_loop`)

PreonStar runs Thinking Machines' `inkling2_loop` models with dedicated Vulkan
shaders (`vulkan/inkling2_*.comp`). It reads both the APEX-I and the upstream
`llama.cpp` PR #32695 loop-controller tensor layouts, including `Q5_0` and
`IQ4_NL` MoE down projections. The BCQ pack is
[**Inkling-2-Mini-BCQ**](https://huggingface.co/Trecto/Inkling-2-Mini-BCQ)
(11.63 GiB GPU-resident, with the Adaptive-Harmonic Orbit-2 sidecar bundled).
Earlier measurements on the BC-250 (greedy, `p36-bench`, `n=128`, default
`prefill_chunk=1024`):

| Model / Engine | GGUF Size | `pp1024` (warm) | `tg128 @ 512` | `tg128 @ 1k` | `tg128 @ 2k` | `6.5K` Needle *(pp / tg)* | Safe Max Context *(14 GiB RAM)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| `llama-inkling2` `UD-IQ3_XXS` *(ref)* | n/a | 421.5 t/s | 47.1 t/s | n/a | n/a | n/a | n/a |
| **PreonStar NanoPlus-V2.1** | 10.23 GiB | **655.4 t/s** | **77.1 t/s** | **77.1 t/s** | **76.9 t/s** | n/a | **~64K to 96K** *(32 KiB/tok)* |
| **PreonStar MiniPlus-V2.1** | 12.09 GiB | **634.3 t/s** | **75.4 t/s** | **75.4 t/s** | **75.1 t/s** | **582.6 / 66.5 t/s** | **~32K** *(32 KiB/tok, F16 KV)* |

Two later November commits (`5c08a39` MoE expert upload re-layout, +4.7%
MiniPlus decode. `18648e8` long-context attention prefill, +4%) were followed
by the 2026-12-01..02 Inkling-2-Mini kernel & KV sprint (`c8ac8f8`..`08b0010`).
The sprint added specialized `dense_q6k_mmq`/`dense_q6k_decode` and token-packed
wave32 `matmul_q8_0_mm_f16`. It made affine `Q4_1` KV cache the default
(`-41.2%` KV VRAM vs `Q8`, `-68.8%` vs `F16`). It added 32-token contiguous
per-head KV blocks (`blk32`), `far_split`, packed-f16 `kvq4_h`, `4.6 KB` LDS,
and `wave32` decode attention (`-27.5%` 32k kernel, marginal 16k→32k bandwidth
`158 → 265 GB/s`). It also added `BQ=16` (`512`-thread, `64` VGPR, `1,024`
threads/CU) prefill attention (`-7.2%` to `-9.1%` kernel).

Measured 2026-12-02 on one BC-250 (`MiniPlus-R2`:
[Inkling-2-Mini-Unbound-v3.1-MiniPlus-R2-GGUF](https://huggingface.co/Trecto/Inkling-2-Mini-Unbound-v3.1-MiniPlus-R2-GGUF),
12.39 GiB weights, `p36-bench`, `gen=128`, no profiler, default `Q4_1` KV,
governor active. `chunk=2048` uses `P36_VK_PREFILL_CHUNK_UNSAFE=1`, bit-exact
with `chunk=1024` at all tested frontiers):

| Context | Prefill `chunk=1024` | Prefill `chunk=2048` | Decode (`tg128`) | Total KV VRAM (`Q4_1`) |
|---|---:|---:|---:|---:|
| `2K` (`2,048`) | **792.7 t/s** | **859.0 t/s** *(+8.4%)* | **78.9 t/s** | `~70 MiB` |
| `8K` (`2k → 8k`) | **669.9 t/s** | **731.1 t/s** *(+9.1%)* | **76.4 t/s** | `130 MiB` |
| `32K` (`0 → 32k` avg) | **559.4 t/s** | **602.0 t/s** *(+7.6%)* | **70.8–71.5 t/s** | `370 MiB` (`610 MiB` w/ 1024 scratch) |
| `64K` (`0 → 64k` avg) | **453.0 t/s** | — | **64.1 t/s** | `690 MiB` |
| `128K` *(est. safe max)* | — | — | — | `1.30 GiB` |

On `APEX-I-NanoPlus-V2.1` (10.23 GiB, default `Q4_1` KV), `p36-bench` reads
**798.5 / 827.3 t/s** prefill (`chunk=1024` / `2048`, **85.4 t/s** decode) at
`2K`, **706.6 / 766.0 t/s** (`82.6 t/s` decode) at `8K`, and **549.6 /
591.3 t/s** (`74.2 t/s` decode) at `32K`.

With `p36-server --batched-session 4` (native 2–4 row Inkling batched decode,
including vision sessions, default `Q4_1` KV, `c=4096`, 128 generated tokens):

| Model | `K=1` | `K=2` (native vs ordered) | `K=4` (native vs ordered) |
|---|---:|---:|---:|
| `NanoPlus-V2.1` | 88.2 t/s | **109.2** vs 86.4 t/s *(+26%)* | **126.3–127.1** vs 84.1 t/s *(+51%)* |
| `MiniPlus-R2` | — | — | **121.5 t/s** *(102.7 t/s agg wall)* |

With 3 concurrent image requests + 1 text request (`mmproj-Inkling-2-Mini-Q8_0`,
`c=8192`), native vision batching finishes **18.5% faster** warm (`6.12 s` vs
`7.51 s` ordered).

40 of the 48 logical layers use sliding-window attention with a fixed window of
1024. The default `Q4_1` KV uses **50 MiB** total. `Q8` uses `85 MiB`. `F16` uses
`160 MiB`. Only the 8 full-attention layers grow with context:
**`10 KiB/tok`** in default `Q4_1`, `17 KiB/tok` in `Q8`, `32 KiB/tok` in
`F16`. Override with `P36_INK_KV_Q8=1` or `P36_INK_KV_F16=1`. `MiniPlus-R2` uses 12.39 GiB of
weights. On a 16 GB BC-250 it now fits **`~128K` safe / `~160K` hard**. In
`F16` it fit `~40K` safe / `~48K` hard. Quality under default `Q4_1` KV passed 17 real
non-repeating 8k–16k NLL frontiers (`mean_nll = 1.9616`, `0` non-finite). It
also passed verbatim needle retrieval at 19k tokens (`7391842`) and the earlier
6.5k (`COBALT-7749`) check.

### Fitting in 16 GB

The engine hard cap is **`1,048,576` (1M) tokens** (`P36_CONTEXT_MAX` in
`p36.h`). It matches Qwen4-35B-A3B and Inkling-2-Mini's native context. Qwen3.6
native context is `262,144`. The figures below come from one BC-250
(`~15.3 GiB` UMA / `~14.7–14.8 GiB` practical OOM ceiling, `chunk=1024`,
default KV types). Add `+234 MiB` extra scratch if you use `chunk=2048` on Inkling:

| Model | GPU Weights | 1-slot safe max | 1-slot hard ceiling | Notes / 4-slot safe max |
|---|---:|---:|---:|---|
| Qwen4-35B-A3B BCQ (v3.0, MTP off, `Q8`/`Q4` KV) | 11.80 GiB | **~128K** *(123K needle PASS)* | ~192K *(alloc PASS)* | `Q4`/`Q4` KV (`-ctk q4_0 -ctv q4_0`): ~180K safe / ~280K max |
| Qwen4-35B-A3B BCQ (v3.0, MTP on, `Q8`/`Q4` KV) | ~12.05 GiB | **~80K–96K** | ~150K–160K | `Q4`/`Q4` KV: ~120K–140K safe / ~215K–230K max |
| Qwen4-35B-A3B BCQ (v3.0, MTP + Vision, `Q8`/`Q4` KV) | ~12.71 GiB | **~32K–48K** | ~96K–110K | `Q4`/`Q4` KV: ~48K–64K safe / ~140K–155K max |
| Qwen4-35B-A3B BCQ-M (MTP off, [SealKV](docs/sealkv.md) K4V2: `-ctk sealkv4 -ctv sealkv2`) | 12.43 GiB | **~160K** *(160.6K needle PASS, 392 MiB free)* | ~175K *(174.5K needle PASS, 291 MiB free)* | Same pack: `Q8`/`Q4` KV does not hold 131K; `Q4`/`Q4` holds 131K but not 160K |
| Qwen4-35B-A3B BCQ-M (MTP off, [SealKV](docs/sealkv.md) K2V2: `-ctk sealkv2 -ctv sealkv2`) | 12.43 GiB | **~214K** *(214.5K needle PASS, 339 MiB free)* | ~250K *(251.5K needle PASS, 256 MiB free)* | MTP on: 131K fits (`p36-bench`, 283 MiB free); K4V2 + MTP at 131K does not |
| Inkling-2-Mini `NanoPlus-V2.1` (`Q4_1` KV) | 10.23 GiB | **~320K** *(~13.6 GiB total)* | ~380K | `--batched-session 4`: **~64K–80K** per slot |
| Inkling-2-Mini `MiniPlus-R2` (`Q4_1` KV) | 12.39 GiB | **~128K** *(~13.9 GiB total, 64K tested)* | ~160K | `--batched-session 4`: **~16K–24K** per slot |
| Inkling-2-Mini `MiniPlus-V2.1` (`Q4_1` KV) | 12.09 GiB | **~128K–144K** | ~176K | `--batched-session 4`: **~24K–32K** per slot |
| Sage-A1.5 / Qwen3.6 `NanoPlus` (`Q8_0`/`Q4_0` KV) | ~10.5 GiB | **~128K–160K** | ~192K | `--batched-session 4`: **~32K** per slot |
| Any model w/ `--ssd-streaming` | streamed | **256K** *(Qwen3.6)* / **1M** *(Inkling)* | `ctx_train` | depends on stream cache |

The Qwen4 BCQ context limits were measured on v1.0 (`short-v3`). v3.0 frees
another 171 MiB, so treat them as conservative.

The BCQ-M SealKV rows were measured on 2026-12-18 with filled-context `p36-server` needle runs
(`tests/sealkv/ceiling.sh`, 250 MiB memory guard). SealKV costs some quality (eval6 KL drift 0.012 for K4V2 and
0.017 for K2V2 against the default cache, close to `Q4`/`Q4`) and 0-9 % of prefill speed. Disk KV checkpoints
(`--kv-disk-dir`, `--kv-system-checkpoint`) and session marks work with SealKV (format v4). Details: [docs/sealkv.md](docs/sealkv.md).

Overriding Inkling-2-Mini KV to `P36_INK_KV_Q8=1` (`17 KiB/tok` + `85 MiB` SWA)
or `P36_INK_KV_F16=1` (`32 KiB/tok` + `160 MiB` SWA) reduces `MiniPlus-R2`
1-slot safe max to **~72K** (`Q8`) or **~40K** (`F16`). Full-attention KV grows
lazily from `2048` rows as prompts get longer. `--ctx` sets the upper bound.

Recommended `p36-server` invocations on a 16 GB BC-250:

```sh
# 1. Fastest single-slot Qwen4-35B-A3B BCQ v3.0 (1,222 t/s prefill, ~144 t/s MTP decode at 2K)
./p36-server --vulkan \
  -m models/Qwen4-35B-A3B-BCQ \
  --ctx 65536 --mtp-draft 5 --mtp-margin 1.0 \
  --kv-disk-dir ~/.p36/server-kv --kv-disk-space-mb 8192 \
  --kv-system-checkpoint \
  --host 0.0.0.0 --port 8000
# Add --vision models/mmproj-Qwen4-35B-A3B-Q8_0.gguf (keep --ctx 32768-49152, or add -ctk q4_0 -ctv q4_0 for ~64K)

# 2. Single-slot max speed + long context (Inkling-2-Mini, default Q4_1 KV, bit-exact chunk=2048)
P36_VK_PREFILL_CHUNK_UNSAFE=1 ./p36-server --vulkan \
  -m models/Inkling-2-Mini-MiniPlus-R2.gguf \
  --vision models/mmproj-Inkling-2-Mini-Q8_0.gguf \
  --ctx 65536 --prefill-chunk 2048 \
  --kv-disk-dir ~/.p36/server-kv --kv-disk-space-mb 8192 \
  --kv-system-checkpoint --warm-weights \
  --host 0.0.0.0 --port 8000

# 3. Multi-user concurrent batched server (2-4 slots, native text + vision batching)
./p36-server --vulkan \
  -m models/Inkling-2-Mini-APEX-I-NanoPlus-V2.1.gguf \
  --vision models/mmproj-Inkling-2-Mini-Q8_0.gguf \
  --batched-session 4 --ctx 32768 --prefill-chunk 1024 \
  --kv-disk-dir ~/.p36/server-kv --kv-disk-space-mb 8192 \
  --kv-system-checkpoint --warm-weights \
  --host 0.0.0.0 --port 8000
```

*(For `MiniPlus-R2` with `--batched-session 4`, use `--ctx 16384`. For
single-slot `MiniPlus-R2` up to `~128K`, drop `P36_VK_PREFILL_CHUNK_UNSAFE=1`
and use `--prefill-chunk 1024`.)*

- Keep `--prefill-chunk` at `1024` (the default on Qwen4 BCQ, Qwen3.6 MoE, and
  Inkling-2-Mini) unless you want the `+8–14%` Inkling prefill boost of
  `P36_VK_PREFILL_CHUNK_UNSAFE=1 --prefill-chunk 2048` in single-slot mode
  (`+234 MiB` scratch). On Qwen3.6 MoE models, `1024` fills the 32-slot expert
  tiles and prefills about 18% faster than `512`. For example, Axion at 16k in
  `p36-bench` went from 759 to 896 t/s. A cold 20.4k-token server prompt went
  from 709 to 811 t/s end to end. The cost is about 125 MiB more scratch. Dense (GQA 6) models stay clamped to `256` on
  this board. There, `512` gave +3% prefill for 93 MiB more scratch.
- `--kv-disk-dir` leaves decode speed unchanged. Across a server restart it
  restores the saved prefix. A repeated 10.7k-token prompt then needs about 1 s
  to the first token, instead of about 12 s for a cold prefill (measured
  2026-12-16).
  If you switch Inkling from an older `Q8` disk KV cache to default `Q4_1`,
  clear `--kv-disk-dir` once so old files are not mixed.
- After a route change, rebuild every binary (`make -j16`, not only
  `make p36`). A stale `p36-server` keeps running the old route without an error and
  reads about 30% slower.

These numbers come from one board. [benchmarks.md](docs/benchmarks.md) explains
how to measure your own machine. It gives the exact harness command and the A/B
protocol used to accept a performance change. It also lists the fields every
result row must record.

## Project layout

```text
src/p36.c            manifest -> src/core/     GGUF, kernels, forward pass, sampling
src/p36_server.c     manifest -> src/server/   HTTP, SSE, API parsing, tool schemas
src/p36_agent.c      manifest -> src/agent/    agent loop, tools, workspace jail
src/p36_vulkan.c     manifest -> src/vulkan/   device, pipelines, dispatch
src/p36_*.c/.h       engine support modules, CLI, eval, bench, stage, headers
src/*/*.inc          71 fragments, included in order into one translation unit
third_party/         iris/, linenoise, rax
scripts/             launchers, profiling helpers, glslc wrapper
tests/               unit, kernel, server and parity tests
docs/                guides, changelog, AGENT/CLAUDE, roadmaps, QA matrix, model card, map
tools/               gguf-tools/, packaging/
docs/research/       campaign records, evidence, logs, dated reports, speed-bench
```

The fragments form a single translation unit on purpose. The build has no LTO,
so separate `.c` files would need exported symbols and would lose inlining on
the hot path. [architecture.md](docs/architecture.md) covers why the code is
shaped this way and what each module owns.

## Documentation

- [docs/README.md](docs/README.md): index of everything below.
- [Configuration](docs/configuration.md) and [preonstar.example.toml](docs/preonstar.example.toml): all flags, TOML profiles, the KV cache, migrating from q36.
- [SealKV](docs/sealkv.md): compressed KV cache (2-4 bits) for long Qwen4 context.
- [Server](docs/server.md) and [Agent](docs/agent.md): the two long-running programs.
- [Backends](docs/backends.md): Vulkan and CPU requirements.
- [Benchmarks](docs/benchmarks.md): how to measure and report results, including perplexity and KL divergence.
- [llama.cpp drop-in](docs/llama-compat.md): optional `compat/llama-server` for UIs that run a llama.cpp folder (Unsloth Studio), BCQ included.
- [Distributed inference](docs/distributed-inference.md): experimental, Inkling-2-Mini over two machines.
- [Streaming](docs/streaming.md): running models larger than memory.
- [Models](docs/models.md): supported families, quants, vision.
- [Troubleshooting](docs/troubleshooting.md): steering, debug switches, failure modes.
- [CONTRIBUTING.md](.github/CONTRIBUTING.md): read this before sending a pull request.
- [docs/QA_BEFORE_RELEASES.md](docs/QA_BEFORE_RELEASES.md): the release test matrix.
- [docs/MODEL_CARD.md](docs/MODEL_CARD.md): model details and limitations.
- [changelog.md](docs/changelog.md): what changed and when.

## Status

Alpha. The code changes quickly and may be unstable. Each release goes through
a full QA run. See [docs/QA_BEFORE_RELEASES.md](docs/QA_BEFORE_RELEASES.md).

## Lineage and acknowledgements

PreonStar started as a fork of [**q36**](https://github.com/Ninnix/q36) (branded
QuarkStar) by Ninnix. Both projects build on **DwarfStar**, **llama.cpp**, and
**GGML**. Thank you to Ninnix, Salvatore Sanfilippo (Antirez), Georgi Gerganov,
and every contributor to those projects.

## AI disclosure

Parts of this codebase and its documentation were written with AI assistance. A
human reviews, builds, tests, and benchmarks all of it before release. Claims
in this repository are backed by code you can read and numbers you can
reproduce. Unverified claims are marked as such.

## License

PreonStar is licensed under the [GNU AGPL v3.0](LICENSE) (`AGPL-3.0-only`) with
one additional term (section 7(b)): a fork, modified version or product that
contains PreonStar must show "Based on PreonStar by Trecto" (or "by Adan de
Oliveira", or both names) with a link, in a visible place in its README.
[NOTICE](NOTICE) has the exact text and the MIT notice that still covers the
code inherited from q36, ds4.c and ggml.

Releases up to commit `393480d` were published under MIT and remain available
under it. To use PreonStar under other terms, [open an
issue](https://github.com/Trecto34/PreonStar/issues) to contact Trecto.

## References

- **SealKV** KV cache compression: paper [arXiv:2612.02036](https://arxiv.org/abs/2612.02036), reference code [Dao-AILab/sealkv-kv-quant-inference](https://github.com/Dao-AILab/sealkv-kv-quant-inference). p36 implementation: [docs/sealkv.md](docs/sealkv.md).
