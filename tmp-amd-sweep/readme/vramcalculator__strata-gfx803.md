# strata-gfx803: Multi-Model Strata + Official Web UI on AMD Polaris (RX 470 / 480 / 570 / 580 / 590)

Run [Strata](https://github.com/Niko1221/Strata), the hot-expert MoE inference engine **and its official `0.2.37` web UI**, on an **AMD Radeon RX 580 8 GB**:
a card that Ubuntu's ROCm 7.1 refuses and that Strata does not list. Live-verified with **Qwen 4 35B-A3B**,
**Inkling 2 Mini**, and **Qwen 3.8 Flash-Next** (community verified by `@lazyprogrammerio`), plus an experimental `gfx803` binary for **Qwen 3.6 35B-A3B**.

Everything here was measured on one machine: Intel Core i5-6600 (4 cores), 16 GB DDR4-2133 (15.06 GiB usable RAM),
Sapphire Nitro+ RX 580 8 GB (GDDR5, PCIe 3.0 x16), Ubuntu 26.04. Write-up:
[Strata on RX 580](https://vramcalculator.com/strata-on-rx-580/) and
[Qwen 4 35B on RX 580](https://vramcalculator.com/qwen-4-35b-rx-580-8gb/).

All CLI benchmark figures below are medians of 3 fresh starts on the current patch (unless marked as single runs), 256 new tokens,
`--kv int8 --prefill 4096`, `STRATA_ARENA_PIN_GIB=none`. Raw logs: `results/0237-native/` (v0.5.0 Strata 0.2.37 + UI),
`results/0236-ui/` (v0.4.0 official web UI), `results/0235-native/` (v0.2.35 multi-model),
`results/0232-native/` (v0.2.32 native + `#8332` `HostGraphLaunch`),
`results/0230-native/` (v0.2.30 native), `results/gsq-rco-iq3s/` (v0.2.29) and `results/v2-bench/` (v0.2.28).

## What is new in `v0.5.0`: Strata `v0.2.37` (`strata 0.1.89` + Control `0.1.89` + Official Web UI)

Release `v0.5.0` rebases `strata-gfx803` onto **Strata `v0.2.37`** (Qwen 4 engine `0.1.89`, `strata-q36 0.1.89`, Control `0.1.89`, App `0.2.37`; `strata-inkling 0.1.83`, `strata-flash-next 0.1.85`, and `strata-vision` had zero upstream code changes in 0.2.37). Upstream absorbed 4 of our 12 engine patch files (`session.cpp`, `verify.cpp` deferred-GDN hunk, `prefill/gemm.cu`, `prefill/kernels.cu`) plus 3 P2P macros in `strata_hip.h`; `patches/strata-v0.2.37-gfx803.patch` shrinks to 10 files (adding one missing `STRATA_HIP_GFX906` guard around CUDA-only `ad102_qsa_gate_quantize` in `verify.cpp`).

### Apples-to-apples RX 580 8 GB speedup: `v0.2.37` (`0.1.89`) vs `v0.2.35` (`0.1.85`)

Same machine, same `GSQ-RCO-IQ3_S` + `blk.40` MTP pack, same CLI flags, **0 SSD reads during decode**, **64/64 exact token parity** at both 32K and 256K (`results/0237-native/SUMMARY.md`):

| Benchmark | Context | `v0.2.35` Slots | `v0.2.37` Slots | `v0.2.35` Decode | `v0.2.37` Decode | `v0.2.35` Prefill | `v0.2.37` Prefill |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pel32k_def` (4,096 tok) | 32K | 2,798 | **2,982 (+184)** | 31.53 tok/s | **34.26 tok/s (+8.7%)** | 25.89 | 8.43 (short) |
| `prose1k_98k` (256 tok) | 98K | 2,119 | **3,039 (+920)** | 20.78 tok/s | 16.92 tok/s | 56.90 tok/s | **164.49 tok/s (2.89x)** |
| `code1k_98k` (256 tok) | 98K | 2,119 | **3,039 (+920)** | 16.87 tok/s | **26.39 tok/s (+56.4%)** | 113.95 tok/s | **168.93 tok/s (+48.2%)** |
| `code8k_98k` (256 tok) | 98K | 2,119 | **3,039 (+920)** | 20.15 tok/s | **22.74 tok/s (+12.9%)** | 173.24 tok/s | **227.24 tok/s (+31.2%)** |
| `det64_256k_kv` (`--kv-resident 20480`) | 256K | 2,624 | **2,807 (+183)** | 6.45 tok/s | **6.87 tok/s (+6.5%)** | 0.29 | 1.42 |

- **Universal Auto KV-Spill** (`--kv-resident 16384 of 98304`) freed 0.80 GiB VRAM at 98K context (+920 expert slots), driving **+56.4% decode on `code1k_98k`** and **+12.9% on `code8k_98k`**.
- **Auto layer-major `pp-pool` prefill** lifted 8K prompt reading from **173.24 to 227.24 tok/s (+31.2%)** and 1K prompt reading up to **2.89x**.
- **2-Hour Real-World OpenCode + Inkscape Agent Endurance Proof (`results/0237-native/SUMMARY.md`):** served `strata 0.1.89` (`GSQ-RCO-IQ3_S`, 96K context, Elastic CPU Vision) from the RX 580 8 GB + i5-6600 + 16 GB RAM box to an autonomous OpenCode session driving Inkscape 1.4.3: **117 consecutive turns, 180,422 tokens generated, 30.2 tok/s median decode (37.1 tok/s peak), 64,483 peak prompt tokens, 88.6% median GPU cache hit rate, 32 PNG previews visually inspected on CPU (`0` VRAM cost), 0 crashes / 0 OOMs**, producing 17 outline-converted SVGs and 13 PNG exports with passing automated XML/bounds/contrast QA.

### Community-Verified 512K Context Config (32 GB+ RAM, contributed by [`@lazyprogrammerio`](https://github.com/Niko1221/Strata/issues/8332))

On systems with 32 GB+ RAM (headless RX 580 8 GB, ~22 GB RAM used at 512K), `@lazyprogrammerio` verified `v0.5.0` cleanly at **512K context** and sustained **31 tok/s decode** across a fully consumed **256K** context in OpenCode (with bursts up to 50 tok/s on boilerplate code and zero crashes):

```json
[
  "--spec", "4",
  "--spec-min-p", "0.5",
  "--kv", "int8",
  "--prefill", "4096",
  "--max-context", "524288",
  "--kv-resident", "20480",
  "--vram-reserve-mib", "0",
  "--conversation-cache-mib", "0"
]
```

Notes: bump `--prefill` to `4096` to keep prefill throughput up at long context, and keep `--vram-reserve-mib 0` for headless cards only (use `576` if a desktop compositor shares the GPU).

- **Note on upstream Strata `v0.2.38`:** `v0.2.38` made zero changes to Qwen 4, Qwen 3.6, Inkling, Flash-Next, or Vision (it only added `strata-glimmer` for dense 30B Muse-Glimmer 1.5, which is Wave32-only and spills ~45 to 50% of its dense FFN to CPU on 8 GB VRAM). Release `v0.5.0` is already current on every engine Polaris `gfx803` can run.
- **3-Command Quick Start (Official Strata 0.2.37 Web UI, Zero Dependencies):**

```sh
# 1. Download and extract the all-in-one 297 MB Linux bundle (UI + Control 0.1.89 + Node + ROCm 10.1 + Polaris engines)
curl -LO https://github.com/vramcalculator/strata-gfx803/releases/download/v0.5.0/strata-v0.2.37-gfx803-linux-x86_64.tar.gz
tar -xzf strata-v0.2.37-gfx803-linux-x86_64.tar.gz
cd strata-v0.2.37-gfx803

# 2. Launch the official Strata 0.2.37 web UI (opens http://127.0.0.1:8791/ automatically)
./start-strata-ui.sh
```

## What is new in `v0.4.0`: Official Strata `0.2.36` Web UI + Control `0.1.87` for AMD Polaris

No terminal commands, no Docker, no system ROCm, and no host Node.js or Python install required. Release `v0.4.0` ports Strata's own official browser-hosted React UI (`App 0.2.36` + `Control 0.1.87`, `patches/strata-v0.2.36-gfx803-ui.patch`, 10 files) on top of our verified `v0.2.35` Polaris `gfx803` engines (upstream `v0.2.36` had zero engine changes for `Qwen4`, `Inkling-2-Mini`, `Qwen3.6`, and `Flash-Next`).

![Strata 0.2.36 Monitor showing AMD Radeon RX 580 8 GB running Qwen 4 35B-A3B at 27.7 tok/s](results/0236-ui/ui-monitor-rx580.png)

![Strata 0.2.36 Chat UI streaming Qwen 4 35B-A3B GSQ-RCO-IQ3_S on RX 580 8 GB](results/0236-ui/ui-chat-rx580.png)

### 3-Command Quick Start (Official Strata Web UI, Zero Dependencies)

```sh
# 1. Download and extract the all-in-one 288 MB Linux bundle (UI + Control + Node + ROCm 10.1 + 4 Polaris engines)
curl -LO https://github.com/vramcalculator/strata-gfx803/releases/download/v0.4.0/strata-v0.2.36-gfx803-linux-x86_64.tar.gz
tar -xzf strata-v0.2.36-gfx803-linux-x86_64.tar.gz
cd strata-v0.2.36-gfx803

# 2. Launch the official Strata 0.2.36 web UI (opens http://127.0.0.1:8791/ automatically)
./start-strata-ui.sh
```

Already downloaded `v0.3.0` (`runtime/`)? Grab the **139 MB** UI-only add-on (`strata-v0.2.36-gfx803-ui-addon-linux-x86_64.tar.gz`) and extract it beside your existing `runtime/` folder.

- **Headless / LAN access (recommended on 16 GB RAM PCs):** running a local browser and desktop compositor on the same 8 GB / 16 GB box eats ~2 to 4 GB RAM + VRAM. Start headless with `STRATA_BIND=0.0.0.0 STRATA_NO_BROWSER=1 ./start-strata-ui.sh` and open `http://<pc-ip>:8791/` from another device on your LAN (or lower Qwen 4 context from `128K` to `32K` in the UI's model settings when running locally on 16 GB RAM).
- **Verified live on RX 580 8 GB + i5-6600 + 16 GB RAM (`results/0236-ui/SUMMARY.md`):**
  - **Hermetic `env -i` boot:** zero host Node/Python/ROCm libraries needed; detects `AMD Radeon RX 470 / 480 / 570 / 580 / 590 (Polaris, gfx803)` natively (`usable: true`, `backend: hip`) with all 3 Control engine slots (`strata-engine 0.1.85`, `strata-q4-lite 0.1.85`, `strata-inkling 0.1.83`) sharing one `runtime/` folder.
  - **Qwen 4 35B-A3B `GSQ-RCO-IQ3_S` (`32K`, `blk.40` MTP, `--resident-experts`):** **27.7 tok/s average decode** across a 749-token coding reply (peaking at **36.6 tok/s** mid-stream), `7.5 / 8 GB` VRAM (`2,765` cached experts), `13.4 / 15 GB` system RAM, **0 SSD reads**.
  - **Inkling 2 Mini `SQ-10`:** auto-detects `.strata` on disk, loads in `18 s` (`6.31 GB` VRAM, zero SSD paging), chats cleanly in the UI.
  - **Live `amdgpu` hardware Monitor:** real RX 580 VRAM, GPU load, temp, wattage, clock, fan, and PCIe Gen 3 x16 telemetry.
  - **Safety guards included:** unported wave32 models (`Mistral 5 NemoChonk`, `Hy4-Flash`, `Ling-3.2-Air`) are cleanly gated as unavailable on `gfx803`; upstream `strata update` is guarded so it cannot overwrite the Polaris Control/engine patches; includes an atomic `.tmp` rename fix in `control/tools/qwen4_split_gguf.py` so cancelling mid-split never corrupts retries.

## What is new in Strata `v0.2.35` (Multi-Model `gfx803` Release `v0.3.0`)

One unified patch (`patches/strata-v0.2.35-gfx803.patch`, 13 files, +67 / -12 lines) and one **150 MB** self-contained Linux bundle (`strata-v0.2.35-gfx803-linux-x86_64.tar.gz`) sharing a single ROCm 10.1 `gfx803` runtime across five native binaries:

| Launcher | Engine | Models Covered | Status on RX 580 8 GB (`gfx803`) |
|---|---|---|---|
| `./run-strata.sh` | `strata 0.1.85` (`q4_lite` + `qwen35moe`) | **Qwen 4 35B-A3B** (`.strata` + GGUF) | **Live-verified:** **31.53 tok/s** on 4,096-tok pelican (`32K`), **20.78 tok/s** `prose1k` (`98K`), **64/64 exact parity** at 32K and 256K (`--kv-resident 20480`, 2,624 VRAM slots) |
| `./run-strata-inkling.sh` | `strata-inkling 0.1.83` | **Inkling 2 Mini** (`.strata` v1.1 + GGUF) | **Live-verified:** `ink_hip_test` OVERALL PASS, 16/16 GGUF codec types PASS, `--selfcheck` PASS, **`Inkling-2-Mini-SQ-10.strata` 32/32 exact token match vs CPU** (`5.88 tok/s` GPU vs `3.10 tok/s` CPU, no drafter) |
| `./run-strata-q36.sh` | `strata-q36 0.1.85` | **Qwen 3.6 35B-A3B** (`qwen35moe`) | **Experimental (compile-verified):** enabled via `cublasGemmStridedBatchedEx` shim + wave64 logical-warp shuffles (also linked into `strata`) |
| `./run-strata-flash-next.sh` | `strata-flash-next 0.1.85` | **Qwen 3.8 Flash-Next** (`flash_next`) | **Live-verified (community, [@lazyprogrammerio](https://github.com/Niko1221/Strata/issues/8332)):** `IQ3_XXS` on RX 580 8 GB + 64 GB DDR5 at **100 tok/s prefill, 17 tok/s decode, 44 GB RAM used** |
| `./run-strata-vision.sh` | `strata-vision` | Elastic CPU picture reader (`mmproj`) | **Live-verified** (byte-identical between `0.2.32` and `0.2.35`) |

- **Qwen 4 35B-A3B highlights (`results/0235-native/SUMMARY.md`):** `pel32k` 4,096-token stress run climbed from `30.68 tok/s` (`v0.2.32`) to **`31.53 tok/s`** (`v0.2.35`), and 98K-context `prose1k` jumped from `13.23 tok/s` to **`20.78 tok/s`** at 0 disk reads. Streamed 256K context (`--max-context 262144 --kv-resident 20480`) loaded cleanly with `2,624` VRAM expert slots and **64/64 exact token parity** (swap-bound to `6.45 tok/s` on 16 GB RAM; full speed requires 32 GB+ RAM).
- **Inkling 2 Mini highlights:** added a 4-line `#if defined(__gfx803__)` scalar FP16 fallback for `fdot2_f32` in `engine/src/inkling2/hip/ink_hip_common.hip.h`. Both official HIP parity suites (`ink_hip_test` and `ink_hip_gguf_types_test` across all 16 GGUF types) and live `Inkling-2-Mini-SQ-10.strata` generation passed on the RX 580 with **32/32 exact token parity** against `--cpu`.
- **Not supported on `gfx803`:** `strata-nemochonk` (Mistral 5 Nano 95B) is wave32-only upstream and requires a dedicated wave64 kernel rewrite plus 64 GB RAM; `strata-ling32` and `strata-hy4` also remain wave32-only upstream.

## What is new in Strata `v0.2.32` (engine `0.1.81`, Control `0.1.82`, `#8332` `HostGraphLaunch` Fix)

- **Updated to Strata `v0.2.32` (`5b5df5c206da`, engine `0.1.81`):** `patches/strata-v0.2.32-gfx803.patch` rebases cleanly onto `v0.2.32`, fixes `engine/src/prefill/gemm.cu` for `STRATA_HIP_GFX906` (moves `#include "gemm_r9700.inc"` after `#include <cuda_runtime.h>` and guards `try_hipblaslt_bf16_out` with `#if defined(STRATA_HIPBLASLT_AVAILABLE)`), and brings upstream `0.1.81` K-quant support (`GSQ-RCO-Q3_K_XXS`, `Q3_K`, `Q3_K_XL`, `Q4_K_S`) and optional BF16 word-table support to Polaris `gfx803`.
- **Fixed `#8332` `HostGraphLaunch` compile gate on `gfx803` (`STRATA_VERIFY_HGL=1`):** upstream `engine/src/core/verify.cpp` had `#if !defined(STRATA_HIP_GFX906)` around `#define STRATA_VERIFY_HGL 1`, which silently turned `STRATA_VERIFY_ASYNC_LAUNCH=1` into a no-op on `gfx803` and `gfx906`. Community testing by `@kaimrdzt` on `Niko1221/Strata#8332` showed that enabling `STRATA_VERIFY_HGL` and setting `STRATA_VERIFY_ASYNC_LAUNCH=1` resolves `#267` verify-window GPU-wait SIGABRT hangs during long thinking / structured output (`--spec 4 --lookup-max-t 12 --lookup-chain 2`).
- **RX 580 `v0.2.32` verification (`results/0232-native/SUMMARY.md`):**
  - **64/64 greedy token bit-exact parity** across `v0.2.30` (23.93 tok/s), `v0.2.32` default sync HGL (23.74 tok/s), and `v0.2.32` with `STRATA_VERIFY_ASYNC_LAUNCH=1` (23.60 tok/s) on `GSQ-RCO-IQ3_S` + `blk.40` MTP.
  - **`STRATA_LAUNCH_PROBE=1`** confirmed helper-thread `HostGraphLaunch` runs cleanly on `gfx803` (0.17 to 2.24 ms handoff; on multiple windows the GPU already rang layer 0 before the 2.2 ms handoff returned).
  - **4,096-token pelican SVG stress run** (`--spec 4 --lookup-max-t 12 --lookup-chain 2 --temperature 0.3`, `STRATA_VERIFY_ASYNC_LAUNCH=1`): completed cleanly (`rc=0`, **30.68 tok/s**, 1,363 rounds, 0 hangs).
  - **Zero-overhead default:** leaving `STRATA_VERIFY_ASYNC_LAUNCH` unset keeps synchronous `hipGraphLaunch`; set `STRATA_VERIFY_ASYNC_LAUNCH=1` if you hit verify-window `#267` hangs on long thinking or wide lookup windows.

## Quick Start (No Docker, Any Modern Linux): Standalone Universal Bundle (150 MB)

**Linux only (no Windows support).** **Tested on AMD Radeon RX 580 8 GB (single GPU) and 2x RX 590 8 GB (dual GPU, community verified by [@Tttp7k](https://x.com/Tttp7k/status/2132567501611602168))**; other 8 GB Polaris cards (RX 480 / 570 8 GB) share `gfx803`, while **4 GB cards (RX 470 / 570 4 GB) are untested and likely too small for Qwen 4 35B**.

You do not need Docker, a system ROCm install, or Ubuntu 26.04. Release `v0.3.0` bundles **Strata `v0.2.35`** (`strata 0.1.85`, `strata-inkling 0.1.83`, `strata-q36 0.1.85`, `strata-flash-next 0.1.85`, `strata-vision`), `draft_vocab_en.bin`, the **332 MB** `gfx803` ROCm runtime, and a **7.6 MB** bundled `ld-linux` + C/C++ runtime (`lib/sys/`), verified with **zero host library dependencies** (`--inhibit-cache`) so one archive works across Ubuntu 22.04 / 24.04 / 26.04, Linux Mint, Debian 12, Fedora, Arch, and openSUSE Tumbleweed.

### Requirements

| Requirement | Details |
|---|---|
| OS | **Linux x86_64 only (no Windows)**; verified on Ubuntu 26.04 and openSUSE Tumbleweed (kernel 7.3.8), and portable across Ubuntu 22.04+, Mint, Debian 12+, Fedora, Arch (bundles its own `ld-linux` + glibc/libstdc++) |
| GPU | **Tested on RX 580 8 GB (1x) and RX 590 8 GB (2x, `--layer-split auto`).** Other 8 GB Polaris cards share `gfx803`; **4 GB cards are untested and likely too small.** |
| Kernel & Driver | Stock Linux `amdgpu` + `kfd` drivers (`/dev/kfd` and `/dev/dri/renderD128` accessible; user in `render` and `video` groups). **No Docker and no system ROCm install needed.** |
| System RAM | 16 GB minimum (for Qwen 4 35B / Inkling 2 Mini); 32 GB+ recommended (64 GB+ for Flash-Next) |
| Prep & Server Tools | `git`, `python3` (`python3-regex`, `python3-pil`, `huggingface-hub` for download) |

### Extract to First Answer (5-Minute Quick Start: Qwen 4 35B-A3B)

```sh
# 1. Download and extract the standalone 150 MB multi-model runtime (no Docker)
curl -LO https://github.com/vramcalculator/strata-gfx803/releases/download/v0.3.0/strata-v0.2.35-gfx803-linux-x86_64.tar.gz
tar -xzf strata-v0.2.35-gfx803-linux-x86_64.tar.gz
cd strata-v0.2.35-gfx803-linux-x86_64
./run-strata.sh --version
./run-strata-inkling.sh --version

# 2. Fetch Strata v0.2.35 Python helper scripts (pack + MTP prep + OpenAI server)
git clone --depth 1 --branch v0.2.35 https://github.com/Niko1221/Strata.git strata-tools

# 3. Download ISTA DASLab GSQ-RCO IQ3_S (16.61 GB) + Q8_0 n-gram table (21.76 GB)
mkdir -p models q4
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
  ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  --local-dir models

# 4. Prepare the Strata pack, expert profile, and built-in blk.40 MTP layer (once)
python3 strata-tools/terminal/tools/qwen4_split_gguf.py \
  --gguf models/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf --out q4/trunk40.gguf
python3 strata-tools/terminal/tools/iq_pack.py \
  --gguf q4/trunk40.gguf --out q4/pack --compat-bf16
python3 strata-tools/terminal/tools/make_profile.py \
  --no-base --n-layer 40 --n-expert 256 --out q4/expert-profile.bin
python3 strata-tools/terminal/tools/qwen4_mtp_rt.py \
  --gguf models/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf --out q4/mtp-rt-blk40 --experts native

# 5. Tokenize a prompt and get your first answer with the tested 16 GB RAM + DMA flags
python3 -c "import sys; sys.path.insert(0, 'strata-tools/terminal/tools'); \
  from strata_tokenizer import Tokenizer; tk = Tokenizer.from_gguf('q4/trunk40.gguf'); \
  open('q4/prompt.txt', 'w').write(','.join(map(str, tk.encode('The capital of France is Paris. The capital of Italy is'))))"

STRATA_ARENA_PIN_GIB=none STRATA_ARENA_LOCK=0 STRATA_PIN_GUARD=0 \
STRATA_RESIDENT_HEADROOM_GIB=1.5 STRATA_WATCHDOG_S=180 \
./run-strata.sh \
  --pack q4/pack --native q4/trunk40.gguf --native-dense-gguf q4/trunk40.gguf \
  --ple-gguf models/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  --expert-profile q4/expert-profile.bin --expert-cache auto \
  --resident-experts --mtp q4/mtp-rt-blk40 --mtp-draft-vocab data/draft_vocab_en.bin \
  --spec 3 --spec-min-p 0.5 --kv int8 --prefill 2048 --max-context 98304 \
  --vram-reserve-mib 576 --tokens-file q4/prompt.txt --max-new 64
```

### Quick Start: Inkling 2 Mini (`.strata` v1.1, Zero Prep Needed)

```sh
# Download Inkling-2-Mini-SQ-10.strata (9.75 GiB) + tokenizer.json
hf download strata-engine/Inkling-2-Mini-Strata \
  Inkling-2-Mini-SQ-10.strata tokenizer.json --local-dir models/inkling

# Verify on GPU and benchmark
./run-strata-inkling.sh --selfcheck --native models/inkling/Inkling-2-Mini-SQ-10.strata --gpu 0 --kv fp8
./run-strata-inkling.sh --bench --native models/inkling/Inkling-2-Mini-SQ-10.strata --gpu 0 --kv fp8 \
  --draft off --vram-experts-gb 2.4 --ram-experts-gb 7.0 --prompt-len 1024 --gen 256
```

For OpenAI / Anthropic server mode (`terminal/serve/server.py`) with tool calling and elastic CPU vision (`./run-strata-vision.sh`), see [docs/SERVE.md](docs/SERVE.md).

## What is new in Strata `v0.2.30` / `v0.2.31` (engine `0.1.79`, Zero Docker + 6h 20m Zero-Crash Run)

- **Strata `v0.2.31` verified (`53f58154dc32`, 2026-12-14):** zero C++/HIP source files changed in `engine/` between `v0.2.30` and `v0.2.31` (only `engine/CMakeLists.txt` version bump; upstream `v0.2.31` itself ships `0.1.79` across NVIDIA, AMD, Intel, and Mac). `patches/strata-v0.2.30-gfx803.patch` applies cleanly to `v0.2.31` with 0 fuzz, and cloning `--branch v0.2.31` for `strata-tools` adds `server.py`'s queued picture handling (`#9353`) and `/v1/models` vision reporting (`#9522`, `#9378`) alongside the new community builds (`UD-Q4_K_M`, SC117 abliterated GSQ-RCO, and UkisAI Swift GSQ-RCO).

- **57 GB Docker -> 332 MB native runtime (123 MB distro-independent `.tar.gz`):** `strata` links against only 12 ROCm `.so` files (321 MB) plus `lib/rocblas/library/gfx803/` (11 MB), plus `lib/sys/` (7.6 MB bundled `ld-linux` + C/C++ libs so it runs on Ubuntu 22.04/24.04/26.04, Mint, Debian 12, Fedora, and Arch with 0 host `.so` leaks). Dropping Docker freed **53.4 GB** on the test desktop. See `scripts/extract-runtime.sh` and `scripts/run-strata.sh`.
- **Interleaved `0.2.29` vs `0.2.30` A/B (`GSQ-RCO IQ3_S`, 64K, 3 runs each, ABA order):** zero regression, compute speed flat (`code1k` GPU wait `40.445` vs `40.252-40.314 ms/round`; 256/256 token parity on `code1k`, `mtp_prose1k`, and `mtp_code8k`; decode medians `20.65` / `29.21` / `26.32` / `25.15` tok/s on `0.2.30` vs `19.58` / `27.18` / `25.21` / `20.54` on `0.2.29`). See `results/0230-native/SUMMARY.md`.
- **16 GB RAM pinch solved + Polaris hardware DMA unlocked:** combining `--resident-experts` + `STRATA_PIN_GUARD=0` (uses `hipHostMalloc` directly instead of Polaris-crashing `cudaHostRegister`) + `STRATA_RESIDENT_HEADROOM_GIB=1.5` + `--mtp-draft-vocab draft_vocab_en.bin` (cuts MTP draft head from **170.3 MiB to 64.9 MiB**, +105 MiB VRAM) keeps all **10.45 GiB** of non-GPU experts in RAM with **0 SSD reads** and **100% PCIe DMA** (1K prefill up to **122.2 tok/s**, **847 MiB** free VRAM and **1,732 MiB** available RAM in serve, **0 bytes** added to swap when CPU vision wakes up).
- **`--kv-resident 16384` tested and skipped on Polaris:** runs cleanly (`2,863` GPU slots, `118.1 tok/s` prefill), but Polaris PCIe zero-copy KV reads drop decode to **4.29 tok/s**; keep KV in VRAM (`--kv int8`).
- **6h 20m continuous agent stress test (native `v0.2.30`, 96K, `blk.40` MTP, elastic CPU vision):** **245 completed turns**, **477,265 generated tokens**, **20 elastic CPU vision cycles** (median `5.7 s` cold start), peak **66,082** prompt tokens, **26.25 tok/s median decode** (`21.80` to `35.70` tok/s), **84.2%** GPU cache hit (+**12.2%** PCIe DMA), **0 crashes, 0 restarts, 0 watchdog timeouts, 0 OOMs** (`1,068 MiB` RAM and `823 MiB` VRAM still free at end).

## Multi-GPU Polaris Verified (`2x RX 590 8 GB`, Community Run by `@Tttp7k`)

Independent community verification ([thread 1/4](https://x.com/Tttp7k/status/2132567501611602168), [2/4](https://x.com/Tttp7k/status/2132567552987689444), [3/4](https://x.com/Tttp7k/status/2132567595991888167), [4/4](https://x.com/Tttp7k/status/2132567640035979483)) ran Release `v0.1.0` directly from the 123 MB universal tarball (zero Docker, zero system ROCm) on **openSUSE Tumbleweed (kernel 7.3.8)** with a budget X99 rig (Xeon E5-2686 v4 18C/36T, Huananzhi X99-TF PCIe 3.0 x16/x16, 64 GB DDR3 ECC, **2x RX 590 8 GB**, `ROCR_VISIBLE_DEVICES=1,0`):

- **Model & flags:** `Qwen4-35B-A3B UD-Q4_K_XL`, 64K context, `int8` KV, MTP + bundled `data/draft_vocab_en.bin`, `--layer-split auto` (split at L23), `--spec 3 --prefill 4096 --vram-reserve-mib 640`.
- **Python code benchmark (256 tokens, temp 0):**
  - **1.0K cold:** **38.4 tok/s** decode, **148 tok/s** prefill (6.6 s), 86% MTP acceptance
  - **9.7K cold:** **38.3 tok/s** decode, **306 tok/s** prefill (31.7 s), 81% MTP acceptance
  - **9.7K warm:** **37.5 tok/s** decode, **3.4 s** wait, 81% MTP acceptance
  - **92.8%** GPU expert cache hit; VRAM **7.57 & 6.96 / 8 GiB**.
- **Dual-Polaris notes:**
  - Use `--layer-split auto` (cleanly holds 64K + MTP + bundled EN draft vocab across both 8 GB cards).
  - `--expert-cache-device1` and `--peer-device` gave no gain over 1 GPU on an 18-core CPU.
  - Skip `--pipeline-windows 2`: no speedup and triggers verify deadlock `#267`.

## Headline: ISTA GSQ-RCO IQ3_S + built-in MTP on Strata v0.2.29 (24.8 to 28.8 tok/s)

The best setup measured on this 8 GB / 16 GB machine is
[ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) **IQ3_S**
(`3.50 bpw`, 16.61 GB model file, 21.76 GB Q8_0 n-gram table on the SSD; 98.4% of BF16 task average in ISTA DASLab's
five-benchmark evaluation) paired with its built-in `blk.40` native Q4_K MTP draft layer (`--spec 3 --spec-min-p 0.5`).
Like for like against `UD-IQ3_XXS`, its runtime expert arena is **12.22 GiB vs 13.20 GiB**, and peak system RAM at 64K
was **14.68 to 14.84 GiB** (desktop running, `231 MiB` idle VRAM) vs **14.94 of 15.06 GiB** (headless on `UD-IQ3_XXS`).

64K window, desktop running (`231 MiB` idle VRAM). `llama.cpp` Vulkan b12974 ran with `--n-cpu-moe 29` (11 of 40 expert
layers on the GPU, medians of 3). Strata v0.2.29 ran medians of 3 without MTP and single runs with `blk.40` MTP (`582 MiB`
VRAM at load, `657 MiB` in server mode). Raw logs: `results/gsq-rco-iq3s/`.

| Prompt (64K window) | llama.cpp Vulkan | Strata v0.2.29 (no MTP) | Strata v0.2.29 + blk.40 MTP |
|---|--:|--:|--:|
| Decode, 1K prose (no suffix draft) | 13.2 tok/s | 21.0 tok/s | **24.8 tok/s** |
| Decode, 8K prose (no suffix draft) | 12.9 tok/s | 20.1 tok/s | **26.0 tok/s** |
| Decode, 1K prose (with suffix draft) | 13.2 tok/s | 20.9 tok/s | **27.5 tok/s** |
| Decode, 1K code | 12.5 tok/s | **30.5 tok/s** | 27.9 tok/s |
| Decode, 8K code | 11.6 tok/s | 26.9 tok/s | **28.8 tok/s** |
| Prefill, 1K / 8K code | 158 / 218 tok/s | 124 / 214 tok/s | 125.6 / 215.3 tok/s |
| Peak VRAM (whole card, 231 MiB idle) | 7,448 to 7,466 MiB | 7,825 to 7,833 MiB | 7,821 to 7,829 MiB |

**Greedy tokens on the same file and prompt ids: 64 of 64 identical to llama.cpp** on the factual prompt, with MTP on
and off (`results/gsq-rco-iq3s/cmp_strata.txt` vs `cmp_llama.txt`).

**Real-world agent demo:** serving this exact `GSQ-RCO IQ3_S` + `blk.40` MTP + elastic CPU `strata-vision` setup over
LAN to `opencode` at 96K context held through two multi-hour 3D coding sessions (**133 completed turns, 190 tool calls,
97.6K peak context, 25.5 to 26.7 tok/s median live decode, 9 to 12 s median warm turn wait**). See the live
[Moka benchmark page](https://vramcalculator.com/moka-benchmark/) and
[YouTube run film](https://www.youtube.com/watch?v=fig48aNb_Kc) for the real-world output, and
[docs/SERVE.md](docs/SERVE.md) for the exact 96K server config.

## Earlier baseline: UD-IQ3_XXS (Strata v0.2.28, headless)

Qwen4-35B-A3B **UD-IQ3_XXS** (on Strata's supported Qwen 4 list), 64K window:

| | Strata (this port) |
|---|---|
| Decode, 1K prose prompt, engine alone (`--suffix-draft 0`) | **20.5 tok/s** (20.49 to 20.53) |
| Decode, 1K prose prompt, lookup drafting on | 21.1 tok/s |
| Decode, 1K / 8K code prompt, lookup drafting on | **27.1 / 21.7 tok/s** (8K spread: 17.7 to 24.1) |
| Prefill, 1K / 8K | 132 / 222 tok/s |
| Peak VRAM / RAM in use | 7,604 MiB / 14.94 of 15.06 GiB |

**Greedy tokens on the same file and prompt ids: 64 of 64 identical to llama.cpp** on a factual prompt. It needs
`STRATA_ARENA_PIN_GIB=none`: the 13.2 GiB arena is above the driver's 13.25 GiB pinned cap per process once Strata's own
buffers are added (`STRATA_ARENA_HOSTMALLOC=1` falls back to the same unregistered arena by itself). It uses almost all
of the RAM, so some runs swing with memory pressure (the 8K code spread above).

## Results (Qwen4-35B-A3B UD-Q2_K_XL, 64K window)

llama.cpp b12974 (Vulkan) on the same machine and file, `-c 65536 --n-cpu-moe 27 -fa on -ctk q8_0 -ctv q8_0 -ub 2048`,
3 fresh starts, fed the same prompt token ids.

| | Strata (this port) | llama.cpp |
|---|---|---|
| Decode, 1K prose prompt, engine alone (`--suffix-draft 0`) | **21.2 tok/s** | 11.9 tok/s |
| Decode, 1K prose prompt, lookup drafting on | **24.4 tok/s** (78 of 82 drafts accepted) | 11.9 tok/s |
| Decode, 8K prose prompt, engine alone / drafting on | **20.6 / 21.6 tok/s** | 13.9 tok/s |
| Decode, 1K / 8K code prompt, drafting on | **26.7 / 28.5 tok/s** | 13.7 / 12.2 tok/s |
| Prefill, 1K / 8K prose prompt | 132 / 215 tok/s | 86 / 182 tok/s |
| Prefill, 1K / 8K code prompt | 130 / 219 tok/s | 184 / 187 tok/s |
| Peak VRAM, 1K / 8K prompt (whole card, 13 MiB of it the idle base) | 7,568 / 7,569 MiB | 7,809 (1K prose) / 7,825 (1K code) / 7,842 (8K) MiB |
| Peak RAM in use (system-wide) | 14.24 GiB | not comparable (llama.cpp maps the file: page cache counts as available) |

llama.cpp's code figures are from 4 Dec 2026 (same binary, file and settings, 2,000-token warmup); its prose figures
were measured in the same session as Strata's (with a shorter 500-token warmup in `llama-prose.py`, which probably left some
mmap pages cold during 1K prose prefill at 86 tok/s and early 1K decode; the following 8K prose run warmed up to
198 to 205 tok/s over its first 2K tokens and 13.9 tok/s decode). "Engine alone" means no prompt-lookup drafting at all
(0 of 0 drafts); the model has no drafter of its own.

With a **128K window** (same file): decode 20.6 tok/s on 1K prose (engine alone) and 23.8 with drafting, 26.5 / 27.8
tok/s on 1K / 8K code prompts, prefill 129 / 218 tok/s on code (131 on 1K prose), expert cache 2,495 slots (3.01 GiB),
VRAM peak 7,569 MiB, RAM peak 14.24 GiB. On this machine llama.cpp reached 128K only with UD-IQ1_S; with Strata the
better Q2_K_XL holds a 128K window.

Correctness, same file and prompt token ids, greedy:
- factual prompt: **64 of 64 tokens identical to llama.cpp** from a clean single-pass build, with
  `STRATA_ARENA_PIN_GIB=none` (drafting on and off) and with `STRATA_ARENA_HOSTMALLOC=1` (UD-Q2_K_XL, and UD-IQ3_XXS
  through the fallback) (`results/v2-verification/`);
- 1K prose prompt: the first 23 tokens match llama.cpp at 64K and at 128K, then the wording goes a different, equally
  sensible way; 8K prose prompt: they part at token 5 (both continue the same list). Normal rounding divergence at
  about 2.7 bits per weight. Within the first 64 tokens on 1K prose, Strata's output is identical across starts and
  with drafting on or off; over the full 256 generated tokens, drafting on vs off diverges at token 68 (64K) and
  token 75 (128K), and at token 9 on 8K prose. With `--suffix-draft 0`, all four no-draft configurations are 256 of
  256 tokens identical across all three starts.

**Caveats, plainly:** gfx803 is not a Strata target, and UD-Q2_K_XL (used for the comparison table) is not on Strata's
supported list for Qwen 4 (UD-IQ3_XXS above is). This is a community port, not an official build. Prefill on Polaris is
GPU-compute bound (no matrix cores, no int8 dot instruction): with `STRATA_PREFILL_TIMING=1`, waiting for copies is 0.3%
of GPU time at 8K and 0.5% at 1K, while expert GEMMs and dequant take 44% and 68%
(`results/v2-verification/prefill-timing.txt`), so 1K code prompts are slower than llama.cpp. UD-IQ1_S does not run on
Strata on any GPU (no GPU kernels for IQ1_S / IQ2_XXS experts in this engine).

**A note on older figures.** The first version of this port was built with a CMake configure-order bug (upstream, reported in
[PR #8331](https://github.com/Niko1221/Strata/pull/8331), closed on 8 Dec 2026 in a merge-conflict housekeeping sweep;
the bug is still in upstream `main`) that left Strata's Qwen 4 speed-ups (`STRATA_Q4_OPT`) off on a fresh build and on after a
reconfigure. Every figure published before 6 Dec 2026 came from a build with them off: prose decode was 17.4 tok/s
instead of 21.2, and the two builds gave different tokens. The current patch fixes it; the older logs are kept in
`results/` (top level, `iq3_xxs/`, `determinism/`) for the record.

## What does not help on Polaris prefill

Two prefill ideas were tested on `v0.2.29` and closed so the next builder does not spend time repeating them:

- **RDNA1 SDWA `dp4a`:** the gfx906 compat path already goes through `strata_hip.h` and clang already emits `344,924`
  `v_mul_i32_i24_sdwa` instructions in the `gfx803` binary. More importantly, Qwen 4 prefill runs 40 of 40 layers on the
  FP16 path (zero int8 layers), so `dp4a` changes nothing.
- **FP32 SGEMM (`STRATA_RDNA2_SGEMM=all`):** tested A/B at `--vram-reserve-mib 256` and `512`
  (`results/gsq-rco-iq3s/sgemm-ab-summary.txt`). On `gfx803`, `hipblasSgemm` (`Type_SS`) is **1.70x to 1.92x slower**
  than rocBLAS FP16 `HS_HPA` (`108.0` down to `56.3-57.3 tok/s` at 1K; `214.9` down to `125.1-126.4` at 8K), losing on
  both expert GEMMs and dense `T=4096` projections.

## What it took

1. **A ROCm that accepts the card.** Ubuntu's ROCm 7.1 runtime refuses the card at agent creation ("deprecated doorbell
   type"). The runtime and rocBLAS from [Schaka/rocm-gfx803](https://github.com/Schaka/rocm-gfx803) (commit `8a28235`,
   read and built locally, stages `rocr-clr` and `rocblas` only) restore it on ROCm 10.1.
2. **Strata v0.2.29 built through its gfx906 (wave64) compat layer, retargeted to gfx803:**
   `patches/strata-v0.2.29-gfx803.patch`, 8 files, 55 lines added and 8 removed:
   - six missing CUDA-to-HIP aliases in `engine/include/strata/platform/hip_compat/strata_hip.h`;
   - nvcc's implicit `cuda_runtime.h` include reproduced for HIP units (`-include cuda_runtime.h` in `hip.cmake`), so
     `kv_fp8.hpp` sees `__forceinline__` and `strata_hip.h` defines `HIP_DISABLE_WARP_SYNC_BUILTINS` before
     `<hip/hip_runtime.h>` (Strata's 32-lane shuffle shims stay in use);
   - `engine/cmake/strata_geometry.cmake` checks `STRATA_HIP_GFX906` alongside `STRATA_ENABLE_CUDA` for
     `STRATA_Q4_OPT=1`, so a fresh configure matches a reconfigure;
   - four calls in `engine/src/core/session.cpp` and `verify.cpp` to kernels that every HIP build compiles out are
     skipped on the gfx906 compat layer too (new in v0.2.29; without it the link fails);
   - gfx803 joins gfx900 on the existing fallback for `v_fma_mixlo_f16` in `engine/src/prefill/kernels.cu`;
   - opt-in `STRATA_ARENA_HOSTMALLOC=1` (ignored when `STRATA_ARENA_PIN_GIB=none` is set): the expert arena is allocated
     with `cudaHostAlloc` (`hipHostMalloc`). On gfx8 (40-bit GPU VA) a registered `mmap` range gets a different GPU
     address and copies from it crash in the runtime (`repro/regtest.hip`). If the driver refuses the allocation (about
     13.25 GiB per process on this box, `repro/hmlimit.hip`), the arena falls back to an unregistered mmap arena instead
     of the registered one that would crash (`results/fallback-test/`, `results/v2-verification/`).
   - the figures in this README were measured on v0.2.28 with the same changes. On v0.2.29 one check run on the same
     card gave the same 64 greedy tokens as v0.2.28 (UD-Q2_K_XL, `STRATA_ARENA_PIN_GIB=none`, 21.7 tok/s decode).
3. **Run settings:** `--prefill 4096` (fewer expert re-streams per prompt) and `STRATA_ARENA_PIN_GIB=none` (works for any
   quant size; the recommended default and what every figure above used). `STRATA_ARENA_HOSTMALLOC=1` gives DMA copies
   at the same 8K prefill speed (217 to 219 tok/s), but decode on short prompts was slower in single runs (12.2 to 14.7
   tok/s against 21.9 to 22.5) because experts read over PCIe stall the host loop. Pass `--suffix-draft 0`
   (`SUFFIX_DRAFT=0` in `scripts/04-run.sh`) to switch prompt-lookup drafting off.

## Use it

```sh
scripts/01-build-rocm-gfx803.sh                          # Docker image with the gfx803 runtime + rocBLAS (hours)
MODELS=/path/to/models scripts/02-build-strata.sh        # Strata v0.2.31 + the patch, built for gfx803 in that image
# paths below are as seen inside the container: $MODELS is mounted at /models (read-only)
scripts/03-prepare-model.sh UD-Q2_K_XL /models/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf

# tokenize a prompt into /w/prompt.tokens inside the container (Strata takes token ids, not raw text)
docker exec strata803 python3 -c "import sys; sys.path.insert(0, '/w/strata/terminal/tools'); \
  from strata_tokenizer import Tokenizer; tk = Tokenizer.from_gguf('/w/q4/UD-Q2_K_XL/trunk40.gguf'); \
  open('/w/prompt.tokens', 'w').write(','.join(map(str, tk.encode('The capital of France is Paris. The capital of Italy is'))))"

scripts/04-run.sh UD-Q2_K_XL /models/Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf /w/prompt.tokens   # 64K window
# the engine alone, without prompt-lookup drafting:
SUFFIX_DRAFT=0 scripts/04-run.sh UD-Q2_K_XL /models/Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf /w/prompt.tokens
```

Host requirements: Linux with the in-kernel amdgpu driver (`/dev/kfd` present), Docker with its image store on a disk
with ~100 GB free, 16 GB RAM or more, PCIe ASPM off. See Schaka's README for the card-side notes (VRAM clock at spec).

## The OpenAI server

`strata generate` is not the only way in: the upstream server (`terminal/serve/server.py`) runs on this card with
**native MTP drafting, elastic CPU vision (`strata-vision`) and native tool calling** after two fixes (a `usage()`
format-string SIGSEGV in the engine, and `STRATA_ARENA_PIN_GIB=none`). Tested over multi-hour `opencode` sessions at 96K
context. Configs, stability rules (free VRAM floor and watchdog), commands and measured numbers are in
[docs/SERVE.md](docs/SERVE.md).

## Credits

- [Strata](https://github.com/Niko1221/Strata) by Niko1221 and contributors (MIT).
- gfx803 ROCm runtime and rocBLAS patches: [Schaka/rocm-gfx803](https://github.com/Schaka/rocm-gfx803).
- OpenAI server `usage()` fix, initial `docs/SERVE.md`, and independent RX 580 `v0.2.29` confirmation (`UD-IQ4_XS` + MTP at `31.5` engine / `26.9` wall tok/s): [@alexinthesky](https://github.com/alexinthesky) (PR #1).
- Independent dual-Polaris (`2x RX 590 8 GB`) and openSUSE Tumbleweed confirmation on `v0.1.0` (`UD-Q4_K_XL` at `38.4` tok/s decode / `306` tok/s prefill with `--layer-split auto`): [@Tttp7k](https://x.com/Tttp7k/status/2132567501611602168).
- Independent RX 580 8 GB + 64 GB DDR5 confirmation of **Qwen 3.8 Flash-Next `IQ3_XXS`** (`100 tok/s` prefill, `17 tok/s` decode, `44 GB` RAM) and 172K-context Qwen 4 + vision runs on `Niko1221/Strata#8332`: [@lazyprogrammerio](https://github.com/lazyprogrammerio).
- Model files: [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) and [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).
- Earlier attempt: minkiboo's draft [PR #2765](https://github.com/Niko1221/Strata/pull/2765) ran Strata's Qwen 3.6
  engine on an RX 580 in October 2026 (2K context; streamed expert batches hit GPU memory faults).

## License

- Scripts and repros (`scripts/`, `repro/`): MIT, see `LICENSE`.
- Results and documentation (`results/`, `docs/`, this README's text): CC BY 4.0, see `LICENSE-CC-BY-4.0.md`. Credit
  "VRAMCalculator.com" with a link to https://vramcalculator.com/.
- The patch (`patches/`) modifies Strata and stays under Strata's license.

Copyright (c) 2026 VRAMCalculator.com. See `NOTICE`.
