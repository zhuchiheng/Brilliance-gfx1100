# qwen4-35b-a3b-r9700-radiance (v3.0.0)

Custom fork of [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) (`v2.6.0`) tuned for **Qwen4-35B-A3B Uncensored** ([`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` (`bf16/`)](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/tree/main/bf16)) on **dual AMD Radeon AI PRO R9700 (`gfx1201`, 64 GiB VRAM)** + dual Xeon Platinum 8160 AVX-512 hosts over PCIe 3.0 x16, with **host CPU & CLI tool subsystems rewritten in Rust (`crates/`, 14 domain crates + `rad-ffi`: `90,925` LOC / `2.94 MB` = `25.5%` of authored host bytes / `34.0%` of host LOC)** while keeping RDNA4 HIP device kernels tuned for `gfx1201` (`libr4d.so`).

- **Pre-built model weights (Hugging Face):** [`Muoniolalusta/Qwen4-35B-A3B-Uncensored-Radiance-IQ8R-HQ`](https://huggingface.co/Muoniolalusta/Qwen4-35B-A3B-Uncensored-Radiance-IQ8R-HQ) ([`qwen4-35b-a3b-uncensored-iq8r-df2.rad`](https://huggingface.co/Muoniolalusta/Qwen4-35B-A3B-Uncensored-Radiance-IQ8R-HQ/resolve/main/qwen4-35b-a3b-uncensored-iq8r-df2.rad) DFlash2 & [`qwen4-35b-a3b-uncensored-iq8r-mtp.rad`](https://huggingface.co/Muoniolalusta/Qwen4-35B-A3B-Uncensored-Radiance-IQ8R-HQ/resolve/main/qwen4-35b-a3b-uncensored-iq8r-mtp.rad) MTP)
- **Pre-built Docker image (GHCR):** `ghcr.io/drwolfen/qwen4-35b-a3b-r9700-radiance:v3.0.0` (`:latest`)
- **Quantization recipe:** [`data/recipes/qwen4-35b-a3b-uncensored-iq8r-hq.recipe`](data/recipes/qwen4-35b-a3b-uncensored-iq8r-hq.recipe) (`54.22 GiB` with DFlash2 drafter; PLE n-gram `0x3ba8` pinned in NUMA-0 host RAM `19.07 GiB`; trunk + experts 100% VRAM-resident `17.98 GiB/card`; `10.73 GiB/card` `i8` KV = `1,936,388` tokens = `3.7` full `512K` sessions)
- **Release changelog:** [`CHANGELOG.md`](CHANGELOG.md)
- **Audits:** [`docs/AFFINITY_PORT_AUDIT.md`](docs/AFFINITY_PORT_AUDIT.md) · [`docs/PEER_ENGINES_AUDIT.md`](docs/PEER_ENGINES_AUDIT.md)

### Rust Rewrite & Language Breakdown (`v3.0.0`)

- **Why repo-wide Linguist % was ~2.7% in `v2.0.0` → why `v3.0.0` expanded Rust across host + tools:**
  - Radiance contains ~`10.3 MB` of HIP GPU kernels (`libr4d/`, `libr3d/`, `libhalo/`, `libgeneric/`), ~`27 MB` of C++ emulation/unit tests (`tests/`) and generated UCD/dashboard tables, plus `arch/*.cpp` model graphs.
  - `.gitattributes` marks generated UCD/UI C++ files (`dashboard_page.h`, `unicode_norm_data.cpp`, `tokenizer_ucd.cpp`, `tokenizer_grapheme_ucd.cpp`) as `linguist-generated=true`.
  - In `v3.0.0`, all dead `RAD_WITH_RUST` C++ fallbacks (`-3,089` LOC across 45 `core/` files) were removed, duplicated host modules were wired unconditionally to Rust (`rad-format`, `rad-sample`, `rad-text`, `rad-kld`, `rad-place`, `rad-mem`, `rad-sched`, `rad-diag`, `rad-server`, `rad-mm`), `config.cpp`/`chatparse.cpp`/`tokenizer_regex.cpp`/`sampler.cpp`/`diagnose.cpp`/`oai.cpp`/`fleet.cpp` were ported, and a new `crates/rad-tools` crate consolidated the CLI utilities (`rad-info`, `rad-kbench`, `rad-gbnf-check`, `rad-chatparse`, `rad-tokcheck`, `rad-sidecar`, `rad-add-vision`, `rad-yaml`, etc.).
  - **Measured non-generated codebase shares (`git ls-files` + `crates/rad-tools`):** Rust = **`2,942,570` B (`90,925` LOC)** (`5.4%` repo-wide incl. HIP/tests, **`6.7%`** excl. `.hip` kernels, **`25.5%`** of authored host `crates + core + tools` bytes, **`34.0%`** of authored host LOC). Remaining C++ in `libr4d`/model graphs stays C++20/HIP intentionally for `gfx1201` RDNA4 wave32 kernels.

### Performance Progression Across Releases

> **Reading direction across charts:** Throughput curves and speedups (**`tok/s`** and relative **`x`**) are **higher is better (`↑`)**. Latency and build times (**warm TTFT `s`** and **GBNF vocab index `ms`**) are **lower is better (`↓`)**. Chart generator: [`scripts/gen_perf_charts.py`](scripts/gen_perf_charts.py). Marked red dashed vertical line shows the **Reasoning & Anti-Loop Change** (`tp-wire: exact`, `reasoning-effort-map: high=xhigh`, `thinking-token-budget: 12288`, `DRY 0.5@1.75`, `presence-penalty: 0.35`).

![Decode Throughput Progression (c4 & c1) Across Releases](docs/assets/perf-decode-progression.svg)

![Prefill Throughput (4K–250K) & Latency Progression](docs/assets/perf-prefill-startup.svg)

![Host C++ to Rust Rewrite Speedups (v1.2.0 to v2.0.0 Pass 1 & Pass 2)](docs/assets/perf-cpu-rust-rewrite.svg)

### `gfx1201` (RDNA4 / Infinity Cache / Wave32) Kernel Optimizations (`v3.0.0`)

Audited and tuned across `libr4d`, `libgeneric`, `libhalo`, and `arch/common` with **0 real ELF `.hip_fatbin` register-spill regressions** across all 8,644 compiled kernels (`r4d_selftest` + `4/4` `--autodiagnose` `op_oracle 128/128` + `kld-ref` exact parity):

1. **L2 / 64 MB Infinity Cache retention locked (`libr4d/r4d_moe.hip`, `libr4d/r4d_logits_gemm_i8.hip`, `libr4d/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip`):** Locked `RADIANCE_MOE_NT_LOAD=0` and `RADIANCE_LOGITS_NT_LOAD=0` (preventing L2/MALL cache thrashing under `TH_LOAD_NT`), kept selective `RADIANCE_GDN_RU_NT_MB=16` on large GDN states (`-0.16 ms` at `c1` and `-0.22 ms` at `c4` on A/B), and restored optimal `r4d_lm_row.h` stride (`(used + 15) & ~15`). Pass 2 also tested `TH_LOAD_NT_HT` (L0 bypass, L2 retain) in `libr4d/r4d_prefetch.hip` via seeded `cardclock.py`, measured `+0.11 ms` slower `c1` step time vs cached `p[i]`, and retained cached `p[i]` so GEMM weights warm both L0 and Infinity Cache.
2. **Dead HC quantize allocation & store elimination (`arch/common/rad_block_hc.h`, `libr4d/r4d_hc_bf16.hip`, `libhalo/halo_hc_read.hip`):** Dropped dead `.plain.q8`/`.plain.s8` buffer allocations and global writes when `!q`, plus switched `hc_add`/`hc_project`/`wave_dot_{lds,swz}` accumulators to `fmaf`.
3. **Wave32 coalesced RoPE/norm & attention decode/prefill (`libgeneric/gen_qk_norm_rope_gate.hip`, `libr4d/r4d_attn_{decode,prefill}_h256_gqa6.hip`):** Replaced barrier patterns with `gen_lds_barrier()`, hoisted `inv_k`/`inv_v`, coalesced `uint32_t` stores, enabled `ldg_u16` and `GPREV4` decode paths.
4. **PLE zero-bounce `b_embd` & vector embed gather (`arch/common/rad_block_ple.h`, `core/runtime/issue.cpp`, `libgeneric/gen_model_bf16.hip`, `libgeneric/gen_rows.cpp`):** Vectorized `embed_lookup_q_bf16` (`V=16`) and marked `b_ids_dev` + `b_embd` as `RAD_BUF_PERSIST` while keeping `--ngram-placement disk/ram` liveness intact (eliminating redundant `op_embd` bounce).
5. **Prefill MoE 64-row down-projection tile (`libr4d/r4d_moe.hip`):** Enabled `dmt=4` 64-row down prefill tile for `i8a8h` (`W4==0 && I8`), driving `+2.5%` to `+5.1%` faster cold prefill across `16K`–`250K`.

### Smartest & Anti-Repetition Configuration (`radiance.yaml`)

For maximum intelligence and runaway reasoning-loop suppression on long multi-turn agentic sessions, the production `radiance.yaml` profile sets:

- **Bit-exact TP wire:** `tp-wire: exact` (removes lossy `wht6` quantization on prefill / large-batch all-reduces).
- **Highest Qwen4 reasoning tier + soft budget:** `reasoning-effort-map: high=xhigh` (paired with client `reasoning_effort: xhigh`; omitted as an unconditional server default so `enable_thinking: false` requests never trigger a Jinja HTTP 400 conflict) and `thinking-token-budget: 12288` (prevents unbounded `<think>` spirals from exhausting `max_tokens` before emitting tool calls/answers).
- **DRY + Penalty + Min-P sampling defaults:** `temp: 1.0`, `top-p: 0.95`, `top-k: 20`, `min-p: 0.01`, `presence-penalty: 0.35`, `repeat-last-n: 128`, `dry-multiplier: 0.5`, `dry-base: 1.75`, `dry-allowed-length: 4`, `dry-penalty-last-n: 2048`, `dry-sequence-breakers: ["\n",":","\"","<",">","="]` (retains `\n`, `<`, `>`, `=` XML tag breakers so parallel `<tool_call>` emission stays intact while suppressing repetitive reasoning loops and filler mantras).

### Verified Benchmarks (`v3.0.0` vs `v2.0.0` vs `v1.2.0`, Dual R9700 `gfx1201`, 235 W cap)

| Metric | `v3.0.0` Final (`exact` + DRY) | `v2.0.0` Smart (`exact` + DRY) | `v2.0.0` (`wht6` prefill) | `v1.2.0` (`d=3`, baseline) |
|---|---|---|---|---|
| **Cold model load / 248K GBNF vocab index** | **17.4 s / 64 ms** (`-32%` vs C++) | 17.9 s / 78–83 ms | 18.012 s / 78–83 ms | 18.651 s / 90–98 ms |
| **Single-stream decode (`c1`, `bench` / `cardclock --seed 42`)** | **313.20 tok/s** (**284** win / **7.70 ms** step) | 292.61 tok/s (278.4 win / 7.82 ms) | 298.24 tok/s (281 win / 7.78 ms `s=42`) | 302.65 tok/s (`269.4` `cardclock`) |
| **4-stream decode (`c4`, `bench` / `cardclock`)** | **590.44 tok/s** (**14.48 ms** step) | 563.43 tok/s (592.4 win / 14.43 ms) | **661.61 tok/s** (`14.50 ms` `s=42`) | 662.08–670.26 tok/s |
| **Prefill (`4K / 16K / 64K` exact wire)** | **10,070 / 11,276 / 11,407 tok/s** | 10,104 / 11,004 / 10,891 tok/s | 11,207 / 12,273 / 12,173 tok/s | 11,602 / 12,326 / 12,064 tok/s |
| **Prefill (`250K` cold / warm TTFT, needle PASS)** | **10,719.5 tok/s / 0.180 s** (`+5.1%` vs `v2.0.0` Smart) | 10,203.0 tok/s / 0.255 s | **11,324.3 tok/s** / 0.229 s | 11,006.2 tok/s / 0.238 s |
| **KLD vs BF16 (`1,157` pos)** | **0.018040 mean** (`96.456%` top-1, PPL `3.7042`) | **0.018040 mean** (`0` `LOSSY` steps) | 0.018040 mean (`96.456%` top-1) | 0.018040 mean (`96.456%` top-1) |
| **Verification (`Cargo` / `ISA` / `CTest` / `ELF` / `autodiagnose`)** | All 15 crates PASS / 0 / 239/239 / 0 / 4/4 | 176 / 0 / 253 / 0 / 4/4 | 176 / 0 / 253 / 0 / 4/4 | — / — / 253 / 0 / 4/4 |

### Model Format & Quality vs BF16

**Container & on-disk artifacts:** Self-contained Radiance **`RAD2`** (`qwen4exp`, little-endian) containers built from [`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` (`bf16/`)](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/tree/main/bf16), published at [`Muoniolalusta/Qwen4-35B-A3B-Uncensored-Radiance-IQ8R-HQ`](https://huggingface.co/Muoniolalusta/Qwen4-35B-A3B-Uncensored-Radiance-IQ8R-HQ):
- **Active serving file (DFlash2):** [`qwen4-35b-a3b-uncensored-iq8r-df2.rad`](https://huggingface.co/Muoniolalusta/Qwen4-35B-A3B-Uncensored-Radiance-IQ8R-HQ/resolve/main/qwen4-35b-a3b-uncensored-iq8r-df2.rad) (`54.23 GiB` container / `54.22 GiB` weight payload, `21,685` tensors, bundled DFlash2 drafter)
- **MTP variant:** [`qwen4-35b-a3b-uncensored-iq8r-mtp.rad`](https://huggingface.co/Muoniolalusta/Qwen4-35B-A3B-Uncensored-Radiance-IQ8R-HQ/resolve/main/qwen4-35b-a3b-uncensored-iq8r-mtp.rad) (`54.55 GiB` container, native `blk.40` MTP head)
- **Local BF16 reference (not re-uploaded; build from `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` `bf16/` via `rad-convert`):** `qwen4-35b-a3b-uncensored-bf16-mtp.rad` (`106 GiB` on disk)

**Tensor encoding breakdown (`IQ8R-HQ` via [`rad-info`](docs/TOOLS.md) + [`qwen4-35b-a3b-uncensored-iq8r-hq.recipe`](data/recipes/qwen4-35b-a3b-uncensored-iq8r-hq.recipe)):**

| Encoding | Tensors | Size | Share | Covered Components |
|---|---:|---:|---:|---|
| `i8*bf16[1x128]/fwht128` | 20,673 | 32.03 GiB | 59.1% | 256 routed experts, shared experts, attention (`qg/k/v/o`), GDN (`ssm_inz/out`), PLE K/V, DFlash2 linears (Hadamard-rotated symmetric int8, `group=128`, BF16 scale) |
| `fp8_e4m3*bf16[*x*]` | 1 | 19.07 GiB | 35.2% | `blk.1.ple_ngram.weight` in host RAM with exact 1.00x absmax-fitted scale (`2.296875 / 448 = 0.005126953125`, BF16 `0x3ba8`) |
| `bf16` | 844 | 2.17 GiB | 4.0% | Full vision tower (333 tensors), embeddings, RMSNorms, routers, GDN `a/b`, QSA indexer, PLE inject, DFlash2 conv & codebooks |
| `i8*bf16[1x128]` | 1 | 492.58 MiB | 0.9% | `output.weight` (`lm_head`, symmetric int8 `logits_gemm_i8`) |
| `fp8_e4m3*f32[1x64]` + `[1x128]` | 162 | 339.18 MiB | 0.6% | Hyper-connection mixers (`*_hc_up`, `*_hc_down`) & MTP entry projections |
| `u2*f16[1x128]-u8[1x128]` | 1 | 132.62 MiB | 0.2% | `mtp.draft_head.weight` (unused when DFlash2 serves) |

**Quality vs pure BF16 reference ([`docs/benchmarks/kld_v120.json`](docs/benchmarks/kld_v120.json), 6 domains / 1,157 positions):**

With `--tp-wire wht6 --tp-wire-min-kb 256`, every decode step up to `63` rows (`c1`–`c4`) stays **bit-exact** over P2P (`exact` wire), while `wht6` compression only activates on large prefill / `> 63`-row steps:

| Configuration | Mean KLD | Median KLD | p99 KLD | Top-1 Agreement | PPL (vs 3.7463 BF16 Ref) |
|---|---:|---:|---:|---:|---|
| **`IQ8R-HQ` + `i8` KV (`exact` decode wire)** | **0.018040** | **0.002405** | **0.16489** | **96.46%** (`96.456%`) | **3.7042** (`0.9888x`) |
| `IQ8R-HQ` + `bf16` KV (`exact` decode wire) | 0.018831 | 0.002496 | — | 96.02% | — |
| `IQ8R-HQ` + `i8` KV (`wht6` wire on all ops) | 0.025505 | 0.002522 | — | 94.04% | — |

Per-domain breakdown (`IQ8R-HQ` + `i8` KV, exact wire):

| Domain | Positions | Mean KLD | Median KLD | Top-1 Agreement |
|---|---:|---:|---:|---:|
| `math_proof` | 280 | 0.00900 | 0.001063 | 98.57% |
| `code_cpp` | 389 | 0.01366 | 0.000073 | 97.69% |
| `multilingual_cjk` | 66 | 0.01947 | 0.010050 | 95.45% |
| `reasoning_logic` | 134 | 0.02024 | 0.012754 | 94.78% |
| `json_tool` | 162 | 0.02944 | 0.007574 | 94.44% |
| `systems_rocm` | 126 | 0.03389 | 0.011421 | 92.86% |

### Quick Start (`v3.0.0`)

#### 1. Download the pre-quantized `.rad` container & config from Hugging Face

```sh
pip install -U huggingface_hub
mkdir -p /mnt/fast-storage/Qwen4-35B-A3B-Uncensored-rad

# Recommended: DFlash2 container (54.23 GiB) + config + checksums
hf download Muoniolalusta/Qwen4-35B-A3B-Uncensored-Radiance-IQ8R-HQ \
  qwen4-35b-a3b-uncensored-iq8r-df2.rad \
  radiance.yaml \
  SHA256SUMS \
  --local-dir /mnt/fast-storage/Qwen4-35B-A3B-Uncensored-rad

# Optional: also download the native MTP variant (54.55 GiB)
# hf download Muoniolalusta/Qwen4-35B-A3B-Uncensored-Radiance-IQ8R-HQ \
#   qwen4-35b-a3b-uncensored-iq8r-mtp.rad --local-dir /mnt/fast-storage/Qwen4-35B-A3B-Uncensored-rad
```

Verify file integrity before booting:

```sh
cd /mnt/fast-storage/Qwen4-35B-A3B-Uncensored-rad
sha256sum -c --ignore-missing SHA256SUMS
```

#### 2. Pull the tuned image & launch on dual R9700 (`gfx1201`) GPUs

Check your `video` and `render` group GIDs (`getent group video render | cut -d: -f3` — `44` and `992` on Ubuntu 24.04) and verify no other container holds `/dev/kfd` (`ls -A /sys/class/kfd/kfd/proc/` should be empty):

```sh
docker pull ghcr.io/drwolfen/qwen4-35b-a3b-r9700-radiance:v3.0.0

docker run -d --name qwen4-radiance \
  --device=/dev/kfd --device=/dev/dri \
  --group-add 44 --group-add 992 \
  --ipc=host --ulimit memlock=-1 \
  --security-opt seccomp=unconfined \
  --cpuset-cpus=0-95 \
  -e GPU_MAX_HW_QUEUES=1 \
  -e RADIANCE_SPEC_RECOVERY_V2=1 \
  -e RADIANCE_QSA_SCORE_NT=0 \
  -p 8000:8000 \
  -v /mnt/fast-storage/Qwen4-35B-A3B-Uncensored-rad:/models \
  ghcr.io/drwolfen/qwen4-35b-a3b-r9700-radiance:v3.0.0 \
  --config /models/radiance.yaml
```

#### 3. Verify the live endpoint (~18 s cold load)

```sh
curl -sf http://127.0.0.1:8000/v1/models
curl -sf http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-uncensored","messages":[{"role":"user","content":"Compute 17 * 23."}],"max_tokens":128}'
```

On this host, swap between `qwen4-radiance.service` and `deepseek-v41-affinity.service` safely (with KFD wait and Hermes config sync) via `~/.local/bin/switch-heavy-engine.sh {status|qwen4|affinity}`.

---

# radiance

An inference server for AMD GPUs written in C++20 and HIP. It serves language and vision-language models, embeddings, rerankers, speech recognition, text-to-speech, music, image, video and 3D generation behind one process and one port.

Its HTTP and WebSocket API speaks OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/images/*`, `/v1/audio/*`, `/v1/videos`, `/v1/realtime`), Anthropic (`/v1/messages`), vLLM (`/v1/rerank`, `/v1/classify`, `/metrics`, `/tokenize`) and llama-server (`/completion`, `/infill`, `/props`). Architectures, kernel libraries and quantisers are `.so` plugins using a stable C ABI ([`docs/PLUGIN.md`](docs/PLUGIN.md)).

**Hardware support:**
- **AMD RDNA4** (`gfx1200`, `gfx1201`, `gfx12-generic`): `libr4d` and `plugin/glm` (EXL3-V3 plugins are maintained out of tree).
- **AMD RDNA3** (`gfx110x`, `gfx11-generic`): `libr3d`.
- **AMD RDNA3.5** (Strix Halo `gfx1151`, `gfx1152`): `libhalo` (WMMA), with `libr3d` behind it.
- **AMD Vega 20** (`gfx906`, Instinct MI50/MI60, Radeon VII): `libv20`, built with `-DRAD_GPU_TARGETS=gfx906`.
- **AMD CDNA1** (`gfx908`, Instinct MI100): `libcdna`, built with `-DRAD_GPU_TARGETS=gfx908`.
- **Shared GPU fallback**: `libgeneric` supplies hardware-neutral HIP kernels behind every GPU kernel library.
- **CPU (x86-64)**: `libavx` (AVX-512 / AVX2+FMA / AVX / scalar) serves every model without a GPU.

Support development on [Patreon](https://patreon.com/StillDeadCode).

---

## Quick Start (Docker)

The host needs Docker and an `amdgpu` kernel driver supporting ROCm 10.1 (no host ROCm install required). Enable **Above 4G Decoding** and **Resizable BAR** in firmware for full performance.

The [`stilldeadcode/radiance`](https://hub.docker.com/r/stilldeadcode/radiance) image bundles kernels for `gfx1201`, `gfx12-generic`, `gfx11-generic` and `gfx1151`:

```sh
docker pull stilldeadcode/radiance
git clone https://codeberg.org/StillDeadcode/radiance.git
cp -r radiance/deploy/compose ~/radiance-compose && cd ~/radiance-compose
cp .env.example .env                 # set RADIANCE_MODELS, RADIANCE_API_KEY, device GIDs
docker compose -f tp2.yaml up -d     # tp1.yaml for 1 card, tp2.yaml for 2, tp4.yaml for 4
```

Each compose file serves multiple models behind one port, loading and swapping them on demand ([`docs/MULTIMODEL.md`](docs/MULTIMODEL.md)). Edit the matching `tp*.radiance.yaml` to keep only the models you have. See [`docs/DOCKER.md`](docs/DOCKER.md) for standalone `docker run` and custom `docker/build.sh` targets.

Send a request or open the web dashboard at `http://localhost:8000/`:

```sh
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"minicpm5-2b-iq8r","messages":[{"role":"user","content":"hi"}],"max_tokens":50}'
```

---

## Build from Source

Requires Linux, git, CMake 3.21+, Ninja, and C++20 (tested with the `clang` shipped in ROCm 10.1; ROCm 7.2 is also supported; set `ROCM_PATH` if not `/opt/rocm`).

```sh
git clone https://codeberg.org/StillDeadcode/radiance.git && cd radiance
./build.sh                                                 # build for attached GPUs + fast tests
./build.sh --no-hip                                        # host CPU backend only
cmake -S . -B build -G Ninja -DRAD_GPU_TARGETS='gfx1201'   # cross-compile for specific targets
```

To install, set `-DCMAKE_INSTALL_PREFIX=/opt/radiance` at initial configure time and run `cmake --install build`. (The compiled-in plugin search path comes from that prefix; from a build tree, set `RADIANCE_HOME=$PWD/build/radiance_home`.)

Create a `radiance.yaml` (see [`docs/GUIDE.md`](docs/GUIDE.md) and [`docs/MULTIMODEL.md`](docs/MULTIMODEL.md) for all keys):

```yaml
server:
  port: 8000
models:
  minicpm5-2b-iq8r:
    model: StillDeadcode/minicpm5-2b-iq8r   # local .rad, HF checkpoint dir, or HF repo id
```

```sh
export RADIANCE_HOME=$PWD/build/radiance_home
build/bin/radiance --config radiance.yaml --check
build/bin/radiance --config radiance.yaml
```

> Migrating from pre-2.0 CLI flags? Run `rad-yaml --model x.rad --tp 2 > radiance.yaml` to convert them.

---

## Supported Models

Radiance serves self-contained `.rad` containers (weights, tokenizer, chat template, and optional drafter/vision tower) as well as unquantised Hugging Face checkpoints directly. Ready-to-run containers and recipes are listed below; full architecture details live in [`docs/ARCHITECTURES.md`](docs/ARCHITECTURES.md).

### Text & Multimodal LLMs

| Family | Notable Models & Modalities | Pre-built Containers / Conversion |
|---|---|---|
| **Qwen3.5 / 3.6 / 3.8 / 4** | Qwen4-35B-A3B MoE (vision, DFlash2/MTP), Qwen3.8-27B (vision, DFlash2), Qwen3.6-35B-A3B MoE (MTP), Qwen3.8-Flash-Next MoE (vision, MTP), Qwen3-VL 32B | [Qwen4-35B-A3B IQ8R-RTN](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iq8r-rtn) · [Flash-Next IQR-V4](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4) · [27B IQ8R](https://huggingface.co/StillDeadcode/qwen3.8-27b-iq8r-dflash) · [27B IQR-V4](https://huggingface.co/StillDeadcode/qwen3.8-27b-iqr-v4) · [35B-A3B IQ8R](https://huggingface.co/StillDeadcode/qwen3.6-35b-a3b-iq8r) |
| **Gemma 3 & 4** | Gemma 4 12B / 26B-A4B MoE / 31B (vision, audio on E2B/E4B, DFlash2/MTP), TranslateGemma 27B | [31B EXL3-V3](https://huggingface.co/keptn/gemma4-31b-exl3) · [12B EXL3-V3](https://huggingface.co/keptn/gemma4-12b-exl3) · [TranslateGemma 27B](https://huggingface.co/StillDeadcode/translategemma-27b-i8) · [MedGemma 2 26B-A4B i8 TP2](https://huggingface.co/FrancyPantz/medgemma-2-26b-a4b-it-radiance-i8) |
| **GLM-5.3 / DeepSeek-V4.1 / ERNIE-5.5** | GLM-5.3-Flash (vision, MTP), DeepSeek-V4.1-Flash (vision, DSpark), ERNIE-5.5-Flash-Preview (DSpark) | [GLM-5.3 IQR-V4](https://huggingface.co/animusnull/glm-5.3-flash-iqr-v4) · [GLM-5.3 IQR-V4 + MTP](https://huggingface.co/AustinM731/glm-5.3-flash-iqr-v4-mtp) · [DeepSeek-V4.1](https://huggingface.co/bakon3/DeepSeek-V4.1-Flash-1017-uncensored-rad) · `rad-convert` |
| **OpenAI GPT-OSS** | GPT-OSS 120B MoE (128E top-4), GPT-OSS 20B MoE (32E top-4), Harmony reasoning & tool calls | [120B IQ4R-V4](https://huggingface.co/AustinM731/gpt-oss-120b-iq4r-v4) · [20B IQ4R-V4](https://huggingface.co/AustinM731/gpt-oss-20b-iq4r-v4) · `tools/gptoss_prep.py` + `rad-convert` |
| **Nemotron / Ling / Inkling / Flint** | Nemotron-3.5-Bolt 74B-A9B & E4B, Ling-3.0-tiny, Inkling 2 Mini (vision, DFlash2), Recursive Flint | [Inkling 2 Mini IQR-V4](https://huggingface.co/StillDeadcode/inkling-2-mini-iq4r-v4) · [Bolt-E4B EXL3](https://huggingface.co/keptn/nemotron-3.5-bolt-e4b-exl3) · [Flint IQ8R](https://huggingface.co/StillDeadcode/flint-iq8r) · [Ling-3.0-tiny](https://huggingface.co/StillDeadcode/ling-3.0-tiny-iq8r) |
| **MiniCPM / Spark / Muse / LFM / Hy-Memory / Raon** | MiniCPM5-2B (DSpark), Spark X2.6 4B (DSpark), Meta Muse Glimmer 30B (vision/video, DFlash2), LFM2/LFM3, Hy-Memory-30B-A3B, KRAFTON Raon-1 mini 30B-A4B (DFlash2) | [MiniCPM5-2B IQ8R](https://huggingface.co/StillDeadcode/minicpm5-2b-iq8r) · [Muse Glimmer IQ8R](https://huggingface.co/StillDeadcode/muse-glimmer-30b-iq8r-dflash) · [Spark X2.6](https://huggingface.co/gostar77/spark-x2.6-4b-radiance) · [Hy-Memory](https://huggingface.co/gostar77/hy-memory-30b-a3b-radiance) · `rad-convert` |
| **OCR & Decision** | Unlimited-OCR, Cloudflare Clef (27B / Flash), Convai Laya, akivet Mica, Liquid AI D1 | [Unlimited-OCR](https://huggingface.co/Aijuus/unlimited-ocr-bf16) · Clef (w8a8) · Laya (bf16) · Mica (w8a8) · D1 (w8a8) · `rad-convert` |

### Image, Video, Audio & 3D Generation

| Modality | Models | Pre-built Containers / Conversion |
|---|---|---|
| **Image** (`/v1/images/*`) | Qwen-Image 2.1 / Turbo, Qwen-Image-Edit-2511, MOSS-Image, Krea 2 Raw / Turbo, FLUX.3 [klein], SDXL & finetunes, Anima | [Qwen-Image 2.1](https://huggingface.co/StillDeadcode/radiance-qwen-image-2.1-iq8r) · [Turbo](https://huggingface.co/StillDeadcode/radiance-qwen-image-2.1-turbo-iq8r) · [Krea 2 Turbo](https://huggingface.co/StillDeadcode/krea-2-turbo-radiance-iq8r) · [FLUX.3](https://huggingface.co/StillDeadcode/radiance-flux-3-klein-iq8r) |
| **Video** (`/v1/videos`) | MiniMax-H3 / FastH3 (stereo audio), LTX-2.5 (stereo audio), Wan 2.2 TI2V-5B | [MiniMax-H3](https://huggingface.co/StillDeadcode/minimax-h3-i8) · [FastH3](https://huggingface.co/StillDeadcode/fasth3-8-step-v2-i8) · [LTX-2.5 Distilled](https://huggingface.co/StillDeadcode/radiance-ltx-2.5-distilled-iq8r) |
| **Speech & Music** (`/v1/audio/speech`) | Breeze-TTS-2 (streaming + WS), Fish Audio drama-3, MiniMax-Music3 (44.1 kHz stereo) | [Breeze-TTS-2](https://huggingface.co/StillDeadcode/radiance-breeze-tts2-bf16) · [Music3](https://huggingface.co/StillDeadcode/minimax-music3-bf16) · `data/recipes/drama3-i8.recipe` |
| **3D Shape** (`/generate`) | Hunyuan3D-2 | `rad-convert` |

### Embeddings, Rerankers & Speech Recognition

| Task | Models | Source |
|---|---|---|
| **Embeddings** (`/v1/embeddings`) | EmbeddingGemma 2 (text/image/video/audio), Qwen3-Embedding (0.6B/4B/8B), Nemotron-3.5-Embed (1B/8B), nomic-embed-text-v2-moe | Serve HF checkpoints directly or `rad-convert` |
| **Rerankers** (`/v1/rerank`) | Qwen3-Reranker (0.6B/4B/8B), Nemotron-3.5-Rerank 8B | Serve HF checkpoints directly |
| **ASR** (`/v1/audio/transcriptions`, `/v1/realtime`) | Qwen3-ASR 1.7B (30 languages, live WebSocket) | [Qwen/Qwen3-ASR-1.7B-hf](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf) |

> **Format note:** Legacy block-FP8, MXFP4 trunk, M2XFP4 and ParoQuant containers from 1.x are refused at startup; use BF16, IQ8R, IQR-V4, EXL3-V3 or GGUF containers instead.

---

## Convert a Checkpoint

`rad-convert` packs a Hugging Face or GGUF checkpoint into a `.rad` container using recipes from `data/recipes/` (use `scripts/hfget.sh <org/repo> <dir>` to download):

```sh
# Pack as-is (BF16)
build/bin/rad-convert /srv/models/hf/XHToken-Spark-X2.6-4B -o spark-x2.6-4b-bf16.rad --max-ctx 4096

# Quantise with a recipe and bundle a drafter
build/bin/rad-convert /srv/models/hf/google/gemma-4-31B-it -o gemma4-31b-q8-df.rad \
  --recipe data/recipes/gemma4-31b-dense-bf16-q8-df.recipe \
  --set quantization_config.quant_method=compressed-tensors \
  --draft-model /srv/models/hf/z-lab/gemma-4-31B-it-DFlash

# Inside Docker (recipes live in /opt/radiance/share/radiance/recipes/)
docker run --rm -v /srv/models:/models --entrypoint rad-convert stilldeadcode/radiance ...
```

See [`docs/TOOLS.md`](docs/TOOLS.md) for all `rad-convert`, `rad-sidecar`, `rad-info`, `rad-kbench` and `rad-tune` options.

---

## Test

```sh
ctest --preset fast   # inner loop (<15 s); build.sh runs this
ctest --preset host   # all CPU/host tests (~5 min)
ctest --preset gpu    # GPU tests (require exclusive access to cards)
ctest --preset full   # host + gpu + out-of-tree plugin rebuild (oot)
```

---

## Documentation

| Document | Contents |
|---|---|
| [`docs/GUIDE.md`](docs/GUIDE.md) | Configuration keys, memory/TP/context/speculation tuning, HTTP & WS API reference, operations |
| [`docs/MULTIMODEL.md`](docs/MULTIMODEL.md) | Multi-model fleet serving, parking/eviction, pools, hot reload |
| [`docs/DOCKER.md`](docs/DOCKER.md) | Docker image, compose files, `docker run` flags, custom builds |
| [`docs/PREPARING_YOUR_RIG.md`](docs/PREPARING_YOUR_RIG.md) | Bare-metal setup guide for a multi-GPU AMD Linux host |
| [`docs/TOOLS.md`](docs/TOOLS.md) | CLI tools (`rad-convert`, `rad-info`, `rad-kbench`, `rad-tune`, `rad-sidecar`, `rad-yaml`, etc.) and recipe syntax |
| [`docs/ARCHITECTURES.md`](docs/ARCHITECTURES.md) | Supported model plugins, geometry and per-family notes |
| [`docs/PLUGIN.md`](docs/PLUGIN.md) | Writing kernel, architecture and quantiser `.so` plugins (ABI 48) |
| [`docs/IMPLEMENTATION.md`](docs/IMPLEMENTATION.md) | Contributor guide, layout and build conventions |
| [`docs/OPS.md`](docs/OPS.md) | Machine-checked op schema contract between arch plugins and kernel libraries |
| [`docs/KERNELS.md`](docs/KERNELS.md) | Kernel libraries and running `rad-kbench` verification/benchmarks |
| [`docs/DIAGNOSE.md`](docs/DIAGNOSE.md) | Built-in `diagnose` self-measurement and `--autodiagnose` verification modes |
| [`docs/DISAGG.md`](docs/DISAGG.md), [`docs/CPU-TAIL.md`](docs/CPU-TAIL.md) | Disaggregated prefill/decode pools and CPU-tail expert execution |
| [`docs/QWEN4-35B.md`](docs/QWEN4-35B.md) | Qwen4-35B-A3B conversion, calibration, DFlash2 and serving guide |
| [`docs/IQR.md`](docs/IQR.md), [`docs/MOE-W4.md`](docs/MOE-W4.md) | Low-bit quantisation formats (IQR-V1..V4, W4/W5/W6 MoE experts) |
| [`docs/KV-STREAMING.md`](docs/KV-STREAMING.md), [`docs/QSA.md`](docs/QSA.md), [`docs/YARN.md`](docs/YARN.md) | Long-context subsystems (host-streamed KV, QSA, YaRN) |
| [`docs/TP3.md`](docs/TP3.md), [`docs/LORA-ROTATED.md`](docs/LORA-ROTATED.md) | Arbitrary-world-size tensor parallelism (TP3/TP4) and rotated-trunk LoRA |
| [`spec.md`](spec.md) | Engine architecture specification |

---

## License

[Apache-2.0](LICENSE), copyright Deadcode and the radiance contributors. Keep [`NOTICE`](NOTICE) with any copy or derivative. Model weights retain their respective upstream licenses. The Docker image includes third-party libraries under their own licenses (listed in `/usr/share/doc/THIRD-PARTY` inside the image).
