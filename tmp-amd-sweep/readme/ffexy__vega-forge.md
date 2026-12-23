# VEGA FORGE

## **121+ TG tok/s on 2 × AMD Instinct MI50**

**Qwen4-35B-A3B + DFlash2 on Vega 20 / gfx906.** A dual-GPU Furnace build with an authenticated OpenAI-compatible server, Web UI, and measured performance through 128K.

| **121.42** | **120.47** | **104.69** | **72.98** |
|---:|---:|---:|---:|
| TG tok/s at 8K | repetitive-code TG tok/s | production smoke TG tok/s | TG tok/s at 128K, F16 KV |

**Reviving Vega. Engineering every token.**

**[Quickstart](#run) · [Current settings](#current-verified-configuration) · [Benchmark evidence](https://github.com/ffexy/vega-forge-results) · [DFlash2 report](https://github.com/ffexy/vega-forge-results/blob/main/docs/DFLASH2.md)**

This repository contains `sixvolts/llamacpp-gfx906-furnace` at upstream commit `9e48825174260fe90190fbfeb80db46e024bcfe9`, the VEGA FORGE PLE pipeline patch, the Qwen4 DFlash2 ATTN_MIX capture, reproducible build files, and deployment configuration.

## Deploy Qwen4 on 2x AMD MI50

- [Benchmarks and deployment evidence](https://github.com/ffexy/vega-forge-results)
- [DFlash2 depth matrix and KV comparison](https://github.com/ffexy/vega-forge-results/blob/main/docs/DFLASH2.md)
- [Full Furnace benchmark report](https://github.com/ffexy/vega-forge-results/blob/main/docs/VEGA-FORGE-QWEN4-FURNACE-2026-12-08.md)

## Current verified configuration

- 2 × AMD Instinct MI50 / Radeon Pro VII, gfx906, 16 GiB VRAM each.
- Qwen4-35B-A3B Heretic Q4_K_M.
- DFlash2 Q8_0 draft, `n_max=3`, `p_min=0`, pinned to `ROCm1`.
- Qwen4 DFlash2 ATTN_MIX target-layer capture based on upstream PR #33695.
- Layer split, both ROCm devices, Flash Attention, F16 KV, one slot.
- PLE table on CPU: `-ot per_layer_token_embd=CPU`.
- Batch 2048, microbatch 1024, context window 139392 tokens.
- Built-in Web UI, OpenAI-compatible API, and `/metrics`.

The production smoke request reached **104.69 TG tok/s**. The measured depth matrix reaches **121.42 TG tok/s at 8K**, **89.88 at 64K**, and **72.98 at 128K with F16 KV**. These are single-run measurements on the documented prompts, not general throughput guarantees.

## Build

Requirements: Docker, AMD kernel drivers, `/dev/kfd`, and `/dev/dri`.

```bash
scripts/build.sh
```

The Dockerfile uses the public ROCm gfx906 image pinned by digest and builds `llama-server`, `llama-cli`, `llama-bench`, and `llama-perplexity` from this source tree. No compiled binaries are committed.

## Run

Place the target and DFlash2 GGUF files in the same directory. Set their paths and an API key:

```bash
export MODEL=/absolute/path/Qwen4-35B-A3B-heretic-Q4_K_M.gguf
export DFLASH2_FILE=/absolute/path/Qwen4-35B-A3B-DFlash2-Q8_0.gguf
export LLAMA_API_KEY='replace-with-a-long-random-key'
scripts/run-qwen4.sh
```

Defaults:

- `VEGA_HOST=127.0.0.1`
- `PORT=18090`
- `CTX=139392`
- `DRAFT_DEVICE=ROCm1`
- `DFLASH2_N_MAX=3`
- `DFLASH2_P_MIN=0`
- `BATCH=2048`
- `UBATCH=1024`
- `CACHE_RAM=2048`
- `IMAGE=vega-forge:local`
- `LORA_FILE` is optional and empty by default

Open `http://127.0.0.1:18090/` and use `http://127.0.0.1:18090/v1` as the OpenAI base URL. Model alias: `qwen4-heretic`.

For a private overlay address, set `VEGA_HOST` explicitly and keep it out of public configuration. The launcher requires `LLAMA_API_KEY`; do not expose an unauthenticated listener.

The DFlash2 weights are based on [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). A BF16 GGUF conversion is published at [ponzles/Qwen4-35B-A3B-DFlash2-FP4-GGUF](https://huggingface.co/ponzles/Qwen4-35B-A3B-DFlash2-FP4-GGUF). The measured Q8_0 file was produced locally with `llama-quantize`; model files are not redistributed here.

## Optional Russian Fix LoRA

The launcher accepts the Rank-1 [Russian Fix LoRA](https://huggingface.co/0xHgageface/Qwen4-35B-A3B-Russian-Fix-LoRA), intended to reduce CJK and unintended English leakage in Russian answers while preserving code and technical terms.

Download `qwen4-35b-a3b-ru-fix.gguf` into the same directory as the target model and enable it explicitly:

```bash
export LORA_FILE=/absolute/path/qwen4-35b-a3b-ru-fix.gguf
scripts/run-qwen4.sh
```

`LORA_FILE` is optional; omitting it preserves the original DFlash2 behavior. The adapter is Apache-2.0 and is not redistributed here. Russian-output quality and DFlash2 acceptance with this adapter have not been measured on this deployment yet.

## Systemd

`systemd/vega-forge-qwen.service.example` is a user-service example. Adapt the launcher path and `EnvironmentFile` location to the host, then enable it with `systemctl --user`. Boot-before-login requires `loginctl enable-linger <user>`.

## Source and license

Upstream source is MIT-licensed. Preserve upstream copyright and license notices. VEGA FORGE additions are also provided under MIT; see [NOTICE.md](NOTICE.md).

Model files, API keys, private addresses, compiled binaries, and raw logs are intentionally excluded.
