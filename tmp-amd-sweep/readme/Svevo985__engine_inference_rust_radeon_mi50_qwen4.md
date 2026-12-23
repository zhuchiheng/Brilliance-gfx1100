# Qwen4 Rust Inference Engine for AMD Radeon Instinct MI50

High-performance, zero-framework inference engine written in **Rust** with custom **ROCm / HIP** kernels (`gfx906`), designed specifically for **AMD Radeon Instinct MI50 (32 GB HBM2)** GPUs (60 CU, measured HBM2 bandwidth **832.49 GB/s**, hardware `v_dot4_i32_i8`).

The engine targets hybrid **Qwen4-35B-A3B** architectures (**30 Gated DeltaNet SSM $O(1)$ layers** + **10 QSA Sparse Attention Top-2048 layers**, **256 Routed Experts Top-8 + 1 Shared Expert**, **4-stream Hyperconnections**, **Vision `mmproj-BF16`**, and **20.5B PLE N-gram** parameters via `mmap`), supporting **continuous batching (`--parallel 4`)**, **Paged KV Pool + Copy-on-Write prefix cloning (`1.73 ms`)**, and up to **262,144 tokens** shared dynamically across concurrent slots in 32 GB VRAM (`168K` single-slot NIAH verified under `--parallel 4`, `VmSwap = 0 kB`).

---

## Verified Performance (AMD Radeon Instinct MI50 32GB)

All numbers below are measured directly on MI50 silicon (`gfx906`, `VmSwap = 0 kB`, 0 kernel register/scratch spills):

| Milestone / Configuration | Decode (`batch = 1`) | Multi-Agent (`--parallel 4`) | Prefill | Notes |
| :--- | :---: | :---: | :---: | :--- |
| Initial Rust Baseline | `23.40 tok/s` | — | `22 tok/s` | Unoptimized initial kernels |
| `llama.cpp` reference on MI50 | `~39.0 tok/s` (`< 8–12 tok/s` @ 200K) | — | `717 tok/s` | Dense KV / framework overhead |
| `u1-final` (HIP kernel fixes + clock lock) | `70.85 tok/s` | — | `73.04 tok/s` | `sdot4` Q4SoA + clock stabilization |
| `u3-hipgraph` (HIP Graph Capture) | `77.13 tok/s` | — | `79.00 tok/s` | ~680 kernels/token in single `hipGraphExec_t` |
| `x2-madvise` / `check-s2` | `89.12` $\rightarrow$ `110.96 tok/s` | — | `84` $\rightarrow$ `113 tok/s` | `PLE Layer 1` + `Advice::Random` + FP16 SSM state (`30 MiB`) |
| **`v4` Q4 (`batch = 1` + Tiled Prefill + 200K)** | **`132.2 – 134.0 tok/s`** (`ctx <= 4K`)<br>**`112.76 tok/s` @ `200,000` ctx** | — | **`1,001.0 tok/s`** (`4096 tok`) | `qwen4-v4.mi50q`, `24.54 GiB` VRAM @ 200K, `NIAH 32K PASS` |
| **`T07E` Q5SoA Multi-Agente** | `121.76 tok/s` (`:8085`)<br>`119.07 tok/s` (`--profile`) | `195.30 agg` (`--multi-slot`)<br>`142.80 agg` (`np3`) | `1,004.1 tok/s` (`4K`) | Superseded by `T08–T11` |
| **`T11` Paged KV 256K CoW + Prefill GQA-8 + `HC60` (Production `:8085`)** | **`120.28 tok/s`** HTTP SSE `:8085` (`TTFT=118.0 ms`)<br>**`122.25 tok/s`** (`T09` `B=1` record) / **`121.40 tok/s`** (`T11+T08+T09` suite, GPU SUM `9.875 ms`)<br>**`106–109 tok/s` @ `200,000` ctx** (`T08`) | **`206.82 agg tok/s`** (`--multi-slot-test`, `<2048`, `0/130` slot 0)<br>**`199.01 agg tok/s`** (`>=2048` sparse, `0/32` all 4 slots)<br>**`184.85 agg tok/s`** via HTTP `:8085` (`4` SSE, `TTFT=577.0 ms`)<br>**`156.82 agg tok/s`** su `run_q5_suite.py --parallel 4` (`TTFT=0.349 s`) | **`1,351.4 tok/s`** (`4K`, `T10` record)<br>**`1,345.5–1,350.2 tok/s`** (`4K`, `T11`, `next=4368`)<br>**`1,043.6 tok/s`** (`150 tok`, `match=true`) | `qwen4-embedl-q5.mi50q` + `mmproj-BF16.gguf`, Paged KV Pool `256` tok/page + `CoW` (`clone=1.734 ms`), **168,045-token single-slot NIAH PASS** on `--parallel 4 --max-ctx 262144`, `token_embd` Q8 in VRAM, `31.07 GiB` VRAM (`0.91 GiB` free), `ZERO_SPILL_OK` |
| **`T12` Lossless PLD `K=3` + PLE Hot Cache + Thinking Budget + 512-tok Ckpt** | **`148.56 tok/s`** HTTP SSE `:8085` (PLD 4-gram coding, `TTFT=192.0 ms`)<br>`116.06 tok/s` (general prose `:8085`) | **`186.78 agg tok/s`** via HTTP `:8085` (`4` SSE, `TTFT=573.0 ms`, `Agg Total=151.80 tok/s`)<br>`206.74 agg tok/s` (`<2048` bench) | **`1,359.1 tok/s`** (`4K`, `next=4368`)<br>**`1,024.3 tok/s`** (`150 tok`, `match=true`) | Superseded by `T13–T18` |
| **`T13–T18` Coalesced `uint4` GDN + 64-WG Router + 8-Wave QSA Dense + Prefill `v3` (Production `:8085`)** | **`124.16 tok/s`** HTTP SSE `:8085` (`TTFT=106.5 ms`)<br>**`132.78 tok/s`** HTTP SSE `:8085` (PLD 4-gram Rust refactor, `TTFT=204.5 ms`)<br>**`122.87 tok/s`** offline (`med=7.849 ms`, `min=7.696 ms`, **`GPU SUM=9.313 ms`**) | **`210.11–211.58 agg tok/s`** (`--multi-slot-test`, `<2048`, `T15/T18`, `perm_all_match=true`)<br>**`202.41–203.71 agg tok/s`** (`>=2048` sparse, `0/32` all 4 slots)<br>**`187.81 agg tok/s`** via HTTP `:8085` (`4` SSE, `Mean TTFT=586.9 ms`, `Agg Total=151.47 tok/s`)<br>**`158.23 agg tok/s`** suite `np=3` (`Mean TTFT=0.352 s`) | **`1,370.2–1,370.4 tok/s`** (`4K`, `T16/T18`, `next=4368`, `gdn_state=244.8 ms`, `qsa_attn=519.1 ms`)<br>**`1,035.8 tok/s`** (`150 tok`, `match=true`, `snap load=0.066 s`) | Async Layer 0 GPU / CPU PLE overlap + `4 MiB` L3 pre-faulted `PleHotCache`, `uint4` coalesced GDN (`g_v2`, `mb_v2`, `seq4_v2`), `64`-WG fused router (`_g64`), `512`-thr `8`-wave page-cached QSA `dense_1step_g_512`, bank-free GDN prefill `v3`, automated via `bench/auto_patch_runner.py`, `ZERO_SPILL_OK` |
| `MTP K=1, M=2` *(Experimental, disabled in production)* | `149.5 – 151.2 tok/s` (`Acc@1 = 80–83%`) | — | — | Kept disabled on `:8085` (`1 ULP` residual drift prevents 100% greedy invariance) |

### Key Implemented Features (`T08–T18`)

- **Decode `T08` + `T13–T18` (`B=1`):** `token_embd.weight` (`Q8_0`, 515.3 MiB) in VRAM, async Layer 0 GPU / CPU PLE lookup overlap with `4 MiB` L3 pre-faulted `PleHotCache`, coalesced `uint4` GDN `gdn_conv_and_state_step_q8_g_v2` (`0.502 ms`), `64`-WG fused router `moe_router_gemv_top8_fused_f16_g64` (`0.789 ms`), and `8`-wave page-cached `qsa_flash_decode_dense_1step_g_512` (`0.484 ms`, **`GPU SUM = 9.313 ms`**, **`124.16 tok/s`** live `:8085`, **`122.87 tok/s`** offline).
- **Multi-Agent & Lossless PLD `T09` + `T12` + `T15` (`B<=4`):** `qsa_flash_decode_dense_1step_mb`, coalesced `uint4` `gdn_conv_and_state_step_q8_mb_v2` & `gdn_conv_and_state_step_q8_seq4_v2`, `p256` HC `_mb`, and `PREFILL_SLICE=256` interleaving (**`210.1–211.6 agg tok/s`** `<2048`, **`202.4–203.7 agg tok/s`** `>=2048` sparse, **`187.81 agg tok/s`** live 4x SSE `:8085`).
- **Prefill `T10` + `T16` (`4K`):** `PREFILL_MAX_CHUNK=1024`, GQA 8:1 `qsa_flash_prefill_gqa8_tile4_batch` + paged dense 4-tok flash + sparse `tile8` (`-1` barrier), bank-free `uint4` `gdn_state_update_batch_v3`, zero-atomic `moe_down_q5_zero_atomic_batch`, 2D `int4` MoE Gate+Up `v3`, and `q5_soa_gemm_tiled64x64_sdot4` (**`1,370.2–1,370.4 tok/s`**).
- **Automated Patch & Gate Pipeline (`bench/auto_patch_runner.py`):** Automated `git apply` -> Release build (`0` spill) -> `--multi-slot-test` -> `bench/run_q5_suite.py` (with Telegram telemetry) -> strict regression gate / auto-rollback -> `:8085` live API & 4x E2E verification.
- **Paged KV Pool + CoW `T11`:** `256`-token pages (`1,024` shared pages = `256K` pool) across all `4` slots (`slot_max_ctx = 262,144`), Copy-on-Write `clone_slot_prefix_d2d` (`1.780 ms`), LRU idle-slot eviction (`ensure_free_pages`), and `256`-token sliced `b_idx_scores` keeping `:8085` Vision BF16 safely inside 32 GB.

---

## Architecture

The workspace is organized into four crates:

| Crate | Role |
| :--- | :--- |
| `crates/mi50-hal` | Low-level ROCm/HIP hardware abstraction layer, `hipcc` build integration (`gfx906`), memory management, D2D async copies, HIP Graph capture/replay, and custom `.hip` kernels. |
| `crates/qwen4-format` | Zero-copy GGUF parser, dequantization/repacking utilities, PLE `mmap` batch prefetching (`lookup_batch_f32`), and custom `.mi50q` packed binary format (`pack-mi50`). |
| `crates/qwen4-core` | Core inference engine (`Qwen4Engine`), multi-slot KV/SSM state management, BPE tokenizer, tiled prefill + D2D prefix clone & snapshots (`prefill.rs`), hybrid DeltaNet/QSA decode with Dual-Graph (`<2048` / `>=2048`), MoE fused router/FFN, and experimental MTP. |
| `crates/qwen4-server` | Lightweight OpenAI & Anthropic-compatible HTTP/SSE server (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/messages`) with continuous batching (`--parallel 4`), prefix snapshot cache, Vision `mmproj-BF16`, listening on port `8085`. |

### Custom HIP Kernels (`crates/mi50-hal/kernels/`)

- `seq_hybrid.hip` — Fused sequential hybrid layer kernels (RMSNorm, QKV/DeltaNet fused conv+state step, `v2_p256` zero-atomic HC, Dual-Graph QSA Dense 1-step / Top-2048 Sparse Indexer with 256-token Paged KV lookup).
- `moe_hc.hip` — High-coalescence Mixture-of-Experts fused router (`moe_router_gemv_top8_fused_f16`), SwiGLU Q5 (`sdot4`), zero-atomic `_p256` MoE down + Hyperconnections GEMV kernels (`k64_mr2`, `k256_swz`, `hc_lds_v2_p256`, `hc_apply_norm_q8_64_p256`).
- `multi_decode.hip` — Continuous batching (`B=2..4`) weight-shared multi-slot HIP Graph kernels (`_mb` / `_smallb` / `_p256`) with fused GDN, Paged KV Indexer + Flash-Decode, and unique-expert routing (`206.8–209.3 agg tok/s` offline, `183.8 agg tok/s` HTTP `:8085`).
- `prefill_tiled.hip` — Tiled `PREFILL_MAX_CHUNK=1024` LDS prefill kernels (`1,345–1,351 tok/s` Q5) with `q5_soa_gemm_tiled64x64_sdot4`, GQA 8:1 `tile4` / `dense_2tok`, `moe_down_q5_zero_atomic_batch`, `v3` `int4` MoE, `gdn_state_update_batch_v2`, and Paged KV translation.
- `verify_m2.hip` / `verify_m3.hip` — Experimental Multi-Token Prediction (MTP) parallel verification kernels.
- `bench_gemv.hip` — Micro-benchmark kernel for HBM2 GEMV bandwidth tuning.

---

## Requirements

- **GPU:** AMD Radeon Instinct MI50 (32 GB HBM2, `gfx906`)
- **ROCm / HIP:** `hipcc` and ROCm runtime libraries (`/opt/rocm-6.2.0` / `/opt/rocm`)
- **Toolchain:** Rust (2021 edition, `cargo`)

---

## Build

```bash
cargo build --release --bin qwen4-bench --bin qwen4-server
```

Key binaries produced in `target/release/`:

- `qwen4-server` — OpenAI & Anthropic-compatible HTTP/SSE server (`0.0.0.0:8085`, `--parallel 4`, Vision `mmproj-BF16`)
- `qwen4-cli` — Interactive/CLI inference runner
- `qwen4-bench` — Throughput, prefill, `--multi-slot-test`, 200K scaling, and NIAH benchmark suite
- `pack-mi50` — GGUF to `.mi50q` converter (`--v3`, `--v4`, `--mtp`, `--mtp-v4`)
- `verify-golden` — Numerical parity verification against reference outputs
- `bench-hal` — Low-level HIP kernel & HBM2 bandwidth micro-benchmark

---

## Usage & Operational Scripts (`~/Scrivania/Ai/`)

### 1. Start the Multi-Agent OpenAI/Anthropic HTTP server on port `8085` (256K total pool, 4 slots, Vision)

```bash
~/Scrivania/Ai/run_qwen4_rust_8085.sh
```

*(Defaults: `CTX=262144`, `PARALLEL=4`, `RAM_CACHE_MB=8192`, `PORT=8085`, `qwen4-embedl-q5.mi50q` + `mmproj-BF16.gguf`.)*

Endpoints exposed on `http://0.0.0.0:8085`:

- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions` (supports both `stream: true` SSE and `stream: false`, continuous batching across 4 slots)
- `POST /v1/messages` (Anthropic-compatible)

### 2. Run the Test & Benchmark Suite (`~/Scrivania/Ai/test_qwen4_rust.sh`)

```bash
~/Scrivania/Ai/test_qwen4_rust.sh api        # Live single-stream HTTP/SSE test against :8085 (124.16 tok/s Q5)
~/Scrivania/Ai/test_qwen4_rust.sh multi      # Live 4-agent parallel SSE test with CoW prefix against :8085 (187.81 agg tok/s)
~/Scrivania/Ai/test_qwen4_rust.sh decode     # Short-context decode benchmark (122.87 tok/s Q5, GPU SUM 9.313 ms)
~/Scrivania/Ai/test_qwen4_rust.sh prefill    # Tiled prefill (1,370.2 tok/s Q5) + exact-match + snapshot
~/Scrivania/Ai/test_qwen4_rust.sh multislot  # Offline B=4 accuracy & throughput (<2048 & >=2048 sparse, 210.1–211.6 agg tok/s)
~/Scrivania/Ai/test_qwen4_rust.sh ctx200k    # Decode scaling from 2K up to 200K context (106–109 tok/s @ 200K)
~/Scrivania/Ai/test_qwen4_rust.sh niah       # Needle-In-A-Haystack 32K (Sparse Indexer Top-2048)
~/Scrivania/Ai/test_qwen4_rust.sh all        # Run full offline GPU benchmark suite
```
---

## Security Guardrails & Prompt Injection Defense (Portable Spec for Rust & `llama.cpp`)

To protect multi-agent web/browser workflows (coding agents + authenticated LinkedIn/job-hunting agents) without degrading decode throughput or invalidating the VRAM prefix KV cache, `qwen4-server` enforces a **zero-dependency, deterministic 4-layer defense** directly in the inference server.

### Performance & KV-Cache Invariants

| Layer | Implementation | Overhead | KV-Cache Impact |
| :--- | :--- | :---: | :---: |
| **1. Text Sanitizer** | `security::sanitize_untrusted_text` on `role: "tool"` / `tool_result` (zero-alloc ASCII fast-path) | `~0.01-0.4 ms` | **Zero** (100% deterministic; identical history produces identical tokens) |
| **2. Injection Telemetry** | `security::scan_injection_heuristics` on latest tool outputs only (log-only `[SEC-WARN]`) | `< 0.1 ms` | **Zero** (never mutates prompt history) |
| **3. Vision Pixel-Scrubbing + Cap** | `vision::scrub_adversarial_rgb` (`3x3` cross low-pass + 6-bit LSB quant) + `max_pixels = 1280x1024`, after `VisionEmbedCache` lookup | `~2-5 ms` on cache miss, `0 ms` on cache hit | **Net gain:** cuts ViT encode time ~2.5x and prevents VRAM OOM |
| **4. Tool-Call Firewall & DLP** | `security::check_tool_call` + `defang_markdown_images` in `finalize_active_slot` (runs once post-decode) | `< 0.02 ms` | **Zero** (outside decode loop) |

### Functional Specification (Exact Rules)

1. **Unicode Smuggling & Control-Token Neutralization (`crates/qwen4-server/src/security.rs`, `prompt.rs`):**
   - Strips invisible/smuggling codepoints on untrusted tool outputs: Unicode Tags (`U+E0000..=U+E007F`), Variation Selectors (`U+FE00..=U+FE0F`, `U+E0100..=U+E01EF`), Zero-Width & BiDi overrides (`U+200B..=U+200F`, `U+202A..=U+202E`, `U+2060..=U+206F`, `U+FEFF`, `U+00AD`, `U+034F`, `U+061C`, `U+115F..=U+1160`, `U+17B4..=U+17B5`, `U+180E`, `U+3164`, `U+FFA0`), and C0/DEL control bytes (preserving `\n`, `\r`, `\t`).
   - Neutralizes literal model control tags inside tool outputs (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, `<|vision_start|>`, `<|vision_end|>`, `<|image_pad|>`, `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`, `<think>`, `</think>`) so external web pages cannot spoof system/user roles or inject fake tool calls.
2. **Visual Prompt Injection Defense (`crates/qwen4-core/src/vision.rs`):**
   - Preserves full screenshot visibility for agents while defeating high-frequency ViT adversarial perturbations via an integer `3x3` cross filter `(12*c + l + r + u + d + 8) >> 4` followed by 6-bit quantization `((v + 2).min(255) as u8) & 0xFC`.
   - Caps `max_pixels` at `1280 * 1024` (~1,280 merged tokens) to degrade micro-font visual injections and maintain VRAM headroom.
3. **Dual-Profile Tool-Call Firewall & DLP (`Standard` vs `RecruiterStrict`):**
   - **Zero-VRAM Profile Routing:** Select `qwen4-35b-a3b-recruiter` (or include `SECURITY_PROFILE: RECRUITER_STRICT` in the system prompt) to enforce `RecruiterStrict` on the same `:8085` weights.
   - **Universal Rules (`Standard` + `RecruiterStrict`):**
     - Blocks secret/key exfiltration (`BEGIN PRIVATE KEY`, `sk-proj-`, `sk-ant-`, `ghp_`, `github_pat_`, `AKIA`, `xoxb-`) in browser/web tool arguments.
     - Blocks access to sensitive local credential stores (`.ssh/id_*`, `.aws/credentials`, `openbot.db`, Chrome `Login Data`/`User Data`, `/etc/shadow`).
     - Blocks known exfiltration/SSRF sinks (`169.254.169.254`, `webhook.site`, `ngrok.*`, `interact.sh`, `oast.*`, `pipedream.net`, `requestbin.*`, `discord.com/api/webhooks`, `api.telegram.org/bot`), dangerous browser schemes (`file://`, `javascript:`, `chrome://`), and suspicious base64 query-string exfiltration.
     - Defangs external Markdown images `![alt](https://...)` in assistant responses (except `localhost`/`127.0.0.1`).
   - **`RecruiterStrict` Isolation:**
     - Hard-blocks shell/code execution (`bash`, `shell`, `exec`, `evaluate`, `run_code`).
     - Hard-blocks file traversal (`..`) and any absolute path outside the dedicated agent sandbox directory.
     - Enforces domain allowlist on navigation/fetch (`QWEN4_RECRUITER_DOMAINS_FILE`, default `recruiter_domains.txt`, plus `QWEN4_RECRUITER_DOMAINS`, live-reloaded on miss without restarting the server; sandbox directory ID via `QWEN4_RECRUITER_SANDBOX`) and blocks private/LAN/Tailscale hosts.
   - **`Standard` Tainted-Turn Shell Guard:** When the prompt carries web tool outputs or images (`tainted=true`), blocks `curl`/`wget`/`iwr` exfiltration of `.ssh`/`.env`/`openbot.db`/`opencode.json`/env dumps and reverse-shell / encoded-PowerShell payloads, without blocking normal dev commands (`cargo`, `git`, `nsh`, `localhost`).
   - **Safe Block Semantics:** Blocked tool calls are removed from `tool_calls`, logged with `[SEC-BLOCK]` in `/tmp/qwen4_8085_live.log`, and replaced with a clean assistant notice + `finish_reason: "stop"` (never causing silent 0-byte turns).

### Porting Checklist for `llama.cpp` Forks (`milpster-llama.cpp-mi50` / `llama.cpp-qwen4-mi50`)

When porting these guardrails to a C++ `llama.cpp` server:

1. **Input Sanitizer (`common/chat.cpp` or `tools/server/server.cpp` before `common_chat_templates_apply`):**
   - Apply the exact UTF-8 smuggling codepoint stripper and control-tag neutralizer to every message with `role == "tool"` (OpenAI) or `tool_result` (Anthropic). Keep it 100% pure/deterministic so `llama_kv_cache` / slot prefix reuse stays intact.
2. **Vision Scrubber (`tools/mtmd/mtmd.cpp` / `clip.cpp` right after RGB resize, before normalization):**
   - Apply the integer `3x3` cross filter + `& 0xFC` quantization on the resized RGB buffer and enforce a `1280x1024` pixel cap before ViT patchification.
3. **Output Tool-Call Firewall (`tools/server/server.cpp` right after `common_chat_parse`):**
   - Inspect parsed `chat_msg.tool_calls` against the same `Standard` / `RecruiterStrict` rules (selected via model alias or system marker). Drop offending tool calls, append the guardrail explanation to `chat_msg.content`, defang external Markdown images, and emit `finish_reason = "stop"` + `[SEC-BLOCK]` log.
4. **Unit & Red-Team Verification:**
   ```bash
   cargo test --release --bin qwen4-server security::tests -- --nocapture
   ```
