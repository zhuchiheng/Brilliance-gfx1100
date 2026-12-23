# RX 9070 XT 16GB + 48GB RAM + Brilliance `v2026.12.20` (Qwen4-35B-A3B)

> **Windows 11 Local LLM Engineering Showcase** — Pushing a single **AMD Radeon RX 9070 XT 16GB (`gfx1201`)** + **48GB DDR4-3600** + **i5-14600K** running **Qwen4-35B-A3B Unbound v1.4 (`IQ4R-V4` + `DFlash2`)** to **`494.51 tok/s` sustained** structured code (`495.68 tok/s` at `576 MiB`), **`438.95 tok/s` sustained** real Python REST API code (`1536 tok`), **`9.02 ms/step`** best step latency (`adaptive`; `12.70 ms` `fixed-7`), **`9,621 tok/s`** 30K cold prefill, **`392,460`-token (`~392K`) live deep-context** (`7,358 tok/s` prefill in `53.34s`, **`117.8 tok/s`** decode, `5.48 GiB` pure-VRAM `i8` KV, `0` dropped), and **working cross-restart `--prefix-cache-save` persistence** (`123.80 MiB` reloaded in **`0.1 s`** via our self-compiled **Issue #46** patch!) — all with **0 warnings** and **0 intelligence loss**.
>
> *(Looking for the earlier 32GB-RAM + `12.14` C++ patch archive? See [qwen4-16g-win-agent-deploy](https://github.com/765pro72/qwen4-16g-win-agent-deploy).)*

![Radiance Live Mid-Decode Telemetry — 392 tok/s (English)](screenshots/02c_radiance_live_392tps_english.png)

![Radiance 1m Zoom Sustained Plateau — 196 tok/s live / 100% accept / 6.43 tok/step (desktop 9.95 GiB VRAM)](screenshots/02d_radiance_1m_plateau_english.png)

![Brilliance Win11 Control Dashboard](screenshots/01_router_control_dashboard.png)

---

## Hardware & Software Stack

| Component | Spec |
| --- | --- |
| **GPU** | AMD Radeon RX 9070 XT 16GB (`gfx1201`, Adrenalin `26.12.1`) |
| **iGPU** | Intel UHD Graphics 770 (browsers / QQ / netdisk offloaded) |
| **CPU** | Intel Core i5-14600K (Qwen4 pinned to 6 P-cores `0x555`, `AboveNormal`) |
| **RAM** | 47.72 GiB DDR4-3600 (4× genuine Micron 8Gb Rev.E C9, symmetric 24G+24G dual-channel) |
| **OS** | Windows 11 Enterprise 26H2 (Build 26300), MPO disabled (`OverlayTestMode=5`) |
| **Engine** | [Brilliance](https://github.com/adamczhang/Brilliance) `v2026.12.20` (Radiance `2.11.0`, ABI `52`, FFmpeg `libavformat 62.12.103`, + our Issue #46 C++ patch, `libr4d_qwen4`, `BRILLIANCE_COPY_KERNELS=1`, `BRILLIANCE_EVENT_SPIN=1`, `BRILLIANCE_PRIORITY=above`) |
| **Models** | `Qwen4-35B-A3B` Unbound v1.4 (`IQ4R-V4` + `DFlash2`) & OpenUncensored (`qwen4-chat`) |

---

## Verified Benchmark Progression (`qwen4-256k-fast`, Pure-VRAM 256K `i8` KV)

Same `4096 tok` streaming SVG Pelican prompt across real-world desktop troubleshooting:

| Stage | State | Decode Speed | Total Time | VRAM Experts | `I mover` Slab |
| --- | --- | ---: | ---: | ---: | ---: |
| Before | 32GB-era `host-pool=10G`, `RAM store 2.03 GiB`, VRAM contention | `47.9 tok/s` | `87.03 s` | `2,360` (`3.50 GiB`) | `0` |
| + 48GB zero-copy | `weights-disk-tier: false`, `host-pool=13G` (background headless Chrome using `3.85 GiB`) | `113.8 tok/s` | `36.63 s` | `1,496` (`2.22 GiB`) | `0` |
| + VRAM reclaimed | Background headless test exited, `AboveNormal` priority | `195.5 tok/s` | `21.79 s` | `3,769` (`5.60 GiB`) | `2,266` |
| **Final (`0` warnings)** | **`gpu-headroom=896 MiB`, `prefix-cache=3072 MiB`, `BRILLIANCE_EVENT_SPIN=1`, clean `I link=48.7 GB/s`** | **`272.7 tok/s`** | **`14.09 s`** | **`3,792` (`5.63 GiB`)** | **`2,289` + `2.66 GiB` KV loan** |

Peak verified runs on `v2026.12.18-r2` + 48GB DDR4-3600:
- **Live Mid-Decode REST API Framework (`8,192 tok` in `25s`)**: **`392 tok/s` live mid-decode (`>400 tok/s` curve peak!)**, **`~328 tok/s` sustained**, `11.94 ms/step`, `78.0%` acceptance, `KV 3,432 / 262,216` (`0` dropped)
- **Warm Expert Residency (`I mover` KV + arena loan)**: **`6,330 / 10,230` experts in VRAM (`9.40 GiB`)**, `3,900` pinned (`5.79 GiB`), **`0 B` RAM store**, **`0 B` disk**
- **Pure code (2048 tok, high repeat)**: **`360.98 eng / 335.93 wall tok/s`** (`75.4%` draft accept, `13.76 ms/step`)
- **Pure code (HTTP server w/ tests, 2048 tok)**: **`242.1 tok/s`** (`TTFT 0.42s`, `8.88s`)
- **SVG Pelican (3812 tok)**: **`272.7 tok/s`** (`TTFT 0.12s`, `14.09s`, **`best_ms=10.05 ms`**, `avg_ms=12.76 ms`)
- **30.6K Cold Prefill**: **`9,621.3 tok/s`** (`3.86 s`)
- **128K Deep Context (`127,539 tok`)**: **`8,501.4 tok/s`** prefill (`17.45 s`), **`104.43 tok/s`** decode
- **In-RAM Multi-Conversation Prefix Cache (`prefix-cache-mib: 3072`)**: `6,587 tok` cold `3.16s` → switch away → switch back **`0.44s`** (`6,144 cached_tokens`, **`7.1×` faster**)
- **Old Weight (`qwen4-chat`, OpenUncensored 256K)**: **`177.6 tok/s`** cold 1st-turn `xhigh` reasoning (`23.92s`, `best=12.35 ms`, `0 warnings`)

---

## Why Deep Context (128K–512K) Never Collapses

Most 16GB local deployments look fast at 4K–8K tokens, then collapse to single-digit `tok/s` (or OOM) as soon as KV cache spills to system RAM or SSD. This build avoids that cliff by design:

| Mechanism | Concrete Effect (Measured) |
| --- | --- |
| **Pure-VRAM `i8` KV cache** | **`2.81 GiB`** for `256K` (`5.48 GiB` for `512K`) lives **100% inside RX 9070 XT VRAM** — **0 KV paging, 0 SSD swap**. |
| **Elastic `I mover` borrowing** | At shallow context, idle KV slots (**`2.66 GiB`**) + activation arena (**`1.34 GiB`**) are dynamically lent to hot MoE experts (`6,330 / 10,230` VRAM experts = `9.40 GiB` → **`392 tok/s` live / `>400` peak**). As context grows, slots return cleanly without spilling KV. |
| **Hybrid linear attention (DeltaNet) + zero-copy pinned experts** | **`RAM store 0 B`**, **`0 B` disk** (`weights-disk-tier: false`). At **`128K` (`127,539 tok`)**, prefill still holds **`8,501.4 tok/s`** (only **`-11.6%`** vs `30.6K`'s `9,621.3 tok/s`) and decode holds **`104.43 tok/s`**. |
| **High auto-compaction ceiling** | Comfortable full-context speed pushes DSH auto-compaction from `72K` up to **`208K`** on the `256K` tiers (**`448K`** on `512K`). |
| **In-RAM multi-conversation prefix cache** | `prefix-cache-mib: 3072` keeps **`293,904 tokens`** resident in DDR4 — switching away and back to a `6,587 tok` thread resumes in **`0.44s`** (**`7.1×` faster** than cold `3.16s`). |

**Live `1m`-zoom deep-context proof — `210,772 / 262,216` KV tokens (`80.4%` full, `2.28 GiB` pure-VRAM `i8` KV, `0` dropped, `116 tok/s` live / `~135` curve peak, even while desktop apps leave only `9.95 GiB` VRAM):**

![Radiance Live 210K Deep-Context Decode — 116 tok/s, 0 KV dropped](screenshots/02e_radiance_128k_deep_context_english.png)

---

## 5-Variant Zero-Loss A/B Sweep (`qwen4-256k-fast`)

All completed variants passed greedy output match (`True`). Only zero-loss winners were kept:

| Variant | `29.4K` Prefill | `CODE_1536` | `PELICAN_2048` | `best / avg ms` | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| **`A_baseline` (current prod)** | `9.14 s` | `140.2 tok/s` | **`196.0 tok/s`** | **`15.12 / 26.47`** | **✅ Winner (kept)** |
| `B_sdma` (`BRILLIANCE_SDMA=1`) | `7.89 s` | `148.7 tok/s` | `162.0 tok/s` (`-17%`) | `17.30 / 28.25` | ❌ Slower decode + SDMA risk |
| `C_draft_vram` | — | — | — | — | ❌ Rejected (DFlash2 has no routed MoE head) |
| `D_draft_agg` (`stop=0.55, min=3, suffix=4`) | `8.48 s` | `131.5 tok/s` | `149.5 tok/s` (`-24%`) | `18.86 / 31.29` | ❌ Longer low-conf drafts hurt |
| `E_static_noncoh` (`deterministic: true`) | `9.48 s` | `93.3 tok/s` (`-33%`) | `46.9 tok/s` (`-76%`) | `45.79 / 69.91` | ❌ Disables `I mover` `2.66 GiB` KV loan |

---

## `v2026.12.20` Upgrades & Engineering Breakthroughs

1. **Issue #46 Self-Compiled Fix & Graceful `Ctrl-Break` Persistence** ([`patches/issue46_windows_prefix_cache.patch`](patches/issue46_windows_prefix_cache.patch)):
   - Patched both Windows bugs in `v2026.12.20` (`core/mem/prefix_file.cpp` adds `O_BINARY` under `_WIN32` to prevent `0x1A` text-mode EOF truncation; `win/os/os_win32.cpp` queries `TokenOwner` alongside `TokenUser` in `owner_only_file()` so elevated Administrator processes accept files owned by `BUILTIN\Administrators`).
   - Wired `CREATE_NEW_PROCESS_GROUP` + `radiance.exe --send-ctrl-break <pid>` into `scripts/brilliance_router.py` so model swaps / unloads cleanly flush `.radcache` to disk.
   - **Verified end-to-end**: cold `4,140 tok` prompt (`1.045s`) → graceful shutdown saved `129,808,545` B (`123.80 MiB`) → full process restart reloaded **`1,042 entries (4,168 tokens), 2 snapshots, 1 session in 0.1 s`** (`0` warnings, `0` io errors) → very first post-restart request hit **`cached_tokens: 4,096` (`98.9%`)**. Patch posted upstream to [Issue #46](https://github.com/adamczhang/Brilliance/issues/46#issuecomment-7889188695).
2. **Dual-Profile `draft-depth` Specialization** (warm-vs-warm A/B on `v2026.12.20`, `0` loss):
   - **`qwen4-256k-fast` & `qwen4-512k-long` (Unbound v1.4, coding/agent workhorse)** → `draft-depth: fixed` (`+42.3%` pure code `239.6 → 341.1 tok/s` heavy desktop; **`438.95 tok/s`** pure code / **`494.51 tok/s`** structured code clean desktop, `4,010` VRAM experts, `640 MiB` headroom, `0` warnings).
   - **`qwen4-chat` (OpenUncensored, creative/thinking/SVG)** → `draft-depth: adaptive` (`stop: 0.65`, `+19.6%` faster creative thinking `212.6` vs `177.8 tok/s`, **`9.07 ms`** best step).
3. **`320K` (`327,680`) Pure-VRAM Elastic KV Tier + `vision-tower-placement: disk`**:
   - Upgraded `qwen4-256k-fast` and `qwen4-chat` to **`327,680` physical KV** (`3.48 GiB` pure-VRAM `i8` KV; **`3.33 GiB` / `2,240` slots lent back to hot experts** on short prompts → **`436.64 / 488.31 tok/s`** with zero regression!).
   - Set `vision-tower-placement: disk` across all 3 profiles (saves `852 MiB` pinned host RAM).
   - **Bonus `392K` live proof**: `392,460`-token prompt auto-scaled to `512K`, cold-prefilled in **`53.34s` (`7,358 tok/s`)**, and still decoded at **`117.8 tok/s`** (`5.48 GiB` pure-VRAM `i8` KV, `0` dropped).
4. **`--replace-draft` `+5 ms/step` Mystery Solved**:
   - `profile-ops: true` proved `0 ms` DFlash2 GPU overhead (`3–5 us/op`). The entire penalty was **cold OS page cache** on the `20.48 GiB` `blk.1.ple_ngram.weight` inside freshly written 42 GB containers (`9.52 ms/call` cold → **`0.024 ms/call`** warm, **400×** speedup; warm parity **`9.02` vs `9.04 ms`**).

---

## Clean 3-Tier Architecture (Native Vision, Zero Disk KV Swap)

| Profile ID | Model | Physical KV | Draft Depth | Auto-Compact (DSH) | Vision |
| --- | --- | --- | --- | --- | --- |
| `qwen4-256k-fast` (default) | Unbound v1.4 (`IQ4R-V4` + `DFlash2`) | `327,680` (`320K`) `i8` pure-VRAM | `fixed` (7) | **`256K`** (`contextWindow: 327680`) | Native (`disk`, `4096` patches) |
| `qwen4-chat` | OpenUncensored (`IQ4R-V4` + `DFlash2`) | `327,680` (`320K`) `i8` pure-VRAM | `adaptive` (`0.65`) | **`256K`** (`contextWindow: 327680`) | Native (`disk`, `4096` patches) |
| `qwen4-512k-long` | Unbound v1.4 (`IQ4R-V4` + `DFlash2`) | `524,288` (`512K`) `i8` pure-VRAM | `fixed` (7) | **`448K`** (`contextWindow: 524288`) | Native (`disk`, `4096` patches) |

> **DSH NEXT compaction formula**: `trigger = floor(min(contextWindow * 0.8, contextWindow - 65536))` — setting `contextWindow: 327680` triggers compaction cleanly at **`262,144` (`256K`)**, leaving `64K` headroom inside the physical `327,680` KV cache (`524288` triggers at `458,752` = `448K`).

---

## Upstream Feedback & Bugs Filed

- **[Issue #42](https://github.com/adamczhang/Brilliance/issues/42)** *(Implemented & Closed by `adamczhang` in `v2026.12.18-r2`!)*: Proposed Windows 16GB RDNA4 ergonomics — **all three** (`adaptive-vram-mib`, `vision-tower-placement: disk`, `thinking-temperature`) were accepted and shipped upstream.

![Upstream Acceptance on Issue #42](screenshots/05_upstream_issue42_accepted.png)

- **[Issue #39](https://github.com/adamczhang/Brilliance/issues/39#issuecomment-7883271938)**: Posted `RX 9070 XT` + `48GB` + `Adrenalin 26.12.1` + `v2026.12.18-r2` control data point (0 `hipError`, 0 `0xD1` BSODs).
- **[Issue #46](https://github.com/adamczhang/Brilliance/issues/46)** *(Self-patched & verified on `v2026.12.20`! [Patch + logs posted](https://github.com/adamczhang/Brilliance/issues/46#issuecomment-7889188695))*: Fixed two Windows bugs blocking `--prefix-cache-save` reload:
  1. `win/os/os_win32.cpp:745` (`owner_only_file`): elevated Administrator files default to `BUILTIN\Administrators` (`TokenOwner`), failing `EqualSid(owner, TokenUser)`.
  2. `core/mem/prefix_file.cpp:420`: `::open()` omits `O_BINARY` on Windows, hitting premature EOF on `0x1A` inside binary KV cache files.

## Bonus: Native Windows ROCm 7.2.1 Anime Generation (ComfyUI)

See [`docs/COMFYUI_ROCM721_9070XT.md`](docs/COMFYUI_ROCM721_9070XT.md) for our uncensored `Anima Turbo v1.2b` (`12.1s` cold @ `1024×1024`) + `WAI Illustrious v17` (`18.0s` cold / `3.82 it/s`) setup on the same RX 9070 XT (key gotcha: keep `PYTORCH_TUNABLEOP_ENABLED=0` on ROCm 7.2.1 Windows to avoid `WanVAE` hangs).

---

## Repository Contents

- [`configs/`](configs/) — Verified `radiance-256k.yaml` (`320K`, `fixed`), `radiance-chat-256k.yaml` (`320K`, `adaptive`), `radiance-512k.yaml` (`512K`, `fixed`)
- [`patches/`](patches/) — Verified `issue46_windows_prefix_cache.patch` (`v2026.12.20` C++ fix for cross-restart `.radcache` persistence)
- [`scripts/brilliance_router.py`](scripts/brilliance_router.py) — Auto-swap router with `v2026.12.20` support, graceful `Ctrl-Break` `.radcache` flush, dynamic VRAM headroom (`640 MiB` clean desktop), 48GB host budget, P-core pinning, game auto-yield & Chinese dashboard
- [`scripts/IGPU-GUARD.ps1`](scripts/IGPU-GUARD.ps1) — Smart display-aware GPU preference guard (auto-follows UHD 770 when display cable moves to motherboard)
- [`scripts/START-BRILLIANCE.bat`](scripts/START-BRILLIANCE.bat) & [`scripts/run_igpu_guard_silent.vbs`](scripts/run_igpu_guard_silent.vbs) — Clean launcher & zero-flash silent logon wrapper
- [`screenshots/`](screenshots/) — Live control dashboard & Radiance telemetry screenshots

---

## 中文速览

单卡 **RX 9070 XT 16GB + 48GB DDR4-3600 + Win11 + Brilliance `v2026.12.20`（自编译修复 Issue #46）** 实战优化总结：
- **速度跃迁**：骑车鹈鹕 SVG 从最初 `47.9 tok/s` (`87s`) 一路优化到 **`272.7 tok/s` (`14.09s`)**，单步最好 **`9.02 ms`**（`adaptive`）/ **`12.70 ms`**（`fixed`）；`v2026.12.20` 干净桌面（`640 MiB` 余量、`4,010` 热专家、`0` 警告）持续实测 **规整结构化代码 `494.51 tok/s`（`576 MiB` 下 `495.68 tok/s`）**、**普通纯代码 `438.95 tok/s`**、**深度思考写复杂代码 `188.7–201.5 tok/s`**；**`392,460` token（近 40 万字）冷读 `53.34s`（`7,358 tok/s`）后仍稳 `117.8 tok/s`**。
- **架构与持久化升级**：主力档无损升级至 **`320K`（`327,680`）纯显存弹性 `i8 KV`**（`256K` 自动压，短对话借回 `3.33 GiB` 零掉速），全系 `vision-tower-placement: disk` 省出 `852 MiB` 锁定内存；自编译修复 **Issue #46**（`O_BINARY` + `TokenOwner`）并接入优雅 `Ctrl-Break` 退出存盘，实测重启后端 **`0.1 s` 恢复 `123.80 MiB` 前缀缓存（`4096 / 4140` 首条直接命中）**。
- **双模型分工 & 谜案破案**：`Unbound v1.4`（写代码/干活）配 `draft-depth: fixed`（纯代码 **`+42.3%`**），`OpenUncensored`（思考/创意/画画）配 `draft-depth: adaptive`（创意 **`+19.6%`**）；`profile-ops` 证实 `--replace-draft` 本身 **0 ms GPU 额外开销**，此前慢 `5 ms/step` 全是新文件 `20.48 GiB` `ple_ngram` 冷盘缺页所致（热缓存后暴降 **400×**）。

