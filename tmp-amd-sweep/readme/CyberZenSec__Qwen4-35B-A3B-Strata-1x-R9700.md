# Qwen4-35B-A3B on 1× AMD Radeon AI PRO R9700 32 GB — `309 tok/s` Solo · `8,769 tok/s` Prefill · `414 tok/s` @ `c=8` · `8×128K` All-VRAM (Prebuilt Strata `v0.2.34`)

![AMD Radeon AI PRO R9700 32 GB — Qwen4-35B-A3B Strata Recipe](assets/r9700-366tps-twitter.png)

Reproducible, zero-compile recipe for serving **Qwen4-35B-A3B (`UD-IQ4_XS`)** on a **single AMD Radeon AI PRO R9700 32 GB (`gfx1201`, RDNA4, Linux ROCm HIP)** while keeping **100% of MoE experts (`10,240 / 10,240`) resident in VRAM** with zero evictions — updated for **[Strata v0.2.34](https://github.com/Niko1221/Strata/releases/tag/v0.2.34)** (`strata-q4-lite-0.1.84-linux-x86_64-hip-rx9070.tar.gz`, which now ships **prebuilt at `W=64`** with bundled ROCm 7 libs, Hybrid Tree32 DFlash2, Q4_0 draft head, shared paged all-VRAM KV + CoW, and lane-cell decode attention disabled by default).

> **Huge leap in prebuilt Strata `v0.2.34` (`0.1.84` HIP `rx9070`, zero custom patches):**
> - **Prebuilt `W=64` out of the box:** No Docker/ROCm source compile required — `strata-q4-lite-0.1.84-linux-x86_64-hip-rx9070.tar.gz` now defaults to `STRATA_WINDOW_MAX_T=64` for `gfx1200;gfx1201`.
> - **`8×128K` ALL-VRAM (`1.05M` slot ctx, `5,018 MiB` free VRAM) + `40/41` quality:** Enabling `STRATA_SHARED_KV_POOL=1 STRATA_PREFIX_COW=1` with `STRATA_R9700_Q4=1` (mitigated) hits **`217.7 / 308.5 / 147.0 tok/s` solo** (`+82%` code / `+63%` JSON vs `v0.2.33` baseline), **`406.8 tok/s @ c=8`** (**`413.8 tok/s`** at `8×32K`), **`8,314 tok/s` 27K prefill**, and passes **`40/41` (97.6%) + `4/4 c=4` + `8/8 c=8`** (`4/4` 32K + 115K all-VRAM needle recall).
> - **Faster stock `BATCH_DF2=1` (`MAXX=3`):** Jumps to **`237.2 tok/s @ c=2`** (`+37%` vs `v0.2.33` stock DF2), **`288.5 tok/s @ c=4`** (`+39%`), **`355.0 tok/s @ c=8`** (`+25%`), and **`8,769 tok/s`** 27K prefill.
> - **Critical `v0.2.34` R9700 Workarounds (auto-applied by `serve.sh`):**
>   - **[Issue #10026](https://github.com/Niko1221/Strata/issues/10026) *(still reproduces in `v0.2.34`)*:** Unmitigated `STRATA_R9700_Q4=1` + `--batch 8` still drops to **`8/16`** on fast-probe (`json=1/6, tools=3/6`). Setting **both** `STRATA_R9700_Q4_PF_W16_BF16=0` and `STRATA_R9700_Q4_PF_PA_Q8=0` restores **`40/41` + `4/4 c=4` + `8/8 c=8`** while keeping all fast decode/prefill gains.
>   - **[Issue #10027](https://github.com/Niko1221/Strata/issues/10027):** Keep `STRATA_SELECT_WMMA=0` to prevent `GCVM_L2_PROTECTION_FAULT_STATUS: 0x00801031` at token `28,672` under `--kv-resident`.
>   - **[Issue #10247](https://github.com/Niko1221/Strata/issues/10247) *(new in `v0.2.34`)*:** **Do NOT combine `STRATA_KQP_R9700=1` with `STRATA_R9700_Q4=1`** — doing so deadlocks the GPU on the first 4-token verify window (`flags A/B/M raised` → 60s watchdog kill → HTTP 503). For `UD-IQ4_XS`, use `STRATA_R9700_Q4=1` (it is `+35%` faster at `c=8` than `STRATA_KQP_R9700=1` alone: `413.8` vs `305.5 tok/s`).

---

## Verified Results — Strata `v0.2.34` (`0.1.84` Prebuilt `W=64` HIP `rx9070`, `1× R9700 32 GB`)

Engine: **Official `strata-q4-lite-0.1.84-linux-x86_64-hip-rx9070.tar.gz` (`W=64`) + Control `0.1.84`** (self-contained ROCm 7 libs + `strata-vision-hip`)  
Quants: **`UD-IQ4_XS`** (`10,240/10,240` GPU experts) · **`Q8_0`** Engram/PLE (`--ple-io mmap`/`direct`) · **`int8`** all-VRAM KV · **`DFlash2 Q4_0` + `Q4_0` selector** (`213 MiB`, R9700 `44.5 MiB` Q4_0 draft head + Hybrid Tree32) · zero-doorbell graph ON

| Configuration (`1× R9700 32 GB`, `Qwen4-35B-A3B UD-IQ4_XS`, `temp=0`, `seed=42`) | Solo (code / json / prose) | `c=2` | `c=4` | `c=6` | `c=8` | 27K Prefill | All-VRAM KV & Free VRAM | Deterministic Gate |
|---|---|---:|---:|---:|---:|---:|---|---|
| **`v0.2.34` Prebuilt `R9700_Q4=1` + `SHARED_KV_POOL=1` + `PREFIX_COW=1`** *(default `8x128k-shared`, `BATCH_DF2=0`)* | **`217.7 / 308.5 / 147.0`** | `156.5` | `266.1` | **`358.0`** | **`406.8`** | **`8,314`** | **`8×128K` ALL-VRAM** (`262K` cells, **`5,018 MiB` free**) | **`40/41`** (`97.6%`) + `4/4 c=4` + `8/8 c=8` |
| **`v0.2.34` Prebuilt `R9700_Q4=1`** *(`8x32k-vram`, `BATCH_DF2=0`)* | `197.4 / 271.6 / 136.6` | `150.8` | `255.9` | `325.5` | **`413.8`** | `7,628` | `8×32K` (`5,724 MiB` free) | — |
| **`v0.2.34` Prebuilt `R9700_Q4=1` + `BATCH_DF2=1`** *(`8x32k-vram`, `MAXX=3`)* | `179.5 / 257.6 / 147.7` | **`237.2`** | **`288.5`** | `323.8` | `355.0` | **`8,769`** | `8×32K` (`4,380 MiB` free) | — |
| `v0.2.34` Prebuilt `STRATA_KQP_R9700=1` alone (`8x32k`, `BATCH_DF2=0`) | `187.3 / 246.2 / 137.8` | `150.4` | `239.8` | `278.8` | `305.5` | `6,362` | `8×32K` (`7,598 MiB` free, `131K` shared KV) | `15/16` fast probe |
| `v0.2.33` + PRs `#10035–#10037` (`8×128K` all-VRAM, `BATCH_DF2` ladder) | `156.6 / 218.0 / 125.9` | `192.5` | `238.4` | `268.0` | `343.7` | `7,965` | `8×128K` (`524K` cells, `2,166 MiB` free) | `40/41` + `4/4 c=4` + `8/8 c=8` |
| `v0.2.33` stock `R9700_Q4=1` (`8×32K`, `BATCH_DF2=0`) | `119.7 / 189.8 / 95.3` | `142.1` | `247.9` | `328.7` | `379.6` | `7,883` | `8×32K` (`4,552 MiB` free) | `14/41` unmitigated (`#10026`); `≥40/41` w/ flags |
| `v0.2.34` unmitigated `R9700_Q4=1` (`#10026` check) | — | — | — | — | — | — | `8×32K` (`5,724 MiB` free) | **`8/16` FAIL** (`json=1/6, tools=3/6`) |

*Full sanitized JSON receipts: [results/r9700_v0234_results.json](results/r9700_v0234_results.json) (earlier `v0.2.33` bridge and `v0.2.32` receipts preserved in [results/r9700_v0233_bridge_results.json](results/r9700_v0233_bridge_results.json) and [results/gfx1201_v0232_results.json](results/gfx1201_v0232_results.json)).*

---

### Deep Context (`128K–256K`) & Resident GPU Vision Profiles (`10,240/10,240` Experts)
| Profile (`PROFILE=`) | Lanes × Ctx (Total) | KV & Hot VRAM | Vision | Solo Code | Multi-Lane Agg (`c=4 / 6 / 8`) | Long Prefill & Depth Decode (`ORION-9173402` PASS) | Free VRAM |
|---|---|---|---:|---:|---|---|---:|
| **`8x128k-shared`** *(default `v0.2.34`)* | `8 × 128K` (**`1.05M`**) | `int8` shared paged **100% VRAM** (`262K` cells + CoW) | Text-only | **`217.7`** | **`266.1` / `358.0` / `406.8`** | **`8,314 tok/s`** @ 27K · `4/4` 32K–115K recall | **`5,018 MiB`** |
| **`6x256k-vision`** *(best deep + vision)* | `6 × 256K` (**`1.57M`**) | `int8` `48K` hot/lane (`5.60 GiB`) | **GPU (`951 MiB`)** `16` img in **`4.21s`** | `159.6` | `188.8` / `225.4` / — | `905 tok/s` @ 237.7K · `101.3` dec | `3,938 MiB` |
| **`4x256k-vision`** *(fastest deep 256K)* | `4 × 256K` (**`1.05M`**) | `int8` `96K` hot/lane (`5.67 GiB`) | **GPU (`951 MiB`)** `8` img in **`2.86s`** | `159.8` | `189.7` / — / — | **`2,415 tok/s`** @ 237.7K · `102.5` dec | `3,370 MiB` |
| **`8x256k-vision`** *(2.1M ctx + vision)* | `8 × 256K` (**`2.10M`**) | `k8v4` `48K` hot/lane (`6.58 GiB`) | **GPU (`951 MiB`)** `8` img in `3.68s` | `148.2` | `187.3` / `222.7` / `243.9` | `683 tok/s` @ 237.7K · `104.4` dec | `3,026 MiB` |
| **`8x128k-hot80k`** | `8 × 128K` (**`1.05M`**) | `int8` `80K` hot/lane (`8.54 GiB`) | Text-only | `159.8` | `193.8` / `225.9` / `247.4` | **`2,967 tok/s`** @ 120.5K · `110.8` dec | `2,152 MiB` |

*Vision & 256K streamed-KV numbers from earlier [results/gfx1201_r9700_results.json](results/gfx1201_r9700_results.json) baseline (`10,240/10,240` experts, `strata-vision-hip` strictly on GPU with `vision_cpu_fallback: false`).*

---

## Why This Recipe Works (Key Tricks)

1. **Golden Rule — Never Trade GPU Experts for Extra Hot KV:**
   - Every winning profile holds **`10,240 / 10,240` (100%)** MoE experts in VRAM (`~18.5 GiB`) with zero-doorbell HIP graphs active.
2. **Use `v0.2.34` Shared Paged All-VRAM KV (`STRATA_SHARED_KV_POOL=1 STRATA_PREFIX_COW=1`):**
   - Unlocks **`8 × 128K` (`1.05M` slot ctx)** completely in VRAM (`262K` shared int8 KV cells = `2.64 GiB`) with **`5,018 MiB` free VRAM** and zero KV streaming overhead.
3. **Always Keep `#10026` & `#10027` Workarounds Enabled (`R9700_SAFE_PREFILL=1`, default):**
   - Stock `STRATA_R9700_Q4=1` + `--batch 8` still drops to `8/16` on `v0.2.34` without `STRATA_R9700_Q4_PF_W16_BF16=0 STRATA_R9700_Q4_PF_PA_Q8=0`. `serve.sh` sets all three safety flags automatically.
   - Never combine `STRATA_KQP_R9700=1` with `STRATA_R9700_Q4=1` on `v0.2.34` ([Issue #10247](https://github.com/Niko1221/Strata/issues/10247)).
4. **Choose `BATCH_DF2=0` vs `BATCH_DF2=1` by Workload:**
   - **`BATCH_DF2=0` (default):** Peak solo (`218 / 309 tok/s`) and peak `c=6..8` (`358 / 407–414 tok/s`).
   - **`BATCH_DF2=1` (`MAXX=3`):** Peak `c=2..4` interactive throughput (`237.2 tok/s @ c=2`, `288.5 tok/s @ c=4`, `8,769 tok/s` prefill).
5. **Keep the `20.3 GiB` PLE Table on NVMe/SSD (`--ple-io direct` or `mmap`):**
   - Works on 32 GB RAM hosts without `mlock()` thrashing — never place the PLE GGUF on a spinning HDD. On `≥ 64 GB` RAM hosts, set `PLE_IO=ram` with `LimitMEMLOCK=infinity`.

---

## Step-by-Step Setup

### 1. Hardware & OS Prerequisites
- **GPU:** 1× AMD Radeon AI PRO R9700 32 GB (`gfx1201`, RDNA4)
- **System RAM:** ≥ 32 GB (with `PLE_IO=direct` or `mmap` on NVMe/SSD); ≥ 64 GB if using `PLE_IO=ram`
- **Software:** Linux x86_64 with `amdgpu` kernel driver (Linux 6.8+)

### 2. Get Prebuilt Strata `v0.2.34` (`0.1.84` `W=64` HIP `rx9070` — Recommended)

Zero compilation needed — the official `v0.2.34` `hip-rx9070` tarball already compiles at `W=64` with bundled ROCm 7 libraries and `strata-vision-hip`:

```bash
export STRATA_HOME="$HOME/strata-qwen4-r9700"
mkdir -p "$STRATA_HOME/bin-gfx1201-w64" "$STRATA_HOME/control"
curl -fL -o /tmp/strata-hip.tar.gz \
  https://github.com/Niko1221/Strata/releases/download/v0.2.34/strata-q4-lite-0.1.84-linux-x86_64-hip-rx9070.tar.gz
curl -fL -o /tmp/strata-ctrl.tar.gz \
  https://github.com/Niko1221/Strata/releases/download/v0.2.34/strata-control-0.1.84-linux-x86_64.tar.gz
tar -xzf /tmp/strata-hip.tar.gz -C "$STRATA_HOME/bin-gfx1201-w64"
tar -xzf /tmp/strata-ctrl.tar.gz -C "$STRATA_HOME/control"
rm -f /tmp/strata-hip.tar.gz /tmp/strata-ctrl.tar.gz
```

*(Optional: if you prefer building native `gfx1201` from source inside ROCm 7.0 Docker, run `./build.sh`.)*

### 3. Prepare Model Weights & Packs
Place your Qwen4-35B-A3B files on NVMe/SSD under `$STRATA_HOME/models/`:
1. **Trunk GGUF (`UD-IQ4_XS`):** `$STRATA_HOME/models/trunk40-UD-IQ4_XS.gguf`
2. **PLE / Engram GGUF (`Q8_0`):** `$STRATA_HOME/models/Qwen4-35B-A3B-engram-Q8_0.gguf_file`
3. **Pack metadata + tokenizer (`pack/`):** Generated via `terminal/tools/iq_pack.py --compat-bf16`
4. **DFlash2 `Q4_0` + `Q4_0` selector (`dflash2-q4sel.pack`, `213 MiB`):** Generated via `terminal/tools/dflash2_pack.py --q4_0 --q4_0-selector`
5. **Expert profile (`expert-profile-40x256-real.bin`):** Generated via `terminal/tools/make_profile.py` (or `qwen4_neutral_profile.py`)
6. **Draft vocabulary (`draft_vocab_en.bin`):** Copy from `$STRATA_HOME/control/data/draft_vocab_en.bin` into `$STRATA_HOME/models/draft_vocab_en.bin` (or set `DRAFT_VOCAB="$STRATA_HOME/control/data/draft_vocab_en.bin"`)
7. **Vision projector (optional, for `*-vision` profiles):** `$STRATA_HOME/models/mmproj-BF16.gguf`

### 4. Launch Server
```bash
# Default (v0.2.34): 8x128K all-VRAM shared KV + CoW (218/309 solo, 406.8 c=8, 8.3K prefill, 5.0 GiB free, 40/41 gate)
./serve.sh

# Peak c=8 raw throughput (8x32K private all-VRAM: 413.8 tok/s @ c=8, 5.7 GiB free)
PROFILE=8x32k-vram ./serve.sh

# Best c=2..4 interactive mode (237.2 @ c=2, 288.5 @ c=4, 355.0 @ c=8, 8,769 tok/s prefill)
PROFILE=8x32k-vram BATCH_DF2=1 ./serve.sh

# Bit-exact mode (disables STRATA_R9700_Q4)
R9700_FAST=0 ./serve.sh

# Deep 6x256K (1.57M ctx) + resident GPU vision
PROFILE=6x256k-vision ./serve.sh
```

For systemd deployment, adapt [systemd/qwen4-strata-r9700.service.example](systemd/qwen4-strata-r9700.service.example).

### 5. Verify & Benchmark
```bash
python3 bench/smoke_r9700.py --url http://127.0.0.1:18041 --lanes 4,6,8
```

## Related Links
- [Niko1221/Strata v0.2.34](https://github.com/Niko1221/Strata/releases/tag/v0.2.34) (`0.1.84` prebuilt `W=64` HIP `rx9070`, Hybrid Tree32, lane-cell decode attention removed)
- [Issue #10026](https://github.com/Niko1221/Strata/issues/10026) (`STRATA_R9700_Q4=1` + `--batch 8` silent BF16-as-FP16 fallback corruption when `w16_` misses — still reproduces in `v0.2.34`)
- [Issue #10027](https://github.com/Niko1221/Strata/issues/10027) (`STRATA_SELECT_WMMA=1` + `--kv-resident` GPU page fault `0x00801031` at token `28,672`)
- [Issue #10247](https://github.com/Niko1221/Strata/issues/10247) (`v0.2.34` R9700 GPU deadlock when combining `STRATA_KQP_R9700=1` + `STRATA_R9700_Q4=1`)
- [PR #9165](https://github.com/Niko1221/Strata/pull/9165) (`gfx12` Linux bit-exact `ROUTE_WIN`, `>= 22 GiB` `Q8_PACKED`, and parallel batch stack)
- Companion NVIDIA recipe: [CyberZenSec/Qwen4-35B-A3B-Strata-1x-RTX-3090](https://github.com/CyberZenSec/Qwen4-35B-A3B-Strata-1x-RTX-3090)

## License
MIT
