# Qwen4-35B-A3B on AMD Radeon RX 7900 XTX (24 GiB, RDNA 3, `gfx1100`) — Strata HIP Recipe

> **GPU naming note:** The repository slug (`qwen4-35b-a3b-amd-9700-xtx-recipe`) is preserved as created; every patch, tuning row, and benchmark in this repository targets **one AMD Radeon RX 7900 XTX (`24 GiB GDDR6`, RDNA 3, `gfx1100`, 96 CUs / 48 WGPs, 96 MB Infinity Cache)** on Windows 11 (WDDM).
>
> **Quantization branches:** **`main`** ships the primary **`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ3_XXS`, Apache-2.0) + Dec-7 `Q4_0` MTP** recipe (`patches/hip/0001..0022`, **`~2.3 GiB`** extra free VRAM -> **`448K` all-VRAM solo**, **`2×128K` all-VRAM**, **`4×64K` all-VRAM without WDDM prefill throttling**). Prefer Unsloth `UD-IQ3_XXS`? See the dedicated **`unsloth-ud-iq3-xxs`** branch (and note that Patches `0001..0022` remain **`bit_diff = 0`** across `T = 1..16` on Unsloth `UD-IQ3_XXS`!).

---

## Recipe Card

| Item | Pin / Value |
|---|---|
| **GPU** | AMD Radeon RX 7900 XTX (`24 GiB GDDR6`, RDNA 3, `gfx1100`, 96 CUs / 48 WGPs, 96 MB Infinity Cache) |
| **OS & Runtime** | Windows 11 (WDDM), stock Adrenalin CLR (`C:\WINDOWS\SYSTEM32\amdhip64_7.dll`), zero System32/registry edits |
| **HIP Compiler / SDK** | AMD TheRock Windows nightlies **`rocm 10.2.0a20260930`** (`clang++` LLVM 22+; avoids ROCm 6.4 LLVM 20.0.0 `permlanex16` silicon codegen bug) |
| **Upstream Engine** | [`Niko1221/Strata`](https://github.com/Niko1221/Strata) tag **`v0.2.27`** (`117c554a849ee34b46be7055de552d32fb1aa2b1`, base tree `b2a6d32e...`) |
| **Patch Series** | `patches/hip/0001..0022` (`git am` clean, `0` conflicts -> verified tree **`504821532a3db3823a7edd93c4e1b247b7e00ad6`**) |
| **Primary Model & Quant** | [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) **`IQ3_XXS`** (Apache-2.0, `15.54 GB` shard1 + `40.96 GB` `ngram/Qwen4-35B-A3B-ngram-BF16.gguf`, packed w/ `iq_pack.py --compat-bf16`, `10,240/10,240` resident experts, `--kv int8`, `--ple-io direct`) |
| **Alternative Quant Branch** | Branch **`unsloth-ud-iq3-xxs`** (Unsloth `UD-IQ3_XXS` archive; `Patches 0001..0022` are `bit_diff = 0` compatible) |
| **Drafter (Default)** | Embedded Dec-7 Apache-2.0 MTP repacked `Q4_K -> Q4_0` via [`scripts/repack_mtp_q4_0.py`](scripts/repack_mtp_q4_0.py) (`--spec 7 --spec-min-p 0.50 --lookup-chain 4`) + default-ON MIT `JsonCopyDrafter` |
| **Recommended Profile** | **`LT75` + `STRATA_RDNA_KQ_ALL=1` + `--prefill 8192`** (`configs/profile_gsq_lt75_128k.json`, `tuning/gfx1100-hipblaslt-100500-qwen4-2048-75row.txt`; Unsloth uses `1`-env `LT75` only) |
| **Power Limit** | `+15%` AMD Adrenalin Power Limit (`~370–410 W` sustained / `441–449 W` peak; identical across interleaved arms) |
| **Verification Manifest** | [`pins.json`](pins.json) + `python3 scripts/verify_pins.py` |

---

## Measured Speed

Active `STRATA_RDNA_KQ_ALL=1` cold `N = 3` interleaved numbers come directly from [`runs/20261210_kq_all_determinism/`](runs/20261210_kq_all_determinism/). Earlier `KQ_ALL=0` (superseded for GSQ-RCO) `Patches 0001..0022` attribution runs remain archived in [`runs/20261209_gsq_rco_stage2b/`](runs/20261209_gsq_rco_stage2b/), and the prior Unsloth Stock `0.2.26` vs Patched `0001..0020` `N = 3` A-B-C baseline remains archived in [`runs/20261209_step1_interleaved/step1_summary.json`](runs/20261209_step1_interleaved/step1_summary.json).

### 0. Upgrade Ladder at a Glance (Stock Strata → Active GSQ-RCO Stack)

If you only read one table, read these two — they show **where the real speed and VRAM gains actually came from** versus what was a modest polish or a determinism trade-off (every row is an `N = 3` median from the committed JSONs above).

#### Cumulative Upgrade Ladder

| Stage | What Changed | Prefill (`pp45k`) | Decode (`cur_mean`) | Decode (`p18k`) | Free VRAM min (`kv=20K`) |
|---|---|---:|---:|---:|---:|
| **0. Stock Strata `v0.2.26`** *(Unsloth; GSQ won't boot)* | Upstream prebuilt binary (`pf4096`, Dec-5 MTP, system runtime) | `2,259.5 t/s` | `151.6 t/s` | `224.4 t/s` | `2,241 MiB` (`2.19 GiB`) |
| **1. Base RDNA 3 Patches (`0001..0020`, BARE `0`-env)** | Fused Q8/Q4/Q6 RDNA 3 MoE + slab alloc + BF16 PLE + GDN fuse + TheRock `10.2.0` (`pf4096`) | `2,466.6 t/s` *(+9.2%)* | **`251.7 t/s`** *(**+66.0%**)* | **`379.4 t/s`** *(**+69.1%**)* | `4,047 MiB` *(+1.76 GiB)* |
| **2. + `LT75` Tuning + `--prefill 8192`** *(Unsloth)* | 75-row `gfx1100` hipBLASLt GEMM table + 8K prefill chunks (Dec-5 MTP) | **`3,949.5 t/s`** *(**+60.1%**)* | `227.0 t/s` | `380.4 t/s` | `3,976 MiB` (`3.88 GiB`) |
| **3. Switch Quant to `GSQ-RCO IQ3_XXS` (`0021` unlock)** | Smaller `3.25 bpw` experts (`11.28` vs `13.20 GiB`, Dec-5 MTP) | `3,832.1 t/s` *(-3.0%)* | `238.3 t/s` | `335.4 t/s` | **`6,316 MiB`** *(**+2.29 GiB**)* |
| **4. + GSQ C++ Kernel Patch (`0022`)** | `IQ2_*` RDNA 3 MoE + `pair2` GDN + `KQ_WIDE16` (Dec-5 MTP) | `3,829.8 t/s` *(-0.1%)* | `242.9 t/s` *(+1.9%)* | `345.6 t/s` *(+3.0%)* | `6,321 MiB` (`6.17 GiB`) |
| **5. + Dec-7 `Q4_0` Repacked MTP (`p=0.50`, superseded)** | Embedded Dec-7 MTP repacked `Q4_K → Q4_0` (`KQ_ALL=0`) | `3,846.1 t/s` *(+0.4%)* | **`257.4 t/s`** *(**+6.0%**)* | **`396.4 t/s`** *(**+14.7%**)* | `6,321 MiB` (`6.17 GiB`) |
| **6. + `STRATA_RDNA_KQ_ALL=1` (Active Recipe, cold `reused=0`)** | Fixes GSQ `T<=3` vs `T>=4` non-determinism (`0/248,320` diff) | **`3,875.0 t/s`** | `253.5 t/s` *(-2.8% vs paired `KQ_ALL=0` `260.8`)* | `379.0 t/s` | **`6,369 MiB`** (`6.22 GiB`) |
| **Net Total (Stage 0 → Stage 6)** | **All engine & quant upgrades combined** | **`+71.5%`** | **`+67.2%`** | **`+68.9%`** | **`+4,128 MiB` (+184%)** |

> **Ladder notes:** (a) Stages 0–2 use Unsloth `UD-IQ3_XXS` because Stock `v0.2.26`/`v0.2.27` cannot boot GSQ-RCO (`STRATA_D_FMTS` lacks `IQ2_XXS`/`XS`/`S` down projections); Stages 3–6 are GSQ-RCO `IQ3_XXS`. (b) Stage 0 → 1 combines Patches `0001..0020` with the TheRock `10.2.0` runtime (the `A`-vs-`B` confound noted in [`runs/20261209_step1_interleaved/step1_summary.json`](runs/20261209_step1_interleaved/step1_summary.json)). (c) Stage 1 → 2 `cur_mean` drops from `251.7` (`BARE`, `pf4096`) to `227.0` (`LT75`, `pf8192`) because the greedy token trajectory shifts slightly on `cur_p2` while `pp45k` jumps `+60.1%` (`LT75` adds `+22.5%` at `pf4096` in `step1_summary.json`, and paired `--prefill 8192` vs `4096` adds `+18.8%..+31.7%` across `pp8k..pp45k`). (d) Rows span three measurement sessions (`Step 1` at `~362–376 W`, `Stage 2B` at `~370–410 W`, and the cold `KQ_ALL` run at `~370 W`), so stage-to-stage deltas include a few percent of cross-session power variance.

#### Isolated Contribution of Each Upgrade

| Upgrade | Measured Isolated Effect | Honest Verdict |
|---|---|---|
| **Base RDNA 3 Patches (`0001..0020`) + TheRock `10.2.0`** | **`+66.0%` MTP decode**, `+23.5–33.8%` `nospec` (`T=1`), **`+1.76 GiB` free VRAM** | **Primary decode & VRAM win** — accounts for almost the entire decode jump over Stock. |
| **`LT75` hipBLASLt Table + `--prefill 8192`** | **`+60.1%` `pp45k` prefill** (`2,466.6 → 3,949.5 t/s`; `+22–23%` on `pp18k..pp45k` vs `0`-env BARE on GSQ) | **Primary prefill win** — accounts for almost the entire prefill jump. |
| **Switch to `GSQ-RCO IQ3_XXS` (`0021` unlock)** | **`+2.29 GiB` extra free VRAM** (`448K` all-VRAM solo, `2×128K` / `4×64K` all-VRAM); `-2.5%` on OOS 4-turn coding | **VRAM & context-reach win**, **not** a solo decode speedup (trade: `+0.85%..+3.1%` heavy-tail mean PPL). |
| **Dec-7 `Q4_0` MTP Repack (`p=0.50`)** | **`+6.0%` GSQ / `+8.6%` Unsloth** `cur_mean`, **`+14.7–15.0%` `p18k`** *(in-sample probes, measured under `KQ_ALL=0`)* | **Free throughput win** on structured probes (zero C++ changes, ~17 s repack; on held-out coding `p=0.50` won `4/4` on Unsloth and tied `p=0.35` on GSQ). |
| **GSQ C++ Kernel Patch (`0022`)** | `+1.9%` `cur_mean`, `+3.0%` `p18k`, `-5.4%` verify time at `T=10` | **Modest polish** (regressed short `tg128` `-12.5%` under `KQ_ALL=0`). |
| **`STRATA_RDNA_KQ_ALL=1`** | `0/248,320` bit-exact `T=1..16`, closer FP64 (`8.93e-8` / `1.06e-7`), `+0.0000` `22K` PPL | **Determinism & accuracy fix** (not a speedup — costs `-2.8%` cold `cur_mean` and `-0.7..-2.2%` `nospec`). |

### 1. Active Cold `N = 3` Interleaved: `GSQ-RCO` `STRATA_RDNA_KQ_ALL=1` vs Superseded `KQ_ALL=0` (`--conversation-cache-mib 0`, `reused = 0` on Every Call, `--prefill 8192`, `Dec-7 Q4_0 p=0.50`, `0` Evict, `0` TDR)

> **Important framing:** `STRATA_RDNA_KQ_ALL=1` is a **determinism + FP64 accuracy fix** (`0 / 248,320` logit diffs across `T = 1..16`, closer to FP64, `+0.0000` PPL), **not** a throughput optimization. Because it changes the greedy trajectory on GSQ-RCO's 71 `Q4_K`/`Q5_K` dense tensors (shifting `p18k` from `e5d78b0048e2` `len=308` to **`c96f82ad28d0`** `len=255`), differences in `tg128`/`p18k`/`cur_mean` reflect different generated token streams rather than a kernel speedup (`nospec` `T=1` is `-0.7%..-2.2%`, `cur_mean` is `-2.8%`).

| Arm (`N=3` Medians, Cold `reused=0`, `LT75`, `--prefill 8192`) | `pp8k` | `pp18k` | `pp24k` | `pp45k` | `tg128` | `p18k` dec (`SHA`, `len`, `3/3`) | `cur_mean` (`p1` / `p2`) | `tok/rd` (`acc%`) | `nospec` `tg128` / `p18k` | Free VRAM min / W |
|---|---:|---:|---:|---:|---:|---|---:|---|---|---|
| **GSQ Active (`STRATA_RDNA_KQ_ALL=1`)** | `3,452.6` | `3,678.2` | `3,857.9` | `3,875.0` | `254.0` | **`379.0`** (`c96f82ad28d0`, `len=255`) | **`253.5`** (`277.6 / 229.2`) | `2.79` (`57.0%`) | `152.2 / 144.7` | `6,369 MiB` / `370 W` |
| **GSQ Superseded (`KQ_ALL=0`, non-det across `T<=3/T>=4`)** | `2,959.3` | `3,583.0` | `3,828.5` | `3,864.0` | `230.2` | `375.7` (`e5d78b0048e2`, `len=308`) | `260.8` (`295.2 / 226.5`) | `2.86` (`58.1%`) | `153.3 / 148.0` | `6,369 MiB` / `370 W` |

### 2. Archived Patch-Attribution `N = 3` Matrix (`Patches 0021 -> 0022` & Unsloth Control; GSQ Rows Superseded by `STRATA_RDNA_KQ_ALL=1` Above)

| Arm (`N=3` Medians, `--prefill 8192`) | `pp8k` | `pp18k` | `pp24k` | `pp45k` | `tg128` `[min..max]` | `p18k` dec (SHA `3/3`) | `cur_mean` (`p1` / `p2`) | `tok/rd` (`acc%`) | Free VRAM start / min (MiB) | W (med/max) / Clk |
|---|---:|---:|---:|---:|---|---:|---:|---|---:|---|
| **GSQ BEFORE** (`0021`, `LT75`, Dec-5 `p=0.35`) | `3,429.9` | `3,612.4` | `3,802.0` | `3,832.1` | `259.4` `[239.5..263.2]` | `335.4` (`c96f82ad28d0`) | `238.3` (`274.1 / 202.4`) | `2.49` (`57.0%`) | `8,890 / 6,316` | `370/427 W`, `2,873` |
| **GSQ AFTER** (`0022`, `LT75`, Dec-5 `p=0.35`) | `3,388.6` | `3,662.5` | `3,828.9` | `3,829.8` | `226.9` `[223.2..235.7]` | `345.6` (`e5d78b0048e2`, `+3.0%`) | `242.9` (`269.1 / 217.2`, `+1.9%`) | `2.56` (`60.2%`) | `8,890 / 6,321` | `374/436 W`, `2,852` |
| **GSQ AFTER BARE** (`0022`, `0`-env, Dec-5 `p=0.35`) | `3,155.6` | `2,993.0` | `3,103.6` | `3,108.2` | `239.8` `[235.4..250.9]` | `318.7` (`e5d78b0048e2`) | `229.8` (`256.4 / 205.9`) | `2.40` (`56.2%`) | `8,930 / 6,321` | `386/443 W`, `2,834` |
| **GSQ AFTER + Dec-7 `Q4_0`** (`0022`, `LT75`, `p=0.50`) | `3,417.0` | `3,668.4` | `3,827.8` | `3,846.1` | `246.2` `[212.5..254.6]` | **`396.4`** (`e5d78b0048e2`) | **`257.4`** (`298.4 / 217.8`) | **`2.89`** (`57.9%`) | **`8,890 / 6,321`** | `369/442 W`, `2,862` |
| **Unsloth AFTER** (`0022`, `LT75`, Dec-5 `p=0.35` ctrl) | `3,439.2` | `3,811.4` | `3,929.4` | **`3,949.5`** | `218.2` `[203.7..230.9]` | `380.4` (`a1b3dfaa02f6`) | `227.0` (`254.6 / 200.0`) | `2.34` (`56.4%`) | `3,258 / 3,976` | `376/449 W`, `2,861` |
| **Unsloth + Dec-7 `Q4_0`** (`0022`, `LT75`, `p=0.50`, `N=1` sweep) | — | `3,499.4` | `3,864.3` | `3,886.0` | `221.2` | **`439.2`** (`a1b3dfaa02f6`) | `240.4` (`279.8 / 201.0`) | `2.67` (`55.1%`) | `3,151 / 3,589` | `386/470 W`, `2,872` |
| **GSQ `nospec` (`T=1`) BEFORE vs AFTER** | — | `3,411.5` vs `3,380.4` | — | — | `153.8` vs `154.1` | `148.8` vs `148.1` | — | — | `9,507` | `374–389 W` |

- **Paired `STRATA_VERIFY_PROFILE=1` (Patch `0021` -> `0022` on GSQ-RCO):** **`T=10` `-1.07 ms` (`-5.4%`, `19.67 -> 18.60 ms`)**, **`T=16` `-0.60 ms` (`-2.5%`, `23.69 -> 23.09 ms`)**, `T=4` `-0.15 ms`, `T=1/8` flat.
- **Out-of-sample 4-turn coding check (`27.9K -> 76.9K` ctx, NOT in sweep, `Dec-7 Q4_0`, `0` evict / `0` TDR):**
  - **Equal-settings GSQ vs Unsloth (`p=0.50`):** Unsloth **`221.3 tok/s`** vs GSQ-RCO **`215.7 tok/s`** (**`-2.5%` for GSQ-RCO**, reversing the in-sample `+7.1%` lead — decode ranking is workload-dependent).
  - **Per-pack `p=0.50` vs `0.35`:** Unsloth (`3,035 MiB` free at `kv=64K`) produced byte-identical outputs across all 4 turns (`221.3 vs 215.8 tok/s`, **`+2.5%`**, wins `4/4` turns); GSQ-RCO (`8,103 MiB` free at `kv=98K`) produced different output streams across the 4 turns (`215.7 vs 216.3 tok/s`, `p=0.50` won `1/4` turns, not like-for-like).

### 3. Zero-Chat-Template Raw-Text Quality Comparison (`GSQ-RCO IQ3_XXS` vs `Unsloth UD-IQ3_XXS`)

Measured via `strata --serve --short-read 99999` piped with raw `GEN 1 <token_ids>` and `STRATA_LOGPOS` (**ZERO chat template**, `parse_special=False`, `special_token_hits=0`, `bos_prepended=False`, identical token sequences verified across both models; [`runs/20261209_gsq_rco_stage2b/raw_text_ppl_2k6_and_22k.json`](runs/20261209_gsq_rco_stage2b/raw_text_ppl_2k6_and_22k.json)). *(Corpus note: the 22K corpus comprises 9 files from this repo across 3 domains, including 3 Stage 2B patch target files — a clean same-token A/B rather than a general benchmark; the `+0.85%` vs `+3.1%` gap reflects corpus predictability [`median_nll 0.069` vs `0.614`], not a model change.)*

| Raw Corpus | `n_scored` | GSQ-RCO `mean_nll` / **PPL** (`top1`) | Unsloth `mean_nll` / **PPL** (`top1`) | Mean Δ (`gsq - uns`) | Median Δ (`% gsq lower`) | Tail (`p05` / `p95` / `p99` nats) |
|---|---:|---:|---:|---:|---:|---|
| **Varied 22K** *(MD prose + Python + C++/HIP)* | `22,000` | `1.12026` / **`3.0656`** (`72.92%`, `KQ_ALL=1`: `3.0656`, `+0.0000`) | `1.11175` / **`3.0397`** (`72.97%`) | **`+0.00851`** (`+0.85%` PPL) | **`-0.000026`** (`55.59%`) | `-0.399` / `+0.443` / `+1.178` |
| **Short 2.6K** *(tech prose + Python + HIP)* | `2,599` | `2.08319` / **`8.0300`** (`59.72%`) | `2.05267` / **`7.7887`** (`59.83%`) | **`+0.03052`** (`+3.1%` PPL) | **`-0.000081`** (`55.52%`) | `-0.643` / `+0.814` / `+1.746` |

---

## High-Context (`128K` / `256K` / `448K` All-VRAM / `512K`) & Multi-Session Concurrency

Full GSQ-RCO + Unsloth comparison tables and portable configs live in [`docs/HIGH_CONTEXT_AND_CONCURRENCY.md`](docs/HIGH_CONTEXT_AND_CONCURRENCY.md) and [`runs/20261209_gsq_rco_stage2b/highctx_and_parallel_matrix.json`](runs/20261209_gsq_rco_stage2b/highctx_and_parallel_matrix.json). All runs below ran on **`GSQ-RCO IQ3_XXS + Dec-7 Q4_0` (`1`-env `LT75`, `--prefill 8192`, `10,240/10,240` experts, `96 GiB DDR4` host RAM, `+15%` PL, `0` evictions, `0` TDRs)**:

| Profile / Case | `N` | Mode (`max_ctx / kv_res`) | Live Ctx (Total) | Cold Prefill (`tok/s`) | Per-Slot Dec (`tok/s`) | **True Agg Dec (`tok/s`)** | **Scaling vs Named Solo Denom** | Min Free VRAM (`MiB`) | Host RAM (`GiB`, DDR4) |
|---|---:|---|---:|---:|---:|---:|---|---:|---:|
| **Solo `128K` (`68K` coding)** | `1` | `131072 / 131072` (100% VRAM) | `67,722` | `3,714.7` | **`295.6`** | **`295.6`** | `1.00×` (`68K` coding denom) | `5,270` | `53.83` |
| **Solo `128K` (`46K` audit)** | `1` | `131072 / 131072` (100% VRAM) | `45,664` | `3,727.5` | **`272.2`** | **`272.2`** | `1.00×` (`46K` solo denom) | `5,275` | `55.00` |
| **Solo `256K` All-VRAM** | `1` | `262144 / 262144` (**100% VRAM**) | `234,382` | `3,569.1` | **`190.5`** | **`190.5`** | `1.00×` (`256K` solo denom) | **`3,620`** | `53.94` |
| **Solo `448K` All-VRAM (Safe Max)** | `1` | **`458752 / 458752` (100% VRAM)** | **`420,109`** | **`3,288.7`** | **`193.6`** | **`193.6`** | — | **`1,419`** | `54.23` |
| **Solo `512K` Tiered** | `1` | `524288 / 458752` (DDR4 Tiered) | **`477,754`** | **`3,027.5`** | **`170.2`** | **`170.2`** | — | **`1,289`** | `59.49` |
| **`2×128K` Coding (All-VRAM)** | `2` | `131072 / 131072` (**100% VRAM**) | `201,327` | `3,051.2` | `107.1` *(eff `1.86×`)* | **`199.8`** | `0.68×` vs `68K` solo (`1.05×` vs `256K` solo) | **`1,989`** | `60.83` |
| **`4×64K` Audit (All-VRAM, Best `N>1`)** | `4` | `65536 / 65536` (**100% VRAM**) | `190,625` | `3,422.6` | **`72.2`** *(eff `3.65×`)* | **`263.9`** | **`0.97×` vs `46K` solo** (`1.39×` vs `256K` solo) | **`2,548`** | `60.06` |
| **`4×128K` Coding (`512K` Tiered)** | `4` | `131072 / 32768` (DDR4 Tiered) | **`409,739`** | `3,427.3` | `49.0` *(eff `3.16×`)* | **`155.0`** | `0.52×` vs `68K` solo | **`3,699`** | `71.80` |
| **`8×64K` Audit (`512K`, `kv=32K`)** | `8` | `65536 / 32768` (DDR4 Tiered) | **`368,412`** | `3,324.7` | **`30.7`** *(eff `6.81×`)* | **`209.2`** | **`0.77×` vs `46K` solo** (flat vs Unsloth `0.79×`; **`+37.1%` agg**) | **`2,124`** | `70.44` |

---

## Verification Gates

All numerical and safety evidence is committed in [`runs/20261209_gsq_rco_stage2b/`](runs/20261209_gsq_rco_stage2b/) and [`runs/20261209_step1_interleaved/`](runs/20261209_step1_interleaved/), and pinned in [`gates/anchors.json`](gates/anchors.json):

| Gate | Scope | Verified Result |
|---|---|---|
| **Zero-Spill HSACO ELF Audit (`1,356` kernels)** | Direct TheRock `10.2.0` `llvm-readelf --notes` across all 3 `.cu.obj` files ([`hsaco_all3_summary.json`](runs/20261209_gsq_rco_stage2b/hsaco_all3_summary.json)) | `rdna_mmvq` **`76 / 76 priv=0`** (`24` new); `native_mmvq` **`536 / 536 priv=0`**; `iq_kernels` **`12 / 12` new `priv=0`** (only 4 pre-existing untouched symbols spill) |
| **Patch `0022` Target #1 (`pair2` + `KQ_WIDE16`)** | GSQ-RCO `T = 1, 4, 8, 12` (`6,208,000` FP32 floats) | **`bit_diff = 0`, `max_abs = 0.0`** |
| **Patch `0022` Target #2 (`IQ2_*` RDNA 3 MoE)** | GSQ-RCO across 8 real `(2048, 512)` layers (`IQ2_XXS`/`IQ2_XS`/`IQ2_S`) | **`1-ULP` FMA-contraction equivalent** (**per-layer kernel `max_abs <= 2.98e-8`**, **full-model logit `KL = 5.83e-14`**, `T`-inv `5/5 True`, exact top-1 `248068`, clean `STRATA_Q4_MOE_RDNA=0` fallback) |
| **Unsloth `UD-IQ3_XXS` Zero-Regression (`T=1..16`)** | Patches `0001..0022` vs frozen `0001..0020` (`19` records, `35.3M` floats) | **`bit_diff = 0`, `max_abs = 0.0`** + `p18k` SHA **`a1b3dfaa02f6`** exact |
| **Unit test (`gfx11_extra_test`)** | `clang++ -std=c++20` (linked with `arch_defaults.cpp`) | **`gfx11_extra_test: OK`** (`32` Linux / `34` Windows default table entries, `0` banned flags) |
| **`STRATA_RDNA_KQ_ALL=1` Determinism & FP64 Accuracy** | GSQ-RCO 71 `Q4_K`/`Q5_K` dense tensors ([`kq_all_fp64_ppl_tinv_summary.json`](runs/20261210_kq_all_determinism/kq_all_fp64_ppl_tinv_summary.json)) | Verify `rec[1]` `T=1,2,3,4,8,16`: **`0 / 248,320`** (vs `KQ_ALL=0` `max_abs = 1.014`); FP64 ref `l2_rel`: `Q4_K 8.93e-8` (vs `native 1.37e-7`), `Q5_K 1.06e-7` (vs `native 1.35e-7`); `22K` PPL **`3.0656 (+0.0000)`** |
| **Greedy `p18k` Determinism (`3/3`, Cold `reused=0`)** | GSQ-RCO (`LT75 + KQ_ALL=1`, `pf8192`) & Unsloth (`LT75` & `BARE` `pf8192`) | GSQ-RCO active **`c96f82ad28d0`** (`len=255`, `3/3`, needle+code exact; supersedes `KQ_ALL=0` `e5d78b0048e2`); Unsloth **`a1b3dfaa02f6`** (`3/3`) |

### Running `gates/verify_gates.py`

```powershell
# 1. Compare two STRATA_LOGITS_DUMP binary files float-by-float across T=1..16:
python gates\verify_gates.py compare-logits ref_logits.bin cand_logits.bin --max-abs 0.0

# 2. Verify row-0 FP32 T-invariance across speculative window dumps (T=1, 4, 8, 10, 16):
python gates\verify_gates.py check-t-inv tinv_T1.bin tinv_T4.bin tinv_T8.bin tinv_T10.bin tinv_T16.bin

# 3. Verify live server greedy determinism & needle recall (3 repeats):
python gates\verify_gates.py check-greedy --base-url http://127.0.0.1:8080/v1 --repeats 3
```

---

## Build and Run (Windows, RX 7900 XTX)

Full step-by-step instructions (including TheRock `10.2.0` install, HF `GSQ-RCO` Apache-2.0 downloads, `iq_pack.py --compat-bf16`, and `scripts/repack_mtp_q4_0.py`) are in [`docs/BUILD_WINDOWS_XTX.md`](docs/BUILD_WINDOWS_XTX.md).

```powershell
# 1. Verify recipe patch & tuning SHA-256 pins (22 patches + 75-row LT table)
python scripts\verify_pins.py

# 2. Clone v0.2.27, apply patches 0001..0022, verify tree 50482153..., build & audit spills
.\scripts\setup_windows.ps1 `
    -StrataDir C:\work\Strata `
    -RocmDevelRoot C:\work\rocm-venv\Lib\site-packages\_rocm_sdk_devel

# 3. Repack embedded Dec-7 blk.40 MTP head from GSQ-RCO shard1 (Q4_K -> Q4_0, ~17s)
python scripts\repack_mtp_q4_0.py `
    --gguf C:\models\gsq-rco\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf `
    --out C:\models\gsq-rco\pack-gsq-rco-iq3xxs-bf16ple\mtp-gsq-dec7-q4_0-dvocab `
    --draft-vocab C:\work\Strata\data\draft_vocab_latin.bin

# 4. Serve GSQ-RCO IQ3_XXS (LT75 + STRATA_RDNA_KQ_ALL=1, 128K all-VRAM, --prefill 8192)
.\scripts\serve_lt75.ps1 `
    -StrataExe C:\work\Strata\build-therock102\strata.exe `
    -RocmBin C:\work\rocm-venv\Lib\site-packages\_rocm_sdk_devel\bin `
    -ModelDir C:\models\gsq-rco `
    -Prefill 8192
```

---

## The Patch Series (`patches/hip/`)

22 clean `git format-patch` files applied on `Niko1221/Strata @ v0.2.27` (`117c554` -> verified tree `50482153...`). Full SHA-256 table in [`patches/hip/SERIES.md`](patches/hip/SERIES.md):

| Range | Theme | Key Result |
|---|---|---|
| `0001–0008` | Core Wave32 RDNA 3 kernels (router, `small_mmvq`, exact-FP32 HC, MTP sliding window, QSA INT8 v3, `q4_lite` MoE `sub16/sub8`, GDN 2D/fused/split) | `+50–69%` solo decode uplift over stock `v0.2.26` + `T`-invariance fixed |
| `0009–0011` | MIT `JsonCopyDrafter` (`llamAmpere`), opt-in Copy-Resume, opt-in DFlash 2 hooks | Structured-output copy acceleration (default ON via `STRATA_JSON_COPY=1`) |
| `0012–0016` | Zero-doorbell sync, GDN `qkv+z`, QSA pair fusions, split-graph verify, `PF_EXPERT_BATCH`, `OUT_QUANT_FUSE`, opt-in multi-slot | Prefill > `3.7–3.9K tok/s` with 75-row LT + `--prefill 8192` |
| `0017` | `STRATA_HIP_SLAB_ARENA=1` (496 tensors -> 1 slab), opt-in app-local CLR hook, `H11P`, HGL flush | `~462 MiB` standalone WDDM overhead saved (`+1.6–1.8 GiB` combined free VRAM recovery vs stock) |
| `0018–0020` | Bit-exact `T=9..16` cliff reduction (`-191` net / `-221` cliff launches/round), HC `gr_up` N-split, discrete RDNA 3 bare-CLI default cleanup (`Q80_WMMA` & `LOOKCONF` OFF, 12 bit-exact wins promoted) | `0`-env bare matches pinned VRAM & bit-exact logits (`36.3M` floats, `bit_diff=0`) |
| `0021` | Unlock `IQ2_XXS`/`IQ2_XS`/`IQ2_S` MoE down-projection dispatch + `IQ1_M` name + fail-closed switch defaults | Unlocks mixed-precision GSQ-RCO `IQ3_XXS` (`-14.5%` expert bytes, `+2.3 GiB` free VRAM) |
| `0022` | `native_mmvq_pair2` (`IQ4_XS` `T>=1`, `Q4_K`/`Q5_K` `T>=4`), 1-pass `STRATA_KQ_WIDE16` (`NC=9..16`), RDNA 3 `IQ2_*` MoE (`1-ULP KL=5.83e-14`) | `T=10 -5.4%`, `T=16 -2.5%`, `+1.9% cur` / `+3.0% p18k` (`tg128 -12.5%` disclosed), `0` new spills, Unsloth `bit_diff=0` |

---

## Status & Honest Headline

This repository is a **frozen, reproducible engine recipe** built on upstream [`Niko1221/Strata`](https://github.com/Niko1221/Strata) **`v0.2.27`** (`117c554`) plus **22 verified HIP/speculation patches** (`patches/hip/0001..0022`) and a **public 75-row `gfx1100` hipBLASLt tuning table**, running **`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ3_XXS`, `3.25 bpw`, Apache-2.0)** with **`10,240 / 10,240` experts GPU-resident**, built-in Apache-2.0 Dec-7 MTP head repacked to `Q4_0` ([`scripts/repack_mtp_q4_0.py`](scripts/repack_mtp_q4_0.py)), and **zero private drafter weights**.

**Measured reality on one AMD Radeon RX 7900 XTX (Windows 11, stock Adrenalin CLR, `+15%` AMD Power Limit disclosed — `~370–410 W` sustained / `441–449 W` peak in `N=3` interleaved runs, up to `470 W` in single runs):**

- **Primary `GSQ-RCO + LT75 + STRATA_RDNA_KQ_ALL=1 + Dec-7 Q4_0` (`configs/profile_gsq_lt75_128k.json`, `--prefill 8192`, `--spec-min-p 0.50`):**
  - **Determinism + FP64 accuracy fix (`STRATA_RDNA_KQ_ALL=1`):** Earlier GSQ-RCO configs (without `STRATA_RDNA_KQ_ALL=1`) produced run-to-run varying greedy output whenever speculative verify width crossed `T <= 3` vs `T >= 4`, because GSQ-RCO's **71 `Q4_K`/`Q5_K` dense tensors** routed `T <= 3` to `native_mmvq` and `T >= 4` to `rdna_kq_mmvq2` (`max_abs = 1.014` full-model logit diff on `rec[1]`). Enabling `STRATA_RDNA_KQ_ALL=1` routes all `T = 1..16` uniformly through `rdna_kq_mmvq2`, achieving **`0 / 248,320` logit diffs across `T = 1..16`**, **closer CPU FP64 accuracy** (`Q4_K l2_rel = 8.93e-8` vs `1.37e-7`; `Q5_K l2_rel = 1.06e-7` vs `1.35e-7`), and **`+0.0000` delta** on `22K` raw-text PPL (`3.0656`). *(Unsloth `UD-IQ3_XXS` has `0` `Q4_K`/`Q5_K` dense tensors and is unaffected.)* Because greedy trajectories shift (active `p18k` anchor **`c96f82ad28d0`**, `len=255`, superseding `e5d78b0048e2`, `len=308`), probe speed differences between `KQ_ALL=0` and `KQ_ALL=1` are **not** a speedup claim — see the clean cold `N=3` interleaved comparison above.
  - **Firm advantages (VRAM & context reach):** **`~2.3 GiB`** extra free VRAM (`11.28` vs `13.20 GiB` experts, `-14.5%`, + `1.26` vs `1.61 GiB` dense slab) -> **`~5.3 GiB`** free at `128K` all-VRAM (`8.89 GiB` startup at `kv=20K`), **`448K` all-VRAM solo**, **`2×128K` all-VRAM**, and **`4×64K` all-VRAM** (`0` evictions, `0` TDRs).
  - **In-sample & out-of-sample speed (equal Dec-7 `Q4_0`, `p = 0.50`):** In the clean **cold `N=3` interleaved** (`--conversation-cache-mib 0`, `reused = 0`) benchmark under **`STRATA_RDNA_KQ_ALL=1`**, GSQ-RCO hits **`253.5 tok/s`** `cur_mean` (`277.6` 24K / `229.2` 45K), **`379.0 tok/s`** `p18k` (`c96f82ad28d0`, `3/3` exact), **`254.0 tok/s`** `tg128`, **`3,452.6–3,875.0 tok/s`** prefill (`pp8k..pp45k`), and `152.2 / 144.7 tok/s` `nospec` (`T=1`). *(Earlier superseded `KQ_ALL=0` runs measured `257.4–260.8 tok/s` `cur_mean` vs Unsloth `240.4 tok/s`, while Unsloth stayed faster on `p18k` [`439.2` vs `396.4`], `pp45k` [`3,949.5` vs `3,846.1`], and a held-out 4-turn coding session [`221.3` vs `215.7 tok/s`, `-2.5%` for GSQ-RCO] — confirming decode ranking is workload-dependent and GSQ-RCO's firm advantages are `~2.3 GiB` extra free VRAM and `448K` / `4×64K` all-VRAM reach, at `+0.85%..+3.1%` heavy-tail mean PPL.)*
- **Separate attribution of gains (no double-counting):**
  - **Dec-7 `Q4_0` MTP repack (`scripts/repack_mtp_q4_0.py`, zero C++):** Lifts `cur_mean` **`+6.0%`** on GSQ-RCO (`242.9 -> 257.4`, `p18k +14.7%`) and **`+8.6%`** on Unsloth (`221.4 -> 240.4`, `p18k +15.0%` `381.9 -> 439.2`, `a1b3dfaa02f6` exact). On the held-out 4-turn coding session (`27.9K -> 76.9K` ctx), `--spec-min-p 0.50` vs `0.35` on **Unsloth** produced byte-identical output across all 4 turns and won `4/4` turns (**`+2.5%`**, `221.3 vs 215.8 tok/s`); on **GSQ-RCO**, `p=0.50` vs `0.35` produced different output streams (`215.7 vs 216.3 tok/s`, `p=0.50` won `1/4` turns, not strictly like-for-like). Recommended `--spec-min-p`: **`0.50`** for Unsloth (`4/4` OOS win) and **`0.50` (structured) / `0.35` (free-form coding)** for GSQ-RCO.
  - **Patch `0022` C++ kernels alone (Dec-5 `p = 0.35`, `N=3`):** **`+1.9%`** `cur_mean` (`238.3 -> 242.9`, `p2 +7.3%`), **`+3.0%`** `p18k` (`335.4 -> 345.6`), **`T=10` `-5.4%` (`-1.07 ms`)**, **`T=16` `-2.5%` (`-0.60 ms`)**, `nospec` flat (`153.8/148.8 -> 154.1/148.1`). **Explicit disclosure:** short-prompt `tg128` regressed **`-12.5%`** (`259.4 [239.5..263.2]` -> `226.9 [223.2..235.7]`), tracking the acceptance-length drop (`2.51 -> 2.25 tok/rd`, `-10.4%`) after Target #2's 1-ULP trajectory shift plus `T >= 4` GDN fusion fusing `10/30` layers at `T <= 3` vs `30/30` at `T >= 4`.
- **High-context & multi-session headroom unlocked by `+2.3 GiB` extra VRAM (`0` evictions, `0` TDRs):**
  - **Solo **`448K` (`458,752` tok) 100% all-VRAM** (`configs/profile_gsq_lt75_448k_vram.json`):** `420.1K` live prompt -> **`3,288.7 tok/s`** prefill, **`193.6 tok/s`** decode, **`1,419 MiB`** free VRAM (`512K` via `--kv-resident 458752`: `3,027.5` pp / `170.2` dec / `1,289 MiB` free; raw `512K` all-VRAM leaves only `~160 MiB` free and is not recommended).
  - **`2 × 128K` 100% all-VRAM** (`configs/profile_gsq_lt75_batch2_128k_vram.json`): **`199.8 tok/s`** true lockstep aggregate (`107.1 tok/s/slot`, `1,989 MiB` free).
  - **`4 × 64K` 100% all-VRAM (without WDDM prefill throttling)** (`configs/profile_gsq_lt75_batch4_64k_vram.json`): **`263.9 tok/s`** true lockstep aggregate (`72.2 tok/s/slot`, **`0.97×` vs `46K` solo** `272.2` / `1.39×` vs `256K` solo `190.5`, **`2,548 MiB`** free VRAM).
  - **`8 × 64K` (`512K` total, `kv=32,768` — `2×` Unsloth's KV):** **`209.2 tok/s`** agg (`30.7 tok/s/slot`, `0.77×` vs `46K` solo — scaling ratio flat vs Unsloth's `0.79×`, alongside **`+37.1%` agg** `209.2 vs 152.6`, `2,124 MiB` free). Every `N > 1` configuration stays **`< 1.0×`** vs `46K` solo.
- **Honest quality trade (Zero-Chat-Template Raw-Text PPL — heavy-tail trade):**
  - On **`22,000` varied raw tokens** (Markdown prose + Python + C++/HIP, zero chat template, `parse_special=False`, `special_token_hits=0`, `bos_prepended=False`): GSQ-RCO `PPL = 3.0656` vs Unsloth `3.0397` (**`+0.85%` mean PPL**, `mean_diff = +0.00851 nats`, `top1 72.92% vs 72.97%`), with **median slightly lower on GSQ-RCO** (`-0.000026 nats`, `55.59%` tokens lower NLL) and a heavier upper tail (`p95 = +0.443`, `p99 = +1.178 nats`).
  - On **`2,599` raw tokens**: GSQ-RCO `8.0300` vs Unsloth `7.7887` (`+3.1%` mean PPL, `median = -0.000081`, `55.52%` lower, `p95 = +0.814`, `p99 = +1.746 nats`). Trade: `+0.85%..+3.1%` heavy-tail mean PPL for **`-14.5%` expert bytes** and **`+2.3 GiB` free VRAM**.
- **What we did NOT hit (stated upfront):** We did **not** reach `300+ tok/s` sustained solo decode on general reasoning/agentic workloads. Memory bandwidth (`24 GiB` GDDR6 across 256-expert MoE + 30 GDN + 10 QSA + Hyper-Connections) bounds sustained solo decode around `~245–295 tok/s` under built-in MTP, and aggressive lossy shortcuts (`HC INT8`, `Q8_0 WMMA`) broke logit fidelity (`KL 0.118–17.7`) and were rejected or defaulted OFF.
- **Power disclosure:** All benchmark tables above were measured with **`+15%` AMD Adrenalin Power Limit** (`~370–410 W` sustained / `441–449 W` peak board power during full-boost runs, continuously sampled alongside `gfx_clk`, junction temperature, free VRAM, and Windows TDR logs).

---

## Known Limits & Dead Ends

Full negative-results engineering log in [`docs/WHAT_DIDNT_WORK.md`](docs/WHAT_DIDNT_WORK.md):

1. **Sustained solo ceiling (`~245–295 tok/s`):** Built-in Apache-2.0 MTP averages `~2.3–2.9` accepted tokens/round; breaking `300+ tok/s` sustained solo requires either a stronger open drafter or higher memory bandwidth.
2. **Power limit (`+15%` AMD PL):** All benchmarks ran at `+15%` PL (`~370–410 W` sustained / `441–449 W` peak). Stock `0%` PL (`~355 W`) will run slightly lower boost clocks on long prefills.
3. **Every `N > 1` multi-slot lockstep run stays `< 1.0×` vs `46K` solo (`272.2`):** `--batch-mtp` shares `kVerifyNarrowT = 8` across slots; use `N = 4` (`4×64K` all-VRAM, `0.97×` vs `46K` solo, `263.9 tok/s` agg) when overlapping tool/`pytest`/human think gaps.
4. **Rejected / default-OFF dead ends:** ROCm 6.4 (`permlanex16` silicon codegen bug), `HC INT8` (`KL 8.0–17.7`), `Q80_WMMA` (`KL 0.118`), `W16=1024` (`-1.1 GiB` for `+2.6%`), Persistent-group MoE `sgrid` (`+0.03..+0.57 ms` regression), `TreeWY`/`SAM`/`HybridSpec`, app-local `#17666` CLR. *(Note: `STRATA_RDNA_KQ_ALL=1` was initially rejected as a raw-speed micro-opt, then promoted in `ER-015` strictly as a determinism + FP64 accuracy fix for GSQ-RCO's 71 `Q4_K`/`Q5_K` dense tensors.)*

---

## Repository Map

```text
.
├── README.md                          # Primary GSQ-RCO recipe card, speed/PPL/concurrency tables, build & run
├── DECISION_LOG.md                    # Append-only chronological engine engineering log (ER-001 .. ER-015)
├── pins.json                          # Machine-readable upstream, 22-patch, tuning & anchor pins
├── LICENSE                            # MIT License (recipe repo)
├── THIRD_PARTY_MIT_LLAMAMPERE.md      # Verbatim MIT notice for JsonCopyDrafter (must ship w/ binaries)
├── patches/hip/                       # 22 verified git format-patch files + SERIES.md
├── tuning/                            # Public 75-row gfx1100 hipBLASLt tuning table
├── configs/                           # Portable GSQ-RCO (128K/256K/448K/2x128K/4x64K) + Unsloth profiles
├── scripts/                           # setup_windows.ps1, serve_*.ps1, repack_mtp_q4_0.py, verify_pins.py, verify_hsaco_spills.py, bench_interleaved.py, win_gpu_telemetry.py
├── gates/                             # anchors.json + verify_gates.py
├── docs/                              # BUILD_WINDOWS_XTX.md, HIGH_CONTEXT_AND_CONCURRENCY.md, WHAT_DIDNT_WORK.md, BENCHMARK_METHODOLOGY.md
├── runs/                              # Sanitized raw JSONs (20261210_kq_all_determinism/, 20261209_gsq_rco_stage2b/, 20261209_highctx_and_multislot/, 20261209_step1_interleaved/)
└── reports/                           # FINAL_ENGINE_BENCHMARK_REPORT.md + sanitized engine archive/
```

---

## Credits & Licences

- **Recipe repository (docs, configs, scripts, tuning):** MIT License ([`LICENSE`](LICENSE)).
- **Upstream engine & `patches/hip/`:** [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (`v0.2.27`), MIT License (`Copyright (c) 2026 Niko1221 and the Strata contributors`).
- **JSON-escape copy drafter (`Patch 0009`):** Ported from [`JakeATX/llamAmpere`](https://github.com/JakeATX/llamAmpere) (`v0.8.1`, commit `56cec26e`), MIT License — verbatim notice in [`THIRD_PARTY_MIT_LLAMAMPERE.md`](THIRD_PARTY_MIT_LLAMAMPERE.md).
- **Model & Quantizations:** Qwen team (`Qwen4-35B-A3B`, Apache-2.0), ISTA-DASLab ([`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), Apache-2.0), and Unsloth (`UD-IQ3_XXS`, branch `unsloth-ud-iq3-xxs`); no model weights are redistributed in this repository.
- **Recipe-card structure inspiration:** [`jayleaton/qwen4-35b-a3b-tensorfold`](https://github.com/jayleaton/qwen4-35b-a3b-tensorfold) (`r9700` recipe card).
- **Toolchain:** AMD TheRock Windows ROCm `10.2.0` nightlies.
