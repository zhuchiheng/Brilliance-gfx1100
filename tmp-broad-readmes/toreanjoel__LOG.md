# Tuning log (running record)

Every change measured with `rdna3/xbench.py` (4K and 32K prompts, English prose and Python code, median of 3 or 5,
256 output tokens, temperature 0, the three secret codes checked) and appended to `results.jsonl`; charts and the full
table come from `plot.py` (`img/`, `TABLE.md`). Run-to-run noise on this box: about +-1-2% per cell.

## Qwen4-35B-A3B (UD-IQ4_XS), RX 7900 XTX, 2026-12-05

| step | English 4K / 32K | code 4K / 32K | prefill 32K | decision |
|---|---|---|---|---|
| llama.cpp v1.1.1 (no MTP) | 74 / 69 | 74 / 69 | 2,492 | baseline |
| llama.cpp v1.1.1 + MTP (`draft-mtp`, 3 drafts) | 97 / 90 | 113 / 99 | 2,307 | baseline |
| **Strata port, untuned** (all 10,240 experts in VRAM, MTP Q8_0 head, spec 4) | 168 / 168 | 178 / 167 | 5,346 | - |
| + Flash-Next kernel pair switches (`RDNA_PAIR GR_TAIL EXP_AUTO QSA_*`) | 164 / 167 | 178 / 170 | 5,355 | not adopted (noise) |
| **+ batched router** (verify window: one router GEMV + one top-k for 256 x 8, was per token) | 174 / 172 | 191 / 180 | 5,354 | **adopted**: same tokens as a per-token run, and deterministic run to run (the per-token loop was not) |
| + `--ple-io ram` (n-gram table locked in RAM) | 174 / 173 | 192 / 183 | 5,163 | rejected: decode +-0, prompt -3.5%, 11.5 GB of RAM |
| `--spec-min-p 0.35` | 176 / 171 | 191 / 179 | 5,352 | rejected (noise, acceptance 0.75 -> 0.64) |
| `--spec 5 --spec-min-p 0.35` | 169 / 167 | 188 / 181 | 5,352 | rejected |
| + `--mtp-q4 all` (Q4_0 draft head) | 181 / 170 | 189 / 177 | 5,352 | rejected (net +-0) |
| + CUMX, row ms 1.29 / 1.32 / 1.40 (measured on Qwen4 with STRATA_SPEC_TRACE) | 175 / 173 | 193 / 184 | 5,355 | not adopted |
| batched router, 5 repeats | 174 / 171 | 193 / 183 | 5,515 | **current** |
| + CUMX, Flash-Next row ms, 5 repeats | 177 / 173 | 190 / 183 | 5,517 | not adopted (+0.4% mean) |
| **+ LFUSE: shared-expert gate in the window's router GEMV, sigmoid + scale in the combine** (verify.cpp; `STRATA_LFUSE=1`, every expert resident) | **181 / 175** | **201 / 192** | 5,530 | **adopted**: same tokens, 2 kernels a layer fewer (window 1,169 -> 1,046 kernels), +2.3..4.6% (5 reps) |
| fused expert gate/up + SwiGLU + q8_1 (a new full-warp kernel for n_embd 2048: 8 warps x 4 columns / 32 warps x 1) | quick loop: +-0 / -1.5% | removed: the same tokens and one kernel a layer fewer (1,006 a window), but fewer, longer blocks than the unfused rows cost what the launch saved. Lesson: fusing pays for *tiny* kernels (all launch, like LFUSE's), not for two medium ones |
| **+ Flash-Next pair switches** (`QSA_KV_PAIR QSA_GATE_Q8 QSA_IDX_PAIR RDNA_PAIR GR_TAIL`; exact) **+ fused per-head RMSNorm+RoPE** (`STRATA_NORM_ROPE=1`; rounding-level on AMD, quality top-1 92.73%, PPL 6.337 vs llama.cpp 6.342) | **180 / 179** | **208 / 192** | 5,527 | **adopted** (5 reps): full-attention layer 34 -> 28 kernels, window 972 kernels |
| `STRATA_RDNA_KQ_ALL=1` (pair qkv + z at every window size) | quick loop -2.7% prose | rejected (not exact, slower) |
| hyper-connection kernel occupancy hint `STRATA_GR_WPE` 4 / 16 (default 8) | +-0 | no effect |
| concurrent chats, `--batch 4/8 --batch-mtp` or `--batch 8` (`rdna3/xconc.py`) | 1 chat 223, 2 chats 223 total, 4 chats 237-245 total, 8 chats 243-247 total | not a path past 300: a window holds ~8 rows either way, and a full 8-row window costs about what a single chat's MTP windows do |
| **+ fused top-k + resident plan** (`STRATA_ROUTE_PLAN=1`: router_topk_plan_kernel, the last block builds the plan; exact) | 181 / 182 | 211 / 193 | 5,525 | **adopted** (5 reps, +0.4..1.3%) |
| draft profile (`STRATA_MTP_PROFILE`): first draft 0.61 ms, each further step 0.52 ms (head GEMV over 65K tokens 0.12-0.15, at bandwidth) | | | | nothing grossly slow: smaller draft vocabulary (zh60k) +-0 |
| **`--spec 3 --spec-min-p 0.4`** (was 4 / 0.5; re-tuned for the faster rounds) | **188 / 181** | **209 / 201** | 5,518 | **adopted** (5 reps, +1.7% mean) |
| one more graph node, measured in the engine (`STRATA_DEBUG_PAD=N` empty kernels a layer, removed again) | 5 / 10 a layer: -4.8% / -9.3% | ~2.8 us a node: the ~970 nodes of a window cost ~2.7 ms, the kernels themselves ~6.7 ms. rocprofv3's "exclusive" time understates kernel work (calibrated on rdna3/graphbench.hip) - kernel efficiency is the bigger lever, fusion the smaller |
| `DEBUG_HIP_FORCE_GRAPH_QUEUES` 0 / 1 | +-0 | no effect |
| hyper-connection read: up-pass weights loaded before the grid barrier (exact) | +-0 / -1% | removed |
| **`--ple-io ram`** (n-gram table locked in RAM; the layer-1 wait for the window's rows was 217 us a window on SSD reads) | **190 / 184** | **211 / 202** | 5,164 | **adopted for decode**: +0.6..1.5% decode, prompts -3.2..3.6%, 11.5 GB of RAM locked (`XARGS="--ple-io direct"` restores) |
| `STRATA_MTP_DRAFT_ALL=1` (+ `MULTICOPY`, `QFUSE`) with spec 3: every draft step in one launch | quick loop -2% / +-0 | not adopted: the per-step host round trips are not a large cost |
| GPU-side n-gram lookup (not built) | the layer-1 wait with the RAM table is ~100 us a window (rocprofv3) | below 1%: deprioritized |
| float 256 x 8 router (`native_router_topk`, Qwen3.6's) instead of the FP64-softmax top-k (~9-11 us a layer) | quick loop -1% / -3%, not exact | rejected (removed) |
| expert kernel layouts `STRATA_EXP_AUTO=1`, `STRATA_EXP_MODE` 2 / 4 / 5 / 6 / 7 / 8 (quick loop, code: ref 226.5) | 226.3 / 218.4 / 219.9 / 217.3 / 212.3 / 223.4 / 227.0 | the default layout (mode 0) is already the fastest on Qwen4's IQ4_XS / Q4_K experts; 2 and 6 not even exact |
| expert down (Q4_K, `native_down_kernel`, one dot call a lane at K = 512) with 2 / 4 / 8 rows a warp (exact; 4x-32x fewer blocks) | quick loop +-0 / +-0 / +-0 | removed: block scheduling is not what bounds it |
| per-kernel durations of a GDN layer (~180 us): qkv Q5_K 22.1 us (data floor ~12), z 11.7 (~6), out Q8_0 13.0 (~9.3), hyper-connection read 2 x 15.3 (~4.4), top-k + plan 11.3, expert gate/up 28.2 (~25), expert down 24.4 (~13.5) | | taking every one to a realistic target saves ~1.6 ms a round (~+17%, ~245 code): 300 would need ~8 ms a round against ~10.8 |

**Where this leaves single-chat decode (2026-12-05):** 190 / 184 English, 211 / 202 code on the 4K / 32K benchmark,
~225-230 on short prompts (`xconc.py`, N=1). Batched requests plateau at ~245 tokens/s in total, so this engine's verify
window - not the drafting - is the ceiling: ~9 ms fixed per window + ~1.3 ms per row. Past it needs the window itself
cheaper: the hyper-connection read (2.3 ms a window, ~6x its data), the Q5_K GDN projections (~2x), and fewer dependent
steps per layer.

### Where the rest of the time goes (2026-12-05, toward 500 tok/s)

Bytes a round must read (4-token window, 2.44 tokens accepted): ~4.4 GB, a floor of 4.55 ms at 960 GB/s -> **~536 tok/s
is the ceiling at 100% bandwidth with free drafting**; a practical target is 330-380. A round takes **11.7 ms** now
(`STRATA_DECODE_TIMING`: verify 10.2 + draft 1.5; the host's own share 0.03 ms):

- **~4.6 ms is kernel work** (rocprofv3 kernel trace, `--kernel-trace --stats` on the CLI engine), close to the byte floor:
  the expert kernels already run at ~75-80% of bandwidth.
- **~3.5 ms is the per-node floor of the window's graph: 1,169 kernels a window** (29 a layer x 40 + the draft steps), and a
  HIP graph node costs **~3.0 us** on this card even when empty (`rdna3/graphbench.hip`: 1,200 empty kernels 3.59 ms;
  fork/join branches cost ~19 us each, not more).
- **1.5 ms drafting** (the MTP layer + its head, 2-3 steps a round, each again many small nodes).
- The ~1.4 ms "stalls" a rocprofv3 trace shows inside the window are mostly the profiler's (it slows decode 202 -> 169
  tok/s and they fall at power-of-two kernel counts); the engine's own stage stamps show no single hole.

So the next big step is **fewer kernels per layer** (fusing the expert chain router -> top-k -> plan -> gate/up -> SwiGLU ->
down -> combine, the shared expert's 4-5 launches, the hyper-connection norm/down/up), then a cheaper draft step.
Each kernel removed from every layer is ~0.12 ms a round (~1%).

Switches and settings tried for it, none adopted (decode English 4K / 32K, code 4K / 32K, 5 repeats where marked;
baseline "batched router (5 reps)" 174 / 171 / 193 / 183):

| try | result | decision |
|---|---|---|
| `STRATA_SH_STREAM=1` (shared expert on its own stream) | quick loop -16% / -28% | rejected |
| HIP runtime: `DEBUG_HIP_GRAPH_BATCH_SIZE` 1024 / 4096, `HIP_FORCE_DEV_KERNARG=1`, segment scheduling on | +-0 | no effect (off: -10%) |
| `--pool-workers 1`, `GPU_MAX_HW_QUEUES=1` | +-0 | no effect |
| `STRATA_MEGAKERNEL=1` (needs Q8_0 GDN weights) | +-0 over the Q8_0 pack | not adopted |
| GDN qkv / gate as Q8_0 (`qwen4_strata_gguf.py --gdn-q8`; quality PPL 6.344 vs llama.cpp 6.342) | 175 / 166 / 189 / 183 (5 reps) | not adopted: quick loop +3% did not hold on the full benchmark |
| `STRATA_MTP_GR_R8=1` | 174 / 170 / 191 / 183 (5 reps) | not adopted |
| `STRATA_MTP_QFUSE / MULTICOPY / DRAFT_ALL` | +-0 / +-0 / -2% (quick loop) | not adopted |

Note: the quick loop (`rdna3/q4quick.sh`, one 512-token answer per prompt) tells exact / not exact and catches large
effects; changes of a few percent need the 5-repeat benchmark.

Where a Qwen4 verify window's time goes now (STRATA_VERIFY_PROFILE, ms per window, before the batched router):
expert compute 2.5, GDN projections + recurrence 2.7, hyper-connection mixing 2.4, router + plan 1.9 (now batched),
QSA attention 1.9, shared expert + quantize 1.1, LM head 0.6. Next candidates: the expert kernels for n_embd 2048
(the tuned fast paths are Flash-Next's 2560 / 640), the shared expert's S26 fused path, and a native F32 / Q8_0 read
of the router and hyper-connection weights (quality, QUALITY.md).

## Qwen3.8-Flash-Next (IQ3_S), production server, 2026-12-05

English 138 / 124, code 158 / 152, prefill 1,904 / 3,594 (4K / 32K) - the baseline for future Flash-Next tunes.

## Qwen4: DFlash2 drafter acceptance study, 2026-12-05 ([DFLASH.md](DFLASH.md))

The DFlash2 drafter (5 layers, 7 drafts a pass, public weights) was replayed in numpy over 12 greedy answers from
llama.cpp, using the five hidden-state taps dumped from those answers. Nothing in the engine changed. Tokens per round
at 3 / 5 / 7 drafts: code 3.04-3.21 / 3.63-4.03 / 4.05-4.47, English 2.30 / 2.43-2.51 / 2.50-2.57. The MTP head today:
code 2.47, prose 2.15. Measured verify cost: 9.9 ms at 5 rows, 14.8 ms at 8 rows (~1.6 ms a row). Projected decode with
~1.2 ms of drafting: code ~275-315 tok/s (best at 5 drafts), English ~205 (best at 3 drafts).
**Decision: worth building, with a window that adapts per round.** Code is +25-40%; English is ~+5%.

## Qwen4: UD-Q5_K_M on one card, 2026-12-05 ([Q5_K_M.md](Q5_K_M.md))

Unsloth's UD-Q5_K_M has 27 GB of weights, more than the 24 GB card holds. The new setup `qwen4q5-1gpu` keeps 8,320 of
10,240 experts in VRAM, and the rest are read over PCIe on a miss.

| try | English 4K / 32K | code 4K / 32K | prompt 4K / 32K | decision |
|---|---|---|---|---|
| llama.cpp v1.1.1, `--n-cpu-moe 8` | 51 / 48 | 51 / 48 | 1,698 / 1,624 | baseline |
| llama.cpp v1.1.1 + MTP, `--n-cpu-moe 8` | 66 / 63 | 71 / 67 | 1,632 / 1,546 | baseline |
| this engine, all-experts profile (layer order); hit rate 89.5% | 113 / 109 | 121 / 118 | 3,324 / 4,862 | superseded |
| this engine, usage profile (routing of 2 short chats); hit rate 99.6% | **155 / 144** | **167 / 162** | 3,604 / 4,877 | **adopted** (`rdna3/profiles/qwen4-q5km-usage.bin`) |

Quality (QUALITY.md test, perplexity): Q5_K_M 6.280 against IQ4_XS 6.337 in this engine (-0.9%; English -2.8%, code +1.1%).
`--n-cpu-moe` 6 / 7 / 8 for llama.cpp gave 76 / 81 / 81 tok/s on a short prompt; at 6 VRAM was 99% full.

## Repository trimmed to this project, charts redrawn, 2026-12-05

- **Removed:** upstream Strata parts this box does not use: the desktop app (`apps/`), the Intel (`sycl/`) and Mac (`metal/`)
  ports, packaging, Docker, integrations, Windows launchers, upstream's community benchmark results (2,185 files), and
  the docs for those. History keeps them. `strata_cli/` and `strata_control/` stay (the server imports them).
- **Checked:** clean builds of `engine/strata` and `engine/strata-qwen4-35b`.
  - Qwen4 quick test: same tokens as the reference (code 226 tok/s, prose 205).
  - Flash-Next: teacher-forced log-probabilities byte-identical between the binaries built before and after (4,995
    positions).
  - Both models serve and answer.
- **Charts:** `plot.py` groups runs by model and quant. The Q5_K_M llama.cpp runs had reused the IQ4_XS labels, so the
  old `compare-qwen4-35b-a3b.png` showed Q5_K_M llama.cpp numbers as the IQ4_XS baseline. It now writes
  `compare-` and `progress-<model>-<quant>-{light,dark}.png` in the record style.

## Qwen4: DFlash2 drafts in the engine, now the IQ4_XS default, 2026-12-05 ([DFLASH.md](DFLASH.md))

Upstream Strata's DFlash2 drafter (written for Flash-Next, CLI only) ported to Qwen4's drafter and served:

- **What changed:**
  - The pack tool takes Qwen4's drafter (`--tap-point attn_mix_next`; the causal flag comes from its config).
  - The kernels take 16 query / 2 K/V heads and causal block attention.
  - The taps are the attention hyper-connection mix of layers 20 / 24 / 28 / 32 / 36, in the verifier and the prompt
    path.
  - `--draft dflash2` now runs under `--serve`, one conversation at a time. Its 2K context ring carries over to the
    next turn of the same chat; positions are kept only when a hash of the tokens up to them matches, so another
    conversation's rows are masked.
  - The window per round comes from the existing cost-aware rule (`STRATA_SPEC_COST`, on with DFlash2). It uses
    acceptance learned per probability and the measured round cost per width.
- **Drafter speed, per round:** 1.85 -> 1.45 ms.
  - Split-K Q8 GEMMs for the small matrices: k / v 17 -> 8.6 us, down 49 -> 29 us, fc 80 -> 38 us.
  - One launch for all five layers' context K/V.
  - 64-key attention chunks: 132 blocks instead of 68.
  - The prompt's 2K context in one pass, with one wait instead of 256.
- **Checks:**
  - Against the numpy reference on real taps: 7 of 7 drafts equal, final rows cos >= 0.9997.
  - With the drafter off: Qwen4 gives the same tokens as the reference, and Flash-Next's log-probabilities are
    byte-identical (4,995 positions).

| run (5 repeats) | English 4K / 32K | code 4K / 32K | prompt 4K / 32K | decision |
|---|---|---|---|---|
| MTP drafts, window 3 (production until now, same session) | 190 / 184 | 211 / 202 | 3,998 / 5,153 | baseline |
| DFlash2, window up to 6, first build | 197 / 194 | 251 / 228 | 3,784 / 4,921 | - |
| DFlash2, window up to 6 (one context wait, no MTP prompt K/V) | 196 / 202 | 250 / 227 | 3,834 / 4,936 | - |
| DFlash2, window up to 8 | 190 / 194 | 249 / 226 | 3,964 / 4,931 | rejected (English) |
| **DFlash2, window up to 6, the default config** | **196 / 193** | **255 / 228** | 3,828 / 4,946 | **adopted** |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/dflash2-engine-dark.png">
  <img src="img/dflash2-engine-light.png" alt="Qwen4-35B-A3B IQ4_XS decode and prompt speed: llama.cpp + MTP, this engine with MTP drafts, this engine with DFlash2 drafts">
</picture>

- **Decode:** code +21% at 4K and +13% at 32K; English +3% / +5%. Short prompts in the CLI quick test (single runs): code 304-333, prose 218-226 (MTP: 247 / 222).
- **Prompt processing:** about 4% lower.
  - The first prompt after a start is as fast as before (5,281 vs 5,278 at 32K). Every later one is 4.1% slower
    (4,940 vs 5,150).
  - It is not the drafter's prompt work (20 ms a request), the window width (MTP at window 6 shows no loss) or heat
    (same at 50 and 64 C).
  - The read itself took the same GPU time in one traced pair. The rest is around it (parking the previous
    conversation, the wait before the read): open, in NEXT.md.
- **Window rule:** a fixed probability cut (`--spec-min-p` or `--draft-conf`) left English below MTP in the quick loop.
  The cost-aware rule beat MTP on both kinds of text.
- **Off switch:** `XARGS="--draft mtp --spec 3"`. Without the pack, `run.py` falls back to that by itself.

## Qwen4: toward 500 tok/s, step 1: what a round costs by width, and the 8-row fault, 2026-12-05

The research plan ([`reports/`](../../../reports/) outside the repo; summary in NEXT.md) asks first where a round's time goes.
Two new tools measure it: `rdna3/q4ktime.sh WIDTH` (a rocprofv3 trace with every window forced to one width, then each
kernel's time per round) and `claude_bench q4` (the Qwen4 decode GEMVs at widths 1-8).

**A round by width** (CLI, code prompt, DFlash2, `STRATA_SPEC_T_CYCLE=1,...,8`; ms a round, drafting included):

| rows | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| before | 9.31 | 9.99 | 11.29 | 12.08 | 13.38 | 14.47 | 16.18 | 18.96 |
| after the fix below | 9.30 | 9.97 | 11.26 | 12.05 | 13.35 | 14.44 | 16.16 | **17.39** |
| distinct experts a layer | 8 | 12.4 | 16.5 | 19.4 | 23.7 | 26.2 | 29.3 | 33.1 |

- **The fixed part is the largest:** one row costs 9.3 ms against a memory floor near 3 ms.
- **Each added row costs ~1.15 ms**, of which the expert kernels take ~0.57 ms (about 2.5 times their new bytes).
- **Neighbouring tokens share experts:** 8 rows read 33 distinct experts a layer, not the 57 of unrelated tokens.
  Each added row brings ~3.5 new ones.
- **At 1 row** (`q4ktime.sh 1`): 1,043 kernels a round, GPU busy 7.9 ms, 3.5 ms idle between kernels (rocprofv3
  adds ~1 us a kernel). Largest: generic GEMVs 1.0 ms (110 launches), hyper-connection reads 0.82 ms, small GEMVs
  0.67 ms (137 launches), expert gate/up + down 1.08 ms, head 0.42 ms, drafter ~1.1 ms, router 0.35 ms.

**The 8-row fault:** the RDNA GEMV kernels unrolled their superblock loop twice at 8 columns, and the compiler then
fitted the 8-column body into fewer registers than the 7-column one. The Q6_K head took 1,913 us at 8 columns against
885 at 7. Unrolling once at 8 columns: 890 us; Q5_K qkv 46.6 -> 39.2 us. Capping the occupancy instead
(`amdgpu_waves_per_eu`) changed nothing. Same arithmetic in the same order: the same tokens (512 of 512, code and prose,
every width), and Flash-Next's log-probabilities byte-identical (4,995 positions).

| run (5 repeats) | English 4K / 32K | code 4K / 32K | prompt 4K / 32K | decision |
|---|---|---|---|---|
| DFlash2, window up to 6 (the default) | 196 / 193 | 255 / 228 | 3,828 / 4,946 | baseline |
| DFlash2, window up to 8, after the fix | 197 / 198 | 250 / 227 | 3,957 / 4,944 | not adopted (noise) |

The fix stays (8 rows now cost what the slope predicts); the window stays at 6 until rows get cheaper.

## Qwen4: toward 500 tok/s, step 2: the expert kernels, 2026-12-05

`native_expert_bench` now takes the expert shape from the GGUF, so it runs on Qwen4's rows (2048 x 512, IQ4_XS gate/up,
Q4_K down). Bench on layer 5, a group = one expert, 26 experts x 2 entries = one layer of a 6-row window:

| | gate/up, 26 x 2 | down, 26 x 2 | down, 32 x 1 | down, 16 x 4 |
|---|---|---|---|---|
| before | 51.6 us | 46.7 us | 35.0 us | 52.1 us |
| after | 35.4 us | 22.8 us | 19.0 us | 24.8 us |

- **Gate/up: the IQ4 lookup.** On gfx1100 the IQ4_NL / IQ4_XS byte lookup took the CUDA path, 6 `__byte_perm` per 8
  values, and HIP's `__byte_perm` is a byte-by-byte emulation. The 4-`v_perm_b32` lookup was there for gfx906 only;
  it now runs on every HIP target (`iq_kernels.cu`, `native_mmvq.cu`). Exact: the same table bytes. Gate/up -25 to -38%.
- **Down: a new kernel for Q4_K at n_ff 512** (`native_down_q4k_s8_kernel`). The old one gave each row a whole warp and
  redid the weight loads and a 5-step warp sum for every entry, so its time followed the entries, not the bytes: 16 x 4
  (9.4 MB) took longer than 32 x 1 (18.9 MB). Now 8 lanes hold a row, the weights are loaded once per expert, and each
  lane adds its 4 calls in the warp sum's own pairs before the last 3 steps. Same sum, same order: bitwise. On by
  default (`STRATA_Q4K_DOWN=0` turns it off).
- Tried and dropped: an 8-lane gate/up kernel (bitwise, but slower than the old one once the lookup was fixed); rows
  per lane group above 2 (register spills).

Checks: the same tokens on the code and prose prompts (512 each, CLI); Flash-Next's teacher-forced log-probabilities
byte-identical (4,995 positions). A round at 6 rows (kernels serialized): GPU time 13.32 -> 12.15 ms.

| run (5 repeats) | English 4K / 32K | code 4K / 32K | prompt 4K / 32K |
|---|---|---|---|
| DFlash2 default (before) | 196 / 193 | 255 / 228 | 3,828 / 4,946 |
| IQ4 lookup + Q4_K down kernel | **202 / 205** | **271 / 238** | 3,961 / 4,943 |

Adopted. The lookup fix may also speed up Flash-Next (IQ4_NL down) and Q5_K_M; their rows are not re-measured yet.

Also measured, not adopted yet (bitwise, ~1% each in the CLI; to be A/B'd together): `STRATA_RDNA_KQ_R=2` (the Q4_K /
Q5_K / IQ4_XS GEMV takes 2 rows a wave at 4+ columns, so each column's activation loads serve 2 rows; Q5_K qkv+z at 6
columns 43.8 -> 40.7 us, at 8 55.4 -> 47.8) and `STRATA_EXP_MODE=9` (the fused IQ4_XS gate/up, -7% in the bench).

What is left in a 6-row round (12.15 ms of GPU time plus ~3.2 ms between ~890 kernels): hyper-connection reads 1.71 ms
(80 launches), gate/up 1.52, Q5_K qkv/z 1.28, down 1.06, small GEMVs 0.96 (99 launches), the head 0.79, the drafter's
GEMMs 0.83, the router 0.49.

## Qwen4: GPU clock and undervolt at the 294 W cap, 2026-12-05

The CLI quick test (`rdna3/q4quick.sh`, DFlash2, 512 tokens of code and of prose) at each clock setting, the power cap
at 294 W throughout. Power, real clock and voltage are medians of 4 Hz samples while the GPU was busy. Every row gave
the same tokens.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/clock-sweep-dark.png">
  <img src="img/clock-sweep-light.png" alt="Qwen4 IQ4_XS decode by GPU clock setting at a 294 W cap">
</picture>

| setting | real clock | busy power | code tok/s | prose tok/s |
|---|---|---|---|---|
| 2,300 MHz, -50 mV (daily) | 2,346 MHz | 215 W | 299.7 | 179.4 |
| 2,600 MHz, -50 mV | - | 243 W | 320.9 | 191.5 |
| 3,000 MHz, -50 mV | 2,868 MHz | 293 W | 334.2 | 200.7 |
| 3,200 MHz, -50 mV | 2,845 MHz | 293 W | 335.0 | 200.9 |
| 3,000 MHz, -80 mV | 2,936 MHz | 293 W | 337.1 | 202.7 |
| 3,200 MHz, -80 mV | 2,945 MHz | 293 W | 338.6 | 203.0 |
| 3,200 MHz, -100 mV | 2,987 MHz | 293 W | **340.5** | **204.0** |

- Decode follows the real core clock almost 1:1: +27% clock gave +13.6%, because about half of a round is small
  kernels and the gaps between them.
- From 3,000 MHz up the card sits at the 294 W cap, so a deeper undervolt buys clock: -100 mV runs 120 MHz faster
  than -50 mV at the same power.
- The root helper (`tools/strata-oc`) refuses a cap above 294 W and a clock above 3,200 MHz. Raising the cap toward
  350 W needs the owner to change and reinstall that helper. Not tried here.
- Not adopted as the daily tune: the 3,000 MHz `perf` mode has coil whine, and -100 mV was run for minutes, not
  hours. The daily tune stays 2,300 / 1,400 MHz, -50 mV, 294 W; `perf` mode is the owner's choice.

Data: [clock-sweep.json](clock-sweep.json); chart: `python clock.py`.


## Qwen4: toward 500 tok/s, step 3: the Q5_K and Q6_K GEMVs, 2026-12-06

The qkv / z matrices (Q5_K, 2048 -> 12288 as one pair) and the head (Q6_K, 2048 -> 248,320) gave each row a whole
wave: 32 lanes, each with 8 weights of a superblock. At 6 columns that is ~26 vector loads per row and superblock, 18
of them the same activation bytes again for every row. The ISA count put the kernel at its instruction issue limit,
not at its bytes.

`STRATA_RDNA_KQ_V=1`: one lane does the work of 4 neighbouring lanes (the 4 quarters of a 32-value block), so 8 lanes
make a row and a wave 4 rows. Each of the 4 is the old lane, with the same decode, the same products and the same chain
of adds. The 4 sums meet in the order the old wave sum used ((q0 + q1) + (q2 + q3)), then the last 3 steps run across
the row's 8 lanes: the same result, bit for bit. The loads come as 16-byte runs, and each column's 32 activation
bytes and scale are read once for the 4. For the 2048-wide inputs the superblock count is fixed at 8 and the loop is
unrolled twice, so the next superblock's loads are in flight while this one is summed.

claude_bench q4 (random weights, rotated past the 96 MB cache), us, bitwise the old kernel at every width:

| columns | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|
| Q5_K qkv+z, old | 44.4 | 43.8 | 47.1 | 50.7 | 55.8 |
| Q5_K qkv+z, 4 lanes a lane | **28.5** | **29.5** | **32.8** | **35.9** | **39.6** |
| Q6_K head, old | 513 | 583 | 696 | 783 | 909 |
| Q6_K head, 4 lanes a lane | **492** | (old) | **648** | **678** | **730** |

The head keeps the old kernel at 1-3 and 5 columns, where it streams at ~1,000 GB/s and the new one does not.
Tried and dropped: unrolling all 8 superblocks (register spills, 3x slower); unroll 4.

Adopted for Qwen4 IQ4_XS: `STRATA_RDNA_KQ_V=1` in `rdna3/configs/qwen4-1gpu.json`. It is off elsewhere, and
Flash-Next's teacher-forced log-probabilities stay byte-identical (4,995 positions, experts on the GPU and on the CPU).

| measure | before | after |
|---|---|---|
| CLI quick test, code / prose (the same tokens) | 299.3 / 179.2 tok/s | **304.0 / 181.6** (+1.6% / +1.3%) |
| in the engine at 6 rows: Q5_K qkv/z, us a launch | 44.4 | **34.7** |
| in the engine at 6 rows: the head, us | 786 | **614** |
| server, 5 repeats: English 4K / 32K | 204.9 / 199.0 | 204.2 / 202.5 |
| server, 5 repeats: code 4K / 32K | 263.2 / 237.8 | 274.3 / 239.3 |

"Before" in the server rows is the mean of the day's two baseline runs (English 4K: 203.3 and 206.5): the run-to-run
noise is about the size of the gain. The CLI gives the same tokens every run, so its +1.5% is the clean number.

### Why server runs of the same prompts give different text

With DFlash2 the server always picks the verify window with the cost-aware rule (`spec_cost` in `generate.cpp`). It
learns each window's cost in ms from the rounds it has timed. The verifier's numbers depend a little on the window
size, so at temperature 0 the text can change when the window does. Any speed change, faster kernels included,
changes the windows, and after the first request the text drifts. This is by design. The first request on a fresh
server gave the same text with and without `KQ_V=1` (e3569c23 on five fresh servers), and the CLI gives the same
tokens every time. So kernel A/B tests belong in the CLI; the 5-repeat server benchmark measures the whole system.

### Not adopted

- `STRATA_EXP_MODE=9` (the fused IQ4_XS gate/up): the first request on a fresh server gave different text on each of
  four starts (28fe5547, b771b869, b2b88371, 46f8d2da), where the default and `KQ_V=1` always gave e3569c23.
  Something in that path is not deterministic; open. In the engine it was also not faster at 6 rows (39.6 against
  38.0 us).
- Hyper-connection read, load order (`STRATA_GR_PRE`, removed): the down pass's activation loads before its weights,
  the up pass's weights fetched at kernel start, and a block barrier that waits for LDS only (`__syncthreads` waits
  for every global load in flight). Bitwise, no spills, but 21.7 against 21.3 us a launch. The kernel reads ~4 MB a
  launch, close to the memory's rate already, and fetching the up weights early only made them compete with the down
  weights. The rest of its 21 us is the chain of launch, grid barrier and fold.
- `STRATA_RDNA_KQ_R=2` (2 rows a wave for the Q4_K / Q5_K / IQ4_XS GEMV at 4+ columns): ~1% in the CLI, not yet run
  in the server.

What is left in a 6-row round (11.90 ms of GPU time plus ~3.2 ms between 887 kernels, timed one kernel at a time):
hyper-connection reads 1.65 ms (77 launches), gate/up 1.52, down 1.06, Q5_K qkv/z 1.00, Q8_0 GEMVs 1.14 (the shared
expert and the rest, 105 launches), the head 0.59, the router 0.50, the GDN step 0.39, the drafter's GEMMs 0.65.

## Qwen4: toward 500 tok/s, step 4: temperature 1, and the PLE batch switch, 2026-12-06

Every speed so far was greedy (temperature 0). That makes A/B tests and byte checks possible, and it is the best case
for drafting. The owner uses temperature 1, so this step checks that drafting stays exact when sampling, measures it,
and makes it the server's default.

### Is drafting exact when sampling?

Yes. In each verify window the model samples its own token at every row (`Verifier::run` in `verify.cpp`, the host's
`sample_tokens`), with a random draw fixed by the seed and the position (`Philox(seed, position)`). A draft is kept only
when it equals the model's own sampled token at that position (`generate.cpp`, the acceptance loop after `ver.run`).
DFlash2 proposes one fixed token per position, and for such a draft this keeps exactly what the usual
rejection-sampling rule keeps (the draft survives with probability p(draft); otherwise the token comes from the
model's distribution without the draft). So the text is a true sample from the model, and the draw for a position
does not depend on how the text was cut into windows.

Checked: the CLI with `--temperature 1 --top-p 0.95 --top-k 20 --seed 1` gave the same 514 tokens twice on both
prompts. The server gave the same text for the same seed after its first request; the first request on a fresh
server can differ a little, for the reason in step 3 (the window costs it learns change the arithmetic slightly). That is
not a sampling fault: every run is a correct sample.

### Temperature 1 against greedy, same build, same server

`rdna3/xbench.py --temperature 1.0 --top-p 0.95 --top-k 20` (new options; repeat r sends seed 42 + r), 5 repeats a
cell, four runs alternating greedy and temperature 1 on one server (`STRATA_RDNA_KQ_V=1 STRATA_DF_PLE=1`, daily
tune). Each number is the mean of the two runs' medians.

| tok/s | English 4K | English 32K | code 4K | code 32K | draft acceptance English / code |
|---|---|---|---|---|---|
| greedy | 206.2 | 201.2 | 265.6 | 236.2 | 0.60 / 0.67 |
| temperature 1, top-p 0.95, top-k 20 | 194.1 | 194.0 | 257.7 | 241.7 | 0.55 / 0.68 |
| change | -6% | -4% | -3% | +2% | |

English loses 4-6% (fewer drafts match a sampled token); code is about the same. The single-prompt CLI runs agree:
code 287-308 and prose 186-200 tok/s over three seeds, against greedy's 307 / 182. Which text gets written moves the
speed more than greedy against sampled does.

The server's default sampling for Qwen4 (`rdna3/configs/qwen4-1gpu.json`, `qwen4q5-1gpu.json`) is now temperature 1.0,
top-p 0.95, top-k 20 (the model card's thinking set; it was 0.7 / 0.8 / 20). A request's own values still win.

The window floor (`--spec-min-p`, sent per request with `strata_tune`) at temperature 1, English and code 4K, 6
repeats each: 0.3 gave 194.7 / 255.2, 0.5 195.4 / 257.1, 0.6 199.4 / 256.3, and 0.4 (the default) 203.6 / 271.0 at the
start and 197.8 / 259.4 at the end of the sweep. All inside the drift; 0.4 stays. (A greedy CLI sweep of the same
rule moved prose from 182 to 220 tok/s, but there each setting writes different text after the first 20-120 tokens, so it says
nothing about the rule.)

### Adopted: `STRATA_DF_PLE=1`

The per-layer-input (PLE) steps at layer 1 ran row by row: 8 small kernels a row, 48 a 6-row window. The existing
opt-in `STRATA_DF_PLE=1` does the window in 8 launches with the same arithmetic. CLI, two alternating pairs: code
306.6 / 306.3 against 304.1 / 304.2 tok/s (+0.8%), prose 182.5 / 182.9 against 181.5 / 179.8, the same tokens
(34e4c977). It is on in `qwen4-1gpu.json`. The server numbers above are with it.

### Tried, not adopted

| try | result |
|---|---|
| PLE row reads: skip the per-row `madvise` when the table is locked in RAM | host time 0.098 -> 0.029 ms a round, speed +-0 (not on the critical path); reverted |
| `STRATA_DF2_PRIO=1` (the drafter on a high-priority stream) | code +0.4%, prose -0.1% (three runs each): noise |
| `STRATA_DF2_FORK=1` | -0.3% |
| `STRATA_SH_STREAM=1` (shared expert on its own stream) | code -32%, prose -8 to -23% |
| `HIP_FORCE_DEV_KERNARG=1` | +-0 |
| `STRATA_VERIFY_EARLY_PLE_FLAG=1` | -0.9% |
| `STRATA_QFUSE_HC=1`, `STRATA_FUSE_HITS=1` (gfx12 defaults) | +-0 / -0.3% |
| `STRATA_DF2_ATTN_CHUNK=32` | the engine aborts ("corrupted size vs. prev_size") while capturing the 5-row window; a bug, left off |
| window rule at temperature 1, CLI, seeds 1-3 (mean code / prose tok/s): min-p 0.4 (default) 300.7 / 193.1; `--draft-conf 0.3` 296.0 / 204.1; min-p 0.3 292.7 / 190.0; `--spec 8 --draft-cap 8` 291.5 / 189.8 | no clear winner. Even with a fixed seed the text changes with the window (the sampled row's numbers move a little), so 3 seeds are not enough; `--draft-conf 0.3` on prose (+6%) is worth a longer run |

Two things measured on the way:

- The drafter's small GEMMs are bound by load latency and launch cost, not arithmetic. `dflash2_gemm_bench` (new
  `STRATA_DF2_VARIANTS=` option): the loads-only variant 9 is barely faster than the real kernels (o 14.3 against 18.9
  us, kv 9.3 against 11.3, qkv 15.5 against 21.7). A faster inner loop would not help them; fewer launches would.
- The card does slow down after idle gaps, but only a little: a 22 MB read takes 37 us back to back, 41-43 us after
  a 30-300 us gap and 48 us after 1-3 ms (`DS_UCLK`, `GFXOFF` on; memory clock 96 MHz at idle). Not the cause of
  the slow first drafter kernels in the per-kernel trace, which comes from timing one kernel at a time.

## Qwen4: toward 500 tok/s, step 5: the owner's perf tune, fewer launches, 2026-12-06

Not committed (the owner asked for no commits in this session). The six switches below are on in
`rdna3/configs/qwen4-1gpu.json` and in the installed binary; all of them give the same tokens as before (hash
`34e4c977` on both `q4quick` prompts every run). The Flash-Next identity check (`tools/quant_quality.py run --config
../bench/fn-identity/fn.json`, 5 x 999 positions) is byte-identical to `lut.tsv`.

### The owner's perf tune on the server: +7-19%, and one crash

The owner started the server at 3,200 MHz, -100 mV, the same 294 W cap. Two paired 5-repeat runs each way (xbench,
256 tokens), against the daily-tune runs of step 4:

| tok/s | English 4K / 32K | code 4K / 32K | prompt 4K / 32K |
|---|---|---|---|
| greedy, daily tune | 206 / 201 | 266 / 236 | 3,992 / 5,009 |
| greedy, perf tune | 234 / 239 | 300 / 273 | 4,650 / 5,560 |
| temperature 1, daily tune | 194 / 194 | 258 / 242 | |
| temperature 1, perf tune | 218 / 228 | 285 / 259 | |

Board power (`power1_average`, 0.5 s samples, 728 of them): median 293 W while busy, 1% of samples above 320 W, 2
above 350 W (363 W the highest); hotspot 84 C.

About 15 minutes later, during a CLI run at the same tune (the baseline arm of an A/B, no new code switched on), the
machine reset: the kernel log has the card's audio function "Unable to change power state from D3hot to D0, device
inaccessible" at 02:42:39, and the next boot "Previous system reset reason [0x08000800]: an uncorrected error caused a
data fabric sync flood event" - the card dropped off the PCIe bus. The tune did not survive the reset; the daily tune
(2,300 / 1,400 MHz, -50 mV, 294 W) was applied again and everything below is at it.

### The GDN layer's conv + gate/beta + step in one launch (`STRATA_GDN_FUSE=1`)

`gdn_conv_step_fused` does what `gdn_conv_ab_multi` and `gdn_step_norm_multi` did, with the conv outputs and the
gate/beta values kept in shared memory: 17.2 us against 21.9 us for the two kernels, one launch fewer in each of the
30 GDN layers. `gdn_parity` section 5b compares it bitwise with the two-kernel path (2 shapes, 1-8 tokens, with and
without the q8_1 output: 32 cases, 0 failures). One detail it needed: the q/k L2 norm's sum must be lane 0's
butterfly result broadcast, not each lane's own (on gfx11 the first step compiles to an fma whose operands differ by
lane, so lanes can disagree by 1 ulp). CLI, three alternating pairs: code 306.9 -> 311.6 tok/s, prose 182.5 -> 185.4,
same tokens (34e4c977).

### The router's top-k: 10.5 -> 7.1 us (`STRATA_ROUTER_THRESH=1`)

A graph-timed bench of the top-k kernel alone (6 tokens, 256 experts, top 10; an empty kernel is 3.0 us a graph node
here): max only 3.25 us, max + double exp + sum 4.77 us, the whole kernel 10.47 us. The selection - ten rounds of a
wave-wide argmax - was 5.7 us: each round is about 150 instructions, nearly all one dependent chain through scalar
mask registers. A dependent fp32 op costs 2.6 ns on this card, a dependent fp64 op 17.5 ns.

The new selection gives the same picks without the rounds. The 10th largest of the 32 lanes' maxima is a lower
bound for the 10th pick (ten real experts are at or above it). The experts at or above the bound - usually 10-20 -
are packed and each one's place is counted against the others with one 64-bit key compare (probability bits, then
the inverted index: larger key = earlier pick). More than 32 candidates (wide ties): the old loop. Lanes hold 8
experts for 256 (16 before). `hip_router_fast` compares it bitwise with the portable kernel on 65,536 rows at 512,
384 and 256 experts (k 10 and 8): normal rows, many exact ties, near-ties, a wide spread, NaN rows, all-equal rows,
rows of five values, rows mostly -inf (zeros tie) - 0 rows differ, both sum paths. Tried first and dropped: every
thread counting its own place among all 256 (6.2 us of compares: slower than the loop).

CLI, three alternating pairs: code 311.8 -> 314.0 tok/s, prose 185.3 -> 186.9, same tokens.

### The top-k in the shared expert's gate/up launch (`STRATA_ROUTE_SHPAIR=1`)

On one GPU with every expert resident nothing reads the router's picks between the top-k and the shared expert, and
the shared expert's gate/up GEMV does not need them. `q8_0_pair_route_kernel` runs the top-k + plan in its first
blocks (one per token, 128 threads; the last one to finish builds the plan) and the gate/up rows in the rest: the
top-k costs no launch of its own and runs beside the GEMV. Code 314.2 -> 320.1 tok/s (+1.9%), prose 187.0 -> 190.3
(+1.7%), same tokens.

### The shared expert's SwiGLU in that launch too (`STRATA_SH_SWQ=1`)

The last of the 64 blocks of a 32-row group (its 32 gate rows and 32 up rows) quantizes that group, one wave per
token, with `native_swiglu_quantize_q8_1_kernel`'s expressions and lanes. Code 319.9 -> 323.7 tok/s (+1.2%), prose
190.6 -> 192.6 (+1.0%), same tokens.

### The shared expert's down GEMV in the experts' SwiGLU launch (`STRATA_SH_DOWN_DEFER=1`)

The shared expert's down GEMV (Q8_0, 512 -> 2,048, its output is only read by the combine) waits until the experts'
SwiGLU launch and runs in its extra blocks: `swiglu_entries_wave_kernel` does the SwiGLU in its first blocks and the
down rows in the rest (`native_mmvq_wave_exact`'s code, unchanged). The first version changed the text: on a
1-token window the shared gate is applied to the down's output right after it, so the deferred down overwrote the
scaled values. It now defers only when the gate is left to the combine. Code 323.7 -> 325.0 tok/s, prose 192.6 ->
194.4, same tokens.

### The router GEMV in that launch too (`STRATA_ROUTE_RR=1`)

The router's logits (256 experts + the shared gate, bf16 rows) were their own launch before the top-k. Now the first
257 blocks of `q8_0_pair_route_kernel` compute them, with the bf16 multi kernel's 256-thread arithmetic done by 128
threads (two accumulators each, the same order, so the same bits), and the top-k blocks wait on a counter for all 257
rows. The wait is safe in any block order: only the top-k blocks (one per token, 128 threads) ever spin, far too few
to take the room the row blocks need. Three alternating pairs, all up: code 326.65 / 326.43 / 326.51 -> 327.41 /
327.42 / 327.33 tok/s (+0.25%), prose 194.4 -> 194.6, same tokens. Small but consistent: kept.

### Server, the six switches on (daily tune)

`rdna3/xbench.py`, 5 repeats a cell, 256 tokens, four runs alternating greedy and temperature 1 on one server. Each
number is the mean of the two runs' medians. "Before" is step 4's table: the same protocol and the same daily tune,
the night before.

| tok/s | English 4K | English 32K | code 4K | code 32K | draft acceptance English / code |
|---|---|---|---|---|---|
| greedy, before | 206.2 | 201.2 | 265.6 | 236.2 | 0.60 / 0.67 |
| greedy, step 5 | 216.3 | 222.2 | 279.2 | 261.8 | 0.59 / 0.69 |
| change | +5% | +10% | +5% | +11% | |
| temperature 1, before | 194.1 | 194.0 | 257.7 | 241.7 | 0.55 / 0.68 |
| temperature 1, step 5 | 211.4 | 207.1 | 283.5 | 246.3 | 0.57 / 0.66 |
| change | +9% | +7% | +10% | +2% | |

All 80 requests returned the three codes. Prompt speed is unchanged (4.0-4.2K tok/s at 4K, 5.1K at 32K). The CLI
gained 7% on both prompts with the same tokens; the server's cells spread around that because each run writes
different text (step 3 explains why).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/step5-switches-dark.png">
  <img src="img/step5-switches-light.png" alt="Qwen4 IQ4_XS, CLI decode speed after each step-5 switch: code 306.9 to 327.4 tok/s, prose 182.5 to 194.6">
</picture>

### Barrier-free dependent launches ("chain"): does not work on this card

The plan from step 5's notes: in the verify graph, drop the AQL barrier bit between dependent kernels and let each
kernel wait for its predecessor with a flag in memory. With `DEBUG_HIP_FORCE_ASYNC_QUEUE=1
DEBUG_HIP_FORCE_GRAPH_QUEUES=1`, ROCm dispatches a graph kernel node without the barrier when its single parent has
several children, so after the capture each run of flag-aware kernels was re-hung from the first one's parent. A
microbench of one-block kernels had gone from 8.9 to 6.7 us a kernel.

It was built for the nine kernels of a GDN layer (373 of ~400 such nodes a window lost their barrier) and the engine
hung: kernels waited for flags that never came. A 2 s timeout in the wait turned the hang into a report: the waiters
were mostly the out-projection GEMV waiting on the conv kernel. A standalone test with the engine's own code found where it breaks:

| chain of graph kernels (each waits for the one before) | result |
|---|---|
| 40 one-block kernels | fine, 7.65 -> 6.02 us a kernel |
| 2,000 blocks of 512 threads + 48 KB LDS, then 8,000 blocks of 256 threads | hangs |
| 4,000 blocks, then 4,000 blocks of the same kernel | hangs |
| 40 kernels of 64 blocks, all the same | 113 waits time out |
| 2,000 light blocks, then 8,000 heavy ones | fine |

It fails as soon as the kernels have many blocks. The likely cause (not shown directly): without the barrier the
card starts placing the next kernel's blocks while the previous kernel still has blocks waiting for room, so the
waiting blocks hold the space their producer needs. That fits the one case that works, a light kernel followed by a
heavy one. (A read of the hardware queue ID also showed a 12-kernel chain alternating between two hardware queues,
pipes 1 and 3; longer chains stayed on one and failed all the same.) Whatever the cause, spin-waiting between kernels
is not deadlock-free here, and the one-block microbench could not show it. The code was removed; the patch
(`chain-attempt.diff`) and the test (`chain-microbench.hip`) are kept in `~/work/rdna3/bench/step6-chain/`.

### Tried and dropped

| change | CLI (code / prose tok/s) | result |
|---|---|---|
| shared expert SwiGLU in the down launch (`STRATA_SH_SWIGLU`) | -1.6% | dropped |
| the PLE ready flag raised early (`STRATA_VERIFY_EARLY_PLE_FLAG=1`, again on the new path) | 326.4 / 194.5 -> 319.6 / 193.1 | stays off |
| the verify combine in the experts' down launch (`STRATA_DOWN_COMBINE`, last block of each 32-row chunk combines it) | 327.2 / 194.5 -> 326.1 / 194.5 | removed: bitwise (135 M values compared, 0 differ) but the down kernel's tail got longer by what the combine saved |

## Qwen4: this engine against upstream Strata 0.2.28 on the same card, 2026-12-06

Question: is the newer upstream Strata faster here, and should this project move onto it? Measured: no, not for
decode. Upstream is the base to pull single fixes from, not to rebase onto yet.

Upstream `Niko1221/Strata` v0.2.28 (engine 0.1.75.0) was built from source for this card
(`-DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DSTRATA_GEOMETRY=q4_lite`) in
`~/work/rdna3/bench/upstream/`. It loads this project's pack and model files as they are. Its MTP files came from
its own `terminal/tools/mtp_qwen4_rt.py`. Its own gfx11 defaults were on (23 + 11 switches), every expert resident.

| CLI, 512 greedy tokens, single runs | code tok/s | prose tok/s |
|---|---|---|
| upstream 0.2.28, MTP drafts, window 3 (repeat: 144.5 / 125.1) | 144.6 | 124.8 |
| upstream 0.2.28, MTP, window 4 / window 2 | 138.9 / 131.6 | 127.5 / 119.7 |
| upstream 0.2.28, DFlash2 | does not start | does not start |
| this engine, MTP drafts, window 3 | 255.9 | 230.2 |
| **this engine, DFlash2 (the default)** | **327.7** | 194.8 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/upstream-0.2.28-dark.png">
  <img src="img/upstream-0.2.28-light.png" alt="Qwen4-35B-A3B IQ4_XS decode on one RX 7900 XTX: upstream Strata 0.2.28 with MTP drafts, this engine with MTP drafts, this engine with DFlash2 drafts">
</picture>

- **Same drafter (MTP, window 3):** this engine is 1.77x upstream on code and 1.84x on prose. Tokens per round are
  the same (2.40 against 2.43 on code), so the gap is the cost of a round: 16.6 ms upstream, 9.5 ms here.
- **Best against best:** 2.27x on code (327.7 against 144.6).
- **Why upstream is slower here:** its Qwen4 speed-ups are compiled for NVIDIA only (`cmake/strata_geometry.cmake`:
  the HIP q4_lite build was "measured on no AMD card"), and its DFlash2 loader still refuses the Qwen4 drafter's
  shape (`src/core/dflash2.cpp:232`).
- **Prose across drafters is not a fair pair:** MTP and DFlash2 write different text after the first tokens (see
  step 4), so 230.2 against 194.8 says nothing by itself. It is worth a server check: see NEXT.md.
- **The size of a rebase:** this tree is on engine 0.1.49.1. Against upstream, 138 shared source files differ, 126
  exist only upstream and 25 only here. The RDNA3 fork (`nicejunjie/Strata-rdna3`) is 87 commits past the branch
  point: prompt planning, two-card work and crash fixes, little for Qwen4 decode.
- **Upstream switches this tree does not have:** `GR_Q32_G`, `GR_Q8_PFS` (hyper-connection read), `SMALL_UNR`,
  `DFLASH_WMMA` (DFlash2 attention on the matrix cores), `HIP_FAST_DEC`, and the prompt-path `PF_DM16`, `PF_P1A`,
  `PF_P1A_L2`. None was measured here.

Not in `results.jsonl`: these are CLI runs, not `xbench.py` server rows. Logs: `~/work/rdna3/bench/upstream/logs/`;
the runner is `~/work/rdna3/bench/upstream/uprun.sh`. Server stopped for the test and started again after.

## Qwen4: toward 500 tok/s, step 6: the MTP layer drafts the first token, 2026-12-06

One change, on by default for IQ4_XS: when DFlash2 is unsure of the first token it drafts, the MTP layer drafts that
token instead, and DFlash2 picks the rest of its block again to follow it. Server decode is **+2.5% on average**
(five same-session pairs, 33 of 40 cells faster, every cell faster on its five-pair mean). Drafts only: the verify
window still decides every token.

| server tok/s, mean of 5 pairs (5 repeats each) | step 5 | step 6 | change |
|---|---|---|---|
| greedy, English 4K / 32K | 221.6 / 217.0 | **224.2 / 223.7** | +1.1% / +3.1% |
| greedy, code 4K / 32K | 286.9 / 257.1 | **292.2 / 264.2** | +1.9% / +2.7% |
| temperature 1, English 4K / 32K | 208.5 / 208.1 | **212.7 / 216.8** | +2.0% / +4.2% |
| temperature 1, code 4K / 32K | 273.3 / 256.5 | **278.4 / 263.5** | +1.9% / +2.7% |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/step6-pairs-dark.png">
  <img src="img/step6-pairs-light.png" alt="Qwen4-35B-A3B IQ4_XS server decode, step 5 against step 6, greedy and temperature 1, four prompt cells, mean of five pairs">
</picture>

A single 5-repeat run moves by about 3% on its own (one cell ranged from -7.9% to +11.6% across pairs), so the claim
rests on the 40 paired cells: mean +2.53%, standard error 0.65. Greedy +2.3%, temperature 1 +2.8%, English +2.6%,
code +2.4%. Prompt speed is unchanged within noise (4K: 3,821-3,861 against 3,846-3,894 tok/s; 32K equal). Three
pairs were run by hand with `--no-record`; two are in `results.jsonl` (`step 6 (greedy)`, `step 6 (temp 1)` and their
`step 5, paired with step 6` partners).

**Why it works.** On the benchmark's 4K prompts the MTP layer's first draft is right more often than DFlash2's:

| first draft right | DFlash2 | MTP layer |
|---|---|---|
| greedy, English / code | 0.662 / 0.751 | 0.732 / 0.850 |
| temperature 1, English / code | 0.607 / 0.730 | 0.717 / 0.816 |

DFlash2 drafts a block of seven tokens in one pass, so it stays the drafter for tokens two and later. A window ends at
its first wrong draft, so the first token is the one that matters most.

**The rule** (`STRATA_DF_MTP1=1`, `src/program/generate.cpp`):

- DFlash2 drafts its block as before. If its first token comes with probability 0.7 or more (`STRATA_DF_MTP1_TH`),
  nothing else runs.
- Below 0.7 the MTP layer drafts one token (0.59 ms). If it differs from DFlash2's, DFlash2's selector walks its block
  again from that token (`Dflash2Drafter::reselect`, one small launch) so tokens two and later follow it.
- In the rounds the MTP layer does not draft, its K/V for the accepted cells is still written, so its next draft sees
  them. That pass does not wait: it runs behind the next verify window (`MtpDrafter::prefill_behind`, 0.016 ms of
  host time against 0.18 ms waited; same drafts, +0.7 to +0.9% in three of three CLI pairs).
  `STRATA_DF_MTP1_BEHIND=0` waits for it.
- Running the MTP layer in every round costs more than it returns (offline estimate -0.7% to +2.6%; the rule above
  +1.5% to +5.1% on the same logged rounds).

**CLI** (`rdna3/q4quick.sh`, 512 greedy tokens): switch off, the same tokens as step 5 (hash `34e4c977`, 327.8 code /
194.9 prose). Switch on: 318.2 code / 221.4 prose. The text differs after the first changed window (hash `548c750b`),
so this pair is not like for like; on this one code prompt the rule loses 3%, on the prose prompt it gains 14%. The
server pairs above are the measure.

**Checks.**

- Flash-Next identity (shared code changed: `mtp.cpp`, `dflash2.cpp`, `dflash2.cu`, `generate.cpp`):
  `tools/quant_quality.py run --config ../bench/fn-identity/fn.json`, 5 x 999 positions, byte-identical to `lut.tsv`
  (`bench/fn-identity/s6.tsv`).
- Output: nothing in the model path changed. A draft only chooses which tokens a window checks.
- A three-turn chat on the server: the third turn reused 680 tokens and decoded at 305 tok/s. Three streaming
  requests cut off mid-reply: the server kept answering.

**Tried in this step, not adopted.**

| idea | result |
|---|---|
| MTP drafts alone on the server again (NEXT.md item 7): `XARGS="--draft mtp --spec 3"`, 5 repeats, not recorded | greedy English 212.1 / 204.1, code 238.2 / 225.6; temperature 1 English 213.6 / 197.0, code 4K 231.9. DFlash2 still wins or ties everywhere, so no per-conversation choice of drafter |
| drafts picked with the sampler's own random draw at temperature 1 ("coupled" drafts), for DFlash2's selector | fixed windows of 6, six prompts: 2.59 tokens a round with plain picks, 2.36 with one shared uniform (-9%: it fails whenever the two lists order their top candidates differently). With per-token noise on both sides (`STRATA_SPEC_GUMBEL=1`): 2.72 against 2.72. No gain; the code was removed (patch: `~/work/rdna3/bench/step6/coupled-experiment.patch`) |
| the same for the MTP layer (`STRATA_SPEC_COUPLED=1`, already in the engine), windows of 3 | 2.12 plain against 2.08 coupled; with `STRATA_SPEC_GUMBEL=1` 2.15 against 2.14. No gain |
| `STRATA_DF2_FORK=1` (the drafter on two streams) | drafter 1.654 -> 1.690 ms a round |
| `STRATA_GU_SWIGLU=1` | no effect (the expert kernels in use bypass it) |
| `--mtp-q4 all` | the MTP step 0.59 -> 0.53 ms; too small to matter at one step in four rounds |

The sampler's draw was checked while testing the coupled drafts: 346 of 358 sampled rows are the pick that
`Philox(seed, position)` predicts from the row's own top probabilities (the rest fall past the top six).

Logs and traces: `~/work/rdna3/bench/step6/` (`pairs.out`, `record.out`, `sim.py`, the per-round traces).

## Qwen4: five ideas measured, none adopted, 2026-12-07

Nothing changed in what runs. The numbers are the step 6 ones. Each idea below was measured and dropped.

| idea | how it was measured | result |
|---|---|---|
| the MTP layer drafts the second token too | traces of both drafters on the six 4K prompts (`STRATA_DF_MTP1=2 STRATA_DF_MTP1_DEPTH=2`) | given a right first token, its second draft is right less often than DFlash2's: English 0.46 against 0.58, code 0.58 against 0.84 (greedy). Every rule simulated costs 0 to 5% |
| a wider window cut by the chain's confidence (`--spec 7 --draft-cap 7 --draft-conf 0.25`) | CLI, six prompts, greedy; then the server, five interleaved 5-repeat pairs, greedy and temperature 1, not recorded | CLI: code 286 -> 306, English 213 -> 212. Server: +0.1% on average, 19 of 36 cells faster. The same rule at window 6: -0.3% (2 pairs) |
| the planar Q8_0 copy the engine already has (`STRATA_Q8_PACKED=1`) | CLI, 2 pairs, and a kernel trace | same tokens; code 317.6 -> 316.3, prose 220.7 -> 220.7; +510 MiB of VRAM. Its kernel takes 19.5 us a call, this fork's two-row kernel 12.4 us |
| one 4-byte load in place of two 2-byte loads in the Q8_0 kernels | a build experiment, CLI, 3 pairs | same tokens; code 317.8 -> 318.4, prose 221.1 -> 221.3: inside the noise |
| a 4-bit DFlash2 drafter | the drafter's weights rounded to 4 bits, read by the 8-bit kernels, six prompts, greedy | tokens a round 2.47 -> 2.36 English, 3.64 -> 3.50 code (-4%); a 4-bit kernel could return at most about 3% |

Where a round ends with step 6 on (the same traces): on a wrong draft in 49-57% of rounds, on a window cut short in
16-41%, on a full window of 6 in 36% of greedy code rounds and 7% of English ones. English loses most at the second
draft (0.55 right, against 0.74 for the first).

Left in the code, both off by default: `--draft-conf` now also works on the server, and the trace option above.
Flash-Next identity: byte-identical (`bench/fn-identity/s7.tsv`). Logs: `~/work/rdna3/bench/step6/` (`win.out`,
`win2.out`), `~/work/rdna3/bench/q4draft/`.

## Qwen4: the perf GPU tune at 3,000 MHz, 2026-12-07

The launcher's `perf` mode (`./strata-rdna3.sh qwen4 perf`: 3,000 / 1,400 MHz, -50 mV, the same 294 W cap) against the
daily tune (2,300 MHz). Server decode is **+9.1% on average**, faster in 40 of 40 paired cells. The daily tune stays the
default; `perf` is the owner's choice.

| server tok/s, mean of 5 pairs (5 repeats each) | daily tune | perf tune | change |
|---|---|---|---|
| greedy, English 4K / 32K | 225.0 / 224.3 | **248.7 / 244.8** | +10.6% / +9.1% |
| greedy, code 4K / 32K | 293.0 / 267.7 | **322.8 / 294.5** | +10.1% / +10.0% |
| temperature 1, English 4K / 32K | 216.0 / 218.3 | **233.4 / 239.2** | +8.0% / +9.6% |
| temperature 1, code 4K / 32K | 286.8 / 253.6 | **304.1 / 276.2** | +6.0% / +8.9% |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/perf-pairs-dark.png">
  <img src="img/perf-pairs-light.png" alt="Qwen4-35B-A3B IQ4_XS server decode, daily tune against the perf tune at 3,000 MHz, greedy and temperature 1, four prompt cells, mean of five pairs">
</picture>

- Five interleaved pairs: each perf run is followed by a daily-tune run. Standard error of the 40 paired changes: 0.51.
  Two pairs were run with `--no-record`; three are in `results.jsonl` (`perf tune 3,000 MHz (greedy)` / `(temp 1)` and
  their `daily tune, paired with perf 3,000 MHz` partners).
- Prompt speed, three recorded pairs: 4K 3,801-4,115 -> 4,147-4,420 tok/s, 32K 4,920-5,070 -> 5,258-5,417 (about +7%).
- Stability: five perf runs of about 8 minutes each, every request returned its three codes, no amdgpu error in the
  kernel log. This is a short test. The earlier crash was at 3,200 MHz / -100 mV; this setting keeps -50 mV.
- The launcher notes coil whine at this clock. The CLI was not measured at this tune.

Logs: `~/work/rdna3/bench/step6/` (`perf.out`, `precord.out`, `prec-*.log`).

## Qwen4: the perf tune at 3,000 MHz crashed the card, 2026-12-07 evening

The 3,000 MHz perf tune is **not stable**. Do not use it as a daily setting.

- 17:28: the owner switched to `perf` (3,000 / 1,400 MHz, -50 mV, 294 W) from a terminal.
- 18:19, 51 minutes later: `amdgpu 0000:03:00.0: SMU: No response`, then `device lost from bus!`. The card dropped
  off PCIe and the machine had to be restarted. This is the same failure as the 3,200 MHz / -100 mV tune.
- After the restart the driver's scheduler did not recover (`MES failed to respond to msg=MISC (WAIT_REG_MEM)` from
  18:31, then `MES ring buffer is full`); the engine hung while starting, with the daily tune applied. A full
  power-off was needed.

The +9.1% of the section above is a real measurement, but its five 8-minute runs were too short to show this. The
daily tune (2,300 MHz) stays the only setting to rely on.

## The default GPU tune goes back to stock voltage and VRAM clock, 2026-12-07 night

After the crash above the card also failed on the old daily tune. The default is now core <= 2,300 MHz and a 294 W
cap, with nothing else changed from the card's stock settings.

| what happened | result |
|---|---|
| restart (warm), old daily tune (2,300 / 1,400 MHz, -50 mV, 294 W) | the driver was still hung from the crash (`MES ring buffer is full`); the engine never loaded |
| second restart, old daily tune | 26 s after the tune was applied, while the expert cache filled: `SMU: No response`, `ring sdma0 timeout`, `Ring sdma0 reset failed` |
| cold boot, `TUNE=0` (stock: clock limit 2,945 MHz, VRAM 1,250 MHz, 0 mV, 327 W) | clean. Three 1,200-token code replies at 373 / 371 / 365 tok/s (one short prompt, greedy), no driver errors |
| new default (2,300 / 1,250 MHz, 0 mV, 294 W) | clean. One recorded 5-repeat server run, below |

| server tok/s, one 5-repeat run | English 4K / 32K | code 4K / 32K | prompt, English 4K / 32K |
|---|---|---|---|
| new default, greedy | 217.9 / 217.6 | 278.4 / 244.6 | 3,891 / 5,029 |
| new default, temperature 1 | 202.5 / 202.7 | 264.0 / 229.0 | 4,004 / 4,938 |
| old daily tune, greedy (mean of five runs, step 6) | 224.2 / 223.7 | 292.2 / 264.2 | 3,959 / 5,036 |

About 3-8% slower than the old tune on this one run. Which of the two old settings failed (the -50 mV undervolt or
the 1,400 MHz VRAM clock) was not isolated. `perf` is now the card's stock clock limit (2,945 MHz) at the 294 W cap
and stock voltage; it has not been soaked. The old values are still available by hand (`MCLK=1400 VO=-50`).

Launcher: `strata-rdna3.sh` (snapshot in `rdna3/launcher/`). Rows in `results.jsonl`: `safe tune, stock voltage
(greedy)` / `(temp 1)`.

## Qwen4: GSQ-RCO IQ3_XXS tried and parked, 2026-12-08

ISTA-DASLab's GSQ-RCO IQ3_XXS quant (3.25 bits a weight, 14 GB on the card, 5 GiB less expert cache than UD-IQ4_XS)
runs on the QWEN4_35B engine after two changes: the converter stores its BF16 `attn_k` / `attn_v` as Q8_0
(`tools/qwen4_strata_gguf.py --kv-q8`), and the IQ2 / IQ3 formats are allowed as expert down rows. A new 8-lane down
kernel for those formats (`native_down_iq_s8_kernel`, same tokens as the generic one) took the short code test from 269
to 293 tok/s. On the server it is a draw with UD-IQ4_XS, so it was **not adopted**:

| server tok/s, mean of 2 same-session pairs | UD-IQ4_XS | GSQ-RCO IQ3_XXS | change |
|---|---|---|---|
| greedy, English 4K / 32K | 217.9 / 212.8 | 214.2 / 198.1 | -1.7% / -6.9% |
| greedy, code 4K / 32K | 269.5 / 257.2 | 279.4 / 264.4 | +3.7% / +2.8% |
| temperature 1, English 4K / 32K | 203.5 / 207.3 | 203.4 / 196.8 | -0.0% / -5.0% |
| temperature 1, code 4K / 32K | 273.4 / 240.6 | 265.8 / 253.4 | -2.8% / +5.4% |

Mean of the eight cells -0.6%; prompt reading 4-5% slower. Unrecorded runs (`--no-record`), no llama.cpp quality check
was run. Its gate/up kernels cost about 50 us a call against 38 for IQ4_XS. The code is on branch `main` only
(uncommitted there at the time of writing), not on this branch.

## The base moves to Strata-rdna3's q4_lite engine, 2026-12-08

Strata-rdna3 (`nicejunjie/Strata-rdna3`, the fork this repo started from) added its own Qwen4-35B-A3B support on
2026-12-07/08: geometry `q4_lite`, UD-Q4_K_M, a fused routed-expert kernel, its own packet dispatch, a faster prompt
path. This branch takes its `main` (5a2a4d30) as the base and carries this repo's setup, tools, log and tables on top.
Measured on this card at the default tune (2,300 / 1,250 MHz, 0 mV, 294 W), `rdna3/xbench.py`, 5 repeats:

| server tok/s | QWEN4_35B engine, UD-IQ4_XS, 131K window (same session, unrecorded) | q4_lite, UD-Q4_K_M, 64K window (recorded) |
|---|---|---|
| greedy, English 4K / 32K | 215.5 / 215.7 | 218.3 / 201.1 |
| greedy, code 4K / 32K | 264.1 / 251.8 | 253.8 / 282.6 |
| temperature 1, English 4K / 32K | 207.7 / 201.8 | 206.6 / 205.2 |
| temperature 1, code 4K / 32K | 271.4 / 249.0 | 248.8 / 227.2 |
| prompt reading, greedy English 4K / 32K | 3,753 / 4,824 | 5,977 / 6,472 |

- **Decode is level** (mean of the eight cells -1.6%, single runs, inside the noise of one run), on a larger quant
  (23.7 GB file against 20.5 GB).
- **Prompt reading is 59% / 34% faster** at 4K / 32K.
- **One greedy reply of 20 misses its hidden codes** in every run (English 32K, repeat 3). It is a refusal, not a
  reading error: the reply starts "I cannot provide the secret codes found in the records" and then writes the guide;
  repeat 2 of the same prompt returns all three. UD-IQ4_XS on the earlier engine returns 20 of 20.
- **The 64K window matters:** at `--max-context 131072` not every expert stays on the card and the short test drops
  from 324 to 252 tok/s (code) and 227 to 176 (prose).
- **Own-packet dispatch crashes on the system ROCm 7.2.4** (`hsa_memory_copy` of the argument span in
  `OwnDispatch::snap_args`). `STRATA_OWN_DISPATCH_NOSPAN=1` (this branch) copies each kernel's arguments separately:
  about +2.5% decode over `STRATA_OWN_DISPATCH=0` (two greedy runs each).
- **Settings:** `--spec 6 / 7`, `--draft-conf 0.25 / 0.45 / 0.55`, `GPU_MAX_HW_QUEUES=4 / 6` and the hipBLASLt tuning
  file all land within 2% of the default on the two short prompts (1,024 tokens). Nothing changed.
- Strata-rdna3's README reports 239.5 / 342.3 tok/s (English / code at 4K) on its maintainer's machine; that was not
  reproduced here. Its GPU tune is not stated.

- **Step 6 (the MTP layer drafts the first token) was ported and dropped on this base.** The port compiles (191
  lines, kept outside the repo as a patch), but it needs the MTP layer loaded beside DFlash2, and with UD-Q4_K_M
  that leaves room for 9,508 of the 10,240 experts: the short test falls from 285 to 197 tok/s (code) and 237 to 163
  (prose) before step 6 does anything. Its measured gain on the earlier engine was 2.5%.

Setup and start: `./strata-rdna3.sh q4km setup`, then `./strata-rdna3.sh q4km serve` (`rdna3/qwen4-q4km.sh`).
The recorded rows were measured with `rdna3/xbench.py` of branch `main`; this branch's copy now builds the same prompts
(checked by hash) after a one-line fix in `rdna3/bench.py`.

## Strata-rdna3 `main` of 2026-12-12 merged; the window now grows as needed, 2026-12-12

Strata-rdna3 added 49 commits after the 2026-12-08 base (5a2a4d30 -> bb078137). Merged into `main` with this repo's
README, setup and log kept. What they add for one card: `--kv-grow` (the K/V starts small and grows on demand, up to a
1M window), three exact speed-ups for very long contexts (a QSA prompt pre-filter, a four-lane QSA decode scorer, an
int8 copy of the indexer keys), their own fix for the own-dispatch crash (#31: each packet's kernel arguments are read
on their own, never the gap between argument pools), host-memory safety changes (`HSA_USERPTR_FOR_PAGED_MEM=0`,
`HSA_SVM_FOR_PAGED_MEM=0` set by the server), DFlash2 kept with `--batch` for a request that runs alone, and
`rdna3/doctor.py`. Conflicts: the `.github` bot files stay removed, README.md stays ours, `own_dispatch.hpp` takes
theirs (it replaces this repo's `STRATA_OWN_DISPATCH_NOSPAN` workaround for the same bug), `tools/qwen4_split_gguf.py`
stays ours (theirs is the same file without `--iq1s-as-iq1m`). The packs and tools did not change: the converted files
from 2026-12-08 are used as they are.

Measured on this card at the default tune (2,300 / 1,250 MHz, 0 mV, 294 W), `rdna3/xbench.py`, a fresh server for every
run, the two builds alternating (all runs: [upstream1212-pairs.json](upstream1212-pairs.json)):

| server decode tok/s | 12-08 build (main 8ddb4c9b) | 12-12 build | change |
|---|---|---|---|
| greedy, English 4K / 32K (3 runs each) | 218.8 / 204.8 | 220.8 / 205.7 | +0.9% / +0.5% |
| greedy, code 4K / 32K | 257.2 / 282.7 | 258.3 / 282.1 | +0.4% / -0.2% |
| temperature 1, English 4K / 32K (2 runs each) | 205.6 / 205.2 | 205.6 / 205.2 | 0.0% / 0.0% |
| temperature 1, code 4K / 32K | 246.4 / 226.8 | 247.2 / 228.8 | +0.3% / +0.9% |
| prompt reading, greedy English 4K / 32K | 5,980 / 6,475 | 5,996 / 6,468 | level |

- **Same speed, same answers.** Decode and prompt reading are level (mean +0.3%, inside the noise). The CLI writes the
  same tokens with both builds on the two q4quick prompts (hashes 5e1832ba code, 37d82bc6 prose, 512 tokens).
- **No local fix needed any more.** Their #31 fix runs own-packet dispatch on the system ROCm 7.2.4 without
  `STRATA_OWN_DISPATCH_NOSPAN` (5 CLI and 13 server runs of the new build, no crash, no GPU error in the kernel log). The setting is
  gone from the launcher.
- **The CLI's 512-token speed moves about 10% with the machine's state, on either build.** The first CLI pairs (before
  the server runs) gave 314.8 -> 349.3 tok/s (old -> new, twice), but after the server runs the new build gave 316.1
  and the rebuilt `main` 316.7 / 318.7 on the same prompt with the same tokens, slower in every part of the run
  (drafting 1.58 -> 1.71 ms a round, prompt reading too). Over 2,048 tokens the pair was 343.1 -> 352.4. So the CLI
  gap is not a property of the build; the server pairs above are the comparison.
- **`--kv-grow` costs nothing on short prompts.** With a 1M window, 4K / 32K decode is 219.7 / 205.0 English,
  257.5 / 282.4 code (2 runs), within 0.5% of the 64K window. All 10,240 experts stay on the card (`/metrics`:
  10,240 slots, 19,216 MiB).
- **Long prompts are much faster than the old fixed window.** 130,560-token prompt, 3 repeats: English 138.3 -> 186.7
  tok/s (+35%), code 184.0 -> 222.9 (+21%) against the 12-08 build at `--max-context 131072` (98.6% expert cache hits,
  not every expert fits). With the window up to 1M: 131,072 tokens 189.8 English / 232.5 code, prompt 5,958 / 5,945
  tok/s; 262,144 tokens 184.9 / 218.3, prompt 5,587 / 5,681 tok/s. Every hidden code was found at 128K and 256K
  (12 of 12) except one English 130,560-token prompt (repeat 1) that misses on both builds with different replies.
- **The new default is `--kv-grow` with a 256K window** (`rdna3/qwen4-q4km.sh`: CTX 262144, KVGROW 1). Strata-rdna3 runs
  one card to 1M but reports a host-memory fault (`Bad page state`) on a few one-card prompts over ~500K, still open;
  256K is the longest measured here. `CTX=1048576` goes further; `KVGROW=0 CTX=65536` is the old fixed window.
  Recorded (results.jsonl "Strata-rdna3 q4_lite 12-12", 2 runs each): greedy 218.8 / 204.9 English, 257.6 / 282.9
  code, prompt 5,991 / 6,453; temperature 1 203.7 / 202.2 English, 246.2 / 228.1 code.
- **Not checked:** the Flash-Next byte identity on `main` (Flash-Next runs from `main-pre-upstream`, which this merge
  does not touch), prompts over 256K, and a soak of hours.

Charts: `main1212.py` (img/main-decode, img/main-prompt, img/main-context). Runs and logs: `~/work/rdna3/bench/up1212-ab/`.

## The n-gram table back in RAM, Strata-rdna3 of 2026-12-16 merged, the code-fence fix, 2026-12-17

**Strata-rdna3 b69cf817** (35 commits after bb078137: UD-Q8_K_XL / UD-Q6_K_XL / Q8_0 support, two-card batching,
prompt set v2, the shared-expert gate/up as one launch per 8 rows, exact across window sizes) merged on branch
`upstream-1216`; only README.md conflicted (kept ours). Measured 2026-12-16 against main (fresh servers, alternating,
default tune): greedy English 219.1 / 205.2 -> 219.2 / 205.1, code 255.8 / 282.4 -> 256.3 / 286.5 (2 runs each);
temperature 1 level within one run's noise; CLI code 313.8 / 317.4 -> 323.1 / 327.1, prose level, the same tokens.
Same day, same binary: core 2,945 MHz (stock) instead of 2,300 gave +6% on the server and +8% on the CLI, the same
tokens, about 10 minutes, no GPU error. The default stays 2,300 MHz (the owner's choice, heat and coil whine).

**Where a round goes** (CLI, fixed windows `--spec T --draft-conf 0`, T = window rows, 512 greedy tokens): 9.22 ms
at 2 rows to 16.48 ms at ~7.8 rows; DFlash2 drafting a flat 1.68-1.70 ms; so ~5.0 ms of fixed verify + ~1.25 ms a
row, with a 1.7 ms step from 4 to 5 rows. On the server English gets ~2.4 tokens a round in ~11.5 ms, code ~3.9 in
~14 ms (`/metrics` per request), only ~0.5-1.4 ms slower than a CLI round of the same rows (longer context, the
adaptive cut). Full tables: `research_notes/Qwen4 400 toks on 7900 XTX/local_measurements.md` (outside the repo).

**Settings the move to q4_lite had left behind** (CLI on the 12-16 build, code + prose, two alternating rounds, every
run the same tokens, hashes 5e1832ba / 37d82bc6; all runs: [upstream1217-pairs.json](upstream1217-pairs.json)):

| CLI decode tok/s (code / prose) | round 1 | round 2 | vs the base | decision |
|---|---|---|---|---|
| base (the server's settings: the n-gram table read from the SSD) | 320.0 / 257.1 | 324.4 / 255.3 | - | - |
| **`--ple-io ram`** (the 11.5 GB n-gram table locked in RAM) | 339.3 / 267.2 | 341.2 / 267.0 | **+5-6% / +4-5%** | **adopted** |
| `STRATA_DF_PLE=1 STRATA_PLE_BATCH=1` (a window's PLE steps in one pass) | 323.4 / 257.9 | 320.6 / 258.8 | level | not adopted |
| `STRATA_DF2_HEAD_ROWS=131072` (draft head prefix 131K, default 200K) | 328.0 / 255.0 | 327.9 / 255.8 | +1-2.5% / level | not adopted (code only; prose falls back to the whole head) |
| 65K draft vocabulary (`data/mtp/draft_vocab_v1.bin`) | 326.3 / 243.8 | 326.6 / 243.3 | +1-2% / -5% | rejected: drafting 1.69 -> 1.30 ms, but prose tokens a round 2.96 -> 2.72 |

- **Why the table matters on q4_lite:** the verify window's host time (gathering the window's n-gram rows before
  layer 1) was 0.62-0.88 ms a round from the SSD and is 0.07-0.10 ms from RAM. The old engine had `--ple-io ram` in
  its config (+0.6..1.5% there, 2026-12-05); `docs/qwen4/strata-qwen4-best-1gpu.json` has no `--ple-io`, so the
  q4_lite server read the SSD every round. DFlash2's wider windows made the wait bigger.
- **Server**, fresh server per run, alternating, 5 repeats, 2 runs each side, old = main 5fb6e1e5 as served,
  new = `upstream-1216` + `--ple-io ram` + the fence fix:

| server tok/s, 4K / 32K | old | new | change |
|---|---|---|---|
| greedy, English | 219.3 / 204.7 | 227.1 / 211.6 | +3.6% / +3.4% |
| greedy, code | 256.5 / 282.8 | 263.6 / 290.5 | +2.7% / +2.7% |
| temperature 1, English | 203.3 / 202.5 | 212.9 / 212.5 | +4.7% / +4.9% |
| temperature 1, code | 246.5 / 227.4 | 256.1 / 235.9 | +3.9% / +3.7% |
| prompt reading, greedy English | 6,011 / 6,471 | 5,727 / 6,393 | -4.7% / -1.2% |

  Every run: no GPU error, the codes found as before (19/20 greedy: the one refusal; 20/20 at temperature 1).
  Recorded: results.jsonl "Strata-rdna3 q4_lite 12-17" (one run each mode; the other run agreed within 0.2 tok/s).
- **The code-fence fix** (from Niko1221/Strata a16119dac): `serve/frontend.py` took `</think>` written straight after
  a closing code fence ("```</think>```python ...") for a quoted tag, so the answer stayed in the reasoning and the
  reply was empty. Three backticks or more before the tag now end the thinking. The new test
  `serve/test_parser_think_end_fence.py` fails before and passes after; the whole server suite gives the same result
  with and without it (1 failure, already there before the change, 15 skipped).
- `rdna3/qwen4-q4km.sh`: `PLEIO` (default `ram`; `direct` frees the 11.5 GB), `XENV` (extra engine env), and
  `ROCR_VISIBLE_DEVICES=0` in the engine env (it came only from `~/.bashrc`, so a server started another way also
  saw the Ryzen's iGPU).
- **Not checked:** a soak of hours; prompts over 32K with the table in RAM; the Flash-Next byte identity (Flash-Next
  runs from `main-pre-upstream`).

Charts: `main1217.py` (img/main-decode, img/main-prompt, img/main1217-ab). Runs and logs:
`~/work/rdna3/bench/up1216-ab/` (12-16) and `~/work/rdna3/bench/fast1216/` (12-17).

## Short coding prompts (HumanEval): 469 tok/s, 2026-12-18

The 400-850 tok/s posts for Qwen4-35B-A3B (RTX 4090 / 5090, Seppia, SGLang) measure short HumanEval prompts, one
request at a time, the median of per-request decode speed; their authors give ~300 tok/s for ordinary questions on the
same cards. The same test here, `rdna3/heval_speed.py` (20 prompts: HumanEval/0, /8, ... /152, 94-309 tokens, "complete
this function", thinking off, max 512 tokens, the server's own per-request decode time), `main` 796c6506 at the
default tune (2,300 MHz, 294 W):

| HumanEval, 20 short prompts | median tok/s | pooled | range | tokens a round | drafts accepted |
|---|---|---|---|---|---|
| greedy, thinking off | **469.3** | 462.5 | 409-503 | 7.06 | 0.91 |
| temperature 1, thinking off | **459.1** | 422.7 | 287-497 | 6.79 | 0.89 |
| greedy, thinking on (effort low, 10 prompts, max 2,048 tokens) | 417.8 | 356.3 | 334-482 | 5.78 | 0.84 |

- The answers are the functions asked for (checked by hand on two), and a client-side stopwatch over a streamed reply
  agrees with the server's figure (512 vs 506, 472 vs 468 tok/s); with the prompt and the first token included,
  336-360 tok/s.
- Why so much faster than the 4K benchmark (227 English, 264 code): the reply repeats the prompt's signature and
  docstring, so DFlash2's drafts are nearly all right (7 tokens a round of 8 instead of 2.4 for English).
- Not a quality run: no generated code was executed (`tools/humaneval.py` is the pass@1 check).

Chart: `heval1218.py` (img/heval). Data: `~/work/rdna3/data/humaneval/HumanEval.jsonl.gz` (github.com/openai/human-eval).

## The agent drafter (dari-ai) is the default, 2026-12-18

Three community DFlash2 drafters for Qwen4-35B-A3B against RadixArk's (stock), on `main` f3afcd13 at the default tune
(2,300 MHz, 294 W), `--spec 8 --draft-conf 0.35`, one fresh server per drafter. All four keep RadixArk's architecture and
tensor names, so `tools/dflash2_pack.py` packs them unchanged (539 MB each):
- dari-ai/Qwen4-35B-A3B-DFlash2-Agent, 3c4b6387, Apache-2.0: fine-tuned on 24.7M tokens of the target's own agent loops,
  tool calls, code, edits and chat.
- omkardamame/Qwen4-35B-A3B-DFlash2-v1, licence "other" (no terms given): a merge of dari-ai and three others, distilled
  on coding-agent transcripts.
- omkardamame/Qwen4-35B-A3B-DFlash2-v3, 4c7e1c7a, Apache-2.0 (2026-12-17): 25.2M tokens, trained for Basalt's NVFP4 path.

New tests, all against the running server (median of per-request decode, the server's own `/metrics`):
- Tool-call turns: `toolsess.py` turns the owner's coding-tool transcripts into OpenAI requests with the tools list,
  the assistant's tool calls and the tool results (~8K-token prompts), each cut where the model makes its next call;
  `sess_speed.py` replays them at temperature 1. 65 of 89 (thinking off) and 40 of 45 (thinking on) made a tool call.
- Chat sessions: the 50 held-out requests of `data/sessions/sess6-test.jsonl`, temperature 1.
- HumanEval: `rdna3/heval_speed.py`, greedy. And xbench, 5 repeats, greedy and temperature 1.
The transcripts stay on the machine; the scripts are in `~/work/rdna3/bench/fast1216/`.

| Test (tok/s) | stock | dari-ai | omkardamame v1 | omkardamame v3 |
|---|---|---|---|---|
| Tool-call turns, thinking on (45) | 237.2 | **259.2** (+9.3%) | 263.9 (+11.3%) | 257.7 (+8.6%) |
| Tool-call turns, thinking off (89) | 236.7 | **249.3** (+5.3%) | 256.5 (+8.4%) | 247.7 (+4.6%) |
| Chat sessions, temp 1 (50) | 206.2 | **214.7** (+4.1%) | 217.4 (+5.5%) | 213.5 (+3.6%) |
| HumanEval, greedy (20) | 468.9 | 472.2 | 472.4 | 474.6 |
| English 4K / 32K, temp 1 | 212.8 / 212.4 | **218.8 / 216.7** | 214.1 / 208.4 | 209.2 / 201.6 |
| code 4K / 32K, temp 1 | 256.3 / 235.9 | **266.3** / 234.7 | 261.6 / 236.6 | 247.6 / 224.8 |
| English 4K / 32K, greedy | 227.2 / 209.9 | 228.4 / 212.4 | 222.7 / 214.2 | 225.3 / 208.1 |
| code 4K / 32K, greedy | 263.6 / 290.9 | 261.8 / 284.9 | 252.6 / 278.2 | 244.9 / 265.5 |

- Repeatable: the chat sessions, HumanEval and the 3-repeat xbench were run twice, alternating; every pair agreed
  within 1 tok/s (the requests carry a fixed seed).
- The same answers: on the command line (q4quick code + prose, 512 greedy tokens) every drafter at every cut-off gave
  the same token hashes (5e1832ba / 37d82bc6). The drafter only proposes; the model decides.
- `--draft-conf` per drafter (command line, code / prose tok/s):

  | cut-off | stock | dari-ai | v3 |
  |---|---|---|---|
  | 0.25 | 331.7 / 263.0 | 348.9 / 264.6 | 336.4 / 242.4 |
  | **0.35** | 341.6 / 266.8 | **356.5 / 266.8** | 344.1 / 252.7 |
  | 0.45 | 337.0 / 263.8 | 349.9 / 266.7 | 347.3 / 259.7 |
  | 0.55 | 335.4 / 259.0 | 349.1 / 255.2 | 347.6 / 260.0 |

  0.35 stays. v3 is more confident (lower acceptance, 0.47-0.56 against 0.60-0.70), so it wants 0.45-0.55, and still
  trails dari-ai there.
- Why the gains are smaller than the drafters' own figures (dari-ai: tool calls 3.20 -> 5.25 tokens a round): here
  2.81 -> 3.14. The replayed history is another model's tool calls, the replies also hold prose, and a round on this card
  costs ~5 ms plus ~1.25 ms per row, so extra drafts pay less than on a faster verifier.

Adopted: dari-ai is the default (`DRAFT=agent`; `DRAFT=stock` brings RadixArk's back), `setup` downloads it pinned to
3c4b6387. omkardamame v1 is a little faster on tool calls but slower on greedy code and has no licence terms; v3 is
slower at this cut-off. Recorded run of the new default (results.jsonl "Strata-rdna3 q4_lite 12-18 agent drafter"):

| | English 4K / 32K | code 4K / 32K | prompt 4K / 32K |
|---|---|---|---|
| greedy | 227.7 / 212.4 | 261.1 / 284.5 | 5,738 / 6,389 |
| temperature 1 | 218.9 / 216.4 | 265.7 / 235.4 | 5,841 / 6,473 |

HumanEval with it: 472.2 greedy, 452.8 at temperature 1 (stock 459.1). No GPU errors in any run.
Charts: `drafters1218.py` (img/drafters), `main1218.py` (the README's img/main-decode and img/main-prompt).
Data: `drafters1218.json`.

## Where a round's time goes, 2026-12-18 (profiling; nothing adopted)

Command line, prose, the agent drafter, full windows (`--draft-conf 0`), 288 minus 32 new tokens:

| rows checked a round | 4 | 5 | 8 |
|---|---|---|---|
| a round, real (no profiler) | 10.61 ms | 11.90 ms | 14.97 ms |
| drafting (`STRATA_DF2_TIMING=1`, GPU) | 1.66 ms | 1.66 ms | 1.67 ms |
| host work (verify window line) | 0.07 ms | 0.09 ms | 0.13 ms |

- The fifth row costs 1.3 ms, the rows after it ~1.0 ms each. The grouped kernel with 4 entries a pass (`GRP_NC`) is
  the IQ4_XS path's; this model's experts run on `q4f_kernel`, `rdna_gr_fused2`, `q4f_wave_exact_pair_kernel` and
  `q4_route_shared_kernel`, which switch to their 5- and 8-row forms at 5 rows.
- rocprofv3's kernel trace (own dispatch off) cannot apportion a round: it shows the kernels busy 2.5-3.5 ms of a
  10.6 ms round at 4 rows, but its expert-kernel times are shorter than reading their weights allows, and
  `AMD_SERIALIZE_KERNEL=3` does not reach graph launches. The driver's counter (`gpu_busy_percent`, every 50 ms over a
  4,096-token reply) says the GPU is busy 80% of decode (100% in 73% of the samples), at the 2,300 MHz cap (2,323 median)
  and 183 W mean / 224 W median, under the 294 W cap. So a round is mostly kernel time, limited by the core clock; the
  idle ~20% is the per-round hand-off between drafter and verifier.
- The engine's opt-in switches, q4quick code / prose, 512 greedy tokens (baseline 354.9 / 267.6 at the start, 354.5 /
  267.6 at the end; every run the same hashes):

  | switch | code | prose |
  |---|---|---|
  | `STRATA_MEGAKERNEL=1`, `STRATA_Q4_MK=1`, `STRATA_FUSE_WAIT=1`, `STRATA_ONE_TOKEN_COMMIT=1`, `STRATA_DOORBELL_STORE=1`, `STRATA_COMBINE_CPU=0` | level | level |
  | `STRATA_VERIFY_ASYNC_LAUNCH=1` | -1% | -2% |
  | `STRATA_LFUSE=1` | -3% | -5% |
  | `STRATA_SIDE_MIXER=1` or `2` | -9% | -13% |

  The defaults are the best of what the engine has; a faster round needs new kernels.
- A long reply is faster than the 256-token benchmark: 4,096 tokens of prose at 290 tok/s (3.23 tokens a round).

Scripts: `~/work/rdna3/bench/fast1216/` (`prof.sh`, `profsum.py`, `wall.sh`, `sw-ab.sh`, `busy.sh`).

## Strata-rdna3 of 2026-12-21 merged; Qwen4 is the main model, Flash-Next files off this PC, 2026-12-22

Strata-rdna3 `main` 73d90312 (90 commits since b69cf817) merged: on a side branch first (`upstream-1222`, merge commit
0491292d), then fast-forwarded onto `main`. Only README.md conflicted (kept ours); none of the removed folders came back.
Most of the 90 commits are for two cards or `--batch`. The one-card ones:

- **8-column GEMVs at unroll 1** (9c0811ee): the compiler had dropped the unroll-2 loop in the 8-column Q6_K / K-quant
  kernels, 2.5x slower. It matters on every 8-row verify round (the Q6_K output head: 1,975 -> 813 µs a round).
- **Virtual slots for experts the cache never held** (352ec7f2): on one XTX with ~20 MB less free VRAM the cache held
  10,236 of 10,240 experts and every round took the slow path (their code 4K: 294 -> 326 tok/s). Not our case: both
  builds hold 10,240 of 10,240 here, at the server's 256K window with `--kv-grow` (CLI start lines).
- **#35 fixed** (cdd3b97a): the crash in `conversation_kv_save` after a conversation past 65,536 cells. It was an open
  risk at our 256K default.
- **The expert arena is locked in RAM as it faults in** (8833a8fd): the kernel no longer moves it, which stalled every
  queue for 0.4-1.4 s at random. It needs a locked-memory limit; `ulimit -l` is unlimited on this PC.
- **Frozen draft-policy costs in the server** (2975cbd5): the window rule uses a fixed cost shape instead of measured
  round times, so the same request gives the same reply.
- DFlash2 draft head prefix 131,072 rows by default (8565bdd2). Measured on 2026-12-17 here as code-only; it comes as
  part of the merge.

A/B, one RX 7900 XTX at 2,300 MHz / 294 W, UD-Q4_K_M, agent drafter, `--kv-grow` 256K (`~/work/rdna3/bench/up1222-ab/`:
`run.sh`, `ab.sh`, `cli.sh`, `summary.txt`):

| CLI, 512 tokens, fixed `--spec 8 --draft-conf 0.35` | main before | merged | |
|---|---|---|---|
| code | 319.5 / 323.3 | 346.2 / 346.0 | +7.6%, same tokens (5e1832ba) |
| prose | 257.6 / 257.0 | 267.7 / 268.0 | +4.0%, same tokens (37d82bc6) |

| server tok/s, 3 fresh-server runs each, alternating | English 4K | English 32K | code 4K | code 32K |
|---|---|---|---|---|
| greedy, before | 227.9 | 212.7 | 261.6 | 284.9 |
| **greedy, merged** | **228.8** (+0.4%) | **213.7** (+0.5%) | **263.0** (+0.5%) | **286.6** (+0.6%) |
| temp 1, before | 219.1 | 216.6 | 266.0 | 235.7 |
| **temp 1, merged** | **220.4** (+0.6%) | **217.2** (+0.3%) | **268.0** (+0.8%) | **237.0** (+0.6%) |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/merge1222-dark.png">
  <img src="img/merge1222-light.png" alt="Qwen4-35B-A3B server decode before and after the Strata-rdna3 12-21 merge, greedy and temperature 1">
</picture>

- **Every one of the 24 server pairs was faster, but only by 0.3-0.8%.** Prompt reading is level. No GPU errors.
- **Why the server gains less than the CLI:** the 8-column fix pays only on 8-row rounds. The CLI's short prompts
  accept long drafts, so they run many of those. The server's window rule picks shorter rounds on these prompts.
- The server suite: 1 failure, 15 skipped (1,161 tests), the same as before the merge
  (`test_reasoning_loop_recovery ... frozen_cohort_sampler`, which fails on the 12-17 tree too).
- Main's rebuilt binary gives the same CLI tokens (5e1832ba, 346 tok/s).

**Qwen4 is the main model; Flash-Next is kept as an option.** Qwen3.8-Flash-Next was this project's first model
(2026-11-20). Qwen4-35B-A3B has been the daily model since 2026-12-05, and it writes 1.7-1.9x faster here. Now:

- The launcher's plain `setup`, `serve` and `perf` start Qwen4 (the same as `qwen4 ...`). Flash-Next is
  `./strata-rdna3.sh flashnext install|serve|...` on the earlier engine; `SETUP=...` still wins. Launcher backup:
  `~/work/rdna3/bench/strata-rdna3.sh.pre-qwen-default-20261222`.
- Flash-Next files removed from this PC (248 GB): the IQ3_S GGUF (78 GB), its pack (49 GB), and its MTP training dumps
  and extracted tensors in `data/mtp/` (121 GB). Kept: its trained draft heads `data/mtp/rt` and `rt-ft` (2.2 GB; they
  were trained here and can't be downloaded). `flashnext install` downloads the model again (~82 GB) and builds the pack.
- The Flash-Next code in `main` stays (it comes from Strata-rdna3; removing it would conflict on every merge).
- README, AGENTS.md and the launcher's README say so. README numbers are now this A/B's merged rows.

Charts: `main1222.py` (img/main-decode, img/main-prompt, img/merge1222). Rows: results.jsonl "Strata-rdna3 q4_lite
12-22 (73d90312 merged)" and "... 12-18 main, A/B baseline of 12-22".
