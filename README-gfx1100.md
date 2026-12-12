# Brilliance for RDNA3 (gfx1100) on Windows

**Language:** English · [简体中文](README-gfx1100.zh-CN.md)

A fork of [adamczhang/Brilliance](https://github.com/adamczhang/Brilliance) — the
Windows-native port of [Radiance](https://codeberg.org/StillDeadcode/radiance) 2.8.0 —
that builds and serves on an **AMD RX 7900 XTX (gfx1100)** instead of RDNA4 only.

Upstream ships `gfx1201` (RDNA4). This fork carries the seven changes needed to build
and run on RDNA3, and records what a single 24 GB card could actually do with them.

## Measured on this machine

RX 7900 XTX 24 GB (gfx1100), Ryzen 7 8845H, 27.8 GB RAM, Windows 11 26H2, ROCm 10.2.0,
MSVC 14.50.35717.

| | |
|---|---|
| Model | `davetha/Qwen4-35B-A3B-Uncensored-Radiance-IQ4R-V4`, 42,733,756,416 B |
| Context | **409,600 tokens** |
| Load | **13.4 s** (51.9 s before the host-SIMD relayout kernels) |
| VRAM | 21.95 GiB |
| Pinned host memory | 6.88 GiB (1.94 GiB of it checkpoint slots) |
| Prefill @63.6K prompt | **4,503–4,590 tok/s** (TTFT 13.9–15.1 s) |
| Decode @63.6K prompt | **150.2 tok/s** |
| Draft acceptance | 87% |
| Repeated-prompt TTFT | **0.31 s** (cache_n 67,584) |

Cold cache, `temperature 0`, one sequence. Prefill at other sizes: 5,956 tok/s @951,
6,666 @3,801, 5,883 @5,553, 5,423 @30,826. (The decode row predates `draft-hybrid` and
`checkpoint-dtype: f16`; with the 2026-12-11 config, 16K decode ran 176.9 on code and
222.3 on prose — see "Config A/Bs adopted".)

Prefix caching is the largest single win for interactive use: the same 65K prompt sent
twice gives TTFT 15.09 s and then 0.31 s, 48x. That comes from `checkpoint-slots: 32`,
not from the DRAM tier — see the note on `prefix-cache-mib` below.

For comparison, the same card on Linux with a 320K context measures 6,343 tok/s prefill
and 167 tok/s decode. This build is at 74% / 91% of that; the gap is the PLE table
reading from disk, more frequent KV paging, and `PAL_DISABLE_SDMA=1` on Windows.

## The changes

### The one that mattered

`libr3d/r3d_rows.cpp` — `rad_plugin_open()` read `/sys/class/kfd/kfd/topology/nodes` to
decide whether a gfx11 card exists. Windows has no KFD topology, so `opendir()` failed and
the library declined **every** machine. No architecture plugin could then claim
`qwen4exp`, and startup stopped with:

```
E no architecture plugin claims 'qwen4exp'
```

It now returns `RAD_OK` on Windows and leaves the decision to the loader's
`target_covers`, which already checks each library's code objects against the cards HIP
enumerated — so a gfx12-only machine still never loads this library.

### The load-time relayout kernels libr3d was missing

Loading the 40 GB container took 51.9 s, and almost all of it was the load-time weight
relayout running scalar. `kernelcommon/rad_iqr_layout.h` switches on
`RAD_IQR_USE_HSIMD_PAR`: libr4d defines it as 1, libr3d as 0. So RDNA3 relaid weights
out at ~0.3 GB/s while the same code vectorised does ~1.6 GB/s — not a capacity or link
limit, just kernels upstream never ported to RDNA3.

The fix is libr4d's `r4d_hsimd.{h,cpp}`, `r4d_hsimd_kernels.cpp` and `r4d_par.h` copied
into libr3d as `r3dh_*`, the switch turned on, and `rad_simd_level_objects` wired into
`libr3d/CMakeLists.txt` so the kernel file compiles once per CPU level as it already did
for libr4d. Nothing about the algorithm changes: every level is exact and agrees with the
scalar one bit for bit, which `tests/relayout_iqr_test.cpp` and
`tests/relayout_parity_test.cpp` check by forcing each level.

**51.9 s → 13.4 s**, VRAM unchanged, and 17*23 still answers 391, so the stored bytes
match the scalar path. Of the remaining 13.4 s about 11 s is the ngram table's disk read.

Two things from the same report were *not* ported, deliberately: the worker cap in
`core/engine_load.cpp` (`min(16u, hw - 2)` → `min(34u, hw - 2)`), which on a 16-thread
CPU yields 14 either way and only matters above 18 threads; and the SDMA lane change for
`PinRing::send`, which that report records as no gain.

One build note: `libr3d.dll` is held open while a server runs, so a rebuild fails at the
link step with `failed to write output ... permission denied` until the engine is stopped.

### Portability for MSVC 14.50

The pinned toolset is 14.51; 14.50.35717 was what this machine had.

| File | Change |
|---|---|
| `libavx/avx_common.h` | The avx kernels use `std::max`, `std::min`, `std::fill_n`. 14.50's headers do not pull `<algorithm>` in transitively, so nine sources failed to compile. Declared once in the shared header. |
| `libr3d/CMakeLists.txt` | `r3d_selftest.cpp` uses POSIX `sigaction`, `sincosf`, `dlfcn.h`. It is a developer tool, not part of the plugin, so it is skipped on Windows. `libr3d.dll` builds without it. |
| `libr3d/r3d_selftest.cpp` | `sincosf` is a GNU extension MSVC's CRT lacks; two calls give the same values. |
| `tests/CMakeLists.txt` | `deepseek41_hip_test` depended on `libr4d` unconditionally, but a gfx1100 build has no `libr4d` (every other `libr4d` dependency in that file is guarded by `if(TARGET libr4d)`). CMake's generate step failed. |
| `win/setup.ps1` | GPU target `gfx1201` → `gfx1100`, and the gfx1100 ROCm device wheel's SHA-256. |

## Runtime requirements on this card

These are configuration, not code — but none of them are obvious, and each one stops
startup outright if missed.

**`HIP_VISIBLE_DEVICES=0` is required.** HIP sees the 780M iGPU beside the discrete card,
and Windows divides its pinned-memory budget across every device it sees:

```
this process may pin 4.58 GiB: the 13.15 GiB shared-memory budget / 2 device(s) - 2.00 GiB
```

With both visible, a 300K context will not start — the KV host mirror alone wants 3.25 GiB
(`kv-host-tokens` must cover `max-model-len` + `max-num-batched-tokens`, so it cannot be
shrunk to fit). Hiding the iGPU raises the ceiling to **6.88 GiB**, and 400K loads. The
desktop keeps running on the 780M: the variable only changes what HIP enumerates, not WDDM.

**`ngram-warm: false`.** The PLE n-gram table is 19.07 GiB. Reading it into the OS file
cache at load exhausts a 27.8 GB machine and startup stops with `memory-low`.

**`draft-depth: adaptive` after `num-speculative-tokens: 7`.** The number is a ceiling, not a
fixed depth: the engine picks fewer per sequence from its measured acceptance and the step's
measured cost. That matters because the best depth depends on what is being written. The
engine's own design note says so plainly (`core/sched/draft.h`): *"the best depth depends on
the text (deep on code and JSON, shallow on prose)"*. A fixed value can only suit one half.

**`draft-suffix: on`, and `draft-window: fixed` because of it.** Two settings named "adaptive"
live here and only one of them is refused: `draft-window` sizes the verify window the kernels
declare, which suffix must hold fixed (it turns `n_spec` into `max(n_spec, suffix_max)`), while
`draft-depth` decides how many drafts a step proposes and stays adaptive. Read as one knob the
combination looks forbidden; the engine rejects only `draft-window: adaptive`.

`draft-suffix` is a host-built step: when the sequence's last 6 tokens recur earlier in its own
prompt-plus-output, the earlier continuation is verified instead of the head's guess. The engine
calls it lossless, and the gates here agree.

Measured on this card with real files, 16K prompt, 256 generated, one warm-up then the
median of three:

| sample | fixed(3) | adaptive | gain |
|---|---:|---:|---:|
| technical doc (858K chars) | 183.6 | **188.5** | +2.7% |
| C++ source (265K chars) | 146.9 | **159.6** | +8.6% |
| mean | 165.2 | **174.0** | **+5.3%** |

The code sample gains most, which is the case adaptive exists for.

That table predates `draft-suffix`; it compares the two depths with suffix off. With
`draft-suffix: on` beside `draft-depth: adaptive` (five runs, median, this machine's long-document
corpus), decode against the earlier `draft-window: adaptive` production setting:

| context | before | **after** | gain |
|---|---:|---:|---:|
| 64K | 239.1 | **330.8** | **+38%** |
| 128K | 300.0 | **314.7** | +5% |
| 250K | 241 | **295.2** | +22% |
| 370K | 203 | **260.0** | **+28%** |
| 370K TTFT | 81.9 s | **74.7 s** | −8.8% |

Prefill is unchanged at every tier, `golden` is 393/393/393 and NIAH is 27/27. The suffix step pays
where the text repeats itself, which prose and code both do; the verify window being fixed costs
nothing because `draft-depth` still adapts.

`/stats` shows it actually moving rather than just claiming to: `draft_ceiling` fell from
3 to 2 across those runs, and `draft_positions` reports per-position acceptance of
95.2 / 72.1 / 69.9% on real text against 99.1 / 80.4 / 74.0% on repetitive synthetic
text. Lower acceptance makes it draft shallower instead of spending drafts that will be
rejected.

Speculation itself is worth a lot here: off is 115.7 tok/s against 177.8 at a fixed
depth 1, a 54% gain. Prefill is unaffected (5,653–5,745 tok/s at every depth), because
speculation only touches decode.

A note on tool calls, since it is widely repeated: lcz.me/topic/3716 reported that depth 2
produced vocabulary-fragment garbage on tool-call payloads on 2.6.0 (6/10 broken) and
recommended depth 1. **That does not reproduce here on 2.8.0** — depth 3 with two tools,
one of them taking an array parameter, returned `tool_calls` 10/10, and 5/5 again under
adaptive. It may have been fixed in 2.7/2.8, or the failing case may be different. If it ever
appears here, turn `draft-suffix` off and drop the depth to 1 to isolate the cause -- the
window is already fixed, so that is no longer the lever.

**`kv-cache-dtype: i8`.** bf16 caps the context near 125K on a 24 GB card, and i4r/i6r
constrain `block_size=4` while Qwen4 uses `RAD_KV_BLOCK=16`.

**`PAL_DISABLE_SDMA=1` (the default) is fine.** It is set by Brilliance to dodge
[rocm-systems#12571](https://github.com/ROCm/rocm-systems/issues/12571), an RDNA4
copy-ordering race. A/B'd on this card: prefill 5,124 → 5,145 tok/s, decode 160.8 → 160.3
— both inside the noise. `BRILLIANCE_SDMA=1` turns it off if you want to re-measure.

### Windows memory accounting, and the idle-parking trap

Serving this model on Windows costs far more *commit* than the server's own process
shows, and an idle period costs more *RAM* than that. Both were measured, both are
driver-side, and both can strand an unprepared machine:

| state (service up) | Available RAM | system commit charge |
|---|---:|---:|
| right after load | 7.7 GB | 48.7 GB |
| after ~1.5 h idle | **0.8 GB** | 49.2 GB |
| service stopped | 14.8 GB | 18.9 GB |

- **Commit.** Stopping the server releases ~30 GB of commit that never appeared in
  any process's private bytes (radiance's own private total is ~7 GB). Each GB of VRAM
  allocated through WDDM carries a host-side, page-file-backed shadow — unavoidable
  on Windows, and especially on an eGPU where BAR remapping is limited. With 22 GB
  of VRAM in use that is ~22 GB of commit on top of the pinned KV mirror, hence
  ~49 GB against a 51.8 GB ceiling (27.8 GB RAM + 24 GB pagefile). **If the pagefile
  is smaller than the VRAM the model needs, the service will not even start.**
- **Parking.** Driver 32.0.23033.1002 copies idle VRAM contents into host RAM
  ([TheRock#7221](https://github.com/ROCm/rocm-systems/issues/7221), fixed in
  32.0.32015.2008 / Adrenalin 26.9.2). That is what turned 7.7 GB available into
  0.8 GB: ~7 GB of real RAM holding a backup of an idle card, pagefile barely used
  because the pages are resident and pinned in the working set. Two mitigations:
  update the driver, or keep the card busy — a scheduled 1-token completion every few
  minutes holds Available steady (see `radiance-keepalive.ps1` below).
- **Benchmark discipline this implies:** measure back-to-back after a fresh load, and
  warm the card before every timed run. A sweep that pauses an hour mid-way measures
  the park, not the engine.

`radiance-keepalive.ps1` in this folder is that mitigation: it pings the server with a
1-token completion every 5 minutes via a plain user scheduled task (no admin needed),
no-ops when the server is down, and appends its ping history to `keepalive.log`.

### The whole stack, one session, one protocol (end-to-end reference)

i4r KV + xp shim + draft-hybrid + f16 snapshots. Same corpus builder as the i8-serial
curve above, fresh nonces, every run `cache_n = 0`, 1 warm + median of 3, 256 tokens
with `ignore_eos` (2026-12-11 20:08):

| prompt tok | TTFT | prefill tok/s | decode tok/s |
|---:|---:|---:|---:|
| 14,883 | 2.5 s | 6,066 | 215.4 |
| 62,099 | 10.6 s | 5,842 | **214.8** |
| 125,121 | 22.6 s | 5,532 | 191.6 |
| 250,040 | 50.3 s | 4,969 | 178.5 |
| 369,776 | 87.4 s | 4,233 | 189.7 |
| 385,269 | 93.0 s | 4,142 | 124.2 |

(Re-measured after the graph-replay experiments, with every graph gate off. A fresh-engine
single run of 370K reads 79.3 s; the same tier inside this ladder reads 87.4 s. That 8 s gap is
the "engine history changes the number" effect documented in the i4r investigation -- sixteen
requests have shaped the KV pool by the time the ladder reaches 370K -- and it is why only
ladder-to-ladder comparisons are valid here.)

Against the afternoon's serial-i8 baseline on the same material: 250K 92.0 s → 50.1
(**−46%**), 370K 169.6 → 86.3, 385K 181.5 → 92.0 (**−49%** each); prefill decay from
16K to 385K shrank from −56% to −32%. The 400K target landing at 385K actual is
corpus-density estimation drift, reported as measured. Decode sits lower at the last
two sizes because the adaptive window dropped its ceiling to 2 on this mixed-content
tail (acceptance 91/86/94) — the feature working, not a regression.

**Why the compute graph sags mid-prefill** (observed live: Task-Manager Compute 0
climbs to 90%+, then decays almost linearly to ~40% across one long prompt): the
per-layer staging copy grows with context while per-layer compute does not, so the
depth-1 pipe's wait becomes the period. The obvious lane fix — `BRILLIANCE_SDMA=1` —
was A/B'd and **re-opened, not settled**: TTFT −3% (47.1 s) with golden divergence
observed, but that test ran under i4r, whose kernels are now known to be
run-to-run nondeterministic — the divergence may have been dtype noise, not the
12571-class hazard (an independent probe on the same stack found nothing). Verdict
awaits an i8 re-test. `PAL_DISABLE_SDMA=1` stays meanwhile. The real cure for the sag is the phase-2 volume kill (residency-map /
resolve-on-selection), which makes the copy term vanish at the tail instead of
scheduling it better.

## Building

```powershell
cd <this repo>
powershell -ExecutionPolicy Bypass -File .\win\setup.ps1
powershell -ExecutionPolicy Bypass -File .\win\build.ps1 -Flavor hip
```

`setup.ps1` fetches the pinned toolchain (Python, CMake, Ninja, ROCm 10.2.0 with the
gfx1100 device wheel, FFmpeg) into `.toolchain/`. Behind a proxy, export `https_proxy`
first — the script shells out to `curl`, which does honour it.

The `-Flavor hip` build produces `build-win\hip\radiance_home\kernels\libr3d.dll`
(38.67 MB) and `architectures\qwen4exp_fp8.dll`. Both are required to serve this model.
A `-Flavor host` build (`RAD_WITH_HIP=OFF`) is useful for catching compile errors without
a card, but cannot load a model.

## Serving

The three `.bat` files and the YAML this build was measured with are in
[`deploy/windows-launchers/`](deploy/windows-launchers/) — start, stop, status, and the
config with the measurements behind every setting. They carry the author's absolute paths
and need five lines changed before they run elsewhere; that README lists them.

The essential config, for reference:

```yaml
server:
  host: 127.0.0.1
  port: 8099
  radiance-home: <repo>/build-win/hip/radiance_home
memory:
  gpu-headroom-mib: 512
  host-headroom-mib: 2048
models:
  qwen4-unc:
    model: <path>/qwen4-35b-a3b-uncensored-iq4r-v4.rad
    kv-cache-dtype: i8
    max-model-len: 409600
    kv-host-tokens: 411648      # >= max-model-len + max-num-batched-tokens
    kv-resident: 65536
    num-speculative-tokens: 7
    draft-window: fixed
    draft-depth: adaptive
    draft-suffix: on
    ngram-placement: disk=<path>/ngram
    ngram-warm: false
    embedding-placement: vram
    vision-tower-placement: vram
    max-num-seqs: 1
    checkpoint-slots: 32
```

```powershell
$env:HIP_VISIBLE_DEVICES = '0'
.\build-win\hip\bin\radiance.exe --config <yaml>
```

Then `http://127.0.0.1:8099/v1`. Tool calls, reasoning and grammar are real on this
engine, unlike the two lighter local backends.

### Needle-in-a-haystack: 27/27 at 32K–256K

A fact planted at 10% / 50% / 90% of a real Chinese book, three runs per cell, with a
unique nonce at the head of every prompt so the prefix cache cannot serve it:

| context | actual tokens | 10% | 50% | 90% | TTFT |
|---|---:|---|---|---|---:|
| 32K | 31,759 | 3/3 | 3/3 | 3/3 | 6.1 s |
| 128K | 128,190 | 3/3 | 3/3 | 3/3 | 34.9 s |
| 256K | 256,696 | 3/3 | 3/3 | 3/3 | 95.5 s |

Every run reported `cache_n = 0`, so each one really did read the whole context. The 90%
position recalls as reliably as the 10% one — no lost-in-the-middle effect at this size.

**Getting there took three attempts, and the failures are the useful part.** The first
two planted the fact as a narrative sentence in the book's own register
(*"the inventory ledger records that the vermilion cabinet bears a plate stamped …"*) and
asked with a long instruction. Both produced prose continuations instead of answers:

```
prompt ends:  …any fluctuation in the mainland's politics would
completion:   inevitably affect investor confidence in Hong Kong…
```

The model was completing the sentence, not reading the question. What works is a probe
shaped like a data line and a question of two characters:

```
编号：ZK-4827-QM。          +          编号？
```

So the rule for extraction on this engine: **write the fact as a record, not as prose, and
end the haystack on a paragraph boundary.** The same behaviour that makes it fail at
question-answering is what makes it good at continuation — for creative writing you want
the opposite setup, with no separator and the text left in its natural voice.

TTFT is the real constraint, not accuracy: 95.5 s to the first token at 256K. Chunking is
still worth doing, but for latency rather than for recall.

### Config A/Bs adopted after the first pass (2026-12-11)

One variable at a time, ~16K-token real-file prompts (C++ source, technical markdown),
one warm call then the median of three, engine timings:

| change | code decode | prose decode | verdict |
|---|---:|---:|---|
| baseline (depth 3 + adaptive) | 167.8 | 181.7 | — |
| **+ `draft-hybrid: on`** | **176.9 (+5.4%)** | **209.6 (+15.4%)** | adopted |
| **+ `checkpoint-dtype: f16`** (on top) | — | **222.3 (+6.0%)** | adopted |

`draft-hybrid` verifies prompt-lookup copies beside the MTP head where the last 8+
tokens occurred earlier in the context. The official qwen4 profiles all ship it; the
first version of this README missed it. On prose-heavy sessions the gain is large.

`checkpoint-dtype: f16` stores linear-state snapshots as f16 instead of f32: a
snapshot drops 62.04 → 33.02 MiB, checkpoint pins 1.94 → 1.03 GiB, total GPUpin
6.47 → 5.54 GB — and decode got *faster*, with prefix hits unchanged (0.38 s).

Rejected: **`kv-resident: 131072`**. Without a host pool the engine refuses to start
(the 1.78 GiB cache leaves experts 0.45 GiB short — measured, `out of memory` at
startup). With `host-pool-mib: 1024` (a model-level key) it boots, costs 1.03 GiB more
host RAM and 0.3 GiB more VRAM, and decodes came back neutral-to-negative (prose 174.3
vs 181.7 baseline; 128K 148.3 vs ~154). 65536 is the right ring for a 24 GB card here.

Two notes found while testing: `host-pool-mib` is a per-model key (a `memory:`-section
placement is a startup error), and this README's earlier "depth 1" guidance has been
corrected above.

### Long-context scaling: where it stands now

Current shipped configuration (`draft-window: fixed`, `draft-depth: adaptive`,
`draft-suffix: on`, ceiling 7; 409,600-token window, chunk 2048, every expert resident). Five
runs a tier on this machine's long-document corpus, engine timings:

| prompt tokens | TTFT | prefill tok/s | decode tok/s |
|---:|---:|---:|---:|
| 62,099 | 10.5 s | 5,900 | **364.1** |
| 125,121 | 22.3 s | 5,605 | **300.0** |
| 250,040 | 48.1 s | 5,198 | **295.2** |
| 369,773 | 81.9 s | 4,517 | **260.0** |

`golden` 393/393/393, NIAH 27/27, VRAM 22.05 GiB.

`draft-suffix` needs the verify window fixed, which reads like it forbids adaptive depth -- it does
not: `draft-window` and `draft-depth` are separate, and only the first is refused. That distinction
is worth about 38% of decode at 64K.

### Diagnosis, 2026-12-11: what the numbers looked like with ceiling 3

*Kept as history: this is the state of measurement before `draft-suffix`, the KV dtype ladder and
the chunk-4096 work. Its absolute numbers are roughly double the wall times above; the diagnosis it
records still holds.*

The 400K window under that day's stack (draft-hybrid + f16 snapshots + adaptive ceiling 3). To keep
speculative acceptance honest the haystack is ~590K tokens of *distinct* material -- technical
markdown (English), a Chinese biography, C++ source -- cut per size, never repeated. Fresh nonce
prefix per call, every row `cache_n = 0`, one discarded warm call, median of three, 256 generated
with `ignore_eos`:

The 400K window under that day's stack (draft-hybrid + f16 snapshots + adaptive
ceiling 3). To keep speculative acceptance honest the haystack is ~590K tokens of
*distinct* material — technical markdown (English), a Chinese biography, C++ source —
cut per size, never repeated. Fresh nonce prefix per call, every row `cache_n = 0`,
one discarded warm call, median of three, 256 generated with `ignore_eos`:

| prompt tokens | TTFT | prefill tok/s | decode tok/s | decode spread | pos-accept |
|---:|---:|---:|---:|---|---|
| 250,050 | 92.0 s | 2,720 | **170.9** | 169.8–174.3 | 97/92/94% |
| 369,809 | 169.6 s | 2,181 | **159.3** | 140.6–163.6 | 87/81/95% |
| 385,296 | 181.5 s | 2,123 | **176.5** | 130.8–184.5 | 87/84/95% |

The *shape* is the finding: prefill falls ~40% between 64K and 256K and then
**flattens** (−2.7% across the last 15K tokens). Then came the follow-ups, and they
narrowed the culprit hard:

- `RADIANCE_KV_STAGE_TRACE=1`: one 250K request re-stages **157.2 GiB** of KV
  (every 2048-token chunk pushes the whole prior history, ~10 KiB/token across the
  ten attention groups) — quadratic in chunk count, the same shape t3654 saw on Linux.
- `BRILLIANCE_SDMA=1` (SDMA copy engines back on): **zero effect** — TTFT 88.5 s both
  ways, same bytes staged. The copies are not the wall.
- `max-num-batched-tokens: 4096` (halving the quadratic term): **refused by VRAM** —
  the larger arena pushes ~1 GiB of experts to disk and startup stops out of memory.
  Not combinable with a 400K window on 24 GB. *Reopened 2026-12-12 and settled: it can be made to
  start (`checkpoint-interval: 4096` is the real chunk ceiling, not the buffer; plus a small
  `host-pool-mib` and a larger pagefile), but it measures **slower** — the experts it pushes off
  the card cost more than the wider chunk buys, 64K decode 372 → 167. Production stayed at 2048.*
- `profile-ops: true` at 250K: device ops total 41.5 s of the ~98 s wall, and their
  split is healthy — `gemm_nt_q` 8.9 s, `moe_gemm_q` 8.4 s, attention gate quant
  5.4 s, `qsa_score` only **1.3 s (3.2%)**. The community's quadratic-indexer trap is
  *not* what this build suffers from; libr3d 2.8.0 already ships a good QSA path.

Verdict: **long-prompt prefill here was ~60% host-side** — and the same evening, that
got fixed in the port rather than waited on: `win/device/hipnative.cpp` now implements
the xp/ride/event-DMA contract over plain HIP (one non-blocking copy stream per device
as the queue, `hipEventRecord` as a ride, `hipStreamWaitEvent`'s bind-at-call as the
ordering), armed by `BRILLIANCE_KVPIPE` and on by default in the launch script. The
gate off, `rad_xp_supported` answers 0 and every consumer sees the old backend.

Same binary, same corpus, back-to-back phases (1 warm + median of 3, fresh nonce every
call, `cache_n = 0` throughout, 0 serial fallbacks across 9,552 hand-overs):

| size | TTFT off → on | prefill off → on | decode |
|---|---|---|---|
| 16K code | 2.6 → 2.5 s | 5,643 → 5,883 (+4%) | 174.8 → 175.5 |
| 16K md | 2.7 → 2.6 s | 5,638 → 5,902 (+5%) | 258.8 → 254.3 |
| 128K md | 35.3 → **26.5 s (−25%)** | 3,672 → **4,884 (+33%)** | 194.6 → 189.7 |
| 256K mixed | 87.4 → **67.0 s (−23%)** | 2,784 → **3,634 (+31%)** | 180.0 → 179.0 |

Correctness was proven before speed: outputs byte-identical at `temperature 0` on
three 32K golden prompts (a mis-ordered stage list reads the previous layer's bytes
and answers fluent garbage — identity is the ordering proof), plus NIAH 9/9 under the
gate. Link utilization at 256K rose 48% → 65% of the measured 3.85 GB/s ceiling; the
residual is the depth-1-per-Ctx pipe the upstream contract hardcodes (one in-flight
list), and the wire lower bound itself (157.2 GiB = 168.8 GB ÷ 3.85 ≈ 43.8 s). Killing
the quadratic *volume* — Strata's residency-map/resolve-on-demand design — remains the
real second-phase fix, recorded in `docs-xp-shim-plan.md`.

The earlier bullets remain the history of the diagnosis; where this section says the
fix belongs upstream, as of 2026-12-11 it lives here instead.

### Sequel the same night: the KV dtype ladder (67 → 51 s at 256K)

The wire floor is volume, and volume is bytes-per-token, so the ladder went further
than overlap alone: `i8 → i6r → i4r` all boot at 409,600 on this card (the pre-2.7
lore "i4r/i6r need block_size=4, Qwen4 uses 16" is stale — in 2.8.0 the attention
group is bs4, visible in the streaming trace). Each rung, same binary, gate on,
1 warm + median of 3, fresh nonces:

| KV dtype | page (4 tok) | 256K TTFT | decode | pinned mirror | quality gate |
|---|---:|---:|---:|---:|---|
| i8 | 44.34 KiB | 67.0 s | 179 | 4.33 GiB | golden byte-identity |
| i6r | 33.34 KiB | 56.8 s | 178.8 | 3.26 GiB | NIAH 18/18 |
| **i4r** | **22.34 KiB** | **51.2 s** | **179.1** | **2.19 GiB** | **NIAH 27/27 (32K/128K/256K, cache_n=0), tool-call clean, chat nuances fine, arithmetic pass** |

### i4r was retracted for non-determinism, then fixed (2026-12-12)
The retraction above was right to be cautious but wrong about the cause. The real defect:
a token's K/V is not bit-identical between two prefill geometries (the attention tile
partition differs), the Walsh-Hadamard rotation spreads one ulp across all 256 components,
and the 4-bit code boundary turned it into a different code — 349 characters on a fresh
engine, 393 after a long request had turned the pool. i8 never showed it because its 8-bit
step swallows that ulp. Two fixes, both on the device path that actually runs (`libr3d`
`r3d_i4r::quant`; the host reference got the same treatment so both write the same bytes):

1. round the rotated head to bf16 before quantising — the head's own precision is far below
   what four bits carry, so this costs the format nothing and stops a pre-transform ulp
   from reaching a code edge;
2. hysteresis on the scale search — a candidate must beat the incumbent by >0.5%, so a tie
   cannot flip the scale and with it every code in the row.

Verified on the condition that used to fail (same-prefix 250K churn, i.e. reuse of the front
blocks): 10/10, 8/8, and 3×3 across 64K/128K/250K churn, all identical; NIAH 27/27 with
`cache_n = 0` throughout; **256K TTFT 46.8 s vs i8+shim+depth2 61.8 s (+24.3%), 370K 75.2 s
vs 117.8 s (+36.1%)**; VRAM 21.66 GiB (smaller than i8). **i4r is the production default.**
A second lesson worth recording: `libr3d` had not been rebuilt by ninja since the morning
(its header dependencies were not tracked), so an earlier "splits=1 does not help" result
was measured on an unpatched binary.

Adopted **i4r** that evening — and **retracted minutes later**: the same prompt, run
back-to-back inside ONE engine at `temperature 0`, returned 349/393/349 chars under i4r
and 392/393/392 under i6r (draft-hybrid off), while i8 held 393/393/393. **The rotated
quantization kernels are not run-to-run deterministic** — disqualifying for anything
agentic (same request, different file writes). Production stays i8; the dtype ladder is
frozen until libr3d's rotated-quant determinism is fixed. Two knock-on corrections,
flagged where they appear: the SDMA verdict below was made under i4r noise and is
re-opened, and the golden discipline itself — cross-session/cross-driver byte shifts are
legal batch-geometry drift, so gates must be same-session repetition + semantic parity,
never a remembered byte string. The speed numbers above stand (they were measured under
i4r; i8+shim lands 67.0 s at 256K); cumulative vs the afternoon's serial i8 at i8:
−23%. The physics paragraph below remains valid for i4r's volume; at i8 the wire floor
is 43.8 s and the regime is link-bound again.

Where this leaves the physics, measured straight after adoption (one clean 256K call,
trace on): volume **77.9 GiB**, TTFT 47.9 s, mean 1.74 GB/s = 45% of the ceiling —
and that 45% is the healthy kind. The floor is now max(compute 41.5 s, wire
77.9 GiB = 83.6 GB ÷ 3.85 ≈ 21.7 s) plus sync tax ≈ 46 s, with 47.9 measured: the
system crossed from **link-bound to compute-bound**, and the idle half of the link is
headroom, not waste. The dtype ladder ends here (fp8 is equal-width, buys nothing);
the remaining software items are the depth-2 pipe (the ~6 s residual sync tax,
fundable by the measured −3%-decode ring swap to 32768) and the phase-2 residency-map
design. And the number worth saying out loud: at 256K this single Windows eGPU card
now out-prefills the community's dual-card TP2 reference (t3769: 340K TTFT 71 s,
internal slots, Linux) — 87.4 s in the afternoon, 47.9 s before bed.

Against the community's same-GPU references (theirs are Linux on internal PCIe slots;
they generated 128 tokens where this box generated 256 — decode read high by a few
percent as a result, uniformly):

| | this machine (Win, eGPU, 1 card) | t3654 single (Linux 2.7.0) | t3769 (Linux TP2, same uncensored weights) |
|---|---:|---:|---:|
| prefill, long | 2,123 @385K | 5,765 @301K | 4,744 @344K |
| TTFT, full window | 181.5 s | — | 71 s @340K |
| decode, 300K+ | **176.5 @385K** | 158.9 @301K | 150.6 @344K |
| short decode | **222 @16K prose** | 197–204 @4–13K | 197.6 @8K |
| load | **13.1 s** | — | 72–110 s |

One Windows card beats every community decode reference — including a dual-card TP2
carrying 40K less context — while long-context prefill is roughly half theirs. That
pattern matches the link: an internal slot moves ~20 GB/s host↔device, this USB4 eGPU
a measured 3.85 GB/s, and every token past the 64K VRAM ring crosses it. The `max-num-seqs: 1`
trade is also visible: t3769 reached 538 tok/s aggregate at 4 streams (t3654: ~480–500),
which costs them 344K windows; this box keeps 409,600.

### The two cache keys, and why one is absent

`checkpoint-slots: 32` is what makes prefix caching work here, and it is worth the
1.94 GiB of pinned memory it costs. Qwen4 is 30 linear-attention layers plus 10 full
ones; a linear-attention state has no KV blocks to reuse, so without a snapshot a
"hit" still re-prefills from token 0. Measured on this card: the same 65,137-token
prompt sent twice gives TTFT **15.09 s then 0.31 s** (`cache_n 67,584`).

Never leave it on `auto`. On Qwen4 auto can pick 320 slots / 19.8 GiB, which trips KFD
evicting GPU queues and stalls decode for tens of seconds (reported on lcz.me/post/39429).

`prefix-cache-mib` is deliberately **not set**. It is the DRAM tier that demoted prefix
blocks fall back to, and a streamed KV group has no such tier: `kv-host-tokens: 411648`
makes the KV rows their own pinned host mirror addressed by block id, so nothing can be
demoted. The engine says so at startup and turns the tier off:

```
I a streamed KV group has no host cache: --prefix-cache-mib 6144 is off,
  since no entry holding the group could be demoted
I kv tiers: off (no --prefix-cache-mib)
```

Setting it is harmless but does nothing. The only way to give it meaning is to stop the
KV streaming — set `kv-host-tokens` below `max-model-len` — which caps the context well
under 400K. The trade is not worth it.

Note the two placement keys above are not optional. Left unset they resolve to `auto`,
which picks `ram` and pins 970 MiB of token embedding plus 852 MiB of vision towers in
host memory, competing with the KV mirror for the 6.88 GiB pin budget. With them on
`vram`, VRAM goes 20.17 → 21.95 GiB and the pin budget is freed.

## Upstream

This fork tracks `adamczhang/Brilliance`. `git remote -v` after cloning gives you `origin`
(this fork) and `upstream` (the original). The changes here are local commits on `main`,
not a pull request — upstream targets RDNA4 and has no way to test gfx1100.
