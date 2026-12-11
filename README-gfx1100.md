# Brilliance for RDNA3 (gfx1100) on Windows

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
6,666 @3,801, 5,883 @5,553, 5,423 @30,826.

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

**`num-speculative-tokens: 1`, not 2.** Depth 2 emits vocabulary-fragment garbage on
tool-call payloads (measured 6/10 broken elsewhere). Depth 1 is not a compromise for
that stability — it is also as fast or faster. A controlled sweep on this card, one
variable at a time, ~15,740-token prompt, 256 generated, cold cache each run:

| depth | decode tok/s | drafts/step | accepted | acceptance |
|---:|---:|---:|---:|---:|
| 0 (off) | 115.7 | — | — | — |
| **1** | **177.8** | 128 | 128 | **100%** |
| 2 | 178.9 | 206 | 153 | 74% |
| 3 | 169.6 | 294 | 159 | 54% |

Prefill stayed 5,653–5,745 tok/s across all four, as expected: speculation only touches
decode. Depth 1 and 2 are 0.6% apart, inside the noise, so depth 2 buys nothing while
losing tool calls. The reason is visible in the acceptance column — at depth 1 every
draft verifies, so there is nothing left for a deeper drafter to win; depth 2 spends 78
more drafts a step to gain 25 accepted tokens, and depth 3 spends 166 more to gain 31,
which is why 3 is slower than 2.

The same ordering was measured independently on Linux (lcz.me/topic/3716: depth 0 ≈ 90,
1 ≈ 176, 2 ≈ 170 tok/s), so this is the model's behaviour rather than a Windows quirk.

Speculation itself is worth a lot here: depth 0 is 115.7 tok/s against 177.8 at depth 1,
a 54% gain.

**`kv-cache-dtype: i8`.** bf16 caps the context near 125K on a 24 GB card, and i4r/i6r
constrain `block_size=4` while Qwen4 uses `RAD_KV_BLOCK=16`.

**`PAL_DISABLE_SDMA=1` (the default) is fine.** It is set by Brilliance to dodge
[rocm-systems#12571](https://github.com/ROCm/rocm-systems/issues/12571), an RDNA4
copy-ordering race. A/B'd on this card: prefill 5,124 → 5,145 tok/s, decode 160.8 → 160.3
— both inside the noise. `BRILLIANCE_SDMA=1` turns it off if you want to re-measure.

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
    num-speculative-tokens: 1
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
