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
| Load | 51.9 s |
| VRAM | 20.17 GiB |
| Pinned host memory | 6.88 GiB |
| Prefill @63.6K prompt | **4,692 tok/s** (TTFT 13.88 s) |
| Decode @63.6K prompt | **152.3 tok/s** |
| Draft acceptance | 75–86% |

Cold cache, `temperature 0`, one sequence. Prefill at other sizes: 5,956 tok/s @951,
6,666 @3,801, 5,883 @5,553, 5,423 @30,826.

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
tool-call payloads (measured 6/10 broken elsewhere); depth 1 is clean and no slower.
Measured acceptance 75–86%.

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
```

```powershell
$env:HIP_VISIBLE_DEVICES = '0'
.\build-win\hip\bin\radiance.exe --config <yaml>
```

Then `http://127.0.0.1:8099/v1`. Tool calls, reasoning and grammar are real on this
engine, unlike the two lighter local backends.

## Upstream

This fork tracks `adamczhang/Brilliance`. `git remote -v` after cloning gives you `origin`
(this fork) and `upstream` (the original). The changes here are local commits on `main`,
not a pull request — upstream targets RDNA4 and has no way to test gfx1100.
