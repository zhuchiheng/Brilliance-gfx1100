# llama.cpp for the AMD Radeon RX 6600 — Qwen4-35B-A3B over Vulkan

A fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) (upstream tag `b13083`, MIT license) that runs the
**Qwen4-35B-A3B** model — 35 billion total parameters, 3 billion active per token, 256 routed experts with
top-8 selection, 41 blocks (40 trunk + 1 multi-token-prediction head) — on an **AMD Radeon RX 6600** graphics
card (RDNA 2, gfx1032, 8 GB) through the Vulkan backend, packaged as a Nix flake and proven by a gate harness
on machines that do not have the card.

## What this is

- **Vulkan only, no ROCm.** The flake builds llama.cpp with the Vulkan backend and Mesa's RADV driver (the
  Vulkan driver for AMD cards in the Mesa project). A hermetic check scans every file of the shipped package
  for ROCm references and the gate harness scans the whole closure. Nothing ROCm-related is reachable from the
  flake: the optional ROCm package variant was removed entirely (rdna2/EVIDENCE.md E36).
- **The drivers ship with the package.** Every shipped binary is wrapped so `VK_DRIVER_FILES` points at the
  flake's own pinned Mesa RADV manifest and the Vulkan loader is found through `LD_LIBRARY_PATH`. The target
  machine contributes only the kernel `amdgpu` driver and access to `/dev/dri/renderD*`.
- **Proven without the card.** Correctness: every operation, type and shape in the Qwen4 graph passes on
  lavapipe (the llvmpipe software renderer), with only 7 known test artifacts tolerated (rdna2/EVIDENCE.md
  E15). RDNA 2 compilation: 79 pipelines compile without error through a navi21 (gfx1030, same RDNA 2
  instruction set) stand-in under the amdgpu drm-shim. Rehearsal: the real model ran on a Medion box with an
  NVIDIA RTX 2080 — 14/14 known answers, multi-token-prediction output byte-identical at temperature 0,
  99th-percentile divergence 0.000000 against a frozen threshold of 5.0e-4.
- **Honest numbers.** Every RX 6600 speed figure in this repository is a **projection**, never a measurement:
  the card has not physically arrived yet. Measured numbers come from stand-in hardware and are labeled as
  such everywhere.

## Status

All nine milestones (0-8) of the mission plan in `MISSION.md` are complete. Headline findings:

- **Memory fits.** Shipping plan (`-ngl 42 -cmoe`): 5.00 GiB on the card (weights 1.81 GiB + caches 3.19 GiB)
  of the 7.0 GiB card budget; system upper bound 13.75 GiB of the 18.63 GiB process budget. Measured in the
  rehearsal: card delta 6368 MiB of 7168 MiB.
- **Generation speed: 5.3 tokens per second, PROJECTED** on the RX 6600 with the shipping flags. The mission's
  25-tokens-per-second target is **not reached** within the 7 GiB card budget: the best alternative split
  (`-ngl 16`, experts on the card, 6.78 GiB) projects about 9-10 tokens per second. This is a
  hardware/physics finding, recorded in `rdna2/BLOCKED.md` (EVIDENCE.md E32, E33); the owner will measure on
  the actual hardware.
- **Speculative decoding ships on** via the model's own multi-token-prediction head (`--spec-type draft-mtp`,
  no separate draft model); measured acceptance 0.62-0.75 depending on the prompt, a modest net gain, and
  byte-identical text at temperature 0.
- The fork's C++ changes are **non-behavioral**: inference speed and numerics equal upstream (EVIDENCE.md
  E30). Per-commit detail is in `rdna2/REPORT.md` section 1.

## How to use it

Requirements: Linux with Nix (flakes enabled), an AMD graphics card with the kernel `amdgpu` driver loaded,
and access to `/dev/dri/renderD*`. It works on NixOS and on any other Linux with Nix.

1. **Pre-flight check** — verifies the device is RDNA 2 through RADV and that system memory meets the plan,
   printing what it found. On a non-RDNA2 machine it says so plainly and fails:

   ```
   nix run .#doctor
   ```

2. **Get the model** (GGUF files, the format llama.cpp reads) from Hugging Face:
   `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`. The IQ3_XXS main file is required; the vision projector (mmproj,
   BF16) and the n-gram table shard are optional.

3. **Run the server** with the shipped flags:

   ```
   nix run .#default -- /path/to/Qwen4-35B-A3B-IQ3_XXS.gguf
   ```

   or set `LLAMA_MODEL`; optionally `LLAMA_MMPROJ` (the vision projector) and `LLAMA_PLE` (the n-gram table).
   Anything after the model path is passed through to `llama-server`, so any flag can be overridden. The
   shipped flags are:

   ```
   -ngl 42 -cmoe --no-mmproj-offload -c 131072 --parallel 1 -lv 4 \
     --image-min-tokens 1024 --spec-type draft-mtp
   ```

4. **Build the binaries directly** (`llama-server`, `llama-cli`, `llama-bench`, all wrapped):

   ```
   nix build .#default
   ```

5. **Run the hermetic gates** (no-ROCm scan, correctness, RDNA 2 compile, doctor):

   ```
   nix flake check
   ```

## Where everything is documented

| File | What it holds |
|---|---|
| `rdna2/REPORT.md` | the full report: fork changes, memory plan, what was verified where, the projection, how to run on the target, known risks |
| `MISSION.md` | the mission plan: requirements, gates, milestones, fixed numbers |
| `rdna2/STATE.md` | current state, updated after every step |
| `rdna2/EVIDENCE.md` | the evidence log E1-E36: every claim with its run and result |
| `rdna2/BLOCKED.md` | gates that cannot pass with the available evidence (the speed target), with the owner's decision |
| `rdna2/memplan.md` | the generated memory-plan document |
| `harness/` | the gate scripts, the known-answer set, frozen thresholds, the projection and planning tools |
| `docs/designs/` | the design document per milestone |

## Upstream

This is a fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), MIT licensed; the upstream
license and attribution are preserved. Upstream's own documentation (build guide, server reference, tools)
remains under `docs/` and `tools/`.