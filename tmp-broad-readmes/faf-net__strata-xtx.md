# strata-xtx

Strata for one Radeon RX 7900 XTX under Linux: reads prompts 1.2 to 1.8 times as fast as the official release, without a single switch in the run configuration.

Part of [Liberbench](https://github.com/faf-net/liberbench-ugreen-idx6011), the field report on a 125B model on a UGREEN iDX6011 Pro NAS with this card in an OCuLink dock.

[Deutsche Fassung](README.de.md)

| Against the 0.2.37 release, measured on the same card | Release | strata-xtx `0.2.37-xtx3` |
|---|---:|---:|
| Reading a prompt of 4,000 tokens | 846 tokens/s | **1,548 tokens/s** |
| Reading a prompt of 32,000 tokens | 2,389 tokens/s | **3,220 tokens/s** |
| Reading a prompt of 250,000 tokens | 102 s¹ | **78 s** |
| Decode in chat | 74.0 tokens/s | 74.1 tokens/s |
| Decode in the agent run | 80.6 tokens/s | 76.4 tokens/s |
| Quality (my own task set, 102 tasks) | same | 96 of 102 plain, 98 with control vector |

¹ Measured on 0.2.25 with engine 0.1.73 on 4 Dec 2026; engine 0.1.84, which the 0.2.37 release runs with on this card, reads at least as fast in the alternating runs.

**As of 22 Dec 2026:** The newest build is `0.2.37-xtx3` on Strata v0.2.37 (branch `xtx-0.2.37`). The patch applies unchanged. For this card 0.2.37 brings no new package of the main engine; the release runs here with engine 0.1.84 from 0.2.34. This build compiles the 0.2.37 source (engine 0.1.89). In chat it writes 5 to 8 % more slowly than `0.2.35-xtx3`, cause open. For that reason `0.2.35-xtx3` runs on my machine again (branch `xtx-0.2.35`), and that is the one I recommend for now. What changed for the patch with each Strata version is under [Versions](#versions).

There is nothing to configure: the engine recognises the card and turns the speed-up on by itself. One switch turns it off, and if the engine reports non-finite values the server restarts it by itself in the exact mode. The price: the answers are not bit for bit the same as the release's, and the card draws 25 to 30 W more while reading (details under "What I measured").

**The whole setup with all measurements and charts:** [faf.net/local-ai](https://faf.net/local-ai/) (Deutsch: [faf.net/lokale-ki](https://faf.net/lokale-ki/)).

This is an unofficial fork of [Strata](https://github.com/Niko1221/Strata) (MIT). It is not a Strata release, and questions about it belong here, not upstream. The change is 215 lines in five files and comes as a patch and as a ready branch per Strata version; v0.2.25 and v0.2.23 to v0.2.15 can still be built with the patch as it was then (branches `xtx-0.2.25` and `xtx-0.2.23` to `xtx-0.2.15`). Builds are named `<Strata release>-xtx<patch level>`; the number after xtx only goes up when the patch itself changes.

## What it does

Strata's engine carries a number of switches (environment variables) for the prompt path that are off by default on this card generation, because several of them change the rounding. On newer cards Strata turns comparable ones on by itself. This build does the same for one case:

- Linux, exactly one visible GPU, that GPU a discrete `gfx1100` card (RX 7900 XTX or XT).
- In that case a table of 28 of the engine's switches applies. The engine newly sets 27 of them, one (`PF_FUSED`) is already on in the release. In addition a bare `--prefill auto` may take chunks of up to 32,768 tokens; from 0.2.19 on, Strata's own `STRATA_GFX11_CHUNK=1` in the table keeps its RAM guard from shrinking them again.
- Everything else runs the code it always ran: two cards, any other architecture, an integrated GPU, Windows.
- The table belongs to Strata's main engine only. The separate engines for Tencent Hy4-Flash (`strata-hy4`, since 0.2.18, [measured](https://github.com/faf-net/liberbench-ugreen-idx6011/tree/main/messen/daten/2026-11-22-hy4-flash)) and Inkling 2 Mini (`strata-inkling`, since 0.2.19) read none of these switches, so this build does not change them.

In addition:

- **Your own switches take precedence.** A switch you set yourself, to any value, is never overridden.
- **Turning it off.** `STRATA_GFX1100_DEFAULTS=0` turns the whole table off, and the chunk rule with it.
- **Restart on bad values (self-rescue).** If the engine reports non-finite values and Strata's own retry does not help, the server starts the engine once more without the table (and, from 0.2.19 on, without Strata's own RDNA3 defaults, `STRATA_GFX11_DEFAULTS=0`) and keeps running in the slower, exact mode. The request that triggers this ends with an error itself (HTTP 503); the following ones are answered. `STRATA_GFX1100_RESCUE=0` in the `env` of the run config turns this restart off.

The engine prints one line at its start that names the build (`0.2.37-xtx3`) and one line that lists the switches it set, so a log always says what ran. `strata --version` is unchanged.

## What I measured

Hardware: RX 7900 XTX in an OCuLink x4 dock on a UGREEN iDX6011 Pro (62 GiB RAM), card at full power (I measure this way since 0.2.35; in use it runs in my quiet setting). Model: Qwen3.8-Flash-Next IQ3_XXS, once plain and once as the variant with a control vector and image input. All figures were measured on 22 Dec 2026 on Strata 0.2.37 (`0.2.37-xtx3`) unless stated otherwise; the setup is described in [Liberbench](https://github.com/faf-net/liberbench-ugreen-idx6011).

Reading a fresh prompt, tokens per second (median of two to three runs):

| Prompt tokens | Plain model | With control vector | Duration, plain model |
|---|---:|---:|---:|
| 4,069 | 1,540 | 1,315 | 2.6 s |
| 16,251 | 2,447 | 2,393 | 6.6 s |
| 65,027 | 3,594 | 3,567 | 18.1 s |
| 129,846 | 3,507 | 3,588 | 37.0 s |
| 248,162 | 3,327 | 3,285 | 74.6 s |

Against the unchanged 0.2.37 release, measured alternating (Strata's `tools/strata_bench.py --long`, three rounds, each engine loaded fresh, plain model):

| Median | Release 0.2.37 | This build |
|---|---:|---:|
| 4K prompt, tokens/s | 846 | 1,548 |
| 16K prompt, tokens/s | 1,998 | 2,451 |
| 32K prompt, tokens/s | 2,389 | 3,220 |
| chat decode, tokens/s | 74.0 | 74.1 |
| agent decode, tokens/s | 80.6 | 76.4 |

- **The table is the whole difference.** The same build with `STRATA_GFX1100_DEFAULTS=0` reads 16K at 1,877 to 2,004 tokens per second and 58K at 2,477 to 2,539, like the release; with the table the same plain model reads 16K at 2,452 to 2,534 and 58K at 3,486 to 3,578 (the same build, the same day). On 0.2.20 it was 1,454 and 1,427 without the table, in 8K chunks.
- **A prompt of 250,000 tokens:** 78 s with this build, 102 s on the unchanged release (measured on 4 Dec with engine 0.1.73, which reads as fast as the new one; 0.2.20: 175 s); at 128,000 tokens 34 against 45 s. The task set's prompt of 247,954 tokens took 72.6 to 74.0 s (both models). The number hidden in the prompt was found every time.
- **Writing: about as fast.** In the alternating comparison this build is level with the release in the chat part and 5 % below it in the agent part; in the format of Strata's release notes (prose and a 4K document, four loads each) 69.3 and 70.3 against 66.9 and 71.6 tokens per second with control vector. On 0.2.35 it was still 10 to 12 % ahead. Measured directly against each other, `0.2.37-xtx3` writes in chat at 72.3 instead of 75.7 (with control vector) and 72.5 instead of 78.9 tokens per second (plain) with `0.2.35-xtx3`. After long prompts it writes at 57 to 67 and in long answers at 73 to 74 tokens per second; I have no release figures for these cases on 0.2.37.
- **Quality:** my task set scores 96 of 102 with the plain model and 98 with control vector on 0.2.37, 98 and 97 on 0.2.35, 98 with both on 0.2.34; on 0.2.31 to 0.2.33 it was 97. On 0.2.30 it was 96 to 97 (plain) and 96 to 98 (with control vector) in six runs the same day, where up to three tasks flipped between two runs even at temperature 0; on the builds from 0.2.15 to 0.2.37 both models scored between 95 and 98. These counts were re-graded on 3 Dec 2026, because the check had missed correct "this does not exist" answers ([details](https://github.com/faf-net/liberbench-ugreen-idx6011/blob/main/docs/releases.md#correction-3-dec-2026-re-graded-task-counts)). On the unchanged 0.2.16 release it was the same as on this build: some tasks the model passes sometimes, on both (each repeated five times). A set of 102 tasks cannot show a difference of a few points, though; a larger paired comparison against the release is still to do.
- **Endurance:** 90 minutes of mixed requests on the model with control vector: 1,421 requests, none failed, 203 of 203 hidden numbers found, no non-finite value in the engine log, available RAM never below 2.6 GiB.
- **Self-rescue:** with Strata's built-in fault injection the triggering request ended with an error (HTTP 503), the server restarted the engine once without the table and answered the following requests, with both models on 0.2.17 and with the model with control vector on 0.2.18 to 0.2.37. A 16K prompt was then read at about 1,130 to 1,360 tokens per second, that is in the slow mode, and the number was found.
- **Power:** while reading, the card draws 25 to 30 W more with the table (292 to 300 W against 267 to 270 W, measured on 18 Nov 2026 against the 0.2.14 release). Because reading takes half as long, the energy per token read is still about half: 0.032 to 0.047 against 0.070 to 0.087 Wh per 1,000 tokens (0.040 with the model with control vector on 0.2.34, 0.035 with the plain one). While writing the power is the same.
- **Cost:** answers are not bit-identical to the engine without the table. On top come about 0.6 GiB more host RAM after loading; I measured that on 18 Nov 2026 with the same switches on the 0.2.14 release and did not break it down again on later versions.

What I did not measure: the RX 7900 XT, a card in a full PCIe x16 slot, any other model or quant, Windows.

## Versions

| Strata | Build | What changed for the patch |
|---|---|---|
| 0.2.37 | `0.2.37-xtx3` | Patch unchanged. No new package of the main engine for this card: the release runs here with engine 0.1.84 from 0.2.34 (control 0.1.89); my build compiles the 0.2.37 source with engine 0.1.89. It writes 5 to 8 % more slowly in chat than `0.2.35-xtx3`, cause open. The release notes focus on Qwen4 (`strata-q4-lite` 0.1.89), nothing for this model. My release chain checked it and switched over on 22 Dec 2026 at 07:11; I went back to `0.2.35-xtx3` the same day at 14:47 ([details](https://github.com/faf-net/liberbench-ugreen-idx6011/blob/main/docs/releases.md)). I did not build 0.2.36. |
| 0.2.35 | `0.2.35-xtx3` | Patch unchanged. No new package of the main engine for this card: the release runs here with engine 0.1.84 from 0.2.34 (control 0.1.85); my build compiles the 0.2.35 source with engine 0.1.85 and is as fast as on 0.2.34. The release notes focus on Qwen4 (`strata-q4-lite` 0.1.85), nothing for this model. From this version on I measure with the card at full power. My release chain checked it and switched over on 19 Dec 2026 at 19:39 ([details](https://github.com/faf-net/liberbench-ugreen-idx6011/blob/main/docs/releases.md)). |
| 0.2.34 | `0.2.34-xtx3` | Patch unchanged. Again a new package of the main engine for this card (engine 0.1.84 with control 0.1.84); faster on the RX 7900 class according to the release notes, here release and my build read as fast as with 0.2.33. Besides, Qwen4 on the main engine on every AMD card and the Radeon 890M, nothing for this model. My release chain checked it and switched over on 18 Dec 2026 at 15:16 ([details](https://github.com/faf-net/liberbench-ugreen-idx6011/blob/main/docs/releases.md)). |
| 0.2.33 | `0.2.33-xtx3` | Patch unchanged. Again a new package of the main engine for this card (engine 0.1.83 with Control 0.1.83), built from the 0.2.33 source; equally fast on this card. The release notes focus on Qwen4-35B-A3B on the main engine on AMD cards too and DFlash2 for Qwen4, nothing for this model. My release chain checked it and switched over by itself on 16 Dec 2026 at 20:13 ([details](https://github.com/faf-net/liberbench-ugreen-idx6011/blob/main/docs/releases.md)). |
| 0.2.32 | `0.2.32-xtx3` | Patch unchanged. The first new package of the main engine for this card since 0.2.25 (engine 0.1.81 with Control 0.1.82), rebuilt from the 0.2.32 source according to the release notes; on this card as fast as the old engine. Besides that K-quant builds of Qwen4-35B-A3B, Qwen4 on the main engine (NVIDIA, Intel, Mac), dedicated kernels for the R9700 and settings for RX 6000 cards. My release chain checked it and switched over on 16 Dec 2026 at 03:48 ([details](https://github.com/faf-net/liberbench-ugreen-idx6011/blob/main/docs/releases.md)). |
| 0.2.31 | `0.2.31-xtx3` | Patch unchanged. The release again has no package of the main engine for this card (engine 0.1.73 with Control 0.1.80); new are a fix for the update to the v3 model files, faster engine downloads, ModelScope as a second download source, more Qwen4 builds and fixes to image input of the lean Qwen4 engine, nothing for this model. My release chain checked it and switched over by itself on 14 Dec 2026 at 16:41 ([details](https://github.com/faf-net/liberbench-ugreen-idx6011/blob/main/docs/releases.md)). |
| 0.2.30 | `0.2.30-xtx3` | Patch unchanged. The release again has no package of the main engine for this card (engine 0.1.73 with Control 0.1.79); new are v3 model files for Qwen4-35B-A3B, the main engine as the default route when a tier does not fit on the card (NVIDIA, Intel), packages 0.1.79 of the lean Qwen4 engine, a start-up fix for AMD with `--kv-grow` and fixes to the app and the terminal, nothing for this model. My release chain checked it and switched over by itself on 13 Dec 2026 at 02:10, without my doing anything ([details](https://github.com/faf-net/liberbench-ugreen-idx6011/blob/main/docs/releases.md)). |
| 0.2.29 | `0.2.29-xtx3` | Patch unchanged. The release again has no engine package for this card (engine 0.1.73 with Control 0.1.77); new are an updated MTP layer for Qwen4-35B-A3B, DFlash2 for NVIDIA and app fixes, nothing for this model. My release chain checked it and switched over by itself; in the comparison block none of this build's 16 loads wrote slower, one of the 0.2.29 package's 10 did ([details](https://github.com/faf-net/liberbench-ugreen-idx6011/blob/main/docs/releases.md)). |
| 0.2.28 | `0.2.28-xtx3` | Patch unchanged. The release has no engine package for this card; as the release I measured the 0.2.25 engine package (engine 0.1.73) with Control 0.1.75.0, this build compiles the 0.2.28 source. New are a download service, own model files and changes for Qwen4, nothing for this model. In the first comparison block the variant with control vector wrote slower in two of four loads (56.8 and 59.8 instead of about 68 tokens/s), the unchanged 0.2.27 package in three of four in the same run; in the repeat 40 minutes later none of this build's 10 loads wrote slower ([details](https://github.com/faf-net/liberbench-ugreen-idx6011/blob/main/docs/releases.md)). |
| 0.2.27 | `0.2.27-xtx3`, not in `main` | Patch unchanged, every check passed. Not taken over because in the comparison block two loads of each model wrote slower; 0.2.28 came the same day. |
| 0.2.25 | `0.2.25-xtx3` | Patch unchanged. The release brings news for Ling, Intel cards and Inkling, nothing for this card. In my comparison block (10 loads each of the 0.2.24 package, the 0.2.25 package and this build) no load of 0.2.25 wrote slower; slow loads still showed elsewhere on three engine versions, cause unknown ([details](https://github.com/faf-net/liberbench-ugreen-idx6011/blob/main/docs/releases.md)). |
| 0.2.24 | `0.2.24-xtx3`, not in `main` | Patch unchanged, every check passed, three hours in use. Taken back because engine 0.1.72 writes 14 to 24 % slower in about one load in six; this hits the unchanged release package too, so the cause is not in the patch. |
| 0.2.23 | `0.2.23-xtx3` | Patch unchanged. Strata ships no new engine package for Linux; this build compiles the new source (engine 0.1.70). The new 4-row kernels of the CPU experts ([#7075](https://github.com/Niko1221/Strata/issues/7075)) change nothing measurable on my machine. |
| 0.2.22 | `0.2.22-xtx3` | Patch unchanged. Control gives a request without sampling parameters the sampling of the model card again ([#7070](https://github.com/Niko1221/Strata/issues/7070)), for Flash-Next temperature 1.0 instead of greedy. If you want greedy answers as before, put `"sampling": {"temperature": 0}` into the run config. |
| 0.2.21 | `0.2.21-xtx3` | Patch unchanged. The release loosens its RAM guard ([#6687](https://github.com/Niko1221/Strata/issues/6687)) and reads in chunks of 16K instead of 8K; the lead shrinks from about double to 1.3 to 1.9 times. An agent's follow-up requests measured against the stream threshold, the limit stays at 4,096. |
| 0.2.20 | `0.2.20-xtx3` | Patch unchanged. CPU share on short prompts measured again, the table stays as it is. |
| 0.2.19 | `0.2.19-xtx3` | Strata's new RDNA3 defaults bring a RAM guard ([#2090](https://github.com/Niko1221/Strata/issues/2090)) that keeps the prompt chunks small on a machine with 64 GB: the previous patch read 58K at only 1,497 instead of 3,206 tokens/s. Since then the table carries Strata's own switch `STRATA_GFX11_CHUNK=1` and reads 58K at 3,433, and every check reads the chunk size from the engine log. |
| 0.2.17, 0.2.18 | `xtx-2` | reading buffer 384 instead of 192 |
| 0.2.15, 0.2.16 | `xtx-1` | first build; with 0.2.16 the source folders moved and build options were dropped |

Measurements, tables and raw data for each version are in the setup repository: [docs/releases.md](https://github.com/faf-net/liberbench-ugreen-idx6011/blob/main/docs/releases.md).

## The switches

`patch/gfx1100_defaults.cpp` is the table. Without the `STRATA_` prefix:

- Attention and block selection of the prompt on the matrix cores: `HIP_WMMA`, `SELECT_WMMA`, `PA_FAST`
- Experts and projections of the prompt: `PF_FUSED`, `PF_GEMM`, `PF_PAD`, `PF_F16=2`, `PF_HCDOWN`, `HC_UPMIX`, `QFUSE`, `FUSE_CONVAB`, `CVEC_FUSE`
- The recurrence of the prompt: `GDN_CHUNKED`, `GDN_HEAD`, `GDN_PP`, `GDN_CONVL2`, `GDN_NOY`
- Division of work and buffers: `PREFILL_CPU_SHARE=0.6`, `PREFILL_CPU_SHARE_MAX=4096`, `PREFILL_RING=384`, `STAGER_RING=64`, `KV_HOST_DMA`, `ADAPT_OVERLAP`, `SH_STREAM=0`
- The decode window: `QSA_ROWS`, `VERIFY_QDEDUP`, `HEAD_MIX_MULTI`
- Strata's own chunk ceiling for RDNA3 (from 0.2.19): `GFX11_CHUNK=1`

Every one of them exists in the unchanged engine. Strata's documentation describes a part of them; none is a promise. A release may rename or drop one, and the engine ignores an unknown name silently. That is why I test every new version before I use it.

## Build

You need Docker, a clone of Strata and the two release packages of the same version (engine `…-linux-x86_64-hip-rx7900` and control), unpacked into `<package>/engine` and `<package>/control`. The built engine is placed next to the ROCm libraries of the release package.

```sh
git clone https://github.com/Niko1221/Strata.git
docker build -t strata-bau:rocm-7.10 -f bau/Dockerfile Strata/terminal
python3 xtx_bauen.py v0.2.35 --quelle Strata --paket <package> --ziel <output>
```

The result is `<output>/engine` and `<output>/control`, used like the release packages. `xtx_bauen.py` creates the branch `xtx-<version>` in the clone and writes the patch into it as a commit; Git needs a name and an e-mail address in the clone for that (`git config user.name`, `user.email`). For v0.2.28 there is no `hip-rx7900` package: `<package>` is then a folder with `engine/` from the v0.2.25 package (`strata-engine-0.1.73-linux-x86_64-hip-rx7900.tar.gz`) and `control/` from `strata-control-0.1.75.0-linux-x86_64.tar.gz` of v0.2.28; `xtx_bauen.py` builds the engine itself anyway. (For v0.2.23 it was the same, with the v0.2.22 package.) The branches `xtx-0.2.28`, `xtx-0.2.25` and `xtx-0.2.23` to `xtx-0.2.15` of this repository are the patched source, if you would rather read or build that.

Since v0.2.16 Strata has a new folder layout: the engine lives under `engine/`, the server under `terminal/`. `patch/anwenden.py`, `bau/bauen.sh` and `xtx_bauen.py` recognise both layouts by themselves. Only the build image needs the right folder, because it reads Strata's `requirements.txt`: `Strata/terminal` from v0.2.16, `Strata` up to v0.2.15. The image holds tools only and can be used for both versions.

## A new Strata version

```sh
python3 xtx_bauen.py v<new> --quelle Strata --paket <package-new> --ziel <output>
```

`patch/anwenden.py` inserts the change at anchor lines of the original. If an anchor is gone in the new source, it stops and names it instead of patching halfway, and nothing is built.

A release can change more than anchor lines. With v0.2.16 the folders moved and build options were dropped; I had to follow both in the build script. So after every change I measure again before I use the build: speed with and without the table, the task set with both models, the self-rescue with the model with control vector, plus an endurance run. v0.2.19 shows why: the patch applied cleanly and the build passed its quick checks, but it read long prompts at half speed. Only the comparison against the build in use showed it.

## Layout

| Path | Content |
|---|---|
| `patch/` | the two new source files and `anwenden.py`, which inserts them into a Strata source tree |
| `bau/` | build image and build script (ROCm 7.10 wheels for gfx110X) |
| `xtx_bauen.py` | fetch, patch, build, assemble |
| branch `xtx-<version>` | Strata at that tag with the patch applied |

## Licence

MIT, as Strata. Strata is the work of Niko1221 and the Strata contributors; see `LICENSE`.
