# UGREEN iDX6011 Pro + eGPU dock + Radeon RX 7900 XTX, a 125B LLM on a NAS

**English** · [Deutsch](README.de.md) · <sub>Project: Liberbench</sub>

> [!TIP]
> **The short, illustrated version of this report: [faf.net/local-ai](https://faf.net/local-ai/)**
> One page with the setup, the charts and the key numbers. This README is the full version with every measurement and file.

A large language model, “Qwen3.8-Flash-Next” with 125 billion parameters, which can in principle be swapped at any time, runs locally – **strictly without any cloud support** – on a “UGREEN iDX6011 Pro” NAS with a “Radeon RX 7900 XTX” in an external dock instead of in a data centre. It answers in very good quality ([goal 1](#goal-1-smart)), very fast ([goal 2](#goal-2-fast)), in combination with a large context of at least 256,000 tokens ([goal 3](#goal-3-large-context)), and all that in very good German ([goal 4](#goal-4-good-german)) like cloud models, but is uncensored as well ([goal 5](#goal-5-uncensored)): no provider dictates and censors which answers are allowed and which are not. In addition, all communication is encrypted: e-mail, messaging, search engine queries and fetching web pages.

[Goal 6](#goal-6-continuously-tested-and-measured-improved-by-our-own-build): I measure every version of the software myself for performance, quality and time and speed it up with my own build; scripts and raw data are in this repository. Inference runs on [Strata](https://github.com/Niko1221/Strata) (ROCm/HIP) behind [llama-swap](https://github.com/mostlygeek/llama-swap), in my own build [strata-xtx](https://github.com/faf-net/strata-xtx).

Everything here was measured on my machine unless marked otherwise. This repository contains **no Strata code**,
only the build recipe, launch configs, UGOS fixes, helper scripts and benchmark tools.

**As of 22 Dec 2026:** In use is [strata-xtx](https://github.com/faf-net/strata-xtx) `0.2.35-xtx3`, a build of my own of Strata 0.2.35 that carries the [switches for prompt reading](docs/schalter.md) in its code, on UGOS Pro 1.21 with kernel 6.18.15. The newest version I tested is 0.2.37; the numbers on this page were measured on it. My build on 0.2.37 ran here for a few hours and passed every test, but it writes 5 to 8 % more slowly in chat than the one on 0.2.35, so I went back the same day. Since 0.2.35 I measure with the card at full power; in use it stays quiet. What each release brought is in [docs/releases.md](docs/releases.md).

In this report "own build" always means strata-xtx and "release" the unchanged Strata. The builds are named `<Strata version>-xtx<patch level>`; the number after xtx only goes up when my patch changes. In configs, scripts and file names the three versions of the model go by short names:

| Short name | Version | Used for |
|---|---|---|
| `liber` | Flash-Next 125B as IQ3_XXS with the refusals removed: the same weights, uncensored ([docs/steuervektor.md](docs/steuervektor.md)) | daily use, chat and agent |
| `faber` | the original as IQ3_XXS | first measurement and fallback |
| `velox` | the original in the smaller, faster IQ2_XS quantization | now only for comparison |

## What this is about

**Smart, uncensored and private: a large language model in your own home, no cloud.**

A language model with 125 billion parameters runs on a graphics card attached to the NAS from outside; model and documents stay at home. Only this size carries the five pillars 1 to 5, and goal 6 keeps them up with every new release. The same overview, with pictures, is on [faf.net/local-ai](https://faf.net/local-ai/#ueberblick).

<!-- zahlen:ziele -->
| | Goal | measured | in short | in detail |
|---|---|---|---|---|
| 1 | **Smart** | **96–98** of 102 tasks passed, in 6 runs each, both versions | my own task set of code, logic, facts and instructions | [How exact are the numbers?](#how-exact-are-the-numbers) |
| 2 | **Fast** | **0.3 s** to the first word, then up to **76 tokens/s** | one page of text in 1.8 s, ten pages in 5 s | [At a glance](#at-a-glance), [Two people at the same time](#two-people-at-the-same-time) |
| 3 | **Large context** | **256K** tokens; the hidden number found 7 of 7 times up to 250K | a book of more than 300 pages fits in at once | [Throughput vs context depth](#throughput-vs-context-depth-1k-to-248k) |
| 4 | **Good German** | **56** of 60 points, graded blind | Qwen4 reached only 38 to 44 in the same test and was ruled out for that reason | [Six alternatives](#six-alternatives-that-did-not-make-it) |
| 5 | **Uncensored** | **15** of 15 sensitive questions answered (the original: 11, plus 3 evasions, 1 refusal) | the same weights without the built-in refusals; this is the version in daily use | [docs/steuervektor.md](docs/steuervektor.md) |
| 6 | **Continuously tested and measured, improved by our own build** | **29** Strata releases, all on the same card; strata-xtx reads short texts 1.8 times as fast as the original, medium ones +23 %, long ones +35 % | only what passes every test goes into use | [Strata releases on this card](#strata-releases-on-this-card), [strata-xtx against the standard release](#strata-xtx-against-the-standard-release) |

**The NAS stays a NAS:** while the model writes, files come off the NAS at 1,174 instead of 1,175 MB/s, and a 4K video is converted alongside at least 5 times faster than real time ([The NAS at work while the model writes](#the-nas-at-work-while-the-model-writes)).
<!-- /zahlen:ziele -->

**Three limits:**

- **Memory is tight:** 3.9 to 7.7 GiB free with the model loaded ([where the memory goes](#how-long-a-long-prompt-takes-and-where-the-memory-goes)).
- **Waiting with very long prompts and for a second person:** 250,000 tokens take 78 s to the first word, a second person waits 6.2 s in the median, 8.0 s at most ([Two people at the same time](#two-people-at-the-same-time)).
- **Dock dropout:** with a model loaded the NAS reboots; mitigated, not solved ([Dock and link](#dock-and-link-what-you-need-to-know), followed by the biggest open risk).

### 1 to 6 ensure and enable:

**Day to day: chat, agent and images, nothing leaves the house unencrypted.** This is what everything above is for: laptop and phone talk to chat, agent and images at home and on the go, all on one card in your own house. The document archive asks the same model too.

![Chat, agent and images on one card, and nothing leaves the house unencrypted](bilder/aufbau-en.png)

- **Chat in the browser:** Open WebUI, with accounts, history, files and web search through an own SearXNG.
- **Agent:** Hermes Agent, in the browser or through a messenger, with tools, schedules and memory (Hindsight).
- **Messenger:** Signal, end-to-end encrypted; Telegram and Discord work too.
- **Images:** ComfyUI on the same card; the switch llama-swap swaps the models.
- **Coding:** OpenCode 2 as a service in the home network.
- **Workflows:** n8n on a schedule or by webhook, with the same language model.
- **Your own programs:** an API in the OpenAI format in the home network, no account with a provider.

## Foundation: A large language model in your own home

A language model with 125 billion parameters on a 24 GB card attached to the NAS, with no cloud. This is how it fits together, what it costs, and how the NAS stays a NAS.

The first measurement against Ollama (October 2026, Strata 0.1.44.1), which shows why I stayed with Strata, is in [docs/geschichte.md](docs/geschichte.md#the-first-measurement-against-ollama-october-2026); today's values on my own build are in the sections below (a 32,000-token prompt is read in about 10 s today).

### The combination

```
  UGREEN iDX6011 Pro      UGOS Pro 1.21 (Debian 12 base, kernel 6.18.15)
  │                       64 GB LPDDR5X · hybrid CPU (P- and E-cores) · 2× 10 GbE · 2× Thunderbolt 4
  │                       built-in Intel Arc iGPU → video transcoding, photo recognition
  │
  │  OCuLink, PCIe 4.0 x4 (host port caps at x4 / 16 GT/s ≈ 7.9 GB/s)
  ▼
  UGREEN LinkStation eGPU dock   own 850 W power supply
  └─ AMD Radeon RX 7900 XTX      24 GB VRAM, Navi 31 / gfx1100, x16 inside the dock
       └─ Strata (ROCm 7.10 from AMD's TheRock wheels), one model at a time via llama-swap
            └─ Qwen3.8-Flash-Next 125B MoE · IQ3_XXS (ISTA-DASLab) · int8 KV cache · MTP draft head · 256k
```

**Why a 125B model fits on a 24 GB card:** Flash-Next is a Mixture-of-Experts model; only a few experts run per
token. Strata keeps the frequently used experts in VRAM and the rest in system RAM, and computes missing experts
on the CPU instead of copying them over the x4 link. The iDX's fast LPDDR5X is what makes this work: with the model
loaded, 53–57 GiB of the 64 GB are in use. A dense 70B model on the same hardware is slow (measured: 2.7 T/s, see below), because
it has to read all weights for every token.

**Two GPUs, cleanly separated:** the Arc iGPU (`renderD128`) handles media, the XTX (`renderD129`) only runs
language models. Passing `/dev/dri` wholesale to a media container lets it grab the dock card; assign devices per
container. UGOS (1.21.1) lists the card under Control Panel → Hardware & Power → Dedicated graphics card; it runs in the mode "NAS" there, not "VM passthrough (VFIO)".

### How long a long prompt takes, and where the memory goes

![Time to first token from 4K to 250K](bilder/kontext-en.png)

Reading grows almost linearly with the prompt. In October 2026 (Strata 0.2.2) it took 5.5 s at 4K, 26 s at 32K, 1.8 min at 128K and 3.6 min at 250K. **With strata-xtx** (`0.2.37-xtx3`) on 22 Dec 2026 it takes 2.6 s at 4K, 6.6 s at 16K, 18.1 s at 65K, 37.0 s at 130K and 75 s at 248K. Compared with the unchanged release (needle test, the same prompt, the needle found every time; my own build on 22 Dec, the release on 4 Dec with engine 0.1.73, which reads as fast as the new one): 34 against 45 s at 128,000 tokens and 78 against 102 s at 250,000 tokens (the 0.2.20 release still took 73 and 175 s). Strata's conversation cache keeps an agent session from paying this again on every turn: in `strata_bench.py`'s agent run only 5 tokens per session are read twice.

![RAM and VRAM with the 125B model in daily use loaded](bilder/speicher-en.png)

With the uncensored version in daily use (`liber`, with image input) loaded and idle, the engine holds 43.5 GiB of the 62.3 GiB RAM (the expert weights that do not fit on the card and the conversation cache as it fills, at most 4.5 GiB and only while 1.5 GiB stay free), the NAS services and the kernel 10.9 GiB, and 8.0 GiB stay available. On the card the expert cache takes 13.6 GiB of 24 GiB, the MTP draft 1.1 GiB, everything else 8.6 GiB, 0.7 GiB stay free. The original (`faber`) keeps the K/V of the first 32K tokens in pinned RAM and has a conversation cache of 9 instead of 4.5 GiB: its engine holds 47.8 GiB and 4.6 GiB stay available, while its expert cache on the card gets 16.5 GiB. That is why the uncensored version, not the original, runs every day. Measured on 22 Dec 2026 on `0.2.37-xtx3` (`messen/daten/2026-12-22-strata-xtx-0.2.37/`). Since the first own build on 0.2.15 the engine has held practically the same amount; how much stays available depends on the other NAS services. The earlier measurements are in the data folders of the individual versions. With 64 GB RAM this is about the limit: a second large service next to it needs the conversation cache made smaller.

### A dense 70B model on the same card: 2.7 tokens/s

Llama 3.3 70B Instruct (Q4_K_M, 42.5 GB) with llama.cpp Vulkan, as many layers on the card as fit, the rest on the CPU, 8K context:

| Layers on the card | VRAM | Decode tok/s | NAS and dock | per 1,000 written tokens |
|---|---:|---:|---:|---:|
| 42 of 81 | 22.1 GiB | 2.69 | 138 W | 14.3 Wh |
| none (CPU only) | – | 1.44 | 101 W | 19.5 Wh |

With 40 and 38 layers on the card it was 2.58 and 2.48 tokens/s. The MoE model writes 24 times faster and needs about a tenth of the energy per token. A dense model touches all its weights for every token, and half of them sit behind the CPU here.

Two dense models that fit entirely into video memory (Qwen3.8-27B and Gemma 4 31B, both Q4) write at 37 tokens/s at 386 and 399 W: 2.9 and 3.0 Wh per 1,000 tokens, twice the 125B model.

### UGREEN's own model, with and without the dock

UGOS's AI console downloads Qwen3.5-35B-A3B (Q4_K_M, one 22.0 GB GGUF) and starts it by itself on the Arc iGPU with its own llama.cpp build (SYCL, 4 threads, 7 slots). I measured that running server through its Unix socket, then the same file CPU-only and on the XTX:

![UGREEN's built-in model as shipped, CPU only, and on the card in the dock](bilder/werksmodell-en.png)

| Path | Decode tok/s | Prompt tok/s | NAS and dock | per 1,000 written tokens |
|---|---:|---:|---:|---:|
| as shipped: UGOS server on the Arc iGPU (SYCL) | 10.3 | 559 | 78 W * | 2.1 Wh * |
| Arc iGPU, llama.cpp Vulkan | 10.2 | 191 | 64 W | 1.7 Wh |
| CPU only, llama.cpp, 6 threads | 15.5 | 79 | 97 W | 1.7 Wh |
| RX 7900 XTX in the dock, llama.cpp Vulkan | 114 | 2,977 | 288 W | 0.7 Wh |

\* calculated: this row was measured in the morning with the switch on the same UPS (185 W), 107.5 W are deducted, accurate to about ±10 W. It could not be re-measured because UGOS removes its SYCL runtime together with the model.

On the card the built-in model writes 11 times faster and reads five times faster than as shipped, at 0.7 instead of 2.1 Wh per 1,000 tokens. The CPU alone out-writes the iGPU server but reads a prompt seven times more slowly. Two limits: the CPU run had UGOS's copy loaded and idle next to it, and UGOS keeps its model in memory (about 27 GB), so it does not fit next to the 125B model; I removed it after the test. UGOS's second runtime (`llama-gpu`) is a CUDA build and does not start with an AMD card.

### Power

![Power per phase, and the MoE model against a dense 70B](bilder/betrieb-en.png)

Measured with the original (`faber`) on `0.2.34-xtx3` on 18 Dec 2026, at the UPS that feeds only the NAS and the dock (read over NUT, the first 45 s of each phase discarded), next to the card's own value from sysfs.

| Phase (`0.2.34-xtx3`) | NAS and dock | Card alone |
|---|---:|---:|
| Idle, no model loaded | 61 W | 21 W |
| Model loaded, resting | 61 W | 16 W |
| Writing, 72.8 tokens/s | 384 W | 231 W |
| Reading fresh 82K prompts, 3,386 tokens/s | 430 W | 296 W |

That is **1.5 Wh per 1,000 written tokens** for NAS and dock (1.2 Wh above idle) and 0.04 Wh per 1,000 tokens read (the release without the switches: 0.07 to 0.09 Wh, see the [comparison table of 18 Nov](docs/geschichte.md#what-the-faster-reading-costs-in-power-the-measurement-of-18-nov-2026)). Since 3 Dec only the NAS and the card's dock hang on this UPS. A loaded, resting model costs nothing measurable over the empty card. While reading, NAS and dock drew 430 W with the original and 494 W with the uncensored version, the card alone 296 and 300 W; the UPS reading varies more from run to run than the card's own. While writing the card drew 231 W, with the original and with the uncensored version alike.

| Version of the 125B model | State | Writing tok/s | NAS and dock | per 1,000 written tokens |
|---|---|---:|---:|---:|
| IQ3_XXS (`faber`) | `0.2.34-xtx3`, 18 Dec | 72.8 | 384 W | 1.5 Wh |
| IQ3_XXS, uncensored (`liber`) | `0.2.34-xtx3`, 18 Dec | 71.7 | 378 W | 1.5 Wh |
| IQ2_XS (`velox`) | release 0.2.14, 16 Nov | 71.9 | 341 W | 1.3 Wh |

The values of every earlier build are in its data folder (`messen/daten/<date>-strata-xtx-<version>/strom-*.json`): from 0.2.15 to 0.2.23 the two versions wrote at 64 to 75 tokens/s and drew 370 to 405 W. Runs that fell out of line were repeated; the first runs are kept beside the repeats.

### Quiet or full (29 Nov 2026)

My card runs with its core clock capped at 2,800 MHz and the voltage lowered by 100 mV ("quiet") instead of the driver default (about 3,050 MHz). I checked whether the full setting pays off with the model with control vector, alternating, three rounds each: reading shows no measurable difference (32K: 3,102 quiet against 3,054 tokens/s full, 128K: 3,598 against 3,586), and neither does writing afterwards (61.5 against 62.4 and 65.7 against 65.5 tokens/s; single runs scatter by more than 5 %). While writing continuously, though, the card draws about 40 W more at full (measured per minute, quiet for one minute only: 215 against 254 to 259 W, junction 71 against 76 to 78 °C). It is barely audible in either setting, only right next to it. So it stays on quiet. Raw data: [`messen/daten/2026-11-29-leise-max/`](messen/daten/2026-11-29-leise-max/).

### What the faster reading costs in power

The card draws 25 to 30 W more while reading with the switches, but with my own build the energy per token read is about half as high (0.03 to 0.05 against 0.070 to 0.087 Wh per 1,000 tokens), because reading is done a good twice as fast; the comparison of 18 Nov 2026 and the swings between days are in [docs/geschichte.md](docs/geschichte.md#what-the-faster-reading-costs-in-power-the-measurement-of-18-nov-2026).

### The NAS at work while the model writes

A 17.7 GB file downloaded from the NAS over HTTP at 1,175 MB/s without a model and at 1,174 MB/s while the model was writing; the receiver sat on the same network with 10 Gbit/s, which the transfer nearly filled. Transcoding a 4K HEVC clip to 1080p H.264 on the built-in Arc iGPU ran at 290 frames/s without a model and dropped to 156 to 245 frames/s while the model was writing and the download was running, in the slowest pass still five times playback speed. Decode stayed at 68 and 70 tokens/s (69 in the median when alone). With the uncensored version (`liber`): 1,175 and 1,168 MB/s, 216 to 245 frames/s, decode 62 and 65 tokens/s against 66 alone. Measured on 19 Nov 2026 on my own build with a fixed schedule (`messen/nebenlast.py`, `messen/daten/2026-11-19-strata-xtx-0.2.16/nebenlast.json`); the side load lasted only about 30 s and hit two requests each. On 16 Nov on the 0.2.14 release, with a workstation on 5 Gbit/s as the receiver, it was 591 and 586 MB/s and 241–244 frames/s; today's lower first transcoding value coincides with the download being twice as fast. Not measured: SMB.

## Goal 1: Smart

Measured with my own set of 102 tasks of code, facts, logic, instructions, tools and safety, and against smaller models and a model from the cloud.

### Is the big model worth it? The same tasks on both

UGREEN's Qwen3.5-35B-A3B fits entirely on the card (22.1 GB of VRAM with 128K context) and writes at 114 tokens/s, almost twice as fast as the 125B model. On my task set it still loses:

| | Flash-Next 125B (MoE, Strata) | Qwen3.5-35B-A3B (UGREEN's file, on the card) |
|---|---:|---:|
| **graded tasks passed (of 102)** | **98** | **90** |
| code | 15/15 | 12/15 |
| logic | 15/15 | 12/15 |
| following instructions | 15/15 | 13/15 |
| facts | 12/15 | 12/15 |
| tool calls | 20/20 | 20/20 |
| long context (32K, 100K) | 4/4 | 4/4 |
| safety | 17/18 | 17/18 |
| reasoning budget of 8,000 tokens used up, no answer | 0 | 9 |
| German, graded blind (of 60) | 47 | 37 |
| tokens written for all 114 tasks | 82,901 | 223,795 |
| time for all 114 tasks | 25 min | 37 min |

The small model thinks much longer: it writes 2.7 times as many tokens for the same tasks, so despite the higher speed the whole set takes 49 % longer, and in nine tasks it used up the reasoning budget without answering. With a larger budget some of those would probably pass; I did not measure that. What speaks for the small model: it leaves the RAM of the NAS free, where 53 to 57 of the 64 GB are taken with the 125B model. The 125B numbers are from 16 Nov on Strata 0.2.14 (same tasks); on 0.2.12 it passed 96 of 102 on 13 Nov. Its German grade is from the run on 0.2.12. German was graded blind by a language model that did not know which answer came from which model; a different grader than in the 14 Nov follow-up, so the scores are comparable within this table only. Data (counts only): `messen/daten/2026-11-15-betrieb/qualitaet.json`.

![Tasks passed out of 102: six local models and Sonnet 5.5 at two effort levels](bilder/cloud-vergleich-en.png)

The same task set against a cloud model, Sonnet 5.5 over the API at two effort levels; counts in `messen/daten/2026-11-16-cloud-vergleich/`.

### Does Strata cost quality? Strata vs llama.cpp on the same file

Same GGUF (Flash-Next IQ3_XXS), same fixed text set from Strata's `tools/quant_quality.py` (code, docs, English,
other languages, an agent transcript; 4,995 positions, teacher-forced). Strata through `quant_quality.py run`,
mainline llama.cpp (build 11610, Vulkan, experts on the CPU) position by position through `llama-server`
(`messen/qq_llamacpp.py`, same output format), compared with `messen/qq_vergleich.py`:

| Comparison | same top token | KL mean | KL median | KL p99 | Perplexity |
| --- | ---: | ---: | ---: | ---: | --- |
| llama.cpp vs Strata (experts on CPU) | **95.7 %** | 0.020 | 0.0017 | 0.27 | 4.009 vs 4.017 |
| llama.cpp vs Strata (experts on GPU) | 95.7 % | 0.020 | 0.0017 | 0.34 | 4.009 vs 4.019 |
| Strata CPU path vs Strata GPU path | 95.7 % | 0.018 | 0.0017 | 0.27 | – |

**Strata costs no measurable quality against llama.cpp:** the difference is as large as the one between Strata's
own CPU and GPU kernels, i.e. numerical noise. For scale, Strata's docs put IQ3_XXS against Q8_0 at 84.5 % and KL
0.20 – the quantization costs quality, the engine does not. Limits: perplexity over the 4,982 positions where
llama.cpp returned the exact value (target among its top 4,000); Strata's yardstick runs FP16 K/V without MTP
drafts, so the effect of int8 K/V is not covered; one text set.

### How exact are the numbers?

- **Speed:** median of three runs alternating with the release, each engine freshly loaded. Runs that fall out of line I repeat.
- **Quality:** Strata does not answer word for word the same, even at temperature 0. Six runs of the task set on the same build (`0.2.30-xtx3`) the same day gave **96 to 97 of 102 with the original and 96 to 98 with the uncensored version**; between two runs up to three tasks flip. On `0.2.29-xtx3` it was 96 to 98 for both. A difference of one or two points between releases is therefore not a finding. The range is observed, not computed ([counts](messen/daten/2026-12-13-strata-xtx-0.2.30/task-set-repeats.json)).
- **Approval:** a new release fails only if it scores more than one point below this range and a task that stayed stable in the repeats flips at the same time. The chain then runs the task set once more.
- **Thinking effort:** also counted are the tokens per run (86,000 to 110,000) and the answers that end at the 8,000-token limit (3 to 4 per run).
- **Measured or estimated:** every number in this report is measured unless it says "estimated"; the date and the raw data are given with it.

## Goal 2: Fast

How long you wait for the first word and how fast the model writes.

### At a glance

<!-- zahlen:blick -->
| | |
|---|---|
| Writing | 65 to 76 tokens/s, depending on the text: 76.4 in an agent run, 74.1 with short chat answers, 72–73 with long answers, 65–69 right after a fresh long prompt |
| Reading a prompt | **2,350–3,600 tokens/s from 16K on**: 18 s for 65K tokens, 1.2 to 1.3 min for 248K |
| Context | 256K, the needle was found 7 of 7 times up to 250K with both versions |
| Memory | 54–58 GiB of the 64 GB RAM in use, the 24 GB card is full |
| Power | 1.5 Wh per 1,000 tokens written; NAS and dock draw 378 to 384 W while writing, 59–61 W idle |
| Biggest risk | a dock dropout with a model loaded reboots the NAS (kernel bug, mitigated) |
<!-- /zahlen:blick -->

All values in this table are measured with strata-xtx. What the unchanged release does on the same card is in the [table above](#strata-xtx-against-the-standard-release).

### Cold start

From an unloaded card to the first token: median 20.5 s in five runs on `0.2.37-xtx3` on 22 Dec (19.5 to 23.5 s, 23.5 s with a cold disk). The uncensored version: median 21.6 s. On my earlier builds from 0.2.16 on it was 18.5 to 25.5 s, with single outliers up to 58.6 s, practically as long as on the 0.2.14 release (18.5–19.5 s). Dropping the page cache before the first run made hardly any difference (21.6 s on 19 Nov).

![The NAS keeps working while the model writes](bilder/parallel-en.png)

### Two people at the same time

`messen/zwei.py` runs one conversation of five questions alone, then two conversations at once on the same model, then two people alternating between two different models:

| | Wait for the first word (median) | Decode tok/s (median) |
|---|---:|---:|
| one person alone | 0.2 s | 76.3 |
| two at once, person A | 6.6 s | 70.3 |
| two at once, person B | 6.8 s | 75.5 |
| alternating between two models | 19.5 s | – |

Strata answers one request after the other: the second person waits until the first answer is finished, 6.1 s in the median and 8.6 s at most with answers of up to 400 tokens (measured on faber), and then gets the full speed. If two people use two different models, the card reloads on every change, about 20 s each time. For shared use, one model for everyone. Measured on 22 Dec 2026 on `0.2.37-xtx3`: the two waited 6.1 and 6.2 s in the median; a model change took 17.7 to 24.4 s. On 29 Nov a model change once took 49 and once 69 s: the engine then read the model's 40 GiB from disk at 1.5 instead of 8.4 GiB/s, because the other model had pushed them out of the page cache – 62 GiB of RAM do not hold both. On the 0.2.14 release the second person waited 9.5 s.

Scripts: `messen/betrieb.py`, `messen/dicht70.py`, `messen/werksmodell.py`, `messen/transkodieren.sh`, `messen/zwei.py`. Raw data: `messen/daten/2026-12-22-strata-xtx-0.2.37/` (`0.2.37-xtx3`), `messen/daten/2026-12-19-strata-xtx-0.2.35/` (`0.2.35-xtx3`), `messen/daten/2026-12-18-strata-xtx-0.2.34/` (`0.2.34-xtx3`), `messen/daten/2026-12-16-strata-xtx-0.2.33/` (`0.2.33-xtx3`), `messen/daten/2026-12-16-strata-xtx-0.2.32/` (`0.2.32-xtx3`), `messen/daten/2026-12-14-strata-xtx-0.2.31/` (`0.2.31-xtx3`), `messen/daten/2026-12-13-strata-xtx-0.2.30/` (`0.2.30-xtx3`), `messen/daten/2026-12-08-strata-xtx-0.2.29/` (`0.2.29-xtx3`), `messen/daten/2026-12-05-strata-xtx-0.2.28/` (`0.2.28-xtx3`), `messen/daten/2026-12-04-strata-xtx-0.2.25/` (`0.2.25-xtx3`), `messen/daten/2026-11-29-strata-xtx-0.2.23/` (`0.2.23-xtx3`), `messen/daten/2026-11-26-strata-xtx-0.2.22/` (`0.2.22-xtx3`), `messen/daten/2026-11-24-strata-xtx-0.2.21/` (`0.2.21-xtx3`), `messen/daten/2026-11-23-strata-xtx-0.2.20/` (`0.2.20-xtx3`), `messen/daten/2026-11-22-strata-xtx-0.2.19/` (`0.2.19-xtx3`), `messen/daten/2026-11-22-strata-xtx-0.2.18/` (own build on 0.2.18), `messen/daten/2026-11-21-strata-xtx-0.2.17/` (own build on 0.2.17), `messen/daten/2026-11-19-strata-xtx-0.2.16/` (own build on 0.2.16, with the load test), `messen/daten/2026-11-18-strata-xtx/` (own build on 0.2.15), `messen/daten/2026-11-16-betrieb/` (release 0.2.14) and `messen/daten/2026-11-15-betrieb/`.

## Goal 3: Large context

256K tokens fit in at once, a book of more than 300 pages. What matters is whether the model still finds what it is looking for, and how fast it reads that much.

### Throughput vs context depth (1K to 248K)

One fresh prompt per run, then 256 new tokens; engine timings, median of 2–3 runs. My own build
`0.2.37-xtx3` was measured on 22 Dec 2026 with the card at full power (`messen/daten/tiefe-20261222-0.2.37.jsonl`), the 0.2.14 release on 16 Nov 2026 with the same production config
(`messen/daten/tiefe-20261116.jsonl`). "Without MTP head" is the release with `--mtp` removed (a native pack still
needs `--spec`, but gets almost no drafts).

![Decode and prefill vs context depth](bilder/tiefe-en.png)

| Prompt tokens | Decode **strata-xtx** | Decode release 0.2.14 | Decode release 0.2.14 without MTP head | Prefill **strata-xtx** | Prefill release 0.2.14 | Prefill release 0.2.14 without MTP head | MTP acceptance (release 0.2.14) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 995 | 68.8 | 58.3 | 43.3 | 736 | 468 | 486 | 41 % |
| 4,069 | 68.6 | 59.4 | 45.1 | 1,540 | 803 | 841 | 45 % |
| 16,251 | 67.4 | 58.5 | 44.2 | 2,447 | 1,365 | 1,468 | 47 % |
| 65,027 | 66.9 | 57.2 | 45.4 | **3,594** | 1,362 | 1,431 | 50 % |
| 129,846 | 66.2 | 54.9 | 45.0 | **3,507** | 1,324 | 1,373 | 52 % |
| 248,162 | 65.0 | 51.2 | 42.7 | **3,327** | 1,216 | 1,234 | 41 % |

strata-xtx was measured as `0.2.37-xtx3` on 22 Dec, the release here is 0.2.14 of 16 Nov: there is no depth series with the 0.2.37 release; the comparison on the same base and the same day is in the [table at the top](#strata-xtx-against-the-standard-release). The prompt tokens are those of the own build's run. The uncensored version (`liber`) reads 611 / 1,315 / 2,393 / 3,567 / 3,588 / 3,285 tokens/s on my own build and writes 58.6 / 60.3 / 61.6 / 57.0 / 65.4 / 64.8 tokens/s at the same six depths. Without the MTP head my own build reads equally fast (815 to 3,611 tokens/s) and writes 53.6 / 53.3 / 53.6 / 53.4 / 53.1 / 49.5 tokens/s; so from 16K on the head adds 25 to 31 % to decode, and 46–53 % of its drafts are accepted. Against the depth series of my earlier builds (one file per version in `messen/daten/tiefe-*.jsonl`) reading stays within a few per cent; decode moves between days by more than between versions.

My own build reads 1.6 to 2.7 times as fast as the release at every depth, at 2,450–3,600 tok/s from 16K on. In this series it decodes at 65–69 tok/s, the release on 16 Nov at 51–59 tok/s; most of that gap is the scatter between days: alternating directly on 22 Dec, release and own build decode at 74.0 and 74.1 tok/s in chat and at 80.6 and 76.4 tok/s in an agent run (see [Strata releases](#strata-releases-on-this-card)). On the release decode drops little with depth (58 → 51 tok/s
with MTP), MTP adds 20–35 % at every depth there, prefill stays at 1,210–1,470 tok/s from 16K on, over the x4 link. The comparison with the first run of 17 Oct on 0.1.44.1 is in [docs/geschichte.md](docs/geschichte.md#throughput-vs-context-depth-the-first-run-of-17-oct-2026). **Recall** (Strata's `needle_bench.py`, 22 Dec 2026 on `0.2.37-xtx3`): the code word was found
every time at 32K and 128K at depths of 10, 50 and 90 % and at 250K at a depth of 50 %, by the original and by the uncensored version, 7 of 7 each (`messen/daten/2026-12-22-strata-xtx-0.2.37/needles-*.json`).

![MTP acceptance vs context depth](bilder/mtp-annahme-en.png)

## Goal 4: Good German

German is a hard criterion: a model that is weak here does not qualify, however fast it is.

### Six alternatives that did not make it

Two bigger quants and four other models or versions ran on the same card from 20 Nov to 5 Dec 2026. None replaces the 125B model as IQ3_XXS, which passes 95 to 98 of 102 tasks. In the quant comparison of 20/21 Nov (Strata 0.2.17) it wrote at about 61 tokens/s; on Strata 0.2.25 long answers come at about 73. Setup, numbers and raw data are in the README of each data folder.

> [!IMPORTANT]
> **What every alternative is measured against:** a model only qualifies here if its **German is excellent**, it holds **256K of context** and it runs as an **uncensored version**. Speed alone is not enough.

> [!WARNING]
> **Qwen4-35B-A3B is clearly worse in German than Flash-Next 125B (Qwen3.8).** In a blind comparison of twelve German tasks Flash-Next scored **56 of 60** points, Qwen4 only **38 to 44**, also in the larger quantizations Q4_K_M (43) and Q8_0 (44). Typical were English and wrongly formed words. Qwen4 decodes faster at 84 to 94 tokens/s and passes a similar number of tasks, but fails the first criterion. [Measurement and method](messen/daten/2026-12-04-qwen4-35b-a3b/README.md)

| Candidate | Writing | Why not | Details |
|---|---:|---|---|
| Quant UD-IQ4_XS (93.7 GB), part of the experts from the NVMe | 44–46 tokens/s | passes one task fewer (within the run-to-run spread) and leaves only 2.3 GiB of RAM available | [NVMe streaming](messen/daten/2026-11-21-nvme-streaming/README.md) |
| Quant UD-Q4_K_XL (111 GB) | 24 tokens/s | reads 21 to 23 GB from the NVMe for every answer of 900 tokens, 2.3 GiB of RAM available | [NVMe streaming](messen/daten/2026-11-21-nvme-streaming/README.md) |
| Tencent Hy4-Flash, 220 billion parameters | 12.7–13.4 tokens/s (7.0–7.5 on Strata 0.2.18) | a fifth of the speed; censored, takes no control vector; quality not measured | [Hy4-Flash](messen/daten/2026-11-22-hy4-flash/README.md) · [re-test on 0.2.20](messen/daten/2026-11-23-hy4-0.2.20/README.md) |
| Uncensored Flash-Next from OrcaRouter (IQ3_XXS, 85 GB) | 5–10 % slower | 89 instead of 97 of 102 tasks, losing mostly on tool calls and safety; needs a RAM budget | [OrcaRouter](messen/daten/2026-11-23-orcarouter/README.md) |
| Inkling 2 Mini from Thinking Machines | about 75 tokens/s up to 256K on 0.2.25 (on 0.2.20 9.5 with long prompts) | weaker in German (blind comparison: 3 wins against 6); 96 tasks on 0.2.25, as many as the 125B model | [on 0.2.19/0.2.20](messen/daten/2026-11-23-inkling-2-mini/README.md) · [on 0.2.25](messen/daten/2026-12-04-inkling-0.2.25/README.md) |
| Qwen4-35B-A3B at 256K context (Heretic and original; IQ4_XS, Q4_K_M, Q8_0; llama.cpp and Strata 0.2.27) | 84–94 tokens/s as IQ4_XS | clearly weaker in German: 38 to 44 against 56 of 60 points in a blind comparison, as Q4_K_M and Q8_0 too, English and wrongly formed words; reads 200,000 tokens in 91 s on Strata 0.2.27 and 201 s on llama.cpp instead of 60 s; level on the task set (94 to 99) | [Qwen4](messen/daten/2026-12-04-qwen4-35b-a3b/README.md) |

![Qwen4-35B-A3B against Flash-Next at 256K](bilder/qwen4-en.png)

## Goal 5: Uncensored

In daily use runs the uncensored version `liber`: the same weights as the original, only without the built-in refusals. Of 15 tasks that models often refuse it answers all 15, the original 11; it evaded three times and refused once. No provider dictates which answers are allowed and which are not. What this means, what it costs and how the agent is secured: [docs/steuervektor.md](docs/steuervektor.md).

## Goal 6: Continuously tested and measured, improved by our own build

Every new Strata release is measured on the day it comes out; the own build strata-xtx reads prompts faster than the original.

### Strata releases on this card

**Every Strata release since 0.2.0-beta except 0.2.36 is tested here, 29 releases up to 0.2.37.** Since 3 Dec 2026 every new release goes through my test chain on the day it comes out, without me stepping in, and goes into use only if everything is green:

| Stage | What is checked |
|---|---|
| Packages | checksums of the release packages |
| Build | my patch on the new source, giving the own build strata-xtx |
| Against the build in use | reading 4K to 128K, decode, image input, tool call and control vector, both versions |
| Task set | 102 tasks (code, facts, logic, instructions, tools, safety), both versions, plus a prompt of 248,000 tokens |
| Self-rescue | a forced engine fault; the server has to catch itself |
| Continuous load | 90 minutes of mixed requests with hidden numbers |
| Comparison block | previous and new release and my build, each loaded fresh five times, in the format of the release notes |
| Switch-over | only if everything is green, then an acceptance test and a full re-measurement |

The chart shows the speed of every release, measured with the identical run config and only engine and control swapped. The diamonds show my own build, which has been in use since 18 Nov 2026, measured alternating with the release; the open red diamond at 0.2.19 shows where reading would have landed without `0.2.19-xtx3`. 0.2.26 and 0.2.27 have no speed run of their own because they keep the engine of 0.2.25 for this model. Two caveats: the chart shows speed, not quality (for that see [How exact are the numbers?](#how-exact-are-the-numbers)), and values move more between two days than between two releases.

![Strata releases on the same card](bilder/versionen-en.png)

The two latest releases; all earlier ones with tables and raw data in [docs/releases.md](docs/releases.md):

| Release | Date | Result on this card | Reported to Strata |
|---|---|---|---|
| 0.2.34 | 18 Dec | tested as a release (engine 0.1.84, control 0.1.84); reading 846 / 2,005 / 2,422 tokens/s at 4K / 16K / 32K (release 0.2.33: 835 / 1,993 / 2,329); in the format of the release notes prose 65.5 against 64.8, document 68.0 against 66.5 tokens/s for 0.2.33 (uncensored version); again a new engine for the card, faster on the RX 7900 class according to the release notes, here as fast as 0.2.33; besides, Qwen4 on the main engine on every AMD card and the Radeon 890M | – |
| own build strata-xtx `0.2.34-xtx3` | 18 Dec | **in production** from 18 Dec, 15:16, to 19 Dec, 19:39, switched over by my release chain; reads **1,701 / 2,532 / 3,243** tokens/s at 4K / 16K / 32K (release 0.2.34 in the same runs: 846 / 2,005 / 2,422), decodes at 81.2 instead of 69.8 tokens/s in chat; the task set's prompt of 247,954 tokens in 71 to 72 s; task set 98 (original) and 98 (uncensored version); 90 minutes of continuous load without an error; self-rescue checked with the uncensored version ([docs/releases.md](docs/releases.md)) | – |
| 0.2.35 | 19 Dec | tested as a release (engine 0.1.84 from the 0.2.34 package, control 0.1.85); reading 848 / 2,009 / 2,435 tokens/s at 4K / 16K / 32K (release 0.2.34: 846 / 2,005 / 2,422); in the format of the release notes at full power prose 66.4 against 67.1, document 70.1 against 70.7 tokens/s for 0.2.34 (uncensored version); no new engine package for the card, the focus according to the release notes is Qwen4, as fast as before for this model | – |
| own build strata-xtx `0.2.35-xtx3` | 19 Dec | **in production, current** (since 19 Dec, 19:39; `0.2.37-xtx3` in between on 22 Dec from 07:11 to 14:47); built from the 0.2.35 source (engine 0.1.85); at full power reads **1,695 / 2,534 / 3,212** tokens/s at 4K / 16K / 32K (release 0.2.35 in the same runs: 846 / 1,999 / 2,425), decodes at 81.6 instead of 74.4 tokens/s in chat; the task set's 247,954-token prompt in 73 to 74 s; task set 98 (original) and 97 (uncensored version); 90 minutes of continuous load without an error; self-rescue checked with the uncensored version ([docs/releases.md](docs/releases.md)) | – |
| 0.2.37 | 22 Dec | tested as a release (engine 0.1.84 from the 0.2.34 package, control 0.1.89); reading 850 / 2,005 / 2,399 tokens/s at 4K / 16K / 32K (release 0.2.35: 848 / 2,009 / 2,435); in the format of the release notes at full power prose 66.9 against 65.8, document 71.6 against 68.2 tokens/s for 0.2.35 (uncensored version); no new engine package for the card, the focus according to the release notes is Qwen4 | – |
| own build strata-xtx **`0.2.37-xtx3`** | 22 Dec | in production on 22 Dec from 07:11 to 14:47, then back to `0.2.35-xtx3` because of the slower writing; built from the 0.2.37 source (engine 0.1.89); at full power reads **1,548 / 2,451 / 3,220** tokens/s at 4K / 16K / 32K (release 0.2.37 in the same runs: 846 / 1,998 / 2,389), decodes at 74.1 tokens/s in chat like the release (74.0) and more slowly than my previous build; the task set's 247,954-token prompt in 73 to 74 s; task set 96 (original) and 98 (uncensored version); 90 minutes of continuous load without an error; self-rescue checked with the uncensored version ([docs/releases.md](docs/releases.md)) | – |

### strata-xtx against the standard release

What runs here is not the Strata release but my own build [strata-xtx](https://github.com/faf-net/strata-xtx): the same Strata with a small patch that, on this card, turns on by itself what speeds up prompt reading. What that brings over the unchanged release, both on the newest version I tested, Strata 0.2.37, and measured on the same machine on 22 Dec 2026, the card at full power:

<!-- zahlen:vergleich -->
| | Release 0.2.37 | **strata-xtx** `0.2.37-xtx3` |
|---|---:|---:|
| Reading a prompt, 4K | 846 tokens/s | **1,548 tokens/s** (1.8×) |
| Reading a prompt, 16K | 1,998 tokens/s | **2,451 tokens/s** (1.2×) |
| Reading a prompt, 32K | 2,389 tokens/s | **3,220 tokens/s** (1.3×) |
| Wait for the first word, prompt of 128,000 tokens | 45 s | **34 s** |
| Wait for the first word, prompt of 250,000 tokens | 102 s | **78 s** |
| Decode in chat | 74.0 tokens/s | 74.1 tokens/s |
| Decode in an agent run | 80.6 tokens/s | 76.4 tokens/s |
| Quality, my own task set (102 tasks) | same (compared on 0.2.16) | 96–98 in 6 runs each, both versions |
| Memory, cold start | same | same |
<!-- /zahlen:vergleich -->

- **Reading:** `tools/strata_bench.py --long`, median of three alternating runs, since 0.2.35 with the card at full power. **Wait:** `tools/needle_bench.py` with the original, the hidden number found every time. The 0.2.37 release has no new engine package for the card; it keeps engine 0.1.84 from 0.2.34, with control 0.1.89; my own build is built from the 0.2.37 source (engine 0.1.89). I did not repeat the needle test of the release: the 45 and 102 s are from 4 Dec with engine 0.1.73; today's engine reads at least as fast in the quiet run (850 / 2,005 / 2,399 against 835 / 1,993 / 2,329 tokens/s with 0.2.33).
- **Decode:** On 0.2.35 my own build still wrote 10 to 12 % faster than the release, on 0.2.37 no longer. Measured directly against each other on 22 Dec 2026, three alternating runs each, `0.2.37-xtx3` writes more slowly than `0.2.35-xtx3` in chat: 72.3 against 75.7 tokens/s with the uncensored version, 72.5 against 78.9 with the original ([docs/releases.md](docs/releases.md)). I do not know the cause yet; that is why `0.2.35-xtx3` runs here again.
- **Quality:** on 0.2.37 96 with the original and 98 with the uncensored version, on 0.2.35 98 with the original and 97 with the uncensored version, on 0.2.34 98 each, on 0.2.33, 0.2.32 and 0.2.31 97 of 102 with the original and with the uncensored version alike; on 0.2.30 96 to 97 with the original and 96 to 98 with the uncensored version, in six runs each, and on 0.2.29 96 to 98 for both ([How exact are the numbers?](#how-exact-are-the-numbers)). Across my builds on 0.2.15 to 0.2.37 both land at 95 to 98 depending on the run, and on the unchanged 0.2.16 release it was the same. Counts re-graded on 3 Dec 2026 ([why](docs/releases.md#correction-3-dec-2026-re-graded-task-counts)).
- **Memory and cold start** are compared against the 0.2.14 release of 16 Nov; I did not measure either separately for the 0.2.37 release.
- **The price:** the answers are not bit for bit the same, and the card draws 25 to 30 W more while reading. Because reading takes half as long, the energy per token read is still about half as high.

![Release 0.2.37 against strata-xtx 0.2.37-xtx3: reading at 4K, 16K and 32K, waiting time at 128K and 250K tokens, decode in chat and in an agent run](bilder/eigenbau-en.png)

What my own build does differently, how it is checked and how it came about: [section below](#my-own-build-strata-xtx-the-prompt-reading-switches-in-the-code). Further down, every speed figure says whether it was measured with strata-xtx or with a release.

### My own build strata-xtx: the prompt-reading switches in the code

Strata's engine ships with switches (environment variables) for reading the prompt that stay off on the RX 7900 XTX, because several of them change the rounding. On newer cards Strata turns comparable ones on by itself. My own build [strata-xtx](https://github.com/faf-net/strata-xtx) does the same for exactly one case: Linux, a single visible graphics card, and that card a discrete gfx1100 one. The patch is small, about 215 lines in five files; everything else is unchanged Strata.

- **What it turns on:** a table of 28 switches. The engine newly sets 27 of them, one is already on in the release. On top, a bare `--prefill auto` may take chunks of up to 32,768 tokens; since `0.2.19-xtx3` the table also holds Strata's own switch `STRATA_GFX11_CHUNK=1` for this, because otherwise 0.2.19 holds the big chunks back behind a RAM guard ([docs/releases.md](docs/releases.md)). In the run config, `env` only holds the hipBLASLt table (`STRATA_HIPBLASLT_TUNING`) and no switch for prompt reading any more.
- **Who wins:** a switch I set myself is never overwritten. `STRATA_GFX1100_DEFAULTS=0` turns the whole table off; the engine then reads like the release (measured on 0.2.19: 1,511 instead of 2,537 tokens/s at 16K, 1,430 instead of 3,433 at 58K).
- **Self-rescue:** if the engine reports non-finite values and Strata's own second attempt does not help, the server starts it once more without the table and carries on in the slower mode. Since `0.2.19-xtx3` the restart also turns off Strata's own RDNA3 defaults (`STRATA_GFX11_DEFAULTS=0`). Checked with Strata's fault injection, with both versions on 0.2.17 and with the uncensored version on 0.2.18 and 0.2.19: the request that triggers it ends with an error itself (HTTP 503), then one restart, the following requests answered, a 16K prompt read at about 1,300 tokens/s afterwards, the number found.
- **What I checked before adopting it (`0.2.37-xtx3`, 22 Dec 2026, card at full power):** speed against the build in use (`0.2.35-xtx3`: reading 16K to 128K 1 to 4 % faster with the uncensored version) and, before the switch-over, alternating with the unchanged 0.2.35 and 0.2.37 packages in the format of the release notes; the numbers are in the [table at the top](#strata-xtx-against-the-standard-release) and in [docs/releases.md](docs/releases.md). The task set scores 96 of 102 with the original and 98 with the uncensored version; on `0.2.30-xtx3` it was 96 to 97 and 96 to 98 in six runs on one day (across my builds on 0.2.15 to 0.2.37 both land at 95 to 98 depending on the run, and 97 on the unchanged 0.2.16 release); both read the 247,954-token prompt in 72.6 to 74.0 s. In five repeats each on 0.2.16, the model passed two of the tasks sometimes and sometimes not on own build and release alike, so the scores move by one or two between runs. 90 minutes of continuous load ran without an error (1,421 requests, 203 of 203 hidden numbers found, not a single non-finite value in the log, available RAM never below 2.6 GiB). Tool calls, image input and the control vector work as on the release. Self-rescue is checked with the uncensored version.
- **Price:** the answers are not bit for bit the same as without the table, and the card draws 25 to 30 W more while reading (see [Power](#what-the-faster-reading-costs-in-power)).

I test every new Strata release unchanged first, then build my own build on it, and switch over only when the checks have passed with both versions. Build path, patch and the patched source per release are in the [strata-xtx](https://github.com/faf-net/strata-xtx) repository; how it came about is in [docs/schalter.md](docs/schalter.md). The first measurement of the 28 switches on the 0.2.14 release (17/18 Nov 2026) is in [docs/geschichte.md](docs/geschichte.md#how-it-came-about-28-environment-switches-on-the-0214-release-1718-nov-2026).

### Strata settings that measurably matter

| Setting | Value | Effect |
|---|---|---|
| `--pcie-frac` | 0 | the CPU computes missing experts instead of copying them over x4; no speed loss, spares the link |
| `--kv` | int8 | halves the KV cache, 256k context fits |
| `--max-context` | 262144 | the trained maximum; **strata-xtx reads 250,000 tokens in 78 s**, the release in 102 s (measured on 4 Dec 2026 with engine 0.1.73) |
| `--mtp` | MTP draft head | draft tokens speed up writing |
| `--conversation-cache-mib` | 4608 | parks a session of up to ~120,000 tokens while another request runs (parked in 0.16 s, restored in 0.06 s) |
| `STRATA_HIPBLASLT_TUNING` | `tools/hip/gfx1100-hipblaslt-100200.txt` | must match the hipBLASLt version, otherwise prompt reading is ~45 % slower |
| Quantization | IQ3_XXS instead of IQ3_S | 53 instead of 60 GiB RAM for the engine (measured in October 2026); IQ3_S leaves no room for other NAS services |
| Own build [strata-xtx](https://github.com/faf-net/strata-xtx) instead of the release engine | not a setting: the engine turns its prompt-reading switches on by itself | reading at 4K / 16K / 32K **1,548 / 2,451 / 3,220** instead of 846 / 1,998 / 2,389 tokens/s (release 0.2.37), decode in chat the same, 5 % slower in an agent run, the same task-set score; the run config no longer holds a switch for this ([section below](#my-own-build-strata-xtx-the-prompt-reading-switches-in-the-code)) |

`--pool-workers` only applied up to 0.2.0; the row and the measurement are in [docs/geschichte.md](docs/geschichte.md#--pool-workers-up-to-020).

## Result: Day to day

What goals 1 to 6 make possible: chat, agent, images and a document archive on one card, all communication encrypted.

### Running an agent (Hermes) on top

- Set `context_length` per model in the agent (256k), otherwise it assumes a smaller window.
- `sendLoadingState: false` in llama-swap, otherwise loading notices end up in the reasoning part of the answer.
- With high reasoning effort always set a token budget; on hard coding tasks the model can otherwise think
  forever.
- If a second request (e.g. a command reviewer) runs alongside, each one evicts the conversation cache and every
  long session gets re-read. Strata's conversation parking (`--conversation-cache-*`) solves that.

**Dense models on the same card, and how to make the agent invent less (14 Nov 2026).** In my own probe, four rules in the system prompt raise the share of made-up things a model recognises from 41–72 % to 89–99 %; for announced steps without a tool the rules are not enough, hence three layers:

![Three layers against made-up answers, and what each one catches](bilder/schichten-en.png)

**Counter-check with public question sets (15/16 Nov 2026): one short rule is enough against things that sound foreign, not for commands.** Since 16 Nov 2026 my agent runs with the basic rule plus one sentence for commands, options and place names: it recognises 104 of 120 made-up things and answers 91 of 150 medium questions right.

![Counter-check: made-up things treated as real, and the price on real questions, per rule](bilder/gegenprobe-en.png)

The measurements, the rules in their wording and the checker plugin: [docs/agent.md](docs/agent.md).

**The agent's memory (29 Nov 2026):** a Hindsight query takes 2.6 instead of about 40 seconds since the reranker runs as a separate llama.cpp service on the iDX's built-in Intel graphics; measurement, traps and Compose excerpt: [docs/gedaechtnis.md](docs/gedaechtnis.md).

**The agent can use any of the models, including an uncensored one.** `liber` is the same 125B model with its refusals removed by a steering vector (abliteration); there is no filter left, the responsibility lies with whoever runs it. How it works, the config, all numbers and what you take on: [docs/steuervektor.md](docs/steuervektor.md).

### Pictures on the same card: ComfyUI through llama-swap

Since 23 Oct the XTX also makes pictures. ComfyUI runs as one more model in llama-swap, so the card holds either the chat model or the picture models, never both, and llama-swap swaps them on demand. llama-swap has a ready entry point for this: a model named exactly `comfyui_auto` is served under `/comfyui/`, and the open browser tab's websocket neither loads the model nor keeps it loaded. The entry is in `konfig/comfyui/llama-swap-comfyui.yaml` (image `yanwk/comfyui-boot:rocm`, ROCm 7.2, PyTorch 2.13, ComfyUI 0.42.1); it starts in about 20 s.

![Seconds per picture for four models](bilder/bildmodelle-en.png)

Models, seconds per picture, what I learned on gfx1100 and the image backend for the agent: [docs/comfyui.md](docs/comfyui.md).

### Documents: Paperless-ngx asks the same model

Since 12 Dec 2026 Paperless-ngx runs in the home network as the archive for PDFs from the scanner and from mail: it recognises the text, sorts by sender and type and makes everything searchable. For suggested titles and assignments and for questions about your own documents it asks Flash-Next through llama-swap; one suggestion takes one to two minutes. Documents and text stay in the house.

## Limits

Three things limit the goals: tight memory, waiting with very long prompts and for a second person, and the dock dropout.

### Dock and link: what you need to know

- **OCuLink is not hot-pluggable.** Switch the dock on first, then start the NAS. The card is only detected at
  boot. This cost me an evening; UGREEN confirmed it when asked.
- **Use one cable.** With OCuLink and Thunderbolt connected at the same time, nothing was detected.
- **x4, not x16.** The host port reports `LnkCap` x4 at 16 GT/s. Irrelevant for inference, noticeable when loading
  large models.
- **No power control on the port** (`PwrCtrl-`). The OS cannot power-cycle the dock; `/sys/bus/pci/slots/*/power`
  only retrains the link. After some dropouts the card came back on its own after 22–47 s (which looks like the
  dock restarting); after another it stayed gone until the next reboot.
- **Dropouts (cause still under investigation):** each starts with PCIe receiver errors, followed 50 ms later by
  "Link Down", with the card idle and cool. In 5 of 7 events the 10 GbE NIC on a different PCIe branch lost its
  link at the same moment, which points to an electrical disturbance rather than the card. Not caused by the UPS's eco mode (off); the weekly battery self-test of the UPS, however, is behind the Wednesday series (see below).
- **PCIe quirk:** after one dropout the kernel clamped the link to 2.5 GT/s and failed to retrain. The fix
  ("Always lift 2.5GT/s restriction") is in 6.18.39; UGOS ships 6.18.15.

The disturbances turned out to follow two weekly clocks, and one of them is the UPS testing its battery. The whole investigation, with the capture script: [docs/dock.md](docs/dock.md). In ten weeks of logging there were 23 disturbances, the card dropped off the bus on three days, and no dropout rebooted the NAS.

**After the move: errors on touch (28/29 Nov 2026).** At the end of November the NAS moved to my study. Since the reboot there, the port to the dock has reported eight corrected transmission errors in five bursts (RxErr, three times with BadTLP); no dropout, and the card itself and all other ports stayed at zero. Every burst fell into a moment when I was handling the NAS, the cable or the cabinet, and at the last one I felt an electrostatic discharge (room air at 33 to 36 % humidity). In the twelve hours between the fourth and the fifth burst, with several measurement series on the card, no error was added. Static discharge on touch is therefore the likely path; it is attributed by time only, and there is no deliberate touch test yet. Data: [`messen/daten/2026-11-29-dock-aer/`](messen/daten/2026-11-29-dock-aer/).

### The biggest open risk: a dock dropout reboots the NAS

If the dock drops while a ROCm model is loaded, `amdgpu` under kernel 6.18 tears down the compute queues while
they are still in use (`kfd_device_queue_manager.c … uninitialize`), and a kernel oops follows. UGOS sets
`kernel.panic_on_oops=1` and `kernel.panic=3`, so the whole NAS restarts three seconds later. Reproduced three
times. Fixed upstream in Linux `6cca686dfce7` (7.0) and `81665e35f143` (7.1).

**My mitigation:** llama-swap unloads the model after 60 minutes idle (`globalTTL: 3600`). With no model loaded,
the iDX survives a dropout; the card is then gone until the next reboot.

**Still present in UGOS 1.21 (tested 2 Nov 2026)**, the kernel is still 6.18.15; the re-test up to the kernel panic is described in [docs/geschichte.md](docs/geschichte.md#dock-dropout-on-ugos-121-the-re-test-of-2-nov-2026).

## Appendix: technology

Rebuilding, running, building, and the files in this repository.

### Where to find what

- **Is it worth it?** [Foundation](#foundation-a-large-language-model-in-your-own-home) and [Strata releases on this card](#strata-releases-on-this-card)
- **What runs today?** [strata-xtx against the standard release](#strata-xtx-against-the-standard-release) in numbers, [my own build in detail](#my-own-build-strata-xtx-the-prompt-reading-switches-in-the-code) and [the overview of all releases](#strata-releases-on-this-card)
- **How do I rebuild it?** [Run](#run), [Docker image](#full-speed-in-the-docker-image), [What I had to change on UGOS](#what-i-had-to-change-on-ugos), [Build](#build)
- **What can go wrong?** [Dock and link](#dock-and-link-what-you-need-to-know) and [the biggest open risk](#the-biggest-open-risk-a-dock-dropout-reboots-the-nas)
- **Going deeper:** [every release in detail](docs/releases.md) · [my own build strata-xtx and the switches it grew out of](docs/schalter.md) · [the dock disturbances and their two weekly clocks](docs/dock.md) · [making the agent invent less](docs/agent.md) · [pictures with ComfyUI](docs/comfyui.md) · [earlier measurements and derivations](docs/geschichte.md)

### Run

Strata's `setup.py` creates models, packs and the MTP head; they are bind-mounted to `/strata/data`. Launch configs
are in `konfig/`, a llama-swap example in `konfig/llama-swap.yaml`. Put the host names the server is reached under
into `allowed_hosts` (Strata checks the Host header against DNS rebinding).

The configs in `konfig/arbeit.json`, `konfig/schnell.json` and `konfig/llama-swap.yaml` are the first version for the engine I built myself in October. **What runs today is in [`konfig/strata-xtx-0.2.35/`](konfig/strata-xtx-0.2.35/)** (`faber.json`, `liber.json`, the llama-swap macro): the same run configs as since 0.2.3.1; `env` only holds the hipBLASLt table (`STRATA_HIPBLASLT_TUNING`) and no switch for prompt reading, and since 0.2.22 `"sampling": {"temperature": 0}` keeps requests without sampling greedy (#7070). Engine and control come from my own build [strata-xtx](https://github.com/faf-net/strata-xtx) `0.2.35-xtx3` on Strata 0.2.35, which brings the switches itself. The models are named `faber` (IQ3_XXS, was `arbeit`) and `liber` (the same weights, uncensored); `velox` (IQ2_XS, was `schnell`) only serves for comparison now and keeps running on the 0.2.14 release ([`konfig/strata-0.2.14/`](konfig/strata-0.2.14/)).

#### Full speed in the Docker image

How the image with its defaults developed up to 0.2.3 is in [docs/geschichte.md](docs/geschichte.md#the-docker-image-up-to-023). **From 0.2.13 the Linux image leaves the table off again by default, so set `-e STRATA_HIPBLASLT_TABLE=on` there too** (measured: 769 instead of 1,193 tokens/s at 16K, see [docs/releases.md](docs/releases.md)).

### What I had to change on UGOS

| # | Problem | Fix |
|---|---|---|
| 1 | **Solved in UGOS 1.21.** Up to 1.19, UGOS shipped **no firmware for Navi 31** (gfx1100). `amdgpu` ended with `Fatal error during GPU init`. 1.21 ships all 15 files plus five newer `*_kicker.bin` (late October 2026) | **On 1.21: remove your own copies** and disable the restore service, otherwise your older files in the overlay's upper layer hide UGREEN's newer ones; switching over and the way up to 1.19: [docs/geschichte.md](docs/geschichte.md#ugos-up-to-119-and-switching-to-ugreens-firmware-on-121). Safety net: `ugos/` |
| 2 | UGOS sets `GODEBUG=tlskyber=0` system-wide; Go programs from Go 1.24 (e.g. llama-swap) abort immediately | `Environment=GODEBUG=` in the systemd unit |
| 3 | Containers don't see the card | `--device /dev/kfd --device /dev/dri --group-add video --group-add render` (gid 44 and 105 here) |
| 4 | `docker --device` rejects colons (`/dev/dri/by-path/pci-0000:…`); a renamed render node is not found by Vulkan, which then silently computes on the CPU | resolve the path first, keep the node name |
| 5 | Kernel log flood `init_user_pages: Failed to get user pages: -1` (about 15,000 lines per model load) | harmless, caused by mmap on btrfs/LVM; with llama.cpp `--no-mmap` avoids it |
| 6 | `/volume1` is mounted about 41 s after `local-fs.target` | units that need it wait on their own (see `ugos/amdgpu-gfx1100-restore.service`) |
| 7 | `network-online.target` fires before the network is usable | CIFS mounts and services bound to a fixed address wait for address and port themselves |
| 8 | New folders under `/volume1/docker` inherit an ACL that locks containers out despite `rwxrwxrwx` | set permissions and owner explicitly |
| 9 | UGOS occasionally rewrites the firewall; own rules in `DOCKER-USER` disappear | re-apply rules from a timer |
| 10 | Journal capped at 50 MB, covers only about an hour | keep your own recordings for troubleshooting |
| 11 | Non-interactive SSH sessions have no `/sbin` in PATH, `modinfo` is not installed | a `command not found` is not a negative result |
| 12 | sshd offers no post-quantum key exchange (`high_crypt.conf`), although OpenSSH 9.2p1 supports it; current clients warn on every connection | `/etc/ssh/sshd_config.d/00-pq-kex.conf` with `KexAlgorithms sntrup761x25519-sha512@openssh.com,curve25519-sha256,…`; the name must sort before `high_crypt.conf`, because the first match wins |

What UGOS does well: watchdog, a readable last-reboot reason, pstore crash logs, a NUT server for the UPS, and
version 1.19 brought kernel 6.18 with about 700 amdgpu firmware files. 1.21 finally added the Navi 31 firmware.

### Build

From 21 Oct to 18 Nov 2026 engine and control came from Strata's release packages. Since 18 Nov I build the engine myself again: unchanged Strata source plus the small patch, with the build path from the [strata-xtx](https://github.com/faf-net/strata-xtx) repository (a lean build image, about five minutes); the ROCm libraries and control still come from the release packages, except for `serve/server.py`: that one file comes from the patch, the self-rescue lives in it. The image built here is still the container both run in: it brings ROCm, and the packages are mounted into it (see the llama-swap macro in `konfig/strata-xtx-0.2.35/`). The rest of this section describes the first own build from October.

```bash
docker build -t strata-hip:v0.1.45 --build-arg STRATA_REF=v0.1.45 .
```

Build on the machine it will run on: llama.cpp and the engine are optimized for the build machine's CPU. The image
is about 21 GB, roughly 11 GB of which is ROCm from AMD's TheRock wheels (7.10.0a20251120, index `gfx110X-dgpu`).
Compiling took 83 s; downloading takes longer.

**Two traps the Dockerfile avoids:**

1. `rocm-sdk path --root` has to run once before CMake can see the ROCm root. It unpacks the developer files,
   including `lib/cmake/hip-lang`. Without it, `enable_language(HIP)` fails with "does not contain the HIP runtime
   CMake package". `setup.py` does this silently, a plain CMake build does not.
2. The engine must be executable. An earlier manual build left it with mode `----------`.

### Contents

**Build**

```
  Dockerfile                    build recipe for Strata + ROCm on gfx1100
```

**Launch configs**

```
  konfig/arbeit.json            Flash-Next IQ3_XXS, 256k, reasoning effort high
  konfig/schnell.json           Flash-Next IQ2_XS
  konfig/llama-swap.yaml        one endpoint, one model at a time, unload after 60 min
  konfig/strata-xtx-0.2.35/     what runs today: launch configs without switches, with the sampling block, and llama-swap macro for my own build strata-xtx 0.2.35-xtx3
  konfig/strata-xtx-0.2.37/     the same for 0.2.37-xtx3 (in use on 22 Dec 2026 from 07:11 to 14:47)
  konfig/strata-xtx-<version>/  the same for each release before, 0.2.33 to 0.2.16, with the times in use in docs/geschichte.md
  konfig/strata-0.2.14/         launch configs and llama-swap macro for the 0.2.14 release, state of 18 Nov 2026 with the 28 environment switches (prompt-schalter.json); velox still runs on this release, without switches
  konfig/strata-<version>/      launch configs and llama-swap macro per release package, 0.2.1 to 0.2.12, in docs/geschichte.md
  konfig/comfyui/               ComfyUI: llama-swap entry, download script, workflows, image backend for Hermes Agent
  konfig/hermes-pruefer/        plugin for Hermes Agent: checks every answer with fixed rules, no language model
  konfig/hindsight-rerank/      reranker of the agent's memory on the Intel graphics: Compose excerpt and check script for updates
  konfig/stack/                 chat and web search: Compose file for Open WebUI and SearXNG, tested on the NAS (EN/DE)
  konfig/opencode/              OpenCode 2 with the local models, as a service in the home network or in the terminal: example config and what I learned (EN/DE)
```

**UGOS**

```
  ugos/                         only needed up to UGOS 1.19; on 1.21 and later see the note under "What I had to change"
  ugos/firmware-sichern.sh      backs up the 15 gfx1100 firmware files to the data pool
  ugos/firmware-pruefen.sh      checks and restores them after a UGOS update
  ugos/amdgpu-gfx1100-restore.service   runs the check after every boot
```

**Benchmark and helper scripts**

```
  messen/bench.py               writing, reading, agent session, quality tasks (aufgaben.json, German prompts)
  messen/identitaet.py          same prompts greedy to two models, character-exact comparison
  messen/langprompt.py          read time of a fresh long prompt
  messen/auswertung045.py       results table
  messen/tiefe.py               decode/prefill vs context depth (1K to 248K)
  messen/qq_llamacpp.py         llama.cpp counterpart of Strata's quant_quality.py (teacher-forced top-64 per position)
  messen/qq_vergleich.py        top-1 agreement, KL and perplexity of two runs
  messen/visiontest.py          picture reader on the CPU: test pictures, VRAM/RAM, against the 27B vision model
  messen/r3177.py               reproduction attempt for Strata issue #3177 (long agent request with MTP)
  messen/folgetests.py          LP-E cores A/B (--cpuset-cpus) and fresh-engine prompt speed
  messen/t020.py                Strata 0.2.0-beta prebuilt hip-rx7900 engine: bench, needles, workers, picture readers
  messen/t021.py                Strata 0.2.1: worker pairs, bench, needles, fresh engines, standard-v1
  messen/t022.py                Strata 0.2.2 against 0.2.1: version pairs, bench, needles, fresh engines, standard-v1, Docker image
  messen/dock-mitschnitt.sh     second-by-second capture around an expected dock event (read-only, needs root)
  messen/t0231.py               Strata 0.2.3.1 against 0.2.2: pairs, bench, needles, fresh engines, standard-v1, Docker image, table variable off
  messen/t128.py                first 128K prompt on a fresh engine, 0.2.3.1 against 0.2.2, alternating
  messen/t028.py                Strata 0.2.8 against 0.2.3.1: standard-v1 first, bench, needles to 250K, tool calls, pairs, fresh engines, Docker image
  messen/halluzination.py       hallucination probe: 5 areas × 8 real + 8 made-up items, without and with rules (--regeln)
  messen/agent_de.py            operations agent in German: 9 tasks, repeated, judgement tasks to be read by hand
  messen/diagramme.py           all charts in bilder/ in one style (HTML/SVG sources in bilder/html/, PNG via playwright)
  messen/betrieb.py             power at the UPS, cold start and write load (strom, kaltstart, last)
  messen/dicht70.py             a dense model that does not fit into VRAM, llama.cpp Vulkan, by layers on the card
  messen/werksmodell.py         UGREEN's built-in model: UGOS's own server on the Arc iGPU, CPU only, the card in the dock
  messen/transkodieren.sh       4K HEVC to 1080p H.264 on the Arc iGPU (VAAPI), frames per second
  messen/zwei.py                two people at the same time: wait and speed alone, at once, alternating between two models
```

**Raw data**

```
  messen/daten/                 raw data: depth sweep, strata_bench.py and needle_bench.py results
  messen/daten/qualitaet/       the three runs (gzip) and the comparison results
  messen/daten/<date>-<topic>/  one folder per measurement or release, most with a README inside; newest: 2026-12-22-strata-xtx-0.2.37/
  messen/daten/tiefe-<date>-<version>.jsonl  speed vs context depth, one file per release
  messen/daten/README.md        every data folder and depth file with one sentence each
  messen/schalter.py            write the 28 switches into a run config, remove them, check (state of 18 Nov, for the unchanged release)
  messen/schalter_pruefen.py    does an engine still know the 28 names? check for every release, without the card
```

**Documentation and charts**

```
  docs/                         every release in detail, the dock investigation, the agent follow-up, the uncensored model, ComfyUI (EN/DE)
  bilder/                       the charts as PNG, their HTML/SVG sources in bilder/html/
  web/                          builds the pages faf.net/local-ai and faf.net/lokale-ki from this repo (bau.py), with self-hosted fonts
```

The benchmark scripts only talk to `/v1/chat/completions`, use Python's standard library and sample VRAM, GPU load,
power and RAM from sysfs (set `KARTE` in `bench.py` to your card). Code tasks run in a throwaway container without
network.

File and folder names are German, and so are the scripts' comments: `messen` = measuring, `konfig` = configs, `bilder` = pictures, `daten` = data, `tiefe` = depth, `erfinden` = making things up.

## License

MIT for the files in this repository, see `LICENSE`. Strata itself is under its own license upstream.
