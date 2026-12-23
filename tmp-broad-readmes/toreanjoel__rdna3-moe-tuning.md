# rdna3-moe-tuning

**Qwen4-35B-A3B at over 200 tokens a second on one AMD RX 7900 XTX.** One command to set up, one to serve.

The engine is **[Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3)** by nicejunjie. This repo packages it for this card: setup, GPU tune and a measured log.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/rdna3-log/img/main-decode-dark.png">
  <img src="docs/rdna3-log/img/main-decode-light.png" alt="Qwen4-35B-A3B on one RX 7900 XTX, decode tokens per second: llama.cpp + MTP 90-113, the earlier engine 218-278, main 214-287">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/rdna3-log/img/main-prompt-dark.png">
  <img src="docs/rdna3-log/img/main-prompt-light.png" alt="Qwen4-35B-A3B on one RX 7900 XTX, prompt reading tokens per second: llama.cpp + MTP 2,307-2,703, the earlier engine 3,891-5,029, main 5,760-6,400">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/rdna3-log/img/main-context-dark.png">
  <img src="docs/rdna3-log/img/main-context-light.png" alt="Qwen4-35B-A3B on one RX 7900 XTX, decode by prompt length: with the growing window 219 / 205 / 187 / 185 tok/s English and 258 / 283 / 223 / 218 code at 4K / 32K / 128K / 256K; the old fixed window 138 English and 184 code at 128K">
</picture>

## At a glance

| | |
|---|---|
| ⚙️ **Engine** | [Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3) (`q4_lite` build, their `main` of 2026-12-21) |
| 🖥️ **Card** | one AMD Radeon RX 7900 XTX, 24 GB |
| 🧠 **Model** | Qwen4-35B-A3B, Unsloth UD-Q4_K_M (23.7 GB) |
| ✍️ **Writing** | 229 / 214 tok/s English, 263 / 287 tok/s code (4K / 32K prompt, greedy) |
| 🎲 **At temperature 1** | 220 / 217 English, 268 / 237 code |
| 🛠️ **Tool-call turns** | 249 tok/s, 259 with thinking on (median of 89 / 45 turns replayed from real coding-tool sessions, temperature 1) |
| 📖 **Prompt reading** | 5,760 / 6,400 tok/s (4K / 32K) |
| 🏎️ **Short code prompts** | 472 tok/s greedy, 453 at temperature 1 (median of 20 HumanEval prompts, thinking off: the test most speed posts use) |
| 📏 **Context** | 256K; the window grows as needed, so short prompts keep full speed (185 / 218 tok/s at 256K) |
| ⚡ **Power** | capped at 294 W, stock voltage |
| 🔌 **API** | OpenAI and Anthropic compatible, `http://127.0.0.1:8080/v1` |

Measured 2026-12-22 with `rdna3/xbench.py`: the mean of 3 fresh-server runs of 5 repeats, 256 output tokens, with the agent drafter. The tool-call and short-prompt numbers are from 2026-12-18, the long-prompt numbers from 2026-12-12. Every run is in the [log](docs/rdna3-log/LOG.md).

> ### 🙏 The engine is Strata-rdna3
> **[github.com/nicejunjie/Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3)** by nicejunjie is the RX 7900
> port this repo runs: the engine, the server and the Qwen4 kernels are from there. **Star and follow it** for the
> engine work, and report engine issues there. It is itself a port of
> [Niko1221/Strata](https://github.com/Niko1221/Strata).
>
> | | |
> |---|---|
> | the port (engine, Qwen4 kernels) | [nicejunjie/Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3) · its page as shipped: [README.strata-rdna3.md](README.strata-rdna3.md) |
> | the original engine | [Niko1221/Strata](https://github.com/Niko1221/Strata) · [UPSTREAM_README.md](UPSTREAM_README.md) |
> | this repo adds | one-command setup, the GPU tune, the measured log |

## Quick start

```sh
mkdir -p ~/work/rdna3 && cd ~/work/rdna3
git clone https://github.com/toreanjoel/rdna3-moe-tuning engine
cp -r engine/rdna3/launcher/* .
./strata-rdna3.sh setup            # once: ~35 GB download, convert, pack, build
./strata-rdna3.sh serve            # http://127.0.0.1:8080/v1, model "qwen4-35b-a3b"
```

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Hello"}],
  "chat_template_kwargs": {"enable_thinking": false}}'
```

| command | what it does |
|---|---|
| `./strata-rdna3.sh setup` | download, convert and build (resumable) |
| `./strata-rdna3.sh serve` | apply the GPU tune and start the server (the same as `qwen4 serve`) |
| `./strata-rdna3.sh stop` | stop the server |
| `./strata-rdna3.sh status` | what is running |
| `./strata-rdna3.sh iq4xs serve` | the earlier engine on UD-IQ4_XS (131K context, branch `main-pre-upstream`) |
| `./strata-rdna3.sh flashnext install` / `serve` | Qwen3.8-Flash-Next on the earlier engine ([below](#qwen38-flash-next)) |

Setup needs ROCm 7.2 and llama.cpp's `gguf-py` (v1.1.1 or newer); it downloads the model and the agent drafter itself
(details in [`rdna3/qwen4-q4km.sh`](rdna3/qwen4-q4km.sh)). RadixArk's original drafter is optional: put it in
`data/models/Qwen4-35B-A3B/dflash2` (or set `DF2_URL`) and serve with `DRAFT=stock`. A fresh-machine install
of this version has not been tested end to end yet.

## How it works

```mermaid
flowchart LR
  subgraph once["once: setup"]
    G["Unsloth GGUF<br/>UD-Q4_K_M"] --> T["trunk view<br/>qwen4_split_gguf.py"] --> P["pack<br/>iq_pack.py"]
    D["DFlash2 drafter<br/>checkpoint"] --> DP["drafter pack<br/>dflash2_pack.py"]
    B["Strata-rdna3 source<br/>nicejunjie/Strata-rdna3"] --> E["q4_lite engine<br/>build"]
  end
  subgraph run["every start: serve"]
    TU["GPU tune<br/>2,300 MHz, 294 W"] --> SV["server<br/>OpenAI + Anthropic API"]
  end
  P --> SV
  DP --> SV
  E --> SV
```

```mermaid
flowchart LR
  A["drafter guesses<br/>up to 8 tokens"] --> V["model checks them<br/>in one pass"] --> K["matching tokens kept,<br/>the rest redone"] --> A
```

The drafter only proposes. The model decides every token, so answers are the model's own.

## The box

| part | what |
|---|---|
| GPU | AMD Radeon RX 7900 XTX 24 GB (gfx1100) |
| GPU tune | core ≤ 2,300 MHz, VRAM 1,250 MHz (stock), stock voltage, 294 W cap |
| CPU | AMD Ryzen 9 7945HX (16 Zen 4 cores) |
| RAM | 92 GB DDR5-5200 |
| OS / stack | Ubuntu 24.04, ROCm 7.2.4 |

## Good to know

| | |
|---|---|
| 📏 **256K context** | the K/V grows as a prompt needs it (`--kv-grow`), so every expert stays on the card; a 128K prompt writes 187 / 223 tok/s (English / code), 35% / 21% faster than the old fixed 131K window. Strata-rdna3 goes to 1M (`CTX=1048576 ./strata-rdna3.sh serve`), but reports a host-memory fault on a few one-card prompts over ~500K, so the default stops at 256K |
| 🛠️ **Agent drafter** | the drafts come from [dari-ai's agent-tuned DFlash2 drafter](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent) (Apache-2.0): +5-9% on tool-call turns, +2-4% on chat at temperature 1, the same answers; greedy code ~2% slower. `DRAFT=stock ./strata-rdna3.sh serve` uses RadixArk's ([log](docs/rdna3-log/LOG.md)) |
| 🧮 **11.5 GB of RAM** | the n-gram table is kept in RAM, read each round without the SSD: +3-5% writing, the same answers, prompts ~5% slower at 4K. `PLEIO=direct ./strata-rdna3.sh serve` reads it from the SSD instead and frees the RAM |
| 🙅 **One refusal** | 1 of 20 benchmark replies declines to repeat the test's "secret codes" (the model's choice, not a reading error) |
| 🌡️ **No undervolt** | an earlier -50 mV / 1,400 MHz tune failed after long use; the default is stock voltage |

## The record

Everything tried is measured and kept, including what did not help.

| | |
|---|---|
| [LOG.md](docs/rdna3-log/LOG.md) | every change and decision, in order |
| [TABLE.md](docs/rdna3-log/TABLE.md) | every benchmark result |
| [NEXT.md](docs/rdna3-log/NEXT.md) | how to test a change, what we will try next |
| [QUALITY.md](docs/rdna3-log/QUALITY.md) | checks against llama.cpp |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/rdna3-log/img/progress-qwen4-35b-a3b-iq4xs-dark.png">
  <img src="docs/rdna3-log/img/progress-qwen4-35b-a3b-iq4xs-light.png" alt="Qwen4-35B-A3B IQ4_XS on the earlier engine: every benchmark run, in order">
</picture>

## Qwen3.8-Flash-Next

Qwen3.8-Flash-Next (125B, IQ3_S) was this project's first model, supported since 2026-11-20. Qwen4-35B-A3B has been
the main model for daily use since 2026-12-05. On this card it writes 1.7-1.9x faster than Flash-Next and reads
prompts 1.8-3x faster (the table below). Flash-Next still runs, on the earlier engine (branch `main-pre-upstream`).
It was last measured on 2026-12-05 and is not re-checked when `main` changes. Since 2026-12-22 its files (~82 GB) are
not kept on the maintainer's PC:

```sh
./strata-rdna3.sh flashnext install   # download the model and build its pack (not re-run since the files were removed)
./strata-rdna3.sh flashnext serve     # the earlier engine with Flash-Next
```

## The earlier engine (branch `main-pre-upstream`)

Until 2026-12-08 this repo carried its own Qwen4 engine. It is kept on
[`main-pre-upstream`](../../tree/main-pre-upstream) and still runs: UD-IQ4_XS with a 131K context, UD-Q5_K_M, and
Qwen3.8-Flash-Next. The numbers below were measured on it and have not been re-measured on `main`.

| tok/s, greedy | size vs 24 GB VRAM | English 4K / 32K | code 4K / 32K | prompt 4K / 32K |
|---|---|---|---|---|
| Qwen4-35B-A3B UD-IQ4_XS | 20.5 GB, fits | 218 / 218 | 278 / 245 | 3,891 / 5,029 |
| the same at temperature 1 | | 203 / 203 | 264 / 229 | |
| Qwen4-35B-A3B UD-Q5_K_M | 27 GB, 81% of experts in VRAM | 155 / 144 | 167 / 162 | 3,604 / 4,877 |
| Qwen3.8-Flash-Next IQ3_S (125B) | 82 GB, 3-4x the VRAM | 138 / 124 | 158 / 152 | 1,904 / 3,594 |
| *llama.cpp v1.1.1 + MTP, UD-IQ4_XS* | | 97 / 90 | 113 / 99 | 2,703 / 2,307 |
| *llama.cpp v1.1.1 + MTP, UD-Q5_K_M* | | 66 / 63 | 71 / 67 | 1,632 / 1,546 |

<details>
<summary><b>GPU tune history and the perf mode</b></summary>

**GPU tune.** The default is core <= 2,300 MHz and a 294 W cap (heat, coil whine), with the VRAM clock (1,250 MHz) and
the voltage at the card's stock values. Until 2026-12-07 it also had VRAM 1,400 MHz and -50 mV, and a 3,000 MHz `perf`
mode that measured about 9% faster (chart below). That perf mode dropped the card off the bus after 51 minutes, and the
card then failed with the old default too, while stock settings ran clean ([LOG.md](docs/rdna3-log/LOG.md)). The
default row above is one 5-repeat run; the other Qwen4 IQ4_XS rows and the llama.cpp rows were measured on the old tune.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/rdna3-log/img/perf-pairs-dark.png">
  <img src="docs/rdna3-log/img/perf-pairs-light.png" alt="Qwen4-35B-A3B IQ4_XS server decode on one RX 7900 XTX: the daily tune against the perf tune at 3,000 MHz, greedy and temperature 1">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/rdna3-log/img/qwen4-q5km-dark.png">
  <img src="docs/rdna3-log/img/qwen4-q5km-light.png" alt="Qwen4-35B-A3B Q5_K_M on one RX 7900 XTX: llama.cpp against this engine">
</picture>

</details>

<details>
<summary><b>The models and how the earlier engine was built</b></summary>


| | Qwen3.8-Flash-Next, IQ3_S | Qwen4-35B-A3B, IQ4_XS | Qwen4-35B-A3B, Q5_K_M |
|---|---|---|---|
| Size | 125B, mixture of experts | 35B (3B active per token), mixture of experts | same model |
| File | GSQ-RCO IQ3_S (82 GB) | Unsloth UD-IQ4_XS (32 GB: 20.5 GB model + 11.5 GB n-gram table) | Unsloth UD-Q5_K_M (42 GB: 27 GB model + 15.4 GB n-gram table) |
| Where the experts live | system RAM, the most used ones cached in VRAM (~90% hit rate), misses computed on the CPU | all 10,240 in VRAM | the 8,320 most used in VRAM (99.6% hit rate), the rest read over PCIe |
| Engine binary | `engine/strata` | `engine/strata-qwen4-35b` | `engine/strata-qwen4-35b` |
| Settings | `rdna3/configs/iq3-1gpu.json` (default) | `rdna3/configs/qwen4-1gpu.json` | `rdna3/configs/qwen4q5-1gpu.json` |
| Strongest at | hard coding, science | agent tasks, speed, long context | the same, a little closer to the full model (perplexity -0.9%) |

Both models are the same architecture family (`qwen4exp`): linear-attention (GDN) and full-attention layers in a 3:1 pattern,
four-stream hyper-connections, an n-gram lookup table, mixture-of-experts layers, and an MTP head that drafts tokens
ahead for the big model to check in one pass. Qwen4 is the narrower shape (2048 wide instead of 2560, 256 experts
instead of 512, 8 used per token instead of 10), so the same kernels serve both once their sizes come from the model:

```mermaid
flowchart LR
  subgraph prep["Qwen4: once (qwen4 setup)"]
    G["Unsloth GGUF<br/>merged tensors, MTP inside"] --> C["tools/qwen4_strata_gguf.py<br/>split tensors byte-exactly"]
    C --> P["tools/iq_pack.py<br/>pack + BF16 small weights"]
    M["MTP GGUF (Q8_0)"] --> R["tools/qwen4_mtp_rt.py<br/>MTP runtime folder"]
    D["DFlash2 drafter<br/>(safetensors)"] --> DP["tools/dflash2_pack.py<br/>Q8_0 drafter pack"]
  end
  subgraph src["one source tree"]
    S["kernels sized by<br/>core/geometry.hpp"] -->|STRATA_GEOMETRY=FLASH_NEXT| E1["engine/strata"]
    S -->|STRATA_GEOMETRY=QWEN4_35B| E2["engine/strata-qwen4-35b"]
  end
  P --> E2
  R --> E2
  DP --> E2
  E1 --> SV["serve/server.py<br/>OpenAI + Anthropic API"]
  E2 --> SV
```

</details>

<details>
<summary><b>Qwen4 at Q5_K_M: bigger than the card</b></summary>


Unsloth's UD-Q5_K_M has 27 GB of weights, and the card has 24 GB. This engine keeps the 8,320 most used of the
10,240 experts in VRAM, ranked by a routing trace (`SETUP=qwen4q5-1gpu ./strata-rdna3.sh serve`). 99.6% of expert reads
hit VRAM.

| tok/s, 2026-12-05 | decode English 4K / 32K | decode code 4K / 32K | prompt 4K / 32K |
|---|---|---|---|
| llama.cpp v1.1.1 + MTP, Q5_K_M (`--n-cpu-moe 8`) | 66 / 63 | 71 / 67 | 1,632 / 1,546 |
| **this engine, Q5_K_M** | **155 / 144** | **167 / 162** | **3,604 / 4,877** |
| this engine, IQ4_XS (fits in VRAM; DFlash2 drafts) | 202 / 205 | 271 / 238 | 3,961 / 4,943 |

Q5_K_M has 0.9% lower perplexity than IQ4_XS (English -2.8%), at 62-77% of its decode speed (IQ4_XS drafts with DFlash2, Q5_K_M with the MTP head). Details, the split
and how to reproduce it: [`docs/rdna3-log/Q5_K_M.md`](docs/rdna3-log/Q5_K_M.md).

</details>

## Layout

| path | what |
|---|---|
| `src/`, `include/` | the engine (C++ / HIP), from [Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3) |
| `serve/` | the OpenAI- and Anthropic-compatible server |
| `rdna3/` | setup and serve scripts, benchmark tools, the launcher (`rdna3/launcher/`) |
| `tools/` | model conversion and packing |
| `docs/rdna3-log/` | the record: log, tables, charts |

## Credits and license

**[Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3)** by nicejunjie (the RX 7900 port this repo runs), built on
[Strata](https://github.com/Niko1221/Strata) by Niko1221 and contributors, under the [MIT License](LICENSE). Strata uses
parts of [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp). The model is by the Qwen team; the quantized files
by Unsloth; the DFlash2 drafter by RadixArk, its agent-tuned version by dari-ai. Some parts and every model have their own licenses.
