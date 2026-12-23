# Radeon RX 7900 XTX: fast local LLM setups

Our best setup for each model on one stock **RX 7900 XTX · 24 GB · Linux**. No overclock, no power tuning. Each folder has the build, the weight download, the launcher and the raw measurements.

| Model | Code, tok/s | Prose, tok/s | Reading a 30K prompt, tok/s | Context | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| **[Qwen4 35B](qwen4-35b-a3b-sc117/citri/)** | **386** | **234** | 4,109 | 450K | 19.1 GiB |
| **[Muse Glimmer 1.5 30B](muse-glimmer-1.5-30b/)** | **202** | **98** | 1,105 | 500K | 23.3 GiB |
| **[Qwen3.8 27B](qwen3.8-27b/)** | **168** | **103** | 872 | 262K | 22.8 GiB |
| **[Inkling 2 Mini](inkling-2-mini/)** | 161 ¹ | | 2,083 ¹ | 697K | 24.0 GiB |

22 December 2026, one user, T=0, English. Code is the average of seven tasks (Python, Rust, Java, JSON and a file edit), prose of three. Glimmer thinks before it answers, and that is included; the others answer directly. Raw results: [Qwen4](qwen4-35b-a3b-sc117/citri/results/), [Glimmer](muse-glimmer-1.5-30b/citri/common-test.jsonl), [Qwen3.8](qwen3.8-27b/speed.jsonl).

¹ An older test: the median of four short mixed prompts, and reading a 128K prompt. Do not compare it with the other rows.

## Which one

* **[Qwen4 35B](qwen4-35b-a3b-sc117/citri/)**, SC117 uncensored, GSQ-RCO IQ3_XXS. The fastest one, for code and agents. For Polish and other languages use its [MTP setup](qwen4-35b-a3b-sc117/README.md).
* **[Muse Glimmer 1.5 30B](muse-glimmer-1.5-30b/)**, Unsloth UD-Q4_K_XL. A dense model that thinks first, with a 500K window.
* **[Qwen3.8 27B](qwen3.8-27b/)**, OrcaRouter Uncensored Q4_K_M in the table, Unsloth UD-Q4_K_XL also supported. Full native window.
* **[Inkling 2 Mini](inkling-2-mini/)**, AtomicChat Uncensored AD-Q4_K. The longest window, tested with 633,877 tokens.

Run one at a time, and set the context limit in your client too. [What made them faster](OPTIMIZATIONS.md).

Custom inference setups by **enigmalabz**, built on [Citri](https://github.com/kazuho/citri) by Kazuho Oku (Qwen4, Glimmer), [llama.cpp](https://github.com/ggml-org/llama.cpp) (Qwen3.8) and [Project Maya](https://github.com/mw00/project-maya) (Inkling).

Scripts and patches: MIT. Models and engines keep their own licenses (see each folder).
