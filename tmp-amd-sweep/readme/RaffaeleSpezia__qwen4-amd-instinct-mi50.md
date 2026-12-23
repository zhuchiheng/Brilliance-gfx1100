![Qwen4-35B-A3B on AMD Instinct MI50 — expert agreement across the 40 layers: CPU and ROCm stay together, Vulkan falls away after the second layer](art/cover.svg)

<sub>The cover is a plot of real measurements from this repository: mean experts in common, of the 8 selected from 256, across all 40 layers — [`evidence/routing/comparison.json`](evidence/routing/comparison.json), redrawn by [`art/make_cover.py`](art/make_cover.py).</sub>

# Qwen4-35B-A3B on an AMD Instinct MI50

**A field report and installation guide for running a 35B MoE model with a
1,048,576-token context on a 32 GiB Vega 20 card — including the Vulkan bug that
made it change the meaning of sentences, and how it was found.**

🇮🇹 *Versione italiana: [LEGGIMI.md](LEGGIMI.md)*

**[Measurement-driven optimization by autonomous agents](docs/agent-optimization/README.md)** · [Experiment template](docs/agent-optimization/experiment.json)

[Colibrì case study](docs/colibri/CASE.md) · Qwen3.8-Flash-Next on reused hardware · 15.09 → **16.05 visible tokens/s** (five-prompt median, 4/5 faithful). [Lab log](docs/colibri/README.md)

[Start, use and stop either model](docs/colibri/MANUALE-OPERATIVO.md)


**S.T.R.O.N.Z.O. / STR:** [Self-Tuning Reversible On-demand Neural Zone Optimizer — planned research project](docs/str/README.en.md), to start once the Colibrì optimization phase is closed. No STR benchmark results yet.

---

## What happened, in one line

> ⚠️ **Update, 10 December 2026 — it was the driver.** The IQ4_XS
> miscomputation is a bug of **Mesa RADV 24.2.8** on gfx906, fixed in **Mesa
> 25.2.8 and later** (verified on 25.2.8 and 26.3.1, same llama.cpp build:
> correct answers with integer dot **on**). **Use Mesa ≥ 25.2.8.** Keep
> `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` only if you are stuck on Mesa 24.x.
> → [Step 18](docs/en/18-driver-verification.md)

> **0.66 tok/s on ROCm → 3.36 on Vulkan → 37.59 with the KV cache mapped into
> system RAM → a wrong answer in Friulian → two IQ4_XS multiplications wrong by
> 68% → one environment variable → correct answer at 36.65 tok/s.**

## Two results worth your time

### 1. An 11.2× speedup by choosing what leaves VRAM

A 35B MoE with a native 1 M-token window needs ~49 GiB: weights (21.15 GiB), FP16
KV cache (25 GiB, of which 5 GiB is Qwen4's sparse-attention index), recurrent
state and compute buffers. The card has 32 GiB.

Letting the Vulkan driver spill whatever it likes
(`GGML_VK_ALLOW_SYSMEM_FALLBACK=1`) gives **3.36 tokens/s**: VRAM saturates at
31.43 GiB while the PCIe link carries just 35 MB/s. The GPU is waiting, because the
driver evicts *weights* that are re-read every token.

A ~50-line patch to `ggml-vulkan-buffers.cpp` moves that decision into llama.cpp:
**the KV cache, and only the KV cache,** is allocated in host-visible,
non-device-local memory, while still being presented to the scheduler as an
ordinary Vulkan buffer — so attention keeps running on the GPU.

| | VRAM (median) | GTT (median) | PCIe | Decode |
|---|---:|---:|---:|---:|
| Driver fallback | 31.43 GiB | 18.16 GiB | 0.035 GB/s | 3.36 tok/s |
| **Mapped KV cache** | **24.06 GiB** | **25.53 GiB** | **0.379 GB/s** | **37.59 tok/s** |

Byte-identical answer, same seed, same prompt, same 927 tokens — SHA-256
`4870119b…`. → [Step 7](docs/en/07-mapped-kv-optimization.md) ·
[the patch](patches/vulkan-mapped-kv.patch)

### 2. "The model talks nonsense" was a matrix multiplication losing half its magnitude

Asked an ordinary Italian arithmetic question, the model answered **243 instead of
278** and wrote in something resembling Friulian. Its own internal reasoning gave
the game away:

> *"The user is writing in what appears to be **Friulian** … **«ne» is negation in
> Friulian («not»)**"*

It had misidentified the input language, so it read the Italian partitive pronoun
«ne» as a negation particle — and *"buys back 35 of them"* became *"does not buy
back 35"*.

Token-fixed tracing across CPU, ROCm and Vulkan, against an independent FP64
reference recomputed from the dequantized GGUF weights, localized the fault:

| First-layer projection | Weights | ROCm 7.2 | **Vulkan** | Vulkan, integer dot off |
|---|---|---:|---:|---:|
| `gate` | IQ4_XS | 0.544% | **67.72%** | 0.0000114% |
| `up` | IQ4_XS | 0.605% | **71.67%** | 0.0000126% |
| `down` | Q5_K | 0.946% | 0.0000205% | 0.0000205% |

The output magnitude was **0.497× the reference** — a systematic ~50% loss, not
noise. The router was innocent: zero top-8 violations across 3,720 decisions, and
its own FP32 matrix was accurate to 4 × 10⁻⁸.

The fix is one environment variable — `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` — and
the byte-identical request then returns **278**.
→ [Step 10](docs/en/10-the-numerical-cause.md) ·
[Step 11](docs/en/11-the-fix-and-its-verification.md)

---

## Start here

| If you want to… | Go to |
|---|---|
| **Install it and get it right** | [**VADEMECUM.md**](VADEMECUM.md) — prerequisites, patches, build, full command line, 4 mandatory checks, troubleshooting table |
| **Follow the whole investigation** | [**docs/en/INDEX.md**](docs/en/INDEX.md) — 18 steps, with every failed attempt |
| **Read the papers** | [root-cause study](docs/papers/paper-1-numerical-error-en.md) · [applied validation](docs/papers/paper-2-italian-kv-cache-en.md) |
| **Learn how the bug was found** | [**Lesson**](docs/en/LESSON.md) — from "the model speaks Friulian" to a multiplication losing half its result, using the model's real answers |
| **Reuse the method** | [Step 17 — method and lessons](docs/en/17-method-and-lessons.md) |
| **Validate your own setup** | [**Validation suite**](scripts/validation/README.md) — numbers and meaning, self-calibrating on the real answers |
| *Other models on a MI50 (separate appendix)* | [Appendix — MI50 and the Mesa driver](docs/en/APPENDIX-MI50-OTHER-MODELS.md) — which quantization formats Mesa 24.x miscomputes, how to run a newer Mesa without upgrading the OS |

## Final performance

Measured on 2× Xeon E5-2620 v2 (no AVX2), 168 GiB RAM, one MI50 32 GiB, PCIe 3.0
×16, Ubuntu 24.10, Mesa RADV 24.2.8 (integer dot off; see Step 18 for newer Mesa).

| Workload | Prompt | Decode |
|---|---:|---:|
| Short arithmetic | 70 | **37.6 tok/s** |
| Code generation (6,124 tokens out) | 77 | **33.3 tok/s** |
| Retrieval in a long document | 15,940 | **31.9 tok/s** (prefill 182 tok/s) |
| Follow-up, 32k cached | 33,028 | **30.1 tok/s** |
| Follow-up, 128k cached | 131,334 | **23.3 tok/s** |

Cold prompt reading is the cost to plan for: **3.5 min at 32k, 23.75 min at 128k.**
Prefix reuse then makes the second turn cost 88 tokens and 1.75 s instead of 24
minutes. → [Step 13](docs/en/13-long-kv-cache.md)

## What this does not claim

This is a field report, not a benchmark suite. Stated plainly:

- **Italian is still imperfect.** After the fix, 15 of 17 criteria passed across
  five tasks, but foreign-language intrusions remain in 4 answers out of 5. This is
  a **known Qwen4 defect**, independently documented on an RTX 5080, on the official
  BF16/FP8 checkpoint and with greedy decoding — not an MI50 issue.
- **One semantic error survived the fix and is not the runtime's fault.** The model
  turned "not before Friday" into "by Friday". Replaying the exact 1,906-token
  prefix and recomputing all 248,320 logits in FP64 put that token at **98.73%
  probability with arithmetic correct to 1.97 × 10⁻⁶**. The preference is in the
  model. → [Step 14](docs/en/14-final-head-and-rocm-crosscheck.md)
- One run per workload; vision never evaluated; the full 1 M window never exercised
  (12.5% maximum); no Q4/Q5 comparison; MTP head left off.
- The weights are an **abliterated** community quantization (SC117), not the
  official Qwen checkpoint, so model-level conclusions need the comparison described
  in [step 16](docs/en/16-open-questions.md).

## Repository layout

```
VADEMECUM.md / VADEMECUM-it.md   installation guide (EN / IT)
README.md    / LEGGIMI.md        this page (EN / IT)
docs/en/     docs/it/            18 step-by-step documents each
docs/papers/                     the two papers: Italian originals + PDFs + English translations
patches/                         the three Vulkan patches for gfx906
config/                          production catalog entry, effective runner command, GGUF metadata
scripts/                         benchmark harness (probe.py), downloader, comparison tools
evidence/                        the measurements behind every number in these pages
  ├── build/                     build scripts, logs, binary hashes
  ├── perf/                      per-run results, invocations, answers, PCIe/VRAM samples
  ├── routing/                   expert tracing, FP64 reference, isolated MUL_MAT_ID
  ├── italian/                   the five tasks, protocol, blind transcripts, judgements
  ├── kvcache/                   32k / 64k / 128k depth study
  ├── finalhead/                 output-head replay, whole-vocabulary FP64 projection
  └── rocm/                      the rocBLAS crash
```

Every number in the documentation links to the file it came from.

## Credits and licence

Original work by **Raffaele Spezia (Lele)** on his own hardware, with the assistance
of Codex and Claude models. Lele set the standard-Italian requirement and the
stop-at-first-counterexample rule, reported the Italian behaviour and proposed
comparing expert selection.

Documentation, patches, scripts and cover artwork are released under the **MIT
licence** — see [LICENSE](LICENSE), and [NOTICE.md](NOTICE.md) for what the licence
does and does not cover. The repository is citable via [CITATION.cff](CITATION.cff).
