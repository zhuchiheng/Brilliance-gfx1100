# Qwen4-35B-A3B on one RX 7900 XTX ? standard-suite benchmarks

Twenty runs of Qwen4-35B-A3B on a single AMD Radeon RX 7900 XTX 24 GiB, recorded with
the Strata standard benchmark suite (`standard-v1`, protocol
`strata-qwen38-thinking-v1-draft.1`), across the two serving configurations I
actually use. Every number below is reproducible from the committed run records
and is checked by CI.

- **Engine:** `strata-q4-lite` component **0.1.49.1** (prebuilt HIP, gfx1100)
- **Runner:** `strata bench run` 0.2.29, commit `d0974216`
- **Arms:** `strataai` (UD-Q4_K_XL, thinking on) and `test` (UD-IQ4_XS)
- **Runs:** 10 per arm (2 batches of 5), 2.0?2.3 minutes each, 0 failed requests in the 20 published runs
- **Date:** 16 December 2026

## Headline numbers

Medians over 30 samples per case per arm (3 repetitions ? 10 runs), with the observed
range beside them. `capped` = requests that hit the 512-token output cap while still
generating, which is the normal outcome for a thinking model here.

| Case | Arm | Decode tok/s | Range | Prefill tok/s | TTFT | Capped |
|---|---|---|---|---|---|---|
| `short` (~80 tok prompt) | `strataai` UD-Q4_K_XL | **209.4** | 181.3?246.2 | n/a | 0.12 s | 30/30 |
| `short` | `test` UD-IQ4_XS | **256.9** | 235.5?268.6 | n/a | 0.14 s | 30/30 |
| `prompt-4k` | `strataai` UD-Q4_K_XL | **189.2** | 158.5?226.8 | 6,165 | 0.68 s | 30/30 |
| `prompt-4k` | `test` UD-IQ4_XS | **216.9** | 205.6?259.8 | 6,166 | 0.67 s | 30/30 |
| `prompt-16k` | `strataai` UD-Q4_K_XL | **191.5** | 147.1?228.2 | 6,941 | 2.35 s | 30/30 |
| `prompt-16k` | `test` UD-IQ4_XS | **230.8** | 199.9?240.6 | 7,092 | 2.33 s | 30/30 |

Four requests released at once (server capacity 1): **213.1** tok/s aggregate for
`strataai`, **240.7** tok/s for `test`, median of 30 rounds each, 0 failed. Each
request took a median of 6.18 s (`strataai`) / 5.44 s (`test`) to reach the cap.

Sanity checks, per run: `strataai` 9?11 of 12, `test` 10?11 of 12. The failures are
`I2` and `R4` ? the model wraps required JSON in markdown fences at temperature 1.0.
That happens in both arms and is a suite quirk, not a config difference.

> **Note (same-day rerun, cleaner VRAM):** a second 5-run batch per arm was added
> after the first, with the RX 7900 XTX free of desktop clutter (~116 MiB dedicated
> before load, desktop apps on the iGPU, RadeonSoftware closed; the first batch ran
> with ~1.2 GiB of desktop apps on the XTX). The Q4_K_XL arm improved most
> (+~9% short/16k decode, +~3% prefill/concurrency); IQ4_XS gains were smaller
> (+~2?3% decode/concurrency). The headline medians above pool all 10 runs per arm.

## What these numbers are, and what they are not

**They are** steady-state throughput under a fixed, published protocol: same corpus
(`sha256 e75eff8b…8407`), same sampling (T 1.0 / top_p 0.95 / top_k 20, thinking on,
`reasoning_effort: xhigh`), same output caps, same 131072 context, same engine build,
model files hashed and recorded per run.

**They are not:**

- **A latency benchmark.** Every performance request hit the 512-token cap while
  still reasoning, so `total_s` is the time to the cap, not the time to an answer.
  Only 1 of 15 `strataai` requests and 5 of 15 `test` requests produced any answer
  token inside the cap.
- **An A/B of quantisation, or of thinking on/off.** The two arms differ in five
  things at once: quantisation (Q4_K_XL vs IQ4_XS), the profile's thinking setting,
  server reasoning effort, `--prefill` (4096 vs 6144), and `--kv-resident`
  (32768 vs 20480). `test` is 17% faster at 4k and 28% faster at 16k decode; that
  gap cannot be attributed to any single cause from this data.
- **Comparable to the December series in `archive/`.** Different instrument,
  different prompt corpus, no repetition contract. See
  [`archive/2026-12-12-xtx-qwen4/README.md`](archive/2026-12-12-xtx-qwen4/README.md).
- **A claim that Strata beats anything.** There is no naive-setup baseline here.

One thing worth flagging: the December series' best case (UD-IQ4_XS, *thinking off*,
ad-hoc harness) reported 248.4 decode / 6,342 prefill tok/s. Under the standard
protocol the same IQ4_XS model at *thinking on* reaches 231.1 / 7,012. Decode is
lower and prefill is higher, which is what a harder, capped, fully-published protocol
should do to a convenience benchmark — but the two series are not directly
comparable and this repository does not put them in the same table.

## Is the `test` profile really running thinking-on?

Yes, and it was checked rather than assumed. `test`'s serving profile declares
thinking off and effort off; the protocol's request body overrides both. The
evidence is in the run records: in all five `test` runs, every `prompt-4k`
performance request ended with `finish_reason: "length"`, an empty `final_answer`,
~2,000 characters of reasoning, and no first-answer time. A profile with thinking
genuinely off would have answered immediately.

Consequence: there is **no** published number here for `test` in its everyday
max-speed state. If you want that, it needs its own labelled run, and it is not part
of this batch.

## Conditions

- Display moved to the CPU's integrated GPU (Raphael `gfx1036`), so the XTX carries
  no scanout. Verified with `dxdiag` before the batch: XTX `Current Mode: Unknown`,
  iGPU `2560x1440 @ 144Hz`.
- Windows power plan High performance, OneDrive paused, Radeon Software UI closed,
  no Steam/Discord/browser/OBS running.
- One display attached. The December series' second-monitor claim is **not**
  retested here and is not repeated.
- Full detail, including metric definitions and every limitation:
  [`METHODOLOGY.md`](METHODOLOGY.md).

## Failures, published rather than hidden

Two runs did not produce usable numbers and are kept in
[`bench-results/_failures/`](bench-results/_failures/):

| Run | What happened |
|---|---|
| `vram-load-e96df3b8` | `strataai` failed to load with the display still on the XTX: 543 MiB free, then `layer 15 never rang`. Moving the display to the iGPU fixed it. |
| `nan-iq4xs-b4ae3449` | UD-IQ4_XS returned a non-finite output on every long prompt (14 of 21 requests failed, issue #879). The engine caught it and recovered; the next four runs were clean. |

The second one is the single most decision-relevant file here if you are choosing a
quantisation for long prompts at temperature 1.0.

## Repository layout

```
bench-results/<date>-standard-rx-7900-xtx-<runid>/   one directory per run
  results.json    the whole record: protocol, hardware, model hashes, every request
  outputs.jsonl   every prompt and its output
  engine.log      engine stdout including VRAM headroom and cache hit rates
  config.json     the serving config in force
  provenance/     chat template, corpus build, corpus manifest
bench-results/_failures/   runs that failed, documented
bench-results/_logs/       sanitised harness console captures
archive/                   the December series, quarantined
tools/validate_results.py  recomputes every published median; CI gate
tools/run-bench.ps1        the harness used here
METHODOLOGY.md             instrument, workload, metric definitions, limitations
AI-ACCESS.md               how another agent should read or extend this
```

## Verify it yourself

```powershell
python tools\validate_results.py --root bench-results
```

This recomputes each summary median from the per-request records in the same
`results.json` and exits non-zero if the report and the data disagree. CI runs the
same check on every push, plus a relative-link check.

## Reproduce

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File tools\run-bench.ps1 `
  -ConfigPath <your run config>.json -Label <arm> -Runs 5 `
  -Notes "<engine; quant; thinking; settings; display>" `
  -Quant <quant> -Revision <hf revision> -CustomPack "<pack description>"
```

Each run starts a cold engine and re-hashes all six model files, so the numbers do
not depend on anything left warm from a previous run.

## Licence and citation

Measurements: CC BY 4.0 ([`LICENSE-DATA`](LICENSE-DATA)). Tooling: MIT
([`LICENSE`](LICENSE)). Citation metadata: [`CITATION.cff`](CITATION.cff).

Not affiliated with AMD or with the Strata project. This is one user's
measurements on one card, published so they can be checked.
