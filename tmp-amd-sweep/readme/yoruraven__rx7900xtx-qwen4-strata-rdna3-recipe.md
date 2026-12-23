<p align="center">
  <img src="assets/banner.png" alt="rx7900xtx-qwen4-strata-rdna3-recipe" width="720">
</p>

# rx7900xtx-qwen4-strata-rdna3-recipe

**English** | [简体中文](README.zh-CN.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Deutsch](README.de.md) | [Français](README.fr.md) | [Русский](README.ru.md) | [Português](README.pt-BR.md)

Measured local LLM inference on a single RX 7900 XTX 24GB (RDNA3) running Qwen4-35B-A3B: Strata-rdna3 + UD-IQ4_XS + DFlash2 speculative decoding, 262K context.

**Prefill ~5,400 tok/s · Decode ~267 tok/s (EN/CODE mean) · 262K ctx** (800-token decode, mean of two runs, ±10% single-run variance)

Prefill is the standout number here: a ~9.4K-token prompt is ingested in about 1.7 seconds. That is ~1.45× Carnelian's 3,726 tok/s and ahead of Citron's 4,101 on the same card — and with speculation off it reaches 6,361 tok/s (~1.71× Carnelian).

![Three-engine decode race](assets/decode-race.gif)

![GPU](https://img.shields.io/badge/GPU-RX%207900%20XTX%2024GB-red) ![Model](https://img.shields.io/badge/Model-Qwen4--35B--A3B-blue) ![Context](https://img.shields.io/badge/Context-262144-green)

[Measured speed](#measured-speed) · [Three-engine comparison](#three-engine-comparison) · [Final config](#final-config) · [Reproducing it](#reproducing-it) · [Tuning notes](#tuning-notes-21-run-sweep) · [Known limitations](#known-limitations) · [References](#references)

> **TL;DR:** A measured setup for [`Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (abliterated `UD-IQ4_XS` + [`DFlash2`](https://github.com/z-lab/dflash) `zh60k` draft) on a single RX 7900 XTX 24GB using [`Strata-rdna3`](https://github.com/nicejunjie/Strata-rdna3). Prefill runs at ~5,400 tok/s (~9.4K prompt in about 1.7 seconds, ~1.45× Carnelian's 3,726 on the same card; 6,361 with speculation off), decode at ~267 tok/s (EN/CODE mean, 800-token decode), with 262K context. Includes sanitized configs, a systemd unit, a 21-run tuning sweep, and a head-to-head against [Citron](https://github.com/kazuho/citron) and [Carnelian](https://github.com/android-imdad/Carnelian) on the same card. Single-run variance is ~±10% — check the limitations before quoting these numbers.

## What this is

An ordinary desktop with one RX 7900 XTX in it, keeping this 35B MoE model (about 3B active per token) resident in VRAM as a local inference service.

This repo is the record of one evening of engine selection, parameter sweeping, and settling on a final config (2026-12-20): why `UD-IQ4_XS` over `Q4_K_S`, which speculative-decoding knobs actually matter, which ones are placebos, and which ones tank the speed the moment you flip them.

To be clear, **this is not the inference engine itself**. The engine is [`nicejunjie/Strata-rdna3`](https://github.com/nicejunjie/Strata-rdna3) (an RDNA3 fork of [`Niko1221/Strata`](https://github.com/Niko1221/Strata); measured on commit `7f59195`). What's here is the tuned config and the measured numbers.


## Measured speed

Conditions: single RX 7900 XTX 24GB, context set to `262144`. EN / ZH / CODE prompts each decode 800 tokens; prefill uses a ~9.4K-token prompt. Final numbers are the mean of two runs — speculative acceptance has some randomness in it, so ±10% run to run is normal.

| Config | EN | ZH | CODE | Prefill |
| --- | ---: | ---: | ---: | ---: |
| **Strata-rdna3 final** (UD-IQ4_XS + DFlash2 zh60k, spec8 / conf 0.65) | **~206** | **~168** | **~328** | **~5,400** |
| Strata-rdna3, no speculation | 134.7 | 132.9 | 138.8 | 6,361 |
| Citron Q4_K_S + DFlash2 | 178 | 146 | 288 | 4,101 |
| Citron, no speculation | 164 | 165 | 170 | — |
| Carnelian MTP | 148.5 | 113.7 | 210.4 | 3,726 |

All units are `tok/s`. The ~267 in the header is the mean of EN (~206) and CODE (~328) only — ZH is not in it; all three raw numbers are in the table above.

![Decode comparison across three engines](assets/decode-comparison.png)

![Prefill comparison across three engines](assets/prefill-comparison.png)

The same-prompt decode race GIF is at the top of this page (CODE, 800 tokens, scaled to the measured speeds above, 0.5× slow motion; finish times are the real elapsed times).

A few details worth knowing:

- **Code is way faster**: CODE beats EN and ZH by a lot, simply because code is regular and repetitive, so DFlash2 guesses well. Chinese has the lowest acceptance rate and the lowest speed.
- **Speculation costs a bit of prefill**: without it, prefill hits 6,361 (about 5,400 with it on). Speculative decoding only speeds up generation, not prefill — if your workload is huge prompts with tiny replies, do that math yourself.
- **Don't pick an engine on raw numbers alone**: with speculation off, Citron (164/165/170) is actually faster than Strata, but with speculation fully on, Strata pulls ahead. What matters is the end-to-end speed of the setup you actually run.

## Three-engine comparison

Same card, same model family, measured on the same day:

| Dimension | Strata-rdna3 | Citron | Carnelian |
| --- | --- | --- | --- |
| Quantization | UD-IQ4_XS (4.569 bpw, 20.5GB) | Q4_K_S (4.50 bpw, 20.92GB) | — |
| Speculation | DFlash2 zh60k | DFlash2 | MTP |
| EN / ZH / CODE | 206 / 168 / 328 | 178 / 146 / 288 | 148.5 / 113.7 / 210.4 |
| Prefill | ~5,400 | 4,101 | 3,726 |
| Role here | Recommended config | Fallback | Comparison baseline |

Quantization quality is basically a wash: [GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) `Q4_K_S` averages 79.91; `UD-IQ4_XS` scores 95.2% accuracy (vs 95.3% for BF16) with KLD 0.04755. `UD-IQ4_XS` won not on quality but because an abliterated build exists off the shelf, and because Strata's prefill + DFlash2 combo is simply faster.

## Final config

```bash
--spec 8 --draft-conf 0.65 --prefill 8192 --kv int8 --kv-grow
--vram-reserve-mib 512 --conversation-cache-mib 8192 --conversation-cache-slots 8
```

Context `262144`, GR optimizations left at their defaults (on), all expert layers resident in VRAM.

The full sanitized config is in `config/cfg-prod.example.json`; the launch script and systemd unit examples are `config/run-strata-rdna3.example.sh` and `config/strata-rdna3.service.example`. Paths are placeholders — adjust them for your machine.

> **Security note**: this config sets no API key, and the service binds `0.0.0.0:8080` with no auth. That's fine on a trusted LAN and nowhere else. If you expose it, put a reverse proxy with auth in front.

## Reproducing it

1. **Build the engine**: follow `rdna3/README.md` in `nicejunjie/Strata-rdna3` (`gfx1100` + `rocWMMA` + TheRock ROCm wheels). Measured on commit `7f59195`; upstream may rename flags later, so upstream docs win if they disagree.
2. **Get the model**: download `UD-IQ4_XS` from [`lavendercomputing/Qwen4-35B-A3B-abliterated-GGUF`](https://huggingface.co/lavendercomputing/Qwen4-35B-A3B-abliterated-GGUF) — two shards, about 32GB total (shard1 20.52GB + PLE shard2 11.52GB). No weights in this repo. Heads-up: this is the abliterated build, it will comply with harmful requests, don't put it in front of the public. If you don't need that, use the stock weights instead — same speed class (see the "stock" row in the sweep table).
3. **Pack it**: follow the Strata-rdna3 Qwen4 docs to pack the GGUF into `pack + trunk` form, and have the DFlash2 draft pack and `zh60k` draft vocab ready.
4. **Edit the config**: replace `<user>` and the model paths in `config/cfg-prod.example.json` with yours, and check `gpu` against `HIP_VISIBLE_DEVICES` — on a multi-GPU box both have to point at the RX 7900 XTX. The example says `0`; change it to match your machine.
5. **Start it**: run `bash config/run-strata-rdna3.example.sh`, or set up the systemd unit for boot-time start. Cold load takes about 25 seconds; once `curl http://127.0.0.1:8080/health` returns `ok`, you're in. The API is OpenAI-compatible, model id `qwen4-35b-a3b-ud-iq4xs-uncensored-rdna3`.

**Do the disk math first**: what actually stays on disk is `trunk` (~19GB) + `PLE shard2` (~11GB) + `pack`. After extracting the trunk you can delete the downloaded shard1 to reclaim space. Check your headroom before deleting old models to make room.

## Tuning notes (21-run sweep)

Full table in `benchmarks/sweep-2026-12-20.csv`. After a full evening of sweeping, these are the conclusions that actually held up:

* **Don't turn GR off**: Chinese dropped from 163 to 151, about 13% slower overall. Upstream has reports of a GR reduction correctness issue under dual-GPU TP2; on a single card I couldn't reproduce it and spot-checked output looked fine. If it bothers you, turn it off and eat the 13%.
* **`--prefill 16384` is a trap**: on the abliterated run, prefill fell off a cliff from ~5,400 to 2,342. The final config uses `8192`; `4096` was fine too.
* **`--draft-conf 0.65` is the sweet spot**: at `0.35` Chinese sagged, at `0.8` English and code started falling back. `--spec` 8 and 10 were about equal, 6 was clearly worse, so 8 it is.
* **`conversation-cache` is free to enable**: helps a lot on repeated prompts, doesn't slow cold start. It got `8192MiB` / `8 slots`.
* **Abliterated doesn't cost speed**: stock and abliterated weights ran in the same band; the small differences across runs were speculative-acceptance noise, not the weights.

![Key tuning conclusions](assets/tuning-conclusions.png)

## Known limitations

* **±10% is normal noise**: don't treat any single run as truth; the final numbers are two-run means. If your reproduction lands within 10%, you've matched it.
* **Chinese is the weak spot**: 168 tok/s, and the most sensitive to `draft-conf`. If your workload is mostly Chinese, budget for that tier.
* **Single stream only**: Strata running Qwen4 handles one stream at a time; concurrent requests queue. Not for multi-user serving.
* **Very long context is untested**: context is set to `262144`, but the measured prompts were only ~9.4K. Upstream mentions host-kernel trouble with very long prompts (~500K) on a single card; I didn't test anywhere near that.
* **No auth**: see the security note above.
* **Numbers are tied to this setup**: this card, this commit, this quantization. Change the GPU (even to another RDNA3 card) or upgrade the engine, and you should re-measure.

## Repo layout

```text
README.md / README.zh-CN.md / README.ja.md / README.ko.md / README.es.md /
README.de.md / README.fr.md / README.ru.md / README.pt-BR.md   (translations)
config/              sanitized config, launch script, systemd unit example
benchmarks/          full sweep CSV, three-engine comparison data
assets/              charts, decode race GIF
```

## References

### Engines

- [nicejunjie/Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3) — the engine measured here, an RDNA3 fork of Strata; the final config and sweep are based on it (commit `7f59195`).
- [Niko1221/Strata](https://github.com/Niko1221/Strata) — common upstream of Strata-rdna3 and Carnelian.
- [kazuho/citron](https://github.com/kazuho/citron) — one of the comparison engines, Ruby + Vulkan, hard-coded for Qwen4 on a single 7900 XTX; since renamed Citri, the old link redirects to `citri-qwen4-rx7900xtx`.
- [android-imdad/Carnelian](https://github.com/android-imdad/Carnelian) — the comparison baseline, a ROCm/HIP 7900 XTX fork of Strata; measured here in its MTP mode.

### Models and quantization

- [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) — base model, 35B MoE with about 3B active per token.
- [lavendercomputing/Qwen4-35B-A3B-abliterated-GGUF](https://huggingface.co/lavendercomputing/Qwen4-35B-A3B-abliterated-GGUF) — the abliterated weights measured here; take the two `UD-IQ4_XS` shards.
- [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) — stock source of the `UD-IQ4_XS` quantization; swap this in if you don't want the abliterated build, same speed class.
- [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) — source of the GSQ-RCO `Q4_K_S` used for the Citron comparison; the 79.91 average comes from this model card.

### Speculative decoding

- [z-lab/dflash](https://github.com/z-lab/dflash) — official DFlash/DFlash2 repo; here it's the DFlash2 draft with the `zh60k` draft vocab.
- [DFlash: Block Diffusion for Flash Speculative Decoding](https://arxiv.org/abs/2602.06036) — the DFlash paper (arXiv:2602.06036).
- [incoai/Qwen4-35B-A3B-DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) — DFlash2 draft model card for Qwen4-35B-A3B.

*If this recipe saved you some tuning time, a ⭐ star helps other RDNA3 owners find it.*

## License

Configs and docs in this repo are MIT. The engine and model weights follow their upstream licenses (`Strata-rdna3` is MIT, the Qwen4 base model is Apache 2.0, and the abliterated build is covered by its model card).
