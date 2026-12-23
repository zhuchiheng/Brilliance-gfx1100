# Qwen4-35B-A3B on Radeon RX 7900 XTX

A reproducible Strata HIP/DFlash2 case study on a single 24 GB RDNA3 GPU, using the OpenUncensored Q4_K_M target and a Q8_0 DFlash2 draft. The benchmark used OpenCode 2.4.4, one active stream, xhigh reasoning and a 262,144-token context limit.

| Paired OpenCode run | Three-short-task decode | Content pass | Strict pass |
| --- | ---: | ---: | ---: |
| Width 3 → 6, greedy | **172.28 → 210.18 token/s (+22.0%)** | 13/13 → 13/13 | 7/13 → 8/13 |
| Width 3 → 6, default sampling | **163.70 → 189.64 token/s (+15.8%)** | 12/13 → 13/13 | 7/13 → 5/13 |
| Width 3 → 4, later deployment configuration, default sampling | **183.59 → 205.03 token/s** | 99/124 → 95/124 | 65/124 → 61/124 |

The short-task number is the geometric mean of first-request server decode rates for arrays, SQLite and Chinese scheduling. It includes reasoning tokens. Prefill, first-visible-text latency and end-to-end times have separate fields in the evidence. Each of the first two rows compares only `--spec` and `--draft-cap`, with the same engine, target, draft and uniform expert profile across both arms. The 128-task deployment comparison yielded 124 valid pairs.

- [中文技术文章](ARTICLE.zh-CN.md)
- [Build and reproduce](REPRODUCE.md)
- [Per-task timings and grades](evidence.json), [tabular benchmark data](metrics.csv), and [recorded short requests](requests.json)
- [Strata source patch](strata-gfx1100.patch), [portable configuration](engine-template.json), and [asset checksums](SHA256SUMS.txt)

Run `python3 replay.py verify` to recompute both headline values from the published records. The repository contains MIT-licensed code and benchmark artifacts. Model and draft weights come from their original Hugging Face repositories. [License](LICENSE)

[Hugging Face benchmark dataset](https://huggingface.co/datasets/sikianri/qwen4-35b-a3b-rdna3)
