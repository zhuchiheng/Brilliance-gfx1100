# Qwen4-35B-A3B Benchmark Matrix: Quantization × Hardware × Engine

![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square) ![Stars](https://img.shields.io/github/stars/lifeidle/qwen4-35b-a3b-benchmarks?style=flat-square) ![Last commit](https://img.shields.io/github/last-commit/lifeidle/qwen4-35b-a3b-benchmarks?style=flat-square) ![137 data rows](https://img.shields.io/badge/137-data%20rows-blue?style=flat-square) ![43 engines](https://img.shields.io/badge/43-engines-purple?style=flat-square) ![9 charts](https://img.shields.io/badge/9-charts-orange?style=flat-square) ![15 quant families](https://img.shields.io/badge/15-quant%20families-green?style=flat-square)

English · [简体中文](README.zh.md)

## Three images: pick a model -> choose engine & quant -> read the runs

### 1. Pick a model: estimated score after quantization (shared first image)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/unified/local-quant/unified-quant-dark-en.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/unified/local-quant/unified-quant-light-en.png">
  <img src="assets/unified/local-quant/unified-quant-light-en.png" alt="Estimated score after quantization: GGUF size x full score x fidelity">
</picture>

### 2. Choose the engine & quant tier: match your VRAM

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/decision/hardware-map-en-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/decision/hardware-map-en.png">
  <img src="assets/decision/hardware-map-en.png" alt="Hardware lookup map: VRAM tier x engine family x speed range">
</picture>

### 3. Read the speed: device x quant model x engine

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/decision/speed-by-hardware-en-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/decision/speed-by-hardware-en.png">
  <img src="assets/decision/speed-by-hardware-en.png" alt="All single-stream decode speed: device x quant model x engine (132 runs)">
</picture>

> 137 runs (107 community/author first-hand, 30 official/institutional); each carries three tags L1 hardware/VRAM x L2 quantization x L3 engine; ⚠ = derivative weights / short-prompt peaks / SSD streaming etc., aggregate never mixed with single-stream; image 1 is a directional estimate, method in [data.json](assets/unified/local-quant/data.json). Interactive: [quant selector](assets/unified/local-quant/interactive.html) · [hardware guide](assets/hardware-guide.html) · [offline matrix](assets/matrix3d.html) · [online 4D matrix](https://models.specul.com/benchmark/matrix4d.html) · per-run data: [BENCHMARKS](assets/BENCHMARKS.md)

**Keywords:** Qwen4-35B-A3B benchmark, quantization matrix, speed and quality comparison, GGUF, Unsloth, llama.cpp, Basalt, Strata, vLLM, SGLang, TokenSpeed, FreeToken, RTX 3090, RTX 5090, RTX 5060 Ti, V100, Mac M5, MI355X, B200, MTP, Engram, HIP EP, Emerald, Strix Halo.

> Main content: public "quant tier x hardware x engine" quick-reference tables and detail (below and [BENCHMARKS.md](assets/BENCHMARKS.md)); all charts support light/dark themes.

**Start here: pick a tier**

| Tier | First-choice route | Representative decode | Watch out |
| --- | --- | --- | --- |
| **≤12GB** | UD-IQ2_XXS + llama.cpp, Engram on SSD | 24–104 tok/s; 8GB+big RAM 95; Magnitude 77 ⚠ | 2-bit quality loss; most experts on CPU/RAM |
| **16GB** | UD-Q4_K_XL + llama.cpp / Basalt Ada; seppia short prompt | 43–120 tok/s; Hybrid MTP 114.3 | Ada build is community-only; sensitive to KV / pinned memory |
| **24GB** | UD-IQ4_XS + llama.cpp/MTP; Strata; Basalt NVFP4; FreeToken | 109–344 tok/s; Basalt 344 / Strata 265 (5090 Laptop, same box) | Use llama.cpp for long prefill; 8-stream aggregates are not single-stream |
| **32GB+** | NVFP4 + MTP (Basalt); UD-Q4_K_XL + MTP | 224–351 tok/s | Chat vs structured prompt differ; do not mix with short-prompt peaks |
| **Unified RAM** | Strata Metal / oMLX / Splash / Emerald / HIP EP; Magnitude ⚠ | 36–230 tok/s; Emerald solo 208–213 | SSD session / mmap depends on host memory |
| **Server / multi-GPU** | TokenSpeed MXFP4, SGLang+EAGLE, vLLM FP8 TP2; 2×5060 Ti Strata | 153–673 tok/s | Concurrency and ISL/OSL differ; not a single-stream race |

**Full lookup, grouped by tier (all 137 runs · one table · fastest first within each tier)**

> Tier order: 8GB → 10GB → 12GB → 16GB → 24GB → 32GB → 48GB+ → Unified → Server → Multi-GPU; ⚠ = derivative weights / short-prompt peaks / SSD streaming etc.; aggregate noted but never counted as single-stream; the #id in the source column maps to the full config (context / prefill / memory) in [BENCHMARKS](assets/BENCHMARKS.md).

| <sub>Tier</sub> | <sub>Hardware</sub> | <sub>Engine</sub> | <sub>Quant</sub> | <sub>Decode tok/s</sub> | <sub>Quality / conditions</sub> | <sub>Source</sub> |
|---|---|---|---|---|---|---|
| <sub>8GB</sub> | <sub>8GB 显存游戏本（​Windows 便携包）</sub> | <sub>Qwen4-​8G-​Turbo 自研引擎（​Win64 便携包）</sub> | <sub>无审查混合精度（​⚠ 衍生）​+​ 多模态</sub> | <sub>峰值 186.67 tok/​s（​标题口径，​未列条件）​；​99.80% Agent 前缀缓存</sub> | <sub>⚠ ⚠ 无审查衍生版；​峰值口径、​无第三方复现；​HF 便携包 TRIPqing/​Qwen4-​8G-​Turbo-​Win64</sub> | <sub><a href="https://github.com/appergb/Qwen4-8G-Turbo">#114 Qwen4-​8G-​Turbo</a></sub> |
| <sub>8GB</sub> | <sub>RTX 3070 Ti 8GB +​ 32GB RAM</sub> | <sub>Atomic Engine r3（​strata-​poly…</sub> | <sub>Q4_​K_​M（​同 UD-​Q4_​K_​M 文件换引擎）</sub> | <sub>Atomic 70.4（​HTTP）​/​ 79.85–​82（​直接）​vs Strata plain 51.22；​1.4×</sub> | <sub>MTP 接受率 ~98%（​代码任务 251/​257）​；​单请求串行；​官方 74.2 用更低量化 AD-​IQ3_​S 不可直接比</sub> | <sub><a href="https://dev.to/8gblab/qwen4-35b-a3b-hits-704-toks-on-8gb-vram-swapping-the-engine-not-the-quantization-gave-a-14x-40ce">#70 dev.to</a></sub> |
| <sub>8GB</sub> | <sub>RTX 4070 Laptop 8GB +​ 16GB RAM</sub> | <sub>Atomic Engine（​PolyStrata fork…</sub> | <sub>AD-​IQ2_​XS（​AtomicChat 量化…</sub> | <sub>62.8 @2K /​ 58.5 @32K（​IQ2_​XS）​；​IQ3_​S 39.7/​37.6…</sub> | <sub>官方基准：​thinking off，​temp 0，​512 输出；​vs llama.cpp 8GB/​12GB 卡快 2.6–​3.1×…</sub> | <sub><a href="https://github.com/atomicbot-ai/atomic-chat">#68 atomic-​chat</a></sub> |
| <sub>8GB</sub> | <sub>Ryzen AI（​XDNA2 NPU）​+​ RTX 40xx 8GB +​ CPU…</sub> | <sub>Polymerase（​FastFlowLM CUDA 模块 +​ 补丁）</sub> | <sub>Q4 +​ 21.7 GB mmap Engram 表…</sub> | <sub>1K 解码 35.4（​stock 13.2，​2.7×）</sub> | <sub>top-​1 一致 92–​98%；​NLL 变化 ±0.011 nats/​token；​Linux 实测</sub> | <sub><a href="https://github.com/tcsenpai/polymerase">#135 polymerase</a></sub> |
| <sub>8GB</sub> | <sub>RX 7600 8GB +​ 60GB RAM</sub> | <sub>llama.cpp HIP</sub> | <sub>Q4_​K_​XL，​q8_​0 KV，​-​-​n-​cpu-​moe 99</sub> | <sub>24–​31</sub> | <sub>16K/​33K/​61K/​130K 召回 4/​4；​TurboQuant KV 反慢 20%</sub> | <sub><a href="https://llamaperf.com/report/443fac61-2aa9-4480-8975-6ae88be0daa5">#31 llamaperf</a></sub> |
| <sub>10GB</sub> | <sub>RTX 3080 10GB +​ i7-​14700K +​ 64GB RAM（​Windows）</sub> | <sub>Strata（​MTP 投机解码开）</sub> | <sub>Heretic v3 UD-​Q4_​K_​XL（​⚠ 衍生量化变体）​…</sub> | <sub>134.4 中位；​短提示 103.2–​109.3 write /​ 781.7–​852.8 read…</sub> | <sub>⚠ ⚠ 衍生量化（​Heretic v3）​；​每提示用全新随机 id 排除缓存；​10GB 卡装不下需系统内存</sub> | <sub><a href="https://llamaperf.com/report/db3beee3-4e1c-4c24-b956-1e4c2101740a">#91 llamaperf</a></sub> |
| <sub>12GB</sub> | <sub>RTX 3060 12GB +​ Ryzen 7 3700X +​ 96GB DDR4</sub> | <sub>llama.cpp b12973 CUDA 12.4</sub> | <sub>UD-​Q4_​K_​M +​ MTP Q8_​0…</sub> | <sub>16.04（​默认）​→ 28.08（​Q8 KV）​→ 40.49（​n-​max2 +​ b1024 +​ cache5120）​…</sub> | <sub>120K needle 6/​6；​冷启动读盘 87s；​系统内存峰值 25–​38GB</sub> | <sub><a href="https://blog.757688.xyz/qwen4-35b-a3b-local-test-rtx-3060-12gb-40-tps-guide">#N2 玩客笔记</a></sub> |
| <sub>12GB</sub> | <sub>RTX 3060 12GB +​ 32GB DDR4</sub> | <sub>Basalt（​MTP 投机，​4 draft tokens）</sub> | <sub>UD-​Q4_​K_​XL（​⚠ abliterated 无审查微调权重）</sub> | <sub>75.0 tok/​s gen；​prefill 2000</sub> | <sub>⚠ ⚠ 衍生权重（​abliterated 微调）​；​单一用户报告推荐配置，​无详细方法/​质量评测；​llamaPerf 聚合口径</sub> | <sub><a href="https://llamaperf.com/report/4b1396af-d58c-4f9c-a5d4-561527b44e1a">#96 llamaperf</a></sub> |
| <sub>12GB</sub> | <sub>RTX 4070 SUPER 12GB（​Windows 11）</sub> | <sub>JetBrains Strata fork…</sub> | <sub>Unsloth UD-​Q3_​K_​XL…</sub> | <sub>167 tok/​s 峰值（​长思考代码 162）​；​450K 时 162…</sub> | <sub>57/​100 JetBrains 私有编码基准（​持平 full server FP8）​…</sub> | <sub><a href="https://blog.jetbrains.com/junie/2026/12/qwen4-35b-junie-local">#99 JetBrains</a></sub> |
| <sub>12GB</sub> | <sub>RTX 3060 12GB +​ 16GB DDR4</sub> | <sub>invram-​run runtime…</sub> | <sub>Gauss8D 2.13-​bit experts…</sub> | <sub>86.5 平均（​32 floor–​136 peak）​；​plain ~73…</sub> | <sub>⚠ 2.13-​bit 极限量化：​WikiText-​2 KLD 0.57（​大量化 0.05–​0.26）​…</sub> | <sub><a href="https://llamaperf.com/report/93da2d0b-0f54-4929-889d-2d3a35fb0ea8">#89 llamaperf</a></sub> |
| <sub>12GB</sub> | <sub>RTX 4070 12GB /​ 4070+​3060</sub> | <sub>Strata 0.2.26 vs llama.cpp b12974</sub> | <sub>ggml-​org Q4_​K_​M</sub> | <sub>104（​Strata 单卡）​vs 46.5（​llama）​；​双卡 75 vs 21</sub> | <sub>2014 Xeon X99 +​ 128GB DDR3；​Strata 2.9 J/​token vs llama 4.5</sub> | <sub><a href="https://wpnews.pro/news/qwen4-on-a-2014-xeon-reaches-104-tokens-per-second-strata-against-llama-cpp">#27 Gian Luca…</a></sub> |
| <sub>12GB</sub> | <sub>RTX 3060 12GB +​ 32GB RAM</sub> | <sub>Magnitude v0.3.20（​开发者自测）</sub> | <sub>NVFP4（​RadixArk ModelOpt）​44GB…</sub> | <sub>77（​旧版 46，​纵向 +​67%）</sub> | <sub>⚠️同上口径；​PCIe 3.0 SSD 流式，​非第三方、​非横比</sub> | <sub><a href="community/magnitude-v0320-nvfp4/README.md">#45 Magnitude</a></sub> |
| <sub>12GB</sub> | <sub>RTX 3060 12GB +​ i5-​14600K +​ 32GB RAM</sub> | <sub>llama.cpp master</sub> | <sub>UD-​IQ2_​XXS（​权重 11.9GB，​Engram 留 SSD）</sub> | <sub>37 → 60（​MoE缓存）​→ ~71（​KV q8_​0/​q4_​0 +​ MTP n=​1）</sub> | <sub>个人 54 题测试集表现优于此前所有本地模型；​agent 任务可用</sub> | <sub><a href="https://jeena.net/qwen4-35b-a3b">#N1 Jeena 个人博客</a></sub> |
| <sub>16GB</sub> | <sub>Tesla V100-​SXM2-​16GB（​HBM2 900GB/​s）​+​ Ryzen 7…</sub> | <sub>llama.cpp b12973 CUDA 12.4</sub> | <sub>UD-​Q4_​K_​M +​ MTP Q8_​0</sub> | <sub>128K 69.47（​cache 7424MiB）​；​256K 55.20（​cache 4608MiB）</sub> | <sub>MTP 接受率 52–​54%；​1024 生成预算全用于思考；​满长文检索 not_​run</sub> | <sub><a href="https://blog.757688.xyz/qwen4-35b-a3b-local-test-rtx-3060-12gb-40-tps-guide">#N3 玩客笔记</a></sub> |
| <sub>16GB</sub> | <sub>AMD RX 9070 XT 16GB（​RDNA4 gfx1201…</sub> | <sub>Radiance 2.9.0 [EXP]…</sub> | <sub>gostar77 IQ5R-​DF2…</sub> | <sub>373.7 HumanEval+​ 平均 /​ 553.6 峰值；​16 并发聚合 944.2（​318.2W，​0 错误）</sub> | <sub>AIME 2025 93.33%（​28/​30 @268.5 tok/​s）​；​评分 5/​5…</sub> | <sub><a href="https://llamaperf.com/report/d772e82c-bb71-47a5-a62d-8c8c168fe34e">#67 llamaperf</a></sub> |
| <sub>16GB</sub> | <sub>PlayStation 5（​PS5 Linux，​RDNA2 Vulkan，​128K）</sub> | <sub>PS5 Linux Vulkan（​Citron port +​…</sub> | <sub>Swift-​Qwen4-​35B-​A3B GGUF…</sub> | <sub>写作 ~97–​100；​文件编辑 n-​gram 150–​200；​预填 430–​550</sub> | <sub>同机 PS5LM ~30、​llama.cpp PS5 Linux 53–​68；​Glimmer 1.5 同机 ~19</sub> | <sub><a href="https://github.com/ilukinov/ps5-linux-llm">#130 ps5-​linux-​llm</a></sub> |
| <sub>16GB</sub> | <sub>RTX 4060 Ti 16GB（​Ada sm_​89）</sub> | <sub>Basalt 0.5.7 社区 Ada 构建</sub> | <sub>UD-​Q4_​K_​XL v3（​含 MTP drafter）</sub> | <sub>65.7 @8K int8；​58.6 @32K k8v4；​52.5 @128K；​46.9 @256K…</sub> | <sub>Hybrid MTP 8K：​code 99.6（​depth2）​/​ json 114.3（​depth3）​…</sub> | <sub><a href="community/rtx4060ti-16gb-basalt/README.md">#36 issue #2</a></sub> |
| <sub>16GB</sub> | <sub>NVIDIA RTX 4060 Ti 16GB +​ Ryzen 7 9700X +​…</sub> | <sub>PolyStrata v0.2.20-​poly.16-​rc.3…</sub> | <sub>dealignai Q4_​K_​M（​去审查）​+​ Q4 MTP +​…</sub> | <sub>短中代码 99.4–​118.8（​峰值 120.3）​；​中文深度思考 129.2…</sub> | <sub>⚠ 488K 15/​15 满分；​全程 0 内存压力；​⚠ 去审查 Q4_​K_​M +​ 定制引擎分支</sub> | <sub><a href="https://github.com/Drwho9726/qwen4-16gb-512k-steady">#109 qwen4-​16gb-​512k-​steady</a></sub> |
| <sub>16GB</sub> | <sub>NVIDIA RTX 5060 Ti 16GB +​ 64GB DDR5-​5200…</sub> | <sub>Strata 0.2.33（​engine 0.1.83，​CUDA 13…</sub> | <sub>Hybrid：​RadixArk NVFP4 路由专家 +​…</sub> | <sub>prose 126.1 /​ new code 174.2 /​ code edit 268.2…</sub> | <sub>同一台 5060 Ti 16GB 的专家 A/​B；​agents 1/​2/​4/​6 =​ 24/​26/​43/​66 s；​专家槽 4,306</sub> | <sub><a href="https://github.com/CheneyX2000/qwen4-strata-16gb">#108 qwen4-​strata-​16gb</a></sub> |
| <sub>16GB</sub> | <sub>AMD Radeon RX 9070 XT 16GB（​gfx1201，​Windows 11）</sub> | <sub>Strata 0.1.84（​HIP，​Windows）</sub> | <sub>Unsloth UD-​IQ4_​XS…</sub> | <sub>151.0（​engine；​150.4 /​ 151.6）​；​波动 68–​263 随机器状态</sub> | <sub>⚠ 视觉开启；​⚠ abliterated 去审查衍生权重；​同机 UD-​Q4_​K_​XL 不稳定</sub> | <sub><a href="https://github.com/kaze985/qwen4-35b-strata-tuning">#112 qwen4-​35b-​strata-​tuning</a></sub> |
| <sub>16GB</sub> | <sub>RTX 5060 Ti 16GB（​sm_​120，​31 GiB RAM）</sub> | <sub>tqLLM 3.0.0（​YTan2000）</sub> | <sub>TQT（​4.125 bpw，​29.21 GiB）​+​ MTP</sub> | <sub>79.7–​84.9 @2K /​ 71.3–​74.4 @7K /​ 40.8–​43.0 @27K…</sub> | <sub>vs 2.0.0 提速 1.40×（​7K decode）​；​16GB DFlash2 多轮 0 Xid/​OOM</sub> | <sub><a href="https://tqllm.com/performance.html">#85 tqLLM</a></sub> |
| <sub>16GB</sub> | <sub>Tesla V100 16GB（​sm_​70，​单卡）</sub> | <sub>tqLLM 3.0.0（​YTan2000）</sub> | <sub>TQ_​XS（​FNT-​512，​25.32 GiB）​+​ MTP d5</sub> | <sub>157.7 @8K /​ 127.8 @128K；​峰值 237.1</sub> | <sub>vs 2.0.0 提速 2.97×（​128K decode 2.10× /​ wall 1.89×）​…</sub> | <sub><a href="https://tqllm.com/performance.html">#84 tqLLM</a></sub> |
| <sub>16GB</sub> | <sub>AMD RX 9070 XT 16GB（​gfx1201，​RDNA4 Wave32 HIP）</sub> | <sub>LookAtMyQuant RDNA4 fork…</sub> | <sub>LookAtMyQuant 11.8 GB…</sub> | <sub>greedy MTP 123–​137；​采样 MTP 104–​113；​plain 81–​84…</sub> | <sub>较 stock ROCm 预填 9.3×；​AIME 95.3% /​ GPQA 95.3%（​18.6GB 档）</sub> | <sub><a href="https://github.com/mxft/lookatmyquant-rdna4">#128 lookatmyquant-​rdna4</a></sub> |
| <sub>16GB</sub> | <sub>RTX 5080 Laptop 16GB /​ RTX 4090 24GB…</sub> | <sub>Google LiteRT-​LM（​TensorRT-​RTX 加速…</sub> | <sub>LiteRT-​LM 单文件 .litertlm：​Q3…</sub> | <sub>5080 Laptop Q2 125 tok/​s（​256K 零 OOM）​；​4090 Q4 198</sub> | <sub>官方称单 token 常规解码、​未启用 MTP；​Q3 HumanEval 92.1%（​vs Q4 88.4%）​，​显存省 16%…</sub> | <sub><a href="https://www.163.com/dy/article/LEC4GP6G0511CPVM.html">#101 163.com</a></sub> |
| <sub>16GB</sub> | <sub>AMD RX 9070 XT 16GB（​RDNA4，​ROCm 7.2…</sub> | <sub>Strata v0.2.33（​amd-​one route）</sub> | <sub>ISTA-​DASLab GSQ-​RCO IQ3_​XXS…</sub> | <sub>171.3 tok/​s（​HumanEval+​ avg；​295.5 med /​ 325.0 peak）</sub> | <sub>HumanEval+​ 94.51% Base /​ 90.85% Plus（​149/​164，​自称 16GB 本地纪录）​…</sub> | <sub><a href="https://llamaperf.com/report/77a01365-7fc2-41e4-b0ba-55fcc650c79c">#98 llamaperf</a></sub> |
| <sub>16GB</sub> | <sub>NVIDIA RTX 5060 Ti 16GB +​ 64GB DDR5-​5200…</sub> | <sub>Strata 0.2.33（​engine 0.1.83，​CUDA 13）</sub> | <sub>Strata Ultra 专家包（​基线）</sub> | <sub>prose 76.5 /​ new code 109.8 /​ code edit 153.8…</sub> | <sub>同机对照 Hybrid 的基线（​Hybrid 解码 1.42–​1.74×）​；​专家槽 2,483</sub> | <sub><a href="https://github.com/CheneyX2000/qwen4-strata-16gb">#107 qwen4-​strata-​16gb</a></sub> |
| <sub>16GB</sub> | <sub>RTX 5060 Ti 16GB</sub> | <sub>Basalt</sub> | <sub>NVFP4 pack +​ MTP</sub> | <sub>104 对话 /​ 139 结构化 /​ 100 散文</sub> | <sub>专家命中率 99.5%</sub> | <sub><a href="https://github.com/jesdga95/basalt/pull/1263">#6 PR #1263</a></sub> |
| <sub>16GB</sub> | <sub>RTX 4080 SUPER 16GB</sub> | <sub>Seppia v0.6.3（​Windows 原生）</sub> | <sub>UD-​IQ4_​XS +​ Seal2 +​ DFlash2…</sub> | <sub>127.50</sub> | <sub>三轮端到端中位 100.03 tok/​s；​首 token P50 219.6 ms；​需释放主机内存</sub> | <sub><a href="community/rtx4080super-seppia/README.md">#39 community</a></sub> |
| <sub>16GB</sub> | <sub>RTX 5080 16GB</sub> | <sub>llama.cpp</sub> | <sub>UD-​IQ2_​XXS +​ IQ4_​NL Engram</sub> | <sub>~120</sub> | <sub>2-​bit，​质量下降</sub> | <sub><a href="https://huggingface.co/Jfish123/Qwen4-35B-A3B-Smart-16GB-GGUF">#10 Jfish123</a></sub> |
| <sub>16GB</sub> | <sub>RTX 5080 16GB</sub> | <sub>llama.cpp</sub> | <sub>UD-​IQ1_​M +​ IQ4_​NL Engram</sub> | <sub>~89</sub> | <sub>1-​bit 类，​只为超长上下文</sub> | <sub><a href="https://huggingface.co/Jfish123/Qwen4-35B-A3B-256K-16GB-GGUF">#11 Jfish123</a></sub> |
| <sub>16GB</sub> | <sub>1× V100 16GB</sub> | <sub>Strata q4_​lite</sub> | <sub>UD-​Q4_​K_​M</sub> | <sub>77.8</sub> | <sub>—</sub> | <sub><a href="https://github.com/Niko1221/Strata/pull/7774">#13 PR #7774</a></sub> |
| <sub>16GB</sub> | <sub>RTX 5060 Ti 16GB +​ 128GB RAM（​驱动 621.47）</sub> | <sub>llama.cpp b12977 CUDA 13.5</sub> | <sub>ggml-​org Q4_​K_​M（​36GB）​，​f16 KV…</sub> | <sub>43 基线 → 48–​51（​MTP n=​1，​+​26%）​；​草稿 n=​3 掉到 31–​34（​接受率仅 37%）</sub> | <sub>工具 JSON 格式 10/​10；​思考 token 273 vs 前代 2292（​-​88%）​；​繁中有简体泄漏</sub> | <sub><a href="https://cyberq.tw/2026/12/04/qwen4-35b-a3b-real-world-test-16gb">#N4 CyberQ 赛博Q</a></sub> |
| <sub>16GB</sub> | <sub>Apple M1 Pro 16GB（​14 核 GPU，​200GB/​s…</sub> | <sub>llama.cpp patched（​what-​name…</sub> | <sub>⚠ 衍生：​Qwen4-​35B-​A3B-​Unbound v1.4…</sub> | <sub>DFlash2 off 28.23 → on 35.10（​+​24.3%，​python 36.70）​@1K…</sub> | <sub>⚠ ⚠ 衍生无审查量化（​不可与官方原版权重混排）​；​DFlash2 采纳 62–​68%；​3/​3 质量门禁…</sub> | <sub><a href="https://github.com/lifeidle/qwen4-35b-a3b-benchmarks/pull/5">#93 PR #5</a></sub> |
| <sub>16GB</sub> | <sub>RTX 4060 Ti 16GB（​Ada sm_​89）</sub> | <sub>Basalt 0.5.7 社区 Ada 构建</sub> | <sub>UD-​Q4_​K_​XL v3，​q4_​0 KV</sub> | <sub>29.3–​30.8</sub> | <sub>需短校验提示才 PASS；​无提示曾失败；​非 1M 可靠性结论</sub> | <sub><a href="community/rtx4060ti-16gb-basalt/README.md">#37 issue #2</a></sub> |
| <sub>16GB</sub> | <sub>AMD RX 9070 XT 16GB（​RDNA4，​ROCm 7.2.4…</sub> | <sub>Strata v0.2.34（​eb6613f…</sub> | <sub>GSQ-​RCO IQ3_​XXS +​ DFlash2…</sub> | <sub>174.4 avg（​HE+​ 测试，​295.5 med /​ 326.0 peak，​Strata 峰值纪录）​…</sub> | <sub>HumanEval+​ 92.68% Base /​ 89.63% Plus（​0 错误）​…</sub> | <sub><a href="https://llamaperf.com/report/af21f228-8672-4d2c-89ba-9020b9766ec1">#103 llamaperf</a></sub> |
| <sub>16GB</sub> | <sub>RTX 4060 Ti 16GB（​Ada sm_​89）</sub> | <sub>Basalt 0.5.7 社区 Ada 构建</sub> | <sub>UD-​Q4_​K_​XL v3，​teacher-​forced BF16</sub> | <sub>—</sub> | <sub>KLD 0.068–​0.082 /​ top-​1 94.75–​95.06%（​短）​…</sub> | <sub><a href="community/rtx4060ti-16gb-basalt/README.md">#38 issue #2</a></sub> |
| <sub>24GB</sub> | <sub>RTX 4090 /​ 3090 24GiB</sub> | <sub>seppia v0.5.0</sub> | <sub>UD-​IQ4_​XS +​ DFlash2 +​ seal2 KV</sub> | <sub>峰值 854.3（​4090 HumanEval）​/​ 598.3（​3090）​；​470.0 实时对话</sub> | <sub>1M 上下文 23.0/​22.4 GiB 装下；​needle 2/​2；​854 是短提示峰值，​不可与长上下文比</sub> | <sub><a href="https://github.com/sfumato-ai/seppia">#26 seppia</a></sub> |
| <sub>24GB</sub> | <sub>RTX 5090 Laptop 24GB（​63GB RAM，​双机网关）</sub> | <sub>Basalt 0.7.3（​windows-​x64，​spec 6…</sub> | <sub>Swift-​Qwen4-​35B-​A3B-​NVFP4.basalt…</sub> | <sub>xhigh 下输出 token 中位 1,295→763（​−41%）​，​墙钟 131.0→115.4s（​−12%）​…</sub> | <sub>⚠ ⚠ 衍生底座（​Swift 后训练）​，​非原版权重；​KLD 0.06564±0.00346…</sub> | <sub><a href="https://github.com/lifeidle/qwen4-35b-a3b-benchmarks/blob/main/assets/community/author-5090-laptop/production-stack-2026-12-14.md">#105 author</a></sub> |
| <sub>24GB</sub> | <sub>NVIDIA RTX 3090 24GB（​单卡，​BAR1 P2P）</sub> | <sub>seppia main d1d7b4f（​cu135）</sub> | <sub>Unsloth UD-​IQ4_​XS +​ DFlash2…</sub> | <sub>short code 691.2 /​ 680.0（​seal2）​；​长代码 541.2；​essay 297.2…</sub> | <sub>HumanEval 153/​164 stock（​SC117 155/​164）​；​1M 2/​2 needle…</sub> | <sub><a href="https://github.com/sayomiyori/qwen4-35b-a3b-lab">#119 qwen4-​35b-​a3b-​lab</a></sub> |
| <sub>24GB</sub> | <sub>NVIDIA RTX 3090 24GB（​Ampere sm_​86，​llamAmpere）</sub> | <sub>llamAmpere（​llama.cpp v1.0 Ampere…</sub> | <sub>ATX 4.6 bpw GGUF +​ DFlash2/​MTP</sub> | <sub>100K 解码 370.0（​1 用户）​/​ 413.6（​4 用户）​；​双卡 4 用户 893.0</sub> | <sub>KLD 0.017 /​ Top-​1 95.6% vs BF16；​四档 8–​24GB 实体卡验证；​MTP 与 KV 实验</sub> | <sub><a href="https://github.com/JakeATX/llamAmpere">#124 llamAmpere</a></sub> |
| <sub>24GB</sub> | <sub>RTX 5090 Laptop 24GB（​单卡）</sub> | <sub>Basalt 0.7.2（​72 组并发 1–​8 × spec 0–​8…</sub> | <sub>官方 NVFP4（​Basalt 0.7.2…</sub> | <sub>8 并发 spec6 聚合 829.5（​5 轮中位，​719.3–​844.3）​；​单请求聚合 374.4（​spec 8）​…</sub> | <sub>72 组矩阵原始数据（​basalt-​matrix.json 393KB）​…</sub> | <sub><a href="https://github.com/lifeidle/qwen4-35b-a3b-benchmarks/blob/main/assets/community/author-5090-laptop/basalt-matrix.md">#106 author</a></sub> |
| <sub>24GB</sub> | <sub>RTX 5090 Laptop 24GB</sub> | <sub>Basalt 0.7.2</sub> | <sub>Basalt NVFP4（​calibrated +​ int8…</sub> | <sub>163–​344（​代码/​推理 off 344.0；​4 并发聚合 325.7；​8 并发 spec6 聚合 829.5）</sub> | <sub>417 段对话 KLD 0.0711 /​ Top-​1 93.67% /​ 代码 97.62% /​ 推理 97.79%…</sub> | <sub><a href="https://github.com/lifeidle/qwen4-35b-a3b-benchmarks/blob/main/assets/community/author-5090-laptop/basalt-matrix.md">#48 author</a></sub> |
| <sub>24GB</sub> | <sub>NVIDIA RTX 4090 24GB（​NInfer-​all）</sub> | <sub>NInfer-​all（​RTX 4090 原生 CUDA）</sub> | <sub>⚠ Heretic V2 GSQ-​RCO IQ3_​S…</sub> | <sub>均值 606.0（​10K 501 /​ 50K 632 /​ 100K 676 /​ 200K 618）​…</sub> | <sub>⚠ ⚠ 去审查衍生权重；​配对 DFlash2 对照；​均为单流</sub> | <sub><a href="https://github.com/spk-c/ninfer-all-rtx4090">#116 ninfer-​all-​rtx4090</a></sub> |
| <sub>24GB</sub> | <sub>NVIDIA RTX 3090 Ti 24GB…</sub> | <sub>nefon（​自研 C+​+​20/​CUDA +​ HIP，​PHOTON 预填）</sub> | <sub>EXL3 4 bpw +​ DFlash2…</sub> | <sub>单流投机 291.1（​CUDA）​/​ 265.8（​HIP，​含 LoRA）​；​8 流 555.2；​4 agent 146.6</sub> | <sub>0.31 ms 250K 上下文切换；​rank-​32 LoRA 15.62 MiB、​0 开销；​30/​30 needle</sub> | <sub><a href="https://github.com/catonooka/nefon">#126 nefon</a></sub> |
| <sub>24GB</sub> | <sub>RTX 3090 24GB（​sm_​86，​单卡）</sub> | <sub>tqLLM 3.0.0（​YTan2000…</sub> | <sub>UD-​IQ4_​XS +​ MTP1207 d6…</sub> | <sub>峰值 514.1（​DFlash2 Q8）​/​ 中位 445.9（​MTP d6）​…</sub> | <sub>100% -​-​exact parity（​5 SHA）​；​vs 2.0.0 提速 2.36×（​2K wall）​/​ 1.54×…</sub> | <sub><a href="https://tqllm.com/performance.html">#83 tqLLM</a></sub> |
| <sub>24GB</sub> | <sub>RTX 4090 24GB（​单卡）</sub> | <sub>Strata（​qwen4-​opt 分支）</sub> | <sub>Kvark-​Sparkle-​2.0 推理压缩微调…</sub> | <sub>380.0 单流（​thinking off，​512 输出）​；​TTFT ~4.8s @10K</sub> | <sub>⚠ ⚠️衍生微调：​median thinking token -​47%，​AIME 精度略降…</sub> | <sub><a href="https://llamaperf.com/report/b89df61f-6e41-46b0-98f7-262d41b67132">#54 llamaperf</a></sub> |
| <sub>24GB</sub> | <sub>AMD Radeon RX 7900 XTX 24GB（​RDNA3，​Linux）</sub> | <sub>Crimson（​Rust +​ Vulkan 自研引擎）</sub> | <sub>Unsloth UD-​IQ4_​XS（​专家全驻 VRAM）</sub> | <sub>code guide 323.5 @128K /​ 319.0 @256K…</sub> | <sub>五编码任务中位；​1M 深度仍 164.5；​24GB 卡全专家驻留</sub> | <sub><a href="https://github.com/Maggus407/Crimson">#117 Crimson</a></sub> |
| <sub>24GB</sub> | <sub>2× NVIDIA RTX Pro 4000 Blackwell SFF…</sub> | <sub>Basalt NVFP4（​双卡）</sub> | <sub>Basalt NVFP4 4-​bit（​双卡）</sub> | <sub>185.0 平均（​单卡 70W）​；​单调用峰值 387</sub> | <sub>错误率 0.75–​2.0 /​ 10 答（​15 组 3 引擎 5 模型对照）​；​同硬件 Strata 84 /​ llama.cpp 71</sub> | <sub><a href="https://llamaperf.com/report/ad9c1ac8-bbc8-4438-8540-15817789eb0c">#66 llamaperf</a></sub> |
| <sub>24GB</sub> | <sub>RTX 4090 24GB（​PCIE x4，​48GB RAM，​WSL）</sub> | <sub>NInfer-​all 2026-​12-​06.2…</sub> | <sub>Unsloth UD-​IQ4_​XS +​ IQ4_​NL Engram…</sub> | <sub>短 prompt 378.3 /​ 4K 352.1 /​ 32K 363.6 /​ 128K 362.7…</sub> | <sub>35 分钟持续负载零崩溃（​1,054 fixture /​ 5,898 工具调用 /​ 0 OOM）​；​峰值显存 22,934 MiB</sub> | <sub><a href="https://ai-pulse-lab.com/articles/2026-12-07/running-qwen435ba3b-udiq4-xs-on-a-single-rtx-4090">#82 ai-​pulse-​lab</a></sub> |
| <sub>24GB</sub> | <sub>RTX 3090 24GB +​ 64GB RAM</sub> | <sub>Magnitude v0.3.20（​开发者自测）</sub> | <sub>NVFP4（​RadixArk ModelOpt）​44GB…</sub> | <sub>277（​旧版 88，​纵向 +​214%）</sub> | <sub>⚠️同上口径；​PCIe 4.0 SSD 流式，​非第三方、​非横比</sub> | <sub><a href="community/magnitude-v0320-nvfp4/README.md">#41 Magnitude</a></sub> |
| <sub>24GB</sub> | <sub>RTX 3090 24GB</sub> | <sub>inference.rs</sub> | <sub>UD-​IQ4_​XS</sub> | <sub>141 → MTP2 189 → DFlash2 265</sub> | <sub>KLD 0.0652（​R1 recipe 0.0610）</sub> | <sub><a href="https://llamaperf.com/report/94929935-5e8d-4b59-9d07-98228a99f368">#24 llamaperf</a></sub> |
| <sub>24GB</sub> | <sub>RTX 5090 Laptop 24GB</sub> | <sub>Strata 0.2.29</sub> | <sub>Strata q4-​lite 0.1.77 +​ 同目录…</sub> | <sub>84–​265（​代码/​推理 high 265.0；​reasoning off 258.7）</sub> | <sub>同机四引擎横评：​不换权重的最优选；​短问热启动 214.4（​输出仅 23–​31 token，​噪声大）</sub> | <sub><a href="https://github.com/lifeidle/qwen4-35b-a3b-benchmarks/blob/main/assets/community/author-5090-laptop/engine-benchmarks.md">#47 author</a></sub> |
| <sub>24GB</sub> | <sub>NVIDIA RTX 4090 24GB（​i9-​13900K）</sub> | <sub>Strata 0.1.83 +​ DFlash2；​T1–​T6 多引擎审计</sub> | <sub>Strata 0.2.33 +​ DFlash-​2…</sub> | <sub>263.0 @128K（​vs MTP +​20.3%）​；​GSQ-​RCO Q4_​K_​S 242.7 @120K…</sub> | <sub>三引擎 T1–​T6 审计（​完整报告在仓内）​；​llama.cpp b13400 对照</sub> | <sub><a href="https://github.com/adeism/qwen4-35b-a3b-rtx4090-audit">#113 qwen4-​35b-​a3b-​rtx4090-​audit</a></sub> |
| <sub>24GB</sub> | <sub>RTX 3090 24GB</sub> | <sub>FreeToken 0.2.3</sub> | <sub>UD-​IQ4_​XS +​ 外部 Q8_​0 MTP 头</sub> | <sub>177.0 offload /​ 198.0 fused</sub> | <sub>96/​96 greedy 一致，​短提示接受 103/​168 proposed</sub> | <sub><a href="https://github.com/UnsignedChad/qwen4-freetoken-mtp">#9 qwen4-​freetoken-​mtp</a></sub> |
| <sub>24GB</sub> | <sub>AMD Radeon RX 7900 XTX 24GB…</sub> | <sub>Tokenkessel（​Windows 原生 HIP…</sub> | <sub>GGUF（​40 层 MoE 全驻 VRAM）​+​ HIP 7</sub> | <sub>~150–​195 输出；​124K 深度仍 ~157</sub> | <sub>21,416 MiB VRAM @128K（​3.1 GB 余量）​；​~12 GB RAM 嵌入表；​约为 llama.cpp 2×</sub> | <sub><a href="https://github.com/fischerf/tokenkessel">#134 tokenkessel</a></sub> |
| <sub>24GB</sub> | <sub>RTX 4090 24GB（​单卡）</sub> | <sub>llama.cpp</sub> | <sub>DP-​20GB-​RTX4090-​PLE-​CPU…</sub> | <sub>Q4_​K_​M CUDA smoke test 191.0（​提示 159.7）</sub> | <sub>⚠ WikiText-​2 PPL 6.4624 /​ OOD PPL 2.2102 /​ KL 0.017159…</sub> | <sub><a href="https://huggingface.co/master-is-six/Qwen4-35B-A3B-Uncensored-GGUF">#N8 master-​is-​six</a></sub> |
| <sub>24GB</sub> | <sub>RTX 4090D 24GB</sub> | <sub>Strata 0.2.27 q4_​lite</sub> | <sub>Balanced 22.64GB +​ PLE-​Q4 +​ MTP</sub> | <sub>132–​143 对话，​167.7 持续解码</sub> | <sub>专家驻留 ~97%；​MTP +​27.6–​62.3%；​3/​3 needle</sub> | <sub><a href="https://mp.weixin.qq.com/s?__biz=MzAxNDMyODIzNA==&amp;mid=2453330553&amp;idx=1&amp;sn=0d2a00ebe72030090615618856dbce3b">#19 WeChat</a></sub> |
| <sub>24GB</sub> | <sub>RTX 5090 Laptop 24GB +​ 32GB RAM</sub> | <sub>Atomic Engine（​PolyStrata fork…</sub> | <sub>AD-​IQ2_​XS /​ IQ3_​S /​ Q4_​K_​M-​Compact</sub> | <sub>IQ2_​XS 158.6 @2K /​ 154.6 @32K；​IQ3_​S 151.6/​156.5…</sub> | <sub>官方基准：​thinking off，​temp 0，​512 输出；​vs llama.cpp 24GB/​32GB 卡快约 2×…</sub> | <sub><a href="https://github.com/atomicbot-ai/atomic-chat">#69 atomic-​chat</a></sub> |
| <sub>24GB</sub> | <sub>RTX 5090 Laptop 24GB</sub> | <sub>llama.cpp b12973</sub> | <sub>UD-​IQ4_​XS +​ MTP depth 1，​Q8 KV</sub> | <sub>84–​157（​代码/​推理 133–​157）</sub> | <sub>MTP +​22.5%，​draft 接受约 94.6%</sub> | <sub><a href="https://github.com/lifeidle/qwen4-35b-a3b-benchmarks/blob/main/assets/community/author-5090-laptop/README.zh-CN.md">#★ author</a></sub> |
| <sub>24GB</sub> | <sub>RTX 4090 24GB</sub> | <sub>llama.cpp b12973</sub> | <sub>UD-​Q4_​K_​XL +​ MTP1</sub> | <sub>149.6（​无 MTP 127.6）</sub> | <sub>agent 12/​12；​MTP 在 12GB 5070 上无收益</sub> | <sub><a href="https://llamaperf.com/report/5e26a1ef-0321-4e6a-b057-3aef937a5cdf">#25 llamaperf</a></sub> |
| <sub>24GB</sub> | <sub>RTX 3090 24GB</sub> | <sub>llama.cpp b12973</sub> | <sub>UD-​IQ4_​XS</sub> | <sub>109.6 基线 /​ 147.6 原生 MTP</sub> | <sub>96/​96 greedy MTP 一致</sub> | <sub><a href="https://github.com/UnsignedChad/qwen4-freetoken-mtp">#8 qwen4-​freetoken-​mtp</a></sub> |
| <sub>24GB</sub> | <sub>RTX 5090 Laptop 24GB</sub> | <sub>Magnitude 0.3.23</sub> | <sub>Magnitude NVFP4（​专家 NVFP4 +​ Q8_​0…</sub> | <sub>58–​137（​代码/​推理 high 137.0；​4 并发聚合 90.8）</sub> | <sub>⚠️ 官方估算 ~192 tok/​s 未在本机复现；​GSM8K 98.5%…</sub> | <sub><a href="https://github.com/lifeidle/qwen4-35b-a3b-benchmarks/blob/main/assets/community/author-5090-laptop/engine-benchmarks.md">#49 author</a></sub> |
| <sub>24GB</sub> | <sub>RTX 4090 24GB +​ 32GB RAM</sub> | <sub>LM Studio</sub> | <sub>UD-​IQ4_​XS，​q8_​0 KV，​-​-​n-​cpu-​moe 6</sub> | <sub>67–​84（​中位 76）</sub> | <sub>252K 输入（​含图）​TTFT 76.8 s；​MTP 代码 74→93</sub> | <sub><a href="https://llamaperf.com/report/c556d1bd-8f4a-486a-b8d0-8a9dac0b9224">#30 llamaperf</a></sub> |
| <sub>24GB</sub> | <sub>RTX 3090 24 GiB</sub> | <sub>llama.cpp b13023 CUDA 12.8</sub> | <sub>ggml-​org Q4_​K_​M，​Q8_​0 KV…</sub> | <sub>70.068</sub> | <sub>256 输出；​TTFT 66027.581 ms；​草稿接受率 65.16%</sub> | <sub><a href="community/rtx3090-llamacpp-b13023/README.md">#34 community</a></sub> |
| <sub>24GB</sub> | <sub>RTX 3090 24 GiB</sub> | <sub>llama.cpp b13023 CUDA 12.8</sub> | <sub>ggml-​org Q4_​K_​M，​Q8_​0 KV…</sub> | <sub>66.846</sub> | <sub>256 输出；​TTFT 65830.922 ms；​草稿接受率 83.21%</sub> | <sub><a href="community/rtx3090-llamacpp-b13023/README.md">#33 community</a></sub> |
| <sub>24GB</sub> | <sub>RTX 3090 24 GiB</sub> | <sub>llama.cpp b13023 CUDA 12.8</sub> | <sub>ggml-​org Q4_​K_​M，​Q8_​0 KV…</sub> | <sub>60.058</sub> | <sub>256 输出；​TTFT 66395.007 ms；​草稿接受率 47.77%</sub> | <sub><a href="community/rtx3090-llamacpp-b13023/README.md">#35 community</a></sub> |
| <sub>24GB</sub> | <sub>RTX 3090 24GB</sub> | <sub>llama.cpp</sub> | <sub>UD-​Q4_​K_​XL，​F16 KV，​draft-​MTP…</sub> | <sub>60.0</sub> | <sub>xhigh 思考，​opencode 中生成</sub> | <sub><a href="https://llamaperf.com/report/61a14a43-e42d-4358-9f70-664768f3463a">#7 llamaperf</a></sub> |
| <sub>24GB</sub> | <sub>RTX 3090 24 GiB</sub> | <sub>llama.cpp b13023 CUDA 12.8</sub> | <sub>ggml-​org Q4_​K_​M，​Q8_​0 KV…</sub> | <sub>43.627</sub> | <sub>256 输出；​TTFT 62994.079 ms</sub> | <sub><a href="community/rtx3090-llamacpp-b13023/README.md">#32 community</a></sub> |
| <sub>32GB</sub> | <sub>RTX 5090 32GB（​sm_​120a，​CUDA 13.4）</sub> | <sub>qwengine（​satellitedown C+​+​20/​CUDA…</sub> | <sub>NVFP4（​40 层路由专家常驻显存 16.88 GiB +​…</sub> | <sub>无投机 395.8 → MTP 765.8 → DFlash2 1,144.6（​草稿接受 4.57）​…</sub> | <sub>⚠ 代码任务峰值，​prose 掉到 ~410；​冷启动 4.1–​4.3s；​8K–​33K 显存 21.19–​21.45 GiB…</sub> | <sub><a href="https://github.com/satellitedown/qwengine">#81 qwengine</a></sub> |
| <sub>32GB</sub> | <sub>RTX 5090 32GB（​sm_​120a，​qwengine 并发）</sub> | <sub>qwengine（​satellitedown…</sub> | <sub>NVFP4 +​ DFlash2（​block_​size 8…</sub> | <sub>pp4096+​tg256 1,274.4 /​ pp32768+​tg256 1,448.7…</sub> | <sub>冷加载 ~4.0s（​直接读 safetensors）​；​OpenAI 兼容 HTTP 服务…</sub> | <sub><a href="https://github.com/satellitedown/qwengine">#88 qwengine</a></sub> |
| <sub>32GB</sub> | <sub>RTX 5090 32GB</sub> | <sub>Basalt /​ llama.cpp</sub> | <sub>UD-​Q4_​K_​M GGUF</sub> | <sub>206.4 /​ 204.6；​llama.cpp b12973 187.5 /​ 190.2，​加 MTP 219.9…</sub> | <sub>生成连贯，​未跑质量套件</sub> | <sub><a href="https://github.com/jesdga95/basalt/pull/1258">#5 PR #1258</a></sub> |
| <sub>32GB</sub> | <sub>NVIDIA RTX 5090 32GB（​PickleEngine…</sub> | <sub>PickleEngine（​qwengine 研究分支…</sub> | <sub>⚠ NVFP4 Abliterated…</sub> | <sub>coding-​turn1 1,144.6（​DFlash2 auto）​/​ 765.8（​MTP）​…</sub> | <sub>⚠ 100% GPU 常驻 NVFP4 MoE（​16.88 GiB）​；​DFlash2 接受 4.57–​5.43 tok/​round…</sub> | <sub><a href="https://github.com/wezter96/wez-engine">#132 wez-​engine</a></sub> |
| <sub>32GB</sub> | <sub>RTX 5090 32GB（​桌面，​575W stock）</sub> | <sub>basalt 引擎（​sm_​120 补丁，​CUDA 13.0.88）</sub> | <sub>NVFP4（​basalt sm_​120 5 文件补丁）</sub> | <sub>512.9 单流；​8 并发聚合 1,258.5（​⚠ 聚合口径勿与单流混排）</sub> | <sub>补丁 vs baseline：​c=​1 +​8.4% /​ c=​8 +​17.6%…</sub> | <sub><a href="https://llamaperf.com/report/96ee3073-a503-4fd9-8f80-17b9a651ee35">#64 llamaperf</a></sub> |
| <sub>32GB</sub> | <sub>NVIDIA RTX 5090 32GB（​jade 引擎）</sub> | <sub>jade（​自研 C+​+​/​CUDA，​RTX 5090）</sub> | <sub>Unsloth UD-​Q4_​K_​XL +​ DFlash2…</sub> | <sub>reasoning 664 /​ chat 540 /​ edits 1,209（​无投机 386）</sub> | <sub>1M 深度生成 490–​614 tok/​s；​32GB RAM 主机；​无质量评测</sub> | <sub><a href="https://github.com/c4pt0r/jade">#115 jade</a></sub> |
| <sub>32GB</sub> | <sub>RTX 5090 32GB +​ Ryzen 9 9950X</sub> | <sub>llama.cpp 调优（​CCD pin +​ L2 GDN 驻留 +​…</sub> | <sub>UD-​Q4_​K_​XL +​ q8_​0 KV（​调优后）</sub> | <sub>stock 204.3 → 调优 275.1（​+​34.6%，​64/​64 exact）​…</sub> | <sub>64/​64 greedy parity 硬门槛；​256K 无 swap 27.87 GiB…</sub> | <sub><a href="https://huggingface.co/blog/Abdelkareem/qwen4-35b-a3b-at-the-silicon-limit-32-gb-rtx-5090">#62 HF blog</a></sub> |
| <sub>32GB</sub> | <sub>AMD Radeon AI PRO R9700 32GB ×2</sub> | <sub>Radiance（​AMD 官方镜像）​TP2</sub> | <sub>Radiance IQ8R（​8 位…</sub> | <sub>187.4 单流 /​ 945 @32 并发（​榜单）​；​真实任务关投机 184.6 /​ 开 346.5</sub> | <sub>只测速度未测质量；​DFlash2 开启组未进榜单（​重复提示会高估采纳）</sub> | <sub><a href="https://radeon-arena.com/zh/blog/model-qwen4-35b-a3b">#55 radeon-​arena</a></sub> |
| <sub>32GB</sub> | <sub>RTX 5090 32GB（​28.3 GiB VRAM 权重 +​ 5.5 GiB RAM）</sub> | <sub>basalt（​custom DFlash2 drafter）</sub> | <sub>MXFP8（​⚠ Apex-​Qwen4-​35B-​A3B：​BF16…</sub> | <sub>峰值 776.9；​coding 650；​@2 slots 730</sub> | <sub>⚠ ⚠ 衍生微调模型（​非官方原版权重）​；​质量对比 vs stock：​GPQA-​D +​5.56…</sub> | <sub><a href="https://llamaperf.com/report/a1c753c3-ccfb-4a45-b3ad-201f0144b644">#97 llamaperf</a></sub> |
| <sub>32GB</sub> | <sub>RTX 5090 32GB +​ 64GB RAM</sub> | <sub>Magnitude v0.3.20（​开发者自测）</sub> | <sub>NVFP4（​RadixArk ModelOpt）​44GB…</sub> | <sub>710（​旧版 241，​纵向 +​195%）</sub> | <sub>⚠️开发者自测、​非第三方；​v0.3.20 对旧版纵向提速，​非引擎横比；​PCIe 5.0 SSD 流式，​不可与驻留显存行混算</sub> | <sub><a href="community/magnitude-v0320-nvfp4/README.md">#40 Magnitude</a></sub> |
| <sub>32GB</sub> | <sub>NVIDIA RTX 5090 32GB（​sm_​120a…</sub> | <sub>TensorFold carbon-​v6-​rtx…</sub> | <sub>RadixArk NVFP4 +​ DFlash2…</sub> | <sub>c=​1 峰值 632.3（​BF16 DFlash2 Math）​…</sub> | <sub>c=​12 聚合 1,343.3（​每流 121.5，​+​11.5%）​；​1M? 未验证；​WSL2 实测</sub> | <sub><a href="https://github.com/ursuciprian/qwen4-35b-a3b-rtx-5090">#125 qwen4-​35b-​a3b-​rtx-​5090</a></sub> |
| <sub>32GB</sub> | <sub>RTX 5090 32GB</sub> | <sub>Basalt</sub> | <sub>NVFP4 pack +​ MTP</sub> | <sub>351 对话 /​ 439 结构化 /​ 298 散文（​MTP 关 242）</sub> | <sub>KLD 0.0196–​0.0230，​Top-​1 95.2–​95.7%</sub> | <sub><a href="https://github.com/jesdga95/basalt/pull/1263">#4 PR #1263</a></sub> |
| <sub>32GB</sub> | <sub>AMD Radeon AI PRO R9700 32GB ×2</sub> | <sub>SGLang RDNA4 社区版（​mattbucci/​2x-​R9700…</sub> | <sub>SGLang RDNA4 社区版 +​ 官方 FP8 权重 TP2</sub> | <sub>64.0 单流 /​ 365 @32 并发</sub> | <sub>只测速度未测质量；​与 Radiance/​llama.cpp 不同机不同权重，​只能看大概</sub> | <sub><a href="https://radeon-arena.com/zh/blog/model-qwen4-35b-a3b">#57 radeon-​arena</a></sub> |
| <sub>32GB</sub> | <sub>AMD Instinct MI50 32GB（​gfx906，​150W）</sub> | <sub>Ruby 2.1.3（​R DNA gfx906 自研引擎）</sub> | <sub>UD-​Q4_​K_​XL（​36.2 GB）​+​ MTP 1…</sub> | <sub>chat 159 /​ code 219 /​ edit 304（​MTP 1）​…</sub> | <sub>7 档量化横评（​UD-​IQ2_​M → UD-​Q5_​K_​XL）​；​KLD 0.0164；​llama.cpp chat 67.4 对照</sub> | <sub><a href="https://github.com/G0ldd1/ruby-gfx906">#127 ruby-​gfx906</a></sub> |
| <sub>32GB</sub> | <sub>2× NVIDIA Tesla P100 16GB（​2016，​sm_​60）</sub> | <sub>q4e（​自研，​1 或 4 并发）</sub> | <sub>UD-​Q4_​K_​XL</sub> | <sub>156.3 单流；​4 并发聚合 220（​非单流）​；​代码编辑 300 /​ 312</sub> | <sub>同机约 3.7× llama.cpp 写入；​四并发逐位一致；​strata-​split-​2 对照 151.5 /​ 272–​281…</sub> | <sub><a href="https://github.com/Megla123/Scream-P100">#111 Scream-​P100</a></sub> |
| <sub>32GB</sub> | <sub>2× RTX 5060 Ti 16GB（​PCIe TP2 +​ P2P 补丁驱动…</sub> | <sub>basalt（​tensor parallelism…</sub> | <sub>NVFP4 +​ int8 KV（​-​-​ple-​io ram）</sub> | <sub>315.5 对话 /​ 712.0 结构化（​93.8% accept，​draft 6.83）​/​ 253.7 prose…</sub> | <sub>⚠ tensor 列是单次 smoke pass，​ABBA 中位数待测；​P2P 补丁驱动非 stock</sub> | <sub><a href="https://llamaperf.com/report/d60f996c-226c-4d52-9484-1c6bc624e1bf">#94 llamaperf</a></sub> |
| <sub>32GB</sub> | <sub>RTX 5090 32GB（​AutoDL 云，​CUDA 12.8）</sub> | <sub>llama.cpp 自编译（​sm_​120）</sub> | <sub>Unsloth UD-​Q4_​K_​M…</sub> | <sub>8K 三任务 196.7–​202.0；​250K 深上下文 150.3（​≈8K 的 75%）​…</sub> | <sub>KV ≈20KB/​token；​显存峰值 22,894 MiB @8K /​ 29,950 MiB @250K…</sub> | <sub><a href="https://dev.to/engine7/35b-into-a-32g-card-qwen4-35b-a3b-local-deployment-on-rtx-5090-197-tokenss-3enn">#63 dev.to</a></sub> |
| <sub>32GB</sub> | <sub>AMD Radeon AI PRO R9700 32GB ×1</sub> | <sub>llama.cpp（​合入 Qwen4 支持后，​提交 59b7165）</sub> | <sub>llama.cpp UD-​Q4_​K_​M…</sub> | <sub>57.0 单流 /​ 209 @32 并发（​榜单）​；​MTP 开 94.8（​真实任务）​但 32 并发降到 246</sub> | <sub>只测速度未测质量；​llama.cpp 投机解码只帮单用户，​并发高反而慢</sub> | <sub><a href="https://radeon-arena.com/zh/blog/model-qwen4-35b-a3b">#56 radeon-​arena</a></sub> |
| <sub>32GB</sub> | <sub>RTX 5090 32GB</sub> | <sub>llama.cpp</sub> | <sub>UD-​Q4_​K_​XL +​ MTP</sub> | <sub>224.0 code /​ 205.3 prose（​无 draft 174.9 /​ 168.6）</sub> | <sub>depth 2 接受率 0.68</sub> | <sub><a href="https://unsloth.ai/docs/models/qwen4">#3 Unsloth</a></sub> |
| <sub>32GB</sub> | <sub>AMD Radeon AI PRO R9700 32GB…</sub> | <sub>Radiance 2.9.0（​ROCm，​DFlash2 自适应草稿窗口）</sub> | <sub>⚠ Heretic v3 IQ5R-​V4（​Radiance 容器）​…</sub> | <sub>180.2 中位（​167.6–​187.1，​5 次）​；​同卡原版 165.0</sub> | <sub>⚠ ⚠ 衍生权重（​Heretic v3 无审查微调）​；​投机解码开、​自适应草稿窗口；​256 输出多数为 thinking</sub> | <sub><a href="https://llamaperf.com/report/e9d92228-02e4-4709-b913-b9b5aa4dbd79">#104 llamaperf</a></sub> |
| <sub>32GB</sub> | <sub>RTX 5090 32GB</sub> | <sub>Strata 0.2.26 Ultra vs llama.cpp…</sub> | <sub>.strata Ultra vs UD-​Q4_​K_​XL</sub> | <sub>157/​133（​Strata）​ vs 62.8/​57.7（​llama）</sub> | <sub>同机同 prompt，​引擎体验对比；​量化方案不同</sub> | <sub><a href="https://www.mykolaaleksandrov.dev/posts/2026/12/strata-vs-llamacpp-qwen4">#20 Mykola…</a></sub> |
| <sub>32GB</sub> | <sub>2× RTX 5060 Ti 16GB（​32GB 总显存）</sub> | <sub>llama.cpp /​ vLLM /​ Strata</sub> | <sub>llama.cpp 张量切分 +​ MTP1…</sub> | <sub>llama.cpp 123/​135；​vLLM NVFP4 103/​147；​Strata 107/​153（​散文/​JSON）</sub> | <sub>vLLM day-​0 recipe 在 2×16GB 放不下（​KV 固定大小 +​ prefill 缩到 512）​…</sub> | <sub><a href="https://gshell.dev/blog/qwen4-35b-rtx-5060-ti/">#52 gshell</a></sub> |
| <sub>32GB</sub> | <sub>Raspberry Pi 5 8GB +​ AMD Radeon Instinct MI50…</sub> | <sub>RustingStrata（​RPi5 定制，​Vulkan）</sub> | <sub>UD-​Q4_​K_​S +​ Q8 engram…</sub> | <sub>MTP 48.8 @0 /​ 48.0 @32K /​ 46.8 @64K /​ 43.9 @128K…</sub> | <sub>MTP 接受率 71.6%；​3-​run 均值；​树莓派 5 +​ MI50 新平台</sub> | <sub><a href="https://github.com/kotowski-app/rpi5-mi50">#110 rpi5-​mi50</a></sub> |
| <sub>32GB</sub> | <sub>V100 32GB（​Xeon W-​2155, DDR4-​2666）</sub> | <sub>llama.cpp</sub> | <sub>UD-​Q4_​K_​XL（​固定占 3.4GB，​专家留 RAM…</sub> | <sub>无缓存 34 → 4GB 41 → 8GB 52 → 16GB 64 → 24GB 65；​全放显存 75…</sub> | <sub>显存换速度的完整曲线；​系统 RAM 32GB（​专家 20.4GB +​ 查找表 10.7GB）</sub> | <sub><a href="https://www.reddit.com/r/LocalLLaMA/comments/1ycnndz/qwen435ba3b_4bit_needs_only_34_gb_of_vram_34_toks/">#N7 Reddit…</a></sub> |
| <sub>32GB</sub> | <sub>AMD Instinct MI50 32GB（​单卡）</sub> | <sub>Strata 0.1.74 custom V4.0（​MTP on）</sub> | <sub>Q6_​K_​XL +​ INT8 KV，​MTP 投机</sub> | <sub>89.96 tok/​s（​5 次中位数，​并发 1）​；​TTFT 1264.50ms</sub> | <sub>5 次中位数；​老卡 GFX906；​同卡对照 Ornith1.5 108.9 /​ Qwen3.8-​27B Q8 22.8</sub> | <sub><a href="https://llamaperf.com/report/2aa35fc2-20ab-40d0-b985-a03483faaaf7">#95 llamaperf</a></sub> |
| <sub>48GB+</sub> | <sub>IBM AC922（​POWER9 +​ 3× Tesla V100 32GB NVLink2…</sub> | <sub>1CatRT（​AC922 TP3 +​ DCP=​3，​512K）</sub> | <sub>RadixArk Qwen4-​35B-​A3B-​NVFP4 +​…</sub> | <sub>单流 521（​512k 档，​MTP k=​5）​；​聚合 4 流 1,078</sub> | <sub>greedy 4/​6（​与参考集一致）​；​双实例 518/​520 单流；​KV 557,040 token</sub> | <sub><a href="https://github.com/wplyu/1catRT4IBMAC922">#122 1catRT4IBMAC922</a></sub> |
| <sub>48GB+</sub> | <sub>AMD Radeon PRO W7900 48GB ×1</sub> | <sub>Radiance 单卡</sub> | <sub>Radiance IQ4R-​V4（​4 位，​n-​gram 表放硬盘）</sub> | <sub>98.6 单流 /​ 520 @32 并发（​榜单）​；​DFlash2 开 192.7（​真实任务，​草稿 3 个，​采纳 55%）</sub> | <sub>只测速度未测质量；​DFlash2 需 KV 改 bf16 且并发上限 32→16</sub> | <sub><a href="https://radeon-arena.com/zh/blog/model-qwen4-35b-a3b">#58 radeon-​arena</a></sub> |
| <sub>48GB+</sub> | <sub>2× RTX 3090 48GB</sub> | <sub>vLLM qwen4 +​ DFlash2</sub> | <sub>Tech2wild W4A16 +​ FP8 PLE</sub> | <sub>329.4 代码 /​ 152.2 散文</sub> | <sub>NLL 0.979 vs FP8 参考 0.987；​Top-​1 92.7%</sub> | <sub><a href="https://github.com/tonyd2wild/Qwen4-35B-A3B-RTX3090">#23 Qwen4-​35B-​A3B-​RTX3090</a></sub> |
| <sub>48GB+</sub> | <sub>2× RTX 3090 48GB</sub> | <sub>vLLM FP8 TP=​2 +​ MTP3</sub> | <sub>FP8 +​ FP8 KV</sub> | <sub>202.8（​48K）​，​192.7 @262K</sub> | <sub>无 MTP 掉到 ~113；​4 slot</sub> | <sub><a href="https://llamaperf.com/report/ff85ada4-b70f-41a4-8570-09ee351b8923">#21 llamaperf</a></sub> |
| <sub>48GB+</sub> | <sub>2× RTX 3090 48GB</sub> | <sub>exllamav3/​TabbyAPI</sub> | <sub>EXL3 5.13 bpw</sub> | <sub>150.0（​48K）​，​138.5 全深度</sub> | <sub>同机对照第 21 行</sub> | <sub><a href="https://llamaperf.com/report/ff85ada4-b70f-41a4-8570-09ee351b8923">#22 llamaperf</a></sub> |
| <sub>48GB+</sub> | <sub>AMD Radeon PRO W7900D 48GB…</sub> | <sub>llama.cpp rdna-​boosts 版…</sub> | <sub>Unsloth UD-​IQ4_​XS /​ UD-​Q4_​K_​XL…</sub> | <sub>UD-​Q4_​K_​XL 无MTP 101/​100/​90 → MTP2 137/​135/​119…</sub> | <sub>MTP n-​max 2 最佳（​decode +​~30%）​；​n-​max 1 提升小一截（​50K 接受率 ~72%）​…</sub> | <sub><a href="https://www.modelscope.cn/posts/440155">#102 ModelScope</a></sub> |
| <sub>48GB+</sub> | <sub>3× V100 16GB</sub> | <sub>Strata q4_​lite</sub> | <sub>UD-​Q4_​K_​M</sub> | <sub>100.6–​104.3；​1M 时 110–​120</sub> | <sub>needle 检索正确</sub> | <sub><a href="https://github.com/Niko1221/Strata/pull/7774">#12 PR #7774</a></sub> |
| <sub>48GB+</sub> | <sub>2× RTX 3060 12GB</sub> | <sub>llama.cpp master</sub> | <sub>UD-​IQ4_​XS +​ q4_​0 KV</sub> | <sub>89.9 /​ 58.5</sub> | <sub>张量切分 85.9；​4/​40 层 offload 从 77 崩到 12</sub> | <sub><a href="https://llamaperf.com/report/6b8ef608-7fde-4a10-8a79-381994724334">#29 llamaperf</a></sub> |
| <sub>48GB+</sub> | <sub>4× NVIDIA Tesla V100 32GB（​SGLang SXM2）</sub> | <sub>SGLang SXM2（​V100 定制，​1M 上下文）</sub> | <sub>官方 NVFP4 +​ DFlash2 /​ MTP（​或 BF16）</sub> | <sub>Qwen4 4×V100 解码 ~177（​MTP 接受 ~2.9 tok/​step）​…</sub> | <sub>Agentic coding 四卡 1M；​同仓另有 GLM-​5.3-​Flash /​ DeepSeek-​V4.1-​Flash 配方</sub> | <sub><a href="https://github.com/dg1kjd/sglang-sxm2">#133 sglang-​sxm2</a></sub> |
| <sub>Unified</sub> | <sub>Apple M3 Ultra 96GB（​Mac Studio，​60 核 GPU）</sub> | <sub>Inco Splash（​Q6_​K +​ DFlash2）</sub> | <sub>Inco Splash Q6_​K GGUF +​ DFlash2 投机</sub> | <sub>199.0 短上下文；​长上下文 185.8 @262K /​ 150.6 @524K /​ 159.5 @786K…</sub> | <sub>5/​5 检索准确率（​262K–​943K 均保持）​；​Ollama NVFP4 对照 83–​95 tok/​s</sub> | <sub><a href="https://llamaperf.com/report/cb50fc7d-0793-4921-8a98-59d7df2a0738">#65 llamaperf</a></sub> |
| <sub>Unified</sub> | <sub>Mac Studio M5 Ultra（​96GB 统一内存）</sub> | <sub>DankAttn（​Dankpaws 从零 Metal 4 引擎…</sub> | <sub>4-​bit 文本检查点（​PLE 表从 SSD 流式读取）</sub> | <sub>Burst 编辑峰值 914.1（​YAML）​/​ 908.0（​32K MD）​/​ 879.5（​runbook）​…</sub> | <sub>⚠ 仅编辑已有文本提速（​逐位一致）​，​从零写作不变速 ~170–​350；​M5 Ultra 投机解码官方宣称 237.8</sub> | <sub><a href="https://github.com/Dankpaws/DankAttn">#86 DankAttn</a></sub> |
| <sub>Unified</sub> | <sub>NVIDIA DGX Spark GB10 128GB（​sojufx 配方）</sub> | <sub>TensorFold +​ lean v3（​262K，​前缀缓存）</sub> | <sub>RadixArk NVFP4 +​ DFlash2（​前缀缓存）</sub> | <sub>C1 259.1 code /​ 119.6 prose（​fastest）​…</sub> | <sub>488 提示评分 315（​lean v3）​；​平均思考 token 294→150；​约 3× vLLM+​MTP</sub> | <sub><a href="https://github.com/sojufx/Qwen4-35B-A3B-NVFP4-DGX-Spark-Recipe">#131 Qwen4-​35B-​A3B-​NVFP4-​DGX-​Spark-​Recipe</a></sub> |
| <sub>Unified</sub> | <sub>RTX Spark N1X（​Windows on Arm，​64GB）</sub> | <sub>Emerald v0.4.0</sub> | <sub>Emerald 专用构建（​CUDA 13 /​ sm_​121）</sub> | <sub>solo 代码 208–​213 /​ 散文 98–​109；​4 并发代码聚合 369–​386；​混合 185–​193</sub> | <sub>47–​50W GPU /​ 0.13 J/​tok；​多 agent 压测 201 tok/​s 零专家驱逐…</sub> | <sub><a href="https://forums.developer.nvidia.com/t/391223">#53 NVIDIA forum</a></sub> |
| <sub>Unified</sub> | <sub>Mac M5 Max 128GB（​High Power Mode）</sub> | <sub>oMLX 0.8.5 +​ Splash 1.8.0…</sub> | <sub>UD-​Q8_​K_​XL（​GGUF）</sub> | <sub>单请求 ~150；​多 subagent 并行 70–​80 per agent…</sub> | <sub>作者评：​单请求本地模型最快，​但挂 harness 后只到 Qwen3.8 Medium 水平、​未超 XHigh…</sub> | <sub><a href="https://llamaperf.com/report/8e0be482-aa15-40c6-be89-97c0dc9ae472">#92 llamaperf</a></sub> |
| <sub>Unified</sub> | <sub>NVIDIA DGX Spark（​GB10，​128GB 统一内存）</sub> | <sub>vLLM qwen4 镜像（​GB10 recipe…</sub> | <sub>官方 FP8 权重 +​ FP8 KV…</sub> | <sub>38.2 单流（​MTP）​/​ 31.0（​无 MTP）​；​@32 并发聚合 261.8 /​ 207.2</sub> | <sub>12 prompts × 2 runs，​temp 0，​512 输出…</sub> | <sub><a href="https://gpuwerk.com/blog/qwen4-35b-a3b-dgx-spark">#61 GPUwerk</a></sub> |
| <sub>Unified</sub> | <sub>Mac M5 Ultra 96GB</sub> | <sub>Strata Metal</sub> | <sub>UD-​IQ4_​XS</sub> | <sub>~150 无 draft；​MTP 147 /​ 167 /​ 215 /​ 230</sub> | <sub>200K 口令召回正确</sub> | <sub><a href="https://github.com/Niko1221/Strata/pull/7774#issuecomment-7400735313">#14 PR #7774</a></sub> |
| <sub>Unified</sub> | <sub>NVIDIA DGX Spark GB10 128GB（​BARE 引擎）</sub> | <sub>BARE v0.9.1（​自研，​单 Spark）</sub> | <sub>RadixArk NVFP4 +​ DFlash2…</sub> | <sub>copy/​edit 224.5 /​ JSON schema 141.4 /​ Rust code 138.1…</sub> | <sub>DFlash2 接受率 99.1%（​copy/​edit）​；​plain target 基线 53.1</sub> | <sub><a href="https://github.com/thefullctx/qwen4-35b-a3b-bare-dgx-spark">#120 qwen4-​35b-​a3b-​bare-​dgx-​spark</a></sub> |
| <sub>Unified</sub> | <sub>NVIDIA DGX Spark（​GB10，​128GB 统一内存）</sub> | <sub>llama.cpp v1.1.1（​CUDA 121a 编译…</sub> | <sub>llama.cpp Q4_​K_​M +​ MTP Q8_​0 草稿…</sub> | <sub>64.4 单流（​MTP）​/​ 54.6（​无 MTP）​；​@16 并发聚合 199.4 /​ 218.2</sub> | <sub>12 prompts × 2 runs，​temp 0，​512 输出；​GPU 中位 2.46GHz /​ 40W /​ 76°C…</sub> | <sub><a href="https://gpuwerk.com/blog/qwen4-35b-a3b-dgx-spark">#60 GPUwerk</a></sub> |
| <sub>Unified</sub> | <sub>AMD Strix Halo（​Ryzen AI Max+​ 395 同档 iGPU）</sub> | <sub>Radiance（​需 RADIANCE_​HC_​WRITE_​READ=​0）</sub> | <sub>Radiance IQ4R-​V4（​4 位）</sub> | <sub>45.5 单流 /​ 218 @32 并发（​榜单）​；​llama.cpp UD-​Q4_​K_​M 35.2 /​ 129 对照</sub> | <sub>只测速度未测质量；​DFlash2 默认设置可加载但采纳仅 33%</sub> | <sub><a href="https://radeon-arena.com/zh/blog/model-qwen4-35b-a3b">#59 radeon-​arena</a></sub> |
| <sub>Unified</sub> | <sub>MacBook Pro M5 Max 128GB（​Metal，​40GB 内存上限）</sub> | <sub>Splash 1.7.6 +​ DFlash2 草稿</sub> | <sub>Heretic Q6_​K（​51GB，​无审查衍生权重）</sub> | <sub>193–​213（​Splash bf16 缓存）​；​llama.cpp +​ MTP 95–​116</sub> | <sub>⚠ 4 道写码题 3 合格 1 基本可用；​llama.cpp 同分但内存从 34.9 涨到 49.1GB…</sub> | <sub><a href="https://lifecheatslab.com/qwen4-35b-uncensored-mac-local-test">#N6 人生攻略研究所</a></sub> |
| <sub>Unified</sub> | <sub>DGX Spark 128GB</sub> | <sub>Magnitude v0.3.20（​开发者自测）</sub> | <sub>NVFP4（​RadixArk ModelOpt）​44GB…</sub> | <sub>162（​旧版 73，​纵向 +​122%）</sub> | <sub>⚠️同上口径；​统一内存 +​ 内置 SSD 流式，​非第三方、​非横比</sub> | <sub><a href="community/magnitude-v0320-nvfp4/README.md">#42 Magnitude</a></sub> |
| <sub>Unified</sub> | <sub>M5 Max 36GB</sub> | <sub>oMLX v0.8.5</sub> | <sub>oQ4e +​ MTP</sub> | <sub>127.0 @1K，​峰值 149.5 @16K</sub> | <sub>MTP 关 64.6；​oQ3e 58.5</sub> | <sub><a href="https://getrigbase.com/builds/omlx-m5-max-32c-36gb-qwen4-35b-a3b-oq4e-mtp">#28 RigBase/​oM…</a></sub> |
| <sub>Unified</sub> | <sub>AMD Ryzen AI Max+​ 395（​Strix Halo）​128GB 共享内存</sub> | <sub>HIP EP v0.5.4（​ONNX Runtime，​FastFlow）</sub> | <sub>amd/​Qwen4-​35B-​A3B-​fp16-​ve-​fp16-​int…</sub> | <sub>63.8 plain /​ 95.9 MTP /​ 109.5 DFlash2（​thinking on…</sub> | <sub>Day-​0 支持；​GPU 峰值 21–​24GB +​ CPU ~1.2GB…</sub> | <sub><a href="https://www.amd.com/en/developer/resources/technical-articles/2026/day-0-qwen4-35b-a3b-on-amd-ryzen-ai-max.html">#50 AMD</a></sub> |
| <sub>Unified</sub> | <sub>Mac mini M5 Pro 48GB</sub> | <sub>Magnitude v0.3.20（​开发者自测）</sub> | <sub>NVFP4（​RadixArk ModelOpt）​44GB…</sub> | <sub>99（​旧版 75，​纵向 +​31%）</sub> | <sub>⚠️同上口径；​统一内存 +​ 内置 SSD 流式，​非第三方、​非横比</sub> | <sub><a href="community/magnitude-v0320-nvfp4/README.md">#43 Magnitude</a></sub> |
| <sub>Unified</sub> | <sub>Mac mini M4 Pro 48GB</sub> | <sub>Magnitude v0.3.20（​开发者自测）</sub> | <sub>NVFP4（​RadixArk ModelOpt）​44GB…</sub> | <sub>96（​旧版 62，​纵向 +​55%）</sub> | <sub>⚠️同上口径；​统一内存 +​ 内置 SSD 流式，​非第三方、​非横比</sub> | <sub><a href="community/magnitude-v0320-nvfp4/README.md">#44 Magnitude</a></sub> |
| <sub>Unified</sub> | <sub>M5 MacBook Pro 32GB 统一内存（​Apple10 GPU）</sub> | <sub>DankAttn（​Dankpaws Metal 4 引擎，​开 MTP）</sub> | <sub>4-​bit（​PLE 表 SSD 流式，​128MB 内存缓存）</sub> | <sub>42.7–​91.3 tok/​s（​开 MTP）​；​M5 Ultra 单请求 186.8</sub> | <sub>⚠ M4 上输出乱码（​GPU 无神经加速器，​matmul2d 无硬件加速）​；​仅 Apple10（​M5）​可用</sub> | <sub><a href="https://x.com/bebuu_ai/status/2128789544317460672">#87 @bebuu_​ai</a></sub> |
| <sub>Unified</sub> | <sub>Apple M5 iPad Pro 13 英寸…</sub> | <sub>TensorFold Metal 4 NAX…</sub> | <sub>FITQ 2.0 3bpw /​ EXL3 2.5–​2bpw +​…</sub> | <sub>iPad M5 文本 21.3 decode /​ 72.1 prefill（​照片 18.7 /​ 76.0）​…</sub> | <sub>较标量版 9.7–​12.4× 预填、​3.9–​4.8× 解码；​M5 Ultra 10/​10 逻辑</sub> | <sub><a href="https://github.com/cantkow/tensorfold-qwen4-ios">#137 tensorfold-​qwen4-​ios</a></sub> |
| <sub>Unified</sub> | <sub>CIX P1（​Zhouyi NPU +​ Armv9.2 Cortex-​A720 CPU）</sub> | <sub>Zhouyi Engine（​自研 C，​NPU 预填 +​ CPU 解码）</sub> | <sub>GGUF Q8_​0 dense（​NPU ASID0 常驻）​+​…</sub> | <sub>n-​gram+​MTP1 解码 13.30–​14.03（​71.3–​75.2 ms/​tok）​…</sub> | <sub>与 llama.cpp 4 fixture greedy 完全一致；​NPU 预填 +​22–​25%、​host CPU -​16–​18%</sub> | <sub><a href="https://github.com/rcarmo/qwen4-zhouyi-engine">#129 qwen4-​zhouyi-​engine</a></sub> |
| <sub>Unified</sub> | <sub>Mac M5 Max 128GB</sub> | <sub>MLX</sub> | <sub>Unsloth MLX 4-​bit</sub> | <sub>75 /​ 69</sub> | <sub>KLD 0.0432，​Top-​1 92.80%，​PPL +​3.94%</sub> | <sub><a href="https://unsloth.ai/docs/models/qwen4">#15 Unsloth</a></sub> |
| <sub>Unified</sub> | <sub>AMD Ryzen AI Max+​ PRO 495（​Gorgon Halo）​192GB</sub> | <sub>HIP EP v0.5.4</sub> | <sub>同 amd INT4 包（​HIP EP v0.5.4）</sub> | <sub>62.6 @16K（​TTFT 2K 0.82s /​ 16K 6.29s）</sub> | <sub>补上此前「PRO 495 无公开单流数字」的空缺；​与 395 同包同引擎</sub> | <sub><a href="https://www.amd.com/en/developer/resources/technical-articles/2026/day-0-qwen4-35b-a3b-on-amd-ryzen-ai-max.html">#51 AMD</a></sub> |
| <sub>Unified</sub> | <sub>Snapdragon X2 Elite Extreme…</sub> | <sub>llama.cpp b13056（​ARM64 CPU，​KleidiAI）</sub> | <sub>Unsloth UD-​IQ4_​XS…</sub> | <sub>chat 34.86（​UD-​IQ4_​XS K=​8）​；​重复编辑 60.42（​UD-​Q4_​K_​XL K=​8）​…</sub> | <sub>四文件代码修复 9/​9（​K=​8 与 DFlash2 各一轮重试内）​；​聊天最低可用 RAM 6.24 GiB</sub> | <sub><a href="https://github.com/JLuethe/S16-Qwen4-35B-A3B">#121 S16-​Qwen4-​35B-​A3B</a></sub> |
| <sub>Unified</sub> | <sub>Qualcomm Snapdragon 8 Elite…</sub> | <sub>hexagon-​qwen4（​裸机 C +​ Hexagon v79…</sub> | <sub>Qwen4 GGUF +​ Adaptive Loop MTP…</sub> | <sub>Chat decode 11.60（​cool）​/​ 10.06（​节流）​；​CPU-​only 4.16–​6.21…</sub> | <sub>4K/​16K needle 100% 召回；​697 KB APK；​256×448 视觉编码 1.07 s</sub> | <sub><a href="https://github.com/afsozer/hexagon-qwen4">#136 hexagon-​qwen4</a></sub> |
| <sub>Unified</sub> | <sub>AMD Ryzen AI Max+​ 395 128GB 共享内存</sub> | <sub>llama.cpp</sub> | <sub>UD-​Q4_​K_​M</sub> | <sub>42.56 平均 /​ 峰值 ~49；​TTFT 0.2–​0.3s</sub> | <sub>1M 上下文下可读；​单条视频转述，​未独立复核</sub> | <sub><a href="https://aipick.news/items/iu5ghbnaizv4ld6mroteqvacj">#N9 AIPick…</a></sub> |
| <sub>Unified</sub> | <sub>AMD Strix Halo 128GB（​统一内存）</sub> | <sub>llama.cpp b13084（​Vulkan backend…</sub> | <sub>Q8_​0（​GGUF，​~52GB）​；​对照 Q4_​K_​M ~36GB</sub> | <sub>Q8_​0 42.0；​Q4_​K_​M 46 @8K；​对照 Flash-​Next 25…</sub> | <sub>同机对照：​Flash-​Next TED 0.943 最佳但慢一半且占满整机；​thinking 约翻倍耗时不涨准确率…</sub> | <sub><a href="https://llamaperf.com/report/f49ab031-3b9e-4798-8dc3-8503a82188d4">#90 llamaperf</a></sub> |
| <sub>Unified</sub> | <sub>Mac mini M2 Pro 32GB</sub> | <sub>Magnitude v0.3.16（​开发者自测，​旧版）</sub> | <sub>NVFP4（​RadixArk ModelOpt）​44GB…</sub> | <sub>36</sub> | <sub>⚠️唯一 v0.3.16 条目，​不与 v0.3.20 混比；​统一内存 +​ 内置 SSD 流式，​非第三方</sub> | <sub><a href="community/magnitude-v0320-nvfp4/README.md">#46 Magnitude</a></sub> |
| <sub>Unified</sub> | <sub>Mac mini M4 16GB 统一内存（​macOS 27.0.1, Metal 4）</sub> | <sub>llama.cpp v1.1.1（​编译安装，​brew 仅 1.1.0）</sub> | <sub>UD-​IQ2_​XXS（​23.4GB…</sub> | <sub>29–​31（​中位 31.0）​；​长上下文 30.5</sub> | <sub>20 次请求 0 错误；​质量 10 项全过；​峰值 swap 6.2GB，​内存可用仅 7%</sub> | <sub><a href="https://www.cnblogs.com/zhaolongisme/p/23881942">#N5 天海沙 /​ 博客园</a></sub> |
| <sub>Server</sub> | <sub>MI355X</sub> | <sub>SGLang</sub> | <sub>BF16 +​ EAGLE monokernel</sub> | <sub>c1 494.3（​+​41.6%）​，​c4 1,007.8（​+​11.1%）</sub> | <sub>P90 交互性 +​22–​28%</sub> | <sub><a href="https://github.com/sgl-project/sgl-amd-mono/pull/254">#17 PR #254</a></sub> |
| <sub>Server</sub> | <sub>MI355X (gfx950)</sub> | <sub>TokenSpeed</sub> | <sub>AMD Quark MXFP4 +​ monokernel</sub> | <sub>673 /​ user（​c1）​，​TTFT 0.115 s</sub> | <sub>GSM8K 94.5%，​batch16 TPOT 5.0→3.2 ms</sub> | <sub><a href="https://github.com/lightseekorg/tokenspeed/pull/4173">#16 PR #4173</a></sub> |
| <sub>Server</sub> | <sub>NVIDIA A100-​SXM4-​80GB（​2020，​2.0 TB/​s）</sub> | <sub>llama.cpp 61 补丁 hyperopt</sub> | <sub>⚠ Qwen4-​35B-​A3B-​Cyber-​Q4_​K_​M…</sub> | <sub>0K 峰值 427.31 /​ 稳态 322.59；​4K 378.29 峰值；​8.36M 唯一代码 283.84 峰值…</sub> | <sub>⚠ 5/​5 needle；​bit-​exact 校验；​同仓 M3 Pro 36GB 峰值 82.59</sub> | <sub><a href="https://github.com/GBMilady/qwen4-hyperopt">#118 qwen4-​hyperopt</a></sub> |
| <sub>Server</sub> | <sub>B200</sub> | <sub>llama.cpp</sub> | <sub>Unsloth UD-​IQ4_​XS</sub> | <sub>172.3 (tg128)</sub> | <sub>准确率 95.2%，​KLD 0.0532，​Top-​1 91.83%</sub> | <sub><a href="https://unsloth.ai/docs/models/qwen4">#1 Unsloth</a></sub> |
| <sub>Server</sub> | <sub>B200</sub> | <sub>llama.cpp</sub> | <sub>Unsloth UD-​Q4_​K_​XL</sub> | <sub>167.3</sub> | <sub>95.0%，​KLD 0.0375，​Top-​1 93.20%</sub> | <sub><a href="https://unsloth.ai/docs/models/qwen4">#2 Unsloth</a></sub> |
| <sub>Server</sub> | <sub>2× B200</sub> | <sub>vLLM Dynamo</sub> | <sub>FP8 recipe</sub> | <sub>未公开吞吐</sub> | <sub>文本/​图像/​视频/​工具调用均通过</sub> | <sub><a href="https://github.com/ai-dynamo/dynamo/pull/20058">#18 PR #20058</a></sub> |
| <sub>Multi-GPU</sub> | <sub>RTX 5070 Ti 16GB /​ RTX 3090 24GB…</sub> | <sub>JetBrains Strata fork…</sub> | <sub>Unsloth UD-​Q3_​K_​XL…</sub> | <sub>5070 Ti 16GB 324（​450K 134）​；​3090 24GB 321（​vs upstream 1.8×）​…</sub> | <sub>Terminal-​Bench 2.1 66/​88（​75.0%，​vs full server FP8 55/​88）​…</sub> | <sub><a href="https://blog.jetbrains.com/junie/2026/12/qwen4-35b-junie-local">#100 JetBrains</a></sub> |
| <sub>Multi-GPU</sub> | <sub>2× Ascend 310P（​TP=​2，​8 slots，​openEuler aarch64）</sub> | <sub>aerinfer-​ascend（​自研 C+​+​20…</sub> | <sub>GGUF 直读 UD-​Q4_​K_​XL…</sub> | <sub>32.6（​C1 聚合，​vllm-​ascend310p 对照 28.57）​…</sub> | <sub>8 逻辑 slot，​kMaxBatch=​32；​HCCL AllReduce；​bit-​exact 算子校验</sub> | <sub><a href="https://github.com/wdhash119/aerinfer-ascend">#123 aerinfer-​ascend</a></sub> |

> Cells in the map are representative ranges, not one shared benchmark. seppia peaks and Magnitude SSD-streaming runs are flagged ⚠ and excluded from the ranges; PRO 495 (192GB): AMD Day-0 reports 62.6 @16K (HIP EP INT4). Per-run prompts, KV precision, concurrency and context differ — see [BENCHMARKS](assets/BENCHMARKS.md) for strict comparison.

> 🤝 **Community measurements**: rows whose Source column reads `@author · PR/issue · run` were contributed by [@2409324124 (PR #1)](https://github.com/lifeidle/qwen4-35b-a3b-benchmarks/pull/1), [@zefstones (issue #2)](https://github.com/lifeidle/qwen4-35b-a3b-benchmarks/issues/2) and [@luckiday (PR #3)](https://github.com/lifeidle/qwen4-35b-a3b-benchmarks/pull/3). **Open an Issue or Pull Request to share your own measurements** — attribution and the raw data are added to this table together.

## Cross-model quality reference: Mistral 5 Nano

New model **Mistral 5 Nano Preview** (NemoChonk-Nano-95B-A7B, 95.2B/6.7B MoE) scores ~8 points above Qwen4-35B-A3B on the AA v5.0.2 same-protocol table cited by Mistral (geometric mean of 5 shared tests: 38.9 vs 23.0). Full benchmarks: [mistral-5-nano-nemochonk-95b-benchmarks](https://github.com/lifeidle/mistral-5-nano-nemochonk-95b-benchmarks).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/decision/cross-model-quality-en-dark.svg">
  <img src="assets/decision/cross-model-quality-en.svg" alt="Cross-model quality: AA v5.0.2 same protocol">
</picture>

> ⚠ Only 5 tests share the same protocol with the Qwen4 panel (AA-Briefcase / AutomationBench / Terminal-Bench 4.1 / FrontierCode / HLE-Diamond). Not local benchmarks, not part of the 11-test decision tool below — direction only.

## TL;DR

- **On 24GB, pick `UD-IQ4_XS`**: 20.5 GB resident, 95.2% accuracy (BF16 95.3%), 131-138 tok/s with expert cache.
- **Engine choice can double speed**: same RTX 3090, llama.cpp 109.6 -> FreeToken fused 198.0 tok/s; on the 5090 Laptop 24GB the same-box four-engine check gives llama.cpp 157.3 -> Strata 265.0 -> **Basalt NVFP4 344.0 tok/s** (different weight recipes; [BENCHMARKS §0.1](assets/BENCHMARKS.en.md)).
- **Switching engines on the same box helps more**: 5090 Laptop Basalt NVFP4 344.0 vs llama.cpp 157.3 (+119%, different weight recipes); Strata 0.2.26 hits 167.7 tok/s on a 4090D where llama.cpp makes 53-63; on a 2014 Xeon + RTX 4070 it is 104 vs 46.5. **Use llama.cpp for prefill-bound work (RAG / long documents)** - crossover is around 50K tokens.
- **Strata officially supports Qwen4 since 0.2.26** (no longer a PR): Compact 11.49GB / Balanced 22.64GB / Ultra 28.08GB packs, with the PLE table kept in RAM.
- **1M context now runs on a single 24GB card**: [seppia](https://github.com/sfumato-ai/seppia) with UD-IQ4_XS + seal2 KV uses 23.0 GiB on a 4090 / 22.4 GiB on a 3090, needle 2/2. ⚠️ Its 854/598 tok/s figures are HumanEval short-prompt peaks with DFlash2 block diffusion, not conversational speed.

**Aliases** (for search):

| Spelling | Meaning |
| --- | --- |
| `Qwen4-35B-A3B` | Official Hugging Face repo name |
| `Qwen 4 35B A3B` | Common spaced form |
| `千问4 35B A3B` / `通义千问4` | Common Chinese search terms |
| `Qwen4 A3B` | Short form |
| `qwen4exp` | Internal architecture id in llama.cpp / Strata / Basalt |

### Key charts: quantization loss at a glance

Charts from the [official Unsloth Qwen4 guide](https://unsloth.ai/docs/models/qwen4); copyright stays with Unsloth. These four show the quality cost of each tier; more charts are in section 2.





> Model: Alibaba Qwen4-35B-A3B (open-sourced 2026-12-03, Apache-2.0)
> Architecture: 35B total / 3B active MoE + 20B n-gram embedding (Engram/PLE) + 2B MTP, native 1M context, text / image / video
> Scope of this repo: public measurements crossing quantization tiers, hardware and engines. Full data and sources: [BENCHMARKS.md](assets/BENCHMARKS.md).

## 1. What to use on 24GB

Unsloth's official recommendation: **start with `UD-IQ4_XS` on 24GB devices (RTX 4090 / RX 7900 XTX / other 24GB-class GPUs)**.

| Use case | Quant | Resident weights (Engram on SSD) | Download | Accuracy |
| --- | --- | ---: | ---: | --- |
| Default for 24GB | **UD-IQ4_XS** | 20.5 GB | 32.0 GB | 95.2% (BF16 95.3%) |
| More headroom for KV / vision | UD-IQ3_XXS | 17.2 GB | 28.7 GB | 94.8% |
| Longer context, better scores, speed matters less | UD-Q3_K_XL | 19.4 GB | 30.9 GB | 94.0% |
| Only for 32GB cards | UD-Q4_K_XL | 24.7 GB | 36.2 GB | 95.0% |

The column that matters on a 24GB card is **resident weights**, not download size. The Engram lookup table (11.5 GB, IQ4_NL) can stay on SSD and be read on demand, so it does not consume VRAM. UD-Q4_K_XL needs 24.7 GB of resident weights, already above 24GB, and squeezes the KV cache.

Unsloth's total memory tiers (RAM+VRAM, or unified memory): 1-bit 10–11 GB / 2-bit 12–16 GB / 3-bit 17–19 GB / **4-bit 21–25 GB** / 5-bit 26–28 GB / 6-bit 29–31 GB / 8-bit 41 GB.

### Hardware tiers at a glance

| VRAM / memory | Usable quants | Measured reference | Notes |
| --- | --- | --- | --- |
| 8GB + big RAM | Unsloth 4-bit + `--moe-cache-mib` | 95 tok/s with 128GB RAM | Expert cache holds spilled experts in RAM |
| 16GB | `UD-IQ2_XXS` / `UD-IQ1_M` | RTX 5080 ~120 / 89 tok/s; 5060 Ti Basalt 104-139 | Jfish123 has 128K / 256K configs |
| 24GB | **`UD-IQ4_XS`** | RTX 3090 FreeToken 198 tok/s; official cache 131-138 | Main tier of this repo |
| 32GB+ | `UD-Q4_K_XL` + MTP | RTX 5090 llama.cpp 224 tok/s; Basalt 351-439 | All experts can be resident |
| 64GB+ unified | MLX 4-bit / `UD-Q6_K_XL` | M5 Max MLX 69-75 tok/s | Mac path |
| Server GPUs | NVFP4 / MXFP4 / BF16 | MI355X 494-673 tok/s; B200 172-195 | See BENCHMARKS matrix |

## 2. All Unsloth Dynamic v3.1 GGUFs

Accuracy is the mean over GSM8K, MATH-500, CRUXEval-O and MMLU-Pro, 300 questions, thinking on; BF16 = 95.3%.
Speed is llama-bench on a single B200 with `-fa on` and the Engram on CPU; pp4096 = prompt processing, tg128 = decode (tok/s).
Mean KLD / Top-1 are measured against BF16; lower KLD and higher Top-1 are better.

| Quant | Engram table | Download | Resident weights | Accuracy | Top-1 | KLD | pp4096 | tg128 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| UD-IQ1_S | IQ4_NL / 11.5 GB | 21.3 GB | 9.8 GB | 89.6% | 80.10% | 0.3008 | 6887 | 168.2 |
| UD-IQ1_M | IQ4_NL / 11.5 GB | 22.3 GB | 10.8 GB | 93.4% | 81.99% | 0.2458 | 6697 | 165.9 |
| UD-IQ2_XXS | IQ4_NL / 11.5 GB | 23.4 GB | 11.9 GB | 93.6% | 84.00% | 0.1935 | 6942 | 165.0 |
| UD-IQ2_XS | IQ4_NL / 11.5 GB | 24.5 GB | 13.0 GB | 93.8% | 85.42% | 0.1616 | 6647 | 162.4 |
| UD-IQ2_S | IQ4_NL / 11.5 GB | 25.5 GB | 14.0 GB | 94.7% | 86.80% | 0.1312 | 6431 | 157.3 |
| UD-IQ2_M | IQ4_NL / 11.5 GB | 26.6 GB | 15.1 GB | 94.3% | 88.00% | 0.1084 | 6511 | 156.9 |
| UD-Q2_K_XL | IQ4_NL / 11.5 GB | 27.7 GB | 16.2 GB | 94.8% | 88.98% | 0.0928 | 6588 | 159.0 |
| UD-IQ3_XXS | IQ4_NL / 11.5 GB | 28.7 GB | 17.2 GB | 94.8% | 89.96% | 0.0760 | 6881 | 163.1 |
| UD-IQ3_S | IQ4_NL / 11.5 GB | 29.8 GB | 18.3 GB | 94.7% | 90.66% | 0.0664 | 6561 | 168.0 |
| UD-Q3_K_XL | IQ4_NL / 11.5 GB | 30.9 GB | 19.4 GB | 94.0% | 91.39% | 0.0569 | 6606 | 170.6 |
| **UD-IQ4_XS** | IQ4_NL / 11.5 GB | 32.0 GB | **20.5 GB** | **95.2%** | 91.83% | 0.0532 | 6148 | 172.3 |
| UD-IQ4_NL | IQ4_NL / 11.5 GB | 33.1 GB | 21.6 GB | 95.0% | 92.34% | 0.0474 | 7075 | 171.8 |
| UD-Q4_K_S | IQ4_NL / 11.5 GB | 34.2 GB | 22.7 GB | 94.5% | 92.72% | 0.0429 | 6159 | 171.4 |
| UD-Q4_K_M | IQ4_NL / 11.5 GB | 35.2 GB | 23.7 GB | 94.4% | 93.20% | 0.0387 | 7450 | 169.7 |
| UD-Q4_K_XL | IQ4_NL / 11.5 GB | 36.2 GB | 24.7 GB | 95.0% | 93.20% | 0.0375 | 7533 | 167.3 |
| UD-Q5_K_S | Q5_1 / 15.4 GB | 41.3 GB | 25.9 GB | 95.3% | 93.78% | 0.0319 | 6503 | 168.7 |
| UD-Q5_K_M | Q5_1 / 15.4 GB | 42.4 GB | 27.0 GB | 95.2% | 94.00% | 0.0292 | 6849 | 169.1 |
| UD-Q5_K_XL | Q5_1 / 15.4 GB | 43.2 GB | 27.8 GB | 95.0% | 94.20% | 0.0278 | 6698 | 168.7 |
| UD-Q6_K | Q8_0 / 21.8 GB | 50.9 GB | 29.2 GB | 95.3% | 94.35% | 0.0259 | 6816 | 167.0 |
| UD-Q6_K_XL | Q8_0 / 21.8 GB | 52.2 GB | 30.5 GB | 94.9% | 94.52% | 0.0247 | 7119 | 167.9 |
| UD-Q8_K_XL | Q8_0 / 21.8 GB | 62.3 GB | 40.5 GB | 94.8% | 95.49% | 0.0171 | 7727 | 152.5 |

Takeaway: **4-bit is the sweet spot.** UD-IQ4_XS is only 0.1 point below BF16; going higher in bit depth barely moves the accuracy score and mainly improves KLD / Top-1. On RULER long-context retrieval at 32K / 64K / 128K, UD-IQ3_XXS, UD-IQ4_XS, UD-Q4_K_XL and UD-Q8_K_XL all score 1.000.

### More quantization charts

Also from the [official Unsloth guide](https://unsloth.ai/docs/models/qwen4); copyright stays with Unsloth. The four key charts are at the top of this page; here are the remaining comparisons.





## 3. Speed: MTP and 24GB expert cache

**Expert cache on 24GB VRAM** (Unsloth Desktop, `--moe-cache-mib`, 4-bit decode tok/s):

| VRAM | Cache on | Cache off |
| --- | ---: | ---: |
| 24 GB | **131–138** (about 2x) | 69–72 |
| 16 GB | 127 | 70 |
| 8 GB | 95 | 53 |

**MTP speculative decoding** (UD-Q4_K_XL, greedy, thinking off, decode tok/s; official numbers are for a 32GB 5090, use as a directional reference for 24GB cards):

| Device | No draft (code / prose) | n-max 1 | n-max 3 |
| --- | --- | ---: | ---: |
| RTX 5090 32GB | 174.9 / 168.6 | 224.0 / 205.3 | 221.2 / 174.9 |
| Mac M5 Max 128GB | 91.2 / 91.2 | 118.5 / 111.1 | 118.8 / 95.9 |

Acceptance rate: about 0.89 at depth 1, 0.68 at depth 2, 0.48–0.51 at depth 3. **Depth 2 is the recommended default** (`--spec-draft-n-max 2`); depth 3 and 4 are slower. Every GGUF includes the MTP head, so there is no separate MTP file; the head is Q4_K / Q5_K / Q6_K / Q8_0 / BF16 (0.49–1.72 GB) depending on the quant.

### Find a recipe for your hardware (community measurements, 2026-12-06)

> Each row is one **same-box, same-config** measured recipe: hardware -> engine -> quant/precision -> key flags -> result. Do not compare numbers across rows; match your hardware, then reproduce the settings. Full conditions are in [BENCHMARKS section 1](assets/BENCHMARKS.en.md#1-matrix-overview).

| Your hardware | Engine | Quant / precision | Key flags & method | Measured result | Best for |
| --- | --- | --- | --- | --- | --- |
| 8-12GB + 32-60GB RAM | llama.cpp HIP | Q4_K_XL, q4_0 KV | `--n-cpu-moe 99`, MTP2, micro-batch 2048 | 24-31 tok/s, prefill 394 (RX 7600 8GB) | entry level |
| 12GB laptop | Strata / llama.cpp | UD-IQ4_XS | Strata expert cache vs llama.cpp `-ncmoe`, 1.9-2.2× | 104 tok/s (4070 12GB, 2014 Xeon) | reviving old cards |
| 16GB + 32GB RAM | Strata fork | UD-IQ3_XXS, int8 KV | 128K ctx + MTP, suffix drafting | 180.2 tok/s median, 66.5% MTP acceptance | coding agents |
| 16GB + 64GB RAM | llama.cpp | UD-Q4_K_XL + MTP | 256K ctx, q8 KV; MTP gives nothing at 12GB | 45 tok/s (Cline, no hallucination in repo) | long context |
| 24GB (3090/4090) | llama.cpp | **UD-IQ4_XS**, Q8 KV | `--moe-cache-mib`, `--load-mode none`, MTP depth 2 | 131-170 tok/s, cache ~2× | daily driver |
| 24GB (4090D) | **Strata 0.2.27 q4_lite** | Balanced 22.64GB + PLE-Q4 | `--kv int8 --mtp on --context 32k`, ~97% experts resident | 132-143 chat, 167.7 sustained decode | maximum speed |
| 24GB laptop (5090 Laptop) | **Basalt 0.7.2 / Strata 0.2.29** | calibrated NVFP4 + DFlash2 / UD-IQ4_XS + MTP sidecar | same box, same prompts, 32K single runs, four-engine check | Basalt **344.0** / Strata 265.0 / llama.cpp 157.3 tok/s; Basalt 8-stream aggregate 829.5 ⚠ | maximum decode speed |
| 24GB + big RAM | **seppia** | UD-IQ4_XS + seal2 KV | `--embed-host --quant kv=seal2 --ctx 1048576` + DFlash2 | **1M ctx in 23.0 GiB**, needle 2/2 | very long context |
| 32GB (5090) | llama.cpp | UD-Q4_K_XL + MTP | depth 2, all experts resident | 224 code tok/s | best quality |
| 32GB (5090) | Strata 0.2.26 Ultra | `.strata` Ultra + Q8_0 PLE | single `launch` command, int8 KV | 157/133 tok/s; 2.3-2.5× tuned llama.cpp | zero tuning |
| 32GB (5090) | Basalt | NVFP4 pack + MTP | Blackwell sm_120 only | 351 chat / 439 structured | peak throughput |
| 2× 3090 48GB | vLLM qwen4 image | W4A16 INT4 + FP8 PLE + DFlash2 | TP2 + NVLink, MTP1 / DFlash2 k=7 | 163.8-329.4 tok/s, 4 streams 499-855 | multi-GPU concurrency |
| 36-64GB Mac | oMLX v0.8.5 | oQ4e + MTP | SSD n-gram offload, Lightning MTP | 127 @1K, peak 149.5 @16K (M5 Max 36GB) | Mac first choice |
| 16GB Mac mini M4 | llama.cpp | UD-IQ2_XXS | `-ot per_layer_token_embd=CPU`, 16K ctx | 31 tok/s, prefill 335, 20/20 requests clean | Mac floor |

**Three tuning rules**: (1) keep the 20B Engram/PLE table in RAM or on SSD, never in VRAM; (2) pick KV precision by free VRAM - q4_0 sometimes beats q8_0 because it does not evict experts; (3) start with MTP depth 2, drop to 1 as soon as experts spill to CPU. **Use llama.cpp for prefill-bound work (RAG / document ingestion) and Strata or DFlash2 for decode-bound work (chat / agents).**

## 4. Swappable Engram tables (mix & match)

The last GGUF shard is the Engram table; the `engram/` folder has the same table at other precisions, and any quant can swap it in:

| Table | Size | Relative RMSE vs BF16 | KLD with UD-Q4_K_XL |
| --- | ---: | ---: | ---: |
| BF16 | 40.96 GB | 0 | 0.0319 |
| Q8_0 | 21.76 GB | 0.0053 | 0.0325 |
| Q5_1 | 15.36 GB | 0.0377 | 0.0321 |
| IQ4_NL | 11.52 GB | 0.0758 | 0.0334 |

Swapping trades accuracy for memory. Recent llama.cpp uses `--ple`; older builds can use `engram/set_split.py` to stamp the table as shard 2 of 2. Move the original table shard aside first.

## 5. Other formats

- **MLX 4-bit** (`unsloth/Qwen4-35B-A3B-MLX-4bit`): 34.0 GB, text only, no vision encoder and no MTP. On a MacBook Pro M5 Max (128GB), 512-token prompt: 2,711 tok/s prefill, 75 tok/s decode, 35.0 GB peak; 4,096-token prompt: 3,977 / 69 tok/s, 36.2 GB peak. KLD 0.0432, far better than a standard MLX 4-bit conversion (0.3356).
- **Basalt / Strata**: **Strata supports Qwen4 officially since 0.2.26** (the `qwen4-35b-a3b` family, CLI 0.1.74+; see the recipe table above) - no PR needed. Basalt upstream still has only an unmerged PR [#1263](https://github.com/jesdga95/basalt/pull/1263): a 16GB RTX 5060 Ti measured 13.7 GiB on card + 6.0 GiB experts in RAM, ~100-139 tok/s; upstream is Blackwell-only (sm_120). **A community Ada `sm_89` build now exists**: RTX 4060 Ti 16GB + UD-Q4_K_XL v3 measured 65.7 tok/s @8K, 42.9 @512K and 114.3 JSON with Hybrid MTP ([issue #2](assets/community/rtx4060ti-16gb-basalt/README.md), one machine). **On 24GB, GGUF + llama.cpp is still the least painful route; switch to Strata for decode speed.**

## 6. Other quant sources that fit 24GB

Besides the full Unsloth GGUF lineup above, these are the other 24GB-capable options found on 2026-12-04, ordered by reliability:

| Source | Quant | Download / resident | 24GB verdict | Notes |
| --- | --- | ---: | --- | --- |
| [ggml-org official GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) | Q4_K_M | 36.0 GB / **21.9 GB resident** | Fits, but less KV headroom than UD-IQ4_XS | imatrix-calibrated; KLD 0.1252, top-token 87.9%, clearly behind UD-IQ4_XS at 0.0532 / 91.83%; MTP is a separate sidecar |
| [Jfish123 Smart-16GB](https://huggingface.co/Jfish123/Qwen4-35B-A3B-Smart-16GB-GGUF) | UD-IQ2_XXS + IQ4_NL Engram | 11.9 GB weights + 11.5 GB table (disk/RAM) | Fits with lots of headroom | Measured on an RTX 5080 16GB, 128K context, ~120 tok/s; but 2-bit, so quality drops; Unsloth weights + tuned settings |
| [Jfish123 256K-16GB](https://huggingface.co/Jfish123/Qwen4-35B-A3B-256K-16GB-GGUF) | UD-IQ1_M + IQ4_NL Engram | 10.8 GB weights + 11.5 GB table | Fits with lots of headroom | Measured on a 16GB card at 262K context, ~89 tok/s and ~3,900 tok/s prefill; 1-bit class, only for very long context |
| Community single-file GGUFs ([Heretic](https://huggingface.co/synthetic0x/Qwen4-35B-A3B-Heretic-GGUF), Uncensored, etc.) | IQ2_M / IQ3_M | 22.4–25.8 GB single file | 22GB barely fits, 25GB does not | No Engram split, small KV headroom; derivative weights, verify provenance and quality yourself |
| [Basalt NVFP4 pack](https://huggingface.co/kaushikvira/Qwen4-35B-A3B-nvfp4-basalt) | NVFP4 + experts in RAM | 42.2 GB pack, 13.7 GiB resident on a 16GB card | Theoretically works on a 5090 Laptop (Blackwell), but needs an unmerged PR | Requires the Basalt `qwen4-35b` branch + CUDA 13; 16GB RTX 5060 Ti measured at 100–139 tok/s, 24GB should be roomier |

Takeaways:
- Best "works and keeps quality": still **UD-IQ4_XS**.
- Want an official GGUF without Unsloth's two-file layout: **ggml-org Q4_K_M** fits, but quality metrics are a clear tier lower and KV headroom on 24GB is tight.
- Want a measured long-context / 16GB recipe to copy: the two Jfish123 repos work, at the cost of 1–2 bit quality.
- No ISTA-DASLab Qwen4 quant found so far; Ollama has day-0 support, but no public size/speed table was found.

## 7. llama.cpp launch example for 24GB

Qwen4 support entered llama.cpp mainline in [#33626](https://github.com/ggml-org/llama.cpp/pull/33626); build the latest master.

```bash
# Thinking mode (recommended for coding / agents)
./llama.cpp/build/bin/llama-server \
  -hf unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS \
  -ngl 999 -fa on --jinja -c 32768 \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```

```bash
# Non-thinking mode
./llama.cpp/build/bin/llama-server \
  -hf unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS \
  -ngl 999 -fa on --jinja -c 32768 \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
  --reasoning off \
  --temp 0.7 --top-p 0.8 --top-k 20 --min-p 0.0 --presence-penalty 1.5
```

One-command launchers: [`run-24gb.sh`](assets/run-24gb.sh) / [`run-24gb.ps1`](assets/run-24gb.ps1), with overridable parameters. For measurements, append a row using [`benchmarks/README.md`](assets/benchmarks-README.md).

Gotchas:
- Disable thinking with top-level `reasoning_effort` or `--reasoning off`; putting it in `chat_template_kwargs` causes HTTP 500.
- If experts spill to CPU RAM, change `--spec-draft-n-max` from 2 to 1.
- Keep the default `high` reasoning level for multi-turn agents; `low` is faster per turn but often needs more retries.
- For long video, set `longest_edge` to 469762048 in `video_preprocessor_config.json` (about 224K video tokens); add `--no-mmproj` if you do not need vision.

## 8. FAQ

**Q: `UD-IQ4_XS` or `UD-Q4_K_XL` on 24GB?**
A: `UD-IQ4_XS`. It uses 20.5 GB resident weights and leaves about 3 GB for KV cache and the vision encoder. `UD-Q4_K_XL` needs 24.7 GB, already over the limit, and squeezes context.

**Q: HTTP 500 after sending `{"chat_template_kwargs":{"reasoning_effort":"off"}}`?**
A: That nested field conflicts. Use top-level `{"reasoning_effort":"off"}` or the launch flag `--reasoning off`.

**Q: `verify: needs the profile-filled VRAM expert tier` / `no expert profile for qwen4exp-40x256` - is VRAM short?**
A: No. The expert profile is missing and the message is misleading. Pass `--expert-profile` in Basalt (see [issue #1264](https://github.com/jesdga95/basalt/issues/1264)).

**Q: Engine exits with `fused_gr_read_multi: invalid arguments`?**
A: Qwen4's 2048-wide non-Flash shape breaks when a batch window exceeds 8 rows. Workaround: `--max-running 1`, until Basalt PR #1262 / #1263 is merged.

**Q: MTP gets slower once experts spill to CPU RAM?**
A: Change `--spec-draft-n-max` from 2 to 1; depth 3 and 4 are slower. Official measurements put the sweet spot at depth 2.

**Q: Can 24GB run the full 1M context?**
A: With GGUF you need Engram on SSD and int8 KV; whether 1M fits depends on RAM and SSD speed. Official 1M numbers were measured with 128GB RAM or multiple cards. For 16GB single-card setups, see the Jfish123 128K / 256K repos.

**Q: Can RTX 3090 / 4090 run Basalt?**
A: Upstream still cannot (Blackwell sm_120 only, PR #1263 unmerged). A community Ada `sm_89` build has been measured on an RTX 4060 Ti 16GB ([issue #2](assets/community/rtx4060ti-16gb-basalt/README.md)), but 3090 / 4090 are not validated with that build; llama.cpp or Strata remain the safe options.

## 9. Changelog

- 2026-12-04: Initial version. Full Unsloth 21-quant table, 24GB recommendations, MTP / Engram notes, other 24GB quant sources, 8 official Unsloth charts; repo renamed and given bilingual READMEs, SEO description / topics / aliases / FAQ, benchmark template and one-command scripts.
- 2026-12-04: Rebuilt as a quantization × hardware × engine benchmark library. Added [BENCHMARKS.md](assets/BENCHMARKS.md) / [BENCHMARKS.en.md](assets/BENCHMARKS.en.md) with public measurements on RTX 3090 / 5090 / 5060 Ti, V100, Mac M5, MI355X and B200 across llama.cpp / Basalt / Strata / FreeToken / TokenSpeed / SGLang / vLLM; repo renamed to `qwen4-35b-a3b-benchmarks`.
- 2026-12-04: Added author's own RTX 5090 Laptop 24GB run (llama.cpp b12973 + UD-IQ4_XS + MTP depth 1): 3,391-4,033 tok/s prefill, up to 157.3 tok/s decode, +22.5% from MTP, 20,960/24,463 MiB VRAM; 8 theme-aware charts and raw data link.
- 2026-12-06: Added 13 measurements from a cross-source sweep (matrix 18 -> 31 rows): official Strata support (0.2.26+), seppia 1M context on one card, three-engine comparison on 2×3090, a 2014 Xeon old-card test, plus oMLX / LM Studio / RX 7600 personal reports. Added the "Find a recipe for your hardware" table and corrected the stale claim that Strata support was still a PR.
- 2026-12-06: Added cross-model quantization quality comparison — Top-1 / KLD / benchmark-retention curves (Artificial Analysis style) for Qwen4-35B-A3B / Qwen3.8-27B / Inkling-2-Mini / Qwen3.8-Flash-Next, with 4 theme-aware SVGs, an offline interactive explorer `quality-explorer.html` and bilingual `QUALITY_COMPARISON.md`; cross-publisher protocols are explicitly marked non-comparable.
- 2026-12-06: Added the "same-benchmark absolute score matrix" — 8 same-protocol panels / 66 quant variants, tests on the x-axis with one line per variant; includes an offline explorer `benchmark-matrix.html`, bilingual `BENCHMARK_MATRIX.md` and 16 theme-aware SVGs. Sources include ISTA GSQ-RCO's absolute reasoning scores, Qwen4's official four-model table, and KLX / LAMQ personal-repo paired evaluations; every protocol and dispute is annotated.
- 2026-12-06: Added the [Decision Explorer](assets/decision.html) — turns "which model / quant to pick" into an actionable verdict: a conclusion-first card at the top (why 24GB users should pick Qwen4 Q4 over 27B / Inkling / Flash-Next), a panorama scatter plot (size × estimated comparable score with a 24GB line), and a duel bench with an inequality check. Method: Qwen's official 12-test same-ruler baseline × each tier's fidelity, a directional cross-evaluation-set estimate. Data: `assets/decision/data.json`.
- 2026-12-06: Expanded the explorer 37→51 tiers across 7 real publisher panels (27B: ISTA/KLX/superalesha, 18 tiers; Inkling: LAMQ/QUASAR, 8 tiers); filled circle = primary panel, diamond = supplementary. Qwen4's other quantizers are flagged as a data gap (no same-protocol per-tier measurements) rather than fabricated. Added a static panorama `assets/decision/panorama.svg` (light/dark) at the top of the README; removed 13 old comparison-image embeds from the homepage (image files kept for the interactive explorers).
- 2026-12-06: Added a **color legend to the bottom-right of the homepage panorama** (static SVG) — one entry per line (8 lines = model × quantizer), color-coded by model, solid = primary / dashed = supplementary publisher, with tier counts. The legend is generated from data.json panels and grouped by model. GitHub homepage `<img>` does not execute JS so hover details are not possible there; the legend stands in, while hover interaction remains in `decision.html`.
- 2026-12-06: The panorama now has **two switchable lenses**. Lens A (task-score retention, for the verdict) adds 27B's 3 UD@ISTA same-protocol re-test tiers → 51→54 tiers / 8 panels, giving **an Unsloth line for all four models**. Lens B (Unsloth same-source Top-1) is new: same publisher, same Dynamic v3.1, comparing per-tier Top-1 curves of Qwen4 (21) / Flash-Next (10) / Inkling (9); 27B's official tier table is image-only with only scattered anchors, explicitly flagged as a gap rather than fabricated. Lens B is token-level agreement, not capability retention — it is not subtracted from Lens A scores and does not feed the duel bench. Unsloth's four official model pages were re-checked online for per-tier metric coverage.
- 2026-12-06: Slimmed the homepage — the panorama explanation is now one short paragraph (why Qwen4 + roughly where it lands), with details routed to `decision.html`, and a note that the repo's core is the device measurements. Panorama legend now uses full recognizable model names (Flash → Qwen3.8 Flash-Next, 27B → Qwen3.8-27B). Added `assets/decision/speed-by-hardware.svg` (zh/en × light/dark) — a horizontal bar chart of 18 representative device × engine combos from the speed table, colored by engine, placed above the hardware table; seppia's HumanEval peaks are noted as excluded.
- 2026-12-06: Added real Qwen4 quantized numbers for RTX Spark (MSI EdgeMesa 57.8->67.3), DGX Spark (48.06/49.10, 140.9 at 4 streams), ASUS GX10 (112.03), Apple M1/M2/M3/M5, AMD PRO 395 (92 / 82.1) and R9700 (191). **All merged into the existing "Hardware speed lookup" table and the same `speed-by-hardware.svg`, sorted by tok/s descending** — no separate home-device chart or section; the proxy chart and `unified-speed*.svg` were removed. No public PRO 495 single-stream figure was found as of this date, and that gap is stated explicitly.
- 2026-12-06: Added the repository URL at the bottom-right of the top charts. Since SVG does not render reliably in WeChat, homepage images now use **2x-resolution PNG** (hero / panorama / speed, zh-en × light-dark, 8 files; new generator `.workbuddy/tools/svg_to_png.py` renders via Edge), and both READMEs now reference `.png`. SVGs are kept for the interactive pages. The panorama canvas was also made taller so its footnote no longer overlaps the X-axis ticks.
- 2026-12-06: Merged community PR #1 (@2409324124): single RTX 3090 / llama.cpp b13023 measurements; Q4_K_M + Q8_0 MTP at 128K input lifts decode from 43.627 to 70.068 tok/s at depth 2 (96 requests / 32 configs raw CSV in `assets/community/rtx3090-llamacpp-b13023/`); matrix 31 -> 35 rows. Thanks for the contribution.
- 2026-12-07: Added a **Qwen4-35B-A3B x ISTA-DASLab GSQ-RCO** panel to the explorer (4 tiers: IQ2_S / Q2_K_XL / IQ3_XXS / IQ3_S) — the first per-tier quality measurements for Qwen4 from a second independent publisher. Official AIME25/GPQA-D/LCB v6 + task average vs BF16: IQ3_XXS 99.60% fidelity (14.03GB on-GPU), IQ3_S 99.27% (15.11GB). Different protocol from the Unsloth panel — compare shape, not absolute scores. Panorama / explorer / PNGs regenerated, 54->58 tiers, 8->9 panels.
- 2026-12-07: Charts now use **two-layer colors to distinguish quantizers**: line color and point outline still encode the model (keep the original "color = model" reading), while the point **fill** encodes the publisher — **Unsloth orange, GSQ-RCO purple**, UD@ISTA light orange, KLX blue, superalesha green, LAMQ teal, QUASAR pink. Filled circle / dashed diamond still mark primary / supplementary panels. The static panorama (light/dark PNG+SVG) and `decision.html` legends are updated; Qwen4 Unsloth and GSQ points are no longer confusable.
- 2026-12-07: Merged community [issue #2](https://github.com/lifeidle/qwen4-35b-a3b-benchmarks/issues/2) from @zefstones: single **RTX 4060 Ti 16GB Ada `sm_89` + Basalt 0.5.7 community Ada build + UD-Q4_K_XL v3** — 65.7 tok/s @8K, 58.6 @32K, 52.5 @128K, 46.9 @256K, 42.9 @512K; Hybrid MTP JSON 114.3 (depth 3), code 99.6 (depth 2); 512K SSD session restore 233.89->17.54 s (one run); experimental 1M `q4_0` KV at 29.3-30.8 tok/s (needs a verification hint, not a reliability claim), plus teacher-forced BF16 fidelity. Raw tables and limits in `assets/community/rtx4060ti-16gb-basalt/`; matrix 35->38 rows. Corrected the stale "Basalt Blackwell-only" claim — **upstream is still sm_120 only, but a community Ada build exists; 3090/4090 remain unvalidated**.

- 2026-12-07: Completed contributor attribution — added real-change authored commits for [@2409324124](https://github.com/2409324124) ([PR #1](https://github.com/lifeidle/qwen4-35b-a3b-benchmarks/pull/1)) and [@zefstones](https://github.com/zefstones) ([issue #2](https://github.com/lifeidle/qwen4-35b-a3b-benchmarks/issues/2)), each with a `## Provenance` note in their data directory. Thanks to both for the single-machine measurements.
- 2026-12-08: Added a **three-layer classified benchmark matrix** — every run carries three tags: **L1 hardware/VRAM** (tier x platform), **L2 quantization** (family x bit width), **L3 engine/driver** (engine x MTP/DFlash2/MoE-cache techniques); 48 runs total. New offline filter page `assets/matrix3d.html` (linked 3D filtering, sorting, author/derivative views), static overview chart (light/dark PNG+SVG), and `assets/matrix3d/data.json` as the single source; BENCHMARKS (both languages) gained a "3-layer tags" column. Added 9 first-hand local runs from a web search (N1-N9): Jeena RTX 3060 12GB 37->71 tok/s, Wanke Notes RTX 3060/V100 16GB ablation, CyberQ RTX 5060 Ti MTP-depth comparison, Mac mini M4 16GB, Splash+DFlash2 on M5 Max, V100 32GB 3.4GB-VRAM cache curve, custom mixed-precision quants. Derivative weights are marked ⚠️ and kept separate from official original weights.
- 2026-12-08: Added the working [online Quantization Selection Matrix 4D](https://models.specul.com/benchmark/matrix4d.html) to the top of the README and the GitHub About section — filter by task x model x VRAM tier x quant family / bit width x publisher protocol across 54 tiers with live estimated scores; cross-protocol results are directional only. Offline counterparts: `decision.html` and `matrix3d.html`.
- 2026-12-09: Merged community [PR #3](https://github.com/lifeidle/qwen4-35b-a3b-benchmarks/pull/3) (@luckiday): RTX 4080 SUPER 16GB + native Windows seppia v0.6.3 + DFlash2, 12 short prompts over three runs, median 100.03 tok/s end-to-end / 127.50 decode, TTFT P50 219.6 ms. ⚠️ Required freeing host memory and a 5,600 MiB host-pinning cap; inputs 32–736 tokens only — not a long-context claim. Matrix 48→49, lookup + speed chart synced; raw CSVs in `assets/community/rtx4080super-seppia/`. Thanks for the contribution.
- 2026-12-09: Added [Magnitude v0.3.20 official developer self-test](https://magnitude.dev/benchmarks#qwen4) (Tom Greenwald's 12-08 X post, verified against the first-party table): RTX 5090 decode **710** / prefill 14,696 tok/s (3090 277, DGX Spark 162, M5/M4/M2 Pro 99/96/36). ⚠️ NVFP4 44GB model larger than VRAM with experts streamed from SSD, 64K + speculative decoding (DFlash2) + defaults, rounded numbers; "nearly 3x" is speedup vs its own older version (241→710), **not cross-engine, not third-party, no quality metrics, do not mix with resident-VRAM rows** — not the general speed. BENCHMARKS rows 40-46, three-layer matrix 49→56, two lookup rows; special methodology excluded from the speed chart per the rule. Verbatim table + Methodology in `assets/community/magnitude-v0320-nvfp4/`.
- 2026-12-09: **Hardware lookup redesigned** — the old speed ranking is archived; the homepage now uses the [hardware quick-reference map](assets/decision/hardware-map-en.png): 6 VRAM tiers × 6 engine families plus 6 same-card engine-gain pairs. seppia peaks / Magnitude SSD streaming / derivative weights are ⚠ and excluded from cell ranges. The lookup is now a tier route table plus 37 tier-grouped detail rows, with a new [interactive hardware guide](assets/hardware-guide.html) (click a cell to see all 56 runs; filter by tier / engine / quant / methodology).
- 2026-12-09: **Homepage charts slimmed** — the three-layer overview duplicated the hardware map on the "hardware × engine" axis, so its image was removed from the homepage top and replaced with a short text entry plus the [offline interactive matrix](assets/matrix3d.html); the static overview moved to the top of [BENCHMARKS](assets/BENCHMARKS.en.md) (file kept). The homepage now reads as one chain: selection panorama → hardware map → detail table.
- 2026-12-09: **Community contributions attributed in the homepage table** — added [@2409324124's (PR #1)](https://github.com/lifeidle/qwen4-35b-a3b-benchmarks/pull/1) RTX 3090 / llama.cpp b13023 row (previously only in the changelog) and gave all three community runs a `@author · PR/issue · run` Source column: [@zefstones (issue #2)](https://github.com/lifeidle/qwen4-35b-a3b-benchmarks/issues/2), [@luckiday (PR #3)](https://github.com/lifeidle/qwen4-35b-a3b-benchmarks/pull/3). Added an "open an Issue/PR" callout below the table; detail rows 37 → 38.
- 2026-12-10: Matrix 56→**64 runs** (47–54): the 5090 Laptop four-engine same-box check entered the lookup (Strata 0.2.29 **265.0** / Basalt 0.7.2 NVFP4 **344.0** / Magnitude 0.3.23 137.0, author runs, [BENCHMARKS §0.1](assets/BENCHMARKS.en.md)); Basalt's 72-config full matrix + 1M context (§0.2; 8-stream aggregate 829.5 ⚠ kept separate); AMD official Day-0 HIP EP v0.5.4 (Strix Halo 395 **109.5** DFlash2, Gorgon Halo PRO 495 **62.6** — fills the PRO 495 gap); gshell.dev dual RTX 5060 Ti three-engine (Strata 153 JSON); Emerald v0.4.0 on RTX Spark N1X (solo code 208–213); llamaperf 4090 Kvark-Sparkle derivative (380.0 ⚠). Hardware map + interactive guide regenerated with 64 runs; new engines HIP EP / Emerald join the "Other / MLX" family; same-card gains add 5090 Laptop 157.3→344.0 (+119%, different weight recipes); the three-layer overview grew taller for the new engine tags.
- 2026-12-12: Matrix 64→**74 runs** (55–64): radeon-arena AMD three-device full-engine matrix (R9700 single/dual/quad Radiance IQ8R **187.4** single / 945 @32 slots, SGLang RDNA4 **64.0**, W7900 Radiance **98.6**, Strix Halo **45.5**, rows 55–59, leaderboard method, speed only); GPUwerk DGX Spark first-hand (llama.cpp MTP **64.4** / vLLM FP8 **38.2**, rows 60–61, ⚠ concurrency is aggregate); RTX 5090 desktop tuning (HF blog Abdelkareem: stock 204.3 → tuned **275.1** +34.6%, adaptive spec 809.8 / 1007.9, row 62); dev.to 5090 first-hand (UD-Q4_K_M 8K **197–202**, 250K 150.3, row 63); llamaperf 5090 basalt (**512.9** single, 8-slot aggregate 1,258.5 ⚠ not mixed, row 64). New engines Radiance / LexiEngine / Betelgeuse / Polystrata registered in the "Other / MLX" family; hardware map + interactive guide regenerated with 74 runs.
- 2026-12-13: Matrix 74→**77 runs** (65–67): three 12-12 first-hand additions via llamaperf — M3 Ultra 96GB Inco Splash Q6_K+DFlash2 (**199.0** short ctx; 185.8/150.6/159.5/117.5 at 262K–943K, 5/5 retrieval); 2× RTX Pro 4000 SFF Blackwell 70W Basalt NVFP4 (**185.0** average, peak 387; Strata 84 / llama.cpp 71 on the same hardware); RX 9070 XT 16GB Radiance 2.9.0 IQ5R-DF2 (HumanEval+ **373.7** avg / 553.6 peak, 16-slot aggregate 944.2, AIME 2025 93.33%). Charts and interactive guide regenerated with 77 runs.
- 2026-12-13: Matrix 77→**80 runs** (68–70): new engine **Atomic Engine** (Atomic Chat's own, a PolyStrata fork, `AtomicBot-ai/atomic-engine`) enters the lookup — official bench RTX 4070 Laptop 8GB **62.8** @2K / RTX 5090 Laptop 24GB **158.6** @2K (2.6–3.1× vs llama.cpp on 8GB/12GB cards, ~2× on 24GB/32GB); dev.to RTX 3070 Ti 8GB same-file engine swap **70.4** vs Strata plain 51.22 (1.4×, MTP acceptance ~98%). Also notes the Atomic Llama.cpp TurboQuant fork (KV cache up to 4.3× smaller). Charts and interactive guide regenerated with 80 runs.
- 2026-12-13: Matrix 80→**88 runs** (81–88): five more genuinely independent new engines entered the lookup — **qwengine** (satellitedown C++20/CUDA, 5090 DFlash2 **1,144.6** @coding-turn1, pp32768 peak 1,448.7 ⚠ code-peak methodology), **NInfer-all** (iamwavecut, 4090 UD-IQ4_XS+DFlash2 **378.3**, 35-min sustained load zero crash), **tqLLM** (YTan2000, 3090 peak 514.1 / V100 2.97× / 5060 Ti 1.40×, 100% --exact parity), **DankAttn** (Dankpaws from-scratch Metal 4 engine, M5 Ultra Burst edit peak **914.1**, ⚠ only speeds up editing existing text). Engines 28→32, all join the "Other / MLX" family. Charts and interactive guide regenerated with 88 runs.
- 2026-12-14: Matrix 88→**92 runs** (89–92): four 12-13 first-hand Reddit additions — Gauss8D RTX 3060 12GB invram-run 2.13-bit (86.5, ⚠ extreme quant), Strix Halo 128GB Q8_0 llama.cpp Vulkan (42.0, same-box Flash-Next/27B refs), Heretic v3 RTX 3080 10GB Strata (134.4, ⚠ derivative quant), M5 Max 128GB oMLX+Splash UD-Q8_K_XL (~150). New runtime invram-run joins the "Other / MLX" family. Charts and interactive guide regenerated with 92 runs.


- 2026-12-20: Matrix 106→**110 runs** — added four first-hand community runs: RTX 5060 Ti 16GB Strata Ultra vs Hybrid NVFP4-expert A/B (76.5→126.1 prose, 268.2 code edit; rows 107–108), RTX 4060 Ti 16GB PolyStrata Q4_K_M 512K steady (129.2 thinking, 488K 15/15; row 109, ⚠ derivative uncensored), Raspberry Pi 5 + MI50 32GB RustingStrata (48.8 MTP @0; row 110). Engines 27→28; new engine RustingStrata. Community archive: `assets/community/github-2026-12-20/` · `assets/community/github-2026-12-20b/`.

- 2026-12-20 (wave 5): Matrix 110→**114 runs** — four community first-hand runs: 8GB laptop Qwen4-8G-Turbo peak 186.67 (114, ⚠ uncensored derivative), RX 9070 XT Strata HIP 151.0 / prefill 4,381 (112, ⚠ abliterated), RTX 4090 audit 263.0 @128K / 242.7 @120K (113), 2× Tesla P100 q4e 156.3 / 4-way aggregate 220 (111). Engines 28→29 (q4e / Qwen4-8G-Turbo).

- 2026-12-20 (page optimisation): speed chart rebuilt as a full 109-run single-stream "device x quant model x engine" grouped bar chart (coloured by quant family, scenario + ⚠ annotated); hardware map reduced to the enlarged 6 x 6 grid only (side route panel and bottom bars removed); homepage now shows the three images first (no long prose before them); all 114 detail rows merged into one small-font table (tier column grouped by VRAM, no horizontal scroll); top three PNGs compressed to 78-470KB.

- 2026-12-21 (wave 6): Matrix 114->**123 runs** - nine first-hand community additions: RTX 5090 jade (reasoning 664 / edits 1,209; 115), RTX 4090 NInfer-all Heretic GSQ-RCO (mean 606; 116, ⚠ uncensored), RX 7900 XTX Crimson UD-IQ4_XS (323.5; 117), A100 hyperopt (0K peak 427.31; 118, ⚠ Cyber fine-tune), single RTX 3090 seppia (691.2 / 1M 136; 119), DGX Spark BARE (copy/edit 224.5; 120), Snapdragon X2 ARM (chat 34.86; 121), IBM AC922 3x V100 TP3 (521; 122), 2x Ascend 310P (32.6; 123). Speed chart now 118 single-stream runs.

- 2026-12-22 (wave 7): Matrix 123->**130 runs** - seven first-hand community additions: RTX 3090 llamAmpere (100K decode 370.0; 124), RTX 5090 TensorFold carbon-v6 (c=1 peak 632.3; 125), RTX 3090 Ti nefon (291.1 / prefill 19,845; 126), MI50 Ruby 2.1.3 (MTP 160.9; 127), RX 9070 XT LookAtMyQuant (137; 128), CIX P1 Zhouyi NPU (13.30-14.03; 129), PS5 Linux Vulkan (~97-100; 130). Speed chart now 125 single-stream runs.

- 2026-12-23 (wave 8): Matrix 130->**137 runs** - seven first-hand community additions: DGX Spark sojufx (C1 259.1 / C4 684.7; 131), RTX 5090 PickleEngine (peak 1,274.4; 132, ⚠ ablated), 4x V100 SGLang (~177; 133), RX 7900 XTX Tokenkessel (~150-195; 134), XDNA2 + RTX 8GB Polymerase (35.4; 135), Hexagon v79 phone (11.60; 136), M5 iPad Pro / iPhone 17 Pro Max TensorFold iOS (21.3 / 13.3; 137). Speed chart now 132 single-stream runs.

## 10. Sources

- Community archive (2026-12-20, rows 107–110): [assets/community/github-2026-12-20/README.md](assets/community/github-2026-12-20/README.md)
- Sister benchmark repos: [mistral-5-nano-nemochonk-95b-benchmarks](https://github.com/lifeidle/mistral-5-nano-nemochonk-95b-benchmarks) · [muse-glimmer-1.5-30b-benchmarks](https://github.com/lifeidle/muse-glimmer-1.5-30b-benchmarks) · [llm-quant-benchmarks](https://github.com/lifeidle/llm-quant-benchmarks) · [qwen4-27b-flash-air-forecast](https://github.com/lifeidle/qwen4-27b-flash-air-forecast)

- Project docs: [Project summary](assets/PROJECT_SUMMARY.en.md) · [AI handoff](assets/HANDOFF.en.md)
- [Unsloth: Qwen4-35B-A3B run guide](https://unsloth.ai/docs/models/qwen4) (quant table, speeds, MTP, Engram swapping, 24GB advice)
- [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
- [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- [ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) (official Q4_K_M / Q6_K / Q8_0 and KLD numbers)
- [Jfish123 16GB setup](https://huggingface.co/Jfish123/Qwen4-35B-A3B-Smart-16GB-GGUF) / [256K setup](https://huggingface.co/Jfish123/Qwen4-35B-A3B-256K-16GB-GGUF) (measured launch configs)
- [sfumato-ai/seppia](https://github.com/sfumato-ai/seppia) (bare-metal C++, 1M context on one 24GiB card) · [tonyd2wild](https://github.com/tonyd2wild/Qwen4-35B-A3B-RTX3090) (W4A16 + DFlash2)
- [llamaperf Qwen4 model page](https://llamaperf.com/model/qwen4) · [Mykola Aleksandrov 5090 engine comparison](https://www.mykolaaleksandrov.dev/posts/2026/12/strata-vs-llamacpp-qwen4) · [2014 Xeon Strata vs llama.cpp](https://wpnews.pro/news/qwen4-on-a-2014-xeon-reaches-104-tokens-per-second-strata-against-llama-cpp)
- Quality comparison sources: [AtomicChat 27B](https://huggingface.co/AtomicChat/Qwen3.8-27B-GGUF) · [Bartowski+SINQ 27B](https://huggingface.co/Anbeeld/Qwen3.8-27B-GGUF-Bartowski-SINQ) · [QUASAR-QAT Inkling-2-Mini](https://huggingface.co/QUASAR-QAT/Inkling-2-Mini-GGUF) · [AtomicChat Inkling-2-Mini](https://huggingface.co/AtomicChat/Inkling-2-Mini-GGUF) · [Unsloth Flash-Next D3.1](https://www.unsloth.ai/docs/zh/ji-chu/dynamic-3.0-ggufs) · [ISTA GSQ-RCO](https://huggingface.co/pfeifferj/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)
- [ISTA-DASLab Qwen4 GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (per-tier Qwen4 quality: AIME25/GPQA-D/LCB v6, 4 tiers)
- [@zefstones' RTX 4060 Ti 16GB Ada measurements](assets/community/rtx4060ti-16gb-basalt/README.md) (Basalt 0.5.7 community `sm_89` build + UD-Q4_K_XL v3; [issue #2](https://github.com/lifeidle/qwen4-35b-a3b-benchmarks/issues/2))
- Same-benchmark matrix sources: [ISTA 27B GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF) · [ISTA Flash-Next GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) · [Unsloth's rebuttal of ISTA](https://unsloth.ai/docs/models/qwen3.8.md) · [KLX 27B (personal repo)](https://huggingface.co/KarLexAI/Qwen3.8-27B-GGUF) · [LAMQ Inkling 5.4GB (personal repo)](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB) · [27B 300-task + agentic](https://vramcalculator.com/qwen-3-8-27b-quantization) · [GSQ-RCO table mirror](https://eogee.com/article/226)
- Engine status: Strata officially supported since 0.2.26; Basalt is still [PR #1263](https://github.com/jesdga95/basalt/pull/1263)

> Checked 2026-12-04, extended through 2026-12-10 / 2026-12-12. Engines and quants move fast; refer to the linked sources. ⚠️ Short-prompt peaks with block-diffusion drafting are not the same as sustained decode.
- 2026-12-16: Matrix 92→**95 runs**: PR #5 merged (93, Apple M1 Pro 16GB derivative 2-bit Unbound + self-trained EnCode DFlash2, 28.23→35.10 tok/s +24.3%, ⚠ derivative) plus two 12-15 first-hand llamaperf runs (94 2× RTX 5060 Ti Basalt NVFP4 TP2 315.5 tok/s, ⚠ single smoke pass; 95 AMD MI50 32GB Strata Q6_K_XL 89.96, median of 5). Charts and interactive guide regenerated with 95 runs.
- 2026-12-17: Matrix 95→**97 runs**: two 12-16 first-hand llamaperf additions, both ⚠ derivative weights — 96 RTX 3060 12GB Basalt abliterated UD-Q4_K_XL (75.0, 512K); 97 RTX 5090 Basalt Apex MXFP8 (peak **776.9**, highest 5090 single-stream in this repo, but a BF16 MoE post-training fine-tuned derivative, not official stock weights; several benchmarks improved vs stock but IFEval/HumanEval+ regressed). Charts and interactive guide regenerated with 97 runs.
- 2026-12-18: Matrix 97→**102 runs**: five first-hand 12-17/18 additions — RX 9070 XT GSQ-RCO IQ3_XXS (171.3, self-claimed 16GB record, HumanEval+ 94.51%); JetBrains official Junie Local Strata fork (RTX 4070 SUPER 12GB **167** / 5070 Ti 16GB 324 / RTX 3090 321, 500K ctx, 57/100 quality ties FP8, ⚠ early preview); Google **LiteRT-LM** new engine single-file build (5080 Laptop Q2 125 / 4090 Q4 198, MTP off); W7900D 48GB MTP comparison (Q4_K_XL 101→137). Engines 33→34 (LiteRT-LM). Charts and interactive guide regenerated with 102 runs.
- 2026-12-19: Matrix 102→**104 runs**: two 12-18 first-hand llamaperf runs — 103 RX 9070 XT 16GB Strata v0.2.34 + DFlash2 (**174.4** avg / 326 peak, Strata peak record; HE+ 92.68%, LCB v6 76.67%); 104 R9700 32GB Radiance Heretic v3 (180.2, ⚠ derivative uncensored). Charts and interactive guide regenerated with 104 runs.
- 2026-12-19: Matrix 104→**106 runs**: merged author self-test repo `qwen4-35b-a3b-5090-laptop-24gb` (full raw archive at `assets/community/author-5090-laptop/`) — 105 Swift NVFP4 production stack (xhigh output tokens −41%, wall clock −12%, ⚠ derivative base); 106 Basalt 72-config matrix + full 1M (8u aggregate 829.5, 1M TTFT 117.6s). ★/47/48/49 source links now point to the in-repo archive. Original repo renamed to `mistral-5-nano-nemochonk-95b-benchmarks` and rebuilt as a Mistral 5 Nano benchmark repo.
- 2026-12-20: Streamlined homepage - removed the selection panorama image (`assets/decision/panorama.png`, file kept) that overlapped with the unified first chart; the "estimated score after quantization" chart is now the sole cross-model comparison. The "Why Qwen4" rationale moved under the first chart, with `decision.html` kept as a text link. Aligns with the muse-glimmer repo's 12-19 simplification.
- 2026-12-20: Streamlined first-chart prose - compressed the generic template blurb, long method paragraph, and verbose "why pick" into a read-guide + one-line method + one-line rationale; rationale and decision.html entry kept, aligned with the muse repo.
- 2026-12-20: Added interactive first chart `assets/unified/local-quant/interactive.html` (one shared engine, per-repo embedded data) - view 1 six-model comparison, click this repo's model to reach view 2 per-tier per-provider fidelity with provider/bit/size/fidelity filters and a sortable pick table; cross-provider compares relative-to-full retention only. Homepage first-chart prose trimmed again; static image kept as offline fallback.
