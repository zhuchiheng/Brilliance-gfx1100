# Strata 家族扫描 — 2026-12-24 07:00 (UTC+8)

> 窗口：基线 = 昨晚 03:00（UTC+8）= `2026-12-23T19:00:00Z`。只报此之后的新动作。
> 方法：GitHub API（curl + git-credential token）+ 本地克隆（`tmp-amd-sweep\tmp-amd-sweep-clones\`）。
> 对照（Brilliance fork）：Qwen4-35B-A3B IQ4R-V4 + DFlash2，256 专家选 8，hidden 2048，全驻留，
> RX 7900 XTX 24 GB（gfx1100，PCIe4.0 over USB4），drafter 接受率是唯一剩余杠杆。
> 可搬性三档：**直接搬**（有对应文件）/ **改搬**（机制可借，代码要重写）/ **不搬**（场景不符）。

## ① 新提交表（since 2026-12-23T19:00Z）

### 上游 Niko1221/Strata — 36 commits 全部在 19:04–19:05Z 落地 = 一次 v0.2.41 / engine 0.1.93 发布窗
（`1f5c5637` Release bump；其余是窗口内合并的 PR + 发布整理）

| commit | 标题（截断） | 相关度 |
|---|---|---|
| 1f5c5637 | Release: bump Strata 0.2.41 / engine 0.1.93 | 基线推进（0.2.40→0.2.41） |
| 55033e3b | glimmer: allow seven DFlash proposals for eight-row verification (#11093) | glimmer 引擎，非 Qwen4 |
| a6a17df0 | Speed up Qwen4 GGUF prompt projections on SYCL BMG (#11097) | Qwen4 prefill，但 SYCL/Intel |
| bcaf19b1 | ncx: calibrate AMD HIP CPU experts against PCIe copy (#10876) | 混合驻留标定 |
| 4b955cb4 | dflash2: stage cross-device QSA selection rows (#10809) | 多卡稀疏 KV |
| abc8b28a | nemochonk: GDP halo buffer kGdpQkvC 11264→16896 + static_assert | nemochonk |
| 1f5660aa | packaging/glimmer: Windows HIP runtime DLLs, Zero-BLAS | 打包 |
| 725bdf88 | core: disable STRATA_PF_GEMM_W8A8 default on sm_86 (#10804) | Ampere |
| efa72cd3 | core: beat serve watchdog during slow SSD conversation spill I/O | 主机侧，+82/-8 |
| 28e603d6 | ncx: avoid Windows 10-15 ms timer sleep in wait_backoff() (#11072) | ncx |
| 其余 ~26 条 | glimmer vision/metal/sycl/dsv41/web/TUI/打包 | 低（非 Qwen4/gfx11） |

**要点：窗口内上游没有新的 Qwen4 `q4_lite` 内核提交、没有新 KV 量化档、没有 gfx1100 专属修复。**
全部集中在一处发布。36 条里与 Qwen4 相关的只有 a6a17df0（SYCL）与 bcaf19b1（标定法，已列为可搬件之一）。

### nicejunjie/Strata-rdna3 — 窗口后 0 新提交（API `since` = 0 条）
- `pushed_at = 2026-12-23T15:11:03Z`（= 基线前 22:11+08）。main 头 `a6c75bcb`。
- 最近一批在基线**之前**：`a6c75bcb STRATA_INTERACTIVE_CHUNK`（流式/非流式同切割）+ PR #54/#55/#56 合并
  （单卡调度：活跃 reply 有界 decode 领先 / 缩短单卡 prefill 片段 / HIP prefill∥batch decode 实验）。
  **这些是 rdna3 侧新机制，但都在窗口前，属基线外延，不重报。**
- 落后上游关系不变（基线：落后 ~116 提交）。

### cennac/Strata-rdna3 — 窗口后 3 条（本地克隆已 fetch，与远端一致）
| sha | 时间(+08) | 内容 |
|---|---|---|
| e9c6ae95 | 12-23 20:38 | 双卡基准入册：Qwen4 双副本（0.2.40≈0.2.35 持平 405/575，队列 7 无增益）+ Flash-Next 分层（0.2.40 回归 ~35%） |
| 3e5a9c96 | 12-23 18:06 | 清理 devdoc.msg |
| 022c030c… | （基线内） | 主分支升到 0.2.40 RDNA3 |
- **纯文档/基准，无新内核。** 双卡副本结论「队列 7 无增益」对我们双卡思路是个弱负信号。

### 衍生 / 镜像 repo（窗口内有 push 的）
| repo | pushed(+08) | 性质 | 窗口内动作 |
|---|---|---|---|
| **AlligatorDan/Strata-7900XTX** | 12-24 03:19 | **gfx1100 7900XTX 优化 fork（Qwen4-35B-A3B）**，默认分支 `q4-turbo-gfx1100` | 3 条：README 分支整理 + 合入 v0.2.39；分支 `pr/glimmer-hip-*` 在 12-24 03:09 重新 merge 上游 main。**最相关的衍生。** |
| freriadoc/Avalon | 12-23 18:32 | llama.cpp fork，MoE experts-in-RAM，677★ | ggml-cuda MOE4 NaN-router guard（#192） |
| tzivaeris/okyloom | 12-24 03:25 | AMD 卡大模型引擎 | 「长 prompt 快 23–30%」 |
| ByronLeeeee/draftspan | 12-24 00:18 | Adaptive prompt lookup（文档复制/编辑） | v5 regular edit policy + RTX 6000D 对比 |
| matthewhale/RadiSalt-MMAScout | 12-23 19:16 | C++20 MoE 推理套件（CUDA basal） | 「Quick screens: 20 setups」 |
| fengqiaoba/Excalibur | 12-23 19:20 | MoE 引擎 RX 7800 XT (gfx1101) | M3.1/M4.1 DONE ledger |
| marbink/xtx | 12-23 23:16 | Rust AMD 引擎 7900XTX | qwen4 serve 释放权重文件 page cache |
| nerdrx/rdna3-fusions | 12-17 | **Radiance 的 fused HIP 内核（关 RDNA3↔RDNA4 gap）** | 窗口外（12-17），但直接服务我们 fork |
| toreael/rdna3-moe-tuning | 12-22 | Strata-rdna3 树 + Qwen4 基准/日志 | 窗口外（12-22），200+ tok/s 实测 |
| lixius/Strata-rdna3 | 12-12 | nicejunjie 的 fork | 窗口外；独有 int2 GEMM / QSAQUAD / DPF（基线件） |

## ② 深读（4 个）

### A. PR #11268 — Windows HIP verify-graph 即时提交（Szilagyi-Sandor-Matyas，#9144 落地）
`engine/include/strata/core/host_graph_launch.hpp` +13/-3。新增 `launch_and_submit()`：
`cudaGraphLaunch` 后立刻 `cudaStreamQuery`（仅 `_WIN32 && STRATA_USE_HIP`），两个 launch helper 都改。
**RX 9070 XT / Qwen4-35B-A3B / MTP --spec 3 / 102400 ctx / int8 KV，median ms/decode round：13.7→11.4、19.2→17.2，即 9–17% 每轮更快**（输出 exact-mode 逐位同）。
根因：Windows HIP 把已 launch 的 graph 尾端扣住，直到有 query/sync；helper 线程还在 launch 时 verify.cpp 的 query 提前返回 → host 供层要等 2 ms。
**判决：改搬（高价值）。** 机制是 Windows HIP graph-launch 通用坑，与我们 7900XTX over USB4 + MTP verify 路径同形；
但我们的 host_graph_launch 是 Brilliance 自有代码，要按我们结构插一个 query。**半天可验**：在 verify launch 后加一次 stream query，跑 8K/800tok 三步验证 + ms/round 对比。
出处：https://github.com/Niko1221/Strata/pull/11268 · #9144

### B. PR #11277 — glimmer(hip) WMMA split-KV decode/verify（petzlux，GQA16）
`engine/src/glimmer/hip/glimmer_hip_flash_attn.cuh` +409。新增 `k_hip_flash_split_gqa16_wmma`：
Wave32 FP16 WMMA split-KV，T=2..16 verify/decode，head_dim=128，grid=((T+3)/4, n_kv, splits)，block 128（4 wave = 4 query 行 × 16 GQA 头）。
「长上下文（32K–128K）DFlash-2 verify 的 KV 读量 2×于 scalar split attention」。默认 T16 split=32，KV_FMT 0..5 分派。
**判决：改搬（中）。** 是 Glimmer 引擎（n_kv=2/head_dim=128）的 decode/verify attention；我们 Qwen4 的 QSA verify 是另一套 kernel，
但 **split-KV + WMMA + part_m/part_l/part_o reduce** 这套「把 verify 的 KV 读切成多 split 再归约」可直接借到我们 M≤8 的 verify。
注意：他们的 T=2..16 与我们 8 行 verify 同量级，**这条比 f1efdb10（prefill 摊薄）更贴我们**。
出处：https://github.com/Niko1221/Strata/pull/11277 · 伴生 #11276 · ref AlligatorDan/Strata-7900XTX #11069

### C. PR #11276 — glimmer(hip) prefill 128×128 WMMA GEMM + 向量化 KV load（petzlux）
`glimmer_hip_wmma.cuh` 新增 `k_hip_wmma_dense_128x128`（BK=32，4 wave，4×4 WMMA tile/wave = 16 accumulators，
register-prefetch，20 KiB LDS → 2 WG/CU，仅 M%128==0 && N%128==0 分派）；planner `kMaxChunk` 4096→8192、
新增 `prefill_chunk<=4096 → 1664 MiB` scratch、tile 行对齐 64→128。
**判决：不搬（prefill）。** 与我们已判负的 f1efdb10 同类——128 行 tile / 大 chunk 是 prefill 吞吐，我们专家全驻留、
decode M≤8 才是主战场；且这是 Glimmer BF16 dense GEMM，不是我们的 i8a8 trellis MoE。留作 prefill 调档参考。
出处：https://github.com/Niko1221/Strata/pull/11276 · issue #11257

### D. AlligatorDan/Strata-7900XTX（最相关衍生，默认分支 `q4-turbo-gfx1100`）
gfx1100 / RDNA3 Wave32 / 24 GiB / Win11 ROCm 7.2 HIP WDDM，**覆盖三个原生 gfx1100 引擎**：
1. **NemoChonk-Nano-95B-A7B MXFP4**（Phase 13）：512K ctx，4-slot Solo-MTP + 连续批，199.5 tok/s B=4@32K，122.5 greedy Solo-MTP 峰值，3191/3286 tok/s 16K/32K prefill，28.5 s Direct-IO 冷载。
2. **Muse-Glimmer 1.5 30B**（G1–G4）：100% VRAM 驻留 30B dense + batched/stochastic DFlash-2 @ 512K（q4_1 global / q8_0 SWA，direct-on-load IQ3_S repack + D3DKMT guard 零 WDDM spill）；120.6 code / 72.9 prose / 303.1 edit tok/s solo @ T=1.0；**78.6 effective E2E tok/s**（4-subagent 58-turn，60,033 tok，137.4K ctx，99.999% KV reuse，0 错）；Unbound IQ4_XS Solo 512K 84.2/80.9 tok/s（21.9 GiB）；**46.5× zero-rocBLAS HIP GPU Vision V3**（512.5 s→11.0 s 冷，1.14 s 热，0 MiB 常驻权重）。
3. **Qwen4-35B-A3B `q4_lite`**（与我们的模型同！）：100% lossless 6-slot 256K elastic INT8 KV（10,240/10,240 专家 VRAM 驻留，零驱逐，~2.15 GiB 空闲）；layer-major coalesced 多槽 prefill（`STRATA_LM_HIP`、`STRATA_COALESCE_PREFILL=6`）；slim batch slots + in-slot reads；MTP 1207 + step-by-step early stop + coupled Gumbel / suffix-v3；SSD conversation streaming（`WindowsSegmentPoolOs`）；Waves 1–12 / A–D + PR #10777/#10779/#10787/#10584/#10741/#10780/#10776。
- 分支：`q4-turbo-gfx1100`（默认，ahead 81 / behind 127 vs 上游 main）、`pr/glimmer-hip-direct-repack`（+1，SAM suffix drafter / Q4K_GROUP_REPACK 0-ULP / KVQ_TC_SPLIT / BATCH_SYNC_CONSOLIDATE / NVFP4_FAST_DEQ）、`pr/glimmer-hip-vision-wmma`（→PR #11066）、`pr/glimmer-planner-512`（40dc100c，把 512 加进 planner kCandidates，refs #11034，+50 行测试）、`pr/glimmer-hip-gpu-sample`（2a2b9af0，零 D2H 异质批 GPU sampler，`GLIMMER_GPU_SAMPLE`，+64/+128 行）。
- **判决：观察 + 定点借。** 这是与「我们 + 7900XTX + Qwen4-35B-A3B + Strata」最接近的活样本；第 3 块的
  6-slot 256K elastic INT8 KV 全驻留 + layer-major prefill 与我们全驻留路线同形，值得抄它的 **KV 全驻留分槽** 与
  **GPU sampler 零 D2H**（2a2b9af0，glimmer_hip_kernels.cuh +128）。但它是 Strata `q4_lite` 引擎树，不是我们 Brilliance
  libr3d/r4d 树 —— **改搬**，先读它的 GLIMMER_GFX1100_OPTIMIZATION_NOTES.md 再决定。
  出处：https://github.com/AlligatorDan/Strata-7900XTX（README-7900XTX.md，50 KB）

## ③ 衍生项目补充（窗口内/近窗）

- **petzlux/Strata**（12-24 06:01 push）= #11276/#11277 作者，两 PR 均 open/unstable，**无 maintainer scope 批准**。
- **Agwstin/Strata**（12-24 05:14 push）= #11262（SuffixDrafter wide32/64 阈值 14/20→18/22、28/40→36/42，
  RTX 5070 Ti 256K DFlash-2，decode +1.53% 4/4 bit-exact）+ #11258（segmented FP16 KV prefill staging，
  160 MiB tile pool 超 163,840 tok 后不再掉 BM=64）+ #11241（zero-copy GPU embedding gather IQ3_XXS/Q2_K）。
  **#11262 的「wide 验证阈值」机制贴我们 drafter 接受率杠杆**：14–15 token 续写本可塞进 T=16 标准 verify，
  却付了 ~40 ms 的 T=32 代价 → 提阈值省掉。改搬候选（半天）。
- **issue #11257**（Dell T5810 + 7900 XTX）：256K Muse-Glimmer prefill 冷重启；`power1_cap 300→294 W` +
  `SCLK OD 2000 MHz` 后 256K prefill 531.2 tok/s / decode 103.5 tok/s 稳定。**硬件功耗墙故事，非内核**，
  与我们「先查电源计划 2.47×」同源 —— 上游也在撞同一堵墙。
- **issue #11034**：Glimmer auto prefill chunk 在 16GB@ctx131072 掉到 256，prefill 减半 → AlligatorDan
  `pr/glimmer-planner-512` 把 512 加进候选。小档，供 prefill 调参参考。
- **rdna3-moe-tuning（toreanoel）**：Strata-rdna3 树 + 单卡 7900XTX Qwen4-35B-A3B **200+ tok/s** 实测
  （229/214 eng、263/287 code @4K/32K greedy；prompt 5760/6400 tok/s；256K 185/218 tok/s）。
  **与我们 249–260 tok/s @400K 同量级** —— 是「Strata q4_lite 引擎在 7900XTX 上能到哪」的独立旁证。
- **nerdrx/rdna3-fusions**：给 **Radiance（=我们 fork 的上游）** 补 fused HIP 内核关 RDNA3↔RDNA4 gap；
  head GEMV M≤2 胜、fragW2 production bug 已修。窗口外（12-17）但**直接作用于我们的 libr3d 树**，建议单独跟进。

## ④ 建议清单（按「半天内能验证」排序）

| # | 动作 | 出处 | 档 | 半天验证方案 |
|---|---|---|---|---|
| 1 | **verify-graph 即时 query**（Windows HIP launch 后补一次 stream query） | #11268 / #9144 | 改搬·高 | 在我们 host_graph_launch 的 verify launch 后插 query；`rad-kbench gemm_nt_q` 417/417 + 输出哈希 E7E46DAD1DEA982B + 8K/800tok 三步取中位比 ms/round |
| 2 | **SuffixDrafter wide-verify 阈值上调**（省掉 14–15 tok 付的 T=32 代价） | #11262 | 改搬·中 | 我们 drafter 接受率是唯一杠杆 → 查我们 verify 是否有同形「小续写触发大 verify」；A/B 阈值，逐位同哈希 |
| 3 | **WMMA split-KV verify**（KV 读切 split 再归约） | #11277 | 改搬·中 | 借 split-KV + part_m/l/o reduce 到我们 M≤8 verify；probe 量 KV 读带宽变化 |
| 4 | **零 D2H 批 GPU sampler** | AlligatorDan 2a2b9af0 | 改搬·中 | 读 glimmer_hip_kernels.cuh +128；若我们 sampler 有 D2H 热点可移植 |
| 5 | **KV 全驻留分槽 + layer-major prefill 读数** | AlligatorDan q4-turbo-gfx1100 第 3 块 | 改搬·观察 | 与我们 §260 全驻留同路线；先读其 GLIMMER_GFX1100_OPTIMIZATION_NOTES.md 与 6-slot elastic INT8 KV 配置 |
| 6 | **rdna3-fusions 跟进**（作用于我们 libr3d 树） | nerdrx/rdna3-fusions（12-17） | 改搬·观察 | 单独一轮：它直接是 Radiance 的 fused HIP 内核，非 Strata 树 |
| 7 | prefill 128×128 WMMA / chunk 8192 | #11276 | 不搬 | prefill 吞吐档，我们全驻留 decode 主导；留参考 |
| 8 | cennac 双卡副本「队列 7 无增益」 | e9c6ae95 | 不搬 | 双卡思路弱负信号，记下即可 |

**本轮无「直接搬」**：窗口内上游 36 提交无一落在 Qwen4 q4_lite 内核 / KV 量化 / gfx1100 修复；
全部可搬件都是**机制级改搬**，且都集中在 #11268（verify graph）、#11262（wide 阈值）、#11277（split-KV）三条 +
AlligatorDan 衍生样本。最贴我们杠杆（drafter 接受率）的是 **#11262**，最通用的是 **#11268**。

---
*生成：scan-strata2 @ 2026-12-24 07:06 UTC+8。数据源：GitHub API（Niko1221/Strata、nicejunjie/Strata-rdna3、cennac/Strata-rdna3、AlligatorDan/Strata-7900XTX 及 12 个本地克隆的 remote/log）。*