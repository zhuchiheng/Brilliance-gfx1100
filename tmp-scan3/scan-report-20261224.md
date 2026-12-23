# 第三轮 GitHub 扫荡报告 — 2026-12-24 07:45（UTC+8）

> 用户指令（m36296）：「一晚上过去了，再去扫荡 github 看看，这次主要看 radiance、strata rdna3 和 brilliance 上游及衍生项目」。
> 窗口：基线 = 昨晚 03:00（UTC+8）= `2026-12-23T19:00:00Z` 之后。三轴各一路子代理 + 主代理直查上游。
> 对照物：Qwen4-35B-A3B IQ4R-V4 + DFlash2，256 专家选 8，hidden 2048，全驻留，RX 7900 XTX 24 GB（gfx1100），drafter 接受率是唯一剩余杠杆。
> 三份子报告：[lineage.md](</E:/software/_brilliance_probe/tmp-scan3/lineage.md>)（radiance 血统树）、[strata.md](</E:/software/_brilliance_probe/tmp-scan3/strata.md>)（Strata 家族）、[upstream.md](</E:/software/_brilliance_probe/tmp-scan3/upstream.md>)（Brilliance 上游 + fork 分歧）。

---

## 总判决（一句话）

**三条轴全部指向同一结论：kernel 层采完了，剩接受率（C8）。** 本轮所有新动作——Codeberg #1702-1707、Strata v0.2.41 发布窗、Brilliance 12-18-r2/12-20/12-22 三 release——**无一处动 drafter 或接受率**；且 Brilliance 上游的 Qwen4 改动**我们早已合并**（Radiance 2.12.0 = upstream 934612a6，merge 677fc38，12-23 10:01）。唯一真正贴我们杠杆的新候选在 Strata 侧（#11262 wide 阈值、#11268 verify-graph query），全是机制级改搬。

---

## 轴一：Brilliance 上游（adamczhang/Brilliance）+ 我们 fork

### 上游自我们基线后的动作
- 自 fork 基线 `f7844c1`（12-17）后连发三 release，各 ~300 文件：
  - `39bbdcf9`（2026.12.18-r2）：DeepSeek 1214、NemoChonk Nano、ChatY2K、9060/7900 GPU。新增 nemochonk / mistrallarge5 / pearcenator / relicy2k / looper 五个 arch/plugin。
  - `0b507148`（2026.12.20）：arch/common 大改（rad_block_moe_q.h +293、rad_linear.h +100、rad_row_reservoir.h +217 新）；qwen4exp_fp8.cpp +48；libr3d r3dh_attn_rel.hip +2098 新、r3d_inkling.hip +931；gguf-on-radiance 插件。
  - `934612a6`（2026.12.22）：rad_block_dflash2.h +192/-50、rad_block_moe_q.h +200、rad_block_attn_gated_q.h +162；新 `configs/qwen4_35b_a3b_tp1_r9700{,_i8kv}.yaml` + `tp2_2x_r9700.yaml`；新 `data/recipes/qwen4-35b-a3b-swift-iqr-v4.recipe`；libcdna 新库；core/sched/scheduler.cpp +247、core/runtime/cputail.cpp +456。
  - `a5154a25`（12-22T10:25Z）：README 链接 Roberto Franchetti 的卡（唯一上游 head）。
- 上游 head = `a5154a25`（pushed 12-22T10:25:32Z），cutoff 后**零新提交**。

### 关键事实：上游 Qwen4 改动我们早已合并
- `git merge-base --is-ancestor 934612a6 HEAD` = **0**（已含）。merge commit `677fc38`「merge: Radiance 2.12.0 (Brilliance v2026.12.22, upstream 934612a) into gfx1100 fork」，12-23 10:01。
- 我们 fork 唯一缺的上游 commit = `a5154a25`（README 链接，trivial）。
- Qwen4 相关改动逐项核对（全已在 fork）：
  - **12-20 `mtp-draft-head-q2` enum（auto/on/off）**：qwen4exp_fp8.cpp:2039 已有。§345 已判「移植收益为零」（auto ≡ on，单卡 tp:1 + 有 2-bit head）。
  - **12-22 `rad_block_mtp_hc.h` ngroup 1→hc**（issue #1469）：flat norm 降 MTP 接受率——qwen3.8-next-flash-iqr-v4 上 63.6%→55.2%（overall）、61.1%→38.1%（JSON）、decode -21..27%（2.11.0）。**我们 fork 的 rad_block_mtp_hc.h:209 已是 `ngroup = hc.hc`**（已合并）。这条是上游本轮唯一的「接受率」修复，但修在 MTP-HC 路径——我们走 DFlash2（blk.40/mtp.* 已被 DFlash2 替换出声明），MtpHcBlock 不在我们容器里，故**不直接适用**；DFlash2 是否有同形 flat-norm 退化是 open question（见建议③）。
  - **12-22 `rad_block_dflash2.h` +192**：mixed sliding/full KV（`full_mask`/`no_rope_mask`/`kv_full`/`op_attn_full`）、i8h/Trellis FC shard（TP world>1）、uneven FFN slice（`ff_lo/ff_hi`）、**dlog dtype 修**（`dw.dlog = df->w_thead ? RAD_F32 : dg.act_dtype`）、层数校验、`no_rope_layers` 解析。dlog dtype 修我们独立已有（66d77f6，§331）——上下游 converged。mixed-KV/i8h-shard 面向「有 sliding+full 层混合的 drafter」与 TP，我们的 DFlash2 是定死 7 行 block head、单卡，**不直接适用**。
  - **12-22 新 qwen4 配置 + recipe**：`qwen4_35b_a3b_tp1_r9700_i8kv.yaml`（kv-cache-dtype i8、max-model-len 73728、max-num-seqs 8「up to 725+ tok/s agg」、draft-depth adaptive、draft-depth-stop 0.55、prefill-span 4）；`qwen4-35b-a3b-swift-iqr-v4.recipe` **确认我们生产格式**：experts `gptq codes=u4 tcq_code=mad`（u4-mad trellis）、attn_qg `codes=u5`、k/v/output `codes=i8`、MTP head `codes=u3`、draft head `codes=u2 zero=u8`、10 个 measured protected experts cast bf16。

### fork vs 上游 libr3d 分歧（scan-upstream2 实测）
- `git diff --stat 934612a6..HEAD -- libr3d/` = **20 文件 / +1927 / -120，全部是我们**；反向 `HEAD..934612a6 -- libr3d/` = **0**。fork 的 libr3d = 上游 + 我们的 gfx1100 工作，**零上游独有、零丢失**。
- 分歧清单（全 = 我们的 perf 工作）：`r3d_gemm_i8a8.hip +328`（SB=256 chunk barrier fix，§337）、`r3d_qsa_work_bkey_tail_bf16.hip +393`（bkey_tail，§317）、`r3dh_hsimd{.cpp,.h,_kernels.cpp} +979`（hsimd 三件套，§323/§327）、`r3dh_moe_gemm_q.hip +26`（mx1h+reduce，§327）、`r3dh_gemm_i8a8.hip +47`、`r3d_rows.cpp +80`、`r3d_shapes.cpp +34`、`r3d_attn_prefill_h256.hip +34`、`r3dh_attn_window.hip -6`、`r3d_kv_i4r.h +21`、`r3dh_gemm_w2a8_nt.hip +20`、`r3dh_par.h +28`、`r3d_plugin.h +8`、`r3dh_attn_args.h +8`、`r3dh_iqr_layout.cpp +10`、`r3d_selftest.cpp +7`、`r3dh_moe_gemm_iqr.hip +1`。
- 上游独有文件（我们没拿）= 0；上游独有 libr3d 改动（排除我们已 cherry-pick 的 PR#52/#53）= 0。
- 双仓关系判决：**Brilliance-gfx1100 = adamczhang/Brilliance + 541 个 gfx1100 定制 commit**；上游是源，我们是下游 + perf 层；**无分叉风险，无需 rebase**（下次上游发版直接 merge 即可，libr3d 冲突面 = 我们那 20 个文件）。

### 轴一判决
**上游轴无新可搬件。** Qwen4 路径我们已 current（Radiance 2.12.0）。其余 300 文件/release 是别的模型（NemoChonk / Mistrallarge5 / ERNIE / Muse-Glimmer / MiniCPM / DS41）+ TP/多卡 + 新 arch，与我们 gfx1100 单卡 DFlash2 正交。唯一值得记账的是 **ngroup 接受率修复**（#1469）——但它在 MTP-HC 路径，需核实 DFlash2 是否同形（建议③）。

---

## 轴二：radiance 血统树（Codeberg + GitHub fork 群 + HF 容器）

### Codeberg（StillDeadcode/radiance）cutoff 后 17 条，全 kernel/格式/平台修复，**零个动 drafter/接受率**
- **#1702（Hero422，open）**：libr4d MXFP4 expert **down projection** decode 专用 kernel——每 lane 持 64 of K、wave 持整行权重、无 LDS 无 barrier、codes 直接进 `v_dot4_f32_fp8_fp8` 免 LUT、≤4 行专家共享一次权重读。R9700 实测 kernel -21~-30%、双卡服务器端到端 -1.8~-6.6%。**我们容器是 IQR u4 非 MXFP4 → 不直接适用**；但「lane 持整 K 段、多行共享权重读」的切分思想是 moe_gemm_q 24% 闭死后第一个新杠杆，**半可搬，记账**（对照我们 dot_run 路径是否已有）。
- **#1706（bradAGI，open）**：MLA 4-wave split-K QK WMMA + direct fragT PV（QK 从 wave0 独跑改 4 wave 均分），gfx1201 1.24-1.70×。我们 GDN conv + QSA 非纯 MLA → 知道即可；「单 wave 独跑改分活」模式可进 qsa 链融合探针参照库。
- **#1703 + #1693**：libr4d flatten 2D QSA score/prefill GEMM 网格为 1D（gfx12 TTMP7 `blockIdx.y` 高位泄漏）+ `qsa_score` 加 `pg < pages` 守卫，修 TP4 ≥24k prompt 内存 fault。**信号：上游也在动 QSA，不是被放弃的路径。**
- **#1674 / #1669**：libhalo（gfx1151 Strix Halo APU）stride-交织周期 aliasing 修复（BF16 GEMM 6.67-6.94×、IQ8R 155→226 GB/s）。独显无数值搬运价值；「stride 是内存系统周期倍数 → 分区 aliasing」失效模式记账（我们 gemm_nt_q 435→827 GB/s 合并是独显同族解法）。
- #1705（libgeneric decode ops r4dchain 链式化）、#1704（gemma4 gelu_tanh 融合门控量化）、#1707（JSON Schema uniqueItems）、#1683（DeepSeek L1 Engram graft 判负记录）。

### GitHub fork 群（cutoff 后）
- **jarojarojaro-jaro/enigma-labz**：Citri 引擎（kazuho/citri，GGUF/IQ3_XXS 路线）Qwen4-35B-A3B SC117 IQ3_XXS：**code 386 / prose 234 tok/s、450K ctx、peak 19.1 GiB**——**同卡（单 XTX）同模型最高纪录，比我们 260 高 48%**，但非 .rad 容器、非 HIP 路线。若要「同卡天花板」参照，值得用钉死语料复核一次（建议④）。
- pepuszcz/strix-halo-llm：BOSGAME M5 + 双 7900 XTX OCuLink，DeepSeek-V4.1-Flash 1M ctx + GLM-5.3-Flash，Ansible 配方。
- kth8106-droid/radiance-lora-sidecar：GGUF output.weight LoRA（如 Qwen4 multilingual-fix）→ RAD2 weight-sidecar 合并工具（dl=0 无验证）。

### HF 容器（cutoff 后）
- nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink（dl=1001，唯一高下载量）；rkcth/{Qwen3.8-27B, NemoChonk-Nano-95B, Muse-Glimmer-1.5-30B}-Radiance-Omni 三件套（omni 多模态新格式试探）；frank8465/Nemochonk-Flash-422B-A24B-u2u3exps-tp2-Radiance（tp2 分卡）。全权重上传，无新格式。

### 确认静默的血统树
adamczhang/Brilliance（12-22）、我们 fork（只自己 §346 push）、wsl-rdna3/Cheshire/gemmt/nerdrx/syhu/elestril/Terry/Rilore/pedro/Marcinp2000、Strata 上游（19:05:27Z 恰在边缘）、nicejunjie Strata-rdna3（06:21Z）。GitHub 侧**无新引擎级 repo**；新动作集中在 Codeberg PR 区与 HF 容器。

### 轴二判决
**零接受率动作。** #1702 切分思想记账（moe_gemm_q 闭死后第一个新杠杆，但我们 IQR u4 非 MXFP4）。enigma-labz Citri 386 tok/s = 同卡天花板参照（非 .rad 路线）。

---

## 轴三：Strata rdna3 家族

### 上游 Niko1221/Strata
- 36 提交全落 19:04-19:05Z = 一次 **v0.2.41 / engine 0.1.93 发布窗**（`1f5c5637` bump）。**窗口内无新 Qwen4 q4_lite 内核、无新 KV 量化档、无 gfx1100 专属修复**；Qwen4 相关只有 a6a17df0（SYCL BMG）与 bcaf19b1（ncx CPU 专家 PCIe 标定，+38% decode on fast-CPU RDNA3）。
- 其余：glimmer vision/metal/sycl/dsv41/web/TUI/打包、nemochonk GDP halo buffer sizing（11264→16896）、Windows /DELAYLOAD。

### Strata-rdna3 衍生
- **nicejunjie/Strata-rdna3**：窗口后 0 新提交（main a6c75bcb）；PR#54/55/56 单卡调度 + STRATA_INTERACTIVE_CHUNK 都在基线前。repo desc「Private Strata customizations for 9950x3d2+dual 7900xtx」= 双卡私有定制。
- **cennac/Strata-rdna3**：窗口后 3 条纯文档/基准；双卡副本「队列 7 无增益」= 我们双卡思路的弱负信号。
- **AlligatorDan/Strata-7900XTX**（默认分支 `q4-turbo-gfx1100`，ahead 81/behind 127）：**与「我们 + 7900XTX + Qwen4-35B-A3B + Strata」最接近的活样本**。第 3 块 q4_lite = 6-slot 256K elastic INT8 KV 全驻留零驱逐（10240/10240 专家 VRAM 驻留，~2.15 GiB 空闲）+ layer-major coalesced 多槽 prefill，与我们 §260 全驻留路线同形；另有零 D2H 批 GPU sampler（2a2b9af0）。**改搬·观察**，先读其 GLIMMER_GFX1100_OPTIMIZATION_NOTES.md。
- petzlux/Strata（#11276/77 作者，open/unstable 无 scope 批准）、Agwstin/Strata（#11262/11258/11241）。
- issue #11257（Dell T5810 + 7900 XTX）：294W 功耗墙 + SCLK OD 2000 MHz 后 256K prefill 531 / decode 103 tok/s 稳定——**与我们「先查电源计划 2.47×」同源，上游也在撞同一堵墙**。
- rdna3-moe-tuning（toreanoel）：Strata-rdna3 树 + 单卡 7900XTX Qwen4-35B-A3B **200+ tok/s**（229/214 eng、263/287 code @4K/32K greedy；256K 185/218）——**与我们 249-260 同量级 = 独立旁证**。
- nerdrx/rdna3-fusions：直接给 Radiance（=我们 fork 上游）补 fused HIP 内核关 RDNA3↔RDNA4 gap；head GEMV M≤2 胜、fragW2 production bug 已修。窗口外（12-17）但直接作用于我们 libr3d 树。

### 候选（全改搬，无直接搬；按「半天内能验证」排序）
| # | 动作 | 出处 | 档 | 半天验证 |
|---|---|---|---|---|
| 1 | **verify-graph 即时 query**（Windows HIP launch 后补一次 cudaStreamQuery） | Strata #11268 / #9144 | 改搬·高（最通用） | 我们 host_graph_launch 的 verify launch 后插 query；kbench 417/417 + det-check + 8K/800tok 三步取中位比 ms/round。RX 9070XT/Qwen4 MTP 实测每轮 +9-17%、逐位同 |
| 2 | **SuffixDrafter wide-verify 阈值上调**（14/20→18/22，省掉 14-15 tok 续写付的 T=32 代价） | Strata #11262 | 改搬·中（**最贴我们 drafter 接受率杠杆**） | 查我们 verify 是否有同形「小续写触发大 verify」；A/B 阈值，逐位同哈希。RTX 5070Ti 256K DFlash-2 decode +1.53% 4/4 bit-exact |
| 3 | **WMMA split-KV verify**（KV 读切 split 再归约，T=2..16） | Strata #11277 | 改搬·中 | 借 split-KV + part_m/l/o reduce 到我们 M≤8 verify；probe 量 KV 读带宽。比 f1efdb10（prefill 摊薄）更贴我们 |
| 4 | 零 D2H 批 GPU sampler | AlligatorDan 2a2b9af0 | 改搬·中 | 读 glimmer_hip_kernels.cuh +128；若我们 sampler 有 D2H 热点可移植 |
| 5 | KV 全驻留分槽 + layer-major prefill 读数 | AlligatorDan q4-turbo-gfx1100 | 改搬·观察 | 与我们 §260 同路线；先读其 NOTES |
| 6 | rdna3-fusions 跟进（作用于我们 libr3d 树） | nerdrx/rdna3-fusions | 改搬·观察 | 单独一轮 |
| — | prefill 128×128 WMMA / chunk 8192 | Strata #11276 | **不搬** | 全驻留 decode 主导，prefill 吞吐档 |

### 轴三判决
**本轮无直接搬。** 可搬件全是机制级改搬，集中在 #11268（verify graph，最通用）、#11262（wide 阈值，最贴杠杆）、#11277（split-KV）三条 + AlligatorDan 衍生样本。

---

## 归口判决与建议

1. **上游 Brilliance 轴：无新可搬件**——Qwen4 路径我们已 current（Radiance 2.12.0 = 934612a6，12-23 已 merge）。fork libr3d = 上游 + 我们 20 文件 perf 工作，零丢失、零分叉风险。
2. **radiance 血统轴：零接受率动作**；#1702 切分思想记账（moe_gemm_q 24% 闭死后第一个新杠杆，但我们 IQR u4 非 MXFP4，半可搬）。
3. **Strata 轴：三个机制级改搬候选**——最贴杠杆 = #11262（wide 阈值→接受率），最通用 = #11268（verify-graph query），次贴 = #11277（split-KV verify）。
4. **同卡天花板参照**：enigma-labz Citri 386 tok/s（非 .rad 路线，比我们高 48%）。
5. **C8 接受率仍是唯一结构性杠杆**（三轴互证：本轮所有新 PR/commit 无一动 drafter）。

### 建议（半天内能验证，按价值排序）
- **① #11268 verify-graph query 移植**（最通用）：我们 host_graph_launch 的 verify launch 后插一次 stream query。Windows HIP 把已 launch 的 graph 尾端扣住直到有 query/sync——与我们 7900XTX over USB4 + MTP verify 路径同形。半天。
- **② #11262 wide-verify 阈值 A/B**（最贴杠杆）：查我们 verify 是否有「14-15 tok 小续写触发 T=32 大 verify」的同形坑；A/B 阈值，逐位同哈希。半天。
- **③ ngroup/DFlash2 核实**（零成本→半天）：上游 #1469 修了 MTP-HC 的 flat-norm 接受率退化（+8pp）。我们走 DFlash2 不走 MTP-HC，但**值得核实 DFlash2 的 pre-fc/wide-stream norm 是否也有同形 flat-norm 退化**——若有，这是我们唯一杠杆（接受率）上的现成 +8pp。读 rad_block_dflash2.h 的 norm 路径即可判。
- **④ #1702 diff 对照我们 dot_run**（零成本记账）：确认「lane 持整 K 段、多行专家共享权重读」我们 dot 路是否已有。
- **⑤ enigma-labz Citri 386 复核**（半天，可选）：用钉死语料（§264 纪律）跑一次同卡天花板对照。

---

## 附：基础设施记录（下次扫描复用）
- `raw.githubusercontent.com` 经本机 curl/urllib 反复 WinError 10054 / exit 35 → 走 `api /readme`（base64）或 `$env:HTTPS_PROXY=http://127.0.0.1:7890` + `C:\Windows\System32\curl.exe --ssl-no-revoke`。
- GitHub core API 60/h 限额反复耗尽 → atom feed（`/commits/main.atom`、`/issues.atom`）+ HTML 页 + raw 不走 core 限额；search API 独立 10/min。
- Codeberg commits API 连续 504 → 用 issues API（`since` 参数可用）+ issue/PR body 推断动作。
- HF `library_name=radiance` 过滤失效（返回全站）→ `filter=radiance` 才正确。
- 本扫描所有原始 JSON / patch / 报告在 `E:\software\_brilliance_probe\tmp-scan3\`。

---
*生成：lead @ 2026-12-24 07:45 UTC+8。三轴子代理：scan-lineage（lineage.md）、scan-strata2（strata.md）、scan-upstream2（upstream.md）+ 主代理直查上游。*
