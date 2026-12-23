# Radiance 血统树扫描 #3 — 2026-12-24 07:00（UTC+8）

扫描窗口：2026-12-23T19:00Z（= 昨晚 03:00 UTC+8）之后。
方法：GitHub search API（4 组 query）+ GitHub atom feed（绕 core 限额）+ Codeberg issues API（since=19:00Z，17 条）+ HF `filter=radiance` + README 深读 8 个 + 本地代码核实（libr3d grep）。
基线（昨晚已查，不重报）：adamczhang/Brilliance PR #56 关闭、v2.13.0=fdf733d9、我们 fork main=fcd03d9（§346）、Codeberg #1699/#1698/PR#53/PR#56、nicejunjie HF 九仓、HF radiance library 已知批次。

---

## ① 新发现表（cutoff 后有动作、基线里没有的）

| # | repo / PR | 类型 | 最新动作（UTC） | 一句话 |
|---|---|---|---|---|
| 1 | Codeberg StillDeadcode/radiance **#1702** | PR | 12-23 21:38 | libr4d MXFP4 expert **down projection** decode 专用 kernel：每 lane 持 64 of K、wave 持整行权重、无 LDS 无 barrier、codes 直接进 `v_dot4_f32_fp8_fp8` 免 LUT、≤4 行专家共享一次权重读。K=2048+32-wide act group+decode 才启用。R9700 kernel bench -21~-30%；双卡服务器端到端 -1.8~-6.6% |
| 2 | Codeberg **#1706** | PR | 12-23 23:18 | MLA 4-wave split-K QK WMMA + direct fragT PV：QK 从 wave0 独跑改 4 wave 均分；64-VGPR 转置改无冲突转置载入。gfx1201 实测 1.24-1.70×（MLA 矩阵 1.70×） |
| 3 | Codeberg **#1703** | PR | 12-23 23:17 | libr4d flatten 2D QSA score/prefill GEMM 网格为 1D（gfx12 TTMP7 bug：`blockIdx.y` 高位泄漏）+ `qsa_score` 加 `pg < pages` 守卫。修 #1693（2.13.0 TP4 ≥24k prompt 内存 fault）。perf 无回归 |
| 4 | Codeberg **#1693** | issue | 12-23 23:17 | 2.13.0 在 gfx1201 TP4 上 ≥~24k prompt 触发 `qsa_score_mx_kernel` HSA memory fault（参数打包/ABI 嫌疑）；2.12.1 无此问题 |
| 5 | Codeberg **#1705** | PR | 12-23 23:18 | libgeneric 给 decode conv/router/norm-join/DSA ops 开 r4dchain 链式化 |
| 6 | Codeberg **#1704** | PR | 12-23 晚 | gemma4/libr4d gelu_tanh 融合门控量化器（1.3-4.5×），gemma4 专用 |
| 7 | Codeberg **#1674 / #1669** | PR | 12-23 21:05 / 晚 | libhalo（gfx1151 APU）stride 通道冲突修复：BF16 GEMM 6.67-6.94×、IQ8R SB=256 155-175→205-226 GB/s。机制=16 通道 256B 交织 aliasing |
| 8 | Codeberg **#1707** | PR | 12-23 23:40 | JSON Schema uniqueItems 生成后强制（后处理，知道即可） |
| 9 | Codeberg **#1683** | issue | 12-23 21:14 | DeepSeek L1 Engram graft 实测「little to no benefit」判负记录 |
| 10 | HF **nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink** | 容器 | 12-23 23:01 | dl=1001，唯一 cutoff 后高下载量容器 |
| 11 | HF **rkcth/{Qwen3.8-27B, NemoChonk-Nano-95B, Muse-Glimmer-1.5-30B}-Radiance-Omni** | 容器 | 12-23 20:54-55 | omni 多模态容器三件套（dl=0，新格式试探） |
| 12 | HF **frank8465/Nemochonk-Flash-422B-A24B-u2u3exps-tp2-Radiance** | 容器 | 12-23 20:40 | tp2 分卡容器（u2u3exps 专家布局） |
| 13 | GitHub **jarojarojaro-jaro/enigma-labz** | 调参集 | 12-23 22:44 | Citri 引擎 Qwen4 35B SC117 IQ3_XXS：code 386 / prose 234 tok/s、450K ctx、peak 19.1 GiB——**同卡（单 XTX）同模型最高纪录** |
| 14 | GitHub **pepuscz/strix-halo-llm** | 部署 | 12-23 21:23 | BOSGAME M5 + 双 7900 XTX OCuLink，DeepSeek-V4.1-Flash 1M ctx + GLM-5.3-Flash，Ansible 配方 |
| 15 | GitHub **kth8106-droid/radiance-lora-sidecar** | 工具 | 12-23 14:06（cutoff 前 5h，新内容） | GGUF output.weight LoRA（如 Qwen4 multilingual-fix）→ RAD2 weight-sidecar 合并工具 |

GitHub search 四组 query 全扫：`radiance gfx1100`（7 repo，cutoff 后仅我们自己的 fork 有 push）、`Brilliance inference`（仅 adamczhang/Brilliance，pushed 12-22 = cutoff 前）、`qwen4 radiance`（10 repo，最新 kth8106 14:06）、`7900 xtx llm`（10 repo，cutoff 后 enigma-labz / strix-halo-llm / faf-net×2 / marbink）。**GitHub 侧无新引擎级 repo；新动作集中在 Codeberg PR 区与 HF 容器。**

---

## ② 深读（4 个）

### A. Codeberg #1702 — MXFP4 expert down projection（Hero422，open）
- **机制**：decode/verify 步（routed rows ≤ experts 数）且 K=2048、32-wide act group 时，`moe_gemm_mxfp4a8` 换专用 kernel：每 lane 拥有 64 of K → 一个 wave 持整条权重行；内循环无 LDS 无 barrier；E2M1 codes 移位后直接进 `v_dot4_f32_fp8_fp8`（免查表，2^6 折进 group exponent）；最多 4 行专家共享一次权重读；切分按「每 wave 同成本」而非同列数。
- **实测卡**：R9700 单卡（gfx1201）。kernel bench（N768 K2048 512experts top10）：1 tok -28%、4/8 -21%、16/28 -26%、51 -30%。服务器（Nemochonk Nano 95B 双 R9700，等接受率）：1 stream -1.8%、4 -4.7%、8 -6.6%。非 bit-identical（227/3.15M 输出差 1 bf16 step，KLD 实际相同）。rad-kbench 40/40 过但「无记录用例触达新 kernel」。
- **可搬性（本地代码核实）**：我们容器是 **IQR u4 trellis 非 MXFP4** → 该 kernel 不直接适用。但 libr3d 已有 MXFP4 全路径（`r3d_moe_gemm_mxfp4a8.hip` + `r3d_gemm_mxfp4a8.hip`，r3d_rows.cpp:3585/3763/5001），机制是 E2M1→E4M3 v_perm 查表后**走 f16 wave-matrix**——gfx1100 无 FP4 WMMA 指令（three-direction-verdict:35 已记「硬伤」）。**真正可对照的是切分思想**：「lane 持整 K 段、wave 持整行、免 LDS 免 barrier、多行共享权重读」——我们的 dot_run 位解码路径已有部分同构（§287 mad dot 非指令墙、延迟/gather 受限）。判读：**半可搬，先记账不动手**；若未来换 MXFP4 容器（如 Nemochonk 系）再评估。
- **最小验证**：零成本——读 #1702 diff 对照 `libr3d/r3d_moe_gemm_mxfp4a8.hip` 的 run-walk 结构，确认我们 dot 路是否已有多行共享权重读。

### B. Codeberg #1706 — MLA 4-wave split-K + fragT PV（bradAGI，open）
- **机制**：`attend_matrix`/`attend_paged_tile` 原 QK WMMA 只跑 wave0（32-36 个 WMMA 里 3 个 wave 全闲置）→ K=512(+64 rotary) 均分 4 wave 进 `qk_part[4][32*8]` wave0 reduce；score[16*17] padding 避 bank conflict + wave-local fence；64-VGPR in-place keys 转置（2 barriers/16-token chunk）→ `fragT(keys, 520/584)` 无冲突转置载入；glm `codes8()` 查表改 `XOR 0x80808080` + `perm 0x07060302`（bit-exact）。
- **实测卡**：R9700 gfx1201。mla_attn_matrix_bf16：M=33 ctx=2048 H=64 **1.70×**（1085.80→638.42 µs）；M=64 hist=8192 1.65×；paged_tile 1.54-1.55×；glm_mla_attn_i8kv 1.24-1.47×。验证 7,046,631/7,046,631（worst rel err 0.00229 = baseline）。
- **可搬性**：我们 Qwen4-35B-A3B 是 **GDN conv + QSA score 混合架构，非纯 MLA** → attn 矩阵 kernel 不同构。对应物是 #1703（QSA 网格 flatten，qsa_score 仅占 decode 3.8% → 上界小）。「4 wave 分活 + 免转置」思想对我们 hc_write_read 12.3%（3 launch、normdec 内嵌 write）或可参照，但那是 WMMA 转置问题，我们路径不同。判读：**知道即可**；若 qsa 链融合探针（verdict 报告候选③）启动时可回读 #1706 的分活模式。
- **最小验证**：零成本，读 diff 即可。

### C. Codeberg #1703 + #1693 — QSA 网格 flatten + TP4 内存 fault（bradAGI/kjuai）
- **机制**：gfx12 TTMP7 上 LLVM 在 `blockIdx.z` 未用时省略 16-bit mask，2D 网格的 `blockIdx.y` 高位泄漏 → 5 个 libr4d kernel（qsa_score_bf16/h16、gemm_fp8a8、gemm_8a8_prefill、gemm_iqr tiled）flatten 成 1D；另给 `qsa_score_mx_body`/`qsa_score_kernel` 补 `pg >= 0 && pg < pages` 守卫（修 #1693：2.13.0 gfx1201 TP4 ≥~24k prompt 在 `qsa_score_mx_kernel<4, r4dchain>` 上 HSA_STATUS_ERROR_MEMORY_FAULT，参数 +56..+96 非法指针，疑似参数打包/ABI 不匹配；2.12.1/2.11.0 无此问题）。
- **实测卡**：R9700 gfx1201。rad-kbench 278/278、QSA vs f64 oracle rel_l2 4.074e-08、perf 无回归（6.16→6.13 µs）。
- **可搬性**：TTMP7 bug 是 gfx12 专属，我们 gfx1100 无此泄漏；但**「2D 网格 + pages 守卫」是我们 qsa_score 的现成对照**——我们 400K 全驻留后 qsa_score 占 3.8%、prefill QSA §341 已判线程核慢（判据 ≥1.5× 无一达到）。判读：**知道即可**；价值在「上游也在动 QSA」这个信号——QSA 不是被放弃的路径。
- **最小验证**：零成本。

### D. Codeberg #1674/#1669 — libhalo stride 通道冲突（testeddoughnut，open）
- **机制**：Strix Halo gfx1151 是 16 通道 × 256B 交织（4 KiB 周期）；权重行 stride `2K` 是 2K/4KiB 倍数时（K%1024==0）lockstep K 行走 across rows/workgroups 全 alias 到 1-2 通道，带宽塌到 23-54 GB/s。修：`cfg_for` 选 SK=16/8 split + XOR-swizzled LDS staging（128B/row 合并），bit-identical 保持（上升 K WMMA + 上升 slice reduce 顺序不变）；`HALO_NO_BF16_STRIDE_SPLIT` 宏让离散 RDNA3 libr3d 完全不变。IQ8R 同族：SB=256 时 rot 步进 4096B alias → XOR half index，100% bit-exact，155-175→205-226 GB/s。
- **实测卡**：gfx1151（Strix Halo APU）。BF16 GEMM 12288×2048 m64：M=34 **6.67×**（1829→274 µs）、M=64 6.94×；tiled M=126 4.05×。Breeze-TTS-2 TTFA -97.9~-172 ms。
- **可搬性**：gfx1100 独显无 16 通道交织（GDDR6 直连）→ **数值不搬**。但两个概念值得记：①「stride 是交织周期的倍数 → 通道 aliasing」这个失效模式在独显 L2/内存分区上是否也有类似物（我们的 gemm_nt_q 435 GB/s one-lane-row 访问模式已做过合并到 827 GB/s，是同一问题的独显版）；②「split-K + XOR swizzle 保 bit-identical」的模板可直接抄进任何 tile kernel。判读：**知道即可**，除非做 C6 M-band 调参时回读。
- **最小验证**：零成本。

---

## ③ 确认无新动作的血统树（cutoff 后静默）

| 血统 | 最新动作 | 状态 |
|---|---|---|
| adamczhang/Brilliance（GitHub） | pushed 12-22T10:25Z | cutoff 前；open_issues=3（#56 ktq 已关闭是基线）；Codeberg 侧 adamczhang org 无 Brilliance repo（API 404） |
| adamczhang/Brilliance-gfx1100 | 不存在 | GitHub 404 |
| zhuchiheng/Brilliance-gfx1100（我们 fork） | pushed 12-23T20:28Z | **全是我们自己的 commit**（§346 drafter A/B、§345 追记、§344 correction、PR#52 fixes、fragW2 fix）；无外部新 fork 可见（forks API 限额耗尽，HTML fork 页解析失败——记「查不到」） |
| a935027590/radiance-wsl-rdna3 | pushed 12-16 | 自述「大概率不再更新，原生 Windows 已由 Brilliance PR #32 实现」 |
| Cheshire-Nya/Radiance-rdna3 | pushed 12-15 | 静默 |
| gemmt/radiance-fork-RDNA3、nerdrx/rdna3-fusions、syhu-cell/radiance、elestril/radiance | 12-09 ~ 12-18 | 全静默 |
| Terrydaktal/qwen4-r9700 | pushed 12-18 | 静默（R9700 补丁仓，无新内容） |
| Rilore/apu-field-notes | pushed 12-15 | 静默（gfx1152 APU 参考系：IQ3R-V4-DFlash2 ~38 tok/s @空 ctx、262k ctx int8 KV 零溢出） |
| pedrohrqe/qwen4-local-rx9060xt | pushed 12-22 | cutoff 前（RX 9060 XT 16GB RDNA4 ~145 tok/s @256K） |
| Marcinp2000/ludicrous-new-engine | pushed 12-22 | cutoff 前（Rust 引擎，双 7900 XTX，「no new kernels, no new layout, no new quant」） |
| Niko1221/Strata（上游） | pushed 12-23T19:05Z | **恰在 cutoff 边缘**：最后一批 commit 是 0.2.41/engine 0.1.93 发版 + glimmer/nemochonk metal 对齐 + GDP halo buffer sizing fix（11264→16896）+ Windows /DELAYLOAD。无 cutoff 后新 commit（atom feed 最新 19:05:27Z） |
| nicejunjie/Strata-rdna3 | atom 最新 12-23T06:21Z | cutoff 前（README 改写 + PR#54-56 merge）；repo desc「Private Strata customizations for 9950x3d2+dual 7900xtx」= 双卡私有定制 |
| HF 已知批次（spizzerp/MichaelAnthony/off-engineering/Morrowmake/Maximilian228/rkcth 旧/jasyuiop/Martin1255/CyprienDubois/Numaro/agentionai） | — | 基线内，无 cutoff 后新上传（rkcth 是新增 Omni 三件套，见①） |

---

## ④ 建议清单（按「半天内能验证」排序）

1. **【零成本·半天的 1/10】读 #1702 diff 对照我们 dot_run 路径**：确认「lane 持整 K 段、多行专家共享权重读」我们是否已有。若有 → #1702 纯记账；若无 → 它是「moe_gemm_q 24% 闭死」结论后第一个新切分思想，值得进 C6 M-band 调参的对照表。（出处：Codeberg PR #1702，12-23 21:38）
2. **【零成本】把 #1706 的「4 wave 分活 + 免转置」模式记进 qsa 链融合探针的参照库**：verdict 报告（three-direction-verdict-20261223.md）候选③ qsa 链融合是唯一没逐条判过的 launch 融合候选；#1706 展示了上游怎么处理「单 wave 独跑」的闲置。qsa_score 3.8% 上界小，但探针本身 ≤1 ms 成本。（出处：Codeberg PR #1706 + verdict 报告）
3. **【零成本】#1674/#1669 的「stride-交织周期 aliasing」失效模式进 docs 备忘**：独显虽无 16 通道问题，但「访问步长是内存系统周期的倍数 → 分区 aliasing」是通用失效模式；我们 gemm_nt_q 435→827 GB/s 合并是独显同族解法。记一笔防未来 tile kernel 踩坑。（出处：Codeberg PR #1674/#1669）
4. **【半天】enigma-labz 的 Citri 386 tok/s 同卡纪录做一次复核跑**：Citri（kazuho/citri，GGUF/IQ3_XXS 路线）在单 XTX 上 code 386 / prose 234 tok/s、450K ctx、19.1 GiB peak——比我们 260 tok/s 高 48%，但是**另一条引擎路线**（非 .rad 容器、非 HIP）。若 lead 想要「同卡天花板」参照，值得用 Citri 跑一次我们的 400K 钉死语料对照（§264 语料切片纪律）。（出处：jarojarojaro-jaro/enigma-labz README，12-22 测 / 12-23 22:44 push）
5. **【半天】kth8106/radiance-lora-sidecar 试用**：GGUF output.weight LoRA → RAD2 weight-sidecar 合并工具。若我们要给 Qwen4 加 multilingual-fix LoRA（jasyuiop 容器已有现成权重），这是官方路径外的合并工具。dl=0 无验证，先跑通再说。（出处：GitHub kth8106-droid/radiance-lora-sidecar，12-23 14:06）
6. **【记账】C8 接受率仍是唯一结构性杠杆**：本次扫描所有新 PR（#1702-1707）全是 kernel/格式/平台修复，**没有任何一个动 drafter 或接受率**——与昨晚归口报告结论（「kernel 层采完了，剩 C8」）互证。上游 65 个 open PR 里 drafter 相关只有基线的 #1699（dual dflash2|mtp，env RADIANCE_ML5_BOTH_DRAFTERS=1）。（出处：Codeberg issues since=19:00Z 全 17 条 + verdict 报告）

---

## 附：基础设施记录（下次扫描复用）

- GitHub core API 60/h 限额反复耗尽；**atom feed（`/commits/main.atom`、`/issues.atom`）+ HTML 页 + raw.githubusercontent.com 不走 core 限额**，是限额耗尽时的主绕法。search API 独立 10/min 可用。
- Codeberg commits API 连续 504（limit=15/40 皆然）→ 用 **issues API（`since` 参数可用）** + issue/PR body 推断动作。
- HF `library_name=radiance` 过滤失效（返回全站）；**`filter=radiance` 才正确**。
- raw.githubusercontent.com 偶发空响应（Strata README 两次失败）→ HTML 页 + regex 抽 `<article>` 兜底。
- 本扫描所有原始 JSON 在 `E:\software\_brilliance_probe\tmp-scan3\`（s1-s4.json、sd_issues.json、sd_pr*.json、hf_lib.json、strata-*.json、各 README md）。