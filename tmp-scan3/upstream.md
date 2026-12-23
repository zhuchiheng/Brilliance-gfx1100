# Brilliance 上游与 fork 分歧扫描 — 2026-12-24

> 窗口：基线 12-23T19:00Z（= 昨晚 03:00 UTC+8）之后。
> 对照：Qwen4-35B-A3B IQ4R-V4 + DFlash2，256 选 8，hidden 2048，全驻留，RX 7900 XTX 24GB gfx1100（USB4），drafter 接受率是唯一剩余杠杆。
> 主代理已自查上游三 release 的 Qwen4 改动；本子报告补 **fork vs 上游 libr3d 实质分歧** 与 **双仓关系判决**。

## ① 上游 adamczhang/Brilliance 自基线后的新动作

上游 head = `a5154a25`（12-22T10:25Z，README 链接 Roberto Franchetti 的卡）。**cutoff（12-23T19:00Z）之后零新提交** —— 上游整个动作都在基线之前。

自我们 fork 基线 `f7844c1`（2026.12.18，12-17）以来的上游提交（全部已落基线前，列出供归档）：

| sha | 日期 | 内容 |
|---|---|---|
| `a5154a25` | 12-22 | README：链接 Roberto Franchetti 的卡 + 他的测试（唯一缺于 fork 的上游 commit，纯 README） |
| `934612a6` | 12-22 | **Brilliance 2026.12.22**（300 文件）：rad_block_dflash2.h +192/-50、rad_block_moe_q.h +200、rad_block_attn_gated_q.h +162、新 qwen4 r9700 配置 ×3、新 swift-iqr-v4 recipe、libcdna 新库、scheduler.cpp +247、cputail.cpp +456 |
| `0b507148` | 12-20 | **Brilliance 2026.12.20**（300 文件）：rad_block_moe_q.h +293、rad_linear.h +100、rad_row_reservoir.h +217 新、qwen4exp_fp8.cpp +48（mtp-draft-head-q2）、r3dh_attn_rel.hip +2098、r3d_inkling.hip +931、gguf-on-radiance 插件 |
| `39bbdcf9` | 12-18 | **Brilliance 2026.12.18-r2**（300 文件）：DeepSeek 1214 / NemoChonk Nano / ChatY2K / 9060-7900 GPU；nemochonk / mistrallarge5 / pearcenator / relicy2k / looper 五 arch/plugin |

**关键事实：`934612a6`（12-22 release）已是我们 fork 的祖先** —— `git merge-base --is-ancestor 934612a6 HEAD` = 0。fork 在 12-23 10:01 做过 `677fc38 merge: Radiance 2.12.0 (Brilliance v2026.12.22, upstream 934612a) into gfx1100 fork`。所以**上游 12-18-r2 / 12-20 / 12-22 三波 Qwen4 改动我们早已合并**，不是新东西。fork 唯一缺的上游 commit = `a5154a25`（README，trivial）。

### 上游 Qwen4 相关改动（全已在 fork，逐项核对）
- **12-20 `mtp-draft-head-q2` enum（auto/on/off）**：qwen4exp_fp8.cpp:2039 已有。§345 已判「移植收益为零」（auto ≡ on）。
- **12-22 `rad_block_mtp_hc.h` ngroup 1→hc**（issue #1469）：flat norm 降 MTP 接受率（qwen3.8-next-flash 63.6→55.2% overall、61.1→38.1% JSON、decode -21..27%）。**fork 的 rad_block_mtp_hc.h:209 已是 `ngroup = hc.hc`**（已合并）。修在 MTP-HC 路径；我们走 DFlash2（MtpHcBlock 不在容器里），不直接适用。
- **12-22 `rad_block_dflash2.h` +192**：mixed sliding/full KV（full_mask/no_rope_mask/kv_full/op_attn_full）、i8h/Trellis FC shard（TP）、uneven FFN slice、**dlog dtype 修**（`df->w_thead ? RAD_F32 : act_dtype`）、层数校验、no_rope_layers。dlog dtype 修我们独立已有（66d77f6，§331，converged）；mixed-KV/i8h-shard 面向混合 drafter 与 TP，我们单卡定死 7 行 head 不直接适用。
- **12-22 新配置/recipe**：`configs/qwen4_35b_a3b_tp1_r9700{,_i8kv}.yaml`（i8 KV、73728 ctx、max-num-seqs 8「725+ tok/s agg」、draft-depth adaptive、draft-depth-stop 0.55）+ `data/recipes/qwen4-35b-a3b-swift-iqr-v4.recipe`（**确认生产格式**：experts u4-mad trellis、attn_qg u5、k/v/output i8、MTP head u3、draft head u2、10 protected experts bf16）。

## ② fork vs 上游 libr3d 实质分歧（实测）

`git diff --stat 934612a6..HEAD -- libr3d/` = **20 文件 / +1927 / -120，全部是我们**；反向 `HEAD..934612a6 -- libr3d/` = **0 文件**。fork 的 libr3d = 上游 libr3d + 我们的 gfx1100 工作，**零上游独有、零丢失**。

| 文件 | +/- | 我们的改动 |
|---|---|---|
| `r3d_gemm_i8a8.hip` | +328 | SB=256 chunk barrier fix（§337） |
| `r3d_qsa_work_bkey_tail_bf16.hip` | +393 | bkey_tail（§317，新文件） |
| `r3dh_hsimd_kernels.cpp` | +770 | hsimd 三件套（§323/§327） |
| `r3dh_hsimd.cpp` / `.h` | +143 / +66 | hsimd 三件套 |
| `r3d_rows.cpp` | +80 | 行注册（bkey_tail/hsimd/qsa） |
| `r3dh_gemm_i8a8.hip` | +47 | i8a8 host 侧 |
| `r3d_shapes.cpp` | +34 | shape 注册 |
| `r3d_attn_prefill_h256.hip` | +34 | prefill attn |
| `r3dh_par.h` | +28 | 并行参数 |
| `r3dh_moe_gemm_q.hip` | +26 | mx1h+reduce（§327） |
| `r3d_kv_i4r.h` | +21 | i4r KV |
| `r3dh_gemm_w2a8_nt.hip` | +20 | w2a8 |
| `r3d_plugin.h` / `r3dh_attn_args.h` | +8 / +8 | 插件/参数 |
| `r3dh_iqr_layout.cpp` | +10 | iqr layout |
| `r3d_selftest.cpp` | +7 | 自测 |
| `r3dh_attn_window.hip` | -6 | window |
| `r3dh_moe_gemm_iqr.hip` | +1 | iqr |

**判决：无分叉风险。** fork = 上游 + 541 个 gfx1100 定制 commit；libr3d 层面我们是纯增量（+1927/-120），上游没有我们缺的东西。下次上游发版直接 merge，冲突面 = 我们这 20 个文件（都在 libr3d，上游同期若动同文件才冲突）。

## ③ 双仓关系判决

- **上游 = 源**（adamczhang/Brilliance，Radiance 的 Windows fork，Apache 2.0）；**我们 = 下游 + perf 层**（zhuchiheng/Brilliance-gfx1100）。
- 我们 fork 落后上游 **0 个实质 commit**（仅缺 a5154a25 README）。领先上游 **541 个 gfx1100 定制 commit**（hsimd、bkey_tail、SB=256、mx1h、fragW2、PR#52/#53 fixes 等）。
- **无需 rebase**：上游是线性发版（每 1-2 天一个「Brilliance 2026.12.xx」），我们按需 merge（上次 677fc38 = Radiance 2.12.0）。libr3d 冲突面可控（20 文件）。
- 上游 open_issues = 3（#56 ktq 已关闭是基线）；Codeberg 侧 adamczhang org 无 Brilliance repo（API 404，Brilliance 只在 GitHub）。

## ④ 结论（对主报告轴一的补强）

**上游轴无新可搬件** —— Qwen4 路径我们已 current（Radiance 2.12.0 = 934612a6，12-23 已 merge）。三波 release 的 300 文件/波主体是别的模型（NemoChonk / Mistrallarge5 / ERNIE / Muse-Glimmer / MiniCPM / DS41）+ TP/多卡 + 新 arch（libcdna/gguf-on-radiance），与我们 gfx1100 单卡 DFlash2 正交。fork libr3d 零丢失零分叉。唯一值得记账的是 **ngroup 接受率修复（#1469）** —— 在 MTP-HC 路径，需核实 DFlash2 是否同形 flat-norm 退化（主报告建议③）。

---
*scan-upstream2 @ 2026-12-24 07:44 UTC+8。数据源：GitHub API（adamczhang/Brilliance commits/compare/issues）+ 本地 fork `git diff 934612a6..HEAD -- libr3d/` + 上游 raw 文件。原始 JSON/patch 在 tmp-scan3/。*
