# Brilliance 上游与 fork 分歧扫描 — 2026-12-24

> 窗口：基线 12-23T19:00Z（= 昨晚 03:00 UTC+8）之后。子代理 scan-upstream2 + 主代理直查 + `git diff` 实测。
> 对照：Qwen4-35B-A3B IQ4R-V4 + DFlash2，256 选 8，hidden 2048，全驻留，RX 7900 XTX 24GB gfx1100（USB4），drafter 接受率是唯一剩余杠杆。
> 基线：fork 基线 `f7844c12`（v2026.12.18）；上游 release `39bbdcf9`（12-18-r2）/ `0b507148`（12-20）/ `934612a6`（12-22）；fork main = `fcd03d9`（§346）。

## ① 上游新动静（2026-12-23T19:00Z 之后）

| 事件 | 出处 | 判决 |
|------|------|------|
| 零新 commit 到 adamczhang/Brilliance main | commits API `since=2026-12-23T19:00:00Z` 返回空 | 上游 main 基线后无新推送 |
| 零新 tag / release | tags/releases API 最新 = v2026.12.22（934612a6） | 无 v2.13/v2.14 |
| Codeberg 镜像 | codeberg.org/api/v1/repos/adamczhang/Brilliance → 404 | adamczhang 无 Codeberg 镜像（Brilliance 只在 GitHub） |
| adamczhang 其他 10 仓 | 最近推送 = Brilliance 2026-12-22T10:25Z | 无新引擎/格式/工具仓 |

**结论：上游 main 在基线后完全静止。所有新动作都在基线内（12-22/12-23）。** head = `a5154a25`（12-22T10:25Z，README 链接 Roberto Franchetti 的卡）= fork 唯一缺的上游 commit（纯 README，trivial）。

## ② 关键事实：上游 Qwen4 改动我们早已合并

**`934612a6`（12-22 release）已是我们 fork 的祖先** —— `git merge-base --is-ancestor 934612a6 HEAD` = 0。fork 在 12-23 10:01 做过 `677fc38 merge: Radiance 2.12.0 (Brilliance v2026.12.22, upstream 934612a) into gfx1100 fork`。所以**上游 12-18-r2 / 12-20 / 12-22 三波 Qwen4 改动我们早已合并**，不是新东西。

| 新物 | 出处 | fork 状态（实测） |
|------|------|-----------|
| `mtp-draft-head-q2` enum（auto/on/off） | v2026.12.20 | **已接入**（qwen4exp_fp8.cpp:2039）；§345 判移植收益为零（auto ≡ on） |
| `rad_block_mtp_hc.h` ngroup 1→hc | v2026.12.22 | **已含**（rad_block_mtp_hc.h:209 = `ngroup = hc.hc`）；issue #1469：flat-norm 降 MTP 接受率（qwen3.8-next-flash 63.6→55.2% overall、61.1→38.1% JSON、decode -21..27%）。修在 MTP-HC 路径，我们走 DFlash2（MtpHcBlock 不在容器里）故不直接适用 |
| `rad_block_dflash2.h` +192（mixed-KV / i8h shard / no_rope / dlog dtype / 层数校验） | v2026.12.22 | **已含**；dlog dtype 修我们独立已有（66d77f6，§331，converged）；mixed-KV/i8h-shard 面向混合 drafter 与 TP，我们单卡定死 7 行 head 不直接适用 |
| 新 `configs/qwen4_35b_a3b_tp1_r9700{,_i8kv}.yaml` + `tp2_2x_r9700.yaml` | v2026.12.22 | 不相关（R9700=gfx12/RDNA4，kernels libr4d,libavx,libgeneric,spechub；我们 gfx1100 用 libr3d）。但 i8kv 配置 knob（kv-cache-dtype i8、draft-depth adaptive、draft-depth-stop 0.55、prefill-span 4）可参考 |
| 新 `data/recipes/qwen4-35b-a3b-swift-iqr-v4.recipe` | v2026.12.22 | **确认生产格式**：experts `gptq codes=u4 tcq_code=mad`（u4-mad trellis）、attn_qg `u5`、k/v/output `i8`、MTP head `u3`、draft head `u2 zero=u8`、10 measured protected experts bf16 |
| `r3d_ar_mhc_entry.hip`（multi-rank mHC/rmsnorm fused） | v2026.12.22 新增 | **Dead code**：不在 R3D_UNITS（CMakeLists L52-240）、不在 R3D_SRC（L263-303）、不被 r3d_rows/r3d_shapes/r3d_selftest/r3d_plugin.h/r3d.h/r3dh.h 引用。上游和 fork 均未编译 |

## ③ fork vs 上游 libr3d 实质分歧（`git diff` 实测）

`git diff --stat 934612a6..HEAD -- libr3d/` = **20 文件 / +1927 / -120，全部是我们**；反向 `HEAD..934612a6 -- libr3d/` = **0 文件**。fork 的 libr3d = 上游 libr3d + 我们的 gfx1100 工作，**零上游独有、零丢失**。（文件名层面 120=120 一致；fork 无独有 libr3d 文件名，独有内容都在共享文件内或 CMake 注册表。）

| 文件 | +/- | 我们的改动 |
|---|---|---|
| `r3d_gemm_i8a8.hip` | +328 | SB=256 chunk barrier fix（§337） |
| `r3d_qsa_work_bkey_tail_bf16.hip` | +393 | bkey_tail（§317，R3D_UNITS L77 注册） |
| `r3dh_hsimd_kernels.cpp` | +770 | hsimd 三件套（§323/§327，R3D_DECLARATION L305） |
| `r3dh_hsimd.cpp` / `.h` | +143 / +66 | hsimd 三件套 |
| `r3d_rows.cpp` | +80 | 行注册（bkey_tail/hsimd/qsa） |
| `r3dh_gemm_i8a8.hip` | +47 | i8a8 host 侧 |
| `r3d_shapes.cpp` | +34 | shape 注册 |
| `r3d_attn_prefill_h256.hip` | +34 | prefill attn |
| `r3dh_par.h` | +28 | parallel relayout helper（fork 独有 header） |
| `r3dh_moe_gemm_q.hip` | +26 | mx1h+reduce（§327） |
| `r3d_kv_i4r.h` | +21 | i4r KV |
| `r3dh_gemm_w2a8_nt.hip` | +20 | w2a8 |
| `r3d_plugin.h` / `r3dh_attn_args.h` | +8 / +8 | 插件/参数 |
| `r3dh_iqr_layout.cpp` | +10 | iqr layout |
| `r3d_selftest.cpp` | +7 | 自测 |
| `r3dh_attn_window.hip` | -6 | window |
| `r3dh_moe_gemm_iqr.hip` | +1 | iqr |

**PR #52 状态**：4/5 已应用（r3d_rows.cpp 去重、fp8 gqa limit、attn_window.hip 去重、sample_topk_ab long long fix）。**唯一缺失 = `iqr_selection_test.cpp` 的 n_head/max_seqs/max_ctx 参数（8→11）+ `fp8_rows_do_not_resolve_past_gqa_8` 测试**——纯测试，不影响运行时，但影响 selftest 覆盖。

## ④ 证伪清单

| 大声明 | 证据 | 判决 |
|--------|------|------|
| v2.14.0 存在 | tags API 最新 = v2026.12.22，无 v2.14 | 证伪（前次伪造报告遗留） |
| PR #1723 存在 | PRs API 最新 = #56，无 #1723 | 证伪（前次伪造报告遗留） |
| Codeberg 镜像存在 | codeberg.org 返回 404 | 证伪 |
| r3d_ar_mhc_entry.hip 有实质影响 | 不在 CMakeLists 任何编译列表 | 证伪（dead code） |

## ⑤ 双仓关系判决

- **上游 = 源**（adamczhang/Brilliance，Radiance 的 Windows fork，Apache 2.0）；**我们 = 下游 + perf 层**（zhuchiheng/Brilliance-gfx1100）。
- fork 落后上游 **0 个实质 commit**（仅缺 a5154a25 README）；领先上游 **541 个 gfx1100 定制 commit**（hsimd、bkey_tail、SB=256、mx1h、fragW2、PR#52/#53 fixes 等）。
- **fork 是上游的严格超集**（libr3d 文件名一致 + fork 独有 3 个 kernel/helper + PR#52 4/5 已含）。
- **无需 rebase**：上游线性发版（每 1-2 天一个「Brilliance 2026.12.xx」），我们按需 merge（上次 677fc38 = Radiance 2.12.0）。libr3d 冲突面 = 我们那 20 个文件。

## ⑥ 建议

1. **cherry-pick PR #52 的 iqr_selection_test.cpp 补丁**（唯一缺失的测试覆盖，纯测试零运行时风险）。
2. **核实 DFlash2 的 pre-fc/wide-stream norm 是否同形 flat-norm 退化**（上游 #1469 在 MTP-HC 上 +8pp 接受率；我们走 DFlash2，若同形则是唯一杠杆上的现成收益。读 rad_block_dflash2.h norm 路径即可判，零成本）。
3. 中优先：考虑把 fork 独有的 r3dh_hsimd（load-time relayout SIMD）/ r3d_qsa_work_bkey_tail 提 upstream PR（需先确认上游无等价实现）。

---
*scan-upstream2 + lead @ 2026-12-24 07:49 UTC+8。数据源：GitHub API（commits/compare/tags/releases/issues）+ 本地 fork `git diff 934612a6..HEAD -- libr3d/` + 上游 raw 文件。原始 JSON/patch 在 tmp-scan3/。*
