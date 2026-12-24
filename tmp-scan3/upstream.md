# Upstream Brilliance Scan — 2026-12-24

> 只读调研代理报告。基线：f7844c12 (v2026.12.18)，39bbdcf9 (v2026.12.18-r2)，0b507148 (v2026.12.20)，934612a6 (v2026.12.22)。
> 我们 fork：zhuchiheng/Brilliance-gfx1100，main=fcd03d9，含 2.12.18-r2 全部 + 额外加固。

---

## ① 新动静表（2026-12-23T19:00Z 之后）

| 事件 | 出处 | 日期 | 判决 |
|------|------|------|------|
| 零新 commit 到 adamczhang/Brilliance main | GitHub commits API `since=2026-12-23T19:00:00Z` 返回空 | — | 上游 main 在基线后无新推送 |
| 零新 tag | tags API 最新 = v2026.12.22 (934612a6) | — | 无 v2.13/v2.14 新 tag |
| 零新 release | releases API 最新 = v2026.12.22 | 2026-12-22 | 无新 release |
| PR #56 (ktq plugin r0.7.5) | issue #56, closed | 2026-12-23T18:27Z | 基线内，已在报告内 |
| issue #54 (Pixtral vision NemoChonk Nano) | issue #54, open | 2026-12-23T09:46Z | adamczhang："pending list for next release" |
| Codeberg 镜像 | codeberg.org/api/v1/repos/adamczhang/Brilliance → 404 | — | adamczhang 无 Codeberg 账号/镜像 |
| adamczhang 其他仓 | 10 个仓，最近推送 = Brilliance 2026-12-22T10:25Z | — | 无新引擎/格式/工具仓 |

**结论：上游 main 在 2026-12-23T19:00Z 后完全静止。所有新动作都在基线内（12-22/12-23）。**

---

## ② 新 kernel / 新 tag 深读

### r3d_ar_mhc_entry.hip（v2026.12.22 新增）

- 出处：commit 934612a6（v2026.12.22 tag），2026-12-22T06:18Z
- 内容：multi-rank mHC/rmsnorm fused launches（ar_mhc_post, ar_mhc_post_collapse_rmsnorm, ar_rmsnorm），定义 RAD_AR_PFX r3d, RAD_AR_EXTENDED 1，include rad_ar_entry.h
- **判决：Dead code。** 不在 R3D_UNITS（CMakeLists L52-L240）、不在 R3D_SRC additions（L263-L303）、不被 r3d_rows.cpp / r3d_shapes.cpp / r3d_selftest.cpp / r3d_plugin.h / r3d.h / r3dh.h 引用。上游和 fork 均未编译。
- 对应我们 op：无。MTP 相关（mHC post-rmsnorm），但未被接入。

### v2026.12.22 新 configs

- qwen4_35b_a3b_tp1_r9700.yaml、qwen4_35b_a3b_tp1_r9700_i8kv.yaml、qwen4_35b_a3b_tp2_2x_r9700.yaml
- kernels: libr4d,libavx,libgeneric,spechub（R9700=gfx12/RDNA4）
- **判决：不相关。** 我们 fork 目标是 gfx1100（RDNA3），用 libr3d。

### 已知基线内的关键新物（lead 已 dig，此处补充 fork 对比）

| 新物 | 出处 | fork 状态 |
|------|------|-----------|
| mtp-draft-head-q2 选项 | v2026.12.20 | lead 已确认，fork 未接入 |
| rad_block_mtp_hc.h ngroup 1→hc | v2026.12.22 | lead 已确认，issue #1469 接受率改善 |
| DFlash2 mixed-KV (i8h shard/no_rope/dlog dtype) | v2026.12.22 | lead 已确认 |
| r3d_ar_mhc_entry.hip | v2026.12.22 | **Dead code，未编译** |

---

## ③ 证伪清单

| 大声明 | 证据 | 判决 |
|--------|------|------|
| v2.14.0 存在 | tags API 最新 = v2026.12.22，无 v2.14 | **证伪**（前次伪造报告遗留） |
| PR #1723 存在 | PRs API 最新 = #56，无 #1723 | **证伪**（前次伪造报告遗留） |
| Codeberg 镜像存在 | codeberg.org 返回 404 user redirect | **证伪** |
| r3d_ar_mhc_entry.hip 有实质影响 | 不在 CMakeLists 任何编译列表 | **证伪**（dead code） |
| r3dh_par.h 在上游存在 | fork API 有，upstream API 404 | fork 独有，上游无 |

---

## ④ 建议清单

### 高优先

1. **PR #52 的 iqr_selection_test.cpp 补丁**：我们的 fork 缺少 `n_head`/`max_seqs`/`max_ctx` 参数（8→11）和新测试 `fp8_rows_do_not_resolve_past_gqa_8`。纯测试，不影响运行时，但影响 selftest 覆盖。
   - 证据：fork tests/r3d_iqr_selection_test.cpp 有 8 params，upstream 需 11 params。
   - 建议：cherry-pick PR #52 的 iqr_selection_test 补丁。

2. **mtp-draft-head-q2 接入**：lead 已确认此选项在 v2026.12.20 引入，影响 MTP 接受率。
   - 建议：在 fork 的 config/model 层接入此选项，测试接受率改善。

3. **rad_block_mtp_hc.h ngroup 1→hc**：lead 已确认，issue #1469 接受率改善（flat 63.6→55.2%，JSON 61.1→38.1%，decode -21..27%）。
   - 建议：确认 fork 是否已含此修复；若未含，cherry-pick。

### 中优先

4. **DFlash2 mixed-KV**：lead 已确认。
   - 建议：确认 fork 是否已含此修复。

5. **r3d_qsa_work_bkey_tail_bf16**：fork 独有（在 R3D_UNITS L77），上游无。
   - 建议：考虑 upstream PR，但需先确认上游是否有等价实现。

6. **r3dh_hsimd.cpp/h + r3dh_hsimd_kernels.cpp**：fork 独有（R3D_DECLARATION L305），上游无。
   - 建议：load-time relayout SIMD，考虑 upstream PR。

### 低优先

7. **r3dh_par.h**：fork 独有 header-only parallel relayout helper，上游无。
   - 建议：header-only，不影响编译，考虑 upstream PR。

8. **Codeberg 镜像**：不存在。
   - 建议：无需行动。

---

## 附：fork vs upstream libr3d 文件对比

- 上游 libr3d 文件数：120（含 CMakeLists.txt, README.md, 所有 .h/.hip/.cpp）
- fork libr3d 文件数：120（相同）
- **差异文件：0**（文件名完全一致）
- fork 独有内容（在相同文件内）：
  - `r3d_qsa_work_bkey_tail_bf16` 在 R3D_UNITS（L77）
  - `r3dh_hsimd.cpp/h` 在 R3D_DECLARATION（L305）
  - `r3dh_par.h` 在 fork 的 libr3d 目录（header-only parallel relayout helper）
  - PR #52 的 4/5 补丁已应用（r3d_rows.cpp 去重、fp8 gqa limit、attn_window.hip 去重、sample_topk_ab long long fix）
  - 唯一缺失：iqr_selection_test.cpp 的 n_head/max_seqs/max_ctx 参数 + fp8_rows_do_not_resolve_past_gqa_8 测试

---

## 附：adamczhang 所有仓库

| 仓库 | 最近推送 | 描述 |
|------|----------|------|
| Brilliance | 2026-12-22T10:25Z | The Windows Home for the Linux Radiance Project |
| Radiance-Looper | 2026-12-11T14:56Z | Model Looper Plugin for Radiance 2.9 |
| GPU-RAID0 | 2026-12-10T17:02Z | Run any single-GPU (TP1) Radiance model on N GPUs |
| Loopy-Hy4 | 2026-12-03T22:08Z | A loop adapter for hy4-flash-exl3 M350 |
| RadianceHy4Flash | 2026-11-30T13:55Z | — |
| CammyOS | 2026-11-25T03:55Z | Desktop bot companion OS for M105 gimbal cam |
| executor | 2026-10-31T10:39Z | Integration layer for AI agents |
| Local-Sidekick | 2026-10-08T13:51Z | Claude Code Mods Plug-in |
| Agent-vs-Agent | 2026-10-05T16:34Z | Compare and benchmark two coding agents |
| CLI-MODE | 2026-09-28T20:43Z | Claude/Gemini/Grok subscriptions in CLI |

**无新引擎/格式/工具仓。**

---

## 附：PR/Issue 状态（基线后）

| # | 状态 | 标题 | 日期 |
|---|------|------|------|
| 56 | closed | plugin/ktq: radiance-ktq r0.7.5 | 2026-12-23T18:27Z |
| 54 | open | Enable Pixtral vision for NemoChonk Nano IQ8R on Windows | 2026-12-23T09:46Z |
| 53 | open | DeepSeek-V4-Pro-Qwen3.5-9B heretic IQ4R-L-V4 on RX 7900 XT | 2026-12-22T20:03Z |
| 52 | open | Fix gfx1100 build, limit fp8 attention rows to gqa 8, fix two tests | 2026-12-22T19:09Z |
| 51 | closed | RX 9070 validation: PASS | 2026-12-21T21:49Z |
| 50 | closed | KTQ thinking fix | 2026-12-21T21:40Z |

---

*报告生成：scan-upstream2 子代理，2026-12-24T07:50 local*