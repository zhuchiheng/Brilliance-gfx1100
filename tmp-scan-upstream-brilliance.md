# 上游 Brilliance 扫描报告（2026-12-23）

扫描对象：github.com/adamczhang/Brilliance（upstream），自 2026-12-17 以来全部新动态。
扫描日期：2026-12-23。
网络：`C:\Windows\System32\curl.exe --ssl-no-revoke -sL` + GitHub API 直连。

---

## 1. 上游 commit log（自 2026-12-17）

### 上游 main tip：`a5154a2`（README cosmetic，12-22）

| SHA | 日期 | 内容 | 判决 |
|-----|------|------|------|
| `f7844c1` | 12-18 | "Brilliance 2026.12.18" — 100 files | **已覆盖**：已在 fork main（ef3af5c merge）。 |
| `39bbdcf` | 12-18 | "Brilliance 2026.12.18-r2: Deepseek 1214, NemoChonk Nano, ChatY2K model optimization and 9060/7900 GPU" — 313 files | **已覆盖**：已在 fork main。新增 `core/mem/disk_tower.h`、`engine_bringup.cpp`、`checkpoint.cpp`、`vram_budget.cpp`、`engine_kv.cpp`、`rad_op_schemas.h`、`rad_block_moe_q.h`、`rad_linear.h` 等。 |
| `0b50714` | 12-20 | "Brilliance 2026.12.20" — libr3d 16 files +4630/−63 | **已覆盖**：已在 fork main（732b2e9 merge）。新增 `r3d_inkling.hip`(931)、`r3dh_attn_rel.hip`(2098)、`r3dh_hc_read.hip`(+42 PARTS template)、`r3d_attn_decode_h256.hip`(+245)、`r3d_rows.cpp`(+173)、`r3dh_attn_window.hip`(+8)。 |
| `934612a` | 12-22 | "Brilliance 2026.12.22" — libr3d ~40 files | **已覆盖**：已在 fork main。新增大量 kernels：`r3d_attn_mqa_sparse_h256.hip`、`r3d_ds41_*`、`r3d_dsa.hip`、`r3d_ernie_dsa.hip`、`r3d_gdp.hip`(1953)、`r3d_mhc.hip`、`r3d_mla.hip`、`r3d_moe_gemm_mxfp4a8.hip`、`r3d_nemochonk_elem_bf16.hip`、`r3d_quant_pow2_e4m3.hip`、`r3dh_gemm_i8a8.hip`(ROWM template)、`r3dh_gemm_wa8_tiled.hip`、`r3dh_hca.hip`、`r3dh_attn_res_mix.hip`、`r3dh_logits_gemm_bf16.hip`、`r3d_plugin.h`(+371)、`r3dh_moe_gemm_q.hip`(+37 mod4 entries)、`r3d_rows.cpp`(+2098: moe_gemm_iqr_mod4、moe_gemm_i8a8_ag256、moe_gemm_w4a8_mod4、vsa_select、attn_vsa、vha_postmix、hca_compress、hca_attn、attn_dense_h640/h1024、embed_attn、sam_attn、attn_umt5、attn_res_mix、logits_gemm_bf16)。 |
| `a5154a2` | 12-22 | "README: link Roberto Franchetti's card..." — 1 line | **不值**：纯 README cosmetic，fork 缺这一行但零功能影响。 |

**结论**：上游自 12-17 共 5 个 commit，fork 已合并全部 4 个实质 commit（f7844c1 → 934612a），仅缺 `a5154a2`（README 一行）。merge-base = `934612a`。

---

## 2. 上游 issue/PR

### Open PRs

| PR | 作者 | 内容 | 判决 |
|----|------|------|------|
| **#52** | murillojndem (RX 7900 XT) | "Fix the gfx1100 build, limit fp8 attention rows to gqa 8, fix two tests on Windows" — 四个 commit：(1) 去重 `R3D_WIN_C(cWinH128G8I8)`/`R3D_WIN_ROW(128,8,i8kv)` 在 `libr3d/r3d_rows.cpp:1549` + `r3dh_attn_window.hip:1469/1532` 重定义；(2) 给 `cAttnFp8Decode`/`cAttnFp8Prefill` 加 `C_LE("gqa",8)`；(3) `r3d_iqr_selection_test` rep2 row fix（`attn_qrow_h128_gqa8_rep2_i8`）；(4) `r3d_sample_topk_ab` long→long long LP64 fix。 | **值（部分未覆盖）**：见下文逐条。 |
| **#53** | murillojndem (RX 7900 XT) | "opt-in profile DeepSeek-V4-Pro-Qwen3.5-9B heretic IQ4R-L-V4 on RX 7900 XT; 149.6 tok/s median, prefill 2695-3283" | **不值**：catalog-only，无 kernel 改动。 |

### PR #52 逐条判决

| 修复 | fork 现状 | 判决 |
|------|-----------|------|
| **(1) R3D_WIN_ROW 去重** | fork `libr3d/r3d_rows.cpp:4136` 和 `:4138` 仍有两条相同的 `R3D_WIN_ROW(128, 8, i8kv, i8, cWinH128G8I8, ...)` | **值**：fork 仍有重复，可能触发编译器 warning 或 row lookup 歧义。一行 diff。 |
| **(2) fp8 gqa≤8 约束** | fork `cAttnFp8Decode[]`（:1940-1942）和 `cAttnFp8Prefill[]`（:1943-1945）均**无** `C_LE("gqa",8)`；bf16 行已有（:1932/:1939） | **值**：fp8 attention 在 gqa>8 时可能命中错误 row。Qwen4-35B-A3B gqa=2，当前不触发，但约束缺失是隐患。 |
| **(3) rep2 test fix** | fork `tests/r3d_iqr_selection_test.cpp` 中**无** "rep2" 行（0 命中） | **不值**：fork 的测试文件不测 rep2 row，此 fix 对 fork 无影响。 |
| **(4) sample_topk_ab LP64** | fork `tests/r3d_sample_topk_ab.cpp:58-59` 已使用 `long long`（LP64 已修） | **已覆盖**：fork 已有此 fix。 |

### Closed issues（自 12-17）

| Issue | 内容 | 判决 |
|-------|------|------|
| **#36** | RX 9070 XT 256K streamed-KV config, decode 67-70 tok/s cold, prefill 3000-4500 band | **不值**：RX 9070 XT（RDNA4），非 gfx1100。 |
| **#35** | RX 9070 XT 16 GB IQ4R-S A/B matrix, 11 variants, base profile wins | **不值**：RX 9070 XT。 |
| **#54** | Pixtral vision for NemoChonk Nano IQ8R on Windows (mistrallarge5 plugin text-only, HTTP 501 on image) | **不值**：vision plugin 请求，非 decode/prefill 核心。 |

### Open issues

| Issue | 内容 | 判决 |
|-------|------|------|
| **#54** | Pixtral vision for NemoChonk Nano IQ8R on Windows | **不值**：见上。 |

---

## 3. 上游 release/tag

最新 tag：`v2026.12.22`（10 个 tag 中最新）。无 `2.12.1+` 版本。
**判决**：无新版本号，`v2026.12.22` 已对应 fork 已合并的 `934612a`。

---

## 4. 上游 docs/CHANGELOG

以下文档已在 fork 中（已合并），逐条检查是否有未见机制：

| 文档 | 内容 | 判决 |
|------|------|------|
| `docs/KV-STREAMING.md` | streamed group = pinned host RAM + VRAM ring；pays only when step reads ≪ context（QSA family, GLM MLA）；allocation = max(ring, stage) | **已覆盖**：fork 已有此文档。 |
| `docs/HC-CASCADE.md` | HC-Cascade v4 = 0xBakeer phase-gated MoE adapter, Looper plugin home, qwen4exp_fp8 looper-mode: hc-cascade; FP32 adapter; reasoning-row mask via rad_reasoning_rows.h (Brilliance ABI 52 extension). DFlash2 80.7% accept in batch (R9700, Linux, unreplicated) | **已覆盖**：fork 已有。DFlash2 80.7% accept 是 R9700/Linux 数据，非 gfx1100。 |
| `docs/LOOP.md` | Looper two modes flash-next / hc-cascade; loopk.dll + radiance-looper plugin home | **已覆盖**。 |
| `docs/MULTIMODEL.md` | fleet serving, fixed/flex memory, parking/eviction | **已覆盖**。 |
| `BRILLIANCE-CHANGES.txt` | fork-of-Radiance file ledger (760 modified) | **已覆盖**。 |

**结论**：无未见机制。

---

## 5. 综合判决

### 值/不值汇总

| 出处 | 内容 | 判决 | 理由 |
|------|------|------|------|
| PR #52 (1) | R3D_WIN_ROW 去重（libr3d/r3d_rows.cpp:4136+4138） | **值** | fork 仍有重复行，一行 diff 可修。 |
| PR #52 (2) | fp8 gqa≤8 约束（cAttnFp8Decode/cAttnFp8Prefill） | **值** | fork 缺此约束；Qwen4 gqa=2 不触发但隐患存在。 |
| PR #52 (3) | rep2 test fix | **不值** | fork 测试文件不测 rep2。 |
| PR #52 (4) | sample_topk_ab LP64 | **已覆盖** | fork 已有 `long long`。 |
| PR #53 | DeepSeek-V4-Pro-Qwen3.5-9B heretic IQ4R-L-V4 profile | **不值** | catalog-only。 |
| PR #36/#35 | RX 9070 XT 配置/矩阵 | **不值** | RDNA4 非 gfx1100。 |
| Issue #54 | Pixtral vision NemoChonk Nano | **不值** | vision plugin。 |
| commit `a5154a2` | README cosmetic | **不值** | 零功能。 |
| commits f7844c1→934612a | 4 个实质 commit | **已覆盖** | 全部已在 fork main。 |

### 如果只追一个

**PR #52 的 (1)+(2) 合并 cherry-pick**：去重 `R3D_WIN_ROW(128,8,i8kv)` + 给 `cAttnFp8Decode`/`cAttnFp8Prefill` 加 `C_LE("gqa",8)`。两处改动共约 4 行 diff，修掉 fork 中唯一的两个真实缺陷（重复 row + 缺失约束），且不影响 decode/prefill 速度（Qwen4 gqa=2 不触发 fp8 gqa>8 路径，但约束正确性值得补）。

---

## 6. 附：fork 当前状态快照

- fork HEAD：`c1b4f93`（libr3d fragW2 register-order fix + docs sec 343）
- upstream HEAD：`a5154a2`（README cosmetic）
- merge-base：`934612a`
- fork 领先 upstream：大量 own commits（docs 333-343、three-direction probe、RedStrata deep-dive、fragW2 fix）
- 生产：Qwen4-35B-A3B IQ4R-V4 + DFlash2，400K decode MEDIAN 225 tok/s，16.4 ms/step
- 前三 op：moe_gemm_q 24% / gemm_nt_q 21.3% / hc_write_read 12.3%