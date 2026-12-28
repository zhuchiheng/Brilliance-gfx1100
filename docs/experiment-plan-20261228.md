# 实验计划 — §429 之后的下一轮（2026-12-28 拟）

> 依据：§427（400K tree9@1.5 op profile）、§428（真实 prompt A/B → 生产回退 chain7）、
> §429（全仓/论坛复扫）。判据不变：**≥3% 才保留/移植，<3% 判负归档**；一切先探针后改。

## 0. 参照系（生产 chain7，8099，409600 ctx，max-num-seqs 1）

- §417 exp59 基线：**15.81 ms/step · 197.5 tok/s · 3.12 tok/step · acc 36.4%**
  （400K pinned tail-1200，3 runs；上一代 §384-F 15.71 ms/step / 203.7 tok/s，同量级）
- 真冷 400K prefill：**70.6 s / 400,514 tok = 5,675 tok/s**（§427）；§401 为 71.7 s / 5,588
- 400K 单请求 256 gen：wall 76.19 s = **prefill 70.58 s + decode 5.54 s** → prefill 占 92.7%。
  短答案场景 **TTFT 就是一切**；长生成场景（>3000 token）才轮到 decode 的 15.8 ms/step。
- 结论：**优先级 = prefill > decode**；decode 侧只做便宜/高确定性的探针。

## 1. 靶子（§427 exp76，tree9@1.5 的 profile，份额只作方向）

⚠️ §428 已把生产回退 chain7（tree 相关 op 如 gdn_*_tree / attn_paged_tree 不再出现），
先做 S0 重采一份 chain7 的口径。

### prefill 聚合（49.9 s 窗口合计；窗口总 70.6 s）

| op | 份额 | 绝对(聚合) |
|---|---|---|
| gemm_nt_q | 24.3% | 12.15 s |
| moe_gemm_q | 23.9% | 11.93 s |
| attn_paged_gate_had_quant | 13.9% | 6.96 s |
| hc_read | 11.7% | 5.84 s |
| qsa_score | 8.2% | 4.09 s |
| hc_write | 6.8% | 3.39 s |
| qsa_select | 3.5% | 1.77 s |
| gdn_chunk_scan | 2.2% | 1.12 s |
| moe_gather | 1.3% | 0.67 s |
| 其余（cast/ngram/embed/rmsnorm/rope…） | ~1.9% | |

### decode（tree9@1.5 profile，18.00 ms/step unprofiled / 43.36 profiled）

| op | 份额 | | op | 份额 |
|---|---|---|---|---|
| moe_gemm_q | 22.9% | | gemm_nt | 3.2% |
| gemm_nt_q | 16.7% | | qsa_score | 2.9% |
| hc_write_read | 11.4% | | attn_paged_tree | 2.4% |
| gdn_conv_recurrent_update_had_tree | 8.4% | | qsa_select | 2.3% |
| router_gemm_topk_scatter | 5.8% | | embed_lookup_q (host) | 2.2% |
| logits_gemm | 4.5% | | dflash_conv | 1.7% |
| gated_had_quant_i8g | 3.6% | | 其余 | ~14% |

已判负/已收口（不再提）：moe/gemm 家族 §377-381、gdn §382、hc §375/376、QSA exact 线程核 §341、
chunk 大小 §402、MTP drafter §387、AHEAD prefetch §388、C3-1 指令重写 §385、head screen §393、
tree9@1.5 上生产 §428（保留为 400K 备选，但真实 prompt 输 1.26×）。

## 2. 实验队列（按 期望收益 / 成本 排序）

### S0 — chain7 400K decode profile 重锚（必做，~0.5 天）
- 做：把 §427 的 exp76 流程换回当前生产 yaml（chain7），`profile-ops: true` +
  `RADIANCE_PROFILE_EVERY=8`，400K 单请求 128 gen。产出新的 decode op 份额表。
- 判据：无（校准）——最大桶若 <3% 则 decode 侧收工。
- 备注：§427 的 prefill 份额（gemm/moe/attn/hc/qsa）不依赖 tree，可直接沿用。

### E1 — 2 KB 行 stride 探针（最便宜、直击 41% 的 GEMM 份额，0.5–1 天）
- 依据：§429 devcommunity（Bekhouche）——2 KB 对齐 row stride 可让 decode GEMV 带宽砍半；
  默认 Tensile StaggerU off，16 B pad 或 staggered K start 可修。
- 我们的形状：`gemm_nt_q` K=2048；i8 行恰 2048 B（2 KB 命中），w2a8 行 512 B。
  合并后路径已 827 GB/s = 887 峰值 93%，但「435 GB/s 单 lane」时代的老数是否留有余孽未测。
- 做：`probe/gemm_stages` / `hbm_peak` 探针扫 pitch = 2048 / 2064 / 2080 / 2112 / 4096，
  M = 1、8、prefill 块各测；量 GB/s 与 µs。
- 判据：真实形状 ≥3% → 上实现（16 B pad / staggered-K 起点，注意逐位门禁）；
  否则归档。

### E2 — prefill attention 13.9%（≈7.0 s，最大的非 GEMM 桶，1–2 天）
- `attn_paged_gate_had_quant`：q_len=1 · n_head 16 · gqa 8 · head_dim 256 · bs 4 · i4r ·
  max_seqs 2048（prefill 行）· max_ctx 409600。
- 先做：内部计时/几何 roofline（FLOP-bound 还是 BW-bound），拿数据再动刀。
- 可试招式（§429 plasm swa9_tr16，−42.7%）：16-row tile、V-panel 跨行共享、alpha==1 跳过 rescale。
- 判据：≥3% prefill。

### E3 — QSA score + select 11.7%（8.2+3.5，且随上下文涨，1–2 天）
- qsa_score 几何：`n=128 heads=4 blocks=102400 seqs=1 dtype=bf16 ratio=4`（§427 末窗 11.5%、
  qsa_select 6.3%）。先看它的 roofline 与理论最大带宽的差距，再看有没有便宜的
  精度/复算优化（必须过质量门：NIAH + det-check）。
- 判据：≥3%（或等值质量门内）。

### E4 — verify 行带 / 小 M GEMM 对表（0.5–1 天）
- §394 已确认大块 read-once 存在（i8a8_halo_m16 / iqr_m64）；再核对 chain7 verify M=8 实际落哪条
  row/band、GB/s 是否与 M=1 持平。
- 可借：§429 Strata BF16_MAP_WIDE（9..16 行读一次权重）、lucebox 48×64/4-warp MMQ tile、
  dot2+LDS（batch≤4 89–91%）。
- 判据：≥3%（decode）。

### E5 — DFlash2 draft 路径盘点（0.5 天）
- §427 里 dflash_conv 只有 1.7%，先把 drafter-only 的 op 汇总（dflash_* 全家）看合计占比；
  ≥5% 才动。可借 §429 Pyroclast f82acee（register-direct f_mul_bf16、coalesce-fuse sx、
  MC=16 draft_mul、DSPLIT=12）。
- 判据：triage 后 ≥3% 才做。

### E6 — 小项（有空再做，期望 <1–2%）
- GDN conv 折进 recurrence launch（§429 Strata，−30 launches/窗；launch 不是瓶颈）
- `embed_lookup_q` host（0.94 ms/step，2.2% profiled）能否挪 GPU / 优化 host AVX 查表
- llama.cpp #32458 sampling top-k 直接从 logits（我们 row_topk 只有 0.5%）

## 3. 纪律 / 门禁

1. 先探针，后改代码；探针结论 <3% 立即判负归档（记 docs §）。
2. 每次改动的验收：`det-check` 6/6 = `782BD37FD282D7C7`/3821、`rad-kbench --op gemm_nt_q` 417/417、
   `exp29-prod400k-pinned.ps1` 400K 5 发中位 ms/step。
3. **凡是碰 verify / drafter / token 流的改动，还须跑 §428 的 DSH 真实 prompt A/B**（24 对）——
   400K pinned 赢、真语料输的 tree9@1.5 就是教训。
4. 一次只动一个变量；不动生产 8099 直到门禁过（停机用 RadianceWatchdog → Disable → stop → …）。
5. 记录：docs/probe-results.md 新节 + HANDOVER §0 一行；预注册判据（≥3% 才算有效）。

## 4. 建议节奏

- **Day 1**：S0（重锚）+ E1（stride 探针）+ E4 的 desk 检查（3 项都是低风险、出数快）
  → 若 E1 命中，立刻排实现。
- **Day 2–4**：E2（attn prefill）与 E3（QSA）二选一看探针结果；先做占比大的 E2。
- **Day 4+**：E5 / E6 按余量。
