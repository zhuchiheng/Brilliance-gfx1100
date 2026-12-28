# TODO — prefill / 多序列吞吐 / 稳定性

> 2026-12-28 晚：§428 已把生产回退 chain7（tree9@1.5 真实 prompt 输 1.26×，备选留 *.tree9）。
> §429 全仓/论坛复扫：无直接搬的新靶。**下一轮实验计划 = `docs/experiment-plan-20261228.md`**
> （S0 重锚 → E1 2KB stride 探针 → E2 prefill attn → E3 QSA → E4 verify 行带 → E5 draft）。
> 旧数（12-27 的 A/B 线）是 tree 切换前测量。

2026-12-27，用户 m09698 定的下一阶段方向（§398 单流 decode 收线之后）。
三组可勾选候选；判据不变：≥3% 移植/保留，<3% 判负；一切先测后算（铁律一），
引用数字前先查 `docs/probe-results.md` 的最新权威节。

## A. 多序列吞吐 · 第一优先（最大未知数，完全没测过）

依据：lcz t4072（同卡同模型 2.10.1）：max-num-seqs 8 → 8×14K 聚合 **~1,600 tok/s**
（单流 463–470 → 8 路每路 221）；10/12 启动失败，死因是 `dflash.draft_head.weight`
被 `gemm_nt_q_w2a8_halo` 与 `gemm_nt_q_w2a8_tiled` 两种布局同时要求（不是显存）。
生产现在 `max_num_seqs=1`。

- [x] **A1 门槛 smoke**：`max-num-seqs: 2` + ctx 16K/32K，两条并发请求 → 能不能起、能不能跑。
      顺带看 verify 行数 `max_seqs×(spec+1)` 的 row/band 覆盖（8 流 = 64 行）。
      → §399：ms8 yaml（port 8097 / max-num-seqs 8 / 32768 ctx / kv 262272）起得来；2 并发通（冷 93.7、热 348.1 tok/s wall agg）。
- [x] **A2 KV / 内存预算**：`kv-streaming: 409600` 是总量（`/stats` kv_tokens_total 409688），
      N 条要按 N 分；`checkpoint-slots: 32` 是否 per-seq。先看 host RAM 余量：
      28 GB / RSS 26.9 GiB 已经很紧。 → §419：kv-host-tokens 与 VRAM 都是总量共享（i4r 5.70 KiB/token）；checkpoint-slots 也是总量不是 per-seq；实测 1×409600 = 2.36 GiB（1.0 sessions），8×32768 = 2.45 GiB（8.0 sessions，per-seq state 999.93 MiB）；8×400K 需 ~18.8 GiB KV 不可行。
- [x] **A3 吞吐阶梯**：1/2/4/8 × 14K prompt + 400 gen → 每路 tok/s、聚合 tok/s、ms/step、acc；
      与 t4072（463–470 → ~1600）对表。
      → §399：wall agg 278.4/348.1/389.1/388.9；decode-only 聚合 N=8 ~1114（逐请求 tps 和）vs t4072 1598
      （单路 463.3 对得上）。N=8 有两三条 acc 56–63%（batch 文本分叉，非 drafter bug）；wall 一半是 prefill。
- [x] **A4 上限**：试 10/12 复现 draft-head 双布局；若撞墙，用 §398 的 band/domain/row 热换
      选另一条 row；仍不行就定 cap。
      → §400：12 起得来（双布局崩溃未复现），但 kv 只 311180 = 9.5 sessions；12 路 smoke AGG 167 tok/s
      （wall 28.7s，prefill 168K tokens 占 26s）→ 不如 8 路，**cap 维持 8**。
- [x] **A5 正确性**：多序列下 NIAH / det-check；Strata 的 135168 槽 top-k 窗 bug 单流没载体，
      多流要重看（另 C5）。
      → §423 初测（ms8 8097）：32K NIAH 8 并发 4/16（顺序对照 3/4；旧 27/27 是另一语料）。
      8 个同 prompt 并发出 2 个哈希（冷算 vs prefix-cache 命中）；单流冷 vs cache 也差异
      → §423 补二：冷热不同原是 checkpoint-dtype f16 快照舍入（§279 既有）；f32 则逐字一致。
      → §424 配对复核（ms8-ckf32）：并发 6/24 对顺序 6/24（24 对 hit 全同、23/24 文本同哈希）；8K 与 2K 两臂均 8/8；32K 低命中单流也一样（同语料「编号」411 次，有歧义）。**A5 通过（无并发回归）**。

## B. Prefill · 第二优先（只有一处还没测）

现状：真冷 5,005 tok/s / 0.20 ms/tok（348,861 tok / 69.7 s，§316）；热 TTFT 0.42–0.54 s
与长度无关。§342 的 69.7 s 分解：专家 15–16.5 s@827 GB/s、QSA 29 s@roofline、
其余 23 s@43% —— 后者是唯一没解释的桶。

- [x] **B1 重做一次 post-2.12 真冷 prefill 的 op profile**。门槛：最大桶 ≥3% 才动手。
      → §401：真冷 400,514 tok / 71.7 s / **5,588 tok/s**；末窗（step 160–192）QSA/attn **31.5%**、
      MoE 23.4%、GEMM 22.4%、HC 17.5%；最大单 op gemm_nt_q 22.3% (422 µs/call)、moe_gemm_q 22.2%。
      QSA 三件随上下文涨（qsa_score 2.4→4.3 ms、qsa_select 1.1→2.35 ms）。≥3% 门槛通过。
- [x] **B2 chunk 大小 / 读放大**：当前 chunk 2048，试 4096/8192（看 VRAM headroom 256 MiB
      允不允许），量真冷 pps + TTFT。
      → §402：2048 66.3–83.4 s（25% 摆动）、4096 76.9 s、8192 66.05 s ≈ 2048 的 66.27 s（差 <1%）→ **判负**，
      chunk 维持 2048。8192 还要多占 ~3.1 GiB QSA score 平面（VRAM 紧时直接起不来）。
- [x] **B3 钉协议**：novel prefix + 钉死尾（`ttft_truecold2.py`），3 发中位，
      同时报 cold pps / hot TTFT。
      → §402：只跑了 1 轮（4096/8192 臂因其它程序占 VRAM 缩 context / QSA 平面不够而中止）；
      2048 冷 66,266.0 ms / 6,051.3 pps、热 ttft 726.5 ms（cache_n 397,312）。
- 已判死不重开：QSA exact-score 线程核（§341）、prefill 配置层（§316）。

## C. 稳定性 · 贯穿，不占主序

- [x] **C1 基线 soak**：100–200 条 400K 请求，采 `/stats`（RSS、kv_util、prefix_evictions、
      ckpt_refused、in_flight）+ 步时分布，看泄漏/漂移。→ §421：100/100 成功，tps 中位 225.7、
      ms/step 17.39、acc 33.0%；kv_util 0.975 恒、evictions 5888 恒、PM +4 MB/100 条 → 无泄漏。
- [x] **C2 hot-swap soak**：swap → restore 反复 50–100 次，det-check 仍
      `782BD37FD282D7C7`/3821，内存不涨。 → §420：50 cycles×2 全 200/状态正确，每 cycle 中位 97.9 ms；WS 首个 50 发 +77MB、第二个 +0.2MB；det-check 6/6 同哈希。顺带修了 hot_swap 的 state==1→withdrawn 竞态。
- [x] **C3 坏请求 fuzz**：`/admin/hotswap` 非法 band/domain/row、无快照 restore →
      400 且状态不变。 → §419：21 例；发现快照在校验前记录，400 拒绝也会把 has_snapshot 置真（无害）；其余状态不变。
- [x] **C4 回归门**：det-check 双臂 6/6 + kbench 417/417 + 400K exp29 pinned 5 发。 → §418（tree9@1.5）：det-check 6/6 782BD37FD282D7C7/3821，kbench 417/417，exp29 5 发 230.1/220.7/229.3/233.6/226.9 中位 229.3 tok/s / 18.00 ms/step / 4.13 tok/step / acc 34.4%。
- [ ] **C5 观察名单**（现在 N/A，多序列后可能有载体）：Strata top-k 135168 窗 bug、
      KV switch park 65,536 崩溃、llama.cpp hipGraphExecUpdate 泄漏 #35807。
- [x] **C6 恢复**：8099 挂了现在只有 schtasks 重启脚本、没有自动 watchdog ——
      要不要加一个（health 轮询 + 脚本重启）。
      → §422：`watch-radiance-qwen4.ps1` + 计划任务 RadianceWatchdog（每 2 min /health，
      2 次失败 → stop + 一次性任务 start，300 s 冷却）；实测停后 ~20 s 拉起；
      做停生产实验前先 Disable-ScheduledTask RadianceWatchdog。

## 建议顺序

1. A1 → A3（最大收益，一天内能出数）
2. B1 平行（一次 400K profile 就够）
3. C1 挂后台

另：plasm 的 b8 形状（权重一次读喂 8 token）在单流 M=1 用不上；
若 A 线把 M 拉到 8，可回头对一次表（§392）。
