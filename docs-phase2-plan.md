# 二期（residency-map）：实现计划

日期 2026-12-12 · 目标：把 prefill 的 KV 搬运从「全部历史」降到「QSA 选中的块」

## 一、已确认的事实（全部实测，非推测）

| 事实 | 证据 |
|---|---|
| prefill 的 attention **已经是稀疏的** | `attn_paged_gate_had_quant` 每 token 一行（q_len=1），5.2 ms/2048 tokens。读全部 100K 块需 ~2000 s，读 513 块需 ~11 ms — 实测 5.2 ms 落在后者 |
| QSA 的选择**已经算出来并传进 launch** | `arch/common/rad_block_attn_gated_q.h:737` 的 `rad_op_reads` 列了 `qsa_sel`；`:1077-1080` 的 `RAD_ISSUE_N` 传 `sel_rows()`、`sequ_rows()` |
| **QSA 的 index 常驻显存** | 启动日志：`kv_qsa_bkey full 11 layers ... 275.00 MiB`（不进 streamed 组）；`kv_qsa_tail` 38.5 KiB |
| **stage 却搬全部历史** | `RADIANCE_KV_STAGE_TRACE` 的 range 覆盖 `0..ctx`；400K 时 90 GiB |
| 搬运就是那 23.3 s 等待 | profile-ops：设备算子 64.4 s、显式等待 23.3 s（≈ 全部搬运时间） |
| 浪费率 | 每 token 读 513 块 / 100,000 块历史 = **0.5%**，即 99.5% 的搬运是白搬 |

**结论：二期不是写新 kernel，而是把「先搬后选」改成「先选后搬」。**

## 二、为什么现在做不到（顺序问题）

当前每个 prefill chunk 的执行序：

```
chunk 开始
  → kvstream_step_runs：从 block_table 取**全部历史块** → stage 搬 90 GiB
  → 逐层：store（写本 chunk 的 KV）→ attention（内部算 qsa_score → qsa_select → 用 sel 读）
```

`sel` 在 attention 内部才产生，而 stage 在它之前已经搬完了。**鸡生蛋：选择依赖 query，而 query 的选择要读 KV，但我们希望先选择再搬 KV。**

**突破口**：选择只需要 `kv_qsa_bkey`（275 MiB，已常驻）和本 chunk 的 query，**不需要主 KV**。所以选择可以提前到 stage 之前。

## 三、改动清单

### 3.1 把 QSA 提前到 chunk 的 stage 之前

- 位置：`core/kvstream/stage.cpp` 的 `kvstream_enter` 之后、第一次 `kvstage_wait` 之前
- 或者更准确：在 `core/sched/*` 决定本 chunk 的 batch 之后、`kvstream_bound_live` 之前
- 需要：对本 chunk 的每个 query tile 跑 `qsa_score` + `qsa_select`（用常驻 bkey），
  产出 `qsa_sel` / `qsa_nsel`（格式与 attention 现在收到的一致：每行 topk+1 个 block id）

### 3.2 读回选择并生成 stage_runs

- `qsa_sel` 在设备内存：`max_tok × (topk+1)` 个 i32 = 2048 × 513 × 4 ≈ **4.1 MiB/chunk**
- D2H 拷回（异步，与下一 chunk 的 stage 重叠）
- host 侧算 union：2048 行 × 513 个 id 的并集，用 `kvstream_runs()` 现有的段合并逻辑
  （`kStageGapBlocks=16`、`kStageMaxRuns=256` 已经能把它压成少量 range）
- 把 union 装进 `b->stage_runs`（`kvstream_bound_live` 已有的路径）

### 3.3 保持不变的部分

- attention kernel **不动**（它已经按 sel 读）
- residency map / ring 不动（decode 路径不受影响）
- `kv_attn` 的 mirror 不动（仍 2.18 GiB，只是搬得少了）

## 四、预期收益与验证

| 指标 | 当前 | 预期 |
|---|---:|---:|
| 400K 搬运量 | ~90 GiB | union 大小决定；若 5% 则 4.5 GiB |
| 400K 显式等待 | 23.3 s | ~1-2 s |
| 400K TTFT | 88.8 s | **65-68 s（−25%）** |
| 正确性 | — | golden 逐字节 + NIAH 27/27 必须全过 |

**验证顺序**：先用 `RADIANCE_KV_HASH` 对比 stage 的 range 数（应从 1-2 段变成多段小范围），
再用 golden 确认输出不变，最后测 TTFT。

## 五、风险

1. **union 可能很大**：若相邻 token 的选择差异大，union 接近全史，收益归零。
   **必须先测 union 大小**（第一步就是加一段诊断，见 3.2 的 D2H + 统计）。
2. **提前算 QSA 需要 query 的投影**：`qsa_score` 输入是本 chunk 的 q，而 q 由前面的层算出——
   如果 q 依赖前面层的 attention，就不能提前。
   **待查**：`qsa_score` 的输入是 `w.q`（本层 attention 的 query）还是独立投影？
   若是独立的 `qsa_q`（arch 里确有 `m.qsaw.q`），则可提前；若是 attention 的 q，则只能逐层提前，
   收益变成「层内提前」而非「chunk 内提前」。
3. **D2H 同步点**：每 chunk 一次 4.1 MiB 的拷回，若同步等待会引入新开销，需异步 + 双缓冲。

## 六、下一步（按顺序）

1. **查 3.2 的 union 大小**（最高优先级，决定整个二期值不值得）：加诊断，D2H 拷 `qsa_sel`，
   算 union / 全史的比值，打印。**半天。**
2. 查 3.1 的可行性：`qsa_score` 的输入是否独立于前面层。
3. 若 1 和 2 都通过，实现 3.1–3.3，**1-2 天**。
4. 全量回归（golden + NIAH + 400K 阶梯）。