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

## 六、本轮（round 2）新增的三条硬结论

1. **顺序天然正确，不需要重排调度**：
   `rad_block_attn_gated_q.h` 里 `QsaIndexer::step()`（select）在 **844 行**，
   `kv_stage_layer()`（stage）在 **1033 行**，attention 在 **1100 行**。
   即「先选、再搬、后算」已经是现行顺序 —— 二期不需要把选择提前，只需要让 **stage 读到选择**。
   这比上一轮的评估乐观：省掉了「重排 chunk 执行序」这个最大风险项。

2. **stage 本来就是每层触发的**：`rad_arch.h:1643` 写明 `rad_kv_stage_layer`
   「stages a layer once per pass」，且 `kvstage_wait` 每层调用。
   所以二期不是把 chunk 级改成 layer 级，而是**改每层搬什么**（全量 → sel 的 union）。

3. **唯一的真障碍是可见性**，不是算法：
   - `RadKVGroupBatch`（`abi/rad_runtime.h:57`）只有 `block_table`，**没有 `qsa_sel`**
   - `rad_buf` 是不透明句柄，`abi/rad_builder.h` 里**没有任何函数能把它解析成设备指针**
   - `brow_slice()` 返回 `RadOperand`（buffer id + offset + rows），也拿不到指针
   因此 core 无法读到 arch 的选择结果。**必须在 core 的 issue 路径上加一层**：
   op 的 schema 已按名字标注了 `qsa_sel` 参数（`rad_op_schemas.h:1004`），
   core 可以在 issue 时认出它、解析出设备 buffer，做 D2H 并算 union。

## 七、修订后的实现顺序（round 3 起）

1. **core 侧的 sel 可见性**（半天）：在 issue 路径上按 op 参数名认出 `qsa_sel`，
   记录 `(buffer, pitch, rows)` 到 Ctx，供 kvstream 读。
2. **union 探针**（半天）：每个 prefill chunk 做一次 D2H（4.1 MiB），算 union / 全史，
   `RAD_INFO` 打印。**这一步决定二期值不值得做** —— 若 union 接近全史则收益归零。
3. **stage 按 union 搬**（1 天）：`stage_src` 用 union 生成 runs（`kvstream_runs` 的段合并已现成）。
4. 回归：golden 逐字节 + NIAH 27/27 + 400K 阶梯。

## 八、若 union 很大的退路

- 只对 **decode** 用全窗 ring（decode 的 sel 是单 token，union 就是 512 块），
  已被 `kv-resident 409600` 的 VRAM 拒绝（差 1.28 GiB），但在 256K 窗口下可行
- 或接受现状：64.4 s 计算 + 23.3 s 搬运，已是这台机器的当前最优