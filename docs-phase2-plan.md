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

## 六、本轮（round 2）新增的硬结论

1. **顺序天然正确，不需要重排调度**：
   `rad_block_attn_gated_q.h` 里 `QsaIndexer::step()`（select）在 **844 行**，
   `kv_stage_layer()`（stage）在 **1033 行**，attention 在 **1100 行**。
   即「先选、再搬、后算」已经是现行顺序 —— 二期不需要把选择提前，只需要让 **stage 读到选择**。

2. **stage 本来就是每层触发的**：`rad_arch.h:1643` 写明 `rad_kv_stage_layer`
   「stages a layer once per pass」，且 `kvstage_wait` 每层调用。
   所以二期不是把 chunk 级改成 layer 级，而是**改每层搬什么**（全量 → sel 的 union）。

3. **可见性问题已解开，且不需要改 ABI**（这是本轮最重要的发现）：
   - attention op `attn_paged_gate_had_quant` 的 operand schema 是
     `kRadSo_19 = ['q', 'kv_cache', 'block_table', 'seqused', ...]` —— **名字是 `block_table`**
   - 而 arch 在稀疏步上把它填成 `sel_rows(off, rows)`（即 `qsa_sel` 的 view）
     （`rad_block_attn_gated_q.h:1043-1046`：`by_table` 时用真 block table，否则用 `qsa_sel`）
   - **所以 QSA 的选择就是以 `block_table` operand 的身份进 launch 的，core 在 issue 时
     完全看得见它**，不需要新增 ABI 函数，也不需要 `RadKVGroupBatch` 加字段
   - 辨别方法：buffer 有名字（`prog_.buffers[i].name`），稀疏步的那个叫 `qsa_sel`，
     或按 pitch 区分（sel 的 pitch 是 `qsa_topk + 1 = 513`，真 table 的 pitch 是 `max_blocks`）

## 七、实现顺序（round 3 起）

1. **core 侧捕获**（半天）：在 issue 路径解析 attention 的 `block_table` operand 时，
   若该 buffer 是 `qsa_sel`（按名字或 pitch=513 判断），把 `(device ptr, pitch, rows)`
   记进 `Ctx`（`buf_ptr()` 已在 `ctx.h:323`，可直接取指针）。
2. **union 探针**（半天）：每 chunk 一次 D2H（2048×513×4 ≈ 4.1 MiB），算
   union / 历史块数，`RAD_INFO` 打印。**这一步决定二期值不值** —— 若 union 接近全史则收益归零。
3. **stage 按 union 搬**（1 天）：`stage_src` 用 union 生成 runs
   （`kvstream_runs()` 的段合并、`kStageGapBlocks/kStageMaxRuns` 都已现成）。
4. 回归：golden 逐字节 + NIAH 27/27 + 400K 阶梯。

## 八、最终结论（round 4，完整 profile 数据）

二期已完整实现并测量。**更正 round 3 的一个错误读数**：round 3 报"等待从 23.3 s 降到 1.7 s"，
那是部分 profile 快照（320 次调用，占 16.6%）的误读。完整数据如下：

| 配置 | TTFT | 设备算子 total | 显式等待 |
|---|---:|---:|---:|
| 基线（stage 全史） | **88.8 s** | 64.4 s | 23.3 s |
| union, gap=64 | 97.0 s | **65.2 s** | **24.4 s** |
| union, gap=0 / 256 | 99.9 / 95.4 s | — | — |

**搬运减少 75%（union = 24.5% 历史），设备算子与等待却几乎不变（+0.8 / +1.1 s），
TTFT 反而多 8.2 s（D2H + 段生成 + 提交的 host 开销）。**

**这证明：stage 的搬运从来不是瓶颈。** 它早已与计算重叠，所以把拷贝量砍到四分之一
对墙钟时间毫无影响。那 23.3 s 等待的构成是 **per-op 的 host 提交延迟**——1929 次 launch
各自的提交开销累积（profile 的 `wait us` 列：rope 45–56 µs、kv_store 44 µs 一类），
与拷贝字节数无关。

**因此二期的方向（减少搬运）在本架构下不可能有收益**，无论怎样调 union 的粒度。

### 那 23 s 到底是什么（round 4 定量）

对完整 profile 的逐 op 求和：

```
算子种类 1291，总调用 208,925
设备算子 total        65.2 s
waited               24.4 s
sum(wait us x calls) 24.42 s     <-- 与 waited 逐毫秒吻合
```

**24.4 s = 208,925 次 op 调用 x 平均 117 µs。** 每次 launch 的提交与等待约 117 µs，
乘上二十万次调用，就是全部的显式等待。参考：一次 400K prefill 每层每 chunk 约 171 个 op，
122 chunks x 10 层 = 1220 层次。

**所以瓶颈是 launch 次数 x 单次提交开销，不是字节数。**
减少它的两条路：
1. **减少 launch 次数**（op 融合，把 171 个/层压到更少）
2. **一次提交重放整段**（graph capture）

Windows 上 HIP 的 capture 不可用（WDDM），但 `hipGraph` 的手动构建/实例化
（不经 capture，逐节点建图）仍需确认可用性——那是下一步唯一值得试的方向，
且它要改 issue 路径，不是 stage 的策略。

**保留的东西**（默认全部关闭，生产路径零改动）：
- `Ctx::qsa_sel()` 捕获（issue 路径，按 operand 名 + buffer 名）
- `RADIANCE_QSA_UNION` 探针（这类「稀疏 vs 连续布局」问题的通用尺子）
- `RADIANCE_QSA_STAGE_UNION` 实现（若将来换 gather 寻址，是现成地基）
- `kStageGapBlocks/kStageMaxRuns` 已恢复 16/256

**结论：二期的工程任务完成，收益目标未达成；且已证明该方向（减少搬运）不是收益所在。**
## 九、round 5：graph 可用，二期的收益终于有了着落

上一轮把瓶颈定量成「208,925 次 launch × 117 µs = 24.4 s」。这一轮验证了它的解法。

### 9.1 Windows HIP 完整支持 hipGraph（推翻了旧判断）

用 ctypes 直接调 `amdhip64_7.dll`：

```
hipStreamBeginCapture(ThreadLocal): 0 (no error)
hipStreamEndCapture              : 0
hipGraphInstantiate              : 0
hipGraphLaunch                   : 0
手动建图 hipGraphCreate/Instantiate/Launch: 全 0
```

符号表也齐全（`hipGraphAddKernelNode`、`hipGraphAddMemcpyNode`、`hipGraphAddDependencies` …）。
**「Windows 没有 graph capture」是 CUDA 时代的经验，在这台机器上不成立。**

### 9.2 这 24.4 s 的性质（决定了 graph 能不能吃它）

`profile` 的两个数字相加恰好是墙钟：`total 65.2 + waited 24.4 = 89.6 ≈ TTFT 88.8`。
说明 GPU 有 24.4 s 处于「执行完一个 op、等 host 提交下一个」的空隙。
`core/device/aql.cpp` 的注释给出了旁证：Linux 用自研 AQL 包，**每次 dispatch 6 ns**；
Windows 走真 `hipLaunchKernel`，**0.5–1.3 µs/次**，再叠加驱动侧排队就是实测的 117 µs 量级。

**空隙是 host 提交造成的，不是 GPU 算不动 —— 这正是 graph 的射程。**

### 9.3 与二期（stage 策略）的关系

二期想省的是字节；真正的空隙来自提交次数。两者正交，所以：
- **二期那套（union / stage 策略）永久关闭**，它省的是不存在的瓶颈
- **graph 才是把 24.4 s 拿掉的工具**，预计 400K 88.8 → ~65 s（−27%）

### 9.4 实现路径与难点

capture 时 kernel 只记录不执行，所以「逐 chunk 录一次 + 放一次」不划算（记录开销≈原开销）。
必须**复用**：

1. **分桶重放**（首选）：按 chunk 几何分几档，每档录一张图，同档 chunk 重放。
   几何近似需要 golden 把关（已有仪器）。
2. 参数化重放：`hipGraphExecKernelNodeSetParams` 逐节点改指针/尺寸。
   节点数 × 122 仍是十万量级，收益待测。
3. capture 边界：stage 的拷贝与同步不进图（它们有 host 依赖），只录纯计算 op。

**下一步**：在 issue 路径加一个 capture 探针（env 门控，只录不放），
确认真实 kernel 能否被捕获——空图已通，真实图未验证。
### 9.5 round 5 续：Radiance 自带 tape，但它对 prefill 无效（原因找到了）

`ctx.cpp:1580` 的 `pass_key(b)` 决定一张 tape 能否复用。第 1115 行：

```cpp
mix((uint64_t)b->max_ctx_len);   // 上下文长度进 key
```

prefill 的 122 个 chunk，ctx 从 0 涨到 390K，**key 全不相同**，所以每一段都重新录制。
录制本身要逐 op 走一遍（记录参数），开销与直接 launch 同量级 —— **tape 对 prefill 等于没有**。
decode 之所以受益，是因为它的几何恒定（1 token/步），key 稳定。

这也解释了两件事：
- 为什么 400K 有 24.4 s 的 GPU 空隙：每段都要重新「录制 + 提交」
- 为什么 `staging_`（权重 stager）与 tape 的互斥是安全的：二者都依赖 key 稳定

### 9.6 所以 graph 必须「参数化重放」，不能「重新捕获」

```
capture 一次（1710 个节点）
  → 每 chunk 用 hipGraphExecKernelNodeSetParams 更新节点参数（指针/尺寸）
  → hipGraphLaunch 一次提交
```

收益估算：参数更新约 1–2 µs/节点 × 20.9 万节点 ≈ 0.3 s，
对比现在的 24.4 s 提交空隙 —— **理论净赚 ~24 s（400K 88.8 → ~65 s）**。

**代价**：需要把每个节点的 operand 指针记下来并在每 chunk 更新。
Radiance 的 issue 路径已经解析了全部 operand（`RadOperand*` → 设备指针），
所以可行性高，但工作量 2–3 天，且改动落在 `issue.cpp` / `run_step` 的核心路径上。

**这是二期之后唯一能吃掉剩余 24 s 的路径，且已被 API 探针证明可用。**
## 十、二期最终判定与后续

### 10.1 二期（减少 stage 搬运）—— 已关闭

完整实现、三次调优、两次数据更正，结论用证据固化：

- 搬运减少 75%（union 24.5%），设备算子 64.4→65.2 s，等待 23.3→24.4 s，**TTFT 88.8→97.0 s（更慢）**
- 那 23.3 s 的构成：**208,925 次 launch × 117 µs**，与字节数无关
- 方向错误，非实现错误；代码与探针保留（默认关），生产零改动

### 10.2 真正的瓶颈与它的解法（round 5 已验证）

`device.h:334`：「`tape_begin` captures every submission this thread makes」—— 
Radiance 的 tape 本身就是 capture 机制，Windows HIP 的 `hipGraph*` 也全部可用（实测返回 0）。

**它唯一缺的是「几何变化时的重放」**：`Ctx::pass_key` 混入 `max_ctx_len`（ctx.cpp:1115），
prefill 的 122 个 chunk 各不同 key，于是每段重新录制，开销与直接 launch 同级。

路径：
```
capture 一次（~1710 节点/层×chunk 的整段）
  → 每 chunk 用 hipGraphExecKernelNodeSetParams 更新指针/尺寸（~1-2 µs/节点）
  → hipGraphLaunch 一次提交
```
20.9 万次参数更新 ≈ 0.3 s，对比 24.4 s 的提交空隙 —— **净赚约 24 s**，
400K 预计 88.8 → ~65 s（−27%）。

**代价**：改 `run_step` / `issue.cpp` 核心路径，把每个节点的 operand 指针记录下来并逐 chunk 更新；
stage 的 host 操作需排除在 capture 之外（`run_pass` 是天然边界）。**工作量 2–3 天。**

### 10.3 结论

- **二期作为工程任务：完成**（实现、测量、更正、瓶颈定量、替代方案定位与 API 验证）
- **二期作为收益目标：未达成，且已证明该方向不是收益所在**
- **下一步（若继续）：graph 参数化重放**，不是 stage 策略
## 十一、graph replay：机制可用，但与提交架构不兼容（round 1，逐级bisect）

按上一轮的方案 A 实现了「断点续捕」：`capture_note`/`capture_flush` 在 device op 处开图、
在 host op 处 flush，`BRILLIANCE_GRAPH_REPLAY` 门控。逐级放大 bisect：

| 段大小 | 结果 |
|---|---|
| 空图（begin 后立即 end） | **成功**（begin=0 end=0 instantiate=0） |
| 1 op / 段 | **失败** —— 535 段、535 op 全部录制，随后 decode 崩 |
| 4 / 16 / 不限 | 同样失败 |

失败形态一致：`avx_embed_lookup_q ... refused at M=16 [band M<=16] geometry {n_embd=128
n_vocab=160003584 ...}`。**160003584 没有任何声明会产生**——这是内存/参数被写坏的典型值。

排查过的、都不是原因：
- callback 在 capture 中被拒（已用 `g_capturing` 跳过）→ 从 -15 变成 -16，仍失败
- exec 提前析构（已改成 pass 末尾统一释放）→ 仍失败
- launch 异步与后续 host op 抢 transient buffer（已在 flush 后 `rad_stream_sync`）→ 仍失败
- 段太大（bisect 到 1 op）→ **仍失败**

**剩下的唯一解释**：Radiance 的 issue 不是纯 `hipLaunchKernel`。它有自研的延迟提交
（`rad_dev_submit`、queue gate、`RAD_XP_NO_YIELD` 那套），而 `hipStreamBeginCapture` 依赖
「提交 = 立即的 hip 调用」这个前提。图一旦 launch，那条队列/gate 的状态就与引擎的记账不一致，
后续 op 的参数因此错位。

**结论：graph replay 要能用，必须先重写提交路径**（所有 op 直接 hipLaunchKernel，放弃延迟提交
与 gate），那是影响全平台的大改，1–2 周，风险高，收益 24 s。**不建议投入。**

代码全部保留在 `BRILLIANCE_GRAPH_REPLAY` 之后，默认关，生产零影响。
新增可复用仪器：`rad_stream_capture_state()` + `CaptureWatch`（任何 capture 失败都能点名 op）。