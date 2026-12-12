# 三个候选优化的最小系统实测（2026-12-12）

> 目的：在动 E2E 之前，用独立 microbenchmark 判断每个方向值不值得做。
> 源码：`D:\software\radiance-qwen4\probe\{union_bench,moe_bench,launch_bench}.cpp`
> 编译：`hipcc --offload-arch=gfx1100 -O3`（ROCm 6.4.50101，clang 20）
> 硬件：RX 7900 XTX / gfx1100 / 48 CU / USB4 外接

## 被测形态（Qwen4-35B-A3B 的真实形状）

| 量 | 值 | 出处 |
|---|---|---|
| 层结构 | 40 层 = 30 GDN + 10 QSA | [模型说明](https://github.com/flitai-io/gpuworks) |
| 专家 | 256 选 8（含 1 共享） | 同上 |
| QSA head_dim | 256，G=8 | 同上 + `rad_arch.h` |
| QSA page | 4 token/block | `docs/QSA.md` |
| chunk | 2048 token | `max-num-batched-tokens` |
| chunk 的 selection union | **512 块**（= topk） | 本轮 `RADIANCE_KSA_UNION` 实测 |
| 每专家 token 数 | 2048 × 8 / 256 ≈ 64 | 推导 |
| 专家宽度 I | 128 | 模型配置 |

## 一、tile-union attention：**2.83×**（值得做）

当前实现是「每 token 一行、各自 gather 选中的块」（`op_attn_gq` 的 `q_len=1`）。
SGLang [PR #56426](https://github.com/sgl-project/sglang/pull/56426) 把这种形态称为
**single-query-per-CTA bandwidth wall**，改为同一 tile 的多个 query 共享一次 gather。

| 实现 | ms/iter | checksum |
|---|---:|---:|
| A：每 query 一行独立 gather（当前） | 12.105 | -2365.7683 |
| **B：8 row 共享 gather（warp-per-row）** | **4.278** | -2365.7682 |
| **A/B** | **2.83×** | 一致（浮点误差内） |

**比 SGLang 在 SM120 上的 2.3× 更高**，因为我们的 union 只有 512 块（他们 topk 2051），
共享率更高。

### 一个必须记住的失败版本

第一版 B 把 8 个 row 放在 256 线程里**串行循环**，结果 **比 A 慢 18%**（14.6 vs 12.5 ms）：
每次 reduce 都让 8 个 row 一起等同一个 block barrier，串行化把共享的收益吃光。
**改成 warp-per-row（8 warp 并行 + `__shfl_down` 级 reduce）才有 2.83×。**

### 折算 E2E

attention 占 400K prefill 的 22.6%（`attn_paged_gate_had_quant` 15.3% + `qsa_score` 7.3%）：

```
节省 = 22.6% × (1 - 1/2.83) = 14.6%
400K: 88.8 s → ~75.8 s
```

## 二、MoE GEMM tile 大小：**32-row 次优 12~21%**（值得改，但需更真实的内核验证）

| M（每专家 token） | MT=4 | MT=8 | MT=16 | **MT=32（当前）** | 32 的劣势 |
|---:|---:|---:|---:|---:|---:|
| 16 | 0.122 | 0.086 | **0.051** | 0.052 | +2% |
| 32 | 0.050 | 0.050 | **0.048** | 0.054 | **+12.5%** |
| 64 | 0.049 | **0.047** | 0.048 | 0.055 | **+17%** |
| 128 | **0.054** | 0.058 | 0.059 | 0.058 | +7% |
| 256 | **0.072** | 0.072 | 0.072 | 0.087 | **+21%** |
| 512 | 0.114 | **0.113** | 0.122 | 0.123 | +8.8% |

（单位 ms；K=H=2048，N=I=128，float）

**MT=32 在每一个 M 下都不是最优。** 我们实际是 M≈64，MT=8 比 MT=32 快 17%。

**保留意见**：这是「每线程 16 输出、无 LDS、无 WMMA」的简化 GEMM，**不能直接等同于
`r3dh_moe_gemm_q.hip` 的 32-row 实现**（后者有 WMMA + LDS + run map + 跳过未覆盖 tile）。
它证明的是**tile 大小是杠杆**，不是「改成 8 就一定快 17%」。进 E2E 前需要在该内核上做真实 A/B。

折算 E2E 约 **−3.5%**（MoE 占 23.4%）。

## 三、launch 持久化：**上限 0.48 s（0.5%），放弃**

| 测量 | 结果 |
|---|---:|
| 2000 次 tiny launch | 4.779 ms |
| 一次 launch + 内部循环 | 0.203 ms |
| **提交开销** | **2.288 µs/launch** |
| 外推到 208,925 次 launch | **0.48 s** |

**这推翻了我们之前的判断**：那个 24.4 s 的 `waited` **不是 launch 提交开销**。
launch 只要 2.3 µs，208,925 次合计 0.48 s。

所以 AMD 在 MI350 上「12 个持久 launch 换 30% decode」那条路（monokernel），
在我们这里的上限是 **0.5%**——**不做。**

## 四、由此产生的悬案：24.4 s 是什么

现在的排除清单：

- 不是 launch 提交：**0.48 s**（本轮实测）
- 不是搬运带宽：搬运减 75%（union staging）后 TTFT **无变化**，甚至 +8%（早期轮次）
- 不是 capture 相关（全部代码默认关）

而 profile 里 `sum(wait_us × calls) = 24.42 s` 与 `waited 24.4 s` **精确吻合**，
平均每次调用 117 µs —— **是 launch 开销（2.3 µs）的 50 倍**。

最大可能：**那是 kernel 执行时间被 profile 记进了 wait**（profile 在每次 op 后同步计时），
即与 `total 65.2 s` 重复。要定论需要一次不带 `profile-ops` 的细粒度 wall-clock 测量。

**这个悬案不影响上面三个结论**，但它意味着「prefill 的 88.8 s 里有 24.4 s 是浪费」这个
前提可能本身是错的——如果那 24.4 s 是真在算，那 prefill 的算力利用率其实接近满。

## 五、结论与优先级

| 方向 | 实测收益 | E2E 预期 | 工作量 | 决定 |
|---|---|---:|---|---|
| **tile-union attention** | **2.83×** 算子 | **−14.6%** | 数周 | **做** |
| **MoE tile 调优** | 12–21% 内核 | −3.5% | 天级 | **先做**（便宜） |
| launch 持久化 | 0.48 s 总量 | −0.5% | 数周 | **放弃** |
## 六、E2E 实测：MoE tile 改动（方向 2）——**无收益，已回滚**

microbenchmark 之后做了真实 A/B，因为简化 GEMM 的 tile 语义与引擎不符：

- 改动：`libr3d/r3dh_moe_gemm_q.hip` 的 `constexpr long long kPrefillRows = 32` → `16`
- 编译：通过；起服：正常；**golden 393/393/393（正确）**
- E2E（370K 单测，346,443 tok，n=3）：

| kPrefillRows | TTFT 中位 | prefill tok/s |
|---:|---:|---:|
| **32（原值）** | **79.3 s** | 4,366 |
| 16 | 79.7 s | 4,350 |
| 差异 | **+0.5%（更慢）** | −0.4% |

**结论：MoE tile 不是瓶颈，已恢复 32。**

### 为什么 microbenchmark 的结论没有兑现

微基准里 MT=8 比 MT=32 快 17%，但引擎的实现与微基准不是同一回事：

1. **`kAlignRows = 64`** 已经是针对我们的 M≈64 做的优化（注释写明：2048 chunk 的 run 平均 40 行，
   32 时多数 run 跨两个 block 且尾部填死行，64 时多数一个 block、wave 跳过死 tile）
2. 真实内核有 **WMMA + 双缓冲 LDS + run map + 逐 wave 跳过未覆盖 tile**
3. `kPrefillRows` 只控制「对齐 prefill grid」的行数，不是微基准里那个「block 覆盖多少行」

**教训**：microbenchmark 只能证伪/证实「某个量是杠杆」，不能替代引擎内的真实 A/B。
这一条已记入上面的方向 2 结论里。
## 七、i4r 版 tile-union 探针：**2.99×，checksum 一致**（方向 1 的关键补证）

float 版的 2.83× 不可直接采信：引擎用的是 **i4r** 缓存，行是 `head_dim + 4 = 260` 字节，
读一行要 nibble 解包 + scale + **256 点反向 Walsh-Hadamard**（1024 次加法，比它喂的
256 次乘加还贵）。所以 decode 可能才是主成本，而它能否被共享决定了收益。

源码 `probe/union_i4r_bench.cpp`（float 版是 `union_bench.cpp`）。

| 实现 | ms/iter | checksum |
|---|---:|---:|
| A：每 query 一行，自己解码 | 23.816 | **0.5086** |
| **B：8 row 共享，整块解码一次进 LDS** | **7.972** | **0.5086** |
| **A/B** | **2.99×** | 完全一致 |

**比 float 版的 2.83× 更高**，符合预期：i4r 把「读 + 解包 + WHT」变成了比 dot 更重的活，
而 B 把整块的解码做一次给 8 行复用（`kBlockTok` 个 token 的 K 和 V 各解一次）。

### 又一个 81 倍的实现陷阱

第一版 `inv_wht` 让 **256 个线程各自跑完整 WHT**（同一块 LDS，数据竞争 + 256 倍重复）：
**1936 ms/iter**。改成协作式（32 lane 各管若干蝶形、每 pass 一次 barrier）后 **23.8 ms/iter**。
**如果只看第一版的数字，这个方向会被误判为「不可行」。**

### 对 E2E 的影响

- attention 占 400K prefill 的 22.6%，2.99× → **省 15.2%**
- 400K: 88.8 s → **~75.3 s**
- 关键剩余风险：真实 kernel 还有 **QSA 的 indexer 选择、rotary、gate、split-KV merge**，
  探针只建模了「块 gather + 解码 + dot/V 累加」这一段
## 八、为什么我们的 prefill 会退化成「每行一个 query」——tile-union 要修的正是这个

这一条解释了方向 ① 的收益为什么成立，也说明了它的实现落点。

### 事实

| 项 | 值 | 出处 |
|---|---|---|
| 存在 prefill 的 i4r 内核 | `cAttnPrefillH256G8Bs4I4r` | `libr3d/r3d_rows.cpp:1107` |
| 它按 BQ 个 query 共享 K/V | `BQ = (NWARPS * 16) / GQA` | `r3d_attn_prefill_h256.hip:1008` |
| **但运行时的 prefill 用的是 decode 内核** | `attn_paged_gate_had_quant -> attn_decode_ghq_h256_gqa8_bs4_i4r` | profile 实测 |

### 原因

`arch/common/rad_block_attn_gated_q.h` 里，稀疏步（`sparse` 为真）走的是融合 op
`op_attn_gq`（`attn_paged_gate_had_quant`），而它的 `q_len` **硬编码为 1**：

```
RAD_PARAMS(RAD_INT("q_len", 1), ...)     // 每行一个 (token, head)
```

**为什么不能用 prefill 内核的 BQ 共享**：prefill 内核的共享前提是「同一个 workgroup 的
BQ 个 query 读**同一段** K/V」。QSA 稀疏化之后，**每行选中的块集合不同**，共享前提消失，
于是 arch 只能退到「每行一个 token」的形态。

**这就是 SGLang 说的 `single-query-per-CTA bandwidth wall` 的成因**，在他们那里是
「每 CTA 1 个 query token，各自 gather topk=2051」。

### 因此 tile-union 的收益比探针估计的更高

探针只测了「共享 gather + 解码」。真实情况还多一层：**它同时恢复了 prefill 内核本来就有、
但在 QSA 稀疏下失效的 BQ 共享。**

### 实现落点

两条路，工作量差别很大：

1. **给 `op_attn_gq` 加 tile-union**（改动面在 libr3d 的 decode-ghq 内核 + arch 的 launch 形状）
   —— 探针验证的就是这条路的算法
2. 让 prefill 回到 `attn_paged`（BQ 共享）+ 把 gate 拆成独立 op
   —— 但 QSA 的「每行块不同」仍在，BQ 共享的前提还是缺，必须先把块并集做出来

两条路最终都要「**块并集 + 多 query 分块共享**」，区别只是从哪个内核长出来。