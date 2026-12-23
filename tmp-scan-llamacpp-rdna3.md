# llama.cpp 主仓 RDNA3/gfx11 扫描报告（自 12-17 起）

> 扫描时间：2026-12-23 晚 | 对象：ggml-org/llama.cpp master | 用途：Brilliance gfx1100 fork（Radiance/Qwen4-35B-A3B）decode/prefill 参考
>
> 结论 TL;DR：窗口内 257 条新提交里真正能启发我们 decode/prefill 的约 6 条，全部集中在 CUDA 侧 kernel 策略与 MoE 调度；RDNA 专属新 kernel 路径 0 条。我们两个上游 PR（#35400 kv_rows、#35514）均未被 review。最值得读的：sparse-tile mask kernel 调优（#32741，RDNA 受益）、#35137 的 draft-buffer 共享 42% decode 回退（我们 fork 可能已带病）、#35241 NaN 行清零（我们 kv 量化有同源坑）。

## 1. Commit log（12-17 起 257 条新提交，筛 HIP/RDNA3/gfx11 相关）

| SHA | 日期 | 内容 | 判决 |
| --- | --- | --- | --- |
| `532f04b` | 12-23 | HIP/CUDA global-memory argsort（#35468）：speculative 采样路径，非 matmul | 不值 — 我们 spec 走自研，排序不是瓶颈 |
| `9eb67f8` | 12-18 | CUDA/HIP sparse-tile fattn mask kernel 调优（#32741）：RDNA2/3/4 开 `sparse flash_attn_tile`，修 sparse spills、去 64-bit index | **值** — 唯一显式 RDNA3 受益的 FA kernel 改动；我们的 QSA/sparse attention 若照抄 tile 结构，spills 修法可直接借 |
| `b068191` | 12-17 | CUDA 避免 J=32 MMQ 寄存器 spills（#31751，RDNA3）：few-warp WMMA 路径的 register pressure 修法 | **值** — 与 fork 的 `mul_mat_q_few_wmma` 同层（WMMA/寄存器压力）；查它的 spill 修法是否适用于我们 RDNA3.0 分支 |
| `7b6f97f` | 12-17 | CUDA indexed bias 进 FA MMA f16 kernel（#33180，全 GPU 含 RDNA3）：bias 索引并入 kernel，省一次 bias 物化 | 不值 — 我们 FA 无独立 bias 物化；#33180 也是 #35080 fatbin 膨胀的元凶（见下） |
| `5079a97` | 12-18 | release 关 Ubuntu ROCm + 回退 HIP 压缩（#35140），undo `42d85ab` 的 GGML_HIP_OFFLOAD_COMPRESS（#35094，为 2.1GB fatbin 过 2GiB PC32 限制而加，12-18 当天加当天回退） | **值（工程信号）** — 上游 fatbin 已 2.1GB/23 target（单 target 81-105MB，#33180 bias_indexed 变体压过 ±2GiB PC32 范围）；我们 gfx1100 fatbin 也接近同类边界，压缩开关是现成旋钮 |
| `20dfac5` | 12-21 | K/V offload 目录改存 mapped file 的 sparse 层（#34174）：kv_offload 路径重写 | 不值 — 我们 400GB KV 全驻留，无 offload |
| `7106eda` | 12-22 | HIP 小 rows 打包进 staged upload chunks（#35322）：upload 批量化 | 不值 — decode 每步单 token，staged upload 收益在 prefill/batch |
| `5c9cd37` | 12-22 | CUDA 软件 UE4M3/F8_E4M3→fp32 decode 优化（#33149）：软件 dequant 路径提速 | 不值 — 我们走 f32/fp8 tensor，非 UE4M3 |
| `8f3abef` | 12-19 | FA 被解析为 disabled 时重建 KV cache（#26460）：修复类 | 不值 — 行为修复，与 kernel 性能无关 |
| `a537382` | 12-18 | 统一 KV 满时 server pause+recompute 请求（#33562）：server 侧 | 不值 — 我们无 server 语义 |
| `58b4833` | 12-21 | 删 DFlash2 冗余 copy/repeat（#35371）：DFlash2 块内清理 | **值（参考）** — dflash2 结构对照；我们 `rad_block_dflash2.h` 若也有可省的 repeat/copy 可顺手删 |
| `eb5ae10` | 12-20 | DFlash feature buffer 访问检查 draft devices（#35226） | 不值 — 多设备边界检查 |
| `841b0c2` | 12-22 | `--moe-cache-fit` 纳入 DFlash draft contexts + draft ubatch（#35189） | 不值 — moe-cache-fit 调度器参数，我们不跑该路径 |
| `cf11ccf` | 12-21 | MoE Cache Warmup（#35301，`LLAMA_MOE_CACHE_WARMUP=0` 可关，改善 E2E TTFT） | **值（方向）** — 冷启 warmup 思想；我们 prefill TTFT 也可用同法预热 MoE 权重/索引 |
| `000778b` | 12-18 | moe-cache：experts 固定后才决定 in-graph lookup（#34577） | 不值 — 调度顺序细节，上游 MoE cache 体系 |
| `2cd6e67` | 12-22 | CUDA mma data layout for dp4a MMQ（#35431）：大重构，新增 `quantize-unpack.cuh`、`mmq-load-tiles.cuh`，删 GGML_HIP_NO_MFMA；`mmq-few.cu` 只换 include | 不值 — dp4a/mma layout 是 CUDA 侧；mmq-few 无 RDNA 语义变化 |
| `223a76a` | 12-21 | CUDA 极小 K 的 mul_mat 路径（#35314，`mm-small-k.cu`：K≤8、M≤16，为 NemoChonk hyper-connection K=3） | 不值 — 我们的 GEMM 最小 K 远大于 8 |
| `fc811ba` | 12-19 | CUDA few-row MMQ for MXFP4（#34768） | 不值 — MXFP4 专属，我们 Q4_K/fp8 |
| `50e24fd` | 12-19 | Vulkan scalar flash_attn 优化 AMD RDNA（#34153） | 不值 — Vulkan 路径，非 HIP |
| `50f577f42` | 12-23 | Vulkan mul_mat_vec 大 workgroup 8/16-bit weights on AMD RDNA3（#35000） | 不值 — Vulkan 侧；但证明 RDNA3 用户基数大，同类思想已在 HIP #34999 排队（见 PR） |

其余 ~177 条为 CUDA/CPU/Vulkan/前端/CI 改动，无 RDNA 语义（含 #35431 配套、DFlash2 清理、server API 等，已在上表或判负）。

## 2. Open PRs（HIP/RDNA3/gfx11/qwen4/moe/spec 相关）

| PR | 状态 | 内容 | 判决 |
| --- | --- | --- | --- |
| **#35400** | open，1 comment，0 review comments，1 commit | **kv_rows flash attention on RDNA3 and RDNA4**（clarkbox，12-21）：R9700 gfx1201 实测 Qwen4-35B-A3B Q4_K_M，tg65536 +17.77%（58.82→69.27 t/s）、tg16384 +2.12%、tg128 −0.86%、pp 近中性；PPL c=4096 7.3907→7.4055（MMA）；gfx1201 use_kv_rows kernel 102 个（#33992 是 334 个），.text 25.7MB vs master 15.8MB；FLASH_ATTN_EXT 4876 pass/0 fail | **我们的 PR，已覆盖但未被 review** — 等 review；数字漂亮（长上下文 decode 收益最大），若合入对 gfx1100 同构硬件大概率有效 |
| **#35514** | open，0 comments，head `283a83a1` | CPU `GGML_OP_LIGHTNING_INDEXER` tiled FP32 simd_gemm（ex25，12-22）：EPYC 73F3 上 f16 nb=512 提速 13.68×、q8_0 4.77×；321/321 tests | 不值 — CPU 专属 op（qwen4exp 的 lightning indexer），我们全 GPU 执行 |
| #35487 | open，12-22 | CUDA D512 WMMA FA prefill on gfx1200（RX 9060 XT，Gemma 4 31B）：启用 `<512,512,4,8>` spec（Q8_0 K/V 8:1 GQA），gate ≥64 query tokens | 不值 — gfx1200 专属；但「decode 不动、只改 prefill kernel」的分层思想可参考 |
| #35499 | open，12-17 | HIP 4 warps in MMVQ for few-row matrices on RDNA3.5（#34999）：复用 halve_iters 模板旗标，无新 kernel 实例；gfx1151 实测 tg128 +1.3% | 不值 — RDNA3.5 专属且收益小；但「模板参数复用而非新 kernel 实例」的省代码手法好 |
| #35041 | open，12-17，1 cmt | HIP pad GQA 6 to 8 columns for small batches at long context on RDNA3.5：≤8 query tokens、≥8 KV heads、≥32768 KV cells、no sinks；gfx1151 4712/4712 | 不值 — 8 头 GQA 专属（我们 Qwen4 头数不同）；但「小 batch 长上下文补齐到 tile 宽」思想与我们 QSA 相关 |
| #35048 | open，12-17 | CUDA graph node props 不比较 source types → f16→bf16 同地址换权重后旧图回放（**结果错误**，7900 XTX 可复现） | **值（隐患）** — 同族图复用 bug 若我们也有 graph 缓存，检查 type 维度是否参与比对 |
| #35512 | open，12-22 | CUDA overlap MoE shared expert with in-graph cache fills：cache_fill/host_call 走 side stream，shared expert 串行在 PCIe 传输后；`ggml_cuda_internal_async_reorder` | **值（方向）** — shared expert 与 cache fill 重叠，对我们 A3B 的 decode 有参考价值 |
| #35594 | open，12-22 | HIP reuse NVFP4 weight decoding across unrolled MMVQ columns | 不值 — NVFP4 专属（body 未取，rate limit） |
| #35672 | open，12-23 | ggml-hip GGML_HIP_EXPORT_METRICS 旗标进实际编译 | 不值 — 度量旗标修复（body 未取） |
| #35503 | open，12-22 | spec optional full-block draft geometry for DFlash2 | 不值 — DFlash2 几何选项，与上游 spec 体系绑定 |
| #35642 | open，12-23 | gather DFlash target features on target device | 不值 — 多设备 DFlash |
| #35646 | open，12-23 | moe-cache ClassLRU 按层访问计数加权 | 不值 — 上游 moe-cache 淘汰策略 |
| #35518 | open，12-22 | skip startup mmap prefetch when MoE experts host-resident | 不值 — 启动路径 |
| #35563 | open，12-22 | per-layer MoE expert_used overrides | 不值 — 调度旗标 |
| #35568 | open，12-22 | server crash fix draftless speculation | 不值 — server 崩溃修复 |

## 3. 新 Issues（RDNA3/gfx1100 相关）

| Issue | 状态 | 内容 | 判决 |
| --- | --- | --- | --- |
| **#35137** | open，3 cmt，12-18 | [ROCm] PR #34202（`d316259b1` "share compute buffers of draft context with target"）造成 decode 42% 回退：2× 7900 XTX 82.1→47.6 t/s，MTP n-max 2，Qwen3-VL 27B Q5_K_S；last good `b13335`，bad `b13338`+；env ROCm 7.2.1 tensor-split 24,16 | **值（最高优先核查）** — `d316259b1`（12-15）在 fork base 之前，**我们可能已带此回退**；若确认，draft buffer 共享是我们 decode 的现成优化点（共享 vs 分离 compute buffer 的取舍） |
| #35533 | open，2 cmt，12-22 | Qwen4-35B-A3B Q6_K_XL + engram + `--split-mode tensor` 双 7900 XTX 加载极慢（build 13559/`6a72ead81`，327680 ctx，draft-mtp n-max 3，lazy-mode） | 不值 — 加载路径问题，非 kernel；但与我们的双卡拓扑同款，留意修复 |
| #35126 | open，12-18 | Feature: HIP MMQ for Q6_K at all batch sizes on RDNA3.5（gfx1151 pp512 +10.8%） | 不值 — Q6_K + RDNA3.5；但「MMQ 覆盖全部 batch size」思想适用于我们 few-row 场景 |
| #34958 | open，12-17，2 cmt | Feature: QSA K/V row list group size per device（890M 实测 2 tokens/list 最快，32k+ 提速 10-14%） | **值** — 直接对应我们 QSA：group size 应做成 per-device 可调而非 `qwen4exp.cpp` 常量；890M 数据说明小显存机型收益大 |
| #34999 | open，12-17，1 cmt | Feature: Vulkan larger mul_mat_vec workgroups on AMD RDNA3 → 已 merge 为 #35000/`50f577f42` | 已覆盖（上游已合） |
| #35241 | open，12-19，1 cmt | 量化 KV 把 NaN 行变 0：q8_0 CUDA、q4_0/q5_0 CUDA+CPU；q8_0 CPU 保留 NaN；上游错误被 mask | **值** — 我们 kv 量化（q8_0/q4_0）同源坑：NaN 检测依赖 mask，量化后失效；若我们出现 NaN 定位困难可借其复现路径 |
| #35080 | closed，12-18 | ROCm link fail R_X86_64_PC32 out of range（#33180 后 fatbin 2.1GB）→ #35094 压缩修复 → #35140 改关 Ubuntu ROCm release | 已关闭 — 工程记录见上表 `5079a97` |
| #35661 | open，12-23 | Vulkan device lost on Qwen3.8/3.5/4 hybrid-MoE（RTX 4090 D，非 AMD） | 不值 — NVIDIA |

## 4. llama-bench 新数据（7900 XTX 档）

- **无人在 7900 XTX 贴 Qwen4-35B-A3B 同档 llama-bench**。最接近的三组：
  - #35400（我们自己的 PR）：**R9700 gfx1201**（RDNA4，非 XTX）Qwen4-35B-A3B Q4_K_M 全表（见 §2）——与 7900 XTX 同为 CDNA3/wave64 系，数字最可参考。
  - #35137：2× 7900 XTX Qwen3-VL 27B（非 Qwen4 档）82.1→47.6 t/s。
  - #34999：gfx1151 Qwen4-35B-A3B Q8_0 tg128 50.95→51.61 t/s。
- #35533（Qwen4-35B-A3B Q6_K_XL 双 XTX）只报加载慢，无 t/s 表。

## 5. 判负表（扫到但判负，防止下次重复扫）

| 项 | 判负理由 |
| --- | --- |
| #35514 CPU lightning indexer | CPU op，我们全 GPU |
| #35487 D512 WMMA FA prefill | gfx1200 专属（RX 9060 XT） |
| #35499/#35041 RDNA3.5 MMVQ/pad | gfx1151 专属，收益 1-3% |
| #35594 NVFP4 MMVQ | NVFP4 专属 |
| #35503/#35642/#35568 DFlash2/spec 族 | 绑定上游 DFlash2/spec 体系 |
| #35646/#35518/#35563/#35301 moe-cache 族 | 上游 MoE cache/启动路径专属（#35301 方向除外） |
| 2cd6e67/fc811ba/223a76a/5c9cd37/532f04b/7106eda | CUDA/软件路径细节，无 RDNA 语义或形状不匹配 |
| 20dfac5/a537382/8f3abef/eb5ae10/841b0c2 | offload/server/边界检查类 |
| 50e24fd/50f577f42 | Vulkan 路径（RDNA3 受益但非 HIP） |
| 7b6f97f（#33180 indexed bias） | bias 物化我们已有，且是 fatbin 膨胀元凶 |
| RDNA 专属新 kernel 路径（wmma/atomics） | **窗口内 0 条新增**——RDNA3 改动全在共享 CUDA 路径里捎带 |

## 6. 给 lead 的行动建议

1. **核查 #35137 回退是否命中我们**：`d316259b1` 在 fork base（20dfac5）之前，跑一次 decode t/s 对照；若 42% 回退成立，draft compute buffer 共享策略是 decode 头号优化点。
2. **#32741（9eb67f8）sparse mask kernel 调优**：唯一 RDNA3 显式受益项，读其 spills 修法是否可移植到我们的 QSA/sparse attention。
3. **#34958 QSA row-list group size**：把它从常量改成 per-device 可调，890M 数据（2 tokens/list 最快）就是现成实验设计。
4. **等 #35400 review**：数字最完整（tg65536 +17.77%），合入即受益；可考虑在 PR 里补 7900 XTX/gfx1100 一组实测增强说服力。
5. **fatbin 压缩旋钮**（#35140 回退的 GGML_HIP_OFFLOAD_COMPRESS）：若我们 RDNA3 编译也逼近 2GiB 边界，可直接启用。
6. **#35241 NaN→0 坑**：kv 量化 q4_0/q8_0 路径检查 NaN 检测是否被 mask。

*扫描来源：GitHub API commits（257 条，12-17 00:33 起）、issues/PRs（search + REST，200 open PRs 两页）、PR #35514/#35400 全文。API 限速期间 #35594/#35672 body 未取（标题已记）。*