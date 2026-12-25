# Strata-rdna3 调研报告 — 对 Radiance fork（gfx1100）的可搬性判决

- 日期：2026-12-25 ｜ 调研代理：strata-rdna3-dig
- 上游：`nicejunjie/Strata-rdna3`，本地克隆 `E:\software\Strata-rdna3` HEAD `4e9c6a8a`，**behind origin/main 127 提交**（origin tip `ad11c0af`）。
- 方法：`git fetch` 后 `git log 4e9c6a8a..origin/main`（128 行，`_strata-dig-log.txt`）；81 个实质提交（非 README/merge，diffstat 见 `_strata-stats.txt`）逐条分类，重点提交读 diff（`_x_*.txt` 8 份 + `_x_batch2.txt` 12 份）；GitHub open PRs 5 条（`_gh_prs.json`，issues 端点限流未取）；`rdna3-moe-tuning` 克隆 fetch（HEAD `4b5c7f3` behind 8）+ LOG.md/results.jsonl 全量（`_tune_LOG.md` == origin/main LOG.md 1302 行）。
- 判决框架：我们的形态 = Windows + clang、Qwen4-35B-A3B IQR u4、256 选 8、hidden 2048、**全驻留**（专家 16.40 GiB）、DFlash2 drafter（42.5%）、400K 上下文、decode MEDIAN 225 tok/s、prefill 算力受限。他们的形态 = Linux/ROCm/HIP、UD-IQ4_XS/IQ3_XXS/Q4_K_M/Q8_K_XL、--batch 槽位 + TP 双卡 + PCIe 流式 + CPU 专家缓存、MTP/DFlash2/DMTP5、1M 上下文。**同卡（7900 XTX）、同模型尺寸**（`L.n_embd == 2048 && L.n_ff == 512`，256 专家/层，见 `src/kernels/cuda/iq_kernels.cu:4756`）——这是可搬性的根基；差异在 OS/量化/驻留形态/批处理。

---

## ① 127 提交里的实质变更清单（81 个非 README/merge，按主题分组）

### A. 批量/多流服务器调度（--batch 槽位、TP、PCIe 流式）——约 30 提交
| sha | 内容 | 锚点 |
|---|---|---|
| `e820396b` | PR54：`STRATA_DECODE_FIRST_MS` 有界自适应 decode 前置（长批读前先跑 decode） | `include/strata/program/batch_read.hpp:16`（`struct DecodePace`）、`src/program/generate.cpp:20136-20148` |
| `b72abdc5` | PR55：交互单卡批读时限前缀分块 | `include/strata/program/batch_read.hpp:87`（`interactive_piece`） |
| `e5cd3ce2` | PR56：`STRATA_HIP_OVERLAP` 守卫式 HIP prefill 与批 decode 分流（仅 Linux） | `include/strata/program/batch_read.hpp:105`（`stable_misses`） |
| `a6c75bcb` | PR55 简化：切块与是否流式无关（确定性原则） | 同上 `:87` |
| `d353f0a2` `d352c41a` `96dd2499` `f238e64d` | 服务器槽位准入/penalty 独跑/按 prompt 取请求/取消读修复 | `src/program/generate.cpp` |
| `45ece1f8` `0a783201` `698c1b7e` `e082365e` `61fbd4a6` `50df2677` | 槽位 drafter 开关、宽松捕获模式修「garbling」、捕获重试、token -1 故障、启动期分配 | `src/core/dflash2.cpp:1567-1569`、`src/program/generate.cpp:11013` |
| `08c164cf` `4fb4b667` `9f65ae21` `6486257b` `4e20cb8c` `eb771433` `d8df42f5` `42b0d943` `b4ee0dff` `ec462808` `086a1953` `5986d7e0` `8c686cb3` `1981ad85` `b972053c` | 9..16 行批窗/融合 route+shared/hc read/流式槽位降级/系统提示共享 | `src/core/verify.cpp`、`src/program/generate.cpp` |
| `42ef0c23` | **批窗 top-k 跟随窗口自身位置**（`b_deep_`、`kTopkSmallCells=135000`；135,168 格外的槽位丢上下文） | `include/strata/kernels/qsa_select.hpp:95`、`src/core/verify.cpp:5643,6031`、`src/kernels/cuda/qsa_select.cu:2803` |

### B. TP 双卡集群——约 16 提交
`0503a4c9`（多流批处理主体，+2958 行）、`4e652f58`（TP 对 --batch，+2375 行）、`65902960` `e263484d`（TP prompt read 分块下限）、`6c8e5d2c` `8397df84` `43a3b424` `9d534e8a` `7f591959` `247803da` `0dca14e6` `8b67c0cd` `29ab4f27` `552c9b9f` `74c437a2` `2a0cd2f4`（split-ring/K/V 借槽/交接/丢失专家环/TP K/V 常驻 128K）。

### C. Qwen4 量化支持（同模型尺寸！）——约 14 提交
| sha | 内容 | 锚点 |
|---|---|---|
| `91692a35` `8a03c7ad` `b69cf817` `2c4b56c4` `be4c6943` `6c213d48` `f8a1c396` | UD-Q8_K_XL / Q6_K 支持 + CPU miss 行（GPU 序、位一致） | `src/kernels/cuda/native_bf16.cu`、CPU 池 |
| `8608ca0a` | **Q8_0 布局 MMQ dot k01 循环 roll**：clang 22 全展开把 4 次迭代的 load 提升 → gfx1100 溢出（IQ4_XS J=128：256 VGPR + 213 spill、856 B scratch/lane）；roll 后 237 VGPR 无溢出；1 卡 IQ4 19.5K prefill **4452→6184 tok/s** | `CMakeLists.txt:1968-1969`（overlay）、`cmake/strata_ggml_tq_overlay.cmmake` |
| `39f2e5d4` | 所有 MMQ 实例从 overlay 编译（IQ3_XXS/IQ3_S 也得 roll dot）：1 卡 IQ3 prefill +36..49%，J=128 spill 222-225→0-37；只 roll 该 dot（roll Q8_1/Q6_K 等反而丢 0.4-2%） | `CMakeLists.txt:2017,2211`（条件改为 `EXISTS .../mmq-instance-${_t}.cu`） |
| `c0f404ab` | **q4f Q4_K 专家 down 单发射路径**（UD-IQ4_XS：IQ4_XS gate/up + Q4_K down）：IQ4 1 卡 solo 347→372，TP solo 508→545，TP C9 607→648 | `src/kernels/cuda/iq_kernels.cu:4747-4756`（`kQ4fQ4kDown`、`cap_groups <= q4f_max`、`L.n_embd == 2048 && L.n_ff == 512`） |
| `443409bd` | **融合 FP16 成对 kernel 吃 UD-IQ4_XS/IQ3_XXS**（Q4_K/IQ3_S/IQ4_XS down）：IQ4 TP prefill +15..81%、IQ4 1 卡 +11..48%、IQ3 +25..94%/+13..43%；KL vs BF16 噪声内 | `src/prefill/moe_fused_iq.cu:131`（`iq_sb_down`）、`:1482` |
| `418f08f4` | UD-IQ4_XS/UD-IQ3_XXS 全批尺寸精确：`rdna_kq_mmvq2` kExactCols=true（1-3 列曾走 wave kernel，solo≠batched） | `src/kernels/cuda/`（mmvq2） |
| `d759a296` `1149a178` | mapped BF16 GEMV 4 行/块（L2 受限 ~360 GB/s 修复）+ `STRATA_BF16_ROWS_ALL` | `src/kernels/cuda/native_bf16.cu:260,628-631,726` |

### D. DFlash2/MTP drafter——约 8 提交
| sha | 内容 | 锚点 |
|---|---|---|
| `8565bdd2` | **DFlash2 draft head prefix 200000→131072 行**（draft 1.60→1.40 ms/轮 EN/code，zh 1.60→1.56，10 语言无回退，回复位一致；98,304 行更快但 zh 1.71）+ `STRATA_DF2_RING`（默认关，VRAM 挤专家） | `src/core/dflash2.cpp:427-436`（`kDf2HeadRows = 131072`）、`include/strata/core/dflash2.hpp:242`（`struct Ring`） |
| `16f51007` | MTP 窗口 greedy pick 走多块 `q4_argmax_nf`（位一致）：13.1→5.4 µs @64K、30.9→6.5 µs @248K；draft 图走 OwnDispatch | `src/core/mtp.cpp:1495-1503`、`include/strata/core/mtp.hpp:279` |
| `6b614ec9` | **默认开满卡队列槽**（`GPU_MAX_HW_QUEUES`→num_cp_queues，XTX=8）+ 流注册表探测共享队列；修单卡 Q4 MTP hang（verify 窗在 host flag 上自旋、排在同队列的工作后面）；MTP prio 回 gfx12 | `include/strata/hip_compat/cuda_runtime.h:263` |
| `6c2f3f45` | kfdq：自家队列仍超槽时停全部队列（高优 K/V prefetch 流开第 10 队列，8 槽） | `src/core/kfdq.cpp:11` |
| `263b5ba9` `4c423f7a` | （已判）MTP draft 步进裁剪 / draft 独立硬件队列 | — |

### E. gfx11 kernel 微优化——4 提交（多数已判）
`9c0811ee`（mmvq 8 列 unroll 1，2.5×，**已判**）、`e728fa47`（v_permlanex16 pin，#45，**已判**：clang 24 无此 bug）、`7ae7d59a`（#45 pin 仅在非 clang 22，省 TP decode 0.7%，**与已判一致**）、`352ec7f2`（virtual slots +11%，**已判** §330：我们全驻留无缺专家形态）。

### F. 主机/OS 层——4 提交
`8833a8fd`（mlock2 MLOCK_ONFAULT 锁专家 arena：ROCm HMM 镜像不 pin → kcompactd 迁移 → KFD 停所有队列 0.4-1.4 s，ftrace 6286 次失效；`src/core/pinned.cu:575`）、`330b2ce6` `30c51f67`（#22 NUMA 扫描守卫）、`6c2f3f45`（见 D）。

### G. 其它
`cdd3b97a`（#35/#36：K/V 切换前 park 出站会话，65,536 格外崩溃修复，`src/program/generate.cpp` +16 行；tuning LOG 注「我们 256K 默认仍有此风险」）；`2975cbd5`（冻结 draft-policy 成本 → 回复不依赖时序，成本形状 `{1,1.11,1.23,1.34,1.48,1.62,1.68,1.85}`）；`1ee01857`（dflash2 POSIX 头仅 Linux——**与我们 HEAD `4e9c6a8a` 的 Windows unistd.h 修复等价**）；`af378cd0` `d3ba39c9` `8505eb52` `a779a0d1`（测试/bench）；`1dc63fdc` `96bc8782` `231fe79e`（DeepSeek-V4.1 视觉，异模型）；`2777032a` `b08c674d` `c5fc4d85` 等（QWEN4.md/README 文档）。

---

## ② PR 54/55/56 与 a6c75bc

三者都是**批读调度**机制，合并链：PR54=`9b774e16`←`e820396b`、PR55=`779359fb`←`b72abdc5`、PR56=`a98cae89`←`e5cd3ce2`。

- **PR54 `e820396b`**（+215 行，`batch_read.hpp:16` `DecodePace`）：长批读（--batch 槽位读 prompt）前给 decode 一个有界前置窗口。EWMA 0.75/0.25 估每 token 耗时；上限 `min(4000, 0.5*tokens*ms_per_token)`，否则 125 ms 探测窗；钩子在 `src/program/generate.cpp:20136-20148`（`DecodeFirst lead`）、`:21026,21082`。纯主机调度，不动 kernel。
- **PR55 `b72abdc5` + a6c75bcb**（`batch_read.hpp:87` `interactive_piece(full,cap)`）：交互单卡批读时把 prefill 切成 ≤cap 的块（0|1024..16384 步长 256），仅单卡文本 --batch、无图/无 TP/无管道。a6c75bc 把规则简化为「切不切与是否流式无关」——**确定性原则**：同一个 prompt 在哪切块决定舍入与回复，不该依赖卡状态/时序。
- **PR56 `e5cd3ce2`**（+176 行，`#if STRATA_USE_HIP && !_WIN32`）：守卫式 HIP prefill 与批 decode 分两个 stream 并发；要求 `--no-prefill-borrow --pcie-frac 0` 的批槽；`run_slot_rows` 增 `concurrent_read` → `launch_window(force_worker)`；`stable_misses()/uncovered_decode_ms()`（`batch_read.hpp:105`）判定哪些层可重叠。多卡/图/CPU 池仍串行。
- **判决**：三者全部绑 `--batch` + PCIe 流式 + 槽位读形态；我们单会话全驻留、无批读。PR56 还是 `!_WIN32`。**冻存**。可提取的是 a6c75bc 的确定性原则与 PR54 的「decode 优先于长 prefill」思想——若我们将来有 prefill/decode 竞争（如 400K prefill 与 draft 重叠）再议。

---

## ③ rdna3-moe-tuning 克隆新实测（同卡 7900 XTX，Linux）

克隆 `E:\software\_brilliance_probe\tmp-amd-sweep\tmp-amd-sweep-clones\rdna3-moe-tuning`，HEAD `4b5c7f3`（12-22）behind origin/main 8 提交；`_tune_LOG.md` 与 origin/main LOG.md 逐字节一致（1302 行），results.jsonl 410 行含 12-25 新行。

1. **12-22 Strata-rdna3 合并 A/B（`73d90312`，90 提交）**：CLI 代码 319.5/323.3→346.2/346.0（**+7.6%**），散文 257.6/257.0→267.7/268.0（**+4.0%**）；服务器 greedy 仅 +0.3-0.8%（24/24 对全部更快）。单卡相关提交点名：`9c0811ee`（Q6_K 输出头 1975→813 µs/轮）、`352ec7f2`（virtual slots「**不是我们的情况**：两构建都持有 10,240/10,240 专家」）、`cdd3b97a`、`8833a8fd`、`2975cbd5`、`8565bdd2`。→ **印证：他们的增益集中在 CLI/solo 形态，服务器形态几乎不动；我们单会话，CLI 数字才是参照。**
2. **dsv41 12-23（`d7848f7` `7435c41`）**：DeepSeek-V4.1-Flash-1214 试用；按最近使用摆放专家 + `STRATA_DS4_SUFFIX=5` 后缀前瞻（代码编辑 30.1→48.0 greedy、temp1 33→67-70）；Q5_K 直核位一致。**对 Qwen4 无采纳**。
3. **视觉 12-23（`5a93296` `c8f5560`）**：`VISION=on`（CPU reader）文本速度不变（代码 355-391 tok/s）；`VISION=gpu` 文本速度**减半**（175-192），因为 reader 的 VRAM 把 ~1,000 个专家挤到 RAM。→ **全驻留纪律的反证**。
4. **NemoChonk 12-25（`91019a0`）**：95B MoE 6.7B active、IQ3_S 40GB、DMTP5 drafter、Strata 0.2.42 ncx 运行时。ours 128/120/134/126 vs Strata 成品 106/97/113/104（**+18-28%**）。逐步采纳：`NCX_OVERLAP=1`（mixer 与 routed experts 并发，107.4→111.5）、`+NCX_SH_EARLY=1 +NCX_HOST_WRITE=1`（→119.6）、`+NCX_GDP_IN6=1`（六个输入矩阵一次发射，位一致，→124.9）、`+NCX_X2_UNROLL=4 NCX_IQ_RA=4`（权重预读，位一致，→129.2/127.1）；3-token 窗（几乎全专家在 VRAM）13.6→10.6 ms。**未采纳**：`NCX_WSTEP_GGUF`（答案变）、draft 深度、128 专家 VRAM drafter、8-bit K/V（+1% temp1）、更多专家（+1%）、单行/波（-5%）、共享 decode（-9%）。异模型异引擎，但技巧（重叠、host-write router、输入矩阵融合、权重预读）可移植。
5. **results.jsonl**：NemoChonk ours decode 114.3-133.4 / prefill 1641-1783 / accept 0.48-0.70；Strata 构建 decode 93.7-117.2 / prefill ~1500-1650。
6. **GitHub open PRs（5）**：#53（非 draft，TheRainstorm，**gfx1100 roofline 优化 Qwen4-35B-A3B UD-IQ4_XS & IQ3_S**，29 提交 54 文件 +2932/-562）、#58（draft，双卡 peer access 启动 -72%）、#57（draft，单卡 HIP 专家 profile 加载）、#38（docs）、#9（nest object streaming）。issues 端点限流（31.59.133.95），未取。

### PR53 细目（最大单件 open 项，未合并）
基线 `73d9031`。UD-IQ4_XS lsb decode 333.90→384.13（**+15.0%**）、代码 465.11→582.11（+25.2%）、E2E 289.91→337.01、**TTFT 91.23→67.32 ms（-26.2%）**、verify 窗 T=8 GPU 11.963→9.611 ms（-19.7%）、T=1 5.632→5.478、flatten 2.124→1.754、128K/256K decode 323.7/294.4→358.3/302.4。IQ3_S Heretic V2：+28.2% 总体、+35.4% 代码、TTFT -43.7%、T=8 窗 13.187→9.157 ms。Flash-Next：+28.4% lsb、+51.4% 单域、4K prefill 1908→2549。
Roofline 标定（RX 7900 XTX stock 339W，ROCm 10.2.0）：GDDR6 读 918.2 GB/s（960 的 95.6%）、copy 746、MALL 1934、FP16→FP32 WMMA 118.4 TFLOPS（96.3%）、脊点 128.9 FLOP/Byte。
T=8 后逐 op：**MoE routed UD-IQ4_XS `q4f_kernel<23,12,2,4>`+v_perm_b32+`q4x_gu_tile<23>` 3.02 ms ~900 GB/s = 98% SOL**；IQ3_S persistent `q4f_iq_kernel` 4.81→2.78 ms（-42.2%，40/40 层）；HyperConnections `rdna_gr_fused2<8>` 2.14→`rdna_gr_fused2h<4>` 1.29 ms；Q5_K dense `rdna_q5k_wmma_kernel<2>` 1.57→0.95；Q4_K `rdna_q4k_wmma_kernel<2>` 0.580→0.249（**2.33×**）；Q8_0 `q80w::kern_fast<8>`（4KB LDS/59 VGPR，融合 Q+K+V）1.32→1.08（~949 GB/s）；router+shared `q4_route_shared_wmma_kernel<8>` 1.02→0.59；GDN `gdn_step_split_kernel` 0.50→0.40；LM head Q6_K 标量默认位不变 / WMMA opt-in 598.8 µs。IQ3_S/IQ2/IQ1_M prefill 40/40 层融合（hipBLASLt 回退 31.3→0.06 ms）；`dequant_wide_on()` 默认开（23.3→~3.1 ms @4K）。
**关键读数**：routed decode 已到 ~98% SOL → 余量在**窗/延迟**（T=8 -19.7%、TTFT -26.2%），不在带宽。

---

## ④ 判决表（搬 / 探针 / 冻存）

> 「搬」= 机制可直接移植或值得 A/B；「探针」= 先查我们引擎是否有同形态再定；「冻存」= 绑他们形态，存档备查。

### 搬（高优先）
| # | 发现 | 理由 | 锚点 |
|---|---|---|---|
| 1 | **MMQ dot k01 roll**（`8608ca0a`+`39f2e5d4`） | clang 全展开提升 load → gfx1100 溢出（256 VGPR+213 spill）；roll 后无溢出、19.5K prefill +39%。**我们 prefill 算力受限 → 新内容里最大的单件杠杆**。先探针：我们专家 GEMM dot 在 clang 下的 VGPR/spill 是否同病 | `CMakeLists.txt:1968,2017,2211`；`8608ca0a` msg |
| 2 | **DFlash2 head prefix 131,072**（`8565bdd2`） | 我们跑 DFlash2；draft 1.60→1.40 ms/轮。但我们 400K 上下文 vs 他们 128K+余量——131,072 是否覆盖我们的 draft 窗需核 | `src/core/dflash2.cpp:427-436` |
| 3 | **q4f Q4_K down 单发射**（`c0f404ab`） | 同模型门（n_embd 2048/n_ff 512/cap≤q4f_max）；IQ4 solo 347→372。探针：我们 IQR u4 的 down 是否 Q4_K 族 | `src/kernels/cuda/iq_kernels.cu:4747-4756` |
| 4 | **融合 prefill 吃 IQ4_XS/IQ3_XXS down**（`443409bd`） | IQ4 1 卡 prefill +11..48%；prefill 融合路径覆盖度。探针：我们 down 类型是否 `iq_sb_down` 族 | `src/prefill/moe_fused_iq.cu:131,1482` |
| 5 | **批窗 top-k 位置正确性**（`42ef0c23`） | `kTopkSmallCells=135000`：135,168 格外窗口丢上下文。我们 400K——若 verify 窗捕获用主会话 reach，同类 bug。探针 reach 逻辑 | `qsa_select.hpp:95`、`verify.cpp:5643,6031`、`qsa_select.cu:2803` |
| 6 | **DFlash2 捕获重试**（`61fbd4a6`） | 懒捕获失效清掉重取 + 不留 stale HIP error；廉价健壮性，我们做懒捕获 | `src/core/dflash2.cpp:1567-1569` |
| 7 | **队列槽开满 + 流命名**（`6b614ec9`+`6c2f3f45`，配合已判 `4c423f7a`） | 单卡 hang 类：verify 窗在 host flag 自旋、排在同队列工作后。XTX 8 硬件队列；我们 DFlash2+verify+prefetch 多流——查 stream↔queue 映射。**§353 判的是 graph 省 4.2µs/步（发射成本），这是另一轴（死锁规避）** | `cuda_runtime.h:263`、`kfdq.cpp:11` |
| 8 | **mmvq2 精确列数**（`418f08f4`） | kExactCols：1-3 列曾走 wave kernel → solo≠batched。精确性原则：kernel 选择不该随列数变 | `rdna_kq_mmvq2` |
| 9 | **冻结 draft-policy 成本**（`2975cbd5`） | 回复不依赖时序（确定性）；成本形状 `{1,1.11,...,1.85}`。若我们 draft 接受/选择随时序漂移则搬 | `generate.cpp`（qwen4 serve） |
| 10 | **#35 K/V 切换 park 出站会话**（`cdd3b97a`） | 65,536 格外崩溃；tuning LOG 注「256K 默认仍有风险」。我们 400K——查会话 KV 存/切边界 | `generate.cpp` +16 |
| 11 | **token -1 不入窗**（`50df2677`） | df2_take 把 -1 尾映射 token 0 概率 0；若我们 dflash2 有 timeout/split 路径，同类 GPU fault | `src/core/dflash2.cpp` |

### 冻存（绑他们形态）
| 簇 | sha | 不搬理由 |
|---|---|---|
| 批读调度 | `e820396b` `b72abdc5` `e5cd3ce2` `a6c75bcb` `d353f0a2` `d352c41a` `96dd2499` `f238e64d` | --batch+PCIe 流式+槽位读；PR56 还 `!_WIN32`。我们单会话全驻留 |
| 批槽/drafter 机制 | `45ece1f8` `0a783201` `698c1b7e` `e082365e` `5986d7e0` `9f65ae21` `4fb4b667` `08c164cf` `086a1953` `ec462808` `6486257b` `b4ee0dff` `42b0d943` `d8df42f5` `eb771433` `4e20cb8c` `17f45f3e` `8c686cb3` `1981ad85` `b972053c` | 9..16 行窗/槽 drafter；我们 T≤8 单会话 |
| TP 双卡 | `0503a4c9` `4e652f58` `65902960` `e263484d` `6c8e5d2c` `8397df84` `7f591959` `9d534e8a` `43a3b424` `247803da` `0dca14e6` `8b67c0cd` `29ab4f27` `552c9b9f` `74c437a2` `2a0cd2f4` | 双卡；我们单卡 |
| Q8/Q6/IQ3 量化 | `91692a35` `8a03c7ad` `b69cf817` `2c4b56c4` `be4c6943` `6c213d48` `f8a1c396` `d759a296` `1149a178` | Q8_K_XL/Q6_K/CPU miss 行；我们 IQR u4 全驻留无 CPU miss |
| MTP | `16f51007` `263b5ba9` `4c423f7a` | 我们 DFlash2 非 MTP（`16f51007` 多块 argmax 思想 13.1→5.4 µs 可借） |
| 主机/OS | `8833a8fd` `330b2ce6` `30c51f67` | Linux-only（mlock2/NUMA）；教训：HMM 不 pin → kcompactd → KFD 停队列 0.4-1.4 s，若我们 host arena 有停再查 |
| 异模型 | `1dc63fdc` `96bc8782` `231fe79e`（ds4 视觉） | 非 Qwen4 |
| 已判 | `352ec7f2` `9c0811ee` `e728fa47` `7ae7d59a` `263b5ba9` `4c423f7a` `a6c75bcb` | §330/§353 已决，不重判 |
| 等价 | `1ee01857` | 与我们 HEAD `4e9c6a8a`（Windows unistd.h 修复）等价 |

### 待合并/在议
- **PR53**（open，非 draft）：同模型同卡 roofline 优化，+15..38% decode、+20% prefill、TTFT -26..34%。29 提交未合并。**合并后逐 op 表是地图**；其「routed decode 98% SOL → 余量在窗/延迟」的结论与我们 225 tok/s@400K 的形态对话：若我们也到 SOL，下一步是 T 窗/TTFT 而非带宽。
- #58（peer access 启动 -72%）、#57（HIP 专家 profile 加载）：draft，双卡/加载形态，暂冻。
- issues 端点限流未取——下轮补。

---

## ⑤ 一句话总结

**Strata-rdna3 这 127 提交的新内容大部分绑在他们的 --batch/TP/流式/多量化形态上（冻存约 60 提交），真正对我们 Radiance fork 有杠杆的是四件同模型尺寸的东西——MMQ dot roll（prefill +39%，clang 溢出修复）、DFlash2 head prefix 131,072（draft -0.2 ms/轮）、q4f Q4_K down 单发射 + 融合 prefill 吃 IQ4_XS down（prefill 覆盖度），外加两个正确性/健壮性探针（批窗 top-k 位置、K/V 切换 park）；而 open PR53 的 roofline 逐 op 表已把 routed decode 推到 98% SOL，提示我们的下一步余量在窗与 TTFT，不在带宽。**
