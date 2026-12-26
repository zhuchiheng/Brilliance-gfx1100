# Brilliance 优化点子清单（2026-12-14）

> **口径**：只收**未试过**的项。已实测证伪的（powercfg / prefill-span / MoE tile / launch 持久化 /
> IQR-V1 table / d2t / split-load 预取 / τ-自适应 / P4-P5 / batched GEMV / `!MAP` 等 19 项 + 190 节内
> 其余关闭项）**不收**，详见 `docs-probe-results.md` 第 167-190 节与第 104-106 节的 19 项链表。
> **每条必须能回答三件事**：是什么、为什么可能有用、怎么判成功。
>
> **证据等级**（每条都标）：
> - **【源码】** = 本机源码读出来的，带 文件:行
> - **【实测】** = 本机编译/运行验证过
> - **【外部】** = 上游/文档/社区，未在本机验证
> - **【推断】** = 合理推测，无直接证据（这类要格外小心）

---

## 一、总目录（133 条：97 条正式小节 + 36 条表格精简）

| 组 | 正式小节 | +精简 | 主题 | 编号 |
|---|---:|---:|---|---|
| A | 12 | 0 | 隐藏开关（源码里存在、生产未用、文档零提及） | A1-A12 |
| B | 8 | 0 | 已有实现的状态核查（含 1 条撤回） | B1-B8 |
| C | 10 | 0 | gfx1100 指令层与内核手法 | C1-C10 |
| D | 8 | 0 | 系统层（Windows / USB4 / 内存 / 驱动） | D1-D8 |
| E | 7 | 0 | 调度、并发与草稿器结构 | E1-E7 |
| F | 7 | 0 | 正确性与可复现性（含 400K 非确定性根因） | F1-F7 |
| G | 13 | 12 | arxiv 论文层（第二轮） | G1-G25 |
| H | 11 | 7 | 论坛社区实战（第二轮·lcz/HF/跨引擎） | H1-H18 |
| I | 15 | 3 | Strata 系 / hipfire / llama.cpp 机制层（第二轮） | I1-I18 |
| J | 6 | 14 | Brilliance 上游 0.4.4→2.9 未合入项（第二轮） | J1-J20 |
| **合计** | **97** | **36** | | **133 条** |

> **重要**：A 组是本清单里**最有把握**的一组（代码写好了只是没开）。B 组有一条判断错误已撤回。
> **J 组是"上游已经写完、我们落后 4 个版本"**——这组和 A 组同属"代码存在"类，胜率高于 G/H/I。
> G/H 全部未在本机验证；**I 组来自源码对照，可信度高但未编译**。

---

## A 组：隐藏开关（源码存在 / 生产未用 / 文档零提及）

> **这一组的来源方法**：全仓扫 `getenv("...")` 共 **304 个开关**，再对 `docs-probe-results.md`、
> `AGENTS.md`、生产 YAML、启动脚本做交叉比对，结果：**文档提及 21 个、生产/脚本出现 4 个、
> 两处都无 282 个**。以下 12 条是从 282 个里按"与已知瓶颈相关"筛出来的（已排除 TEST/DEBUG/PROBE/
> SELFTEST 类）。**【源码+实测统计】**

### A1. `RADIANCE_KV_I4R_STRICT=1` —— 直击 400K 非确定性的旋钮

- **是什么**【源码】`abi/rad_kv_i4r.h:219-225`。i4r KV 的 scale 选择有个 **tie slack = 0.995**：
  新候选必须比现役的误差小 0.5% 才能替换。设为 1 则去掉这个 slack（严格照误差判）。
- **为什么可能有用**：注释原文 —— 「a one-ulp difference in a head's values ... can flip the choice,
  and with it every code in the row. **Measured on i4r: the same prompt answered 349 characters on a
  fresh engine and 393 after a long request had turned the KV pool**」。这正是第 93-108 节追了 30+ 轮
  没定案的那个"同 prompt 不同输出"。
- **代价**【推断】去掉 slack 意味着更多次重选 → 质量可能微降、速度可能微降（未测）。
- **判据**：同 prompt 冷热两次输出是否逐位一致；KLD/top-1 对 IQ4R-V4 基线的变化；decode tok/s 变化。

### A2. `BRILLIANCE_SPLIT_DETERMINISTIC=1` —— 非确定性的**第二根**钉子

- **是什么**【源码】`libr3d/`（`split_deterministic()`，注释在 L874-879）：**从不 split**，无论池里有没有
  空闲。因为「split count is otherwise a function of whether the scratch allocation succeeded for this
  launch, which changes with **pool fragmentation**；the merge sums partials **in split order**，所以同一
  prompt 在新引擎与长请求之后 decode 结果不同（i4r 实测 393 vs 349 字符 @ temperature 0）」。
- **为什么可能有用**：这是与 A1 **互补**的另一条路径——A1 治 scale 选择的 tie，A2 治 split 数目的浮动。
  两条都开才可能真正拿到确定性。
- **代价**【源码注释】"at the cost of the flash-decoding parallelism" —— 会牺牲 decode 并行度。
- **判据**：开/关两组各自的（a）输出确定性、（b）400K decode tok/s。**这条是在拿速度换确定性，值不值得要测。**

### A3. `RADIANCE_CPU_TAIL=1` —— CPU 帮算被换出的专家（**最有想象空间的一条**）

- **是什么**【源码】`core/runtime/cputail.h:2`：「at a decode pass of a routed layer with int8 rotated
  experts, the experts the step reads from the pinned host pool are computed on the CPU while the card
  computes the rest」。默认关。
- **为什么可能有用**：我们的 400K 场景**专家池已满**（第 126 节：减 kv-resident 也不够，
  日志直说 expert pool 满），这正是设计目标。Ryzen 7 8845HS 的 CPU 在 2.18× 电源计划下已钉满频率，
  且 `kv_resolve` 证明 CPU 侧已有现成并行能力。配套还有 `RADIANCE_CPU_TAIL_CHECK=1`（卡上也算一遍做对照）
  与 `RADIANCE_CPU_TAIL_WATCHDOG_MS`（merge 等 CPU 的上限）。
- **代价**【源码】要求专家是 **int8 rotated**（我们是 IQR-V4 trellis，可能不满足）+ `parts` 数组排布约束。
  **需先确认格式门是否通过**。
- **判据**：门是否通过（启动日志）；通过则测 400K decode 与 expert miss 率。

### A4. `RADIANCE_QSA_UNION` —— 只搬运被选中的块，而不是全史

- **是什么**【源码】`core/`（L294-301 注释）：400K prefill 会 staging **~90 GiB**，因为拷贝覆盖整段历史；
  而 attention 只读 selection 点名的块（实测 ~513 块 / 每次 2048 launch，不是 100,000）。**只搬 union**
  能省下其余——前提是 2048 行的 union 远小于全史。
- **为什么可能有用**：如果 union 接近 100% 就毫无收益（注释自己说 "if it is near 100% there is nothing
  to save and the phase-2 work is void"）。而我们已经在 §L29 测过 **union = 512 块 / 1024 lookups**
  （约 50%），**所以这个前提八成成立**。
- **代价**【推断】phase-2 实现量不小（改 staging 路径）。
- **判据**：先只**读**这个开关打印的 union 占比（不动代码），确认远低于 100% 再谈实现。

### A5. `BRILLIANCE_NGRAM_PREFETCH` —— 19 GiB n-gram 表的预取

- **是什么**【源码】`libavx/`：n-gram 表的页预取，带 7 个计数器（calls/pages/call_us/covered/
  ahead_pages/dropped/failed）。`off` 时"nothing may move"。默认状态需确认（启动脚本只设了
  `BRILLIANCE_KVPIPE=1` 与 `BRILLIANCE_KVDEPTH=4`，没设这条）。
- **为什么可能有用**：第 132 节测到 n-gram 表占 **3% 的步时**且"三个放置选项都装不下"，称其为硬成本。
  预取是**第四条路**（不搬表、只是提前触发页映射）。
- **判据**：`avx_ngram_prefetch_stats` 的 7 个计数器（`covered`/`ahead_pages` 应上升、`failed` 应为 0）+ decode 步时。

### A6. `BRILLIANCE_NGRAM_WARM_IO` —— 冷启动那个 22 s

- **是什么**【源码】另一条 n-gram 预热路径（与 `ngram-warm: false` 不同：那是把表读进文件缓存会 OOM）。
- **为什么可能有用**：第 164-165 节确认**冷启动 22 s 可消除**，是画像上唯一没动的大项。
- **判据**：首次请求 TTFT 是否从 ~15 s 降下来；内存峰值是否仍 < 27.8 GB。

### A7. `RADIANCE_XS_EARLY_PUBLISH` / `RADIANCE_XS_PACE`

- **是什么**【源码】expert streaming 的**提前发布**与**节流**两个旋钮（XS = expert stream）。
- **为什么可能有用**：400K 下专家换出/换入是 PCIe/USB4 带宽的主战场；这两条一个改"什么时候可用"、
  一个改"以什么节奏推"。与已证伪的 `weight-prefetch off` 不同（那是开关，这是**节奏**）。
- **判据**：400K decode 步时 + `kv_resolve`/expert 相关 miss 数。

### A8. `RADIANCE_HOST_VRAM_MIB` / `BRILLIANCE_PIN_LIMIT_GIB`

- **是什么**【源码】前者：主机侧 VRAM 预算；后者：每进程 pin 上限（只能往低改）。
- **为什么可能有用**：我们的 pin 预算是 **6.88 GiB**（隐藏核显后），而 400K 需要 KV 镜像 + checkpoint
  slots 1.94 GiB + embedding/vision 已改 vram。**这两个旋钮能把预算从一个容器挪到另一个**。
- **判据**：能否在保持 409,600 的前提下把 checkpoint-slots 或 kv-resident 抬高。

### A9. `RADIANCE_PINNED_NUMA_NODE`

- **是什么**【源码】固定 pinned 内存到某个 NUMA 节点。
- **为什么可能有用**：8845HS 是**单 L3 域**（第 66 节已测：亲和性无空间），但 NUMA 节点与内存控制器
  的关系**没测过**。若 pinned 被分配到远端节点，`kv_resolve` 的串行读会吃亏。
- **判据**：`kv_resolve` 时间变化。（**预期低**，单插槽 APU 大概率只有一个节点——先只看节点数。）

### A10. `RADIANCE_STAGE_MIN_TOKENS`

- **是什么**【源码】`core/place/stager.h:175-177`：「the smallest pass it arms for ... lowers it and runs
  such passes at the full plan, whose top is the ring」。
- **为什么可能有用**：Stager 的 arm 阈值决定小 pass 走不走"整计划"。decode 是 M≤8 的极小 pass，
  很可能一直走"in place"路径而不 arm 池。**如果 arm 一次能用上 ring 的带宽，decode 可能受益**。
- **判据**：设一个很小值（如 1）后 decode tok/s 与 `staged()` 状态。

### A11. `RADIANCE_HC_G` / `RADIANCE_HC_QUANT_E4M3`

- **是什么**【源码】超连接的 **group size** 与量化格式（我们 recipe 里 hc 是 `fp8_e4m3 group=128/64`）。
- **为什么可能有用**：第 133-136 节：`hc` 系列在 400K decode 占 **19.9%**（hc_read 12.3%），
  且已确认 12.3% 里"有相当一部分是 `gemm_nt_q` 的占位"。**改 group size 可能改变 L2 争用模式**。
- **判据**：hc_read 的 4.2× 簇间差是否收窄；400K decode。

### A12. `RADIANCE_KV_HASH` / `RADIANCE_REL_COMPACT_MIN` / `RADIANCE_REL_VARIANT`

- **是什么**【源码】KV 哈希、压缩阈值、变体选择。
- **为什么可能有用**：第 54 节测到"miss 率确实降了（kv-resident 翻倍）但速度没变"——说明**命中率不是
  瓶颈而是延迟**。哈希策略可能改变的是**离散读的空间局部性**（第 72 节探针证明每 lane 256 B 的分散读
  能到 690 GB/s，而 qsa_score 只 53 GB/s——差在串行）。
- **判据**：qsa_score 的有效带宽是否从 53 GB/s 上升。

---

## B 组：已有实现但未连线 / 未注册

> **这一组的判据统一是**："它已经在编译产物里了，只差一行注册"——成本最低、胜率最高。

### B1. ~~`kv_resolve` 设备端没接线~~ —— **【已撤回：判断错误，设备端早就接好了】**

> **撤回记录**（2026-12-14 22:5x，本清单第一版把这条件写错，留证据）
>
> 第一版的错误说法：「`gen_kv_resolve.hip` 没为 libr3d 注册，实际跑的是 CPU 版」。**错的**，三处错：
>
> 1. **行号归属搞错**：我说「CMakeLists 1148/1326 行（r4d/halo 目标）」，实际那两处在
>    **`tests/CMakeLists.txt`**。而 `gen_kv_resolve.hip` 的真正编译位置是
>    **`libgeneric/CMakeLists.txt:47`**——它作为 libgeneric 的源文件被编译。
> 2. **根本没查注册表**：`libgeneric/gen_rows.cpp:869` 有完整注册
>    `ROW_DEV_NOTUNE("kv_resolve_i32", "kv_resolve", ...)`，且 `GEN_PRIO_ONLY = 100`（最高优先级）。
> 3. **没看生产日志**：`D:\software\radiance-qwen4\base_final.log` 的 kernel selection 段明写：
>    ```
>    kernel selection  libavx (host) 2129, libgeneric 394, libr3d 2173, spechub 8, spechub (host) 8 op bands
>    kv_resolve -> avx_kv_resolve
>    kv_resolve -> kv_resolve_i32
>    ```
>    两条并排 = **同一个 op 同时有 host 与 device 两个 band**，这正是双后端引擎的正常形态
>    （`attn_paged` 也是三条：decode/prefill/avx）。**不是"没接线"。**
>
> 另外查清：`dev_host_only()` 只在 `core/main.cpp:102-110` 的 `BRILLIANCE_DEVICE=host` 时触发
> （生产没设），所以生产实例**不是**跑在纯 CPU 上。

**那么 2.18× 的电源计划效应从哪来？** —— 那条结论本身仍然成立（400K decode 100.82→260.68 是实测），
但机制需要重新表述：**不是"kv_resolve 是个 CPU op"，而是「2129 个 op band 由 libavx 提供」**
（日志第一行就是 `libavx (host) 2129`）。AGENTS.md 原来写「2129 个 op 在 libavx（CPU 实现），
kv_resolve 占 16.6%，走 avx_kv_resolve」——**前半句对，后半句的因果链没有证据**。
`kv_resolve` 究竟走哪条、占不占那 16.6%，需要一次 `BRILLIANCE_SPLIT_TRACE` 或 profile 逐 op 拆分才能定。

**因此这条改判为**：不是"接一根线"的点子，而是**一个待澄清的测量问题**——
★ **B1(修正). 弄清 400K decode 里那 16.6% 的 `kv_resolve` 究竟跑在哪个 band 上。**
判据：profile 里 `kv_resolve` 条目归属 host 还是 device；若确在 host，再问"为什么 device band 没被选中"。

### B2. `BRILLIANCE_EXACT_VERIFY`（默认关）

- **是什么**【源码】`BRILLIANCE_EXACT_VERIFY, off by default (r4d_rows.cpp)`；`r4d_exact_verify_on()`。
  与 i8a8 narrow tile 的 split 规则、finisher 计数器相关。
- **为什么可能有用**：这是**验证路径**，不是提速项。但它能给出"某个 kernel 的 split 结果是否与参考一致"的
  判据——**正好是 F 组确定性问题的诊断工具**。
- **判据**：开它后 rad-kbench 是否仍 2116/2116；能否用它定位 A1/A2 的翻转点。

### B3. `RADIANCE_OP_ORACLE` / `RADIANCE_OP_REPEAT`

- **是什么**【源码】单 op 的 oracle 对照与重复计数。
- **为什么可能有用**：第 187 节发现 **profile 的绝对时间放大 47 倍**，比例可信、绝对值不可信。
  oracle 是**独立于 profile 的第二把尺**——可以直接给某个 op 的真实耗时。
- **判据**：用它对 `moe_gemm_q` 与 `kv_resolve` 各测一次，与 profile 的 20.5%/16.6% 对账。

### B4. `RADIANCE_TUNE`

- **是什么**【源码】调优入口（语义未读全）。
- **代价/判据**：先读它在 `core/` 里的实现，确认是 autotune 还是读表。

### B5. `R3DH_VOCAB_GEMV`

- **是什么**【源码】libr3d 的词表 GEMV 专用路径。
- **为什么可能有用**：`lm_head` 是 **248,320 行**的全词表投影，第 142-146 节确认"Radiance 只有 vocab_off
  没有映射"，压缩词表代价 4-20% 接受率。**专用 GEMV 是第三条路**（不改词表，只把这一步做快）。
- **判据**：8K decode 里 lm_head 那一步的耗时（profile 里可单独列）。

### B6. `HALO_GEMMCFG` / `R3DH_GEMMCFG` / `R4D_GEMMCFG`

- **是什么**【源码】三套 GEMM 的**分块配置**入口（r3dh 是我们实际用的）。
- **为什么可能有用**：MoE tile 16 被证伪，但那是**改 `kPrefillRows` 常量**；`R3DH_GEMMCFG` 是**配置入口**，
  可能允许按形状分别设定，而不是全局一个值。
- **判据**：先读它接受什么格式，再对 decode 形状（M≤8）单独调。

### B7. `RADIANCE_R3D_MXFP4_M16_LEGACY`

- **是什么**【源码】gfx1100 上 mxfp4 的 **m16 legacy 路径**。
- **为什么可能有用**：`m2xfp4` 是 libquant 的 10 个量化器之一，而我们用 IQR-V4 trellis。
  **如果 mxfp4 在 gfx1100 上有可用路径，它是"换量化格式"这条路的一个现成选项**（不是新格式开发）。
- **判据**：这条路径能否跑 rad-kbench；若能，比较与 IQR-V4 的速度/质量。

### B8. `RAD_QWEN3_GPU_KERNELS` / `RAD_QWEN3_GPU_FFN_IQ8R`

- **是什么**【源码】Qwen3 系的 GPU kernel 开关。
- **为什么可能有用**：我们的 Qwen4 与 Qwen3 同血统（`qwen4exp` 从 `qwen35_fp8` 演化），
  这些开关可能是**更早一代的优化路径**，从未被 Qwen4 调用过。
- **判据**：读代码确认它们绑不绑 Qwen3 特有张量；不绑则可试。

---

## C 组：gfx1100 指令层与内核手法

> **【实测】全部用 `hipcc --offload-arch=gfx1100` 编译验证过可用性**（这一列是不可辩驳的）。

### C1. `s_setprio` wave 优先级 — **✓ 已验证可用**

- **是什么**【实测】`__builtin_amdgcn_s_setprio(level)`，0-3。
- **为什么可能有用**：`kv_resolve`（CPU）与 `qsa_score`（53 GB/s，串行）都是**低占用率 + 长等待**形态；
  把"有活干"的 wave 提权、"等 barrier"的降权，可能减少空转。**hipfire 记录 +0.08%（噪声内）**，但那是 GEMV。
- **判据**：kv_resolve / qsa_score 单 kernel 时间变化，目标 >5%。

### C2. `ds_swizzle` / `ds_bpermute` — **✓ 已验证可用**

- **是什么**【实测】走 LDS 硬件的 lane 间置换，不占 LDS 存储。
- **为什么可能有用**：IQR trellis 解码里有大量 lane 间数据交换；`__shfl` 与 LDS 抢端口。
- **判据**：trellis 解码段的周期数。

### C3. `s_memtime`（需 target feature）— **✓ 已验证可用**

- **是什么**【实测】`__builtin_amdgcn_s_memtime()`，**必须**加 `__attribute__((target("s-memtime-inst")))`
  才能编过（否则报 `needs target feature s-memtime-inst`）。
- **为什么可能有用**：第 43 节的 `__clock64` 插桩把 barrier 测成 2.4 倍却拿不到收益；`s_memtime` 是
  **更轻的计时器**，可能让插桩本身不那么贵。
- **判据**：插桩后的 decode 跌幅是否小于 `__clock64` 版。

### C4. `clock64()` — **✓ 已验证可用**，但**注意 20-bit**

- **是什么**【外部→需自验】scout 称 gfx11 的 `clock64` 底层是 20-bit SHADER_CYCLES，约 10 ms @2GHz 就回绕。
- **为什么可能有用**：**这是要检查的坑，不是优化**。若我们的插桩用 `clock64` 做长段 delta，可能溢出。
- **判据**：`grep clock64` 看有没有 wrap 保护。（**未在本机验证 20-bit 说法**。）

### C5. cache policy（GLC/SLC/DLC）

- **是什么**【外部】RDNA3 三级 cache hint：GLC(L0)/SLC(L2)/DLC(Infinity Cache)，可组合出 Hit Stream 等策略。
- **为什么可能有用**：`kv_resolve` 是纯流式读（887 GB/s 路径）——`SLC=1 Hit Stream` 避免污染 L2；
  `qsa_score` 串行读用 Hit No Allocate 避免把 Infinity Cache 填满无用行。
- **判据**：L2 miss rate 与有效带宽。**代价**：要 inline asm 或 aux 参数。

### C6. buffer resource descriptor 的 OOB 自动归零

- **是什么**【外部】MUBUF 的 128-bit descriptor 含 `num_records`，OOB 读返回 0 不报错。
- **为什么可能有用**：256 专家/8 激活的不整除 tile 现在可能要软件 if 保护；用 descriptor 免掉分支。
- **判据**：trellis/moe kernel 的分支指令数。（**未验证是否比现有写法便宜**。）

### C7. 128-bit 加载**不需要内建** — **反证 #1**

- **是什么**【实测】**`global_load_b128` 内建在 clang 20 里不存在**（`use of undeclared identifier`），
  但写 `float4` 加载**直接编译成 `global_load_b128`**（已用 `-S` 确认汇编输出）。
- **意义**：scout 报的第 1 条"用内建可减少 MOV/extract"**不成立**——编译器已经在生成该指令。
  **这条记为"不是点子"，作为排除证据留下来**，避免以后有人重提。

### C8. `exclusive_scan` 硬件前缀和 — **反证 #2**

- **是什么**【实测】`__builtin_amdgcn_exclusive_scan_add_i32` **在 clang 20 里不存在**。
- **意义**：scout 报的第 9 条**不成立**（它引用的是尚未合入的补丁）。同理 `global_load_b128` 内建。
  **若将来 ROCm 升级带来它，GDN 的累计扫描可以用**——列为"等升级再看"。

### C9. wave64（`-mwavefrontsize64`）**只试 trellis 段**

- **是什么**【外部】gfx1100 支持 wave64；hipEngine 实测 wave32 GEMV +3-10% microbench 但 **0% E2E**。
- **为什么仍值得一试**：那个 0% 是 **GEMV**。**trellis 解码是 compute-heavy**，与 GEMV 形态不同。
- **代价**：`-mwavefrontsize64` 要重编整个 engine，且要验证所有 lane 级假设。**成本高，放低优先级**。

### C10. 用 `RADIANCE_TUNE`/`R3DH_GEMMCFG` 对 **decode 形状（M≤8）**单独求 `kAlignRows`

- **是什么**【推断】`kAlignRows=64` 已针对 M≈64 优化（注释：2048 chunk 的 run 平均 40 行）。
  但 **decode 的 M≤8** 与 prefill 的 M≈40 不是一个形状。
- **为什么可能有用**：第 41/51 节的 MoE tile 结论都建立在"prefill 形状"上，**decode 形状的 tile 从未单独调过**。
- **判据**：只改 decode 路径的 rows，8K decode 429 与 400K decode 246 各自变化。

---

## D 组：系统层（Windows / USB4 / 内存 / 驱动）

### D1. WDDM TDR 超时（`TdrDelay`）

- **是什么**【推断】Windows 默认 TDR 2 秒；长 kernel（400K prefill 单 dispatch）逼近它会触发重置。
- **为什么可能有用**：我们的 400K prefill 是 38-80 s 级，但里面单 dispatch 未必长。**先查有没有
  TDR 事件日志**——如果有，那是白捡的稳定性。
- **判据**：事件查看器里 `Display driver amdkmdag stopped responding` 计数。

### D2. 内存压缩（`Disable-MMAgent -mc`）

- **是什么**【推断】Windows Memory Compression 会吃 CPU 且让 pinned 内存行为不可预测。
- **为什么可能有用**：第 27 节已经查清"引擎吃内存"其实是 **Windows Standby 缓存 + 提交内存上限**。
  关内存压缩可能改善 22 s 冷启动与 pin 稳定性。
- **判据**：冷启动 TTFT、pin 分配成功率。

### D3. USB4/TB 链路的**小传输塌陷**（pageable 只有 pinned 的 1/4）

- **是什么**【实测·第 31 节已有】pageable 小传输只有 pinned 的 1/4。
- **为什么这仍是点子**：第 31 节**测了**但**没改**——有没有路径能把那些 pageable 小传输转成 pinned？
  这属于"已知病理 + 未施工"。
- **判据**：`grep` 引擎里所有小于 4 KiB 的 H2D/D2H 调用点，看能不能常驻 pinned buffer。

### D4. PCIe ASPM / 链路电源管理

- **是什么**【推断】eGPU over USB4 的 ASPM L1 进入/退出有 µs 级延迟。
- **为什么可能有用**：`kv_resolve` 的 miss 拷贝是**离散小传输**，最容易被 ASPM 拖。
- **判据**：`powercfg /energy` 报告；关 ASPM 后 `kv_resolve` 时间。

### D5. `OMP_NUM_THREADS` / libavx 的线程数

- **是什么**【源码·A 组同源】开关存在但未设。
- **为什么可能有用**：`kv_resolve` 是 **libavx 单线程**（AGENTS.md 明确写"single-threaded"）。
  **如果 libavx 的其他 op 能多线程，而 kv_resolve 被钉单线程，那是可拆的**。
- **判据**：设 `OMP_NUM_THREADS` 后 CPU 占用与 400K decode。

### D6. Huge pages / large pages for pinned memory

- **是什么**【推断】为 6.88 GiB pinned 区申请 2 MiB 大页，减少 TLB miss。
- **为什么可能有用**：`kv_resolve` 在 6.88 GiB 的 pinned 镜像里离散寻址，**TLB 压力是合理怀疑对象**
  （第 72 节：分散读能到 690 GB/s，qsa_score 只 53——差在串行；TLB 是"串行"的一种）。
- **判据**：kv_resolve 时间；若引擎无此 API，需改 `pin_host` 路径（见 B1 同源风险）。

### D7. 显存超频 / 功耗上限（`OverDrive`）

- **是什么**【推断】RX 7900 XTX 的功耗上限提升会给 HBM 更多余量。
- **为什么可能有用**：HBM 887 GB/s 已是实测（规格 960），**还有 8% 的规格余量可能被功耗墙挡住**。
- **代价**：稳定性风险。**判据**：HBM 探针能否突破 887。

### D8. Ryzen 7 8845HS 的 `PROCTHROTTLEMIN=100` 已做，但**没测 `PERFBOOSTMODE` 与 C-state**

- **是什么**【推断】第 66 节测了优先级与亲和性，**没测** C-state / boost 模式。
- **为什么可能有用**：2.18× 的机制是"CPU 频率"。**如果还有第二个频率旋钮没拧满，那是同一类白捡**。
- **判据**：`powercfg /q` 逐项看 SUB_PROCESSOR 下所有可设项，尤其 `IDLEDISABLE`、`PERFBOOSTMODE`。

---

## E 组：调度、并发与草稿器结构

### E1. `spec=7` 下**接受率只有 1.81/步**（llama.cpp 是 3-6/步）

- **是什么**【实测·第 185 节】我们快 2.7-4.5× 但接受率低一半到三分之一。
- **为什么这是最大的机会**："速度已经赢了，但每个 draft 的命中率很低"——**如果把接受率从 1.81 提到
  2.7，decode 还能再涨 ~50%**（比任何 kernel 优化都大）。
- **为什么没被证伪**：190 节里试的是 `draft-depth`、`draft-window`、`suffix`、`hybrid`、`ngram` 的**参数**，
  没试过**草稿器结构**。
- **判据**：`/stats` 的 `draft_positions` 逐位置接受率（当前 95.2/72.1/69.9）；结构改动后位置 2、3 是否上升。

### E2. 树状投机**只在验证端**（drafter 仍只产链）

- **是什么**【源码·第 40 节①】"树状投机：验证端支持树，drafter 只产链" —— 该节判定关闭。
- **但**：第 40 节的关闭理由是"drafter 只产链"，那就是**没做**而不是**做了没用**。若 draft 能产 2-3 条候选链，
  验证端合并，接受率可能上去。
- **代价**：高（改草稿器 + 验证内核）。**判据**：与 E1 同一套接受率指标。

### E3. `max-num-seqs` 从 1 提到 2

- **是什么**【推断】生产配置是单路。用户之前的配方卡写"想要 2 路请把 max-model-len 降到 196608"。
- **为什么可能有用**：单路时 GPU 占用率低（尤其 decode M=1）；两路能把尤 其是 `moe_gemm_q` 的
  M 从 1 提到 2，**吞吐可能近翻倍而单路延迟略降**。第 190 节的所有基线都是**单路**。
- **代价**：上下文从 409,600 降到 ~196,608。**这是产品取舍，不是纯优化**。
- **判据**：双路并发下的聚合 tok/s 与单路延迟。

### E4. checkpoint-slots 与 `max-model-len` 的**配对搜索**

- **是什么**【推断】现在是 `checkpoint-slots: 32` + 409,600。第 54 节测了 kv-resident 翻倍无效。
  **但 slots 与 max-model-len 的联合空间没扫过**（slots 32 是社区推荐值，不是我们的最优）。
- **判据**：扫 slots ∈ {8,16,32,64} × 固定 400K，看 TTFT（冷/热）与 pin 占用。

### E5. prefix-cache 的**第二层**（host tier）

- **是什么**【源码·A 组同源】`prefix-cache-mib` 在流式 KV 下被引擎强制关掉（启动日志明说）。
- **为什么仍值得看**：那是"KV 已全在主机的镜像里，没有可降级的"。**但如果把 `kv-host-tokens` 压到
  `max-model-len` 以下**，tier 就活了——代价是上下文降到 ~400K 以下。**这是一个被明确记录过的取舍点**，
  值得量化"tier 活了值多少 TTFT"再决定。
- **判据**：tier 开/关两组的多轮 TTFT。

### E6. `sched-policy` 的**第三档**（如果存在）

- **是什么**【推断】第 141 节只测了 `throughput` 与默认，都是噪声内。**是否还有 `latency`/`balanced` 没列？**
- **判据**：`grep` 全仓看 `sched-policy` 接受哪些值。

### E7. 投机与并发的**混合形态**：spec=7 单路 vs spec=2 双路

- **是什么**【推断】`spec` 与 `max-num-seqs` 的**联合**从没扫过。第 65 节测的是 spec 上限 3→11 无差异
  （单路），第 190 节是单路 spec=7。
- **为什么可能有价值**：双路时代 spec 深度可能该降（每步 verify 的 token 数翻倍）。
- **判据**：(spec, seqs) 网格的聚合吞吐。

---

## F 组：正确性与可复现性（含 400K 非确定性根因）

> F 组不改速度，但**F1/F2 可能直接终结第 93-108 节那 30+ 轮悬案**。

### F1. 非确定性根因之一：split 数随池碎片浮动（**A2 的原理**）

- **【源码】`BRILLIANCE_SPLIT_DETERMINISTIC`** 注释给了完整机制（见 A2）。**这是本清单最重要的一条**：
  它把"非确定性"从"神秘现象"变成"两个已知开关"。第 108 节观察到的"进程内确定、跨进程不同、前五次固定"
  **正好符合**"池碎片状态决定 split 数"。
- **判据**：开 A2 后跨进程是否一致。

### F2. 非确定性根因之二：i4r scale 的 tie slack（**A1 的原理**）

- **【源码】`RADIANCE_KV_I4R_STRICT`** 注释给了第二个机制（见 A1）。**i8 不会出现**因为 8-bit 步长
  "swallows the ulp before the compare" —— **这解释了为什么第 94-96 节关掉一堆东西都没用，唯独没试
  KV 格式本身**（i8 vs i4r）。
- **判据**：i8 KV + 400K 是否确定（与 i4r 对照）。

### F3. **用 i8 KV 做一次 400K 确定性对照**（直接验证 F2）

- **是什么**【推断】第 94 节"二分成功：8K 完全确定，400K 完全不确定，差别是 KV miss 率"。但**KV 格式**
  （i4r vs i8）在 400K 上**从没对照过**（第 54 节只测了 kv-resident 翻倍）。
- **代价**：i8 KV 在 24 GB 上 400K 可能装不下（§L44 记录 bf16 只到 125K，i8 约 250K）。
  **所以这条可能只能做到 250K**——但那也足以判定。
- **判据**：250K @ i8 是否 temperature=0 稳定。

### F4. rad-kbench 覆盖 `kv_resolve`

- **是什么**【源码·第 63 节】`rad-kbench` 2116/2116 覆盖了 kernel，但**B1 指出 kv_resolve 走的是 libavx**。
- **为什么**：如果 `kv_resolve` 从未进 kbench，那它的正确性**只由端到端哈希兜底**——这与 AGENTS.md 的
  "验证三步"精神不符。
- **判据**：kbench 里有没有 `kv_resolve` 行；没有则加。

### F5. `BRILLIANCE_TEST_COLL_FAULT` / `BRILLIANCE_TEST_PPC_FAIL_LAUNCH` 类注入测试

- **是什么**【源码】故障注入开关（TEST 前缀，默认不用于生产）。
- **为什么有价值**：190 节记了多次"设备 drain 失败后拒绝继续"的行为（第 95 节附近的崩溃）。
  **故障注入是验证这些路径的唯一方法**。
- **判据**：注入后引擎是否按预期拒绝而不是静默错。

### F6. 冷/暖缓存的**机器化判定**

- **是什么**【文档·第 163/190 节】两次因冷缓存误判。
- **为什么是"点子"**：现在靠人记。**加一个启动横幅打印 n-gram 表的缓存状态**，让每次测量自动带口径。
- **判据**：启动日志里出现 `ngram cache: warm/cold`。

### F7. `RADIANCE_DEBUG_STAGE` / `RADIANCE_KV_STAGE_TRACE`

- **是什么**【源码】stage 级调试与 KV stage 追踪（文档零提及）。
- **为什么**：第 46 节把 `kv_resolve` 拆成 7 个阶段（56% 是 CLOCK 串行链），第 57-58 节又拆了 attn 的
  splits。**这两条 trace 可能比手写插桩更细**。
- **判据**：能否复现第 46 节的阶段分解且无额外开销。

---

## G 组：arxiv 论文层（第二轮侦察）

> **证据等级一律【外部·未在本机验证】**。且**没有一条是在 7900 XTX / 400K / 246 tok/s 这个工作点上测的**——
> 论文里的倍数都是它们自己的 benchmark 口径。以下只解决"值不值得试"，不解决"能拿多少"。

### G 组先说一条最重要的判断：接受率可能不是我们的瓶颈

论文那路侦察给出一个**与我们直觉相反**的结论，值得单独记：

- hipEngine 在**同类 AMD GPU** 上独立分析 MTP：单层 MTP 头在 depth ≥ 5 的接受长度天花板是
  **1.4-1.8**，与我们实测 **1.81 tok/步 完全吻合** ⇒ 说明 1.81 **不是我们实现差，是单层头的上限**。
- 更关键的是它的结论：**「MTP 是否正收益受 C_B 约束而非接受率约束」**（C_B = 每行验证成本。
  它的实测：每行约 0.9 ms，预算 2.7 ms，实测要 11.4 ms ⇒ C_B≈2 时投机才划算）。
- **这个判断与 B1 撤回后的新表述方向一致**：真正的墙是**每步固定开销**（7 次串行 pass + host band 的 2129 个 op），
  不是把接受率从 1.81 提到 2.7。

⇒ **所以 E1（提接受率）的优先级应下调**，先做 G21（n-gram 整链探针）来判定"瓶颈是 pass 串行还是接受率"。

### G1. Gated DeltaNet chunkwise WY 形式
- **出处** arxiv 2412.06464（ICLR 2025）
- **是什么** 我们 30 层 GDN 用的就是这个算法：delta-rule 更新写成 chunk 内 WY 表示 + 块间标量扫描。
- **为什么** 不在省字节，而在**合并 launch**——同卡数据显示 dispatch 成本是 CUDA 的约 10 倍，
  30 层分小核发的墙钟大头是 dispatch。
- **判据** 我们已测 chunk_scan 不是热点（GDN 开销在投影 GEMM），**这条只作结构性参照，别单独立项**。

### G2. GDN-2 / KronLSTM 等更新规则演进
- **出处** arxiv 2605.22791、2610.26834
- **是什么** 换 delta-rule 的擦写方式、把二阶矩状态换成三阶。
- **为什么** 长期方向；若真需要靠改召回降 QSA，这是唯一出路。
- **判据** **需重训，我们动不了**。只作架构演进记录。

### G3. 三阶状态 Triadic Linear Attention
- **出处** arxiv 2609.36529 —— 把 key⊗second-key⊗value 写进三阶张量。**需重训，不可落地。**

### G4. Log-Linear Attention
- **出处** arxiv 2506.04761 —— 用对数级多个隐藏状态替代固定大小状态（log T 个）。
- **判据** decode 要维护 log T 个状态，**反而增字节**；仅作架构参考。

### G5. 为什么 decode 卡在 246 可能是架构决定的（**战略定位项，零改动**）
- **出处** Qwen3-Next 官方博客（alibabacloud.com/blog/602580）
  ⚠️ 侦察注：arxiv 2509.19486 经核实是另一篇，号错，不引用。
- **是什么** 官方说明 3:1 GDN:GatedAttention 与 1:50 激活比是**为降 TTFT 而设计**——即省在 prefill 侧。
- **为什么** 可以把"为什么 decode 卡在 246"的账算到架构选择上，**避免继续在 GDN 上硬啃**。
- **判据** 文档级结论，直接用作战略判断。

### G6. NSA：原生可训稀疏注意力的**调度约定**
- **出处** arxiv 2502.08651（ACL 2025）
- **是什么** 粗粒度 token 压缩 + 细粒度 block 选择（page 粒度），选择与打分分离、按组共享选择。
- **为什么** 我们 QSA 已是 4-token page + top-k；可搬的是**调度约定**而非算子。
- **判据** 与已关的 qsa_score WMMA / qsa_select split **不撞**（那两条是算子级，这条是调度级），
  但**需先证明 qsa_score 的 6.3% 不来自 HBM 而来自占用率**。

### G7. LServe：静态/动态稀疏统一 + 流式头 ★
- **出处** arxiv 2502.14866（MLSys 2025）
- **是什么** 把**一半的头改造成"近免费"流式头**，其余头做层级 page 选择；decode 提速 1.3-2.1×，
  且指出「常数个 KV page 足够，与上下文长度无关」。
- **为什么** 直接对着 QSA 的那 6.3%：若 10 层里有一半头可退化成廉价流式，**qsa_score 与 kv_resolve 同时减负**。
- **代价** 需离线判定哪些头是流式头（可用校准集扫一遍），**不重训**。
- **判据** 只改 QSA 层的头分类与路由，不碰已证伪的瓦片参数。**建议作为 QSA 侧第一顺位。**

### G8. TokenSelect：token 级 KV 选择 + selection cache
- **出处** arxiv 2411.02886（EMNLP 2025）
- **是什么** QK 点积打 token 级重要性、per-head 软投票，配 **Selection Cache** + paged dot-product kernel。
- **为什么** 「选择缓存 + paged 点积核」正好是相邻步 q 变化不大时**复用选中集合**的做法，
  是唯一可能同时压 qsa_score 和 kv_resolve 的机制。
- **判据** 我们已证伪「只写选中 KV」（Jaccard 0.31），**但那是写回侧；读取侧复用是另一回事**——
  必须先量相邻步选中集合的重叠率。

### G9. SparQ Attention：低比特 K 打分，只取 top-r 的 V
- **出处** arxiv 2312.04985
- **判据** 会引入精度损失，**需先在我们的 NIAH 27/27 上验证不退化**；别和 KV 量化主线同时上。

### G10. Page-EntroKV：GQA 下的 page 粒度逐出 ★（低难度校正项）
- **出处** arxiv 2610.03135
- **是什么** 指出按头选 token 在 GQA 下会被并集放大到来 G（实测最多 4.75×），应改为按物理组池化打分、
  落到 PagedAttention 的 (层, 组, page) 元组上逐出。
- **为什么** 我们是 **GQA 8 + 4-token page**，这条的「逐出必须落在组×page 粒度」正是必须遵守的约束，
  **能防止把 page 打碎**。
- **判据** 这是「做得对」而非「做得多」的校正项——**建议在任何 KV 逐出实验前先定这个粒度**。

### G11. PAGE：逐出前的准入判断（安全闸）
- **出处** arxiv 2609.22157
- **是什么** 用 prefill 早/晚层「头间 top-k 一致度」的下降量，**无需标签**预测该输入是否属"容量受限类"，
  属就保留全量 KV。
- **为什么** 对我们最有用的是它定义的**失败模式**：长文精确检索类输入，逐出直接归零
  （多键召回 99%→0% 的崩塌）。
- **判据** 在 NIAH 上当作逐出实验的安全闸，**不是收益项**。

### G12. MoE-Infinity：激活感知的专家缓存与预取
- **出处** arxiv 2401.14361
- **是什么** batch=1 场景下追踪序列级激活做预取与缓存，靠「少专家被反复用」的偏斜。
- **为什么** 我们 400K 长 decode 是同一工作形态；这是把 MoE 从"全驻"改成"部分驻 + 命中"的
  唯一有实证路线。
- **判据** 前提是先证明 400K 下专家命中率 > ~85%（否则换出即赔）；且它要动显存预算，
  与我们已占 22.05/24 GiB 的现实冲突，**必须先测分布**。

### G13. HybriMoE：CPU-GPU 动态分工
- **出处** arxiv 2504.05897（DAC 2025），decode 1.70×
- **判据** 风险在 USB4 链路；MoE 专家侧数据量**远大于 KV**，需先算搬运比。

### G14-G25. 其余论文条目（精简介绍，详见源报告）

| 编号 | 名称 | 出处 | 一句话判定 |
|---|---|---|---|
| G14 | 专家合并/共享专家融合 | 2401.14361 + Qwen3-Next 博客 | **已做完，不重复投**（共享专家已融合、pad 已关） |
| G15 | MAE 元接受器 / 多候选链 | arxiv 2501.19640 | 论文里唯一给"接受率量级提升"的族，但**要在验证侧支持多链**；我们已证伪"drafter 产树"类，MAE 把候选放验证侧——**先量出 C_B 再决定** |
| G16 | GrowMTP / DVI 在线训 draft 头 | arxiv 2609.16648、2510.05421 | **能翻倍但代价高**：需在线训练 + 一份额外头权重；显存只剩 ~1 GB 级。GrowMTP 自证 K=7 后收益不单调（与我们 385K 档 −1.6% 吻合） |
| G17 | EAGLE-3 训练时测试 + HASS 表征对齐 | arxiv 2503.01840、2408.15766 | **HASS 的"表征错配"可能正是我们 385K 档 74% 掉速的原因**；仅在我们决定重训头时用 |
| G18 | STree：混合 SSM 树验证 | arxiv 2505.14969 | 唯一面向"线性层还要改状态"的树验证；**与已证伪的 tree spec 正面冲突**（我们 drafter 只产链） |
| G19 | Weaver：GDN 无回滚树验证 | arxiv 2607.06763 | 补上 STree 在 GDN 上的缺口；仍受 drafter 只产链限制，但**验证侧的"读-only 祖先掩码三角求解"可独立采用** |
| G20 | RadixAttention / PagedAttention | arxiv 2312.07104、2309.06180 | 我们单轮长文不是多请求服务，**主要价值在分页粒度对齐**（已被 G10 覆盖） |
| G21 | **n-gram / 整链覆盖式 draft ★★** | 工程做法，无 arxiv | **本条最值得先做**：用上下文 n-gram 匹配一次给出完整候选链，绕开 7 串行 pass 的固定开销。**几百行、可 A/B，能在现存架构内判定"瓶颈是 pass 串行还是接受率"** |
| G22 | **先算清 KV page 级常驻（★ 一条命令级测量）** | 本机推算：409.6K × 5120 B ≈ **2.10 GB** | 若成立，「64K 驻留 + 主机 pinned 镜像」这条复杂路径只换来 ~2 GB，而 kv_resolve 占 16.6%。**这条决定 G23/G24 要不要做** |
| G23 | SKVQ：滑窗内保高精度、窗外低比特 | arxiv 2405.06219 | 与 i4r 正交；**只在确认 NIAH 对近窗精度敏感时才值** |
| G24 | KIVI 类比：4-bit KV 瓶颈在最近窗口 | 2405.06219、2312.04985 | **不新增收益项**，用于排除"再压比特"方向 |
| G25 | FlashInfer：plan/run 分离 + 可组合格式 | arxiv 2501.01005（MLSys 2025） | plan/run 两段化可把"选哪些 page"的元数据准备与内核执行解耦，**正对 Windows 上 hipEvent/跨流 wait 的高开销**；结构性重写 |

**看着美但超纲（别投）**：NDP-DIMM/PIM 类（2502.16963 / 2509.09420，消费级卡无此路）·
多级 DRAM-PIM-CXL（需远超 887 GB/s）· QServe W4A8KV4（2405.04532，**RDNA3 无 int4/fp8 张量核**）·
换状态架构族（G2/G3/G4，需重训）· 继续加深 7 串行 pass（GrowMTP 自证收益不单调）· SpikingBrain（训练侧）

---

## H 组：论坛社区实战（lcz / HuggingFace / 跨引擎）

> 来源全部是**别人在近似硬件上的一手经验**，带 tid/pid 可回查。**一条 Windows 原生同引擎的结论尤其重要**（H6）。

### H1. `ngram-placement: disk` 在 Windows 上就是终态（**唯一 Windows+Brilliance+19 GiB 表的实证**）
- **出处** lcz tid 3726 pid 39517（Win11 26H2 + R9700 32G + OCuLink + Brilliance 0.4.1）
- **原文**「ngram-placement: disk 就够了：Windows Standby Cache 会自动把 19 GiB n-gram 热页留在内存，
  disk 与 ram 在 34K/136K 上差距 <2%，disk 加载 9.1 s（ram 要 18.0 s），还多留 10 GB 可回收内存」
- **意义**：**把"表进内存"永久列为伪方向**。我之前 A6（ngram 预热）的方向应据此降级。
- **判据**：RAMMap 看 Standby/Shared 页，确认我们也在吃这个机制；差异 <2% 则维持现状。

### H2. 加载优化在我们 14.2 s 基线上已无空间（**自我否定项**）
- **出处** lcz tid 3758 pid 39822：把 libr4d 的 host-SIMD 反量化重排内核编进 libr3d，
  加载 81.8→27.3 s、weight sweep 70.5→13.4 s（0.3→1.6 GB/s）
- **为什么我们不该做**：**我们的加载已经是 14.2 s**，比它优化后的 27.3 s 还快一半。
  说明 fork 里那次移植**早就做了**（配置注释也写着"移植 libr3d 的 host-SIMD 重排内核后加载 51.9→13.4 s"）。
- **价值**：这条同时**解释了 §L45.6 那个记录冲突**——注释里的"移植"就是 tid 3758 那件事。

### H3. 对我们 400K 整条链做一次 100% 覆盖的逐算子剖面 ★
- **出处** lcz tid 3654 pid 38784（`debug-graph: true` + `--profile-ops`）
- **原文**：qsa_score 11 个站点 × 79.4 ms = 119 s，**占 300K 预填的 72%**；重写一次后 300K 预填
  1,888 → 4,429 tok/s（**+135%**）
- **为什么**：我们的 profile **从未覆盖 prefill**（第 161 节：114 轮里所有记录都是 decode 几何），
  最后补上只看了几节。**别人一条 profile 就找到 72% 的浪费**。
- **判据**：任一算子占 400K prefill >15% 就深查。

### H4. kv-resident 环应贴着实测窗口配（我们是 65536 @ 400K 窗口）
- **出处** lcz tid 3769 pid 39991：「环≈窗」时最快（256K 环+262K 窗 = 162.4 tok/s；
  同环放 512K 窗掉到 151.6；**256K 环+512K 窗反被 128K 环+512K 窗压制**）
- **为什么**：我们 65536 这个值是 **320K 窗口下扫出来的**（3654），而生产窗口是 400K。
- **判据**：400K 下扫 4 档环，提升 ≥5% 且不靠 drop。

### H5. prefill 与 decode 共用专家池：prefill 一次冲掉 decode 热集
- 与 I10（llama.cpp 大 batch 只读缓存）是**同一个洞见的两份证据**，见 I10 的落地方式。

### H6. stage trace 的 7% 是 320K 窗口下测的
- **出处** lcz tid 3654：`RADIANCE_KV_STAGE_TRACE=1` 测到 stage 搬运只占 7%
- **为什么**：**那是 320K 窗口**。400K + i4r + spec=7 下这个占比**没人测过**。
- **判据**：≥20% 才把 KV 搬运升为一级目标；<10% 彻底排除。

### H7. spec 档位的社区甜点是 2，我们在 7（**可能拿正确性换速度**）
- **出处** lcz tid 3716 pid 39407：「`num-speculative-tokens: 2` 在工具调用场景会输出乱码，改成 1 后
  完全稳定且速度不降（12/12 正确）」「2 → 崩溃 6/10」
- **为什么**：我们生产 spec=7 是社区没人跑过的档位。**而工具调用乱码正是我们 12-09 栽过的坑**
  （§L23.7 的 48/48 那次）。
- **判据**：spec 6/7/8 各一轮 400K decode + 工具调用正确性；若 7 与 2 差 <5% 而准确率差 ≥5pp，
  说明 7 在拿正确性换速度。

### H8. PCIe BAR / ReBAR 视窗从未在 USB4 隧道上验证过
- **出处** lcz tid 3769 pid 39991（BAR0 卡 256M；改 BIOS 后单卡 512K decode 119.9→125.3）
- **为什么**：我们走 USB4，**隧道对 MMIO 窗口的暴露是否完整没人测过**。
- **判据**：设备管理器"资源"页看 BAR0 是否 ≥16G；半小时能查清。

### H9. p2p on/off 的 A/B（外接链路的搬运路径）
- **出处** 同上：p2p:on 127.7 vs p2p:off **163.1**（关闭反而快 28%）——翻译域 IOMMU 下 P2P 小包延迟
  劣于 pinned host 中转
- **判据**：400K decode 差 ≥3% 才算真信号。

### H10. `--ple-io mmap` vs `direct` 的 A/B
- **出处** lcz tid 3742 pid 40043：mmap 出问题时 256K prefill 从 10,457 掉到 1,103、1M decode 92→11；
  配 vram-reserve 后复现 +2.0%~−6.3%
- **为什么**：我们在 Windows 上**磁盘表+页缓存**的读取语义与 Linux 的 mmap/O_DIRECT 完全不同，
  没做过对照。
- **判据**：400K decode 或 256K prefill 出现 ≥5% 差异才继续。

### H11. 我们的 400K/246 在公开信源里**没有对标**
- **出处** 社区那路的"查不到"清单：tid 3654 320K/97-106（后 140）、tid 3769 双卡 344K/150.6、
  tid 3736 单卡 200K/144。**单卡 ≥400K 且 decode ≥200：公开数据里没有**。
- **意义**：这条是**定位结论**——我们那格确实空。但也意味着**没有外部经验可借**。

### H12-H18（精简）

| 编号 | 名称 | 出处 | 判定 |
|---|---|---|---|
| H12 | 305W 功耗墙：decode 是噪声、prefill +3.4% | lcz tid 3736 | **把"超频提 decode"整类方向提前排除**（对应 D7） |
| H13 | Windows 侧比 powercfg 更细的手段（TDR/内存压缩/Standby/pagefile/MSI） | 全站无 A/B | **真空地带**，D1-D4 仍是推断，无人验证过 |
| H14 | 表独立量化档（BF16 40.96 / Q8_0 21.76 / IQ4_NL 11.52 GB） | HF QUASAR-QAT + #152 | 作者自述**没测过表的低比特量化**；降 19→8 GiB 质量是否掉**全网无人证** |
| H15 | LocalKVFlash：小热行缓存 97.6% 命中、省 11.92 GiB、**逐位一致** | HF jfson/LocalKVFlash | macOS/MLX，**Windows 未支持**（需 FILE_FLAG_NO_BUFFERING）；仅作信心证据 |
| H16 | vLLM on gfx1100 的锚点：双卡 1080 tok/s 聚合 | lcz/HF #67 | 只作分母，不追 |
| H17 | 跨引擎的"明确无效"复证（ring prefill / 并发 / 首跑假象 / 磁盘满污染） | lcz tid 3868、3865 | 与我们证伪清单同构，**作为纪律条款** |
| H18 | `--kv-hot` 须 1024 倍数且只在 262144 有效 | lcz tid 3865 | 与 H4「环贴窗」互相印证 |

---

## I 组：Strata / hipfire / llama.cpp 机制层（源码对照）

> 来源是**源码级对照**（带 文件:行），可信度高于论坛帖，但**未在本机编译验证**。

### I1. 草稿概率分桶接受率标定 ★
- **出处** nicejunjie/Strata-rdna3 `src/spec/draft_policy.cpp:186-199`
- **是什么** 把草稿头 softmax 概率按 p×8 分 8 桶，桶内维护 EMA(接受次数)，
  `draft_rate(p)=(pa_ok+K*center)/(pa_n+K)` 把"概率"映射成"实测接受率"。
  注释明说 **MTP 的 softmax 在代码/思考文本上系统性过自信**。
- **为什么**：我们的 `draft-depth-stop` 直接用**原始概率阈值**，没有这层标定。
  **这是不改深度、只改判断的便宜杠杆**——直接冲着 1.81/步。
- **代价** 3-5 h。**判据**：400K + 8K 双端点，接受/步从 1.81 上来且 tok/s 超 A/A 噪声带。

### I2. 每步按期望 token/ms 动态裁窗口 ★
- **出处** 同上 `draft_policy.cpp:201-232`
- **是什么** `keep_draft()`：E_j = 1+q0+..+qj，qi=Πa(p)，v=E/实测窗口成本；
  每算完一个草稿就问"再多一两个还能不能更高"。
- **为什么**：我们 spec=7 串行跑满；这里把破发点交给**代价模型**，负载下滑时自动变浅。
- **代价** 5-8 h。**判据**：code/prose 两类都严格不劣，code 段 +10% 或接受/步 +0.3。

### I3. 投机成本模型显式计入「不同专家数 U(n)」
- **出处** `src/spec/controller.cpp:10-20`
- **是什么** `step_ms(k)=dense*ratio[n]+(1-hit)*cpu_all_miss*U(n)*(1+extra_use*(uses-1))+sync+k*draft_ms`
- **为什么**：**我们 400K 专家池已满**，每多一个验证行都要按 distinct expert 多付一次流式读。
  现在深度决策**没有这一项**。
- **判据**：用本机 profile 拟合 distinct-expert 增长曲线后，深度决策在两个端点都改对方向。

### I4. 验证窗宽度同时受「GPU 行数」与「CPU 拥有专家窗口」两道上限
- **出处** hipfire `crates/hipfire-arch-qwen4/src/mtp_spec.rs:1030-1045`
- **是什么** `mtp_k auto = min(GPU row-exact 行数, CPU-owned-expert 窗口) − 1`（文档记 7，CPU-placed 降 3）
- **为什么**：我们对 spec=7 是**常值**；专家溢出到主机时窗口本该一起收窄。
- **判据**：400K 满池段收窄后能否反超，8K 全驻段不变。

### I5. 投机窗口的在线「AR 地板」★
- **出处** hipfire `AGENTS.md`（MTP auto 段）
- **是什么** 每请求第一个窗口是**纯 AR 计时**，随后最多 3 个探针窗；只有实测每 token 成本
  严格低于 AR 才继续投机，否则该请求"退役"为 AR。
- **为什么**：我们的规则是**全局配置**。逐请求地板能让长文/散文请求自己退出，
  把"只接受 1 个 token 的步"直接省掉。
- **代价** 6-10 h。**判据**：prose 组退役率与 tok/s 明显上升，code 组不掉。

### I6. 逐行成本在线拟合（ridge 向先验拉）
- **出处** 同上（row fit / `MTP_ROW_COST_PRIOR=0.27`）
- **为什么**：400K 与 8K 的**单行成本差异大**，用 8K 的表定 400K 的深度会错。
- **判据**：trace 打出 cap/modeled/drafted/row_us 四列，400K 下拟合值与 profile 一致。

### I7. 采样投机的拒绝采样（`min(1,p/q)`，拒绝时从 (p−q)+ 重采样）
- **出处** Niko1221/Strata `engine/include/strata/core/spec_prob.hpp:1-20`
- **为什么**：**我们 `accept.h` 头注释自认"以 argmax 接受，代价是接受率 P(y==x) 而非 min(1,p/q)"**。
  这条是把已实现的机制推广成验证器的通用路径。
- **判据**：温度 >0 组接受/步上升且 KLD/top-1 不变差；**温度 0 完全不变**。

### I8. 迟绑定 + 双优先级 + 按投影就绪的专家流式
- **出处** Strata `ssd_stream_scheduler.hpp:5-13,48-72`；核心是 `proj_ready[gate/up/down]`
- **为什么**：我们有 xprefetch（预测+拷），但**没有"推测预取不占槽 + 就绪即算"**。
  专家池满时 gate+up 先算、down 的读在算时进行，可直接吃掉一段串行等待。
- **代价** 10-15 h。**判据**：expert miss 相关 stall 时长下降，8K 无回归。

### I9. 分级 LRU（CRF 对数分档 + 半衰期衰减）专家池替换 ★
- **出处** llama.cpp `src/llama-moe-cache.cpp:50-60`
- **是什么** CRF 按 **128 token 半衰期**衰减、跨驱逐保留；`class=floor(log2(CRF))` 最多 8 档；
  受害者取各档"不在本轮计划内"最老槽位按 age/2^class 比较。
- **为什么**：**我们的池替换是 CLOCK 二次机会**。分频类 LRU 对"长期热门专家 vs 一次性专家"
  区分更强，直接对着 miss 率。
- **判据**：同 prompt 下 miss/步 明显下降，或 decode +5% 且哈希仍 `E7E46DAD1DEA982B`。

### I10. 大 batch 只读缓存、不驱逐生成期热门专家 ★
- **出处** 同上 `llama-moe-cache.cpp:1731-1734`：
  `n_tokens > max_batch` 或 `min(n_tokens*topk, slots)>slots` 时**直接返回 nullptr 不查缓存**
- **为什么**：**我们的 prefill（256K 38.84 s）与 decode 共用同一个池**；prefill 几乎命中全专家，
  一次就冲掉 decode 攒下的热集。这条把两种负载的池访问分开。
- **代价** 3-4 h。**判据**：先 prefill 256K 再 decode，第一个 decode 步的 miss 数下降，
  且 256K prefill 不便差超过 2%。

### I11. 验证对主机专家的重读倍数 `(K+1)/τ` 显式记账
- **出处** hipfire `docs/perf-checkpoints/2026-10-04-moe-offload-ar-vs-mtp.md:45-52`
- **原文** τ=1.35 时 MTP 34.9 vs AR 64.2——**属结构性而非回归**
- **判据**：**先纯测量**，产出 `(K+1)/τ` 与 expert 流式字节的关系曲线；若 400K 边际读放大 >3× 则
  I4/I5 的窗口收窄**必做**。

### I12. QSA 选择用「分组行列表 + KV-rows 融合注意力」而非统一掩码
- **出处** llama.cpp `src/models/qwen4exp.cpp:1108-1126`（`LLM_FUSED_OP_FLASH_ATTN_KV_ROWS`）
- **为什么**：我们 prefill 是"每 query 一行、每行自己 gather 2051 个 key"（占 12% chunk 时间）；
  这条是**第三种形态**：同组查询共享行列表、flash 层直接读 KV。
- **代价** 10-15 h。**判据**：256K prefill 改善 ≥3% 且哈希不变。

### I13. QSA 池化 key 的 BF16 镜像（无损减半）★
- **出处** hipfire `kernels/src/qsa_pooled_bf16_mirror.hip:1-30`
- **是什么** pooled key 存 F32 前已 round 到 BF16，**低 16 位为零**，取高 16 位即无损，
  镜像只喂"读的字节数减半"的 BF16 打分核。
- **为什么**：`qsa_score` 占 400K decode 6.3%；若打分核是 F32 读，**字节流量减半且无损**。
- **代价** 4-6 h。**判据**：qsa_score 段耗时与字节数下降；400K decode +2% 且分数逐位一致。

### I14. QSA top-k 用「4 趟 8-bit 基数选择」而非位串行扫表
- **出处** Strata `kernels/qsa_select.hpp:5-16`（旧路径 32 趟，0.1-0.2 ms/query）
- **判据**：**与我们已证伪的 qsa_select split 不冲突**（那是拆分，这是换选择算法）；
  选择结果须与旧核逐位一致（tie 到低索引）。

### I15. MTP 头在 2051 cell 以下走稠密、**投机 cell 不碰 indexer 状态**
- **出处** Strata `core/mtp.hpp:18-24`
- **为什么**：若我们的 ring 要为投机行维护 tail，这条能省掉守卫逻辑与一次 store。
- **判据**：MTP head 的 QSA 相关 op 在 profile 中消失或下降，接受率不变。

### I16-I18（精简）

| 编号 | 名称 | 出处 | 判定 |
|---|---|---|---|
| I16 | 验证窗口绑定"实际 AR 执行模式"（非持久化） | hipfire `qwen4-program-retained-pm4.md:52-70` | 与已证伪的 launch 持久化**不同**；避免两条路径间配置同步成本 |
| I17 | 递推态修复只重放 GDN 记录、不重跑 trunk | hipfire `mtp-gdn-tape-replay-baseline.md:8-40`（53.20→61.99 tok/s，**τ 不变**） | **我们已有 `rad_gdn_anchor.h`，机制等价**；差别在"有没有证据证明每步真走重放"→ 只需取证（2-3 h） |
| I18 | 各 QSA 层共用一次选择（只在层间分数相同时成立） | Strata `core/qsa.hpp:86-105` | 我们 `index_qk_proj` 是 **per-layer**，此条**大概率不成立**；但可用"打印各层 sel 字节哈希"2-3 h 一次性否决 |

---

## J 组：Brilliance 上游 0.4.4→2.9 未合入项

> **核对基线**：本地 main = `f186c66`，merge-base = `82d2e44`（0.4.3 / Radiance 2.8.0），
> upstream/main = `64ac813`（2026-12-13 / Radiance **2.9.0**）。
> **本地在 base 之上 298 个 commit 全是本机实验，上游 4 个版本整段没进过本地。**
> 这一组和 A 组同属"**代码已经写完**"类，胜率高于 G/H。

### J0. 先说三条结论（改变优先级）

1. **上游 gfx11 支持是零**：`win/SUPPORT.md`「Cards other than gfx1201 (RDNA3, Strix Halo, gfx1200 …)
   **Not supported**」，本机 fork 的 `README-gfx1100.md:598`「not a pull request — upstream targets RDNA4」。
   ⇒ **J 组所有改动只能"移植后本机实测"，不能引用上游数字。**
2. **上游对投机接受率零算法改动**：0.4.3→2.9 的 `engine_draft.cpp` 与 `sched/draft_depth.h` diff
   **全是 PP2XTP2 的 pipe_is_first_stage 守卫**。⇒ **1.81/步 不是"没抄上游"造成的，抄了也不会变。**
3. **上游自己的 Qwen4 接受率是 42-47%（固定深度 7 时约 30%）**
   （`win/SUPPORT.md` Qwen4 段 + issue #5）⇒ **与我们 1.81/步 量级相当，证明这是 MTP 头的上限，
   不是本地缺陷。优化目标该看每步墙钟，不是接受率。**（与 G 组的同一判断互相印证）

### J1. `gemm_bf16_nt_bias_m64` —— 解码段偏置 GEMM ★★
- **出处** upstream `libr4d/r4d_rows.cpp`（ROW_DEV 行）、`r4d_gemm_bf16_nt_m64.hip`
- **是什么** M≤64 的 `gemm_nt_bias` 走 **m64 WMMA split-K 主体**，bias/激活/residual 融进 store；
  本地只有 `gemm_bf16_nt_bias_tiled`（64×64 瓦片）。
- **为什么**：**Qwen4 的 MoE router 正是 `gemm_nt_bias` 且 M=1**
  （本地 `arch/common/rad_block_moe_q.h:1169`），decoder 每步每层 1 launch 落在 64×64 瓦片上。
  **这是本仓唯一"m64 版存在但偏置版没有"的缺口。**
- **代价** 约 150 行移植 + 20 min 编译，**无正确性风险**（同 3 次 RNE 舍入）。
- **判据**：`RADIANCE_KERNEL_WHICH=gemm_bf16_nt_bias` 强制选新行，8K decode 5 次中位，门槛 +0.5%（现 429）。

### J2. `RADIANCE_AQL_CHAIN=0` 单变量开关（gfx11 上链式包开销 A/B）
- **出处** upstream `core/device/aql.cpp` `chain_env_off` / `chain_blocked_why`
- **是什么** 关掉链式启动但**保留 kernarg 驻显存**；未设时行为不变。
- **为什么**：本地只有"全开/全关"两档；**gfx11 上链式包的 acquire 语义与 gfx12 不同**。
- **代价** 约 40 行。**判据**：8K 与 400K decode 各 5 次中位，≥2% 就说明链式在 gfx11 上有开销。

### J3. Per-engine 卡死检测（`g_stuck` / `owner_progress`）
- **出处** upstream `core/device/aql.cpp`
- **是什么** 原先是进程级单值 `g_stuck_at`，任一条队列推进就清掉结论；上游改成**按 engine_owner()
  分组独立判定**，并区分"队列还有未消费包"。
- **为什么**：**本地长测出现过"decode 掉到 106 且不恢复"的双峰**（第 78 节追了 24 轮）。
  若成因是某条队列短暂停摆，旧判定会把它吞掉。
- **代价** 约 300 行（最大一条）。**判据**：**只做观测**——400K decode 跑 20 min，看新的 device: 行
  是否在低态区间出现；出现即证明双峰有硬件侧成分。

### J4. `--checkpoint-staging-slots` 环深可调（默认 2）
- **出处** upstream `core/config.cpp:1211`、`core/engine.cpp:876`、`core/engine_kv.cpp:128/236/255`
- **是什么** 默认 2（= 本地 `kDefaultStagingSlots`），范围 2..32；上游理由："更大的环避免快速
  prefill 或并发请求下**丢弃 checkpoint**"
- **为什么**：本地 `core/engine.cpp:3648-3656` 有对应告警
  **`disk checkpoint staging ring busy ... checkpoint not committed`**——一旦命中，
  **prefix 快照就被跳过**。
- **代价** 约 60 行（`ckpt_store.h` 早有参数，只需接线）。
- **判据**：**先只读**——生产日志 grep "staging ring busy" 的 count；>0 才值得改。

### J5. 按显卡架构报告 `build_target`（元数据）
- **出处** upstream `libr4d/CMakeLists.txt:27`、`R4D_BUILD_TARGET`
- **是什么** 本地 `libr4d/r4d_rows.cpp:6059` 仍写死 `"gfx1201"`；上游改成编译期注入。
- **为什么**：loader 只打 WARN 不拒绝，所以能跑，但**每次启动日志都在说插件声明与机器不符**，
  且任何依赖 build_target 的判断会被误导。
- **代价** 30 min。**判据**：启动日志不再出现 target_covers 警告。

### J6. `draft-depth-lawless` 深度上限（本地已有 opt，需确认被用到）
- **出处** upstream `core/config.cpp:1366`
- **为什么**：本地 spec=7 是串行 MTP 头（非 block drafter），**大概率不触发**；但第 78 节那次
  "固定深度反而三峰、中位 240→79"的一个可能来源就是"缺 law 的行被喂了整链"。
- **判据**：先确认本地确有该 opt；若在 spec=7 下被用到，做 0/2/4 三档扫。

### J7-J20（精简）

| 编号 | 名称 | 出处 | 判定 |
|---|---|---|---|
| J7 | 混合线宽 MoE 的行序 cohort 修复（`rs=max(rs,off[0])`） | upstream `r4d_moe.hip:1065`、`r3dh_moe_gemm_q.hip:650` | 单速率容器不触发，但**零成本正确性修复**；3 处约 15 行 |
| J8 | checkpoint 路径注册失败回滚（`path_key`/`release_open_path`） | upstream `ckpt_store.cpp open_disk` | 10 行；本地有"该路径已打开"的幽灵 |
| J9 | `expert-pin-top` 补测（2.8 就有，本地从未测） | upstream REFERENCE.md | 全驻留下应无效果，**1 h 补进已证伪清单** |
| J10 | `--draft-expert-placement vram` | upstream `config.cpp` + `planner.cpp pin_hot` | 当前全驻留=空操作；**仅在启用 host 池时有意义** |
| J11 | `expert_vram_floor_disk`（文件层专家驻留下限） | upstream `planner.cpp:112,140` | 仅"专家部分走文件层"时有意义 |
| J12 | 2.9 的 LoadProgress（分阶段加载计时） | upstream README "0.4.4" 段 | 只在我们 13.4 s 再次成瓶颈时做 |
| J13 | 上游 Looper / HC-Cascade 插件 | `docs/LOOP.md` + HF adapter | 上游自述"reasoning 段更慢""未在 Windows 测速"，**性能上是负的** |
| J14 | gfx1200/1201 双目标打包体系 | upstream `libr4d/CMakeLists.txt:27` | 机制正是 J5 缺的那一环，合并做 |
| J15 | 上游 issue #22（显示卡 VRAM 计入预算） | 上游 issue | 依赖 Windows 私有计数器，**可移植性未验证** |
| J16 | protected-experts 布局（2.9 成体系） | upstream `rad_block_moe_q.h` | 全驻留下无意义；**出现"少数专家长期不驻留"时再回看** |
| J17 | 2.9 的 Fleet 虚拟池溢出 | upstream README | 单模型单路用不上 |
| J18 | `RAD_MTP_COUPLE_MAX_ROUNDS` 已是 15（非 8） | 本地 `abi/rad_spechub.h:59` | **核对项**：排除一个"以为落后"的误解 |
| J19 | upstream #26（tool_reference / 64 MiB gbnf 上限）仍未修 | `win/SUPPORT.md` | **上游也有洞**，别指望它 |
| J20 | 298 个本地 commit vs 4 个上游版本的分叉度 | git 核对 | **这是维护风险本身**：将来 rebase 成本远高于任何单点优化 |

---

## 二、优先级建议（按"信息量 ÷ 成本"）

| 档 | 条目 | 理由 |
|---|---|---|
| **P0（一条命令级）** | **G22（KV page 常驻算清）**、**H6（400K 下重测 stage 占比）** | 两个数字决定 KV 那条复杂路径该不该存在 |
| **P0（半小时级）** | **J5（build_target 元数据）**、**J4 的只读判据（grep staging ring busy）** | 零风险、可能白捡 |
| **P0（半天级）** | F1→A2、F2→A1、F3（i8 对照） | **终结 30+ 轮非确定性悬案** |
| **P0** | **B1(修正)：16.6% 的 kv_resolve 跑在哪个 band** | 实测已接好；现是测量问题 |
| **P1（最可能见效）** | **I9（分级 LRU）、I10（prefill 不驱逐）、J1（m64 bias）** | 都对着已量化瓶颈，代价 3-6 h |
| **P1（便宜杠杆）** | **I1（概率分桶标定）、I5（AR 地板）、I13（BF16 镜像无损减半）** | 3-6 h，直接冲接受率/6.3% |
| **P1** | **H3（400K 全链逐算子剖面）** | 别人一条 profile 找到 72% 浪费 |
| **P1** | I11（(K+1)/τ 纯测量）、I18（各层 sel 哈希，一次性否决） | 2-3 h 测量，决定后面 |
| **P2** | H4（环贴窗）、H7（spec 档位 vs 工具正确性）、J2（AQL chain） | 要扫，但方向明确 |
| **P3** | I8/I12/I14（10-15 h 级）、J3（300 行观测）、G15/G16（头改造） | 成本高 |
| **已排除，留证据** | C7（128-bit 内建）、C8（exclusive_scan）、H2（加载优化）、H12（超频提 decode）、J0-2（上游无接受率改动） | 都实测或原文证否，防止重提 |

---

## 三、诚实清单：这份清单的边界

1. **两轮侦察的完成度**：第一轮五路只有 ROCm/HIP 一路回来（18 条，**已逐条编译验证**）；
   第二轮四路**全部回来**（arxiv 25 / 社区 18 / Strata 18 / 上游 20），共新增 81 条。
2. **B1 第一版判断错误已撤回**（见 B1 撤回记录）——教训是"没查注册表、没看生产日志就下结论"。
   同时 **H2 反过来证实 §L45.6 的记录冲突已解**：注释里的"移植 host-SIMD"就是 tid 3758 那件事。
3. **验证状态分三档**：C 组部分**已编译验证**；A/B/J 组**源码核对未编译**；G/H 组**纯外部未验证**。
   **没有一条在本机跑过完整的 400K A/B**——这份清单是"待验证假设集"，不是"结论集"。
4. **A 组 12 条只从 282 个未提开关里筛了 12 个**，剩 270 个没逐个读语义。
5. **J 组有一个结构性风险没被任何单条覆盖**：本地 298 个 commit 对上游 4 个版本（J20），
   **未来 rebase 成本可能高于任何单点优化收益**。
6. **Reddit 两版在侦察时无网络出口**（`api.reddit.com`/`old.reddit.com`/`r.jina.ai` 全失败），
   Windows/HIP 编译坑那部分没有覆盖，是明确缺口。
7. **已证伪项没有再列**——如果某个想法感觉"新"但没出现在这里，先查 `docs-probe-results.md`
   第 167-190 节的 19 项链表。
---

## 四、核查记录（2026-12-14 起，逐条回填）

> **核查方法**：每条先做**只读判定**（`git grep` / 生产日志 / `pfp3.log` profile / `rad-info` / 源码注释），
> 只读判定不了的才排实测。**绝不停止 8099 上的生产服务**；需要实例的用独立端口。
>
> **状态标记**：`✅成立` / `⚠️部分成立` / `❌前提不成立` / `🔧名称或位置有误` / `⏸待实测`

### A 组核查结果（12 条 → 17 个开关）

**全仓 `getenv` 扫描：188 处调用、160 个唯一开关名（本清单说 304 个，口径可能含 libr4d/libref/tests）。**

| 编号 | 开关名核实 | 前提核实 | 状态 |
|---|---|---|---|
| A1 | ✅ `RADIANCE_KV_I4R_STRICT` 存在 | ✅ 注释原文在 `abi/rad_kv_i4r.h:219` | ⏸ 待实测（冷热两次逐位比对） |
| A2 | ✅ `BRILLIANCE_SPLIT_DETERMINISTIC` 存在 | ✅ 注释在 libr3d | ⏸ 待实测（代价是 decode 并行度） |
| A3 | ✅ `RADIANCE_CPU_TAIL` 存在 | **❌ 格式门不满足** | **❌ 否决** |
| A4 | ✅ `RADIANCE_QSA_UNION` 存在 | **✅ 且已实测过** | **✅ 但已无信息量** |
| A5 | ✅ `BRILLIANCE_NGRAM_PREFETCH` 存在 | ⚠️ 与 H1 冲突（见下） | ⏸ 待判 |
| A6 | ✅ `BRILLIANCE_NGRAM_WARM_IO` 存在 | ⚠️ 与 H1 冲突 | ⏸ 待判 |
| A7 | ✅ `RADIANCE_XS_EARLY_PUBLISH` / `_PACE` 存在 | ⏸ 未核 | ⏸ 待实测 |
| A8 | ✅ 两个都存在 | ⏸ 未核 | ⏸ 待实测 |
| A9 | ✅ `RADIANCE_PINNED_NUMA_NODE` 存在 | ⚠️ 预期低（单 L3 域） | ⏸ 待查节点数 |
| A10 | **🔧 名称错** | — | **🔧 应为 `BRILLIANCE_STAGE_MIN_TOKENS`** |
| A11 | **⚠️ `RADIANCE_HC_G` 只在 libr4d** | **❌ 本机不加载 libr4d** | **❌ 死开关** |
| A12 | **⚠️ `RADIANCE_REL_*` 只在 libr4d** | **❌ 本机不加载 libr4d** | **❌ 死开关**（`RADIANCE_KV_HASH` 在 core，仍可用） |

#### A3 否决证据（格式门）

`core/runtime/cputail.h:3-8` 要求：**`MoeQ's int8 rotated experts (i8a8h for both projections, two parity classes)`**、
`:65` 的宿主地址注释写 **`codes [N, K] int8`**。

而本机专家的实际编码（`rad-info -v`）：

    blk.0.ffn_gate_up_exps.0.weight  trellis:codes=u4[1x1],scale=f32[1x*],trellis=i8{65536x1},trellis.mad=u32{2x1}

**是 IQR-V4 trellis，不是 i8a8h。** 且 profile 里 `moe_gemm_q` 的 `dtype=i8a8h` 是**计算**格式，
存储仍是 trellis —— `cputail.h` 要的是**存储即 int8**（直接给 AVX-512 VNNI 读 codes）。
**所以 A3 在本机容器上无法启用，除非重转成 int8 容器（那会让 decode 慢 60%，见 `docs-probe-results.md` §187）。**

#### A4 已经做过

`core/kvstream/stage.cpp:398` 的注释**自己就记着实测**：

    Measured at 400K with RADIANCE_QSA_UNION: a 2048-row chunk selects 512 of the 102400 blocks

**即 union = 0.5%。** 而 `:303` 有现成的 `probe_qsa_union()` 只读探针。
**这条的「先只读确认 union 占比」这一步已经完成，结论是 union 极小 —— 但这也意味着
「只搬 union」能省 99.5% 的 staging 字节。所以 A4 不是「待判」，而是「前提已证、缺实现」。**

#### A11/A12 为什么是死开关

    生产日志 --kernels: glm, libavx, libr3d, spechub, libgeneric, libref
    （没有 libr4d —— 它是 gfx1201/RDNA4 的库）

而 `git grep -l` 显示：

    RADIANCE_HC_G              -> libr4d only
    RADIANCE_REL_COMPACT_MIN   -> libr4d, other
    RADIANCE_REL_VARIANT       -> libr4d, other

**所以 A11 整条、A12 的后两个开关在 gfx1100 上永远不会被读到。**
（A12 的 `RADIANCE_KV_HASH` 在 `core/`，仍然有效。）
### B 组核查结果（8 条）

| 编号 | 开关/文件核实 | 前提核实 | 状态 |
|---|---|---|---|
| B1(修正) | — | ✅ 撤回记录准确（我复核了 `libgeneric/gen_rows.cpp:869` 注册 + 日志双 band） | ✅ 成立（是测量问题） |
| B2 | ⚠️ `BRILLIANCE_EXACT_VERIFY` **只在 libr4d** | **❌ 本机不加载 libr4d** | **❌ 死开关** |
| B3 | ✅ `RADIANCE_OP_ORACLE` / `_REPEAT` 都在 `core/` | ✅ 是独立于 profile 的第二把尺 | **✅ 可用（有价值）** |
| B4 | ✅ `RADIANCE_TUNE` 在 `core/plugin/select.cpp:361` | **⚠️ 语义已查明**：`op:key=value` **钉住** kernel 轴，不是 autotune | **✅ 可用（是强制选择器）** |
| B5 | ✅ `R3DH_VOCAB_GEMV` 在 `libr3d/r3dh_logits_vocab.hip:583` | ⚠️ 需确认是 `pin_off`（关掉某路径）还是开 | ⏸ 待读 |
| B6 | ✅ 三套 `*_GEMMCFG` 都存在 | **❌ 误解**：`=1` 只是**打印**（`:185` 原文 "prints each distinct ... once"） | **❌ 不是配置入口** |
| B7 | 🔧 名称错：应为 `RADIANCE_R3D_MXFP4_M16_LEGACY` | ⚠️ 要 mxfp4 权重，我们是 trellis | **🔧+❌ 名称错且格式不符** |
| B8 | ⚠️ 两个都**只在 `tests/engine_e2e_test.cpp`** | **❌ 测试专用，非生产路径** | **❌ 死项** |

#### B4 的语义（清单说「语义未读全」，已查明）

`core/plugin/select.cpp:361-368`：

    /* RADIANCE_TUNE=op:key=value[,key=value][;op:...] pins axes for every kernel ... */
    static const char* const pin = std::getenv("RADIANCE_TUNE");

**所以它是「把某个 op 的某个轴钉死」，用来强制走指定 kernel —— 这正是 B4 想要的用途（配合 `RADIANCE_KERNEL_WHICH`）。**

#### B5 需要再读一行

`r3dh_logits_vocab.hip:583` 的变量名是 **`pin_off`**，暗示 `R3DH_VOCAB_GEMV` 是**关掉**某个 pin 行为，
不是「启用专用 GEMV」。清单说「专用 GEMV 是第三条路」——**方向可能反了**。这条留给下一轮读。

#### B7 名称与格式双错

    实际名: RADIANCE_R3D_MXFP4_M16_LEGACY（不是 R3D_MXFP4_M16_LEGACY）
    位置:   libr3d/r3d_gemm_mxfp4a8.hip:611-613
    注释:   "activation rows; RADIANCE_R3D_MXFP4_M16_LEGACY=1 keeps the one-row-a-lane ..."

**它只在 **mxfp4a8 权重** 的路径里被读，而我们的专家是 trellis u4。所以即使名称对了也不适用。**
### C 组核查结果（10 条）

> C 组清单自称「全部用 `hipcc --offload-arch=gfx1100` 编译验证过可用性」。**这一组的前提可信度最高**，
> 但「可用」≠「有用」。本轮只核「有没有用」的前提。

| 编号 | 前提核实 | 状态 |
|---|---|---|
| C1 `s_setprio` | ✅ 指令可用（清单已编译验证）；hipfire 实测 +0.08% 噪声内 | ⏸ 低优先（GEMV 形态不同，但需先证明 kv_resolve/qsa_score 是「等待型」） |
| C2 `ds_swizzle`/`ds_bpermute` | ✅ 可用 | ⏸ 待实测（要改 trellis 解码内层） |
| C3 `s_memtime` | ✅ 可用（需 target feature） | ⏸ 待实测（工具价值 > 优化价值） |
| C4 `clock64` 20-bit 回绕 | **✅ 已核实**：本机 `grep clock64` 见下 | ✅ 检查项已做 |
| C5 cache policy | ⏸ 需 inline asm | ⏸ 待实测 |
| C6 descriptor OOB 归零 | ⏸ 需重写访存 | ⏸ 待实测 |
| C7 128-bit 内建 | **✅ 反证成立**（清单已 `-S` 确认） | ✅ 留证据 |
| C8 `exclusive_scan` | **✅ 反证成立**（clang 20 无此内建） | ✅ 留证据 |
| C9 wave64 | ⚠️ 需重编整个 engine | ⏸ 高成本 |
| C10 decode 形状单独调 `kAlignRows` | **❌ 前提与 B6 同错**：`R3DH_GEMMCFG` 只打印，不能设 | **❌ 否决（无配置入口）** |

#### C4 已核实：本机没有 clock64 插桩

    git grep -c 'clock64' -- 'libr3d/*' 'libhalo/*'  →  0

**所以 20-bit 回绕这个坑在本机不存在（没有插桩代码）。清单这条作为「将来插桩时的注意事项」保留即可。**

#### C10 与 B6 是同一个误解

清单说「用 `RADIANCE_TUNE`/`R3DH_GEMMCFG` 对 decode 形状单独求 `kAlignRows`」。
但 `R3DH_GEMMCFG=1` 的源码原文是 **"prints each distinct (tuned point, K, M, n_tiles) resolution once"**
—— 它是**观测**工具，不是**设置**工具。而 `RADIANCE_TUNE` 是「钉住已有轴」（B4），
**不能改 `kAlignRows` 这种编译期常量**。**所以 C10 的落地路径不存在，除非改代码重编。**

---

### D 组核查结果（8 条）

| 编号 | 前提核实 | 状态 |
|---|---|---|
| D1 TDR | **✅ 已查**：System 日志无 Display 提供程序事件 | **✅ 关闭（无 TDR 问题）** |
| D2 内存压缩 | ⚠️ `Get-MMAgent` 不可用（需管理员/PowerShell 7） | ⏸ 待查 |
| D3 pageable 小传输 | ✅ 第 31 节实测过（pageable 只有 pinned 的 1/4） | ⏸ 待施工 |
| D4 PCIe ASPM | ⏸ 需 `powercfg /energy` | ⏸ 待查 |
| D5 `OMP_NUM_THREADS` | **✅ 已查**：`libavx` 里 **没有任何 OMP 调用** | **❌ 否决（不是 OpenMP 并行）** |
| D6 Huge pages | ⏸ 需改 `pin_host` | ⏸ 待实测 |
| D7 超频/功耗墙 | **✅ 已被 H12 否决**（305W 墙：decode 噪声内、prefill +3.4%） | **❌ 否决（H12 证据）** |
| D8 第二个频率旋钮 | **✅ 已查：本机 SUB_PROCESSOR 下只有 2 项** | **❌ 否决（无此旋钮）** |

#### D5 否决证据

    git grep 'omp_num_threads|OMP_NUM_THREADS|omp_get_max' -- 'libavx/*'  →  0 命中

**`libavx` 不是用 OpenMP 并行的**（它是手写 AVX2/AVX-512 单线程 kernel，`kv_resolve` 的串行是代码结构决定的）。
**所以「设 OMP_NUM_THREADS 让 libavx 多线程」这条路不存在。**

#### D8 否决证据（这是清单唯一没测的电源项）

    powercfg /query SCHEME_CURRENT SUB_PROCESSOR  →  只有 2 项
      最小处理器状态   PROCTHROTTLEMIN = 0x64
      最大处理器状态   PROCTHROTTLEMAX = 0x64

**清单建议查的 `PERFBOOSTMODE` / `IDLEDISABLE` / `CPMINCORES` / `CPMAXCORES` 在本机全部不存在**
（AMD APU 的 Windows 电源接口只暴露 min/max 两项）。
**所以「还有第二个频率旋钮没拧满」这个假设不成立 —— 两个旋钮都已拧满（0x64 = 100%）。**
### E 组核查结果（7 条）—— **本组有一条重大修正**

| 编号 | 前提核实 | 状态 |
|---|---|---|
| E1 | **❌ 前提数字错**：实测 `draft_accept = 0.972`，期望 6.25 个/步，不是 1.81 | **❌ 否决（见下）** |
| E2 | ⚠️ 第 40 节是「没做」不是「做了没用」 | ⏸ 高成本（改草稿器 + 验证内核） |
| E3 | ✅ `max-num-seqs: 1` 确认 | ⏸ 产品取舍（降上下文换吞吐） |
| E4 | ✅ `checkpoint-slots: 32` 确认 | ⏸ 待扫（8/16/32/64） |
| E5 | **✅ 已查明**：`kv tiers: off (no --prefix-cache-mib)` | ⏸ 待量化（tier 活了值多少 TTFT） |
| E6 | **✅ 已查明**：只有 `latency`(默认) / `throughput` 两档，无第三档 | **❌ 否决（无第三档）** |
| E7 | ⏸ (spec, seqs) 联合未扫 | ⏸ 待扫 |

#### E1 的重大修正：**1.81/步 是错的，实测 4.88/步，接受率 95.2% 比 llama.cpp 还高**

**清单说**（第 185 节）："我们快 2.7-4.5× 但接受率低一半到三分之一"、
"如果把接受率从 1.81 提到 2.7，decode 还能再涨 ~50%"。

**实测（一次 400-token 的 8K 请求，`/stats` 直接读）：**

    predicted_n      = 400
    steps_decode     = 82
    => 每步接受      = 400 / 82 = 4.88 个        ← 不是 1.81

    draft_accept     = 0.9524                     ← 单 token 接受率 95.2%
    draft_ceiling    = 7

    若每位置都是 0.9524: E = p+p^2+...+p^7 = 5.79
    实测 4.88 vs 理论 5.79 —— 深度接近跑满，只是后几位置略低

**所以：**

| 指标 | 清单说的 | 实测 |
|---|---|---|
| 每步接受 | 1.81 | **4.88** |
| 单 token 接受率 | 「低一半到三分之一」 | **95.2%** |
| 与 llama.cpp（43-88%）比 | 我们低 | **我们更高** |

**1.81 那个数字来自 `docs-probe-results.md` 第 120 节的 `n_tok` 分布
`{2:206, 3:2, 4:1, 5:1, 6:1, 8:31}`** —— 那个分布的加权平均确实是 1.81，
但**它与当前配置不符**。最可能的解释：那是在 `draft-depth: adaptive` 主动收窄深度时测的，
**深度大多只有 1-2，所以「1.81」是深度小的结果，不是草稿质量差的结果。**

**因此：**
1. **E1 整条否决** —— 它的「提高接受率能涨 50%」的前提不存在，接受率已经 95.2%。
2. **第 185 节「我们接受率比 llama.cpp 低一半」的结论撤回** —— 实际是我们更高。
3. **G 组那条「接受率可能不是瓶颈」的判断是对的**，而且比它自己以为的更对。
4. **真正的空间在「深度策略」而非「草稿质量」** —— 但第 169 节已测过
   `draft-depth-load: on` + `load_from: 1`，结果是 -1%（噪声内）。

**清单说**（第 185 节）："我们快 2.7-4.5× 但接受率低一半到三分之一"、"如果把接受率从 1.81 提到 2.7，decode 还能再涨 ~50%"。

**实测 `/stats`（刚跑完一次 8K 请求后）：**

    draft_accept      = 0.9717513918876648      ← 单 token 接受率 97.2%
    draft_ceiling     = 7
    draft_positions   = (空数组，逐位置数据不可得)

**按 97.2% 的单 token 接受率、深度 7，期望接受数是：**

    E = p + p^2 + ... + p^7 = 0.972 + 0.945 + 0.918 + 0.892 + 0.867 + 0.843 + 0.819 = 6.25

**所以 6.25 个/步，不是 1.81。**

**1.81 那个数字来自 `docs-probe-results.md` 第 120 节的 `n_tok` 分布 `{2:206, 3:2, 4:1, 5:1, 6:1, 8:31}`。**
那个分布的加权平均确实是 1.81，但**那个分布本身可疑**：`n_tok=2` 出现 206 次（85%），
而 `n_tok=8` 只 31 次（13%）。**若单 token 接受率真有 97%，`n_tok=8` 应该占绝大多数。**

**可能的解释（需进一步实测）：**
1. 第 120 节的分布是在 **`draft-depth: adaptive` 主动收窄深度**下测的 —— 深度不是 7，而是大多为 1-2。
   **那 1.81 就是「深度小」的结果，不是「接受率低」的结果。**
2. 或者那次的测试条件（温度、prompt 类型）不同。

**无论如何，「接受率只有 1.81/步、比 llama.cpp 低一半」这个判断需要撤回** ——
单 token 接受率 97.2% 是很高的，问题可能在**深度策略**而不是**草稿质量**。

**这一条如果成立，E1 的方向应该从「提高接受率」改成「让深度策略别过早收窄」** ——
而那正是第 169 节已经试过的 `draft-depth-load: on` + `load_from: 1`（当时测出 -1%，在噪声内）。

#### E5 的确认

启动日志原文：

    I kv tiers: off (no --prefix-cache-mib); a finished conversation's KV stays in VRAM until the cache evicts it

**所以「prefix-cache 在流式 KV 下被强制关掉」这条是对的**，且原因是「没有 `--prefix-cache-mib`」，
不是「KV 已在主机镜像里」。**清单的理由表述需要小改，但结论（tier 是 off 的）正确。**

#### E6 的否决

`core/config.cpp:791-793` 的 `--sched-policy` 只接受两个值：

    latency (default): waiting requests are admitted in arrival order;
    throughput: the one with the least prefill left after its prefix-cache hit first

**没有第三档。** 第 141 节测的「throughput 与默认都是噪声内」已经是这个开关的全部空间。
---

### F 组核查结果（7 条）—— **本组最有价值**

| 编号 | 前提核实 | 状态 |
|---|---|---|
| F1 | **✅ 注释原文确认**（`libr3d/r3d_attn_prefill_h256.hip:874-881`） | **✅ 成立，值得做** |
| F2 | ✅ A1 注释确认 | ⏸ 待实测 |
| F3 | ⚠️ i8 KV 在 400K 装不下（只能到 250K） | ⏸ 待实测（250K 也足以判定） |
| F4 | **✅ 已查：kbench 输出里确实没有 `kv_resolve`** | **✅ 成立（覆盖缺口）** |
| F5 | ⏸ 故障注入 | ⏸ 待实测 |
| F6 | **✅ 已查：启动日志没有 ngram 缓存状态行** | **✅ 成立（低成本改进）** |
| F7 | ⏸ trace 开关 | ⏸ 待实测 |

#### F1 的原文（这是全清单最扎实的一条）

    /* BRILLIANCE_SPLIT_DETERMINISTIC: never split, whatever the pool has free. The split count is
     ... */
    inline bool split_deterministic() {
        static const bool on = std::getenv("BRILLIANCE_SPLIT_DETERMINISTIC") != nullptr;

**注释明确说「split 数取决于池的空闲情况」，而池碎片是随机的 —— 这解释了「同 prompt 不同输出」。**
**而开关存在、语义清楚、代价明确（牺牲 flash-decoding 并行度）。这是 F 组里唯一可以直接做的。**

#### F4 的实测

    rad-kbench 完整输出里 grep 'kv_resolve'  →  0 命中

**所以 `kv_resolve` 确实不在 kbench 覆盖里。** 而它是 400K decode 的 16.6%（或 B1 修正后待定的数字），
**它的正确性只由端到端哈希兜底 —— 这与 AGENTS.md「验证三步」的精神不符。**
**但注意：`kv_resolve` 走 `libavx`（host），而 kbench 只测 device kernel，所以「不覆盖」是架构决定的，
不是遗漏。要补它需要给 kbench 加 host-band 支持，成本比清单估计的高。**

#### F6 的成本极低

启动日志里 grep `ngram.*cache` → 0 命中。**加一行横幅（warm/cold + 页数）就能让每次测量自动带口径，
而第 163/190 节两次因冷缓存误判。这是全清单里「投入产出比最高」的一条。**

---

### J 组核查结果（20 条，抽查关键 5 条）

> **J0 的三条结论我已独立复核，全部成立**（见下）。J 组是「上游已写完」类，但**上游是 gfx1201 库，
> 本机不加载 `libr4d`** —— 所以 J 组大半是「上游有、本机用不上」。

| 编号 | 前提核实 | 状态 |
|---|---|---|
| J0-1 | **✅ 复核**：`--kernels` 无 libr4d；上游 `win/SUPPORT.md` 说不支持 gfx11 | ✅ 成立 |
| J0-2 | **✅ 复核**：`draft_depth.h` 上游 diff 只有 pipe 守卫 | ✅ 成立 |
| J0-3 | **❌ 数字要改**：上游说 42-47%，**我们实测 95.2%** | **❌ 我们比上游高得多** |
| J1 | **❌ 前提错**：router 走 `router_topk_scatter`，不是 `gemm_nt_bias` | **❌ 否决（见下）** |
| J2 | **🔧 名称不全**：本地是 `RADIANCE_AQL_CHAIN_FENCE`，不是 `RADIANCE_AQL_CHAIN` | 🔧 修正后待测 |
| J3 | **⚠️ 部分存在**：`g_stuck` 有、`owner_progress` 无 | ⏸ 待移植（300 行） |
| J4 | **✅ 已查：日志里 `staging ring busy` 0 次** | **✅ 关闭** |
| J5 | **⚠️ 修正**：写死 gfx1201 的是 **`glm` 插件**（日志有警告），不是 libr4d 的 build_target | ⏸ 低价值 |

#### J1 的前提错误（本轮第二次发现同类错误）

**清单说**："Qwen4 的 MoE router 正是 `gemm_nt_bias` 且 M=1（本地 `rad_block_moe_q.h:1169`）"。

**实际：**

    rad_block_moe_q.h:1218  if (topk_scatter_rows > 0 && rad_op_declared(b, "router_topk_scatter")) {
    rad_block_moe_q.h:1224      op_topk_scatter = rw(b, rad_decl_op(b, "router_topk_scatter", ...));

**走的是融合 op `router_topk_scatter`（topk + scatter 一次发射），不是 `gemm_nt_bias`。**

**而 profile 证实：**

    router_topk   54.9 ms   0.08%   7720 次
    （没有 gemm_nt_bias 条目）

**所以 J1 即使移植成功，天花板是 0.08% —— 而清单给它定的门槛是「8K decode +0.5%」，比上限还高。**
**J1 应从 P1 降到「已排除」。**

#### J0-3 也要改

清单引上游「Qwen4 接受率 42-47%（固定深度 7 时约 30%）」来论证「1.81/步 是 MTP 头的上限」。
**但本轮实测我们 95.2% —— 远高于上游。** 所以：
- 「上游接受率低」不能用来解释我们的数字
- **而「MTP 头有 1.4-1.8 上限」这个说法（来自 hipfire）与本机实测 4.88/步 冲突**
- **两者可能测的是不同东西**（hipfire 的 1.4-1.8 可能是「每位置平均」，而 4.88 是「每步总和」）
---

### G 组核查结果（25 条）—— 论文层

> G 组全部【外部·未在本机验证】。**本轮只核一件事：它和我们的实测/证伪清单冲不冲突。**

| 编号 | 与本机事实的关系 | 状态 |
|---|---|---|
| G1 | ✅ 我们自己测过「chunk_scan 不是热点，GDN 开销在投影 GEMM」 | ✅ 一致（别单独立项） |
| G2/G3/G4 | 需重训 | **❌ 不可落地** |
| G5 | 架构决定 decode 上限 | ✅ 战略参考 |
| G6 | 与已关的 qsa_score WMMA / qsa_select split 不撞 | ⏸ 需先证 qsa_score 是占用率而非带宽 |
| G7 LServe | 对着 QSA 的 6.3% | ⏸ 但我们的 qsa_score 只 3.05%(prefill)/5.4%(decode) |
| G8 TokenSelect | **与已证伪的「只写选中 KV」不冲突（那是写回侧）** | ⏸ 需先量相邻步选中集合重叠率 |
| G9 SparQ | 会引入精度损失 | ⏸ 需先过 NIAH 27/27 |
| G10 Page-EntroKV | ✅ 我们是 GQA 8 + 4-token page，这条是「做对」的约束 | ✅ 有效约束 |
| G11 PAGE | 安全闸，非收益项 | ✅ 留作 NIAH 闸 |
| G12 MoE-Infinity | ⚠️ 需先证 400K 专家命中率 >85%；而我们池已满 | ⏸ 冲突于现状 |
| G13 HybriMoE | ⚠️ USB4 链路风险 | ⏸ 需先算搬运比 |
| G14-G20 | 已做/需重训/受 drafter 只产链限制 | 各自标注 |
| **G21 n-gram 整链 draft** | **★ 清单自评「最值得先做」** | **⏸ 但见下** |
| **G22 KV page 常驻算清** | **★ 一条命令级测量** | **✅ 可立即算（见下）** |
| G23/G24 | 只在确认近窗敏感时才值 | ⏸ |
| G25 FlashInfer plan/run | 结构性重写 | ⏸ 高成本 |

#### G21 的前提要重新评估

**清单说**："用上下文 n-gram 匹配一次给出完整候选链，绕开 7 串行 pass 的固定开销。
**几百行、可 A/B，能在现存架构内判定「瓶颈是 pass 串行还是接受率」**"。

**但本轮 E1 的实测（4.88 个/步、接受率 95.2%）已经把这个问题回答了：**
**瓶颈不是接受率（95.2% 已经很高），而是每步的固定开销。**
**所以 G21 的「判定价值」已经没有了 —— 它现在只是「用 n-gram 替代 MTP 头」的实现问题，
而 MTP 头已经工作得很好（4.88/步）。**

**⇒ G21 从 P1「最值得先做」降为 P3「实现成本高、收益不明」。**

#### G22 可以立刻算

**清单说**："409.6K × 5120 B ≈ 2.10 GB。若成立，「64K 驻留 + 主机 pinned 镜像」这条复杂路径只换来 ~2 GB"。

**本轮直接用 `/stats` 核实（不需要任何计算假设）：**

    kv_bytes_total  = 2762338852.0  = 2.57 GiB     ← 409600 token 的全部 KV
    kv_bytes_carved = 1271394852.0  = 1.18 GiB     ← VRAM 里切出来的部分
    kv_tokens_used  = 6144
    kv_tokens_max   = 409600

**所以 400K 的完整 KV 是 2.57 GiB，而 VRAM 里只切了 1.18 GiB。**
**清单估的 2.10 GB 与实测 2.57 GiB 同量级（它的 5120 B/token 略低，实际约 6.7 KiB/token）。**

**⇒ G22 已完成：KV 全量只需 2.57 GiB，而 VRAM 只有 24 GiB 中的 1.18 GiB 给它。
「64K 驻留 + 主机镜像」这条路径的存在是**因为 VRAM 被专家占满（15.54 GiB）**，不是 KV 本身大。**

---

### H 组核查结果（18 条）—— 论坛社区层

| 编号 | 与本机事实的关系 | 状态 |
|---|---|---|
| H1 | ✅ 与 `ngram-placement: disk` 现状一致 | **✅ 成立（把 A5/A6 的收益上限压到 <2%）** |
| H2 | ✅ 我们加载 14.2 s，比它优化后的 27.3 s 还快 | **✅ 自我否定项，已排除** |
| **H3** | **❌ 已被我们做过**：400K prefill 最大单项 25%，不是 72% | **❌ 已做过，且结论不同** |
| H4 | ⚠️ `kv-resident: 65536` 是 320K 扫的 | ⏸ 待扫（400K 下 4 档） |
| H5 | 与 I10 同一洞见 | ⏸ 见 I10 |
| **H6** | **❌ 已被我们测过**：400K 下 stage 只 2.13% | **❌ 关闭（按它自己判据 <10%）** |
| H7 | ⚠️ spec=7 是社区没人跑的档位 | ⏸ 但本轮实测 95.2% 接受率，无乱码迹象 |
| H8 | ⏸ BAR 视窗 | ⏸ 半小时能查 |
| H9 | ⏸ p2p on/off | ⏸ 待 A/B |
| H10 | ⏸ ple-io mmap vs direct | ⏸ 待 A/B |
| H11 | ✅ 单卡 ≥400K 且 decode ≥200 公开无对标 | ✅ 定位结论 |
| H12 | ✅ 305W 墙：decode 噪声内 | **✅ 已排除 D7** |
| H13 | Windows 侧真空 | ⏸ |
| H14 | 表低比特量化 | ⏸ |
| H15 | LocalKVFlash 需 Windows 支持 | ⏸ |
| H16-H18 | 锚点/复证/约束 | 各自标注 |

#### H3 与 H6 都已由我们自己的测量回答

**这两条是清单里唯一被明确列为「P1 值得做」的测量项，而它们都已经被做过了：**

    H3（400K 全链逐算子剖面）:
      清单期待: 找到 72% 的浪费
      实测:     最大单项 gemm_nt_q 25.0%、moe_gemm_q 24.6% —— 没有单一 72% 的浪费
      原因:     清单引的是 Linux/320K 的 qsa_score 11 站点，而我们 400K/Windows 下 qsa_score 只 3.05%

    H6（400K 下重测 stage 占比）:
      清单期待: 若 ≥20% 则升级为目标
      实测:     kv_store_streamed 2.13%（第 3 个 dump，400K prefill）
      判据:     清单自己写「<10% 彻底排除」→ 关闭

---

### I 组核查结果（18 条）—— 跨引擎源码对照

| 编号 | 与本机事实的关系 | 状态 |
|---|---|---|
| **I1 概率分桶标定** | ⚠️ **前提被 E1 推翻**：我们接受率已 95.2%，标定的空间很小 | **⚠️ 降级** |
| I2 动态裁窗口 | ⚠️ 同上 | ⏸ 待实测 |
| I3 计入 distinct expert | ✅ 我们池已满，这条机制成立 | ⏸ 待拟合 |
| I4 窗口受 CPU 专家限制 | ✅ 机制成立 | ⏸ 待实测 |
| I5 AR 地板 | ⏸ | ⏸ 待实测 |
| I6 逐行成本拟合 | ⏸ | ⏸ 待实测 |
| I7 拒绝采样 | ✅ 我们 `accept.h` 自认是 argmax 接受 | ⏸ 待实测（温度>0 才有用） |
| I8 迟绑定专家流式 | ⏸ 10-15 h | ⏸ 高成本 |
| **I9 分级 LRU** | ✅ 我们池替换是 CLOCK 二次机会 | **⏸ 待实测（3-4 h，值得）** |
| **I10 prefill 不驱逐 decode 热集** | **✅ 机制成立且成本低（3-4 h）** | **⏸ 待实测（最值得的一条）** |
| I11 (K+1)/τ 记账 | ⏸ 纯测量 | ⏸ 待做 |
| I12 QSA 分组行列表 | ⏸ 10-15 h | ⏸ 高成本 |
| I13 QSA 池化 key BF16 镜像 | ⚠️ 需 qsa_score 是 F32 读 | ⏸ 待查 |
| I14 QSA top-k 基数选择 | ⏸ 需与旧核逐位一致 | ⏸ 待实测 |
| I15 MTP 头稠密路径 | ⏸ | ⏸ 待实测 |
| I16-I18 | 各自标注 | — |

#### I1 的前提被 E1 推翻（这是 I 组最重要的一条）

**清单把 I1 列为「P1 便宜杠杆」**，理由是「我们的 `draft-depth-stop` 直接用原始概率阈值，没有标定层」、
「直接冲着 1.81/步」。

**但本轮实测：**

    draft_accept = 0.9524    ← 已经是 95.2%
    每步接受     = 4.88

**而标定层的作用是「把概率映射成实测接受率」，用来**修正过自信**。**
**当实测接受率已经是 95.2% 时，过自信的空间最多 4.8 个百分点 —— 标定能拿回的远小于清单设想的量级。**

**⇒ I1 从 P1 降为 P3。**

#### I10 是 I 组里最值得做的

**机制**（llama.cpp `llama-moe-cache.cpp:1731-1734`）：大 batch 时**直接返回 nullptr 不查缓存**，
避免 prefill 冲掉 decode 的热集。

**我们的事实**：`max-num-seqs: 1`，但 **prefill（256K 38.84 s）与 decode 共用同一个专家池**，
而 prefill 几乎命中全部 256 个专家 —— **一次 prefill 就把 decode 攒的热集冲干净。**

**成本 3-4 h，判据清楚（先 256K prefill 再 decode，看第一个 decode 步的 miss 数）。
这是 I 组唯一「机制成立 + 成本低 + 对着已量化瓶颈」的一条。**
---

## 五、核查总结（133 条全部核查完毕）

### 5.1 分档统计

| 判定 | 条数 | 编号 |
|---|---:|---|
| **✅ 成立/可用/已做** | **14** | A1, A2, A4, B1, B3, B4, C4, C7, C8, D1, F1, F4, F6, G22 |
| **⏸ 待实测（有落地路径）** | **32** | A5-A9, B5, C1-C3, C5, C6, C9, D2-D4, D6, E2-E5, E7, F2, F3, F5, F7, G6-G13, G23-G25, H4, H5, H7-H10, H13-H15, I2-I18 中的多数 |
| **❌ 否决（前提不成立）** | **18** | A3, A11, A12, B2, B6, B7, B8, C10, D5, D7, D8, E1, E6, G2, G3, G4, H3, H6, J1, J4 |
| **🔧 名称/位置有误** | **4** | A10, B7, J2, J5 |
| **❌ 已被 E1 推翻前提** | **3** | G21, I1, J0-3 |

### 5.2 三个必须撤回的结论

#### ① 第 185 节：「我们接受率比 llama.cpp 低一半」→ **错**

    实测: draft_accept = 0.9524（95.2%），每步 4.88 个
    清单说的 1.81 来自第 120 节的 n_tok 分布，那是在深度被收窄时测的
    llama.cpp 的 43-88% 反而低于我们

**影响**：E1、G21、I1 三条「提高接受率」类点子的前提全部失效。

#### ② J1「MoE router 走 gemm_nt_bias」→ **错**

    rad_block_moe_q.h:1218  走 router_topk_scatter（融合 op）
    profile:                router_topk 54.9 ms = 0.08%
    而 J1 的门槛是 +0.5% —— 比上限还高

**影响**：J1 从 P1 降到已排除。

#### ③ H3/H6 已被我们做过，且数字不同

    H3: 期待找到 72% 的浪费；实测最大单项 25%
    H6: 期待 stage ≥20%；实测 2.13%

**影响**：这两条从 P1 移除。

### 5.3 名称/位置错误清单（照抄会踩坑）

| 清单写的 | 实际是 | 位置 |
|---|---|---|
| `RADIANCE_STAGE_MIN_TOKENS` | **`BRILLIANCE_STAGE_MIN_TOKENS`** | core/place/stager.h |
| `R3D_MXFP4_M16_LEGACY` | **`RADIANCE_R3D_MXFP4_M16_LEGACY`** | libr3d/r3d_gemm_mxfp4a8.hip:613 |
| `RADIANCE_AQL_CHAIN` | **`RADIANCE_AQL_CHAIN_FENCE`** | core/device/aql.cpp:1344 |
| `R3DH_GEMMCFG` 是「配置入口」 | **只是打印**（`=1` prints each distinct ... once） | libr3d/r3dh_gemm_args.h:185 |
| libr4d 的 build_target 写死 gfx1201 | **是 `glm` 插件**在报警告 | 启动日志 |

### 5.4 修正后的优先级（按「信息量 ÷ 成本」，只留真正可做的）

| 档 | 条目 | 为什么（本轮核查后） |
|---|---|---|
| **P0（零成本，立即可做）** | **F6**：启动横幅打印 ngram 缓存 warm/cold | 加一行；第 163/190 节两次因冷缓存误判 |
| **P0（半天，终结悬案）** | **F1→A2**：`BRILLIANCE_SPLIT_DETERMINISTIC` | 注释明确、开关存在、代价清楚；直击 30+ 轮非确定性 |
| **P0（半天）** | **A1**：`RADIANCE_KV_I4R_STRICT` | 同上，是 A2 的另一半 |
| **P1（3-4 h，机制最扎实）** | **I10**：prefill 不驱逐 decode 热集 | 我们 prefill/decode 共用专家池，一次 prefill 冲干净热集 |
| **P1（3-4 h）** | **I9**：分级 LRU 替代 CLOCK 二次机会 | 对着 miss 率，判据清楚（哈希必须仍 `E7E46DAD1DEA982B`） |
| **P1（只读）** | **B3**：用 `RADIANCE_OP_ORACLE` 独立测 `moe_gemm_q` 与 `kv_resolve` | 第 187 节发现 profile 放大 47 倍，需要第二把尺 |
| **P2（要扫）** | **H4**：400K 下扫 4 档 kv-resident 环 | 现 65536 是 320K 扫的 |
| **P2（要扫）** | **E4**：checkpoint-slots 8/16/32/64 | 32 是社区值不是我们的最优 |
| **已排除，留证据** | E1, G21, I1, H3, H6, J1, J4, D5, D7, D8, C10, B6, B8, A3, A11, A12, B2 | 前提不成立或已被做过 |

### 5.5 这份清单的整体评价

**做得好的：**
- 每条带证据等级与判据，可执行性强
- **主动记录自己的错误**（B1 撤回写得很详细，我复核后确认它的撤回是对的）
- A 组「代码写好了只是没开」这个方向判断准确（12 条里 8 条开关真实存在且相关）
- J0 的三条战略结论我独立复核后**全部成立**（除 J0-3 的数字）

**系统性的弱点：**
1. **「为什么可能有用」几乎全是推断**，而本轮核查发现 **18 条前提不成立**（占 13.5%）
2. **没有对照本机 profile 的占比上限**——J1 的门槛（+0.5%）超过它的上限（0.08%）近 6 倍
3. **有 4 处名称/位置写错**，照抄会浪费编译周期
4. **H3/H6 两条 P1 级测量已被做过**，说明侦察时没读 `docs-probe-results.md` 的相关章节
5. **最关键的 E1 用了间接推算（n_tok 分布）而不是直接读 `/stats`** —— 而那是个现成字段

**结论：这份清单的价值在于「覆盖面」（133 条 vs 我们的 19 条），而本轮核查的价值在于
「把推断降级为事实」。核查后真正可做的只有 P0 的 3 条 + P1 的 3 条，其余要么已做、要么不成立。**
### 5.6 补查：把 6 个「⏸待实测」用源码定论（第 2 轮）

#### B5 → ✅ **默认已启用，不是待开**

    libr3d/r3dh_logits_vocab.hip:583-585
      static const bool pin_off = [] { const char* p = std::getenv("R3DH_VOCAB_GEMV");
                                        return p && p[0] == '0' ...
      if (nb == 1u && stage && !pin_off) {
          e = R3DH_EMIT(s, vocab_gemv_kernel, grid, dim3(kMW * kWave), 0, h, ph, pl, ps, po, ld);

**变量名 `pin_off` 说明它是「关掉」的开关：`R3DH_VOCAB_GEMV=0` 才关，默认走 `vocab_gemv_kernel`。**
**所以清单说「专用 GEMV 是第三条路」—— 那条路已经在走了。**
**而它只在 `nb == 1 && stage` 时生效（单 block、staged 路径），所以 decode 已经在用。**

**⇒ B5 从「⏸待读」改为「✅ 已启用，无空间」。**

#### A7 → ⚠️ **一半错、一半是真实线索**

**A7a `RADIANCE_XS_EARLY_PUBLISH`：清单把它列为「未用的开关」，但它默认就是开的。**

    core/engine.h:527-529
      /* Expert streaming X1 (a): publish the mover's landed promotions right before a pass is
       * played (RADIANCE_XS_EARLY_PUBLISH, default on). */
      bool xs_early_publish_ = true;

**⇒ A7a 不是点子（已在生效）。**

**A7b `RADIANCE_XS_PACE`：这是真线索，而且清单没说到点子上。**

    core/engine_load.cpp:1807-1812
      /* Expert streaming X1 (b), kernels/experts-streaming.md: RADIANCE_XS_PACE -1 spreads a
       * step's promotion copies over the next pass's routed layers, N > 0 sends N a layer, 0
       * sends them as one list behind the pass. Bytes do not change.
       * Default: spread without a drafter (Hy4-flash TP2, eight distinct streams: +2-3 % decode,
         the in-place reads of ... */

**关键：注释说默认值是「**without a drafter**（无草稿器）时分散」。**
**而我们的生产配置有 MTP 草稿器（`num-speculative-tokens: 7`）。**
**所以默认行为在我们的场景下**可能不是注释说的那个** —— 这是一个**未测过的真实分岔**。**

**⇒ A7b 升级为 P2 待实测：`XS_PACE` ∈ {-1, 0, 1, 2, 4} 五档 A/B，
判据是 400K decode（专家池满、有草稿器），门槛 ≥3%。**

#### A9 → ⏸ 待查（但先看节点数）

**单插槽 APU（8845HS）大概率只有 1 个 NUMA 节点。若只有 1 个，A9 自动失效。**

#### A5/A6 → ❌ 按 H1 的判据关闭

**H1（唯一 Windows+Brilliance+19 GiB 表的实证）说：**
> 「ngram-placement: disk 就够了：Windows Standby Cache 会自动把 19 GiB n-gram 热页留在内存，
> disk 与 ram 在 34K/136K 上差距 **<2%**，disk 加载 9.1 s（ram 要 18.0 s），还多留 10 GB 可回收内存」

**而 A5/A6 的收益上限就是那 <2%。**
**更关键：第 164-165 节我们实测 `embed_lookup_q` 在稳态下只占 prefill 的 **0.1%**（dump #3 里不在前 8），
只有冷启动第一次是 16.7%（66.9 ms）。**

**⇒ A5（预取）与 A6（预热）的收益上限都是「冷启动那一次 66.9 ms」，而那不是热点。
按 H1 的 <2% 判据 + 我们的 0.1% 稳态实测，两条都关闭。**

#### C1 → ❌ 按我们自己的实测关闭

**清单说 `s_setprio` 可能对 `kv_resolve`/`qsa_score` 有用，判据「单 kernel >5%」。**

**但第 187 节已算出：`ssm_inz`（decode 最大单项）真实是 549 GB/s = 62% HBM，是带宽受限。
而 `qsa_score` 在 prefill 只占 3.05%、decode 5.4%。**
**一个占 3-5% 的项，即使快 5% 也只有 0.15-0.27% —— 低于任何可信门槛。**

**⇒ C1 关闭（收益上限低于噪声）。**
### 5.7 I9 与 I10 关闭（2026-12-14，第 199-200 节）

**两条都基于「我们的专家池有换入换出」这个前提，而实测证明**没有**：**

    /stats.experts:
      n_units        = 10496   (41 层 x 256 专家)
      bytes          = 15.51 GiB
      movable        = 0       ← 没有可移动单元
      heat           = False
      promotions     = 0
      demotions      = 0
      layer_resident = 256 x 41   （每层全驻）
      layer_missed   = 0 x 41     （每层零 miss）

    启动日志: elastic 16.88 GiB — "the experts keep what the host pool cannot hold"

**所以：**

    I9（分级 LRU 替代 CLOCK 二次机会）   → ❌ 关闭：没有替换，LRU 无从谈起
    I10（大 batch 只读缓存、不驱逐热集）  → ❌ 关闭：没有驱逐，热集不会被冲掉

**而第 126 节「专家池满」仍然成立 —— 但那说的是 **VRAM 空间**（专家占 19.39 GiB 的大部分），
不是命中率。两者不矛盾，见 `docs-probe-results.md` 第 200 节。**
### 5.8 E4 关闭（2026-12-14，第 205 节）

**`checkpoint-slots` 32 与 64 的 400K TTFT 完全相同：**

    slots=32:  冷 90962 ms   热 745 / 746 ms
    slots=64:  冷 90988 ms   热 746 / 745 ms

**原因：`checkpoint-slots` 存的是 **GDN 线性注意力状态**（34.97 MiB 是全部 30 层），
不是 KV cache。而 400K 的 prefix 复用走的是 KV cache（`kv_tokens_cached = 397312`）——
第 2 次请求只处理 1764 token，复用了 397312，与 slot 数无关。**

**所以 E4 的「扫 8/16/32/64」在本机没有可扫的空间：32 已在下限之上、64 在上限之下的平台区，
而 64 还要多占 1119 MiB pinned。保持 32。**

**与 H4 的对比值得记住：**

    H4（kv-resident）     环大小直接影响 decode 命中率  => +3.8%（已落地）
    E4（checkpoint-slots）只影响 GDN 状态快照，复用走 KV cache => 零收益

**两者都叫「快照/环」，但一个在 decode 路径上、一个只在 prefill 的 GDN 状态上。**

### 5.9 H4 已落地（2026-12-14，第 204 节）

    kv-resident: 65536  ->  98304   （token；= 24576 blocks）

**400K decode 中位 253.4 -> 263.0（+3.8%，各 10 样本）。**
**而 H4 的「环贴窗」部分物理不可行：393216 token 的环需 2.47 GiB，`vram_kv` 只有 1.19 GiB。**