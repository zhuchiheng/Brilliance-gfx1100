# Nibbler 0.4.4→0.4.14+HEAD 引擎变更挖掘报告（对 Radiance fork / gfx1100 的可搬性）

调研对象：HelgeMagnusKeck/Nibbler，本地 3bf184a（0.4.4）→ origin/main 97b94f3（0.4.14 后仅 README 改动，PR #45/#46 无引擎内容）。
他们的机器：RTX Spark N1X（sm_121a，128 GB 统一内存，MSVC Arm64 + CUDA 13.5）/ DGX Spark GB10（Linux）。**不同硬件不同引擎**（NVFP4 tensor core、TMA、warp-specialized kernel）；判决按「机制是否与硬件无关」分层。
方法：git log/show 全量 63 提交 + `git show origin/main:BENCHMARKS.md` + `docs/memory.md` + GitHub releases/PR #39-#44 body（API 2 次）。

## ① 实质变更清单（按主题分组）

### A. 会话缓存 / 逐出策略（issue #6 系列，硬件无关）
- **6d07670**「Issue #6: older versions of a conversation are evicted first」：`ConvCache::lru()` 改为**已分支（branched）的旧版会话先逐出**——agent 模板每轮重渲染最后答案、在缓存上 fork，旧版因子请求变新而按 age 活得比等待中的 agent 更久；56/56 命中是旧版（src/engine/cache.cpp:165-186 `lru()`，比较键 `v.branched != b.branched ? v.branched : v.stamp < b.stamp`）。
- **1619b62**「/metrics engine.cache counters」：Stats 加 `takeovers/forks/evictions_snapshots/evictions_pages/evictions_branched/snapshots_thinned`（src/engine/cache.h:80-110），回答「缓存为什么逐出」。
- **2ccdb20**「Many agents」：快照池自动规则改为 **8/slot、≥64、≤128（kSnapAutoPerSlot/kSnapAutoMax），snap_stride 再 ×1.5**；统一内存 KV cap = 每 slot 全 context ×1.25、≤64 GiB、留 10 GiB（src/engine/memplan.h:37-63 kKvAutoMaxUnifiedGiB 等）；`--prompt-slice-ms`（写者解码轮之间长 prompt 读继续跑，batch.h:30-37，8 agent 首 token 18.5→4.5 s）；`/metrics` engine.cache 计数（engine_api.h CacheStatus）。
- **b0b1ba5**（0.4.9）内：快照池满时**先丢单快照再丢整会话**（12-agent 跑 2 倍速）。
- **edb531c**：`cache_prompt: false` 冷读不保留（llama.cpp 兼容开关，batch.cpp:172-233）。

### B. 0.4.9「faster defaults」（b0b1ba5，src/server/main.cpp 帮助文本 + engine core_options）
把**已过质量门禁的选项翻成默认开**：prompt r16 / gdnc（分块 GDN scan，~4-5% 更快）/ hc2 / a16；wide copy rounds 128（确认拷贝后单轮最多验 128 行，rewrite/edit +8-61%）；Key16（qsa 注意力选择用 16-bit index key 副本，660 B/token，-5% tokens）；snap-stride 8192（长 prompt 每 8192 token 存快照）；kv8（int8 KV，1.86× tokens/GiB）。实测 vs 0.4.8 默认：读 8K/32K/128K +13/+15/+16%，rewrite +52%，edit +19%，新代码不变。
同提交：**OpenAI `prediction` 字段→copy drafts**（客户端回传期望文件；行号文件 edit +204% greedy/+186% sampled，同 tokens）；W4 side file v3 公开、`--no-w4` 可选；call guard；NIBBLER_CACHE_TRACE。

### C. 0.4.10-0.4.14 引擎内核/调度（release commits 携带：a5ed221=0.4.11、96fb735=0.4.12、1e6b9f6=0.4.13、a9314a3=0.4.14，均为 squash 大提交）
- **0.4.11（a5ed221）**：8-bit prompt 产品 TMA-fed tiles；量化码由产出行的 kernel 顺带写（省一遍行遍历）；hc level-3 bulk copy chunk 读；prompt_sel8 v3；**partitioned top-k（decode >256K）**；drafter 块注意力 2+ slots；热 draft id 按模型输出排名。全部同输出位。
- **0.4.12（96fb735）**：**线性注意力状态日志重放**——每 slot 16 位置的小 log，下轮先重放再写自己的行，状态每 16 位置写一次而非每轮（scan+prep -16-17%，1 和 8 slots 同）；8-slot 线性注意力准备单波；hc decode 读共享 operand；24-32 行 8-bit 产品 shared-memory staging；**routed expert scales 5-bit 相对码（sc5，本 checkpoint 无损）**；drafter 5-8 请求 kernel 重排（-0.6 ms/轮）；head screen 流式 chunk maxima；最短 prompt 先读+封顶；draft 代价模型按实测轮重拟合；**copy matching 跨行号视图 + rename 重放（轮数 1.5-8.7×少）+ 从非 draft 轮学习**；`--copy-corpus`；强制工具调用只写 offered name；**Ultra mode**（`--ultra --block-verify`，lossy，loose gate：KL≤0.1 code、top token ≥93%；写 +4%、新代码最高 +20%、8 并发 +10-12%）。
- **0.4.13（1e6b9f6）**：16-32 请求**共享验证轮（33-128 行）**，drafter/dense/experts/shared expert/head screen 全套 kernel（16 并发 +30%、32 +56%；32 slots 1,037 tok/s）；cat -n 行号文件 copy 权重（edit 538→631，+17%）；载入步重叠（start 8.9→7.5 s）；`--agent-slice-ms`；结构化输出（JSON schema→grammar，GPU 上 mask）；tool call 修正（Mistral #8/#10）。
- **0.4.14（a9314a3，84 files +8833）**：**短 prompt 合读**（≤16 请求 <4096 新 token 共享一遍权重，首 token 169 vs 335 ms）；**`--kv-disk-dir` 会话缓存跨重启**（disk_store.cpp/cache_disk.cpp，16K 会话重启后首轮 183 ms vs 2.7 s，MRU 8 GiB 上限）；**`--kv-on-demand`**（缓存按需占 GPU 显存、空闲归还，VMM：src/gpu/vmm.cpp + lab/vmm）；**read ahead**（空闲时按客户端形态预读上一答案，下一轮首 token 45-57 vs 129-360 ms）；**exact repeats**（同 prompt 重发立写：20K prompt 18-20 vs 570 ms）；**drafter 单遍吃 prompt**（2K prompt 2.0-2.6 vs 5.7-6.7 ms）；**diff/JSON copy views**（prompt lookup 按 +/-/空格或 JSON-escape 复制行：diff 5.9 vs 4.1、apply_patch 7.8 vs 4.7、JSON 28.1 vs 12.7 tokens/轮）；Linux 停机等内存归还、W4 side file 出 page cache；删 fallback 开关（k8-tma/qfuse/pick-parts/sc5 恒开）。

### D. Linux 启动 / pinned memory（9b0d2e1，0.4.7-0.4.8）
- src/gpu/arena.cpp：Linux 默认 **mmap→多线程逐页 fault-in（≤16 线程，256 MiB/线程门槛）→cudaHostRegister(Mapped|Portable)**；`NIBBLER_PIN_MODE=register|alloc`、`NIBBLER_PIN_THREADS`、`NIBBLER_PIN_HUGE`。lab/pin 实测：单线程 fault 2.4 GiB/s（WSL），16 线程 ~18 GiB/s；cudaHostRegister 8 GiB 仅 0.25-0.4 s。
- 0.4.8：**pin 与读权重重叠**（GB10 ~1 GB/s 盘省 3-4 s/启动，49.7 vs 52.6-53.7 s）。

### E. 质量门禁（b7ea2f5/e49d85c 只是 README caption；门禁本体在 tests/gate）
每个 lossy 变更（8/4-bit 权重、8-bit 激活、近似 head）必须过 **tests/gate**：重放 35 文档、34,860 位置（chat/code/copy/agent 流量），对照无捷径的 NVIDIA checkpoint 本体：**KL ≤0.005/变更、≤0.02 合计（95% 界）、top choice 一致率达标**；全模型 KL 0.0275（llama.cpp 0.0299）、GPQA Diamond 86.7（BF16 86.5）。Ultra mode 走自己的 loose gate。48 个测试 run 每 merge 前跑。

### F. 纯文档/README（跳过）
6c76da3、26b2ad1、d2495c9、794f4cd、e7558f7、e49d85c、b9f6651、2fcc454、6d76e8e、c13e434、6cc3514、bfd9071（公开树裁剪+64GB 确认）、c55394d、6f2e5eb（--plan beside running server、SHA256SUMS）。

## ② 他们的实测数字（关键行）

| 项 | 数字 | 锚点 |
|---|---|---|
| 0.4.9 新默认 | 读 +13/+15/+16%（8K/32K/128K），rewrite +52%，edit +19%；kv8 1.86× tokens/GiB | b0b1ba5 body；release v0.4.9 |
| prediction 字段 | 行号 edit +204% greedy / +186% sampled，同 tokens | b0b1ba5；v0.4.9 notes |
| 快照池策略 | 12 agent：32 快照丢整会话 29 次（386-407 s）→64 零丢（194 s）；单快照先逐出：401.7/394.6→201.2/204.8 s | 2ccdb20；v0.4.7/v0.4.9 notes |
| prompt-slice-ms 600 | 8 agent 首 token 18.5→4.0-4.5 s（~4×），全程 +10% | 2ccdb20；batch.h:30-37 |
| 0.4.11 | 8K/32K 读配对 +8.2-8.4%；prefill mean 8,320（0.4.3: 7,454），峰值 9,170@16K；1M 读 6,214 | a5ed221；BENCHMARKS.md |
| 0.4.12 | 写 mean 436（Ultra 453）；8 并发 641（Ultra 697）；首 token 74 ms；状态日志 scan+prep -16-17% | 96fb735；BENCHMARKS.md |
| 0.4.13 | cat -n edit 538→631（+17%）；16/32 并发共享轮 +30%/+56%；32 slots 1,037 tok/s；start 8.9→7.5 s | 1e6b9f6；BENCHMARKS.md |
| 0.4.14 | 合读首 token 169 vs 335 ms；kv-disk 16K 重启 183 ms vs 2.7 s；read-ahead 45-57 vs 129-360 ms；exact repeat 20K prompt 18-20 vs 570 ms；drafter 单遍 2.0-2.6 vs 5.7-6.7 ms；dev build：rewrite 1,382 / edit 692 / 写 mean 446 / 32 并发 1,089 / 缓存下一轮 61 ms | a9314a3；v0.4.14 notes |
| pinned | 单线程 fault 2.4 GiB/s vs 16 线程 18 GiB/s；cudaHostRegister 8 GiB 0.25-0.4 s；pin 重叠省 3-4 s 启动 | 9b0d2e1 lab/pin；v0.4.8 notes |
| ngram-ssd 代价 | 写 -7-9%，97K 读 -15%（A B B A） | 4f403e0；v0.4.10 notes |
| 质量门禁 | 35 文档 / 34,860 位置；KL ≤0.005/变更、≤0.02 合计；全模型 KL 0.0275 vs llama.cpp 0.0299 | README「The quality gate」；tests/gate |

## ③ 判决表（搬 / 不搬 / 冻存）

| # | 变更 | 判决 | 理由 | 锚点 |
|---|---|---|---|---|
| 1 | 质量门禁 tests/gate（KL/top-choice 门禁流程） | **搬（方法论）** | 与硬件无关：我们有 2129 个 host op 和一堆 lossy 近似，需要同一把尺子；他们的纪律「every shortcut costs precision, must pass the gate」直接对应我们的接受率/KL 回归 | README「The quality gate」；tests/gate/ |
| 2 | prediction 字段→copy drafts | **搬（候选，高价值）** | 硬件无关的服务端机制；我们 drafter 深度 6.5/7 打满、接受率 42.5% 是最后杠杆——客户端回传期望文件当 draft 直接抬接受率（他们 +204% edit） | b0b1ba5；v0.4.9 notes |
| 3 | diff/JSON copy views（prompt lookup 按格式复制） | **搬（候选）** | 机制无关硬件；agent 流量（patch/JSON 答案）draft tokens/轮 4.1→5.9、12.7→28.1，正打我们接受率短板 | a9314a3 batch.cpp |
| 4 | copy matching 跨行号视图 + rename 重放 + 非 draft 轮学习 | **搬（候选）** | 纯 drafter 侧逻辑；轮数 1.5-8.7×少 = 同 tokens 更少轮 | 96fb735（0.4.12 notes「Agent edits and copies」） |
| 5 | exact repeats + read ahead | **搬** | 调度机制，零硬件依赖；重复 prompt 首 token 570→18-20 ms，我们 400K 全驻留场景下重复前缀是常态 | a9314a3 |
| 6 | 线性注意力状态日志重放（每 16 位置写一次状态） | **搬（候选）** | 机制与 CUDA 无关（log+replay）；直接打我们 gdn_conv_recur 7.1% | 96fb735（0.4.12 notes） |
| 7 | sc5：expert scales 5-bit 相对码（无损） | **搬（候选）** | 「bytes decide speed」纪律的无损版；moe_gemm_q 24% 是带宽绑定，少读字节=快 | 96fb735 |
| 8 | wide copy rounds 128 | **搬（候选，需实测）** | 确认拷贝后宽验证轮；rewrite/edit +8-61%；我们 hc_write_read 12.3%，若 Radiance 有确认拷贝路径则同构 | b0b1ba5 main.cpp `--copy-wide` |
| 9 | Key16（选择用 16-bit key 副本） | **冻存（待 qsa_score 变大再搬）** | 概念可搬但代价 -5% tokens；我们 qsa_score 仅 3.8%，收益面小 | b0b1ba5；core.cpp:561 |
| 10 | kv8（int8 KV） | **冻存** | 1.86× tokens/GiB 是容量杠杆；我们全驻留 24 GB 离散、400K 已跑通，非瓶颈（若未来扩 context 再搬） | b0b1ba5 |
| 11 | branched-first LRU + /metrics cache counters | **搬（若有多会话缓存则搬，否则冻存）** | 机制廉价（一个比较键+6 个计数器）；单会话 Radiance 用不上逐出，但 counters 便宜可白拿做观测 | 6d07670 cache.cpp:165-186；1619b62 cache.h:80-110 |
| 12 | 快照池 8/slot、单快照先逐出、snap-stride | **冻存** | 依赖大快照池+多 agent；我们单流全驻留无快照池压力 | 2ccdb20 memplan.h |
| 13 | --prompt-slice-ms / --agent-slice-ms | **冻存** | 多写者+长读者混排调度；我们单请求 decode MEDIAN 225 tok/s 无此场景 | 2ccdb20 batch.h:30-37 |
| 14 | 统一内存 KV cap（×1.25·slots·ctx） | **不搬** | DGX Spark 统一内存专属；我们是 24 GB 离散 VRAM | 2ccdb20 memplan.h:37-63 |
| 15 | --kv-disk-dir / --kv-on-demand（VMM） | **不搬** | 跨重启持久化+按需显存，全驻留零 SSD 读的同款判决（同 --ngram-ssd） | a9314a3 disk_store.cpp、gpu/vmm.cpp |
| 16 | 短 prompt 合读 / 共享验证轮 33-128 行 | **冻存** | 多 slot 并发专属；单流用不上（32 slots 1,037 tok/s 与我们无关） | a9314a3；1e6b9f6 |
| 17 | pinned 多线程 fault + cudaHostRegister + pin/读重叠 | **搬（低优先，启动期）** | HIP 同构（hipHostRegister + 多线程 touch）；只影响启动/载入，不影响 225 tok/s decode；2129 host op 若在载入路径可顺带 | 9b0d2e1 arena.cpp；v0.4.8 |
| 18 | Ultra mode（loose gate 的 lossy 加速） | **冻存（观察）** | +4% mean 换 text 漂移；等接受率杠杆用尽再评估 | 96fb735；v0.4.12 notes |
| 19 | partitioned top-k（>256K decode） | **冻存** | 长上下文 decode 才触发；我们 400K 已有自己的路 | a5ed221 |
| 20 | TMA tiles / hc bulk copy / prompt_sel8 v3 / 量化码融合 | **不搬** | CUDA sm_121a kernel 工艺，HIP 需重写；只留「同输出位、可关断」的纪律 | a5ed221 |
| 21 | --plan 分部件显存记账 + docs/memory.md | **搬（方法论）** | 每个选项的内存代价显式记账；对 24 GB 离散卡的预算纪律有用 | 0.4.5 release；docs/memory.md |

## ④ 一句话总结

0.4.5→0.4.14 的实质引擎变更分两类：**CUDA/硬件专属的 kernel 工艺**（TMA、合读、共享验证轮、VMM——我们搬不动）和**硬件无关的机制纪律**（质量门禁、prediction/diff/JSON copy drafts、exact repeats、状态日志重放、sc5 无损字节缩减、branched-first 逐出）——后者才是可搬清单，且全部指向我们仅剩的杠杆：**drafter 接受率 42.5% 与字节/轮**，建议优先序 = 质量门禁方法论 → prediction+copy views（抬接受率）→ 状态日志重放/sc5（打 gdn_conv_recur 与 moe_gemm_q）。
