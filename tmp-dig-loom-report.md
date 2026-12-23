# Loom 深挖报告 —— wiersbitzki/qwen4-35b-loom-rx7900xtx 与我们 400K 画像的关系

> 2026-12-23 · dig-loom · 纯读 + 本报告，不动生产引擎（PID 58476）
> 证据等级：✅ = README/代码/配置直证；🔶 = 由直证推算（标 unconfirmed）；❓ = 没找到。
> 本地副本：`E:\software\_brilliance_probe\tmp-loom-*.md/.json/.py/.sh/.conf/.cc/.loom`（未 commit）。

---

## 0. TL;DR 判决

**Loom 值得跟，但是「架构参照物」而不是「零件供应商」。**

- 身份：Loom = **ROCm/hrx-system**（ROCm org 下的 tech-preview 语言+编译器，pip 包 `hrx-loom` 0.3.0，服务器 `loom-serve`）；wiersbitzki 的仓库只是一个**打包 bundle**（MIT/Python，无权重、非 fork）。✅
- 236-263 tok/s 是**短 prompt**（≤2k、6 prompts × 4 seeds 取中位、单会话、MTP depth 3）的 decode，**不是 700K 下的速度**；他们 700K 级实测是 234k→163、502k→116、737k→98 tok/s。✅
- 同卡同模型口径下我们全面领先：短上下文 432-443（8K，哈希门禁稳定）vs 他们 240-277；400K 225.3（生产 MEDIAN）vs 他们 ~116-163（234k/502k 之间）。✅🔶
- 他们的真贡献是**机制**：投机解码与 prefill/decode **共用一次 packed traversal**（无独立 draft 队列）、occupancy 门控退化、n-gram 表驻 RAM + GPU miss 缓存。这三件对我们有参照价值；KV 4-bit 我们已有对应物（i4r），MTP 深度我们更深（6.5/7 vs 1-3）。
- 我们 400K 的唯一杠杆仍然是**接受率**（§260）——Loom 没有给出新杠杆，但给出了「depth 3 + 单 traversal 也能 ~1.8-2× 加速」的对照点。

---

## 1. 身份：Loom 是什么

| 问题 | 答案 | 证据 |
|---|---|---|
| 仓库 | `ROCm/hrx-system`（Loom 语言+runtime 本体，242★/73 forks，created 2026-03-27，pushed 2026-12-21，Apache-2.0 w/ LLVM exceptions）；`wiersbitzki/qwen4-35b-loom-rx7900xtx`（MIT，Python，0★，created 2026-12-14，pushed 2026-12-21）= **打包 bundle，非 fork**（GitHub fork 标志为 false） | api.github.com ✅（tmp-loom-repo.json / tmp-hrx-repo.json / tmp-wiers-repos.json） |
| 语言系 | **自研**，不是 llama.cpp 系：MLIR 风格方言的 `.loom` IR（kernel.def/func.def/command.def/config.def + buffer/channel/scalar/scf/vector/view/tensor/tile），微秒级 JIT，~MB 级 SDK，无 LLVM/ROCm 依赖；libamdf 走 OS amdgpu 驱动直访（目标机**无需装 ROCm**，Linux x86-64 glibc≥2.39 + in-kernel amdgpu，tested Ubuntu 26.04 kernel 7.0）；共享 runtime 谱系源自 IREE；发射 ELF/HSACO/SPIR-V/WASM | hrx-system README ✅（tmp-hrx-readme.md） |
| wiersbitzki 仓库内容 | `mk.sh`（构建：QSA_COMPACT_CACHE=1、QSA_SPLIT_SELECT=1、QSA_GLOBAL_BARRIER=1、QSA_SPLIT_COHORT=4「没有它 >2.1k token 就 hang」、KERNEL_CONTEXT=524288、ROWS=1、DD=1、TAIL=3，然后 kvq.py 改 KV，再 patch draft_depth）、`kvq.py`（KV 量化改写器）、`server.conf`、`model.json`、`draft/`、生成包 `bundles/qwen4-35b-loom/package-gsq/`（llm.loom 10.4 MB、control.loom 224 KB、llm_config.json） | ✅（tmp-loom-mk.sh / tmp-loom-kvq.py / tmp-loom-server.conf / tmp-loom-control.loom / tmp-loom-llm_config.json） |
| MTP 是谁的头 | **Qwen4 自带 MTP 头**（`mtp = {layers:[40]}`，即 40 层模型外挂在第 41 层位置的 MTP 层；GGUF part 1 内），`draft = {kind:"mtp", depth:1, head_policy:"head_weights.loom"}`；server.conf `DRAFT_DEPTH=3`（1-3，0=off）覆写为 3。**不是 DFlash2**——README Limits 原话：DFlash2 drafter「builds, but produces nonsense in Loom 0.3.0」 | ✅（llm_config.json + server.conf + README） |
| 平台 | 只有 Linux（in-kernel amdgpu）；我们是 Windows/USB4 + hip——**源码不可直接移植**，机制可移植 | ✅ |

wiersbitzki 本人全部仓库仅 4 个（github-stats / qwen4-35b-loom-rx7900xtx / wiersbitzki / aoc）——是一个爱好者把 Loom 跑到单卡 7900 XTX 上的展示包，不是引擎作者本人的主线仓库。✅

---

## 2. 236-263 tok/s 的口径

**原话（README）**：gsq thinking off/on = **236/263 tok/s**，decode **median of 24 answers**（6 prompts × 4 seeds，≤800 tokens，**短 prompt**），默认采样，**MTP depth 3**，**MAX_SESSIONS=1**。MTP 速度随文本摆：80% 答案落在 180-365（thinking off）/ 210-270（on）。✅

配套数字（全部 ✅，tmp-loom-readme.md）：

| 口径 | gsq | 备注 |
|---|---|---|
| 短 prompt（headline） | 236 / 263 | 单会话顺序跑 |
| after 2k prompt | 240 / 277 | |
| after 32k prompt | 243 / 214 | |
| ~234k prompt | prefill 1982 / decode **163** | greedy，recall 6/6 |
| ~502k prompt | prefill 2537 / decode **116** | recall 6-6 |
| ~737k prompt | prefill 1561 / decode **98** | recall 6-6 |
| prefill 1k/2k | 4160 / 4500 | 8k/16k/32k = 3540/3320/2930 |
| vs llama.cpp ROCm b13034（iq4xs，512k） | decode short/2k/32k：Loom 166/151/139 vs llama.cpp 57/56/52；prefill 1k：4576 vs 941 | 引擎级 2.4-4.5× |

**与我们的同口径对比**（我们数字：docs-probe-results.md / brief）：

| 口径 | Loom gsq | 我们（IQ4R-V4，DFlash2） | 谁快 |
|---|---|---|---|
| 短上下文 decode | 236-277（≤2k） | **432-443**（8K，哈希 E7E46DAD1DEA982B 门禁，方差 ≤1%） | 我们 ~1.7× |
| 长上下文 decode | 163 @234k → 116 @502k → 98 @737k | **225.3 MEDIAN @400K**（223.6-225.4，生产）/ 260.9 最优语料 | 我们 ~1.4-1.9×（400K 落在他们 234k/502k 之间，内插 ~140）🔶 |
| prefill | 2930-4500 @1-32k | 400K prefill 91 s ≈ 4.4K tok/s | 同量级 |

**口径差异要钉死**（不同口径不可直接比）：
1. 他们是**单会话顺序**（MAX_SESSIONS=1 才 crash-safe）；我们生产 8099 也是单请求为主——这条同口径。✅
2. 他们 headline 是**短 prompt**；700K 只是**容量**（server.conf CONTEXT=max→700000），不是测速上下文。✅
3. 量化不同：他们 IQ3_S 16.6 GB（~3.5 bits/w）+ n-gram 表 11.5 GB 驻 RAM；我们 IQ4R-V4 全驻留。权重更小 → GEMM 读更快，这部分优势归量化不归引擎。✅🔶
4. 语料/采样不同：他们默认采样 6 prompts × 4 seeds 取中位；我们接受率随语料摆 36-66%。中位数口径相似。✅

**700K 是真驻留还是流式**：**真驻留（VRAM）**。~7 KB/ctx-token（README 原话）× 700k ≈ 4.9 GB KV 在 VRAM；VRAM 峰值 25.16/25.75 GB（700k+MTP+vision）。**例外**：n-gram/PLE 表 11.5 GB **在 RAM**（server 按行从文件读，靠 page cache；control.loom 注释「PLE_STREAM_TURBO + GPU CACHE: probe 262K-slot cache, stream only misses via read_indirect」）。✅

---

## 3. 4-bit KV + 8-bit sparse keys

**Loom 侧机制**（kvq.py，✅）：
- KV：每 plane-position **1024 B → 288 B**（Q4_0：2 heads × 256 nibbles + 2×8 f16 block scale，与 ggml `quantize_row_q4_0` 同量化，block=32；store/load 走 subgroup reduce maxabs + shuffle<xor> 打包）。
- QSA raw member keys：每 position **260 B → 164 B**（256→128 B，f16→8-bit float；`kvq_f8_encode` = sign + 4-bit exp（2^-8..2^7）+ 3-bit mantissa ≈ **FP8 E4M3**）。
- draft 有自己的 KV 几何（storage.loom 的 draft_pos_bytes/draft_block_bytes 同步改 16384→16×288）。✅
- 模型几何（llm_config.json ✅）：kv_heads=2、head_dim=256、**kv_layers=10**（29 层 GDN 递归层 + 10 层 attention 交错）、qsa {top_k:2048, key_length:128, heads:4, compress_ratios:[4], layers:[3,7,...,39], mode:sparse}、ple_ngram {layers:[1], ngram_size:3}。

**KV 账**（🔶 自算，与 README「~7-8 KB per token」自洽）：

| 方案 | 每 token | 700K | 400K |
|---|---|---|---|
| f16 KV（20.5 KB/tok）+ QSA f16 | 20.5 + 2.6 KB | **16.2 GB**——加 16.6 GB 权重超出 24.5-25.75 GB 预算，装不下 | 8.2 GB |
| Q4_0 KV（5.76 KB/tok）+ FP8 QSA keys（1.64 KB/tok） | **~7.4 KB/tok** | **~5.2 GB** ✅ | ~3.0 GB |

→ **4-bit KV + 8-bit sparse keys 正是 700K 塞进 24 GB 的原因**（f16 方案差 ~7 GB）。✅（因果是推算，数字是直证）

**我们的对应物**：
- 4-bit KV：菜单 `bf16|i8|i6r|i4r|fp8`（core/config.cpp:421-434 ✅）。**i4r = RAD_I4R「K's and V's codes as 4-bit nibbles in the signed-Hadamard basis」**（abi/rad_builder.h:83、abi/rad_kv_i4r.h:1 ✅）——同为 4-bit，方案不同：我们 = Hadamard 旋转基 nibble，他们 = ggml block-32 + f16 scale。i6r 同理 6-bit 旋转。
- 8-bit sparse keys：我们的 qsa indexer 键 dtype ❓（repo 里没查到 qsa key 量化；qsa_score 3.8% 画像项存在）。**这条标 unconfirmed，值得回 repo 查一眼**。
- 400K 账：我们 i8 ≈ 3.2 GB（§260 直证，8 KB/tok）；同几何 i4r ≈ 一半（~1.6-2 GB，🔶）。**即我们已有 Loom 同款救济，只是生产跑的是 i8**（质量/速度取舍）。
- 差异点：他们 700K 用 Q4_0+FP8（~5.2 GB）；我们若上 700K，i4r（~2.8 GB 🔶）或 i8（~5.6 GB 🔶）都塞得下 24 GB 卡——**容量不是我们的瓶颈，我们 400K 已全驻留**。

---

## 4. MTP 怎么跑到 236-263

**机制**（control.loom ✅，生成自 draft/build_draft.py，「Speculative decoding」段 3794-4200 行）：

1. **无独立 draft 队列——投机 span 与 prefill/decode 共用一次 packed traversal**。text-service README 原话：「Known prompt tokens, decode anchors and full speculative verifier spans can share one traversal」。投机 span 是 plan 里的 9×i32 记录：host 只供 anchor，span 预留 draft_depth+1 个 packed input（placeholders 置零，cursor = 之前 span 长度之和，span 从后往前搬防止覆盖）。
2. **设备 plan 编码**：word 4 = cursor；**flag bit 4 = 「speculative: verify, do not publish recurrent state」**；bits 8..15 = output credit。→ 验证 span 不提交递归状态，接受后才发布。
3. **epoch 流水线**（control.loom:4046-4047 注释原文「propose (when any span proposes) -> verify or advance -> drafter catch-up」）：stage tables advance@128 / verify@640 / warm@1152 / draft@1664（propose_first、level count、draft kind）。propose 走 execute_5，verify/advance/warm 走 execute_6。
4. **verifier 记录 proposal count**：「SDK 0.3.0: consume the proposal count recorded by the speculative verifier」（publish_epoch_pc 消费 per-span proposal_counts）。测试侧指标 `accepted_draft_inputs` / `proposed`（drafted_service_test.cc:412-424，EXPECT proposed > accepted）。
5. **occupancy/context 门控**（control.loom:3824 注释原文「occupancy / context gate: all spans speculative and at least 2 of them -> verify the anchors only」）：上下文挤满时退化为只验 anchor，不 draft。
6. **verification stops**：包可声明 `llm.verification_stops: 4`，选中的 stop「remains pending output rather than becoming retained input, and suppresses further speculative advancement owned by that first span」——stop token 截断投机推进。
7. **事件驱动，无 busy poll**：「No service creates a private worker thread or polls device completion in a busy loop」——device readiness + CPU release callback 发布完成并唤醒 owner。

**接受率/深度**：
- 深度 = **3**（server.conf DRAFT_DEPTH，范围 1-3；llm_config 打包默认 depth 1）。每步最多 4 token（anchor + 3 draft）。
- 接受率**未公布** ❓。速度证据：iq4xs MTP 2k = 268 vs 无 MTP 150（**1.79×**）；255k = 192 vs 98（**1.96×**）；depth1 = 218、depth2 = 238 @2k。🔶 反推：若每步 verify 成本近似恒定，~1.8-2× 加速 ≈ 每步 ~2.2-2.7 tok ⇒ depth-3 下等效接受率 ~40-56%（unconfirmed，粗算）。
- **vs 我们**：DFlash2 block head 深度打满 6.5/7、400K 实测 3.71 tok/step、接受率 42.5%（语料 36-66%）。**我们更深、每步产出更多**；他们 depth 封顶 3。这一局我们赢（在深度与每步产出上）；他们赢在 depth-3 就能拿 ~1.8-2× 且与 packed traversal 零冲突——说明**投机解码的架构成本可以很低，不需要独立队列**。

**kv_only 早退（RedStrata −90% MTP prefill 开销）Loom 是否同款**：**不是同款** ❓→✅。hrx-system 树里 grep 不到 `kv_only`。最接近的两个东西：① flag bit 4「verify, do not publish recurrent state」（验证 span 不写状态，接受才发布）——精神类似（draft/verify 通道不提交），机制不同；② occupancy 门控「verify anchors only」——是**负载压力下的退化**，不是 prefill 早退。RedStrata 的 kv_only 早退（MTP prefill 只算 KV 不算全层）在 Loom 里没有对应物。

---

## 5. 判决 + 零件清单

**整体判决：跟，但只跟机制，不搬代码。**
- 理由一：栈不通——Loom IR/libamdf/Linux-only vs 我们 hip/Windows；源码级移植不成立。
- 理由二：同口径速度我们领先（短 1.7×、长 1.4-1.9×），Loom 没有给出我们缺的速度来源。
- 理由三：机制上有三件参照物（下表 #1/#2/#5），且 Loom 的成熟度短板（queue-hang bug、503 residency 卡死、256k 崩过、DFlash2 nonsense）反衬我们生产引擎更稳。
- 背景注：lead brief 说 Loom 出自「清扫报告原话」，但 §332 同卡同模型筛选记忆（mem_20261223_ec752d4f627a）名单里**没有 Loom**——出处存疑，本报告以仓库/README 直证为准。

| # | 零件 | 值/不值 | 依据 + 最小验证 |
|---|---|---|---|
| 1 | **投机 span 与 prefill/decode 共用一次 traversal（plan flag bit 编码，无独立队列）** | **值（参照物）** | 这正是旧账① Strata-rdna3 4c423f7a「MTP draft 独立硬件队列」的第三条路：Loom 证明不需要队列，只需要 plan 里一个 flag + anchor-only 门控。我们 400K 步耗 320K-400K 恒定（极差 0.52 ms），说明当前 drafter/verifier 拓扑没有互等问题要修——**先确认我们是否已有队列互等，有则抄 Loom 的 flag 化，没有就不动**。验证：读我们 engine 的 draft/verify 队列拓扑（~30 行）。 |
| 2 | **occupancy 门控：全投机 span ≥2 → verify anchors only** | **不值（现在）** | 我们步耗对上下文不敏感（断崖已消失，§265），没有「挤满退化」要治。留档：若将来 700K 或并发出现压力 cliff 再回来看。 |
| 3 | **Q4_0 KV + FP8(E4M3 型) QSA keys** | **半值** | 我们已有 i4r（Hadamard 4-bit）+ fp8 菜单项，救济手段同款已在菜单里。**最小验证：400K 跑 `kv-cache-dtype: i4r` 测 tok/s + 质量**——若 i4r ≈ i8 速度且质量可接受，我们 700K 的 KV 账（~2.8 GB 🔶）比 Loom 的 5.2 GB 还省。另查我们 qsa indexer 键的 dtype（Loom 是 8-bit；我们 ❓）。 |
| 4 | **MTP depth 3** | **不值** | 我们 6.5/7 更深、3.71 tok/step > 他们推算的 ~2.2-2.7。唯一可学：他们 depth1→2→3 = 218→238→268（iq4xs @2k）的**边际收益曲线**说明深度收益递减——与我们「深度打满、接受率是唯一杠杆」的 §260 结论互证。 |
| 5 | **n-gram/PLE 表驻 RAM + 262K-slot GPU cache + read_indirect 只 stream miss** | **值（待查我们现状）** | 他们把 11.5 GB 的 ple_ngram 表（llm_config：layers[1], ngram_size 3）放 RAM、GPU 只缓存命中，VRAM 全留给权重+KV。我们同一模型也有这层（ple_ngram layer 1）——**查它在我们的 placement（vram/ram）与是否同款 miss-streaming**；若我们驻 VRAM，挪 RAM 可腾出 KV 空间（同款腾法我们已用于 embedding 970 MiB，§260）。验证：读 config/plan 里 ple 表 placement + profile 里 ple/ngram op 占比。 |
| 6 | **事件驱动 service（无 busy poll / 无私有 worker 线程）** | **不值（待证）** | 我们是否有 poll 循环未查；400K 16.3-16.9 ms/step 稳定说明 host 侧没有明显空转税。低优先级。 |
| 7 | **DFlash2 在 Loom 0.3.0 出 nonsense** | **情报** | 反证我们的 DFlash2 集成（42.5% 接受率、哈希门禁）是真材实料——同一drafter 换引擎就坏。将来若有人问「DFlash2 是不是通用」，这是现成反例。 |
| 8 | **kv_only 早退** | **Loom 没有** | hrx-system 树无 `kv_only`；RedStrata 的 −90% MTP prefill 开销仍是 Strata/我们独有。最接近物 = flag bit 4「verify 不发布 recurrent state」（见 §4）。 |

---

## 6. 出处与 unconfirmed 清单

**直证文件**（均在 `E:\software\_brilliance_probe\`，未 commit）：
- `tmp-loom-readme.md`（wiersbitzki README，21498 B）——全部速度/质量/limits 数字
- `tmp-loom-server.conf`、`tmp-loom-model-gsq.json`——DRAFT_DEPTH=3、CONTEXT=700000、MEMORY_BYTES=auto=24.5 GB、MAX_SESSIONS=1
- `tmp-loom-kvq.py`——Q4_0 288 B/plane、FP8 keys 164 B/pos、全部 offset 改写
- `tmp-loom-llm_config.json`——模型几何（kv_layers 10、qsa top_k 2048、mtp layers[40]、ple_ngram）
- `tmp-loom-control.loom`——投机解码机制（3794-4200 行：encode_epoch/epoch/publish_epoch_pc、flag bit 4、occupancy gate、PLE_STREAM_TURBO 注释）
- `tmp-loom-drafted-test.cc`（drafted_service_test.cc，33976 B）——accepted_draft_inputs/proposed 指标、depth=3 测试
- `tmp-hrx-readme.md`、`tmp-hrx-text-service-README.md`——Loom 定义 + packed retained-token serving 机制
- `tmp-loom-mk.sh`、`tmp-loom-tree.json`、`tmp-hrx-tree.json`、`tmp-loom-repo.json`、`tmp-hrx-repo.json`、`tmp-wiers-repos.json`

**本地 repo 直证**：`core/config.cpp:421-434`（KV 菜单 bf16|i8|i6r|i4r|fp8）、`abi/rad_builder.h:83` + `abi/rad_kv_i4r.h:1`（i4r = signed-Hadamard 4-bit nibbles）、`docs-probe-results.md`（8K 432-443 tps 多处：行 2220/4983/5142/5300/5854/5873）。

**Unconfirmed / 待办**：
1. 🔶 我们 i4r 在 400K 的实际占用（推 ~1.6-2 GB）与质量——需实测（零件 #3）。
2. ❓ 我们 QSA indexer 键的 dtype（Loom = 8-bit E4M3 型）。
3. ❓ 我们 ple/n-gram 表的 placement 与 miss-streaming 现状（零件 #5）。
4. 🔶 Loom depth-3 等效接受率 ~40-56%（由 1.79-1.96× 加速粗推，非公布值）。
5. 🔶 我们 400K 落在 Loom 234k(163)/502k(116) 之间的内插 ~140——线性内插，未实测。
6. ❓ lead brief 所引「清扫报告」出处——§332 记忆名单无 Loom。