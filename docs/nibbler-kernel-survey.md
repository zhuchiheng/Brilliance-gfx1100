# Nibbler kernel 家族深读 → gfx1100 可移植技术清单

任务：深读 Nibbler（RTX Spark / sm_121a，同款 Qwen4-35B-A3B DFlash2）的 prod/moe kernel 家族，找出能移植到本机 gfx1100（RX 7900 XTX）的加速技术，攻击 gemm_nt_q（launch 固定开销）与 moe_gemm_q（trellis 指令受限）。所有 file:line 为实读引用；本机常数用 brief 给定值，未另加新硬件事实。

## 设计哲学（3-5 句）

1. **字节决定速度，tensor core 在字节到达时基本闲置**（README.md:379-383）：每 token 读 4.84 GiB 权重、GPU ~280 GB/s → ~18 ms/pass，所以一切设计围绕「读得更近屋顶、launch 开销压到零」。
2. **A1 canonical product 纪律**：一 warp 流式一条 16-row weight tile 的 K-chain，tile 的 chains 在 CTA 内固定 pairwise tree 汇合，**bits 只依赖矩阵与 C，不依赖 NT/G/R/grid**（prod_core.cuh 头 + b3/b16；moe.cu:602-605「Bits do not depend on G」）——所有 kernel 旋钮都是免费实验轴。
3. **launch 开销是设计问题，不是数学问题**（stream/README.md:12-13）：exact f16 decode（K3）与 FP4 tensor core（K1）同速（差 1-2%）；没有 PDL 时一次 call 丢 1.4-1.9 µs（512×2048 只剩屋顶的 50-58%）。解法 = 一个 round 一张 CUDA graph + 全 kernel PDL + 每步值当数据传 + host spin 在 mapped done word（README.md:426-428；lab/graph/README.md:5-12）。
4. **解码成本在装载时付，不在内循环付**：权重 load 时一次性转码成 mma 原生格式（NVFP4→int8 pow2 / E4M3 LUT，moe_a8.cuh:1-14「a budgeted quality loss for speed」；k8.cu quantize_kernel），内循环只剩纯整数/mxf8 dot；量化折进生产者 kernel（RMSNorm）里几乎免费（stream/README.md:238-242）。
5. **重叠规则统一**：`griddepcontrol.launch_dependents` 在 kernel 开头发；不依赖前 kernel 的数据（权重、scale）在 `griddepcontrol.wait` 之前全部发出；前 kernel 的输出只在 wait 之后碰（stream/README.md:39-41；lab/graph/README.md:59-60）。persistent kernel 用 job 循环 + qdone spin 做跨 job 重叠（moe.cu:985-998）。

## 问题 a-f 速答

**a. decode GEMV 组织 / tile_core 分块 / PDL-cp.async 重叠。** prod 家族 = 1..32 激活行的产品：权重按 16-row tile 存成 fragment order（lane l 的 16 字节 = {a0,a1,a2,a3}，scale chunk 排好免 prmt，stream/README.md:45-50），一 warp 流一条 K-chain（双 unit 寄存器流水：算 A 时 load B；kStaticWeights 时头两个 unit 在 pdl_wait 前发出，prod_core.cuh + lab/stream 规则），chains 固定 tree 汇合（finish()，partials 写 smem 双缓冲 gi*2+(k&1)）。tile_core.cuh（prefill 侧，M≥2048）：Cfg 常量 BM=WM·MI·16、BN=WN·NI·8、NT=32·WM·WN；cp.async 三级 = cp16（.cg 16B）/cp8（.ca 8B）/commit_group/wait_group N；Gate::exit = 最后 CTA atom.acq_rel.add.exits + pdl_wait + 清零 → PDL 链传递；两个 K-plan 运行时选择代价 ~4%（4.66 vs 4.49 instr/mma）→ 编译期展开 chains（tile_core.cuh:726-733）。**但 stream lab 结论：cp.async/TMA 没试出收益**——「plain loads 已在理论速率 98%，没东西给它们赢」（stream/README.md:269-271）；重叠靠的是「wait 前发权重 load」这条规则，不是 cp.async 本身。

**b. 每步 launch 数与压开销。** Nibbler：一个 decode round = 一张 CUDA graph（~400 kernel），全 kernel PDL；graph node 0.44-0.75 µs vs plain launch 18 µs（README.md:426-428）；400-kernel pass 285-287 GB/s = 开销 ~0 µs/pass，plain graph +0.8-0.9 µs/kernel，stream launch +4.5-7.5 µs/kernel 且 host 要 6-10 ms 排队（lab/graph/README.md:6-8）。每步值走 mapped/device buffer 当数据（0 µs），绝不做 node update（0.26-0.46 µs/node 还把 launch call 拖慢到 23-64 µs，lab/graph/README.md:9,62-78）。host 侧 cudaDeviceScheduleSpin + 高优先级线程 spin mapped done word：GPU 写完→host 知道 0.1 µs；BlockingSync 中位 155 µs/pass（lab/graph/README.md:10,80-111）。WHILE node 可用但不省（每次 launch ~40 µs + 每迭代 1.7 µs，:133-153）。发射侧融合：start_kernel 把 router+topk+shared gate+up 塞进一个 launch（moe.cu:572）；ExpertFusedT 把 gate+up+down 融成一个 persistent kernel（6.81→6.57 ms/layer）；stage() grid cap 768 persistent（moe.cu:608-617）。

**c. moe.cu grouped GEMM / moe_a8 vs trellis u4。** decode：topk 在 shared launch 内做（1024 线程 1 CTA，softmax 256 + 最大 8 概率 ties 取低专家号，moe.cu:405-415,544）；专家 kernel 按 job 列表 persistent 发射（items = njobs×PER，一 CTA item = 一 job 的 4 个 m16 tile = 64 权重行，grid cap min(jobs×PER, 1536)，moe.cu:1135-1250；moe_a8.cuh:338-496 dec_kernel for-it+=gridDim）。专家 tile 形状 = 8 n × 1 warp（128 权重行×32 行），2 CTA/SM，n8 tile 不跳行——实测比 64×128 tile 快：gate+up 3.0→2.45 ms、down 2.3→2.15 ms（moe.cu:699-701）。**moe_a8（W4A8）与 trellis u4 的本质区别**：Nibbler 在装载时把 NVFP4 权重一次性转码（int8 pow2 或 E4M3-LUT，tc8 = 8 个 E2M1 码→E4M3 仅 ~4 指令，moe_a8.cuh:99-103），内循环是精确整数 dot（s8×s8 m16n8k32 int32 累加，每块一次 fma 舍入）或 mxf8f6f4 block_scale；激活也量化（MXFP8 pow2-per-32 或 int8）。我们的 trellis u4 = IQ4R 码**每次读都解**（ALU/table decode→f16→v_dot），解码指令在内循环里付。Nibbler 付一次，我们付每读。

**d. stream.cu / graph.cu 结论。** stream（lab/stream/README.md）：PDL 链起来后 K1/K3/K3F/K0 全部 286-297 GB/s（102-105% raw_read），数学不要钱；flat 单发射不优于 PDL（93-100%）；无 PDL 时每 call 丢 1.4-1.9 µs；load 规则 = 权重 `ld.global.nc.L1::no_allocate.v4`（流出 L1，激活留 L1），plain nc 在小 call 慢 10%（:257-259）；无 PDL 时超订阅 grid（c12-c24）比正好装满好 2-5%（:253-254,265-266）；K1 量化折进 RMSNorm 生产者几乎免费（:238-242）。graph（lab/graph/README.md）：见 b——graph+PDL overlap 甚至赢过单一大 read kernel（6.573 vs 6.706 ms，-0.33 µs/kernel），因为 k+1 在 k 结束前 6-34 µs 就开始读（tail 填充）；plain graph 的损耗不是 launch 而是 kernel 间空 GPU（0.54 µs）+ 每 kernel ramp/tail（:55-56）。

**e. k8.cu / mx8.cu 是什么。** K8 = int8 权重格式族（k8.h）：kInt8（码在寄存器/LDS 解成 bf16 走 K0 bf16 mma，row scale 在 store）、kI8A8（精确 s8×s8 mma int32 累加）、kI8G（group-32 scales，G=32 pairs 用两次 __shfl_xor_sync 换 group 序对——shuffles 代替 8-byte 全局 load，后者每 1-row decode round +13%，k8_core.cuh:127-138）。k8_core.cuh（300 行）= 其设备循环，与 prod_core 同一 A1 纪律（双 unit 流水、固定 tree、vblock/vgrid :90-93 让一次 launch 并排跑多个产品）；mma_s8g = m16n8k32 s8 mma + 每 group fmaf(__int2float_rn(d), s, acc)——I2F 经 2^23 尾数技巧比 0x4B400000 累加器输入快 ~3%（sm_121 无 packed f32x2）。k8.cu（855 行）= host 发射（dense8/tiles8/quantize_kernel 装载时 BF16→int8/expand_kernel 测试用）。mx8.cu（103 行）= MXFP8 **质量仿真**（E4M3-per-32 的 activations/weights 折成 bf16 值，score mode only，非速度路径）。与 prod.cu（BF16/NVFP4）同属 A1 canonical product 家族，共享 prod_core/tile_core 的链-tree-bits 纪律。

**f.** 见候选清单。

---

## 候选清单

### 候选 1 ★：Graph-per-round 重放（手动 hipGraph + mapped-memory 参数 + spin done word）

- **出处**：Nibbler README.md:419,426-428（one decode round = one CUDA graph；graph node 0.44-0.75 µs vs plain launch 18 µs；host spin mapped done word）；lab/graph/README.md:5-12（400-kernel pass：graph+PDL overlap 6.573 ms = -0.33 µs/kernel 赢过单一大 kernel；plain graph +0.94 µs/kernel；stream launch +4.6-7.5 µs/kernel + host 6-10 ms）、:30-60（gap 分解：plain graph 0.54 µs / PDL wait-first 0.29 µs / PDL overlap -20.6 µs）、:62-78（per-step 值当数据 0 µs vs node update 0.26-0.46 µs/node 且 launch call 变慢）、:80-111（spin hi + done word：end→host 0.1 µs；BlockingSync 155 µs）、:155-163（推荐方案全文）。我们对照：win/brt/hip_device.cpp:1790-1860（「Windows HIP does implement hipGraph -- verified」，封装已在）；docs/phase2-plan.md:151-263 §9.1（WDDM 下 capture 不可用，手动构建/实例化全 0；参数化重放 = hipGraphExecKernelNodeSetParams ~1-2 µs/节点或指针双缓冲，「工程按周计」）；libr4d/r4d_gemm_i8a8.hip:415（dependent dispatches ~2.8 µs，in hipGraph 2.3 µs）；docs/probe-results.md §213:11935-11999（chain 血统 = Strata kacq.cuh ← 我们 core/device/chain_kernel.h；aql.cpp:186 只链 r4dchain* 名字）。
- **机制**：整轮 decode（全部 kernel，~400 个）build 成一张 hipGraphExec；每步变化值（token id、position、plan 计数）写 mapped pinned buffer 当数据；kernel 内不依赖前驱的 load 尽量提前（我们的等价物：persistent kernel 内先 issuing weight loads）；高优先级线程 spin done word 收 pass。
- **移植 gfx1100**：Windows HIP 无 capture → 手动构建（或接 rad_device.h 的 graph replay）；**指针双缓冲/设备侧 plan buffer 避开 node update**（update 会把 launch call 拖慢，lab/graph:78）；RDNA3 无 griddepcontrol → overlap 不从 PDL 来，从 graph 调度 + 候选 3 的 persistent kernel 来；grid 留 room（96-192 CTA/SM 规则，lab/graph:59-60）。
- **攻击 op**：gemm_nt_q（launch 固定开销）+ 间隙/sampler。
- **潜在**：★ 10-15%。推导：launch 固定 214 × 8-9 µs = 1.9 ms（11.5%）→ graph 重放按 Nibbler 的 node 地板与 r4d 实测（2.3-2.8 µs/dispatch）压到 ~2-3 µs/次 → 省 ~1.2-1.4 ms ≈ 7-8.5%；间隙+sampler 2.8 ms 里 kernel 间 gap 按 plain-graph 地板（0.54 µs/kernel vs 现在含 ramp/tail 的 8-9 µs 固定）再收 ~0.5-1.0 ms ≈ 3-6%。合计 10-15%。
- **风险/证据**：anyOrder launch 已踩 TDR（brief 已关闭）——先测默认序 graph replay 再谈 anyOrder；WDDM 2 s TDR vs 16.45 ms/step 无虞；工程按周计（docs-phase2-plan 原话）；bits 不变（同 kernel 同参数）。chain/AQL 路径 Windows 构建排除（UPSTREAM.md:36）→ 本候选不依赖 chain。
- **验证路径**：A/B——基线 235.8 tok/s（400K 散文 decode，gen=256，5 发中位）vs graph 重放 build；门禁 rad-kbench --op gemm_nt_q 417/417 + det-check 哈希 E7E46DAD1DEA982B；先做单 kernel graph 重放 micro-probe 测 node 地板（对照 r4d_gemm_i8a8.hip:415 的 2.3 µs）再决定全量工程。

### 候选 2 ★：MoE 权重路径——装载时转码 + int8/MX dot 率替代 per-read trellis 解码

- **出处**：Nibbler moe_a8.cuh:1-14（W4A8 =「a budgeted quality loss for speed」，装载时 NVFP4→int8 pow2/E4M3 转码）、:99-103（tc8：8 个 E2M1 码→E4M3 仅 ~4 指令，prmt LUT）、:144-179（H4 形式 lut8_entry 97 项 + tc_i8 + acc_i8 = fma(fma(sum,2^e,-kMagic·2^e),h,acc)，每块一次舍入）；k8_core.cuh:127-138（pairs() 两次 shfl_xor 代替 8B 全局 load——后者每 1-row decode round +13%）+ mma_s8g 的 I2F-2^23 技巧（~3%）；moe.cu:699-701（专家 tile 8n×1warp：gate+up 3.0→2.45 ms、down 2.3→2.15 ms）；stream/README.md:8-13（K3 exact decode 与 K1 FP4 TC 同速——「design question is the launch, not the math」）。我们对照：libr3d/r3dh_moe_gemm_q.hip:1-22（moe_gemm_q_kernel = grouped quantised GEMM，trellis 码 dequant 到 f16 跑 v16hf WMMA）+ K-rotation trick（每 (expert,col block) 轮转 K 块序避 DRAM channel 锤击：lockstep 69 → staggered 209 GB/s 纯读）；libr3d/README.md:2259（moe_gemm_w4a8 = int8 激活 + 打包二补码 int4 专家，i32 wave matrix，scales per (row,128K)——**int8 权重路径我们已有**）。
- **机制**：解码成本挪到装载时（一次转码、一份权重），内循环 = 纯整数 dot（gfx1100 的 v_dot4_i32_i8 / 我们的 i32 wave matrix）+ 每 block 一次 scale fma；激活同样量化（int8 pow2-per-32 或 MXFP8）。
- **移植 gfx1100**：trellis u4 → int8 预展开（装载时，容器多 ~0.5 GiB：routed experts 0.53→1.06 GiB）或至少 trellis→int4-packed + v_dot4；**先 probe 量 trellis decode 指令占比**（gemm_stages/tile_stages 探针）再定展开宽度——若 decode 只占 30% 指令，收益砍半。
- **攻击 op**：moe_gemm_q（4.37 ms/step，26.3%，~76 calls × 130 µs）。
- **潜在**：★ 8-13%。推导：moe_gemm_q 指令受限（attn_qg 平面 1.2-1.9 TB/s 证明非带宽）；若 trellis 解码占内循环指令 ~50-60%，换成 int8 dot 率（v_dot4 = 4 MAC/指令）后指令数降 ~2.5-3× → 4.37 ms × 30-40% ≈ 1.3-1.75 ms ≈ 8-10.6%；tile 形状红利（moe.cu:699-701 实测 -18%/-6.5%）若同向再 +2-3%。上界 ~13%。
- **风险/证据**：字节翻倍可能把专家挤出 96MB Infinity Cache（现 warm/cold=1.0）→ 但指令受限下带宽余量大（1.2-1.9 TB/s 平面速率）；bits 变（int8 pow2 vs trellis f16 decode）→ 过质量门（推理哈希/KLD）；与 K-rotation trick 的交互要重测。
- **验证路径**：probe 先行——r3dh_moe_gemm_q 加预展开 int8 变体（同一份 trellis 数据装载时量化），A/B us/call（现 130 µs，目标 <100 µs）；成功后引擎 A/B + det-check。

### 候选 3：NT 流式权重 load（TH_LOAD_NT + L1 旁路 + wave-uniform descriptor）

- **出处**：Nibbler stream.cu:41-53（ldw<LD>：LD0 = `ld.global.nc.L1::no_allocate.v4.u32`——流式权重 kept OUT of L1、激活留 L1；LD1 = ld.global.cs；LD2 = plain nc）；stream/README.md:257-259（nc.L1::no_allocate == cs；plain nc 大 call 同速但 512×2048+PDL 慢 10%——把激活挤出 L1）；ktqi/plugins/ktqi/README.md:67（「TH_LOAD_NT non-temporal loads for streaming MoE weights」+ wave-uniform buffer descriptors，decode/verify 路径 M≤64 用，prefill 不链）。我们对照：r3dh_gdn_recurrent_update.hip:74（TH_LOAD_NT/TH_STORE_NT 已在 gdn 用，「no result changes」）。
- **机制**：权重流式 load 打 NT 标记（不在 L1/LDS 留痕），激活走常规路径留在 cache；描述符 wave-uniform 省 per-lane VGPR。
- **移植 gfx1100**：TH_LOAD_NT 已是本机一等公民（gdn 在用）；gemm_nt_q 的权重 load 加 NT hint；buffer_load 描述符确认 wave-uniform。
- **攻击 op**：gemm_nt_q 流式段（1542 MiB/step @ 550-750 GB/s）+ moe 权重读。
- **潜在**：5-7%。推导：1542 MiB = 1.617 GB；550→750 GB/s 省 2.94-2.16 = 0.78 ms = 4.7%；若推到 887 GB/s（实测 HBM 屋顶）省 1.12 ms = 6.8%。取低段修复为主 → 5%。
- **风险/证据**：brief 说流式段「已贴 HBM 屋顶」且 warm/cold=1.0（Infinity Cache 装下轮转集）——若 550-750 的离散来自小 launch 的 ramp 而非 cache 行为，NT 收益小；NT 与 Infinity Cache 的交互（SLC 旁路是否也旁路 Infinity）要 probe 实测。
- **验证路径**：read_patterns/gemm_stages 探针对 gemm_nt_q 的真实形状（M=1-8、逐层 K×N）跑 NT vs plain；引擎 A/B 看 550-750 GB/s 区间是否收窄上移。

### 候选 4：Persistent MoE kernel——跨 job 流水 + gate/up/down 融合 + qdone spin

- **出处**：moe.cu:572（start_kernel：router+topk+shared gate+up 一个 launch，CTA 0..rctas-1 跑 router tiles、其余跑 shared——side by side）、:384-386（own_sm：多 CTA/SM 时 router 的 x load 排在 shared 权重预取后面，17 个 router CTA 在临界路径上）、:608-617（stage() grid cap 768，「a persistent grid loops instead of exiting CTAs」）、:853-998（ExpertFusedT：qdone spin `ld.acquire.gpu.global.b32 v; if (v >= kGu) break; __nanosleep(200)` + finish `red.release.gpu.global.add.s32 [qdone+...]`；ExpertDnGatedT 注释 :985-998：skip PDL wait 让 down 的 CTA 在 gate+up CTA 退出时填进 SM，无死锁论证 =「gate+up 的 CTA 全 resident 且不等东西」+ 最后退出的 CTA 等 Gate::exit 保链传递）；moe_a8.cuh:338-496（dec_kernel：for(it=blockIdx.x; it<items; it+=gridDim.x)，权重 fragment 16B/lane/step 流式、4 步一组双缓冲 wv/wn/sw4/swn，8-bit 激活从 L2/L1）。我们对照：~76 moe_gemm_q calls/step 各自独立 launch；moe_down_dec_kernel 已是 decode 格式（64 列 tile）；fused router 已有（moe_router_gemm_topk_scatter_upto64）。
- **机制**：一层 MoE 的 gate+up(+down) 融成一个 persistent launch，设备侧 job 列表 + qdone 自旋做层内依赖；job 之间权重流水（下一 job 的 load 在算当前 job 时已在飞行）。
- **移植 gfx1100**：persistent 循环 + 全局计数器自旋（atom.add/release-acquire 语义都有）；wave64 下 per-warp tile = 64 行（我们 i8v 的 D=2 ring 是 tile 内流水，缺跨 job）；死锁论证照抄（全 resident + 单向依赖）。
- **攻击 op**：moe_gemm_q（76 launches × 8-9 µs 固定 = 0.65 ms）+ ramp/tail 填充（persistent kernel 跨 job 不断流 = Nibbler -20.6 µs/kernel tail-fill 的等价物）。
- **潜在**：5-8%。推导：launch 固定 0.65 ms = 3.9%（融合到 ~25-40 calls 省 0.3-0.45 ms）；跨 job 流水消 ramp/tail 若收 10-20% 的 4.37 ms 计算段 = 0.44-0.87 ms = 2.7-5.3%。合计 5-8%。
- **风险/证据**：自旋要全 CTA resident（cap grid = SM 数 × CTA/SM，照 stage() 的 768/1536 模式）；__nanosleep 等价物（RDNA3 无 nanosleep → s_sleep 或 busy loop）；与候选 1 的 graph 正交可叠加。
- **验证路径**：probe moe_gemm_q 融合变体 us/call（现 130 µs）；先单 gate+up 融合（不碰 down）测死锁与收益，再扩。

### 候选 5：Stream-K 连续 warp 区间 + 超订阅 grid 规则

- **出处**：stream.cu:34-36（units tile-major 编号，warp w 取连续区间 [U·w/W, U·(w+1)/W)——「Balance is perfect for every shape and every warp streams contiguous memory」；split tile 用 atomicAdd，输出须先清零）；stream/README.md:253-254,265-266（无 PDL 时超订阅 grid c12-c24 比正好装满好 2-5%；「grids that exactly fit the SMs（stream-K's natural choice）: 2-5% slower」）、:284-286（清零成本折进更早的 kernel 或给每 warp 整 tile）。我们对照：i8v 是 split-K + partials（r3dh_gemm_i8a8.hip:474-573 i8v_launch，A stage 进 LDS）。
- **机制**：把一次 launch 的所有 (tile, K-step) unit 连续编号，每 warp 拿一段连续区间 → 每 warp 流连续内存 + 完美负载均衡；跨界 tile 用 atomicAdd 合并。
- **移植 gfx1100**：i8v 已有 split-K partials 骨架，改分配规则即可；atomicAdd 在 gfx1100 = buffer_atomic_add（fp32/bf16 都有）。
- **攻击 op**：gemm_nt_q（214 个不同形状的 launch，尾部波不平衡）。
- **潜在**：5%。推导：流式段 4.66 ms（6.56 − 1.9 launch 固定）；若当前 split-K 的尾波/不平衡占流式段 ~5-10%（214 个 launch 形状各异，最后一个波必然填不满），Stream-K 收回一半 = 0.12-0.23 ms；叠加超订阅 grid 规则（无 PDL 下 +2-5%，作用于流式段 0.09-0.23 ms）。合计 ~5%（下界）。
- **风险/证据**：本清单最弱候选——gemm_nt_q 流式段已贴屋顶（brief），balance 收益取决于尾部浪费的实际大小，未实测；atomicAdd 输出清零要折进生产者 kernel（stream/README.md:284-286 的教训）。
- **验证路径**：probe 单 launch（典型层形状）测现状尾波浪费 %（gemm_stages 探针加 wave 利用率计数）；>5% 才动分配规则。

---

**本清单最大的一个：候选 1（graph-per-round 重放）**——它同时攻击 gemm_nt_q 的 1.9 ms launch 固定开销（11.5%）与 2.8 ms 间隙/sampler 里的 kernel 间 gap，推导 10-15%，且本机基础设施已验证存在（hip_device.cpp:1790-1860「hipGraph -- verified」、r4d_gemm_i8a8.hip:415 实测 in-graph 2.3 µs/dispatch），缺的只是把引擎的 decode round 手动 build 成 graph 的工程（docs-phase2-plan 估「按周计」+ 指针双缓冲避开 node update）。

## 附：明确不可移植/已被我们关闭的（不列候选的原因）

- **cp.async / TMA / cp.async.bulk**：gfx1100 没有；且 Nibbler 自己的 lab 说 plain loads 已 98% 屋顶、「没东西给它们赢」（stream/README.md:269-271）——重叠的真正来源是 wait-前发-load 规则与 graph/PDL，不是异步拷贝指令。
- **FP4/FP8 tensor core（mma.m16n8k64.kind::mxf4nvf4）**：gfx1100 无 fp8/fp4 matrix 指令（v16hf WMMA 是替代）；且 K3 exact decode 已证明同速（stream/README.md:11-12）。
- **AQL chain（r4dchain*）**：Windows 构建排除（UPSTREAM.md:36；aql.cpp:186 命名规则，docs/probe-results.md:11978-11983）——候选 1 走 hipGraph 不走 chain。
- **WHILE node / 设备侧循环**：可用但不省（lab/graph/README.md:133-153）。
- **flat 单发射**：不优于 PDL（93-100%，stream/README.md:229-230）。
- **量化折进生产者**：我们已有（rmsnorm_had_quant_i8g_bf16 等，README.md:2258）。
- **K1 式 FP4 tensor core 路线**：质量+0.6% 误差换 0 速度（stream/README.md:11-12,236-237）。