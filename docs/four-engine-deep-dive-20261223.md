# 四引擎深入分析报告 — rdna3-fusions / Clifford / SmallTide / nefon

2026-12-23 · 用户令（m32762）：「rdna3-fusions，Clifford 的裸机 Wave32 WMMA/SWAR/原子退休，
raspy135/SmallTide（121★，AMD RDNA4）= 『边生成边还 VRAM』，catonooka/nefon 的 photon prefill，
深入分析这几个，形成报告」。

素材 = 四家 README/PLAN/INTEGRATION/BUILD_REPORT/LIMITATIONS/白皮书附录/基准文档 + 本仓库实测
（docs-probe-results.md §260/§266/§316/§326-§328）。所有他家数字均标注出处文件；我们的数字标 §。

---

## 0. 结论速览

| 引擎 | 同卡（7900 XTX gfx1100） | 同模型（Qwen4-35B-A3B） | 同引擎（Radiance） | 真正可搬的东西 | 直接动作 |
|---|---|---|---|---|---|
| **nerdrx/rdna3-fusions**（0★） | ✓ | ✓（uncensored-iq4r-v4，我们的容器族） | ✓（Radiance 2.9.0） | 14 条融合行 + 3 个 drop-in `.so` 插件 + ABI v50 层级机制 | **廉价探针**：编 3 个 .so + rad-kbench |
| **Clifford-Swartz/qwen4-radeon-500-tok-sec**（2★） | ✓ | ✓（Plato-v4 IQ3_XXS，非我们权重） | ✗（裸机单模型 HIP C++） | 技术层：SWAR 解包 / 原子退休 / VGPR 节食 / Wave32 WMMA prefill | 查我们解包路径 + MoE 内核 VGPR 审计 |
| **raspy135/SmallTide**（121★） | ✗（**RDNA4 only**，gfx1100 编不过） | ✓（NVFP4+FP8） | ✗（Rust 多模型） | 政策层：边生成边还 VRAM + phase-aware 采样 | 记入引擎队列，不搬代码 |
| **catonooka/nefon**（45★） | ✓ | ✓（EXL3 4.0bpw） | ✗（nefon-serve C++20） | PHOTON-DSA v3 prefill 8× 压缩 + 一批 RDNA3 已验证融合 | 学 PHOTON 适配器设计（prefill） |

**总判决：四家没有一个能推翻现役**（400K decode MEDIAN 225.3 / 最优语料 260.9 tok/s，§260/§266）。
可动性排序：① rdna3-fusions 探针（唯一 drop-in）② Clifford 技术移植（解包/VGPR/原子退休）
③ nefon PHOTON（prefill 侧）④ SmallTide 政策笔记。

---

## 1. nerdrx/rdna3-fusions — 同卡同模型同引擎，唯一的真 drop-in

### 1.1 身份
- Radiance 2.9.0 + 容器 `stilldeadcode/radiance:latest` + **模型 = `qwen4-35b-a3b-uncensored-iq4r-v4`
  （就是我们的容器族）** + RX 7900 XTX gfx1100。宿主 ROCm 7.17（AMD clang 24.0.0git）——与我们
  工具链同族（§330：我们也是 clang 24.0.0git）。Linux（`/run/media/nerdrx/Lex/Hermes`）。
- 上游指针：codeberg.org/StillDeadcode/radiance。

### 1.2 核心命题（README 原文）
- `libr4d`（RDNA4 kernel 库）= **178 个 op family**；`libr3d`（gfx110x 唯一 device lib）= **69**，
  且 docs/KERNELS.md 定性为「libhalo 的 RDNA3.5 WMMA lib 移植，更薄」。
- **116 个 op family 只有 RDNA4 有**——不是杂项，是正好为 hyper-connection / gated-residual MoE
  模型类（qwen4、GLM、Flash-Next）写的**单 launch 融合**。
- 原话：「更弱的 RDNA4 卡跑赢 7900 XTX——不是硅（带宽/CU/TFLOPS），而是每 arch kernel 库深度。
  融合 op 在 RDNA3 也发，只是 RDNA3 级融合深度（更多 launch、更少融合）。」
- 判定规则（PLAN.md）：decode 是 memory/PCIe-bound（专家分层），所以融合的价值 =
  **消掉的 launch 数 + 消掉的中间流量 − 内核复杂度**；纯矩阵核增益（fp8/int8）次级，除非同时减流量。

### 1.3 方法与交付（PLAN.md，2026-12-14 全部收口）
3+3 子代理法：研究三件套（融合排序 / hot-path trace / ABI 配方）→ 编码三件套（每片一个 coder）。
- **交付 = 三个共存插件**（ABI v50，层级 `librhc : libr3dmoe : libr3dx : libref`，逐 op
  first-match-wins，装进容器 home `kernels/`）：

| 插件 | 行数 | 内容 |
|---|---|---|
| `librhc.so`（3,482,232 B） | 9 real | hyper-connection 融合：`mhc_collapse_rmsnorm`（2→1）、`mhc_post_collapse_rmsnorm`（3→1，**rank #1**）、`rmsnorm_ihc_junction`（5→1）、`ihc_pre`/`ihc_post`、`gate_mul`、token-gate stretch ×3、两个 mHC `replaces` 钩子 |
| `libr3dmoe.so`（1,909,504 B） | 4 real | 倒排索引 MoE 对（`moe_scatter_inv_i32` + `moe_gather_inv_bf16`，共享专家 gate 折入）、`gemm_nt_q_multi`（≤5 条 int8 linear 一次 launch）、`gemm_nt_multi`（≤3 bf16） |
| `libr3dx.so`（1,103,432 B） | 1 real + 4 stub | drop-in 骨架：`rmsnorm_bf16` 范例（**实测 shadow libgeneric 的行**）+ 4 条惰性 stub |

- **验证**：合并层级 rad-kbench **2088/2088 pass、0 diverged、worst rel_l2 3.442e-03**、
  776 个 guarded allocation 0 OOB（docs/INTEGRATION.md）。骨架 selftest PASS 0 failed。
- **hot-path 发现（graph-confirmed）**：qwen4 今天发的是**未融合 singles——每步 ~243 hc-path +
  ~730 MoE-path launches**；融合行**休眠**，直到 graph/binding 点名它们（激活 = graph/binding
  改动，**无需重编**）。他们 README 的「~311 tok/s decode」是融合行休眠下的现状数字——
  **融合的端到端增益未被测量**。

### 1.4 集成坑（BUILD_REPORT/INTEGRATION，对我们直接有用）
- `--home` 会把它自己的 `kernels/` 注入层级：home 里的同名旧 `.so` 会 shadow 新编的
  （症状 = census 数字与刚编的 .so 矛盾）。
- **层级里第一个声明者锁死该 op 的 schema**——stub 必须剪掉，否则「reserved」schema 抢在真行前面。
- 容器是 busybox（无 mkdir/ls）；容器无编译器，宿主 hipcc 编、容器跑 kbench
  （`docker cp radiance:/opt/radiance /tmp/radiance-prefix` 一次性导出前缀）。
- 编译循环一条命令：`SELFTEST=1 KBENCH=1 bash kernels/libr3dx/build.sh`
  （cmake Ninja + `-DRAD_GPU_TARGETS=gfx1100` + CMAKE_PREFIX_PATH=前缀）。

### 1.5 映射到 us
- **这是四家里唯一能直接落在我们引擎上的**：同卡、同模型容器、同引擎（ABI v50 兼容性需对
  2.12+66d77f6 核一下，他们基线是 2.9.0）。
- 他们 graph-confirmed 的 ~243 hc + ~730 MoE launches/step 与我们的 §266 画像完全对得上：
  `moe_gemm_q` 24.0%、`gemm_nt_q` 21.3%、`hc_write_read` 12.3%（§266）——
  **`mhc_post_collapse_rmsnorm`（3→1）正对我们 hc_write_read 的地盘，
  倒排索引 MoE 对正对 moe_gemm_q 的 gather/scatter**。
- 但两点打折：① 端到端增益未测（行休眠）；② 激活要 graph/binding 改动——我们 fork 有引擎源码，
  这比他们的处境好，但比「装 .so 就完事」重。
- **动作（廉价探针）**：① 用我们的 hipcc（clang 24 同族）在 Windows 编三个 .so；
  ② 装进 kernel 层级跑 rad-kbench（他们的 2088/2088 是可复现门槛）；
  ③ 查我们的 graph 行能不能改指融合 op（先查 `mhc_post_collapse_rmsnorm` 与 hc_write_read 的形状）。
  探针成本 ≈ 半天；若 kbench 全过且 graph 改指可行，再谈端到端。

### 1.6 Windows 实测探针（2026-12-23 —— §1.5 的「廉价探针」已执行）

`E:\software\rdna3-fusions`，HEAD `6f3ca46`。**探针姿势**（用户点：本机有在跑的引擎 PID 56420，
不能另起很耗资源的实验）：跑的是仓库自带的 **rad-kbench 全量门槛**（他们的 2088/2088 可复现性
就是全量套件，天生不迷你）+ 一个**秒级最小复现**（`test_r3dx_rmsnorm.cpp`，崩在第一次
hipMalloc 就停）。全量 kbench 的判决全是**正确性/结构**量——pass/fail、rel_l2（逐 case 位定）、
行休眠——**与引擎占不占 GPU 无关**；探针**没有宣称任何速度**，端到端 tok/s 要等引擎带插件
干净重启再测（刻意 deferred，不与活引擎抢）。

- **编成 = 四插件，不是三**：HEAD `6f3ca46`（「kernels/head: measured slice complete」）加了第四个
  `kernels/head` → `libr3ahead.dll`（W2A8 head GEMM/GEMV：`r3dh_gemm_w2a8_nt_fragW2.hip` +
  `rdh_gemv_w2a8.hip`）。Windows 构建配方 = `win\env.ps1` + `win\cmake\windows-rocm.cmake` +
  手工 prefix（`build-win\prefix\{include\radiance, lib\cmake\radiance\*, brl_compat.lib,
  brilliance_host.lib}`）+ 把 `rad_delayload_hook.cpp` 拷到 `RadWindowsPlugin.cmake` 旁。产物
  librhc.dll 2,597,888 B / libr3ahead.dll 419,840 B / libr3dmoe.dll 649,216 B / libr3dx.dll
  367,104 B，已拷进引擎 home `kernels/`（引擎不重载，安全）。
- **`rad_plugin_open` 的 _WIN32 门**（4 文件各 +7 行，未提交）：Linux-only 的 KFD 拓扑测试
  （`opendir /sys/class/kfd/kfd/topology/nodes`）在 Windows 无 ⇒ 加 `#ifdef _WIN32 return RAD_OK;`
  （与 `libr3d/r3d_rows.cpp` 同款；loader 的 target_covers 代码对象检查接管）。
- **rad-kbench（Windows，双 fixture = kernels.rkb 724 + kernels_moe.rkb 621 case）**：
  **4225 pass / 60 fail / 0 diverged，worst rel_l2 4.360e-03**。60 fail 全部 =
  `libr3dx/rmsnorm_bf16 refused a geometry its constraints accept: device error`
  （n=128/256/2048/5120 × wadd=0/1 × M=1..512）。**融合行全休眠**（与 §1.3 graph-confirmed 一致）：
  libr3ahead 1 行/0 跑、libr3dmoe 4/0、libr3dx 5/0、librhc 9/0、spechub 8/0——graph 不点名。
  对照：libr3d 27 行/520 跑 759 case 全过、libgeneric 36/350 跑 776 全过、libavx 46/386 跑 1345 全过。
- **两个 Windows 专属问题——① 已修，② 判为 harness 局限**：
  - **① rmsnorm_bf16 的 60 case 全 device-error → 根因 = Windows LLP64 截断，已修。**
    钉死链：`r3dx_args.h:77` `r3dx_addr()` 返回 `long`（Windows LLP64 下 4 字节，截断 8 字节设备
    指针/stream；Linux LP64 long=8 所以潜伏）→ launcher 原型 `r3dx_rmsnorm.hip:103` + shim
    `:201` 的 `long x/w/y/stream` 同病。修 = 三处 `long`→`uintptr_t`（r3dx_addr 返回、launcher
    形参、shim 的 stream 转换）。**修后 `rad-kbench --kernels libr3dx:libref --op rmsnorm` = 80
    checked / 80 passed / 0 failed（worst rel_l2 2.395e-04），全量 `rad-kbench` = 2292/2292 过 /
    0 failed**（60 rmsnorm device-error → 0）。这是「编 .so + kbench」两腿里最硬的一腿：同一份
    源码，在他们 Linux 60/60、在我们 Windows 修截断后也 60/60。
  - **② selftest / 裸机 repro 崩在 hipMalloc → 判为 ROCm-Windows 裸 host 分配路径 quirk，非内核。**
    `test_r3dx_rmsnorm.cpp`（裸 host + LoadLibrary amdhip64_7.dll + GetProcAddress）实测：
    hipInit / hipGetDeviceCount（nd=2：dev0=RX 7900 XTX、dev1=780M iGPU）/ hipGetDeviceProperties /
    hipDeviceSynchronize / hipSetDevice(0) 全 rc=0；**post-setdev `hipMemGetInfo` rc=0
    free=25743982592 total=25753026560**（context 已建、allocator 可达、读到 XTX 24 GiB）；
    **但第一次 `hipMalloc` segfault（0xC0000005）**。排除实验全败：props char[1024]→[4096]
    （hipDeviceProperties_v2 溢出假设）、`HIP_VISIBLE_DEVICES=0`（藏 iGPU）、引擎 env
    `PAL_DISABLE_SDMA=1`+`GPU_RESOURCE_CACHE_SIZE=0`、noplug 模式（不装插件）——全崩 ⇒ 非插件、
    非设备选择。**结论：context/allocator 可达但首次分配崩 = 裸 host 没复现引擎的 VMM/pool bootstrap；
    kernel 由 rad-kbench（引擎 loader + 完整 bootstrap）验证 ⇒ ② 不阻 drop-in 判决，只碍独立
    selftest/repro 工具**（那两件要在裸 host 里补一段最小 context/pool 初始化，属工具工程，非内核问题）。
- **判决更新（repoint 探针已执行，终判）**：19 行逐一对账（grep 我们 arch 的 op 发射点）：
  - librhc 9 行全部指向 **DS41（mhc_*，deepseek41.cpp:907）或 hyv4flash（ihc_*/gate_mul/
    junction，hyv4flash_common.h:602-792）** 的 op——qwen4exp_fp8 一个字都不发（grep 零命中）。
    §1.3「3→1 正对 hc_write_read 地盘」的猜测**作废**：mHC 是 DS41 的 multi-hyper-connection，
    我们的 hc 链（hc_read/hc_write/hc_write_read）是另一族 op。
  - libr3dmoe 4 行：moe_scatter_inv/moe_gather_inv 只有 inkling2.cpp:771 用；gemm_nt_q_multi 只有
    deepseek41 的 qkv_multi 用 ⇒ 全 miss。
  - libr3dx 5 行：唯一命中是 rmsnorm（同 op 替换行，无融合收益，且被 libr3d shadow）；
    dflash_conv_* / attn_paged_gate_quant / gate_quant_fp8 在我们的图里无同名 op。
  - libr3ahead 1 行 gemm_nt_q_w2a8_gemv：约束 `C_IN("dtype","w2a8")`（2-bit 码 + f16 组 scale），
    我们的 IQ4R-V4 容器 gemm 是 i8a8 ⇒ 不竞争。
  - **终判：drop-in 对 qwen4exp-IQ4R 的 repoint 收益 = 0；端到端不用测（图行选择不变）。**
    该库的价值回到「同卡 kernel 写法参考」而非「拿来即用」；LLP64 修复本身仍入库（留本地 commit）。

---

## 2. Clifford-Swartz/qwen4-radeon-500-tok-sec — 裸机 ISA 级，技术层全可搬

### 2.1 身份
- 裸机单模型：`csrc/` 手写 HIP C++（engine.cu / engine_iq.cu / kernels_*.cuh / ggml_iq_*.cuh），
  Pop!_OS 26.04 + **ROCm 7.14（LLVM 23）**，同一张 RX 7900 XTX gfx1100 24 GB。
- 模型 = `Qwen4-35B-A3B-Plato-v4`（**GSQ-RCO-IQ3_XXS** + Q8_0/Q4_0 DFlash2 + PLE）——
  **不是我们的 IQ4R 权重**，层内混量化（GU：18× IQ3_S、9× IQ2_S、5× IQ2_XXS、4× IQ2_XS、
  3× IQ3_XXS、1× IQ1_M；DN：30× IQ3_S、4× IQ2_S、4× IQ3_XXS、1× IQ2_XXS、1× IQ2_XS）。
- 另有 CUDA/Metal 后端（kernels_iq_sm86.cuh、metal/）与 Windows Phase 3 血统——Phase 4 白皮书
  就是「Win→Linux 移植 + 反超」。

### 2.2 Phase 4：Linux 移植（PHASE4_LINUX_ROCM_WHITEPAPER_ADDENDUM.md）
- **KFD AQL 发射地板**：500× 空 kernel HIP Graph 微基准——Linux `amdgpu`/KFD **2.36 µs/launch**
  vs Windows PAL **~1.1 µs**。每步 ~900+ 小 kernel ⇒ 每 kernel 多 1.2 µs 烧掉 >1 ms/step。
  这就是他们不接受地板、改走融合+节食的原因。**（我们也在 Windows，PAL 地板更低，但同方向成立。）**
- **−170-230 launches/step 四刀**（0-DIFF 位精确）：
  1. GDN Conv1D save 折进 `k_gdn_conv1d_silu_fast_iq`：−60 次 D2D `cudaMemcpyAsync` blit
     （30 层 GDN），砍 33% `qkvz_save` HBM 写。
  2. **`k_hc_up_mix_q8<GTYPE,BT,IS_T1>`**：80× `ahc_up`/`mhc_up` + 80× `k_hc_mix_finalize_q8` +
     40× `k_sh_gate_dot_f32` → 一个内核（−120 launches，B≤16 守卫保大 batch 占用），
     up-projection + 残差流混合直接在寄存器/LDS 算，**砍 100% `d_hc_up[B,8192]` HBM 往返**。
  3. `k_s8tc_packed_triple_16r_sk4`：attn.q/k/v 三合一（10 层全注意力，−20 launches）。
  4. `k_s8tc_packed_dual_hetero_16r_sk4`：异构 gdn.qkvz（Q5_K→BF16）+ gdn.ba（Q8_0→F32）
     一个 launch（30 GDN 层，−30）。
- **VGPR 节食（`#pragma unroll 1` 打在 MoE/HC 最热内核外循环）**：

| 内核（gfx1100，LLVM 23） | Before | After | 影响 |
|---|---|---|---|
| `k_moe_gu_silu_q8_grouped_v2<18>` | 234 VGPR | **120 VGPR，0 spill** | ~2× wave 占用 |
| `k_moe_gu_silu_q8_pf<18>` | 256 VGPR + 52 B spill | **168 VGPR，0 spill** | 零 scratch spill |
| `k_hc_up_mix_q8<14,BT=1/2,false>` | 142/238 VGPR | **62/78 VGPR，0 spill** | 2-3× wave 占用 |

- HYBRID 投机坡道启发式（弱匹配 8-token 时不立刻跳 32，`pl_win = max(pl_win,16)`）：
  json_mcu **297.8→410.5 tok/s（+37.8%）**。
- 结果：HumanEval-164 DFLASH2 **468.5 avg / 528.6 peak @92.07%（151/164）**；HYBRID
  585.1 avg / 770.3 peak；T=8 verify +10.2%、T=32 +23.0%、T=64 +20.3%、T=128 +22.9%（vs 最佳
  Windows）；T=1 dense −5%（KFD 地板）。1,280/1,280 0-DIFF。

### 2.3 Phase 5：ISA 超优化（用户点名的三件：Wave32 WMMA / SWAR / 原子退休）
- 工具：**`tools/asm_forge_gfx1100.py`** = RAM-only ISA 锻造器 + profiler
  （v_wmma/global_load/vgpr_count/vgpr_spill_bytes）。开塞：400 W COMPUTE、FCLK 2301 MHz、
  MCLK 1249 MHz = 960 GB/s。
- **① 0 flat_load**：全 13 种 GSQ-RCO I-quant 格式升 `Q4IQ_GLOBAL_AS`（`address_space(1)`），
  100% flat_load → global_load；加谓词 `m_valid` 多 token 复用。
- **② SWAR 符号解包**：ROCm 软件模拟 `__vcmpne4`/`__vsub4` 的 ~80 指令字节符号扩展，换成
  **1 周期 `v_mul_u32_u24(..., 0x00204081u)`** 位精确 SWAR 广播（`apply_signs8_rdna3`/
  `apply_signs7_rdna3`）：IQ3_S GU B=8 **2.27×（121.26→53.32 µs）**。
  同时 `k_moe_down_grouped` 115-125 VGPR（10-12 waves/SIMD）→ **54-68 VGPR（16 waves/SIMD
  硬件满占用）**：40× MoE T=8 **5.142→3.918 ms（+31.2%）**。
- **③ 原子退休（retire_group_amd）**：`__threadfence()` +
  `__scoped_atomic_fetch_add(..., __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE)` + 自清零
  last-block 尾声，6 个已验证 0-DIFF 融合内核 + CU 尾波打包 ⇒ **−227 个 HIP Graph 节点/step**
  + compute-queue token mirroring（杀掉跨引擎 SDMA 64 B 拷贝）。
- **Phase 5 结果**：T=1 dense decode **7.226 ms = 138.4 tok/s = 物理 960 GB/s roofline 的 83.5%**；
  T=8 verify 10.349 ms；DF+Verify 12.576 ms；HumanEval-164 **517.7 avg / 589.3 peak**
  （74.4 s vs Phase 4 的 98.6 s）；HYBRID peak 841.2 tok/s（1K 逐字编辑 1,154.8）；
  **2,048/2,048 100% 0-DIFF**。

### 2.4 Phase 6（README）：DFlash2 草稿路 + prefill WMMA
- DFlash2 草稿 1.606→1.290 ms（**−24.5%**）：96K cl100k_base 短名单 zero-barrier per-warp 静态
  分配 + 512-token 动态补 + Q4_0 MLP 的 on-GPU Q8_0→`s8tc_tile_q4_0` 重打包（−90 MiB）+
  融合 BF16 WMMA conv_proj+grouped_conv（−10 launches/draft）。
- **1-Barrier pre-softmax Top-8 路由**：raw FP32 logits 直选 top-8 + 8-lane warp softmax
  ⇒ −80 barriers/step、−97% `__expf`/fdiv；256-thread coalesced uint32_t LDS staging ⇒
  40× MoE T=8 3.918→**3.424 ms**。
- `madvise(MADV_WILLNEED)` 预 fault 10.73 GiB `ple_iq4_nl.gguf`：init 5.16→0.92 s；
  `ple_stream` 高优先级 overlap prefill 期 PLE lookup。
- **冷 prefill：32×64 Wave32 WMMA `k_bf16_wmma_pf_32x64_f32_amd` 替 rocBLAS 9.1 TFLOPS 标量
  fallback = 4.34×**（80× hc_down_inj：76.53→17.63 ms）+ nontemporal `d_moe_part8` +
  2-token 16-query-row FP16 WMMA causal QSA（26.16→18.58 ms）。
- 其他：冷 raw prefill 5,491 tok/s（body 6,167；prefix-cache TTFT 0.018 s = 397,980 tok/s eff）；
  NOSPEC 单流 138.4（7.226-7.331 ms/step）；3,015/3,015 0-DIFF。

### 2.5 映射到 us（数字不搬，技术搬）
1. **SWAR 解包检查**：我们的 trellis/IQ4R 解包路径有没有软件符号扩展？`moe_gemm_q` 占我们
   decode 24.0%（§266）——他们的 2.27× 就在同类解包上。查 libquant/libr3d 的 dequant 热点。
2. **VGPR/占用审计**：他们的 `#pragma unroll 1` 反向操作（我们 §330 的 ③ 是「保证 unroll」的
   StaticFor）证明**同一个编译器旋钮两个方向都有赢家**——最热内核靠 unroll-1 换占用。
   用 rad-kbench/probe 量我们 MoE 内核的 VGPR/spill（asm_forge 式 profiler 可借）。
3. **原子退休模式**：我们 decode 的 barrier 等待（gemm_nt_q 2.4×，8K 画像）与多 launch 归约链
   （hc_write_read 2 launches、12.3%）——`retire_group_amd` 的 last-block 尾声是现成模板。
   我们在 Windows（PAL 1.1 µs 地板，非 2.36），收益打折但方向同。
4. **Wave32 WMMA prefill**：我们冷 prefill 5,005 tok/s（§316）；若我们 prefill 有任何
   GEMM 落标量/rocBLAS fallback，同款 32×64 WMMA 是 4.34× 量级的修法。§316 说剩 QSA kernel
   headroom——先核 QSA 的 WMMA 覆盖。
5. **PLE 预 fault**：我们 n-gram 19.07 GiB 在 SSD（warm cache 17 µs/64 KiB）；他们的
   WILLNEED 预 fault 是启动期胜利，我们已有 read-ahead 线程，等价。

### 2.6 三个审计已执行（2026-12-23 下午，只读子代理，终判）

**审计 A（SWAR 解包）→ 无收益**。生产 trellis 解包（kernelcommon/rad_gpu_iqr_dec.h:315-326）
= `__umul24` + `__builtin_amdgcn_sudot4(…, -126)` + alignbit/v_perm，**零 v_ashr**（ISA 直方图实证：
48 个 moe_iqr_kernel 模板体 v_dot4 10092 / mad_u24 7680 / perm 3376 / bfe 6640 / ashr **0**）；
全仓 `__vcmpeq4/__vsub4` 反模式 0 命中；Clifford 的 magic `0x00204081` 我们已在 wa16/pa8i8 unpack
4 处在用（halo_gemm_wa16_nt_m64.hip:45 等）。真替换点全在热路径外（iqr_gate fallback 自认慢 20-25×、
GGUF 插件系——跑 GGUF iq2/iq3 容器才有意义）。**他的 2.27× 在我们这里没有对应物。**
附带：asm_forge 静态法跑通（SDK clang++ --cuda-device-only -S + -Rpass-analysis，Windows mangled
名含 `?` 需改正则）；产物 C:\Users\X\AppData\Local\Temp\iqr_audit_moe.s。

**审计 B（VGPR/spill）→ 三热点不值得动，但捡到表外目标**。出厂值（现役 libr3d.dll 切 109 个
code object 读 .kd）+ 复编值双路互验完全一致。热点 decode 实例**全部 0 spill / 0 scratch**：
moe_iqr 162-186 VGPR→8-9 waves（wave32 尺子，预算 1536/SIMD，r3dh_gemm_iqr.hip:83 注释自证
设计时就按这个档位）、gemm_tile 113-118→9、GEMV 105-110→12、hc 三连发 47-129→10-16。
unroll-1 实验 E1/E2/E4 **全部 0 delta**（循环是 runtime-bound，压力在活值集不在展开）——
**他的 234→120 我们没有「编译器偷偷展开」状态**。强移植他的配方反砸 spill（E4 的 true,32 变体
94 VGPR 换 528 B/lane）。**表外新目标**（下轮 kernel 队列）：`qsa_score_mx_kernel`
**256 VGPR / 116 spill / 468 B/lane scratch**（§266 里占 3.8% 的那个）、老行 `gemm_i8a8_tile_kernel<*,256>`
256 VGPR + 198 spill、`vsa_attn_kernel` 436 spill。产物 E:\software\qwen4-vgpr-audit\（可复现）。

**审计 C（原子退休）→ 整族不够 §1ms 线，判负**。三处前提修正：moe_gemm_q decode 本就单 launch
（r3dh_moe_gemm_iqr.hip:737-744）、gemm_nt_q 生产行单 launch kernel 内屏障（§43 已证 barrier
收益在 M=8 数学拿不到）、hc_write_read 是 **3** launch 不是 2（r3dh_hc_read.hip:2077 注释自证，
AGENTS.md 过时）。我们早已自带 retire（rg_kernel，r3d_router_gemm_scatter.hip:421-430，38 call/step，
last-block 自清零，hipGraph 友好）。全族可退休链合计 0.28-0.51 ms/step（探针空 kernel 上界也只 0.98），
§286/§279 已证间隙池主体是**依赖等待不是提交成本**——retire 省提交点不省等待。
同形先例 §317（qsa_work 3→1，17.6 launch/step）端到端 +0.3-0.7% 噪声，外推全族 220 launch ≈ 2-3%
但被 §286 戳破。**唯一小候选**：hc down→upmix（74/step，机制现成，wcnt 预清零改自清零 + n16 补
到达逻辑），上限 0.17 ms/step，8K 验收协议（±1%）量不出来——**不做，除非与别的链打包**。
Clifford 侧还学到一条纪律：**block 数 ≈ CU 整倍时禁用 retire**（moe_sum.cu:120-122，block 不互相
让位退化成串行）——若将来上 pack_tail 式占位打包再解禁。

**三审计总判**：Clifford 的数字属于 1-bit bag + 裸机无 OS + Linux，技术层我们本就有等价物或已按
同预算设计；**没有直接可搬的 kernel 收益**。真正捡到的 = 表外 spill 名单（qsa_score_mx 116 spill
为首，3.8% 占比，改起来是明确的局部活）。

---

## 3. raspy135/SmallTide（121★）— 「边生成边还 VRAM」，政策层可搬

### 3.1 身份
- Rust（crates：core/io/tide/backend-cpu/backend-cuda/backend-hip/cli/model-{qwen4,glm5,
  inkling2,nemochonk}）。CUDA sm_120/89/86/80 + **AMD 只到 RDNA4**：gfx1201（RX 9070 XT）/
  gfx1200（RX 9060 XT 16 GB）。**LIMITATIONS.md 原话：「RDNA 3（gfx1100）及更老的 AMD 卡不支持：
  HIP 内核用 RDNA4 矩阵（WMMA）指令，编不过去。」** ⇒ 我们的卡跑不了它的内核，只能借政策。
- 模型族：Inkling-2-Mini（主）、Qwen4（`SMALLTIDE_QWEN4_DENSE=fp8`、NVFP4+FP8、DFlash2）、
  GLM5、Nemochonk。Win+Linux 双平台。

### 3.2 核心机制：边生成边还 VRAM（用户点名的那条）
- 盯 OS 空闲 VRAM（Win = DXGI `IDXGIAdapter3::QueryVideoMemoryInfo`；Linux = amdgpu sysfs），
  **被抢内存就 mid-decode 就地缩专家池，空了长回——不重启、不重载**。
- RTX PRO 6000 实测：0.44 s 释放 ~4 GiB、0 NVMe 读、token 间无 >0.5 s 停顿。
  `SMALLTIDE_VRAM_PRESSURE=0` 关。
- 启动期 `fit_pools_to_resident`：按实测驻留预算裁池，保证权重不静默溢进 ~10× 慢的 PCIe 内存。
- 相关坑：WDDM 驻留上限驱动 bug（Adrenalin 26.5.1-26.9.1 在 16 GB 卡封顶 ~9-10 GiB，
  26.10.44 修到 12-14.5 GiB；`SMALLTIDE_RESIDENT_CAP=reservation` 兜底）；
  page-locked 上限 hipError 719 >6 GB（`SMALLTIDE_RAM_PINNED_GB` 封顶 3）。

### 3.3 TideLM 自适应驻留与救援
- 3 层分页：专家装得下留 VRAM，其余 RAM（Tier-1 pinned 6-8 GB/16 GB 卡）→ NVMe
  （`experts.stide` 4 KB 对齐包 ~14.7 GB，O_DIRECT / FILE_FLAG_NO_BUFFERING 直读）。
- **Qwen4 在 16 GB 卡：0.00% skipped、逐位 = 全驻留（PPL 3.267 vs 3.265 FP8+BF16 ref）**。
  Mistral 5 Nano（46 GiB 专家）：48%@32GB / 34%@24GB / 21%@16GB，全 0.00% skipped。
- 救援两档：`threshold`（默认；gate 0.07 起步、自动调至每 zone 花 ~80% 预算，
  每步预算 33/30/35；0.6-1.5% 路由权重损失，top-token 与全模型 96% 一致/12,086 位置；
  救援成本 ~0.7 ms；**无救援同跑快 ~1.5×**）/ `exact`（仅无 drafter 时精确）。
- 诚实代价：threshold 模式**run-to-run 不可复现**（驻留随流量变）；并发请求共享批处理轮、
  spec 关；图像编码期（0.3-0.8 s）其他请求全停。

### 3.4 质量数字（16 GB NVFP4+FP8+FP8 head，phase-aware 0.9/0.6）
- GPQA Diamond **87.88%（174/198）** vs 阿里官方 BF16 86.90%；AIME 2024 **93.33%（28/30）**；
  LCB v6 **66.67%（40/60）** vs stock 48.33%；LCB Hard **33.33%（11/33）** vs 18.18%；
  **0/321 循环**。
- **phase-aware 采样**（think 内 0.9 / 出 think 后 0.6，top_p 0.95、top_k 20）：
  固定 16K 预算下 vs 平铺 0.7 ⇒ 长度停摆 −21%（33→26）、GPQA +3.53%，多语/日语在 0.6 下干净。
  T_think 扫描呈倒 U（greedy 78.28%）。

### 3.5 映射到 us
- **我们的痛点恰是它的主场**：400K 边缘态 OOM（12:24 起 FreePhys ~10 GB 全员 OOM，直到
  §327/§328 mx1h 默认关回收 65 MB planes）、embedding 被迫挪 RAM、n-gram 19.07 GiB 上 SSD。
  「盯空闲 VRAM → mid-decode 缩/长池」是**我们 elastic 池（experts 占 86%）缺的响应政策**——
  引擎级特性候选，不是 kernel 活。
- 但注意方向：我们 24 GB 装得下全部专家（16.40 GiB 全驻留），**不需要它的救援/分页**——
  这正是我们 225-260 tok/s 对它 21-48 tok/s（Mistral 档）的差距来源。它给的是**抗压韧性**，
  不是速度。
- **phase-aware 采样**是零成本可借的 serving 旋钮（我们 DFlash2 接受率 36-66% 随语料摆，
  §264；采样策略不动 kernel，可独立 A/B）。

---

## 4. catonooka/nefon（45★）— PHOTON prefill，同卡同模型的 prefill 强参照

### 4.1 身份
- C++20 `nefon-serve`：原生 CUDA EXL3 引擎 + ROCm/HIP 后端，零 Python，35B-176B MoE 单张
  24 GB 卡。**Qwen4-35B-A3B 是其 primary 模型**。
- 团队分工（README contributors）：catonooka = CUDA EXL3/PHOTON v3 & DFly2 适配器/DS41-Flash
  TP=4 引擎；abbra = ROCm/HIP gfx1100/gfx1150 **zero-spill WMMA & Quest sparse kernels**、
  DFlash-2 drafter、Flash-Next 176B GGUF 引擎；BenjaminHornung = RDNA3 spec 调优、
  PrefixRingCache、QSA WMMA 融合 indexer、HIP GDN prefill 融合、PEFT LoRA、NanoSpec；
  yf = PrefixRing、PHOTON L2/L3 NVMe spill、3 层 KV。
- 我们 Qwen4 形态 = EXL3 4.0bpw（~30 GB，**> 24 GB VRAM ⇒ 也走分层**）+ Hybrid GDN + QSA +
  256-expert + PLE + PHOTON-DSA v3 + KVarN KV（k4v2/k4v4）+ DFly2/DFlash-2/NativeMTP+NanoSpec +
  PEFT + Vision/Video + `--max-batch 1..8`。

### 4.2 PHOTON-DSA v3（用户点名的 prefill）
- 机制（README 原文）：**「Hierarchical 8× prefill compression with exact front/system
  anchoring, Tri-Signal Split-L2/L3 indexer probe, adaptive budgets (72..120), smooth
  layer-wise compression bias, and on-demand decode tile refresh」**（+ LazyPHOTON）。
  即：长上下文 prefill 不全量读——indexer 探测 + 自适应预算 + 前端/系统段精确锚定。
- 交付形态：~230 MiB 适配器（`photon_qwen4_adapter_v3.hfp`）+ `--prefill-profile photon-dsa`。
- **实测（RX 7900 XTX，HIP，v0.4.13）**：
  - **PHOTON 压缩 prefill：19,845 tok/s @142.6K（6/6 Needle）/ 14,419 @174K**（3090 Ti CUDA）。
  - **无损冷 prefill：6,895.5 tok/s @255K（36.4 s，100% Needle，kvarn-k4v2）**。
  - 同卡第二数据点（Muse-Glimmer-30B，PHOTON-DSA + DFlash-2）：512K prefill 12,591.9 tok/s /
    decode 91.45-148.64 tok/s（int8 KV）——**7900 XTX 上 PHOTON 的量级是可复现的**。
- decode 同卡：265.8 tok/s（MTP k=3，含 rank-32 LoRA）/ 220.0（DFlash-2 tree）/ 135.8（M=1）/
  555.2（B=8 GPU，403.9 SSE）/ 146.6 tok/s 4×35K agents（PrefixRingCache **0.31 ms 250K 热恢复，
  122/122 VRAM skip**）。

### 4.3 周边（对同卡 RDNA3 的已验证件）
- **`NEFON_HIP_FUSE_EPILOGUE`：M=1 MoE router+top8 & WHT128+gate_up 融合，−40 launches/step**
  ——与我们 decode（M=1 投机验证）同形状。
- **STATETIER Value-Axis INT8 resting GDN imprints：4.24× 状态槽**（GDN = Gated DeltaNet =
  我们的 `gdn_conv_recur`，7.1% decode，§266）。
- **HIP RDNA3/4 QSA WMMA 融合 indexer**（= 我们 qsa_score 3.8% 的同款）、Union8 mask-grouping、
  reg-FP16 dot2 scorer、HIP GDN prefill 融合、single-pass HC RMSNorm、multi-WHT、
  EXL3/MoE prefetch & MTP norm+WHT。
- KVarN 4-bit KV（k4v2/k4v4）+ 3 层 KV cache（GPU CLOCK-LFU 热 cache、4K Local-Tail Ring、
  INT8 Tier-2 QSA indexer）+ checksummed PrefixDiskSpill v2。
- 原生 PEFT LoRA：15.62 MiB VRAM（rank-32），265.8 tok/s 0 overhead（graph-safe batched
  uint4 + pre-rotated o_proj）。

### 4.4 映射到 us
- **公平对照是无损档**：他们 6,895.5 tok/s @255K（无损）vs 我们冷 prefill 5,005 tok/s
  （348,861 tok / 69.7 s，§316）——同量级，我们略慢但他们的专家也走分层（~30 GB > 24 GB）。
  **19,845 是 PHOTON 压缩档**（有损，6/6 Needle 召回），不能直接跟我们无损比。
- PHOTON 的价值对我们 = **冷/长 prompt 的 prefill 成本**：我们热 TTFT 0.42-0.54 s 靠 prefix
  cache（§316），冷 prefill 才是 5,005 tok/s 的战场。8× 层级压缩 + 精确锚定是「长文首 token」
  的现成设计答案——但它是适配器 + profile 机制，移植 = 引擎级工程，不是 .so。
- PrefixRingCache 0.31 ms 热恢复 vs 我们 warm TTFT 0.42-0.54 s：单位不同（恢复 vs 首 token），
  不直接比，但方向一致——两边都靠「前缀复用」吃掉冷成本。
- **动作**：读 `photon/`（Post-L2 PHOTON chunker + adapter loader）与 `--prefill-profile`
  Levels 1-4 的设计，评估我们 400K 冷 prefill 能否借「层级压缩 + indexer 预算」降首 token；
  顺手核 `NEFON_HIP_FUSE_EPILOGUE`（−40 launches/step）与我们 M=1 路径的差距。

---

## 5. 横比与判决

### 5.1 关键数字横比（各报各家，协议不同不可直接串）

| | 卡 | 模型/权重 | decode | prefill | 特色招 |
|---|---|---|---|---|---|
| **我们（Radiance 2.12+66d77f6）** | 7900 XTX + 30 GB RAM（eGPU，Windows） | IQ4R-V4 全驻留 VRAM | **400K 225.3 MEDIAN / 260.9 最优**（DFlash2，§260/§266）；8K 编号 505-525 | 冷 5,005 tok/s；热 TTFT 0.42-0.54 s（§316） | KV 全驻留消断崖；elastic 池；n-gram 上 SSD |
| **rdna3-fusions** | 同卡 | 同容器 | ~311 tok/s（**融合行休眠下**） | — | 14 融合行 + drop-in 插件层级；kbench 2088/2088 |
| **Clifford** | 同卡（Linux 裸机） | Plato-v4 IQ3_XXS | T=1 dense 138.4（**83.5% roofline**）；HE-164 517.7 avg/589.3 peak | 冷 raw 5,491 tok/s | SWAR / 原子退休 / VGPR 节食 / Wave32 WMMA 4.34× |
| **SmallTide** | 9070 XT（RDNA4） | Qwen4 NVFP4+FP8 | （质量档为主，未列 tok/s） | — | 边生成边还 VRAM（0.44 s 还 4 GiB）；phase-aware 采样 |
| **nefon** | 同卡 | Qwen4 EXL3 4.0bpw（~30 GB 分层） | 265.8（MTP k=3）/ 220.0（DF2 tree）/ 135.8（M=1） | **PHOTON 19,845 @142.6K；无损 6,895.5 @255K** | PHOTON-DSA v3 8× 压缩；KVarN；PrefixRing 0.31 ms |

### 5.2 判决（按可动性排序）
1. **rdna3-fusions：终判 = 参考库非拿来即用（§1.6 + repoint 对账）**。①LLP64 `long`→`uintptr_t`
   已修（fork 4e08631），rmsnorm 修复后 kbench 全过 + 2292 全绿；②裸 repro 首分配崩定性 =
   ROCm-Windows quirk 非内核；③**repoint 收益 = 0**（19 行全对账：librhc→DS41/hyv4flash、
   libr3dmoe→inkling2/DS41、libr3ahead→w2a8 2-bit、libr3dx→仅 rmsnorm 同 op 替换——
   qwen4exp 一个都不竞争）。端到端不用测（图行选择不变）。价值 = 同卡 kernel 写法参考 +
   libloader 集成已入库（缺库仅 log）。
2. **Clifford：终判 = 无直接可搬收益（三审计，§2.6）**。SWAR：生产 trellis 零 v_ashr，
   magic 已在用；VGPR：三热点 0 spill、unroll-1 零 delta（本就按 1536/wave32 预算手写）；
   retire：整族 0.28-0.51 ms/step 不够 §1ms 线，且三前提（moe 双 kernel / hc 2 launch /
   gemm_nt barrier 2.4×）两处证伪。**捡到表外真目标**：qsa_score_mx_kernel 256 VGPR/116 spill
   （3.8% 占比，局部可修）、老 gemm_i8a8_tile<*,256> 198 spill、vsa_attn 436 spill——进 kernel 队列。
3. **nefon PHOTON = prefill 侧学习对象**：我们冷 prefill 5,005 vs 他们无损 6,895.5 @255K
   同量级；PHOTON 19,845 是有损压缩档。读 `photon/` 设计 + `NEFON_HIP_FUSE_EPILOGUE`
   （−40 launches/step，与我们 M=1 同形状）评估移植。
4. **SmallTide = 政策笔记，不搬代码**（gfx1100 编不过）：「盯空闲 VRAM → mid-decode 缩/长池」
   进引擎队列（治 400K 边缘态 OOM 的结构性答案）；phase-aware 采样（0.9/0.6）是零成本
   serving A/B 候选。
5. **总判决**：现役 225-260 tok/s @400K 无替代理由；四家给的是**下一批 kernel/政策候选**，
   全部落进既有队列纪律（先测再算、branch 实验、三门验证）。

---

## 6. 出处
- nerdrx/rdna3-fusions：README.md、PLAN.md、docs/INTEGRATION.md、docs/BUILD_REPORT.md、
  git trees API（2026-12-23 抓取）。
- Clifford-Swartz/qwen4-radeon-500-tok-sec：README.md、PHASE4_LINUX_ROCM_WHITEPAPER_ADDENDUM.md、
  git trees API。
- raspy135/SmallTide：README.md、LIMITATIONS.md、docs/qwen4-benchmarks.md、git trees API。
- catonooka/nefon：README.md（PHOTON 行、贡献者表、硬件矩阵）。
- 三审计（§2.6）子代理产物：E:\software\qwen4-vgpr-audit\（carve.py / shipped_meta.yaml 14876 条 /
  resp_common.rsp 复现 flags / exp_moe_e1·e2 / exp_hc_e4）；C:\Users\X\AppData\Local\Temp\iqr_audit_moe.s
  （ISA 直方图源）；退休审计的链清单全带 file:line（rg_kernel r3d_router_gemm_scatter.hip:421-430 等）。
- 我们：docs-probe-results.md §260（KV 全驻留）、§264（语料切片纪律）、§266（400K 画像）、
  §316（TTFT/prefill）、§326-§328（mx1h）、§330（pin 探针/工具链）、§331-§332（普查/同卡筛选）。


---

## 7. 补遗：RedStrata（dai8647/RedStrata f1efdb10，用户 m34664 追加扫描发现）

12-22 `feat(nemochonk): RDNA3 Wave32 WMMA + Layer-First 16K Prefill`（17 文件 +4192，NemoChonk 道非 Qwen4）。
完整取证 `tmp-redstrata-report.md`（未提交）；docs §342 四。

### 7.1 机制（三件套）
- **Wave32 WMMA MoE**（nc_hip_wmma_moe.cuh +833）：非新 ISA——host 侧按专家分桶 NT_M∈{1,2,4,8}
  =16/32/64/128 pairs/CTA 的分组调度 + 零原子 CSR scatter + pinned meta ring；
  MXFP4→INT8 WMMA、QTIP3 trellis 解码→BF16 WMMA（cos 0.999993，b_frag 跨 tile 复用 16-64×）；
  **入口 T≥9 ⇒ prefill 侧机制，decode 不走**。
- **Layer-First Macro Chunking**（nc_engine.cu +899）：residual/latent/topk 卸 pinned host，每 MoE 层
  对 ≤16384 token 一次宏观 WMMA pass（冷专家每层只流一遍，双缓冲 slab 预取重叠），每层一次 sync；
  头注 amortizes PCIe 3.0 H2D 4-16×。
- **GDP 三件套**：fused decode T≤8（4→1 launch/层）、zero-WY prompt prefill（慢 21%：424.5 vs
  336.2 ms/层@T=4096，换 74.8 MiB，opt-in）、zero-hist verify + 单 launch commit（消 106.5 MiB
  → +2 QTIP3 槽/层，默认开）。另有 MTP kv_only 早退（−90% MTP prefill，~2.3 s@4K）。

### 7.2 数字与可搬性判决
- 硬件：7800 XT 16GB + **PCIe 3.0** + DDR4-2666（非我们的卡）。prefill ~160→1,012-1,107 tok/s
  （6.8×）；**decode 51.8-69.8 ≈ 我们 XTX 47.7-65.3** ⇒ 他们 decode 主机受限。
- **不搬**：他们治的正是我们不缺的——512 专家 top-10 / 768 latent / QTIP3 混合驻留 / PCIe 摊薄
  （我们全驻留，layer-first 没有分母；prefill 算力受限 §83；zero-hist/QTIP3 槽没有靶）。
- WMMA 核与我们 libr3d **同层**（r3d_gemm_i8a8.hip:118、r3dh_moe_gemm_iqr.hip:145/:482、
  r3dh_moe_gemm_q.hip = 同条 wave32 wmma_i32_16x16x16_iu8/bf16）——**新意在调度不在核**。
- 自证「数字不搬」：他们的 Q6_B32 直读 INT8 WMMA dense GEMM **输 rocBLAS Tensile BF16**
  （pp4096 477.6 vs 658.7 tok/s）→ 自己 opt-in 关掉。
- 定性：RDNA4/SM86→RDNA3 wave32 WMMA 下放的**第三实例**（§322 Strata #10687、§338-339
  Clifford 之后），编排机制各家独立。

### 7.3 留档探针（一次 profile 定生死，全便宜）
1. NT_M 分桶借思想：profile prefill M=2048 的 moe_gemm_q 每专家 pair 分布，≥90% 判负
   （大 M 平均 64 pair/专家，预期如此）。
2. MTP kv_only：drafter prefill 占比 ≥2% 且走全 pass 才搬。
3. fused GDP：gdn_conv_recur 若 split，k_hip_gdp_fused 是现成模板（打 7.1% 那项）。

### 7.4 全量扫描带（m34664 令，~35 仓）
- 真正新动静仅：nefon v0.5.12（Glimmer 档，非 Qwen4）、RedStrata f1efdb10（本节）、SmallTide
  pager fix、Clifford license→MITNC-1.0；大半停更（rdna3-fusions 停在我们分析过的 HEAD 6f3ca46、
  NeuraliX 12-11、scoria 12-07…）。上游 Brilliance 已 caught-up（2.12.0 已并 677fc38）。
- 速度带 140-340（同卡同模型+DFlash2/MTP）：我们 225-260 @400K、505-525 @8K 编号，落带内，
  **无新离群点**。
