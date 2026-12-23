# moe_gemm_q（400K decode 24.0%）headroom 判决报告

探针：moe-gemm-q-probe（只读调研）· 2026-12-23 · 仓库 main=9357758 · 未提交
证据等级：实测 = 本机 probe/profile/SASS；静态分析 = 源码/编译产物推断。

---

## 判决（先说结论）

**格式基本闭死：u4 trellis 就是这个容量下最快的形，24% 里可攻的部分只剩 C6 式的
M-band 阶梯调参（个位数 %），没有 8-13% 量级的结构杠杆了。**

三条独立实测链同向收敛：

1. **§287 三臂同形实测（12-20，moe_w4nl_probe.cpp）**：同 4-bit 存储下 iqr 比 w4nl
   （=「装载时预展开密集码 + 纯 dot 内循环」的现成物，即 C2 设想的设计）**快 1.5-2.4×**；
   i8a8 臂慢 8×（输在 16-row grouped 形态不输在码宽）。C2 已关。
2. **iqr6 u3/u4/u5 位宽扫描（12-20）**：M=1 全形状 u3≈u4≈u5（13.5-14.9 µs 平），
   M=4/8 时 u4 反而最快（CB=64 = 干净 2-dword 对齐）。**换码宽减 unit 数 ≠ 减时间**——
   unit 数 ∝ N·K/2048 与 B 无关，u2/u3 是容量杠杆不是速度杠杆。
3. **本次 SASS 普查（build-win 12-23 16:53 dll，obj107.elf，§337 之后内核未变——
   `r3dh_moe_gemm_iqr.hip` 最后改动 = 0451bd6 12-14）**：见 §一。解码占循环 ~60% 指令，
   但指令不是墙——测得指令吞吐仅为发射屋顶的 12-22%，**kernel 是延迟/ gathers 受限**。

---

## §一 Q1：每 unit 指令构成（SASS 实测，非 §49 重抄）

生产 decode 实例：r4dchain @0x8c200（2944 instr）+ HaloUnchained @0x90b00（2804），
mangled `FormT<6,4,0,16,0,3>,KW=1,RTB=4,MAP=false,NT=1,TPW=1` = `R3DH_MOEIQR_GO(1u,4u,false,1u,1u)` ✓
（与 §五十 launch_form 一致；wide_k r4d @0x82c00、MAP-grid @0x7d600 为其他形状）。

**unit 几何**（r3dh_moe_gemm_iqr.hip:135-143, :167-221 + rad_gpu_iqr_dec.h:178-243）：
unit = **128 N 列 × 16 K = 2048 权重**（u4 = 1 KB/lane×32 = 每 lane LANE_BITS=64·B bit）。
lane l 持列 4l..4l+3；q=0..15 = 16 个 K 位置（tile row 15−q）。

**NR=1 dot kb-loop（r4d 0x8fbd8..0x90540 = 327 条；带预取支路 ..0x905d8 = 352 条）**：

| 指令 | 计数 | 来源 |
|---|---|---|
| v_mad_u32_u24 | **64** | `__umul24(state, A)` :198 |
| v_dot4_i32_iu8 | **65** | 64 hash-dot（:201 sudot4→vdot4）+ 1 b0（:186） |
| v_and_b32 | 72 | 64 × `&0x3F3F3F3F`（:198）+ 8 其他 |
| v_bfe_u32 / v_perm_b32 | 40 / 12 | state() 抽取两条 lowering 路径 |
| v_fmac_f32 | 16 | acc 折返 :206 |
| v_alignbit_b32 / v_lshrrev | 8 / 8 | mids()（rad_gpu_iqr_dec.h:227-233，NW=3） |
| s_waitcnt + 标量/分支 | 4 + ~19 | 流水控制与循环机器 |

- **§49/§50 的「~208 条」= 核心语义指令（64 state + 64 umul24 + 64 dot4 + 16 fma = 208），
  仍然成立**；但真实循环体 = **327（内环）/ 352（预取主路）**，另 ~120-145 条是
  columns/mids 窗口抽取、激活 broadcast（perm :182）、scale 取值、循环机器。
  解码相关 ≈ 200/330 ≈ **60%**。NR=2 = 419/448（dot4×130，decode 共享）；
  **tile 路（WMMA）= 450/473：同样付 64 umul24 + 64 dot4 的解码税**，再 + LDS 转置
  （ds_store_2addr×8 + ds_load_b128×8）+ **v_wmma_i32_16x16x16_iu8×8**。
- 两个回边 = peeled/prefetch 双路径；352 条预取路是常态（global_load_b128×2 提前一发）。
- **指令不是墙**：S1 M=4 实测 71.4 µs/8.04 MiB/call → ~52G instr/s，仅为
  96 CU×2 SIMD32×2.3 GHz ≈ 442G/s 发射屋顶的 **12%**（M=1 dot 路 ~99G/s = 22%）。
  字节侧 118-309 GB/s = 887 峰值的 13-35%。**两侧都没贴顶 → 延迟/gather 受限**，
  与 §287「mad dot 不是指令墙」互证。

## §二 Q2：trellis 解码能否 WMMA 化 / 变便宜（不改 u4）

- **WMMA 化已经做了**：tile 路每 unit 8×v_wmma_i32_16x16x16_iu8，解码→密集 i8
  （rows()，rad_gpu_iqr_dec.h:300-388，value = bytesum(h)−126）→LDS→WMMA。
  「先解码再走 tensor core」= 现役形态，不是候选。
- **state() 已向量化**：byte-aligned 快路径 = 1 条 v_perm（window()，dec.h:53-62）；
  非对齐尾路 = alignbit+bfe。编译器已给出每 state ~1-2 条的下限形态。
- **查表化（64K 项 value LUT）分析性关闭**：gfx1100 LDS = 64 KB/CU，64K×1B 恰好吃满
  LDS 且与 tile 缓冲抢容量；ds_read 延迟换不掉 umul24+and 的 2 条，净打平。
  （MAD 码 h=(st·A+Bc)&mask 可折成 value(st) 单函数，LUT 可行但无收益。）
- **sudot4 之外无更快累加**：gfx1100 无 FP4/FP8 TC 指令（§285 关闭清单 L16227；
  K3 实验证 exact-decode 与 FP4 TC 同速，差 1-2%）。v_dot4_i32_iu8 即标量 4-way 点积最优。
- **装载时预展开（C2 的本体）已被 §287 实测杀死**：w4nl 臂就是该设计的现成物，
  同字节慢 1.5-2.4×；i8a8 臂慢 8×（16-row grouped 形态下每专家 1 行 → 15/16 padding）。
  转码路径 C2′ 不存在：容器已是 IQ4R-V4 = iqr 行，转 w4nl 是降级。
  **风险账也翻了**：§285 估「专家字节 0.52→1.04 GB/步仍低于带宽顶」——但既然指令/延迟
  才 12-22% 利用率，多付的字节不是问题，**少付的解码指令也不是问题**——两边都松。

## §三 Q3：上游格式对照（~u4 体积下谁更快）

| 格式 | 体积/权重 | gfx1100 上的形态 | 判决 |
|---|---|---|---|
| trellis u4（现役） | 4.33 bit（5 平面实测） | dot/vdot4 + tile WMMA | **最快形（§287 三臂）** |
| fcys w8a8_fwht128 | 8 bit + 每 256 列 fp16 scale | 原生 INT8 WMMA（v_wmma_i32_16x16x16_iu8，SASS 已在用） | 字节 2×；赢面在 prefill WMMA 吞吐——**我们不缺 prefill**（§322 判）；decode 侧 i8a8 臂 69-129 GB/s 已输形态 |
| Strata BF16 WMMA grouped | 16 bit | BF16 WMMA（PR#10687） | 字节 4×：16.4→~65 GiB 爆容量（预算 34-38 GiB）；且同样是 prefill 赢面 |
| mxfp4（E2M1+E8M0/32） | ~4.25 bit ≈ u4 | **gfx1100 无 FP4 WMMA 指令**（关闭清单 L16227） | 「WMMA-native 同体积」在本卡不成立——没有那条指令 |
| u2/u3（FWHT 旋转治 outlier） | 2-3 bit | 同 dot/tile 形态 | **时间平**（扫描实测），容量 −33%/−50% |

- **容量张力无解也不需要解**：WMMA-native 格式都更大，但既然 kernel 是延迟受限
  （字节只用到 13-35%），更大的字节不疼——疼的是已经付掉的解码流水。所以张力点
  （「WMMA 格式更大」）不构成换格式的理由；反过来 u4 的 1 KB/unit 小字节也不是优势来源。
- **FWHT 的角色**：fcys/hipfire 用 FWHT-128/4/3/2 旋转除 outlier，让低 bit 不掉质量
  （abi/rad_encoding.h:64、libv20/v20_iqr.h:156 signed rotated quants B∈{2,3,4}）。
  它治的是 **u2/u3 的质量**，不是 trellis 的解码成本——解码指令数 ∝ unit 数 ∝ N·K/2048，
  与码宽/旋转无关（u3 扫描平已证）。FWHT 进不了「更快」的账，只进「更小」的账。

## §四 Q4：u2/u3 容量档的账

- **指令账**：unit = 128 列 × 16 K = 2048 权重，与 B 无关；每 unit 解码 = 64 state +
  64 umul24 + 64 dot（恒定）。⇒ **换码宽不减指令、不减时间**（实测：M=1 u3/u4/u5 =
  13.5-14.9 µs 平；M=4/8 u4 最快 18.5-20.8 vs u3/u5 21.2-22.1——u4 的 CB=64
  对齐是甜点）。**「解码指令 ∝ N×K/码宽」不成立：∝ N×K/2048，码宽只改字节。**
- **容量账**：IQ4R 专家 16.40 GiB → u3 ≈ 12.3 GiB（−4.1）、u2 ≈ 8.2 GiB（−8.2）。
  本机专家已全驻留、kv-resident 409600 也装得下——**VRAM 不是当前约束**，
  u2/u3 只在「想给 KV/drafter/更大 head 腾地」时才值。质量账未测（需 det-check +
  困惑度/接受率 A/B；接受率对质量最敏感，§264 语料切片摆 20pp 的教训适用）。
- **注意**：u3/u2 是 trellis 码宽（B），FWHT 旋转是它的质量配套（§三）——两者绑定评估。

## §五 24% 到底是什么（机制闭合）

- 生产 decode 每步 moe 成本 = **38 层 × (S1 71.4 + S2 44.0) µs = 4.39 ms**（M=4 probe × 38），
  与 §266 profile 的 24%×16.5 ms = 3.96 ms、§285 的 4.37 ms 一致（profile 窗口含 M-mix）。
  **探针-引擎闭合，无隐藏项。**
- 每 call 形态：8 专家去重路由（draft 链同源，字节与行数无关，§285 L16113-16118）
  → 每专家 ~1 MiB gate_up gather + ~0.5 MiB down → **gather 延迟 + 解码流水深度**是主成本；
  M=1（27.3 µs，309 GB/s）→ M=4（71.4，118）→ M=8（126.6，66 GB/s/字节但 15.8 µs/tok 最优）。
  **每 token 成本随 M 单调下降**（27.3→23.1→17.9→15.8 µs/tok）：moe 的均摊杠杆在
  接受率（M 是 drafter 给的），不在 kernel。
- 剩余可攻面（都小）：
  ① **M-band 阶梯/路径交叉点**（C6 邻域）：M=4 处 dot 路（2 次 NR=2 run ≈ 838-896 条）
     vs tile 路（450 条 + LDS/WMMA 流水）的延迟-吞吐交叉未扫；R3DH_MOEIQR_GO 的
     NT/TPW/RTB 旋钮对 M=4 的响应未测。**静态分析：tile 路指令更少但流水更深，
     M=4 恰在交叉区，可能有 5-10% 空间——未测，标静态。**
  ② 预取深度：352 条路已提前 1 unit（global_load_b128×2）；加深的收益受 gather 延迟
     与寄存器压力约束（§337 刚把 spill 压到 0，VGPR 预算紧）。
  ③ S2（down，N2048 K512，sorted AG128）M≥2 效率异常低（M=8 = 54 GB/s vs S1 同档）——
     短 K（nkb=4）下 fetch/scale/flush 每 unit 开销占比高；若可修，S2 占 moe 的 ~38%。

## §六 值不值得动 + 最小验证方案

**判决：不值得动结构（格式闭死），值得留一次便宜的 M-band 扫描（①③，静态估计
合计 5-10%，即 1-2% step time）。** 24% 的大头是「8 专家 gather + 解码流水」的物理
延迟，在指令（12% 利用）和带宽（13-35% 利用）双松的条件下，这是延迟受限 kernel 的
正常形态——§285 自己的话：「这台机器的 decode 已基本是指令/调度机器不是带宽机器」，
而 §287 进一步把「指令」也划掉了：剩下的是**延迟**。

最小验证（若 lead 决定追）：
1. 扩 moe_w4nl_probe.cpp 的 iqr 臂：M ∈ {1,2,4,8} × 强制 path（dot NR=2 vs tile）
   × 生产形状 S1/S2，kbench 计时（§287 已修 gate，方差 0.7-1.4% 可信）。
   **判据：M=2-4 存在 dot 路赢面 ≥5% 才进引擎 A/B。**
2. S2 短 K 开销消融：把 down 投影的 nkb=4 形态单独 profile（fetch/scale/flush 占比）。
3. 两者都不动 → 24% 归档为「u4 trellis 延迟地板」，moe 线关闭，余量全给接受率（C8）。

---
*锚点：r3dh_moe_gemm_iqr.hip:135-230（dot_run）、:2207（ROW_DEV_NOTUNE 注册）；
kernelcommon/rad_gpu_iqr_dec.h:28-79/178-243/267-405（FormT/window/state/rows/fetch）；
docs-probe-results.md §266 L14769、§285 L16099-16259、§286 L16260-16283、§287 L16328-16376、
§288 L16378-16419；obj107.elf（libr3d.dll 12-23 16:53  carved，SASS 普查原文
E:\software\qwen4-vgpr-audit\obj107_dis.txt + analyze_moe_loops.py）。*