# 三方向探查归口报告：moe_gemm_q / launch 融合族 / prefill 新 kernel

2026-12-23 晚。用户令（m34453）：「moe_gemm_q，launch 融合族，TTFT/prefill 88.8s 的新 kernel。这三个探查一下」。
方法：三只只读调研子代理并行（moe-gemm-q-probe / launch-fusion-probe / prefill-kernel-probe），
lead 对每条最吃重论断做代码核实（铁律一 Code-First：docs 是历史参考，磁盘代码是唯一现实）。
生产引擎 PID 56420 全程未停。仓库 main=9357758。

分报告：`tmp-moe-gemm-q-report.md`（11,130 B）/ `tmp-launch-fusion-report.md`（20,908 B）/
`tmp-prefill-kernel-report.md`（9,742 B），均 LF 未提交。本文件是归口。

---

## 〇、判决总表

| 方向 | 判决 | 一句话 |
|---|---|---|
| ① moe_gemm_q（24% decode） | **格式闭死** | u4 trellis 就是这个容量下最快的形；24% 里只剩 C6 式 M-band 调参（个位数 %），无 8-13% 结构杠杆 |
| ② launch 融合族 | **采完** | 715-803 launch/步已是融合形态；候选全落地或判负；剩余静态候选全 ≤1 ms |
| ③ prefill 新 kernel | **kernel 级闭死** | 配置/QSA/MoE/GEMM/HC/chunk/spill 逐层闭；唯一 1.38× 候选是有损设计非 .so |

**三向收敛**：① 和 ③ bottom 在**同一条 IQR 解码指令数下限**上（decode 24% 与 prefill 24.6% 是同一个
成本）；② 的 16.45 ms 分解里「trellis 指令 1.9 ms」也是这条线。⇒ 三条探查合起来只有一个结论：
**kernel 层采完了，剩下的均摊杠杆在接受率（C8），不在任何单 kernel。**

---

## 一、moe_gemm_q（方向①）—— 格式闭死

### 代码核实（lead，r3d_rows.cpp:3555-3680 的 row 表）
`moe_gemm_q` 名下挂**八条 kernel row**（docs §四十九只提了 iqr 一条，讲窄了）：

| row | 格式 | 解码路径 | 关键事实 |
|---|---|---|---|
| **moe_gemm_iqr**（生产） | trellis u4-mad（i8a8h） | dot_run 位解码 + 长 run 走 LDS tile | **已带 FWHT-128**（r3d_rows.cpp:3558「/fwht128 against had_quant_act_i8g's activation」） |
| moe_gemm_mxfp4a8 | E2M1 块 | f16 wave-matrix | gfx1100 **无 FP4 WMMA 指令** = 硬伤 |
| moe_gemm_w4a8 | int4 块 | i32 wave-matrix（int8 臂 bit-exact） | **prefill 掉 libavx**（r3d_rows.cpp:3598） |
| moe_gemm_w4a4 | int4×int4 | i32 wave-matrix，bit-exact | **prefill 掉 libavx**（r3d_rows.cpp:3678） |
| moe_gemm_i8a8 / _ag256 | int8×int8 | i32 wave-matrix | |
| moe_gemm_w4nl / e4m3 / bf16 | 码本/fp8/bf16 | 各自 wave-matrix | w4nl = 预展开设计的现成物 |

docs 的「格式绑定、只有换码宽一条路」**被代码修正为**：有整张格式菜单，但每条都在容量或指令数上输。

### 子代理证据链（三链收敛）
1. **SASS 普查**（obj107.elf = 12-23 dll，内核自 0451bd6 12-14 未变，§337 后）：unit = 128 列×16K =
   2048 权重；NR=1 dot 环 = **327/352 条指令**（§49 的 208 = 核心语义指令 64 state + 64 umul24 +
   64 dot4 + 16 fma，仍成立；真实环 ×1.6，多出的是窗口抽取/激活/流水机器）；tile 路 450/473 条
   **同样付满解码税**再 + LDS + 8×WMMA。解码占 ~60%。
2. **但指令不是墙**：实测 ~52G instr/s = 发射屋顶（442G/s）的 **12%**；字节 118-309 GB/s = 峰值
   **13-35%** ⇒ **延迟/gather 受限**，与 §287「mad dot 不是指令墙」互证。
3. **§287 三臂实测**：同字节对手 w4nl（= 预展开设计现成物）慢 1.5-2.4×，i8a8 慢 8×（形态输）；
   C2 预展开与 C2′ 转码均关闭。state() 已被编译器降到 1 v_perm/state；64K LUT 打平（吃满 LDS）。
4. **位宽扫描**：unit 数 ∝ N·K/2048 **与码宽无关**——u2/u3 不减指令不减时间（M=1 全平，u4 反最快
   = CB=64 对齐甜点）；纯容量杠杆（−4.1/−8.2 GiB），而 **VRAM 非当前约束**。
5. **上游对照**：w8a8_fwht128 = 2× 字节、赢 prefill（我们不缺）；BF16 = 4× 字节爆容量；mxfp4 ≈ 同
   字节但无 FP4 WMMA 指令；FWHT 治 u2/u3 质量、不治解码成本。
6. **账闭合**：38 层 × 115.4 µs（S1+S2 @M=4 probe）= 4.39 ms ≈ 24% ✓；µs/tok 随 M 单调降
   （27.3→23.1→17.9→15.8）——**moe 的均摊杠杆在接受率不在 kernel**。

### 若一定要追（唯一开口）
扩 `moe_w4nl_probe` iqr 臂：M∈{1,2,4,8} × 强制 dot/tile 路 × S1/S2 + S2 短 K（nkb=4，M=8 仅
54 GB/s，占 moe 38%）开销消融。**判据：M=2-4 dot 路赢 ≥5% 才进引擎 A/B；否则 24% 归档为 u4
延迟地板，moe 线关闭，余量给 C8 接受率。**

---

## 二、launch 融合族（方向②）—— 采完

### 每步 launch 数（实测）
**715-803/步**（715 = §296 dump5−dump4：主模型 425.2 + dflash 96.0 + 非 blk 193.8；802 = §216
154821÷193；差 = adaptive spec 深度）。op 窗口口径 ~460/步（§285）。计数法 = `ops-per-step.py` /
dump 差值（/metrics 无 launch 计数器）。**~166-217 launch/token，已是融合形态**（llama.cpp W7900
~1600 dispatches/token，§322）。

### 16.45 ms/步的分解（最值钱的一笔账）
```
launch 4.1 ms   + trellis 指令 1.9 ms + gap/sampler 2.8 ms + 状态类 2.2-3.0 ms + 贴顶流式 5.3 ms
```
- host 提交地板 1.30 µs × 802 ≈ 1.0 ms = **6%**；rank 实测 2.08-2.27 ms = **12.7-13.8%**（含 libavx
  + 采样）；GPU 侧每-launch 固定池 3.9-4.2 ms = **25%**（上界 6.8 ms = 41%）。
- §285 判语：「已是指令/调度机器，不是带宽机器」。
- libavx 面：电源计划 2.47×（铁律零）；阻塞 host 站点仅 embed_lookup_q 0.6%。

### 候选全采完
- **已在生产**：bkey_tail（3→1，+0.5% 噪声）、hc_write_read（2 launch，write 内嵌 normdec）、
  router 单 launch（38/步，2.53 ms 已是融合后）、dflash2 gug（接受率 +3.9pp，**本机唯一靠融合数值赢**）、
  C4(a)(c)、shared-expert 折叠（rad_block_moe_q.h:2580）。
- **已判负**：C4(b) qkv multi 1.36%、C11 megakernel 上界 4.13% < 1 ms 线（6.05%）、GDN+HC 0.015%
  （§39）、prefill 融合版 0.09%（§70）。
- **剩余静态候选全 ≤1 ms**：qsa score+select+tail 链融合（sglang TopK V2 #30274 对应物，**唯一没被
  逐条判过的**）、moe_gather 折进 scatter、PLE 多 GEMM。
- **sglang 三件全有对应物**：prologue fusion = bkey_tail 已落地；TopK V2 = router 已落地；Spec V2 =
  draft-suffix + IndexShare（engine_draft.cpp:183-184）结构已有。

### graph 化不值
机制在且已修好（ctx.cpp:1659-1806，prefill 12 segments golden 393 ✓），但实测每 45-dispatch pass
只省 **4.2 µs**（floor 1.23 ≈ b2b 1.30，提交层已贴底），decode 参数每步变，且 3.9-4.2 ms 池是 GPU
侧 dispatch/drain，graph 碰不到。

### 唯一值得的探针
qsa 链融合（probe 加 qsa shape，不动 libr3d 不停引擎；≥0.5 ms 才动 arch；预期 ≤1 ms、大概率噪声
——bkey_tail +0.5% 与 select 负值是先例）。

---

## 三、prefill 新 kernel（方向③）—— kernel 级闭死

### 逐层闭死
- **配置层**：§316 戊/己判负（int8-HC N/A、Fused FP16 pair 是 TP 数、SB=256 spill 关）。热 TTFT 恒
  0.42-0.54 s（prefix cache 全命中），冷 69.7 s = 5,005 tok/s = 0.1998 ms/tok 线性。88.8 s 是 KV
  流式时代（§305），§260 全驻留后已消 24.4 s 空等。
- **QSA kernel**：§341① 线程核 prefill M=64/256/2048 = 2.11/2.20/1.47× 慢，判据 ≥1.5× 无一达到；
  坐 scalar-FMA roofline ~29.9 TFLOP，低于 WMMA。
- **MoE**：moe_gemm_q 已是融合 kernel（40 层×386 步 = 15440 次单发射，§177 L8991），成本 = IQR
  解码 ~208 指令/unit（§50）**与 M 无关**（§49）⇒ prefill 大头（24.6%）就是这条指令数下限，
  **与方向①重叠**，§176 已判 IQR 路径在指令数下限、容器已是 trellis u4。
- **GEMM/HC/chunk/spill**：prefill GEMM 527 GB/s 带宽界、barrier 只值 1.15×（§44）；HC 融合版
  M=2048 净亏 0.09% 已回退（§70）；chunk 4096 差 0.17 GiB 四次全败（§171-174）；spill 全清（§337b-339）。

### 候选逐个判
- (a) Strata grouped experts 不缺——他们 5.4× 靠「多 kernel→融合」+ BF16 dtype，我们早已融合且是 IQR。
- (b) radix top-k：tie 已确定（§323④），QSA 仅占 prefill 4.07%，收益 ≤2% 且是确定性杠杆。
- (c) WMMA 专家路径已有（mx 形态 prefill 全胜）。
- (d) chunk 8192 VRAM 不可达，且 348K 冷 prefill 已线性。
- **唯一 1.38× 候选 = nefon PHOTON 无损档 6,895.5 tok/s（同卡）**——但是**有损设计 + 引擎级工程
  （~230 MiB 适配器），非 .so**。

### 用户侧真值
重复 prompt chat 热 TTFT 0.42-0.54 s，prefill kernel 值 ≈0；冷 69.7 s 只在 novel prefix，1.38× 也只
省 ~19 s 一次性。**判决：不值得动。** 复核成本 = 一次 `RADIANCE_PROFILE_PREFILL` 引擎跑（零重编）。

**诚实标注**：稳态 prefill 画像是 12-14 dump #3，**post-2.12 无新 profile**，份额外推标「静态分析」
（依据 §326：2.12 = dtype 语义、上游零新 kernel）。

---

## 四、归口结论

1. **三条全部判负**，且①③合流在同一条 IQR 解码指令数下限、②的 trellis 1.9 ms 也是它。这不是三次
   独立的「没什么可做」，是**同一个地板的三个面**。
2. **kernel 层采完了**。400K decode 16.45 ms 里：launch 4.1（采完）+ trellis 1.9（u4 延迟地板）+
   gap/sampler 2.8 + 状态 2.2-3.0 + 贴顶流式 5.3。能动的只剩 M-band 调参（个位数 %）与 qsa 链融合
   （≤1 ms 大概率噪声）。
3. **剩下的真杠杆是接受率（C8）**：µs/tok 随 M 单调降（27.3→15.8），moe 的均摊杠杆在接受率不在
   kernel；drafter 深度已打满 6.5/7（§260），再往上要换 drafter 或换语料。
4. **代码核实抓到的 docs 债**：moe_gemm_q row 表 docs 讲窄了（八条 row 只提一条）、iqr 已带 FWHT-128
   docs 没记、w4a8/w4a4 prefill 掉 libavx docs 没记、r3d_rows.cpp 行号漂移（3189→4846）。已在本报告
   钉住，建议回写 §338 或新开一节。

### 候选下一步（按价值）
- **C8 接受率**（唯一结构性杠杆，但 drafter 深度已打满 ⇒ 换 drafter / 换语料 / ngram 调参）。
- **moe_w4nl_probe iqr 臂扫描**（方向①的唯一开口，便宜，判据 M=2-4 dot 赢 ≥5%）。
- **qsa 链融合探针**（方向②的唯一开口，≤1 ms 大概率噪声）。
- 旧账：docs §302 未写、C8 --draft-depth-load、ngroup=1 实测、Strata-rdna3 两修推 origin、
  llama.cpp q4_0 issue + PR #35400 评论、#35514 仍 open。