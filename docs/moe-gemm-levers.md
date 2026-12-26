# moe_gemm_q + gemm_nt_q（45.3%）开放杠杆归口报告

调研代理：moe-gemm-probe（只读）· 2026-12-26
仓库：E:\software\_brilliance_probe · gfx1100 (RX 7900 XTX) · Qwen4-35B-A3B IQ4R-V4 + DFlash2
生产基线：400K decode **225.3 tok/s MEDIAN（223.6-225.4）| 16.47 ms/step | 3.71 tok/step | acc 42.5%**（§260 实测，exp29-prod400k）
判决门槛惯例：**≥3% 移植 / <3% 判负**（§374 L22232-22260 建立，§376 L22278-22295 沿用）；三门 = kbench 417/417（worst rel_l2 < 2e-2）+ det hash `782BD37FD282D7C7`（det-check.ps1）+ 8K/800tok/nonce A/B 3-5 发取中位（±1%）。旧惯例「1 ms 线 = 16.4 ms step 的 6%」（§305 L19157 附近）仍在档，但 §374/§376 起以 3% 为准——3% ≈ 0.49 ms，比 1 ms 线更严。

---

## ⓪ 这条线的成本底是什么（先说结论）

45.3% = moe_gemm_q 24.0%（1520 calls/step，130 µs/call，§266 L14767-14783）+ gemm_nt_q 21.3%（4278 calls，41 µs/call）。两者的 IQR 部分**同源**：

- **moe_gemm_q**：实跑 `moe_iqr_kernel`（libr3d/r3dh_moe_gemm_iqr.hip:554），不是 W4A8 的 moe_gemm_q_kernel（§338 L20554-20577 核定；容器 blk.*.ffn_gate_up_exps = trellis u4 + mad + scale.col，IQ4R-V4 GPTQ-trellis）。全实例 0 vspill/0 sspill/0 private，VGPR 158-241。
- **gemm_nt_q 的 IQR 部分** = `ssm_inz`（N=12288 K=2048 = 2048×6 六投影合一，L805/L1604；blk.2.ssm_inz.weight 24 MB）→ `gemm_nt_q_iqr_m64`（libr3d/r3d_i8_gemm_rows.h:262-286，prio 60，168 µs/call，§51 L2558-2565 明判「和 moe_gemm_q 同源，不是新的浪费」）。
- **成本底**：每 128-K unit 每 lane ≈ 208 条指令的 trellis 解码（§50 L2465-2509）；kernel 头注自述 decode ≈ 300 vector instructions/unit/lane "whatever the code width"（r3dh_moe_gemm_iqr.hip:1-35）。权重定死（IQ4R-V4）⇒ 码宽定死 ⇒ **指令数是底，不是带宽、不是形状、不是同步**（§49/§50/§51 L2414-2565；C2/C6/C7/C12 四连判负 §287/§289/§294/§299）。

所以这条线上还开放的杠杆只可能是三类：**① 减少每有用工作的指令数**（换解码形式/融合省 launch）、**② 把指令外的等待藏掉**（流重叠/occupancy）、**③ 打非 IQR 的残余形状**。下面逐条核。

---

## ① 每杠杆现状表

| # | 杠杆 | 信源宣称 | 打哪个 kernel（文件:行） | 我们现状（已核） | 已判近亲 | 还剩什么 | 状态 |
|---|------|---------|------------------------|-----------------|---------|---------|------|
| L1 | NT loads（carnelian F1，IQ_NT/DF2_NT） | +2.0-2.3% decode，24/24 bit-exact，MoE 774 GB/s = 82.3% RO ceiling（docs:19161） | moe_iqr_kernel + iqr_m64 的 load 路径 | load **已是宽向量**：`load_dw<ND>` = v4/v3/v2u 128/96/64-bit（kernelcommon/rad_gpu_iqr_dec.h:90-110、:267-295；u4 ⇒ 32 B/lane/unit，ND=8 dword）；LDG = address_space(1) L2 缓存（libr3d/r3dh_iqr_dec.h:5 → r3dh_common.h:141-147），非 NT | §306 丙 L19208-19214 判 N/A；C12 §299 L17785-17839 三重否定 | **无**（见 ①-A 详解） | **CLOSED ×2** |
| L2 | Strata #53-1：persistent single-launch q4f_iq_kernel（c4648184） | IQ3_S MoE 4.81→2.78 ms（−42.2%）；PR 总宣称 +15-28% decode | Their src/kernels/cuda/*.cu（LDS codebook staging + NK=16 双半-warp Down + RG=2/4） | 我们已是单 kernel、run-aware、无 staging：MAD 形式 kTab=4 **不做 codebook staging**（值靠 __umul24 hash 算，rad_gpu_iqr_dec.h:182、stage() :250-265）；短 run 走 dot_run 无 tile；长 run LDS transpose + 8 WMMA | §149/§177 单 launch 融合已做；C2 关闭（iqr 即最快形式，docs:16881/L17549）；§287 全量 probe | 需读他们 kernel 才能逐件对（unconfirmed static analysis）；宣称的 −42% 含我们已有物 | **OPEN（最大宣称，需先拆件）** |
| L3 | Strata #53-2：FP16 WMMA route-down（q4_route_shared_wmma_kernel，61b4cbd0） | router+shared 1.02→0.59 ms（−42%）；Q4_K 2.33x / Q8_0 ~99% SOL（docs:22119） | 新融合 kernel：router(topk)+共享专家 Gate/Up INT8 WMMA + Down v_wmma_f32 单发射 | 我们 router = 独立 op router_gemm_topk_scatter（2.6%，28 µs/call，760 calls，§266；**从未单独打过**，§293 L16874-16897）；共享专家 = ffn_gate_up_shexp（trellis，3.5%，522 calls，L9681/L7018）+ ffn_down_shexp（i8，1.7%，760 calls，**14-41 GB/s = 全表最低**，L15173/L15086） | dense GEMM 已用 iu8 WMMA（libr3d/r3dh_gemm_i8a8.hip:901 `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`）——「dense INT8 WMMA」我们已有对应物 | route 族融合 kernel 是**新的**：router softmax/topk + 共享专家一发射。目标族 ≈ 2.6%+5.2% = 7.8%/step；若 −42% ⇒ ~3.3%/step（≈0.55 ms） | **OPEN（新 kernel，中成本）** |
| L4 | Strata #53-3：adaptive RG per T（d1c99fc2） | 与 L2 同 PR；commit 题 "adaptive RG (RG=2 for T=1..7, RG=4 for T=8) across all 9…" | 同 L2 | RG 精确定义**未确认**（commit 页截断，只拿到标题）；我们已有 M-band 分派（r3d_gemm_i8a8.hip:563 `mt = M <= 16 ? 1 : 2`；iqr_m64 M≤64；nt=(M+15)/16 cap 8，r3dh_gemm_iqr.hip:419-489） | C7 §294 L16939-17013：M=1→8 只 +47% 且平坦，ladder 无跳变；「限我们的是 trellis decode 不是 wave 数」（r3dh_gemm_iqr.hip:427-430） | 读他们 kernel 定义 RG（row-group？register-group？）再判；我们的 T = 验证窗宽（M≈3.4-4.3 随接受率摆） | **OPEN（定义未确认）** |
| L5 | Strata #53-4：hipBLASLt tuned solution table（88703e4e + gfx1100-hipblaslt-100500.txt） | 含在 PR 总宣称内 | 他们走库路由的 GEMM | **全树零命中** hipblaslt/cublasLt（core/libr3d/libhalo/kernelcommon grep）——我们所有 GEMM 都是手卷 kernel | — | 无落点，除非新加库路由行 | **N/A（不存在对应物）** |
| L6 | llama.cpp #35740：DFlash2 graph 复用（split gf_res_prev arena） | 3.07× graph 复用，+3.2-3.6% decode，~3.7 ms/step host 砍，bit-exact，+0 VRAM（docs:21852） | 我们对应物 = core/runtime/ctx.cpp graph 机制 | **decode 根本不进 graph**：BRILLIANCE_GRAPH_PREFILL_ONLY（ctx.cpp:1683-1692 实测理由——decode 的 launch 被投机宽度塑形 + embed_lookup 在 host，段内活不下来）；capture 基础设施在（:1925 每步读 env，:1677-1733 capture_note，:1735+ flush 同流提交）；**生产 replay = OFF**（start-radiance-qwen4.bat 与 yaml 均无 BRILLIANCE_GRAPH_* 键） | §286/C1 L16100 附近：graph replay 实测只省 4.2 µs = launch floor；机制类（host 串行）已被 §260 kv 全驻留消费掉 6 ms/step（AGENTS.md） | backport 评估的答案：**没有可复用的图**——decode 不是每步重建 graph，是每步根本不 capture。split arena 无从谈起 | **CLOSED（无对应物）** |
| L7 | Q4_K 专家 down 单发射（gh F4 c0f404ab） | +7.2% solo（IQ4 1-GPU 347→372 tok/s，docs:19163） | Strata dig ③ 的探针问题：「我们的 IQR u4 down 是 Q4_K 族吗？」 | **答案：不是**。容器普查（L7017-7019、§338）：ffn_down_exps / ffn_down_shexp = `i8*bf16[1x128]/fwht128` = 普通 i8 块格式——**down 侧没有 trellis/IQR 解码开销可省** | §287 ①②③（docs:16328-16377）：iqr 即最快形式；i8a8 arm 输在形状（16-row 块，1 row/expert 时 15/16 padding）不是位宽；C2′ 转码路径不存在 | down 已是无 IQR 开销的最快形式；剩 = 形状损耗（M≤8 固有）。除非改 down 的块形状，无杠杆 | **CLOSED（近亲已判）** |
| L8 | 共享专家流重叠（gh F2 ncx 01a439062） | 宣称数未入库（docs:19164 只标 measure）；NemoChonk 系 NCX_OVERLAP 采纳 +18-28%（95B，docs:21534-21558 区） | 调度/host 层，非 kernel | 共享专家族 = 5.2%/step（L3 拆件）；依赖链 gate_up→silu→down 串行；routed 与 shared 是否可跨 stream 重叠 = **单流引擎，未确认有无第二 stream**（unconfirmed static analysis） | 无近亲判决 | 先确认引擎 stream 结构；价值 = 藏 shared 链延迟，但两者同在临界路径（down 依赖 gate_up） | **OPEN（低成本先核，收益未确认）** |
| L9 | 草稿质量/接受率（oracle 140.6 vs 119.6；pos0 66.5% 最弱） | +5pp 接受率 ⇒ tok/step +4-5%（docs:19165、§293 三 L16899-16918） | 非 kernel（drafter/语料） | 深度已打满 6.5/7（AGENTS.md）；incoai head §367 判负（−2.7pp）；df2 prefix head §374 判负（0.2%）；置信截断已上线（§307 L19218-19259） | F8 tap audit = N/A（§306 甲 L19194-19200：tap 位已对齐 SGLang/RadixArk 训练位，替代位实测 45% vs 56%） | 接受率是唯一剩的 400K 杠杆（§306 丁 L19216-19217），但不在本线（moe/gemm）内 | **OPEN（线外）** |

### ①-A NT loads 详解（lead 点名核的矛盾点）

**我们 load 路径现状**：u4 码每 lane 每 unit 32 B，走 `load_dw<ND>` 的 v4u（128-bit）向量加载链（rad_gpu_iqr_dec.h:90-110），指针 = address_space(1)（只读/L2 缓存，r3dh_iqr_dec.h:5）。**不是** 16-bit pair read——carnelian 的 `get_int_b2` 原语在我们全树（libr3d/libhalo/kernelcommon）**零命中**。

**「re-measure」要重测什么**：§305 存活者表（L19161）把 NT loads 标 re-measure 的理由是「NT load path ≠ C12 判的 cache hint」。但之后两节已经把它判完了：
- **C12（§299 L17785-17839）**：三重否定——warm/cold 比 1.01×/1.03×（24 MiB ×4 = 96 MiB 轮换集仍等速 ⇒ 全驻 96 MB Infinity Cache，权重读不是瓶颈）；wave A/B（R3DH_I8V_BLOCK_WAVES 1/2/4/8/16）全噪声；prefetch 深度 D 2 vs 4 噪声。r3dh_gemm_iqr.hip:427-430 作者语：限我们的是 trellis decode 不是 wave 数。
- **§306 丙（L19208-19214）**：NT 的 load-path 变体判 N/A（宽 load 病不存在）；只剩 cache-policy 变体，而 ssm_inz 24 MB 每步重读、本来就住在 Infinity Cache 里 ⇒ NT（no-allocate 绕 L2）反而逼 HBM 重读 ⇒ 「对我们大概是 wash 或负」，「无需 kernel 实验」。

**与 C12 的矛盾点**：不矛盾，是两个变体各自被杀——C12 杀 cache-hint 变体（打的是 L2 行为），§306 丙杀 load-path 变体（打的是指令宽度，而我们已宽）。**§305 表里的 re-measure 标注早于这两节判决，应视为过期。** 结论：CLOSED，别再碰。

---

## ② gemm_nt_q（21.3%）专属

**kernel 构成**（libr3d/r3d_i8_gemm_rows.h 全表已读，319 行；路由证据 §51 L2527-2565）：

| 行 | prio | 实现 | 带宽 |
|---|---|---|---|
| gemm_nt_q_iqr_m64 | 60 | r3dh_rad_gemm_iqr_m64（IQR 权重，lane-segment 布局） | M≤64，**ssm_inz 走这条**（168 µs/call） |
| gemm_nt_q_i8a8_halo_m16 | 70 | r3dh_rad_gemm_i8a8_m16 | group 128 i8a8/i8a8h M≤64；§51 点名 #17/#29/#31/#41/#42/#59/#71/#73/#89/#101/#103 共 11 个 op 走这条 |
| gemm_nt_q_i8a8_halo_tiled / iqr_tiled | 65/40 | r3dh_rad_gemm_i8a8_tiled / iqr_tiled | prefill（M>64） |
| gemm_i8a8_multi_m16（op 名 gemm_nt_q_multi） | 50 ONLY | r3dh_rad_gemm_i8a8_multi（r3dh_gemm_i8a8.hip:841，K-parallel fold :867-950，uint4 就地加载 :889-892，iu8 WMMA :901） | M≤16，**最多 5 个 linear 一发射**；:850-852 自述「NT > 1 is not ported: the multi row's M <= 16 is one tile」 |
| gemm_nt_q_gated_iqr_m16 | ONLY | r3dh_rad_gemm_iqr_gated | 「TWO LAUNCHES behind one op」（iqr_m64 → scratch → gated_had_quant_i8g）；M≤16 N%256 silu |
| gemm_i8a8_rb8/rb32/row | 66/67/71 | rb8/rb32/row 变体 | w_rb 8/32/1（vision tower 专用 row） |

**专属开放杠杆**：

1. **NT loads 打不打它？** iqr_m64 部分：与 moe 同源同 load 路径（§51 同源判决 + §306 丙同一套 N/A 理由，ssm_inz 24 MB 住 L2）。halo_m16/multi 部分：load 也已是 uint4 就地（r3dh_gemm_i8a8.hip:889-892）+ iu8 WMMA。**同一结论：NT 无靶。** multi 行的「NT > 1 is not ported」是描述性注释（M≤16 单 tile，NT>1 无意义），不是欠账。
2. **SB=256 chunk barrier（§337 L20520-20553）= CLOSED。** 两个改动已落地：SB=256 分支保留 R3D_RB_CHUNK=4 分块但把 group_barrier() 从循环后移进每 chunk fold 之后（分块曾引入真竞争：末 chunk fold 读 sub[]/acc[] 对下一 group 的 s_sa 写无 barrier）；SB=128 分支回退全 interleave sub[kTM/16]（分块它砍 ILP 8→4 纯亏）。.kd 实证：tile<1,256>/<0,256> = 219 VGPR / **0 spill** / 0 private；<*,128> = 176/0/0；三门全过；exp29 16.02 ms/step 在带内。这条线**没有剩余开放项**（219 VGPR = 7 waves/SIMD 是 wave32 尺子下的占用上限，不是可改项）。
3. **multi 行 5-linear 融合 = 已做**（DFlash2 草稿 gemm 已融合，§343 tier-0 探针①：/graph census 24 个 gemm_nt_q_multi 实节点，K=2048 group=128 i8a8h，「up to five gemm_nt_q_i8a8_halo_m16 K-parallel tiles in one launch」）。
4. **gated 双发射融合 = 开放但小**：gemm_nt_q_gated_iqr_m16 一 op 两 launch（iqr_m64 + gated_had_quant_i8g），libr4d 有 fused epilogue 我们没有（r3d_i8_gemm_rows.h:301-317 自述）。打 = 把量化器折进 GEMM epilogue，省 1 launch + 1 次 scratch 往返。目标 op 的份额未单列（gated_had_quant_i8g 单独 2.6%/1620 calls，§266），融合上限 ≈ 1-2% 级——**低于 3% 门槛的概率大，但这是 gemm_nt_q 侧唯一没判过的结构性融合**。
5. **§51 留下的正主**（L2564-2565）：「剩下真正值得看的是走 gemm_nt_q_i8a8_halo_m16 的那批 op（prio 70），以及 M > 64 时的 *_tiled 行——它们解码的是普通 i8 块，没有 IQR 那层开销」。这批 = 11 个 op（§51 名单），**从未被单独 ablate 过**（exp43 §293 只跳了 gemm_nt_q 整 op = 41.5% 全份额；其中 ssm_inz/iqr_m64 是大头，halo_m16 批的份额至今是暗箱）。这是 gemm_nt_q 侧**唯一真正的开放测量项**。

---

## ③ 排序行动清单（成本/收益）

口径换算：1% ≈ 0.165 ms/step ≈ 2.25 tok/s（225.3 基线）。收益全部用我们的口径。

### 下一会话最该做的一件事：**gemm_nt_q halo_m16 批份额 census + 逐 op ablate**（L-nt1）

- **是什么**：§51 点名 11 个走 gemm_nt_q_i8a8_halo_m16（prio 70）的 op（#17/#29/#31/#41/#42/#59/#71/#73/#89/#101/#103），至今没有单独份额数。做法：/graph census（§343 tier-0 探针同款，零改码）拿每 op 的 N/K/dtype/权重格式 + 逐 op skip ablate（exp43 协议）拆出 halo_m16 批在 21.3% 里的真实占比。
- **为什么是它**：成本最低（探针级，不一定要停引擎——census 走运行中引擎的 /graph；ablate 需重编则走 rebuild-and-restart.bat）；它是 §51 明写的正主；拆完才知道 L3（route-down）和 gated 融合（②-4）值不值得做——**先测后算铁律的直接执行**：现在连 halo_m16 批占几个百分点都是 unconfirmed。
- **预期收益**：本身 0（纯测量），但决定后续两件的排序。
- **成本**：census ≈ 0.5 会话；ablate 若需重编 = 1 次 libr3d 编译 + 三门。
- **门槛**：不适用（测量）；产出 = 份额表进 docs §377。

### 备选 1（收益最大宣称，需先拆件）：**Strata #53-1 q4f_iq_kernel concept port 评估**（L2+L4）

- **是什么**：读他们 src/kernels/cuda 的 q4f_iq_kernel（c4648184 persistent 单发射 + d1c99fc2 adaptive RG），对表我们 moe_iqr_kernel，拆出「我们真缺的机制」。已知我们已有：单 kernel、run-aware dot_run、WMMA 长 run、M-band 分派；已知我们无：codebook LDS staging（MAD hash 不需要）、RG 概念（定义未确认）。
- **预期收益**：宣称 −42% 打 IQ3_S MoE kernel ⇒ 若哪怕 1/3 迁移 ⇒ moe_gemm_q 24% × ~14% ≈ 3.4%/step（~0.56 ms）。**不同 codebase（.cu vs .hip）⇒ concept port + re-measure，不是 cherry-pick**（docs:21840 警告原文）。
- **成本**：读 kernel + 评估 ≈ 1 会话；移植 = 中大（新 kernel 或大改 r3dh_moe_gemm_iqr.hip 786 行）+ 停引擎重编 + 三门 + 语料切片 A/B。
- **门槛**：≥3% 移植 / <3% 判负（§374）。评估先行——若拆件后发现机制已被我们覆盖（大概率部分覆盖），直接判负省一次移植。

### 备选 2（新 kernel，目标族明确）：**route-down 融合**（L3）

- **是什么**：router_gemm_topk_scatter（2.6%，从未单独打过）+ 共享专家 gate/up（trellis 3.5%）+ down（i8 1.7%，14-41 GB/s 全表最低）合成一发射 WMMA 路线（Strata 61b4cbd0 同款思想）。
- **预期收益**：目标族 ≈ 7.8%/step；宣称 −42% ⇒ ~3.3%/step（~0.55 ms）。ffn_down_shexp 14-41 GB/s vs 553 上限 = 3-7% 效率，是表里最难看的数——但形状 2048×512 M≤16 是 latency-bound 小 GEMM，融合省 launch 是主要机制。
- **成本**：新 kernel（中）+ 重编 + 三门 + A/B。
- **门槛**：≥3% 移植 / <3% 判负。

### 备选 3（低成本先核）：**共享专家流重叠现状核查**（L8）

- 先确认引擎有无第二 stream / 调度器结构（host 侧核点，≈0.2 会话），再判 ncx 式重叠值不值得。收益未确认（宣称数未入库）。

### 明确关闭（别再碰）

| 杠杆 | 关闭依据 |
|---|---|
| NT loads（moe + gemm_nt_q 两侧） | C12 三重否定（§299）+ §306 丙 N/A；§305 的 re-measure 标注过期 |
| Q4_K down 单发射 | 我们 down = 普通 i8（非 Q4_K/trellis），无 IQR 开销可省（L7017-7019 + §287） |
| #35740 graph 复用 | decode 不进 graph（ctx.cpp:1683-1692）+ 生产 replay OFF + §286 实测 4.2 µs floor |
| hipBLASLt table | 全树零命中，无落点 |
| SB=256 chunk barrier | §337 CLOSED，0 spill 实证在案 |
| multi 5-linear 融合 | 已做（§343 census 24 节点） |
| C2 装载时转码 / C6 knobs / C7 few-row WMMA | §287 / §289 / §294 已判 |
| hc 线（并排 load 那件） | §376 判负归档，不在本线 |

---

## ④ 开放问题

1. **RG 的精确定义未确认**：d1c99fc2 commit 页截断，只拿到标题（RG=2 for T=1..7，RG=4 for T=8）。是 row-group（每 wave 服务的行组数）还是 register-group？需读源码或 PR 正文。（unconfirmed）
2. **halo_m16 批（11 个 op）的份额暗箱**：§51 只给了名单没给份额；exp43 只做了整 op ablate。这是 ③-首选要拆的。
3. **gemm_nt_q_gated 双发射融合的份额**：gated_had_quant_i8g 单独 2.6%（§266），但融合省的是 launch + scratch 往返，净收益没测过——可能低于 3% 门槛，也可能是 1-2% 级的便宜货。（unconfirmed）
4. **q4f_iq_kernel 的 LDS codebook staging 对我们是否真 N/A**：MAD 形式不 staging（hash 算值），但若他们的 persistent kernel 把 run-aware 调度也搬过来，与我们的 dot_run/blockmap 调度谁优没有对表过。（unconfirmed static analysis）
5. **引擎 stream 结构**：共享专家重叠（L8）的前提是有没有第二条 stream 可用——没核过。（unconfirmed）
6. **#35807 hipGraphExecUpdate 泄漏**（+20 MB/min per conversation，RX 7900 XTX + Qwen4-35B-A3B + MTP，docs:21853）：我们生产 replay OFF ⇒ 理论不触发；但若将来开 graph 化 decode 需先修/验。（未核我们有无同款泄漏面）
7. **1 ms 线 vs 3% 门槛双轨**：§305 存活者表用 1 ms 线，§374/§376 用 3%。本报告一律用 3%（更严）；若 lead 想沿用 1 ms 线，备选 2/3 的判定会松一档——需归口拍板。

---

### 信源索引（本文件引用的全部锚点）

- docs-probe-results.md：§49-51 L2414-2565 · §266 L14760-14783 · §285-299 C 线 L16130-17840（§287 L16328-16377、§289 L16421-16500、§293 L16874-16918、§294 L16939-17078、§299 L17720-17840）· §305 L19122-19189 · §306 L19194-19217 · §307 L19218-19259 · §337 L20487-20553 · §338 L20554-20577 · §343 L20711-20766 · §359 L21490-21558 · §360 L21559-21564 · §366 L21821-21901 · §371 L22093-22182 · §374 L22232-22260 · §375 L22262-22276 · §376 L22278-22295
- kernel：libr3d/r3dh_moe_gemm_iqr.hip（786 行，:1-35 头注、:554 kernel）· libr3d/r3d_i8_gemm_rows.h（319 行全表）· libr3d/r3dh_gemm_i8a8.hip（:841-950 multi、:901 WMMA）· libr3d/r3d_gemm_i8a8.hip（:81-85、:499-501/558/590 SB、:563 mt）· libr3d/r3dh_gemm_iqr.hip（:419-489 launch_form、:427-430、:431-432 kw 规则）· libr3d/r3dh_iqr_dec.h:5 + libr3d/r3dh_common.h:141-147（LDG）· kernelcommon/rad_gpu_iqr_dec.h（:90-110 load_dw、:182 hash、:250-265 stage、:267-295 fetch）· core/runtime/ctx.cpp（:1661-1692、:1677-1792、:1925）· core/sched/draft_depth.h · arch/qwen4exp_fp8/qwen4exp_fp8.cpp:2360-2366
- 外部：github.com/nicejunjie/Strata-rdna3（PR #53 head 1929a629；commits c4648184 / 61b4cbd0 / d1c99fc2 / 88703e4e；issue #47 校准）· llama.cpp #35740 / #35807 / #35805 · gh F2 ncx 01a439062 / F4 c0f404ab