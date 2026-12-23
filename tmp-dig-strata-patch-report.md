# Strata 补丁箱深挖报告 — kiiiyooo666/Qwen4-7900XTX-Strata-Patch

日期：2026-12-23 ｜ 调查人：dig-strata-patch（只读 + 克隆 + 本报告，不动生产引擎 PID 58476）
克隆位置：`E:\software\_brilliance_probe\tmp-amd-sweep\tmp-amd-sweep-clones\Qwen4-7900XTX-Strata-Patch`（单提交 `2d10417`，2026-12-12，作者 kiiiyooo666）
对象：Radiance 2.12.18 / Brilliance gfx1100 fork，Qwen4-35B-A3B IQ4R（davetha 容器），RX 7900 XTX（gfx1100，96 CU）。
方法：纯静态分析（读补丁 + 对照我们树内代码与 docs-probe-results.md）；未编译、未跑探针。凡未实测的推断一律标 **unconfirmed**。

---

## §0 判决总表

| # | 补丁件 | 判决 | 一句话理由 |
|---|---|---|---|
| ① | wave32 permlanex16 → shfl_xor 修复 | **不值（已被我们覆盖）** | 同一 clang sink bug 的第三种修法；我们 clang 24 + first-step 归约结构上 bug 不在场（§330 探针四格全 0） |
| ② | MOE_SH9 fused prefill（IQ/IQ2 +40%） | **不值（已被我们覆盖）** | 修的是他们 IQ3_XXS 的 FP16 退回回归；我们 iqr prefill 早已单 launch 融合、坐 IQR 指令数下限，无退回可救 |
| ③ | QSA_INDEX_SHARE（verify 只给 anchor 行打分） | **边缘 — 先探针再判** | 是我们没覆盖的新轴（行削减），但我们探针实测 qsa_score 不随 M 线性（M=4 0.137 ms vs M=8 0.100 ms，block-read-bound），上限缩到 ~1-2% 而非 3%+ |
| ④ | rdna_gr V3（单波 + 内联量化零原子） | **值得探（低 EV）** | 对应我们 hc_write_read 12.3%≈2.0 ms/step；波量子调优与零原子内联量化我们无对应物，但我们 hc 是 normdec 融合结构，可搬性未确认 |
| ⑤ | DF2_Q4_FAST（signed Q4_0 nibble + branchless） | **不值（N/A）** | 他们的 draft 是 Q4_0 pack，nibble xsum 可省；我们的 DFlash2 draft 是 i8 gated-fold 融合（gug），无 nibble 修正可省 |
| ⑥ | HIP_ROUTE_PLAN（router+plan 单 launch） | **已被我们覆盖** | 我们 router_gemm_topk_scatter 已是 ONE-launch 融合核（docs L17604） |

**总判决：六件里五件已被我们覆盖或 N/A，唯一的新轴（③ QSA_INDEX_SHARE）被我们自己的探针数据削了上限；真正值得花一次探针的只有 ④（低 EV）。这个补丁箱对我们是「平行世界的同类工作」——同卡、同 bug 家族、同 MoE/QSA/HC 结构，但量化格式（IQ3_XXS vs IQ4R）和引擎架构（Strata .cu vs 我们 libr3d/libr4d）都不同，搬的是机制不是文件。**

---

## §1 身份（问题 1）

**谁、基于什么：**

- 仓库 `kiiiyooo666/Qwen4-7900XTX-Strata-Patch` 只有 4 个文件：
  - `README.md`（6,491 B，实测数字 + 84 轮调优记录）
  - `config-q084-example.json`（2,234 B，「Q-084」冠军配置）
  - `LICENSE`（1,114 B）
  - `strata-qwen4-gfx1100.patch`（251,535 B ≈ 245.6 KiB，README 自称 ≈241 KiB；4,334 行、138 hunk）
- **「23 文件」是补丁 stat，不是仓库文件数**：patch 触碰 Strata 仓库 `engine/` 下 23 个文件（+2,784/-302），全部列出见 §2。
- **基线**：patch 头三个 index 哈希指向 Niko1221/Strata 主线提交 `7f7dda380ce302f21439c5ad7f94d854f6048afd`（2026-12-07，commit msg "qwen4: GSQ-RCO through the Terminal only until Strata app 0.2.29 … Control 0.1.76"）。GitHub compare API：`7f7dda380...main` → **ahead_by=1760, behind_by=0**，即基线是 Strata 主线的祖先，主线现领先 1,760 提交。
- **回答 lead 的问题「是 Strata 的 RDNA3 分支补丁还是同物？」**：
  - 是 **Strata 主线补丁**（app/control 0.1.76 时代，2026-12-07 基线），不是 Strata-rdna3 fork 的分支产物。补丁直接改主线的 `engine/src/kernels/cuda/*.cu`，用 `__HIPCC__`/gfx1100 分支做 RDNA3 特化。
  - 与 §329 扫过的 Strata-rdna3（352ec7f2 / e728fa47 / 9c0811ee）是**不同仓库、不同修法**：e728fa47 对 permlanex16 sink bug 用 pin（非 clang-22 才 pin）；本补丁把非收敛 permlanex16/update_dpp **整体换成 `__shfl_xor_sync`**（收敛原语，bug 结构上消失）。同一 bug 家族的两种解法 —— 我们 §330 的 pin 探针是第三种视角（本机 clang 24 无 bug）。
- **对象模型**：Qwen4-35B-A3B **GSQ-RCO-IQ3_XXS**（≠ 我们的 IQ4R davetha 容器）+ DFlash2 q4_0-selq4 draft（同为 DFlash2 家族，但他们的 pack 是 Q4_0，我们的是 i8 gug）+ 可选去审查控制向量（12..29 层）。卡 = RX 7900 XTX 24 GB Windows HIP gfx1100 + 31.3 GiB RAM + 6C12T。84 轮调优，「Q-084」= 第 84 轮冠军配置。
- 我们的引擎架构与它不同构（Strata = `engine/src/kernels/cuda/*.cu` 单文件大核 + strata core；我们 = libr3d/libr4d + r3dh_*.hip + r3d_rows.cpp 行注册表），所以**可搬性 = 搬机制，不是 cherry-pick 文件**。

---

## §2 23 个文件清单（patch 内行号）

| patch 行 | 文件 | 内容一句话 |
|---|---|---|
| 1 | engine/cmake/strata_geometry.cmake | `STRATA_KV_FP8` option 化（+4/-1） |
| 17 | engine/cmake/strata_gpu_engine.cmake | 构建开关接线（+6/-1） |
| 35 | engine/include/strata/core/q4_opt.hpp | `q4_opt_lossy()` 落 `rdna23_exact()`（+2） |
| 48 | engine/include/strata/core/rdna23_opt.hpp | gfx1100 卡识别：48/96 MP、22-26 GiB、pci 0x744c、名字含 "7900 XTX"（+6） |
| 65 | engine/include/strata/kernels/native_mmvq.hpp | 新声明 `rdna_kq_mmvq2` / `rdna_q80_dpp_mmvq2` / `rdna_sh_gu_swiglu_q5k`（DPP fused pair GEMV）（+7） |
| 83 | engine/include/strata/kernels/qsa_select.hpp | 声明 `qsa_share_anchor_sel(ids, steps, nq, cap, stream)`（+4） |
| 96 | engine/include/strata/kernels/verify_kernels.hpp | 声明 `route_and_plan_512x10_hits(_supported)`：router top-10@512 experts + partial-residency hit plan 单 launch（+6） |
| 113 | engine/src/core/verify.cpp | 调度侧：QSA_INDEX_SHARE 的 `n_iq` 门、QSA_FUSE_KV、GDN_FUSE_QKVZ 接线（+110/-23） |
| 390 | engine/src/kernels/cuda/dflash2.cu | ⑤ DF2_Q4_FAST（+97/-9） |
| 540 | engine/src/kernels/cuda/iq_kernels.cu | IQ 族核（配合 MOE_SH9 扩型）（+273/-23） |
| 985 | engine/src/kernels/cuda/megakernel_gdn.cu | GDN megakernel 小改（+1/-22，净删） |
| 1027 | engine/src/kernels/cuda/moe_sh9_q4.cuh | ② MOE_SH9（+66/-32） |
| 1172 | engine/src/kernels/cuda/qsa_select.cu | ③ QSA_INDEX_SHARE + SELECT_LONG + RDNA3 decode top-k split（+314/-11） |
| 1629 | engine/src/kernels/cuda/rdna_gr.cu | ④ rdna_gr V3（+260/-36） |
| 1980 | engine/src/kernels/cuda/rdna_mmvq.cu | rdna_kq_mmvq2 / rdna_q80_dpp_mmvq2 实现（DPP pair GEMV）（+376/-27） |
| 2478 | engine/src/kernels/cuda/shared_expert.cu | 共享专家核（配合 SH9）（+17） |
| 2513 | engine/src/kernels/cuda/verify_kernels.cu | ⑥ HIP_ROUTE_PLAN：`route_and_plan_256x8` Wave32 t1/m8 fused router+plan（+252/-10） |
| 2845 | engine/src/prefill/kernels.cu | prefill 核（+219/-45） |
| 3242 | engine/src/prefill/moe_fused_iq.cu | ② fused IQ MoE prefill（+234/-24） |
| 3682 | engine/src/prefill/moe_p1a.cu | ② MOE P1a 新文件（+413，全新） |
| 4125 | engine/src/prefill/moe_p1a.hpp | ② 对应头（+6） |
| 4140 | engine/src/prefill/prefill.cpp | ② prefill 调度接线（+21/-5） |
| 4192 | engine/src/program/generate.cpp | h11p_tq 成对量化修正（+90/-33） |

分类：**kernel .cu/.cuh = 13**（dflash2/iq/megakernel_gdn/moe_sh9_q4/qsa_select/rdna_gr/rdna_mmvq/shared_expert/verify_kernels + prefill 4 个）、**头文件 = 5**、**宿主/调度 .cpp = 4**（verify/generate/prefill）、**构建 = 2**（两个 cmake）。

---

## §3 逐项判可搬性（问题 2）

### ① wave32 permlanex16 修复 —— 判负（已被我们覆盖）

**它是什么**：LLVM 会把非收敛的 `permlanex16`/`update_dpp` 沉过条件 `if` 分支（EXEC 被掩、peer lane 读被腐蚀，gfx1100 上）。修法 = 全部换 `__shfl_xor_sync`（收敛）+ branchless select。代表站点：`rdna_gr.cu` 的 wsum（4×update_dpp(0xB1/0x4E/0x141/0x140)+permlanex16 → 5×shfl_xor 循环，1:1 指令数）、max8 同；`dflash2.cu` 的 `df2_xmov_i32`（patch L390 hunk）。bug 源 = ROCm 7.1.1 的 clang 20。

**与 §330 的关系**：**互补证据，不冲突**。
- 我们 §330（`halo_xor_lane_u32<16>` pin 探针，本机 ROCm 10.2 / clang 24.0.0git / amdhip64_7）：四格（含最坏 last-step 几何）全 max_rel=0 —— 我们的工具链没这个 bug，或已 pin。
- 他们撞的是 clang 20（ROCm 7.1.1），且他们的归约在 exec-masked block 内**可沉**；我们树内归约站点全在 first-step（halo_common.h:199/218/229、halo_ar_seq.h:138），结构上沉不进。
- 我们树内未 pin 的 permlanex16 点：halo_common.h:161 / r3d_common.h:112 / r3dh_common.h:161（§329 记录）—— 它们是 first-step 之外的残留点，clang 24 下无实证问题。

**判决：不值。** 搬 shfl_xor 替换 = 0 成本（指令数 1:1）但本机期望收益 0；它值得留档的价值是「同一 bug 的第三种解法」+ 万一将来换 ROCm 工具链时的现成 hedge。
**最小验证**：无需（§330 探针即验证）。

### ② MOE_SH9 fused prefill —— 判负（已被我们覆盖）

**它是什么**：`moe_sh9_q4.cuh` 的 `native_gu_fused_sh9_kernel` + `native_down_lds_sh9_kernel` 族 —— gate/up+SwiGLU+Q8_1 量化融合、down 走 LDS，0-ULP bitwise identical to shared_expert_multi。补丁四改：(a) 去 `!defined(__HIPCC__)` 守卫让 HIP 启用；(b) `sh9_fast_div` 替 `__fdividef`；(c) n_items==16 时半波（16-lane）down 路径 —— lane0-15 算 r0、lane16-31 算 r1，波利用率 100% vs 50%，4 步半波 shuffle，0-ULP 同；(d) `moe_sh9_type_ok` 扩 ty 16/17/18/21/22/23/29（IQ 族）。几何门 `n_embd==2048 && n_ff==512`（patch L913）。配套 prefill 侧 `moe_fused_iq.cu` / `moe_p1a.cu` / `prefill.cpp` / `generate.cpp`（h11p_tq）。README 口径：「补齐 40 层 IQ3/IQ2 MoE 的 MOE_SH9 与 fused prefill，**避免预填充退回 FP16**」，+40%。

**打我们哪个 op**：prefill 侧 moe = 我们的 `moe_gemm_q`（prefill 画像 24.6%，dump #3 §164 L8063-8105）。

**为什么判负**：他们的 +40% 是**修回归**——IQ3_XXS/IQ2 专家原本在 prefill 退回 FP16 慢路，SH9+fused 把 native Q4 路接回去。我们的 prefill MoE（r3dh_moe_gemm_iqr）**从来就在 GPU 原生路上**：gate/up+SwiGLU+down 已融一个发射（§177 L8996-9008：剩余可融 gather+scatter 仅 1.2%）、IQR trellis u4-mad 指令数下限（§49 L2414-2464 / §50 L2465-2509 / §176 L8905-8974 / §338 L20554-20577）、专家 827 GB/s 近 HBM 顶（§342 三）。我们真正掉 libavx 的是 w4a8/w4a4 行（r3d_rows.cpp:3598/:3678），但生产容器是 iqr，不在场。⇒ **没有 FP16 退回可救**。
**最小验证**：无需。若想复核 prefill 份额仍成立，跑一次 `RADIANCE_PROFILE_PREFILL`（tmp-prefill-kernel-report.md §5 已给命令，零重编）。
**留档教训**：半波 down（n_items==16 → 双 16-lane 半波、100% 波利用）是我们 moe down 侧没有的微观技巧 —— 我们 decode moe 是 8 波×16 列结构（r3dh_moe_gemv.hip，§329），无对应空转，不搬。

### ③ QSA_INDEX_SHARE —— 边缘，先探针再判（唯一的新轴）

**它是什么**：spec verify（n>1 行）时只给 anchor 行 0 算 QSA block scores + topk，再 `qsa_share_anchor_sel` 把选中 cell IDs 广播给 draft 行 1..n-1（保留 sink cells、追加每行因果新 cells `[n_kv0 .. n_kvq-1]`）。调度门（verify.cpp，patch L213）：`const int n_iq = (!batch_rec_ && !tree_rec_ && qsa_index_share_on() && n > 1) ? 1 : n;`。kernel `qsa_share_anchor_sel_kernel<<<nq-1, 256>>>`（patch L1585-1625）。同文件还带 SELECT_LONG（110K 双图分流，HIP 走 multi-CTA `qsa_block_topk_split`）和 RDNA3 decode top-k split（无 thread-block clusters 的卡上，1-6 query 的窗口原来只跑 1-6 个 CU —— 占用率修复）。

**和 mx1h+reduce 是不是同一东西**：**不是**。mx1h = 每波单头拆分（VGPR/占用率轴，§341 decode 赢家、landed 默认 OFF、M≤4 门、+0.25% 噪声）；INDEX_SHARE = **行削减轴**（verify 行数 n→1）。两个正交机制。

**和我们 qsa_score 3.8% 的关系**：我们 decode qsa_score 3.8%（≈0.62 ms/step @16.4 ms）、prefill qsa_score+qsa_select 4.07%（§170 L8532-8546，650 calls）。我们结构：`libhalo/halo_qsa_score_bf16.hip`（:5 "The top budget/ratio scores per query select the blocks attention reads"、:53 per-query selection、:488 "M = 8 and prefill keep the fused form"）+ qsa_select op + bkey_tail（libr3d/r3d_qsa_work_bkey_tail_bf16.hip）。

**为什么上限被削**：我们自己的探针（deploy/windows-launchers/probe/qsa_score_probe.hip:25-27）实测 —— decode M=4 nb=100355：mx 0.137 ms；**verify M=8 nb=100355：mx 0.100 ms**。M 翻倍时间反降 ⇒ qsa_score **不随行数线性**，成本由 block 读取主导（注释：ceiling ~0.9 ms/616MB，HBM-bound），行是搭 block 读取的便车。⇒ INDEX_SHARE 削行能省的只有「行专属计算 + select 行工作」，上限 ~1-2% 而非「8 行→1 行省 7/8」。另注意 §342 的「qsa score+select+tail 链 ≤1 ms 判负」是 **launch 融合轴**（已收口），INDEX_SHARE 是**行数轴**（未收口）—— 不重复，但共享同一个 ≤1 ms 的总盘子。

**判决：边缘。先跑零成本探针，探针说行扩展线性才 port。**
**最小验证**（两步）：
1. 零构建：`qsa_score_probe.hip` 加 M=1 档 vs M=8 档同 nb 对比（现有探针改一行 M）—— 若 M=1 ≈ M=8，行削减无收益，判负结案；若 M=1 显著小（线性区），进第 2 步。
2. port = 宿主 `n_iq` 门（verify 调度，~10 行）+ `qsa_share_anchor_sel` 移植（~60 行 kernel）+ 输出哈希重基线（det-check `E7E46DAD1DEA982B`，选择集变化 ⇒ 哈希必变）+ 接受率 A/B（选择集变 ⇒ draft 质量可能动）。

### ④ rdna_gr V3 —— 值得探（低 EV）

**rdna_gr 是什么 op**：他们的**融合门控残差/超连接核**（FusedGrArgs{R 残差流, bo_prev, inj_prev, w_norm, w_up, w_inject, mixed, q8_mixed, part, ss/eps→rsqrt, HC 流数, N=2048}）：`rdna_gr_down` 算 xs+平方和 partial，`rdna_gr_up` 算 lo=silu、`g = r*wn*rs*sigm(acc)`、`mixed = Σg/HC`、Q8_1 量化输出。即 verify 步里 HC（hyper-connection）流的 down/up 混合 —— **我们的对应物 = hc_write_read 线**（他们 env 里就叫 STRATA_HC_Q8）。

**它改了什么**（STRATA_GR_RDNA_V3 默认 3，patch L1963-1976）：
- bit0：down 单波化（RW=3：260→88 blks；PR>280 时 RW=4：324→88 blks）= 96-CU 波量子/块数调优；
- bit1：`rdna_gr_up_u32`（UC_U32=32、UB_U32=N/32=64 blks、TH_U32=512=16 waves×4 threads/row×128 rows、LDS 内联 Q8_1 量化、**零 q8_tail 原子/fence**）；
- 另 `rdna_gr_up_v2`（UC_V2=8→256 blks、8 threads/row 128B 合并读、LU_V2=LR/64 半 VGPR→2× occupancy）；q8_tail 加 BLOCKS_PER_32 参。
- README 口径「单波无原子锁归约去掉全局原子锁」；**无逐 kernel 分解数字（unconfirmed）**。

**我们有没有对应物**：有，且已走过融合史 —— `libr3d/r3dh_hc_read.hip`（hc_norm_kernel:39 / hc_decode_f8_kernel:71 / hc_inj_kernel:92 / hc_mix_kernel:111 / hc_gemm_kernel:195 / hcf_stats_kernel:360 / hcf_down_dec_kernel:402，grid 见 :304 `dim3 grid((N+bt-1)/bt, (M+bt-1)/bt), block(256)`、:413 sps 分块）；归约已是 **per-block arrive 原子**（r3dh_hc_read.hip:1219 `s_last = (atomicAdd(cnt + g, 1u) == (unsigned)(kWideSub - 1))`，1/block）。§310 融合线、§70（kHcWreadRows=16 @ arch/qwen4exp_fp8/qwen4exp_fp8.cpp:362-363，融合版为 decode 8 行调、prefill 2048 行差 0.09% 已回退）。

**可搬性**：他们的两个机制我们没有直接对应物 —— (a) 块数/波量子调优（96 CU 对齐），(b) up 侧内联量化消尾部原子。**未确认**：我们 hc kernel 的 grid 尾波浪费有多大（N/bt 取整、kWideSub 分块是否留尾）。份额：decode hc_write_read 12.3%≈2.0 ms/step；prefill hc_read 12.2%+hc_write 7.1%。若模式适用，估 10-25% ⇒ 0.2-0.5 ms/step ≈ 1-3%。**低 EV，但它是六件里唯一「机制我们真没有」的。**

**最小验证**：
1. 静态普查：r3dh_hc_read.hip 各核的 launch 几何 vs 96 CU（块数、尾波浪费率）—— 一次读 + 一次 profile 跑。
2. 若尾浪费 >10%：port「单波化 + 内联量化零原子」模式到 hcf_down/hc_mix 路；否则结案。

### ⑤ DF2_Q4_FAST —— 判负（N/A）

**它是什么**：(a) `df2_xmov_i32` 全换 shfl_xor + `df2_topk_step`/`step3` branchless select（=①家族，同 bug）；(b) `gemm4_rows_signed_kernel`：signed Q4_0 nibble `(u + 0x78787878u) ^ 0x80808080u` 把 0..15 映射 -8..+7 零进位，注释原文 "eliminates all 32 xsum DP4A ops/step and skips dead columns c >= NC (100% bit-exact)" —— xs[c] 列和改读预算好的 xd 缓冲，不再每步 dp4a 重算。HIP-only，variants 31/26/40/42 走 `df2_launch_q4_signed<W,R,U>`，默认开（STRATA_DF2_Q4_FAST=0 关）。

**我们的 draft 能不能接**：同为 DFlash2 家族（他们 pack = q4_0-selq4；我们 = RadixArk DFlash2 block-8，§304 dflash2 gug +3.9pp），**但量化不同**：我们的 draft GEMM 走 **i8 gated-fold 融合**（op_gug = decl_gated_fold_i8、w_gu[i].w8h，docs L15793-15799），i8 无 nibble 拆分 ⇒ **没有 xsum DP4A 可省**（我们的 xsum sudot4(0x7E7E7E7E) 在 r3dh_gemm_iqr.hip，是 IQR 权重路的无符号 nibble 修正，另一回事）。libr3d 无 dflash 专属 .hip（arch/common/rad_block_dflash2.h 宿主侧 + core/sched/draft.cpp）。要用这技巧得把 draft 重量化成 Q4_0 —— 动容器、动哈希，收益不明。
**判决：不值。** branchless/topk 部分被①覆盖。
**最小验证**：无需。

### ⑥ HIP_ROUTE_PLAN（附加）—— 已被我们覆盖

`route_and_plan_256x8` Wave32 t1/m8 fused router+plan（verify_kernels.cu，patch L2513 hunk；opt-out STRATA_HIP_ROUTE_PLAN=0），README「单步省 40 次 Kernel Launch」。我们已有：router_gemm_topk_scatter 已是 ONE-launch 融合核（docs L17604）；§342 二（L20673）候选清单里 "router ONE launch" 已落地。**判负（覆盖）**；唯一残留问题是我们有没有独立 plan launch 可折进 router —— unconfirmed，但 715-803 launch/步的普查里没给它留空间。

---

## §4 prefill 5000+ 的口径（问题 3）

| 项 | 他们（README） | 我们（docs-probe-results.md） |
|---|---|---|
| 卡 | RX 7900 XTX 24 GB（gfx1100，Windows HIP） | 同卡（RX 7900 XTX over USB4） |
| 模型量化 | GSQ-RCO **IQ3_XXS** | **IQ4R**（davetha 容器） |
| prefill 数 | 4,720~5,780.5 tok/s；冷 256K = **5,085.6**；「全档免退回」（MOE_SH9+fused 带来 ~+40%） | 冷 348,861 tok = 69,699 ms = **5,005 tok/s** 线性（§316，0.1998 ms/tok；§342 三 L20677） |
| prefill 批量 | `--prefill 10240` | chunk 2048，VRAM 锁死（arena 2.58 GiB > 余量 1.35 GiB，四次尝试全败，§171-174 L8559-8826） |
| 热路径 | （未单列） | 热 TTFT 0.42-0.54 s，prefix cache 全命中，与长度无关（§316 L19685-19757） |

**口径结论**：
1. **同卡同档**：5,085.6 vs 5,005 —— 他们在更小的量化上拿到和我们几乎一样的数。他们的 5000+ 不是「我们缺的 kernel」，而是 **IQ3_XXS 的 VRAM 余量解锁了 --prefill 10240**（我们 IQ4R 装不下 4096 arena，差 0.17 GiB）。
2. 他们的「+40% / 全档免退回」是**修自己的 FP16 退回回归**（IQ3/IQ2 专家 prefill 原走 FP16 慢路），不是抬高天花板 —— 我们的 iqr 没有这个回归。
3. 横比注意：他们 verify 单步 9.34-9.91 ms（32K-256K 五档）vs 我们 16.06-16.9 ms/step（320K-400K）—— 模型字节 ~0.6× + 上下文档不同，不可直接比（unconfirmed 分解）；方向一致（权重带宽主导）。他们合成解码 Short 337.1 / 4K 230.0 / 256K 178.8 tok/s vs 我们 8K 505-525 / 400K 225-260 —— 语料、接受率、draft 结构（都叫 DFlash2 但 pack 不同）全不同，只作「他们没爆表」的参考。

---

## §5 判负表（汇总）

| 件 | 判决 | 理由 | 出处 |
|---|---|---|---|
| ① permlanex16→shfl_xor | 不值 | 我们 clang 24 + first-step 结构，bug 不在场；pin 探针四格全 0 | patch dflash2.cu/rdna_gr.cu hunk；§330 探针；halo_common.h:161/199/218/229、halo_ar_seq.h:138 |
| ② MOE_SH9 fused prefill | 不值 | 修他们的 FP16 退回；我们 iqr prefill 已单 launch 融合、指令数下限、无退回 | patch L1027/L3242/L3682；§177 L8996-9008；§49/§50/§176/§338；r3d_rows.cpp:3598/:3678 |
| ③ QSA_INDEX_SHARE | 边缘（探针先行） | 新轴（行削减）但 qsa_score 非 M 线性（M=4 0.137 vs M=8 0.100 ms），上限 ~1-2% | patch L213/L1585-1625；qsa_score_probe.hip:25-27；halo_qsa_score_bf16.hip:5/:53/:488；§341 |
| ④ rdna_gr V3 | 值得探（低 EV） | 波量子 + 零原子内联量化我们无对应物；hc 12.3%≈2.0 ms/step；尾浪费未确认 | patch L1629-1976；r3dh_hc_read.hip:39/71/92/111/195/304/360/402/413/1219；§310、§70（qwen4exp_fp8.cpp:362-363） |
| ⑤ DF2_Q4_FAST | 不值（N/A） | 我们 draft 是 i8 gug，无 nibble xsum 可省 | patch L390；docs L15793-15799；§304；r3dh_gemm_iqr.hip |
| ⑥ HIP_ROUTE_PLAN | 已被覆盖 | router_gemm_topk_scatter 已 ONE-launch | patch L2513；docs L17604；§342 二 L20673 |

---

## §6 附加发现（顺手记录，不另开任务）

1. **DPP pair GEMV**（native_mmvq.hpp L65-82 + rdna_mmvq.cu L1980）：两个 mm() 共享 x_q8_1 融成单 launch（QSA_FUSE_KV / GDN_FUSE_QKVZ 用）。我们 launch 融合族已采完（§342 二：715-803 launch/步、GPU 侧每-launch 池 25% graph 碰不到）—— 同类机制，已覆盖。
2. **SELECT_LONG / RDNA3 decode top-k split**（qsa_select.cu L1172 hunk）：110K 双图分流 + 无 cluster 卡的 multi-CTA topk split（修 1-6 query 只跑 1-6 CU 的占用率）。我们 qsa 的占用率问题已走 mx1h/multi-CTA 线（§340/§341）—— 同族，已覆盖（unconfirmed 细节对照）。
3. **卡识别补丁**（rdna23_opt.hpp L48-64）：gfx1100 + 48/96 MP + 22-26 GiB + pci 0x744c ⇒ Rx7900Xt。纯他们引擎的卡匹配，我们无对应需求。
4. **config-q084**：`--max-context 327680 --expert-cache 10240 --vram-reserve-mib 448 --ple-io ram --prefill 10240 --spec 7 --draft-cap 7 --kv int8 --resident-experts` + rope yarn 1.25。其中 `--prefill 10240` 和 `--expert-cache 10240` 都吃 IQ3_XXS 的 VRAM 余量 —— 换 IQ4R 不可复现（§171-174）。

## §7 unconfirmed 清单

- rdna_gr 逐 kernel 收益分解（README 只有总数 9.34-9.91 ms）。
- 我们 hc kernel 的 grid 尾波浪费率（④ 的判决依赖它，需普查）。
- qsa_score 的 3.8% 里 score/select/tail 各占多少（③ 的上限估算依赖探针第 1 步）。
- 他们 verify 9.34-9.91 ms 与我们 16.06-16.9 ms 的分解对照（模型/上下文/接受率三变量混杂）。
- 补丁对 Strata 主线 1,760 个新提交的相对位置（基线 12-07，主线现 HEAD 未扫）。