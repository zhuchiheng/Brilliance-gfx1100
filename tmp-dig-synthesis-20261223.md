# 三仓深挖 + 四报告归口总表（2026-12-23）

用户令（m34939「最值钱的三个我都想挖一下」）：rdna3-fusions / Strata-Patch / Loom 三个最值钱仓库各挖一个子代理，
连同今天已收的 launch-fusion / moe-gemm-q / redstrata / amd-sweep 四份，归口成一张「下一步值钱排序」总表。

七份源报告（均 tmp-*.md，UTF-8 无 BOM / LF）：
- tmp-launch-fusion-report.md（已 commit）
- tmp-moe-gemm-q-report.md（已 commit）
- tmp-prefill-kernel-report.md（已 commit）
- tmp-redstrata-report.md（untracked）
- tmp-amd-qwen4-sweep-20261223.md（untracked）
- tmp-dig-rdna3-fusions-report.md（untracked，44.4 KB）
- tmp-dig-strata-patch-report.md（untracked，23.2 KB）
- tmp-dig-loom-report.md（untracked，18.2 KB）

---

## 0. 两个头条论断已亲手 spot-check 为真

1. **四个 slice DLL 真在生产 home**：`build-win\hip\radiance_home\kernels\` 下有
   librhc.dll(2.6MB,14:27) / libr3dmoe.dll(649KB,14:27) / libr3dx.dll(367KB,15:20) /
   libr3ahead.dll(420KB,14:27) / libref.dll(3.1MB,17:01) / libr3d.dll(56.6MB,16:53)。
   start-radiance-qwen4.bat:121 `RAD_HOME=...\radiance_home`，:202 检 `%RAD_HOME%\kernels\libr3d.dll`。
   ⇒ 生产 20:43 服务确实装载了这五件。
2. **fragW2 确为 pre-fix**：libr3d\r3dh_gemm_w2a8_nt.hip:61-73，`r4[1]=(w1>>s)&M`、`r4[2]=(w0>>(s+2))&M`
   ——正是 rdna3-fusions 修版要交换中间两条的那两行。我们 kbench 417/417 + 哈希门禁在 pre-fix 下过
   = rel_l2 容忍了 latent wrong-product。

---

## 1. rdna3-fusions（nerdrx）——最值钱也最意外：大部分**已在我们生产里**

- **「116 fusions」是目录 set-diff 不是 116 行移植**：rad-schemas libr4d.so(178 op families) −
  libr3d.so(69) = 116 个 RDNA4-only 家族。真移植 = 4 slice：librhc 9 行 / libr3dmoe 4 行 /
  libr3dx 1 真+4 stub / libr3ahead 1 行。
- **四 slice DLL 已在生产 home 且被装载**，但几乎全被 shadow 或 dormant：装载序 = config hierarchy
  否则字母序，libr3d 先于四 slice → 它声明的 op 全被锁；slice 只拿新 op 名。
- **对号入座（§266 前六 op）**：
  - **gemm_nt_q 21.3% → gemm_nt_q_multi = 最亮发现**。他们 park 了这行（IQ8R boot collision）；
    **我们 libr3d 的 gemm_i8a8_multi_m16 原生 + 可链**（r3d_rows.cpp:5889 rad_kernel_chain），
    dflash2 block 点名它（rad_block_dflash2.h:736/753/811）→ **大概率已原生在烧**。
    0 成本验证 = /graph census。
  - **hc 12.3% → librhc：0.5-1 ms 预期对不上我们**。librhc 对 hc_read/hc_write/hc_write_read
    **一个行都没有**（那些走 libr3d 行）；它 9 行只服务 mhc_*/ihc_*/token-gate，全 dormant；
    且我们 libr3d 原生已有 mhc 行（r3d_rows.cpp:5559-5586）→ 行 1-2 被 shadow。
    我们 hc 已更融合（~30 call × 68µs ≈ 2.0 ms/step，write 折进 normdec）。
  - **moe_gemm_q 24.0% → inv 对：decode 不值**。他们接线实测 decode 净 ≈0（gather prepass 消掉
    routing path 增益）；该赢在 prefill（未测）。我们侧没接线（Wire::inv 未分配）。结构不动判决不变。
  - **logits_gemm 5.4% → libr3ahead GEMV：边际**。GEMV 赢 M≤2、输 M≥3；我们 logits = verify batch
    M≈4-8 → 输区。
  - gdn_conv_recur 7.1% / qsa_score 3.8%：无可搬。
- **装载机制**：fatbin = gfx1100 实编（-DRAD_GPU_TARGETS=gfx1100 必须显式给）；他们 .so 是 Linux ELF，
  我们吃 Windows .dll；loader 链 core/engine.h:6-8 → startup.cpp:332 → loader.cpp:1203 →
  plugin_abi_check.h:26/67（rad_plugin_abi_version=50）。不重编 libr3d。
- **kbench 2088/2088 口径** = 4-slice hierarchy × 2 fixtures（kernels.rkb 724 + kernels_moe.rkb 621）
  × 2088 行，与我们的 417/417（单 DLL op 门禁+哈希+速度）口径不同；两边都只证 correctness 不证 speed。
- **如果只动一个 = fragW2 fix**（2 行 + 重编 libr3d + 三步验证 ~30 min）。预期 tok/s ≈ 0
  （correctness 修复）；风险 = 修后输出微变，哈希门禁可能需重录。
  **次选（0 成本）= /graph census 验 gemm_nt_q_multi issuance**——若已活 = 我们 fork 已白拿一个 high-ranked fusion。

## 2. Strata-Patch（kiiiyooo666）——平行世界的同类工作，六件里五件已覆盖/N/A

- 身份：个人补丁箱（单提交 2d10417，2026-12-12），基线 = Niko1221/Strata 主线 @ 7f7dda380
  （2026-12-07）⇒ **Strata 主线补丁，不是 Strata-rdna3 fork**。对象 = Qwen4-35B-A3B **IQ3_XXS**
  （≠ 我们 IQ4R）+ DFlash2 q4_0-selq4 draft，「Q-084」冠军配置。
- 六件判决：① permlanex16→shfl_xor **不值**（他们撞 clang 20 sink bug，我们 clang 24 不在场，§330 探针四格全 0）；
  ② MOE_SH9 fused prefill **不值**（修他们 IQ3_XXS 退回 FP16 的回归，我们 iqr prefill 早单 launch 融合）；
  ③ QSA_INDEX_SHARE **边缘探针先行**（非 mx1h 同物，是行削减轴；我们探针实测 qsa_score 非 M 线性 ⇒ 上限 ~1-2%；
  最小验证 = 现有探针加 M=1 档，零构建）；④ rdna_gr **值得探低 EV**（唯一「机制我们真没有」的件：融合门控残差/HC 核，
  对应我们 hc_write_read 12.3%≈2.0 ms/step；V3 有波量子调优 260→88 blks + 零原子内联量化；我们 hc 是 per-block
  原子无波量子调优；最小验证 = 普查我们 hc grid 尾波浪费 >10% 才 port）；⑤ DF2_Q4_FAST **N/A**（他们 pack Q4_0，
  我们 draft i8 gug）；⑥ HIP_ROUTE_PLAN **已覆盖**（router 已 ONE-launch）。
- **prefill 5000+ 拆穿**：他们冷 256K = 5085.6（IQ3_XXS + --prefill 10240）vs 我们冷 341K = 5005
  （IQ4R + chunk 2048）——同卡同档。他们优势只是 IQ3_XXS 的 VRAM 余量解锁大 prefill chunk
  （我们 IQ4R arena 差 0.17 GiB 够不着）。「+40%」是修自己回归不是抬天花板。**5000+ 不意味着我们缺东西。**

## 3. Loom（wiersbitzki / ROCm hrx-system）——架构参照物，不是零件供应商

- 身份：tech preview（pip hrx-loom 0.3.0，loom-serve），自研 MLIR 风格 .loom IR，非 llama.cpp 系。
  wiersbitzki 仓库 = 打包 bundle（MIT/Python，无权重）。**MTP = Qwen4 自带 MTP 头（layers[40]），不是 DFlash2**
  ——DFlash2 在 Loom 0.3.0「builds but produces nonsense」（反证我们集成是真的）。
- **口径拆穿**：236/263 = 短 prompt（≤2k，6 prompts×4 seeds 中位，≤800 tok，单会话，MTP depth 3）。
  700K 只是容量不是测速上下文（234k→163、502k→116、737k→98）。**同口径我们全面领先**：
  短上下文 432-443 vs 236-277；400K 225.3 vs ~116-163。栈不通（Linux-only vs 我们 Windows）。
- KV 账：Q4_0 288B/plane（vs f16 1024）+ QSA 键 8-bit E4M3 型 164B/pos → ~7.4 KB/tok，700K ≈5.2 GB。
  我们对应物 = i4r（Hadamard 旋转 4-bit nibbles，abi/rad_builder.h:83，菜单已有）。
- MTP 机制：**无独立 draft 队列**——投机 span 与 prefill/decode 共用一次 packed traversal
  （control.loom:3794-4200，flag bit4 =「verify 不发布 recurrent state」）。depth 1/2/3 = 218/238/268 @2k
  ⇒ 粗推等效接受率 ~40-56%（unconfirmed）。**kv_only 早退 Loom 没有**（RedStrata 的 −90% MTP prefill 仍独有）。
- 零件清单 8 件：值 = #1 单 traversal 投机（Strata 独立队列之外第三条路，flag 化即可，但**先查我们是否真有
  队列互等**——400K 步耗极差 0.52 ms 说明可能没有）；值 = #5 n-gram 表驻 RAM + GPU cache（§260 同款腾法）；
  半值 = #3 i4r 实测；不值 = #2 occupancy 门控 / #4 depth 3（我们 6.5/7 更深）/ #6 事件驱动；情报 = #7。

---

## 4. 归口总表：下一步值钱排序

七份报告收敛到同一结论：**我们 kernel 层 headroom 基本采完，引擎在地板上（16 ms/step，moe/gemm/hc
前三项都接近各自极限）。剩下的钱只有三处：接受率、几个零成本探针、一个 correctness 修复。**

### Tier 0 — 零/极低成本探针（先做，合计 ~1 hr，不动引擎结构）
| # | 动作 | 出处 | 判据 |
|---|---|---|---|
| 1 | **/graph census 验 gemm_nt_q_multi issuance** | rdna3-fusions | 若已活 = fork 已白拿 high-ranked fusion（gemm_nt_q 21.3%）；0 成本 |
| 2 | **QSA_INDEX_SHARE M=1 档探针** | strata-patch ③ | 现有探针加 M=1（零构建）；线性才 port，否则上限 ~1-2% 判负 |
| 3 | **hc grid 尾波浪费普查** | strata-patch ④ | >10% 才 port rdna_gr（hc 12.3%≈2.0 ms/step）；否则判负 |

### Tier 1 — 便宜 correctness 修复（~30 min）
| # | 动作 | 出处 | 预期 |
|---|---|---|---|
| 4 | **fragW2 fix**（r3dh_gemm_w2a8_nt.hip:61-73 交换中间两条 + 重编 libr3d + 三步验证） | rdna3-fusions | tok/s ≈ 0（correctness）；风险 = 哈希门禁重录 |

### Tier 2 — 唯一真杠杆
| # | 动作 | 出处 | 说明 |
|---|---|---|---|
| 5 | **C8 --draft-depth-load / 接受率** | §260 + 旧账 | drafter 深度已打满 6.5/7；tok/s = 接受率 × (1/ms/step)，ms/step 恒 16 ⇒ 再往上只有接受率 |

### Tier 3 — 机制参照（需先决条件核查，可能不动）
| # | 动作 | 出处 | 先决条件 |
|---|---|---|---|
| 6 | Loom 单 traversal 投机 | loom #1 | 先查我们是否真有队列互等（400K 步耗极差 0.52 ms ⇒ 可能没有） |
| 7 | rdna_gr hc port | strata-patch ④ | 仅当 Tier-0 #3 普查 >10% |

### 已闭/不动（判负表）
- moe_gemm_q 结构（u4 延迟地板，moe-gemm-q 报告）；launch 融合族（headroom 采完）；RedStrata 整体（捡零件）；
  strata-patch ①②⑤⑥（已覆盖/N/A）；rdna3-fusions librhc/libr3dmoe/libr3ahead（dormant/shadowed/输区）；
  gdn_conv_recur / qsa_score（无可搬）；prefill 5000+（同卡同档，不缺）。

---

## 5. 元结论

四个「最值钱」仓库 + 四份判决，没有一个是「我们缺一个大 kernel」——
**全部指向同一处：引擎已贴地板，剩余价值 = 接受率（C8）+ 三个零成本探针 + 一个 correctness 修复。**
rdna3-fusions 的意外教训：它看着像「116 个待补 fusion」，实际大部分已在我们生产里（slice DLL 已装载）
或被 libr3d shadow；真正的新东西只有 fragW2 那 2 行 correctness，和 gemm_nt_q_multi 这个
「可能已白拿」的 21.3% op（待 /graph census 确认）。

---

## 6. Tier-0 三探针执行结果（2026-12-23 实跑定案）

用户令「逐个执行」。三个零成本探针全跑完，**全部判负/已覆盖 ⇒ kernel 层无免费午餐，元结论坐实**。

### ① /graph census gemm_nt_q_multi —— 已原生在烧，无免费午餐
- /graph（10.2 MB）里 `gemm_nt_q_multi` 真实节点 24 个（index 1427/1457…），
  `geometry K=2048 group=128 dtype=i8a8h N0=256/2048`，band `M≤16` → device kernel
  **`gemm_i8a8_multi_m16` @ libr3d priority 50**，computes 字段 =「up to five
  gemm_nt_q_i8a8_halo_m16 K-parallel tiles in one launch」。
- 即 **dflash2 draft 的 gemm 早已融合在烧**（container 事故「gemm_nt_q i8a8h M=2048」为证）。
  plugin 装载序证实 shadow：libr3d(order 3) 先于 libr3dmoe/libr3dx/librhc(4/5/6)。
- ⇒ rdna3-fusions「最亮发现」= 我们 fork 已白拿。**判负（已有）。**

### ② QSA_INDEX_SHARE M=1 探针 —— 判负（key-read-bound，行削减省不下）
- qsa_score_probe.hip Shape 数组加 M=1/M=2 重编（探针与引擎共驻，不停引擎），实跑：
  - mx：M=1 0.198ms / M=2 0.111 / M=4 0.074 / M=8 0.067（引擎共驻有噪声）
  - mx1h：M=1 0.138 / M=2 0.083 / M=4 0.068 / M=8 0.071
- **qsa_score 成本由 key-stream 读主导（ceiling 616 MB，M 无关）**，M 只影响 query 行计算
  ⇒ QSA_INDEX_SHARE「少打几行」省不下 key 读 ⇒ 上限 ~1-2%。**判负。**
- 附带钉死 §341 落地规则：mx1h 赢 M≤2（1.3-1.4×）、M=4 平、M=8 输 ⇒「mx1h 仅 M≤4」正确。

### ③ hc grid 尾波普查 —— 判负（无 >10% 尾波）
- /graph hc_write_read 真几何：`n=2048 hc=4 lowrank=256 ... ranged M 1..16 issued=true`。
- hcf_write_kernel grid = `dim3(rows=M, ceil(n/256)=8)` ⇒ block 数 = M×8：
  - decode M=1→8 blocks / M=4→32 / M=8→64 / M=16→128（96 CU）
  - **M≤12 全在 96 CU 以下 = 欠订阅（不是尾波）**；decode 单 token 工作量本就小、latency-bound。
  - prefill M=2048→16384 blocks = 170×96+64，尾波 64/96 ≈ 0.2% 浪费。
- ⇒ rdna_gr 的波量子（260→88 blks，96CU 对齐）治的是「grid 过大留尾波」，**我们 hc 没这形状**
  （decode 欠订阅、prefill 尾波 0.2%）。**判负。** hc 12.3% 已融合、非 grid 受限。

### Tier-0 总裁决
三探针全判负/已覆盖 ⇒ **「kernel 层还欠不欠」定案：不欠。** 剩余价值只剩
**C8 接受率（唯一真杠杆）** + **fragW2（correctness，tok/s≈0）**。Tier 2/3 无需再探。