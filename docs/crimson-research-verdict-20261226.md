# Crimson 研究可用性判定 — lcz topic 4036 → Brilliance v2.12.0（2026-12-26）

> 任务（m02082）：用户给两个 lcz.me URL（topic/4036/1 + user/胡世杨/posts），令「看看 lcz 上这位网友对 crimson 的研究能否用到我们引擎，先深入调查」。
> 本文 = 调查归口。证据锚点全在文末附录；topic 4036 全文缓存于 `E:\software\lcz-cache\topics\4036-1224.txt`（258 行，含评论区）。

## §0 一句话结论

lcz 对 Crimson 的研究（topic 4036「把 Crimson 的单流速度移植进 Radiance」）的**五个借鉴点里，四条我们引擎已经做过、证伪过、或处于不同体制**；唯一真正开放的是借鉴点 5（hc 数据流 / B v2 式 K 分片权重复用），但我们的 hc 融合（`hc_write_read`）已投产，且手上已有比 lcz B v2 **更近的同构物**（Clifford `rdna_gr_fused2h<4>`、Strata `STRATA_GR_LOADS`）。

净判定：**低-中价值**。主要动作是「核实 + 便宜 A/B」，不是一场新 kernel 大会战。lcz 最硬的牌（IQR 解码指令数 309 条）我们不但数过同一个数（327/352 条），还多做了他们没做的屋顶判定——结论恰恰是「指令不是墙」。

## §1 lcz 研究全貌（topic 4036，胡世杨，2026-12-20）

**项目目标**：不是把生产切到 Crimson，而是把 Crimson 在单流逐 token 生成上的实现、指令和数据流做法移植进 Radiance 2.9.0，同时保留 Radiance 的上下文、并发能力和 IQR 权重。Crimson 只作速度参照。

**同卡基线**（RX 7900 XTX，单流逐 token，不含 prefill）：

| 上下文 | Radiance 2.9.0 | Crimson 0.2.0（UD-IQ4_XS） |
|---|---|---|
| 4K | 204 tok/s | 291 tok/s |
| 16K | 175 | 306 |
| 250K | 169.5 | 252.5 |

Crimson 的短板：上下文/并发不够（只能 262144 ctx / 2 并发，达不到 Radiance 生产的 327680 / 5）。

**1.45x 归因**（lcz 的排除法）：
- 不是 MTP 草稿接受率——只解释每轮产出 token 数的 1.29x（65K）/ 1.42x（250K）；而 Radiance 的 target **每 verify row 稳定慢约 1.45x**。
- 两边平均 verify row 3.2–3.6，单专家权重字节接近（Radiance ~1.72 MB vs Crimson ~1.704 MB，都是 4 位量级）。
- 差距在 target 每行的计算方式。CPU 侧提交仅 ~1.3%，不是主因。
- Crimson 的 IQ4_XS 解码单元 = 16 权重、4 次查表、每次 4 个点积；gate/up 投影每行 ~165 条指令（40 条点积）；`v_perm_b32`+XOR 预计算把查表从 7 条 VALU 降到 4 条。

**硬证据（lcz 称为「一直没有绕过去的那个数」）**：IQR MoE 单行点积环 = **309 条向量指令 / 每 128 个 K 元素 / 每执行通道**，其中 65 `v_dot4` + 72 `v_and_b32` + 64 `v_mad_u32_u24`（哈希/掩码/点积三类主体 ~65%）；两行一组 400 条；三行以上用 WMMA 块仍 400 向量 + 8 WMMA。

**Radiance 65K decode busy union**（有重叠，不能相加）：hc 27.8% / routed MoE 26.0% / 稠密 IQR 16.4% / 其他 int8-bf16 matmul 22.4% / 注意力 20.9% / 路由器 15.2% / GDN 10.9%。无单 kernel 解释 1.45x。

**五个借鉴点**（lcz 原话压缩）：
1. **缩短解码指令**——用汇编/向量寄存器/共享内存静态统计去改 IQR 码本解码，而不是只调数据块大小。
2. **整窗复用**——验证窗口内同一专家只读一次、只解码一次（Crimson 每层不同专家数 12.7/17.0/20.6 @ 2/3/4 token 列）；Radiance 按行排序 16 行一块，专家跨边界被拆开、权重重复解码。
3. **逐阶段专用 kernel**——每阶段自己的 kernel + 逐阶段消融定优先级（Crimson 消融：routed MoE 20–25% / GDN 18% / 注意力 17% / hc 9–14%；Radiance hc 27.8% 所以 hc 值得先打）。
4. **数据布局 + 离线预计算**——不改权重值（他们的头尾重排属此类，但没碰到指令数）。
5. **Crimson 的 hc 数据流**——hc 分前后半段：前半段把 down 投影归约维（K）切 16 段、RMS 缩放移到点积之后、最后完成的一段做归约；后半段预取 up 权重做 up/mix/残差写回。B v2 直接采用。

**不可照搬**：Crimson 的上下文/并发限制、MTP 策略、IQ4_XS 格式本身（IQR 是生产约束）。

**lcz 的方向映射表**：局部 hc→点3；B v1→3（目标 5 但缺点2与K分片）；C v1 头尾重排→4；C v2 K旋转/8位预打包→4+1；**B v2→5+2+3**；**C3（IQR 指令重写/整窗复用）→1+2+3+4**。

## §2 五个借鉴点 × 我们引擎逐条映射

| 借鉴点 | lcz 状态 | 我们引擎现状（带锚点） | 判定 |
|---|---|---|---|
| **1 缩短解码指令** | C3 step1，**未测** | §337-Q1 普查已做：NR=1 dot 环 **327/352 条/unit**（obj107.elf，65 v_dot4+72 v_and_b32+64 v_mad_u32_u24+40 v_bfe+16 fma），与他们的 309 几乎同一画像；**且我们多做了屋顶判定**（Q2）⇒ 结论更强 | **已替他们做完普查+屋顶判定；指令重写对我们低收益**（§3 调和） |
| **2 整窗复用** | C3 step2，**未测** | 我们 verify M=1–3（DFlash2），重解码因子天然 ≈1；§337-Q5 µs/tok 随 M 单调降 27.3→15.8 = M 摊销已在工作；§342 五 draft_ceiling 实测 2–3，接受率受限非块受限 | **对我们弱**：16 行分块切专家是他们 M~16 才有的问题；只有 verify 块变大才值得做 |
| **3 逐阶段消融** | 已做（消融表） | §266 profile 就是逐 kernel 消融：moe_gemm_q 24.0% / gemm_nt_q 21.3% / hc_write_read 12.3% / gdn 7.1% / logits 5.4% / qsa 3.8%（:14771/:14963）。我们 hc 已被 §310 `hc_write_read` 打到 12.3%（他们 27.8% 是 2.9.0 未融合态） | **方法论已 ours**；「hc 值得先打」是他们 2.9.0 时代结论，我们 2.12.0 已做 |
| **4 布局/预计算** | C v1/C v2 已做 = **~0（负）** | §337-Q4 位宽扫描同结论：u2/u3 不减指令不减时间（M=1 实测 u3≈u4≈u5 平），u 档 = 容量杠杆非速度杠杆（:20664） | **双方互证 = 已证伪，跳过** |
| **5 hc 数据流 / B v2** | B v2 = **+4.6~11.7%（已证）** | **最强重叠，但融合状态不同**：我们 `hc_write_read` 已投产（54.6 call/step，几何 n=2048 hc=4 lowrank=256 M 1..16，:20759），e4m3 路径（§184 :9444-9547）；§310/§184/:1822 已做多轮 hc 融合实验。且我们有比 B v2 **更近的同构物**：Clifford `rdna_gr_fused2h<4>`（:22115，2.14→1.29 ms −40%，「hc_write_read 12.3% 直接同构」）、Strata `STRATA_GR_LOADS=1` HC 并排 load（:19162，+0.9-1.7%，低难度，标 measure） | **可借但需核实**：B v2 的 K 分片权重复用机制在我们 shipped kernel 里无对应物（见 §6）；更近的同构物在 Clifford/Strata |

## §3 核心分歧调和：「指令受限」vs「延迟/gather 受限」

这是整个判定的关键张力，必须钉死：

- **lcz**：「gfx1100 上 IQR 是指令受限」（topic 4036 原文，B v1 段）。其证据 = B v1 失败：前半段每 token 行一个 block、每行重读重解码 down 权重，3/4 行重解码 ~4x、6 行 ~6x，「每一行重新付出的解码成本把收益吃掉了」。
- **我们 §337-Q2**（docs-probe-results.md:20663）：实测 ~52G instr/s = **发射屋顶 12%**；字节 118-309 GB/s = 峰值 13-35% ⇒ **延迟/gather 受限**（与 §287「mad dot 不是指令墙」互证）。「24% 占比里只剩 C6 式 M-band 调参（个位数%），没有 8-13% 结构杠杆」。

**调和（两者其实相容）**：lcz 的证据本质是**「重解码因子」而非「每单元指令数」**。B v1 失败 = 把解码付 4–6x（总工作↑，延迟受限的核也慢）；B v2 成功 = 用 K 分片把重解码降到 1x（总工作↓）。在 12% 发射屋顶下：
- **减每单元指令数**（C3 step1）→ 收益小（发射屋顶有大量余量，我们 Q2 已实测）。
- **减重解码因子**（B v2 / 点2）→ 收益大（减总工作）。

⇒ lcz 的 C3 把两步混在一起；我们的数据说 **step2（复用）才是同类杠杆，step1（重写）不是**。而我们 M≤3 的重解码因子天然 ≈1（一个 verify 窗口里同一专家至多出现在 ≤3 行，至多一次边界穿越），所以 **step2 对我们同样弱**。这条调和把 lcz 最硬的牌（309 条指令）对我们降级为「已数过、已判屋顶、低收益」。

## §4 体制差异（regime）——为什么不能直接搬数字

- **lcz 生产** = Radiance 2.9.0、327K ctx、**5 并发**、spec depth 5。其 floor-3 自评（:246）：「主要是 dflash2，但是 dflash2 不支持并发，且只对重复性高的场景有效，日常使用这种场景并不多，并且**多流的并发收益远高于 dflash2 带来的收益**。」
- **我们生产** = Brilliance v2.12.0、400K ctx、**max_num_seqs=1（单流）**、DFlash2 depth 7。我们正是「单流 + dflash2」体制——dflash2 对我们**是**杠杆。
- 我们单流速度已在 Crimson 带内或之上：400K = 225-260 tok/s（vs Crimson 250K 252.5）；8K 编号档 = 505-525（vs Crimson 4K 291；语料不同，编号档接受率高，比较粗）。
- **他们的「改造前」就是我们的过去**：§310 `hc_write_read`、§372/§373、2.12.0 升级都已做。B v2 的 +4.6~11.7% 是在 2.9.0 未融合 hc 上测的；我们 hc 已融合（12.3% vs 他们 27.8%），增量必然更小。

## §5 我们已经领先/已吸收的部分（逐点展开）

- **点 1**：§337-Q1（:20662）——「NR=1 dot 环 327/352 条指令/unit；§49 的『208 条』指核心语义（64 state+64 umul24+64 dot4+16 fma）仍成立，×1.6 是窗口抽取/激活/流水机器；解码占 ~60%；tile 路 450 条同样付满解码税」。内核自 §337 0451bd6 后未变。⇒ 我们与 lcz 数的是同一个 kernel 家族、同一指令画像。
- **点 2**：§337-Q5（:20665）——「38 层 × 115.4 µs（S1+S2@M=4）= 4.39 ms ≈ 24% ✓；µs/tok 随 M 单调降 27.3→23.1→17.9→15.8——moe 的均摊杠杆在接受率不在 kernel」。
- **点 3**：§266 画像（:14771/:14963/:15892）——「decode 前三项 moe_gemm_q 24.0% / gemm_nt_q 21.3% / hc_write_read 12.3%，前三项占 57.6% 且都不随上下文增长」。
- **点 4**：§337-Q4（:20664）+ Q2（:20663）——布局/位宽/指令三面都判过。
- **点 5 / hc 融合史**（我们比 lcz 走得更远的地方）：
  - §184（:9444-9547）：`hc_write_read_bf16` 无收益（我们模型走 e4m3 路径）；`hc_write_read_e4m3` 本地早已存在但从未生效（A/B 证明开关无差别）；留下未解问题「为什么约束满足却不被选中」。
  - §310 / :1822-1835：hc_write_read 扩大行数实验——「融合只合并了 launch」，总时间反多 1.9%。
  - :17257：「hc persistent mix **已在生产**：hc_write_read 54.6 call/step，3.1%。残差 25 hc_write/step 是链头（8 条链无 prev write 可折）⇒ 结构性不可再折」。
  - :20484（§335 审计 C）：AGENTS.md 8K 基线表「hc_write_read … 2 个 launch」过时。
- **launch 融合族整体**（§342 二，:20669-20673）：每步全提交 715-803 launch（~166-217/token，对照 llama.cpp W7900 ~1600/token）；host 提交地板 1.30 µs×802≈1.0 ms=6%；rank 2.08-2.27 ms=12.7%；**GPU 侧每-launch 固定池 3.9-4.2 ms=25%（graph 碰不到）**；候选全落地或判负（bkey_tail +0.5% 噪声、hc_write_read §310、router ONE launch、dflash2 gug §304 +3.9pp、C4 1.36%、C11 上界 4.13%、prefill 0.09%）；qsa score+select+tail 链判负归档。
- **我们自己的总结**（:21475）：「我们已把能拉的都拉了：kernel 闭死（§338）、QSA 边际（§324 mx1h+reduce +0.8~1.1%）、graph 鸡肋（§353）、bkey_tail/hc_write_read 已融。**唯一剩下杠杆 = 接受率**，而 drafter 已饱和（深度 6.5/7 打满）。」

## §6 rdna3-fusions dormant 行的核实（重要 caveat）

`E:\software\rdna3-fusions\`（github.com/nerdrx/rdna3-fusions，main ahead 1）已上线 **3 插件 14 行融合 kernel**（2026-12-14 shipped，kbench 2088/2088 pass 0 diverged），但**全部 dormant——引擎 graph 没点名融合 op，今天仍发 unfused singles（~243 hc-path + ~730 MoE-path launches/step）**。激活 = graph/binding 改动，无需重建。

- **librhc.so（9 真）**：`mhc_collapse_rmsnorm`（2→1）、`mhc_post_collapse_rmsnorm`（3→1，rank #1）、`rmsnorm_ihc_junction`（5→1）、`ihc_pre/post`、`gate_mul`、token-gate stretch×3、2 个 mHC replaces 钩子。
- **libr3dmoe.so（4 真）**：`moe_scatter_inv_i32` + `moe_gather_inv_bf16`（倒排索引对 + shared-expert gate 折叠）、`gemm_nt_q_multi`（≤5 int8 线性一 launch）、`gemm_nt_multi`（≤3 bf16）。

**两个 caveat（激活前必须核实）**：

1. **mHC 族归属疑问**（:20382，§335 审计）：「mHC 是 DS41 的 multi-hyper-connection，我们的 hc_read/hc_write/hc_write_read 是另一族 op」——`hch_rows.cpp` 的 mHC 对来自 `r4d_ds41_elem.inc`（DS41 家族），而 qwen4 走 `hc_read_e4m3`/`hc_write_read_e4m3` 族（RESEARCH_fusions.md:18、§266 画像）。**mHC 行可能根本不被 qwen4 发出**；若 graph 不点名 `mhc_*`，激活无效果。
2. **融合粒度不同**：我们的 `mhc_*` 是 **bf16 norm/residual 侧**融合（per-token-row workgroup，win = launch 2→1/3→1 + 中间量留在寄存器不往返 DRAM，`hch_mhc.hip:20-34`）；lcz 的 B v2 是 **IQR down/up GEMM 路径**融合（192-block grid，K 分片使 down 权重每 (K切片,列块) 只解码一次、跨全部 token 行复用，`hch_mhc.hip` 无此机制）。**B v2 的 K 分片权重复用在我们 shipped kernel 里没有对应物**——它要么是核对我们 hc_read_e4m3 内部低秩门是否每行重读 mix 权重（决定有无靶），要么是一个新 kernel。

## §7 残余可动作项（排序）

1. **核实 hc down/up 的 kernel 归属与重解码因子**（一次 profile/asm）：我们 hc 低秩门（lowrank=256）在 `hc_read_e4m3`/`hc_write_read_e4m3` 内部（fp8，非 IQR trellis；RESEARCH_fusions.md:18 的 computes 文本 = grouped_rmsnorm + low-rank gate sigmoid(mix_up@silu(mix_down@N/hc)) + mean）。是否每行重读 mix 权重、有无 K 分片机会——决定 B v2 机制在我们引擎有没有靶。**这是唯一能把 lcz 点5 落到我们身上的核实。**
2. **核实 dormant librhc/libr3dmoe 是否被 qwen4 graph 点名**（§6 caveat 1）；若点名，激活做便宜 A/B（README：graph/binding 改动，无需重建）。预期增量小于 lcz 的 +4.6~11.7%（我们 hc 已融合）。
3. **Clifford fused2h + Strata STRATA_GR_LOADS 移植评估**（:22115/:22165/:19162 已列）——比 lcz B v2 **更近的同构物**，直接对标 hc_write_read 12.3%（68 µs/call）。:22165 已把「hc fused2h（→hc_write_read 12.3%）」列为 #53 机制三件先行之一。
4. **C3 指令重写 = 判低优先**（§337-Q2 屋顶已答：延迟/gather 受限，无 8-13% 结构杠杆）。
5. **整窗复用（点2）上货架**——等 verify 块变大（更好 drafter/容器；§342 五 :20693「一条未兑现顺风：moe_gemm_q M-无关 ⇒ 更大块 verify 在这台机器上更便宜（等容器）」）。

## §8 判负 / 上货架清单

| 项 | 处置 | 依据 |
|---|---|---|
| C3 step1 IQR 指令重写 | **判低优先** | §337-Q2 屋顶已答（发射 12%/字节 13-35%，延迟受限）；§3 调和 |
| C v1/C v2 布局/预计算 | **已证伪** | lcz 实测 ~0；我们 Q4 同结论（互证） |
| 点2 整窗复用 | **上货架** | M≤3 重解码因子 ≈1，无靶；等 verify 块变大 |
| Crimson 本体（UD-IQ4_XS 格式、MTP 策略、ctx/并发限制） | **不可照搬** | lcz 自陈 + 我们 IQR 是生产约束 + 我们单流体制不同 |
| Crimson 项目地址 | **本体未定位** | lcz 站内搜索要登录、duckduckgo 超时、web_search 401；UD-IQ4_XS = GGUF/llama.cpp 系量化格式，疑似 llama.cpp 家族但无实证（floor-4 网友也问「Crimson 项目地址在哪里啊，搜索不到」） |

## 附：证据锚点

- **topic 4036 全文**：`E:\software\lcz-cache\topics\4036-1224.txt`（258 行；另有 `4036.live2.txt`、`acl-out\topic-4036.json`）。评论区：floor-2 Miraco「Radiance 2.10.1 对 7900XTX 有很大提升」；floor-3 胡世杨 dflash2 并发评注；floor-4「Crimson 项目地址搜索不到」。
- **我们 §337/§342**：`docs-probe-results.md:20660-20704`（Q1-Q5 普查/屋顶/位宽/账闭合 + launch 融合族 + drafter 线 + 全量扫描 + 「今天变慢」判决）。
- **hc 融合史**：`:1822-1835`（扩大行数 +1.9%）、`:9444-9547`（§184 e4m3 路径）、`:14771/:14963/:15892`（§266 画像）、`:17257`（persistent mix 已投产）、`:20484`（§335 审计）、`:20759`（hc_write_read 几何 n=2048 hc=4 lowrank=256 M 1..16）。
- **Clifford/Strata 同构物**：`:22115`（rdna_gr_fused2h<4> −40%，hc_write_read 直接同构）、`:22165`（#53 机制三件先行）、`:19162`（STRATA_GR_LOADS=1 +0.9-1.7%）。
- **mHC 族疑问**：`:20382`（mHC = DS41 multi-hc，与我们的 hc_read/write 另一族）。
- **rdna3-fusions**：`E:\software\rdna3-fusions\{README.md, PLAN.md, research\RESEARCH_fusions.md, research\RESEARCH_hotpath.md, kernels\hc\hch_rows.cpp, kernels\hc\hch_mhc.hip}`。
- **指令普查**：`E:\software\qwen4-vgpr-audit\analyze_moe_loops.py`（obj107_dis.txt；DECODE r4dchain 0x8c200 主点积环 loop 0x8fbd8..0x90540 = 327 条/unit；352 条变体含 global_load；419 条变体 v_dot4 130 = 双行）。
- **指纹表**：`E:\software\radiance-qwen4\probe0-fingerprint\fp-moe-gemm-q.md`（moe_gemm_q_kernel 4134-4505 条总指令，MMA 32，VALU 1728-1984）。