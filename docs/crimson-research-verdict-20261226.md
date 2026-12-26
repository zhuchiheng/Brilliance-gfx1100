# Crimson 研究可用性判定 — lcz topic 4036 → Brilliance v2.12.0（2026-12-26）

> 任务（m02082）：用户给两个 lcz.me URL（topic/4036/1 + user/胡世杨/posts），令「看看 lcz 上这位网友对 crimson 的研究能否用到我们引擎，先深入调查」。
> 本文 = 调查归口。证据锚点全在文末附录；topic 4036 全文缓存于 `E:\software\lcz-cache\topics\4036-1224.txt`（258 行，含评论区）。

## §0 一句话结论

lcz 对 Crimson 的研究（topic 4036「把 Crimson 的单流速度移植进 Radiance」）的**五个借鉴点里，四条我们引擎已经做过、证伪过、或处于不同体制**；唯一真正开放的是借鉴点 5（hc 数据流 / B v2 式 K 分片权重复用），但我们的 hc 融合（`hc_write_read`）已投产，且手上已有比 lcz B v2 **更近的同构物**（Clifford `rdna_gr_fused2h<4>`、Strata `STRATA_GR_LOADS`）。

净判定：**低-中价值**。主要动作是「核实 + 便宜 A/B」，不是一场新 kernel 大会战。lcz 最硬的牌（IQR 解码指令数 309 条）我们不但数过同一个数（327/352 条），还多做了他们没做的屋顶判定——结论恰恰是「指令不是墙」。

> **12-27 状态（§375/§376/§383 后续）**：借鉴点 5（hc / B v2）已收口——B v2 已吸收进生产核（§383 源码复核）、
> hc 线判负归档（§376）；t4036 全文对账把判决重整为「已吸收 / 同类判负 / 唯一未做件 = C3-1」。
> 唯一开放件 = C3-1 309 指令逐位重写（parked，低概率）。证据 = probe-results.md §375–§376/§383 与本文 §7 之后的追记段。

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
- **我们 §337-Q2**（docs/probe-results.md:20663）：实测 ~52G instr/s = **发射屋顶 12%**；字节 118-309 GB/s = 峰值 13-35% ⇒ **延迟/gather 受限**（与 §287「mad dot 不是指令墙」互证）。「24% 占比里只剩 C6 式 M-band 调参（个位数%），没有 8-13% 结构杠杆」。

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

1. **核实 hc down/up 的 kernel 归属与重解码因子**（一次 profile/asm）：我们 hc 低秩门（lowrank=256）在 `hc_read_e4m3`/`hc_write_read_e4m3` 内部（fp8，非 IQR trellis；RESEARCH_fusions.md:18 的 computes 文本 = grouped_rmsnorm + low-rank gate sigmoid(mix_up@silu(mix_down@N/hc)) + mean）。是否每行重读 mix 权重、有无 K 分片机会——决定 B v2 机制在我们引擎有没有靶。**这是唯一能把 lcz 点5 落到我们身上的核实。** → **收口 §9.1：靶 = 无**（生产 down/up 已是 B v2 结构，跨行重读因子已 =1）。
2. **核实 dormant librhc/libr3dmoe 是否被 qwen4 graph 点名**（§6 caveat 1）；若点名，激活做便宜 A/B（README：graph/binding 改动，无需重建）。预期增量小于 lcz 的 +4.6~11.7%（我们 hc 已融合）。 → **收口 §9.2：mHC caveat 确认成立**（mHC/iHC/gate_mul = DS41/hyv4flash 族，qwen4 零发射；14 行里实际可激活 ≤5）。
3. **Clifford fused2h + Strata STRATA_GR_LOADS 移植评估**（:22115/:22165/:19162 已列）——比 lcz B v2 **更近的同构物**，直接对标 hc_write_read 12.3%（68 µs/call）。:22165 已把「hc fused2h（→hc_write_read 12.3%）」列为 #53 机制三件先行之一。 → **收口 §9.3：三件机制我们全有；真差距 = n=2048 E4M3 生产服务路径还是 3 launch**（单 grid 形态被 RADIANCE_HC_G 默认值 + !f8 门挡住）。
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
- **我们 §337/§342**：`docs/probe-results.md:20660-20704`（Q1-Q5 普查/屋顶/位宽/账闭合 + launch 融合族 + drafter 线 + 全量扫描 + 「今天变慢」判决）。
- **hc 融合史**：`:1822-1835`（扩大行数 +1.9%）、`:9444-9547`（§184 e4m3 路径）、`:14771/:14963/:15892`（§266 画像）、`:17257`（persistent mix 已投产）、`:20484`（§335 审计）、`:20759`（hc_write_read 几何 n=2048 hc=4 lowrank=256 M 1..16）。
- **Clifford/Strata 同构物**：`:22115`（rdna_gr_fused2h<4> −40%，hc_write_read 直接同构）、`:22165`（#53 机制三件先行）、`:19162`（STRATA_GR_LOADS=1 +0.9-1.7%）。
- **mHC 族疑问**：`:20382`（mHC = DS41 multi-hc，与我们的 hc_read/write 另一族）。
- **rdna3-fusions**：`E:\software\rdna3-fusions\{README.md, PLAN.md, research\RESEARCH_fusions.md, research\RESEARCH_hotpath.md, kernels\hc\hch_rows.cpp, kernels\hc\hch_mhc.hip}`。
- **指令普查**：`E:\software\qwen4-vgpr-audit\analyze_moe_loops.py`（obj107_dis.txt；DECODE r4dchain 0x8c200 主点积环 loop 0x8fbd8..0x90540 = 327 条/unit；352 条变体含 global_load；419 条变体 v_dot4 130 = 双行）。
- **指纹表**：`E:\software\radiance-qwen4\probe0-fingerprint\fp-moe-gemm-q.md`（moe_gemm_q_kernel 4134-4505 条总指令，MMA 32，VALU 1728-1984）。
## §9 三项收口（2026-12-26 核实+评估，三支子代理只读）

> §7 残余项 1/2/3 的收口。用户指令（m02257）「（原话已脱敏）」。三支子代理：hc-kernel-probe（核实1）、graph-mhc-probe（核实2）、clifford-strata-eval（评估3），全只读未改仓库。归口综合见 §9.4。

### 9.1 核实 1 — hc down/up kernel 归属与重解码因子（B v2 K 分片靶）

**判定：靶 = 无。** 我们的 hc down/up 已经是 B v2 的结构。

- **前提修正**：生产构建 target = **gfx1100**，libr4d/libr4d_qwen4 不构建（libr4d/CMakeLists.txt:20-23 `^gfx12` 无匹配）。生产 hc kernel = **libr3d/r3dh_hc_read.hip**（libhalo/halo_hc_read.hip 是孪生）；libr4d/r4d_hc_bf16.hip = gfx12 参考实现 + 探针靶。
- **down/up 不是独立 GEMM**：低秩门融在 hc_read/hc_write_read kernel 家族，横跨 3 launch：normdec（norm + 折入 write + inject）→ down（mix_down）→ upmix（silu + mix_up + sigmoid + mean）。row 注册 libr3d/r3d_rows.cpp:5277/5283/5289。
- **per-(K-slice, 列-tile) block，不是 per-row**：grid 不含 rows 因子；M≤16 全 ride 在同一 launch 的 block 内（MR 模板 + live 掩码 + `if (m>=rows) break`）。每权重字节每 launch 只读一次 → **跨行重读因子 = 1**。libgeneric 印证 gen_hc.hip:26「Each W_up value a thread decodes serves sixteen rows」。
- **B v2 机制已存在**：K 分片 = S=16（kHcfDecS），每 (K-slice, 列块) 权重只读一次、部分和由 upmix PREB/dsum kernel 内归约。B v1 的 4-6x 每行重解码无对应物（E4M3 非 trellis：解码 = hcf_codes16 寄存器内变换，每权重元素每 block 一次、被全部行共享）。
- **残留 12.3% 的真身**：每-launch 固定成本 + 争用延迟（3 launch、74/step、latency-bound、离带宽 floor 15-18x）。存活杠杆 = §335 并排 loads（+0.9-1.7%，measure）+ chain-head write（25/step 结构不可折），**不是 K 分片**。

### 9.2 核实 2 — dormant librhc/libr3dmoe graph 点名（mHC 族 caveat）

**判定：mHC caveat 确认成立；14 行里对 qwen4 实际可激活 ≤5。**

- **mHC 族 = 另一族**：`mhc_*`/`iHC`/`gate_mul` 是 DS41/hyv4flash 的 op 族（发射点 arch/deepseek41/deepseek41.cpp:897/907、hyv4flash_common.h:602-792）。qwen4 走 `hc_write_read`/`gather_hc_write_read` 族（qwen4_ktq.cpp:750-760），零 mhc_/ihc_/gate_mul 命中 ⇒ librhc 9 行里 6 行永久 dormant。§334 审计原文（docs/probe-results.md:20380-20382，**注意不是 brief 说的 §335**）确认。附加发现：libr3d 自己已有 mHC 行（r3d_rows.cpp:5565-5588）⇒ 即便对 DS41，rdna3-fusions mHC 行也只是副本。
- **qwen4 graph 真正点名的只有两类**：
  1. **token-gate stretch ×3**（hc_token_gate_eval/add/cast_tgate_add，librhc）——条件性点名：仅当 control vector 带 token_gates 加载（OpenCast steering）才发出。生产 yaml 无 control-vector ⇒ 运行时 dormant。且 libr3d 无此三行，今天由 opencast/libavx/libref 服务 ⇒ librhc 副本非新能力。
  2. **gemm_nt_q_multi**（libr3dmoe）——已 live（dflash2 K+V/Q+K+V、qsa Q+K+V，ktq_fuse.h:50-53 默认 ON），但由 libr3d 自己的 gemm_i8a8_multi_m16 行服务（prio 50），libr3dmoe 副本 PARKED。§343 census 实测 24 节点，判「早已融合在烧」。
- **libr3dmoe 唯一真增量**：moe_scatter_inv/moe_gather_inv 对（arch 有 hook rad_block_moe_q_ktq.h:1697/2601 但 qwen4 MoE wire qwen4_ktq.cpp:1970-1975 从不设 mw.inv ⇒ 落 unfused）。激活 = graph 声明 b_inv + 设 mw.inv。
- **时效差**：§334（12-23）判「libr3dmoe 4 行全 miss」对 gemm_nt_q_multi 已过时（dflash2/qsa fusion 后进图默认 ON），但服务行是 libr3d ⇒「repoint 收益=0」仍成立，理由变成「点名了但 libr3d 已服务」。

### 9.3 评估 3 — Clifford fused2h + Strata STRATA_GR_LOADS 移植

**判定：三件机制（单 grid 融合、满占用、并排 load）我们全有；真差距 = n=2048 E4M3 生产服务路径还是 3 launch。**

- **归因更正**：fused2h 不是 Clifford 的，是 **Strata-rdna3 PR #53**（lcz/TheRainstorm，rdna_gr.cu）。Clifford clone grep fused2h/rdna_gr/gather_reduce 全零。`<4>` = 每半 token 数（T=4 → 8-token 窗口），不是「4 个 hc stream」；HC=4 是 grid 独立因子。−40% 基线 = 他们自己已融合的 fused2<8>（72 blk），不是「未融合 hc 27.8%」。
- **fused2h 三件机制我们全有**：
  1. 单 grid 融合：我们早就是单 grid A+B（r4d_hc_bf16.hip:3320-3322 hc_read_fused_kernel，ticket barrier，bit-identical to two launches）。
  2. 满占用：我们 fused kernel grid = 129-328 blk（rows=1→129，rows=8→328）≥ 他们 144。
  3. 并排 load：WR 预载 prologue（:1794-1810「every load issued at once」），且邻域变体（更宽/更深 prefetch）已测无增益（:1791-1793）。
- **真差距（唯一）**：n=2048 E4M3 生产服务路径 = 3 launch（hc_write front + form G A' 68 blk + B3 64 blk），单 grid 形态（fused kernel / gw_fused kernel）被 RADIANCE_HC_G 默认值（G=1）和 !f8 门挡在外面。fork 写过 hc_read_gw_fused_kernel（plugin:7635-7670，132 blk 一 grid）但门 = RADIANCE_HC_GW_FUSE=1（默认 off）&& !f8（只 bf16），主 copy 无此 kernel ⇒ **E4M3 实例化缺失 = 唯一真移植件**。
- **候选排序**：
  - **A（零代码 A/B，先做）**：RADIANCE_HC_G=0/1 × WPE (9,9)/(8,16) × M=1..16 跑 rad-kbench + selftest。G=0 → fused kernel 服务（1 launch、WR-fold、129-328 blk），但 d/x 字节变 → 要过哈希门禁。难度极低（env）。
  - **D（WPE A/B）**：1 行 × 几组，随 A 一起跑。
  - **B（gw_fused E4M3 实例化）= 真移植件，条件做**：A'+B3 一 grid（132 blk），bodies 不动 → 字节保持；3→2 launch + B/A 重叠。~1 天（含 kbench 417/417 + 哈希门禁 + 8K/800tok 中位）。预期 0.1-0.3 ms/step（12.3% × 5-15%）。
  - **C（GR_LOADS）= skip**：机制已在 WR prologue，邻域测平。
- **分层提醒**：以上全在 r4d（gfx12 参考/探针靶）。生产 400K 走 libr3d r3dh_hc_read.hip:2077（write 折进 normdec、3 launch）。A11 判 RADIANCE_HC_G 在生产是死开关。若 A/B 出正收益，生产侧要把同款「单 grid A+B / write-fold」映射到 r3d 才有 12.3% 的实际落点。
- **数字备注**：12.3% × 16.47 ms = 2.03 ms/step ÷ 54.6 call ≈ 37 µs/call，与 docs:22115 的 68 µs/call 对不上（68×54.6=3.7ms=22.5%）——两个记录数字不自洽，取 12.3% 份额为准，µs/call 待 kbench 重测。

### 9.4 交叉发现 + 净判定（三项指向同一处）

核实 1 和评估 3 指向同一个东西——**hc_write_read 的 12.3% 残留不是「重读/带宽」问题，而是「launch 结构」问题**：
- 核实 1：残留 = 每-launch 固定成本 + 争用延迟，存活杠杆 = 并排 loads + chain-head write，**不是 K 分片**。
- 评估 3：真差距 = 3 launch（68+64 blk、2 边界）vs 单 grid（132-328 blk、0 边界、B 提前读 W_up）。

两者一致：hc 的优化空间在 **launch 结构**（单 grid 融合 + 满占用 + 并排 load），不在算术/分片。评估 3 的候选 A（RADIANCE_HC_G=0/1 A/B）恰好就是量「单 grid vs 3 launch」差多少的免费实验——这跟核实 1 的「存活杠杆」和评估 3 的「真差距」是同一个问题。

**净判定**：crimson §7 残余项 1/2/3 全部收口。项 1（B v2 K 分片）靶=无；项 2（mHC caveat）确认；项 3（fused2h 移植）机制全有，真差距 = 服务路径 launch 结构，零代码 A/B（候选 A+D）先行量清，字节保持移植件（候选 B）条件做。**下一步 = 候选 A+D 的零代码 A/B 会话**（RADIANCE_HC_G=0/1 × WPE × M=1..16），这是 fused2h 问题在我们 kernel 上的直接回答。

## §10 hc 线判负归档（2026-12-26，归口 = docs/probe-results.md §376）

> §9.3/§9.4 的「下一步 = 候选 A+D 零代码 A/B 会话」被本轮代码考古证伪。用户 m02624「（原话已脱敏）」+ m02628「试试A」：hc 线判负归档，转 moe/gemm 线（45.3%）。

**判负三依据（任一条独立成立，全文见 §376）**：

1. **候选 A = 死开关**：`RADIANCE_HC_G` 仅 libr4d/r4d_hc_bf16.hip:7803 + r4d_selftest.cpp:7843 读取；gfx1100 生产构建不编 libr4d（CMakeLists `^gfx12` 无匹配）；`--perfhc` 钩子同在 r4d_selftest.cpp:51181。免费 A/B 在本机无落点，候选 A 与搭它的 D 全死。
2. **µs/call 三口径无一权威**：68.4 µs（§266 profiled 快照，step 被 profile-ops 撑 4.4×）/ 37 µs（12.3%×16.47 ms÷54.6，份额 profiled + 时间生产混算）/ 12.3% 份额（唯一自洽）。真值需停引擎 + profile 臂，kbench 无此几何也测不到。
3. **上界倒挂**：3→1 launch 只省 2 边界 × ~0.53 µs（§373 C1 AQL dispatch 实测）≈ 0.06 ms/step ≈ 0.3%；含争用全兑现也只有 0.1-0.3 ms/step（0.6-1.8%）。唯一真移植件（gw_fused E4M3 实例化，~1 天 + 哈希门禁）的 A/B 前提死、生产落点要映射 r3d——测量/移植成本 ≥ 上界。

**判决**：hc 线三轴全闭（算术/分片 §9.1、并排 load r3d WR prologue 已消费、launch 轴上界 ≤1.8% 贴近噪声底）。**重开条件**：更大杠杆枯干且愿花 1-2 天 → r3d 单 grid hc kernel 原型（normdec+down+upmix 一 grid，素材 r3dh_hc_read.hip:2077-2163），8K/800tok A/B，≥3% 移植 / <3% 终判负。

**转线**：moe_gemm_q 24.0% + gemm_nt_q 21.3% = 45.3%。开放杠杆归口中（moe-gemm-probe 子代理 → docs/moe-gemm-levers.md）：NT loads / Strata PR #53 四件 / #35740 graph 复用 / Q4_K down 单发射。判决见 §377。
