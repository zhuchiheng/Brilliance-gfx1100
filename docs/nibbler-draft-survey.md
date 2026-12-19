# Nibbler → gfx1100 kernel 对比分析（nib-draft 报告，2026-12-20）

机器对照：Nibbler（RTX Spark sm_121a，48 SM，272 GB/s，launch 18µs / graph 内 0.44-0.75µs）vs 我们（gfx1100，80 CU/96 WGP×2，893 GB/s HBM，96MB Infinity Cache，无 TMA/PDL）。同款 Qwen4-35B-A3B DFlash2，kernel 结构几乎逐条可对照。

## 总结

Nibbler 最大的三个结构优势：**(1) logits 头走「小副本 screen + 候选 rescore」**（pass 1 只读 50% 甚至 14% 的权重字节，stage-1 3,664µs → two-plane 1,927µs → NVFP4 approx C=128 1,058µs，3.5×）；**(2) drafter 每轮用 E(D)/T(1+D) 期望-成本模型选 draft 数**（8 类 match-length 几何接受率 + 实测 round cost 表 + copy-run survival，配 32/64/128 行 wide rounds）；**(3) 融合族**（§279 的 decl_gated_fold_i8 之外还有 gemm_nt_q_multi qkv/kv 融合、gated_had_quant_i8g、dflash_conv prepare/finish——每处融合都改变舍入，drafter 分布更贴 target，接受率 +3.9pp 即此机制）。它的 hc/gdn/qsa 单 op 成本其实和我们**相当甚至更慢**（hc M1 @1 行 24.9µs vs 我们 21.6µs/call；gdn scan 0.5µs/row 是我们已融合的形态），所以 hc/gdn 不是大矿——**真正的矿在 head 路径、drafter 编排（cost model）和融合族**。它没有 TMA 之外的 magic：大量靠 mma + LDS staging + 固定 tree reduction + 「bytes decide speed」的预算纪律。下面 6 个候选按潜在收益排，只有 #1 过 ★。

## 候选 1：head 小副本 screen + tau/collect/rank（替换 logits_gemm 全量读 + row_topk）★

- **出处**：Nibbler `src/kern/head/head2.cu:216-309`（pass1p_kernel：persistent，只读 high plane 508.6MB，~270GB/s）、`:369-445`（tau_kernel：485 chunk maxima bitonic sort → L=K-th largest lo，qualifying chunks 的 id 8-loads-in-flight）、`:448-464`（collect）、`:491-531`（rescore：cp.async.bulk.prefetch.L2 候选 rows 两 plane，tile_chain exact bits）、`head/README.md`（stage-2 A15：eps bound |z-a|≤eps，Cauchy-Schwarz/Hoelder + e2 norms；approx head Head2::approx C=128 NVFP4 screen 286MB）；我们 `libr3d/r3d_logits_gemm_i8.hip:106`（logits_kernel matvec）、`:241`（logits_wmma_kernel：WMMA 每 16-row vocab tile 解码头一次）、`r3d.h:281`（r3d_row_topk）、`r3d_rows.cpp:1350`（row_topk banded on dtype）。
- **机制**：full head = 248320×2048 bf16 = 1.017GB/次，贴 HBM 顶。head2 把权重转成 **int16 fixed-point 两字节 plane（code c=256h+l，scale s_v=amax/32639，tile=T*65536）**；pass 1 **只读 high plane**（50% 字节）算 a_v=s_v·256·(h·x)，bound |z-a|≤eps_v（low plane Cauchy-Schwarz or Hoelder，每 f32 rounding 向上取整）；tau=K-th largest lo；只 rescore up≥tau 的 id（两 plane exact bits，~550 候选 → 58-110 exact）；tau/collect/rank（value desc, id asc）替代全量 top-k sort。approx 变体用 **NVFP4 小副本（286MB）screen，C=128 候选**，recall 100% top-1/top-20（11,654 rows）。
- **移植**：我们已有 int8 head（r3d_logits_gemm_i8，int8 codes + bf16 tail scales）。screen 副本可选：(a) high-plane 式 split（508MB，bound 紧）；(b) **4-bit/codebook screen（~270MB，对齐他们 286MB NVFP4）**——我们 trellis u4 / codebook-int4 expert 已有 4-bit 解码路径。gfx1100 等价物：buffer_load + LDS staging + MFMA bf16；tau/collect/rank 是纯 host-free 小 kernel（他们 ~50µs）。
- **攻击 op**：logits_gemm 1.27ms + row_topk 414.8µs = **1.685ms（10.2% of 16.45ms）**。
- **潜在**：**~7%（6.4-8.1%，★ 本清单最大）**。推导：i8/high-plane screen 508MB/893GB/s=0.57ms + rescore（128 ids×2plane×2KB≈0.5MB，忽略）+ tau/collect/rank ~0.05ms ≈ 0.63ms；save 1.685-0.63=1.05ms=6.4%。4-bit screen 270MB/893=0.30ms → save 1.33ms=8.1%。他们实测 3.46×（3,664→1,058µs @N=1）；我们 HBM 顶更高（893 vs 272GB/s）但 head 占比相同（他们 head pass 占 round 62%）。
- **风险/证据**：i8/4-bit screen 的 recall 需验证（他们 NVFP4 C=128 → 100%；int8 bound 更松）。logprob rows 需 full pass（他们 full_rows flag）。draft-suffix 已占 drafter head 的 hot-vocab screen——别重复。
- **验证路径**：rad-kbench logits_gemm（screen vs full）+ recall 探针（11K rows top-k 命中率，对齐他们 11,654-row study）+ det-check 哈希。

## 候选 2：drafter 每轮 cost model（WindowPolicy E/T + CopyRuns survival + wide rounds）

- **出处**：Nibbler `src/engine/lookup.h:40-64`（WindowPolicy::drafts：maximise **E(D)/T(1+D)**，E(D)=1+a+…+a^D，a=按 match-length 8 类（1,2,3,4-5,6-8,9-15,16+）的几何接受率，prior + 每轮 outcome 在线更新；T(W)=policy.h 实测 round cost 表 + online offset）、`:66-92`（CopyRuns：survival S(age,x)=P(run≥age+x|run≥age)，Pareto prior + 已完成 runs；wide_rows：32/64/128 行 wide round 选最省时间者）；我们 `policy.h` RoundCost + adaptive depth（6.5/7 收敛）+ draft-suffix min-match 6。
- **机制**：每轮不按固定 depth，而按「这类 match 的期望接受率 × 实测 round 成本」选最优 draft 数 D，最大化 expected tokens/ms。copy run（lookup 连续 kept 全部 drafts）用 survival 模型决定 wide round 行数（16+ match 且刚 kept 全部 → 第 8 类 confirmed，唯一能 >32 行的类）。
- **移植**：纯 host C++（无 kernel），最便宜的可移植项。我们已有 RoundCost 表 + adaptive depth；缺的是 **per-class 几何接受率模型 + copy-run survival + wide-round 选择**。需要 q_len 更大的 verify kernel（我们 spec=15 无 q_len=16；他们 wide 到 128 行）——但 prose baseline 下 wide round 收益小，cost model 本身不需要新 kernel。
- **攻击 op**：接受率/tok/step（每 +1pp ≈ +1.8% tok/s）+ 2.8ms gap 里的 host 编排。
- **潜在**：**3-6%（prose）/ 更高（copy 重）**。推导：我们 suffix 行级接受 63.8% 但链式收益差——cost model 按 class 选 D 能避免短链浪费（min-match 6 但 chain<7 时不如纯 head）。他们 copy-heavy rewrite 563-1,249 tok/s 部分靠这个。prose 上 +1-3pp 接受率 = 2-5.4%。
- **风险/证据**：需要 per-class 几何模型收敛（他们从 prior + 每轮 outcome 学）；我们的 round cost 表要先实测（policy.h 已有表基础）。
- **验证路径**：A/B same-request（钉死语料切片，§264 纪律）tok/step + 接受率分 class 统计。

## 候选 3：融合族扩展（gemm_nt_q_multi qkv/kv + gated_had_quant_i8g + dflash_conv）

- **出处**：Nibbler `arch/common/rad_block_dflash2.h:774-782`（multi_ok→gemm_nt_q_multi **q+k+v 三投影融合一个 op**，N0=qd N1=N2=kvd i8a8h）、`:720-728`（k+v 融合）、`:745`（gated_had_quant_i8g：act_i8+qgr 128/256+bf16 时 gate+up 量化融合）、`:813`（dflash_conv 每 (layer,conv) 一 op，prepare+finish 两发射对 [2,taps,n_embd] 两半）；我们 `arch/common/rad_block_dflash2.h:801`（decl_gated_fold_i8 §279 已有）、`:797`（decl_gated_fold 非 i8 路径）。
- **机制**：§279 的核心发现——**融合与分离非逐位等价，融合路径舍入更少、drafter 提议分布更贴 target**（+3.9pp 接受率）。qkv 融合还省 weight re-read（一次读 W_q/W_k/W_v 而非三次）+ 省 launch。
- **移植**：gemm_nt_q_multi 在 gfx1100 = 一个 MFMA kernel 算三个投影（N 维拼接）；gated_had_quant_i8g = gate+up 量化融合（我们 i8 FFN 已有 decl_gated_fold_i8 基础）。**注意「合并 launch」已在关闭清单**——qkv/kv multi 是否已用需确认；gated_had_quant_i8g 是量化融合不是纯合并 launch。
- **攻击 op**：gemm_nt_q 6.56ms（214 launches/步，固定 8-9µs/launch = 1.7-1.9ms 纯 launch overhead）+ 接受率。
- **潜在**：**3-5% + 接受率**。推导：qkv 融合若覆盖 drafter 5 层 + target 层，省 ~80 launches × 8.5µs = 0.68ms = 4%；加 drafter 舍入更少的接受率增益（每处融合 +1-4pp）。
- **风险/证据**：合并 launch 已关闭（别重复提纯合并）；需确认容器里 qkv/kv multi 是否已声明。融合改变舍入 → 接受率可能升也可能降（§279 是升，但逐例验证）。
- **验证路径**：det-check 哈希（融合改变输出）+ 接受率 A/B + rad-kbench gemm_nt_q launch 计数。

## 候选 4：sampler/acceptance 全 GPU 化（去 CPU sampling sync）

- **出处**：Nibbler `src/engine/kernels.cu:215-319`（accept_kernel：1 CTA=1 warp/slot；dist()=sampler.cpp choose_token 的 device 复刻——penalties over history、stable insertion sort、temperature≤0→argmax、top-k/top-p/min-p；draw()=inverse CDF philox；**spec_row()=speculative sampling keep d with prob min(1,p/q) 否则 residual 重采**；walk=chain/leaf 顺序 + stop tokens 248046/248044 + budget；输出 gdn_keep/qsa_keep/drow/ring_end/draft_slot）；我们 row_topk device op 414.8µs + **CPU greedy sampling（pack_temp=false）**。
- **机制**：acceptance 记账 + sampling + walk + keep-flags 全在一个 GPU kernel，**CPU 只在 done-word spin 后取结果**，无 mid-step CPU-GPU sync。
- **移植**：我们 row_topk 已 device；缺的是把 acceptance 比较（draft vs target）+ greedy 选择 + keep-flag 写回融进同一 kernel，消掉 row_topk→CPU→write-back 的 sync。gfx1100 等价物：现有 row_topk + accept 逻辑合并。
- **攻击 op**：间隙+sampler 2.8ms（wall 16.5 vs op 13.73）的 CPU/sync 部分。
- **潜在**：**3-6%**。推导：2.8ms gap 含 graph launch + done-word spin + host scheduler + CPU sampler sync；若 CPU sync + readback 占 0.5-1.0ms，融合省掉 = 3-6%。他们 accept_kernel 在 graph 内，无 mid-step sync。
- **风险/证据**：我们 greedy（pack_temp=false）很轻，sync 成本可能小；需先 profile gap 的构成（哪部分是 sync）。
- **验证路径**：profile 拆 2.8ms gap（graph launch vs sync vs host）；A/B tok/s。

## 候选 5：GDN NT-hint 阈值（96MB Infinity Cache）+ step ILP 对齐

- **出处**：Nibbler `src/kern/gdn/gdn.cu:228-285`（step()：4 列/线程 + 4 accumulators 打破 32 长依赖链；kv 寄存器喂 4 FMA）、`gdn/README.md`（scan window 0.5µs/row、commit 0.33µs/row）；我们 `libr3d/r3dh_gdn_recurrent_update.hip:13-24`（state in registers，1 thread=1 v row×half k range，S k/S q in-lane dot 经 single lane↔lane^1 exchange，outer-product 64 independent FMAs）、`:74-108`（**NT hint TH_LOAD_NT/TH_STORE_NT：gfx1201 anchor state 下 nets ~-100µs/step；gfx1151 32MB LLC never pays→threshold 0**）。
- **机制**：NT hint 按 LLC 大小定阈值——state 留在 cache 内则 hint 决定谁付 write-back。gfx1100 = 96MB Infinity Cache，介于 gfx1201（大，hint 赚）和 gfx1151（32MB，hint 亏）之间。
- **移植**：gfx1100 buffer_load/store 的 NT/NT 变体（glc/slc 位）。step ILP：他们 4 列/线程 vs 我们已「64 independent FMAs no cross-lane」——我们 ILP 已够，这条主要是 NT hint 阈值实测。
- **攻击 op**：gdn_conv_recurrent_update_had ~1.2ms（28.5 calls/step，**未消融**）。
- **潜在**：**2-4%**。推导：NT hint 他们 -100µs/step（gfx1201，gdn 占比更大）；我们 1.2ms 的 gdn，hint 省 ~100µs = 0.6% step。若 state 超 96MB（width 8 × heads × layers 可能超）则 hint 不赚。上限 2-4%，需先消融 gdn 看 breakdown。
- **风险/证据**：未消融不知 gdn 内部构成；state 是否留 96MB cache 未知（先测再算铁律）。
- **验证路径**：消融 gdn op（profile）→ probe NT hint on/off → engine A/B。

## 候选 6：QSA two-pass bound+pick + gather_wave

- **出处**：Nibbler `src/kern/qsa/qsa.cu:1573`（bound2_kernel：one error term per pair，ncu 60.0M→38.5M instr/tile）、`:2349`（pick_kernel<Wave>：gather_wave，>8192 groups 的 rows 一波 8192 bounds 16B/thread，1M pick 4.28→0.667ms）、`:1919`（bound16_kernel/Key16）、`qsa/README.md`（two-pass：540-570 candidates/row，exact scored 58-110；1M score+select 30% of round → bound+pick cut 24-31%）；我们 `libhalo/halo_qsa_score_bf16.hip:63`（qsa_score_kernel：一 wave/block，kQT=4 query rows/block 让 key history 每 tile 读一次，all loads first）。
- **机制**：bound（one mma f16 q+group key → lower bound lb + row-width upper bound U）→ pick（candidates=groups whose U≥L=K-th largest lb）→ exact score 只 ~550 candidates 而非全部 groups。gather_wave 处理 >8192 groups 的 deep rows。
- **移植**：400K context = 100K groups > 8192 → gather_wave 适用。MFMA bf16 f16 bound。
- **攻击 op**：qsa_score+select+work ~1.1ms（6.7%）。
- **潜在**：**1-3%**。推导：their score+select @1M = 30% of round，bound+pick cut 24-31%；我们 400K qsa 1.1ms，若 score 占一半（0.55ms），cut 30% = 0.17ms = 1%。gather_wave 若我们 select 是 naive radix over all groups 省更多，需消融。
- **风险/证据**：我们 qsa @400K 已比他们 @1M 形态高效（1.1ms vs 他们 1M score 5-11ms）；400K 下收益缩水。
- **验证路径**：消融 qsa_score vs select vs work；profile groups/row @400K。

## 本清单最大的一个

**候选 1（head 小副本 screen + tau/collect/rank）**。它是唯一同时打中两个最大单项的：logits_gemm 1.27ms（贴 HBM 顶的全量 1.017GB 读）+ row_topk 414.8µs，合计 1.685ms = step 的 10.2%；screen 把它压到 ~0.4-0.6ms，save ~1.05-1.33ms = **6.4-8.1%**，加上消掉 CPU top-k readback 可达 ~10%。而且它**有明确的实测锚点**（他们 stage-1 3,664µs → two-plane 1,927µs → NVFP4 approx 1,058µs，3.46×，recall 100%），移植路径最确定（我们已有 int8 head + WMMA 解码 + 4-bit expert 解码三套现成件）。候选 2/3（cost model + 融合族）是接受率侧的最大矿，但收益依赖 per-class 模型收敛和逐例验证，确定性低于候选 1。

## 附：a-g 问题速答（证据锚点）

- **a. draft.cu drafter 编排**：block_kernel（≤8 seq）/block_tree_kernel（≤6）/rows_kernel（wide）三家，每步 4-6 launches；7 行 block head 的 attention 在 block_kernel 内（block-diagonal causal，**无独立 cross-attention kernel**）；drafts=每行 head logits 的 argmax（无第二遍 sampling）；tree 形低秩 S_X w=e^{G_X}(S0 w)+Σ e^{G_X-G_a_j} u_a_j(k_a_j·w)，每行=两次 64-wide dots against S0（draft.cu:237-259）。**未做融合路径**：gemm_nt_q_multi qkv/kv、gated_had_quant_i8g、dflash_conv prepare/finish（候选 3）。cost model = WindowPolicy E/T（候选 2）。
- **b. hc**：81 reads 每 read 一 kernel（M1：48 CTAs×512，internal grid barrier；window kernel 用 tagged 64-bit words {value,tag} 一次 st.relaxed.gpu 避免第二/三 grid barrier，因 gpu-scope release fence 要等 SM 上每个 in-flight TMA copy 1.4-2.7µs/barrier）。e4m3.cu = E4M3 codes + 每 32 元素一 exponent byte（scale 2^(x-15)，bytes 4,375,552 而非 8,470,528，81 reads 省 332MB/pass）；4-bit HC 被质量门拒（E4M3 weight error ≤2.7% rel RMS 但 4-bit 更差）。**我们 per-call 21.6µs 已快于他们 M1 24.9µs**——hc 不是大矿（launch-bound 非 bandwidth-bound，389GB/s << 893）。
- **c. gdn**：prep_kernel 写 q/k/v 到 memory，scan_kernel 读（S in registers，4 列/thread 4 accumulators）；我们已把 conv fold 进同一 kernel（RuConv，省一 launch+dependent-dispatch gap，q/k/v 不进 memory）。28.5 calls/step 压缩空间有限——主要是 NT hint 阈值（候选 5）。
- **d. qsa**：190KB 在做 two-pass bound+pick（bound2 one-error-term/pair + form 3 kg16 keys once/chunk）、gather_wave（deep rows）、Key16/bound16（f16 group-key copy）、prompt_sel8（warp-private cp.async ring，no CTA barriers，3 CTAs/SM）、A16（ex2.approx）。多数是 1M context 优化，400K 下收益缩水（候选 6）。
- **e. head2**：two byte planes（int16 fixed-point，code=256h+l，scale=amax/32639）；pass 1 只读 high plane 508.6MB + bound |z-a|≤eps 筛 + rescore candidates；approx 用 NVFP4 286MB screen C=128。他们 272GB/s 却 1249 峰值 tok/s 的 logits 路径 = **screen 把 1.017GB 全量读砍到 286-508MB**（候选 1）。
- **f. score/engine**：sampler 在 GPU（accept_kernel：dist/draw/spec_row/walk 全 device，CPU 只 done-word spin）；acceptance 记账在 accept_kernel（gdn_keep/qsa_keep/drow/ring_end）；gap 压缩靠 **整轮一个 captured graph（per bucket 1/2/4/8/16/32 rows）+ accept 在 graph 内无 mid-step sync**（候选 4）。我们也有 hipGraph（hip_device.cpp:1790-1860），gap 主要是 CPU sampler sync + host 编排。
- **g. gfx1100 等价物**：wave64（他们 warp32→我们 wave64，tree reduction 改 64-lane）、buffer_load（替代 TMA/cp.async）、LDS staging（替代 DSMEM/cluster——他们 DSMEM loads ~3GB/s/SM 已证明不赚）、s_barrier（workgroup barrier；grid barrier 用 atomic counter）、MFMA bf16（替代 mma.m16n8k16）、ex2.approx/rcp.approx（sigmoid_fast）、v_cvt f16（e4m3 decode）。**无 PDL**→producer-consumer 重叠要靠 kernel 内 software pipelining，不是 kernel 间。

**纪律提醒**（_brilliance_probe AGENTS.md）：每个候选动手前走 profile→probe→改三步；gdn 未消融（候选 5 先消融）；400K 数字必须钉死语料切片（§264，接受率摆 20pp）；融合改变输出哈希（候选 3 要过 det-check E7E46DAD1DEA982B）。