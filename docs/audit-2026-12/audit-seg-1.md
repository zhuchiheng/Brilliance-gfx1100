# 审计台账 seg-1（probe-results.md 第 1–4170 行，§一–§八十九，2026-12-12 → 12-14）

审计者：audit-s1（N=1）。规则源：`E:\software\docs\audit-brief.md`。
本段主体诞生于**流式 KV 时代**（12-17 晚 §260 全驻留之前）——按 brief 模式 (c)，
下面凡标注 `PREM-C` 的判定，其前提在 12-16 DFlash2 化 / 12-17 全驻留后已不成立，且**本段内无复测记录**。

## 台账（§号 | 行号 | 判级 | 一句话判据 | 状态）

| § | 行号 | 判级 | 判据（一句话） | 状态 |
|---|---|---|---|---|
| 一 | L21–49 | 采纳（做） | float 探针 A/B 2.83×，折算 E2E −14.6% | MIS? 被§九作废，v1/v2 几何假设错（L214–217） |
| 二 | L51–70 | 采纳（先做） | 简化 GEMM MT=32 每个 M 都非最优，M≈64 差 17% | MIS? 被§六 E2E +0.5% 更慢推翻；作者已带「保留意见」L66–68 |
| 三 | L72–85 | 关闭 | tiny launch 2.288 µs/次 → 208,925 次仅 0.48 s = 0.5% 上限 | OK（数量级实测） |
| 四 | L87–102 | 观察/悬案 | `sum(wait_us×calls)=24.42 s` 与 waited 精确吻合，疑为 kernel 时间被记进 wait | OK 已闭环（§十一定位 kv_store_streamed） |
| 五 | L104–110 | 采纳（优先级表） | 三方向汇总 | OK |
| 六 | L111–137 | 关闭/回滚 | `kPrefillRows` 32→16：370K TTFT 79.3→79.7 s（+0.5% 更慢），golden 393/393/393 | OK 真实 A/B，n=3，同协议 |
| 七 | L138–166 | 采纳（补证） | i4r 版探针 2.99×、checksum 一致 | MIS? 同§一，几何假设错 |
| 八 | L167–209 | 观察 | `op_attn_gq` 的 `q_len` 硬编码 1 是 single-query wall 成因 | OK（机制说明，无判级） |
| 九 | L210–258 | 关闭 | v3 整池遍历 0.88× / v4 块中心 0.81×；实测重叠率仅 31%、union/rowSel=3.25 | OK（方向①关闭成立） |
| 十 | L259–276 | 关闭（三条汇总） | ①②③ 全关，每条都有可复现探针 | OK |
| **十一** | **L276–321** | **采纳·进生产** | KV stage depth 4：370K 87.4→82.2 s（阶梯 −5.9%）、385K −5.8%；golden 393/393/393、NIAH 27/27、VRAM 21.66→22.05 GiB | **PREM-C?** depth 属流式 stage 机制，全驻留后 `ring_blocks>=ctx_blocks` 即不流式（plan.h:84），该参数是否仍有效应从未复测 |
| 十二 | L322–369 | 关闭×2 | WMMA 早已在用（源码 5 处证据）；117 µs 是真实 stage 等待非伪影 | OK |
| **十三** | **L370–418** | **关闭「已优化到极限」** | hc_read 10.9%+hc_write 6.9%=17.8%；源码注释已含 ≥4 轮 L2 切片 / 3 轮 block 扫描 / 2 轮权重格式 = 「9 轮实测调优」；剩两条路属「重写不是调参」 | **MIS?/PREM-C** (d) 以「作者调过 9 轮」否证整个 hc family；12-17 后 hc 仍占 12.3%（AGENTS.md 画像），本段无复测；且 `g_hc_prefill_form` 钩子被接受但忽略（L1904/L2194，即 libr3d 侧 pin 开关为空操作）——从未实测第二形式 |
| 十四 | L420–444 | 采纳（总账+断言） | 「每一项都已有实测依据说明它到了当前实现的极限」 | **MIS?** 强断言，被 §四十八/四十九（moe 15 倍假空间）、§五十五（qsa_score 53 GB/s 未解释）、§七十二（690 vs 53 = 13 倍）在两周内自我削弱 |
| **十五** | **L445–494** | **关闭「物理下限」** | 首两层 `kv_store_streamed` 各等 23 ms = 本 chunk KV 从 host mirror 搬 VRAM 的传输时间；KVPRIME 提前发起无效（#120 23,164→23,108 µs） | **PREM-C（本段最重）** 该「物理下限」完全建立在**流式搬运**上；12-17 全驻留后 host→VRAM stage 不再发生，判定对象整体消失；同节 L492「前者要改 chunk 大小（4096 已实测 OOM）」是跨节引用 §三十，前提同样已变 |
| 十六 | L496–509 | 采纳（方法学） | 冷态 79.3 s vs 热态 74.7 s 差 6%，「depth 3 无收益/depth 8 更慢」早期误判皆因此 | OK |
| 十七 | L510–567 | 关闭×2 | 残余 3.0 s 等待分散（cast 419 ms + blk.3/7 570 ms ≈ 1 s = 1.4%）；`kQT` 4→16 得 74.7 = 74.7 | OK 但见 §五十六（同文件另一参数化失败） |
| 十八 | L568–631 | 关闭 | wave 共享 block range 74.7 = 74.7；348 GB/s 是「未命中假设」当实际流量 | OK，撤回链自洽 |
| **十九** | **L632–682** | **观察·未做** | `qsa_score_mx_kernel` 234 VGPR → 2 waves/SIMD（`-Rpass-analysis` 实测，VGPRs Spill: 0）；改法「一 wave 一 head」标注「未实测、收益不确定」 | **OPEN** L669–676 明确「需要实测」；§二十一把它归为「受阻」，但「实测」这一步从未发生 |
| 二十 | L683–697 | 关闭 | `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a,b,c)` 的 B operand 按值 `v16bf`，ISA 要求 VGPR | OK（硬约束） |
| **二十一** | **L699–727** | **关闭（热点 2）** | 三条路径：拆 head 破坏确定性 / LDS 被 ISA 排除 / 增大 tile 已实测无收益 | **FISH?** 探针 HEADS=1 四倍 grid vs HEADS=4 = **24.15 vs 38.28 ms（快 1.6×）** 是赢面；否它的理由是「`op[bb]=s*inv` 覆盖写入需 atomic 或分 buffer 破坏确定性」，但「分 buffer + 最后合并」本身可保持确定性，从未试 |
| 二十二 | L729–749 | 采纳（总账） | 一收益、九关闭（含一根因确诊） | OK |
| 二十三 | L750–786 | 采纳（复核） | depth 2/4 独立复测 79.4/74.8 s（−5.8%），三发抖动 ≤0.2 s；口径分离（阶梯 87.4 vs 单测 79.4 差 8 s 是池状态效应） | OK，且明确「引用时不能混用」 |
| 二十四 | L787–848 | 关闭×3 | GDN 投影已 `ssm_inz` N=12288 合并且 30 层串行；只写选中 KV——实测 Jaccard 0.31/重叠 2.46 行每块，不够共享；MoE pad——`kAlignRows=64` 已让 wave 跳过死 tile | OK 每条有数据或源码 |
| **二十五** | **L850–860** | **OPEN** | 「仍然开放、但需要新工具：`qsa_score_mx_kernel` 234 VGPR，修复路径被 ISA 与确定性双重封锁」 | **OPEN** 需重构，12-14 后无本段复测 |
| **二十六** | **L861–907** | **采纳·进生产** | spec 3→7：decode 14K +31%、62K +60%、125K +58%、250K +37%、370K +18%；385K −1.6%（`ceiling: 4`，中段 acc 74%）；过 golden/NIAH 27/27/工具调用/VRAM | **PREM-C/(e)** 该收益建立在 **MTP 头 + draft-window adaptive** 上；12-16 DFlash2 换 drafter 后 `num-speculative-tokens` 语义与落点变化（AGENTS.md：深度已打满 6.5/7），本段无复测 |
| **二十七** | **L908–965** | **采纳（取舍）+ 关闭** | 撤回「引擎内存泄漏」（WorkingSet 34→491 MB 即停）；真因 Standby 7,325 MB + Commit 50.4/51.8 GB=97%；`embed_lookup_q` host 2.2 ms/call 是 SSD 随机读；驻留 19 GB ngram 表可省 350 ms（prefill 0.5%）但「物理内存 27.8 GB、Commit 97%，装不下，当前取舍是对的」 | **PREM-C** 「装不下」是流式时代账；12-17 §260 把 embedding 挪 RAM 换 VRAM，RAM/Commit 预算被反向吃紧，但该判定从未按新预算重算（也从未查 `ngram-placement` 是否有第三选项，只说 `ngram-warm` 空操作） |
| 二十八 | L966–1054 | 采纳（提议） | Strata `--kv-grow` VMM 是 1M 上下文根因，建议移植 | MIS 被§二十九撤回（Radiance 早已开着） |
| **二十九** | **L1055–1146** | **采纳（撤回+新结论）** | `vram_kv` 走 `init_elastic`，单卡自动 `HIP virtual memory is on`；「预分配 2.13 GiB」是地址上界非提交量；**4096 chunk OOM 真因是 activation arena（每 token ≈0.608 MiB），与 KV 无关，要腾约 1.2 GiB** | **PREM-C** 「腾 1.2 GiB」在 12-17 §260 已实现（embedding 挪 RAM 腾 970.00 MiB + headroom 256/384）——但 §29/§30 的 chunk 4096 结论从未在新腾挪下复测；`docs-kv-grow.md` 与 `kv-grow` 分支已删除（HOUSEKEEPING：结论作废，无从回溯） |
| **三十** | **L1147–1245** | **关闭** | chunk 4096 能跑但负收益：64K prefill −17%、128K −18%、64K decode −53%、128K −60%；因 489 专家被外置走 USB4 | **PREM-C（重要）** 决定性新事实：`checkpoint-interval` 才是 prefill chunk 真正上限（引擎日志原文 L1187–1189），这条被后面大量引用但**从未与 12-17 全驻留组合复测**；「pagefile 24→36 GB」也改变了 commit 硬上限，而 §30 的 OOM 结论正是建立在 24 GB 固定 pagefile 上 |
| **三十一** | **L1246–1306** | **采纳（基线）+ 关闭** | USB4 pinned H2D/D2H 3.85 GB/s 复测确认；**新发现 pageable <64 MiB 仅 ~1 GB/s（4 倍损失）**；128K 档链路占 prefill 26.1% | **PREM-C** 「链路占 26%，不是主要瓶颈」是流式 prefill 的账；全驻留后 decode 不走链路，且 §260 的 KV 全驻留本身改变了 mirror 的角色 |
| 三十二 | L1307–1355 | 关闭 | 256K/chunk4096 只外置 59 专家，decode 仍 −48%（−53%→−48% 几乎无关）；外置成本断崖式 | OK 三组实测，结论「最优解没变」成立（在流式前提下） |
| **三十三** | **L1356–1422** | **关闭·不切换（原因未查明）** | 200K/chunk4096 专家零外置：prefill 64K **+3.4%**、128K **+5.6%** 反超生产；但 decode −28%/−12%。四假说（外置/chunk/fixed window/kv-resident 131072）**全部被实测否掉**，剩下唯一变量 `--max-model-len` 未查 | **FISH?+OPEN（本段最重漏网）** 原文 L1405–1409：「要定论只能靠逐算子剖面（`--profile-ops`）对比 200K 与 409K 各一次……**本轮没有做**……**记在这里，留给下一次**」。且 L1420–1422 已自证「这 28% 与外置无关，是另一个原因」。全驻留后（miss=0）该 −28% 的一个已知来源（KV 流式相关成本）消失，而 prefill +3~6% 是赢面 |
| 三十四 | L1423–1475 | 采纳（基线登记） | 同日三次：prefill/TTFT ±1% 可当硬基线；decode 波动 2~13%，判为 adaptive 选深度不同 | OK 但被 §七十六/七十七 二次修正（真因是提前停止污染，见下） |
| **三十五** | **L1476–1527** | **关闭·不切换** | draft-suffix：64K +21%、128K −10%；理由「suffix 必须配 fixed window，要放弃 adaptive」 | **MIS** 被§三十六直接撤回：把 `--draft-window` 与 `--draft-depth` 当成一个参数（L1531「那个理由是错的」） |
| **三十六** | **L1528–1592** | **采纳·进生产** | window fixed + suffix + depth adaptive：64K 239.1→**330.8 (+38%)**、128K 300.0→314.7、250K 241→295.2、370K 203→260.0；TTFT 81.9→74.7 s；过 golden/NIAH 27/27 | **PREM-C/(e)** 生产形态从此为 `draft-window: fixed + draft-suffix on + draft-depth adaptive + spec 7`；12-16 drafter 换 DFlash2、12-28/29 又切 tree9@1.5→回 chain7，该组合是否仍是当前生产形态、suffix 是否仍在开，本段外需对账（brief §15） |
| 三十七 | L1593–1693 | 关闭×3 + OPEN | GDN 投影合并「不适用」（已 2 launch < Strata 4）；attention 掩码「不适用」（已是 `sel[max_tok,topk+1]` 行列表）；qsa_score 写 800 MB「前提不成立」（成本 ∝ ctx^0.52）；另否 LOOP 框架/`0854b488`/HC 融合 841 行/yield/TP | OK；末尾 L1689–1693「留下的一个问题：0.52 指数值得追」→ 由 §三十八接住并闭环 |
| 三十八 | L1694–1756 | 关闭 | grid 按**声明宽度** nb 算而真实块数 `nbs` 是 device 数据；空转只在短上下文（ctx 1.8K 档 qsa_score 共 4.4 ms = 全次 0.005%）；`RAD_QSA_WAVES` 512/256 → TTFT +1.2%/+2.5% 更慢 | OK 但见 (h)：94.97/96.07/97.31 s 是**当日另一冷热态**的 400K TTFT，与本节其它处 74.7 s 不可混用；探针与开关已还原（L1756） |
| **三十九** | **L1757–1859** | **关闭×2** | ① GDN+HC 融合：`R3DH_HCW_SKIP_Y` 实测省 19 ms，全融合合计 ≈33 ms/219 s = **0.015%**，不做；② `HC_WREAD_ROWS` 16→2048 融合生效但总时间 **+1.9%**（rows=2048 1940 vs 分开 1977 ms 内），已回退 | **MIS?/(d)** 「hc 的 19.6% 是 hyper-connection 架构固有成本，融合改不了它——能改的只有 `hc` 取值(4) 或让 `h` 变窄，那都是改模型」把两条**局部**否证推广为整族关闭；这正是 brief 点名的 §487 留给 hc 线的口子。**且从未在 12-17 全驻留（hc 12.3%）后复测** |
| **四十** | **L1860–1956** | **关闭×5（含一条条件性锁死）** | ① tree：`traversal` 对链 −2.6%（81.1→79.0），真树需 block drafter；② 验证内核：`ssm_inz` M=2→8 时间只涨 27%，24 MB 理论 26 µs vs 实测 395–513 µs = **15.3 倍空间**，但 split-K 破坏 bit-exact；③ GDN+HC（见§三十九）；④ CPU 专家重叠不适用（全驻留）；⑤ `draft-depth0` −9.8%/−14.3% 且与 `draft-depth adaptive` 互斥 | **FISH?（重要）** ②原文 L1935–1936：「**如果哪天允许「容差内而非 bit-exact」，split-K 是 decode 最大单项**」——这是一个明确留口、且门槛（契约）在后续 12 天里从未被重新讨论的赢面。①tree 的前提「MTP 只产链」在 12-16 DFlash2 之后**很可能已不成立**（§251/§417 出现过 tree9@1.5 生产切换），属典型 (c)+(e) |
| 四十一 | L1957–2034 | 关闭×3 | `moe_gemm_q` M 不进成本（spec1 vs 7：280/178 vs 261/169 µs）；`R3D_MOE_NT32` 64 vs 32 列 = 402.55 vs 401.01（0.4% 噪声内，**留在开关后默认 0**）；`hc_write_read` 只有两 launch，拆 normdec 上限 1.5%；并撤回「N=248320 到 753 GB/s / HBM 78%」（实为 w2a8 2-bit，121 MB/675 µs=188 GB/s） | **OPEN/(c)** NT32 开关留在仓库但从未在新前提/新协议（§五十三 1.17x 方差）下复测；「跳过 down 的测量失败」被记为印证而非缺陷（L2014–2016） |
| 四十二 | L2035–2098 | 关闭（定位不到） | `hbm_peak` 887 GB/s（96 blocks 即喂满）；`read_patterns` one-lane-row 435 vs row-sixteen 827（+90%），但**引擎里合并读两次都是 0%**；七个改法全无效（LDS staging 0%、寄存器预取 −5.2%、NT 交织 0%、WWAVES 0%、A/B 交换 −1.1%、scale 预加载 −2.6%、32 列 0.4%） | OK 诚实记录「价值是排除七个方向」；下一步明确要硬件计数器（本机无 rocprof）→ OPEN 工具缺口 |
| 四十三 | L2099–2161 | 关闭（并解上一节疑案） | `__clock64` 插桩：barrier 100 clk/3.5% 但 `full` 有 2 倍方差、有 barrier 的三个变体全不稳；`per_wave` 69–77 µs vs `full` 157–171 µs = 2.2×；但引擎内 `R3D_PWSTAGE` 交叉各五次 420.24/421.71 vs 413.29/422.52 = **+0.9% 无差异** | OK，并给出原因：`r = lane & 15`，8 wave 读同一批 16 行 → 去 barrier 同时引入 8 份冗余读，两者相抵；M=8 数学上填不满 8 wave 分工 |
| 四十四 | L2162–2207 | 关闭 | prefill `tile_kernel`：no_barrier 1.15×、one_barrier 1.08×、no_stage 1.80×；`gemm_nt_q N=12288 K=2048` 实测 527 GB/s（HBM 55%） | **(b) 候选** 「13% × 14.1% = 整体 1.8%，不值得动，且那个改动有破坏 bit-exact 风险」——1.8% 是**两个分项相乘的估算**，从未做真实 A/B；碰 3% 线以下按铁律属于「先测再算」缺口（不过这里结论是「不做」，风险较低） |
| **四十五** | **L2208–2279** | **采纳·生产变更（2.47×）** | 电源计划 平衡 中位 100.82（方差 1.7x）→ 高性能 260.68 / 249.60（方差 1.05x）；8K 复测 433.06 tps、哈希 `E7E46DAD1DEA982B` 逐字节一致 | OK（**本段唯一被反复确认的巨大收益**，AGENTS.md 列为铁律零）；但**其归因段错误**：L2225–2239 把 2.47× 归到 `kv_resolve` 走 `avx_kv_resolve` 的 CPU 全量校验扫描 → 由 §四十六 + §七十一 撤回。brief 已核实该教训本身仍成立（量的是全部 2129 个 libavx host op 串行总和） |
| **四十六** | **L2280–2332** | **关闭（撤回§45 归因）** | `avx_kv_resolve` 入口无条件标记在 400K **一个字没打** → 实跑 GPU `kv_resolve_i32`；阶段分解 sweep 56.1% / copy 27.9% / rest 16.0%（calls=200）；三方向全无效（int2 读 4% 噪声内、`kv-resident` 131072 反而 243.82→133.89 方差 3x、去全量扫描 247.96 vs 250.56 噪声内） | **MIS(自纠)+PREM-C** 结论 L2330–2332：「要降它只有一条路：减少 miss 数。而 miss 数由 ring/history 比值决定，**加大 ring 反而更慢。这条路到头了**」——§五十四 用新协议撤回其中「ring 翻倍 −40%」；而 §260 最终正是**沿 ring 方向**解决（`ring_blocks >= ctx_blocks` 即不流式，miss=0），说明「到头了」被后续事实推翻 |
| 四十七 | L2333–2364 | 采纳（协议） | 400K 测速一律**固定 nonce、五次中位**：FIXEDNONCE01 五次 253.90/241.70/243.97/244.19/245.15 = 1.05x；换 nonce 五次 2.7x | OK 方法学 |
| 四十八 | L2370–2413 | 采纳（发现） | `moe_gemm_q` 36 GB/s = 纯流式读 4%；`moe_probe` 同形状同 wave 561 GB/s → **15.6 倍形状内空间**；理论成本 11 µs vs 实测 224 µs | **MIS 已自纠** → §四十九撤回（探针读 4-bit 原始码，引擎要解码 IQR） |
| 四十九 | L2414–2464 | 采纳（撤回） | `dtype=i8a8h` 走 `r3dh_moe_gemm_iqr.hip`（38.7 KiB）**不是** `r3dh_moe_gemm_q.hip`（107 KiB）；`r3dh_rad_moe_gemm_w4a8i8` 只匹配 w4a8i8/w4a8i8h/w4nl64a8i8h/w4nl32a8i8h；「我在那个文件里加的计时一次都没执行」 | OK 撤回链干净；教训：一个 op 名下挂多个注册 |
| **五十** | **L2465–2509** | **关闭** | 入口标记 `[moe which] moe_gemm_iqr ENTERED (dtype=i8a8h)` 测死；`launch_form` 逐条件算出 decode 走 `R3DH_MOEIQR_GO(1u,4u,false,1u,1u)`，**KW=1 故 `if constexpr (KW>1u)` 的 `__syncthreads()` 根本不编译**；每 128-K unit ≈208 条指令（作者注释「about 300 vector instructions a unit and lane」） | **(d) 候选** 关闭理由「成本是 IQR 格式的解码代价……要动只有换码宽，而模型权重已是这个格式，改不了」只测了 decode 那条 `KW=1` 形式；prefill 走的 `wide_k` / `two` 形式（L611-614 另有两条）**本段从未测**。另 L2455 用 §十七 的「M 翻四倍时间不变」做了间接印证，属跨节引用 |
| **五十一** | **L2510–2565** | **采纳（工具）+ OPEN** | 新增 `RADIANCE_KERNEL_WHICH`（`engine_bringup.cpp` kernel selection 块之后）让引擎自报选中的 row；`gemm_nt_q` 同 op 名下不同声明实例走不同 kernel（IQR→`gemm_nt_q_iqr_m64` prio 60，普通 i8→`gemm_nt_q_i8a8_halo_m16` prio 70）；根因：L4456 只打印 `family=="attn"` | **OPEN** 结论末句 L2564–2565「**剩下真正值得看的是走 `gemm_nt_q_i8a8_halo_m16` 的那批 op（prio 70），以及 M>64 时的 `*_tiled` 行——它们解码的是普通 i8 块，没有 IQR 那层开销**」——本段内没有任何一节跟进这批 op |
| 五十二 | L2566–2615 | 采纳（权威画像） | `--profile-ops` 必须写在 YAML（命令行被拒）；400K decode 2487 ms：moe 19.7%/gemm_nt 18.0%/**kv_resolve 13.5%**/qsa_score 8.0%/attn 7.1%…；修正三个数（qsa_score 6.3→8.0%、attn 4.5→7.1%、hc_read 3.9→5.2%） | OK；并记录 profile 自身代价（开 profile 只有 79–87 tok/s，关是 244–250）→ 只能定位不能比较 |
| 五十三 | L2616–2655 | 采纳（协议） | **预热两次再测五次**：方差 2.27x→1.17x；根因是 `draft-suffix: on` 使每步成本依赖前一次请求留下的状态 | **OPEN/隐患** 同时承认「中位从 244.19 掉到 211.87，配置与电源都没变」→ 跨时间绝对值不可比；且首次请求可低到 62.11。协议此后被 §七十六/七十七 再修正两次 |
| **五十四** | **L2656–2699** | **采纳（撤回）+ 结论** | 新协议重验 `kv-resident` 65536 vs 131072：中位 219.89 vs 221.93，两组完全重叠 → **撤回 §四十六的 −40%**；miss 率 15.1%→13.5%（降 10.6%）而速度不变 → 推断「`kv_resolve` 的成本并不由 miss 数主导」 | **MIS?/(c) 关键** 该节把「ring 变大无效」升格为定论，并顺带宣布「之前所有『无收益』结论（`R3D_NT`/`R3D_WWAVES`/`R3D_SWAP_AB`/int2/per-wave staging）都值得重验，但因为 §五十一 确认它们作用的 kernel 不是 decode 走的那个，**所以重验也不会改变任何东西**」——这个"免重验"的推理链依赖 §五十一 的 kernel 归属判定；一旦生产形态变（DFlash2/2.13.0）该免除即失效，本段无复测。真正解法是 §260 的 `ring >= ctx_blocks`，与 §四十六「这条路到头了」相反 |
| **五十五** | **L2700–2762** | **关闭（无收益）+ OPEN** | `QSA_TRACE` 钉死几何 `M=4 nb=100355 n=128 heads=4 | tiles=6273 qt=1 tpw=4 gx=393 waves=1572`；读量修正（`bk` 一 block 一 128 维、四 head 共享 → 24.5 MB 不是 100 MB）= **53 GB/s**；理论 435 GB/s 下应 0.16 µs，实测 480.6 µs → **差 3000 倍，只有延迟能解释**；key 双缓冲 `kf_next`（+32 VGPR）实测中位 216.51 vs 基线 219.89 = −1.5% 噪声内，已回退 | **OPEN** 末句 L2761–2762「这一节把『53 GB/s 且串行』钉住了，但**没有解决它**。下一个该查的是 `tpw=4` 的四段之间为什么不能重叠——那需要看 grid 与 occupancy」→ §七十二 只排除了访问模式，occupancy 至今未查（本机无 rocprof） |
| **五十六** | **L2763–2794** | **关闭（无可用数据）+ OPEN 缺陷** | 先算生效性：`tpw = ceil(tiles*qt/kMxWavesTarget) = ceil(6273/4096)=2`，再 `max(2, kMxMinTiles)` → **下限只能上抬不能下压**；`QSA_TPW=4` 中位 214.64 vs §五十四 219.89 在 1.14x 方差下不可区分；`QSA_TPW=1` 第二个请求引擎不再响应，等 30 分钟后杀进程，后五次全无数 | **OPEN（缺陷未闭环）** 原文 L2787「**根因没查出来**」+ 猜测「更可能是长会话的某种状态问题」→ 与 §六十七 depth2 卡死同形，两处指向**同一个未登记的稳定性缺陷**，本段没有专节追查 |
| **五十七** | **L2795–2837** | **观察（未改）** | `ctx` 取 `a.seqused_k[seq]`（QSA 压到 512×4=2048），而 `splits=24` 按 `max_ctx=409600` 算 → `ntl=32`、`tps=2`、96/192 block 空退；4 MB/424.8 µs = **9.9 GB/s（卡的 1.1%）** | **OPEN** 末句 L2834–2837「下一步该做的是给这个 kernel 加 `__clock64` 阶段计时……**在拿到那个分解之前，任何改动都是猜**」→ §五十八/五十九 做了 splits 扫描但**始终没有做阶段分解** |
| 五十八 | L2838–2883 | 关闭（无通路） | 读 L557-620 确认预取（`GPREV`/`KST`/`BTS`）已存在；每 tile 两次 `__syncthreads`，`tps=2` → 每 block 只 4 次同步；`r3dh_decode_splits` L1291 `if (a->splits>0) return a->splits;` 而 libr3d `split_of()` 钉死返回 0 → 无覆盖通路 | **OPEN** L2880–2882「加一条通路（环境变量读进 `split_of`）是下一步，但那要先证明收益存在，而证明的方法又回到了『改一次测一次』」——自陈循环阻塞；§五十九 实际把通路加出来了（`ATTN_SPLITS`），所以这条 OPEN 由下一节闭环 |
| **五十九** | **L2884–2913** | **采纳（确认不动）+ 关闭假设** | `ATTN_SPLITS` 四档扫描（新协议 5 次中位）：12→210.48、16→218.74、**24→219.80**、32→206.88；哈希均 `B11D227540A27B8E`；「占用率不足」被否——`splits=32` 并行翻倍但**更慢 5.9%**，作者 `192/units` law 落在甜点上 | **PREM-C/(h)** 全部在**流式 400K、ctx=2048**下测；全驻留后 QSA 的 `seqused_k` 压缩与 `max_ctx` 错配是否仍存在从未复测。`ATTN_SPLITS` 环境变量**有意留在仓库**（L2911–2913）却无复测记录 → 模式 (c) 的「开关留着、判定死了」典型 |
| **六十** | **L2914–2953** | **关闭（未实测）** | `gdn_conv_recurrent_update_had` 400K 4.1%（118.4 µs×870）；作者设计注释三条（state 在寄存器、无跨 lane 归约、四 16-byte 访问）；Qwen4 实际 16 MB/118.4 µs = 142 GB/s，而 state 只 2 MB < 6 MB L2 →「142 GB/s 不是带宽上限，118.4 µs 里还有别的东西」 | **(b)+(f) 候选** 本节自陈「**没有改动，也没有拿到阶段分解**」，收尾判据是「**4.1% × 保守估计能省一半 = 2%**，而改它要动投机验证的状态管理」→ 用估算下的 2% 判负（碰 3% 线以内属违规）；且 12-17 画像 gdn 升到 **7.1%**，前提已变、从未复测 |
| **六十一** | **L2954–2994** | **关闭（未实测）** | `RADIANCE_KERNEL_WHICH` 确认走 `qsa_select_i32`（libgeneric prio 100）；`par_chunks`：`ceil(100355/4096)=25` 被 `kParWMax=16` 截 → grid `dim3(4×16)=64 blocks`，96 CU 上 67% 占用；算法不是 5 遍而是 2 遍全局（3.2 MB/213.5 µs = 15 GB/s） | **(b)+(f)** 「`kParWMax` 提到 32 会让 grid 128 blocks——但 67% 到 133% 超订，**收益不明**」「现有配置**看起来**已经在合理位置」→ 明确未测就关闭。12-17 后 qsa 家族合计 3.8%（画像变化），从未复测。末句「六十一节之后，400K decode 画像里占比超过 3% 的项**全部查过了**」是收口式强断言 |
| **六十二** | **L2995–3064** | **观察→疑点（后被推翻）** | prefill 画像 10044 ms：gemm_nt 24.6%、moe 24.6%、**attn 16.5%（1653 ms/320 calls/5165 µs）**、hc_read 11.7%、hc_write 7.1%；推断 prefill attention 扫完整历史（400 MB → 81 GB/s），而 QSA score/select 各跑 330 次与 attn 320 次一一对应 | **MIS 已自纠** 被§六十三 `QSA_USE_TRACE` 推翻。同时本节末 L3042–3044 算出「若 prefill attn 能用上 topk，5165→52 µs，**prefill 快 16%**」——这个 16% 的赢面在 §六十三 证明「本来就用上了」之后**没有留下任何替代赢面记录**，本节追加的 dense/sparse 阈值账（L3049–3064，`budget=2048`、只有 i=0,1 时 `ctx<2051`）自陈「这一节到此为止，没有结论」→ **OPEN 交§六十三闭环，但「阈值该不该是 2051」这一支从未回** |
| 六十三 | L3065–3105 | 采纳（撤回上一节） | `QSA_USE_TRACE` 输出**全部 `kQsaSelect`**（`reach=403182 >> exact_to=2051`）→ sparse 确被使用；重算：KV 1.2 GB/1653 ms = **0.8 GB/s**、算力 6.7 TFLOP/1653 ms = **4.05 TFLOPS（峰值 6.6%）** | OK 两维度都远低于上限，「既不是带宽也不是算力」；方法学收获（arch/ 是独立 DLL `radiance_home/architectures/qwen4exp_fp8.dll`，验证方法是扫 exe/dll 找 trace 字符串）值得保留 |
| **六十四** | **L3106–3148** | **关闭** | `kQsaRows = 256`（`rad_block_attn_gated_q.h` L97-105）作者已算过 scratch（32 MiB@256 行 vs 253 MiB@2048 行）与 launch 数；320 calls / 399072 tok = 1247 tok/call → 确是批处理；撤回 §六十三「逐 token」推断，实际批量 32（§六十九） | **OPEN(工具)** 「**这一节之后，prefill 的 attention 没有已知的可提取空间**……4.05 TFLOPS 是这个形状在这张卡上的实际水平，而定位它需要本机没有的 profiler」→ 以「无工具」收口整个 attn-prefill 族（(d) 族级关闭 + (c) 从未在后续前提下复测） |
| **六十五** | **L3149–3179** | **关闭（参数不用动）** | `num-speculative-tokens` 3/5/7/11 四组中位 216.39/209.75/214.49/211.80，跨度 3.2% ≈ 方差，哈希同 `B11D227540A27B8E`；判据 `draft_depth.h`：round j 跑 iff `j<=max and (j<=min or conf(j-1-lag)>=stop)`，`stop=0.850` | **PREM-C/(e)** 「上限不是瓶颈，决定深度的是 0.850 门槛」建立在 **MTP + adaptive** 上；12-16 DFlash2 后 `depth_cfg_.max = min(drafter_.depth, couple_planes_)`（AGENTS.md）——drafter 深度本身就是硬上限，此时「上限不影响」需要重估。**且 L3176–3177 明确留口**：「调 `stop` 门槛是另一件事……需要单独一轮（而且要验证 8K 哈希不变）」→ **本段无该轮** |
| 六十六 | L3180–3225 | 关闭×2 | `BRILLIANCE_PRIORITY` above→high 中位 219.80→**200.80（−8.6%）**，PriorityClass 已确认真的变了；`BRILLIANCE_CPUS=l3:0` 显示 Ryzen 7 8845H 只有一个 16 MiB L3 域，`vcache` 与它相同 | OK（配置类排除，实测）；附带硬约束登记：**主机内存预算 20.86 GiB，进程最多 pin 11.15 GiB**（13.15 GiB shared-memory budget / 1 device − 2.00 GiB）——与 §二十七「装不下 19 GB」呼应；另确认集显 780M 已被 `HIP_VISIBLE_DEVICES=0` 隐藏 |
| **六十七** | **L3226–3260** | **采纳（确认保持）+ OPEN 缺陷** | `plan.cpp` L9-18：`BRILLIANCE_KVDEPTH` 有效，`kMaxStageDepth=4`（`plan.h` L29）即上限；`kv_pool_bytes = max(ring, context_blocks*layer_bytes_per_block*stripes)`，日志 `stage 102400 blocks (one layer)` 证明 depth4 未挤压 KV 池；depth4 中位 220.43 | **OPEN（第二次出现同一缺陷）** depth2 那组第二个请求卡死，与 §五十六 `QSA_TPW=1` 「**一模一样**」：第一个请求有 `done`，第二个打出 `completion from ...` 后无 `done`，CPU 时间不再增长。原文 L2351–2352「**根因不在这两个参数里，而在长会话的某个状态上**」→ 两处观察、零次追查。L2359–2360 用「4 是上限、VRAM 没挤压」结束对 depth 1/3 的调查（未测，属可接受的边界理由） |
| 六十八 | L3261–3296 | 观察（自伤）+ OPEN | 在 `decode_launch`（`r3d_attn_decode_h256.hip` L1468）读 `a->seqused_k[0]` → `Exception Code: 0xC0000005`，栈 `#0 r3d_rad_attn_qrow_decode_h256_gqa2_i8 → #1 r3d_rad_attn_decode_ghq_h256_gqa8_i4r → #4 pp_issue qwen4exp_fp8.cpp:106 → #7 qwen4exp_fp8::step_serial:2662`；回退后 192.94 tok/s 正常 | OK 教训成立（launcher 里只能读 host 侧参数）；但 L2993–2996「**那个矛盾还在**」→ 由 §六十九 闭环 |
| **六十九** | **L3297–3340** | **采纳（口径铁律）** | `Ctx::dump_profile`（`core/runtime/ctx.cpp` L958-1005）的 `prof_calls_` 按**声明序号**索引，一个声明一行；`attn_paged_gate_had_quant` 有 40 个声明实例 → 320 calls/8 chunk = 40/层；反推每 call ≈32 行 = `q_len=4`，而 profile 印 `q_len=1` 是 `C_LE("q_len",8)` 的下界 | OK（brief 已列为铁律：profile 几何字段是声明值非运行值）；但**它同时废掉了 §六十二–§六十八 全部基于几何列的推断**，而 §六十四 的 4.05 TFLOPS、§五十五的 53 GB/s 等**由这些几何算出的数字并未逐节重算** → 残留 (h) 口径风险 |
| **七十** | **L3341–3380** | **关闭 + 采纳（口径修正）** | `HC_WREAD_ROWS` 16 vs 2048：prefill 91127 vs 91046 ms（**差 0.09%**）、tps 240.64 vs 245.64、哈希同 `7F8A42F3A3D8198F` → 无收益已回退；**口径发现**：`v400k` 那次 `prompt=399086 (cache 397312)` ttft 0.76 s，而 `cache 0` 是 91 s，「400K prefill 约 20171 ms」是**部分命中** | **MIS(自纠)+(h) 重要** 本节承认此前多节的「400K prefill」基准混用三种 cache 态（0 / 397312 / 20171 ms 对应的那次部分命中），且**前缀 nonce 会让缓存全失效**（每次多付 91 s）→ 回溯污染 §一/§七/§十一 的「400K 88.8 s → 75.3 s」折算链条。§六十九的「MIS?」标记与本节共同构成本段的 (h) 主证据 |
| 七十一 | L3381–3418 | 采纳（撤回链终结） | `RADIANCE_KERNEL_WHICH` 输出 `kv_resolve M<=2048 (op #118) dev -> kv_resolve_i32 (libgeneric, prio 100) | host -> avx_kv_resolve`；`gen_kv_resolve.hip` 头两段原文「**nothing it does is sized by `blocks`**……sweep visits about one slot a miss, since each launch halves the counters it passes」 | OK 撤回链干净（§四十五 归因 → §四十六 打标 → §七十一 机制）。并据此判 §四十六/五十四/五十五 三个方向「针对的是一处不存在的工作」 |
| 七十二 | L3419–3467 | 采纳（探针资产）+ OPEN | `random_pages.hip` 第一版 24 MB×30 次全超 887（被 6 MB L2 接住）→ 作废；第二版 512 MB 每轮换偏移：seq/stride16/stride1k = **685.5/690.7/689.5 GB/s**，`shuffled` 6295 GB/s 判无效（落回已读页） | OK 结论「53 GB/s 不是访问模式上限，差 13 倍」成立；OPEN 同 §五十五：「剩下解释只有 occupancy 或 `pg_next` 间接寻址依赖链——**而这两者都需要 occupancy 与 warp stall 计数，本机没有**」。编译要 `-x hip`、三条路径（`--rocm-path`/`--rocm-device-lib-path`/`-I.../include`）已登记 |
| 七十三 | L3469–3530 | 采纳（假说）→ 立即撤回 | 「400K 比 8K 慢 2 倍源于 6 MB L2 被 KV 挤出」，按权重字节数分组给出 6.76/6.60/6.16/5.95x vs 0.95/0.97/0.67x 的"整齐规律" | **MIS 已自纠**（§七十四）：那是 `us/call` 跨上下文比较 |
| 七十四 | L3531–3573 | 采纳（撤回+正确口径） | 两 op 的 `calls` 比值同为 3.46x（65→225）而 `prof_every=32`（`core/engine.cpp` L3087）下 8K 只 2 个快照、400K 有 7 个 → **`us/call` 不能跨上下文比较**；改每步口径：8K 45.5 ms/步 vs 400K 77.7 ms/步 = **1.71x**；moe 1.22x、gemm_nt 1.25x、`kv_resolve` 5.09x、`qsa_score` 6.84x | OK（brief 已列为铁律案例）；保留结论「400K 的差距主要来自它自己的历史长度，不是 L2 竞争」——**注意该结论依赖 §七十五 的 miss/sweep 账，而 §七十五 自陈未重打点** |
| **七十五** | **L3574–3611** | **观察（未闭环）** | 按步口径下 `kv_resolve` 5.09x 而 **miss 涨 11.7x**（8K 155/步 → 400K 1810/步，lookups 只 1.30x）；用 kernel 自己的 1 µs/事务对账 → copy 400K 只占 **17.3%**（1.81 ms/步），**与 §四十六 的 27.9% 不符**；剩 8.7 ms 是 sweep | **OPEN** 原文 L3604–3605：「**第四十六节那个『sweep 56.1% / copy 27.9%』的分解是在另一组形状下测的……400K 的分解需要重新打点，而这一节没有做**」→ 两个内部矛盾数字（27.9% vs 17.3%）并存到段末未闭环；结论 L3610–3611「miss 数不是这个 op 的成本驱动量」与 §四十六「要降它只有减少 miss 数」**直接冲突**，两节都留在文档里 |
| **七十六** | **L3612–3644** | **观察（基线判偏低）** | 目标协议（200 token、不带 nonce、cache 命中）两次各五发：126.81/207.04/102.32/254.89/257.29 与 263.78/34.02/104.19/…/327.43 → **250.56 可复现但非稳态**；八次 200-token 跨度 **3.1 倍**；归因 `draft-depth: adaptive` 运行状态；发现 `n=4` 提前停止给出 34 tok/s 假低值 | **MIS 部分被§七十七撤回**（方差归因错）；但**协议改进可信并已采纳**：必须检查 `predicted_n`，`n` 远小于 `max_tokens` 的那次丢弃 |
| 七十七 | L3645–3690 | 采纳（撤回+协议定稿） | 并排 tok/s 与 miss 增量：`n=4` 之后 1–2 次被拖慢（run2→run3/4 掉到 101；run6→run7 掉到 227）；只取未污染的 run5/7/8/9/10 = 227/284/300/323/326 中位 **300**、方差 **1.44x** | OK 撤回链（3.1x→1.44x）自洽；结论「**目标的基线 250.56 偏低**」+ 四步协议（200 token、丢 EOS、丢紧随 1-2 次、取中位）——**但该协议要求「不带 nonce 让前缀缓存命中」，与 §四十七「固定 nonce」直接对立**，两者适用面在段末未统一（(h) 口径冲突，见「发现」H-4） |
| **七十八** | L3688–3727 | **采纳（撤回§77 归因）+ OPEN** | 三候选逐一实测关闭：`draft-suffix: off` 后 `n=4` 提前停止消失但**双峰还在**（低态 106.47/105.77/106.84/108.74/132.86，高态 237.78/238.40/239.12/242.13/302.69 = **2.26 倍**）；**高态 miss 反而更多**（+3641/+4100/+3988/+5141/+841 vs 低态 +2150/+365/+948/+1187/+1151）→ 撤回 §七十七「miss 越多越慢」；`draft-depth: fixed` 双峰变**三峰**（50.62(n=13)/66.33/68.35/72.68/75.29/79.24 对 199.07/210.99/212.78）中位从 240 掉到 **79.24、方差 4.2x** | **MIS(自纠)+OPEN** L3722–3723「生产配置的方差不是 1.4x，而是 **2.3x 的双峰**，而第七十七节的『1.44x』只是某一小段连续运行恰好落在高态上」；L3725–3727「要真正定位它需要每步的 draft 接受率与 verify 行数——**引擎没有把这两个数打进日志**，而加日志要动投机调度的代码」→ 见 F-7 |
| **七十九** | L3728–3768 | **观察（定位一半）** | `RADIANCE_LOG_STEPS`（`core/engine.cpp` L2794-2812）暴露每步 `n_tok`：分布 `{3: 2, 4: 221, 8: 47}`；按请求切分——run1 29 步（23 步为 8）mean 7.10 / 257.30 tps，**run3 101 步全是 4 = mean 4.00 / 105.10 tps**，run4 103 步全 4 = 102.80；200 token 用 29 步（6.9 tok/步）对 101 步（2.0 tok/步）；`draft-hybrid: off` 的 n_tok 分布与生产**逐字相同** `{3:2, 4:221, 8:47}` mean 4.69 | **OPEN** L3765–3768「`temperature=0` 下内容确定，理论上 draft 提案也该确定——但 `n_tok` 序列在两次运行间不同，说明 draft 头输出**不完全可复现**（浮点归约顺序，或 adaptive 的 `conf` 依赖前一步状态）。继续往下需要每步的 `conf` 值与 draft 头的 top 概率，**引擎没有记录这两个数**」→ §八十 接住 |
| **八十** | L3769–3811 | **无结论（零数据）** | trace 加在 `core/sched/draft_depth.h` 的 `draft_depth_go` 里 `go = r->conf >= c.stop` 旁边：**编译通过、`[draft conf]` 确认在二进制里、请求正常完成（256.16 / 34.29 / 104.46），但一条输出都没有**。追调用点 `core/engine_draft.cpp` L846-854 后给出两个候选：① L189 `if (r->done || j != r->depth + 1) return false;` 在 else 之前返回；② `depth_load_step_` 其实为 true（走 `draft_depth_go_load` → `draft_depth_cal` 标定表，**不是 `conf >= stop`**） | **OPEN** L3807–3811「trace 加对了位置，但没触发；**两种可能的解释都没确认**……下一轮该先查 `depth_cfg_.load` 的默认值与 `depth_load_step_` 在单序列时的取值——那是一个读配置的事，不需要再编译」→ §八十一 用 `load_step=0 load=0 from=5` 的 trace 直接闭环（两条候选都被排除，真因是第三个：lawless） |
| **八十一** | L3812–3847 | **采纳（真因确诊）** | trace 提到 `engine_draft.cpp` L846 循环入口，打出 `rd=2/3/4 n=1 need=0/1/2 load_step=0 load=0 from=5 row0 depth=1/2/3 seen=0/1/2 **conf=1.000000** done=0 **lawless=1**`；机制 `draft_depth_go` L189 `else if (r->lawless) go = j <= (c.lawless > 0 ? c.lawless : 1);`，**`c.lawless` 默认 3** → `rd=4` 时 `4<=3` false → `n_tok = 1+3 = 4`；常量 `core/sched/draft_depth.h` L61 `DraftDepthCfg::lawless = 3` | **MIS(被§八十六部分撤回)+FISH** L3835–3837 已自陈矛盾：「`temperature=0` 让请求变成 greedy，**按说每个请求都该 lawless、都该 4。但实测两种都有**」⇒ lawless 不只由 temperature 决定。L3845–3847 留下本段最响的赢面承诺：「**`c.lawless=3` 是可以调的**……如果把它提到 7，lawless 请求就能满展开，**106 tok/s 那一支可能直接翻倍**。这是下一轮该做的第一件事——一个配置项，不是改代码」→ §八十二 证否（见 M-4） |
| **八十二** | L3848–3880 | **关闭·回退** | 参数化成 `LAWLESS_DEPTH` 测 3/7：depth3 中位 **262.41**（262.4/105.1/103.2/291.4/229.0/304.8）哈希 `E1AFF999D66AEB7C`；depth7 中位 **75.62**（66.9/75.6/212.1/68.6/79.8/72.9/212.9）哈希 `276EE8A5AB2A67B7` → **慢 3.5 倍且输出哈希变了** | **OK（本段最硬的一次证否）** L3880「三十九轮里第一次有改动被**明确证否**而不是『测不出差异』，这比前面那些噪声内的结论更硬」；L3868–3873「`temperature=0` 时输出本该确定，所以 lawless 深度不只是性能参数，**它影响结果**……这个常量不能为了速度去动」。**但只测了 3 与 7，未扫 4/5/6，且 L3850 把定义点写成 `engine_draft.cpp` L215**（见 M-4/H-1）；低态 103–105 照样出现在 depth3 组里 ⇒ **双峰仍未解释** |
| **八十三** | L3881–3922 | **采纳（判据）** | 算式：40 层 / 35B 总 / 3B 激活 / 权重 39.8 GB；399072 token ÷ 91 s（cache 0 全量）× 2×3e9 = 2394 TFLOP → **26.31 TFLOPS = bf16 WMMA 峰值 61.4 的 42.9%**；带宽旁证「320 chunk × 1.4 GB = 0.48 TB / 91 s = 5.3 GB/s = HBM 0.6%」 | **(b)+被§八十四修数字** 第二条推论是**族级封口令**：「attention 的 4.05 TFLOPS 不是主要问题……**第四十七到六十四节在它身上花的功夫，收益上限就是这个比例**」（L3902–3904）；末段「经验上 MoE 推理能到 50-60%，所以理论上限约 1.2-1.4 倍（91 s 降到 65-76 s）」是**经验估算非实测**；L3916–3917 的 scratch 旁证标注「第二十三节」，实际出自**第六十四节** L3110–3115 → 跨节引用行号错（H-1） |
| **八十四** | L3923–3961 | **采纳（口径修正）** | ① chunk 是 **2048** 不是 1247——`RADIANCE_LOG_STEPS` 实际步序 `step 0/1/2 prefill n_seq=1 n_tok=2048 [0] slot=0 q=2048 ctx=0/2048/4096`，399072/2048 = **195 chunk**，§八十三 的「320 批」是从 profile `calls` 反推的；② profile 是**每 32 步的增量**而 prefill 段有 160 步（`p400k2.log` 七个快照在行 300/1386/2472/3558/4644/5730/6821，前六个都在第一个请求 95.40 s 的 prefill 内）→ **320 calls = 32 步累计 = 10 calls/步**；attention 只有 **11 个 QSA 层**（日志 `kv: KV layer bundles 11/30/30/11/1/1/11`） | **MIS(自纠)+影响面大** L3925「**第 62 到 83 节所有 prefill 数字都基于「第一个快照区间」**」⇒ §六十二 attn 16.5%、§六十三 4.05 TFLOPS、§六十四 1247 tok/call 口径全部需重读；26.31 TFLOPS 因只依赖 token 数与墙钟**站得住**，重算带宽旁证 195×1.4 GB / 91 s = 3.0 GB/s（HBM 0.3%），「算力才是约束」不变；L3950–3952 承认「`n_tok=2048`、`q_len<=8`、`kQsaRows=256` 之间的关系我仍然没算通」→ §八十五 闭环 |
| **八十五** | L3962–4009 | **采纳（机制确诊）** | `ATTN_GRID_TRACE` 打在 `decode_launch`（**只读 host 侧参数**，遵守 §六十八 教训）：`[attn grid] q_len=1 rows=8 num_seqs=2048 kv_heads=2 splits=1 grid=(1,2,2048)=4096 blocks`；`num_seqs=1770 → (1,2,1770)=3540`；**decode `num_seqs=1 splits=96 grid=(96,2,1)=192`**；verify `num_seqs=4 splits=24 grid=(24,2,4)=192` ⇒ prefill 把 2048 token 当 **2048 个序列各 1 行**；`r3dh_decode_splits` L1291-1302 `units=max(1, kv_heads*num_seqs)`，prefill `units=4096` → `s=192/4096=0` 被 `if (s<1) s=1` 抬到 1；按实际 grid 重算 `34.4 GFLOP / 5140 us = 6.7 TFLOPS` = 峰值 11%；负载不均（ctx 0..2047，32 倍）被 42.7 blocks/CU 摊掉 | **MIS?（连带§五十七/五十八/五十九，见 F-6/M-2）** L4008「**`kv_heads=2` 这个数之前所有涉及 attention 的推算都错了**（我一直在用 gqa=8 或 kv_heads=8）」，而 §五十七/五十八 的整条推理建立在「`(splits, kv_heads, num_seqs)=(24,8,1)=192`、`units = kv_heads × num_seqs = 8`、`ntl=32`、`tps=ceil(32/24)=2`」上（§五十八 L2871 原文）。按真值 `units=2×1=2` → law 应为 **96**（与 trace 吻合）⇒ **§五十九「24 是作者 law、落在甜点上」的机制解释失效**，而那三节判定文字未做任何更正。另 L4003–4004「找到了 `splits=1` 的机制，但没能证明它是那 11% 的原因」剩 occupancy/warp stall 需 profiler → F-4 |
| **八十六** | L4010–4048 | **采纳（撤回§81 普适性）** | 三种 `temperature` 写法各一次（显式 temp=0 → 228.99 tok/s；不传 → 233.24；temp=0.001 → 194.92，均 n=100）得**完全不同**的 n_tok 分布 `{2: 1, 3: 10, 4: 9, 5: 1, 8: 33}` mean **6.24**，三次都在高态；`mode` 来源 `engine_draft.cpp` L829 `couple_draw_stage_[i].mode != 1`，定义在 `abi/rad_spechub.h` L24「mode 1 samples x~Q; 0 keeps the greedy」；`couple_draw_stage_` 是**设备侧回读**（`rad_dev_alloc(..., RAD_MEM_HOST_PINNED)` 后由 advance 写），**本节没找到写入点** | **MIS(自纠)+OPEN** L4038–4039「第八十一节那个『全程 4』不是这个配置的常态，而是某些运行的形态」；L4041–4042「**未确认：什么把运行推到『全程 4』**」→ §八十七 接住；L4046–4048「低态与高态差 **2.3 倍，而它不由请求参数决定**……任何『改动前后对比』如果两边落在不同的运行形态上，**结论就是反的**。**第 77 节那个『1.44x 方差』是这个切换的偶然结果，不是稳定的协议**」→ F-7 的核心证据 |
| **八十七** | L4049–4086 | **采纳（链条闭合）→ 被§八十八撤回** | 完整链：`core/rad_core.h` L1026 `bool greedy() const { return top_k == 1 || temp <= 0.0f; }` → `core/sched/mtp_couple_plan.h` L41 `e.req->sp.greedy() ? 0u : 1u`（=mode）→ `core/engine_draft.cpp` L829 `lawless = (couple_draw_stage_[i].mode != 1)` → `core/engine_draft.cpp` L215 `lawless = depth_block_ ? max : min(3, max)` → `plugin/spechub/spechub.hip` L440 `if (d.mode != 1) { ... greedy 路径 ... }` | **MIS 已自纠**，但留下一个**未被接管的反证**：显式 `top_k=1`+`temp=0` 两条件都满足，n_tok 仍是 `{3: 4, 4: 97, 8: 24}`（24 步为 8），tok/s 231.70/113.88/216.86/106.52 双峰还在 → §八十七 的解释「同一请求内 mode 会变」被 §八十八 `mode 分布 {0: 81}` 否掉。**链条本身（greedy→mode=0→lawless→深度 3）是本段唯一给出机制的一支，但只能解释「为什么存在 4 这一支」，不能解释「同参数下整条请求在高/低态间切换」** |
| **八十八** | L4087–4128 | **采纳（撤回§87）+ 重大 OPEN** | `MODE_TRACE` 打在 `engine_draft.cpp` L829 之前，`top_k=1`+`temperature=0` 跑三次：`mode 分布: {0: 81}`、`n 分布: {1: 81}` → **81 条全 mode=0，无一条 1**；tok/s 仍 232.48 / 114.22 / 221.95 ⇒「mode 恒定、lawless 恒定、深度恒为 3，而双峰与它们无关」；顺带发现真实低效：`plugin/spechub/spechub.hip` L440-447 greedy 路径**整个 block 只有 `tid == 0` 干活、`steps` 轮串行**（采样路径 L449 之后用 `kDfThreads` 并行） | **OPEN（本段最重的未闭环）** L4119–4123「四十轮之后，双峰的候选全部排除了：suffix、adaptive depth、hybrid、miss 数、lawless 深度、mode——**六个候选，全部实测排除。而它仍然存在**。这说明它在更下面：host 侧的调度、GPU 的时钟状态、或者内存的某种抖动，而这三者都需要『每步的墙钟分解』才能分开——**引擎没有那个日志，加它要改调度循环**」→ §八十九 修第七个候选 |
| **八十九** | L4129–4170 | **关闭·回退** | 按 §八十八 修 greedy 路径：`- if (tid == 0) for (l = 0; l < steps; ++l) rad_dflash_couple_step(..., tok[l], st0 + l*st_round);` → `+ for (int64_t l = tid; l < steps; l += kDfThreads) ...`；依据 `abi/rad_spechub.h` L354-358 `if (d.mode != 1) { s->status = 0; s->x = greedy_x; return greedy_x; }`（第 l 轮只碰 `st0 + l*st_round` 与 `tok[l]`，轮次间无依赖）；A/B 各 14 次、丢弃 `n<200`：baseline_serial **230.26**（101.0-333.6，11 有效，6 高态）vs parallel **228.00**（100.4-328.4，11 有效，6 高态）→ 无差异，已回退；8K 哈希 `E7E46DAD1DEA982B`、1516 字符、430.83 tok/s | **OK（A/B 最严谨的一节：14 次、丢 EOS、比高态计数）** 但是**第 7 个被排除的双峰候选，双峰仍未解释**；「无差异」的解释（`steps=3`，mode 0 只写两字段就返回，开销可忽略）本身是**推断非测量**——全程没有一次 profile 说明这条路径占多少 |

## 发现（FISH-CANDIDATE）

**F-1 · 全驻留后「物理下限」判定的载体整体消失 —— 从未在新前提下复测**
`§十五 (L445–494)` + `§十二 (L363–369)` + `§二十一 (L701–712)` + `§十四 (L431–444)`。
判据链：首两层 `kv_store_streamed` 各等 23 ms（#120 23,164 µs / #1387 23,352 µs）= 本 chunk KV 从 host mirror 搬 VRAM 的传输时间 → KVPRIME 提前发起无效（→23,108 / →23,294 µs，−0.2%）→「这是物理下限，不是实现缺陷」→「剩余约 3.7 s × 2 层」→ §十四 汇总为「等待 16.3 s」并写进「每一项都已有实测依据说明它到了当前实现的极限」。
这 **8.01 s（depth-4 后 370K 的约 10%）** 的成本项，载体是**流式 stage 本身**。12-17 §260 令 `plan.h:84` 的 `ring_blocks >= ctx_blocks` 生效（`kv-resident: 409600`），`/metrics` 确认 `kv_stream_misses_total 0`——被判定为「物理下限」的那条搬运路径在 decode 侧已不存在，**在 prefill 侧是否仍走 stage 从未复测**。同节 L492「前者要改 chunk 大小（4096 已实测 OOM）」引用 §三十，而 §三十 的 OOM 建立在 **24 GB 固定 pagefile** 上，同节自己的收获第 4 条已把它改成 36 GB —— **该引用与本节自己的结论互斥**。
最小复测：生产 `exp29-prod400k.ps1` + `_kvall.yaml` 下开 `profile-ops: true`，只看 `kv_store_streamed` 逐层 wait（370K/400K，热态 n=3）。若 23 ms×2 已消失，把 §十五/§二十一/§十四 三处标为「流式时代判定，已失效」。

**F-2 · 200K 配置的 decode −28% 从未做剖面，而它的 prefill 是已量到的赢面**
`§三十三 (L1356–1422)`，尤其 L1405–1409 与 L1420–1422。
200K / chunk 4096 是**四条路线里唯一同时做到 chunk 4096 与专家全驻留**的配置（`experts 15.54 GiB (94%)`、`pinned pool 0 B`、VRAM 21.87 GiB、golden 393/393/393），prefill **64K +3.4%（6,128 vs 5,929）、128K +5.6%（5,966 vs 5,651）反超生产**；decode −28%（268.8）/−12%（267.2）。四个假说逐个实测否掉（外置 0 个 → 268.8；200K/2048 更低 244.7；`draft-window: fixed`+spec7 更慢 226.6；`kv-resident: 131072` 噪声内 249.2）。原文：**「在没有剖面证据前，不应给这个现象编一个解释。记在这里，留给下一次」**，并补一句**「这 28% 与外置无关，是另一个原因」**。
为什么是漏网之鱼：本段唯一「赢面已量到、代价未定因、作者明确挂起」的方向；而挂起理由在 12-17 后部分自动失效——miss 类成本归零，四个候选里外置与 kv-resident 已排除，剩下唯一未查的 `--max-model-len` 本身恰是 §260 改变的变量。
最小复测：`_kvall.yaml` 派生 200K/4096 与 409K/2048 各一次 `--profile-ops` decode 快照差分（12 步），**只比 ms/step 的 op 分解**，不看 tok/s（§七十八/八十六 已证 2.3x 双峰）。若 −28% 消失，prefill +3~6% 直接可取。

**F-3 · split-K 的 15.3 倍空间被契约一次性锁死，条件从未被重新讨论**
`§四十 (L1902–1936)`。实测：`ssm_inz`（N=12288 K=2048）spec1/M=2 → 403 µs、0.25 TOPS、62 GB/s（HBM 7%）；spec3/M=4 → 395 µs、64 GB/s；spec7/M=8 → **513 µs、49 GB/s**。「M 翻 4 倍时间只涨 27%」⇒ 瓶颈是读 24 MB 权重；24 MB @ 960 GB/s = 26 µs，实测 395–513 µs = **慢 15.3 倍**。根因 `n0 = blockIdx.x * kWaves * 16 + wave * 16 + r` ⇒ wave 总数恒为 `N/16 = 768`，96 CU × 4 SIMD = 384 槽 → **2 waves/SIMD**（gfx11 支持 8–16）；提高 `kWaves` 不改总数，**只有 split-K 能增加**。而 `r3d_gemm_i8a8.hip` 契约原文：「the group term is `acc += (sub * a_scale) * b_scale` in f32, **in ascending group order**, then one bf16 store … the row is **bit-identical** to libref's `quant_dot`」+ L125-130 连 FMA 都禁（"never a v_fmac … lands about half the launches of a model one bf16 step from quant_dot at their worst element"）。
留口原文（L1935–1936）：**「这条不是『不值得』，是『当前契约下不可行』。如果哪天允许『容差内而非 bit-exact』，split-K 是 decode 最大单项（`gemm_nt_q` 占 22.2%，其中 `ssm_inz` 最大）」**。12 天内无任何一节重开该前提；12-17 画像 `gemm_nt_q` = **21.3%**、moe = **24.0%**（合计 45.3%），落点不但未消失还更集中。
最小复测：先用 `RADIANCE_KERNEL_WHICH`（§五十一 留的工具）确认 decode 各 band 实际 kernel 与 M 分布，再在 `kbench --op gemm_nt_q`（417/417 门禁）下跑一版 split-K 原型，只报 worst rel_l2 与 µs/call，**不下判级**；把「是否允许容差」交回用户，而不是让 §四十 的常量假设继续默认生效。

**F-4 · 「本机没有 profiler」被当成六条线的共同终点，但工具缺口从未复核**
`§十八 (L615)`、`§二十五 (L859–860)`、`§三十八 (L1752–1754)`、`§四十二 (L2097–2098)`、`§六十四 (L3136–3148)`、`§七十二 (L3455–3457)`、`§八十五 (L4003–4004)`。
反复出现同一句：「需要 ncu/rocprof 的细粒度计数器，本机没有装」/「ROCm 6.4 只装了 hipInfo，rocprof/rocprofv3/omniperf 都没有」/「rocprofiler-sdk 的 Windows 版只存在于未合入的 PR（`counters/` 仍是 stub）」。
**该前提 12 天内从未复核**：rocprofiler-sdk 的 Windows PR 状态没查；`omniperf` 能否装没查；`RAD_KV_PROBE`（§260 用过，能出四段计时）与 `__clock64` 插桩能否覆盖 occupancy/stall 类问题也没试。而 **§四十六 正是用插桩（不是 profiler）拿到了 56.1/27.9/16.0 的三段分解**，§四十三 同样拿到 stage_a 26.9% / barrier 3.5% / weights+WMMA 57.7% / fold 11.9%，并据此解开了 §四十一 遗留的「探针 435 vs 引擎 170 差 2.6 倍」悬案 —— 说明「必须 profiler」至少在阶段占比类问题上已被自己的后文证伪。
最小复测：(1) 查一次 rocprofiler-sdk Windows 现状；(2) 把 §四十六 的「无 barrier、只由线程 0 读」`KV_TICK` 模板移植进 `qsa_score_mx_kernel` 与 `attn_decode_ghq_h256_gqa8_bs4_i4r`，各拿一次阶段分解。这直接决定 F-5/F-6/§五十五/§七十二 是真「到头」还是「没工具所以停」。

**F-5 · qsa_score 族：探针上限 690 GB/s vs 引擎 53 GB/s = 13 倍，三候选排除后停在「需要 profiler」**
`§五十五 (L2700–2762)`、`§七十二 (L3419–3467)`、`§十九/二十一/二十五`。
几何已钉死：`M=4 nb=100355 n=128 heads=4 | tiles=6273 qt=1 tpw=4 gx=393 waves=1572`；读量修正（`qsa_block_key` 一 block 一 128 维、四 head 共享 ⇒ 24.5 MB，**不是先前算的 100 MB**）⇒ **24.5 MB / 480.6 µs = 53 GB/s**；理论 435 GB/s 下 16 KB/wave ÷ 435 GB/s × 4.1 轮 = **0.16 µs，实测 480.6 µs，差 3000 倍**。已排除三条：key 双缓冲 `kf_next[kMxKS]`(+32 VGPR) → 中位 216.51 vs 基线 219.89 = **−1.5% 噪声内，已回退**；`kMxMinTiles` 下限（§五十六 算式证明**只能上抬不能下压**：`tpw = ceil(6273/4096) = 2`，`max(2, 1) = 2` 不生效）；访问模式本身（§七十二 `random_pages.hip` 512 MB 每轮换偏移 → seq/stride16/stride1k = **685.5/690.7/689.5 GB/s**，lane 间距几乎不影响；第一版 24 MB×30 次全超 887 已判为 L2 命中而作废）。
剩余两条候选（occupancy / `pg_next` 间接寻址依赖链）**一条都没测**。这是本段最干净的「赢面已知、机制未知、借口未验」——decode 画像里 `qsa_score + qsa_select + attn` 合计 **18.6%**。
最小复测：见 F-4 第 (2) 步；若确认 VGPR 仍是 234，则 §二十一 的「破坏确定性」是唯一挡路理由，按 F-8 重审。

**F-6 · `kv_heads=2` 证伪了 §五十七/五十八/五十九 的整套 grid 算术，但那三节判定原文未更正**
`§八十五 (L3962–4009)` vs `§五十七 (L2800–2830)` / `§五十八 (L2861–2876)` / `§五十九 (L2884–2913)`。
§八十五 实测 `kv_heads = 2` 并给出 decode 真实 grid `(96, 2, 1) = 192 blocks`；而 §五十七/五十八 写的是 `grid = (splits, kv_heads, num_seqs) = (24, 8, 1) = 192 blocks`，§五十八 L2871 原文「所以 24 是 `192 / units`（**units = kv_heads × num_seqs = 8**）算出来的」，§五十七 L2813–2815 `ntl = 2048/64 = 32`、`splits = 24`、`tps = ceil(32/24) = 2`。按真值 `units = 2×1 = 2` ⇒ law 应给 `192/2 = 96`（与 §八十五 trace 完全一致）。
⇒ **§五十九 扫描的「作者的 law = 24」很可能不是 decode 实际走的值（实跑 96），那四档（12/16/24/32）全在偏离 law 的区间里扫**，其结论「24 最优、作者 law 是对的、占用率假设被推翻」（L2898–2909）的机制解释失效；数值上四档都慢于默认这一点仍可成立，但被解释成了错误的因果。
最小复测：用留在仓库的 `ATTN_SPLITS` 通路补测 **96** 与 48/64/128（新协议 5 次中位 + 检查 `predicted_n` + 记录 `n_tok` 形态）。

**F-7 · 双峰 2.3 倍是段末未闭环的总前提，它使本段绝大多数「无收益」判定失去统计效力**
九节链条：`§七十八 (L3688)` → `§七十九 (L3728)` → `§八十 (L3769)` → `§八十一 (L3812)` → `§八十二 (L3848)` → `§八十六 (L4010)` → `§八十七 (L4049)` → `§八十八 (L4087)` → `§八十九 (L4129)`：**七个候选（suffix / adaptive depth / hybrid / miss 数 / lawless 深度 / mode / greedy 单线程路径）全部实测排除，双峰仍在。**
三处最硬证据：(a) `§七十八 L3722–3723`「生产配置的方差不是 1.4x，而是 **2.3x 的双峰**，而第七十七节的『1.44x』只是某一小段连续运行恰好落在高态上」；(b) `§七十九 L3743–3751` 双峰是**整条请求锁定在一个深度**（run3：101 步全 `n_tok=4` → 2.0 tok/步、105.10 tps；run1：29 步含 23 个 8 → 6.9 tok/步、257.30 tps），不是步间抖动；(c) `§八十六 L4046–4048`「低态与高态差 2.3 倍，而它**不由请求参数决定**……任何『改动前后对比』如果两边落在不同的运行形态上，**结论就是反的**」。
后果：本段 §五十四 L2663、§五十五 L2751、§五十九 L2889–2892、§六十五 L3164–3167、§六十六 L3187、§六十七 L3244 等**十余处「X 与基线差 1–5%，噪声内」的判定，其「噪声」实际是 2.3 倍双峰**；§四十七/五十三/五十四 建立的「1.05–1.17x 方差协议」在段末被判为偶然。
最小复测（**不必重跑全部**）：给每个仍被引用的「无收益」结论补一条筛选记录 —— `predicted_n == max_tokens` 且 `n_tok` 均值 > 5（高态）；`RADIANCE_LOG_STEPS`（§七十九 已建）即可拿到。只有同形态对比算数，跨形态直接标「不可判」。

**F-8 · §二十一「三条修复路径全部受阻」里只有一条是真测过的**
`§二十一 (L714–727)` + `§十九 (L669–676)` + `§二十 (L683–697)`。
证据强度不齐：① 「拆成一 wave 一 head」依据是「`op[bb] = s * inv` 是覆盖写入，4 次调用需 atomic 或分 buffer，**破坏确定性**」——**源码阅读推断，从未试**；而 §十九/二十一 自己给出探针赢面 **HEADS=1 四倍 grid vs HEADS=4 = 24.15 vs 38.28 ms（快 1.6 倍）**。② 「`qf` 移到 LDS」由 `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c)` 的 B operand 按值 `v16bf` 证明 **ISA 层面不可行**（真硬约束）。③ 「增大 tile / 复用 key」§十七/十八 **实测两次都是 74.7 = 74.7**（唯一实测）。
被忽略的一点：**「分 buffer + 末尾按固定顺序合并」不一定破坏确定性**；§二十一 把「atomic」与「分 buffer」捆在一起一次否掉，而相隔 160 行的 §四十 L1931（「f32 加法不满足结合律：`((((g0+g1)+g2)+…+g15)` 与 `((g0..3)+(g4..7))+…` 不是同一个数」）恰好给出了**怎样做才不破坏 bit-exact 的判据**——两节从未互引。
最小复测：在 `qsa_score_mx_kernel` 上做一次 `HEADS=1` + 4 个独立 acc buffer + 固定 reduce 顺序的实验，只验两件事：输出哈希是否仍为 `782BD37FD282D7C7`（现行）/`E7E46DAD1DEA982B`（当时），以及 400K decode 的 qsa_score ms/step。探针 1.6× 落在 8.0% 占比上 ≈ **3% 整体**，够线。

**F-9 · 未闭环清单（brief 模式 (f)，供 lead 跨段对账）**
全部 OPEN，带 § 与行号；标 ✔ 的是段内已自闭环：
1. `§十九 L669–676`「一 wave 一 head……需要实测，且要改的是 4 个 head 的循环结构」——未做（§二十一 改判「破坏确定性」，见 F-8）。
2. `§二十五 L859–860`「仍然开放、但需要新工具：`qsa_score_mx_kernel` 234 VGPR / 2 waves per SIMD」——未做。
3. ✔ `§三十七 L1689–1693`「`qsa_score` 成本指数 0.52 值得追」——由 §三十八 闭环（判为固定+变动的算术，非浪费）。
4. `§三十三 L1405–1409`「要定论只能靠逐算子剖面对比 200K 与 409K……本轮没有做，记在这里，留给下一次」——未做（F-2）。
5. `§十三 L400–413` hc 线「一个未被使用的开关」：`r3dh_hc_read_pin_prefill(int form)` 在 L1904 导出、L2194 `(void)g_hc_prefill_form;` 显式丢弃；文件头 L12–16 说明 libr4d 有「two prefill forms with arrival counters」而本移植「runs one path at every M」——**第二形式从未实测**，只被判为「重写，不是调参」。
6. `§五十一 L2564–2565`「剩下真正值得看的是走 `gemm_nt_q_i8a8_halo_m16` 的那批 op（prio 70），以及 M>64 的 `*_tiled` 行——它们解码的是普通 i8 块，没有 IQR 那层开销」——**零跟进**。
7. `§五十五 L2761–2762`「下一个该查 `tpw=4` 的四段之间为什么不能重叠——那需要看 grid 与 occupancy」——未做。
8. `§五十六 L2787` 引擎第二个 400K 请求卡死「根因没查出来」+ `§六十七 L3249–3252` depth2 **同形第二次复现**「根因不在这两个参数里，而在长会话的某个状态上」——**两处观察、零次追查**（见 F-12）。
9. `§五十七 L2834–2837`「下一步该做的是给这个 kernel 加 `__clock64` 阶段计时……在拿到那个分解之前，任何改动都是猜」——未做（§五十九 只扫 splits，§八十五 只给 grid 与 6.7 TFLOPS）。
10. `§五十八 L2880–2882`「加一条通路（环境变量读进 `split_of`）是下一步，但那要先证明收益存在，而证明的方法又回到了『改一次测一次』」——自陈循环阻塞，实际由 §五十九 建出 `ATTN_SPLITS` ✔。
11. `§六十 L2948–2953`「没有改动，也没有拿到阶段分解……剩下的 118.4 µs 如果还有空间，只可能在『8 个 candidate token 各自写一份 state』」——未做。
12. `§六十一 L2991–2992`「改动要重写基数选择的分块策略（`kParWMax` 或 `kParCap`），现有配置**看起来**已经在合理位置」——`kParWMax` 16→32 未测。
13. `§六十二 L3063–3064`「下一轮该把那个阈值和实际走的分支打出来，看 prefill 到底 dense 了多少次」——分支已由 §六十三 trace 闭环（全 `kQsaSelect`），但 **`exact_to = 2051` 这个阈值本身该不该是 2051 从未回**（L3060–3061 列的三种可能只否掉「sel 没接上」）。
14. `§六十四 L3148` / `§八十五 L4003–4004` prefill attention 以「本机没有 profiler」收口——未复核（F-4）。
15. `§六十五 L3176–3177`「调门槛是另一件事：`stop` 是 `draft_depth.h` 里的常量，改它影响 acceptance 与 verify 成本的平衡，**需要单独一轮**（而且要验证 8K 哈希不变）」——未做。
16. `§六十六 L3225`「累计排除 **14 个方向**」——计数登记，供跨段对账。
17. `§七十五 L3604–3605`「**400K 的分解需要重新打点，而这一节没有做**」——未做，且使 §七十四 保留的「400K 差距来自历史长度」失去支撑（M-3 的矛盾源头）。
18. ✔ `§八十 L3807–3811`「下一轮该先查 `depth_cfg_.load` 默认值与 `depth_load_step_` 单序列取值」——由 §八十一 trace 行 `load_step=0 load=0` 闭环（两候选皆否，真因 lawless）。
19. `§八十二 L3851` 附近「`LAWLESS_DEPTH` 已回退，代码回到 3」——**只测 3 与 7，未扫 4/5/6**（M-4）。
20. `§八十六 L4041–4042`「**未确认：什么把运行推到『全程 4』**……剩下的候选是 spechub 里 `mode` 的写入条件，那需要读插件代码」——§八十七 查通链条，§八十八 证明 mode 恒定 ⇒ **仍未找到开关**（F-7 核心）。
21. `§八十八 L4121–4123`「这三者都需要『每步的墙钟分解』才能分开——引擎没有那个日志，加它要改调度循环」——未做。
22. `§四十一 L1988` / `§五十九 L2911–2913` / `§二十三 L784–785`：**有意留在仓库却无复测**的开关 —— `R3D_MOE_NT32`（默认 0）、`ATTN_SPLITS`（默认不设=law）、`BRILLIANCE_GRAPH_REPLAY`、`RADIANCE_QSA_STAGE_UNION`（均 `getenv != nullptr` 默认关）。

**F-10 · hc 线：本段用两条局部否证封掉了整个 family，且新画像下占比仍在前三**
`§十三 (L370–418)`、`§三十九 (L1822–1849)`。见 M-1。这是 brief 明确点名的 §487 留给 hc 线的口子在本段的源头：§十三 L444「每一项都已有实测依据说明它到了当前实现的极限」+ §三十九 L1848「这是 hyper-connection 架构的固有成本，融合改不了它——能改的只有 `hc` 的取值（4）或让 `h` 变窄，那都是改模型，不是改引擎」——把「融合 / 调参 / 移植第二 form」三条否完，结论写成「架构固有」，但**唯一被承认存在的第四条路（L1904 那个被 `(void)` 丢弃的 `g_hc_prefill_form` 钩子 + libr4d 的 arrival-counter 双形式）从未测量**。12-17 画像 hc = **12.3%**（第三大项）。
最小复测：读 `libr4d` 的双 form 实现，确认它覆盖哪个 M 区间；若覆盖 decode 的 T≤8，在 `hc_write_read` 上做一次 A/B（新协议 + 比 ms/step），不要继续引用 §三十九 的 prefill 结果。

**F-11 · lawless 深度实验证明了「改投机深度即改输出」，但只测了两个端点**
`§八十二 (L3848–3880)` + `§八十一 (L3845–3847)`。depth3 哈希 `E1AFF999D66AEB7C` vs depth7 哈希 `276EE8A5AB2A67B7` —— `temperature=0` 下本应确定，故该常量不只是性能参数。这条是本段唯一「性能参数会改语义」的硬证据，与 §六十五「spec 上限 3→11 无差异、哈希全为 `B11D227540A27B8E`」形成直接对照：**上限不影响，是因为 `lawless = min(3, max)` 把 greedy 请求钉在 3，`max` 从没被碰到**（`§八十一` L3826）。两节相隔 200 行、互不引用，导致 §六十五 的「这个参数不用动」被理解成了「投机深度不是杠杆」。
最小复测：不必重跑——只需在 §六十五 加一行指向 §八十一/八十二 的脚注。若仍想翻 lawless：按 M-4 扫 4/5/6 并**先比 8K 哈希**（§八十九 的手法）。

## 发现（MISJUDGMENT-CANDIDATE）

**M-1 · hc 族的关闭属「单点否证推广到族」（brief 模式 (d)+(c)）**
`§十三 (L370–418)` + `§三十九 (L1838–1849)` + `§十四 (L444)`。见 F-10。
判据原文：§十三 L417「**17.8% 的时间花在一个已经做过 9 轮实测调优、且已针对本模型专用实例化的内核上。继续挖只能靠移植 libr4d 的另一套实现——那是重写，不是优化**」；§三十九 L1847–1849「这 19.6% 里绝大部分是 `h` 的读写：10240 宽的残差流，96 个连接，每个 token 都要过一次……**这是 hyper-connection 架构的固有成本**」。
违规点：(1) 「9 轮」来自**源码注释里的历史记录**（L2024 / L2031 / L2018 / L1267 / L1270 五处，即 §十三 L388–398 的表），**不是本会话的实测**——用作者的调优史替代自己的 A/B；(2) §三十九 的两条实测（SKIP_Y 只省 2.6%、`HC_WREAD_ROWS` 2048 反而 +1.9%）都是**融合类**改法，不能否证**非融合类**（如第二 prefill form、`h` 的布局/量化、`group=128`/`rotate=1`/`mix=e4m3` 那几个几何参数，L377 全部列出但从未扫过）；(3) 全驻留后 hc 的形状与占比都变了（17.8% → 12.3%，us/call 68），**两条实验均未在新画像重跑**。

**M-2 · §五十九 的判定文字被 §八十五 自己的实测证伪而未更正**
见 F-6。这是 brief 模式 (a) 撤回链的**镜像缺陷**：后节推翻了前节的机制，但没有接管前节的判定文字。文档里 §五十九 L2907–2909 仍以肯定语气写着「**所以作者那个 `192 / units` 的 law 是对的**——它不是为了填满 GPU 而牺牲效率，而是落在了并行度与每块工作量的平衡点上」。

**M-3 · §四十六 与 §七十五 对同一 op 给出互斥的成本模型，两处并存**
§四十六 L2330–2332：「`kv_resolve` 的 16.6% 里，84% 是 CLOCK 的串行延迟加 USB4 的物理传输……**要降它只有一条路：减少 miss 数**。而 miss 数由 ring 与历史的比值决定（16384/102400 = 16%），加大 ring 反而更慢。**这条路到头了**」，分解 **sweep 56.1% / copy 27.9% / rest 16.0%**（calls=200）。
§七十五 L3595–3611：「copy 在 400K 时**只占 17%，不是第四十六节那个 27.9%**……剩下约 8.7 ms 是 sweep」；按步口径 `kv_resolve` 8K 2.06 ms/步 → 400K 10.49 ms/步 = **5.09x，而 miss 涨 11.7x**（8K 155/步 → 400K 1810/步，lookups 只 1.30x）；结论「**miss 数不是这个 op 的成本驱动量**」。
冲突未解：一个说「唯一出路是减 miss」，一个说「miss 不是驱动量」；§七十五 自陈「那个分解是在另一组形状下测的，400K 的分解需要重新打点，而这一节没有做」，却把 §四十六 的结论留在原地。
**连带 §五十四**：§五十四 用「miss 降 10.6% 而速度不变」正确撤回了 §四十六 的「ring 翻倍 −40%」，但同时借 §五十一 免除了全部旧「无收益」结论的重验（L2676–2678），并把 ring 方向整体判死。而 12-17 §260 **正是沿 ring 方向**解决（`ring_blocks >= ctx_blocks` 即不流式，`kv_stream_misses_total 0`）。「加大 ring 无效」与「ring 大到不流式有效」并不矛盾——**§五十四 那次翻倍（65536→131072，miss 率 15.1%→13.5%）远未触达「不流式」的临界点**，却被写成了方向性结论。
最小复测：`kv-resident` 三点（102400 的一半、恰好、以上），只看 miss 率与 ms/step；若拐点存在，§四十六「到头了」应改判为「方向对、步长太小」。

**M-4 · §八十一/八十二 对同一常量给了两个位置，且 lawless 只测了端点**
§八十一 L3841 写 `DraftDepthCfg::lawless = 3`（`core/sched/draft_depth.h` L61）；§八十二 L3850 写同一常量在「`engine_draft.cpp` L215」，而 §八十七 L215 的原文其实是赋值式 **`lawless = depth_block_ ? max : min(3, max)`** ——即**默认值在 `draft_depth.h:61`，运行值在 `engine_draft.cpp:215` 由 `min(3, max)` 算出**。两者不矛盾但 §八十二 把赋值点当定义点。
实质影响：因为运行值是 `min(3, max)`，§八十二 抬到 7 的实验**同时改了 `depth_block_` 分支**，否证的是「3→7」而非「3→4/5/6」；而 §八十一 L3845–3847 承诺的正是「提到 7 可能直接翻倍」——**中间档从未扫，且 depth3 组里照样出现 103–105 的低态，说明双峰并未被 §八十一 解释掉**。

**M-5 · §十四「每一项都到了当前实现的极限」是本段被自己后面推翻最多的总结论**
提出于 12-12（四步总账 L444），随后同文档内：§四十一 撤回「N=248320 → 753 GB/s / HBM 78%」（实为 w2a8 2-bit，121 MB/675 µs = **188 GB/s**）；§四十二「170 GB/s 定位不到，七个针对性实验没有一个动得了它」（= **未知**，不是极限）；§四十三 解开「探针 435 vs 引擎 170」= 探针没 barrier/fold/八份冗余，不可比；§四十八→四十九 撤回「moe 有 15.6 倍形状内空间」；§五十五 把 qsa_score 读量算错 4 倍；§七十二 证明 53 GB/s 不是模式上限（690 GB/s）；§七十三→七十四 撤回 L2 挤出假说；§八十四 撤回 §八十三 的批数；§八十五 撤回 §六十二~八十四 的 kv_heads。
该断言随后被 §六十一 L2994「占比超过 3% 的项**全部查过了**」、§六十六 L3225「累计排除 14 个方向」以更强语气复用。
**另一个具体缺口**：12-17 全驻留画像里 **logits 5.4–6%**，而本段 §五十二 的 400K 画像 `logits_gemm` 只有 **1.2%（31 calls / 996.5 µs）**——差 4.5 倍，**本段没有任何一节解释这个差**，且 §五十二 那个 31 calls 本身受 §六十九（声明行）与 §八十四（32 步增量）双重污染。
最小动作：把 §十四 L444 与 §六十一 L2994 改写为带时间戳限定（「截至 12-14 流式 400K 画像」），并把 `logits_gemm` 列入待查。

**M-6 · §六十 / §六十一 / §四十四 用估算或观感下 3% 线以内的判负（brief 模式 (b)）**
§六十 L2952–2953：「**4.1% × 保守估计能省一半 = 2%**，而改它要动投机验证的状态管理。这一节到此为止」——本节自己承认「没有改动，**也没有拿到阶段分解**」。
§四十四 L2193–2195：「把 barrier 完全去掉最多值 13%，而 `gemm_nt_q` 占 prefill 的 14.1%，**合起来整体 1.8%——不值得动**」——两个分项相乘，从未 A/B。
§六十一 L2991–2992：「`kParWMax` 提到 32……只会从 67% 到 133%（超订），**收益不明**」+「现有配置**看起来**已经在合理位置」。
对照本段自己的纪律：§二十二 L747–749 刚总结过「**有三次我用自己的算法得出了错误结论**——348 GB/s、144 处 spill（实为字段名）、10% 的 launch 回归（实为跨口径对比）」，§六十/六十一/四十四 却立刻重犯同类。且 **12-17 画像把 gdn 抬到 7.1%**，使 §六十 的 4.1% 基数 ×1.7。
最小复测：三条各做一次「参数化 → 一次 A/B」（半天级）：`kParWMax` 16→32、gdn 的 `dim3(N, H, vs)` 之 `vs`、decode `tile_kernel` 的 barrier 合并。任一 >1.5% 即翻案。

**M-7 · §二十五/四十二 的「需要新工具」被 §四十三/四十六 的插桩成功反证，导致至少两条线过早冻结**
见 F-4。补充：§四十六 L2296–2306 在**无 rocprof** 条件下拿到三段分解，§四十三 L2108–2114 拿到四段分解并解开 §四十一 悬案；即「无 profiler ⇒ 无法定位」只对**硬件计数器**类成立，对**阶段占比/方差**类不成立。而 §五十五/七十二/八十五 停在 occupancy 时，从未尝试已有的插桩模板。附带记录 §四十六 的插桩陷阱（原文 L2322–2326）：第一版 `KV_TICK` 写成 `__syncthreads(); if (tid==0) ts[i]=__clock64(); __syncthreads();`，八个阶段 16 次额外同步，**基线从 243.82 掉到 157.68**；改成只由线程 0 读、不插 barrier 后才拿到真实数字——「**这个 kernel 的任何测量都不能引入 block 级同步**」。这条模板正是 F-4 要复用的东西。

**M-8 · §四十五 的 2.47× 归因错误（已自纠，但同段的错误画像数字仍被引用）**
§四十五 L2225–2239 把电源计划 2.47× 归因于「`kv_resolve` 在 400K decode 占 16.6%（392 次、1076 µs 一次），引擎给它选的是 `avx_kv_resolve` —— libavx 的 **CPU** 实现」并贴出 CPU 版入口的两段全量校验扫描代码（`for (b < blocks) if (R[b] < -1 || R[b] >= slots) return RAD_E_INVAL;`）。§四十六 用无条件标记证伪（400K 一个字没打），§七十一 用 `RADIANCE_KERNEL_WHICH` 给出机制（`dev -> kv_resolve_i32 (libgeneric, prio 100) | host -> avx_kv_resolve`，host 行是后备）。
仍被残留引用的两处：(1) §四十五 L2250–2256 的 400K 画像（`kv_resolve 422 ms 16.6% 392 calls 1076 us`）与 §五十二 的权威画像（`13.5% / 381 calls / 881.1 µs`）差 22%，而 §五十二 只修正了 qsa_score/attn/hc_read **三个数，没修 kv_resolve**；(2) 电源计划 2.18× 的错误倍数（H-2）。
判定：结论对、归因错、且归因已被本段自己闭环 —— **不要把 §四十五 记成 MIS，只记它的画像数字需按 §五十二 重锚**。

## 发现（HOUSEKEEPING）

**H-1 · 跨节引用序号大量错误（阿拉伯「第四节X」体例 + 指向错节）**
§四十九 L2416「第四节十八」→ 应指 §四十八（15 倍结论在 §四十八，不在 §十八）；§五十 L2467「第四节九」→ §四十九；§五十 L2455「第四节十七」→ 实际 M 翻四倍不进的实测在 **§四十一 L1975–1979**；§四十三 L2145「第四节十三」→ 语境应指 §四十二/§四十一；§四十八 L2410「第四节十三 测出 2.4 倍」→ 应指 **§四十三**（barrier 2.4×，非 §十三 的 hc）；§五十 L2508「第四节十八」→ §四十八；**§五十五 L2742「第四十五节 `moe_gemm_q` 的 `apre`/`bpre` 双缓冲」→ 错，§四十五 是电源计划，`apre`/`bpre` 出自 §四十八 L2406–2407**；§六十一 L2994「六十一节之后」自指；§七十三 L3526「第二十三节查过 CPU 是 Ryzen 7 8845H」→ 实际在 **§六十六**；§七十五 L3604「第四十六节那个 sweep 56.1%」→ 对；§七十九 L3726「第七十八节之前已经因为读 device 指针崩过一次」→ 崩在 **§六十八**；§八十三 L3916「第二十三节：256 行要 32 MiB，2048 行要 253 MiB」→ 实际在 **§六十四 L3110–3115**；§六十九 L3324「第六十二到六十八节」；§七十二 L3422「第五十五节算出 53 GB/s」→ 对。**建议 lead 全库统一为 `§阿拉伯数字 (L行号)`。**
本段（§一–§八十九）**无「同号两节」重复**，brief 点名的 §287/§337 不在此行段内。

**H-2 · 电源计划倍数的三个版本并存**
§四十五 L2217 给 260.68/100.82 = **2.59x**、L2218 给 249.60/100.82 = **2.47x**；AGENTS.md 铁律零用 **2.47 倍**；而 §六十五 L3151 写「唯一真正生效过的改动是配置（电源计划，**2.18 倍**）」、§七十六 L3644 又写「唯一能确认的改动（电源计划）是 **2.18 倍**」。2.18 无法从 §四十五 任何一对数字推出（最接近的是 219.80/100.82 = 2.18，但 219.80 是 §五十九/六十六 的组值，非 §四十五 测量）。建议定稿 2.47x 并在 §六十五/七十六 更正。

**H-3 · prefill 绝对值的 cache 态在本段内从未统一标注**
§一 L44–49 与 §七 L163–164 用「400K prefill 88.8 s → 75.3 s」做折算；§十一 用 370K 87.4 → 82.2 s（阶梯）；§十七/十八 用「370K 热态 74.7 s」；§三十八 用 400K TTFT 94.97/96.07/97.31 s；§七十 L3366–3370 才查清三种态并存：`cache 0` = 91 s、`cache 397312` = 0.76 s、而「400K prefill 约 20171 ms」是**某次部分命中**；§八十二/八十九 的 decode 实验全部在 `ttft 0.76 s`（cache 命中）下做。**即 §一/§七/§十一/§十四 的 prefill 折算与 §六十二~八十四 的 prefill 画像不是同一 cache 态**，而 §八十四 又查明快照是 32 步增量、chunk 是 2048。
最小动作：不需要重跑，只需给本段每个 prefill 绝对值补 `cache N` 标注（§七十 的三行对照可直接引用）。

**H-4 · 两条互斥的 400K 测速协议并存，分工从未写成节**
§四十七 L2362「以后 400K 的测速**一律固定 nonce、五次取中位**」；§七十 L3376–3380 指出固定 nonce 使前缀缓存全失效、每次多付 91 s，并说「要测 prefill 本身，必须用不带 nonce 的 prompt 并先确认 cache 命中率」；§七十七 L3676 协议第 1 条是「同一个 prompt（**不带 nonce**，让前缀缓存命中）」；§七十九/八十六/八十八/八十九 的高/低态实验全部在 cache 命中态做。
事实上的分工是「decode 改动对比用固定 nonce 保证内容一致 / 复用缓存的快速形态实验用无 nonce」，**但文档从未写明**，导致 §五十九/六十五/六十六/六十七 四组（哈希同为 `B11D227540A27B8E`，固定 nonce）与 §八十二（`E1AFF999D66AEB7C` vs `276EE8A5AB2A67B7`）/§八十九（比高态计数 6/11）两组（无 nonce）的**绝对 tok/s 不可跨类比较**，文档未标注。
另：§五十三 L2639–2642 记录首请求可低至 **62.11**，§七十六 L3629–3631 记录 `n=4` 提前停止给出 34 tok/s 假低值 —— 两条「丢弃规则」分散在 §七十六/七十七，建议合并为一条协议节。

**H-5 · 本段唯一的回滚核查表停在 §二十三，之后 9+ 项遗留未登记**
§二十三 L777–786 列了 7 项（KVPRIME 彻底回滚、`kQT` 回 4、wave 共享 block range 已回滚、`kPrefillRows` 回 32、`<<<>>>` 回 `hipLaunchKernelGGL`、`BRILLIANCE_GRAPH_REPLAY` 与 `RADIANCE_QSA_STAGE_UNION` 有意保留 `getenv != nullptr` 默认关、工作区干净）。**其后新增遗留无登记**：`R3D_MOE_NT32`（§四十一 L1988 默认 0）、`ATTN_SPLITS`（§五十九 L2911–2913 保留）、`RADIANCE_KERNEL_WHICH`（§五十一 L2522 新增诊断开关）、`LAWLESS_DEPTH`（§八十二 L3851 已回退）、`QSA_TPW`（§五十六 L2765 **状态未记**）、`HC_WREAD_ROWS`（§七十 L3355 已回退）、`R3DH_HCW_SKIP_Y`（§三十九 L1796 临时宏已还原）、`R3D_PWSTAGE`（§四十三 L2134）、`QSA_USE_TRACE`（§六十三）、`ATTN_GRID_TRACE`（§八十五）、`MODE_TRACE`（§八十八）、`KV_TICK`（§四十六）、`RAD_QSA_WAVES`（§三十八 L1756 已还原并扫 dll 确认不含该字符串）。
探针资产登记：`probe/union_bench.cpp`、`union_i4r_bench.cpp`、`union_block_bench.cpp`、`moe_bench.cpp`、`launch_bench.cpp`（源码在 `D:\software\radiance-qwen4\probe\`）、`link_bench.cpp`、`moe_probe.hip`、`hbm_peak.hip`、`read_patterns.hip`、`gemm_stages.hip`、`tile_stages.hip`、`random_pages.hip`、`vmm_probe.cpp`（后九项在 `deploy/windows-launchers/probe/`）；`random_pages.hip` 的编译三要素已登记（`-x hip`、`--rocm-path`、`--rocm-device-lib-path`）。
最小动作：lead 汇总各段后补一张跨段开关/探针登记表，逐项标 默认值 / 是否有新前提复测。

**H-6 · §二十九 删除 `docs-kv-grow.md` 与 `kv-grow` 分支，与 AGENTS.md 铁律二冲突**
§二十九 L1146「设计文档 `docs-kv-grow.md` 与 `kv-grow` 分支已删除 —— 结论作废，留着会误导」；铁律二要求「失败：`git checkout main`（**分支留着，不删**）」，理由是「`git log exp/xxx` 里有当时的注释和实测数字，比事后回忆准」。本例是**已判定作废**（不是失败实验）的分支，可辩护，但 §二十九 把它写成了通则。审计上记为 HOUSEKEEPING，不记为违规；同节保留了 `vmm_probe.cpp` 及实测 **granularity 64 KiB（不是 CUDA 的 2 MiB）**。

**H-7 · `§六十 (L2930–2931)` 的形状辨析值得保留但易被误读**
「那个 113 MB 是 Flash-Next 的形状（width 9、更多 head），**不是 Qwen4 的**」——即作者 kernel 头注释里的成本模型数字不适用于本机；Qwen4 实际是 32 heads × 64 KB = 2 MB state、T=8 ⇒ 16 MB/call ⇒ **142 GB/s（卡的 16%）**，而 state 2 MB < 6 MB L2 ⇒ 整个在 L2 内，「142 GB/s 不是带宽上限，118.4 µs 里还有别的东西」。这条辨析本身是对的（且是 §六十 唯一实的部分），引用时勿把 113 MB 当本机数字。

**H-8 · `§六十二 (L3029–3033)` 的 qsa 分项与 §五十二/八十四 的口径关系**
§六十二 列的 `qsa_score 178 ms / 330 calls / 541 µs`、`qsa_select 73 ms / 330 calls / 222 µs` 与同节 prefill 画像的 `qsa_score 442 ms / 320 calls / 1381 µs` 数字不一致（330 vs 320 calls、541 vs 1381 µs），疑为不同快照区间；因 §八十四 已判「320 calls 是 32 步累计」，**§六十二 的两处 qsa 表至少有一处不能直接引用**。无新实测需求，登记即可。

## 本段 PREM-C 总清单（12-16 DFlash2 / 12-17 全驻留之后从未复测的判定）

| § | 行号 | 原判定 | 失效的新前提 | 新画像占比 |
|---|---|---|---|---|
| 十一 | L276–321 | KV stage depth 4 进生产（370K −5.9%、385K −5.8%） | `plan.h:84` `ring_blocks >= ctx_blocks` 即不流式 ⇒ decode 侧 stage 深度无语义；`kMaxStageDepth = 4`（`plan.h:29`，§六十七 L3236）本身在新配置下是否有副作用未查 | 需查 |
| 十二 / 十五 | L363–369 / L445–494 | 首两层 23 ms 是**物理下限**；last layer has no successor to prefetch for | 载体是流式 host→VRAM stage；全驻留后 decode 不走该路径 | 等待类在新画像不可见 |
| 十三 | L370–418 | hc 17.8% 已至极限（9 轮作者调优史） | 全驻留 hc = **12.3%**、us/call 68；形状变、从未重测 | 12.3% |
| 二十六 | L861–907 | spec 3→7 采纳（decode +18~60%） | 12-16 drafter **MTP → DFlash2**；`depth_cfg_.max = min(drafter_.depth, couple_planes_)`；且 385K 档 −1.6%（`ceiling: 4`）当时未追 → 与 §八十一/八十二 的 lawless=3 是同一现象，跨 55 节未连接 | 需查 |
| 二十七 | L957–958 | 19.07 GiB ngram 表「物理内存 27.8 GB、Commit 97%，**装不下**；当前取舍是对的」 | §260 把 embedding 挪 RAM 换 VRAM，RAM/Commit 反向吃紧；从未按新预算重算，也未查 `ngram-placement` 的第三选项 | prefill 0.5%（350 ms） |
| 二十九 / 三十 | L1119–1137 / L1147–1245 | chunk 4096 需腾约 1.2 GiB 且为负收益 | 12-17 已腾 embedding **970.00 MiB** + headroom **256**（384 也可，512 会 OOM）；且同节收获 4 已把 pagefile 24→36 GB，使本节自己的 OOM 账失效 | 需查（`checkpoint-interval` 才是 chunk 上限这条**仍成立**） |
| 三十一 | L1296–1306 | USB4 pinned 3.85 GB/s、128K 档链路占 prefill 26.1% ⇒「不是主要瓶颈」 | 全驻留后 decode 不走链路；mirror 角色改变（但 §十五 的搬运前提同源） | 0%（decode） |
| 三十二 / 三十三 | L1307–1355 / L1356–1422 | 最优解 = 专家全驻留 + chunk 2048 + 409K；200K 不切换 | 409K 已可全驻留 ⇒「专家驻留 vs chunk」的取舍前提改变；200K 的 −28% 未定因（F-2） | prefill +3.4/+5.6% 仍在桌上 |
| 三十五→三十六 | L1476–1592 | 生产 = `draft-window: fixed + draft-suffix: on + draft-depth: adaptive + spec 7` | 12-16 drafter 变更 + §417/§428 的 tree9@1.5 ↔ chain7 往返 ⇒ 该组合是否仍是现产形态需与后段对账 | 需对账 |
| **四十①** | L1864–1880 | **树状投机关闭**：`rad_core.h` L474「A **block drafter** that proposes a tree」、`rad_mtp_traversal.h`「the serial head of this engine drafts a **chain, a tree of one child a node**」；traversal 对链 **−2.6%**（81.1 → 79.0）；「要拿到收益需要一个会产出多分支的 block drafter，**那是新写插件**」 | **12-16 的 DFlash2 就是 block drafter，§417 已把生产切到 tree9@1.5**（后被 §428 真实 DSH 负载判负回 chain7）——「需要新 drafter」这个前提**在 12-16 已满足**，本段判定对象整体易主，且本段从未知道 traversal 基础设施可复用（`rad_core.h` L476 `drafter_tree` / L477 `drafter_parents`、`accept.h` L41、`advance.h` L204 `ADV_BTAKE`） | **最高优先** |
| 四十② | L1902–1936 | split-K 15.3× 空间被 bit-exact 锁死（条件性关闭） | 契约未变，但 `gemm_nt_q` 全驻留画像升至 **21.3%**，落点更集中 | 21.3%（F-3） |
| 四十四 | L2162–2207 | decode `tile_kernel` barrier 1.15×，整体 1.8%「不值得动」 | 估算非 A/B（M-6）；且 prefill 画像绝对值受 H-3 影响 | 21.3% 项的 13% |
| 四十六 | L2330–2332 | kv_resolve「这条路到头了」 | 全驻留后 **kv_resolve 已从画像消失**（miss=0），且 §260 正是沿 ring 方向解决 | 0%（M-3） |
| 四十七 / 五十 | L2465–2509 | moe 线关闭：decode 走 `KW=1`、成本是 IQR 解码（约 208 指令/unit） | 只测了 `R3DH_MOEIQR_GO(1u, 4u, false, 1u, 1u)`；`wide_k` / `two` 两形式（L611–614）**未测**；moe 全驻留画像 = **24.0%**，仍是第一大项 | 24.0% |
| 五十一 | L2564–2565 | 「值得看的是 `gemm_nt_q_i8a8_halo_m16`（prio 70）与 M>64 的 `*_tiled`」 | 前提未变但**零跟进**；2.13.0（§462）合入后 kernel 选择表可能已换 | 21.3% |
| 五十七 / 五十八 / 五十九 | L2795–2913 | attn：splits=24 最优、作者 law 正确、占用率不是瓶颈 | (a) 全在流式 ctx=2048 下测；(b) 机制解释被 §八十五 `kv_heads=2` / 实跑 `splits=96` 证伪（M-2/F-6） | attn 7.1%（新画像无单项） |
| 六十 | L2914–2953 | gdn 4.1% ×「估一半」= 2% 判负 | 全驻留画像 gdn = **7.1%**（基数 ×1.7）；且无阶段分解（M-6） | 7.1% |
| 六十一 | L2954–2994 | qsa_select 3.5%，16 chunks / 67% 占用「看起来合理」 | `nb` 从流式的 100355 变全驻留的 **102400**，`par_chunks` 截断（`ceil(nb/4096)=25 → kParWMax=16`）未复算；kParCap 8192 未扫 | qsa 3.8% |
| 六十二 / 六十三 / 六十四 | L2995–3148 | prefill attn 16.5%、4.05 TFLOPS、「没有已知的可提取空间」 | 口径被 §八十四/八十五 三次改写（320 calls = 32 步累计；`kv_heads=2` → **6.7 TFLOPS = 峰值 11%**）；全驻留不改变 prefill，但绝对值不可再用 | 需重锚 |
| 六十五 | L3149–3179 | spec 上限 3/5/7/11 无差异 ⇒「上限不是瓶颈，0.850 门槛才是」 | (a) DFlash2 后 `depth_cfg_.max = min(drafter_.depth, couple_planes_)`，**drafter 深度本身成硬上限**；(b) §八十一/八十二 已证明真正钉住深度的是 `lawless = min(3, max)`，**即 §六十五 的因果被本段后两节改写而未更正**（F-11/M-4） | 需查 |
| 六十六 | L3196–3221 | CPU 亲和性无空间（单 16 MiB L3 域）；pin 预算 11.15 GiB / host 预算 20.86 GiB | 全驻留把 KV 从 pinned mirror 挪进 VRAM，**pin 预算占用者变了**；§260 同时 embedding 挪 RAM ⇒ 账需重算；`BRILLIANCE_PRIORITY: high` −8.6% 是流式（USB4 拷贝靠 HIP 运行时线程）的解释，全驻留后该解释不再适用 | 需查 |
| 七十七 | L3676–3681 | 四步测速协议、1.44x 方差 | 被 §七十八/八十六 判为偶然（真实 2.3x 双峰） | 见 F-7 |

> **本段带 PREM-C 的判定合计 22 节 / 26 项。** 其中被后续事实（AGENTS.md 的 12-17 画像、§260、§417/§428）明确推翻或改变前提的有 **15 组**：§十一、§十二/十五、§十三、§二十六、§二十七、§二十九/三十、§三十一、§三十二/三十三、§三十五→三十六、§四十①②、§四十六、§五十、§五十七~五十九、§六十、§六十五、§七十七。
> 本段止于 12-14，**段内不存在任何一次 12-16 / 12-17 之后的复测**（这是行段边界导致的，不是审计发现的疏忽）。

## 一句话总评

单项实验质量高（撤回链基本干净、探针资产扎实、协议自我修正三次、并留下 §六十九/七十四 两条全库口径铁律），但有三处系统性风险：

**(1) 前提集体过期。** 22 节 / 26 项判定带 PREM-C，15 组的前提已被 12-16 DFlash2 或 12-17 全驻留明确推翻，段内零复测。其中最重的是 §十五 的「物理下限」（成本项整体消失）、§四十① 的「树状投机关闭」（它缺的那个 block drafter 两天后就出现了）、§四十六 的「kv_resolve 这条路到头了」（解法正是它排除的 ring 方向）。

**(2) 双峰未破，段内 A/B 的统计前提塌陷。** 12-14 当天用九节追查双峰，七个候选全部实测排除而未找到开关；`§七十八`/`§八十六` 因此判定「1.44x 方差协议」只是偶然落在高态，真实方差 **2.3x** 且「不由请求参数决定」。这使 §五十四/五十五/五十九/六十五/六十六/六十七 等十余处「差 1–5%，噪声内」的判负效力存疑（修复动作见 F-7，不需要重跑，只需补形态筛选记录）。

**(3) 三条借口需复核。** 「本机没有 profiler」（F-4/M-7，而同段 §四十三/四十六 已证明插桩可替代一半）、「已至当前实现的极限」（M-1/M-5，hc 与 logits 两处）、「bit-exact 契约不可碰」（F-3，条件从未被重新授权）。

