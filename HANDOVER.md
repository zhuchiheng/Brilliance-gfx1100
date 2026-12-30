# HANDOVER — Radiance/Brilliance gfx1100 + Qwen4-35B-A3B

截至 2026-12-30 上午。git main 已推 origin（**E2 曾 merge（§441），§457 已回滚**）。docs/probe-results.md 到 **§470**（§470 C = PR#690 16 行条带 repack 判负：机制已在树内（iqr_m64 / i8a8_halo_m16 均 16 行 tile）+ gemm_nt_q 族被 §294 关闭 + §469 A = PR#35503 full-block 几何判负：无位可落（draft forward 恒 8 行全块）+ §468 第 6 轮三轴扫描归口「上游安静+fork 爆发，可试候选全在 llama.cpp 系」+ §461 自适应 lawless 判负 + §460 短 prompt lawless=4 判负 + §459 lawless 扫描 + §458 clean build WETAP c6 判负；§455/§456 在分支 exp/wetag-20261229 的 docs，未进 main；§458 §453–456 WETAP c6 正向是 E2 态特有、回滚后判负 + §457 E2 回归回滚 + §454 fine grid 钉 c6 + §453 WETAP chain_prefix c6 正 + §452 P4 N-A/P1 负 + §451 社区扫描第三轮 + §450 n-gram v3 负 + §449 n-gram 补全第二轮 host-staged A/B 未达 ≥3% 判据 + §448 n-gram 补全撞设备 token 通道墙回退 + §447 社区扫描第二轮归口「无一必须移植」+ §446 自适应宽度判负 + §445 论文扫描排序 + §444 P3 收口 + §443 P1 校准判负（§402 B2/B3 prefill chunk 大小 2048/4096/8192 判负 + §401 B1 真冷 400K prefill op profile + §400 多序列 A4 cap 试验判负（12 路归不了本）+ §399 多序列 A 线（A1 smoke + A3 阶梯） + §398 hot-swap 积木粒度（per band/domain/row + 快照 restore）+ §397 hot-swap kernel 上线（引擎热换 kernel，不重启）+ §396 hot-swap 评估 + §395 离线静态门禁落地（plasm amdgpu.py --strict，libr3d 116 obj 全过）+ 含 F 收口实测 + C3-1 判负 + Crimson 源码彻查双探针 + MTP drafter A/B 判负 + 残差② AHEAD 移植判负 + §389 B v2 源码核证 + §390/§391 t4036 对账与 2.13.0 判决 + §392 plasm 全仓调研归口 + §393 head screen 探针判负 + §394 三项可行性核对全关 → 单流 decode 收线）。
**下一阶段 TODO（prefill / 多序列吞吐 / 稳定性）= `docs/TODO.md`**（2026-12-27 用户 m09698 定）。
本文是**入口**：现状、开放队列、怎么跑、坑在哪。唯一事实源仍是 `docs/probe-results.md`（§1–§400）
与 `AGENTS.md`（工作约定/铁律）。先读 AGENTS.md，再读本文件，再按需跳 §。（§1–§400）
**四引擎深挖报告** = `docs/four-engine-deep-dive-20261223.md`（rdna3-fusions / Clifford qwen4-radeon-500 /
SmallTide / nefon PHOTON，逐文件读毕；克隆在 E:\software\{rdna3-fusions,qwen4-radeon-500-tok-sec,SmallTide,PHOTON}）。
**Crimson 研究判定** = `docs/crimson-research-verdict-20261226.md`（lcz topic 4036「把 Crimson 单流速度移植进 Radiance」
五借鉴点逐条映射；结论=低-中价值：C3 指令重写判低优先、整窗复用上货架，残余=核实 hc down/up kernel 归属 + Clifford fused2h 移植评估。残余的第一项已由 §383 源码复核闭合：B v2 已吸收进生产核）。
**Crimson 源码已定位**（§386）= `E:\software\Crimson`（github.com/Maggus407/Crimson，Rust + Vulkan，同卡同模型；专家 matvec 激活驻留行走 + MTP drafter，细节见 §386）。

---

## 0. 当前接手点（2026-12-30 19:52，§472 后）
**§472（2026-12-30 19:52）B 第一步 advance 收口：QSA3 移植评估——成本 MEDIUM-HIGH、非 numerics-preserving by construction 但 derived-form purity-vetted ⇒ acceptance-safe 概率高；下一步 = 移植**：取 `fattn-qsa3.cu`（50254 B，fork stew675/llama.cpp rdna-boosts 分支，存 `radiance-qwen4/fattn-qsa3.cu`；delivery 侧跨 block 0000/0001/0004/0007/0012，0000 仅 4 行 typedef）。QSA3 = packed-block WMMA prefill（qwen4exp QSA sparse attention）：G=4 query × 12 head = 48 行，score+PV 跑 F16 WMMA tensor core，每次 4 key block（16 keys）；**union builder = qsa3_rows_kernel + qsa3_merge_kernel**（per-group block union → 每 K/V block 只为共享它的 48 行读一次）= 正攻 §432/§434 union 掩码 3.0× 放大（与 E2 同靶，per-group union vs per-tile 压缩，不动 attention reduction 序）。支持谓词命中我方：RDNA3_0(gfx1100)/3_5/4 全支持、policy #59 RDNA3_0 默认 ON、**2026-12-29 单卡 7900 XTX 重测 4K..64K prefill +6.6..+9.9% 胜**、「2-device gfx1100 arm remains owed」= 我方 box；prefill-only（q->ne[1]<128→VEC）；D=256/gqa=8或12（我方 g8 ✓）；F32 dst **无 gate operand**；fragment shim 双代（RDNA3=vec16）hipCC 可移植。**我方架构差异**：radiance QSA = indexer（rad_qsa.h）+ ordinary attn_paged（L5-6「sparse attention is the ordinary attn_paged issued with the selection in place of the block table」），无独立 QSA op；llama-cpp QSA = 独立 op（FLASH_ATTN_QSA）。⇒ 移植 = 加 libr3d packed-block WMMA prefill row。**成本 MEDIUM-HIGH**：新 row（rows+merge+WMMA）+ 复用 rad_qsa.h indexer + HIP↔CUDA 近 + gate reconcil（**已确认 gated**：rad_block_attn_gated_q.h:821-827/1219 QSA sparse 层 = attn_paged_gate_had_quant、gate rides in split-KV merge ⇒ QSA3 F32 无 gate 非 drop-in，gate+quant 融进 QSA3 输出必做）。**numerics**：derived-form = default+correct（issue #445/r451，mask arm 0.33 KLD vs derived）；非 numerics-preserving by construction（改 reduction 序，同 E2）但 purity-vetted + KLD 合 §46 ⇒ acceptance-safe 概率高，须 exp29 门。**下一步 = 移植**：(a) ✓ gate-fuse 必做（已确认 gated）；(b) 新 libr3d row（rows+merge+WMMA）+ r3d_rows.cpp 注册 + r3d_shapes.cpp shape + pack kernel + gate+quant 融进 QSA3 输出；(c) 测 prefill 增益 AND exp29 acceptance。备选 E2（-3.98% 已测，stale diff，acceptance-wall 36.4→24.6%）。现场：无代码改动、生产 8099 PID 27480 未动、main = edb7aead。
**§471（2026-12-30 19:43）B = stew675 d0a5961 I1 QSA3 + 6e11dec I3 routed-expert 落点勘察：I3 判负（N/A）、I2 N/A、I1/QSA3 = 唯一活候选 → 目标 = union prefill attention 数值保持压缩 + exp29 acceptance 门**：I3 判负——我方 routed-expert = iqr trellis → `r3dh_moe_gemm_iqr.hip` 已 exact int8-WMMA（§294 C7 gemm_nt_q 关闭 + §433 E4 desk 收口），their WTYPE 3-8 = k-quant 型（IQ3S/IQ3XXS/Q2_0/IQ2S/IQ2XS/IQ2XXS）我方 dense 族（i8a8 halo / iqr trellis u5）无对应路，§214 先验成立（int8 WMMA ≈ bf16）。I2 = r692 server prompt admission（block 0016），非 kernel 落点。**I1/QSA3 = 唯一活候选**，落在 `attn_paged_gate_had_quant`（g8 union prefill attention，400K prefill **13.3%**、§432/§434 desk = 非带宽受限 199 GB/s/22% 峰、瓶颈 = union 掩码 **3.0× 放大** 44 TF/s/36% 峰）；their QSA3 = packed-block QSA prefill（`fattn-qsa3.cu`，block 0012 fold）RDNA3 default ON、原测 +6.6..+9.9% prefill（同架构 gfx1100、llama.cpp 框架，我方跨框架移植）。**E2 前案（同靶区已收口 = 门禁来源）**：§437 per-tile compaction = -3.98% prefill / det 6/6 → §441 merge main+prod → **§457 回滚**（32-key m-tile 边界变 → FP 结合序变 logits 1e−5 → greedy 轨迹变 → chain7 400K acceptance 36.4→24.6% / 196→157 tok/s，det-check+logprobs 全盲）⇒ **门禁 = exp29 acceptance（draft_n/acc_n 逐字段不变）**。**目标（性价比序）**：① 首选 QSA3 移植（B 活候选 + r692 known-good + 同架构）——取 fattn-qsa3.cu 评估移植成本 + numerics 行为 → 移植 libr3d → 测 prefill 增益 AND exp29 acceptance 门；② 备选 E2 数值保持变体（§457 TODO，diff 在盘 `radiance-qwen4/e2-work-20261228.diff` 已 stale 需 rebase，-3.98% 已测）。**第一步 = 取 fattn-qsa3.cu（r692 tree）读 kernel 结构，判定跨框架移植成本 + 是否 numerics-preserving by construction**。现场：无代码改动、生产 8099 PID 27480 未动、main = c5bfe91a。详见 docs/probe-results.md §471。
**§470（2026-12-30 19:35）C = stew675 PR#690 dense Q4_K 16 行条带 repack 落点勘察：判负（机制已在树内 + gemm_nt_q 族被 §294 关闭）**：PR#690 = Q4_K 权重重排 16 行条带（Glimmer+DFlash-2 −7–8%/时间），落点 GEMM 桶（decode gemm_nt_q 21.3% / prefill 22.6%）。但 ① 16 行条带机制已在树内——`gemm_nt_q_iqr_m64`（libr3d/r3d_i8_gemm_rows.h:275-285「a 16-row weight tile decoded a 128-K unit at a time into int8 wave-matrix fragments」）与 `gemm_nt_q_i8a8_halo_m16`（:107-108「a wave a 16-column tile over up to four 16-row tiles」）均 16 行 tile 权重解码一次多 token 复用（§394）；iqr tile launch_form 注释（libr3d/r3dh_gemm_iqr.hip:454-458）已实测该路「Eight 16-token tiles a block … one decoded weight unit then serves 128 tokens … Measured on the 27B: -6 % on the prefill IQR rows … so the LDS/WMMA path, not the decode, is most of their time」；② Q4_K 打包本身不适用（我方 dense 族 = i8a8 halo / iqr trellis u5，非 Q4_K）；③ 族被关闭——§294 C7：r3d_gemm_i8a8.hip:577 `mt = M <= 16 ? 1 : 2`（M≤16 全 mt=1 同路）、M=1→8 仅 +47% 曲线平、launch 地板 4.14 µs = us/call 10%、§272 三重否定全噪声、作者原话 r3dh_gemm_iqr.hip:429-430「what limits these rows is the trellis decode, not the wave count」；§305 寄存器 decode 全 0-spill 关、§306 NT loads N/A（Dec::fetch 已 40 B/lane 向量 load、ssm_inz 24 MB 住 Infinity Cache）、§218 ssm_inz 1.78×/1.83× loss per_wave dead。残余开放测量 = L-nt1 census（11 个 halo_m16 op #17/#29/#31/#41/#42/#59/#71/#73/#89/#101/#103 从未单独 ablate，零改码走 /graph ≈0.5 会话；备选 Strata #53-1 拆件 / route-down 融合 / L8 stream 核查，moe-gemm-levers.md ③）。现场：无代码改动、生产 8099 PID 27480 未动。**下一步 → B（stew675 d0a5961 I1 QSA3 RDNA3 default ON + 6e11dec I3 routed-expert exact INT8-WMMA；§214 先验 int8 WMMA ≈ bf16 ⇒ I3 疑似判负）**。
**§469（2026-12-30 19:35）A = llama.cpp PR#35503 DFlash2 full-block 几何移植评估：判负（无位可落——机制已在树内）**：PR#35503（animeshpthk，open，+142/−8，fixes IS#35501）default-off `--spec-draft-full-block`——llama.cpp 基线把 draft forward 与返回前缀都绑在 --spec-draft-n-max（n_max=5 → 6 行 forward），训练块 dflash.block_size=16 被截断；full-block 路径 forward + selector lattice 保持 block_size 行、只截返回前缀到 n_verify=min(n_max, block_size−1)。上游数字：Muse Glimmer 1.5 30B + DFlash2 Q4_K_M，gfx1152 d64K ROCm **+16.02%**（5.877→6.818 t/s）、Vulkan +6.00%；accepted/round 40 vs 36、accepted/draft 0.392 vs 0.286、mean accepted len 2.82 vs 2.38；d16K 持平（−0.4%）。我方落点证据链（本轮全核实）：rad_block_dflash2.h:1791「convolution masks the block position with block_size - 1」⇒ spec=block_size−1 唯一合法（block 8 ⇒ spec 7；spec+1 须 2 的幂，2/4 被 :1659-1665 拒）；qwen4exp_fp8.cpp:1663 tree_chain = dflash_config.block_size(8) − 1、:3161 同 meta；draft_depth.h:622-625「block drafter proposes its whole block in one pass … the depth is the PREFIX of the block」；finish_block_drafter（engine_draft.cpp:1901）draft_out_[i*steps+j] = S.tok[1+j] 发布全部 7 提案（引擎日志「proposes 7 token(s) in ONE block pass over 8 row(s)」）；engine.cpp:2207 verify count = fixed ? fixed : (depth_block_ ? depth_of_[i] : block_steps_) —— 自适应只截 verify；生产 yaml spec=7/adaptive/suffix on。⇒ Radiance draft forward 恒 8 行（anchor+7 mask），与 PR#35503 full-block 路径结构同一（自 §240 移植起）；+16.02% 不可转移（他们基线是截断的，我们从来不是）。A/B 无开关可拨 ⇒ 空转。pr35503.diff 存仓库根（298 行，随本节提交）。**下一步 → C（PR#690，已判负，见 §470）**。
**§468（2026-12-30 19:15）第 6 轮外部扫描归口（三路 scout → `docs/intel-round6-summary.md`，分轴全文 intel-round6-{community,upstream,repos}.md）：上游安静 + fork 侧爆发，可试候选 8 条全在 llama.cpp 系**：radiance-ro Gitea main 顶仍 9de96b5「2.14.0」（2.14 后 0 提交；issues/pulls 功能未开）；adamczhang 12-29 后 0 提交，PR#69（gfx1101 profile）核 diff 判负，#71 外部点名要 7900XTX/gfx1100 = 方向信号。lcz 轴无可试候选（补报漏报：4317 gfx906 同模型——rocBLAS 调优表错配修复 prefill +8.3~13.2%、QSA select 快路径正收益；4306 双 R9700 Radiance TP2 MTP 草稿换入 +15.58%；新：4322 xuan XTX 真卡共建、4326 XTX Vulkan MTP 接受率 Python 86.5%/中文 43.75%）。**仓库轴可试排序**：① llama.cpp PR#35503 DFlash2 full-block 几何（d64K ROCm +16.02%、accepted/round 40 vs 36 = chain7 直接对照，只改投机几何不动 kernel）② stew675 r692/r696 QSA3 RDNA3 default ON + routed-expert exact INT8-WMMA（Q4_K/Q5_K/Q6_K；campaign 原测 Glimmer/Flash-Next 需重 A/B）③ stew675 PR#690 dense Q4_K 16 行条带 repack（−7–8%/时间）④ Avalon IS#223 lightning indexer top-k（单 96-CU gfx1100 同规格）+ IS#221/#229 RDNA3 FP16 WMMA ⑤ gufo IS#2701 routed experts 单 launch + IS#2447 fused HC（需移植）⑥ Strata PR#12505 ple Direct（PLE 2.8% 上限低）。观察簇：unsloth #845/#987/#1092、vllm #76087、Strata-rdna3 v2.1.0、Crimson v0.4.0（500K 244.4/233.7、1M 201.9/219.0——无 chain7 口径不同）、qvac IS#880–886、plasm #162/#201、Rapid-MLX #6248/#6181。静默：ReTree（第 5 轮头号候选）0/0 候选地位不变、carnelian/Nibbler/LeXwDeX/osahum/SB-sparse/AngelSlim/AMD-Engine 全 0/0、lifeidle Wave 15 即最新。#4 PRO-KV 经评估判「没啥意思」降优先（不改 cache 格式、KV 带宽非瓶颈）。现场：生产 8099 原 DLL PID 27480 未动、无代码改动。**下一步：用户挑候选（性价比序 A→C→B→D）或续队列。**
**§467（2026-12-30 17:55）#3 DSA exact-rerank microbench 判负（稀疏检索的便宜粗评在 Radiance 无位可省）**：真实 qsa_score 分布（RADIANCE_QSA_SDUMP 钩子，21d3e8a5，400K 冷请求 pos 399359 + 暖重放尾部 pos 131071，layer 3/35）——top512 截断处分数极密（s512−s513 仅 1.6e-3–5.7e-3；±0.05 内 55–76 块、±0.1 内 94–142）；误差预算：粗评绝对误差 ≤ε 时按 s512−2ε 上界筛的候选数 0.02→536–543、0.05→563–586、0.10→627–666、0.20→782–888、0.5→1425–2024、1.0→3948–7713、1.5→10105–23219、2.0→21365–50144 → 要压到 1.1–1.3×512 须 ε≤0.05–0.1（阈值的 1–1.5%），而结构性近似（少算维度/头）误差量级与分数同尺度（只能到 ε≥1 行），精度型 int8/fp8 在 gfx1100 WMMA 不同速（§214：136.7/135.7/129.4–131.6 TFLOPS；fp8 仅 gfx12）；且 qsa_score 只占 59 s 末窗 7.2%（§464），上限不足。不做 kernel、不进生产。**生产 8099 原 DLL 17:52:33 PID 27480 health ok；下一步 #4 PRO-KV 质量探针**。
**§466（2026-12-30 17:20）#1 自适应 tree 阈值扫描判负（无单调长度阈值）**：chain7 vs tree9@1.5 × 10 档（300–400000）× 2 轮 —— tree 仅 131072（+18.5%）与 262144（+24.0%）赢，400000 −19.1%、32000 −52.9%、4000 −23.4%、1000 −5.3%、300/8000 噪声内；tree ms/step 每档都更高（长上下文 18.4–19.6 vs 15.3–16.0）。不设静态阈值；同名修复合并 2.13 丢的两处：libr3d/r3d_rows.cpp +66 行（6 条 row 注册）与 abi/rad_op_schemas.h 两条 operand 表引用互换（flow_sampler→kRadSo_344、qsa_tree_table→kRadSo_343），c7abfb34 / merge 6b4368d4 已推 origin main；全量 ninja 1560 targets 19 分钟通过。扫描驱动 exp93-tree-len-scan.ps1 + exp93_summary.py，日志 exp93-*.log / exp93-tree-len-scan.log / exp93-badschema/。生产已恢复 8099（17:19:46 PID 35484）。下一步 #3 DSA exact-rerank microbench。
**§465（2026-12-30 15:50）第 5 轮外部扫描收口：2.14 唯一 gfx11 候选 IQR MAD hoist 移植 → 400K chain7 A/B 判负（+0.26%，配对 −1.47%/+2.02% 噪声）；生产保持 2.13 main，实验分支 exp/round5-iqr-madhoist-20261230（45b725a4）未 merge**：只改 kernelcommon/rad_gpu_iqr_dec.h（+mad_ab/rows_mad）与 libr3d/r3dh_moe_gemm_iqr.hip；仅重编 libr3d.dll（121 targets ~4min），r3d_moe_iqr_gpu 通过。A/B 4 臂（A1 192.4 / B1 191.9 / A2 192.0 / B2 193.1 tok/s，acc 36.4% 不变；n=10/臂 A mean 190.95 sd 3.88 vs B 191.45 sd 3.71）。第 5 轮其它：llama.cpp fast11 qsa_select「五遍→单遍 2.59×」前提错误（2.13 wide kernel 已有 sampled bound 单遍路径）→ 不立项；ReTree N-A（chain7 非 tree）；Pyroclast/DSA/DFlash2 观察。现场：libr3d.dll 已还原 main 版，生产 8099 PID 36068（15:50:33 起，/v1/models 200），禁用了遗留计划任务 radiance-ab-kv300（23:59 TimeTrigger 会干扰 A/B）。详见 docs/probe-results.md §465；日志 exp29-r5-{A1,B1,A2,B2}.log、_r5-ab-driver.log、build-r5-libr3d.log，备份 bin-backup-r5/。

**§464（2026-12-30 15:05）2.13 clean 的 400K 真冷 prefill op profile（exp41 → exp41-prefill-profile-213.log）：60s 末窗与 §401 逐项同构（QSA/attn 31.6% · MoE 23.1% · GEMM 22.6% · HC 17.4% · GDN 2.1%）；T4 #9（Rapid-MLX MoE fused permute/combine）判 N-A（moe_scatter 0.02% + router_topk 0.01% + moe_gather 1.37% 全抹掉也 ≤1.4% < 3%），T5（#28118 state 留 device）判 N-A（engine.cpp:3997 ckpt_stage_open「checkpoint stage … on the card」+ ckpt_stage_arm 同 stream set_ckpt_snap 已在卡上）**：脚本 `_parse213prof.py` / `_top213.py` / `_prof213_detail.py`；新 log `radiance-probe3.stderr.log`（7 dumps，末 total 59098.040 waited 4984.120），旧 2.12 log `radiance-probe3-212.stderr.log`。wait 4,984 ms 分散在 gemm_nt(745)/gemm_nt_q(610)/gated_had_quant_i8g(574)/hc_read(376)/gdn_conv_prep(337) 等依赖链上，无单点。→ 下一步从外部找新算法/新核（社区侦察 / 论文），不在本 profile 里再拆小项。详见 docs/probe-results.md §464。
**§463（2026-12-30 14:52）2.13 首跑「prefill 回归」是冷态假象 → 热态 400K 空缓存预填 69.1s / 5788 tok/s，与 2.12 clean 66.0s 持平；decode 192.8 tok/s / acc 36.4%，生产保留 2.13 不回滚**：首测 round4.log 的 124.1s（cache_n=0）是构建/缓存刚更新后第一次 400K 的一次性冷态代价（内核编译缓存/权重页缓存未热）；同进程第二次（round4b.log）**69.1s**，重启进程后第一次仍 69s → 不是代码回归。诊断对比（old212.diag.json vs new213.diag.json）configuration 只多 5 个新选项无默认变化，kernel selection 仅少 attn_decode_h256_gqa8_rep2_i4r 与 qsa_work_bkey_tail_bf16 两条（均非 prefill）。旧 2.12 备份臂（bin-backup-main-fe45c1f6 → `_ab212home`，PID 11668）测得 100.8s/144.4 tok/s/acc 24.6% = E2 退化态，非 clean 基线。运维：引擎/缓存刚换后首个 400K 请求多付 ~55s，之后稳定；可考虑重启后暖机预填。详见 docs/probe-results.md §463；临时件 _ab212home/start-radiance-old212.bat/qwen4-unc.old212.yaml/old212.diag.json/new213.diag.json 在 E:\software\radiance-qwen4\。
**§462（2026-12-30 14:25）第 4 轮 merge 2.13.0 构建修复 + 验证通过 + 生产已重启（PID 19804）**：分支 exp/round4-20261230，26de6eba merge upstream/main（2.13.0 + Hy4.1 + maintenance）；修 3 处 —— abi/rad_op_schemas.h 的 kRadSo_343 重定义（flow_sampler 表改 kRadSo_344）、libr3d/CMakeLists.txt 删 upstream 重复的 r3dh_hsimd_libr3d 块（duplicate symbol）、tests/CMakeLists.txt 给 pred_draft_test 加 core/sched include；提交 1a42cbeb。全量 ninja 通过；rad-kbench --op gemm_nt_q **417/417**（worst rel_l2 3.442e-03）；det-check 双臂 6/6 **782BD37FD282D7C7**/3821（fixed 524.2 / nonce 518.4 tok/s）；生产 8099 由 _sched-start 用新 exe 拉起（14:24:21，PID 19804，/health ok resident）。T2 checkpoint-interval 判负（§402 沿用）、T3 drafter YaRN 继承排除（drafter/target 均 1M 原生 default RoPE）、T6 zhuchiheng=本仓 origin（HEAD 8001067）。详见 docs/probe-results.md §462。

**§461（2026-12-30 10:32）接受率自适应 lawless 判负 → lawless 线（§445/§459/§460/§461）收口，生产保持 lawless=7**：加 env `RADIANCE_DF2_LAWLESS_ADAPT=<pct>`（需配 `RADIANCE_DF2_LAWLESS=4`）：每 sequence 累计 verify 的 n_spec/接受数（含 suffix、ngram 行），drafts≥kLawlessAdaptMin 且 acc<pct% → latch 到 4、不再回头；`block_depth_decide` 加 `lawless_cap(i)`，未 latch 时 cap=steps。pct=45/min=28 时 6 条 exp77 prompt 全在 28 draft 就 latch（连 en1）→ 先修正「最初只统计 block 行、漏 suffix 行」（trace 显示 §460 的「高接受」其实是 suffix 行 100% 接受：en1 1253/1253），修后仍 6 条全 latch。门槛改 1000（≈150 步）→ 只有 zh-mixed/zh-code/zh-code2 latch；adapt30 vs law7 两轮交替（8098，6 prompt × 1500 tok temp 0）：**geomean .944/.992 → .968，胜 4/12**（zh-code .888/.969、zh-code2 .840/.930 负；zh-mixed .964/1.045 平；en1/en2/zh-long dn/acc 与 law7 逐字同）。切后 zh-code2 余下 476 步只 2.42 tok/步（law7 全程 2.82、static law4 4.21）→ **静态 law4 的收益是「从第 0 步固定 4」的轨迹效应（输出 hash 变→接受率抬升），不是「低接受」可观测状态本身**。→ 实验代码已 `git checkout -- core/engine.h core/engine_draft.cpp` 回退，按 main 重建并重启 8099（无 env = lawless 7）；dflash2.yaml / start-radiance-qwen4.bat 未改。日志 lawless-adapt30-ab-1230.log、lawless-adapt-trace-1230.log。
**§460（2026-12-30 09:45）短 prompt lawless=4 对照：6 条 exp77 DSH prompt（1500 tok，temp 0）两轮交替 → 12 对比 geomean 0.88（−12%），胜 4/12 → 静态 4 不生产化**：law7 接受率高时大负（en .873→0.521×、en2 .707→0.603×、zh-long .588→0.832×），低接受时正（zh-mixed .347→1.174×、zh-code2 .263→1.623×），zh-code .294→0.932× 略负。与 §459 的 400K（.364→+3.2/+5.5%）一致：少验 5–7 位在低接受时省时，高接受时掉 tok/step。改 lawless 深度会改输出 hash（每 prompt 两臂各一种 hash、两轮一致）。→ 生产仍是 lawless=7（dflash2.yaml 未改）；下一步：按接受率自适应 lawless（阈值在 .4–.6，需改 block_depth_decide/couple_settle）或放弃。现场 09:45:34 生产 8099 up，/health ok，8098 空。日志 lawless-short-ab-1230.log、lawless-short-{law4,law7}-r{1,2}.json、分析 lawless-short-analyze.py。
**§459（2026-12-30 09:32）RADIANCE_DF2_LAWLESS 扫描（clean build bc5e03d9，chain7，400K，exp29 3 runs/arm，2 轮镜像序）：lawless=4 胜（204.2 / 207.2 vs 7 的 197.8 / 196.4 → +3.2% / +5.5%，轮胜 2/2，acc 47.1% vs 36.4%，draft_n 189 vs 250、acc_n 89 vs 91）；5 负（−2.5%）、3 负（−5.4%）；6 反常崩塌（143.7 / 143.0，−27%，draft_n 330 / acc_n 75 vs 7 的 250 / 91，两轮一致，未解释）。仅 400K greedy 结论，短 prompt 高接受场景未测（§428 en chain7 7.11 tok/step acc 87.3%）→ 生产暂不改（dflash2.yaml 仍是默认 lawless=7）；现场 8099 PID 29876（09:32:06 起，chain7），/health ok。日志 lawless-sweep-1230.log + lawless-{7,6,5,4,3}-r{1,2}.log。下一步：exp77 6 条 DSH 短 prompt 对照（lawless 4 vs 7）；查 N=6 机制；若短 prompt 负则考虑上下文/接受率自适应 lawless（代码改动）或放弃。**
**§458（2026-12-30 09:05）WETAP c6 正向是 E2 态特有 → E2 回滚后的 clean build 上 c6 判负**：bc5e03d9 build，4 轮交替首 slot（tree9@1.5/400K/exp29 3 runs/arm），c0 = 214.3/230.7/227.9/239.2（median 230.7）vs c6 = 184.3/206.1/207.4/205.8（median 206.1）→ ratio 0.893、轮胜 0/4 → c6 WORSE。§453/§454 的 +7.0% 是 E2 把 c0 接受率打低后的相对效应；§455 depth_bonus 只在 E2+CHAIN=6 下扫过，前提不成立 → c6 / depth_bonus 均不生产化，exp/wetag-20261229 不 merge。副产物：clean build 的 tree9@1.5 400K 基线 = 230.7（4 轮 214–239），比 §417 的 208.6 高，也比同日 chain7 195.7 高约 18%（非同轮隔时）。现场：生产 8099 PID 28400（09:04:27 起）chain7（dflash2.yaml num-spec 7/adaptive/suffix on/无 TREE env），tree yaml/bat 已 restore，/health ok。日志 chain-c6-e2rev-1230.log + c6rev-{c0,c6}-q{1..4}.log。下一步候选：clean build 上重扫 tree 形状（T/n_spec，老扫描在 pre-E2 build 上做的应仍有效）、上下文长度自适应切 tree、E2 数值保持的 prefill 压缩。

**§457（2026-12-30 08:45）E2 是回归 → main 回滚 libr3d E2 文件，chain7 400K 196→195.7 tok/s 恢复**：main 2585d89c build exp29 = 157.3 tok/s / 15.65 ms / 2.46 tok/step / acc 24.6%（draft_n 313 acc_n 77）；checkout 5ca335fc 源码 = 198.1 / 15.76 / 3.12 / 36.4%（250/91）；main 只回滚 `libr3d/r3d_attn_decode_h256.hip`（1702464d）重建 libr3d.dll → 195.7 / 15.95 / 3.12 / 36.4%（250/91）。根因：E2 把 union 7 行并集表改成 4×2 行 per-tile 压缩表（q_len 7→2、num_seqs G→4G、nw==1 union 改 1 wave + GPREV），32-key m-tile 边界变 → prefill FP 结合序变（logits 1e−5 级）→ greedy 轨迹变 → acceptance 变。det-check 6/6 与 logprobs 没抓住；§441 拿同带 E2 的 E5 两臂对比误判无回归。**§441–§456 的全部 400K 数都带 E2**（chain7 157/24.6%；tree9@1.5 219–231；WETAP c0 183.3 / c6 196.1），内部 A/B 成立、绝对值不可与 §417/今天 196 比；tree9@1.5 的 c6 方向回滚后需复测。今后碰 union prefill 的改动必须带 exp29 acceptance 门（draft_n/acc_n 逐字段不变）。现场：main 工作树 = main + 回滚 E2（staged）+ §457 docs；libr3d.dll 重建；生产 8099 = 195.7 build（08:38:21 起）。待办：commit/push main、回滚后复测 tree9@1.5/WETAP c6、判断 E2 有无数值保持的压缩方案。

**§449（2026-12-29 13:50）§445 #2 n-gram 补全第二轮（goal-4c24b3e3）：host-staged verify + qsa_tree_table spec_parent operand，A/B 未达 ≥3% 判据**（分支 exp/ngram-fill-20261229 commit 5d18918b，16 文件，docs main 本条）。上回的设备 token 通道墙用「关 issued-ahead」绕过：tree_ngram_>0 时 issue_ahead 直接返回，下一轮 sched_.step() 走 host-staged（e.dev=false，token_at 读 e.draft），finish_block_drafter 用 ngram_fill 追加 K 个 fill 节点（fill_par 自链）。副产物：qsa_tree_table 的 rows 参数是 band 上界（thi 10→16 后 kernel 读成 16）→ det-check 非确定；给它加第 7 operand spec_parent、kernel 用 gen_dim 取真 rows 修好。A/B（exp29 400K，GenTokens=128×5×2 批）：K=1 mean 188.6 vs 控制 182.7（+3.25%），median 191.5 vs 189.7（+0.98%），ms/step 21.85 vs 20.03（+9.1%），tok/step 4.08 vs 3.60 → 不达 ≥3%；K=2 两批 median 131.4/156.1（acc 20%）判负。det-check K=1 6/6 782BD37FD282D7C7。生产 8099 回 chain7，watchdog Ready；分支未合 main。

**§448（2026-12-29 10:35）§445 #2 n-gram 补全（goal-4c24b3e3）— 未跑 A/B，撞「设备 token 通道」墙，已回退**：host 侧 Scheduler::ngram_fill + finish_block_drafter 追加 K 个 fill 节点（set_draft）+ ADV_TRUNK staged_tree 分支 + thi 放宽到 16（q_len≤16 上限）。det-check 8000/800 parity 失配：verify 的 token 只来自 device StepSlot（ADV_BTAKE 在 issue_block_drafter 写），而 next verify 的 ADV_TRUNK 在 issue_ahead（早于 collect_step/commit/finish_block_drafter）就已发出；host-staged token 平面本来就是 0。要 fill 必须做进设备侧 proposal/BTAKE 或 drafter 树生成；关 issued-ahead 被 engine.cpp:2722 拒绝。diff 存 E:\software\radiance-qwen4\ngram-fill-attempt-20261229.diff（12 文件）；main d2fd93e3 干净，radiance.exe+76 DLL 已按 main 重建；生产 8099 chain7 PID 11492，max_model_len 409600，watchdog Ready。下一步：想继续 #2 需设备侧；否则回 §445 队列（#3 depth/utility pruning、P4 greedy argmax SIMD）。
**§447（2026-12-29 08:32）社区扫描第二轮归口（goal-10f6a688）**：上游 1448c21d（DSpark depth modes = deepseek41-only；rowprefetch Windows 批处理 = 我们缺的唯一上游代码，但只服务 disk-tier，全驻留生产无收益 → watch；ckpt_draft_win_ chain-only；qwen4 rows i4fp8 走 ktq 不需要）；plasm #157/#158/#159/#162/#174 全 gfx950 asm（#162 Qwen4 one-persistent-kernel 1193–3428 tok/s = 方向参照）；strata 12-25 后零 commit；llama.cpp disk moe cache / swa-full / sycl gdn 全 N/A；fork-a935 停 12-14。**无一必须移植**；队列维持 §445 #2 n-gram。详见 docs §447。



**§443（2026-12-29 00:19）P1 TreeSpark 边校准 / sib 上限判负**（分支 exp/ts-tree-cal-20261228，commit 0396d71f；docs main 5ac962f7）：tree9@1.5 400K exp29 基线 219.2/230.8 tok/s（17.69/17.89 ms/step，acc 31.6/36.2%）；+CA .67 / CB −.46 → 198.6/191.6（−9~13%）；TS_SIB=2 → 143.8（−35%）。det 6/6 782BD37FD282D7C7；kbench 417/417。env 默认关（RADIANCE_QWEN4_TS_CA/CB/SIB）。**自适应 T 宽未做**。日志 exp88-*。
**§444（2026-12-29 00:41）P3 Phoenix1x PR#61 三 env-gated 核全负**（分支 exp/p3-phx-20261229，commit 2b84b902；docs main 710f4de0）：HC_WRITE_VEC / W2A8_FAST / QSA_COALESCE 上机后 kbench 417/417、det 6/6；400K exp29 基线 157.1/156.5 tok/s、15.67/15.73 ms/step，hc 156.4 (15.74)、w2a8 155.7 (15.81)、qsa 152.7 (16.12)、三开 154.2/146.0 (15.97/16.86) → 全负，全默认关、分支停；graph C1 不可搬；HC_SLICE2048 未复测。

**§445（2026-12-29 01:10）2026 draft-tree 论文扫描 17 篇 → 候选排序**（docs only，未上机；goal-6f4bb4c6）：已读 AdaSpark / CaDDTree / Bastion / TAPS / WETAP / PCTree / DominoTree / JetSpec / SpecBlock / TreeFlash / Spec-AUF / DDTree / TreeSpark 两篇 / DSpark / DFlash / Domino / D2SD。我们已有 DDTree 型 best-first + parent-conditioned + 温度（§443 校准已负）。**候选 1 = 自适应验证宽度**（AdaSpark 在线成本模型、CaDDTree 停条件 δ_{n+1}/c_{n+1}≤θ̂、Bastion roofline）：400K verify 每行 ≈0.47 ms，219 tok/s → 节点 prefix 概率 <~0.10 就停；缺的是树节点数固定（num-spec=steps）。估 +5–10%，先加 f_lp dump → 离线算 θ → 再 A/B。候选 2 = n-gram 补全（AdaSpark Table7：Qwen3 accepted 的 5–8%，agreed 22%）；候选 3 = 深度加权（<3%）。需训练的（PCTree/DominoTree/JetSpec/SpecBlock/TreeFlash/Spec-AUF/TreeSpark-learning）不做。
**§446（2026-12-29 07:16）§445 #1 自适应验证宽度判负**：tree9@1.5 + draft-window adaptive：阈值 0.1 → 167.1 tok/s / 15.64 ms / 2.61 tok/step；0.05 → 171.0 / 16.63 / 2.84；0.0 → 134.7 / 16.97 / 2.29。固定 tree9@1.5 = 219–231 / 17.7–17.9 / 3.9–4.1（exp88）。现有 stop_of(a[]) + plan_step 把节点砍到 4–6，a[] 有循环偏差（截断后无深位观测、先验 0.8、kHold=8）。CaDDTree 式 f_lp 阈值需 kernel/ABI 吐 f_lp + dev→host 同步，未做。判负、线停；下一步 §445 #2 n-gram。实验 env 旋钮已回退，生产 8099 = chain7（PID 18836，07:17:48），watchdog Ready。
**状态**：main HEAD 710f4de0 已推 origin；生产 8099 = env-off 基线 PID 18064，health 200，RadianceWatchdog Ready。goal-3a19d36c（P1+P3）收口。

**§442（2026-12-28 22:15）社区侦察轮已落 docs（全表见 docs/probe-results.md §442）**：5 只读子代理（brilliance/crimson/llama-hip/strata-dflash/community）。归口否决了 scout-brilliance 的最高优先候选（上游 12-25「greedy DFlash2 只验 1 draft」修复——本树 engine_draft.cpp:230 + draft_depth.h:629 自 b2ac5117/11-25 起即全块行为，无此病；本地 yaml 亦无 sched-policy）。开放队列 P1–P5：P1 Strata PR#12062（校准 Tree-16 selector + 自适应 T 宽，mean_T 7.98→4.51、+23.4%、逐 token 无损，RTX3090 实测 HIP 未验证，与 tree9/E2 可叠加；先打分 A/B 再移植）；P2 drafter 换装 A/B（san-digital tokspur Q8_0 GGUF / Avifenesh agentic safetensors 均推定 7 行兼容——接受率是唯一剩余杠杆）；P3 Phoenix1x PR#61 内核束（HC_WRITE_VEC +1.1–3.5%、QSA_COALESCE 随 ctx 涨、W2A8 barriers −68%；其 graph 收益与我方 C1 NEGATIVE 矛盾，32CU 卡，须本机复测）；P4 greedy argmax SIMD（ik #3344：248k 词表 ~330 µs/token 口径）；P5 审计项（hipHostRegister 设备地址、第二 stream 早退、conv fusion T 守卫、session restore PLE 历史、accept histogram 顶格诊断）。上游合并窗口冲突点已记（draft-hybrid 默认开/SDK 重编/专家晋升默认开→det gate 必重跑）。新对标：krater NVFP4 ~370（Win 原生 HIP，口径不同）、Carnelian UD-IQ4_XS 270.7（Linux 短 ctx）。生产未动：8099 = main build PID 23308，watchdog Ready。

**§441（2026-12-28 21:46）E2 已 merge main**：main=6818d473（E2 kernel 1702464d + §437–§441 docs + §440 docs），已推 origin。main build 验证：kbench **417/417**、det-check 6/6 `782BD37FD282D7C7`、exp29 400K **15.62 ms/step**（draft_n 313/acc_n 77 与 E5 A/B 两臂逐字段同 → decode 无回归，E2 收益在 prefill −3.98%）。生产 8099 = main build，PID 23308（21:43:35 起，加载 build-win 新 dll 已核实），RadianceWatchdog Ready。E5 代码只在分支 `exp/e2e5-20261228`（f753e4d6，已推 origin 分支）。日志 exp88-e2main-{det,exp29}.log。

**§440 最新（2026-12-28 21:35）E5 判负**：drafter conv 融合行上 libr3d（`halo_dflash_conv_fused.hip` → `dflash_conv_had_quant_i8g` + `dflash_conv_add_rmsnorm`，libr3d 三文件 +79 行）→ 400K chain7 A/B（exp29，5 发）：15.67→15.63 ms/step = **+0.26% tok/s**（<3% 门）→ 判负；det-check 6/6 `782BD37FD282D7C7`。profile drafter 3.56→3.35 ms/step（8.94→8.3%）。日志 exp87-e5ab-{with,base}.log。**E2+E5 目标收口：E2（§437 −3.98% prefill，commit 1702464d 起）已 cherry-pick 进 main；E5 代码只留在分支 `exp/e2e5-20261228`（f753e4d6），不进 main。**

**§439（2026-12-28 20:52）400K decode drafter GPU = 1.82 ms/step（10.9%）**：临时 step_mid_ event（PH_SAVE 后、issue_block_drafter 前 record；step_end_ sync 后 elapsed）→ 三个纯 decode 窗 16.64/16.69/16.68 ms，drafter GPU 1.82/1.81/1.83；窗外混合窗 2.25/1.88。§435 的 3.56 是 profiler 放大 1.96×。E5 打折 drafter 30% = +3.3% tok/s。instrument 已 checkout 回滚。

**§438（2026-12-28 20:42）400K decode phase 计时**（log: debug；yaml 的 log: info 覆盖 RADIANCE_LOG=debug env，必须改 yaml）：纯 decode 128 步窗 18.75 / 17.70 ms = ranks 0.40 / 1.92 + collect 17.91 / 14.29 + draft 0.42 / 1.44。step_end_ 事件把 drafter passes 也罩进去（engine.cpp:3190-3193），drafter 的 GPU 时间仍在 collect → 相位表只量到 host 侧 draft 尾（≤1.44ms），**不能给 E5 定量**；要定量须加第二个 event 或做 draft-off A/B。生产回 8099 chain7（PID 10460），watchdog Ready；debug 资产 start-radiance-dbg.bat / qwen4-unc.dflash2-dbg.yaml。

**§437（2026-12-28 20:12）E2 收口**：union per-tile（2 行一 tile）三修（guard nibble / 尾垫 / t=3 ghost）完成：400K prefill warm **65,521→62,909 ms（−3.98%，n=4+4）**，det-check 6/6 → 782BD37FD282D7C7（3821 chars）。commit 305b12b1 在分支 exp/e2e5-20261228（未 merge main；§436 的 tmp diff 作废）。host 内存 <8 GB 时 400K prefill 会 `step loop failed with out of memory`（重启后 Free 19 GB 全过）→ 跑 400K 前确认 ≥10 GB。生产 8099 已回 dflash2 prod 配置（PID 12124，20:13:43），RadianceWatchdog 已 Enable。**剩余：E5（drafter M=8 GEMM/conv 成组，§435 drafter-only = 8.9% decode）**。

**§429 全仓/论坛复扫（用户令 m18848，代理 7890）**：plasm 15 新提交（batched DFlash-2
concurrent decode + Prefill-First、prompt checkpoint 复用、KV8 8.5-bit 1M ctx、SWA prefill
16-row tile −42.7%）；Pyroclast 高活跃（DFlash2 draft 提速、CPU 专家等待时预取 Infinity
Cache、a_dot 8 keys/group）；Strata-rdna3 高活跃（**STRATA_BF16_MAP_WIDE 9..16 行只读一遍
权重**、GDN conv 折进 recurrence launch）；llama.cpp #32458 sampling top-k from logits；
Bekhouche devcommunity decode GEMV 专题（**2 KB 对齐行 stride 砍半带宽**、batch≤4 dot2+LDS
89–91%、KV 量化 break-even 3k–4k、HIP graphs 只 +0.4–1%）。lcz 新帖 t4241 双 7900 XTX
TP=2 冷 prefill 1072.5。**判决：无直接搬的新靶（plasm §392 已全对账）；最有希望单件 =
gemm_nt_q K=2048 的 2 KB 行 stride 探针（i8 行恰 2 KB、w2a8 行 512 B 不命中；我们合并后
已 827 GB/s=93% 基线，探针说不是问题就判负）**。候选十条全表见 docs/probe-results.md §429-D。
**§431 E1 判负（2026-12-28 15:22）**：stride_probe 证实 2 KB row pitch 在 row-major [N][K] 合成平面上效应巨大（TPR1 398→2304 900 GB/s；TPR8 717→2064 872）——但生产 decode 的 gemm_nt_q 两族（halo_m16 fragment order / iqr trellis）都**不读 row-major 2048 B 行**，且实测带宽已 93% 峰值 → 不实现，归档。下一步 E2 prefill attention（13.9%）或 E3 QSA（11.7%）。
**§432（2026-12-28 15:30）E2 起手 roofline**：prefill 的 `attn_paged_gate_had_quant` 不是 dense，是 QSA sparse gated 行（q_len=1、max_seqs=2048、每 row 一条 513-block/~2052-token sel）——w5..w24 每窗增量平（313–385 ms，均值 ~348），不随上下文长。每 call 4.64 ms（9 实例 × 8 步/窗）；2048×2052×16×256×4 FLOP → 14.8 TF/s（峰 12%）；KV 读 2.15 GB/call → **464 GB/s（峰 52%）→ 带宽受限、半峰**。E2 的杠杆是少读/多行共享 block；下一步看 `attn_decode_ghq_h256_gqa8_i4r` 的 block 读法，做不成就转 E3（qsa_score 8.2%）。
**§435 E3/E5 triage（2026-12-28 15:57）**：E3 qsa_score 已 ~51 TF/s = FP32 标量峰 83% → 无低成本靶，不立项；E5 drafter-only 8.94% of decode（≤3.56 ms/step，过 5% 门）但 top 散（最大项 0.135 ms/step）→ 要做得成组（Pyroclast 那批）；下一步可看 DFlash2 drafter 的 M=8 GEMM row 或回 union kernel。
**§436 E2 union 2-row tile（2026-12-28 18:20）**：400K prefill 67.2 s vs 70.6–71.7 s（~5%，单次）但正确性爆雷——det-check 对 mask 全盲（zero-mask/shift/禁用 union 同文字 1F7E456569F20B7D）；logprobs 才敏感：基线 fresh e=-2.26e-6 vs E2 shift e=-2.20e-4，且 shift==zero-mask（mask 在 E2 build 不生效）。→ E2 未过，回退 HEAD（diff 存 e2-work-20261228.diff）；生产 8099 chain7 已恢复（PID 84164，watchdog Ready）。详见 docs §436。
**§434 E2 收口（2026-12-28 15:52）**：g8 union 页数探针 RADIANCE_G8_UNION_PROBE（env-gated，libr3d）实测 union 1537.6 页/组、union/row 0.428 → 读 923 MB/call ≈ 199 GB/s（22% 峰）→ 不是带宽受限；union 掩码计算放大 3.0× → 206 GFLOP/call ≈ 44 TF/s（36% 峰）。下一步：union kernel 内部（按 mask 跳过空页）或 E3 qsa_score 8.2%。
**§433 E4 desk 判负（2026-12-28 15:39）**：verify M=8 与 M=1 同走 `gemm_nt_q_i8a8_halo_m16`（约束 M 1..64、prio +10；tiled prio+5 只在 M>64，注释原文）→ 本就一次读 W，无 read-once 缺口、没有可实施的 ≥3% 变更，E4 关闭。下一步：E2 union 页数仪器，或 E3 qsa_score 8.2%。

**§430 最新（2026-12-28 15:12）S0 chain7 400K decode op profile（exp78）**：decode op-time 40.26 ms/step profiled（§417 未 profiled 15.81）；top：moe_gemm_q 23.0 / gemm_nt_q 18.6 / hc_write_read 11.1 / gdn_conv_recurrent_update_had 7.5 / logits_gemm 4.9 / embed_lookup_q 3.8（⚠ 冷表，§269 稳态 0.4%，不采信）/ gated_had_quant_i8g 3.2 / qsa_score 3.2 / router_gemm_topk_scatter 3.2 / attn_paged_gate_had_quant 2.9 / gemm_nt 2.9 / qsa_select 2.0 / dflash_conv 1.9。**无 ≥3% 新候选**（全在已判负家族，与 §427 tree9 骨架一致）。prefill 侧被冷表污染：embed_lookup_q 43.5 s、prompt_ms 129.9 s → **prefill 份额仍用 §427**。资产 qwen4-unc.chain7-profile.yaml / start-chain7-profile.bat / exp78-chain7-profile.ps1 / exp78-chain7-profile.stderr.log。下一步：E1（gemm_nt_q K=2048 2 KB 行 stride 探针）。
**§427 最新（2026-12-28 14:00）**：400K tree9@1.5 的 op profile（exp76）。decode op-time 43.36 ms/step（profiled，未 profiled 18.00）：moe_gemm_q 22.9 / gemm_nt_q 16.7 / hc_write_read 11.4 / **gdn_conv_recurrent_update_had_tree 8.4** / router 5.8 / logits_gemm 4.5 / qsa_score 2.9 / attn_paged_tree 2.4 / qsa_select 2.3 / embed_lookup_q 2.2。prefill 聚合 312 ms/step × ~195 步 = 70.6 s：gemm_nt_q 24.3 / moe_gemm_q 23.9 / attn_paged_gate_had_quant 13.9 / hc_read 11.7 / qsa_score 8.2 / hc_write 6.8 / qsa_select 3.5 / gdn_chunk_scan 2.2 → **QSA/attn 26.0%，prefill 是墙钟大头（76.2 s 里的 70.6 s）**。注意 profile-ops 每 call 附加同步（×2.4，router µs/call 被放大 ~50×），份额仅作择向。资产：`qwen4-unc.tree9-profile.yaml` / `start-tree9-profile.bat` / `exp76-tree9-profile.ps1` / `exp76-tree9-profile.stderr.log` / `exp76-profile-summary.txt` / `exp76-decode-agg.txt` / `exp76-parse-profile.ps1`。**生产 8099 已恢复 tree9@1.5**（PID 83016，13:48:50 起，RadianceWatchdog ready）。下一步候选：gdn tree op 8.4% 或 prefill QSA 26%。goal-266779ca-cf5a-42cf-b73b-9084bc5a85e5 active。

**§428 最新（2026-12-28 14:40）DSH 真实会话 A/B 判负 → 生产回退 chain7**：exp77a/b（6 条真实 DSH prompt × 1500 token × 2 run × 2 轮）成对几何均值 **tree9/chain7 = 0.791**（24 对 4 胜）：en 0.493、en2 0.712、zh-long 0.724、zh-mixed 0.874、zh-code 0.996、zh-code2 1.107；tok/step 在 en 4.30 vs 7.11 被摊薄。公司侧 token-monitor（12-25 chain7 n=113 中位 163.9 → 12-28 10:44 后 tree9 n=22 中位 142.7，−13%；同 ctx 段亦 −10~20%）同向。唯一赢面 = 400K 低接受（exp59 +5.6%）。**已把生产 8099 回退到 chain7（`*.pre-tree9`，14:37:07 PID 82696，num-spec 7 / adaptive / suffix on），tree9 版备份为 `*.tree9`**；tree 代码留 main。详见 §428。同轮内 20–30%「快/慢态」漂移仍在，只有同轮成对可比。
**§424–§426（最新，2026-12-28 12:00–13:00）32K NIAH 低命中追查（不是引擎 bug）**：§424 A5 配对复核（ms8-ckf32）32K 并发 6/24 对顺序 6/24 → 无并发回归；§425 命中率长度非单调（10K/14K 16/16、26K 16/16、32K 12/48）、语料/题面措辞敏感（code 2/8 → secret 5/8 → notes 8/8）；§426 加 env 门控 QSA dump（rad_qsa.h `RADIANCE_QSA_DUMP`）对照：depth 0.05 MISS 时 10/10 层在末个 prefill 行(pos 30604)与 step0 anchor 都选到 needle 块(389–392)，depth 0.90 HIT 反而只有 1–2 层 → 选块漏块假设不成立。commit 1a79c0b4（含 dump 埋点）、605950d4。生产 8099 已恢复 tree9@1.5 PID 78512（13:03:18）、RadianceWatchdog Ready；ms8 8097 停。
## 0. 当前接手点（2026-12-28 11:55，§421–§423 后）

**§421–§423（最新，2026-12-28 11:55）**：§421 = C1 400K soak 100/100 无泄漏（tps 中位 225.7、ms/step 17.39、acc 33.0%、kv_util 0.975 恒、PM +4 MB/100）；§422 = C6 自动 watchdog（E:\software\radiance-qwen4\watch-radiance-qwen4.ps1 + 计划任务 RadianceWatchdog，每 2 min /health、2 次失败→stop+一次性任务 start、300s 冷却；实测 20 s 拉起）；§423 = A5 多序列正确性初测（ms8 8097）：32K NIAH 8 并发 4/16（顺序对照 3/4；旧 27/27 另一语料）、8 个同 prompt 并发 2 个哈希、单流 32K 冷算 vs prefix-cache 命中输出不同 → **A5 仍开、待查**。生产 8099 PID 72004（11:53:28 起）tree9@1.5，RadianceWatchdog 已 Enable；测完已恢复。


**§419–§420（最新，2026-12-28 11:26）稳定性 + A2**：§419 = A2 KV/内存预算（kv-host-tokens 是所有序列合计，checkpoint-slots 是总量不是 per-seq；i4r 5.70 KiB/token；1×409600 = 2.36 GiB / 8×32768 = 2.45 GiB / 8×400K ≈18.8 GiB 不可行）+ C3 /admin/hotswap fuzz 21 例（发现快照在校验前记录：被拒的 400 也会把 has_snapshot 置真；无快照 restore → 400；无 key → 401）；§420 = C2 hot-swap soak 50×2 全过（每 cycle 中位 97.9 ms，det-check 6/6 782BD37FD282D7C7），并修掉 Engine::hot_swap 等待竞态（state==1 就返回 withdrawn 而 swap 已生效；改为像 retune 一样等 state==2）。改了 core/engine_draft.cpp → rebuild；生产 8099 PID 73904（11:24:11 起）。TODO 里 A2/C2/C3 勾掉；剩 A5、C1、C5、C6（B3 半勾）。

**§418（最新，2026-12-28 11:07）C4 回归门（生产 tree9@1.5）全过**：`det-check.ps1 -PromptTokens 8000 -GenTokens 800 -Runs 3` 双臂 6/6 同哈希 **782BD37FD282D7C7** / 3821 字符（fixed 425.0、nonce 424.0 tok/s）；`rad-kbench.exe --op gemm_nt_q`（停引擎跑）**417/417**，worst rel_l2 3.442e-03；`exp29-prod400k-pinned.ps1 -Size 400000 -GenTokens 128 -TailTokens 1200 -Runs 5`：230.1/220.7/229.3/233.6/226.9 → 中位 **229.3 tok/s** | 18.00 ms/step | 4.13 tok/step | acc 34.4%（warm 68.8 s，cache_n 397312）。日志 exp61-c4-*.log。生产 8099 PID 78228（11:06:09 起，boot available 10.18 GiB）。

**§417（2026-12-28 上午，已 merge main = `99b5cb39`）tree verify 正式 A/B 通过 → 生产默认切 tree9@1.5**：`exp/tree-verify-20261227` 17 commits（§404 行宽 → §411 GDN-HC tree → §412 i4r O_TREE → §413-§415 QSA sparse tree + qsa_tree_table 差一修 → §416 温度 env/chain-prefix → §417 A/B）已 merge main 并推 origin（分支也推了）。exp59 3 臂×3 轮拉丁方×3 runs（400K pinned tail-1200）：prodchain7 中位 197.5 tok/s / 15.81 ms/step / 3.12 tok/step / acc 36.4%；tree9@1.25 212.2 / 17.70 / 3.76 / 32.0%；**tree9@1.5 208.6 / 18.61 / 3.76 / 31.6%**；预注册判据（≥1.05×197.5=207.375 且 ≥2/3 轮胜）→ 3/3 轮胜 → PASS。生产配置：qwen4-unc.dflash2.yaml num-speculative-tokens **9**、draft-depth **fixed**、draft-suffix **'off'**；start-radiance-qwen4.bat + `RADIANCE_QWEN4_TREE=1`、`RADIANCE_QWEN4_TREE_TEMP=1.5`（备份 *.pre-tree9）。⚠ 起 400K 前必须 EmptyWorkingSet trim 到 boot available ≥ ~10 GiB（6.95/9.26 GiB 两次 prefill OOM，10.21 才过）。docs §417，commit 5ca335fc。
'

<!-- 旧接手点（历史） -->

### 2026-12-27 夜 §405（历史）

**§405（最新，2026-12-27 23:34）§404 verify 行宽 e2e 冒烟**：同 prompt（967 tok、max_tokens 400、temp 0、ignore_eos）同 ctx：spec7 389.34 tok/s / 16.53 ms/step / 6.45 tok/step / acc 78.34%；**spec15 508.37（再测 492.95）tok/s / 20.65 ms/step / 10.53 tok/step / acc 63.86% → +30.6% tok/s，两配置输出逐字相同（1583 字符）**。资产 qwen4-unc.spec15.yaml / qwen4-unc.spec7.yaml / start-spec15.bat / start-spec7.bat / run-*.cmd / exp47-spec{7,15}.json（radiance-qwen4）。**生产 8099 已恢复**（PID 68964，23:33:35，14.4 s，22.24 GiB）。tree 三门槛（GDN-HC 树、i4r O_TREE、QSA 树）未动。

**§404（最新，2026-12-27 夜）verify 行宽（§403 #4，用户 m12812「（原话已脱敏）」）**：分支 `exp/tree-verify-20261227`，commit `61fec753`（未 push）。**不改 decode 行分片**：新 `attn_decode_h256_gqa8_rep2_i4r/_i6r` 两个 ROW（`r3d_rows.cpp:3954-3964`）把 gqa8 的查询交给 **gqa4 kernel + O_KVREP（rep 2）** 跑（`r3d_attn_decode_h256.hip:1801-1820` `decode_rot_rep2`）→ `rows=q_len·4`，q_len 16 满 MAXR 64（旧 gqa8 行停在 q_len 8）。约束仍写模型几何 gqa 8，q_len ≤16；priority 70 同旧行、声明在后 → band ≤8 仍旧行（生产路径不动），(8,16] 由新行压过 prefill 60。`r3d_selftest … --case kv_i4r` **132 ok / 0 fail**（新 6 条 i4r q9/q16、i6r q16 × ctx 100/2500 全过，rel_l2 1.77-1.83e-3）。**未跑 e2e**（要 `num-speculative-tokens: 15` → dc.block=16；模型 trained block 8，declare 会 note）；**tree 的另三条门（QSA 树 / GDN-HC 树 / i4r O_TREE）未动**；生产 8099 自 17:58 起就没在跑，本轮未起未停。详见 docs §404。

**§402（最新，2026-12-27 傍晚）B2/B3 chunk 大小判负**：生产 yaml + `max-num-batched-tokens: N`（2048/4096/8192）。B2 单发：2048 83,415.6 ms (4,807.1 pps) / 4096 76,891.8 (5,215.0) / 8192 66,051.1 (6,070.9)。B3 复测 2048 两次：66,432.1 / 66,266.0 ms（6,036.1 / 6,051.3 pps）→ **2048 自身摆 66.3–83.4 s（25%），8192 的 66.05 ≈ 2048 的 66.27（<1%）→ 无 ≥3% 收益 → 判负，chunk 维持 2048**。HOT（cache_n 397,312）：prompt_ms 705.1，ttft 726.5 ms → 同 §316 的 0.42–0.54 s 量级。4096 的 76.9 s 更慢 → 非单调。3 轮 median 协议没跑完：4096 臂 4 次 `/stats.kv_tokens_total 212,888`（其它程序占 94.97 MiB VRAM → 引擎自动缩到 212,744 tokens → 400 context_length_exceeded）；8192 臂启动 `QSA score plane would be 3200 MiB ... max-model-len 409600 / 4` → unsupported。→ 8192 还多占 QSA 平面，VRAM 紧时起不来，更不值得改生产。测后停协议并恢复生产 8099 **PID 61840**（kv_tokens_total 409688，max_num_seqs 1，2.12.0，17:44 确认 resident）。资产：`exp42-b2-chunk.ps1` / `exp42-b2-chunk.log` / `exp43-b3-protocol.ps1` / `exp43-b3-protocol.log` / `qwen4-unc.b2c*.yaml` / `start-b2c*.bat`（radiance-qwen4）。

**§401（最新，2026-12-27 傍晚）B1 真冷 400K prefill 的 op profile**：`_probe3.yaml`（生产 yaml + `profile-ops: true`）+ `RADIANCE_PROFILE_PREFILL=1`（step0 也 dump）+ `exp41-prefill-profile.ps1`（schtasks 编排停→起 probe3→400K 单请求→copy stderr→起回生产）。**prompt_n 400,514 / cache_n 0 / prompt_ms 71,673 / 5,588 tok/s / ttft 71.68 s**。7 个 dump 的 prof 计数是**累计**（`core/runtime/ctx.cpp:1003-1004`）不可相加 → 取末窗 dump6−dump5（32 步 10,791.7 ms = **337.2 ms/步**）：**QSA/attn 31.5%**、MoE 23.4%、GEMM 22.4%、HC 17.5%、GDN 2.2%、embed/ngram/PLE 2.4%。最大 op：gemm_nt_q 22.3%（422 µs/call）、moe_gemm_q 22.2%（958 µs）、attn_paged_gate_had_quant 13.3%（4,980 µs）、qsa_score 11.5%（**2,441→4,321 µs 随上下文涨**）、hc_read 11.2%、qsa_select 6.3%（1,056→2,349 µs）、hc_write 6.2%。≥3% 门槛通过。**坑**：start-probe3.bat 里 `-RedirectStandardError` 是字面量不随 ERRLOG 变量走（第一次跑丢 dump）。下一步 = TODO B2（chunk 4096/8192）/ B3（钉协议）。commit `cd4b89d9` 已推 origin main；**生产 8099 PID 62476 已恢复**（17:05）。

**§399–§400（上一轮，2026-12-27 傍晚）多序列 A 线（用户 m09698 定的新方向 = docs/TODO.md）**：见 `docs/TODO.md` A1/A3/A4 已勾。**§399**：8 并发 14K prompt（固定语料 suffix，tail-1200 切）— A1 smoke 8 条都出 400 token：**AGG wall 389 tok/s | 1114 tok/s（只算 decode，sum tps）| 54.4 ms/step | acc 93.9%**；**A3 阶梯**（同一 14K prompt，N=1/2/4/8）：N=1 463.3 tok/s（15.99 ms/step，acc 97.2%）；N=2 348.1；N=4 389.1；N=8 388.9 (1114 decode-only) → **8 路聚合 ≈ 单流 0.84×，不是 8×**。墙因：每步只排 ~3.8 条序列（432 序列步 / 114 步）+ prefill 占 ~57% wall（30288 prefill tokens）。**batch 非确定性**：8 路 temp=0 同 prompt 会分叉（hash FDFDAB57FDE5 570 字符 5 条 vs 8BCB7B842B6E/64CF5D00248B 694 字符 → acc 97.2 vs 56-63%），单发则稳定；`seed` 无效（greedy）。**§400**：**A4 max-num-seqs 12**（qwen4-unc.ms12.yaml，kv 393216/size 311180 = 9.5 满长会话，2.12.0 未复现 t4072 双布局崩溃）：12 路 smoke **AGG 167.2 tok/s（wall 28.7s；prefill 168K tokens ~26s）**，比 8 路 389 差 → **cap 维持 8**。引擎已恢复生产 8099 配置（**PID 62828**，16:52 重启；启动脚本 start-radiance-qwen4.bat 已加 `set RADIANCE_OPERATOR_KEY=radiance-op-20261227`，否则 operator-key-env 校验会拒起）。
**§398（最新，2026-12-27 下午）hot-swap 积木粒度上线**（用户 m09288「（原话已脱敏）」）：在 §397 之上加 `Engine::HotSwapRequest` mode 1（某一 band 的某一 domain → 指定 row）与 mode 2（restore declare 表）+ `GET /admin/hotswap?op=<op>`（per-band 表 + candidates + has_snapshot）；首次 swap 前存 `hot_swap_snapshot_[rank][op]`；mode 1 用 `reg_->resolve(op, g, domain, &tr, &only_name_filter)` + `row_ranged_div`，校验/回滚沿用 §397。实测（PID 58196）：rope band0 host avx_rope→ref_rope 200、restore=1 回 avx_rope；device ref_rope 400；gemm_nt_q band0→gemm_nt_q_iqr 400（weight layout 门禁）；attn_paged band0→attn_decode_h256_gqa8_bs4_i8 400（kv_dtype）；restore 后 det-check 6/6 哈希 782BD37FD282D7C7/3821，median 520.0/520.8 tok/s。分支 `exp/hotswap-lego-20261227`，5 files +246/-38。

**§397（2026-12-27 傍午，已被 §398 扩展）hot-swap kernel 上线**（用户 m07836 批准做）：`POST /admin/hotswap?op=<op>&plugin=<plugin>`（operator key）→ Fleet::hot_swap_fleet → Engine::hot_swap（HotSwapJob，step loop idle 点 hot_swap_service）→ `Registry::build_bands_in(plugin,...)` 重建该 op 的 bands → `Ctx::rebind_ops()` → `validate_op_domain`（有 hole → 拒绝）→ scratch_size → fini_op_instances → init_instance → rebind → 恢复 domain；**任何一步失败 restore() 回滚**。10 files +253/-5（bands.cpp / registry.h / select.cpp / ctx.h / ctx.cpp / engine.h / engine_draft.cpp / fleet.cpp / rad_builder.cpp）。实测：rope→libavx 与 rope→libr3d 均 **400 refused**（does not cover every band）；rope→libgeneric **200**；det-check 6/6 全 hash `782BD37FD282D7C7`/3821；测后已 restart 回默认表。⚠ 重启走 schtasks（脱离 harness 进程树；直接 pwsh 起时 tool call abort 会带死子进程）。边界：不做新 DLL load、不重做 arena/weights/KV。

**§396（2026-12-27 傍午，已被 §397 上线）hot-swap kernel 可行性评估（只读）**：可行但非小改。障碍链 = loader `shared()` 拒绝（loader.cpp:990-993）→ Resolved/launch 指针已固化进 `Ctx::issue_table_`（ctx.cpp:424-559，必须重跑 bind_ops 才能换）→ scratch 与 arena 绑死（ctx.cpp:506-514 RAD_E_SCRATCH）→ 重解析要复刻 declare 的 accept filter（rad_builder.cpp:691-711）+ init_instance + scratch 汇总。最小设计 = 放行 shared set 追加 plugin + 抽 `rebuild_bands(Program&)` + 新 admin 路由走 `retune_service` 同款 idle 点（engine_draft.cpp:1761）+ 每 rank 重跑 `Ctx::bind_ops()`。约 300-400 行 / 4 文件；收益 = 每次 kernel A/B 省 ~2 min（load 13.0 s + 400K 预热 104.6 s）。当前无 kernel 实验排期 → 记档待用。

**§395（2026-12-27 下午）离线静态门禁落地**（用户选「（原话已脱敏）」）：把 plasm 的 `amdgpu.py --strict` 接到我们的 `.hip.obj` → `tools/plasm-verify/amdgpu.py` + `tools/amdgpu_static_gate.py`（新，magic 找内嵌 AMDGPU ELF，`.text` 按 STT_FUNC 切段逐函数 `decode_checked(strict=True)`）。**必须用 ROCm SDK 的 AMD LLVM 24 objdump**（`.toolchain\rocm-venv\...\llvm-objdump.exe`；系统 LLVM21 无 amdgcn target，ROCm 6.4/LLVM21 会把 v_cmp_gt_u32_e64 等印成 `.long` → 假报 82 个非法字）。`--selftest` 植 0xFFFFFFFF 首字 → bad=3 被捕获。**IQR 核 144 函数 / 2,669,460 B → PASS**；**libr3d 116/116 `.hip.obj` 全量 GATE PASS，0 FAIL**（日志 `E:\software\radiance-qwen4\gate-sweep-libr3d.log`）。分支 `exp/offline-gate-20261227`。**hot-swap 未做**：`core\plugin\loader.cpp:990-993` 引擎运行期 shared → load_plugin 返回 RAD_E_STATE，`Resolved` 指针表 load 时固化。未动引擎、未重启。

**§394（2026-12-27 下午）三项可行性核对全关 → 单流 decode 收线**：用户批准的三条「（原话已脱敏）」候选全部关闭（read-only 取证，未动代码）。(1) **GDN anchor 已在生产**：`state_form` = `g.max_spec > 0 ? "anchor" : "per_candidate"`（rad_block_gdn_hc_ktq.h:348-349 / :374）；anchor 写 1 slot（r3dh_gdn_recurrent_update.hip:171 `slots_written = anc ? 1 : indices_width`）→ plasm `_sparse` 无新杠杆。(2) **gemm_nt_q read-once-for-all-M 已有**：iqr_m64 与 i8a8_halo_m16 均 16 行 tile 权重解码一次对多 token 复用（r3d_i8_gemm_rows.h:106-116 / :275-286）；act 格式差异非可移植杠杆。(3) **host 侧只剩 ngram 0.81%**：exp39 profile 全表 `site=host` 仅 `embed_lookup_q` 一行（1362 calls / 1633.095 ms / 201446.041 total = **0.81%**），其余 1304 row 全 dev；「2129 libavx op」是选择表 band 数非 per-step 时间（§372 已判低优先）。**判决：无新杠杆，单流 decode 收线**（400K ms/step 15.71；对 Crimson 1.24× 残差 = trellis 指令地板格式 + drafter/后端）。下一步待用户定新方向。

**§389–§392（最新）**：§389 B v2 源码核证（K 分片 S=16 + down 跨行复用 + upmix 内归约确在 r3dh_hc_read.hip；我们分解式 3 launch = §375/§376 已判负线）。§390 t4036 身份对账（Crimson = 独立 Vulkan 参考源，非胡世杨作品；快数=移植后 Radiance）。§391 上游 2.13.0/RDNA3 集成判决（gfx12 验证、ABI 52→53 冲 fork）+ trellis→w4a8 重编码判负（§287 C2 复确认：iqr 快 w4nl 1.5-2.4×）。§392 plasm（ROCm/plasm）全仓调研 4 回件归口：**可移植新靶 0 个**（decode 纪律 / gfx1100 ISA 对照表 / 离线门禁 = 仅登记；IQ4_XS MoE、HC 3 launch、GDN、router、head_screen 全对表回已判负线或已在树）。**§393 head screen 探针（nibbler 候选1）→ 判负归档**：机制成立（合成头 recall 100%、0 bound violations），但 M=1 screen 541 + collect 637 = **1178 µs** vs full-read 586 + row_topk 415 = **1001 µs**（慢 1.18×）；screen 核 compute-bound (514 GB/s vs full 882 GB/s)，且硬界太松（kept=全词表）。翻案杠杆（screen 带宽化 / collect 重构）未做。代码落 `exp/head-screen-20261227` 分支（未 merge main）；生产 PID 55248 / 8099 / v2.12.0 / RAD_DF2_HEAD_ROWS=0 未动。**所有已知开放线索清零 → 下一步待用户定新方向**。

**§371 补三探针全部收口**（甲 §372 低优先 / 乙 §374 判负 / 丙 §373 判负）→ **§375/§376 hc 线判负归档** → **§377 转 moe/gemm 线（45.3%）+ census**（ssm_inz trellis 55% > halo_m16 批 plain i8 45%）→ **§378 L2 判负**（Strata #53-1 五件机制全对平，−42% 大头 = 他们 down 也 trellis + 全 fused，我们 down 是 i8 迁不动）→ **§379 L3 判负**（route-down 融合折损后 ~2-2.5% < 3%；P1 他们 −42% 不含融合本身、P2 我们 4 launch/层）→ **§380 P2 折叠行收口**（格式错配非 bug：IQR 专用行 vs 生产纯 int8 共享专家；真折 = 新 kernel，上界 1-2% 贴门槛下沿）。**moe/gemm 线四候选全收口**（L1 closed×2 / L2 判负 / L3 判负 / P2 收口）。**用户选 B 收工**（2026-12-26 21:16）→ 补做 parked#1 **router 本体**（§381）：r3d_selftest 加 `--perfrtp`（生产几何 ne=256/K=2048/tk=8），三段分测 fused / GEMM-alone / topk-alone。**fused ≈ GEMM-alone**（都 ~1.3 µs，M 不变），topk/sort/scatter 折进融合核只 +0.1-0.4 µs；GEMM cold 平于 M = 1 MB 权重读带宽地板（1 MB / 887 GB/s = 1.13 µs ≈ 实测）。对账 docs:22369 生产 b2b 1.30 µs/launch ✓，38 calls/step → 纯 kernel 49 µs/step = 0.30% of 16.47 ms/step；2.6%/1.075ms/2.53ms = profiled 族份额（含等待 + 4.4× 膨胀）非可攻 kernel 时间。**router 本体判负**——§380 parked#1 清账，**moe/gemm + router 家族全收口**。→ **§382 `--perfgdn` gdn 阶段分解**：per-token 83% / per-block 17%，recurrence-bound——per-token o-loop 是 kernel 语义内建串行，判负（附带修 Windows raw-memcpy bug：两个 gdn builder 的 hipMemcpy，libr3d/CMakeLists.txt:339）。→ **§383 lcz t4036（Crimson 单流移植方案）全文对账**：B v2 hc 融合**已吸收**进生产核（fold-write r3d_rows.cpp:5283/5289 + hcf_dsum_kernel:1478 + PREB:1557/2141 + grid 无 rows 因子 :901-:1764）；C v1/C v2 = 同类判负库内已有（§378 对平、§49/§50 208 条/unit 地板）；整窗复用已在核内（docs:21306/21362）；唯一未做件 = C3-1 逐位指令重写（**parked**，他自己也没做出）。同时撤回 12-27 e2e 报告归因：103 tok/s = Windows 冷单发口径，与他 Linux/RADV 热均值 252.5 不可比；「差距大头在 drafter、移植 DFlash2 进 Crimson」作废（他实测 MTP 只值 1.29-1.42×，主因 = target 每行 1.45× = IQR 指令数）。下一步新方向待用户定。**§384 定制回退审计**（git 全史 review，用户令「（原话已脱敏）」）：无活回退——合入定制 = 实测收益 / bitwise-flat / gated-OFF 且 OFF 路径 ns 级（w8a16h flag-OFF 哈希门禁原文「byte-identical default path」；df2 prefix-head emit gate 每 token 一次整数比较；i8v knobs 默认=旧常量）；史上唯一被协议抓住的真回退 = §127 qsa split（8K 看不见 400K +26%），已恢复。→ **§384-F 收口实测**（用户令「（原话已脱敏）」，生产引擎无重启）：det-check 6/6 同哈希 `782BD37FD282D7C7`/3821 = **§326 官方门禁逐字节一致**（四 det-out 文件 sha256 `a38106d7b087981d`，跨 w8a16h 合并 + df2 patch + 引擎重启稳定）；exp29 400K MEDIAN **15.71 ms/step = 全系列最低**（历史带 12-23/12-24/12-26 = 15.98/15.93/15.87；tok/s 203.7 全为语料漂移，acc 36.3%）→ **w8a16h OFF 臂无隐性回退，判决段残留不确定性清零**。

**§386 Crimson 彻查（源码定位 + 双探针，纯测量轮）**：他们的源码仓库找到了 = **`E:\software\Crimson`**（github.com/Maggus407/Crimson，Rust + **Vulkan**，同卡同模型；差异 = 后端 RADV vs ROCm + drafter MTP vs DFlash2）。专家 matvec = `kernels/mvr_iq4_xs.comp` + `inc/mvr_iq4_xs_walk.glsl` **激活驻留行走**（lane 认领 sub-block、全 column 激活留寄存器、shared-mem LUT + dot4、AHEAD 预取，自述 routed experts **470-575 GB/s**）。**探针 A**（moe_w4nl_probe iqr arm，生产几何）：我们 M=1 = **257-333 GB/s**（S1 332.7 / S2 257.0），**M≥4 进他们带**（474.8/524.7 @ M=4/8）→ 缺口 = **小 M 延迟区**（固定开销 + 在飞内存并行度不足），非吞吐天花板；每 verify row 对账 1.5-1.85× ≈ docs:22485 的 1.45×，账对上。**探针 B**（exp29 256K，生产引擎免重启）：**202.8 tok/s | 15.39 ms/step | acc 36.5%**（稳态 203.7/203.1/202.8）→ 对照链 169.5（2.9.0）→179.8（B v2）→**202.8（2.12.0）= +19.6%**；对 Crimson 252.5 @ 250K 的**残差 1.49×→1.24×**。残差归因：① drafter/接受率（DFlash2 2.35 ms vs MTP 0.86 ms；他家 DFlash2 判负而我们生产仍 DFlash2）② target 小 M 延迟（探针 A）③ 后端不可比。另：他们 README「稳超 200」是 128K/256K 日常窗口，**1M 也掉到 164.5**——我们拿 400K 硬比吃了窗口口径的亏。

### §387 MTP drafter A/B（2026-12-27，纯容器/yaml swap 不碰 exe/dll）

残差①（drafter 选型）= t4036 残差里唯一结构性差异——Crimson 用 MTP（他家判负 DFlash2：MTP 245.6-267.9 vs DFlash2 157.8-206.7 @64K），我们生产仍 DFlash2。本机复测 = 唯一干净 A/B：`qwen4-unc.mtp-ab.yaml`（= expmtp.yaml + kv-streaming 98304→409600 对齐生产全驻留）vs 生产 dflash2.yaml，**仅差 model 容器**（mtp 容器 39.80 GB vs df2 容器 40.31 GB）。编排脚本 `mtp-ab-1227.ps1`（停引擎→swap→起→Smoke→exp29 256K pinned tail-1200 5 发→还原 dflash2 + 重起，finally 兜底）。**结果：MTP 臂 MEDIAN 104.6 tok/s | 15.89 ms/step | 1.66 tok/step | acc 21.7%（draft_n=249 acc_n=54）vs DFlash2 202.8 | 15.39 ms/step | 3.12 tok/step | acc 36.5%**。**ms/step 几乎相等（+3.3%）→ 缺口全在 acceptance length**（DFlash2 接受 2.12 draft/step vs MTP 0.70）。**判决 KEEP DFlash2**（MTP 输 1.94×，远低于阈值 208.9）→ **残差① drafter 选型判负关闭**：DFlash2 head 已是我们最佳；Crimson MTP 252.5 = 2.4× 我们 MTP 104.6，故他们的优势不是 drafter 选型而是 head 质量/管线。引擎恢复 DFlash2（PID 40120）。产物 `mtp-ab-1227.ps1` / `qwen4-unc.mtp-ab.yaml` / `exp29-ctx256k-mtp-1227.log`（radiance-qwen4）。

### §388 残差② AHEAD/deeper-prefetch 移植判负（2026-12-27，孤立探针不碰生产语义）

残差②（Crimson 1.24× 里 moE expert GEMM 的 MLP 缺口）= 唯一可移植的调度杠杆假设。给 `r3dh_moe_gemm_iqr.hip` 的 `dot_run`/`moe_iqr_body`/`moe_iqr_kernel`/`launch_form`/`moe_iqr_launch` 全线穿 `PD`（prefetch depth）模板参数——PD=1 复现原生产单 lookahead（bit-identical），PD=2/4 = 新增 AHEAD lookahead；`RAD_MOE_PD` env 选实例；`moe_w4nl_probe` 加 pd 列。**A/B（GB/s）**：M=1 S1 pd=1 **318.6** / pd=2 274.5 / pd=4 260.1；M=8 S1 pd=1 509.9 / pd=2 **820.3** / pd=4 761.5。**判决判负**：生产 decode = M=1（T=8 < kOneWaveMinRows 20 → wide_k → KW=4 短 walk 仅 4 K-block），深度 1 已覆盖整条 walk，加深无收益反噬寄存器；M≥4 长 walk（KW=1 走 16 block）pd=2 喂到 820 但非生产 decode 区。**残差② = trellis-mad 解码地板（§385）+ 短 walk 低占用，非可移植 prefetch 杠杆**——Crimson M=1 470-575 GB/s 的优势是 LUT 解码格式本身（IQ4_XS 查表 vs trellis-mad sudot4），格式差非调度差。**至此 t4036 残差分解三项全收口**（① drafter §387 / ② moE MLP §388 / ③ 后端无可移植）。det-check 6/6 同哈希 `782BD37FD282D7C7`（pd=1 gated-OFF bit-identical），引擎恢复 DFlash2。产物 `pd-ab-cycle-1227.ps1` / `pd-sweep-1227.log`。

### §371 补三探针已收口（docs §372/§373/§374，commit `106dd353` + `9b271ad7` + `a8c5adaf` 已推 origin）
- **(a) Nibbler ngram-ssd 读池 → 低优先**（§372）。靶 `embed_lookup_q(ple_ngram)` 稳态只占 **0.4%**、PLE 整条 1.8%——权威测量是 **§269**（L15022-15080，用的就是 exp39 数据），§269 早已判「不值得动那张 160M 行的表，队列② 维持关闭」。§371 补引的 §132「3%」是**流式时代**的数（表每读打盘），mapped + 全驻留后被 §269 证伪成 0.4% = **引错节**。exp39 复测（profiled 冷表）看到的「embed_lookup_q #1 host op、12.4→1.2 ms/call 冷→暖」是 profiling 假象（72.69 vs 16.47 ms/step = 4.4×，profile-ops「restores synchronisations」）+ 冷表（脚本停旧引擎全新起 → page cache 冷）。**教训（铁律一镜像）：引旧账前先查最近一节的权威测量——又一处「拿旧数当现役数」。**
- **(c) KACQ/OwnDispatch → 负**（§373）。① chained 派发开着不了：`core/device/aql.cpp:187-189` 只链名字带 `r4dchain` 的 kernel（libr4d/gfx1201 命名），我们 libr3d 不带 → `chained=false`。② **C1 已判死派发线**（docs:19440）：715 launches/step、AQL 直提交 0.53 µs/op、graph replay 上界只省 0.4%；chaining 比 graph replay 更弱 → 省 ≤0.4%。③ kfdq 三件 gain 对单卡单序列 N/A（闲卡功耗是双卡的；GPU_MAX_HW_QUEUES 跨序列并行而生产 `max_num_seqs=1`）。④ §371 补搅混了两件正交事：2129 libavx op 是 **CPU 侧 host 串行 op**（电源计划 2.47× 量的东西），不归 GPU 派发管；它的杠杆在「② kernel 中成本」线。
- **(b) DFlash2 prefix head → 负**（§374）。代码分析确认 drafter head 是**独立 GEMM**（`rad_block_dflash2_ktq.h:1792` 的 `dhead.step_logits` 调用 `w.dlog`/`w.dlog_pre`，非共享主模型 `logits_gemm`）。patch 机制：`RAD_DF2_HEAD_ROWS` 环境变量控制 prefix plane 行数（cap），`dflash_cap_lo()` (scheduler.cpp:37) static init；emit gate (scheduler.cpp:5600) 跟踪 `df2_last_high`；block query seed (scheduler.cpp:6545-6557) 判 `head_full`。cap=131072 时 N 维度从 248320 降到 131072（省约 47%）。**A/B 实测**（400K context, 256 gen, 3 runs/arm, temp=0）：Arm A (cap=0, 功能关闭) median 15.91 ms/step, 196.3 tok/s；Arm B (cap=131072) median 15.94 ms/step, 195.9 tok/s。**|delta|=0.2% < 3% → 判负。** drafter head GEMM 在 decode step 总耗时中占比太小，不是瓶颈。实验脚本 = `E:\software\radiance-qwen4\tmp-df2-head-ab.ps1`，日志 = `E:\software\radiance-qwen4\df2-head-ab.log`。

### 下一步方向（已定：`docs/TODO.md`，2026-12-27）
**新方向 = prefill / 多序列吞吐 / 稳定性（用户 m09698）**，可勾选清单在 `docs/TODO.md`
（A 多序列吞吐 / B prefill / C 稳定性；建议顺序 A1→A3、B1 平行、C1 后台）。
A 线依据 = lcz t4072（max-num-seqs 8 → 聚合 ~1,600 tok/s；10/12 死因 draft_head 双布局）；
B 线唯一没解释的桶 = §342「其余 23s@43%」；C 线 = C1 soak / C2 hot-swap soak / C3 fuzz。

**moe/gemm + router 家族全收口**（§377-§381：census → L2 判负 → L3 判负 → P2 收口 → router 本体判负）；gdn 判负（§382）；**t4036 全账闭（§383 对账 + §385 C3-1 判负）**；**§386 Crimson 源码彻查 = 差距机制定量**（小 M 延迟区 + drafter，残差 1.49×→1.24×）。所有已知开放线索清零；下一阶段方向已定 = `docs/TODO.md`（2026-12-27 用户 m09698）。**parked 清单**（§380，router 已清账；6/7 = §386 新增）：
1. ~~**router 本体**~~ → **§381 判负**（--perfrtp 探针：fused ≈ GEMM-alone，非 GEMM 攻击面 ≤0.09%，GEMM 已到 1 MB 权重读带宽地板；2.6% 族份额是 profiled 口径非可攻 kernel 时间）。
2. halo_m16 批逐 op ablate（需重编；census 显示 idx=18 占批 43.8%，plain i8 高效，预期有限）。
3. gated 双发射融合（1-2% 级，与 P2 同一刀）。
4. L8 共享专家流重叠核查（rad_buf_concurrent = buffer 别名非第二 stream；Windows any-order 实质不可用 §283 L15956）。
5. ~~**C3-1 309 指令逐位重写**~~ → **§385 判负**（编码尝试完成：NR=1 核心簇 192 行 = trellis 语义下限，零可省；unroll 2 试验编译通过但指令账反向——函数体 +57%、NR=2 摊 450/unit > 435——源文件已逐字节回 HEAD，t4036 至此全部对账完毕）。
6. ~~**MTP drafter A/B**~~ → **§387 判负**（本机 256K 全驻留 A/B：MTP 104.6 vs DFlash2 202.8 tok/s = 输 1.94×；ms/step 几乎相等 15.89 vs 15.39 → 缺口全在 acceptance length 21.7% vs 36.5%。DFlash2 head 已是我们最佳，残差① drafter 选型判负关闭）。
7. ~~**专家 matvec 激活驻留行走 concept port**~~ → **§388 判负**（PD prefetch-depth 探针：生产 decode M=1 时 pd=1 已最好 318.6 GB/s，加深 pd=2/4 反降 274.5/260.1——wide_k KW=4 短 walk（4 K-block）深度 1 已覆盖，AHEAD 无收益；M≥4 长 walk（KW=1）pd=2 升到 820 但非生产 decode 区。残差② = trellis-mad 解码地板（§385）+ 短 walk 低占用，非可移植 prefetch 杠杆）。

下一步 = **`docs/TODO.md`（已定：prefill / 多序列吞吐 / 稳定性）**。判据惯例不变：≥3% 移植 / <3% 判负（门槛 1% ≈ 0.165 ms/step，225.3 tok/s 基线）。**不同 codebase = concept port + re-measure，非 cherry-pick**（docs:21840）。**本轮教训（§378/§379 核心）**：Strata 的大宣称（−42%）不迁移——他们的 baseline 是 scalar（down 也 trellis + 全 fused），我们已是 decode→WMMA 且 trellis 指令底是硬地板；对表移植前先查「我们的 baseline 是不是已在同一档」。

### 生产现状速查
- 引擎 **PID 61840**（12-27 17:44 §402 后恢复生产 8099；kv_tokens_total 409688），端口 **8099**，`/health` = `{"qwen4-unc":"resident"}`，`/version` = **2.12.0**，max_model_len 409600，`max_num_seqs=1`，yaml = `E:\software\radiance-qwen4\qwen4-unc.dflash2.yaml`，`RAD_DF2_HEAD_ROWS=0`（patch 功能关闭，生产基线）。
- **注意**：本轮因 df2 patch 修改了 `rad_runtime.h`（RadBatch 576→584 bytes），全量重建了 kernel DLL（`build.ps1 -Flavor hip`）。旧的 libr3dmoe/librhc/libr3ahead/libr3dx 四个 DLL 不在当前 CMakeLists 中，已删除（它们是 12/23 的旧产物，保留会导致 ABI mismatch）。`pred_draft_test.cpp` 编译失败（`suffix.h` not found）是预先存在的问题，不影响引擎运行。
- git main 已推 origin（`github.com/zhuchiheng/Brilliance-gfx1100`；§383 = `c0007201`、§384 = `6f4b5ba8`、§384-F = `1361ca58`、HANDOVER 收口 = `ae1bd935`）。
- 本轮新 commit：`cabaf5f1`（§375）+ `6e8bce07`（§376）+ `6127358b`（§377 census + 杠杆报告）+ `6d7ffd63`（HANDOVER §0）+ `37db4140`（§378 L2 判负）+ `280c913d`（§379 L3 判负）+ `b0fa5b9d`（§380 P2 收口）+ `49a68e0b`（HANDOVER 收口更新）+ `18957424`（docs 搬移）+ `38162424`（§377-380 干净重写）+ `fea2e064`（§381 router 判负 + --perfrtp）+ `317832a5`（HANDOVER §381 收口）+ `d9e73502`（§382 --perfgdn + Windows gdn builder hipMemcpy 修复）+ `c0007201`（§383 t4036 对账 + 撤回 e2e 归因）+ `6f4b5ba8`（§384 审计）+ `a319bcf5`（HANDOVER §384）+ `1361ca58`（§384-F 收口实测）+ `ae1bd935`（HANDOVER 收口）+ `17fe9d67`（§385 C3-1 判负）+ `2a743c61`（§386 Crimson 源码彻查双探针）+ `0be6610a`（HANDOVER §387 收口）+ `ca40dde3`（§388 残差② AHEAD 判负 + HANDOVER §388 收口）+ **§387 docs 补落 = 本 commit**（§387 首次 append 撞 `[IO.File]` cwd bug 未落盘、`0be6610a` 只动 HANDOVER，本次补落 docs）。

---

## 1. 硬件与生产现状

- **卡**：RX 7900 XTX 24 GiB over **USB4**（实测有效带宽 3.86 GB/s，墙在 dock 的 ASM246x 桥）。
  Host RAM 28 GB（生产引擎 RSS ~26.9 GiB）。CPU 侧 2129 个 op 走 `libavx`（host 串行，吃电源计划）。
- **生产引擎**：端口 **8099**，`/health` = `{"qwen4-unc":"resident"}`。
  截至 2026-12-27 = **PID 25216、v2.12.0**（12-27 00:52 Crimson e2e 测毕自动重拉，详见 §0），max_model_len 409600、`max_num_seqs=1`；
  历史门禁（12-25 晚）= 2.12（337a2e4）+ kbench 417 门，det-check `782BD37FD282D7C7`/3821（§326 官方门禁；902A475F/8859 是 exp 臂实例值）；
  mx1h 实验臂已于 §328 定案默认 OFF（旧「正在跑 ON 臂」一句作废）。
  **prediction 已上生产**（main merge 9a03d41，12-25 18:50 起 PID 10476）——OpenAI `prediction` 字段喂
  suffix/ngram 草稿器：无 prediction 请求逐字节无损（det-check 双臂 782BD37FD282D7C7/3821 = §326 官方门禁，
  与 2.12 合并当日逐字同）；带 gold prediction 8K **+20.6%**（378→456），irrelevant 输出 = baseline（docs §361/§362）。
  yaml = `E:\software\radiance-qwen4\qwen4-unc.dflash2.yaml`（DFlash2 drafter、i8 KV、kv 全驻留）。
  **引擎被停的代价**：重编 `radiance.exe` 要先停它（exe 被锁）；§319 的 ladder 脚本就误杀过生产引擎且无重启步。
- **起服务两条安全路径**（铁律负一）：计划任务 `schtasks` 跑 `start-radiance-qwen4.bat`，或用户自己终端。
  会话里 `Start-Process` 与 harness 同 Job，harness 一重启整树静默死。
  **重启 bat**：`E:\software\radiance-qwen4\restart-radiance-qwen4.bat`（stop+start、detach、幂等）；桌面有快捷方式。
- **电源计划**（铁律零）：必须「高性能」（2.47× 摆动）。start/stop bat 自管；直接跑 radiance.exe 时手动 `powercfg /setactive SCHEME_MIN`。
- **铁律负二**：动 >1 GiB 容器前先 `Copy-Item` 真副本（硬链接不算）；`--in-place` 失败后别立刻截断。

## 2. 已验收数字（本机实测，别引规格书）

| 项 | 数 | 出处 |
|---|---|---|
| 400K chat decode | **MEDIAN 225.0 tok/s**（223.6–225.4），16.47 ms/step，3.71 tok/step，acc 42.5% | §260/exp29 |
| 400K ms/step 硬指标 | **15.71 ms/step** MEDIAN（pinned tail-1200，128 gen × 5 发；系列 15.87–15.98 → 历史最低） | §384-F |
| 400K tok/s（live corpus） | 203.7（acc 36.3%；语料漂移非回退，跨日对比认 ms/step） | §384-F |
| 最优语料 400K | 260.9 tok/s | §260/exp22 |
| 8K→400K ms/step | 15.08→16.43（+9%，断崖已消失） | §260 |
| 真冷 prefill | 5,005 tok/s（348,861 tok / 69.7 s） | §316 |
| 热 TTFT | ~0.42–0.54 s 与长度无关（prefix cache） | §316 |
| HBM 纯流式 / decode GEMM | 887 GB/s / 435 GB/s（合并后 827） | 基线 |
| 400K decode profile | moe_gemm_q 24.0% / gemm_nt_q 21.3% / hc_write_read 12.3% / gdn_conv_recur 7.1% / logits_gemm 5.4% / qsa_score 3.8%；**QSA 三件（work/block_key/tail_store）合计 2.8%** | §266/L17737 |
| 接受率 | DFlash2 depth 7 固定；**stop/lawless 旋钮全死**（tok/step 恒 6.56、acc 97.4%）；杠杆在 drafter/语料 | §311/§306 |
| 语料敏感性 | 换语料切片接受率摆 20 个百分点、tok/s 175–260；**400K 数字必须标注语料切片方式** | §264 |
| 编号类接受率天花板 | 同引擎 8K 编号任务 ~98%（对照我们散文 36–66%） | lcz tid 4097 |

## 3. 仓库、构建、验证

- 仓库 `E:\software\_brilliance_probe`，main `31f7248` 已推，origin = `github.com/zhuchiheng/Brilliance-gfx1100`。
- **仓库是 LF**。PS `WriteAllText` 易写 CRLF；改完查 `CRLF=0`。补丁用 `git diff --output`（PS 管道会 CRLF）。新增文档 UTF-8 无 BOM。
- 构建：改 `.hip` 只编 kernel =
  `cmd /c "call "<vcvars64>" >nul && E:\software\ninja-win\ninja.exe -j 4 -C E:\software\_brilliance_probe\build-win\hip radiance_home/kernels/libr3d.dll"`
  （vcvars = `C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat`）。
  编 `radiance.exe` 前先停引擎。
- **验证三步**：① `rad-kbench --op gemm_nt_q` → 417/417（2.12.18-r2 起；362 是旧行数），worst rel_l2 < 2e-2；
  ② 输出哈希 `782BD37FD282D7C7`/3821（§326 官方门禁，`det-check.ps1` 双臂；旧 `E7E46DAD`/1516 是 §326 前门禁，prompt 未入库）；③ 8K + 800 token + 唯一 nonce + 3–5 次取中位。
  **64K/150token 协议方差 ±30%，不可信。**
- 铁律二：实验用 git branch（`exp/<主题>-<日期>`），不 revert（两个 revert 陷阱：mtime 保留、ninja 不重编 hip）。
- 脚本库 `E:\software\radiance-qwen4\`：`exp29-prod400k.ps1`（400K 五发）、`stop_ab.py`（stop 旋钮）、
  `ttft_ladder.py`/`ttft_decomp.py`/`ttft_truecold2.py`（TTFT）、`sweep2.ps1`、`ple_check.py`、`rad-info`、`det-check.ps1`。
  python = `C:\Users\X\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe`。

## 4. docs 章节地图（查事用）

§1–45 基础探针与基线 · §46/§133 证伪 kv_resolve 全量扫描 · §202 prefill 6 GB/s 读放大 ·
§254–266 断崖根因与 KV 全驻留 · §277 仓库扫描 · §291/§318 anyorder case-4 · §305 四路扫描 ·
§306 接受率/草稿质量 audit · §310–312 a935 fork 与生产配置 · §313 adaptive 塌缩 · §315 lcz DFlash2 社区 ·
§316 TTFT 分解 · §319 8K–400K ladder · §320 QSA exact-score 线程核探针（分头平面+有序归约逐位等价，decode M=4 1.44×）·
§321 Strata/hipfire/vLLM/sglang 怎么做同一个 QSA 核 · §322 引擎调研第二轮（排序后的可搬杠杆）。
§323 队列逐条最小验证 · §324 QSAQUAD 出局 · §325 FWHT 采纳=convert-spec 决策 · §326 2.12 合入 ·
§327 mx1h land 落地 · §328 默认关 · §329 两天复扫（Strata-rdna3 唯一有货）· §330 virtual slot 不搬+permlanex16 探针 ·
§331-333 四引擎深挖（libr3dx 集成/LLP64 修复/repoint 终判）· §338 moe 通用行外部 launch 修复 ·
§344-§349 PR#52 修复 + 二/三/四轮扫描 + DFlash2 vs MTP-HC 通路对照 · §352-§357 五轮扫描收口 + skinny w4a8/logits_verify 证伪 + gemm_nt_q 横评 + lcz 八帖判决 + Brilliance Discussions ·
§358 各引擎 roofline 对照 · §359-§360 全仓重扫（生态收敛到 drafter 接受率）+ 行动清单前三探针收口 ·
§363-§365 ③ prediction 客户端生效（调研/传输落地/增益条件）· §366-§369 寻宝扫描五线（incoai 换 head 否决 / NariQ / w8a16h）·
§370 C8 接受率线结案 · §371 三线扫描收口 + §371 补三探针 · §372 ngram 读池低优先 · §373 KACQ 判负 ·
§375 crimson §7 三项收口（B v2 靶=无 / mHC caveat / fused2h 机制全有）· §376 hc 线判负归档 · §377 gemm_nt_q census + 靶锁 L2 ·
§378 L2 trellis 移植判负 · §379 L3 route-down 融合判负 · §380 P2 折叠行收口（格式错配非 bug）· §381 router 本体 --perfrtp 判负 ·
§382 gdn --perfgdn 阶段分解判负 · §383 lcz t4036 全文对账（判决重整）· §384 定制回退审计 + F 收口实测 · §385 C3-1 判负 · §386 Crimson 源码彻查 · §387 MTP A/B 判负 · §388 AHEAD 判负 · §389–§391 上游/B v2 核证 · §392 plasm 调研 · §393 head screen 判负 · §394 三查收线 · §395 离线静态门禁 · §396 hot-swap 可行性评估 · §397 hot-swap 上线 · §398 hot-swap 积木粒度（band/domain/row + restore，最新）。
定位：`Select-String -Pattern '^## §3'`（新节用 `## §NNN` 格式）。

## 5. 开放队列（§323 逐条复核后的真实状态）

> **12-27 状态**：moe/gemm + router 家族全收口（§377-§381）、gdn 判负（§382）、hc 线归档（§375/§376）、
> t4036 对账完毕（§383）、定制审计完毕（§384）。下表 = §323 历史记录；当前 parked 清单见 §0「下一步方向」。

§322 列的六项里**四项已在 HEAD 落地或本就存在**（2026-12-23 逐条最小验证，证据见 §323）：

| # | 项 | 复核结论 |
|---|---|---|
| ① | IndexShare（draft step 共享 top-k） | **无对应物**：DFlash2 block drafter = 一个 query pass 覆盖整块（`engine_draft.cpp:183-184/:693`），draft head 自身无 QSA（`rad_block_dflash2.h` 只有 op_attn/op_qat），trunk+verify 行同一次 issue 打分（`rad_qsa.h:520-555`）。−1.9× 杠杆结构性已存在。 |
| ② | prologue fusion 12→4 | **已落地** = wpt（work+bkey+tail 三件→1），`r3d_rows.cpp:3189` 注册 + `RAD_QSA_WPT` 门（`rad_qsa.h:293-296`）；§317 同二进制真 A/B = **+0.5%（噪声）**。 |
| ③ | FWHT 低 bit | **已核验（§325）**：旋转形态族 `kSigned` B∈{2,3,4} + `kTable` B∈{3,4} 已覆盖 u2/u3（`v20_iqr.h:158-171`，`Form.rot` per-form）；生产 u4 = trellis 族 `kTrellisMad`（非旋转）。旋转 vs trellis @ u2/u3 = **质量对照（KLD）非能力缺口**；磁盘无 u2/u3 容器 ⇒ 采纳 = convert-spec 决策，**推迟到真要 u2/u3 容量档**。 |
| ④ | radix/invariant top-k | **已确定**：qsa_select tie 按 block 序发射（`avx_qsa.cpp:441-474`）+ 每 block 一个 order key（:14）+ -INFINITY 填充（:211-214）。 |
| ⑤ | A/B mx1h 分形 vs QSAQUAD | **已判决（§324）**：QSAQUAD（scalar reduce-SCATTER）decode M=4 比 mx1h 慢 4.3×、比 mx 慢 3.3×，**出局**（它的 +1.6–2.2% 是相对 Strata 自家 baseline，不是相对 WMMA）。mx1h+reduce = M≤4 赢家（1.30× vs mx，0/256 bitwise 等价），M=8/prefill 输 ⇒ land 规则 = M≤4&&n==128&&heads==4。**mx1h 尚未 land**（生产 mx = HEADS=4，无 head-split）；land 需 HEADS=1 写 plane + reduce kernel + plane scratch + 停引擎重编，边际 +0.8~1.1% 但 bitwise 安全。 |
| ⑥ | a935 bkey_tail 移植 | **已完成**（`7b2fafd`）+ 已测（§317 +0.5% 噪声）。 |

⇒ **kernel 家族没有大杠杆了。** ⑤ 已判决（§324）、③ 已核验并推迟（§325）。

**下午更新（12-23 15:40）**：
- **mx1h 已 land 且复测结案**：§327/§328 落地（默认关），干净态 400K A/B（同协议 exp29 tail-slice）
  OFF 16.28 ms/step vs ON 16.32 ms/step ⇒ **无差，维持默认 OFF**。旧账里「是否 land」闭环。
- **C8 --draft-depth-load：已判负闭环**（docs L19027：170.1/170.4/166.5 vs 172.6，压深度净亏）。
- **ngroup=1：已判死闭环**（L18620/§303：launch 164 µs > 单条 GEMM 128.6 µs，且 wkt 与生产不符）。
- **docs §302**：内容并入相邻节，不再单写（低价值）。
- **四引擎深挖判决**（详见报告）：rdna3-fusions = ①LLP64 已修+kbench 2292 全过、②裸 repro quirk 非内核、
  ③**repoint 终判收益=0**（19 行全对账不竞争）、剩 drop-in 端到端 A/B 与原子退休评估；
  Clifford = 356 t/s 是 **1-bit bag+缩水上下文**非同量化档，技术层（unpack 符号链/VGPR 驻留/退休）可搬=三审计进行中；
  SmallTide = RDNA3 编不过搬政策，**phase-aware 采样引擎原生已有**（`--thinking-temperature` config.cpp:1640 +
  sampler.cpp:966/1036，质量 A/B 成本在人）；PHOTON = **判负不追**（无 L0/L1 路由、作者自述投机禁用）。
- 新开放：**三审计回收**（SWAR unpack / VGPR·spill / 退休盘点，subagent 运行中）+ rdna3-fusions
  drop-in 端到端 A/B（先查 mhc_post_collapse_rmsnorm 是否在 qwen4exp 发射——repoint 判负后此实验降级为可选）。
- 仍悬（需用户授权/外部动作）：llama.cpp q4_0 issue + PR #35400 评论 · Strata-rdna3 两修推 origin。

## 6. llama.cpp 侧（PR #35514）

- **PR**：https://github.com/ggml-org/llama.cpp/pull/35514 「HIP: enable kv_rows flash attention on RDNA3 and RDNA4」，
  head `f561c916a`，open，与 17 个开放 CUDA/HIP PR merge-tree 零冲突。分支 `exp/kvrows-rdna3-20261221`。
- **q4_0 NaN 悬案 = PR 无责、上游本来就坏**：基线（HEAD~1）FLASH 全量 245 FAIL 全是指纹 `type_K=q4_0&type_V=q4_0`；
  PR 树 246 FAIL 同指纹（+2 是 PR 新用例同根因）。MUL_MAT q4_0 全量 3663 PASS ⇒ 坏在 FLASH 路径不在 q4_0 内核。
  失败 NaN 的 index 几乎全是 32 的倍数、无形状/长度相关 ⇒ 数值路径非寻址。静态分析到极限（dequantize_V_q4_0 @
  `fattn-common.cuh:354-396`、vec 侧 `fattn-vec-quant.cuh:545`）⇒ 下一步单函数探针。
- **AV 悬案（未定案）**：今天新构建的 exe+dll 跑 GELU 即 AV（-1073741819），伴随
  `ggml_backend_cuda_device_get_memory: cudaMemGetInfo failed (invalid argument), returning 0/0`；
  **老 kvrows exe 同窗正常**（Device memory 24560/24410 free）⇒ 绑定在新构建产物或引擎占满显存的交互。
  候选：先修 get_memory 返回 0 时的崩溃；或 `HIP_VISIBLE_DEVICES=1`（780M）跑 master exe；或停引擎再试。
- **构建配方（无 vcvars，ROCm clang）**：`-DCMAKE_C(XX)_COMPILER=<ROCm64>/bin/clang(.++)` +
  `-DCMAKE_LINKER=lld-link -DCMAKE_AR=llvm-ar` + rc.exe `10.0.26100` + `-DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON
  -DGGML_HIP_NO_VMM=ON "-DGPU_TARGETS=gfx1100;gfx1103"`；**构建前把 SDK bin 加 PATH（mt.exe）**，否则链接失败。
- 工作树：`llamacpp-main`(build-kvrows) · `llamacpp-baseline`(build-base2) · `llamacpp-master-wt`(build-master, HEAD 7a7142b20) ·
  `llamacpp-probes`(探针草稿 q40-nan/probe.c 是废稿需重写)。
- 待发：q4_0 独立上游 issue · PR #35400 归因评论（§318 已做部分）。

## 7. 模型选型（已答，关闭）

- **35B-A3B 已在 Qwen3.8-Flash-Next 的 98.6% 位置**（atlas capability 157.1 vs 159.3；AA 25 vs 28）。(35B,125B) 能力窗口
  **基本是空的**；唯一例外 Kimi Linear 48B-A3B（同 3B 激活、总参 +37%、48B@4bit=24 GiB 单卡装下、1M ctx、libr3d 已有
  MLA kernel `r3d_mla_project/attn_paged`、KDA 无 kernel），代价 = 13 个月代际 + KDA 移植 + **无 MTP 头**（无 spec 则 ~60 tok/s）。
- **FN 没有 MX2.8**（全站只有 davetha 35B 版）；FN 现成低 bit = alphamason IQ3（96.4 GiB，本机驻留差 6–15 GiB → 流式 25–50 tok/s）
  与 StillDeadcode IQR-V4 4bit（113.3 GiB，装不下）。**不加内存，现役 35B-IQ4R@225 无替代理由。**
- T14p 线：21RUA00JCD（2025，285H/RTX5050 8G/64G DDR5 双插槽/2TB Gen5/双雷电4）= hqbsh ¥23,250 / JD ¥25,699–26,299；
  1047946（285H **核显**/64G/1TB 2242 Gen4）= ¥21,199–23,499。**对 LLM 两者同 64G ⇒ 同容量账；RTX5050 对 decode 零贡献。**
  T14p 2026 Gen4 = LPCAMM2 内存 + 2242 硬盘；Gen3 双插槽可上 96GB。
- 联想百应 AI 主机 300（AI Max+ 395，128GB 统一内存）= 桌面迷你主机，GPT-OSS-120B 34.31 tok/s。
- 1.8T 参数 @ 48G 显存 + 2TB 内存：能跑但 ~4–6 tok/s（权重全在 RAM，PCIe/内存带宽限）。

## 8. 外部参照

- **lcz.me** 缓存 `E:\software\lcz-cache\topics\*.txt`（596 帖，12-27 实测）。抓法 = HTML 页 `https://lcz.me/topic/{id}` + 正则切
  `<li component="post"`（正文 API `api/topic/{tid}` 返回 404）；索引 API `api/recent?start=N` 需代理。
- **HF 容器**：`davetha/Qwen4-35B-A3B-Uncensored-Radiance-IQ4R-V4`（sha256 4fd31bc8…，与生产容器逐字节一致）；
  alphamason FN IQ3；StillDeadcode FN IQR-V4；gated 仓 API 401 但 model card 页公开可 curl。
- **记忆索引**（agenthub-memory）：bca4c59c439f 早扫 · ea91db4d9d0d 移植决策 · d11116196332 晚扫 · 0e9e4eb8d8ea KFC ·
  766929568024 DS41 三层墙 · ed82be606e76 1214 部署方案 · de76838029b8 rad 容器生态 · 2cc503178ae8 u2/1bit benchmark ·
  20261222 三条（PR35514 全案 / retune_check 修复 / TTFT 分解）。

## 9. 坑清单（踩过的）

- pwsh 一律绝对路径；单引号串含 `'s` 会断；docs 追加 = write 临时 md + `[IO.File]::AppendAllText`(UTF8 no BOM)。
- 补丁必须 `git diff --output`（PS 管道 CRLF）；`Set-Content` 无 -NoNewline 会吞下一行。
- 外网：`web_fetch` 对二进制/部分 URL 代理签名坏 → 本机 `curl.exe --ssl-no-revoke -sL` 直连；
  **GitHub 必须挂代理** `http://127.0.0.1:7890` + UA（GitHub skill：System32 curl 唯一活、Git 自带 curl 报 43、
  无 --ssl-no-revoke 卡 75s CRYPT_E_REVOCATION_OFFLINE、api.github.com 缺 UA 回 403）。
- 京东/联想页：`item.jd.com/*.html` 桌面空壳、`item.m.jd.com` 模板、`lenovo.com.cn/product/*.html` 价格块是模板残留
  ⇒ SKU↔配置只能官方页+校采镜像+ZOL/逛丢交叉核对。
- GPU kernel 里 `printf` 在 400K prefill 死锁 ⇒ 写全局计数器再 host 读。
- `RAD_KV_PROBE` 现 ON（与在役一致）；`rad-info --planes` 可定位容器内权重字节做字节级取证。
- 引擎启动日志自带 `note cpu-governor: ... fix: powercfg /setactive SCHEME_MIN`。

## 10. 接手第一小时

1. 读 `AGENTS.md` + 本文件 + 你要动的那个 §。
2. `Get-Process radiance` + `curl http://127.0.0.1:8099/health` 确认生产在跑；`powercfg /getactivescheme` 确认高性能。
3. `git log --oneline -3` + `git status` 确认 main 干净。
4. 从 §5 队列挑一项，走铁律一：**profile → 定位 op → probe → 定位阶段 → 才动手改**。
