# tmp-dig-rdna3-fusions-report.md — rdna3-fusions × Radiance 可搬性判决

2026-12-23 · dig-rdna3-fusions（subagent）· 纯读 + 本报告，未 commit、未动生产引擎（PID 58476 @ 8099）
仓库：`E:\software\_brilliance_probe\tmp-amd-sweep\tmp-amd-sweep-clones\rdna3-fusions\`（nerdrx/rdna3-fusions）
生产：`E:\software\_brilliance_probe\`（Brilliance gfx1100 fork / Radiance 2.12.18），Qwen4-35B-A3B，RX 7900 XTX（gfx1100）
静态分析未跑的部分一律标 **unconfirmed**。

---

## 0. 结论（TL;DR）

1. **「116 fusions」是目录，不是 116 行移植。** = `rad-schemas libr4d.so`（178 op families）− `libr3d.so`（69）的 set-diff = 116 个 RDNA4-only 家族（README.md；RESEARCH_fusions.md grounding，存 `~/r4d_only.txt`）。真正移植 = 4 个 slice：**librhc 9 行、libr3dmoe 4 行、libr3dx 1 真 + 4 惯性 stub、libr3ahead 1 行**（+ kernels/arch 的 arch 侧 3 处编辑、kernels/extra 的 staging）。
2. **4 个 slice DLL 已在生产 home，且 20:43 起的服务已装载**（RAD_HOME = `build-win\hip\radiance_home`，start-radiance-qwen4.bat:121；libr3ahead/libr3dmoe/libr3dx/librhc .dll 时间戳 14:27/15:20，服务 20:43:48 启动）。但几乎全部行要么被 libr3d shadow（first-declarer-wins，字母序 libr3d 在四个 slice 之前），要么 dormant（graph 不点名 mhc_*/inv）。
3. **唯一 confirmed 可动 = fragW2 两行交换**（correctness：我们 libr3d 带 pre-fix tile，`libr3d\r3dh_gemm_w2a8_nt.hip:61-73` vs 他们 `kernels\head\r3dh_gemm_w2a8_nt_fragW2.hip:69-81`；他们实测 128 one-hot 位置 64 个 misread → 修后 neq 245597→0 bit-exact）。预期 tok/s ≈ 0，价值是去掉一个 kbench rel_l2 门禁容忍的错乘。
4. **第二值得做（0 成本）= /graph census 查 gemm_nt_q_multi issuance。** 我们 libr3d 的 `gemm_i8a8_multi_m16` 是原生可链行（`libr3d\r3d_rows.cpp:5889`，**未 parked**），且我们 dflash2 block 点名它（`arch\common\rad_block_dflash2.h:736/753/811`，DFlash2 head 权重 = i8a8h）→ **大概率已原生在烧**；他们的 parked 问题（IQ8R boot collision）在我们这不存在。trunk attn 站点要求 `!iqr`（IQ4R trunk attn = trellis → 不点名）。
5. **hc 的 0.5-1 ms/step 预期对不上我们。** 那是他们 graph 的算术（243 个未融合 hc launch × 2-3µs，10.3-13.5 ms step 的 5-10%，PCIe 55-70% → 取低端）。我们 hc 路径更融合（write 折进 normdec，~30 call × 68µs ≈ 2.0 ms/step = 12.3%），且 **librhc 对 hc_read/hc_write/hc_write_read 一个行都没有**（arch README §5：那些 op 走 libr3d 行）。
6. **kbench 2088/2088** = 4-slice hierarchy（librhc:libr3dmoe:libr3dx:libref）× 2 fixtures（kernels.rkb 724 + kernels_moe.rkb 621，v6）× 2088 行，0 failed / 0 diverged / worst rel_l2 3.442e-03 / 776 guarded allocations 0 OOB（INTEGRATION.md）。与我们 rad-kbench 417/417（单 DLL op 门禁 + 输出哈希 + 速度三步）口径不同。
7. **如果只动一个：fragW2 fix**（§6）。其次 = /graph census 验 multi issuance（0 成本）。

---

## 1. Q1 — 仓库结构与 drop-in 机制

### 1.1 「116」的出处

- README.md（71 行）：libr4d 178 op families vs libr3d 69（gfx110x 唯一 device lib；docs/KERNELS.md「libhalo's [RDNA3.5 WMMA lib], ported」更薄）→ **116 个 op families 有 RDNA4 无 RDNA3**。
- RESEARCH_fusions.md grounding：`docker exec radiance rad-info --plugins` → libr4d「declines this machine and is not loaded」；loaded = libavx(host)、libr3d（order 1，gfx11-generic/gfx1151，**245 kernels / 69 schemas**）、spechub、libgeneric（order 3，**316 kernels / 266 schemas**）、libref(oracle) → 127.0.0.1:8080/graph 就是本 XTX 的 decode graph。116 = rad-schemas set-diff（178 − 62 共享 = 116）。
- 他们的 graph：233 op nodes、70 distinct、62 issued；device-band plugin usage libr3d 335 / libgeneric 44 / spechub 8。**116 个 r4d-only op 一个都没 issued**——模型想要，libr3d 用 generic/unfused analog 或 libgeneric fallback 服务。
- Thesis（RESEARCH_fusions.md）：libr3d 热路径**已经 baseline-fused**（hc_write_read = one launch fewer a connection；router_gemm_topk_scatter = ONE launch M=1..64；gdn_conv_recurrent_update_had = conv+state+quant one）；116 个 r4d-only op 在两大族推更深 fusion（hc ~243 launches、MoE/IQR ~730 launches）。
- Top-10 排名（score = launch reduction × hotness × 1/difficulty）：#1 mhc_post_collapse_rmsnorm/mhc_collapse_rmsnorm（very high）；#2 moe_gather_inv+moe_scatter_inv（high）；#3 gemm_nt_q_multi/gemm_nt_multi（high）；#4 rmsnorm_ihc_junction/ihc_pre/ihc_post（med-high）；#5 qsa_norm_work_pool_tail_fp8/i8 + idx_pool_gated_*（med）；#6 hc_token_gate_add/eval + hc_cast_tgate_add（med）；#7 dflash_conv_add_rmsnorm/dflash_conv_had_quant_i8g（med）；#8 attn_paged_gate_quant/gate_quant_fp8（med）；#9 hc_cast_route/hc_cast_add（low-med）；#10 stream_gate_add/gate_mul（low-med）。

### 1.2 目录 = slice 地图

| slice | 产物 | 行 | 状态 |
|---|---|---|---|
| kernels/hc | librhc.so（3,482,232 B） | **9 真行**：mhc_collapse_rmsnorm（2→1）、mhc_post_collapse_rmsnorm（3→1）、ihc_pre、ihc_post、rmsnorm_ihc_junction（5→1）、gate_mul、hc_token_gate_eval/add、hc_cast_tgate_add | shipped 2026-12-14 |
| kernels/moe | libr3dmoe.so（1,909,504 B） | **4 真行**：moe_scatter_inv_i32、moe_gather_inv_bf16、gemm_i8a8_multi_m16、gemm_bf16_nt_multi（全 ROW_DEV_NOTUNE + R3DX_PRIO_ONLY(50)，声明的 op 无 libr3d 行点名 → 不 shadow） | shipped |
| kernels/libr3dx | libr3dx.so（1,103,432 B） | **1 真行**（rmsnorm_bf16，shadow libgeneric 已证）+ **4 惯性 stub**（dflash_conv_add_rmsnorm、dflash_conv_had_quant_i8g、attn_paged_gate_quant、gate_quant_fp8） | shipped |
| kernels/head | libr3ahead.so | **1 行**（gemm_nt_q_w2a8_gemv，lane-parallel GEMV，M∈[1,9]，RDH_PRIO_GEMV=90，constraint cHeadG2A8）+ fragW2 修版 tile（一次性 /tmp/r3dw2a8_fixed.so；stock prefix libr3d.so 仍带 pre-fix tile） | shipped 2026-12-15 |
| kernels/arch | （无代码） | arch 侧 3 处编辑唤醒 inv 对（qwen4exp_fp8.cpp） | **LANDED, VERIFIED LIVE** 2026-12-15 |
| kernels/extra | （staging） | dflash_conv_* + gate_quant：helpers+prototypes 写了，**.hip 未写**（transcription job：r4d_dflash_conv_fused.hip 402 行 + r4d_fused_quant.hip） | staged |

- 三 slice 合一 = 「three coexisting plugins」而非 merge 成一（vendored header 集不同：MoE = verbatim r3d_* 全拷贝 vs 骨架 = trimmed r3dx_* subset；r3dx.h 契约不兼容 umbrella vs prototypes）。MoE 插件改名 libr3dx→libr3dmoe；骨架剪 7 个 stub 行（first-declarer-locks-schema：stubs 会提前锁 reserved schema）。剪后骨架剩 1 真 + 4 惯性。
- docs/：BUILD_REPORT.md（332 行，libr3dx 骨架 build 全记录 + 20 gotchas + 整合 recipe）、INTEGRATION.md（111 行，三 slice 整合 + 2088/2088 + IQ8R boot collision + park/unpark）、BUILD_ENV.md。research/：RESEARCH_fusions.md（116 目录 + top-10）、RESEARCH_hotpath.md、RESEARCH_plugin_abi.md（38,883 B）。research2/：bytes/draft/lanes 三份调研。readme/ 空。

### 1.3 插件 ABI 与 drop-in 机制

- 每个 slice = `rad_add_plugin`（dual-mode CMakeLists：in-tree 走 umbrella，out-of-tree 走 `find_package(radiance)`）；12 个 ABI export；`rad_plugin_abi_version` = 50；layout fingerprint 0xf522516bd1b5d30b；`rad_plugin_open` = KFD node scan，gfx_target_version ∈ [110000, 120000)（本 host node 1 = 110000 → RAD_OK）。
- Row = rad_row DSL（rad_row_macros.h）；每个 HIP 源带 CUID = `-cuid=<sha256(plugin/relpath)[:16]>` → 可复现 build。
- .so = Linux ELF：hipcc 7.17.0（AMD clang 24.0.0git）、`-DRAD_GPU_TARGETS=gfx1100`（默认列表不含 gfx1100，gotcha #3）、`--offload-arch=gfx1100`、fatbin 字符串 `amdgpu11.00-amd-amdhsa-unknown-gfx1100`、`--no-offload-compress`（#6 引擎拒压缩 fat binary）、`-ffp-contract=off`（#7）、NDEBUG（#9 device asserts 是 hostcall）。容器 radiance 无编译器 → docker cp `/tmp/radiance-prefix` 镜像。
- **drop-in 机制 = `$RADIANCE_HOME/<kind>/kernels/` 扫描 + hierarchy rank + first-declarer-wins。** 不重编 libr3d；activation = graph/binding 点名 fused op（且对应行存在、未 parked）。
- 装载顺序：config 的 hierarchy 列表优先；未配置时**字母序**（BUILD_REPORT gotcha #11：「first declarer in hierarchy order locks an op's schema, and load order is alphabetical (libr3d.so < libr3dx.so) — rank explicitly」）。字母序 = libavx < libgeneric < libr3ahead < libr3d < libr3dmoe < libr3dx < librhc < libref < spechub → **libr3d 先于四个 slice 装载** → libr3d 声明的每个 op 被 libr3d 锁死；slice 只拿得到新 op 名。

### 1.4 我们引擎的同款 loader（Q3 证据，文件:行）

- `core/engine.h:6-8`「Load kernel plugins from $RADIANCE_HOME/kernels/, in the configured hierarchy order」+ architectures/ 查找；`core/build/startup.h:4-5` 同。
- `core/build/startup.cpp:332`（kernels/ 与 architectures/ 必须各存在）；`core/plugin/loader.cpp:1203`（续用已加载，kernels/ 然后 architectures/ 不重复）；`core/plugin/registry.h:201`（多目录 = $RADIANCE_HOME search path 当一个 set）。
- ABI 检查：`core/plugin/plugin_abi_check.h:26/67`（export rad_plugin_abi_version 否则 missing_version）；`abi/rad_abi.h:61`；`abi/rad_abi_layout.h:61`（loader 读的 export）。
- Windows：`tests/declare_matrix_test.cpp:65`「the plugin files are DLLs on Windows (kernels/libr4d.dll, quantizers/libquant.dll)」；`win/tests/brt_ppc_identity_test.cpp:55` RADIANCE_HOME='C:\a;D:\b'（';' 分隔）；`win/tests/brt_ppc_order_test.cpp:73`（stage overlay/stock kernels/*.dll）；`win/tests/ppc_order_win32.h:229`（image.path == home+"/kernels/"+name+".dll"）。
- 生产：RAD_HOME = `E:\software\_brilliance_probe\build-win\hip\radiance_home`（start-radiance-qwen4.bat:121；:202-203 检查 libr3d.dll）。四个 slice .dll 在该 kernels/ 目录（libr3ahead 419,840 B、libr3dmoe 649,216 B、libr3dx 367,104 B、librhc 2,597,888 B，时间戳今天 14:27/15:20）——Windows .dll，由 tmp-amd-sweep 会话构建（**构建出处 unconfirmed**：clone 无 build/ 目录、HANDOVER 未提）。
- 服务 PID 58476 启动于 2026-12-23 20:43:48 > 全部 DLL 时间戳 → **在跑的服务已装载四个 slice**（启动时装载，无 hot-reload——arch README §2「no hot-reload」）。

---

## 2. Q2 — 对号入座：400K profile 前六 op × fusions

400K 真画像（§266，16.3-16.9 ms/step，全驻留）：

| op | 占比 | µs/call | 直接打的 fusion | 判决 |
|---|---|---|---|---|
| moe_gemm_q | 24.0% | 130 | libr3dmoe inv 对（包裹 moe_gemm_q，不动它） | moe 结构不动（已判决）；inv 对 decode 净 ≈0（他们 A/B） |
| gemm_nt_q | 21.3% | 41 | gemm_nt_q_multi（≤5 int8 linears 一 launch） | **我们原生行 + dflash2 点名站点 → 大概率已原生在烧**；/graph 验 |
| hc_write_read | 12.3% | 68 | librhc mhc_*（2→1、3→1） | **librhc 对 hc_read/write/write_read 无行**（走 libr3d）；mhc_* dormant |
| gdn_conv_recur | 7.1% | — | 无（hch_gdn_wmma.h 未 vendored） | 无可搬 |
| logits_gemm | 5.4% | 1139 | libr3ahead gemm_nt_q_w2a8_gemv（lane-parallel GEMV） | GEMV M≤2 赢 1.34-1.49×、M≥3 输；我们 verify batch M≈4-8 → 输区 |
| qsa_score | 3.8% | — | #5 qsa_norm_work_pool_tail（只排名未移植） | 无可搬 |

### 2.1 moe_gemm_q（24.0%）— libr3dmoe inv 对

- **融合的是什么**（kernels/moe/README.md；RESEARCH_fusions.md #2）：`moe_scatter_inv`（expert_ids → sorted_tok/expert_offset/expert_count/inverse，counting sort + 逆索引，T≤1024 单 launch scatter_small_kernel 256thr ~15KB LDS，>T 三 launch hist→scan→place，params n_expert 1..512/top_k/expert_base/protect≤8）+ `moe_gather_inv`（经逆映射 gather expert 输出，**shared-expert add + 其 gate 折进同一 launch**，act∈{none,sigmoid}，两个 bf16 舍入 byte-identical；一 256-thr block/token，LDS slot 表，top_k≤64）。**不动 moe_gemm_q 本身**（u4 延迟地板，已判决）——动的是它前后的 sort/gather。
- **他们已接线并实测**（kernels/arch/README.md，LANDED VERIFIED LIVE 2026-12-15）：qwen4exp_fp8.cpp 3 处编辑（b_inv 字段 :223-225、guarded declaration :1130-1136 循 inkling2 模式 `rad_op_declared(b,"moe_scatter_inv") && rad_op_declared(b,"moe_gather_inv")` 才 decl、wire :1289 `mw.inv = m.b_inv`；MTP head 免费继承 `tw.mlp = mw`；rad_block_moe_q.h 零改动——Wire::inv/decl/gather fallback/issue path 全在已装 prefix）。
  - /graph census：moe_scatter 41→**gone**、moe_scatter_inv 41 **issued**（libr3dmoe:moe_scatter_inv_i32，prio 50，band M≤2048）、moe_gather 41→gone、moe_gather_inv 41 issued；router_topk_scatter + router_gemm_topk_scatter 被抑制（rad_block_moe_q.h:1445 scatter_inv 清零 topk_scatter_rows + :2318 op_topk_scatter gate——两个 fused router 都不写 inv，抑制是 correctness 要求）；plan positions 1631→1549（−82）；buffers +1（moe_inv 65536 B）；arena −9.85 MB；/diagnostics「libr3dmoe 82 op bands」= 41+41。
  - Host 侧副作用：miss list 加 82 个 host miss（「no host kernel for moe_scatter_inv」）——libr3dmoe 只有 device kernel；libavx 曾服务旧对的 host site。CPU-only 引擎无 libr3dmoe → zero handle → MoeQ 回退旧对（rad_block_moe_q.h:2151）。
  - **Step-time A/B：decode 无可测变化**（recent +1.2..+2.1%、best −0.2..−4.9%，全在 ±1.5 ms contention 噪声内；old-arch best 12.42 vs new-arch best 11.81 反而偏新）。Launch 算术：routing path 1→3 launch（+82/step），gather prepass+scan 消掉（−41/step，chained launches on）→ **净 +41..+82 dispatches/step ≈ +0.1..+0.3 ms（+1..+2%）on ~13 ms step**。**gather 节省在 decode 高度抵消 router-fusion 损失**（ER ≤ ~72 slots at M≤9，scan 便宜）。
  - **Supersede 了 research draft 的估计**（§b.4「−41 launches, est 3-6%」：draft 把 router_topk_scatter 抑制当节省，但 decode 烧的是 router_gemm_topk_scatter（rfused），抑制它反花 +2 launch/block）。**inv 对该赢的地方 = prefill**（rows > 64：routing path 两种都是 3 launch，gather 在 M=2048 跳过 16384-entry scan）——**未测，仅估计**。
  - temp-0 A/B：新旧 arch 产出**不同**续写（fused router vs 分立 gemm/topk/scatter 累积次序不同，greedy 采样混沌放大）；两段都 plausible；smoke（§3b，qwen4 形状 256 experts top-8，128/128 exact worst ulp 0）才是 bit-exact 检查。
  - kbench 不可达：libref oracle 无 moe_scatter_inv/moe_gather_inv kernel（-m 真模型模式「no oracle exists for it」×820 全 skip；--record-rows 也不录）→ 与 INTEGRATION census「libr3dmoe 4 not-reached」一致；行靠 smoke + live graph 验证。
- **我们侧：未接线。** `arch\qwen4exp_fp8\qwen4exp_fp8.cpp` 对 moe_scatter_inv/b_inv/mw.inv/w.inv/moe_inv **0 命中** → Wire::inv 未分配 → `arch\common\rad_block_moe_q.h:1594`（`w.inv && rad_op_declared(...)` 双声明）false → 生产发旧对（moe_scatter/moe_gather，libr3d moe_gather_halo 等）。**基础设施全在我们 header**（:441/:541/:1592-1596/:2481/:2495/:2749/2788/2991/2999/3042/3279——`brows(gather_inv ? w.inv : w.sorted, ...)`）；缺的只是 arch 侧 3 处编辑（照抄他们 §1）。
- **判决：400K decode 不值**（他们自己的 A/B = 净 ≈0；moe_gemm_q 结构不动的判决不变）。价值在 prefill（未测）+ follow-up #1（inv-writing fused router：router_gemm_topk_scatter 行也写 inv + :1445 豁免 → decode 纯赢；需 common-header 改动）。最小验证 = 抄 3 处编辑 + 重编 arch + 重启 + /graph census + step-time A/B（~1 小时；但他们 A/B 已说 ≈0，先例摆着）。

### 2.2 gemm_nt_q（21.3%）— gemm_nt_q_multi

- **融合的是什么**（kernels/moe/README.md）：≤5 个 int8 linear 一 launch（M 1..16、K%128、group 128 constraint、dtype i8a8/i8a8h、N0..N4 各 %16、src0..src4；group law bit-for-bit = v_mul+v_add 一个 asm block 非 FMA，-ffp-contract=off；I8MSlices 表 348 B by-value；1-D grid = Σceil(N_i/128)×256thr）。Port 来源 = r4d_gemm_i8_kpar_multi_kernel 重建于 libr3d `gemm_i8a8_wmma_kernel<false,1,128>` body（NT=false：gfx11 上 WMMA 臂不如 paired v_dot2acc_f32_f16；LDS pitch 33 bank-free）。
- **他们侧：行 parked**（`C_EQ("r3dx_parked",1)`，schema 照注册、不 claim band、不要 stored form）。原因 = IQ8R boot collision：IQ8R 下 attn 是 plain int8 group-128，multi 行几何（M≤16,K%128,group 128,i8a8/i8a8h）匹配同 bands → libr3d 的 i8a8-halo 行（relayout weight）与 multi 行（reads raw int8 groups）要两种 stored form → 「A weight is stored once」→ 66× E declare、无模型起来。**IQ4R 下 attn 是 trellis u4 → i8a8-halo 行永不 claim → 一个 claimant 无 collision（IQ4R boots fine）**。Unpark 条件 = graph 点名 gemm_nt_q_multi，或 merge-into-libr3d 时 halo relayout hook 覆盖全 range（「a kernel that relayouts has to cover the whole range or none of it」）。（INTEGRATION.md:93-105）
- **我们侧：行原生 + 可链，未 parked。** `libr3d\r3d_rows.cpp:5889` gemm_i8a8_multi_m16 在 rad_kernel_chain 可链行表（引擎 resolved chain=1 时发 r4dchain 实例化 kernel）；`libr3d\r3d_i8_gemm_rows.h:57-63` weight hooks = i8_multi wrappers over i8_block hooks（「each slice's weight in gemm_nt_q's stored form at that slice's N」）= **正是 INTEGRATION.md:103-105 说的 merged-libr3d 形态**；`libr3d\r3dh_gemm_i8a8.hip:841-927`（kpar multi tile，QM_A=0/QM_B=6/QM_Y=16/QM_NIN=3 = gemm_nt_q_multi operand 布局；r3dh_gemm_i8_kpar_multi_kernel；:1113 launch）；`libr3d\r3d_selftest.cpp:13932-13995`（multi 行 by-value vs host product；gemm_nt_q_multi 无 libref reference——r4d selftest 也无 multi harness）。
- 点名站点（我们树）：
  - trunk attn `arch\common\rad_block_attn_gated_q.h:542-572`：条件 = `!qkv_lora && w.h.q8_fed && w.h.q8_rot && w.h.g8==RAD_SCALE_GROUP && n_embd%128==0 && qg_dim%16==0 && kv_dim%16==0 && qg/kp/vp .i8_rot && !iqr && !op_q && !viewed && rad_op_declared("gemm_nt_q_multi")` + plain_i8h（lora_plain_view_enc 三权重）；M 1..min(g.max_tok, **kMultiMaxM=16**)（:127）。**IQ4R trunk attn = trellis u4（iqr）→ `!qg.iqr` false → trunk 不点名 multi。**
  - dflash2 `arch\common\rad_block_dflash2.h:734-761`（k/v 对）+ `:800-819`（q/k/v 三元）：`multi_ok = cfg.act_i8 && cfg.act_g8==RAD_SCALE_GROUP && n_embd%128==0 && kvd%16==0 && rad_op_declared("gemm_nt_q_multi")`；逐层还要 `w_k/w_v[i].w8h && g8==RAD_SCALE_GROUP && !rad_lora_source_targeted && is_plain_i8h("dflash.blk.%d.attn_{q,k,v}.weight")`（:737-740 weight_enc && lora_plain_view_enc）；kMultiMaxM=16（:305）。
- **IQ4R 推断**：DFlash2 head 的 attn 权重 = **i8a8h**（证据：AGENTS.md 容器事故「`gemm_nt_q i8a8h M=2048 -> no device kernel`」——DFlash2 head 走 i8a8h gemm_nt_q）→ is_plain_i8h 很可能 true → **dflash2 的 k/v + q/k/v multi 点名在我们 graph 里是活的（decode M≤16），由我们原生行服务**（不需任何 DLL）。他们的 parked 问题在我们这不存在——**这是我们 fork 已吸收该 fusion 的最清楚例子：他们 park 掉的那行，我们 libr3d 原生且可链**。
- **判决：0 成本验证。** /graph census 或 /diagnostics kernel-selection dump（他们 §3a 方法）：gemm_nt_q_multi 是否出现在 issued ops、哪个行 resolve（期望 libr3d:gemm_i8a8_multi_m16）。若活 → 21.3% 的 gemm_nt_q 池已含 multi 融合（dflash2 decode）；若不活 → 阻塞条件在 (act_g8/w8h/is_plain_i8h/LoRA/rad_op_resolved) 之一。**「如果只动一个」之外的最便宜检查。**

### 2.3 hc_write_read（12.3%）— librhc 9 行

- **9 行融合的是什么**（kernels/hc/README.md）：①mhc_collapse_rmsnorm_bf16（collapse+RMSNorm 2→1，rank #1；`x=Σ pre[j]·ds_bf(h[j])` 一次舍入 + `y=rmsnorm(xc)`，x 不回 DRAM；port r4d_ds41_elem.hip:1935-2115,2266-2310）②mhc_post_collapse_rmsnorm_bf16（3→1，最热族；`out=Σcomb·h+post·x` 再 collapse+norm，三中间量全寄存器；:2018-2115,2312-2358）③ihc_pre_bf16 ④ihc_post_bf16 ⑤rmsnorm_ihc_junction_bf16（add,rmsnorm,ihc_post,ihc_pre,rmsnorm 5→1，逐中间量同舍入 = byte-identical 链；rmsnorm 今天是 libgeneric fallback）⑥gate_mul_bf16 ⑦⑧⑨hc_token_gate_eval/add_bf16 + hc_cast_tgate_add_bf16（stretch；r4d_hc_bf16.hip 7567 行子集）。RDNA3 delta ≈ 无（kFzWave/kWave=32 本来就是 upstream 值，无 gfx12-only 指令；唯一 delta = hch_cliff_rows 保留 libr4d 逻辑）。
- **Fires-status（arch README §5）：9 行全 dormant on qwen4。**
  - mhc_*：只有 deepseek41 点名（deepseek41.cpp:827/:837；我们树也有 deepseek41.cpp:907/946 + rad_gpu_fuse.h:1084-1184 fuse_mhc_post_collapse_rmsnorm/fuse_ar_...）；**qwen4exp 的 rad_block_hc.h 不点名任何 mhc_***（我们树点名 hc_enter:55/hc_read:331/hc_write:342/hc_write_read:435,449/hc_token_gate_eval:731/pid:787/add:869）。激活 = qwen4exp hc 路径重构成点名 fused collapse+rmsnorm（deepseek41 模式），成本 = 重写 hc block 用法。
  - ihc_pre/post + junction：hyv4flash 点名（hyv4flash_common.h/_attn.h/_dfly.h）；qwen4exp 的 hc 是 stream read/write。
  - gate_mul：qwen4exp 把 shared arm 折进 gather（act=sigmoid inside moe_gather_inv）→ 只在 ungated-shared 点名路径烧。
  - token-gate 三件：rad_block_hc.h:719/:857/:935 **条件性**点名（模型 hc config 带 token gates 才点）——**qwen4-35b-a3b 的不带** → 不烧；激活 = 带 token gates 的模型/容器 config，**零 arch 代码改动**（点名站点已存在）。
- **决定性 context（arch README §5）**：qwen4exp 点名的 hc_read/hc_write/hc_write_read/hc_enter **走 libr3d 行**（hc_read_e4m3 ×82+2、hc_write_bf16 ×82、hc_write_read_e4m3 ×79、hc_enter_bf16 ×1）——**librhc 对这些 op 一个行都没有**；它的 9 行只服务 fused mHC/ihc/token-gate 家族。
- **0.5-1 ms 预期怎么对上（Q4 指定）**：那是**他们 graph 的算术**——243 个未融合 hc launch（hc_read×82 + hc_write×82 + hc_write_read×79）× 2-3µs，fusion 去掉 ~80-160 launches/fwd = 10.3-13.5 ms step 的 5-10%；PCIe expert-streaming 55-70% → 取低端（hc README:206-224；RESEARCH_fusions.md:51）。**我们的 graph 不同**：hc 家族 12.3% × ~16.5 ms ≈ **2.0 ms/step，~30 call × 68µs**（§266）——我们的 hc 路径已更融合（write 折进 normdec，2 launch/connection；r3dh_hc_read.hip:2077；AGENTS.md 基线）。mhc fusion（2→1、3→1）打的是他们那种未融合结构；对我们的融合结构，节省更小。且我们 libr3d 原生已有 mhc 行（r3d_rows.cpp:5559-5586，服务 deepseek41）→ librhc.dll 的行 1-2 即使被点名也被 shadow。**预期对不上，别拿 0.5-1 ms 当我们 hc 的 headroom。**
- **判决：不值**（对 qwen4exp）：行 1-2 被原生 libr3d shadow、行 3-6 只被别的 arch 点名（deepseek41/hyv4flash）、行 7-9 要 token-gate 容器 config。激活路径 = arch 手术（重写 hc block 用法），不是 drop-in。「我们 hc=4 结构是否受益 mhc_collapse 语义」= unconfirmed，需把他们的 RESEARCH 排名套到我们的 graph（另开一 dig）。

### 2.4 gdn_conv_recur（7.1%）— 无可搬

- hch_gdn_wmma.h 未 vendored；无移植 gdn 行。我们 libr3d 已有 gdn_conv_recurrent_update_had（baseline-fused：conv+state+quant one）。RESEARCH 里 gdn 也不在 top-10。

### 2.5 logits_gemm（5.4%，1139µs/call，60 步里 39 次）— libr3ahead GEMV

- libr3ahead = w2a8 logits-head GEMV slice：N=248320（vocab）、K=2048、group 128、2-bit codes + f16 scale + u8 zero——「the one hot GEMV family in the repo that had no arm」（research2/RESEARCH_lanes.md §2.1：80 个 gemv|dot2|v_dot 匹配、恰好一个 gap）。行 = `gemm_nt_q_w2a8_gemv`（lane-parallel over vocab，M-tiling MT1/2/4/8；M=9 = MT8+MT1 两 launch；RDH_PRIO_GEMV=90；band M∈[1,9]）。r3dh_layout.cpp 用 source/kernelcommon/rad_gpu_layout.h 前缀 rdh（IS_R4D 0）实例化 = 与 libhalo 同一 authority → stored planes byte-identical by construction。
- **为什么不走 rad-kbench**：head 权重 planes = 127,139,840 B codes + 15,892,480 B scale/zero = **143,032,320 B/launch**——超 rad-kbench byte budget（BUILD_REPORT、RESEARCH_lanes §2.4）→ in-slice harness（rdh_head_smoke：两臂同进程 dlopen、同一权重 buffer、host f32 reference replay OpenMP collapse(2) M×N×K = 4.6e9 iter @ M=9）。
- **实测（run 5，2026-12-15，canonical；RX 7900 XTX 48 CUs）**：

  | M | GEMV µs (GB/s) | WMMA-tile µs (GB/s) | gain | neq(GEMV,ref) | neq(tile,ref) |
  |---|---|---|---|---|---|
  | 1 | **206.8 (691.7)** | 307.1 (465.7) | **1.49×** | 85/248320 | **0** |
  | 2 | **228.2 (626.7)** | 305.4 (468.3) | **1.34×** | 179/496640 | **0** |
  | 3 | 335.8 (425.9) | 270.3 (529.2) | 0.80× | 491/744960 | **0** |
  | 4 | 325.4 (439.5) | 272.4 (525.1) | 0.84× | 536/993280 | **0** |
  | 9 | 1037.4 (137.9)* | 368.8 (387.9) | 0.36× | 1108/2234880 | **0** |

  （* per-launch；M=9 两 launch → 真 286 MB、真带宽 ~276 GB/s。）
- Correctness（run 5）：corner probes（one-hot k0=0/640/1024/2047）两臂 bad 0/248320；all-position group-0 probe（128 one-hot 位置）GEMV bad-positions 0/128、tile 0/128；single-group random probe 两臂 bad 0/248320（max rel 3.890e-03）；**tile bit-exact vs host f32 reference 248320/248320**；neq(GEMV,ref) = 85..108（≤0.05%，one-ulp bf16 tail——两臂合法累积次序不同：tile int32-per-group 后一 fmaf(g_acc,sc,acc)/group，GEMV/ref 逐 group fmaf(is,sc,acc)）；rel(GEMV,tile) p50=p99=**0.000e+00**（≥99% bit-identical）。
- **Verdict（他们原文）**：GEMV 臂赢 **M≤2 decode regime（1.34-1.49×）**、M≥3 输。
- tile 臂入口 = `r3dh_rad_gemm_w2a8` = 活行 `gemm_nt_q_w2a8_halo`（他们树 source/libr3d/r3d_rows.cpp:2944；**我们树 r3d_rows.cpp:1962 注释 + :4910 行**——「libhalo's skinny w2a8 row (r3dh_gemm_w2a8_nt.hip): fragment-order grid, any M up to the shim's bound」）dispatch 的同一 device function → harness 量的是活 kernel。**fragW2 修后**把 argv[2] 指向 rebuilt libr3d.so（或 /tmp/r3dw2a8_fixed.so）量修版；**stock prefix libr3d.so 仍带 pre-fix tile**。
- **对号我们**：我们 logits_gemm = trunk vocab 投影（同模型同 N=248320/K=2048）。但 decode 的 logits 是 verify batch（drafter 7 行 block head，depth 6.5/7，接受 3.4-4.3 tok/步）→ M≈4-8 = **GEMV 的输区（0.36-0.84×）**。GEMV 只对 M≤2（纯 decode 无 draft、或 draft=0）赢。且激活要 graph 点名新 op 名 `gemm_nt_q_w2a8_gemv`（不是 shadow gemm_nt_q_w2a8_halo）。
- **判决：边际**。先查我们 logits_gemm 的 M 分布（若几乎全 M≥3 → 判负；若有可观 M≤2 子集 → 点名即赢 1.34-1.49×）。1139µs vs 他们空载 tile 307µs（M=9）的 3× 差提示我们在飞 contention（PCIe expert streaming 55-70%）——GEMV 的 691.7 GB/s 在飞能剩多少 unconfirmed。

### 2.6 qsa_score（3.8%）— 无可搬

- #5 qsa_norm_work_pool_tail_fp8/i8 + idx_pool_gated_*（4 个 qsa_* libgeneric fallback/层）只排名未移植。我们 qsa_score 走 libr3d 行。

### 2.7 判负表（fusion 打的 op 我们不热 / 无行 / 被 shadow）

| fusion 行 | 打的 op | 为什么不值 |
|---|---|---|
| librhc ①② mhc_collapse/post_collapse | mhc_*（deepseek41 点名） | qwen4exp 不点名 mhc_*；我们 libr3d 原生有 mhc 行（r3d_rows.cpp:5559-5586）→ shadow；激活 = hc block 重写 |
| librhc ③④⑤ ihc_pre/post/junction | ihc_*（hyv4flash 点名） | qwen4exp 的 hc 是 stream read/write，不点名 ihc_* |
| librhc ⑥ gate_mul | gate_mul | qwen4exp 把 shared arm 折进 gather（act=sigmoid）→ 无 ungated-shared 点名路径 |
| librhc ⑦⑧⑨ token-gate 三件 | hc_token_gate_eval/add、hc_cast_tgate_add | 点名站点存在（rad_block_hc.h:719/857/935）但 qwen4-35b-a3b 容器 config 无 token gates → 条件性不烧；激活 = 换容器 config（零代码） |
| libr3dmoe ④ gemm_bf16_nt_multi | gemm_nt_multi | 只 glm_kda block 点名；qwen4exp 永不点名 |
| libr3dx rmsnorm_bf16 | rmsnorm | 我们 libr3d 原生有（r3d_rows.cpp:5936）→ shadow；他们侧 live ×11 ×3 sites 属 2088/2088 |
| libr3dx 4 stubs | dflash_conv_*、attn_paged_gate_quant、gate_quant_fp8 | stub 无 kernel；我们的对应热 op 走 libr3d（attn_paged_gate_had_quant ×11、gate_had_quant_i8g ×41+41——rotated 变体）；dflash_conv 我们 libr3d 有 dflash_conv_t2_g16_bf16（libr3d/README.md:69，未融合 op，dflash2 fallback 用）；fused 版 = kernels/extra 的 .hip transcription job（未写） |
| libr3dmoe inv 对（decode 侧） | moe_scatter/gather | 他们 A/B 净 ≈0（+41..+82 dispatches 抵消）；我们侧还没接线（Wire::inv 未分配） |
| RESEARCH #5/#9/#10 | qsa tail / hc_cast_route/add / stream_gate_add | 只排名未移植 |

---

## 3. Q3 — 装载机制核实

1. **是编给 gfx1100 的吗：是。** fatbin 字符串 `amdgpu11.00-amd-amdhsa-unknown-gfx1100`（hc README 编译状态；`-DRAD_GPU_TARGETS=gfx1100` 必须显式给——BUILD_REPORT gotcha #3 默认列表不含 gfx1100）。rad_plugin_open KFD scan gfx_target_version∈[110000,120000)，本 host node 1 = 110000 → RAD_OK。
2. **他们的 .so 是 Linux ELF；我们的引擎吃的是 Windows .dll。** 生产 home `build-win\hip\radiance_home\kernels\` 现役 = glm/libavx/libgeneric/libref/spechub（今天 17:01-17:02）+ **libr3ahead.dll 419,840 B、libr3dmoe.dll 649,216 B、libr3dx.dll 367,104 B、librhc.dll 2,597,888 B（今天 14:27/15:20）** + libr3d.dll 56,576,512 B（今天 16:53，由我们源码 ninja 构建——AGENTS.md 编译段 target 就是 radiance_home/kernels/libr3d.dll）。Windows 插件 = DLL（tests/declare_matrix_test.cpp:65）。**四个 slice DLL 的构建出处 unconfirmed**（clone 无 build/、HANDOVER 未提；tmp-amd-sweep 会话产物）。
3. **运行时怎么吃到：启动期 LoadLibrary 扫描，不重编 libr3d。** loader 链 = core/engine.h:6-8 → startup.cpp:332 → loader.cpp:1203 → plugin_abi_check.h:26/67（rad_plugin_abi_version export）。Windows RADIANCE_HOME 可 ';'-分多目录（brt_ppc_identity_test.cpp:55）；overlay/stock kernels/*.dll 装载次序（brt_ppc_order_test.cpp:73、ppc_order_win32.h:229）。
4. **装载顺序与 shadow**：hierarchy config 优先，否则字母序（gotcha #11）→ libavx < libgeneric < libr3ahead < **libr3d** < libr3dmoe < libr3dx < librhc < libref < spechub。**libr3d 先装载 → 它声明的 op 全被它锁死**；slice 只拿新 op 名（gemm_nt_q_w2a8_gemv、moe_*_inv、mhc_*、ihc_*、rmsnorm 等）。他们容器侧用显式 rank（librhc:libr3dmoe:libr3dx:libref）让 slice 在 libref 前——我们生产 yaml 无 hierarchy 配置 → 走默认序。
5. **服务已装载**：PID 58476 启动 2026-12-23 20:43:48 > 全部 slice DLL 时间戳（14:27/15:20）→ 四 slice 在跑的服务里已 LoadLibrary（启动时装载，无 hot-reload）。**但「装载」≠「烧」**：profile top-6 无 slice 专属 op → 与 dormant/shadow 分析一致（§2）。

---

## 4. Q4 — 判决表（值/不值 + 理由 + 最小验证）

| # | fusion | 判决 | 理由 | 最小验证（成本） |
|---|---|---|---|---|
| 1 | **fragW2 两行交换**（head slice） | **值（correctness）** | 我们 libr3d = pre-fix（r3dh_gemm_w2a8_nt.hip:61-73）；他们实测 128 one-hot 位置 64 misread、first bad k0=4、GEMV 臂同 plane 读全 128；修后 tile neq(ref) 245597→0 bit-exact。我们 kbench 417/417 + 输出哈希门禁在 pre-fix 下过 → 错乘被 rel_l2 容忍，但它是 latent wrong-product | 跑他们的 all-position one-hot probe（128 位置）对我们 libr3d 行；或 kbench gemm_nt_q_w2a8 行。**改 2 行 + 重编 libr3d + 三步验证（~30 min）** |
| 2 | **gemm_nt_q_multi issuance** | **值（0 成本检查）** | 我们原生行未 parked（r3d_rows.cpp:5889 可链）+ dflash2 点名站点活（rad_block_dflash2.h:736/753/811，i8a8h head 权重）→ 大概率已原生在烧；trunk 站点被 !iqr 挡（IQ4R） | /graph census 或 /diagnostics kernel-selection（一条 curl）。若活 → gemm_nt_q 池已含 multi；若不活 → 查 (act_g8/w8h/is_plain_i8h/LoRA/resolved) |
| 3 | **inv 对（decode）** | **不值（decode）** | 他们 A/B 净 ≈0（+41..+82 dispatches ≈ +1..+2%，gather 节省抵消 router-fusion 损失）；moe_gemm_q 结构不动判决不变；我们侧还没接线（qwen4exp_fp8.cpp 无 inv） | 若要做 = 抄 3 处编辑 + 重编 arch + A/B（~1 h）；价值在 prefill（未测）或 follow-up #1（inv-writing fused router） |
| 4 | **librhc 9 行** | **不值（qwen4exp）** | 行 1-2 被原生 libr3d shadow（r3d_rows.cpp:5559-5586）；行 3-6 只被 deepseek41/hyv4flash 点名；行 7-9 要 token-gate 容器 config；**librhc 对 hc_read/write/write_read 无行**（那些走 libr3d）；0.5-1 ms 是他们 graph 算术，对我们 ~30×68µs 已融合路径对不上 | 「我们 hc 是否受益 mhc 语义」= 另开一 dig（把 RESEARCH 排名套我们 graph）；token-gate = 换容器 config 试（零代码） |
| 5 | **libr3ahead GEMV** | **边际（先查 M 分布）** | GEMV 赢 M≤2（1.34-1.49×）、输 M≥3（0.36-0.84×）；我们 logits_gemm = verify batch M≈4-8（3.4-4.3 tok/步）→ 输区；激活要 graph 点名新 op 名 | 查我们 logits_gemm 的 M 分布（profile dump / graph）；若有 M≤2 子集 → 点名即赢 |
| 6 | **libr3dx 骨架** | **不值** | rmsnorm_bf16 我们原生有（r3d_rows.cpp:5936）；4 stubs 惯性（dflash_conv_* 我们走 dflash_conv_t2_g16_bf16 未融合；attn_paged_gate_quant/gate_quant_fp8 我们走 rotated 变体 libr3d 行） | 无 |
| 7 | **kernels/extra（dflash_conv_* fused + gate_quant）** | **低-中（唯一真新 kernel 工作）** | helpers+prototypes 写了、.hip 未写（transcription：r4d_dflash_conv_fused.hip 402 行 + r4d_fused_quant.hip）；打 dflash2 drafter junction（×7 serial rounds/step ≈ 7-14 launches ≈ 20-40µs）；我们 dflash2 graph 有 dflash ops（容器 = qwen4-unc.dflash2.yaml → draft.dflash_config 在）但 RAD_OP_OPT 落回未融合 | 写 .hip + smoke（~半天）；预期 20-40µs/step（他们排名 #7 med） |

---

## 5. Q5 — kbench 2088/2088 口径

- **2088/2088**（INTEGRATION.md）= combined hierarchy **librhc:libr3dmoe:libr3dx:libref** × both fixtures（**kernels.rkb 724 cases + kernels_moe.rkb 621 cases，v6**，2026-11-14 录自 qwen3.8-27b-iq8r-dflash.rad 与 qwen3.6-35b-a3b-iq8r.rad）× **2088 行 checked**：0 failed、0 diverged、worst rel_l2 **3.442e-03**、776 guarded allocations 0 OOB。
- 单 slice 口径对照：libr3dmoe alone（moe fixture）605/605、4 行全 reached、worst rel_l2 3.319e-03；librhc alone（librhc:libgeneric:libref）2054 checked/passed 但 **9 行全 not-reached**（fixtures 从 libref 录，graph resolve 到未融合 hc_read/write/write_read → 数值未经 kbench 验证 = integration 后第一件要跑的）；libr3dx alone 1388 checked/passed、17 skipped。
- Combined census not-reached：librhc 9 + libr3dmoe 4 + libr3dx 4（= inert stubs）+ libgeneric 284 + libref 312。**rmsnorm_bf16 exemplar 在 combined hierarchy 跑 60 cases 全过且 shadow libgeneric 行**（唯一被 fixture 真正打到的 slice 行）。
- inv 对 kbench 不可达（libref 无 oracle kernel，×820 skip）→ 靠 smoke + live graph 验证（arch README §3c）。
- **与我们 417/417 口径不同**：我们 rad-kbench = 单 DLL op 门禁（gemm_nt_q 417/417、worst rel_l2 < 2e-2，2.12.18-r2 起；362 是旧行数）+ 输出哈希 E7E46DAD1DEA982B + 速度三步。他们的 2088 = 4-slice hierarchy 全行 replay（含 libgeneric/libref 的 596 行），验的是「drop-in 插件不破坏既有行 + 新行 schema 注册正确」，**不验 decode 端到端收益**（dormant 行全 not-reached）。两边都只证 correctness，不证 speed。

---

## 6. 如果只动一个

**fragW2 fix**（kernels/head 的 2 行交换搬进 `libr3d\r3dh_gemm_w2a8_nt.hip:61-73`）：

- **是什么**：fragW2 的寄存器序必须是 {0-3, 8-11, 4-7, 12-15}（frag_step 序 = r3d_gemm_w8a8_nt_m64 staged-read 序，dword_pos 交换每 16-k 窗口的 dword 1/2）；w0 载寄存器 0+1、w1 载 2+3。我们 pre-fix 版 r4[1]=w1>>s、r4[2]=w0>>(s+2)（错）；修版 r4[1]=w0>>(s+2)、r4[2]=w1>>s。反了则 A 的 k{8-11} 乘 W 的 k{4-7} 半个窗口——measured 128 one-hot 位置 64 个 misread，first bad k0=4。
- **为什么是它**：① 唯一 confirmed 的 correctness 缺陷（他们 harness 量过：修后 tile bit-exact 248320/248320，我们 kbench rel_l2 门禁容忍了它但没修它）；② 改动最小（2 行 + 签名 long→long long shim，frag_step/loadW2 逐字节相同）；③ 打的是活行 gemm_nt_q_w2a8_halo（draft-head logits 走它，r3d_rows.cpp:1962/:4910）；④ 不依赖 graph 点名、不依赖容器 config、不依赖 slice DLL。
- **验证步骤（成本 ~30 min）**：a) 改 `libr3d\r3dh_gemm_w2a8_nt.hip` 2 行（+ gemm_w2a8_impl 签名 long→long long，照抄他们 :69-81）；b) `ninja -C build-win\hip radiance_home/kernels/libr3d.dll`（vcvars64）；c) rad-kbench --op gemm_nt_q（417/417 + worst rel_l2）；d) 输出哈希 det-check.ps1（E7E46DAD1DEA982B）；e) 可选：跑他们 all-position one-hot probe 对比修前/修后 neq。
- **预期**：tok/s ≈ 0（correctness 修复，不是速度修复）；去掉一个 latent wrong-product。**风险**：修后 logits 数值微变（bit-exact vs host f32 reference，但与我们 pre-fix 输出不同）→ 输出哈希门禁可能变（他们的 temp-0 A/B 也观察到续写不同——greedy 混沌放大）；若哈希变，需重录 det-check 基线或确认是改善。
- **次选（0 成本）**：/graph census 验 gemm_nt_q_multi issuance（§4 #2）——若已活，说明我们 fork 已白拿一个 high-ranked fusion，连 fragW2 都可以缓。

---

## 附：证据索引（关键 file:line）

**clone 侧**（E:\software\_brilliance_probe\tmp-amd-sweep\tmp-amd-sweep-clones\rdna3-fusions\）：
- README.md（71 行）：116 出处、4 slice 表、模型/硬件/upstream（codeberg.org/StillDeadcode/radiance）。
- docs/BUILD_REPORT.md（332 行）：build 环境（hipcc 7.17.0/cmake 4.5.1/ninja 1.13.2/gfx1100）、20 gotchas（#3 RAD_GPU_TARGETS、#6 --no-offload-compress、#7 -ffp-contract=off、#9 NDEBUG、#10 .so 落位、#11 first-declarer+字母序、#14 kbench 跳 >3.44 GiB、#20 gate_had_quant 两行一 op）、整合分工、rad_add_plugin/CUID。
- docs/INTEGRATION.md（111 行）：三 slice 并存理由、改名/剪 stub、2088/2088 + census、IQ8R boot collision + park/unpark（:93-105）、post-ship fix。
- research/RESEARCH_fusions.md（16 KB）：grounding（rad-info --plugins、233 nodes/62 issued、libr3d 245k/69s、libgeneric 316k/266s）、decode 热路径排名（hc ~243、MoE ~450、IQ4R GEMM ~280、GDN ~150）、top-10 排名表、#1/#2 详述。
- kernels/hc/README.md（258 行）：9 行语义 + port 来源（r4d_ds41_elem.hip:1935-2115,2266-2310,2312-2358）、RDNA3 delta、编译验证、kbench 2054（9 行 not-reached）、影响估算（:206-224，~80-160 launches、0.5-1 ms、PCIe 55-70% 取低端）。
- kernels/moe/README.md（261 行）：4 行细节（inv 对 + 两个 multi）、port 来源（r4d_gemm_i8a8.hip、gemm_i8a8_wmma_kernel<false,1,128>、r3d_moe_scatter/gather.hip INV 臂）、smoke、launch 影响（:124-153，~730 launches/fwd 最大族、inv 对 0.2-0.4 ms 真但非独立 lever、multi 82→41、dormant until graph names）。
- kernels/head/README.md：GEMV slice、rdh_head_smoke harness（143,032,320 B/launch 超 kbench budget）、run 5 实测表（M 1-9）、correctness（tile bit-exact、GEMV ≤0.05% one-ulp tail、rel p50=p99=0）、verdict（M≤2 赢 1.34-1.49×）。
- kernels/arch/README.md（248 行）：inv 对 3 处编辑（:223-225/:1130-1136/:1289，inkling2 模式）、/graph census（1631→1549、libr3dmoe 82 bands）、82 host miss、step-time A/B（净 ≈0，+41..+82 dispatches）、supersede draft 估计、**§5 fires-status 全表（libr3dmoe 4 / librhc 9 / libr3dx 5 / spechub 8）**、§6 follow-ups（inv-writing fused router、libavx host coverage、prefill 测量、multi unpark）。
- kernels/extra：r3dx_extra.h + r3dx_extra_common.h（helpers+prototypes，.hip 未写）。
- kernels/libr3dx/r3dx_rows.cpp:44-45,106-108（整合注释）；kernels/head/rdh_head_smoke.cpp:24,118,120（libr3ahead.so 路径 + 对照 libr3d.so）。

**我们侧**（E:\software\_brilliance_probe\）：
- 装载链：core/engine.h:6-8、core/build/startup.h:4-5、startup.cpp:332、core/plugin/loader.cpp:1203、registry.h:201、plugin_abi_check.h:26/67、abi/rad_abi.h:61、rad_abi_layout.h:61；win/tests/brt_ppc_identity_test.cpp:55、brt_ppc_order_test.cpp:73、ppc_order_win32.h:229；tests/declare_matrix_test.cpp:65。
- 生产 home：build-win\hip\radiance_home\kernels\（start-radiance-qwen4.bat:121 RAD_HOME、:202-203 libr3d.dll 检查）；四 slice .dll（14:27/15:20）+ libr3d.dll（16:53）；服务 PID 58476 @ 20:43:48。
- multi 行：libr3d\r3d_rows.cpp:5889（rad_kernel_chain 可链）、:5876-5904（链式行表）、r3d_i8_gemm_rows.h:40-45（IQ8R 行注释）/:57-63（i8_multi weight hooks）/:65-84（halo_iq8r constraints）、r3dh_gemm_i8a8.hip:841-927/:1113（kpar multi tile）、r3d_selftest.cpp:13932-13995（multi by-value）。
- 点名站点：arch\common\rad_block_attn_gated_q.h:127（kMultiMaxM=16）、:542-572（trunk multi 条件，!iqr 挡 IQ4R）；arch\common\rad_block_dflash2.h:305（kMultiMaxM=16）、:734-761（k/v multi）、:800-819（q/k/v multi）、:1017-1081（dflash_conv_*_rmsnorm/quant，RAD_OP_OPT）、:1656/1694/1746/1797-1799（draft.dflash_config.* gating）；arch\common\rad_block_moe_q.h:441/:541/:1592-1596/:2481/:2495/:2749/2788/2991/2999/3042/3279（inv 基础设施全在）。
- inv 未接线：arch\qwen4exp_fp8\qwen4exp_fp8.cpp（moe_scatter_inv/b_inv/mw.inv 0 命中）。
- hc：arch 侧 rad_block_hc.h 点名 hc_enter:55/hc_read:331/hc_write:342/hc_write_read:435,449/hc_token_gate_eval:731/pid:787/add:869（无 mhc_*）；libr3d\r3d_rows.cpp:5559-5586（原生 mhc 行，服务 deepseek41）；deepseek41.cpp:907/946（mhc_post_collapse/ar_ 点名）；rad_gpu_fuse.h:1084-1184（fuse_mhc_post_collapse_rmsnorm/fuse_ar_...）；r3dh_hc_read.hip:2077（write 折进 normdec）。
- fragW2：libr3d\r3dh_gemm_w2a8_nt.hip:61-73（pre-fix：r4[1]=w1>>s、r4[2]=w0>>(s+2)）vs clone kernels\head\r3dh_gemm_w2a8_nt_fragW2.hip:69-81（修版交换）；libr3d\r3d_rows.cpp:1962（gemm_nt_q_w2a8_halo 注释）/:4910（行）；r3d_selftest.cpp:1721（w2a8 halo 读 libhalo stored form）。
- dflash_conv：libr3d\README.md:69（dflash_conv_t2_g16_bf16 + dflash_select/markov/tree，libhalo ported）；libr3d\r3d_selftest.cpp:870/2224-2257/8291-8396/16493（dflash_conv 行 + numerics）。
- 运行目录：E:\software\radiance-qwen4\（~460 文件：qwen4-unc.*.yaml、exp*.ps1/log、HANDOVER-*.md、fn-radinfo-dump.txt、start/stop bat）；生产 dump（fn-radinfo-dump.txt/exp39-profile400k.log/exp34-replay.log）对 gemm_nt_q_multi/moe_*_inv/mhc_/ihc_/四 slice 名 0 命中（issuance 无直接证据 → unconfirmed）。

**已知基线引用**（AGENTS.md）：400K §266 画像（moe_gemm_q 24.0%/130、gemm_nt_q 21.3%/41、hc_write_read 12.3%/68 ×2 launch 主体 4.2M MAC、gdn_conv_recur 7.1%、logits_gemm 5.4%/1139µs 39 次/60 步、qsa_score 3.8%）；HBM 887 GB/s；decode GEMM 435 GB/s；容器事故「gemm_nt_q i8a8h M=2048 -> no device kernel」（DFlash2 head = i8a8h 证据）；验证三步（417/417 + E7E46DAD1DEA982B + 速度）。