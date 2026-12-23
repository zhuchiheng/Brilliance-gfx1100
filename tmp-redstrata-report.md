# RedStrata f1efdb10 判决：Wave32 WMMA + Layer-First 16K Prefill 值不值得借到 Qwen4 道

调研代理 redstrata-dig · 2026-12-23 · 只读（未改代码，报告不提交）
对象：dai8647/RedStrata `f1efdb10`（2026-12-22，`feat(nemochonk): Phase 5-8A RDNA3 Wave32 WMMA + Layer-First 16K Prefill`，17 文件 +4192/-26）+ 前序 `21ce403b`（12-21，SSE prefill keepalive + dual-pin 6-slot N-1 prefix cache）。
素材落盘：`E:\software\_brilliance_probe\tmp-redstrata-fetch\`（commit JSON、逐文件 patch、README 全文）。锚点均为 patch 内行号 / 文件:行。

## 0. 一句话判决

**不值得整体搬；值得捡 2 个零件。** 这套 commit 的两台 headline 机器（bucketed WMMA MoE、Layer-First Macro Chunking）都是为 **7800 XT 16 GB + PCIe 3.0 + 冷专家外置** 的瓶颈写的——我们的 24 GB XTX 专家全驻留、prefill 算力受限，两个瓶颈都没有靶子；Wave32 WMMA 本身与我们 libr3d 生产核**同层**（同一条 `wmma_i32_16x16x16_iu8_w32` ISA），不是更深一层。可借残余：① NT_M 分桶工作表的**思想**（若我们 prefill MoE 有尾部空转）② MTP `kv_only` 早退（若我们 drafter prefill 走全 pass）。另有一个已判负的先例要记住：他们的 Q6_B32 直读 INT8 WMMA GEMM **输给 rocBLAS Tensile BF16**（pp4096 477.6 vs 658.7 tok/s，`nc_hip_wmma_gemm.cuh` 头注释）——印证 §333「技术层全搬数字不搬」。

## 1. 他们改了什么（机制）

### 1.1 Wave32 WMMA（`nc_hip_wmma_moe.cuh` +833，Phase 5/7）
- **不是**新 ISA 原语，是把 RDNA3 已有的 wave32 WMMA 组织成**分桶分组 MoE 调度**：host 侧按专家建 pair 表（确定性 (tok,k) 序），按每专家 pair 数分桶 NT_M∈{1,2,4,8} = 16/32/64/128 pairs/CTA（rem>64→取 128，>32→64，>16→32，否则 16；`build_batch_worklist`），零 GPU histogram、零 D2H sync，packed int32 meta 走 pinned ring（`WMMA_META_RING`）异步上传（patch:68-82, 124-216）。
- 两种权格式两条核：MXFP4→kernel 内量化 INT8 走 `wmma_i32_16x16x16_iu8_w32`；QTIP3 3.0bit trellis **on-the-fly 解码→BF16** 走 `wmma_f32_16x16x16_bf16_w32`，解码出的 b_frag 跨 NT_M 个 token tile 复用（注释：16..64× fewer decodes，cos=0.999993）。
- 输出聚合 = **确定性 CSR scatter-add，零 atomicAdd**，bit-reproducible（`k_csr_scatter_add`）。
- scratch 全部从 MoE 期间空闲的 `g.d_fp8_deq` 里切（`run_wmma_moe_macro`，`nc_mixers.inl` patch:86-295）→ **零额外 VRAM**。
- 冷专家经双缓冲 `g.slab[0..1]` 流式进 VRAM，**batch i+1 的 H2D 与 batch i 的 WMMA 计算重叠**（`STRATA_HIP_SLAB_PREFETCH` 默认开），随后 LRU 提升热槽（`nc_mixers.inl` patch:258-293）。
- **入口门**：`staged()` 里 `T>=9 && wmma_enabled()` 才走 WMMA 宏观路径（patch:299-308）——即 **decode（T≤8 verify）不走 WMMA MoE**，走老路径 + 下面的 fused GDP。WMMA MoE 是 prefill 侧机制。

### 1.2 Layer-First 16K Prefill（`nc_engine.cu` +899，Phase 5/6/8A）
- 门条件（patch:207-224）：单 GPU、`T > opts_.max_chunk`（S=子块）、`split_fast && stage_min>0`（**分级专家外置模式**）、无 graph、WMMA 开、`fp8_deq ≥ 32 MiB`；`STRATA_MACRO_CHUNK` 默认 16384，clamp [512,16384]。
- 机制（patch:226-597）：把 **residual streams（R×H floats/token）+ latent_in + topk 全部卸到 pinned host**（`h_macro_streams` 等，patch:24-57），然后按 **MoE 层**组织：每个 MoE 层对整段 macro chunk（≤16384 token）做**一次** WMMA 宏观 MoE pass（冷专家每层只流一遍），之后子块扫描逐 S 块补完该层（shared FFN + up_proj + wide_write）并顺跑中间非 MoE 块与下一层的 pre-MoE/mixer；streams 用 `copy_stream` 双缓冲乒乓与计算重叠（`STRATA_HIP_STREAMS_OVERLAP` 默认开，patch:448-517）；**每层只 sync 一次**（消 K_sub−1 个 WDDM stall，patch:580-583）。
- 收益本质：冷专家 PCIe 3.0 H2D 从「每层 × T/S 次」摊成「每层 × 1 次 / 16K token」——头注释写 **amortizes 4-16×**（patch:206）。macro_cap 按 `fp8_deq_bytes` 反推最大安全值，零额外 VRAM（patch:247-269）。
- 配套：MTP prefill `kv_only=true` 早退——prefill 只需要 MTP 那 1 层 DSA KV & indexer，跳过被丢弃的 attention+FFN，注释「~2.3s @4K、~6.1s @10K，bit-exact KV」（patch:70-76）。

### 1.3 GDP（Gated-DeltaNet mixer）三件套 —— 与 MoE 无关的另一条线
GDP = 24 头、qk head 128 / v head 64、每头 3 个 Householder 的线性注意力层（fused stride 18528 = 3072+9216+4608+1536+24+72，`nc_gdp_prefill_hip.cuh:15`），**与我们 `gdn_conv_recur` 同族**。
- **Fused GDP decode（T=1..8）**：`nc_hip_gdp_fused.cuh` `k_hip_gdp_fused` —— 每头 1 CTA × 256 thr，conv1d(width 4) 寄存器滑窗 + delta-rule 状态 float4 寄存器常驻 + gated o-norm RMS，**4 launch → 1 launch / GDP 层**（32 层/步），conv history 可选记录（bit-exact，给 MTP rollback）（patch:57-240）。
- **Zero-WY prompt prefill（T>8）**：`k_gdp_save_halos` + `k_gdp_conv1d_silu_tiled_inplace`（CONV_BT=256 分块原地 conv）+ `k_gdp_scan_prompt`（B=8 token 块 → 24 步 Householder 顺序扫描，128 thr，`<<<H,8>>>`），替掉 rocBLAS WY-representation GEMM 路径，WY workspace 0 B。**但更慢**：T=4096 时 stage0 424.5 vs 336.2 ms/层（−29 ms/层），换 74.8 MiB VRAM 回收 → **opt-in**（`STRATA_GDP_PREFILL=prompt`，`nc_gdp_prefill_hip.cuh:38-42`）。
- **Zero-Hist verify + 单 launch commit**：`k_gdp_verify_ro` 只读验证不写 ssm/conv（消 106.5 MiB 验证历史 → 每层 +2 QTIP3 槽，**默认开**）；`k_gdp_commit` 一次 launch 提交全部 GDP 层（`<<<n_layers*H, 256>>>`）（patch:348-517, 609-617；`nc_engine.cu` patch:607-631）。

### 1.4 Phase 5-8A 路线（README Phase 5-8A 节 + 各文件头）
Phase 5 = Wave32 WMMA MoE + Layer-First + MTP kv_only + Fused GDP + CPU AVX2 tanh8/E8M0 LUT；Phase 6 = H_streams 重叠 + Zero-Hist GDP verify（6A-1 = Q6_B32 直读 INT8 WMMA dense GEMM，**判负**；6B-1 = zero-WY prefill；6B-2 = zero-hist commit）；Phase 7 = QTIP3 NT_M=8（KT=128）+ 真双缓冲冷 slab 预取；Phase 8A = macro_cap 16384 单 pass（pp10240 → 1,046.7 tok/s）+ QTIP3 scratch 预算修正 + NaN/Inf logit 护栏。8B 未出现（路线未完）。

## 2. 数字（全部 7800 XT 16 GB gfx1101 + Ryzen 5 5500 + PCIe 3.0，README/commit 实测）

| 项 | 前 | 后 | 倍数 |
|---|---|---|---|
| 真实 prefill（128K 生产负载） | ~160 tok/s | **1,012-1,107 tok/s** | 6.8× |
| Phase 8A pp10240 单 pass | — | 1,046.7 tok/s | — |
| decode（tg，4 档 13K-63K） | — | 51.8-69.8 tok/s（MTP acc 75%） | — |
| Q6_B32 WMMA dense GEMM | rocBLAS Tensile BF16 658.66 | 自研 INT8 WMMA 477.64 | **0.73×（负）** |
| zero-WY GDP prefill | rocBLAS WY 336.2 ms/层 | 顺序扫描 424.5 ms/层 | **0.79×（负，换 74.8 MiB）** |

- 对照 §322（tid 4061，**7900 XTX**，f1efdb10 之前）：decode 47.7-65.3、prefill 固定 ~415 t/s。**415 t/s 的短板正是本 commit 治的对象**（~160→1,100 是 7800 XT 口径；XTX 上预期同倍数级但未实测，静态分析）。
- 他们 decode 在 7800 XT（51.8-69.8）与 XTX（47.7-65.3）几乎相同 ⇒ 其 decode 受主机/RAM 侧限（DDR4-2666 + PCIe 3.0 + WDDM），非卡限。
- 对我们：冷 prefill 5,005 tok/s（§316，348,861 tok 语料，0.20 ms/tok）；400K decode MEDIAN 225.3 / 最优 260.9。§322 已判「我们不缺 prefill」；nefon 同卡无损冷 6,895 @255K 同量级（docs L20356）。

## 3. 可搬性：NemoChonk 专属还是 arch-agnostic？

他们的模型形状：NemoChonk-Nano-95B-A7B-Heretic（synthetic0x GGUF，MXFP4_MOE 51.4 GiB，Q8_0 trunk，blk.40 MTP + DSA indexer）：**512 专家 top-10**、29 个 MoE 层共 14,848 专家、专家在 **768 维 latent 空间**（down_proj H→768，W1 768→I，W2 I→768，latent_norm + up_proj 回 H）、GDP 24 头×3 Householder、R 路 wide streams、QTIP3 混合驻留（VRAM=QTIP3 124/512 槽，RAM=MXFP4 冷）。

逐件对我们（Qwen4-35B-A3B：hidden 2048、256 专家选 8、IQR trellis u4、专家全驻留、GDN=gdn_conv_recur、DFlash2 drafter）：

| 件 | 可搬性 | 理由 |
|---|---|---|
| Wave32 WMMA MoE 核 | **同层，非更深** | 我们 libr3d 已在生产同一条 ISA：`r3d_gemm_i8a8.hip:118` wmma_i8 核、`r3dh_moe_gemm_iqr.hip:145` dot_run（sudot4 标量臂，M=1-2）+ :482 WMMA 臂、`r3dh_moe_gemm_q.hip` E4M3→f16 v16hf WMMA。他们的新意在**调度**（分桶工作表 + 零原子 CSR + pinned meta ring），不在核。 |
| NT_M 分桶工作表 | **思想可借，需先证靶** | 我们 top-8×M / 256 专家：prefill M=2048 时每专家平均 64 pair（桶能填满）；decode M=8 时 64 pair 摊 256 专家（大多 1-token 专家，正是 dot_run 标量臂的地盘）。**静态分析**：若我们 prefill MoE 存在小 pair 专家尾部空转，分桶 + CSR scatter 是现成模板；没有空转则无收益。 |
| Layer-First Macro Chunking | **不可借（无靶）** | 它治的是「16 GB 卡 + 冷专家 PCIe 流 + 每子块重复 H2D + WDDM 多次 sync」。我们专家全驻留（elastic 池满、kv-resident 全驻留）、prefill 算力受限（§83：算力受限非带宽受限）、chunk 上限由 checkpoint-interval/VRAM 定（§30/§32/§171/§172：4096 三次尝试、8192 不可达）——layer-first 不改这些边界，H2D 摊薄没有分母。 |
| Fused GDP decode（4→1 launch） | **待查我们是否已融合** | 我们 op 名 `gdn_conv_recur` 暗示 conv+recur 已单核；若已 1-launch 则无物可借，若仍 split（split6+conv+recur+onorm）则此核是现成模板（每头 1 CTA、状态寄存器常驻、bit-exact history）。400K 画像 gdn_conv_recur 7.1%。 |
| Zero-Hist verify + 单 launch commit | **不可借（无靶）** | 消 106.5 MiB 验证历史换 +2 QTIP3 槽/层——QTIP3 混合驻留专属；我们无 QTIP3、专家全驻留、24 GB 余量 256 MiB。 |
| MTP `kv_only` 早退 | **可能可借** | 我们 drafter（DFlash2，容器内 7 行 block head）若在 prefill 走全 pass，kv_only 早退是直白搬运；需先确认我们 prefill 里 drafter 的实际开销。 |
| Q6_B32 直读 INT8 WMMA GEMM | **已判负先例** | 477.6 vs 658.7 输 rocBLAS Tensile BF16（pp4096）→ 他们自己 opt-in 关闭。印证 §333「Clifford 数字不搬」的同款教训：dense 大 GEMM 上手写 INT8 WMMA 未必赢 Tensile BF16。 |
| Zero-WY GDP prefill 顺序扫描 | **慢 21%，VRAM 换速度** | 我们无 WY workspace 压力（无该 VRAM 洞），默认不会开。 |
| CPU AVX2 tanh8/E8M0 LUT | **不可借** | CPU 冷专家专属，我们无 CPU 专家。 |

## 4. 与 rdna3-fusions / Strata#10687 / Clifford 的关系

**同一波「RDNA4/SM86→RDNA3 wave32 WMMA 下放」的第三个实例，但编排机制独立。**
- Strata PR#10687（vletu-ghub，closed 未合，docs L19989-19994）：上游 Strata 的 gfx11 Wave32 BF16 WMMA grouped experts，NemoChonk 95B-A7B 同卡 pp 454.7→2,438.8（121K，5.4×，decode 持平）——**上游主线版**；RedStrata f1efdb10 是 dai8647 fork 的**平行实现**（INT8/MXFP4 + QTIP3-BF16 双路 + layer-first + GDP 融合），同一 wave、不同血统，机制有交集（grouped WMMA experts）但 layer-first/zero-hist/fused-GDP 是 RedStrata 自有。
- nerdrx/rdna3-fusions（§332/§333）：116 个 RDNA4-only fusion 移植**清单**，治 fusion 深度缺口（libr3d 69 vs libr4d 178 op family）——**地图**，不是机制；RedStrata 不在清单叙事里。
- Clifford-Swartz（§333/§335）：裸机 ISA 层实例（32×64 WMMA 4.34× vs rocBLAS 标量 fallback、SWAR 解包、原子退休）——**更底层**；其判决「技术层全搬数字不搬」在 RedStrata 的 Q6_B32 GEMM 负结果上再次成立。
- 三家共同点：都站在 wave32 `v_wmma_*_16x16x16` 这条 ISA 上；差异在各自瓶颈（Clifford=ISA 微架构、#10687=Tensile 替代、RedStrata=PCIe/WDDM 编排）。

## 5. 值不值得动 + 最小验证

**判决：不动 headline，捡两件小零件，全部先过「先测后算」。**

1. **NT_M 分桶工作表（只借思想）**——最小验证：在 prefill 形状（M=2048，256 专家 top-8）下 profile `moe_gemm_q`，统计每专家 pair 数分布与 WMMA tile 填充率/空转 block 占比（全局计数器，别用 device printf）。若填充率 ≥90%（大 M 下平均 64 pair/专家，预期如此）→ 判负归档；若尾部小专家空转显著 → 按 `build_batch_worklist` + `k_csr_scatter_add` 模板做实验分支（铁律二）。
2. **MTP kv_only 早退**——最小验证：在 prefill 里给 drafter 路径打点（我们 8K/400K 各一次），量 drafter 在 prefill 的占比；若 ≥2% 且 prefill 确实跑全 pass → 搬 `kv_only` 早退（他们的量级：−90% MTP prefill 开销，~2.3s@4K）。
3. **Fused GDP 对表**——最小验证：读我们 `gdn_conv_recur` 的 launch 结构（1 个核还是 split6+conv+recur+onorm 多个）；若已单核融合 → 判负归档；若 split → `k_hip_gdp_fused`（每头 1 CTA、寄存器态、T≤8 循环）是现成模板，打 7.1% 那一项的主意。

三件都是「静态分析已定位、一次 profile 定生死」的量级，没有一件需要动 40 GiB 容器或改架构。**RedStrata 整仓不值得跟**：它的生产数字（1,012-1,107 prefill / 51.8-69.8 decode）落在 7800 XT + 外置专家的赛道上，与我们 5,005 / 225-260 不同赛道；§322 的「我们不缺 prefill」结论在 f1efdb10 之后依然成立（他们补的正是我们本来不缺的那一段）。

### 未测项标注
- 「XTX 上 f1efdb10 的 prefill 倍数」= 静态分析（他们只在 7800 XT 测；§322 的 415 t/s 是 f1efdb10 前 XTX 口径）。
- 「我们 prefill MoE 填充率」「drafter prefill 占比」「gdn launch 结构」= 静态分析，待 §5 的三次验证。
- 其余机制描述均出自 commit patch 原文（文件:行锚点见上），parity 门限（cos≥0.9995、max_abs≤0.02）与单测（25/25，cos=1.0）出自 `nc_unit_test.cpp` / README。
