# Prefill/TTFT「新 kernel」headroom 判决报告

日期：2026-12-23 ｜ 调查人：prefill-kernel-probe（只读，未改代码）
对象：Radiance 2.8.0 / Brilliance gfx1100 fork，Qwen4-35B-A3B（40 层），RX 7900 XTX over USB4，生产引擎 PID 56420 @8099。

## 判决（先行）

**Prefill 在 kernel 级已闭死。闭的层次：配置层（§316）→ QSA kernel（§341）→ MoE/GEMM/HC/chunk/spill 全部收口（§49/§50/§170-177/§337b-339）。**
唯一还开着的不是「缺 kernel」，而是「换设计」：nefon PHOTON-DSA v3 的有损层级 prefill 压缩（同卡实测无损档 6,895.5 tok/s = 我们 1.38×），但那是引擎级工程（~230 MiB 适配器 + `--prefill-profile`），不是可移植的 .so，且是有损档。

---

## 一、问题 1：prefill 是否已闭？——闭了，逐层证据

| 层 | 状态 | 证据（文件:行） |
|---|---|---|
| 配置层 | 判负 | §316 戊/己，docs-probe-results.md L19685-19757：并发/int8-HC（§306 乙 N/A，宽流已 BF16）/Fused FP16 pair（TP 数，1-GPU N/A）/SB=256 spill（§305 L19122-19189）全关 |
| QSA kernel | 判负 | §341①，L20630-20652：qsa_score_thread_kernel 移植探针后 prefill M=64/256/2048 = 2.11/2.20/1.47× 慢，判据「≥1.5× 才 port」无一达到；线程核 beat scalar 8-13× 但坐 scalar-FMA roofline ~29.9 TFLOP f32，低于 WMMA mx |
| MoE | 指令数下限 | §49 L2414-2464（moe 走 r3dh_moe_gemm_iqr.hip，「decode 是成本，~300 向量指令/unit/lane」）；§50 L2465-2509（每 128-K unit ≈208 指令，「这条线关闭」）；§176 L8905-8974（split-load 预取与 IQR 编码不兼容，IQR 路径已在指令数下限）；§338 L20554-20577（生产 moe = trellis u4-mad，decode+prefill 全 0 spill，「瓶颈仍是 IQR 解码指令数」） |
| GEMM | 带宽界 | §44 L2162-2207：prefill tile_kernel barrier 只值 1.15×（staging 才是必要流量 1.80×）；prefill GEMM 跑 527 GB/s（M=2048 = HBM 960 的 55%）；barrier 全消上限 ≈ 整体 1.8%，不值 |
| HC 融合 | 已测负 | §70 L3341-3361：kHcWreadRows=16（arch/qwen4exp_fp8/qwen4exp_fp8.cpp:362-363），参数化测 2048 行 prefill 差 0.09%（91127 vs 91046 ms），哈希同，已回退——融合版为 decode 8 行调的 |
| chunk | VRAM 锁死 | §171-174 L8559-8826：chunk 2048 由 geometry.cpp:38-39 + checkpoint_interval 锁；max_tok 4096 → arena 2.58 GiB > 余量 1.35 GiB（差 0.17 GiB），四次尝试全失败，两约束互斥 |
| spill | 全清 | §337b L20520-20553（gemm_i8a8_tile SB=256 198 spill → 0）；§338/§339 L20578-20601（vsa_attn/halo_attn_dense off-path，spill 普查 decode+prefill 彻底收口） |

**没扫过的 kernel 级 headroom：没有了。** §339 L20599 自己就把 prefill 定性为「新 kernel 活——prefill 路径的 op 全是已有的，非 spill 修复」，而 §331/§332 全域普查（L20259-20346）的净结论是「kernel 家族没有大杠杆」。

## 二、问题 2：冷 prefill 69.7 s 的 op 分解

**最近一次稳态 prefill profile = dump #3（§164，L8063-8105，2026-12-14，20,333 ms）。post-2.12（12-23 merge，§326 L20119）之后没有新的 prefill profile**——2.12 是 dtype 语义改动，上游尖端零新 kernel（L20211），op 家族结构未变，但份额数字标注为「2.12 前实测，外推静态分析」。

稳态 prefill 画像（与 decode 画像高度相似，差 3-5 pp）：

```
gemm_nt_q                 25.0%   ← M=2048 带宽 527 GB/s（§44）
moe_gemm_q                24.6%   ← IQR 解码指令数下限（§49/§50/§338）
attn_paged_gate_had_quant 16.2%   ← 6.7 TFLOPS = 峰值 11%（§85），负载不均已被 42.7 blocks/CU 摊掉
hc_read                   12.2%   ← 融合版被 16 行上限挡在 prefill 外（§70）
hc_write                   7.1%
qsa_score + qsa_select     4.07%  ← §170 L8532-8546（650 calls）
gdn_chunk_scan             2.3%
kv_store_streamed          2.1%   ← 流式时代残项；§260 全驻留后 kv_resolve 已消失
```

**IQR 解码成本在 prefill（M=2048）是否成立？成立，且是大头。** 机制：moe_gemm_q 每层每步一次调用（15440 = 40 层 × 386 步，§177 L8991），gate/up+SwiGLU+down 已融在一个发射里；成本在 IQR 解码指令数（~208 指令/unit，§50），**与 M 无关**（§49：权重解码量只随 N×K 走，M 翻四倍时间不变）——所以 M=2048 不改变每权重单元的解码指令数，moe_gemm_q 的 24.6% 就是这条指令数下限的体现。**这与 moe-gemm-q 方向完全重叠**：该方向的杠杆只有「换格式降解码指令数」，而容器已是 trellis u4-mad（§338 L20554-20577），§176 已判 IQR 路径在指令数下限。⇒ prefill 的大头 = moe 解码 + gemm 带宽，两条都坐 roofline，没有 kernel 级空转。

## 三、问题 3：新 prefill kernel 候选逐个判

**(a) Strata #10687 BF16 WMMA grouped experts（§322 L19972-20044）——不缺。**
他们的 5.4×（454.7→2438.8 tok/s）两个前提我们都没有：① 他们的 MoE 是多 kernel（gate/up、SwiGLU、down 各一次发射），grouped experts 是「把三个合成一个」；我们的 moe_gemm_q/moe_iqr_kernel 早已融合，剩余可融的 gather+scatter 只占 1.2%（§177 L8996-9008）。② dtype 不同：他们专家是 BF16，我们是 IQR trellis u4——WMMA 之前照样要先付标量解码指令。另外 Clifford 参照系里 grouped/WMMA 对标的正是 rocBLAS 标量 fallback（4.34×，§332 L20321），不是我们的对手。可抄的只剩 radix top-k 确定性与 indexer WMMA scorer 门控写法（§322 已记）。

**(b) radix top-k / per-row invariant——prefill 侧收益 ≤2%，且是确定性杠杆不是速度杠杆。**
我们的 tie 已确定（§323④ L20046-20073：libavx/avx_qsa.cpp:14/:441-474/:211-214，block 序发射，absent page 填 -INFINITY）；QSA 全部只占 prefill 4.07%，「QSA 快一倍只省 2%」（§170 L8532-8546）。

**(c) prefill-specific WMMA 专家路径——已有。**
prefill 的 gemm 走 WMMA（§341：mx 形态在 prefill M=64/256/2048 全胜）；moe 的 prefill 形（map=false，Lb0）VGPR 158-182、0 spill（§338 L20573）。唯一的「新」变体是 mx1h，已 land 默认 OFF 且 decode 门（M≤4）在 prefill 形状上不触发（§324/§340）。最接近的活候选是 nefon 的 `NEFON_HIP_FUSE_EPILOGUE`（M=1 router+top8 & WHT128+gate_up 融合，−40 launches/step）——但那是 **M=1 decode 形状**，不是 prefill M=2048，落点应归 decode 线而非本报告。

**(d) chunk 大小——Strata 5.4× 里混的 --chunk 8192 我们不可达。**
§177 L9020 已判「两个 VRAM 约束互斥，本机不可达」；§171-174 四次 4096 尝试全败（差 0.17 GiB）。且 chunk 杠杆主要救小 prompt  regime（§171：8K prefill 慢 26% 因 chunk 2048）；348K 冷 prefill 已线性 0.1998 ms/tok（§316），per-chunk 固定开销摊薄后不是瓶颈。**除非换更小模型格式或减专家常驻，chunk 关闭。**

**唯一真候选（超出 a-d）：PHOTON-DSA v3（nefon，同卡 7900 XTX）。**
层级 8× prefill 压缩（exact front/system anchoring + Tri-Signal indexer + 自适应预算 72..120）：有损档 19,845 tok/s @142.6K；**无损冷档 6,895.5 tok/s @255K = 我们 5,005 的 1.38×**（docs/four-engine-deep-dive-20261223.md §4 L326-379）。移植 = 引擎级工程（~230 MiB 适配器 + `--prefill-profile photon-dsa`），不是 .so；且 19,845 是有损档不能直接比。§331 判决已定：观察项，除非 prefill 成为靶。

## 四、问题 4：TTFT 用户侧真值

| 用例 | 现状 | prefill 新 kernel 值多少 |
|---|---|---|
| 重复 prompt chat（主用例） | 热 TTFT 0.42-0.54 s（prefix cache 全命中，只剩读最后 chunk + 首 token，与长度无关，§316 L19685-19757） | **≈0**。热路径根本不过 prefill kernel |
| 长文首读（novel prefix） | 真冷 348,861 tok = 69,699 ms = 5,005 tok/s，线性 | 一次性 UX。假设拿到 nefon 无损档 1.38×：69.7 s → 50.5 s，省 19.2 s，**每个 novel prefix 只省一次**；而最大的账（88.8 s → ~71 s，host-bound 24.4 s 空等）已被 §260 全驻留消掉，不是 kernel 的账 |

结论：chat 用例热 TTFT 已够好；冷 69.7 s 只在 novel prefix 出现且已线性无空转。**prefill 新 kernel 的用户侧价值 = 长文首读的一次性等待缩短，非复利成本。**

## 五、值不值得动 + 最小验证

**判决：不值得动。** 闭死依据不是单点测量而是三层收口的交点：配置层（§316）、QSA kernel（§341）、其余（§49/§50/§170-177/§337b-339/§44/§70/§171-174）——prefill 路径上每个 op 都坐在自己的 roofline 上（moe = IQR 指令数下限、gemm = 527 GB/s 带宽、attention = 负载已摊平、chunk = VRAM 锁）。剩余唯一 1.38× 候选（PHOTON 无损档）是有损设计 + 引擎级工程，属于「采纳决策」不属于「缺 kernel」，且 decode 才是本项目的靶（AGENTS.md：400K decode >200 tps）。

**若仍要复核（成本一次引擎跑，零重编）**：开 `RADIANCE_PROFILE_PREFILL`（§161 L7835-7900，engine.cpp 一行）在生产配置上打一次 prefill profile，确认 dump #3 的份额仍成立（gemm_nt_q + moe_gemm_q 合计 ≥45%、kv_store_streamed 在全驻留下进一步缩小）。若份额漂移出「双 roofline」结构，才值得重开 kernel 线；否则维持闭死。
**标注**：dump #3 画像为 2026-12-14（2.12 前）实测；post-2.12 无新 prefill profile，本报告对 2.12 后的份额判断为静态分析外推（依据：2.12 = dtype 语义改动、上游零新 kernel，§326 L20211/L20119）。