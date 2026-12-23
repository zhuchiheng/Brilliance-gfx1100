# launch 融合族总账（只读调研，2026-12-23）

> 任务：给「launch 融合族」算总账——每步多少次 launch、纯 launch 开销多少、还有哪些跨 op 可融、graph 化值不值。
> 数据源：`docs-probe-results.md`（下称 doc）+ `E:\software\radiance-qwen4\` 日志/metrics + 源码锚点。
> 生产引擎 PID 56420 :8099 未动。没实测的标「静态分析」。

## 判决（一段话）

**launch 融合族的 headroom 已基本采完。** 400K decode 每步 715-803 次 launch（实测），
host 提交地板只占 ~6%，真正的池是 **GPU 侧每-launch 固定开销 3.9-4.2 ms/step（25%）**——
但收这条鱼的三条路全部判过：graph（C1：每 pass 只省 4.2 µs，提交层已贴底）、
每层 megakernel（C11：engine 口径上界 0.683 ms = 4.13% < 1 ms 判定线 6.05%）、
小核融合（C4：(a)(c) 已在生产，(b) qkv multi 1.36% 判负）。纯「合并 launch」型融合
（省 dispatch 不省计算）历史上全部判负或已在生产；本机唯一靠融合赢的大项是
**计算融合改数值路径**（dflash2 i8 FFN 融合 ⇒ 接受率 +3.9pp）。graph 化不值
（decode 参数每步变 + 提交层无成本可回收）。剩余静态候选全部 ≤1 ms 且与已判项共池。
**结论：不值得再动；唯一值得的探针是 qsa select/store 链融合（预期 ≤1 ms，大概率噪声）。**

---

## 一、每 400K decode 步多少次 launch？（Q1）

### 1.1 实测数字（两个口径）

| 口径 | 数字 | 来源 |
|---|---|---|
| **全提交口径** | **715 /step**（425.2 主模型 + 96.0 dflash drafter + 193.8 非 blk） | doc §296 L17278-17443：`_prof.err.log` dump5−dump4 delta，8 步窗口，4838-token 上下文 |
| **全提交口径** | **802 /step**（154,821 ÷ 193） | doc §216 L12123-12187：8K run，profile-ops，`RADIANCE_PROFILE_EVERY=16` |
| **全提交口径** | **802.6 /step**，其中 host-site 仅 1.0（`embed_lookup_q`） | doc §260/§263 L14683：ops-per-step 统计 |
| **op 窗口口径**（真正干活的 kernel） | **~460 /step** = gemm_nt_q 214 + moe_gemm_q 76 + hc_write_read 74 + gdn_conv 28.5 + qsa ~30 + router 38 | doc §285 L16146-16148 |

715 与 802 的差 = **adaptive spec 深度**（`draft-depth: adaptive`，draft-suffix 把窗口填回 7 行；
dflash drafter 96/step 是满深度数）。launch 计数与上下文长度无关（op 图固定，§266 已证
top-3 占比不随上下文增长），所以 400K decode 同样适用这个区间。

### 1.2 结构计数（源码/静态，可复核）

层结构：**30 GDN + 10 attention，非连续**（attention = blk 3,7,11,15,19,23,27,31,35,39）。
blk.1 额外 +6 个 PLE op（ngram 链：ple_mult/ple_norm_key/ple_key/ple_value/embed_lookup/ple_conv），
最长链 28.9 launch/step。

- **GDN 层 = 11 op**：`ssm_inz`/`ssm_ab`/`ssm_out`（gemm_nt_q 族）+ `ffn_gate_up_shexp`/
  `ffn_down_shexp`（shared expert，已折叠形态）+ `gdn_conv_recurrent_update_had` +
  `router_gemm_topk_scatter`（ONE launch 融合核）+ `moe_gemm_q` ×2（gate_up_exps/down_exps）+
  `hc_write_read` ×2（attn_hc_norm/ffn_hc_norm；blk.0/1 是 `hc_read`）。
- **attention 层 = 16 op**：GDN 公共 7 + `attn_qg`/`attn_k`/`attn_v`/`attn_output`（gemm_nt_q）+
  `qk_norm_rope_gate` + `qk_norm_rope_gate_kv_store` + `qsa_block_key` + `gemm_nt qsa_qk` +
  `rmsnorm qsa_q_norm`。
- 实测 delta 平均：GDN 9.8/层、attn 13.1/层（< 声明数 11/16——差值是条件 op / 步形差异，
  8 步窗口含 verify 形态，**静态分析未逐项钉**）。
- 对照：llama.cpp 在 W7900 ~1600 dispatches/token（doc §322 L20008 hipEngine 谱系表）；
  我们 ~3.7-4.3 tok/step ⇒ **~166-217 launch/token，已是融合后形态**（§1607：「我们每层 2 次
  launch，Strata 是 4 次」）。

### 1.3 计数方法（可复核）

1. **`E:\software\radiance-qwen4\ops-per-step.py`**：解析引擎日志的 `per-op timing, rank`
   dump（ROW 正则吃 cumulative calls），相邻 dump 作差，步数用 `logits_gemm #1370` 的 delta
   数；输出 calls/step（dev/host 分列）。改 `LOG` 路径即可复跑任意引擎日志。
2. **dump 差值法**（§296 用的）：`_prof.err.log` 的 cumulative dump，步数标记 =
   `dflash_couple_propose` cumulative（7/15/23/31/39 ⇒ 每窗 8 新步、首窗 10 步）；
   锚点行：L123/321/1651/2981/4311/5641（dump 位置）、解析脚本 `qkv-audit.py`。
3. **`/metrics` 没有 launch 计数器**（`metrics-d09.txt` 全表核对：只有 step-seconds/tokens/
   draft-accept 族）⇒ 计数只能走 profile dump。
4. profile 绝对值不可迁移（放大 2.5-3×，§271/§293），**只有比例与 delta 可用**。

---

## 二、纯 launch 开销 + host 串行占比（Q2）

### 2.1 三口径的 launch 开销（全部实测）

| 口径 | 每 launch | × launch 数 = 每步 | % of 16.45 ms | 来源 |
|---|---|---|---|---|
| host 提交（AQL b2b 地板） | **1.30 µs** | 0.93-1.04 ms | **5.7-6.3%** | `tools/kbench_timer.cpp:433-466`（4-byte fill 经 stream gate）；§286 per-op host dispatch 0.53 µs |
| host enqueue 实测（rank，含 libavx CPU op + 采样 + 填参） | — | **2.08-2.27 ms** | **12.7-13.8%**（8K 实测 11-12%；400K op 图相同 ⇒ 同量级，**400K 未单测**） | doc §217 L12187-12239 |
| GPU 侧每-launch 固定开销（dispatch/drain 池） | 8-9 µs（probe 口径） | **3.9-4.2 ms**（上界 6.8 ms @800 口径） | **24-25%**（上界 41%） | doc §285 L16146-16148、§271 L15269-15295 |

关键机制（§271 L15287-15292）：**host 提交只要 0.7-0.9 µs**（i8v_probe `host us` 列），
10 µs 量级的固定成本是 **GPU 侧每次 launch 的网格开销**（48 CU 的调度/排空，与字节数、
N 基本无关；M=1 时底价 6.7-7.0 µs）。⇒ 融合要收的是 GPU 侧固定池，不是 host 队列。
probe→engine 换算比 2.75-4.31×（§295 五，qkv_occ.log），engine 口径每-launch tail+dispatch
只有 **1.29-2.02 µs**（§298 三 L17621-17631）。

### 2.2 16.45 ms 的完整分解（§285 L16126-16144，实测）

```
~4.1 ms  launch 固定池（25%）        ← 本族攻击对象
 1.9 ms  trellis u4 解码指令（12%）  ← C2 码域迁移，已关（iqr 即最快）
 2.8 ms  间隙/sampler（17%）         ← 大头是依赖等待不是提交（§286/§290）
2.2-3.0 状态类 latency op（gdn/qsa/router）
~5.3 ms  贴顶流式（550-750 GB/s 边际 = HBM 顶）
```

利用率 25%（@887 GB/s）/ 40%（@553）。**「这台机器的 decode 已基本是指令/调度机器，
不是带宽机器」**（§285 L16144）。字节预算 ~3.6 GB/步（routed experts 0.52 + dense trunk
1.54 + head logits 1.12 + 其余 ~0.44）。

### 2.3 libavx host 串行（铁律零那 2129 op）

- 电源计划 平衡→高性能 = 100.82→260.68 tok/s 中位（**2.47×**，AGENTS.md）⇒ host 串行块
  整体跟 CPU 频率走，是真实成本面；它量的是**全部 libavx host op 的串行总和**。
- 其中**阻塞式 host 站点只有 1 个**：`embed_lookup_q`（19 GiB n-gram 表在磁盘，设计必然），
  占 profile 时间 **0.6%**（doc §189 L9924-9938，193 步窗口）——decode 已 99.4% GPU 驻留。
- rank 2.08-2.27 ms 的构成 ≈ launch 提交（~1.0 ms）+ libavx CPU op/采样/填参（~1.0-1.2 ms）。
- 步间空洞 0.7 ms（3.8%）+ kernel 间隙池 ~2.4 ms/step（大头依赖等待，§286 L16274-16276）。

### 2.4 单 op 内的 launch 固定成本（最大单项）

`gemm_nt_q`：214-221 calls/step，6.56-6.87 ms/step（39.5-41.5%，exp43 消融 base 16.54），
其中固定开销 214 × 8-9 µs ≈ **1.9-2.1 ms = 该 op 的 29-32%**（§271/§285/exp43 §293 L16880）。
流式部分已贴顶（边际 550-750 GB/s，warm/cold=1.0）⇒ 唯一可收的是固定池，而收它的
megakernel 路已判（§298）。exp43 十三臂消融全表（400K/256gen）：
gemm_nt_q 6.87（41.5%）/ moe_gemm_q 4.34（26.2%）/ router 2.53（15.3%，**已是融合后**）/
hc_write_read 1.32（8.0%）/ gdn_conv 1.11（6.7%）/ qsa_score 1.07（6.5%）/ logits 0.89（5.4%）/
attn_paged_gate_had_quant 0.56（3.4%）/ gemm_nt 0.50（3.0%）/ dflash_conv 0.39（2.3%）/
qsa_select **−0.20**（跳过反而慢，等待重排）/ gated_had_quant_i8g **−0.97**（负）。

---

## 三、跨 op 可融候选清单（Q3）

### 3.1 已融合（在生产）

| 融合 | 类型 | 现状 / 实测 | 锚点 |
|---|---|---|---|
| `qsa_work_bkey_tail`（3→1，row `cQsaWorkBkeyTail`，门 `RAD_QSA_WPT`） | launch 合并 | §317 同二进制真 A/B = **+0.5%（噪声）** | `libr3d/r3d_rows.cpp:3189`、`arch/common/rad_qsa.h:293-296`、tie `libavx/avx_qsa.cpp:14`、a935 移植 7b2fafd |
| `hc_write_read`（write 内嵌 normdec，**2 个 launch**） | 计算+launch | 54.6-74.1 calls/step、3.1-12.3%；残余 25 `hc_write`/step 是链头（8 条链无 prev write 可折）⇒ 结构性不可再折 | §295 L17257、`r3dh_hc_read.hip:2077`、AGENTS.md 基线 |
| `router_gemm_topk_scatter`（GEMM split partials + top-k + counting sort + shared-expert gate，**ONE launch**；约束 M≤16、n_expert≤512、top_k≤32、M*top_k≤1024；`_upto64` 版 M=1..64） | 计算融合 | 38/step；2.53 ms/step **已是融合后数字** | `libr3d/r3d_rows.cpp:2330`/`:2344`、§298 错一 L17604-17612 |
| dflash2 `decl_gated_fold_i8`（drafter FFN gate·up→silu→quant 3→1） | 计算融合（**改数值**） | 接受率 42.5%→46.4%（**+3.9pp**），tok/s +4.8%，ms/step 持平——本机唯一「融合靠数值赢」的先例 | `arch/common/rad_block_dflash2.h:796-802`、§279-2 L15786-15811 |
| `qkv_norm_rope_kv_store`（norm+RoPE+cache-write 折叠，C4(a)） | 计算融合 | 7.5 calls/step、1.4%（仅 dflash.blk.{0..4}） | §295 L17255 |
| shared-expert 臂 gate_up+quant 折叠（`op_sh_gated` = `decl_gated_fold_iqr`/`_i8`） | 计算融合 | 已在生产（`ffn_gate_up_shexp` 即折叠形态） | `arch/common/rad_block_moe_q.h:527`/`:2580`/`:2590`、`arch/common/rad_linear.h:2543-2617` |
| GDN in_proj（ssm_inz 单 GEMM N=12288 + a|b 走 `op_ab`） | 已是融合形态 | **我们 2 launch/层 vs Strata 4**；再并入 a|b 被 fp8/bf16 精度差挡住 | §三十七 L1593-1680（`:1607`）、`arch/.../rad_block_gdn_q.h:8-23` |

### 3.2 已判 / 已关（不要重开）

| 候选 | 类型 | 判决 | 锚点 |
|---|---|---|---|
| C4(b) `gemm_nt_q_multi`（attn_qg+k+v 三条同 M/K/group 融成一条） | launch 合并 + occupancy | **0.224 ms = 1.36% < 1 ms 线**（发射项 20 launch×4.14 µs = 0.083 ms = 0.50% 低于 1.3% 噪声地板；occupancy 项 N=512→9216、4→72 blocks 实测后仍不过线；arch 侧已全接好，缺 libr3d row） | §295 L17135-17276、`abi/rad_op_schemas.h:948`、`arch/common/rad_block_attn_gated_q.h:126/521-549` |
| C11 每层 persistent megakernel（425.2→40 launch） | 全融合 | **上界 0.683 ms = 4.13% < 6.05%（1 ms 线）**：形态 A 385.2×1.30 µs = 0.501 ms（3.03%）+ GPU tail 0.116-0.182 ms。Strata 自证：逐层 +6.5%（4d1ab01c）→ 整窗只 +1.6%（f59a2c2c，覆盖率缩水）；fused-node 路径反而赢（9.96 vs 10.06 ms/window，`src/core/verify.cpp:1888-1894`）；单卡 = tier C，他们自己不开 mk（`arch_defaults_test.cpp:218`）。硬约束：persistent grid ≤ 共驻留（48 CU×blocks/CU），否则自旋饿死（§292 G 案：384>48 ⇒ 77.75×） | §298 L17581-17719 |
| GDN+HC 融合（out 投影 epilogue 折进 hc_write） | launch 合并 | **0.015%**：`y` 只占 hc_write 流量 11%（2B vs 16B）且刚被写过大概率在 L2；SKIP_Y 实测差 19 ms；2640 次 launch 也只值 ~14 ms | §三十九 L1757-1820 |
| prefill 版 hc 融合（`kHcWreadRows` 16→2048） | 计算融合 | **0.09% 差，已回退**（融合版为 decode 8 行调的，M=2048 时更重的 kernel 吃掉收益） | §七十 L3341-3361、`arch/qwen4exp_fp8/qwen4exp_fp8.cpp:362-363` |
| 纯「合并 launch」族（省 dispatch 不省计算） | launch 合并 | **整族在关闭清单**：§272-⑧ 层间串行挡死；hc 融合实测「只合并了 launch，没有减少任何一次 h 的读写，寄存器压力更大反而略慢 +1.9%」 | §285 L16231、§三十九 L1835-1836 |
| C5 sampler 进 graph | — | 随 C1 事实死 | §297 |
| logits_gemm + 采样融合 | — | logits 贴 HBM 顶（893 GB/s，1.0× 离底）；C3 head screen = 共享 GPU 时钟墙 | §266/§285 L16135、§288 |
| qsa_select 链再动 | — | 跳过反而慢（−0.20，等待重排）；split 已打满（96 splits = 96 CU，`docs-probe-results.md:14936-14938`） | exp43 §293、§299 L17725-17755 |
| C9 split-KV / C10 NT-hint / C12 NT 流式 | — | 三项全判负（靶都被更早的节量过） | §299 L17720+ |

### 3.3 剩余候选（全部静态分析，预期 ≤1 ms）

| 候选 | 类型 | 池 | 评估 |
|---|---|---|---|
| **qsa_score+qsa_select+qsa_tail_store 链融合**（sglang TopK V2 #30274 的对应物：top-k 选择与 page-table transform 融合） | 计算融合 | qsa 家族 ~1.1-1.8 ms；可攻 1.63 ms（score 1.07 + attn_paged_gate_had_quant 0.56，§299） | 唯一没被逐条判过的融合对；但 bkey_tail 先例（+0.5% 噪声）与 select 负值都指向噪声区。**最小验证 = probe 加 qsa shape 行，不动 libr3d 不停引擎** |
| moe_gather（35/step，40 rows n=2048 top_k=8）折进 router scatter 或 routed gate_up | launch 合并 | moe_gather 行 | router 已 ONE launch；gather 是独立 row；routed 专家 gate_up+down 之间隔 silu-quant，fold 形态（gated_fold）对 per-expert gather 索引未验证 |
| PLE blk.1 ple_key+ple_value 多 GEMM 合一 | launch 合并 | 6 PLE op/step（单层的链） | qkv-multi 同形（那族已判 1.36%），单层池更小 |
| gemm_nt_q ↔ moe_gemm_q 之间 | megakernel | = C11 | 已判（跨层融合只能走 megakernel 路） |
| logits_gemm ↔ 采样 | — | — | 已判（贴顶 + C5 死） |

**sglang 三件的对应关系**（§322 L19972-20044）：
- **Indexer prologue fusion（12 kernels→4，bs=1 decode ~8%，#27705）** = 我们 `qsa_work_bkey_tail`
  的放大版——**已落地**（3→1），放大版没拿到数是因为我们的 prologue 本来就小（+0.5% 噪声）。
- **TopK V2（#30274）** = router ONE-launch 已落地；qsa_select 独立在跑，剩余融合对见 3.3。
- **Spec V2（CUDA-graphable draft-extend，e2e +11%）** = 结构性已有：draft-suffix（MTP 串行
  pass ~7→~2，64K +38%/250K +22%/370K +28%）+ DFlash2 block drafter 一个 query pass 覆盖整块
  （IndexShare，`core/engine_draft.cpp:183-184`/`:693`）。它的 graphable 部分随我们 C1 关闭不适用。

---

## 四、CUDA/HIP graph 的可行性（Q4）

**机制在、修好了、但值不值的答案是「不值」。**

- 设施：`core/runtime/ctx.cpp:1659-1806` `BRILLIANCE_GRAPH_*` 全家桶
  （REPLAY/PREFILL_ONLY/FIRST_ONLY/MAXSEGS/SUBMIT_EACH/MAXOPS/NOLAUNCH/PROBE，
  `getenv != nullptr` 默认关，生产 yaml 未设 ⇒ 关）。capture 在 host op 之后的第一个
  device op 开、host op 到来时 `capture_flush()`（§263 的 400K 崩溃
  「capture left ACTIVE after op 'embed_lookup_q'」⇒ `hipErrorStreamCaptureUnsupported`
  是这套边界的动机；修后 **prefill 12 segments golden 393 ✓**，`ctx.cpp:1681-1686` 注释）。
  `win/brt/hip_device.cpp:1914-1997` capture；tape/chain/concurrent 三个近亲机制在
  Windows 全死（`win/cmake/RadWindows.cmake:438` 排除 aql.cpp、`core/device/dispatch.cpp:1162`
  名字门、`dispatch.cpp:107` 落 host+HIP）。
- **判决（§286 L16260-16283，graphrate.hip 实测）**：per-op host dispatch 0.53 µs；
  graph replay 对 45-dispatch pass 只省 **4.2 µs**（0.09 µs/dispatch）；graph floor 1.23 µs
  ≈ 普通 launch b2b floor 1.30 µs ⇒ **提交层在本机没有可回收成本**（AQL 直提交已贴底）。
  decode 每步参数变（block table、advance positions、KV 页游标）⇒ 逐节点
  `hipGraphExecKernelNodeSetParams` 吃掉 4.2 µs；且 decode 过 graph 会污染下一个 op 的参数
  （speculative width + host embed_lookup 不过段）。
- **Nibbler/hipEngine 的 0.44-0.75 µs node vs 18 µs plain launch**（§285 L16148、§322）
  是 Linux+CUDA 栈的数——他们没有 1.30 µs 的地板可贴。我们的空 kernel 地板实测 4.7 µs、
  AQL b2b 1.30 µs，**没有 18 µs 可收**。
- **关键**：3.9-4.2 ms 的 launch 固定池是 **GPU 侧 dispatch/drain**——graph 省的是 host
  提交，不省 GPU 网格开销 ⇒ graph 碰不到这个池的主体。C11（megakernel）才是碰池的形态，
  已判 4.13%。
- 唯一剩余用途：prefill 208,925 launches / 88.8 s 步里 24.4 s 等 host（`ctx.cpp:1577-1589`
  注释）——`BRILLIANCE_GRAPH_PREFILL_ONLY` 模式存在，但 §260 全驻留后 prefill 瓶颈已移到
  算力，TTFT 不是目标线（目标是 400K chat decode >200 tps）。
- 兼容性提醒（AGENTS.md）：device printf 会死锁 400K prefill；graph 与 tape/chain 同族，
  Windows 上整族死。

---

## 五、值不值得动 + 最小验证

**判决：不值得动。** 理由三条：

1. **池大但收口全判过**：launch 固定池 3.9-4.2 ms（25%）是全机最大单池，但
   graph（4.2 µs/pass）、megakernel（上界 4.13%）、小核融合（a/c 在生产、b 1.36%）
   三条收口全部 ≤1 ms 线（6.05%）或已在生产。纯 launch-merge 型是历史关闭清单。
2. **池的本质是「必须 launch 的 op 各付一次 GPU dispatch/drain」**：460 个工作 kernel
   各付 ~8.5 µs（probe 口径）/ ~1.3-2.0 µs（engine 口径）。融成 40 个层核 = 每层一个
   megakernel，Strata 自证 +6.5%/层 → +1.6%/窗（覆盖率缩水），且 fused-node 路径反而赢。
   gap 池 2.4 ms 的大头是依赖等待，launch 合并碰不到。
3. **周边大项也采完了**：gemm_nt_q 41.5%（唯一未打大项）的三条路 C6 阶梯表/C7 few-row
   WMMA/C12 NT 流式全判；trellis 指令 1.9 ms 的 C2 码域迁移已关；logits 是时钟墙；
   剩下的杠杆是接受率（语料切片摆 20pp）。

**唯一值得的探针（如果想钉死最后一颗钉子）**：qsa_score+select+tail_store 链融合
（3.3 表第一项）。最小验证 = `deploy/windows-launchers/probe/` 里给 qsa 四件套的 shape
加行（i8v_probe/qkv_occ 手法：N 自由变量、不动 libr3d、不重编引擎、不停引擎），
量 score→select→store 三发连发 vs 融合的成本；**省 ≥0.5 ms 才动 arch**。
预期 ≤1 ms、大概率落在噪声区（bkey_tail +0.5% 先例、select 负值先例）。
判定线沿用：400K 钉语料切片、det-check 哈希 `E7E46DAD1DEA982B`、8K/800/3-5 发中位。

---

### 附：本报告引用的锚点索引

- doc = `E:\software\_brilliance_probe\docs-probe-results.md`：§三 L72-86（launch persistence
  2.288 µs/launch、0.5% 上限）、§三十七 L1593-1680、§三十九 L1757-1845、§七十 L3341-3361、
  §189 L9895-9961（host 站点 0.6%）、§216 L12123-12187（802/step）、§217 L12187-12239
  （rank 2.08-2.27 ms）、§260/§263 L14655-14688（graph 崩溃、802.6、24.4 s）、§266 L14760+
  （400K 画像）、§271 L15199-15340（gemm_nt_q 10 µs 固定、消融 6.56 ms）、§279-2 L15786-15811
  （dflash2 gug 接受率）、§285 L16082-16259（字节预算、C1-C12 候选表、launch 池 3.9-4.2 ms）、
  §286 L16260-16283（graph 判负）、§290 L16502-16589（exec-model 盘点）、§291 L16591+（PDL/
  chain/tape）、§293 L16829-16898（exp43 十三臂）、§295 L17135-17276（C4(b) 判负）、
  §296 L17278-17443（715/step、层结构）、§297 L17445-17579（C1-C12 收官）、§298 L17581-17719
  （C11 判负）、§299 L17720+（C9/C10/C12）、§303 L18816（ngroup）、§322 L19972-20044、
  §323 L20046-20073。
- 源码：`tools/kbench_timer.cpp:433-466`、`core/runtime/ctx.cpp:1577-1589/1659-1806/1923`、
  `core/runtime/issue.cpp:344-357/1583-1630`、`libr3d/r3d_rows.cpp:2330/2344/3189/3646-3656`、
  `libr3d/r3dh_gemm_i8a8.hip:839-851`、`libr3d/r3d_i8_gemm_rows.h:93-103`、
  `arch/common/rad_block_dflash2.h:796-802/833/837`、`arch/common/rad_block_moe_q.h:527/2580/2590`、
  `arch/common/rad_linear.h:2543-2617`、`arch/common/rad_block_attn_gated_q.h:126/521-549`、
  `arch/common/rad_qsa.h:293-296`、`abi/rad_op_schemas.h:948`、`core/device/dispatch.cpp:107/1162`、
  `win/brt/hip_device.cpp:1789-1797/1914-1997`、`win/cmake/RadWindows.cmake:438`、
  `src/core/verify.cpp:1888-1894`、`arch_defaults_test.cpp:218`、`core/engine_draft.cpp:183-184/693`、
  `libavx/avx_qsa.cpp:14`。
- 运行目录：`E:\software\radiance-qwen4\ops-per-step.py`、`_prof.err.log`（dump 锚点
  L123/321/1651/2981/4311/5641）、`qkv-audit.py`、`metrics-d09.txt`（无 launch 计数器）、
  `exp43-fixed.log`、`qwen4-unc.dflash2.yaml`。