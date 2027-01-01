# 判级史审计 · 可疑度排序清单（2026-12-31）

对象：`docs/probe-results.md` §1–§488（24,803 行，12-13 → 12-31，第 1–10 轮全部判级史）。
方法：8 个只读子代理分段逐节审计（台账 `docs/audit-2026-12/audit-seg-1..8.md`，全部行号锚定）+
lead 磁盘代码/git 亲验 + 与 §486–§488 已有对账合并。总集成 = `docs/audit-2026-12/AUDIT-final.md`。
本文件是 goal 指定的交付物：按可疑度（期望收益 ÷ 复核成本）排序的行动清单。判级史正文更新已写入
probe-results **§489**（清单索引）与 **§490**（收口记录）。

## 使用规则

- 每项开工前先读引用的原节与 AUDIT-final 对应条目；本协议已写到「不需要再读台账也能开工」。
- 新判级一律按 AUDIT-final §五 纪律：判负三问 / 验证四步（400K exp29 为第 4 步，8K 不许终判）/
  A/B 必附生效签名（两臂读数逐字相同 = 自动作废）/ 判级进 probe-results 新节。
- 第 2、3 批需要起服务的项目，prod 8099 让位窗口内做，A/B 两轮镜像序。

## 第 1 批 · 纯文档/零成本（不动引擎）

| # | 项 | 来源 | 动作 |
|---|---|---|---|
| 1-a | E2 build 归属更正 | s7 M1（§441 L23952 区） | §441 头部后注记已落（2026-12-31 本次）；后续任何引用 §441–§456 绝对值处需带 E2 标签 |
| 1-b | ~~历史「1–5% 噪声内」判负降级~~ **DONE 2026-12-31 23:20** | s1 F-7 | ✅ 61 行 / 48 节逐行分类（docs/audit-2026-12/batch1-noiseband.md）：A 17 / B 25 行·20 节 / C 18 / X 1；B 类 20 节头各加 ⚠️ UNVERIFIED-CLOSED 注记，C 类（后双峰）原判保留；12-14 形态数据 0 份 → B 类不可确认降级。probe-results §491 |
| 1-c | ~~8 组判词就地改写 UNVERIFIED-CLOSED~~ **DONE 2026-12-31 23:10** | AUDIT-final §三 | ✅ 全落（就地 blockquote）：§213 chained / §299 C9 / §374 df2 prefix-head / §293 D09 / §四十 split-K / §460 长度腿 / §146 词表裁剪 / §166 小 prompt 26% / §358→§386→§388 名实分离（§358/386/388 三处头部各加注） |
| 1-d | ~~冲突裁决落地~~ **DONE 2026-12-31 23:25** | AUDIT-final §四 | ✅ probe-results 8 处节头 ⚖️ 注记（§45 电源 2.5±0.1 / §104 §117 §126 E 时代 VRAM 墙作废 / §133 hc_read 列错位 + kv_resolve 1.2% 8K 窗 / §266 14.1% 流式 400K 窗 / §305 oracle 140.6 folklore 禁引 / §279 kbench era）+ AGENTS.md 铁律零同步；probe-results §492 |
| 1-e | ~~AGENTS.md 铁律负二叙事更新~~ **DONE 2026-12-31 23:25** | s4 F7 | ✅ 铁律负二按 §237（现 L13288–13318）重写：容器一直完好；真因 = BRILLIANCE_DEVICE=host 残留 + cmd 引号转义；blk.40=0 是 rad-info 截断误读；真实损伤 = §234 自截断 9 字节（§236 已补）；三条教训 + HF sha256 保留，新增 ④⑤ 诊断纪律；probe-results §492 |
| 1-f | ~~§458 对 §454 的覆盖要在 §453–§456 各节头部加「c6 正向已被 §458 干净 build 证伪」前向注记~~ **DONE 2026-12-31 23:05** | 第 0 层 log-pool 抓到（本条即新增） | ✅ 已落：§453/§454 头部 + §457 闭环句 + §490 补记；顺手把粘在 §453 末行的 §454 标题换行拆开（§455/§456 本无独立节，注记写在 §454 内） |

## 第 2 批 · 起服务复测（prod 让位窗口）

| # | 项 | 证据与疑点 | 最小协议 | 成本 |
|---|---|---|---|---|
| 2-a | ~~tree9 400K 同 nonce 双发可重复性~~ **DONE 2026-12-31 23:44 → 判负（不可重复）** | s7 F1 坐实：tree9@1.5 400K 同 prompt 连发 4 次 → **4/4 不同全文 hash**（A979BE9D5E0DDAE9 / 74814A3BC3FA9B33 / 9B344D3A04BE31EF / 68D711350C897C1A，长度 189/182/186/187）；对照 chain7 同协议 **4/4 同 hash 31B54B3722A73083**（acc 22.0% 每发相同）→ 400K sparse tree verify 特有非确定，非 prefix-cache 通病。§414/§417 的 tree9@400K 数字作废。probe-results §493 |
| 2-b | ~~**c6 chain clean-build 复测**~~ | **证伪 CLOSED-BY-§458（第 0 层 2026-12-31）**：§458 早已用 bc5e03d9 干净 build 复测完（12-30 08:50，4 轮×2 臂交替，预登记判据）——c6 206.1 vs c0 230.7 = 0.893×、轮胜 0/4 ⇒ 判负。`RADIANCE_QWEN4_TREE_CHAIN` 方向关闭，不再排期 | — | — |
| 2-c | ~~**launch-floor 门后复测（⛔C11 前置门）**~~ **DONE 2027-01-01 01:50 → 门后真 GEMM 仍 ~5 µs；1.30 µs 仅 4B fill** | s4 F1 已判：gate_probe.cpp 29 i8v 形状 M=1/4/8 gated 中位 **5.42/6.68/8.63 µs**（ungated 6.78/8.06/10.51）；门后 4B fill 1.31–1.35 (M=4/8) 复现 §287a（须 sweep 64MiB + LOCAL¦HOST_WAIT 事件，否则 fill 5.5）。**C11 奖金池 2.1→0.5 ms 不成立**（fill floor ≠ GEMM floor，预算仍 ~2 ms）。probe-results §497 | — | 已 DONE |
| 2-d | ~~**`--thinking-temperature`**~~ **DONE 2026-12-31 23:58 → 判负（速度线零收益）** | s6 F-01：引擎原生 sampler.cpp:966/1036，从未 A/B。请求级旋钮（oai.cpp:639/849）不重启 prod：臂 A temp 0.6；臂 B 0.6 + thinking_temperature 1.5；两轮镜像×5 发（exp2d-thinking-temp.ps1）。**8K：175.9→175.5 tok/s（0.998×，acc 69.0→64.8%）；400K：157.3→139.8 tok/s（0.889×，R1 0.889/R2 0.910，acc 65.4→56.3%）；400K gen128 几乎全在 thinking（rsn_tok=128, content 空）**。机制验活：temp=0 贪心 rsn_hash D01D73C5 唯一；temp=0+think1.5 两发 2C764206/C5006B52 不同。结论 = 质量向旋钮（SmallTide GPQA +3.53% 未本地验），启用要付 400K −11%；不启用，生产未动。probe-results §494 |
| 2-e | ~~KV 码域 i8/i6r/i4r 成对扫~~ | **CLOSED-BY-CONSTRAINT（用户决定 2026-12-31）**：需多档 KV 重编码 + 多轮起服务，硬件/磁盘负担不起，明确不复活。Glant i8 +4–5pp（§280 L15853）仅作档案线索，禁止再排期 | — | — |
| 2-f | ~~**logits own-head 第二遍**~~ **DONE 2027-01-01 02:50 → INCONCLUSIVE（1.019× / 1.002×）** | ✅ 已落：`RADIANCE_DF2_OWN_HEAD=1`（分支 `exp/df2-own-head-20270101` = 55cd5689，3 文件 +34/−6：own plain i8 头 + `quant_act_i8g` 每 128 列 scale 路径；默认 off 不变）。400K 镜像 A/B（2f-ab.ps1）：r1 OFF **261.6** → ON **266.5**（1.019×，ms/step 15.78→15.49）；r2 ON **266.7** / OFF **266.2**（1.002×，15.48/15.51）。10/10 发 acc 65.6% / draft_n 154 / acc_n 101 两臂逐发相同。签名：ON stderr ENVIRONMENT 列 `RADIANCE_DF2_OWN_HEAD`；静态权重 **2.89 vs 2.41 GiB（+0.48 GiB）**、weights 42378 vs 42376、elastic 18.09 vs 18.57 GiB（kv 2.36 GiB / 409600 两臂相同）。wins=0/2、min 1.002 → 未到预登记 3% 线，**不采纳**（prod 8099 PID 57952 走默认路径）。probe-results §498 | ✅ DONE | 半天 |
| 2-g | ~~§374 df2 head-rows 生效性复测~~ **DONE（§499）：原判无效 — 该特性只在 ktq 插件，生产 arch 插件无实现；移植被 logits_gemm_i8 layout（权重平面须恰 [n_vocab,K]）+ weight_alias 须 whole 基权重挡住 → 未进 A/B、不采纳** | s6 F-35：两臂统计逐字相同 = §346 no-op 签名 | 已做（生效性探针 + arch 移植） | 半天 |

## 第 3 批 · 改代码（收益预期最高的放最前）

| # | 项 | 证据与疑点 | 最小协议 | 成本 |
|---|---|---|---|---|
| 3-a | ~~**lawless 准入长度门（全审计最贵悬案）**~~ **DONE 2027-01-01 00:40 → SURVIVES（1.700×/1.676×，157 → 267 tok/s）** | s8 F1（lead 亲验 L24367–24433）：§459 law4 @400K +3.2/+5.5%、acc 36.4→47.1%，2/2 轮全赢，从未被实测否掉；§460 L24408 一句未测 desk 断言判死；§461 测的是生成中 latch（失败机制反而支持准入期门）。**实测**：`RADIANCE_QWEN4_LAW4_ADMIT=1`（5 文件 +103/−17；准入时记 prompt 长 `admitted_prompt(seq)`，`law4_admit_cap(seq)` 逐行 cap 4，阈值 262144）→ 400K OFF 157.0/157.2 vs ON **266.9/263.4 tok/s**（比值 **1.700/1.676**），acc 22.0→65.6%，tok/step 2.56→4.13，ms/step 16.31/16.29→15.47/15.67；短档 32K 194.5/194.3、60K 205.7/206.2 签名逐发相同（门不泄露）。脚本 `3a-ab.ps1` / 日志 `3a-ab.log`；probe-results §496。 | ✅ 已落 | 半天 |
| 3-b | ~~**§183 prefix-cache KV 精确性单臂复测**~~ **DONE 2027-01-01 10:55 → PASS（现役 build）：det-check 8K/800 与 33K/64，fixed 3/3 hash 782BD37FD282D7C7 / C7E63EC7C37E381C，cache 命中（4096 / 30720）后逐位复现冷跑；nonce 3/3 同 hash** | s3 #1：原判 n=1~2 低于漂移；merge 后 `dot = !MAP && nrows <= kDotRows` 已核实行为中性（libr3d/r3dh_moe_gemm_iqr.hip:400、libhalo/halo_moe_iqr.hip:383）——非回归，但 correctness 问题本身仍 open。**实测（prod 8099 PID 63580，未重启）：`det-check.ps1` 双臂 fixed+nonce；8K r2/r3 prompt_n=3995/cache_n=4096，33K r2/r3 prompt_n=2295/cache_n=30720 → 全部同 hash；官方门 782BD37FD282D7C7 复现**。局限：只比贪心输出哈希；老门对 !MAP 不敏感 → 因果必要性未独立证明。probe-results §502 | 已 DONE |
| 3-c | ~~**trellis「格式地板」翻案探针**~~ **DONE 2027-01-01 07:45 → 判负（M=1 最高 338 GB/s < 450 门）** | s6 F-31：§388 地板说 vs §385/386（发射率 12%、820.3 GB/s @M=8/pd=2 > Crimson 470–575）直接矛盾。实测：`RAD_MOE_WK` 强制 wide_k=false（KW=1 RTB=4 长 walk）25.25µs/310.6 GB/s **慢 8.1%**（base 23.35µs/336.2）；K 分裂/块形扫 (KW,RTB)=(4,1) 23.2µs/338.1、(2,1) 23.6/332.7、(8,1) 25.9/303.4、(1,1) 25.2/311.4、(4,2) 24.7/317.6、(1,4) 25.6/306.9 → 无一 ≥450，生产规则已最快（±1%）。§388 地板说维持，翻案路关闭（N-A）。分支 exp/iqr-widek-20270101 a093a60a 留档不 merge。probe-results §500 | ✅ 已 DONE（判负，不动引擎） | 1 天 |
| 3-d | **§129 每块装更少 key** | s2 F11：26% 分支值，纯不等式关账，0 实测 | kParWMax=20 编一次 + 每块 409 候选纸面案 + qsa_select kbench ids 一致性 | 1 天 |
| 3-e | ~~**DFlash2 时代重算投机五参数 + 词表裁剪**~~ **DONE 2027-01-01 10:50 → hm4 REJECT（0.856/0.846）；ngram8 / hmax7 INCONCLUSIVE；词表裁剪 N-A** | s2 F12/F19/F21：旧账全在 MTP coupled 时代。实测（`3e-ab.ps1`，prod yaml 副本·8097，exp29 400K pinned tail-1200 gen128×5，两轮镜像）：**hm4**（draft-hybrid-match 8→4）**REJECT 0.856/0.846**（draft_n 154→181、acc 65.6→53.0%）；**ngram8**（spec-ngram-max 4→8）**INCONCLUSIVE 1.041/1.006**（r1 272.7 / r2 263.3 vs base 262.0/261.6）；**hmax7**（draft-hybrid-max 0→7）**INCONCLUSIVE 1.001/1.008**，签名 154/101 与 base 逐发相同 = no-op。词表裁剪：DFlash2 头另颗（n_vocab 131072×2048）、需 vocab_map+抽行+反查三处、无本代数据 → N-A 未做。probe-results §501 |
| 3-f | ~~**双峰一等现象全驻留复跑**~~ **DONE 2027-01-01 00:02 → 非缺陷·结案（三态 a）** | s2 F3：§93 协议；跨进程逐位相同前科 §108 L5007 = 正确性问题，独立于速度线 | ✅ 现生产 8099（PID 54932，chain7，全驻留，未重启）`exp3f-bimodal.ps1`：completions 口径，语料尾切片 399,672 tok，warm 后 10 发均 prompt_n=2360 / cache_n=397312，temperature=0 logprobs=1 max_tokens=2 → **10/10 输出 token [2539,3566] + token_logprobs 逐位相同**（1/10 distinct）→ 三态 (a)「流式时代前提已随 §260 消失」→ **非缺陷·结案**；sel 表导出（F6）/ cached 嫌疑（F5）不再需要。probe-results §495 | 1 h |

## 候补池（成本极低，随批附送）

§315 阶梯 v2 decode 档（s5 O1）；i8 WMMA NT=2/M=7（前置 profile §393 L22799：M=1 882 vs M=7 318 GB/s，s6 F-10）；
~~row-four 867 GB/s 独立复核~~ **DONE 2027-01-01 11:00 → 不复现（§503）**：独立探针 read_patterns2（24MiB/576MiB 两档、5 rep×5 样本、模式乱序）coalesced 1057/935 > row-four 810/889 → 「row-four > coalesced」撤回（row-four > one-lane-row 仍成立 +33%/+28%）；§320 M=4 行占比实测补账；`--adaptive-vram-mib` 启用（s5 O14）；
~~hc_read 强制多 block + 错开 gemm~~ **DONE 2027-01-01 11:05 → F15 收口（§503）**：① normdec 拆成 stats(grid rows×K)+norm 两 kernel（K=1/2/4/8）逐位同结果但更慢 ~11–12 µs vs base 8.4–9.2 µs（判负）；② 离线把 gemm_nt_q 放第二 stream：hc 9.76→15.51 µs（+59% 干涉），但引擎 decode 只有一条主 stream（qwen4 lane1 只用于 prefill 流水）→ 无引擎级可测干预（N/A）。
~~GPU_MAX_HW_QUEUES=1（§506 零代码候选）~~ **DONE 2027-01-01 12:48 → INCONCLUSIVE（§507）：400K 两轮 0.992/1.005（0/2 胜），未过 3% 门 → 不采纳，prod 未设**

## 八种系统性失效模式（一句话版，全文 AUDIT-final §一）

1 前提过期不复检（流式→全驻留 / MTP→DF2 / 门前后 / E2 前后四道断层）；2 窗口身份读错（§177–203 判级底座 = prefill dump）；
3 估算碰 3% 线 / n=1~2 判负；4 静默 no-op 签名未识别；5 判定文字不随机制更正接管；6 自封穷尽；
7 90+ 条 OPEN 无人认领；8 同值多版并存无调和。

## 台账索引

| 段 | 范围 | 文件 |
|---|---|---|
| s1 | §1–§89 | docs/audit-2026-12/audit-seg-1.md |
| s2 | §90–§167 | …/audit-seg-2.md |
| s3 | §168–§222 | …/audit-seg-3.md |
| s4 | §223–§287b | …/audit-seg-4.md |
| s5 | §288–§332 | …/audit-seg-5.md |
| s6 | §333–§400 | …/audit-seg-6.md |
| s7 | §401–§442 | …/audit-seg-7.md |
| s8 | §443–§488 | …/audit-seg-8.md |
