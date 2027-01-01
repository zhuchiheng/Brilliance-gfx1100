# caldera → radiance 移植候选 triage（2027-01-01，完结）

目标：9 项候选逐个用**最小系统试验**定去留，不跑 400K E2E；通过者才落地，落地后才做 400K E2E 确认。
来源：memory `mem_20270101_cc1376407cc5` / caldera-port-scan workflow；`E:\video\caldera-port.md`（11 万+，勿整读）。

| # | 候选 | 预期 | 最小试验 | 状态 |
|---|---|---|---|---|
| 1 | capture-safe window（host-gated rows + in-graph flag wait，PLE gather 移出 pass） | 3.8–4.3 ms/窗 的结构性来源 | 看 radiance 现有 graph-replay 分段（§263 嵌 `embed_lookup_q` 捕获被切）；短档可测 | **不过 triage（§286 上界 4.2 µs/pass）** |
| 2 | GDN async commit | 0.2–0.5 ms/窗（候选） | dual_stream 就是对 GDN commit 流的 A/B → 8K 短档 A/B | **不过 triage（上界 ~7.1% 的 GDN 路径，anchor 已生产）** |
| 3 | startup warm（首请求一次性冷成本） | 首请求 TTFT | 1 次 8K/64K 请求 | **通过 triage：8K 首请求 −1.14 s；64K 只 −0.17 s** |
| 4 | PLE FP8 → IQ4_NL（改为 caldera 的路） | RAM 19.07→10.73 GiB | 容量纯算术 + 质量 | **triage 不过：稳态 ≤0.4%，一次性 ~0.24 s** |
| 5 | decode PLE prefetch during draft（rowprefetch 延长到 draft 段） | ~0.05–0.2 ms/步 | prefetch 探针 | **不过 triage（上界 = embed 0.152 ms = 0.4% share）** |
| 6 | expert profile（Q2/Q3 混装省 VRAM） | 4–7 GiB → 0 tok/s | 容量纯算术 | **不适用：专家 100% 驻留，无冷尾；只买 VRAM** |
| 7 | solo window 路径（无 segment/padding，单请求专用） | 0.4–0.8 ms/窗 | host profile（scheduler/batch/sampler 占总 1/6） | **不过 triage（「4.3 ms host 侧」无证据：host-site op 只 embed 0.4%）** |
| 8 | DraftCumAdapt（每 token 接受率自适应 depth） | ? | 8K 语料生成环 A/B | **不移植：radiance 已有 `--draft-min-accept` + `draft-depth adaptive`** |
| 9 | suffix drafter 增强（dflash2） | ? | 同 #8 | **落地 knob：min-match 8（+0.5–1%）；代码移植不做（索引要重写）；400K E2E 确认 suffix 正常** |

## T3 startup warm — 通过 triage（8K）

协议：stop-radiance-qwen4.bat → 计划任务 `radiance-startup-warm-trial` 跑 start bat 8099 → /health resident → POST /v1/completions
（prompt = token id 数组，max_tokens **1**，temperature 0，ignore_eos，reasoning_effort none）。每臂后恢复 prod。
脚本：`E:\rt1\ladder\startup-warm\exp-startup-warm.ps1`（8K 臂）、`exp-startup-warm-long.ps1`（64K 臂）；
日志：`exp.log` / `exp-long.log` / `results.jsonl` / `stderr-armA.log` / `stderr-armB.log` / `stderr-armC.log` / `stderr-armD.log`。

**Arm A（首次 = 8K，tokens-8192 8353 ids）**

| 请求 | prompt_ms | ttft_ms | 备注 |
|---|---:|---:|---|
| A1 8K first | 2367.9 | 2369.7 | 冷 |
| A2 8K fresh（ids[0]=42） | 1179.2 | 1181.0 | |
| A3 8K fresh（ids[0]=43） | 1201.2 | | |
| A4 tiny after | 41.1 | | |

**Arm B（首次 = tiny [1000,2000,3000]）**

| 请求 | prompt_ms | 备注 |
|---|---:|---|
| B1 tiny first | 184.3 | 一次性冷成本 ≈162 ms |
| B2 tiny fresh | 22.5 | |
| B3 8K after tiny | 1231.2 | 只比 warm 8K（≈1190）多 41 ms |
| B4 8K fresh | 1180.5 | |
| B5 tiny | 22.6 | |

**判读**：8K 首请求比 warm 多 **1.18 s（2.0×）**；一次 tiny 合成请求（冷态 184 ms）后 8K 只剩 +41 ms ⇒
启动时（ready 之前）发一次 tiny 合成请求即可吸收 ~1.14 s 首请求冷成本。
冷成本与 prompt 内容无关（tiny 也付 162 ms）；8K 下与长度无关。

**未解**：19:13 那次 restart 后首个请求是 84851 tok、ttft 37.80 s（2245 tok/s），warm 6500 tok/s ⇒ 长 prompt 冷惩罚 ~23 s，
与 8K 的 1.18 s 不成比例。exp-startup-warm-long.ps1（Arm C: 64K first → 64K fresh → tiny；Arm D: tiny first → 64K → 64K fresh）
用来量 64K 冷惩罚是否也被 tiny 吸收。

**Arm C（首次 = 64K，tokens-65536 = 66617 ids）**：C1_64k_first **10132.9**；C2_64k_fresh2 9662.5；C3_tiny_after 31.3。
**Arm D（首次 = tiny）**：D1_tiny_first 182.1；D2_64k_aftertiny 9972.5；D3_64k_fresh2 9677.1。

| 口径 | warm | 冷首次 | 冷惩罚 | tiny 后 | tiny 吸收 |
|---|---:|---:|---:|---:|---:|
| 8K 8353 tok | ≈1190 | 2367.9 | +1178 ms（2.0×） | 1231.2 | ~1140 ms（几乎全部） |
| 64K 66617 tok | 9662.5–9677.1 | 10132.9 | +470 ms（4.9%） | 9972.5 | ~175 ms（只 ~37%） |

**判读**：冷成本 = 一次性固定 ~160 ms（tiny 也付）+ 随 prompt 长度增长的成分（64K 时 ~300 ms 仍在 tiny 之后）。
所以「启动时 tiny 合成请求」对 8K 首请求有效（2.37→1.23 s），对 64K 只收回 ~0.17 s（10.13→9.97 s）。
tier：**通过 triage 但收益小**，值得做的是「8K 级冷启动首请求」场景（如刚刚 restart 后的第一次对话）；长 prompt 一次 ~10 s，0.2–0.5 s 是 2–5%。
19:13 那次 84851 tok / ttft 37.8 s 的异常（比 warm 慢 23 s）在 64K 复测里没有重现（只 +0.47 s）；原因未定，记 anomaly，不计入判读。

## T4 PLE FP8 → IQ4_NL — triage 不过（收益 ≤0.4%，一次性 0.24 s，成本高）

**现行**：radiance 的 ngram 表挂在 `ngram-placement: disk=E:/software/models/df2/ngram`
（`ngram-0e18b02c54388a48.bin`，日志 "2 mapped weight(s), 19.07 GiB logical"），
`ngram-warm: false`（core/config.cpp:976 注释：warm 需表的 size 再 +6 GiB available）。

**尺寸**：19.07 GiB / 160,003,584 行 = **128 B/行** = FP8（1 B/dim × 128 dims）。
caldera 的 IQ4_NL 表 10.73 GiB → **72 B/行** = 4×（16 B 4-bit + 2 B fp16 scale per 32）= 128 dims 精确吻合。省 **8.34 GiB**。

**收益侧（全是旧账，§269/§394）**：400K 真画像 decode 窗内 `embed_lookup_q` 0.152 ms/step = **0.4% share**；
整条 PLE 路（embed_lookup_q + ple_gate + ple_conv + ngram_ids）0.292 ms/step = 1.8%。
IQ4_NL 最多省这 0.4% 的 ~44% ⇒ **≤0.4% / 步（<0.07 ms）**，低于 3% 门。
一次性：冷表前 21 calls 12,377 µs/call → 暖 1,222 µs/call（§372/§394），冷热差 ~235 ms。

**唯一够得着的新收益**：省下的 8.34 GiB 让 `ngram-warm: true` 终于过门槛
（现 19.07+6=25.07 > 13.89 available；换 IQ4_NL 后 10.73+6=16.73 < ~22.2）——
但那也只是再省这 ~0.24 s 一次性冷读，且只需冷启动场景。

**成本**：新的表量化/重打包 + 新的 gather kernel 路（4-bit + per-block fp16 scale）+ 质量要验。
**判决：不过 triage**（稳态 ≤0.4%，一次性 0.24 s）——维持 §269 的「不值得动那张 160M 行的表」。
仅在「要把 ngram 表塞进 VRAM / 想开 ngram-warm」时才值得回头做。

## T6 expert profile（Q2/Q3 混装省 VRAM）— 不适用

radiance 现行：`experts live in VRAM 16.9 GiB (100%)`（caldera 口径）/ radiance `static vram 18.40 GiB`、
`holding 22.24 GiB of 23.98` 一张卡；**10,240 个专家全驻留，没有「冷尾」可量化**。
caldera 的 expert profile = 按录制热度把冷尾专家降到 1.5–4.0 bpw（STQ pack），换 4–7 GiB VRAM、速度 ≈0。
我们 VRAM 也不紧：KV 全驻留 2.36 GiB，embedding 已挪 RAM，无第二消费者。
**判决：不适用**（0 冷尾；只买 VRAM，而当前不缺 VRAM）。
## T8 初步取证 — radiance 已有等价机制（部分）

- radiance `--draft-min-accept X`（core/config.cpp:1429-1440；默认 **0 = off**，生产 yaml 未设）：
  「a block drafter stops drafting for a sequence whose smoothed tokens per verify step (1 + accepted drafts)
  falls below X, and resumes above X + 0.4」——**就是接受率的 per-sequence 准入/退出门**（指标
  `draft_acc_gated_steps_total` / `draft_spec_off_sequences`）。caldera 的 DraftCumAdapt 多出来的只是
  「按 obs/exp 接受比把阈值在 kLo 0.25 ↔ base 0.35 间 ramp，decay 0.97」这一层。
- radiance 生产已开 `draft-depth: adaptive` + `draft-depth-max` + `draft-window: fixed` +
  `draft-suffix: on`（yaml: num-speculative-tokens 7, draft-verify token）；`--draft-depth adaptive`
  用概率律 stop（--draft-depth-stop 0.85），`law4` 只是 400K 的按 prompt 长度固定 cap（engine_draft.cpp:1794-1800），
  另有 DraftDepthOnline（PAVA+Cholesky）在线标定。
- 待做的最小 A/B：8K 短档 `--draft-min-accept X` off vs on（X 取 tokens/verify 的 ~1.2 倍），看 tok/s；
  若 radiance 自己的准入已覆盖 caldera DraftCumAdapt 的大头，则 #8 **不移植**（否则只补 ramp 小件）。

## T9 取证 — radiance suffix 现状

- 生产配置 `draft-suffix: on`（core/config.cpp:1524）：host-built step，最后 6 token 复现（path score ≥ 0.30）
  时 verify 至多 7 行序列自身历史；head 每轮 draft 7 步；verify window 7。日志启动行："draft suffix: on"。
- caldera suffix 增强 = dual tables(trigram→WAYS=8 + 8-gram 长表) + aux 视图(去行号 / JSON-escape) +
  propose_series/propose_fields + lookup_rows 仅 greedy。radiance 只有单 NgramIndex 链。
- 待做：从 radiance 8K 档（conv/code/struct/prose 同 fixture）看 suffix 命中/接受占多少 tok/s；再定要不要移植。
## T8 判决 — 不移植（radiance 已有等价 + 更强机制）

- radiance 自己的两个自适应已经覆盖 caldera DraftCumAdapt 的用途：`--draft-min-accept X`
  （per-sequence 平滑 tokens/verify 的准入/退出，指标 `draft_acc_gated_steps_total`、`draft_spec_off_sequences`）
  与 `--draft-depth adaptive`（概率律 stop，生产已开）+ DraftDepthOnline 在线标定。
  caldera 版额外只多一层「阈值按 obs/exp 接受比在 0.25↔0.35 ramp、decay 0.97」。
- 生产 yaml 目前未设 `draft-min-accept`（默认 0=off）。若想试接受率准入，直接用 radiance 的开关即可，
  不需要移植 caldera 代码。**T8 判不移植。**

## T9 实测 — suffix 现贡献 25.3% 的接受 draft（初筛通过）

2027-01-01 20:57 在运行中的 8099（law4 on / draft-depth adaptive / draft-suffix on / num-spec 7）上跑
`radiance_aligned.py fixtures 1`（conv 38→1118 tok stop、struct 98→7230 stop、prose 19→1200 length），
/metrics 清零后增量（engine_steps_decode 2332）：

| 计数 | 值 | 占比 |
|---|---:|---:|
| draft_tokens / accepted | 9465 / 7217 | acc 76.2% |
| suffix_steps / decode steps | 542 / 2332 | 23.2% 的步带 suffix 链 |
| suffix_rows / accepted | 2456 / 1828 | 74.4% 的 suffix 行被接受 |
| **suffix accepted / 全部 accepted** | 1828 / 7217 | **25.3%** |
| draft_hybrid_lookup / head / unahead | 128 / 519 / 375 | — |

位置接受率：pos0 75.8%, pos1 93.3%, pos2 97.2%, pos3 97.6%, pos4 99.3%, pos5 96.1%, pos6 95.6%
（到达数 2332→1246→1024→924→863→819→780）。

⇒ suffix 是实打实的 1/4 接受量（conv 这类代码/重复文本尤其）。radiance 目前只有单 NgramIndex 链；
caldera 的双表（trigram→WAYS=8 + 8-gram 长表）+ aux 视图 + series/fields 提议还有空间。
**初筛通过（机制价值已被量化证实），下一步做增强的最小移植试验。**
本次 3 条 fixture 的实测 tok/s：conv 172.7、struct 371.3、prose 146.3。
## T1 capture-safe window — 不过 triage（按 §286 旧测，上界 ~4.2 µs/pass）

候选的前提是「radiance 逐包 barrier-serial，整窗 capture 能收 3.8–4.3 ms/窗」，引 §263：
`BRILLIANCE_GRAPH_REPLAY=1` 时 capture 在 host-site op `embed_lookup_q` 上没关掉
（"W graph probe: capture left ACTIVE after op 'embed_lookup_q' (handle 36), state now 0"），
随后 HIP 不支持 capturing 流上的 hipStreamSynchronize → 引擎停机；「要救需要先修 capture_flush()」。

**旧测上界**：§286 量过 graph replay vs 45 dispatch = **4.2 µs**（≈0.09 µs/dispatch）。
§263 现状：全驻留后 decode 每步只有 1 个 host-site op，802.6 次提交/步 → 就算 capture 完美，
省下的提交侧只有 µs 级，不是 3.8–4.3 ms 的结构性来源。caldera 的 4.3 ms 不是「少提交」而是
整个窗结构不同（in-graph flag wait / 四层重叠），不是把 radiance 的 graph replay 修好就能拿到。
**不过 triage**：要修 capture 收尾 bug 是代码工作，但按旧测上界收益在 µs 级。
（不排除「四层重叠」本身是那 4.3 ms 的来源——但那要重新设计窗，不是本项目 triage 的最小改动。）

## T2 GDN async commit — 不过 triage（上界 ~1.3–3.2%，anchor 已生产）

- 400K decode profile（§266）：GDN decode 家族 gdn_conv_recur **7.1%** = ~1.1 ms/step；
  候选自报 0.2–0.5 ms/step（1.3–3.2%）——正好在 3% 门边，且那是 caldera 的数。
- §394(1)：radiance 的 GDN state_form 由 arch 按 max_spec>0 声明为 **anchor 已生产**
  （每序列 1 slot + 接受前缀 replay；r3dh_gdn_recurrent_update.hip:325-330）→ 「commit」的写回量已被压到 1 slot。
- 其余 GDN 步已经在 lane0/lane1 有 prefetch_beside 等重叠（§382 判过 gdn 族）。
- 要拿到 0.2–0.5 ms 需独立 stream 的 claim-block finisher 跨窗；radiance 无 claim-block 机制，
  移植是大改。**按上界不过 triage**（不做）。

## T5 decode PLE prefetch — 不过 triage（上界 0.4% share）

- §269/§394（400K profile，68 dump）：唯一 host-site op `embed_lookup_q` 0.152 ms/step = **0.4% share**；
  整条 PLE 路（embed_lookup_q+ple_gate+ple_conv+ngram_ids）0.292 ms/step = 1.8%。
- prefetch 能把 embed_lookup_q（0.152 ms）藏进 draft GPU-busy 区间 → 上界 0.152/15.71 = **0.97%/步**，
  < 3% 门。§269 亦已判：`rowprefetch` 只对 >1024 页长 gather 做 read-ahead，decode 1+7 行 gather inline。
- caldera 的 0.05–0.2 ms/步 是一家之言，我们的上界不足 3%。**不过 triage。**

## T7 solo window 路径 — 不过 triage（「4.3 ms host 侧」无证据）

- 候选说 radiance max-num-seqs:1 却走完整 scheduler+batch，占 4.3 ms host 侧。
- 但 §394：profile-ops 全表 `site=host` 的 op **只有一个** embed_lookup_q（0.4%），其余 1304 row 全 dev。
  radiance 的 ahead 发出（`engine_steps_ahead_total` 1143 / 2332 步）也说明 host 不在关键路径上。
- 8K aligned 的差：caldera conv 11.24 ms/窗（acc 62–65%, 2.15 tok/窗）vs radiance 14.3–15.5 ms/窗
  （acc 70.7%, 2.47 tok/窗）——radiance 每步发更多 token，比较要按 tok：radiance 5.79 ms/tok vs
  caldera 5.23 ms/tok（差 10%，不是 4.3 ms/窗外加）。「4.3 ms host 侧」是把窗差全归 host，缺证据。
- **不过 triage**：没有可测的 host 侧 4.3 ms 可省。
## T3 落地 — 生产 start bat 内置 tiny warm（2027-01-01 21:04 实测）

改动：`E:\software\radiance-qwen4\start-radiance-qwen4.bat` 在 `:ready` 的 Ready 横幅之前插入
「Startup warm」块：`curl.exe --silent --output NUL --max-time 180 --request POST
http://127.0.0.1:%PORT%/v1/completions`，body 同试验的 tiny 请求（prompt [1000,2000,3000]、max_tokens 1、
temperature 0、ignore_eos、reasoning_effort none）；失败只 echo [warn] 不退出。CRLF 保持（491 行）。
备份：`E:\software\radiance-qwen4\archive-20261231\start-radiance-qwen4.bat.pre-warm`。
未改引擎代码；仓库副本（deploy/windows-launchers）早于生产 bat，未动。

复验：`restart-prod-law4admit.ps1` → ready（新 PID 23032）→ 等 6 s → POST tokens-8192（8353 ids，
max_tokens 1）→ **prompt_ms 1245.25、ttft_ms 1246.93、total_ms 1246.93、predicted_n 1、wall 1273 ms**。
对照 T3 arm A 冷首请求 prompt_ms 2367.9 → **−1123 ms（−47%）**，与 arm B 的 1231.2 一致。
（restart 脚本末尾 stderr read failed 是日志被占用，无害。）
日志：`E:\rt1\ladder\startup-warm\restart-warm-test.out.txt`。
## T9 试验 — suffix 旋钮扫描（2027-01-01 21:12–21:25 实测）

triage 结论（cf0347ec）：suffix 占 7217 个 accepted draft 的 25.3%（1828）；542 个 suffix step 平均 4.53 行、收 3.37 行。

只扫 yaml 旋钮（同一 fixtures 1：conv/struct/prose 各 1 次，seed 20270101 固定；每次改 knob 后重启生产）：

| 臂 | 设置 | conv | struct | prose | suffix_steps | suffix_rows | suffix_acc |
|---|---|---|---|---|---|---|---|
| A | 默认 min-match 6 / min-score 0.3 | 196.5 | 376.9 | 166.0 | 542 | 2456 | 1828 |
| A2 | 默认复测 | 198.3 | 378.0 | 167.4 | 542 | 2456 | 1828 |
| B | min-match 4 | 180.1 | 361.5 | 160.5 | 580 | 2609 | 1842 |
| C | min-score 0.15 | 195.5 | 370.5 | 168.0 | 626 | 3013 | 1810 |
| F | min-match 7 | 198.6 | 377.8 | 167.8 | 513 | 2340 | 1689 |
| D | min-match 8 | 199.0–200.6 | 380.1–380.5 | 168.2–168.3 | 473 | 2114 | 1478 |
| E | min-match 9 | 199.1 | 375.2 | 166.2 | 371 | 1578 | 822 |

读数：只有 min-match 8 在两次独立重启里稳定比默认高约 0.5–1%（测量噪声 ±1%）；其余臂不优或更差（4 最差）。
D 的 suffix accepted 少（1478 vs 1828）、但 draft_accepted 总量持平（7228 vs 7217）、decode 步数少（2321 vs 2332）
→ tok/step 3.114 vs 3.095，差在噪声边缘。

决定：生产 yaml 留 `draft-suffix-min-match: 8`（纯 knob、可回退；备份 archive-20261231\qwen4-unc.dflash2.yaml.pre-t9）；
min-score 回默认 0.3。**未做代码移植**：caldera 的 suffix_drafter.cpp 599 行（每 trigram 存 WAYS=8 个最近位置 +
LONG_ORDER=8 第二张表 + line-stripped / JSON-escaped aux views + series/fields 提议）与 radiance 的 SuffixIndex
（频率打分链 D_j<min_score 截断、NgramIndex 每 key 只存 1 个位置 uint32）数据结构不同，要重写 ngram 索引才行 →
留作未做候选。日志/脚本：`E:\rt1\ladder\t9-sweep\`；生产 PID 24492，health ok。

### T9 — 400K E2E 确认（2027-01-01 21:43–21:56）

tokens2-399000 / 65536 / 16384 / 8192 等 ladder prompt 以唯一 post（19 tokens）结尾，尾 8-gram 在历史里 0 命中
→ 400K 一次 greedy 64 的 /metrics 里 `suffix_steps_total=0`（不是容量 bug，是 prompt 尾部不重复；tailcheck.py）。
去掉 post 得 `tokens2-399000-nopost.txt`（405415 ids，尾 8-gram 147 命中，最近 405382）→ suffix 立即工作：

| 400K prompt 去 post | tok/s | pred_ms | draft_n | acc | steps | suffix steps/rows/acc |
|---|---|---|---|---|---|---|
| min-match 8（首次，cache_n 2048） | 149.73 | 420.76 | 96 | 45 | 21 | 4 / 28 / 18 |
| min-match 6，nonce v1（fresh） | 153.19 | 411.26 | 110 | 45 | 23 | 6 / 42 / 32 |
| min-match 6，nonce v2（fresh） | 145.15 | 434.03 | 108 | 45 | 24 | 4 / 28 / 13 |
| min-match 8，nonce v1（fresh） | 158.24 | 398.13 | 110 | 45 | 23 | 6 / 42 / 32 |
| min-match 8，nonce v2（fresh） | 158.42 | 397.68 | 104 | 40 | 23 | 4 / 28 / 10 |

fresh 前缀 = 换 4 个 nonce（cache_n 0，prompt 405415，prompt_ms 66.93–67.01 s → prefill 6050–6058 tok/s）。
min-match 6 均值 149.17 tok/s，8 均值 158.33（+6%，n=2）；v1 两次的 draft/suffix 计数完全相同（110/45/23，6/42/32），
差在逐 step 时间（17.98 vs 17.30 ms/step，噪声级）。
结论：T9 的 min-match 8 在 400K 真实重复文本上 suffix 正常工作（不只是 8K–64K），两次 fresh 里 8 都更快；
生产保持 `draft-suffix-min-match: 8`，已重启恢复（PID 26056，health ok，21:53）。
脚本/日志：`E:\rt1\ladder\t9-sweep\e2e400k-mm6-v1.json` … `e2e400k-mm8-v2.json`；`E:\rt1\ladder\t9-400k-run.py`；
`mk400k-variants.py`、`tailcheck.py`。


## 最终 400K E2E 确认（T3 + T9 落地后，2027-01-01 21:36 / 21:43–21:56）

生产 8099（start bat 已含 T3 startup warm 与 `draft-suffix-min-match: 8`），`tokens2-399000.txt` = 405434 ids，
`max_tokens 64, temperature 0, ignore_eos, reasoning_effort none`：
**prompt_ms 66547.7（6092 tok/s prefill）、ttft 66590.5、predicted 106.68 tok/s（590.5 ms）、
draft_n 120 / accepted 35（29.2%）/ draft_steps 30 → 19.7 ms/step、wall 67.3 s**；
/metrics delta：suffix_steps 0（该 prompt 尾 8-gram 0 命中，见上）、engine_steps_decode 30、draft_tokens 120 / accepted 35。
T3 warm 的 E2E 口径：restart 后 8K 首请求 prompt_ms 1245（冷 2368）→ 已确认；400K 大 prompt 本身 ~66 s，
全部 prefill（warm 的 8K/64K 证据按上面 T3 的 A/B）；本次 400K 请求只作落地后 smoke，不与未落地基线 A/B。
去掉 post 的 400K 重复尾 prompt 上 suffix 4–6 steps / 28–42 rows / 10–32 accepted 已实测（见上「T9 — 400K E2E 确认」）。
