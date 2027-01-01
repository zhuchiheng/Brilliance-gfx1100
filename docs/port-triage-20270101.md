# caldera → radiance 移植候选 triage（2027-01-01，进行中）

目标：9 项候选逐个用**最小系统试验**定去留，不跑 400K E2E；通过者才落地，落地后才做 400K E2E 确认。
来源：memory `mem_20270101_cc1376407cc5` / caldera-port-scan workflow；`E:\video\caldera-port.md`（11 万+，勿整读）。

| # | 候选 | 预期 | 最小试验 | 状态 |
|---|---|---|---|---|
| 1 | capture-safe window（host-gated rows + in-graph flag wait，PLE gather 移出 pass） | 3.8–4.3 ms/窗 的结构性来源 | 看 radiance 现有 graph-replay 分段（§263 嵌 `embed_lookup_q` 捕获被切）；短档可测 | 待 |
| 2 | GDN async commit | 0.3–1.2 ms/窗 | dual_stream 就是对 GDN commit 流的 A/B → 8K 短档 A/B | 待 |
| 3 | startup warm（首请求一次性冷成本） | 首请求 TTFT | 1 次 8K/64K 请求 | **通过 triage：8K 首请求 −1.14 s；64K 只 −0.17 s** |
| 4 | PLE FP8 → IQ4_NL（改为 caldera 的路） | RAM 19.07→10.73 GiB | 容量纯算术 + 质量 | 待 |
| 5 | decode PLE prefetch during draft（rowprefetch 延长到 draft 段） | ? | prefetch 探针 | 待 |
| 6 | expert profile（Q2/Q3 混装省 VRAM） | 4–7 GiB → 0 tok/s | 容量纯算术 | 待 |
| 7 | solo window 路径（无 segment/padding，单请求专用） | 0.4–0.8 ms/窗 | host profile（scheduler/batch/sampler 占总 1/6） | 待 |
| 8 | DraftCumAdapt（每 token 接受率自适应 depth） | ? | 8K 语料生成环 A/B | 待 |
| 9 | suffix drafter 增强（dflash2） | ? | 同 #8 | 待 |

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
