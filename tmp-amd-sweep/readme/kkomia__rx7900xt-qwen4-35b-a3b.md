# Qwen4-35B-A3B on RX 7900 XT (20 GB)

RX 7900 XT 20 GB（gfx1100 / RDNA3 wave32）· Ryzen 7 9800X3D · 48 GB DDR5 · Windows
Qwen4-35B-A3B（IQ3_XXS 系量化）· 单槽 · 524,288 token 上下文 · int8 KV

## 配置

[`config/strata-batch-gsq.example.json`](config/strata-batch-gsq.example.json)

| 项 | 值 |
|---|---|
| 引擎 | 自编译 [AlligatorDan/Strata-7900XTX](https://github.com/AlligatorDan/Strata-7900XTX) `b9369a90`（wave32）+ 官方 0.1.76 运行库 |
| 服务层 | Strata `terminal` 的 `serve.server` |
| 并发 | 1 |
| KV | int8，锁页 5.16 GiB |
| 上下文 | 524288 |
| prefill | 12288 |
| 投机 | `--spec 4` + MTP |
| hipBLASLt 表 | [PR #9769](https://github.com/Niko1221/Strata/pull/9769) 的 Qwen4 30 行表；快照在 `config/tuning/` |
| 环境开关 | 56 个（decode / verify / MTP / 内存 / hipBLASLt / FUSION-001 草稿词表 / FUSION-008 设备端hit规划），列表在配置文件的 `env` |
| 视觉 | CPU 读取器 |

**2026-12-15 FUSION-001 已晋升**：`env.STRATA_MTP_DRAFT_VOCAB` 指向独立融合项目的通用草稿词表
（106,299 ids，覆盖全部 CJK/Latin；冻结在 `strata-fusion/assets/qwen4-draft-vocab-general.bin`）。
与全草稿头同卡同模型交叉 A/B：四块新 prompt 配对 decode **+5.27%**（bootstrap95% CI +4.67–5.89%），
短任务 +4.36%，8K/32K 长上下文 +9.58%，无 non-finite/错误；晋升后重启加载106299-token草稿头，
`_verify_service.py` exit0，decode190.5/194.3 tok/s、草稿243/336与243/347、视觉四色正确。
下方标准指标表是晋升前基线的原始测量（不重写历史）；项目证据见
[FUSION-PROJECT-2026-12-15.md](docs/FUSION-PROJECT-2026-12-15.md)。

**2026-12-15 FUSION-008 已晋升**：`env.STRATA_VERIFY_DEVICE_HITS=1`。顺着 FUSION-002a
捕获图发现，现役高命中率缓存虽约99%命中，partial-residency 路径仍每层发射空 PCIe
expert kernel并等待；Strata 已有的设备端 hit 规划开关令 `pcie_frac=0`、miss全走CPU，
去掉空发射和 plan/PCIe flag waits。A为FUSION-001后现役配置，D只加此env；四块新
prompt、顺序AD/DA/DA/AD、每臂40请求：D **4/4块胜**，块等权均值 **+3.94%**（20k
bootstrap95% CI **+2.24–5.40%**）；短任务+2.84%、8K+12.92%、32K+5.78%，长任务样本少
波动大；草稿接受率A61.32%→D60.16%，80请求全成功、无 non-finite。配置 SHA-256
`1ef0f1bb…6e14052`→`c2ac1bb0…edbc466`；重启后 `loaded:true`、`_verify_service.py`
exit0、decode189.6 tok/s、视觉四色正确。边界：收益依赖高缓存命中率，冷缓存/大量miss
未证；不是新量化，不宣称每prompt或长上下文纯kernel收益。证据见
[FUSION-PROJECT-2026-12-15.md](docs/FUSION-PROJECT-2026-12-15.md) 与融合项目
`strata-fusion/docs/FUSION-008-DEVICE-HITS.md`。

**同日后续评估**：22.84K实际token上下文的profile显示10个QSA层attention合计仅
0.41ms / 14.93ms窗口（2.7%），split-K已存在，缺的小T WMMA版本即使全免费也只约
+2.8%上限，故FUSION-003暂缓；逐项试 `FUSE_WAIT/FUSE_HITS/QFUSE_HC` 在10-prompt块
无稳定收益（−0.44%～−7.69%），未写配置（FUSION-009）。现役配置/源码未因这两项改动。

## 最新标准服务读数（2026-12-15，FUSION-001+008 后）

单槽、并发 1、SSE 流式，每档 1 次预热 + 5 次计分，每次请求唯一 prompt。
`scripts/bench-metrics.py` 对现役生产端点的单轮刷新，原始结果
[`results/bench-metrics-after-fusion008.json`](results/bench-metrics-after-fusion008.json)。

| 目标 ISL / OSL | 实际 prompt均值 | TTFT p50 | TTFT p90 | TPOT | decode 均值 | 输出吞吐 | 请求吞吐 | 引擎 prefill |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 / 256 | 395 | 241 ms | 275 ms | 5.62 ms | **178.3 tok/s** | 152.1 tok/s | 0.594 req/s | 1,679 tok/s |
| 2,048 / 256 | 1,478 | 473 ms | 485 ms | 5.91 ms | **169.6 tok/s** | 129.1 tok/s | 0.504 req/s | 3,195 tok/s |
| 8,192 / 256 | 5,790 | 1,401 ms | 1,416 ms | 5.71 ms | **176.3 tok/s** | 89.6 tok/s | 0.350 req/s | 4,227 tok/s |
| 16,384 / 256 | 11,457 | 2,637 ms | 2,666 ms | 5.86 ms | **170.6 tok/s** | 61.9 tok/s | 0.242 req/s | 4,383 tok/s |
| 2,048 / 1,024 | 1,475 | 484 ms | 502 ms | 5.42 ms | **184.8 tok/s** | 169.8 tok/s | 0.166 req/s | 2,873 tok/s |

五档 decode 均值175.9 tok/s（逐档178.3/169.6/176.3/170.6/184.8）。这是晋升后的单轮绝对
读数，不是同一时刻的配对对照：与换表后、FUSION前的历史快照（180/168/161/165/180，均值170.8）
不是严格可比，不能把那约3%全归因于融合；FUSION-001/008各自的效果以专门的四块独立进程
A/B为准。无报错、输出token数完整；末档输出1024 token，其余256。历史换表表、
开关初筛与更早的基线都保留在 [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) 6.2。

### 社区定位：算快，但不是绝对第一

**结论：在“RX 7900 XT 20 GB + Windows 原生 + 开源通用引擎 + 可用 OpenAI 服务”这一组条件下，
我们的部署属于公开社区的第一梯队；decode 很快，prefill 也有竞争力，但既不是每项都最快，
也不是不可超越。**

| 对象（公开自报/实测） | 配置、条件 | decode | prefill / 说明 |
|---|---|---:|---|
| **我们（2026-12-15）** | RX 7900 XT 20GB、Win11、自编译 Strata wave32、GSQ混合IQ3、int8 KV、MTP spec4、524K配置 | 标准SSE五档 **169.6–184.8**；独立10-prompt A/B平均 **183.6**；单次验证189.6 | 标准读数TTFT 0.24–2.64s，引擎prefill约1.7–4.4K；配对调优表热测4K/16K/64K为3.7/4.8/5.3K。64K针检索正确；约222K曾成功也另一次503，**>64K不能称稳定** |
| [Strata PR #9476](https://github.com/Niko1221/Strata/pull/9476)（同卡20GB、Linux） | UD-IQ4_XS、ROCm10.2、lookup16、PR实验开关；4次启动均值 | short **176.3**，edit **332.5** | 短答与我们同一档；编辑型输出靠prompt-lookup远快。该PR未合并/开关默认关，未做我们的同prompt复核 |
| [Theblackcat98/rdna3-qwen4-opt](https://github.com/Theblackcat98/rdna3-qwen4-opt)（同卡20GB） | UD-IQ4_XS、**Q4_0 KV**、自研专用Vulkan/HIP引擎，作者自报 | 调优Vulkan MTP2 code136–142/prose96–109；Wave2 HIP code约**181–194**、prose约136–178 @64K–256K | Wave2 HIP `pp512`仅1,203–1,369 tok/s，明显低于我们的prefill；用较小KV/专用实现换decode，非同等质量/通用性 |
| [Strata PR #7830](https://github.com/Niko1221/Strata/pull/7830)（RX 7900 XTX 24GB） | 早期Qwen4 bring-up+几何修复、UD-IQ3_XXS、Linux | short **162.7**（143.4–189.3） | prefill 2.57/3.13/3.20K @4K/16K/32K；我们20GB卡当前读数并不落后 |
| [Strata PR #9463](https://github.com/Niko1221/Strata/pull/9463)（XTX 24GB） | UD-Q4_K_M、Linux、官方源附近版本、int8 KV | **116→86**（128-token） | prefill3.42–4.06K；不同量化/长输出，不应直接判引擎输赢 |
| [Strata #9405](https://github.com/Niko1221/Strata/issues/9405)（XTX 24GB、Win） | 官方 Balanced `.strata` 0.1.76 | short **134.6** | prefill仅1.9–2.3K；说明官方开箱/均衡预设不是速度极限，我们的自编译调优路线明显更快 |
| [Strata #9039](https://github.com/Niko1221/Strata/issues/9039)（XTX 24GB、Linux实验分支） | MTP spec5、私有fork多项未合并改动 | 作者报 **232→288** | 24GB更大显存+未合并实验；其基线官方主线约170，不应拿候选峰值与我们的20GB稳定部署直接排名 |
| [Hipfire beta 本机实测](docs/HIPFIRE-WINDOWS-DEPLOY-2026-12-15.md) | 同一20GB卡Win、官方MQ4、专用Rust引擎 | AR **36.8** / MTP **50.8–51.7** | gfx1100 35B路线未合并且Beta；目前无竞争力。XTX24GB作者MTP自报约143，仍低于我们短/中上下文读数 |

**怎么读这张表：**

- **不是慢车。** 我们20GB Windows的通用服务短/中上下文约170–190 tok/s，高于或处在同卡/同架构多份官方、Windows、Q4_K_M、Balanced公开报告的上沿；它不是拿3090或24GB卡数字冒充的。
- **也不是绝对第一。** 同卡实验PR在编辑型任务332 tok/s、XTX24GB实验分支232–288 tok/s、同卡专用引擎部分code decode约190+，都提醒我们仍有优化空间。那些数字的prompt、KV精度、量化、OS、合并状态不同，不能拼成一张排行榜。
- **我们的优势是组合，不是单项神话。** 20GB卡上同时做到原生Windows、int8 KV、524K容量配置、普通短答与长上下文都能用、prefill 3.7–5.3K（热测）、视觉可用的OpenAI服务，并有逐项独立A/B证据；社区很多更快的单个数字来自Linux、24GB卡、实验分支、Q4_0 KV或专门的编辑/代码workload。
- **主要短板**：>64K的稳定性尚未闭环（约222K一例成功、一例503）；纯MTP对edit-style prompt-lookup机会尚未吃透（PR #9476值得评估但未移植）；底层kernel仍有继续挖的空间。更多来源与更新旧的社区对比见 [`docs/COMMUNITY-COMPARISON.md`](docs/COMMUNITY-COMPARISON.md)。

### 历史：环境开关 A/B（同一脚本、同一口径，FUSION 前）

| ISL 目标 / OSL | decode 无开关 | decode 53 开关 | TPOT | 输出吞吐 |
|---:|---:|---:|---|---|
| 512 / 256 | 148 tok/s | 172 tok/s（+16.2%） | 6.82 → 5.85 ms | 127 → 145 tok/s |
| 2,048 / 256 | 131 tok/s | 177 tok/s（+34.6%） | 7.64 → 5.71 ms | 101 → 125 tok/s |
| 8,192 / 256 | 118 tok/s | 166 tok/s（+41.2%） | 8.52 → 6.04 ms | 64 → 77 tok/s |
| 16,384 / 256 | 117 tok/s | 161 tok/s（+38.2%） | 8.60 → 6.26 ms | 46 → 52 tok/s |
| 2,048 / 1,024 | 135 tok/s | 181 tok/s（+33.5%） | 7.40 → 5.54 ms | 125 → 164 tok/s |

prefill ±2%，TTFT ±3%。

早期 hipBLASLt 调优表 A/B（2026-12-14 上午，旧 44 行表当时的结果）：

| 调优表 | 4K prefill | 16K prefill | 64K prefill | decode |
|---|---:|---:|---:|---:|
| 默认 `gfx1100-hipblaslt-100500.txt`（32 行） | 2,294 tok/s | 3,342 tok/s | 3,532 tok/s | 152.7 tok/s |
| `gfx1100-q4lite-hipblaslt-100500.txt`（44 行，旧表） | 2,775（+20.9%） | 4,042（+20.9%） | 4,306（+21.9%） | 153.6 tok/s |
| 上游 PR #9481 `-rocm102`（73 行，未采用） | 2,502（+9.0%） | 3,363（+0.6%） | 3,536（+0.1%） | 147.0 tok/s |

三臂的确定性问答输出逐字相同，non-finite 0。

**2026-12-14 晚换成 PR #9769 的 Qwen4 30 行表**：固定 prompt、丢弃式 16K 预热、正反序两轮 A/B，
4K / 16K / 64K prefill 平均从 3451 / 4308 / 4602 提到 3741 / 4779 / 5269 tok/s
（**+8.4% / +10.9% / +14.5%**），decode 165.2 → 168.7 tok/s（噪声内）。原始结果
[`results/ab19-hipblaslt-qwen4.json`](results/ab19-hipblaslt-qwen4.json)，细节见 BENCHMARKS 6.5。

引擎版本 A/B（ab18，同一脚本，只换 exe；当时用 44 行表）：

| 引擎源码 | 4K prefill | 16K prefill | 64K prefill | decode |
|---|---:|---:|---:|---:|
| fork `af94433`（12-09，旧） | 3,450 tok/s | 4,220 tok/s | 4,470 tok/s | 160.8 tok/s |
| fork `b9369a90`（12-10，现役） | 3,467（+0.5%） | 4,370（+3.6%） | 4,664（+4.3%） | 164.6 tok/s |

两臂同配置（54 个开关）、同一份 prompt，各自独立起服务。每臂先发一次丢弃的 16K 预热：否则会话里第一个臂会慢 20–30%，看起来像引擎差异。`b9369a90` 新增 14 个开关，其中与单槽可能相关的 3 个（`STRATA_KV_PREFETCH`、`STRATA_BATCH_HIP_GROUPS`、`STRATA_LM_HIP`）实测与默认路径差 ±0.7% 内，其余只在多槽（`parallel>1`）生效，因此都没有进配置。

## 其他实测

| 项 | 值 |
|---|---|
| 固定 prompt 调优表 A/B（4K / 16K / 64K，预热后） | 旧 3451 / 4308 / 4602 → 新 3741 / 4779 / 5269 tok/s |
| 标准服务 16K TTFT p50（旧表 → 新表） | 3326 → 2337 ms |
| 专家缓存（新表启动日志） | 9476–9479 槽 / 10.79–10.80 GiB |
| 64K 针检索（新表） | 两针全对；57,163 prompt，5105.7 tok/s prefill，187.7 decode |
| 250K 针检索（新表） | 未通过，见“注意” |
| non-finite logits（本轮 A/B 与验证） | 0 |

## 注意

- `--prefill 12288`：Windows HIP 上 ≥8192 的 prompt 分块曾以 `0xC0000409` 退出（[#1630](https://github.com/Niko1221/Strata/issues/1630)），本机 4K–64K 实测稳定；250K 见下条。
- 20 GB 卡上引擎自动保留 2560 MiB 显存（[#1376](https://github.com/Niko1221/Strata/issues/1376)）。
- 调优表的 solution id 与 hipBLASLt 构建绑定：换库或换卡要重新调表（`terminal/tools/hip/tune_hipblaslt.cpp`），表不匹配时引擎只校验 `100500` 这个版本号。
- **250K 级 prefill 仍是已知未解问题**：2026-12-14 晚换新表后以 222,433-token prompt 复测，约 47 s 后返回 503，引擎报 `prefill copy_i32: unspecified launch failure`。下一次小请求触发自动重启后正常（16 token 请求 13.8 s、178.2 tok/s），`_verify_service.py` 与 64K 针检索通过。此前旧表/旧版引擎也观测到 5 次里 2 次同样故障，因此不是本次新调优表引入；根因未解，不能把 250K 当作稳定能力。

## 复现

```bash
bash scripts/build-hip-configure.sh && bash scripts/build-hip.sh   # 编译引擎（默认 b9369a90 快照，可传源码目录）
python -m serve.server --engine strata --config <你的配置>.json --port 8081
python scripts/_verify_service.py
python scripts/bench-metrics.py
```

脚本里的路径与端口写死本机，并从 `strata-batch-gsq.json` 读 `api_key`。

## 目录

| 路径 | 内容 |
|---|---|
| `config/` | 最终配置示例 |
| `docs/` | [BENCHMARKS.md](docs/BENCHMARKS.md) · [DEPLOYMENT.md](docs/DEPLOYMENT.md) · [COMMUNITY-2026-12-14.md](docs/COMMUNITY-2026-12-14.md) · [HIPFIRE-COMMUNITY-2026-12-14.md](docs/HIPFIRE-COMMUNITY-2026-12-14.md) · [HIPFIRE-WINDOWS-DEPLOY-2026-12-15.md](docs/HIPFIRE-WINDOWS-DEPLOY-2026-12-15.md) · [FUSION-PROJECT-2026-12-15.md](docs/FUSION-PROJECT-2026-12-15.md) · [ADAPTATION-HANDOFF.md](docs/ADAPTATION-HANDOFF.md) · [COMMUNITY-COMPARISON.md](docs/COMMUNITY-COMPARISON.md) · [RADIANCE-KVMEM.md](docs/RADIANCE-KVMEM.md) |
| `scripts/` | 基准、验证、引擎构建脚本 |
| `results/` | 原始 JSON |

模型权重、引擎二进制、日志、含密钥的配置不入库。

## 链接

- 上游 [Niko1221/Strata](https://github.com/Niko1221/Strata) · fork [AlligatorDan/Strata-7900XTX](https://github.com/AlligatorDan/Strata-7900XTX)（`q4-turbo-gfx1100`）
- 同卡族：上游 PR #7774、#7830、#7835
