# 方案：给 Brilliance 的 Windows 后端接回 KV staging 流水（xp shim）

日期 2026-12-11 · 前置诊断见 README-gfx1100.md「prefill 根因」与记忆
mem_20261211_c00228ca01e5 · 目标仓库 D:\software\_brilliance_probe · main（本分支即权威）

## 0. 一句话

Windows hipnative 后端把 `xp_supported/xp_stream_create/ride*/xp_list/xp_behind/
event_dma/alloc_uncached` 全部置空（win/device/hipnative.cpp:3022-3034），导致
`rad_xp_supported()==0`（core/device/dispatch.cpp:1181）→ KV prefill staging 退化为
计算流上的串行拷贝（core/kvstream/stage.h:59 的设计退路）→ 250K 请求 157.2 GiB 搬运
只吃实测链路（3.85 GB/s）的 48%，TTFT 88.5s 而不是重叠极限的 ~46-50s。
本方案用 HIP 原生流+事件实现这套契约（不需要 KFD），把重叠还回来。

**定位**：这个分支我们自己就是上游。修好、验过、进 main、写进我们的 README，就算交付
完成——不需要任何外部仓库点头。向 Codeberg 上游 / Brilliance #5 提交是**可选的回贡**，
放在验收之后、按我们意愿，绝不是里程碑或门槛。判据永远是「本机 250K TTFT 有没有从
88.5 掉到 ≤55」，不是「PR 有没有被 merge」。

## 1. 问题盘点（本轮调研后可解决/可推进的全部事项）

| # | 问题 | 解法 | 状态 |
|---|---|---|---|
| P0 | KV staging 与计算串行（本文档主体） | xp shim | 方案就绪 |
| P0b | 移植缺 xp 流水（本分支自有的缺陷，非上游强加） | xp shim，修在本分支 main | 方案就绪 |
| P1 | 移植消费者耦合：`rad_xp_supported` 同时被 4 处消费 | 消费者审计（见 §3），必要时 shim 先只对 KV 路径放行 | P0 前置，半天 |
| P2 | 驱动 park 吃内存 | Adrenalin 26.11.2 已下载验证，等用户点 UAC | 挂起（今晚） |
| P3 | park 空窗期 | RadianceKeepAlive 计划任务 | 已完成 |
| P4 | 长文工作流方法论（分块/探针写法/48% 曲线） | 两版 README + skill 已固化 | 已完成 |
| 不做 | staging 字节数本身（O(n²)→O(n) 的 lazy-resolve） | 需要动 prefill 注意力读路径，工程性质完全不同 | 记录为二期研究 |
| 不做 | ring 加大（131072） | 已实测否决（VRAM/收益双杀） | 已关闭 |
| 不做 | SDMA 开关 | 已实测中性（根因在 xp，PAL 层轮不到） | 已关闭 |

## 2. 设计：Linux 契约 → Windows 原语的映射

消费端事实（stage.cpp:406-549）：每层 store 前 `kvstage_wait`（等在途 list），
每层 attention 后 `kvstage_next`（发下一层的 list）；pipe 槽只有一个（depth=1 硬编码）；
list 的完成 = 计算流等 `pipe.done` 事件。以下逐函数给替身：

| 契约（device.h:169-204） | Linux 实现 | Windows shim | 语义核对 |
|---|---|---|---|
| `xp_stream_create(out)` | user-mode SDMA queue | `hipStreamCreate(非阻塞)` | copy engine 在 PAL_DISABLE_SDMA=0 时承载大 memcpy，不占 CU ✓ |
| `ride(s, &tok)` | 搭在下一次 dispatch 上的 signal | `hipEventRecord(计算流)`→tok=event | 「signal 覆盖之前全部工作」✓ HIP 镜像 CUDA 语义 |
| `ride_wait(s, tok)` | barrier packet | `hipStreamWaitEvent(拷贝流, ev)` | 快照式：等待方捕获调用时刻状态 ✓ |
| `ride_release(tok, after, packets)` | signal 池回收 | 立即归还 event 池 | 快照语义使「复用不会骗过已挂的等待」成立 ✓；`after/packets` 参数忽略（仅 Linux 需要） |
| `xp_list(stream, mark, ranges, done_word, flags)` | DMA 描述符链 | mark→先 `hipStreamWaitEvent(拷贝流, mark事件)`；ranges→逐段 `hipMemcpyAsync`；完成→`hipMemsetD8Async(word,0,1,拷贝流)` | `RAD_XP_NO_YIELD`：Windows 无 link-hold（link_hold=nullptr），天然满足 ✓ |
| `xp_behind()` | 队列深度计数 | 提交 +1、`hipStreamAddCallback` 完成 -1 的原子计数 | 消费端只用它判断「别覆盖在途 list」（stage.cpp:481 注释）→ 计数正确即可 ✓ |
| `event_dma(ev, s, &word)` + arm | 完成字 + patch dispatch | 双轨：保留 `hipEventRecord(拷贝流)` 作为真实同步点；`rad_event_wait(计算流, ev)`=`hipStreamWaitEvent` | 「caller waits for the previous copy before arming the next」的防串扰条款由快照语义自动满足 ✓；word 仅作占位 |
| `alloc_uncached/free_uncached` | WC 设备内存 | `hipMalloc/hipFree` 直替 | dGPU 显存无 host 别名缓存问题；uncached 是给 iGPU/主机的（本 shim 场景 host 不触碰） ✓ |
| `rad_event_wait(s, ev)`（事件本体） | barrier | `hipStreamWaitEvent` | 同上 |

**结构性红利（已核实）**：win 后端 `tape_*` 全空 → `Ctx::recording()` 恒假 →
stage.h 里「recorded pass 重放 arm/submit」「RAD_E_STATE」两类最阴险的风险不存在；
device.h:141-146 的 Windows 批量提交怪癖（lone launch 可滞 200ms）→ shim 在每次
`xp_list` 尾部按 `rad_dev_submit(拷贝流)` 同款逻辑强制提交。

## 3. 爆炸半径审计（✅ 2026-12-11 已完成，结论如下）

`rad_xp_supported()` 一翻正，四个消费者同时改变行为——逐条读码结果：

1. **core/kvstream/stage.cpp:315** —— 目标本体，期望收益 ✓
2. **core/place/mover.cpp:642** —— expert DMA mover。生产配置 `expert prefetch 0 B`
   （权重全驻显存），路径休眠。风险仅存于 `--weights-disk-tier` 场景 → 回归表里
   保留一条带盘读权重的 smoke 即可。
3. **core/engine_kv.cpp:418** —— `shared` 参数=「把 mover 的 transfer stream 借给
   TierExec」还是「TierExec 自开流」。**已核实对本模型无害**：tierexec.cpp:40 明确
   「A streamed group's host mirror is its tier」→ Qwen4 的 paged 组全部流式、全部
   `continue`，TierExec 无组可管，这条翻正在本配置下是死代码 ✓（对其他非流式 paged
   模型的用户仍有影响，门控保留）。
4. **core/engine_bringup.cpp:3151** —— expert_tiered placement 门，我们
   placement=all_vram 不触发 ✓

结论：**本配置下翻正 xp 表的实际行为变化只有 KV stage 一处**，其余三处或休眠或死代码。
门控（M2）从「必需的安全措施」降级为「防御性 + 干净 A/B」，但保留——A/B 需要它。

## 3b. Linux 契约 → Windows shim 的一个语义简化决定（随 M0 结论新增）

`rad_xp_supported` 保持查表逻辑不动，shim 直接实现被 null 的 9 个函数本体；
`BRILLIANCE_KVPIPE` 门控加在 stage.cpp 的 `dma_stage()`（一行：环境未开时仍走
serial_stage），而不是伪造表项缺失——这样 Linux 语义（表=能力）不被破坏，将来别人
拿我们的 win/ 目录合上游也不用解释一张「半真半假」的能力表。

## 4. 实施步骤与工作量

```
M0  消费者审计（§3 逐条读码，定 v1 门控形态）          0.5 天
M1  hipnative.cpp 内实现 shim（约 +250~350 行，
    新增 win/device/winxp.cpp 亦可；CMake 同目录顺编）  0.5-1 天
M2  功能门 BRILLIANCE_KVPIPE（默认 off → A/B → 默认 on）0.2 天
M3  正确性：temp=0 golden prompts × NIAH 27 格 回归，
    要求与 baseline 逐 token 一致（t3654 纪律）          0.3 天
M4  性能验收（§5）+ 文档更新：README 修「60% 主机侧
    = xp 缺失」根因段，本分支直接发布                    0.3 天
M5  （可选）外溢：把补丁+数据发 Codeberg 上游 / Brilliance
    #5——我们是自己的上游，外溢只是分享，不是验收门槛    0.2 天
                                                合计 ≈ 2 天净工时
```

## 5. 验收指标（全部有现成 harness）

| 指标 | 现状 | 目标 | 工具 |
|---|---:|---:|---|
| 250K TTFT | 88.5-92.0 s | **≤ 55 s**（重叠极限 46-50 + 同步税） | bench-400k.ps1（三档中位） |
| 链路利用 | 1.84 GB/s (48%) | ≥ 2.9 GB/s (75%) | stage trace ÷ TTFT |
| trace 新行 | 无 | 出现 `handed over layer L … behind N` | RADIANCE_KV_STAGE_TRACE=1 |
| 输出一致性 | — | 与 baseline 逐 token 一致（temp=0，≥3 组 prompt + NIAH 27 格） | niah-test3.ps1 |
| decode @256K | 170.9 | 不回退（±3%） | bench-400k.ps1 |
| 显存增量 | — | **0**（shim 不新增常驻区） | /v1/models |
| 400K 档 | 181.5 s | ≤ ~110 s（同比例） | bench-400k.ps1 |
| 内存纪律 | — | 全程 Available≥6 GB 守卫、背靠背、热身 | 既有协议 |

失败判据（任一触发则回退门控、保留分支调查）：token 不一致 / TTFT 不降反升
（SDMA 车道冲突实锤，参照 t3581 的 13.3→0.77 教训，改双车道方案重试）/ 任何
stuck/hang 复现（Windows pin 超限会 hang 而非报错，MEMORY-MANAGEMENT.md:27）。

## 6. 风险登记

| 风险 | 等级 | 缓解 |
|---|---|---|
| ride 回收与 HIP event 生命周期（池化复用踩快照边界） | 中 | 大池（≥256）+ 每 token 唯一记录；压测 122 chunk×10 层=1220 次/pass |
| PAL_DISABLE_SDMA=1 是移植默认（RDNA4 race 规避）——shim 生效需要 SDMA 车道，gfx1100 是否有同款 race | 中 | shim 内自带 `BRILLIANCE_SDMA=1` 等效语义并单独 A/B；t3758 的 B2 补丁（PinRing SDMA 车道）在 RDNA3 加载路径已验证无碍，可引为先例 |
| 消费者耦合（§3 第 2/3 条） | 中 | M2 的独立门控先行，KV-only 放行 |
| 收益假设（48%→75%）不成立 | 低 | 最坏情形=多一次干净的证伪实验；本机不受影响（门控回退），仍可作为知识回贡上游 |
| （无此项）外部验收风险 | — | 我们就是上游，无 PR-merge 依赖；回贡 Codeberg 是锦上添花 |

## 10. 深度 2 手术（开工 2026-12-11 21:25）

**目标**：在 `kv-resident 32768 + gpu-headroom-mib 256` 经费下（371 MiB ≥ 200 MiB），
把 stage 从单区/单在途升级为 **双区两槽流水**，让每层的拷贝提前一整层启动——
预期 250K 50.3→~44s、400K 92.9→~58s，并消除你观察到的「Compute 0 塌腰」尾部。

**手术台纪律（不可妥协）**：
1. **独立分支**，不碰 main；main 始终是今晚的已验证全栈（250K 50.1/50.3s）
2. **独立门控** `BRILLIANCE_KVDEPTH2`，关 = 走现有单槽路径逐字节不变
3. **先证正确再谈速度**：三组 32K golden（temp=0）+ NIAH 27 格必须全绿
4. 排序契约以 `core/kvstream/stage.h` 五条「What breaks it」为准逐条核对，
   尤其**第一条前提「L 的拷贝先落地，L 的 store 才能写」**和
   **「不能在全部 attention 发射前拿 ride」**——双区各持一套 event/ride，
   严禁两槽共用同一个 completion word 或同一条 ride
5. 任何指标不达标或 golden 分歧 → 回退门控、保留分支取证，不带病合入
6. **单实例铁律**（2026-12-11 用户警告后固化）：一切起服必须走 `engine1.ps1`——检测到 >1 个 radiance 直接拒绝；`-Env` 注入实验开关；非生产 config 走换入换出。双引擎 = 显存 OOM/719-hang + 27.8GB RAM 击穿 + 42.7GB 容器的双份 SSD 读与页缓存踩踏，一个都不能发生

**先做的静态核对**（本步只读，为设计定型）：双区下 `b.depth==1 ? 0 : layer*stride`
这条别名公式的既有语义（bind.cpp:29）、stage_blocks 的分配路径、
以及 kvstage_wait 里 `inflight != layer` 时的 drain 分支——它们共同决定
第二区的实现形态是「复用 depth 字段」还是「新增独立槽」。

## 7. 二期展望（本方案不做，但证据链已备好）

把 staging 字节数从 157 GiB 打到 ~GiB 级的「读点名」方案（Strata `kv_stream.hpp`
的 residency map + resolve-missing + CLOCK，825 MiB/请求的量级证明可行）——需要动
prefill 注意力的块表语义，是另一个数量级的工程。一期 shim 落地后，链路利用率到
75%，二期若再做，收益上限才是把 43.8s 的 wire 时间本身砍掉一个数量级。顺序不能反。

## 8. 探针三连（2026-12-11 20:40，配置级，两否决一图纸）

**P-A `max-num-batched-tokens: 4096`**（chunk 减半→平方迭代减半）：i4r 省的钱不够——
`cache 762.00 MiB leaves experts 14.96 GiB, short of 15.59`，**差 0.63 GiB OOM**，比
i8 时代（0.45）更糟：arena 随 chunk 的增长与 KV dtype 无关，省出的镜像被 arena 吃回。

**P-B `prefill-span: 2`**：语义核实（geometry.cpp:228-244）——span 让一个 step 扛 N 个
checkpoint 间隔，但 step 预算仍被 max-num-batched-tokens 封顶；max_tok=2048=interval 时
引擎自己 WARN「does nothing」。提 span 必须先提 max_tok → 死回 P-A。**伪杠杆。**

**P-C 全窗 ring**（体积消灭正门：ring≥ctx → `no mirror, no resolve and no stage`）：
i4r 下 kv-resident 409600 → `cache 2.57 GiB leaves experts 14.31, short 1.28 GiB` OOM；
carve.cpp:114 的 `depth = streamed ? 1 : 0` 是二元开关，半程 ring 不触发 no-stage。
**配置级体积消灭在 24 GB 卡上彻底关闭。**

**P-D 深度 2 图纸**（carve/bringup/bind/stage 四源对读）：
- 费用：+1 stage 区 = 102400 块 × (22.34/11) KiB ≈ **200 MiB**（i4r@400K）
- 经费（carve 报错文案自带的菜单）：ring 65536→32768（≈115 MiB，实测 −3% decode）
  + headroom 512→256（256 MiB）= **371 ≥ 200 ✓ 可付**
- 改动清单：bringup.cpp:133 stage_blocks×2；bind.cpp:29 别名偏移→双区路由；
  stage.cpp StagePipe 单槽→2 槽环（每槽独立 event+mark+pass_id）；kvstage_wait 双候查；
  stage.h 五条「What breaks it」逐条重验——排序契约是唯一雷区，golden 逐字节是唯一定罪工具
- 预期：250K 50.1→~44s（−12%）、400K 92→~58s（−37%）、塌腰曲线尾部抬平
- 工时 4-6h + 全量回归 2h；**安排清醒时段，不连夜动刀**

## 9. 修订后的路线图

```
[done] shim 一期 + i6r/i4r 阶梯           250K 87.4 → 50.1s
[next] 明早：新驱动 verify + 全栈定版复测
[main] 深度 2（P-D 图纸 + 经费 + 探测器三件套齐备）
[big ] 二期 residency-map（唯一杀 200-400K 尾巴的方案，周级，深度2落地后再评估）
[dead] SDMA(竞态) / batched4096(OOM 0.63) / span(伪杠杆) / 全窗ring(OOM 1.28)
```
