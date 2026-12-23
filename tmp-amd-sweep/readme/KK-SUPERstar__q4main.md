# Qwen4-35B-A3B · 海光 DCU 推理优化（q4main）

面向海光 DCU 的 BF16 TP2 推理研发工程，覆盖 vLLM/FlagOS 生产调用链、HIP 算子、运行时控制、图捕获、数值验证、性能建模与部署验收。不是模型权重仓库，也不是通用开箱即用推理镜像。

## 项目目标与边界

- 主目标：gfx936 双卡、单请求生成 ≥100 tok/s（2026-12-20 实测 111.472 tok/s，见下节）；挑战 200 tok/s（目标而非承诺）。
- BF16 权重、FP32 GDN 状态；TP2 两卡协同同一个请求，不把单卡/双卡吞吐相乘；不将草稿 token 计入有效输出。
- gfx906/gfx928/gfx936 的源码与编译产物按架构区分，不能把某一架构的验证结论直接迁移到另一架构。
- 任务状态以 [唯一研发台账](docs/MASTER_TASK_LEDGER.md) 为准；[历史阶段实测](docs/TP2_DECODE_20261213.md) 与仿真预测分开。早期报告不是当前性能上限。未复核的外部结果不计作本仓实测。

## 实测结果（2026-12-20，gfx936 ×2）

环境：2×HCU gfx936（各 65520 MiB）、128 核、BF16、TP2、MTP 投机解码 K=2、8192 上下文、单并发、权重 105.84 GiB（33 个 safetensors）。
口径：`n=256`、`ignore_eos`、固定 seed、单并发热态、四轮取中位、只计 decode 阶段（不含 TTFT）；每个候选须 `reference_exact=true` 且 `repeat_exact=true` 才计入基线，插桩轮只用于归因。

| 基线 | decode tok/s | TPOT ms | 说明 |
|---|---:|---:|---|
| Greedy（final1） | **111.472** | **8.971** | 四轮 120.507 / 111.472 / 105.408 / 127.296，逐 token 与冻结基线一致 |
| Greedy（final2 复测） | 110.860 | 9.020 | 与 final1 同配置，波动 ±1% |
| Sampling（T=0.7 / top_p=0.8 / top_k=20） | median **110.668** | 9.040 | 8 条中英混合 prompt，8/8 破 100 |
| Sampling 高熵（T=1.0 / top_p=0.95） | median 107.474 | — | 3/8 低于 100（87.89–93.66），如实记录 |
| 发布包实跑（pkg20261220） | 110.153 | 9.078 | 四轮 117.685 / 110.153 / 104.610 / 124.295 |

单步 31.9 → **19.1 ms**，per-token p50 6.36 ms / p95 19.0 ms，平均 2.1 token/步（MTP K=2）。

### 优化路径（每级为同口径 A/B，不是累加）

| 阶段 | decode tok/s | 主导改动 |
|---|---:|---|
| 整链跑通 | 19.5 | 512-token 早期口径 |
| 原生算子接线 | 35.2 | 无 MTP |
| MTP-1 | 48.1 | 草稿接受率 81.1% |
| 图捕获 + 分块调度 | 53–54 | — |
| runC | 60.96 | 采样参数按需上传、块数 dirty 上传、QSA 原地元数据 |
| runD | 64.86 | H2D 内容缓存 |
| runI | 67.13 | NUMA 绑核（attn_build 17.2→9.55 ms，rank 偏斜 3.77→2.08 ms） |
| hostfast1 | 99.04 | prepare_inputs / VocabParallelEmbedding 快路径 |
| nocopy1 | 107.75 | flag_gems `copy_/to_copy` 黑名单 → 原生元素拷贝 |
| gemp1 | 109.93 | GDN `core_attn_out` zeros→empty，消 30 个 per-layer fill |
| hcfg1 | 111.32 | lm_head 直调 Triton（563→419 µs）+ draft GEMV split-K |

### NUMA 绑核与 TP rank 偏斜（runI：64.86 → 67.13 tok/s）

TP2 下两个 rank 每步都要在 all-gather 处对齐，实际步长由慢的那个 rank 决定。把 host/GPU 时间线分开看，看到的是"互相掩盖"：TP0 host 侧准备慢，TP1 的 device 就在空等，只看整步耗时会误判成两边均衡。根因是进程默认核集横跨两个 NUMA node（128 核分两组，HCU0 属 node0、HCU1 属 node1），host 侧输入准备与 `pin_memory` 拷贝大量跨 node 访问。

| 项 | 绑核前 | 绑核后 |
|---|---:|---:|
| attn_build（TP0） | 17.20 ms | **9.55 ms** |
| attn_build（TP1） | 13.43 ms | **7.47 ms** |
| 两 rank 单步偏斜 | 3.77 ms | **2.08 ms** |
| decode tok/s | 64.86 | **67.13**（+3.5%，同口径 A/B） |

做法（`tools/cluster_shim/q4_runtime_numa.py`，已内化为 runtime 能力、默认开）：

- 在 `WorkerProc.__init__`（GPU context / 权重加载 / KV cache 分配之前）按 `local_rank` 读该卡 PCI 设备的 `numa_node`，再从节点实际 CPU 列表与当前 cgroup cpuset 取交集，不硬编码核号；
- 每个 rank 只绑本卡所属 node 的核，并对该 node 做内存策略绑定（membind），使两 rank 对称、不再抢同一批核，host 侧拷贝不再跨 node 往返；
- 与 vLLM 自带 `--numa-bind` 兼容：若进程已被 numactl 绑好，只做 `compat-verify` 校验并记录，绝不二次绑定或叠加；
- 纯系统调优，不改变数值计算顺序，因此不可能影响 token 一致性；`Q4_RUNTIME_NUMA=0` 可一键关闭做干净 A/B，`DRYRUN=1` 只打印计划不落实；
- 等价性已核：能力内化进 runtime 后与手写 numactl 启动的 runK 对照，同 seed 逐 token 一致、重复一致。

证据：`evidence/20261220/README.md`（模块表与收益）、`tools/cluster_shim/q4_runtime_numa.py`、`evidence/20261220/results/` 对应 ledger 轮次。

### 关键单点与已否决项

- lm_head（N=124160, K=2048, M≤3）直调 Triton，tile `BM16/BN32/BK256/warps4/stages1`：**563 → 419 µs**，与 flag_gems linear 逐位 `neq=0`。
- MoE grouped GEMM tile 空间穷举（`BM16/BN64/BK128/GM1/W4/ST3` = 849.6 µs）已是最优，其余配置持平或更慢，diffmax=0。
- MTP 深度：K=3 为 103.197 tok/s（每步 ~23.8 ms）、K=1 为 75.495，均劣于 K=2 的 111.472。
- 否决并回退：追加点算子黑名单（107.112，无收益）、`NCCL_PROTO=LL/ALGO=Ring`（110.699，无收益）、QSA 短上下文直通（`reference_exact=false`）、HC HIP 候选（`reference_exact=false` 且 47 tps）、自写 Triton argmax（166 µs vs torch.max 65 µs）。

证据：`evidence/20261220/results/*.json`（53 份压测）、`evidence/20261220/logs/server.log`、模块源码 `tools/cluster_shim/`、说明 `evidence/20261220/README.md`。

## 文档入口

| 主题 | 文档 |
|---|---|
| 接手顺序、规则 | [交接总入口](docs/HANDOVER_MASTER.md)、[AGENTS](AGENTS.md) |
| 研发状态 | [唯一台账](docs/MASTER_TASK_LEDGER.md)、[需求追踪](docs/REQ_TRACE_MATRIX.md) |
| 技术方案 | [架构优化方案](docs/ARCH_OPT_PLAN_v2.md)、[内核映射](docs/KERNEL_MAPPING.md)、[调度研究](docs/DISPATCH_ARCH_RESEARCH.md) |
| 运行环境 | [ABI 冻结](docs/ABI_FREEZE.md)、[硬件矩阵](docs/HARDWARE_MATRIX.md) |
| 正确性与验收 | [BF16 验收](docs/BF16_ACCEPTANCE.md)、[证据边界](docs/EVIDENCE_BOUNDARY.md)、[验收说明](docs/ACCEPTANCE.md) |
| 真机部署 | [真机 Runbook](docs/REAL_MACHINE_RUNBOOK.md)、[打包说明](packaging/README.md)、[发布清单](packaging/MANIFEST.md) |
| 运行时 | [Runtime Controller](docs/RUNTIME_CONTROLLER.md) |

## 目录

- ops/：HIP/C++ 算子与不同架构的实现和记录。
- production_overlay/：生产框架接入覆盖层；runtime/：运行时控制及测试。
- tools/：环境激活、编译、预检、控制和性能验证。
- acceptance/、tests/：数学、CPU、离线及真机验收。
- packaging/、release/：发布脚本、清单和产物指纹；外部依赖按发布说明准备。
- docs/：设计、台账、历史实测和证据。

## 开发与复现

先读 AGENTS.md 和交接文档，核对当前 commit、DTK、Python/vLLM/FlagOS、驱动和目标架构。CPU-only 环境按交接说明激活：

```bash
source tools/activate_q4env.sh
source tools/activate_q4math.sh
```

真实服务启动入口为 tools/serve_tp2_decode.sh，发布入口为 packaging/scripts/start.sh。仅在获得硬件使用授权、核对权重/库指纹与环境后执行，详见 Runbook；不能假定仓库自带全部权重、依赖或二进制。

## 验收口径

记录模型、精度、架构、卡数、commit、并发、上下文、采样/MTP 配置、TTFT、TPOT、有效生成速度、错误与输出一致性。区分 CPU 通过、离线编译、仿真和硬件实测；不得用 Greedy 专项吞吐代表 Sampling，也不得以单个性能点替代完整回归。

