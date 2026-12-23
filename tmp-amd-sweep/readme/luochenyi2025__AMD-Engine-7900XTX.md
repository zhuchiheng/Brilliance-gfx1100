# AMD-Engine-7900XTX: Exploring the Performance Limits of the Radeon RX 7900 XTX for Local LLM Inference

I've been working on an open-source project focused on improving local LLM inference performance on the AMD Radeon RX 7900 XTX (24GB, RDNA3).

**Project:** https://github.com/luochenyi2025/AMD-Engine-7900XTX

Rather than simply changing inference parameters, this project explores optimizations across multiple layers of the stack:

- AMD GPU inference engine optimization
- Mesa / RADV Vulkan driver optimization
- GPU kernel and ISA-level analysis
- Speculative decoding and MTP optimization
- Long-context inference under a 24GB VRAM constraint
- Production deployment, monitoring and rollback procedures

The goal is to make better use of existing consumer AMD GPU hardware for local AI workloads.

## Why this project?

AMD GPU owners often face a frustrating situation: capable hardware, but a more complicated software ecosystem than NVIDIA CUDA.

I wanted to investigate how far a Radeon RX 7900 XTX could go with carefully validated software and kernel optimizations.

The work includes real hardware testing, performance attribution, regression testing and production validation.

## What I'm looking for

I'd particularly like to connect with other RX 7900 XTX owners running local LLMs.

I'm interested in:

1. Independent reproduction of the benchmark results.
2. Comparisons between ROCm and Vulkan/RADV.
3. Long-context Qwen inference experiences.
4. Kernel optimization and RDNA3-specific contributions.
5. Feedback from developers using other Radeon GPUs.

This is an engineering project, not a claim that one inference engine is universally faster than all alternatives.

If you own a 7900 XTX and work with local LLMs, I'd love to hear about your setup and results.

**GitHub:** https://github.com/luochenyi2025/AMD-Engine-7900XTX

Let's see how much more we can get out of AMD consumer GPUs.

![Benchmark overview](assets/benchmark.svg)

## Key Facts (as of 2026-12-17)

1. **Engine**: AMD-Engine (**not llama.cpp**), commit `1b1182e` (branch `fix/mtp-hnorm-fullwidth`), including the **MTP hnorm full-width RMSNorm kernel fix** (v1 rollback point: `33151a4`). Upstream repo moved/renamed to **Maggus407/Crimson** (2026-12-19); the `1b1182e` fix is not in upstream master — patch included in `server/patches/`.
2. **Mesa**: the apt package is still **26.2.4**, but the runtime `libvulkan_radeon.so` has been **manually replaced with a 26.3.2 build** (prefix build at `/opt/mesa-26.3.2`, SO-level replacement). A `.bak-26.2.4` backup is kept and rollback is one command. ⚠️ This is a system-level operation, **not** a normal apt driver upgrade.
3. **Decoding**: **MTP speculative decoding `--spec 2`** is enabled — this is **not** plain autoregressive decoding. All decode numbers below **include the speculative gain**. Draft acceptance rates: **copy 1307 tok = 78% / long 19.5K = 85% / full 262K = 83.5%**.
4. **Hardware**: RX 7900 XTX 24GB (gfx1100), CPU i7-6700K (**older CPU — a potential bottleneck**), 32GB DDR4.
5. **Model**: Qwen4-35B-A3B-UD-IQ4_XS dual-shard GGUF, **mmproj-BF16 vision tower loaded**; KV-cache **q8**.
6. **Context limits**: `n_ctx = 262144`; the engine requires `prompt_n < ctx`, so the **max usable prompt is 262143 — a 262144-token prompt returns HTTP 400 `exceed_context_size_error`**. Measured full-context load: **261632 prompt + 512 output**.
7. **Measured medians (3–5 seeds, 2026-12-17)**:

   | Scenario | prompt tokens | prefill tok/s | decode tok/s (MTP) | TTFT |
   |---|---|---|---|---|
   | copy (short) | 1307 | 5528.8 | 329.7 | 244.7 ms |
   | long (mid) | 19505 | 5356.9 | 338.5 | 3648.9 ms |
   | full context | 261632 | 4403.1 | 279.0 | 59432.2 ms |

8. **VRAM**: USED = 22738 MB / FREE = 1822 MB (**92.6%**). llama.cpp baseline: **99.7% used, only 74 MB free** — 256K context was OOM-infeasible there.
9. **Change history**:
   - **v2**: MTP hnorm kernel fix → prefill **+16.5%** (on a 6040-token workload, originally mislabeled "20K"; the previously claimed "−23% wall time" has been **retracted** — see [docs/BENCHMARKS.md](docs/BENCHMARKS.md) §4), greedy output consistency 10/10 unchanged;
   - **v3**: Mesa 26.3.2 SO replacement only, **no engine source changes** → decode **+5.3–8.1%**, ISA evidence: `global_load_b32` **−24.2%**.
10. **Boundaries**: the `PF_GEMM_AHEAD=4` experiment **regressed** decode (occupancy halved); production stays at **AHEAD=0**. The MTP weights are still the 2026-12-04 build — **updating them may bring further gains**.

## Known Limitations

- Fully validated **only on RX 7900 XTX / gfx1100**. No claim of validation on other GPUs.
- Mesa 26.3.2 is a **manual SO replacement** (system-level risk). Back up, check dependencies, and verify rollback **before** attempting it — see the risk statement in the v3.0 release notes.
- All decode numbers include **MTP speculative gain**; plain (spec=0) autoregressive numbers on this stack are **not yet published** (marked TODO in [docs/BENCHMARKS.md](docs/BENCHMARKS.md)).
- i7-6700K + 32GB DDR4 platform may bottleneck prefill / host-cache paths.
- Prompt length must be **strictly less than** `n_ctx` (262143 max at 256K context).

## Repository Layout

```
docs/                        Documentation
├── AMD-Engine升级教程-RX7900XTX.md   ← Main tutorial (Chinese, v1→v3 full process)
├── Qwen4-A3B-运维手册-AMD-Engine版.md ← Ops manual (Chinese)
├── AMD-Engine-v2升级计划.md          ← v2 MTP hnorm fix plan
├── BENCHMARKS.md             ← Standardized benchmark tables (EN)
├── REPRODUCE.md              ← Independent re-test guide (EN)
├── releases/v3.0.md          ← v3.0 release notes + install risk statement
└── upgrade-records/          ← v2/v3 process records + Mesa 26.3.2 deliverables
server/                      Actual server-side files (from the production host)
├── proxy.py                 Bearer-auth proxy (0.0.0.0:8080 → 127.0.0.1:18796)
├── health-check.sh          Health check + automatic llama.cpp rollback
├── systemd/                 amd-engine.service / amd-engine-proxy.service
├── kernels/                 mtp_in.comp (post-v2 patch) + inc/common.glsl
└── patches/                 v2-mtp-hnorm-fix-code.patch (33151a4..1b1182e)
scripts/                     Build / benchmark / ISA-analysis / upgrade scripts
engine-src/                  Vendored engine source snapshot @ 1b1182e (see PROVENANCE.md)
logs/                        Execution logs
```

## Quick Start (summary)

1. Read the main tutorial (`docs/AMD-Engine升级教程-RX7900XTX.md`) for environment audit, build, load test and deployment;
2. For systemd deployment use the two units under `server/systemd/` (configure `LimitMEMLOCK` first, tutorial §5.3);
3. Independent re-test: see [docs/REPRODUCE.md](docs/REPRODUCE.md);
4. Mesa 26.3.2 evaluation and A/B evidence: `docs/upgrade-records/mesa-2632-*.md`;
5. Exact build/driver/model versions for reproduction: [docs/build-manifest.json](docs/build-manifest.json); upstream pinning: [upstream/repository.txt](upstream/repository.txt).

## License

AMD-Engine-7900XTX original project materials are licensed under the MIT License.

This repository includes or references third-party software and upstream components that retain their respective copyrights and licenses. See [NOTICE](NOTICE) and [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) for attribution and licensing details.

The MIT License for this project does not supersede the licenses of third-party components, model weights, or external dependencies.

> 中文完整说明见下方「部署与升级完整项目」部分。

---

# AMD-Engine on RX 7900 XTX — 部署与升级完整项目

> 在 RX 7900 XTX 24GB（gfx1100）+ Ubuntu 26 + Mesa RADV Vulkan 上，
> 将 Qwen4-35B-A3B（MoE, UD-IQ4_XS 双分片 GGUF）从 llama.cpp/HIP 迁移到
> AMD-Engine（Rust + Vulkan cooperative matrix / xtx-sparse），并完成
> v2 MTP hnorm 修复与 v3 Mesa 26.2.4 → 26.3.2 升级的全过程记录。

## 开篇必读：关键事实（截至 2026-12-17）

1. **引擎**：AMD-Engine（**非 llama.cpp**），commit `1b1182e`（分支 `fix/mtp-hnorm-fullwidth`），含 **MTP hnorm full-width RMSNorm 修复**（v1 回滚点 `33151a4`）。
2. **Mesa**：apt 包版本仍为 **26.2.4**，但运行时 `libvulkan_radeon.so` 已**手动替换为 26.3.2**（prefix 编译 `/opt/mesa-26.3.2`，SO 级替换）；备份 `.bak-26.2.4` 在位，**可一键回滚**。
3. **解码方式**：开启 **MTP speculative decoding `--spec 2`**，不是普通自回归解码；下文速度均**包含投机增益**。各场景 draft accept 接受率：**copy 1307 tok = 78% / long 19.5K = 85% / 满 262K = 83.5%**。
4. **硬件**：RX 7900 XTX 24GB（gfx1100），CPU i7-6700K（**老 CPU 存在潜在瓶颈**），主机内存 32GB DDR4。
5. **模型**：Qwen4-35B-A3B-UD-IQ4_XS 双分片 GGUF，**mmproj-BF16 视觉塔已加载**；KV-cache 为 **q8**。
6. **上下文限制**：`n_ctx = 262144`；引擎要求 `prompt_n < ctx`，**最大可用 prompt = 262143，prompt = 262144 返回 400 `exceed_context_size_error`**；满上下文实测负载为 **261632 prompt + 512 output**。
7. **三组实测中位数（3–5 seeds，bench-endpoint，2026-12-17）**：

   | 场景 | prompt tokens | prefill tok/s | decode tok/s | TTFT |
   |---|---|---|---|---|
   | copy 短 | 1307 | 5528.8 | 329.7 | 244.7 ms |
   | long 中长 | 19505 | 5356.9 | 338.5 | 3648.9 ms |
   | 满上下文 | 261632 | 4403.1 | 279.0 | 59432.2 ms |

8. **VRAM**：USED = 22738 MB / FREE = 1822 MB，占用 **92.6%**；对比 llama.cpp 基线 **99.7%（仅剩 74 MB）**，256K 上下文在 llama.cpp 上 OOM 不可行。
9. **变更来源**：
   - **v2**：MTP hnorm 内核修复 → prefill **+16.5%**（实测用例为 6040 token，原标"20K"有误；此前宣称的"wall time −23%"已**撤回**，见 `docs/BENCHMARKS.md` §4），输出贪心一致性 10/10 无变化；
   - **v3**：仅替换 Mesa 26.3.2 SO，**不改动引擎源码** → decode **+5.3%–8.1%**，ISA 证据 `global_load_b32` **−24.2%**（详见 `docs/upgrade-records/mesa-2632-*.md`）。
10. **边界说明**：`PF_GEMM_AHEAD=4` 实验 decode 反而下降（occupancy 减半），**生产保持 AHEAD=0**；当前 MTP 权重仍是旧版（2026-12-04），**待后续更新 MTP 权重仍有进一步提升空间**。

## 目录结构

```
docs/                        文档
├── AMD-Engine升级教程-RX7900XTX.md   ← 主教程（v1→v3 全流程 + 附录 A–E）
├── Qwen4-A3B-运维手册-AMD-Engine版.md ← 运维手册（日常操作/排障/回滚）
├── AMD-Engine-v2升级计划.md          ← v2 MTP hnorm 修复方案
└── upgrade-records/         v2/v3 升级过程记录与 Mesa 26.3.2 六项交付物
server/                      服务器端实际运行文件（从 192.168.31.200 拉取）
├── proxy.py                 Bearer 鉴权代理（0.0.0.0:8080 → 127.0.0.1:18796）
├── health-check.sh          健康检查 + 自动回滚 llama.cpp
├── systemd/                 amd-engine.service / amd-engine-proxy.service
├── kernels/                 mtp_in.comp（v2 补丁后）+ inc/common.glsl
└── patches/                 v2-mtp-hnorm-fix-code.patch（33151a4..1b1182e 代码 diff）
scripts/                     构建/benchmark/ISA 分析/升级执行脚本
logs/                        能力测试执行日志
```

## 快速开始

1. 阅读 [docs/AMD-Engine升级教程-RX7900XTX.md](docs/AMD-Engine升级教程-RX7900XTX.md) 完成环境审计、编译、加载与部署；
2. systemd 部署使用 `server/systemd/` 下两个 unit（需先按教程 §5.3 配置 LimitMEMLOCK）；
3. 日常运维与回滚见 [docs/Qwen4-A3B-运维手册-AMD-Engine版.md](docs/Qwen4-A3B-运维手册-AMD-Engine版.md)；
4. Mesa 26.3.2 升级评估与 A/B 证据见 `docs/upgrade-records/mesa-2632-*.md`。

## 关键版本

| 组件 | 版本 |
|---|---|
| AMD-Engine | commit `1b1182e`（分支 `fix/mtp-hnorm-fullwidth`，v1 回滚点 `33151a4`） |
| Mesa / RADV | 26.3.2（prefix 编译 `/opt/mesa-26.3.2`，SO 级替换，备份 `.bak-26.2.4`） |
| 模型 | Qwen4-35B-A3B-UD-IQ4_XS（双分片 GGUF）+ mmproj-BF16 视觉塔 |
| 生产参数 | `--ctx 262144 --kv q8 --park 0 --host-cache-budget 8 --spec 2` |

## 脱敏说明

本仓库所有 `<YOUR_PASSWORD>` / `<YOUR_API_KEY>` 为占位符：

- `<YOUR_PASSWORD>`：服务器 sudo 密码（原脚本中 `echo <值> | sudo -S ...`）；
- `<YOUR_API_KEY>`：`proxy.py` 的 Bearer API key。

部署时请替换为真实值，且不要将真实值提交回仓库。
