**中文** | [English](README_EN.md)

# 单卡 16GB 显存 Windows 主力机跑 Qwen4-35B-A3B 重度 Agent 实战部署方案（v2.0）

> **拒绝“空载跑分 / 纸面 1M 上下文”的假大空套路**——这是一套针对 **Windows 11 + 单张 16GB AMD 显卡（RX 9070 XT）+ 带核显 CPU（i5-14600K / UHD 770）+ 32GB 内存（48GB 就绪）** 打磨的全自动实战部署套件。
>
> **v2.0 核心进化**：在 **零降智（`IQ4R-V4 + i8 KV`）**、**`0 hipError`** 前提下，达成 **稳态 `263 tok/s` / 长代码 `290.88 tok/s`**、**`qwen4-worker` + `qwen4-chat` 双核 ~9s 热切**、**`Hy-MT3-1.8B` 翻译 `184.65 tok/s`（0.28s 秒出）** 以及 **`Qwen4 ↔ Hy-MT3 ↔ 游戏` 三向全自动让位**。

---

## 实拍界面截图

| 路由控制面（`/control`） | Radiance 实时硬件监控（`/`） |
| :---: | :---: |
| ![路由控制面](docs/screenshots/01-router-dashboard.png) | ![Radiance 监控面板](docs/screenshots/02-radiance-monitor.png) |

![i5-12600KF 速度曲线](docs/screenshots/03-12600kf-speed-curve.png)
*早期 `i5-12600KF` 基准真实速度曲线（原始日志与 JSON 见 [`docs/benchmarks_12600kf_raw.md`](docs/benchmarks_12600kf_raw.md)）。*

---

## 一、实测平台与透明性能拆解（零水分）

### 测试平台
- **OS**：Windows 11 26H2（`Adrenalin 26.12.1`）
- **GPU**：AMD Radeon RX 9070 XT 16GB（`gfx1201`，PCIe 5.0 x16 实测 **`48.8 / 53.0 GB/s`**）
  - 稳定 WattMan 超频：显存 `2720 MHz` / 电压 `-20 mV` / 功耗 `+10%`
- **CPU / iGPU**：Intel Core i5-14600K（`6P+8E`，6 大核 `0x555` 独供 Qwen4，8 小核 `0xFF000` 独供 Hy-MT3）+ **UHD Graphics 770**（承接 46+ 日常桌面软件）
- **RAM / SSD**：31.72 GiB DDR4-4000 Gear 1 / NVMe SSD（48GB 升级就绪）
- **引擎**：[Brilliance v2026.12.14](https://github.com/adamczhang/Brilliance)（`61ef505`）+ 本仓库 [`patches/01-upstream-3-bugfixes.patch`](patches/01-upstream-3-bugfixes.patch)

### 诚实性能拆解（把「软件优化」和「清桌面显存」分开算）

| 阶段 / 场景 | 常驻热专家（VRAM） | `RAM / SSD` 溢出 | 实测生成速度 | 关键贡献 |
| :--- | :--- | :--- | :--- | :--- |
| **v1.0 早期重度桌面**（无核显 + 软件占用） | `~3,400–4,068` | 有溢出 | `100–150 tok/s` | 基准起点 |
| **V6 软件终版 + 稳定超频**（同桌面条件） | `~4,068` | `0 B` | **`~215 tok/s`** | `BRILLIANCE_COPY_KERNELS=1` + `checkpoint-slots: 4` + `prefix-resume: nearest` + `draft-depth: adaptive` + `draft-depth-stop: 0.65` + 40 层专属专家画像 + OC |
| **清桌面显存 / 核显分流（12600KF V6）** | `4,649` | **`0 B / 0 B`** | 均值 **`263.03`** / 长代码 **`290.88 tok/s`** | 清掉抢显存程序后多塞 ~600 个热专家（命中率 `94.6%`） |
| **14600K + UHD 770（不换线、清桌面）** | **`5,503–5,917`** | **`0 B / 0 B`** | 热身后均值 **`255–262`** / 长代码 **`263–277 tok/s`** | PCIe 5.0 冲到 `48.8/53.0 GB/s`；**已达不换线物理天花板（95%+）** |
| **14600K + UHD 770（边刷图文网页）** | `~4,500–5,500` | **`0 B / 0 B`** | **`210–250 tok/s`** | Chrome 独显占用直降 **80%**（`1,130 → 227 MiB`），对比无核显 `130–160` 提升 `+70~90 tok/s` |
| **14600K + UHD 770（边播动态视频）** | `~4,500–4,743` | **`0 B / 0 B`** | **`155–190 tok/s`** | 解码已迁核显、0 爆显存；剩余损失来自视频帧跨 PCIe 回传主卡输出 |
| **热切预填充（`qwen4-chat`, ~6K tokens）** | `4,589` | **`0 B / 0 B`** | **`5,589.7 tok/s`**（`TTFT 1.07s`） | 修复 `acquire_profile()` 探测顺序后消除 SSD 溢出（修复前 `472 tok/s`） |

> **关于显示器接线的实话建议**：
> - **不换线（显示器直插 RX 9070 XT）**：保原生 4K 165Hz + VRR/FreeSync 零损耗；静态桌面/写代码/图文浏览已经摸到单卡物理天花板，**完全没必要折腾换线**。
> - **可选双线方案**：如果你经常**一边播 4K/B 站视频、一边让 Qwen4 干重活**，花 ¥60–80 买一根单向主动式 **`DP 1.4 → HDMI 2.1（4K 120Hz）`** 接主板 DP 到显示器 HDMI 2，日常办公/AI 用核显输出（`0` 跨卡回传，边播视频也稳 `260–280+ tok/s`），游戏切回 HDMI 1。**切勿将 4K 高刷电视直接插入 HDMI 1.4 主板接口（最高仅 4K 30Hz）**。

---

## 二、v2.0 三大核心架构

### 1. 双核热切共存（`qwen4-worker` + `qwen4-chat` + `qwen4-voice`）
共享单张 16GB 显卡，通过路由器 **~8.5–9.1 秒安全热切**（等旧进程完全退出 + 锁页内存彻底归零后再拉起新后端，防瞬时双倍锁页 OOM）：

| 路由模型名 | 权重与画像 | 采样与思考策略 | 最佳场景 |
| :--- | :--- | :--- | :--- |
| **`qwen4-worker`** / `qwen4-96k-fast` | `Unbound v1.4`（40 层，`44,160`-tok 专属画像） | `0.7 / 0.95 / 20 / 0.0 / 1.0` | Coding Agent、工具调用、排查报错、云端模型子代理 |
| **`qwen4-chat`** | `OpenUncensored`（40 层，`24,576`-tok 专属画像） | **零惩罚 `0.0 / 1.0`**，`Default → xhigh` | 文学创作、HTML/SVG 绘图插画、深度脑暴对话 |
| **`qwen4-voice`** | 路由至 `Unbound v1.4` | `enable_thinking: false`（`TTFT ~111ms`） | 语音助手 / 秒开口接口 |

### 2. `Qwen4 ↔ Hy-MT3-1.8B ↔ 游戏` 三向全自动让位
通过 [`router/brilliance_router.py`](router/brilliance_router.py)（`18338`）与 [`hy-mt3/hy_mt3_router.py`](hy-mt3/hy_mt3_router.py)（`18301 → 18302`）双向联动实现**零手动切换、浏览器插件不断流**：

| 当前电脑状态 | **Qwen4 (`18338`)** | **Hy-MT3 翻译 (`18301`)** | 实测翻译速度 & 显存 |
| :--- | :--- | :--- | :--- |
| **空闲（无 Qwen4、无游戏）** | 卸载待命 | **自动切 `GPU`（`Q8_0` 真 RX 9070 XT `Vulkan0`）** | **`184.65 tok/s`（`0.28s` 整段秒出！）** |
| **Qwen4 启动** | 先通知让位并 `wait_exit` 再探显存 | **`<1s` 退显存并切纯 8 小核 CPU `Q4_K_M`（2s 恢复）** | **`20.35–24.06 tok/s`、`0 MiB` 独显显存** |
| **Qwen4 卸载（15 分钟闲置 / 手动卸载）** | 释放 100% 显存 | **~5s 自动抢回 RX 9070 XT `Q8_0`** | 恢复 **`184.65 tok/s`** |
| **运行 PC 游戏** | 自动跳过预加载 / 主动让位 | **自动切纯 8 小核 CPU `Q4_K_M`**，退游 ~12s 后自动回独显 | **`0 MiB` 独显显存、0 抢大核** |

> 对比实测：UHD 770 核显跑 `Hy-MT3 Q8_0` 仅有 **`5.14 tok/s`** 且白占 `72.7 MiB` 独显初始化显存；纯 8 颗 E-core CPU 跑 `Q4_K_M` 达 **`24.06 tok/s`（快 4.7×，0 显存）**，而空闲真独显 RX 9070 XT 达 **`184.65 tok/s`（快 36×！）**。

### 3. 路由工程加固
- **`/api/state` 零耗时状态接口**：响应延迟仅 **`0.75 ms`**（原 `/api/status` 需调 PowerShell 耗时 2–3s），彻底消除看门狗超时与 `ConnectionAbortedError` 日志刷屏；
- **动态显存 `headroom` + 动态主机内存准入预算器**：自动读取真实可用物理内存（`GlobalMemoryStatusEx`），在 32GB 内存重度多开场景自动按需下调 `expert-ram-mib` / `host-pool-mib` 并支持 `retry_ram_oom` 自动重试；
- **修复热切探测顺序**：`acquire_profile()` 强制先 `stop_locked()` 释放旧模型 ~11 GiB 锁页内存与显存后再测剩余空间，彻底消灭 `1,846` 个专家误溢出到 SSD 的大坑；
- **中文控制面（`/control`）与未加载页即时报错**：`立即拉起 96K 满速档` 按钮支持禁用防连点与失败红字实时回显。

---

## 三、仓库目录结构

```text
qwen4-16g-win-agent-deploy/
├── configs/
│   ├── radiance-96k.yaml                  # 默认主力：96K 纯显存 i8 KV（Unbound v1.4，V6 终版）
│   ├── radiance-96k-vision.yaml           # 96K 视觉档（按需自动热切）
│   ├── radiance-chat-96k.yaml             # 创作/画图档：96K OpenUncensored（零惩罚）
│   ├── radiance-chat-96k-vision.yaml      # 创作视觉档
│   ├── radiance-80k.yaml                  # 极限满速 80K 档（32G 内存参考）
│   ├── radiance-256k.yaml                 # 长文档热切档：256K + NVMe 固态 KV 镜像
│   ├── radiance-512k.yaml                 # 超长热切档：512K + NVMe 固态 KV 镜像
│   ├── expert_stats_unbound_v14.json      # Unbound v1.4 专属 40 层热专家画像
│   ├── expert_stats_uncensored_old.json   # OpenUncensored 专属 40 层热专家画像
│   └── expert_stats_full_off.json         # 历史预设画像
├── router/
│   ├── brilliance_router.py               # 智能路由（18338->18339、双核热切、三向让位、动态 RAM/VRAM、中文控制面）
│   ├── START-BRILLIANCE.bat               # 一键防双开启动脚本
│   └── STOP-BRILLIANCE.bat                # 一键彻底停止并释放显存/内存
├── hy-mt3/
│   ├── hy_mt3_router.py                   # Hy-MT3-1.8B 双精度自动让位代理（18301->18302、GPU Q8_0 / CPU Q4_K_M）
│   ├── START-HY-MT3-1.8B.bat              # 一键启动自动让位翻译代理
│   └── start-hy-mt3-1.8b.ps1              # 原生直连启动脚本（可选）
├── igpu/
│   ├── IGPU-GUARD.ps1                     # 核显自动分流守护（已永久白名单 llama-server / Brilliance / 游戏）
│   └── START-IGPU-GUARD.bat               # 一键启动核显守护
├── tools/
│   ├── sweep_final15.py                   # V6 参数受控 A/B 基准脚本
│   ├── collect_expert_profile.py          # 40 层专属热专家画像采集脚本
│   ├── bench_real_ab.py                   # 长上下文与大海捞针基准脚本
│   └── dsh_web_mcp.py                     # 本地联网搜索/抓取 MCP 服务
├── dsh/
│   ├── cordis.patch.example.yml           # DSH NEXT 双核接入 + 72K 精准压缩配置模板
│   └── AGENTS.example.md                  # 双核互斥委派 + HANDOFF.md 交接规则模板
├── patches/
│   ├── 01-upstream-3-bugfixes.patch       # Brilliance v2026.12.14 的 3 处纯上游 C++ Bug 修复
│   ├── 02-nvme-disk-kv-mirror.patch       # 可选扩展：NVMe 固态 KV 镜像 (--kv-host-backing disk)
│   └── disk-kv/                           # disk.h / disk.cpp
├── docs/
│   └── UPSTREAM_BUG_REPORT.md             # 提交给上游 Brilliance 的英文 Issue 与补丁说明
├── LICENSE                                # Apache-2.0
└── README.md
```

---

## 四、快速部署指南

1. **引擎准备**：获取 [Brilliance](https://github.com/adamczhang/Brilliance) **`v2026.12.14`**（`61ef505`），应用 [`patches/01-upstream-3-bugfixes.patch`](patches/01-upstream-3-bugfixes.patch)（如需 256K/512K 再应用 `02-nvme-disk-kv-mirror.patch`）编译为 `radiance-patched.exe`。
2. **放置配置文件**：将 `configs/*` 与 `router/*` 放入 `E:\Brilliance\`（路径不同请统一替换 YAML 与路由脚本顶部路径）。
3. **可选：部署核显分流守护**：将 `igpu/*` 放入 `E:\Brilliance\`，配合任务计划程序登录自启 `IGPU-GUARD.ps1`，把浏览器/聊天软件锁定至 UHD 770 核显。
4. **可选：部署 Hy-MT3 自动让位翻译**：将 `hy-mt3/*` 放入 `E:\Hy-MT3\`，把 `Hy-MT3-1.8B-Q8_0.gguf` 与 `Hy-MT3-1.8B-Q4_K_M.gguf`（可用 `llama-quantize --allow-requantize` 本地 10 秒压出）放入 `E:\Hy-MT3\models\`，双击 `START-HY-MT3-1.8B.bat`。
5. **启动 Qwen4 路由与接入 DSH NEXT**：双击 `router/START-BRILLIANCE.bat`（监听 `http://127.0.0.1:18338/v1`，控制面 `/control`），并将 `dsh/cordis.patch.example.yml` 合并进 `%USERPROFILE%\.dsh\profiles\desktop\cordis.patch.yml`、`dsh/AGENTS.example.md` 放入 `%USERPROFILE%\.dsh\AGENTS.md`。

> **DSH NEXT 精准压缩公式**：`trigger = floor(min(contextWindow * 0.8, contextWindow - 65536))`——物理 `96K`（`98,304`）上限对应填 `contextWindow: 139264`，即可精准在 **`72K`** 触发压缩并保留 **24K** 输出空间。

---

## 五、硬核踩坑实录（全部实测血泪）

1. **⚠️ 死守 `Brilliance v2026.12.14`（暂勿升级 `v2026.12.17/18/18-r2`）**：上游 Issue **`#39`**（RX 9070 XT 在 Windows 下加载 Qwen4 触发 `0xD1 amdkmdag.sys` 蓝屏）至今仍为 `OPEN`，官方在 `12.18-r2` Release Notes 中明确警告 RX 9070 XT 用户继续避开。
2. **⚠️ 永远不要开 `ngram-placement: ram`**：实测 `rad-info.exe` 显示 Qwen4 的 N-gram 查表高达 **`19.07 GiB`**（占 `.rad` 的 `48.5%`），即便升级到 **48GB 物理内存**也会顶爆触发 Windows 虚拟内存狂换页反掉速；保持 `ngram-placement: disk` 走 NVMe 固态即可。
3. **⚠️ Intel B760 + 14600K 两大隐藏降频坑**：
   - **`IA CEP` 时钟拉伸**：表面读数 `5.29 GHz`，但真实 20 线程浮点算力被锁死在 `7.7×`，CPU-Z 多核跌到 `3,700`（正常 `~10,000`）；进 BIOS 恢复默认、关 `IA CEP` 并放开 `PL1/PL2/IccMax`，同时确认 **`XMP` + `Gear 1` + `ReBAR` + `Above 4G` + `IGD Multi-Monitor`** 全开。
   - **Windows `卓越性能` 电源计划锁死小核**：默认 `SCHEDPOLICY=1` 会把 20 线程全压在 6 大核上（8 颗 E-core 占用仅 `2.6%`）；调整 `SCHEDPOLICY=2`、`SHORTSCHEDPOLICY=2`、`HETEROPOLICY=0`、`CPMINCORES=100%` 后小核满血 `100%`。
4. **⚠️ `UserGpuPreferences` 静默反转 `Vulkan0 ↔ Vulkan1`**：若 `IGPU-GUARD` 误将 `llama-server.exe` 锁成 `GpuPreference=1`，即使传 `-dev Vulkan0` 也会被 Windows 偷偷导去 UHD 770 核显（速度从 `184.65` 暴跌到 `5.14 tok/s`）。本仓库已在 `IGPU-GUARD.ps1` 永久白名单 `llama-server` 并在 `hy_mt3_router.py` 按显卡名自动识别 AMD dGPU。
5. **⚠️ 热切必须先 `stop_locked()` 再测可用内存/显存**：若在关闭旧后端前调用 `GlobalMemoryStatusEx`，会少算 ~11 GiB 可用内存并逼着引擎把 `1,800+` 个专家溢出到 SSD，导致预填充从 `5,589.7` 暴跌到 **`472 tok/s`**（v2.0 已根治）。
6. **⚠️ 向日葵（`AweSun`）AMD AMF 显存泄漏**：开启硬件编码时每分钟漏 `45–50 MiB` 显存，长期挂机建议切至 RustDesk 或 Sunshine + Moonlight。

---

## 致谢与协议

- 本项目配置文件、脚本与补丁基于 **Apache-2.0** 协议开源。
- 致谢上游：[Brilliance](https://github.com/adamczhang/Brilliance)（Issue [#34](https://github.com/adamczhang/Brilliance/issues/34)）、Radiance、Qwen4、DFlash2、`llama.cpp`（Hy-MT3-1.8B）与 DSH NEXT。
