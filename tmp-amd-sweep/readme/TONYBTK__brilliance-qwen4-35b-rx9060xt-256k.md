# AMD RX 9060 XT 16GB 部署 Brilliance + Qwen4-35B-A3B（256K）

单卡 **AMD Radeon RX 9060 XT 16GB（RDNA4 `gfx1200`）+ 32 GB 内存 Windows 11** 环境下，使用 [Brilliance](https://github.com/adamczhang/Brilliance) `v2026.12.18-r2` 部署 `Qwen4-35B-A3B-Uncensored`（`IQ4R-V4` + `DFlash2`）跑满 **256K（`262,144`）上下文** 的开箱配置、部署步骤与完整实测数据。

- **短文本生成（`T=1.0`，thinking off）**：`117.3` – **`213.1 tok/s`**（`2K` 热启动 **`135.7 tok/s`**、代码 **`162.5 tok/s`**、数学 **`175.7 tok/s`**、JSON **`213.1 tok/s`**）
- **长文冷启动（大海捞针全部 `3/3` 命中）**：`33K` **`98.6`** / `81K` **`94.8`** / `170K` **`84.1`** / `240K` 短答 **`74.4 tok/s`** / `240K` 连写 200 tokens **`63.2 tok/s`**
- **稳定性**：`0` 启动告警、`0 B` 磁盘专家回退、稳态剩余显存 **`307.33 MiB`**、优雅停机退出码 `0`

---

## 环境与文件清单

| 维度 | 配置 / 文件 |
| :--- | :--- |
| **硬件环境** | Windows 11 专业版 · i5-13600KF（无核显）· `31.84 GiB` 内存 · RX 9060 XT 16 GB（PCI `bus: 3`，PCIe `H2D 26.5 GB/s` / `D2H 26.3 GB/s`） |
| **推理引擎** | [Brilliance `v2026.12.18-r2`](https://github.com/adamczhang/Brilliance/releases/tag/v2026.12.18-r2)（`radiance v2.10.1` / `ROCm 10.2.0`） |
| **模型文件** | [davetha/Qwen4-35B-A3B-Uncensored-Radiance-IQ4R-V4-DFlash2](https://huggingface.co/davetha/Qwen4-35B-A3B-Uncensored-Radiance-IQ4R-V4-DFlash2) · `qwen4-35b-a3b-uncensored-iq4r-v4-df2.rad`（`39.85 GiB` / `42,790,420,480 B`） |
| **主力配置** | [`profiles/qwen4-uncensored-256k-turbo.yaml`](./profiles/qwen4-uncensored-256k-turbo.yaml)（`i8` + `kv-streaming: 49152` + 视觉塔常驻 RAM + `checkpoint-slots: 4` + `host-pool-mib: 7680`） |
| **启动脚本** | [`scripts/start-brilliance-256k-i8.bat`](./scripts/start-brilliance-256k-i8.bat)（联启 `8082` API + `8338` 仪表盘，不自启浏览器） |
| **原始数据** | [`benchmarks/results.csv`](./benchmarks/results.csv)（36 条原始记录）· [`benchmarks/summary.md`](./benchmarks/summary.md)（详细资源与精度表） |

---

## 快速部署

> 仓库内所有 YAML 与 `.bat` 均已脱敏，使用 `<BRILLIANCE_DIR>` 和 `<MODELS_DIR>` 作为占位符，按本机实际路径替换即可。

### 第 1 步：下载引擎与模型

1. 下载 [Brilliance-2026.12.18-r2-39bbdcf-win64.zip](https://github.com/adamczhang/Brilliance/releases/tag/v2026.12.18-r2)，解压至 `<BRILLIANCE_DIR>`。
   - Zip SHA-256：`6f6d246ee621726dca33999d83112739a26b73ef2b6157729cf924691788fe89`
2. 下载 `qwen4-35b-a3b-uncensored-iq4r-v4-df2.rad` 至 `<MODELS_DIR>`。
   - 模型 SHA-256：`7f14daffec93b70b87ea8799400ec92ddfc0253b06837bd73f38fc2d439ead04`

> 请勿直接套用 `v2026.12.18-r2` 自带的 `qwen4-35b-1card-16g`（16 GB 卡易触发 [Issue #39](https://github.com/adamczhang/Brilliance/issues/39) 蓝屏），直接使用本仓库按 Windows Pin 护栏定制的配置。

### 第 2 步：放入配置文件

1. 将 [`profiles/qwen4-uncensored-256k-turbo.yaml`](./profiles/qwen4-uncensored-256k-turbo.yaml) 复制到 `<BRILLIANCE_DIR>\user\profiles\`。
2. 编辑该 YAML，将 `model:` 里的 `<MODELS_DIR>` 替换为你的实际模型目录（路径分隔符用 `/`）。

### 第 3 步：执行 `-Advise` 前置检查

使用 **Windows PowerShell 5.1（`powershell.exe`）** 运行规划器检查（若多卡或总线号不同，请按 `radiance.exe --list-cards` 结果修改 `-Bus`）：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File <BRILLIANCE_DIR>\serve.ps1 qwen4-uncensored-256k-turbo -Advise -Bus 3
```

确认输出状态为 `admitted` 且磁盘专家回退为 `0 B` 即可继续。

### 第 4 步：一键启动服务

1. 编辑 [`scripts/start-brilliance-256k-i8.bat`](./scripts/start-brilliance-256k-i8.bat)，将 `<BRILLIANCE_DIR>` 替换为实际目录（如需调整显卡总线，同步修改 `-Bus 3`），**保存为 UTF-8 无 BOM + Windows `CRLF` 换行**。
2. 双击运行，脚本会自动注入 `RADIANCE_HC_QUANT_E4M3=1` 并同时拉起 API 与仪表盘：
   - **OpenAI 兼容接口**：`http://127.0.0.1:8082/v1/chat/completions`
   - **Anthropic 兼容接口**：`http://127.0.0.1:8082/v1/messages`
   - **健康检查**：`http://127.0.0.1:8082/health`
   - **监控仪表盘 / 简易聊天窗**：`http://127.0.0.1:8338/`（不会自动弹浏览器）
3. 停机时直接点击控制台右上角 `[X]` 或按 `Ctrl+C`，均可优雅退出并自动清理 `8338` 后台进程（`240K` Prefill 运算进行中建议先按 `Ctrl+C`）。

### 部署注意事项

- **必须用 `powershell.exe`（5.1）**：不要用 `pwsh 7` 启动 `serve.ps1`，否则可能报错 `no HIP device on PCI bus 3`。
- **启动瞬间预留内存**：主力配置启用了 `vision-tower-placement: ram`（避免多开软件时传图触发动态 Pin OOM），启动前建议先暂关高占用浏览器以保留约 `23.2 GiB` 可用内存通过准入检查；启动完成后即可正常多开并随时传图。
- **避免长对话整段重读与显存波动溢出的折中**：Qwen4-35B-A3B 有 30 层 Gated DeltaNet 线性状态，前缀命中依赖 Checkpoint 快照点（每个 `70.08 MiB`）。实测 `checkpoint-slots: 2` 在约 `183K` 长对话 + `tool_calls` 中缺乏回退点（46 次请求有 4 次 TTFT 飙至 40 至 80 秒）；而 `checkpoint-slots: 8` + `host-pool-mib: 7040` 在桌面显存飙到 `2.90 GiB` 时会触发 `DID NOT FIT`（差 `873 MiB`）。最终定版取 **`checkpoint-slots: 4` + `host-pool-mib: 7680`**，通过 `-Advise` 验证 **`0` 告警、`0.00 GiB` 落盘**（总 Pin 约 `12.07 GiB` < `12.17 GiB` `pin_room`）。
- **桌面显存底噪**：若开机后桌面占用显存偏高，建议先关闭视频播放/硬件加速标签页再启动，保证引擎获得充足显存驻留专家。

---

## 实测数据

> 测试条件：`T=1.0`、关闭 thinking、全部为冷缓存（`cache_hit = 0`）。纯文本速度基准采集自 `host-pool-mib: 7552` / `checkpoint-slots: 8` / `vision-tower-placement: disk`；后续实战中为兼顾**传图零 OOM**、**长对话快照回退**与**桌面显存波动余量**（坚持 `i8`），最终定版为 **`vision-tower-placement: ram` + `checkpoint-slots: 4` + `host-pool-mib: 7680`**（`-Advise` 实测：`admitted`，`0` 告警，VRAM 专家 `7.82 GiB`，Pinned 池 `7.31 / 8.45 GiB`，`0.00 GiB` 落盘，总 Pin 约 `12.07 GiB`）。

### 1. 主力定版（`i8` 极速版）全场景实测

| 场景 | Prompt / Gen | TTFT | Prefill | **Decode** | 总耗时 | 大海捞针 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`2K_cold_T1`** | `1,804 / 220` | `1.11 s` | `1,625.2 tok/s` | **`102.9 tok/s`** | `3.24 s` | — |
| **`2K_warm_T1`** | `1,804 / 220` | `0.61 s` | `2,957.4 tok/s` | **`135.7 tok/s`** | `2.22 s` | — |
| **`short_code_T1`** | `63 / 300` | `0.16 s` | `393.8 tok/s` | **`162.5 tok/s`** | `2.00 s` | — |
| **`short_math_T1`** | `90 / 300` | `0.18 s` | `500.0 tok/s` | **`175.7 tok/s`** | `1.89 s` | — |
| **`short_json_T1`** | `115 / 300` | `0.19 s` | `605.3 tok/s` | **`213.1 tok/s`** | `1.59 s` | — |
| **`short_zh_prose_T1`** | `91 / 260` | `0.18 s` | `505.6 tok/s` | **`117.3 tok/s`** | `2.39 s` | — |
| **`33K_cold`** | `33,252 / 27` | `10.75 s` | `3,093.2 tok/s` | **`98.6 tok/s`** | `11.02 s` | **`3/3`** |
| **`81K_cold`** | `80,787 / 28` | `22.27 s` | `3,627.6 tok/s` | **`94.8 tok/s`** | `22.56 s` | **`3/3`** |
| **`170K_cold`** | `170,448 / 26` | `45.78 s` | `3,723.2 tok/s` | **`84.1 tok/s`** | `46.08 s` | **`3/3`** |
| **`240K_cold`（短答）** | `239,445 / 28` | `66.28 s` | `3,612.6 tok/s` | **`74.4 tok/s`** | `66.65 s` | **`3/3`** |
| **`240K_gen200_T1`（长答）** | `239,467 / 200` | `66.48 s` | `3,602.1 tok/s` | **`63.2 tok/s`** | `69.65 s` | **`3/3`** |

### 2. 四套配置实测对照

| 关键场景 | ① `i8` 基线 | ② `i4r` 组 2 | ③ `i4r` 极速版（无流式） | ④ `i8` 极速版（定版） |
| :--- | :---: | :---: | :---: | :---: |
| **`2K_warm`** | `75.9 tok/s` | `93.3 tok/s` | `131.3 tok/s` | **`135.7 tok/s`**（`+3.4%` vs ③） |
| **`short_code_T1`** | — | — | `157.3 tok/s` | **`162.5 tok/s`**（`+3.3%` vs ③） |
| **`short_json_T1`** | — | — | `205.3 tok/s` | **`213.1 tok/s`**（`+3.8%` vs ③） |
| **`33K_cold`** | — | — | `93.4 tok/s`（TTFT `7.34 s`） | **`98.6 tok/s`**（TTFT `10.75 s`） |
| **`81K_cold`** | — | — | `89.1 tok/s`（TTFT `17.70 s`） | **`94.8 tok/s`**（TTFT `22.27 s`） |
| **`240K_cold`（短答）** | `64.9 tok/s` | `65.9 tok/s` | `70.1 tok/s`（TTFT `53.97 s`） | **`74.4 tok/s`**（TTFT `66.28 s`） |
| **`240K_gen200`（长答）** | `62.1 tok/s` | `69.1 tok/s` | `57.4 tok/s`（TTFT `54.15 s`） | **`63.2 tok/s`**（TTFT `66.48 s`） |
| **VRAM 常驻路由专家** | `5,561` | `5,406` | `4,609` | **`5,456`（`+847` vs ③）** |
| **启动告警 / 稳态余显存** | `3` / `58.02 MiB` | `2` / `156.99 MiB` | `0` / `167` – `303 MiB` | **`0` / `307.33 MiB`** |

> 相比 `i4r` 无流式版，`i8` + `kv-streaming: 49152` 将显存 KV 从 `1.56 GiB` 降至 `783 MiB`，腾出显存多常驻 `847` 个路由专家，在保留近无损 `i8` 精度的同时，生成速度全面反超 `i4r`（`240K` 长答 **`+10.1%`**）。

### 3. 主力定版资源占用与稳定性

| 资源项 | 实测值 |
| :--- | :--- |
| **VRAM 权重总预算** | `10.67 GiB`（路由专家常驻 `8.06 GiB` / `5,456` 个） |
| **VRAM KV 预算** | `783 MiB`（流式环 `483.75 MiB`） |
| **稳态剩余显存** | `307.33 MiB`（桌面底噪 `2.30 GiB`） |
| **宿主 Pinned 专家池** | `7.07 GiB`（`4,784` 个） |
| **宿主 KV 镜像（Pinned）** | `2.52 GiB` |
| **磁盘回退专家** | **`0 B`** |
| **单进程 Pin 内存占用** | `11.40 GiB`（护栏上限 `13.17 GiB`，Windows 剩余可用 `11.99 GiB`） |
| **模型磁盘冷加载** | `19.93 GiB` / `9.6 s`（`2.2 GB/s`） |
| **启动告警 / 停机状态** | `0` 告警 / `exit status 0` |

完整 36 条逐请求数据见 [`benchmarks/results.csv`](./benchmarks/results.csv)，四轮资源明细与精度对照见 [`benchmarks/summary.md`](./benchmarks/summary.md)。
