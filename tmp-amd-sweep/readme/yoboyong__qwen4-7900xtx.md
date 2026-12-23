# RX 7900 XTX 本地部署千问 Qwen4-35B-A3B

在 **Windows 11 · Radeon RX 7900 XTX 24 GB · 32 GB 内存** 上，用 AMD HIP 跑 Unsloth UD-IQ4_XS 量化版。网页可以直接聊天、发图片、看输出 token 数和显存。DeepSeek Harness（DSH）通过同一个本机 API 调用千问。无需安装 Ollama。

**[下载教程和源码 ZIP](https://github.com/yoboyong/qwen4-7900xtx/releases/latest/download/qwen4-7900xtx.zip)** · [千问与引擎下载](#downloads) · [接入 DSH](docs/dsh.md) · [性能实测](docs/performance.md) · [高级安装与排错](docs/setup.md) · [其他模型参考](docs/models.md)

> **源码包不含千问模型。** 安装脚本会从上游下载约 33.31 GB 文件。两个分片、投影层、转换权重和推理引擎只保存在安装电脑上。准备一块至少有 65 GiB 空余空间的 SSD。

![本地网页实测，右侧显示生成速度、输入输出 token、首字耗时、上下文以及 GPU、显存、CPU 和内存](docs/images/dashboard.png)

## 这台卡实际能跑多快

| 测试 | 生成速度 | 首个输出 |
| --- | ---: | ---: |
| 预热后 8 次短请求，中文与 Python | 中位数 **131.8 token/s** | 0.220–0.275 秒 |
| 130,926 token 长文，输出 320 token | **106.7 token/s** | 68.24 秒 |

短请求速度为 112.7–157.5 token/s。这里统计单路生成，不含加载和读取输入耗时。长文要先读完输入，显存压力、思考模式和任务类型也会影响速度。**无法保证每次都有 100 token/s。** [查看全部测试题、参数和结果](docs/performance.md)。

## 1. 准备电脑

- **显卡**　RX 7900 XTX 24 GB，架构 RDNA 3，设备代号 `gfx1100`。本项目的显卡识别和显存监控针对这张卡。安装 [AMD Adrenalin 驱动](https://www.amd.com/en/support/download/drivers.html)，无需另装 ROCm SDK。
- **系统**　Windows 11 x64，实测 Ryzen 7 9700X、32 GB 内存、NVMe SSD。保持系统管理的分页文件。首次运行前关闭大型游戏和其他本地模型，给显存留出空间。
- **工具**　安装 [Python 3.13 x64](https://www.python.org/downloads/windows/)，让 `python --version` 能显示版本。控制台和安装脚本只用标准库，转换工具使用 Strata 自带的 Python。浏览器可用 Edge。

## 2. 解压到 D 盘并安装

把 ZIP 解压到一个新目录，确保 `D:\ai\qwen4-7900xtx\app.py` 存在。不要覆盖已有部署。打开 PowerShell，运行以下命令。各步骤可以分开执行。

```powershell
Set-Location -LiteralPath 'D:\ai\qwen4-7900xtx'
python --version
python scripts/install.py --plan
```

确认安装路径和可用空间后，再运行下载、校验与转换。

```powershell
python scripts/install.py
```

看到“校验通过”后启动。下载中断可再次运行同一安装命令。已有完整文件会重新核对 SHA-256。

```powershell
python app.py
```

首次加载会执行一次固定提示的预热。模型就绪后，打开 [本地聊天与监控](http://127.0.0.1:18335/)，检查右侧底部是 **Strata · AMD HIP**。如果显示 Vulkan，请先看[后端排错](docs/setup.md)，再比较速度。

<a id="downloads"></a>
## 3. 模型与运行组件直链

已用安装脚本完成下载的读者可以跳过本节。手动下载时，在仓库根目录创建 `models` 和 `.downloads` 两个文件夹，按表格最后一列保存。每个分片任选一个来源，**两个分片都要下载**。视觉文件下载后要改名。全部校验值见 [assets.json](scripts/assets.json)。

| 文件 | 下载量 | 直链 | 仓库内保存位置 |
| --- | ---: | --- | --- |
| 千问分片 1/2 | 20.52 GB | [ModelScope](https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF/resolve/4ce9a4d3da7e56c3ebb577d707db47f9830db3f8/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf) · [Hugging Face](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf) | `models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` |
| 千问分片 2/2 | 11.52 GB | [ModelScope](https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF/resolve/4ce9a4d3da7e56c3ebb577d707db47f9830db3f8/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf) · [Hugging Face](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf) | `models/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` |
| 视觉投影 BF16 | 0.90 GB | [Registry](https://registry.ollama.ai/v2/library/qwen4/blobs/sha256:fa3362663e3f003bf4b5af85b263beab3f9ca2deb1375b4237445cba3e159b2e) | `models/mmproj-Qwen4-BF16.gguf` |
| Strata 控制包 | 0.064 GB | [GitHub](https://github.com/Niko1221/Strata/releases/download/v0.2.33/strata-control-0.1.83-windows-x86_64.zip) | `.downloads/strata-control-0.1.83-windows-x86_64.zip` |
| AMD HIP · RDNA3 | 0.277 GB | [GitHub](https://github.com/Niko1221/Strata/releases/download/v0.2.33/strata-q4-lite-0.1.83-windows-x86_64-hip-rdna3.tar.gz) | `.downloads/strata-q4-lite-0.1.83-windows-x86_64-hip-rdna3.tar.gz` |
| llama.cpp Vulkan | 0.031 GB | [GitHub](https://github.com/ggml-org/llama.cpp/releases/download/b13368/llama-b13368-bin-win-vulkan-x64.zip) | `.downloads/llama-b13368-bin-win-vulkan-x64.zip` |

视觉投影文件由 Ollama 的公开 Registry 提供，脚本只取这一个文件。使用其他量化版本或同名投影文件可能导致校验失败。若直链失效，可到 [Unsloth 文件目录](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/UD-IQ4_XS) 检查版本。

手动备齐 6 个文件后，运行以下命令即可离线转换和启动。

```powershell
python scripts/install.py --offline
python app.py
```

## 4. 接入 DeepSeek Harness

在 DSH 添加本地提供商，选择 OpenAI Chat Completions。示例使用 `a1`，已有同名提供商时另取名称。

| 设置 | 填入值 |
| --- | --- |
| Base URL | `http://127.0.0.1:18335/v1` |
| 模型 ID | `Qwen4-35B-A3B` |
| API Key | `local`，仅作本机客户端占位 |
| 上下文长度 / 单次输出上限 | `1048576` / `1048576` |

**本机接口没有用户鉴权。** 不要转发到公网或共享给局域网。端口 `18336` 由内部引擎使用。网页空闲时，DSH 的生成速度和 token 计数会显示在监控面板。遇到 `No API key for provider: a1`、`409` 或 4096 token 截断时，参照 [DSH 教程](docs/dsh.md)和 [YAML 配置示例](examples/dsh.example.yml)。

## 5. 验收与日常使用

在另一个 PowerShell 窗口进入同一目录，先确认 `state` 为 `ready`，再测试两条流式请求。

```powershell
Set-Location -LiteralPath 'D:\ai\qwen4-7900xtx'
Invoke-RestMethod 'http://127.0.0.1:18335/api/state' |
    Select-Object state, model, backend, context, active, queued
python scripts/benchmark.py
```

- **看占用**　点右上角折线图。上下文占用是输入与输出 token 的合计。显存栏分别显示整张卡和推理进程的使用量。生成结束后 GPU 使用率会回落。
- **调整长度**　左下角打开“推理设置”。1M 窗口由系统提示、工具、历史、图片、思考和回答共享。1M 输出上限不会额外增加窗口。完整推理验证到约 13 万输入，百万级测试只做了分词计数。
- **释放显存**　点“释放显存”可保留网页和 API，下一次请求自动重载。空闲 15 分钟也会卸载。关闭浏览器窗口后服务仍在运行。需要完全退出时点“退出服务”，或在仓库目录运行 `python app.py --quit`。
- **保护隐私**　网页会话保存在当前浏览器的 IndexedDB。提交问题前检查日志、截图和配置，移除密钥、用户路径与聊天内容。

<details>
<summary>查看上下文与输出设置截图</summary>

![推理设置中的两项上限均选择 1M](docs/images/context.png)

</details>

## 开源许可

原创代码和文档采用 [MIT](LICENSE) 许可。第三方网页依赖及另行下载的模型和运行库适用各自许可，详见[组件来源](THIRD_PARTY.md)。欢迎提交复测数据，请注明驱动、实际后端、输入与输出 token、首字耗时和生成速度。
