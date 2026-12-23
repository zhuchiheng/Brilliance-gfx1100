# Qwen4-35B-A3B on RX 6700 XT (12GB)

**结论：38 tok/s 峰值，512K 上下文上限。**

网上说的 "8G 显存 100+ tok/s" 不适用于这张卡 —— 那是 NVIDIA + 定制引擎的数字。
RDNA2 + 官方 llama.cpp 的实际上限在 35-39 tok/s，而且**必须自己编译 ROCm 后端**（官方预编译包会崩）。

这里有一份**编译好的、解压即用的二进制**，和全部实测数据。

> **2026-12-19 更新**：补测了官方 Strata 引擎作为对照（见文末「附：Strata 官方引擎对照实测」）。
> 结论是它在本机 decode 只有 28–31 tok/s、512K 掉到 4 tok/s，且显存锁死整卡、AMD 上无法运行时让出。
> **本仓库的自编译方案仍是 12GB RDNA2 上的更好选择。**

---

## 快速开始（3 分钟）

### 1. 下载

[**llama-rocm-gfx1031-win64.zip**](release/llama-rocm-gfx1031-win64.zip) — 94.4 MB

含 llama.cpp + 完整 ROCm 10.2 运行时 + gfx1031 内核。**不需要装 MSVC、ROCm SDK，不用编译。**

```powershell
Expand-Archive llama-rocm-gfx1031-win64.zip -DestinationPath C:\llama-rocm
cd C:\llama-rocm
$env:PATH = "$PWD;$env:PATH"        # 让它找到同目录的 DLL
```

### 2. 下载模型

从 [魔搭](https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF)（国内快，67 MB/s）或 [HuggingFace](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) 下 `UD-IQ2_XXS`：

```
UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf   11.06 GB
UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf   10.73 GB
```

### 3. 启动

```powershell
.\llama-server.exe `
  -m "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf" `
  --host 127.0.0.1 --port 8099 `
  -ngl 999 -c 8192 -fa on --jinja `
  -lm mmap -lzm on `
  -ncmoe 12 `
  --no-warmup
```

**只传第一个分片**，engram 表会自动找第二个。

### 4. 验证

```powershell
Invoke-RestMethod http://127.0.0.1:8099/health
# 或者浏览器打开 http://127.0.0.1:8099
```

---

## ⚠️ 最重要的一件事：`-ncmoe 12`

**这是唯一的生死线。不加这个参数，速度只有 5 tok/s。**

| `-ncmoe` | tok/s |
|---|---|
| 无（全上卡） | **5.01** |
| 0 | 13.23 |
| 8 | 21.51 |
| 10 | 21.76 |
| **12** | **36-38** ← 最优 |
| 14 | 34.94 |
| 16 | 32.08 |
| 20 | 29.67 |
| 26 | 26.12 |

**换量化要重新扫这个值。** Q2 用 12，Q4 用 26。

**为什么**：35B MoE 模型 40 层，全塞进 12GB 显存会溢出，反复搬运 → 5 tok/s。
前 12 层专家放 CPU 并行算，后 28 层在卡上 → 38 tok/s。这是 **CPU+GPU 协同**，不是 "GPU 没用上"。

实测分工（`-ncmoe 12`）：CPU 12.2 核满载 + GPU 引擎 67%。

---

## 实测结果

### 速度

| 场景 | 速度 |
|---|---|
| **峰值（8K 上下文）** | **38.1 tok/s** |
| 1% low（流畅度） | 18.37 tok/s |
| prefill（25K 输入） | 177 tok/s |
| 最长单 token 停顿 | 76 ms |
| 加载时间 | 10 秒 |

### 上下文上限：512K

| 上下文 | 速度 | 状态 |
|---|---|---|
| 4096 | 35.91 | ✅ |
| **8192** | **38.1** | ✅ **峰值** |
| 16384 | 33.66 | ✅ |
| 32768 | 20.68 | ✅ |
| 131072 | 20.93 | ✅ |
| **524288** | **15.88** | ✅ **上限** |
| 786432 | — | ❌ 缺 3840 MiB 显存 |
| 1048576 | — | ❌ 缺 20480 MiB 显存 |

**注意非单调**：8K 最快，32K 掉到 20.68，128K 又回到 20.93。原因未查明可能是显存分配拐点。

### 量化：Q2 是 12GB 卡的甜点

| 量化 | 主分片 | 最优 `-ncmoe` | 速度 | 磁盘 |
|---|---|---|---|---|
| **IQ2_XXS** | 11.06 GB | **12** | **36-38** | 21.79 GB |
| IQ4_XS | 19.11 GB | 26 | 21.91 | 29.84 GB |

**Q4 慢 40%，多占 8 GB。** 因为主分片 19.11 GB 远超 12 GB 显存，只能 14/40 层上卡。

Q4 的完整扫描：20→11.07, 24→16.07, **26→21.91**, 28→21.54, 30→20.17, 32→19.55。

### 512K 时的机器占用

| | 512K | 8K（对照） |
|---|---|---|
| llama-server 内存 | 18.03 GB | 8.47 GB |
| **系统空闲内存** | **1 GB / 32GB** | 15.1 GB |
| 推理时 CPU | 55-60%（偶发 99.5%） | 91% 空闲 |

**512K 时机器基本不能干别的。日常用 8192。**

---

## 为什么网上说 100+ tok/s，这里只有 38

### ① 那些数字来自 NVIDIA + 定制引擎

| 平台 | 速度 | 引擎 |
|---|---|---|
| RTX 4060 8GB | 100.7 tok/s | Strata + 投机解码 |
| RTX 5060 Laptop | 189.3 t/s | Strata + Basalt（**单题峰值**非常态） |
| RTX 3070 Ti 8GB | 80+ tok/s | Zinc（Zig 写的专用引擎） |
| **RX 6700 XT 12GB** | **70 tok/s** | EMEANS 定制引擎 |
| **RX 6700 XT 12GB** | **2.4 tok/s** | 同一引擎的另一份实测 |

**同一张卡、同一类引擎，能差 30 倍。** RDNA2 在 Windows 上的 HIP 支持不稳定。

### ② 官方 llama.cpp 的 ROCm 包直接崩溃

下载 `llama-b13412-bin-win-rocm-10.0-x64.zip`：
```
llama-cli --list-devices  →  (none)
```

补上 missing DLL 后能识别设备，但**一分配显存就崩**：
```
ggml_backend_cuda_device_get_memory: cudaMemGetInfo failed (invalid argument)
exit code 0xC0000005 (access violation)
```

**必须从源码编译。** 这是 [TheRock Issue #9718](https://github.com/ROCm/TheRock/issues/9718) 记录的同款问题。

### ③ "8G 就能跑"省略了前提

Unsloth 官方的表是 **RAM + VRAM 合计**，不是显存需求：

| 量化 | RAM+VRAM 合计 |
|---|---|
| 2-bit | 12-16 GB |
| 3-bit | 17-19 GB |
| 4-bit | 21-25 GB |

真实门槛是「32GB 内存 + 8GB 显存」，**不是「8GB 显存就够」**。而且不调 `-ncmoe` 就只有 5 tok/s。

---

## 试过但无效的方案（别浪费时间）

| 方案 | 最好成绩 | 结论 |
|---|---|---|
| **`-ncmoe 12`（静态层分割）** | **35-39** | ✅ 最优 |
| `-cmoe --moe-cache-mib 4000` | 31.72 | 输 |
| `--moe-cache-fit` 自动 | 29.55 | 输 |
| `-ncmoe 2 --moe-cache-mib 3000` | 14.51 | 大输 |
| `--moe-cache-fit --fit-target 512` | 12.45 | 大输 |
| MTP 投机解码 draft=2 | 24.83 | 输 |
| 线程数 8/16 | 38.25 / 39.43 | 噪声 |
| `-fa off` | 34.62 | **必须开 FA** |

**专家缓存（"热专家在卡里跑"）在 12GB 卡上不成立。** 原因是专家搬运的 PCIe 成本 > CPU 就地计算。那套方案适合 24GB+ 显存。

`--moe-cache-fit` 的判断还是二元的（全上卡 或 全塞 CPU），没有"部分上卡+缓存"选项。源码在 `common/common.cpp` 的 `common_moe_cache_fit`。

---

## 附：Strata 官方引擎对照实测（2026-12-19）

上面第 ① 节提到「同一张卡、同一类引擎能差 30 倍」，但那是转述别人的数字。
这里补一份**在这张 RX 6700 XT 上、用官方 Strata 引擎跑出来的第一手数据**，给那张表一个本机参照。

> **不是推荐方案。** Strata 是官方闭源引擎，与本仓库"自编译 llama.cpp"的路线不同；实测结论是**它在 RDNA2 上并不更快，且资源独占严重**。列在这里只是为了回答"定制引擎到底能快多少"。

### 测试条件

| 项 | 值 |
|---|---|
| 引擎 | Strata Terminal `0.2.34`（engine `0.1.84-windows-x86_64-hip-rdna2`） |
| 模型 | Qwen4-35B-A3B **Compact**（`.strata` 格式，Q4 级，实下 15.3 GB） |
| 后端 | HIP（rdna2） |
| 参数 | `--vision off --mtp off --tune skip --kv int8` |
| 硬件 | 同本文（RX 6700 XT 12GB + 5900X + 32GB DDR4-2666） |

**注意**：Strata **不认标准 GGUF**，不能用本文主角 `UD-IQ2_XXS`。它必须下自己的 `.strata` 包（Compact / Balanced / Ultra 三档）。所以下面是 **Q4 级 vs 2-bit** 的对比，量化档位不同，仅供参考。

### 速度对比

| 指标 | **Strata Compact（Q4级）** | **llama.cpp + IQ2_XXS（本文方案）** |
|---|---|---|
| 短上下文 decode | 28–31 tok/s | **38.1 tok/s** |
| prefill | **540 tok/s** | 177 tok/s |
| 512K decode | **4.0 tok/s** | 15.88 tok/s |
| 加载（冷启动，读盘） | 13–14 s（437 MB/s） | 10 s |
| 加载（热启动，页缓存） | 3.1–3.4 s（2045 MB/s） | — |
| 显存占用 | **10.3–11.2 GB（锁死整卡）** | 约 8.7 GB（`-ncmoe 12`，CPU 分担） |

**结论：Strata decode 慢 20–25%，但 prefill 快 3 倍。** 短对话用 llama.cpp，喂长文档 Strata 有优势——如果等得起首字延迟的话（见下）。

### 首字延迟（TTFT）—— 本文没有的指标

流式请求逐 chunk 计时。**`TTFT ≈ prompt_tokens / 540`**，几乎全是 prefill 时间。

| 输入规模 | prompt tok | **TTFT** | decode tps |
|---|---|---|---|
| ~100 字符 | 94 | **1.33 s** | 27.8 |
| ~3,000 字符 | 1,714 | **3.40 s** | 30.7 |
| ~30,000 字符 | 16,803 | **31.0 s** | 31.4 |
| ~150,000 字符 | 83,862 | **154.7 s** | 26.5 |

**decode tps 与输入长度无关（27–31），但首字要等 `prompt/540` 秒。**
8 万 token 的输入，用户得先盯着空屏 **2.6 分钟**才开始出字。

### 512K：能跑，但慢到不可用

实测大海捞针（唯一事实埋在大段重复填充中间）：

| prompt tok | 占 512K | 耗时 | prefill | 是否答对 |
|---|---|---|---|---|
| 102,069 | 19% | 192 s | 531 tok/s | ✅ |
| 323,069 | 62% | 557 s | 580 tok/s | ✅ |
| **493,069** | **94%** | **941 s** | 524 tok/s | ✅ |

能回忆正确，但 **decode 掉到 4.0 tok/s**：KV 从 1.29 GiB 涨到 4.92 GiB，专家缓存从 5517 slots 被挤到 2367，命中率 95% → 74%。
**等完 15.7 分钟的首字，再以 4 tok/s 吐字，实际不可用。**

对比本文 llama.cpp 在 512K 的 15.88 tok/s——**本文方案在这个尺度上快 4 倍**。

### ⚠️ AMD 卡上无法运行时归还显存

Strata 有个 `POST /v1/vram` 可以在运行时把显存让给其他程序（设计用于"挂着让它待命，打游戏时让位"）。实测：

```
POST /v1/vram {"reserve_mib": 6000}
→ 422 "VRAM needs an engine started with --vram-elastic (NVIDIA GPU, --serve)"
```

**该功能仅 NVIDIA。** 在 RDNA2 上，Strata 一旦启动就锁死 10.3–11.2 GB，**没有任何办法在不停止进程的前提下释放**，空闲多久都不会自动卸载（源码 `serve\server.py:4739` 默认 `idle_unload_s = 0`，帮助原文 `default: never`）。

**这可能是「AMD 定制引擎数字差异巨大」的一部分原因**：配套的显存调度机制在 AMD 上不可用。

### ⚠️ 512K 超出模型原生训练上限

模型原生 256K。开 512K 时 Strata 的 `--plan` 声称会自动加 rope scaling，但**实际生成的启动参数里没有** `--rope-scaling`。引擎日志警告：

```
WARNING: --max-context 524288 is past the model's trained context of 262144
and no rope scaling is active: positions past it rotate by angles the model
never saw, and it can lose track there.
```

实测 493K 仍答对（单点回忆），但这是简单任务，**未验证复杂推理在 256K 以上是否可靠**。

对比：本文 llama.cpp 的 512K 是 `-c 524288` 直接分配 KV cache，未涉及 rope 外推。

### 一句话总结

| | 本文方案（llama.cpp 自编译） | Strata 官方引擎 |
|---|---|---|
| decode | **38 tok/s 更快** | 28–31 tok/s |
| prefill | 177 tok/s | **540 tok/s 快 3 倍** |
| 512K 可用性 | **15.88 tok/s 可用** | 4.0 tok/s 不可用 |
| 显存 | CPU 分担，约 8.7 GB | **锁死整卡 10.3 GB，AMD 无法让位** |
| 模型格式 | 任意 GGUF（可换量化） | 只能用它自己的 `.strata` |

**在 12GB 的 RDNA2 卡上，自编译 llama.cpp + `-ncmoe` 仍是更实用的选择。**

---

## 模型能力实测

### 智力测试 12/12 全对（每题跑 3 次）

计数、等比级数（分数）、递推数列、质数、行列式、水仙花数、说谎者逻辑等。

**注意**：复杂题需要 8000 token 预算，给 3000 会因思考未完成而返回空。

### MMLU-Pro：79.00%（200 题，seed=42，零样本）

| 学科 | 正确率 |
|---|---|
| 计算机科学 | **100%** (10/10) |
| 健康 | 87.5% |
| 商业 / 心理学 | 84.6% |
| 数学 | 84.2% |
| 化学 | 78.6% |
| 物理 | 77.3% |
| 工程 | 73.7% |
| **法律** | **58.3%** ← 最弱 |

**不能和官方榜直接比**：官方是 5-shot CoT + 全精度，这里是零样本 + 2-bit。第三方估算 MMLU-Pro 84.5%，这里低 5.5 个百分点，属于量化和测试方式的正常损失。

### 已知短板
- **法律/历史/哲学弱**（58-71%），需要大量背景知识
- **长上下文下容易"自信地错"**，和官方 FrontierCode 低分一致

---

## 自己编译

不需要（用上面的预编译版即可）。但如果要自己编，或者换其他 gfx103x 卡：

```powershell
# 1. TheRock SDK（gfx1031 支持）
#    https://nightly.repo.amd.com/rocm/whl-next/
#    必需: rocm-sdk-core, rocm-sdk-devel, rocm-sdk-libraries, rocm-sdk-device-gfx1031

# 2. VS Build Tools + Windows SDK（免管理员可装）

# 3. 编译（C 和 C++ 必须都用 clang，不能混 MSVC）
cmake -S llama.cpp -B build -G Ninja `
  -DGGML_HIP=ON -DGPU_TARGETS=gfx1031 `
  -DCMAKE_C_COMPILER=<rocm>/lib/llvm/bin/clang.exe `
  -DCMAKE_CXX_COMPILER=<rocm>/lib/llvm/bin/clang++.exe `
  -DCMAKE_C_FLAGS=--rocm-device-lib-path=<rocm>/lib/llvm/amdgcn/bitcode `
  -DCMAKE_CXX_FLAGS=--rocm-device-lib-path=<rocm>/lib/llvm/amdgcn/bitcode
cmake --build build --target llama-server --parallel 12
```

### 踩过的坑

| 坑 | 症状 | 解决 |
|---|---|---|
| SDK 缺 BLAS | `find_package(hipblas)` 失败 | 装 `rocm-sdk-libraries`（rocblas.dll 在这） |
| device lib 路径 | `cannot find ROCm device library` | `--rocm-device-lib-path=<rocm>/lib/llvm/amdgcn/bitcode` |
| CMake 不支持 HIP 语言 | Windows 强制 CXX=hipcc | 见 `ggml-hip/CMakeLists.txt:19` 注释 |
| 混用编译器 | `mixes Clang and MSVC` | C 和 C++ 都用 clang |
| 中文路径 | hipcc 参数损坏 | 全放 ASCII 路径 |
| PowerShell 变量 | `-DHIP_PATH=$core` 变字面量 | 用字符串拼接 |

---

## 硬件

| 部件 | 型号 | 规格 |
|---|---|---|
| GPU | AMD Radeon RX 6700 XT | gfx1031, 12GB, RDNA2, PCIe 4.0 |
| CPU | AMD Ryzen 9 5900X | 12C/24T |
| RAM | DDR4-2666 | 32 GB (2×16) |
| OS | Windows 11 | |
| AMD 驱动 | 32.0.21045.5002 | |

**一个未验证的改进点**：内存跑在 2666 MHz，5900X 支持 3200。MoE 有 12 层专家在 CPU 上算，吃内存带宽，开 DOCP/XMP 理论上能提 5-15%。**没测，需要进 BIOS。**

---

## 脚本

| 文件 | 用途 |
|---|---|
| [`scripts/bench-qwen4.ps1`](scripts/bench-qwen4.ps1) | `-ncmoe` 扫描测速 |
| [`scripts/measure_1pct_low.py`](scripts/measure_1pct_low.py) | 1% low 延迟分布 |
| [`scripts/mmlu-pro-eval.py`](scripts/mmlu-pro-eval.py) | MMLU-Pro 自动化评测（自动下不了数据集，需自己准备 parquet） |
| [`scripts/limit-scan.ps1`](scripts/limit-scan.ps1) | 上下文上限扫描 |
| [`scripts/load-test-512k.ps1`](scripts/load-test-512k.ps1) | 资源占用测量 |
| [`scripts/intelligence-test.py`](scripts/intelligence-test.py) | 12 题智力测试（程序化判分） |
| [`scripts/fit-target-test.ps1`](scripts/fit-target-test.ps1) | fit-target 实验 |
| [`scripts/moe-cache-test.ps1`](scripts/moe-cache-test.ps1) | 专家缓存对比 |
| [`scripts/measure-ttft.py`](scripts/measure-ttft.py) | **首字延迟（TTFT）/ decode / prefill 四档输入分段测量** |
| [`scripts/measure-ttft2.py`](scripts/measure-ttft2.py) | 区分「首个思考 token」与「首个正文 token」，对比 effort 设置 |

两个 `measure-ttft` 脚本默认打 `http://127.0.0.1:8080/v1`（Strata），换成你自己的端口和模型名即可用于 llama-server。

脚本里的路径是本机的，用前改成你自己的。

---

## 数据来源

- Unsloth 量化表：https://unsloth.ai/docs/models/qwen4
- TheRock GPU 支持：https://github.com/ROCm/TheRock/blob/main/SUPPORTED_GPUS.md
- Qwen4 官方 benchmark：https://huggingface.co/Qwen/Qwen4-35B-A3B
- Artificial Analysis：https://artificialanalysis.ai/models/qwen4-35b-a3b
- MMLU-Pro：https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro

## 许可

实测数据和脚本：MIT
预编译版遵循 llama.cpp 的 MIT + 捆绑的 ROCm 组件各自许可
Qwen4 模型：Apache 2.0（阿里）
