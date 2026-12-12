# Brilliance 的 RDNA3（gfx1100）Windows 移植

**语言：** [English](README-gfx1100.md) · 简体中文

[adamczhang/Brilliance](https://github.com/adamczhang/Brilliance) 的 fork。Brilliance 是
[Radiance](https://codeberg.org/StillDeadcode/radiance) 2.8.0 的 Windows 原生移植，上游只面向
RDNA4；这个分支让它在 **AMD RX 7900 XTX（gfx1100）** 上编译并跑起来。

上游发布的是 `gfx1201`（RDNA4）。这里包含在 RDNA3 上编译和运行所需的七处改动，以及一张 24 GB
单卡用这些改动实际能跑到什么程度。

## 本机实测

RX 7900 XTX 24 GB（gfx1100）、Ryzen 7 8845H、27.8 GB 内存、Windows 11 26H2、ROCm 10.2.0、
MSVC 14.50.35717。

| 项 | 值 |
|---|---|
| 模型 | `davetha/Qwen4-35B-A3B-Uncensored-Radiance-IQ4R-V4`，42,733,756,416 字节 |
| 上下文 | **409,600 token** |
| 加载 | **13.4 秒**（移植 host-SIMD 重排内核前是 51.9 秒） |
| 显存 | 21.95 GiB |
| 主机端 pinned 内存 | 6.88 GiB（其中 1.94 GiB 是 checkpoint slots） |
| 63.6K prompt 的 prefill | **4,503–4,590 tok/s**（TTFT 13.9–15.1 秒） |
| 63.6K prompt 的 decode | **150.2 tok/s** |
| 草稿接受率 | 87% |
| 重复 prompt 的 TTFT | **0.31 秒**（cache_n 67,584） |

冷缓存、`temperature 0`、单序列。其他长度的 prefill：951 token 时 5,956 tok/s、3,801 时 6,666、
5,553 时 5,883、30,826 时 5,423。（decode 那行是 draft-hybrid/f16 之前的数字；按 2026-12-11 的配置
的配置，16K decode 代码 176.9、散文 222.3——见下文「采纳的两项配置实验」。）

对交互式使用而言，prefix cache 是收益最大的一项：同一个 65K prompt 发两次，TTFT 分别是
15.09 秒和 0.31 秒，差 48 倍。这一项来自 `checkpoint-slots: 32`，**不是**来自 DRAM 层 —— 见下文
`prefix-cache-mib` 的说明。

作为参照，同款卡在 Linux 上跑 320K 上下文是 prefill 6,343 tok/s、decode 167 tok/s。本构建是
它的 74% / 91%，差距来自 PLE 表走磁盘、KV 翻页更频繁，以及 Windows 下的
`PAL_DISABLE_SDMA=1`。

## 改了什么

### 最关键的那一处

`libr3d/r3d_rows.cpp` 的 `rad_plugin_open()` 会读 `/sys/class/kfd/kfd/topology/nodes` 来判断
有没有 gfx11 显卡。Windows 没有 KFD 拓扑，`opendir()` 直接失败，于是这个库**拒绝了每一台机器**。
结果没有任何架构插件能认领 `qwen4exp`，启动停在这里：

```
E no architecture plugin claims 'qwen4exp'
```

现在它在 Windows 上直接返回 `RAD_OK`，把判断交给加载器的 `target_covers` —— 那个函数本来就会
拿每个库的 code object 去比对 HIP 枚举到的卡，所以纯 gfx12 的机器仍然不会加载这个库。

### libr3d 缺失的加载期重排内核

加载那个 40 GB 容器原本要 51.9 秒，几乎全花在标量跑的加载期权重重排上。
`kernelcommon/rad_iqr_layout.h` 由 `RAD_IQR_USE_HSIMD_PAR` 切换：libr4d 定义为 1，libr3d 定义为
0。于是 RDNA3 的重排只有约 0.3 GB/s，而同样的代码向量化后是约 1.6 GB/s —— 这既不是容量限制
也不是链路限制，只是上游从没把内核移植到 RDNA3。

修法是把 libr4d 的 `r4d_hsimd.{h,cpp}`、`r4d_hsimd_kernels.cpp`、`r4d_par.h` 复制进 libr3d 并改名为
`r3dh_*`，打开那个开关，再把 `rad_simd_level_objects` 接进 `libr3d/CMakeLists.txt`，让内核文件
像 libr4d 那样按 CPU 特性分级编译。算法本身没有任何改变：每一级都是精确的，与标量级逐位一致，
`tests/relayout_iqr_test.cpp` 和 `tests/relayout_parity_test.cpp` 会强制每一级来验证这一点。

**51.9 秒 → 13.4 秒**，显存不变，17×23 仍然答 391，说明落盘的字节与标量路径一致。剩下的
13.4 秒里约有 11 秒是 ngram 表的磁盘读取。

同一份报告里还有两项**故意没移植**：一是 `core/engine_load.cpp` 的 worker 上限
（`min(16u, hw - 2)` → `min(34u, hw - 2)`），在 16 线程的 CPU 上两种写法都得 14，只有超过 18
线程才有意义；二是 `PinRing::send` 的 SDMA 车道改动，那份报告自己记录为无收益。

一个编译注意点：服务运行期间 `libr3d.dll` 是被占用的，重新编译会在链接阶段失败并报
`failed to write output ... permission denied`，必须先停掉引擎。

### MSVC 14.50 的兼容性

锁定的工具集是 14.51，本机装的是 14.50.35717。

| 文件 | 改动 |
|---|---|
| `libavx/avx_common.h` | avx 内核用到 `std::max`、`std::min`、`std::fill_n`。14.50 的头文件不会间接引入 `<algorithm>`，导致九个源文件编译失败。在共享头里声明一次即可。 |
| `libr3d/CMakeLists.txt` | `r3d_selftest.cpp` 用到 POSIX 的 `sigaction`、`sincosf`、`dlfcn.h`。它是开发者工具而非插件的一部分，所以在 Windows 上跳过；`libr3d.dll` 不需要它就能编译。 |
| `libr3d/r3d_selftest.cpp` | `sincosf` 是 MSVC CRT 没有的 GNU 扩展；拆成两次调用结果相同。 |
| `tests/CMakeLists.txt` | `deepseek41_hip_test` 无条件依赖 `libr4d`，但 gfx1100 构建里没有 `libr4d`（该文件里其他所有 `libr4d` 依赖都用 `if(TARGET libr4d)` 保护着）。CMake 的 generate 阶段因此失败。 |
| `win/setup.ps1` | GPU 目标 `gfx1201` → `gfx1100`，以及 gfx1100 的 ROCm device wheel 的 SHA-256。 |

## 这张卡上的运行时要求

这些属于配置而非代码，但没有一项是显然的，而且漏掉任何一项都会直接启动失败。

**必须设 `HIP_VISIBLE_DEVICES=0`。** HIP 会把 780M 核显和独显一起看到，而 Windows 把 pinned
内存预算按它看到的每个设备去分：

```
this process may pin 4.58 GiB: the 13.15 GiB shared-memory budget / 2 device(s) - 2.00 GiB
```

两个设备都可见时 300K 上下文起不来 —— 光 KV 主机镜像就要 3.25 GiB（`kv-host-tokens` 必须覆盖
`max-model-len` + `max-num-batched-tokens`，不能为了塞进去而缩小）。隐藏核显后上限变成
**6.88 GiB**，400K 才能加载。桌面仍然跑在 780M 上：这个变量只改变 HIP 枚举到什么，不影响 WDDM。

**`ngram-warm: false`。** PLE n-gram 表是 19.07 GiB。加载时把它读进系统文件缓存会耗尽一台
27.8 GB 的机器，启动会停在 `memory-low`。

**`draft-depth: adaptive`，配 `num-speculative-tokens: 7`。** 这个数字是**上限**，不是固定深度：
引擎按每条序列的实测接受率和当步的实测成本，自己选得比它少。这一点重要，因为最优深度取决于
正在写的内容。引擎自己的设计说明写得很直接（`core/sched/draft.h`）：*"the best depth depends
on the text (deep on code and JSON, shallow on prose)"* —— 深度该按文本变，代码和 JSON 要深，
散文要浅。固定值只能照顾一半场景。

**`draft-suffix: on`，以及它要求的 `draft-window: fixed`。** 这里有**两个都叫 adaptive 的设置，
而引擎只拒绝其中一个**：`draft-window` 决定 kernel 声明的验证窗口尺寸，suffix 要求它固定
（suffix 把 `n_spec` 改成 `max(n_spec, suffix_max)`）；`draft-depth` 决定每一步投几个草稿，
仍然自适应。当成一个旋钮看，这个组合像是被禁止的 —— 引擎拒绝的只是 `draft-window: adaptive`。

`draft-suffix` 是主机侧构造的一步：序列最后 6 个 token 若在它自己的 prompt+输出里出现过，
就验证当时的后续内容，而不是用 draft head 猜。引擎标注它无损，本机各道门也同意。

用真实文件在本机实测，16K prompt、生成 256、热身一次后取三次中位数：

| 样本 | fixed(3) | adaptive | 提升 |
|---|---:|---:|---:|
| 技术文档（858K 字符） | 183.6 | **188.5** | +2.7% |
| C++ 源码（265K 字符） | 146.9 | **159.6** | +8.6% |
| 平均 | 165.2 | **174.0** | **+5.3%** |

代码样本提升最多，而这正是 adaptive 存在的意义。

上表是 `draft-suffix` 之前测的，比较的是两种深度、suffix 关着。加上
`draft-suffix: on` 与 `draft-depth: adaptive` 之后（五次取中位，本机长文档语料），
decode 相对原来的 `draft-window: adaptive`：

| 上下文 | 之前 | **之后** | 提升 |
|---|---:|---:|---:|
| 64K | 239.1 | **330.8** | **+38%** |
| 128K | 300.0 | **314.7** | +5% |
| 250K | 241 | **295.2** | +22% |
| 370K | 203 | **260.0** | **+28%** |
| 370K TTFT | 81.9 s | **74.7 s** | −8.8% |

各档 prefill 不变，`golden` 393/393/393，NIAH 27/27。suffix 步在文本自我重复处收益——
散文和代码都会重复；窗口固定不花代价，因为 `draft-depth` 仍在自适应。

`/stats` 显示它确实在动，不只是嘴上说：那几轮里 `draft_ceiling` 从 3 降到了 2，
`draft_positions` 给出的逐位置接受率在真实文本上是 95.2 / 72.1 / 69.9%，而在重复度高的合成
文本上是 99.1 / 80.4 / 74.0%。接受率低时它就少起草稿，不浪费注定被拒的那些。

投机本身在这台机器上很值：关掉是 115.7 tok/s，固定深度 1 是 177.8，提升 54%。prefill 不受
影响（各深度都是 5,653–5,745 tok/s），因为投机只作用于 decode。

关于工具调用，这里要说一句，因为流传很广：lcz.me/topic/3716 报告在 **2.6.0** 上深度 2 会让
工具调用的载荷输出词表碎片乱码（6/10 崩），并建议用深度 1。**这一点在 2.8.0 上复现不出来** ——
深度 3、两个工具、其中一个带 array 参数，`tool_calls` 10/10 正常，切到 adaptive 后 5/5 也正常。
可能是 2.7/2.8 修掉了，也可能是失败场景不同。如果这里真遇到了，先把 `draft-suffix` 关掉、
把深度降到 1 来隔离原因 —— 窗口现在本来就是 fixed，那个已经不是可动的旋钮了。

**`kv-cache-dtype: i8`。** bf16 在 24 GB 卡上把上下文限制在 125K 左右，而 i4r/i6r 把
`block_size` 钉死在 4，Qwen4 用的却是 `RAD_KV_BLOCK=16`。

**`PAL_DISABLE_SDMA=1`（默认值）没问题。** 这是 Brilliance 为了绕开
[rocm-systems#12571](https://github.com/ROCm/rocm-systems/issues/12571)（一个 RDNA4 的拷贝顺序
竞态）而设的。在本机 A/B 过：prefill 5,124 → 5,145 tok/s，decode 160.8 → 160.3，都在噪声内。
想重新测的话，`BRILLIANCE_SDMA=1` 可以关掉它。

### Windows 的内存记账，以及闲置 park 陷阱

在 Windows 上跑这个模型的开销，远比服务进程自己显示的「提交内存」要大；而且闲置一段时间后，
损失的还是真实物理内存。两个都是驱动侧行为，都是实测：

| 状态（服务在跑） | 可用内存 | 系统提交 |
|---|---:|---:|
| 刚加载完 | 7.7 GB | 48.7 GB |
| 闲置约 1.5 小时后 | **0.8 GB** | 49.2 GB |
| 停服务 | 14.8 GB | 18.9 GB |

- **提交账。** 停服务会释放约 30 GB 提交——而 radiance 进程私有字节总共才约 7 GB。
  经 WDDM 分配的每一 GB 显存都带一份主机侧、以页面文件为后盾的影子备份（Windows 固有，
  eGPU 上 BAR 重映射受限更是如此）。22 GB 显存就是约 22 GB 提交，加上 KV 镜像的 pinned
  部分，合计约 49 GB，对着 51.8 GB 的上限（27.8 GB 内存 + 24 GB 页面文件）。
  **页面文件如果比模型所需显存还小，服务根本起不来。**
- **park。** 驱动 32.0.23033.1002 会把闲置显存的内容拷进主机内存
  （[TheRock#7221](https://github.com/ROCm/rocm-systems/issues/7221)，
  32.0.32015.2008 / Adrenalin 26.9.2 已修）。7.7 GB 变 0.8 GB 就是它：约 7 GB 真实内存
  装着闲置显卡的备份，且因为页驻留在工作集里，页面文件几乎没被用到。两个缓解办法：
  升级驱动；或让卡保持忙碌——每几分钟一发 1-token 补全即可稳住可用内存
  （见本目录 `radiance-keepalive.ps1`）。
- **由此推出的测速纪律：** 新加载后背靠背测，每轮计时前先热卡。测到一半挂机一小时，
  测出来的是 park，不是引擎。

`radiance-keepalive.ps1` 就是那个缓解：普通用户计划任务（不需要管理员）每 5 分钟向服务
发一发 1-token 补全；服务没起时静默跳过；心跳历史追加在 `keepalive.log`。

### 全栈一次跑通：端到端参考表

i4r KV + xp 流水 + draft-hybrid + f16 快照。与上文 i8 串行曲线同一语料构造器、全新
nonce、**全部 `cache_n=0`**、1 热身 + 3 中位、`ignore_eos` 生成 256 token
（2026-12-11 20:08）：

| 实际 tok | TTFT | prefill tok/s | decode tok/s |
|---:|---:|---:|---:|
| 14,883 | 2.5 s | 6,066 | 215.4 |
| 62,099 | 10.6 s | 5,842 | **214.8** |
| 125,121 | 22.6 s | 5,532 | 191.6 |
| 250,040 | 50.3 s | 4,969 | 178.5 |
| 369,776 | 87.4 s | 4,233 | 189.7 |
| 385,269 | 93.0 s | 4,142 | 124.2 |

（上表是 i8 + shim + depth2 的同协议数据，留作位宽对比。本表 370K 读到 82.1s，而
fresh 引擎单测同长度是 75.2s——阶梯六档连跑，到 370K 时已有 16 发请求塑造了 KV 池，
这正是 i4r 调查里那个「引擎历史改变数字」的效应，不是回归。）

对比同日下午 i8 串行基线（同语料）：250K 87.4→48.2s（**−45%**）、370K 169.6→82.1（**−52%**）、
385K 181.5→87.5（**−52%**）；16K→385K 的 prefill 衰减从 −56% 压到 **−27%**。
400K 目标落在 385K 实长是分段密度估算偏差，照实记录。末两档 decode 偏低是长上下文
KV 翻页的必然（150–155），decode 峰值出现在 64K（226.7）——自适应投机窗在中等长度接受率最高。

**为什么长 prefill 中途 GPU 占用会「塌腰」**（实盘观察：任务管理器 Compute 0 先冲到
90%+，随后在一发长请求里近似线性地滑到 ~40%）：每层的 staging 拷贝时间随上下文增长，
每层计算时间不随上下文增长，深度 1 的流水于是把「等拷贝」变成了节奏本身。最顺手的
解法 `BRILLIANCE_SDMA=1` 已 A/B 并**否决**：TTFT 确实 −3%（47.1s），但三组 golden
有两组逐字节分歧——rocm-systems#12571 那族拷贝顺序隐患在 gfx1100 的这个后端上同样
存在，不是 gfx1201 专属。`PAL_DISABLE_SDMA=1` 保留，3% 让位给正确性。塌腰的真正
解法是二期的体积消灭（驻留映射 + 按选中换入），让尾部拷贝项消失，而不是排得更好。

## 编译

```powershell
cd <this repo>
powershell -ExecutionPolicy Bypass -File .\win\setup.ps1
powershell -ExecutionPolicy Bypass -File .\win\build.ps1 -Flavor hip
```

`setup.ps1` 会把锁定的工具链（Python、CMake、Ninja、带 gfx1100 device wheel 的 ROCm 10.2.0、
FFmpeg）拉进 `.toolchain/`。走代理的话先导出 `https_proxy` —— 脚本是调用 `curl` 下载的，
curl 认这个变量。

`-Flavor hip` 构建会产出 `build-win\hip\radiance_home\kernels\libr3d.dll`（38.67 MB）和
`architectures\qwen4exp_fp8.dll`，跑这个模型两个都需要。`-Flavor host`（`RAD_WITH_HIP=OFF`）
适合在没显卡时抓编译错误，但加载不了模型。

## 起服务

本次实测用的三个 `.bat` 和那份 YAML 都在
[`deploy/windows-launchers/`](deploy/windows-launchers/) —— 启动、停止、状态查询，以及每个设置
背后都有实测依据的配置。它们带着作者的绝对路径，换机器要改五行；那份 README 里列了出来。

核心配置，供参考：

```yaml
server:
  host: 127.0.0.1
  port: 8099
  radiance-home: <repo>/build-win/hip/radiance_home
memory:
  gpu-headroom-mib: 512
  host-headroom-mib: 2048
models:
  qwen4-unc:
    model: <path>/qwen4-35b-a3b-uncensored-iq4r-v4.rad
    kv-cache-dtype: i8
    max-model-len: 409600
    kv-host-tokens: 411648      # >= max-model-len + max-num-batched-tokens
    kv-resident: 65536
    num-speculative-tokens: 7
    draft-window: fixed
    draft-depth: adaptive
    draft-suffix: on
    ngram-placement: disk=<path>/ngram
    ngram-warm: false
    embedding-placement: vram
    vision-tower-placement: vram
    max-num-seqs: 1
    checkpoint-slots: 32
```

```powershell
$env:HIP_VISIBLE_DEVICES = '0'
.\build-win\hip\bin\radiance.exe --config <yaml>
```

然后访问 `http://127.0.0.1:8099/v1`。工具调用、reasoning 和 grammar 在这个引擎上都是真实可用的，
不像另外两个更轻量的本机后端。

### 长上下文检索实测（NIAH）：32K–256K 全部 27/27

把一句事实埋在一本真实中文小说的 10% / 50% / 90% 位置，每格跑 3 次，且每个 prompt
开头都带一个唯一 nonce，让 prefix cache 无法命中：

| 上下文 | 实际 token | 10% | 50% | 90% | TTFT |
|---|---:|---|---|---|---:|
| 32K | 31,759 | 3/3 | 3/3 | 3/3 | 6.1 秒 |
| 128K | 128,190 | 3/3 | 3/3 | 3/3 | 34.9 秒 |
| 256K | 256,696 | 3/3 | 3/3 | 3/3 | 95.5 秒 |

每次的 `cache_n` 都是 0，说明真的读了完整上下文，没有一次靠缓存蒙对。90% 位置和 10%
位置召回率一样，这个规模下没有出现「中间丢失」。

**但前两轮全错，失败过程比结论更有用。** 前两轮把事实写成小说自己语气的叙事句
（「库房账册记载，朱红柜子上的金属牌刻着编号…，这一条由管事人签字确认。」），问题也写得
很长。两次都变成了续写正文，而不是回答：

```
prompt 结尾：…祖国大陆政治的任何波动都
模型输出：  会不可避免地影响投资者对香港的信心…
```

它在补全被截断的句子，根本没读问题。真正有效的是把探针写成数据条目、问题只留两个字：

```
编号：ZK-4827-QM。          +          编号？
```

所以在这个引擎上做抽取式问答的规则是：**把事实写成记录而不是散文，并让 haystack 在
段落边界结束。** 让它答不出题的那个特性，正是它擅长续写的原因——写小说时你要的恰恰相反：
不加分隔、保持原文语气。

真正的瓶颈是 TTFT 而不是准确率：256K 要等 95.5 秒才出第一个字。所以分块仍然值得做，
但理由是不想每次等这么久，不是怕它读不到。

### 首轮之后采纳的两项配置实验（2026-12-11）

单变量，真实文件做 prompt（约 16K token；C++ 源码、技术 markdown），热身 1 次取 3 次中位数，
引擎自报指标：

| 变更 | 代码 decode | 散文 decode | 结论 |
|---|---:|---:|---|
| 基线（depth 3 + adaptive） | 167.8 | 181.7 | — |
| **+ `draft-hybrid: on`** | **176.9 (+5.4%)** | **209.6 (+15.4%)** | 采纳 |
| **+ `checkpoint-dtype: f16`**（叠加） | — | **222.3 (+6.0%)** | 采纳 |

`draft-hybrid`：在 MTP 草稿旁边并发验证 prompt 副本——序列末尾 8+ token 若在上下文更早处
出现过，这一步就验证那里的后续内容。官方 qwen4 profile 全都带它，本 README 早期版本漏了。
散文类负载收益最大。

`checkpoint-dtype: f16`：linear 状态快照从 f32 改 f16。单个快照 62.04→33.02 MiB，
checkpoint pinned 1.94→1.03 GiB，GPUpin 总计 6.47→5.54 GB——decode 反而更快，
prefix 命中 0.38 s 不变。

否决项：**`kv-resident: 131072`**。不带 host-pool 直接启动失败（1.78 GiB 缓存把专家挤掉
0.45 GiB，实测 `out of memory`）；带 `host-pool-mib: 1024`（注意这是 model 级键）能起来，
但多付 1.03 GiB 主机内存 + 0.3 GiB 显存，三档 decode 全部持平或更差
（prose 174.3 vs 181.7；128K 148.3 vs ~154）。**24 GB 卡的正确环大小就是 65536。**

测试中发现的两个键位置坑：`host-pool-mib` 写在 `memory:` 段会直接拒绝启动（必须模型级）；
本 README 更早版本的「深度必须 1」说法已在上文修正。

### 长上下文现状

当前投产配置（`draft-window: fixed`、`draft-depth: adaptive`、`draft-suffix: on`、上限 7；
409,600 token 窗口，分块 2048，专家全部驻留）。本机长文档语料，每档五次，取引擎自报口径：

| 实际 tok | TTFT | prefill tok/s | decode tok/s |
|---:|---:|---:|---:|
| 62,099 | 10.5 s | 5,900 | **364.1** |
| 125,121 | 22.3 s | 5,605 | **300.0** |
| 250,040 | 48.1 s | 5,198 | **295.2** |
| 369,773 | 81.9 s | 4,517 | **260.0** |

`golden` 393/393/393，NIAH 27/27，显存 22.05 GiB。

`draft-suffix` 要求验证窗口固定，读起来像是禁掉了自适应深度 —— 并没有：`draft-window` 与
`draft-depth` 是两个设置，被拒绝的只有前者。这一区分在 64K 上值约 38% 的 decode。

### 当时的诊断（2026-12-11，上限 3 时代的数字）

*保留作历史：这是 `draft-suffix`、KV 位宽阶梯与分块 4096 之前那一轮的测量状态。它的绝对数字
大约是上表的两倍；它记录的诊断过程仍然成立。*

400K 窗口 + 当时的栈（draft-hybrid + f16 快照 + adaptive 上限 3）。为了让投机接受率不掺水，
haystack 用约 59 万 token 的**互不重复**语料——技术 markdown（英文）、中文传记、C++ 源码——
按长度截断，绝不重复填充。每次调用全新 nonce 前缀，**全部 `cache_n = 0`**，热身 1 次弃用、
3 次取中位，生成 256 token（`ignore_eos`）：

400K 窗口 + 当时的栈（draft-hybrid + f16 快照 + adaptive 上限 3）。为了让投机接受率不掺水，
haystack 用约 59 万 token 的**互不重复**语料——技术 markdown（英文）、中文传记、C++ 源码——
按长度截断，绝不重复填充。每次调用全新 nonce 前缀，**全部 `cache_n = 0`**，热身 1 次弃用、
3 次取中位，生成 256 token（`ignore_eos`）：

| 实际 tok | TTFT | prefill tok/s | decode tok/s | decode 分布 | 位置接受率 |
|---:|---:|---:|---:|---|---|
| 250,050 | 92.0 s | 2,720 | **170.9** | 169.8–174.3 | 97/92/94% |
| 369,809 | 169.6 s | 2,181 | **159.3** | 140.6–163.6 | 87/81/95% |
| 385,296 | 181.5 s | 2,123 | **176.5** | 130.8–184.5 | 87/84/95% |

**形状比数字重要**：prefill 从 64K 到 256K 掉约 40%，之后**趋平**（最后 15K 只再 −2.7%）。
后续实验把嫌疑范围收得很死：

- `RADIANCE_KV_STAGE_TRACE=1`：一发 250K 请求要**重搬 157.2 GiB** KV（每个 2048-token
  分块都把全部已有历史推一遍，10 个注意力组合计约 10 KiB/token）——对分块数是平方级，
  与 t3654 在 Linux 上看到的形状相同。
- `BRILLIANCE_SDMA=1`（重新启用 SDMA 拷贝引擎）：**毫无差别**——两边 TTFT 都是 88.5s，
  搬运字节数一样。拷贝引擎不是墙。
- `max-num-batched-tokens: 4096`（把平方项减半）：**显存拒绝**——arena 变大连带把约
  1 GiB 专家挤到磁盘，启动直接 OOM。24 GB 卡上它和 400K 窗口不可共存。
  *2026-12-12 重开并结案：它能被启动起来（真正的分块上限是 `checkpoint-interval: 4096`，
  不是 buffer；再加一点 `host-pool-mib` 和更大的 pagefile），但实测**更慢**——被挤出显存的
  专家比更宽的分块更贵，64K decode 372 → 167。生产仍留在 2048。*
- `profile-ops: true` 跑 250K：设备算子合计 41.5s / 全程约 98s，配比健康——
  `gemm_nt_q` 8.9s、`moe_gemm_q` 8.4s、注意力 gate 量化 5.4s，而 `qsa_score` 只有
  **1.3s（3.2%）**。社区那个平方级索引器陷阱**不是**本机的病，2.8.0 的 libr3d 已经
  有好货。

结论：**本机的长 prompt prefill 约 60% 耗在主机侧**——每分块的 staging 同步、启动空隙、
单线程步务账，不是内核数学的问题。链路本身已经榨干：512 MiB 微基准（best of 3）实测
**pinned H2D 3.85 GB/s / D2H 3.81 / pageable 3.77**，约 USB4 v1（ASMedia ASM246x，
40 Gbps）PCIe 隧道实际上限 ~4.0 GB/s 的 96%。

**当晚这份账就在移植层修掉了**：`win/device/hipnative.cpp` 用纯 HIP 对象实现 xp/ride/
event-DMA 契约（每设备一条非阻塞拷贝流当队列、`hipEventRecord` 当 ride、
`hipStreamWaitEvent` 的调用时绑定当序约束），`BRILLIANCE_KVPIPE` 门控、启动脚本默认开。
门关时 `rad_xp_supported` 返回 0，所有消费者看到的仍是旧后端。同二进制、同语料、
背靠背两态（1 热身 + 3 中位、每次新 nonce、`cache_n=0`、9552 次移交 0 次回退）：

| 档位 | TTFT off → on | prefill off → on | decode |
|---|---|---|---|
| 16K 代码 | 2.6 → 2.5 s | 5,643 → 5,883 (+4%) | 174.8 → 175.5 |
| 16K md | 2.7 → 2.6 s | 5,638 → 5,902 (+5%) | 258.8 → 254.3 |
| 128K md | 35.3 → **26.5 s (−25%)** | 3,672 → **4,884 (+33%)** | 194.6 → 189.7 |
| 256K 混合 | 87.4 → **67.0 s (−23%)** | 2,784 → **3,634 (+31%)** | 180.0 → 179.0 |

先证正确再谈速度：三组 32K golden prompt 在 temp=0 下输出逐字节一致（排序错必读到
上层残字、输出流利垃圾——一致性就是序正确性的证明），门控下 NIAH 9/9。链路利用率
48% → 65%；剩下的残差来自上游契约硬编码的每 Ctx 单层在途流水，以及 157.2 GiB（=168.8 GB）÷ 3.85
≈ 43.8s 的线路底线。真正消灭平方**体积**要靠 Strata 式的驻留映射 + 按需 resolve，
记录在 `docs-xp-shim-plan.md` 二期里。此前说「解法在上游」的部分，自 2026-12-11 起
住在我们分支里。本机侧剩下的
杠杆只有换平台（x16、Linux、真正的 SDMA）。Windows 移植能便宜修的东西，现在已经全修完了。

### 当晚续集：KV 位宽阶梯（256K 再 67 → 51 s）

线路底线是体积，体积就是每 token 字节数，于是阶梯走过了单纯的重叠：
`i8 → i6r → i4r` 三档在 409,600 窗口下**全部能起**（2.7 之前「i4r/i6r 要求 bs4 而
Qwen4 用 bs16」的旧论断已过期——2.8.0 的注意力组就是 bs4，流式 trace 里明摆着）。
同一二进制、门控开、1 热身 + 3 中位、全新 nonce：

| KV 位宽 | 页（4 tok） | 256K TTFT | decode | pinned 镜像 | 质量门 |
|---|---:|---:|---:|---:|---|
| i8 | 44.34 KiB | 67.0 s | 179 | 4.33 GiB | golden 逐字节一致 |
| i6r | 33.34 KiB | 56.8 s | 178.8 | 3.26 GiB | NIAH 18/18 |
| **i4r** | **22.34 KiB** | **51.2 s** | **179.1** | **2.19 GiB** | **NIAH 27/27（32K/128K/256K，cache 全零），工具调用干净，chat 语感正常，算术过关** |

### i4r 曾因非确定性撤回，现已修复（2026-12-12）
撤回时的谨慎是对的，但归因错了。真正的缺陷：同一个 token 的 K/V 在两种 prefill 几何下
不是位相同的（attention 的 tile 划分不同），Walsh-Hadamard 旋转把一个 ulp 摊到全部 256 个
分量上，4-bit 的 code 边界就把它变成了不同的 code——干净引擎 349 字符，长请求搅动池子后
393 字符。i8 从不出现，因为 8-bit 步长吞掉了那个 ulp。两处修复都在真正执行的 device 路径上
（`libr3d` 的 `r3d_i4r::quant`；host 参考实现同步修改，保证两条路径写出的字节一致）：

1. 量化前把旋转后的 head 舍入到 bf16——head 自身精度远低于 4 bit 能承载的上限，舍入不损失
   格式能力，却能在半个 ulp 尺度上抹平上游差异，使 code 不再落在边界上；
2. scale 搜索加迟滞——候选必须比现任误差小 0.5% 以上才替换，平局无法翻盘，
   也就不会连带换掉整行的 code。

在原本必翻车的条件下验证（同前缀 250K 搅动，即复用前段块）：10/10、8/8、以及
64K/128K/250K 三种搅动各 3 次，输出全部相同；NIAH 27/27 且 `cache_n` 全程为 0；
**256K TTFT 46.8s vs i8+shim+depth2 的 61.8s（+24.3%），370K 75.2s vs 117.8s（+36.1%）**；
显存 21.66 GiB（比 i8 还小）。**i4r 现在是生产默认。**
还有一个教训值得记下：`libr3d` 自当天早上起就没被 ninja 重编过（头文件依赖没被跟踪），
所以早先「splits=1 无效」的结论是在未打补丁的二进制上测出来的。

当晚采纳 **i4r**——**几分钟后即撤回**：同一 prompt 在同一引擎内 temp=0 连发三次，
i4r 给出 349/393/349，i6r（关掉 draft-hybrid）给出 392/393/392，而 i8 是
393/393/393。**旋转量化内核不是逐次确定的**——对 agent 场景一票否决（同一请求写出
不同文件）。生产回到 i8，位宽阶梯冻结，直到 libr3d 旋转量化确定性修好为止。两处连带
更正（在各自段落已标注）：下文 SDMA 否决是在 i4r 噪声下测的，判决重新打开；golden 方法论
本身——跨会话/跨驱动的字节漂移是合法的批几何效应，门禁必须是「同会话重复稳定 + 语义
等价」，不能背字节串。上表速度数字仍成立（那是 i4r 实测；i8+shim 在 256K 是 67.0s）；
同为 i8 口径对下午串行基线的累计提升是 −23%。物理段的 i4r 账（wire 底线 21.7s、
算力受限）保留为位宽恢复后的目标态；i8 下 wire 底线回到 43.8s，仍是链路受限。

物理位置也因此挪了（采纳后直测单发 256K）：体积 **77.9 GiB**、TTFT 47.9s、平均 1.74
GB/s = 上限的 **45%**——这个 45% 是健康的：底线现在是 max(算力 41.5s, 线路 83.6GB÷3.85
≈ 21.7s) + 同步税 ≈ 46s，实测 47.9s 只差 4%。**prefill 已从「链路受限」跨进
「算力受限」**，闲置的一半链路是余量不是浪费。
位宽阶梯到此为止（fp8 同宽无增益）；
剩下的软件项是深度 2 流水（残余同步税 ~6s，可用实测 −3% decode 的 ring→32768 置换作经费）
与二期驻留映射。值得念出声的一句：256K 档这台单卡 Windows eGPU 已经跑赢社区双卡 TP2
参照（t3769：340K TTFT 71s，内置槽，Linux）——下午还是 87.4s，睡前 47.9s。

与社区同 GPU 参照对比（他们是 Linux 内置插槽；他们生成 128 token、本机 256，decode 口径
统一地偏乐观几个百分点）：

| | 本机（Win，eGPU，单卡） | t3654 单卡（Linux 2.7.0） | t3769（Linux TP2，同无审权重） |
|---|---:|---:|---:|
| prefill（长） | 2,123 @385K | 5,765 @301K | 4,744 @344K |
| 满窗 TTFT | 181.5 s | — | 71 s @340K |
| decode（300K+） | **176.5 @385K** | 158.9 @301K | 150.6 @344K |
| 短 decode | **222 @16K 散文** | 197–204 @4–13K | 197.6 @8K |
| 加载 | **13.1 s** | — | 72–110 s |

单卡 Windows 在 decode 上赢了所有社区参照——包括上下文还少 40K 的双卡 TP2；而长上下文
prefill 大约只有对方一半。这个模式与链路一致：内置插槽主机↔显存约 20 GB/s，这台 USB4
eGPU 实测 3.85 GB/s，超过 64K 显存环后每个 token 都要过这座桥。`max-num-seqs: 1` 的取舍同样
可见：t3769 四路聚合 538 tok/s（t3654 约 480-500），代价是窗口封顶 344K；本机守住了
409,600。

### 两个缓存键，以及其中一个为什么不存在

`checkpoint-slots: 32` 是让 prefix cache 在这里生效的关键，它值那 1.94 GiB 的 pinned 内存。
Qwen4 是 30 层 linear attention 加 10 层 full attention；linear attention 的状态没有可复用的 KV
块，所以没有快照的话，"命中"仍然要从第 0 个 token 重新 prefill。本机实测：同一个 65,137 token
的 prompt 发两次，TTFT 是 **15.09 秒，然后 0.31 秒**（`cache_n 67,584`）。

千万别留成 `auto`。在 Qwen4 上 auto 可能选 320 slots / 19.8 GiB，会触发 KFD 逐出 GPU 队列，
让 decode 停顿几十秒（lcz.me/post/39429 有记录）。

`prefix-cache-mib` 是**故意不设**的。它是被逐出的 prefix 块降级到的 DRAM 层，而流式 KV 组没有
这么一层：`kv-host-tokens: 411648` 让 KV 的行本身就是主机端的 pinned 镜像、按 block id 寻址，
没有任何东西可以被降级。引擎启动时会说明这一点并关掉该层：

```
I a streamed KV group has no host cache: --prefix-cache-mib 6144 is off,
  since no entry holding the group could be demoted
I kv tiers: off (no --prefix-cache-mib)
```

设了也无害，只是不起作用。想让它有意义只有一条路：停止 KV 流式 —— 把 `kv-host-tokens` 压到
`max-model-len` 以下 —— 那会把上下文压到远低于 400K。这个交换不值得。

注意上面那两个 placement 键不是可选项。不设的话会解析成 `auto`，也就是选 `ram`，把 970 MiB
的词嵌入和 852 MiB 的视觉塔 pin 在主机内存里，跟 KV 镜像抢那 6.88 GiB 的 pin 预算。设成 `vram`
之后，显存从 20.17 涨到 21.95 GiB，pin 预算就腾出来了。

## 上游

这个 fork 跟踪 `adamczhang/Brilliance`。克隆后 `git remote -v` 会看到 `origin`（这个 fork）和
`upstream`（原仓库）。这里的改动是 `main` 上的本地提交，不是 PR —— 上游面向 RDNA4，没有条件
测试 gfx1100。
