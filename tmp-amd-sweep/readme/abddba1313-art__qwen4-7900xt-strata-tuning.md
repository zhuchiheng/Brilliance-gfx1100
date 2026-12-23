# Qwen4-35B-A3B 在 RX 7900 XT（gfx1100）上的 Strata 提速配方



> **Strata 0.1.73 on AMD RX 7900 XT (gfx1100, Windows HIP)** — **4,700 tok/s @ 47K prefill**（`--kv int8`，generate 口径）、**157 tok/s decode**（47K 合成 prompt）/ **178.9 tok/s**（真实 prompt，MTP spec 4）；fused FP16 tensor-core experts for IQ3_XXS/IQ3_S/IQ2_XXS/IQ2_XS；hipBLASLt tuning table；operator-level golden tests。已含 2026-12-11 的 KV/编译器轮。



本机实测（Windows 11 + ROCm 10.2 wheel + Strata 0.1.73 q4_lite / PR #7774 树）：

> 从上游 issue [Niko1221/Strata#9571](https://github.com/Niko1221/Strata/issues/9571#issuecomment-7669639503)（RX 7900 XTX 跑 Balanced 只有 5–7 tok/s）过来的话，直接看文末「别人的 7900 XTX 跑 Balanced 只有 5–7 tok/s」那节：机制在 `q4_kv_elastic.cu`、解药是 `--vram-reserve 3000`。



## 按长度分档的现役数字（本机 2026-12-11，`--kv int8` + DOWN_IQ + MTP spec 4 + clang 24）

> 本表是速度口径；记忆质量（用 longctx-proxy 实测）见[下一节「记忆质量」](#记忆质量用-longctx-proxy-实测的基线2026-12-19-补)。



| prompt 长度 | prefill | decode（MTP spec 4） | 口径 |

|---|---:|---:|---|

| 16K | 4,733 tok/s | 175.7 tok/s | generate，4 轮 |

| 47K | **4,670–4,708 tok/s** | 157.2 tok/s（合成）/ 178.9（真实） | generate，多轮 |

| 503K | 3,839 tok/s | 145.4 tok/s | generate，2 轮 |

| 5K / 24K / 115K | 见下表旧值 | — | 未用 int8 KV 重测 |



> **2026-12-11 起口径变了**：`--kv k8v4` 已换 `--kv int8`（prefill +5.4%、decode 持平、KLD 0.0203→0.00135 好 15 倍），

> `STRATA_PF_DOWN_IQ` 默认开（+10.2%，KLD 0.0011），编译器固定 clang 24（clang 21 慢 27.3%）。

> 下表是 **k8v4 时代的旧值**，只作历史对照，不要再引用成"现役"：



| prompt 长度 | prefill（k8v4，旧） | decode（旧） |

|---|---:|---:|

| 5K | 4,126 tok/s | 195.0 tok/s |

| 24K | 4,272 tok/s | 179.0 tok/s |

| 47K | 4,334 tok/s | 180.0 tok/s |

| 115K | 4,173 tok/s | 165.0 tok/s |

| 503K | 3,546 tok/s | 133.9 tok/s |



> 47K 与 503K 的差异来自 KV 编码（k8v4 的 V 侧要 Hadamard 旋转 + q4_0 解包，int8 是码 + 每 64 值一个 fp16 scale，解包更便宜）。

> **2026-12-16 又加了两个 env 开关（已上线）**：`STRATA_QSA_ROWS=1`（decode 窗口 −1.32%，exact）与 `STRATA_HIP_WMMA=1`（47K prefill 4,051→4,856 tok/s，+19.9%；decode/接受率不变）。详见文末「2026-12-16 这一轮」。

### 2026-12-13 复测：Swift-Qwen4-35B-A3B IQ3_S（512K 配置，干净启动）

`--max-context 524288 --kv int8 --kv-resident 32768 --prefill 32000`、MTP spec 4、engram Q8_0，五档全部 `cache_n=0`（真 prefill，无前缀命中）：

| prompt tokens | prefill | decode | KV 流命中率 |
|---:|---:|---:|---:|
| 15,327 | 4,487.9 tok/s | 158.7 tok/s | 88.9% |
| 45,323 | **4,588.1 tok/s** | 157.3 tok/s | 86.3% |
| 45,366（二轮） | 4,562.5 tok/s | 158.8 tok/s | 85.4% |
| 126,601 | 4,472.5 tok/s | 151.7 tok/s | 83.7% |
| 253,903 | 4,108.9 tok/s | 152.9 tok/s | 80.2% |

**这 36% 不是引擎状态，是功耗墙**（2026-12-13 更正，此前归因为"疲劳"是错的）。按进程启动时间对齐日志：

| 进程启动 | 48K prompt 的 prefill |
|---|---:|
| 08:42:21 | 3,373.2 tok/s |
| 08:43:42 | 3,359.4 tok/s |
| 09:08:34 | 1,667.1 tok/s |
| 10:14:53（改功耗墙之后） | 4,588.1 / 4,562.5 tok/s |
| 10:20:09（冷启动复测） | 4,592.2 tok/s |
| 18:22:39（冷启动复测） | 4,542.1 / 4,532.4 / 4,525.4 tok/s |

分界落在 09:08 与 10:14 之间：之前是默认功耗墙（300W），之后是 **400W / 核心 3000 / 显存 2650**。
4,588 / 3,373 = **+36%**，与实测口径一致。三次冷启动 + 两次重启排除了"预热/疲劳"假说；各进程 VRAM 余量 1,989–2,184 MiB，与速度无对应趋势。

两个仍然成立的观察：

- 256K 那一轮 decode 只有 119.6（对照 152.9），KV 命中 80.2%、97 MiB 走 RAM —— 长上下文挤压专家缓存是真的，但它解释 decode 波动，不解释这 36%；
- prefill 是 compute-bound，核心频率能吃到接近线性的收益；decode 访存受限，所以 400W 之后 decode 仍在 147–199 之间抖。





五个真正有效的改动，按收益排序（第 0 条是 2026-12-11 新增，本轮最大的一块）：



0. **IQ2/IQ3 的 down 接进融合核（`STRATA_PF_DOWN_IQ`，默认开）**：本 GSQ-RCO pack 的 down 是 IQ2_XS/IQ3_XXS/IQ3_S/IQ2_S，

   原先不在 `h11p_takes_pair` 名单里，整层掉到「反量化 + FP16 GEMM」；放路后 dequant 相 638 → 0 ms，

   **47K prefill +10.2%**，teacher-forced KLD mean 0.001119（比已上线的 int8 KV 还低）、top-1 8/8。

   根因是一行子块映射（`GU256`），详见 [docs](#文档)。





1. **prompt 注意力走 WMMA（`patches/0004`，本版新增）**：现役 `--kv k8v4` 被快速核的守卫拒掉，回退 FP32 逐 cell 内核；

   给它加上 q4_0 V 支持后 qsa attention 3,400 → 1,502 ms，**47K prefill +24%**，decode 不变。[→ 11](#11-prompt-注意力的-q4_0-v)

2. **hipBLASLt 调优表补 Qwen4 形状**：47K prefill +30.6%，decode +5.7%。[→ 1](#1-hipblaslt-表)

3. **DFlash2 草稿器移植**：46.9K decode +22.5%（151.4 → 185.5）。[→ 2](#2-dflash2)

4. **prefill 块输入 taps 修正**（`patches/0001`）：`--draft-tap block-input` 时 prompt 侧 taps 语义与 pack 对齐。[→ 3](#3-prefill-块输入-taps)



> **更正（2026-12-11）**：早前记的「DFlash2 在自编 PR #7774 树上接受率 0」在现役生产树上**不复现** ——

> 实测 code 档接受 24.2% / 38.9% / 57.9%（短中文 / 混合 / 代码），速度 139.8 / 185.5 / 236.8 tok/s。

> 真正的分工是**按内容类型**：代码类用 DFlash2（+32% vs MTP），叙述类用 MTP（DFlash2 在那类内容上只有 28–30%，

> 比 MTP 慢 8%）。详见 [docs/2026-12-11-drafter-selection.md](docs/2026-12-11-drafter-selection.md)。



无效方向也全部记录在[第 9 节](#9-实测无效的方向别浪费时间)，包括 4070 仓库 512K 补丁、`--lookup-chain`、分层连读、Q8 草稿、降温采样。



> **2026-12-09 补充（务必先读第 12 节）**：本页顶部的数字都来自现役生产 exe（`0.1.73`，12-07 构建）。

> 照下面步骤**自己从公开 PR #7774 重编**时，缺三个必需修正（#7835 / PLE 行数 / IQ2 down），

> 且 q4_0-V 注意力补丁有一个"scale 可为负"的 bug；补齐后核级通过（k8v4 3.34×），但端到端仍不能与生产 exe 对齐。

> 细节与证据见[第 12 节](#12-自建-pr-7774-树的必修项2026-12-09)。


## 记忆质量：用 longctx-proxy 实测的基线（2026-12-19 补）



速度之外的第二个维度：**模型到底还记得多少**。用 [longctx-proxy](https://github.com/abddba1313-art/longctx-proxy)（只开监测、不压缩）测出来的本机数据：



| 模型 | 锚点数 | 回声 | 回声率 | 轮数 |

|---|---:|---:|---:|---:|

| qwen4-35b-a3b-q4km | 6,228 | 98 | **1.6%** | 269 |

| qwen4-max-preview | 4,934 | 330 | 6.7% | 264 |

| qwen3.8-flash | 2,577 | 183 | 7.1% | 218 |

| swift-1.5-iq3_xxs | 1,907 | 181 | 9.5% | 327 |



> 口径：2026-12-06 全量 `kpi.jsonl`，anchor-weighted echo rate（检查点锚点在回答中逐字/实体命中的比例）。另一组 2026-12-03 GUI 抽样（swift 9% / qwen3.8-flash 10% / qwen4-max-preview 4%）口径不同，不要与上表并排引用。数字抄自 longctx-proxy README「Measured baselines」节（2026-12-19）。



**怎么给调优 A/B 补上记忆这一列**：压缩关掉、监测开着，客户端指向 `127.0.0.1:8082`；上下文从 8K 起逐倍加长（16K / 32K / 64K…）埋入关键事实再问回来，得到该配置的回声 / 探针曲线。**每次引擎改动（KV 编码、注意力开关、草稿权重）后用同一剧本重跑，曲线左移就是退化。** 全表统一约定：没跑过记忆测的配置写「—（未测）」，不填估计值。



> 注意：echo ≠ recall（模型可能记得但不复述）；这条线是便宜的被动信号，盲区用探针和 `audit_recall.py` 离线审计（longctx-proxy 自带）补。



## 环境



| 项 | 值 |

|---|---|

| GPU | RX 7900 XT 20 GB（gfx1100，WDDM） |

| CPU / RAM | Ryzen 9 7945HX / 64 GB DDR5-5600 |

| 系统 | Windows 11 Pro 26300 |

| 引擎 | Strata 0.1.73 `q4_lite`（qwen4exp，PR #7774 树，commit 18d4670 基线） |

| ROCm | TheRock **10.2.0a20261022**（clang 24；该版本已从 nightly 下架，本地四份 wheel 是唯一副本） |

| 工具链 | 只能 clang **24**（clang 21 实测慢 27.3%）→ [工具链](#工具链2026-12-11-定案) |

| 模型 | Qwen4-35B-A3B GSQ-RCO IQ3_XXS，hidden 2048，40 层 trunk + 256 专家/层（10,240 个，11.28 GiB 全驻显存） |

| 草稿 | MTP 自建（`--mtp`，498 MB，`--spec 4`）；上一版为 DFlash2 q4_0-selq4（222 MB） |



## 工具链（2026-12-11 定案）



| 项 | 值 |

|---|---|

| 编译器 | **clang 24**（`amdclang-24`，TheRock `10.2.0a20261022`）——唯一有效版本 |

| 运行时 | core / devel / device-gfx1100 / libraries 四件套（合计约 1.44 GB） |

| 构建脚本 | `build-pr7774-tr24.bat`（`-DSTRATA_GEOMETRY=q4_lite`、gfx1100、clang-cl 三语言统一） |

| 备选（不推荐） | clang 21（ROCm 7.2）：能编能跑，但慢 27.3% 且数值更差 |



三条实测结论：



1. **clang 21 慢 27.3%**。同源码、同几何、同 47K ids，两轮：clang 24 = **4,705.7 / 4,710.8**，clang 21 = **3,434.9 / 3,408.3**。

   而且 clang 21 的 `Q6_K` 头 GEMV 的 logits 差 **5.195**（clang 24 是 0.36）——又慢又不准。

2. **clang 24 是天花板**。nightly 现在只保留 `10.4.0a20261207~10`，把 wheel 解开看里面仍是 `_rocm_sdk_core/lib/llvm/bin/amdclang-24.exe`（HIP 7.18）。

   也就是说换 ROCm 版本不会换编译器，没有更高的可试。

3. **`10.2.0a20261022` 已从 nightly 下架**（页面上搜不到了）。本地那四份 wheel 是现存唯一副本，删了就得等上游重新发，或者退回慢 27% 的 clang 21。



当前可下载的版本（实测全部 200）：



```bash

BASE=https://nightly.repo.amd.com/rocm/whl-next

V=10.4.0a20261210

curl -L -O $BASE/rocm-sdk-core/rocm_sdk_core-$V-py3-none-win_amd64.whl                      # 872 MB，含 clang

curl -L -O $BASE/rocm-sdk-devel/rocm_sdk_devel-$V-py3-none-win_amd64.whl                    # 250 MB，cmake + hip 头/导入库

curl -L -O $BASE/rocm-sdk-device-gfx1100/rocm_sdk_device_gfx1100-$V-py3-none-win_amd64.whl  # 232 MB，gfx1100 bitcode

curl -L -O $BASE/rocm-sdk-libraries/rocm_sdk_libraries-$V-py3-none-win_amd64.whl            # 137 MB，rocBLAS/hipBLASLt

```



> 实测下载速度约 **0.9 MB/s**（872 MB 的 core 用了 16 分钟），四件套预留半小时。



两个坑（都实际踩到过）：



- **clang 21 编出的 exe 不能直接用 TheRock 的 DLL**：报 `rocBLAS error ... hipErrorInvalidDeviceFunction:98` 加

  `cublasGemmEx: cuBLAS status 6`。要建自包含目录：exe + ROCm 7.2 的 19 个 DLL + `rocblas` / `hipblaslt` 两个 junction。

- **47K 的 A/B 必须带 `STRATA_HIPBLASLT_TUNING`**，漏了就是 cuBLAS status 6、那一臂直接不出数；

  第一次跑漏掉时只看到 clang 21 的 3,412，差点把「clang 21 慢 27%」写成错误结论。



## 1. hipBLASLt 表



**问题有两层，缺一层都不生效：**



1. 引擎包的 `rocm/bin/hipblaslt/library/` 只有 `gfx1100/` 子目录，缺根目录的 kernel 文件，hipBLASLt 加载 kernel 报

   `Kernels.so-000-gfx1100[-xnack±].hsaco file not found`，然后**静默回落** rocBLAS。

2. 原表 `gfx1100-hipblaslt-100500.txt` 32 行全是 hidden 2560（Inkling-2-Mini）的形状；Qwen4 是 hidden 2048/8192，

   一行都没有。



**修法**（只增文件，不改引擎包）：



```bash

# 1) kernel 文件补到 library 根，并给 xnack 变体建别名

cp library/gfx1100/* library/

ln -s Kernels.so-000-gfx1100.hsaco Kernels.so-000-gfx1100-xnack+.hsaco   # Windows 用 copy

ln -s Kernels.so-000-gfx1100.hsaco Kernels.so-000-gfx1100-xnack-.hsaco

# 2) 换表

set STRATA_HIPBLASLT_TUNING=<repo>\hipblaslt\gfx1100-hipblaslt-100500.txt

```



表在本仓库 `hipblaslt/gfx1100-hipblaslt-100500.txt`，64 行（32 旧 + 32 个 Qwen4 形状：bf16 10 形状 × t=8192/16000/32000，f16 2 形状 × t=64）。



**实测**（同一 47K 合成 prompt、同配置、冷启动）：



| 口径 | 改前 | 改后 | 变化 |

|---|---:|---:|---:|

| serve 47,141 tok prefill | 2,962.2 tok/s | 3,868.9 tok/s | **+30.6%** |

| R2 64 token decode | 150.6 tok/s | 159.2 tok/s | +5.7% |

| 直跑 46,999 tok prefill | 2,985.6 tok/s | 3,950.8 tok/s | +32.3% |



自建表的方法：`tune_hipblaslt` 目标（`patches/0002` 修了 Windows 链接和 regex 依赖），

用 `STRATA_HIPBLASLT_VERBOSE=1` 跑真实 prompt 抓到 fallback 形状列表，再逐形状扫 t 桶。

本机单形状 Lt vs rocBLAS 是 1.55×–19.5×（N=2048 K=2048 T=8192 样板 6.5 ms → 2.16 ms）。



**上游验证（2026-12-16，ppkrol / Strata 维护者）**：在第二台 RX 7900 XTX（Win11，hipBLASLt 1.5.0/100500，`libhipblaslt.dll` 取自 0.1.75.1，另一个 1.5.0 构建）跑通：表里所有 solution id（1034–1036、2104）被接受，`STRATA_HIPBLASLT_VERBOSE=1` 对 8K prompt 的 GEMM 显示 `launches=18720 fallbacks=0`；greedy output ids 与无表逐 token 一致（128 tokens，plain + spec）。他把 PR #9769 的 30 行（与我们的 32 行形状零重叠）合进 shipped 32 行表 → **62 行**，gfx11 上自动加载（shipped 单独测 = 无表）。两轮交替、median of 3、每轮新起引擎：prompt 2048 1,622/1,572 → 2,262/2,113（+34–40%），8192 2,583/2,520 → 3,506/3,382，27K/54K 3,129/3,150 → 4,256/4,295（+36%）；decode plain 92.8/90.0 → 92.7/90.3、spec 220.2/211.6 → 218.4/210.5（持平）。三套形状（shipped 32 + PR 30 + 本仓库 32）零重叠，合计可成 94 行表。原帖：PR #9769 comment 7774201229；我们的回帖 7774383244。

**更多独立复现（2026-12-17）**：
- **rabbit718**（comment 7790251290）：Win11 / RX 7900 XTX / ROCm 10.2 / Strata 0.2.33（engine 0.1.83）/ Qwen4-35B-A3B Q4_K_M（Unsloth UD，`--prefill 7500`）/ Q8_0 PLE；
  把 shipped 32 + 本仓库 32 + PR #9769 的 30 **合并成 94 行**（按 dtype/M/K/N/T 去重）→ prompt **2,600–2,700 → 4,175 tok/s（+55–60%）**，decode 不变，greedy 一致。
  他注：Windows 上 f16 行只在 T 1–63 生效（prompt 的 f16 GEMM 走 WMMA 路径），prompt 收益来自 bf16 行；#9973 的表是 100202（ROCm 7.2.x），在 10.2 运行时直接被拒。
- **ppkrol**（comment 7778381889）：引擎按「最近 T」选行、无距离上限；`--prefill 4096` 时 T 8192/16000/32000 的 bf16 行不会被选（我们是 `--prefill 32000` 才吃到那 30.6%）；f16 T=64 与 T=63 同 solution id 2104 → 同 kernel。
- 合并表已放进本仓库：`hipblaslt/gfx1100-hipblaslt-100500-94rows.txt`（shipped 32 + 本仓库 32 + PR #9769 的 30，零形状重叠，94 行）。
- **已提上游 PR**：[Niko1221/Strata#10074](https://github.com/Niko1221/Strata/pull/10074) —— 把 `terminal/tools/hip/gfx1100-hipblaslt-100500.txt` 从 32 行换成 94 行（含 #9769 的 30 行）+ docs/AMD_HIP.md 一行；data-only，无代码。



## 2. DFlash2



Qwen4 的 DFlash2 草稿器来自 `alesha-pro/Strata`（MIT）的参数化实现，照搬 4 个文件 + 2 个头文件：

`dflash2.cpp`、`dflash2.hpp`、`kernels/dflash2.hpp`、`kernels/cuda/dflash2.cu`、`dflash2_mask.hpp`、`dflash2_attention_mode.hpp`。

Qwen4 形状 N=2048、16/2 头、block 8，用 `tools/dflash2_pack.py` 打 q4_0 矩阵 + bf16 selector 的包（222 MB）。



配置：



```

--draft dflash2

--draft-model <pack>

--draft-fallback none

--draft-conf 0.0

--draft-tap block-input

--mtp-draft-vocab <draft_vocab.bin>

--spec 4

```



实测（同一 46,874 tok prompt、同种子）：



| 草稿 | decode 64 gen | 接受 |

|---|---:|---:|

| MTP 基线 | 151.4 tok/s | 32/62 (51.6%) |

| **DFlash2 spec4 conf0** | **185.5 tok/s** | 40/69 (58.0%) |



短 prompt 256 gen：171.1 tok/s。



## 3. prefill 块输入 taps



`--draft-tap block-input` 让草稿器读“下一层的块输入”（RadixArk/SGLang 的 tap），verify 路径已经支持，

但 prefill 侧只捕获“层输出”，导致 prompt 上下文里的 taps 与 pack 语义不一致。`patches/0001` 把

`set_taps/reserve_taps` 的 `block_input` 参数和 layer-major 的 taps 拷贝补齐（3 个文件）。



来源：`Sisyphbaous-DT-Project/qwen4-35b-a3b-strata-4070laptop` 的 `qwen4-512k-optimization.patch`（MIT），

本仓库只取了这一段；该补丁其余部分在本机无效或不适用，见第 9 节。



合入后实测：47K prefill 4,064.9 tok/s、511K 3,171.6 tok/s，无回退。



## 4. Q4_OPT（0.1.75 的 q4_lite 解码内核）回移：HIP 上无收益，编译关闭



0.1.75 把 Qwen4 专用的解码提速（`STRATA_Q4_OPT`，来自 alesha-pro/Strata qwen4-opt）放进了一个总开关：

q4_lite 形状的 bf16 GEMV 宽度特化（2048 输入、2560 之外的 4/8 次展开）、256 专家 / top-8 路由的

`route_topk_logits`（只对选中的 8 个 logit 做 exp，代替 256 个），以及若干窗口融合。上游只在 CUDA 构建里打开它

（cmake 里显式排除 HIP，注释是“measured on no AMD card”）。



本仓库把它整段回移到 0.1.73 树，在 HIP 上做了同二进制 A/B（`STRATA_Q4_OPT=0` 只能关路由部分，GEMV 宽度是编译期的，

所以另编了一版彻底关掉的）：[补丁](patches/0003-q4opt-hip-port.patch)。



测法：47K prompt、温度 0、每臂生成 3×256 token，用 `STRATA_SPEC_TRACE` 记每个 verify 窗口的毫秒数（T=4），取全部窗口均值。



| 版本 | 窗口数 | 窗口均值 | 相对 |

|---|---:|---:|---:|

| Q4_OPT 完全编译掉 | 285 | 14.151 ms | — |

| Q4_OPT 在，路由走旧路径 | 284 | 14.070 ms | −0.6%（噪声内） |

| Q4_OPT 全开 | 321 | 14.540 ms | **+3.3%（更慢）** |



结论：GEMV 宽度特化在 RDNA3 上约等于零；`route_topk_logits` 比旧的通用路由**慢 0.47 ms/窗口**。

prefill 不受影响（4,084–4,103 tok/s）。补丁保留代码但 `add_compile_definitions(STRATA_Q4_OPT=1)` 默认注释掉；

想在其他卡上试，取消注释即可。



## 5. 草稿器（DFlash2）调优：只有 temp 0 下 spec 6 有 +6.5%



`STRATA_DF2_PROFILE=1` 的剖面（47K prompt，41 轮）：草稿每轮 **2.952 ms**，占 14 ms 窗口的 21%；验证 + 采样约 11 ms。

草稿的大头是草稿头 `native_mmvq` 0.591 ms（248,320 词表）、`gemm:kp/gp` 0.714 ms、`df2_attention` 0.306 ms。



窗口扫描（同二进制，trace 里的窗口毫秒，47K，每臂 3×256 token，tok/s = 总提交 / 总窗口 ms）：



| 配置 | temp 0 | temp 0.3 | temp 1.0 |

|---|---:|---:|---:|

| spec 4 conf 0（现役） | 180.3 / 181.5 | 179.0 | 169.1 |

| spec 6 conf 0 | **194.5 / 191.4** | 157.9 | 150.5 |

| spec 6 conf 0.5 | 171.4 | — | 171.8 |

| spec 8 conf 0.55 | 179.3 | — | 158.8 |

| spec 7 conf 0 | 158.6 | — | — |



结论：temp > 0 时 spec 4 已经最优，加宽或加置信门都在 ±2% 内；**只有严格 greedy（temp 0）时 spec 6 稳定 +6.5%**。

为此本仓库附了确定性档 `config/strata-qwen4-gsq-iq3xxs-512k-code.json`（spec 6、temp 0），给代码/抽取类任务用。



草稿器本身没有免费午餐：DFlash2 每轮一次前向已经产出 7 个草稿（`kDrafts=7`），窗口只用 4 个是因为第 5 个起

接受率掉得比验证成本快（多验一行约 1.6 ms，只多接 0.07 token）；裁草稿词表会掉接受率，不划算。



## 6. 换草稿权重：Cyber-Frost 重训版，temp 1.0 下 +4~7%



 HF 上按 `qwen4 dflash2` 能搜到 47 个仓库，逐个查 blob 后**不同的草稿权重只有三份**：



| 权重 | 说明 |

|---|---|

| `RadixArk/Qwen4-35B-A3B-Dflash2` | 原版（sha256 `50dd263e…`），另有 3 个仓库是它的复制 |

| `Blackfrost-AI/Cyber-Frost-35B-DFlash2` | **重训版**（sha256 `8d34d6f5…8a9b`），同架构：5 层 / 2048 / 16 头 / 2 KV / block 8 / taps 19,23,27,31,35；在 Cyber-Frost-35B（Qwen4-35B-A3B 的微调）的 55.06M token 轨迹上训练 |

| `shinmegamiboson/…-drafter` | 51 MB NVFP4 的 EAGLE 结构，本引擎不支持 |



（`petterice/…-strata-dflash2-kit` 里的 pack 和本机现用 pack sha256 完全相同，不是新版。）



打包：`python tools/dflash2_pack.py model.safetensors config.json out.pack --q4_0 --q4_0-selector` → 222.7 MB、81 张量。



实测（47K，同配置，每档 3×256 token，trace 窗口口径）：



| 场景 | stock 草稿 | Cyber-Frost 草稿 | 变化 |

|---|---:|---:|---:|

| 散文 temp 1.0 | 165.4 / 169.1 tok/s（接受 1.38 / 1.41） | 172.5 / 181.3（1.43 / 1.57） | +4.3% / +7.2% |

| 代码 temp 1.0 | 191.0（1.67） | 203.1（1.87） | +6.3% |

| 散文 temp 0 | 180.3 / 181.5 | 183.3 | 噪声内 |

| CF + spec 6 | — | 散文 157.4，代码 209.0 | 主配置保持 spec 4 |

| CF + spec 5 | — | 散文 173.1（噪声内），代码 183.6（−9.6%） | 仍不如 spec 4 |



结论：草稿器唯一实测有效的改动是换这份权重，约 +5%（代码类 +6%）。本仓库两份配置已指向它（`*.bak-pre-cf` 可回滚）；

权重本身 222 MB 不入库，按上面的来源和 SHA 自行转换。



## 7. 复现



1. 取 Strata `18d4670` + PR #7774（q4_lite / qwen4exp）源码树，应用 `patches/0001`、`patches/0002`。

2. Windows HIP 构建：`run-build.bat`（STRATA_HIP_ARCHS=gfx1100，STRATA_GEOMETRY=q4_lite）。

   坑：ninja 链接阶段要 `mt.exe` 在 PATH（`Windows Kits\10\bin\10.0.26100.0\x64`）；tuner 目标需要 `patches/0002` 的链接库和去 regex 改动。

3. 配置模板见 `config/strata-qwen4-gsq-iq3xxs-512k-uncensored.json`，把 `G:\models\...`、`D:\Strata\...` 换成自己的路径。

4. 测速脚本见 `bench/`（`ab_0228.py` 引擎 A/B，`ab_512kport.py` 补丁/lookup 臂，`temp_ab.py` 温度臂）。

   速度取引擎日志 `strata serve: prompt N tokens = ... read in ... tok/s, M generated ... tok/s`。



注意：`--expert-profile` 在升级引擎后要确认指向 learned 表；`expert_profile_save` 在测试时指向临时文件，避免污染学习表。



## 8. 解码窗口的时间去向（验证器剖面）



`STRATA_VERIFY_PROFILE=1 STRATA_DECODE_TIMING=1`，47K prompt，spec 4，每窗口约 14.9 ms：

**verify 12.7 + draft 2.1 + commit 0.07**。verify 内部（ms/窗口）：



| 部分 | GDN 层 | QSA 层 | 合计 |

|---|---:|---:|---:|

| 专家计算 | 1.68 | 0.58 | 2.26 |

| 超连接（norm+down+up） | 1.82 | 0.56 | 2.38 |

| 主干 GEMM/递归/attention | 2.8 | 2.4 | 5.2 |

| 输出头 | — | — | 0.87 |

| 路由 | 0.43 | 0.15 | 0.58 |



已核过、没有余量的开关：gfx11 的超连接 Q8 权重默认已开（0.33 GiB）；`STRATA_ATTN_DAILY` 是 CUDA-only；

hipBLASLt 的解码形状全命中（13,710 次 launch、0 fallback）。验证器剩下的只有内核级融合（估计 +3–4%），未做。



## 9. 实测无效的方向（别浪费时间）



| 方向 | 结果 | 原因 |

|---|---|---|

| 4070 512K 补丁：分层连读 / 跨块续驻 | `STRATA_LM_HIP=1` 可跑，但 511K 冷读 **1,041.6 vs 3,171.6 tok/s（慢 3 倍）** | 专家流式 136.8 GB，瓶颈是专家换入不是 KV |

| 4070 512K 补丁：热专家驻留 | 本机 10,240 专家、11.28 GiB 全在显存 | 该杠杆针对 8 GB 卡溢出，本机前提不存在 |

| 4070 补丁：融合 IQ 下投影 | 未合入 | `moe_fused_iq.cu` 该段是 CUDA-only（`#if !defined(__HIPCC__)`），HIP 分支加成员直接编译失败 |

| `--lookup-chain 3` | copy 任务 1,024 token 只触发 3 个窗口、接受 1/3 条；decode 无收益 | DFlash2 下链式草稿几乎不命中；还把 spec 窗口 6→8 抬高成本 |

| `--lookup-max-t 8` | copy 224.3 vs 228.4 tok/s | 无收益 |

| 0.1.75 Q4_OPT（0.1.75 q4_lite 解码内核） | 窗口均值 14.540 vs 14.151 ms（全开 vs 编译掉） | 256×8 融合路由在本机慢 0.47 ms/窗口；GEMV 宽度特化约等于零，见第 4 节 |

| 降温采样（temp 0.7 / 0.0） | 47K decode 145.0 / 159.7，copy 207.5 / 224.0（temp 1.0 为 145–228 区间） | 接受率没起来（41.7% vs 50.7%），单次样本噪声 ±25%，不算提速 |

| MTP 草稿 Q8_0（1.9 GB） | 147.0 vs 155.7 tok/s，接受 49.5% vs 53.8% | 无收益，多占 1.4 GB 显存 |

| DFlash2 草稿 Q8_0（539 MB） | 159.6 vs 173.4 tok/s | 无收益，多占 0.3 GB |

| spec/conf 扫描（3/4/5/6 窗口 × conf 0–0.2） | 145–193 tok/s，同配置三次 192.9/141.9/149.7 | 单次 64-token 样本噪声 ±25%，调参层面到顶 |

| 升级上游 v0.2.28（0.1.75） | 47K prefill 1,581.9 vs 2,962.2，decode 138.1 vs 150.6 | 全面更慢，且 dflash2 写死形状拒 Qwen4 pack |



结论：47K decode 的真实区间约 145–185 tok/s，想再上一个量级要靠更强的草稿器或 verify 路径改造，不是开关能解决的。



- `STRATA_GFX11_DEFAULTS=0`（一次性关掉全部 25 个 gfx11 精确开关）：输出仍退化 → 不是某个快速内核的几何错。

- gguf 侧补 `attn_qkv_gate` 拆分：本 pack 的 `index.txt` 里 qkv 与 gate 本来就已拆好，加了无变化。

- 逐项单独编译验证、全部不是端到端退化原因的：`0001` prefill taps、`0003` q4opt 回移植、alesha DFlash2 四文件、jordan `rdna_gr` 几何补丁。



## 13. 四件流程改进（2026-12-09 晚，全部落地并跑过）



1. **部署验收门 `bench/accept_gate.py`**：候选 exe 必须同时过两关才允许谈速度/上线——

   (a) 真实聊天 prompt（pack 自带 chat template，用**现役 control 面**的 ChatTemplate 渲染，含 `{% generation %}` no-op 扩展）

   的贪心续写连贯性（无 ≥8 连同 token、无重复三元组 ×4、非空白/标点/数字主导）；

   (b) 与参照 exe 在 temp 0 下**前 32 个生成 token 逐位相同**。

   实测：生产 vs 生产 = PASS；生产 vs 自建树 = FAIL（第 2 个 token 分叉）。合成 ids 不再作为验收依据。

2. **核级对拍的负 scale 压力臂**（`patches/0013` 更新）：k8v4 的 V 池按引擎真实写法生成（fwht256 旋转 + ggml q4_0，d=max/−8），

   并打印负 scale 块占比（随机池天然 ~50%）；`QA_NEG=1` 把全部块 scale 翻负做全负压力臂。两臂均 PASS（3.50× / 3.25×）。

3. **必修项清单 `bench/patch_audit.py`**：宣布"某棵树跑不了 Qwen4"之前先跑它。6 项必修（#7835、PLE 行数×2、IQ2 down、

   q4_0 符号、k8v4 对拍臂）+ 3 项可选（rdna_gr 几何、DFlash2 参数化、gguf 融合拆分）。

   实测：自建树 6/6 在；公开 v0.2.25 树 6/6 缺。

4. **根因追到"解码路径"为止，未闭环，故不上线**：`STRATA_LOGITS_DUMP` 对比证明**prefill 与第一个 verify 窗口的 logits

   两 exe 几乎逐位相同**（max|diff| 5.2，量级 8.6e11），但提交 token 从第 2 个起分叉 → 差异在解码/提交路径而非 prefill。

   已排除：rdna_gr 补丁、#7835、STRATA_EXP_MODE=8、STRATA_HIP_WMMA=0、去 cvec、v0.2.27/28/29 的 exp_mode/expdec 判据（逐行相同）。

   下一步探针：逐步 logits dump + hc read trace 对比。**验收门红 = 不上线**，生产 exe 保持 `a075ad75`。



## 14. 解码路径根因：闭环到工具链层（2026-12-09 深夜）



用 `STRATA_LOGITS_DUMP`（记录 = 24 B 头 + T×n_vocab 个 f32，**必须按头解析**）对比生产 exe 与自建树：



- 第一个解码步 logits maxdiff **5.195**（量级 6.66）；生产 exe 连跑两次差 **0**（确定性，排除噪声）。

- 关 `STRATA_RDNA_Q6K` → **0.3604**：主犯是 Q6_K 头 GEMV（`rdna_mmvq.cu`，wave32/DPP 密集）；其余开关残差 ≥0.32，无单开关清零。

- `-O2` 整树重编与 `-O3` 逐位同（5.195）→ 与优化级无关；`-O0` 汇编直接失败：

  `Invalid dpp_ctrl value: wavefront shifts are not supported on GFX10+` → 该 clang 对 gfx11 的 wave 操作 lowering 脆弱。

- 源码同一性：`rdna_mmvq.cu` 基线 == v0.2.28；v0.2.29 增量仅 Strix Halo / RDNA23；exp_mode/expdec/hip_exp8_auto_enabled 四版逐行同。

- 几何（GGUF meta vs 编译常量）逐项一致。



结论：差异变量 = **编译器**。生产 0.1.73 用 TheRock `therock-dist-windows-gfx110X-all-10.2.0a20261022`（clang 24）编；

本仓库的自建树用 ROCm 7.2 / clang 21 + VS2026（一个已知"不被支持"的组合）。prefill 的 WMMA 路径不受影响，decode 的 DPP/shuffle 核受影响。

**最后一步对照重编需要该 TheRock 工具链**（原 tarball 已删、URL 未入档、nightlies/S3/PyPI 探测均 404）；拿到后重编 → 验收门绿 → 才上线。



## 15. 闭环：找回生产工具链并重编上线（2026-12-09 夜）



第 14 节的工具链假设已证实：**同一棵源码树，clang 21 编验收门 FAIL、clang 24 编验收门 PASS**。



镜像（已验证可下）：`https://nightly.repo.amd.com/rocm/whl-next/<包名>/`（curl 需 `-L`），四个 wheel 同取 `10.2.0a20261022`：

`rocm-sdk-devel`（268 MB）、`rocm-sdk-core`（830 MB）、`rocm-sdk-device-gfx1100`（214 MB）、`rocm-sdk-libraries`（125 MB，hipblas/rocblas/tensilelite 的 dll 只在这个包里）。

解包后拼统一树：`bin`/`include` 用 junction，`lib` 合并拷贝（`*.lib` + `*.dll.a`），并把 core 的 `include` 覆盖合并进 devel 的（devel 缺 `hip/hip_runtime.h`）。

构建见 `tools/build-pr7774-tr24.bat`（clang-cl 会被 cmake 3.31 的 VS18 MSVC 版本检测卡住；用 clang/clang++ + `SIMULATE_ID=MSVC` + `-Xclang -fno-cuda-host-device-constexpr`）。



实测（47K，DFlash2，同会话对照）：



| 臂 | prefill | decode 256 | 草稿接受 |

|---|---:|---:|---:|

| 生产 exe | 3,573.8 | 253.0 | 74.9% |

| tr24 + `STRATA_HIP_WMMA=0` | 3,805.6 | 258.8 | 74.9% |

| tr24 + `STRATA_HIP_WMMA=1`（q4_0-V 补丁开） | 4,322.0 | 211.1 | 53.9% |



**q4_0-V 注意力补丁改的是 prefill 隐藏态的 fp 舍入，而 DFlash2/MTP 草稿正是吃这些隐藏态** → 接受率 74.9%→53.9%，decode 净亏 17%。

所以补丁保留为可选（`=1`），默认关；tr24 以 `WMMA=0` 上线（47K +6.5%、503K −4.9%，长文为主者可回滚生产 exe）。



## 16. attn_chunk 值累加循环的四 cell V 预取（2026-12-10，prefill +3.6%，逐位通过）



`patches/0015`。开关 `STRATA_ATTN_VPIPE`，**默认开**，`=0` 关闭（编译期模板参数 `VPIPE`，两个实例都在 exe 里）。



**为什么要动它**：`clang -S` 反汇编（gfx1100，clang 24）显示旧的值累加循环**每 cell 一条依赖链** ——

先 `global_load_d16_b16`（q4_0 的 `d`）、再 `global_load_d16_u8`（nibble 字节），紧跟 `s_waitcnt vmcnt(0)`，

64 个 cell 每个都吃两次全额读延迟。改法是把 4 个 cell 的 V 读一起发出再按原顺序 fold，

`fmaf` 的表达式与顺序一字未动 → 逐位相同；遇到 masked cell（page −1）整组退出，落到原标量循环收尾。



**评分循环不要再手写预取**：同一个反汇编里，clang 已把 32 次 8 字节 K 读合并成 16 条 `global_load_b128` +

`vmcnt(3)`，即 4 级流水。原方案估的 +9~14% 是按"整个注意力核零预取"推的，实测只有值累加这半段暴露。



实测（同 exe、同 46,998-token ids、生产配置、贪心、每轮新进程、off/on 交替）：



| 臂 | prefill（12 轮） | decode 256（5 配对） |

|---|---:|---:|

| `STRATA_ATTN_VPIPE=0`（旧循环） | 3,790 tok/s（3,777.5~3,799.6） | 175.1 tok/s |

| `STRATA_ATTN_VPIPE=1`（默认） | **3,930 tok/s**（3,921.2~3,939.2） | 177.8 tok/s |



→ **prefill +3.6~3.8%，5/5 与 3/3 配对全胜，离散 <0.5%**；decode 在噪声内（单对摆动 ±16 tok/s）。

寄存器与占用不变：108 VGPR / 10,752 B LDS / 0 spill，与关闭版完全一致。



**核级逐位门（本仓库新增能力）**：`qsa_merge_daily_parity` 原先只在 CUDA 侧构建，补丁把它接进 HIP 侧目标，

并加了 `chunks_only daily_chunk=2` 臂。gfx1100 实跑：



```

[fp16] 291 / [int8] 292 / [q4_0] 292 / [k8v4] 293 = 1168 cases, 0 differ -> PASS

```



覆盖 cap 2051/2112/32768、width −1..INT_MAX、n_q 1..6、`-1` 页造成的整块掩盖、乱序与重复选择，

全部 `memcmp` 比较（不是容差）。



**一个方法论坑**：不要用"两个 exe 比 logits"验逐位。同一 exe 基线自己跑两轮，logits 就能差 12~22、输出都能翻

（MTP 草稿窗口的自适应长度按测得的步进耗时选窗口，是个时钟相关的决策）。逐位只能**在同一进程内**验，

跨进程只能比速度。



## 17. 逐位不变的注意力还能不能更快：还有两次，都判死（2026-12-10）



第 16 节的 V 预取是这条线上最后一个有收益的点。之后又试了两条，都是**逐位通过、速度无收益**，因此都没上线；

写在这里是为了让别人不用再试。



**(a) 把评分的部分和边算边归约，压寄存器抬占用** —— `patches/0016`（未部署）。归约树的第一步

`a[l] += a[l+16]` 折进产生部分和的循环里，操作数与顺序不变 → 逐位相同（`qsa_merge_daily_parity` 1168 例 PASS）。

结果：**VGPR 只从 108 降到 105**，不是预期的一半。原因写在 ISA 里——这颗核的寄存器地板是**加载流水**不是部分和数组：

`s_waitcnt vmcnt(3)` 要同时挂 4 个 8 值 K 缓冲（32 个寄存器）。105 与 108 都落在 112 这一档，占用不变

（4 wave/SIMD、2 block/CU），3 配对实测 3,939.9 vs 3,942.0 tok/s（+0.05%，噪声）。已回退。



**(b) 用 LDS 分四分之一段暂存 K 行，把重复解包去掉** —— 算了账没做。评分阶段同一 cell 的 K 行被 4 个头对线程组各解包一次

（G=8、HPT=2）；LDS 暂存能把全局读与解包各降 4×，但**指令总数只降 ~11%**，还要多占 16 KB LDS，

估到端到端约 +1%，风险大于收益。



**顺带把一个常见误会钉死**：不要以为换更重的量化包（IQ4_K / IQ5_K）能让专家“用上 FP16 张量核”而变快。

`h11p_takes_pair`（`moe_fused_iq.cu`，HIP 分支）覆盖 `IQ3_XXS + IQ4_NL/Q2_0`，`PF_F16=2`

（`native_h11p_kernel`，FP16 WMMA）本来就是 gfx11 默认，启动行 `40 of 40 layers on the FP16 path` 就是它；

同 pack 的 A/B（int8 强制 1321.3 / h11p 1332.4 / native_f16 1325.4 tok/s）是噪声级。换 IQ4_K/IQ5_K 是同一颗核 +

更多字节（5.09 vs 3.06 bpw），**只会更慢**，换来的是质量。`STRATA_PF_FUSED=1`（int8 融合核）在 gfx11 也不可用：

`native_supported` 里 `if (env < 0) return d.w12;`（w12 仅 gfx12），显式开还要求整套 `setup_one` 全成。



## 18. 让 IQ3_XXS 系包的 experts 进融合 FP16 张量核：down 分派的一行 + 10.9%（2026-12-10）



`patches/0017`，开关 `STRATA_PF_DOWN_IQ`，**默认开**（`=0` 回到旧路）。



**现象**：47K prefill 的相位表里有一行 `dequant 638 ms`，而且 `STRATA_PF_F16=0/1/2` 三臂**一模一样到小数点**——

说明专家从来不在 FP16 WMMA 对核上。加一行诊断打印（`STRATA_PF_NATIVE_DBG`）后原因很直白：



```

strata pf-native dbg: gu=16 down=21 ok=1 gu_cov=1 d_cov=0 env=1 h11p=1 takes=0      ← 13 种格式组合全是这样

```



融合核整套 setup 是全成的（`ok=1`）、门/升格式被覆盖（`gu_cov=1`）、FP16 对核开着（`h11p=1`），

**只有 down 名单把它挡了**：名单里是 `Q2_0 / IQ4_NL / Q5_0 / Q5_1 / Q8_0`，而 IQ3_XXS 系包的 down 是

`IQ2_XS / IQ3_XXS / IQ3_S / IQ2_S`。



**真正的缺陷只有一行**：`GU256` 只对门/升选了“四子块”单元映射（`sub(s) = 2*(s&3)+uj`，一个线程解 4 个 32 值子块），

down 侧被写死成“两子块”映射（`sub(s) = uj`）——那正好是 IQ4_NL / Q5_0 / Q5_1 / Q8_0 的形态，所以这个 bug 从没暴露。

i-quant 的 down 因此解错了子块：`STRATA_PF_DM16=0` 时 down 输出全 0，打开时输出退化。



**门（这两个目标此前只注册在 CUDA 侧，HIP 构建不编，所以 gfx1100 上根本跑不了；本补丁把它们接进 HIP）**：



| 门 | 结果 |

|---|---|

| `prefill_decode_golden` | oracle 0 of 5,242,880 values differ；decode digests **144/144 组相等** |

| `prefill_fused_iq_test`（新增 6 组 IQ down pairs，`STRATA_PF_F16=2`） | `native_h11p vs FP64 reference：rel RMS 6.296e-04，worst row 1.244e-03`；对照 int8 路自身对同一参考是 **1.45e-2**（新路准 23 倍）→ **parity passed** |



**效果**（RX 7900 XT，47K，贪心，2 对）：prefill **3,908.8 → 4,335.5 tok/s（+10.9%）**，`dequant` 相 **638 → 0 ms**，

启动行 `39 of 40 layers on the fused kernels`；decode 不变（110~115，噪声内）。



**方法论（比这 10% 更重要）**：不要用端到端 token 流或 logits 相等来判内核改动。同一个二进制同一配置跑两轮，

**预填后第一个 token 的 logits 就差 2.4~5.7**（248,320 维全量 max|d|），跨臂 6.3~8.5，两组区间完全重叠——

这个比较天生不可判定。要么走上面这种“合成输入 + FP64/ggml oracle + 明确容差”的算子级门，

要么走有现成 parity bench 的核级逐位（如 `qsa_merge_daily_parity`，1168 例 memcmp）。



## 20. 把同一批内核收益搬到另一个模型几何（Swift，512 专家）：重编 `flash_next` +10~11%（2026-12-10）



本仓库的所有内核补丁都编在 **`-DSTRATA_GEOMETRY=q4_lite`** 里，那是 Qwen4-35B 的形状

（`geometries/q4_lite.hpp`：n_expert 256 / 40 层 / hidden 2048 / ff 512）。另一个 pack

（Swift-Qwen3.8-Flash-Next，`native_experts` v3/v4，**n_expert 512**、48 层）喂给这个 exe 会直接拒绝：



```

strata generate: native_experts.txt: layer 0 blob is 1868800 B but its formats make 1196032

```



换几何重编即可，同一份源码、只去掉那一个 `-D`（引擎默认 `flash_next`）：`build/build-pr7774-tr24-fn.bat`。



### 算子级门（都过）



| 门 | 结果 |

|---|---|

| `prefill_decode_golden` 跨几何逐位 | q4_lite 版 `--write` 与 flash_next 版 `--write` 的文件 **6,817 B 完全相同（cmp 无差）**；flash_next 拿 q4_lite 的 golden 校验：`oracle (ggml to_float): 0 of 5242880 values differ`、`decode digests: 144 of 144 groups equal` |

| `prefill_fused_iq_test` | 两个 pack 实际用的格式对全过：`IQ2_XS / IQ4_NL` rel RMS 4.03e-05（worst 1.05e-03）、`IQ3_XXS / IQ4_NL` rel RMS 4.97e-05（worst 8.81e-04）。该门 exit=1 仅因 `IQ3_XXS / IQ3_XXS`（down=IQ3_XXS）不在覆盖表里，三个 pack 都没用到 |



### 实测（47K ids，同机同 pack，greedy）



| 模型 | 老 exe（0.1.70 批处理版） | flash_next 重编版 | 差 | decode |

|---|---:|---:|---:|---:|

| Swift iq3_xxs | 2,385.2 tok/s | **2,657.4 tok/s** | **+11.4%** | 59.5 → 59.2 |

| Swift iq3_s | 2,045.0 tok/s | **2,261.1 tok/s** | **+10.6%** | 55.6 → 55.5 |



与 qwen4 上那次 IQ-down 融合核的 +10.9% 同量级——同一来源（IQ down 走融合 FP16 张量核 + V 预取）。



### 部署的自包含目录（一个坑）



新 exe 单独放一个目录不够：rocBLAS 初始化会找 `<exe目录>

ocblas\library\TensileLibrary.dat`，

缺了直接 `rc=0xC0000409` 退出。所以：



```

D:\Strata\engine-swift-0.1.73-flashnext  strata.exe                       <- build-tr24-fn 的产物

  *.dll                            <- 生产 0.1.73 的全套运行时（amdhip64_7, hipblaslt-100202, libhipblaslt ...）

  rocm\ rocblas\ hipblaslt\ tuning\   <- 到生产目录的 junction

```



回滚：配置里的 `exe` 字段改回 `D:\Strata\engine-patched-0.1.70-batch\strata.exe`。



### 不能照搬到另一个模型的开关（实测）



`STRATA_HIP_WMMA=0` → Swift prefill **−20%**（2,772 → 2,218，qwen4 上它是对的，Swift 上不是）；

`STRATA_SPEC_COST=1` → decode 69.5 vs 71.4（无收益）；

`STRATA_ROUTE_WIN=1` → −4%；`--spec 6` → 67.1、`--spec 3` → 64.0（spec 4 最好）；

`--ple-row-cache 8388608` → 无变化。Swift 上真正有效的只有：**换 exe(+11%) + `--prefill 32768`(+33.8% vs 6144)**。



## 10. 许可与来源



- 本仓库文档、脚本、补丁：MIT。

- Strata 引擎：MIT，Copyright (c) 2026 Niko1221 and the Strata contributors。

- DFlash2 参数化实现：`alesha-pro/Strata`（MIT）。

- prefill 块输入 taps 与 512K 补丁：`Sisyphbaous-DT-Project/qwen4-35b-a3b-strata-4070laptop`（MIT）。

- Qwen4 权重与 DFlash2 checkpoint 各有自己的许可（Apache-2.0 / 见模型卡），本仓库不包含权重。



实测日期 2026-12-07，单机、单次冷启动；decode 读数受采样内容影响，比较时看配对样本。



## 11. prompt 注意力的 q4_0 V



> ❗**本节 v1 的结论已作废（2026-12-09 更正）**：下面那张表的 +20.2% 是在一个**有 bug** 的补丁上测的

> ——q4_0 的 scale 可以为负，而代码用 `vmax > 0` 判断，负 scale 时 `vup = 0`、V 全 0，端到端输出全是同一个 token。

> 修好的版本在 `patches/0012`，核级已通过（k8v4 3.34×），但**端到端仍不能与生产 exe 对齐**，原因见[第 12 节](#12-自建-pr-7774-树的必修项2026-12-09)。



**问题**：`--kv k8v4`（int8 K + q4_0 V）下，prompt 注意力跑的是老的 FP32 逐 cell 点积内核，占 47K prefill 的 26%，

实测只有 5% 峰值。本仓早就有为 AMD 写的 WMMA 注意力（`qsa_prompt_attn.cu`），但入口守卫只收 "int8 K + int8 V"，

`v_q4 != nullptr` 直接返回 false。



**改法**（`patches/0004`，7 hunk / 净新增 60 行，只动 `qsa_prompt_attn.cu`）：



- `SmemWT` 加第二组 32 维 scale（`vs2[4][WCH]`），q4_0 块的两个 scale 组各用一半；

- `q4_lo4/q4_hi4` 把 q4_0 的 4 字节 nibble 展开成 4 个精确 int8 码（和 int8 池 byte-for-byte 相同）；

- `fetch()` 在 `v_q4 != nullptr` 时读本波的两个 q4_0 块，`chunk()` 展开进同一 LDS layout；

- 入口守卫放行 "K int8 + V 为 q4_0"。



**实测**（46,999 token，k8v4，同 exe 切 `STRATA_HIP_WMMA=0/1`，hipBLASLt 100500）：



| 臂 | qsa attn | prefill |

|---|---:|---:|

| `STRATA_HIP_WMMA=0`（老 FP32 内核） | 3,128 ms | 3,858 tok/s |

| 默认（WMMA + q4_0 V） | **1,502 ms** | **4,636 tok/s（+20.2%）** |

| 生产 exe（上一版，DFlash2） | 3,399 ms | 3,574 / 3,763 tok/s |



核级对拍：`hip_qsa_prompt_attn_bench` 同形状 int8 3.72×、k8v4 **3.21×**，与 FP32 偏差 4.3e-7（相对 1.8e-6）。



**两个必踩的坑**：



1. **必须用生产的 hipBLASLt 运行时**。用 ROCm 7.2 的 `hipblaslt.dll`（runtime 100202）时引擎打印

   `version mismatch: file=100500 runtime=100202; using hipBLASEx`，表被拒，同一 exe 的 47K 只剩 2,940 tok/s。

   把生产的 `rocm/bin/libhipblaslt.dll` 复制成 `rocm/bin/hipblaslt.dll` 后跳到 4,600。

2. 公开树缺 IQ2 系 down 内核（16/17/22），GSQ-RCO 的逐层混用量化一启动就报

   `no GPU kernels`，要自己补三处（`STRATA_D_FMTS`、`lds_down_ok`、`native_down_lds_kernel`）。



`STRATA_PA_FAST=1` 端到端无收益（attention 此时是 K/V 带宽受限，393 GB/s @ 1.68 GB/次）。



## 12. 自建 PR #7774 树的必修项（2026-12-09）



公开 PR 树（`saatvik-viniak:qwen4-35b-a3b`，18d4670）里缺三样东西，而且**症状都是"输出退化"而不是报错**，

不知道的话会以为是自己的配置错了：



1. **`#7835`：q-split / attention-gate 写死 24 头**（`patches/0009`）

   `split_q_kernel` / `gate_attn_kernel` 按 Flash-Next 的 24 头 × 256 维写；Qwen4 是 16 头，于是每个 token

   多写 2048 个值，压到下一个 token 的 FP16 激活上 → prompt 尾部 logits 非有限（上游 issue #879），

   表现为 503 或"输出全 0"。三处改动：`QSA_NH/QSA_HD/QSA_QW/QSA_QFULL` 常量 + 两个 kernel + 两个 launch。

2. **PLE 表行数写死 320,001,536**（`patches/0010`）

   Qwen4 的 `per_layer_token_embd` 是 `[128, 160003584]`（Q8_0 行 136 B → 21,760,487,616 B，和 engram-Q8_0 表示字节吻合）。

   差一倍 → 模型把 prompt 读成随机字符串（实测它把一句英文描述成 "a random string"）。

   改成 `kCompiledGeometry.ple_table_rows`，几何里给 Qwen4 160003584。

3. **IQ2 系 down 内核缺失**（`patches/0011`）

   GSQ-RCO 的逐层混用量化里 down 有 IQ2_XXS / IQ2_XS / IQ2_S（类型 16/17/22），公开树没有 →

   启动直接 `layer 1's experts are ?/IQ2_XXS … no GPU kernels`。补 `STRATA_D_FMTS` 等三处。



补齐这三项后引擎不崩、输出不再 NaN，但**质量仍不如现役生产 exe**（见下）。



### q4_0-V 注意力补丁的 v2 与它的 bug（`patches/0012`）



v1（`0004`）有一条真 bug：**q4_0 的 scale `d` 可以是负数**（ggml 的 `d = max / -8`），代码却用

`vmax = fmaxf(vs, vs2)` 后 `vup = vmax > 0 ? 16384 / vmax : 0` —— 负 scale 时 `vup = 0`，V 全变 0，

端到端表现就是"输出全是同一个 token"。v2 改成按 `|d|` 取界、符号留在 `pv` 里，并恢复

"warp 的 64 维 = 两个 32 维组，tile j<2 用组 0、j≥2 用组 1"。



**核级验收**（`patches/0013` 给 `hip_prompt_attn_wmma` 加了 k8v4 用例；V 池按真实形态生成：

整行 256 值 → `fwht256` 旋转 → ggml q4_0 量化；老核 `qsa_decode_attn_batch` 作参照）：



```bash

build-pr7774.bat hip_prompt_attn_wmma

HIP_VISIBLE_DEVICES=1 ./build-pr7774/hip_prompt_attn_wmma.exe 32768 1024 3

```



| 臂 | vs FP64（老核 / 新核） | 新 vs 老 | 速度 |

|---|---|---:|---:|

| k8v4，ctx 32768，1024 queries | 3.27e-06 / 7.77e-06 | 1.1e-05（1.4e-6 of scale） | 15.30 → **4.39 ms/chunk（3.34×）** |



**但端到端仍对不齐生产 exe**：同一份 512K 配置、同一个 pack，生产 47K decode 253 tok/s 且输出连贯；

自建树（三项必修都补齐）输出退化成重复词。日志上唯一的实质差异是自建树多打三行

`strata expdec: down type 16/17/22 … not covered: the default kernel runs`（生产 exe 一行都没有）

→ 两边专家 down 走的内核不同。而 `kExpModeDefault`、`expdec_down_ok`、`kExpFallback` 这三处判据在

**v0.2.27 / v0.2.28 / v0.2.29 与 PR 树逐行相同**（已比对），所以不是版本问题，更像是生产那棵树的构建里

有未记录的改动。**结论：本仓库不提供"替换生产 exe"的产物，只提供定位、补丁与证据。**



### 验收方法（血泪）



**不要用合成的 token ids 判断质量**。ids 无意义时模型本来就会输出重复 token，退化看不出来。用真实文本走 serve：



```bash

curl -s http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json"   -d '{"model":"<name>","messages":[{"role":"user","content":"Say hello in 5 words and explain why."}],"max_tokens":160}'

```



连贯的 reasoning 才是通过；出现 `"1. 2. 5. 2. 3. 4…"`、`"The Word . The Word ."`、纯空白或数字串，就是数值坏了。



### 本轮的负结果（都不用再试）



`STRATA_GFX11_DEFAULTS=0`（关掉全部 25 个 gfx11 精确开关，输出仍退化）、

我加的 gguf `attn_qkv_gate` 拆分（pack 里本来就拆好了，撤掉无变化）、

`0001` prefill taps、`0003` q4opt 回移植、alesha 的 DFlash2 四文件、jordan 的 `rdna_gr` 几何补丁 ——

逐个单独编译验证，**全部不是端到端退化的原因**。



---



## 2026-12-11 这一轮（KV 编码 / 质量门 / 编译器）



| 改动 | 结果 | 证据 |

|---|---|---|

| `--kv k8v4` → `--kv int8` | prefill **+5.4%**（47K）、decode 持平、KLD **0.0203 → 0.00135** | teacher-forced，8 位置，参考 fp16 |

| `STRATA_PF_DOWN_IQ` 转正 | prefill **+10.2%**，KLD 0.001119、top-1 8/8 | 同上口径；算子门 prefill_fused_iq_test 亦过 |

| 编译器 clang 21 → clang 24 | clang 21 慢 **27.3%**（3,422 vs 4,708 @47K） | 同源码同几何，两轮 |

| `amdgpu_waves_per_eu(6)` 全格式 | **−0.10%，否证** | 2×2 轮 A/B |



> nightly 上 `10.2.0a20261022` 已下架（现只留 `10.4.0a20261207~10`），且 10.4 的编译器仍是 **amdclang-24**

> —— clang 24 是 AMD Windows 工具链当前天花板。clang 21 编的 exe 也不能直接用 TheRock 的 DLL（rocBLAS 98 / cuBLAS status 6）。



## 21. 草稿层换成 8 位：说话快 6%，读不变（2026-12-11）

引擎的草稿层专家一直存成 4 位。换成 8 位后：

| | 草稿猜对 | 生成速度 | 读入速度 | 显存 |
|---|---:|---:|---:|---:|
| 4 位（原来） | 59.2% | 167.1 | 4,576 | 522 MB |
| **8 位（现在）** | **66.1%** | **~178** | 4,639（没变） | 925 MB |

6 组里 5 组变好，三批独立测试方向一致。重导方法（同一个 shard，dense 逐字节不变）：

```
python tools/mtp_rt_qwen4.py --gguf <打过补丁的 shard1>     --out D:\StrataModels\mtp\qwen4-rt-q8-20261207 --experts-q8
```

**这条路到头了**：往上要么引擎支持更高精度（`mtp.cpp:489` 写死 9 个矩阵必须 8 位，走量化专用内核），
要么网上有更准的权重——两个都没有（官方仓是旧版 −5.7 点、ModelScope 与它逐字节相同、
MLX 那个结构对不上、ISTA 只给 4 位）。**8 位就是上限。**

顺带两个测量：**草稿长度 4 仍最优**（3 打平、5/6 崩），之前「该重调」的猜测不成立；
**我以前的数字偏乐观**——合成英文测出 62.4%，换成 2 万字真实中文只有 **53.8%**，
所以真实生成速度是 **153~180** 而不是 180 封顶。

详见 [docs/2026-12-11-mtp-precision-q8.md](docs/2026-12-11-mtp-precision-q8.md)。

---

## 22. MTP 草稿层：前向对齐、链式微调 +4.2%、软蒸馏证伪（2026-12-11）

这一轮先把「训练用的 MTP 前向」和引擎真正跑的那层逐段对齐，再在正确的前向上做链式微调，最后用引擎导出的
真值 top-20 把软蒸馏量到底。

**前向对齐：4/4 轮 argmax 与引擎 draft 相同**（此前 7/7 mismatch）。根因三条读取错误 + 一条结构误解：
① head 不是 pack 里 tied 的 bf16 `token_embd`，而是 GGUF 的 `output.weight` = **Q6_K**（用错时 logits 相关只有 0.08）；
② rope 是 **NEOX 前 64 维**、`freq_base=1e7`、位置 = cell 序号；③ `q_norm` 只在 head_dim=256 内做，
gate 取未归一化的后半；④ attention 是**草稿层自己 K/V 的全窗口稠密注意力**（`draft_kv` 为每个 prompt cell 填 K/V）。

**训练链路一个静默 bug**：`replace("_", ".")` 反查张量名失败，`ft500`/`align2k`/`q6h2k` 三版「微调包」
29 个 dense 张量里 28 个从未被训练（逐字节等于原值）。已修，并加了交付前自检 `diff_pack.py`。

**链式微调**（chaintune 方法，冻结 256 专家、只训 53M）：离线四步全优 +1.1~1.8 点；
线上 6 seed tok/step **2.36 → 2.46（+4.2%）**、decode **172.1 → 177.4 tok/s（+3.1%）**，接受率持平（噪声内）。
增益落在后几步，已上线 `qwen4-rt-chain4b`。

**软蒸馏证伪**：Python 复刻主模型输出路径只有 82% 覆盖，于是给引擎加了 `STRATA_MTP_TOPK` 导出真值 top-20
（采样 token 落在自己 top-20 内 100%）。用真标签重训：CE 降 31%，但期望接受率 **−2.7 点**。
温度 1.0 的 target 分布很平，对整条分布做 KL 会把草稿层一起压平。**这条路关闭。**

**策略旋钮扫了没用**：`--lookup-chain 4` 与 `--spec-min-p 0.35` 各 18 轮，tok/step 2.44 / 2.42，
都不如 base 的 2.53，且两轮之间方向翻转 → 纯噪声，配置不动。

新增两个诊断钩子（旁路，不设环境变量不进分支）：`STRATA_MTP_TRACE`（9 段中间量）、
`STRATA_MTP_TOPK`（每 cell 采样 token + top-20 + 残差）。

详见 [docs/2026-12-11-mtp-forward-alignment.md](docs/2026-12-11-mtp-forward-alignment.md)。

**权重**：[release `mtp-chain4b-20261211`](https://github.com/abddba1313-art/qwen4-7900xt-strata-tuning/releases/tag/mtp-chain4b-20261211) — `qwen4-rt-chain4b.zip`（925 MB，含 dense.bin 69.1 MB / experts.bin 855.6 MB 与两个 txt），SHA-256 见 release 说明，解包后直接替换 `--mtp` 目录。


---

## 别人的 7900 XTX 跑 Balanced 只有 5–7 tok/s：elastic KV 吃掉专家前缀（2026-12-13 上游诊断）

上游 #9571（4rcadiaN，RX 7900 XTX / Windows / Balanced，0.1.76）报 decode 5.3 tok/s（无 MTP）/ 7.5（MTP），
专家 100% 在卡上；同卡同档 0.1.76 的 #9405 两次运行 **134.6 / 134.5 tok/s**，启动时为 `--vram-reserve 3000 --ram-reserve-mib 6324`、pictures off。
真正立论的是他自己在同一台机器上的 A/B：同一 preset 把 reserve 留在引擎地板 1,645 MiB，decode 掉到 **15.5 tok/s**、整轮 6m32s（对照 1m31s）。

**机制**（`engine/src/q4lite/q4_kv_elastic.cu` @ `aa611eaf7274`，三条一起看才成立）：

| 位置 | 行为 |
|---|---|
| `:16` `kDriverKeepBytes = 1 GiB` | KV 增长时愿意留给"空闲卡内存"的下限 |
| `:78` `KvElastic::ensure()` → `:99` `src_->take(rest, h)` | 先从空闲卡内存拿，扣掉 1 GiB 后**不够的部分从专家前缀拿**，日志 `N chunks from free card memory, M taken from the experts` |
| `:135` `shrink_to_initial()` 在 HIP 上提前 return（#7884） | 拿走的块**永不归还**，被挤走的专家永久留在 pinned RAM（`STRATA_Q4_ELASTIC_KEEP=0` 可恢复归还，但会撞 #7884 的 remap fault） |

**算术**：18.20（专家）+ 2.77（trunk）+ 0.54（mixer arena）+ 0.64（MTP）= 22.15 GiB / 卡 23.98 GiB，
floor 1,645 MiB → 首个请求只剩 ~0.2 GiB，低于 1 GiB 保留线，于是**每一次 KV 增长都从专家前缀取**。
加载行 `experts: 10240 in VRAM ... 0 in pinned host memory` 是加载态；运行态要看 `usage tracking: ... now 0.0 %`。
专家一旦流落 pinned RAM，每个 token 的路由专家都走 PCIe → 单 token ~190 ms，就是 5 tok/s。

**为什么用户改的开关全无效**：`terminal/serve/qwen4_kind.py:479` 会把 `--vram-reserve-mib`、`--ple-io`、`--elastic`
在起子进程前过滤掉；能透传的拼写是 `--vram-reserve 3000` 和 `--ple-io direct`（带空格）。

**解药与代价**：`--vram-reserve 3000` 把 844 个专家（1.26 GiB）放到 pinned RAM，换回 130–140 tok/s；
262,144 上下文在这张卡上仍不成立（int8 KV 2.58 GiB / q4_0 1.44 GiB）。0.1.79 有两个报告加了这个开关也只到 12–15 tok/s，
与「上一版 Balanced 有 140」对不上 → 0.1.76 vs 0.1.79 同二进制对拍是下一步。

**与本机无关的部分**：本机 0.1.73 生产 exe 日志里没有 `q4lite elastic:` 行，走的是 `--kv-resident 32768` 常驻池，
不在这条悬崖上。日志里的 `packed S8 copies 0.00 GiB` 是 2 GiB 预留装不下时的回退（`q4_model.cu:304` / `q4_main.cpp:613`），
只值 ~2.5%（`q4_model.cu:270`），不是 25 倍。

已回复：#9571（完整机制）、#8136（同悬崖 8.8 tok/s 那份）。

## 2026-12-16 上午：hc 内核准入、MTP 草稿头瘦身、三条负结果

（12-16 上半天；完整数据见 docs 三篇和本仓库 patches/0019。）

**上线 / 落地：**

- **hc up 核 `Q32_THREADS` 512→1024**（`fused_gr.cu` 的 `gr_up_q8_q32_kernel`）：bench up 16.4→12.9 µs（**−21%**，逐位一致 0 differing，T=1..6）；引擎 hc up 1.04→0.95 ms、hc 总 2.09→2.00 ms/窗口；端到端 decode 约 1~2%（噪声内，归一化 steps/s +3.1%、p≈0.07）。补丁 `patches/0019-hc-up-q32-1024-and-q8-align.diff`。
- **`--mtp-draft-vocab`（106,299 词）+ `--mtp-q4 head`**：重加权窗口 14.33→13.17 ms（**−8.1%**，等接受率 ≈ +8.8% decode）；只加 vocab −6.5%，q4all 13.17 同 q4head。已进生产 config。
- **`STRATA_HC_Q8_ALIGN=1`**（默认关）：hc Q8_0 对齐重排逐位一致但无提速（down 9.7→9.5 / up 16.8→16.8）→ 16-bit 非对齐加载不是瓶颈，hc 只有 173 GB/s 是 block 重读。

**负结果（别试）：**

- `STRATA_RDNA_KQ_ALL=1`：窗口全劣（T3/T4 +1~2%），acc 70.3→67.2% → 净 −2.4%。
- 上游 PR #9686（`STRATA_HIP_MMVQ_IL=1`）：窗口 **+2.35%（慢）** → 否决。
- 上游 PR #9510（`STRATA_HIP_WAVE32_KERNELS`）：窗口 −0.74%（≈ +0.75% decode），太小 → 不采纳。
- swift-1.5-iq3xxs 核查：gfx11 默认 25 exact + 11 matrix-core 已全开；gate/up 已走 `expdec_gu_kernel`，down 20/42 走通用核（`STRATA_EXPDEC_DOWN=1` 可试未测）；草稿词表子集已在用。

文档：`docs/2026-12-16-hc-q8-align-and-up1024.md`、`docs/2026-12-16-mtp-draft-vocab-q4-head.md`、`docs/2026-12-16-kq-all-and-wave32-prs.md`（每篇文末有「详细原理（补）」：公式/核结构/为什么快或慢）；
bench：`bench/{hc1024_ab,hc_profile,kq_all_ab,mtp_slim_ab,mtp_slim_smoke,w32_mmvq_ab,expdec2048c_ab,expdec2048dr_ab,expdec2048_smoke,expdec2048d_smoke}.py`；
结果：`docs/logs/{mtp_slim_ab,ed2048c_ab,ed2048dr_ab}.out`。

## 2026-12-16 这一轮：`QSA_ROWS` + `WMMA` 注意力（47K prefill 4,051 → 4,856 tok/s，+19.9%）

上一轮生产配置（`--kv int8` + DOWN_IQ + MTP spec 4 + `--mtp-draft-vocab 106,299` + `--mtp-q4 head`，exe md5 `5779d653…`）上，三组只改 env 的 A/B；两个上线，三个否。
口径：生产 uncensored 配置副本（只换 env / port 8097）、同 exe、6 seeds × 2 轮（r0 正序 / r1 倒序）、temp 1.0、47K real_zh；trace 每窗 ms 按 T 分类、按 base 的 T 分布重加权；tok/s 受接受率噪声主导，不作判据。

### ① `STRATA_QSA_ROWS=1`（exact，decode QSA block scorer 用 register 核）→ 已上线

- 来源 ddk103/strata-ddkRDNA3（0.1.49.1 fork）：+3.9%；0.1.73 里该开关只在 `nv_defaults.cpp` 给 NVIDIA 默认开，gfx1100 没开。
- 窗口 ms：**12.628 → 12.470（−1.32%）**；r0 12.632→12.481 / r1 12.626→12.458 两轮同向；T1 10.376→10.097 / T2 11.521→11.438 / T3 12.375→12.208 / T4 13.788→13.607。
- acc 59.3% vs 59.9%、配对 steps/s +0.06%（接受率不变）；prefill 4047 vs 4040 不变。只作用于 nq≤4 的 verify 窗口（T5/6 仍走原 multi 核）。

### ② `STRATA_HIP_WMMA=1`（QSA prompt attention 走 RDNA3 矩阵核，非 exact）→ 已上线

| 臂 | prefill tok/s | 配对 pp diff | 重加权窗口 ms | Δ窗口 | acc | 配对 steps/s |
|---|---:|---:|---:|---:|---:|---:|
| base | 4051 (4012~4086) | — | 12.550 | — | 60.8% | — |
| **wmma** | **4856 (4810~4883)** | **+19.87%** | 12.532 | −0.15% | 61.2% | +0.14% |
| fastdec (`HIP_FAST_DEC=1`) | 4044 (4015~4073) | −0.18% | 12.485 | −0.52%（只 r0，r1=0） | 61.4% | +0.69% |
| wmmagemm (`WMMA_GEMM=1`) | 3888 (3857~3903) | −4.04% | 12.533 | −0.14% | 60.6% | +1.59% |

- wmma 两轮同向（pp r0 4818~4883 / r1 4810~4880）；窗口平；acc 60.8→61.2%（12 对无塌方）。
- 非 exact（R9700 KL 0.0003）：按「prefill 算术改动必须过端到端接受率验证」的规矩，12 对 acc 持平通过（未跑 KLD）。
- **为什么以前判过它**：12-09 §61 时 HIP 上没这核（CUDA `mma.sync` → `__trap()` → 回退 FP32，只有一行日志）；§62 时它只收 int8 K+V，被 `--kv k8v4` 挡住；§76（k8v4 + 0004 q4v 补丁）只有 3 seeds × 1 轮，基准 seed11 的 84.7% 接受率是异常高样本、WMMA 只在 seed11 崩（44.1%），另两个 seed 持平/小升 → 均值 −11.9%，被误判「与接受率不兼容」。本轮 12 对复测 acc 无差；期间 KV 换 int8（§86）、草稿换 chain4b（12-11）+ vocab/q4 head（12-16），旧对照环境也不同了。
- 已上线（env `"STRATA_HIP_WMMA": "1"`，备份 `.bak-pre-wmma`）；冒烟 ready 10 s、日志出现 `STRATA_HIP_WMMA: the prompt attention on matrix cores on (gfx1100)`、短答 185.8 tok/s（drafts 68/119）、无报错无残留。

### 同轮负结果（别再试）

- `STRATA_HIP_FAST_DEC=1`：pp −0.18%、窗口 −0.52% 只 r0 有 → 噪声，不加。
- `STRATA_WMMA_GEMM=1`：prefill 4051→3888（−4.04%）→ 否（现役 hipBLASLt 64 行表更快）。
- `STRATA_PREFILL_RING` 128/192/256/384：pp −0.47%/+0.87%/−0.32%/−2.70%，窗口 +0.49~+2.04% 全差 → 否。

### 顺手查的（别花时间）

- 同参数 clang 资源报告扫热核 VGPR spill：fused_gr（T1–5 的 gr_down_q8_fast）、qsa_decode_attn、native_mmvq、verify_kernels、qsa_prompt_attn、native_bf16 全 0 spill；只有 T≥6 的 gr_down、iq_kernels 2 个实例、qsa_select 的 `block_topk_reg_kernel`（1 个实例）、rdna_gr_up 有 spill。
- 上游 q4_lite #9012（int8 KV attention 去 fp8 分支，256 VGPR/571 spill → 107/0，+2~5%）在 0.1.73 不适用：本树无 `STRATA_KV_FP8`，`attn_chunk_kernel<1,true>` 本就 0 spill。

### 顺带：EXPDEC 2048 几何 + IQ down（不采纳）

- 把 EXPDEC 扩到 q4_lite（n_embd 2048 / n_ff 512）并给 IQ 系 down 写了 `expdec_down_iq_kernel`；`iq_multi_parity` 25 组合 0 failures（逐位同）。
- 但 gfx11 默认 `EXP_MODE=8`（fused gate/up + LDS down）更快：重加权窗口 base 12.538 vs expdec 12.815（+2.2%）；
  单换 down（em=8 + `STRATA_EXPDEC_DOWN=1`）12.403 → 12.472（+0.55% 慢）→ 不采纳、生产未动。细节见 `docs/2026-12-16-expdec-2048-iq-down.md`。

### 顺带：两个 swift 档

- **swift-qwen4-q6k（512K 原生，同一个 qwen4 exe）**：同口径 A/B base pp 3761 / qsa 3760 / wmma 4465（**+18.72%**）；窗口 27.292 → qsa 26.982（−1.14%）/ wmma 27.088（−0.75%）；acc 67.5→72.9→71.4%（无掉点）→ 已同样上线 `HIP_WMMA=1` + `QSA_ROWS=1`（`.bak-pre-wmma`）。
- **swift-1.5-iq3_xxs（380K，flashnext exe）**：env 未设 HIP_WMMA → gfx11 默认集本来就开（11 个 matrix-core 开关 + WMMA 日志行）；QSA_ROWS 测了 −0.36% 噪声 → 不改。

文件：`docs/2026-12-16-qsa-rows-and-wmma.md`、`bench/qsa_rows_ab.py`、`bench/wmma_ab.py`、`bench/ring_ab.py`；`config/strata-qwen4-gsq-iq3xxs-512k-uncensored.json` 已更新。


## 2026-12-18：`ATTN_LANECELL` 方向之谜的根因——上游 0.1.83/0.1.84 构建的 int8 lane-cell kernel 大 spill（256 VGPR / 584）

v0.2.34 release notes 说 q4_lite build 去 `ATTN_LANECELL` 在 7900 XT 上 writing +17~29%（提交 b95b863d）。我们把这行默认改动合并进自编 0.1.73，实测反而 **−2.8% 窗口**（三臂 A/B：prod 13.157 ms / ctrl 同树重编 13.248 +0.69% / new 去 LANECELL 13.522 **+2.77%**，6 seeds × 2 轮，47K，300W）。
判别实验（ql184 同一个 exe，同口径）：默认 off 13.789 ms → `STRATA_ATTN_LANECELL=1` 16.973 ms（**+23.1%**）→ 0.1.84 里 lane-cell 确实慢；0.1.73 里同一开关反而是快 2~3%（12.69 vs 12.96）→ 是构建差异，不是工作负载差异。

**根因**（`llvm-objdump --offloading` 解 gfx1100 bundle + `llvm-readelf -n` 的 `.vgpr_count` / `.vgpr_spill_count`）：

| 构建 | `attn_chunk_kernel<1,LANE_CELL=true>`（int8） | `<1,false>` | `<0,true>` | `<2,true>` |
|---|---:|---:|---:|---:|
| 自编 0.1.73（clang24 10-22） | **108 VGPR / spill 0** | 36~53 | 100~103 | 103 |
| 上游 ql184 0.1.84 | **256 VGPR / spill 584** | 36 | 103 | 104 |
| 上游 ql183 0.1.83 | **256 VGPR / spill 584** | 36 | 103 | 104 |

- `kv_mode=1`（int8）和 `3`（k8v4）的 LANE_CELL 实例在上游构建里 256 VGPR 打顶 + 584 spill → 1 wave/SIMD + spill 流量 → 窗口 12.7→16.4 ms；`<0,true>`/`<2,true>` 两边都 103~104 无 spill。
- 所以上游的「+17~29%」不是 lane-cell 算法慢，而是**他们发布构建 codegen 大 spill 的绕行**；0.2.33→0.2.34 的「整体提升」也是同一件事（0.1.83 同样 spill）。我们构建 108 VGPR / 0 spill，lane-cell 本来 +2~3%（bit-identical scores）→ **不合并、不部署**，生产 exe 5779d653 未动，源码树已还原。
- 已排除本地 VPIPE 补丁：`STRATA_ATTN_VPIPE=0` 时 lane-cell 仍快（12.87 vs 13.14 ms）。

文档：`docs/2026-12-18-lanecell-spill-7900xt.md`；工具 `tools/vgpr_dump.py`；数据 `docs/logs/vgpr-2026-12-18.txt` + `docs/logs/{lc3_ab,lc184_ab,lanecell_ab,vpc_ab}.out`；脚本 `bench/{lc3_ab,lc184_ab,lanecell_ab,vpipe_ab}.py`。



## 2026-12-19：`__launch_bounds__` occupancy 提示扫描——默认 108 VGPR / 0 spill 就是最优

学 Avalon（llama.cpp fork）的 `__launch_bounds__(nthreads, occupancy)`（HIP 下 occupancy = waves/SIMD，1536 VGPR/SIMD）给 `attn_chunk_kernel` 扫第二参数 N：

| N | `<1,true>` VGPR / spill | 说明 |
|---:|---|---|
| 默认 | 108 / 0 | 基线 |
| 3 | 108 / 0 | cap 不绑定 |
| 12 | 110 / 0 | 同档（按 8 粒度归 112） |
| 15 / 16 | 96 / 18 | cap=1536/16=96，唯一把 VGPR 压下来的档 |
| 18 | 108 / 0 | 超 16 waves/SIMD 上限，被编译器忽略 |

A/B（47K real_zh，6 seeds × 2 轮，300W，重加权窗口 ms）：prod 13.070 / ctrl（同树重编）13.041（−0.22%）/ **occ16 13.280（+1.61%）**；另一轮 prod 13.039 / ctrl 13.077 / occ12 13.050（−0.2% vs ctrl，噪声内）。
→ 压 occupancy 换来的 18 spill 代价 > 收益，**默认不加第二参数即最优**，不采纳。

文档：`docs/2026-12-19-occupancy-hint-scan.md`；脚本 `bench/{occ_ab,occ12_ab}.py`；数据 `docs/logs/{occ_ab,occ12_ab}.out` + `docs/logs/vgpr-occupancy-2026-12-19.txt`。


---

---

## 文档



- [occupancy 提示（launch_bounds 第二参数）扫描：默认 108 VGPR / 0 spill 已是最优](docs/2026-12-19-occupancy-hint-scan.md) — N=15/16 → 96 VGPR + 18 spill → 窗口 +1.61%；N=12（110 VGPR）噪声内；不采纳

- [ATTN_LANECELL 方向之谜的根因：上游 0.1.83/0.1.84 构建的 int8 lane-cell kernel 大 spill](docs/2026-12-18-lanecell-spill-7900xt.md) — 同一份源码：上游 256 VGPR/584 spill vs 自编 0.1.73 108/0；上游 +17~29% 是 spill 绕行，我们构建开了反而快 2~3%

- [trellis vs 表查家族：四家引擎同卡横向查证](docs/2026-12-11-trellis-vs-table-quant-gfx1100.md) — 本机 4,670 已是 trellis 家族在 gfx1100 上最快（EXL3 只有 505–1,180）；同模型在 RTX 3090 上是 5,057，只差 7.6%

- [草稿器怎么选：MTP 与 DFlash2 的内容分工](docs/2026-12-11-drafter-selection.md) — 代码类 DFlash2 赢 32%，叙述类 MTP 赢 8%；市面更高接受率的草稿器全是 MLX/CUDA

- [TTFT 与 Swift Flash-Next 重编](docs/2026-12-10-ttft-and-swift-flashnext.md)

- [验证工具说明](bench/README-validation.md) — 四个 harness：`wpe_ab.py` / `kld_downiq.py` / `speccheck.py` / `mtp_vs_df2.py`
- [MTP 草稿层：前向对齐、链式微调、软蒸馏定案](docs/2026-12-11-mtp-forward-alignment.md) — 4/4 轮 argmax 对齐；链式 +4.2% tok/step；软蒸馏与策略旋钮双双证伪
- [别人的 7900 XTX 跑 Balanced 只有 5–7 tok/s：elastic KV 吃专家前缀](README.md#别人的-7900-xtx-跑-balanced-只有-57-toksielastic-kv-吃掉专家前缀2026-12-13-上游诊断)

---

---

## 上游讨论（Strata 上游 issue / PR 里的回帖）

- [#8136](https://github.com/Niko1221/Strata/issues/8136#issuecomment-7669641711) — Balanced `.strata` 8.8 tok/s 的 elastic-KV 专家前缀机制
- [#9571](https://github.com/Niko1221/Strata/issues/9571#issuecomment-7669639503) — 同悬崖的诊断 + 0.1.76 vs 0.1.79 对拍设计
- [#9405](https://github.com/Niko1221/Strata/issues/9405#issuecomment-7669953118) — 同卡同档 134 tok/s 的对照数据
- [PR #9769](https://github.com/Niko1221/Strata/pull/9769#issuecomment-7774383244) — gfx1100 hipBLASLt 100500 Qwen4 表：ppkrol 第二台 7900 XTX 验证（+34–40% prompt）并合并 30 行为 62 行 shipped 表
- [PR #6813](https://github.com/Niko1221/Strata/pull/6813) — prefill 批事件补丁（+22.3% at 47K）； [PR #6862](https://github.com/Niko1221/Strata/pull/6862) — 对应 bench-results
- [#5785](https://github.com/Niko1221/Strata/issues/5785) — longctx-proxy 介绍； [#2725](https://github.com/Niko1221/Strata/issues/2725) — RX 7900 XT (Windows HIP) 社区基准

---

## 同作者的其他仓库

- **[qwen4-7900xt-strata-tuning](https://github.com/abddba1313-art/qwen4-7900xt-strata-tuning)** — 单张 RX 7900 XT 上跑 Qwen4-35B-A3B 的 Strata 全记录：**4,733 tok/s @47K prefill**、178.9 tok/s decode、逐核 golden test，20 节踩坑与回滚
- **[longctx-proxy](https://github.com/abddba1313-art/longctx-proxy)** — 长上下文任务监测：先量出模型到底记得多少，压缩排第二
- **[ImeBridge](https://github.com/abddba1313-art/ImeBridge)** — Windows 离线输入翻译桥，单 exe + GGUF，不要 Ollama
- **[Strata-1](https://github.com/abddba1313-art/Strata-1)** — Qwen3.8-Flash-Next 一键安装（Windows / Linux），本地 OpenAI / Anthropic 端点


## 2026-12-20：并发专版（16K / 8 槽）＋ WDDM 溢出核对 ＋ 磁盘持久化前缀 KV

- 文档：`docs/2026-12-20-concurrency-edition.md`（机制/显存账/对照表/复现）
- 补丁：`patches/0020-batch-prefill-chunk.patch`（`STRATA_BATCH_PREFILL_CHUNK`：仅 batch 槽解码时压小读取块，单流不变）
- 配置：`config/strata-qwen4-gsq-iq3s-16k-conc8.json`（16K 上下文、`--batch 8`、`--prefill 16384`、`--vram-reserve-mib 256`、`--conversation-spill-persist`、`STRATA_BATCH_PREFILL_CHUNK=7168`）
- 结果：单流 6175-token prompt 3113.4 tok/s prefill / 179.4 tok/s decode（现役同时刻 3062.3 / 176.0）；8 并发端到端 98.3 tok/s（20.8 s / 2048 tok），稳态批窗 7.78 rows × 23.51 ms = 330.9 tok/s，10240 专家全驻留
- 同轮：WDDM 无溢出（Shared +1.0 MiB）；`--conversation-spill-persist` 重启复用 6155/6159 token（131 ms vs 2073 ms）

---

## 2026-12-20：NemoChonk-Nano-95B-A7B（GSQ-RCO IQ3_XXS）—— IQ 解码核 + 混合量化专家 + CPU 视觉（自编 strata-nemochonk 0.1.85 HIP）

- 文档：`docs/2026-12-20-nemochonk-nano-95b-iq3xxs-hip.md`（块布局/公式/内核映射/验证）
- 补丁：`patches/0021-nemochonk-iq-hip-cpu-vision.patch`（v0.2.35 原版 → 加 IQ2_XXS/IQ2_XS/IQ3_XXS 解码核、MXFP4_BLK×IQ 混合专家对、CPU 视觉、Windows UTF-8 argv）
- 实跑（7900 XT 20GB）：加载 25~31s；dense 4.32GiB + 专家 14.06GiB VRAM（233/512 槽/层）+ host 30.9GiB；短答 tg 18~40 tok/s，长答（MTP Q8_0 原文件，d=2）52.8 tok/s，MTP 接受 91.7%（短）/33.1%（长）；CPU 视觉 280² 1.5-1.7s、840² 18.6s
- mmproj BF16→Q8_0（1.83GB）走 CPU；MTP 无需 Q4（引擎只读 blk.40.* ≈1.8GB，1.71GB 已是 MXFP4，草稿头复用主模型 Q6_K output）
