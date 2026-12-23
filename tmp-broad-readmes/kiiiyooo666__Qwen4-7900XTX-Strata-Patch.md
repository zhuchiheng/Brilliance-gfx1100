# Qwen4-35B-A3B 7900 XTX 320K Windows HIP Optimization Patch (`Strata`)

本仓库整理自 **RX 7900 XTX (24GB, gfx1100) Windows HIP** 环境下对 **Qwen4-35B-A3B (`GSQ-RCO-IQ3_XXS`)** 进行 84 轮调优的轻量源码补丁与复现配置，基于开源项目 [Niko1221/Strata](https://github.com/Niko1221/Strata)（基准提交 `7f7dda380`，MIT 协议）。

> ⚠️ **适用范围必读**
> 1. **仅发补丁源码（`strata-qwen4-gfx1100.patch` ≈ 241 KiB）**：包含对 23 个引擎/内核文件的改造（`+2784 / -302` 行）。所有 AMD HIP 显卡（RDNA3 / RDNA4 等）均可根据自身 `gfx*` 架构重新编译受益；有 `#if defined(STRATA_USE_HIP)` 宏保护，不破坏 CUDA 分支，但 N 卡用不上 RDNA Wave32 专属内核。
> 2. **启动参数强绑定 24G 显存 + 32G 内存**：文末 `--max-context 327680`、`--expert-cache 10240`、`--vram-reserve-mib 448`、`--ple-io ram` 是按 **23,748 MiB WDDM 显存预算** 极限压榨的参数。如果你的显卡低于 24G、系统内存不足 32G 或桌面占用了较多显存，请不要硬抄极值，交给你的 AI Agent 按剩余显存自适应微调。
> 3. **模型权重需自行下载**：本仓库不含任何模型权重或控制向量，请自行准备 `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`、`DFlash2 (q4_0-selq4)` 与可选去审查控制向量（12..29 层）。

---

## 核心优化思路（23 个文件）

1. **构建去分支与排雷（`0.1.76-nofp8`）**
   - 编译关闭 `-DSTRATA_KV_FP8=OFF`，消除 INT8 KV 解码热路径里的 FP8 判断分支；
   - 修复 RDNA3 Wave32 下 `__permlanex16` 导致的乱码问题（改为 `__shfl_xor_sync`），补齐 `h11p` 单行内核精度缺陷。
2. **PreFill 吞吐突破 5000+ tok/s（Patch 7A/7B）**
   - 补齐 40 层 `IQ3/IQ2` MoE 的 `MOE_SH9` 与 fused prefill（`moe_fused_iq.cu` / `moe_p1a.cu`），避免预填充退回 FP16；配合 `--prefill 10240` 预填充暴涨约 40%。
3. **Verify 单步压进 10ms（Patch 8~12）**
   - **QSA 索引复用与 110K 双图分流**（`QSA_INDEX_SHARE=1`、`STRATA_SELECT_LONG=1`）：消除超长上下文注意力延迟衰减；
   - **SWAR 半波解包 & 算子全融合**：`IQ3_XXS` 半波解包 + 半波 Down、`GDN_FUSE_QKVZ=1`、`QSA_FUSE_KV=1`、`FUSE_CONVAB=1`、`FUSE_HEAD_GR=1`；
   - **单波无原子锁归约 + DFlash2 特化**：`rdna_gr.cu`（`STRATA_GR_RDNA_V3=3`）去掉全局原子锁，`DF2_Q4_FAST=1` 去冗余归约；
   - **HIP 路由调度合并**：`HIP_ROUTE_PLAN=1`（`route_and_plan_256x8`）单步节省 40 次 Kernel Launch。

---

## 实测成绩（`Q-084` 冠军，锁定 `--kv int8` + `STRATA_HC_Q8=0`）

测试平台：`AMD RX 7900 XTX (24GB, Windows HIP gfx1100)` + `31.3 GiB RAM` + `6C12T CPU`

| 测试维度 | 实测结果 | 备注 |
| :--- | :--- | :--- |
| **PreFill 预填充** | **4,720 ~ 5,780.5 tok/s**（冷态 256K 达 **5,085.6**） | 全档免退回 |
| **Verify 单步延迟** | **9.34 ~ 9.91 ms**（32K / 64K / 128K / 192K / 256K） | 全 5 档首次破 10ms |
| **合成基准解码** | **Short 337.1**（Math 395.5）/ **4K 230.0** / **256K 178.8** | 显存余 `1433 MiB` |
| **质量与长程校验** | **12/12 单针 + 196K 3/3 多针 + 长 Math/Code 全 PASS** | 零乱码、`HC_Q8=0` |
| **DSH 真实写代码** | 加权均速 **246.2 tok/s**（128K–192K **265.2**，峰值 **349.8**） | 91 步 / 33.4 万 token，96.8% 缓存复用 |

---

## 如何应用与编译（含 AI Agent 一键复现提示词）

### 手动应用与编译步骤

```bash
git clone https://github.com/Niko1221/Strata.git
cd Strata
git checkout 7f7dda380
git apply /path/to/strata-qwen4-gfx1100.patch
```

**Windows HIP / ROCm 示例 CMake 参数**（非 7900 XTX 请将 `-DCMAKE_HIP_ARCHITECTURES` 替换为你自己显卡的架构，例如 RDNA4 `gfx1201` 等）：

```bat
cmake -G Ninja -S Strata/engine -B build-hip-nofp8 ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DSTRATA_GEOMETRY=q4_lite ^
  -DSTRATA_KV_FP8=OFF ^
  -DSTRATA_ENABLE_HIP=ON ^
  -DSTRATA_ENABLE_CUDA=OFF ^
  -DSTRATA_ENABLE_SYCL=OFF ^
  -DSTRATA_BUILD_TESTS=OFF ^
  -DSTRATA_BUILD_SPLIT=OFF ^
  -DSTRATA_NATIVE_EXPERTS=ON ^
  -DSTRATA_PORTABLE=ON ^
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 ^
  -DCMAKE_C_COMPILER="%ROCM_PATH%/bin/clang.exe" ^
  -DCMAKE_CXX_COMPILER="%ROCM_PATH%/bin/clang++.exe" ^
  -DCMAKE_HIP_COMPILER="%ROCM_PATH%/bin/clang++.exe" ^
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="%ROCM_PATH%" ^
  -DCMAKE_PREFIX_PATH="%ROCM_PATH%" ^
  -DCMAKE_HIP_FLAGS="--rocm-path=%ROCM_PATH% --rocm-device-lib-path=%ROCM_PATH%/amdgcn/bitcode -isystem <WIN_HIP_SHIM>"

cmake --build build-hip-nofp8 --target strata strata-device tune_hipblaslt -j 4
```

### 给 AI Coding Agent 的一键指令模板

把本仓库地址或补丁文件发给你的 AI Agent（如 Claude Code / Codex / Antigravity），直接附带以下说明即可：

> 请帮我基于 `https://github.com/Niko1221/Strata`（commit `7f7dda380`）应用 `strata-qwen4-gfx1100.patch` 补丁并编译：
> 1. 先检查我本机的显卡型号与架构代号（如 Windows/Linux HIP `gfx*` 或 CUDA），将 `-DCMAKE_HIP_ARCHITECTURES` 适配为我当前设备并保留 `-DSTRATA_KV_FP8=OFF` 完成编译；
> 2. 运行参数参考仓库里的 `config-q084-example.json`；
> 3. 请检测我本机的可用显存与内存，若显存小于 24GB 或内存不足 32GB，请帮我自动回调 `--max-context`、`--expert-cache`、`--vram-reserve-mib` 和 `--prefill`，验证长文本精度与无显存警告后再落地配置。

---

## 启动参数与客户端配置参考

详细 JSON 模板见 [config-q084-example.json](./config-q084-example.json)。

关键环境变量（完整列表见示例配置）：
- **保精度**：`STRATA_HC_Q8=0`、`STRATA_Q8_PACKED=0`、`STRATA_Q6_PACKED=0`
- **内核融合与调度**：`STRATA_QSA_INDEX_SHARE=1`、`STRATA_SELECT_LONG=1`、`STRATA_SELECT_LONG_AT=110000`、`STRATA_GDN_FUSE_QKVZ=1`、`STRATA_QSA_FUSE_KV=1`、`STRATA_GR_RDNA_V3=3`、`STRATA_DF2_Q4_FAST=1`、`STRATA_HIP_ROUTE_PLAN=1`

DSH 客户端压缩配合建议（`cordis.patch.yml`）：
- `contextWindow: 327680`（320K）
- `thresholdRatio: 0.8545`（约 280K tokens 触发自动压缩），`headroomTokens: 0`

## 协议与致谢

- 上游核心项目：[Niko1221/Strata](https://github.com/Niko1221/Strata)（[MIT License](./LICENSE)）
- 模型权重由社区量化提供，使用时请遵循对应模型开源协议。
