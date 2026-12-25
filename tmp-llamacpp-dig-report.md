# llama.cpp 增量调研报告（Radiance fork / gfx1100 RDNA3 MoE decode 视角）

生成：2026-12-25 16:38 (+08:00) · 子代理 llamacpp-dig
基线：本地克隆 `E:\software\llamacpp-main`，HEAD = f561c916a（= PR #35400 head，注意：**不是 #35514**，见 §2），range = `f561c916a..origin/master`（上游默认分支是 master，不是 main）。共 ~150 commits，2026-12-21 → 12-25。

---

## ① 24h+ 增量清单（碰 HIP / 与 fork 对应的提交）

### 已合入 master、直接碰 HIP 代码路径

| commit | PR | 日期 | 内容 | fork 相关性 |
|---|---|---|---|---|
| `2cd6e67b0` | #35431 | 12-22 | CUDA: dp4a MMQ 改用 mma data layout；统一 mma+dp4a 函数、删 D2S6 src1 layout；重写 `ggml/src/ggml-cuda/mmq-config-{gcn,rdna2,rdna3,rdna3-5,rdna4}.cuh`。RDNA3 侧实际变化：IQ1_S 的 SRAM layout Q8_0→Q8_1、MXFP4 Q8_1→Q8_0；**Q4_K/Q6_K 行未动**（grep diff 无 Q4_K 行） | 低：我们 decode MoE 主核是 `libr3d/r3dh_moe_gemm_iqr.hip`（不走 MMQ），权重 Q4_K 的 MMQ config 未变 |
| `5c9cd370b` | #33149 | 12-22 | UE4M3/F8_E4M3 → fp32 软件解码：`__HIP_DEVICE_COMPILE__` 下 F8_E4M3 用无分支 ldexpf（inline-constant quiet NaN 0xFFFFFFFFu）；CDNA 保留 ldexpf+zero/NaN guard；**RDNA 保留 bit-construct 路径**（`ggml/src/ggml-cuda/common-float.cuh`） | 无：我们权重/KV 非 fp8 类型；gfx908 的 occupancy 教训（VGPR 常数）可作模式参考 |
| `532f04bf6` | #35468 | 12-23 | HIP/CUDA: 行宽超 shared memory 时 argsort 走 global memory（`ggml/src/ggml-cuda/argsort.cu` +140 行） | 低：采样路径，非 decode 主链 |
| `24dd489d8` | #35594 | 12-23 | HIP: NVFP4 权重解码跨 unrolled MMVQ 列复用（remap UE4M3 0x7F，去 early return 让 LLVM 复用 permutation/scale）；仅 `common-float.cuh` 2+/3- | 无：NVFP4 专用 |
| `7106edaff` | #35322 | 12-22 | HIP: 小行批量并入 staged upload chunk（strided row 逐行 memcpy 合并；`ggml-cuda.cu` 45+/15-） | 无：CPU→GPU 上传/启动路径，全驻留 decode 不经过 |
| `e4b54f391` | #26468 | 12-24 | **ggml: fuse soft_max sweeps**——CPU `ggml-cpu/ops.cpp` 的 `ggml_compute_forward_soft_max_f32` 从 6 遍（cpy/scale/mask/max/exp/normalize）折成 copy+scale+mask 一遍直写 dst + exp 原地；删 scratch 预留；覆盖 attention-score softmax（FA 关时）、MoE routing softmax、sampler softmax | 见 §3 判决（lead 点名项） |

### DFlash / DFlash2 相关（fork 有 DFlash2 drafter）

| commit | PR | 日期 | 内容 |
|---|---|---|---|
| `58b4833a3` | #35371 | 12-21 | llama: 删 DFlash2 冗余 copy/repeat——`src/models/dflash2.cpp` 中 contiguous 临时拷贝改 strided tensor view（`ggml_view_3d+ggml_cont` → `ggml_view_4d`；weight tap 选择改 token stride view），selector 的 `ggml_repeat` 改 GGML broadcasting。减临时分配、内存流量与 kernel launch。自注「correctness and performance validation pending」 |
| `1d113fe07` | #35642 | 12-24 | llama: DFlash target features 改在 target device 上 gather（`src/llama-context.cpp` +20、`src/models/dflash.cpp` +14） |
| `841b0c287` | #35189 | 12-22 | fit: 测 DFlash draft contexts、--moe-cache-fit 保留 draft ubatch（common/fit.cpp，工具链） |

### 未合入的新 HIP/RDNA open PR（12-18 以来，API search 57 命中，筛后）

- **#35769**（Annieren，draft，12-24）：RDNA 3.5（gfx1150/51/53）F16 K/V cache 行尾加 128 B padding，长上下文 decode 大幅提速（SmolLM2-1.7B @8064 prefix −38.7%，Phi-4-mini −24.2%/−19.6%；Qwen3-4B 仅 −2%）；`LLAMA_KV_PADDING` 运行时开关；仅 eligible 的独立 device-resident 非转置 F16 K/V。**gfx1100 不在目标列表**。
- **#35807**（holden093，12-24）+ issue **#35805**：HIP graph executables 改为重新实例化而非 update；对应 bug「ROCm: VRAM grows on each HIP graph update」。
- **#35672**（12-23）：`GGML_HIP_EXPORT_METRICS` flags 真正应用到编译（构建修复）。
- **#35127**（12-18，feature request）：decode 时用 `hipExtAnyOrderLaunch` 发独立 kernel。
- **#35190**（clarkbox，5 comments，assigned IMbackK）：RDNA4 MMVQ warp 按行长调宽——RDNA4 专用。
- **#35126**（12-18，FR）：RDNA3.5 全 batch size 用 MMQ 跑 Q6_K。

---

## ② PR / issue 现状

**先纠一个背景错**：#35514 **不是**我们的 kv_rows PR——它是 ex25 的「ggml-cpu: optimize LIGHTNING_INDEXER with tiled SIMD GEMM」（open，mergeable=True，1 comment = ex25 自己 12-23 求 CI approval，0 review comments）。我们的 kv_rows PR 是 **#35400**。

| 单 | 现状 |
|---|---|
| **#35400**（我们，HIP: enable kv_rows FA on RDNA3/RDNA4） | open，mergeable_state=**unstable**，0 review comments，updated 2026-12-24T23:39Z。**CI 复核（actions/runs?head_sha=66e8758）：16 个 run 中 14 个主 workflow（CI cuda/cpu/wasi/wasm/hexagon-stub、Server、Behavior Check、Code Style、flake8、HIP quality check 等）全部 `completed/action_required`——排队自 2026-12-23T08:03Z 起等维护者批准首次 contributor run，从未真正执行**；只有 labeler + video-demo 两个 pull_request_target bot run 成功；combined status = pending。旧记录「CI 三 job 全绿」已失效（应是早先 head sha 上的旧 run 或记忆偏差）。行动项：像 ex25 在 #35514 那样留言请维护者 approve workflows。我们在 12-22 的评论（q4_0 NaN 归因：HEAD~1 基线 245 FAIL vs 分支 246 FAIL，全部 type_K=q4_0&type_V=q4_0；MUL_MAT q4_0 3663/3663 过 ⇒ PR 无责）仍是唯一评论，无人回。 |
| **q4_0 FLASH NaN 悬案** | **未找到独立 issue**（搜 "FLASH_ATTN q4_0 NaN" type:issue since 12-10 = 0 命中；zhuchiheng/clarkbox 名下 12-15 以来也仅此两 PR）。讨论现存于 #35400 评论。相邻 open 单：**#35241**（Fox-7th，12-19，quantized KV cache 把 NaN 行变 0，q8_0/q4_0/q5_0 跨 backend 不一致，1 comment）、**#35290**（lingquan11 PR，12-20，q8_0/q4_0/q5_0 block quantization 传播 NaN，0 comments）。上游无新动作。 |
| **#35514** | 见上，非我方单，无需跟。 |

---

## ③ 判决表

| 发现 | 判决 | 理由 + 锚点 |
|---|---|---|
| `58b4833a3` #35371 DFlash2 删冗余 copy/repeat | **搬** | 与 fork 的 DFlash2 drafter 直接同构（`src/models/dflash2.cpp:78-110, 166-176`）；graph 级改动、零 kernel 新代码；减 draft 路径的 cont/repeat kernel。注意上游自注 validation pending，搬后跑 greedy 对齐。先 diff fork 的 dflash2.cpp 分叉度 |
| `1d113fe07` #35642 DFlash target features device 侧 gather | **搬（次优先）** | `src/models/dflash.cpp` + `src/llama-context.cpp`；drafter 特征 gather 放 target device，省 host 往返。与上一条同域，一起评估 |
| `e4b54f391` #26468 fuse soft_max sweeps | **冻存** | 纯 CPU `ggml/src/ggml-cpu/ops.cpp`（+`ggml-cpu.c` 删 1 行）——HIP 侧无对应物。fork 的 attention softmax 已折进 `libhalo/halo_attn_*` FA kernel，无独立 SOFT_MAX 可省；仅当 MoE routing/sampler softmax 落到 CPU backend 时才有小收益。**halo_attn_* 无对应机会**（lead 问题 4 的答案：没有，上游改的是 CPU 标量路径） |
| `2cd6e67b0` #35431 dp4a MMQ mma layout | **冻存** | Q4_K MMQ config 未变；decode MoE 走 `libr3d/r3dh_moe_gemm_iqr.hip` 不经 MMQ。仅当将来把某 dense 投影切 MMQ 时再回看 `ggml/src/ggml-cuda/mmq-config-rdna3.cuh:148-160, 246-258` |
| `5c9cd370b` #33149 UE4M3/F8_E4M3 fp32 decode | **冻存** | 非 fp8 权重无收益；「bit-construct 常数占 VGPR 致 occupancy 回归、ldexpf 单指令更优」是 RDNA 寄存器压力模式参考（`ggml/src/ggml-cuda/common-float.cuh`） |
| `7106edaff` #35322 staged upload 批量 | **不搬** | 上传/启动路径，全驻留 decode 不经过 |
| `24dd489d8` #35594 NVFP4 MMVQ | **不搬** | NVFP4 专用 |
| `532f04bf6` #35468 argsort global memory | **不搬** | 采样路径，宽行场景我们没有 |
| `841b0c287` #35189 fit DFlash 度量 | **冻存** | common/ 工具链，非推理热路径 |
| **#35769** KV 行 128B padding | **冻存（概念）** | 目标是 gfx1150-53 非 gfx1100，且我们 KV 是 i4r 非 F16；但「行长对齐消除 stride/bank 冲突换长上下文 decode −20~38%」的思路对 `libhalo` KV 读取布局值得留档，等它在 RDNA3 泛化或我们 400K 上下文 KV 布局重排时启用 |
| **#35807/#35805** graph 重实例化 + VRAM 增长 | **观察** | 若 fork 有频繁 graph update（speculative/DFlash 切换）再对照；目前 decode 图稳定 |
| **#35672** EXPORT_METRICS 构建修复 | **可搬（顺手）** | 纯 cmake/编译 flags 修复，若我们用 metrics profiling 则搬，成本≈0 |
| **#35127** hipExtAnyOrderLaunch decode | **观察** | FR 无实现；decode 独立 kernel 乱序提交与我们 225 tok/s 的 barrier 问题（barrier 2.4x）同题，值得等实现 |
| #35241 / #35290（q4_0 NaN 相邻单） | **观察** | 上游无人认领 FLASH q4_0 NaN 本体；#35290（block quant 传播 NaN）若合入可能改变 q4_0 量化端行为，届时重跑 245-FAIL 基线 |

---

## ④ 一句话总结

24h+ 增量里真正值得动手的只有 **DFlash2 两连（#35371 删冗余 copy + #35642 device 侧 gather）**——直接落在 fork 的 drafter 同构文件上；soft_max fusion 是纯 CPU 改动（halo_attn 无对应机会）；其余 HIP 提交（MMQ layout、fp8 decode、NVFP4、upload、argsort）对 Q4_K 全驻留 decode 均为 no-op 或冻存；我们的 #35400 仍 0 review、head 上 14 个主 workflow 全部卡在 action_required（12-23 08:03Z 起等维护者批准，从未执行；「三 job 全绿」是旧账），q4_0 FLASH NaN 悬案上游依然没有独立 issue。

---
*API 调用 ~20 次（超 brief 预算，含 lead 追加的 #35400 CI 复核 2 次）；代理 127.0.0.1:7890，`C:\Windows\System32\curl.exe --ssl-no-revoke`；中途撞三次 per-IP 限流（代理出口 IP 轮换），sleep 60s 重试解决。*
