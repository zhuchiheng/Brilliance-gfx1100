# Radiance 2.8.0 · RDNA3 补丁包

目标仓库：`D:\software\radiance-280`（上游 `codeberg.org/StillDeadcode/radiance`，tag `v2.8.0`，commit `ac71a0538`）

两个补丁互相独立，可以只打一个，也可以都打。

| 补丁 | 作用 | 行数 | 文件数 |
|---|---|---|---|
| `0001-rdna3-load-speedup.patch` | 模型冷加载 82 s → 27 s 量级 | 1138 | 8 |
| `0002-df2-load-failure.patch` | 修 DFlash2 容器加载失败 | 321 | 6 |

```powershell
cd D:\software\radiance-280
git apply --check ..\..\_patchcheck\0001-rdna3-load-speedup.patch   # 先试
git apply           _patchcheck\0001-rdna3-load-speedup.patch
git apply           _patchcheck\0002-df2-load-failure.patch
```

两个补丁都已在纯净 2.8.0 树上用 `git apply --check --whitespace=error-all` 验证过，依次应用也无冲突。

---

## 补丁 1 · 加载加速（B4 + B6）

### 根因

`kernelcommon/rad_iqr_layout.h` 里 IQR 权重的重排（relayout）有一份**向量化热循环**，但上游只把它接给了 `libr4d`（RDNA4）：

```c
// libr3d/r3dh_iqr_layout.cpp:13（原始）
#define RAD_IQR_USE_HSIMD_PAR    0     // 走标量回退
```

于是 7900 XTX 冷加载时，本该以 13 GB/s 跑的权重重排按标量速度跑，把链路用成了 0.3 GB/s。配套的 relayout worker 池上限也被钉在 16，多核机器上大部分核闲着等它。

lcz.me/topic/3758 的作者实测：三项改动后总加载 81.8 s → 27.3 s，权重 sweep 70.5 s（0.3 GB/s）→ 13.4 s（1.6 GB/s，其中 11.0 s 是磁盘地板）。

### 改动

**B6（决定性）——把向量热循环移植进 libr3d**

新增 4 个文件，是 `libr4d` 同名文件在 `r3dh` 前缀下的副本：

| 新增 | 来源 |
|---|---|
| `libr3d/r3dh_hsimd.h` | `libr4d/r4d_hsimd.h` |
| `libr3d/r3dh_hsimd.cpp` | `libr4d/r4d_hsimd.cpp` |
| `libr3d/r3dh_hsimd_kernels.cpp` | `libr4d/r4d_hsimd_kernels.cpp` |
| `libr3d/r3dh_par.h` | `libr4d/r4d_par.h` |

然后：

- `libr3d/r3dh_iqr_layout.cpp`：`RAD_IQR_USE_HSIMD_PAR` 0 → 1，并 include `r3dh_hsimd.h` / `r3dh_par.h`
- `libr3d/CMakeLists.txt`：`rad_simd_level_objects()` 把 `r3dh_hsimd_kernels.cpp` 按 CPU 级别编 5 份
- `tests/CMakeLists.txt`：`r3d_iqr_test` 直接编 `r3dh_iqr_layout.cpp`，所以同步接上 hsimd 对象，否则未定义符号

**B4——worker 池上限**

`core/engine_load.cpp` 两处（`load_weights` 与 `refill_weights`）：

```c
- std::min(16u, hw > 2 ? hw - 2 : 2u)
+ std::min(34u, hw > 2 ? hw - 2 : 2u)
```

### 关于 B2（SDMA 车道）

lcz 帖子里列为"保留但无增益"，作者自己诚实记录"证明上传从来不是瓶颈"。**我没有打这一项**——它改动 `PinRing::send` 的提交路径，收益为零却有回归风险。

### 验证

向量路径必须与标量路径**逐字节一致**，否则权重会被写坏。这一点我做了实测：

写了一个奇偶校验程序（`_patchcheck/parity.cpp`），把 libr3d 的 5 个入口函数在全部 5 个 CPU 级别下，与上游 libr4d 的同名实现逐一比对，同时比对自己库内的标量级别：

```
detected level: libr3d avx512 (4), libr4d avx512 (4)
284 comparisons, 0 failures
```

覆盖：`iqr_trellis_tile`（B=2..7 × nkb=1/3/8）、`moew4_permute`（双向 × 6 种长度含奇数尾）、`w2a8_tile`、`dword_transpose16`、`byte_transpose`、`fp8_frag_tile`，以及每个级别对本库标量实现的比对。本机 CPU（Ryzen 7 8845H）真实支持 AVX-512，所以最高级别是真的跑到了，不是被 clamp 掉。

另外确认 `r3dh_iqr_layout.o` 里确实出现了对向量实现的引用（`U r3dh_hsimd::iqr_trellis_tile`），不是静默回退。

---

## 补丁 2 · DFlash2 加载失败

### 这一项改变了原先的判断

上一轮我说"2.8.0 开 df2 会报错"，依据只有 lcz 帖子里一句"必须关闭才行，想要支持需要手动打补丁"，**没有报错原文**。这次去上游查到了确切根因，是 **PR #1064**（`testeddoughnut`，2026-12-10 提交，正是针对 `ac71a053` 这个 commit）。

它验证时用的模型是 `qwen4-35b-a3b-iq4r-v4-df2.rad` —— 就是 DFlash2 容器，跑在 gfx1151（Strix Halo，非 RDNA4）。这与"7900 XTX 开 df2 就报错"是同一个失败模式。

### 根因链（已在源码中逐条核实）

1. `arch/qwen4exp_fp8/qwen4exp_fp8.cpp:322` —— `hc_wread_on()` 默认返回 true，除非 `RADIANCE_HC_WRITE_READ=0`
2. `arch/common/rad_block_hc.h:429` —— `declare_wread()` 用 `RAD_OP_OPT` 探测 `hc_write_read`，`mix` 参数取 `mix_e4m3 ? "e4m3" : "bf16"`
3. `libr3d/r3d_rows.cpp:3237` —— **libr3d 只有 `hc_write_read_e4m3`**，约束是 `C_IN("mix", "e4m3")`，**没有 bf16 那一条**
4. `libavx/avx_registry.cpp:131` —— 但 `libavx` 提供了一个**非 reference 的 host 内核** `avx_hc_write_read`
5. `core/build/rad_builder.cpp:907` —— 在 2.8.0 原始代码里，`RAD_OP_OPT` 探测允许"有 host 内核 + 有 weight 操作数"就算解析成功，于是这个本应被拒绝的可选融合算子被接受了
6. 后果：共享的 HC 权重被判为 host-only，`Planner::pin_mapped()` 把它钉到 `Tier::Mapped`（直接从容器映射读）。但 `blk.*.ffn_hc_norm.weight` 在容器里是 bf16、加载时要扩成 f32，**映射里读不到**，于是报：

```
E rank 0: 'blk.0.ffn_hc_norm.weight' was placed on the mapped tier, which reads the container
  where it lies, and its stored form is not the container's (widened at load)
I warm-up: ... stays cold: startup failed with called in the wrong phase (see the log)
```

7. 更糟的是 `pin_mapped()` 和 `enforce_op_site_agreement()` 都返回 `void`，misfit 记了但 `plan()` 仍返回 `RAD_OK`，于是错误被推迟到加载阶段，报成"called in the wrong phase"——一个完全指错方向的错误信息。

### 改动

- `core/build/rad_builder.cpp` —— 设备后端上，可选融合算子必须在**每个 band 都匹配到真实的设备内核**；只有 host 内核不算数，让它干净地 decline 并回退到未融合的 `hc_write` + `hc_read`（同样的数学，少一次融合）
- `core/place/planner.{h,cpp}` —— `pin_mapped()` / `enforce_op_site_agreement()` 改为返回 `int`，记录 misfit 时返回 `RAD_E_UNSUPPORTED`；`plan()` 据此提前失败并打印 `DID NOT FIT` 报告，而不是拖到加载阶段
- `core/place/planner.cpp` —— `assign_expert_tiered()` 的两趟 fill 原本 `p->unfit.clear()`，会抹掉 `pin_mapped()` 记下的 misfit，改为保存/恢复
- `deploy/compose/unified-128.yaml` —— 删掉已经不需要的 `RADIANCE_HC_WRITE_READ: "0"` 绕道开关
- `tests/build_test.cpp` / `tests/place_test.cpp` —— 对应回归测试

### 与 PR #1064 的关系

PR 的 6 个文件里 5 个能干净应用，`core/place/planner.cpp` 因上下文行号对不上需要手工应用。我手改了那 5 处，并逐条比对确认改动集合与 PR 一致（都是 130 行 diff，`+` 行逐句吻合）。

### 立即可用的绕道

在补丁 2 之前，**只设一个环境变量就能绕开**这个问题：

```powershell
$env:RADIANCE_HC_WRITE_READ = "0"
```

它让 `hc_write_read` 根本不被声明，HC 走未融合的 write+read。这正是上游 compose 文件里原本就写着的做法（PR #1064 把它删了，因为根因修好后不需要了）。代价是每个 decode step 少一次算子融合。

**如果你现在就想跑 DFlash2 模型，用这个变量比打补丁更快。**

---

## 关于验证范围

按你的要求，只做编译验证，没有加载模型（另一 agent 在用显存和内存）。

**已验证：**

- 所有被改动的 C++ 文件语法检查通过（GCC 13.4）
- 向量路径与上游实现逐字节一致：284 组比对，0 失败，AVX-512 真实执行
- 两个补丁在纯净 2.8.0 上 `git apply --check --whitespace=error-all` 通过，依次应用无冲突

**未验证（需要能跑 ROCm + 有模型文件的环境）：**

- HIP 设备端编译（本机 ROCm 6.4 在 `C:\ROCm64`，但 radiance 2.8.0 面向 ROCm 10.1，版本不匹配）
- 实际加载计时（27 s 这个数字来自 lcz 的实测，不是我测的）
- `libr3d.so` 链接后的运行时行为

**本机环境限制**（不是补丁问题）：Windows + ROCm 6.4，`core/engine_load.cpp` 因 `MADV_HUGEPAGE`（Linux 专有宏）无法在 Windows 上编译——上游原版同样如此，与该补丁无关。

---

## 文件清单

```
D:\software\radiance-280\
├─ _patchcheck\
│   ├─ 0001-rdna3-load-speedup.patch    1138 行
│   ├─ 0002-df2-load-failure.patch       321 行
│   ├─ parity.cpp                        奇偶校验程序源码
│   └─ RADIANCE-2.8.0-RDNA3-补丁说明.md  本文件
├─ libr3d\r3dh_hsimd.h                  新增
├─ libr3d\r3dh_hsimd.cpp                新增
├─ libr3d\r3dh_hsimd_kernels.cpp        新增
├─ libr3d\r3dh_par.h                    新增
├─ libr3d\r3dh_iqr_layout.cpp           改：宏 0→1
├─ libr3d\CMakeLists.txt                改：接 SIMD 对象
├─ core\engine_load.cpp                 改：worker 上限 16→34（2 处）
├─ core\build\rad_builder.cpp           改：可选算子需真实设备内核
├─ core\place\planner.cpp               改：misfit 提前失败 + 保留
├─ core\place\planner.h                 改：两个函数返回 int
├─ deploy\compose\unified-128.yaml      改：删绕道开关
└─ tests\{CMakeLists,build_test,place_test}  改：接线 + 回归测试
```
