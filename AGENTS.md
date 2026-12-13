# _brilliance_probe — 工作约定

Radiance 2.8.0（Brilliance gfx1100 fork）+ Qwen4-35B-A3B，单卡 RX 7900 XTX over USB4。

## 目标

**400K 上下文下 chat decode 超过 200 tps，不设上限。**
这张卡、这套硬件不能有任何浪费。

## 铁律一：先测，再算

任何性能判断必须先有 profile 或 probe 的数字。**不许用「应该」「大概」「按理说」推。**

本项目已经因为用估算代替测量跑偏过五次（都记在 `docs-probe-results.md`）：

| 错误估算 | 实测真相 |
|---|---|
| 「N=248320 到 753 GB/s，HBM 的 78%」 | 那是 2-bit 权重，188 GB/s |
| 「moe 有 50% block 空转」 | 空转 block 只写零就返回，成本极低 |
| 「moe 读 8 MB / 40 GB/s」 | 漏算 W_up，16 MB / 61 GB/s |
| 「hc_write_read 有 3 个 launch」 | 只有 2 个，write 内嵌在 normdec |
| 「探针 435 vs 引擎 170，差 2.6 倍」 | 探针没 barrier 没 fold，不可比 |

**流程：profile（引擎自带 `profile-ops: true`）→ 定位 op → probe（`deploy/windows-launchers/probe/`）→ 定位阶段 → 才动手改。**

## 铁律二：实验用 git branch，不 revert

```powershell
cd D:\software\_brilliance_probe
git checkout main
git checkout -b exp/<主题>-<日期>      # exp/barrier-20261214
# 改代码 → 编译 → 测量 → 记录到 docs-probe-results.md
# 成功：git checkout main && git merge --no-ff exp/<主题>-<日期>
# 失败：git checkout main（分支留着，不删）
```

**为什么不用 revert**：本项目有两个 revert 陷阱 ——
- `Move-Item` 恢复 `.orig` 会保留旧 mtime，ninja 不重编，曾让引擎输出 `心脏olo<think><think>`
- `ninja radiance` 不重建 `libhalo/*.hip`

branch 切换走 git 正常路径，mtime 正确，也不会漏编。

**失败分支的价值**：`git log exp/xxx` 里有当时的注释和实测数字，比事后回忆准。

## 铁律三：不闭门造车

**定期查上游**（每完成一个方向就查一次，不要连续几个方向都只在本地猜）：
- `https://github.com/zhuchiheng/Brilliance-gfx1100`（origin）
- `https://github.com/adamczhang/Brilliance`（upstream）
- llama.cpp 的 gfx11 后端、ROCm composable kernel
- arxiv：量化 GEMM、MoE 调度、speculative decoding、KV cache 压缩

**查完必须落到实测** —— 上游的 benchmark 形状往往和我们的 decode（M≤8）不可比，直接抄结论会踩坑。

## 编译

```powershell
$vcvars = 'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
# kernel（改 .hip 只编这个）
cmd /c "call `"$vcvars`" >nul 2>&1 && D:\software\ninja-win\ninja.exe -j 4 -C D:\software\_brilliance_probe\build-win\hip radiance_home/kernels/libr3d.dll"
```

## 验证三步（每次改动必过）

1. `rad-kbench --op gemm_nt_q` → **362/362**，worst rel_l2 < 2e-2
2. 引擎输出哈希 → **`E7E46DAD1DEA982B`**（1516 字符）
3. 速度 → **8K 上下文 + 800 token + 唯一 nonce + 3-5 次取中位**（方差 ±1%）

**64K/150token 协议方差 ±30%，不可信。**

## 目录

```
libr3d/                   gfx11 kernel（r3d_gemm_i8a8.hip 是 GEMM 主战场）
libr4d/                   gfx12 参考实现（移植来源）
deploy/windows-launchers/probe/   探针：hbm_peak / read_patterns / gemm_stages / tile_stages
docs-probe-results.md     44 节实测记录（改任何东西前先读相关章节）
D:\software\radiance-qwen4\        运行目录（配置、日志、缓存 prompt）
```

## 已知基线（都是本机实测，不要引用规格书）

```
HBM 纯流式读        887 GB/s（96 blocks 就够喂满，规格 960）
decode GEMM 访问模式 435 GB/s（one-lane-row），合并后 827 GB/s
8K decode 总时长     6185 ms / 374 步
  moe_gemm_q        23.1%   M 不进成本函数
  gemm_nt_q         21.9%   decode 是 barrier 等待 2.4x，prefill 是带宽 527 GB/s
  hc_write_read     10.4%   2 个 launch，主体是 4.2 M MAC
```

## 编码与格式

- **仓库是 LF**。PowerShell `WriteAllText` 容易写成 CRLF，diff 会炸成 1000+ 行。改完查 `CRLF=0`。
- 新增文档用 UTF-8 无 BOM。`radiance-long-doc` skill 是 GB18030，别混。
