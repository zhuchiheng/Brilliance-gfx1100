# radiance-gfx1100 — 工作约定

Radiance 2.8.0（Brilliance gfx1100 fork）+ Qwen4-35B-A3B，单卡 RX 7900 XTX over USB4。

## 目标

**400K 上下文下 chat decode 超过 200 tps，不设上限。**
这张卡、这套硬件不能有任何浪费。

## 铁律负二：动 40 GiB 容器做真副本；结论以终局核查为准（2026-12-16 事故，2026-12-31 审计更正）

> **2026-12-31 审计 1-e 更正（依据 §237 现 L13288–13318）**：本节旧版写「`--in-place` 把 `blk.40` / `mtp.*` 从容器里删了」 —— **不成立**。
> ① **容器一直是好的**：§237 终局核查 `n_layers 40`、`blk.40.*` 527 条、`directory` 22149 个权重、`ssm_inz` 编码与生产 recipe 一致。
> ② 生产起不来的真因 = **`BRILLIANCE_DEVICE=host` 残留 + `cmd /c set ... &&` 的引号转义**；`gemm_nt_q i8a8h M=2048 -> no device kernel` 是 host-only 后端的报法（所有 device row 都这样报）。
> ③ 「`blk.40` = 0」是把 **`rad-info` 遍历输出提前退出**（只打到 `ssm_inz`）误读成「权重被删」 —— 先看 `directory` 那一行的 count。
> ④ 唯一的真实损伤是第 234 节**自己截断文件**时留下的字符串表 9 字节（`n_layers` 被 DFlash2 转换覆盖），第 236 节已补回；重下的 HF 副本 sha256 与原件一致。
> ⑤ 教训条款保留：「动大容器前先做真副本」「不要立刻截断」「推理哈希无损 ≠ 结构无损」。旧叙事不得当已证事实引用。

**纪律**：

    ① 动任何 >1 GiB 的容器前，先 `Copy-Item` 一份真副本（硬链接不算：写同一 inode）
    ② 改容器的命令失败后【不要立刻截断】—— 新 header 写在文件末尾，截断会把它切掉，把「可回滚」变成「不可恢复」
    ③ 「推理哈希无损」只证明输出正确，不证明容器结构未被修改
    ④ 报「权重缺失 / 容器损坏」前先核 `directory` 的 count 与 `n_layers`；`rad-info` 输出截断 ≠ 权重缺失（§237）
    ⑤ 「no device kernel」先看后端类型（host-only 下每个 device op 都这么报），再查 row 缺失（§237）
    ⑥ 已知同款容器的 HF 副本：davetha/Qwen4-35B-A3B-Uncensored-Radiance-IQ4R-V4
       （sha256 4fd31bc8acc51bae27123b3f3bb301807ed1568717dbe4bdc230a4ff87703095）
## 铁律负一：起长驻服务必须脱离 harness 进程树（2026-12-15 两次实证）

**agent 会话里 `Start-Process` 拉起的进程与 DSH 同属一个 Windows Job——harness 一重启整棵树静默死亡**
（无事件、无 WER、无退出日志；13:03 案与前一晚 PID 11152 失踪同因，见 `docs/probe-results.md` 224 节）。

起 8099 服务只有两条安全路径：
1. **计划任务**：`schtasks /create /tn radiance-qwen4 /tr "cmd.exe /c \"E:\software\radiance-qwen4\start-radiance-qwen4.bat\" 8099 low detach" /sc once /st <HH:mm> /f && schtasks /run /tn radiance-qwen4 && schtasks /delete /tn radiance-qwen4 /f`
2. 用户在自己的终端里跑 start bat。

**用完服务别让 agent 起——除非走路径 1。**
## 铁律零：先查电源计划（2.5±0.1 倍；旧写 2.47，出处 §四十五，非精确常数）

**这是第一个要检查的东西，比任何 kernel 优化都重要。**

**启动/停止脚本现在自己管这件事**（2026-12-14 起）：`start-radiance-qwen4.bat` 检测到接电就把
处理器**上下限都钉到 100%** 并切到「高性能」，任何退出路径把下限放回 5%；`stop-radiance-qwen4.bat`
同样在退出时把下限放回 5%。所以走脚本启动不需要手动改计划。

**直接跑 `radiance.exe`（探针、基准、调试）时仍要手动确认**，脚本管不到：

```powershell
powercfg /getactivescheme          # 必须是「高性能」
powercfg /setactive SCHEME_MIN
powercfg /setacvalueindex SCHEME_CURRENT SUB_PROCESSOR PROCTHROTTLEMIN 100
powercfg /setacvalueindex SCHEME_CURRENT SUB_PROCESSOR PROCTHROTTLEMAX 100
powercfg /setactive SCHEME_CURRENT
# 测完放回下限，别让机器空转在 100%
powercfg /setacvalueindex SCHEME_CURRENT SUB_PROCESSOR PROCTHROTTLEMIN 5
powercfg /setactive SCHEME_CURRENT
```

**400K chat decode 实测：平衡 100.82 中位（方差 1.7x）→ 高性能 260.68 中位（方差 1.05x）。**（倍数为 2.5±0.1：2.47 / 2.586 / 2.18 是同一量不同量法，§四十五）

**原因：2129 个 op 在 `libavx`（CPU 实现），每步 host 串行时间跟着 CPU 频率走。
平衡计划把 PROCTHROTTLEMIN 直流档压到 5%。**

**（2026-12-17 更正：原「kv_resolve 占 16.6%、走 avx_kv_resolve 全量校验扫描」一句已被
§46/§133 证伪——avx_kv_resolve 入口标记在 400K 一个字没打，实跑 GPU `kv_resolve_i32`，
重采只占 1.2%（8K decode 窗；流式 400K 窗为 14.1%，§266）。电源计划 2.5±0.1x（旧写 2.47，§四十五）的教训本身仍成立，它量的是全部 libavx host op 的串行总和，
不是 kv_resolve 一项。见 docs/probe-results.md §46、§133。）**

**引擎启动日志里就写着 `note cpu-governor: ... fix: powercfg /setactive SCHEME_MIN`。**

## 400K 与 8K 是两套画像

**不要用 8K 的 profile 推 400K 的瓶颈。必须用 profile 快照差分拿 decode 段。**

**400K 真画像（2026-12-17 21:30，全驻留，§266 实测）**：每步 **16.3-16.9 ms**（320K-400K 恒定）、
3.4-4.3 tok/步。前三项占 57.6% 且都不随上下文增长：

```
moe_gemm_q        24.0%   us/call 130
gemm_nt_q         21.3%   us/call  41
hc_write_read     12.3%   us/call  68
gdn_conv_recur     7.1%
logits_gemm        5.4%   us/call 1,139（60 步里 39 次）
qsa_score          3.8%
```

**`kv_resolve` 已从表里消失**（全驻留后 miss=0）。流式时代它占 14.1%、单次 967 µs，
那 6 ms/step 就是 §260 全驻留消掉的部分。**再往上必须改 kernel（队列 ⑦⑧），不再是配置问题。**
（12-27 复核：moe/gemm + router 家族全收口 §377-§381、gdn 判负 §382、hc 线归档 §375/§376；余留项 = HANDOVER §0 parked 清单。）

**断崖已消失**（§265）：320K→400K 步耗极差只有 0.52 ms（3.2%），tok/s 离散 44% 全来自接受率
（28%-50%）。§254 的「399K→400K 掉到 ~130 tps」是流式时代（ring 仅上下文 24%、每步 4143 次 miss）
的产物，**不是容量边界本身**。

**本项目所有 400K decode 数字必须标注语料切片方式**（§264）：同一配置换语料切片，
接受率摆 20 个百分点，tok/s 从 175 到 260。要测长度效应必须钉死同一段文本的后缀（§258 exp9）。

## KV 全驻留：断崖的根因与解法（2026-12-17，§260）

**上面那条「先减串行」和 §259 的「decode 0 miss」都是错的。** 开 `RAD_KV_PROBE` 重编后
四段计时（`Engine::stream_report`，`core/engine.cpp:3463-3490`）证明 decode 每步有
**4143 次 miss**（414.3 miss/call × 10 call/step），分两半：串行 victim 扫描 209.5 µs/call
（9.6%）、从 host mirror 搬块 257.6 µs/call（11.7%），合计 **4.97 ms/step = 22.6%**。

**解法不是放大 ring**（6× ring 只 +5%，三点拟合 `ms/step ≈ 9.5 + 0.0109 × miss/step`，
单 miss ≈11 µs 与 ring 无关），而是**让这一层根本不流**：`plan.h:84` 规定
`ring_blocks >= ctx_blocks` 就不流式。生产 yaml 三项改动即可：

```
:16   gpu-headroom-mib: 256        (384 也可，512 会 OOM)
:56   kv-resident: 409600          (= max-model-len，全驻留)
:119  embedding-placement: ram     (腾 970.00 MiB)
:120  vision-tower-placement: vram (留着；挪 RAM 也行但少 791 MiB 余量)
```

**必须同时腾 VRAM**：只改 kv-resident 会 OOM（`kv cache 2.36 GiB` 装不进已被 experts
吃满的 elastic 池，`DID NOT FIT ... ffn_gate_up_exps`）。腾词嵌入 970 MiB 就够。

**实测（生产 8099，`exp29-prod400k.ps1`）**：400K、256 token 生成、5 发
**MEDIAN 225.3 tok/s（223.6-225.4）| 16.47 ms/step | 3.71 tok/step | acc 42.5%**；
最优语料（`exp22`，`_kvall.yaml`）**260.9 tok/s**。`/metrics` 确认
`kv_resident_blocks 0`、`kv_stream_misses_total 0`。
**8K 到 400K 的 ms/step 从 15.08 只涨到 16.43（+9%，原来 +36%）——断崖消失。**

**剩下的唯一杠杆是接受率**（36%-66% 随语料摆动，同一 prompt 换生成长度就从 36.0% 跳到 42.5%）；
drafter 是容器里定死的 7 行 block head（`depth_cfg_.max = min(drafter_.depth, couple_planes_)`），
深度已打满 6.5/7，没有提升空间。再往上要换 drafter 或换语料。

## device printf 会死锁

**GPU kernel 里的 `printf`，400K prefill 会卡死**（几千次 launch，每次都要 host 刷新）。要统计
就写全局计数器再从 host 读。

## 铁律一：先测，再算

任何性能判断必须先有 profile 或 probe 的数字。**不许用「应该」「大概」「按理说」推。**

本项目已经因为用估算代替测量跑偏过五次（都记在 `docs/probe-results.md`）：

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
cd E:\software\radiance-gfx1100
git checkout main
git checkout -b exp/<主题>-<日期>      # exp/barrier-20261214
# 改代码 → 编译 → 测量 → 记录到 docs/probe-results.md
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
- `https://github.com/zhuchiheng/radiance-gfx1100`（origin）
- `https://github.com/adamczhang/Brilliance`（upstream）
- llama.cpp 的 gfx11 后端、ROCm composable kernel
- arxiv：量化 GEMM、MoE 调度、speculative decoding、KV cache 压缩

**查完必须落到实测** —— 上游的 benchmark 形状往往和我们的 decode（M≤8）不可比，直接抄结论会踩坑。

## 编译

```powershell
$vcvars = 'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
# kernel（改 .hip 只编这个）
cmd /c "call `"$vcvars`" >nul 2>&1 && E:\software\ninja-win\ninja.exe -j 4 -C E:\software\radiance-gfx1100\build-win\hip radiance_home/kernels/libr3d.dll"
```

## 验证三步（每次改动必过）

1. `rad-kbench --op gemm_nt_q` → **417/417**，worst rel_l2 < 2e-2（2.12.18-r2 起；362 是旧行数）
2. 引擎输出哈希 → **`782BD37FD282D7C7`**（3821 字符，§326 官方门禁，`det-check.ps1` 双臂 fixed+nonce，
   §384-F 复验 6/6 同哈希）——旧门禁 `E7E46DAD1DEA982B`（1516 字符）是 §326 前的，prompt 未入库（§279 三）
3. 速度 → **8K 上下文 + 800 token + 唯一 nonce + 3-5 次取中位**（方差 ±1%）

**64K/150token 协议方差 ±30%，不可信。**

## 目录

```
libr3d/                   gfx11 kernel（r3d_gemm_i8a8.hip 是 GEMM 主战场）
libr4d/                   gfx12 参考实现（移植来源）
deploy/windows-launchers/probe/   探针：hbm_peak / read_patterns / gemm_stages / tile_stages
docs/probe-results.md     384 节实测记录（改任何东西前先读相关章节）
E:\software\radiance-qwen4\        运行目录（配置、日志、缓存 prompt）
```

## 已知基线（都是本机实测，不要引用规格书）

```
HBM 纯流式读        887 GB/s（96 blocks 就够喂满，规格 960）
decode GEMM 访问模式 435 GB/s（one-lane-row），合并后 827 GB/s

400K chat decode（399K prompt，200 token 生成，高性能电源）
  249.60 - 260.68 tok/s，方差 1.05x
400K ms/step 硬指标（exp29 pinned tail-1200 切片，128 gen × 5 发中位，2026-12-27 §384-F）
  15.71 ms/step = 全系列最低（12-23 15.98 / 12-24 15.93 / 12-26 15.87 → 15.71）
  203.7 tok/s（live corpus，acc 36.3%）——tok/s 随语料接受率摆，跨日对比认 ms/step 不认 tok/s

8K decode 总时长     6185 ms / 374 步
  moe_gemm_q        23.1%   M 不进成本函数
  gemm_nt_q         21.9%   decode 是 barrier 等待 2.4x，prefill 是带宽 527 GB/s
  hc_write_read     10.4%   3 个 launch（normdec/down/upmix，write 折进 normdec，
                            r3dh_hc_read.hip:2077），主体是 4.2 M MAC
```

## 编码与格式

- **仓库是 LF**。PowerShell `WriteAllText` 容易写成 CRLF，diff 会炸成 1000+ 行。改完查 `CRLF=0`。
- 新增文档用 UTF-8 无 BOM。`radiance-long-doc` skill 是 GB18030，别混。
