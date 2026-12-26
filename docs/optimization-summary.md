# Radiance 400K decode 优化：22 轮结论

本机 RX 7900 XTX（96 CU）over USB4，Qwen4-35B-A3B，409600 上下文。
2026-12-14 的 22 轮工作记录，证据全部在 `docs/probe-results.md` 的 65 节里。

> **12-27 追记（快照横幅）**：本文 = 2026-12-14 快照，此后未随探针更新。官方门禁已换 §326
> （`782BD37FD282D7C7`/3821，`det-check.ps1` 双臂）；§327–§384 的后续见 probe-results.md 与 HANDOVER.md §0/§4。
> 400K 现役硬指标 = **15.71 ms/step**（§384-F）。

---

## 一、唯一真正生效的改动

```powershell
powercfg /setactive SCHEME_MIN      # 平衡 -> 高性能
```

| | 中位 tok/s | 方差 |
|---|---|---|
| 平衡 | 100.82 | 1.7x |
| 高性能 | 219.15 - 260.68 | 1.05-1.15x |

**2.18 倍。** 这是 22 轮里唯一改变了数字的东西。

原因（第 45 节）：2129 个 op 在 `libavx`（CPU 实现）。平衡计划把 PROCTHROTTLEMIN 直流档压到
5%，CPU 侧的单线程扫描跟着掉频。引擎启动日志自己就写着 `note cpu-governor: ... fix: powercfg
/setactive SCHEME_MIN`。

**教训：先查电源计划，比任何 kernel 优化都重要。**

---

## 二、被排除的方向（12 项，全部有实测）

### decode 画像（400K，最后两快照差分，2487 ms）

| 项 | 占比 | 结论 | 节 |
|---|---|---|---|
| `moe_gemm_q` | 19.7% | IQR 解码成本：每 128-K unit 约 208 条指令（64 次 `state()` 位运算 + `sudot4` + `fmaf`），与 224 µs 吻合。是格式的代价，不是浪费 | 50 |
| `gemm_nt_q` | 18.0% | 同一个 op 名下走两个 kernel：IQR 权重（`ssm_inz`）走 `gemm_nt_q_iqr_m64`，普通 i8 块走 `gemm_nt_q_i8a8_halo_m16`。前者与 `moe_gemm_q` 同源 | 51 |
| `kv_resolve` | 13.5% | 阶段分解：sweep 56.1% / copy 27.9% / rest 16.0%。ring 翻倍让 miss 率从 15.1% 降到 13.5%，**速度不变** —— 成本不由 miss 数线性决定 | 46, 54 |
| `qsa_score` | 8.0% | 读量只有 24.5 MB（一个 block 一个 128 维 key，4 head 共享），53 GB/s。key 双缓冲预取无效（−1.5%，噪声内） | 55 |
| `attn`（decode） | 7.1% | `splits` 扫描 12/16/24/32：**24 最优**，32 慢 5.9%。占用率不是瓶颈 —— 32 有 256 blocks（67% 槽位）却更慢，因为 `tps=1` 时固定开销摊不开 | 57-59 |
| `hc_write_read` | 5.6% | 两个 launch，`normdec` 只有 8 blocks。强制 1 block 反而更慢（79.3 vs 61.8 µs） | 46, 58 |
| `hc_read` | 5.2% | 同 kernel，行数更多 | 46 |
| `gdn_conv_recurrent_update` | 4.1% | state 在寄存器、无跨 lane 归约、连续访问 —— 作者已榨干。142 GB/s 但 state 只有 2 MB（L2 内） | 60 |
| `qsa_select` | 3.5% | 已 16 路分块（`kParWMax=16`），64 blocks，67% 占用。基数选择三阶段，15 GB/s 是固有成本 | 61 |

### prefill 画像（第一个快照，10044 ms）

| 项 | 占比 | 结论 | 节 |
|---|---|---|---|
| `gemm_nt_q` | 24.6% | 同 decode | 62 |
| `moe_gemm_q` | 24.6% | 同 decode | 62 |
| `attn`（prefill） | 16.5% | **4.05 TFLOPS（峰值 6.6%）、0.8 GB/s（带宽空闲）**。批处理已做（`kQsaRows=256`），sparse 路径确认在用（`kQsaSelect`）。剩下的是 occupancy 或 per-query topk 发散，需要 profiler | 62-64 |
| `hc_read` | 11.7% | 同 decode | 62 |
| `qsa_score` | 4.4% | 同 decode | 62 |

### 配置杠杆

| 项 | 结论 | 节 |
|---|---|---|
| `kv-resident` 65536→131072 | miss 降 10.6%，速度不变 | 54 |
| `QSA_TPW`（tpw 下限） | 只能往上抬，decode 时 `ceil(6273/4096)=2` 已高于下限 1 | 56 |
| `num-speculative-tokens` 3/5/7/11 | 全在 209.75-216.39，跨度 3.2% 与方差同量级。adaptive 的 `stop=0.850` 才是决定者 | 65 |
| `ATTN_SPLITS` | 24 已最优 | 59 |
| `HALO_QSA_FORM` | 矩阵形式已是标量形式的 8 倍，自动选对 | 42 |

---

## 三、可复用的工具

### 1. `RADIANCE_KERNEL_WHICH`（第 51 节）

引擎的 `kernel selection` 日志只打印 `family == "attn"` 的行，gemm/moe 从来没印过 —— 这是五轮
猜错 kernel 的根因。这个环境变量让引擎说出每个 band 实际选了哪个 row：

```powershell
$env:RADIANCE_KERNEL_WHICH='gemm_nt_q,moe_gemm_q'
radiance --config ...
```

输出（节选）：

```
gemm_nt_q M <= 16 (op #79) dev -> gemm_nt_q_iqr_m64        (libr3d, prio 60)
gemm_nt_q M <= 16 (op #17) dev -> gemm_nt_q_i8a8_halo_m16  (libr3d, prio 70)
```

**同一个 op 名下不同声明实例走不同 kernel，由权重格式决定。**

### 2. `ATTN_SPLITS`（第 59 节）

覆盖 decode attention 的 split 数（默认走 `r3dh_decode_splits` 的 law）。

### 3. `QSA_USE_TRACE`（第 63 节）

打印 `qsa_use` 返回哪个 `QsaUse`（`kQsaSelect` / `kQsaUnread` / `kQsaOnce`）及背后的数字，
回答「prefill 到底走 dense 还是 sparse」。

### 4. 测速协议（第 53 节）

**预热两次，再测五次，取中位。**

不预热时同一配置跑出 101-230 tok/s（2.27x），因为 `draft-suffix: on` 会在「最后 6 个 token 在
历史里重复」时验证额外行，代价取决于前一次请求留下的 KV 状态。预热后方差 1.15x。

**跨时间的绝对数字不可比** —— 同一配置在不同时间测出 244 和 212，十小时满载后注册表读不到
温度，热漂移是推测。任何改动的收益要在同一次运行里先测基线。

### 5. 编译目标要选对（第 63 节）

`arch/` 下的改动编进 `radiance_home/architectures/qwen4exp_fp8.dll`，**不在 `radiance.exe` 里**。
为此浪费过三次编译。验证方法：

```powershell
$bytes = [System.IO.File]::ReadAllBytes($dll)
# 扫 trace 字符串，一秒知道编进去没有
```

---

## 四、未解的疑点（需要本机没有的工具）

| 疑点 | 数字 | 为什么卡住 |
|---|---|---|
| prefill attention | 4.05 TFLOPS / 0.8 GB/s，两者都远低于上限 | 需要 occupancy 与 warp stall 计数 |
| decode attention | 9.9 GB/s | 同上 |
| `qsa_score` | 53 GB/s | 同上 |

**rocprofiler-sdk 的 Windows 支持只在未合并的 PR 里**（#11972/#12132），
`counters/windows_stubs.cpp` 是空壳。这是第 45 节就确认的事实。

**没有 profiler 的情况下，这三项的「数字对不上物理上限」无法继续拆解。** 靠改一次测一次只能
排除方向（已排除 12 个），不能定位原因。

---

## 五、正确性验证（每次改动必过）

```
8K:    哈希 E7E46DAD1DEA982B，1516 字符，425.74 tok/s
400K:  哈希 B11D227540A27B8E，中位 219.15，方差 1.14x
```

22 轮合并后两项都没变。

---

## 六、最终数字

```
400K chat decode    219.15 tok/s（预热2+5次中位，var 1.14x）
                    250.56 tok/s（目标里的基线，同配置不同时间）
8K decode           425.74 tok/s
400K prefill        20171 ms / 399072 token = 19.8K tok/s
```

**从 100.82 到 219-260 tok/s 的 2.18 倍，全部来自电源计划。kernel 层面的 12 个方向全部排除，
每一项的结论都是「格式代价 / 物理限制 / 作者已优化」。**
