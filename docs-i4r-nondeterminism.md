# i4r KV 数据不确定性：排查记录（2026-12-11 夜）

## 现象

同一 prompt、`temperature 0`、同一引擎，连续请求可给出不同输出；i8 同条件下完全稳定。

| dtype | 干净引擎 | 打一发 250K 后 | 连发分布（搅动后） |
|---|---|---|---|
| i8 | 393 | 393 | **393×8**（稳定） |
| i4r | 349 | 393 | 393×5, 392×2, 386×1 / 349×4, 393×4, 351×2 |

关键形状：i4r 搅动后的输出**退化到 i8 的值附近**（393），而干净 i4r 是 349。
说明部分 KV 块读到的不是 i4r 写入的内容，输出质量向「平庸解」塌陷，且每次塌陷程度不同。

跨重启 4 次冷启动、只发一发：**349 全同**（稳定）。所以不是启动随机性。

## 已排除的假设（全部实测）

| # | 假设 | 实验 | 结论 |
|---|---|---|---|
| 1 | split-KV 归约顺序随 free scratch 浮动 | 强制 `splits=1`（`BRILLIANCE_SPLIT_DETERMINISTIC=1`） | 仍漂移 ✗ |
| 2 | checkpoint/prefix-cache 恢复路径 | `checkpoint-slots: 0`（禁用 cache） | 干净时稳定，**搅动后仍漂移** ✗ |
| 3 | 我引入的深度2 双条纹流水 | 注释 `BRILLIANCE_KVDEPTH2` | 仍漂移 ✗ |
| 4 | ring 与 stage 共用 `max(ring,stage)` 的覆盖 | `kv-resident: 32768`（ring 远小于 stage） | 仍漂移 ✗ |
| 5 | 我引入的 xp shim（拷贝在独立流） | 注释 `BRILLIANCE_KVPIPE` | 仍漂移 ✗ |
| 6 | stage 拷贝越界 clamp | `RADIANCE_KV_STAGE_TRACE=1` | **无 clamp 警告**，moved 与 live history 严格 1.0x ✗ |

另核实：`kv_resolve` 是纯字节拷贝（libref/ref_kvstream.cpp），`block_bytes` 为长度参数，
dtype 无关——resolve 本身不是嫌疑。

## 剩下的嫌疑面（收窄到两处）

1. **`r3d_kv_store_i4r.hip:266` 的双写分支**
   ```cpp
   const int32_t rs = kvs.res[blk];
   store_head(..., kvs.host + blk*brow + o,
              (rs >= 0 && rs < n_blocks) ? kvs.cache + rs*brow + o : nullptr);
   ```
   store 同时写 host mirror 与 cache（若块被判定 resident）。若 `kvs.res[blk]` 与 cache
   实际内容不同步（residency map 滞后/被复用），就写到别人的 slot 或读到别人的数据。
   i8 走同一分支但不漂移，差别在 `rowb = HD*BITS/4 + 4`：i4r 260 字节、i6r 388、i8 另值，
   非 2 的幂，跨 block 边界的段合并/对齐处理可能只在 i4r 宽度上出问题。

2. **residency map 的写入可见性**：`kvs.res` 在设备内存，store 内核读它、resolve 内核写它。
   单流串行本应安全，但 i4r 的行宽变化可能改变两个内核的相对时序窗口。

## 下一步（需要 kernel 级观测，不能靠猜）

**dump 对拍法**：在 `store_head` 写完后，把第 N 个块的 codes+scale 原样拷到一块 host buffer，
引擎侧加 `BRILLIANCE_KV_DUMP=<path>` 钩子落盘。同一 prompt 跑两次（一次干净、一次搅动后），
逐字节对比：
- 若 codes 相同而最终输出不同 → 问题在读出侧（dequant/旋转/attention 读块）；
- 若 codes 不同 → 问题在写入侧（scale 搜索、res 分支、slot 归属）。

这是唯一能把「数据错」和「计算顺序错」分开的观测点。

## 在此之前的生产选择

i4r 的 256K 收益（51.2s vs i8 的 67.0s，−24%）**不启用**：同一请求不可复现是 agent 场景的
一票否决项（同一工具调用会写出不同参数）。生产为 **i8 + xp shim + 深度2 + draft-hybrid + f16**：
250K 61.8s、370K 117.8s。