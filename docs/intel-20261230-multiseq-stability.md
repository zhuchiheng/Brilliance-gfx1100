# 第 4 轮情报备忘 — 多序列吞吐 + 稳定性（2026-12-30，agent-5）

> 判级：采纳 / 观察 / 判负。本地基线 = docs/TODO.md（A1–A5、C1–C4、C6 已收）+ experiment-plan-20261228.md（S0–E6）。

## ⓪ 版本信号（修正 lead 背景事实）
- adamczhang/Brilliance releases（API 12-30 核实）：**v2026.12.24 = "Radiance 2.13.0 + Memory Management"**、v2026.12.25 = Hy4.1 + backend fixes、v2026.12.27 = maintenance patch。上游已在 2.13.0，非 2.11.0；且 2.13.0 标题自带「内存管理」——正压稳定性轴。
  https://github.com/adamczhang/Brilliance/releases

## A. 多序列吞吐
1. **llama.cpp #28118**（open，2026-08-31）speculative recurrent-state checkpoint 留 device：GDN/Mamba 混合（qwen4exp 同款）spec decode 每轮全量 recurrent state 快照序列化到 host——Strix Halo gfx1151 实测每轮 ~825ms 中 600ms 是 host 往返（**73% 恒开销**，spec 净亏）；修法 = 8 处 spec_ckpt 调用 OR 上 ON_DEVICE。https://github.com/ggml-org/llama.cpp/pull/28118
   → **采纳**：唯一直接命中「多序列 × spec7」交叉的条目；先探针量我们 N=8 verify（max_seqs×8=64 行）的每轮 state 快照是否走 host 往返。
2. **vLLM #44075**（merged 2026-06-06）fused MoE W4A16 HIP kernel，**同卡 RX 7900 XTX** + Qwen3-30B-A3B-AWQ：max_num_seqs 1/8/32 = 102/402/756 tok/s（kernel 加速 1.23×/2.15×/2.17×；8 路对单路扩展 3.9×）。https://github.com/vllm-project/vllm/pull/44075
   → **观察**：同卡 MoE batch 扩展参照上限；我们 A3 的 8 路聚合 1114 vs 单路 463 = 2.4× 扩展更弱（与「wall 一半是 prefill」一致），可作下轮 A 线复测的目标数。
3. **warpfront/hipfire #1535**（merged 2026-12-29）engine_loop_ab `--conc k=1..4` 并发 lane gate + `continuous_batch.executed` lane 断言（k>1 cell 0 执行即 fail）。https://github.com/warpfront/hipfire/pull/1535
   → **采纳**：上游 fork 昨天刚合入并发 A/B bench 基建（我们停在 c1061ff 11-25）；A 线复测直接复用其 lane 协议，别自造。
4. **lcz.me/topic/3677**（2026-12-08）Radiance 2.6.0 + Qwen4-35B-A3B 并发 1–8 实测（1M ctx、KV i8、MTP2）：单流 169.6、conc8 聚合 512.6 tok/s、conc8 单请求降至 45%、1→8 扩展 3.28×；TP2 仅 1.20–1.24×（PCIe×8 通信受限）。https://lcz.me/topic/3677/8
   → **观察**：同引擎家族参照表（协议不同：128 新 token/请求 vs 我们 400 gen）。
5. **lcz.me/topic/4229**（2026-12-27）R9700 + Brilliance v2026.12.25（=Radiance 2.13.0）：136K prefill 10.7K t/s（+24.6%）、**4 路并发墙钟 +25.3%**、decode +15.5%、长输出无乱码。https://lcz.me/topic/4229/1
   → **观察**：2.13 分支的并发增益实测在 R9700（RDNA4）；升级决策先验，本卡需对照 changelog 复测。
6. **ollama #20398**（open，2026-12-12）+ llama.cpp #31711：slot 非连续时 decode 掉 43%（38→21 tok/s/请求），`kv_unified=1` 全修。https://github.com/ollama/ollama/issues/20398
   → **观察**：slot 亲和/连续调度；我们 KV 是总量共享池（A2 §419），原理上免疫，但多流 verify row-band 是否同类争抢值得查。
7. **llama.cpp #28495**（closed，2026-09-06）`-np 2 + --kv-unified` 从第 2 条长请求起 prompt processing 掉 42–54%（163840 池饱和；pool 半满时递进衰减）；CUDA/HIP FA kernel 已知限制，workaround `--no-kv-unified`（每 slot 只拿 -c/np）。https://github.com/ggml-org/llama.cpp/issues/28495
   → **观察**：共享 KV 池在长 prompt 下的衰减模式，与我们 kv-streaming 总量池同构。
8. **arXiv 2612.14885（Ferry）**（2026-12）MoE batching 会反噬：批内激活不同专家 → expert cache/PCIe 搬运压力；RTX 4090D/A40 batch 1–32 decode 1.18–2.95×、TTFT −34%。https://arxiv.org/abs/2612.14885
   → **观察**：亚线性扩展的机理解释；若复测 8 路，expert-locality 调度值得一试。
9. **zinc blog**（2026-07-18）RX 9070 XT 8 并发 agent：聚合 5.6×、单流 55.6→38.9 tok/s（−30%）；权重流式 5.5GB@640GB/s≈10.7ms 是唯一不随 batch 缩放的项。https://github.com/zolotukhin/zinc
   → **观察**：单卡 batch 摊销模型同构（我们 decode GEMM 合并后 827 GB/s = 峰值 93%，此项已收）。

## B. 稳定性
10. **llama.cpp #26004**（merged 2026-10-08）slot save/restore 必须把 context checkpoint 装进 save file：recurrent/hybrid 模型不可倒带，restore 后共享前缀仍触发 full re-prefill；附带修 draft-KV dtype 不匹配崩溃。https://github.com/ggml-org/llama.cpp/pull/26004
    → **观察**：与我们 C2 hot-swap soak、checkpoint-slots 总量语义同构；将来加「会话恢复」时状态快照必须随存档走。
11. **qml-router**（IEEE 11754965，2026-10-27）持久会话态（identity-owned token log 为唯一事实源，KV = 可重建加速器）：32K restore 0.66 s vs 重算 3.03 s（RTX 4090）。https://ieeexplore.ieee.org/document/11754965
    → **观察**：崩溃恢复/watchdog（C6 §422）的架构参照。
12. **WitCert**（arXiv 2607.28699，2026-07-30）KV 量化的运行时风险计：per-(layer,head,step) 全变差上界，「DTrace for KV quantization」。https://arxiv.org/abs/2607.28699
    → **观察**：精度漂移监控的落地候选；呼应 §423 f16 快照舍入（f32 逐字一致）。
13. **IBM arXiv 2612.11419**（2026-12）agent prefix-cache 损失两因：rewrite（cache 无限也丢）与 eviction（cache≤单节点内存时主因）；serving 层可挽回大部分。https://arxiv.org/abs/2612.11419
    → **观察**：C1 soak 已有 prefix_evictions 指标（恒 5888）；若多序列跑 agent 负载，rewrite 类损失需单独监控。
14. **Zenodo「page-aligned KV-cache allocation」白皮书**（2026）scattered eviction 在上限 0.60→0.25 全程释放零页（实际内存恒为 FP16 的 100%）；page-aware 分配在等质量下显著降实际占用。https://zenodo.org/records/21527759
    → **观察**：碎片对策；我们 gpu-headroom 仅 256 MiB，eviction 若不对齐页就是白丢块。
15. **KTH 论文**（2026）8GB RTX 5060 + WDDM 长上下文 llama.cpp profiling：数据中心卡的 OOM 失败模型在消费卡不成立。https://kth.diva-portal.org/smash/get/diva2:2109971/FULLTEXT01.pdf
    → **观察**（弱）：卡/栈均不同。

## C. 佐证既有计划（非新条目）
- **SGLang #62442**（open，2026-12-28）gfx110x 128B row-stride padding：行宽为 2KiB 整数倍时 L2/Infinity cache 通道混叠，大投影 decode GEMM 最多 +33% 延迟（W7900 48GB 实测）。https://github.com/sgl-project/sglang/pull/62442 —— 与 E1（2KB stride 探针）互证，E1 已在队列，无需新增。
- **Strata #7830**（closed，2026-12-04）Qwen4-35B-A3B @ RX 7900 XTX 2 clients：decode 161.4–162.7 tok/s、32K prompt prefill 3202 tok/s、TTFT 10.03 s。https://github.com/Niko1221/Strata/pull/7830 —— 同卡同模型对表（不同引擎）。
- **sglang-radeon-rdna3**（PyPI，2026-08-25）SGLang 官方不收 RDNA3，wheel 补齐后可跑；27B INT4 单卡 47.3 vs 双卡 BF16 32.4 tok/s。https://pypi.org/project/sglang-radeon-rdna3/0.2.0/ —— 观察（弱）：SGLang 生态在 RDNA3 已可活。

## 本轮 top-3 候选
1. **#28118 spec recurrent-state on-device 快照**（llama.cpp，open）——唯一直接命中多序列×spec7 交叉；若我们每轮 verify 的 recurrent state 快照走 host 往返，8 流×64 行下是恒税。先探针后算。
2. **hipfire #1535 并发 lane gate**（merged 12-29）——上游刚铺好并发 A/B 协议（--conc k=1..4 + continuous_batch 断言）；同步后作 A 线复测 harness，避免自造轮子。
3. **vLLM #44075 同卡 batch 扩展表**（102/402/756 @ seqs 1/8/32）——gfx1100 上 MoE 8/32 路扩展的参照上限；我们 2.4× 低于它，作下轮 A 线复测的目标数。
