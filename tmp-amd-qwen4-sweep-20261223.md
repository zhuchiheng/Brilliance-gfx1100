# AMD × Qwen4-35B-A3B GitHub 全面清扫（2026-12-23）

**任务**：把所有「AMD 卡跑 Qwen4-35B-A3B（或同族 / qwen4exp arch）」的 GitHub 仓库翻一遍，找 kernel、调度、量化容器、drafter、benchmark 数据。
**方法**：GitHub API 20 组搜索（qwen4+35b / qwen4exp / qwen4+amd / qwen4+gfx1100 / dflash2 / radiance+qwen4 / brilliance+qwen4 / 7900+xtx+qwen4 / iq4r+qwen4 / strata+amd / qwen4+hip / qwen4+rocm / qwen4+vllm …），92 个仓库 README 全文抓取 + 逐仓 fact 抽取，1 仓浅克隆深读（nerdrx/rdna3-fusions）。凭据走 git credential，search 30/min。
**规模**：~90 个 AMD 相关仓（另有 NVIDIA/Apple 线未计入），其中 **~60 个深读**。
**已知基线（本机，不重复报告）**：Radiance/Brilliance gfx1100 RX 7900 XTX，IQ4R-V4 + DFlash2，400K decode **225 tok/s MEDIAN**。已翻过：zhuchiheng/Brilliance-gfx1100、adamczhang/Brilliance、Niko1221/Strata、Strata-rdna3、Nibbler、hipfire/warpfront、RedStrata、Crimson、tela、llama.cpp #32224、Clifford-Swartz、SmallTide、PHOTON。

## 结论先行（lead 的 4 个关注点）

1. **IQ4R/MX 之外的量化实验：有，很多。** 同卡最强的两个数字都**不是** IQ4R：Citri 引擎 GSQ-RCO IQ3_XXS + 21.8GB ngram 表 = 386 tok/s code / 450K ctx（jarojarojaro-jaro）；Strata-rdna3 fork + UD-IQ4_XS + DFlash2 zh60k = ~267 tok/s EN/CODE 均值（yoruraven）。另有 scoria 自调 5.31 bpw `iq5`（i8g64 dense + q6g32 lm_head + Q4_K MTP experts）、FitQ 2.0 trellis→Int8 WMMA 直解（jraw95，R9700 353 tok/s）、EXL3 2.5-4.2 bpw trellis 系（Luke458/hibobmaster/busterwood/mxft）、W4A16-Kosken（koskenai，vLLM）、yasakani LNORD 不对称 4 档、snailbrainx I4R128。IQ4R-V4 本身仍是「容器完整性 + DFlash2 配对」最成熟的路线。
2. **RDNA3 专属 kernel：有，而且最值钱的一仓直接服务我们的引擎。** nerdrx/rdna3-fusions：libr4d 178 op families vs libr3d 69，116 个 RDNA4-only fusion 移植成 drop-in `.so` 插件（librhc/libr3dmoe/libr3dx，kbench 2088/2088），dormant 待 graph 点名；另有一批 RDNA3 kernel 源级补丁：kiiiyooo666（Strata 0.1.76 241KiB/23 文件）、Theblackcat98（Vulkan MTP fusion + 自研 HIP 引擎 3.02×）、twystycz（wave32 fork prefill +94%/+246%）、kiiiyooo/abddba/bigbrid 的 Strata 补丁族、znwang-gpu/hip-rdna（纯 PyTorch wave32 GDN kernel，DeltaRule 15.9×）。
3. **400K 级长上下文：有，且不止一家。** wiersbitzki Loom：**700K ctx + MTP** 在 7900 XTX 上 crash-tested（236/263 tok/s）；jarojaro Citri **450K**（19.1 GiB）；kkomia **524,288** int8 KV 锁页 5.16 GiB；abddba **503K** prefill 3,839；victoralcazar **360K 平坦 decode**（178-190 tok/s 到 337K）；machddev R9700 **1M**（143.7 tok/s @1M fast 档）；twystycz wave32 llama.cpp **1M**；RaffaeleSpezia MI50 **1,048,576**（KV-in-RAM 11.2×）；CyberZenSec 8×128K = 1.05M slot。
4. **Radiance/Brilliance 同门：至少 14 个 fork/配方仓**（见 F 组），其中 765pro72 ×2 和 TONYBTK 是 Brilliance 直接部署报告（9070 XT 256K 272.7 tok/s 阶梯 + warm-expert 驻留），nerdrx/rdna3-fusions 是 Radiance 的 RDNA3 kernel 插件仓，gemmt/syuhsyhu-cell/philemon1977 是上游 Radiance 的 arch 移植仓。上游 adamczhang/Brilliance 的 fork 里值得看的是 **a935027590/windows-gfx1100**（给上游加 opt-in Windows gfx1100 支持）。

---

## A. RX 7900 XTX / XT（gfx1100，同卡）——重点组

### A1. kazuho/citri-qwen4-rx7900xtx ★67 · 2026-12-22
- **引擎**：Citri（Kazuho Oku；Citron 拆成 runtime + 每模型引擎，RubyGems 分发；`citri --engine Qwen4/RX7900XTX --listen`）。钉住 llama.cpp + LangFix commits。
- **量化**：默认 ISTA-DASLab GSQ-RCO **IQ3_XXS（15.5GB）+ 共享 Q8_0 ngram 表（21.8GB）**；另有 Q4_K_S（20.9GB）。**DFlash2 BF16 drafter（0.8GB，gufo-org 转 RadixArk）默认开**，vision 默认开。
- **速度**：见 A2（同卡实测 386 tok/s code）。65K prompt @ 256K 默认窗。
- **机制**：长上下文 + agentic 单机定位；ngram 表链接到第二 shard 名下由 loader 处理；`--draft/--mmproj` 本地文件覆盖。
- **值得捡**：这是同卡生态里维护最认真的独立引擎；IQ3_XXS+ngram 表路线的参考实现。

### A2. jarojarojaro-jaro/7900-xtx ★17 · 2026-12-22
- enigmalabz 的「每模型最佳配置」集（stock 7900 XTX 24GB Linux，无 OC 无调压）。
- **Qwen4 35B**（SC117 uncensored，GSQ-RCO IQ3_XXS，Citri）：**code 386 tok/s / prose 234 / 30K prompt 读 4,109 tok/s，450K ctx，peak VRAM 19.1 GiB**（T=0，EN，7 任务 code 均值）。另有 OPTIMIZATIONS.md 提速记录；Inkling 2 Mini 633,877 tokens 实测。
- **值得捡**：同卡最高公开 decode 数字之一；口径是短-中 prompt code，与本机 400K chat 不可直接比，但证明 IQ3_XXS+Citri+450K 组合在 24GB 上成立。

### A3. Cedriceuh/freetoken-rdna3 ★29 · 2026-12-18
- FreeToken MoE 引擎（ROCm RDNA3 tuned）。NVFP4：32GiB 配置 **181-281 tok/s** decode + 6-7K prefill；单 XTX 26GiB NVFP4 156-179 tok/s、4.8-5.2K prefill、TTFT 0.26s。还跑 Qwen3.8-Flash-Next EXL3 3.05bpw、Mistral 5 Nano MXFP4。
- **值得捡**：NVFP4-on-RDNA3 的少数数据点。

### A4. victoralcazardev/rx7900xtx-local-llm ★15 · 2026-12-13
- 自研 **Rust + Vulkan（GLSL/SPIR-V）RADV 引擎**；SC117 GSQ-RCO IQ3_XXS + MTP；272W cap；**360,448 ctx，q8 KV**。
- decode prose/code：33K 178.9/259.5 → 259K 188.4/211.1 → **337K 190.3/257.8（平坦甚至反升）**；prefill 4.1-4.3K；RULER 80/80 @330K（326 tok/s）；warm load 0.75s；自称比 Avalon ROCm decode +52-87%。
- **值得捡**：同卡 360K 平坦 decode 画像（我们 400K 只有 225）；272W 功耗纪律；Vulkan 路线的对照样本。

### A5. Theblackcat98/rdna3-qwen4-opt ★14 · 2026-12-08
- RX 7900 XT 20GB gfx1100，qwen4exp UD-IQ4_XS。Phase 0-3：Mesa RADV **Vulkan kernel fusions** + 多 token MTP verify fusions + llama_moe_cache/fit.cpp 补丁 → patched llama.cpp Vulkan MTP2 code 142.48、MTP3 256K 113.99；Phase 4 自研 C++20/HIP 引擎（读任意 GGUF 档）：64K Q4_0 MTP2 159.19 → **+DFlash2（DF2-4/DF2-5）169.13/180.04 = 3.02× stock HIP**。
- **值得捡**：20GB 卡上的 DFlash2 全链；Vulkan MTP fusion 补丁。

### A6. thiefyzheng/scoria ★6 · 2026-12-15
- 从零 C++/HIP（Linux ROCm，无 CUDA），Basalt 启发，纯 `v_wmma_f32_16x16x16_f16` + 96MiB MALL。
- 自调 **5.31 bpw `iq5` 档**（i8g64 dense、q6g32 lm_head、f16 hc-up 层 0-9、Q4_K MTP draft experts、routed experts 在 ik_llama）。plain ~163/174 tok/s（OC ~174）；MTP3 ~209；**prefill 3,394/5,334/5,760/5,542（512/2K/8K/32K）**；KV-stream 61K/131K/250K = 5,221/4,597/3,782；**1M ctx decode 74.8 tok/s（host-RAM KV，bit-exact）**。
- kernel 微基准：**lm_head GEMV（248320×2048，q6g32）0.427 ms = 967 GB/s**；dense WMMA gemm_i8g64 M=1024 72.1 TFLOPS；Flash-QSA WMMA prefill 2.60/2.06 ms/层（FP16/INT8 KV）。
- **值得捡**：lm_head 967 GB/s ≈ HBM 纯流 roofline（我们 887）——q6g32 的 lm_head 值得抄；iq5 量化配方；SSD prefix cache + think-budget server。

### A7. twystycz/llama.cpp-beta-wave32 ★1 · 2026-12-22
- llama.cpp（756aea7）的 **gfx1100 Wave32 fork**，Qwen4-35B-A3B Q3_K_M（PLE on CPU，q8_0 KV）：pp2048 2,356.9 → **4,564.2（+93.7%）**；pp2048@64K 1,034.7 → 3,582.2（**+246.2%**）；tg128 113.6 → 147.6（+29.9%）；64K decode 116.3；draft-mtp spec 142.5 → 183.5（+28.8%，v0.5 峰 207.2）。Muse Glimmer DFlash-2 同 fork。
- **值得捡**：llama.cpp 基线的 wave32 上限参考；PLE-on-CPU 配置。

### A8. abddba1313-art/qwen4-7900xt-strata-tuning ★1 · 2026-12-22
- Strata 0.1.73（PR#7774 树）7900 XT gfx1100 Windows HIP。16K/47K/503K prefill = 4,733 / 4,670-4,708 / **3,839**；decode MTP4 = 175.7 / 157.2（合成）/ 178.9（真实）/ 145.4@503K。
- 配方：`--kv int8` 优于 k8v4（prefill +5.4%、KLD 0.0203→0.00135）；STRATA_PF_DOWN_IQ 默认开 +10.2%；**编译器钉 clang 24（clang 21 慢 27.3%）**；`--vram-reserve 3000` 解 #9571（Balanced 5-7 tok/s，机制在 q4_kv_elastic.cu）。
- **值得捡**：int8 KV + DOWN_IQ + 编译器钉版的方法论；503K prefill 数据。

### A9. nerdrx/rdna3-fusions ★0 · 2026-12-17 —— 已克隆深读
- **目标**：libr4d（RDNA4）178 op families，libr3d（gfx1100）只有 69 —— **116 个 RDNA4-only fusion**（多为 hyper-connection/gated-residual MoE 类的单发射融合）移植成 Radiance drop-in `.so` 插件（abi 50，stable C ABI，无需重编引擎）。
- **已交付**：`librhc.so`（9 行：mhc_collapse_rmsnorm 2→1、mhc_post_collapse_rmsnorm 3→1 rank#1、rmsnorm_ihc_junction 5→1、ihc_pre/post、gate_mul、token-gate stretch×3）、`libr3dmoe.so`（4 行：inverted-index MoE 对 moe_scatter_inv_i32 + moe_gather_inv_bf16、gemm_nt_q_multi ≤5 int8 单发射、gemm_nt_multi ≤3 bf16）、`libr3dx.so`（rmsnorm_bf16 exemplar + 4 stubs）。**rad-kbench 2088/2088 通过 0 diverged**。
- **状态**：行是 dormant 的 —— 引擎 graph 现在仍发 unfused singles（~243 hc-path + ~730 MoE-path launches/step）；激活 = graph/binding 改名，不用重编。预期收益 ~80-160 launches/fwd 省在 hc 路径（≈0.5-1 ms / 10.3-13.5 ms step）+ MoE 路径同量。
- **踩坑**：IQ8R 权重下 declare 冲突（gemm_nt_q_i8a8_halo 要 relayout 形式 vs gemm_i8a8_multi 要 raw int8 形式，「a weight is stored once」）→ 用 inert constraint park 掉该行；教训「declare-phase collisions are geometric, not graph-bound」。
- 其模型正是 qwen4-35b-a3b-uncensored-iq4r-v4（sustained decode ~311 tok/s，他们的盒子）。
- **值得捡**：**全场与本机引擎最直接相关的一仓**。qwen4exp_fp8 plugin、IQ4R trellis、4-stream、QSA、PLE、MTP 全同款。下一步照抄：把 fused 行点名进 graph / 并入 libr3d。

### A10. nerdrx/NeuraliX ★0 · 2026-12-07
- 从零 C++20 引擎（运行时零 llama.cpp），9/9 dequant 类型 bit-exact。关键发现：**E == QK_K == 256 → 一个 256 权重量化块恰好覆盖一个 (i,f) 位置的全部 experts** → fused MoE FFN 直接在原生 interleaved-quant 布局上跑（moe_calls=1458, failures=0）；hip_gemv 4.8-44× CPU。M6 GPU 集成中。
- **值得捡**：E==QK_K 的融合观察对 libr3d 的 moe kernel 布局有直接意义。

### A11. gemmt/radiance-fork-RDNA3 ★0 · 2026-12-18 ＋ A12. syhu-cell/radiance ★6 · 2026-12-09
- 同一件事的两个版本：Radiance 2.6.0（codeberg 9daa52a9）补全 RDNA3 kernels（libr3d）。gemmt：**RX 7900 XTX 300K prefill 5,636 / 300K decode 136-139 tok/s、20.0 GiB、320K ctx**。syhu-cell：已被上游 2.7.0 原生 RDNA3 取代（其数字 5,715 prefill / 139-165 decode @320K）。
- **值得捡**：确认上游 2.7.0+ libr3d 原生可用；这两个 fork 是 2.6.0 时代的历史存档。

### A13. NemoNobody/seppia-hip ★0 · 2026-12-12
- seppia（CUDA 引擎）→ HIP gfx1100（ROCm 7.2.4）：**512K ctx on 24 GiB**；MTP ~93 vs plain ~61（短上下文）、~75 vs ~52 @36K；wave32 WMMA intrinsics；gfx1201 名义支持未验证。未移植：Inkling-2、SealKV、非 MTP drafter、vision、IQ1/2/3。

### A14. kiiiyooo666/Qwen4-7900XTX-Strata-Patch ★4 · 2026-12-12
- Strata 0.1.76 基（7f7dda380）84 轮调优，**strata-qwen4-gfx1100.patch ≈241 KiB、23 文件 +2784/-302**，全部 `#if defined(STRATA_USE_HIP)` 宏保护 → 任何 AMD HIP 卡可重编受益。
- 内容：nofp8 分支消除（-DSTRATA_KV_FP8=OFF 去 INT8 KV 热路径 FP8 判断）；**RDNA3 wave32 `__permlanex16` 乱码 → `__shfl_xor_sync`**；MOE_SH9 + fused prefill（moe_fused_iq.cu/moe_p1a.cu，--prefill 10240 时 prefill +40% → **5000+ tok/s**）；QSA_INDEX_SHARE=1 + STRATA_SELECT_LONG=1（110K 双图分流）；SWAR 半波解包（IQ3_XXS）；GDN_FUSE_QKVZ / QSA_FUSE_KV / FUSE_CONVAB / FUSE_HEAD_GR；**rdna_gr.cu 单波无原子锁归约（STRATA_GR_RDNA_V3=3）**；DF2_Q4_FAST=1。
- **值得捡**：RDNA3 kernel 源级补丁的最大一箱；很多开关可直接对到 libr3d 同名 op。

### A15. yoruraven/rx7900xtx-qwen4-strata-rdna3-recipe ★0 · 2026-12-21
- nicejunjie/Strata-rdna3（7f59195）+ UD-IQ4_XS + DFlash2 zh60k，262K ctx：**prefill ~5,400；decode EN ~206 / CODE ~328 / ZH ~168（EN+CODE 均值 ~267）**；无 spec 134-139 + prefill 6,361。对照：Citron Q4_K_S 178/146/288/4,101；Carnelian MTP 148.5/113.7/210.4/3,726。
- **值得捡**：同卡 Strata 家族最高 decode；spec8/conf 0.65 的 knob 组合记录。

### A16. Sikianri/qwen4-35b-a3b-rdna3 ★3 · 2026-12-06
- 24GB RDNA3，OpenUncensored Q4_K_M + Q8_0 DFlash2，OpenCode 2.4.4 实测：**DFlash2 width 3→6：greedy 172.28→210.18（+22%）**、default sampling 163.70→189.64（+15.8%）；3→4 183.59→205.03。replay.py 可复算。
- **值得捡**：drafter 宽度扫描的方法论与数字（对我们 draft-depth 调参有参照）。

### A17. luochenyi2025/AMD-Engine-7900XTX ★1 · 2026-12-18
- 自研 AMD-Engine（非 llama.cpp）7900 XTX：UD-IQ4_XS + mmproj、q8 KV、262,144 ctx（max prompt 262,143）、MTP --spec 2；VRAM 92.6%（llama.cpp 99.7% 只剩 74MB，256K OOM）。v2：**MTP hnorm full-width RMSNorm kernel 修复 → prefill +16.5%**；v3：**只换 Mesa 26.3.2 SO → decode +5.3-8.1%（global_load_b32 −24.2%）**；PF_GEMM_AHEAD=4 回归（occupancy 减半）。
- **值得捡**：「Mesa SO 白送 decode」这条对我们（ROCm Windows）同样可查。

### A18. Oskis-Poskis/mad-chonk ★1 · 2026-12-23
- Vulkan 引擎 7900 XTX：Swift Heretic IQ3_XXS **adaptive MTP3：decode 363.9 vs llama.cpp 145.3（2.50×）@256K；179.2 vs 54.6（3.28×）@128K**；VRAM 17.2-18.8 GiB；llama.cpp 对照臂 `--spec-type draft-mtp --spec-draft-n-max 3 -ctkd/-ctvd q8_0`；host-expert-layers 10。

### A19. bigbrid2023/rx7900xtx-qwen4-strata-tuning ★0 · 2026-12-20
- 7900 XTX 调优箱 + field guide（Linux ROCm 7.1 OCuLink eGPU / Windows 双卡无 P2P）。**r13rpw2 补丁**（STRATA_GR_DOWN_RPW=2、COMMIT_ASYNC_MGPU=1、RDNA_Q6K=1、MTP_QFUSE=1、VERIFY_COHERENT=1）= decode +21-25% 且修 --kv-grow 回归；R13_A_safe conv 154.6 / struct 174.9 / prose 150.7。
- 教训：**OCuLink 可报 x16 而 root port 实际 Gen1 x4（0.9 GB/s H2D）——调 kernel 前先审计整条 PCIe 链**；RDNA3 无 FP4/FP8 TC → prefill 对 Blackwell ~3× 差距（16K 3,177 vs 9,705）。

### A20. wiersbitzki/qwen4-35b-loom-rx7900xtx ★0 · 2026-12-21
- AMD Loom（hrx-loom 0.3.0，loom-serve）7900 XTX：**GSQ IQ3_S + MTP 700K ctx crash-tested**（带图 ~560K），decode 236/263 tok/s（thinking on/off）；UD-IQ4_XS 256K w/ MTP（无 MTP 512K，text only）229/248；prefill 4.1-4.8K / 32K 2.9K。
- 机制：**4-bit KV（~7-8 KB/tok）+ 8-bit sparse-attn keys** 才装得下 700K；ngram 表（IQ4_NL 11.5GB）不进 VRAM。
- **值得捡**：本机同卡的 700K 记录 + 4bit KV 配方；Loom 是第二引擎参照。

### A21. fischerf/tokenkessel ★2 · 2026-12-22
- Windows HIP 引擎（基于 rdna3-qwen4-opt），只编 gfx1100；UD-IQ4_XS 29.8GiB 全 40 MoE 层进 VRAM：**~150-195 tok/s，128K ctx，~157@124K，≈2× llama.cpp/Ollama**；OpenAI API :8085。

### A22. yoboyong/qwen4-7900xtx ★0 · 2026-12-20
- Windows Strata 0.1.83 rdna3 包 + UD-IQ4_XS：预热 8 请求中位 **131.8 tok/s**；130,926-token prompt 出 320 tok = 106.7 tok/s。DSH 直连同机 API。

### A23. FeliksMaks/Qwen4-Vulkan-AMD ★0 · 2026-12-22
- Crimson 线补丁集（Carnelian q4_lite + DFlash2 Q8 HIP + Strata/Niko1221 808,819 行引擎；loader 只 +149/-13）：7900 XT **code 354.74 tok/s**（--spec 6、STRATA_VERIFY_ASYNC_LAUNCH=0）、fact 193.7/208.96；MTP4 260.81 + prefill 2,438（4K 冷）；qwen4-vk（Rust+Vulkan）159.4→216-228（RPG_2048=16、HC_DOWN_RPG=5）；qwen4-amd HIP WP5 原生 kernel `native_q6_k_rpt2_kernel`（+72/-1 in native_mmvq.cu）、native_down_iq3s_wp5 → 112.9 中位；AMDVLK FMA prefill shader；PLE row cache；GSQ-RCO-IQ3_S + MTP；量化源 ISTA-DASLab/Unsloth/RadixArk。

### A24. Foxfire1st/qwen4-35b-a3b-amd-9700-xtx-recipe ★1 · 2026-12-12（实际是 7900 XTX）
- Strata v0.2.27（117c554a）+ ISTA GSQ-RCO IQ3_XXS（15.54GB + 40.96GB ngram BF16）+ Dec-7 MTP 头 **Q4_K→Q4_0 repack**（repack_mtp_q4_0.py，--spec 7 --spec-min-p 0.50 --lookup-chain 4）+ JsonCopyDrafter；LT75、STRATA_RDNA_KQ_ALL=1、--prefill 8192；持续 370-410W；N=3 交错确定跑；22 个 HIP 补丁。

### A25. SaedestOne/qwen4-7900xtx-benchmarks ★0 · 2026-12-16
- Strata standard-v1 套件（0.1.49.1 prebuilt）7900 XTX：UD-IQ4_XS short **256.9** / 4k 216.9 / 16k 230.8 tok/s（prefill 6.2-7.1K）；UD-Q4_K_XL 209.4/189.2/191.5；c=4 聚合 240.7；每臂 10 跑。

### A26. kkomia/rx7900xt-qwen4-35b-a3b ★2 · 2026-12-15
- 7900 XT 20GB Windows（AlligatorDan/Strata-7900XTX b9369a90 wave32 + 官方 0.1.76 运行库）：IQ3_XXS、**524,288 ctx、int8 KV 锁页 5.16 GiB**、--spec 4 MTP、**56 个环境开关**。FUSION-001 通用草稿词表（106,299 ids，decode +5.27% A/B）；FUSION-008 设备端 hit 规划（pcie_frac=0、miss 全走 CPU，去空 PCIe expert kernel 发射）；decode 190.5/194.3。

### A27. faf-net/strata-xtx ★2 · 2026-12-22
- 非官方 Strata fork `0.2.37-xtx3`：**215 行/5 文件**，引擎自识别 gfx1100 后自动套 28 开关表（27 个新设）→ 长 prompt prefill **1.2-1.8×**、零配置；`STRATA_GFX1100_DEFAULTS=0` 一键关；非有限值自重启救援。（其模型是 Qwen3.8-Flash-Next，机制可迁移。）

### A28. ffexy/vega-forge ★1 · 2026-12-09（+ vega-forge-results）
- 2×MI50 gfx906 Furnace（sixvolts/llamacpp-gfx906-furnace @9e48825）+ PLE pipeline 补丁 + **DFlash2 ATTN_MIX target-layer capture**（基于 PR#33695），Q8_0 draft n_max=3 pinned ROCm1：**121.42 TG @8K / 89.88 @64K / 72.98 @128K（F16 KV）**；batch 2048、ctx 139,392、生产 smoke 104.69。

### A29. 1587284369/Qwen4-6700XT-12GB-ROCm ★0 · 2026-12-19
- RX 6700 XT gfx1031 12GB：自编译 ROCm 10.2 llama.cpp（预编译崩）；UD-IQ2_XXS 21.8GB；**38 tok/s**、512K 上限；一个 flag 决定 5→38；stock Strata 只 28-31 且 512K 掉到 4。

## B. RDNA4（gfx1200/1201：R9700 / 9070 XT / 9060 XT）

### B1. machddev/radiance-r9700-qwen4 ★15 · 2026-12-05
- Radiance 2.5.0 双 R9700 fork，目标原生 1M ctx。三档：`--0ulp`（严格 bit-exact，0 register spill）、`--fast`（wht6≥384KB，prefill 峰 15.6K tok/s）、`--dflash2`（RadixArk DFlash2 + RAD_DF2_SHORT_CTX=8192 + qkv_norm）。
- **short decode：stock 157.8 → 0ULP 274.7 → fast 273.6 → dflash2 318.8（峰 359.8；RADIANCE_HC_QUANT_E4M3=1 时 381.2）**；128K 199.2（fast）；256K 182.7；512K 168.9（0ULP）；**1M（1,039,862 tok）143.7 tok/s = 6.96 ms/tok（fast）**。
- **RADIANCE_HC_QUANT_E4M3=1**：80 个 HC mixing 矩阵 BF16→FP8 E4M3，−320 MiB/GPU，解锁 RDNA4 WMMA Form G + Kernel B3。
- **值得捡**：同引擎家族在 RDNA4 的 1M 上限与 E4M3 HC 量化技巧。

### B2. Code000-211/RadianceQwen4 ★1 · 2026-12-16
- Radiance 2.9.0（acd9098）gfx1201 fork；容器 `qwen4-35b-a3b-iq4r-v4-df2.rad` / `-incoai-df2.rad`（40.5 GiB，Gated DeltaNet/GQA8 + 4-stream）。R9700 32k TP=1：**prefill 8,532→10,322（i8 KV + RadixArk DF2）**；det decode 170.68→**252.61（+48%）**；DFlash2 接受率 0.232→**0.469**（greedy 0.546）；TP=2 加权 327（+10.6%）。

### B3. Spizzerp/qwen4-35b-a3b-r9700-radiance ★6 · 2026-12-05
- radiance 2.5.0 + 6 补丁（0004-0006 是 drafting：**DFlash2 drafter 保训练块**）；davetha 4-bit 文件；200K ctx 4 会话真实负载：写代码 365（plain preset 373）vs stock 344；文件编辑 625 vs 458；工具调用 353 vs 325。

### B4. drwolfen/qwen4-35b-a3b-r9700-radiance ★1 · 2026-12-09
- StillDeadcode/radiance v2.6.0 fork，双 R9700 64GiB、235W cap；Muoniolalusta **IQ8R-HQ** .rad 容器（54.22 GiB 含 DFlash2；PLE 0x3ba8 pin 在 NUMA-0 host RAM 19.07 GiB）；gfx1201 kernel 优化：Infinity Cache 驻留锁（RADIANCE_MOE_NT_LOAD）、死 HC quantize 分配消除、**wave32 coalesced RoPE/norm + attention（gen_lds_barrier 替 barrier 模式）**；bit-exact TP wire；GHCR Docker 镜像。

### B5. Terrydaktal/qwen4-r9700 ★0 · 2026-12-18 / mainlobelabs/mainlobe-rdna ★2 · 2026-12-07
- Terrydaktal：R9700 原生 Radiance 补丁 + 资格记录 + engine guide（调度/chat snapshot/Pi 协议）。
- mainlobe-rdna：Radiance 1.10.0 fork，2×R9700 TP=2 @210W：**Qwen4 510K prompt TTFT 57s → ~200 tok/s decode**；一堆 env 开关（RADIANCE_ML_HIST_MASK、NO_XPREFETCH、DRAFT_SELECT、VERIFY_FAST、MOE_FUSED、MOE_PERSIST=2、HC_AUTO、HC_LATE_NORM、AR_ONEREAD）；6-bit trunk。

### B6. jraw95/r9700-fitq2 ★1 · 2026-12-23
- ExLlamaV3 + **FitQ 2.0 trellis → 原生 Int8 WMMA（v_wmma_i32_16x16x16_iu8）**：trellis 码本直接在寄存器里解、走 Int8 MMA，不落 FP16 反量化。R9700 实测屋顶 551 GB/s / 335 Int8 TOPS（ECC-on）。
- **4bpw+DFlash2：copy_edit 353.2、code_nothink 240.6、prefill 7,081、bsz16 919.9-934.8（2.5×）**；base decode 82-83；lm_head 521.8 GB/s = 94.7% 屋顶。对照 RedShift 6bpw 224.2 / patched llama.cpp Vulkan UD-Q3_K_XL 197 / EXL3-HIP 3bpw+MTP 175.9。
- **值得捡**：RDNA4 上「trellis 解码直进 WMMA」的完整 kernel 故事（lead 问的 trellis 解码）。

### B7. parth-thakre/exl3-rdna4-recipes ★33 · 2026-12-22
- RX 9070 XT 16GB 的 EXL3 配方集：原生 1M ctx、DFlash2 + 自适应 MTP、vision、工具调用；比 stock ExLlamaV3 decode 最高 **4.82×**、prefill 3.60×；install.sh/ps1 一键；WSL2 经 /dev/dxg+librocdxg。多模型（NemoChonk 95B、Glimmer、Qwen3.8、Inkling）。

### B8. koskenai/kosken-rdna4-hip ★1 · 2026-12-20
- vLLM ROCm 的 RDNA4 HIP decode kernel（BarraHome **W4A16-Kosken**）：MTP 4 spec 82.4-84.7 tok/s（vLLM stock 对照）；单 MoE 层微基准 vs stock Triton WNA16（144→993 µs 阶梯）；QSA RDNA4 launch profile = vllm#72068；GHCR 镜像。

### B9. kaze985/qwen4-35b-strata-tuning ★3 · 2026-12-20
- Strata 0.1.85 RX 9070 XT Windows：~151 tok/s decode（150.4/151.6）、prefill 4.3-4.4K @14.7K、262K ctx（int8+kv-grow）、MTP mtp-rt-iq4xs --spec 4、vision（CPU reader ~7s/图）；STRATA_HIPBLASLT_TUNING 文件 + STRATA_ARENA_PIN_GIB=13；机器状态可让同配置 68-263 摆动。

### B10. mxft/lookatmyquant-rdna4 ★0 · 2026-12-21
- LookAtMyQuant 编译器 fork → gfx1201 wave32 HIP + WMMA + OCP FP8 kernel；**Qwen4 11.8GB 量化 + native 3-bit MTP**：decode greedy MTP 123-137 / sampled 104-113 / plain 81-84；100-202K ctx 78-85；**prefill 4,974@100K、3,790@202K（9.3× stock ROCm）**；12.35GB 常驻 0 泄漏；warm load 3.6-4.5s；FullTable 共享 40.96GB BF16 ngram。

### B11. Luke458/exl3-vllm-rdna4 ★3 · 2026-12-23 / hibobmaster/9070XT-Qwen4-35B-A3B-EXL3 ★9 · 2026-12-23
- Luke458：vLLM plugin + 自研 gfx1201 kernel（ExLlamaV3 ROCm port）；**EXL3 2.99 bpw 229-295 tok/s（12.0-12.4 ms/step）256K ctx、14,449 MiB，带桌面驱动**；trellis + multi-row verify + prefill kernel；Octave/int4 KV、attention KV 在 host RAM；drafter 载入时 INT4。
- hibobmaster：C++20/HIP gfx1201 引擎，327,680 ctx，Qwen4 EXL3 v3（2.5bpw、12.03 GiB）+ Cyber-Frost v2：live decode 344-351；33,738-tok 冷 prefill 5,360（+21.7%）；327,440-tok 冷 prefill 62.86s；warm prefix TTFT 0.55-0.59s（47-51×）；4 流并发 322.5 tok/s；EXL3 fidelity：KL 0.03576、Top-1 94.49%。

### B12. CyberZenSec/Qwen4-35B-A3B-Strata-1x-R9700 ★0 · 2026-12-18
- Strata v0.2.34 预编译（strata-q4-lite-0.1.84-linux-x86_64-hip-rx9070，**W=64 默认 for gfx1200/1201**）零编译：R9700 32GB UD-IQ4_XS 全 10,240 experts 在 GPU；**solo 309 tok/s、prefill 8,769、c=8 414、8×128K 全 VRAM（1.05M slot ctx）**；BATCH_DF2=1 MAXX=3：237.2@c=2（+37%）。绕坑：#10026（c=8 质量降）、#10027（STRATA_SELECT_WMMA=0 解 GCVM_L2_PROTECTION_FAULT_STATUS 0x00801031 @28,672）、#10247（KQP+Q4 首 4-token verify 死锁）。

### B13. WalidOA27/qwen4-9070xt ★0 · 2026-12-13
- RX 9070 XT 16GB：Radiance **Unbound 1.4** + IQ4R-V4 + DFlash2 + **PLE BF16 表放 NVMe** + 212,992 ctx：Python 258.69（峰 295.43）、prose 161.29；200,611-tok 请求 TTFT 23.53s。对照 TabbyAPI EXL3 3.65bpw 91.92 e2e。DFlash2 接受率：对话 24% vs Python LRU 75%（与我们「接受率随语料摆」同款观察）。

### B14. 765pro72/rx9070xt-qwen4-brilliance-48gb ★0 · 2026-12-20 ＋ 765pro72/qwen4-16g-win-agent-deploy ★0 · 2026-12-19 ＋ TONYBTK/brilliance-qwen4-35b-rx9060xt-256k ★0 · 2026-12-20
- **Brilliance 直接部署报告三连**（我们引擎家族）：
  - 48GB 版：Brilliance v2026.12.20（**Radiance 2.11.0，ABI 52**）+ Issue#46 C++ 补丁、libr4d_qwen4、COPY_KERNELS=1、EVENT_SPIN=1、gpu-headroom=896MiB、prefix-cache=3072MiB；256K 纯 VRAM i8 KV 阶梯 47.9→113.8→195.5→**272.7 tok/s**；live mid-decode **>400 峰 / ~328 持续 / 11.94 ms/step / 78.0% 接受**；**warm-expert 驻留 6,330/10,230 experts in VRAM（9.40 GiB）、0 B RAM/disk**；纯代码 360.98 eng / 335.93 wall（75.4% 接受）。
  - 16GB agent 版：Brilliance v2026.12.14（61ef505）+ 3-bugfix patch；IQ4R-V4 + i8 KV；263 稳 / 290.88 长代码；levers：BRILLIANCE_COPY_KERNELS=1、checkpoint-slots:4、prefix-resume:nearest、draft-depth:adaptive、draft-depth-stop:0.65；**iGPU（UHD770）接桌面 = +70-90 tok/s**；prefill 5,589 / TTFT 1.07s；WattMan OC 2720MHz/-20mV/+10%。
  - 9060 XT 16GB（gfx1200）：Brilliance v2026.12.18-r2（radiance 2.10.1/ROCm 10.2）+ davetha IQ4R-V4-DFlash2 .rad（39.85 GiB）跑满 **256K**：i8 + kv-streaming 49152 + 视觉塔 RAM + checkpoint-slots 4 + host-pool 7680；短文本 117-213（JSON 213.1）；**长文冷启动 NIAH 3/3：33K 98.6 / 81K 94.8 / 170K 84.1 / 240K 短答 74.4 / 240K 连写 200tok 63.2 tok/s**。
- **值得捡**：16GB 卡的 256K kv-streaming 配方、warm-expert 驻留数字、iGPU 接桌面这条（我们 XTX 不接桌面，但 9070XT 报告证明收益来源）。

### B15. pedrohrqe/qwen4-local-rx9060xt ★0 · 2026-12-22
- RX 9060 XT 16GB + Radiance Docker（Linux）：**~145 tok/s @256K**（IQ4R，128K/64K/32K 143-146，16K 149）；llama.cpp Vulkan 对照 35-44。结论句：「RDNA4 就用 Radiance（Linux）或 Brilliance（Windows）」。

### B16. Maaarcocr/qwen4-engine ★0 · 2026-12-22 / tomatoespotatoes/xvi ★1 · 2026-12-23
- Maaarcocr：C+HIP Windows 引擎（RX 9070 XT + 32GB）；GSQ-RCO IQ3_XXS 15.5GB；**权重保持文件格式、在 mat kernel 内解码（16rows×16tokens）**；5.5 GiB 最热 experts 进 VRAM，其余 page-locked RAM GPU-direct；~7GB RAM 基线。
- xvi：原生 Windows C11 引擎（RX 9070/9070 XT 16GiB）：GSQ-RCO IQ2_S + DFlash2 Q8；**全 256K ctx（270,336-tok Q8 KV）**；prefill ~6,500 t/s（16K，median 6,517）；**decode code 245-258 / prose 113-139（DFlash）**；无 DFlash code ~152；264K prompt 精确回忆。

## C. Strix Halo / APU（gfx1151 / gfx1103 / BC-250）

### C1. jaedync/crucible-strix-halo ★180 · 2026-12-23
- C++20/HIP + Rust 引擎（Strix Halo gfx1151）。**Qwen 4 35B：MTP-7、EXL3 4.08 HQ / 4.5 / 5.05 bpw、64-128GB、1M ctx：16K prefill 4,629、单流 126.0（T=0）/ 117.5、copy 298.0（--lookup 7）、16 流聚合 509.5 / 464.7**。统一动态 GPU KV 池（prefix 共享、LIFO 暂停恢复、SSD spill、/v1/crucible/kv-pool）。exact spec（MTP/DSpark/DFlash2）经 target 验证。

### C2. snailbrainx/qwen4-35b-strix-halo ★3 · 2026-12-14
- gufo 补丁 + **UD-Q4_K_XL-I4R128 + RadixArk DFlash2**，~135W：lists 213 / code 140 / prose 84 tok/s（stock gufo 0.40.0 @85W：53/54/54）；pp2048/8192 3,163/3,310；4 用户聚合 329/200/148；64K 后 decode 77-201。**I4R128 = 128 组 int4 的 expert 量化档**，值得记档。

### C3. Anothers/qwen4-gufo-strix-halo ★0 · 2026-12-19 / busterwood/shifter-780m ★114 · 2026-12-21 / Ninnix/q36 ★110 · 2026-12-22 / Trecto34/PreonStar ★19 · 2026-12-23
- Anothers：gfx1151 纯 GPU（无 NPU）自研 gufo；Q4_K_parity + MTP v2（Q8D_Q4E）+ FP16 KV 524K；**prefill 峰 4,480（16K）**；tg128 185.9（无 MTP 77.7）；多流 1-4 聚合 184.9→334.7；0/42 bit-exact。
- shifter-780m：**纯 Vulkan** Zen4 APU（780M gfx1103）引擎；Qwen4 EXL3 4.17bpw 直读 safetensors：prefill 995-1,036（warm）、decode 25.0（29.5 w/ DENSE_SQ=4）、**spec（MTP K=3）43.6-47.1**；另有 SHI4 整数打包（自研 RDNA3-native 格式）22.1-22.5 / spec 39.3-40.4。
- q36：BC-250（Skillfish 24CU 16GB UMA）Vulkan 引擎，UD-IQ2_XXS 单卡装下，SSD 流式。
- PreonStar：BC-250 $150；**BCQ v3.0 + SealKV K4V2 64K：prefill 957-1,045（MTP off 974-1,191）、decode 105.3、MTP/4× 并发 194.2-197.6（greedy）**；还跑 Inkling-2-Mini。

## D. gfx906 / gfx900 / CDNA / Hygon（老卡与 DCU）

### D1. G0ldd1/ruby-gfx906 ★79 · 2026-12-22
- Ruby 2.2.1 引擎，gfx906（MI50/MI60/Radeon VII/Pro VII），Docker；MI50 32GB @190W：UD-Q4_K_XL + MTP1 **prefill 1,727 / decode 159 tok/s**（llama.cpp 67）；native-quant matvec、int8 prefill GEMM、fused Gated kernel；7 档量化 UD-IQ2_M..UD-Q5_K_XL；1M ctx KV 在 host RAM；8 slots 聚合 340。

### D2. Svevo985/engine_inference_rust_radeon_mi50_qwen4 ★2 · 2026-12-17
- **纯 Rust + 自研 ROCm/HIP kernel（gfx906）** 零框架引擎，针对 30 GDN + 10 QSA + 256 experts top-8 + 4-stream 混合架构。演进线：23.4 → 70.85（sdot4 Q4SoA + 锁频）→ 77.13（HIP Graph 单图 ~680 kernels/token）→ 89-111（PLE L1 + madvise + FP16 SSM state 30MiB）→ **v4 Q4：132-134 tok/s（200K ctx 112.76）、prefill 1,001（4096 tok）、24.54 GiB @200K**；T11 生产：120-122 tok/s HTTP SSE、TTFT 118ms、paged KV 256K CoW + prefill GQA-8 + HC60。

### D3. awidor/VegaRT ★0 · 2026-12-22 / philemon1977/radiance-gfx906-mi50 ★0 · 2026-12-21 / milkorder ★0 / skyne98/ruquant ★1 / xxDoman/strata-gfx906 ★40 · 2026-11-22 / RaffaeleSpezia ★0 · 2026-12-21
- **VegaRT**：Rust+HIP 双 MI50（64 GiB）PP=2 流水线引擎；跑 Qwen3.8-Flash-Next IQ3_S + k8v4 + DFlash2 Q4_0 DF2P pack；wave64 kernel 0-spill、per-stage HIP graph、3-tier prefix cache（L1 VRAM 262K phys tok CoW paged k8v4 + L2 pinned host + async bulk）。技术参照（模型不是 Qwen4）。
- **philemon1977**：Radiance 2.11.0 → gfx906 三补丁（**wave64 mtp_enter kernel 进 libv20**、rad-convert --replace-draft 修复、TheRock pip wheels 构建）+ merge-dflash2.sh 容器合并脚本。
- **milkorder/qwen4-35b-prefer-mi50**：从零 C++/HIP 单 MI50 @180W（UD-Q4_K_XL）：真实 OpenCode Rust 任务 424s vs llama.cpp 601s（1.42×，77/77 cargo test）；**82K ctx 76.3-77.5 tok/s**；prefill 1,263（+21.7%）；**zero-VRAM prefix cache 复用 97.3% prompt（~5.8ms 恢复）**；MTP 采样期常开 57.7→75.8@4K；**并行 GPU radix top-k（k_topk_radix，23 VGPRs）把 48K decode 14.2→78.5（5.53×）**；324/324 bit-exact。
- **skyne98/ruquant**：W4A4（int4×int4）ggml 研究；MI50 系 4×120 t/s、1×93（Qwen3.8-27B+DFlash2）；4-bit KV attention gfx906 调优（4 waves/SIMD、2 ch/lane、K 每 workgroup 预备一次）：64K 后 DFlash2 step 72→66.7ms；「megakernel 在 gfx906 不划算：HIP-graph kernel 边界 ~1.3 µs」。
- **xxDoman/strata-gfx906**：Strata Docker 化 gfx906（ROCm 7.2.1 + 自带 rocBLAS，因官方镜像只到 gfx1010）+ 浏览器配置器。
- **RaffaeleSpezia**：MI50 32GB **1,048,576 ctx**；~50 行 ggml-vulkan-buffers.cpp 补丁 → **11.2×**（0.66 ROCm → 3.36 Vulkan → 37.59 KV-in-system-RAM → 36.65 修 bug 后）；IQ4_XS 68% 错算 = Mesa RADV 24.2.8 gfx906 bug（25.2.8+ 修复）；GGML_VK_ALLOW_SYSMEM_FALLBACK=1；KV 25 GiB 含 5 GiB sparse-attn index。
- 另：Code-of-the-Geeks/scream-mi50、LianHe-BI/dual-mi50-strata-x99（23★，2×MI50 X99 Strata）、tocque/radiance-cdna2（CDNA2 移植）、tfagnart/inference-engine-gfx900（Vega 56 gfx900 8GB，IQ3_XXS，CPU+HIP）。

### D4. DocPang/k100ai-sglang-qwen4-35b ★13 · 2026-12-23 / KK-SUPERstar/q4main ★0 · 2026-12-22
- **Hygon DCU 线**（国产 ROCm 系）：DocPang = K100AI gfx928 64GB + SGLang 0.5.22 R37 + DTK 26.10：EXPERTS-INT8 + DFlash2 bs=6、**27 个原生 gfx928 HIP kernel**（gdn_verify、hc_sw16、int8_linear split-K）；**BF16 draft KV 胜 fp8_e4m3：接受长度 3.126→3.825（+22.4%）**；3 级 HiCache（L1 474K tok、L2 948K）；JSON 139.0（+44.6%）/ math 133.3 / code 94.0 / prose 42.1 tok/s。
- KK-SUPERstar：BW1000 gfx936×2 BF16 TP2 vLLM：**111.472 tok/s MTP K=2**（step 31.9→19.1ms、2.1 tok/step、接受 81.1%）；lm_head Triton 563→419µs；draft GEMV split-K；NUMA +3.5%；K=3 反而更差（103.2）。

## E. 跨架构引擎 / 特殊路线

### E1. phoenixhaxor/exllamav3-rocm ★12 · 2026-09-26 / thefahien/elpis-on-7900xtx ★28 · 2026-11-02 / Mikifrfr/qwengine-linux ★0 · 2026-12-18
- phoenixhaxor：ExLlamaV3 → ROCm/HIP RDNA3 port（7900 XTX）；EXL3 matmul + decode attention 专用 kernel；Qwen3.8-27B + DFlash2/MTP、vision、8-bit KV 192-256K：2K 157 / 32K 147 / 99K 107 tok/s（DFlash2）。
- thefahien：elpis 模型对（Qwen3.8-27B EXL3 4.00bpw + DFlash2 draft）7900 XTX；vs llama.cpp 同卡 ~2.1× code / 1.8× math（thinking off）；30min soak 198 req 0 err、334W；131,072 ctx Q8 KV peak 22.45 GiB；51K prompt prefill 1,100。
- Mikifrfr：C++20/HIP gfx1101（7800 XT）引擎：EXL3 v2 2.5bpw、9.8 GiB PLE Engram host-mapped、Q4_0 paged KV、exact T=1.0 tree4 verify；145.75 tok/s 中位（接受 44.1%）；prefill 2,135@512 / 1,195@256K。

### E2. Azcar15/Arcan ★8 · 2026-12-09（Inkling-2-Mini，非 Qwen4，但技术同源）
- RDNA3 gfx1100 技术金矿：**4-launch 216-block persistent megakernel** 186.2 tok/s batch-1 NVFP4-All；DFlash2 MTP+parallel verify 410-425（2.33×）；WMMA prefill 6,359 @4k b=2048；256k 驻留 105、1M 48.9；PHOTON KV 实验；零 llama.cpp 依赖。

### E3. znwang-gpu/hip-rdna ★2 · 2026-12-18
- 纯 PyTorch 高带宽 **wave32 HIP 算子库**（gfx1100/1151/1201），ROCm 官方库偏 CDNA 的补位：Qwen4-35B-A3B（56B total：35B MoE + 38.15 GiB PLE）单 XTX 纯 PyTorch 67.57 tok/s、**双卡 TP=2 + 原生 1 层 MTP（K=2，77.3% 接受，O(1) rollback）121.41 tok/s（12.13× 加速，100% bit-identical）**；PCIe 3.0 x4 南桥零拷贝 AllReduce 295.1→10.0 µs（29.4×）；**Wave32 GatedDeltaNet：DeltaRule 15.9×（450.5→28.3 µs，max_err=0）、Conv1dUpdate 6.7×**、fused 单遍多步 gated_delta_rule_verify。
- **值得捡**：GDN kernel 的 wave32 实现细节（我们 400K 画像里 gdn_conv_recur 占 7.1%）。

### E4. fgroo/NoTensorStrata ★28 · 2026-12-19 / jordan01236/strata-qwen4 ★40 · 2026-12-06 / nsbradley88/talus-public ★57 · 2026-12-10 / kisentech/qwen4-35b-hip ★0 · 2026-12-17 / hfan95091-coder/Aether ★1 · 2026-12-22
- NoTensorStrata：RDNA2（RX 6800）Strata 调优；UD-IQ3_XXS：prefill 8K 2,097、decode short 113.3-114.7、16K 94.7-106.5、72K 81.4-89.9、15.57 GiB；**NVFP4 KV 全档最快 + host KV RAM ~3.5× 小于 fp16**；RDNA2 kernel（EXPDEC expert、IQ1/IQ2 family、**wave32 DFlash2 Q4 GEMM**）；TheRock 10.4.0 hermetic 栈。
- jordan01236：Strata 社区 fork 补丁；7900 XT UD-IQ3_XXS 全 experts VRAM：write 140-176 / 38K read ~3,400（llama.cpp+MTP 109-128/~1,250、官方 Strata 88-91/~1,040）；9070 XT UD-Q4_K_XL 半 experts 在 RAM：110-125 / ~4,400；GGUF reader 隐藏 MTP block（layer 40）、attn_qkv_gate 拆分、pre-tokenizer 规则；mtp_rt_qwen4.py 用文件内 MTP 层。
- talus-public：Strix Halo 128GB UMA，Rust host + HIP kernel 库；Qwen4 UD-IQ4_XS 默认 + DFlash2：KL 0.1187 / top-1 92.2%、prefill 546、decode 67.8、13.2（另一档）；vs gufo/llama.cpp 对照表。
- kisentech：异构双卡（9060 XT gfx1200 + 7800 XT gfx1101）张量并行参考实现：**wave32 native weight tiles（16×32 重打包）**、全双工 SDMA + coherent host-mem broadcast、静态双 GPU HIP Graph、4-slot MTP rollback ring。
- Aether：8060S（gfx1151 107.65 GiB UMA）+ 外接 7800 XT（gfx1101 USB4）层切分流水线；干净室 C++/HIP 引擎（7 源文件，只链 amdhip64/rocblas/hipblaslt）：UD-Q4_K_M K=18 128K int8 KV **decode 97-107 tok/s、prefill 2,218-3,052**；vs 单卡 Strata 68.8、双卡 Strata K=19 83.1。

### E5. 老卡/冷门：vramcalculator/strata-gfx803 ★20（RX 580 Polaris 跑 Strata + 官方 UI；Qwen4 35B live-verified；v0.2.37 prefill 98K 164.49 = 2.89×）/ jstamagal/Strata-gfx1030 ★13（RDNA2 fork：prompt 1.7-2.2×、answer ~1.5×、copy 2.6×；Strata Compact 11.49GB on 12GB 卡）/ gsalucci/llama-cpp-rdna2-vulkan（RX 6600 Nix flake，IQ3_XXS，MTP 接受 0.62-0.75）/ quark-stack/amd-v620-power-limit-llm（amdgpu-dkms 17 行补丁把 V620 250W 锁降到 120W；**Qwen4 decode 是带宽受限不是功率受限：180W 只丢 1.3%，prefill 才吃功率**；Gemma 4 则 2-3× 敏感）/ Krishna-Das20/hipep-server（ONNX Runtime GenAI HIP EP on 780M iGPU：37.4 tok/s @4.8k、24.5 @307k，MTP drafter，赢 llama.cpp Vulkan 与 Strata）/ MegaBlackLabel/enpitsu（gfx1103 + GTT 52GiB Q4_K_M+MTP：code 48.3）。

## F. Drafter / 量化研究仓（非部署）

- **midas-llm-research/dynadflash ★4**：DFlash 改造 = 层 2/10/18/26/34 hidden 拼接投影前加**线性门**（layer-34 hidden 算 5 权重）；冻结 Qwen3-8B target + 792K 样本训练；**接受长度 2.98→3.13（+5%）**、吞吐 +4.1%。drafter 架构改良样本。
- **LUOseu/VelaDraft ★58**：drafter 研究全家桶（VLA/PAVB zero-KV 视觉、VelaRoute、DSpark/Domino/DFlare/DFlash2 变体）；Ascend NPU 训练；Qwen3.6-35B-A3B 400K checkpoint。技术雷达。
- **JayYun98/Draftfit ★6**：drafter 训练器套件（DSpark/DFlash/DFlash2/EAGLE3/EAGLE4/PEagle/Domino），FSDP，joint backbone training；vLLM BF16 parity 失败记录。
- Signalistics/swift-qwen4-35b-hipfire ★0：hipfire MQ4-XTS-RTN-SYM 配方仓（trunk 39.46 GiB + 128 embedded Q8 PLE shards 21.76GB + 1207 条目 MTP 头 + DFlash2 378.5 MiB draft）；1,338 tensor 逐一 SHA-256 diff 只动 130 个 attention 投影；1,815 kernels / 10,607 WMMAs / 7,381 DPP bit-for-bit；max_seq 196,608。
- Quackster/tessera ★5：ROCm+Vulkan 引擎（Qwen3.8-27B 为主）；DFlash2 4.4 tok/step @27B MXFP4；KV fp32/fp16/int8/4bit/FP8 row-parallel；W4A8 opt-in。作者硬件 7900 XTX + 2×R9700。
- Yasakani ★213（NVIDIA 为主但 AMD 社区实测）：LNORD 不对称 MoE 量化 4 档（Max-Quality 17.92GiB → Speed-Light 10.84GiB）+ Q8_32 Core + BF16 Idx/PLE；host-RAM PLE sidecar（9.84/19.07 GiB 或 mmap）；R9700/9070XT/9060XT/8060S 社区实测在列；Qwen4 DFlash2 q8 draft 0.43GiB。
- lifeidle/qwen4-35b-a3b-benchmarks ★34 · 2026-12-23：**137 跑的量化×硬件×引擎 benchmark 矩阵**（L1 硬件/VRAM × L2 量化 × L3 引擎三级标签，⚠=派生权重/短 prompt 峰值/SSD 流式）；分 VRAM 档选型表（8GB→多卡服务器）。跨引擎对比数据的最佳单一来源。

## G. 汇总：值得动 vs 不值得

### 值得动（按对本机项目的价值排序）

| # | 仓库 | 捡什么 | 落点 |
|---|---|---|---|
| 1 | **nerdrx/rdna3-fusions** | 116 个 RDNA4-only fusion 的 drop-in .so 移植（librhc 9 行 + libr3dmoe 4 行 + exemplar），kbench 2088/2088；同模型同引擎 | 直接进 libr3d 试验分支；graph 点名 fused op 即可激活（预期 hc 路径省 0.5-1 ms/step） |
| 2 | **kiiiyooo666 patch（241KiB/23 文件）** | wave32 permlanex16 修复、MOE_SH9 fused prefill、QSA_INDEX_SHARE、SWAR 半波解包、rdna_gr 无原子归约、DF2_Q4_FAST | libr3d kernel 对表排查同名 op |
| 3 | **scoria（thiefyzheng）** | lm_head q6g32 GEMV 967 GB/s（≈HBM roofline）；iq5 5.31bpw 配方；1M ctx host-RAM KV | lm_head 量化档实验（我们 logits_gemm 占 5.4%） |
| 4 | **znwang-gpu/hip-rdna** | Wave32 GatedDeltaNet kernel（DeltaRule 15.9×、fused 单遍多步 verify） | gdn_conv_recur（400K 画像 7.1%）参考实现 |
| 5 | **twystycz wave32 llama.cpp fork** | prefill +94%/+246%、MTP spec +29% 的纯 wave32 llama.cpp 数据 | llama.cpp 对照臂升级基线 |
| 6 | **wiersbitzki Loom 700K** | 4-bit KV + 8-bit sparse keys → 同卡 700K ctx；ngram 表不进 VRAM | 我们 400K 全驻留之外的「更长更省」路线 |
| 7 | **victoralcazardev（360K 平坦）** | Rust+Vulkan 引擎 178-190 tok/s 平坦到 337K；272W cap；RULER 80/80 | 长上下文平坦性对照；功耗纪律 |
| 8 | **yoruraven / abddba / bigbrid（Strata 配方族）** | int8 KV + DOWN_IQ + clang24 钉版；r13rpw2 五开关 +21-25%；--vram-reserve 3000 机制 | Strata 系开关语义交叉验证（q4_kv_elastic.cu） |
| 9 | **765pro72 ×2 + TONYBTK（Brilliance 部署报告）** | warm-expert 驻留 6,330/10,230；16GB 卡 256K kv-streaming 49152 配方；iGPU 接桌面 +70-90 tok/s；draft-depth:adaptive / draft-depth-stop:0.65 | Brilliance 配置对表；16GB 卡参考 |
| 10 | **machddev（Radiance R9700）** | RADIANCE_HC_QUANT_E4M3（HC 矩阵 FP8 化 −320MiB + 解锁 WMMA Form G/B3）；1M ctx 143.7 tok/s | 同引擎上游能力清单（E4M3 HC 或可移植 libr3d） |
| 11 | **jraw95 FitQ2** | trellis→Int8 WMMA 直解（94.7% 屋顶）；bsz16 919.9 | RDNA4 移植源；trellis 解码故事 |
| 12 | **luochenyi2025 v3** | 只换 Mesa SO → decode +5.3-8.1%（global_load_b32 −24.2%） | Windows ROCm/Mesa 版本对照（本机待查） |
| 13 | **lifeidle benchmark 矩阵 +yasakani** | 137 跑跨引擎数据；LNORD 不对称量化档 | 数据源；量化档候选 |
| 14 | **midas dynadflash / VelaDraft / Draftfit / Sikianri** | drafter 架构改良（门控层权重 +5% 接受）；DFlash2 宽度扫描（width 3→6 +22%） | drafter 下一轮实验设计 |
| 15 | **DocPang（Hygon SGLang）** | 27 个 gfx928 原生 kernel；**BF16 draft KV > fp8_e4m3（+22.4% 接受）** | draft KV 精度对照（我们 draft 容器是定死的，但可验） |
| 16 | **quark-stack V620** | decode 带宽受限、prefill 功率受限的分离结论 | 功耗实验设计参照 |

### 不值得动（判负/存档理由）

| 仓库 | 理由 |
|---|---|
| Azcar15/Arcan | 模型是 Inkling-2-Mini 非 Qwen4；megakernel 技术已吸过（PHOTON 线） |
| ffexy/vega-forge、G0ldd1/ruby、Svevo985、milkorder、RaffaeleSpezia、xxDoman、skyne98 | gfx906 老卡线：数字 impressif 但与 gfx1100 kernel 不通用；只留 mtp_enter/DFlash2 容器合并脚本做记录 |
| faf-net/strata-xtx | 机制好（28 开关表）但模型是 Qwen3.8-Flash-Next；等 Qwen4 实测再捡 |
| Cedriceuh/freetoken、koskenai、Mikifrfr、phoenixhaxor、thefahien | EXL3/FreeToken/vLLM 系：RDNA3 上 157 tok/s 级，低于本机 225；数据点留档 |
| busterwood/shifter-780m、Ninnix/q36、Trecto34/PreonStar、vramcalculator/strata-gfx803、jstamagal、gsalucci、Krishna-Das20、MegaBlackLabel、tfagnart | APU/老卡/Vulkan 线：带宽天花板不同，kernel 不可移植；q36 的 BCQ 格式与 PreonStar SealKV 留档 |
| jaedync/crucible、snailbrainx、Anothers、nsbradley88/talus | Strix Halo UMA：128GB 统一内存画像与 24GB+PCIe 完全不同；I4R128 与 gufo 数字留档 |
| hfan95091/Aether、kisentech、mainlobe-rdna、Terrydaktal、drwolfen、Spizzerp | 双卡/异构/资格记录类：单卡项目参考意义有限；drwolfen 的 Infinity Cache 驻留锁与 wave32 RoPE coalesce 值得看一眼 |
| Quackster/tessera、JayYun98/Draftfit、LUOseu/VelaDraft、8BitSpaceman、avran、vipenl26 | 研究/训练仓：无 AMD 部署数字，雷达级 |
| WalidOA27、kaze985、kiiiyooo 之外的 16GB Strata 档、pedrohrqe、tomatoespotatoes/xvi、Maaarcocr、CyberZenSec、WalidOA27 | 16GB RDNA4 档：与我们 24GB 画像差异大；WalidOA27 的「PLE 表放 NVMe」与 CyberZenSec 的 W=64/GCVM 坑留档 |
| Signalistics/swift-hipfire | hipfire 线已翻过（lead 已知） |

### 未覆盖/存疑
- Code-of-the-Geeks/scream-mi50、LianHe-BI/dual-mi50-strata-x99、tocque/radiance-cdna2、kanten2/OmegaHIP、Mechres/ocak、Delta-Bob/banana-rs、gdexkarma/citri-qwen4heretic、MrLordCat/llama.cpp-rdna-lab、LeoStehlik、GEEKOMOfficial、cssn12333、Virathamere、rrenz80、ethanbanker、dd777mine、tasmaikeni13、ArthurianX、WUDANMU00、AmanoTooko、Vop3p、HaianCao/Triskelor、tcsenpai/polymerase、boxwrench、jayleaton/tensorfold、sasasin/sinference、Luca458(=Luke458 重复)、avran-ai/dflash2-trainer、8BitSpacemanSpiff、vipenl26 —— README 为空或纯脚本仓，未深读；均无独立机制声明。
- 「mad dot」专项：只有 scoria（q6g32 lm_head 967 GB/s）与 znwang（wave32 GDN）触及；没找到独立 mad_f32 dot-product kernel 仓。
- IQ4R 专属容器实验（除 davetha 外）：philemon1977 的 merge-dflash2.sh（DFlash2 safetensors → .rad 合并）是唯一一个动容器结构的，且是 gfx906。

## 附：清扫台账
- 搜索 JSON 20 份、README 92 份、digest.txt 1435 行、repo 元数据 90 仓，全部在 `E:\software\_brilliance_probe\tmp-amd-sweep\`（不提交 git）。
- 深读克隆 1 仓：`tmp-amd-sweep-clones\rdna3-fusions\`（README/PLAN/docs/INTEGRATION.md 全读）。
- 报告：本文件，UTF-8 无 BOM、LF。
