# HANDOVER — Radiance/Brilliance gfx1100 + Qwen4-35B-A3B

截至 2026-12-23 下午。git main `d6605e3`（已推 origin，含四引擎深挖报告）。docs-probe-results.md 到 §333。
本文是**入口**：现状、开放队列、怎么跑、坑在哪。唯一事实源仍是 `docs-probe-results.md`（§1–§322）
与 `AGENTS.md`（工作约定/铁律）。先读 AGENTS.md，再读本文件，再按需跳 §。
**四引擎深挖报告** = `docs/four-engine-deep-dive-20261223.md`（rdna3-fusions / Clifford qwen4-radeon-500 /
SmallTide / nefon PHOTON，逐文件读毕；克隆在 E:\software\{rdna3-fusions,qwen4-radeon-500-tok-sec,SmallTide,PHOTON}）。

---

## 1. 硬件与生产现状

- **卡**：RX 7900 XTX 24 GiB over **USB4**（实测有效带宽 3.86 GB/s，墙在 dock 的 ASM246x 桥）。
  Host RAM 28 GB（生产引擎 RSS ~26.9 GiB）。CPU 侧 2129 个 op 走 `libavx`（host 串行，吃电源计划）。
- **生产引擎**：端口 **8099**，`/health` = `{"qwen4-unc":"resident"}`。
  截至 2026-12-25 晚 = **2.12（337a2e4）+ kbench 417 门**，det-check `902A475F3E1A2C28`/8859；
  mx1h 实验臂已于 §328 定案默认 OFF（旧「正在跑 ON 臂」一句作废）。
  **prediction 已上生产**（main merge 9a03d41，12-25 18:50 起 PID 10476）——OpenAI `prediction` 字段喂
  suffix/ngram 草稿器：无 prediction 请求逐字节无损（det-check 双臂 782BD37FD282D7C7/3821 = §326 官方门禁，
  与 2.12 合并当日逐字同）；带 gold prediction 8K **+20.6%**（378→456），irrelevant 输出 = baseline（docs §361/§362）。
  yaml = `E:\software\radiance-qwen4\qwen4-unc.dflash2.yaml`（DFlash2 drafter、i8 KV、kv 全驻留）。
  **引擎被停的代价**：重编 `radiance.exe` 要先停它（exe 被锁）；§319 的 ladder 脚本就误杀过生产引擎且无重启步。
- **起服务两条安全路径**（铁律负一）：计划任务 `schtasks` 跑 `start-radiance-qwen4.bat`，或用户自己终端。
  会话里 `Start-Process` 与 harness 同 Job，harness 一重启整树静默死。
  **重启 bat**：`E:\software\radiance-qwen4\restart-radiance-qwen4.bat`（stop+start、detach、幂等）；桌面有快捷方式。
- **电源计划**（铁律零）：必须「高性能」（2.47× 摆动）。start/stop bat 自管；直接跑 radiance.exe 时手动 `powercfg /setactive SCHEME_MIN`。
- **铁律负二**：动 >1 GiB 容器前先 `Copy-Item` 真副本（硬链接不算）；`--in-place` 失败后别立刻截断。

## 2. 已验收数字（本机实测，别引规格书）

| 项 | 数 | 出处 |
|---|---|---|
| 400K chat decode | **MEDIAN 225.0 tok/s**（223.6–225.4），16.47 ms/step，3.71 tok/step，acc 42.5% | §260/exp29 |
| 最优语料 400K | 260.9 tok/s | §260/exp22 |
| 8K→400K ms/step | 15.08→16.43（+9%，断崖已消失） | §260 |
| 真冷 prefill | 5,005 tok/s（348,861 tok / 69.7 s） | §316 |
| 热 TTFT | ~0.42–0.54 s 与长度无关（prefix cache） | §316 |
| HBM 纯流式 / decode GEMM | 887 GB/s / 435 GB/s（合并后 827） | 基线 |
| 400K decode profile | moe_gemm_q 24.0% / gemm_nt_q 21.3% / hc_write_read 12.3% / gdn_conv_recur 7.1% / logits_gemm 5.4% / qsa_score 3.8%；**QSA 三件（work/block_key/tail_store）合计 2.8%** | §266/L17737 |
| 接受率 | DFlash2 depth 7 固定；**stop/lawless 旋钮全死**（tok/step 恒 6.56、acc 97.4%）；杠杆在 drafter/语料 | §311/§306 |
| 语料敏感性 | 换语料切片接受率摆 20 个百分点、tok/s 175–260；**400K 数字必须标注语料切片方式** | §264 |
| 编号类接受率天花板 | 同引擎 8K 编号任务 ~98%（对照我们散文 36–66%） | lcz tid 4097 |

## 3. 仓库、构建、验证

- 仓库 `E:\software\_brilliance_probe`，main `31f7248` 已推，origin = `github.com/zhuchiheng/Brilliance-gfx1100`。
- **仓库是 LF**。PS `WriteAllText` 易写 CRLF；改完查 `CRLF=0`。补丁用 `git diff --output`（PS 管道会 CRLF）。新增文档 UTF-8 无 BOM。
- 构建：改 `.hip` 只编 kernel =
  `cmd /c "call "<vcvars64>" >nul && E:\software\ninja-win\ninja.exe -j 4 -C E:\software\_brilliance_probe\build-win\hip radiance_home/kernels/libr3d.dll"`
  （vcvars = `C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat`）。
  编 `radiance.exe` 前先停引擎。
- **验证三步**：① `rad-kbench --op gemm_nt_q` → 417/417（2.12.18-r2 起；362 是旧行数），worst rel_l2 < 2e-2；
  ② 输出哈希 `E7E46DAD1DEA982B`（1516 字符，`det-check.ps1`）；③ 8K + 800 token + 唯一 nonce + 3–5 次取中位。
  **64K/150token 协议方差 ±30%，不可信。**
- 铁律二：实验用 git branch（`exp/<主题>-<日期>`），不 revert（两个 revert 陷阱：mtime 保留、ninja 不重编 hip）。
- 脚本库 `E:\software\radiance-qwen4\`：`exp29-prod400k.ps1`（400K 五发）、`stop_ab.py`（stop 旋钮）、
  `ttft_ladder.py`/`ttft_decomp.py`/`ttft_truecold2.py`（TTFT）、`sweep2.ps1`、`ple_check.py`、`rad-info`、`det-check.ps1`。
  python = `C:\Users\X\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe`。

## 4. docs 章节地图（查事用）

§1–45 基础探针与基线 · §46/§133 证伪 kv_resolve 全量扫描 · §202 prefill 6 GB/s 读放大 ·
§254–266 断崖根因与 KV 全驻留 · §277 仓库扫描 · §291/§318 anyorder case-4 · §305 四路扫描 ·
§306 接受率/草稿质量 audit · §310–312 a935 fork 与生产配置 · §313 adaptive 塌缩 · §315 lcz DFlash2 社区 ·
§316 TTFT 分解 · §319 8K–400K ladder · §320 QSA exact-score 线程核探针（分头平面+有序归约逐位等价，decode M=4 1.44×）·
§321 Strata/hipfire/vLLM/sglang 怎么做同一个 QSA 核 · §322 引擎调研第二轮（排序后的可搬杠杆）。
§323 队列逐条最小验证 · §324 QSAQUAD 出局 · §325 FWHT 采纳=convert-spec 决策 · §326 2.12 合入 ·
§327 mx1h land 落地 · §328 默认关 · §329 两天复扫（Strata-rdna3 唯一有货）· §330 virtual slot 不搬+permlanex16 探针 ·
§331-333 四引擎深挖（libr3dx 集成/LLP64 修复/repoint 终判）。
定位：`Select-String -Pattern '^## 3\d\d\.'`。

## 5. 开放队列（§323 逐条复核后的真实状态）

§322 列的六项里**四项已在 HEAD 落地或本就存在**（2026-12-23 逐条最小验证，证据见 §323）：

| # | 项 | 复核结论 |
|---|---|---|
| ① | IndexShare（draft step 共享 top-k） | **无对应物**：DFlash2 block drafter = 一个 query pass 覆盖整块（`engine_draft.cpp:183-184/:693`），draft head 自身无 QSA（`rad_block_dflash2.h` 只有 op_attn/op_qat），trunk+verify 行同一次 issue 打分（`rad_qsa.h:520-555`）。−1.9× 杠杆结构性已存在。 |
| ② | prologue fusion 12→4 | **已落地** = wpt（work+bkey+tail 三件→1），`r3d_rows.cpp:3189` 注册 + `RAD_QSA_WPT` 门（`rad_qsa.h:293-296`）；§317 同二进制真 A/B = **+0.5%（噪声）**。 |
| ③ | FWHT 低 bit | **已核验（§325）**：旋转形态族 `kSigned` B∈{2,3,4} + `kTable` B∈{3,4} 已覆盖 u2/u3（`v20_iqr.h:158-171`，`Form.rot` per-form）；生产 u4 = trellis 族 `kTrellisMad`（非旋转）。旋转 vs trellis @ u2/u3 = **质量对照（KLD）非能力缺口**；磁盘无 u2/u3 容器 ⇒ 采纳 = convert-spec 决策，**推迟到真要 u2/u3 容量档**。 |
| ④ | radix/invariant top-k | **已确定**：qsa_select tie 按 block 序发射（`avx_qsa.cpp:441-474`）+ 每 block 一个 order key（:14）+ -INFINITY 填充（:211-214）。 |
| ⑤ | A/B mx1h 分形 vs QSAQUAD | **已判决（§324）**：QSAQUAD（scalar reduce-SCATTER）decode M=4 比 mx1h 慢 4.3×、比 mx 慢 3.3×，**出局**（它的 +1.6–2.2% 是相对 Strata 自家 baseline，不是相对 WMMA）。mx1h+reduce = M≤4 赢家（1.30× vs mx，0/256 bitwise 等价），M=8/prefill 输 ⇒ land 规则 = M≤4&&n==128&&heads==4。**mx1h 尚未 land**（生产 mx = HEADS=4，无 head-split）；land 需 HEADS=1 写 plane + reduce kernel + plane scratch + 停引擎重编，边际 +0.8~1.1% 但 bitwise 安全。 |
| ⑥ | a935 bkey_tail 移植 | **已完成**（`7b2fafd`）+ 已测（§317 +0.5% 噪声）。 |

⇒ **kernel 家族没有大杠杆了。** ⑤ 已判决（§324）、③ 已核验并推迟（§325）。

**下午更新（12-23 15:40）**：
- **mx1h 已 land 且复测结案**：§327/§328 落地（默认关），干净态 400K A/B（同协议 exp29 tail-slice）
  OFF 16.28 ms/step vs ON 16.32 ms/step ⇒ **无差，维持默认 OFF**。旧账里「是否 land」闭环。
- **C8 --draft-depth-load：已判负闭环**（docs L19027：170.1/170.4/166.5 vs 172.6，压深度净亏）。
- **ngroup=1：已判死闭环**（L18620/§303：launch 164 µs > 单条 GEMM 128.6 µs，且 wkt 与生产不符）。
- **docs §302**：内容并入相邻节，不再单写（低价值）。
- **四引擎深挖判决**（详见报告）：rdna3-fusions = ①LLP64 已修+kbench 2292 全过、②裸 repro quirk 非内核、
  ③**repoint 终判收益=0**（19 行全对账不竞争）、剩 drop-in 端到端 A/B 与原子退休评估；
  Clifford = 356 t/s 是 **1-bit bag+缩水上下文**非同量化档，技术层（unpack 符号链/VGPR 驻留/退休）可搬=三审计进行中；
  SmallTide = RDNA3 编不过搬政策，**phase-aware 采样引擎原生已有**（`--thinking-temperature` config.cpp:1640 +
  sampler.cpp:966/1036，质量 A/B 成本在人）；PHOTON = **判负不追**（无 L0/L1 路由、作者自述投机禁用）。
- 新开放：**三审计回收**（SWAR unpack / VGPR·spill / 退休盘点，subagent 运行中）+ rdna3-fusions
  drop-in 端到端 A/B（先查 mhc_post_collapse_rmsnorm 是否在 qwen4exp 发射——repoint 判负后此实验降级为可选）。
- 仍悬（需用户授权/外部动作）：llama.cpp q4_0 issue + PR #35400 评论 · Strata-rdna3 两修推 origin。

## 6. llama.cpp 侧（PR #35514）

- **PR**：https://github.com/ggml-org/llama.cpp/pull/35514 「HIP: enable kv_rows flash attention on RDNA3 and RDNA4」，
  head `f561c916a`，open，与 17 个开放 CUDA/HIP PR merge-tree 零冲突。分支 `exp/kvrows-rdna3-20261221`。
- **q4_0 NaN 悬案 = PR 无责、上游本来就坏**：基线（HEAD~1）FLASH 全量 245 FAIL 全是指纹 `type_K=q4_0&type_V=q4_0`；
  PR 树 246 FAIL 同指纹（+2 是 PR 新用例同根因）。MUL_MAT q4_0 全量 3663 PASS ⇒ 坏在 FLASH 路径不在 q4_0 内核。
  失败 NaN 的 index 几乎全是 32 的倍数、无形状/长度相关 ⇒ 数值路径非寻址。静态分析到极限（dequantize_V_q4_0 @
  `fattn-common.cuh:354-396`、vec 侧 `fattn-vec-quant.cuh:545`）⇒ 下一步单函数探针。
- **AV 悬案（未定案）**：今天新构建的 exe+dll 跑 GELU 即 AV（-1073741819），伴随
  `ggml_backend_cuda_device_get_memory: cudaMemGetInfo failed (invalid argument), returning 0/0`；
  **老 kvrows exe 同窗正常**（Device memory 24560/24410 free）⇒ 绑定在新构建产物或引擎占满显存的交互。
  候选：先修 get_memory 返回 0 时的崩溃；或 `HIP_VISIBLE_DEVICES=1`（780M）跑 master exe；或停引擎再试。
- **构建配方（无 vcvars，ROCm clang）**：`-DCMAKE_C(XX)_COMPILER=<ROCm64>/bin/clang(.++)` +
  `-DCMAKE_LINKER=lld-link -DCMAKE_AR=llvm-ar` + rc.exe `10.0.26100` + `-DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON
  -DGGML_HIP_NO_VMM=ON "-DGPU_TARGETS=gfx1100;gfx1103"`；**构建前把 SDK bin 加 PATH（mt.exe）**，否则链接失败。
- 工作树：`llamacpp-main`(build-kvrows) · `llamacpp-baseline`(build-base2) · `llamacpp-master-wt`(build-master, HEAD 7a7142b20) ·
  `llamacpp-probes`(探针草稿 q40-nan/probe.c 是废稿需重写)。
- 待发：q4_0 独立上游 issue · PR #35400 归因评论（§318 已做部分）。

## 7. 模型选型（已答，关闭）

- **35B-A3B 已在 Qwen3.8-Flash-Next 的 98.6% 位置**（atlas capability 157.1 vs 159.3；AA 25 vs 28）。(35B,125B) 能力窗口
  **基本是空的**；唯一例外 Kimi Linear 48B-A3B（同 3B 激活、总参 +37%、48B@4bit=24 GiB 单卡装下、1M ctx、libr3d 已有
  MLA kernel `r3d_mla_project/attn_paged`、KDA 无 kernel），代价 = 13 个月代际 + KDA 移植 + **无 MTP 头**（无 spec 则 ~60 tok/s）。
- **FN 没有 MX2.8**（全站只有 davetha 35B 版）；FN 现成低 bit = alphamason IQ3（96.4 GiB，本机驻留差 6–15 GiB → 流式 25–50 tok/s）
  与 StillDeadcode IQR-V4 4bit（113.3 GiB，装不下）。**不加内存，现役 35B-IQ4R@225 无替代理由。**
- T14p 线：21RUA00JCD（2025，285H/RTX5050 8G/64G DDR5 双插槽/2TB Gen5/双雷电4）= hqbsh ¥23,250 / JD ¥25,699–26,299；
  1047946（285H **核显**/64G/1TB 2242 Gen4）= ¥21,199–23,499。**对 LLM 两者同 64G ⇒ 同容量账；RTX5050 对 decode 零贡献。**
  T14p 2026 Gen4 = LPCAMM2 内存 + 2242 硬盘；Gen3 双插槽可上 96GB。
- 联想百应 AI 主机 300（AI Max+ 395，128GB 统一内存）= 桌面迷你主机，GPT-OSS-120B 34.31 tok/s。
- 1.8T 参数 @ 48G 显存 + 2TB 内存：能跑但 ~4–6 tok/s（权重全在 RAM，PCIe/内存带宽限）。

## 8. 外部参照

- **lcz.me** 缓存 `E:\software\lcz-cache\topics\*.txt`（452+ 帖）。抓法 = HTML 页 `https://lcz.me/topic/{id}` + 正则切
  `<li component="post"`（正文 API `api/topic/{tid}` 返回 404）；索引 API `api/recent?start=N` 需代理。
- **HF 容器**：`davetha/Qwen4-35B-A3B-Uncensored-Radiance-IQ4R-V4`（sha256 4fd31bc8…，与生产容器逐字节一致）；
  alphamason FN IQ3；StillDeadcode FN IQR-V4；gated 仓 API 401 但 model card 页公开可 curl。
- **记忆索引**（agenthub-memory）：bca4c59c439f 早扫 · ea91db4d9d0d 移植决策 · d11116196332 晚扫 · 0e9e4eb8d8ea KFC ·
  766929568024 DS41 三层墙 · ed82be606e76 1214 部署方案 · de76838029b8 rad 容器生态 · 2cc503178ae8 u2/1bit benchmark ·
  20261222 三条（PR35514 全案 / retune_check 修复 / TTFT 分解）。

## 9. 坑清单（踩过的）

- pwsh 一律绝对路径；单引号串含 `'s` 会断；docs 追加 = write 临时 md + `[IO.File]::AppendAllText`(UTF8 no BOM)。
- 补丁必须 `git diff --output`（PS 管道 CRLF）；`Set-Content` 无 -NoNewline 会吞下一行。
- 外网：`web_fetch` 对二进制/部分 URL 代理签名坏 → 本机 `curl.exe --ssl-no-revoke -sL` 直连；
  **GitHub 必须挂代理** `http://127.0.0.1:7890` + UA（GitHub skill：System32 curl 唯一活、Git 自带 curl 报 43、
  无 --ssl-no-revoke 卡 75s CRYPT_E_REVOCATION_OFFLINE、api.github.com 缺 UA 回 403）。
- 京东/联想页：`item.jd.com/*.html` 桌面空壳、`item.m.jd.com` 模板、`lenovo.com.cn/product/*.html` 价格块是模板残留
  ⇒ SKU↔配置只能官方页+校采镜像+ZOL/逛丢交叉核对。
- GPU kernel 里 `printf` 在 400K prefill 死锁 ⇒ 写全局计数器再 host 读。
- `RAD_KV_PROBE` 现 ON（与在役一致）；`rad-info --planes` 可定位容器内权重字节做字节级取证。
- 引擎启动日志自带 `note cpu-governor: ... fix: powercfg /setactive SCHEME_MIN`。

## 10. 接手第一小时

1. 读 `AGENTS.md` + 本文件 + 你要动的那个 §。
2. `Get-Process radiance` + `curl http://127.0.0.1:8099/health` 确认生产在跑；`powercfg /getactivescheme` 确认高性能。
3. `git log --oneline -3` + `git status` 确认 main 干净。
4. 从 §5 队列挑一项，走铁律一：**profile → 定位 op → probe → 定位阶段 → 才动手改**。
