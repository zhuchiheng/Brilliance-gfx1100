# Dual RX 7900 XTX on Windows with Strata — fixes, configs and launchers

Running **two AMD RX 7900 XTX cards as one inference engine on Windows** with the
[Strata](https://github.com/Niko1221/Strata) RDNA3 fork
([nicejunjie/Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3), base commit `bd34f079`).

中文说明见文末。

## The core bug

On Windows, the fork's tensor-parallel path uploads GGUF weight column slices with
`hipMemcpy2D`. When the source is a **read-only Windows file mapping**
(`MapViewOfFile`, `FILE_MAP_READ`) — which is how the GGUF weights are mapped — the
call **returns success but silently uploads wrong data** (in our test slice,
8,323,025 of 8,355,840 bytes differ, on both cards, on Gen3 and Gen4 links alike).
The model loads "fine" and then produces garbage. A standalone ctypes repro that
bypasses the engine's C++ entirely is in [`repro/hip_copy_diagnostic.py`](repro/hip_copy_diagnostic.py);
measured results in [`repro/hip-copy-gen4-diagnostic.json`](repro/hip-copy-gen4-diagnostic.json).

**Fix:** at load time, gather each column slice into one contiguous CPU buffer and
upload it with a single 1-D `hipMemcpy` (`STRATA_TP_UPLOAD_PACKED=1`). After the fix,
all 240 checked slices (144 row + 96 column) read back byte-identical.

## What is in this repo

| Path | Contents |
|---|---|
| `patches/base-tree-vs-bd34f079.patch` | Working-tree delta of the build tree vs the fork base commit: `STRATA_NO_HSA=1` on Windows, a `pid_t` portability fix, an opt-in SDMA PCI allowlist (`STRATA_HSA_COPY_PCI`), an opt-in megakernel dynamic-scheduling flag |
| `patches/fix-windows-tp-upload.patch` | The packed-upload fix for TP column slices (the core fix above) |
| `patches/service-during-launch.patch` | `STRATA_TP_SERVICE_DURING_LAUNCH=1`: the main thread services CPU expert requests while TP launch submission is in flight, instead of misreading "not yet queued" as "done" |
| `patches/main-keep-cache.patch` | DP options `STRATA_DP_MAIN_ONLY` / `STRATA_DP_MAIN_KEEP_CACHE` / `STRATA_DP_FINAL_PUBLISH`: main card runs long-input prefill while the idle card keeps its expert cache |
| `patches/shared-kv.patch` | DP foreign sessions borrow the owner session's pinned host KV instead of allocating a duplicate — skips 12 runtime allocations of 1,107,297,280 bytes each, **12.375 GiB** of pinned memory in total |
| `patches/check-all-uploads.patch` | Diagnostic variant that byte-checks every upload (row + column slices); not for production runs |
| `build/` | `make_*.py` generators that produce the candidate sources from the tree originals, and `build_*.py` scripts that compile only the changed objects with the original Ninja flags and link them ahead of the stock library |
| `repro/hip_copy_diagnostic.py` | Standalone ctypes repro of the `hipMemcpy2D` / read-only-mapping corruption |
| `launchers/` | The final dual-card MTP + Vision launcher BATs (256K and 1M context), the launcher generator `make_dual_vision_launchers.py`, a launch checker, and the two exact service configs they run |
| `docs/` | Full engineering reports (Chinese): mechanism isolation for the TP upload bug, the Gen4 dual-card validation and tuning log, the M.2 Gen4 single-card follow-up, and a consolidated troubleshooting guide |

## Test rig

- i9-13900KF, 128 GB DDR4, ASUS PRIME Z690-P D4, Windows 11
- GPU 1 (main slot): RX 7900 XTX, PCIe Gen4 x16 — pinned H2D ≈ 26.7 GB/s
- GPU 0 (external dock, M.2_2 → OCuLink): RX 7900 XTX, PCIe Gen4 x4 — pinned H2D ≈ 7.0 GB/s
- Model: Qwen3.8-Flash-Next UD-IQ4_XS, MTP drafting (spec 4, min-p 0.70), full routing
- Benchmark protocol unless stated otherwise: exact 65,536-token input / 256 output,
  no prompt or conversation cache, temperature 0, seed 42, thinking off,
  correctness = all embedded passphrases retrieved + exact input/output counts

## Verified results (medians of 3 runs, protocol above)

| Configuration | Prefill tok/s | Decode tok/s |
|---|---:|---:|
| Dual card, original DP prefill + TP decode, 2 stager threads/GPU | **3589.2** | **100.0** |
| Dual card, main-card long-input prefill + TP decode | 2990.2 | 96.0 |
| Same engine, main-slot single card (matched settings) | 3281.2 | 53.9 |
| Same engine, dock single card on the old Gen3 link | 1437.8 | 31.0 |

Dual-card prefill on this branch is a capacity feature, not a speedup over the
main-slot card alone; the dual-card win is decode throughput and context capacity.

Final delivered configs (`launchers/`):

- **256K**: `engine-service` build, expert arena pin 32 GiB, VRAM reserve 2560 MiB.
  Vision on; a 261,888-token input retrieved all passphrases.
- **1M**: `engine-shared-kv` build, pin 16 GiB, VRAM reserve 2048 MiB, expert lend 97,
  auto chunk back to 32,768. Cold 64K ≈ 3146–3192 prefill, 128K input verified
  (3449.6 prefill / 85.2 decode on the live config). A separate long real-world
  session cold-read 728,780 tokens in one pass and grew to ~762K tokens of context
  with ~99.9% cache reuse per follow-up turn.

## Update (2026-12-08): Qwen4-35B-A3B on the same rig

After the TP fix above was confirmed upstream, we continued on this same rig
with **Qwen4-35B-A3B** and reached a stable dual-card configuration. The full
report was filed upstream as
[Niko1221/Strata#8742](https://github.com/Niko1221/Strata/issues/8742).

### Bring-up first: the three small surgeries (+ one hidden pit) that made Qwen4 run at all

Before any tuning, the stock engine would not run this model correctly.
Strata already contained geometry matching Qwen4 almost item for item; what
blocked it was three small mismatches in how the GGUF is interpreted, plus
one RDNA3-specific trap. These are the fixes described in our video report of
the first test. They were applied in the `q4_lite` build / pack generation
used on this rig (`q4_lite` + `attn_qkv_gate` virtual-split +
`nextn_predict_layers` patches); they are documented here, they are not
shipped as patch files in this repo, whose patch set covers the earlier
Qwen3.8 dual-card work above.

1. **Separate the hidden MTP layer.** The GGUF reports 41 layers, but layer
   41 is not a main transformer layer — it is the NextN/MTP draft layer.
   Counting it as a main layer breaks the geometry. Fix: deduct it
   (`nextn_predict_layers = 1`), run the main model as 40 layers, and handle
   MTP through its own runtime path.
2. **Split the fused tensors, losslessly.** Four groups of fused tensors in
   the model file do not match the shapes the engine expects. Fix: split
   them apart virtually at load/pack time (the `attn_qkv_gate` virtual split
   is one of them) — a pure re-layout, no values changed, no precision lost.
3. **Keep the big PLE table in host memory, not VRAM.** The ~10 GiB PLE
   (n-gram embedding) table is looked up one row per token; putting it in
   VRAM would evict the things that must stay resident. Fix: `--ple-io ram`
   (host RAM / mmap). That is what leaves room on the two cards for 512K
   INT8 KV with **100% of experts resident** — the precondition for both
   high prefill and high decode on this model.

**The hidden pit:** one RDNA3 kernel (`fused_gr`, the RDNA3 BF16
hyper-connection kernel at LR=256) makes MTP output NaN. With it on,
speculative acceptance is **0%**; with `STRATA_GR_RDNA=0` it recovers to a
measured **61.3-74.1%**. (A later build repaired this kernel; the first-test
configuration below ran with it off.)

First-test result with only these fixes in place (512K, INT8 KV, 100%
experts resident, MTP on — a separate, earlier calibre from A/B below):
**prefill 5,120 tok/s at 26K, 5,930 at 53K, 6,348 cold-read at 100K;
decode median 105.4 tok/s, peak 119.0**, needle retrieval passed at both
tested depths, arithmetic 5/5, with 6.83 + 2.90 GiB of VRAM still free.
Everything in calibres A/B below is tuning stacked on top of this working
base.

**Final method: layer split + MTP (not tensor parallel).** The production
configuration does **not** use TP. It uses **layer split** (split 15 or 16 of
40 layers) with the model's native **MTP** draft head, INT8 KV, vision
enabled, 1M context cap. The TP path itself was verified clean after the
packed-upload fix (see fork #6), but for this model the layer-split path
measured better on this asymmetric x16 + x4 topology, so that is what the
final configuration uses.

Driver-level GPU setting for all Qwen4 runs below: core clock locked at
2800 MHz (absolute, Adrenalin) and power limit +10%. The two cards are **not**
P2P peers (host-staged exchange).

**Measured results — two calibres, kept separate. Do not merge them.**

| Calibre | Configuration | Decode tok/s | Prefill tok/s |
|---|---|---:|---:|
| A — daily serve, real session | UD-IQ4_XS, layer split 15, RPW2, vision on, 1M context; one real working session at ~637K tokens of context, 10 requests, ~50% cache reuse | **152.0** (running average) | **4,282** (running average; cold reads 4,332 / 4,276 / 4,288) |
| B — same-session test bench | UD-Q4_K_M, commit-async multi-GPU + route-prior (G2) + layer split 16 | **128.85** | **4,396** at 26K / **5,057** at 53K / **5,380** at 112K input |

**Negative result: DFlash2 drafting.** We generalised the built-in DFlash2
drafter to the Qwen4 geometry in an isolated build and ran same-session A/B
tests against MTP on the IQ4_XS target. DFlash2 lost on decode in every arm:
**-7.5% to -11% vs MTP**, both with the original Q4_0 draft pack and with a
Q8_0 pack repacked from the RadixArk BF16 checkpoint, so the loss is not
explained by draft-pack quantisation alone. DFlash2 did measure **+10-22% on
long-context prefill** in the same tests. On this rig/target, MTP remains the
right default for decode.

Limitations for this section: single rig, Windows/WDDM only; results do not
transfer directly to symmetric x8/x8 or Linux setups. Calibres A and B are
different quantisations and different measurement types.

### Update (2026-12-13): 2026-12-07 MTP draft weights

The next gain did not come from another engine rewrite. On the same Windows
dual-RX 7900 XTX rig and the same local `strata.exe.r13rpw2` engine, we replaced
only the roughly 2 GB Qwen4 MTP draft weights with the 2026-12-07 revision
(`mtp_rt_20261207`), then retuned the speculation depth. The synthetic bench,
the real agent session and the Q4_K_M follow-up are different calibres and are
kept separate below.

**UD-IQ4_XS synthetic bench.** Layer split 15, 1M configured context, INT8 KV,
262,144 KV tokens resident, PLE in host RAM, vision off for the bench. Using
total generated tokens divided by total decode time, the new MTP at
`--spec 4 --spec-min-p 0.50` moved CODE5 from **197.7 to 235.6 tok/s (+19.1%)**
and the three prose prompts from **170.6 to 186.2 tok/s (+9.2%)**. In the
separate depth sweep (independent restarts, decode timing off),
`--spec 6 --spec-min-p 0.45` reached **250.4 tok/s aggregate on CODE5**, versus
236.3 for spec 4 in that sweep (**+6.0%**, all five code prompts faster), with a
**285.8 tok/s single-prompt peak** and the arithmetic gate still **5/5**. Prose
was effectively tied across spec 4/5/6 at about 182.2-182.3 tok/s, so spec 6 is
a code/agent-work choice, not a universal prose win.

**Real production session.** The IQ4_XS serve was then started with vision on,
1M configured context, YaRN x4, layer split 15 and
`--spec 6 --spec-min-p 0.45`. The engine log for the first 20 real requests
shows **13,023 generated tokens at 305.9 tok/s aggregate decode**. The fastest
long output generated **1,729 tokens at 345.9 tok/s** from a 19,072-token
prompt. Extending the same log window to 29 requests gives 22,509 generated
tokens at 310.5 tok/s and 86.3% draft acceptance. This was a high-cache-reuse
agent session (largest prompt 35,944 tokens), not a cold synthetic bench and
not evidence for very-long-context decode.

**UD-Q4_K_M does not get the same depth.** In a separate follow-up (layer split
20, 512K configured context, vision off, decode timing on), the new MTP at
spec 4 / min-p 0.50 moved CODE5 aggregate decode from **189.6 to 219.9 tok/s
(+16.0%)** and prose from 159.1 to 168.1 tok/s (+5.6%). Forcing spec 6 /
min-p 0.45 added only 0.9% on code, lost 3.9% on prose and failed the arithmetic
gate at **4/5**, so Q4_K_M stays at **spec 4 / min-p 0.50** on this rig.

Current settings from this round:

- UD-IQ4_XS, 1M + vision: 2026-12-07 MTP, `--spec 6 --spec-min-p 0.45`
- UD-Q4_K_M: 2026-12-07 MTP, `--spec 4 --spec-min-p 0.50`

Boundaries: one rig only; the bench scripts did not record GPU clocks,
temperature or power; IQ4_XS spec 6 still needs a fresh very-long-context and
image-understanding validation, and Q4_K_M was not revalidated for vision,
prefill, needle retrieval or 1M in this round.

## Known limitations — read before citing

- **One intermittent cold-start wrong answer is on record and its root cause is
  NOT located.** The same stage-2 config later passed 3 + 3 repeated cold starts.
  The launchers are therefore labelled **Test**; this is not claimed to be a
  fully stable production build.
- **A full 1,048,576-token single input has never been run.** "1M" is the configured
  context cap; the longest verified single input is 261,888 tokens (256K config)
  and 131,072 tokens (1M config), plus the ~729K cold read in a real session.
- DFlash2 drafting is single-card-only in this fork build; the dual-card configs
  use MTP.
- Card numbering (`gpu=[1,0]`) follows this machine's PCI topology
  (main slot = 0000:03:00.0, dock = 0000:07:00.0). Re-check on any other machine;
  the fork's HIP index order is not the physical slot order.

## Build / apply sketch

1. Clone the fork at `bd34f079`; apply `patches/base-tree-vs-bd34f079.patch`; build
   with the fork's `tools\hip\build_windows.bat`.
2. Generate and build the candidate objects with the scripts in `build/`
   (packed TP upload, main-keep/service, shared KV), following `docs/`.
3. Generate the launchers with `launchers/make_dual_vision_launchers.py`, adjusting
   the paths at the top of the script to your machine, or write your own service
   config using the two JSONs as the reference parameter set.

## Reports filed upstream

- Full report to the fork: nicejunjie/Strata-rdna3#6
- Engine-level report to upstream: Niko1221/Strata#5480
- Qwen4-35B-A3B final results on this rig: Niko1221/Strata#8742

## Credits and license

- Upstream engine: [Niko1221/Strata](https://github.com/Niko1221/Strata); RDNA3 fork:
  [nicejunjie/Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3). This repo is
  an unofficial community fix/config pack, not affiliated with either author.
- The fixes were developed in a live debugging session (ChatGPT/Codex) on the repo
  owner's hardware, and were benchmarked and verified on that machine.
- Upstream license is MIT; the material in this repo is shared under MIT as well.

---

## 中文说明

在 Windows 上用 Strata 的 RDNA3 分支（nicejunjie/Strata-rdna3，基线提交 `bd34f079`）
把两张 RX 7900 XTX 跑成一个推理引擎的全部修复、配置与启动文件。

核心问题是 Windows HIP 的 `hipMemcpy2D`：以只读文件映射（GGUF 权重的映射方式）
为源做二维上传时，接口返回成功但数据静默传错，双卡、Gen3/Gen4 链路均复现，
模型加载后输出乱码。修复是加载期把列切片在 CPU 侧整理成连续缓冲、一次一维
上传（`STRATA_TP_UPLOAD_PACKED=1`），修复后 240 份切片回读逐字节一致。
另含三项修复：TP 提交期间主线程服务 CPU 专家请求、DP 长输入的主卡保留缓存
调度、DP foreign session 共享 owner 的固定页 KV（省 12.375 GiB 钉住内存）。

实测（精确 64K 输入 / 256 输出、无缓存、三跑中位数）：双卡 prefill 3589.2 /
decode 100.0 tok/s。交付两份带视觉的启动配置：256K（pin32）与 1M
（共享 KV 引擎、pin16 / reserve2048 / lend97，128K 输入已验）。

**Qwen4-35B-A3B 更新（2026-12-08）**：同一台机器、TP 修复确认后继续测
Qwen4-35B-A3B，定版走**层切（split 15/16）＋原生 MTP**，不用 TP（TP 本身
已验干净，但在此 x16＋x4 非对称拓扑上层切实测更好）；INT8 KV、视觉开、
1M 上下文上限，驱动层双卡锁频 2800 MHz＋功率 +10%。先说跑通的前提——视频里讲的三处小手术＋一个暗坑（首测时做的，
在 q4_lite 构建/打包侧，不在本仓 patch 文件里）：①41 层里藏的第 41 层
其实是 MTP 草稿层，先扣掉（`nextn_predict_layers=1`），主模型按 40 层跑；
②四组融合张量与引擎预期形状对不上，加载时虚拟拆开（`attn_qkv_gate`
虚拟切分是其一），只改布局、零损；③约 10G 的 PLE 大表放主机内存
（`--ple-io ram`）、不进显存，才腾得出地方让 512K INT8 KV＋专家 100%
常驻——这是高 prefill 与高 decode 的共同前提。暗坑：RDNA3 的 `fused_gr`
核在 LR=256 下让 MTP 吐 NaN，关掉（`STRATA_GR_RDNA=0`）后投机接受率
从 0 涨到实测 61.3–74.1%。只做完这几处时首测即达：prefill 26K 5,120 /
53K 5,930 / 100K 冷读 6,348，decode 中位 105.4、峰值 119.0（此为首测
口径，与下面两组分开）。其后再叠层切＋MTP 定版调优，才有下面的数。
两组口径分开、不许合并：
①日常 serve 实测（UD-IQ4_XS、split 15＋RPW2、约 637K 上下文真实会话、
10 请求、约 50% 缓存复用）decode 运行均值 **152.0**、prefill 运行均值
**4,282** tok/s；②同会话测试口径（UD-Q4_K_M、C＋G2＋split 16）decode
**128.85**、prefill 26K **4,396** / 53K **5,057** / 112K **5,380** tok/s。
DFlash2 草稿在 IQ4_XS 上同会话 A/B 判负：decode 输 MTP **7.5–11%**
（长上下文 prefill 反赢 10–22%），定版仍用 MTP。完整报告见上游
Niko1221/Strata#8742。

必须标明的边界：曾出现一次冷启动偶发错答、**根因未定位**（同配置此后 3+3 次
冷启动全过），故启动文件标为 Test；完整 1M 单次输入未验证，「1M」是配置上限，
最长已验单次输入为 261,888 token（256K 配置）与 131,072 token（1M 配置）。
细节见 `docs/` 四份报告。
**Qwen4 新版 MTP 更新（2026-12-13）**：同一台双 7900 XTX、同一本地引擎，
只把约 2G 的 MTP 草稿权重换成 12 月 7 日新版（`mtp_rt_20261207`）并重调草稿深度。
UD-IQ4_XS 合成 bench（split 15、无视觉）按总 token÷总 decode 时间算：新版 MTP
spec 4 的 CODE5 从 197.7 升到 **235.6 tok/s（+19.1%）**；独立扫频中
`--spec 6 --spec-min-p 0.45` 的 CODE5 合计 **250.4 tok/s**、单题峰值 **285.8**、
数学门禁 5/5，散文与 spec 4/5 基本打平。切回 1M＋视觉生产 serve 后，原始引擎日志
记录前 20 个真实请求共生成 13,023 token、decode 合计 **305.9 tok/s**；单轮连续输出
1,729 token 达 **345.9 tok/s**。这是高缓存复用的真实 agent 会话（最大 prompt 35,944），
不是冷读 bench 或超长上下文定版。UD-Q4_K_M 另测（split 20、512K、无视觉）：
spec 4 的 CODE5 从 189.6 升到 **219.9 tok/s（+16.0%）**；强开 spec 6 只再快 0.9%、
散文反而 -3.9% 且数学门禁 4/5，因此 Q4_K_M 守 `--spec 4 --spec-min-p 0.50`。
