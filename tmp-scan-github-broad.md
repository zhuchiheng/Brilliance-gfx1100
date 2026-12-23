# GitHub Broad Scan: RX 7900 XTX + Qwen4/Strata/Brilliance (2026-12-23)

**Task**: Broader scan than the previous AMD×Qwen4 sweep — not limited to AMD/Qwen4 keywords. Find repos matching: same card (RX 7900 XTX / gfx1100 / RDNA3) + same model (Qwen4-35B-A3B or Qwen3.8-Flash-Next) OR same engine (Brilliance/Radiance/Strata) + recent activity (pushed after 2026-12-15).

**Method**: GitHub Search API (10 query groups, ≤10 results each) via `curl.exe --ssl-no-revoke`. For each new repo (not in previous sweep): read README head, judge "same card? same model? recently active? what new mechanism?".

**Already covered**: tmp-amd-qwen4-sweep-20261223.md (~90 repos, ~35 same-card-same-model). Most valuable: nerdrx/rdna3-fusions, kiiiyooo666/Qwen4-7900XTX-Strata-Patch, wiersbitzki Loom.

---

## New Findings (not in previous sweep)

### N1. tooreanjoel/rdna3-moe-tuning ★3 · pushed 2026-12-22

**URL**: https://github.com/tooreanjoel/rdna3-moe-tuning
**Model**: Qwen4-35B-A3B UD-Q4_K_M (23.7 GB) on 1×RX 7900 XTX
**Engine**: Strata-rdna3 (nicejunjie/Strata-rdna3, q4_lite build, main 2026-12-21)
**Key results**:
- Writing: 229/214 tok/s EN, 263/287 tok/s code (4K/32K, greedy)
- Temp1: 220/217 EN, 268/237 code
- Tool-call: 249 tok/s (259 with thinking on)
- Prompt: 5,760/6,400 tok/s (4K/32K)
- HumanEval: 472 greedy / 453 temp1
- 256K ctx: 185/218 tok/s
- 294W capped

**Mechanisms (LOG.md)**:
- **Baseline**: llama.cpp v1.1.1 74/69 EN 74/69 code, prefill 2,492
- **Batched router**: verify window one router GEMV + one top-k for 256×8 (was per-token) → 174/172 EN 191/180 code
- **LFUSE**: shared-expert gate in window router GEMV (STRATA_LFUSE=1, +2.3-4.6%, 2 kernels/layer fewer)
- **Fused per-head RMSNorm+RoPE**: STRATA_NORM_ROPE=1, full-attention layer 34→28 kernels
- **Fused top-k + resident plan**: STRATA_ROUTE_PLAN=1, +0.4-1.3%
- **--ple-io ram**: +0.6-1.5% decode, -3.2-3.6% prompts, 11.5 GB RAM
- **--spec 3 --spec-min-p 0.4**: +1.7% mean
- **Rejected**: Flash-Next kernel pair switches (noise), --mtp-q4 all (±0), CUMX (+0.4%), STRATA_RDNA_KQ_ALL=1 (-2.7%), expert kernel layouts (default mode 0 fastest), fused expert gate/up + SwiGLU (fewer longer blocks cost what launch saved), concurrent chats (plateau ~245 total)

**Roofline**: 4-token window 2.44 tokens accepted → 4.4 GB/round → 4.55 ms floor at 960 GB/s → ~536 tok/s ceiling at 100% bandwidth; practical target 330-380. Round takes 11.7 ms (verify 10.2 + draft 1.5). ~4.6 ms kernel work (75-80% bandwidth), ~3.5 ms per-node floor (1,169 kernels/window × 3.0 µs/node), 1.5 ms drafting.

**Next step = fewer kernels per layer**: each kernel removed = ~0.12 ms/round (~1%).

**Verdict**: **值** — same card, same model, rich mechanism log. The kernel-count reduction strategy (fusing expert chain router→top-k→plan→gate/up→SwiGLU→down→combine) is directly relevant to our 400K decode bottleneck (2,129 libavx ops). The roofline analysis (536 tok/s ceiling, 330-380 practical) gives a target to chase. The "next step = fewer kernels" is exactly what our libr3d kernel work does.

---

### N2. ddk103/strata-ddkRDNA3 ★11 · pushed 2026-12-10

**URL**: https://github.com/ddk103/strata-ddkRDNA3
**Model**: Qwen3.8-Flash-Next UD-IQ4_XS (4.23 BPW, 87.24 GB / 4 shards) on 1×RX 7900 XTX
**Engine**: Strata 0.1.49.1 gfx1100 fork (14 files +663/−29 lines)
**Key results (300K prompt)**:
- Prefill 2,113→2,583 tok/s (+22.2%)
- GPU timeline 143.5s→116.7s (−18.7%)
- gemm gate/up 26.4s→20.6s (−22%)
- dequant 13.1s→5.4s (−59%)
- qsa select 15.9s→9.4s (−41%)
- Short decode 88-92 unchanged
- 300K decode 57.3→75 tok/s (+31%)

**Three changes**:
1. CMakeLists.txt pointer-table MMQ for HIP (STRATA_MMQ_TAB, inert alone)
2. moe_mmq.cu drop `__HIPCC__` gate
3. qsa_select.cu STRATA_SELECT_FORCE11=1 (+5.7% prefill, forces gfx1100 WMMA arm instead of gfx12)

**Additional switches**: STRATA_ORCA_Q4KS_MMQ=ON → +12.9% prefill. STRATA_PF_FUSED=1 → gemm gate/up 24.4s→20.6s, prefill 2,448→2,583.

**Roofline**: MoE GEMM shapes M≈500 reach 5-16% of int8 peak (27.5 TOPS vs ~246 peak); bounded by VRAM (28.8 GB PLE table, 24 GB card).

**KERNEL-OPT-PLAN.md**: decode is PCIe/bandwidth bottleneck (185 MB/token miss × 14% × 1.32 GB = 185 MB / 25 GB/s PCIe = 7.4 ms/token → 135 t/s ceiling); config layer exhausted (~25 combos, best +2.7%); STRATA_ADAPT_OVERLAP=1 is -20% (negative). Three workflows: ① reduce bytes/token (IQ4_XS→IQ3_XXS +25-40%) ② improve hit rate (86%→90%+, better admission) ③ kernel overlap (needs prediction, simple overlap fails).

**Verdict**: **值** — same card, different model (Flash-Next), but the kernel mechanisms (pointer-table MMQ, STRATA_SELECT_FORCE11, STRATA_PF_FUSED) are directly transferable. The roofline analysis (135 t/s ceiling from PCIe bandwidth) and the "config layer exhausted" finding are useful negative results. The three-workflow framing (reduce bytes / improve hit rate / kernel overlap) is a clean decomposition.

---

### N3. bigbrid/strata-dual-rx7900xtx-windows ★3 · pushed 2026-12-13

**URL**: https://github.com/bigbrid/strata-dual-rx7900xtx-windows
**Model**: Qwen4-35B-A3B UD-IQ4_XS / UD-Q4_K_M on 2×RX 7900 XTX (asymmetric x16 + x4)
**Engine**: Strata rdna3 fork (nicejunjie/Strata-rdna3, base bd34f079)
**Core bug fix**: `hipMemcpy2D` with read-only Windows file mapping (MapViewOfFile FILE_MAP_READ) silently uploads wrong data → fix `STRATA_TP_UPLOAD_PACKED=1` (gather column slices into contiguous CPU buffer, single 1-D hipMemcpy; 240 slices byte-identical).

**Key results**:
- First-test prefill 5,120/5,930/6,348 tok/s at 26K/53K/100K, decode median 105.4 peak 119.0
- Daily serve (UD-IQ4_XS, split 15+RPW2, ~637K ctx real session): decode 152.0, prefill 4,282
- Test bench (UD-Q4_K_M, commit-async+G2+split 16): decode 128.85, prefill 4,396/5,057/5,380 at 26K/53K/112K
- **DFlash2 loses to MTP on decode** (-7.5 to -11%) but wins on long-context prefill (+10-22%)
- MTP new weights (mtp_rt_20261207): IQ4_XS CODE5 197.7→235.6 (+19.1%), spec 6 250.4 CODE5, single-prompt peak 285.8; real session 305.9 tok/s aggregate, 345.9 single-round
- Q4_K_M CODE5 189.6→219.9 (+16.0%)

**Mechanisms**:
- `STRATA_TP_SERVICE_DURING_LAUNCH=1`: main thread services CPU expert requests while TP launch submission is in flight
- `STRATA_DP_MAIN_ONLY/KEEP_CACHE/FINAL_PUBLISH`: main card runs long-input prefill while idle card keeps expert cache
- Shared-KV patch: 12.375 GiB pinned memory saved
- Hidden pit: `fused_gr` kernel (LR=256) makes MTP output NaN → `STRATA_GR_RDNA=0` recovers 61.3-74.1% acceptance
- **Final method: layer split + MTP (not tensor parallel)** — layer split measured better on asymmetric x16+x4 topology

**Verdict**: **值** — same card (dual), same model (Qwen4), recent. The `hipMemcpy2D` bug fix is a Windows-specific trap we should know about. The DFlash2 vs MTP comparison (DFlash2 loses on decode but wins on prefill) is a useful data point. The layer-split + MTP configuration and the mtp_rt_20261207 weights are directly relevant. The 305.9 tok/s aggregate decode on a real session is the highest number we've seen on this card for Qwen4.

---

### N4. leisenx111/Strata-rdna3 ★0 · pushed 2026-11-16 (STALE)

**URL**: https://github.com/leisenx111/Strata-rdna3
**Model**: Qwen3.8-Flash-Next (IQ3_S, UD-IQ4_XS, UD-Q4_K_XL) on 1-2×RX 7900 XTX
**Engine**: Strata rdna3 fork rebased onto upstream v0.2.13
**Key results**:
- IQ3_S 2GPU: prefill 6,760/6,778/6,405 (32K/128K/256K), decode EN 129.8/141.1/127.4, code 169.9/162.7/161.8
- IQ3_S 1GPU: prefill 3,541/3,553/3,311, decode EN 114.1/112.9/111.8, code 139.3/142.7/138.1
- UD-IQ4_XS 2GPU: prefill 7,060/7,082/6,586, decode EN 127.8/126.8/129.9, code 167.1/159.1/158.4
- Code decodes 15-37% faster than EN (MTP acceptance 79% vs 61%)

**Verdict**: **不值** — stale (pushed 2026-11-16, >1 month old). Model is Flash-Next, not Qwen4. No new mechanisms beyond what's already in the sweep. The tensor-parallel vs layer-split comparison is useful context but not new.

---

### N5. Cheshire-Nya/Radiance-rdna3 ★0 · pushed 2026-12-15

**URL**: https://github.com/Cheshire-Nya/Radiance-rdna3
**Model**: Radiance 2.9.0 with RDNA3 i8a8 v_dot4 MoE optimizations
**Engine**: Radiance (StillDeadcode) fork
**Content**: RDNA3 (gfx1100 / dual RX 7900 XTX) i8a8 v_dot4 MoE optimizations, 512K resident i8 KV drafter fix, SO_REUSEADDR fix. README = upstream Radiance README (hardware support list), no RDNA3-specific documented content beyond the description.

**Verdict**: **不值** — ★0, README is upstream boilerplate. The description mentions "i8a8 v_dot4 MoE optimizations" but no measured numbers or mechanism details. Likely a thin fork with no unique content.

---

### N6. Pablo-Aguiar/rocm_exl3 ★0 · pushed 2026-12-21

**URL**: https://github.com/Pablo-Aguiar/rocm_exl3
**Model**: ExLlamaV3 v1.7.5 native ROCm (84 architectures, 191 unmodified C++/HIP TUs)
**Engine**: ExLlamaV3 (turboderp) ROCm port
**Card**: RX 7900 XT (gfx1100)
**Content**: Packaging + server (OpenAI-compatible + llama.cpp WebUI), MTP/DFlash/ngram spec, parsed reasoning + tool calls. Zero C++/HIP diffs from upstream v1.7.5. Only 9 Python files differ (platform-neutral hardening).

**Verdict**: **不值** — no RDNA3 kernel work, just packaging. ExLlamaV3 is a different engine family (EXL3 trellis quantization). No Qwen4-specific content. Useful only as a reference for ExLlamaV3 on ROCm.

---

### N7. a935027590/radiance-wsl-rdna3 ★4 · pushed 2026-12-16

**URL**: https://github.com/a935027590/radiance-wsl-rdna3
**Model**: Radiance + IQ3R-V4 (DFlash2) / IQ8R-V4 + CPU-tail on RX 7900 XT 20GB
**Engine**: Radiance (StillDeadcode) on WSL2
**Card**: RX 7900 XT 20GB (not XTX)
**Key results (llama-benchy 0.4.0, single concurrency)**:
- Radiance + IQ3R-V4 (DFlash2): TTFT 0.14s, decode 256 160.8 t/s, prefill 30k 5,088 / 500k 3,642, decode 30k 142.5 / 500k 105.7
- Strata (UD-IQ4_XS): TTFT 0.96s, decode 256 101.8 t/s, prefill 30k 1,333 / 500k 1,237, decode 30k 106.8 / 500k 72.5
- Radiance prefill ~2.9-3.8× faster; decode 33-58% faster (DFlash2 drafter)

**Status**: "This repository is unlikely to receive further updates. Native Windows deployment is now implemented through Brilliance; PR #32 submitted."

**Verdict**: **不值** — superseded by Brilliance PR #32. Different card (7900 XT 20GB, not XTX). The Radiance vs Strata comparison is useful context but the repo is explicitly marked as no-longer-updated. The sweep already covers a935027590/windows-gfx1100 (the Brilliance fork).

---

### N8. Maggus407/Crimson ★56 · pushed 2026-12-22

**URL**: https://github.com/Maggus407/Crimson
**Model**: Qwen4-35B-A3B UD-IQ4_XS on 1×RX 7900 XTX 24GB
**Engine**: Crimson (Rust + Vulkan, Linux)
**Key results**:
- 128K window: Reasoning 301.4 tok/s, Code guide 323.5 tok/s
- 256K window: Code guide 319.0 tok/s, Source code (249,978 input) 258.0 tok/s
- 512K: Coding median 186.3 tok/s, Prose 166.3
- 1M: Coding 164.5, Prose 149.8
- Paired tests: 29.3% faster decode at 500K, 27.7% at 1M (expert placement in VRAM after prefill)
- Compact prefill: --compact-prefill up to 16,384 tokens in first expert batch, 126.7 MiB less device+BAR memory
- Retrieval experimental (3/5 current records)

**Verdict**: **已覆盖** — the sweep line 6 lists "Crimson" as already翻过, and line 114 describes "Crimson 线补丁集" under A23 FeliksMaks/Qwen4-Vulkan-AMD. The Maggus407/Crimson repo is the same Rust+Vulkan engine. The sweep already covers its patch set (Carnelian q4_lite + DFlash2 Q8 HIP + Strata/Niko1221 808,819 lines; 7900 XT code 354.74 tok/s; qwen4-vk Rust+Vulkan 159.4→216-228). No new content.

---

## Negative Table (判负表)

| Repo | ★ | Pushed | Why not |
|---|---|---|---|
| leisenx111/Strata-rdna3 | 0 | 2026-11-16 | Stale (>1 month); Flash-Next not Qwen4; no new mechanisms |
| Cheshire-Nya/Radiance-rdna3 | 0 | 2026-12-15 | ★0; README = upstream boilerplate; no measured numbers |
| Pablo-Aguiar/rocm_exl3 | 0 | 2026-12-21 | No RDNA3 kernel work; ExLlamaV3 packaging only; no Qwen4 content |
| a935027590/radiance-wsl-rdna3 | 4 | 2026-12-16 | Superseded by Brilliance PR #32; 7900 XT not XTX; explicitly no-longer-updated |
| Maggus407/Crimson | 56 | 2026-12-22 | Already covered in sweep (Crimson line 6 + A23 line 114) |

---

## Already Covered (in previous sweep)

| Repo | ★ | Pushed | Sweep location |
|---|---|---|---|
| twystycz/llama.cpp-beta-wave32 | 1 | 2026-12-22 | A7 (line 50-52): wave32 fork, prefill +94%/+246%, MTP spec +29% |
| abddba1313-art/qwen4-7900xt-strata-tuning | 1 | 2026-12-22 | A8 (line 54): Strata 0.1.73, 4,733 tok/s @ 47K prefill, 178.9 tok/s decode |
| faf-net/strata-xtx | 2 | 2026-12-22 | A27 (line 125-126): 28-switch table, prefill 1.2-1.8× |
| bigbrid2023/rx7900xtx-qwen4-strata-tuning | 0 | 2026-12-20 | A19 (line 98): Strata tuning |
| a935027590/windows-gfx1100 | — | — | Line 13: opt-in Windows gfx1100 support for upstream Brilliance |

---

## Single-Point Recommendation (如果只追一个)

**追 tooreanjoel/rdna3-moe-tuning.**

Reasons:
1. **Same card, same model, recent** — Qwen4-35B-A3B UD-Q4_K_M on 1×RX 7900 XTX, pushed 2026-12-22.
2. **Rich mechanism log** — every tuning step documented with old/new values, rejected alternatives, and roofline analysis. The LOG.md is a complete tuning record, not just a README.
3. **Kernel-count reduction strategy** — directly relevant to our 400K decode bottleneck (2,129 libavx ops, 16.3-16.9 ms/step). The "next step = fewer kernels per layer" framing (each kernel removed = ~0.12 ms/round ~1%) is exactly what our libr3d kernel work does.
4. **Roofline target** — 536 tok/s ceiling at 100% bandwidth, 330-380 practical. Our current 225-260 tok/s is within the practical target, but the kernel-count reduction could push us toward the ceiling.
5. **Negative results preserved** — the rejected switches (Flash-Next kernel pairs, --mtp-q4 all, CUMX, STRATA_RDNA_KQ_ALL=1, expert kernel layouts, fused expert gate/up + SwiGLU, concurrent chats) save us from re-exploring dead ends.

**Actionable next step**: Read tooreanjoel's LOG.md "what is left in a 6-row round" breakdown (hyper-connection reads 1.71 ms, gate/up 1.52, Q5_K qkv/z 1.28, down 1.06, small GEMVs 0.96, head 0.79, drafter GEMMs 0.83, router 0.49) and cross-reference with our 400K profile (moe_gemm_q 24.0%, gemm_nt_q 21.3%, hc_write_read 12.3%, gdn_conv_recur 7.1%, logits_gemm 5.4%, qsa_score 3.8%). The kernel fusion opportunities (router→top-k→plan→gate/up→SwiGLU→down→combine) are the same fusions our libr3d does — but tooreanjoel's log tells us which ones actually paid off on this card.