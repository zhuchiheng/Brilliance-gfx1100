# Roofline models in the local AMD/NVIDIA engines (static read, 2026-12-25)

All findings below are **static reads of files on disk** unless marked "measured in-repo"
(a number the repo itself recorded). No engine was run for this report.
Target comparison card: RX 7900 XTX (gfx1100, 24 GB, nominal 960 GB/s HBM2D).

---

## 1. Nibbler — `E:\software\Nibbler` (NVIDIA RTX Spark N1X / GB10, sm_121a, CUDA)

The clearest, most explicit roofline model of the four. Bytes → time is a first-class
design artifact.

**(a) Explicit roofline model — YES.**

The formula, verbatim from `Nibbler\docs\design\00-architecture.md:55-66`:

```
T_round(W) = (B_dense + B_experts(W) + B_draft + B_state) / 280 GB/s  +  t_fixed
B_dense      = all non-expert weights incl. the head, read once for all W rows     (4.63 GB as shipped)
B_experts(W) = 40 layers x E_union(W) x 1.769 MB                                  (E_union(1) = 8)
E_union(W)  <= 256 x (1 - (1 - 8/256)^W)    (independent routing; real routing overlaps more)
B_draft      = drafter own weights + head pass for 7 rows                         (1.56 GB as shipped)
B_state      = GDN state read twice, written once: 3 x 65.9 MB                    (0.20 GB)
t_fixed      = host round trip + tail effects, target < 0.1 ms                    (L:graph: 7.7-9 us median)
tok/s        = AL_eff / T_round
```

Preceded by the framing sentence (`00-architecture.md:40-41`): *"Decode on this GPU is a
memory-read problem. Every design choice below is judged by bytes read per emitted token,
then by the time that is not weight bytes."*

The prose version is in `Nibbler\README.md:379-414` ("Bytes decide the speed"): 4.84 GiB per
token at ~280 GB/s ⇒ ~18 ms per pass, "the tensor cores sit mostly idle while the bytes
arrive" (`README.md:384-385`). Design rule stated at `README.md:412-414`.

**(b) Hardware parameters.**

- `272 GB/s` = the machine's measured read rate of `cudaMalloc` memory inside the GPU's
  share, best of 10, median 263 (`Nibbler\AGENTS.md:100-101`, "Measured facts").
  Source of the number: `build\main\bin\probe.exe 2048`.
- Companion rates from the same probe: pinned+mapped Windows RAM 242 GB/s, managed memory
  95 GB/s, pageable not readable at all (`AGENTS.md:100-101`).
- Kernel launch 18 us; inside a CUDA graph 0.44-0.75 us; launch+wait 17 us (`AGENTS.md:102`).
- The *model* uses **280 GB/s** as the divisor (`00-architecture.md:58`), not 272 — i.e. the
  design target is the measured best-of rate, while the byte tables are costed at 272.
  `Nibbler\docs\spec\11-basalt-decode.md:786` says the target table's bytes come from [M4]
  at "272 GB/s" and the sharing factors 0.9/0.8 are *assumptions*, confidence marked
  `low`, "a model, not a measurement".
- A **second, higher** ceiling exists and is documented: 279-283 GB/s raw `cudaMalloc`,
  and 286-297 GB/s for kernels inside one graph with PDL (`00-architecture.md:45-46`).
  `Nibbler\lab\stream\README.md:277-280` derives a hardware peak: 9,400 MHz LPDDR5X on a
  256-bit bus ⇒ **300.8 GB/s peak**, against which the measured 272 GB/s is **90%**.
  Note `Nibbler\lab\memory\README.md:46`: `cudaDevAttrGlobalMemoryBusWidth` reports **0**,
  so *CUDA gives no bandwidth ceiling* — the 256-bit width is inferred from memory clock.
- `Nibbler\docs\spec\15-platform.md:131` states the same: 300.8 GB/s theoretical, "the
  measured 272 GB/s would be 90% of it".

**(c) Predicted vs measured — YES, and the gap is analysed.**

- Predicted 1-row round from bytes: `11-basalt-decode.md:712-723` table — fixed part of a
  window 2,305 MB = 8.5 ms; a 1-row round 3,707 MB = 13.6 ms; an 8-row round 7,671 MB =
  28.2 ms.
- Measured: "about 24.4 ms measured at 2.9 rows against about 17.5 ms of bytes. **About
  7 ms are not weight bytes**" (`11-basalt-decode.md:729-730`).
- `Nibbler\docs\spec\11-basalt-decode.md:53` (Basalt's own numbers): 2.87 GB of weights at
  272 GB/s = 10.6 ms, round fit ≈22 ms ⇒ "13.6 ms are weight bytes at the peak rate and
  about 8 ms are not explained by bytes."
- `Nibbler\docs\research\decode-techniques.md:86`: "At 272-290 GB/s that is 16.6-17.7 ms.
  **The measured round is 19.9-20.2 ms, so about 2.3-3.4 ms (11-17%) is not weight bytes.**"
- Per-kernel efficiency is tabulated against the bound: MoE routed experts at 87-94% of
  their byte bound, routed kernels 254-265 GB/s; 8-bit dense ~4.8 ms of bytes; head 268 GB/s
  up to 8 rows, 245 at 32 (`Nibbler\docs\research\decode-kernel-techniques.md:18-23`);
  `Nibbler\docs\research\decode-round-profile.md:113-116` gives a per-family "floor at 250
  GB/s" and "above floor ms" column; `:186` concludes "Products that stream weights are at
  230-272 GB/s: nothing left there for fusions."
- Forward-looking targets at 100% of 272 GB/s: `11-basalt-decode.md:786-793` table (e.g.
  new code 4.6 rows / 3.6 kept: measured 27 ms / 133 tok/s → 18.4 ms / 195 tok/s with no
  time outside bytes → 15.4 ms / 234 tok/s with 4-bit dense).

**(d) Decode classification.** Explicitly **bandwidth-bound** (memory-read problem), with a
named residual: the 11-17% of a round that is *not* bytes is launch/tail/latency, and
`decode-kernel-techniques.md:33` rules out the obvious candidate — by Little's law 272 GB/s
× ~1 us latency ≈ 270 KB in flight, ~5.7 KB per SM, and the steady-state loops hold 20-40 KB
per SM, "so the steady state of the decode loops is fine. What is lost is outside the steady
state." Compute is explicitly *not* the limit: `README.md:384` "the tensor cores sit mostly
idle"; `Nibbler\docs\spec\10-gpu-instructions.md:64` "the memory stream, not the tensor
cores, should set the pace: 272 GB/s feed 11 million mma per SM per second".

**(e) `tools\weights_budget.py` — the bytes-per-token measurement.**

`Nibbler\tools\weights_budget.py` (62 lines) reads **only the safetensors headers** (no
weight data): `struct.unpack('<Q', f.read(8))` for the header length, JSON parse, then
`b = t['data_offsets'][1] - t['data_offsets'][0]` per tensor (`:16-22`). Tensor names are
normalised into patterns (`re.sub(r'\.\d+\.', '.N.', name)`, `:23-24`) and grouped.

The **per-token read rule** is `per_token(pat, b)` at `:28-36`:

```python
if 'visual' in pat or 'vision' in pat or pat.startswith('mtp') or '.mtp.' in pat: return 0   # not on the text decode path
if 'embed_tokens' in pat or 'ngram_embedding' in pat: return 0                              # a few rows per token
if '.mlp.experts.' in pat: return b * top_k / n_exp                                          # 8 of 256 experts per layer
return b
```

i.e. `read_bytes_per_token = Σ_group (bytes_group × top_k/n_exp)` for routed experts,
full bytes for everything else, zero for vision/MTP/embedding. Output (`:48`):
`all tensors: X GiB; one decoded token reads Y GiB of weights`. Then a category breakdown
(`:50-62`) buckets by pattern.

Result recorded in `AGENTS.md:96-99`: **4.84 GiB per decoded token** — linear attention
1.88, output head 0.95, hyper-connections/router/other 0.72, full attention 0.53, routed
experts (the only 4-bit part) 0.53, shared expert 0.24.

So the chain is: **bytes/token (weights_budget.py, 4.84 GiB) ÷ GB/s (probe, 272-280) =
seconds/token ⇒ tok/s**, with `AL_eff` (acceptance length, 4.664 greedy / 4.354 sampled /
3.91 coding, `00-architecture.md:53`) as the numerator when drafting is on
(`tok/s = AL_eff / T_round`, `00-architecture.md:65`).

Prefill in the same culture: `Nibbler\docs\spec\12-basalt-prefill-cache.md:43` — "Every
prompt chunk of more than about 128 tokens uses all experts and so reads 20 GB of weights
once, 74 ms at 272 GB/s whatever the engine". So prefill is also treated as a *byte*
problem, not a FLOPs problem.

---

## 2. RustingStrata — `E:\software\RustingStrata` (Rust; CUDA + Vulkan + HIP + CPU backends)

**What it is:** not a fork of AMD-Engine and not a port of C++ Strata — it is a Rust
reimplementation of the *Strata* engine family (remote `mine/origin/niko`, v1.6.0 = upstream
1.6.0 + 4 local commits, `RustingStrata\README.txt`, `DIRECTORY.md:10,37`). It runs
qwen4-35b-a3b (Q4_XS, ctx 409600, kv q4, mtp 2) on :8091 and Inkling-2-Mini on Vulkan over
the RX 7900 XTX (`README.txt` "7900 XTX 实测"). It has CUDA/Vulkan/HIP backends and CPU
expert pools, so it is the closest of the four to a cross-backend roofline harness.

**(a) Explicit roofline model — YES, and it is the only one with the formula *in code*.**

`RustingStrata\src\tests\kernels.rs:230-284` — a device-free unit test that pins the
roofline so "the denominator the GPU harness prints cannot drift from the table the adoption
decision uses" (`:266-267`):

```rust
/// Peak HBM2 read bandwidth of the V100-SXM2-32GB: 2 x 877 MHz x 4096 bit / 8 = 898.0 GB/s.
/// M2-T5 targets 85 % of it (763 GB/s) on the shapes large enough to stream (issue #30).
const HBM_PEAK_GBS: f64 = 898.0;                                     // :230-232

const DECODE_BUDGET: [Budget; 6] = [                                 // :243-250
    Budget { category: "attention / SSM 2-D",       mb: 713.3, routed: false },
    Budget { category: "routed experts, top-8",     mb: 329.0, routed: true  },
    Budget { category: "output.weight (lm head)",   mb: 286.1, routed: false },
    Budget { category: "SSM / delta 2-D",           mb: 226.1, routed: false },
    Budget { category: "shared expert (*_shexp)",   mb:  92.9, routed: false },
    Budget { category: "router (gate_inp)",         mb:  83.9, routed: false },
];
fn budget_gb(routed: bool) -> f64 { ... sum / 1000.0 }               // :253-255
assert!((HBM_PEAK_GBS / total - 518.7).abs() < 0.5, "roofline {} tok/s");   // :278
assert!((0.85 * HBM_PEAK_GBS / total - 440.9).abs() < 0.5);                 // :279
let eff = total * 119.1;  assert!((eff - 206.2).abs() < 0.5);              // :281-282
```

The roofline formula is therefore `tok/s = HBM_PEAK_GBS / bytes_per_token`, with an explicit
85%-of-peak engineering target. Assumptions are stated at `:234-235`: 100% expert hit rate,
no cross-token L2 reuse, `token_embd.weight` excluded (only one ~1.2 KB row is read).

**(b) Hardware parameters.** `HBM_PEAK_GBS = 898.0` is **computed**, not magic:
`2 × 877 MHz × 4096 bit / 8` (`kernels.rs:230`, `docs\V100-results.md:709`) — clock × bus
width / 8, the standard derivation. Same constant repeated as a harness default in
`RustingStrata\src\tools\ncu_summary.py:78` (`--peak`, default 898.0, help text "roofline
GB/s") and its print at `:105,125` (`analytic roofline at {peak} GB/s: {peak/BUDGET_GB} tok/s`).
The per-shape harness prints GB/s and "% roof" against it (`kernels.rs:302-303,315`).
On the HIP side, `src\tools\hip\README.md:18` records *instruction-rate* probes instead of
bandwidth (RX 9070 XT gfx1201: f16 57 TMAC/s, int8 137 TMAC/s) with the comment "the
instruction rate and not memory bandwidth".

**(c) Predicted vs measured — YES, end to end.**

`RustingStrata\src\docs\V100-results.md:713-736`:

| category | MB/token | share | family |
| --- | ---: | ---: | --- |
| attention / SSM 2-D | 713.3 | 41.2% | dense GEMV |
| routed experts, top-8 | 329.0 | 19.0% | `moe_gemv_*` |
| `output.weight` (lm head) | 286.1 | 16.5% | dense GEMV |
| SSM / delta 2-D | 226.1 | 13.1% | dense GEMV |
| shared expert (`*_shexp`) | 92.9 | 5.4% | dense GEMV |
| router (`gate_inp`) | 83.9 | 4.8% | dense GEMV |
| **total** | **1731.3** | 100% | dense 81.0%, routed 19.0% |

"Roofline: 1.7313 GB x 898.0 GB/s -> **518.7 tok/s at 100%**, 440.9 at 85%. Measured
baseline 119.9 tok/s = **207.6 GB/s = 23.1%** end-to-end; the adopted build 123.7 tok/s =
**214.2 GB/s = 23.9%**" (`:728-730`). Per-tensor rows follow with `GB/s`, `% of 898` and an
`at 100 %` column defined as `bytes / 898 GB/s`, so `measured - at 100 %` is the launch/ramp
overhead of that shape (`:732-748`; best streamed shape `attn_gate` 5.77 MB at 61.4%, 551
GB/s, `:816`).

A second, subtler roofline: the *expert-traffic* roofline is measured at runtime and logged.
`src\main.rs:2493` — "R3: the attained expert-read bandwidth (bytes per token x tokens per
second), against the ~900 GB/s". Log lines (`V100-results.md:860-866,872-875`):
`expert traffic: 313.8 MB/token -> 42.7 GB/s at 129.7 tok/s`, i.e. 4.1-4.8% of the 898 GB/s
roofline ⇒ "**decode is not expert-bandwidth bound**, which is what R3 assumes" (`:874-875`).
This is a roofline used to *disprove* a bottleneck hypothesis, not to predict speed.

**(d) Decode classification.** **Bandwidth-bound in principle, but measured to be neither
bandwidth- nor compute-bound** — the docs call the gap launch/ramp and occupancy:
"`gemm_*` is register-bound at one block/SM, `attn_prefill_256` is shared-memory-bound at
one block" (`V100-results.md:623-624`); "85% of the roofline requires a GEMV ... 50%
occupancy (56-96 registers/thread pin the SM to ...)" (`:1636-1638`). The RX-7900-XTX-side
notes in `TODO.md` agree: `:587` "单行 moe_gemv 带宽: 已经 51-58% 峰值 (459-521 GB/s)" and
`:588` "「129 GB/s / HBM 14%」是整 token 平均, 不是 kernel 带宽" — a warning that the
whole-token average and the kernel bandwidth are different denominators. `TODO.md:976`
gives a theoretical ceiling for the Inkling model: "理论天花板（非 MoE 趋零）= 1.72 GB /
460 GB/s = 3.7 ms ≈ 270 tps". `TODO.md:1244`: "三者都落在 800-900 GB/s（7900 XTX 的 HBM
有效带宽）附近，也就是真实内容下 prefill 已经贴着带宽上限跑" — prefill on this card is
already at the HBM effective-bandwidth ceiling. `TODO.md:2966-2973` is a nice epistemic
note: a computed "263× roofline" ratio is declared *not applicable* ("roofline 模型不描述
这个内核") because the kernel's real limit is 4-pass radix synchronisation, not memory.

**Fork check:** `E:\software\Strata-rdna3` (202 entries, remote
`zhuchiheng/Strata-rdna3`) contains **no** `roofline`/`arithmetic intensity` match under
`docs\` — the C++ Strata fork adds no roofline material. `cennac-Strata-rdna3` and
`lixius-Strata-rdna3` are **empty directories** (0 entries) — no content to compare.

---

## 3. Strata (C++) — `E:\software\Strata` (Niko1221/Strata, 0.2.28 / engine 0.1.74)

**(a) Explicit roofline model — NO global one; ONE dedicated study.**

There is no `tok/s = BW / bytes` formula in the engine, no `HBM_PEAK` constant, and no
"roofline" section in `docs\DETAILS.md` (the measured-numbers doc). Grepping
`roofline|arithmetic intensity|bandwidth-bound|memory-bound` across the repo gives 61 hits,
almost all of them *per-kernel* prose ("memory-bound GEMV", "compute-bound, not
bandwidth-bound") plus one self-contained benchmark folder.

The one real roofline artefact is
`Strata\docs\bench-results\2026-10-09-community-p4-prefill-roofline\` (Tesla P4,
issue #1670):
- `P4_PREFILL_ROOFLINE.txt:28-34` — measured resource roofs, decimal GB/s, median of three:
  `vram_read 147.402334`, `h2d 11.886827`, `d2h 12.385216`, `host_read 75.118952`.
  Hardware spec quoted separately: "NVIDIA specifies up to 5.5 FP32 TFLOP/s and 22 INT8
  TOP/s, with 192 GB/s nominal memory bandwidth. The actual read test achieved 147.4 GB/s."
- `:41` — the arithmetic-intensity side: "48 layers x top-10 x three 2560-by-640 products
  x 2 = 4.718592 billion equivalent operations/token", explicitly *partial* (omits dense,
  attention, recurrence, quantisation), so "this is a partial-work transfer roofline, not a
  hardware-counter FLOP utilization measurement".
- `:37-40` — the honest prediction section: at 11.887 GB/s the 8K fixed-512 expert payload
  has a **22.108 s copy-service floor** vs ~103.8 s observed; sensitivity scenarios
  1.066x / 1.477x / 2.460x for removing copy waits / wait+dequant / all routed-expert
  phases (2.460x "leaves ~42.2 seconds, or roughly 194 prompt tok/s"). Explicitly labelled
  "sensitivity scenarios ... not universal bounds".
- `analyze_roofline.py:56,80,116,119` parses the counters and writes
  `roofline-summary.json` + the figure; the SVG's own caption
  (`p4-prefill-roofline.svg:3031`) says "Not a full-model FLOP or measured VRAM-traffic
  roofline".

**(b) Hardware parameters.** No hardcoded peak-BW constant. Instead:
- A **per-card measured bandwidth probe** at runtime (the P4 study's `roofs.jsonl`), and a
  **per-card hipBLASLt tuning table** — `tools\hip\gfx1100-hipblaslt-{100100,100200,100202,100401,100500}.txt`
  (`docs\AMD_HIP.md:662-665`), selected by card family × hipBLASLt version, with runtime
  guards on arch/version/shape and a fallback (`AMD_HIP_PERFORMANCE.md:25-28`). This is
  empirical tuning *in place of* an analytical model.
- PCIe/link rate is **probed**, and the share is *derived* from it:
  `docs\DETAILS.md:1220` — "the default share's chunk limit and expert width follow the
  card's PCIe link (the start-up probe) ... the share pays up to a length T* that grows
  with F", where F = bytes of missing experts / the link. Measured T* pairs: 4.2K tokens at
  53.6 GB/s, 8.8K at 28.3, 14.0K at 14.1, 19.7K-25K at 3.6 GB/s. Limit rule: "3.4 x F
  tokens (F in ms)". `DETAILS.md:1222` gives the CPU-pool refinement `L / (L + k R)` with
  `k = 1.85` at a pool rate of 30 GB/s of expert bytes, falling linearly to 0.8 at 12 GB/s
  ("a weak pool is compute-bound").
- CPU-side rates are measured too: `engine\src\kernels\cpu\iq_avx512.cpp:49` "the rows are
  read at ~30 GB/s by 6 cores, near what DDR5 with 4 KB pages gives: the pool is
  memory-bound"; `docs\bench-results\2026-10-03-ashley-2080ti\README.md:11` "~51 GB/s
  theoretical" for DDR4-3200 dual channel.

**(c) Predicted vs measured.** Mostly measured-only, with two exceptions:
- The P4 roofline above (floor vs observed, sensitivity multipliers).
- `docs\DETAILS.md:1666` — an estimate: "Not measured. Estimated from the runs above (same
  CPU, 64 GB RAM): the GPU part scaled by memory bandwidth, the CPU part by how ..." (a
  scaling rule, not a formula).
- `docs\hy4-flash\README_MAC-Metal.md:119` is the closest to a roofline sentence in the docs:
  "The decode ceiling is structural: every token reads about 11.7 GB of weights, 86% of it
  dense ... At a measured 252 GB/s that caps plain decoding near 21.6 tok/s — MTP raises the
  ceiling by amortising the dense read across several verified rows." (Metal/Apple path.)
- `docs\A770_SPEED_SPEC.md:326` — "**Conclusion after exhausting every lever:** ~12.0-12.6
  tok/s is the ceiling for" (an empirical ceiling, no formula).

**(d) Decode classification.** **Neither purely bandwidth- nor compute-bound — Strata's
headline claim is that decode is *launch*-bound.** `engine\include\strata\core\session.hpp:132`
(and the HIP duplicate `engine\sycl\include\strata\core\session.hpp:135`): *"WHY THIS IS
WORTH DOING, MEASURED: **the engine is launch-bound, not bandwidth-bound.** Every kernel in
`gdn_layer` measured ~0.028 ms - including `gdn_gate`, which processes FORTY-EIGHT elements,
and a kernel cannot execute for 28 us."* `gdn_layer` makes ~19 launches, a block ~45;
replaying the 43-node block graph measured **1.585 ms against 2.393 ms** for the same work
as direct launches — "a 1.51x that is pure launch overhead".
Kernel-level labels are mixed and per-kernel: "gate/up compute-bound, not bandwidth-bound"
(`engine\src\kernels\cuda\iq_kernels.cu:6065`), "memory-bound GEMV" (`uc_probe.hpp:5`),
"decode is host/memory-bound and prompt processing is compute-bound"
(`docs\bench-results\2026-10-03-community-v100\README.md:176`).
Nibbler read Strata and recorded the conclusion in its own spec
(`Nibbler\docs\spec\13-other-engines.md:75`): "Strata's decode reaches 35 to 40% of the
memory-bandwidth bound of its window ... its small matrices reach 21 to 25% of theirs, and
on the GB10 it names about 930 kernel launches per token as the limit."

**RX 7900 XTX / gfx1100 specifics** (`docs\AMD_HIP_PERFORMANCE.md`, `docs\AMD_HIP.md`):
prefill 240.0 → 447.5 t/s (4,210 tokens first use), 484.8 → 873.7 (8,830), 457.2 → 901.1
(warmed), 478.9 → 966.5; output 55.5-59.2 t/s; RX 7900 XTX 24 GiB, Ryzen 9 7950X3D, 64 GiB
RAM, ROCm 7.1, **272 W GPU cap** (`AMD_HIP_PERFORMANCE.md:76-86`). No bytes-per-token
budget, no predicted tok/s — the doc's discipline is "Make no claim without a measurement"
(`Strata\AGENTS.md`).

---

## 4. llama.cpp — `E:\software\llamacpp-main`

**(a) Explicit roofline model — NO.** Grep for `roofline|arithmetic intensity|theoretical`
across the whole repo returns 5 hits, none of them a model:
`ggml\src\ggml-backend-meta.cpp:436` (unbounded split-state cache),
`vendor\nlohmann\json.hpp:6613`, `ggml\src\ggml-cuda\fattn.cu:1161` ("AMD WMMA is faster
than the tile kernel if the wide tiles with high arithmetic intensity can be utilized"),
`src\llama-sampler.cpp:3401`, and one stale cross-reference
`ggml\src\ggml-opencl\kernels\gemv_noshuffle_q6_k_f32_tiled.cl:16` ("see opencl_q6k_gemv_o4_shipped
/ x2-90 roofline notes"). No `GB/s` appears in any `.md`.

**(b) What it reports instead — measured t/s, and measured GB/s only in test harnesses.**
- `tools\llama-bench\README.md:94,111-202` — the standard output is `t/s` (average tokens
  per second) with standard deviation over `-r` repetitions. No bandwidth column.
- `common\common.h:267,608` and `common\arg.cpp:1833-1844` — `timing_per_token`,
  `show_timings`; `llama_print_timings` prints `prompt eval time = ... ms / N tokens
  (x ms per token, y tokens per second)` (`examples\simple\README.md:17-19`).
- GB/s *is* computed, but in tests, not in the benchmark path:
  `tests\test-backend-ops\common.cpp:538,552-563,577,608,874` carries a `bandwidth_gb_s`
  field per op and prints `%7.2f GB/s` next to `kB/run`;
  `tests\test-backend-allreduce.cpp:667` prints `GB/s alg` and `GB/s bus`;
  `tests\test-quantize-perf.cpp:106-107` prints float32 and quantized throughput in GB/s.
- Kernel comments carry per-device measured GB/s as tuning lore rather than a model, e.g.
  `ggml\src\ggml-opencl\ops\mul_mat_adreno.cpp:5358-5359` ("Qwen3-4B: K/V 1024 rows ~36 GB/s,
  2560 rows ~72 GB/s, 9728 rows ~88 GB/s"), `:8075` ("5.60 -> 3.88 ms per call (68 -> 97 GB/s)
  ... Default on for the 850 only"), `:6962` ("the kernel measures 48 GB/s where the ...").
- `ggml\src\ggml-openvino\ggml-openvino-extra.cpp:1178` — "Decode of a large model is
  bandwidth-bound, so both cost throughput" (a one-line claim, no formula).

**(c) Predicted vs measured — one predictive tool, and it is about the *cache*, not the roofline.**
`docs\moe-cache.md:63`: `scripts\moe-cache-tune.py` "starts the server 6 times, at two cache
sizes × shares 0, 0.5 and 0.95 ... **From these runs it fits the upload and CPU speeds of the
machine, then replays the routing of all the runs through a copy of the cache logic for other
sizes and shares. It prints the measured speeds, the predicted t/s and the recommended
arguments: the lowest share within 5% of the fastest.**" That is a *fitted empirical model*
of upload/CPU speeds → predicted t/s, i.e. roofline-adjacent but bandwidth-of-the-link
rather than bandwidth-of-HBM. `--moe-cache-fit` (`:38-51`) picks arguments from free memory
and CPUs by rule, not by formula.

**(d) Decode classification.** Implied, never formalised: bandwidth-bound for large models
(`ggml-openvino-extra.cpp:1178`), and the Adreno/OpenCL comments treat small-K GEMV as
bandwidth-bound grids (`mul_mat_adreno.cpp:7541` "than 8 waves per unit is bandwidth-bound,
so its time grows with its waves"). No launch-bound or latency-bound claim is made.

**Net:** llama.cpp is the *reference measurement*, not the reference model. It supplies the
t/s numbers every other engine compares against (e.g. Nibbler's `AGENTS.md`: llama.cpp
b13358 new code 57-58 tok/s vs Nibbler 224-257 on the same machine), and it is where the
"bytes decide the speed" culture is *absent* — its discipline is "report as measured".

---

## Comparison table (feeds the parent's table)

| | Nibbler | RustingStrata | Strata (C++) | llama.cpp |
|---|---|---|---|---|
| Explicit roofline formula | **YES**, `T_round = Σbytes / 280 GB/s + t_fixed`, `tok/s = AL_eff/T_round` (`docs\design\00-architecture.md:58-65`) | **YES**, in code: `tok/s = HBM_PEAK_GBS / bytes_per_token` + 85% target (`src\tests\kernels.rs:230-284`) | **NO** global one; one P4 prefill transfer roofline (`docs\bench-results\2026-10-09-community-p4-prefill-roofline\`) | **NO** |
| Bytes-per-token model | `tools\weights_budget.py:28-36` → 4.84 GiB/token (`AGENTS.md:96-99`) | `DECODE_BUDGET[6]` = 1731.3 MB/token, 81% dense / 19% routed (`kernels.rs:243-250`) | per-kernel prose only; P4 study counts 4.718592 GFLOP-equivalent/token (`P4_PREFILL_ROOFLINE.txt:41`) | none (t/s only) |
| Peak bandwidth source | probe: 272 GB/s (median 263); model uses 280; hardware peak derived 300.8 GB/s (`lab\stream\README.md:277`) | computed `2 × 877 MHz × 4096 bit / 8 = 898.0 GB/s` (`kernels.rs:230`) | no constant; per-card probe + hipBLASLt tuning tables; PCIe probed at startup | none |
| Predicted vs measured | **YES**: 17.5 ms of bytes vs 24.4 ms measured; 11-17% "not weight bytes" | **YES**: 518.7 tok/s @100% vs 119.9 measured = **23.1% of roofline**; per-tensor `% of 898` | partial: P4 copy floor 22.1 s vs 103.8 s observed; sensitivity 1.066x/1.477x/2.460x | fitted upload/CPU speeds → predicted t/s (`moe-cache-tune.py`) |
| Decode bound | **bandwidth-bound** (+ named 11-17% launch/tail residual) | bandwidth-bound in theory; measured **register/launch/occupancy-bound** (23.9% of roofline) | **launch-bound, not bandwidth-bound** (`session.hpp:132`, 1.51x from graph replay) | bandwidth-bound (implied) |
| Prefill bound | byte problem: 20 GB of weights per >128-token chunk = 74 ms at 272 GB/s (`spec\12-basalt-prefill-cache.md:43`) | at the HBM ceiling on 7900 XTX: "800-900 GB/s ... prefill 已经贴着带宽上限跑" (`TODO.md:1244`) | compute/transfer mixed; P4 study: dequant 27-38% of timeline | compute-bound (implied) |
| Cross-engine note | read Strata: "35-40% of the memory-bandwidth bound", ~930 launches/token (`spec\13-other-engines.md:75`) | — | Nibbler read it back | Nibbler's baseline (57-58 tok/s) |

### Caveats
- All of the above is **static file reading**; nothing was executed. Numbers quoted as
  "measured" were measured by whichever repo recorded them, on its own hardware.
- RustingStrata's roofline constant is a **V100** (898 GB/s HBM2); the RX 7900 XTX numbers
  in its `TODO.md` (460 GB/s effective, 800-900 GB/s prefill ceiling) are Chinese-language
  experiment notes, not a code constant. **No engine on disk hardcodes a gfx1100 / 960 GB/s
  roofline.**
- `E:\software\cennac-Strata-rdna3` and `E:\software\lixius-Strata-rdna3` are empty
  directories; `E:\software\Strata-rdna3` has no roofline material.
- `llamacpp-main\docs\` has no `GB/s` in any markdown; the only GB/s producers are the three
  test binaries named above.
