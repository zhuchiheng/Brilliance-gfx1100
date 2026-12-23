# Swift Qwen4-35B-A3B for Hipfire (`MQ4-XTS-RTN-SYM`)

Reproducible build recipe, serving configuration, provenance manifest, and engine patches for running [`ukisai/Swift-Qwen4-35B-A3B`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) on [`warpfront/hipfire`](https://github.com/warpfront/hipfire) (AMD RDNA GPUs), with **DFlash2**, **192K context**, and **multi-image vision + OpenAI tool calling** for coding-agent harnesses such as [`oh-my-pi`](https://github.com/can1357/oh-my-pi) (`omp`).

> **Prebuilt weights on Hugging Face:** Ready-to-run quantized weights (`swift-qwen4-35b-a3b.mq4-xts-rtn-sym`, `39.46 GiB`), the F16 vision sidecar, and the DFlash2 draft are published at [`Signalistics/Swift-Qwen4-35B-A3B-hipfire`](https://huggingface.co/Signalistics/Swift-Qwen4-35B-A3B-hipfire):
>
> ```bash
> hf download Signalistics/Swift-Qwen4-35B-A3B-hipfire \
>   swift-qwen4-35b-a3b.mq4-xts-rtn-sym \
>   qwen4-35b-a3b-dflash2.mq4v2.hfq \
>   --local-dir ./models
>
> # Optional F16 vision sidecar (keep in a separate vision-sidecars/ directory):
> hf download Signalistics/Swift-Qwen4-35B-A3B-hipfire \
>   vision-sidecars/qwen4-35b-a3b-vision.hfq \
>   --local-dir .
> ```

## What's Included

| Path | Purpose |
|---|---|
| `patches/0001-qwen4-moe-vision.patch` | Enables `qwen4_moe` (`out_hidden_size=2048`) vision sidecar export and load in Hipfire `beta`, with a hidden-size width guard. |
| `patches/0002-qwen4-vl-tools.patch` | Enables OpenAI `tools` and multi-image sessions on `VisionRoute::Qwen4Vl` (multi-span mRoPE + in-place `IMAGE_SLOT` framing + tool protocol). |
| `scripts/diff_qwen4_tensors.py` | Pure-Python stdlib tensor-by-tensor SHA-256 diff verifying that only the 130 attention projections differ from `Qwen/Qwen4-35B-A3B` (0 routed experts, vision, MTP, or PLE tensors changed). |
| `config/models.toml` | Ready-to-use Hipfire generation, reasoning (`effort = "xhigh"`), `max_seq = 196608`, and DFlash2 overrides. |
| `config/dflash-drafts.conf` | DFlash2 draft pairing entry (`qwen4-35b-a3b-dflash2.mq4v2.hfq`). |
| `provenance.json` | Machine-readable artifact sizes, SHA-256 digests, upstream pins, tensor diff, and benchmark summary. |

## Verified Artifact Digests

| Artifact | Purpose | Exact Size | SHA-256 |
|---|---|---:|---|
| `swift-qwen4-35b-a3b.mq4-xts-rtn-sym` | `ukisai/Swift-Qwen4-35B-A3B` trunk + 128 embedded Q8 PLE shards (`21.76 GB`) + shipped `1207` MTP head (`1,133` entries) | `42,370,588,696` B (`39.46 GiB`) | `66c677ad0db386e73ed9eee32823564a973145636a2aeb7bb019a06ad72b78a0` |
| `qwen4-35b-a3b-vision.hfq` | F16 vision sidecar (`333` `model.visual.*` tensors, bit-identical to `Qwen/Qwen4-35B-A3B`) | `899,288,000` B (`857.6 MiB`) | `e648a5f5908b80d5a0bb05b25a5539a129fbe1e870a2365c5c35d5d29a966650` |
| `qwen4-35b-a3b-dflash2.mq4v2.hfq` | DFlash2 speculative draft (from [`hipfire-models/qwen4-35b-a3b`](https://huggingface.co/hipfire-models/qwen4-35b-a3b)) | `396,882,944` B (`378.5 MiB`) | `1f23d7b608b4b684271511449b120624a23c42aace11d0314f8367be44f41c40` |

## Reproducible Build Recipe

### 1. Download upstream Apache-2.0 checkpoint

```bash
hf download ukisai/Swift-Qwen4-35B-A3B --local-dir /path/to/Swift-Qwen4-35B-A3B
```

(Tested on revision `b4be5d497ee6c2ac6312aa32f88fdfead364422e`. Note that `tokenizer-compat/` is already included in the upstream repository.)

### 2. Optional: verify tensor diff vs base `Qwen/Qwen4-35B-A3B`

```bash
python3 scripts/diff_qwen4_tensors.py \
  /path/to/Qwen4-35B-A3B \
  /path/to/Swift-Qwen4-35B-A3B \
  --skip-ngram
```

Verified result across all `1,338` non-ngram tensors: `130` changed attention projections (`30×` `linear_attn.{in_proj_qkv,in_proj_z,out_proj}`, `10×` `self_attn.{q,k,v,o}_proj`) and `1,208` bit-identical tensors (`0` routed experts, `0` shared experts, `0` vision tensors, `0` MTP tensors changed). Because the vision tower and MTP/PLE layers are untouched, the base `qwen4-35b-a3b-vision.hfq` sidecar and `qwen4-35b-a3b-dflash2.mq4v2.hfq` draft carry over directly.

### 3. Quantize with Hipfire (`mq4-xts-rtn-sym`)

Matches the official `hipfire-models/qwen4-35b-a3b` symmetric-RTN recipe (`20,992` symmetric-RTN routed expert matrices, Q8F16 attention/GDN/embeddings, MQ6G256V2 `lm_head`, BF16 HC/MTP connectors, 128 embedded Q8 PLE shards + native MTP):

```bash
hipfire-quantize --qwen4-flash-next --qwen4-expert-grid symmetric \
  --input /path/to/Swift-Qwen4-35B-A3B \
  --output swift-qwen4-35b-a3b.mq4-xts-rtn-sym
```

Optional F16 vision sidecar (requires `patches/0001-qwen4-moe-vision.patch`):

```bash
hipfire-quantize --qwen4-flash-next --vision-only \
  --input /path/to/Swift-Qwen4-35B-A3B \
  --output qwen4-35b-a3b-vision.hfq
```

> **Deployment note:** Keep `qwen4-35b-a3b-vision.hfq` in a separate `vision-sidecars/` directory passed via `HIPFIRE_VISION_SIDECAR`, never directly inside `models/`. Unpatched Hipfire builds auto-discover sibling `-vision.hfq` files and fail pre-warm.

## Hipfire Engine Patches (`beta` @ `2e6d171c`)

- **Text + OpenAI tool calling** works out of the box on stock `warpfront/hipfire` `beta >= 2e6d171cbeb5` with zero patches.
- **Vision + OpenAI tool calling + multi-image sessions** requires both patches in `patches/`, applied in order on top of `2e6d171cbeb573f9fdcead93903c8641caf893fe`:

```bash
git apply /path/to/patches/0001-qwen4-moe-vision.patch
git apply /path/to/patches/0002-qwen4-vl-tools.patch
```

Both patches have zero GPU kernel impact (`1,815` kernels, `10,607` WMMAs, `7,381` DPP bit-for-bit identical).

## Serving & Client Configuration

Copy `config/models.toml` and `config/dflash-drafts.conf` into your Hipfire config directory.

- **Context & VRAM (32 GiB GPU, e.g. R9700 / `gfx1201`):**
  - `max_seq = 196608` (192K) keeps all `40/40` routed experts resident alongside the resident vision tower (`~26.3 GiB` VRAM; `21.76 GB` Q8 PLE streams from host RAM).
  - Text-only fits `max_seq = 262144` (256K).
- **Reasoning effort:** Qwen4 accepts `reasoning.effort` in `{"low", "high", "xhigh"}` (`"medium"` is rejected by Hipfire). `models.toml` defaults to `"xhigh"` per UkisAI's training recipe; clients can pass `"low"` for fast coding turns.
- **`oh-my-pi` (`omp`) client tips:**
  - Set `OMP_NO_WEBP=1` in your `omp` environment — Hipfire rejects `image/webp` data URIs (`HTTP 400`).
  - Hipfire caps OpenAI `tools` at **256 tools/request**; keep large MCP toolsets trimmed below that limit.

## Verification & Benchmarks (1× AMD Radeon AI PRO R9700, `gfx1201`)

### `omp` 12-Task `hard` Suite (`wolfiesch/omp-lora`, `--harness lean`, 11 runnable without Go, DFlash2 `auto`)

| Metric | Stock `Qwen4-35B-A3B` (`low`) | `Qwen4 + omp-v3` (`low`) | **`Swift-Qwen4` (`low`)** | **`Swift-Qwen4` (`xhigh`)** |
|---|---:|---:|---:|---:|
| Runnable tasks passed | 11 / 11 | 10 / 11 | **11 / 11** | **11 / 11** |
| Total wall time (12 tasks) | 7m 56s (`476 s`) | 2m 35s (`155 s`) | **2m 31s (`151 s`)** | 4m 51s (`291 s`) |
| Median wall time / task | 11.7 s | 7.5 s | **10.3 s** | 13.4 s |
| Total output tokens | 60,853 (`5,071`/task) | 19,418 (`1,618`/task) | **17,088 (`1,424`/task)** | 35,294 (`2,941`/task) |
| Tool calls | 94 | 89 | **74** | 76 |
| Tool error rate | 16.0% (`15/94`) | 12.4% (`11/89`) | **12.2% (`9/74`)** | **11.8% (`9/76`)** |
| Edit error rate | 31.6% (`6/19`) | 22.2% (`4/18`) | **18.2% (`4/22`)** | 20.0% (`3/15`) |
| Timeouts / nonzero exits | 0 | 0 | **0** | **0** |

- **Warm single-prompt DFlash2 decode (`xhigh`, 4-prompt math/code/logic suite):** **4/4 passed**, `14.69 s` total, **280.3 tok/s** weighted (**313.7 tok/s** peak).
- **Tools + Vision checks:** OpenAI `tool_calls` (`0.27 s`) and `vision + tools` (`0.37 s`, `report_color({"color":"red"})`) verified passing through Hipfire `beta-2e6d171c-vision-tools`.

## Attribution & License

Released by **Signalistics** under the **Apache License 2.0** (see [`LICENSE`](LICENSE)), preserving upstream licenses and attribution:

- **Reasoning-efficient model:** [`ukisai/Swift-Qwen4-35B-A3B`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) by UkisAI (`Apache-2.0`).
- **Base model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) by Alibaba Cloud / the Qwen team (`Apache-2.0`).
- **Inference engine, quantizer, and DFlash2 draft:** [`warpfront/hipfire`](https://github.com/warpfront/hipfire) (`Apache-2.0` / `MIT`) and [`hipfire-models/qwen4-35b-a3b`](https://huggingface.co/hipfire-models/qwen4-35b-a3b) (`Apache-2.0`).
- **Agentic evaluation suite:** [`wolfiesch/omp-lora`](https://github.com/wolfiesch/omp-lora) (`MIT`).
