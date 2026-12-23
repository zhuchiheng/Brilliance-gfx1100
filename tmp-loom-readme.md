# Qwen4-35B-A3B on AMD Loom (RX 7900 XTX): GSQ IQ3_S with MTP + 700k context

Ready-to-run [Loom](https://github.com/ROCm/hrx-system) (`hrx-loom` 0.3.0, `loom-serve`) packages for
Qwen4-35B-A3B on one 24 GB Radeon RX 7900 XTX (gfx1100): an OpenAI-compatible chat server with optional image
input, plus the changes to the [loom-skills](https://github.com/loom-fun/loom-skills) `loom-port-llm` starter kit
needed to build the packages.

One bundle, [`bundles/qwen4-35b-loom`](bundles/qwen4-35b-loom), serves either quant (`QUANT=` in `server.conf`):

| `QUANT` | Weights | Context | Decode (thinking on / off) | Prefill (1k–2k / 32k) | Image input |
|---|---|---|---|---|---|
| `gsq` (default) | ISTA-DASLab GSQ-RCO IQ3_S (16.6 GB, ~3.5 bits/weight) + n-gram table | **700k with MTP**, crash-tested (with images in the chat: ~560k) | 236 / 263 tok/s | 4,160–4,500 / 2,930 tok/s | yes, up to ~560k |
| `iq4xs` | unsloth UD-IQ4_XS (20.5 GB) + n-gram table | 256k with MTP (one crash in testing, see [Limits](#limits-and-notes)); without MTP 512k (text only, crash-tested) | 229 / 248 tok/s | 4,450–4,820 tok/s / – | yes, with MTP, up to ~80k |

Decode speeds use the default sampling (model card values, see [step 6](#6-start-and-test)): median of 24 answers
(6 prompts × 4 seeds, up to 800 tokens). MTP speed depends on the text: 80 % of the answers were between about
180 and 365 tok/s with thinking off and between about 210 and 270 tok/s with thinking on.

A 4-bit KV cache (~7–8 KB per token) and 8-bit sparse-attention keys make the long context fit. Both quants share
the model's n-gram embedding table: part 2 of unsloth's GGUF (IQ4_NL, 11.5 GB). It is not loaded into VRAM; the
server reads the rows it needs from the file (free RAM for the page cache helps). The repository contains no
weights; `start.sh` links them in from the GGUF files you download.

## Install and run

Only `hrx-loom` (from PyPI), the GGUF weights (from Hugging Face) and this repository are needed. The loom-skills
kit is **not** needed to run the server; it is only for [rebuilding packages](#rebuilding-a-package).
Time: about 30 minutes, most of it the download (16.6 GB + 11.5 GB + 0.9 GB for `QUANT=gsq`).

### 1. Check the system

- Linux x86-64, glibc 2.39 or newer (tested: Ubuntu 26.04, kernel 7.0), the in-kernel `amdgpu` driver.
  No ROCm install is needed: Loom brings its own GPU runtime.
- AMD Radeon RX 7900 XTX (gfx1100, 24 GB). The model takes almost all of its memory, so nothing else may use
  the GPU while the server runs (a desktop session on the same card can be too much; a headless box or a second GPU
  for the display is best).
- Python 3.12 or newer, about 30 GB of free disk, 16 GB of RAM or more.

```bash
groups | grep -E 'render|video' || { sudo usermod -aG render,video $USER; echo "log out and back in"; }
sudo apt install python3-venv git
python3 -c "import platform; print(platform.libc_ver())"     # ('glibc', '2.39') or newer
```

### 2. Install Loom (hrx-loom 0.3.0)

```bash
python3 -m venv ~/loom/.venv
~/loom/.venv/bin/pip install --upgrade pip
~/loom/.venv/bin/pip install hrx-loom==0.3.0
~/loom/.venv/bin/loom-serve --help | head -3
```

Use exactly 0.3.0: the packages were built and tested against it.
Wheel sha256: `6252bb0df262351175bdb2c4aaca22ffa63d80d791659aa4d2fa5c92a0af426f`.
If the venv lives elsewhere, set `LOOM_VENV` in `server.conf` (step 5).

### 3. Get this repository

```bash
git clone https://github.com/wiersbitzki/qwen4-35b-loom-rx7900xtx.git
cd qwen4-35b-loom-rx7900xtx/bundles/qwen4-35b-loom
```

All following commands run in `bundles/qwen4-35b-loom`.

### 4. Download the weights

The Hugging Face CLI: `pip install -U huggingface_hub` (gives the `hf` command; use a venv or `pipx` if your
system Python refuses). Pick one directory for the weights:

```bash
M=~/models/qwen4-35b
# n-gram table (part 2 of unsloth's UD-IQ4_XS, IQ4_NL, 11.5 GB): needed by both quants
hf download unsloth/Qwen4-35B-A3B-GGUF UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --local-dir $M
# image projector (0.9 GB): only for VISION=1
hf download unsloth/Qwen4-35B-A3B-GGUF mmproj-BF16.gguf --local-dir $M

# QUANT=gsq (default): GSQ part 1 (16.6 GB)
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf --local-dir $M
# QUANT=iq4xs instead: unsloth part 1 (20.5 GB)
# hf download unsloth/Qwen4-35B-A3B-GGUF UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --local-dir $M
```

GSQ's own part 2 (the same table in BF16, 41 GB) is **not** needed. Expected sizes:

| File | Bytes |
|---|---|
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf` | 16,613,949,728 |
| `UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (iq4xs only) | 20,516,282,464 |
| `UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` | 11,520,258,240 |
| `mmproj-BF16.gguf` | 902,822,144 |

### 5. Configure

Point `server.conf` at the files:

```bash
sed -i "s|^GSQ_DIR=.*|GSQ_DIR=$M|; s|^GGUF_DIR=.*|GGUF_DIR=$M/UD-IQ4_XS|; s|^MMPROJ=.*|MMPROJ=$M/mmproj-BF16.gguf|" server.conf
grep -E '^(QUANT|GSQ_DIR|GGUF_DIR|MMPROJ|HOST|PORT|CONTEXT)=' server.conf
```

The defaults are the tested ones. Every setting is commented in `server.conf`; the common ones:

| Setting | Default | Meaning |
|---|---|---|
| `QUANT` | gsq | `gsq` or `iq4xs` (see top) |
| `GSQ_DIR` / `GGUF_DIR` / `MMPROJ` | see server.conf | weights (step 4) |
| `LOOM_VENV` | ~/loom/.venv | venv with hrx-loom |
| `VISION` | 1 | image input on/off (gsq: crash-tested at 700k with MTP; iq4xs: with MTP, images up to ~80k; use 0 without MTP) |
| `HOST` / `PORT` | 127.0.0.1 / 8160 | listen address (`0.0.0.0` = LAN; the server has no authentication) |
| `CONTEXT` | max | context window, multiple of 16; `max` = tested limit (gsq 700000; iq4xs 262144 with MTP; without MTP 524288 text-only with `SESSION_CACHE` 0/1, else 483328) |
| `MAX_TOKENS` | 4096 | default output limit when a request sets none |
| `MAX_SESSIONS` / `PENDING_REQUESTS` | 1 / 64 | requests running at once (others queue) / queue length; >1 is not crash-safe |
| `MEMORY_BYTES` | auto | GPU memory budget; `auto` = tested value (24.5 GB; iq4xs without MTP 25.1 GB), capped there |
| `SESSION_CACHE` | 4 | idle chats that keep their processed context (`auto` = Loom default) |
| `DRAFT_DEPTH` | 3 | MTP speculative decoding (1–3); 0 = off |
| `WATCHDOG` / `WATCHDOG_STUCK` | 1 / 120 | restart loom-serve when the queue hangs for this many seconds (see [Limits](#limits-and-notes)) |
| `REQUEST_BODY_BYTES` | 268435456 | largest HTTP request (Loom's default is 8 MiB; images travel base64 inside the request) |
| `WORKERS` | 8 | CPU worker threads |
| `EXTRA_ARGS` | empty | any other `loom-serve` flags, passed through |

Any setting can also be set for one run from the environment, e.g. `QUANT=iq4xs DRAFT_DEPTH=0 VISION=0 ./start.sh`,
or from another file: `CONFIG=/etc/qwen4.conf ./start.sh`. `CONTEXT`, `MAX_TOKENS`, `MAX_SESSIONS` and
`PENDING_REQUESTS` are written into `package-*/model.json` at every start; don't edit them there.

### 6. Start and test

```bash
./start.sh                  # background; prints "ready: http://127.0.0.1:8160/v1/chat/completions" when up
curl -s http://127.0.0.1:8160/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b","max_tokens":200,"messages":[{"role":"user","content":"Hello!"}]}'
./stop.sh
```

- The **first start on a new machine compiles the GPU kernels** (a few minutes). Later starts take seconds.
- The **first request loads the weights** (10–60 s).
- Logs: `loom-serve.log`, `watchdog.log`.
- Endpoint `/v1/chat/completions` (OpenAI format, streaming supported), model `qwen4-35b`.
- Thinking is on by default; the reasoning arrives in `reasoning_content`. `"reasoning_effort":"none"` turns it off
  for a request.
- Sampling defaults follow the Qwen model card and depend on the mode: thinking on: `temperature` 1.0, `top_p` 0.95,
  `top_k` 20; thinking off: 0.7, 0.8, 20 and `presence_penalty` 1.5. Values a request sends win; `"temperature":0` is greedy.
- Images (`VISION=1`): OpenAI format, `image_url` with a `data:` URL (PNG/JPEG), up to 256 per chat counting the whole
  history, at most 4096 × 4096 pixels each. From the shell:
  ```bash
  { printf '{"model":"qwen4-35b","max_tokens":300,"reasoning_effort":"none","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,'
    base64 -w0 photo.jpg
    printf '"}},{"type":"text","text":"What is in this picture?"}]}]}'
  } | curl -s http://127.0.0.1:8160/v1/chat/completions -H 'Content-Type: application/json' -d @-
  ```
  For a PNG write `data:image/png` (the type must match the file).
- `start.sh` refuses to start while another program holds GPU memory (e.g. a `llama-server`): stop it first.

### 7. Run as a service (optional)

Edit `qwen4-loom.service`: replace `YOUR_USER` and set `WorkingDirectory` and `ExecStart` to this bundle
directory (e.g. `/home/you/qwen4-35b-loom-rx7900xtx/bundles/qwen4-35b-loom`). Then:

```bash
sudo cp qwen4-loom.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now qwen4-loom
journalctl -u qwen4-loom -f
```

Under systemd the watchdog runs in foreground mode: on a hang it ends loom-serve and `Restart=always` starts it again.

### Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `weights not found` / `projector not found` | Paths in `server.conf` (step 5); or `VISION=0` without the projector |
| `GPU already has … MB VRAM in use` | Another program uses the GPU; stop it |
| Permission denied on `/dev/kfd` | User not in `render`/`video` (step 1), log in again |
| Requests wait forever, GPU idle | Queue bug: the watchdog restarts after `WATCHDOG_STUCK` s (default 120) |
| HTTP 400 `at most … image occurrences` | More than 256 images in one chat |
| HTTP 400 / 503 on very long input | Longer than the context (700k), or the memory budget is exhausted |
| HTTP 503 `image producer or language continuation exceeds …` | Image in a chat where prompt + `max_tokens` is over ~560k (`gsq`) or ~80k (`iq4xs` with MTP); lower `max_tokens` or send the image in a new chat |

## Results

RX 7900 XTX, hrx-loom 0.3.0, MTP depth 3.

Decode with the default sampling (tok/s):

| | `gsq` thinking on / off | `iq4xs` thinking on / off |
|---|---|---|
| 6 short prompts × 4 seeds, median (10–90 %) | 236 (208–266) / 263 (181–365) | 229 (214–272) / 248 (185–356) |
| After a 2k prompt (one prompt, median of 3) | 240 / 277 | 269 / 252 |
| After a 32k prompt (one prompt, median of 3) | 243 / 214 | 223 / 203 |

Greedy (`temperature` 0), interleaved A/B runs (single runs vary by about ±15 %):

| | `gsq` | `iq4xs` |
|---|---|---|
| Decode: essay / after a 2k prompt | 230 / 290 tok/s | 213 / 263 tok/s |
| Prefill: 1k / 2k prompt | 4,160 / 4,500 tok/s | 4,450 / 4,820 tok/s |
| Prefill: 8k / 16k / 32k prompt | 3,540 / 3,320 / 2,930 tok/s | not measured |
| Decode after a 32k prompt | 210 tok/s | not measured |
| ~234k-token prompt | prefill 1,982 tok/s, decode 163 tok/s, recall 6/6 | (256k max with MTP) |
| ~502k-token prompt | prefill 2,537 tok/s, decode 116 tok/s, recall 6/6 | not possible with MTP |
| ~737k-token prompt | prefill 1,561 tok/s, decode 98 tok/s, recall 6/6 | not possible |

`iq4xs` without MTP against llama.cpp ROCm (b13034, 512k context):

| | Loom | llama.cpp |
|---|---|---|
| Decode, short / 2k / 32k context | 166 / 151 / 139 tok/s | 57 / 56 / 52 |
| Prefill 1k / 8k / 32k | 4,576 / 4,685 / 4,348 tok/s | 941 / 1,373 / 1,033 |
| 518k-token prompt | prefill 2,707 tok/s, decode 69 tok/s, recall 6/6 | not measured |

MTP (`iq4xs`, unsloth weights from Dec 7): decode 1.8× faster at 2k context (268 vs 150 tok/s) and 2× at 255k
(192 vs 98 tok/s); depth 1: 218, depth 2: 238 tok/s at 2k. The output is the same as without MTP.

Quality on Loom with the default sampling, average of 3 runs (single runs in brackets):

| | `gsq` | `iq4xs` |
|---|---|---|
| HumanEval, thinking off (164 tasks) | 92.9 % (153, 151, 153) | 94.3 % (153, 154, 157) |
| HumanEval, thinking on, every 4th task (41) | 94.3 % (39, 38, 39) | 97.6 % (39, 41, 40) |
| GSM8K, thinking off (100 tasks) | 97.7 % (97, 98, 98) | 97.7 % (98, 98, 97) |

The differences between the quants are about as large as the spread between runs. No thinking answer ran into the 32k
token limit; with thinking off, 4 of 984 HumanEval answers hit their 2,048-token limit.

Quality, greedy:

| | GSQ IQ3_S | unsloth UD-IQ4_XS |
|---|---|---|
| HumanEval, no thinking (llama.cpp) | 152/164 (92.7 %) | 150/164 (91.5 %) |
| HumanEval, no thinking (Loom, this package) | 154/164 (93.9 %) | |
| HumanEval, thinking, every 4th task (llama.cpp / Loom) | 39/41 / 39/41 | 38/41 / – |
| GSM8K, 100 tasks (llama.cpp) | 97/100 | 99/100 |
| Perplexity prose / Python / C (llama.cpp) | 2.94 / 2.214 / 1.647 | 2.54 / 2.206 / 1.645 |

GSQ is about as good as the 4-bit quant on code and math and slightly worse on general prose (perplexity).

**Correctness of the port:** golden-reference check against llama.cpp with the same GGUF: 3 prompts differ with
`gsq`, 4 with `iq4xs`, all at near-ties (llama.cpp's own re-run differs there too). Outputs are identical for
repeated, concurrent and cached-prefix requests. Kernel tests: 82/82 MoE prefill/dedup cases and 11/11 MoE decode
chains pass; the new IQ decoders match gguf-py's reference dequantizer bit for bit on 4,096 real blocks per format.
Images: 6 test images compared token by token with llama.cpp (same projector); 5 match up to near-ties, in one the
4-bit KV cache changes the phrasing at token 5 (the answer is still correct; with a 16-bit KV cache all 6 match).

## Limits and notes

- **Crash tests, `gsq`** (`MAX_SESSIONS=1`, 700k, MTP 3), all passed; VRAM max 25.16 of 25.75 GB:

  | Test | Vision build | Text build |
  |---|---|---|
  | two ~680k–690k requests sent at once (they run one after the other) | passed, twice | passed, twice |
  | 689k–691k request after other chats | passed | passed, twice |
  | two images right after a 691k request | passed | – |
  | request longer than the context (720k) | HTTP 400, server stays up | – |
  | 681k chat + small chat + image at once | passed (the others wait, then answer) | – |
  | switching between two 60k chats | passed | passed |
  | 3 × 30k chats, then the limit tests | – | passed, twice |

  The same suite passed at 512k before. Beyond the default, text requests up to 734k work; at 780k Loom refuses
  with HTTP 503 (server stays up).
- **Crash tests, `iq4xs`:** without MTP, 512k text-only (`VISION=0`, `SESSION_CACHE` 0/1) passed, with only about
  50 MB of VRAM left (25.70 of 25.75 GB). **MTP at 256k with images is not crash-safe:** in the last run two
  ~254k requests sent at once right after a start crashed it; after a restart the same step and all others passed, as
  had earlier runs. Use `gsq` for long contexts with images. What failed before and is therefore capped by `start.sh`: 512k with more saved chats
  (a ~509k request after other chats), images without MTP near 470k–512k, a ~270k request with MTP, memory budgets
  of 24.0–24.6 GB without MTP, and several long requests at once (`MAX_SESSIONS` > 1). A failure means Loom loses
  the weights: every request then gets HTTP 503 "model residency is waiting for capacity" until a restart.
- **Known Loom 0.3.0 bug: the queue can hang.** While a long request runs, if an image request is queued
  *before* a text request, both wait forever (0 active, 2 queued, GPU idle). It depends on the order, not on
  context size or memory. Image alone, or text first and then the image, works. The **watchdog** (`WATCHDOG=1`)
  restarts loom-serve when requests have waited over `WATCHDOG_STUCK` (120) s with nothing running; the waiting
  requests fail (clients see a closed connection) and must be resent, saved chats are lost. Log: `watchdog.log`.
  In practice: don't send an image from one client while another client's long request runs.
- **One request at a time** (`MAX_SESSIONS=1`): others wait in the queue, so a short chat sent during a long
  prefill starts only after it. Requests longer than the context get HTTP 400.
- **Memory:** about 7 KB of VRAM per context token (`gsq`). The image projector is loaded with the first image
  request (a few seconds) and takes about 0.9 GB; long text requests can evict it, the next image reloads it.
  Saved chats (`SESSION_CACHE`) and the prefix cache are evicted when a long request needs the memory; that only
  costs a re-read of the history.
- **Images in long chats (Loom bug):** an image added to a conversation resumed from a saved snapshot re-reads the
  whole conversation (about 3–4 minutes at 500k). Send images in a separate short chat if that matters.
  Large pictures are scaled down: a 3000×2000 photo becomes about 4,000 prompt tokens.
- **Images in long chats: up to about 560k (`gsq`) or 80k (`iq4xs` with MTP).** A request with an image reserves the image encoder (0.9 GB)
  and the KV for prompt + `max_tokens` at once; the 700k context only fits without the encoder. So with an image in
  the chat, prompt + `max_tokens` must stay below about 560k (measured: 564.8k passed, 566.2k refused). Above that Loom
  answers HTTP 503 "image producer or language continuation exceeds the serving memory limit"; nothing crashes.
  In real chats of 386k and 530k tokens the text in a test image was read correctly; at 564k one letter was wrong.
  `iq4xs` with MTP: up to about 80k (80.5k passed, 81.6k refused). Without MTP images were accepted up to 482k, but
  an image during or after a very long request has crashed that setup, so use `VISION=0` there.
  Text-only chats keep the full 700k. Keep `max_tokens` modest (e.g. 32k): Loom counts it as used context up front.
- **Not supported:** video input (Loom 0.3.0); the DFlash2 drafter (builds, but produces nonsense in Loom 0.3.0).

## What changed in the kit

`kit/loom-port-llm-starter.patch` applies to `skills/loom-port-llm/starter/` of loom-skills (the version shipped
with the Loom Claude Code plugin in December 2026; `patch -p1 < loom-port-llm-starter.patch` inside `starter/`):

- **IQ formats for GSQ-RCO:** integer-code decoders for IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S
  (`quant_values.loom`, generated by `kit/gen_iq.py` from gguf-py's grid tables), an int8 decode path for them
  (`IQLOW_Q8=1`), SWAR sign handling, two-scale formats (`HALF_SCALE`), and a native IQ3_S half-group decoder
  for the prefill GEMM (`GEMM_IQ3S_NATIVE=1`).
- **Tokenizer fix:** `<think>`, `</think>`, `<tool_call>` and `</tool_call>` stay non-special, so the server can
  parse them. Without the fix `reasoning_content` and `tool_calls` are empty and thinking-mode output is lost
- **Chat template (`templates/control.loom`):** up to 256 images per chat instead of 4, and sampling defaults that depend
  on the thinking mode (Qwen model card values, see [step 6](#6-start-and-test)). They apply to every model built with
  the patched kit; for a non-Qwen model change the values in `@request_options`.
- Smaller changes from the unsloth port: MTP weight prep, `gen_moe`, `gen_ple`, `gen_qsa`, kernel-test generator.

## Layout

```
bundles/qwen4-35b-loom/   the ready-to-run bundle for both quants (without weights):
  start.sh, stop.sh         start / stop the server (start.sh reads server.conf)
  watchdog.sh               restarts loom-serve if its queue hangs (started by start.sh)
  server.conf               all settings
  package-gsq/              Loom package, GSQ, with image input (VISION=1); package-gsq-text/ without
  package-iq4xs/            Loom package, UD-IQ4_XS, with image input; package-iq4xs-text/ without
  qwen4-loom.service        example systemd unit
  TOKENIZER_LICENSE.md      origin, changes and license of the tokenizer files
kit/           starter-kit patch, the IQ decoder generator gen_iq.py, unit tests for the decoders
scripts/       build.sh, mk.sh (build + 4-bit KV + MTP depth), mkgsq.sh (optimized GSQ build), kvq.py (4-bit KV rewrite)
configs/       the model configs the packages were built from (text and vision; unsloth and GSQ)
eval/          HumanEval runner against an OpenAI-compatible endpoint
```

## Rebuilding a package

Needs hrx-loom 0.3.0, a loom-skills checkout with the patched starter, and the tools venv of the Loom skills
(`gguf` Python module). The scripts expect a work directory with `skills/` (loom-skills), the config files,
`tok/tokenizer.json` (the fixed tokenizer, e.g. from `bundles/qwen4-35b-loom/package-gsq/`) and the GGUF linked as in the config:

```bash
export WORK=/path/to/workdir LOOM_PY=$HOME/loom/.tools/bin/python
cp scripts/* configs/* $WORK/                                   # set "mmproj" in cfg_gsq_nl_vis.json to your mmproj-BF16.gguf
$WORK/mkgsq.sh $WORK/pkg_gsq_vis cfg_gsq_nl_vis.json            # vision package
$WORK/mkgsq.sh $WORK/pkg_gsq_text                               # text-only package
```

## License

MIT (`LICENSE`). Third-party parts and their licenses: `THIRD_PARTY_NOTICES.md`. The kit patch modifies MIT-licensed code from loom-skills; its license is kept in
`LICENSE.loom-skills`. The tokenizer files in the bundle come from [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Qwen Team, Alibaba Cloud,
Apache-2.0) and are modified; origin, changes and license: `bundles/qwen4-35b-loom/TOKENIZER_LICENSE.md`.
Model weights are not included; see the ISTA-DASLab and unsloth model pages for theirs.
