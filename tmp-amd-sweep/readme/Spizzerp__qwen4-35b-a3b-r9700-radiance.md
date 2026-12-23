# Qwen4-35B-A3B on a Radeon AI PRO R9700, through radiance

Runs Alibaba's [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B mixture-of-experts, 3B active,
text and image input, Apache-2.0) on one AMD Radeon AI PRO R9700 (32 GB, gfx1201) with the
[radiance](https://codeberg.org/StillDeadcode/radiance) engine, release 2.5.0, plus six patches that make it
faster on this model: new code by about 6%, file edits by about 37%, and reworking code
from a long context by about 75%.

radiance 2.5.0 serves this model as released. What this repository adds:

- **Three kernel patches** (`patches/0001` to `0003`). The engine's fast forms of its hyper-connection read
  were written for Qwen3.8-Flash-Next's width and were not used at Qwen4-35B's. The patches make them
  available at this width, for steps of 1 to 16 rows.
- **Three patches to drafting** (`0004` to `0006`): the DFlash2 drafter keeps its trained block under a
  wider verify window, so that a copy from the conversation can land up to 15 tokens a step; one kernel
  form the engine dropped under that window is kept; and a scheduler option takes a copy only where the
  drafter agrees on its first token.
- **A build script** that applies them to the official 2.5.0 tag and checks that the result is the source
  tree measured here, and **a launcher** with the settings measured here.
- **Measurements** of stock 2.5.0 against the patched build on the same card, the same evening, with the
  tools to repeat them.

Nothing about the model or its weights changes: every drafted token is verified against the model's own
choice.

![Benchmark card](media/qwen4-build.gif)

**Status: unofficial and experimental.** Tested on one machine. Not affiliated with Alibaba / Qwen, the
radiance project or AMD. The patches have not been submitted to radiance. Version 0.1.0, 5 December 2026.

Source and issues: https://github.com/Spizzerp/qwen4-35b-a3b-r9700-radiance ·
mirror: https://huggingface.co/spizzerp/qwen4-35b-a3b-r9700-radiance

## What you get

Measured on one R9700 that drives no display (the monitor is on the CPU's integrated graphics), with
davetha's four-bit file and its DFlash2 drafter (see "Model file" below), 200K tokens of context, four
conversations. "Stock" is the unmodified `stilldeadcode/radiance:2.5.0` image with the same file and the
drafter's adaptive window, run before and after the patched build.

| | This build | Stock 2.5.0 |
|---|---|---|
| Writing new code (40 prompts) | 365 tok/s (373 with the plain preset) | 344 |
| File edits | 625 tok/s | 458 |
| Tool-call turns | 353 tok/s | 325 |
| Writing prose | 253 tok/s | 240 |
| Behind a 29K-token code context: new code | 411 tok/s | 371 |
| Behind it: reworking code from the context | 582 tok/s | 332 |
| First token of an agent turn (29K context, about 700 new tokens) | 0.14 s | 0.35 s |
| Total with 1 / 2 / 4 conversations writing code | 391 / 610 / 794 tok/s | 372 / 565 / 817 |
| BetterBench 0.6.1, weighted, thinking as served | 290 tok/s | 276 (mean of three runs: 278, 277, 273) |
| BetterBench, thinking off | 337 tok/s | |

| | |
|---|---|
| Reading a new prompt | about 9,200 to 9,700 tok/s: a 105K-token prompt in 11.4 s |
| Context | 200,000 tokens a conversation, 800,000 cached in all |
| Requests at once | 4 |
| Images | yes (checked with solid-colour images only) |
| Start-up | about 9 s |
| On the card | 18.5 GiB of weights, 8.7 GiB of cache |
| In system RAM, pinned | about 23 GiB: the model's 19 GiB n-gram table, the token embedding, prompt checkpoints |
| A coding-agent session | chess game in five stages through opencode: 159 of 159 hidden tests with thinking on |

The first four rows are the 91 prompts of `tools/speedset.py` at temperature 0 with thinking off; the next
three are `tools/longctx.py` and `tools/turns.py`, the conversations row `tools/concprof.py`. BetterBench
samples its answers (temperature 0.7) and its categories vary by 5 to 25% from run to run. Everything, with
the method and the limits of each number: [docs/RESULTS.md](docs/RESULTS.md).

Where the speed comes from. The DFlash2 drafter (RadixArk's, supported by radiance 2.5.0) is the largest
part and needs nothing from this repository: with the model's own MTP head the same card writes code at 255
tok/s on stock 2.5.0. On top of the drafter, the kernel patches make one conversation about 8% faster, and
the drafting patches make copied text (an edit that re-emits most of a file, a quoted block) land up to 16
tokens a step instead of 8. New code that copies nothing gains only the kernel part, less about 2% that the
lookup costs when there is nothing to copy.

## Requirements

- Radeon AI PRO R9700 (gfx1201). Other cards are untested. The patched kernel forms exist only in radiance's
  RDNA4 kernel library.
- Linux with the `amdgpu` driver (tested on kernel 7.2), Docker with buildx (rootless works) able to pass
  `/dev/kfd` and `/dev/dri` to a container.
- About 24 GiB of free system RAM beside whatever else runs (tested with 96 GB installed).
- Disk: 43 GB for the model file; about 70 GB while building (the build stage with its compiler), 1.2 GB
  for the finished image.
- The card should not drive your display: the server takes about 29.5 of 32 GB.

## Install and run

```bash
./build.sh        # clones radiance v2.5.0, applies patches/, builds and tests; about half an hour on a 24-core CPU
hf download davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2 qwen4-35b-a3b-iq4r-v4-df2.rad --local-dir ~/models/radiance
./run.sh          # OpenAI-compatible server on http://127.0.0.1:18999, model name qwen4
curl -s http://127.0.0.1:18999/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4", "messages": [{"role": "user", "content": "Hello"}]}'
docker stop -t 60 radiance-qwen4
```

`run.sh` settings (environment variables): `MODEL_DIR`, `FILE`, `DRAFTER` (`dflash2`, `dflash2-plain`, `mtp`
or `none`), `REASONING`, `CTX`, `SEQS`, `EXTRA` (extra YAML lines), `PORT`, `NAME`, `IMAGE`, `HEADROOM`,
`DOCKER_ARGS`. The server is ready when `GET /health` answers 200.

**Drafting.** `DRAFTER=dflash2`, the default, is the setup measured above: the drafter at its trained
8-row block under a 16-row verify window, prompt lookup beside it with the one-token agreement check, and
the drafter's window stored with the prompt checkpoints. It needs this repository's image.
`DRAFTER=dflash2-plain` is the drafter with radiance's adaptive window and nothing else: about 2% faster on
brand-new code (373 against 365 tok/s), without the gains on edits, rework and the first token. It also
runs on the stock image. What each setting does and what was tried and dropped: [docs/DRAFTING.md](docs/DRAFTING.md).

**Thinking.** The model thinks before it answers unless told not to (the template's default level is `high`;
`low` and `xhigh` exist). `REASONING=none ./run.sh` makes thinking off the default; a single request turns it
off with `"chat_template_kwargs": {"enable_thinking": false}`. In the coding-agent test thinking on scored
159 of 159 (twice, on two builds) and thinking off 155 of 159 (once).

**Prompt caching.** `run.sh` leaves the engine's prompt checkpoints at their automatic setting. Several
published configurations for this model set `checkpoint-slots: 0`, which turns prompt caching off: a 105K
conversation is then read again in full (11.4 s) on every turn.

**Model file.** The default is
[davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2](https://huggingface.co/davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2)
(42.8 GB, SHA-256 `4c352ed3…24d1`): four-bit expert layers calibrated on about a million tokens, with
[RadixArk's DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) merged in. It is a lossy
conversion of the model, not the original weights. A file with the model's MTP head instead, such as
[zihaomu/Qwen4-35B-A3B-Radiance-IQR-V4](https://huggingface.co/zihaomu/Qwen4-35B-A3B-Radiance-IQR-V4), runs
with `FILE=qwen4-35b-a3b-iqr-v4.rad DRAFTER=mtp ./run.sh` and gains from patches 1 and 2 only.

## Checking your build

```bash
python3 tools/stepprof.py http://127.0.0.1:18999 mine            # eight code prompts: tok/s, ms a step, tokens a step
python3 tools/speedset.py http://127.0.0.1:18999 qwen4 mine      # the 91 prompts, medians per kind (about 3 minutes)
python3 tools/longctx.py  http://127.0.0.1:18999 mine            # new code and rework behind a 29K-token code context
python3 tools/turns.py    http://127.0.0.1:18999 mine            # first token of agent-like turns on a growing conversation
python3 tools/concprof.py http://127.0.0.1:18999 mine            # total tok/s with 1, 2 and 4 conversations
python3 tools/prefill.py  http://127.0.0.1:18999 qwen4 mine      # reading a new 8K / 31K / 105K prompt, then a cached repeat
```

For the stock comparison, start the official image with the plain preset:
`IMAGE=stilldeadcode/radiance:2.5.0 DRAFTER=dflash2-plain ./run.sh`. BetterBench: install it from
[github.com/GGZ14/BetterBench](https://github.com/GGZ14/BetterBench) and run
`betterbench run --endpoint http://127.0.0.1:18999/v1 --model qwen4 --config tools/betterbench-conc124.json`.

## The patches

| # | Where | What it does |
|---|---|---|
| 1 | kernel library, connection read | The read's preloaded prologue and its one-launch form are instantiated at this model's width (2048) as well as Flash-Next's (2560) |
| 2 | the same | The read's decode form for 2 to 8 rows and its up-projection kernel take the width and the low rank (256 here, 320 there) as template parameters |
| 3 | the same | The form for 9 to 16 rows, likewise |
| 4 | Qwen4 plugin | DFlash2's trained block is declared as its short block, so the drafter runs at 8 rows under a 16-row verify window |
| 5 | delta-net block | The one-launch update is kept on steps of 8 rows or fewer under that window |
| 6 | scheduler | `--draft-hybrid-agree N`: prompt lookup's proposal is taken only where its first N tokens are the drafter's own |

The read runs about 80 times in every decode step. Time for one call at this model's shape, in microseconds,
by the number of rows in the step (a DFlash2 step has up to 8 rows, a step with a long copy up to 16):

| Rows | 1 | 2 | 3 | 4 | 8 | 9 | 12 | 16 |
|---|---|---|---|---|---|---|---|---|
| radiance as released | 14.5 | | 17.9 | | 26.8 | 26.9 | 27.6 | 29.0 |
| with patches 1 to 3 | 10.5 | 13.3 | 12.6 | 12.9 | 15.9 | 14.6 | 14.9 | 15.6 |

A decode step with the DFlash2 drafter goes from 12.1 to 12.5 ms to 11.6 ms (11.8 with the lookup on). Flash-Next's shape is untouched (same
kernels as before). Patch 1 gives bit-identical output; the others change the rows of a step and so its
rounding, by about as much as the released engine differs from itself between two draft depths. Details and
evidence: [docs/KERNELS.md](docs/KERNELS.md) and [docs/DRAFTING.md](docs/DRAFTING.md).

## Known limits

- One card, one machine, one day. The patches are against radiance 2.5.0 exactly (`build.sh` refuses any
  other source tree); a later release will need them redone or may make them unnecessary.
- New code that copies nothing gains 6% over stock with the default settings and 8.5% with
  `DRAFTER=dflash2-plain`, all of it from the kernel patches: the lookup costs about 2% on text with
  nothing to copy. The larger gains are for text that repeats something already in the conversation.
- Four conversations at once are 3% slower than stock with the default settings (794 against 817 tok/s in
  total) and 1% faster with the plain preset. Two at once gain 8% from patch 3.
- Thinking text is not helped by any of this. In the coding-agent session three quarters of the tokens were
  thinking, which the drafter predicts worse than code (3.0 tokens a step against 4.8), and the session ran
  at about 250 tok/s overall.
- The quality evidence is the coding-agent test (159 of 159 with thinking on, one run on this build), not a
  benchmark suite. The file is someone else's four-bit conversion; its author had not published a
  comparison with the original weights when this was written.
- With thinking off the agent run on the two-patch build stopped a stage early and left three bugs (155 of
  159). One run cannot say whether that is the file or chance; the MTP-head file scored 159 of 159 in both
  modes on the 2.4.1 build the day before.
- With the adaptive draft window the same prompt at temperature 0 does not always give the same text from
  one run to the next (stock or patched).
- After a cache hit the drafter accepts slightly less on some texts when its window comes from the
  checkpoint (one test prompt in eight 5% slower, reproducibly); this is stock behaviour of the setting.
- Suffix decoding (`draft-suffix: on`) cannot be combined with the DFlash2 drafter: the engine refuses to
  start. `draft-hybrid` is the lookup that works beside it.
- Without `memlock` raised (rootless Docker) the server warns that 970 MiB of its pinned memory could be
  swapped. It ran that way for every number here.
- Image input was only checked with solid-colour images.

## Licence and credits

The patches and tools here are under the Apache License 2.0 (see `LICENSE`), the licence of radiance, whose
source the patches modify. radiance: StillDeadcode and contributors, codeberg.org/StillDeadcode/radiance.
Qwen4-35B-A3B: Alibaba Cloud / Qwen, Apache-2.0. The four-bit model file with the drafter: davetha. The MTP-head
file and radiance's IQR-V4 recipe for this model: zihaomu. DFlash2 drafter: RadixArk. BetterBench: GGZ14.
ROCm: AMD.
