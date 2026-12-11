# Windows launchers for Qwen4-35B-A3B on a single gfx1100

Three `.bat` files and a YAML config that start, stop and inspect a Radiance server on
Windows, as used to produce the numbers in [../../README-gfx1100.md](../../README-gfx1100.md).
They are here as a worked example, not as a turnkey install.

**These are the author's files with the author's paths.** Nothing here is parameterised.
Before they run on another machine, five lines have to change — see below.

## What is here

| File | Role |
|---|---|
| `start-radiance-qwen4.bat` | Starts the engine with no console window, waits for `/v1/models`, writes a short record. Takes `[port] [effort]`. |
| `stop-radiance-qwen4.bat` | Stops it: 5 s grace, then force. `/force` skips the grace period. |
| `status-radiance-qwen4.bat` | Prints the pid, working set, card VRAM, the API's own model state, and the last lines of the record. |
| `qwen4-unc.radiance.yaml` | Every server and model setting, with the measurements behind each choice. |
| `_seteffort.ps1` | Writes `reasoning-effort` into the YAML. Called by the start script; not meant to be run by hand. |
| `split-novel.ps1` | Splits a long Chinese book into chapter files plus an `INDEX.md`. Detects GB18030 and falls back to fixed-size parts if no chapter headings match. |
| `niah-test3.ps1` | Needle-in-a-haystack, the version that works: 27/27 at 32K–256K with probes at 10%/50%/90%. |
| `niah-test.ps1` | The earlier attempt, kept as a counter-example. It plants the probe as a narrative sentence and the model continues the prose instead of answering. Its comments say why. |
| `radiance-keepalive.ps1` | Pings the server with one completion every 5 minutes via a plain-user scheduled task. Works around driver VRAM parking (TheRock#7221) on drivers before Adrenalin 26.9.2 — idle parking ate ~7 GB of RAM per ~1.5 h here. Needs no admin; no-ops when the server is down. |
| `verify-driver.ps1` | Five-part check after a driver update: both GPUs' versions, PCI enumeration, HIP init, service startup, memory baseline logged to driver-watch.log. |
| `bench-aligned.ps1` | Prefill/decode sweep at 4K-128K in the lcz.me test shape: /tokenize-calibrated prompts, unique prefixes, 256 generated, median of N, reports `cache_n` so cache contamination is visible. |
| `bench-spec-depth.ps1` | Controlled `num-speculative-tokens` sweep (one variable, restart per depth, engine-reported depth verified). |
| `bench-queue.ps1` | Staged A/B runner (draft-hybrid, kv-resident, checkpoint-dtype): edits the YAML, restarts, reads back `/diagnostics` to confirm the switch landed, restores the shipped config in `finally` even on failure. |

The three scripts are pure ASCII on purpose: Windows PowerShell 5.1 reads a `.ps1` with no
BOM using the system ANSI code page, so CJK literals in a UTF-8 no-BOM script arrive
mangled and a regex built from them matches nothing — silently. `split-novel.ps1` writes
its CJK as `\uXXXX` escapes for that reason, and `niah-test3.ps1` does the same for its
probe and question.

## Change these five lines first

`start-radiance-qwen4.bat`, near the top:

```batch
set "ENGINE=D:\software\_brilliance_probe\build-win\hip\bin\radiance.exe"
set "RAD_HOME=D:\software\_brilliance_probe\build-win\hip\radiance_home"
set "MODEL=D:\software\models\qwen4-unc\qwen4-35b-a3b-uncensored-iq4r-v4.rad"
set "NGRAM=D:\software\models\qwen4-unc\ngram"
```

`ENGINE` and `RAD_HOME` come from a `-Flavor hip` build of this repository; `MODEL` is
the 42.7 GB `.rad` container (not in this repository), and `NGRAM` is a directory the
engine fills with the PLE table's spill files.

Then in `qwen4-unc.radiance.yaml`:

```yaml
  radiance-home: D:/software/_brilliance_probe/build-win/hip/radiance_home
  model: D:/software/models/qwen4-unc/qwen4-35b-a3b-uncensored-iq4r-v4.rad
  ngram-placement: disk=D:/software/models/qwen4-unc/ngram
```

Note the YAML uses forward slashes and the .bat uses backslashes. Both forms work; keep
them as they are so a diff against this copy stays readable.

## The settings that are not optional

Each of these stops startup outright if it is wrong, and none of them are obvious. The
reasoning is in the file comments; this is the short list.

**`HIP_VISIBLE_DEVICES=0`** — set by the start script. HIP sees the integrated GPU beside
the discrete card, and Windows divides its pinned-memory budget across every device it
sees. With both visible the process may pin 3.58 GiB, and a 300K context will not start
because the KV host mirror alone wants 3.25 GiB. Hiding the iGPU raises it to 6.88 GiB.
The desktop keeps running on the iGPU; the variable only changes what HIP enumerates.

**`ngram-warm: false`** — the PLE table is 19.07 GiB. Reading it into the OS file cache at
load exhausts a 27.8 GB machine and startup stops with `memory-low`.

**`num-speculative-tokens: 3` with `draft-window: adaptive`** — under adaptive the
number is a ceiling; the engine picks the depth per sequence from measured acceptance.
Depth 2 is the official profile's fixed suggestion and worth an A/B; on this card
adaptive-3 measured 218-226 tok/s decode. History: an earlier revision of this file
said depth 1, based on a tool-call garbage report (lcz.me/topic/3716, 2.6.0) -- that
does not reproduce on 2.8.0 (10/10 and 5/5 clean), and depth 1's speed edge over 2 was
itself a bad measurement. See README-gfx1100.md for the corrected sweep.

**`checkpoint-slots: 32`** — Qwen4 is 30 linear-attention layers plus 10 full ones, and a
linear-attention state has no KV blocks to reuse, so without a snapshot a prefix "hit"
still re-prefills from token 0. Same 65K prompt twice: TTFT 15.09 s then 0.31 s. Costs
1.94 GiB of pinned memory. Never leave it on `auto`.

**`embedding-placement` / `vision-tower-placement`: `vram`** — unset they resolve to
`auto`, which picks `ram` and pins 970 MiB + 852 MiB in host memory against the same
budget the KV mirror needs.

**`prefix-cache-mib` is absent on purpose** — it is the DRAM tier for demoted prefix
blocks, and a streamed KV group has no such tier. Setting it does nothing; the engine says
so at startup and turns the tier off. See the YAML comment.

## Usage

```batch
start-radiance-qwen4.bat                 :: port 8099, thinking level low
start-radiance-qwen4.bat 8099 none       :: no thinking
start-radiance-qwen4.bat 8099 xhigh      :: the container's own default
status-radiance-qwen4.bat
stop-radiance-qwen4.bat
stop-radiance-qwen4.bat /force
```

The thinking level must be one this container has: `none minimal low high xhigh`. There is
no `medium` — the value goes to the chat template verbatim and that template has no such
level, so the server answers 400. The script rejects it before starting.

## Two things the start script deliberately does not do

**No console window.** It uses `start "title" engine.exe` with no `cmd /c` wrapper and no
redirection, which is the only form that both returns immediately and leaves a process
that outlives the script. Three other forms were tried and each failed; they are listed in
the script's comments. The cost is that the engine's stdout has nowhere to go and Radiance
has no `--log-file`, so there is no startup log. The server's own state replaces it:

```bash
curl http://127.0.0.1:8099/v1/models      # state, VRAM, load seconds
curl http://127.0.0.1:8099/diagnostics    # every option, every finding
```

To read the engine's own output, run it in a console instead:

```batch
set HIP_VISIBLE_DEVICES=0
"%ENGINE%" --config "%CFG%"
```

**No settings on the command line.** Radiance takes `--config` and nothing else; passing
`--reasoning-effort` makes it print `radiance takes its settings from a YAML file` and
exit. That is why `_seteffort.ps1` exists — it writes the effort into the YAML. It runs as
a separate script rather than an inline PowerShell one-liner because the YAML carries UTF-8
Chinese comments and a nested one-liner inside `cmd` mangles them.

## Measured on the author's machine

RX 7900 XTX 24 GB, Ryzen 7 8845H (16 threads), 27.8 GB RAM, Windows 11 26H2.

| | |
|---|---|
| Load | 13.4 s (about 11 s of it the ngram table's disk read) |
| VRAM | 21.95 GiB |
| Pinned host memory | 6.88 GiB, of which 1.94 GiB is checkpoint slots |
| Prefill @63.6K prompt | 4,503–4,590 tok/s, TTFT 13.9–15.1 s |
| Decode @63.6K prompt | 150.2 tok/s, draft acceptance 87% |
| Repeated-prompt TTFT | 0.31 s |

Compared with the same card on Linux at a 320K context (6,343–6,661 tok/s prefill,
167–208 tok/s decode), prefill is at 69–72%. Decode at this config's ceiling is roughly
parity (218–226 tok/s adaptive here vs 208–215 there); the 150.2 row above is the older
depth-1 measurement kept for reference. Remaining gap factors: i8 KV instead of bf16 (a
context-vs-acceptance trade), the PLE table on disk rather than in RAM, and the Windows
WDDM stack (`PAL_DISABLE_SDMA=1` A/B'd neutral; driver-side overheads unquantified).
