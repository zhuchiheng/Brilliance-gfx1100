# Memory on Windows

How Brilliance uses a card's memory, pinned (page-locked) host memory, ordinary RAM and the drive on
Windows, what limits each one, and how to size a machine for the shipped profiles. The figures were
measured on the test machine: four Radeon AI PRO R9700s, about 125.5 GiB of RAM, Adrenalin 26.11.2,
Windows 11.

## 1. In short

Start with the recommended profile for your model and GPU count. To understand
its memory use, answer three questions in order.

1. **Where do the weights fit?** The [weight tiers](#2-where-a-models-weights-can-live)
   determine whether a GPU reads a weight locally, across PCIe or through a staging buffer.
2. **Can the hot experts change?** [Dynamic promotion](#how-experts-move-during-a-session)
   lets the engine keep frequently used experts in VRAM. It works with pinned RAM alone.
3. **Can Windows pin enough memory?** [One process per card](#4-one-process-a-card)
   can raise the pin limit. It still needs enough physical RAM and
   [Windows commit](#windows-commit-and-the-page-file).

Run `.\serve.ps1 <profile> -Advise` with the GPUs you intend to use. The report
estimates fit. The [running server](#how-to-read-the-evidence) shows actual movement.

| Limit | On the test machine | Where it comes from |
|---|---|---|
| Windows' shared-memory budget | 99.67 GiB a card, a process | Windows (WDDM), from installed RAM |
| What one process may pin | 97.67 / 47.83 / 22.92 GiB with 1 / 2 / 4 cards visible | the budget / visible cards, less 2 GiB |
| What one process a card may pin | 97.67 GiB a rank; the job at most its pin limit | one card's budget less 2 GiB; `ppc-pin-limit-gib` only lowers it |
| RAM left available | at least 6 GiB | the engine's own floor |

- **A process is charged once for every visible card, for every GiB it pins.** That is why a
  four-card process gets about 22.92 GiB here. Divide 99.67 GiB by four, then subtract the 2 GiB safety margin.
- **Separate processes each get their own budget.** Four one-card processes pinned 24 GiB each
  (96 GiB in all); only free RAM stopped them. One process a card (section 4) serves a model that way.
- **Start independent servers one at a time.** During a GPU model load Brilliance reserves
  startup across Windows sessions. If another server is loading, retry after it finishes.
  The new plan then sees the first server's RAM use. Both can serve together if they fit.
  Leave room for later cache growth. Older binaries and other applications do not participate.
- **Crossing the limit is not refused by Windows.** The pin succeeds and the next GPU operation
  fails (`hipError 719: unspecified launch failure`) or hangs. Brilliance refuses a pin past the
  limit, with a 2 GiB margin, for that reason. After a 719, stop using the cards, save your work and
  reboot.
- **`BRILLIANCE_PIN_LIMIT_GIB` can only lower the limit.** A larger value is clamped with a warning.
- **A limit of 0 means nothing can be pinned.** With many cards visible on a machine with little RAM, the
  budget over the cards can leave nothing above the margin. The server then says so at start and refuses
  a pinned pool, by name, before it loads the weights: use `host-pool-mib: 0` or hide the cards it
  doesn't use.
- **The 6 GiB is Windows' "Available" RAM** after everything is loaded (Windows, your apps, the
  server). Pinned memory never counts as available. The engine refuses a plan whose projected peak
  would leave less, before it pins anything (`--host-headroom-mib` can only raise the floor).
- **The startup report has the real numbers** for your machine: "this process may pin ...", each
  card's VRAM budget, and a line a rank giving where its experts are (VRAM, pinned pool, RAM store,
  drive).

## 2. Where a model's weights can live

For a mixture-of-experts model, the router selects a small set of experts
for each token at each routed layer. An expert is a group of weights. Its
location determines how the GPU gets those weights when the router asks
for them. Frequently selected experts are called **hot**.

| Where the expert lives | How the GPU uses it | What limits it |
|---|---|---|
| GPU memory (VRAM) | The GPU reads the weights locally. | Room left after the rest of the model, context cache, working buffers and reserves. |
| Pinned system RAM | The GPU can read the weights in place across PCIe. They can also be copied into VRAM. | `host-pool-mib` and the Windows pin budget. |
| Ordinary system RAM | Brilliance copies selected weights through small pinned buffers to the GPU. | `expert-ram-mib` and available RAM. |
| Model file | Brilliance reads missing weights from the file and stages them for the GPU. A blocking read delays the request. | `weights-disk-tier`, the file cache and storage speed. |

**Expert streaming** here means bringing weights from ordinary RAM or the
model file as needed. A direct GPU read from pinned RAM also uses PCIe,
but it skips the copy from ordinary RAM into a pinned buffer. A pinned
pool can therefore speed up decode even when PCIe bandwidth still matters.

### How experts move during a session

Consider a model that uses more expert weights than its GPUs can hold.

1. **Load.** The planner fills the available GPU space. An `expert-profile`
   can give priority to experts used most often in earlier decode runs.
   This is a starting estimate. `expert-pin-top` protects the hottest
   qualifying experts that already fit in VRAM.
2. **Read the prompt.** A large prompt can use many experts in a layer.
   The prefill stager can copy the next layer's pooled weights to a
   temporary GPU buffer. The buffer gets reused as the prompt advances.
   By default, routing during prefill also contributes to the usage history
   the engine uses to decide which experts to promote.
3. **Generate tokens.** Suppose an expert in pinned RAM keeps getting
   selected. With dynamic placement, the engine can **promote** it into
   VRAM for reuse. To make room, it can **demote** a colder expert.
   This can happen within one reply. The engine uses recent routing
   history and limits how quickly it swaps experts.
4. **Make room for more context.** Experts can borrow unused space from
   the key/value (KV) cache and the working memory used for activations.
   When a longer conversation or another request needs that space, the
   engine takes it back. A promotion need not last for the whole session.

With `deterministic: false`, the default, the engine can move eligible
experts. If all routed experts already fit, there may be nothing to move.
With `deterministic: true`, the initial placements stay fixed and experts
cannot borrow idle space. `prefill-stage: on` still allows temporary copies
for long prompts. Both modes can use a pinned pool or stream overflow.
Neither guarantees identical text across different batches or draft settings.

**When does promotion help?** Repeated use saves transfers once a hot
expert is on the GPU. The benefit can disappear if the workload keeps
changing or moving experts forces more reads from the file. With the
file tier enabled, the engine can free a pinned slot by dropping a cold
expert whose weights it can recover from the file. That expert can cost
a blocking read the next time the router selects it.

### How the pinned pool is read

Short prompts and decode can read pinned weights directly. Longer prompts
may benefit from staging them ahead of each layer. On Windows, native HIP
can also speed up direct reads from a fixed, read-only expert pool with
`host-pool-noncoherent: on` (the default). This requires fixed placement,
no file-backed weights or expert RAM store, and `copyless-residents: false`.
The startup line `host pool:` shows the allocation. Brilliance keeps dynamic
pools and GPU-written buffers coherent.

### How to read the evidence

| Where to look | What it tells you |
|---|---|
| Startup, `routed experts` on each rank | Actual starting amounts in VRAM, pinned pool, RAM store and drive. Check every GPU. `drive 0 B` at load does not guarantee zero reads later if the file tier is enabled. |
| Startup, `heat engine: ... movable units` | The placement engine has candidates. It may leave them alone. `placement is static` means the profile fixed their locations. |
| Startup, `slots can be lent` | Potential space for experts. A slot is room for an expert unit. The actual loan can be smaller or zero. |
| During serving, `/stats` under `experts.per_rank` | Compare two samples. Rising `promotions` and `demotions` show moves. `lent_bytes` shows current borrowing. `loan_recalls_kv` and `loan_recalls_arena` count recalls. Retry if `fresh` is false. |
| Shutdown, `file tier: ... demand reads` | Reads that blocked work. Their byte count measures logical reads. Windows can serve some from its file cache. |

The `experts` object appears for models with routed experts. The
`readmits` count shows how often a previously demoted expert returned.
If it rises quickly, check whether the moves are saving time.

A high promotion count alone says little about speed. Compare the same
prompts with each setting, including the first request and later requests.
Check time to first token, decode tokens per second and time to finish.
Keep context, drafting, concurrency and cache conditions the same.

### When other programs use VRAM

Windows can attribute the same GPU allocation to several processes. The log lists the
individual charges for diagnosis. When Windows supplies a valid dedicated-memory total for
the same adapter and sample, Brilliance bounds the charge for other processes by that total
less the engine's own use, with 64 MiB for sampling differences. Missing or inconsistent
readings retain the conservative per-process check. Driver and display reserves still apply.

When other programs leave too little VRAM on a single card, eligible Qwen4 and Inkling models
can use the file tier for experts that overflow the pinned pool. Brilliance tries to keep all
of that overflow in ordinary RAM if at least 6 GiB will stay free. If memory runs short before
the store is filled, Brilliance uses the drive instead. Experts evicted from the pinned pool
can still cause disk reads. An explicit `expert-ram-mib` takes precedence, including zero to
skip the store.

### Media and checkpoint limits

The checkpoint reader allows up to 256 MiB per ONNX initializer and 512 MiB across
all ONNX sidecars in a checkpoint, measured after decoding. It skips a file over
either limit and logs a warning. A plugin that needs those tensors cannot use it.
These limits do not apply to the main safetensors weights.

Media requests share two allowances per process. The decoder reserves up to 4 GiB in
total, based on estimated working sizes. Prepared chat media, filter images and
transcription samples share another 8 GiB. These are accounting limits, not a cap on
total process memory. When busy, a decode can wait up to 60 seconds before HTTP 429.
Reduce the input if one decode exceeds its entire allowance.

One input video can use up to 216,000 frames, 274,877,906,944 decoded pixels,
3,456,000 packets across the counting and decoding passes, and 2 GiB of sampled RGB
frames. The first limit reached applies. Trim or downsample a clip that exceeds one.

## 3. The budget Windows gives pinned memory

- **The budget.** Each card has a "shared GPU memory" budget that Windows sets from installed RAM;
  Task Manager shows it per GPU. Brilliance reads it per card and, if no adapter answers, uses
  WDDM's rule: `min(0.8 x RAM, max(RAM - 16 GiB, RAM / 2))`. That is 99.67 GiB a card on the test
  machine, and was 153 GiB on a 192 GB machine.
- **What Windows states is a little under that rule.** On two machines the budget the cards reported
  was about 0.75 GiB below it: 99.67 against 100.42 GiB on the test machine, and 15.20 against 15.95 GiB
  on a PC with 31.9 GiB of usable RAM (issue #23). A load also keeps 1 GiB of the process's limit for
  its staging windows. So on a 32 GB PC (31.1-31.9 GiB usable) one process with one card can plan
  about 11.8-12.2 GiB of pinned pools, prefix cache and checkpoints; the `-16g` profiles stay at least
  0.75 GiB under the low end.
- **Every visible card is charged the whole pin**, whichever card was current when it was made, so a
  process with N cards visible reaches the budget at budget / N.
- **A process should see only the cards it serves.** Brilliance hides the integrated GPU and the
  cards you did not choose from HIP (`serve.ps1 -Bus` sets `HIP_VISIBLE_DEVICES`); showing the
  integrated GPU once cut a two-card process from 50 GiB to 32.
- **Measured** (pinning in steps, with a GPU copy after each):

  | Configuration | Pinned cleanly | Then |
  |---|---|---|
  | 1 process, 4 cards | to 22.92 GiB (the limit) | the edge predicted at 24.9 GiB |
  | 1 process, 2 cards | to 49.75 GiB, past the 47.83 limit | the pin to 50.00 succeeded and the next copy failed with 719 |
  | 1 process, 1 card | to 97.67 GiB | the limit |
  | 2 processes, 1 card each | 48 + 48 GiB | stopped by free RAM |
  | 4 processes, 1 card each | 4 x 24 GiB | stopped by free RAM |

- **The HIP runtime does not change it:** two runtime versions (10.0.3684.0 and 10.0.3686.0)
  behaved the same.
- **Older drivers:** the PRO driver and Adrenalin 26.5.1-26.9.1 moved an idle card's VRAM into
  system RAM about 10 s after its last work (ROCm/TheRock#7221). Adrenalin 26.9.2 and later fixed
  that, which is why Brilliance asks for a current Adrenalin. It is unrelated to the pin limit.

### Reading a host memory refusal

The planner, process-per-card advisor, Fleet and the live pin check use one Windows budget.
Zero means no room. A missing reading is not proof of room. A live pin without a shared-memory
budget logs a warning and still checks Available and any applicable limits. The plan counts the
pinned staging a step needs (and a media model's host copies) before the pools and checkpoints,
once for the largest card in the process rather than once per card.

- `proc-cap` or `pin-override`: lower `host-pool-mib` or hide unused cards. An override can only
  reduce the process cap. `job-limit` means the ranks together exceed their pin allowance.
- `host-floor` or `physical-now`: free RAM or shrink the load. The former protects the planning
  floor (at least 6 GiB; Fleet keeps 8 GiB); the latter checks physical RAM again at pin time.
- `commit`: check system commit headroom. `job-object`: check the memory limit of the program
  that started the server. An unavailable private-commit reading is not an out-of-memory result.
- `unknown-ram` or `unknown-budget`: Windows did not supply enough information to confirm a fit.
  Check memory reporting. For `no-devices`, check the selected buses and which GPUs are visible.
- If the refusal names host memory, check Available RAM, commit and the pin
  budget first. When VRAM runs short, the log can also identify applications
  using the serving cards. Closing them can make more room for GPU weights.

### Windows commit and the page file

Check **Task Manager → Performance → Memory → Committed** before loading a
large model. The second figure minus the first is the remaining system commit.
The page file raises the limit even if Windows has written nothing to it.
Error 1455 means Windows could not commit memory. A failed pinned staging
allocation can also mean that too little physical RAM was available.

With one process per card, compare the log's `planned Windows commit` across
all ranks with the available commit. Ordinary HIP device pools can count
alongside pinned RAM. For example, a four-card Flash load used 123.40 GiB
pinned and 29.95 GiB per card. The observed increase was about 243 GB.
Do not add the device pools again if the plan already includes them.
Leave room for transient allocations and other programs. A plan cannot
reserve that room.

Close other applications or reduce context and concurrency. If commit
is the constraint, check that the page file can grow and its drive has
free space. Increasing it cannot raise a pin limit or replace RAM.

## 4. One process a card

Windows limits pinned memory per process according to the number of GPUs
the process can see. **One process per card (PPC)** gives each GPU a worker
that sees only that card. Each worker gets the single-card limit. They still
share one machine's RAM and commit budget.

PPC can make a larger pinned pool possible. It leaves the configured pool
sizes alone. When the same weights fit in the same tiers either way, adding
processes may make little difference to speed.

Each worker manages the routed experts assigned to its GPU. A promotion
moves one of those experts into that GPU's VRAM. The assignment stays
the same in a single process. PPC explicitly shares some buffers, such
as communication buffers and a RAM n-gram table, across workers.
Each worker that registers a shared buffer uses part of its pin budget
even though the bytes occupy physical RAM once.

### Select the layout

- Leave `process-per-card: auto` under `server:` to use one process when
  it can pin the requested memory and PPC when needed and supported.
- Set `true` to request PPC or `false` for a single process. For one launch,
  `-Ppc` or `BRILLIANCE_PPC=1` requests PPC. `BRILLIANCE_PPC=0` keeps one process.
- Run `.\serve.ps1 <profile> -Check` for the machine limits. Use `-Advise`
  separately to compare the model's plans on the selected cards. It favors
  less file-backed overflow, then less total unpinned overflow, among plans
  that fit. Review any suggested changes and run it again after editing.
- Check `engine.process_per_card` in `/server_info` or the startup log to
  confirm the layout. See "One process a card" in `SUPPORT.md` for limits.

### Choose where overflow goes

Both process layouts use the same model settings. The pinned pool
(`host-pool-mib`) and ordinary RAM store (`expert-ram-mib`) are totals
in MiB, divided among the ranks.

| Goal | Settings under the model | Trade-off |
|---|---|---|
| Keep routed experts in VRAM or pinned RAM | `weights-disk-tier: false` and `expert-ram-mib: 0` | Loading fails if the pinned pool is too small. |
| Use ordinary RAM for overflow | `weights-disk-tier: true` and a positive `expert-ram-mib` | Copies pass through pinned buffers. Experts beyond the store can come from the file. |
| Allow file reads without an ordinary RAM store | `weights-disk-tier: true` and `expert-ram-mib: 0` | Uses less RAM but can make generation much slower. |

### Examples from shipped profiles

| Profile | Where the routed experts live | What can change while serving |
|---|---|---|
| NemoChonk Nano KTQ Next M382 on two or four cards | All in VRAM. Both profiles keep the vision tower in host RAM. The two-card profile also sets `embedding-placement: ram`. | No off-card experts to promote. |
| `deepseek41-4card-pearcenator-v2` | VRAM and 32 GiB of pinned RAM across four workers. The n-gram table uses disk. | Experts can move between VRAM and pinned RAM. |
| DeepSeek 1214 V2 concurrent text, `-equal` and `-uneven` | The same 32 GiB pool across four workers with the vision encoder in pinned RAM. | Expert counts per rank stay fixed. Each worker can promote busy experts to VRAM and demote cooler ones. |
| `deepseek41-2card` | VRAM, a 40 GiB pinned pool, up to 24 GiB of ordinary RAM and file fallback. | Dynamic promotion and streaming can both occur. |
| Pruned NemoChonk Flash on four cards | VRAM and a pinned pool of 54 GiB for GPTQ or 52 GiB for IQ3R-S. | Both profiles allow promotion without streaming from ordinary RAM or the file. |
| `glm53-flash-4card` in Sandbox or standalone | VRAM, an 18 GiB pinned pool and up to 40 GiB of ordinary RAM. | Placement stays fixed to avoid evicting pooled experts to the file tier. Prefill can stage temporary copies. |

Two other GLM 5.3 profiles keep placement fixed. `glm53-flash-4card-ppc`
favors time to first token and `glm53-flash-4card-ppc-decode-mtp` favors
total request time. `glm53-flash-4card-ppc-decode` uses dynamic placement
for sustained decode.

### Check the job budget

Each worker must fit its own pin limit. The job also checks the sum of
the workers' pins against what Windows can supply. `server.ppc-pin-limit-gib`
and `BRILLIANCE_PPC_PIN_LIMIT_GIB` can only lower that maximum. The lower
value wins.

The host peak includes the pools, other pins, ordinary RAM store, loading
costs and allowances of 8 GiB for the leader and 2 GiB per follower.
On the first load, the calculation credits memory already used from those
allowances. A later load can have less room. The job checks that at least
6 GiB will remain available, then checks again at pin time. A refusal can
name the largest equal pool that fits per rank. Check whether a figure is
per rank or total before using it in YAML.

### Measured (the test machine, all four cards at -20% board power, -50 mV, VRAM at 2518 MHz)

These historical results illustrate the cost of staging. The profile names identify the
layouts used for those measurements. Shipped settings have since changed.

ERNIE-5.5-Flash-Preview at four cards, 16K x 1; decode over 8 greedy prompts, raw prefill at 2K
and 8K; each layout measured twice after one boot:

| Layout | Profile | Decode tok/s | Prefill 2K / 8K tok/s |
|---|---|---|---|
| one process, stager off | `ernie55-4card` (18 GiB pool, 48 GiB RAM store, drive tier) | 18.57-18.66 | 463-465 / 467-469 |
| one process, stager on | `ernie55-4card` | 18.45-18.53 | 753 / 761 |
| one a card, every expert pinned, stager off | (`ernie55-4card-ppc` before the stager) | 27.52 | 347 / 353 |
| one a card, every expert pinned, stager on | `ernie55-4card-ppc` | 26.81 | 1,048-1,054 / 1,021-1,032 |

- Greedy text and log-probabilities were bit-equal between one process and one a card.
- The one-a-card job pins 65.54 GiB; its peak is 79.54 GiB; the lowest Available seen while it
  served was 36.2 GiB.

Historical DeepSeek 1017 measurements on two cards with ROCm 10.2. The former
64 GiB pinned layout below predates the 1214 profiles in section 4.

| Layout | Profile | Decode tok/s | Prefill 2K / 3.5K tok/s |
|---|---|---|---|
| one process (20 GiB pool a card, about 9 GiB a card in RAM) | `deepseek41-2card-oneproc` | 23.8 | 148 / 143 |
| one a card, every off-card expert pinned, stager off | - | 29.4 | 141 / 139 |
| the same, stager on | `deepseek41-2card` | 27.3 | 1,512 / 1,327 |
| one a card, stager off, every pin non-coherent (diagnostic) | - | 35.7 | 413 / 406 |

The last row used `BRILLIANCE_PINNED_COHERENT=0`, which makes every pin non-coherent, the buffers
the cards write included. It is a diagnostic, not a setting to serve with; `host-pool-noncoherent`
(section 2) is the safe form of it. Linux on the same machine measured 38.7 tok/s decode and
420 tok/s prefill at 2K for the stager-off layout.

## 5. Sizing: RAM and cards

What one process may pin (the budget / cards, less 2 GiB), with the budget from WDDM's rule. Across
several one-card processes the total is set by RAM instead: about RAM, less about 14 GiB for Windows,
less the 6 GiB floor. Your startup report has the real numbers.

| RAM | Budget a card | One process at 1 / 2 / 4 cards | One process a card, in all |
|---|---|---|---|
| 32 GB | about 15 GiB | 13 / 5.5 / 1.7 GiB | about 12 GiB |
| 64 GB | about 48 GiB | 46 / 22 / 10 GiB | about 44 GiB |
| 96 GB | about 77 GiB | 75 / 36 / 17 GiB | about 76 GiB |
| 128 GB | about 100 GiB | 98 / 48 / 23 GiB | about 106 GiB |
| 256 GB | about 205 GiB | 203 / 100 / 49 GiB | about 236 GiB |

- **32 GB:** serve models that fit on the cards (one-card profiles, small mixture-of-experts models
  in VRAM). Host pools and RAM stores barely fit; avoid the big Flash models.
- **64 GB:** two-card models that fit in VRAM run well; a modest pinned pool (up to about 20 GiB at
  two cards) is possible. The big Flash models will read much from the drive.
- **96 GB:** four-card models get about 17 GiB pinned in one process; use hot-first expert profiles
  so the pinned room holds the busiest experts.
- **128 GB (the test machine):** one process with four visible cards can pin about 23 GiB.
  PPC raises the combined limit, but a large context, several concurrent requests or
  other programs can still prevent a load. Check Available RAM and commit first.
- **256 GB:** one process at two cards can pin about 100 GiB; one process a card lets the big Flash
  models keep nearly every expert pinned.
- **Cards:** with one card the whole budget is one process's and the card's VRAM is the limit; with
  two, half the budget a process (prefer the pair on the widest PCIe links); with four, a quarter,
  where hot-first profiles and one process a card are what make the big models fast.
- **Close games and other GPU applications** before loading a big model: they hold VRAM, and a game
  on one card once stalled a server's card listing.

## 6. Settings

See "Expert placement on Windows" in `REFERENCE.md` for a YAML example,
the controls for each tier and how to verify a change. The setting tables
also cover `BRILLIANCE_PIN_LIMIT_GIB` and `BRILLIANCE_PPC_PIN_LIMIT_GIB`.
