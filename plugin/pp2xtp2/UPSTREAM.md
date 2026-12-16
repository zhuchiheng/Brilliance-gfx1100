# PP2xTP2 (hugypufy's two-stage pipeline)

- Upstream: hugypufy/radiance, branch `pp2xtp2`, https://codeberg.org/hugypufy/radiance (Apache-2.0, a
  fork of radiance).
- Base: `5872a10f` (5872a10f5f822f36c690e26bd6ddfae3dbe7b954, 2026-12-12, on Radiance v2.9.0 `acd90986`,
  the same tree as Brilliance's `v2.9.0`). Rebased from `78b84570` (on Radiance v2.6.0) on 2026-12-13
  (pm/pp2-290): every commit between the two is ported or covered, as listed below, so a later update
  diffs upstream from `5872a10f` and needs nothing older.
- History: ported from `78b84570` for Brilliance 0.4.2, keeping hugypufy's authorship on the port's
  commits; Brilliance added the Flash-Next stages afterwards.
- The nine commits from `78b84570` to `5872a10f`:
  - `d6be929d`, `ac71a053`, `acd90986`: Radiance 2.7.0, 2.8.0 and 2.9.0, which Brilliance took through
    its own upstream merges.
  - `342259a7`, the v2.9.0 merge: the prototype re-applied onto v2.9.0 (through keptn42's
    ktq-2.9.0-r0.6.6-exp-pp2xtp2 snapshot). Audited on 2026-12-13 against our tree, line by line, as the
    lines it adds over v2.9.0 that the v2.6.0 prototype did not add. One change was not yet ours and was
    taken (2026-12-13, pm/pp2-290): the first stage's early return before the head calls
    `m.calib.after_step(c, T)` first (`arch/qwen4exp_fp8/qwen4exp_fp8.cpp`, on the same line, so no line
    number moved), because v2.9.0's calibration otherwise never reaches its corpus target on stage 0 and
    never writes stage 0's Hessians. Everything else the merge carries is already here: the
    `engine_server.cpp` intake (now tagged), the `bridges.h` park and unpark, the drain before the TP
    gate's release (ours runs for both branches of the split, where `ahead` is null without one, so
    the effect is the same), and `tests/arch_fakes.h`'s `rad_event_query` (`rad_dev_last_error` is
    `tests/sched_fakes.h`'s weak one).
  - `c91e71c1` "raise PipeTokens::kDraft to 16 and relay serial drafters" (keptn42), ported by hand on
    2026-12-12 (v2026.12.x lane A1; the branch had moved to v2.9.0 and our files had diverged, so the
    patch did not apply); its lines carry `PP2XTP2: hugypufy`. Taken: `kDraft` 16, `Header::draft` and
    its layout check (`core/pipe_tokens.h`), `Engine::pipe_is_first_stage()`, and stage 0 skipping
    local draft coupling, block/traversal verify and adaptive depth (`declare_sampler`, `build_ctx`,
    `step_state_init`, `depth_rule_setup`). Not taken, already covered: the serial-drafter relay in
    `Engine::pipe_draft_step`. Brilliance's own `b2a6caa41` relays whatever chain the scheduler
    published (`Scheduler::copy_draft_chain`), serial or block, and refuses a chain longer than
    `kDraft` just as upstream's new check does. The `arch_fakes.h` stubs were already ours. Upstream's
    `sched_test` case (a POSIX file path) is `pipe_link_test`'s
    `the_token_relay_carries_15_block_drafts_...` on the Windows section.
  - `f66eebb3` "keep batch split enabled on stage 0 with stage-1 draft head" (keptn42), taken whole on
    2026-12-12: `Config::pipe_remote_drafter`, the probe in `Engine::serve`, the scheduler's lookup gate
    and `pipelining_`, with its `sched_test` case. In Brilliance it is a no-op for the shipped profiles:
    `qwen4exp_fp8` declares the drafter on both stages, so stage 0's program has a draft depth and the
    probe never runs. It matters for an architecture that leaves the drafter to the last stage, as
    upstream's prototype does.
  - `6c6d8187` (`layer_hi = -1` read literally as "no layer"): covered. Brilliance's own fix of the same
    bug has been in `arch/qwen4exp_fp8/qwen4exp_fp8.cpp` since the port (the owned-layer loop reads
    `layer_hi < 0` as the whole model).
  - `5872a10f` (TODO.md): nothing to take.
- What `c91e71c1`'s layout change means on Windows: `PipeTokens::Out` grows from 44 to 76 bytes, so the
  token section (`Local\Brilliance-pipe-<job>-tok`) grows from about 0.72 to 1.25 MB. It is sized from
  `sizeof(Header)`, `sizeof(Rec)` and `sizeof(Plan)`. No constant or `static_assert` depends on it, and
  the proxy and launcher never read it. Both stages must run the same build, as before: `serve-pipe.ps1`
  starts both from one `radiance.exe`, and a stage built before this pick is refused at open ("holds
  another layout"). That refusal works one way only: an old build reading a new section checks just
  magic, ring and max.
- Newest upstream seen (2026-12-13): `5872a10f`, the base.
- Update steps: win/PLUGINS.md section 7 (and 2.4).
- User docs: REFERENCE.md (`tools\serve-pipe.ps1`) and win/SUPPORT.md (the pipeline profiles).

## File map

Every file `5872a10f` changes against v2.9.0 (`git diff acd90986 5872a10f`), upstream path -> path here:

| Upstream (`5872a10f`) | Here | How |
|---|---|---|
| `arch/common/rad_pipe_relay.h` | `arch/common/rad_pipe_relay.h` | hugypufy's, whole file; its OS half is replaced on Windows by `arch/common/rad_pipe_link.h` |
| `arch/qwen4exp_fp8/qwen4exp_fp8.cpp` | the same | three-way merged blocks |
| `core/engine.cpp`, `core/engine.h`, `core/engine_bringup.cpp`, `core/engine_draft.cpp`, `core/engine_server.cpp` | the same | three-way merged blocks |
| `core/mem/prefix.cpp`, `core/mem/prefix.h` | the same | three-way merged blocks |
| `core/pipe_tokens.h` | `core/pipe_tokens.h` | hugypufy's, whole file, its storage on the named section |
| `core/rad_core.h` | the same | `Config::pipe_remote_drafter` |
| `core/runtime/issue.cpp` | the same | three-way merged blocks |
| `core/sched/batch.h`, `core/sched/mem_iface.h`, `core/sched/scheduler.cpp`, `core/sched/scheduler.h` | the same | three-way merged blocks |
| `core/server/bridges.h` | the same | park and unpark (upstream's `adapters.h` before Radiance 2.8) |
| `tests/arch_fakes.h` | the same | `rad_event_query` here; `rad_dev_last_error` is `tests/sched_fakes.h`'s |
| `tests/sched_test.cpp` | the same | the pipeline cases; the token relay's case is `tests/pipe_link_test.cpp` |
| `TODO.md` | not taken | upstream's own notes |

## Why this folder holds no code

PP2xTP2 is an engine fork, not a plugin: it changes the engine, the scheduler and the device layer,
which no Radiance plugin type can carry. Its code stays at hugypufy's own paths, so each update is a
three-way merge of the files below. This folder holds only this record.

## Static topology contract

This is a build-time extension with a per-process launch choice, not a home or DLL selector.
The engine owns intake and draft decisions, the scheduler owns the common piece plan, the
architecture owns layer placement and row shape, and the device layer maps the shared rows.
Keep these decisions together when reviewing a fork update. GPU-RAID0 is external to this path.

- Without `RADIANCE_PIPE_STAGE`, ordinary Qwen4-Exp owns every layer. A profile marked
  `RADIANCE_PIPE_REQUIRED=1` instead refuses to run without a stage. The experimental Flash-Next
  and Qwen4-35B `pp2tp2` profiles each select TP2, with cuts 24 and 20 respectively.
- `win/tools/serve-pipe.ps1` starts `0/2` on `-First` (port + 1) and `1/2` on `-Last` (port + 2)
  with one `BRILLIANCE_PIPE_JOB` and the same build. Each ordered pair supplies local ranks 0 and 1;
  these are not four global tensor ranks. Use disjoint pairs. No process-per-card, chunk slicing
  or host prefix cache: independently scheduled pieces would disagree.
- Both stages need the same model and `RADIANCE_PIPE_CUT` (default half the layers, rounded down).
  Stage 0 owns `[0, cut)` and stage 1 `[cut, n_layer)`. An explicit cut must be in `1..n_layer-1`;
  with DFlash2 it cannot exceed the earliest tapped layer plus one.
- Stage 0 rank 0 publishes each wide row; every stage 1 rank reads it. Set `RADIANCE_PIPE_RING`
  alike (default 4, range 2..16). `arch/common/rad_pipe_relay.h` checks the section magic, ring,
  bytes per row (`hc * n_embd` elements of the activation type), `max_tok` rows and aligned slot
  bytes. These checks do not establish model or cut equality. Sizing probes never open the slots.
- `tests/arch_test.cpp`'s `pp2xtp2_sizing_*` cases check ownership and input refusals without a
  device. `pipe_link_test` covers section mismatch and token relay; `sched_test` covers the
  remote drafter. `pipe_proxy_test` and `rank_report_test` cover Windows proxy and rank reporting.

## Finding the code: `PP2XTP2` tags

Every block of the port in a shared file carries a `PP2XTP2` tag, so one grep finds them:

    git grep -n PP2XTP2 -- core arch abi win/device

- `// PP2XTP2: hugypufy` or `// PP2XTP2: Brilliance` at the end of the block's first code line, or
  `/* PP2XTP2 (<origin>): ... */` inside a comment already on that line. Origin: hugypufy for lines from
  hugypufy's port, Brilliance for the Windows changes and later fixes.
- Whole files carry `PP2XTP2 (<origin>), whole file` in their first comment line.
- The tags only ever end a line or sit inside a comment: no line was added, so `__LINE__` and every
  line number are unchanged. Tags were placed from `git blame` of the port's commits (2026-12-12); a
  block rewritten since by other work, or one with no safe line, may lack one. `core/engine_server.cpp`'s
  intake was tagged on 2026-12-13.

## Three-way merge list

| File | Origin | Tags |
|---|---|---|
| `core/engine.cpp`, `core/engine.h`, `core/engine_bringup.cpp`, `core/engine_draft.cpp`, `core/engine_server.cpp` | hugypufy (relay, mirror, sibling steps, `pipe_role`, the mirror's intake, keptn42's `pipe_is_first_stage` and stage-0 draft skips, `pipe_remote_drafter` probe) and Brilliance (watch, refusals, states) | 26, 6, 3, 2, 1 |
| `core/pipe_tokens.h` | hugypufy, whole file (keptn42's `kDraft` 16 and `Header::draft` from `c91e71c1`) | 1 |
| `core/sched/scheduler.cpp`, `scheduler.h`, `batch.h`, `mem_iface.h`, `core/rad_core.h` (`Config::pipe_remote_drafter`) | hugypufy (the batch split, keptn42's remote-drafter gate); Brilliance (draft chains) | 48, 7, 2, 2, 1 |
| `core/mem/prefix.cpp`, `prefix.h` | hugypufy | 2, 1 |
| `core/runtime/issue.cpp` | hugypufy | 3 |
| `core/server/bridges.h` (upstream's `core/server/adapters.h`, split by Radiance 2.8) | hugypufy (park and unpark), Brilliance (prep) | 7 |
| `arch/common/rad_pipe_relay.h` | hugypufy, whole file, at upstream's path | 1 |
| `arch/qwen4exp_fp8/qwen4exp_fp8.cpp` | hugypufy (stages, row hand-off, the stage-0 calibration step from `342259a7`), Brilliance | 17 |
| `arch/common/rad_pipe_link.h` | Brilliance, whole file (named sections, ABORT word, doorbells, bounded waits) | 1 |
| `core/pipe_link.cpp`, `arch/qwen4exp_fp8/pipe_link_impl.cpp` | Brilliance (each the OS half of rad_pipe_link.h) | 1, 1 |
| `abi/rad_device.h` (`rad_dev_map_shared`), `core/device/device.h`, `core/device/dispatch.cpp`, `win/device/hipnative.cpp` | Brilliance (the rows section registered with HIP) | 1, 1, 1, 2 |
| `arch/qwen4exp_fp8/CMakeLists.txt` | Brilliance (pipe_link_impl.cpp) | none (CMake) |
| `tests/pipe_link_test.cpp`, `tests/sched_test.cpp` (pipeline cases), `tests/arch_fakes.h` | Brilliance and hugypufy (keptn42's 16-draft and remote-drafter cases) | none (tests) |
| `win/tools/serve-pipe.ps1`, `win/tools/pipe_proxy.py`, `win/tests/pipe_proxy_test.py` | Brilliance (launcher, proxy) | none |
| `win/profiles/experimental/*pp2tp2*.yaml` | Brilliance | none |

## Windows changes, in short

- Named pagefile-backed sections (`Local\Brilliance-pipe-<job>-{ctl,rows,tok}`) in place of `/dev/shm`.
- The rows section is registered with HIP through the additive export `rad_dev_map_shared`.
- A short spin, then auto-reset doorbells, in place of 30 µs sleeps.
- An ABORT word, process and heartbeat checks, and bounded mirror waits (`RADIANCE_PIPE_WAIT_S`).
- Refusals before anything loads: PPC-1, `--chunk-slices`, a stage count other than 2, a pipeline
  profile without a stage.
- The proxy and launcher (`tools\pipe_proxy.py`, `tools\serve-pipe.ps1` in the package).
