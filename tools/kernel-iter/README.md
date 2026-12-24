# tools/kernel-iter -- Engine Tuning Kit, ported to this repo

The kernel fast-iteration loop from Strata-rdna3 #46 (`1314521gjy/engine-tuning-kit`,
`skills/kernel-iteration/SKILL.md`), adapted to Radiance's probe / `rad-kbench` / A-B workflow on
gfx1100. It is the "sharpen the axe" treasure: it makes every future kernel hunt faster at the
screening stage, by decoupling *screening* from *compiling the engine*.

## What it is

- `screen.py` -- the two-stage screen. Reads JSONL visit records, groups by arm, applies the rules
  without loosening them: fast screen only drops (non-bitwise / <3 stable / median ratio >1.02);
  slow screen needs bitwise + >=3 stable + median <1.0 + >=3 robust wins + paired sign rate >=0.55;
  stall >10% marks NOISY, >20% PAUSE (PAUSE outranks any verdict). Emits a verdict JSON.
- `measure.py` -- runs a probe binary `--reps` times and turns its protocol output into the JSONL
  `screen.py` eats. The probe does the timing and ABBA interleaving (single-process multi-arm);
  measure.py only parses the lines and keeps the probe's own visit number when it prints one.
- `config.example.json` -- the probe path + compile command + screen regex for this repo. Copy to
  `config.json` and fill in.

## The loop

```
candidate generation / mutation
  -> build the probe (one hipcc invocation today; TU-cached shard compile is a TODO)
  -> measure.py runs it N visits  -> visits.jsonl
  -> screen.py visits.jsonl       -> verdict.json   (fast drop, then slow gate)
  -> champion goes back into the engine for a real-path + quality gate
  -> ledger.jsonl gets the round
```

## Protocol a probe must emit

One line per visit per arm, so measure.py's default regex matches:

```
VISIT arm=<name> visit=<n> us=<cand_us> base_us=<base_us> cand_p10_us=<p10> base_p10_us=<bp10>
      cand_p90_us=<p90> base_p90_us=<bp90> exact=<0|1> stall=<0..1>
```

- `visit` -- the probe's own visit number when it loops visits itself; measure.py keeps it and
  screen.py pairs the two arms by it (a stalled visit filtered from one arm must not misalign the other).
- `us` / `base_us` -- candidate and baseline microseconds on the SAME input (the probe interleaves
  them A/B/B/A within one process; weights and routing load once).
- `cand_p10_us` / `base_p10_us` and `cand_p90_us` / `base_p90_us` -- the p10 and p90 of each, timed
  per launch inside the visit; the robust-win count needs the candidate's p90 against the baseline's p10.
- `exact` -- 1 when the candidate's output is bitwise-identical to the baseline's (the hard gate;
  a 1-ulp drift that allclose would pass still fails here).
- `stall` -- the fraction of the visit lost to stall/preempt; >0.10 NOISY, >0.20 PAUSE.

## Adaptation notes (HIP / gfx1100)

- The kit's compile-sharding win (4.2x, `-j6` 34.8 -> 8.3 s) is a CUDA/nvcc number. On HIP/clang the
  probe is one `hipcc --offload-arch=gfx1100` call; the screening speedup here comes from
  single-process multi-arm + the two-stage screen, not from compile sharding. Measure before claiming
  the 2,170-candidate/hour figure on this card.
- The four guards and the positive/negative controls carry over unchanged: poison 0xFF, unwritten/
  NaN=0, repeat determinism, ulp-level positive control; every search carries a positive control
  (expected stable win) and a negative control (expected no-diff / rejected).
- This kit does NOT replace `rad-kbench` (the 417/417 correctness gate) or `det-check.ps1` (the
  E7E46DAD1DEA982B output-hash gate). It sits in front of them: screen cheaply, then pay for one
  engine build + the three-step verification on the champion.

## Status

Written and reviewed 2026-12-24. The two first-round probes are
`deploy/windows-launchers/probe/kernel_iter_probe.hip` (the permlanex16 pin, section 330) and
`deploy/windows-launchers/probe/lptune_edit_probe.hip` (LPTune's recurrent-state edit: correctness and
cost). Neither has been compiled or run yet (the engine held the card), so this is reviewed source,
not a measurement; the first run is what turns a verdict into a number.

The pin question itself is already closed, and `kernel_iter_probe.hip` does not reopen it: section 330
ran `deploy/windows-launchers/probe/wsum_pin_probe.hip` (commit `225c3a3`, exe 2026-12-23 13:24) on
this box's clang 24.0.0git / ROCm 10.2.0 and all four cells -- last/first step, pinned/unpinned -- came
out `max_rel=0.000e+00 bad=0/4096 OK`. Strata #45's sinking was a clang 20 (ROCm 7.1.1) behaviour, and
our reduction sites are all first-step anyway. What `kernel_iter_probe.hip` adds is the *mechanism*:
the ABBA protocol and the screen loop, so the next candidate gets measured without a new harness.
See section 350.
