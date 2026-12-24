# tools/kernel-iter -- Engine Tuning Kit (verbatim from 1314521gjy/engine-tuning-kit)

The kernel fast-iteration loop from Strata-rdna3 #46 (`1314521gjy/engine-tuning-kit`). `screen.py`,
`measure.py`, `loop.py`, `selftest.py`, `LICENSE` are byte-verbatim upstream files; `config.example.json`
is this repo's adaptation. Selftest passes 5/5 here (2026-12-24, `python -I`).

Why it matters: it decouples *screening* from *compiling the engine*. Candidates get measured inside one
probe process (all arms, same weights, same visit), so a screening round costs one `hipcc` invocation,
never a `ninja radiance` + engine restart.

## Files

- `measure.py` -- runs the probe binary, parses its protocol lines into `visits.jsonl` (+ `pairs.jsonl`
  for the paired-sign test). Keeps the probe's own visit number.
- `screen.py` -- two-stage screen over that JSONL. Fast stage: bitwise, >=3 stable visits, only drops
  (median ratio >1.02). Slow stage: median <1.0 AND >=3 robust wins (cand p90 < base p10, sandwiched
  base) AND paired sign rate >=0.55; otherwise `leaning` (needs a retest), never silently passed.
  A probe's `#KISUM preempt=` fraction >0.10 marks the batch NOISY, >0.20 PAUSE, which outranks any verdict.
- `loop.py` -- fast run -> slow run -> `ledger.jsonl` one line per round; exits 2 on PAUSE without promoting.
- `config(.example).json` -- probe exe, compile command, per-proj arm names, regexes, stage thresholds.
- Stability is measured as kit defines it: within a visit, the two baseline rows (ABBA, roles `base1`/`base2`)
  must agree on p10 within `stable_tol_p10` (2%). Not burst-internal stall -- that is our own invention
  and was wrong; reverted.

## Protocol a probe must emit (upstream templates/probe-protocol.md)

```
KI v=<visit> L=<layer> P=<proj> arm=<name> us=<median> lo=<min> hi=<max> p10=<p10> p90=<p90> exact=<0|1> role=<base1|base2|cand>
KI_PAIR v=<visit> L=<layer> P=<proj> arm=<name> b=<base_us> c=<cand_us>
#KISUM visits=<n> measured=<n> total_ms=<ms> preempt=<frac>
```

Positive values only (the upstream row regex is unsigned). The probe owns ABBA interleaving and the
four guards (poison 0xFF, unwritten/NaN, repeat determinism, ulp positive control).

## gfx1100 adaptations (section 351)

- Timing: ONE rep = a burst of `kBurst=16` launches between one event pair, us normalized per launch.
  Per-launch event pairs on a ~2 us kernel return NEGATIVE elapsed times under a co-resident engine
  (observed -43 us here); the burst is robust and any non-positive burst counts into `preempt=`.
- The baseline arm is run twice per visit and emitted as `role=base1` before and `role=base2` after the
  candidate rows (kit aggregates by the ROLE field; two identical `arm=base` lines with the same role
  would be silently dropped, not merged).
- `kernel_iter_probe.hip` carries a third arm, `twin` -- the baseline kernel compiled a second time,
  same distribution as base by construction. It is a NULL CONTROL wired into the screen: if the twin
  ever PASSES the slow gate, the gate itself is broken and every verdict from it is void.
  First run (2026-12-24, engine resident): twin leaned (robust_wins 0<3, correctly blocked), pinned
  failed `median_not_better(1.0032)`, noise ok (preempt 3.3%). This is the gate proving it cannot
  manufacture a win from same-distribution arms.
- Compile: `C:\ROCm64\bin\hipcc.exe --offload-arch=gfx1100 -O2 <probe>.hip -o <probe>.exe` (no vcvars needed).
- The kit's 4.2x compile-sharding number is CUDA/nvcc; the screening speedup here comes from
  single-process multi-arm + two-stage screen. Do not quote 2,170 candidates/hour on this card.
- Does NOT replace `rad-kbench` (417/417) or `det-check.ps1` (E7E46DAD1DEA982B): it sits in front of
  them. Champion -> engine build -> three-step verification.

## First round on this box (2026-12-24)

`deploy/windows-launchers/probe/kernel_iter_probe.hip` (pin vs base vs twin, wsum reduction): pin is
timing-neutral to within noise, exact=1 everywhere -- consistent with section 330's closed pin question;
the arm stays as the null-control carrier. `deploy/windows-launchers/probe/lptune_edit_probe.hip`
(LPTune state edit, 30L x 32H x 128): `max|dev-host| = 5.96e-08`, 0/15.7M elements > 1e-4, PASS;
cost median 0.319 ms = 1.94% of a 400K step (16.5 ms, section 266 denominator; 8K is 15.08 ms),
same ballpark as L40S's published 0.255 ms. See section 351.
