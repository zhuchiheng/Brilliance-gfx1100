# GPU-RAID0

- Upstream: adamczhang/GPU-RAID0, https://github.com/adamczhang/GPU-RAID0 (Apache-2.0).
- Latest release seen (2026-12-12): tag `v1.0.1`, commit `452eb27e6b` (also `main`'s head); `v1.0.0` is
  `9676731517`.
- What it is: a Python router that serves a single-card (TP1) Radiance model as side-by-side replicas
  behind one OpenAI-compatible API (`gpu_raid0/router.py`, standard-library asyncio). Its README calls it
  "an out-of-tree companion to Radiance, not a Radiance engine plugin".
- Upstream tree: `gpu_raid0/` (router and CLI), `profiles/`, `scripts/`, `tests/`, `docs/`, `gpu-raid0`
  (the CLI entry), `pyproject.toml`, README, CHANGELOG, CONTRIBUTING, RELEASING, LICENSE.
- Platform: the CLI (`gpu_raid0/cli.py`) is Linux-only. It starts replicas as systemd user services,
  finds cards through `/sys/class/kfd`, and uses `fcntl` and PyYAML.

## In Brilliance

Nothing is vendored, built, packaged or launched: this folder holds only this record (an `UPSTREAM.md`
only, no launcher and no code). It has no `CMakeLists.txt`, so CMake and
tests/oot_plugins.sh do not see it. The only mention elsewhere is docs/HC-CASCADE.md, where the Looper's
benchmark used GPU-RAID0 replicas on Linux.

## Update

Record a new upstream release here (tag, commit, anything that changes the platform notes above).
win/PLUGINS.md section 2.5 describes the project's place in Brilliance.
