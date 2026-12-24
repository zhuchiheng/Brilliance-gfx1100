"""Round orchestrator: fast screen -> slow screen -> ledger entry.

This is a thin, engine-agnostic skeleton around measure.py and screen.py. Adapt the candidate
generation/build steps in your own pipeline; this script only runs the probe/measure/screen/ledger
loop once the probe executable exists for the batch.

Example:
  python loop.py --config config.json --batch batch_01 \
      --visit-fast routes/visits_c1_fast.txt --visit-slow routes/visits_c1_full.txt \
      --proj down --round 1 --out-dir rounds
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def run_measure(config, batch, visit_file, proj, stage, reps, warmup, cands, out):
    cmd = [sys.executable, os.path.join(HERE, "measure.py"),
           "--config", config, "--batch", batch, "--visit-file", visit_file,
           "--proj", proj, "--stage", stage, "--reps", str(reps),
           "--warmup", str(warmup), "--out", out]
    if cands:
        cmd += ["--cands", cands]
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise SystemExit("measure failed (%s stage)" % stage)
    with open(out, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser(description="Fast->slow screening round orchestration")
    ap.add_argument("--config", required=True)
    ap.add_argument("--batch", required=True)
    ap.add_argument("--visit-fast", required=True)
    ap.add_argument("--visit-slow", required=True)
    ap.add_argument("--proj", required=True)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--out-dir", default="rounds")
    ap.add_argument("--reps-fast", type=int, default=3)
    ap.add_argument("--reps-slow", type=int, default=7)
    ap.add_argument("--warmup", type=int, default=2)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ledger_path = os.path.join(args.out_dir, "ledger.jsonl")
    fast_out = os.path.join(args.out_dir, "round_%03d_fast.json" % args.round)
    data = run_measure(args.config, args.batch, args.visit_fast, args.proj, "fast",
                       args.reps_fast, args.warmup, None, fast_out)
    if data.get("noise") == "PAUSE":
        entry = {"round": args.round, "proj": args.proj, "paused": True,
                 "stage": "fast", "noise": "PAUSE"}
        with open(ledger_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        print(json.dumps(entry, ensure_ascii=False, indent=2))
        return 2
    sys.path.insert(0, HERE)
    import screen
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    th = cfg.get("thresholds", {})
    keep, drop = screen.fast_screen(data["agg"], th.get("fast_max_ratio", screen.FAST_MAX_RATIO),
                                    th.get("min_stable_visits", screen.MIN_STABLE_VISITS))
    entry = {"round": args.round, "proj": args.proj, "fast_keep": keep, "fast_drop": drop,
             "noise": data.get("noise"), "slow": None}
    if keep and args.visit_slow:
        arms = ",".join(x["arm"] for x in keep)
        slow_out = os.path.join(args.out_dir, "round_%03d_slow.json" % args.round)
        sdata = run_measure(args.config, args.batch, args.visit_slow, args.proj, "slow",
                            args.reps_slow, args.warmup, arms, slow_out)
        if sdata.get("noise") == "PAUSE":
            # PAUSE takes precedence over any verdict: never promote candidates from this round.
            entry["paused"] = True
            entry["stage"] = "slow"
            entry["slow"] = {"noise": "PAUSE", "passed": [], "failed": [], "leaning": []}
            with open(ledger_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            print(json.dumps(entry, ensure_ascii=False, indent=2))
            return 2
        passed, failed, leaning = screen.slow_verdict(
            sdata["agg"], th.get("slow_min_robust_wins", screen.SLOW_MIN_WINS),
            th.get("min_stable_visits", screen.MIN_STABLE_VISITS),
            th.get("sign_suspect", screen.SIGN_SUSPECT))
        entry["slow"] = {"passed": passed, "failed": failed, "leaning": leaning,
                         "noise": sdata.get("noise")}
    with open(ledger_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(json.dumps(entry, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
