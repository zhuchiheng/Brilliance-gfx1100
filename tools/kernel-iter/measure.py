"""Run a probe executable over a visit set, parse protocol lines and aggregate per (arm, proj).

Engine-agnostic: the probe command template, protocol regexes and thresholds come from a JSON
config (see config.example.json). The probe is expected to load inputs once, alternate arms in an
ABBA order (roles base1 / base2 / cand), byte-compare every candidate output against the baseline
and emit one protocol line per (visit, arm).

Example:
  python measure.py --config config.json --batch batch_01 \
      --visit-file routes/visits_c1.txt --proj down --stage fast --reps 3 --warmup 2 \
      --out rounds/round_001_fast.json
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys


def fmt(template, values):
    return template.format(**values)


def run_probe(cfg, args):
    exe = fmt(cfg["probe_exe"], {"batch": args.batch})
    if not os.path.exists(exe):
        raise SystemExit("missing probe executable: %s (build first)" % exe)
    vals = {
        "batch": args.batch,
        "visit_file": args.visit_file,
        "proj": args.proj,
        "base": args.base or cfg.get("base_arm", "base"),
        "cands": args.cands or ",".join(cfg.get("candidate_arms", [])),
        "reps": str(args.reps),
        "warmup": str(args.warmup),
    }
    cmd = [exe] + [fmt(str(x), vals) for x in cfg["probe_args"]]
    timeout = cfg.get("thresholds", {}).get("timeout_s", 900)
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def parse(cfg, stdout):
    prot = cfg["protocol"]
    row_re = re.compile(prot["row_regex"])
    pair_re = re.compile(prot["pair_regex"]) if prot.get("pair_regex") else None
    sum_re = re.compile(prot["summary_regex"]) if prot.get("summary_regex") else None
    rows, pairs, summary = [], [], {}
    for line in stdout.splitlines():
        if pair_re:
            m = pair_re.search(line)
            if m:
                g = m.groupdict()
                pairs.append({"visit": int(g["visit"]), "layer": int(g["layer"]),
                              "proj": g["proj"], "arm": g["arm"],
                              "b": float(g["b"]), "c": float(g["c"])})
                continue
        m = row_re.search(line)
        if m:
            g = m.groupdict()
            rows.append({
                "visit": int(g["visit"]), "layer": int(g["layer"]),
                "proj": g["proj"], "arm": g["arm"], "us": float(g["us"]),
                "lo": float(g["lo"]), "hi": float(g["hi"]),
                "p10": float(g.get("p10") or g["lo"]),
                "p90": float(g.get("p90") or g["hi"]),
                "gbs": float(g["gbs"]) if g.get("gbs") else None,
                "exact": int(g["exact"]), "role": g["role"],
                "st": int(g["st"]) if g.get("st") else None,
                "stn": int(g["stn"]) if g.get("stn") else None,
            })
            continue
        if sum_re:
            s = sum_re.search(line)
            if s:
                g = s.groupdict()
                summary = {
                    "visits": int(g.get("visits", 0)),
                    "measured": int(g.get("measured", 0)),
                    "total_ms": float(g.get("total_ms", 0.0)),
                    "preempt_frac": float(g["preempt"]) if g.get("preempt") is not None else None,
                }
    return rows, pairs, summary


def aggregate(rows, stable_tol=0.02, pairs=None):
    """Per (visit, proj): baseline = mean(base1, base2); per-arm ratios, stability and wins.

    Verdict statistics (median ratio, robust wins, paired sign fraction) are computed from
    stable visits only; unstable visits stay in the per-arm visit log and ``unstable`` list.
    """
    by = {}
    for r in rows:
        by.setdefault((r["visit"], r["proj"]), []).append(r)
    per_arm = {}
    unstable = []
    for (visit, proj), items in by.items():
        base1 = next((r for r in items if r["role"] == "base1"), None)
        base2 = next((r for r in items if r["role"] == "base2"), None)
        if not base1 or not base2:
            continue
        mean_base = 0.5 * (base1["us"] + base2["us"])
        base_p10 = min(base1.get("p10", base1["lo"]), base2.get("p10", base2["lo"]))
        base_p90 = max(base1.get("p90", base1["hi"]), base2.get("p90", base2["hi"]))
        base_lo = min(base1["lo"], base2["lo"])
        base_hi = max(base1["hi"], base2["hi"])
        mean_p10 = 0.5 * (base1.get("p10", base1["lo"]) + base2.get("p10", base2["lo"]))
        drift_p10 = abs(base2.get("p10", base2["lo"]) - base1.get("p10", base1["lo"])) / mean_p10 \
            if mean_p10 else 1.0
        stable = drift_p10 <= stable_tol
        if not stable:
            unstable.append({"visit": visit, "proj": proj, "drift_p10": round(drift_p10, 4)})
        for r in items:
            if r["role"] in ("base1", "base2"):
                continue
            arm = per_arm.setdefault((r["arm"], proj), {"visits": [], "base": []})
            arm["visits"].append({
                "visit": visit, "layer": r["layer"], "us": r["us"],
                "exact": r["exact"], "stable": stable,
                "ratio": round(r["us"] / mean_base, 4) if mean_base else None,
                "ratio_p10": round(r.get("p10", r["lo"]) / base_p10, 4) if base_p10 else None,
                "win": bool(r["hi"] < base_lo),
                "robust_win": bool(r.get("p90", r["hi"]) < base_p10),
                "base_us": round(mean_base, 3), "base_lo": base_lo, "base_hi": base_hi,
            })

    sign_by = {}
    for pr in (pairs or []):
        key = (pr["arm"], pr["visit"], pr["proj"])
        b, c = pr["b"], pr["c"]
        if abs(c - b) <= 0.005 * max(b, c):
            sign_by.setdefault(key, []).append(0.5)
        else:
            sign_by.setdefault(key, []).append(1.0 if c < b else 0.0)
    sign_visit = {key: sum(v) / len(v) for key, v in sign_by.items() if v}

    out = {}
    for (arm, proj), data in per_arm.items():
        visits = data["visits"]
        stable = [v for v in visits if v["stable"]]
        ratios = [v["ratio"] for v in stable if v["ratio"] is not None]
        ratios_p10 = [v["ratio_p10"] for v in stable if v["ratio_p10"] is not None]
        signs = [sign_visit[(arm, v["visit"], proj)] for v in stable
                 if (arm, v["visit"], proj) in sign_visit]
        out[arm] = {
            "proj": proj,
            "n": len(visits),
            "n_stable": len(stable),
            "n_diff": sum(1 for v in visits if not v["exact"]),
            "exact_all": all(v["exact"] for v in visits),
            "median_ratio": round(statistics.median(ratios), 4) if ratios else None,
            "median_ratio_p10": round(statistics.median(ratios_p10), 4) if ratios_p10 else None,
            "median_us": round(statistics.median([v["us"] for v in stable]), 3) if stable else None,
            "n_wins": sum(1 for v in stable if v["win"]),
            "n_robust_wins": sum(1 for v in stable if v["robust_win"]),
            "sign_frac": round(sum(signs) / len(signs), 4) if signs else None,
            "visits": visits,
        }
    return out, unstable


def main():
    ap = argparse.ArgumentParser(description="Run kernel-iter probe and aggregate results")
    ap.add_argument("--config", required=True)
    ap.add_argument("--batch", required=True)
    ap.add_argument("--visit-file", required=True)
    ap.add_argument("--proj", required=True)
    ap.add_argument("--stage", choices=["fast", "slow"], default="fast")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--base", default=None)
    ap.add_argument("--cands", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    proc = run_probe(cfg, args)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr or "")
        raise SystemExit("probe exited with %d" % proc.returncode)
    rows, pairs, summary = parse(cfg, proc.stdout)
    if not rows:
        sys.stderr.write(proc.stdout[-2000:])
        raise SystemExit("no protocol rows parsed; check protocol regex in config")
    agg, unstable = aggregate(rows, cfg.get("thresholds", {}).get("stable_tol_p10", 0.02), pairs)
    preempt = summary.get("preempt_frac")
    noisy = None
    if preempt is not None:
        th = cfg.get("thresholds", {})
        if preempt > th.get("preempt_pause", 0.20):
            noisy = "PAUSE"
        elif preempt > th.get("preempt_noisy", 0.10):
            noisy = "NOISY"
    out = {
        "meta": {"batch": args.batch, "proj": args.proj, "stage": args.stage,
                 "visit_file": args.visit_file, "reps": args.reps,
                 "warmup": args.warmup, "base": args.base or cfg.get("base_arm", "base"),
                 "cands": args.cands or ",".join(cfg.get("candidate_arms", [])),
                 "returncode": proc.returncode},
        "summary": summary, "noise": noisy, "unstable": unstable, "agg": agg,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("wrote %s (%d arms, %d rows, noise=%s)" %
          (args.out, len(agg), len(rows), noisy or "ok"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
