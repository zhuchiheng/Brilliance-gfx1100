#!/usr/bin/env python3
# screen.py -- the two-stage kernel screen from Strata-rdna3 #46's Engine Tuning Kit, ported to this
# repo's probe/kbench workflow. It is the reusable heart: it does not know about HIP, probes or the
# engine. It reads one JSON object per visit (what measure.py emits), groups them by arm, and applies
# the screening rules from skills/kernel-iteration/SKILL.md without loosening them.
#
#   fast screen  -- only DROPS, never crowns: any visit non-bitwise -> drop; stable visits < 3 ->
#                   drop; median ratio (cand/base) > 1.02 -> drop.
#   slow screen  -- hard gates (bitwise, >=3 stable, median ratio < 1.0) then a robust win (at least
#                   3 visits where cand p90 < base p10) and a paired sign rate >= 0.55. "待复测"
#                   (bitwise + stable + median < 1 but robust wins short) is NOT a pass.
#   noise        -- stall fraction > 0.10 marks the run NOISY, > 0.20 PAUSE; PAUSE outranks any
#                   verdict (re-measure, produce nothing).
#
# Usage:
#   python screen.py visits.jsonl > verdict.json
#   python screen.py visits.jsonl --baseline arm_name > verdict.json
#
# A visit record (one line of JSONL):
#   {"arm": "cand_tile64", "visit": 1, "cand_us": 41.2, "base_us": 43.9,
#    "cand_p10_us": 40.1, "base_p10_us": 42.0, "cand_p90_us": 44.0, "base_p90_us": 47.1,
#    "exact": true, "stall": 0.02}
# "cand"/"base" may be the same arm when comparing a build against itself (the negative control).

import json
import sys
import statistics


def load(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def group(records):
    arms = {}
    for r in records:
        arms.setdefault(r["arm"], []).append(r)
    return arms


def stable(arm_visits):
    # A stable visit is one that ran without a stall spike (>10% stall marks it unstable).
    return [v for v in arm_visits if v.get("stall", 0.0) <= 0.10]


def ratio(cand, base):
    # Median ratio across paired stable visits. None when there are no pairs.
    ratios = []
    for c, b in zip(cand, base):
        if b and b > 0:
            ratios.append(c / b)
    if not ratios:
        return None
    return statistics.median(ratios)


def pair_visits(cand, base):
    # Pair by the probe's visit number when both arms carry one: a stalled visit filtered out of one
    # arm must not shift the other arm's numbers against the wrong visit.
    by_visit = {b["visit"]: b for b in base if "visit" in b}
    if by_visit and all("visit" in c for c in cand):
        return [(c, by_visit[c["visit"]]) for c in cand if c["visit"] in by_visit]
    return list(zip(cand, base))


def screen_arm(cand_visits, base_visits, name):
    verdict = {"arm": name, "verdict": "drop", "reason": "", "metrics": {}}
    cs = stable(cand_visits)
    bs = stable(base_visits)
    paired = pair_visits(cs, bs)

    # Four guards / noise: PAUSE outranks everything.
    worst_stall = max((v.get("stall", 0.0) for v in cand_visits), default=0.0)
    if worst_stall > 0.20:
        verdict["verdict"] = "pause"
        verdict["reason"] = "stall %.0f%% > 20%%" % (worst_stall * 100)
        return verdict
    noisy = worst_stall > 0.10

    # Bitwise gate: any non-exact visit drops the arm.
    n_exact = sum(1 for v in cs if v.get("exact", False))
    verdict["metrics"]["exact_visits"] = "%d/%d" % (n_exact, len(cs))
    if n_exact < len(cs):
        verdict["verdict"] = "drop"
        verdict["reason"] = "non-bitwise visit(s)"
        return verdict

    # Stable-visit count gate.
    if len(cs) < 3:
        verdict["verdict"] = "drop"
        verdict["reason"] = "stable visits %d < 3" % len(cs)
        return verdict

    med = ratio([c["cand_us"] for c, _ in paired], [b["base_us"] for _, b in paired])
    verdict["metrics"]["median_ratio"] = med
    if med is None:
        verdict["verdict"] = "drop"
        verdict["reason"] = "no paired baseline"
        return verdict

    # Fast screen: median ratio > 1.02 drops (only drops, never crowns).
    if med > 1.02:
        verdict["verdict"] = "drop"
        verdict["reason"] = "fast screen: median ratio %.4f > 1.02" % med
        return verdict

    # Slow screen hard gate: median must be < 1.0 to pass.
    if med >= 1.0:
        verdict["verdict"] = "retest"
        verdict["reason"] = "median ratio %.4f in [1.0, 1.02] -- tie, not a win" % med
        return verdict

    # Robust wins, as the kit defines them: a visit where the candidate's p90 is below the baseline's
    # p10 -- the candidate's worst is better than the baseline's best decile. Paired visits only.
    robust = 0
    signs = 0
    for c, b in paired:
        if c.get("cand_p90_us") is not None and b.get("base_p10_us") is not None:
            if c["cand_p90_us"] < b["base_p10_us"]:
                robust += 1
        if c["cand_us"] < b["base_us"]:
            signs += 1
    sign_rate = signs / len(paired) if paired else 0.0
    verdict["metrics"]["robust_wins"] = robust
    verdict["metrics"]["sign_rate"] = round(sign_rate, 3)
    verdict["metrics"]["noisy"] = noisy

    if robust >= 3 and sign_rate >= 0.55:
        verdict["verdict"] = "pass"
        verdict["reason"] = "bitwise + %d stable + median %.4f + %d robust wins + sign %.2f" % (
            len(cs), med, robust, sign_rate)
    else:
        verdict["verdict"] = "retest"
        verdict["reason"] = "median %.4f < 1 but robust %d (<3) or sign %.2f (<0.55)" % (
            med, robust, sign_rate)
    return verdict


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    baseline = None
    for a in sys.argv[1:]:
        if a.startswith("--baseline"):
            baseline = a.split("=", 1)[1] if "=" in a else None
    if not args:
        print(__doc__)
        sys.exit(1)
    path = args[0]
    records = load(path)
    arms = group(records)
    # The baseline arm: explicit, else the lexicographically-first arm named "base*".
    if baseline is None:
        baseline = next((n for n in sorted(arms) if n.startswith("base")), None)
    if baseline is None or baseline not in arms:
        print(json.dumps({"error": "no baseline arm", "arms": sorted(arms)}))
        sys.exit(1)
    base_visits = arms[baseline]

    verdicts = []
    for name in sorted(arms):
        if name == baseline:
            continue
        verdicts.append(screen_arm(arms[name], base_visits, name))

    passed = [v["arm"] for v in verdicts if v["verdict"] == "pass"]
    out = {
        "baseline": baseline,
        "n_arms": len(arms) - 1,
        "n_pass": len(passed),
        "passed": passed,
        "verdicts": verdicts,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    # Exit code: 0 = script ran; the verdict lives in the JSON (screen.py exit 0 means "ran", per SKILL).
    sys.exit(0)


if __name__ == "__main__":
    main()
