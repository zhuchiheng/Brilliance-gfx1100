"""Two-stage screening rules over measure.py output (engine-agnostic).

Fast stage: eliminate only clear losers. A candidate is dropped when it is not byte-exact on any
fast visit, when it has too few stable visits, or when its median ratio vs the ABBA baseline is
above FAST_MAX_RATIO. The threshold is deliberately wide (default 2%): the fast stage may only
throw candidates away, never crown one.

Slow stage: a winner must be byte-exact on every visit, beat the baseline median, and beat it with
non-overlapping robust ranges (p10/p90) on at least SLOW_MIN_WINS visits. A passing candidate whose
paired sign fraction is near 0.5 is marked suspect and must be re-measured with a larger N.
"""
import argparse
import json
import sys

FAST_MAX_RATIO = 1.02
SLOW_MIN_WINS = 3
MIN_STABLE_VISITS = 3
SIGN_SUSPECT = 0.55


def _sort_key(entry):
    ratio = entry.get("median_ratio")
    if ratio is None:
        ratio = entry.get("median_ratio_p10")
    return ratio if ratio is not None else float("inf")


def fast_screen(agg, max_ratio=FAST_MAX_RATIO, min_stable=MIN_STABLE_VISITS):
    keep, drop = [], []
    for arm, v in agg.items():
        if not v.get("exact_all"):
            drop.append({"arm": arm, "proj": v.get("proj"), "why": "diff",
                         "detail": "%s visit(s) differ byte-wise" % v.get("n_diff")})
            continue
        if v.get("n_stable", 0) < min_stable:
            drop.append({"arm": arm, "proj": v.get("proj"), "why": "unstable",
                         "detail": "only %s stable visits" % v.get("n_stable")})
            continue
        fast_ratio = v.get("median_ratio_p10")
        if fast_ratio is None:
            fast_ratio = v.get("median_ratio")
        if fast_ratio is None or fast_ratio > max_ratio:
            drop.append({"arm": arm, "proj": v.get("proj"), "why": "slow",
                         "detail": "p10 ratio %s > %.3f" % (fast_ratio, max_ratio)})
            continue
        keep.append({"arm": arm, "proj": v.get("proj"),
                     "median_ratio": v.get("median_ratio"),
                     "median_ratio_p10": fast_ratio,
                     "median_us": v.get("median_us")})
    keep.sort(key=_sort_key)
    return keep, drop


def slow_verdict(agg, min_wins=SLOW_MIN_WINS, min_stable=MIN_STABLE_VISITS,
                 sign_suspect=SIGN_SUSPECT):
    """Return (passed, failed, leaning).

    Hard drops: any byte mismatch, too few stable visits, or median ratio missing/>= 1.
    Soft holds (leaning, needs re-measure): exact, stable and median<1, but robust wins are
    insufficient, paired sign data is missing, or the paired sign fraction is near 0.5.
    """
    passed, failed, leaning = [], [], []
    for arm, v in agg.items():
        hard = []
        if not v.get("exact_all"):
            hard.append("diff(%s)" % v.get("n_diff"))
        if v.get("n_stable", 0) < min_stable:
            hard.append("unstable(%s)" % v.get("n_stable"))
        if v.get("median_ratio") is None or v["median_ratio"] >= 1.0:
            hard.append("median_not_better(%s)" % v.get("median_ratio"))
        if hard:
            failed.append({"arm": arm, "proj": v.get("proj"), "why": ";".join(hard),
                           "median_ratio": v.get("median_ratio"),
                           "wins": v.get("n_wins"),
                           "robust_wins": v.get("n_robust_wins", 0)})
            continue
        entry = {"arm": arm, "proj": v.get("proj"),
                 "median_ratio": v.get("median_ratio"),
                 "median_us": v.get("median_us"),
                 "wins": v.get("n_wins"),
                 "robust_wins": v.get("n_robust_wins", 0),
                 "sign_frac": v.get("sign_frac"),
                 "n": v.get("n"), "exact_all": v.get("exact_all")}
        soft = []
        if v.get("n_robust_wins", 0) < min_wins:
            soft.append("robust_wins(%s<%s)" % (v.get("n_robust_wins", 0), min_wins))
        sign = v.get("sign_frac")
        if sign is None:
            soft.append("no_pair_data")
        elif sign < sign_suspect:
            soft.append("sign_near_half")
        if soft:
            entry["suspect"] = True
            entry["why"] = ";".join(soft)
            leaning.append(entry)
        else:
            passed.append(entry)
    passed.sort(key=_sort_key)
    leaning.sort(key=_sort_key)
    return passed, failed, leaning


def main():
    ap = argparse.ArgumentParser(description="Screen measure.py output")
    ap.add_argument("--input", required=True, help="measure.py output JSON")
    ap.add_argument("--stage", choices=["fast", "slow"], required=True)
    ap.add_argument("--max-ratio", type=float, default=FAST_MAX_RATIO)
    ap.add_argument("--min-wins", type=int, default=SLOW_MIN_WINS)
    ap.add_argument("--min-stable", type=int, default=MIN_STABLE_VISITS)
    ap.add_argument("--sign-suspect", type=float, default=SIGN_SUSPECT)
    args = ap.parse_args()
    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)
    agg = data.get("agg", {})
    if args.stage == "fast":
        keep, drop = fast_screen(agg, args.max_ratio, args.min_stable)
        out = {"stage": "fast", "keep": keep, "drop": drop}
    else:
        passed, failed, leaning = slow_verdict(agg, args.min_wins, args.min_stable,
                                               args.sign_suspect)
        out = {"stage": "slow", "passed": passed, "failed": failed, "leaning": leaning}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    # Exit code 0 means the screening command itself ran successfully.
    # Callers decide by the JSON verdict (keep / passed / leaning / failed), not by exit code.
    return 0


if __name__ == "__main__":
    sys.exit(main())
