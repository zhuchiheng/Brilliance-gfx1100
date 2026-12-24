#!/usr/bin/env python3
# measure.py -- run a probe binary and turn its protocol output into the JSONL that screen.py eats.
#
# This is the bridge between a probe (which knows about HIP, real inputs, ABBA interleaving) and the
# screen (which knows nothing but visits). The probe prints one line per visit per arm in a fixed
# protocol format; measure.py parses it with a configurable regex and stamps a visit index. It does
# NOT interleave or time -- that is the probe's job (single-process multi-arm is the whole point of
# the kit: load the weights once, run every candidate against the baseline on the same input).
#
# Protocol line (default regex, override with --regex): the probe prints, per visit per arm,
#   VISIT arm=<name> visit=<n> us=<cand> base_us=<base> cand_p10_us=<p10> base_p10_us=<bp10>
#         cand_p90_us=<p90> base_p90_us=<bp90> exact=<0|1> stall=<0..1>
# measure.py turns each into one JSONL record and keeps the probe's own visit number when it prints
# one (a probe that loops visits itself), otherwise stamps the run index.
#
# Usage:
#   python measure.py --exe build/kernel-iter-probe.exe --reps 20 > visits.jsonl
#   python measure.py --exe probe.exe --reps 20 --regex '<your named-group regex>' > visits.jsonl
#
# The probe must be deterministic across visits for the "repeat determinism" guard to mean anything;
# a probe that reseeds randomness per visit will fail the bitwise gate for the wrong reason.

import argparse
import json
import re
import subprocess
import sys

# Default protocol regex. Named groups are what screen.py consumes; add groups to carry more.
DEFAULT_REGEX = (
    r"VISIT\s+arm=(?P<arm>\S+)(?:\s+visit=(?P<visit>\d+))?"
    r"\s+us=(?P<us>[\d.]+)\s+base_us=(?P<base_us>[\d.]+)"
    r"\s+cand_p10_us=(?P<cand_p10_us>[\d.]+)\s+base_p10_us=(?P<base_p10_us>[\d.]+)"
    r"\s+cand_p90_us=(?P<cand_p90_us>[\d.]+)\s+base_p90_us=(?P<base_p90_us>[\d.]+)"
    r"\s+exact=(?P<exact>[01])\s+stall=(?P<stall>[\d.]+)"
)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe", required=True, help="probe binary to run")
    ap.add_argument("--reps", type=int, default=1,
                    help="how many times to run the probe (a probe that loops visits itself needs 1)")
    ap.add_argument("--regex", default=DEFAULT_REGEX, help="named-group regex for a visit line")
    ap.add_argument("--args", nargs="*", default=[], help="extra argv for the probe")
    ap.add_argument("--timeout", type=float, default=600.0, help="per-run timeout, seconds")
    a = ap.parse_args()

    rx = re.compile(a.regex)
    records = []
    for visit in range(1, a.reps + 1):
        try:
            proc = subprocess.run([a.exe] + a.args, capture_output=True, text=True, timeout=a.timeout)
        except subprocess.TimeoutExpired:
            sys.stderr.write("measure: run %d timed out after %.0fs\n" % (visit, a.timeout))
            continue
        if proc.returncode != 0:
            sys.stderr.write("measure: run %d exit %d\n%s\n" % (visit, proc.returncode, proc.stderr))
            continue
        for line in proc.stdout.splitlines():
            m = rx.search(line)
            if not m:
                continue
            g = m.groupdict()
            rec = {
                "arm": g["arm"],
                "visit": int(g["visit"]) if g.get("visit") else visit,
                "cand_us": float(g["us"]),
                "base_us": float(g["base_us"]),
                "cand_p10_us": float(g["cand_p10_us"]),
                "base_p10_us": float(g["base_p10_us"]),
                "cand_p90_us": float(g["cand_p90_us"]),
                "base_p90_us": float(g["base_p90_us"]),
                "exact": g["exact"] == "1",
                "stall": float(g["stall"]),
            }
            records.append(rec)

    for rec in records:
        print(json.dumps(rec, ensure_ascii=False))
    sys.stderr.write("measure: %d visit records from %d runs\n" % (len(records), a.reps))


if __name__ == "__main__":
    main()