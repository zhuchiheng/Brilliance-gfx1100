#!/usr/bin/env python3
"""merge_upstream.py -- take a newer RadianceQwen4 into Brilliance's plugin/qwen4.

Applies only what the fork changed between the commit this port was taken from (UPSTREAM.md, "Upstream") and a
newer fork commit, file by file, with `git merge-file` (a three-way merge: ours = Brilliance's file, base = the
fork's file at the old commit, theirs = the fork's file at the new one). Both fork sides get the LLP64 sweep
(win/tools/llp64_sweep.py) first, as Brilliance's files already have it, so the sweep itself never conflicts.
Brilliance's own deltas survive, and a conflict is left marked for a person to settle.

    python plugin/qwen4/merge_upstream.py --fork <clone of the fork> --new <commit> [--base <commit>] [--write]

Without --write it is a dry run: it reports, per mapped file, "clean" or "N conflicts", and writes nothing.
With --write it rewrites each mapped file that changed upstream in place (conflict markers included) and
prints the list to review. Either way it then lists:
  * files the fork changed that this port does not map (new upstream work to classify: take as an override
    in plugin/qwen4/libr4d, map, or leave out -- UPSTREAM.md, "Not ported");
  * a change to the fork's libr4d/r4d_rows.cpp, whose row edits make_rows.py's FORK_EDITS must carry
    (the rows file is generated from Brilliance's own r4d_rows.cpp, not merged).
Afterwards run make_rows.py (UPSTREAM.md, "Taking a newer fork commit").
"""
import argparse
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "win", "tools"))
from llp64_sweep import sweep  # noqa: E402

# The fork commit this port was taken from (UPSTREAM.md, "Upstream").
BASE = "7ccd5c4f8c1443404ada20cecf75f5e9c3b86052"

# libr4d files the fork changed for Qwen4: the plugin builds its own copy (an overlay of main's libr4d);
# Brilliance's libr4d keeps main's.
OVERRIDES = ["r4d_chain.h", "r4d_common.h", "r4d_emit.h", "r4d_gemm_i8a8.hip", "r4d_hc_bf16.hip"]
MAP = {"libr4d/" + f: "plugin/qwen4/libr4d/" + f for f in OVERRIDES}
# Files the port carries at the fork's own path.
IN_PLACE = ["libr4d/r4d_selftest.cpp"]
MAP.update({p: p for p in IN_PLACE})
# Not merged: make_rows.py writes the plugin's rows file from Brilliance's r4d_rows.cpp plus FORK_EDITS.
ROWS = "libr4d/r4d_rows.cpp"
SWEPT = (".h", ".hpp", ".c", ".cc", ".cpp", ".hip")


def git(fork, *args, ok=(0,)):
    p = subprocess.run(["git", "-C", fork] + list(args), capture_output=True)
    if p.returncode not in ok:
        sys.exit("git %s: %s" % (" ".join(args), p.stderr.decode(errors="replace").strip()))
    return p


def show(fork, rev, path):
    p = git(fork, "show", "%s:%s" % (rev, path), ok=(0, 128))
    if p.returncode:
        return None
    data = p.stdout.replace(b"\r\n", b"\n")
    if path.endswith(SWEPT):
        data = sweep(data.decode("utf-8")).encode("utf-8")
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fork", required=True, help="a clone of https://github.com/Code000-211/RadianceQwen4")
    ap.add_argument("--new", required=True, help="the newer fork commit to take")
    ap.add_argument("--base", default=BASE, help="the fork commit this port was taken from (default: %(default)s)")
    ap.add_argument("--write", action="store_true", help="rewrite the mapped files in place")
    a = ap.parse_args()
    for rev in (a.base, a.new):
        if git(a.fork, "cat-file", "-e", rev + "^{commit}", ok=(0, 1, 128)).returncode:
            sys.exit("%s is not in %s (git fetch origin first)" % (rev, a.fork))

    changed = set(git(a.fork, "diff", "--name-only", a.base, a.new).stdout.decode().split())
    review, total = [], 0
    with tempfile.TemporaryDirectory() as tmp:
        for fork_path, ours_path in sorted(MAP.items()):
            if fork_path not in changed:
                continue
            ours_file = os.path.join(ROOT, ours_path)
            base_b, new_b = show(a.fork, a.base, fork_path), show(a.fork, a.new, fork_path)
            if new_b is None:
                print("%-50s removed upstream: decide by hand" % ours_path)
                review.append(ours_path)
                continue
            with open(ours_file, "rb") as f:
                ours_b = f.read()
            paths = []
            for tag, data in (("ours", ours_b), ("base", base_b or b""), ("theirs", new_b)):
                p = os.path.join(tmp, tag)
                with open(p, "wb") as f:
                    f.write(data)
                paths.append(p)
            r = subprocess.run(["git", "merge-file", "-p", "-L", "brilliance", "-L", "fork-base", "-L", "fork-new"]
                               + paths, capture_output=True)
            if r.returncode < 0 or r.returncode > 127:
                sys.exit("git merge-file failed on %s: %s" % (ours_path, r.stderr.decode(errors="replace")))
            n = r.returncode
            total += n
            print("%-50s %s" % (ours_path, "clean" if n == 0 else "%d conflict(s)" % n))
            if a.write and r.stdout != ours_b:
                with open(ours_file, "wb") as f:
                    f.write(r.stdout)
                review.append(ours_path)

    unmapped = sorted(p for p in changed if p not in MAP and p != ROWS)
    if unmapped:
        print("\nchanged upstream, not mapped by this port (classify each; UPSTREAM.md, \"Not ported\"):")
        for p in unmapped:
            print("  " + p)
    if ROWS in changed:
        print("\n%s changed upstream: carry its row edits in make_rows.py's FORK_EDITS, then run make_rows.py" % ROWS)
        print(git(a.fork, "diff", "--stat", a.base, a.new, "--", ROWS).stdout.decode().rstrip())
    if a.write and review:
        print("\nrewritten, to review (conflict markers: <<<<<<< brilliance):")
        for p in review:
            print("  " + p)
    print("\n%d conflict(s) in %d mapped file(s) changed upstream%s"
          % (total, len([p for p in MAP if p in changed]), "" if a.write else " (dry run: nothing written)"))
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
