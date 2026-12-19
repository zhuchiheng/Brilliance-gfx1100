"""Brilliance: after an upstream merge, find Brilliance changes in the kernel libraries that the merge
left unreachable (one of the checks after an upstream merge).

For every function Brilliance changed in libr4d / libhalo / libr3d on OURS (against BASE, the merge
base; lines the LLP64 sweep alone explains do not count), it lists who called that function on
OURS and whether those callers still exist on the merge (HEAD), and flags a function whose caller is
gone or which is gone itself. A Brilliance change in a helper that still exists but is no longer
called from where it was (upstream moved the caller to libgeneric, which calls something else) is a
hidden loss no conflict shows: the 2.5.0 merge lost r4d_p2p_copy2d's Windows fallback for cast
that way (section 17). Then read each flagged function: most are kernels the merge carried into
libgeneric or kernelcommon in another form, and some are name collisions (the parser is textual).

  python -I win/tools/reach_sweep.py --base <merge base> [--ours main] > reach.txt

Run from the worktree, on the merge commit. It takes about a minute.
"""
import re
import subprocess
import sys
from collections import defaultdict

import argparse

BASE = "fe12b49a"
MAIN = "main"
HEAD = "HEAD"
LIBS = ["libr4d", "libhalo", "libr3d"]
BR_DIRS = ["libr4d", "libgeneric", "kernelcommon", "libhalo", "libr3d"]
EXT = (".hip", ".cpp", ".h", ".inc", ".cuh", ".hpp")


def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True, encoding="utf-8",
                          errors="replace").stdout


def files_at(rev, dirs):
    out = git("ls-tree", "-r", "--name-only", rev, "--", *dirs).split("\n")
    return [f for f in out if f.endswith(EXT)]


def show(rev, f):
    return git("show", f"{rev}:{f}")


KW = {"if", "for", "while", "switch", "return", "sizeof", "do", "else", "case", "catch", "decltype",
      "static_assert", "defined", "alignof", "__attribute__", "__launch_bounds__", "using", "typedef"}
# A definition: a line at column 0 (or one indent, for namespace members) that names a function and
# whose body opens on it or a following line before a ';'.
DEF_RE = re.compile(r"^[ \t]{0,4}(?:extern\s+\"C\"\s+)?(?:template\s*<[^;{]*>\s*)?[A-Za-z_][\w:<>,\s\*&\(\)\[\]]*?\b([A-Za-z_]\w*)\s*\(")


def functions(text):
    """[(name, start, end)] by brace matching from definition lines (1-based, inclusive)."""
    lines = text.split("\n")
    out = []
    i = 0
    n = len(lines)
    while i < n:
        l = lines[i]
        m = DEF_RE.match(l)
        if m and m.group(1) not in KW and not l.lstrip().startswith(("#", "//", "/*", "*", "return")):
            # find the opening brace before a ';'
            j = i
            seen_open = False
            buf = ""
            while j < n and j < i + 12:
                buf += lines[j] + "\n"
                if "{" in lines[j]:
                    seen_open = True
                    break
                if ";" in lines[j] and "(" not in lines[j][lines[j].find(";"):]:
                    break
                j += 1
            if seen_open and buf.count("(") >= 1 and ")" in buf:
                depth = 0
                k = j
                started = False
                while k < n:
                    s = re.sub(r"//.*", "", lines[k])
                    s = re.sub(r'"(\\.|[^"\\])*"', '""', s)
                    s = re.sub(r"'(\\.|[^'\\])'", "''", s)
                    for ch in s:
                        if ch == "{":
                            depth += 1
                            started = True
                        elif ch == "}":
                            depth -= 1
                    if started and depth <= 0:
                        break
                    k += 1
                out.append((m.group(1), i + 1, k + 1))
                i = k + 1
                continue
        i += 1
    return out


def func_at(funcs, line):
    best = None
    for name, s, e in funcs:
        if s <= line <= e and (best is None or s >= best[1]):
            best = (name, s, e)
    return best


sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import llp64_sweep  # noqa: E402
import difflib  # noqa: E402


def _changed_against(base, cur):
    out = set()
    sm = difflib.SequenceMatcher(None, base, cur, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op in ("replace", "insert"):
            out.update(range(j1 + 1, j2 + 1))
    return out


def changed_lines(f, cur_text):
    """main-side line numbers Brilliance added or changed in f against the 2.4.1 base, not counting
    lines the LLP64 sweep alone explains (changed against both the raw and the swept base)."""
    raw = show(BASE, f)
    cur = cur_text.split("\n")
    if not raw:
        return set(range(1, len(cur) + 1))
    a = _changed_against(raw.split("\n"), cur)
    if not a:
        return a
    return a & _changed_against(llp64_sweep.sweep(raw).split("\n"), cur)


def main():
    main_files = files_at(MAIN, LIBS)
    head_files = files_at(HEAD, BR_DIRS)
    main_text = {f: show(MAIN, f) for f in main_files}
    head_text = {f: show(HEAD, f) for f in head_files}
    main_funcs = {f: functions(t) for f, t in main_text.items()}
    head_funcs = {f: functions(t) for f, t in head_text.items()}
    head_names = defaultdict(set)
    for f, fs in head_funcs.items():
        for name, s, e in fs:
            head_names[name].add(f)

    # 1. Brilliance-changed functions on main
    changed = defaultdict(set)   # name -> files
    windows = set()
    for f in main_files:
        cl = changed_lines(f, main_text[f])
        if not cl:
            continue
        lines = main_text[f].split("\n")
        for ln in cl:
            fn = func_at(main_funcs[f], ln)
            if fn:
                changed[fn[0]].add(f)
                body = "\n".join(lines[fn[1] - 1:fn[2]])
                if "_WIN32" in body:
                    windows.add(fn[0])

    def callers(texts, funcs, name):
        pat = re.compile(r"(?<![\w.>])" + re.escape(name) + r"\s*(?:<[^;(){}]*>)?\s*\(")
        res = set()
        for f, t in texts.items():
            if name not in t:
                continue
            for i, l in enumerate(t.split("\n"), 1):
                if pat.search(l):
                    fn = func_at(funcs[f], i)
                    if fn and fn[0] != name:
                        res.add((fn[0], f))
        return res

    print(f"Brilliance-changed functions in {', '.join(LIBS)} on main: {len(changed)}"
          f" ({len(windows)} with a _WIN32 block)\n")
    flagged = 0
    for name in sorted(changed):
        mc = callers(main_text, main_funcs, name)
        hc = callers(head_text, head_funcs, name)
        hc_names = {c for c, _ in hc}
        lost = sorted((c, f) for c, f in mc if c not in hc_names)
        present = name in head_names
        if not lost and present:
            continue
        flagged += 1
        tag = " [_WIN32]" if name in windows else ""
        where = ", ".join(sorted(head_names.get(name, []))) or "GONE from the branch"
        print(f"== {name}{tag}  (main: {', '.join(sorted(changed[name]))}; branch: {where})")
        for c, f in lost:
            moved = ", ".join(sorted(head_names.get(c, []))) or "-"
            print(f"   main caller {c} ({f}) -> on branch: {moved}")
        if not mc:
            print("   (no caller on main inside these libraries: an entry point or a table hook)")
    print(f"\nflagged: {flagged}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Brilliance changes a merge left unreachable")
    ap.add_argument("--base", required=True, help="the merge base (upstream's previous pin)")
    ap.add_argument("--ours", default="main", help="Brilliance's side of the merge (default main)")
    ap.add_argument("--dirs", default="", help="comma-separated directories to sweep instead of the "
                    "kernel libraries (e.g. libr4d,libgeneric,kernelcommon,arch,core for upstream "
                    "PRs taken onto a merged branch, with --base the upstream tag)")
    args = ap.parse_args()
    BASE, MAIN = args.base, args.ours
    if args.dirs:
        LIBS = [d for d in args.dirs.split(",") if d]
        BR_DIRS = sorted(set(BR_DIRS) | set(LIBS))
    main()
