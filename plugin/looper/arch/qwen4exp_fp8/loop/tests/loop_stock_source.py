#!/usr/bin/env python3
"""loop_stock_source.py COMPILE_COMMANDS SOURCE_ROOT OUT_DIR

The Looper's hooks leave the stock qwen4exp_fp8 compile unchanged. Every looper site in
qwen4exp_fp8.cpp and the shared blocks (rad_block_{gdn,attn_gated,moe}_q.h) sits on a line the
stock code already has, inside RAD_LOOP(...) or RAD_LOOP_ELSE((looper), (stock))
(arch/common/rad_loop_hook.h), or in an include that is empty without RAD_QWEN4EXP_LOOP /
RAD_LOOP_HOOKS, which only plugin/looper's build defines. With the stock plugin target's own compile
command (from compile_commands.json, -E -P) this checks, all on this tree:

  (a) every RAD_LOOP(...) site expands to nothing and every RAD_LOOP_ELSE to its stock run;
  (b) this tree's stock translation unit is token for token the one it gives with the hook sites
      removed textually (RAD_LOOP(...) deleted, RAD_LOOP_ELSE replaced by its stock run, the hook
      includes blanked; line breaks kept, so no stock line moves: RAD_ARCH_TRY prints __LINE__);
  (c) the Looper's include files (rad_loop_hook.h, loop/looper_types.inc.h, loop/looper_glue.inc.h)
      give no tokens in the stock build.
(b) is (a) for the whole TU at once; (a) and (c) are also checked on their own, so a failure names
its site.

Brilliance (2026-12-12, the ERNIE-5.5 port): this replaces the port-time proof that compared the
stock TU with the one at the commit before the port (LOOP_TEST_STOCK_REF). That proof held once and
its evidence is in artifacts/pm/looper-port/; kept as a standing test, any later change to a shared
header qwen4exp includes (the ERNIE port's rad_linear.h, rad_block_moe_q.h, rad_glm_tp.h) failed it
although the hooks were still empty. What must stay true is that the hooks add nothing, which this
checks against the tree as it is. loop_graph_fingerprint still compares the declared graph with the
pre-port plugin's.

Exit 0 when all hold, 1 when not (the first difference is printed), 77 when the stock plugin's
compile command is not in the database.
"""
import difflib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys

# String and character literals end on their line; a pp-number keeps its digit separators
# (0xFFFF'FFFFULL in MSVC's headers), which would otherwise open a character literal.
TOKEN = re.compile(r'"(?:\\.|[^"\\\n])*"|\.?\d(?:[eEpP][+-]|[\w.]|\'(?=\w))*|'
                   r'\'(?:\\.|[^\'\\\n])*\'|\w+|\S')
# The stripped copy sits in <build>/loop_stock/<hex>/ (STRIP_DIR), so the paths __FILE__ records for
# its files (after -ffile-prefix-map) name that folder; this tree's name <build>/rad_include/ and
# <source>/arch/. Map the copy's onto this tree's before comparing.
STOCK_PATH = re.compile(r'(\\\\|/)build(\\\\|/)loop_stock(?:\\\\|/)[0-9a-f]+(?:\\\\|/)(rad_include|arch)(?=\\\\|/)')
STRIP_DIR = "00000000"
HOOK_INCLUDE = re.compile(r'^\s*#\s*include\s+"(?:rad_loop_hook\.h|loop/looper_[a-z_]+\.inc\.h)"')
LOOPER_INCLUDES = [("arch", "common", "rad_loop_hook.h"),
                   ("arch", "qwen4exp_fp8", "loop", "looper_types.inc.h"),
                   ("arch", "qwen4exp_fp8", "loop", "looper_glue.inc.h")]


def stock_paths(text):
    return STOCK_PATH.sub(lambda m: m.group(1) + ("build" + m.group(2) + "rad_include"
                                                  if m.group(3) == "rad_include"
                                                  else "src" + m.group(2) + "arch"), text)


def norm(text):
    """The text's tokens (string and character literals whole; punctuation one character at a
    time, the same split for both sides)."""
    return TOKEN.findall(text)


def preprocess(args, src, out):
    cmd = list(args) + ["-E", "-P", "-o", out, src]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        sys.stdout.write(res.stderr[-3000:])
        raise SystemExit(f"preprocessing {src} failed ({res.returncode})")
    with open(out, encoding="utf-8", errors="replace") as f:
        return f.read()


def balanced(text, i):
    """The index just past the parenthesised group opening at text[i] == '(' (string and character
    literals skipped), or -1."""
    depth, n = 0, len(text)
    while i < n:
        c = text[i]
        if c in "\"'":
            j = i + 1
            while j < n and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            i = j + 1
            continue
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return -1


def keep_lines(span, repl=""):
    """`repl` on one line, then as many line breaks as `span` had, so nothing after it moves."""
    return repl.replace("\n", " ") + "\n" * span.count("\n")


def strip_hooks(text, sites):
    """The text with RAD_LOOP(...) removed, RAD_LOOP_ELSE((l), (s)) replaced by s, and the hook
    includes blanked; `sites` counts what was removed. #define lines are left alone."""
    out, i, n = [], 0, len(text)
    word = re.compile(r'(?<![\w])RAD_LOOP(_ELSE)?\s*\(')
    while i < n:
        m = word.search(text, i)
        if not m:
            out.append(text[i:])
            break
        line_start = text.rfind("\n", 0, m.start()) + 1
        if text[line_start:m.start()].lstrip().startswith("#"):
            out.append(text[i:m.end()])
            i = m.end()
            continue
        open_at = m.end() - 1
        end = balanced(text, open_at)
        if end < 0:
            raise SystemExit(f"unbalanced RAD_LOOP at offset {m.start()}")
        span = text[m.start():end]
        out.append(text[i:m.start()])
        if m.group(1):
            inner = text[open_at + 1:end - 1]
            a0 = inner.index("(")
            a1 = balanced(inner, a0)
            b0 = inner.index("(", a1)
            b1 = balanced(inner, b0)
            out.append(keep_lines(span, inner[b0 + 1:b1 - 1]))
            sites["else"] += 1
        else:
            out.append(keep_lines(span))
            sites["loop"] += 1
        i = end
    lines = "".join(out).split("\n")
    for k, ln in enumerate(lines):
        if HOOK_INCLUDE.match(ln):
            lines[k] = ""
            sites["include"] += 1
    return "\n".join(lines)


def win_split(cmd):
    """A Windows command line split as the C runtime splits it (CommandLineToArgvW's rules): quotes
    may open and close inside an argument (-I"C:/a b/c"), 2n backslashes before a quote are n
    backslashes and the quote toggles quoting, 2n+1 are n and a literal quote, and backslashes
    before anything else are themselves. shlex's non-POSIX mode splits -I"C:/a b" at the space."""
    out, cur, have, quoted, i, n = [], [], False, False, 0, len(cmd)
    while i < n:
        c = cmd[i]
        if c == "\\":
            j = i
            while j < n and cmd[j] == "\\":
                j += 1
            k = j - i
            if j < n and cmd[j] == '"':
                cur.append("\\" * (k // 2))
                if k % 2:
                    cur.append('"')
                    i = j + 1
                else:
                    i = j
                have = True
                continue
            cur.append("\\" * k)
            have = True
            i = j
            continue
        if c == '"':
            quoted = not quoted
            have = True
        elif c in " \t" and not quoted:
            if have:
                out.append("".join(cur))
                cur, have = [], False
        else:
            cur.append(c)
            have = True
        i += 1
    if have:
        out.append("".join(cur))
    return out


def stripped_tree(root, dst, sites):
    """arch/common and arch/qwen4exp_fp8 copied to dst with the hooks stripped, and dst/rad_include/
    arch as the build's rad_include/arch is (a copy of arch/common)."""
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    for sub in (("arch", "common"), ("arch", "qwen4exp_fp8")):
        src_dir = os.path.join(root, *sub)
        for d, _, files in os.walk(src_dir):
            rel = os.path.relpath(d, root)
            os.makedirs(os.path.join(dst, rel), exist_ok=True)
            for f in files:
                with open(os.path.join(d, f), "rb") as fh:
                    data = fh.read()
                if f.endswith((".h", ".hpp", ".cpp", ".inc")) and f != "rad_loop_hook.h":
                    text = data.decode("utf-8", errors="surrogateescape")
                    data = strip_hooks(text, sites).encode("utf-8", errors="surrogateescape")
                with open(os.path.join(dst, rel, f), "wb") as fh:
                    fh.write(data)
    shutil.copytree(os.path.join(dst, "arch", "common"), os.path.join(dst, "rad_include", "arch"))


def first_difference(a, b, what):
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    j = 0
    while j < min(len(a), len(b)) - i and a[-1 - j] == b[-1 - j]:
        j += 1
    lo = max(0, i - 40)
    print(f"stock qwen4exp_fp8: {what}, from token {i} ({len(a) - i - j} and {len(b) - i - j} "
          f"tokens differ):")
    wa, wb = a[lo:min(len(a) - j + 40, i + 400)], b[lo:min(len(b) - j + 40, i + 400)]
    print("\n".join(list(difflib.unified_diff(wa, wb, "hooks stripped", "now", lineterm="",
                                              n=12))[:80]))


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        return 2
    db, root, out = sys.argv[1:]
    os.makedirs(out, exist_ok=True)
    want = os.path.normcase(os.path.normpath(os.path.join(root, "arch", "qwen4exp_fp8", "qwen4exp_fp8.cpp")))
    entry = None
    for e in json.load(open(db, encoding="utf-8")):
        f = os.path.normcase(os.path.normpath(os.path.join(e["directory"], e["file"])))
        if f != want:
            continue
        cmdline = e.get("command") or " ".join(e["arguments"])
        if "qwen4exp_fp8.dir" in cmdline.replace("\\", "/") and "qwen4exp_fp8_looper" not in cmdline:
            entry = e
            break
    if not entry:
        print("the stock qwen4exp_fp8 target's compile command is not in", db)
        return 77
    private = os.path.normcase(os.path.join(root, "plugin", "looper"))
    if private in os.path.normcase(cmdline):
        print("the stock qwen4exp_fp8 compile command references", private)
        return 1
    args = entry.get("arguments") or (win_split(entry["command"]) if os.name == "nt"
                                      else shlex.split(entry["command"]))
    # Drop the output and the source: -o X, -c, and the file itself.
    keep, skip = [], False
    for a in args:
        if skip:
            skip = False
            continue
        if a == "-o":
            skip = True
            continue
        if a == "-c" or os.path.normcase(os.path.normpath(os.path.join(entry["directory"], a))) == want:
            continue
        keep.append(a)
    os.chdir(entry["directory"])
    bad = 0

    # (c) The Looper's includes give no tokens in the stock build: exactly an empty source's, which
    # the compile command's forced includes (-include / /FI) fill on their own.
    empty = os.path.join(out, "empty.cpp")
    with open(empty, "w", encoding="utf-8") as f:
        f.write("\n")
    base = norm(preprocess(keep, empty, os.path.join(out, "empty.i")))
    for parts in LOOPER_INCLUDES:
        inc = os.path.join(root, *parts)
        toks = norm(preprocess(keep, inc, os.path.join(out, parts[-1] + ".i")))
        if toks != base:
            extra = toks[len(base):] if toks[:len(base)] == base else toks
            print(f"(c) {'/'.join(parts)}: {len(toks) - len(base)} tokens beyond an empty "
                  f"source's in the stock build, want none: {' '.join(extra[:40])}")
            bad += 1

    # (a) and (b) This tree's stock TU against the same tree with the hook sites stripped.
    now = preprocess(keep, want, os.path.join(out, "now.i"))
    sites = {"loop": 0, "else": 0, "include": 0}
    strip = os.path.join(os.path.dirname(os.path.abspath(db)), "loop_stock", STRIP_DIR)
    stripped_tree(root, strip, sites)
    if sites["loop"] == 0 or sites["include"] == 0:
        print(f"(a) found no hook sites to strip ({sites}): the test no longer sees the hooks")
        return 1
    ref_args = [keep[0], "-I" + os.path.join(strip, "rad_include"),
                "-I" + os.path.join(strip, "arch", "common")] + keep[1:]
    ref = preprocess(ref_args, os.path.join(strip, "arch", "qwen4exp_fp8", "qwen4exp_fp8.cpp"),
                     os.path.join(out, "stripped.i"))
    a, b = norm(stock_paths(ref)), norm(now)
    if a != b:
        first_difference(a, b, "the hooks are not empty: the stock TU differs from the stripped one")
        bad += 1
    if bad:
        return 1
    print(f"stock qwen4exp_fp8: the hooks add nothing ({sites['loop']} RAD_LOOP sites, "
          f"{sites['else']} RAD_LOOP_ELSE sites, {sites['include']} hook includes stripped; "
          f"{len(b)} tokens equal); the Looper's includes are empty")
    return 0


if __name__ == "__main__":
    sys.exit(main())
