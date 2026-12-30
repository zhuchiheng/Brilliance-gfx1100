"""Brilliance: write plugin/qwen4/libr4d_qwen4/r4d_qwen4_rows.cpp from libr4d/r4d_rows.cpp.

libr4d_qwen4 is a delta library: it compiles only the units RadianceQwen4 changed (UNITS below) and
serves only their rows; stock libr4d, listed after it in the profiles' kernels: line, serves the rest.
The rows file is libr4d's own r4d_rows.cpp with every row whose entry points live outside those units
blanked (line numbers kept, as plugin/ernie55's rows file keeps them), plus the fork's one row-table
change (gemm_i8a8_multi_m16 up to M 64; bcb16740). Nothing else of r4d_rows.cpp changes, so a later
merge of the fork or of upstream's r4d_rows.cpp is a regeneration, not a hand merge.

A row is kept when every r4d_rad_* entry point it names (launch, scratch, init) is defined in the units.
Its weight layouts, shapes and fusion claims come from the declaration sources, which the library
builds whole. A row whose launcher is defined in the rows file itself (gemm_bf16_nt_multi, which calls
the bf16 GEMM units) is blanked too. A blanked row is served by libr4d exactly as before.

Engine rule to keep in mind (core/plugin/select.cpp, scan_rows): the first library in the kernels:
order with a matching row serves the op, whatever a later library's priorities. So for every op this
library serves, it must carry every row stock libr4d would have weighed for the same geometry:
`python -I plugin/qwen4/make_rows.py --ops` lists the ops and rows, so the check can be repeated.

  python -I plugin/qwen4/make_rows.py [--check | --ops]

--check writes nothing and exits 1 when the committed file differs from what this script writes.
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
SHARED = ROOT / "libr4d"
OVER = ROOT / "plugin" / "qwen4" / "libr4d"
OUT = ROOT / "plugin" / "qwen4" / "libr4d_qwen4" / "r4d_qwen4_rows.cpp"

UNITS = ["r4d_hc_bf16.hip", "r4d_gemm_i8a8.hip"]

# The fork's row-table edits (RadianceQwen4 bcb16740, libr4d/r4d_rows.cpp), applied to the copy.
# Stock libr4d now carries this M <= 64 cap too (TP4 Lab DeepSeek 1214 V2 port); when the old 16-row
# anchor is gone, verify the 64-row anchor is present and leave the row as is (output unchanged).
FORK_EDITS = [
    ('static const RadConstraint cGemmNtQMultiI8[] = {\n    C_GE("M", 1), C_LE("M", 16),',
     'static const RadConstraint cGemmNtQMultiI8[] = {\n    C_GE("M", 1), C_LE("M", 64),'),
    # Qwen4's own r4d_rad_gemm_i8a8_multi accepts group 128 only, so its row must not advertise
    # the group-256 IQ8R form stock libr4d added for DeepSeek 1214 V2 (otherwise this delta
    # library claims the row and stock libr4d never gets to serve it).
    ('static const RadConstraint cGemmNtQMultiI8[] = {\n    C_GE("M", 1), C_LE("M", 64), C_DIV("K", 128), C_DIV("N0", 16),\n'
     '    C_IN("group", "128 256"),',
     'static const RadConstraint cGemmNtQMultiI8[] = {\n    C_GE("M", 1), C_LE("M", 64), C_DIV("K", 128), C_DIV("N0", 16), C_EQ("group", R4D_I8_GROUP),'),
    ('    "M <= 64; K a multiple of group (128 or 256); each N a multiple of 16; every y 16-byte aligned",\n'
     '    "gemm_iq8r_nt_m16\'s: i8 A with an f32 scale per (row, group K), i8 W with a bf16 scale per ROW per group K, bf16 C",\n'
     '    R4D_PRIO_ONLY, cGemmNtQMultiI8,',
     '    "M <= 16; K a multiple of 128; each N a multiple of 16; every y 16-byte aligned",\n'
     '    "gemm_i8a8_nt_m16\'s: i8 A with an f32 scale per (row, 128 K), i8 W with a bf16 scale per ROW per 128 K, bf16 C",\n'
     '    R4D_PRIO_ONLY, cGemmNtQMultiI8,'),
]

# Brilliance's edits, so the library links without the units it doesn't build (plugin/ernie55's rows file
# makes the same three by hand). Each is (anchor regex for a function's head, replacement body lines); the
# body is replaced up to its closing brace at column 0 and padded to its old line count.
BODY_EDITS = [
    # The collectives stay in libr4d (core finds them in libr4d.dll by name); no r4d_ar_* unit here.
    (r'^RadInitFn host_init_for\(RadInitFn f\) \{$',
     ["    (void)f;   /* Brilliance: no collective rows here; libr4d serves them (plugin/qwen4/UPSTREAM.md) */",
      "    return nullptr;"]),
    (r'^extern "C" int rad_kernel_collective\(int i\) \{$',
     ["    /* Brilliance: libr4d_qwen4 declares no collectives; libr4d does (plugin/qwen4/UPSTREAM.md). */",
      "    (void)i;",
      "    return 0;"]),
    # Its row is blanked (it runs the bf16 GEMM units, which libr4d serves); the export stays so the
    # table's declarations are unchanged.
    (r'^extern "C" int r4d_rad_gemm_nt_multi\(const RadArgs\* a, RadStream s\) \{$',
     ["    (void)a; (void)s;   /* Brilliance: libr4d serves gemm_bf16_nt_multi (plugin/qwen4/UPSTREAM.md) */",
      "    return RAD_E_UNSUPPORTED;"]),
]
LINE_EDITS = [
    # Its own name and description (the loader also names a plugin by its file's stem).
    ('    "libr4d",\n    "0.5.0",\n    "the RDNA4 (gfx1201) kernel library: paged and dense attention, gated delta net, "\n'
     '    "all-reduce over P2P or a host-memory mailbox, skinny and tiled quantised GEMM, and the "\n'
     '    "rotate-and-quantise fusions",\n',
     '    "libr4d_qwen4",\n    "0.5.0",\n    "RadianceQwen4\'s libr4d units for Qwen4-35B-A3B on RDNA4: the hyper-connection kernels "\n'
     '    "(bf16 Forms G/S/B3) and the int8 GEMMs (KW=8, several-weight M <= 64); libr4d "\n'
     '    "serves everything else, collectives included",\n'),
    ("    r4d_ar_env_read();             /* Brilliance: the collectives' switches too (r4d_log.h) */\n",
     "    /* Brilliance: no r4d_ar_env_read here; the collectives' switches are libr4d's (plugin/qwen4). */\n"),
]


def apply_body_edits(text):
    lines = text.split("\n")
    for head, body in BODY_EDITS:
        idx = [i for i, l in enumerate(lines) if re.match(head, l)]
        if len(idx) != 1:
            raise SystemExit(f"make_rows: {head!r} matched {len(idx)} times")
        i = idx[0]
        j = next(k for k in range(i + 1, len(lines)) if lines[k] == "}")
        old_n = j - i - 1
        if old_n < len(body):
            raise SystemExit(f"make_rows: {head!r}: the new body is longer than the old")
        lines[i + 1:j] = body + [""] * (old_n - len(body))
    return "\n".join(lines)


HEADER = """/* Brilliance (plugin/qwen4): libr4d_qwen4's row table, generated by plugin/qwen4/make_rows.py from
 * libr4d/r4d_rows.cpp -- do not edit by hand; edit the script or the source and regenerate.
 * Rows whose entry points are outside r4d_hc_bf16.hip and r4d_gemm_i8a8.hip are blanked (line numbers
 * past this header are libr4d's); RadianceQwen4's own row change, gemm_i8a8_multi_m16 up to M 64, is
 * applied. libr4d, listed after this library in the profiles' kernels: line, serves everything else,
 * collectives included (core finds them in libr4d.dll by name). */
"""

LAYOUT = re.compile(r"r4d_rad_(un)?(re)?layout_")


def read(p):
    return p.read_text(encoding="utf-8")


def src(name):
    p = OVER / name
    return read(p if p.exists() else SHARED / name)


def strip_comments(s):
    s = re.sub(r"/\*.*?\*/", lambda m: " " * len(m.group(0)), s, flags=re.S)
    return re.sub(r"//[^\n]*", "", s)


def defined(text):
    """Names of r4d_* functions given a body in `text`."""
    t = strip_comments(text)
    out = set()
    for m in re.finditer(r"\b(r4d_\w+)\s*\(", t):
        i, depth = m.end() - 1, 0
        while i < len(t):
            c = t[i]
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        rest = t[i + 1:i + 200].lstrip()
        rest = re.sub(r"^(noexcept|const|override)\s*", "", rest)
        if rest.startswith("{"):
            out.add(m.group(1))
    return out


def skip_string(s, i):
    i += 1
    while s[i] != '"':
        i += 2 if s[i] == "\\" else 1
    return i + 1


def table_span(s):
    key = "static const RadKernelInfo kKernels[] = {"
    start = s.index(key)
    body = start + len(key)
    depth, i = 1, body
    while depth:
        if s.startswith("/*", i):
            i = s.index("*/", i) + 2
            continue
        if s.startswith("//", i):
            i = s.index("\n", i)
            continue
        c = s[i]
        if c == '"':
            i = skip_string(s, i)
            continue
        if c in "{(":
            depth += 1
        elif c in "})":
            depth -= 1
        i += 1
    return body, i - 1   # [body, close): the closing brace excluded


def entries(s, a, b):
    """(start, end) of each top-level entry in s[a:b], the trailing comma included. Preprocessor lines
    (a #define of a row macro and its continuations, #undef, #if) are never part of an entry. A macro
    row whose macro supplies its own comma ends at its closing parenthesis."""
    out, depth, i, beg = [], 0, a, None
    while i < b:
        c = s[i]
        if depth == 0 and beg is None and c == "#" and s[s.rfind("\n", 0, i) + 1:i].strip() == "":
            while True:                       # the directive and its continuation lines
                e = s.index("\n", i)
                if s[e - 1] != "\\":
                    break
                i = e + 1
            i = e
            continue
        if s.startswith("/*", i):
            i = s.index("*/", i) + 2
            continue
        if s.startswith("//", i):
            i = s.index("\n", i)
            continue
        if c == '"':
            i = skip_string(s, i)
            continue
        if c in "({" and depth == 0 and beg is None:
            j = i                             # a macro row starts at its name
            while j > a and (s[j - 1].isalnum() or s[j - 1] == "_"):
                j -= 1
            beg = j
        if c in "({":
            depth += 1
        elif c in ")}":
            depth -= 1
            if depth == 0 and c == ")":
                k = i + 1
                while k < b and s[k] in " \t\r\n":
                    k += 1
                if k >= b or s[k] != ",":
                    out.append((beg, i + 1))
                    beg = None
        elif c == "," and depth == 0 and beg is not None:
            out.append((beg, i + 1))
            beg = None
        i += 1
    if beg is not None:
        out.append((beg, b))
    return out


def blank(text):
    return "".join("\n" if ch == "\n" else "" for ch in text)


def row_name_op(ent):
    strs = re.findall(r'"([^"]*)"', strip_comments(ent))
    if ent.lstrip().startswith("{") or re.match(r"\s*ROW", ent):
        return (strs[0] if strs else "?"), (strs[1] if len(strs) > 1 else "?")
    return (strs[0] if strs else "?"), "(row macro)"


def generate():
    rows = read(SHARED / "r4d_rows.cpp")
    for old, new in FORK_EDITS:
        if rows.count(old) == 1:
            rows = rows.replace(old, new)
        elif rows.count(new) == 1:
            pass    # stock already has the fork's 64-row cap
        else:
            raise SystemExit(f"make_rows: neither the 16-row edit anchor nor the 64-row anchor applies: {old!r}")
    have = set()
    for n in UNITS:
        have |= defined(src(n))
    a, b = table_span(rows)
    kept, dropped, pieces, pos = [], [], [], a
    for beg, end in entries(rows, a, b):
        ent = rows[beg:end]
        names = set(re.findall(r"\b(r4d_rad_\w+)\b", strip_comments(ent)))
        missing = sorted(x for x in names if x not in have and not LAYOUT.match(x))
        launch = [x for x in names if not LAYOUT.match(x)]
        pieces.append(rows[pos:beg])
        if missing or not launch:
            pieces.append(blank(ent))
            dropped.append(row_name_op(ent))
        else:
            pieces.append(ent)
            kept.append(row_name_op(ent))
        pos = end
    pieces.append(rows[pos:])
    table = "".join(pieces)
    # Rows pulled in by an #include of a .inc file (DeepSeek-V4.1's r4d_ds41_*.inc) are not entries the
    # scan above can see, so the include itself goes: none of those files has a row for this library's
    # units (checked here), and their launch functions live in units this library does not build.
    def drop_inc(m):
        inc = src(m.group(1))
        names = set(re.findall(r"\b(r4d_rad_\w+)\b", strip_comments(inc)))
        if names & have:
            raise SystemExit(f"make_rows: {m.group(1)} has rows for this library's units: "
                             f"{sorted(names & have)}")
        dropped.append((m.group(1), "(included rows)"))
        return ""
    table = re.sub(r'(?m)^[ \t]*#include[ \t]+"([^"]+\.inc)"[ \t]*$', drop_inc, table)
    text = rows[:a] + table
    for old, new in LINE_EDITS:
        if text.count(old) != 1:
            raise SystemExit(f"make_rows: the line edit no longer applies: {old!r}")
        text = text.replace(old, new)
    text = HEADER + apply_body_edits(text)
    return text, kept, dropped


def main(argv):
    text, kept, dropped = generate()
    if "--ops" in argv:
        for op in sorted({op for _, op in kept}):
            print(f"{op}: kept {[n for n, o in kept if o == op]}")
            print(f"    libr4d only {[n for n, o in dropped if o == op]}")
        return 0
    if "--check" in argv:
        cur = read(OUT) if OUT.exists() else ""
        if cur != text:
            print(f"make_rows: {OUT.relative_to(ROOT)} is stale; regenerate it")
            return 1
        print(f"make_rows: {OUT.relative_to(ROOT)} is current ({len(kept)} rows)")
        return 0
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"make_rows: {len(kept)} rows kept, {len(dropped)} blanked")
    for n, op in kept:
        print(f"  kept {n} ({op})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
