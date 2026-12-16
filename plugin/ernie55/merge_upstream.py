#!/usr/bin/env python3
"""merge_upstream.py -- take a newer RadianceErnie55 into Brilliance's ERNIE port.

Applies only what the fork changed between the base this port was taken from (UPSTREAM.md, "Base") and a newer
fork commit, file by file, with `git merge-file` (a three-way merge: ours = Brilliance's file, base = the fork's
file at the old base, theirs = the fork's file at the new commit). Brilliance's own deltas therefore survive,
and a conflict is left marked for a person to settle.

    python plugin/ernie55/merge_upstream.py --fork <clone of the fork> --new <commit> [--base <commit>] [--write]

Without --write it is a dry run: it reports, per mapped file, "unchanged upstream", "clean" or "N conflicts",
and writes nothing. With --write it rewrites each mapped file that changed upstream in place (conflict markers
included) and prints the list to review. Either way it then lists:
  * files the fork changed that this port does not map (new upstream work to classify: take, override in
    plugin/ernie55/libr4d, or leave out -- UPSTREAM.md, "Not ported");
  * rows in the merged r4d_ernie55_rows.cpp that name libr4d's collectives (r4d_rad_ar_*), which this plugin
    must not register (UPSTREAM.md, "Shared-library deviations"), so they can be blanked as before.

The fork's files are CRLF; Brilliance's are LF (.gitattributes: no conversion). Both fork sides are read as LF.
The default base is the commit this port was taken from: in Brilliance's clone it is a local merge of the fork's
main 872fcbaf and its open pull requests (UPSTREAM.md gives the recipe to recreate it in a fresh clone).
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))

# The base this port was taken from (UPSTREAM.md, "Base").
BASE = "90290c6aa048452fd089efb58fe3e28c898bc5ae"

# The plugin: fork path -> Brilliance path.
PLUGIN = {
    "libr4d_ernie55/CMakeLists.txt": "plugin/ernie55/libr4d_ernie55/CMakeLists.txt",
    "libr4d_ernie55/r4d_ernie55_rows.cpp": "plugin/ernie55/libr4d_ernie55/r4d_ernie55_rows.cpp",
}
# libr4d units the fork changed for ERNIE: the plugin builds its own copy (an overlay of main's libr4d);
# Brilliance's libr4d keeps main's.
OVERRIDES = ["r4d_ds41_walk.h", "r4d_ds41_walk.hip", "r4d_ds41_walk.inc", "r4d_ds41_walk_shapes.inc",
             "r4d_ernie_dsa.hip", "r4d_gemm_i8a8.hip", "r4d_hca.hip", "r4d_hca_mf.hip", "r4d_latent_mqa_wmma.h",
             "r4d_mla.hip"]
PLUGIN.update({"libr4d/" + f: "plugin/ernie55/libr4d/" + f for f in OVERRIDES})
# Files the port carries at the fork's own path (the fork keeps them outside its plugin too).
IN_PLACE = [
    "abi/rad_op_schemas.h",
    "arch/common/rad_block_moe_q.h", "arch/common/rad_glm_tp.h", "arch/common/rad_linear.h",
    "arch/ernie55/ernie55.cpp", "arch/ernie55/rad_block_ernie_dsa.h", "arch/ernie55/rad_block_ernie_dspark.h",
    "arch/ernie55/rad_block_ernie_hca.h", "arch/ernie55/rad_block_ernie_moe.h",
    "core/config.cpp", "core/engine_bringup.cpp", "core/place/planner.cpp",
    "docs/OPS.md",
    "kernelcommon/rad_gpu_shapes.h",
    "libavx/avx_cases.cpp", "libavx/avx_check_hand.cpp", "libavx/avx_ernie.cpp", "libavx/avx_isa.h",
    "libavx/avx_moe.cpp", "libavx/avx_quant.cpp", "libavx/avx_registry.cpp",
    "libgeneric/gen_common.h", "libgeneric/gen_router.hip", "libgeneric/gen_rows.cpp", "libgeneric/gen_shapes.cpp",
    "libref/ref_hca.cpp", "libref/ref_moe.cpp", "libref/ref_ops.h", "libref/ref_quant.cpp",
    "libref/ref_registry.cpp", "libref/ref_shapes.cpp",
    "tests/CMakeLists.txt", "tests/arch_fakes.h", "tests/config_test.cpp", "tests/ernie55_attn_test.cpp",
    "tests/ernie55_dspark_test.cpp", "tests/ernie55_ffn_test.cpp", "tests/ernie55_test.cpp", "tests/ref_test.cpp",
]
MAP = dict(PLUGIN)
MAP.update({p: p for p in IN_PLACE})

ROWS = "plugin/ernie55/libr4d_ernie55/r4d_ernie55_rows.cpp"
AR_ROW = re.compile(r"^\s*\{.*\br4d_rad_ar_\w+", re.M)


def git(fork, *args, ok=(0,)):
    p = subprocess.run(["git", "-C", fork] + list(args), capture_output=True)
    if p.returncode not in ok:
        sys.exit("git %s: %s" % (" ".join(args), p.stderr.decode(errors="replace").strip()))
    return p


def show(fork, rev, path):
    p = git(fork, "show", "%s:%s" % (rev, path), ok=(0, 128))
    return None if p.returncode else p.stdout.replace(b"\r\n", b"\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fork", required=True, help="a clone of https://github.com/Code000-211/RadianceErnie55")
    ap.add_argument("--new", required=True, help="the newer fork commit to take")
    ap.add_argument("--base", default=BASE, help="the fork commit this port was taken from (default: %(default)s)")
    ap.add_argument("--write", action="store_true", help="rewrite the mapped files in place")
    a = ap.parse_args()
    for rev in (a.base, a.new):
        if git(a.fork, "cat-file", "-e", rev + "^{commit}", ok=(0, 1, 128)).returncode:
            sys.exit("%s is not in %s (UPSTREAM.md, \"Base\", says how to recreate the base)" % (rev, a.fork))

    changed = set(git(a.fork, "diff", "--name-only", a.base, a.new).stdout.decode().split())
    review, total = [], 0
    with tempfile.TemporaryDirectory() as tmp:
        for fork_path, ours_path in sorted(MAP.items()):
            if fork_path not in changed:
                continue
            ours_file = os.path.join(ROOT, ours_path)
            base_b, new_b = show(a.fork, a.base, fork_path), show(a.fork, a.new, fork_path)
            if new_b is None:
                print("%-58s removed upstream: decide by hand" % ours_path)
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
            print("%-58s %s" % (ours_path, "clean" if n == 0 else "%d conflict(s)" % n))
            if a.write and r.stdout != ours_b:
                with open(ours_file, "wb") as f:
                    f.write(r.stdout)
                review.append(ours_path)

    unmapped = sorted(p for p in changed if p not in MAP)
    if unmapped:
        print("\nchanged upstream, not mapped by this port (classify each; UPSTREAM.md, \"Not ported\"):")
        for p in unmapped:
            print("  " + p)
    with open(os.path.join(ROOT, ROWS), encoding="utf-8") as f:
        ar = AR_ROW.findall(f.read())
    if ar:
        print("\n%s registers %d collective row(s) (r4d_rad_ar_*): libr4d owns these; blank them" % (ROWS, len(ar)))
    if a.write and review:
        print("\nrewritten, to review (conflict markers: <<<<<<< brilliance):")
        for p in review:
            print("  " + p)
    print("\n%d conflict(s) in %d mapped file(s) changed upstream%s"
          % (total, len([p for p in MAP if p in changed]), "" if a.write else " (dry run: nothing written)"))
    return 1 if total or ar else 0


if __name__ == "__main__":
    sys.exit(main())
