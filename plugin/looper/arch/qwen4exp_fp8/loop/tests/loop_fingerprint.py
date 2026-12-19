#!/usr/bin/env python3
"""loop_fingerprint.py STOCK_REF_BIN STOCK_NOW_BIN LOOPER_BIN OUT_DIR

Radiance Looper's "no adapter is the stock program" gate (loop_tests.cmake), Brilliance's port of
loop_fingerprint.sh. Every binary is loop_graph_test built over one plugin source; `--fingerprint`
prints, for the Flash Next and Qwen4-35B geometries at TP1, TP2 and TP4, a hash of everything the
plugin declared and of every issue of five step kinds. These must be the same text:

  stock-ref     the qwen4exp_fp8 of the last commit before the port (LOOP_TEST_STOCK_REF)
  stock-now     the stock qwen4exp_fp8 as this tree builds it (no looper defines)
  looper-off    the looper build told "off" (RADIANCE_LOOP_ADAPTER=off; with nothing chosen at all
                the looper build refuses the model, which loop_graph_test checks)
  looper-t1     the looper build with LOOP_TEST_ADAPTER at one pass (when it names a file)
  looper-mb-t1  a multi-block adapter at one pass (the first of LOOP_TEST_MB_ADAPTERS)

The two one-pass variants carry a Flash Next adapter, which the looper build refuses on the
Qwen4-35B geometry (that model takes HC-Cascade), so they are compared on the Flash Next geometry
alone (`--fingerprint flash-next`) with stock-ref's Flash Next fingerprint.

Exit 0 when every variant equals stock-ref, 1 otherwise.

loop_fingerprint.py --skip REASON prints the reason and exits 77, ctest's SKIP_RETURN_CODE: what
loop_tests.cmake registers when this tree has no stock-ref to build (a public source snapshot,
whose history does not contain LOOP_TEST_STOCK_REF), so the test is listed as skipped with the reason
instead of being absent.

loop_fingerprint.py --fail REASON prints the reason and exits 1: what loop_tests.cmake registers
instead in a private checkout without that commit, which must have it.
"""
import difflib
import os
import subprocess
import sys

LOOP_ENV = ("RADIANCE_LOOP_ADAPTER", "RADIANCE_LOOP_PASSES", "RADIANCE_LOOP_ONEPASS",
            "RADIANCE_LOOP_BLOCK_PASSES", "RADIANCE_HC_CASCADE_ADAPTER")


def run(binary, out_path, extra=None, only=None):
    env = {k: v for k, v in os.environ.items() if k not in LOOP_ENV}
    env.update(extra or {})
    res = subprocess.run([binary, "--fingerprint"] + ([only] if only else []), env=env,
                         capture_output=True, text=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(res.stdout)
    if res.returncode != 0:
        print(f"{os.path.basename(binary)} --fingerprint exited {res.returncode}:\n{res.stderr[-2000:]}")
        return None
    return res.stdout


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--skip":
        print(f"skipped: {sys.argv[2]}")
        return 77
    if len(sys.argv) == 3 and sys.argv[1] == "--fail":
        print(f"FAIL: {sys.argv[2]}")
        return 1
    if len(sys.argv) != 5:
        print(__doc__)
        return 2
    stock_ref, stock_now, looper, out = sys.argv[1:]
    os.makedirs(out, exist_ok=True)
    ref = run(stock_ref, os.path.join(out, "stock-ref.txt"))
    if not ref or not ref.strip():
        print("the stock fingerprint is empty")
        return 1
    variants = {
        "stock-now": run(stock_now, os.path.join(out, "stock-now.txt")),
        "looper-off": run(looper, os.path.join(out, "looper-off.txt"), {"RADIANCE_LOOP_ADAPTER": "off"}),
    }
    refs = {name: ref for name in variants}
    flash_ref = None
    adapter = os.environ.get("LOOP_TEST_ADAPTER", "")
    mb = os.environ.get("LOOP_TEST_MB_ADAPTERS", "").split(";")[0]
    if (adapter and os.path.isfile(adapter)) or (mb and os.path.isfile(mb)):
        flash_ref = run(stock_ref, os.path.join(out, "stock-ref-flash-next.txt"), only="flash-next")
        if not flash_ref or not flash_ref.strip():
            print("the stock Flash Next fingerprint is empty")
            return 1
    if adapter and os.path.isfile(adapter):
        variants["looper-t1"] = run(looper, os.path.join(out, "looper-t1.txt"),
                                    {"RADIANCE_LOOP_ADAPTER": adapter, "RADIANCE_LOOP_PASSES": "1",
                                     "RADIANCE_LOOP_ONEPASS": "0"}, only="flash-next")
        refs["looper-t1"] = flash_ref
    else:
        print("no adapter (LOOP_TEST_ADAPTER): the one-pass variant is not checked")
    if mb and os.path.isfile(mb):
        variants["looper-mb-t1"] = run(looper, os.path.join(out, "looper-mb-t1.txt"),
                                       {"RADIANCE_LOOP_ADAPTER": mb, "RADIANCE_LOOP_PASSES": "1",
                                        "RADIANCE_LOOP_ONEPASS": "0"}, only="flash-next")
        refs["looper-mb-t1"] = flash_ref
    rc = 0
    for name, text in variants.items():
        want = refs[name]
        if text == want:
            label = "stock-ref" if want is ref else "stock-ref, Flash Next geometry"
            print(f"fingerprint {name} == {label} ({len(want.splitlines())} lines)")
            continue
        rc = 1
        print(f"fingerprint {name} DIFFERS from stock-ref:")
        if text is None:
            continue
        diff = list(difflib.unified_diff(want.splitlines(), text.splitlines(), "stock-ref", name,
                                         lineterm=""))
        print("\n".join(diff[:40]))
    return rc


if __name__ == "__main__":
    sys.exit(main())
