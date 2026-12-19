#!/usr/bin/env python3
"""loop_golden.py --adapter CKPT --out DIR [--sums golden.sha256]

Brilliance: writes loop_module_test's golden vectors (LOOP_TEST_GOLDEN) from the phase 1 reference
beside this file (loop_ref.py, make_golden.py; README.md says where they come from), then checks
every .npy against golden.sha256, the hashes of the reference's own goldens. A differing file means
the reference (or numpy's arithmetic) moved, so the test's truth moved: it fails, it does not pass
quietly. 72 cases, 288 files, 20.6 MiB, about a second.

Exit 0: written and checked, or nothing written because there is no adapter or no numpy (then
loop_module_test finds no goldens and skips, as it did before; a fixture that skipped would leave it
"Not Run", which CTest counts as a failure). Exit 1: a file differs from golden.sha256 or is missing.
"""
import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=os.environ.get("LOOP_TEST_ADAPTER", ""))
    ap.add_argument("--out", required=True)
    ap.add_argument("--sums", default=os.path.join(HERE, "golden.sha256"))
    a = ap.parse_args()
    if not a.adapter or not os.path.isfile(a.adapter):
        print(f"nothing written: no adapter ({a.adapter or 'LOOP_TEST_ADAPTER unset'}); loop_module_test skips")
        return 0
    try:
        import numpy as np
    except ImportError:
        print("nothing written: this Python has no numpy; loop_module_test skips")
        return 0
    sys.dont_write_bytecode = True  # no __pycache__ in the source tree
    sys.path.insert(0, HERE)
    import loop_ref as L
    import make_golden as G

    arr, man = G.build(L.load_safetensors(a.adapter))
    files = {}
    for rel, v in sorted(arr.items()):
        p = os.path.join(a.out, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        np.save(p, np.ascontiguousarray(v, dtype="<f4"))
        with open(p, "rb") as f:
            files[rel] = hashlib.sha256(f.read()).hexdigest()
    man["adapter"] = {"path": a.adapter}
    man["files"] = {r: {"shape": list(arr[r].shape), "sha256": h} for r, h in files.items()}
    with open(os.path.join(a.out, "manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(man, f, indent=1)

    want = {}
    with open(a.sums, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                h, rel = line.split(None, 1)
                want[rel.strip().lstrip("*")] = h
    bad = [r for r in sorted(set(want) | set(files)) if want.get(r) != files.get(r)]
    for r in bad:
        print(f"differs: {r} (want {want.get(r, 'none')}, got {files.get(r, 'none')})")
    tot = sum(os.path.getsize(os.path.join(a.out, r)) for r in files)
    print(f"{len(man['cases'])} cases, {len(files)} files, {tot / 2**20:.1f} MiB -> {a.out}; "
          f"{len(files) - len(bad)} of {len(want)} match golden.sha256 (numpy {np.__version__})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
