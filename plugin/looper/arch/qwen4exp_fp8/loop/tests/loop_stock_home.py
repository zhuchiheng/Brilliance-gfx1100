#!/usr/bin/env python3
"""loop_stock_home.py REF_HOME NOW_HOME

The looper port leaves the stock plugin home as it was: the same files, each with the same bytes.
REF_HOME is the radiance_home of a build of the commit before the port; NOW_HOME is this tree's. The
Looper's own plugins live in a home of their own (radiance_home_looper, share\\radiance-looper in a
package), which this does not read.

Brilliance's build maps every source and build path and names each DLL's PDB by file name only, so
two builds of one source differ in only the fields the linker stamps at link time. Those are masked
in every PE file (.dll, .exe) before the compare, and nothing else is:

  - the COFF header's TimeDateStamp and the optional header's CheckSum;
  - each debug-directory entry's TimeDateStamp;
  - the CodeView (RSDS) record's PDB GUID and age, which tie the DLL to its own PDB;
  - a `(build v2.9.0-<n>-g<commit>)` description a plugin records at configure time (ktqi's
    `git describe`), overwritten in place at its own length, so a description of another length
    (a `+dirty` tree) still fails the compare. That mask is enough only when both homes link ktqi
    without lld's string tail merging (plugin/ktq/CMakeLists.txt, from 2026-12-14): with it, a new id
    moves the strings beside it in .rdata, so a reference built before that change matches a newer
    build only when the two commit hashes happen to sort alike. Rebuild such a reference once.

Every other byte (code, data, imports, exports, relocations, resources, the PDB file name) must
match. Debug databases (.pdb) are not compared: they carry the build directory and the source files'
checksums, and the port changes the text (not the stock compile) of qwen4exp_fp8.cpp and the shared
blocks it hooks. The package does not ship them.

Exit 0 when the homes match, 1 when they do not (every difference is printed).
"""
import hashlib
import os
import re
import struct
import sys

SKIP_EXT = {".pdb"}
PE_EXT = {".dll", ".exe"}
DESCRIBE = re.compile(rb"\(build v\d+\.\d+\.\d+-\d+-g[0-9a-f]+(?:\+dirty)?\)")


def mask_pe(data):
    """The PE image with its link-time fields zeroed; the data unchanged when it is not a PE image."""
    b = bytearray(data)
    try:
        if b[:2] != b"MZ":
            return bytes(b)
        pe = struct.unpack_from("<I", b, 0x3C)[0]
        if b[pe:pe + 4] != b"PE\0\0":
            return bytes(b)
        coff = pe + 4
        nsec, = struct.unpack_from("<H", b, coff + 2)
        optsize, = struct.unpack_from("<H", b, coff + 16)
        struct.pack_into("<I", b, coff + 4, 0)                      # COFF TimeDateStamp
        opt = coff + 20
        magic, = struct.unpack_from("<H", b, opt)
        dd = opt + (112 if magic == 0x20B else 96)                  # data directories
        struct.pack_into("<I", b, opt + 64, 0)                      # CheckSum
        dbg_rva, dbg_size = struct.unpack_from("<II", b, dd + 6 * 8)
        secs = []
        for i in range(nsec):
            s = opt + optsize + 40 * i
            vsize, va, rsize, rptr = struct.unpack_from("<IIII", b, s + 8)
            secs.append((va, max(vsize, rsize), rptr))

        def off(rva):
            for va, size, rptr in secs:
                if va <= rva < va + size:
                    return rptr + (rva - va)
            return None

        base = off(dbg_rva) if dbg_size else None
        for k in range(dbg_size // 28 if base is not None else 0):
            e = base + 28 * k
            struct.pack_into("<I", b, e + 4, 0)                     # entry TimeDateStamp
            typ, size, _rva, ptr = struct.unpack_from("<IIII", b, e + 12)
            if typ == 2 and size >= 24 and b[ptr:ptr + 4] == b"RSDS":
                b[ptr + 4:ptr + 24] = bytes(20)                     # PDB GUID and age
    except (struct.error, IndexError):
        return bytes(data)
    return DESCRIBE.sub(lambda m: b"#" * len(m.group()), bytes(b))


def files(home):
    out = {}
    for root, _, names in os.walk(home):
        for n in names:
            ext = os.path.splitext(n)[1].lower()
            if ext in SKIP_EXT:
                continue
            full = os.path.join(root, n)
            rel = os.path.relpath(full, home).replace("\\", "/")
            with open(full, "rb") as f:
                data = f.read()
            raw = hashlib.sha256(data).hexdigest()
            masked = hashlib.sha256(mask_pe(data)).hexdigest() if ext in PE_EXT else raw
            out[rel] = (raw, masked)
    return out


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    ref, now = (files(h) for h in sys.argv[1:])
    if not ref:
        print("no files under", sys.argv[1])
        return 1
    bad = stamped = 0
    for rel in sorted(set(ref) | set(now)):
        if rel not in now:
            print("missing now:  ", rel); bad += 1
        elif rel not in ref:
            print("new now:      ", rel); bad += 1
        elif ref[rel][1] != now[rel][1]:
            print("bytes differ: ", rel); bad += 1
        elif ref[rel][0] != now[rel][0]:
            stamped += 1
    if bad:
        print(f"stock home: {bad} of {len(set(ref) | set(now))} files differ from the pre-port build")
        return 1
    print(f"stock home: {len(ref)} files, the same set, each identical to the pre-port build "
          f"({len(ref) - stamped} byte for byte, {stamped} apart from their link-time stamps; .pdb not compared)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
