#!/usr/bin/env python3
"""amdgpu_static_gate.py -- offline static gate for gfx1100 device code.

Takes a device ELF (or a *.hip.obj with an embedded AMDGPU code object), splits
.text by STT_FUNC symbol, wraps each kernel body as its own minimal ELF and
disassembles it with AMD's llvm-objdump (ROCm SDK 24).  Every word must decode
(no invalid/unknown/raw .long), and the stream must end with s_endpgm.

This is plasm's strict static gate (`toolchain/verify/amdgpu.py`, MIT, AMD),
vendored unmodified under tools/plasm-verify/, driven over OUR objects:

    python tools/amdgpu_static_gate.py build-win/hip/libr3d/CMakeFiles/libr3d.dir/r3dh_moe_gemm_iqr.hip.obj

Exit 0 = PASS (every function clean), 1 = FAIL, 2 = usage/parse error.

Why it matters: it needs no GPU, no engine restart and no 40 GiB container; it
sits in front of the GPU gates (rad-kbench 417/417, det-check, 8K speed) and
catches a mangled/lost kernel *before* the engine is touched.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENDORED = HERE / "plasm-verify" / "amdgpu.py"

# Our ROCm SDK wheel ships the LLVM the kernels were compiled with (24.0.0git).
# The system LLVM and ROCm 6.4 / portable 21 objdumps cannot decode gfx1100
# instructions emitted by it (they print them as `.long`).
OBJDUMP_CANDIDATES = [
    Path(r"E:\software\_brilliance_probe\.toolchain\rocm-venv\Lib\site-packages\_rocm_sdk_core\lib\llvm\bin\llvm-objdump.exe"),
    Path(r"E:\software\_brilliance_probe\.toolchain\rocm-venv\Lib\site-packages\_rocm_sdk_devel\lib\llvm\bin\llvm-objdump.exe"),
]

EM_AMDGPU = 224


def load_amdgpu():
    if not VENDORED.exists():
        raise SystemExit(f"missing vendored plasm gate: {VENDORED}")
    spec = importlib.util.spec_from_file_location("plasm_amdgpu", VENDORED)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def find_amdgpu_elfs(data: bytes):
    """Yield (offset, elf_slice) for every AMDGPU ELF embedded in `data`."""
    pos = 0
    while True:
        i = data.find(b"\x7fELF", pos)
        if i < 0:
            return
        pos = i + 4
        if len(data) - i < 64:
            continue
        e_type = struct.unpack_from("<H", data, i + 0x10)[0]
        e_machine = struct.unpack_from("<H", data, i + 0x12)[0]
        if e_machine != EM_AMDGPU:
            continue
        e_shoff = struct.unpack_from("<Q", data, i + 0x28)[0]
        e_shentsize = struct.unpack_from("<H", data, i + 0x3A)[0]
        e_shnum = struct.unpack_from("<H", data, i + 0x3C)[0]
        e_shstrndx = struct.unpack_from("<H", data, i + 0x3E)[0]
        if e_shentsize != 64 or e_shnum == 0 or e_shstrndx >= e_shnum:
            continue
        if i + e_shoff + e_shnum * 64 > len(data):
            continue
        yield i, data[i:]


def parse_text_funcs(elf: bytes):
    """Return (text_bytes, text_addr, [(name, bytes), ...]) for STT_FUNC symbols in .text."""
    e_shoff = struct.unpack_from("<Q", elf, 0x28)[0]
    e_shentsize = struct.unpack_from("<H", elf, 0x3A)[0]
    e_shnum = struct.unpack_from("<H", elf, 0x3C)[0]
    e_shstrndx = struct.unpack_from("<H", elf, 0x3E)[0]
    shs = [struct.unpack_from("<IIQQQQIIQQ", elf, e_shoff + i * e_shentsize) for i in range(e_shnum)]
    strtab_sh = shs[e_shstrndx]
    shstr = elf[strtab_sh[4]:strtab_sh[4] + strtab_sh[5]]

    names = {}
    for i, sh in enumerate(shs):
        n = sh[0]
        end = shstr.index(b"\0", n)
        names[shstr[n:end].decode(errors="replace")] = i
    if ".text" not in names:
        return None
    ti = names[".text"]
    t_addr, t_off, t_size = shs[ti][3], shs[ti][4], shs[ti][5]
    text = elf[t_off:t_off + t_size]

    symi = next((i for i, sh in enumerate(shs) if sh[1] == 2), None)  # SHT_SYMTAB
    if symi is None:
        return None
    sym_off, sym_size, sym_link, sym_ent = shs[symi][4], shs[symi][5], shs[symi][6], shs[symi][9]
    str_off, str_size = shs[sym_link][4], shs[sym_link][5]
    strtab = elf[str_off:str_off + str_size]

    funcs = []
    for k in range(sym_size // sym_ent):
        st_name, st_info, _other, st_shndx, st_value, st_size = struct.unpack_from("<IBBHQQ", elf, sym_off + k * sym_ent)
        if st_info & 0xF != 2 or st_shndx != ti or st_size == 0:
            continue
        end = strtab.index(b"\0", st_name)
        nm = strtab[st_name:end].decode(errors="replace")
        code = text[st_value - t_addr: st_value - t_addr + st_size]
        funcs.append((nm, code))
    return text, t_addr, funcs


def gate_elf(elf: bytes, amdgpu, objdump: str, arch: str):
    """Return (n_funcs, total_bytes, failures) ; failures = [(name, bad list)]."""
    parsed = parse_text_funcs(elf)
    if parsed is None:
        return None
    _text, _addr, funcs = parsed
    failures = []
    total = 0
    for nm, code in funcs:
        total += len(code)
        if len(code) % 4:
            failures.append((nm, [(0, f"code length {len(code)} not a multiple of 4")]))
            continue
        try:
            _first, _clean, bad, _waived = amdgpu.decode_checked(code, objdump, arch, True, "k")
        except Exception as ex:  # objdump failed on this blob
            failures.append((nm, [(0, f"decode_checked raised {ex!r}")]))
            continue
        if bad:
            failures.append((nm, bad))
    return len(funcs), total, failures


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", help="device ELF or *.hip.obj with an embedded AMDGPU ELF")
    ap.add_argument("--objdump", default=None)
    ap.add_argument("--arch", default="gfx1100")
    ap.add_argument("--json", default=None, help="write machine-readable result here")
    ap.add_argument("--selftest", action="store_true", help="also confirm that a planted invalid word fails the gate")
    args = ap.parse_args()

    amdgpu = load_amdgpu()
    objdump = args.objdump
    if not objdump:
        objdump = next((str(p) for p in OBJDUMP_CANDIDATES if p.exists()), None)
        if not objdump:
            raise SystemExit("no llvm-objdump: pass --objdump")
    data = Path(args.file).read_bytes()
    found = list(find_amdgpu_elfs(data))
    if not found:
        print(f"GATE ERROR: no AMDGPU ELF in {args.file}")
        return 2

    results = []
    for off, elf in found:
        g = gate_elf(elf, amdgpu, objdump, args.arch)
        if g is None:
            continue
        n, total, failures = g
        results.append({"offset": off, "functions": n, "bytes": total, "failures": len(failures)})
        if failures:
            print(f"GATE FAIL ({args.file} @0x{off:x}): {len(failures)}/{n} function(s), {total} bytes")
            for nm, bad in failures[:5]:
                print(f"  {nm[:90]}: {len(bad)} bad — first {bad[0][1][:140]!r}")
        else:
            print(f"GATE PASS ({args.file} @0x{off:x}): {n} functions, {total} bytes, 0 invalid words, all end s_endpgm")

    if not results:
        print(f"GATE ERROR: no .text function symbols in {args.file}")
        return 2

    if args.selftest:
        # planted failure: corrupt the first word of one function, expect bad.
        _off, elf = found[0]
        parsed = parse_text_funcs(elf)
        if parsed is None or not parsed[2]:
            print("SELFTEST FAIL: no function to corrupt")
            return 1
        nm, code = parsed[2][0]
        mutated = bytearray(code)
        mutated[0:4] = b"\xff\xff\xff\xff"
        _f, _c, bad, _w = amdgpu.decode_checked(bytes(mutated), objdump, args.arch, True, "k")
        ok = bool(bad)
        print(f"SELFTEST {'PASS' if ok else 'FAIL'}: planted invalid word -> bad={len(bad)} ({nm[:60]})")
        if not ok:
            return 1

    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1))
    return 0 if all(r["failures"] == 0 for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
