"""Sample a local Windows PPC run from its rank log. No driver calls or process control."""
import argparse
import ctypes as ct
from ctypes import wintypes as wt
import json
from pathlib import Path
import re
import time


class Counters(ct.Structure):
    _fields_ = [('size', wt.DWORD), ('faults', wt.DWORD)] + [
        (name, ct.c_size_t) for name in (
            'peak_ws', 'ws', 'peak_paged', 'paged', 'peak_nonpaged', 'nonpaged',
            'pagefile', 'peak_pagefile', 'private')]


class Memory(ct.Structure):
    _fields_ = [('size', wt.DWORD), ('load', wt.DWORD)] + [
        (name, ct.c_ulonglong) for name in (
            'total', 'available', 'commit_limit', 'commit_free', 'virtual', 'virtual_free', 'extended')]


def windows():
    k = ct.WinDLL('kernel32', use_last_error=True)
    k.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
    k.OpenProcess.restype = wt.HANDLE
    k.CloseHandle.argtypes = [wt.HANDLE]
    k.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]
    k.QueryFullProcessImageNameW.argtypes = [wt.HANDLE, wt.DWORD, wt.LPWSTR, ct.POINTER(wt.DWORD)]
    k.K32GetProcessMemoryInfo.argtypes = [wt.HANDLE, ct.POINTER(Counters), wt.DWORD]
    k.GlobalMemoryStatusEx.argtypes = [ct.POINTER(Memory)]
    return k


def attach(k, pid, expected):
    handle = k.OpenProcess(0x100000 | 0x1000 | 0x10, False, pid)
    if not handle:
        raise ct.WinError(ct.get_last_error())
    path = ct.create_unicode_buffer(32768)
    size = wt.DWORD(len(path))
    if (not k.QueryFullProcessImageNameW(handle, 0, path, ct.byref(size)) or
            Path(path.value) != expected):
        k.CloseHandle(handle)
        raise RuntimeError(f'unexpected image for pid {pid}')
    return handle


def bindings(text):
    for line in text.splitlines():
        if 'process-per-card: job ' in line and 'rank 0 serves' in line:
            rows = [tuple(map(int, row)) for row in re.findall(
                r'rank (\d+) pid (\d+) card \d+ bus (\d+)\b', line)]
            if (len(rows) not in (2, 4) or [r for r, _, _ in rows] != list(range(len(rows)))
                    or len({p for _, p, _ in rows}) != len(rows)
                    or len({b for _, _, b in rows}) != len(rows)):
                raise ValueError('invalid PPC rank header')
            return rows
    return []


def sample(log, image, output, stop, parent):
    k = windows()
    owner = k.OpenProcess(0x100000, False, parent)
    if not owner:
        raise ct.WinError(ct.get_last_error())
    handles, peaks = {}, {}
    mem = Memory(ct.sizeof(Memory))
    started = time.monotonic()
    minimum = None
    max_private = samples = 0
    try:
        with output.with_suffix('.jsonl').open('x', encoding='utf-8') as trace:
            while not stop.exists() and k.WaitForSingleObject(owner, 0) == 258:  # WAIT_TIMEOUT
                if not handles and log.exists():
                    rows = bindings(log.read_text(encoding='utf-8', errors='replace'))
                    for rank, pid, bus in rows:
                        handles[rank] = attach(k, pid, image)
                        peaks[rank] = dict(pid=pid, bus=bus, private=0, ws=0, samples=0)
                if not k.GlobalMemoryStatusEx(ct.byref(mem)):
                    raise ct.WinError(ct.get_last_error())
                minimum = mem.available if minimum is None else min(minimum, mem.available)
                current = {}
                for rank, handle in handles.items():
                    if k.WaitForSingleObject(handle, 0) != 258:
                        continue
                    m = Counters(ct.sizeof(Counters))
                    if not k.K32GetProcessMemoryInfo(handle, ct.byref(m), m.size):
                        if k.WaitForSingleObject(handle, 0) != 258:
                            continue
                        raise ct.WinError(ct.get_last_error())
                    current[rank] = dict(private=m.private, ws=m.ws)
                    peak = peaks[rank]
                    peak['private'] = max(peak['private'], m.private)
                    peak['ws'] = max(peak['ws'], m.peak_ws)
                    peak['samples'] += 1
                max_private = max(max_private, sum(x['private'] for x in current.values()))
                samples += 1
                print(json.dumps(dict(seconds=round(time.monotonic()-started, 3),
                                      available=mem.available, ranks=current)), file=trace, flush=True)
                time.sleep(.2)
    finally:
        for handle in handles.values():
            k.CloseHandle(handle)
        k.CloseHandle(owner)
        with output.open('x', encoding='utf-8') as f:
            json.dump(dict(units='bytes', interval_s=.2, samples=samples, ranks=peaks,
                           min_available=minimum, peak_concurrent_rank_private=max_private), f, indent=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path, help='supervisor server log')
    parser.add_argument('image', type=Path, help='expected rank executable')
    parser.add_argument('output', type=Path, help='new .json file, with .jsonl samples alongside')
    parser.add_argument('stop', type=Path, help='sentinel created by the runner on shutdown')
    parser.add_argument('parent', type=int, help='runner PID')
    args = parser.parse_args()
    sample(args.log, args.image.resolve(strict=True), args.output, args.stop, args.parent)
