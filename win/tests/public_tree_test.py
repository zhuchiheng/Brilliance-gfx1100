"""The build, its tests and its tools must not read what the public source snapshot leaves out.

A release is built from a snapshot of this tree without the EXCLUDE entries of
win/investigations/release/make-snapshot.py. A configure step, build rule or test that reads one of
them passes here and fails only in the release's public build (2026.12.14: the private overlay review
read win/investigations/upstream-pairs.tsv). Three checks, private tree only:

1. Every kept CMake file and script (CMakeLists.txt, .cmake, .py, .ps1, .sh, .cmd, .js ...) is
   searched for each excluded entry's name; a mention must be listed in ALLOW with the reason it is
   not reached from a public tree (guarded by an existence check, a comment, a detection pattern).
2. The overlay review that configure runs (win/cmake/private_overlay.py, every plugin with an
   overlay.tsv) runs in this process under an audit hook; any file it opens or lists under an
   excluded entry fails the test, however the path was built.
3. The shipped assignment ledger (win/upstream/upstream-paths.tsv) names no excluded file, and the
   private one (win/investigations/upstream-paths-internal.tsv) names only excluded files.

Not covered: compiled code that reads files at run time, CMake paths assembled from variables,
child processes of the overlay review (make_rows.py, checked by 1 as text), and reads that need Git
history; the release's public build and host suite remain the full check.
"""

import ast
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / 'win/investigations/release/make-snapshot.py'
SELF = 'win/tests/public_tree_test.py'  # names every entry; not scanned
sys.path.insert(0, str(ROOT / 'win/cmake'))
import private_overlay  # noqa: E402

SCRIPT = re.compile(r'(^|/)CMakeLists\.txt$|\.(cmake|cmake\.in|py|ps1|psm1|sh|cmd|bat|js|mjs)$', re.I)
# (kept file, excluded entry) -> why the mention is not a read from a public tree.
ALLOW = {
    ('win/tests/CMakeLists.txt', 'win/tools/ab_bench.py'): 'registered only if(EXISTS) beside the harness',
    ('win/tests/CMakeLists.txt', 'win/tools/ab_bench_test.py'): 'registered only if(EXISTS) beside the harness',
    ('win/tests/CMakeLists.txt', 'win/tools/speedcard.py'): 'registered only if(EXISTS) beside the harness',
    ('win/tests/CMakeLists.txt', 'win/tools/speedcard_test.py'): 'registered only if(EXISTS) beside the harness',
    ('win/tests/serve_sandbox_test.ps1', 'win/profiles/red/'): 'Test-Path first; the public branch asserts the refusal',
    ('win/serve.ps1', 'win/profiles/red/'): 'run-time fallback after Test-Path; never at build or test',
    ('win/tools/serve-pipe.ps1', 'win/profiles/red/'): 'run-time fallback after Test-Path; never at build or test',
    ('win/tools/upstream_inventory.py', 'win/investigations/'): 'the private audit (UPSTREAMS.md, the private '
        'ledger); upstream_inventory_test skips it in the public snapshot, whose history lacks the pin',
    ('win/tools/docs_check.py', 'win/investigations/'): 'a pattern that refuses internal citations',
    ('win/tools/docs_check.py', 'win/UPSTREAM-UPDATE.md'): 'a pattern that refuses internal citations',
    ('win/tools/docs_check.py', 'PLAN.md'): 'a pattern that refuses internal citations',
    ('win/tools/gate_runner.py', 'win/investigations/'): 'a comment',
    ('win/tools/build-identity.ps1', 'win/investigations/'): 'a comment',
    ('win/tools/scoop_manifest.py', 'win/investigations/'): 'a docstring',
    ('win/tools/reach_sweep.py', 'win/UPSTREAM-UPDATE.md'): 'a docstring',
    ('win/tools/devcode_compare.py', 'PLAN.md'): 'a docstring',
    ('tools/hy4flash_ready.py', 'PLAN.md'): 'a docstring',
    ('tests/CMakeLists.txt', 'AGENTS.md'): 'a comment',
    ('win/ffmpeg/ports/ffmpeg/portfile.cmake', 'PLAN.md'): 'a comment',
    ('win/tests/upstream_inventory_test.py', 'win/investigations/'): 'tells the private tree from the snapshot',
}
INTERNAL_PATHS = 'win/investigations/upstream-paths-internal.tsv'


def exclude():
    tree = ast.parse(SNAPSHOT.read_text(encoding='utf-8'))
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', None) == 'EXCLUDE':
            return [entry for entry, _ in ast.literal_eval(node.value)]
    raise AssertionError(f'no EXCLUDE list in {SNAPSHOT}')


def excluded(path, entries):
    return next((e for e in entries if path == e or (e.endswith('/') and path.startswith(e))), None)


def mention(entry):
    """How a script names the entry: a file by its name, a folder by its path below the top level,
    with either separator, absolute or relative."""
    parts = entry.rstrip('/').split('/')
    if not entry.endswith('/'):
        return re.compile(r'(?<![\w.-])' + re.escape(parts[-1]) + r'(?![\w-])', re.I)
    tail = parts[1:] if len(parts) > 1 else parts
    return re.compile(r'[/\\]+'.join(map(re.escape, tail)) + r'[/\\]', re.I)


def static_check(entries, errors):
    files = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode('utf-8').split('\0')
    patterns = {entry: mention(entry) for entry in entries}
    for probe, entry in (('root / "win/investigations/upstream-pairs.tsv"', 'win/investigations/'),
                         (r"Join-Path $PSScriptRoot '..\profiles\red\x.yaml'", 'win/profiles/red/'),
                         ('import speedcard.py', 'win/tools/speedcard.py')):
        assert patterns[entry].search(probe), f'mention pattern misses {probe!r}'
    used = set()
    for path in files:
        if not path or path == SELF or excluded(path, entries) or not SCRIPT.search(path):
            continue
        source = ROOT / path
        if not source.is_file():
            continue
        text = source.read_text(encoding='utf-8', errors='replace')
        for entry, pattern in patterns.items():
            match = pattern.search(text)
            if not match:
                continue
            if (path, entry) in ALLOW:
                used.add((path, entry))
                continue
            line = text.count('\n', 0, match.start()) + 1
            errors.append(f'{path}:{line}: names {entry!r}, which the public snapshot leaves out; move the '
                          f'file to a shipped path, guard the read for the public tree, or list it in ALLOW')
    for key in sorted(ALLOW.keys() - used):
        errors.append(f'stale ALLOW entry: {key}')


def dynamic_check(entries, errors):
    seen, active = [], [False]

    def hook(event, args):
        if active[0] and event in ('open', 'os.listdir', 'os.scandir') and args and \
                isinstance(args[0], (str, bytes, os.PathLike)):
            seen.append(os.fsdecode(args[0]))
    sys.addaudithook(hook)

    def reads(action):
        seen.clear()
        active[0] = True
        failure = None
        try:
            action()
        except Exception as error:  # a review that fails still shows what it read
            failure = error
        finally:
            active[0] = False
        found = set()
        for name in seen:
            path = (ROOT / name).resolve() if not os.path.isabs(name) else Path(name).resolve()
            if ROOT in path.parents:
                rel = path.relative_to(ROOT).as_posix()
                if excluded(rel, entries) or excluded(rel + '/', entries):
                    found.add(rel)
        return found, failure

    if SNAPSHOT.relative_to(ROOT).as_posix() not in reads(SNAPSHOT.read_bytes)[0]:
        raise AssertionError('the audit hook missed a read of an excluded file')
    projects = sorted(path.parent.name for path in (ROOT / 'plugin').glob('*/overlay.tsv'))
    if not projects:
        errors.append('no overlay projects found')
    for project in projects:
        found, failure = reads(lambda: private_overlay.prepare(ROOT, project))
        for rel in sorted(found):
            errors.append(f'the {project} overlay review (configure) reads {rel}, which the public snapshot leaves out')
        if failure:
            errors.append(f'the {project} overlay review failed: {failure}')
    print(f'overlay reviews checked: {", ".join(projects)}')


def ledger_check(entries, errors):
    def keys(rel):
        lines = (ROOT / rel).read_text(encoding='utf-8').splitlines()
        if not lines or lines[0] != 'path\tstate\trule\tsource':
            raise AssertionError(f'{rel}: unexpected columns')
        return [line.split('\t', 1)[0] for line in lines[1:]]
    for path in keys('win/upstream/upstream-paths.tsv'):
        if excluded(path, entries):
            errors.append(f'win/upstream/upstream-paths.tsv ships but names {path}; assign it in {INTERNAL_PATHS}')
    for path in keys(INTERNAL_PATHS):
        if not excluded(path, entries):
            errors.append(f'{INTERNAL_PATHS} is private but assigns {path}, which ships; '
                          f'assign it in win/upstream/upstream-paths.tsv')


def main():
    if not SNAPSHOT.is_file():
        if (ROOT / 'BRILLIANCE-CHANGES.txt').is_file():
            print('skipped: this is the public source snapshot, which carries no exclusion list to check against')
            return 77
        sys.exit(f'{SNAPSHOT} is missing from the private tree')
    entries = exclude()
    errors = []
    static_check(entries, errors)
    dynamic_check(entries, errors)
    ledger_check(entries, errors)
    if errors:
        sys.exit('\n'.join(errors))
    print(f'{len(entries)} excluded entries: no unexplained reads from kept build, test or tool files')
    return 0


if __name__ == '__main__':
    sys.exit(main())
