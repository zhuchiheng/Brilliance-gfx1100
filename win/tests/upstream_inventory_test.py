"""Exercise the real checkout and corrupt copies of its tree, never the checkout."""

from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'win/tools'))
import upstream_inventory as inventory


def require(errors, message):
    if not any(error.startswith(message) for error in errors):
        raise AssertionError(f'expected {message!r}, got {errors!r}')
    print(f'detected {message}')


def main():
    # History-free checks first: they hold in every tree, the public source included.
    subprocess.run([sys.executable, '-I', '-B', str(ROOT / 'plugin/qwen4/make_rows.py'), '--check'], check=True)
    subprocess.run([sys.executable, '-I', '-B', str(ROOT / 'plugin/qwen4/overlay_test.py')], check=True)
    # The audit compares HEAD with the embedded Radiance pin through Git history and reads private
    # inputs (win/investigations/). Only the public source lacks both: it is a snapshot whose history
    # starts at its own first commit. The private tree never skips.
    if not (ROOT / 'win/investigations').is_dir() and (ROOT / 'BRILLIANCE-CHANGES.txt').is_file():
        print('skipped the history-dependent upstream audit: this is the public source snapshot, whose '
              'history does not contain the Radiance pin; the generator and overlay checks passed')
        return 77
    if (not (ROOT / '.git').exists() or not shutil.which('git')
            or inventory.git('rev-parse', '--is-shallow-repository').strip() == b'true'):
        if (ROOT / 'win/investigations').is_dir():
            sys.exit('upstream inventory: the private tree needs a local Git checkout with full history')
        print('upstream inventory needs a local Git checkout with full history')
        return 77
    head = inventory.git('rev-parse', 'HEAD').decode().strip()
    tree = inventory.catalog(head)
    report = inventory.audit(tree, head)
    if report['errors']:
        sys.exit('\n'.join(report['errors']))
    print(f'checked {head} against {report["base"]}: {len(report["changed"])} paths, {len(report["pairs"])} inputs')
    scratch = tree.copy()
    scratch['win/tools/unclassified.py'] = tree['win/tools/upstream_inventory.py']
    del scratch['win/device/hip_copy.hip']
    del scratch['win/serve.ps1']
    scratch['libr4d/r4d_common.h'] = tree['libr4d/r4d_chain.h']
    scratch['abi/rad_abi.h'] = tree['abi/rad_builder.h']
    scratch['abi/rad_abi_layout_rows.h'] = tree['abi/rad_builder.h']
    del scratch['plugin/qwen4/libr4d/r4d_emit.h']
    scratch['cmake/RadSimdLevels.cmake'] = tree['cmake/RadAddPlugin.cmake']
    scratch['plugin/ernie55/libr4d/r4d_ds41_walk.h'] = tree['libr4d/r4d_ds41_walk.h']
    scratch['plugin/ernie55/make_rows.py'] = tree['plugin/qwen4/make_rows.py']
    errors = inventory.audit(scratch, head)['errors']
    require(errors, 'unclassified A: win/tools/unclassified.py')
    require(errors, 'missing pair: win/device/hip_copy.hip')
    require(errors, 'stale exception: win/serve.ps1')
    require(errors, 'changed paired input: libr4d/r4d_common.h')
    require(errors, 'changed paired input: abi/rad_abi.h')
    require(errors, 'changed paired input: abi/rad_abi_layout_rows.h')
    require(errors, 'qwen4: override mapping mismatch: plugin/qwen4/libr4d/r4d_emit.h')
    require(errors, 'changed paired input: cmake/RadSimdLevels.cmake')
    require(errors, 'changed paired input: plugin/ernie55/libr4d/r4d_ds41_walk.h')
    require(errors, 'ernie55: missing overlay generator')

    for path, rule in [('oai.cpp', 'client-oai'), ('oai_anthropic.cpp', 'client-messages'),
                       ('server.cpp', 'client-stop')]:
        if report['assignments']['core/server/' + path]['rule'] != rule:
            raise AssertionError(f'missing Windows client seam: {path}')
    for peers in ('', 'unknown', 'client-stop', 'scheduler scheduler'):
        rules = report['rules'].copy()
        rules['client-stop'] = dict(rules['client-stop'], review_with=peers)
        errors = []
        inventory.classify(report['changed'], set(report['sweeps']), rules, report['assignments'], errors)
        require(errors, 'invalid review dependencies: client-stop:')

    before = inventory.catalog(report['base'])
    scratch = tree.copy()
    scratch['libr4d/r4d_hca_mf.hip'] = tree['plugin/ernie55/libr4d/r4d_hca_mf.hip']
    try:
        inventory.check_projects(before, scratch, report['assignments'], report['pairs'], [])
    except ValueError as error:
        require([str(error)], 'orphan override or unexplained replacement: r4d_hca_mf.hip')
    else:
        raise AssertionError('accepted a stock peer for an ERNIE-only kernel')

    before['kernelcommon/rad_ar_entry.h'] = tree['libr4d/r4d_chain.h']
    errors = []
    inventory.check_pairs(before, tree, report['pairs'], errors)
    require(errors, 'changed paired input: kernelcommon/rad_ar_entry.h')

    def mutated(path):
        text = inventory.git('cat-file', 'blob', tree[path][2]).decode()
        return (text.replace('int r4d_ar_traffic_rank(int rank', 'int r4d_ar_traffic_rank(short rank')
                .replace('int r4d_rad_ar_oneshot_2rank_exact(', 'int renamed_oneshot(')
                .replace('hipMemcpyAsync(d + cd, f + cs, (size_t)cb, hipMemcpyDefault, hs)',
                         'hipMemcpyAsync(d + cd, f + cs, (size_t)cb, hipMemcpyDefault, nullptr)')
                .replace('r[blockIdx.x - prefix_blocks]', 'r[blockIdx.x]')
                .replace('t.aux = ranges;', 't.aux = nullptr;'))

    errors = []
    inventory.check_transport(mutated, errors)
    require(errors, 'collective entry mismatch: r4d_ar_traffic_rank')
    require(errors, 'collective entry coverage changed:')
    for path in ('core/device/host.cpp', 'win/device/hipnative.cpp', 'win/device/hip_copy.hip'):
        require(errors, f'ranged copy drift: {path}:')
    return 0


if __name__ == '__main__':
    sys.exit(main())
