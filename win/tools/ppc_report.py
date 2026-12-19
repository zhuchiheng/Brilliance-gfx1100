"""Join PPC memory samples with the live answer, rank exits and job scheduler counters."""
import argparse
import hashlib
import json
from pathlib import Path
import re


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes()) if path.exists() else {}


def profile(folder, state):
    job = read(state / 'jobs' / (folder.name + '.json'))
    if not job or job['state'] not in ('done', 'failed') or job['id'] != folder.name:
        raise ValueError(f'not a completed scheduler job: {folder}')
    log, = folder.glob('*-server.log')
    text = log.read_text(encoding='utf-8', errors='replace')
    name = log.name.removesuffix('-server.log')
    config = folder / (name + '.yaml')
    if not config.is_file():
        raise ValueError(f'no local profile copy in {folder}')
    yaml = config.read_text(encoding='utf-8')
    memory = read(folder/'memory.json')
    peaks = job.get('peaks') or {}
    identity = read(folder/'identity.json')
    plugin = read(folder/'plugin.json')
    if plugin:
        if digest(folder/'radiance_home/architectures/gptoss.dll') != plugin['sha256'].lower():
            raise ValueError('changed architecture plugin')
        build = read(state/'jobs'/(plugin['build']+'.json'))
        if build.get('state') != 'done' or build['flags'] or build['exit'] != 0:
            raise ValueError('unverified plugin build')
        plugin['commit'] = build['commit']
    reply = read(folder/'reply.json')
    guard = read(folder/(name+'-ramguard.json'))
    rank_rows = memory.get('ranks', {})
    minimum = memory.get('min_available')
    ws = private = count = 0
    seen = {i: 0 for i in rank_rows}
    maximum = {i: 0 for i in rank_rows}
    low = None
    with (folder/'memory.jsonl').open(encoding='utf-8') as trace:
        for line in trace:
            sample = json.loads(line)
            count += 1
            low = sample['available'] if low is None else min(low, sample['available'])
            for i, values in sample['ranks'].items():
                seen[i] += 1
                maximum[i] = max(maximum[i], values['private'])
            private = max(private, sum(x['private'] for x in sample['ranks'].values()))
            ws = max(ws, sum(x['ws'] for x in sample['ranks'].values()))
    if (count != memory['samples'] or private != memory['peak_concurrent_rank_private']
            or minimum != low or any(seen[i] != row['samples'] or maximum[i] != row['private']
                                     for i, row in rank_rows.items())):
        raise ValueError(f'incomplete memory trace: {folder}')
    ranks = []
    for i, row in sorted(rank_rows.items()):
        bus = row['bus']
        rank_log = log if i == '0' else folder / (name + '-server.rank' + i + '.log')
        observed = re.findall(r'^I link: rank (\d+) \(bus (\d+)\)',
                              rank_log.read_text(encoding='utf-8', errors='replace'), re.M) if rank_log.exists() else []
        confirmed = observed == [(i, str(bus))]
        ranks.append(dict(rank=int(i), pid=row['pid'], bus=bus, samples=row['samples'],
                          bus_confirmed=confirmed,
                          peak_private_gib=round(row['private']/2**30, 3),
                          peak_working_set_gib=round(row['ws']/2**30, 3),
                          bus_peak_gib=peaks.get('vram', {}).get(str(bus)) if confirmed else None))
    live = re.findall(r'rank (\d+) pid (\d+) card \d+ bus (\d+)', text)
    verified = (identity.get('job') == folder.name and len(ranks) == 4 and
                len({r['pid'] for r in ranks}) == 4 and
                [r['pid'] for r in ranks] == identity.get('ranks') and
                [r['bus'] for r in ranks] == identity.get('buses', [3, 9, 6, 32]) and
                sorted(r['bus'] for r in ranks) == [3, 6, 9, 32] and ranks[-1]['bus'] == 32 and
                all(r['samples'] and r['bus_confirmed'] for r in ranks) and
                [(str(r['rank']),str(r['pid']),str(r['bus'])) for r in ranks] == live)
    tokens = reply.get('usage', {}).get('completion_tokens', 0)
    choices = reply.get('choices', [])
    correct = (len(choices) == 1 and 'paris' in choices[0]['text'].casefold() and
               choices[0]['finish_reason'] in ('length','stop') and 0 < tokens <= 16 and
               re.search(r' done .*finish=(?:length|stop) .*gen='+str(tokens)+r'\b', text) is not None)
    clean = ('the job ended: clean' in text and 'exit codes [0 0 0 0]' in text and
             text.rstrip().endswith('radiance exit status 0'))
    failures = [line for line in text.splitlines() if re.match(r'^E(?:\[\d+\])? ', line)]
    measured = [x for x in (round(minimum/2**30,3) if minimum else None,
                            guard.get('min_avail_gib'), peaks.get('min_avail')) if x is not None]
    success = bool(verified and correct and clean and job['state'] == 'done' and job['exit'] == 0
                   and not failures and not job['flags'] and guard.get('tripped') is False
                   and minimum >= 6*2**30 and min(measured) >= 6 and peaks['vram']['32'] <= 31.1)
    def value(pattern, source=text):
        m = re.search(pattern, source, re.M)
        return m[1] if m else None
    return dict(job=job['id'], commit=job['commit'], profile=name, yaml_sha256=digest(config),
                plugin_override=plugin or None,
                context=int(value(r'^    max-model-len: (\d+)',yaml)),
                sequences=int(value(r'^    max-num-seqs: (\d+)',yaml)),
                speculative=value(r'^I speculation: (.+)',text), scheduler_state=job['state'],
                scheduler_flags=job['flags'], tuning=job['tuning_after'], verified=success,
                loaded='I server: listening on' in text, answer_ok=correct, tokens=tokens,
                ranks_verified=verified, clean_exit=clean, ranks=ranks,
                first_server_error=failures[0] if failures else None,
                min_available_gib=min(measured, default=None),
                peak_rank_private_sum_gib=round(private/2**30,3) if ranks else None,
                peak_rank_working_set_sum_gib=round(ws/2**30,3) if ranks else None,
                bus32_peak_gib=peaks.get('vram',{}).get('32'), scheduler_job_commit_gib=peaks.get('job_gib'),
                log_sha256=digest(log), trace_sha256=digest(folder/'memory.jsonl'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('state', type=Path, help='job scheduler state directory')
    p.add_argument('folders', type=Path, nargs='+', help='completed PPC job directories')
    p.add_argument('--out', type=Path, required=True, help='new JSON report')
    args = p.parse_args()
    results = [profile(folder, args.state) for folder in args.folders]
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(results, stream, indent=2)
        stream.write('\n')
    for row in results:
        print(row['job'],row['profile'],row['verified'],row['answer_ok'],row['clean_exit'],
              row['min_available_gib'],row['bus32_peak_gib'])
