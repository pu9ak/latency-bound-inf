"""Individual-source controls, complete outcomes, and paired independent starts."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np


def quantiles(values):
    x = np.asarray([v for v in values if v is not None], dtype=float)
    if not len(x):
        return dict(n=0, unavailable='no observations')
    q = np.quantile(x, [.5, .95, .99], method='linear')
    return dict(n=len(x), mean_ms=float(x.mean()), p50_ms=float(q[0]), p95_ms=float(q[1]),
                p99_ms=float(q[2]), max_ms=float(x.max()), p99_minus_p50_ms=float(q[2]-q[0]))


def paired_test(pairs):
    def stat(a, b):
        return float(np.quantile(np.concatenate(a), .99)-np.quantile(np.concatenate(b), .99))
    observed = stat([p[0] for p in pairs], [p[1] for p in pairs])
    null = [stat([p[f] for p, f in zip(pairs, flags, strict=True)],
                 [p[1-f] for p, f in zip(pairs, flags, strict=True)])
            for flags in itertools.product((0, 1), repeat=len(pairs))]
    return dict(effect_ms=observed, exact_two_sided_p=sum(abs(v) >= abs(observed)-1e-10 for v in null)/len(null),
                permutations=len(null))


def load_cell(path):
    manifest = json.loads((path/'manifest.json').read_text())
    records = [json.loads(line) for line in (path/'records.jsonl').read_text().splitlines()]
    return manifest, records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    plan = json.loads((args.root/'protocol.json').read_text())
    state = json.loads((args.root/'progress.json').read_text())
    assert state['status'] == 'collection-complete', 'No interim significance decision'
    assert state['clock_restore']['verified']
    rows, cells, groups, queries = [], [], {}, []
    for entry in state['completed']:
        report = json.loads(Path(entry['records']).read_text())
        assert report['complete'] and entry['returncode'] == 0
        job = report['job']
        for cell in report['cells']:
            manifest, records = load_cell(Path(cell['directory']))
            assert cell['complete'] and manifest['complete']
            source = cell['arm']['source']
            key = (job['stack'], job['load'], source, job['block'])
            warm = manifest['warmup_frames']
            calls = cell['client_calls'][warm:]
            native = cell['native_calls'][warm:]
            policy = cell['policy_calls'][warm:]
            sent = sorted([r for r in records if r['t_send'] is not None], key=lambda r: r['t_send'])
            assert len(calls) == len(sent), 'CPU reference calls do not match controller submissions'
            if job['stack'] == 'A':
                assert len(native) == len(sent)
            else:
                assert len(policy) == len(sent)
            metered = {}
            for index, (r, call) in enumerate(zip(sent, calls, strict=True)):
                value = dict(controller_process_cpu_ms=call['process_cpu_ns']/1e6,
                             event_loop_thread_cpu_ms=call['main_thread_cpu_ns']/1e6,
                             controller_pid=call['pid'])
                if job['stack'] == 'A':
                    b = native[index]['boundary']
                    value.update(native_process_cpu_ms=call['server_process_cpu_ns']/1e6,
                                 native_engine_cpu_ms=b['process_cpu_ns']/1e6 if b else None,
                                 native_pid=b['pid'] if b else None)
                else:
                    p = policy[index]
                    value.update(policy_process_cpu_ms=p['process_cpu_ns']/1e6 if 'process_cpu_ns' in p else None,
                                 policy_worker_cpu_ms=p['worker_cpu_ns']/1e6 if 'worker_cpu_ns' in p else None,
                                 outside_policy_process_cpu_ms=(call['process_cpu_ns']-p['process_cpu_ns'])/1e6 if 'process_cpu_ns' in p else None,
                                 action_sha256=p.get('action_sha256'))
                for helper, counter in call.get('source_helper_cpu', {}).items():
                    value[helper+'_process_cpu_ms'] = counter['cpu_ns']/1e6
                    value[helper+'_pid'] = counter['pid']
                metered[r['req_id']] = value
            local = []
            for r in records:
                answered = r['outcome'] == 'ok' and r['t_usable'] is not None
                scored = r['deadline'] is not None
                row = dict(stack=job['stack'], load=job['load'], source=source, block=job['block'],
                           req_id=r['req_id'], input_id=r['tile_id'], control_tick=r['control_tick'],
                           outcome=r['outcome'], deadline_scored=scored,
                           missed=scored and (not answered or r['t_usable'] > r['deadline']),
                           feeder_ms=(r['t_arrival']-r['t_scheduled'])*1000,
                           application_ms=(r['t_usable']-r['t_scheduled'])*1000 if answered else None,
                           engine_ms=(r['t_engine_ready']-r['t_engine_submit'])*1000 if r['t_engine_ready'] is not None else None,
                           outside_policy_elapsed_ms=((r['t_engine_start']-r['t_scheduled'])+(r['t_usable']-r['t_engine_ready']))*1000 if job['stack']=='B' and answered else None,
                           deadline_slack_ms=(r['deadline']-r['t_usable'])*1000 if scored and answered else None,
                           near_cutoff=scored and answered and abs(r['deadline']-r['t_usable']) <= .002,
                           **metered.get(r['req_id'], {}))
                rows.append(row); local.append(row)
            groups[key] = local
            ticks = manifest.get('control_ticks', [])
            count = dict(stack=job['stack'], load=job['load'], source=source, block=job['block'],
                         directory=cell['directory'], records=len(records), sent=len(sent),
                         answers=sum(r['outcome']=='ok' for r in records),
                         scored=sum(r['deadline_scored'] for r in local), misses=sum(r['missed'] for r in local),
                         emitter_faults=len(manifest.get('emitter_faults', [])),
                         dispatch_ticks=len(ticks), empty_ticks=sum(t['command'] is None for t in ticks),
                         dispatch_lateness=quantiles([(t['dispatch']-t['scheduled'])*1000 for t in ticks]),
                         near_cutoff_ids=[r['req_id'] for r in local if r['near_cutoff']],
                         nominal_stall_s=sum(t['command'] is None for t in ticks)/30)
            count['cpu'] = quantiles([r.get('controller_process_cpu_ms') for r in local])
            count['feeder'] = quantiles([r['feeder_ms'] for r in local])
            cells.append(count)
            for q in cell.get('query_calls', []):
                queries.append(dict(stack=job['stack'], load=job['load'], source=source, block=job['block'], **q))
    conditions = {}
    for stack in ('A', 'B'):
        for load in ('none', 'compute'):
            for source in plan['sources']:
                key = '|'.join((stack, load, source))
                selected = [r for r in rows if (r['stack'], r['load'], r['source']) == (stack, load, source)]
                c = [c for c in cells if (c['stack'], c['load'], c['source']) == (stack, load, source)]
                metrics = {k for r in selected for k in r if k.endswith('_ms')}
                conditions[key] = dict(metrics={k: quantiles([r.get(k) for r in selected]) for k in sorted(metrics)},
                                       scheduled_requests=len(selected), sent=sum(c['sent'] for c in c),
                                       answers=sum(c['answers'] for c in c), scored=sum(c['scored'] for c in c),
                                       misses=sum(c['misses'] for c in c), dispatch_ticks=sum(c['dispatch_ticks'] for c in c),
                                       empty_ticks=sum(c['empty_ticks'] for c in c), independent_starts=len(c))
    tests = {}
    for stack in ('A', 'B'):
        for load in ('none', 'compute'):
            for source in plan['sources']:
                if source == 'off':
                    continue
                reference = 'device' if source == 'device-memory' else 'off'
                pairs, mismatch = [], []
                for block in range(plan['independent_starts']):
                    on = groups[(stack, load, source, block)]
                    off = groups[(stack, load, reference, block)]
                    a = [r for r in sorted(on, key=lambda r: r['req_id']) if 'controller_process_cpu_ms' in r]
                    b = [r for r in sorted(off, key=lambda r: r['req_id']) if 'controller_process_cpu_ms' in r]
                    ids_a = [(r['input_id'], r['control_tick']) for r in a]
                    ids_b = [(r['input_id'], r['control_tick']) for r in b]
                    if ids_a != ids_b or any(r['outcome'] != 'ok' for r in on+off):
                        mismatch.append(block)
                    pairs.append((np.array([r['controller_process_cpu_ms'] for r in a]),
                                  np.array([r['controller_process_cpu_ms'] for r in b])))
                key = '|'.join((stack, load, source+' minus '+reference))
                if mismatch:
                    tests[key] = dict(unevaluable='different inferred observations or unsuccessful outputs; no matched-input CPU claim', blocks=mismatch)
                else:
                    tests[key] = paired_test(pairs)
    ordered = sorted(tests, key=lambda k: tests[k].get('exact_two_sided_p', 1.0))
    previous = 0
    for rank, key in enumerate(ordered):
        p = tests[key].get('exact_two_sided_p')
        if p is None:
            tests[key].update(holm_adjusted_p=None, permits_confirmation=False)
            continue
        previous = min(1, max(previous, (len(ordered)-rank)*p))
        tests[key].update(holm_adjusted_p=previous, permits_confirmation=previous < .05)
    output = dict(conditions=conditions, tests=tests, independent_starts=cells,
                  request_rows=rows, query_calls=queries,
                  cpu_scope='Request-window process CPU. B policy and controller share one PID and overlap; outside-policy CPU is subtracted per request before quantiles. Main event-loop thread CPU is separate. Helper subprocess CPU has its own PID; whole-query CPU is not split across partial request overlaps.',
                  limitations='No equivalence from nonsignificance. Variable GPU dwell can accumulate more sampler CPU without adding the same elapsed latency. CUDA replay counters and traced timings are separate. n100 or n200 does not establish a population p99 bound.')
    (args.root/'analysis.json').write_text(json.dumps(output, indent=2)+'\n')
    fields = sorted({k for r in rows for k in r})
    with (args.root/'requests.csv').open('w') as file:
        writer = csv.DictWriter(file, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    print(json.dumps(tests, indent=2))


if __name__ == '__main__':
    main()
