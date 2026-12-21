"""Analyse a completed stage only; preserve process CPU and elapsed-time scopes."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np


def quantiles(values):
    x = np.asarray(values, dtype=float)
    if not len(x):
        return dict(n=0, unavailable='no samples')
    q = np.quantile(x, [.5, .95, .99], method='linear')
    return dict(n=len(x), mean_ms=float(x.mean()), p50_ms=float(q[0]), p95_ms=float(q[1]),
                p99_ms=float(q[2]), max_ms=float(x.max()), p99_minus_p50_ms=float(q[2]-q[0]))


def paired_test(pairs):
    def statistic(a, b):
        return float(np.quantile(np.concatenate(a), .99)-np.quantile(np.concatenate(b), .99))
    observed = statistic([p[0] for p in pairs], [p[1] for p in pairs])
    null = []
    for flags in itertools.product((0, 1), repeat=len(pairs)):
        null.append(statistic([p[f] for p, f in zip(pairs, flags, strict=True)],
                              [p[1-f] for p, f in zip(pairs, flags, strict=True)]))
    p = sum(abs(v) >= abs(observed)-1e-10 for v in null)/len(null)
    return dict(effect_ms=observed, exact_two_sided_p=p, permutations=len(null))


def stages(record):
    e = record['bench_stages']['events']; b = record['engine_boundary']
    event = lambda name: e[name+'_wall_ns']
    # Disjoint intervals form one elapsed-time partition. Nested base64 is separate below.
    spans = {
        'upload_and_framework': (record['sent_ns'], event('route_entry')),
        'route_setup': (event('route_entry'), event('json_begin')),
        'request_parsing': (event('json_begin'), event('json_end')),
        'parser_setup': (event('json_end'), event('chat_begin')),
        'chat_and_media': (event('chat_begin'), event('chat_end')),
        'dispatch_before_png': (event('chat_end'), event('image_decode_begin')),
        'png_decode': (event('image_decode_begin'), event('image_decode_end')),
        'decoded_to_submit': (event('image_decode_end'), b['submit_ns']),
        'engine': (b['submit_ns'], b['ready_ns']),
        'response_and_client': (b['ready_ns'], record['end_ns']),
    }
    if any(a > z for a, z in spans.values()):
        raise RuntimeError('Disjoint stage partition contains a negative duration')
    result = {name+'_ms': (z-a)/1e6 for name, (a, z) in spans.items()}
    result['request_ms'] = (record['end_ns']-record['sent_ns'])/1e6
    result['engine_ms'] = (b['ready_ns']-b['submit_ns'])/1e6
    result['outside_engine_ms'] = result['request_ms']-result['engine_ms']
    result['reconciliation_residual_ms'] = result['request_ms']-sum((z-a)/1e6 for a, z in spans.values())
    result['client_process_cpu_ms'] = record['client_process_cpu_ns']/1e6
    result['server_process_cpu_ms'] = record['server_process_cpu_ns']/1e6
    result['server_engine_process_cpu_ms'] = b['process_cpu_ns']/1e6
    for name, begin, end in [
        ('server_frontend', 'route_entry', 'image_decode_end'),
        ('request_parsing', 'json_begin', 'json_end'),
        ('chat_and_media', 'chat_begin', 'chat_end'),
        ('png_decode', 'image_decode_begin', 'image_decode_end'),
    ]:
        result[name+'_thread_cpu_ms'] = (e[end+'_thread_cpu_ns']-e[begin+'_thread_cpu_ns'])/1e6
    result['server_other_cpu_ms'] = (result['server_process_cpu_ms'] - result['server_engine_process_cpu_ms'] - result['server_frontend_thread_cpu_ms'])
    if 'media_decode_begin_wall_ns' in e:
        result['nested_media_ms'] = (event('media_decode_end')-event('media_decode_begin'))/1e6
        result['nested_media_thread_cpu_ms'] = (e['media_decode_end_thread_cpu_ns']-e['media_decode_begin_thread_cpu_ns'])/1e6
    result['release_to_response_ms'] = (record['end_ns']-record['due_ns'])/1e6
    result['release_delay_ms'] = (record['sent_ns']-record['due_ns'])/1e6
    result['deadline_slack_ms'] = (record['deadline_ns']-record['end_ns'])/1e6
    result['missed'] = record['end_ns'] > record['deadline_ns']
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', type=Path)
    args = parser.parse_args()
    state = json.loads((args.stage/'progress.json').read_text())
    plan = json.loads((args.stage/'protocol.json').read_text())
    assert state['status'] == 'collection-complete', 'No interim significance decision'
    assert state['clock_restore']['verified'], 'Clock restoration failed'
    assert len(state['completed']) == len(plan['jobs'])
    rows, repeats = [], []
    for entry in state['completed']:
        path = (args.stage/entry['record_relative_path']).resolve() if 'record_relative_path' in entry else args.stage/'runs'/Path(entry['records']).name
        data = json.loads(path.read_text())
        assert data['complete'] and entry['returncode'] == 0
        native_log = path.with_name(path.name.replace('.records.json', '.server.log'))
        expected_calls = len(data['warmups'])+sum(len(a['records']) for a in data['arms'])
        actual_calls = sum('processing task, is_child = 0' in line for line in native_log.read_text().splitlines())
        assert actual_calls == expected_calls, 'Unregistered or missing native task launch'
        for arm in data['arms']:
            group = []
            for r in arm['records']:
                assert r['error'] is None
                row = dict(block=data['job']['block'], arm=arm['name'], request_id=r['request_id'],
                           input_index=r['input_index'], server_pid=data['server_pid'],
                           prompt_tokens=r['usage']['prompt_tokens'], text=r['text'], **stages(r))
                rows.append(row); group.append(row)
            repeats.append(dict(block=data['job']['block'], arm=arm['name'],
                                server_cpu=quantiles([r['server_process_cpu_ms'] for r in group]),
                                client_cpu=quantiles([r['client_process_cpu_ms'] for r in group]),
                                outside_engine=quantiles([r['outside_engine_ms'] for r in group])))
    conditions = {}
    metrics = sorted({k for row in rows for k in row if k.endswith('_ms')})
    for arm in plan['conditions']:
        group = [r for r in rows if r['arm'] == arm]
        assert len(group) == plan['requests_per_arm']
        conditions[arm] = dict(metrics={key: quantiles([r[key] for r in group if key in r]) for key in metrics},
                               scheduled=len(group), answers=len(group), misses=sum(r['missed'] for r in group))
    results = {}
    contrasts = plan.get('contrasts', [
        ['uncompressed-base64', 'compressed-base64'],
        ['uncompressed-binary', 'uncompressed-base64'],
    ])
    for on, off in contrasts:
        pairs = []
        for block in range(plan['blocks']):
            a = np.array([r['server_process_cpu_ms'] for r in rows if r['arm'] == on and r['block'] == block])
            b = np.array([r['server_process_cpu_ms'] for r in rows if r['arm'] == off and r['block'] == block])
            assert len(a) == len(b) and len(a) > 0
            pairs.append((a, b))
        results[on+' minus '+off] = paired_test(pairs)
    ordered = sorted(results, key=lambda k: results[k]['exact_two_sided_p'])
    previous = 0
    for rank, key in enumerate(ordered):
        previous = min(1, max(previous, (len(ordered)-rank)*results[key]['exact_two_sided_p']))
        results[key].update(holm_adjusted_p=previous, permits_confirmation=previous < .05 and plan.get('stage', 'initial') == 'initial')
    out = dict(conditions=conditions, contrasts=results, independent_starts=repeats,
               request_rows=rows, maximum_absolute_reconciliation_residual_ms=max(abs(r['reconciliation_residual_ms']) for r in rows),
               accounting='Elapsed stages partition send-to-SSE-complete once. Native CPU sums cover measured CPU, not wall time. Chat includes nested base64. CPU percentiles must not be added.',
               limitation='Upload/framework and response/client intervals remain combined. Partition closure does not independently resolve those mechanisms. Observed p99 at n100 is not a population p99 precision guarantee.')
    (args.stage/'analysis.json').write_text(json.dumps(out, indent=2)+'\n')
    fields = sorted({k for r in rows for k in r})
    with (args.stage/'requests.csv').open('w') as output:
        writer = csv.DictWriter(output, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    print(json.dumps(dict(contrasts=results, conditions={k: dict(server_cpu=v['metrics']['server_process_cpu_ms'], outside=v['metrics']['outside_engine_ms'], misses=v['misses']) for k, v in conditions.items()}), indent=2))


if __name__ == '__main__':
    main()
