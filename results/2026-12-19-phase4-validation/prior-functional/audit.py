"""Independent offline oracle using recorded installation times and action horizons."""
import json
from pathlib import Path

ROOT = Path(__file__).parent
summary = {}
for name in ('robot', 'robot-injected', 'satellite'):
    folder = next((ROOT / name).glob('*/manifest.json')).parent
    manifest = json.loads((folder / 'manifest.json').read_text())
    records = [json.loads(line) for line in (folder / 'records.jsonl').read_text().splitlines()]
    assert manifest['functional_checks']['passed'] and manifest['complete']
    assert manifest['performance_eligible'] is False
    assert [r['req_id'] for r in records] == list(range(len(records)))
    if name == 'satellite':
        assert len(records) == 4
        assert all(r['outcome'] == 'ok' and r['output_text'].strip() in ('keep', 'drop') for r in records)
        summary[name] = {'requests': len(records), 'valid_labels': 4, 'oracle_passed': True}
        continue
    ticks = manifest['control_ticks']
    assert [t['tick'] for t in ticks] == list(range(1, 151))
    for tick in ticks:
        candidates = [r for r in records if r['outcome'] == 'ok'
                      and r['control_tick'] < tick['tick'] <= r['control_tick'] + 50
                      and round(r['t_usable'] * 1e9) <= round(tick['scheduled'] * 1e9)]
        expected = max(candidates, key=lambda r: r['control_tick']) if candidates else None
        assert tick['request'] == (expected['req_id'] if expected else None), (name, tick['tick'])
        if expected:
            assert tick['observation'] == expected['control_tick']
            assert len(tick['command']) == 6
    if name == 'robot-injected':
        assert ticks[-1]['request'] not in (None, 0)
        assert any(r['control_tick'] > 25 and r['outcome'] == 'ok' for r in records)
    summary[name] = {'requests': len(records), 'ticks': len(ticks),
                     'empty_ticks': sum(t['request'] is None for t in ticks),
                     'errors': [r['error'] for r in records if r['error']], 'oracle_passed': True}
assert summary['robot']['empty_ticks'] == 0
assert summary['robot-injected']['empty_ticks'] > 0
assert len(summary['robot-injected']['errors']) == 2
assert records[-1]['outcome'] == 'ok'
(ROOT / 'audit.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
