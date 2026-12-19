"""Independent offline reconstruction from raw request and dispatch histories.

Use nominal tick cutoffs for installation eligibility, even when dispatch wakes late.
This verifies source selection and action horizon, not policy quality or the
numerical equality of a dispatched vector to an unrecorded full policy tensor.
"""
import json,math
from pathlib import Path
ROOT=Path(__file__).parent;PILOT=ROOT/'pilot'
s=json.loads((PILOT/'progress.json').read_text());assert len(s['completed'])==40
rows=[]
for e in s['completed']:
    cell=PILOT/'runs'/Path(e['cell_directory']).name
    m=json.loads((cell/'manifest.json').read_text())
    records=[json.loads(x) for x in (cell/'records.jsonl').read_text().splitlines()]
    assert m['complete'] and len(records)==10
    assert [r['req_id'] for r in records]==list(range(10))
    assert all(r['outcome']=='ok' for r in records)
    if e['stack']=='A':
        assert all(r['output_text'].strip() in ('keep','drop') for r in records)
        assert all(abs(r['deadline']-r['t_scheduled']-20)<1e-6 for r in records)
        continue
    ticks=m['control_ticks'];assert [t['tick'] for t in ticks]==list(range(1,276))
    for tick in ticks:
        candidates=[r for r in records if r['outcome']=='ok'
            and r['control_tick']<tick['tick']<=r['control_tick']+50
            # New chunks cannot replace slots whose nominal cutoff has passed.
            and round(r['t_usable']*1e9)<=round(tick['scheduled']*1e9)]
        expected=max(candidates,key=lambda r:r['control_tick']) if candidates else None
        assert tick['request']==(expected['req_id'] if expected else None),(cell.name,tick['tick'])
        if expected:
            assert tick['observation']==expected['control_tick']
            assert len(tick['command'])==6 and all(math.isfinite(x) for x in tick['command'])
    rows.append(dict(cell=cell.name,condition=e['arm'],ticks=len(ticks),empty=sum(t['request'] is None for t in ticks),passed=True))
out=dict(satellite_requests=200,robot_predictions=200,robot_dispatch_ticks=sum(r['ticks'] for r in rows),source_selection_horizon_and_finiteness_passed=True,cells=rows,
    limit='Does not independently verify policy quality, physical control safety, or vector equality against unrecorded full prediction tensors.')
(ROOT/'pilot-outcome-audit.json').write_text(json.dumps(out,indent=2)+'\n');print({k:v for k,v in out.items() if k!='cells'})
